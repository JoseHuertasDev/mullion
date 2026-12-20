/*
 * OLLA (Optimizing the Lifetime and Location of Arrays) transient resource planner
 * for bounded GPU postprocessing and scaling pass DAGs.
 *
 * Based on: Steiner et al., "OLLA: Optimizing the Lifetime and Location of Arrays
 * to Reduce the Memory Usage of Neural Networks" (arXiv:2210.12924v2).
 *
 * Computes ASAP/ALAP schedules, Maximum Useful Lifetime (MUL) intervals, memoized
 * transitive fanin precedence (e1 <_prec e2), mutual-exclusion branch disjointness,
 * pyramid pre-placement (Algorithm 5), and aligned non-overlapping offset packing
 * inside a single shared backing allocation (MTLHeapTypePlacement).
 */

#pragma once

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numeric>
#include <vector>

namespace mullion::olla {

inline constexpr uint32_t kNoExclusiveGroup = 0;
inline constexpr size_t kExactSolverMaxResources = 16;
inline constexpr uint32_t kExactSolverMaxSteps = 8192;

struct PassNode {
  // Optional control-dependency predecessors (zero-size edges enforcing execution order).
  std::vector<uint32_t> control_preds;
};

struct ResourceEdge {
  uint64_t size = 0;
  uint64_t align = 1;
  uint32_t producer = 0;
  std::vector<uint32_t> consumers;
  // Non-zero exclusive_group with differing exclusive_branch proves mutual exclusion
  // across mutually exclusive execution branches of the same pass graph.
  uint32_t exclusive_group = kNoExclusiveGroup;
  uint32_t exclusive_branch = 0;
};

struct Graph {
  std::vector<PassNode> nodes;
  std::vector<ResourceEdge> edges;
};

struct Lifetime {
  uint32_t asap_start = 0; // ASAP(src(e))
  uint32_t alap_end = 0;   // max_{s in snks(e)} ALAP(s)   -- MUL(e) = [asap_start, alap_end]
  uint32_t pres_start = 0; // ALAP(src(e)) + 1
  uint32_t pres_end = 0;   // max_{s in snks(e)} ASAP(s)   -- PRES(e) = [pres_start, pres_end]

  constexpr uint32_t
  mulSpan() const {
    return alap_end >= asap_start ? (alap_end - asap_start) : 0;
  }
};

struct Plan {
  bool valid = false;
  bool exact_solver_used = false;
  std::vector<uint32_t> asap;
  std::vector<uint32_t> alap;
  std::vector<Lifetime> lifetimes;
  std::vector<uint64_t> offsets;
  uint64_t peak_bytes = 0;
  uint64_t unaliased_bytes = 0;
  uint64_t resident_lower_bound = 0;
  uint32_t aliased_pairs = 0;
};

namespace detail {

inline constexpr bool
IsPowerOfTwo(uint64_t v) {
  return v != 0 && (v & (v - 1)) == 0;
}

inline bool
AlignUpChecked(uint64_t value, uint64_t align, uint64_t &out) {
  if (align <= 1) {
    out = value;
    return true;
  }
  if (!IsPowerOfTwo(align))
    return false;
  const uint64_t mask = align - 1;
  if (value > std::numeric_limits<uint64_t>::max() - mask)
    return false;
  out = (value + mask) & ~mask;
  return true;
}

inline bool
AddChecked(uint64_t a, uint64_t b, uint64_t &out) {
  if (a > std::numeric_limits<uint64_t>::max() - b)
    return false;
  out = a + b;
  return true;
}

inline bool
RangesOverlap(uint64_t a_start, uint64_t a_size, uint64_t b_start, uint64_t b_size) {
  if (a_size == 0 || b_size == 0)
    return false;
  const uint64_t a_end = a_start + a_size;
  const uint64_t b_end = b_start + b_size;
  return a_start < b_end && b_start < a_end;
}

// OLLA Function 2: IsInTransitiveFanin(v1, v2, cache) -- returns true iff v2 is reachable from v1.
inline bool
IsInTransitiveFanin(
    uint32_t v1, uint32_t v2, const std::vector<std::vector<uint32_t>> &fanin, std::vector<int8_t> &cache,
    size_t num_nodes
) {
  const size_t idx = size_t(v1) * num_nodes + size_t(v2);
  if (cache[idx] >= 0)
    return cache[idx] != 0;
  for (uint32_t p : fanin[v2]) {
    if (p == v1 || IsInTransitiveFanin(v1, p, fanin, cache, num_nodes)) {
      cache[idx] = 1;
      return true;
    }
  }
  cache[idx] = 0;
  return false;
}

inline bool
SharesVertex(const ResourceEdge &a, const ResourceEdge &b) {
  if (a.producer == b.producer)
    return true;
  for (uint32_t s : a.consumers) {
    if (s == b.producer)
      return true;
    for (uint32_t t : b.consumers)
      if (s == t)
        return true;
  }
  for (uint32_t t : b.consumers)
    if (t == a.producer)
      return true;
  return false;
}

// OLLA Section 4.2 (Figure 5): e1 <_prec e2 iff e1 and e2 share no vertex and every sink of e1
// (or src(e1) when sinkless) is in the transitive fanin of src(e2).
inline bool
EdgePrecedes(
    const ResourceEdge &e1, const ResourceEdge &e2, const std::vector<std::vector<uint32_t>> &fanin,
    std::vector<int8_t> &reach_cache, size_t num_nodes
) {
  if (SharesVertex(e1, e2))
    return false;
  if (e1.consumers.empty())
    return IsInTransitiveFanin(e1.producer, e2.producer, fanin, reach_cache, num_nodes);
  for (uint32_t snk : e1.consumers) {
    if (!IsInTransitiveFanin(snk, e2.producer, fanin, reach_cache, num_nodes))
      return false;
  }
  return true;
}

inline bool
CanShareMemory(
    size_t i, size_t j, const Graph &g, const std::vector<Lifetime> &lifetimes,
    const std::vector<std::vector<uint32_t>> &fanin, std::vector<int8_t> &reach_cache
) {
  if (i == j)
    return false;
  const auto &e1 = g.edges[i];
  const auto &e2 = g.edges[j];
  // 1. Mutually exclusive branches of the same configuration group never coexist.
  if (e1.exclusive_group != kNoExclusiveGroup && e1.exclusive_group == e2.exclusive_group &&
      e1.exclusive_branch != e2.exclusive_branch)
    return true;
  // 2. OLLA Section 4.2 Condition 1: strictly disjoint MUL ranges.
  if (lifetimes[i].alap_end < lifetimes[j].asap_start || lifetimes[j].alap_end < lifetimes[i].asap_start)
    return true;
  // 3. OLLA Section 4.2 Condition 2: transitive edge precedence e1 <_prec e2 or e2 <_prec e1.
  const size_t n = g.nodes.size();
  return EdgePrecedes(e1, e2, fanin, reach_cache, n) || EdgePrecedes(e2, e1, fanin, reach_cache, n);
}

inline bool
ComputeConflictMatrix(
    const Graph &g, const std::vector<Lifetime> &lifetimes, const std::vector<std::vector<uint32_t>> &fanin,
    std::vector<uint8_t> &conflict
) {
  const size_t n = g.nodes.size();
  const size_t m = g.edges.size();
  std::vector<int8_t> reach_cache(n * n, -1);
  conflict.assign(m * m, 0);
  for (size_t i = 0; i < m; ++i) {
    for (size_t j = i + 1; j < m; ++j) {
      if (!CanShareMemory(i, j, g, lifetimes, fanin, reach_cache)) {
        conflict[i * m + j] = 1;
        conflict[j * m + i] = 1;
      }
    }
  }
  return true;
}

inline bool
PlaceFirstFit(
    const Graph &g, const std::vector<uint8_t> &conflict, const std::vector<size_t> &order,
    const std::vector<uint8_t> &preplaced, std::vector<uint64_t> &offsets, uint64_t &peak_out
) {
  const size_t m = g.edges.size();
  uint64_t peak = 0;
  for (size_t idx = 0; idx < m; ++idx) {
    if (!preplaced[idx] || g.edges[idx].size == 0)
      continue;
    uint64_t end = 0;
    if (!AddChecked(offsets[idx], g.edges[idx].size, end))
      return false;
    peak = std::max(peak, end);
  }

  std::vector<uint8_t> placed = preplaced;
  std::vector<std::pair<uint64_t, uint64_t>> intervals;
  intervals.reserve(m);

  for (size_t e : order) {
    if (placed[e])
      continue;
    const uint64_t size = g.edges[e].size;
    const uint64_t align = g.edges[e].align ? g.edges[e].align : 1;
    if (size == 0) {
      offsets[e] = 0;
      placed[e] = 1;
      continue;
    }

    intervals.clear();
    for (size_t other = 0; other < m; ++other) {
      if (!placed[other] || g.edges[other].size == 0)
        continue;
      if (!conflict[e * m + other])
        continue;
      intervals.emplace_back(offsets[other], offsets[other] + g.edges[other].size);
    }
    std::sort(intervals.begin(), intervals.end());

    uint64_t candidate = 0;
    for (const auto &[start, end] : intervals) {
      uint64_t aligned_cand = 0;
      if (!AlignUpChecked(candidate, align, aligned_cand))
        return false;
      uint64_t cand_end = 0;
      if (!AddChecked(aligned_cand, size, cand_end))
        return false;
      if (cand_end <= start) {
        candidate = aligned_cand;
        break;
      }
      if (end > candidate)
        candidate = end;
    }
    uint64_t final_off = 0;
    if (!AlignUpChecked(candidate, align, final_off))
      return false;
    uint64_t final_end = 0;
    if (!AddChecked(final_off, size, final_end))
      return false;
    offsets[e] = final_off;
    placed[e] = 1;
    peak = std::max(peak, final_end);
  }

  peak_out = peak;
  return true;
}

// OLLA Function 5 (PreAllocateAddresses): pyramid pre-placement of longest nested spans.
inline bool
PreAllocatePyramid(
    const Graph &g, const std::vector<Lifetime> &lifetimes, const std::vector<uint8_t> &conflict,
    std::vector<uint8_t> &preplaced, std::vector<uint64_t> &offsets
) {
  const size_t m = g.edges.size();
  preplaced.assign(m, 0);
  uint32_t min_start = 0;
  uint32_t max_end = std::numeric_limits<uint32_t>::max();
  uint64_t base_address = 0;
  std::vector<size_t> chosen;

  while (max_end > min_start) {
    uint32_t max_duration = 0;
    size_t best = m;
    for (size_t e = 0; e < m; ++e) {
      if (preplaced[e] || g.edges[e].size == 0)
        continue;
      const uint32_t first_use = lifetimes[e].asap_start;
      const uint32_t last_use = lifetimes[e].alap_end;
      if (first_use < min_start || last_use > max_end)
        continue;
      // Only stack monotonically when e actually conflicts with every previously pre-placed edge.
      bool conflicts_all = true;
      for (size_t prev : chosen) {
        if (!conflict[e * m + prev]) {
          conflicts_all = false;
          break;
        }
      }
      if (!conflicts_all)
        continue;
      const uint32_t duration = last_use - first_use;
      if (duration > max_duration || (duration == max_duration && best != m && g.edges[e].size > g.edges[best].size)) {
        max_duration = duration;
        best = e;
      }
    }
    if (best == m || max_duration == 0)
      break;
    const uint64_t align = g.edges[best].align ? g.edges[best].align : 1;
    uint64_t aligned_base = 0;
    if (!AlignUpChecked(base_address, align, aligned_base))
      return false;
    uint64_t next_base = 0;
    if (!AddChecked(aligned_base, g.edges[best].size, next_base))
      return false;
    offsets[best] = aligned_base;
    base_address = next_base;
    min_start = lifetimes[best].asap_start;
    max_end = lifetimes[best].alap_end;
    preplaced[best] = 1;
    chosen.push_back(best);
  }
  return true;
}

// Compute a valid lower bound on peak memory from pairwise/clique concurrency (no-fragmentation peak).
inline uint64_t
ComputeResidentLowerBound(const Graph &g, const std::vector<uint8_t> &conflict, const std::vector<Lifetime> &lifetimes) {
  const size_t m = g.edges.size();
  uint64_t lb = 0;
  for (size_t i = 0; i < m; ++i)
    lb = std::max(lb, g.edges[i].size);

  // Pairwise conflicting lower bound (with alignment padding when unavoidable).
  for (size_t i = 0; i < m; ++i) {
    if (g.edges[i].size == 0)
      continue;
    for (size_t j = i + 1; j < m; ++j) {
      if (g.edges[j].size == 0 || !conflict[i * m + j])
        continue;
      uint64_t sum = 0;
      if (AddChecked(g.edges[i].size, g.edges[j].size, sum))
        lb = std::max(lb, sum);
    }
  }

  // Exact clique sum for small active sets via greedy clique expansion per edge.
  for (size_t i = 0; i < m; ++i) {
    if (g.edges[i].size == 0)
      continue;
    std::vector<size_t> clique{i};
    uint64_t clique_sum = g.edges[i].size;
    // Also check timestep-simultaneous resident set at edge i's PRES window.
    for (size_t j = 0; j < m; ++j) {
      if (j == i || g.edges[j].size == 0)
        continue;
      bool all_conflict = true;
      for (size_t c : clique) {
        if (!conflict[j * m + c]) {
          all_conflict = false;
          break;
        }
      }
      if (all_conflict) {
        uint64_t next_sum = 0;
        if (AddChecked(clique_sum, g.edges[j].size, next_sum)) {
          clique_sum = next_sum;
          clique.push_back(j);
        }
      }
    }
    lb = std::max(lb, clique_sum);
  }

  // Check fixed-schedule PRES(e) overlap across timesteps (OLLA Eq. 12/13).
  uint32_t max_t = 0;
  for (const auto &lt : lifetimes)
    max_t = std::max(max_t, lt.alap_end);
  for (uint32_t t = 0; t <= max_t; ++t) {
    std::vector<size_t> pres_clique;
    uint64_t sum = 0;
    for (size_t i = 0; i < m; ++i) {
      if (g.edges[i].size == 0)
        continue;
      const bool forced_live =
          (lifetimes[i].asap_start == lifetimes[i].alap_end && t == lifetimes[i].asap_start) ||
          (lifetimes[i].pres_start <= lifetimes[i].pres_end && t >= lifetimes[i].pres_start &&
           t <= lifetimes[i].pres_end);
      if (!forced_live)
        continue;
      bool all_conflict = true;
      for (size_t c : pres_clique) {
        if (!conflict[i * m + c]) {
          all_conflict = false;
          break;
        }
      }
      if (all_conflict) {
        uint64_t next_sum = 0;
        if (AddChecked(sum, g.edges[i].size, next_sum)) {
          sum = next_sum;
          pres_clique.push_back(i);
        }
      }
    }
    lb = std::max(lb, sum);
  }
  return lb;
}

// Bounded branch-and-bound exact offset placement solver for small graphs (N <= kExactSolverMaxResources).
// Explores canonical bottom-justified candidate offsets (0 and AlignUp(end(p), align)) so that
// strategic gaps (OLLA Figure 4) are discovered when naive greedy placement fragments memory.
struct ExactSearchState {
  const Graph &g;
  const std::vector<uint8_t> &conflict;
  std::vector<size_t> active;
  std::vector<uint64_t> current;
  std::vector<uint8_t> placed;
  std::vector<uint64_t> best_offsets;
  uint64_t best_peak = std::numeric_limits<uint64_t>::max();
  uint64_t lower_bound = 0;
  uint32_t steps = 0;

  void
  Search(size_t placed_count, uint64_t cur_peak) {
    if (best_peak <= lower_bound || steps >= kExactSolverMaxSteps)
      return;
    if (cur_peak >= best_peak)
      return;
    if (placed_count == active.size()) {
      best_peak = cur_peak;
      best_offsets = current;
      return;
    }
    ++steps;

    const size_t m = g.edges.size();
    // Pick unplaced active edge with highest conflict degree (tie-break by largest size).
    size_t pick = active.size();
    size_t pick_deg = 0;
    uint64_t pick_size = 0;
    for (size_t idx = 0; idx < active.size(); ++idx) {
      const size_t e = active[idx];
      if (placed[e])
        continue;
      size_t deg = 0;
      for (size_t o : active)
        if (o != e && conflict[e * m + o])
          ++deg;
      if (pick == active.size() || deg > pick_deg || (deg == pick_deg && g.edges[e].size > pick_size)) {
        pick = idx;
        pick_deg = deg;
        pick_size = g.edges[e].size;
      }
    }
    if (pick == active.size())
      return;

    const size_t e = active[pick];
    const uint64_t size = g.edges[e].size;
    const uint64_t align = g.edges[e].align ? g.edges[e].align : 1;

    // Candidate offsets: 0, aligned ends of all placed conflicting edges, AND aligned ends of
    // non-conflicting placed edges (to allow leaving a gap above an earlier smaller tensor,
    // matching OLLA Figure 4).
    std::array<uint64_t, kExactSolverMaxResources + 1> cands{};
    size_t cand_count = 0;
    cands[cand_count++] = 0;
    for (size_t o : active) {
      if (!placed[o])
        continue;
      uint64_t end = 0;
      uint64_t aligned = 0;
      if (AddChecked(current[o], g.edges[o].size, end) && AlignUpChecked(end, align, aligned)) {
        if (cand_count < cands.size())
          cands[cand_count++] = aligned;
      }
    }
    std::sort(cands.begin(), cands.begin() + cand_count);
    cand_count = size_t(std::unique(cands.begin(), cands.begin() + cand_count) - cands.begin());

    for (size_t ci = 0; ci < cand_count; ++ci) {
      const uint64_t off = cands[ci];
      uint64_t end = 0;
      if (!AddChecked(off, size, end))
        continue;
      const uint64_t next_peak = std::max(cur_peak, end);
      if (next_peak >= best_peak)
        continue;

      bool ok = true;
      for (size_t o : active) {
        if (!placed[o] || !conflict[e * m + o])
          continue;
        if (RangesOverlap(off, size, current[o], g.edges[o].size)) {
          ok = false;
          break;
        }
      }
      if (!ok)
        continue;

      current[e] = off;
      placed[e] = 1;
      Search(placed_count + 1, next_peak);
      placed[e] = 0;
      if (best_peak <= lower_bound || steps >= kExactSolverMaxSteps)
        return;
    }
  }
};

} // namespace detail

// Independent post-plan verifier: mathematically checks alignment, bounds, and non-overlap
// for every pair of resources that cannot be proven disjoint.
inline bool
VerifyPlan(const Graph &g, const Plan &plan) {
  if (!plan.valid)
    return false;
  const size_t n = g.nodes.size();
  const size_t m = g.edges.size();
  if (plan.asap.size() != n || plan.alap.size() != n || plan.lifetimes.size() != m || plan.offsets.size() != m)
    return false;

  std::vector<std::vector<uint32_t>> fanin(n);
  for (uint32_t v = 0; v < n; ++v) {
    for (uint32_t p : g.nodes[v].control_preds) {
      if (p >= n || p == v)
        return false;
      fanin[v].push_back(p);
    }
  }
  for (const auto &e : g.edges) {
    if (e.producer >= n)
      return false;
    for (uint32_t c : e.consumers) {
      if (c >= n || c == e.producer)
        return false;
      fanin[c].push_back(e.producer);
    }
  }

  std::vector<uint8_t> conflict;
  detail::ComputeConflictMatrix(g, plan.lifetimes, fanin, conflict);

  for (size_t i = 0; i < m; ++i) {
    const uint64_t align = g.edges[i].align ? g.edges[i].align : 1;
    if (!detail::IsPowerOfTwo(align))
      return false;
    if (g.edges[i].size == 0)
      continue;
    if ((plan.offsets[i] & (align - 1)) != 0)
      return false;
    uint64_t end = 0;
    if (!detail::AddChecked(plan.offsets[i], g.edges[i].size, end))
      return false;
    if (end > plan.peak_bytes)
      return false;
  }

  for (size_t i = 0; i < m; ++i) {
    if (g.edges[i].size == 0)
      continue;
    for (size_t j = i + 1; j < m; ++j) {
      if (g.edges[j].size == 0 || !conflict[i * m + j])
        continue;
      if (detail::RangesOverlap(plan.offsets[i], g.edges[i].size, plan.offsets[j], g.edges[j].size))
        return false;
    }
  }
  return true;
}

inline Plan
Solve(const Graph &g) {
  Plan plan{};
  const size_t n = g.nodes.size();
  const size_t m = g.edges.size();

  if (n == 0) {
    plan.valid = (m == 0);
    return plan;
  }

  std::vector<std::vector<uint32_t>> adj(n);
  std::vector<std::vector<uint32_t>> fanin(n);
  std::vector<uint32_t> indegree(n, 0);

  auto add_dir_edge = [&](uint32_t u, uint32_t v) -> bool {
    if (u >= n || v >= n || u == v)
      return false;
    if (std::find(adj[u].begin(), adj[u].end(), v) == adj[u].end()) {
      adj[u].push_back(v);
      fanin[v].push_back(u);
      ++indegree[v];
    }
    return true;
  };

  for (uint32_t v = 0; v < n; ++v) {
    for (uint32_t p : g.nodes[v].control_preds) {
      if (!add_dir_edge(p, v))
        return plan;
    }
  }

  uint64_t total_unaliased = 0;
  for (const auto &e : g.edges) {
    const uint64_t align = e.align ? e.align : 1;
    if (!detail::IsPowerOfTwo(align))
      return plan;
    if (e.producer >= n)
      return plan;
    if (!detail::AddChecked(total_unaliased, e.size, total_unaliased))
      return plan;
    for (uint32_t c : e.consumers) {
      if (!add_dir_edge(e.producer, c))
        return plan;
    }
  }

  // Topological sort (Kahn) -- rejects cycles (OLLA assumes a DAG).
  std::vector<uint32_t> topo;
  topo.reserve(n);
  for (uint32_t v = 0; v < n; ++v) {
    if (indegree[v] == 0)
      topo.push_back(v);
  }
  for (size_t head = 0; head < topo.size(); ++head) {
    const uint32_t u = topo[head];
    for (uint32_t v : adj[u]) {
      if (--indegree[v] == 0)
        topo.push_back(v);
    }
  }
  if (topo.size() != n)
    return plan;

  // OLLA Section 4.1: ASAP(v) and ALAP(v).
  plan.asap.assign(n, 0);
  uint32_t makespan = 0;
  for (uint32_t u : topo) {
    for (uint32_t v : adj[u])
      plan.asap[v] = std::max(plan.asap[v], plan.asap[u] + 1);
    makespan = std::max(makespan, plan.asap[u]);
  }

  plan.alap.assign(n, makespan);
  for (size_t idx = n; idx-- > 0;) {
    const uint32_t u = topo[idx];
    if (adj[u].empty()) {
      plan.alap[u] = makespan;
    } else {
      uint32_t latest = makespan;
      for (uint32_t v : adj[u])
        latest = std::min(latest, plan.alap[v] - 1);
      plan.alap[u] = latest;
    }
  }

  // OLLA Equations 11 & 12: MUL(e) and PRES(e).
  plan.lifetimes.resize(m);
  for (size_t i = 0; i < m; ++i) {
    const auto &e = g.edges[i];
    Lifetime lt{};
    lt.asap_start = plan.asap[e.producer];
    if (e.consumers.empty()) {
      lt.alap_end = plan.alap[e.producer];
      lt.pres_start = plan.alap[e.producer] + 1;
      lt.pres_end = plan.asap[e.producer];
    } else {
      uint32_t max_alap = plan.alap[e.producer];
      uint32_t max_asap = plan.asap[e.producer];
      for (uint32_t s : e.consumers) {
        max_alap = std::max(max_alap, plan.alap[s]);
        max_asap = std::max(max_asap, plan.asap[s]);
      }
      lt.alap_end = max_alap;
      lt.pres_start = plan.alap[e.producer] + 1;
      lt.pres_end = max_asap;
    }
    plan.lifetimes[i] = lt;
  }

  std::vector<uint8_t> conflict;
  detail::ComputeConflictMatrix(g, plan.lifetimes, fanin, conflict);

  plan.unaliased_bytes = total_unaliased;
  plan.offsets.assign(m, 0);
  if (m == 0 || total_unaliased == 0) {
    plan.peak_bytes = 0;
    plan.resident_lower_bound = 0;
    plan.valid = true;
    return plan;
  }

  plan.resident_lower_bound = detail::ComputeResidentLowerBound(g, conflict, plan.lifetimes);

  // Build candidate orders for fast upper-bound greedy placement.
  std::vector<size_t> active;
  active.reserve(m);
  for (size_t i = 0; i < m; ++i)
    if (g.edges[i].size > 0)
      active.push_back(i);

  std::vector<size_t> by_size = active;
  std::sort(by_size.begin(), by_size.end(), [&](size_t a, size_t b) {
    if (g.edges[a].size != g.edges[b].size)
      return g.edges[a].size > g.edges[b].size;
    return plan.lifetimes[a].mulSpan() > plan.lifetimes[b].mulSpan();
  });

  std::vector<size_t> by_deg = active;
  std::sort(by_deg.begin(), by_deg.end(), [&](size_t a, size_t b) {
    size_t da = 0, db = 0;
    for (size_t o : active) {
      da += conflict[a * m + o];
      db += conflict[b * m + o];
    }
    if (da != db)
      return da > db;
    return g.edges[a].size > g.edges[b].size;
  });

  std::vector<size_t> by_time = active;
  std::sort(by_time.begin(), by_time.end(), [&](size_t a, size_t b) {
    if (plan.lifetimes[a].asap_start != plan.lifetimes[b].asap_start)
      return plan.lifetimes[a].asap_start < plan.lifetimes[b].asap_start;
    return g.edges[a].size > g.edges[b].size;
  });

  std::vector<uint64_t> best_offsets(m, 0);
  uint64_t best_peak = std::numeric_limits<uint64_t>::max();
  bool have_solution = false;

  auto try_greedy = [&](const std::vector<size_t> &order, const std::vector<uint8_t> &preplaced,
                        const std::vector<uint64_t> &pre_offsets) {
    std::vector<uint64_t> cand_offsets = pre_offsets;
    uint64_t cand_peak = 0;
    if (detail::PlaceFirstFit(g, conflict, order, preplaced, cand_offsets, cand_peak)) {
      if (!have_solution || cand_peak < best_peak) {
        best_peak = cand_peak;
        best_offsets = std::move(cand_offsets);
        have_solution = true;
      }
    }
  };

  std::vector<uint8_t> none_preplaced(m, 0);
  std::vector<uint64_t> zero_offsets(m, 0);
  try_greedy(by_size, none_preplaced, zero_offsets);
  try_greedy(by_deg, none_preplaced, zero_offsets);
  try_greedy(by_time, none_preplaced, zero_offsets);

  // Also try OLLA Algorithm 5 (PreAllocateAddresses pyramid) + greedy remainder.
  std::vector<uint8_t> pyramid_preplaced;
  std::vector<uint64_t> pyramid_offsets(m, 0);
  if (detail::PreAllocatePyramid(g, plan.lifetimes, conflict, pyramid_preplaced, pyramid_offsets)) {
    try_greedy(by_size, pyramid_preplaced, pyramid_offsets);
    try_greedy(by_deg, pyramid_preplaced, pyramid_offsets);
  }

  // For bounded postprocessing/scaling graphs, run exact branch-and-bound when greedy
  // has not already proven optimality against the resident lower bound.
  if (active.size() <= kExactSolverMaxResources) {
    plan.exact_solver_used = true;
    if (!have_solution || best_peak > plan.resident_lower_bound) {
      detail::ExactSearchState search{
          .g = g,
          .conflict = conflict,
          .active = active,
          .current = std::vector<uint64_t>(m, 0),
          .placed = std::vector<uint8_t>(m, 0),
          .best_offsets = best_offsets,
          .best_peak = have_solution ? best_peak : std::numeric_limits<uint64_t>::max(),
          .lower_bound = plan.resident_lower_bound,
          .steps = 0,
      };
      search.Search(0, 0);
      if (search.best_peak < std::numeric_limits<uint64_t>::max()) {
        best_peak = search.best_peak;
        best_offsets = std::move(search.best_offsets);
        have_solution = true;
      }
    }
  }

  if (!have_solution)
    return plan;

  plan.offsets = std::move(best_offsets);
  plan.peak_bytes = best_peak;
  plan.aliased_pairs = 0;
  for (size_t i = 0; i < m; ++i) {
    if (g.edges[i].size == 0)
      continue;
    for (size_t j = i + 1; j < m; ++j) {
      if (g.edges[j].size == 0 || conflict[i * m + j])
        continue;
      if (detail::RangesOverlap(plan.offsets[i], g.edges[i].size, plan.offsets[j], g.edges[j].size))
        ++plan.aliased_pairs;
    }
  }
  plan.valid = true;
  if (!VerifyPlan(g, plan)) {
    plan.valid = false;
  }
  return plan;
}

// --- MetalFX scaling & preprocessing transient pass DAG ---
// Models the proven lifetimes across:
//   Phase 0 (warming spatial fallback): SpatialStage -> SpatialScale
//   Phase 1 (temporal upscaling):       PrepColor / PrepDepth / PrepMotion / PrepReactive -> TemporalScale
// With mutual-exclusion proofs for:
//   - DepthConvert vs DepthStage   (resize_depth vs !resize_depth DRS staging)
//   - MotionConvert vs MotionStage (motion_pass  vs !motion_pass  DRS/native staging)
enum class UpscaleSlot : uint32_t {
  SpatialColor = 0,
  TemporalColor = 1,
  DepthConvert = 2,
  DepthStage = 3,
  MotionConvert = 4,
  MotionStage = 5,
  ReactiveStage = 6,
  Count = 7,
};

struct SlotFootprint {
  uint64_t size = 0;
  uint64_t align = 1;
};

inline Graph
BuildUpscaleGraph(const std::array<SlotFootprint, size_t(UpscaleSlot::Count)> &slots) {
  enum NodeId : uint32_t {
    NodeSpatialStage = 0,
    NodeSpatialScale = 1,
    NodeTemporalPrepColor = 2,
    NodeTemporalPrepDepth = 3,
    NodeTemporalPrepMotion = 4,
    NodeTemporalPrepReactive = 5,
    NodeTemporalScale = 6,
    NodeCount = 7,
  };

  Graph g{};
  g.nodes.resize(NodeCount);
  // Warming spatial scale strictly precedes temporal upscaling once warming completes.
  g.nodes[NodeTemporalPrepColor].control_preds.push_back(NodeSpatialScale);
  g.nodes[NodeTemporalPrepDepth].control_preds.push_back(NodeSpatialScale);
  g.nodes[NodeTemporalPrepMotion].control_preds.push_back(NodeSpatialScale);
  g.nodes[NodeTemporalPrepReactive].control_preds.push_back(NodeSpatialScale);

  g.edges.resize(size_t(UpscaleSlot::Count));

  auto set_edge = [&](UpscaleSlot slot, uint32_t producer, uint32_t consumer, uint32_t group, uint32_t branch) {
    const auto &fp = slots[size_t(slot)];
    auto &e = g.edges[size_t(slot)];
    e.size = fp.size;
    e.align = fp.align ? fp.align : 1;
    e.producer = producer;
    e.consumers = {consumer};
    e.exclusive_group = group;
    e.exclusive_branch = branch;
  };

  set_edge(UpscaleSlot::SpatialColor, NodeSpatialStage, NodeSpatialScale, kNoExclusiveGroup, 0);
  set_edge(UpscaleSlot::TemporalColor, NodeTemporalPrepColor, NodeTemporalScale, kNoExclusiveGroup, 0);
  set_edge(UpscaleSlot::DepthConvert, NodeTemporalPrepDepth, NodeTemporalScale, 1, 0);
  set_edge(UpscaleSlot::DepthStage, NodeTemporalPrepDepth, NodeTemporalScale, 1, 1);
  set_edge(UpscaleSlot::MotionConvert, NodeTemporalPrepMotion, NodeTemporalScale, 2, 0);
  set_edge(UpscaleSlot::MotionStage, NodeTemporalPrepMotion, NodeTemporalScale, 2, 1);
  set_edge(UpscaleSlot::ReactiveStage, NodeTemporalPrepReactive, NodeTemporalScale, kNoExclusiveGroup, 0);

  return g;
}

inline Plan
PlanUpscaleTransients(const std::array<SlotFootprint, size_t(UpscaleSlot::Count)> &slots) {
  return Solve(BuildUpscaleGraph(slots));
}

} // namespace mullion::olla
