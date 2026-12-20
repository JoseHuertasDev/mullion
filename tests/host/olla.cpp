#include "../../src/mullion/mullion_olla.hpp"

#include <cassert>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <vector>

using namespace mullion::olla;

namespace {

constexpr uint64_t KiB(uint64_t n) {
  return n * 1024ull;
}

constexpr uint64_t MiB(uint64_t n) {
  return n * 1024ull * 1024ull;
}

bool
Overlaps(uint64_t a_off, uint64_t a_sz, uint64_t b_off, uint64_t b_sz) {
  return a_off < b_off + b_sz && b_off < a_off + a_sz;
}

// OLLA paper Figure 4: greedy chronological allocation puts A@0, B@10, leaving a 10 MiB hole
// too small for C (20 MiB), forcing C@25 -> 45 MiB peak. OLLA leaves room to reuse A's space
// for C and achieves 35 MiB peak (zero fragmentation).
void
TestFigure4FragmentationElimination() {
  // Linear chain of 4 passes:
  //   Pass 0 produces A (10 MiB), consumed by Pass 1
  //   Pass 1 produces B (15 MiB), consumed by Pass 3
  //   Pass 2 produces C (20 MiB), consumed by Pass 2? Make Pass 2 -> Pass 3 so C is live after A dies and while B is live:
  //   Chain: v0 -> v1 -> v2 -> v3 -> v4
  //     A: v0 -> v1  (MUL [0, 1])
  //     B: v1 -> v4  (MUL [1, 4])
  //     C: v2 -> v3  (MUL [2, 3], strictly disjoint from A!)
  //     D: v4 -> v4? No, add v5: D: v4 -> v5 (MUL [4, 5], strictly disjoint from A and C, overlaps B at v4!)
  Graph g{};
  g.nodes.resize(6);
  for (uint32_t i = 1; i < 6; ++i)
    g.nodes[i].control_preds.push_back(i - 1);

  g.edges = {
      ResourceEdge{.size = MiB(10), .align = KiB(64), .producer = 0, .consumers = {1}}, // A
      ResourceEdge{.size = MiB(15), .align = KiB(64), .producer = 1, .consumers = {4}}, // B
      ResourceEdge{.size = MiB(20), .align = KiB(64), .producer = 2, .consumers = {3}}, // C
      ResourceEdge{.size = MiB(15), .align = KiB(64), .producer = 4, .consumers = {5}}, // D
  };

  const Plan p = Solve(g);
  assert(p.valid);
  assert(VerifyPlan(g, p));
  assert(p.exact_solver_used);
  assert(p.unaliased_bytes == MiB(60));
  assert(p.resident_lower_bound == MiB(35));
  // Beats naive chronological greedy (45 MiB) and hits exact zero-fragmentation optimum (35 MiB).
  assert(p.peak_bytes == MiB(35));
  assert(p.aliased_pairs >= 2);
  // B must not overlap A, C, or D.
  assert(!Overlaps(p.offsets[1], MiB(15), p.offsets[0], MiB(10)));
  assert(!Overlaps(p.offsets[1], MiB(15), p.offsets[2], MiB(20)));
  assert(!Overlaps(p.offsets[1], MiB(15), p.offsets[3], MiB(15)));
}

// OLLA Section 4.1 & 4.2 (Figure 5): ASAP/ALAP/MUL and transitive precedence e0 <_prec e3.
void
TestDiamondPrecedenceAndBounds() {
  // v0 --e0--> v1, v2
  // v1 --e1--> v3
  // v2 --e2--> v3
  // v3 --e3--> v4
  Graph g{};
  g.nodes.resize(5);
  g.edges = {
      ResourceEdge{.size = MiB(12), .align = KiB(64), .producer = 0, .consumers = {1, 2}}, // e0
      ResourceEdge{.size = MiB(8), .align = KiB(64), .producer = 1, .consumers = {3}},     // e1
      ResourceEdge{.size = MiB(8), .align = KiB(64), .producer = 2, .consumers = {3}},     // e2
      ResourceEdge{.size = MiB(12), .align = KiB(64), .producer = 3, .consumers = {4}},    // e3
  };

  const Plan p = Solve(g);
  assert(p.valid);
  assert(VerifyPlan(g, p));
  assert(p.asap[0] == 0 && p.asap[1] == 1 && p.asap[2] == 1 && p.asap[3] == 2 && p.asap[4] == 3);
  assert(p.alap[0] == 0 && p.alap[1] == 1 && p.alap[2] == 1 && p.alap[3] == 2 && p.alap[4] == 3);
  assert(p.lifetimes[0].asap_start == 0 && p.lifetimes[0].alap_end == 1);
  assert(p.lifetimes[3].asap_start == 2 && p.lifetimes[3].alap_end == 3);

  // e0 (12 MiB) and e3 (12 MiB) have disjoint MUL and e0 <_prec e3 -> must share memory!
  // Peak must be 12 + 8 + 8 = 28 MiB (not unaliased 40 MiB).
  assert(p.unaliased_bytes == MiB(40));
  assert(p.peak_bytes == MiB(28));
  assert(Overlaps(p.offsets[0], MiB(12), p.offsets[3], MiB(12)));
  // Adjacent producer/consumer edges share a vertex and must NOT overlap.
  assert(!Overlaps(p.offsets[0], MiB(12), p.offsets[1], MiB(8)));
  assert(!Overlaps(p.offsets[0], MiB(12), p.offsets[2], MiB(8)));
  assert(!Overlaps(p.offsets[1], MiB(8), p.offsets[2], MiB(8)));
  assert(!Overlaps(p.offsets[1], MiB(8), p.offsets[3], MiB(12)));
  assert(!Overlaps(p.offsets[2], MiB(8), p.offsets[3], MiB(12)));
}

// End-to-end MetalFX scaling DAG (warming SpatialUpscale + DRS/converted TemporalUpscale).
void
TestUpscaleTransientGraph() {
  std::array<SlotFootprint, size_t(UpscaleSlot::Count)> slots{};
  slots[size_t(UpscaleSlot::SpatialColor)] = {MiB(16), KiB(64)};
  slots[size_t(UpscaleSlot::TemporalColor)] = {MiB(16), KiB(64)};
  slots[size_t(UpscaleSlot::DepthConvert)] = {MiB(8), KiB(64)};
  slots[size_t(UpscaleSlot::DepthStage)] = {MiB(8), KiB(64)};
  slots[size_t(UpscaleSlot::MotionConvert)] = {MiB(16), KiB(64)};
  slots[size_t(UpscaleSlot::MotionStage)] = {MiB(8), KiB(64)};
  slots[size_t(UpscaleSlot::ReactiveStage)] = {MiB(2), KiB(16)};

  const Graph g = BuildUpscaleGraph(slots);
  const Plan p = PlanUpscaleTransients(slots);
  assert(p.valid);
  assert(VerifyPlan(g, p));
  assert(p.unaliased_bytes == MiB(74));
  // Concurrent peak: TemporalColor(16) + max(DepthConvert(8), DepthStage(8)) +
  //                  max(MotionConvert(16), MotionStage(8)) + ReactiveStage(2) = 42 MiB.
  assert(p.peak_bytes == MiB(42));
  assert(p.offsets[size_t(UpscaleSlot::SpatialColor)] == 0);

  // Mutually exclusive depth and motion branches must reuse memory.
  assert(Overlaps(p.offsets[size_t(UpscaleSlot::DepthConvert)], MiB(8),
                  p.offsets[size_t(UpscaleSlot::DepthStage)], MiB(8)));
  assert(Overlaps(p.offsets[size_t(UpscaleSlot::MotionConvert)], MiB(16),
                  p.offsets[size_t(UpscaleSlot::MotionStage)], MiB(8)));

  // All simultaneously live temporal resources in mode A (Convert) must be strictly disjoint.
  const size_t mode_a[] = {
      size_t(UpscaleSlot::TemporalColor),
      size_t(UpscaleSlot::DepthConvert),
      size_t(UpscaleSlot::MotionConvert),
      size_t(UpscaleSlot::ReactiveStage),
  };
  for (size_t i = 0; i < 4; ++i) {
    assert((p.offsets[mode_a[i]] % slots[mode_a[i]].align) == 0);
    for (size_t j = i + 1; j < 4; ++j)
      assert(!Overlaps(p.offsets[mode_a[i]], slots[mode_a[i]].size, p.offsets[mode_a[j]], slots[mode_a[j]].size));
  }

  // All simultaneously live temporal resources in mode B (Stage) must be strictly disjoint.
  const size_t mode_b[] = {
      size_t(UpscaleSlot::TemporalColor),
      size_t(UpscaleSlot::DepthStage),
      size_t(UpscaleSlot::MotionStage),
      size_t(UpscaleSlot::ReactiveStage),
  };
  for (size_t i = 0; i < 4; ++i) {
    assert((p.offsets[mode_b[i]] % slots[mode_b[i]].align) == 0);
    for (size_t j = i + 1; j < 4; ++j)
      assert(!Overlaps(p.offsets[mode_b[i]], slots[mode_b[i]].size, p.offsets[mode_b[j]], slots[mode_b[j]].size));
  }

  // Active-only subset (e.g. warming spatial pass alone): only 16 MiB required.
  std::array<SlotFootprint, size_t(UpscaleSlot::Count)> spatial_only{};
  spatial_only[size_t(UpscaleSlot::SpatialColor)] = {MiB(16), KiB(64)};
  const Plan sp = PlanUpscaleTransients(spatial_only);
  assert(sp.valid);
  assert(sp.peak_bytes == MiB(16));
  assert(sp.offsets[size_t(UpscaleSlot::SpatialColor)] == 0);
}

// Multi-stage postprocessing ping-pong chain with heterogeneous alignments.
void
TestAlignmentAndPingPongChain() {
  // 6-pass postprocessing pipeline (e.g. bloom downsample/upsample chain):
  // v0 -> v1 -> v2 -> v3 -> v4 -> v5
  // Only 2 adjacent buffers live at any step!
  Graph g{};
  g.nodes.resize(6);
  g.edges = {
      ResourceEdge{.size = KiB(300), .align = KiB(64), .producer = 0, .consumers = {1}},
      ResourceEdge{.size = KiB(500), .align = KiB(256), .producer = 1, .consumers = {2}},
      ResourceEdge{.size = KiB(300), .align = KiB(64), .producer = 2, .consumers = {3}},
      ResourceEdge{.size = KiB(500), .align = KiB(256), .producer = 3, .consumers = {4}},
      ResourceEdge{.size = KiB(200), .align = 256, .producer = 4, .consumers = {5}},
  };

  const Plan p = Solve(g);
  assert(p.valid);
  assert(VerifyPlan(g, p));
  assert(p.unaliased_bytes == KiB(1800));
  // With 256 KiB alignment for the 500 KiB buffer and 64 KiB for 300 KiB,
  // optimal ping-pong places 500 KiB @ 0 and 300 KiB @ 512 KiB -> 812 KiB peak (vs 1800 KiB unaliased).
  assert(p.peak_bytes <= KiB(832));
  for (size_t i = 0; i < g.edges.size(); ++i)
    assert((p.offsets[i] % g.edges[i].align) == 0);
}

// Fail-closed validation: cycles, self-loops, bad alignment, bad node indices, overflow, empty graph.
void
TestFailClosedValidation() {
  // Empty graph is valid with 0 peak.
  {
    Graph empty{};
    const Plan p = Solve(empty);
    assert(p.valid && p.peak_bytes == 0 && VerifyPlan(empty, p));
  }

  // Cycle: 0 -> 1 -> 0
  {
    Graph cyclic{};
    cyclic.nodes.resize(2);
    cyclic.edges = {
        ResourceEdge{.size = KiB(64), .align = 64, .producer = 0, .consumers = {1}},
        ResourceEdge{.size = KiB(64), .align = 64, .producer = 1, .consumers = {0}},
    };
    const Plan p = Solve(cyclic);
    assert(!p.valid);
  }

  // Self-loop
  {
    Graph self_loop{};
    self_loop.nodes.resize(1);
    self_loop.edges = {ResourceEdge{.size = KiB(64), .align = 64, .producer = 0, .consumers = {0}}};
    assert(!Solve(self_loop).valid);
  }

  // Non-power-of-two alignment
  {
    Graph bad_align{};
    bad_align.nodes.resize(2);
    bad_align.edges = {ResourceEdge{.size = KiB(64), .align = 300, .producer = 0, .consumers = {1}}};
    assert(!Solve(bad_align).valid);
  }

  // Out-of-bounds consumer
  {
    Graph oob{};
    oob.nodes.resize(2);
    oob.edges = {ResourceEdge{.size = KiB(64), .align = 64, .producer = 0, .consumers = {5}}};
    assert(!Solve(oob).valid);
  }

  // Size sum overflow
  {
    Graph ovf{};
    ovf.nodes.resize(3);
    ovf.edges = {
        ResourceEdge{.size = std::numeric_limits<uint64_t>::max() - 10, .align = 1, .producer = 0, .consumers = {1}},
        ResourceEdge{.size = 100, .align = 1, .producer = 1, .consumers = {2}},
    };
    assert(!Solve(ovf).valid);
  }
}

// Large graph (> kExactSolverMaxResources): exercises OLLA Algorithm 5 pyramid pre-placement + greedy fallback.
void
TestLargePyramidFallback() {
  // 24-node U-Net / multi-level mip pyramid: 11 down-levels with skip connections + 11 up-levels.
  constexpr uint32_t kLevels = 10;
  const uint32_t num_nodes = 2 * kLevels + 2;
  Graph g{};
  g.nodes.resize(num_nodes);
  for (uint32_t i = 0; i + 1 < num_nodes; ++i) {
    // Main sequential edge
    g.edges.push_back(ResourceEdge{.size = MiB(4), .align = KiB(64), .producer = i, .consumers = {i + 1}});
  }
  // Nested long-span skip connections (pyramid lifetimes like OLLA Figure 6)
  for (uint32_t lvl = 0; lvl < kLevels; ++lvl) {
    const uint32_t src = lvl;
    const uint32_t dst = num_nodes - 1 - lvl;
    g.edges.push_back(ResourceEdge{.size = MiB(2), .align = KiB(64), .producer = src, .consumers = {dst}});
  }

  assert(g.edges.size() > kExactSolverMaxResources);
  const Plan p = Solve(g);
  assert(p.valid);
  assert(!p.exact_solver_used);
  assert(VerifyPlan(g, p));
  // Unaliased = 21*4 + 10*2 = 104 MiB; peak with OLLA reuse must be <= 32 MiB (20 MiB skips + 2*4 MiB ping-pong + slack).
  assert(p.unaliased_bytes == MiB(104));
  assert(p.peak_bytes <= MiB(32));
  assert(p.aliased_pairs > 20);
}

} // namespace

int
main() {
  TestFigure4FragmentationElimination();
  TestDiamondPrecedenceAndBounds();
  TestUpscaleTransientGraph();
  TestAlignmentAndPingPongChain();
  TestFailClosedValidation();
  TestLargePyramidFallback();
  std::puts("host_olla: all tests passed");
  return 0;
}
