// contract: GMLake-inspired GPU buffer free-range pool (mullion_buffer_pool.hpp) reuses and
// coalesces compatible free ranges, respects GPU fences and alignment, isolates incompatible
// memory domains and virgin zeroed vs dirty ranges, bounds idle slabs, and reduces peak reserved
// fragmentation under irregular churn without overlapping any active or in-flight allocations.
#include "../../src/mullion/mullion_buffer_pool.hpp"

#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

using namespace mullion;

namespace {

int failed = 0;

void
check(bool cond, const char *msg) {
  if (!cond) {
    std::fprintf(stderr, "FAIL: %s\n", msg);
    failed++;
  }
}

void
assertNoOverlaps(const std::vector<BufferRangeAllocation> &live) {
  for (size_t i = 0; i < live.size(); ++i) {
    for (size_t j = i + 1; j < live.size(); ++j) {
      if (live[i].slab_id != live[j].slab_id)
        continue;
      const uint64_t a0 = live[i].offset, a1 = a0 + live[i].size;
      const uint64_t b0 = live[j].offset, b1 = b0 + live[j].size;
      check(a1 <= b0 || b1 <= a0, "active/in-flight buffer ranges must never overlap");
    }
  }
}

void
testCoalescingAndReuse() {
  BufferRangePoolConfig cfg{};
  cfg.initial_slab_size = 1ull << 20; // 1 MiB
  cfg.max_slab_size = 4ull << 20;
  cfg.max_pooled_size = 1ull << 20;
  BufferRangePool pool(cfg);

  constexpr uint32_t kPrivate = 32 | 256;
  const uint64_t slab = pool.addSlab(kPrivate, 1ull << 20, 100);

  auto a = pool.tryAllocate(kPrivate, 256ull << 10, 256, false);
  auto b = pool.tryAllocate(kPrivate, 256ull << 10, 256, false);
  auto c = pool.tryAllocate(kPrivate, 256ull << 10, 256, false);
  auto d = pool.tryAllocate(kPrivate, 256ull << 10, 256, false);
  check(a && b && c && d, "four 256 KiB allocations fit inside 1 MiB slab");
  check(pool.freeRangeCount(slab) == 0, "full slab has zero free ranges");

  // Release A and C (non-adjacent): two separate 256 KiB holes -> 512 KiB must miss.
  pool.release(*a, 110);
  pool.release(*c, 110);
  check(pool.freeRangeCount(slab) == 2, "two non-adjacent holes remain distinct");
  check(!pool.tryAllocate(kPrivate, 512ull << 10, 256, false).has_value(),
        "non-adjacent holes cannot satisfy 512 KiB");

  // Release B (between A and C): triggers BOTH left and right coalescing into one 768 KiB range!
  pool.release(*b, 120);
  check(pool.freeRangeCount(slab) == 1, "releasing middle block coalesces left and right neighbors");
  check(pool.stats().coalesce_merges == 2, "middle release performs two merges (left + right)");

  // Now a 640 KiB irregular allocation fits inside the coalesced 768 KiB range with 128 KiB remainder.
  auto big = pool.tryAllocate(kPrivate, 640ull << 10, 256, false);
  check(big.has_value(), "640 KiB allocation succeeds in coalesced 768 KiB hole");
  check(big->slab_id == slab && big->offset == 0 && !big->zeroed,
        "coalesced hole reused at offset 0 and marked dirty");
  check(pool.freeRangeCount(slab) == 1, "remainder 128 KiB kept as one free range");

  // Free D and big -> whole 1 MiB slab coalesces back to 1 empty range.
  pool.release(*d, 130);
  pool.release(*big, 130);
  check(pool.freeRangeCount(slab) == 1, "fully freed slab coalesces to a single range");
  check(pool.stats().active_bytes == 0 && pool.stats().free_bytes == (1ull << 20),
        "byte accounting returns to 0 active / 1 MiB free");
}

void
testFenceRespectAndReclaim() {
  BufferRangePoolConfig cfg{};
  cfg.initial_slab_size = 512ull << 10;
  cfg.max_slab_size = 1ull << 20;
  cfg.max_pooled_size = 512ull << 10;
  BufferRangePool pool(cfg);

  constexpr uint32_t kUpload = 1 | 256;
  const uint64_t slab = pool.addSlab(kUpload, 512ull << 10, 10);

  auto a = pool.tryAllocate(kUpload, 256ull << 10, 256, false);
  auto b = pool.tryAllocate(kUpload, 256ull << 10, 256, false);
  check(a && b, "two 256 KiB buffers fill 512 KiB slab");

  // Retire A at fence 10 and B at fence 12. Neither may be reused while completed_fence < 10.
  pool.retire(*a, 10);
  pool.retire(*b, 12);
  check(pool.stats().active_bytes == 0 && pool.stats().pending_fence_bytes == (512ull << 10),
        "retired buffers tracked as pending_fence_bytes");
  check(!pool.tryAllocate(kUpload, 256ull << 10, 256, false, /*completed_fence=*/9).has_value(),
        "must not reuse retired range before its GPU fence completes");
  check(pool.evictEmptySlabs(10000, 0, true).empty(),
        "slab with pending GPU fences must never be evicted");

  // At fence 10, A becomes available (256 KiB), but B (fence 12) is still protected, so 512 KiB must fail.
  check(!pool.tryAllocate(kUpload, 512ull << 10, 256, false, /*completed_fence=*/10, 20).has_value(),
        "must not coalesce across uncompleted fence 12");
  auto a2 = pool.tryAllocate(kUpload, 256ull << 10, 256, false, /*completed_fence=*/10, 20);
  check(a2 && a2->offset == a->offset, "fence 10 completion unlocks A for reuse");

  // Retire a2 at fence 12 too; once fence 12 completes, both A and B reclaim & coalesce into 512 KiB.
  pool.retire(*a2, 12);
  auto full = pool.tryAllocate(kUpload, 512ull << 10, 256, false, /*completed_fence=*/12, 30);
  check(full && full->slab_id == slab && full->offset == 0 && full->size == (512ull << 10),
        "fence 12 completion reclaims and coalesces full 512 KiB slab");
  pool.release(*full, 40);
  check(pool.evictEmptySlabs(40, 0, true).size() == 1,
        "empty slab with zero pending fences evicts cleanly");
}

void
testAlignmentDomainsAndZeroInit() {
  BufferRangePoolConfig cfg{};
  cfg.initial_slab_size = 1ull << 20;
  cfg.max_slab_size = 2ull << 20;
  cfg.max_pooled_size = 1ull << 20;
  BufferRangePool pool(cfg);

  constexpr uint32_t kPrivate = 32 | 256;
  constexpr uint32_t kShared = 0 | 256;
  constexpr uint32_t kUpload = 1 | 256;

  pool.addSlab(kPrivate, 1ull << 20, 1);
  pool.addSlab(kShared, 1ull << 20, 1);

  // Incompatible domain (kUpload has no slab) must never borrow from kPrivate or kShared.
  check(!pool.tryAllocate(kUpload, 4096, 256, false).has_value(),
        "incompatible domain never borrows from another domain's slab");

  // Alignment stress: odd sizes and alignments (256B, 4 KiB, 64 KiB, non-power-of-two 300B).
  auto tiny = pool.tryAllocate(kPrivate, 13, 16, true);
  check(tiny && tiny->size == 256 && (tiny->offset % 256) == 0 && tiny->zeroed,
        "minimum size & 256B alignment respected on virgin range");

  auto aligned4k = pool.tryAllocate(kPrivate, 300, 4096, true);
  check(aligned4k && (aligned4k->offset % 4096) == 0 && aligned4k->size == 4096 && aligned4k->zeroed,
        "4 KiB alignment splits prefix cleanly and aligns offset");

  auto aligned64k = pool.tryAllocate(kPrivate, 1000, 65536, true);
  check(aligned64k && (aligned64k->offset % 65536) == 0 && aligned64k->size == 65536 && aligned64k->zeroed,
        "64 KiB alignment respected");

  // Release tiny and aligned4k: both become dirty.
  // A caller with require_zeroed=true must NOT receive dirty ranges.
  pool.release(*tiny, 2);
  pool.release(*aligned4k, 2);
  auto clean_req = pool.tryAllocate(kPrivate, 256, 256, /*require_zeroed=*/true);
  check(clean_req && clean_req->zeroed && clean_req->offset != tiny->offset,
        "require_zeroed never returns previously freed dirty memory");

  // A caller with require_zeroed=false prefers exact-fit dirty range (tiny) first, preserving virgin space.
  auto dirty_reuse = pool.tryAllocate(kPrivate, 256, 256, /*require_zeroed=*/false);
  check(dirty_reuse && !dirty_reuse->zeroed && dirty_reuse->offset == tiny->offset,
        "dirty-tolerant caller reuses exact-fit dirty hole before consuming virgin space");

  // Oversized request (> max_pooled_size) cleanly bypasses the pool.
  check(!pool.tryAllocate(kPrivate, 2ull << 20, 256, false).has_value(),
        "oversized buffer bypasses pool");
}

void
testAgingAndPressurePurge() {
  BufferRangePoolConfig cfg{};
  cfg.initial_slab_size = 1ull << 20;
  cfg.max_slab_size = 1ull << 20;
  cfg.max_pooled_size = 1ull << 20;
  cfg.max_idle_bytes = 2ull << 20;
  cfg.idle_age_ms = 2000;
  BufferRangePool pool(cfg);

  constexpr uint32_t kPrivate = 32 | 256;
  const uint64_t s1 = pool.addSlab(kPrivate, 1ull << 20, 1000);
  const uint64_t s2 = pool.addSlab(kPrivate, 1ull << 20, 1500);
  const uint64_t s3 = pool.addSlab(kPrivate, 1ull << 20, 2000);
  (void)s2;
  (void)s3;

  // 3 MiB empty > 2 MiB cap: oldest slab (s1) evicted even before idle_age_ms expires.
  auto ev_cap = pool.evictEmptySlabs(2100, cfg.idle_age_ms, false);
  check(ev_cap.size() == 1 && ev_cap[0].slab_id == s1,
        "idle byte cap evicts oldest empty slab first");

  // At t=3600, s2 (empty since 1500, age=2100 >= 2000) ages out while s3 (age=1600) stays warm.
  auto ev_age = pool.evictEmptySlabs(3600, cfg.idle_age_ms, false);
  check(ev_age.size() == 1 && ev_age[0].slab_id == s2,
        "idle age evicts only expired empty slabs");

  // Memory pressure force_all evicts remaining empty slab immediately.
  auto ev_all = pool.evictEmptySlabs(3600, 0, true);
  check(ev_all.size() == 1 && pool.stats().slab_count == 0 && pool.stats().reserved_bytes == 0,
        "force_all purges all remaining empty slabs");
}

void
testIrregularChurnFragmentation() {
  // Simulate irregular multi-size GPU buffer churn across 3 frames in flight with fence retirement.
  // Compare peak reserved bytes of BufferRangePool vs naive non-coalescing exact-size bucket pooling.
  BufferRangePoolConfig cfg{};
  cfg.initial_slab_size = 4ull << 20;
  cfg.max_slab_size = 16ull << 20;
  cfg.max_pooled_size = 4ull << 20;
  BufferRangePool pool(cfg);

  constexpr uint32_t kPrivate = 32 | 256;
  std::mt19937_64 rng(0x6D6C616B65ull);

  struct LiveEntry {
    BufferRangeAllocation alloc;
    uint64_t size_bucket;
  };
  std::vector<LiveEntry> live;
  std::vector<LiveEntry> pending_check; // also verify no overlap with fence-pending ranges!
  std::vector<std::pair<uint64_t, BufferRangeAllocation>> pending_shadow;

  // Naive exact-size-only pool baseline (no splitting, no coalescing).
  std::unordered_map<uint64_t, uint64_t> naive_free_counts;
  uint64_t naive_reserved = 0;

  uint64_t fence = 1;
  uint64_t completed_fence = 0;
  uint64_t now_ms = 100;

  // Irregular sizes from 4 KiB to 1.5 MiB (in 4 KiB steps) mimicking dynamic vertex/index/compute buffers.
  std::uniform_int_distribution<uint64_t> pages_dist(1, 384);
  std::uniform_int_distribution<int> align_exp(8, 12); // 256B .. 4 KiB

  for (int step = 0; step < 1200; ++step) {
    now_ms += 4;
    if (step % 15 == 0) {
      fence++;
      if (fence > 3) {
        completed_fence = fence - 3;
        pool.reclaim(completed_fence, now_ms);
        std::erase_if(pending_shadow, [completed_fence](const auto &p) { return p.first <= completed_fence; });
      }
    }

    // Allocate or retire to maintain ~24-40 live irregular buffers (~12-20 MiB active working set).
    const bool should_alloc = live.size() < 24 || (live.size() < 40 && (rng() & 1));
    if (should_alloc) {
      uint64_t req_size = pages_dist(rng) * 4096ull;
      uint64_t req_align = 1ull << align_exp(rng);
      auto alloc = pool.tryAllocate(kPrivate, req_size, req_align, false, completed_fence, now_ms);
      if (!alloc) {
        auto [aligned_sz, eff_align] = pool.computeRequest(req_size, req_align);
        uint64_t slab_sz = pool.chooseSlabSize(kPrivate, aligned_sz, eff_align);
        uint64_t sid = pool.addSlab(kPrivate, slab_sz, now_ms);
        alloc = pool.allocateFromNewSlab(sid, req_size, req_align);
      }
      check(alloc.has_value(), "churn allocation succeeded");
      check((alloc->offset % req_align) == 0, "churn allocation respects alignment");
      live.push_back({*alloc, req_size});

      // Update naive exact-size pool baseline.
      if (naive_free_counts[req_size] > 0)
        naive_free_counts[req_size]--;
      else
        naive_reserved += req_size;
    } else {
      size_t idx = rng() % live.size();
      LiveEntry victim = live[idx];
      live[idx] = live.back();
      live.pop_back();

      pool.retire(victim.alloc, fence);
      pending_shadow.push_back({fence, victim.alloc});
      naive_free_counts[victim.size_bucket]++;
    }

    if (step % 50 == 0) {
      std::vector<BufferRangeAllocation> all_occupied;
      all_occupied.reserve(live.size() + pending_shadow.size());
      for (const auto &e : live)
        all_occupied.push_back(e.alloc);
      for (const auto &p : pending_shadow)
        all_occupied.push_back(p.second);
      assertNoOverlaps(all_occupied);
    }
  }

  // Drain all live & pending buffers.
  for (const auto &e : live)
    pool.retire(e.alloc, fence + 1);
  pool.reclaim(fence + 1, now_ms + 10);

  const auto st = pool.stats();
  check(st.active_bytes == 0 && st.pending_fence_bytes == 0 && st.free_bytes == st.reserved_bytes,
        "all churn memory cleanly accounted after drain");
  check(st.coalesce_merges > 100, "churn workload exercised heavy coalescing");
  check(st.alloc_hits > st.alloc_misses * 5, "churn workload achieved high range reuse hit rate");
  check(st.peak_reserved_bytes < naive_reserved / 2,
        "coalescing range pool uses <50% of naive non-coalescing exact-size pool peak memory");

  std::printf(
      "host_buffer_pool churn: peak_active=%.1f MiB, gmlake_peak_reserved=%.1f MiB (util=%.1f%%), "
      "naive_exact_reserved=%.1f MiB, hits=%llu, misses=%llu, merges=%llu, splits=%llu\n",
      double(st.peak_active_bytes) / (1024.0 * 1024.0),
      double(st.peak_reserved_bytes) / (1024.0 * 1024.0),
      st.peak_utilization_ratio() * 100.0,
      double(naive_reserved) / (1024.0 * 1024.0),
      (unsigned long long)st.alloc_hits,
      (unsigned long long)st.alloc_misses,
      (unsigned long long)st.coalesce_merges,
      (unsigned long long)st.splits
  );
}

} // namespace

int
main() {
  testCoalescingAndReuse();
  testFenceRespectAndReclaim();
  testAlignmentDomainsAndZeroInit();
  testAgingAndPressurePurge();
  testIrregularChurnFragmentation();
  if (failed) {
    std::fprintf(stderr, "host_buffer_pool: %d checks failed\n", failed);
    return 1;
  }
  std::printf("host_buffer_pool: all checks passed\n");
  return 0;
}
