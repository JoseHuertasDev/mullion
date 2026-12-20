/*
 * Copyright 2026 BlackWine contributors
 *
 * This library is free software; you can redistribute it and/or
 * modify it under the terms of the GNU Lesser General Public
 * License as published by the Free Software Foundation; either
 * version 2.1 of the License, or (at your option) any later version.
 *
 * This library is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the GNU
 * Lesser General Public License for more details.
 *
 * You should have received a copy of the GNU Lesser General Public
 * License along with this library; if not, write to the Free Software
 * Foundation, Inc., 51 Franklin St, Fifth Floor, Boston, MA 02110-1301, USA
 */

#pragma once

#include <algorithm>
#include <cassert>
#include <cstdint>
#include <limits>
#include <map>
#include <optional>
#include <set>
#include <tuple>
#include <unordered_map>
#include <vector>

namespace mullion {

// GMLake-inspired (ASPLOS '24, arXiv:2401.08156) GPU buffer range pool and coalescing allocator.
//
// Metal does not expose CUDA-style cuMemAddressReserve/cuMemMap virtual memory stitching over
// arbitrary non-contiguous pages for general buffers with texture-buffer views and CPU mappings.
// Instead, this allocator adapts GMLake's caching, best-fit selection, splitting, and free-range
// coalescing onto compatible MTLHeapTypePlacement slabs:
//   - Compatible buffers (matching storage/cache/hazard domain) share resident placement slabs.
//   - Freed ranges stay retired until their GPU fences complete, then immediately coalesce with
//     adjacent left/right free ranges so larger irregular requests reuse fragmented holes.
//   - Clean (virgin kernel-zeroed) ranges are tracked separately from dirty (previously used)
//     ranges so callers requiring D3D12 zero-initialization never observe stale bytes, while
//     dirty-tolerant callers prefer dirty ranges first to preserve virgin zeroed space.
//   - Textures and per-frame render temporaries are explicitly excluded from this pool.

struct BufferRangePoolConfig {
  uint64_t min_alignment = 256;
  uint64_t min_allocation_size = 256;
  uint64_t max_pooled_size = 16ull << 20;      // 16 MiB: larger buffers stay standalone
  uint64_t initial_slab_size = 4ull << 20;     // 4 MiB initial slab per domain
  uint64_t max_slab_size = 32ull << 20;        // 32 MiB cap per slab
  uint64_t slab_granularity = 64ull << 10;     // 64 KiB Metal/D3D12 heap alignment
  uint64_t max_idle_bytes = 256ull << 20;      // cap on empty slabs kept warm
  uint64_t idle_age_ms = 2000;                 // matches TexturePool 2s idle grace
};

struct BufferRangeAllocation {
  uint64_t slab_id = 0;
  uint64_t offset = 0;
  uint64_t size = 0;
  uint32_t domain = 0;
  bool zeroed = false;

  explicit operator bool() const noexcept { return slab_id != 0 && size != 0; }
};

struct BufferRangePoolStats {
  uint64_t reserved_bytes = 0;
  uint64_t active_bytes = 0;
  uint64_t pending_fence_bytes = 0;
  uint64_t free_bytes = 0;
  uint64_t peak_reserved_bytes = 0;
  uint64_t peak_active_bytes = 0;
  uint64_t slab_count = 0;
  uint64_t empty_slab_count = 0;
  uint64_t alloc_hits = 0;
  uint64_t alloc_misses = 0;
  uint64_t exact_hits = 0;
  uint64_t splits = 0;
  uint64_t coalesce_merges = 0;
  uint64_t fence_reclaims = 0;
  uint64_t slabs_created = 0;
  uint64_t slabs_destroyed = 0;

  // GMLake Section 5.1 fragmentation metric: 1 - (active / reserved)
  double fragmentation_ratio() const noexcept {
    if (!reserved_bytes)
      return 0.0;
    return 1.0 - double(active_bytes) / double(reserved_bytes);
  }

  double peak_utilization_ratio() const noexcept {
    if (!peak_reserved_bytes)
      return 1.0;
    return double(peak_active_bytes) / double(peak_reserved_bytes);
  }
};

class BufferRangePool {
public:
  explicit BufferRangePool(BufferRangePoolConfig config = {}) : config_(normalizeConfig(config)) {}

  const BufferRangePoolConfig &config() const noexcept { return config_; }

  static uint64_t alignUp(uint64_t value, uint64_t alignment) noexcept {
    if (alignment <= 1)
      return value;
    uint64_t rem = value % alignment;
    if (!rem)
      return value;
    uint64_t add = alignment - rem;
    if (value > std::numeric_limits<uint64_t>::max() - add)
      return std::numeric_limits<uint64_t>::max();
    return value + add;
  }

  static uint64_t normalizeAlignment(uint64_t alignment, uint64_t min_alignment) noexcept {
    uint64_t a = std::max<uint64_t>(alignment, std::max<uint64_t>(min_alignment, 1));
    // Round up to next power of two when possible to satisfy hardware alignment rules.
    if (a > (1ull << 62))
      return a;
    if ((a & (a - 1)) != 0) {
      uint64_t p = 1;
      while (p < a)
        p <<= 1;
      a = p;
    }
    return a;
  }

  // Returns normalized (alloc_size, alignment) or {0, 0} if not eligible for pooling.
  std::pair<uint64_t, uint64_t>
  computeRequest(uint64_t size, uint64_t alignment) const noexcept {
    if (!size)
      return {0, 0};
    uint64_t eff_align = normalizeAlignment(alignment, config_.min_alignment);
    uint64_t min_size = std::max<uint64_t>(size, config_.min_allocation_size);
    uint64_t alloc_size = alignUp(min_size, eff_align);
    if (alloc_size == std::numeric_limits<uint64_t>::max() || alloc_size > config_.max_pooled_size)
      return {0, 0};
    return {alloc_size, eff_align};
  }

  // Computes the next adaptive slab size for `domain` that can hold at least `alloc_size`.
  uint64_t
  chooseSlabSize(uint32_t domain, uint64_t alloc_size, uint64_t alignment, uint64_t max_allowed_size = UINT64_MAX) const {
    uint64_t cap = std::min(config_.max_slab_size, max_allowed_size);
    uint64_t eff_align = normalizeAlignment(alignment, config_.min_alignment);
    uint64_t min_fit = alignUp(std::max(alloc_size, eff_align), config_.slab_granularity);
    if (min_fit > cap)
      return 0;

    uint64_t domain_slabs = 0;
    if (auto it = domains_.find(domain); it != domains_.end())
      domain_slabs = it->second.total_slabs_created;

    uint64_t target = config_.initial_slab_size;
    for (uint64_t i = 0; i < domain_slabs && target < cap; ++i) {
      if (target > cap / 2) {
        target = cap;
        break;
      }
      target <<= 1;
    }
    target = std::max(target, min_fit);
    if (alloc_size <= cap / 2)
      target = std::max(target, alignUp(alloc_size * 2, config_.slab_granularity));
    target = std::min(target, cap);
    return alignUp(target, config_.slab_granularity) <= cap
               ? alignUp(target, config_.slab_granularity)
               : (cap / config_.slab_granularity) * config_.slab_granularity;
  }

  // Registers a newly backed virgin (kernel-zeroed) slab of `slab_size` bytes for `domain`.
  uint64_t
  addSlab(uint32_t domain, uint64_t slab_size, uint64_t now_ms = 0) {
    assert(slab_size >= config_.min_allocation_size);
    uint64_t id = next_slab_id_++;
    auto &dom = domains_[domain];
    dom.total_slabs_created++;

    Slab slab{};
    slab.id = id;
    slab.domain = domain;
    slab.size = slab_size;
    slab.free_bytes = slab_size;
    slab.empty_since_ms = now_ms ? now_ms : 1;
    slab.free_by_offset.emplace(0, FreeRange{slab_size, true});

    slabs_.emplace(id, std::move(slab));
    insertSizeIndex(dom, id, 0, slab_size, true);

    stats_.reserved_bytes += slab_size;
    stats_.free_bytes += slab_size;
    stats_.peak_reserved_bytes = std::max(stats_.peak_reserved_bytes, stats_.reserved_bytes);
    stats_.slab_count++;
    stats_.empty_slab_count++;
    stats_.slabs_created++;
    return id;
  }

  // Attempts to allocate a compatible range from existing slabs (reclaiming completed fences if needed).
  std::optional<BufferRangeAllocation>
  tryAllocate(
      uint32_t domain, uint64_t size, uint64_t alignment = 256, bool require_zeroed = false,
      uint64_t completed_fence = 0, uint64_t now_ms = 0
  ) {
    auto [alloc_size, eff_align] = computeRequest(size, alignment);
    if (!alloc_size)
      return std::nullopt;

    if (auto found = tryAllocateInternal(domain, alloc_size, eff_align, require_zeroed)) {
      stats_.alloc_hits++;
      return found;
    }

    // Before reporting a miss, reclaim any pending fence-retired ranges that have completed.
    if (!pending_fences_.empty() && pending_fences_.begin()->first <= completed_fence) {
      reclaim(completed_fence, now_ms);
      if (auto found = tryAllocateInternal(domain, alloc_size, eff_align, require_zeroed)) {
        stats_.alloc_hits++;
        return found;
      }
    }

    stats_.alloc_misses++;
    return std::nullopt;
  }

  // Allocates directly from a newly created slab without double-counting an alloc_hit after a miss.
  std::optional<BufferRangeAllocation>
  allocateFromNewSlab(uint64_t slab_id, uint64_t size, uint64_t alignment = 256) {
    auto [alloc_size, eff_align] = computeRequest(size, alignment);
    if (!alloc_size)
      return std::nullopt;
    auto slab_it = slabs_.find(slab_id);
    if (slab_it == slabs_.end())
      return std::nullopt;
    Slab &slab = slab_it->second;
    auto range_it = slab.free_by_offset.begin();
    if (range_it == slab.free_by_offset.end())
      return std::nullopt;
    uint64_t aligned_offset = alignUp(range_it->first, eff_align);
    if (aligned_offset == std::numeric_limits<uint64_t>::max())
      return std::nullopt;
    uint64_t prefix = aligned_offset - range_it->first;
    if (prefix > range_it->second.size || range_it->second.size - prefix < alloc_size)
      return std::nullopt;
    return commitRange(domains_.at(slab.domain), slab_id, range_it->first, aligned_offset, alloc_size);
  }

  // Retires an active range behind a monotonic GPU fence value.
  // The range is withheld from reuse and coalescing until reclaim(completed_fence >= fence_value).
  void
  retire(const BufferRangeAllocation &alloc, uint64_t fence_value) {
    if (!alloc)
      return;
    auto slab_it = slabs_.find(alloc.slab_id);
    assert(slab_it != slabs_.end());
    Slab &slab = slab_it->second;
    assert(slab.domain == alloc.domain);
    assert(slab.active_bytes >= alloc.size);

    slab.active_bytes -= alloc.size;
    slab.pending_bytes += alloc.size;
    stats_.active_bytes -= alloc.size;
    stats_.pending_fence_bytes += alloc.size;
    pending_fences_.emplace(fence_value, alloc);
  }

  // Reclaims all fence-retired ranges whose fence_value <= completed_fence and coalesces them.
  size_t
  reclaim(uint64_t completed_fence, uint64_t now_ms = 0) {
    size_t count = 0;
    auto it = pending_fences_.begin();
    while (it != pending_fences_.end() && it->first <= completed_fence) {
      BufferRangeAllocation alloc = it->second;
      it = pending_fences_.erase(it);
      releaseInternal(alloc, /*from_pending=*/true, /*preserve_zeroed=*/false, now_ms);
      stats_.fence_reclaims++;
      count++;
    }
    return count;
  }

  // Immediately releases an active range whose GPU work has already completed (e.g. inside
  // D3D12's EndAfterWorkInFlight callback). Coalesces with adjacent left/right free ranges.
  void
  release(const BufferRangeAllocation &alloc, uint64_t now_ms = 0, bool preserve_zeroed = false) {
    if (!alloc)
      return;
    releaseInternal(alloc, /*from_pending=*/false, preserve_zeroed, now_ms);
  }

  struct EvictedSlab {
    uint64_t slab_id = 0;
    uint32_t domain = 0;
    uint64_t size = 0;
  };

  // Evicts empty slabs (zero active and zero pending-fence bytes) that are either older than
  // `max_age_ms`, exceed `max_idle_bytes`, or all empty slabs when `force_all` is true.
  // Optionally restricted to a single domain (e.g. evicting dirty empty slabs before creating a
  // fresh zeroed slab).
  std::vector<EvictedSlab>
  evictEmptySlabs(
      uint64_t now_ms, uint64_t max_age_ms, bool force_all = false, std::optional<uint32_t> only_domain = std::nullopt
  ) {
    std::vector<uint64_t> candidates;
    uint64_t total_empty_bytes = 0;

    for (const auto &[id, slab] : slabs_) {
      if (slab.active_bytes != 0 || slab.pending_bytes != 0)
        continue;
      if (only_domain && slab.domain != *only_domain)
        continue;
      total_empty_bytes += slab.size;
      candidates.push_back(id);
    }

    // Evict oldest empty slabs first.
    std::sort(candidates.begin(), candidates.end(), [this](uint64_t a, uint64_t b) {
      const Slab &sa = slabs_.at(a);
      const Slab &sb = slabs_.at(b);
      if (sa.empty_since_ms != sb.empty_since_ms)
        return sa.empty_since_ms < sb.empty_since_ms;
      return a < b;
    });

    std::vector<EvictedSlab> evicted;
    for (uint64_t id : candidates) {
      const Slab &slab = slabs_.at(id);
      bool aged = !max_age_ms || (now_ms >= slab.empty_since_ms && now_ms - slab.empty_since_ms >= max_age_ms);
      bool over_cap = total_empty_bytes > config_.max_idle_bytes;
      if (!force_all && !aged && !over_cap)
        continue;

      total_empty_bytes -= slab.size;
      evicted.push_back(EvictedSlab{slab.id, slab.domain, slab.size});
      removeEmptySlab(id);
    }
    return evicted;
  }

  // Earliest timestamp among currently empty slabs (0 when none are empty).
  uint64_t
  oldestEmptyTimestamp() const noexcept {
    uint64_t oldest = 0;
    for (const auto &[_, slab] : slabs_) {
      if (slab.active_bytes == 0 && slab.pending_bytes == 0) {
        if (!oldest || slab.empty_since_ms < oldest)
          oldest = slab.empty_since_ms;
      }
    }
    return oldest;
  }

  bool
  hasEmptyDirtySlab(uint32_t domain) const noexcept {
    for (const auto &[_, slab] : slabs_) {
      if (slab.domain != domain || slab.active_bytes != 0 || slab.pending_bytes != 0)
        continue;
      if (slab.free_by_offset.size() == 1 && !slab.free_by_offset.begin()->second.zeroed)
        return true;
    }
    return false;
  }

  size_t
  freeRangeCount(uint64_t slab_id) const noexcept {
    auto it = slabs_.find(slab_id);
    return it == slabs_.end() ? 0 : it->second.free_by_offset.size();
  }

  const BufferRangePoolStats &stats() const noexcept { return stats_; }

private:
  struct FreeRange {
    uint64_t size = 0;
    bool zeroed = false;
  };

  struct FreeRangeKey {
    uint64_t size = 0;
    uint64_t slab_id = 0;
    uint64_t offset = 0;

    bool operator<(const FreeRangeKey &o) const noexcept {
      return std::tie(size, slab_id, offset) < std::tie(o.size, o.slab_id, o.offset);
    }
  };

  struct DomainIndex {
    std::set<FreeRangeKey> dirty_by_size;
    std::set<FreeRangeKey> clean_by_size;
    uint64_t total_slabs_created = 0;
  };

  struct Slab {
    uint64_t id = 0;
    uint32_t domain = 0;
    uint64_t size = 0;
    uint64_t active_bytes = 0;
    uint64_t pending_bytes = 0;
    uint64_t free_bytes = 0;
    uint64_t empty_since_ms = 0;
    std::map<uint64_t, FreeRange> free_by_offset;
  };

  static BufferRangePoolConfig
  normalizeConfig(BufferRangePoolConfig cfg) noexcept {
    cfg.min_alignment = normalizeAlignment(cfg.min_alignment, 16);
    cfg.min_allocation_size = alignUp(std::max<uint64_t>(cfg.min_allocation_size, cfg.min_alignment), cfg.min_alignment);
    cfg.slab_granularity = normalizeAlignment(cfg.slab_granularity, cfg.min_alignment);
    cfg.max_slab_size = alignUp(std::max(cfg.max_slab_size, cfg.slab_granularity), cfg.slab_granularity);
    cfg.initial_slab_size =
        std::min(cfg.max_slab_size, alignUp(std::max(cfg.initial_slab_size, cfg.slab_granularity), cfg.slab_granularity));
    cfg.max_pooled_size = std::min(cfg.max_pooled_size, cfg.max_slab_size);
    return cfg;
  }

  static void
  insertSizeIndex(DomainIndex &dom, uint64_t slab_id, uint64_t offset, uint64_t size, bool zeroed) {
    auto &index = zeroed ? dom.clean_by_size : dom.dirty_by_size;
    index.insert(FreeRangeKey{size, slab_id, offset});
  }

  static void
  eraseSizeIndex(DomainIndex &dom, uint64_t slab_id, uint64_t offset, uint64_t size, bool zeroed) {
    auto &index = zeroed ? dom.clean_by_size : dom.dirty_by_size;
    index.erase(FreeRangeKey{size, slab_id, offset});
  }

  std::optional<BufferRangeAllocation>
  searchIndexBestFit(
      DomainIndex &dom, std::set<FreeRangeKey> &index, uint64_t alloc_size, uint64_t alignment, bool exact_only
  ) {
    auto probe = [&](std::set<FreeRangeKey>::iterator it, size_t max_probe) -> std::optional<BufferRangeAllocation> {
      for (size_t probed = 0; it != index.end() && probed < max_probe; ++it, ++probed) {
        if (exact_only && it->size != alloc_size)
          break;
        uint64_t aligned_offset = alignUp(it->offset, alignment);
        if (aligned_offset == std::numeric_limits<uint64_t>::max())
          continue;
        uint64_t prefix = aligned_offset - it->offset;
        if (prefix > it->size || it->size - prefix < alloc_size)
          continue;
        return commitRange(dom, it->slab_id, it->offset, aligned_offset, alloc_size);
      }
      return std::nullopt;
    };

    constexpr size_t kMaxProbe = 64;
    if (auto found = probe(index.lower_bound(FreeRangeKey{alloc_size, 0, 0}), kMaxProbe))
      return found;

    // Any free range of size >= alloc_size + alignment - 1 is guaranteed to satisfy `alignment`
    // regardless of its starting offset, so jump directly there in O(log N) if the tight probe missed.
    if (!exact_only && alignment > 1 && alloc_size <= std::numeric_limits<uint64_t>::max() - (alignment - 1)) {
      uint64_t guaranteed_size = alloc_size + (alignment - 1);
      return probe(index.lower_bound(FreeRangeKey{guaranteed_size, 0, 0}), 4);
    }
    return std::nullopt;
  }

  std::optional<BufferRangeAllocation>
  tryAllocateInternal(uint32_t domain, uint64_t alloc_size, uint64_t alignment, bool require_zeroed) {
    auto dom_it = domains_.find(domain);
    if (dom_it == domains_.end())
      return std::nullopt;
    DomainIndex &dom = dom_it->second;

    if (require_zeroed)
      return searchIndexBestFit(dom, dom.clean_by_size, alloc_size, alignment, /*exact_only=*/false);

    // GMLake-style preference: exact match in dirty pool first, then best-fit dirty pool,
    // then clean (virgin zeroed) pool so zeroed memory is preserved as long as possible.
    if (auto exact = searchIndexBestFit(dom, dom.dirty_by_size, alloc_size, alignment, /*exact_only=*/true)) {
      stats_.exact_hits++;
      return exact;
    }
    if (auto dirty = searchIndexBestFit(dom, dom.dirty_by_size, alloc_size, alignment, /*exact_only=*/false))
      return dirty;
    return searchIndexBestFit(dom, dom.clean_by_size, alloc_size, alignment, /*exact_only=*/false);
  }

  BufferRangeAllocation
  commitRange(DomainIndex &dom, uint64_t slab_id, uint64_t range_offset, uint64_t aligned_offset, uint64_t alloc_size) {
    Slab &slab = slabs_.at(slab_id);
    auto range_it = slab.free_by_offset.find(range_offset);
    assert(range_it != slab.free_by_offset.end());
    FreeRange range = range_it->second;

    const bool was_empty = (slab.active_bytes == 0 && slab.pending_bytes == 0);
    eraseSizeIndex(dom, slab_id, range_offset, range.size, range.zeroed);
    slab.free_by_offset.erase(range_it);

    uint64_t prefix = aligned_offset - range_offset;
    uint64_t suffix_offset = aligned_offset + alloc_size;
    uint64_t range_end = range_offset + range.size;
    uint64_t suffix = range_end - suffix_offset;

    uint64_t reserved_size = alloc_size;
    // Absorb tiny tail splinters smaller than min_allocation_size to avoid unusable holes.
    if (suffix > 0 && suffix < config_.min_allocation_size) {
      reserved_size += suffix;
      suffix = 0;
    }

    if (prefix > 0) {
      slab.free_by_offset.emplace(range_offset, FreeRange{prefix, range.zeroed});
      insertSizeIndex(dom, slab_id, range_offset, prefix, range.zeroed);
      stats_.splits++;
    }
    if (suffix > 0) {
      slab.free_by_offset.emplace(suffix_offset, FreeRange{suffix, range.zeroed});
      insertSizeIndex(dom, slab_id, suffix_offset, suffix, range.zeroed);
      stats_.splits++;
    }

    slab.active_bytes += reserved_size;
    slab.free_bytes -= reserved_size;
    if (was_empty) {
      slab.empty_since_ms = 0;
      stats_.empty_slab_count--;
    }

    stats_.active_bytes += reserved_size;
    stats_.free_bytes -= reserved_size;
    stats_.peak_active_bytes = std::max(stats_.peak_active_bytes, stats_.active_bytes);

    return BufferRangeAllocation{slab_id, aligned_offset, reserved_size, slab.domain, range.zeroed};
  }

  void
  releaseInternal(const BufferRangeAllocation &alloc, bool from_pending, bool preserve_zeroed, uint64_t now_ms) {
    auto slab_it = slabs_.find(alloc.slab_id);
    assert(slab_it != slabs_.end());
    Slab &slab = slab_it->second;
    assert(slab.domain == alloc.domain);
    DomainIndex &dom = domains_.at(slab.domain);

    if (from_pending) {
      assert(slab.pending_bytes >= alloc.size);
      slab.pending_bytes -= alloc.size;
      stats_.pending_fence_bytes -= alloc.size;
    } else {
      assert(slab.active_bytes >= alloc.size);
      slab.active_bytes -= alloc.size;
      stats_.active_bytes -= alloc.size;
    }

    uint64_t start = alloc.offset;
    uint64_t size = alloc.size;
    bool zeroed = preserve_zeroed && alloc.zeroed;

    auto next = slab.free_by_offset.lower_bound(start);
    assert(next == slab.free_by_offset.end() || start + size <= next->first);

    // Coalesce with left neighbor when contiguous.
    if (next != slab.free_by_offset.begin()) {
      auto prev = std::prev(next);
      assert(prev->first + prev->second.size <= start);
      if (prev->first + prev->second.size == start) {
        eraseSizeIndex(dom, slab.id, prev->first, prev->second.size, prev->second.zeroed);
        start = prev->first;
        size += prev->second.size;
        zeroed = zeroed && prev->second.zeroed;
        slab.free_by_offset.erase(prev);
        stats_.coalesce_merges++;
      }
    }

    // Coalesce with right neighbor when contiguous.
    if (next != slab.free_by_offset.end() && start + size == next->first) {
      eraseSizeIndex(dom, slab.id, next->first, next->second.size, next->second.zeroed);
      size += next->second.size;
      zeroed = zeroed && next->second.zeroed;
      slab.free_by_offset.erase(next);
      stats_.coalesce_merges++;
    }

    slab.free_by_offset.emplace(start, FreeRange{size, zeroed});
    insertSizeIndex(dom, slab.id, start, size, zeroed);

    slab.free_bytes += alloc.size;
    stats_.free_bytes += alloc.size;

    if (slab.active_bytes == 0 && slab.pending_bytes == 0) {
      slab.empty_since_ms = now_ms ? now_ms : 1;
      stats_.empty_slab_count++;
    }
  }

  void
  removeEmptySlab(uint64_t slab_id) {
    auto it = slabs_.find(slab_id);
    assert(it != slabs_.end());
    Slab &slab = it->second;
    assert(slab.active_bytes == 0 && slab.pending_bytes == 0);
    DomainIndex &dom = domains_.at(slab.domain);

    for (const auto &[offset, range] : slab.free_by_offset)
      eraseSizeIndex(dom, slab.id, offset, range.size, range.zeroed);

    stats_.reserved_bytes -= slab.size;
    stats_.free_bytes -= slab.free_bytes;
    stats_.slab_count--;
    stats_.empty_slab_count--;
    stats_.slabs_destroyed++;
    slabs_.erase(it);
  }

  BufferRangePoolConfig config_;
  uint64_t next_slab_id_ = 1;
  std::unordered_map<uint64_t, Slab> slabs_;
  std::unordered_map<uint32_t, DomainIndex> domains_;
  std::multimap<uint64_t, BufferRangeAllocation> pending_fences_;
  BufferRangePoolStats stats_{};
};

} // namespace mullion
