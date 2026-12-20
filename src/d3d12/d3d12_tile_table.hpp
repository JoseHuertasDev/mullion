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
#include <cstdint>
#include <limits>
#include <optional>
#include <vector>

namespace mullion {

// Per-tile physical mapping entry in a reserved resource's virtual-texture page table.
// `touch_gen` occupies the 4 bytes of struct tail padding after `heap_id` + `heap_tile`.
struct TileMappingEntry {
  uint64_t heap_id = 0;   // 0 = NULL / unmapped; nonzero = unique monotonic MTLD3D12Heap id
  uint32_t heap_tile = 0; // tile offset inside the backing heap
  uint32_t touch_gen = 0; // per-call staging generation for O(k) overlap & net-diff tracking

  constexpr bool
  mapped() const noexcept {
    return heap_id != 0;
  }

  constexpr bool
  same_mapping(const TileMappingEntry &other) const noexcept {
    return heap_id == other.heap_id && (!heap_id || heap_tile == other.heap_tile);
  }
};
static_assert(sizeof(TileMappingEntry) == 16);

// Tile placement in Metal coordinates (decoupled from winemetal.h so host tests build standalone).
struct TilePlacement {
  uint32_t x = 0;
  uint32_t y = 0;
  uint32_t z = 0;
  uint32_t level = 0;
  uint32_t slice = 0;
};

// Coalesced differential mapping operation produced for UpdateTileMappings.
struct TileUpdateOp {
  bool map = false; // false = unmap (NULL), true = map to heap_tile
  uint32_t x = 0;
  uint32_t y = 0;
  uint32_t z = 0;
  uint32_t width = 1;
  uint32_t level = 0;
  uint32_t slice = 0;
  uint32_t heap_tile = 0;
};

// Coalesced differential mapping copy operation produced for CopyTileMappings.
struct TileCopyOp {
  uint32_t src_x = 0;
  uint32_t src_y = 0;
  uint32_t src_z = 0;
  uint32_t width = 1;
  uint32_t src_level = 0;
  uint32_t src_slice = 0;
  uint32_t dst_x = 0;
  uint32_t dst_y = 0;
  uint32_t dst_z = 0;
  uint32_t dst_level = 0;
  uint32_t dst_slice = 0;
};

struct TileUpdateResult {
  std::vector<TileUpdateOp> ops;
  uint32_t tiles_examined = 0;
  uint32_t tiles_changed = 0;
  uint32_t tiles_elided = 0;
  bool any_mapped = false;   // at least one tile emitted as a Map op
  bool needs_settle = false; // at least one mapped->unmapped transition without a trailing Map op
};

struct TileCopyResult {
  std::vector<TileCopyOp> ops;
  uint32_t tiles_examined = 0;
  uint32_t tiles_changed = 0;
  uint32_t tiles_elided = 0;
  bool any_unmapped = false; // at least one tile transitioned from mapped to unmapped
};

// Virtual-texture page table for a D3D12 reserved resource (texture or buffer).
// Tracks exact partial residency (resident tile count, per-tile (heap_id, heap_tile) bindings),
// resolves intra-call overlapping updates with D3D12 last-writer-wins semantics, elides redundant
// no-op updates/copies, and coalesces contiguous x-runs before submitting to Metal.
class TilePageTable {
  std::vector<TileMappingEntry> entries_;
  uint32_t resident_count_ = 0;
  uint32_t first_mapped_hint_ = 0;
  uint32_t generation_ = 0;

  uint32_t
  next_generation() {
    if (++generation_ == 0) {
      for (auto &e : entries_)
        e.touch_gen = 0;
      generation_ = 1;
    }
    return generation_;
  }

  void
  note_mapped(uint32_t tile) noexcept {
    if (resident_count_ == 0 || tile < first_mapped_hint_)
      first_mapped_hint_ = tile;
    resident_count_++;
  }

  void
  note_unmapped() noexcept {
    if (resident_count_ > 0)
      resident_count_--;
  }

public:
  struct StagedTile {
    uint32_t tile;
    TileMappingEntry prev;
  };

  class UpdateSession {
    TilePageTable &table_;
    uint32_t gen_;
    uint32_t examined_ = 0;
    std::vector<StagedTile> touched_;

  public:
    UpdateSession(TilePageTable &table, uint32_t total_tiles) : table_(table) {
      table_.ensure_size(total_tiles);
      gen_ = table_.next_generation();
    }

    // Stage one tile update in D3D12 region/range order (last writer wins).
    // `heap_id == 0` represents D3D12_TILE_RANGE_FLAG_NULL (unmapped).
    void
    set(uint32_t tile, uint64_t heap_id, uint32_t heap_tile) {
      if (tile >= table_.entries_.size())
        return;
      examined_++;
      const uint32_t normalized_tile = heap_id ? heap_tile : 0u;
      auto &cur = table_.entries_[tile];
      if (cur.touch_gen != gen_) {
        if (cur.heap_id == heap_id && (!heap_id || cur.heap_tile == normalized_tile))
          return;
        touched_.push_back({tile, cur});
        cur.touch_gen = gen_;
      }
      cur.heap_id = heap_id;
      cur.heap_tile = normalized_tile;
    }

    // Commit staged changes, update partial-residency counts, and emit coalesced differential ops.
    template <typename PlaceFn>
    TileUpdateResult
    finish(PlaceFn &&place) {
      TileUpdateResult out;
      out.tiles_examined = examined_;

      std::vector<uint32_t> unmap_tiles;
      std::vector<uint32_t> map_tiles;
      bool any_unmapped_from_resident = false;

      for (const auto &t : touched_) {
        const auto &cur = table_.entries_[t.tile];
        if (cur.same_mapping(t.prev))
          continue;
        if (!t.prev.mapped() && cur.mapped()) {
          table_.note_mapped(t.tile);
        } else if (t.prev.mapped() && !cur.mapped()) {
          table_.note_unmapped();
          any_unmapped_from_resident = true;
        }
        if (cur.mapped())
          map_tiles.push_back(t.tile);
        else
          unmap_tiles.push_back(t.tile);
      }

      out.tiles_changed = uint32_t(unmap_tiles.size() + map_tiles.size());
      out.tiles_elided = examined_ >= out.tiles_changed ? examined_ - out.tiles_changed : 0;
      out.any_mapped = !map_tiles.empty();

      if (out.tiles_changed == 0)
        return out;

      // Changed tiles are unique and disjoint: sort each partition by virtual tile index when
      // needed so contiguous runs along x coalesce into minimal Metal mapping operations.
      if (unmap_tiles.size() > 1 && !std::is_sorted(unmap_tiles.begin(), unmap_tiles.end()))
        std::sort(unmap_tiles.begin(), unmap_tiles.end());
      if (map_tiles.size() > 1 && !std::is_sorted(map_tiles.begin(), map_tiles.end()))
        std::sort(map_tiles.begin(), map_tiles.end());

      auto emit = [&](uint32_t tile, bool is_map) {
        TilePlacement p = place(tile);
        uint32_t htile = is_map ? table_.entries_[tile].heap_tile : 0u;
        if (!out.ops.empty()) {
          auto &last = out.ops.back();
          if (last.map == is_map && last.level == p.level && last.slice == p.slice && last.y == p.y &&
              last.z == p.z && last.x + last.width == p.x &&
              (!is_map || last.heap_tile + last.width == htile)) {
            last.width++;
            return;
          }
        }
        out.ops.push_back(TileUpdateOp{is_map, p.x, p.y, p.z, 1u, p.level, p.slice, htile});
      };

      // Emit unmaps before maps on disjoint tiles: any trailing Map operation settles Metal's
      // unmapped tiles automatically, avoiding a separate Settle() submission.
      for (uint32_t tile : unmap_tiles)
        emit(tile, false);
      for (uint32_t tile : map_tiles)
        emit(tile, true);

      out.needs_settle = any_unmapped_from_resident && map_tiles.empty();
      return out;
    }
  };

  void
  ensure_size(uint32_t total_tiles) {
    if (entries_.size() == total_tiles)
      return;
    if (entries_.size() > total_tiles) {
      for (uint32_t i = total_tiles; i < entries_.size(); ++i)
        if (entries_[i].mapped())
          note_unmapped();
      if (first_mapped_hint_ >= total_tiles)
        first_mapped_hint_ = 0;
    }
    entries_.resize(total_tiles);
  }

  bool
  empty() const noexcept {
    return entries_.empty();
  }

  uint32_t
  total_tiles() const noexcept {
    return uint32_t(entries_.size());
  }

  uint32_t
  resident_tiles() const noexcept {
    return resident_count_;
  }

  bool
  is_unmapped() const noexcept {
    return resident_count_ == 0;
  }

  bool
  is_fully_resident() const noexcept {
    return !entries_.empty() && resident_count_ == entries_.size();
  }

  bool
  is_partially_resident() const noexcept {
    return resident_count_ > 0 && resident_count_ < entries_.size();
  }

  TileMappingEntry
  entry(uint32_t tile) const noexcept {
    return tile < entries_.size() ? entries_[tile] : TileMappingEntry{};
  }

  // O(1) amortized lookup of any currently mapped tile (used by Metal unmap settling).
  std::optional<uint32_t>
  first_mapped_tile() {
    if (resident_count_ == 0 || entries_.empty())
      return std::nullopt;
    const uint32_t n = uint32_t(entries_.size());
    if (first_mapped_hint_ < n && entries_[first_mapped_hint_].mapped())
      return first_mapped_hint_;
    for (uint32_t i = first_mapped_hint_; i < n; ++i) {
      if (entries_[i].mapped()) {
        first_mapped_hint_ = i;
        return i;
      }
    }
    for (uint32_t i = 0; i < first_mapped_hint_ && i < n; ++i) {
      if (entries_[i].mapped()) {
        first_mapped_hint_ = i;
        return i;
      }
    }
    return std::nullopt;
  }

  UpdateSession
  begin_update(uint32_t total_tiles) {
    return UpdateSession(*this, total_tiles);
  }

  // Plan and apply a D3D12 CopyTileMappings call between `src` and `dst` (which may alias).
  // Preserves temporary-snapshot semantics for overlapping self-copies, elides unchanged tiles,
  // and coalesces contiguous x-runs when source and destination tile ranges do not overlap.
  template <typename SrcIndexFn, typename DstIndexFn, typename SrcPlaceFn, typename DstPlaceFn>
  static TileCopyResult
  plan_copy(
      TilePageTable &src, uint32_t src_total, TilePageTable &dst, uint32_t dst_total, uint32_t num_tiles,
      SrcIndexFn &&src_index, DstIndexFn &&dst_index, SrcPlaceFn &&src_place, DstPlaceFn &&dst_place
  ) {
    TileCopyResult out;
    src.ensure_size(src_total);
    dst.ensure_size(dst_total);
    if (!num_tiles || !src_total || !dst_total)
      return out;

    struct Item {
      uint32_t from;
      uint32_t to;
      TileMappingEntry src_entry;
    };
    std::vector<Item> items;
    items.reserve(num_tiles);

    uint32_t min_from = std::numeric_limits<uint32_t>::max(), max_from = 0;
    uint32_t min_to = std::numeric_limits<uint32_t>::max(), max_to = 0;
    for (uint32_t n = 0; n < num_tiles; ++n) {
      uint32_t from = src_index(n);
      uint32_t to = dst_index(n);
      if (from >= src_total || to >= dst_total)
        continue;
      items.push_back({from, to, src.entries_[from]});
      min_from = std::min(min_from, from);
      max_from = std::max(max_from, from);
      min_to = std::min(min_to, to);
      max_to = std::max(max_to, to);
    }

    out.tiles_examined = uint32_t(items.size());
    if (items.empty())
      return out;

    const bool self_overlap = (&src == &dst) && (min_from <= max_to && min_to <= max_from);
    const bool reverse = self_overlap && items.front().to > items.front().from;
    const bool can_coalesce = !self_overlap;

    auto process = [&](const Item &item) {
      auto &cur = dst.entries_[item.to];
      if (cur.same_mapping(item.src_entry)) {
        out.tiles_elided++;
        return;
      }
      const bool was_mapped = cur.mapped();
      const bool now_mapped = item.src_entry.mapped();
      cur.heap_id = item.src_entry.heap_id;
      cur.heap_tile = now_mapped ? item.src_entry.heap_tile : 0u;
      if (!was_mapped && now_mapped) {
        dst.note_mapped(item.to);
      } else if (was_mapped && !now_mapped) {
        dst.note_unmapped();
        out.any_unmapped = true;
      }
      out.tiles_changed++;

      TilePlacement from = src_place(item.from);
      TilePlacement to = dst_place(item.to);
      if (can_coalesce && !out.ops.empty()) {
        auto &last = out.ops.back();
        if (last.src_level == from.level && last.src_slice == from.slice && last.dst_level == to.level &&
            last.dst_slice == to.slice && last.src_y == from.y && last.src_z == from.z &&
            last.dst_y == to.y && last.dst_z == to.z && last.src_x + last.width == from.x &&
            last.dst_x + last.width == to.x) {
          last.width++;
          return;
        }
      }
      out.ops.push_back(TileCopyOp{
          from.x, from.y, from.z, 1u, from.level, from.slice, to.x, to.y, to.z, to.level, to.slice
      });
    };

    if (reverse) {
      for (size_t i = items.size(); i-- > 0;)
        process(items[i]);
    } else {
      for (const auto &item : items)
        process(item);
    }

    return out;
  }
};

} // namespace mullion
