// Host unit tests for virtual-texture partial residency and differential D3D12 tile mapping (d3d12_tile_table.hpp).
#include "../../src/d3d12/d3d12_tile_table.hpp"

#include <cassert>
#include <cstdint>
#include <cstdio>
#include <random>
#include <vector>

using namespace mullion;

namespace {

// Simple 2D multi-mip texture tiling layout:
// mip 0: 4x4 (16 tiles, indices 0..15)
// mip 1: 2x2 (4 tiles, indices 16..19)
// mip 2: 1x1 (1 tile, index 20)
// total per slice = 21 tiles, 2 slices = 42 tiles
struct TestTexLayout {
  static constexpr uint32_t kSliceTiles = 21;
  static constexpr uint32_t kTotalTiles = 42;

  static TilePlacement
  place(uint32_t tile) {
    uint32_t slice = tile / kSliceTiles;
    uint32_t r = tile % kSliceTiles;
    if (r < 16)
      return {r % 4, r / 4, 0, 0, slice};
    r -= 16;
    if (r < 4)
      return {r % 2, r / 2, 0, 1, slice};
    return {0, 0, 0, 2, slice};
  }

  static uint32_t
  unplace(uint32_t x, uint32_t y, uint32_t level, uint32_t slice) {
    uint32_t base = slice * kSliceTiles;
    if (level == 0)
      return base + y * 4 + x;
    if (level == 1)
      return base + 16 + y * 2 + x;
    return base + 20;
  }
};

struct ShadowTile {
  uint64_t heap_id = 0;
  uint32_t heap_tile = 0;
  bool
  operator==(const ShadowTile &) const = default;
};

static void
apply_update_ops_tex(std::vector<ShadowTile> &gpu, uint64_t heap_id, const std::vector<TileUpdateOp> &ops) {
  for (const auto &op : ops) {
    for (uint32_t dx = 0; dx < op.width; ++dx) {
      uint32_t idx = TestTexLayout::unplace(op.x + dx, op.y, op.level, op.slice);
      if (op.map)
        gpu[idx] = {heap_id, op.heap_tile + dx};
      else
        gpu[idx] = {0, 0};
    }
  }
}

static void
apply_copy_ops_tex(
    const std::vector<ShadowTile> &src_gpu, std::vector<ShadowTile> &dst_gpu, const std::vector<TileCopyOp> &ops
) {
  // Note: when &src_gpu == &dst_gpu, each op executes sequentially just as Metal applies copyMappings in order.
  for (const auto &op : ops) {
    assert(op.width >= 1);
    std::vector<ShadowTile> tmp(op.width);
    for (uint32_t dx = 0; dx < op.width; ++dx) {
      uint32_t from = TestTexLayout::unplace(op.src_x + dx, op.src_y, op.src_level, op.src_slice);
      tmp[dx] = src_gpu[from];
    }
    for (uint32_t dx = 0; dx < op.width; ++dx) {
      uint32_t to = TestTexLayout::unplace(op.dst_x + dx, op.dst_y, op.dst_level, op.dst_slice);
      dst_gpu[to] = tmp[dx];
    }
  }
}

static void
test_partial_residency_and_elision() {
  TilePageTable table;
  assert(table.empty());
  assert(table.is_unmapped());
  assert(!table.first_mapped_tile().has_value());

  // Unmapping already-unmapped tiles produces zero ops and needs no settle.
  {
    auto s = table.begin_update(TestTexLayout::kTotalTiles);
    for (uint32_t t = 0; t < 8; ++t)
      s.set(t, 0, 0);
    auto r = s.finish(TestTexLayout::place);
    assert(r.ops.empty());
    assert(!r.any_mapped);
    assert(!r.needs_settle);
    assert(r.tiles_examined == 8);
    assert(r.tiles_changed == 0);
    assert(r.tiles_elided == 8);
    assert(table.is_unmapped());
    assert(!table.empty());
  }

  // Map a partial subset out-of-order (tiles 3, 1, 2, 0 -> heap 10 tiles 13, 11, 12, 10):
  // must sort and coalesce into 1 run along x.
  {
    auto s = table.begin_update(TestTexLayout::kTotalTiles);
    s.set(3, 10, 13);
    s.set(1, 10, 11);
    s.set(2, 10, 12);
    s.set(0, 10, 10);
    auto r = s.finish(TestTexLayout::place);
    assert(r.ops.size() == 1);
    assert(r.ops[0].map);
    assert(r.ops[0].x == 0 && r.ops[0].y == 0 && r.ops[0].width == 4 && r.ops[0].heap_tile == 10);
    assert(r.any_mapped);
    assert(!r.needs_settle);
    assert(table.resident_tiles() == 4);
    assert(table.is_partially_resident());
    assert(table.first_mapped_tile() == std::optional<uint32_t>(0));
  }

  // Steady-state refresh with identical mappings must elide 100% of ops.
  {
    auto s = table.begin_update(TestTexLayout::kTotalTiles);
    for (uint32_t t = 0; t < 4; ++t)
      s.set(t, 10, 10 + t);
    auto r = s.finish(TestTexLayout::place);
    assert(r.ops.empty());
    assert(!r.any_mapped);
    assert(!r.needs_settle);
    assert(r.tiles_elided == 4);
    assert(table.resident_tiles() == 4);
  }

  // Same heap_tile on a DIFFERENT heap_id (multi-heap / heap ABA) must NOT be elided.
  {
    auto s = table.begin_update(TestTexLayout::kTotalTiles);
    s.set(1, 11, 11);
    auto r = s.finish(TestTexLayout::place);
    assert(r.ops.size() == 1);
    assert(r.ops[0].map && r.ops[0].x == 1 && r.ops[0].width == 1 && r.ops[0].heap_tile == 11);
    assert(table.resident_tiles() == 4);
    assert(table.entry(1).heap_id == 11);
  }

  // Unmap tile 0 and map tile 5 in the same call: unmaps must be emitted BEFORE maps,
  // so Metal settles the unmap via the trailing map and needs_settle == false.
  {
    auto s = table.begin_update(TestTexLayout::kTotalTiles);
    s.set(5, 10, 20);
    s.set(0, 0, 0);
    auto r = s.finish(TestTexLayout::place);
    assert(r.ops.size() == 2);
    assert(!r.ops[0].map && r.ops[0].x == 0 && r.ops[0].y == 0);
    assert(r.ops[1].map && r.ops[1].x == 1 && r.ops[1].y == 1 && r.ops[1].heap_tile == 20);
    assert(!r.needs_settle);
    assert(r.any_mapped);
    assert(table.resident_tiles() == 4);
    // Hint must advance past unmapped tile 0 to a still-mapped tile.
    auto first = table.first_mapped_tile();
    assert(first.has_value() && table.entry(*first).mapped());
  }

  // Pure unmap of remaining mapped tiles requires settle and leaves table unmapped.
  {
    auto s = table.begin_update(TestTexLayout::kTotalTiles);
    for (uint32_t t = 0; t < TestTexLayout::kTotalTiles; ++t)
      s.set(t, 0, 0);
    auto r = s.finish(TestTexLayout::place);
    assert(r.tiles_changed == 4);
    assert(!r.any_mapped);
    assert(r.needs_settle);
    assert(table.is_unmapped());
    assert(!table.first_mapped_tile().has_value());
  }
}

static void
test_overlaps_and_reuse_single_tile() {
  TilePageTable table;

  // Intra-call overlap canceling out: NULL -> mapped -> NULL = no-op.
  {
    auto s = table.begin_update(16);
    s.set(2, 1, 7);
    s.set(2, 0, 0);
    auto r = s.finish(TestTexLayout::place);
    assert(r.ops.empty());
    assert(r.tiles_changed == 0);
    assert(r.tiles_elided == 2);
    assert(table.is_unmapped());
  }

  // Map tile 2 -> (1, 7), then in next call overwrite (1, 7) -> NULL -> (1, 7): net zero diff.
  {
    auto s1 = table.begin_update(16);
    s1.set(2, 1, 7);
    auto r1 = s1.finish(TestTexLayout::place);
    assert(r1.ops.size() == 1);

    auto s2 = table.begin_update(16);
    s2.set(2, 0, 0);
    s2.set(2, 1, 7);
    auto r2 = s2.finish(TestTexLayout::place);
    assert(r2.ops.empty());
    assert(!r2.needs_settle);
    assert(table.resident_tiles() == 1);
  }

  // REUSE_SINGLE_TILE: adjacent virtual tiles mapped to the SAME heap_tile must NOT coalesce!
  {
    auto s = table.begin_update(16);
    s.set(4, 2, 99);
    s.set(5, 2, 99);
    s.set(6, 2, 99);
    auto r = s.finish(TestTexLayout::place);
    assert(r.ops.size() == 3);
    for (uint32_t i = 0; i < 3; ++i) {
      assert(r.ops[i].map);
      assert(r.ops[i].width == 1);
      assert(r.ops[i].heap_tile == 99);
    }
  }
}

static void
test_copy_coalescing_and_overlap() {
  // Disjoint texture copy with partial overlap of already-identical mappings.
  TilePageTable src, dst;
  {
    auto s = src.begin_update(TestTexLayout::kTotalTiles);
    for (uint32_t t = 0; t < 8; ++t)
      s.set(t, 5, 100 + t);
    s.finish(TestTexLayout::place);
  }
  {
    auto d = dst.begin_update(TestTexLayout::kTotalTiles);
    d.set(0, 5, 100);
    d.set(1, 5, 101);
    d.finish(TestTexLayout::place);
  }
  {
    auto r = TilePageTable::plan_copy(
        src, TestTexLayout::kTotalTiles, dst, TestTexLayout::kTotalTiles, 8,
        [](uint32_t n) { return n; }, [](uint32_t n) { return n; }, TestTexLayout::place, TestTexLayout::place
    );
    // Tiles 0,1 unchanged; tiles 2,3 coalesce (row 0, width 2); tiles 4..7 coalesce (row 1, width 4).
    assert(r.tiles_elided == 2);
    assert(r.tiles_changed == 6);
    assert(!r.any_unmapped);
    assert(r.ops.size() == 2);
    assert(r.ops[0].src_x == 2 && r.ops[0].src_y == 0 && r.ops[0].width == 2);
    assert(r.ops[1].src_x == 0 && r.ops[1].src_y == 1 && r.ops[1].width == 4);
    assert(dst.resident_tiles() == 8);
  }

  // Repeating identical CopyTileMappings must elide completely.
  {
    auto r = TilePageTable::plan_copy(
        src, TestTexLayout::kTotalTiles, dst, TestTexLayout::kTotalTiles, 8,
        [](uint32_t n) { return n; }, [](uint32_t n) { return n; }, TestTexLayout::place, TestTexLayout::place
    );
    assert(r.ops.empty());
    assert(r.tiles_elided == 8);
    assert(!r.any_unmapped);
  }

  // Self-overlapping rightward copy on the same resource: [0, 1, 2] -> [1, 2, 3].
  {
    TilePageTable self;
    std::vector<ShadowTile> gpu(TestTexLayout::kTotalTiles);
    auto s = self.begin_update(TestTexLayout::kTotalTiles);
    s.set(0, 3, 10);
    s.set(1, 3, 20);
    s.set(2, 3, 30);
    s.set(3, 3, 40);
    auto u = s.finish(TestTexLayout::place);
    apply_update_ops_tex(gpu, 3, u.ops);

    auto c = TilePageTable::plan_copy(
        self, TestTexLayout::kTotalTiles, self, TestTexLayout::kTotalTiles, 3,
        [](uint32_t n) { return n; }, [](uint32_t n) { return n + 1; }, TestTexLayout::place, TestTexLayout::place
    );
    // Must not coalesce and must run in reverse order so tile 2->3 happens before 1->2 before 0->1.
    assert(c.ops.size() == 3);
    assert(c.ops[0].src_x == 2 && c.ops[0].dst_x == 3 && c.ops[0].width == 1);
    assert(c.ops[1].src_x == 1 && c.ops[1].dst_x == 2 && c.ops[1].width == 1);
    assert(c.ops[2].src_x == 0 && c.ops[2].dst_x == 1 && c.ops[2].width == 1);
    apply_copy_ops_tex(gpu, gpu, c.ops);
    assert((gpu[0] == ShadowTile{3, 10}));
    assert((gpu[1] == ShadowTile{3, 10}));
    assert((gpu[2] == ShadowTile{3, 20}));
    assert((gpu[3] == ShadowTile{3, 30}));
  }
}

static void
test_randomized_differential_oracle() {
  std::mt19937 rng(0x10B0700Du);
  constexpr uint32_t kRes = 3;
  constexpr uint32_t kN = TestTexLayout::kTotalTiles;

  TilePageTable tables[kRes];
  std::vector<ShadowTile> ref[kRes];
  std::vector<ShadowTile> gpu[kRes];
  for (uint32_t i = 0; i < kRes; ++i) {
    ref[i].assign(kN, {});
    gpu[i].assign(kN, {});
  }

  uint64_t total_elided = 0;
  uint64_t total_ops_emitted = 0;

  for (int step = 0; step < 2000; ++step) {
    uint32_t kind = rng() % 3;
    if (kind != 2) {
      // UpdateTileMappings on resource `r` from a single heap `heap_id` (plus NULLs and overlaps).
      uint32_t r = rng() % kRes;
      uint64_t heap_id = 1 + (rng() % 4);
      uint32_t count = 1 + (rng() % 18);
      auto session = tables[r].begin_update(kN);
      bool expected_unmap_transition = false;
      bool expected_map_op = false;
      auto before = ref[r];

      for (uint32_t i = 0; i < count; ++i) {
        uint32_t tile = rng() % kN;
        bool unmap = (rng() % 3) == 0;
        uint32_t htile = unmap ? 0 : (rng() % 32);
        session.set(tile, unmap ? 0 : heap_id, htile);
        ref[r][tile] = unmap ? ShadowTile{0, 0} : ShadowTile{heap_id, htile};
      }
      for (uint32_t t = 0; t < kN; ++t) {
        if (before[t] != ref[r][t]) {
          if (before[t].heap_id && !ref[r][t].heap_id)
            expected_unmap_transition = true;
          if (ref[r][t].heap_id)
            expected_map_op = true;
        }
      }

      auto res = session.finish(TestTexLayout::place);
      apply_update_ops_tex(gpu[r], heap_id, res.ops);
      total_elided += res.tiles_elided;
      total_ops_emitted += res.ops.size();

      assert(gpu[r] == ref[r]);
      assert(res.any_mapped == expected_map_op);
      assert(res.needs_settle == (expected_unmap_transition && !expected_map_op));
    } else {
      // CopyTileMappings between src and dst (including self-overlaps).
      uint32_t s = rng() % kRes;
      uint32_t d = rng() % kRes;
      uint32_t len = 1 + (rng() % 12);
      uint32_t src_start = rng() % (kN - len + 1);
      uint32_t dst_start = rng() % (kN - len + 1);

      auto snap = ref[s];
      bool expected_unmap = false;
      for (uint32_t n = 0; n < len; ++n) {
        if (ref[d][dst_start + n].heap_id && !snap[src_start + n].heap_id)
          expected_unmap = true;
        ref[d][dst_start + n] = snap[src_start + n];
      }

      auto res = TilePageTable::plan_copy(
          tables[s], kN, tables[d], kN, len, [&](uint32_t n) { return src_start + n; },
          [&](uint32_t n) { return dst_start + n; }, TestTexLayout::place, TestTexLayout::place
      );
      apply_copy_ops_tex(gpu[s], gpu[d], res.ops);
      total_elided += res.tiles_elided;
      total_ops_emitted += res.ops.size();

      assert(gpu[d] == ref[d]);
      assert(res.any_unmapped == expected_unmap);
    }

    // Verify resident count and first_mapped_tile invariant on every resource after every step.
    for (uint32_t r = 0; r < kRes; ++r) {
      uint32_t expected_resident = 0;
      for (const auto &e : ref[r])
        if (e.heap_id)
          expected_resident++;
      assert(tables[r].resident_tiles() == expected_resident);
      auto first = tables[r].first_mapped_tile();
      assert(first.has_value() == (expected_resident > 0));
      if (first.has_value())
        assert(ref[r][*first].heap_id != 0);
    }
  }

  std::printf("host_tile_table: 2000 randomized rounds passed (elided=%llu, ops=%llu)\n",
              static_cast<unsigned long long>(total_elided),
              static_cast<unsigned long long>(total_ops_emitted));
}

} // namespace

int
main() {
  test_partial_residency_and_elision();
  test_overlaps_and_reuse_single_tile();
  test_copy_coalescing_and_overlap();
  test_randomized_differential_oracle();
  std::printf("host_tile_table: ALL PASSED\n");
  return 0;
}
