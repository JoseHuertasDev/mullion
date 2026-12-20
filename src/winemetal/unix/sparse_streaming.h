#ifndef BW_SPARSE_STREAMING_H
#define BW_SPARSE_STREAMING_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "../winemetal.h"

#ifdef __cplusplus
extern "C" {
#endif

/* ============================================================================
 * Part 1: Deterministic tile streaming planner & policy (pure C / C++20)
 *
 * Implements the Metal Sparse Textures streaming model:
 * - "Streaming Large Images with Metal Sparse Textures"
 *   (MTLHeapTypeSparse, always-resident mipmap tail, tile-coordinate mapping
 *    via MTLResourceStateCommandEncoder)
 * - "Estimating How Often a Texture Region Is Accessed"
 *   (cache-miss-driven texture access counters normalized by cache line size;
 *    hysteresis protects GPU-cached hot tiles from premature eviction, and a
 *    deterministic progressive fallback takes over when counters are absent).
 * ============================================================================ */

#define BW_SPARSE_DEFAULT_HEAP_MB 128u
#define BW_SPARSE_MIN_HEAP_MB 16u
#define BW_SPARSE_MAX_HEAP_MB 1024u
#define BW_SPARSE_DEFAULT_MIN_DIM 2048u
#define BW_SPARSE_MAX_TRACKED_MIPS 16u

struct bw_sparse_plan_config {
  uint32_t tile_budget;       /* Max resident non-tail tiles in this grid */
  uint32_t map_threshold;     /* Min access counter value to map an unmapped tile (>= 1) */
  uint32_t evict_idle_frames; /* Consecutive zero-miss ticks before a tile is cold */
  uint32_t max_maps_per_tick; /* Cap on newly mapped tiles per tick (frame-time smoothing) */
  uint32_t max_unmaps_per_tick;
  bool allow_eviction;        /* True only when backing data can be re-uploaded on re-map */
};

struct bw_sparse_tile_state {
  uint8_t resident;
  uint8_t pinned;
  uint16_t idle_frames;
  uint32_t last_access;
  uint32_t ewma_access;
};

struct bw_sparse_region_op {
  uint32_t x;
  uint32_t y;
  uint32_t width;
  uint32_t height;
  uint32_t mip_level;
  uint32_t slice;
  uint8_t mode; /* WMTSparseMappingModeMap (0) or WMTSparseMappingModeUnmap (1) */
  uint8_t reserved[3];
};

struct bw_sparse_plan_stats {
  uint32_t resident_tiles;
  uint32_t tiles_mapped;
  uint32_t tiles_unmapped;
  uint32_t ops_emitted;
  uint32_t map_deferred_by_budget;
  uint32_t fallback_progressive;
};

static inline struct bw_sparse_plan_config
bw_sparse_default_plan_config(uint32_t tile_budget, bool allow_eviction) {
  struct bw_sparse_plan_config cfg;
  cfg.tile_budget = tile_budget;
  cfg.map_threshold = 1u;
  cfg.evict_idle_frames = 8u;
  cfg.max_maps_per_tick = 16u;
  cfg.max_unmaps_per_tick = 16u;
  cfg.allow_eviction = allow_eviction;
  return cfg;
}

static inline uint32_t
bw_sparse_tile_grid_dim(uint32_t mip_dim, uint32_t tile_dim) {
  if (!mip_dim || !tile_dim)
    return 0u;
  return (mip_dim + tile_dim - 1u) / tile_dim;
}

/* Outward-aligned pixel region -> tile region conversion, clamped to grid bounds. */
static inline bool
bw_sparse_pixel_to_tile_region(
    uint32_t pixel_x, uint32_t pixel_y, uint32_t pixel_w, uint32_t pixel_h, uint32_t tile_w, uint32_t tile_h,
    uint32_t grid_w, uint32_t grid_h, uint32_t *out_tx, uint32_t *out_ty, uint32_t *out_tw, uint32_t *out_th
) {
  if (!pixel_w || !pixel_h || !tile_w || !tile_h || !grid_w || !grid_h)
    return false;
  uint64_t end_px = (uint64_t)pixel_x + (uint64_t)pixel_w;
  uint64_t end_py = (uint64_t)pixel_y + (uint64_t)pixel_h;
  uint32_t tx0 = pixel_x / tile_w;
  uint32_t ty0 = pixel_y / tile_h;
  uint32_t tx1 = (uint32_t)((end_px + tile_w - 1u) / tile_w);
  uint32_t ty1 = (uint32_t)((end_py + tile_h - 1u) / tile_h);
  if (tx0 >= grid_w || ty0 >= grid_h)
    return false;
  if (tx1 > grid_w)
    tx1 = grid_w;
  if (ty1 > grid_h)
    ty1 = grid_h;
  if (tx1 <= tx0 || ty1 <= ty0)
    return false;
  *out_tx = tx0;
  *out_ty = ty0;
  *out_tw = tx1 - tx0;
  *out_th = ty1 - ty0;
  return true;
}

static inline bool
bw_sparse_pixel_format_eligible(enum WMTPixelFormat format) {
  uint32_t base = (uint32_t)ORIGINAL_FORMAT(format);
  /* Exclude Invalid (0), packed YUV (>=240), and Depth/Stencil formats (>=250). */
  return base != 0u && base < 240u;
}

/* Strict opt-in eligibility check for transparent auto-sparse allocation.
 * Explicitly excludes D3D12 placement-sparse textures (placement_sparse_page_size != 0),
 * render targets, writable/atomic textures, pixel-format views, MSAA, arrays, and non-Private storage. */
static inline bool
bw_sparse_texture_eligible(const struct WMTTextureInfo *info, uint32_t min_dim) {
  if (!info || !min_dim)
    return false;
  if (info->placement_sparse_page_size != 0)
    return false;
  if (info->type != WMTTextureType2D)
    return false;
  if (info->sample_count != 1u || info->array_length != 1u)
    return false;
  if (info->mipmap_level_count <= 1u)
    return false;
  if (info->width < min_dim || info->height < min_dim)
    return false;
  uint64_t storage_mode = (uint64_t)info->options & 0xF0ull;
  if (storage_mode != WMTResourceStorageModePrivate)
    return false;
  if (info->usage != WMTTextureUsageShaderRead)
    return false;
  if (!bw_sparse_pixel_format_eligible(info->pixel_format))
    return false;
  return true;
}

/* Coalesce horizontal runs of selected tiles in `mask` into contiguous tile regions. */
static inline uint32_t
bw_sparse_emit_coalesced_runs(
    const uint8_t *mask, uint32_t tiles_x, uint32_t tiles_y, uint32_t mip_level, uint32_t slice, uint8_t mode,
    struct bw_sparse_region_op *out_ops, uint32_t max_ops, uint32_t emitted
) {
  for (uint32_t y = 0; y < tiles_y && emitted < max_ops; y++) {
    uint32_t x = 0;
    while (x < tiles_x && emitted < max_ops) {
      if (!mask[y * tiles_x + x]) {
        x++;
        continue;
      }
      uint32_t start = x;
      while (x < tiles_x && mask[y * tiles_x + x])
        x++;
      out_ops[emitted].x = start;
      out_ops[emitted].y = y;
      out_ops[emitted].width = x - start;
      out_ops[emitted].height = 1u;
      out_ops[emitted].mip_level = mip_level;
      out_ops[emitted].slice = slice;
      out_ops[emitted].mode = mode;
      out_ops[emitted].reserved[0] = 0;
      out_ops[emitted].reserved[1] = 0;
      out_ops[emitted].reserved[2] = 0;
      emitted++;
    }
  }
  return emitted;
}

/* Computes the next streaming step for one `(mip_level, slice)` tile grid.
 *
 * When `counters != NULL`:
 *   - Uses GPU cache-miss access counters (length `tiles_x * tiles_y`).
 *   - Updates per-tile EWMA and idle-frame counters (protecting hot L1/L2-cached
 *     resident tiles via `evict_idle_frames` hysteresis).
 *   - Emits UNMAP ops first (only when `cfg.allow_eviction` is true) to free
 *     heap tiles, then MAP ops prioritized by highest access count descending.
 *   - Coalesces adjacent tiles on the same row into single region operations.
 *
 * When `counters == NULL` (fallback when access counters are unavailable):
 *   - Progressively maps unmapped tiles in row-major order up to
 *     `max_maps_per_tick` and `tile_budget`, never evicting. */
static inline uint32_t
bw_sparse_plan_step(
    struct bw_sparse_tile_state *tiles, uint32_t tiles_x, uint32_t tiles_y, const uint32_t *counters,
    uint32_t mip_level, uint32_t slice, struct bw_sparse_plan_config cfg, struct bw_sparse_region_op *out_ops,
    uint32_t max_ops, struct bw_sparse_plan_stats *out_stats
) {
  struct bw_sparse_plan_stats stats;
  memset(&stats, 0, sizeof(stats));

  if (!tiles || !tiles_x || !tiles_y || !out_ops || !max_ops) {
    if (out_stats)
      *out_stats = stats;
    return 0u;
  }

  uint64_t total64 = (uint64_t)tiles_x * (uint64_t)tiles_y;
  if (total64 == 0 || total64 > 65536u) {
    if (out_stats)
      *out_stats = stats;
    return 0u;
  }
  uint32_t total = (uint32_t)total64;
  uint32_t threshold = cfg.map_threshold ? cfg.map_threshold : 1u;

  uint8_t *map_mask = (uint8_t *)calloc(total, sizeof(uint8_t));
  uint8_t *unmap_mask = (uint8_t *)calloc(total, sizeof(uint8_t));
  if (!map_mask || !unmap_mask) {
    free(map_mask);
    free(unmap_mask);
    if (out_stats)
      *out_stats = stats;
    return 0u;
  }

  uint32_t resident = 0;
  for (uint32_t i = 0; i < total; i++) {
    if (tiles[i].resident)
      resident++;
  }

  if (!counters) {
    /* Deterministic progressive fallback when GPU access counters are unavailable. */
    stats.fallback_progressive = 1u;
    uint32_t maps = 0;
    for (uint32_t i = 0; i < total && maps < cfg.max_maps_per_tick; i++) {
      if (tiles[i].resident)
        continue;
      if (cfg.tile_budget && resident >= cfg.tile_budget) {
        stats.map_deferred_by_budget++;
        break;
      }
      tiles[i].resident = 1u;
      tiles[i].idle_frames = 0u;
      map_mask[i] = 1u;
      resident++;
      maps++;
    }
    stats.tiles_mapped = maps;
    stats.resident_tiles = resident;
    uint32_t emitted = bw_sparse_emit_coalesced_runs(
        map_mask, tiles_x, tiles_y, mip_level, slice, WMTSparseMappingModeMap, out_ops, max_ops, 0u
    );
    stats.ops_emitted = emitted;
    free(map_mask);
    free(unmap_mask);
    if (out_stats)
      *out_stats = stats;
    return emitted;
  }

  /* 1. Update per-tile access history & count demand. */
  uint32_t demanded_count = 0;
  for (uint32_t i = 0; i < total; i++) {
    uint32_t count = counters[i];
    tiles[i].last_access = count;
    tiles[i].ewma_access = (tiles[i].ewma_access * 3u + count) / 4u;
    if (count > 0u) {
      tiles[i].idle_frames = 0u;
    } else if (tiles[i].resident && tiles[i].idle_frames < UINT16_MAX) {
      tiles[i].idle_frames++;
    }
    if (!tiles[i].resident && count >= threshold)
      demanded_count++;
  }

  uint32_t want_maps = demanded_count < cfg.max_maps_per_tick ? demanded_count : cfg.max_maps_per_tick;

  /* 2. Evict cold resident tiles when allowed (either past hysteresis or to make room within budget). */
  uint32_t unmapped = 0;
  if (cfg.allow_eviction && cfg.max_unmaps_per_tick > 0u) {
    /* First pass: tiles strictly past the idle hysteresis threshold. */
    while (unmapped < cfg.max_unmaps_per_tick) {
      uint32_t victim = total;
      uint16_t best_idle = 0;
      uint32_t best_ewma = UINT32_MAX;
      for (uint32_t i = 0; i < total; i++) {
        if (!tiles[i].resident || tiles[i].pinned)
          continue;
        if (tiles[i].idle_frames < cfg.evict_idle_frames)
          continue;
        if (victim == total || tiles[i].idle_frames > best_idle ||
            (tiles[i].idle_frames == best_idle && tiles[i].ewma_access < best_ewma)) {
          victim = i;
          best_idle = tiles[i].idle_frames;
          best_ewma = tiles[i].ewma_access;
        }
      }
      if (victim == total)
        break;
      tiles[victim].resident = 0u;
      tiles[victim].idle_frames = 0u;
      unmap_mask[victim] = 1u;
      resident--;
      unmapped++;
    }

    /* Second pass: if still over budget for incoming high-priority maps, evict oldest idle (>0) tiles. */
    while (cfg.tile_budget && resident + want_maps > cfg.tile_budget && unmapped < cfg.max_unmaps_per_tick) {
      uint32_t victim = total;
      uint16_t best_idle = 0;
      uint32_t best_ewma = UINT32_MAX;
      for (uint32_t i = 0; i < total; i++) {
        if (!tiles[i].resident || tiles[i].pinned || tiles[i].idle_frames == 0u)
          continue;
        if (victim == total || tiles[i].idle_frames > best_idle ||
            (tiles[i].idle_frames == best_idle && tiles[i].ewma_access < best_ewma)) {
          victim = i;
          best_idle = tiles[i].idle_frames;
          best_ewma = tiles[i].ewma_access;
        }
      }
      if (victim == total)
        break;
      tiles[victim].resident = 0u;
      tiles[victim].idle_frames = 0u;
      unmap_mask[victim] = 1u;
      resident--;
      unmapped++;
    }
  }

  /* 3. Promote highest-demand unmapped tiles within per-tick cap and tile budget. */
  uint32_t mapped = 0;
  for (uint32_t step = 0; step < want_maps; step++) {
    if (cfg.tile_budget && resident >= cfg.tile_budget) {
      stats.map_deferred_by_budget = want_maps - step;
      break;
    }
    uint32_t best = total;
    uint32_t best_access = 0u;
    for (uint32_t i = 0; i < total; i++) {
      if (tiles[i].resident || map_mask[i] || unmap_mask[i])
        continue;
      if (counters[i] < threshold)
        continue;
      if (best == total || counters[i] > best_access) {
        best = i;
        best_access = counters[i];
      }
    }
    if (best == total)
      break;
    tiles[best].resident = 1u;
    tiles[best].idle_frames = 0u;
    map_mask[best] = 1u;
    resident++;
    mapped++;
  }

  /* 4. Emit UNMAPs before MAPs so the sparse heap reclaims tiles prior to new allocations. */
  uint32_t emitted = 0u;
  if (unmapped) {
    emitted = bw_sparse_emit_coalesced_runs(
        unmap_mask, tiles_x, tiles_y, mip_level, slice, WMTSparseMappingModeUnmap, out_ops, max_ops, emitted
    );
  }
  if (mapped) {
    emitted = bw_sparse_emit_coalesced_runs(
        map_mask, tiles_x, tiles_y, mip_level, slice, WMTSparseMappingModeMap, out_ops, max_ops, emitted
    );
  }

  stats.resident_tiles = resident;
  stats.tiles_mapped = mapped;
  stats.tiles_unmapped = unmapped;
  stats.ops_emitted = emitted;

  free(map_mask);
  free(unmap_mask);
  if (out_stats)
    *out_stats = stats;
  return emitted;
}

#ifdef __cplusplus
}
#endif

/* ============================================================================
 * Part 2: Objective-C Metal Sparse Textures backend (winemetal + nativemetal)
 * ============================================================================ */
#ifdef __OBJC__

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <objc/runtime.h>
#include <os/lock.h>

#if __has_feature(objc_arc)
#define BW_SPARSE_RELEASE(obj) ((void)(obj))
#define BW_SPARSE_AUTORELEASE(obj) (obj)
#else
#define BW_SPARSE_RELEASE(obj) [(obj) release]
#define BW_SPARSE_AUTORELEASE(obj) [(obj) autorelease]
#endif

static inline uint32_t
bw_sparse_parse_u32_env(const char *name, uint32_t fallback, uint32_t lo, uint32_t hi) {
  const char *val = getenv(name);
  if (!val || !val[0])
    return fallback;
  char *end = NULL;
  unsigned long parsed = strtoul(val, &end, 10);
  if (end == val || *end != '\0')
    return fallback;
  if (parsed < lo)
    return lo;
  if (parsed > hi)
    return hi;
  return (uint32_t)parsed;
}

static inline int
bw_sparse_env_tribool(const char *name) {
  const char *val = getenv(name);
  if (!val || !val[0])
    return -1; /* unset */
  if (!strcmp(val, "0") || !strcmp(val, "false") || !strcmp(val, "off"))
    return 0;
  if (!strcmp(val, "1") || !strcmp(val, "true") || !strcmp(val, "on"))
    return 1;
  return -1;
}

/* Live 1-shot GPU probe of MTLHeapTypeSparse, MTLResourceStateCommandEncoder,
 * and MTLBlitCommandEncoder texture access counters. */
static inline struct WMTSparseTextureCapabilities
bw_sparse_probe_device_uncached(id<MTLDevice> device) {
  struct WMTSparseTextureCapabilities caps;
  memset(&caps, 0, sizeof(caps));

  if (!device) {
    caps.fallback_reason = WMTSparseFallbackUnsupportedGPU;
    return caps;
  }

  int env_stream = bw_sparse_env_tribool("MULLION_SPARSE_STREAMING");
  caps.auto_streaming_enabled = (env_stream == 1) ? 1u : 0u;
  caps.min_auto_dimension = bw_sparse_parse_u32_env("MULLION_SPARSE_MIN_DIM", BW_SPARSE_DEFAULT_MIN_DIM, 256u, 16384u);

  uint64_t rec_mb = [device recommendedMaxWorkingSetSize] / (1024ull * 1024ull);
  uint32_t max_budget_mb = (uint32_t)(rec_mb / 4ull);
  if (max_budget_mb < BW_SPARSE_MIN_HEAP_MB)
    max_budget_mb = BW_SPARSE_MIN_HEAP_MB;
  if (max_budget_mb > BW_SPARSE_MAX_HEAP_MB)
    max_budget_mb = BW_SPARSE_MAX_HEAP_MB;
  uint32_t def_mb = BW_SPARSE_DEFAULT_HEAP_MB < max_budget_mb ? BW_SPARSE_DEFAULT_HEAP_MB : max_budget_mb;
  caps.recommended_heap_mb =
      bw_sparse_parse_u32_env("MULLION_SPARSE_HEAP_MB", def_mb, BW_SPARSE_MIN_HEAP_MB, max_budget_mb);

  if (env_stream == 0) {
    caps.fallback_reason = WMTSparseFallbackDisabledByEnv;
    return caps;
  }

  if (![device supportsFamily:MTLGPUFamilyApple6]) {
    caps.fallback_reason = WMTSparseFallbackUnsupportedGPU;
    return caps;
  }

  NSUInteger tile_bytes = [device sparseTileSizeInBytes];
  if (!tile_bytes || tile_bytes > UINT32_MAX) {
    caps.fallback_reason = WMTSparseFallbackUnsupportedGPU;
    return caps;
  }
  caps.tile_size_bytes = (uint32_t)tile_bytes;

  @autoreleasepool {
    MTLHeapDescriptor *heap_desc = [[MTLHeapDescriptor alloc] init];
    heap_desc.type = MTLHeapTypeSparse;
    heap_desc.storageMode = MTLStorageModePrivate;
    heap_desc.size = tile_bytes * 4;
    id<MTLHeap> heap = [device newHeapWithDescriptor:heap_desc];
    BW_SPARSE_RELEASE(heap_desc);
    if (!heap) {
      caps.fallback_reason = WMTSparseFallbackUnsupportedHeap;
      return caps;
    }

    MTLSize tile = [device sparseTileSizeWithTextureType:MTLTextureType2D
                                             pixelFormat:MTLPixelFormatRGBA8Unorm
                                             sampleCount:1];
    if (!tile.width || !tile.height) {
      BW_SPARSE_RELEASE(heap);
      caps.fallback_reason = WMTSparseFallbackUnsupportedGPU;
      return caps;
    }

    NSUInteger probe_w = tile.width * 2;
    NSUInteger probe_h = tile.height * 2;
    MTLTextureDescriptor *tex_desc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                                                        width:probe_w
                                                                                       height:probe_h
                                                                                    mipmapped:YES];
    tex_desc.storageMode = MTLStorageModePrivate;
    tex_desc.usage = MTLTextureUsageShaderRead;
    id<MTLTexture> tex = [heap newTextureWithDescriptor:tex_desc];
    if (!tex || !tex.isSparse) {
      BW_SPARSE_RELEASE(tex);
      BW_SPARSE_RELEASE(heap);
      caps.fallback_reason = WMTSparseFallbackUnsupportedHeap;
      return caps;
    }

    id<MTLCommandQueue> queue = [device newCommandQueue];
    id<MTLCommandBuffer> cb = queue ? [queue commandBuffer] : nil;
    id<MTLResourceStateCommandEncoder> rse = cb ? [cb resourceStateCommandEncoder] : nil;
    if (!rse) {
      BW_SPARSE_RELEASE(queue);
      BW_SPARSE_RELEASE(tex);
      BW_SPARSE_RELEASE(heap);
      caps.fallback_reason = WMTSparseFallbackUnsupportedEncoder;
      return caps;
    }

    /* Map mipmap tail and tile (0,0) to verify resource state encoding works end-to-end. */
    if (tex.firstMipmapInTail < tex.mipmapLevelCount) {
      [rse updateTextureMapping:tex
                           mode:MTLSparseTextureMappingModeMap
                         region:MTLRegionMake2D(0, 0, 1, 1)
                       mipLevel:tex.firstMipmapInTail
                          slice:0];
    }
    [rse updateTextureMapping:tex
                         mode:MTLSparseTextureMappingModeMap
                       region:MTLRegionMake2D(0, 0, 1, 1)
                     mipLevel:0
                        slice:0];
    [rse endEncoding];

    /* Probe hardware texture access counters unless explicitly disabled by env. */
    int env_counters = bw_sparse_env_tribool("MULLION_SPARSE_ACCESS_COUNTERS");
    id<MTLBuffer> counter_buf = nil;
    id<MTLBuffer> out_buf = nil;
    id<MTLLibrary> lib = nil;
    id<MTLFunction> fn = nil;
    id<MTLComputePipelineState> pso = nil;
    bool probed_counters = false;

    if (env_counters != 0) {
      NSString *src = @"#include <metal_stdlib>\nusing namespace metal;\n"
                       "kernel void bw_sparse_probe(texture2d<float> t [[texture(0)]], "
                       "device float4 *out [[buffer(0)]], uint2 gid [[thread_position_in_grid]]) {\n"
                       "  constexpr sampler s(filter::nearest, mip_filter::nearest);\n"
                       "  float2 uv = (float2(gid) + 0.5) / float2(t.get_width(), t.get_height());\n"
                       "  out[gid.y * 64 + gid.x] = t.sample(s, uv, level(0.0));\n"
                       "}\n";
      NSError *err = nil;
      lib = [device newLibraryWithSource:src options:nil error:&err];
      fn = lib ? [lib newFunctionWithName:@"bw_sparse_probe"] : nil;
      pso = fn ? [device newComputePipelineStateWithFunction:fn error:&err] : nil;
      out_buf = pso ? [device newBufferWithLength:64 * 64 * 16 options:MTLResourceStorageModeShared] : nil;
      counter_buf = out_buf ? [device newBufferWithLength:4 * sizeof(uint32_t) options:MTLResourceStorageModeShared]
                            : nil;
      if (counter_buf) {
        memset(counter_buf.contents, 0, 4 * sizeof(uint32_t));
        id<MTLComputeCommandEncoder> ce = [cb computeCommandEncoder];
        if (ce) {
          [ce setComputePipelineState:pso];
          [ce setTexture:tex atIndex:0];
          [ce setBuffer:out_buf offset:0 atIndex:0];
          [ce dispatchThreads:MTLSizeMake(64, 64, 1) threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
          [ce endEncoding];
        }
        id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
        if (blit &&
            [blit respondsToSelector:@selector
                  (getTextureAccessCounters:region:mipLevel:slice:resetCounters:countersBuffer:countersBufferOffset:)]) {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
          [blit getTextureAccessCounters:tex
                                  region:MTLRegionMake2D(0, 0, 2, 2)
                                mipLevel:0
                                   slice:0
                           resetCounters:YES
                          countersBuffer:counter_buf
                    countersBufferOffset:0];
#pragma clang diagnostic pop
          probed_counters = true;
        }
        if (blit)
          [blit endEncoding];
      }
    }

    [cb commit];
    [cb waitUntilCompleted];

    if (cb.status == MTLCommandBufferStatusCompleted) {
      caps.supported = 1u;
      if (probed_counters && counter_buf) {
        const uint32_t *vals = (const uint32_t *)counter_buf.contents;
        if (vals[0] > 0u || vals[1] > 0u || vals[2] > 0u || vals[3] > 0u) {
          caps.access_counters_supported = 1u;
          caps.fallback_reason = WMTSparseFallbackNone;
        } else {
          caps.access_counters_supported = 0u;
          caps.fallback_reason = WMTSparseFallbackAccessCountersUnavailable;
        }
      } else {
        caps.access_counters_supported = 0u;
        caps.fallback_reason = WMTSparseFallbackAccessCountersUnavailable;
      }
    } else {
      caps.fallback_reason = WMTSparseFallbackUnsupportedEncoder;
    }

    BW_SPARSE_RELEASE(counter_buf);
    BW_SPARSE_RELEASE(out_buf);
    BW_SPARSE_RELEASE(pso);
    BW_SPARSE_RELEASE(fn);
    BW_SPARSE_RELEASE(lib);
    BW_SPARSE_RELEASE(queue);
    BW_SPARSE_RELEASE(tex);
    BW_SPARSE_RELEASE(heap);
  }

  return caps;
}

static inline struct WMTSparseTextureCapabilities
bw_sparse_query_device_caps(id<MTLDevice> device) {
  struct bw_sparse_caps_entry {
    uint64_t registry_id;
    int env_stream;
    int env_counters;
    uint32_t env_heap_mb;
    uint32_t env_min_dim;
    struct WMTSparseTextureCapabilities caps;
    bool valid;
  };
  static struct bw_sparse_caps_entry cache[8];
  static os_unfair_lock lock = OS_UNFAIR_LOCK_INIT;

  if (!device) {
    struct WMTSparseTextureCapabilities empty;
    memset(&empty, 0, sizeof(empty));
    empty.fallback_reason = WMTSparseFallbackUnsupportedGPU;
    return empty;
  }

  uint64_t rid = [device registryID];
  int env_stream = bw_sparse_env_tribool("MULLION_SPARSE_STREAMING");
  int env_counters = bw_sparse_env_tribool("MULLION_SPARSE_ACCESS_COUNTERS");
  uint32_t env_heap_mb = bw_sparse_parse_u32_env("MULLION_SPARSE_HEAP_MB", 0u, 0u, BW_SPARSE_MAX_HEAP_MB);
  uint32_t env_min_dim = bw_sparse_parse_u32_env("MULLION_SPARSE_MIN_DIM", 0u, 0u, 16384u);

  os_unfair_lock_lock(&lock);
  for (size_t i = 0; i < sizeof(cache) / sizeof(cache[0]); i++) {
    if (cache[i].valid && cache[i].registry_id == rid && cache[i].env_stream == env_stream &&
        cache[i].env_counters == env_counters && cache[i].env_heap_mb == env_heap_mb &&
        cache[i].env_min_dim == env_min_dim) {
      struct WMTSparseTextureCapabilities ret = cache[i].caps;
      os_unfair_lock_unlock(&lock);
      return ret;
    }
  }
  os_unfair_lock_unlock(&lock);

  struct WMTSparseTextureCapabilities probed = bw_sparse_probe_device_uncached(device);

  os_unfair_lock_lock(&lock);
  size_t slot = 0;
  for (size_t i = 0; i < sizeof(cache) / sizeof(cache[0]); i++) {
    if (!cache[i].valid || cache[i].registry_id == rid) {
      slot = i;
      break;
    }
  }
  cache[slot].registry_id = rid;
  cache[slot].env_stream = env_stream;
  cache[slot].env_counters = env_counters;
  cache[slot].env_heap_mb = env_heap_mb;
  cache[slot].env_min_dim = env_min_dim;
  cache[slot].caps = probed;
  cache[slot].valid = true;
  os_unfair_lock_unlock(&lock);

  return probed;
}

/* Per-device lazy sparse heap + dedicated resource-state mapping queue. */
@interface BWSparseDeviceContext : NSObject {
@public
  os_unfair_lock lock;
  id<MTLHeap> heap;
  id<MTLCommandQueue> mapQueue;
  uint32_t tileSizeBytes;
  uint32_t totalHeapTiles;
  uint64_t texturesCreated;
  uint64_t fallbackAllocations;
  uint64_t tilesMapped;
  uint64_t counterFallbacks;
}
@end

@implementation BWSparseDeviceContext
- (instancetype)init {
  self = [super init];
  if (self) {
    lock = OS_UNFAIR_LOCK_INIT;
  }
  return self;
}
#if !__has_feature(objc_arc)
- (void)dealloc {
  [mapQueue release];
  [heap release];
  [super dealloc];
}
#endif
@end

/* Associated with each transparently allocated auto-sparse MTLTexture.
 * Tracks mapped tiles per mip so blit writes demand-map only touched tiles
 * without ever double-mapping or unmapping write-once game data. */
@interface BWSparseTextureRecord : NSObject {
@public
  os_unfair_lock lock;
  BWSparseDeviceContext *ctx;
  uint32_t width;
  uint32_t height;
  uint32_t mipCount;
  uint32_t firstMipInTail;
  uint32_t tileW;
  uint32_t tileH;
  bool tailMapped;
  uint32_t gridW[BW_SPARSE_MAX_TRACKED_MIPS];
  uint32_t gridH[BW_SPARSE_MAX_TRACKED_MIPS];
  uint8_t *mapped[BW_SPARSE_MAX_TRACKED_MIPS];
}
@end

@implementation BWSparseTextureRecord
- (instancetype)init {
  self = [super init];
  if (self) {
    lock = OS_UNFAIR_LOCK_INIT;
  }
  return self;
}
- (void)dealloc {
  for (uint32_t m = 0; m < BW_SPARSE_MAX_TRACKED_MIPS; m++) {
    free(mapped[m]);
    mapped[m] = NULL;
  }
#if !__has_feature(objc_arc)
  [ctx release];
  [super dealloc];
#endif
}
@end

static char bw_sparse_device_ctx_key;
static char bw_sparse_texture_rec_key;

static inline BWSparseDeviceContext *
bw_sparse_get_or_create_context(id<MTLDevice> device, struct WMTSparseTextureCapabilities caps) {
  static os_unfair_lock ctx_init_lock = OS_UNFAIR_LOCK_INIT;
  if (!device || !caps.supported || !caps.tile_size_bytes)
    return nil;

  os_unfair_lock_lock(&ctx_init_lock);
  BWSparseDeviceContext *ctx = objc_getAssociatedObject(device, &bw_sparse_device_ctx_key);
  if (!ctx) {
    NSUInteger bytes = (NSUInteger)caps.recommended_heap_mb * 1024ull * 1024ull;
    bytes = (bytes / caps.tile_size_bytes) * caps.tile_size_bytes;
    if (bytes < (NSUInteger)caps.tile_size_bytes * 64u)
      bytes = (NSUInteger)caps.tile_size_bytes * 64u;

    MTLHeapDescriptor *hd = [[MTLHeapDescriptor alloc] init];
    hd.type = MTLHeapTypeSparse;
    hd.storageMode = MTLStorageModePrivate;
    hd.size = bytes;
    id<MTLHeap> heap = [device newHeapWithDescriptor:hd];
    BW_SPARSE_RELEASE(hd);

    id<MTLCommandQueue> queue = heap ? [device newCommandQueue] : nil;
    if (heap && queue) {
      ctx = [[BWSparseDeviceContext alloc] init];
      ctx->heap = heap;
      ctx->mapQueue = queue;
      ctx->tileSizeBytes = caps.tile_size_bytes;
      ctx->totalHeapTiles = (uint32_t)(bytes / caps.tile_size_bytes);
      objc_setAssociatedObject(device, &bw_sparse_device_ctx_key, ctx, OBJC_ASSOCIATION_RETAIN_NONATOMIC);
      BW_SPARSE_RELEASE(ctx);
    } else {
      BW_SPARSE_RELEASE(queue);
      BW_SPARSE_RELEASE(heap);
    }
  }
  os_unfair_lock_unlock(&ctx_init_lock);
  return ctx;
}

static inline bool
bw_sparse_commit_region_map(
    BWSparseDeviceContext *ctx, id<MTLTexture> tex, MTLRegion region, NSUInteger mipLevel, NSUInteger slice
) {
  if (!ctx || !ctx->mapQueue || !tex)
    return false;
  @autoreleasepool {
    id<MTLCommandBuffer> cb = [ctx->mapQueue commandBuffer];
    id<MTLResourceStateCommandEncoder> rse = cb ? [cb resourceStateCommandEncoder] : nil;
    if (!rse)
      return false;
    [rse updateTextureMapping:tex mode:MTLSparseTextureMappingModeMap region:region mipLevel:mipLevel slice:slice];
    [rse endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    return cb.status == MTLCommandBufferStatusCompleted;
  }
}

/* Attempts transparent opt-in sparse allocation when MULLION_SPARSE_STREAMING=1.
 * Returns a retained sparse MTLTexture on success, or nil to trigger seamless fallback. */
static inline id<MTLTexture>
bw_sparse_try_new_texture(id<MTLDevice> device, MTLTextureDescriptor *desc, const struct WMTTextureInfo *info) {
  if (bw_sparse_env_tribool("MULLION_SPARSE_STREAMING") != 1)
    return nil;

  struct WMTSparseTextureCapabilities caps = bw_sparse_query_device_caps(device);
  if (!caps.supported || !bw_sparse_texture_eligible(info, caps.min_auto_dimension))
    return nil;

  BWSparseDeviceContext *ctx = bw_sparse_get_or_create_context(device, caps);
  if (!ctx)
    return nil;

  MTLSize tile = [device sparseTileSizeWithTextureType:desc.textureType
                                           pixelFormat:desc.pixelFormat
                                           sampleCount:desc.sampleCount];
  if (!tile.width || !tile.height) {
    __atomic_fetch_add(&ctx->fallbackAllocations, 1, __ATOMIC_RELAXED);
    return nil;
  }

  id<MTLTexture> tex = [ctx->heap newTextureWithDescriptor:desc];
  if (!tex || !tex.isSparse || tex.firstMipmapInTail >= tex.mipmapLevelCount) {
    BW_SPARSE_RELEASE(tex);
    __atomic_fetch_add(&ctx->fallbackAllocations, 1, __ATOMIC_RELAXED);
    return nil;
  }

  /* Map the mipmap tail immediately so low-res fallback data is always resident. */
  if (!bw_sparse_commit_region_map(ctx, tex, MTLRegionMake2D(0, 0, 1, 1), tex.firstMipmapInTail, 0)) {
    BW_SPARSE_RELEASE(tex);
    __atomic_fetch_add(&ctx->fallbackAllocations, 1, __ATOMIC_RELAXED);
    return nil;
  }
  __atomic_fetch_add(&ctx->tilesMapped, 1, __ATOMIC_RELAXED);

  BWSparseTextureRecord *rec = [[BWSparseTextureRecord alloc] init];
#if __has_feature(objc_arc)
  rec->ctx = ctx;
#else
  rec->ctx = [ctx retain];
#endif
  rec->width = (uint32_t)tex.width;
  rec->height = (uint32_t)tex.height;
  rec->mipCount = (uint32_t)tex.mipmapLevelCount;
  rec->firstMipInTail = (uint32_t)tex.firstMipmapInTail;
  rec->tileW = (uint32_t)tile.width;
  rec->tileH = (uint32_t)tile.height;
  rec->tailMapped = true;

  uint32_t tracked = rec->firstMipInTail < BW_SPARSE_MAX_TRACKED_MIPS ? rec->firstMipInTail : BW_SPARSE_MAX_TRACKED_MIPS;
  for (uint32_t m = 0; m < tracked; m++) {
    uint32_t mw = rec->width >> m;
    uint32_t mh = rec->height >> m;
    if (!mw)
      mw = 1u;
    if (!mh)
      mh = 1u;
    rec->gridW[m] = bw_sparse_tile_grid_dim(mw, rec->tileW);
    rec->gridH[m] = bw_sparse_tile_grid_dim(mh, rec->tileH);
    size_t count = (size_t)rec->gridW[m] * (size_t)rec->gridH[m];
    if (count > 0 && count <= 65536u)
      rec->mapped[m] = (uint8_t *)calloc(count, sizeof(uint8_t));
  }

  objc_setAssociatedObject(tex, &bw_sparse_texture_rec_key, rec, OBJC_ASSOCIATION_RETAIN_NONATOMIC);
  BW_SPARSE_RELEASE(rec);
  __atomic_fetch_add(&ctx->texturesCreated, 1, __ATOMIC_RELAXED);
  return tex;
}

/* Demand-maps destination tiles before a blit writes to a transparently auto-sparse texture.
 * O(1) fast-path no-op for every regular or D3D12 placement-sparse texture. */
static inline void
bw_sparse_ensure_mapped_for_blit(
    id<MTLTexture> dst, uint32_t level, uint32_t slice, MTLOrigin origin, MTLSize size
) {
  if (!dst)
    return;
  BWSparseTextureRecord *rec = objc_getAssociatedObject(dst, &bw_sparse_texture_rec_key);
  if (!rec)
    return;

  os_unfair_lock_lock(&rec->lock);
  if (level >= rec->firstMipInTail) {
    if (!rec->tailMapped) {
      if (bw_sparse_commit_region_map(rec->ctx, dst, MTLRegionMake2D(0, 0, 1, 1), rec->firstMipInTail, slice)) {
        rec->tailMapped = true;
        __atomic_fetch_add(&rec->ctx->tilesMapped, 1, __ATOMIC_RELAXED);
      }
    }
    os_unfair_lock_unlock(&rec->lock);
    return;
  }

  if (level >= BW_SPARSE_MAX_TRACKED_MIPS || !rec->mapped[level]) {
    os_unfair_lock_unlock(&rec->lock);
    return;
  }

  uint32_t tx = 0, ty = 0, tw = 0, th = 0;
  if (!bw_sparse_pixel_to_tile_region(
          (uint32_t)origin.x, (uint32_t)origin.y, (uint32_t)size.width, (uint32_t)size.height, rec->tileW, rec->tileH,
          rec->gridW[level], rec->gridH[level], &tx, &ty, &tw, &th
      )) {
    os_unfair_lock_unlock(&rec->lock);
    return;
  }

  bool needs_map = false;
  uint32_t gw = rec->gridW[level];
  for (uint32_t y = ty; y < ty + th && !needs_map; y++) {
    for (uint32_t x = tx; x < tx + tw; x++) {
      if (!rec->mapped[level][y * gw + x]) {
        needs_map = true;
        break;
      }
    }
  }

  if (needs_map) {
    MTLRegion reg = MTLRegionMake2D(tx, ty, tw, th);
    if (bw_sparse_commit_region_map(rec->ctx, dst, reg, level, slice)) {
      uint64_t newly = 0;
      for (uint32_t y = ty; y < ty + th; y++) {
        for (uint32_t x = tx; x < tx + tw; x++) {
          if (!rec->mapped[level][y * gw + x]) {
            rec->mapped[level][y * gw + x] = 1u;
            newly++;
          }
        }
      }
      __atomic_fetch_add(&rec->ctx->tilesMapped, newly, __ATOMIC_RELAXED);
    }
  }
  os_unfair_lock_unlock(&rec->lock);
}

static inline void
bw_sparse_ensure_mapped_all_mips(id<MTLTexture> dst) {
  if (!dst)
    return;
  BWSparseTextureRecord *rec = objc_getAssociatedObject(dst, &bw_sparse_texture_rec_key);
  if (!rec)
    return;
  for (uint32_t m = 0; m < rec->mipCount; m++) {
    uint32_t mw = rec->width >> m;
    uint32_t mh = rec->height >> m;
    if (!mw)
      mw = 1u;
    if (!mh)
      mh = 1u;
    bw_sparse_ensure_mapped_for_blit(dst, m, 0, MTLOriginMake(0, 0, 0), MTLSizeMake(mw, mh, 1));
  }
}

/* Encodes getTextureAccessCounters with capability check and safe zero-fill fallback. */
static inline void
bw_sparse_encode_get_access_counters(
    id<MTLBlitCommandEncoder> encoder, id<MTLTexture> texture, MTLRegion region, NSUInteger mipLevel, NSUInteger slice,
    bool resetCounters, id<MTLBuffer> countersBuffer, NSUInteger countersBufferOffset
) {
  if (!encoder || !countersBuffer)
    return;
  uint64_t tile_count = (uint64_t)region.size.width * (uint64_t)region.size.height * (uint64_t)region.size.depth;
  uint64_t byte_len = tile_count * sizeof(uint32_t);
  if (!byte_len || countersBufferOffset + byte_len > countersBuffer.length)
    return;

  bool supported = false;
  if (texture && texture.isSparse &&
      [encoder respondsToSelector:@selector
               (getTextureAccessCounters:region:mipLevel:slice:resetCounters:countersBuffer:countersBufferOffset:)]) {
    struct WMTSparseTextureCapabilities caps = bw_sparse_query_device_caps(texture.device);
    supported = caps.access_counters_supported != 0;
  }

  if (supported) {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
    [encoder getTextureAccessCounters:texture
                               region:region
                             mipLevel:mipLevel
                                slice:slice
                        resetCounters:resetCounters ? YES : NO
                       countersBuffer:countersBuffer
                 countersBufferOffset:countersBufferOffset];
#pragma clang diagnostic pop
  } else {
    /* Deterministic fallback: zero the destination range so callers never read stale garbage. */
    [encoder fillBuffer:countersBuffer range:NSMakeRange(countersBufferOffset, (NSUInteger)byte_len) value:0];
  }
}

/* Encodes resetTextureAccessCounters with capability check and safe no-op fallback. */
static inline void
bw_sparse_encode_reset_access_counters(
    id<MTLBlitCommandEncoder> encoder, id<MTLTexture> texture, MTLRegion region, NSUInteger mipLevel, NSUInteger slice
) {
  if (!encoder || !texture || !texture.isSparse)
    return;
  if (![encoder respondsToSelector:@selector(resetTextureAccessCounters:region:mipLevel:slice:)])
    return;
  struct WMTSparseTextureCapabilities caps = bw_sparse_query_device_caps(texture.device);
  if (!caps.access_counters_supported)
    return;
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
  [encoder resetTextureAccessCounters:texture region:region mipLevel:mipLevel slice:slice];
#pragma clang diagnostic pop
}

/* Encodes batched MTLResourceStateCommandEncoder tile mappings safely. */
static inline void
bw_sparse_encode_update_mappings(
    id<MTLResourceStateCommandEncoder> encoder, id<MTLTexture> texture, enum WMTSparseMappingMode mode,
    const struct WMTSparseTileRegion *regions, uint64_t count
) {
  if (!encoder || !texture || !texture.isSparse || !regions || !count)
    return;

  MTLSparseTextureMappingMode mtl_mode =
      (mode == WMTSparseMappingModeUnmap) ? MTLSparseTextureMappingModeUnmap : MTLSparseTextureMappingModeMap;

  enum { kBatch = 64 };
  MTLRegion mtl_regions[kBatch];
  NSUInteger mtl_mips[kBatch];
  NSUInteger mtl_slices[kBatch];

  uint64_t offset = 0;
  while (offset < count) {
    uint64_t n = count - offset;
    if (n > kBatch)
      n = kBatch;
    for (uint64_t i = 0; i < n; i++) {
      const struct WMTSparseTileRegion *r = &regions[offset + i];
      mtl_regions[i] = MTLRegionMake3D(
          (NSUInteger)r->origin.x, (NSUInteger)r->origin.y, (NSUInteger)r->origin.z, (NSUInteger)r->size.width,
          (NSUInteger)r->size.height, (NSUInteger)r->size.depth
      );
      mtl_mips[i] = (NSUInteger)r->mip_level;
      mtl_slices[i] = (NSUInteger)r->slice;
    }
    [encoder updateTextureMappings:texture
                              mode:mtl_mode
                           regions:mtl_regions
                         mipLevels:mtl_mips
                            slices:mtl_slices
                        numRegions:(NSUInteger)n];
    offset += n;
  }
}

#endif /* __OBJC__ */

#endif /* BW_SPARSE_STREAMING_H */
