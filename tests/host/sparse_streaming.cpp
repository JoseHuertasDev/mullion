#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include "unix/sparse_streaming.h"
#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

static void
test_grid_and_eligibility() {
  assert(bw_sparse_tile_grid_dim(1024, 64) == 16);
  assert(bw_sparse_tile_grid_dim(1000, 64) == 16);
  assert(bw_sparse_tile_grid_dim(1, 64) == 1);
  assert(bw_sparse_tile_grid_dim(0, 64) == 0);

  uint32_t tx = 0, ty = 0, tw = 0, th = 0;
  assert(bw_sparse_pixel_to_tile_region(60, 60, 16, 16, 64, 64, 16, 16, &tx, &ty, &tw, &th));
  assert(tx == 0 && ty == 0 && tw == 2 && th == 2);

  assert(bw_sparse_pixel_to_tile_region(128, 64, 64, 64, 64, 64, 16, 16, &tx, &ty, &tw, &th));
  assert(tx == 2 && ty == 1 && tw == 1 && th == 1);

  assert(!bw_sparse_pixel_to_tile_region(2048, 0, 64, 64, 64, 64, 16, 16, &tx, &ty, &tw, &th));

  WMTTextureInfo base{};
  base.pixel_format = WMTPixelFormatRGBA8Unorm;
  base.width = 2048;
  base.height = 2048;
  base.depth = 1;
  base.array_length = 1;
  base.type = WMTTextureType2D;
  base.mipmap_level_count = 12;
  base.sample_count = 1;
  base.usage = WMTTextureUsageShaderRead;
  base.options = WMTResourceStorageModePrivate;
  base.placement_sparse_page_size = (WMTSparsePageSize)0;
  assert(bw_sparse_texture_eligible(&base, 2048));

  // D3D12 placement-sparse textures must never be intercepted.
  WMTTextureInfo d3d12_sparse = base;
  d3d12_sparse.placement_sparse_page_size = WMTSparsePageSize16;
  assert(!bw_sparse_texture_eligible(&d3d12_sparse, 2048));

  // RenderTarget, ShaderWrite, PixelFormatView, Lossy, MSAA, Shared, small, single-mip, Depth must be rejected.
  WMTTextureInfo rt = base;
  rt.usage = (WMTTextureUsage)(WMTTextureUsageShaderRead | WMTTextureUsageRenderTarget);
  assert(!bw_sparse_texture_eligible(&rt, 2048));

  WMTTextureInfo writable = base;
  writable.usage = (WMTTextureUsage)(WMTTextureUsageShaderRead | WMTTextureUsageShaderWrite);
  assert(!bw_sparse_texture_eligible(&writable, 2048));

  WMTTextureInfo shared = base;
  shared.options = WMTResourceStorageModeShared;
  assert(!bw_sparse_texture_eligible(&shared, 2048));

  WMTTextureInfo small_tex = base;
  small_tex.width = 1024;
  assert(!bw_sparse_texture_eligible(&small_tex, 2048));

  WMTTextureInfo one_mip = base;
  one_mip.mipmap_level_count = 1;
  assert(!bw_sparse_texture_eligible(&one_mip, 2048));

  WMTTextureInfo depth = base;
  depth.pixel_format = WMTPixelFormatDepth32Float;
  assert(!bw_sparse_texture_eligible(&depth, 2048));
}

static void
test_planner_access_hysteresis_eviction_and_fallback() {
  constexpr uint32_t W = 4, H = 4;
  std::vector<bw_sparse_tile_state> tiles(W * H);
  memset(tiles.data(), 0, tiles.size() * sizeof(bw_sparse_tile_state));

  // Pin (0,0) as already resident.
  tiles[0].resident = 1;
  tiles[0].pinned = 1;

  // Tick 1: access (1,0), (2,0), (3,0) with varying counts; test prioritization + horizontal coalescing.
  std::vector<uint32_t> counters(W * H, 0);
  counters[0] = 64;
  counters[1] = 200;
  counters[2] = 500;
  counters[3] = 300;
  counters[4] = 100;

  bw_sparse_plan_config cfg = bw_sparse_default_plan_config(/*tile_budget=*/4, /*allow_eviction=*/true);
  cfg.evict_idle_frames = 3;
  cfg.max_maps_per_tick = 3;

  bw_sparse_region_op ops[32];
  bw_sparse_plan_stats st{};
  uint32_t n = bw_sparse_plan_step(tiles.data(), W, H, counters.data(), 0, 0, cfg, ops, 32, &st);
  // Top 3 unmapped are (2,0)=500, (3,0)=300, (1,0)=200 -> contiguous horizontal run x=1, width=3, y=0!
  assert(st.tiles_mapped == 3);
  assert(st.resident_tiles == 4);
  assert(st.tiles_unmapped == 0);
  assert(n == 1);
  assert(ops[0].mode == WMTSparseMappingModeMap);
  assert(ops[0].x == 1 && ops[0].y == 0 && ops[0].width == 3 && ops[0].height == 1);
  assert(!tiles[4].resident);

  // Tick 2 & 3: zero misses on resident tiles (simulating GPU L1/L2 cache hits). Hysteresis (<3) must keep them!
  std::fill(counters.begin(), counters.end(), 0);
  n = bw_sparse_plan_step(tiles.data(), W, H, counters.data(), 0, 0, cfg, ops, 32, &st);
  assert(n == 0 && st.tiles_unmapped == 0 && st.resident_tiles == 4);
  n = bw_sparse_plan_step(tiles.data(), W, H, counters.data(), 0, 0, cfg, ops, 32, &st);
  assert(n == 0 && st.tiles_unmapped == 0 && st.resident_tiles == 4);

  // Tick 4: idle_frames hits 3 -> unpinned (1..3, 0) evict, while pinned (0,0) remains resident.
  n = bw_sparse_plan_step(tiles.data(), W, H, counters.data(), 0, 0, cfg, ops, 32, &st);
  assert(st.tiles_unmapped == 3);
  assert(st.resident_tiles == 1);
  assert(tiles[0].resident == 1);
  assert(n == 1 && ops[0].mode == WMTSparseMappingModeUnmap && ops[0].x == 1 && ops[0].width == 3);

  // Write-once safety: allow_eviction=false must NEVER evict resident tiles.
  std::fill(counters.begin(), counters.end(), 0);
  counters[1] = 100;
  cfg.allow_eviction = false;
  cfg.evict_idle_frames = 1;
  n = bw_sparse_plan_step(tiles.data(), W, H, counters.data(), 0, 0, cfg, ops, 32, &st);
  assert(st.tiles_mapped == 1 && tiles[1].resident == 1);
  std::fill(counters.begin(), counters.end(), 0);
  for (int i = 0; i < 5; i++) {
    n = bw_sparse_plan_step(tiles.data(), W, H, counters.data(), 0, 0, cfg, ops, 32, &st);
    assert(n == 0 && st.tiles_unmapped == 0 && tiles[1].resident == 1);
  }

  // Fallback mode (counters == nullptr): progressive row-major mapping within budget.
  cfg.tile_budget = 6;
  cfg.max_maps_per_tick = 2;
  n = bw_sparse_plan_step(tiles.data(), W, H, nullptr, 0, 0, cfg, ops, 32, &st);
  assert(st.fallback_progressive == 1);
  assert(st.tiles_mapped == 2);
  assert(st.resident_tiles == 4);
  assert(n == 1 && ops[0].mode == WMTSparseMappingModeMap && ops[0].x == 2 && ops[0].width == 2);
}

static void
test_metal_sparse_streaming_and_fallbacks() {
  @autoreleasepool {
    id<MTLDevice> device = MTLCreateSystemDefaultDevice();
    if (!device) {
      printf("SKIP: no Metal device\n");
      exit(77);
    }

    // 1. Verify env-disabled fallback.
    setenv("MULLION_SPARSE_STREAMING", "0", 1);
    unsetenv("MULLION_SPARSE_ACCESS_COUNTERS");
    WMTSparseTextureCapabilities disabled_caps = bw_sparse_query_device_caps(device);
    assert(disabled_caps.supported == 0);
    assert(disabled_caps.fallback_reason == WMTSparseFallbackDisabledByEnv);

    // 2. Verify access-counters-disabled fallback (sparse heap still works, counters cleanly disabled).
    unsetenv("MULLION_SPARSE_STREAMING");
    setenv("MULLION_SPARSE_ACCESS_COUNTERS", "0", 1);
    WMTSparseTextureCapabilities no_counter_caps = bw_sparse_query_device_caps(device);
    if ([device supportsFamily:MTLGPUFamilyApple6]) {
      assert(no_counter_caps.supported == 1);
      assert(no_counter_caps.access_counters_supported == 0);
      assert(no_counter_caps.fallback_reason == WMTSparseFallbackAccessCountersUnavailable);
    }

    // 3. Query real hardware capabilities.
    unsetenv("MULLION_SPARSE_ACCESS_COUNTERS");
    WMTSparseTextureCapabilities caps = bw_sparse_query_device_caps(device);
    printf("metal_sparse_streaming: device=%s supported=%u access_counters=%u tile_bytes=%u fallback=%u\n",
           device.name.UTF8String, caps.supported, caps.access_counters_supported, caps.tile_size_bytes,
           caps.fallback_reason);
    if (!caps.supported) {
      printf("SKIP: GPU does not support Metal Sparse Textures\n");
      return;
    }
    assert(caps.tile_size_bytes >= 16384);

    // 4. End-to-end sparse texture streaming loop with real GPU access counters + pixel verification.
    MTLSize tile = [device sparseTileSizeWithTextureType:MTLTextureType2D
                                             pixelFormat:MTLPixelFormatRGBA8Unorm
                                             sampleCount:1];
    assert(tile.width > 0 && tile.height > 0);
    constexpr uint32_t kGridW = 16, kGridH = 16;
    const uint32_t texW = (uint32_t)tile.width * kGridW;
    const uint32_t texH = (uint32_t)tile.height * kGridH;

    MTLHeapDescriptor *hd = [MTLHeapDescriptor new];
    hd.type = MTLHeapTypeSparse;
    hd.storageMode = MTLStorageModePrivate;
    hd.size = (NSUInteger)caps.tile_size_bytes * 64;
    id<MTLHeap> heap = [device newHeapWithDescriptor:hd];
    assert(heap != nil);

    MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                                                  width:texW
                                                                                 height:texH
                                                                              mipmapped:YES];
    td.storageMode = MTLStorageModePrivate;
    td.usage = MTLTextureUsageShaderRead;
    id<MTLTexture> sparseTex = [heap newTextureWithDescriptor:td];
    assert(sparseTex != nil && sparseTex.isSparse);
    assert(sparseTex.firstMipmapInTail < sparseTex.mipmapLevelCount);

    id<MTLCommandQueue> queue = [device newCommandQueue];
    assert(queue != nil);

    // Map ONLY the mipmap tail and tile (0,0) initially.
    {
      id<MTLCommandBuffer> cb = [queue commandBuffer];
      id<MTLResourceStateCommandEncoder> rse = [cb resourceStateCommandEncoder];
      assert(rse != nil);
      WMTSparseTileRegion initial[2] = {
          {{0, 0, 0}, {1, 1, 1}, sparseTex.firstMipmapInTail, 0},
          {{0, 0, 0}, {1, 1, 1}, 0, 0},
      };
      bw_sparse_encode_update_mappings(rse, sparseTex, WMTSparseMappingModeMap, initial, 2);
      [rse endEncoding];
      [cb commit];
      [cb waitUntilCompleted];
      assert(cb.status == MTLCommandBufferStatusCompleted);
    }
    NSUInteger used_initial = heap.usedSize;
    assert(used_initial == (NSUInteger)caps.tile_size_bytes * 2);

    // Build compute kernel sampling a 2x2 tile region (128x128 px for 64x64 tiles) at mip 0.
    NSString *src = @"#include <metal_stdlib>\nusing namespace metal;\n"
                     "kernel void sample_quad(texture2d<float> t [[texture(0)]], "
                     "device uchar4 *out [[buffer(0)]], constant uint &stride [[buffer(1)]], "
                     "uint2 gid [[thread_position_in_grid]]) {\n"
                     "  constexpr sampler s(filter::nearest, mip_filter::nearest);\n"
                     "  float2 uv = (float2(gid) + 0.5) / float2(t.get_width(), t.get_height());\n"
                     "  float4 c = t.sample(s, uv, level(0.0));\n"
                     "  out[gid.y * stride + gid.x] = uchar4(clamp(c * 255.0 + 0.5, 0.0, 255.0));\n"
                     "}\n";
    NSError *err = nil;
    id<MTLLibrary> lib = [device newLibraryWithSource:src options:nil error:&err];
    assert(lib != nil);
    id<MTLFunction> fn = [lib newFunctionWithName:@"sample_quad"];
    id<MTLComputePipelineState> pso = [device newComputePipelineStateWithFunction:fn error:&err];
    assert(pso != nil);

    const uint32_t sampleW = (uint32_t)tile.width * 2;
    const uint32_t sampleH = (uint32_t)tile.height * 2;
    id<MTLBuffer> sampleOut = [device newBufferWithLength:sampleW * sampleH * 4 options:MTLResourceStorageModeShared];
    id<MTLBuffer> counterBuf = [device newBufferWithLength:4 * 4 * sizeof(uint32_t)
                                                   options:MTLResourceStorageModeShared];
    memset(counterBuf.contents, 0xCC, counterBuf.length);

    // Pass 1: sample 2x2 tiles -> read GPU access counters for 4x4 top-left tile region.
    {
      id<MTLCommandBuffer> cb = [queue commandBuffer];
      id<MTLComputeCommandEncoder> ce = [cb computeCommandEncoder];
      [ce setComputePipelineState:pso];
      [ce setTexture:sparseTex atIndex:0];
      [ce setBuffer:sampleOut offset:0 atIndex:0];
      [ce setBytes:&sampleW length:sizeof(sampleW) atIndex:1];
      [ce dispatchThreads:MTLSizeMake(sampleW, sampleH, 1) threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
      [ce endEncoding];

      id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
      bw_sparse_encode_get_access_counters(blit, sparseTex, MTLRegionMake2D(0, 0, 4, 4), 0, 0, true, counterBuf, 0);
      [blit endEncoding];
      [cb commit];
      [cb waitUntilCompleted];
      assert(cb.status == MTLCommandBufferStatusCompleted);
    }

    // Feed real GPU counters (or fallback nullptr if unsupported) into bw_sparse_plan_step.
    std::vector<bw_sparse_tile_state> grid(4 * 4);
    memset(grid.data(), 0, grid.size() * sizeof(bw_sparse_tile_state));
    grid[0].resident = 1;
    grid[0].pinned = 1;

    bw_sparse_plan_config pcfg = bw_sparse_default_plan_config(/*tile_budget=*/16, /*allow_eviction=*/true);
    pcfg.evict_idle_frames = 2;
    bw_sparse_region_op plan_ops[32];
    bw_sparse_plan_stats pst{};
    const uint32_t *counter_ptr = caps.access_counters_supported ? (const uint32_t *)counterBuf.contents : nullptr;
    if (counter_ptr) {
      // Tiles (0,0), (1,0), (0,1), (1,1) were sampled; tiles in rows 2..3 were not.
      assert(counter_ptr[0] > 0 && counter_ptr[1] > 0);
      assert(counter_ptr[4] > 0 && counter_ptr[5] > 0);
      assert(counter_ptr[8] == 0 && counter_ptr[15] == 0);
    }
    uint32_t num_ops = bw_sparse_plan_step(grid.data(), 4, 4, counter_ptr, 0, 0, pcfg, plan_ops, 32, &pst);
    assert(num_ops > 0);
    if (counter_ptr) {
      assert(pst.tiles_mapped == 3); // (1,0), (0,1), (1,1)
      assert(grid[1].resident && grid[4].resident && grid[5].resident);
      assert(!grid[2].resident && !grid[8].resident);
    }

    // Apply planned mappings on GPU and upload distinct RGBA colors to newly mapped tiles (1,0) and (0,1).
    std::vector<WMTSparseTileRegion> mtl_ops(num_ops);
    for (uint32_t i = 0; i < num_ops; i++) {
      assert(plan_ops[i].mode == WMTSparseMappingModeMap);
      mtl_ops[i] = {{plan_ops[i].x, plan_ops[i].y, 0},
                    {plan_ops[i].width, plan_ops[i].height, 1},
                    plan_ops[i].mip_level,
                    plan_ops[i].slice};
    }

    const size_t tileBytesRGBA = tile.width * tile.height * 4;
    id<MTLBuffer> uploadA = [device newBufferWithLength:tileBytesRGBA options:MTLResourceStorageModeShared];
    id<MTLBuffer> uploadB = [device newBufferWithLength:tileBytesRGBA options:MTLResourceStorageModeShared];
    uint32_t *pA = (uint32_t *)uploadA.contents;
    uint32_t *pB = (uint32_t *)uploadB.contents;
    for (size_t i = 0; i < tile.width * tile.height; i++) {
      pA[i] = 0xFF336699u; // RGBA = (0x99, 0x66, 0x33, 0xFF)
      pB[i] = 0xFF11AA55u; // RGBA = (0x55, 0xAA, 0x11, 0xFF)
    }

    {
      id<MTLCommandBuffer> cb = [queue commandBuffer];
      id<MTLResourceStateCommandEncoder> rse = [cb resourceStateCommandEncoder];
      bw_sparse_encode_update_mappings(rse, sparseTex, WMTSparseMappingModeMap, mtl_ops.data(), mtl_ops.size());
      [rse endEncoding];

      id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
      [blit copyFromBuffer:uploadA
                 sourceOffset:0
            sourceBytesPerRow:tile.width * 4
          sourceBytesPerImage:tileBytesRGBA
                   sourceSize:MTLSizeMake(tile.width, tile.height, 1)
                    toTexture:sparseTex
             destinationSlice:0
             destinationLevel:0
            destinationOrigin:MTLOriginMake(tile.width, 0, 0)];
      [blit copyFromBuffer:uploadB
                 sourceOffset:0
            sourceBytesPerRow:tile.width * 4
          sourceBytesPerImage:tileBytesRGBA
                   sourceSize:MTLSizeMake(tile.width, tile.height, 1)
                    toTexture:sparseTex
             destinationSlice:0
             destinationLevel:0
            destinationOrigin:MTLOriginMake(0, tile.height, 0)];
      [blit endEncoding];

      id<MTLComputeCommandEncoder> ce = [cb computeCommandEncoder];
      [ce setComputePipelineState:pso];
      [ce setTexture:sparseTex atIndex:0];
      [ce setBuffer:sampleOut offset:0 atIndex:0];
      [ce setBytes:&sampleW length:sizeof(sampleW) atIndex:1];
      [ce dispatchThreads:MTLSizeMake(sampleW, sampleH, 1) threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
      [ce endEncoding];

      [cb commit];
      [cb waitUntilCompleted];
      assert(cb.status == MTLCommandBufferStatusCompleted);
    }

    // Verify GPU sampled exact streamed pixels from tile (1,0) and tile (0,1).
    const uint32_t *sampled = (const uint32_t *)sampleOut.contents;
    assert(sampled[0 * sampleW + tile.width + 1] == 0xFF336699u);
    assert(sampled[(tile.height + 1) * sampleW + 1] == 0xFF11AA55u);
    NSUInteger used_after_map = heap.usedSize;
    assert(used_after_map > used_initial);

    // Evict cold tiles after 2 zero-access ticks and verify heap physical memory shrinks back!
    std::vector<uint32_t> zeros(16, 0);
    (void)bw_sparse_plan_step(grid.data(), 4, 4, zeros.data(), 0, 0, pcfg, plan_ops, 32, &pst);
    uint32_t unmap_ops = bw_sparse_plan_step(grid.data(), 4, 4, zeros.data(), 0, 0, pcfg, plan_ops, 32, &pst);
    assert(unmap_ops > 0 && pst.tiles_unmapped >= 3);
    std::vector<WMTSparseTileRegion> unmap_regs(unmap_ops);
    for (uint32_t i = 0; i < unmap_ops; i++) {
      assert(plan_ops[i].mode == WMTSparseMappingModeUnmap);
      unmap_regs[i] = {{plan_ops[i].x, plan_ops[i].y, 0},
                       {plan_ops[i].width, plan_ops[i].height, 1},
                       plan_ops[i].mip_level,
                       plan_ops[i].slice};
    }
    {
      id<MTLCommandBuffer> cb = [queue commandBuffer];
      id<MTLResourceStateCommandEncoder> rse = [cb resourceStateCommandEncoder];
      bw_sparse_encode_update_mappings(rse, sparseTex, WMTSparseMappingModeUnmap, unmap_regs.data(), unmap_regs.size());
      [rse endEncoding];
      [cb commit];
      [cb waitUntilCompleted];
      assert(cb.status == MTLCommandBufferStatusCompleted);
    }
    assert(heap.usedSize == used_initial);

    // 5. Non-sparse texture fallback for getTextureAccessCounters: must zero buffer cleanly with no GPU error.
    id<MTLTexture> regularTex = [device newTextureWithDescriptor:td];
    assert(regularTex != nil && !regularTex.isSparse);
    memset(counterBuf.contents, 0xEE, counterBuf.length);
    {
      id<MTLCommandBuffer> cb = [queue commandBuffer];
      id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
      bw_sparse_encode_get_access_counters(blit, regularTex, MTLRegionMake2D(0, 0, 4, 4), 0, 0, true, counterBuf, 0);
      [blit endEncoding];
      [cb commit];
      [cb waitUntilCompleted];
      assert(cb.status == MTLCommandBufferStatusCompleted);
    }
    const uint32_t *fb_vals = (const uint32_t *)counterBuf.contents;
    for (int i = 0; i < 16; i++)
      assert(fb_vals[i] == 0);

    // 6. Transparent opt-in auto-sparse path (MULLION_SPARSE_STREAMING=1) + demand-map-on-blit + readback.
    setenv("MULLION_SPARSE_STREAMING", "1", 1);
    WMTTextureInfo autoInfo{};
    autoInfo.pixel_format = WMTPixelFormatRGBA8Unorm;
    autoInfo.width = 2048;
    autoInfo.height = 2048;
    autoInfo.depth = 1;
    autoInfo.array_length = 1;
    autoInfo.type = WMTTextureType2D;
    autoInfo.mipmap_level_count = 12;
    autoInfo.sample_count = 1;
    autoInfo.usage = WMTTextureUsageShaderRead;
    autoInfo.options = WMTResourceStorageModePrivate;
    autoInfo.placement_sparse_page_size = (WMTSparsePageSize)0;

    MTLTextureDescriptor *autoDesc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                                                        width:2048
                                                                                       height:2048
                                                                                    mipmapped:YES];
    autoDesc.storageMode = MTLStorageModePrivate;
    autoDesc.usage = MTLTextureUsageShaderRead;

    id<MTLTexture> autoTex = bw_sparse_try_new_texture(device, autoDesc, &autoInfo);
    assert(autoTex != nil && autoTex.isSparse);

    // Demand-map a single tile via bw_sparse_ensure_mapped_for_blit, copy in, read back, verify exact pixels.
    id<MTLBuffer> readback = [device newBufferWithLength:tileBytesRGBA options:MTLResourceStorageModeShared];
    memset(readback.contents, 0, tileBytesRGBA);
    MTLOrigin writeOrigin = MTLOriginMake(tile.width * 2, tile.height, 0);
    MTLSize writeSize = MTLSizeMake(tile.width, tile.height, 1);
    bw_sparse_ensure_mapped_for_blit(autoTex, 0, 0, writeOrigin, writeSize);
    {
      id<MTLCommandBuffer> cb = [queue commandBuffer];
      id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
      [blit copyFromBuffer:uploadA
                 sourceOffset:0
            sourceBytesPerRow:tile.width * 4
          sourceBytesPerImage:tileBytesRGBA
                   sourceSize:writeSize
                    toTexture:autoTex
             destinationSlice:0
             destinationLevel:0
            destinationOrigin:writeOrigin];
      [blit copyFromTexture:autoTex
                   sourceSlice:0
                   sourceLevel:0
                  sourceOrigin:writeOrigin
                    sourceSize:writeSize
                      toBuffer:readback
             destinationOffset:0
        destinationBytesPerRow:tile.width * 4
      destinationBytesPerImage:tileBytesRGBA];
      [blit endEncoding];
      [cb commit];
      [cb waitUntilCompleted];
      assert(cb.status == MTLCommandBufferStatusCompleted);
    }
    const uint32_t *rb = (const uint32_t *)readback.contents;
    assert(rb[0] == 0xFF336699u && rb[tile.width * tile.height - 1] == 0xFF336699u);

    // D3D12 placement-sparse descriptor must return nil (never intercepted).
    WMTTextureInfo d3d12Info = autoInfo;
    d3d12Info.placement_sparse_page_size = WMTSparsePageSize16;
    assert(bw_sparse_try_new_texture(device, autoDesc, &d3d12Info) == nil);

    unsetenv("MULLION_SPARSE_STREAMING");
    printf("metal_sparse_streaming: all GPU + planner + fallback checks passed "
           "(heap initial=%luB mapped=%luB evicted=%luB)\n",
           (unsigned long)used_initial, (unsigned long)used_after_map, (unsigned long)heap.usedSize);
  }
}

int
main() {
  test_grid_and_eligibility();
  test_planner_access_hysteresis_eviction_and_fallback();
  test_metal_sparse_streaming_and_fallbacks();
  return 0;
}
