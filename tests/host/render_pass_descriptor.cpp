#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include "unix/render_pass.h"
#include <cassert>
#include <chrono>
#include <cstdio>
#include <cstring>

static MTLRenderPassDescriptor *
build_fast(const WMTRenderPassInfo *info) {
  MTLRenderPassDescriptor *descriptor = [[MTLRenderPassDescriptor alloc] init];
  SetRenderPassColors(descriptor, info);
  if (info->depth.texture)
    SetRenderPassDepth(descriptor.depthAttachment, &info->depth);
  if (info->stencil.texture)
    SetRenderPassStencil(descriptor.stencilAttachment, &info->stencil);
  return descriptor;
}

static MTLRenderPassDescriptor *
build_legacy(const WMTRenderPassInfo *info) {
  MTLRenderPassDescriptor *descriptor = [[MTLRenderPassDescriptor alloc] init];
  for (unsigned i = 0; i < 8; i++) {
    descriptor.colorAttachments[i].clearColor = MTLClearColorMake(
        info->colors[i].clear_color.r, info->colors[i].clear_color.g, info->colors[i].clear_color.b,
        info->colors[i].clear_color.a
    );
    descriptor.colorAttachments[i].level = info->colors[i].level;
    descriptor.colorAttachments[i].slice = info->colors[i].slice;
    descriptor.colorAttachments[i].depthPlane = info->colors[i].depth_plane;
    descriptor.colorAttachments[i].texture = (__bridge id<MTLTexture>)(void *)info->colors[i].texture;
    descriptor.colorAttachments[i].loadAction = (MTLLoadAction)info->colors[i].load_action;
    descriptor.colorAttachments[i].storeAction = (MTLStoreAction)info->colors[i].store_action;
    descriptor.colorAttachments[i].resolveTexture = (__bridge id<MTLTexture>)(void *)info->colors[i].resolve_texture;
    descriptor.colorAttachments[i].resolveLevel = info->colors[i].resolve_level;
    descriptor.colorAttachments[i].resolveSlice = info->colors[i].resolve_slice;
    descriptor.colorAttachments[i].resolveDepthPlane = info->colors[i].resolve_depth_plane;
  }
  return descriptor;
}

int
main(int argc, char **argv) {
  @autoreleasepool {
    id<MTLDevice> device = MTLCreateSystemDefaultDevice();
    if (!device)
      return 77;

    MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
                                                                                  width:32
                                                                                 height:32
                                                                              mipmapped:YES];
    td.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
    td.storageMode = MTLStorageModePrivate;
    id<MTLTexture> rt0 = [device newTextureWithDescriptor:td];
    id<MTLTexture> rt3 = [device newTextureWithDescriptor:td];

    MTLTextureDescriptor *msaaTd = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
                                                                                      width:32
                                                                                     height:32
                                                                                  mipmapped:NO];
    msaaTd.textureType = MTLTextureType2DMultisample;
    msaaTd.sampleCount = 4;
    msaaTd.usage = MTLTextureUsageRenderTarget;
    msaaTd.storageMode = MTLStorageModePrivate;
    id<MTLTexture> msaa = [device newTextureWithDescriptor:msaaTd];

    assert(rt0 && rt3 && msaa);
    // A hole in the target array must not shift later slots.
    WMTRenderPassInfo info{};
    info.colors[0].texture = (obj_handle_t)(__bridge void *)rt0;
    info.colors[0].level = 1;
    info.colors[0].load_action = WMTLoadActionClear;
    info.colors[0].store_action = WMTStoreActionStore;
    info.colors[0].clear_color = {0.25, 0.5, 0.75, 1.0};

    info.colors[3].texture = (obj_handle_t)(__bridge void *)rt3;
    info.colors[3].load_action = WMTLoadActionLoad;
    info.colors[3].store_action = WMTStoreActionStore;

    MTLRenderPassDescriptor *fast = build_fast(&info);
    assert(fast.colorAttachments[0].texture == rt0);
    assert(fast.colorAttachments[0].level == 1);
    assert(fast.colorAttachments[0].loadAction == MTLLoadActionClear);
    assert(fast.colorAttachments[0].clearColor.red == 0.25);
    assert(fast.colorAttachments[0].clearColor.blue == 0.75);
    assert(fast.colorAttachments[1].texture == nil);
    assert(fast.colorAttachments[2].texture == nil);
    assert(fast.colorAttachments[3].texture == rt3);
    assert(fast.colorAttachments[3].loadAction == MTLLoadActionLoad);
    assert(fast.colorAttachments[7].texture == nil);

    id<MTLCommandQueue> queue = [device newCommandQueue];
    id<MTLCommandBuffer> cmd = [queue commandBuffer];
    id<MTLRenderCommandEncoder> enc = [cmd renderCommandEncoderWithDescriptor:fast];
    assert(enc != nil);
    [enc endEncoding];

    // The resolve destination is independent of the clear color.
    WMTRenderPassInfo msaaInfo{};
    msaaInfo.colors[0].texture = (obj_handle_t)(__bridge void *)msaa;
    msaaInfo.colors[0].load_action = WMTLoadActionClear;
    msaaInfo.colors[0].store_action = WMTStoreActionMultisampleResolve;
    msaaInfo.colors[0].resolve_texture = (obj_handle_t)(__bridge void *)rt0;
    msaaInfo.colors[0].resolve_level = 0;
    MTLRenderPassDescriptor *msaaPass = build_fast(&msaaInfo);
    assert(msaaPass.colorAttachments[0].texture == msaa);
    assert(msaaPass.colorAttachments[0].resolveTexture == rt0);
    id<MTLRenderCommandEncoder> msaaEnc = [cmd renderCommandEncoderWithDescriptor:msaaPass];
    assert(msaaEnc != nil);
    [msaaEnc endEncoding];

    // Per-plane depth/stencil actions: preserve depth while discarding stencil, and memoryless normalization.
    MTLTextureDescriptor *dsTd = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatDepth32Float_Stencil8
                                                                                    width:32
                                                                                   height:32
                                                                                mipmapped:NO];
    dsTd.usage = MTLTextureUsageRenderTarget;
    dsTd.storageMode = MTLStorageModePrivate;
    id<MTLTexture> ds = [device newTextureWithDescriptor:dsTd];
    assert(ds != nil);

    WMTRenderPassInfo dsInfo{};
    dsInfo.colors[0].texture = (obj_handle_t)(__bridge void *)rt0;
    dsInfo.colors[0].load_action = WMTLoadActionLoad;
    dsInfo.colors[0].store_action = WMTStoreActionStore;
    dsInfo.depth.texture = (obj_handle_t)(__bridge void *)ds;
    dsInfo.depth.load_action = WMTLoadActionClear;
    dsInfo.depth.store_action = WMTStoreActionStore;
    dsInfo.depth.clear_depth = 0.5f;
    dsInfo.stencil.texture = (obj_handle_t)(__bridge void *)ds;
    dsInfo.stencil.load_action = WMTLoadActionDontCare;
    dsInfo.stencil.store_action = WMTStoreActionDontCare;
    dsInfo.stencil.clear_stencil = 0xAA;

    MTLRenderPassDescriptor *dsPass = build_fast(&dsInfo);
    assert(dsPass.depthAttachment.texture == ds);
    assert(dsPass.depthAttachment.loadAction == MTLLoadActionClear);
    assert(dsPass.depthAttachment.storeAction == MTLStoreActionStore);
    assert(dsPass.depthAttachment.clearDepth == 0.5);
    assert(dsPass.stencilAttachment.texture == ds);
    assert(dsPass.stencilAttachment.loadAction == MTLLoadActionDontCare);
    assert(dsPass.stencilAttachment.storeAction == MTLStoreActionDontCare);
    assert(dsPass.stencilAttachment.clearStencil == 0); // skipped when load_action != Clear
    id<MTLRenderCommandEncoder> dsEnc = [cmd renderCommandEncoderWithDescriptor:dsPass];
    assert(dsEnc != nil);
    [dsEnc endEncoding];

    // Memoryless MSAA + depth/stencil attachments normalize Load->DontCare, Store->DontCare,
    // and StoreAndMultisampleResolve->MultisampleResolve for zero DRAM traffic.
    if ([device supportsFamily:MTLGPUFamilyApple1]) {
      MTLTextureDescriptor *memMsaaTd = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
                                                                                           width:32
                                                                                          height:32
                                                                                       mipmapped:NO];
      memMsaaTd.textureType = MTLTextureType2DMultisample;
      memMsaaTd.sampleCount = 4;
      memMsaaTd.usage = MTLTextureUsageRenderTarget;
      memMsaaTd.storageMode = MTLStorageModeMemoryless;
      id<MTLTexture> memMsaa = [device newTextureWithDescriptor:memMsaaTd];

      MTLTextureDescriptor *memDsTd = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatDepth32Float_Stencil8
                                                                                         width:32
                                                                                        height:32
                                                                                     mipmapped:NO];
      memDsTd.textureType = MTLTextureType2DMultisample;
      memDsTd.sampleCount = 4;
      memDsTd.usage = MTLTextureUsageRenderTarget;
      memDsTd.storageMode = MTLStorageModeMemoryless;
      id<MTLTexture> memDs = [device newTextureWithDescriptor:memDsTd];
      assert(memMsaa && memDs);

      WMTRenderPassInfo memInfo{};
      memInfo.colors[0].texture = (obj_handle_t)(__bridge void *)memMsaa;
      memInfo.colors[0].load_action = WMTLoadActionLoad;
      memInfo.colors[0].store_action = WMTStoreActionStoreAndMultisampleResolve;
      memInfo.colors[0].resolve_texture = (obj_handle_t)(__bridge void *)rt0;
      memInfo.depth.texture = (obj_handle_t)(__bridge void *)memDs;
      memInfo.depth.load_action = WMTLoadActionLoad;
      memInfo.depth.store_action = WMTStoreActionStore;
      memInfo.stencil.texture = (obj_handle_t)(__bridge void *)memDs;
      memInfo.stencil.load_action = WMTLoadActionClear;
      memInfo.stencil.store_action = WMTStoreActionStore;
      memInfo.stencil.clear_stencil = 7;

      MTLRenderPassDescriptor *memPass = build_fast(&memInfo);
      assert(memPass.colorAttachments[0].loadAction == MTLLoadActionDontCare);
      assert(memPass.colorAttachments[0].storeAction == MTLStoreActionMultisampleResolve);
      assert(memPass.colorAttachments[0].resolveTexture == rt0);
      assert(memPass.depthAttachment.loadAction == MTLLoadActionDontCare);
      assert(memPass.depthAttachment.storeAction == MTLStoreActionDontCare);
      assert(memPass.stencilAttachment.loadAction == MTLLoadActionClear);
      assert(memPass.stencilAttachment.storeAction == MTLStoreActionDontCare);
      assert(memPass.stencilAttachment.clearStencil == 7);

      id<MTLRenderCommandEncoder> memEnc = [cmd renderCommandEncoderWithDescriptor:memPass];
      assert(memEnc != nil);
      [memEnc endEncoding];
    }

    [cmd commit];
    [cmd waitUntilCompleted];
    assert(cmd.status == MTLCommandBufferStatusCompleted);

    // Compare the CPU cost of setting up a single color target, excluding GPU work.
    if (argc > 1 && std::strcmp(argv[1], "--bench") == 0) {
      WMTRenderPassInfo single{};
      single.colors[0].texture = (obj_handle_t)(__bridge void *)rt0;
      single.colors[0].load_action = WMTLoadActionLoad;
      single.colors[0].store_action = WMTStoreActionStore;
      constexpr int N = 20000;
      auto t0 = std::chrono::steady_clock::now();
      for (int i = 0; i < N; i++) {
        @autoreleasepool {
          (void)build_legacy(&single);
        }
      }
      auto t1 = std::chrono::steady_clock::now();
      for (int i = 0; i < N; i++) {
        @autoreleasepool {
          (void)build_fast(&single);
        }
      }
      auto t2 = std::chrono::steady_clock::now();
      double legacy_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
      double fast_ms = std::chrono::duration<double, std::milli>(t2 - t1).count();
      std::printf("legacy=%.2f ms  fast=%.2f ms  speedup=%.2fx\n", legacy_ms, fast_ms, legacy_ms / fast_ms);
    }

    std::puts("PASS: render_pass_descriptor (sparse MRT, clear/load, MSAA resolve)");
  }
  return 0;
}
