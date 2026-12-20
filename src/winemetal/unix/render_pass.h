#pragma once

#import <Metal/Metal.h>
#include "../winemetal.h"

// Only for a new descriptor. A reused one would retain the previous pass's textures in unused slots.
static inline void
SetRenderPassColors(MTLRenderPassDescriptor *descriptor, const struct WMTRenderPassInfo *info) {
  MTLRenderPassColorAttachmentDescriptorArray *colorAttachments = descriptor.colorAttachments;
  for (unsigned i = 0; i < 8; i++) {
    if (!info->colors[i].texture)
      continue;
    MTLRenderPassColorAttachmentDescriptor *att = colorAttachments[i];
    att.texture = (__bridge id<MTLTexture>)(void *)info->colors[i].texture;
    att.level = info->colors[i].level;
    att.slice = info->colors[i].slice;
    att.depthPlane = info->colors[i].depth_plane;
    att.loadAction = (MTLLoadAction)info->colors[i].load_action;
    att.storeAction = (MTLStoreAction)info->colors[i].store_action;
    if (info->colors[i].load_action == WMTLoadActionClear) {
      att.clearColor = MTLClearColorMake(
          info->colors[i].clear_color.r, info->colors[i].clear_color.g, info->colors[i].clear_color.b,
          info->colors[i].clear_color.a
      );
    }
    if (info->colors[i].resolve_texture) {
      att.resolveTexture = (__bridge id<MTLTexture>)(void *)info->colors[i].resolve_texture;
      att.resolveLevel = info->colors[i].resolve_level;
      att.resolveSlice = info->colors[i].resolve_slice;
      att.resolveDepthPlane = info->colors[i].resolve_depth_plane;
    }
  }
}
