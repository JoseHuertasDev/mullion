#pragma once

#import <Metal/Metal.h>
#include "../winemetal.h"

static inline void
NormalizeMemorylessActions(id<MTLTexture> tex, MTLLoadAction *load, MTLStoreAction *store) {
  if ((*load == MTLLoadActionLoad || *store == MTLStoreActionStore ||
       *store == MTLStoreActionStoreAndMultisampleResolve) &&
      tex.storageMode == MTLStorageModeMemoryless) {
    if (*load == MTLLoadActionLoad)
      *load = MTLLoadActionDontCare;
    if (*store == MTLStoreActionStore)
      *store = MTLStoreActionDontCare;
    else if (*store == MTLStoreActionStoreAndMultisampleResolve)
      *store = MTLStoreActionMultisampleResolve;
  }
}

static inline void
SetRenderPassColorAttachment(
    MTLRenderPassColorAttachmentDescriptor *att, const struct WMTColorAttachmentInfo *src
) {
  id<MTLTexture> tex = (__bridge id<MTLTexture>)(void *)src->texture;
  MTLLoadAction load = (MTLLoadAction)src->load_action;
  MTLStoreAction store = (MTLStoreAction)src->store_action;
  NormalizeMemorylessActions(tex, &load, &store);

  att.texture = tex;
  att.level = src->level;
  att.slice = src->slice;
  att.depthPlane = src->depth_plane;
  att.loadAction = load;
  att.storeAction = store;
  if (load == MTLLoadActionClear) {
    att.clearColor = MTLClearColorMake(src->clear_color.r, src->clear_color.g, src->clear_color.b, src->clear_color.a);
  }
  if (src->resolve_texture) {
    att.resolveTexture = (__bridge id<MTLTexture>)(void *)src->resolve_texture;
    att.resolveLevel = src->resolve_level;
    att.resolveSlice = src->resolve_slice;
    att.resolveDepthPlane = src->resolve_depth_plane;
  }
}

// Only for a new descriptor. A reused one would retain the previous pass's textures in unused slots.
static inline void
SetRenderPassColors(MTLRenderPassDescriptor *descriptor, const struct WMTRenderPassInfo *info) {
  MTLRenderPassColorAttachmentDescriptorArray *colorAttachments = descriptor.colorAttachments;
  for (unsigned i = 0; i < 8; i++) {
    if (!info->colors[i].texture)
      continue;
    SetRenderPassColorAttachment(colorAttachments[i], &info->colors[i]);
  }
}

static inline void
SetRenderPassDepth(MTLRenderPassDepthAttachmentDescriptor *att, const struct WMTDepthAttachmentInfo *src) {
  id<MTLTexture> tex = (__bridge id<MTLTexture>)(void *)src->texture;
  MTLLoadAction load = (MTLLoadAction)src->load_action;
  MTLStoreAction store = (MTLStoreAction)src->store_action;
  NormalizeMemorylessActions(tex, &load, &store);

  att.texture = tex;
  att.level = src->level;
  att.slice = src->slice;
  att.depthPlane = src->depth_plane;
  att.loadAction = load;
  att.storeAction = store;
  if (load == MTLLoadActionClear)
    att.clearDepth = src->clear_depth;
}

static inline void
SetRenderPassStencil(MTLRenderPassStencilAttachmentDescriptor *att, const struct WMTStencilAttachmentInfo *src) {
  id<MTLTexture> tex = (__bridge id<MTLTexture>)(void *)src->texture;
  MTLLoadAction load = (MTLLoadAction)src->load_action;
  MTLStoreAction store = (MTLStoreAction)src->store_action;
  NormalizeMemorylessActions(tex, &load, &store);

  att.texture = tex;
  att.level = src->level;
  att.slice = src->slice;
  att.depthPlane = src->depth_plane;
  att.loadAction = load;
  att.storeAction = store;
  if (load == MTLLoadActionClear)
    att.clearStencil = src->clear_stencil;
}
