/*
 * Copyright 2026 Feifan He for CodeWeavers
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

#include "winemetal.h"
#include <algorithm>
#include <cstdint>
#include <vector>

namespace mullion {

enum RenderPassDiscardMask : uint8_t {
  kRenderPassDiscardNone = 0,
  kRenderPassDiscardColor = 1u << 0,
  kRenderPassDiscardDepth = 1u << 1,
  kRenderPassDiscardStencil = 1u << 2,
  kRenderPassDiscardAll = kRenderPassDiscardColor | kRenderPassDiscardDepth | kRenderPassDiscardStencil,
};

struct RenderPassSubresourceKey {
  uint8_t mip_start = 0;
  uint8_t mip_end = 0;
  uint16_t array_start = 0;
  uint16_t array_end = 0;
  uint32_t depth_plane = 0;
  uint16_t array_length = 0;
  bool whole_allocation = true;
};

struct RenderPassDiscardSpec {
  const void *allocation = nullptr;
  RenderPassSubresourceKey subresource{};
  uint8_t mask = kRenderPassDiscardAll;

  static constexpr RenderPassDiscardSpec
  Whole(const void *allocation, uint8_t mask = kRenderPassDiscardAll) {
    RenderPassDiscardSpec spec{};
    spec.allocation = allocation;
    spec.subresource.whole_allocation = true;
    spec.mask = mask;
    return spec;
  }

  static constexpr RenderPassDiscardSpec
  Subresource(
      const void *allocation, uint8_t mip_start, uint8_t mip_end, uint16_t array_start, uint16_t array_end,
      uint32_t depth_plane, uint16_t array_length, uint8_t mask
  ) {
    RenderPassDiscardSpec spec{};
    spec.allocation = allocation;
    spec.subresource.mip_start = mip_start;
    spec.subresource.mip_end = mip_end;
    spec.subresource.array_start = array_start;
    spec.subresource.array_end = array_end;
    spec.subresource.depth_plane = depth_plane;
    spec.subresource.array_length = array_length;
    spec.subresource.whole_allocation = false;
    spec.mask = mask;
    return spec;
  }

  constexpr bool
  matches(
      const void *att_allocation, uint8_t mip_start, uint8_t mip_end, uint16_t array_start, uint16_t array_end,
      uint32_t depth_plane, uint16_t pass_array_length, uint8_t plane_bit
  ) const {
    if (!allocation || att_allocation != allocation || !(mask & plane_bit))
      return false;
    if (subresource.whole_allocation)
      return true;
    return subresource.mip_start == mip_start && subresource.mip_end == mip_end &&
           subresource.array_start == array_start && subresource.array_end == array_end &&
           subresource.depth_plane == depth_plane && subresource.array_length == pass_array_length;
  }
};

constexpr enum WMTStoreAction
DowngradeStoreActionOnDiscard(enum WMTStoreAction action) {
  if (action == WMTStoreActionStore)
    return WMTStoreActionDontCare;
  if (action == WMTStoreActionStoreAndMultisampleResolve)
    return WMTStoreActionMultisampleResolve;
  return action;
}

constexpr enum WMTStoreAction
ResolvePassStoreAction(bool discards_src) {
  return discards_src ? WMTStoreActionMultisampleResolve : WMTStoreActionStoreAndMultisampleResolve;
}

// A read-only depth or stencil plane may be sampled as an SRV concurrently by other tiles
// of the same TBDR render pass; keep Store so Metal cannot discard or invalidate memory
// while another tile reads it.
constexpr bool
CanDowngradeDepthStencilStore(uint8_t dsv_readonly_flags, uint8_t plane_bit) {
  if (plane_bit == kRenderPassDiscardDepth)
    return (dsv_readonly_flags & 1u) == 0;
  if (plane_bit == kRenderPassDiscardStencil)
    return (dsv_readonly_flags & 2u) == 0;
  return false;
}

inline void
CancelPendingDiscards(std::vector<RenderPassDiscardSpec> &pending, const void *allocation, uint8_t cleared_mask) {
  if (!allocation || !cleared_mask)
    return;
  for (auto &entry : pending) {
    if (entry.allocation == allocation)
      entry.mask &= static_cast<uint8_t>(~cleared_mask);
  }
  std::erase_if(pending, [](const RenderPassDiscardSpec &entry) { return entry.mask == kRenderPassDiscardNone; });
}

inline bool
HasPendingDiscard(
    const std::vector<RenderPassDiscardSpec> &pending, const void *att_allocation, uint8_t mip_start, uint8_t mip_end,
    uint16_t array_start, uint16_t array_end, uint32_t depth_plane, uint16_t pass_array_length, uint8_t plane_bit
) {
  return std::ranges::any_of(pending, [&](const RenderPassDiscardSpec &entry) {
    return entry.matches(
        att_allocation, mip_start, mip_end, array_start, array_end, depth_plane, pass_array_length, plane_bit
    );
  });
}

} // namespace mullion
