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

#include <algorithm>
#include <cstdint>

namespace mullion {

// Parameter block passed to `cs_resize_upscale_depth` in `mullion_command.metal` (buffer(0)).
// Layout matches Metal `struct UpscaleDepthParams { uint2 src_origin; uint2 src_size; uint2 dst_size; };`.
struct UpscaleDepthParams {
  uint32_t src_x = 0;
  uint32_t src_y = 0;
  uint32_t src_w = 0;
  uint32_t src_h = 0;
  uint32_t dst_w = 0;
  uint32_t dst_h = 0;
};
static_assert(sizeof(UpscaleDepthParams) == 24, "UpscaleDepthParams must match MSL uint2[3] layout");

struct UpscaleDepthPlanInput {
  bool use_drs_staging = false;
  bool depth_has_stencil = false;
  uint32_t color_w = 0;
  uint32_t color_h = 0;
  uint32_t depth_w = 0;
  uint32_t depth_h = 0;
  uint32_t content_w = 0;
  uint32_t content_h = 0;
  uint32_t scaler_in_w = 0;
  uint32_t scaler_in_h = 0;
  uint32_t depth_offset_x = 0;
  uint32_t depth_offset_y = 0;
};

struct UpscaleDepthPlan {
  UpscaleDepthParams params{};
  uint32_t dispatch_w = 0;
  uint32_t dispatch_h = 0;
  uint32_t prop_depth_x = 0;
  uint32_t prop_depth_y = 0;
  bool copy_content = false;
};

inline uint32_t
UpscaleContentOffset(uint32_t offset, uint32_t size, uint32_t extent) {
  return size >= extent ? 0 : std::min(offset, extent - size);
}

// Plan `cs_resize_upscale_depth` mapping, dispatch size, and MetalFX depth content offset when `resize_depth` runs.
//
// Under DRS staging with a stencil-bearing depth format (e.g. Depth32Float_Stencil8), `resize_depth` converts the
// depth plane into a backing-sized R32Float texture (`scaler_in_w x scaler_in_h`). When the source depth texture
// unambiguously holds render-resolution content (exact `content_w x content_h`, or the same backing dimensions as
// `color` with `depth >= content`), copy the active subrect 1:1 into `[0..content_w, 0..content_h)` at `(0, 0)` so
// MetalFX (`inputContentWidth/Height = content_w x content_h`) reads depth aligned with staged color/motion/reactive.
//
// Conservative scope: textures whose dimensions match neither `content` nor `color` (e.g. display-resolution or
// half-resolution depth) and all non-DRS paths keep full-texture resampling into `scaler_in_w x scaler_in_h`.
inline UpscaleDepthPlan
PlanUpscaleDepthConvert(const UpscaleDepthPlanInput &in) {
  UpscaleDepthPlan plan{};
  if (in.depth_w == 0 || in.depth_h == 0 || in.scaler_in_w == 0 || in.scaler_in_h == 0)
    return plan;

  const uint32_t content_w = std::clamp(in.content_w, 1u, in.scaler_in_w);
  const uint32_t content_h = std::clamp(in.content_h, 1u, in.scaler_in_h);

  const bool depth_fits_content = in.depth_w >= content_w && in.depth_h >= content_h;
  const bool depth_matches_content = in.depth_w == content_w && in.depth_h == content_h;
  const bool depth_matches_color =
      in.color_w != 0 && in.color_h != 0 && in.depth_w == in.color_w && in.depth_h == in.color_h;
  const bool copy_content =
      in.use_drs_staging && in.depth_has_stencil && depth_fits_content &&
      (depth_matches_content || depth_matches_color);

  if (copy_content) {
    const uint32_t src_x = UpscaleContentOffset(in.depth_offset_x, content_w, in.depth_w);
    const uint32_t src_y = UpscaleContentOffset(in.depth_offset_y, content_h, in.depth_h);
    plan.params = {src_x, src_y, content_w, content_h, content_w, content_h};
    plan.dispatch_w = content_w;
    plan.dispatch_h = content_h;
    plan.prop_depth_x = 0;
    plan.prop_depth_y = 0;
    plan.copy_content = true;
    return plan;
  }

  plan.params = {0, 0, in.depth_w, in.depth_h, in.scaler_in_w, in.scaler_in_h};
  plan.dispatch_w = in.scaler_in_w;
  plan.dispatch_h = in.scaler_in_h;
  const uint64_t scaled_x = uint64_t(in.depth_offset_x) * in.scaler_in_w / in.depth_w;
  const uint64_t scaled_y = uint64_t(in.depth_offset_y) * in.scaler_in_h / in.depth_h;
  plan.prop_depth_x =
      UpscaleContentOffset(uint32_t(std::min<uint64_t>(scaled_x, in.scaler_in_w)), content_w, in.scaler_in_w);
  plan.prop_depth_y =
      UpscaleContentOffset(uint32_t(std::min<uint64_t>(scaled_y, in.scaler_in_h)), content_h, in.scaler_in_h);
  plan.copy_content = false;
  return plan;
}

} // namespace mullion
