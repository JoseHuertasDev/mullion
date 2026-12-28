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

#include <deque>
#include <variant>
#include "util_cpu_fence.hpp"
#include <functional>
#include <algorithm>
#include "com/com_guid.hpp"
#include "com/com_pointer.hpp"
#include "d3d12_acceleration_structure.hpp"
#include "d3d12_command_allocator.hpp"
#include "d3d12_device.hpp"
#include "mullion_async_presenter.hpp"
#include "mullion_render_pass.hpp"
#include "mullion_scaler.hpp"
#include "mullion_submission.hpp"
#include "d3d12_pageable.hpp"
#include "dxgi_interfaces.h"
#include "dxgi_frame_latency.hpp"
#include "log/log.hpp"
#include "util_env.hpp"
#include "util_svector.hpp"
#include "mullion_capture.hpp"
#include "mullion_diag.hpp"
#include "mullion_command_constants.hpp"
#include <atomic>
#include <charconv>
#include <fstream>
#include <iomanip>
#include <limits>
#include <span>
#include <type_traits>
#include <unordered_map>
#include <sstream>
#include "mullion_memory.hpp"
#include "d3d10_1.h"
#include "d3d11_4.h"
#include "mullion_qos.hpp"
#include "util_hotpatch.h"
#include <chrono>
#include <unordered_map>

namespace mullion {

constexpr auto kCommandQueueSize = 32u;
const bool native_ui_enabled = env::getEnvVar("MULLION_D3D12_NATIVE_UI") == "1";
const std::string dump_frames = env::getEnvVar("MULLION_D3D12_DUMP_FRAMES"); // as d3d12_device.hpp declares it

struct ComputeOverlapStats {
  uint32_t overlaps = 0;
  uint32_t barriers = 0;
  bool has_dispatch = false;
  bool force_concurrent = false;
};

static void
AccumulateComputeOverlap(const wmtcmd_base *cmd, ComputeOverlapStats &s, bool ordered_before) {
  bool unordered = s.has_dispatch && !ordered_before;
  bool barriered = s.has_dispatch && ordered_before;
  for (; cmd; cmd = static_cast<const wmtcmd_base *>(cmd->next.ptr)) {
    switch (cmd->type) {
    case WMTComputeCommandDispatch:
    case WMTComputeCommandDispatchIndirect:
    case WMTComputeCommandDispatchThreads:
      if (unordered)
        s.overlaps++;
      else if (barriered)
        s.barriers++;
      unordered = true;
      barriered = false;
      s.has_dispatch = true;
      break;
    case WMTComputeCommandMemoryBarrier:
      if (unordered)
        barriered = true;
      unordered = false;
      break;
    case WMTComputeCommandExecuteCommandsInBuffer:
    case WMTComputeCommandExecuteCommandsInBufferIndirect:
    case WMTComputeCommandDispatchPart:
      s.force_concurrent = true;
      s.has_dispatch = true;
      break;
    default:
      break;
    }
  }
}

// a pass whose barriers equal or outnumber its unbarriered dispatch transitions runs serially, where Metal
// orders the dispatches itself and barriers cost nothing: a concurrent encoder's barriers take longer than that.
// a pass with more overlapping dispatches than barriers, or an indirect command buffer's, stays concurrent
static bool
DispatchesOverlap(const wmtcmd_base *cmd) {
  ComputeOverlapStats s{};
  AccumulateComputeOverlap(cmd, s, false);
  return s.force_concurrent || s.overlaps > s.barriers;
}

struct RootArgPatch {
  obj_handle_t orig_buffer;
  uint64_t orig_offset;
  obj_handle_t patch_buffer;
  uint64_t patch_offset;
};

struct RenderPassPatch {
  uint32_t first_entry = 0;
  uint32_t entry_count = 0;
  std::span<Stamp *const> markers{};
};

static size_t
RenderCommandSize(uint16_t type) {
  switch (WMTRenderCommandType(type)) {
  case WMTRenderCommandNop:
    return sizeof(wmtcmd_render_nop);
  case WMTRenderCommandUseResource:
    return sizeof(wmtcmd_render_useresource);
  case WMTRenderCommandSetVertexBuffer:
  case WMTRenderCommandSetFragmentBuffer:
  case WMTRenderCommandSetFragmentScratch:
  case WMTRenderCommandSetMeshBuffer:
  case WMTRenderCommandSetObjectBuffer:
    return sizeof(wmtcmd_render_setbuffer);
  case WMTRenderCommandSetBufferOffsets:
    return sizeof(wmtcmd_render_setbufferoffsets);
  case WMTRenderCommandDrawWithOffsets:
    return sizeof(wmtcmd_render_setbufferoffsets) + sizeof(WMTDirectDraw);
  case WMTRenderCommandSetVertexBytes:
  case WMTRenderCommandSetFragmentBytes:
  case WMTRenderCommandSetMeshBytes:
    return sizeof(wmtcmd_render_setbytes);
  case WMTRenderCommandSetFragmentTexture:
    return sizeof(wmtcmd_render_settexture);
  case WMTRenderCommandSetRasterizerState:
    return sizeof(wmtcmd_render_setrasterizerstate);
  case WMTRenderCommandSetViewports:
    return sizeof(wmtcmd_render_setviewports);
  case WMTRenderCommandSetScissorRects:
    return sizeof(wmtcmd_render_setscissorrects);
  case WMTRenderCommandSetPSO:
    return sizeof(wmtcmd_render_setpso);
  case WMTRenderCommandSetDSSO:
    return sizeof(wmtcmd_render_setdsso);
  case WMTRenderCommandSetDepthStencilState:
    return sizeof(wmtcmd_render_setdepthstencilstate);
  case WMTRenderCommandSetBlendFactorAndStencilRef:
  case WMTRenderCommandSetBlendFactor:
    return sizeof(wmtcmd_render_setblendcolor);
  case WMTRenderCommandSetStencilRef:
    return sizeof(wmtcmd_render_setstencilref);
  case WMTRenderCommandSetDepthTestBounds:
    return sizeof(wmtcmd_render_setdepthtestbounds);
  case WMTRenderCommandSetVisibilityMode:
    return sizeof(wmtcmd_render_setvisibilitymode);
  case WMTRenderCommandDraw:
    return sizeof(wmtcmd_render_draw);
  case WMTRenderCommandDrawPatches:
    return sizeof(wmtcmd_render_draw_patches);
  case WMTRenderCommandDrawIndexed:
    return sizeof(wmtcmd_render_draw_indexed);
  case WMTRenderCommandDrawIndirect:
    return sizeof(wmtcmd_render_draw_indirect);
  case WMTRenderCommandDrawIndexedIndirect:
    return sizeof(wmtcmd_render_draw_indexed_indirect);
  case WMTRenderCommandDrawMeshThreadgroups:
    return sizeof(wmtcmd_render_draw_meshthreadgroups);
  case WMTRenderCommandDrawMeshThreadgroupsIndirect:
    return sizeof(wmtcmd_render_draw_meshthreadgroups_indirect);
  case WMTRenderCommandMemoryBarrier:
    return sizeof(wmtcmd_render_memory_barrier);
  case WMTRenderCommandMullionGeometryDraw:
  case WMTRenderCommandMullionMeshDraw:
    return sizeof(wmtcmd_render_mullion_geometry_draw);
  case WMTRenderCommandMullionGeometryDrawIndexed:
    return sizeof(wmtcmd_render_mullion_geometry_draw_indexed);
  case WMTRenderCommandMullionGeometryDrawIndirect:
    return sizeof(wmtcmd_render_mullion_geometry_draw_indirect);
  case WMTRenderCommandMullionGeometryDrawIndexedIndirect:
    return sizeof(wmtcmd_render_mullion_geometry_draw_indexed_indirect);
  case WMTRenderCommandMullionTessellationMeshDraw:
    return sizeof(wmtcmd_render_mullion_tessellation_mesh_draw);
  case WMTRenderCommandMullionTessellationMeshDrawIndexed:
    return sizeof(wmtcmd_render_mullion_tessellation_mesh_draw_indexed);
  case WMTRenderCommandMullionTessellationMeshDrawIndirect:
    return sizeof(wmtcmd_render_mullion_tessellation_mesh_draw_indirect);
  case WMTRenderCommandMullionTessellationMeshDrawIndexedIndirect:
    return sizeof(wmtcmd_render_mullion_tessellation_mesh_draw_indexed_indirect);
  case WMTRenderCommandUpdateFence:
  case WMTRenderCommandWaitForFence:
    return sizeof(wmtcmd_render_fence_op);
  case WMTRenderCommandSetViewport:
    return sizeof(wmtcmd_render_setviewport);
  case WMTRenderCommandSetScissorRect:
    return sizeof(wmtcmd_render_setscissorrect);
  case WMTRenderCommandDispatchThreadsPerTile:
    return sizeof(wmtcmd_render_dispatch_threads_per_tile);
  case WMTRenderCommandExecuteCommandsInBuffer:
    return sizeof(wmtcmd_render_executecommands);
  case WMTRenderCommandExecuteCommandsInBufferIndirect:
    return sizeof(wmtcmd_render_executecommands_indirect);
  default:
    return 0;
  }
}

static bool
RenderCommandsPatchable(const wmtcmd_render_nop *cmd_head) {
  for (const auto *cmd = static_cast<const wmtcmd_base *>(cmd_head->next.ptr); cmd;
       cmd = static_cast<const wmtcmd_base *>(cmd->next.ptr)) {
    if (!RenderCommandSize(cmd->type))
      return false;
  }
  return true;
}

template <typename Encoder>
static void
EncodePatchedRenderCommands(
    Encoder &encoder, const wmtcmd_render_nop *cmd_head, std::span<const RootArgPatch> patches
) {
  if (patches.empty()) {
    encoder.encodeCommands(cmd_head);
    return;
  }
  // Pre-compute exact cloned byte size (worst case: every SetBufferOffsets / DrawWithOffsets expands)
  size_t total_bytes = 0;
  for (const auto *cmd = static_cast<const wmtcmd_base *>(cmd_head->next.ptr); cmd;
       cmd = static_cast<const wmtcmd_base *>(cmd->next.ptr)) {
    size_t sz = RenderCommandSize(cmd->type);
    if (cmd->type == WMTRenderCommandSetBufferOffsets || cmd->type == WMTRenderCommandDrawWithOffsets)
      sz = 2 * ((sizeof(wmtcmd_render_setbuffer) + 15u) & ~size_t(15u)) +
           ((sizeof(wmtcmd_render_setbufferoffsets) + 15u) & ~size_t(15u)) +
           ((sizeof(wmtcmd_render_draw) + 15u) & ~size_t(15u));
    else if (sz < sizeof(wmtcmd_render_setbuffer))
      sz = sizeof(wmtcmd_render_setbuffer);
    total_bytes += (sz + 15u) & ~size_t(15u);
  }
  thread_local std::vector<std::byte> storage;
  if (storage.size() < total_bytes)
    storage.resize(total_bytes);

  auto find_patch = [&](obj_handle_t buf, uint64_t off) -> const RootArgPatch * {
    for (const auto &p : patches)
      if (p.orig_buffer == buf && p.orig_offset == off)
        return &p;
    return nullptr;
  };

  auto stage_set_buf_type = [](int stage) -> WMTRenderCommandType {
    switch (stage) {
    case 0: return WMTRenderCommandSetVertexBuffer;
    case 1: return WMTRenderCommandSetFragmentBuffer;
    case 2: return WMTRenderCommandSetMeshBuffer;
    default: return WMTRenderCommandSetObjectBuffer;
    }
  };

  wmtcmd_render_nop patched_head{};
  patched_head.type = WMTRenderCommandNop;
  patched_head.next.set(nullptr);
  wmtcmd_base *tail = reinterpret_cast<wmtcmd_base *>(&patched_head);
  size_t cursor = 0;

  obj_handle_t orig_buf[4] = {};
  bool currently_patched[4] = {};

  auto push_node = [&](const void *src, size_t sz) -> wmtcmd_base * {
    auto *dst = reinterpret_cast<wmtcmd_base *>(storage.data() + cursor);
    cursor += (sz + 15u) & ~size_t(15u);
    memcpy(dst, src, sz);
    dst->next.set(nullptr);
    tail->next.set(dst);
    tail = dst;
    return dst;
  };

  for (const auto *cmd = static_cast<const wmtcmd_base *>(cmd_head->next.ptr); cmd;
       cmd = static_cast<const wmtcmd_base *>(cmd->next.ptr)) {
    int stage = -1;
    bool is_offsets = false;
    switch (WMTRenderCommandType(cmd->type)) {
    case WMTRenderCommandSetVertexBuffer: stage = 0; break;
    case WMTRenderCommandSetFragmentBuffer: stage = 1; break;
    case WMTRenderCommandSetMeshBuffer: stage = 2; break;
    case WMTRenderCommandSetObjectBuffer: stage = 3; break;
    case WMTRenderCommandSetBufferOffsets:
    case WMTRenderCommandDrawWithOffsets: is_offsets = true; break;
    default: break;
    }
    if (stage >= 0) {
      const auto *c = reinterpret_cast<const wmtcmd_render_setbuffer *>(cmd);
      if (c->index == SM50_BINDING_INDEX_ROOT_ARGUMENTS) {
        orig_buf[stage] = c->buffer;
        wmtcmd_render_setbuffer repl = *c;
        if (const auto *p = find_patch(c->buffer, c->offset)) {
          repl.buffer = p->patch_buffer;
          repl.offset = p->patch_offset;
          currently_patched[stage] = true;
        } else {
          currently_patched[stage] = false;
        }
        push_node(&repl, sizeof(repl));
        continue;
      }
    } else if (is_offsets) {
      const auto *c = reinterpret_cast<const wmtcmd_render_setbufferoffsets *>(cmd);
      auto stage_index = [](enum WMTRenderStages st) -> int {
        switch (st) {
        case WMTRenderStageVertex: return 0;
        case WMTRenderStageFragment: return 1;
        case WMTRenderStageMesh: return 2;
        case WMTRenderStageObject: return 3;
        default: return -1;
        }
      };
      bool needs_rewrite = false;
      for (unsigned i = 0; i < c->count && i < 2; i++) {
        int s = stage_index(c->slots[i].stage);
        if (s >= 0 && c->slots[i].index == SM50_BINDING_INDEX_ROOT_ARGUMENTS &&
            (find_patch(orig_buf[s], c->offsets[i]) || currently_patched[s])) {
          needs_rewrite = true;
          break;
        }
      }
      if (needs_rewrite) {
        wmtcmd_render_setbufferoffsets kept{};
        kept.type = WMTRenderCommandSetBufferOffsets;
        kept.count = 0;
        kept.primitive_type = c->primitive_type;
        for (unsigned i = 0; i < c->count && i < 2; i++) {
          int s = stage_index(c->slots[i].stage);
          if (s >= 0 && c->slots[i].index == SM50_BINDING_INDEX_ROOT_ARGUMENTS) {
            if (const auto *p = find_patch(orig_buf[s], c->offsets[i])) {
              wmtcmd_render_setbuffer repl{};
              repl.type = stage_set_buf_type(s);
              repl.buffer = p->patch_buffer;
              repl.offset = p->patch_offset;
              repl.index = c->slots[i].index;
              currently_patched[s] = true;
              push_node(&repl, sizeof(repl));
              continue;
            }
            if (currently_patched[s]) {
              wmtcmd_render_setbuffer repl{};
              repl.type = stage_set_buf_type(s);
              repl.buffer = orig_buf[s];
              repl.offset = c->offsets[i];
              repl.index = c->slots[i].index;
              currently_patched[s] = false;
              push_node(&repl, sizeof(repl));
              continue;
            }
          }
          kept.slots[kept.count] = c->slots[i];
          kept.offsets[kept.count] = c->offsets[i];
          kept.count++;
        }
        if (kept.count > 0)
          push_node(&kept, sizeof(kept));
        if (cmd->type == WMTRenderCommandDrawWithOffsets) {
          const auto *dd = reinterpret_cast<const WMTDirectDraw *>(c + 1);
          wmtcmd_render_draw draw{};
          draw.type = WMTRenderCommandDraw;
          draw.primitive_type = c->primitive_type;
          draw.vertex_start = dd->vertex_start;
          draw.vertex_count = dd->vertex_count;
          draw.instance_count = dd->instance_count;
          draw.base_instance = dd->base_instance;
          push_node(&draw, sizeof(draw));
        }
        continue;
      }
    }
    push_node(cmd, RenderCommandSize(cmd->type));
  }
  encoder.encodeCommands(&patched_head);
}

const GUID kD3D12CommandQueueDownlevelUUID = {
    0x38a8c5ef, 0x7ccb, 0x4e81, {0x91, 0x4f, 0xa6, 0xe9, 0xd0, 0x72, 0xc4, 0x94}
};

// One presentation queue, under mutex_commit_. Learn the source views from actual Presents, never from a
// resolution or shader name. Rotate with the swap chain and forget the views whenever its scaler is replaced.
struct NativeUI {
  struct Source {
    obj_handle_t allocation;
    WMT::Reference<WMT::Texture> shown;
  };
  std::vector<Source> sources;
  Rc<SpatialScaler> scaler;
  WMT::Reference<WMT::Texture> output;
  uint32_t width = 0, height = 0, out_width = 0, out_height = 0;
  WMTPixelFormat format = WMTPixelFormatInvalid;
  obj_handle_t scene = 0, prepared = 0;
  const D3D12RenderEncoderData *pending = nullptr;
  WMT::Texture input{};
  bool announced = false;

  bool
  Present(TextureView &view, SpatialScaler *next, WMT::Texture upscaled) {
    scene = 0;
    auto ready = std::exchange(prepared, 0);
    if (!next || !upscaled || next != scaler.ptr() || upscaled.handle != output.handle) {
      sources.clear();
      scaler = nullptr;
      output = nullptr;
      ready = 0;
      if (!next || !upscaled)
        return false;
      width = view.texture.width();
      height = view.texture.height();
      out_width = upscaled.width();
      out_height = upscaled.height();
      format = upscaled.pixelFormat();
      if (!width || !height || out_width <= width || out_height <= height ||
          out_width > D3D12_REQ_TEXTURE2D_U_OR_V_DIMENSION || out_height > D3D12_REQ_TEXTURE2D_U_OR_V_DIMENSION ||
          uint64_t(width) * out_height != uint64_t(height) * out_width)
        return false;
      scaler = next;
      output = upscaled;
    }
    for (const auto &source : sources)
      if (source.shown.handle == view.texture.handle) {
        if (ready != source.shown.handle)
          return false;
        if (!std::exchange(announced, true))
          Logger::info(str::format("D3D12: MetalFX before native UI (", width, "x", height, " to ",
                                   out_width, "x", out_height, ")"));
        return true;
      }
    if (sources.size() < DXGI_MAX_SWAP_CHAIN_BUFFERS && view.texture.pixelFormat() == format &&
        view.texture.width() == width && view.texture.height() == height)
      sources.push_back({view.allocation->texture().handle, view.texture});
    return false;
  }

  // This is scratch for synchronous encoding, never part of the recording. Copy only a small, bounded overlay.
  // Keep the original descriptor, vertex and index bindings alive by encoding before the original draws.
  std::vector<std::byte> storage;
  wmtcmd_render_nop head{WMTRenderCommandNop};

  bool
  Commands(const D3D12RenderEncoderData &pass, bool overlay) {
    constexpr size_t limit = 128 * 1024;
    if (overlay && storage.empty())
      storage.resize(limit);
    size_t cursor = 0;
    auto *tail = reinterpret_cast<wmtcmd_base *>(&head);
    head.next.set(nullptr);
    auto copy = [&](const void *from, size_t size) -> void * {
      size_t aligned = (size + 15) & ~size_t(15);
      if (aligned > limit - cursor)
        return nullptr;
      cursor += aligned;
      return overlay ? memcpy(storage.data() + cursor - aligned, from, size) : nullptr;
    };
    unsigned draws = 0, quads = 0;
    bool viewport = false, scissor = false, pipeline = false;
    for (auto cmd = static_cast<const wmtcmd_base *>(pass.cmd_head.next.ptr); cmd;
         cmd = static_cast<const wmtcmd_base *>(cmd->next.ptr)) {
      auto size = RenderCommandSize(cmd->type);
      if (!size || size > limit - cursor)
        return false;
      auto dst = static_cast<wmtcmd_base *>(copy(cmd, size));
      if (overlay) {
        if (!dst)
          return false;
        tail->next.set(dst);
        tail = dst;
        tail->next.set(nullptr);
      }
      switch (WMTRenderCommandType(cmd->type)) {
      case WMTRenderCommandNop:
      case WMTRenderCommandSetVertexBuffer:
      case WMTRenderCommandSetFragmentBuffer:
      case WMTRenderCommandSetBufferOffsets:
      case WMTRenderCommandSetVertexBytes:
      case WMTRenderCommandSetFragmentBytes:
      case WMTRenderCommandSetRasterizerState:
      case WMTRenderCommandSetDepthStencilState:
      case WMTRenderCommandSetStencilRef:
      case WMTRenderCommandSetBlendFactor:
      case WMTRenderCommandSetBlendFactorAndStencilRef:
        break;
      case WMTRenderCommandSetPSO:
        pipeline = !!reinterpret_cast<const wmtcmd_render_setpso *>(cmd)->pso;
        break;
      case WMTRenderCommandSetViewports: {
        const auto &v = *reinterpret_cast<const wmtcmd_render_setviewports *>(cmd);
        auto src = static_cast<const WMTViewport *>(v.viewports.ptr);
        if (!src || !v.viewport_count || v.viewport_count > SM50_VIEWPORTS)
          return false;
        // The list repeats slot zero for a single viewport, then enlarges it about its
        // center. The VS uses the inverse from its original raster-scale binding.
        WMTViewport expected{0, 0, double(width), double(height), 0, 1};
        auto inverse = EnlargeViewports({&expected, 1}, D3D12_REQ_TEXTURE2D_U_OR_V_DIMENSION);
        for (unsigned i = 0; i < v.viewport_count; i++)
          if (src[i].originX != expected.originX || src[i].originY != expected.originY ||
              src[i].width != expected.width || src[i].height != expected.height)
            return false;
        if (overlay) {
          WMTViewport target{0, 0, double(out_width), double(out_height), 0, 1};
          if (EnlargeViewports({&target, 1}, D3D12_REQ_TEXTURE2D_U_OR_V_DIMENSION) != inverse)
            return false;
          auto scaled = static_cast<WMTViewport *>(copy(src, v.viewport_count * sizeof(*src)));
          if (!scaled)
            return false;
          for (unsigned i = 0; i < v.viewport_count; i++) {
            scaled[i].originX = target.originX;
            scaled[i].originY = target.originY;
            scaled[i].width = target.width;
            scaled[i].height = target.height;
          }
          reinterpret_cast<wmtcmd_render_setviewports *>(dst)->viewports.set(scaled);
        }
        viewport = true;
        break;
      }
      case WMTRenderCommandSetScissorRects: {
        const auto &v = *reinterpret_cast<const wmtcmd_render_setscissorrects *>(cmd);
        auto src = static_cast<const WMTScissorRect *>(v.scissor_rects.ptr);
        if (!src || !v.rect_count || v.rect_count > SM50_VIEWPORTS)
          return false;
        for (unsigned i = 1; i < v.rect_count; i++)
          if (src[i].width || src[i].height)
            return false;
        auto r = src[0];
        if (r.x > width || r.y > height || r.width > width - r.x || r.height > height - r.y ||
            (!overlay && (r.width != width || r.height != height)))
          return false;
        if (overlay) {
          auto scaled = static_cast<WMTScissorRect *>(copy(src, v.rect_count * sizeof(*src)));
          if (!scaled)
            return false;
          // Shared edges round identically, including at fractional scale factors.
          auto x = [&](uint64_t p) { return (p * out_width + width / 2) / width; };
          auto y = [&](uint64_t p) { return (p * out_height + height / 2) / height; };
          scaled[0] = {x(r.x), y(r.y), x(r.x + r.width) - x(r.x), y(r.y + r.height) - y(r.y)};
          reinterpret_cast<wmtcmd_render_setscissorrects *>(dst)->scissor_rects.set(scaled);
        }
        scissor = true;
        break;
      }
      case WMTRenderCommandDraw:
      case WMTRenderCommandDrawIndexed: {
        if (!viewport || !scissor || !pipeline)
          return false;
        if (cmd->type == WMTRenderCommandDraw) {
          const auto &draw = *reinterpret_cast<const wmtcmd_render_draw *>(cmd);
          if (overlay || draw.primitive_type != WMTPrimitiveTypeTriangle || draw.instance_count != 1 ||
              draw.vertex_count != 3)
            return false;
        } else {
          const auto &draw = *reinterpret_cast<const wmtcmd_render_draw_indexed *>(cmd);
          auto n = draw.index_count;
          if (draw.primitive_type != WMTPrimitiveTypeTriangle || draw.instance_count != 1 ||
              (overlay ? (!n || n % 6 || n > 4096) : n != 3))
            return false;
          quads += n == 6;
        }
        if (++draws > (overlay ? 512u : 1u))
          return false;
        break;
      }
      default:
        return false;
      }
    }
    return overlay ? quads >= 4 && quads * 2 >= draws : draws == 1;
  }

  // Called while finding list ends. A final ordering marker is harmless. No actual work may follow a candidate.
  void
  Observe(const EncoderData *pass) {
    pending = nullptr;
    if (pass->type != EncoderType::Render)
      return;
    auto &r = *static_cast<const D3D12RenderEncoderData *>(pass);
    auto &color = r.colors[0];
    if (r.render_target_count != 1 || !color.attachment || r.depth.attachment || r.stencil.attachment)
      return;
    auto allocation = color.attachment->allocation->texture().handle;
    auto src = std::ranges::find(sources, allocation, &Source::allocation);
    if (src == sources.end())
      return;
    bool overlay = std::exchange(scene, 0) == allocation;
    if (r.render_target_width != width || r.render_target_height != height || r.render_target_array_length > 1 ||
        r.default_raster_sample_count > 1 || r.programmed_samples || color.level || color.slice || color.depth_plane ||
        color.resolve_attachment || color.store_action != WMTStoreActionStore || r.before_head.next.ptr ||
        r.statistics || r.visibility_buffer || r.use_visibility_result || r.use_mesh || r.use_geometry ||
        r.use_tessellation || r.rasterless || r.shared_icb || r.omitted ||
        color.attachment.texture().pixelFormat() != format)
      return;
    if (r.presentation_draws == PresentationOpaque && Commands(r, false))
      scene = allocation;
    else if (overlay && color.load_action == WMTLoadActionLoad &&
             (r.presentation_draws == PresentationAlpha ||
              r.presentation_draws == (PresentationAlpha | PresentationAdditive)) && Commands(r, true)) {
      input = src->shown;
      pending = &r;
    }
  }
};

template <bool Metal4>
class MTLD3D12CommandQueueImpl : public MTLD3D12Pageable<MTLD3D12CommandQueue, IMTLSwapChainFactory> {

  D3D12_COMMAND_QUEUE_DESC desc_;
  NativeUI native_ui_;

  using MetalCommandBuffer = typename SubmissionQueue<Metal4>::Buffer;
  SubmissionQueue<Metal4> submit_;
  // Metal 4: an event that reaches a command buffer's sequence number once its work is done, where something waits for
  // that: a Signal has the queue signal it. a signal costs the GPU some 17 us (slot_events_), so no commit does. shared
  // with a Signal behind a closed gate, which can open after the queue is gone
  struct Completion {
    WMT::Reference<typename SubmissionQueue<Metal4>::Queue> queue;
    WMT::Reference<WMT::SharedEvent> event;
    // the highest number signaled, which only grows: a later one's signal covers those before it
    std::atomic<uint64_t> signaled = 0;
    mullion::mutex mutex;

    // once the command buffers up to `seq` are committed
    void
    Signal(uint64_t seq) {
      std::lock_guard<mullion::mutex> lock(mutex);
      if (signaled.load(std::memory_order_relaxed) >= seq)
        return;
      queue.signalEvent(event, seq);
      signaled.store(seq, std::memory_order_release);
    }
  };
  std::shared_ptr<Completion> completion_;
  // Metal 3: an aliasing barrier's command buffer signals it, and the next waits for it (CommittingScope::OrderAliases)
  WMT::Reference<WMT::SharedEvent> alias_event_;
  // Metal 3: a command buffer the CPU is likely to wait for signals its
  // slot's event with its sequence number after its work, and the completion thread waits for that, not for Metal to
  // call the buffer completed, which comes later (CommandBufferWaitingThread). an event of each slot's own: a value of
  // the slot's is the one buffer's, whatever order the queue's buffers end in. a signal costs the GPU some 17 us
  // (tests/native/completion_signal), so not every buffer has one: one that presents, and the one a Signal is
  // predicted to follow, as many command buffers after the last Signal as there were between the two before it
  // (a frame's submissions repeat). any other is waited for as before, so a wrong guess costs time, not order
  std::array<WMT::Reference<WMT::SharedEvent>, kCommandQueueSize> slot_events_;
  // under mutex_commit_: command buffers ended since the last Signal, and how many there were before it
  uint64_t ends_since_signal_ = 0, ends_between_signals_ = 0;
  // a Wait came after the last command buffer: set and cleared under mutex_commit_, read by Signal before it takes it
  std::atomic<bool> waited_ = false;
  std::atomic<uint64_t> targets_ready_ = 0;
  // under mutex_commit_: the last command buffer whose timestamps the CPU writes to a readback buffer (Following::cpu)
  uint64_t readback_seq_ = 0;
  uint64_t alias_value_ = 0;
  // Metal 4: the next command buffer's first encoder orders aliased memory too, for a barrier its command buffer ended
  // before an encoder could
  bool order_aliases_ = false;
  // Metal 4: an aliasing barrier between work of the buffer's one compute
  // encoder, which began with the last, is a barrier inside it (MTL4CommandBuffer_orderAliases), and is encoded on any
  // thread (Parallel). otherwise the next encoder begins with a barrier against all the queue's work before it
  WMT::Reference<WMT::Fence> fence_;
  // the clock of the timestamps the queue's work writes: Metal 3 samples nanoseconds, a Metal 4 counter heap ticks
  // (MTLDevice.h queryTimestampFrequency: "the frequency of the GPU timestamp in ticks per second")
  uint64_t timestamp_frequency_ = kGPUTimestampFrequency;
  static uint64_t
  Rescale(uint64_t time, uint64_t to, uint64_t from) {
    return uint64_t((unsigned __int128)time * to / from);
  }

  // a pass waits for the passes before the last ordering point before it,
  // not for those since (EncoderData::overlap). passes from one ordering point to the next are a group, each with a
  // fence of its own from one half of group_fences_, the next group's from the other: a group's passes wait for the
  // fences of the group before, and those waited for theirs. fence_ stands for all work before the last encoder that
  // updated it, which waited for every pass (WaitAll). a group has at most kGroupPasses passes
  static constexpr unsigned kGroupPasses = 8;
  std::array<WMT::Reference<WMT::Fence>, 2 * kGroupPasses> group_fences_;
  // the half of group_fences_ the current group's passes update, how many have, how many of the group before did, and
  // how many of the one before that, whose fences the current half holds until its passes update them
  unsigned group_half_ = 0, group_count_ = 0, previous_count_ = 0, older_count_ = 0;
  // the current group's passes, and how many of them are of lists before the one being encoded: a list is recorded
  // without knowing what those draw to, so its Independent passes are compared with them here. the first pass after
  // order_next_ empties the group, so none is of an earlier call, whose recording may be gone
  std::array<const EncoderData *, kGroupPasses> group_passes_{};
  unsigned inherited_count_ = 0;
  // a pass that orders itself after all before it encoded nothing (a list's first, which is no pass of Metal's): the
  // next that does is ordered in its place
  bool order_next_ = false;

  // what a pass waits for and updates: `waits` before it begins (a render pass's before its vertices), `pixels`
  // before its fragments
  struct PassSync {
    std::array<WMT::Fence, kGroupPasses + 1> waits;
    unsigned wait_count = 0;
    std::array<WMT::Fence, kGroupPasses> pixels;
    unsigned pixel_count = 0;
    WMT::Fence update;
  };

  // whether a pass's encoder surely does something: a fence update in one that Metal may leave out would leave the
  // fence's last update the older one, which a later pass would then wait for instead
  static bool
  Encodes(const EncoderData *pass) {
    switch (pass->type) {
    case EncoderType::Clear:
    case EncoderType::Render:
    case EncoderType::Resolve:
      return true;
    case EncoderType::Blit:
      return pass->stamps || static_cast<const BlitEncoderData *>(pass)->cmd_head.next.ptr;
    case EncoderType::Compute:
    case EncoderType::ComputeParts:
      return pass->stamps || static_cast<const ComputeEncoderData *>(pass)->cmd_head.next.ptr;
    default:
      return false;
    }
  }

  // A transition to PIXEL_SHADER_RESOURCE | NON_PIXEL_SHADER_RESOURCE by itself does not identify a
  // vertex-stage dependency. For adjacent, unmerged render encoders in the *same* recorded list, check
  // what the previous encoder could actually write and what this encoder's vertex stages can access.
  // Never carry an address across list boundaries or dereference a queued successor.
  const EncoderData *next_render_ = nullptr;

  bool
  LateVertices(const EncoderData *pass, bool standalone, bool ordered_next) {
    auto expected = std::exchange(next_render_, nullptr);
    if (!standalone || pass->type != EncoderType::Render || pass->stamps || pass->start_stamps)
      return false;
    auto r = static_cast<const D3D12RenderEncoderData *>(pass);
    // RecordRenderReads stops tracking on any UAV, stream output, predication, indirect draw or
    // directly indexed heap. Exclude private writes (resolvers, queries) and aliasing barriers as well.
    if (!r->read_trackable || r->aliasing_after || r->shared_icb || r->before_head.next.ptr || r->omitted ||
        r->statistics || r->visibility_buffer || r->use_visibility_result || r->rasterless ||
        r->use_geometry || r->use_mesh || r->use_tessellation || !r->commands)
      return false;
    if (r->next && r->next->type == EncoderType::Render)
      next_render_ = r->next;
    // A single member of the previous group produced only render attachments. The caller still waits
    // before vertices for all older work, and before fragments for the previous group, including depth.
    if (pass != expected || ordered_next || pass->late || pass->overlap != PassOverlap::Ordered ||
        group_count_ != 1 || !r->buffer_vertices || device_->HasSparseBuffers() || device_->ImportedAliases())
      return false;
    static std::atomic_flag reported{};
    if (!reported.test_and_set(std::memory_order_relaxed))
      WARN("M3: waiting at fragment for an attachment-only predecessor");
    return true;
  }

  // whether two passes draw to or clear one texture, whichever of its subresources, as Overlap compares a list's own
  static bool
  SharesTarget(const EncoderData *a, const EncoderData *b) {
    auto draws = [](const EncoderData *pass) {
      return pass->type == EncoderType::Render || pass->type == EncoderType::Clear;
    };
    if (!draws(a) || !draws(b))
      return false;
    auto x = static_cast<const RenderEncoderData *>(a), y = static_cast<const RenderEncoderData *>(b);
    auto drawn = [&](const auto &target) {
      if (!target.attachment)
        return false;
      auto same = [&](const auto &other) {
        return other.attachment && other.attachment->allocation == target.attachment->allocation;
      };
      return std::ranges::any_of(y->colors, same) || same(y->depth) || same(y->stencil);
    };
    return std::ranges::any_of(x->colors, drawn) || drawn(x->depth) || drawn(x->stencil);
  }

  // the next pass's waits and update, in the order the passes are submitted. a pass that may do nothing (and a pass
  // of no encoder) neither waits nor updates: it has no work to order. a list's entry, the one Null pass that is
  // Independent (StartRecord), says where the list begins in the group
  PassSync
  NextSync(const EncoderData *pass, bool standalone = false) {
    PassSync sync;
    // a Metal 4 pass of compute or blit work that waits for every pass before it, as WaitAll's encoders do, is a
    // segment of the buffer's one compute encoder, which barriers order and whose end updates fence_ (closeCompute).
    // one that joins a group is an encoder of its own, as on Metal 3
    bool segment = Metal4 && pass->type != EncoderType::Render && pass->type != EncoderType::Clear &&
                   pass->type != EncoderType::Resolve;
    if (!Encodes(pass)) {
      order_next_ |= pass->overlap == PassOverlap::Ordered;
      if (pass->type == EncoderType::Null && pass->overlap == PassOverlap::Independent)
        inherited_count_ = group_count_;
      return sync;
    }
    bool ordered_next = std::exchange(order_next_, false);
    bool late = pass->late && !ordered_next;
    if constexpr (!Metal4) {
      late |= LateVertices(pass, standalone, ordered_next);
    }
    auto overlap = ordered_next ? PassOverlap::Ordered : pass->overlap;
    if (segment && (overlap == PassOverlap::Ordered || !group_count_ || group_count_ == kGroupPasses)) {
      WaitAll([&](WMT::Fence fence) { sync.waits[sync.wait_count++] = fence; });
      return sync;
    }
    sync.waits[sync.wait_count++] = fence_;
    if (overlap == PassOverlap::Ordered || !group_count_ || group_count_ == kGroupPasses) {
      overlap = PassOverlap::Ordered;
      inherited_count_ = 0;
      older_count_ = std::exchange(previous_count_, group_count_);
      group_half_ ^= 1;
      group_count_ = 0;
    }
    // a late pass's vertices and its work before it (before_head) wait for the group before the last, whose passes each
    // waited for all before them: what they read was written before a barrier that is not for pixel shading alone, so
    // before the last group
    for (unsigned i = 0; i < previous_count_; i++)
      (late ? sync.pixels[sync.pixel_count++] : sync.waits[sync.wait_count++]) =
          group_fences_[(group_half_ ^ 1) * kGroupPasses + i];
    for (unsigned i = 0; late && i < older_count_; i++)
      sync.waits[sync.wait_count++] = group_fences_[group_half_ * kGroupPasses + i];
    if (overlap == PassOverlap::Shared)
      for (unsigned i = 0; i < group_count_; i++)
        sync.pixels[sync.pixel_count++] = group_fences_[group_half_ * kGroupPasses + i];
    else
      for (unsigned i = 0; i < inherited_count_; i++)
        if (SharesTarget(group_passes_[i], pass))
          sync.pixels[sync.pixel_count++] = group_fences_[group_half_ * kGroupPasses + i];
    group_passes_[group_count_] = pass;
    sync.update = group_fences_[group_half_ * kGroupPasses + group_count_++];
    return sync;
  }

  // an encoder that waits for all work before it: fence_ and the current group's passes, which waited for the group
  // before. it updates fence_, which then stands for them all
  template <typename Wait>
  void
  WaitAll(Wait &&wait) {
    wait(WMT::Fence(fence_));
    for (unsigned i = 0; i < group_count_; i++)
      wait(WMT::Fence(group_fences_[group_half_ * kGroupPasses + i]));
    group_count_ = previous_count_ = older_count_ = inherited_count_ = 0;
  }
  CaptureState capture_;
  // a Signal and a timestamp resolve wait here for a command buffer the completion thread is done with
  std::shared_ptr<Reached> retired_ = std::make_shared<Reached>();

  // Metal fails a command buffer that waits for an event for more than a few seconds, and ignores the queue's
  // later ones, so no command buffer waits for a signal that is not committed: the CPU does. after Wait for a value
  // the fence has yet to reach, the work the application gives the queue is held, and a thread commits it in order
  // once the fence is there, or once a Signal to it is committed, behind a wait of the GPU's (MTLD3D12Fence::Opener)
  struct RecordedList {
    EncoderData *entry;
    Com<MTLD3D12CommandAllocator> allocator;
    bool boundary = false;

    explicit RecordedList(MTLD3D12GraphicsCommandList *list) : entry(list->entry), allocator(list->recorded_on) {
      if (allocator)
        allocator->pending++;
    }
    RecordedList(RecordedList &&) = default;
    // a queue released behind a wait can drop the list before a command buffer ever takes it
    ~RecordedList() {
      if (allocator)
        allocator->pending--;
    }
  };
  using RecordedLists = small_vector<RecordedList, 1>;
  struct Execute {
    RecordedLists lists;
    uint64_t targets;
  };
  using Releases = std::vector<std::shared_ptr<void>>;
  using HeldItem = std::variant<std::function<void()>, Execute, Releases>;
  mullion::mutex held_mutex_;
  mullion::condition_variable held_changed_;
  std::deque<HeldItem> held_;
  bool held_stop_ = false;
  const bool trace_sync_ = trace::Heavy(trace::Sync);
  uint64_t issued_ = 0; // trace ordinal under held_mutex_, including callbacks and release batches
  // a Wait's fence has the queue's later command buffers until it is there: they are encoded ahead and committed
  // in order by the signal that brings it. one gate is closed at a time, and is open only once its buffers are
  // committed, so the order is the queue's. a queue that ends behind its Wait cancels: its buffers never run
  using TileMapping = std::function<void(MetalCommandBuffer)>;
  struct Gate {
    mullion::mutex mutex;
    std::atomic<bool> closed;
    bool cancelled = false;
    std::vector<std::pair<WMT::Reference<MetalCommandBuffer>, uint64_t *>> buffers;
    // the device, whose residency set changes are committed before each command buffer
    MTLD3D12Device *device = nullptr;

    void
    Commit(MetalCommandBuffer buffer, uint64_t *committed, const TileMapping &mapping) {
      // a mapping also changes the CPU's sparse address table. subsequent lists need it before they can encode.
      if constexpr (Metal4)
        if (mapping)
          wait_while(closed, true);
      std::lock_guard<mullion::mutex> lock(mutex);
      closed ? (void)buffers.emplace_back(buffer, committed) : Run(buffer, committed, mapping);
    }

    void
    Open(bool cancel = false) {
      std::unique_lock<mullion::mutex> lock(mutex);
      cancelled |= cancel && closed;
      auto then = Release();
      lock.unlock();
      for (auto &follow : then)
        follow();
    }

    // opens the gate for the queue to wait on the GPU in the CPU's place, for a Signal's committed command buffer
    // (`wait` of its event and number): the wait goes before the buffers behind the gate, and after those before it,
    // which are committed once the gate is the queue's (Install)
    template <typename Wait>
    void
    OpenOnGPU(const MTLD3D12Fence::Following &first, Wait &&wait) {
      std::unique_lock<mullion::mutex> lock(mutex);
      if (!closed)
        return;
      signal = first;
      if (installed)
        wait(signal.event, signal.seq);
      auto then = Release();
      lock.unlock();
      for (auto &follow : then)
        follow();
    }

    // runs `follow` once the buffers behind the gate are committed: at once when it is open, never when it is
    // cancelled. what it runs may open other gates, so it runs outside the gate's lock
    template <typename Follow>
    void
    After(Follow &&follow) {
      {
        std::lock_guard<mullion::mutex> lock(mutex);
        if (cancelled)
          return;
        if (closed) {
          after.emplace_back(std::forward<Follow>(follow));
          return;
        }
      }
      follow();
    }

    bool
    Waits() {
      std::lock_guard<mullion::mutex> lock(mutex);
      return closed || signal.event;
    }

    // for the completion thread, before it retires what is behind the gate: the queue whose Signal the GPU waited for
    // has retired its own up to it, so what the CPU does for the two comes in the queues' order
    void
    Retire() {
      wait_while(closed, true);
      if (signal.retired)
        signal.retired->Wait(signal.seq);
    }

    template <typename Wait>
    void
    Install(Wait &&wait) {
      std::lock_guard<mullion::mutex> lock(mutex);
      installed = true;
      if (!closed && signal.event)
        wait(signal.event, signal.seq);
    }

    // the gate of the Wait before, with no command buffer between the two
    std::shared_ptr<Gate> before;

  private:
    // the Signal the GPU waits for in the CPU's place, written before the gate opens
    MTLD3D12Fence::Following signal;
    bool installed = false;
    std::vector<std::function<void()>> after;

    std::vector<std::function<void()>>
    Release() {
      for (auto &[buffer, committed] : std::exchange(buffers, {}))
        Run(buffer, committed);
      closed = false;
      closed.notify_all();
      return cancelled ? std::vector<std::function<void()>>{} : std::exchange(after, {});
    }

    void
    Run(MetalCommandBuffer buffer, uint64_t *committed, const TileMapping &mapping = {}) {
      if (cancelled)
        return;
      // a removed device runs nothing more (D3D12: work submitted to one is dropped): after a GPU hang or fault the
      // application goes on submitting until it sees the removal, and each command buffer can hang the GPU again,
      // which stalls the whole system's graphics. one never committed is retired as a cancelled one is
      if (device && FAILED(device->RemovedReason())) {
        FLIGHT("command buffer %#llx is dropped: the device is removed", buffer.handle);
        return;
      }
      if constexpr (Metal4)
        if (!buffer)
          return;
      if (committed)
        *committed = diag::Now();
      // another queue can map tiles while this buffer waits behind the gate
      auto tiles = device ? device->CommitResidency() : WMT::ResidencySet{};
      FLIGHT_HEAVY(Gpu, "command buffer %#llx commits", buffer.handle);
      if constexpr (Metal4) {
        // accept the mapping and its completion marker together. a failed begin still goes through commit
        // for its error feedback, without having put a mapping on the queue.
        if (mapping && !buffer.feedback().error)
          mapping(buffer);
        buffer.commit(tiles);
      } else {
        buffer.commit();
      }
    }
  };
  std::shared_ptr<Gate> gate_ = std::make_shared<Gate>();
  mullion::thread held_thread_;
  std::atomic<DWORD> held_thread_id_{0};

  // a submission's runs of passes that need nothing but a command buffer (EncodePass) are encoded by several threads
  // at once, the queue's own among them, each into a command buffer of its own, and committed in the queue's order:
  // Metal's encoding of draws is what a frame of many waits for. MULLION_D3D12_ENCODE_THREADS=1 encodes on one.
  static constexpr unsigned kMaxEncodeThreads = 8;
  // commands: a run of fewer is encoded on one thread, and a thread is given no fewer
  // (MULLION_D3D12_PARALLEL_COMMANDS, for tests: both are that number)
  static inline const uint64_t kParallelCommands = [] {
    auto set = env::getEnvVar("MULLION_D3D12_PARALLEL_COMMANDS");
    uint64_t count = 2048;
    std::from_chars(set.data(), set.data() + set.size(), count);
    return count;
  }();
  static inline const uint64_t kChunkCommands = std::min<uint64_t>(kParallelCommands, 512);
  mullion::mutex encode_mutex_;
  mullion::condition_variable encode_changed_, encoded_;
  std::deque<std::function<void()>> encode_jobs_;
  bool encode_stop_ = false;
  std::vector<mullion::thread> encode_threads_;

  static unsigned
  EncodeThreads() {
    static const unsigned threads = [] {
      auto set = env::getEnvVar("MULLION_D3D12_ENCODE_THREADS");
      unsigned count = 0;
      // a GPU capture keeps a copy of every buffer and heap the CPU writes for each command buffer that uses them, and
      // each thread encodes into a command buffer of its own: a process that may be captured encodes on one
      if (std::from_chars(set.data(), set.data() + set.size(), count).ec != std::errc{} || !count)
        count = env::getEnvVar("MTL_CAPTURE_ENABLED") == "1"
                    ? 1u
                    : std::clamp(mullion::thread::hardware_concurrency() / 2, 1u, 4u);
      return std::min(count, kMaxEncodeThreads);
    }();
    return threads;
  }

  void
  EncodeWorker() {
    env::setThreadName("mullion-encode-thread");
    std::unique_lock<mullion::mutex> lock(encode_mutex_);
    for (;;) {
      encode_changed_.wait(lock, [&] { return encode_stop_ || !encode_jobs_.empty(); });
      if (encode_stop_)
        return;
      auto job = std::move(encode_jobs_.front());
      encode_jobs_.pop_front();
      lock.unlock();
      job();
      job = {};
      lock.lock();
    }
  }

  // a pass an encoding thread takes: it needs nothing of the queue's but its command buffer's timestamps (Sample,
  // ReadBack), no resolver words read back, no wait
  static bool
  Parallel(const EncoderData *pass) {
    switch (pass->type) {
    case EncoderType::Null:
    case EncoderType::Clear:
    case EncoderType::Blit:
    case EncoderType::Compute:
    case EncoderType::Resolve:
      return true;
    case EncoderType::Render:
      return !static_cast<const RenderEncoderData *>(pass)->omitted;
    case EncoderType::ComputeParts:
      return !static_cast<const ComputePartsEncoderData *>(pass)->indirect;
    // a flag of the command buffer's, which EncodeParallel carries to the next where it ends one
    case EncoderType::Settle:
      return Metal4;
    // the CPU's copy when the command buffer completes
    case EncoderType::ResolveTimestamps:
      return static_cast<const ResolveTimestampsData *>(pass)->readback;
    default:
      return false;
    }
  }

  // an ordered or timestamped null pass at either end also prevents joining that end
  static std::pair<RenderEncoderData *, RenderEncoderData *>
  RenderEnds(EncoderData *list, NativeUI *ui = nullptr) {
    RenderEncoderData *first = nullptr, *last = nullptr;
    bool open = true;
    for (auto pass = list; pass; pass = pass->next) {
      if (ui && pass->type != EncoderType::Null)
        ui->Observe(pass);
      if (pass->type == EncoderType::Null && pass->overlap != PassOverlap::Ordered && !pass->stamps &&
          !pass->start_stamps)
        continue;
      last = pass->type == EncoderType::Render ? static_cast<RenderEncoderData *>(pass) : nullptr;
      if (open)
        first = last;
      open = false;
    }
    return {first, last};
  }

  // a render pass the next one goes on in (Continues): its encoder, the fence its end updates, and the rectangles
  // its draws have set, of WMT::kPassRectangles. ends the encoder on destruction so early exits (e.g. DEVICE_REMOVED
  // or OOM in EncodePass / EncodeParallel) never release a command encoder without endEncoding
  struct OpenPass {
    decltype(std::declval<MetalCommandBuffer &>().renderCommandEncoder(std::declval<WMTRenderPassInfo &>())) encoder{};
    WMT::Fence update;
    uint32_t scissors = 0, viewports = 0;
    decltype(std::declval<MetalCommandBuffer &>().computeCommandEncoder(false)) compute_encoder{};
    WMT::Fence compute_update;
    bool compute_concurrent = false;
    bool compute_sole_in_group = false;
    bool compute_next_ordered = false;
    decltype(std::declval<MetalCommandBuffer &>().blitCommandEncoder()) blit_encoder{};
    WMT::Fence blit_update;
    // the depth bounds test is on where the last list left it
    bool depth_bounds = false;

    OpenPass() = default;
    OpenPass(const OpenPass &) = delete;
    OpenPass &operator=(const OpenPass &) = delete;

    void
    Reset() {
      encoder = {};
      update = {};
      scissors = 0;
      viewports = 0;
      depth_bounds = false;
    }

    void
    EndCompute() {
      if (compute_encoder.handle) {
        if (compute_update.handle)
          compute_encoder.updateFence(compute_update);
        compute_encoder.endEncoding();
        compute_encoder = {};
        compute_update = {};
        compute_concurrent = false;
        compute_sole_in_group = false;
        compute_next_ordered = false;
      }
    }

    void
    EndBlit() {
      if (blit_encoder.handle) {
        if constexpr (Metal4) {
          if (!blit_update.handle) {
            blit_encoder.endSegment();
          } else {
            blit_encoder.updateFence(blit_update);
            blit_encoder.endEncoding();
          }
        } else {
          if (blit_update.handle)
            blit_encoder.updateFence(blit_update);
          blit_encoder.endEncoding();
        }
        blit_encoder = {};
        blit_update = {};
      }
    }

    ~OpenPass() {
      if (encoder.handle) {
        encoder.endEncoding();
        encoder = {};
      }
      if (compute_encoder.handle) {
        compute_encoder.endEncoding();
        compute_encoder = {};
      }
      if (blit_encoder.handle) {
        if constexpr (Metal4) {
          if (!blit_update.handle)
            blit_encoder.endSegment();
          else
            blit_encoder.endEncoding();
        } else {
          blit_encoder.endEncoding();
        }
        blit_encoder = {};
        blit_update = {};
      }
    }
  };

  static bool
  ContinuesCompute(const EncoderData *a, const EncoderData *b) {
    if constexpr (Metal4)
      return false;
    if (!a || !b || a->type != EncoderType::Compute || b->type != EncoderType::Compute ||
        a->stamps || b->start_stamps || b->stamps)
      return false;
    auto *x = static_cast<const ComputeEncoderData *>(a), *y = static_cast<const ComputeEncoderData *>(b);
    if (x->rays || y->rays)
      return false;
    return true;
  }

  // whether render pass `b`, a list's first, goes on in the encoder of `a`, the last of the list before, as one pass
  // of Metal's: their draws may run in order in one ("the second command list (D) may begin executing work before all
  // work from the first (C) has finished", ID3D12CommandQueue::ExecuteCommandLists), and Metal then neither stores
  // the attachments nor loads them again. so `b` is no ordering point, has the attachments `a` stores and loads them,
  // counts in the same occlusion window, and needs no timestamp of either's end. its resolvers run before the pass it
  // goes on in (EncodePass's `following`): as no ordering point is between the two, what they read was there then too
  static bool
  SameTargets(const D3D12RenderEncoderData *x, const D3D12RenderEncoderData *y, uint32_t scissors, uint32_t viewports,
              uint32_t patch_parts) {
    // Copy hoisting and timestamp joining also consult this predicate. Neither
    // may undo an encoder boundary requested for the device's mesh budget or
    // merge subdivided tessellation parts past kMaxPatchPartsPerEncoder.
    if (!x || !y || x->isolated_patches || y->isolated_patches ||
        patch_parts + y->patch_parts > D3D12RenderEncoderData::kMaxPatchPartsPerEncoder)
      return false;
    auto same = [](auto &p, auto &q) {
      return p.attachment.texture().handle == q.attachment.texture().handle &&
             (!p.attachment || (p.level == q.level && p.slice == q.slice && p.depth_plane == q.depth_plane &&
                                p.store_action == WMTStoreActionStore && q.load_action == WMTLoadActionLoad));
    };
    for (unsigned i = 0; i < x->colors.size(); i++)
      if (!same(x->colors[i], y->colors[i]) || x->colors[i].resolve_attachment || y->colors[i].resolve_attachment)
        return false;
    return same(x->depth, y->depth) && same(x->stencil, y->stencil) &&
           x->visibility_buffer == y->visibility_buffer && x->rasterless == y->rasterless &&
           x->render_target_width == y->render_target_width && x->render_target_height == y->render_target_height &&
           x->render_target_array_length == y->render_target_array_length &&
           x->default_raster_sample_count == y->default_raster_sample_count &&
           x->programmed_samples == y->programmed_samples &&
           !memcmp(x->sample_positions.data(), y->sample_positions.data(), sizeof(x->sample_positions)) &&
           scissors + y->scissors <= WMT::kPassRectangles && viewports + y->viewports <= WMT::kPassRectangles;
  }

  static bool
  ContinuesTargets(const EncoderData *a, const EncoderData *b, uint32_t scissors, uint32_t viewports,
                   uint32_t patch_parts) {
    return a && b && a->type == EncoderType::Render && b->type == EncoderType::Render &&
           !a->stamps && !b->stamps && !b->start_stamps &&
           SameTargets(static_cast<const D3D12RenderEncoderData *>(a), static_cast<const D3D12RenderEncoderData *>(b),
                       scissors, viewports, patch_parts);
  }

  static bool
  Continues(const RenderEncoderData *x, const RenderEncoderData *y, uint32_t scissors, uint32_t viewports,
            uint32_t patch_parts = 0) {
    return x && y && y->overlap != PassOverlap::Ordered && !x->stamps && !y->stamps && !y->start_stamps &&
           SameTargets(static_cast<const D3D12RenderEncoderData *>(x), static_cast<const D3D12RenderEncoderData *>(y),
                       scissors, viewports, patch_parts);
  }

  struct VARange {
    uint64_t start, end;
  };

  static bool
  RangesOverlap(uint64_t a_start, uint64_t a_end, uint64_t b_start, uint64_t b_end) {
    return a_start < b_end && b_start < a_end;
  }

  static bool
  OverlapsAny(const std::vector<VARange> &ranges, uint64_t start, uint64_t end) {
    for (const auto &r : ranges)
      if (RangesOverlap(r.start, r.end, start, end))
        return true;
    return false;
  }

  // Materializes all buffer GPU VA ranges read by a trackable graphics render pass (VB, IB, Root CBV/SRV, and
  // bounded CBV/SRV descriptor tables at submission time). Returns false if any read cannot be bounded soundly.
  // Every draw in a read_trackable render pass has already been verified to have pso->uses_uav == false, so
  // shaders in the pass cannot read or write any UAV range or mismatched stale descriptor type.
  bool
  CollectRenderReads(
      const D3D12RenderEncoderData *rd, std::vector<VARange> &reads, BufferAliases &aliases
  ) {
    (void)aliases;
    if (!rd->read_trackable || rd->aliasing_after)
      return false;
    const uint64_t null_buf = device_->GetNullBuffer();
    for (const auto *r = rd->buffer_reads; r; r = r->next) {
      if (r->va_start && r->va_end > r->va_start && r->va_start != null_buf)
        reads.push_back({r->va_start, r->va_end});
    }
#ifdef MULLION_USE_EMBEDDED_HEAP_POINTER
    constexpr uint64_t kDescriptorStride = 1ull << EMBEDDED_DESCRIPTOR_HANDLE::kIncrementBits;
#else
    constexpr uint64_t kDescriptorStride = 32;
#endif
    static_assert(kDescriptorStride == 32);
    for (const auto *ref = rd->table_refs; ref; ref = ref->next) {
      if (!ref->heap || !ref->rootsig)
        return false;
      const uint64_t heap_base = ref->heap->GetGPUAddress();
      const uint32_t heap_count = ref->heap->GetDescriptorCount();
      if (!heap_base || !heap_count || ref->gpu_handle < heap_base)
        return false;
      const uint64_t byte_off = ref->gpu_handle - heap_base;
      if (byte_off & (kDescriptorStride - 1))
        return false;
      const uint64_t base_index = byte_off / kDescriptorStride;
      if (base_index >= heap_count)
        return false;

      const uint64_t *gpu_descs = ref->heap->GetGPUDescriptors();

      const MTLD3D12RootSignature::ResourceTableSlot *slot_desc = nullptr;
      for (const auto &s : ref->rootsig->ResourceTableSlots) {
        if (s.slot == ref->slot) {
          slot_desc = &s;
          break;
        }
      }
      if (!slot_desc)
        return false;

      for (uint32_t ri = 0; ri < slot_desc->range_count; ri++) {
        const auto &range = ref->rootsig->ResourceTableRanges[slot_desc->first_range + ri];
        if (range.type == D3D12_DESCRIPTOR_RANGE_TYPE_UAV)
          continue;
        for (uint32_t di = 0; di < range.count; di++) {
          const uint64_t idx = base_index + uint64_t(range.offset) + di;
          if (idx >= heap_count)
            break;
          const auto &desc = ref->heap->GetDescriptor(UINT(idx));
          if (range.type == D3D12_DESCRIPTOR_RANGE_TYPE_CBV) {
            if (desc.type == ShaderVisibleDescriptorType::ConstantBuffer) {
              const uint64_t addr = desc.ConstantBuffer.address;
              const uint64_t size = desc.ConstantBuffer.size;
              if (addr && size && addr != null_buf) {
                if (size > UINT64_MAX - addr)
                  return false;
                reads.push_back({addr, addr + size});
              }
            }
            continue;
          }
          // D3D12_DESCRIPTOR_RANGE_TYPE_SRV: only SRV descriptors can be legally read in this range.
          switch (desc.type) {
          case ShaderVisibleDescriptorType::SRVBuffer: {
            if (!desc.SRVBuffer.buffer)
              break;
            if (!gpu_descs)
              return false;
            const uint64_t addr = gpu_descs[idx * 4 + 0];
            const uint64_t size = desc.SRVBuffer.slice.byteLength;
            if (addr && size && addr != null_buf) {
              if (size > UINT64_MAX - addr)
                return false;
              reads.push_back({addr, addr + size});
            }
            break;
          }
          case ShaderVisibleDescriptorType::SRVTexelBuffer: {
            if (!desc.SRVTexelBuffer.buffer)
              break;
            if (!gpu_descs)
              return false;
            const uint64_t addr = gpu_descs[idx * 4 + 3];
            const uint64_t size = desc.SRVTexelBuffer.slice.byteLength;
            if (addr && size && addr != null_buf) {
              if (size > UINT64_MAX - addr)
                return false;
              reads.push_back({addr, addr + size});
            }
            break;
          }
          default:
            break;
          }
        }
      }
    }
    return true;
  }

  static bool
  BlitCanHoist(
      const D3D12BlitEncoderData *bk, const std::vector<VARange> &render_reads,
      const std::vector<VARange> &hoisted_writes, const std::vector<VARange> &hoisted_reads
  ) {
    if (!bk->pure_b2b || !bk->b2b_copies || bk->stamps || bk->start_stamps || bk->aliasing_before)
      return false;
    for (const auto *c = bk->b2b_copies; c; c = c->next) {
      if (OverlapsAny(render_reads, c->dst_start, c->dst_end))
        return false;
      if (OverlapsAny(hoisted_writes, c->dst_start, c->dst_end))
        return false;
      if (OverlapsAny(hoisted_reads, c->dst_start, c->dst_end))
        return false;
      if (OverlapsAny(hoisted_writes, c->src_start, c->src_end))
        return false;
    }
    return true;
  }

  static void
  RecordHoistedBlit(
      const D3D12BlitEncoderData *bk, std::vector<VARange> &hoisted_writes, std::vector<VARange> &hoisted_reads
  ) {
    for (const auto *c = bk->b2b_copies; c; c = c->next) {
      hoisted_writes.push_back({c->dst_start, c->dst_end});
      hoisted_reads.push_back({c->src_start, c->src_end});
    }
  }

  struct PatchScratchBlock {
    WMT::Reference<WMT::Buffer> buffer;
    uint8_t *cpu = nullptr;
    uint64_t gpu_address = 0;
    uint64_t capacity = 0;
    uint64_t used = 0;
  };
  static constexpr uint64_t kPatchBlockSize = 256ull * 1024;
  static constexpr size_t kMaxPatchBlocks = 32;
  mullion::mutex patch_pool_mutex_;
  std::vector<PatchScratchBlock *> patch_all_blocks_;
  std::vector<PatchScratchBlock *> patch_free_blocks_;

  void
  ReleasePatchBlocks(std::vector<PatchScratchBlock *> &blocks) {
    if (blocks.empty())
      return;
    std::lock_guard<mullion::mutex> lock(patch_pool_mutex_);
    for (auto *b : blocks) {
      b->used = 0;
      patch_free_blocks_.push_back(b);
    }
    blocks.clear();
  }

  struct PatchScratchArena {
    MTLD3D12CommandQueueImpl *queue;
    std::vector<PatchScratchBlock *> leased;

    struct Slice {
      obj_handle_t buffer = 0;
      uint64_t offset = 0;
      uint64_t gpu_address = 0;
      uint8_t *cpu = nullptr;
    };

    explicit PatchScratchArena(MTLD3D12CommandQueueImpl *q) : queue(q) {}
    ~PatchScratchArena() {
      if (!leased.empty())
        queue->ReleasePatchBlocks(leased);
    }

    bool
    Alloc(uint64_t size, uint64_t alignment, Slice &out) {
      if (!size)
        return false;
      auto try_block = [&](PatchScratchBlock *b) -> bool {
        uint64_t off = (b->used + alignment - 1) & ~(alignment - 1);
        if (off + size > b->capacity)
          return false;
        b->used = off + size;
        out = {b->buffer.handle, off, b->gpu_address + off, b->cpu + off};
        return true;
      };
      if (!leased.empty() && try_block(leased.back()))
        return true;
      PatchScratchBlock *blk = nullptr;
      {
        std::lock_guard<mullion::mutex> lock(queue->patch_pool_mutex_);
        for (size_t i = 0; i < queue->patch_free_blocks_.size(); i++) {
          if (queue->patch_free_blocks_[i]->capacity >= size) {
            blk = queue->patch_free_blocks_[i];
            queue->patch_free_blocks_.erase(queue->patch_free_blocks_.begin() + i);
            break;
          }
        }
        if (!blk && queue->patch_all_blocks_.size() < kMaxPatchBlocks) {
          uint64_t cap = std::max<uint64_t>(kPatchBlockSize, (size + 4095ull) & ~4095ull);
          WMTBufferInfo info{};
          info.length = cap;
          info.options = WMTResourceOptions(WMTResourceStorageModeShared | WMTResourceHazardTrackingModeUntracked);
          auto buf = queue->device_->GetMTLDevice().newBuffer(info);
          if (buf && info.memory.get() && info.gpu_address) {
            queue->device_->RegisterResidency(buf);
            blk = new PatchScratchBlock{std::move(buf), static_cast<uint8_t *>(info.memory.get()), info.gpu_address, cap, 0};
            queue->patch_all_blocks_.push_back(blk);
          }
        }
      }
      if (!blk)
        return false;
      leased.push_back(blk);
      return try_block(blk);
    }

    template <typename Inflight>
    void
    AttachTo(Inflight &inflight) {
      if (leased.empty())
        return;
      inflight.patch_blocks.insert(inflight.patch_blocks.end(), leased.begin(), leased.end());
      leased.clear();
    }
  };

  struct ShadowEntry {
    uint64_t dst_start, dst_end;
    uint64_t src_start, src_end;
    size_t deferred_idx;
  };

  struct DeferredBlitPlan {
    size_t token; // pass index (parallel) or opaque slot (sequential)
    EncoderData *pass;
    uint32_t live_copies;
  };

  struct RenderBlitChainResult {
    std::vector<size_t> hoisted_tokens;
    std::vector<EncoderData *> hoisted_passes;
    std::vector<size_t> render_tokens;
    std::vector<EncoderData *> render_passes;
    std::vector<RenderPassPatch> render_patches;
    std::vector<DeferredBlitPlan> deferred_blits;
    uint32_t shadow_patched_renders = 0;
    uint32_t elided_blits = 0;
  };

  // Validates `rk` against `shadow` and allocates submission-time cloned descriptor tables + root-argument blocks
  // into `arena` for every TableCBV reading a shadowed dst range. Transactional: allocates scratch only if 100% sound.
  bool
  ValidateAndPatchRenderAgainstShadow(
      const D3D12RenderEncoderData *rk, const std::vector<ShadowEntry> &shadow, PatchScratchArena &arena,
      std::vector<RootArgPatch> &all_root_patches, RenderPassPatch &out_patch, std::vector<VARange> &out_reads
  ) {
    out_patch = {};
    out_reads.clear();
    if (!rk->read_trackable || !rk->root_arg_bindings)
      return false;
    const uint64_t null_buf = device_->GetNullBuffer();
    const void *arg_base = device_->recording.arguments.base;
    if (!arg_base)
      return false;

    auto find_shadow = [&](uint64_t s, uint64_t e) -> const ShadowEntry * {
      for (const auto &sh : shadow)
        if (RangesOverlap(sh.dst_start, sh.dst_end, s, e))
          return &sh;
      return nullptr;
    };

    // 1. Direct non-table buffer reads (VB, IB, Root CBV, Root SRV) are not patched in v2: reject any shadow overlap.
    for (const auto *r = rk->buffer_reads; r; r = r->next) {
      if (r->va_start && r->va_end > r->va_start && r->va_start != null_buf) {
        if (find_shadow(r->va_start, r->va_end))
          return false;
        out_reads.push_back({r->va_start, r->va_end});
      }
    }

    // 2. Collect distinct RootArgBindingRefs and check bijection on (buffer, offset).
    struct CBVPatch {
      uint32_t rel_idx;
      uint64_t new_va;
    };
    struct SlotPlan {
      uint32_t qword_off;
      const uint64_t *gpu_descs;
      uint64_t base_index;
      uint32_t copy_count;
      uint32_t first_cbv;
      uint32_t cbv_count;
    };
    struct BindingPlan {
      const RootArgBindingRef *ref;
      const uint64_t *orig_qwords;
      uint32_t upload_qwords;
      uint32_t first_slot;
      uint32_t slot_count;
    };

    small_vector<const RootArgBindingRef *, 8> bindings;
    for (const auto *b = rk->root_arg_bindings; b; b = b->next) {
      bool dup = false;
      for (const auto *prev : bindings) {
        if (prev->buffer == b->buffer && prev->offset == b->offset) {
          if (prev->rootsig != b->rootsig || prev->heap != b->heap || prev->bound_mask != b->bound_mask)
            return false;
          dup = true;
          break;
        }
      }
      if (!dup)
        bindings.push_back(b);
    }

#ifdef MULLION_USE_EMBEDDED_HEAP_POINTER
    constexpr uint64_t kDescriptorStride = 1ull << EMBEDDED_DESCRIPTOR_HANDLE::kIncrementBits;
#else
    constexpr uint64_t kDescriptorStride = 32;
#endif
    static_assert(kDescriptorStride == 32);

    std::vector<CBVPatch> cbv_patches;
    std::vector<SlotPlan> slot_plans;
    std::vector<BindingPlan> binding_plans;

    for (const auto *b : bindings) {
      if (!b->rootsig || !b->rootsig->UploadQwords || b->rootsig->UploadQwords > MTLD3D12RootSignature::kMaxUploadQwords)
        return false;
      const auto *orig_qwords = reinterpret_cast<const uint64_t *>(ptr_add(arg_base, b->offset));
      const uint32_t first_slot_for_b = uint32_t(slot_plans.size());

      for (const auto &slot_desc : b->rootsig->ResourceTableSlots) {
        if (slot_desc.slot >= D3D12_MAX_ROOT_COST || !(b->bound_mask & (uint64_t(1) << slot_desc.slot)))
          continue;
        const uint32_t qword_off = b->rootsig->SlotQwordOffsets[slot_desc.slot];
        if (qword_off >= b->rootsig->UploadQwords)
          return false;
        const uint64_t gpu_handle = orig_qwords[qword_off];
        if (!gpu_handle)
          continue;
        if (!b->heap)
          return false;
        const uint64_t heap_base = b->heap->GetGPUAddress();
        const uint32_t heap_count = b->heap->GetDescriptorCount();
        if (!heap_base || !heap_count || gpu_handle < heap_base)
          return false;
        const uint64_t byte_off = gpu_handle - heap_base;
        if (byte_off & (kDescriptorStride - 1))
          return false;
        const uint64_t base_index = byte_off / kDescriptorStride;
        if (base_index >= heap_count)
          return false;
        const uint64_t *gpu_descs = b->heap->GetGPUDescriptors();
        if (!gpu_descs)
          return false;

        uint64_t max_end = 0;
        const uint32_t first_cbv_for_slot = uint32_t(cbv_patches.size());
        const uint64_t avail = heap_count - base_index;

        for (uint32_t ri = 0; ri < slot_desc.range_count; ri++) {
          const auto &range = b->rootsig->ResourceTableRanges[slot_desc.first_range + ri];
          const uint64_t r_end = std::min<uint64_t>(uint64_t(range.offset) + range.count, avail);
          if (r_end > max_end)
            max_end = r_end;
          if (range.type == D3D12_DESCRIPTOR_RANGE_TYPE_UAV)
            continue;
          for (uint32_t di = 0; di < range.count; di++) {
            const uint64_t rel = uint64_t(range.offset) + di;
            if (rel >= avail)
              break;
            const uint64_t idx = base_index + rel;
            const auto &desc = b->heap->GetDescriptor(UINT(idx));
            if (range.type == D3D12_DESCRIPTOR_RANGE_TYPE_CBV) {
              if (desc.type == ShaderVisibleDescriptorType::ConstantBuffer) {
                const uint64_t addr = desc.ConstantBuffer.address;
                const uint64_t size = desc.ConstantBuffer.size;
                if (addr && size && addr != null_buf) {
                  if (size > UINT64_MAX - addr)
                    return false;
                  if (const auto *sh = find_shadow(addr, addr + size)) {
                    // Require full containment inside the shadow entry and 16-byte alignment for MSL constant uint4*
                    if (addr < sh->dst_start || addr + size > sh->dst_end)
                      return false;
                    const uint64_t src_va = sh->src_start + (addr - sh->dst_start);
                    if (src_va & 15ull)
                      return false;
                    cbv_patches.push_back({uint32_t(rel), src_va});
                    out_reads.push_back({src_va, src_va + size});
                  } else {
                    out_reads.push_back({addr, addr + size});
                  }
                }
              }
              continue;
            }
            // D3D12_DESCRIPTOR_RANGE_TYPE_SRV: reject any SRVBuffer / SRVTexelBuffer overlapping shadow
            switch (desc.type) {
            case ShaderVisibleDescriptorType::SRVBuffer: {
              if (!desc.SRVBuffer.buffer)
                break;
              const uint64_t addr = gpu_descs[idx * 4 + 0];
              const uint64_t size = desc.SRVBuffer.slice.byteLength;
              if (addr && size && addr != null_buf) {
                if (size > UINT64_MAX - addr || find_shadow(addr, addr + size))
                  return false;
                out_reads.push_back({addr, addr + size});
              }
              break;
            }
            case ShaderVisibleDescriptorType::SRVTexelBuffer: {
              if (!desc.SRVTexelBuffer.buffer)
                break;
              const uint64_t addr = gpu_descs[idx * 4 + 3];
              const uint64_t size = desc.SRVTexelBuffer.slice.byteLength;
              if (addr && size && addr != null_buf) {
                if (size > UINT64_MAX - addr || find_shadow(addr, addr + size))
                  return false;
                out_reads.push_back({addr, addr + size});
              }
              break;
            }
            default:
              break;
            }
          }
        }

        const uint32_t cbv_count = uint32_t(cbv_patches.size()) - first_cbv_for_slot;
        if (cbv_count) {
          if (!max_end || max_end > 2048)
            return false;
          slot_plans.push_back({qword_off, gpu_descs, base_index, uint32_t(max_end), first_cbv_for_slot, cbv_count});
        }
      }

      const uint32_t slot_count = uint32_t(slot_plans.size()) - first_slot_for_b;
      if (slot_count)
        binding_plans.push_back({b, orig_qwords, b->rootsig->UploadQwords, first_slot_for_b, slot_count});
    }

    if (binding_plans.empty())
      return true;
    if (!RenderCommandsPatchable(&rk->cmd_head))
      return false;

    // 3. Commit scratch allocations for patched tables + root arguments
    const uint32_t first_patch = uint32_t(all_root_patches.size());
    for (const auto &bp : binding_plans) {
      typename PatchScratchArena::Slice root_slice{};
      if (!arena.Alloc(uint64_t(bp.upload_qwords) * sizeof(uint64_t), 64, root_slice)) {
        all_root_patches.resize(first_patch);
        return false;
      }
      auto *patched_qwords = reinterpret_cast<uint64_t *>(root_slice.cpu);
      memcpy(patched_qwords, bp.orig_qwords, uint64_t(bp.upload_qwords) * sizeof(uint64_t));

      for (uint32_t si = 0; si < bp.slot_count; si++) {
        const auto &sp = slot_plans[bp.first_slot + si];
        typename PatchScratchArena::Slice table_slice{};
        const uint64_t table_bytes = uint64_t(sp.copy_count) * kDescriptorStride;
        if (!arena.Alloc(table_bytes, 64, table_slice)) {
          all_root_patches.resize(first_patch);
          return false;
        }
        auto *cloned_descs = reinterpret_cast<uint64_t *>(table_slice.cpu);
        memcpy(cloned_descs, sp.gpu_descs + sp.base_index * 4, table_bytes);
        for (uint32_t ci = 0; ci < sp.cbv_count; ci++) {
          const auto &cp = cbv_patches[sp.first_cbv + ci];
          cloned_descs[uint64_t(cp.rel_idx) * 4 + 0] = cp.new_va;
        }
        patched_qwords[sp.qword_off] = table_slice.gpu_address;
      }
      all_root_patches.push_back({bp.ref->buffer, bp.ref->offset, root_slice.buffer, root_slice.offset});
    }
    out_patch = {first_patch, uint32_t(all_root_patches.size()) - first_patch};
    return true;
  }

  // Attempts to extend a Render <-> pure B2B Blit chain starting at `r0` via either v1 hoisting (non-overlapping blits
  // before R0) or v2 deferred CBV shadow-redirect (overlapping CBV blits deferred after Rm, with superseded intermediate
  // blits elided completely). `next_pair` returns the next (blit_token, blit_pass, render_token, render_pass) or false.
  template <typename NextPairFn>
  bool
  PlanRenderBlitChain(
      size_t r0_token, EncoderData *r0_pass, PatchScratchArena &arena, std::vector<RootArgPatch> &all_root_patches,
      RenderBlitChainResult &out, NextPairFn &&next_pair
  ) {
    out = {};
    const auto *r0 = static_cast<const D3D12RenderEncoderData *>(r0_pass);
    out.render_tokens.push_back(r0_token);
    out.render_passes.push_back(r0_pass);
    out.render_patches.push_back({});

    std::vector<VARange> render_reads, hoisted_writes, hoisted_reads, deferred_sources, rk_reads;
    std::vector<ShadowEntry> shadow;
    BufferAliases aliases;
    uint32_t total_scissors = r0->scissors, total_viewports = r0->viewports, total_patch_parts = r0->patch_parts;
    bool r0_collected = false;

    while (true) {
      size_t blit_token = 0, render_token = 0;
      EncoderData *blit_pass = nullptr, *render_pass = nullptr;
      if (!next_pair(total_scissors, total_viewports, total_patch_parts, blit_token, blit_pass, render_token,
                     render_pass))
        break;

      const auto *bk = static_cast<const D3D12BlitEncoderData *>(blit_pass);
      const auto *rk = static_cast<const D3D12RenderEncoderData *>(render_pass);

      if (!r0_collected) {
        if (!CollectRenderReads(r0, render_reads, aliases))
          break;
        r0_collected = true;
      }

      // 1. Try v1 Hoist before R0 when Bk has zero conflicts with render_reads, hoisted blits, and active shadow/sources
      bool can_hoist = BlitCanHoist(bk, render_reads, hoisted_writes, hoisted_reads);
      if (can_hoist && (!shadow.empty() || !deferred_sources.empty())) {
        for (const auto *c = bk->b2b_copies; c && can_hoist; c = c->next) {
          for (const auto &sh : shadow) {
            if (RangesOverlap(sh.dst_start, sh.dst_end, c->dst_start, c->dst_end) ||
                RangesOverlap(sh.dst_start, sh.dst_end, c->src_start, c->src_end)) {
              can_hoist = false;
              break;
            }
          }
          if (can_hoist && OverlapsAny(deferred_sources, c->dst_start, c->dst_end))
            can_hoist = false;
        }
      }

      if (can_hoist) {
        RenderPassPatch rk_patch{};
        if (!shadow.empty()) {
          if (!ValidateAndPatchRenderAgainstShadow(rk, shadow, arena, all_root_patches, rk_patch, rk_reads))
            break;
        }
        RecordHoistedBlit(bk, hoisted_writes, hoisted_reads);
        out.hoisted_tokens.push_back(blit_token);
        out.hoisted_passes.push_back(blit_pass);
        out.render_tokens.push_back(render_token);
        out.render_passes.push_back(render_pass);
        out.render_patches.push_back(rk_patch);
        if (rk_patch.entry_count)
          out.shadow_patched_renders++;
        total_scissors += rk->scissors;
        total_viewports += rk->viewports;
        total_patch_parts += rk->patch_parts;

        if (!shadow.empty()) {
          render_reads.insert(render_reads.end(), rk_reads.begin(), rk_reads.end());
          if (rk->aliasing_after)
            break;
        } else {
          if (!rk->read_trackable || rk->aliasing_after || !CollectRenderReads(rk, render_reads, aliases))
            break;
        }
        continue;
      }

      // 2. Try v2 Defer after Rm with CBV shadow-redirect
      small_vector<const B2BCopyRange *, 4> copies;
      for (const auto *c = bk->b2b_copies; c; c = c->next)
        copies.push_back(c);
      std::reverse(copies.begin(), copies.end()); // chronological order

      std::vector<ShadowEntry> next_shadow = shadow;
      std::vector<VARange> added_sources;
      std::vector<size_t> replaced_deferred_indices;
      const size_t new_def_idx = out.deferred_blits.size();
      bool defer_ok = !copies.empty();

      for (const auto *c : copies) {
        if (!c->dst_start || c->dst_end <= c->dst_start || !c->src_start || c->src_end <= c->src_start ||
            (c->dst_end - c->dst_start) != (c->src_end - c->src_start)) {
          defer_ok = false;
          break;
        }
        if (RangesOverlap(c->src_start, c->src_end, c->dst_start, c->dst_end)) {
          defer_ok = false;
          break;
        }
        if (OverlapsAny(deferred_sources, c->dst_start, c->dst_end) ||
            OverlapsAny(added_sources, c->dst_start, c->dst_end)) {
          defer_ok = false;
          break;
        }
        // No RAW on existing deferred dsts
        for (const auto &sh : next_shadow) {
          if (RangesOverlap(sh.dst_start, sh.dst_end, c->src_start, c->src_end)) {
            defer_ok = false;
            break;
          }
        }
        if (!defer_ok)
          break;

        // Overlapping existing shadow entries must be completely covered (no partial split)
        for (size_t si = 0; si < next_shadow.size();) {
          const auto &sh = next_shadow[si];
          if (RangesOverlap(sh.dst_start, sh.dst_end, c->dst_start, c->dst_end)) {
            if (c->dst_start <= sh.dst_start && sh.dst_end <= c->dst_end) {
              replaced_deferred_indices.push_back(sh.deferred_idx);
              next_shadow.erase(next_shadow.begin() + si);
              continue;
            }
            defer_ok = false;
            break;
          }
          si++;
        }
        if (!defer_ok)
          break;

        next_shadow.push_back({c->dst_start, c->dst_end, c->src_start, c->src_end, new_def_idx});
        added_sources.push_back({c->src_start, c->src_end});
      }
      if (!defer_ok)
        break;

      RenderPassPatch rk_patch{};
      if (!ValidateAndPatchRenderAgainstShadow(rk, next_shadow, arena, all_root_patches, rk_patch, rk_reads))
        break;

      // Commit deferred blit & patched render
      out.deferred_blits.push_back({blit_token, blit_pass, uint32_t(copies.size())});
      for (size_t di : replaced_deferred_indices) {
        if (out.deferred_blits[di].live_copies > 0)
          out.deferred_blits[di].live_copies--;
      }
      shadow = std::move(next_shadow);
      deferred_sources.insert(deferred_sources.end(), added_sources.begin(), added_sources.end());
      render_reads.insert(render_reads.end(), rk_reads.begin(), rk_reads.end());
      out.render_tokens.push_back(render_token);
      out.render_passes.push_back(render_pass);
      out.render_patches.push_back(rk_patch);
      if (rk_patch.entry_count)
        out.shadow_patched_renders++;
      total_scissors += rk->scissors;
      total_viewports += rk->viewports;
      total_patch_parts += rk->patch_parts;

      if (rk->aliasing_after)
        break;
    }

    if (out.hoisted_passes.empty() && out.deferred_blits.empty())
      return false;

    for (const auto &d : out.deferred_blits)
      if (d.live_copies == 0)
        out.elided_blits++;
    return true;
  }

  // Reorders local pass arrays (never mutating EncoderData) to coalesce Render <-> pure B2B Blit chains via
  // v1 hoisting and v2 deferred CBV shadow-redirect + dead blit elision:
  // [R0, B1, R1, ..., Bm, Rm] -> [Hoisted Blits] -> [Merged Render R0..Rm (patched)] -> [Live Deferred Blits].
  void
  CoalesceRenderBlitPasses(
      std::vector<std::pair<EncoderData *, uint64_t>> &passes, std::vector<char> &kept,
      std::vector<char> &pass_ordered, uint64_t &commands, PatchScratchArena &arena,
      std::vector<RenderPassPatch> &pass_patches, std::vector<RootArgPatch> &all_root_patches
  ) {
    const size_t n = passes.size();
    bool in_open_render = false;
    std::vector<std::pair<EncoderData *, uint64_t>> out_passes;
    std::vector<char> out_kept, out_ordered;
    out_passes.reserve(n);
    out_kept.reserve(n);
    out_ordered.reserve(n);
    pass_patches.clear();
    pass_patches.reserve(n);
    all_root_patches.clear();
    bool any_changed = false;

    for (size_t i = 0; i < n;) {
      EncoderData *p = passes[i].first;
      auto emit_orig = [&](size_t idx) {
        out_passes.push_back(passes[idx]);
        out_kept.push_back(kept[idx]);
        out_ordered.push_back(pass_ordered[idx]);
        pass_patches.push_back({});
      };
      if (in_open_render) {
        if (p->type == EncoderType::Render)
          in_open_render = kept[i] != 0;
        emit_orig(i++);
        continue;
      }
      if (p->type != EncoderType::Render || kept[i] || p->stamps || p->start_stamps) {
        if (p->type == EncoderType::Render)
          in_open_render = kept[i] != 0;
        emit_orig(i++);
        continue;
      }
      const auto *r0 = static_cast<const D3D12RenderEncoderData *>(p);
      if (!r0->read_trackable || r0->aliasing_after || r0->omitted || r0->before_head.next.ptr) {
        emit_orig(i++);
        continue;
      }
      // Fast probe: check if the next non-Null pass is a candidate pure B2B blit
      size_t probe = i + 1;
      bool probe_blocked = false;
      while (probe < n && passes[probe].first->type == EncoderType::Null) {
        if (passes[probe].first->stamps || passes[probe].first->start_stamps || pass_ordered[probe]) {
          probe_blocked = true;
          break;
        }
        probe++;
      }
      if (probe_blocked || probe >= n || pass_ordered[probe] || passes[probe].first->type != EncoderType::Blit) {
        emit_orig(i++);
        continue;
      }
      const auto *b1 = static_cast<const D3D12BlitEncoderData *>(passes[probe].first);
      if (!b1->pure_b2b || !b1->b2b_copies || b1->stamps || b1->start_stamps || b1->aliasing_before) {
        emit_orig(i++);
        continue;
      }

      size_t pos = i + 1;
      size_t end_pos = i + 1;
      RenderBlitChainResult plan{};
      bool planned = PlanRenderBlitChain(
          i, p, arena, all_root_patches, plan,
          [&](uint32_t total_scissors, uint32_t total_viewports, uint32_t total_patch_parts, size_t &blit_idx,
              EncoderData *&blit_pass, size_t &render_idx, EncoderData *&render_pass) -> bool {
            size_t cur = pos;
            while (cur < n && passes[cur].first->type == EncoderType::Null) {
              if (passes[cur].first->stamps || passes[cur].first->start_stamps || pass_ordered[cur])
                return false;
              cur++;
            }
            if (cur >= n || pass_ordered[cur] || passes[cur].first->type != EncoderType::Blit)
              return false;
            const size_t bi = cur++;
            const auto *bk = static_cast<const D3D12BlitEncoderData *>(passes[bi].first);
            if (!bk->pure_b2b || !bk->b2b_copies || bk->stamps || bk->start_stamps || bk->aliasing_before)
              return false;
            while (cur < n && passes[cur].first->type == EncoderType::Null) {
              if (passes[cur].first->stamps || passes[cur].first->start_stamps || pass_ordered[cur])
                return false;
              cur++;
            }
            if (cur >= n || pass_ordered[cur] || passes[cur].first->type != EncoderType::Render)
              return false;
            const size_t ri = cur++;
            if (kept[ri])
              return false;
            const auto *rk = static_cast<const D3D12RenderEncoderData *>(passes[ri].first);
            if (rk->stamps || rk->start_stamps || rk->omitted || rk->before_head.next.ptr ||
                !ContinuesTargets(r0, rk, total_scissors, total_viewports, total_patch_parts))
              return false;
            blit_idx = bi;
            blit_pass = passes[bi].first;
            render_idx = ri;
            render_pass = passes[ri].first;
            pos = cur;
            return true;
          }
      );

      if (!planned) {
        emit_orig(i++);
        continue;
      }

      // end_pos is right after the last accepted render pass in the chain
      end_pos = plan.render_tokens.back() + 1;
      any_changed = true;

      for (size_t k = i; k < end_pos; k++) {
        if (passes[k].first->type == EncoderType::Null) {
          out_passes.push_back(passes[k]);
          out_kept.push_back(0);
          out_ordered.push_back(0);
          pass_patches.push_back({});
        }
      }
      for (size_t b = 0; b < plan.hoisted_tokens.size(); b++) {
        out_passes.push_back(passes[plan.hoisted_tokens[b]]);
        out_kept.push_back(b + 1 < plan.hoisted_tokens.size() ? 1 : 0);
        out_ordered.push_back(b == 0 ? 1 : 0);
        pass_patches.push_back({});
      }
      for (size_t r = 0; r < plan.render_tokens.size(); r++) {
        out_passes.push_back(passes[plan.render_tokens[r]]);
        out_kept.push_back(r + 1 < plan.render_tokens.size() ? 1 : 0);
        out_ordered.push_back(r == 0 ? 1 : 0);
        pass_patches.push_back(plan.render_patches[r]);
      }
      std::vector<size_t> live_deferred;
      for (const auto &d : plan.deferred_blits) {
        if (d.live_copies > 0)
          live_deferred.push_back(d.token);
        else
          commands -= passes[d.token].second;
      }
      for (size_t d = 0; d < live_deferred.size(); d++) {
        out_passes.push_back(passes[live_deferred[d]]);
        out_kept.push_back(d + 1 < live_deferred.size() ? 1 : 0);
        out_ordered.push_back(d == 0 ? 1 : 0);
        pass_patches.push_back({});
      }
      i = end_pos;
    }

    if (any_changed) {
      passes.swap(out_passes);
      kept.swap(out_kept);
      pass_ordered.swap(out_ordered);
    }
  }

  // A run of single-pass lists, separated only by timestamps. On Metal 3 their clocks are sampled at
  // encoder boundaries: inside a render pass EndQuery already takes the end tick. Keep all those queries
  // in order without loading and storing the attachments for each one. No changes to the recorded lists.
  static void
  JoinTimestampLists(
      std::vector<std::pair<EncoderData *, uint64_t>> &passes, std::vector<char> &kept,
      std::vector<char> &ordered, std::vector<RenderPassPatch> &patches, std::vector<Stamp *> &markers,
      uint64_t &commands
  ) {
    const size_t n = passes.size();
    auto next = [&](size_t i) {
      // entry, one pass, and possibly the ordering Null added by Close. No submission boundary.
      if (i + 1 >= n || ordered[i] || ordered[i + 1] || kept[i + 1] || patches[i + 1].entry_count)
        return size_t(0);
      auto entry = passes[i].first, p = passes[i + 1].first;
      if (entry->type != EncoderType::Null || entry->overlap == PassOverlap::Ordered || entry->next != p ||
          entry->stamps || entry->start_stamps)
        return size_t(0);
      if (!p->next)
        return i + 2;
      auto end = p->next;
      if (i + 2 >= n || ordered[i + 2] || passes[i + 2].first != end || end->type != EncoderType::Null ||
          end->stamps || end->start_stamps || end->next)
        return size_t(0);
      return i + 3;
    };
    auto render = [&](size_t i) -> const D3D12RenderEncoderData * {
      auto p = passes[i + 1].first;
      if (p->type != EncoderType::Render)
        return nullptr;
      auto r = static_cast<const D3D12RenderEncoderData *>(p);
      if (!r->timestamp_draws || r->shared_icb || r->aliasing_after || r->statistics || r->rasterless ||
          r->visibility_buffer || r->omitted)
        return nullptr;
      return r;
    };
    for (size_t i = 0; i + 1 < n; ++i) {
      size_t k = next(i);
      if (!k)
        continue;
      auto head = render(i);
      if (!head)
        continue;
      uint32_t scissors = head->scissors, viewports = head->viewports, patch_parts = head->patch_parts;
      size_t first = markers.size(), last = i + 1, after = k;
      while (size_t end = next(k)) {
        auto p = passes[k + 1].first;
        if (p->type == EncoderType::Blit && p->stamps && !p->start_stamps) {
          auto marker = static_cast<const D3D12BlitEncoderData *>(p);
          if (!marker->timestamp_only) {
            if (!marker->timestamp_ordering || marker->aliasing_before)
              break;
            // SameTargets will require the same attachments on the following pass. Compare
            // allocations so transitions on another view or aspect also keep the passes apart.
            auto named = [&](const auto &rt) {
              auto textures = marker->timestamp_textures;
              return rt.attachment && std::ranges::find(textures, rt.attachment->allocation) != textures.end();
            };
            if (named(head->depth) || named(head->stencil) || std::ranges::any_of(head->colors, named))
              break;
          }
          k = end;
          continue;
        }
        auto r = render(k);
        if (!r || !SameTargets(head, r, scissors, viewports, patch_parts))
          break;
        // Before-render resolvers of distinct lists can run together. A repeated list would write the same ICB.
        if (r->before_head.next.ptr && std::any_of(passes.begin() + i, passes.begin() + k,
                                                  [p](const auto &v) { return v.first == p; }))
          break;
        // Each list has at least its entry and its pass, and contributes at most two chains of stamps.
        // Keep earlier patches' spans valid while adding the rest.
        if (markers.empty())
          markers.reserve(n);
        for (size_t m = after; m < k;) {
          const size_t following = next(m);
          auto marker = static_cast<const D3D12BlitEncoderData *>(passes[m + 1].first);
          if (marker->timestamp_ordering) {
            static std::atomic_flag reported{};
            if (!reported.test_and_set(std::memory_order_relaxed))
              WARN("M3 marker join: absorbed an ordered timestamp list, colors=", head->render_target_count,
                   " textures=", marker->timestamp_textures.size());
          }
          markers.push_back(marker->stamps);
          commands -= passes[m + 1].second;
          passes[m + 1] = {passes[m].first, 0};
          m = following;
        }
        markers.push_back(p->start_stamps);
        markers.push_back(p->stamps);
        ordered[i + 1] = true;
        kept[last] = true;
        scissors += r->scissors;
        viewports += r->viewports;
        patch_parts += r->patch_parts;
        last = k + 1;
        after = k = end;
      }
      if (last != i + 1) {
        patches[i + 1].markers = {markers.data() + first, markers.size() - first};
        i = after - 1;
      }
    }
  }

  // FlushPendingStartStamps emits an otherwise empty blit for a list of timestamps. After joining
  // compatible draws, some of these lists remain at the end of a run or between unrelated encoders.
  // The previous encoder's end already measures that point if it waits for all earlier work. Leave
  // the ordering Null in place, including for a transition on the very attachment just written.
  static bool
  TailMarker(const EncoderData *p) {
    if (p->type != EncoderType::Blit || !p->stamps || p->start_stamps || p->commands != 1)
      return false;
    auto b = static_cast<const D3D12BlitEncoderData *>(p);
    return (b->timestamp_only || b->timestamp_ordering) && !b->aliasing_before;
  }

  static void
  AttachTailMarkers(
      std::vector<std::pair<EncoderData *, uint64_t>> &passes, const std::vector<char> &kept,
      const std::vector<char> &ordered, std::vector<RenderPassPatch> &patches, std::vector<Stamp *> &tails,
      uint64_t &commands, bool order_next
  ) {
    const size_t n = passes.size();
    size_t head = n, extended = n, first = 0;
    bool open = false;
    for (size_t i = 0; i < n; ++i) {
      auto p = passes[i].first;
      if (p->type == EncoderType::Null) {
        if (ordered[i] || p->start_stamps || p->stamps)
          head = n; // never move a sample across ExecuteCommandLists
        if (!open)
          order_next |= ordered[i] || p->overlap == PassOverlap::Ordered;
        continue;
      }
      if (!open && head != n && i && i + 1 < n && !kept[i] && !ordered[i] && !ordered[i + 1] &&
          TailMarker(p) && !patches[i].entry_count && patches[i].markers.empty()) {
        auto entry = passes[i - 1].first, end = passes[i + 1].first;
        if (entry->type == EncoderType::Null && entry->overlap != PassOverlap::Ordered && entry->next == p &&
            !entry->stamps && !entry->start_stamps && p->next == end && end->type == EncoderType::Null &&
            end->overlap == PassOverlap::Ordered && !end->stamps && !end->start_stamps && !end->next) {
          // Sample is called on the physical encoder's head. Retain all the inner queries previously
          // attached by JoinTimestampLists. Both the old set and the new chains have at most n items.
          if (tails.empty())
            tails.reserve(2 * n);
          auto &markers = patches[head].markers;
          if (head != extended) {
            first = tails.size();
            extended = head;
            if (!markers.empty())
              tails.insert(tails.end(), markers.begin(), markers.end());
          }
          tails.push_back(p->stamps);
          markers = {tails.data() + first, tails.size() - first};
          commands -= passes[i].second;
          passes[i] = {end, 0};
          order_next = true;
          continue;
        }
      }
      // Mirror NextSync conservatively. A readback observes the samples so far and cannot move.
      const bool encodes = p->type == EncoderType::Render || p->type == EncoderType::Clear ||
                           p->type == EncoderType::Blit || p->type == EncoderType::Compute;
      if (!open || !encodes) {
        const bool ordered_here = order_next || ordered[i] || p->overlap == PassOverlap::Ordered;
        head = ordered_here && encodes && Encodes(p) ? i : n;
        order_next = false;
      }
      open = encodes && kept[i];
    }
  }

  // indexed by the earlier list. only its last pass may prepare draws from the next list.
  struct ListJoin {
    RenderEncoderData *last;
    RenderEncoderData *next;
  };

  static std::vector<ListJoin>
  PlanJoins(const RecordedLists &lists, NativeUI *ui = nullptr) {
    std::vector<ListJoin> joins;
    RenderEncoderData *previous = nullptr;
    uint32_t scissors = 0, viewports = 0, patch_parts = 0;
    for (size_t i = 0; i < lists.size(); i++) {
      if (lists[i].boundary)
        previous = nullptr;
      if (!ui && !previous && (i + 1 == lists.size() || lists[i + 1].boundary))
        continue;
      auto [first, last] = RenderEnds(lists[i].entry, ui);
      bool joined = Continues(previous, first, scissors, viewports, patch_parts);
      if (joined) {
        if (joins.empty())
          joins.resize(lists.size() - 1);
        joins[i - 1] = {previous, first};
      }
      if (!joined || first != last)
        scissors = viewports = patch_parts = 0;
      if (last) {
        auto *rd = static_cast<const D3D12RenderEncoderData *>(last);
        scissors += rd->scissors;
        viewports += rd->viewports;
        patch_parts += rd->patch_parts;
      }
      previous = last;
    }
    return joins;
  }

  struct ParallelPass {
    EncoderData *data;
    size_t list;
  };
  // how many commands a pass has, with the one each of its lists starts with: what encoding it costs
  static uint64_t
  Commands(const EncoderData *pass) {
    switch (pass->type) {
    case EncoderType::Clear:
    case EncoderType::Render:
      return pass->commands + 2;
    case EncoderType::Blit:
    case EncoderType::Compute:
    case EncoderType::ComputeParts:
      return pass->commands + 1;
    default:
      return 1;
    }
  }

  // what the queue does and where it waits, with MULLION_LOG_LEVEL=trace: the last lines of a hang name it
  template <typename... Args>
  void
  Trace(const Args &...args) {
    if (Logger::logLevel() == LogLevel::Trace)
      TRACE(GetTickCount64(), " ms, queue ", this, " thread ", GetCurrentThreadId(), ": ", args...);
  }

  // under held_mutex_. the thread drains the queue before it sleeps again.
  void
  PushHeld(HeldItem item) {
    held_.push_back(std::move(item));
    if (trace_sync_)
      ++issued_;
    if (held_.size() != 1)
      return;
    if (!held_thread_.joinable())
      held_thread_ = mullion::thread([this] { CommitHeld(); });
    held_changed_.notify_all();
  }

  // true when the queue holds its work back: `work` is then done after what it holds, and `begin` starts holding
  template <typename Work>
  bool
  Hold(Work &&work, bool begin = false) {
    auto requested = trace_sync_ ? diag::Now() : 0;
    std::unique_lock lock(held_mutex_);
    if (held_.empty() && !begin && !gate_->closed)
      return false;
    PushHeld(std::forward<Work>(work));
    if (trace_sync_) {
      auto id = issued_, queued = diag::Now();
      lock.unlock();
      trace::Write(
          trace::Sync, str::format("queue ", this, " item ", id, " requested ", requested, " queued ", queued)
      );
    }
    return true;
  }

  bool
  Holding() {
    std::unique_lock<mullion::mutex> lock(held_mutex_);
    return !held_.empty() || gate_->closed;
  }

  bool
  HoldsWork() final {
    // only a closed gate may need the caller to signal a fence after Present returns.
    std::lock_guard<mullion::mutex> lock(held_mutex_);
    return gate_->closed;
  }

  void
  CommitHeld() {
    env::setThreadName("mullion-held-work-thread");
    held_thread_id_ = GetCurrentThreadId();
    std::unique_lock<mullion::mutex> lock(held_mutex_);
    for (;;) {
      held_changed_.wait(lock, [&] { return held_stop_ || !held_.empty(); });
      if (held_stop_)
        return;
      // keep the place until its work ends. nobody can append releases to the batch we took.
      auto first = trace_sync_ ? issued_ - held_.size() + 1 : 0;
      auto picked = trace_sync_ ? diag::Now() : 0;
      auto item = std::exchange(held_.front(), {});
      if (auto *work = std::get_if<Execute>(&item)) {
        // coalesce consecutive ExecuteCommandLists calls into one Metal command buffer while preserving the D3D12
        // ordering boundary between each call
        while (held_.size() > 1 && std::holds_alternative<Execute>(held_[1])) {
          auto &next = std::get<Execute>(held_[1]);
          work->targets = std::max(work->targets, next.targets);
          // an empty leading list has no pass on which the parallel encoder can order this call
          bool boundary = true;
          for (auto &list : next.lists) {
            if (boundary && list.entry) {
              list.boundary = true;
              boundary = false;
            }
            work->lists.push_back(std::move(list));
          }
          held_.pop_front(); // the consumed Execute keeps the worker's place
        }
      }
      auto last = trace_sync_ ? issued_ - held_.size() + 1 : 0;
      lock.unlock();
      Trace("held work starts");
      std::visit([&](auto &work) {
        using T = std::decay_t<decltype(work)>;
        if (trace_sync_) {
          auto start = diag::Now();
          auto describe = [&](const char *kind, size_t count) {
            trace::Write(
                trace::Sync, str::format(
                                 "queue ", this, " items ", first, "-", last, " picked ", picked, " start ", start, " ",
                                 kind, " ", count
                             )
            );
          };
          if constexpr (std::is_same_v<T, Execute>)
            describe("lists", work.lists.size());
          else if constexpr (std::is_same_v<T, Releases>)
            describe("releases", work.size());
          else
            describe("callback", 1);
        }
        if constexpr (std::is_same_v<T, Execute>) {
          auto began = profile_ ? diag::Now() : 0;
          auto count = work.lists.size();
          Commit(work.lists, work.targets);
          if (profile_)
            diag::Write(diag::Line("span", "execute", count, GetCurrentThreadId(), began, diag::Now() - began));
        } else if constexpr (std::is_same_v<T, Releases>) {
          // destruction can reenter this queue, even when the work has already completed
          std::function<void()> keeps = [kept = std::move(work)] {};
          std::lock_guard<mullion::mutex> commit(mutex_commit_);
          retired_->Expect(inflight_cmdbuf_seq_ - 1, std::move(keeps));
        } else {
          work();
        }
      }, item);
      item = {};
      if (trace_sync_)
        trace::Write(trace::Sync, str::format("queue ", this, " items ", first, "-", last, " finished ", diag::Now()));
      lock.lock();
      held_.pop_front();
      Trace("held work done, ", held_.size(), " left");
      if (held_.empty())
        held_changed_.notify_all();
    }
  }

  // the list the queue records on (LaterEncoderData), and the memory of the last build it recorded there
  Com<ID3D12CommandAllocator> own_allocator_;
  Com<ID3D12GraphicsCommandList4> own_list_;
  Com<ID3D12Resource> own_instances_;
  // top-level structures deserialized before every structure their instances name was there, which a serialized
  // structure's pointers need not be until it is used (DXR, "..._POSTBUILD_INFO_SERIALIZATION_DESC"): each is built
  // again when they are, unless something else has filled its memory by then
  struct Unresolved {
    D3D12_GPU_VIRTUAL_ADDRESS destination;
    std::shared_ptr<AccelerationStructure> structure;
    std::shared_ptr<const AccelerationStructureInputs> inputs;
    D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS described;
    std::vector<D3D12_RAYTRACING_INSTANCE_DESC> instances;
  };
  std::vector<Unresolved> unresolved_;

  // the process's queues, for MULLION_TRACE_RESOURCE: what each has on the GPU when a tile mapping is made, and for
  // GetDeviceRemovedReason, which reads their command buffers' feedback (SettleCommandQueueFeedback)
  static inline mullion::mutex queues_mutex_;
  static inline std::vector<MTLD3D12CommandQueueImpl *> queues_;

  // command buffers whose work the GPU has finished, and whose fences are signalled, with Metal's feedback still to
  // come (the status, an error and GPU times: Metal 4's commit feedback handler gives them some milliseconds after the
  // queue's event, Metal 3's completed status comes after the slot's event): its sequence number with each. an error
  // read in one removes the device, as one read before the fences would have
  mullion::mutex feedback_mutex_;
  std::vector<std::pair<WMT::Reference<MetalCommandBuffer>, uint64_t>> unsettled_;
  // Metal 4: commit feedbacks the queue's handler has counted, as last read here
  uint64_t feedback_received_ = 0, feedback_errors_ = 0;

  // reads what feedback has come, all of it when `wait`. on Metal 4 the queue's counts say whether anything has
  // come and whether anything failed: with neither, there is nothing to read, and no buffer is waited for
  void
  SettleFeedback(bool wait) {
    std::lock_guard lock(feedback_mutex_);
    if (unsettled_.empty())
      return;
    if constexpr (Metal4) {
      auto counts = submit_.queue.feedbackCounts();
      if (counts.received == feedback_received_ && (!wait || counts.errors == feedback_errors_))
        return;
      feedback_received_ = counts.received;
      // no new failure: what has arrived settles below, the rest is left for the next read
      if (wait && counts.errors == feedback_errors_)
        wait = false;
      feedback_errors_ = std::max(feedback_errors_, counts.errors);
    }
    std::erase_if(unsettled_, [&](auto &unsettled) {
      auto &[cmdbuf, seq] = unsettled;
      if (wait)
        cmdbuf.waitUntilCompleted();
      auto status = cmdbuf.status();
      if (status <= WMTCommandBufferStatusScheduled)
        return false;
      if (status == WMTCommandBufferStatusError) {
        // the record of its completion had no error yet
        FLIGHT_IN(Gpu, "queue %p: command buffer %llu failed, status %llu", this, seq, uint64_t(status));
        bool first = SUCCEEDED(device_->RemovedReason());
        auto line = str::format(first ? "Device error: " : "", "queue ", this, ", command buffer ", seq,
                                first ? ": " : " fails too: ", cmdbuf.error().description().getUTF8String());
        if (first)
          ERR(line);
        else
          TRACE_IN(Gpu, line);
        device_->LoseDevice();
      }
      return true;
    });
  }

public:
  friend void AgeCommandQueuePools(MTLD3D12Device *, bool);

  static void
  SettleAll(MTLD3D12Device *device) {
    std::lock_guard<mullion::mutex> lock(queues_mutex_);
    for (auto queue : queues_)
      if (queue->device_ == device)
        queue->SettleFeedback(true);
  }

  static void
  OutlastAll(MTLD3D12Device *device, const std::shared_ptr<void> &kept) {
    std::lock_guard<mullion::mutex> lock(queues_mutex_);
    for (auto queue : queues_)
      if (queue->device_ == device)
        queue->Outlast(kept);
  }

  // `kept` lives until what the queue was given before now has completed: the work held for its thread, which is
  // encoded there, and the command buffers on the GPU. the wait is the thread's, behind that work, so the caller
  // takes no lock a submission holds
  void
  Outlast(const std::shared_ptr<void> &kept) {
    std::lock_guard<mullion::mutex> lock(held_mutex_);
    if (held_.empty() && !gate_->closed && !InFlight())
      return;
    // consecutive releases follow the same work and need only one wait
    if (held_.empty() || !std::holds_alternative<Releases>(held_.back()))
      PushHeld(Releases{});
    std::get<Releases>(held_.back()).push_back(kept);
  }

private:

  std::string
  QueuesInFlight() {
    std::lock_guard<mullion::mutex> lock(queues_mutex_);
    std::string text;
    for (auto queue : queues_)
      if (queue->device_ == device_)
        text += str::format(text.empty() ? "" : ", ", queue == this ? "this " : "", queue, " ",
                            queue->InFlight(), " in flight");
    return text;
  }

  // Metal 3 needs a separate Metal 4 queue for sparse operations.
  WMT::Reference<WMT::MTL4CommandQueue> mapping_queue_;
  WMT::Reference<WMT::SharedEvent> mapped_;
  uint64_t mapping_value_ = 0;

  // a resource needs a final mapping after an unmap. Metal otherwise leaves the old memory visible.
  // a buffer has a spare tile past its end. a texture can remap an existing tile to itself, or briefly
  // map its first tile when none are left. take that decision before later calls change tile_table.
  struct SpareBufferTile {};
  using Settlement =
      std::variant<std::monostate, SpareBufferTile, WMTSparseTextureMapping, WMTSparseTextureMappingCopy>;

  static Settlement
  Settle(const Tiling &tiling, MTLD3D12Resource *resource) {
    if (!tiling.texture)
      return SpareBufferTile{};
    auto bound = resource->tile_table.first_mapped_tile();
    if (!bound.has_value())
      return tiling.place(0);
    auto at = tiling.place(*bound);
    return WMTSparseTextureMappingCopy{at.origin, at.size, at.level, at.slice, at.origin, at.level, at.slice};
  }

  template <typename Source, typename Operation>
  void
  Map(const Tiling &tiling, MTLD3D12Resource *dst, Source *src, std::vector<Operation> operations, Settlement settle) {
    constexpr bool copy = std::is_same_v<Source, MTLD3D12Resource>;
    auto work = [this, texture = tiling.texture, dst = Com(dst), src = Com(src), pending = std::move(operations),
                 settle]() mutable {
      if (FAILED(device_->RemovedReason()))
        return;
      // prepare the spare before the gate commits residency. nothing in a mapping submitted to Metal
      // can fail for want of storage for the rest of the operation.
      WMT::Heap spare{};
      if (std::holds_alternative<SpareBufferTile>(settle) || std::holds_alternative<WMTSparseTextureMapping>(settle)) {
        spare = device_->SpareTile();
        if (!spare) {
          device_->LoseDevice(E_OUTOFMEMORY);
          return;
        }
      }
      using Range = std::conditional_t<copy, WMTSparseBufferMappingCopy, WMTSparseBufferMapping>;
      std::vector<Range> ranges;
      if (!texture) {
        ranges.reserve(pending.size());
        for (auto &op : pending) {
          if constexpr (copy)
            ranges.push_back({op.origin.x, 1, op.destination_origin.x});
          else
            ranges.push_back({op.mode, op.origin.x, op.size.width, op.heap_tile});
        }
      }
      auto update = [this, texture, dst = std::move(dst), src = std::move(src), spare, settle, ops = std::move(pending),
                     tiles = std::move(ranges)](WMT::MTL4CommandQueue queue) mutable {
        // the slot holds both owners until retirement. Metal consumes the ranges during the call.
        auto operations = std::move(ops);
        auto ranges = std::move(tiles);
        if (texture) {
          auto target = dst->texture->current()->texture();
          if constexpr (copy)
            queue.copyMappings(src->texture->current()->texture(), target, true, operations);
          else
            queue.updateMappings(target, true, src ? src->heap : WMT::Heap{}, operations);
          if (auto bound = std::get_if<WMTSparseTextureMappingCopy>(&settle))
            queue.copyMappings(target, target, true, std::array{*bound});
          if (auto tile = std::get_if<WMTSparseTextureMapping>(&settle)) {
            for (auto mode : {WMTSparseMappingModeMap, WMTSparseMappingModeUnmap}) {
              tile->mode = mode;
              queue.updateMappings(target, true, spare, std::array{*tile});
            }
          }
          return;
        }
        auto target = dst->buffer->current();
        if constexpr (copy)
          queue.copyMappings(src->buffer->current()->buffer(), target->buffer(), false, ranges);
        else
          queue.updateMappings(target->buffer(), false, src ? src->heap : WMT::Heap{}, ranges);
        if (spare)
          queue.updateMappings(
              target->buffer(), false, spare,
              std::array{WMTSparseBufferMapping{WMTSparseMappingModeMap, target->sparse_tile_count, 1, 0}}
          );
        if constexpr (copy)
          device_->CopySparseBufferMappings(src->buffer->current(), target, ranges);
        else
          device_->UpdateSparseBufferMappings(target, ranges);
      };
      auto scope = StartCommitting();
      if (!mapped_)
        mapped_ = device_->GetMTLDevice().newSharedEvent();
      if (!mapped_) {
        device_->LoseDevice(E_OUTOFMEMORY);
        return;
      }
      TRACE_IN(Resource, "queue ", this, ": tile mapping queued; queues: ", QueuesInFlight());
      if constexpr (Metal4) {
        scope.inflight->mapping = [this, update = std::move(update)](MetalCommandBuffer marker) mutable {
          // order the resource-state stage against both neighbours. each wait follows its signal on this queue.
          submit_.queue.signalEvent(mapped_, ++mapping_value_);
          submit_.queue.waitForEvent(mapped_, mapping_value_);
          update(submit_.queue);
          submit_.queue.signalEvent(mapped_, ++mapping_value_);
          marker.encodeWaitForEvent(mapped_, mapping_value_);
        };
        scope.End();
      } else {
        Trace("tile mappings: waits for the work before");
        if (!scope.Settle() || FAILED(device_->RemovedReason()))
          return;
        if (!mapping_queue_)
          mapping_queue_ = device_->GetMTLDevice().newMTL4CommandQueue();
        if (!mapping_queue_) {
          device_->LoseDevice(E_OUTOFMEMORY);
          return;
        }
        device_->CommitResidency();
        update(mapping_queue_);
        mapping_queue_.signalEvent(mapped_, ++mapping_value_);
        Trace("tile mappings: waits for mapping ", mapping_value_);
        mapped_.waitUntilSignaledValue(mapping_value_, ~0ull);
        scope.Start();
        // a capture never sees the separate mapping queue's signal and a wait on it never runs.
        static const bool capturable = env::getEnvVar("MTL_CAPTURE_ENABLED") == "1";
        if (!capturable)
          scope.inflight->cmdbuf.encodeWaitForEvent(mapped_, mapping_value_);
      }
      Trace("tile mappings: done");
    };
    Hold(
        [this, work = std::move(work)]() mutable {
          try {
            work();
          } catch (const std::bad_alloc &) {
            device_->LoseDevice(E_OUTOFMEMORY);
          }
        },
        true
    );
  }

  std::atomic_uint64_t inflight_cmdbuf_seq_ = 1;
  std::atomic_uint64_t inflight_cmdbuf_stop_ = 0;

  std::shared_ptr<GPURecordTotals> record_totals_;
  std::shared_ptr<GPURecordChecks> own_checks_;

  struct InflightCommandBuffer {
    WMT::Reference<MetalCommandBuffer> cmdbuf{};
    WMT::SharedEvent target_clears{};
    WMT::Reference<WMT::Buffer> sparse_mappings{};
    std::shared_ptr<Gate> gate{};
    std::shared_ptr<GPURecordChecks> records{};
    Rc<FrameLatency> latency;
    std::function<void()> completed{};
    std::vector<std::tuple<WMT::Reference<WMT::Buffer>, std::span<const uint32_t>, bool>> omitted{};
    // the timestamp queries the command buffer samples: the device's counter sample buffer it holds until it
    // completes, and where each sample taken is with the queries it is for
    WMT::Reference<WMT::CounterSampleBuffer> samples{};
    std::vector<std::pair<uint64_t, std::vector<std::pair<Com<MTLD3D12QueryHeap>, uint32_t>>>> sampled{};
    // the resolves of timestamps into readback buffers, which the CPU does when the command buffer completes
    struct Resolve {
      Com<MTLD3D12QueryHeap> heap;
      uint32_t first, count;
      Com<ID3D12Resource> readback;
      void *to;
      // how many of the command buffer's samples were taken before it: it reads its queries as they were then
      size_t after;
    };
    std::vector<Resolve> resolves{};
    RecordedLists recorded;
    TileMapping mapping;
    // MULLION_D3D12_GPU_ERRORS: the passes with indirect commands and where their resolvers keep their largest numbers
    std::vector<std::pair<std::string, const RenderEncoderData::Most *>> most{};
    // how many encoders of each kind it has, and whether it presents: what a report of one that does not complete says
    std::array<uint16_t, kEncoderTypes> encoders{};
    // Metal 3: the buffer signals its slot's event after its work; and whether what the completion thread
    // reads of it needs Metal to have completed it, not only the GPU its work (a dumped frame reads its status)
    bool signals = false, settles = false;
    diag::DebugGroups groups{};
    std::array<uint32_t, WMTMetal4AccelerationStructure + 1> physical{};
    struct StatPass {
      uint32_t first, last;
      std::string label;
      std::string detail;
    };
    uint32_t stat_samples = 0;
    std::vector<StatPass> stat_passes{};
    std::vector<PatchScratchBlock *> patch_blocks{};
  };

  static bool
  GpuStatsEnabled() {
    static const bool enabled = env::getEnvVar("MULLION_GPU_STATS") == "1";
    return enabled;
  }
  struct GpuStatsWindow {
    std::chrono::steady_clock::time_point window_start = std::chrono::steady_clock::now();
    std::chrono::steady_clock::time_point next_sample = std::chrono::steady_clock::now();
    uint64_t presents = 0, cmdbufs = 0, sampled_cmdbufs = 0;
    uint64_t enc_render = 0, enc_compute = 0, enc_blit = 0, enc_clear = 0;
    double gpu_ms_total = 0.0;
    std::unordered_map<std::string, std::pair<uint32_t, double>> passes;
    std::string trace_sample;
    uint32_t trace_passes = 0;
  } gpu_stats_;

  struct ProfileBuffer {
    uint32_t samples = 0;
    uint64_t committed = 0, cpu_begin = 0, gpu_begin = 0;
    struct Pass {
      const EncoderData *pass;
      uint64_t id;
      EncoderType type;
      uint32_t first, count, last;
      uint64_t encoding;
      std::string event;
    };
    std::vector<Pass> passes;
  };
  struct ProfileQueue {
    static inline std::atomic_uint64_t queues{0};
    uint64_t id = ++queues;
    std::array<ProfileBuffer, kCommandQueueSize> buffers;
  };
  std::unique_ptr<ProfileQueue> profile_ = diag::profile ? std::make_unique<ProfileQueue>() : nullptr;
  // the path of the queue's open events, which only its held work changes and reads (BeginEvent)
  std::string queue_events_;

  SubmissionRing<InflightCommandBuffer, kCommandQueueSize> submissions_;
  // Outlast includes the slot the producer has reserved but not yet published.
  std::atomic_uint64_t reserved_{0};

  uint64_t
  InFlight() const {
    auto completed = submissions_.retired.signaledValue();
    return reserved_.load() - completed;
  }
  mullion::thread inflight_cmdbuf_wait_thread_;

  // a command buffer that does not complete stops the queue with no error from Metal: a thread reports the one the
  // completion thread has waited on for StuckTime(), with what Metal says of it and what is in it. a warning: one
  // list of very many draws takes as long
  static std::chrono::milliseconds
  StuckTime() {
    // MULLION_TRACE_GPU reports a command buffer sooner: after MULLION_TRACE_GPU_HANG_MS, 2 s unless it says
    static const auto time = [] {
      if (!trace::On(trace::Gpu))
        return std::chrono::milliseconds(10'000);
      auto given = env::getEnvVar("MULLION_TRACE_GPU_HANG_MS");
      return std::chrono::milliseconds(given.empty() ? 2000 : std::max(1, std::atoi(given.c_str())));
    }();
    return time;
  }
  mullion::mutex watch_mutex_;
  mullion::condition_variable watch_changed_;
  uint64_t watched_seq_ = 0;
  std::chrono::steady_clock::time_point watch_deadline_;
  bool watch_stop_ = false;
  mullion::thread watch_thread_;

  void
  Watch() {
    env::setThreadName("mullion-cmdbuf-watch-thread");
    std::unique_lock<mullion::mutex> lock(watch_mutex_);
    while (!watch_stop_) {
      auto seq = watched_seq_;
      // a replacement buffer's deadline can only be later, so only shutdown needs to wake us
      auto delay = seq ? std::chrono::ceil<std::chrono::milliseconds>(watch_deadline_ - std::chrono::steady_clock::now())
                       : StuckTime();
      if (delay.count() > 0) {
        watch_changed_.wait_for(lock, delay);
        continue;
      }
      watched_seq_ = 0;
      auto &inflight = submissions_[seq];
      std::string encoders;
      for (auto count : inflight.encoders)
        encoders += std::to_string(count) + " ";
      WARN("command buffer ", seq, " of queue ", this, " has not completed for ", StuckTime().count(),
          " ms; Metal's status of it is ", uint64_t(inflight.cmdbuf.status()), " (2 committed, 3 scheduled); encoders by kind: ",
          encoders, inflight.latency ? "and a present" : "");
      FLIGHT_IN(Gpu, "queue %p: command buffer %llu has not completed in %lld ms, status %llu", this, seq,
             int64_t(StuckTime().count()), uint64_t(inflight.cmdbuf.status()));
      WMTFlightDump("a stuck command buffer");
    }
  }

  // the command buffer the completion thread waits on, 0 for none
  void
  Watched(uint64_t seq) {
    std::lock_guard<mullion::mutex> lock(watch_mutex_);
    watched_seq_ = seq;
    if (seq)
      watch_deadline_ = std::chrono::steady_clock::now() + StuckTime();
  }

  mullion::mutex mutex_commit_;

  void
  CommandBufferWaitingThread() {
    env::setThreadName("mullion-cmdbuf-waiting-thread");
    SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_TIME_CRITICAL);
    qos::Render();

    uint64_t internal_seq = 1;
    for (;;) {
      wait_while(inflight_cmdbuf_seq_, internal_seq, std::memory_order_acquire);
      if (inflight_cmdbuf_stop_.load() == internal_seq)
        break;
      auto pool = WMT::MakeAutoreleasePool();
      auto &inflight = submissions_[internal_seq];

      for (auto *gate = inflight.gate.get(); gate; gate = gate->before.get())
        gate->Retire();
      // cancelled or never allocated: both backends report status zero for a null buffer
      if (inflight.cmdbuf.status() < WMTCommandBufferStatusCommitted) {
        if (inflight.latency)
          inflight.latency->release();
        ReleasePatchBlocks(inflight.patch_blocks);
        inflight = {};
        retired_->Reach(internal_seq);
        submissions_.retired.advance();
        internal_seq++;
        continue;
      }
      Trace("waits for command buffer ", internal_seq);
      Watched(internal_seq);
      // Metal 4: the queue's event says the work is done, where a Signal had it signaled; the buffer's feedback comes
      // some 3 us later, and is what a buffer with no Signal after it yet is waited for by, and what reads it now: the
      // profile, for its GPU times, and a dumped frame, for its status
      // Metal 3: the slot's event likewise, unless what is read now needs Metal to have completed the buffer: the
      // profile's GPU times, its counter samples (resolveCounterRange), or a dumped frame's status
      if constexpr (Metal4)
        profile_ || GpuStatsEnabled() || inflight.settles ||
                completion_->signaled.load(std::memory_order_acquire) < internal_seq
            ? inflight.cmdbuf.waitUntilCompleted()
            : inflight.cmdbuf.waitForGPU();
      else if (inflight.cmdbuf.status() <= WMTCommandBufferStatusScheduled) {
        if (profile_ || GpuStatsEnabled() || !inflight.signals || inflight.samples || inflight.settles)
          inflight.cmdbuf.waitUntilCompleted();
        else
          inflight.cmdbuf.waitUntilSignaled(slot_events_[internal_seq % kCommandQueueSize], internal_seq);
      }
      auto completed = profile_ ? diag::Now() : 0;
      Watched(0);
      Trace("command buffer ", internal_seq, " completed");
      device_->CheckAtomicLocks();
      if (inflight.target_clears && inflight.target_clears.signaledValue() == UINT64_MAX)
        device_->LoseDevice();
      if (record_totals_)
        CompareGPURecords(inflight.records, record_totals_);
      // GetDeviceRemovedReason must not consume the feedback count between observing a pending buffer and listing it.
      WMTCommandBufferStatus status;
      {
        std::lock_guard lock(feedback_mutex_);
        status = inflight.cmdbuf.status();
        if (status <= WMTCommandBufferStatusScheduled)
          unsettled_.emplace_back(inflight.cmdbuf, internal_seq);
      }
      FLIGHT_HEAVY(Gpu, "queue %p: command buffer %llu completes, status %llu", this, internal_seq, uint64_t(status));
      if (status == WMTCommandBufferStatusError) {
        // the first says why; Metal fails what follows a fault of the process's too. MULLION_TRACE_GPU has them all:
        // one Metal calls an innocent victim of a GPU recovery leaves the one at fault to another command buffer
        bool first = SUCCEEDED(device_->RemovedReason());
        if (first || trace::On(trace::Gpu)) {
          auto report = [&](const std::string &line) {
            if (first)
              ERR(line);
            else
              TRACE_IN(Gpu, line);
          };
          report(str::format(first ? "Device error: " : "", "queue ", this, ", command buffer ", internal_seq,
                             first ? ": " : " fails too: ", inflight.cmdbuf.error().description().getUTF8String()));
          for (auto &[label, most] : inflight.most)
            report(str::format("indirect commands of ", label, ": ", most->words[5], " commands of at most ",
                               most->call->max_count, most->call->max_count_buffer ? " with a count buffer" : "",
                               ", arguments at ", (void *)most->call->argument_buffer, "; the most instances ",
                               most->words[0], ", vertices or indices ", most->words[1], ", start ", most->words[2],
                               ", base vertex ", most->words[3], ", start instance ", most->words[4]));
        }
        device_->LoseDevice();
      }

      const bool has_stat_samples = !inflight.stat_passes.empty() && inflight.stat_samples > 0;
      std::vector<uint64_t> clock((profile_ && profile_->buffers[internal_seq % kCommandQueueSize].samples) || has_stat_samples
                                      ? device_->timestamp_samples.limit
                                      : inflight.sampled.size(),
                                  (profile_ || has_stat_samples) ? ~uint64_t(0) : 0);
      if (inflight.samples) {
        inflight.samples.resolveCounterRange(0, clock.size(), clock.data(), clock.size() * sizeof(uint64_t));
        device_->timestamp_samples.Return(std::move(inflight.samples));
      }
      if (GpuStatsEnabled() && !profile_) {
        gpu_stats_.cmdbufs++;
        if (inflight.encoders[size_t(EncoderType::Present)])
          gpu_stats_.presents++;
        gpu_stats_.enc_render += inflight.encoders[size_t(EncoderType::Render)];
        gpu_stats_.enc_compute += inflight.encoders[size_t(EncoderType::Compute)] +
                                  inflight.encoders[size_t(EncoderType::ComputeParts)];
        gpu_stats_.enc_blit += inflight.encoders[size_t(EncoderType::Blit)];
        gpu_stats_.enc_clear += inflight.encoders[size_t(EncoderType::Clear)];
        double gs = inflight.cmdbuf.gpuStartTime(), ge = inflight.cmdbuf.gpuEndTime();
        if (ge > gs && gs > 0.0)
          gpu_stats_.gpu_ms_total += (ge - gs) / 1e6;
        if (has_stat_samples) {
          gpu_stats_.sampled_cmdbufs++;
          const bool capture_trace = inflight.stat_passes.size() > gpu_stats_.trace_passes;
          std::string trace;
          uint32_t valid_trace = 0;
          if (capture_trace)
            trace = str::format("[FRAME_TRACE passes=", inflight.stat_passes.size(), "]");
          for (const auto &sp : inflight.stat_passes) {
            if (sp.first < clock.size() && sp.last < clock.size() &&
                clock[sp.first] != ~uint64_t(0) && clock[sp.last] != ~uint64_t(0) &&
                clock[sp.last] >= clock[sp.first]) {
              double ms = double(Rescale(clock[sp.last] - clock[sp.first], kGPUTimestampFrequency, timestamp_frequency_)) / 1e6;
              auto &agg = gpu_stats_.passes[sp.label];
              agg.first++;
              agg.second += ms;
              if (capture_trace && valid_trace < 48) {
                trace += str::format("\n  #", valid_trace + 1, " ", sp.label, sp.detail, ": ",
                                     std::fixed, std::setprecision(2), ms, "ms");
                valid_trace++;
              }
            }
          }
          if (capture_trace && valid_trace > 0) {
            gpu_stats_.trace_passes = uint32_t(inflight.stat_passes.size());
            gpu_stats_.trace_sample = std::move(trace);
          }
        }
        auto now = std::chrono::steady_clock::now();
        double elapsed = std::chrono::duration<double>(now - gpu_stats_.window_start).count();
        if (elapsed >= 5.0) {
          double fps = gpu_stats_.presents / elapsed;
          double ms_per_frame = gpu_stats_.presents ? gpu_stats_.gpu_ms_total / gpu_stats_.presents : 0.0;
          auto &rs = device_->resource_stats;
          uint64_t alloc_mb = device_->GetMTLDevice().currentAllocatedSize() >> 20;
          uint64_t budget_mb = memory::Budget(device_->GetMTLDevice()) >> 20;
          WARN(str::format(
              "[GPU_STATS ", Metal4 ? "MTL4 " : "MTL3 ", std::fixed, std::setprecision(1), elapsed, "s] fps=", fps,
              " presents=", gpu_stats_.presents, " cmdbufs=", gpu_stats_.cmdbufs,
              " gpu_ms/frame=", ms_per_frame,
              " enc(R/C/B/Clr)=", gpu_stats_.enc_render, "/", gpu_stats_.enc_compute, "/",
              gpu_stats_.enc_blit, "/", gpu_stats_.enc_clear
          ));
          auto bp = device_->BufferPoolStats();
          std::string bp_suffix = bp.slabs_created
              ? str::format(
                    " bufpool=", bp.slab_count, "(", (bp.active_bytes >> 20), "/", (bp.reserved_bytes >> 20),
                    "MB,hits=", bp.alloc_hits, ",merges=", bp.coalesce_merges, ",frag=",
                    std::fixed, std::setprecision(1), bp.fragmentation_ratio() * 100.0, "%)"
                )
              : std::string();
          WARN(str::format(
              "[MEM_STATS] alloc=", alloc_mb, "MB budget=", budget_mb, "MB",
              " tex=", rs.committed_textures.load(), "(", (rs.committed_texture_bytes.load() >> 20), "MB)",
              " buf=", rs.committed_buffers.load(), "(", (rs.committed_buffer_bytes.load() >> 20), "MB)",
              " heap=", rs.heaps.load(), "(", (rs.heap_bytes.load() >> 20), "MB)",
              " evicted=", rs.evicted_objects.load(), "(", (rs.evicted_bytes.load() >> 20), "MB)",
              " evict_calls=", rs.evict_calls.load(), " make_res=", rs.make_resident_calls.load(),
              bp_suffix
          ));
          if (!gpu_stats_.passes.empty()) {
            std::vector<std::pair<std::string, std::pair<uint32_t, double>>> ranked(
                gpu_stats_.passes.begin(), gpu_stats_.passes.end());
            std::sort(ranked.begin(), ranked.end(), [](const auto &a, const auto &b) {
              return a.second.second > b.second.second;
            });
            size_t top_n = std::min<size_t>(ranked.size(), 10);
            std::string summary = str::format("[TOP_PASSES sampled_cb=", gpu_stats_.sampled_cmdbufs, "]");
            for (size_t i = 0; i < top_n; i++) {
              double avg = ranked[i].second.second / std::max(ranked[i].second.first, 1u);
              summary += str::format("\n  ", i + 1, ". ", ranked[i].first, ": total=",
                                     std::fixed, std::setprecision(2), ranked[i].second.second,
                                     "ms avg=", avg, "ms (n=", ranked[i].second.first, ")");
            }
            WARN(summary);
          }
          if (!gpu_stats_.trace_sample.empty())
            WARN(gpu_stats_.trace_sample);
          gpu_stats_.window_start = now;
          gpu_stats_.presents = gpu_stats_.cmdbufs = gpu_stats_.sampled_cmdbufs = 0;
          gpu_stats_.enc_render = gpu_stats_.enc_compute = gpu_stats_.enc_blit = gpu_stats_.enc_clear = 0;
          gpu_stats_.gpu_ms_total = 0.0;
          gpu_stats_.passes.clear();
          gpu_stats_.trace_sample.clear();
          gpu_stats_.trace_passes = 0;
        }
      }
      if (profile_) {
        auto &buffer = profile_->buffers[internal_seq % kCommandQueueSize];
        uint64_t cpu_end, gpu_end;
        device_->GetMTLDevice().sampleTimestamps(cpu_end, gpu_end);
        auto lines = diag::Line("cmdbuf", profile_->id, internal_seq, buffer.committed, completed,
                                inflight.cmdbuf.gpuStartTime(), inflight.cmdbuf.gpuEndTime());
        lines += diag::Line("calibration", profile_->id, internal_seq, buffer.cpu_begin, buffer.gpu_begin, cpu_end, gpu_end);
        for (auto &pass : buffer.passes) {
          const char *kind = pass.type == EncoderType::Clear     ? "Clear"
                             : pass.type == EncoderType::Render  ? "Render"
                             : pass.type == EncoderType::Blit    ? "Blit"
                             : pass.type == EncoderType::Compute || pass.type == EncoderType::ComputeParts ? "Compute"
                             : pass.type == EncoderType::Resolve ? "Resolve"
                                                                 : "AccelerationStructure";
          std::string runs;
          auto name = [&](uint64_t pipeline) {
            auto label = device_->PassName(pass.pass, false, pipeline);
            return label.empty() ? str::format(kind, ':', pipeline) : label;
          };
          if (pass.type == EncoderType::Render)
            runs = diag::PipelineRuns(static_cast<const RenderEncoderData *>(pass.pass)->cmd_head, name);
          else if (pass.type == EncoderType::Compute)
            runs = diag::PipelineRuns(static_cast<const ComputeEncoderData *>(pass.pass)->cmd_head, name);
          else if (pass.type == EncoderType::ComputeParts) {
            // one dispatch, which the queue cuts in parts: its pipeline, the fewest parts it takes and its groups
            auto data = static_cast<const ComputePartsEncoderData *>(pass.pass);
            auto size = data->indirect ? WMTSize{data->indirect->ThreadGroupCountX, data->indirect->ThreadGroupCountY,
                                                 data->indirect->ThreadGroupCountZ}
                                       : data->size;
            uint64_t groups = size.width * size.height * size.depth;
            runs = str::format(name(reinterpret_cast<const wmtcmd_compute_setpso *>(data->cmd_head.next.ptr)->pso), '*',
                               (groups + data->at_once - 1) / data->at_once, '*', groups, "*0");
          }
          auto line = diag::Line("pass", profile_->id, internal_seq, pass.id, kind, pass.encoding, runs);
          line.pop_back();
          // the profile's clock is nanoseconds, the queries' the queue's frequency
          for (uint32_t i = 0; i < pass.count; i++) {
            auto time = pass.first == ~0u ? ~uint64_t(0) : clock[i + 1 == pass.count ? pass.last : pass.first + i];
            line += str::format('\t', diag::TimestampSamples::Nanoseconds(time, timestamp_frequency_));
          }
          lines += line + '\n';
          if (!pass.event.empty())
            lines += diag::Line("event", profile_->id, internal_seq, pass.id, pass.event);
          // the attachments of a render or clear pass, as D3D11's profile has them, and how each is loaded and stored
          if (pass.type == EncoderType::Render || pass.type == EncoderType::Clear) {
            auto data = static_cast<const RenderEncoderData *>(pass.pass);
            auto target = [&](const char *binding, unsigned slot, WMT::Texture texture, unsigned level, unsigned slice,
                              WMTLoadAction load, WMTStoreAction store) {
              if (texture)
                lines += diag::Line("target", profile_->id, internal_seq, pass.id, binding, slot, texture.handle,
                                    texture.width(), texture.height(), uint64_t(texture.pixelFormat()), level, slice,
                                    texture.arrayLength(), uint32_t(load), uint32_t(store));
            };
            for (unsigned i = 0; i < data->colors.size(); i++) {
              auto &color = data->colors[i];
              target("color", i, color.attachment.texture(), color.level, color.slice, color.load_action,
                     color.store_action);
            }
            target("depth", 0, data->depth.attachment.texture(), data->depth.level, data->depth.slice,
                   data->depth.load_action, data->depth.store_action);
            target("stencil", 0, data->stencil.attachment.texture(), data->stencil.level, data->stencil.slice,
                   data->stencil.load_action, data->stencil.store_action);
          }
        }
        diag::Write(lines);
        buffer = {};
      }
      // samples and resolves in the order the lists had them: a query sampled again after a resolve is another value
      size_t read = 0;
      auto sample = [&](size_t until) {
        for (; read < until; read++)
          for (auto &[heap, query] : inflight.sampled[read].second)
            heap->timestamps[query] = clock[inflight.sampled[read].first];
      };
      for (auto &resolve : inflight.resolves) {
        sample(resolve.after);
        memcpy(resolve.to, &resolve.heap->timestamps[resolve.first], resolve.count * sizeof(uint64_t));
      }
      sample(inflight.sampled.size());
      uint32_t omitted[2] = {};
      if (status != WMTCommandBufferStatusError)
        for (auto &[buffer, words, scratch] : inflight.omitted)
          for (auto word : words)
            omitted[scratch] = std::max(omitted[scratch], word);
      if (omitted[0])
        WARN("Omitted indirect mesh draw (GS) because of too many object threadgroups (", omitted[0], ")");
      if (omitted[1]) {
        for (auto budget = device_->so_scratch_budget.load();
             omitted[1] > budget && !device_->so_scratch_budget.compare_exchange_weak(budget, omitted[1]);) {
        }
        ERR("Stream output from an indirect command needed ", omitted[1], " bytes of scratch, more than it had: the "
            "command was not run, and lists recorded from now on have that much");
      }
      if (inflight.completed)
        inflight.completed();
      if (inflight.latency)
        inflight.latency->release();

      ReleasePatchBlocks(inflight.patch_blocks);
      inflight = {};
      // what feedback has come of the command buffers before, without waiting for more: this one's completion is not
      // held behind it. what is still to come is read at the next one, or by GetDeviceRemovedReason, which waits for
      // it only when the queue's counts say a buffer failed. before the fences: a command buffer keeps what it
      // used until it is settled, and an application
      // that sees its fence reached takes what it released before as given back (d3d12_copy_memory)
      SettleFeedback(false);
      retired_->Reach(internal_seq);

      submissions_.retired.advance();

      internal_seq++;
    }
  };

  struct CommittingScope {
    MTLD3D12CommandQueueImpl *queue;
    std::unique_lock<mullion::mutex> lock;
    InflightCommandBuffer *inflight;
    WMT::Reference<WMT::Object> pool;

    CommittingScope(MTLD3D12CommandQueueImpl *queue, std::unique_lock<mullion::mutex> lock) :
        queue(queue),
        lock(std::move(lock)) {
      Start();
    };

    // a slot is the scope's from here to its retirement: it is waited for and counted under the lock, so two
    // submitters never pass one free slot, and counted before the completion thread hears of it. `encoded` is a
    // command buffer encoded by a worker, with alias ordering already applied
    void
    Start(WMT::Reference<MetalCommandBuffer> encoded = {}) {
      auto seq = queue->inflight_cmdbuf_seq_.load(std::memory_order_relaxed);
      queue->submissions_.waitForSlot(seq);
      queue->reserved_.store(seq);
      inflight = &queue->submissions_[seq];
      pool = WMT::MakeAutoreleasePool();
      const bool needs_alias_ordering = Metal4 && !encoded && queue->order_aliases_;
      inflight->cmdbuf = encoded ? std::move(encoded) : queue->submit_.Begin(seq);
      if constexpr (Metal4) {
        if (!inflight->cmdbuf)
          queue->device_->LoseDevice();
        else if (needs_alias_ordering)
          inflight->cmdbuf.orderAliases();
      }
      if (queue->profile_) {
        auto &buffer = queue->profile_->buffers[seq % kCommandQueueSize];
        queue->device_->GetMTLDevice().sampleTimestamps(buffer.cpu_begin, buffer.gpu_begin);
      }
    };

    bool
    PrepareTargets(uint64_t version) {
      if (!inflight->cmdbuf) {
        if constexpr (!Metal4)
          queue->device_->LoseDevice(E_OUTOFMEMORY);
        return false;
      }
      if (version <= queue->targets_ready_.load(std::memory_order_relaxed))
        return true;
      try {
        auto [event, value] = queue->device_->ClearTargets(version);
        if (value) {
          inflight->target_clears = event;
          inflight->cmdbuf.encodeWaitForEvent(event, value);
        }
        queue->targets_ready_.store(version, std::memory_order_relaxed);
        return true;
      } catch (const std::bad_alloc &) {
        queue->device_->LoseDevice(E_OUTOFMEMORY);
        return false;
      }
    }

    void
    CommitBuffer(MetalCommandBuffer ended) {
      if constexpr (!Metal4)
        if ((++queue->ends_since_signal_ == queue->ends_between_signals_ || inflight->latency)) {
          // last, after all the buffer's work; the slot is the sequence number's until it retires
          auto seq = queue->inflight_cmdbuf_seq_.load(std::memory_order_relaxed);
          ended.encodeSignalEvent(queue->slot_events_[seq % kCommandQueueSize], seq);
          inflight->signals = true;
        }
      if (diag::events)
        inflight->groups.Enter(ended, {});
      if (diag::trace_encoders) {
        auto &counts = inflight->physical;
        uint32_t render = counts[WMTMetal4Render], compute = counts[WMTMetal4Compute], blit = counts[WMTMetal4Blit];
        if constexpr (Metal4) {
          auto feedback = ended.feedback();
          render = feedback.render_passes;
          compute = feedback.compute_passes;
          blit = 0;
        }
        Logger::info(
            str::format(
                "D3D12 encoders Metal", Metal4 ? 4 : 3, ": render=", render, " compute=", compute, " blit=", blit
            )
        );
      }
      inflight->gate->Commit(
          ended,
          queue->profile_ ? &queue->profile_->buffers[queue->inflight_cmdbuf_seq_.load() % kCommandQueueSize].committed
                          : nullptr,
          inflight->mapping
      );
      FLIGHT_HEAVY(Gpu, "queue %p: command buffer %llu is %#llx", queue, queue->inflight_cmdbuf_seq_.load(), ended.handle);
      if (!inflight->resolves.empty())
        queue->readback_seq_ = queue->inflight_cmdbuf_seq_.load(std::memory_order_relaxed);
    }

    WMT::Reference<MetalCommandBuffer>
    End() {
      // a failed allocation still owns a slot and its lists until the preceding buffers have retired
      auto ended = inflight->cmdbuf;
      inflight->gate = queue->gate_;
      if (ended)
        CommitBuffer(ended);
      inflight = nullptr;
      queue->waited_ = false;
      queue->inflight_cmdbuf_seq_.fetch_add(1, std::memory_order_release);
      queue->inflight_cmdbuf_seq_.notify_one();
      pool = nullptr;
      return ended;
    }

    // what follows sees memory the work so far reached through aliased addresses (a reserved buffer's tiles and a
    // resource placed over the same heap memory): Metal 4 begins the next encoder with a barrier of resource-alias
    // visibility, Metal 3 ends the command buffer and starts the next behind a GPU wait on an MTLSharedEvent it
    // signals; neither waits on the CPU (d3d12_sparse_remap, d3d12_alias_submissions)
    void
    OrderAliases() {
      if constexpr (Metal4) {
        inflight->cmdbuf.orderAliases(true);
        // and again at each command buffer after it, until a pass has taken it: one that ends first, or that is only a
        // queue's wait, has no encoder to begin with the barrier
        queue->order_aliases_ = true;
      } else {
        auto value = ++queue->alias_value_;
        inflight->cmdbuf.encodeSignalEvent(queue->alias_event_, value);
        End();
        Start();
        inflight->cmdbuf.encodeWaitForEvent(queue->alias_event_, value);
      }
    }

    // ends the command buffer and waits for it, past the fence a Wait before it names: what the work so far leaves
    // in memory is then there. false when the queue ended behind that Wait
    bool
    Settle() {
      auto ended = End();
      if (!ended)
        return false;
      wait_while(queue->gate_->closed, true);
      if (ended.status() < WMTCommandBufferStatusCommitted)
        return false;
      ended.waitUntilCompleted();
      return true;
    }

    ~CommittingScope() {
      if (inflight)
        End();
    }
  };

  CommittingScope
  StartCommitting() {
    return CommittingScope(this, std::unique_lock(mutex_commit_));
  }

public:
  ULONG STDMETHODCALLTYPE
  Release() override {
    auto refs = --m_refCount;
    if (!refs) {
      // a queued Present can release the queue's last reference on the thread its destructor joins
      if (held_thread_id_ == GetCurrentThreadId())
        mullion::thread([this] { ReleasePrivate(); }).detach();
      else
        ReleasePrivate();
    }
    return refs;
  }

  MTLD3D12CommandQueueImpl(MTLD3D12Device *pDevice) :
      MTLD3D12Pageable<MTLD3D12CommandQueue, IMTLSwapChainFactory>(pDevice),
      inflight_cmdbuf_wait_thread_([this]() { this->CommandBufferWaitingThread(); }),
      watch_thread_([this] { Watch(); }) {}

  ~MTLD3D12CommandQueueImpl() {
    {
      std::lock_guard<mullion::mutex> lock(queues_mutex_);
      std::erase(queues_, this);
    }
    if (held_thread_.joinable()) {
      {
        std::unique_lock<mullion::mutex> lock(held_mutex_);
        // the lists given before are committed, unless the queue waits for a fence
        held_changed_.wait(lock, [&] { return held_.empty() || gate_->closed; });
        held_stop_ = true;
        held_changed_.notify_all();
        // a wait the queue will never see the end of
        gate_->Open(true);
      }
      held_thread_.join();
    }
    // the held work's encoding has ended with it
    {
      std::lock_guard<mullion::mutex> lock(encode_mutex_);
      encode_stop_ = true;
      encode_changed_.notify_all();
    }
    for (auto &thread : encode_threads_)
      thread.join();
    std::lock_guard<mullion::mutex> lock(mutex_commit_);
    // the marker first: the completion thread reads it as soon as the sequence moves
    inflight_cmdbuf_stop_.store(inflight_cmdbuf_seq_.load());
    inflight_cmdbuf_seq_.fetch_add(1);
    inflight_cmdbuf_seq_.notify_one();
    inflight_cmdbuf_wait_thread_.join();
    {
      std::lock_guard<mullion::mutex> watch(watch_mutex_);
      watch_stop_ = true;
      watch_changed_.notify_all();
    }
    watch_thread_.join();
    {
      std::lock_guard<mullion::mutex> plock(patch_pool_mutex_);
      for (auto *blk : patch_all_blocks_) {
        if (blk->buffer)
          device_->UnregisterResidency(blk->buffer);
        delete blk;
      }
      patch_all_blocks_.clear();
      patch_free_blocks_.clear();
    }
    if (record_totals_) {
      ReportGPURecords(record_totals_);
      device_->ReportPipelineTotals();
    }
  }

  HRESULT
  Initialize(const D3D12_COMMAND_QUEUE_DESC *pDesc) {
    if (diag::errors)
      record_totals_ = CreateGPURecordTotals();
    // TODO: validate and normalize
    desc_ = *pDesc;
    desc_.NodeMask = 1; // typically 1 GPU only

    auto metal_device = device_->GetMTLDevice();
    fence_ = metal_device.newFence();
    if (!fence_)
      return E_FAIL;
    if constexpr (Metal4) {
      completion_ = std::make_shared<Completion>();
      completion_->event = metal_device.newSharedEvent();
      if (!completion_->event)
        return E_OUTOFMEMORY;
      submit_.Create(
          metal_device, fence_, completion_->event,
          {kCustomBufferArgumentIndex0 + 1, D3D12_COMMONSHADER_INPUT_RESOURCE_SLOT_COUNT,
           D3D12_COMMONSHADER_SAMPLER_SLOT_COUNT, WMTMetal4SharedRaster}
      );
      completion_->queue = submit_.queue;
      timestamp_frequency_ = MTLDevice_queryTimestampFrequency(metal_device);
    } else {
      // the submission slots and the buffers encoded ahead of them by the workers
      submit_.Create(metal_device, kCommandQueueSize + kMaxEncodeThreads);
      alias_event_ = metal_device.newSharedEvent();
      if (!alias_event_)
        return E_OUTOFMEMORY;
      for (auto &event : slot_events_)
          if (!(event = metal_device.newSharedEvent()))
            return E_OUTOFMEMORY;
    }
    if (!submit_.queue)
      return FAIL(E_FAIL);
    submit_.SetDeviceResidency(device_->GetGlobalResidencySet());
    gate_->device = device_;

    for (auto &fence : group_fences_)
      if (!(fence = metal_device.newFence()))
        return E_FAIL;
    // the work before the first present is frame 0, as Present numbers the work after it
    capture_.frame(metal_device, 0);
    if (profile_) {
      UINT64 cpu, gpu;
      GetClockCalibration(&gpu, &cpu);
      diag::Write(diag::Line("clock", diag::Nanoseconds(cpu), Rescale(gpu, kGPUTimestampFrequency, timestamp_frequency_)));
    }

    std::lock_guard<mullion::mutex> lock(queues_mutex_);
    queues_.push_back(this);
    return S_OK;
  }

  HRESULT
  STDMETHODCALLTYPE
  QueryInterface(REFIID riid, void **ppvObject) {
    if (ppvObject == nullptr)
      return FAIL(E_POINTER);

    *ppvObject = nullptr;

    if (riid == __uuidof(IUnknown) || riid == __uuidof(ID3D12Object) || riid == __uuidof(ID3D12DeviceChild) ||
        riid == __uuidof(ID3D12Pageable) || riid == __uuidof(ID3D12CommandQueue)) {
      *ppvObject = ref(this);
      return S_OK;
    }

    if (riid == __uuidof(IMTLSwapChainFactory)) {
      *ppvObject = ref_and_cast<IMTLSwapChainFactory>(this);
      return S_OK;
    }

    if (riid == __uuidof(ID3D10Device) || riid == __uuidof(ID3D10Device1))
      return E_NOINTERFACE;

    if (riid == __uuidof(ID3D11Device) || riid == __uuidof(ID3D11Device1) || riid == __uuidof(ID3D11Device2) ||
        riid == __uuidof(ID3D11Device3) || riid == __uuidof(ID3D11Device4) || riid == __uuidof(ID3D11Device5))
      return E_NOINTERFACE;

    if (riid == kD3D12CommandQueueDownlevelUUID)
      return E_NOINTERFACE;

    if (logQueryInterfaceError(__uuidof(ID3D12CommandQueue), riid)) {
      WARN("D3D12CommandQueue: Unknown interface query ", str::format(riid));
    }

    return MTLD3D12Pageable::QueryInterface(riid, ppvObject);
  }

  void STDMETHODCALLTYPE UpdateTileMappings(
      ID3D12Resource *resource, UINT region_count, const D3D12_TILED_RESOURCE_COORDINATE *region_start_coordinates,
      const D3D12_TILE_REGION_SIZE *region_sizes, ID3D12Heap *heap, UINT range_count,
      const D3D12_TILE_RANGE_FLAGS *range_flags, const UINT *heap_range_offsets, const UINT *range_tile_counts,
      D3D12_TILE_MAPPING_FLAGS flags
  ) {
    if (trace::On(trace::Resource)) {
      // where the regions start, and their sizes in tiles: up to 8 of them, every one with heavy
      std::string regions;
      for (UINT region = 0; region < region_count && (region < 8 || trace::Heavy(trace::Resource)); region++)
        regions += str::format(region ? ", " : " (", region_start_coordinates ? region_start_coordinates[region].X : 0u,
                               ",", region_start_coordinates ? region_start_coordinates[region].Y : 0u, ",",
                               region_start_coordinates ? region_start_coordinates[region].Z : 0u, " subresource ",
                               region_start_coordinates ? region_start_coordinates[region].Subresource : 0u, ": ",
                               region_sizes ? region_sizes[region].NumTiles : 0u, " tiles");
      std::string ranges;
      for (UINT range = 0; range < range_count && range < 8; range++)
        ranges += str::format(range ? ", " : " (", "flags ", range_flags ? uint32_t(range_flags[range]) : 0u,
                              " heap tile ", heap_range_offsets ? heap_range_offsets[range] : 0u, ": ",
                              range_tile_counts ? range_tile_counts[range] : 0u, " tiles");
      TRACE_IN(Resource, "queue ", this, ": UpdateTileMappings of ", resource, ", ", region_count, " regions",
               regions.empty() ? "" : regions + (region_count > 8 && !trace::Heavy(trace::Resource) ? ", ...)" : ")"),
               ", ", range_count, " ranges", ranges.empty() ? "" : ranges + (range_count > 8 ? ", ...)" : ")"),
               ", heap ", heap, ", flags ", uint32_t(flags));
    }
    if (trace::Heavy(trace::Resource))
      for (UINT range = 0; range < range_count; range++)
        TRACE_IN(Resource, "  range ", range, ": flags ", range_flags ? uint32_t(range_flags[range]) : 0u, ", heap tile ",
                 heap_range_offsets ? heap_range_offsets[range] : 0u, ", tiles ",
                 range_tile_counts ? range_tile_counts[range] : 0u);
    // D3D12's regions and heap ranges are staged in exact order into the resource's virtual-texture page table
    // (last writer wins on overlaps), diffed against current partial residency, and emitted as coalesced Metal runs.
    Tiling tiling(resource);
    if (!tiling.total)
      return;
    auto *res = static_cast<MTLD3D12Resource *>(resource);
    auto *mtl_heap = static_cast<MTLD3D12Heap *>(heap);
    const uint64_t heap_id = mtl_heap ? mtl_heap->tile_heap_id : 0;
    D3D12_TILED_RESOURCE_COORDINATE coordinate{};
    D3D12_TILE_REGION_SIZE size{region_start_coordinates ? 1 : tiling.total};
    D3D12_TILE_RANGE_FLAGS range_flag = D3D12_TILE_RANGE_FLAG_NONE;
    UINT range_size = ~0u, range_offset = 0;
    auto session = res->tile_table.begin_update(tiling.total);
    for (UINT region = 0, region_tile = 0, range = 0, range_tile = 0; region < region_count && range < range_count;) {
      if (!range_tile) {
        range_flag = range_flags ? range_flags[range] : D3D12_TILE_RANGE_FLAG_NONE;
        // no counts: one range covers the regions, and several are a tile each
        range_size = range_tile_counts ? range_tile_counts[range] : range_count == 1 ? ~0u : 1;
        range_offset = heap_range_offsets ? heap_range_offsets[range] : 0;
        if (!range_size) {
          range++;
          continue;
        }
      }
      if (!region_tile) {
        coordinate = region_start_coordinates ? region_start_coordinates[region] : coordinate;
        size = region_sizes ? region_sizes[region] : size;
        if (!size.NumTiles) {
          region++;
          continue;
        }
      }
      if (!(range_flag & D3D12_TILE_RANGE_FLAG_SKIP)) {
        auto tile = tiling.index(coordinate, size, region_tile);
        const bool unmap = (range_flag & D3D12_TILE_RANGE_FLAG_NULL) || !heap_id;
        const UINT heap_tile = (range_flag & D3D12_TILE_RANGE_FLAG_REUSE_SINGLE_TILE) ? range_offset : range_offset + range_tile;
        session.set(tile, unmap ? 0 : heap_id, unmap ? 0 : heap_tile);
      }
      if (++range_tile == range_size)
        range++, range_tile = 0;
      if (++region_tile == size.NumTiles)
        region++, region_tile = 0;
    }
    auto diff = session.finish([&](uint32_t tile) -> TilePlacement {
      auto p = tiling.place(tile);
      return {uint32_t(p.origin.x), uint32_t(p.origin.y), uint32_t(p.origin.z), uint32_t(p.level), uint32_t(p.slice)};
    });
    if (trace::On(trace::Resource) && diff.tiles_elided)
      TRACE_IN(Resource, "queue ", this, ": UpdateTileMappings diff ", diff.tiles_changed, "/", diff.tiles_examined,
               " tiles (", diff.ops.size(), " ops, resident ", res->tile_table.resident_tiles(), "/",
               res->tile_table.total_tiles(), ")");
    // a texture with all its memory has nothing to map in Metal (MTLD3D12Resource::dense_tiles)
    if (diff.ops.empty() || res->dense_tiles)
      return;
    if (!tiling.texture && diff.any_mapped)
      device_->MarkSparseTilesMapped();
    if (mtl_heap)
      mtl_heap->PrepareTiles();
    std::vector<WMTSparseTextureMapping> operations;
    operations.reserve(diff.ops.size());
    for (const auto &op : diff.ops)
      operations.push_back({
          op.map ? WMTSparseMappingModeMap : WMTSparseMappingModeUnmap,
          {op.x, op.y, op.z},
          {op.width, 1, 1},
          op.level,
          op.slice,
          op.heap_tile,
      });
    auto settle = diff.needs_settle ? Settle(tiling, res) : Settlement{};
    Map(tiling, res, mtl_heap, std::move(operations), settle);
  };

  void STDMETHODCALLTYPE CopyTileMappings(
      ID3D12Resource *dst_resource, const D3D12_TILED_RESOURCE_COORDINATE *dst_region_start_coordinate,
      ID3D12Resource *src_resource, const D3D12_TILED_RESOURCE_COORDINATE *src_region_start_coordinate,
      const D3D12_TILE_REGION_SIZE *region_size, D3D12_TILE_MAPPING_FLAGS flags
  ) {
    TRACE_IN(Resource, "queue ", this, ": CopyTileMappings from ", src_resource, " to ", dst_resource, ", ",
             region_size ? region_size->NumTiles : 0u, " tiles, flags ", uint32_t(flags));
    if (!region_size || !region_size->NumTiles)
      return;
    Tiling source(src_resource), destination(dst_resource);
    if (source.texture != destination.texture) {
      ERR("CopyTileMappings: Metal copies mappings between buffers or between textures only");
      return;
    }
    if (!source.total || !destination.total)
      return;
    auto src = static_cast<MTLD3D12Resource *>(src_resource), dst = static_cast<MTLD3D12Resource *>(dst_resource);
    auto diff = TilePageTable::plan_copy(
        src->tile_table, source.total, dst->tile_table, destination.total, region_size->NumTiles,
        [&](uint32_t n) { return source.index(*src_region_start_coordinate, *region_size, n); },
        [&](uint32_t n) { return destination.index(*dst_region_start_coordinate, *region_size, n); },
        [&](uint32_t tile) -> TilePlacement {
          auto p = source.place(tile);
          return {uint32_t(p.origin.x), uint32_t(p.origin.y), uint32_t(p.origin.z), uint32_t(p.level), uint32_t(p.slice)};
        },
        [&](uint32_t tile) -> TilePlacement {
          auto p = destination.place(tile);
          return {uint32_t(p.origin.x), uint32_t(p.origin.y), uint32_t(p.origin.z), uint32_t(p.level), uint32_t(p.slice)};
        }
    );
    if (trace::On(trace::Resource) && diff.tiles_elided)
      TRACE_IN(Resource, "queue ", this, ": CopyTileMappings diff ", diff.tiles_changed, "/", diff.tiles_examined,
               " tiles (", diff.ops.size(), " ops, dst resident ", dst->tile_table.resident_tiles(), "/",
               dst->tile_table.total_tiles(), ")");
    // nor between textures of which either has all its memory: such a texture keeps its own
    if (diff.ops.empty() || src->dense_tiles || dst->dense_tiles)
      return;
    if (!source.texture && dst->tile_table.resident_tiles())
      device_->MarkSparseTilesMapped();
    std::vector<WMTSparseTextureMappingCopy> operations;
    if (source.texture) {
      operations.reserve(diff.ops.size());
      for (const auto &op : diff.ops)
        operations.push_back({
            {op.src_x, op.src_y, op.src_z},
            {op.width, 1, 1},
            op.src_level,
            op.src_slice,
            {op.dst_x, op.dst_y, op.dst_z},
            op.dst_level,
            op.dst_slice,
        });
    } else {
      for (const auto &op : diff.ops)
        for (uint32_t w = 0; w < op.width; w++)
          operations.push_back({{op.src_x + w, 0, 0}, {1, 1, 1}, 0, 0, {op.dst_x + w, 0, 0}, 0, 0});
    }
    auto settle = diff.any_unmapped || !source.texture ? Settle(destination, dst) : Settlement{};
    Map(destination, dst, src, std::move(operations), settle);
  };

  // overlays (Streamline, capture layers, the Social Club overlay of GTA V Enhanced) detour ExecuteCommandLists
  // and Signal with MinHook, writing an x86 jump over their start. In an x86_64 process on ARM64EC that must land
  // on an x64 entry, not on ARM64 code: a hybrid patchable function gives it one, as Present and
  // ResolveSubresource have
  MULLION_HOTPATCHABLE
  void STDMETHODCALLTYPE
  ExecuteCommandLists(UINT Count, ID3D12CommandList *const *ppCommandLists) {
    if (trace_sync_)
      trace::Write(trace::Sync, str::format("queue ", this, " submit ", Count, " entered ", diag::Now()));
    device_->AgePools();
    device_->AgeBufferPool();
    for (UINT i = 0; i < Count; i++)
      if (static_cast<MTLD3D12GraphicsCommandList *>(ppCommandLists[i])->encoder_count ==
          std::numeric_limits<size_t>::max()) {
        device_->LoseDevice(DXGI_ERROR_INVALID_CALL);
        return;
      }
    // what the lists recorded, which is theirs no longer: the application may record them again at once
    RecordedLists recorded;
    recorded.reserve(Count);
    const uint32_t sampler_emulations = device_->sampler_emulations.load(std::memory_order_acquire);
    for (UINT i = 0; i < Count; i++) {
      auto list = static_cast<MTLD3D12GraphicsCommandList *>(ppCommandLists[i]);
      if (list->late_left_out & sampler_emulations)
        list->ResolveLateSamplers(sampler_emulations);
      recorded.emplace_back(list);
    }
    Trace("ExecuteCommandLists of ", Count);
    FLIGHT_HEAVY(Sync, "queue %p: ExecuteCommandLists of %llu", this, uint64_t(Count));
    // the queue's thread encodes the lists, so the application's thread goes on recording
    Hold(Execute{std::move(recorded), device_->TargetVersion()}, true);
    Trace("ExecuteCommandLists returns");
  }

  void
  Commit(RecordedLists &recorded, uint64_t targets) {
    // "calling ExecuteCommandLists twice in succession ... guarantees that the first workload (A) finishes before the
    // second workload (B)": the call's first pass waits for all before it
    order_next_ = true;
    auto scope = StartCommitting();
    native_ui_.prepared = 0;
    // the lists' allocators stay, and count the lists as pending, until the last command buffer of theirs completes
    struct Keeps {
      CommittingScope &scope;
      RecordedLists &lists;
      ~Keeps() { scope.inflight->recorded = std::move(lists); }
    } keeps{scope, recorded};
    if (!scope.PrepareTargets(targets))
      return;
    WMT::Reference<WMT::Buffer> sparse_mappings;
    if (device_->HasSparseBuffers()) {
      // another queue's mappings change the table, and a Wait may be for them: it is read past the Wait's fence
      if (gate_->closed)
        gate_->closed.wait(true);
      sparse_mappings = device_->SparseBufferMappingsBuffer();
      if (!sparse_mappings && device_->HasSparseBuffers()) {
        device_->LoseDevice();
        return;
      }
    }
    static const bool isolate = !env::getEnvVar("MULLION_D3D12_ISOLATE").empty();
    MetalCommandBuffer cmdbuf = scope.inflight->cmdbuf;
    auto available = [&] { return !Metal4 || cmdbuf; };
    auto restart = [&] {
      scope.Start();
      cmdbuf = scope.inflight->cmdbuf;
      return available();
    };
    uint64_t queries = 0;
    bool stat_sample_this_commit = false;
    if (GpuStatsEnabled() && !profile_) {
      auto now = std::chrono::steady_clock::now();
      if (now >= gpu_stats_.next_sample) {
        stat_sample_this_commit = true;
        gpu_stats_.next_sample = now + std::chrono::milliseconds(250);
      }
    }
    if (profile_)
      for (const auto &list : recorded)
        for (auto pass = list.entry; pass; pass = pass->next)
          queries += !!pass->stamps + !!pass->start_stamps;
    // ends the command buffer and waits for it: what the work so far leaves in memory is then there
    auto settle = [&] {
      std::shared_ptr<GPURecordChecks> checks;
      if (record_totals_)
        checks = scope.inflight->records;
      scope.Settle();
      if (record_totals_)
        CompareGPURecords(checks, record_totals_);
      return restart();
    };
    // whether the queue has run a build or a copy into the structure at the address
    auto built = [&](D3D12_GPU_VIRTUAL_ADDRESS address) {
      auto structure = device_->LookupAccelerationStructure(address);
      return structure && structure->built;
    };
    auto resolved = [&](const std::vector<D3D12_RAYTRACING_INSTANCE_DESC> &instances) {
      return std::ranges::all_of(instances, [&](auto &instance) {
        return !instance.AccelerationStructure || built(instance.AccelerationStructure);
      });
    };
    // how deep in the queue's own list the passes are
    unsigned own = 0;
    NativeUI *ui = nullptr;
    if (!Metal4 && native_ui_enabled && native_ui_.scaler && !isolate && !profile_ && !record_totals_ &&
        !sparse_mappings && !native_ui_.sources.empty())
      ui = &native_ui_;
    auto joins = isolate || record_totals_ ? std::vector<ListJoin>{} : PlanJoins(recorded, ui);
    auto *overlay = std::exchange(native_ui_.pending, nullptr);
    if (overlay) {
      // A recorded list can be submitted twice in one call. Do not select a replay by pointer in that case.
      unsigned occurrences = 0;
      for (const auto &list : recorded)
        for (auto pass = list.entry; pass; pass = pass->next)
          occurrences += pass == overlay;
      if (occurrences != 1)
        overlay = nullptr;
    }
    const bool combine = !isolate && !profile_ && !stat_sample_this_commit && !record_totals_ && !diag::trace_encoders;
    OpenPass open;
    auto encode = [&](auto &encode, EncoderData *current, MTLD3D12CommandAllocator *allocator,
                      std::span<const ListJoin> following = {}, EncoderData *next_list_head = nullptr) -> bool {
      const EncoderData *kept = !following.empty() ? following.front().last : nullptr;
      auto records = record_totals_
                         ? static_cast<MTLD3D12CommandAllocatorImpl *>(allocator)->GPURecordsFor(current) : nullptr;
      // records commands on the queue's list, which is free once what it recorded before has run, as are that
      // recording's buffers, and encodes them here
      auto record = [&](decltype(LaterEncoderData::command) command, auto &&commands) -> HRESULT {
        HRESULT hr;
        if (own_allocator_) {
          // the queue's waits completed its last recording; the completion thread may not have compared it
          if (record_totals_)
            CompareGPURecords(own_checks_, record_totals_);
          hr = own_allocator_->Reset();
          if (FAILED(hr))
            return hr;
        } else {
          hr = device_->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&own_allocator_));
          if (FAILED(hr))
            return hr;
        }
        hr = own_list_ ? own_list_->Reset(own_allocator_.ptr(), nullptr)
                       : device_->CreateCommandList(
                             0, D3D12_COMMAND_LIST_TYPE_DIRECT, own_allocator_.ptr(), nullptr, IID_PPV_ARGS(&own_list_)
                         );
        if (FAILED(hr))
          return hr;
        auto list = static_cast<MTLD3D12GraphicsCommandList *>(own_list_.ptr());
        auto &staged = list->staged_structures.emplace();
        own_instances_ = nullptr;
        hr = commands(list);
        if (HRESULT closed = list->Close(); FAILED(closed)) {
          // Reset of a list whose Close failed only repeats its error
          own_list_ = nullptr;
          // an exhausted postbuild query leaves its output untouched and the allocator reusable
          if (closed == E_OUTOFMEMORY && command == LaterEncoderData::Information) {
            ERR("CommandQueue: private postbuild information recording exhausted: ", closed);
            return S_FALSE;
          }
          return closed;
        }
        if (FAILED(hr))
          return hr;
        if (!staged.empty())
          device_->PublishAccelerationStructures(std::move(staged));
        own++;
        bool encoded = encode(encode, list->entry, static_cast<MTLD3D12CommandAllocator *>(own_allocator_.ptr()));
        if (record_totals_)
          own_checks_ = scope.inflight->records;
        own--;
        return encoded ? S_OK : E_FAIL;
      };
      // ExecuteCommandLists has already returned. never let later work read an unbuilt structure.
      auto accepted = [&](HRESULT hr) {
        if (SUCCEEDED(hr))
          return true;
        ERR("CommandQueue: private recording failed: ", hr);
        device_->LoseDevice(hr == E_OUTOFMEMORY ? hr : DXGI_ERROR_INVALID_CALL);
        return false;
      };
      auto rebuild = [&](D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC &desc,
                         const std::vector<D3D12_RAYTRACING_INSTANCE_DESC> &instances) {
        return accepted(record(LaterEncoderData::Build, [&](MTLD3D12GraphicsCommandList *list) -> HRESULT {
          auto hr = Place(desc, instances);
          if (SUCCEEDED(hr))
            list->BuildRaytracingAccelerationStructure(&desc, 0, nullptr);
          return hr;
        }));
      };
      bool together = combine;
      const uint32_t *decided = nullptr;
      while (current) {
        if (current->type != EncoderType::Null && current->type != EncoderType::Compute)
          open.EndCompute();
        if (current->type != EncoderType::Null && current->type != EncoderType::Blit)
          open.EndBlit();
        // Layer 2 replay-safe Render <-> pure B2B Blit coalescing for single-threaded encoding:
        // [R0, B1, R1, ..., Bm, Rm] -> [Hoisted Blits] -> [Merged Render R0..Rm (CBV shadow-redirected)] -> [Live Deferred Blits].
        if (!isolate && !record_totals_ && !profile_ && unresolved_.empty() &&
            !open.encoder.handle && !open.blit_encoder.handle &&
            current->type == EncoderType::Render && current != kept &&
            !current->stamps && !current->start_stamps) {
          const auto *r0 = static_cast<const D3D12RenderEncoderData *>(current);
          if (r0->read_trackable && !r0->aliasing_after && !r0->omitted && !r0->before_head.next.ptr) {
            EncoderData *probe = current->next;
            bool probe_blocked = false;
            while (probe && probe->type == EncoderType::Null) {
              if (probe->stamps || probe->start_stamps) {
                probe_blocked = true;
                break;
              }
              probe = probe->next;
            }
            if (!probe_blocked && probe && probe->type == EncoderType::Blit) {
              const auto *b1 = static_cast<const D3D12BlitEncoderData *>(probe);
              if (b1->pure_b2b && b1->b2b_copies && !b1->stamps && !b1->start_stamps && !b1->aliasing_before) {
                PatchScratchArena patch_arena{this};
                std::vector<RootArgPatch> all_root_patches;
                RenderBlitChainResult plan{};
                EncoderData *pos = current->next;
                bool planned = PlanRenderBlitChain(
                    0, current, patch_arena, all_root_patches, plan,
                    [&](uint32_t total_scissors, uint32_t total_viewports, uint32_t total_patch_parts,
                        size_t &blit_tok, EncoderData *&blit_pass, size_t &render_tok,
                        EncoderData *&render_pass) -> bool {
                      EncoderData *cur = pos;
                      while (cur && cur->type == EncoderType::Null) {
                        if (cur->stamps || cur->start_stamps)
                          return false;
                        cur = cur->next;
                      }
                      if (!cur || cur->type != EncoderType::Blit)
                        return false;
                      EncoderData *bp = cur;
                      cur = cur->next;
                      const auto *bk = static_cast<const D3D12BlitEncoderData *>(bp);
                      if (!bk->pure_b2b || !bk->b2b_copies || bk->stamps || bk->start_stamps || bk->aliasing_before)
                        return false;
                      while (cur && cur->type == EncoderType::Null) {
                        if (cur->stamps || cur->start_stamps)
                          return false;
                        cur = cur->next;
                      }
                      if (!cur || cur->type != EncoderType::Render || cur == kept)
                        return false;
                      EncoderData *rp = cur;
                      cur = cur->next;
                      const auto *rk = static_cast<const D3D12RenderEncoderData *>(rp);
                      if (rk->stamps || rk->start_stamps || rk->omitted || rk->before_head.next.ptr ||
                          !ContinuesTargets(r0, rk, total_scissors, total_viewports, total_patch_parts))
                        return false;
                      blit_tok = 0;
                      blit_pass = bp;
                      render_tok = 0;
                      render_pass = rp;
                      pos = cur;
                      return true;
                    }
                );

                if (planned) {
                  EncoderData *after_batch = plan.render_passes.back()->next;
                  std::vector<EncoderData *> live_deferred;
                  for (const auto &d : plan.deferred_blits)
                    if (d.live_copies > 0)
                      live_deferred.push_back(d.pass);

                  auto &pool = device_->timestamp_samples;
                  auto emit_blit_group = [&](const std::vector<EncoderData *> &blits, const char *kind,
                                             uint32_t elided) -> bool {
                    if (blits.empty())
                      return true;
                    scope.inflight->encoders[size_t(EncoderType::Blit)]++;
                    if (diag::events)
                      scope.inflight->groups.Enter(
                          cmdbuf, queue_events_ + (blits[0]->event_path ? blits[0]->event_path : "")
                      );
                    WMTSampleBufferAttachmentInfo blit_att{};
                    if (stat_sample_this_commit) {
                      if (!scope.inflight->samples && scope.inflight->stat_passes.empty())
                        scope.inflight->samples = pool.Take(device_->GetMTLDevice(), false, Metal4);
                      constexpr auto count = WMTTimestampSamplesPerStage;
                      if (scope.inflight->samples &&
                          count <= pool.limit - scope.inflight->stat_samples -
                                       std::min<uint64_t>(scope.inflight->sampled.size() + queries, pool.limit)) {
                        scope.inflight->stat_samples += count;
                        uint32_t first = pool.limit - scope.inflight->stat_samples;
                        uint32_t last = first + count - 1;
                        blit_att = {scope.inflight->samples, first, last};
                        uint32_t b2b = 0;
                        uint64_t b2b_bytes = 0;
                        for (auto *bp : blits) {
                          auto *bd = static_cast<const BlitEncoderData *>(bp);
                          for (auto *c = static_cast<const wmtcmd_base *>(bd->cmd_head.next.ptr); c;
                               c = static_cast<const wmtcmd_base *>(c->next.ptr)) {
                            if (c->type == WMTBlitCommandCopyFromBufferToBuffer) {
                              b2b++;
                              b2b_bytes +=
                                  reinterpret_cast<const wmtcmd_blit_copy_from_buffer_to_buffer *>(c)->copy_length;
                            }
                          }
                        }
                        std::string label = "Blit";
                        if (blits[0]->event_path && blits[0]->event_path[0])
                          label += str::format(" [", blits[0]->event_path, "]");
                        std::string detail = elided
                            ? str::format(" (b2b=", b2b, ":", b2b_bytes, "B ", kind, "=", blits.size(),
                                          " elided=", elided, ")")
                            : str::format(" (b2b=", b2b, ":", b2b_bytes, "B ", kind, "=", blits.size(), ")");
                        scope.inflight->stat_passes.push_back({first, last, std::move(label), std::move(detail)});
                      }
                    }
                    order_next_ = true;
                    PassSync blit_sync = NextSync(blits[0]);
                    for (size_t b = 0; b < blits.size(); b++) {
                      WMTSampleBufferAttachmentInfo empty_att{};
                      if (!EncodePass(cmdbuf, blits[b], b == 0 ? blit_att : empty_att, sparse_mappings, *scope.inflight,
                                      records, b == 0 ? blit_sync : PassSync{}, open, {}, b + 1 < blits.size()))
                        return false;
                    }
                    order_aliases_ = false;
                    return true;
                  };

                  // 1. Hoisted blits (v1)
                  if (!emit_blit_group(plan.hoisted_passes, "hoisted", 0))
                    return false;

                  // 2. Merged Render R0..Rm (with CBV shadow-redirect patches on R1..Rm)
                  scope.inflight->encoders[size_t(EncoderType::Render)]++;
                  if (diag::events)
                    scope.inflight->groups.Enter(
                        cmdbuf, queue_events_ + (plan.render_passes[0]->event_path ? plan.render_passes[0]->event_path : "")
                    );
                  WMTSampleBufferAttachmentInfo render_att{};
                  if (stat_sample_this_commit) {
                    if (!scope.inflight->samples && scope.inflight->stat_passes.empty())
                      scope.inflight->samples = pool.Take(device_->GetMTLDevice(), false, Metal4);
                    constexpr auto count = WMTRenderTimestampSamples;
                    if (scope.inflight->samples &&
                        count <= pool.limit - scope.inflight->stat_samples -
                                     std::min<uint64_t>(scope.inflight->sampled.size() + queries, pool.limit)) {
                      scope.inflight->stat_samples += count;
                      uint32_t first = pool.limit - scope.inflight->stat_samples;
                      uint32_t last = first + count - 1;
                      render_att = {scope.inflight->samples, first, last};
                      unsigned rts = 0, loads = 0, clears = 0;
                      for (const auto &c : r0->colors)
                        if (c.attachment) {
                          rts++;
                          loads += c.load_action == WMTLoadActionLoad;
                          clears += c.load_action == WMTLoadActionClear;
                        }
                      uint32_t draws = 0;
                      for (auto *rp : plan.render_passes) {
                        auto *rd = static_cast<const RenderEncoderData *>(rp);
                        for (auto *c = static_cast<const wmtcmd_base *>(rd->cmd_head.next.ptr); c;
                             c = static_cast<const wmtcmd_base *>(c->next.ptr)) {
                          if (c->type == WMTRenderCommandDraw || c->type == WMTRenderCommandDrawIndexed ||
                              c->type == WMTRenderCommandDrawIndirect || c->type == WMTRenderCommandDrawIndexedIndirect ||
                              c->type == WMTRenderCommandMullionGeometryDraw || c->type == WMTRenderCommandMullionMeshDraw ||
                              c->type == WMTRenderCommandExecuteCommandsInBuffer ||
                              c->type == WMTRenderCommandExecuteCommandsInBufferIndirect)
                            draws++;
                        }
                      }
                      std::string label = str::format(
                          "Render ", r0->render_target_width, "x", r0->render_target_height,
                          " rt=", rts, r0->depth.attachment ? "+D" : "", " O"
                      );
                      if (r0->event_path && r0->event_path[0])
                        label += str::format(" [", r0->event_path, "]");
                      std::string detail = str::format(
                          " (dr=", draws, " ld=", loads, " cl=", clears, " merged=", plan.render_passes.size(),
                          " shadow=", plan.shadow_patched_renders, ")"
                      );
                      scope.inflight->stat_passes.push_back({first, last, std::move(label), std::move(detail)});
                    }
                  }
                  order_next_ = true;
                  PassSync render_sync = NextSync(plan.render_passes[0]);
                  for (size_t r = 0; r < plan.render_passes.size(); r++) {
                    WMTSampleBufferAttachmentInfo empty_att{};
                    std::span<EncoderData *const> r_joined =
                        r == 0 ? std::span<EncoderData *const>(plan.render_passes.data() + 1, plan.render_passes.size() - 1)
                               : std::span<EncoderData *const>{};
                    const auto &rp = plan.render_patches[r];
                    std::span<const RootArgPatch> r_patches =
                        rp.entry_count ? std::span<const RootArgPatch>(all_root_patches.data() + rp.first_entry, rp.entry_count)
                                       : std::span<const RootArgPatch>{};
                    if (!EncodePass(cmdbuf, plan.render_passes[r], r == 0 ? render_att : empty_att, sparse_mappings,
                                    *scope.inflight, records, r == 0 ? render_sync : PassSync{}, open, {},
                                    r + 1 < plan.render_passes.size(), r_joined, r_patches))
                      return false;
                  }
                  order_aliases_ = false;
                  patch_arena.AttachTo(*scope.inflight);

                  // 3. Non-elided deferred blits (v2)
                  if (!emit_blit_group(live_deferred, "deferred", plan.elided_blits))
                    return false;

                  current = after_batch;
                  continue;
                }
              }
            }
          }
        }
        // with MULLION_D3D12_ISOLATE set every pass is a command buffer that is waited for, and the trace names each:
        // the last one named is the one the GPU does not finish
        if (isolate) {
          open.EndCompute();
          open.EndBlit();
          if (!settle())
            return false;
          Trace("pass ", current->id, " of kind ", uint32_t(current->type), " starts");
        }
        // indirect dimensions and bindings are read only after their resolver has finished
        if (current->type == EncoderType::ComputeParts && static_cast<ComputePartsEncoderData *>(current)->indirect) {
          open.EndCompute();
          open.EndBlit();
          if (!settle())
            return false;
        }
        if (record_totals_ && current->type != EncoderType::Render && current->type != EncoderType::Compute)
          SnapshotGPURecords(records, current, "unlabelled", scope.inflight->records);
        scope.inflight->encoders[size_t(current->type)]++;
        WMTSampleBufferAttachmentInfo attachment{};
        typename ProfileBuffer::Pass *profiled = nullptr;
        auto &pool = device_->timestamp_samples;
        // a command buffer has one buffer of samples: when it is full the next begins
        const size_t stamp_slots = size_t(!!current->start_stamps) + size_t(!!current->stamps);
        if (stamp_slots && scope.inflight->samples && scope.inflight->sampled.size() + stamp_slots > pool.limit) {
          open.EndCompute();
          scope.End();
          if (!restart())
            return false;
        }
        // a pass in the open encoder is in its events
        std::string event;
        if (diag::events && !open.encoder.handle && !open.compute_encoder.handle && !open.blit_encoder.handle)
          scope.inflight->groups.Enter(cmdbuf, event = queue_events_ + (current->event_path ? current->event_path : ""));
        if (stat_sample_this_commit && !profile_ &&
            (current->type == EncoderType::Clear || current->type == EncoderType::Render ||
             current->type == EncoderType::Blit || current->type == EncoderType::Compute ||
             current->type == EncoderType::ComputeParts || current->type == EncoderType::Resolve)) {
          if (!scope.inflight->samples && scope.inflight->stat_passes.empty())
            scope.inflight->samples = pool.Take(device_->GetMTLDevice(), false, Metal4);
          auto count = current->type == EncoderType::Render ? WMTRenderTimestampSamples : WMTTimestampSamplesPerStage;
          if (scope.inflight->samples && !open.encoder.handle && !open.blit_encoder.handle &&
              count <= pool.limit - scope.inflight->stat_samples -
                           std::min<uint64_t>(scope.inflight->sampled.size() + queries, pool.limit)) {
            scope.inflight->stat_samples += count;
            uint32_t first = pool.limit - scope.inflight->stat_samples;
            uint32_t last = first + count - 1;
            attachment = {scope.inflight->samples, first, last};
            std::string label;
            std::string detail;
            if (current->type == EncoderType::Render) {
              auto *rd = static_cast<const RenderEncoderData *>(current);
              unsigned rts = 0, loads = 0, clears = 0;
              for (const auto &c : rd->colors)
                if (c.attachment) {
                  rts++;
                  loads += c.load_action == WMTLoadActionLoad;
                  clears += c.load_action == WMTLoadActionClear;
                }
              uint32_t draws = 0;
              for (auto *c = static_cast<const wmtcmd_base *>(rd->cmd_head.next.ptr); c;
                   c = static_cast<const wmtcmd_base *>(c->next.ptr)) {
                if (c->type == WMTRenderCommandDraw || c->type == WMTRenderCommandDrawIndexed ||
                    c->type == WMTRenderCommandDrawIndirect || c->type == WMTRenderCommandDrawIndexedIndirect ||
                    c->type == WMTRenderCommandMullionGeometryDraw || c->type == WMTRenderCommandMullionMeshDraw ||
                    c->type == WMTRenderCommandExecuteCommandsInBuffer ||
                    c->type == WMTRenderCommandExecuteCommandsInBufferIndirect)
                  draws++;
              }
              const char *ov = rd->overlap == PassOverlap::Ordered     ? (rd->late ? " L" : " O")
                               : rd->overlap == PassOverlap::Shared    ? " S"
                                                                       : " I";
              label = str::format("Render ", rd->render_target_width, "x", rd->render_target_height,
                                  " rt=", rts, rd->depth.attachment ? "+D" : "", ov,
                                  rd->use_mesh ? " [MESH" : "");
              detail = str::format(" (dr=", draws, " ld=", loads, " cl=", clears,
                                   rd->depth.attachment ? (rd->depth.load_action == WMTLoadActionLoad ? " D:L" : rd->depth.load_action == WMTLoadActionClear ? " D:C" : " D:DC") : "",
                                   rd->dsv_readonly_flags ? str::format(" ro=", rd->dsv_readonly_flags) : "", ")");
              if (rd->use_mesh) {
                label += str::format(" d=", rd->stat_mesh_draws, " ind=", rd->stat_mesh_indirect,
                                     " grp=", rd->stat_mesh_groups, " w=", rd->stat_mesh_warps,
                                     " maxV=", rd->stat_mesh_max_verts, " maxI=", rd->stat_mesh_max_inst,
                                     " k=", unsigned(rd->stat_mesh_kinds), "]");
              }
            } else if (current->type == EncoderType::Compute) {
              auto *cd = static_cast<const ComputeEncoderData *>(current);
              uint32_t disp = 0, bar = 0;
              for (auto *c = static_cast<const wmtcmd_base *>(cd->cmd_head.next.ptr); c;
                   c = static_cast<const wmtcmd_base *>(c->next.ptr)) {
                if (c->type == WMTComputeCommandDispatch || c->type == WMTComputeCommandDispatchIndirect ||
                    c->type == WMTComputeCommandDispatchThreads)
                  disp++;
                else if (c->type == WMTComputeCommandMemoryBarrier)
                  bar++;
              }
              bool conc = DispatchesOverlap(reinterpret_cast<const wmtcmd_base *>(&cd->cmd_head));
              label = str::format("Compute d=", disp, " b=", bar, " c=", conc ? 1 : 0);
            } else if (current->type == EncoderType::ComputeParts) {
              label = "ComputeParts";
            } else if (current->type == EncoderType::Blit) {
              auto *bd = static_cast<const BlitEncoderData *>(current);
              uint32_t b2b = 0, fill = 0, t2t = 0, b2t = 0, t2b = 0, other = 0;
              uint64_t b2b_bytes = 0, fill_bytes = 0;
              for (auto *c = static_cast<const wmtcmd_base *>(bd->cmd_head.next.ptr); c;
                   c = static_cast<const wmtcmd_base *>(c->next.ptr)) {
                switch (c->type) {
                case WMTBlitCommandCopyFromBufferToBuffer:
                  b2b++;
                  b2b_bytes += reinterpret_cast<const wmtcmd_blit_copy_from_buffer_to_buffer *>(c)->copy_length;
                  break;
                case WMTBlitCommandFillBuffer:
                  fill++;
                  fill_bytes += reinterpret_cast<const wmtcmd_blit_fillbuffer *>(c)->length;
                  break;
                case WMTBlitCommandCopyFromTextureToTexture:
                case WMTBlitCommandCopyTexture:
                  t2t++;
                  break;
                case WMTBlitCommandCopyFromBufferToTexture:
                case WMTBlitCommandCopyFromScratchToTexture:
                  b2t++;
                  break;
                case WMTBlitCommandCopyFromTextureToBuffer:
                case WMTBlitCommandCopyFromTextureToScratch:
                  t2b++;
                  break;
                default:
                  other++;
                  break;
                }
              }
              label = "Blit";
              detail = str::format(" (b2b=", b2b, ":", b2b_bytes, "B fill=", fill, ":", fill_bytes,
                                   "B t2t=", t2t, " b2t=", b2t, " t2b=", t2b,
                                   other ? str::format(" o=", other) : "",
                                   current->stamps ? " STAMP" : "", ")");
            } else if (current->type == EncoderType::Clear) {
              auto *rd = static_cast<const RenderEncoderData *>(current);
              unsigned rts = 0;
              for (const auto &c : rd->colors)
                if (c.attachment)
                  rts++;
              label = "Clear";
              detail = str::format(" (", rd->render_target_width, "x", rd->render_target_height,
                                   " rt=", rts, rd->depth.attachment ? "+D" : "", rd->stencil.attachment ? "+S" : "", ")");
            } else {
              label = "Resolve";
            }
            if (current->event_path && current->event_path[0])
              label += str::format(" [", current->event_path, "]");
            scope.inflight->stat_passes.push_back({first, last, std::move(label), std::move(detail)});
          }
        }
        if (profile_ &&
            (current->type == EncoderType::Clear || current->type == EncoderType::Render ||
             current->type == EncoderType::Blit || current->type == EncoderType::Compute ||
             current->type == EncoderType::ComputeParts ||
             current->type == EncoderType::Resolve || current->type == EncoderType::AccelerationStructure)) {
          auto &buffer = profile_->buffers[inflight_cmdbuf_seq_.load() % kCommandQueueSize];
          if (!scope.inflight->samples && buffer.passes.empty())
            scope.inflight->samples = pool.Take(device_->GetMTLDevice(), false, Metal4);
          auto count = current->type == EncoderType::Render ? WMTRenderTimestampSamples : WMTTimestampSamplesPerStage;
          uint32_t first = ~0u;
          // queries keep their slots; extra profile passes stay unsampled instead of splitting a command buffer
          if (scope.inflight->samples && !open.encoder.handle &&
              count <= pool.limit - buffer.samples -
                           std::min<uint64_t>(scope.inflight->sampled.size() + queries, pool.limit)) {
            buffer.samples += count;
            first = pool.limit - buffer.samples;
            attachment = {scope.inflight->samples, first, first + count - 1};
          }
          buffer.passes.push_back({current, current->id, current->type, first, uint32_t(count),
                                   uint32_t(attachment.end_of_encoder_sample_index), diag::Now(), event});
          profiled = &buffer.passes.back();
        }
        if (current->start_stamps || current->stamps) {
          if (profile_)
            queries -= size_t(!!current->start_stamps) + size_t(!!current->stamps);
          Sample(*scope.inflight, current, attachment);
        }
        WMT::Fence pending_scale{};
        if constexpr (!Metal4) {
          if (current == overlay && !open.encoder.handle && !open.compute_encoder.handle && !open.blit_encoder.handle &&
              current != kept && following.empty() && unresolved_.empty() && !own && ui->scaler->fence().handle) {
            // Scale the scene before its overlay. This pass waits on all the game's work and the original low-res
            // draws run after it, preserving the game's own backbuffer (including screenshots and subsequent reads).
            if (auto begin = cmdbuf.blitCommandEncoder(); begin.handle) {
              WaitAll([&](WMT::Fence fence) { begin.waitForFence(fence); });
              begin.updateFence(ui->scaler->fence());
              begin.endEncoding();
              cmdbuf.encodeSpatialScale(ui->scaler->scaler(), ui->input, ui->output, ui->scaler->fence());
              WMTRenderPassInfo info;
              WMT::InitializeRenderPassInfo(info);
              info.colors[0].texture = ui->output;
              info.colors[0].load_action = WMTLoadActionLoad;
              info.colors[0].store_action = WMTStoreActionStore;
              info.render_target_width = ui->out_width;
              info.render_target_height = ui->out_height;
              info.render_target_array_length = 1;
              if (auto encoder = cmdbuf.renderCommandEncoder(info); encoder.handle) {
                encoder.waitForFence(ui->scaler->fence(), WMTRenderStagePreRaster);
                encoder.encodeCommands(&ui->head);
                encoder.updateFence(fence_, WMTRenderStageFragment);
                encoder.endEncoding();
                ui->prepared = ui->input.handle;
              } else {
                // MetalFX still reads the game's buffer. Order the original UI after it
                // and let Present upscale the completed low-resolution picture.
                pending_scale = ui->scaler->fence();
              }
              order_next_ = true;
              // A resize or a different swap chain can replace these before the GPU has consumed them.
              scope.inflight->completed = [then = std::move(scope.inflight->completed), scaler = ui->scaler,
                                           input = WMT::Reference<WMT::Texture>(ui->input), output = ui->output] {
                if (then)
                  then();
              };
            }
          }
        }
        // what a pass of Metal's waits for and updates, in the order the passes are submitted. one of none orders the
        // next where it is Ordered (a list's end, MTLD3D12GraphicsCommandList's Close)
        PassSync sync;
        switch (current->type) {
        case EncoderType::Null:
        case EncoderType::Clear:
        case EncoderType::Render:
        case EncoderType::Blit:
        case EncoderType::Compute:
        case EncoderType::ComputeParts:
        case EncoderType::Resolve:
          // a pass that goes on in the open encoder is ordered as the one it goes on in. its list's entry still counts
          if ((!open.encoder.handle && !open.compute_encoder.handle && !open.blit_encoder.handle) ||
              current->type == EncoderType::Null)
            sync = NextSync(current, current != kept && !isolate && !profile_ && !record_totals_ && !sparse_mappings);
          // WaitAll above drained every group, leaving just fence_ in sync.waits.
          if (pending_scale.handle)
            sync.waits[sync.wait_count++] = pending_scale;
          break;
        default:
          break;
        }
        switch (current->type) {
        case EncoderType::Null:
          break;
        case EncoderType::Clear:
        case EncoderType::Render:
        case EncoderType::Blit:
        case EncoderType::Compute:
        case EncoderType::ComputeParts:
        case EncoderType::Resolve: {
          bool keep_pass = false;
          const bool was_compute_open = !!open.compute_encoder.handle;
          int8_t compute_conc_override = -1;
          const bool compute_join_ord = was_compute_open ? open.compute_next_ordered : true;
          bool next_compute_ordered = false;
          if constexpr (!Metal4) {
            if (current->type == EncoderType::Compute && !sparse_mappings && !profile_ && !stat_sample_this_commit &&
                !record_totals_ && !trace::Heavy(trace::Pass) && !isolate && unresolved_.empty()) {
              auto peek_next_compute = [&](EncoderData *from, EncoderData *&nh, bool &ord) -> EncoderData * {
                EncoderData *nxt = from->next;
                ord = false;
                while (true) {
                  while (nxt && nxt->type == EncoderType::Null) {
                    if (nxt->stamps || nxt->start_stamps)
                      return nullptr;
                    if (nxt->overlap == PassOverlap::Ordered)
                      ord = true;
                    nxt = nxt->next;
                  }
                  if (nxt || !nh)
                    break;
                  nxt = nh;
                  nh = nullptr;
                }
                if (nxt && nxt->overlap == PassOverlap::Ordered)
                  ord = true;
                return nxt;
              };
              EncoderData *nh = next_list_head;
              EncoderData *nxt = peek_next_compute(current, nh, next_compute_ordered);
              const bool sole_in_group = was_compute_open ? open.compute_sole_in_group : (group_count_ == 1);
              if ((!next_compute_ordered || sole_in_group) && ContinuesCompute(current, nxt)) {
                keep_pass = true;
                if (!was_compute_open) {
                  ComputeOverlapStats stats{};
                  AccumulateComputeOverlap(
                      reinterpret_cast<const wmtcmd_base *>(&static_cast<const ComputeEncoderData *>(current)->cmd_head),
                      stats, false
                  );
                  EncoderData *walk = current;
                  EncoderData *walk_nh = next_list_head;
                  while (true) {
                    bool walk_ord = false;
                    EncoderData *wnxt = peek_next_compute(walk, walk_nh, walk_ord);
                    if (!wnxt || (walk_ord && !sole_in_group) || !ContinuesCompute(walk, wnxt))
                      break;
                    AccumulateComputeOverlap(
                        reinterpret_cast<const wmtcmd_base *>(&static_cast<const ComputeEncoderData *>(wnxt)->cmd_head),
                        stats, walk_ord
                    );
                    walk = wnxt;
                  }
                  compute_conc_override = (stats.force_concurrent || stats.overlaps > stats.barriers) ? 1 : 0;
                }
              }
            }
          }
          if (!EncodePass(cmdbuf, current, attachment, sparse_mappings, *scope.inflight, records, sync, open,
                          unresolved_.empty() ? following : std::span<const ListJoin>{},
                          keep_pass, {}, {}, compute_conc_override, compute_join_ord))
            return false;
          if (!was_compute_open && open.compute_encoder.handle)
            open.compute_sole_in_group = (group_count_ == 1);
          if (open.compute_encoder.handle && keep_pass)
            open.compute_next_ordered = next_compute_ordered;
          // its encoder began with an aliasing barrier the queue carried (OrderAliases)
          order_aliases_ = false;
          break;
        }
        case EncoderType::AccelerationStructure: {
          // which structures are built is the device's, and another queue's builds change it
          wait_while(gate_->closed, true);
          auto data = static_cast<AccelerationStructureEncoderData *>(current);
          for (auto filled = data->filled; filled; filled = filled->next) {
            auto &structure = *filled->structure;
            structure.built = true;
            if (filled->kept)
              structure.inputs = filled->kept->shared_from_this();
            else if (filled->from)
              structure.inputs = filled->from->inputs;
            else
              structure.inputs = nullptr;
          }
          if (diag::trace_encoders)
            scope.inflight->physical[WMTMetal4AccelerationStructure]++;
          auto encoder = attachment.sample_buffer ? cmdbuf.accelerationStructureCommandEncoder(attachment)
                                                  : cmdbuf.accelerationStructureCommandEncoder();
          PassSync all;
          WaitAll([&](WMT::Fence fence) { all.waits[all.wait_count++] = fence; });
          encoder.waitForFences(all.waits, all.wait_count);
          encoder.encodeCommands(&data->cmd_head);
          if constexpr (!Metal4)
            encoder.updateFence(fence_);
          if constexpr (Metal4)
            encoder.endSegment();
          else
            encoder.endEncoding();
          break;
        }
        case EncoderType::Upscale: {
          // MetalFX waits for and updates the queue's fence directly; only emit a prelude blit encoder when active
          // parallel group fences must first be folded into fence_.
          auto data = static_cast<UpscaleEncoderData *>(current);
          if (group_count_ > 0) {
            if (diag::trace_encoders)
              scope.inflight->physical[WMTMetal4Blit]++;
            auto begin = cmdbuf.blitCommandEncoder();
            WaitAll([&](WMT::Fence fence) { begin.waitForFence(fence); });
            begin.updateFence(WMT::Fence(fence_));
            begin.endEncoding();
          } else {
            previous_count_ = older_count_ = 0;
          }
          if (data->temporal) {
            cmdbuf.encodeTemporalScale(
                data->temporal->scaler(), data->color, data->output, data->depth, data->motion, data->exposure,
                data->reactive, fence_, data->props
            );
          } else if (data->spatial) {
            cmdbuf.encodeSpatialScale(
                data->spatial->scaler(), data->color, data->output, fence_, data->content_width,
                data->content_height
            );
          } else if (data->denoised) {
            auto args = data->denoise;
            args.fence = fence_.handle;
            cmdbuf.encodeDenoisedScale(data->denoised->scaler(), args);
          } else {
            auto args = data->interpolate;
            args.fence = fence_.handle;
            cmdbuf.encodeFrameInterpolation(data->interpolator->interpolator(), args);
          }
          break;
        }
        case EncoderType::ResolveTimestamps: {
          auto data = static_cast<ResolveTimestampsData *>(current);
          if (data->readback) {
            ReadBack(*scope.inflight, data);
            break;
          }
          // custom heaps may be read by later GPU work: the CPU writes them only after earlier work has completed
          Trace("waits for the timestamps of command buffer ", inflight_cmdbuf_seq_.load());
          if (scope.Settle())
            retired_->Wait(inflight_cmdbuf_seq_ - 1);
          WMTBufferInfo info{data->count * sizeof(uint64_t), WMTResourceStorageModeShared};
          auto staging = data->memory ? WMT::Reference<WMT::Buffer>{} : device_->GetMTLDevice().newBuffer(info);
          memcpy(data->memory ? static_cast<char *>(data->memory) + data->dst_offset : info.memory.ptr,
                 &data->heap->timestamps[data->start], data->count * sizeof(uint64_t));
          if (!restart())
            return false;
          if (data->memory)
            break;
          if (diag::trace_encoders)
            scope.inflight->physical[WMTMetal4Blit]++;
          auto encoder = cmdbuf.blitCommandEncoder();
          WaitAll([&](WMT::Fence fence) { encoder.waitForFence(fence); });
          encoder.copyFromBuffer(staging, 0, data->dst, data->dst_offset, data->count * sizeof(uint64_t));
          if constexpr (!Metal4)
            encoder.updateFence(fence_);
          if constexpr (Metal4)
            encoder.endSegment();
          else
            encoder.endEncoding();
          break;
        }
        case EncoderType::Settle:
          // an aliasing barrier once a reserved buffer exists, which orders nothing until one of its tiles was mapped
          // or two buffers over the application's memory were alive: Starfield's 300 a frame (#32) cost 36 ms of
          // command buffers on Metal 3 and 10 ms on Metal 4 with none
          if (device_->SparseTilesMapped() || device_->ImportedAliases()) {
            scope.OrderAliases();
            cmdbuf = scope.inflight->cmdbuf;
          }
          break;
        case EncoderType::Predicate: {
          // what its region's kernel decided is in memory once the command buffer with the kernel has completed
          auto data = static_cast<PredicateEncoderData *>(current);
          if (std::exchange(decided, data->skips) != data->skips && !settle())
            return false;
          if (*data->skips)
            current = data->end;
          break;
        }
        case EncoderType::Later: {
          auto data = static_cast<LaterEncoderData *>(current);
          if (data->command != LaterEncoderData::Copy ||
              data->mode != D3D12_RAYTRACING_ACCELERATION_STRUCTURE_COPY_MODE_DESERIALIZE) {
            if (!settle())
              return false;
            // reset the private allocator and wait for its prior use once per independent run. an unresolved
            // scene may need to be rebuilt immediately after a particular mesh, so keep its boundaries.
            auto last = data;
            auto replay = [&](MTLD3D12GraphicsCommandList *list) {
              data->Record(list);
              if (together && unresolved_.empty() && data->Independent()) {
                while (last->next && last->next->type == EncoderType::Later) {
                  auto next = static_cast<LaterEncoderData *>(last->next);
                  if (next->command != data->command || next->serial != data->serial ||
                      next->barrier != data->barrier || next->event_path != data->event_path || !next->Independent())
                    break;
                  next->Record(list);
                  last = next;
                }
              }
              return S_OK;
            };
            auto hr = record(data->command, replay);
            if (hr == E_OUTOFMEMORY && last != data) {
              // an arena too small for the run may still hold each command separately
              together = false;
              last = data;
              hr = record(data->command, replay);
            }
            if (!accepted(hr))
              return false;
            current = last;
            break;
          }
          // GPU memory, read once the work so far has run
          auto read = [&](D3D12_GPU_VIRTUAL_ADDRESS address, uint64_t length) {
            uint64_t offset;
            BufferAliases aliases;
            auto allocation = device_->LookupBufferByVA(address, &offset, aliases);
            if (!allocation || length > allocation->info().length - offset) {
              ERR("CopyRaytracingAccelerationStructure: serialized data exceeds its source");
              return std::vector<char>{};
            }
            WMTBufferInfo info{length, WMTResourceStorageModeShared};
            auto staging = device_->GetMTLDevice().newBuffer(info);
            if (!staging) {
              device_->LoseDevice(E_OUTOFMEMORY);
              return std::vector<char>{};
            }
            if (diag::trace_encoders)
              scope.inflight->physical[WMTMetal4Blit]++;
            auto encoder = cmdbuf.blitCommandEncoder();
            WaitAll([&](WMT::Fence fence) { encoder.waitForFence(fence); });
            encoder.copyFromBuffer(allocation->buffer(), offset, staging, 0, length);
            if constexpr (!Metal4)
              encoder.updateFence(fence_);
            if constexpr (Metal4)
              encoder.endSegment();
            else
              encoder.endEncoding();
            if (!settle())
              return std::vector<char>{};
            auto bytes = static_cast<const char *>(info.memory.get());
            return std::vector<char>(bytes, bytes + length);
          };
          D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC desc{};
          std::vector<D3D12_RAYTRACING_GEOMETRY_DESC> geometries;
          std::vector<D3D12_RAYTRACING_INSTANCE_DESC> instances;
          if (!Deserialized(data->source, data->destination, read, desc, geometries, instances)) {
            if (!available() || FAILED(device_->RemovedReason()))
              return false;
            break;
          }
          // instances of structures that are not there yet are of none until they are
          bool waits = !resolved(instances);
          auto placed = instances;
          for (auto &instance : placed)
            if (!built(instance.AccelerationStructure))
              instance.AccelerationStructure = 0;
          if (!rebuild(desc, placed))
            return false;
          if (auto structure = waits ? device_->LookupAccelerationStructure(data->destination) : nullptr)
            unresolved_.push_back({data->destination, structure, structure->inputs, desc.Inputs, std::move(instances)});
          break;
        }
        }
        if (profiled)
          profiled->encoding = diag::Now() - profiled->encoding;
        current = current->next;
        // what an application's pass has filled may be what a deserialized top-level structure waited for
        for (size_t i = 0; !own && i < unresolved_.size();) {
          auto &waiting = unresolved_[i];
          bool there = device_->LookupAccelerationStructure(waiting.destination) == waiting.structure &&
                       waiting.structure->inputs == waiting.inputs;
          if (there && !resolved(waiting.instances)) {
            i++;
            continue;
          }
          auto ready = std::move(waiting);
          unresolved_.erase(unresolved_.begin() + i);
          if (!there)
            continue;
          if (!settle())
            return false;
          D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC desc{ready.destination, ready.described};
          if (!rebuild(desc, ready.instances))
            return false;
        }
      }
      return true;
    };
    // lists whose every pass encodes on any thread, as many as follow each other: their passes, and what they cost.
    // not with what keeps state of a slot's own (profiles, GPU records, encoder counts)
    small_vector<ParallelPass, 1> passes;
    bool parallel = EncodeThreads() > 1 && combine;
    // a run's passes with timestamps: each part samples into one buffer of samples, and the first part into the scope's
    auto samples = device_->timestamp_samples.Limit();
    auto sample_limit = [&] {
      if constexpr (!Metal4) {
        if (!samples) {
          auto &pool = device_->timestamp_samples;
          if (auto first = pool.Take(device_->GetMTLDevice(), false, Metal4)) {
            samples = pool.Limit();
            pool.Return(std::move(first));
          }
        }
      }
      return samples;
    };
    for (size_t i = 0; available() && i < recorded.size();) {
      size_t j = i;
      uint64_t commands = 0;
      size_t stamped = scope.inflight->sampled.size();
      passes.clear();
      for (; parallel && unresolved_.empty() && j < recorded.size(); j++) {
        auto first = passes.size();
        auto before = commands;
        auto pass = recorded[j].entry;
        for (; pass && pass != overlay && Parallel(pass) &&
               (!(pass->stamps || pass->start_stamps) ||
                (stamped += size_t(!!pass->stamps) + size_t(!!pass->start_stamps)) <= sample_limit());
             pass = pass->next) {
          commands += Commands(pass);
          passes.push_back({pass, j});
        }
        if (pass) {
          commands = before;
          passes.resize(first);
          break;
        }
      }
      // a join cannot cross a run that has to be encoded separately
      auto end = parallel ? std::max(j, i + 1) : recorded.size();
      auto run = joins.empty() ? std::span<const ListJoin>{} : std::span<const ListJoin>(joins).first(end - 1);
      if (commands >= kParallelCommands && passes.size() > 1) {
        open.EndCompute();
        open.EndBlit();
        auto encoded = EncodeParallel(scope, passes, recorded, run, commands, sparse_mappings);
        if (encoded == Parts::Lost)
          return;
        if (encoded == Parts::Encoded) {
          cmdbuf = scope.inflight->cmdbuf;
          i = j;
          continue;
        }
      }
      for (; i < end; i++) {
        if (recorded[i].boundary)
          order_next_ = true;
        if (!available())
          return;
        auto following = i < run.size() ? run.subspan(i) : std::span<const ListJoin>{};
        auto next_head = (i + 1 < end && !recorded[i + 1].boundary) ? recorded[i + 1].entry : nullptr;
        if (!encode(encode, recorded[i].entry, recorded[i].allocator.ptr(), following, next_head))
          return;
      }
      open.EndCompute();
      open.EndBlit();
    }
  };

  // encodes a pass of draws, copies, dispatches or a resolve into `cmdbuf`: it needs nothing of the queue's but its
  // fences (`sync`), so the encoding threads run it too (EncodeParallel). false when the device is lost
  bool
  EncodePass(
      MetalCommandBuffer cmdbuf, EncoderData *current, WMTSampleBufferAttachmentInfo &attachment,
      WMT::Buffer sparse_mappings, InflightCommandBuffer &inflight, const GPUListRecords *records, const PassSync &sync,
      OpenPass &open, std::span<const ListJoin> following = {}, bool force_keep = false,
      std::span<EncoderData *const> joined = {}, std::span<const RootArgPatch> root_patches = {},
      int8_t compute_conc_override = -1, bool compute_join_ordered = true
  ) {
    auto wait = [&](auto &encoder) { encoder.waitForFences(sync.waits, sync.wait_count); };
    // a Metal 4 pass of compute or blit work with no fence of its own is a segment of the buffer's one compute
    // encoder (NextSync), and so is a render pass's work before it
    auto end = [&](auto &encoder) {
      if constexpr (Metal4)
        if (!sync.update.handle || current->type == EncoderType::Render || current->type == EncoderType::Clear)
          return encoder.endSegment();
      if (sync.update.handle)
        encoder.updateFence(sync.update);
      encoder.endEncoding();
    };
    switch (current->type) {
    case EncoderType::Clear:
    case EncoderType::Render: {
      auto data = static_cast<RenderEncoderData *>(current);
      bool keep = force_keep || (!following.empty() && following.front().last == current);
      // a pass the next goes on in leaves its encoder open, which then ends with the next's draws
      // and updates the first pass's fence
      auto draw = [&](auto &encoder, const wmtcmd_render_nop *commands) {
        EncodePatchedRenderCommands(encoder, commands, root_patches);
        open.scissors += data->scissors, open.viewports += data->viewports;
        if (keep) {
          open.depth_bounds = data->depth_bounds;
          return;
        }
        if (open.update.handle)
          encoder.updateFence(open.update, WMTRenderStageFragment);
        encoder.endEncoding();
        open.Reset();
      };
      if (open.encoder.handle) {
        // a list starts with the full depth range (OMSetDepthBounds). the prefix is local to this submission
        wmtcmd_render_setdepthtestbounds full{WMTRenderCommandSetDepthTestBounds, {}, {}, 0, 1};
        full.next.set(&data->cmd_head);
        draw(open.encoder, open.depth_bounds ? reinterpret_cast<const wmtcmd_render_nop *>(&full) : &data->cmd_head);
        break;
      }
      auto render_pass_info = BuildRenderPassInfo(*data);
      render_pass_info.programmed_samples = data->programmed_samples;
      std::ranges::copy(data->sample_positions, render_pass_info.sample_positions);
      render_pass_info.visibility_buffer = data->visibility_buffer;
      // a slot is zero until the one pass that counts in it does (VisibilitySlot)
      render_pass_info.visibility_accumulate = true;
      // its work before it, and that of the passes that go on in it
      auto befores = [&](auto &&each) {
        auto pass = data;
        each(pass);
        if (!following.empty()) {
          for (const auto &join : following) {
            if (join.last != pass)
              break;
            pass = join.next;
            each(pass);
          }
        } else {
          for (auto *j : joined)
            each(static_cast<RenderEncoderData *>(j));
        }
      };
      bool before_any = false, omitted_any = false;
      befores([&](auto pass) { before_any |= !!pass->before_head.next.get(), omitted_any |= !!pass->omitted; });
      if (before_any) {
        if (diag::trace_encoders)
          inflight.physical[WMTMetal4Compute]++;
        auto before = cmdbuf.computeCommandEncoder(true);
        wait(before);
        // a kernel before the pass reads the pass's resources as its draws do
        if (sparse_mappings) {
          inflight.sparse_mappings = sparse_mappings;
          wmtcmd_compute_setbuffer binding{};
          binding.type = WMTComputeCommandSetBuffer;
          binding.buffer = sparse_mappings;
          binding.index = kSparseBufferArgumentIndex;
          before.encodeCommands(reinterpret_cast<const wmtcmd_compute_nop *>(&binding));
        }
        befores([&](auto pass) {
          if (pass->before_head.next.get())
            before.encodeCommands(&pass->before_head);
        });
        end(before);
        if (omitted_any) {
          size_t count = 0;
          befores([&](auto pass) {
            for (auto omitted = pass->omitted; omitted; omitted = omitted->next)
              count += omitted->words;
          });
          WMTBufferInfo info{count * sizeof(uint32_t), WMTResourceStorageModeShared};
          auto buffer = device_->GetMTLDevice().newBuffer(info);
          if (!buffer) {
            device_->LoseDevice();
            return false;
          }
          // a replay may overwrite the resolver's words before the completion thread runs
          if (diag::trace_encoders)
            inflight.physical[WMTMetal4Blit]++;
          auto copy = cmdbuf.blitCommandEncoder();
          if constexpr (!Metal4)
            if (sync.update.handle)
              copy.waitForFence(sync.update);
          size_t offset = 0;
          befores([&](auto pass) {
            for (auto omitted = pass->omitted; omitted; omitted = omitted->next) {
              copy.copyFromBuffer(omitted->buffer, omitted->offset, buffer, offset * sizeof(uint32_t), omitted->words * sizeof(uint32_t));
              inflight.omitted.emplace_back(
                  buffer, std::span(static_cast<const uint32_t *>(info.memory.get()) + offset, omitted->words),
                  omitted->scratch
              );
              offset += omitted->words;
            }
          });
          end(copy);
        }
      }
      if (diag::trace_encoders)
        inflight.physical[WMTMetal4Render]++;
      // the object and mesh stages read what earlier passes wrote as the vertex stage does. a pass that draws to what
      // one of its group drew to waits for that one's pixels before its own. the prefix is local to this submission
      std::array<wmtcmd_render_fence_op, std::tuple_size_v<decltype(sync.waits)> + 1 +
                                             std::tuple_size_v<decltype(sync.pixels)>>
          waits;
      static constexpr WMTRenderCommandType stages[] = {
          WMTRenderCommandSetVertexBuffer, WMTRenderCommandSetFragmentBuffer, WMTRenderCommandSetObjectBuffer,
          WMTRenderCommandSetMeshBuffer
      };
      wmtcmd_render_setbuffer bindings[std::size(stages)];
      RenderPassCommands<CommandModel::Explicit> batch(waits, bindings);
      const WMTRenderStages wait_stage =
          current->type == EncoderType::Clear ? WMTRenderStageFragment : WMTRenderStagePreRaster;
      for (unsigned i = 0; i < sync.wait_count; i++)
        batch.Wait(sync.waits[i], wait_stage);
      if (before_any && sync.update.handle)
        batch.Wait(sync.update, wait_stage);
      for (unsigned i = 0; i < sync.pixel_count; i++)
        batch.Wait(sync.pixels[i], WMTRenderStageFragment);
      if (sparse_mappings) {
        inflight.sparse_mappings = sparse_mappings;
        // the D12 Metal 4 layout shares the vertex and fragment table
        for (unsigned i = Metal4; i < std::size(stages); i++)
          batch.Bind(stages[i], sparse_mappings, kSparseBufferArgumentIndex);
      }
      auto commands = batch.Before(&data->cmd_head);

      const bool labelled = current->type == EncoderType::Clear || record_totals_ || trace::Heavy(trace::Pass);
      if constexpr (Metal4)
        if (!keep && !labelled && root_patches.empty()) {
          MTL4CommandBuffer_encodeRenderPass(
              cmdbuf, &render_pass_info, attachment.sample_buffer ? &attachment : nullptr, commands, sync.update
          );
          break;
        }
      auto encoder = attachment.sample_buffer ? cmdbuf.renderCommandEncoder(render_pass_info, attachment)
                                              : cmdbuf.renderCommandEncoder(render_pass_info);
      if (current->type == EncoderType::Clear)
        encoder.setLabel(WMT::String::string("ClearPass", WMTUTF8StringEncoding));
      else if (labelled) {
        auto label = "render " + device_->PassName(current, !profile_);
        if (trace::Heavy(trace::Pass))
          TRACE_IN(Pass, "queue ", this, ": ", label);
        if (record_totals_) {
          SnapshotGPURecords(records, current, label, inflight.records);
          for (auto most = data->most; most; most = most->next)
            inflight.most.emplace_back(label, most);
        }
        encoder.setLabel(WMT::String::string(label.c_str(), WMTUTF8StringEncoding));
      }
      open.update = sync.update;
      if (keep)
        open.encoder = encoder;
      draw(encoder, commands);
      break;
    }
    case EncoderType::Blit: {
      auto data = static_cast<BlitEncoderData *>(current);
      const bool keep = force_keep;
      if (open.blit_encoder.handle) {
        open.blit_encoder.encodeCommands(&data->cmd_head);
        if (!keep)
          open.EndBlit();
        break;
      }
      if (diag::trace_encoders)
        inflight.physical[WMTMetal4Blit]++;
      if constexpr (Metal4) {
        if (!keep) {
          cmdbuf.encodeComputePass(
              attachment.sample_buffer ? &attachment : nullptr, sync.waits, sync.wait_count,
              std::array{std::pair<const void *, uint32_t>(&data->cmd_head, WMTMetal4Blit)}, sync.update
          );
          break;
        }
      }
      auto encoder = attachment.sample_buffer ? cmdbuf.blitCommandEncoderWithSampleBuffers(&attachment, 1)
                                              : cmdbuf.blitCommandEncoder();
      wait(encoder);
      encoder.encodeCommands(&data->cmd_head);
      if (keep) {
        open.blit_encoder = encoder;
        open.blit_update = sync.update;
      } else {
        end(encoder);
      }
      break;
    }
    case EncoderType::Compute: {
      auto data = static_cast<ComputeEncoderData *>(current);
      const bool keep = force_keep;
      if constexpr (!Metal4) {
        if (open.compute_encoder.handle) {
          if (open.compute_concurrent && compute_join_ordered) {
            wmtcmd_compute_memory_barrier barrier{};
            barrier.type = WMTComputeCommandMemoryBarrier;
            barrier.scope = WMTBarrierScopeBuffers | WMTBarrierScopeTextures;
            open.compute_encoder.encodeCommands(reinterpret_cast<const wmtcmd_compute_nop *>(&barrier));
          }
          open.compute_encoder.encodeCommands(&data->cmd_head);
          if (!keep)
            open.EndCompute();
          break;
        }
      }
      if (diag::trace_encoders)
        inflight.physical[WMTMetal4Compute]++;
      // Metal 4: a pass with no label is one call of the bridge's (encodeComputePass)
      if constexpr (Metal4)
        if (!record_totals_ && !trace::Heavy(trace::Pass)) {
          wmtcmd_compute_setbuffer binding{};
          bool bind = sparse_mappings || data->rays;
          if (bind) {
            inflight.sparse_mappings = sparse_mappings;
            binding.type = WMTComputeCommandSetBuffer;
            binding.buffer = sparse_mappings ? sparse_mappings.handle : device_->GetNullBufferHandle();
            binding.index = kSparseBufferArgumentIndex;
          }
          cmdbuf.encodeComputePass(
              attachment.sample_buffer ? &attachment : nullptr, sync.waits, sync.wait_count,
              std::array{std::pair<const void *, uint32_t>(bind ? &binding : nullptr, WMTMetal4Compute),
                         std::pair<const void *, uint32_t>(&data->cmd_head, WMTMetal4Compute)},
              sync.update
          );
          break;
        }
      bool concurrent = compute_conc_override >= 0
                            ? (compute_conc_override != 0)
                            : DispatchesOverlap(reinterpret_cast<const wmtcmd_base *>(&data->cmd_head));
      auto encoder = attachment.sample_buffer ? cmdbuf.computeCommandEncoder(attachment, concurrent)
                                              : cmdbuf.computeCommandEncoder(concurrent);
      if (record_totals_ || trace::Heavy(trace::Pass)) {
        auto label = "compute " + device_->PassName(current, !profile_);
        if (trace::Heavy(trace::Pass))
          TRACE_IN(Pass, "queue ", this, ": ", label);
        if (record_totals_)
          SnapshotGPURecords(records, current, label, inflight.records);
        encoder.setLabel(WMT::String::string(label.c_str(), WMTUTF8StringEncoding));
      }
      wait(encoder);
      if (sparse_mappings || data->rays) {
        inflight.sparse_mappings = sparse_mappings;
        wmtcmd_compute_setbuffer binding{};
        binding.type = WMTComputeCommandSetBuffer;
        binding.buffer = sparse_mappings ? sparse_mappings.handle : device_->GetNullBufferHandle();
        binding.index = kSparseBufferArgumentIndex;
        encoder.encodeCommands(reinterpret_cast<const wmtcmd_compute_nop *>(&binding));
      }
      encoder.encodeCommands(&data->cmd_head);
      if constexpr (!Metal4) {
        if (keep) {
          open.compute_encoder = encoder;
          open.compute_update = sync.update;
          open.compute_concurrent = concurrent;
          break;
        }
      }
      end(encoder);
      break;
    }
    case EncoderType::ComputeParts: {
      auto data = static_cast<ComputePartsEncoderData *>(current);
      auto size = data->indirect ? WMTSize{data->indirect->ThreadGroupCountX, data->indirect->ThreadGroupCountY,
                                         data->indirect->ThreadGroupCountZ} : data->size;
      const std::array<uint64_t, 3> extent{size.width, size.height, size.depth};
      auto pipeline = reinterpret_cast<const wmtcmd_compute_setpso *>(data->cmd_head.next.ptr);
      assert(pipeline->type == WMTComputeCommandSetPSO);
      if (diag::trace_encoders)
        inflight.physical[WMTMetal4Compute]++;
      auto encoder = attachment.sample_buffer ? cmdbuf.computeCommandEncoder(attachment, true)
                                              : cmdbuf.computeCommandEncoder(true);
      wait(encoder);
      if (sparse_mappings) {
        inflight.sparse_mappings = sparse_mappings;
        wmtcmd_compute_setbuffer binding{};
        binding.type = WMTComputeCommandSetBuffer;
        binding.buffer = sparse_mappings;
        binding.index = kSparseBufferArgumentIndex;
        encoder.encodeCommands(reinterpret_cast<const wmtcmd_compute_nop *>(&binding));
      }
      encoder.encodeCommands(&data->cmd_head);
      auto parts = [&](auto &parts, std::array<uint64_t, 3> origin, std::array<uint64_t, 3> size) -> void {
        if (size[0] * size[1] * size[2] > data->at_once) {
          auto axis = std::max_element(size.begin(), size.end()) - size.begin();
          auto half = size;
          half[axis] /= 2;
          parts(parts, origin, half);
          origin[axis] += half[axis];
          size[axis] -= half[axis];
          return parts(parts, origin, size);
        }
        wmtcmd_compute_dispatch_part part{};
        part.type = WMTComputeCommandDispatchPart;
        part.origin = {origin[0], origin[1], origin[2]};
        part.size = {size[0], size[1], size[2]};
        part.threadgroup_size = pipeline->threadgroup_size;
        encoder.encodeCommands(reinterpret_cast<const wmtcmd_compute_nop *>(&part));
        wmtcmd_compute_memory_barrier barrier{};
        barrier.type = WMTComputeCommandMemoryBarrier;
        barrier.scope = WMTBarrierScopeBuffers | WMTBarrierScopeTextures;
        encoder.encodeCommands(reinterpret_cast<const wmtcmd_compute_nop *>(&barrier));
      };
      parts(parts, {}, extent);
      end(encoder);
      break;
    }
    case EncoderType::Resolve: {
      auto data = static_cast<ResolveEncoderData *>(current);

      auto info = BuildRenderPassInfo(*data);

      if (diag::trace_encoders)
        inflight.physical[WMTMetal4Render]++;
      auto encoder = attachment.sample_buffer ? cmdbuf.renderCommandEncoder(info, attachment)
                                              : cmdbuf.renderCommandEncoder(info);
      for (unsigned i = 0; i < sync.wait_count; i++)
        encoder.waitForFence(sync.waits[i], WMTRenderStageFragment);
      encoder.setLabel(WMT::String::string("ResolvePass", WMTUTF8StringEncoding));
      if (sync.update.handle)
        encoder.updateFence(sync.update, WMTRenderStageFragment);
      encoder.endEncoding();

      break;
    }
    case EncoderType::Settle:
      // the encoding threads' aliasing barriers (Parallel); the queue's are the scope's (OrderAliases). none while no
      // reserved buffer's tile was mapped (SparseTilesMapped) and no two buffers over the application's memory were
      // alive (ImportedAliases)
      if constexpr (Metal4)
        if (device_->SparseTilesMapped() || device_->ImportedAliases())
          cmdbuf.orderAliases(true);
      break;
    default:
      break;
    }
    return true;
  }

  // the sample of a pass's timestamps in the command buffer's samples: the slot its encoder's end writes, which the
  // completion thread gives its queries
  void
  Sample(InflightCommandBuffer &inflight, const EncoderData *pass, WMTSampleBufferAttachmentInfo &attachment,
         std::span<Stamp *const> markers = {}) {
    if (!inflight.samples && !(inflight.samples = device_->timestamp_samples.Take(device_->GetMTLDevice(), true, Metal4))) {
      ERR("EndQuery: Metal has no counter sample buffer for a timestamp");
      return;
    }
    if (pass->start_stamps) {
      if (!attachment.sample_buffer)
        attachment = {inflight.samples, inflight.sampled.size(), ~0ull /* MTLCounterDontSample */};
      else if (attachment.start_of_encoder_sample_index == ~0ull)
        attachment.start_of_encoder_sample_index = inflight.sampled.size();
      auto &[slot, taken] = inflight.sampled.emplace_back();
      slot = attachment.start_of_encoder_sample_index;
      for (auto stamp = pass->start_stamps; stamp; stamp = stamp->next)
        taken.push_back({stamp->heap, stamp->query});
    }
    if (pass->stamps || !markers.empty()) {
      // the profile's sample of the pass's end is the queries' too
      if (!attachment.sample_buffer)
        attachment = {inflight.samples, ~0ull /* MTLCounterDontSample */, inflight.sampled.size()};
      else if (attachment.end_of_encoder_sample_index == ~0ull)
        attachment.end_of_encoder_sample_index = inflight.sampled.size();
      auto &[slot, taken] = inflight.sampled.emplace_back();
      slot = attachment.end_of_encoder_sample_index;
      auto take = [&](Stamp *stamp) {
        for (; stamp; stamp = stamp->next)
          taken.push_back({stamp->heap, stamp->query});
      };
      take(pass->stamps);
      for (auto marker : markers)
        take(marker);
    }
  }

  // a resolve into a readback buffer, of the queries as the command buffer's samples so far leave them
  static void
  ReadBack(InflightCommandBuffer &inflight, const ResolveTimestampsData *data) {
    inflight.resolves.push_back({data->heap, data->start, data->count, data->readback,
                                 static_cast<char *>(data->memory) + data->dst_offset, inflight.sampled.size()});
  }

  // what EncodeParallel did with a run: a run it declines is the queue's thread's to encode
  enum class Parts { Encoded, Declined, Lost };

  // encodes passes on the encoding threads, in parts of about the same cost: the first part follows what the scope's
  // command buffer has, and the scope ends with the last part's
  Parts
  EncodeParallel(
      CommittingScope &scope, std::span<const ParallelPass> passes, const RecordedLists &recorded,
      std::span<const ListJoin> joins, uint64_t commands, WMT::Buffer sparse_mappings
  ) {
    auto keeps = [&](const ParallelPass &pass) {
      return pass.list < joins.size() && joins[pass.list].last == pass.data;
    };
    auto parts = unsigned(std::min<uint64_t>({EncodeThreads(), commands / std::max<uint64_t>(kChunkCommands, 1), passes.size()}));
    // where each part begins, and the end: not inside a render pass that goes on in the next list's first, and none of
    // less than a thread is given, as beside one pass with nearly all the run's commands
    std::vector<size_t> bounds{0};
    uint64_t sum = 0, begun = 0;
    bool going = false;
    for (size_t i = 0; i + 1 < passes.size() && bounds.size() < parts; i++) {
      if (passes[i].data->type == EncoderType::Render)
        going = keeps(passes[i]);
      sum += Commands(passes[i].data);
      if (sum * parts >= commands * bounds.size() && !going && sum - begun >= kChunkCommands &&
          commands - sum >= kChunkCommands) {
        bounds.push_back(i + 1);
        begun = sum;
      }
    }
    if (bounds.size() == 1)
      return Parts::Declined;
    bounds.push_back(passes.size());
    parts = bounds.size() - 1;
    if (encode_threads_.size() + 1 < parts) {
      std::lock_guard<mullion::mutex> lock(encode_mutex_);
      while (encode_threads_.size() + 1 < parts)
        encode_threads_.emplace_back([this] { EncodeWorker(); });
    }
    // each later part's samples and resolves, which become the slot's with its command buffer. a part with
    // timestamps samples into a buffer of its own, taken without waiting: the parts hold theirs until all are encoded,
    // so one that waited could wait for another's. where none is free the queue's thread encodes the run, waiting for
    // one as it does alone
    std::vector<InflightCommandBuffer> own(parts);
    for (unsigned k = 0; k < parts; k++) {
      auto &samples = (k ? own[k] : *scope.inflight).samples;
      if (!samples &&
          std::any_of(
              passes.begin() + bounds[k], passes.begin() + bounds[k + 1],
              [](auto &pass) { return pass.data->stamps || pass.data->start_stamps; }
          ) &&
          !(samples = device_->timestamp_samples.Take(device_->GetMTLDevice(), false, Metal4))) {
        for (auto &part : own)
          if (part.samples)
            device_->timestamp_samples.Return(std::move(part.samples));
        return Parts::Declined;
      }
    }
    // the passes' waits and updates are the queue's, in their order
    std::vector<PassSync> syncs;
    syncs.reserve(passes.size());
    going = false;
    for (size_t i = 0; i < passes.size(); i++) {
      auto pass = passes[i].data;
      if (auto &list = recorded[passes[i].list]; list.boundary && list.entry == pass)
        order_next_ = true;
      bool joins_open = going && pass->type != EncoderType::Null;
      syncs.push_back(
          joins_open || pass->type == EncoderType::ResolveTimestamps
              ? PassSync{}
              : NextSync(pass, !keeps(passes[i]) && !sparse_mappings)
      );
      if (pass->type == EncoderType::Render)
        going = keeps(passes[i]);
    }
    std::vector<WMT::Reference<MetalCommandBuffer>> buffers(parts);
    buffers[0] = scope.inflight->cmdbuf;
    // whether each part begins after an aliasing barrier that no encoder has taken yet: one a part ends with is the
    // next part's, as OrderAliases carries it to the next command buffer. the last's is the queue's after them
    std::vector<bool> carried(parts + 1);
    carried[0] = order_aliases_;
    const bool mapped = device_->SparseTilesMapped() || device_->ImportedAliases();
    for (unsigned k = 0; k < parts; k++) {
      carried[k + 1] = carried[k];
      for (auto i = bounds[k]; i < bounds[k + 1]; i++)
        if (passes[i].data->type == EncoderType::Settle)
          carried[k + 1] = carried[k + 1] || mapped;
        else if (passes[i].data->type != EncoderType::Null && passes[i].data->type != EncoderType::ResolveTimestamps)
          carried[k + 1] = false;
    }
    // a part's command buffer is the slot's after the one before, which commits it next
    const uint64_t first = Metal4 ? inflight_cmdbuf_seq_.load(std::memory_order_relaxed) : 0;
    for (unsigned k = 1; k < parts; k++) {
      buffers[k] = submit_.Begin(first + k);
      if (!buffers[k]) {
        device_->LoseDevice();
        return Parts::Lost;
      }
      if constexpr (Metal4) {
        // each part's encoders run apart from the first part's, so each orders aliased memory itself
        if (order_aliases_ || carried[k])
          buffers[k].orderAliases();
      }
    }
    // the parts the encoding threads have yet to finish, under the lock
    unsigned left = parts - 1;
    std::atomic<bool> lost = false;
    // the application's events open on each part's command buffer: the first part's are the slot's, and each later
    // part's become the slot's with its command buffer
    std::vector<diag::DebugGroups> groups(parts);
    auto part = [&](unsigned k) {
      auto &inflight = k ? own[k] : *scope.inflight;
      OpenPass render;
      auto &open = k ? groups[k] : scope.inflight->groups;
      for (auto i = bounds[k]; i < bounds[k + 1] && !lost; i++) {
        auto [pass, list] = passes[i];
        if (diag::events && !render.encoder.handle)
          open.Enter(buffers[k], queue_events_ + (pass->event_path ? pass->event_path : ""));
        auto following = list < joins.size() ? joins.subspan(list) : std::span<const ListJoin>{};
        WMTSampleBufferAttachmentInfo attachment{};
        if (!render.encoder.handle && (pass->start_stamps || pass->stamps))
          Sample(inflight, pass, attachment);
        if (pass->type == EncoderType::ResolveTimestamps)
          ReadBack(inflight, static_cast<const ResolveTimestampsData *>(pass));
        else if (!EncodePass(
                     buffers[k], pass, attachment, sparse_mappings, inflight, nullptr, syncs[i], render, following
                 ))
          lost = true;
      }
      render.EndCompute();
      render.EndBlit();
    };
    {
      std::lock_guard<mullion::mutex> lock(encode_mutex_);
      for (unsigned k = 1; k < parts; k++)
        encode_jobs_.emplace_back([&, k] {
          {
            // the encoders this thread makes are released with the pool, before the queue's thread hears of it
            auto pool = WMT::MakeAutoreleasePool();
            part(k);
          }
          std::lock_guard<mullion::mutex> lock(encode_mutex_);
          if (!--left)
            encoded_.notify_all();
        });
      encode_changed_.notify_all();
    }
    part(0);
    {
      std::unique_lock<mullion::mutex> lock(encode_mutex_);
      encoded_.wait(lock, [&] { return !left; });
    }
    for (unsigned k = 0; k < parts; k++) {
      for (auto i = bounds[k]; i < bounds[k + 1]; i++)
        scope.inflight->encoders[size_t(passes[i].data->type)]++;
      order_aliases_ = carried[k + 1];
      if (sparse_mappings)
        scope.inflight->sparse_mappings = sparse_mappings;
      if (k + 1 < parts) {
        scope.End();
        scope.Start(std::move(buffers[k + 1]));
        scope.inflight->groups = std::move(groups[k + 1]);
        scope.inflight->samples = std::move(own[k + 1].samples);
        scope.inflight->sampled = std::move(own[k + 1].sampled);
        scope.inflight->resolves = std::move(own[k + 1].resolves);
      }
    }
    return lost ? Parts::Lost : Parts::Encoded;
  }

  // the build that gives back the structure serialized at `Source` (CopyRaytracingAccelerationStructure,
  // DESERIALIZE): a serialized structure is its inputs. `read` gives GPU memory
  template <typename Read>
  bool
  Deserialized(
      D3D12_GPU_VIRTUAL_ADDRESS Source, D3D12_GPU_VIRTUAL_ADDRESS Destination, Read &&read,
      D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC &desc, std::vector<D3D12_RAYTRACING_GEOMETRY_DESC> &geometries,
      std::vector<D3D12_RAYTRACING_INSTANCE_DESC> &instances
  ) {
    D3D12_SERIALIZED_RAYTRACING_ACCELERATION_STRUCTURE_HEADER header;
    auto header_bytes = read(Source, sizeof(header));
    if (header_bytes.empty())
      return false;
    memcpy(&header, header_bytes.data(), sizeof(header));
    if (device_->CheckDriverMatchingIdentifier(
            D3D12_SERIALIZED_DATA_RAYTRACING_ACCELERATION_STRUCTURE, &header.DriverMatchingIdentifier
        ) != D3D12_DRIVER_MATCHING_IDENTIFIER_COMPATIBLE_WITH_DEVICE) {
      ERR("CopyRaytracingAccelerationStructure: nothing this device serialized is at the source address");
      return false;
    }
    SerializedInputs described;
    auto pointers = header.NumBottomLevelAccelerationStructurePointersAfterHeader;
    auto inputs = read(Source + SerializedInputsOffset(pointers), sizeof(described));
    if (inputs.empty())
      return false;
    memcpy(&described, inputs.data(), sizeof(described));
    bool top = described.type == D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL;
    auto bytes = read(Source, SerializedLayout(top, described.count, described.size).data);
    if (bytes.empty())
      return false;
    desc = {Destination};
    DeserializedInputs(described, bytes.data(), Source, desc.Inputs, geometries, instances);
    return true;
  }

  // a deserialized build gets its scratch from the recording like any other build
  HRESULT
  Place(D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC &desc, const std::vector<D3D12_RAYTRACING_INSTANCE_DESC> &instances) {
    if (instances.empty())
      return S_OK;
    D3D12_HEAP_PROPERTIES props{D3D12_HEAP_TYPE_UPLOAD};
    auto size = instances.size() * sizeof(instances[0]);
    D3D12_RESOURCE_DESC of{D3D12_RESOURCE_DIMENSION_BUFFER, 0, size, 1, 1, 1, DXGI_FORMAT_UNKNOWN, {1, 0},
                           D3D12_TEXTURE_LAYOUT_ROW_MAJOR};
    auto hr = device_->CreateCommittedResource(
        &props, D3D12_HEAP_FLAG_NONE, &of, D3D12_RESOURCE_STATE_GENERIC_READ, nullptr, IID_PPV_ARGS(&own_instances_)
    );
    if (FAILED(hr))
      return hr;
    void *mapped;
    hr = own_instances_->Map(0, nullptr, &mapped);
    if (FAILED(hr))
      return hr;
    memcpy(mapped, instances.data(), size);
    desc.Inputs.InstanceDescs = own_instances_->GetGPUVirtualAddress();
    return S_OK;
  }

  // a marker is an instant, which no pass is named by
  void STDMETHODCALLTYPE SetMarker(UINT metadata, const void *data, UINT size) {};

  // the queue's events hold the lists executed in them: the queue's thread keeps their path, in order with the lists
  void STDMETHODCALLTYPE
  BeginEvent(UINT metadata, const void *data, UINT size) {
    if (diag::events)
      Hold([this, name = diag::EventName(metadata, data, size)] { diag::PushEvent(queue_events_, name); }, true);
  };

  void STDMETHODCALLTYPE
  EndEvent() {
    if (diag::events)
      Hold([this] { diag::PopEvent(queue_events_); }, true);
  };

  // the first Signal of `fence` to reach `value`, if a Wait of `device` can wait for it on the GPU: committed, and of
  // the same device. under the fence's following_mutex
  static const MTLD3D12Fence::Following *
  FirstReaching(MTLD3D12Fence *fence, uint64_t value, const void *device) {
    auto &followed = fence->following;
    auto first = std::find_if(followed.begin(), followed.end(), [&](auto &signal) { return signal.value >= value; });
    return first != followed.end() && first->committed && !first->cpu && first->device == device ? &*first : nullptr;
  }

  // a Signal's command buffer `seq` of `event` is committed: a Wait for a value it is the first to reach waits for it
  // on the GPU from now on, and one that came first opens its gate behind such a wait (MTLD3D12Fence::Opener). it may
  // run on another thread as the queue goes, so it has what it needs of the queue's, and `queue` only names it
  static void
  Follow(
      const void *queue, const void *device, const WMT::Reference<WMT::SharedEvent> &event, MTLD3D12Fence *fence,
      uint64_t Value, uint64_t seq
  ) {
    std::vector<std::pair<MTLD3D12Fence::Opener, MTLD3D12Fence::Following>> due;
    {
      std::lock_guard<mullion::mutex> lock(fence->following_mutex);
      // gone when the CPU has seen it reached, or the fence was signaled from the CPU since
      auto signal = std::find_if(fence->following.begin(), fence->following.end(), [&](auto &signal) {
        return signal.seq == seq && signal.value == Value && signal.event.handle == event.handle;
      });
      if (signal == fence->following.end())
        return;
      signal->committed = true;
      std::erase_if(fence->openers, [&](auto &opener) {
        if (!*opener.closed)
          return true;
        auto first = FirstReaching(fence, opener.value, opener.device);
        if (!first)
          return false;
        due.emplace_back(std::move(opener), *first);
        return true;
      });
    }
    if (!due.empty() && Logger::logLevel() == LogLevel::Trace)
      TRACE(GetTickCount64(), " ms, queue ", queue, ": Signal of fence ", fence, " to ", Value, " opens ", due.size(),
            " gates on the GPU");
    for (auto &[opener, first] : due)
      opener.open(first);
  }

  // patched by overlays, as ExecuteCommandLists is
  MULLION_HOTPATCHABLE
  HRESULT STDMETHODCALLTYPE
  Signal(ID3D12Fence *pFence, UINT64 Value) {
    // from the CPU, once the work before has completed and what it left for the CPU is done
    auto work = [this, fence = Com<MTLD3D12Fence, false>(static_cast<MTLD3D12Fence *>(pFence)), Value,
                 targets = device_->TargetVersion()] {
      // a Signal can hand a wrapped target to D3D11On12 before any list uses it
      if ((waited_ || targets > targets_ready_.load(std::memory_order_relaxed)) &&
          !StartCommitting().PrepareTargets(targets))
        return;
      // after a submission another thread is in the middle of
      std::lock_guard<mullion::mutex> lock(mutex_commit_);
      if (ends_since_signal_)
        ends_between_signals_ = std::exchange(ends_since_signal_, 0);
      // the Signal takes its place among the fence's in the queue's order, and a GPU wait for it waits until its
      // buffer is committed: one for a buffer behind a closed gate could outlast Metal's patience
      const auto seq = inflight_cmdbuf_seq_ - 1;
      if constexpr (Metal4) {
        std::lock_guard<mullion::mutex> lock(fence->following_mutex);
        auto &followed = fence->following;
        auto at = std::find_if(followed.begin(), followed.end(), [&](auto &signal) { return signal.value > Value; });
        followed.insert(
            at, {Value, device_, completion_->event, seq, false, readback_seq_ > retired_->value.load(), retired_}
        );
        // a Wait for a value the oldest reached waits on the CPU: a later Signal is no GPU wait for it
        while (followed.size() > MTLD3D12Fence::kFollowed) {
          std::erase_if(fence->openers, [&](auto &opener) { return opener.value <= followed.front().value; });
          followed.pop_front();
        }
      }
      // before a Wait for it opens, whose queue retires behind this
      retired_->Expect(seq, [=, this] {
        Trace("fence ", fence.ptr(), " reaches ", Value);
        FLIGHT_HEAVY(Sync, "fence %p reaches %llu", fence.ptr(), Value);
        fence->Signaled(Value);
        // a Wait after a later Signal has set the fence back waits for the next to its value, not for this one again.
        // not before the value is there: a Wait in between would follow a later Signal
        if constexpr (Metal4) {
          std::lock_guard<mullion::mutex> lock(fence->following_mutex);
          std::erase_if(fence->following, [&](auto &signal) {
            return signal.seq == seq && signal.value == Value && signal.event.handle == completion_->event.handle;
          });
        }
      });
      if constexpr (Metal4)
        gate_->After([queue = this, device = device_, completion = completion_, fence, Value, seq] {
          completion->Signal(seq);
          Follow(queue, device, completion->event, fence.ptr(), Value, seq);
        });
    };
    Trace("Signal of fence ", pFence, " to ", Value);
    FLIGHT_HEAVY(Sync, "queue %p: Signal of fence %p to %llu", this, pFence, Value);
    if (!Hold(work))
      work();
    return S_OK;
  };

private:
  std::shared_ptr<Gate>
  WaitGate(MTLD3D12Fence *fence, uint64_t value) {
    // a wait stays satisfied even if another thread rewinds the fence
    if (value <= fence->completion->value.load())
      return {};

    auto gate = std::make_shared<Gate>();
    gate->device = device_;
    gate->closed = true;
    // a value a Signal of this device's is the first to reach, after work it has committed, is waited for on the GPU:
    // what the queue commits from here on waits for the Signal's command buffer, which can only take as long as its
    // work. a value no such Signal has given yet closes the gate, which that Signal opens the same way once it is
    // committed (Follow), or the CPU once it sees the value
    if constexpr (Metal4) {
      auto open = [gate, queue = submit_.queue](const MTLD3D12Fence::Following &first) mutable {
        gate->OpenOnGPU(first, [&](auto &signal, uint64_t number) { queue.waitForEvent(signal, number); });
      };
      std::unique_lock<mullion::mutex> lock(fence->following_mutex);
      if (fence->completion->value < value) {
        if (auto found = FirstReaching(fence, value, device_)) {
          auto first = *found;
          lock.unlock();
          open(first);
        } else {
          std::erase_if(fence->openers, [](auto &opener) { return !*opener.closed; });
          fence->openers.push_back({value, device_, std::shared_ptr<std::atomic<bool>>(gate, &gate->closed), open});
        }
      }
    }
    if (gate->closed)
      fence->completion->Expect(value, [gate] { gate->Open(); });
    return gate;
  }

public:
  HRESULT STDMETHODCALLTYPE
  Wait(ID3D12Fence *pFence, UINT64 Value) {
    auto gate = WaitGate(static_cast<MTLD3D12Fence *>(pFence), Value);
    bool closed = gate && gate->closed;
    bool waits = gate && gate->Waits();
    Trace("Wait for fence ", pFence, " at ", Value,
          closed ? ", which holds the queue" : waits ? ", which waits on the GPU" : ", which it has had");
    FLIGHT_HEAVY(Sync, "queue %p: Wait for fence %p at %llu, holding %llu", this, pFence, Value, uint64_t(closed));
    // MULLION_TRACE_SYNC: only the Waits that hold the queue's work back, which a hang waits on; heavy has every one
    if (closed && !trace_sync_)
      TRACE_IN(Sync, "queue ", this, ": Wait for fence ", pFence, " at ", Value, " holds the queue's work");
    if (!waits)
      return S_OK;

    auto work = [this, gate = std::move(gate)] {
      wait_while(gate_->closed, true);
      {
        // after a submission another thread is in the middle of
        std::scoped_lock lock(mutex_commit_, held_mutex_);
        if (held_stop_)
          return;
        if constexpr (Metal4)
          gate->Install([this](auto &signal, uint64_t number) { submit_.queue.waitForEvent(signal, number); });
        if (waited_)
          gate->before = std::move(gate_);
        gate_ = gate;
        native_ui_.prepared = 0;
        waited_ = true;
        held_changed_.notify_all();
      }
    };
    Hold(std::move(work), true);
    return S_OK;
  };

  HRESULT STDMETHODCALLTYPE
  GetTimestampFrequency(UINT64 *pFrequency) {
    if (!pFrequency)
      return FAIL(E_INVALIDARG);
    *pFrequency = timestamp_frequency_;
    return S_OK;
  };

  // the GPU timestamp paired with the performance counter halfway through taking it
  HRESULT STDMETHODCALLTYPE
  GetClockCalibration(UINT64 *gpu_timestamp, UINT64 *cpu_timestamp) {
    if (!gpu_timestamp || !cpu_timestamp)
      return FAIL(E_INVALIDARG);
    LARGE_INTEGER before, after;
    uint64_t metal_cpu;
    QueryPerformanceCounter(&before);
    device_->GetMTLDevice().sampleTimestamps(metal_cpu, *gpu_timestamp);
    *gpu_timestamp = Rescale(*gpu_timestamp, timestamp_frequency_, kGPUTimestampFrequency);
    QueryPerformanceCounter(&after);
    *cpu_timestamp = before.QuadPart + (after.QuadPart - before.QuadPart) / 2;
    return S_OK;
  };

  D3D12_COMMAND_QUEUE_DESC *STDMETHODCALLTYPE
  GetDesc(D3D12_COMMAND_QUEUE_DESC *__ret) {
    *__ret = desc_;
    return __ret;
  };

  HRESULT STDMETHODCALLTYPE
  CreateSwapChain(
      IDXGIFactory1 *pFactory, HWND hWnd, const DXGI_SWAP_CHAIN_DESC1 *pDesc,
      const DXGI_SWAP_CHAIN_FULLSCREEN_DESC *pFullscreenDesc, IDXGISwapChain1 **ppSwapChain
  ) {
    if (desc_.Type != D3D12_COMMAND_LIST_TYPE_DIRECT)
      return FAIL(DXGI_ERROR_INVALID_CALL);
    if (hWnd == GetDesktopWindow())
      return FAIL(E_ACCESSDENIED);
    return mullion::CreateSwapChain(pFactory, device_, this, hWnd, pDesc, pFullscreenDesc, ppSwapChain);
  }

  // the presents the queue holds back keep their swap chains: they are run first, unless the queue waits for a fence,
  // which only the application ends
  void STDMETHODCALLTYPE
  ReleasedSwapChains() override {
    std::unique_lock<mullion::mutex> lock(held_mutex_);
    held_changed_.wait(lock, [&] { return held_.empty() || gate_->closed; });
  }

  HRESULT
  Present(
      IUnknown *swapchain, Presenter *presenter, ID3D12Resource *backbuffer, TextureViewKey view,
      FrameLatency *latency, double after, uint64_t id, uint64_t number, ID3D12Resource *previous,
      std::vector<PresentCopy> copies, SpatialScaler *scaler, WMT::Texture upscaled, bool occluded, UINT flags,
      AsyncPresenter *async_presenter
  ) override {
    if (device_->NamesPasses()) {
      std::chrono::steady_clock::time_point unset;
      device_->first_present.compare_exchange_strong(unset, std::chrono::steady_clock::now());
    }
    auto state = presenter->synchronizeLayerProperties(number + 1);
    state.layer_props.display_sync_enabled = after > 0;
    const bool defer = flags & DXGI_PRESENT_DO_NOT_WAIT;
    if ((defer || Holding()) &&
        Hold([this, swapchain = Com(swapchain), presenter, backbuffer = Com(backbuffer), view, latency, after,
              id, number, state, previous = Com(previous), copies, scaler = Rc(scaler),
              upscaled = WMT::Reference<WMT::Texture>(upscaled), occluded, async_presenter = Rc(async_presenter)] {
          if (FAILED(Commit(
                  presenter, backbuffer.ptr(), view, state, latency, after, id, number, previous.ptr(), copies,
                  scaler.ptr(), upscaled, occluded, async_presenter.ptr()
              )))
            latency->release();
        }, defer))
      return S_OK;
    return Commit(
        presenter, backbuffer, view, state, latency, after, id, number, previous, copies, scaler, upscaled,
        occluded, async_presenter
    );
  }

  void
  DumpFrame(ID3D12Resource *backbuffer, InflightCommandBuffer &inflight, uint64_t id, uint64_t number) {
    static const auto range = [] {
      std::array<uint64_t, 2> range{};
      auto begin = dump_frames.data(), end = begin + dump_frames.size();
      auto first = std::from_chars(begin, end, range[0]);
      if (first.ec == std::errc() && first.ptr != end && *first.ptr == ':') {
        auto count = std::from_chars(first.ptr + 1, end, range[1]);
        if (count.ec == std::errc() && count.ptr == end)
          return range;
      }
      ERR("D3D12 frame range invalid: expected first:count");
      return std::array<uint64_t, 2>{};
    }();
    if (number < range[0] || number - range[0] >= range[1])
      return;
    static const auto directory = [] {
      auto path = env::getEnvVar("MULLION_LOG_PATH");
      if (path.empty() || path == "none") {
        WARN("D3D12 frame directory missing: MULLION_LOG_PATH must name a directory");
        return std::string();
      }
      return path + (path.back() == '/' ? "" : "/");
    }();
    if (directory.empty())
      return;
    D3D12_RESOURCE_DESC desc;
    backbuffer->GetDesc(&desc);
    D3D12_PLACED_SUBRESOURCE_FOOTPRINT footprint;
    UINT64 row, size;
    device_->GetCopyableFootprints(&desc, 0, 1, 0, &footprint, nullptr, &row, &size);
    std::ostringstream name;
    name << directory << env::getExeBaseName() << "_swap_" << GetCurrentProcessId() << "_" << id << "_"
         << std::setfill('0') << std::setw(std::numeric_limits<uint64_t>::digits10 + 1) << number << ".frame";
    auto path = name.str();
    WMTBufferInfo info{.length = size, .options = WMTResourceStorageModeShared};
    info.memory.set(nullptr);
    WMT::Reference<WMT::Buffer> buffer = device_->GetMTLDevice().newBuffer(info);
    if (!buffer) {
      ERR("D3D12 frame failed: ", path, ": readback allocation failed");
      return;
    }
    auto resource = static_cast<MTLD3D12Resource *>(backbuffer);
    auto &view = resource->texture->view(resource->texture->fullView);
    wmtcmd_blit_copy_from_texture_to_buffer copy{.type = WMTBlitCommandCopyFromTextureToBuffer};
    copy.src = view.texture.handle;
    copy.size = {uint32_t(desc.Width), desc.Height, 1};
    copy.dst = buffer.handle;
    copy.bytes_per_row = footprint.Footprint.RowPitch;
    if (diag::trace_encoders)
      inflight.physical[WMTMetal4Blit]++;
    auto blit = inflight.cmdbuf.blitCommandEncoder();
    WaitAll([&](WMT::Fence fence) { blit.waitForFence(fence); });
    blit.encodeCommands((const wmtcmd_blit_nop *)&copy);
    if constexpr (!Metal4)
      blit.updateFence(fence_);
    blit.endEncoding();
    inflight.completed = [present = std::move(inflight.completed), buffer, pixels = info.memory.get(),
                          cmdbuf = inflight.cmdbuf, desc, footprint, row, number, path]() mutable {
      if (present)
        present();
      // Metal 4's completion comes when the GPU is done, before the status does (SettleFeedback): only an error fails
      if (cmdbuf.status() == WMTCommandBufferStatusError) {
        ERR("D3D12 frame failed: ", path, ": GPU work failed");
        return;
      }
      std::ofstream file(str::topath(path.c_str()).c_str(), std::ios::binary);
      file << "mullion frame " << number << ' ' << desc.Width << ' ' << desc.Height << ' ' << uint32_t(desc.Format)
           << ' ' << row << '\n';
      for (UINT y = 0; y < desc.Height && file; y++)
        file.write((const char *)pixels + uint64_t(y) * footprint.Footprint.RowPitch, row);
      file.close();
      if (!file)
        ERR("D3D12 frame failed: ", path, ": file could not be written");
      else
        Logger::info(str::format("D3D12 frame written: ", path));
    };
  }

  HRESULT
  Commit(
      Presenter *presenter, ID3D12Resource *backbuffer, TextureViewKey shown, const Presenter::PresentState &state,
      FrameLatency *latency, double after, uint64_t id, uint64_t number, ID3D12Resource *previous,
      const std::vector<PresentCopy> &copies, SpatialScaler *scaler, WMT::Texture upscaled, bool occluded,
      AsyncPresenter *async_presenter
  ) {
    Trace("Present");
    FLIGHT_HEAVY(Present, "queue %p: Present %llu", this, number);
    // Wait replaces the gate under both locks. take neither into a wait for a texture or a drawable.
    auto gate_closed = [this] {
      std::lock_guard lock(held_mutex_);
      return gate_->closed.load(std::memory_order_acquire);
    };
    bool try_async = async_presenter && dump_frames.empty() && !gate_closed() &&
                     async_presenter->isAsyncEligible(after, state, occluded);
    std::optional<AsyncPresenter::Slot> slot;
    if (try_async)
      slot = async_presenter->acquireSlot(state);

    WMT::Reference<WMT::MetalDrawable> acquired;
    auto acquire_drawable = [&] {
      if (async_presenter)
        async_presenter->syncBarrier();
      if (occluded || !presenter->hasLayer())
        return;
      auto pool = WMT::MakeAutoreleasePool();
      acquired = presenter->acquireDrawable(state);
    };
    if (!slot)
      acquire_drawable();

    std::unique_lock lock(mutex_commit_);
    if (slot && gate_->closed.load(std::memory_order_acquire)) {
      // a concurrent Wait won the lock. encodeCommands needs a drawable, and the gate could defer a slot's signal.
      async_presenter->abortSlot(*slot);
      slot.reset();
      lock.unlock();
      acquire_drawable();
      lock.lock();
    }
    auto scope = CommittingScope(this, std::move(lock));
    auto &cmdbuf = scope.inflight->cmdbuf;
    if constexpr (Metal4)
      if (!cmdbuf) {
        if (slot)
          async_presenter->abortSlot(*slot);
        return device_->RemovedReason();
      }
    if (profile_)
      diag::Frame(device_->GetMTLDevice(), profile_->id, inflight_cmdbuf_seq_.load());

    auto g = reinterpret_cast<MTLD3D12Resource *>(backbuffer);
    auto &view = g->texture->view(g->texture->fullView);
    bool native_ready = false;
    if constexpr (!Metal4) {
      if (native_ui_enabled) {
        bool full = !occluded && copies.empty() && g->texture->arrayLength() == 1;
        native_ready = native_ui_.Present(full ? g->texture->view(shown) : view, full ? scaler : nullptr, upscaled);
      }
    }
    if (!copies.empty()) {
      auto p = reinterpret_cast<MTLD3D12Resource *>(previous);
      auto blit = cmdbuf.blitCommandEncoder();
      WaitAll([&](WMT::Fence fence) { blit.waitForFence(fence); });
      for (auto [to, from] : copies)
        for (uint32_t eye = 0; eye < g->texture->arrayLength(); eye++) {
          wmtcmd_blit_copy_from_texture_to_texture copy{.type = WMTBlitCommandCopyFromTextureToTexture};
          copy.src = p->texture->view(p->texture->fullView).texture.handle;
          copy.src_slice = eye;
          copy.src_origin = {uint32_t(to.left + from.x), uint32_t(to.top + from.y), 0};
          copy.src_size = {uint32_t(to.right - to.left), uint32_t(to.bottom - to.top), 1};
          copy.dst = view.texture.handle;
          copy.dst_slice = eye;
          copy.dst_origin = {uint32_t(to.left), uint32_t(to.top), 0};
          blit.encodeCommands((const wmtcmd_blit_nop *)&copy);
        }
      if constexpr (Metal4) {
        blit.endSegment();
      } else {
        blit.updateFence(fence_);
        blit.endEncoding();
      }
    }

    // no presentation passes while the window is occluded, or when the layer's drawable timed out
    if (!occluded && (slot || !presenter->hasLayer() || acquired))
      EncodePresent(
          scope, presenter, g->texture->view(shown).texture, state, after, scaler, upscaled, acquired, slot,
          native_ready
      );
    if constexpr (!Metal4)
      if (slot)
        cmdbuf.encodeSignalEvent(async_presenter->readyEvent(), slot->ready_serial);
    if (!dump_frames.empty()) {
      DumpFrame(backbuffer, *scope.inflight, id, number);
      scope.inflight->settles = true;
    }
    scope.inflight->latency = latency;
    // the work after this present is frame number + 1
    capture_.frame(device_->GetMTLDevice(), number + 1);

    if (slot) {
      // the gate is open. End commits the write and keeps the lock through the queue signal on Metal 4.
      // Metal 4 can report WMTCommandBufferStatusError (5) before submission if commit options allocation fails.
      auto ended = scope.End();
      const auto status = ended.status();
      if (status >= WMTCommandBufferStatusCommitted && status <= WMTCommandBufferStatusCompleted) {
        if constexpr (Metal4)
          submit_.queue.signalEvent(async_presenter->readyEvent(), slot->ready_serial);
        async_presenter->publishSlot(*slot);
      } else {
        async_presenter->abortSlot(*slot);
      }
    }
    return S_OK;
  }

  void
  EncodePresent(
      CommittingScope &scope, Presenter *presenter, WMT::Texture source, const Presenter::PresentState &state,
      double after, SpatialScaler *scaler, WMT::Texture upscaled, WMT::MetalDrawable acquired,
      const std::optional<AsyncPresenter::Slot> &slot, bool native_ready = false
  ) {
    auto &cmdbuf = scope.inflight->cmdbuf;
    // MetalFX: the shown view, upscaled after all the work before it, and presented from `upscaled` once the scaler
    // is done (as the D3D11 swap chain does)
    bool scaled = native_ready;
    if (!scaled && scaler && upscaled && scaler->fence().handle) {
      if (auto begin = cmdbuf.blitCommandEncoder(); begin.handle) {
        WaitAll([&](WMT::Fence fence) { begin.waitForFence(fence); });
        begin.updateFence(scaler->fence());
        begin.endEncoding();
        cmdbuf.encodeSpatialScale(scaler->scaler(), source, upscaled, scaler->fence());
        scaled = true;
      }
    }
    // The presenter can sample the original source directly if no scaler pass was encoded.
    if (scaled)
      source = upscaled;

    unsigned present_encoders = 0;
    auto wait_fences = [&](auto encoder) {
      WaitAll([&](WMT::Fence fence) { encoder.waitForFence(fence, WMTRenderStageFragment); });
      if (scaled)
        encoder.waitForFence(scaler->fence(), WMTRenderStageFragment);
    };
    auto update_fences = [&](auto encoder) { encoder.updateFence(fence_, WMTRenderStageFragment); };
    if (slot) {
      presenter->encodeCommandsToTarget(
          MetalCommandBuffer(cmdbuf), source, state, wait_fences, update_fences, inflight_cmdbuf_seq_.load(),
          diag::trace_encoders ? &present_encoders : nullptr, slot->texture
      );
    } else {
      auto drawable = presenter->encodeCommands(
          MetalCommandBuffer(cmdbuf), source, state, wait_fences, update_fences, inflight_cmdbuf_seq_.load(),
          diag::trace_encoders ? &present_encoders : nullptr, acquired
      );
      if (!drawable)
        scope.inflight->completed = [presenter = Rc(presenter), after] { presenter->drawToWindow(after); };
      else if (after > 0)
        cmdbuf.presentDrawableAfterMinimumDuration(drawable, after);
      else
        cmdbuf.presentDrawable(drawable);
    }
    if (diag::trace_encoders && present_encoders) {
      scope.inflight->physical[WMTMetal4Render]++;
      scope.inflight->physical[WMTMetal4Blit] += present_encoders - 1;
    }

    // a swap chain makes a new scaler when its layer's size changes (FollowLayerSize): the one this frame upscales
    // with, and its texture, last until the GPU is done with them
    if (scaler && upscaled)
      scope.inflight->completed = [then = std::move(scope.inflight->completed), scaler = Rc(scaler),
                                   upscaled = WMT::Reference<WMT::Texture>(upscaled)] {
        if (then)
          then();
      };
  }
};

void
AgeCommandQueuePools(MTLD3D12Device *device, bool drain) {
  using Queue = MTLD3D12CommandQueueImpl<true>;
  std::lock_guard lock(Queue::queues_mutex_);
  for (auto queue : Queue::queues_)
    if (queue->device_ == device)
      MTL4CommandQueue_agePools(queue->submit_.queue, drain);
}

void
SettleCommandQueueFeedback(MTLD3D12Device *pDevice) {
  MTLD3D12CommandQueueImpl<true>::SettleAll(pDevice);
  MTLD3D12CommandQueueImpl<false>::SettleAll(pDevice);
}

void
OutlastCommandQueues(MTLD3D12Device *pDevice, const std::shared_ptr<void> &kept) {
  MTLD3D12CommandQueueImpl<true>::OutlastAll(pDevice, kept);
  MTLD3D12CommandQueueImpl<false>::OutlastAll(pDevice, kept);
}

HRESULT
CreateCommandQueue(MTLD3D12Device *pDevice, const D3D12_COMMAND_QUEUE_DESC *pDesc, REFIID riid, void **ppCommandQueue) {
  auto create = [&]<bool Metal4>() -> HRESULT {
    auto command_queue = Com(new MTLD3D12CommandQueueImpl<Metal4>(pDevice));
    HRESULT hr = command_queue->Initialize(pDesc);
    if (FAILED(hr))
      return hr;
    return command_queue->QueryInterface(riid, ppCommandQueue);
  };
  return pDevice->UsesMetal4() ? create.template operator()<true>() : create.template operator()<false>();
};

} // namespace mullion
