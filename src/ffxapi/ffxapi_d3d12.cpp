/*
 * AMD FidelityFX (FSR 3.1) -> Apple MetalFX stand-in for blackwine-dxmt (Mullion Metal 4 / Metal 3).
 *
 * This library is free software; you can redistribute it and/or
 * modify it under the terms of the GNU Lesser General Public
 * License as published by the Free Software Foundation; either
 * version 2.1 of the License, or (at your option) any later version.
 *
 * Maps AMD's MIT ffx-api (ffx_api/) onto Mullion's IMTLD3D12CommandListExt,
 * running MetalFX temporal upscaling (MTL4FXTemporalScaler) and frame
 * interpolation (MTL4FXFrameInterpolator) directly inside D3D12 command lists.
 */

#include "com/com_pointer.hpp"
#include "log/log.hpp"
#include "util_string.hpp"
#include "../d3d12/d3d12_interfaces.hpp"

#include "ffx_api/ffx_api.h"
#include "ffx_api/ffx_upscale.h"
#include "ffx_api/ffx_framegeneration.h"
#include "ffx_api/dx12/ffx_api_dx12.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <mutex>

namespace mullion {
Logger Logger::s_instance("amd_fidelityfx_dx12.log");
} // namespace mullion

namespace mullion::ffx {

namespace {

Com<IMTLD3D12CommandListExt>
GetExt(void *command_list) {
  auto *list = static_cast<ID3D12GraphicsCommandList *>(command_list);
  Com<IMTLD3D12CommandListExt> ext;
  if (!list || FAILED(list->QueryInterface(IID_PPV_ARGS(&ext))))
    return nullptr;
  return ext;
}

bool
ProbeSupport(ID3D12Device *device, bool want_fg) {
  if (!device)
    return false;
  Com<ID3D12CommandAllocator> allocator;
  Com<ID3D12GraphicsCommandList> list;
  if (FAILED(device->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&allocator))) ||
      FAILED(device->CreateCommandList(
          0, D3D12_COMMAND_LIST_TYPE_DIRECT, allocator.ptr(), nullptr, IID_PPV_ARGS(&list)
      )))
    return false;
  if (want_fg && getenv("MULLION_FFX_FRAMEGEN") == nullptr)
    return false;
  auto ext = GetExt(list.ptr());
  bool ok = ext && (want_fg ? ext->SupportsFrameInterpolation() : ext->SupportsTemporalUpscale());
  list->Close();
  return ok;
}

float
UpscaleRatio(uint32_t quality_mode) {
  switch (quality_mode) {
  case FFX_UPSCALE_QUALITY_MODE_NATIVEAA:
    return 1.0f;
  case FFX_UPSCALE_QUALITY_MODE_QUALITY:
    return 1.5f;
  case FFX_UPSCALE_QUALITY_MODE_BALANCED:
    return 1.7f;
  case FFX_UPSCALE_QUALITY_MODE_PERFORMANCE:
    return 2.0f;
  case FFX_UPSCALE_QUALITY_MODE_ULTRA_PERFORMANCE:
    return 3.0f;
  default:
    return 0.0f;
  }
}

float
Halton(int32_t index, int32_t base) {
  float f = 1.0f, result = 0.0f;
  for (int32_t i = index; i > 0;) {
    f /= float(base);
    result += f * float(i % base);
    i = int32_t(std::floor(float(i) / float(base)));
  }
  return result;
}

void
SetIdentity(float m[16]) {
  std::memset(m, 0, sizeof(float) * 16);
  m[0] = m[5] = m[10] = m[15] = 1.0f;
}

DXGI_FORMAT
DxgiFormatFromFfx(uint32_t format) {
  switch (format) {
  case FFX_API_SURFACE_FORMAT_R16G16B16A16_FLOAT:
    return DXGI_FORMAT_R16G16B16A16_FLOAT;
  case FFX_API_SURFACE_FORMAT_R10G10B10A2_UNORM:
    return DXGI_FORMAT_R10G10B10A2_UNORM;
  case FFX_API_SURFACE_FORMAT_R8G8B8A8_SRGB:
    return DXGI_FORMAT_R8G8B8A8_UNORM_SRGB;
  case FFX_API_SURFACE_FORMAT_B8G8R8A8_UNORM:
    return DXGI_FORMAT_B8G8R8A8_UNORM;
  case FFX_API_SURFACE_FORMAT_B8G8R8A8_SRGB:
    return DXGI_FORMAT_B8G8R8A8_UNORM_SRGB;
  default:
    return DXGI_FORMAT_R8G8B8A8_UNORM;
  }
}

enum class ContextKind { Upscale, FrameGeneration, SwapChain };

struct Context {
  ContextKind kind;
  explicit Context(ContextKind k) : kind(k) {}
  virtual ~Context() = default;
};

struct UpscaleContext final : Context {
  UpscaleContext() : Context(ContextKind::Upscale) {}
  ~UpscaleContext() override {
    if (upscaler)
      upscaler->Destroy();
  }
  uint32_t flags = 0;
  uint32_t max_render_width = 0;
  uint32_t max_render_height = 0;
  uint32_t max_upscale_width = 0;
  uint32_t max_upscale_height = 0;
  ID3D12Device *device = nullptr;
  IMTLD3D12Upscaler *upscaler = nullptr;
  std::atomic<int> log_left{5};
};

struct FrameGenState {
  std::mutex mutex;
  bool alive = false;
  uint32_t flags = 0;
  ID3D12Device *device = nullptr;
  uint32_t display_width = 0;
  uint32_t display_height = 0;
  uint32_t backbuffer_format = 0;
  bool enabled = false;
  bool reset_pending = true;
  ID3D12Resource *hudless = nullptr;
  ID3D12Resource *ui_resource = nullptr;
  ID3D12Resource *prep_depth = nullptr;
  ID3D12Resource *prep_motion = nullptr;
  uint32_t prep_width = 0;
  uint32_t prep_height = 0;
  float jitter_x = 0.0f;
  float jitter_y = 0.0f;
  float mv_scale_x = 1.0f;
  float mv_scale_y = 1.0f;
  float delta_seconds = 1.0f / 60.0f;
  float camera_near = 0.1f;
  float camera_far = 1000.0f;
  float fov_degrees = 60.0f;
  IMTLD3D12Upscaler *interpolator = nullptr;
  Com<ID3D12CommandAllocator> query_allocator;
  Com<ID3D12GraphicsCommandList> query_list;
  Com<ID3D12Resource> query_output;
};

FrameGenState &
FG() {
  static FrameGenState state;
  return state;
}

void
EnsureQueryObjects(FrameGenState &fg) {
  if (!fg.device)
    return;
  if (!fg.query_allocator)
    fg.device->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&fg.query_allocator));
  if (fg.query_allocator && !fg.query_list) {
    if (SUCCEEDED(fg.device->CreateCommandList(
            0, D3D12_COMMAND_LIST_TYPE_DIRECT, fg.query_allocator.ptr(), nullptr, IID_PPV_ARGS(&fg.query_list)
        )))
      fg.query_list->Close();
  }
  if (!fg.query_output && fg.display_width > 0 && fg.display_height > 0) {
    D3D12_HEAP_PROPERTIES heap{};
    heap.Type = D3D12_HEAP_TYPE_DEFAULT;
    D3D12_RESOURCE_DESC desc{};
    desc.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
    desc.Width = fg.display_width;
    desc.Height = fg.display_height;
    desc.DepthOrArraySize = 1;
    desc.MipLevels = 1;
    desc.Format = DxgiFormatFromFfx(fg.backbuffer_format);
    desc.SampleDesc.Count = 1;
    desc.Flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS | D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET;
    fg.device->CreateCommittedResource(
        &heap, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, nullptr,
        IID_PPV_ARGS(&fg.query_output)
    );
  }
}

struct FrameGenContext final : Context {
  FrameGenContext() : Context(ContextKind::FrameGeneration) {}
};

struct SwapChainContext final : Context {
  SwapChainContext() : Context(ContextKind::SwapChain) {}
};

} // namespace

} // namespace mullion::ffx

using namespace mullion;
using namespace mullion::ffx;

extern "C" {

BOOL WINAPI
DllMain(HINSTANCE instance, DWORD reason, LPVOID) {
  if (reason == DLL_PROCESS_ATTACH)
    DisableThreadLibraryCalls(instance);
  return TRUE;
}

FFX_API_ENTRY ffxReturnCode_t
ffxCreateContext(ffxContext *context, ffxCreateContextDescHeader *desc, const ffxAllocationCallbacks *) {
  if (!context || !desc)
    return FFX_API_RETURN_ERROR_PARAMETER;
  *context = nullptr;

  ID3D12Device *device = nullptr;
  for (auto *h = desc; h; h = h->pNext) {
    if (h->type == FFX_API_CREATE_CONTEXT_DESC_TYPE_BACKEND_DX12)
      device = reinterpret_cast<ffxCreateBackendDX12Desc *>(h)->device;
  }

  switch (desc->type) {
  case FFX_API_CREATE_CONTEXT_DESC_TYPE_UPSCALE: {
    auto *create = reinterpret_cast<ffxCreateContextDescUpscale *>(desc);
    if (!device || !ProbeSupport(device, false))
      return FFX_API_RETURN_ERROR_RUNTIME_ERROR;
    auto *ctx = new UpscaleContext();
    ctx->flags = create->flags;
    ctx->max_render_width = create->maxRenderSize.width;
    ctx->max_render_height = create->maxRenderSize.height;
    ctx->max_upscale_width = create->maxUpscaleSize.width;
    ctx->max_upscale_height = create->maxUpscaleSize.height;
    ctx->device = device;
    Logger::info(str::format(
        "FSR 3.1 -> MetalFX upscale context (", create->maxRenderSize.width, "x", create->maxRenderSize.height,
        " -> ", create->maxUpscaleSize.width, "x", create->maxUpscaleSize.height, ", flags ", create->flags, ")"
    ));
    *context = static_cast<Context *>(ctx);
    return FFX_API_RETURN_OK;
  }
  case FFX_API_CREATE_CONTEXT_DESC_TYPE_FRAMEGENERATION: {
    auto *create = reinterpret_cast<ffxCreateContextDescFrameGeneration *>(desc);
    if (!device || !ProbeSupport(device, true))
      return FFX_API_RETURN_ERROR_RUNTIME_ERROR;
    std::lock_guard lock(FG().mutex);
    auto &fg = FG();
    fg.alive = true;
    fg.flags = create->flags;
    fg.device = device;
    fg.display_width = create->displaySize.width;
    fg.display_height = create->displaySize.height;
    fg.backbuffer_format = create->backBufferFormat;
    fg.enabled = false;
    fg.reset_pending = true;
    Logger::info(str::format(
        "FSR 3.1 -> MetalFX frame generation context (", fg.display_width, "x", fg.display_height, ")"
    ));
    *context = static_cast<Context *>(new FrameGenContext());
    return FFX_API_RETURN_OK;
  }
  case FFX_API_CREATE_CONTEXT_DESC_TYPE_FRAMEGENERATIONSWAPCHAIN_WRAP_DX12: {
    auto *create = reinterpret_cast<ffxCreateContextDescFrameGenerationSwapChainWrapDX12 *>(desc);
    if (!create->swapchain || !*create->swapchain)
      return FFX_API_RETURN_ERROR_PARAMETER;
    *context = static_cast<Context *>(new SwapChainContext());
    return FFX_API_RETURN_OK;
  }
  case FFX_API_CREATE_CONTEXT_DESC_TYPE_FRAMEGENERATIONSWAPCHAIN_NEW_DX12: {
    auto *create = reinterpret_cast<ffxCreateContextDescFrameGenerationSwapChainNewDX12 *>(desc);
    if (!create->swapchain || !create->desc || !create->dxgiFactory || !create->gameQueue)
      return FFX_API_RETURN_ERROR_PARAMETER;
    Com<IDXGISwapChain> sc;
    HRESULT hr = create->dxgiFactory->CreateSwapChain(create->gameQueue, create->desc, &sc);
    if (SUCCEEDED(hr))
      hr = sc->QueryInterface(IID_PPV_ARGS(create->swapchain));
    if (FAILED(hr))
      return FFX_API_RETURN_ERROR_RUNTIME_ERROR;
    *context = static_cast<Context *>(new SwapChainContext());
    return FFX_API_RETURN_OK;
  }
  case FFX_API_CREATE_CONTEXT_DESC_TYPE_FRAMEGENERATIONSWAPCHAIN_FOR_HWND_DX12: {
    auto *create = reinterpret_cast<ffxCreateContextDescFrameGenerationSwapChainForHwndDX12 *>(desc);
    if (!create->swapchain || !create->desc || !create->dxgiFactory || !create->gameQueue)
      return FFX_API_RETURN_ERROR_PARAMETER;
    Com<IDXGIFactory2> factory;
    Com<IDXGISwapChain1> sc;
    HRESULT hr = create->dxgiFactory->QueryInterface(IID_PPV_ARGS(&factory));
    if (SUCCEEDED(hr))
      hr = factory->CreateSwapChainForHwnd(
          create->gameQueue, create->hwnd, create->desc, create->fullscreenDesc, nullptr, &sc
      );
    if (SUCCEEDED(hr))
      hr = sc->QueryInterface(IID_PPV_ARGS(create->swapchain));
    if (FAILED(hr))
      return FFX_API_RETURN_ERROR_RUNTIME_ERROR;
    *context = static_cast<Context *>(new SwapChainContext());
    return FFX_API_RETURN_OK;
  }
  default:
    return FFX_API_RETURN_ERROR_UNKNOWN_DESCTYPE;
  }
}

FFX_API_ENTRY ffxReturnCode_t
ffxDestroyContext(ffxContext *context, const ffxAllocationCallbacks *) {
  if (!context || !*context)
    return FFX_API_RETURN_ERROR_PARAMETER;
  auto *base = static_cast<Context *>(*context);
  if (base->kind == ContextKind::FrameGeneration) {
    std::lock_guard lock(FG().mutex);
    auto &fg = FG();
    if (fg.interpolator) {
      fg.interpolator->Destroy();
      fg.interpolator = nullptr;
    }
    fg.alive = false;
    fg.enabled = false;
    fg.device = nullptr;
    fg.hudless = nullptr;
    fg.ui_resource = nullptr;
    fg.prep_depth = nullptr;
    fg.prep_motion = nullptr;
    fg.query_list = nullptr;
    fg.query_allocator = nullptr;
    fg.query_output = nullptr;
  }
  delete base;
  *context = nullptr;
  return FFX_API_RETURN_OK;
}

FFX_API_ENTRY ffxReturnCode_t
ffxConfigure(ffxContext *, const ffxConfigureDescHeader *desc) {
  if (!desc)
    return FFX_API_RETURN_ERROR_PARAMETER;
  switch (desc->type) {
  case FFX_API_CONFIGURE_DESC_TYPE_FRAMEGENERATION: {
    auto *cfg = reinterpret_cast<const ffxConfigureDescFrameGeneration *>(desc);
    std::lock_guard lock(FG().mutex);
    auto &fg = FG();
    if (!cfg->frameGenerationEnabled && fg.enabled)
      fg.reset_pending = true;
    fg.enabled = cfg->frameGenerationEnabled;
    fg.hudless = static_cast<ID3D12Resource *>(cfg->HUDLessColor.resource);
    return FFX_API_RETURN_OK;
  }
  case FFX_API_CONFIGURE_DESC_TYPE_FRAMEGENERATIONSWAPCHAIN_REGISTERUIRESOURCE_DX12: {
    auto *cfg = reinterpret_cast<const ffxConfigureDescFrameGenerationSwapChainRegisterUiResourceDX12 *>(desc);
    std::lock_guard lock(FG().mutex);
    FG().ui_resource = static_cast<ID3D12Resource *>(cfg->uiResource.resource);
    return FFX_API_RETURN_OK;
  }
  case FFX_API_CONFIGURE_DESC_TYPE_FRAMEGENERATIONSWAPCHAIN_KEYVALUE_DX12:
  case FFX_API_CONFIGURE_DESC_TYPE_FRAMEGENERATION_KEYVALUE:
  case FFX_API_CONFIGURE_DESC_TYPE_UPSCALE_KEYVALUE:
  case FFX_API_CONFIGURE_DESC_TYPE_GLOBALDEBUG1:
    return FFX_API_RETURN_OK;
  default:
    return FFX_API_RETURN_ERROR_UNKNOWN_DESCTYPE;
  }
}

FFX_API_ENTRY ffxReturnCode_t
ffxQuery(ffxContext *, ffxQueryDescHeader *desc) {
  if (!desc)
    return FFX_API_RETURN_ERROR_PARAMETER;
  switch (desc->type) {
  case FFX_API_QUERY_DESC_TYPE_GET_VERSIONS: {
    auto *q = reinterpret_cast<ffxQueryDescGetVersions *>(desc);
    if (!q->outputCount)
      return FFX_API_RETURN_ERROR_PARAMETER;
    uint64_t cap = *q->outputCount;
    *q->outputCount = 1;
    if (cap >= 1) {
      if (q->versionIds)
        q->versionIds[0] = (uint64_t(q->createDescType) << 32) | 0x00030101u;
      if (q->versionNames)
        q->versionNames[0] = "3.1.1";
    }
    return FFX_API_RETURN_OK;
  }
  case FFX_API_QUERY_DESC_TYPE_UPSCALE_GETUPSCALERATIOFROMQUALITYMODE: {
    auto *q = reinterpret_cast<ffxQueryDescUpscaleGetUpscaleRatioFromQualityMode *>(desc);
    float ratio = UpscaleRatio(q->qualityMode);
    if (!q->pOutUpscaleRatio || ratio == 0.0f)
      return FFX_API_RETURN_ERROR_PARAMETER;
    *q->pOutUpscaleRatio = ratio;
    return FFX_API_RETURN_OK;
  }
  case FFX_API_QUERY_DESC_TYPE_UPSCALE_GETRENDERRESOLUTIONFROMQUALITYMODE: {
    auto *q = reinterpret_cast<ffxQueryDescUpscaleGetRenderResolutionFromQualityMode *>(desc);
    float ratio = UpscaleRatio(q->qualityMode);
    if (!q->pOutRenderWidth || !q->pOutRenderHeight || ratio == 0.0f)
      return FFX_API_RETURN_ERROR_PARAMETER;
    *q->pOutRenderWidth = uint32_t(float(q->displayWidth) / ratio);
    *q->pOutRenderHeight = uint32_t(float(q->displayHeight) / ratio);
    return FFX_API_RETURN_OK;
  }
  case FFX_API_QUERY_DESC_TYPE_UPSCALE_GETJITTERPHASECOUNT: {
    auto *q = reinterpret_cast<ffxQueryDescUpscaleGetJitterPhaseCount *>(desc);
    if (!q->pOutPhaseCount || !q->renderWidth)
      return FFX_API_RETURN_ERROR_PARAMETER;
    float ratio = float(q->displayWidth) / float(q->renderWidth);
    *q->pOutPhaseCount = int32_t(8.0f * ratio * ratio);
    return FFX_API_RETURN_OK;
  }
  case FFX_API_QUERY_DESC_TYPE_UPSCALE_GETJITTEROFFSET: {
    auto *q = reinterpret_cast<ffxQueryDescUpscaleGetJitterOffset *>(desc);
    if (!q->pOutX || !q->pOutY || q->phaseCount <= 0)
      return FFX_API_RETURN_ERROR_PARAMETER;
    int32_t index = (q->index % q->phaseCount) + 1;
    *q->pOutX = Halton(index, 2) - 0.5f;
    *q->pOutY = Halton(index, 3) - 0.5f;
    return FFX_API_RETURN_OK;
  }
  case FFX_API_QUERY_DESC_TYPE_FRAMEGENERATIONSWAPCHAIN_INTERPOLATIONCOMMANDLIST_DX12: {
    auto *q = reinterpret_cast<ffxQueryDescFrameGenerationSwapChainInterpolationCommandListDX12 *>(desc);
    if (!q->pOutCommandList)
      return FFX_API_RETURN_ERROR_PARAMETER;
    std::lock_guard lock(FG().mutex);
    EnsureQueryObjects(FG());
    *q->pOutCommandList = FG().query_list.ptr();
    return FG().query_list ? FFX_API_RETURN_OK : FFX_API_RETURN_ERROR_RUNTIME_ERROR;
  }
  case FFX_API_QUERY_DESC_TYPE_FRAMEGENERATIONSWAPCHAIN_INTERPOLATIONTEXTURE_DX12: {
    auto *q = reinterpret_cast<ffxQueryDescFrameGenerationSwapChainInterpolationTextureDX12 *>(desc);
    if (!q->pOutTexture)
      return FFX_API_RETURN_ERROR_PARAMETER;
    std::lock_guard lock(FG().mutex);
    EnsureQueryObjects(FG());
    if (!FG().query_output)
      return FFX_API_RETURN_ERROR_RUNTIME_ERROR;
    *q->pOutTexture = ffxApiGetResourceDX12(FG().query_output.ptr(), FFX_API_RESOURCE_STATE_UNORDERED_ACCESS);
    return FFX_API_RETURN_OK;
  }
  default:
    return FFX_API_RETURN_ERROR_UNKNOWN_DESCTYPE;
  }
}

FFX_API_ENTRY ffxReturnCode_t
ffxDispatch(ffxContext *context, const ffxDispatchDescHeader *desc) {
  if (!desc)
    return FFX_API_RETURN_ERROR_PARAMETER;

  switch (desc->type) {
  case FFX_API_DISPATCH_DESC_TYPE_UPSCALE: {
    if (!context || !*context || static_cast<Context *>(*context)->kind != ContextKind::Upscale)
      return FFX_API_RETURN_ERROR_PARAMETER;
    auto *ctx = static_cast<UpscaleContext *>(static_cast<Context *>(*context));
    auto *d = reinterpret_cast<const ffxDispatchDescUpscale *>(desc);
    auto ext = GetExt(d->commandList);
    if (!ext || !d->color.resource || !d->depth.resource || !d->motionVectors.resource || !d->output.resource)
      return FFX_API_RETURN_ERROR_PARAMETER;

    MTL_TEMPORAL_UPSCALE_D3D12_DESC u{};
    u.InputContentWidth = d->renderSize.width;
    u.InputContentHeight = d->renderSize.height;
    u.AutoExposure = (ctx->flags & FFX_UPSCALE_ENABLE_AUTO_EXPOSURE) != 0 || d->exposure.resource == nullptr;
    u.InReset = d->reset;
    u.DepthReversed = (ctx->flags & FFX_UPSCALE_ENABLE_DEPTH_INVERTED) != 0;
    u.MotionVectorInDisplayRes = (ctx->flags & FFX_UPSCALE_ENABLE_DISPLAY_RESOLUTION_MOTION_VECTORS) != 0;
    u.Color = static_cast<ID3D12Resource *>(d->color.resource);
    u.Depth = static_cast<ID3D12Resource *>(d->depth.resource);
    u.MotionVector = static_cast<ID3D12Resource *>(d->motionVectors.resource);
    u.Output = static_cast<ID3D12Resource *>(d->output.resource);
    u.ExposureTexture = u.AutoExposure ? nullptr : static_cast<ID3D12Resource *>(d->exposure.resource);
    u.ReactiveMask = static_cast<ID3D12Resource *>(d->reactive.resource);
    u.MotionVectorScaleX = d->motionVectorScale.x;
    u.MotionVectorScaleY = d->motionVectorScale.y;
    u.PreExposure = d->preExposure > 0.0f ? d->preExposure : 1.0f;
    u.JitterOffsetX = d->jitterOffset.x;
    u.JitterOffsetY = d->jitterOffset.y;
    u.MotionVectorJittered = (ctx->flags & FFX_UPSCALE_ENABLE_MOTION_VECTORS_JITTER_CANCELLATION) != 0;
    u.DynamicResolution = (ctx->flags & FFX_UPSCALE_ENABLE_DYNAMIC_RESOLUTION) != 0;

    if (ctx->log_left.load(std::memory_order_relaxed) > 0 && ctx->log_left.fetch_sub(1, std::memory_order_relaxed) > 0)
      Logger::info(str::format(
          "FSR 3.1 -> MetalFX upscale dispatch: ", u.InputContentWidth, "x", u.InputContentHeight,
          ", drs=", u.DynamicResolution, ", mv_disp=", u.MotionVectorInDisplayRes,
          ", mv_scale=(", u.MotionVectorScaleX, ",", u.MotionVectorScaleY, ")",
          ", jitter=(", u.JitterOffsetX, ",", u.JitterOffsetY, ")",
          ", reset=", u.InReset, ", depth_rev=", u.DepthReversed
      ));

    HRESULT hr = ext->TemporalUpscale(&u, &ctx->upscaler);
    return SUCCEEDED(hr) ? FFX_API_RETURN_OK : FFX_API_RETURN_ERROR_RUNTIME_ERROR;
  }
  case FFX_API_DISPATCH_DESC_TYPE_UPSCALE_GENERATEREACTIVEMASK:
    return FFX_API_RETURN_OK;
  case FFX_API_DISPATCH_DESC_TYPE_FRAMEGENERATION_PREPARE: {
    auto *d = reinterpret_cast<const ffxDispatchDescFrameGenerationPrepare *>(desc);
    std::lock_guard lock(FG().mutex);
    auto &fg = FG();
    fg.prep_depth = static_cast<ID3D12Resource *>(d->depth.resource);
    fg.prep_motion = static_cast<ID3D12Resource *>(d->motionVectors.resource);
    fg.prep_width = d->renderSize.width;
    fg.prep_height = d->renderSize.height;
    fg.jitter_x = d->jitterOffset.x;
    fg.jitter_y = d->jitterOffset.y;
    fg.mv_scale_x = d->motionVectorScale.x;
    fg.mv_scale_y = d->motionVectorScale.y;
    if (d->frameTimeDelta > 0.0f)
      fg.delta_seconds = d->frameTimeDelta * 0.001f;
    if (d->cameraNear > 0.0f)
      fg.camera_near = d->cameraNear;
    if (d->cameraFar > 0.0f)
      fg.camera_far = d->cameraFar;
    if (d->cameraFovAngleVertical > 0.0f)
      fg.fov_degrees = d->cameraFovAngleVertical * (180.0f / 3.14159265f);
    if (d->unused_reset)
      fg.reset_pending = true;
    return FFX_API_RETURN_OK;
  }
  case FFX_API_DISPATCH_DESC_TYPE_FRAMEGENERATION: {
    auto *d = reinterpret_cast<const ffxDispatchDescFrameGeneration *>(desc);
    auto ext = GetExt(d->commandList);
    if (!ext || d->numGeneratedFrames == 0 || !d->outputs[0].resource)
      return FFX_API_RETURN_OK;

    MTL_FRAME_INTERPOLATE_D3D12_DESC fi{};
    {
      std::lock_guard lock(FG().mutex);
      auto &fg = FG();
      ID3D12Resource *color = static_cast<ID3D12Resource *>(d->presentColor.resource);
      if (!color)
        color = fg.hudless;
      if (!color || !fg.prep_depth || !fg.prep_motion)
        return FFX_API_RETURN_OK;
      fi.InReset = d->reset || fg.reset_pending;
      fg.reset_pending = false;
      fi.DepthReversed = (fg.flags & FFX_FRAMEGENERATION_ENABLE_DEPTH_INVERTED) != 0;
      fi.UIComposited = (fg.ui_resource == nullptr);
      fi.Color = color;
      fi.Depth = fg.prep_depth;
      fi.MotionVector = fg.prep_motion;
      fi.UI = fg.ui_resource;
      fi.Output = static_cast<ID3D12Resource *>(d->outputs[0].resource);
      fi.MotionVectorScaleX = fg.mv_scale_x;
      fi.MotionVectorScaleY = fg.mv_scale_y;
      fi.JitterOffsetX = fg.jitter_x;
      fi.JitterOffsetY = fg.jitter_y;
      fi.DeltaTime = fg.delta_seconds;
      fi.Near = fg.camera_near;
      fi.Far = fg.camera_far;
      fi.FieldOfView = fg.fov_degrees;
      fi.AspectRatio = fg.display_height > 0 ? float(fg.display_width) / float(fg.display_height) : (16.0f / 9.0f);
      SetIdentity(fi.WorldToView);
      SetIdentity(fi.ViewToClip);
      fi.ContentWidth = fg.prep_width;
      fi.ContentHeight = fg.prep_height;
      HRESULT hr = ext->FrameInterpolate(&fi, &fg.interpolator);
      return SUCCEEDED(hr) ? FFX_API_RETURN_OK : FFX_API_RETURN_ERROR_RUNTIME_ERROR;
    }
  }
  case FFX_API_DISPATCH_DESC_TYPE_FRAMEGENERATIONSWAPCHAIN_WAIT_FOR_PRESENTS_DX12:
    return FFX_API_RETURN_OK;
  default:
    return FFX_API_RETURN_ERROR_UNKNOWN_DESCTYPE;
  }
}

} // extern "C"
