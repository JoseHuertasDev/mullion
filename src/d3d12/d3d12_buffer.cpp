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

#include "d3d12_device.hpp"
#include "d3d12_pageable.hpp"
#include "com/com_pointer.hpp"
#include "mullion_format.hpp"

namespace mullion {

// a view's length in bytes as a descriptor keeps it, in 32 bits: a view of 4 GiB or more is its whole elements below
// that, which a shader's bounds then hold it to
static uint32_t
ViewBytes(uint32_t Elements, uint32_t Stride) {
  uint64_t bytes = uint64_t(Elements) * Stride;
  return bytes <= UINT32_MAX ? uint32_t(bytes) : UINT32_MAX / Stride * Stride;
}

class MTLD3D12Buffer : public MTLD3D12Pageable<MTLD3D12Resource> {
  D3D12_RESOURCE_DESC desc_;
  D3D12_HEAP_PROPERTIES heap_props_;
  D3D12_HEAP_FLAGS heap_flags_;
  bool reserved_ = false;
  // a Metal buffer of its own over the application's memory (MTLD3D12Device::ImportedBuffer)
  bool imported_ = false;
  // the heap a placed buffer is on, which it keeps: the heap's residency is the buffer's
  // ("A placed resource object holds a reference on the heap it is created on", ID3D12Device::CreateHeap)
  Com<MTLD3D12Heap, false> heap_;
  MTLD3D12Device::PooledBufferLease pool_lease_;
  uint64_t committed_bytes_ = 0;
  uint64_t residency_bytes_ = 0;
  std::atomic<int32_t> residency_ref_{1};

public:
  MTLD3D12Buffer(MTLD3D12Device *pDevice) : MTLD3D12Pageable<MTLD3D12Resource>(pDevice) {}

  void
  SetResidencyState(bool resident) override {
    if (!residency_bytes_ || !buffer || !buffer->current() || !buffer->current()->buffer())
      return;
    int32_t cur = residency_ref_.load(std::memory_order_relaxed);
    if (!resident) {
      while (cur > 0 && !residency_ref_.compare_exchange_weak(cur, cur - 1, std::memory_order_acq_rel)) {}
      if (cur == 1) {
        device_->UnregisterResidency(buffer->current()->buffer());
        device_->PooledMemory(int64_t(residency_bytes_));
        device_->resource_stats.evicted_objects.fetch_add(1, std::memory_order_relaxed);
        device_->resource_stats.evicted_bytes.fetch_add(int64_t(residency_bytes_), std::memory_order_relaxed);
      }
    } else {
      while (!residency_ref_.compare_exchange_weak(cur, cur + 1, std::memory_order_acq_rel)) {}
      if (cur == 0) {
        device_->RegisterResidency(buffer->current()->buffer());
        device_->PooledMemory(-int64_t(residency_bytes_));
        device_->resource_stats.evicted_objects.fetch_sub(1, std::memory_order_relaxed);
        device_->resource_stats.evicted_bytes.fetch_sub(int64_t(residency_bytes_), std::memory_order_relaxed);
      }
    }
  }

  HRESULT STDMETHODCALLTYPE
  SetName(const WCHAR *name) override {
    HRESULT hr = MTLD3D12Pageable<MTLD3D12Resource>::SetName(name);
    if (buffer && buffer->current())
      LabelForCapture(buffer->current()->buffer().handle, name);
    return hr;
  }

  HRESULT
  Initialize(
      const D3D12_HEAP_PROPERTIES *pHeapProps, D3D12_HEAP_FLAGS HeapFlags, const D3D12_RESOURCE_DESC *pDesc,
      MTLD3D12Heap *pHeap, UINT64 Offset, bool Reserved = false
  ) {
    desc_ = *pDesc;
    reserved_ = Reserved;
    heap_props_ = *pHeapProps;
    heap_flags_ = HeapFlags;
    heap_ = pHeap;
    desc_.Alignment = D3D12_DEFAULT_RESOURCE_PLACEMENT_ALIGNMENT;

    std::shared_ptr<void> memory;
    uint64_t length = desc_.Width;
    if (pHeap && pHeap->memory) {
      auto size = pHeap->GetDesc().SizeInBytes;
      if (Offset % desc_.Alignment || Offset > size || length > size - Offset)
        return FAIL(E_INVALIDARG);
      // the memory the heap's owner made ends where the heap does: the rest of a 64KB granule past it is not ours to
      // wrap
      length = std::min<uint64_t>(align(length, desc_.Alignment), size - Offset);
      if (length > device_->max_buffer_length)
        return FAIL(E_INVALIDARG);
      memory = std::shared_ptr<void>(pHeap->memory, (char *)pHeap->memory.get() + Offset);
    } else if (HeapFlags & D3D12_HEAP_FLAG_ALLOW_WRITE_WATCH) {
      SYSTEM_INFO system;
      GetSystemInfo(&system);
      length = align(length, system.dwAllocationGranularity);
      if (length > device_->max_buffer_length)
        return FAIL(E_INVALIDARG);
      memory = std::shared_ptr<void>(
          VirtualAlloc(nullptr, length, MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH, PAGE_READWRITE),
          [](void *address) { if (address) VirtualFree(address, 0, MEM_RELEASE); }
      );
      if (!memory)
        return FAIL(E_OUTOFMEMORY);
    }
    buffer = new Buffer(length, device_->GetMTLDevice());

    const bool create_not_resident = !pHeap && !Reserved && (HeapFlags & D3D12_HEAP_FLAG_CREATE_NOT_RESIDENT);
    Flags<BufferAllocationFlag> flags;
    if (create_not_resident)
      flags.set(BufferAllocationFlag::CreateNotResident);
    if (Reserved)
      buffer->rename(buffer->allocate(flags, device_->GetSparsePageSize()));
    else if (memory)
      buffer->rename(buffer->allocate(flags, 0, std::move(memory)));
    else if (pHeap)
      buffer->rename(buffer->place(pHeap->heap, Offset, pHeap->private_storage));
    else {
      WMTResourceOptions options = WMTResourceHazardTrackingModeUntracked;
      if (!IsCpuVisibleHeap(pHeapProps) && !(HeapFlags & D3D12_HEAP_FLAG_SHARED)) {
        flags.set(BufferAllocationFlag::CpuInvisible);
        options = WMTResourceOptions(options | WMTResourceStorageModePrivate);
      } else if (pHeapProps->Type == D3D12_HEAP_TYPE_UPLOAD ||
                 pHeapProps->Type == sdk::D3D12_HEAP_TYPE_GPU_UPLOAD ||
                 (pHeapProps->Type == D3D12_HEAP_TYPE_CUSTOM &&
                  pHeapProps->CPUPageProperty == D3D12_CPU_PAGE_PROPERTY_WRITE_COMBINE)) {
        flags.set(BufferAllocationFlag::CpuWriteCombined);
        options = WMTResourceOptions(options | WMTResourceOptionCPUCacheModeWriteCombined);
      }
      // Only buffers with undefined initial contents can freely reuse a dirty
      // range. Zeroed private buffers would strand freed space in live slabs,
      // and zeroed uploads would require a synchronous clear on reuse.
      const bool not_zeroed = HeapFlags & D3D12_HEAP_FLAG_CREATE_NOT_ZEROED;
      const bool pool_eligible =
          device_->buffer_pool_enabled && not_zeroed && !create_not_resident &&
          !(HeapFlags & (D3D12_HEAP_FLAG_SHARED | D3D12_HEAP_FLAG_SHARED_CROSS_ADAPTER));
      Rc<BufferAllocation> pooled;
      if (pool_eligible)
        pooled = device_->AcquirePooledBuffer(buffer.ptr(), length, options, not_zeroed, pool_lease_);
      if (pooled)
        buffer->rename(std::move(pooled));
      else
        buffer->rename(buffer->allocate(flags));
    }
    if (!buffer->current()->buffer())
      return FAIL(E_OUTOFMEMORY);
    if (!pHeap && !Reserved) {
      committed_bytes_ = buffer->current()->info().length;
      residency_bytes_ = pool_lease_ ? 0 : committed_bytes_;
      device_->resource_stats.committed_buffers.fetch_add(1, std::memory_order_relaxed);
      device_->resource_stats.committed_buffer_bytes.fetch_add(int64_t(committed_bytes_), std::memory_order_relaxed);
      if (create_not_resident) {
        residency_ref_.store(0, std::memory_order_relaxed);
        device_->PooledMemory(int64_t(residency_bytes_));
        device_->resource_stats.evicted_objects.fetch_add(1, std::memory_order_relaxed);
        device_->resource_stats.evicted_bytes.fetch_add(int64_t(residency_bytes_), std::memory_order_relaxed);
      }
    }
    device_->RegisterResidencyAndVA(buffer->current());
    if ((imported_ = pHeap && pHeap->memory))
      device_->ImportedBuffer(true);

    return S_OK;
  };

  // the address is another buffer's to have at once, as one placed where this was has it; the buffer itself stays for
  // the work in flight
  ~MTLD3D12Buffer() {
    if (imported_)
      device_->ImportedBuffer(false);
    const bool was_evicted = residency_bytes_ && residency_ref_.load(std::memory_order_acquire) == 0;
    if (committed_bytes_) {
      device_->resource_stats.committed_buffers.fetch_sub(1, std::memory_order_relaxed);
      device_->resource_stats.committed_buffer_bytes.fetch_sub(int64_t(committed_bytes_), std::memory_order_relaxed);
      if (was_evicted) {
        device_->PooledMemory(-int64_t(residency_bytes_));
        device_->resource_stats.evicted_objects.fetch_sub(1, std::memory_order_relaxed);
        device_->resource_stats.evicted_bytes.fetch_sub(int64_t(residency_bytes_), std::memory_order_relaxed);
      }
    }
    if (!buffer || !buffer->current()->buffer()) {
      if (pool_lease_)
        device_->ReleasePooledBuffer(std::move(pool_lease_), true);
      return;
    }
    device_->UnregisterVA(buffer->current());
    EndAfterWorkInFlight(
        device_, [device = device_, buffer = std::move(buffer), lease = std::move(pool_lease_), was_evicted]() mutable {
          if (lease) {
            // Destroy the placed Metal buffer before returning its byte range for coalescing/reuse.
            buffer = nullptr;
            device->ReleasePooledBuffer(std::move(lease));
            return;
          }
          if (!was_evicted && !buffer->current()->flags().test(BufferAllocationFlag::AllocatedOnHeap))
            device->UnregisterResidency(buffer->current()->buffer());
        }
    );
  }

  HRESULT STDMETHODCALLTYPE
  QueryInterface(REFIID riid, void **ppvObject) {
    return QueryObject<MTLD3D12Pageable, ID3D12Resource, ID3D12Pageable, ID3D12Resource1, ID3D12Resource2>(
        this, "D3D12Buffer", riid, ppvObject
    );
  }

  virtual HRESULT STDMETHODCALLTYPE
  Map(UINT Subresource, const D3D12_RANGE *pReadRange, void **ppData) {
    if (Subresource)
      return FAIL(E_INVALIDARG);
    if (!IsCpuVisibleHeap(&heap_props_))
      return FAIL(E_INVALIDARG);
    if (ppData)
      *ppData = buffer->current()->mappedMemory(0);
    return S_OK;
  };

  virtual void STDMETHODCALLTYPE Unmap(UINT Subresource, const D3D12_RANGE *pWrittenRange) {
    // no-op
  };

  virtual D3D12_RESOURCE_DESC *STDMETHODCALLTYPE
  GetDesc(D3D12_RESOURCE_DESC *__ret) {
    *__ret = desc_;
    return __ret;
  };

  virtual D3D12_GPU_VIRTUAL_ADDRESS STDMETHODCALLTYPE
  GetGPUVirtualAddress() {
    return buffer->current()->gpuAddress();
  };

  virtual HRESULT STDMETHODCALLTYPE
  WriteToSubresource(
      UINT DstSubresource, const D3D12_BOX *pDstBox, const void *pSrcData, UINT SrcRowPitch, UINT SrcSlicePitch
  ) {
    return FAIL(E_INVALIDARG);
  };

  virtual HRESULT STDMETHODCALLTYPE
  ReadFromSubresource(
      void *pDstData, UINT DstRowPitch, UINT DstSlicePitch, UINT SrcSubresource, const D3D12_BOX *pSrcBox
  ) {
    return FAIL(E_INVALIDARG);
  };

  virtual HRESULT STDMETHODCALLTYPE
  GetHeapProperties(D3D12_HEAP_PROPERTIES *pHeapProps, D3D12_HEAP_FLAGS *pFlags) {
    if (reserved_)
      return FAIL(E_INVALIDARG);
    if (pHeapProps)
      *pHeapProps = heap_props_;
    if (pFlags)
      *pFlags = heap_flags_;
    return S_OK;
  };

  virtual HRESULT STDMETHODCALLTYPE
  CreateShaderResourceView(const D3D12_SHADER_RESOURCE_VIEW_DESC *pDesc, D3D12_CPU_DESCRIPTOR_HANDLE Descriptor) {
    HRESULT hr;
    D3D12_SHADER_RESOURCE_VIEW_DESC ViewDesc;
    if (!pDesc) {
      hr = ExtractEntireResourceViewDescription(desc_, &ViewDesc);
      if (FAILED(hr))
        return hr;
    } else {
      ViewDesc = *pDesc;
    }

    if (ViewDesc.ViewDimension != D3D12_SRV_DIMENSION_BUFFER)
      return FAIL(E_INVALIDARG);

    auto [Heap, Index] = GetShaderVisibleDescriptorHeap(device_, Descriptor);
    BufferSlice Slice;

    if (ViewDesc.Format == DXGI_FORMAT_UNKNOWN || ViewDesc.Buffer.Flags & D3D12_BUFFER_SRV_FLAG_RAW) {
      UINT Stride = (ViewDesc.Buffer.Flags & D3D12_BUFFER_SRV_FLAG_RAW) ? 4 : ViewDesc.Buffer.StructureByteStride;
      Slice.firstElement = ViewDesc.Buffer.FirstElement;
      Slice.elementCount = ViewDesc.Buffer.NumElements;
      Slice.byteOffset = ViewDesc.Buffer.FirstElement * Stride;
      Slice.byteLength = ViewBytes(ViewDesc.Buffer.NumElements, Stride);
      return Heap->AddShaderResourceView(Index, buffer.ptr(), Slice);
    }

    MTL_DXGI_FORMAT_DESC Format;
    if (FAILED(MTLQueryDXGIFormat(device_->GetMTLDevice(), ViewDesc.Format, Format)) ||
        (Format.Flag & MTL_DXGI_FORMAT_VIDEO_PLANAR)) {
      ERR("D3D12Buffer::CreateShaderResourceView: not an ordinary or packed format: ", ViewDesc.Format);
      return E_FAIL;
    }
    D3D12_FEATURE_DATA_FORMAT_SUPPORT support{ViewDesc.Format};
    if (FAILED(device_->CheckFeatureSupport(D3D12_FEATURE_FORMAT_SUPPORT, &support, sizeof(support))) ||
        !(support.Support1 & D3D12_FORMAT_SUPPORT1_BUFFER))
      return FAIL(E_INVALIDARG);
    BufferViewDescriptor view_descriptor{Format.BufferPixelFormat};
    Slice.firstElement = ViewDesc.Buffer.FirstElement * (Format.BytesPerTexel / MTLGetTexelSize(Format.BufferPixelFormat));
    Slice.elementCount = ViewDesc.Buffer.NumElements |
                         (Format.Flag & MTL_DXGI_FORMAT_EMULATED_RGB32 ? SM50_TEXEL_BUFFER_METADATA_RGB32 : 0);
    Slice.byteOffset = ViewDesc.Buffer.FirstElement * Format.BytesPerTexel;
    Slice.byteLength = ViewBytes(ViewDesc.Buffer.NumElements, Format.BytesPerTexel);

    auto view = buffer->createView(view_descriptor);
    return Heap->AddShaderResourceView(Index, buffer.ptr(), view, Slice);
  };

  virtual HRESULT STDMETHODCALLTYPE
  CreateUnorderedAccessView(
      ID3D12Resource *pCounter, const D3D12_UNORDERED_ACCESS_VIEW_DESC *pDesc, D3D12_CPU_DESCRIPTOR_HANDLE Descriptor
  ) {
    HRESULT hr;
    D3D12_UNORDERED_ACCESS_VIEW_DESC ViewDesc;
    if (!pDesc) {
      hr = ExtractEntireResourceViewDescription(desc_, &ViewDesc);
      if (FAILED(hr))
        return hr;
    } else {
      ViewDesc = *pDesc;
    }

    if (ViewDesc.ViewDimension != D3D12_UAV_DIMENSION_BUFFER)
      return FAIL(E_INVALIDARG);

    auto [Heap, Index] = GetShaderVisibleDescriptorHeap(device_, Descriptor);
    BufferSlice Slice;

    if (ViewDesc.Format == DXGI_FORMAT_UNKNOWN || ViewDesc.Buffer.Flags & D3D12_BUFFER_UAV_FLAG_RAW) {
      UINT Stride = (ViewDesc.Buffer.Flags & D3D12_BUFFER_UAV_FLAG_RAW) ? 4 : ViewDesc.Buffer.StructureByteStride;
      Slice.firstElement = ViewDesc.Buffer.FirstElement;
      Slice.elementCount = ViewDesc.Buffer.NumElements;
      Slice.byteOffset = ViewDesc.Buffer.FirstElement * Stride;
      Slice.byteLength = ViewBytes(ViewDesc.Buffer.NumElements, Stride);
      if (!pCounter)
        return Heap->AddUnorderedAccessView(Index, buffer.ptr(), Slice, nullptr, 0);

      auto Counter = static_cast<MTLD3D12Buffer *>(pCounter);
      return Heap->AddUnorderedAccessView(
          Index, buffer.ptr(), Slice, Counter->buffer.ptr(), ViewDesc.Buffer.CounterOffsetInBytes
      );
    }

    MTL_DXGI_FORMAT_DESC Format;
    if (FAILED(MTLQueryDXGIFormat(device_->GetMTLDevice(), ViewDesc.Format, Format)) ||
        (Format.Flag & MTL_DXGI_FORMAT_VIDEO_PLANAR)) {
      ERR("D3D12Buffer::CreateUnorderedAccessView: not an ordinary or packed format: ", ViewDesc.Format);
      return E_FAIL;
    }
    // R32G32B32 has no typed unordered access (Format support for Direct3D Feature Level 11.0 hardware)
    if (Format.Flag & MTL_DXGI_FORMAT_EMULATED_RGB32)
      return FAIL(E_INVALIDARG);
    D3D12_FEATURE_DATA_FORMAT_SUPPORT support{ViewDesc.Format};
    if (FAILED(device_->CheckFeatureSupport(D3D12_FEATURE_FORMAT_SUPPORT, &support, sizeof(support))) ||
        !(support.Support1 & D3D12_FORMAT_SUPPORT1_BUFFER) ||
        !(support.Support1 & D3D12_FORMAT_SUPPORT1_TYPED_UNORDERED_ACCESS_VIEW))
      return FAIL(E_INVALIDARG);
    BufferViewDescriptor view_descriptor{Format.BufferPixelFormat, true};
    Slice.firstElement = ViewDesc.Buffer.FirstElement;
    Slice.elementCount = ViewDesc.Buffer.NumElements;
    Slice.byteOffset = ViewDesc.Buffer.FirstElement * Format.BytesPerTexel;
    Slice.byteLength = ViewBytes(ViewDesc.Buffer.NumElements, Format.BytesPerTexel);

    auto view = buffer->createView(view_descriptor);
    return Heap->AddUnorderedAccessView(Index, buffer.ptr(), view, Slice);
  };

  virtual HRESULT STDMETHODCALLTYPE
  CreateRenderTargetView(const D3D12_RENDER_TARGET_VIEW_DESC *pDesc, D3D12_CPU_DESCRIPTOR_HANDLE Descriptor) {
    // Metal renders to textures
    ERR("CreateRenderTargetView: a buffer cannot be a render target");
    return E_INVALIDARG;
  };

  virtual HRESULT STDMETHODCALLTYPE
  CreateDepthStencilView(const D3D12_DEPTH_STENCIL_VIEW_DESC *pDesc, D3D12_CPU_DESCRIPTOR_HANDLE Descriptor) {
    // Direct3D 12 has no depth stencil view of a buffer
    return FAIL(E_INVALIDARG);
  };

  // a buffer's tiles are 64 KB runs of its bytes, all in its one subresource
  virtual void STDMETHODCALLTYPE GetResourceTiling(
      UINT *TotalTileCount, D3D12_PACKED_MIP_INFO *PackedMipInfo, D3D12_TILE_SHAPE *StandardTileShape,
      UINT *SubresourceTilingCount, UINT FirstSubresourceTiling, D3D12_SUBRESOURCE_TILING *SubresourceTilings
  ) {
    if (!reserved_)
      return NoTiling(TotalTileCount, PackedMipInfo, StandardTileShape, SubresourceTilingCount);
    UINT tile = D3D12_TILED_RESOURCE_TILE_SIZE_IN_BYTES;
    UINT tiles = UINT((desc_.Width + tile - 1) / tile);
    if (TotalTileCount)
      *TotalTileCount = tiles;
    if (PackedMipInfo)
      *PackedMipInfo = {};
    if (StandardTileShape)
      *StandardTileShape = {tile, 1, 1};
    if (!SubresourceTilingCount)
      return;
    *SubresourceTilingCount = *SubresourceTilingCount && !FirstSubresourceTiling;
    if (*SubresourceTilingCount)
      SubresourceTilings[0] = {tiles, 1, 1, 0};
  };
};

HRESULT
CreateCommittedBuffer(
    MTLD3D12Device *pDevice, const D3D12_HEAP_PROPERTIES *pHeapProps, D3D12_HEAP_FLAGS HeapFlags,
    const D3D12_RESOURCE_DESC *pDesc, REFIID riid, void **ppResource
) {
  auto buffer = Com(new MTLD3D12Buffer(pDevice));
  HRESULT hr = buffer->Initialize(pHeapProps, HeapFlags, pDesc, nullptr, 0);
  if (FAILED(hr))
    return hr;
  if (!ppResource)
    return S_FALSE;
  return buffer->QueryInterface(riid, ppResource);
}

HRESULT
CreateReservedBuffer(
    MTLD3D12Device *pDevice, const D3D12_RESOURCE_DESC *pDesc, REFIID riid, void **ppResource
) {
  auto buffer = Com(new MTLD3D12Buffer(pDevice));
  D3D12_HEAP_PROPERTIES heap{D3D12_HEAP_TYPE_DEFAULT};
  HRESULT hr = buffer->Initialize(&heap, D3D12_HEAP_FLAG_NONE, pDesc, nullptr, 0, true);
  if (FAILED(hr))
    return hr;
  if (!ppResource)
    return S_FALSE;
  return buffer->QueryInterface(riid, ppResource);
}

HRESULT
CreatePlacedBuffer(
    MTLD3D12Device *pDevice, MTLD3D12Heap *pHeap, UINT64 Offset, const D3D12_RESOURCE_DESC *pDesc,
    const D3D12_HEAP_DESC &heap_desc, REFIID riid, void **ppResource
) {
  if (heap_desc.Flags & D3D12_HEAP_FLAG_DENY_BUFFERS)
    return FAIL(E_INVALIDARG);

  if (!pHeap->memory && pHeap->fitting_buffer_width.load(std::memory_order_relaxed) != pDesc->Width) {
    auto native = pDevice->GetMTLDevice().heapBufferSizeAndAlign(
        pDesc->Width, Buffer::placement_options(pHeap->private_storage)
    );
    if (!native.align || Offset % native.align || native.size > align(heap_desc.SizeInBytes, heap_desc.Alignment) - Offset)
      return FAIL(E_INVALIDARG);
    // every valid offset is a multiple of placement and the Metal heap ends on that boundary
    constexpr UINT64 placement = D3D12_DEFAULT_RESOURCE_PLACEMENT_ALIGNMENT;
    if (!(placement % native.align) && native.size <= align(pDesc->Width, placement))
      pHeap->fitting_buffer_width.store(pDesc->Width, std::memory_order_relaxed);
  }

  auto buffer = Com(new MTLD3D12Buffer(pDevice));
  HRESULT hr = buffer->Initialize(&heap_desc.Properties, heap_desc.Flags, pDesc, pHeap, Offset);
  if (FAILED(hr))
    return hr;
  if (!ppResource)
    return S_FALSE;
  return buffer->QueryInterface(riid, ppResource);
}

Rc<BufferAllocation>
MTLD3D12Device::AcquirePooledBuffer(
    Buffer *buffer, uint64_t length, WMTResourceOptions options, bool not_zeroed, PooledBufferLease &lease
) {
  lease = {};
  if (!buffer_pool_enabled || !buffer || !length)
    return nullptr;

  const uint64_t backing_length = align<uint64_t>(std::max<uint64_t>(length, 256ull), 16ull);
  if (backing_length > max_buffer_length)
    return nullptr;

  const auto native = GetMTLDevice().heapBufferSizeAndAlign(backing_length, options);
  if (!native.align)
    return nullptr;

  const uint64_t alignment = BufferRangePool::normalizeAlignment(native.align, 256ull);
  const uint64_t needed = std::max<uint64_t>(backing_length, native.size);
  const auto [alloc_size, eff_align] = buffer_pool_.computeRequest(needed, alignment);
  if (!alloc_size)
    return nullptr;

  const uint32_t domain = static_cast<uint32_t>(options);
  const bool is_private = (uint64_t(options) & 0xF0ull) == uint64_t(WMTResourceStorageModePrivate);
  const bool require_zeroed = is_private && !not_zeroed;

  BufferRangeAllocation range{};
  WMT::Reference<WMT::Heap> heap;
  uint64_t slab_size_to_create = 0;
  std::vector<std::pair<WMT::Reference<WMT::Heap>, uint64_t>> evicted_heaps;

  {
    std::lock_guard<mullion::mutex> lock(buffer_pool_lock_);
    if (buffer_pool_closed_)
      return nullptr;
    if (auto hit = buffer_pool_.tryAllocate(domain, needed, eff_align, require_zeroed)) {
      range = *hit;
      heap = buffer_pool_slabs_.at(range.slab_id);
      buffer_pool_oldest_.store(buffer_pool_.oldestEmptyTimestamp(), std::memory_order_relaxed);
    } else {
      if (require_zeroed && buffer_pool_.hasEmptyDirtySlab(domain)) {
        const uint64_t now = std::max<uint64_t>(GetTickCount64(), 1);
        for (const auto &ev : buffer_pool_.evictEmptySlabs(now, 0, true, domain)) {
          if (auto it = buffer_pool_slabs_.find(ev.slab_id); it != buffer_pool_slabs_.end()) {
            evicted_heaps.emplace_back(std::move(it->second), ev.size);
            buffer_pool_slabs_.erase(it);
          }
        }
        buffer_pool_oldest_.store(buffer_pool_.oldestEmptyTimestamp(), std::memory_order_relaxed);
      }
      const uint64_t max_slab_limit = std::max<uint64_t>(
          buffer_pool_.config().initial_slab_size,
          std::min<uint64_t>(buffer_pool_.config().max_slab_size, memory::Limit(GetMTLDevice()) / 8)
      );
      slab_size_to_create = buffer_pool_.chooseSlabSize(domain, alloc_size, eff_align, max_slab_limit);
    }
  }

  for (auto &[old_heap, old_size] : evicted_heaps) {
    PooledMemory(-int64_t(old_size));
    UnregisterResidency(old_heap);
  }

  bool created_slab = false;
  uint64_t created_slab_size = 0;

  if (!range) {
    if (!slab_size_to_create || memory::Short(GetMTLDevice()))
      return nullptr;
    if (memory::LimitApplies() && !memory::AdmitBytes(GetMTLDevice(), slab_size_to_create))
      return nullptr;

    WMTHeapInfo heap_info{};
    heap_info.options = options;
    heap_info.size = slab_size_to_create;
    heap_info.sparse_page_size = GetSparsePageSize();
    heap_info.type = WMTHeapTypePlacement;
    WMT::Reference<WMT::Heap> new_heap = GetMTLDevice().newHeap(heap_info);
    if (!new_heap)
      return nullptr;

    RegisterResidency(new_heap);

    {
      std::lock_guard<mullion::mutex> lock(buffer_pool_lock_);
      if (buffer_pool_closed_) {
        // Device is tearing down; undo residency outside the lock.
        heap = std::move(new_heap);
      } else {
        const uint64_t now = std::max<uint64_t>(GetTickCount64(), 1);
        const uint64_t slab_id = buffer_pool_.addSlab(domain, slab_size_to_create, now);
        buffer_pool_slabs_.emplace(slab_id, new_heap);
        if (auto alloc = buffer_pool_.allocateFromNewSlab(slab_id, needed, eff_align)) {
          range = *alloc;
          heap = std::move(new_heap);
          created_slab = true;
          created_slab_size = slab_size_to_create;
        }
        buffer_pool_oldest_.store(buffer_pool_.oldestEmptyTimestamp(), std::memory_order_relaxed);
      }
    }

    if (!range) {
      if (heap)
        UnregisterResidency(heap);
      return nullptr;
    }
  }

  if (created_slab)
    PooledMemory(int64_t(created_slab_size - range.size));
  else
    PooledMemory(-int64_t(range.size));

  auto allocation = buffer->place(heap, range.offset, options, backing_length);
  if (!allocation || !allocation->buffer()) {
    ReleasePooledBuffer(PooledBufferLease{range, std::move(heap)}, /*preserve_zeroed=*/true);
    return nullptr;
  }

  if (!is_private && !not_zeroed && !range.zeroed) {
    void *mapped = allocation->mappedMemory(0);
    if (!mapped) {
      allocation = nullptr;
      ReleasePooledBuffer(PooledBufferLease{range, std::move(heap)}, /*preserve_zeroed=*/true);
      return nullptr;
    }
    memset(mapped, 0, backing_length);
  }

  lease = PooledBufferLease{range, std::move(heap)};
  return allocation;
}

void
MTLD3D12Device::ReleasePooledBuffer(PooledBufferLease &&lease, bool preserve_zeroed) {
  if (!lease)
    return;

  const BufferRangeAllocation range = lease.range;
  std::vector<std::pair<WMT::Reference<WMT::Heap>, uint64_t>> freed_heaps;

  {
    std::lock_guard<mullion::mutex> lock(buffer_pool_lock_);
    const uint64_t now = std::max<uint64_t>(GetTickCount64(), 1);
    buffer_pool_.release(range, now, preserve_zeroed);
    const bool purge = buffer_pool_closed_ || memory::Governing();
    for (const auto &ev : buffer_pool_.evictEmptySlabs(now, kBufferPoolAge, purge)) {
      if (auto it = buffer_pool_slabs_.find(ev.slab_id); it != buffer_pool_slabs_.end()) {
        freed_heaps.emplace_back(std::move(it->second), ev.size);
        buffer_pool_slabs_.erase(it);
      }
    }
    buffer_pool_oldest_.store(buffer_pool_.oldestEmptyTimestamp(), std::memory_order_relaxed);
  }

  int64_t pooled_delta = int64_t(range.size);
  for (auto &[old_heap, old_size] : freed_heaps) {
    pooled_delta -= int64_t(old_size);
    UnregisterResidency(old_heap);
  }
  if (pooled_delta != 0)
    PooledMemory(pooled_delta);
  lease = {};
}

void
MTLD3D12Device::AgeBufferPool(uint64_t age, bool close) {
  std::vector<std::pair<WMT::Reference<WMT::Heap>, uint64_t>> freed_heaps;
  {
    std::lock_guard<mullion::mutex> lock(buffer_pool_lock_);
    if (close)
      buffer_pool_closed_ = true;
    const uint64_t now = std::max<uint64_t>(GetTickCount64(), 1);
    for (const auto &ev : buffer_pool_.evictEmptySlabs(now, age, age == 0 || close)) {
      if (auto it = buffer_pool_slabs_.find(ev.slab_id); it != buffer_pool_slabs_.end()) {
        freed_heaps.emplace_back(std::move(it->second), ev.size);
        buffer_pool_slabs_.erase(it);
      }
    }
    buffer_pool_oldest_.store(buffer_pool_.oldestEmptyTimestamp(), std::memory_order_relaxed);
  }
  for (auto &[old_heap, old_size] : freed_heaps) {
    PooledMemory(-int64_t(old_size));
    UnregisterResidency(old_heap);
  }
}

BufferRangePoolStats
MTLD3D12Device::BufferPoolStats() {
  std::lock_guard<mullion::mutex> lock(buffer_pool_lock_);
  return buffer_pool_.stats();
}

} // namespace mullion