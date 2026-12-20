// Timestamps in separate lists between indexed indirect draws. The attachments and counter slots
// must survive encoding together, multiple markers and a second submission of the closed lists.
#include "d3d12_test.hpp"

static const char hlsl[] = R"hlsl(
float4 vs(uint id : SV_VertexID) : SV_Position {
  // corners computed, not read from a constant array: Metal's shader validation refuses that indexed load
  id %= 6;
  return float4(id == 1 || id >= 4 ? 1 : -1, id <= 1 || id == 4 ? 1 : -1, 0.5, 1);
}
float4 ps() : SV_Target { return 1; }
)hlsl";

constexpr UINT size = 8, count = 5, stamps = 4 * count;
int
main(int argc, char **argv) {
  const char *mode = argc > 2 ? argv[2] : "";
  const bool tail = !strncmp(mode, "tail-", 5);
  if (tail)
    mode += 5;
  const bool shared = !strcmp(mode, "shared");
  const bool mixed = !strcmp(mode, "mixed");
  const bool disjoint = !strcmp(mode, "disjoint");
  const bool barrier = mixed || !strcmp(mode, "barrier");
  const bool no_end = tail && !strcmp(mode, "noend");
  Compiler compiler;
  if (!front_end(argc, argv, compiler)) {
    printf("skipped: dxcompiler.dll not found\n");
    return 77;
  }
  auto vs = compiler.compile(hlsl, "vs", "vs"), ps = compiler.compile(hlsl, "ps", "ps");
  if (!expect(!vs.empty() && !ps.empty(), "HLSL did not compile"))
    return verdict();
  ComPtr<ID3D12Device> device;
  CHECK(D3D12CreateDevice(nullptr, D3D_FEATURE_LEVEL_11_0, IID_PPV_ARGS(&device)));
  auto rs = root_signature(device.Get(), {});
  D3D12_GRAPHICS_PIPELINE_STATE_DESC desc{rs.Get(), bytecode(vs), bytecode(ps)};
  desc.BlendState.RenderTarget[0].RenderTargetWriteMask = D3D12_COLOR_WRITE_ENABLE_ALL;
  desc.SampleMask = ~0u;
  desc.RasterizerState = {D3D12_FILL_MODE_SOLID, D3D12_CULL_MODE_NONE};
  desc.RasterizerState.DepthClipEnable = TRUE;
  desc.PrimitiveTopologyType = D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE;
  desc.NumRenderTargets = 1;
  desc.RTVFormats[0] = DXGI_FORMAT_R8G8B8A8_UNORM;
  desc.SampleDesc = {1, 0};
  ComPtr<ID3D12PipelineState> pso;
  CHECK(device->CreateGraphicsPipelineState(&desc, IID_PPV_ARGS(&pso)));
  D3D12_HEAP_PROPERTIES heap{D3D12_HEAP_TYPE_DEFAULT};
  D3D12_RESOURCE_DESC texture{D3D12_RESOURCE_DIMENSION_TEXTURE2D, 0, size, size, 1, 1, desc.RTVFormats[0],
                              {1, 0}, D3D12_TEXTURE_LAYOUT_UNKNOWN, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET};
  ComPtr<ID3D12Resource> target;
  CHECK(device->CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &texture, D3D12_RESOURCE_STATE_RENDER_TARGET,
                                        nullptr, IID_PPV_ARGS(&target)));
  // Same dimensions and format, distinct allocation. Avoid implicit initialization in the marker list.
  ComPtr<ID3D12Resource> other;
  if (disjoint || mixed) {
    CHECK(device->CreateCommittedResource(&heap, D3D12_HEAP_FLAG_CREATE_NOT_ZEROED, &texture,
                                         D3D12_RESOURCE_STATE_RENDER_TARGET, nullptr, IID_PPV_ARGS(&other)));
  }
  D3D12_DESCRIPTOR_HEAP_DESC rtv_desc{D3D12_DESCRIPTOR_HEAP_TYPE_RTV, 1};
  ComPtr<ID3D12DescriptorHeap> rtvs;
  CHECK(device->CreateDescriptorHeap(&rtv_desc, IID_PPV_ARGS(&rtvs)));
  auto rtv = rtvs->GetCPUDescriptorHandleForHeapStart();
  device->CreateRenderTargetView(target.Get(), nullptr, rtv);
  D3D12_QUERY_HEAP_DESC heap_desc{D3D12_QUERY_HEAP_TYPE_TIMESTAMP, stamps};
  ComPtr<ID3D12QueryHeap> times;
  CHECK(device->CreateQueryHeap(&heap_desc, IID_PPV_ARGS(&times)));
  auto clocks = buffer(device.Get(), D3D12_HEAP_TYPE_READBACK, stamps * sizeof(UINT64), D3D12_RESOURCE_STATE_COPY_DEST);
  D3D12_PLACED_SUBRESOURCE_FOOTPRINT footprint{};
  UINT64 length = 0;
  device->GetCopyableFootprints(&texture, 0, 1, 0, &footprint, nullptr, nullptr, &length);
  auto pixels = buffer(device.Get(), D3D12_HEAP_TYPE_READBACK, length, D3D12_RESOURCE_STATE_COPY_DEST);
  auto args = buffer(device.Get(), D3D12_HEAP_TYPE_UPLOAD, count * sizeof(D3D12_DRAW_INDEXED_ARGUMENTS),
                     D3D12_RESOURCE_STATE_GENERIC_READ);
  auto ib = buffer(device.Get(), D3D12_HEAP_TYPE_UPLOAD, 6 * sizeof(UINT), D3D12_RESOURCE_STATE_GENERIC_READ);
  if (!expect(pixels && args && ib && clocks, "buffers missing"))
    return verdict();
  UINT *indices;
  CHECK(ib->Map(0, nullptr, (void **)&indices));
  for (UINT i = 0; i < 6; ++i)
    indices[i] = i;
  ib->Unmap(0, nullptr);
  D3D12_INDEX_BUFFER_VIEW view{ib->GetGPUVirtualAddress(), 6 * sizeof(UINT), DXGI_FORMAT_R32_UINT};
  D3D12_DRAW_INDEXED_ARGUMENTS *draw;
  CHECK(args->Map(0, nullptr, (void **)&draw));
  // A stale command from another column must be observable.
  for (UINT i = 0; i < count; ++i)
    draw[i] = {i % 2 ? 0u : 6u, 1, 0, 0, 0};
  args->Unmap(0, nullptr);
  D3D12_INDIRECT_ARGUMENT_DESC op{D3D12_INDIRECT_ARGUMENT_TYPE_DRAW_INDEXED};
  D3D12_COMMAND_SIGNATURE_DESC sd{sizeof(D3D12_DRAW_INDEXED_ARGUMENTS), 1, &op};
  ComPtr<ID3D12CommandSignature> sig;
  CHECK(device->CreateCommandSignature(&sd, nullptr, IID_PPV_ARGS(&sig)));
  ComPtr<ID3D12CommandQueue> queue;
  D3D12_COMMAND_QUEUE_DESC qd{D3D12_COMMAND_LIST_TYPE_DIRECT};
  CHECK(device->CreateCommandQueue(&qd, IID_PPV_ARGS(&queue)));
  constexpr UINT n = 2 * count + 2;
  ComPtr<ID3D12CommandAllocator> owners[n];
  ComPtr<ID3D12GraphicsCommandList> lists[n];
  ID3D12CommandList *work[n - 1];
  // A single allocator may reuse the indirect command buffers of earlier lists. Each resolver must
  // execute only after the draws consuming the previous contents.
  auto begin = [&](UINT i) -> HRESULT {
    auto &owner = owners[shared ? 0 : i];
    if (!owner) {
      auto hr = device->CreateCommandAllocator(qd.Type, IID_PPV_ARGS(&owner));
      if (FAILED(hr))
        return hr;
    }
    auto hr = device->CreateCommandList(0, qd.Type, owner.Get(), pso.Get(), IID_PPV_ARGS(&lists[i]));
    if (i < n - 1)
      work[i] = lists[i].Get();
    return hr;
  };
  CHECK(begin(0));
  const float black[4]{};
  lists[0]->ClearRenderTargetView(rtv, black, 0, nullptr);
  CHECK(lists[0]->Close());
  D3D12_VIEWPORT viewport{0, 0, float(size), float(size), 0, 1};
  for (UINT i = 0; i < count; ++i) {
    CHECK(begin(2 * i + 1));
    auto list = lists[2 * i + 1].Get();
    list->EndQuery(times.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 4 * i);
    list->SetGraphicsRootSignature(rs.Get());
    list->OMSetRenderTargets(1, &rtv, FALSE, nullptr);
    list->RSSetViewports(1, &viewport);
    D3D12_RECT scissor{LONG(i), 0, LONG(i + 1), LONG(size)};
    list->RSSetScissorRects(1, &scissor);
    list->IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
    list->IASetIndexBuffer(&view);
    list->ExecuteIndirect(sig.Get(), 1, args.Get(), i * sizeof(*draw), nullptr, 0);
    if (!no_end)
      list->EndQuery(times.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 4 * i + 1);
    CHECK(list->Close());
    CHECK(begin(2 * i + 2));
    auto marker = lists[2 * i + 2].Get();
    if (no_end)
      marker->EndQuery(times.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 4 * i + 1);
    marker->EndQuery(times.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 4 * i + 2);
    if (other) {
      transition(marker, other.Get(), D3D12_RESOURCE_STATE_RENDER_TARGET, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
      transition(marker, other.Get(), D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_RENDER_TARGET);
    }
    if (barrier) {
      transition(marker, target.Get(), D3D12_RESOURCE_STATE_RENDER_TARGET, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
      transition(marker, target.Get(), D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_RENDER_TARGET);
    }
    marker->EndQuery(times.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 4 * i + 3);
    CHECK(marker->Close());
  }
  CHECK(begin(n - 1));
  auto resolve = lists[n - 1].Get();
  resolve->ResolveQueryData(times.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 0, stamps, clocks.Get(), 0);
  transition(resolve, target.Get(), D3D12_RESOURCE_STATE_RENDER_TARGET, D3D12_RESOURCE_STATE_COPY_SOURCE);
  D3D12_TEXTURE_COPY_LOCATION src{target.Get(), D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX};
  D3D12_TEXTURE_COPY_LOCATION dst{pixels.Get(), D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT, {.PlacedFootprint = footprint}};
  resolve->CopyTextureRegion(&dst, 0, 0, 0, &src, nullptr);
  transition(resolve, target.Get(), D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_RENDER_TARGET);
  CHECK(resolve->Close());
  UINT64 last = 0;
  for (UINT run = 0; run < 2; ++run) {
    CHECK(forget(clocks.Get()));
    CHECK(forget(pixels.Get()));
    queue->ExecuteCommandLists(n - 1, work);
    CHECK(execute(device.Get(), queue.Get(), resolve));
    UINT64 *t;
    CHECK(clocks->Map(0, nullptr, (void **)&t));
    expect(t[0] > last, "run %u did not write a new first timestamp", run);
    expect(t[1] > t[0], "run %u has an empty first interval", run);
    for (UINT i = 0; i < stamps; ++i) {
      expect(t[i] && t[i] != ~UINT64(0) && t[i] >= last, "run %u timestamp %u invalid", run, i);
      last = t[i];
    }
    if (barrier)
      expect(t[4 * (count - 1) + 1] > t[1], "run %u merged across a resource transition", run);
    if (disjoint)
      expect(t[4 * (count - 1) + 1] == t[1], "run %u split on an unrelated transition", run);
    if (tail)
      for (UINT i = 0; i < stamps; i += 4)
        expect(t[i + 1] == t[i + 2] && t[i + 1] == t[i + 3], "run %u extra marker encoder after draw %u", run, i / 4);
    clocks->Unmap(0, nullptr);
    unsigned char *bytes;
    CHECK(pixels->Map(0, nullptr, (void **)&bytes));
    for (UINT y = 0; y < size; ++y)
      for (UINT x = 0; x < size; ++x)
        expect(bytes[y * footprint.Footprint.RowPitch + 4 * x] == (x < count && x % 2 == 0 ? 255 : 0),
               "run %u pixel %u %u", run, x, y);
    pixels->Unmap(0, nullptr);
  }
  return verdict();
}
