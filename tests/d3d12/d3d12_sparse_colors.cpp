// A pass writes only slots 0 and 4. The other four colors must keep their contents, including
// a folded clear. A second PSO in the last pass can still write a different slot.
#include "d3d12_test.hpp"

static const char hlsl[] = R"hlsl(
float4 vs(uint id : SV_VertexID) : SV_Position {
  return float4(id == 1 ? 3 : -1, id == 2 ? 3 : -1, 0.5, 1);
}
struct Out { float4 a : SV_Target0; float4 b : SV_Target4; };
Out ps() { Out o; o.a = float4(1,0,0,1); o.b = float4(0,0,1,1); return o; }
float4 extra() : SV_Target1 { return 1; }
)hlsl";

int
main(int argc, char **argv) {
  Compiler compiler;
  if (!front_end(argc, argv, compiler))
    return 77;
  auto vs = compiler.compile(hlsl, "vs", "vs"), ps = compiler.compile(hlsl, "ps", "ps");
  auto extra = compiler.compile(hlsl, "extra", "ps");
  if (!expect(!vs.empty() && !ps.empty() && !extra.empty(), "HLSL did not compile"))
    return verdict();

  constexpr UINT n = 6, width = 8, height = 8;
  ComPtr<ID3D12Device> device;
  CHECK(D3D12CreateDevice(nullptr, D3D_FEATURE_LEVEL_11_0, IID_PPV_ARGS(&device)));
  auto rs = root_signature(device.Get(), {});
  D3D12_GRAPHICS_PIPELINE_STATE_DESC desc{rs.Get(), bytecode(vs), bytecode(ps)};
  desc.BlendState.RenderTarget[0].RenderTargetWriteMask = D3D12_COLOR_WRITE_ENABLE_ALL;
  desc.SampleMask = ~0u;
  desc.RasterizerState = {D3D12_FILL_MODE_SOLID, D3D12_CULL_MODE_NONE};
  desc.RasterizerState.DepthClipEnable = TRUE;
  desc.PrimitiveTopologyType = D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE;
  desc.NumRenderTargets = n;
  desc.SampleDesc = {1, 0};
  for (UINT i = 0; i < n; ++i)
    desc.RTVFormats[i] = DXGI_FORMAT_R8G8B8A8_UNORM;
  ComPtr<ID3D12PipelineState> first, second;
  CHECK(device->CreateGraphicsPipelineState(&desc, IID_PPV_ARGS(&first)));
  desc.PS = bytecode(extra);
  CHECK(device->CreateGraphicsPipelineState(&desc, IID_PPV_ARGS(&second)));

  D3D12_COMMAND_QUEUE_DESC qd{D3D12_COMMAND_LIST_TYPE_DIRECT};
  ComPtr<ID3D12CommandQueue> queue;
  ComPtr<ID3D12CommandAllocator> allocator;
  ComPtr<ID3D12GraphicsCommandList> list;
  CHECK(device->CreateCommandQueue(&qd, IID_PPV_ARGS(&queue)));
  CHECK(device->CreateCommandAllocator(qd.Type, IID_PPV_ARGS(&allocator)));
  CHECK(device->CreateCommandList(0, qd.Type, allocator.Get(), nullptr, IID_PPV_ARGS(&list)));
  D3D12_DESCRIPTOR_HEAP_DESC hd{D3D12_DESCRIPTOR_HEAP_TYPE_RTV, n};
  ComPtr<ID3D12DescriptorHeap> heap;
  CHECK(device->CreateDescriptorHeap(&hd, IID_PPV_ARGS(&heap)));
  D3D12_HEAP_PROPERTIES props{D3D12_HEAP_TYPE_DEFAULT};
  D3D12_RESOURCE_DESC tex{D3D12_RESOURCE_DIMENSION_TEXTURE2D, 0, width, height, 1, 1, desc.RTVFormats[0],
                          {1, 0}, D3D12_TEXTURE_LAYOUT_UNKNOWN, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET};
  D3D12_CPU_DESCRIPTOR_HANDLE rt[n];
  ComPtr<ID3D12Resource> color[n];
  D3D12_PLACED_SUBRESOURCE_FOOTPRINT layout[n]{};
  UINT64 stride = D3D12_TEXTURE_DATA_PITCH_ALIGNMENT * height;
  auto pixels = buffer(device.Get(), D3D12_HEAP_TYPE_READBACK, stride * n, D3D12_RESOURCE_STATE_COPY_DEST);
  if (!expect(bool(pixels), "no readback buffer"))
    return verdict();
  const float green[] = {0, 1, 0, 1}, yellow[] = {1, 1, 0, 1};
  for (UINT i = 0; i < n; ++i) {
    CHECK(device->CreateCommittedResource(&props, D3D12_HEAP_FLAG_NONE, &tex, D3D12_RESOURCE_STATE_RENDER_TARGET,
                                          nullptr, IID_PPV_ARGS(&color[i])));
    rt[i] = heap->GetCPUDescriptorHandleForHeapStart();
    rt[i].ptr += i * device->GetDescriptorHandleIncrementSize(hd.Type);
    device->CreateRenderTargetView(color[i].Get(), nullptr, rt[i]);
    list->ClearRenderTargetView(rt[i], green, 0, nullptr);
    device->GetCopyableFootprints(&tex, 0, 1, i * stride, &layout[i], nullptr, nullptr, nullptr);
  }
  CHECK(submit(device.Get(), queue.Get(), list.Get()));

  for (UINT run = 0; run < 3; ++run) {
    CHECK(allocator->Reset());
    CHECK(list->Reset(allocator.Get(), first.Get()));
    if (run == 1)
      list->ClearRenderTargetView(rt[2], yellow, 0, nullptr);
    list->SetGraphicsRootSignature(rs.Get());
    list->OMSetRenderTargets(n, rt, FALSE, nullptr);
    D3D12_VIEWPORT viewport{0, 0, float(width), float(height), 0, 1};
    D3D12_RECT left{0, 0, width / 2, height}, right{width / 2, 0, width, height};
    list->RSSetViewports(1, &viewport);
    list->RSSetScissorRects(1, &left);
    list->IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
    list->DrawInstanced(3, 1, 0, 0);
    if (run == 2) {
      list->SetPipelineState(second.Get());
      list->RSSetScissorRects(1, &right);
      list->DrawInstanced(3, 1, 0, 0);
    }
    for (UINT i = 0; i < n; ++i) {
      transition(list.Get(), color[i].Get(), D3D12_RESOURCE_STATE_RENDER_TARGET, D3D12_RESOURCE_STATE_COPY_SOURCE);
      D3D12_TEXTURE_COPY_LOCATION src{color[i].Get(), D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX};
      D3D12_TEXTURE_COPY_LOCATION dst{pixels.Get(), D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT, {.PlacedFootprint = layout[i]}};
      list->CopyTextureRegion(&dst, 0, 0, 0, &src, nullptr);
      transition(list.Get(), color[i].Get(), D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_RENDER_TARGET);
    }
    CHECK(submit(device.Get(), queue.Get(), list.Get()));
    UINT *values;
    CHECK(pixels->Map(0, nullptr, (void **)&values));
    for (UINT i = 0; i < n; ++i)
      for (UINT y = 0; y < height; ++y)
        for (UINT x = 0; x < width; ++x) {
          UINT want = 0xff00ff00;
          if (x < width / 2 && (i == 0 || i == 4))
            want = i == 0 ? 0xff0000ff : 0xffff0000;
          if (run && i == 2)
            want = 0xff00ffff;
          if (run == 2 && i == 1 && x >= width / 2)
            want = 0xffffffff;
          auto off = layout[i].Offset + y * layout[i].Footprint.RowPitch;
          expect(values[off / 4 + x] == want, "run %u color %u at %u,%u", run, i, x, y);
        }
    pixels->Unmap(0, nullptr);
  }
  return verdict();
}
