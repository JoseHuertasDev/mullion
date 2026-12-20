// A postprocessing chain alternates between two textures. Both shader stages are permitted to read
// the previous output, but only some passes actually fetch it in the VS, on their second draw.
#include "d3d12_test.hpp"

static const char hlsl[] = R"hlsl(
Texture2D<uint> source : register(t0);
cbuffer Input : register(b0) { uint seed; };
struct O { float4 pos : SV_Position; nointerpolation uint word : TEXCOORD0; };
O vs(uint id : SV_VertexID) {
  O o;
  o.pos = float4(id == 1 ? 3 : -1, id == 2 ? 3 : -1, 0.5, 1);
  o.word = seed;
  return o;
}
O consume(uint id : SV_VertexID) {
  O o = vs(id);
  o.word = source.Load(int3(63,63,0)) + 1;
  return o;
}
uint passWord(O input) : SV_Target { return input.word; }
uint readPixel(O input) : SV_Target { return source.Load(int3(input.pos.xy,0)) + 1; }
)hlsl";

int
main(int argc, char **argv) {
  Compiler compiler;
  if (!front_end(argc, argv, compiler))
    return 77;
  auto vs = compiler.compile(hlsl, "vs", "vs"), consume = compiler.compile(hlsl, "consume", "vs"),
       ps = compiler.compile(hlsl, "passWord", "ps"), pixel = compiler.compile(hlsl, "readPixel", "ps");
  if (!expect(!vs.empty() && !consume.empty() && !ps.empty() && !pixel.empty(), "HLSL did not compile"))
    return verdict();
  ComPtr<ID3D12Device> device;
  CHECK(D3D12CreateDevice(nullptr, D3D_FEATURE_LEVEL_11_0, IID_PPV_ARGS(&device)));
  D3D12_DESCRIPTOR_RANGE range{D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 1};
  D3D12_ROOT_PARAMETER params[2]{};
  params[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
  params[0].DescriptorTable = {1, &range};
  params[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
  params[1].Constants = {0, 0, 1};
  auto rs = root_signature(device.Get(), {2, params});
  if (!expect(bool(rs), "missing root signature"))
    return verdict();
  D3D12_GRAPHICS_PIPELINE_STATE_DESC desc{rs.Get(), bytecode(vs), bytecode(ps)};
  desc.BlendState.RenderTarget[0].RenderTargetWriteMask = D3D12_COLOR_WRITE_ENABLE_ALL;
  desc.SampleMask = ~0u;
  desc.RasterizerState = {D3D12_FILL_MODE_SOLID, D3D12_CULL_MODE_NONE};
  desc.RasterizerState.DepthClipEnable = TRUE;
  desc.PrimitiveTopologyType = D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE;
  desc.NumRenderTargets = 1;
  desc.RTVFormats[0] = DXGI_FORMAT_R32_UINT;
  desc.SampleDesc = {1, 0};
  ComPtr<ID3D12PipelineState> seed, fragment, vertex;
  CHECK(device->CreateGraphicsPipelineState(&desc, IID_PPV_ARGS(&seed)));
  desc.VS = bytecode(consume);
  CHECK(device->CreateGraphicsPipelineState(&desc, IID_PPV_ARGS(&vertex)));
  desc.VS = bytecode(vs);
  desc.PS = bytecode(pixel);
  CHECK(device->CreateGraphicsPipelineState(&desc, IID_PPV_ARGS(&fragment)));

  D3D12_COMMAND_QUEUE_DESC qd{D3D12_COMMAND_LIST_TYPE_DIRECT};
  ComPtr<ID3D12CommandQueue> queue;
  ComPtr<ID3D12CommandAllocator> allocator;
  ComPtr<ID3D12GraphicsCommandList> list;
  CHECK(device->CreateCommandQueue(&qd, IID_PPV_ARGS(&queue)));
  CHECK(device->CreateCommandAllocator(qd.Type, IID_PPV_ARGS(&allocator)));
  CHECK(device->CreateCommandList(0, qd.Type, allocator.Get(), nullptr, IID_PPV_ARGS(&list)));
  CHECK(list->Close());
  constexpr UINT side = 64, count = 24;
  const auto read = D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE | D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
  constexpr auto write = D3D12_RESOURCE_STATE_RENDER_TARGET;
  D3D12_HEAP_PROPERTIES props{D3D12_HEAP_TYPE_DEFAULT};
  D3D12_RESOURCE_DESC tex{D3D12_RESOURCE_DIMENSION_TEXTURE2D, 0, side, side, 1, 1, desc.RTVFormats[0],
                          {1, 0}, D3D12_TEXTURE_LAYOUT_UNKNOWN, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET};
  D3D12_DESCRIPTOR_HEAP_DESC rtv{D3D12_DESCRIPTOR_HEAP_TYPE_RTV, 2},
      srv{D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, 2, D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE};
  ComPtr<ID3D12DescriptorHeap> targets, table;
  CHECK(device->CreateDescriptorHeap(&rtv, IID_PPV_ARGS(&targets)));
  CHECK(device->CreateDescriptorHeap(&srv, IID_PPV_ARGS(&table)));
  ComPtr<ID3D12Resource> color[2];
  D3D12_CPU_DESCRIPTOR_HANDLE rt[2];
  D3D12_GPU_DESCRIPTOR_HANDLE src[2];
  for (UINT i = 0; i < 2; i++) {
    CHECK(device->CreateCommittedResource(&props, D3D12_HEAP_FLAG_NONE, &tex, i ? read : write,
                                          nullptr, IID_PPV_ARGS(&color[i])));
    rt[i] = targets->GetCPUDescriptorHandleForHeapStart();
    rt[i].ptr += i * device->GetDescriptorHandleIncrementSize(rtv.Type);
    device->CreateRenderTargetView(color[i].Get(), nullptr, rt[i]);
    auto h = table->GetCPUDescriptorHandleForHeapStart();
    src[i] = table->GetGPUDescriptorHandleForHeapStart();
    h.ptr += i * device->GetDescriptorHandleIncrementSize(srv.Type);
    src[i].ptr += i * device->GetDescriptorHandleIncrementSize(srv.Type);
    device->CreateShaderResourceView(color[i].Get(), nullptr, h);
  }
  D3D12_PLACED_SUBRESOURCE_FOOTPRINT layout{};
  UINT64 bytes;
  device->GetCopyableFootprints(&tex, 0, 1, 0, &layout, nullptr, nullptr, &bytes);
  auto pixels = buffer(device.Get(), D3D12_HEAP_TYPE_READBACK, bytes, D3D12_RESOURCE_STATE_COPY_DEST);
  if (!expect(bool(pixels), "missing readback buffer"))
    return verdict();
  D3D12_VIEWPORT viewport{0, 0, side, side, 0, 1};
  D3D12_RECT whole{0, 0, side, side}, left{0, 0, side / 2, side}, right{side / 2, 0, side, side};
  for (UINT repeat = 0; repeat < 4; ++repeat) {
    CHECK(allocator->Reset());
    CHECK(list->Reset(allocator.Get(), seed.Get()));
    auto views = table.Get();
    list->SetDescriptorHeaps(1, &views);
    list->SetGraphicsRootSignature(rs.Get());
    list->RSSetViewports(1, &viewport);
    list->IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
    UINT first = 207 + 731 * repeat;
    list->SetGraphicsRoot32BitConstant(1, first, 0);
    for (UINT pass = 0; pass < count; ++pass) {
      UINT i = pass & 1;
      if (pass) {
        transition(list.Get(), color[1 - i].Get(), write, read);
        transition(list.Get(), color[i].Get(), read, write);
      }
      bool mixed = pass && (pass + repeat) % 5 == 0;
      list->SetGraphicsRootDescriptorTable(0, src[1 - i]);
      list->OMSetRenderTargets(1, &rt[i], FALSE, nullptr);
      list->SetPipelineState(pass ? fragment.Get() : seed.Get());
      list->RSSetScissorRects(1, mixed ? &left : &whole);
      list->DrawInstanced(3, 1, 0, 0);
      if (mixed) {
        list->SetPipelineState(vertex.Get());
        list->RSSetScissorRects(1, &right);
        list->DrawInstanced(3, 1, 0, 0);
      }
    }
    transition(list.Get(), color[1].Get(), write, D3D12_RESOURCE_STATE_COPY_SOURCE);
    D3D12_TEXTURE_COPY_LOCATION from{color[1].Get(), D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX};
    D3D12_TEXTURE_COPY_LOCATION to{pixels.Get(), D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT, {.PlacedFootprint = layout}};
    list->CopyTextureRegion(&to, 0, 0, 0, &from, nullptr);
    transition(list.Get(), color[1].Get(), D3D12_RESOURCE_STATE_COPY_SOURCE, read);
    transition(list.Get(), color[0].Get(), read, write);
    CHECK(submit(device.Get(), queue.Get(), list.Get()));
    UINT *p;
    CHECK(pixels->Map(0, nullptr, (void **)&p));
    for (UINT y = 0; y < side; ++y)
      for (UINT x = 0; x < side; ++x)
        expect(p[y * layout.Footprint.RowPitch / 4 + x] == first + count - 1, "iteration %u at %u,%u", repeat, x, y);
    pixels->Unmap(0, nullptr);
  }
  return verdict();
}
