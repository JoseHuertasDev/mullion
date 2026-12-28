// Draws read a stepped instance stream and a changing root argument. A closed list
// must recompute them after a change of the stream and a late sampler the shaders
// don't use. Include direct draws on both sides of generic ones.
#include "d3d12_test.hpp"
#include "../../src/winemetal/winemetal.h"

static const char hlsl[] = R"hlsl(
cbuffer Constants : register(b0) { uint row, seed; };
struct V { float4 p : SV_Position; nointerpolation uint tag : TAG; };
V vs(uint vertex : SV_VertexID, uint instance : SV_InstanceID, uint lane : LANE, uint element : VALUE) {
  uint x = element + seed + instance;
  [unroll] for (uint i = 0; i < 56; i++) {
    x ^= x << 13; x ^= x >> 17; x ^= x << 5;
    x += i + seed;
  }
  V o;
  o.p = float4(float(instance + (vertex & 1)) / 8 - 1, 1 - float(row + (vertex >> 1)) / 8, 0.5, 1);
  o.tag = x ^ lane;
  return o;
}
uint ps(V i) : SV_Target { return i.tag; }
)hlsl";

static UINT
tag(UINT value, UINT seed, UINT instance) {
  UINT x = value + seed + instance;
  for (UINT i = 0; i < 56; i++) {
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    x += i + seed;
  }
  return x;
}

int
main(int argc, char **argv) {
  Compiler compiler;
  if (!front_end(argc, argv, compiler))
    return 77;
  auto vs = compiler.compile(hlsl, "vs", "vs"), ps = compiler.compile(hlsl, "ps", "ps");
  if (!expect(!vs.empty() && !ps.empty(), "HLSL did not compile"))
    return verdict();
  ComPtr<ID3D12Device> device;
  CHECK(make_device(nullptr, D3D_FEATURE_LEVEL_11_0, IID_PPV_ARGS(&device)));
  D3D12_ROOT_PARAMETER c{D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS};
  c.ShaderVisibility = D3D12_SHADER_VISIBILITY_VERTEX;
  c.Constants.Num32BitValues = 2;
  auto root = root_signature(device.Get(), {1, &c, 0, nullptr, D3D12_ROOT_SIGNATURE_FLAG_ALLOW_INPUT_ASSEMBLER_INPUT_LAYOUT});
  D3D12_INPUT_ELEMENT_DESC layout[] = {
      {"LANE", 0, DXGI_FORMAT_R32_UINT, 0, 0, D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA, 0},
      {"VALUE", 0, DXGI_FORMAT_R32_UINT, 1, 0, D3D12_INPUT_CLASSIFICATION_PER_INSTANCE_DATA, 2},
  };
  D3D12_GRAPHICS_PIPELINE_STATE_DESC desc{root.Get(), bytecode(vs), bytecode(ps)};
  desc.BlendState.RenderTarget[0].RenderTargetWriteMask = D3D12_COLOR_WRITE_ENABLE_ALL;
  desc.SampleMask = ~0u;
  desc.RasterizerState = {D3D12_FILL_MODE_SOLID, D3D12_CULL_MODE_NONE};
  desc.RasterizerState.DepthClipEnable = TRUE;
  desc.InputLayout = {layout, 2};
  desc.PrimitiveTopologyType = D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE;
  desc.NumRenderTargets = 1;
  desc.RTVFormats[0] = DXGI_FORMAT_R32_UINT;
  desc.SampleDesc = {1, 0};
  ComPtr<ID3D12PipelineState> pso;
  CHECK(device->CreateGraphicsPipelineState(&desc, IID_PPV_ARGS(&pso)));
  D3D12_RESOURCE_DESC image{D3D12_RESOURCE_DIMENSION_TEXTURE2D, 0, 16, 16, 1, 1, desc.RTVFormats[0],
                            {1, 0}, D3D12_TEXTURE_LAYOUT_UNKNOWN, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET};
  D3D12_HEAP_PROPERTIES heap{D3D12_HEAP_TYPE_DEFAULT};
  ComPtr<ID3D12Resource> target;
  CHECK(device->CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &image, D3D12_RESOURCE_STATE_RENDER_TARGET,
                                        nullptr, IID_PPV_ARGS(&target)));
  D3D12_DESCRIPTOR_HEAP_DESC rt{D3D12_DESCRIPTOR_HEAP_TYPE_RTV, 1};
  ComPtr<ID3D12DescriptorHeap> rtvs;
  CHECK(device->CreateDescriptorHeap(&rt, IID_PPV_ARGS(&rtvs)));
  auto rtv = rtvs->GetCPUDescriptorHandleForHeapStart();
  device->CreateRenderTargetView(target.Get(), nullptr, rtv);
  D3D12_PLACED_SUBRESOURCE_FOOTPRINT fp;
  UINT64 size;
  device->GetCopyableFootprints(&image, 0, 1, 0, &fp, nullptr, nullptr, &size);
  auto output = buffer(device.Get(), D3D12_HEAP_TYPE_READBACK, size, D3D12_RESOURCE_STATE_COPY_DEST);
  constexpr UINT count = 1026;
  struct Data {
    UINT lane[4], value[16], index[count];
  };
  auto upload = buffer(device.Get(), D3D12_HEAP_TYPE_UPLOAD, sizeof(Data), D3D12_RESOURCE_STATE_GENERIC_READ);
  Data *data;
  CHECK(upload->Map(0, nullptr, reinterpret_cast<void **>(&data)));
  *data = {};
  // One quad then degenerate triangles. Large enough to select the heavy-work path.
  UINT corners[] = {0, 1, 2, 2, 1, 3};
  memcpy(data->index, corners, sizeof(corners));
  auto address = upload->GetGPUVirtualAddress();
  D3D12_VERTEX_BUFFER_VIEW vb[] = {{address, sizeof(data->lane), 4},
                                   {address + offsetof(Data, value), sizeof(data->value), 4}};
  D3D12_INDEX_BUFFER_VIEW ib{address + offsetof(Data, index), sizeof(data->index), DXGI_FORMAT_R32_UINT};
  D3D12_VIEWPORT viewport{0, 0, 16, 16, 0, 1};
  D3D12_RECT rect{0, 0, 16, 16};
  D3D12_COMMAND_QUEUE_DESC q{D3D12_COMMAND_LIST_TYPE_DIRECT};
  ComPtr<ID3D12CommandQueue> queue;
  ComPtr<ID3D12CommandAllocator> allocator;
  ComPtr<ID3D12GraphicsCommandList> list;
  CHECK(device->CreateCommandQueue(&q, IID_PPV_ARGS(&queue)));
  CHECK(device->CreateCommandAllocator(q.Type, IID_PPV_ARGS(&allocator)));
  CHECK(device->CreateCommandList(0, q.Type, allocator.Get(), pso.Get(), IID_PPV_ARGS(&list)));
  auto bind = [&] {
    list->SetGraphicsRootSignature(root.Get());
    list->IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
    list->IASetVertexBuffers(0, 2, vb);
    list->IASetIndexBuffer(&ib);
    list->RSSetViewports(1, &viewport);
    list->RSSetScissorRects(1, &rect);
    list->OMSetRenderTargets(1, &rtv, FALSE, nullptr);
  };
  bind();
  UINT first[2] = {};
  list->SetGraphicsRoot32BitConstants(0, 2, first, 0);
  for (unsigned i = 0; i < 80; i++)
    list->DrawIndexedInstanced(count, 1, 0, 0, 0);
  CHECK(submit(device.Get(), queue.Get(), list.Get()));
  // Correct pixels alone can come from the unsplit vertex shader even when the compiler rejects
  // its argument buffer. In prepass mode wait for the producer to actually run before testing reuse.
  char mode[16] = {};
  GetEnvironmentVariableA("MULLION_D3D12_SINGLE_INSTANCE", mode, sizeof(mode));
  auto winemetal = GetModuleHandleA("winemetal.dll");
  if (sizeof(void *) == 8 && winemetal && !strcmp(mode, "prepass")) {
    ((decltype(&WMTDiagTimeCalls))GetProcAddress(winemetal, "WMTDiagTimeCalls"))();
    auto totals = (decltype(&WMTDiagTakeCalls))GetProcAddress(winemetal, "WMTDiagTakeCalls");
    WMTDiagCall calls[WMTUnixCallCount] = {};
    totals(calls, WMTUnixCallCount);
    bool ran = false;
    const auto deadline = GetTickCount64() + 5000;
    do {
      Sleep(10);
      CHECK(allocator->Reset());
      CHECK(list->Reset(allocator.Get(), pso.Get()));
      bind();
      list->SetGraphicsRoot32BitConstants(0, 2, first, 0);
      list->DrawIndexedInstanced(count, 1, 0, 0, 0);
      CHECK(submit(device.Get(), queue.Get(), list.Get()));
      totals(calls, WMTUnixCallCount);
      for (auto &[number, ticks, name] : calls)
        if (number && name && !strcmp(name, "MTLComputeCommandEncoder_encodeCommands"))
          ran = true;
    } while (!ran && GetTickCount64() < deadline);
    expect(ran, "the instance kernel ran before testing the closed list");
  } else {
    Sleep(250);
  }
  CHECK(allocator->Reset());
  CHECK(list->Reset(allocator.Get(), pso.Get()));
  bind();
  float black[4] = {};
  list->ClearRenderTargetView(rtv, black, 0, nullptr);
  auto seed = [](UINT row) { return 57u * row + 31u; };
  for (UINT row = 0; row < 16; row++) {
    UINT values[] = {row, seed(row)};
    list->SetGraphicsRoot32BitConstants(0, 2, values, 0);
    if (row == 12) {
      list->IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLESTRIP);
      list->DrawInstanced(4, 13, 0, 0);
      list->IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
    } else
      list->DrawIndexedInstanced(count, row == 13 ? 1 : 13, 0, 0, row == 14 ? 3 : 0);
  }
  transition(list.Get(), target.Get(), D3D12_RESOURCE_STATE_RENDER_TARGET, D3D12_RESOURCE_STATE_COPY_SOURCE);
  D3D12_TEXTURE_COPY_LOCATION from{target.Get(), D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX},
      to{output.Get(), D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT, {.PlacedFootprint = fp}};
  list->CopyTextureRegion(&to, 0, 0, 0, &from, nullptr);
  transition(list.Get(), target.Get(), D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_RENDER_TARGET);
  CHECK(list->Close());
  ComPtr<ID3D12DescriptorHeap> samplers;
  for (UINT run = 0; run < 3; run++) {
    if (run == 2) {
      D3D12_DESCRIPTOR_HEAP_DESC desc{D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER, 1, D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE};
      CHECK(device->CreateDescriptorHeap(&desc, IID_PPV_ARGS(&samplers)));
      D3D12_SAMPLER_DESC sampler{};
      sampler.AddressU = sampler.AddressV = sampler.AddressW = D3D12_TEXTURE_ADDRESS_MODE_CLAMP;
      sampler.ComparisonFunc = D3D12_COMPARISON_FUNC_ALWAYS;
      sampler.MipLODBias = 1;
      sampler.MaxLOD = 10;
      sampler.MaxAnisotropy = 1;
      device->CreateSampler(&sampler, samplers->GetCPUDescriptorHandleForHeapStart());
    }
    for (UINT i = 0; i < 16; i++)
      data->value[i] = (run + 1) * 333 + i;
    CHECK(forget(output.Get()));
    CHECK(execute(device.Get(), queue.Get(), list.Get()));
    const char *pixels;
    CHECK(output->Map(0, nullptr, (void **)&pixels));
    for (UINT row = 0; row < 16; row++) {
      auto got = reinterpret_cast<const UINT *>(pixels + row * fp.Footprint.RowPitch);
      for (UINT x = 0; x < 16; x++) {
        UINT at = (row == 14 ? 3 : 0) + x / 2;
        UINT want = x < (row == 13 ? 1 : 13) ? tag((run + 1) * 333 + at, seed(row), x) : 0;
        expect(got[x] == want, "run %u row %u x %u expected %u got %u", run, row, x, want, got[x]);
      }
    }
    output->Unmap(0, nullptr);
  }
  upload->Unmap(0, nullptr);
  return verdict();
}
