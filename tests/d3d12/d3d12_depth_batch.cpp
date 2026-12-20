// Multiple depth ranges over a read-only attachment, then a depth write and a second recording.
#include "d3d12_test.hpp"

// a pipeline stream entry: its type, then its data, at pointer alignment
template <D3D12_PIPELINE_STATE_SUBOBJECT_TYPE Type, typename Data> struct alignas(void *) Subobject {
  D3D12_PIPELINE_STATE_SUBOBJECT_TYPE type = Type;
  Data data;
};

static const char hlsl[] = R"(
float4 vs(uint id : SV_VertexID) : SV_Position {
  float2 uv = float2((id << 1) & 2, id & 2);
  return float4(uv * float2(2, -2) + float2(-1, 1), 0.25, 1);
}
float4 ps() : SV_Target { return 1; }
float4 write_ps() : SV_Target { return 0; }
)";

int
main(int argc, char **argv) {
  Compiler compiler;
  if (!front_end(argc, argv, compiler)) {
    printf("skipped: dxcompiler.dll not found\n");
    return 77;
  }
  auto vs = compiler.compile(hlsl, "vs", "vs"), ps = compiler.compile(hlsl, "ps", "ps");
  if (!expect(!vs.empty() && !ps.empty(), "the shaders do not compile"))
    return verdict();
  ComPtr<ID3D12Device2> device;
  CHECK(make_device(nullptr, D3D_FEATURE_LEVEL_11_0, IID_PPV_ARGS(&device)));
  D3D12_FEATURE_DATA_D3D12_OPTIONS2 options{};
  CHECK(device->CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS2, &options, sizeof(options)));
  if (!options.DepthBoundsTestSupported) {
    printf("skipped: no depth bounds test\n");
    return 77;
  }
  ComPtr<ID3D12CommandQueue> queue;
  const D3D12_COMMAND_QUEUE_DESC queue_desc{D3D12_COMMAND_LIST_TYPE_DIRECT};
  CHECK(device->CreateCommandQueue(&queue_desc, IID_PPV_ARGS(&queue)));
  ComPtr<ID3D12CommandAllocator> allocator;
  CHECK(device->CreateCommandAllocator(queue_desc.Type, IID_PPV_ARGS(&allocator)));
  ComPtr<ID3D12GraphicsCommandList1> list;
  CHECK(device->CreateCommandList(0, queue_desc.Type, allocator.Get(), nullptr, IID_PPV_ARGS(&list)));
  CHECK(list->Close());
  auto rs = root_signature(device.Get(), {});
  if (!expect(bool(rs), "the root signature is refused"))
    return verdict();

  struct {
    Subobject<D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_ROOT_SIGNATURE, ID3D12RootSignature *> rs;
    Subobject<D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_VS, D3D12_SHADER_BYTECODE> vs;
    Subobject<D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PS, D3D12_SHADER_BYTECODE> ps;
    Subobject<D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL1, D3D12_DEPTH_STENCIL_DESC1> depth;
    Subobject<D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL_FORMAT, DXGI_FORMAT> depth_format;
    Subobject<D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RENDER_TARGET_FORMATS, D3D12_RT_FORMAT_ARRAY> targets;
    Subobject<D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PRIMITIVE_TOPOLOGY, D3D12_PRIMITIVE_TOPOLOGY_TYPE> topology;
    Subobject<D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RASTERIZER, D3D12_RASTERIZER_DESC> rasterizer;
  } stream{};
  stream.rs.data = rs.Get(), stream.vs.data = bytecode(vs), stream.ps.data = bytecode(ps);
  stream.depth.data = {TRUE, D3D12_DEPTH_WRITE_MASK_ZERO, D3D12_COMPARISON_FUNC_ALWAYS};
  stream.depth.data.DepthBoundsTestEnable = TRUE;
  stream.depth_format.data = DXGI_FORMAT_D32_FLOAT;
  stream.targets.data = {{DXGI_FORMAT_R8G8B8A8_UNORM}, 1};
  stream.topology.data = D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE;
  stream.rasterizer.data = {D3D12_FILL_MODE_SOLID, D3D12_CULL_MODE_NONE};
  stream.rasterizer.data.DepthClipEnable = TRUE;
  D3D12_PIPELINE_STATE_STREAM_DESC desc{sizeof(stream), &stream};
  ComPtr<ID3D12PipelineState> pipeline, plain;
  CHECK(device->CreatePipelineState(&desc, IID_PPV_ARGS(&pipeline)));
  auto black = compiler.compile(hlsl, "write_ps", "ps");
  if (!expect(!black.empty(), "depth writer did not compile"))
    return verdict();
  stream.ps.data = bytecode(black);
  stream.depth.data.DepthWriteMask = D3D12_DEPTH_WRITE_MASK_ALL;
  stream.depth.data.DepthBoundsTestEnable = FALSE;
  CHECK(device->CreatePipelineState(&desc, IID_PPV_ARGS(&plain)));

  constexpr UINT size = 4;
  const D3D12_HEAP_PROPERTIES props{D3D12_HEAP_TYPE_DEFAULT};
  const D3D12_RESOURCE_DESC target_desc{D3D12_RESOURCE_DIMENSION_TEXTURE2D, 0, size, size, 1, 1,
                                        DXGI_FORMAT_R8G8B8A8_UNORM, {1, 0}, D3D12_TEXTURE_LAYOUT_UNKNOWN,
                                        D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET};
  auto depth_desc = target_desc;
  depth_desc.Format = DXGI_FORMAT_D32_FLOAT, depth_desc.Flags = D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL;
  ComPtr<ID3D12Resource> target, depth;
  CHECK(device->CreateCommittedResource(&props, D3D12_HEAP_FLAG_NONE, &target_desc, D3D12_RESOURCE_STATE_RENDER_TARGET,
                                        nullptr, IID_PPV_ARGS(&target)));
  CHECK(device->CreateCommittedResource(&props, D3D12_HEAP_FLAG_NONE, &depth_desc, D3D12_RESOURCE_STATE_DEPTH_WRITE,
                                        nullptr, IID_PPV_ARGS(&depth)));
  ComPtr<ID3D12DescriptorHeap> rtvs, dsvs;
  const D3D12_DESCRIPTOR_HEAP_DESC rtv_desc{D3D12_DESCRIPTOR_HEAP_TYPE_RTV, 1},
      dsv_desc{D3D12_DESCRIPTOR_HEAP_TYPE_DSV, 1};
  CHECK(device->CreateDescriptorHeap(&rtv_desc, IID_PPV_ARGS(&rtvs)));
  CHECK(device->CreateDescriptorHeap(&dsv_desc, IID_PPV_ARGS(&dsvs)));
  auto rtv = rtvs->GetCPUDescriptorHandleForHeapStart(), dsv = dsvs->GetCPUDescriptorHandleForHeapStart();
  device->CreateRenderTargetView(target.Get(), nullptr, rtv);
  device->CreateDepthStencilView(depth.Get(), nullptr, dsv);

  D3D12_PLACED_SUBRESOURCE_FOOTPRINT footprint{};
  UINT64 length = 0;
  device->GetCopyableFootprints(&target_desc, 0, 1, 0, &footprint, nullptr, nullptr, &length);
  auto pixels = buffer(device.Get(), D3D12_HEAP_TYPE_READBACK, length, D3D12_RESOURCE_STATE_COPY_DEST);
  if (!expect(bool(pixels), "no readback buffer"))
    return verdict();

  for (UINT run = 0; run < 2; ++run) {
    CHECK(allocator->Reset());
    CHECK(list->Reset(allocator.Get(), pipeline.Get()));
    const float zero[4]{};
    const float initial = run ? 0.25f : 0.75f;
    list->ClearRenderTargetView(rtv, zero, 0, nullptr);
    list->ClearDepthStencilView(dsv, D3D12_CLEAR_FLAG_DEPTH, initial, 0, 0, nullptr);
    list->OMSetRenderTargets(1, &rtv, FALSE, &dsv);
    const D3D12_VIEWPORT viewport{0, 0, size, size, 0, 1};
    list->RSSetViewports(1, &viewport);
    list->SetGraphicsRootSignature(rs.Get());
    list->IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);

    // Four different bounds fill the batch. A fifth range starts another one. The black draw
    // writes 0.25 to just one row. The next bound is unchanged, yet must reflect the new Z.
    const float bounds[][2] = {
        {0, .5f}, {.5f, 1}, {.8f, 1}, {.74f, .76f}, {.5f, 1}, {.8f, 1}, {.74f, 1}, {.1f, .3f},
        {.1f, .3f}, {.5f, 1}, {.2f, .4f}, {.6f, .8f}, {.6f, .8f}, {.8f, 1}, {.74f, .79f}, {.9f, 1}
    };
    for (LONG y = 0; y < LONG(size); ++y) {
      if (y == 2) {
        D3D12_RECT row{0, y, LONG(size), y + 1};
        list->RSSetScissorRects(1, &row);
        list->SetPipelineState(plain.Get());
        list->DrawInstanced(3, 1, 0, 0);
        list->SetPipelineState(pipeline.Get());
      }
      for (LONG x = 0; x < LONG(size); ++x) {
        D3D12_RECT rect{x, y, x + 1, y + 1};
        list->RSSetScissorRects(1, &rect);
        const auto &range = bounds[size * y + x];
        list->OMSetDepthBounds(range[0], range[1]);
        list->DrawInstanced(3, 1, 0, 0);
      }
    }
    transition(list.Get(), target.Get(), D3D12_RESOURCE_STATE_RENDER_TARGET, D3D12_RESOURCE_STATE_COPY_SOURCE);
    D3D12_TEXTURE_COPY_LOCATION src{target.Get(), D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX};
    D3D12_TEXTURE_COPY_LOCATION dst{pixels.Get(), D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT, {.PlacedFootprint = footprint}};
    list->CopyTextureRegion(&dst, 0, 0, 0, &src, nullptr);
    transition(list.Get(), target.Get(), D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_RENDER_TARGET);
    CHECK(submit(device.Get(), queue.Get(), list.Get()));
    unsigned char *bytes;
    CHECK(pixels->Map(0, nullptr, (void **)&bytes));
    for (UINT y = 0; y < size; ++y)
      for (UINT x = 0; x < size; ++x) {
        float z = y == 2 ? 0.25f : initial;
        const auto &range = bounds[size * y + x];
        unsigned want = range[0] <= z && z <= range[1] ? 255 : 0;
        unsigned got = bytes[y * footprint.Footprint.RowPitch + 4 * x];
        expect(got == want, "run %u (%u,%u) got %u expected %u", run, x, y, got, want);
      }
    pixels->Unmap(0, nullptr);
  }
  return verdict();
}
