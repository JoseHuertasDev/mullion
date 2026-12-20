// The first process creates an anisotropic sampler with LOD bias before its pipeline. A fresh process with the
// same shader store creates the pipeline first, as replay does. It should hit the archived variant immediately
// and use the same pipeline after binding the sampler. Check both the rendered pixel and the Metal call count.
#include "d3d12_test.hpp"
#include "../../src/winemetal/winemetal.h"
#include <cstring>

static const char hlsl[] = R"hlsl(
float4 vs(uint id : SV_VertexID) : SV_Position { return float4(id == 1 ? 3 : -1, id == 2 ? -3 : 1, 0.5, 1); }
Texture2D<float> t : register(t0);
SamplerState s : register(s0);
uint ps() : SV_Target { return 7 + uint(t.Sample(s, float2(0.5, 0.5))); }
)hlsl";

int
main(int argc, char **argv) {
  Compiler compiler;
  if (!front_end(argc, argv, compiler))
    return printf("skipped: dxcompiler.dll not found\n"), 77;
  auto vs = compiler.compile(hlsl, "vs", "vs"), ps = compiler.compile(hlsl, "ps", "ps");
  if (vs.empty() || ps.empty())
    return printf("failed: HLSL did not compile\n"), 1;
  const bool seed = argc > 2 && !strcmp(argv[2], "seed");
  if (!seed) {
    char temporary[MAX_PATH], directory[MAX_PATH];
    WCHAR wide[MAX_PATH];
    GetTempPathA(sizeof(temporary), temporary);
    auto unix_name = (char *(__cdecl *)(const WCHAR *))GetProcAddress(GetModuleHandleA("kernel32"), "wine_get_unix_file_name");
    if (!unix_name || !temporary_directory(temporary, "as", directory) ||
        !MultiByteToWideChar(CP_ACP, 0, directory, -1, wide, MAX_PATH))
      return printf("failed: no temporary directory\n"), 1;
    SetEnvironmentVariableA("MULLION_SHADER_CACHE", "1");
    SetEnvironmentVariableA("MULLION_SHADER_CACHE_PATH", unix_name(wide));
    // Keep background replay out of the pipeline count. Only the persisted mask can reach the next process.
    SetEnvironmentVariableA("MULLION_PIPELINE_REPLAY_THREADS", "0");
    std::string command = "\"" + std::string(argv[0]) + "\" " + (argc > 1 ? argv[1] : "dxil") + " seed";
    STARTUPINFOA startup{sizeof(startup)};
    PROCESS_INFORMATION process{};
    if (!CreateProcessA(nullptr, command.data(), nullptr, nullptr, FALSE, 0, nullptr, nullptr, &startup, &process))
      return printf("failed: could not start cache writer\n"), 1;
    DWORD code;
    bool ready = WaitForSingleObject(process.hProcess, INFINITE) == WAIT_OBJECT_0 &&
                 GetExitCodeProcess(process.hProcess, &code) && code == 0;
    CloseHandle(process.hThread);
    CloseHandle(process.hProcess);
    if (!ready)
      return printf("failed: cache writer\n"), 1;
  }

  ComPtr<ID3D12Device> device;
  ComPtr<ID3D12RootSignature> rs;
  ComPtr<ID3D12Resource> target, readback;
  ComPtr<ID3D12DescriptorHeap> rtvs, views, samplers;
  ComPtr<ID3D12CommandQueue> queue;
  ComPtr<ID3D12CommandAllocator> allocator;
  ComPtr<ID3D12GraphicsCommandList> list;
  D3D12_RESOURCE_DESC target_desc{D3D12_RESOURCE_DIMENSION_TEXTURE2D, 0, 2, 1, 1, 1, DXGI_FORMAT_R32_UINT, {1, 0},
                                  D3D12_TEXTURE_LAYOUT_UNKNOWN, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET};
  D3D12_PLACED_SUBRESOURCE_FOOTPRINT row;
  // a device and what the draws need of it
  auto start = [&] {
    if (FAILED(D3D12CreateDevice(nullptr, D3D_FEATURE_LEVEL_11_0, IID_PPV_ARGS(&device))))
      return false;
    // version 1.1: the sampler is written before its table is set
    D3D12_DESCRIPTOR_RANGE1 ranges[2] = {{D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 1}, {D3D12_DESCRIPTOR_RANGE_TYPE_SAMPLER, 1}};
    D3D12_ROOT_PARAMETER1 params[2] = {{D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE},
                                       {D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE}};
    params[0].DescriptorTable = {1, &ranges[0]};
    params[1].DescriptorTable = {1, &ranges[1]};
    rs = root_signature1(device.Get(), {2, params});
    D3D12_DESCRIPTOR_HEAP_DESC view_desc{D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, 1, D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE},
        sampler_desc{D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER, 1, D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE};
    if (FAILED(device->CreateDescriptorHeap(&view_desc, IID_PPV_ARGS(&views))) ||
        FAILED(device->CreateDescriptorHeap(&sampler_desc, IID_PPV_ARGS(&samplers))))
      return false;
    // no texture: it reads 0
    D3D12_SHADER_RESOURCE_VIEW_DESC none{DXGI_FORMAT_R32_FLOAT, D3D12_SRV_DIMENSION_TEXTURE2D,
                                         D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING};
    none.Texture2D.MipLevels = 1;
    device->CreateShaderResourceView(nullptr, &none, views->GetCPUDescriptorHandleForHeapStart());
    D3D12_HEAP_PROPERTIES heap{D3D12_HEAP_TYPE_DEFAULT};
    D3D12_DESCRIPTOR_HEAP_DESC rtv_desc{D3D12_DESCRIPTOR_HEAP_TYPE_RTV, 1};
    if (FAILED(device->CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &target_desc,
                                               D3D12_RESOURCE_STATE_RENDER_TARGET, nullptr, IID_PPV_ARGS(&target))) ||
        FAILED(device->CreateDescriptorHeap(&rtv_desc, IID_PPV_ARGS(&rtvs))))
      return false;
    device->CreateRenderTargetView(target.Get(), nullptr, rtvs->GetCPUDescriptorHandleForHeapStart());
    UINT64 size;
    device->GetCopyableFootprints(&target_desc, 0, 1, 0, &row, nullptr, nullptr, &size);
    readback = buffer(device.Get(), D3D12_HEAP_TYPE_READBACK, size, D3D12_RESOURCE_STATE_COPY_DEST);
    D3D12_COMMAND_QUEUE_DESC queue_desc{D3D12_COMMAND_LIST_TYPE_DIRECT};
    return rs && readback && SUCCEEDED(device->CreateCommandQueue(&queue_desc, IID_PPV_ARGS(&queue))) &&
           SUCCEEDED(device->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&allocator))) &&
           SUCCEEDED(device->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, allocator.Get(), nullptr,
                                               IID_PPV_ARGS(&list))) &&
           SUCCEEDED(list->Close());
  };
  auto sampler = [&] {
    D3D12_SAMPLER_DESC desc{D3D12_FILTER_ANISOTROPIC, D3D12_TEXTURE_ADDRESS_MODE_WRAP, D3D12_TEXTURE_ADDRESS_MODE_WRAP,
                            D3D12_TEXTURE_ADDRESS_MODE_WRAP, -1, 16, D3D12_COMPARISON_FUNC_NEVER, {}, 0, D3D12_FLOAT32_MAX};
    device->CreateSampler(&desc, samplers->GetCPUDescriptorHandleForHeapStart());
  };
  auto pipeline = [&] {
    D3D12_GRAPHICS_PIPELINE_STATE_DESC desc{.pRootSignature = rs.Get(), .VS = bytecode(vs), .PS = bytecode(ps)};
    desc.BlendState.RenderTarget[0].RenderTargetWriteMask = D3D12_COLOR_WRITE_ENABLE_ALL;
    desc.SampleMask = UINT_MAX;
    desc.RasterizerState = {D3D12_FILL_MODE_SOLID, D3D12_CULL_MODE_NONE};
    desc.PrimitiveTopologyType = D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE;
    desc.NumRenderTargets = 1;
    desc.RTVFormats[0] = DXGI_FORMAT_R32_UINT;
    desc.SampleDesc.Count = 1;
    ComPtr<ID3D12PipelineState> made;
    expect(SUCCEEDED(device->CreateGraphicsPipelineState(&desc, IID_PPV_ARGS(&made))), "the pipeline created");
    return made;
  };
  // what the target holds after a draw with the pipeline: ~0 when a call failed
  auto draw = [&](ID3D12PipelineState *drawn) {
    if (!drawn || FAILED(allocator->Reset()) || FAILED(list->Reset(allocator.Get(), drawn)))
      return ~0u;
    auto rtv = rtvs->GetCPUDescriptorHandleForHeapStart();
    list->OMSetRenderTargets(1, &rtv, FALSE, nullptr);
    list->SetGraphicsRootSignature(rs.Get());
    ID3D12DescriptorHeap *heaps[] = {views.Get(), samplers.Get()};
    list->SetDescriptorHeaps(2, heaps);
    list->SetGraphicsRootDescriptorTable(0, views->GetGPUDescriptorHandleForHeapStart());
    list->SetGraphicsRootDescriptorTable(1, samplers->GetGPUDescriptorHandleForHeapStart());
    D3D12_VIEWPORT viewport{0, 0, 2, 1, 0, 1};
    D3D12_RECT scissor{0, 0, 2, 1};
    list->RSSetViewports(1, &viewport);
    list->RSSetScissorRects(1, &scissor);
    list->IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
    list->DrawInstanced(3, 1, 0, 0);
    transition(list.Get(), target.Get(), D3D12_RESOURCE_STATE_RENDER_TARGET, D3D12_RESOURCE_STATE_COPY_SOURCE);
    D3D12_TEXTURE_COPY_LOCATION dst{readback.Get(), D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT};
    D3D12_TEXTURE_COPY_LOCATION src{target.Get(), D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX};
    dst.PlacedFootprint = row;
    list->CopyTextureRegion(&dst, 0, 0, 0, &src, nullptr);
    transition(list.Get(), target.Get(), D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_RENDER_TARGET);
    UINT *got;
    if (FAILED(submit(device.Get(), queue.Get(), list.Get())) || FAILED(readback->Map(0, nullptr, (void **)&got)))
      return ~0u;
    UINT value = got[0];
    readback->Unmap(0, nullptr);
    return value;
  };

  if (!start())
    return printf("failed: no device\n"), 1;
  if (seed) {
    step("the first process: a sampler, then the pipeline");
    sampler();
    auto held = pipeline();
    expect(draw(held.Get()) == 7, "the first device's draw");
    return verdict();
  }

  step("the next process: the pipeline, then the sampler");
  auto winemetal = GetModuleHandleA("winemetal.dll");
  auto enable = (decltype(&WMTDiagTimeCalls))GetProcAddress(winemetal, "WMTDiagTimeCalls");
  auto totals = (decltype(&WMTDiagTakeCalls))GetProcAddress(winemetal, "WMTDiagTakeCalls");
  if (!enable || !totals)
    return printf("failed: missing WineMetal diagnostics\n"), 1;
  enable();
  static WMTDiagCall calls[WMTUnixCallCount];
  totals(calls, WMTUnixCallCount);
  auto held = pipeline();
  // An archive hit stays lazy until the first draw. Count the whole sequence, including any compile queued
  // by the pipeline creation and any variant requested when the sampler becomes visible.
  sampler();
  expect(draw(held.Get()) == 7, "the second device's draw");
  totals(calls, WMTUnixCallCount);
  unsigned long long attempts = 0, functions = 0;
  for (auto &[number, ticks, name] : calls) {
    if (name && !strcmp(name, "MTLDevice_newRenderPipelineState"))
      attempts += number;
    if (name && !strcmp(name, "MTLLibrary_newFunction"))
      functions += number;
  }
  printf("Metal pipeline calls: %llu, shader functions: %llu\n", attempts, functions);
  // Shader instrumentation can reject a cached binary. Archived then retries the same descriptor without
  // the archive. In either case, only the original vertex and pixel functions may have been requested.
  char validation[2];
  bool instrumented = GetEnvironmentVariableA("MTL_SHADER_VALIDATION", validation, sizeof(validation)) == 1 &&
                      validation[0] == '1';
  expect(functions == 2, "%llu functions, want one vertex and one pixel function", functions);
  expect(attempts == 1 || (attempts == 2 && instrumented), "%llu render pipeline calls for the archived draw", attempts);
  return verdict();
}
