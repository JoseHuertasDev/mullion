#include "d3d12_pipeline.hpp"
#include "d3d12_device.hpp"
#include "mullion_qos.hpp"
#include "mullion_shader_cache.hpp"
#include "log/log.hpp"
#include "thread.hpp"
#include "util_env.hpp"
#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <cstring>
#include <unordered_map>
#include <unordered_set>

// every pipeline a program creates is written to its shader cache with everything it is
// made of (its description, shaders and root signature), and the first device of a later run fills archive gaps on
// background threads as it starts, which leaves their converted functions in the cache and their Metal pipelines in
// the pipeline archive: a pipeline the program creates during play is then made from those, not compiled. The
// records can live separately from the converter version. Fossilize-style replay for Metal.
namespace mullion::replay {

struct Recorder {
  WMT::Reference<WMT::CacheWriter> writer;
  bool separate = false;
  mullion::mutex mutex;
  std::unordered_set<Sha1Digest> keys;
  uint32_t sampler_emulations = 0;
  uint32_t part = 0;
  std::vector<Sha1Digest> current;
};

namespace {

constexpr char kRecordMagic[] = "REPLAYPS";
constexpr char kListMagic[] = "REPLAYLS";
constexpr char kIndexMagic[] = "REPLAYIX";
constexpr uint32_t kFormat = 1;
constexpr uint32_t kIndexFormat = 1;
// a list part holds this many keys: each new pipeline writes the part it lands in again, not the whole list
constexpr uint32_t kPart = 256;
// cap pending archive additions during replay to 4 shards (128 pipelines) so faster multi-threaded replay
// cannot accumulate unbounded retained Metal descriptors/functions on 16 GB unified-memory Macs
constexpr size_t kReplayMaxPendingArchive = 128;

// Compact per-recorded-pipeline shard cache entry persisted under kIndexMagic so warm launches verify
// thousands of already-archived pipelines in a single SQLite read instead of N*2 point lookups.
constexpr uint16_t kShardUnknown = 0xFFFF;
constexpr uint16_t kShardLegacy = 0xFFFE;
constexpr uint8_t kIndexFlagSamplerVariant = 1;

struct IndexHeader {
  uint32_t format;
  uint32_t count;
};

struct IndexEntry {
  uint16_t shard;
  uint8_t flags;
  uint8_t reserved;
};
static_assert(sizeof(IndexEntry) == 4);

thread_local bool replaying = false;

Sha1Digest
IndexKey(MTLD3D12Device *device, uint32_t unused_samplers) {
  Sha1HashState h;
  h.update(kIndexMagic, sizeof(kIndexMagic));
  h.update(unused_samplers);
  return device->MakeArchiveKey(h.final());
}

std::vector<IndexEntry>
LoadIndex(WMT::CacheReader reader, const Sha1Digest &key, size_t total) {
  std::vector<IndexEntry> entries(total, IndexEntry{kShardUnknown, 0, 0});
  auto stored = reader.get(key);
  if (!stored)
    return entries;
  size_t raw_size = stored.getBytes(nullptr, 0);
  if (raw_size < sizeof(IndexHeader) + sizeof(Sha1Digest))
    return entries;
  std::string bytes(raw_size, '\0');
  stored.getBytes(bytes.data(), bytes.size());
  size_t body = bytes.size() - sizeof(Sha1Digest);
  if (memcmp(Sha1HashState::compute(bytes.data(), body).data, bytes.data() + body, sizeof(Sha1Digest)))
    return entries;
  IndexHeader header{};
  memcpy(&header, bytes.data(), sizeof(header));
  if (header.format != kIndexFormat || header.count > total ||
      body != sizeof(header) + size_t(header.count) * sizeof(IndexEntry))
    return entries;
  if (header.count)
    memcpy(entries.data(), bytes.data() + sizeof(header), size_t(header.count) * sizeof(IndexEntry));
  return entries;
}

void
SaveIndex(WMT::CacheWriter writer, const Sha1Digest &key, const std::vector<IndexEntry> &entries) {
  if (!writer || entries.empty())
    return;
  IndexHeader header{kIndexFormat, uint32_t(entries.size())};
  std::string bytes;
  bytes.reserve(sizeof(header) + entries.size() * sizeof(IndexEntry) + sizeof(Sha1Digest));
  bytes.append(reinterpret_cast<const char *>(&header), sizeof(header));
  bytes.append(reinterpret_cast<const char *>(entries.data()), entries.size() * sizeof(IndexEntry));
  auto digest = Sha1HashState::compute(bytes.data(), bytes.size());
  bytes.append(reinterpret_cast<const char *>(digest.data), sizeof(digest));
  writer.set(key, WMT::MakeDispatchData(bytes.data(), bytes.size()));
}

Sha1Digest
RecordKey(const Sha1Digest &pipeline) {
  Sha1HashState h;
  h.update(kRecordMagic, sizeof(kRecordMagic));
  h.update(pipeline);
  return h.final();
}

Sha1Digest
PartKey(uint32_t part) {
  Sha1HashState h;
  h.update(kListMagic, sizeof(kListMagic));
  h.update(part);
  return h.final();
}

// The AIR store can be shared by multiple programs. A sampler used by a launcher must not widen a game's shaders.
Sha1Digest
SamplersKey() {
  static const auto key = [] {
    Sha1HashState h;
    constexpr char magic[] = "SAMPLERS";
    h.update(magic, sizeof(magic));
    auto exe = env::getExePath();
    h.update(exe.data(), exe.size());
    return h.final();
  }();
  return key;
}

struct Writer {
  std::string bytes;
  template <typename T>
  void
  put(const T &value) {
    bytes.append(reinterpret_cast<const char *>(&value), sizeof(T));
  }
  void
  blob(const void *data, size_t size) {
    put(uint64_t(data ? size : 0));
    if (data && size)
      bytes.append(reinterpret_cast<const char *>(data), size);
  }
  void
  text(const char *s) {
    blob(s, s ? strlen(s) + 1 : 0);
  }
};

struct Reader {
  const char *at, *end;
  bool ok = true;
  template <typename T>
  T
  get() {
    T value{};
    if (size_t(end - at) < sizeof(T)) {
      ok = false;
      return value;
    }
    memcpy(&value, at, sizeof(T));
    at += sizeof(T);
    return value;
  }
  // into `keep`, which outlives the description that points into it
  const char *
  blob(std::deque<std::string> &keep, size_t *size = nullptr) {
    auto length = get<uint64_t>();
    if (!ok || uint64_t(end - at) < length) {
      ok = false;
      return nullptr;
    }
    if (size)
      *size = length;
    if (!length)
      return nullptr;
    auto data = keep.emplace_back(at, length).data();
    at += length;
    return data;
  }
};

std::string
Serialize(const PipelineStateStream &stream, MTLD3D12RootSignature *signature) {
  Writer w;
  w.put(kFormat);
  bool compute = stream.desc_cs.CS.pShaderBytecode;
  w.put(uint8_t(compute));
  const char *blob = nullptr;
  UINT blob_size = signature ? signature->GetBlob((const void **)&blob) : 0;
  // a signature the shaders embed is theirs to give again
  bool embedded = compute ? !stream.desc_cs.pRootSignature : !stream.desc_graphics.pRootSignature;
  w.blob(embedded ? nullptr : blob, blob_size);
  if (compute) {
    auto desc = stream.desc_cs;
    desc.pRootSignature = nullptr;
    desc.CS = {};
    desc.CachedPSO = {};
    w.put(desc);
    w.blob(stream.desc_cs.CS.pShaderBytecode, stream.desc_cs.CS.BytecodeLength);
    return std::move(w.bytes);
  }
  auto &g = stream.desc_graphics;
  auto desc = g;
  desc.pRootSignature = nullptr;
  desc.VS = desc.PS = desc.DS = desc.HS = desc.GS = {};
  desc.StreamOutput.pSODeclaration = nullptr;
  desc.StreamOutput.pBufferStrides = nullptr;
  desc.InputLayout.pInputElementDescs = nullptr;
  desc.CachedPSO = {};
  w.put(desc);
  for (auto code : {g.VS, g.PS, g.DS, g.HS, g.GS, stream.desc_as, stream.desc_ms})
    w.blob(code.pShaderBytecode, code.BytecodeLength);
  for (UINT i = 0; i < g.StreamOutput.NumEntries; i++) {
    auto entry = g.StreamOutput.pSODeclaration[i];
    w.text(entry.SemanticName);
    entry.SemanticName = nullptr;
    w.put(entry);
  }
  w.blob(g.StreamOutput.pBufferStrides, g.StreamOutput.NumStrides * sizeof(UINT));
  for (UINT i = 0; i < g.InputLayout.NumElements; i++) {
    auto element = g.InputLayout.pInputElementDescs[i];
    w.text(element.SemanticName);
    element.SemanticName = nullptr;
    w.put(element);
  }
  w.put(uint8_t(stream.depth_bounds));
  w.put(uint8_t(stream.depth_stencil2.has_value()));
  if (stream.depth_stencil2)
    w.put(*stream.depth_stencil2);
  return std::move(w.bytes);
}

// a recorded pipeline, made again: false when the record is not whole or not of this build's format
bool
Make(MTLD3D12Device *device, const std::string &bytes, const Sha1Digest *expected) {
  Reader r{bytes.data(), bytes.data() + bytes.size()};
  std::deque<std::string> keep;
  if (r.get<uint32_t>() != kFormat || !r.ok)
    return false;
  bool compute = r.get<uint8_t>();
  size_t signature_size = 0;
  auto signature_blob = r.blob(keep, &signature_size);
  if (!r.ok)
    return false;
  Com<ID3D12RootSignature> signature;
  if (signature_blob &&
      FAILED(device->CreateRootSignature(0, signature_blob, signature_size, __uuidof(ID3D12RootSignature),
                                         (void **)&signature)))
    return false;
  PipelineStateStream stream{};
  auto valid = [&] {
    if (!r.ok || r.at != r.end)
      return false;
    Sha1Digest key;
    return !expected || (SUCCEEDED(stream.Key(key)) && !(key != *expected));
  };
  auto code = [&](D3D12_SHADER_BYTECODE &into) {
    size_t size = 0;
    into.pShaderBytecode = r.blob(keep, &size);
    into.BytecodeLength = size;
  };
  if (compute) {
    stream.desc_cs = r.get<D3D12_COMPUTE_PIPELINE_STATE_DESC>();
    code(stream.desc_cs.CS);
    stream.desc_cs.pRootSignature = signature.ptr();
  } else {
    auto &g = stream.desc_graphics;
    g = r.get<D3D12_GRAPHICS_PIPELINE_STATE_DESC>();
    for (auto into : {&g.VS, &g.PS, &g.DS, &g.HS, &g.GS, &stream.desc_as, &stream.desc_ms})
      code(*into);
    std::vector<D3D12_SO_DECLARATION_ENTRY> outputs(g.StreamOutput.NumEntries);
    for (auto &entry : outputs) {
      auto name = r.blob(keep);
      entry = r.get<D3D12_SO_DECLARATION_ENTRY>();
      entry.SemanticName = name;
    }
    g.StreamOutput.pSODeclaration = outputs.data();
    size_t strides_size = 0;
    g.StreamOutput.pBufferStrides = (const UINT *)r.blob(keep, &strides_size);
    if (strides_size != g.StreamOutput.NumStrides * sizeof(UINT))
      return false;
    std::vector<D3D12_INPUT_ELEMENT_DESC> elements(g.InputLayout.NumElements);
    for (auto &element : elements) {
      auto name = r.blob(keep);
      element = r.get<D3D12_INPUT_ELEMENT_DESC>();
      element.SemanticName = name;
    }
    g.InputLayout.pInputElementDescs = elements.data();
    stream.depth_bounds = r.get<uint8_t>();
    if (r.get<uint8_t>())
      stream.depth_stencil2 = r.get<D3D12_DEPTH_STENCIL_DESC2>();
    g.pRootSignature = signature.ptr();
    if (!valid())
      return false;
    Com<ID3D12PipelineState> made;
    if (FAILED(stream.Create(device, __uuidof(ID3D12PipelineState), (void **)&made)) || !made)
      return false;
    // its Metal pipeline is compiled here, and goes to the archive
    return static_cast<MTLD3D12GraphicsPipelineState *>(made.ptr())->WaitForPrebuiltPipelines();
  }
  if (!valid())
    return false;
  Com<ID3D12PipelineState> made;
  if (FAILED(stream.Create(device, __uuidof(ID3D12PipelineState), (void **)&made)) || !made)
    return false;
  return static_cast<MTLD3D12ComputePipelineState *>(made.ptr())->WaitPipeline();
}

} // namespace

bool
Active() {
  return replaying;
}

void
Record(MTLD3D12Device *device, const PipelineStateStream &stream, ID3D12RootSignature *signature, const Sha1Digest &key) {
  if (replaying || !device->recorder)
    return;
  auto &recorder = *device->recorder;
  // Format 1 does not serialize view locations. Let a future version record those precisely.
  if (recorder.separate && stream.views.ViewInstanceCount)
    return;
  WMT::CacheWriter writer = recorder.writer;
  {
    std::lock_guard lock(recorder.mutex);
    if (!recorder.keys.insert(key).second)
      return;
  }
  auto bytes = Serialize(stream, static_cast<MTLD3D12RootSignature *>(signature));
  auto digest = Sha1HashState::compute(bytes.data(), bytes.size());
  bytes.append(reinterpret_cast<const char *>(digest.data), sizeof(digest));
  // the record before the list that names it, in the writer's order
  writer.set(RecordKey(key), WMT::MakeDispatchData(bytes.data(), bytes.size()));
  std::lock_guard lock(recorder.mutex);
  recorder.current.push_back(key);
  writer.set(PartKey(recorder.part),
             WMT::MakeDispatchData(recorder.current.data(), recorder.current.size() * sizeof(Sha1Digest)));
  if (recorder.current.size() >= kPart) {
    recorder.part++;
    recorder.current.clear();
  }
}

void
Prebuild(MTLD3D12Device *device) {
  auto &cache = ShaderCache::getInstance(WMTMetalVersion(device->GetMetalVersion()));
  auto air_reader = cache.getReader();
  if (!air_reader)
    return;
  // device creation holds the singleton lock. devices sharing the same store append to one list
  // for its lifetime, loaded before the first device is published
  static std::unordered_map<ShaderCache *, Recorder> recorders;
  auto [entry, first] = recorders.try_emplace(&cache);
  auto &recorder = entry->second;
  // Seed before choosing the replay index or creating a pipeline. Only the versioned AIR store contains these
  // implementation flags, even when raw D3D12 recipes survive a converter upgrade.
  {
    std::lock_guard lock(recorder.mutex);
    if (first) {
      uint32_t known;
      if (auto stored = air_reader.get(SamplersKey()); stored && stored.getBytes(nullptr, 0) == sizeof(known) &&
          stored.getBytes(&known, sizeof(known)) == sizeof(known))
        recorder.sampler_emulations = known & MTLD3D12Device::kRecordedSamplers;
    }
    device->sampler_emulations |= recorder.sampler_emulations;
  }
  if (!first) {
    if (recorder.writer)
      device->recorder = &recorder;
    return;
  }
  // Raw D3D12 descriptions are independent of AIR and Metal compiler versions. Keep them in a
  // separate file scoped to this executable and native descriptor layout. Bump kFormat for changes
  // to serialization or the D3D12 key. Converted functions, shard markers and replay indices stay
  // in the converter's own versioned cache. Never import an unscoped application's records here.
  WMT::Reference<WMT::CacheReader> reader = air_reader;
  WMT::Reference<WMT::CacheWriter> record_writer = cache.getWriter();
  const bool separate = env::getEnvVar("MULLION_D3D12_RECIPE_CACHE") == "1";
  if (separate) {
    auto exe = env::getExePath();
    auto directory = ShaderCacheDirectory();
    if (exe.empty() || directory.empty())
      return;
    Sha1HashState id;
    id.update(exe.data(), exe.size());
    const uint32_t layout[] = {
        sizeof(void *), sizeof(D3D12_COMPUTE_PIPELINE_STATE_DESC), sizeof(D3D12_GRAPHICS_PIPELINE_STATE_DESC),
        sizeof(D3D12_INPUT_ELEMENT_DESC), sizeof(D3D12_SO_DECLARATION_ENTRY), sizeof(D3D12_DEPTH_STENCIL_DESC2)
    };
    id.update(layout, sizeof(layout));
    auto path = directory + "recipes_" + id.final().string() + ".db";
    record_writer = WMT::CacheWriter::alloc_init(path.c_str(), kFormat);
    reader = WMT::CacheReader::alloc_init(path.c_str(), kFormat);
    if (!reader || !record_writer) {
      WARN("pipeline replay: could not open the executable's D3D12 recipe cache");
      return;
    }
    recorder.separate = true;
  }
  auto keys = std::make_shared<std::vector<Sha1Digest>>();
  Sha1Digest part[kPart];
  size_t count = kPart;
  while (auto stored = reader.get(PartKey(recorder.part))) {
    auto size = stored.getBytes(part, sizeof(part));
    if (!size || size > sizeof(part) || size % sizeof(Sha1Digest)) {
      WARN("pipeline replay: invalid list part ", recorder.part, " of ", size, " bytes, leaving the store alone");
      return;
    }
    count = size / sizeof(Sha1Digest);
    keys->insert(keys->end(), part, part + count);
    recorder.part++;
  }
  if (count < kPart) {
    recorder.part--;
    recorder.current.assign(part, part + count);
  }
  recorder.writer = std::move(record_writer);
  if (recorder.writer)
    device->recorder = &recorder;
  if (keys->empty())
    return;
  recorder.keys.reserve(keys->size());
  recorder.keys.insert(keys->begin(), keys->end());
  // half of the CPUs (capped at 8), at utility QoS so Apple Silicon can use P-cores when idle without
  // starving render threads. MULLION_PIPELINE_REPLAY_THREADS overrides the count (0 disables replay)
  int hw = std::max<int>(1, mullion::thread::hardware_concurrency());
  int threads = std::clamp<int>(hw / 2, 1, 8);
  if (auto env_threads = env::getEnvVar("MULLION_PIPELINE_REPLAY_THREADS"); !env_threads.empty()) {
    int parsed = std::atoi(env_threads.c_str());
    if (parsed == 0 && env_threads == "0")
      return;
    if (parsed > 0)
      threads = std::clamp<int>(parsed, 1, hw);
  }
  WARN("pipeline replay: checking ", keys->size(), " recorded pipelines on ", threads, " threads");
  Com<MTLD3D12Device> held = device;
  auto writer = cache.getWriter();
  auto metal_version = WMTMetalVersion(device->GetMetalVersion());
  mullion::thread([=]() mutable {
    SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL);
    qos::Compile();
    replaying = true;
    auto start = std::chrono::steady_clock::now();
    size_t reopened;
    {
      std::shared_lock lock(held->archive_lock);
      // the last shard is the new writer, even after losing every file from an earlier run
      auto archives = held->PipelineArchives();
      reopened = archives.empty() ? 0 : archives.size() - 1;
    }
    auto t_archives = std::chrono::steady_clock::now();

    uint32_t unused = held->UnusedSamplerEmulations();
    Sha1Digest index_key = IndexKey(held.ptr(), unused);
    if (separate) {
      // IndexEntry is positional. A rebuilt list, or a different executable sharing the AIR directory,
      // must never inherit a shard hint by position from an unrelated recipe.
      Sha1HashState scoped;
      scoped.update(index_key);
      scoped.update(keys->data(), keys->size() * sizeof(Sha1Digest));
      index_key = scoped.final();
    }
    auto index = std::make_shared<std::vector<IndexEntry>>(LoadIndex(air_reader, index_key, keys->size()));
    auto pending = std::make_shared<std::vector<size_t>>();
    auto index_dirty = std::make_shared<std::atomic<bool>>(false);

    std::vector<std::pair<Sha1Digest, uint16_t>> to_seed;
    to_seed.reserve(keys->size());
    for (size_t i = 0; i < keys->size(); i++) {
      auto &e = (*index)[i];
      if (reopened && (e.shard == kShardLegacy || e.shard < reopened)) {
        uint16_t shard = (e.shard == kShardLegacy) ? UINT16_MAX : e.shard;
        const Sha1Digest &k = (*keys)[i];
        Sha1Digest effective = (e.flags & kIndexFlagSamplerVariant) ? SamplerVariantKey(k, unused) : k;
        to_seed.emplace_back(held->MakeArchiveKey(effective), shard);
      } else {
        if (e.shard != kShardUnknown) {
          e = IndexEntry{kShardUnknown, 0, 0};
          index_dirty->store(true, std::memory_order_relaxed);
        }
        pending->push_back(i);
      }
    }
    if (!to_seed.empty())
      ShaderCache::getInstance(metal_version).seedArchived(to_seed);
    auto t_index = std::chrono::steady_clock::now();
    DEBUG("pipeline replay: reopened=", reopened, " archives_ms=",
          std::chrono::duration_cast<std::chrono::milliseconds>(t_archives - start).count(),
          " index_ms=", std::chrono::duration_cast<std::chrono::milliseconds>(t_index - t_archives).count(),
          " indexed=", to_seed.size(), " pending=", pending->size());

    if (pending->empty()) {
      WARN(
          "pipeline replay: made 0 pipelines, 0 failed, ", keys->size(), " already marked, in ",
          std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - start).count(),
          " ms"
      );
      return;
    }

    int worker_count = std::min<int>(threads, int(pending->size()));
    auto next = std::make_shared<std::atomic<size_t>>(0);
    auto made = std::make_shared<std::atomic<size_t>>(0), failed = std::make_shared<std::atomic<size_t>>(0);
    auto running = std::make_shared<std::atomic<int>>(worker_count);
    auto prefer_variant = std::make_shared<std::atomic<bool>>(unused != 0);

    auto run_worker = [=]() mutable {
      SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL);
      qos::Compile();
      replaying = true;
      auto is_present = [reopened](std::optional<uint16_t> shard) {
        return shard && (*shard == UINT16_MAX || *shard < reopened);
      };
      for (size_t p; (p = next->fetch_add(1, std::memory_order_relaxed)) < pending->size();) {
        size_t at = (*pending)[p];
        auto &key = (*keys)[at];
        // a marker saves replay work only. the first draw still asks Metal and compiles on a miss
        if (reopened) {
          bool try_variant_first = unused && prefer_variant->load(std::memory_order_relaxed);
          std::optional<uint16_t> shard;
          bool matched_variant = false;
          if (try_variant_first) {
            shard = held->ArchivedShard(SamplerVariantKey(key, unused));
            if (is_present(shard)) {
              matched_variant = true;
            } else {
              shard = held->ArchivedShard(key);
              if (is_present(shard))
                prefer_variant->store(false, std::memory_order_relaxed);
            }
          } else {
            shard = held->ArchivedShard(key);
            if (!is_present(shard) && unused) {
              shard = held->ArchivedShard(SamplerVariantKey(key, unused));
              if (is_present(shard)) {
                matched_variant = true;
                prefer_variant->store(true, std::memory_order_relaxed);
              }
            }
          }
          if (is_present(shard)) {
            uint16_t stored_shard = (*shard == UINT16_MAX) ? kShardLegacy : *shard;
            (*index)[at] = IndexEntry{stored_shard, matched_variant ? kIndexFlagSamplerVariant : uint8_t(0), 0};
            index_dirty->store(true, std::memory_order_relaxed);
            continue;
          }
        }
        held->WaitForArchiveBackpressure(kReplayMaxPendingArchive);
        auto stored = reader.get(RecordKey(key));
        bool ok = false;
        if (stored) {
          std::string bytes(stored.getBytes(nullptr, 0), '\0');
          stored.getBytes(bytes.data(), bytes.size());
          if (bytes.size() > sizeof(Sha1Digest)) {
            size_t body = bytes.size() - sizeof(Sha1Digest);
            if (!memcmp(Sha1HashState::compute(bytes.data(), body).data, bytes.data() + body, sizeof(Sha1Digest))) {
              bytes.resize(body);
              ok = Make(held.ptr(), bytes, separate ? &key : nullptr);
            }
          }
        }
        (ok ? made : failed)->fetch_add(1, std::memory_order_relaxed);
      }
      if (running->fetch_sub(1) == 1) {
        if (index_dirty->load(std::memory_order_acquire))
          SaveIndex(writer, index_key, *index);
        WARN(
            "pipeline replay: made ", made->load(), " pipelines, ", failed->load(), " failed, ",
            keys->size() - made->load() - failed->load(), " already marked, in ",
            std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - start).count(),
            " ms"
        );
      }
    };

    for (int i = 1; i < worker_count; i++)
      mullion::thread(run_worker).detach();
    run_worker();
  }).detach();
}

} // namespace mullion::replay

void
mullion::MTLD3D12Device::RecordSamplerEmulations(unsigned emulations) {
  auto writer = ShaderCache::getInstance(WMTMetalVersion(GetMetalVersion())).getWriter();
  if (!writer)
    return;
  std::lock_guard lock(recorder->mutex);
  auto &known = recorder->sampler_emulations;
  if (!(emulations & ~known))
    return;
  known |= emulations;
  writer.set(replay::SamplersKey(), WMT::MakeDispatchData(&known, sizeof(known)));
}
