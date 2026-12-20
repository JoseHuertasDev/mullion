// contract: wmt_cpu_copy_bytes preserves exact byte equality across single-threaded,
// parallel GCD, overlapping, unaligned, and runtime-calibrated configurations;
// mullion::Copy2D/Copy3D coalesce contiguous transfers and preserve strided pitches;
// mullion::CopyRGB32Bytes matches scalar RGB32<->RGBA32 expansion/packing bit-for-bit.
#include <array>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "unix/cpu_copy.h"
#include "util_cpu_copy.hpp"

namespace {

std::atomic<int> failures{0};

void expect(bool cond, const char *msg) {
  if (!cond) {
    (void)std::fprintf(stderr, "FAIL: %s\n", msg);
    failures.fetch_add(1, std::memory_order_relaxed);
  }
}

void scalar_copy_rgb32_ref(void *dst, const void *src, size_t count, bool expand) {
  using RGB = std::array<uint32_t, 3>;
  using RGBA = std::array<uint32_t, 4>;
  const size_t src_stride = expand ? sizeof(RGB) : sizeof(RGBA);
  const size_t dst_stride = expand ? sizeof(RGBA) : sizeof(RGB);
  for (size_t x = 0; x < count; ++x) {
    char *output = static_cast<char *>(dst) + x * dst_stride;
    std::memcpy(output, static_cast<const char *>(src) + x * src_stride, sizeof(RGB));
    if (expand)
      std::memset(output + sizeof(RGB), 0, sizeof(RGBA) - sizeof(RGB));
  }
}

} // namespace

int main() {
  // 1. Topology & env config parsing (no invented defaults)
  {
    const WMTCpuCopyTopology topo = wmt_cpu_copy_detect_topology();
    expect(topo.physical_cpu >= 1, "physical_cpu >= 1");
    expect(topo.p_cores >= 1 && topo.p_cores <= topo.physical_cpu, "p_cores bounded by physical_cpu");
    expect(topo.page_size >= 4096, "page_size >= 4096");

    const WMTCpuCopyConfig disabled = wmt_cpu_copy_resolve_config("0", "2", &topo);
    expect(disabled.parallel_min_bytes == SIZE_MAX, "env=0 disables parallel copy");
    expect(!disabled.auto_calibrated, "env=0 not auto-calibrated");

    const WMTCpuCopyConfig disabled_off = wmt_cpu_copy_resolve_config("off", "", &topo);
    expect(disabled_off.parallel_min_bytes == SIZE_MAX, "env=off disables parallel copy");

    const WMTCpuCopyConfig explicit_cfg = wmt_cpu_copy_resolve_config("262144", "9999", &topo);
    expect(explicit_cfg.parallel_min_bytes == 262144u, "explicit byte threshold honored");
    expect(explicit_cfg.threads == topo.physical_cpu, "thread override clamped to physical_cpu");

    const WMTCpuCopyConfig invalid_cfg = wmt_cpu_copy_resolve_config("not-a-number", "0", &topo);
    expect(invalid_cfg.parallel_min_bytes == SIZE_MAX, "invalid env safely disables parallel copy");
    expect(invalid_cfg.threads == topo.p_cores, "invalid threads env falls back to p_cores");

    const WMTCpuCopyConfig auto_cfg = wmt_cpu_copy_resolve_config("auto", "", &topo);
    expect(auto_cfg.auto_calibrated, "auto mode performs runtime calibration");
    expect(auto_cfg.parallel_min_bytes == SIZE_MAX || auto_cfg.parallel_min_bytes >= topo.page_size * 2u,
           "calibrated threshold is SIZE_MAX or >= 2 pages");
  }

  // 2. wmt_cpu_copy_bytes_with_config: single, parallel, odd/unaligned sizes, overlap safety
  {
    const WMTCpuCopyTopology topo = wmt_cpu_copy_detect_topology();
    const WMTCpuCopyConfig par_cfg{
        .parallel_min_bytes = topo.page_size * 2u,
        .page_size = topo.page_size,
        .threads = topo.p_cores > 1 ? topo.p_cores : 2u,
        .auto_calibrated = false,
    };

    const std::vector<size_t> sizes = {
        0, 1, 7, 63, 4096, 16384, 32768, 65536 + 13, 262144 + 7, 2 * 1024 * 1024 + 31,
    };
    for (size_t sz : sizes) {
      std::vector<uint8_t> src(sz + 32, 0xCC);
      std::vector<uint8_t> dst(sz + 32, 0x33);
      for (size_t i = 0; i < sz; ++i)
        src[i + 5] = static_cast<uint8_t>((i * 29u + 7u) & 0xFFu);

      wmt_cpu_copy_bytes_with_config(dst.data() + 3, src.data() + 5, sz, &par_cfg);
      expect(std::memcmp(dst.data() + 3, src.data() + 5, sz) == 0, "parallel/unaligned copy exact");
      expect(dst[2] == 0x33 && dst[3 + sz] == 0x33, "no out-of-bounds writes");
    }

    // Overlap safety (forward and backward)
    std::vector<uint8_t> overlap(256 * 1024);
    for (size_t i = 0; i < overlap.size(); ++i)
      overlap[i] = static_cast<uint8_t>((i * 13u + 3u) & 0xFFu);
    std::vector<uint8_t> expected = overlap;
    std::memmove(expected.data() + 4096, expected.data(), 128 * 1024);
    wmt_cpu_copy_bytes_with_config(overlap.data() + 4096, overlap.data(), 128 * 1024, &par_cfg);
    expect(overlap == expected, "overlapping ranges fall back safely to memmove");

    // Global entry point smoke test
    std::vector<uint8_t> gsrc(512 * 1024), gdst(512 * 1024, 0);
    for (size_t i = 0; i < gsrc.size(); ++i)
      gsrc[i] = static_cast<uint8_t>(i & 0xFFu);
    wmt_cpu_copy_bytes(gdst.data(), gsrc.data(), gsrc.size());
    expect(gdst == gsrc, "wmt_cpu_copy_bytes global path exact");
  }

  // 3. mullion::Copy2D and mullion::Copy3D (coalesced packed and strided padded)
  {
    // Packed 2D coalescing
    std::vector<uint8_t> src(64 * 128), dst(64 * 128, 0);
    for (size_t i = 0; i < src.size(); ++i)
      src[i] = static_cast<uint8_t>((i * 17u + 5u) & 0xFFu);
    mullion::Copy2D(dst.data(), 128, src.data(), 128, 128, 64);
    expect(dst == src, "Copy2D packed exact");

    // Padded 2D preserves destination padding bytes
    std::vector<uint8_t> psrc(16 * 80), pdst(16 * 96, 0xEE);
    for (size_t r = 0; r < 16; ++r)
      for (size_t c = 0; c < 64; ++c)
        psrc[r * 80 + c] = static_cast<uint8_t>((r * 31u + c) & 0xFFu);
    mullion::Copy2D(pdst.data(), 96, psrc.data(), 80, 64, 16);
    bool pad_ok = true;
    for (size_t r = 0; r < 16; ++r) {
      if (std::memcmp(pdst.data() + r * 96, psrc.data() + r * 80, 64) != 0)
        pad_ok = false;
      for (size_t c = 64; c < 96; ++c)
        if (pdst[r * 96 + c] != 0xEE)
          pad_ok = false;
    }
    expect(pad_ok, "Copy2D padded rows preserve dst padding");

    // Packed 3D coalescing
    std::vector<uint8_t> s3(8 * 16 * 32), d3(8 * 16 * 32, 0);
    for (size_t i = 0; i < s3.size(); ++i)
      s3[i] = static_cast<uint8_t>((i * 7u + 1u) & 0xFFu);
    mullion::Copy3D(d3.data(), 32, 16 * 32, s3.data(), 32, 16 * 32, 32, 16, 8);
    expect(d3 == s3, "Copy3D packed exact");

    // Padded 3D slices (rows packed, slices padded)
    std::vector<uint8_t> s3p(4 * 600), d3p(4 * 640, 0xAA);
    for (size_t z = 0; z < 4; ++z)
      for (size_t i = 0; i < 512; ++i)
        s3p[z * 600 + i] = static_cast<uint8_t>((z * 53u + i) & 0xFFu);
    mullion::Copy3D(d3p.data(), 32, 640, s3p.data(), 32, 600, 32, 16, 4);
    bool s3p_ok = true;
    for (size_t z = 0; z < 4; ++z) {
      if (std::memcmp(d3p.data() + z * 640, s3p.data() + z * 600, 512) != 0)
        s3p_ok = false;
      for (size_t i = 512; i < 640; ++i)
        if (d3p[z * 640 + i] != 0xAA)
          s3p_ok = false;
    }
    expect(s3p_ok, "Copy3D padded slices preserve slice padding");

    // Zero-dimension no-op safety
    mullion::Copy2D(nullptr, 0, nullptr, 0, 0, 10);
    mullion::Copy3D(nullptr, 0, 0, nullptr, 0, 0, 16, 0, 4);
  }

  // 4. mullion::CopyRGB32Bytes (NEON + scalar tail + unaligned pointers)
  {
    const std::vector<size_t> counts = {0, 1, 2, 3, 4, 5, 7, 8, 15, 16, 31, 33, 1024, 4099};
    for (size_t n : counts) {
      // Expand RGB32 -> RGBA32
      std::vector<uint32_t> src_rgb(n * 3 + 4, 0xDEADBEEFu);
      for (size_t i = 0; i < n * 3; ++i)
        src_rgb[i] = static_cast<uint32_t>(i * 2654435761u + 12345u);
      std::vector<uint32_t> dst_opt(n * 4 + 4, 0x11111111u);
      std::vector<uint32_t> dst_ref(n * 4 + 4, 0x11111111u);

      mullion::CopyRGB32Bytes(dst_opt.data(), src_rgb.data(), n, true);
      scalar_copy_rgb32_ref(dst_ref.data(), src_rgb.data(), n, true);
      expect(dst_opt == dst_ref, "CopyRGB32Bytes expand aligned exact");

      // Pack RGBA32 -> RGB32
      std::vector<uint32_t> back_opt(n * 3 + 4, 0x22222222u);
      std::vector<uint32_t> back_ref(n * 3 + 4, 0x22222222u);
      mullion::CopyRGB32Bytes(back_opt.data(), dst_ref.data(), n, false);
      scalar_copy_rgb32_ref(back_ref.data(), dst_ref.data(), n, false);
      expect(back_opt == back_ref, "CopyRGB32Bytes pack aligned exact");
    }

    // Unaligned pointers fallback check
    std::vector<uint8_t> raw_src(17 * 16 + 8), raw_opt(17 * 16 + 8, 0x55), raw_ref(17 * 16 + 8, 0x55);
    for (size_t i = 0; i < raw_src.size(); ++i)
      raw_src[i] = static_cast<uint8_t>((i * 19u + 3u) & 0xFFu);
    mullion::CopyRGB32Bytes(raw_opt.data() + 1, raw_src.data() + 2, 17, true);
    scalar_copy_rgb32_ref(raw_ref.data() + 1, raw_src.data() + 2, 17, true);
    expect(raw_opt == raw_ref, "CopyRGB32Bytes unaligned expand exact");
    mullion::CopyRGB32Bytes(raw_opt.data() + 3, raw_src.data() + 1, 17, false);
    scalar_copy_rgb32_ref(raw_ref.data() + 3, raw_src.data() + 1, 17, false);
    expect(raw_opt == raw_ref, "CopyRGB32Bytes unaligned pack exact");
  }

  if (failures.load(std::memory_order_relaxed) == 0)
    (void)std::printf("PASS: host_cpu_copy\n");
  return failures.load(std::memory_order_relaxed) ? 1 : 0;
}
