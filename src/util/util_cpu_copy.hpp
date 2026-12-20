/*
 * Copyright 2026 BlackWine contributors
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

#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>

#if defined(__aarch64__) || defined(_M_ARM64)
#include <arm_neon.h>
#endif

namespace mullion {

inline void
Copy2D(
    void *dst, size_t dst_row_pitch, const void *src, size_t src_row_pitch, size_t row_bytes, size_t row_count
) noexcept {
  if (row_bytes == 0 || row_count == 0)
    return;

  if (row_count == 1 || (row_bytes == src_row_pitch && row_bytes == dst_row_pitch)) {
    std::memcpy(dst, src, row_bytes * row_count);
    return;
  }

  auto *dst_bytes = static_cast<char *>(dst);
  const auto *src_bytes = static_cast<const char *>(src);
  for (size_t row = 0; row < row_count; ++row)
    std::memcpy(dst_bytes + row * dst_row_pitch, src_bytes + row * src_row_pitch, row_bytes);
}

inline void
Copy3D(
    void *dst, size_t dst_row_pitch, size_t dst_slice_pitch, const void *src, size_t src_row_pitch,
    size_t src_slice_pitch, size_t row_bytes, size_t row_count, size_t slice_count
) noexcept {
  if (row_bytes == 0 || row_count == 0 || slice_count == 0)
    return;

  const size_t slice_bytes = row_bytes * row_count;
  if (row_bytes == src_row_pitch && row_bytes == dst_row_pitch &&
      (slice_count == 1 || (slice_bytes == src_slice_pitch && slice_bytes == dst_slice_pitch))) {
    std::memcpy(dst, src, slice_bytes * slice_count);
    return;
  }

  auto *dst_bytes = static_cast<char *>(dst);
  const auto *src_bytes = static_cast<const char *>(src);
  for (size_t slice = 0; slice < slice_count; ++slice) {
    Copy2D(
        dst_bytes + slice * dst_slice_pitch, dst_row_pitch, src_bytes + slice * src_slice_pitch, src_row_pitch,
        row_bytes, row_count
    );
  }
}

inline void
CopyRGB32Bytes(void *dst, const void *src, size_t count, bool expand) noexcept {
  if (count == 0)
    return;

  constexpr size_t kRgbBytes = 3u * sizeof(uint32_t);
  constexpr size_t kRgbaBytes = 4u * sizeof(uint32_t);
  size_t x = 0;

#if defined(__aarch64__) || defined(_M_ARM64)
  if (((reinterpret_cast<std::uintptr_t>(dst) | reinterpret_cast<std::uintptr_t>(src)) & (alignof(uint32_t) - 1u)) == 0) {
    auto *d = static_cast<uint32_t *>(dst);
    const auto *s = static_cast<const uint32_t *>(src);
    if (expand) {
      const uint32x4_t zero = vdupq_n_u32(0);
      for (; x + 4u <= count; x += 4u) {
        const uint32x4x3_t rgb = vld3q_u32(s + x * 3u);
        const uint32x4x4_t rgba = {{rgb.val[0], rgb.val[1], rgb.val[2], zero}};
        vst4q_u32(d + x * 4u, rgba);
      }
    } else {
      for (; x + 4u <= count; x += 4u) {
        const uint32x4x4_t rgba = vld4q_u32(s + x * 4u);
        const uint32x4x3_t rgb = {{rgba.val[0], rgba.val[1], rgba.val[2]}};
        vst3q_u32(d + x * 3u, rgb);
      }
    }
  }
#endif

  const size_t src_stride = expand ? kRgbBytes : kRgbaBytes;
  const size_t dst_stride = expand ? kRgbaBytes : kRgbBytes;
  auto *dst_bytes = static_cast<char *>(dst);
  const auto *src_bytes = static_cast<const char *>(src);
  for (; x < count; ++x) {
    char *output = dst_bytes + x * dst_stride;
    std::memcpy(output, src_bytes + x * src_stride, kRgbBytes);
    if (expand)
      std::memset(output + kRgbBytes, 0, kRgbaBytes - kRgbBytes);
  }
}

} // namespace mullion
