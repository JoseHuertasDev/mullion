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

#ifndef WINEMETAL_UNIX_CPU_COPY_H
#define WINEMETAL_UNIX_CPU_COPY_H

#include <dispatch/dispatch.h>
#include <limits.h>
#include <mach/mach_time.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <sys/sysctl.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct WMTCpuCopyTopology {
  unsigned physical_cpu;
  unsigned p_cores;
  size_t page_size;
  size_t l1d_bytes;
  size_t l2_bytes;
} WMTCpuCopyTopology;

typedef struct WMTCpuCopyConfig {
  size_t parallel_min_bytes;
  size_t page_size;
  unsigned threads;
  bool auto_calibrated;
} WMTCpuCopyConfig;

static inline uint64_t
wmt_cpu_copy_sysctl_u64(const char *name) {
  uint64_t val = 0;
  size_t len = sizeof(val);
  if (sysctlbyname(name, &val, &len, NULL, 0) == 0) {
    if (len == sizeof(uint32_t)) {
      uint32_t v32 = 0;
      memcpy(&v32, &val, sizeof(v32));
      return v32;
    }
    return val;
  }
  uint32_t v32 = 0;
  len = sizeof(v32);
  if (sysctlbyname(name, &v32, &len, NULL, 0) == 0)
    return v32;
  return 0;
}

static inline WMTCpuCopyTopology
wmt_cpu_copy_detect_topology(void) {
  WMTCpuCopyTopology t;
  memset(&t, 0, sizeof(t));
  uint64_t phys = wmt_cpu_copy_sysctl_u64("hw.physicalcpu");
  if (!phys)
    phys = wmt_cpu_copy_sysctl_u64("hw.ncpu");
  uint64_t pcores = wmt_cpu_copy_sysctl_u64("hw.perflevel0.physicalcpu");
  uint64_t page = wmt_cpu_copy_sysctl_u64("hw.pagesize");
  uint64_t l1d = wmt_cpu_copy_sysctl_u64("hw.perflevel0.l1dcachesize");
  if (!l1d)
    l1d = wmt_cpu_copy_sysctl_u64("hw.l1dcachesize");
  uint64_t l2 = wmt_cpu_copy_sysctl_u64("hw.perflevel0.l2cachesize");
  if (!l2)
    l2 = wmt_cpu_copy_sysctl_u64("hw.l2cachesize");

  t.physical_cpu = phys > 0 ? (unsigned)phys : 1u;
  t.p_cores = (pcores > 0 && pcores <= t.physical_cpu) ? (unsigned)pcores : t.physical_cpu;
  t.page_size = page >= 4096u ? (size_t)page : 4096u;
  t.l1d_bytes = (size_t)l1d;
  t.l2_bytes = (size_t)l2;
  return t;
}

static inline size_t
wmt_cpu_copy_align_up(size_t value, size_t alignment) {
  if (alignment <= 1)
    return value;
  size_t rem = value % alignment;
  return rem == 0 ? value : value + (alignment - rem);
}

static inline void
wmt_cpu_copy_parallel_chunks(void *dst, const void *src, size_t length, size_t page_size, unsigned threads) {
  size_t align = page_size >= 4096u ? page_size : 4096u;
  size_t raw_chunk = (length + threads - 1) / threads;
  size_t chunk = wmt_cpu_copy_align_up(raw_chunk, align);
  size_t blocks = (length + chunk - 1) / chunk;
  if (blocks <= 1) {
    memcpy(dst, src, length);
    return;
  }
  uint8_t *d = (uint8_t *)dst;
  const uint8_t *s = (const uint8_t *)src;
  dispatch_queue_t q = dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0);
  dispatch_apply(blocks, q, ^(size_t idx) {
    size_t off = idx * chunk;
    size_t remain = length - off;
    size_t len = remain < chunk ? remain : chunk;
    memcpy(d + off, s + off, len);
  });
}

static inline uint64_t
wmt_cpu_copy_median3(uint64_t a, uint64_t b, uint64_t c) {
  if (a > b) {
    uint64_t tmp = a;
    a = b;
    b = tmp;
  }
  if (b > c) {
    uint64_t tmp = b;
    b = c;
    c = tmp;
  }
  if (a > b) {
    uint64_t tmp = a;
    a = b;
    b = tmp;
  }
  return b;
}

/*
 * Empirically measure single-threaded memcpy vs page-aligned GCD dispatch_apply
 * on hardware-derived cache sizes (L1d/L2) rather than inventing a static threshold.
 * Returns SIZE_MAX when parallel copy does not outperform memcpy on this SoC/load.
 */
static inline size_t
wmt_cpu_copy_calibrate_threshold(const WMTCpuCopyTopology *topo, unsigned threads) {
  if (!topo || threads <= 1)
    return SIZE_MAX;

  size_t page = topo->page_size >= 4096u ? topo->page_size : 4096u;
  size_t probes[3];
  size_t n_probes = 0;

  size_t p0 = topo->l1d_bytes > 0 ? wmt_cpu_copy_align_up(topo->l1d_bytes * 2u, page) : (page * 16u);
  size_t p1 = topo->l2_bytes > 0 ? wmt_cpu_copy_align_up(topo->l2_bytes / 4u, page) : (p0 * 4u);
  size_t p2 = topo->l2_bytes > 0 ? wmt_cpu_copy_align_up(topo->l2_bytes, page) : (p1 * 4u);

  if (p0 < page * 2u)
    p0 = page * 2u;
  if (p1 <= p0)
    p1 = wmt_cpu_copy_align_up(p0 * 4u, page);
  if (p2 <= p1)
    p2 = wmt_cpu_copy_align_up(p1 * 4u, page);

  probes[n_probes++] = p0;
  probes[n_probes++] = p1;
  probes[n_probes++] = p2;

  void *src = NULL;
  void *dst = NULL;
  if (posix_memalign(&src, page, p2) != 0 || posix_memalign(&dst, page, p2) != 0) {
    free(src);
    free(dst);
    return SIZE_MAX;
  }
  memset(src, 0x5A, p2);
  memset(dst, 0x00, p2);

  bool parallel_wins[3] = {false, false, false};
  for (size_t i = 0; i < n_probes; ++i) {
    size_t sz = probes[i];
    // Warmup both paths once
    memcpy(dst, src, sz);
    wmt_cpu_copy_parallel_chunks(dst, src, sz, page, threads);

    uint64_t t_single[3];
    uint64_t t_par[3];
    for (int r = 0; r < 3; ++r) {
      uint64_t t0 = mach_absolute_time();
      memcpy(dst, src, sz);
      uint64_t t1 = mach_absolute_time();
      t_single[r] = t1 - t0;

      t0 = mach_absolute_time();
      wmt_cpu_copy_parallel_chunks(dst, src, sz, page, threads);
      t1 = mach_absolute_time();
      t_par[r] = t1 - t0;
    }

    uint64_t med_single = wmt_cpu_copy_median3(t_single[0], t_single[1], t_single[2]);
    uint64_t med_par = wmt_cpu_copy_median3(t_par[0], t_par[1], t_par[2]);
    parallel_wins[i] = (med_par > 0 && med_par < med_single);
  }

  free(src);
  free(dst);

  // Sustained crossover: smallest probed size where parallel wins and stays faster for larger probes.
  for (size_t i = 0; i < n_probes; ++i) {
    bool all_win = true;
    for (size_t j = i; j < n_probes; ++j) {
      if (!parallel_wins[j]) {
        all_win = false;
        break;
      }
    }
    if (all_win)
      return probes[i];
  }
  return SIZE_MAX;
}

static inline unsigned
wmt_cpu_copy_parse_threads(const char *threads_env, const WMTCpuCopyTopology *topo) {
  unsigned max_t = topo && topo->physical_cpu > 0 ? topo->physical_cpu : 1u;
  unsigned def_t = topo && topo->p_cores > 0 ? topo->p_cores : max_t;
  if (!threads_env || threads_env[0] == '\0')
    return def_t;
  char *end = NULL;
  unsigned long parsed = strtoul(threads_env, &end, 10);
  if (end == threads_env || *end != '\0' || parsed == 0)
    return def_t;
  if (parsed > max_t)
    return max_t;
  return (unsigned)parsed;
}

static inline WMTCpuCopyConfig
wmt_cpu_copy_resolve_config(const char *min_bytes_env, const char *threads_env, const WMTCpuCopyTopology *topo) {
  WMTCpuCopyConfig cfg;
  cfg.page_size = (topo && topo->page_size >= 4096u) ? topo->page_size : 4096u;
  cfg.threads = wmt_cpu_copy_parse_threads(threads_env, topo);
  cfg.auto_calibrated = false;
  cfg.parallel_min_bytes = SIZE_MAX;

  if (!min_bytes_env || min_bytes_env[0] == '\0' || strcmp(min_bytes_env, "auto") == 0) {
    cfg.auto_calibrated = true;
    cfg.parallel_min_bytes = wmt_cpu_copy_calibrate_threshold(topo, cfg.threads);
    return cfg;
  }
  if (strcmp(min_bytes_env, "0") == 0 || strcmp(min_bytes_env, "off") == 0 || strcmp(min_bytes_env, "false") == 0) {
    cfg.parallel_min_bytes = SIZE_MAX;
    return cfg;
  }

  char *end = NULL;
  unsigned long long parsed = strtoull(min_bytes_env, &end, 10);
  if (end != min_bytes_env && *end == '\0' && parsed > 0)
    cfg.parallel_min_bytes = (size_t)parsed;
  return cfg;
}

static inline void
wmt_cpu_copy_bytes_with_config(void *dst, const void *src, size_t length, const WMTCpuCopyConfig *cfg) {
  if (!length || dst == src)
    return;

  uintptr_t d_addr = (uintptr_t)dst;
  uintptr_t s_addr = (uintptr_t)src;
  if ((d_addr < s_addr && d_addr + length > s_addr) || (s_addr < d_addr && s_addr + length > d_addr)) {
    memmove(dst, src, length);
    return;
  }

  size_t page = (cfg && cfg->page_size >= 4096u) ? cfg->page_size : 4096u;
  if (!cfg || cfg->threads <= 1u || length < cfg->parallel_min_bytes || length < page * 2u) {
    memcpy(dst, src, length);
    return;
  }

  wmt_cpu_copy_parallel_chunks(dst, src, length, page, cfg->threads);
}

typedef struct WMTCpuCopyGlobalState {
  WMTCpuCopyTopology topo;
  WMTCpuCopyConfig cfg;
  size_t lazy_probe_trigger;
  int needs_auto_probe;
} WMTCpuCopyGlobalState;

static inline WMTCpuCopyGlobalState *
wmt_cpu_copy_global_state(void) {
  static WMTCpuCopyGlobalState state;
  static dispatch_once_t init_once;
  dispatch_once(&init_once, ^{
    state.topo = wmt_cpu_copy_detect_topology();
    const char *min_env = getenv("MULLION_CPU_COPY_PARALLEL_MIN_BYTES");
    const char *thr_env = getenv("MULLION_CPU_COPY_THREADS");
    state.cfg.page_size = state.topo.page_size;
    state.cfg.threads = wmt_cpu_copy_parse_threads(thr_env, &state.topo);
    state.cfg.parallel_min_bytes = SIZE_MAX;
    state.cfg.auto_calibrated = false;

    size_t l1_trigger = state.topo.l1d_bytes > 0
                            ? wmt_cpu_copy_align_up(state.topo.l1d_bytes * 2u, state.topo.page_size)
                            : state.topo.page_size * 16u;
    state.lazy_probe_trigger = l1_trigger > state.topo.page_size * 2u ? l1_trigger : state.topo.page_size * 2u;

    if (!min_env || min_env[0] == '\0' || strcmp(min_env, "auto") == 0) {
      __atomic_store_n(&state.needs_auto_probe, state.cfg.threads > 1u ? 1 : 0, __ATOMIC_RELEASE);
    } else {
      state.cfg = wmt_cpu_copy_resolve_config(min_env, thr_env, &state.topo);
      __atomic_store_n(&state.needs_auto_probe, 0, __ATOMIC_RELEASE);
    }
  });
  return &state;
}

static inline void
wmt_cpu_copy_bytes(void *dst, const void *src, size_t length) {
  if (!length || dst == src)
    return;

  WMTCpuCopyGlobalState *state = wmt_cpu_copy_global_state();
  if (__atomic_load_n(&state->needs_auto_probe, __ATOMIC_ACQUIRE) && length >= state->lazy_probe_trigger) {
    static dispatch_once_t probe_once;
    dispatch_once(&probe_once, ^{
      state->cfg.parallel_min_bytes = wmt_cpu_copy_calibrate_threshold(&state->topo, state->cfg.threads);
      state->cfg.auto_calibrated = true;
      __atomic_store_n(&state->needs_auto_probe, 0, __ATOMIC_RELEASE);
    });
  }

  wmt_cpu_copy_bytes_with_config(dst, src, length, &state->cfg);
}

#ifdef __cplusplus
}
#endif

#endif /* WINEMETAL_UNIX_CPU_COPY_H */
