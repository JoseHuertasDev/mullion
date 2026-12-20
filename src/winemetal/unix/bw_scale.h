#ifndef BW_SCALE_H
#define BW_SCALE_H

#include <stdbool.h>
#include <stdint.h>

/* Call both functions under the same lock. Zero the state when the surface changes.
 * GPU and host clocks are measured separately. Both are in seconds. */
struct bw_scale_state {
  struct {
    uint64_t tag, bits;
  } gpu[64];
  uint64_t latest, busy;
  double last, window;
  unsigned frames, slow, streak;
  bool started, warmed;
};

/* A rolling second of GPU coverage, 64 words of 64 ticks each. Rounding both
 * endpoints to the same grid keeps adjacent buffers contiguous. A tick counts
 * once, even across queues, out-of-order completions and host window edges. */
static inline void bw_scale_record(struct bw_scale_state *s, double start, double end) {
  if (!(start >= 0 && end > start && end - start <= 0.25 && end < (double)UINT64_MAX / 4096))
    return;
  uint64_t a = (uint64_t)(start * 4096 + 0.5), b = (uint64_t)(end * 4096 + 0.5);
  if (a == b)
    return;
  uint64_t first = a >> 6, last = (b - 1) >> 6;
  if (last > s->latest)
    s->latest = last;
  for (uint64_t i = first; i <= last; ++i) {
    if (s->latest - i >= 64)
      continue;
    unsigned slot = i & 63;
    if (s->gpu[slot].tag != i) {
      s->gpu[slot].tag = i;
      s->gpu[slot].bits = 0;
    }
    uint64_t mask = UINT64_MAX << (i == first ? (a & 63) : 0);
    if (i == last)
      mask &= UINT64_MAX >> (63 - ((b - 1) & 63));
    s->busy += __builtin_popcountll(mask & ~s->gpu[slot].bits);
    s->gpu[slot].bits |= mask;
  }
}

/* Ignore the first window after startup or a pause. Require three consecutive
 * slow, GPU-busy windows. A single hitch cannot qualify an otherwise fast window.
 * True is a decision at a window boundary, not a latched rendering mode. */
static inline bool bw_scale_present(struct bw_scale_state *s, double now) {
  double dt = now - s->last;
  s->last = now;
  if (!s->started || !(dt >= 0 && dt <= 0.25)) {
    s->started = true;
    s->warmed = false;
    s->window = now;
    s->frames = s->slow = s->streak = 0;
    s->busy = 0;
    return false;
  }
  ++s->frames;
  s->slow += dt * 28.5 > 1.0;
  double elapsed = now - s->window;
  if (elapsed < 0.5)
    return false;
  /* Leave one microsecond for clock rounding at exactly 28.5 fps. */
  bool pressure = s->warmed && s->frames < (elapsed - 1e-6) * 28.5 && 2 * s->slow >= s->frames &&
                  (double)s->busy >= 0.82 * 4096 * elapsed;
  s->streak = pressure ? s->streak + 1 : 0;
  s->warmed = true;
  s->window = now;
  s->frames = s->slow = 0;
  s->busy = 0;
  return s->streak >= 3;
}


/* Prefer a smaller change when only a few milliseconds are missing. Represent
 * the scale as an integer number of exact aspect-ratio units. */
static inline bool bw_scale_size(unsigned width, unsigned height, double fps, unsigned *w, unsigned *h) {
  if (width < 960 || height < 540 || width > 16384 || height > 16384 || !(fps > 0))
    return false;
  unsigned a = width, b = height;
  while (b) {
    unsigned remainder = a % b;
    a = b;
    b = remainder;
  }
  const unsigned dx = width / a, dy = height / a;
  const double fraction = fps >= 26.0 ? 0.8 : fps >= 24.0 ? 0.75 : 2.0 / 3.0;
  unsigned n = (unsigned)(a * fraction + 0.5);
  while (n < a && (dx * n < 640 || dy * n < 400))
    ++n;
  if (!n || n >= a || 2 * n + 1 < a)
    return false;
  *w = dx * n;
  *h = dy * n;
  return true;
}

/* An encode by a different swap chain or by an in-game upscaler does not
 * confirm the resize if this presentation did not use a matching scaler. */
static inline uint64_t bw_scale_feedback(uint32_t width, uint32_t height, uint64_t spatial) {
  if (!width || !height || width > 0xffff || height > 0xffff)
    return 0;
  return (uint32_t)spatial == ((height << 16) | width) ? spatial : 0;
}

struct bw_scale_watch {
  double since;
  uint64_t observed;
  unsigned presents;
};

/* Give ResizeBuffers time to catch up. Consider only new encodes with an input
 * texture matching this mode. A stalled application must not time out on resume. */
static inline bool bw_scale_missed(struct bw_scale_watch *s, unsigned size, uint64_t spatial, double now) {
  if (!s->presents || ((unsigned)spatial == size && spatial != s->observed)) {
    s->observed = spatial;
    s->since = now;
    s->presents = 1;
    return false;
  }
  return ++s->presents >= 12 && now - s->since >= 1.5;
}

#endif
