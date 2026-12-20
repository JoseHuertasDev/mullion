#pragma once

#include <math.h>

// Time in seconds. One clock per layer. Keeping some completed work in reserve lets a
// slow frame spend that reserve instead of passing its whole delay to the display.
struct bw_pacing {
  double last, period, due;
};

static inline double
bw_pacing_next(struct bw_pacing *p, double now) {
  double elapsed = now - p->last;
  p->last = now;
  // Discontinuities, menus and resumed windows must not inherit old deadlines.
  if (elapsed <= 0 || elapsed > 0.100 || !p->due) {
    p->period = 0;
    return p->due = now;
  }
  if (!p->period)
    p->period = elapsed;
  else
    p->period += (elapsed - p->period) / 16;
  double period = p->period;
  // Fade the reserve out when frames are already arriving at high rates.
  double reserve = fmin(fmin(period, 0.022), fmax(0, (period - 0.012) * 2));
  double next = p->due + period;
  // Correct phase slowly. Sudden changes in the producer's rate still take effect
  // immediately at either end of the window. Never hold more than one average interval.
  // Spend only half the current timing error on the first late frame. Leave some slack
  // for the next one in a burst. At high rates, allow a larger correction up to a 39 ms
  // interval. At low rates, follow sustained changes without adding a large jump.
  double correction = (now + reserve - next) * 0.5;
  double stretch = fmax(0.16 * period, 0.039 - period);
  next += fmax(-0.12 * period, fmin(stretch, correction));
  return p->due = fmax(now, fmin(now + reserve, next));
}
