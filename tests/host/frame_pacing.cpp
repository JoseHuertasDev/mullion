// The optional presentation clock follows the producer. Uneven completion times
// should spend the queued interval without delaying a reset or growing the queue.
#include "unix/bw_pacing.h"
#include <cstdio>
#include <initializer_list>

int
main() {
  bw_pacing p{};
  double now = 1, last = bw_pacing_next(&p, now);
  if (last != now)
    return 1;
  for (double dt : {0.008, 0.016, 0.030, 0.050}) {
    now += 1;
    last = bw_pacing_next(&p, now);
    if (last != now)
      return 2;
    for (int i = 0; i < 120; ++i) {
      now += dt;
      double due = bw_pacing_next(&p, now);
      if (due < now || due > now + fmin(dt, 0.032) + 1e-9 || due <= last)
        return 3;
      if (dt == 0.008 && due != now)
        return 7;
      if (i > 60 && fabs(due - last - dt) > 1e-6)
        return 4;
      last = due;
    }
  }

  now += 1;
  last = bw_pacing_next(&p, now);
  double worst = 0;
  for (int i = 0; i < 360; ++i) {
    double dt = i % 12 == 10 ? 0.042 : i % 12 == 11 ? 0.054 : 0.027;
    now += dt;
    double due = bw_pacing_next(&p, now);
    if (due < now || due > now + 0.032 + 1e-9 || due <= last)
      return 5;
    if (i >= 24)
      worst = fmax(worst, due - last);
    last = due;
  }
  if (worst >= 0.040 || bw_pacing_next(&p, now + 0.5) != now + 0.5)
    return 6;
  printf("passed: bounded presentation and recovery, worst interval %.2f ms\n", worst * 1000);
}
