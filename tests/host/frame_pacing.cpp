// The optional presentation clock follows the producer. Uneven submissions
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
      if (due < now || due > now + fmin(dt, 0.022) + 1e-9 || due <= last)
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
    if (due < now || due > now + 0.022 + 1e-9 || due <= last)
      return 5;
    if (i >= 24)
      worst = fmax(worst, due - last);
    last = due;
  }
  if (worst >= 0.040 || bw_pacing_next(&p, now + 0.5) != now + 0.5)
    return 6;

  // A slow layer must not keep its reserve once a fast scene starts, or influence a
  // second layer presenting at a different cadence. Exercise the transition without a reset.
  bw_pacing fast{};
  double other = 1;
  now += 0.5;
  for (int i = 0; i < 240; ++i) {
    other += 0.008;
    if (bw_pacing_next(&fast, other) != other)
      return 8;
    now += (i < 80 ? 0.050 : 0.008);
    double previous = p.due;
    double due = bw_pacing_next(&p, now);
    if (due <= previous || due < now || due > now + 0.022 + 1e-9 || (i > 160 && due != now))
      return 9;
  }
  // An explicit minimum duration breaks the immediate-present sequence even
  // when the next submission is only a few milliseconds away.
  bw_pacing_reset(&p);
  for (int i = 0; i < 60; ++i) {
    now += 0.033;
    bw_pacing_next(&p, now);
  }
  if (p.due <= now)
    return 10;
  // If 15 ms of a 22 ms reserve passed on the GPU, only 7 ms remain.
  // A late completion has nothing left to wait for.
  if (fabs(bw_pacing_remaining(p.due, now + 0.015) - 0.007) > 1e-6 ||
      bw_pacing_remaining(p.due, p.due) || bw_pacing_remaining(p.due, now + 0.055))
    return 12;
  bw_pacing_reset(&p);
  now += 0.004;
  if (bw_pacing_next(&p, now) != now || bw_pacing_next(&p, now + 0.008) != now + 0.008)
    return 11;

  // A burst may shorten the deadline. Completion order, not timer order,
  // decides which frame owns the pending slot.
  bw_delivery delivery{3, 0, 0, 3};
  if (!bw_delivery_complete(&delivery, 0, 1, true) || !bw_delivery_complete(&delivery, 0, 3, true) ||
      bw_delivery_complete(&delivery, 0, 2, true) || delivery.latest != 3 || delivery.in_flight)
    return 13;
  ++delivery.submitted;
  ++delivery.in_flight;
  bw_delivery_reset(&delivery);
  ++delivery.submitted;
  ++delivery.in_flight;
  if (bw_delivery_complete(&delivery, 0, 4, true) || delivery.in_flight != 1 ||
      bw_delivery_complete(&delivery, 1, 5, false) || delivery.in_flight || delivery.latest != 4)
    return 14;
  if (bw_pacing_remaining(1.0004, 1) || bw_pacing_remaining(1.001, 1) <= 0)
    return 15;

  printf("passed: bounded presentation and recovery, worst interval %.2f ms\n", worst * 1000);
}
