#pragma once
#include <stdint.h>

// The memory keeper holds the process's own (anonymous) memory in RAM so a game thread does not wait for macOS to
// bring a page back from the compressor or from swap. It costs the other apps on the Mac: what the game keeps,
// they give up. Off unless a limit is set. Sizes are bytes.
struct WMTMemoryKeeper {
  uint64_t limit;          // in: the most to hold; 0 stops taking more; UINT64_MAX leaves both settings as they are
  uint64_t reserve;        // in: how much of the Mac's RAM must stay unheld, whoever holds it; 0 = a quarter of RAM
  uint64_t held;           // held in RAM at the last pass
  uint64_t taken;          // taken since the start (memory the game freed or the keeper let go is in this too)
  uint64_t brought_back;   // of taken, what the keeper itself brought back from the compressor or swap
  uint64_t came_back;      // of taken, memory the game had to bring back once: held so it does not happen twice
  uint64_t let_go;         // given up again to stay inside the limit and the reserve
  uint64_t passes;
  uint64_t pass_us;        // how long the last pass took
  uint64_t looked_at;      // address space the last pass examined
  uint64_t regions;        // regions of the process the last pass walked
  uint64_t refused;        // times macOS refused to hold a range
  uint64_t mac_held;       // memory held in RAM on the whole Mac (wired), at the last pass
  uint64_t mac_ceiling;    // what that may reach before the keeper lets go: RAM less the reserve
};
