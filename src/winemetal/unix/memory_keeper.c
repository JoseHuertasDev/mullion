// The memory keeper: see ../winemetal_memory.h.
//
// A game on a Mac that is short of memory has most of its own memory in the compressor, and each page it touches
// there stalls the thread that touched it. The keeper walks the process's memory on its own thread and holds used
// pages in RAM with mlock, so a page comes back once and not every time the game returns to it.
//
// It works inside a budget, because holding everything does not last: in Hogwarts Legacy on a 16 GB Mac that drove
// the Mac's held (wired) memory to the system's hard ceiling in three minutes, after which nothing new could be
// held and everything else thrashed in the little that was left. So:
//   - it never holds more than its limit, and never lets the Mac's held memory pass RAM less a reserve: graphics
//     memory is held too and grows as the game goes on, and when it does the keeper lets go of its oldest holdings;
//   - while there is room it holds any used page (in RAM, compressed or swapped; never one nobody has touched,
//     which would cost memory the game does not use);
//   - once there is no room it holds only memory that came back: pages it saw compressed and now finds in RAM
//     again, which the game paid a stall for. Those replace the oldest holdings. What the game never returns to
//     stays compressed, which is where it belongs.
//
// Nothing here reads the game's memory directly: mlock on a range the game has just freed fails and that is all,
// and freeing or re-mapping held memory lets go of it, so the keeper cannot crash the game or keep freed memory.
#include "../winemetal_memory.h"
#include <errno.h>
#include <mach/mach.h>
#include <mach/mach_vm.h>
#include <pthread.h>
#include <pthread/qos.h>
#include <stdatomic.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/sysctl.h>
#include <time.h>
#include <unistd.h>

#define KEEP_CHUNK_PAGES 256
// One mlock call covers at most this much: a game thread that changes memory inside the range waits for the call.
#define KEEP_CALL_BYTES (512u << 10)
// The most one pass takes while there is room, takes of memory that came back, and lets go of.
#define KEEP_FILL_BYTES (256u << 20)
#define KEEP_CAME_BACK_BYTES (128u << 20)
#define KEEP_LET_GO_BYTES (256u << 20)
// Memory that came back is held with its neighbours in RAM, in blocks of this size (a power of two).
#define KEEP_BLOCK_BYTES (64u << 10)
// The Mac's held memory may pass the ceiling by this much before the keeper lets go, so it does not flutter.
#define KEEP_SLACK_BYTES (64u << 20)
// This much brought back from the compressor within one tick is a stall worth looking into right away.
#define KEEP_BURST_BYTES (16u << 20)

static _Atomic uint64_t keep_limit, keep_reserve, keep_held, keep_taken, keep_brought_back, keep_came_back,
  keep_let_go, keep_passes, keep_pass_us, keep_looked_at, keep_regions, keep_refused, keep_mac_held,
  keep_mac_ceiling;
static pthread_once_t keep_once = PTHREAD_ONCE_INIT;

// --- pages seen compressed: one bit a page, a megabyte of address space to a slot -------------------------------

#define KEEP_SEEN_SLOTS (1u << 16)
struct keep_seen {
  uint64_t key; // megabyte number + 1; 0 = free
  uint64_t bits[4];
};
static struct keep_seen *keep_seen_table;
static uint32_t keep_seen_used;

static struct keep_seen *
keep_seen_slot(uint64_t addr, int make) {
  uint64_t key = (addr >> 20) + 1;
  uint32_t i = (uint32_t)((key * 0x9E3779B97F4A7C15ull) >> 48) & (KEEP_SEEN_SLOTS - 1);
  for (;;) {
    struct keep_seen *slot = &keep_seen_table[i];
    if (slot->key == key)
      return slot;
    if (!slot->key) {
      if (!make)
        return 0;
      if (keep_seen_used > KEEP_SEEN_SLOTS / 4 * 3) { // full: forget and start over
        memset(keep_seen_table, 0, sizeof(struct keep_seen) * KEEP_SEEN_SLOTS);
        keep_seen_used = 0;
        return keep_seen_slot(addr, make);
      }
      slot->key = key;
      keep_seen_used++;
      return slot;
    }
    i = (i + 1) & (KEEP_SEEN_SLOTS - 1);
  }
}

// --- what is held, oldest first ----------------------------------------------------------------------------------

struct keep_hold {
  uint64_t addr;
  uint64_t len;
};
static struct keep_hold *keep_holds;
static size_t keep_holds_head, keep_holds_count, keep_holds_room;

static void
keep_holds_add(uint64_t addr, uint64_t len) {
  if (keep_holds_head + keep_holds_count == keep_holds_room) {
    if (keep_holds_head > keep_holds_room / 2) {
      memmove(keep_holds, keep_holds + keep_holds_head, keep_holds_count * sizeof(*keep_holds));
      keep_holds_head = 0;
    } else {
      size_t room = keep_holds_room ? keep_holds_room * 2 : 1 << 14;
      struct keep_hold *grown = realloc(keep_holds, room * sizeof(*keep_holds));
      if (!grown)
        return; // not remembered: it stays held until the game frees it
      keep_holds = grown;
      keep_holds_room = room;
    }
  }
  keep_holds[keep_holds_head + keep_holds_count++] = (struct keep_hold){addr, len};
}

// Lets go of the oldest holdings, about `bytes` of them. A holding the game has freed since counts all the same:
// the next pass measures what is really held. `*behind` gets what was let go below `cursor`, which a pass that has
// walked that far has already counted as held.
static uint64_t
keep_let_go_oldest(uint64_t bytes, uint64_t cursor, uint64_t *behind) {
  uint64_t done = 0;
  while (done < bytes && keep_holds_count) {
    struct keep_hold hold = keep_holds[keep_holds_head++];
    keep_holds_count--;
    munlock((void *)(uintptr_t)hold.addr, hold.len);
    done += hold.len;
    if (hold.addr < cursor)
      *behind += hold.len;
  }
  atomic_fetch_add(&keep_let_go, done);
  return done;
}

// --- the pass ----------------------------------------------------------------------------------------------------

static int
keep_tag_wanted(unsigned tag) {
  // Untagged (everything Wine maps for the Windows side), thread stacks, Rosetta's translated code and the
  // application's own tags. Not malloc's zones (malloc gives pages back with madvise, which held pages refuse) and
  // not anything graphics or system frameworks map.
  return tag == 0 || tag == VM_MEMORY_STACK || tag >= 230;
}

static uint64_t
keep_now_us(void) {
  return clock_gettime_nsec_np(CLOCK_MONOTONIC) / 1000;
}

static uint64_t
keep_mac_held_now(void) {
  vm_statistics64_data_t host;
  mach_msg_type_number_t count = HOST_VM_INFO64_COUNT;
  if (host_statistics64(mach_host_self(), HOST_VM_INFO64, (host_info64_t)&host, &count) != KERN_SUCCESS)
    return 0;
  return (uint64_t)host.wire_count * vm_kernel_page_size;
}

static int
keep_memory_pressure(void) {
  int level = 1;
  size_t size = sizeof(level);
  if (sysctlbyname("kern.memorystatus_vm_pressure_level", &level, &size, 0, 0) != 0)
    return 1;
  return level;
}

static uint64_t
keep_ceiling(void) {
  uint64_t ram = 0, reserve = atomic_load(&keep_reserve);
  size_t size = sizeof(ram);
  if (sysctlbyname("hw.memsize", &ram, &size, 0, 0) != 0 || !ram)
    return 0;
  if (!reserve)
    reserve = ram <= (16ull << 30) ? (ram / 8 * 3) : (ram / 4);
  return reserve < ram ? ram - reserve : 0;
}

enum { KEEP_IN_RAM = 1, KEEP_OUT = 2, KEEP_CAME_BACK = 4 };

// Returns whether it took memory because there was room (so there may be more to take right away).
static int
keep_pass(void) {
  static int dispositions[KEEP_CHUNK_PAGES];
  static unsigned char kind[KEEP_CHUNK_PAGES];
  mach_port_t task = mach_task_self();
  const uint64_t page = vm_page_size;
  const unsigned page_shift = vm_page_shift;
  uint64_t limit = atomic_load(&keep_limit), was_held = atomic_load(&keep_held);
  uint64_t ceiling = keep_ceiling(), mac_held = keep_mac_held_now();
  int pressure = keep_memory_pressure();
  atomic_store(&keep_mac_held, mac_held);
  atomic_store(&keep_mac_ceiling, ceiling);

  // Under critical macOS memory pressure, immediately release all pinned memory so macOS/WindowServer cannot stall.
  uint64_t behind = 0;
  if (pressure >= 4) {
    keep_let_go_oldest(UINT64_MAX, 0, &behind);
    atomic_store(&keep_held, 0);
    return 0;
  }

  // Over the limit, under warning pressure, or the Mac over its ceiling (graphics memory grew): shed holdings immediately.
  uint64_t over = 0;
  if (mac_held > ceiling + KEEP_SLACK_BYTES)
    over = mac_held - ceiling;
  if (was_held > limit && was_held - limit > over)
    over = was_held - limit;
  if (pressure >= 2 && was_held / 2 > over)
    over = was_held / 2;
  if (over) {
    uint64_t released = keep_let_go_oldest(over, 0, &behind);
    if (pressure >= 2) {
      atomic_store(&keep_held, was_held > released ? was_held - released : 0);
      return 0;
    }
  }

  uint64_t room = 0;
  if (!over && pressure < 2 && was_held < limit && mac_held < ceiling) {
    room = limit - was_held;
    if (room > ceiling - mac_held)
      room = ceiling - mac_held;
  }
  uint64_t fill_left = room < KEEP_FILL_BYTES ? room : KEEP_FILL_BYTES;
  uint64_t came_back_left = (over || pressure >= 2) ? 0 : KEEP_CAME_BACK_BYTES;
  int filled = 0, stop = 0;

  uint64_t held = 0, looked_at = 0, regions = 0;
  mach_vm_address_t addr = 0;
  for (;;) {
    mach_vm_size_t size = 0;
    natural_t depth = 0;
    vm_region_submap_short_info_data_64_t info;
    mach_msg_type_number_t count = VM_REGION_SUBMAP_SHORT_INFO_COUNT_64;
    if (mach_vm_region_recurse(task, &addr, &size, &depth, (vm_region_recurse_info_t)&info, &count) != KERN_SUCCESS)
      break;
    mach_vm_address_t start = addr;
    addr += size;
    if (info.is_submap || info.external_pager || !(info.protection & VM_PROT_READ) || !keep_tag_wanted(info.user_tag))
      continue;
    regions++;
    if (info.user_wired_count) {
      held += size;
      continue;
    }
    // Once this pass has taken its share the walk only goes on to count what is held.
    for (mach_vm_size_t off = 0; off < size && !stop;) {
      mach_vm_size_t bytes = size - off;
      if (bytes > KEEP_CHUNK_PAGES * page)
        bytes = KEEP_CHUNK_PAGES * page;
      mach_vm_address_t base = start + off;
      mach_vm_size_t pages = bytes / page;
      off += bytes;
      if (mach_vm_page_range_query(task, base, bytes, (mach_vm_address_t)(uintptr_t)dispositions, &pages) !=
          KERN_SUCCESS)
        break;
      looked_at += bytes;

      // What each page is, and whether it is one that was compressed when last seen and is in RAM now.
      struct keep_seen *slot = 0;
      uint64_t slot_mb = UINT64_MAX;
      int any = 0;
      for (mach_vm_size_t i = 0; i < pages; i++) {
        int d = dispositions[i];
        mach_vm_address_t a = base + i * page;
        unsigned char k = 0;
        if (!(d & (VM_PAGE_QUERY_PAGE_EXTERNAL | VM_PAGE_QUERY_PAGE_FICTITIOUS | VM_PAGE_QUERY_PAGE_REUSABLE))) {
          if (d & VM_PAGE_QUERY_PAGE_PRESENT)
            k = KEEP_IN_RAM;
          else if (d & VM_PAGE_QUERY_PAGE_PAGED_OUT)
            k = KEEP_OUT;
        }
        if ((a >> 20) != slot_mb) {
          slot_mb = a >> 20;
          slot = keep_seen_slot(a, 0);
        }
        unsigned bit = (unsigned)((a & 0xFFFFF) >> page_shift);
        if (k == KEEP_OUT) {
          if (!slot)
            slot = keep_seen_slot(a, 1);
          slot->bits[bit >> 6] |= 1ull << (bit & 63);
        } else if (slot && (slot->bits[bit >> 6] >> (bit & 63) & 1)) {
          if (k == KEEP_IN_RAM)
            k |= KEEP_CAME_BACK;
          else
            slot->bits[bit >> 6] &= ~(1ull << (bit & 63)); // freed since
        }
        kind[i] = k;
        any |= k;
      }
      if (!any || (!fill_left && !(any & KEEP_CAME_BACK)))
        continue;

      // Runs to hold: with room, every used page; without, the pages in RAM of each block where one came back.
      for (mach_vm_size_t i = 0; i < pages && !stop;) {
        int came_back_block = 0;
        if (!fill_left) {
          if (!came_back_left)
            break;
          mach_vm_address_t block = (base + i * page) & ~(mach_vm_address_t)(KEEP_BLOCK_BYTES - 1);
          mach_vm_size_t end = i;
          while (end < pages && ((base + end * page) & ~(mach_vm_address_t)(KEEP_BLOCK_BYTES - 1)) == block) {
            came_back_block |= kind[end] & KEEP_CAME_BACK;
            end++;
          }
          if (!came_back_block) {
            i = end;
            continue;
          }
        }
        if (!(kind[i] & (fill_left ? KEEP_IN_RAM | KEEP_OUT : KEEP_IN_RAM))) {
          i++;
          continue;
        }
        mach_vm_address_t run = base + i * page;
        mach_vm_address_t block = run & ~(mach_vm_address_t)(KEEP_BLOCK_BYTES - 1);
        uint64_t len = 0, back = 0, again = 0;
        mach_vm_size_t j = i;
        while (j < pages && len < KEEP_CALL_BYTES) {
          if (fill_left) {
            if (!(kind[j] & (KEEP_IN_RAM | KEEP_OUT)) || len + page > fill_left)
              break;
          } else if (!(kind[j] & KEEP_IN_RAM) ||
                     ((base + j * page) & ~(mach_vm_address_t)(KEEP_BLOCK_BYTES - 1)) != block) {
            break;
          }
          if (kind[j] & KEEP_OUT)
            back += page;
          if (kind[j] & KEEP_CAME_BACK)
            again += page;
          len += page;
          j++;
        }
        if (!len) { // no room left for this page: on to the next pass
          fill_left = 0;
          continue;
        }
        if (!fill_left && room < len)
          room += keep_let_go_oldest(len - room + (4u << 20), start, &behind); // the oldest holdings make way
        if (room < len) {
          stop = 1; // nothing left to let go of
          break;
        }
        if (mlock((void *)(uintptr_t)run, len) == 0) {
          keep_holds_add(run, len);
          held += len;
          room -= len;
          if (fill_left) {
            fill_left -= len < fill_left ? len : fill_left;
            filled = 1;
            if (!fill_left && room > 0)
              stop = 1; // this pass's share is taken; the next pass goes on
          } else {
            came_back_left -= len < came_back_left ? len : came_back_left;
          }
          atomic_fetch_add(&keep_taken, len);
          atomic_fetch_add(&keep_brought_back, back);
          atomic_fetch_add(&keep_came_back, again);
          // Held now: no longer "seen compressed".
          for (mach_vm_size_t p = i; p < j; p++) {
            mach_vm_address_t a = base + p * page;
            struct keep_seen *s = keep_seen_slot(a, 0);
            unsigned bit = (unsigned)((a & 0xFFFFF) >> page_shift);
            if (s)
              s->bits[bit >> 6] &= ~(1ull << (bit & 63));
          }
        } else {
          atomic_fetch_add(&keep_refused, 1);
          if (errno == EAGAIN) // the Mac's own limit on held memory: no point asking again this pass
            stop = 1;
        }
        i = j;
      }
    }
  }
  atomic_store(&keep_held, held > behind ? held - behind : 0);
  atomic_store(&keep_regions, regions);
  atomic_store(&keep_looked_at, looked_at);
  return filled;
}

static uint64_t
keep_decompressed_bytes(void) {
#ifdef TASK_VM_INFO_REV5_COUNT
  task_vm_info_data_t vm;
  mach_msg_type_number_t count = TASK_VM_INFO_COUNT;
  if (task_info(mach_task_self(), TASK_VM_INFO, (task_info_t)&vm, &count) == KERN_SUCCESS &&
      count >= TASK_VM_INFO_REV5_COUNT)
    return (uint64_t)(uint32_t)vm.decompressions * vm_kernel_page_size;
#endif
  return 0;
}

static void *
keep_main(void *unused) {
  (void)unused;
  pthread_setname_np("dxmt-memory-keeper");
  pthread_set_qos_class_self_np(QOS_CLASS_UTILITY, 0);
  keep_seen_table = calloc(KEEP_SEEN_SLOTS, sizeof(struct keep_seen));
  if (!keep_seen_table)
    return 0;
  uint64_t last_end = 0, last_us = 0, decompressed = keep_decompressed_bytes();
  int filling = 1, burst = 0;
  for (;;) {
    usleep(250000);
    if (!atomic_load(&keep_limit))
      continue;
    // A pass walks every region of the process, which in a large game takes a second or more, so passes are
    // spaced by how long they take: back to back only while there is room to fill; a few seconds after the game
    // had to bring memory back (to hold what came back while it is still in RAM); otherwise now and then, to
    // note what has been compressed.
    if (keep_memory_pressure() >= 2 && atomic_load(&keep_held) > 0) {
      filling = keep_pass();
      last_end = keep_now_us();
      continue;
    }
    uint64_t now_bytes = keep_decompressed_bytes();
    if (now_bytes - decompressed >= KEEP_BURST_BYTES)
      burst = 1;
    decompressed = now_bytes;
    uint64_t since = keep_now_us() - last_end, wait;
    if (filling)
      wait = last_us;
    else if (burst)
      wait = last_us * 4 > 2000000 ? last_us * 4 : 2000000;
    else
      wait = last_us * 10 > 15000000 ? last_us * 10 : 15000000;
    if (last_end && since < wait)
      continue;
    uint64_t started = keep_now_us();
    burst = 0;
    filling = keep_pass();
    last_end = keep_now_us();
    last_us = last_end - started;
    atomic_store(&keep_pass_us, last_us);
    atomic_fetch_add(&keep_passes, 1);
  }
  return 0;
}

static void
keep_start(void) {
  pthread_t thread;
  pthread_attr_t attr;
  pthread_attr_init(&attr);
  pthread_attr_setdetachstate(&attr, PTHREAD_CREATE_DETACHED);
  pthread_create(&thread, &attr, keep_main, 0);
  pthread_attr_destroy(&attr);
}

void
dxmt_memory_keeper(struct WMTMemoryKeeper *io) {
  if (io->limit != UINT64_MAX) {
    atomic_store(&keep_reserve, io->reserve);
    atomic_store(&keep_limit, io->limit);
    if (io->limit)
      pthread_once(&keep_once, keep_start);
  }
  io->limit = atomic_load(&keep_limit);
  io->reserve = atomic_load(&keep_reserve);
  io->held = atomic_load(&keep_held);
  io->taken = atomic_load(&keep_taken);
  io->brought_back = atomic_load(&keep_brought_back);
  io->came_back = atomic_load(&keep_came_back);
  io->let_go = atomic_load(&keep_let_go);
  io->passes = atomic_load(&keep_passes);
  io->pass_us = atomic_load(&keep_pass_us);
  io->looked_at = atomic_load(&keep_looked_at);
  io->regions = atomic_load(&keep_regions);
  io->refused = atomic_load(&keep_refused);
  io->mac_held = atomic_load(&keep_mac_held);
  io->mac_ceiling = atomic_load(&keep_mac_ceiling);
}
