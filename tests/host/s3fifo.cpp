#include "../../src/util/util_s3fifo.hpp"

#include <atomic>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <shared_mutex>
#include <thread>
#include <unordered_map>
#include <vector>

using mullion::S3FifoCache;

static void
test_small_filters_one_hit_wonders() {
  // Capacity 20 -> Small cap = 2, Main cap = 18, Ghost cap = 18.
  S3FifoCache<int, int> cache(20);

  // Admit 10 hot keys and hit them once so they promote to Main when pushed out of Small.
  for (int i = 0; i < 10; ++i) {
    auto [val, inserted] = cache.insert(i, i * 10);
    assert(inserted && val && *val == i * 10);
    assert(cache.find(i) != nullptr);
  }
  // Flood with 200 one-hit scan keys.
  for (int i = 1000; i < 1200; ++i) {
    auto [val, inserted] = cache.insert(i, i);
    assert(inserted && val);
  }

  // Hot keys promoted into Main must survive the one-hit scan!
  int surviving_hot = 0;
  for (int i = 0; i < 10; ++i) {
    if (cache.find(i) != nullptr)
      surviving_hot++;
  }
  assert(surviving_hot == 10);
  assert(cache.size() <= 20);
  assert(cache.stats().promotions >= 10);
  assert(cache.stats().evictions >= 180);
}

static void
test_ghost_promotes_directly_to_main() {
  // Capacity 10 -> Small cap = 1, Main cap = 9, Ghost cap = 9.
  S3FifoCache<int, int> cache(10);

  // Fill capacity with untouched entries so Small evicts key 0 into Ghost.
  for (int i = 0; i < 12; ++i)
    cache.insert(i, i);

  // Key 0 was evicted from Small with freq=0, so it must be present in Ghost.
  assert(!cache.contains(0));
  assert(cache.in_ghost(0));

  size_t main_before = cache.main_size();
  uint64_t ghost_hits_before = cache.stats().ghost_hits;

  // Re-inserting key 0 hits Ghost and admits directly into Main.
  auto [val, inserted] = cache.insert(0, 999);
  assert(inserted && val && *val == 999);
  assert(!cache.in_ghost(0));
  assert(cache.stats().ghost_hits == ghost_hits_before + 1);
  assert(cache.main_size() == main_before + 1);
}

static void
test_main_reinsertion_and_no_ghost_on_main_eviction() {
  // Capacity 10 -> Small cap = 1, Main cap = 9.
  S3FifoCache<int, int> cache(10);

  // Promote 9 keys (0..8) into Main, and make keys 0..2 very hot (freq = 3).
  for (int i = 0; i < 9; ++i) {
    cache.insert(i, i);
    cache.find(i); // freq=1 in Small
  }
  // Push key 8 out of Small into Main too.
  cache.insert(9, 9);
  cache.find(9);
  cache.insert(10, 10); // pushes 9 -> Main, evicting oldest from Main if needed

  // Touch keys 1..3 repeatedly in Main so freq saturates at 3.
  for (int round = 0; round < 5; ++round) {
    for (int k = 1; k <= 3; ++k)
      assert(cache.find(k) != nullptr);
  }

  // Promote 9 new keys (100..108) into Main to displace cold Main entries while hot 1..3 survive.
  for (int k = 100; k < 109; ++k) {
    cache.insert(k, k);
    cache.find(k); // ensure promotion to Main
  }
  cache.insert(999, 999);

  for (int k = 1; k <= 3; ++k)
    assert(cache.contains(k));

  // Verify Main evictions do not pollute Ghost (at least one cold Main key was evicted and is NOT in Ghost).
  bool saw_main_evicted_not_in_ghost = false;
  for (int k = 4; k <= 8; ++k) {
    if (!cache.contains(k) && !cache.in_ghost(k))
      saw_main_evicted_not_in_ghost = true;
  }
  assert(saw_main_evicted_not_in_ghost);
}

static void
test_byte_budget_and_oversize_rejection() {
  // Max 100 entries, max 1024 bytes.
  S3FifoCache<int, std::vector<uint8_t>> cache(100, 1024);

  // Oversized single entry (> max_bytes) is rejected without wiping existing cache.
  cache.insert(1, std::vector<uint8_t>(256, 1), 256);
  auto [rejected, inserted] = cache.insert(2, std::vector<uint8_t>(2048, 2), 2048);
  assert(!inserted && rejected == nullptr);
  assert(cache.contains(1));
  assert(cache.bytes() == 256);

  // Insert 20 entries of 256 bytes each -> cache must stay <= 1024 bytes.
  for (int i = 10; i < 30; ++i) {
    auto [val, ok] = cache.insert(i, std::vector<uint8_t>(256, uint8_t(i)), 256);
    assert(ok && val != nullptr);
    assert(cache.bytes() <= 1024);
  }

  // insert_or_assign updating byte size keeps byte accounting exact.
  auto *updated = cache.insert_or_assign(29, std::vector<uint8_t>(512, 9), 512);
  assert(updated != nullptr);
  assert(cache.bytes() <= 1024);
}

struct FakePipeline {
  int id = 0;
  std::atomic<bool> done{false};
  bool GetIsDone() const { return done.load(std::memory_order_acquire); }
};

static void
test_in_use_pinning_preserves_references() {
  // Mirrors D3D11 PipelineCache: never evict unfinished or externally-referenced pipelines.
  auto can_evict = [](const std::shared_ptr<FakePipeline> &p) {
    return p && p->GetIsDone() && p.use_count() == 1;
  };
  S3FifoCache<int, std::shared_ptr<FakePipeline>> cache(4, 0, can_evict);

  // Insert 6 entries that are STILL compiling (done == false): all must be preserved (soft overshoot, no hang).
  std::vector<std::shared_ptr<FakePipeline>> compiling;
  for (int i = 0; i < 6; ++i) {
    auto p = std::make_shared<FakePipeline>();
    p->id = i;
    cache.insert(i, p);
    compiling.push_back(p);
  }
  assert(cache.size() == 6);
  assert(cache.stats().pinned_skips > 0);
  assert(cache.stats().evictions == 0);

  // Mark all compiling tasks done, but keep external strong references to keys 0 and 1.
  for (auto &p : compiling)
    p->done.store(true, std::memory_order_release);
  auto pinned0 = compiling[0];
  auto pinned1 = compiling[1];
  compiling.clear();

  // Insert new completed entries: keys 0 and 1 MUST stay alive & pinned, while unpinned 2..5 evict.
  for (int i = 10; i < 20; ++i) {
    auto p = std::make_shared<FakePipeline>();
    p->id = i;
    p->done.store(true, std::memory_order_release);
    cache.insert(i, p);
  }
  assert(cache.contains(0));
  assert(cache.contains(1));
  assert(cache.size() <= 4);
  assert(pinned0.use_count() == 2);
  assert(pinned1.use_count() == 2);

  // Release external references: now 0 and 1 become evictable on subsequent insertions.
  pinned0.reset();
  pinned1.reset();
  for (int i = 20; i < 30; ++i) {
    auto p = std::make_shared<FakePipeline>();
    p->id = i;
    p->done.store(true, std::memory_order_release);
    cache.insert(i, p);
  }
  assert(!cache.contains(0));
  assert(!cache.contains(1));
  assert(cache.size() <= 4);
}

static void
test_weak_active_plus_s3fifo_hot_hybrid() {
  // Mirrors MTLD3D12Device::FunctionCache: active pipelines pin via weak_ptr table, S3-FIFO retains hot set.
  struct SharedFn {
    int id;
    size_t bytes;
  };
  std::unordered_map<int, std::weak_ptr<const SharedFn>> made;
  S3FifoCache<int, std::shared_ptr<const SharedFn>> hot(
      4,
      1024,
      {},
      [&](const int &key, std::shared_ptr<const SharedFn> &&evicted) {
        evicted.reset();
        if (auto it = made.find(key); it != made.end() && it->second.expired())
          made.erase(it);
      }
  );

  // Active pipeline holds fn 0.
  auto live0 = std::make_shared<const SharedFn>(SharedFn{0, 256});
  made[0] = live0;
  hot.insert(0, live0, live0->bytes);

  // Churn 50 transient functions with no live external holder.
  for (int i = 1; i <= 50; ++i) {
    auto tmp = std::make_shared<const SharedFn>(SharedFn{i, 256});
    made[i] = tmp;
    hot.insert(i, tmp, tmp->bytes);
  }

  // Live fn 0's weak_ptr MUST still be valid in `made` even if evicted from `hot`.
  assert(made.contains(0));
  assert(made[0].lock() == live0);
  // Dead tombstones from transient functions must have been pruned!
  assert(made.size() <= 5);

  // Releasing live0 and churning cleans up cleanly.
  live0.reset();
  hot.insert(0, std::make_shared<const SharedFn>(SharedFn{0, 256}), 256);
  for (int i = 51; i <= 70; ++i) {
    auto tmp = std::make_shared<const SharedFn>(SharedFn{i, 256});
    made[i] = tmp;
    hot.insert(i, tmp, tmp->bytes);
  }
  assert(made.size() <= 4);
}

static void
test_concurrent_shared_reads_and_writes() {
  std::shared_mutex mtx;
  S3FifoCache<int, int> cache(64);
  for (int i = 0; i < 64; ++i)
    cache.insert(i, i * 3);

  std::atomic<bool> stop{false};
  std::vector<std::thread> readers;
  for (int t = 0; t < 4; ++t) {
    readers.emplace_back([&, t] {
      int key = t;
      while (!stop.load(std::memory_order_relaxed)) {
        std::shared_lock lock(mtx);
        if (auto *v = cache.find(key % 128))
          assert(*v == (key % 128) * 3);
        key += 7;
      }
    });
  }

  std::thread writer([&] {
    for (int i = 0; i < 2000; ++i) {
      int k = i % 128;
      std::unique_lock lock(mtx);
      cache.insert_or_assign(k, k * 3);
      assert(cache.size() <= 64);
    }
    stop.store(true, std::memory_order_relaxed);
  });

  writer.join();
  for (auto &r : readers)
    r.join();

  assert(cache.size() <= 64);
  assert(cache.stats().hits > 0);
}

static void
test_scan_resistance_vs_freeze_and_fifo() {
  // Compare S3-FIFO hit rate against naive fill-and-freeze (old BytecodeDigestMemo) on a
  // phase-shift + scan workload: phase 1 fills with 100 cold shaders, phase 2 repeats 40 hot shaders
  // interleaved with 400 one-shot shaders (cache capacity = 64).
  S3FifoCache<int, int> s3(64);
  std::unordered_map<int, int> frozen;

  auto access_s3 = [&](int k) -> bool {
    if (s3.find(k))
      return true;
    s3.insert(k, k);
    return false;
  };
  auto access_frozen = [&](int k) -> bool {
    if (frozen.find(k) != frozen.end())
      return true;
    if (frozen.size() < 64)
      frozen.emplace(k, k);
    return false;
  };

  // Phase 1: startup/loading screen shaders (never used in gameplay).
  for (int k = 0; k < 100; ++k) {
    access_s3(k);
    access_frozen(k);
  }

  // Phase 2: gameplay hot set (40 shaders) + one-shot streaming noise (10 per round).
  int s3_hits = 0, frozen_hits = 0;
  int noise_key = 10000;
  for (int round = 0; round < 30; ++round) {
    for (int h = 1000; h < 1040; ++h) {
      s3_hits += access_s3(h);
      frozen_hits += access_frozen(h);
    }
    for (int n = 0; n < 10; ++n) {
      access_s3(noise_key);
      access_frozen(noise_key);
      noise_key++;
    }
  }

  // Frozen cache gets 0 hits after startup fills it; S3-FIFO retains the 40 hot shaders!
  assert(frozen_hits == 0);
  assert(s3_hits >= 40 * 25); // > 83% hit rate across the 30 rounds
}

int
main() {
  test_small_filters_one_hit_wonders();
  test_ghost_promotes_directly_to_main();
  test_main_reinsertion_and_no_ghost_on_main_eviction();
  test_byte_budget_and_oversize_rejection();
  test_in_use_pinning_preserves_references();
  test_weak_active_plus_s3fifo_hot_hybrid();
  test_concurrent_shared_reads_and_writes();
  test_scan_resistance_vs_freeze_and_fifo();
  std::puts("host_s3fifo: all tests passed");
  return 0;
}
