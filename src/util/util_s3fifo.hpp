/*
 * S3-FIFO bounded cache with ghost queue and in-use reference preservation.
 *
 * Based on S3-FIFO (Yang et al., SOSP '23; ldos-project/libCacheSim):
 *   - Small FIFO (~10% of capacity) filters one-hit wonders.
 *   - Main FIFO (~90% of capacity) retains frequently accessed entries with
 *     2-bit saturating frequency counters (0..3) and FIFO-reinsertion.
 *   - Ghost FIFO (~90% of capacity, keys only) tracks recently evicted Small
 *     keys so returning hot entries are admitted directly into Main.
 *
 * Read hits update the per-entry frequency counter atomically with no list
 * splicing, making read-path lookups safe under std::shared_lock.
 */

#pragma once

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <list>
#include <unordered_map>
#include <utility>

namespace mullion {

struct S3FifoStats {
  uint64_t hits = 0;
  uint64_t misses = 0;
  uint64_t ghost_hits = 0;
  uint64_t promotions = 0;
  uint64_t evictions = 0;
  uint64_t pinned_skips = 0;
};

template <
    typename Key,
    typename Value,
    typename Hash = std::hash<Key>,
    typename Equal = std::equal_to<Key>>
class S3FifoCache {
public:
  using CanEvictFn = std::function<bool(const Value &)>;
  using OnEvictFn = std::function<void(const Key &, Value &&)>;

  static constexpr uint8_t kMaxFreq = 3;

  explicit S3FifoCache(
      size_t max_entries,
      size_t max_bytes = 0,
      CanEvictFn can_evict = {},
      OnEvictFn on_evict = {}
  ) :
      max_entries_(std::max<size_t>(1, max_entries)),
      small_cap_(std::max<size_t>(1, max_entries_ / 10)),
      main_cap_(max_entries_ > small_cap_ ? max_entries_ - small_cap_ : 0),
      ghost_cap_(std::max<size_t>(1, main_cap_)),
      max_bytes_(max_bytes),
      small_byte_cap_(max_bytes_ ? std::max<size_t>(1, max_bytes_ / 10) : 0),
      main_byte_cap_(max_bytes_ > small_byte_cap_ ? max_bytes_ - small_byte_cap_ : 0),
      can_evict_(std::move(can_evict)),
      on_evict_(std::move(on_evict)) {}

  S3FifoCache(const S3FifoCache &) = delete;
  S3FifoCache &operator=(const S3FifoCache &) = delete;
  S3FifoCache(S3FifoCache &&) = delete;
  S3FifoCache &operator=(S3FifoCache &&) = delete;

  // Lookup and bump saturating frequency counter atomically. Safe under shared_lock.
  const Value *
  find(const Key &key) const {
    auto it = index_.find(key);
    if (it == index_.end()) {
      misses_.fetch_add(1, std::memory_order_relaxed);
      return nullptr;
    }
    bump_freq(*it->second);
    hits_.fetch_add(1, std::memory_order_relaxed);
    return &it->second->value;
  }

  Value *
  find(const Key &key) {
    auto it = index_.find(key);
    if (it == index_.end()) {
      misses_.fetch_add(1, std::memory_order_relaxed);
      return nullptr;
    }
    bump_freq(*it->second);
    hits_.fetch_add(1, std::memory_order_relaxed);
    return &it->second->value;
  }

  bool
  contains(const Key &key) const {
    return index_.find(key) != index_.end();
  }

  bool
  in_ghost(const Key &key) const {
    return ghost_index_.find(key) != ghost_index_.end();
  }

  // Insert only if key is absent (like unordered_map::try_emplace).
  // Returns {pointer to stored value (or nullptr if rejected as oversized), inserted}.
  std::pair<Value *, bool>
  insert(const Key &key, Value value, size_t entry_bytes = 0) {
    if (auto it = index_.find(key); it != index_.end()) {
      bump_freq(*it->second);
      hits_.fetch_add(1, std::memory_order_relaxed);
      return {&it->second->value, false};
    }
    if (max_bytes_ > 0 && entry_bytes > max_bytes_)
      return {nullptr, false};

    bool promoted_from_ghost = consume_ghost(key);
    evict_for_admission(entry_bytes);

    Queue target = (promoted_from_ghost && main_cap_ > 0) ? Queue::Main : Queue::Small;
    auto &queue = (target == Queue::Main) ? main_ : small_;
    queue.emplace_front(key, std::move(value), entry_bytes, target);
    auto node_it = queue.begin();
    index_.emplace(node_it->key, node_it);

    if (target == Queue::Main)
      main_bytes_ += entry_bytes;
    else
      small_bytes_ += entry_bytes;
    total_bytes_ += entry_bytes;

    return {&node_it->value, true};
  }

  // Insert or replace existing entry's value and byte size.
  Value *
  insert_or_assign(const Key &key, Value value, size_t entry_bytes = 0) {
    if (max_bytes_ > 0 && entry_bytes > max_bytes_)
      return nullptr;

    if (auto it = index_.find(key); it != index_.end()) {
      Node &node = *it->second;
      size_t old_bytes = node.bytes;
      node.value = std::move(value);
      node.bytes = entry_bytes;
      if (node.queue == Queue::Main)
        main_bytes_ = main_bytes_ - old_bytes + entry_bytes;
      else
        small_bytes_ = small_bytes_ - old_bytes + entry_bytes;
      total_bytes_ = total_bytes_ - old_bytes + entry_bytes;
      bump_freq(node);
      while (max_bytes_ > 0 && total_bytes_ > max_bytes_) {
        if (!evict_one(&key))
          break;
      }
      return &node.value;
    }
    return insert(key, std::move(value), entry_bytes).first;
  }

  bool
  erase(const Key &key) {
    auto it = index_.find(key);
    if (it == index_.end())
      return false;
    auto node_it = it->second;
    if (node_it->queue == Queue::Main) {
      main_bytes_ -= node_it->bytes;
      total_bytes_ -= node_it->bytes;
      index_.erase(it);
      main_.erase(node_it);
    } else {
      small_bytes_ -= node_it->bytes;
      total_bytes_ -= node_it->bytes;
      index_.erase(it);
      small_.erase(node_it);
    }
    return true;
  }

  void
  clear() {
    index_.clear();
    small_.clear();
    main_.clear();
    ghost_index_.clear();
    ghost_.clear();
    small_bytes_ = 0;
    main_bytes_ = 0;
    total_bytes_ = 0;
  }

  void
  reserve(size_t n) {
    index_.reserve(std::min(n, max_entries_));
  }

  size_t size() const { return index_.size(); }
  bool empty() const { return index_.empty(); }
  size_t small_size() const { return small_.size(); }
  size_t main_size() const { return main_.size(); }
  size_t ghost_size() const { return ghost_.size(); }
  size_t max_entries() const { return max_entries_; }
  size_t max_bytes() const { return max_bytes_; }
  size_t bytes() const { return total_bytes_; }

  S3FifoStats
  stats() const {
    return S3FifoStats{
        hits_.load(std::memory_order_relaxed),
        misses_.load(std::memory_order_relaxed),
        ghost_hits_,
        promotions_,
        evictions_,
        pinned_skips_,
    };
  }

private:
  enum class Queue : uint8_t { Small, Main };

  struct Node {
    Key key;
    Value value;
    size_t bytes;
    Queue queue;
    mutable std::atomic<uint8_t> freq;

    Node(const Key &k, Value &&v, size_t b, Queue q) :
        key(k), value(std::move(v)), bytes(b), queue(q), freq(0) {}
  };

  using List = std::list<Node>;
  using ListIter = typename List::iterator;
  using GhostList = std::list<Key>;
  using GhostIter = typename GhostList::iterator;

  static void
  bump_freq(const Node &node) {
    uint8_t cur = node.freq.load(std::memory_order_relaxed);
    while (cur < kMaxFreq &&
           !node.freq.compare_exchange_weak(
               cur, static_cast<uint8_t>(cur + 1), std::memory_order_relaxed, std::memory_order_relaxed
           )) {
    }
  }

  bool
  consume_ghost(const Key &key) {
    auto git = ghost_index_.find(key);
    if (git == ghost_index_.end())
      return false;
    ghost_.erase(git->second);
    ghost_index_.erase(git);
    ghost_hits_++;
    return true;
  }

  void
  push_ghost(const Key &key) {
    if (ghost_cap_ == 0)
      return;
    if (auto git = ghost_index_.find(key); git != ghost_index_.end()) {
      ghost_.splice(ghost_.begin(), ghost_, git->second);
      return;
    }
    while (ghost_.size() >= ghost_cap_) {
      ghost_index_.erase(ghost_.back());
      ghost_.pop_back();
    }
    ghost_.push_front(key);
    ghost_index_.emplace(ghost_.front(), ghost_.begin());
  }

  bool
  small_at_or_over_target() const {
    if (small_.empty())
      return false;
    if (small_.size() >= small_cap_)
      return true;
    if (small_byte_cap_ > 0 && small_bytes_ >= small_byte_cap_)
      return true;
    return false;
  }

  bool
  main_over_target() const {
    if (main_.empty())
      return false;
    if (main_cap_ > 0 && main_.size() > main_cap_)
      return true;
    if (main_byte_cap_ > 0 && main_bytes_ > main_byte_cap_)
      return true;
    return false;
  }

  bool
  needs_eviction_for_admission(size_t incoming_bytes) const {
    if (index_.size() >= max_entries_)
      return true;
    if (max_bytes_ > 0 && total_bytes_ + incoming_bytes > max_bytes_)
      return true;
    return false;
  }

  void
  evict_for_admission(size_t incoming_bytes) {
    while (needs_eviction_for_admission(incoming_bytes)) {
      if (!evict_one(nullptr))
        break;
    }
  }

  bool
  is_protected(const Node &node, const Key *skip_key) const {
    if (skip_key && Equal{}(node.key, *skip_key))
      return true;
    if (can_evict_ && !can_evict_(node.value))
      return true;
    return false;
  }

  bool
  evict_one(const Key *skip_key) {
    if (small_at_or_over_target() || main_.empty()) {
      if (evict_small(/*allow_main_fallback=*/true, skip_key))
        return true;
      return false;
    }
    if (evict_main(skip_key))
      return true;
    if (!small_.empty())
      return evict_small(/*allow_main_fallback=*/false, skip_key);
    return false;
  }

  bool
  evict_small(bool allow_main_fallback, const Key *skip_key) {
    size_t scan_limit = small_.size();
    for (size_t scanned = 0; scanned < scan_limit && !small_.empty(); ++scanned) {
      auto it = std::prev(small_.end());
      uint8_t f = it->freq.load(std::memory_order_relaxed);
      if (f > 0 && main_cap_ > 0) {
        it->freq.store(0, std::memory_order_relaxed);
        it->queue = Queue::Main;
        small_bytes_ -= it->bytes;
        main_bytes_ += it->bytes;
        main_.splice(main_.begin(), small_, it);
        promotions_++;
        if (main_over_target() && evict_main(skip_key))
          return true;
        continue;
      }

      if (is_protected(*it, skip_key)) {
        small_.splice(small_.begin(), small_, it);
        pinned_skips_++;
        continue;
      }

      // Cold one-hit entry: evict from Small and record key in Ghost.
      Key evicted_key = std::move(it->key);
      Value evicted_value = std::move(it->value);
      size_t evicted_bytes = it->bytes;
      index_.erase(evicted_key);
      small_bytes_ -= evicted_bytes;
      total_bytes_ -= evicted_bytes;
      small_.erase(it);
      evictions_++;
      push_ghost(evicted_key);
      if (on_evict_)
        on_evict_(evicted_key, std::move(evicted_value));
      return true;
    }

    if (allow_main_fallback && !main_.empty())
      return evict_main(skip_key);
    return false;
  }

  bool
  evict_main(const Key *skip_key) {
    if (main_.empty())
      return false;

    const size_t max_steps = (static_cast<size_t>(kMaxFreq) + 1) * main_.size();
    size_t consecutive_protected = 0;

    for (size_t step = 0; step < max_steps && !main_.empty(); ++step) {
      auto it = std::prev(main_.end());
      if (is_protected(*it, skip_key)) {
        main_.splice(main_.begin(), main_, it);
        pinned_skips_++;
        if (++consecutive_protected >= main_.size())
          return false;
        continue;
      }

      consecutive_protected = 0;
      uint8_t f = it->freq.load(std::memory_order_relaxed);
      if (f > 0) {
        it->freq.store(static_cast<uint8_t>(f - 1), std::memory_order_relaxed);
        main_.splice(main_.begin(), main_, it);
        continue;
      }

      // Main eviction does not enter Ghost per S3-FIFO specification.
      Key evicted_key = std::move(it->key);
      Value evicted_value = std::move(it->value);
      size_t evicted_bytes = it->bytes;
      index_.erase(evicted_key);
      main_bytes_ -= evicted_bytes;
      total_bytes_ -= evicted_bytes;
      main_.erase(it);
      evictions_++;
      if (on_evict_)
        on_evict_(evicted_key, std::move(evicted_value));
      return true;
    }
    return false;
  }

  size_t max_entries_;
  size_t small_cap_;
  size_t main_cap_;
  size_t ghost_cap_;
  size_t max_bytes_;
  size_t small_byte_cap_;
  size_t main_byte_cap_;

  size_t small_bytes_ = 0;
  size_t main_bytes_ = 0;
  size_t total_bytes_ = 0;

  List small_;
  List main_;
  std::unordered_map<Key, ListIter, Hash, Equal> index_;

  GhostList ghost_;
  std::unordered_map<Key, GhostIter, Hash, Equal> ghost_index_;

  CanEvictFn can_evict_;
  OnEvictFn on_evict_;

  mutable std::atomic<uint64_t> hits_{0};
  mutable std::atomic<uint64_t> misses_{0};
  uint64_t ghost_hits_ = 0;
  uint64_t promotions_ = 0;
  uint64_t evictions_ = 0;
  uint64_t pinned_skips_ = 0;
};

} // namespace mullion
