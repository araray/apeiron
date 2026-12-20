// src/core/EntityManager.cpp
// ============================================================================
// Apeiron — Entity Manager Implementation
// ============================================================================
//
// Concurrency (T2-04): the liveness bitmask is claimed/released with
// atomic fetch_or/fetch_and on its 64-bit words (std::atomic_ref), the
// superblock's entity_count is an atomic counter, and the recycled-ID
// free stack is serialized by a small mutex covering only push/pop. See
// the header for the full contract.
//
// ============================================================================

#include "apeiron/core/EntityManager.hpp"
#include "apeiron/core/Superblock.hpp"

#include <algorithm> // std::reverse
#include <bit>       // std::countr_zero (C++20), std::popcount
#include <cstring>
#include <stdexcept>

namespace apeiron::core {

// ---- Portable bit intrinsics ----------------------------------------------
// C++20 <bit> provides std::countr_zero which maps to ctz/tzcnt/rbit+clz.

namespace {

/// Count trailing zeros in a 64-bit word. Undefined if val == 0.
inline int ctz64(uint64_t val) noexcept { return std::countr_zero(val); }

} // anonymous namespace

// ---- Construction ---------------------------------------------------------

EntityManager::EntityManager(Superblock *sb, uint8_t *bitmask,
                             uint64_t capacity) noexcept
    : sb_(sb), bitmask_(bitmask), capacity_(capacity) {
  // Reopen path: an existing arena with live entities may carry holes
  // from previous sessions — preload them so recycled IDs are
  // immediately reusable. Fresh (or fully drained) arenas start with an
  // empty stack; the first-fit scan hands out those IDs anyway.
  if (sb_->entity_count > 0) {
    rebuild_free_stack();
  }
}

void EntityManager::rebuild_free_stack() {
  free_stack_.clear();

  // Count holes first so the stack can be reserved up front — the
  // constructor is noexcept, and a pre-reserved vector never
  // reallocates during the fill. The pointee is non-const (bitmask_ is
  // uint8_t*), which is what lets an atomic_ref bind to the words.
  auto *words = reinterpret_cast<uint64_t *>(bitmask_);
  const uint64_t num_words = (capacity_ + 63) / 64;
  uint64_t holes = 0;
  for (uint64_t w = 0; w < num_words; ++w) {
    std::atomic_ref<uint64_t> word(words[w]);
    holes += static_cast<uint64_t>(std::popcount(~word.load()));
  }
  const uint64_t tail_bits = capacity_ % 64;
  if (tail_bits != 0) {
    holes -= 64 - tail_bits; // Over-capacity bits in the final word.
  }
  free_stack_.reserve(holes);

  for (uint64_t w = 0; w < num_words; ++w) {
    std::atomic_ref<uint64_t> word(words[w]);
    uint64_t free_bits = ~word.load(); // Zero bits are holes.
    while (free_bits != 0) {
      int bit_pos = ctz64(free_bits);
      EntityId id = w * 64 + static_cast<uint64_t>(bit_pos);
      if (id < capacity_) {
        free_stack_.push_back(id);
      }
      free_bits &= free_bits - 1;
    }
  }
  // Reverse so the lowest IDs pop first (consistent with first-fit).
  std::reverse(free_stack_.begin(), free_stack_.end());

  // No superblock writes here: open may be read-only (PROT_READ mapping),
  // and the historical on-disk behavior leaves free_list_head untouched
  // on reopen — push/pop refresh it on writable sessions.
}

// ---- Bitmask helpers ------------------------------------------------------

bool EntityManager::claim_bit(EntityId id) noexcept {
  std::atomic_ref<uint64_t> word(*bitmask_word(id));
  const uint64_t mask = bit_mask(id);
  return (word.fetch_or(mask) & mask) == 0;
}

bool EntityManager::release_bit(EntityId id) noexcept {
  std::atomic_ref<uint64_t> word(*bitmask_word(id));
  const uint64_t mask = bit_mask(id);
  return (word.fetch_and(~mask) & mask) != 0;
}

bool EntityManager::test_bit(EntityId id) const noexcept {
  std::atomic_ref<uint64_t> word(*bitmask_word(id));
  return (word.load() & bit_mask(id)) != 0;
}

void EntityManager::publish_free_head_locked() noexcept {
  std::atomic_ref<uint64_t> head(sb_->free_list_head);
  head.store(free_stack_.empty() ? kInvalidEntity : free_stack_.back());
}

EntityId EntityManager::find_first_free(EntityId hint) const noexcept {
  // Scan 64-bit words for the first word that isn't all-ones. Words are
  // read atomically; a bit found free may be claimed concurrently before
  // the caller gets it — allocate() re-verifies with fetch_or. The
  // pointee stays non-const (bitmask_ is uint8_t*), so the atomic_ref
  // can bind even from this const method.
  auto *words = reinterpret_cast<uint64_t *>(bitmask_);
  uint64_t num_words = (capacity_ + 63) / 64;
  uint64_t start_word = hint / 64;

  for (uint64_t w = start_word; w < num_words; ++w) {
    std::atomic_ref<uint64_t> word(words[w]);
    uint64_t bits = word.load();
    if (bits != ~uint64_t{0}) {
      // There's at least one zero bit — invert and find first set bit.
      uint64_t free_bits = ~bits;
      int bit_pos = ctz64(free_bits);
      EntityId id = w * 64 + static_cast<uint64_t>(bit_pos);
      if (id < capacity_) {
        return id;
      }
    }
  }

  // Wrap around: scan from 0 to start_word if we started mid-way.
  for (uint64_t w = 0; w < start_word; ++w) {
    std::atomic_ref<uint64_t> word(words[w]);
    uint64_t bits = word.load();
    if (bits != ~uint64_t{0}) {
      uint64_t free_bits = ~bits;
      int bit_pos = ctz64(free_bits);
      EntityId id = w * 64 + static_cast<uint64_t>(bit_pos);
      if (id < capacity_) {
        return id;
      }
    }
  }

  return kInvalidEntity;
}

// ---- Allocation -----------------------------------------------------------

std::optional<EntityId> EntityManager::allocate() {
  if (read_only_) throw std::runtime_error("EntityManager::allocate: arena is read-only");
  const auto count_ref = std::atomic_ref<uint64_t>(sb_->entity_count);
  if (count_ref.load() >= capacity_) {
    return std::nullopt;
  }

  // Strategy: prefer the free stack (O(1) LIFO reuse), fall back to a
  // first-fit bitmask scan. Whichever source produces a candidate, the
  // liveness bit is claimed atomically (fetch_or): if another thread
  // claimed the same slot first, this thread discards it and retries —
  // a slot can never be handed out twice.
  for (;;) {
    EntityId id = kInvalidEntity;

    // Recycled-ID pop. Stale entries (bit already set — the ID was
    // concurrently re-claimed between its release and this pop) are
    // discarded under the same lock.
    {
      std::lock_guard<std::mutex> lock(free_stack_mutex_);
      while (!free_stack_.empty()) {
        EntityId top = free_stack_.back();
        free_stack_.pop_back();
        if (!test_bit(top)) {
          id = top;
          break;
        }
      }
      publish_free_head_locked();
    }

    if (id == kInvalidEntity) {
      id = find_first_free();
    }

    if (id == kInvalidEntity) {
      // No visible free slot. Either the arena is genuinely full, or a
      // concurrent destroy is mid-flight (bit already released, stack push
      // not yet visible). Re-check the exact counter before giving up;
      // otherwise retry — the in-flight push will surface.
      if (count_ref.load() >= capacity_) {
        return std::nullopt;
      }
      continue;
    }

    if (claim_bit(id)) {
      count_ref.fetch_add(1);
      return id;
    }
    // Lost the claim race — another thread took this slot. Retry.
  }
}

bool EntityManager::destroy(EntityId id) {
  if (id >= capacity_) {
    return false;
  }
  if (read_only_) throw std::runtime_error("EntityManager::destroy: arena is read-only");

  // Release the bit first, atomically: only the caller that observes the
  // bit set continues, so a slot never enters the free stack twice. The
  // slot becomes claimable the moment the bit flips — the stack push
  // below merely publishes it for the O(1) reuse path.
  if (!release_bit(id)) {
    return false;
  }

  std::atomic_ref<uint64_t> count(sb_->entity_count);
  count.fetch_sub(1);

  {
    std::lock_guard<std::mutex> lock(free_stack_mutex_);
    free_stack_.push_back(id);
    publish_free_head_locked();
  }

  return true;
}

// ---- Queries --------------------------------------------------------------

bool EntityManager::is_alive(EntityId id) const noexcept {
  if (id >= capacity_) {
    return false;
  }
  return test_bit(id);
}

uint64_t EntityManager::count() const noexcept {
  return std::atomic_ref<uint64_t>(sb_->entity_count).load();
}

} // namespace apeiron::core
