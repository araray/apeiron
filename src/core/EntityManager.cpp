// src/core/EntityManager.cpp
// ============================================================================
// Apeiron — Entity Manager Implementation
// ============================================================================

#include "apeiron/core/EntityManager.hpp"
#include "apeiron/core/Superblock.hpp"

#include <algorithm> // std::reverse
#include <bit>       // std::countr_zero (C++20), std::popcount
#include <cstring>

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
  // reallocates during the fill.
  const auto *words = reinterpret_cast<const uint64_t *>(bitmask_);
  const uint64_t num_words = (capacity_ + 63) / 64;
  uint64_t holes = 0;
  for (uint64_t w = 0; w < num_words; ++w) {
    holes += static_cast<uint64_t>(std::popcount(~words[w]));
  }
  const uint64_t tail_bits = capacity_ % 64;
  if (tail_bits != 0) {
    holes -= 64 - tail_bits; // Over-capacity bits in the final word.
  }
  free_stack_.reserve(holes);

  for (uint64_t w = 0; w < num_words; ++w) {
    uint64_t free_bits = ~words[w]; // Zero bits are holes.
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
}

// ---- Bitmask helpers ------------------------------------------------------

void EntityManager::set_bit(EntityId id) noexcept {
  bitmask_[id / 8] |= static_cast<uint8_t>(1u << (id % 8));
}

void EntityManager::clear_bit(EntityId id) noexcept {
  bitmask_[id / 8] &= static_cast<uint8_t>(~(1u << (id % 8)));
}

bool EntityManager::test_bit(EntityId id) const noexcept {
  return (bitmask_[id / 8] & static_cast<uint8_t>(1u << (id % 8))) != 0;
}

EntityId EntityManager::find_first_free(EntityId hint) const noexcept {
  // Scan 64-bit words for the first word that isn't all-ones.
  const auto *words = reinterpret_cast<const uint64_t *>(bitmask_);
  uint64_t num_words = (capacity_ + 63) / 64;
  uint64_t start_word = hint / 64;

  for (uint64_t w = start_word; w < num_words; ++w) {
    uint64_t bits = words[w];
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
    uint64_t bits = words[w];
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
  if (sb_->entity_count >= capacity_) {
    return std::nullopt;
  }

  // Strategy: prefer the free stack (O(1) LIFO reuse), fall back to
  // first-fit bitmask scan.
  EntityId id = kInvalidEntity;

  while (!free_stack_.empty()) {
    id = free_stack_.back();
    free_stack_.pop_back();
    if (!test_bit(id)) {
      break; // Valid recycled ID
    }
    // Stale entry (already alive) — discard and keep popping.
    id = kInvalidEntity;
  }

  if (id == kInvalidEntity) {
    id = find_first_free();
    if (id == kInvalidEntity) {
      return std::nullopt; // Truly full
    }
  }

  set_bit(id);
  sb_->entity_count++;
  sb_->free_list_head =
      free_stack_.empty() ? kInvalidEntity : free_stack_.back();
  return id;
}

bool EntityManager::destroy(EntityId id) {
  if (id >= capacity_ || !test_bit(id)) {
    return false;
  }

  clear_bit(id);
  sb_->entity_count--;

  // Push onto the free stack; free_list_head mirrors the top for
  // observability.
  free_stack_.push_back(id);
  sb_->free_list_head = id;

  return true;
}

// ---- Queries --------------------------------------------------------------

bool EntityManager::is_alive(EntityId id) const noexcept {
  if (id >= capacity_) {
    return false;
  }
  return test_bit(id);
}

uint64_t EntityManager::count() const noexcept { return sb_->entity_count; }

} // namespace apeiron::core
