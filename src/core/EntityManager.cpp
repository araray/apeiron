// src/core/EntityManager.cpp
// ============================================================================
// Apeiron — Entity Manager Implementation
// ============================================================================

#include "apeiron/core/EntityManager.hpp"
#include "apeiron/core/Superblock.hpp"

#include <bit>       // std::countr_zero (C++20), std::popcount
#include <cstring>

namespace apeiron::core {

// ---- Portable bit intrinsics ----------------------------------------------
// C++20 <bit> provides std::countr_zero which maps to ctz/tzcnt/rbit+clz.

namespace {

/// Count trailing zeros in a 64-bit word. Undefined if val == 0.
inline int ctz64(uint64_t val) noexcept {
    return std::countr_zero(val);
}

} // anonymous namespace

// ---- Construction ---------------------------------------------------------

EntityManager::EntityManager(Superblock* sb, uint8_t* bitmask, uint64_t capacity) noexcept
    : sb_(sb)
    , bitmask_(bitmask)
    , capacity_(capacity)
{}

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
    const auto* words = reinterpret_cast<const uint64_t*>(bitmask_);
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

    // Strategy: prefer free-list (O(1)), fall back to bitmask scan.
    EntityId id = kInvalidEntity;

    if (sb_->free_list_head != kInvalidEntity) {
        // Pop from free list.
        // The free list is stored as a linked list using the bitmask region
        // itself: when an entity is freed, we store the "next free" pointer
        // in the first 8 bytes of where its component data would go.
        // For simplicity in Phase 1a, we use a simpler approach:
        // the free_list_head is just the last-destroyed ID, and we fall
        // back to scanning if it's already re-allocated.
        id = sb_->free_list_head;
        sb_->free_list_head = kInvalidEntity; // Single-entry free list for now
        if (test_bit(id)) {
            // Already alive (stale free-list entry) — fall back to scan
            id = kInvalidEntity;
        }
    }

    if (id == kInvalidEntity) {
        id = find_first_free();
        if (id == kInvalidEntity) {
            return std::nullopt; // Truly full
        }
    }

    set_bit(id);
    sb_->entity_count++;
    return id;
}

bool EntityManager::destroy(EntityId id) {
    if (id >= capacity_ || !test_bit(id)) {
        return false;
    }

    clear_bit(id);
    sb_->entity_count--;

    // Push onto the single-entry free list (simple for Phase 1a).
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

uint64_t EntityManager::count() const noexcept {
    return sb_->entity_count;
}

} // namespace apeiron::core
