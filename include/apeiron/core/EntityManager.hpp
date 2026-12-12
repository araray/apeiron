// include/apeiron/core/EntityManager.hpp
// ============================================================================
// Apeiron — Entity Manager
// ============================================================================
//
// Manages entity lifecycle (allocate, destroy, query alive status) via a
// compact bitmask stored in the arena's bitmask region.
//
// Design:
//   - Each entity is a 64-bit index (EntityId).
//   - Alive/dead status is tracked in a bitset: bit N = 1 means entity N
//     is alive.
//   - Allocation pops recycled IDs from a heap-side LIFO free stack
//     (O(1) reuse); when the stack is empty it falls back to a
//     first-fit scan of the bitmask.
//   - The bitmask and the free-stack top (superblock free_list_head,
//     observability only) live inside the mmap'd arena, so liveness
//     state persists across process restarts. The stack itself is
//     transient: it is rebuilt from the bitmask on open when the arena
//     has live entities.
//
// Thread safety: NOT thread-safe. The HyperArena is expected to serialize
// mutation operations externally (single-writer model).
//
// ============================================================================

#pragma once

#include "apeiron/core/Types.hpp"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <vector>

namespace apeiron::core {

// Forward declaration
struct Superblock;

/// Manages entity allocation using a bitmask stored in the arena.
///
/// This class does NOT own memory — it operates on raw pointers into the
/// memory-mapped arena. The caller (HyperArena) is responsible for
/// ensuring the pointers remain valid.
class EntityManager {
public:
    /// Construct from arena pointers.
    ///
    /// @param sb       Pointer to the arena superblock (for entity_count and free_list_head).
    /// @param bitmask  Pointer to the start of the bitmask region.
    /// @param capacity Maximum number of entities (from superblock).
    EntityManager(Superblock* sb, uint8_t* bitmask, uint64_t capacity) noexcept;

    // -- Allocation ---------------------------------------------------------

    /// Allocate a new entity. Returns the EntityId of the newly alive entity,
    /// or std::nullopt if the arena is full.
    [[nodiscard]] std::optional<EntityId> allocate();

    /// Destroy an entity, marking it dead and returning its ID to the free list.
    /// @returns true if the entity was alive and is now destroyed.
    bool destroy(EntityId id);

    // -- Queries ------------------------------------------------------------

    /// Returns true if the given entity ID is currently alive.
    [[nodiscard]] bool is_alive(EntityId id) const noexcept;

    /// Number of currently live entities.
    [[nodiscard]] uint64_t count() const noexcept;

    /// Maximum entity capacity.
    [[nodiscard]] uint64_t capacity() const noexcept { return capacity_; }

    // -- Iteration ----------------------------------------------------------

    /// Invoke `fn(EntityId)` for each alive entity.
    /// The callback must not allocate or destroy entities during iteration.
    template <typename Fn>
    void for_each_alive(Fn&& fn) const {
        // Iterate over the bitmask 64 bits at a time using popcount tricks.
        const auto* words = reinterpret_cast<const uint64_t*>(bitmask_);
        uint64_t num_words = (capacity_ + 63) / 64;
        for (uint64_t w = 0; w < num_words; ++w) {
            uint64_t bits = words[w];
            while (bits != 0) {
                // Find lowest set bit
                int bit_pos = __builtin_ctzll(bits);
                EntityId id = w * 64 + static_cast<uint64_t>(bit_pos);
                if (id < capacity_) {
                    fn(id);
                }
                bits &= bits - 1; // Clear lowest set bit
            }
        }
    }

private:
    Superblock* sb_;
    uint8_t*    bitmask_;
    uint64_t    capacity_;

    /// Heap-side LIFO stack of recycled IDs (transient — not arena
    /// memory). Back is the top; superblock free_list_head mirrors it.
    std::vector<EntityId> free_stack_;

    // ---- Bitmask helpers --------------------------------------------------
    void set_bit(EntityId id) noexcept;
    void clear_bit(EntityId id) noexcept;
    [[nodiscard]] bool test_bit(EntityId id) const noexcept;

    /// Scan for the first zero bit starting from `hint`.
    /// Returns kInvalidEntity if none found.
    [[nodiscard]] EntityId find_first_free(EntityId hint = 0) const noexcept;

    /// Rebuild the free stack from the bitmask (all zero bits / holes),
    /// lowest IDs first. Used on open when the arena has live entities.
    void rebuild_free_stack();
};

} // namespace apeiron::core
