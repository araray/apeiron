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
// Thread safety (within one process):
//   Safe to call concurrently from any number of threads:
//     - allocate() — the liveness bit is claimed with an atomic
//       fetch_or on the 64-bit word holding it (std::atomic_ref), so a
//       slot is never handed to two threads; a lost claim simply retries.
//     - destroy() — the bit is released with an atomic fetch_and; only
//       the thread that flips a set bit to clear pushes the ID onto the
//       free stack, so a slot never enters the stack twice.
//     - is_alive() / count() / for_each_alive() — lock-free reads
//       (atomic loads of bitmask words and the entity_count counter).
//   Synchronization notes:
//     - The heap-side free stack is guarded by a small mutex covering
//       only push/pop; the bit claim/release itself stays lock-free.
//     - entity_count (superblock) is an atomic counter
//       (fetch_add/fetch_sub via std::atomic_ref); it always equals
//       the number of set liveness bits once in-flight calls settle.
//     - After destroy(id) returns, the ID may be reused immediately by
//       another thread's allocate().
//   Still requires external serialization:
//     - Construction / reopen (rebuild_free_stack) is single-threaded
//       (the arena open path); the manager must not be used while the
//       arena is being resized (a remap moves the mmap base, so the
//       stored pointers would dangle).
//     - Allocating/destroying an entity does not synchronize the
//       component-array writes for that entity — writers to the same
//       entity's components still need their own coordination.
//
// ============================================================================

#pragma once

#include "apeiron/core/Types.hpp"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <mutex>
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

    /// Make the next allocations hand out free ids lowest first (the order
    /// a fresh open uses), whatever order earlier destroy() calls pushed
    /// them in. An appending ingest calls this so a run over live ids
    /// 0..N-1 receives N, N+1, … (spec v1.1 STO-01). Requires external
    /// serialization: no concurrent allocate() or destroy().
    void reorder_free_ids_lowest_first() { rebuild_free_stack(); }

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
    /// Lock-free (atomic word loads); may race with concurrent
    /// allocation/destruction — a snapshot walk, not a point-in-time one.
    template <typename Fn>
    void for_each_alive(Fn&& fn) const {
        // Iterate over the bitmask 64 bits at a time using popcount tricks.
        // The pointee is non-const even through a const EntityManager
        // (the member is `uint8_t*`), so an atomic_ref can bind to it.
        auto* words = reinterpret_cast<uint64_t*>(bitmask_);
        uint64_t num_words = (capacity_ + 63) / 64;
        for (uint64_t w = 0; w < num_words; ++w) {
            std::atomic_ref<uint64_t> word(words[w]);
            uint64_t bits = word.load();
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

    /// Set by HyperArena on a read-only mapping: allocate() and destroy()
    /// then throw std::runtime_error instead of writing into it (SIGSEGV).
    void set_read_only(bool ro) noexcept { read_only_ = ro; }

private:
    bool read_only_ = false;
    Superblock* sb_;
    uint8_t*    bitmask_;
    uint64_t    capacity_;

    /// Heap-side LIFO stack of recycled IDs (transient — not arena
    /// memory). Back is the top; superblock free_list_head mirrors it.
    /// Pushes/pops are serialized by this mutex; the liveness-bit claim
    /// itself is lock-free (atomic fetch_or), so the mutex is held only
    /// for the O(1) vector operations.
    std::vector<EntityId> free_stack_;
    std::mutex free_stack_mutex_;

    // ---- Bitmask helpers --------------------------------------------------
    //
    // The bitmask is accessed as 64-bit words through std::atomic_ref.
    // The region is 64-byte aligned (pinned by the superblock layout) and
    // the arena format is little-endian, so bit N of the byte-packed
    // mask is bit (N % 64) of word (N / 64). No on-disk change is
    // involved — only the access width.

    /// The 64-bit word holding entity `id`'s liveness bit. The pointee is
    /// non-const even through a const EntityManager (the member is
    /// `uint8_t*`), which is what lets an atomic_ref bind to it from
    /// const readers.
    [[nodiscard]] uint64_t* bitmask_word(EntityId id) const noexcept {
        return reinterpret_cast<uint64_t*>(bitmask_) + static_cast<std::size_t>(id / 64);
    }

    /// The mask for entity `id`'s bit within its word.
    [[nodiscard]] static uint64_t bit_mask(EntityId id) noexcept {
        return uint64_t{1} << (id % 64);
    }

    /// Atomically claim the liveness bit (fetch_or). Returns false when the
    /// bit was already set — the caller lost the race or popped a stale
    /// stack entry.
    [[nodiscard]] bool claim_bit(EntityId id) noexcept;

    /// Atomically release the liveness bit (fetch_and). Returns false
    /// when the bit was already clear (double destroy / never allocated).
    [[nodiscard]] bool release_bit(EntityId id) noexcept;

    /// Lock-free read of the liveness bit.
    [[nodiscard]] bool test_bit(EntityId id) const noexcept;

    /// Scan for the first zero bit starting from `hint`.
    /// Returns kInvalidEntity if none found.
    [[nodiscard]] EntityId find_first_free(EntityId hint = 0) const noexcept;

    /// Publish the free-stack top to superblock free_list_head
    /// (observability). Caller must hold free_stack_mutex_.
    void publish_free_head_locked() noexcept;

    /// Rebuild the free stack from the bitmask (all zero bits / holes),
    /// lowest IDs first. Used on open when the arena has live entities.
    /// Side-effect free with respect to arena memory: open may attach a
    /// read-only (PROT_READ) mapping, so this fills only the heap-side
    /// stack; free_list_head is refreshed by push/pop on writable
    /// sessions, as it always was.
    void rebuild_free_stack();
};

} // namespace apeiron::core
