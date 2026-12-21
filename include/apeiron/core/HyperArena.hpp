// include/apeiron/core/HyperArena.hpp
// ============================================================================
// Apeiron — HyperArena (Top-Level Arena Manager)
// ============================================================================
//
// The HyperArena is the central data store for Apeiron. It:
//   1. Opens (or creates) a memory-mapped arena file.
//   2. Initializes or validates the Superblock.
//   3. Provides access to the EntityManager and ComponentRegistry.
//   4. Manages the blob heap for variable-length text storage.
//
// Usage:
//   ArenaOptions opts { .path = "knowledge.aprn", .size_mb = 256, .entity_capacity = 1'000'000 };
//   HyperArena arena(opts);
//   auto eid = arena.entities().allocate();
//   auto comp_id = arena.components().register_component<VectorComponent>("Vector");
//   auto* vec = arena.components().get<VectorComponent>(comp_id, *eid);
//
// ============================================================================

#pragma once

#include "apeiron/core/ComponentRegistry.hpp"
#include "apeiron/core/EntityManager.hpp"
#include "apeiron/core/Superblock.hpp"
#include "apeiron/core/Types.hpp"
#include "apeiron/core/WriteJournal.hpp"
#include "apeiron/platform/MemoryMap.hpp"

#include <cstddef>
#include <filesystem>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>

namespace apeiron::core {

/// Configuration for creating/opening an arena.
/// Largest arena a new file may ask for (64 TiB): size_mb * 2^20 then stays
/// far from the top of size_t.
inline constexpr std::size_t kMaxArenaSizeMiB = std::size_t{1} << 26;
/// Largest entity capacity a new file may ask for: the bitmask, (n + 7) / 8
/// bytes, and the typed arrays' n * element_size stay within size_t.
inline constexpr uint64_t kMaxEntityCapacity = uint64_t{1} << 40;

struct ArenaOptions {
    std::filesystem::path path;                          ///< File path
    std::size_t           size_mb = 256;                 ///< Total file size in MiB
    uint64_t              entity_capacity = kDefaultEntityCapacity; ///< Max entities
    bool                  create_if_missing = true;      ///< Create file if absent
    bool                  read_only = false;              ///< Open read-only
};

/// The top-level arena manager. Owns the MemoryMap and provides
/// EntityManager and ComponentRegistry access.
class HyperArena {
public:
    /// Open or create an arena file.
    /// @throws std::system_error on mmap failure.
    /// @throws std::runtime_error if existing file has invalid superblock.
    /// @throws std::invalid_argument if size_mb exceeds kMaxArenaSizeMiB or
    ///         entity_capacity exceeds kMaxEntityCapacity.
    explicit HyperArena(const ArenaOptions& opts);

    /// Non-copyable, movable.
    HyperArena(const HyperArena&) = delete;
    HyperArena& operator=(const HyperArena&) = delete;
    HyperArena(HyperArena&&) noexcept = default;
    HyperArena& operator=(HyperArena&&) noexcept = default;

    ~HyperArena() = default;

    // -- Sub-system access --------------------------------------------------

    /// Access the entity manager (allocation, destruction, queries).
    [[nodiscard]] EntityManager&       entities()       { return *entities_; }
    [[nodiscard]] const EntityManager& entities() const { return *entities_; }

    /// Access the component registry (register types, get data pointers).
    [[nodiscard]] ComponentRegistry&       components()       { return *components_; }
    [[nodiscard]] const ComponentRegistry& components() const { return *components_; }

    /// Access the superblock (metadata) — read-only.
    [[nodiscard]] const Superblock& superblock() const { return *sb_; }

    /// Access the superblock (metadata) — mutable (for writing extended fields).
    [[nodiscard]] Superblock& superblock() { return *sb_; }

    // -- Blob heap ----------------------------------------------------------

    /// Append variable-length data to the blob heap.
    /// @returns Offset within the blob heap, or std::nullopt if heap is full.
    [[nodiscard]] std::optional<uint64_t> blob_append(std::span<const std::byte> data);

    /// Convenience overload for string data.
    [[nodiscard]] std::optional<uint64_t> blob_append(std::string_view text);

    /// Pad the blob heap with zero bytes until its used length is a
    /// multiple of kBlobBlockAlignment, so a block appended next (a vector
    /// block) is aligned in memory: the heap starts on a cache line of a
    /// page-aligned mapping. False when the padding does not fit.
    static constexpr uint32_t kBlobBlockAlignment = 64;
    [[nodiscard]] bool blob_align();

    /// Bytes blob_append() can still take (the heap stops short of a backup
    /// superblock page carved from its tail). Appends are unpadded, so a
    /// writer needing N bytes in total fits exactly when N <= blob_free().
    [[nodiscard]] uint64_t blob_free() const noexcept;

    /// Take back appends made since the heap stood at `used` bytes (a
    /// stopped writer's unpublished blobs). Only shrinks; a larger value
    /// is ignored. Nothing may reference the released bytes.
    void blob_rewind(uint64_t used) noexcept {
        if (used < sb_->blob_heap_used) sb_->blob_heap_used = used;
    }

    /// Read data from the blob heap.
    /// @returns Span of bytes at the given offset and length.
    [[nodiscard]] std::span<const std::byte> blob_read(uint64_t offset, uint32_t length) const;

    /// Read a string from the blob heap.
    [[nodiscard]] std::string_view blob_read_string(uint64_t offset, uint32_t length) const;

    /// Largest embedding dimension an arena's vectors take (ingest.embedding_dim).
    static constexpr uint32_t kMaxVectorDim = uint32_t{1} << 20;

    /// "" when `dim` can address this arena's vectors: 1 to kMaxVectorDim,
    /// and the arena's own dimension when it records one. Otherwise why not.
    [[nodiscard]] std::string vector_dim_problem(uint32_t dim) const;

    /// The blob offset of entity `id`'s vector of `dim` floats (the
    /// entity-indexed layout at vector_base_offset), or nullopt when the
    /// id is past the capacity or the offset would wrap: base + id * dim * 4
    /// wrapped for ids near 2^59 and read vector 0.
    [[nodiscard]] std::optional<uint64_t> vector_offset(EntityId id, uint32_t dim) const noexcept;

    /// Entity `id`'s vector of `dim` floats inside the heap, or nullptr
    /// (offset refused, or the bytes past the used heap). Does not check
    /// `dim` against the arena: use vector_dim_problem first.
    [[nodiscard]] const float* vector_of(EntityId id, uint32_t dim) const noexcept;

    // -- Graph region -------------------------------------------------------

    /// The whole mapping (spec T16 write journal: saved and restored by
    /// byte range); its size is mapped_size().
    [[nodiscard]] void*       mapped_data() noexcept { return mmap_.data(); }
    [[nodiscard]] const void* mapped_data() const noexcept { return mmap_.data(); }

    /// After metadata bytes were written back into the mapping (a
    /// journal rollback): rebuild the entity free list and the component
    /// registry's counters from them.
    void reload_after_restore();

    /// What opening found: a rolled-back or discarded write journal.
    [[nodiscard]] const JournalRecovery& journal_recovery() const noexcept { return journal_recovery_; }

    /// Raw pointer to the graph region (HNSW + adjacency).
    [[nodiscard]] std::byte*       graph_base()       { return graph_base_; }
    [[nodiscard]] const std::byte* graph_base() const { return graph_base_; }

    /// Total capacity of the graph region in bytes.
    [[nodiscard]] std::size_t graph_capacity() const { return static_cast<std::size_t>(sb_->graph_size); }

    /// Currently used bytes in the graph region.
    [[nodiscard]] std::size_t graph_used() const { return static_cast<std::size_t>(sb_->graph_used); }

    /// Set the used bytes in the graph region (called by HNSWIndex during init).
    void set_graph_used(std::size_t used) { sb_->graph_used = static_cast<uint64_t>(used); }

    // -- Persistence --------------------------------------------------------

    /// Flush all dirty pages to disk.
    ///
    /// T2-02: when the copy-on-write protocol is armed (a backup superblock
    /// page exists), flush() first msyncs the data pages, then writes the
    /// backup copy at backup_sb_offset with epoch+1 and its matching
    /// checksum, msyncs it, and only then writes the primary with the same
    /// epoch+1/checksum. A crash at any point leaves at least one valid,
    /// self-consistent superblock. Legacy arenas (backup_sb_offset == 0)
    /// and read-only mappings keep the plain msync.
    void flush(bool async = false);

    /// Synchronize one byte range of the mapping to disk (no superblock
    /// flip): the edge store makes a new image durable before the
    /// superblock names it.
    void flush_range(std::size_t offset, std::size_t length) { mmap_.flush(offset, length, false); }

    /// Path of the arena file.
    [[nodiscard]] const std::filesystem::path& path() const { return mmap_.path(); }

    /// Total mapped size in bytes.
    [[nodiscard]] std::size_t mapped_size() const { return mmap_.size(); }

    // -- Resize (T2-03) -----------------------------------------------------

    /// Grow or shrink the arena file to `new_size` bytes.
    ///
    /// Only the blob heap grows: entity capacity, the bitmask, registry and
    /// dense component arrays are sized from the entity capacity fixed at
    /// creation (moving them would invalidate every persisted component
    /// pointer), and the graph region (HNSW index + persisted edge store)
    /// is untouched. The backup superblock page moves to the new file
    /// tail; the superblock flip to the new layout goes through the
    /// copy-on-write path, so a crash mid-resize always leaves a
    /// consistent file.
    ///
    /// Shrinking is refused (std::invalid_argument) when it would clip any
    /// used region or the backup page; growing is limited by the filesystem and
    /// by kMaxArenaSizeMiB. The new size must be a non-zero multiple of 4096 (the
    /// superblock page). The remap may move the mapping base — sub-system
    /// objects (EntityManager/ComponentRegistry) are re-wired
    /// internally, but external objects holding pointers into the arena
    /// (e.g. HNSWIndex) must be re-created afterwards.
    ///
    /// @throws std::runtime_error when opened read-only.
    /// @throws std::invalid_argument on a refused/invalid size.
    /// @throws std::system_error on OS-level truncate/remap failure.
    void resize(std::size_t new_size);

    /// True when the arena was opened read-only: any write into the
    /// mapping faults, so metadata maintenance (e.g. graph_used sync)
    /// must be skipped.
    [[nodiscard]] bool read_only() const noexcept {
        return mmap_.access() == platform::MapAccess::ReadOnly;
    }

private:
    platform::MemoryMap               mmap_;
    Superblock*                       sb_ = nullptr;
    std::unique_ptr<EntityManager>    entities_;
    std::unique_ptr<ComponentRegistry> components_;

    // Cached pointers into the mapped region
    std::byte* blob_base_  = nullptr;
    std::byte* graph_base_ = nullptr;
    JournalRecovery journal_recovery_{};
    /// A read-only open's shared admission (review 6ae6cee, finding 2.2):
    /// held while the mapping lives, so no in-place write begins under it.
    std::optional<ReaderLock> reader_lock_;

    // -- T2-02 crash-safe superblock internals -------------------------------

    /// CoW flip: data pages out first, then backup (epoch+1 + checksum),
    /// then the primary with the same values. No-op without a backup page.
    void flip_superblock(bool async);

    /// Legacy migration (first writable open, backup_sb_offset == 0):
    /// copy the primary to the file tail when the blob heap leaves room
    /// and publish the offset. Touches only the sb_* fields; idempotent.
    void migrate_superblock_backup();

    /// Crash recovery: consider the primary and the backup copies (the
    /// recorded offset, plus the file tail as the fallback location),
    /// restore the primary from the backup when the backup wins, and
    /// return the primary's validation error (nullptr when usable).
    /// Throws when a restore is required but the mapping is read-only.
    [[nodiscard]] const char* recover_superblock();

    /// Re-derive sb_/sub-system pointers after a remap (resize).
    void rebase_pointers();
};

} // namespace apeiron::core
