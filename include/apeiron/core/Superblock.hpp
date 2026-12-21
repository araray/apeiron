// include/apeiron/core/Superblock.hpp
// ============================================================================
// Apeiron — Superblock (Hyper-Arena File Header)
// ============================================================================
//
// The Superblock occupies the first page (4096 bytes) of the memory-mapped
// arena file. It stores:
//   - Magic number and version for format identification.
//   - Entity capacity and live count.
//   - Offsets (byte positions) to each major region in the file:
//       * Entity bitmask
//       * Component registry metadata
//       * Dense component arrays
//       * HNSW index (graph adjacency lives heap-side; see core/Graph.hpp)
//       * Blob heap (text storage)
//   - Free-list head pointer for entity recycling.
//
// Layout is fixed and ABI-stable within a given arena version.
//
// ============================================================================

#pragma once

#include "apeiron/core/Types.hpp"

#include <cstddef>
#include <cstdint>
#include <string>

namespace apeiron::core {

/// On-disk superblock at offset 0 of the arena file.
/// Must remain POD (trivially copyable) — it is read/written via raw mmap.
struct alignas(64) Superblock {
    // ---- Identification (16 bytes) ----------------------------------------
    uint32_t magic;               ///< Must equal kArenaMagic ("APRN")
    uint32_t version;             ///< Arena format version
    uint64_t creation_timestamp;  ///< Unix epoch seconds at creation time

    // ---- Entity bookkeeping (24 bytes) ------------------------------------
    uint64_t entity_capacity;     ///< Max number of entities the file can hold
    uint64_t entity_count;        ///< Number of currently live entities
    uint64_t free_list_head;      ///< Head of the recycled-ID free list
                                   ///  (kInvalidEntity if empty)

    // ---- Region offsets (96 bytes) ----------------------------------------
    uint64_t bitmask_offset;       ///< Byte offset of the entity alive-bitmask
    uint64_t bitmask_size;         ///< Size of the bitmask region in bytes.
                                   ///  Computed as ceil(entity_capacity/8)
                                   ///  rounded up to a 64-byte cache line
                                   ///  (see init_superblock); readers must
                                   ///  use this field, not recompute it.

    uint64_t registry_offset;      ///< Byte offset of the component registry
    uint64_t registry_size;        ///< Size of the registry region

    uint64_t dense_arrays_offset;  ///< Byte offset of the dense component arrays
    uint64_t dense_arrays_size;    ///< Total size allocated for dense arrays

    uint64_t graph_offset;         ///< Byte offset of the graph region (HNSW index)
    uint64_t graph_size;           ///< Total capacity of the graph region
    uint64_t graph_used;           ///< Bytes currently consumed in graph region

    uint64_t blob_heap_offset;     ///< Byte offset of the blob heap
    uint64_t blob_heap_size;       ///< Total capacity of the blob heap
    uint64_t blob_heap_used;       ///< Bytes currently consumed in blob heap

    // ---- Extended metadata (v0.6) -------------------------------------------
    // These fields occupy the first 16 bytes of what was previously reserved.
    // Older arenas (v0.5) have these zeroed, which triggers safe fallbacks:
    //   embedding_dim == 0       → read dimension from HNSW header
    //   text_offset_count == 0   → no persisted text offset table
    uint32_t embedding_dim;            ///< Embedding vector dimension (0 = use HNSW header)
    uint32_t text_offset_count;        ///< Number of entries in the text offset table
    uint64_t text_offset_table;        ///< Blob-heap byte offset of the text offset table

    // ---- Vector storage metadata -------------------------------------------
    // Occupies the first 8 bytes of the former reserved region (offset 152).
    // The arena version is unchanged (kArenaVersion == 1): legacy files read
    // 0 here, which means "vectors assumed at blob-heap offset 0".
    uint64_t vector_base_offset;       ///< Blob-heap byte offset where the vector block begins

    // ---- Graph-edge persistence (vNext, T2-01) --------------------------
    // The persisted edge store lives INSIDE the graph region, at its tail.
    // All-zero (the legacy state) means "no edge store" — the heap Graph is
    // rebuilt from HNSW on open, exactly as before. HNSW growth is capped
    // below edge_store_offset once a store exists.
    uint64_t edge_store_offset;     ///< File-absolute byte offset of the edge store (0 = absent)
    uint64_t edge_store_capacity;   ///< Bytes reserved for the edge store
    uint64_t edge_store_used;      ///< Bytes currently consumed by the edge store
    uint64_t edge_count;           ///< Number of persisted edge records

    // ---- Crash-safe superblock (vNext, T2-02) ----------------------------
    // Copy-on-write flip protocol: flush() writes the backup copy at
    /// backup_sb_offset with epoch+1 and checksum first, then flips the
    /// primary. All-zero = no CoW yet (legacy or fresh arena).
    uint64_t sb_epoch;              ///< Monotonic flip epoch (0 = never flipped)
    uint64_t sb_checksum;           ///< Checksum of the primary superblock (0 = unchecked)
    uint64_t backup_sb_offset;       ///< File-absolute offset of the backup superblock page (0 = none)

    uint32_t edge_record_size;       ///< Bytes per persisted edge record (24 when a store exists, else 0)
    uint32_t sb_flags;                ///< Superblock flags (kSbFlag*; legacy files: 0)

    // ---- Lineage binding (spec ING-04; review 7fea3c6 finding 06) ---------
    // The first 8 bytes of the SHA-256 of `<arena>.lineage.jsonl` as the
    // last recorded run left it (never 0 when set). 0 = never bound: legacy
    // files and arenas no run has recorded into. A companion whose digest
    // differs is not this arena's lineage (copied, edited, or stale), and
    // an append treats it as unknown. Older builds copy the superblock
    // whole and ignore the field.
    uint64_t lineage_digest;

    // ---- Arena identity (spec ID-04) ----------------------------------------
    // 128 random bits drawn when the arena is created; a legacy file (all
    // zero) is assigned one on its first writable session open. A reference
    // made outside a view is (arena identity, generation, entity,
    // incarnation): the identity tells two arenas apart even when their
    // entity ids and incarnations coincide. Copies of the file share it.
    uint8_t arena_id[16];

    // ---- Edge store image (review 6ae6cee, finding 2.4) ---------------------
    // A save writes the new records beside the live ones and then moves
    // these fields, so an interrupted save leaves the previous image
    // whole. edge_store_image is the byte offset of the live records within
    // the store (0 on older files); edge_store_digest the first 8 bytes of
    // the SHA-256 of the record count and the live records (0 = none: older
    // files), checked before a graph built from them is shown. Every save
    // stamps version 3, which older builds refuse.
    uint64_t edge_store_image;
    uint64_t edge_store_digest;

    // ---- Reserved (padding to fill 4096 bytes) ----------------------------
    // 16 + 24 + 96 + 16 + 8 + 32 + 24 + 8 + 8 + 16 + 16 = 264
    uint8_t reserved[4096 - 264];
};

static_assert(sizeof(Superblock) == 4096,
              "Superblock must be exactly one 4K page");
static_assert(alignof(Superblock) == 64,
              "Superblock must be cache-line aligned");
static_assert(offsetof(Superblock, vector_base_offset) == 152,
              "vector_base_offset must live at byte offset 152 (former reserved space)");
static_assert(offsetof(Superblock, edge_store_offset) == 160,
              "edge_store_offset must live at byte offset 160");
static_assert(offsetof(Superblock, sb_epoch) == 192,
              "sb_epoch must live at byte offset 192");
static_assert(offsetof(Superblock, backup_sb_offset) == 208,
              "backup_sb_offset must live at byte offset 208");
static_assert(offsetof(Superblock, edge_record_size) == 216,
              "edge_record_size must live at byte offset 216");
static_assert(offsetof(Superblock, sb_flags) == 220,
              "sb_flags must live at byte offset 220");
static_assert(offsetof(Superblock, lineage_digest) == 224,
              "lineage_digest must live at byte offset 224 (former reserved space)");
static_assert(offsetof(Superblock, arena_id) == 232,
              "arena_id must live at byte offset 232 (former reserved space)");
static_assert(offsetof(Superblock, edge_store_image) == 248,
              "edge_store_image must live at byte offset 248 (former reserved space)");
static_assert(offsetof(Superblock, edge_store_digest) == 256,
              "edge_store_digest must live at byte offset 256 (former reserved space)");

/// Draw a fresh nonzero arena identity into sb.arena_id.
void assign_arena_id(Superblock& sb);

/// The arena identity as 32 lowercase hex digits; empty when unassigned.
[[nodiscard]] std::string arena_id_hex(const Superblock& sb);

// ---- Superblock flags (sb_flags) --------------------------------------------
//
// kSbFlagEdgeStoreCommitted (spec v1.1 STO-04, wave 16): the edge store's
// counters were last written by a writer that treats the store as the
// authoritative committed relation set. With the flag, edge_count == 0
// means "committed empty" and must load as zero arcs. Without it, a zero
// count is the legacy ambiguous state (every pre-wave-16 writer, and a
// store carved but never saved): readers keep the historical behaviour of
// deriving the graph from the HNSW index and label it as derived. A
// version gate rather than a reinterpretation: old files keep their old
// meaning, and old binaries copy the superblock whole, so the bit survives
// their flushes.
inline constexpr uint32_t kSbFlagEdgeStoreCommitted = 1u << 0;

// ---- Superblock utility functions -----------------------------------------

/// Validate a mapped superblock: checks magic, version, and basic invariants.
/// Returns an empty string on success, or a human-readable error description.
[[nodiscard]] const char* validate_superblock(const Superblock& sb) noexcept;

/// Initialize a fresh superblock with sensible defaults for the given capacity.
/// Computes region offsets and sizes based on `entity_capacity`.
///
/// @param sb           The superblock to initialize (in mapped memory).
/// @param capacity     Maximum number of entities.
/// @param total_size   Total arena file size in bytes (for bounds checking).
void init_superblock(Superblock& sb, uint64_t capacity, std::size_t total_size);

/// FNV-1a (64-bit) checksum over the full 4096-byte superblock, with the
/// `sb_checksum` field itself treated as zero (so a stored checksum can be
/// verified without special cases). Used by the copy-on-write flip protocol
/// (T2-02); a stored 0 means "unchecked" (legacy arena, pre-CoW).
[[nodiscard]] uint64_t superblock_checksum(const Superblock& sb) noexcept;

} // namespace apeiron::core
