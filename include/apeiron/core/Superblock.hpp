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
    uint64_t bitmask_size;         ///< Size of the bitmask region in bytes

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

    // ---- Reserved (padding to fill 4096 bytes) ----------------------------
    // 16 (ident) + 24 (entity) + 96 (regions) + 16 (extended) + 8 (vector meta) = 160
    uint8_t reserved[4096 - 16 - 24 - 96 - 16 - 8];
};

static_assert(sizeof(Superblock) == 4096,
              "Superblock must be exactly one 4K page");
static_assert(alignof(Superblock) == 64,
              "Superblock must be cache-line aligned");
static_assert(offsetof(Superblock, vector_base_offset) == 152,
              "vector_base_offset must live at byte offset 152 (former reserved space)");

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

} // namespace apeiron::core
