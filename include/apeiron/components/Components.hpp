// include/apeiron/components/Components.hpp
// ============================================================================
// Apeiron — Component Type Definitions
// ============================================================================
//
// These are the core ECS component types as defined in the Apeiron spec.
// All must be trivially copyable POD structs so they can live in the
// memory-mapped SoA arrays.
//
// The embedding dimension is NOT hardcoded here. VectorComponent uses a
// fixed-size buffer dimensioned at compile time via APEIRON_EMBED_DIM.
// This can be overridden at build time:
//   cmake -DAPEIRON_EMBED_DIM=768 ...
//
// ============================================================================

#pragma once

#include "apeiron/core/Types.hpp"

#include <array>
#include <cstdint>
#include <type_traits>

namespace apeiron::components {

// ---- Compile-time embedding dimension -------------------------------------

#ifndef APEIRON_EMBED_DIM
/// Default embedding dimension. Override at build time for larger models:
///   cmake -DAPEIRON_EMBED_DIM=1536 ...   (OpenAI ada-002)
///   cmake -DAPEIRON_EMBED_DIM=768  ...   (MiniLM-L6)
#define APEIRON_EMBED_DIM 128
#endif

inline constexpr std::size_t kEmbedDim = APEIRON_EMBED_DIM;

// ---- v0.9.x storage decision (gap doc T1B-08; updated by T2-07) ------------
//
// The blob heap plus the superblock text-offset table (see Ingest.cpp:710-768)
// is the canonical storage path for vectors and text: the production ingestion
// pipeline writes embeddings and text chunks there. Since T2-07 the ingestion
// pipeline also writes MetadataRef components (per-entity references to compact
// JSON metadata blobs), and TopologyComponent is written in production by
// TopologyPersistence; the remaining structs below (VectorComponent,
// AutomataState, TextRef) are still reserved for future wiring.

// ---- VectorComponent ------------------------------------------------------

/// Stores the dense embedding vector for an entity.
/// Cache-line aligned for SIMD processing.
struct alignas(64) VectorComponent {
    std::array<float, kEmbedDim> embedding{};

    /// L2 norm squared (cached, updated on write).
    float norm_sq = 0.0f;

    /// Padding to ensure the struct size is a multiple of 64.
    /// (Computed automatically below via static_assert.)
};

// Verify trivial copyability
static_assert(std::is_trivially_copyable_v<VectorComponent>,
              "VectorComponent must be trivially copyable");

// ---- TopologyComponent ----------------------------------------------------

/// TDA and graph metrics for an entity.
struct alignas(16) TopologyComponent {
    uint32_t cluster_id   = 0;  ///< Assigned by Mapper algorithm
    uint32_t community_id = 0;  ///< Assigned by Louvain/Leiden clustering
    float    centrality   = 0.0f; ///< Eigenvector centrality
    float    persistence  = 0.0f; ///< TDA persistence (birth–death lifespan)
};

static_assert(sizeof(TopologyComponent) == 16);
static_assert(std::is_trivially_copyable_v<TopologyComponent>);

// ---- Embed2DComponent (T2-18) --------------------------------------------

/// 2-D projection coordinates for an entity — the storage target for
/// externally computed layouts (UMAP/PCA in a notebook), so consumers
/// (TUI, exports, plots) can reuse a precomputed layout instead of
/// rerunning a projection. Two floats per entity, alignment following
/// TopologyComponent's lead (alignas to the struct's own size).
struct alignas(8) Embed2DComponent {
    float x = 0.0f;   ///< Horizontal projection coordinate
    float y = 0.0f;   ///< Vertical projection coordinate
};

static_assert(sizeof(Embed2DComponent) == 8);
static_assert(std::is_trivially_copyable_v<Embed2DComponent>);

// ---- AutomataState --------------------------------------------------------

/// Cannistraci-Hebb automata state for an entity's node.
struct alignas(16) AutomataState {
    float    activation     = 0.0f; ///< Current excitation level [0.0, 1.0]
    float    threshold      = 0.5f; ///< Firing threshold
    float    recovery       = 0.0f; ///< Recovery level (refractory period)
    uint32_t last_fire_tick = 0;    ///< Timestamp of last activation event
};

static_assert(sizeof(AutomataState) == 16);
static_assert(std::is_trivially_copyable_v<AutomataState>);

// ---- TextRef --------------------------------------------------------------

/// Zero-copy reference to variable-length text in the Blob Heap.
struct TextRef {
    uint64_t offset = 0;   ///< Byte offset into the Blob Heap region
    uint32_t length = 0;   ///< Length of the text in bytes
    uint32_t _pad   = 0;   ///< Padding for 16-byte alignment
};

static_assert(sizeof(TextRef) == 16);
static_assert(std::is_trivially_copyable_v<TextRef>);

// ---- MetadataRef ----------------------------------------------------------

/// Reference to a JSON metadata blob in the Blob Heap.
/// Metadata is serialized as compact JSON (or MessagePack in future).
struct MetadataRef {
    uint64_t offset = 0;
    uint32_t length = 0;
    uint32_t _pad   = 0;
};

static_assert(sizeof(MetadataRef) == 16);
static_assert(std::is_trivially_copyable_v<MetadataRef>);

} // namespace apeiron::components
