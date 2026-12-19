// include/apeiron/systems/SheafConsistency.hpp
// ============================================================================
// Apeiron — Sheaf Consistency Engine
// ============================================================================
//
// Detects contradictions and inconsistencies across linked nodes in the
// knowledge graph using discrete sheaf theory. This is the "Truth
// Maintenance System" described in the Apeiron specification (§2.1.1).
//
// Mathematical foundation:
//   A cellular sheaf F assigns data (a "stalk" F(v)) to each node v and
//   a "restriction map" ρ_{e,v}: F(v) → F(e) to each incidence (edge e,
//   node v). The coboundary operator δ₀: C⁰ → C¹ measures disagreement:
//
//       δ₀(F)(e=(u,v)) = ρ_{e,u}(F(u)) − ρ_{e,v}(F(v))
//
//   When δ₀ ≠ 0 on an edge, the data at its endpoints is inconsistent
//   under the sheaf structure. The cohomology H⁰ = ker(δ₀) captures
//   globally consistent sections. The base space is a graph (no
//   2-simplices), so C² = 0 and H¹ = C¹/im(δ₀) exactly: its dimension
//   is dim C¹ − rank(δ₀): how many independent edge measurements no
//   assignment of node data could explain. That is a property of the
//   graph and the maps; it says nothing about the actual data, whose
//   coboundary δ₀F is by construction explained by F. The data enter
//   through the residual ‖δ₀F‖ (spec v1.1 STR-03: report residual,
//   dimension and parity separately).
//
// Two sheaves are supported (SheafMode):
//
//   Embedding — stalks F(v) = R^d are the node's embedding vectors.
//     Restriction maps are projection spaces (RestrictionSpec): identity
//     (compare whole embeddings, the historical default) or per-endpoint
//     coordinate selection with optional per-coordinate weights. Both keep
//     δ₀'s rows a signed ±1 incidence pattern on a blown-up vertex
//     set {(v, j)}, so rank(δ₀) has the exact combinatorial closed form
//     |V| − #components (spanning-forest greedy); under identity with
//     uniform stalk dim d this is d·(β₁ of the component). Dense linear
//     restriction maps would need numeric rank and are not offered.
//
//   Metadata — stalks are the node's discrete metadata fields (the
//     MetadataRef JSON blob) compared over Z₂. The restriction map
//     selects the comparable fields (top-level numbers, booleans and
//     strings; nested objects/arrays are skipped). An edge's coboundary
//     is a disagreement indicator: 1 iff any shared selected field
//     differs. A field present at only one endpoint imposes no
//     comparison (skip policy). dim H¹ = Σ_f β₁ of each field's
//     constraint graph. A spanning forest plus back-edge parity
//     (fundamental-cycle basis over Z₂) finds the cycles with an odd
//     number of disagreements: a nonzero Z₂ class of the indicator, which
//     for node-valued fields means three or more values around the cycle.
//     That is reported as parity, not as a contradiction.
//
// Practical implementation:
//   - Per-edge coboundary norm δ (or indicator), per-node mean score.
//   - H⁰ ≈ consistent connected components (embedding: components of
//     the consistent-edge subgraph; metadata: components with zero
//     disagreement on every edge).
//   - True H¹ per component (see above), reported on ConsistencyResult.
//   - Edge statistics are computed in fixed deterministic chunks with
//     util::parallel_reduce (order-preserving combine tree), so results
//     are identical at every thread count.
//
// References:
//   - Hansen, Ghrist: "Toward a Spectral Theory of Cellular Sheaves"
//     (2019), J. Applied and Computational Topology.
//   - Curry: "Sheaves, Cosheaves, and Applications" (2014), PhD thesis.
//   - Robinson: "Topological Signal Processing" (2014), Springer.
//   - Apeiron Spec §2.1.1: "Sheaf-Theoretic Data Model"
//   - Apeiron Spec §2.1.2: "Monoidal Aggregation"
//
// Thread safety: NOT thread-safe (reads graph + vectors). The concurrent
// chunk map inside compute_consistency only reads the accessors, which
// must themselves be safe for concurrent reads.
//
// ============================================================================

#pragma once

#include "apeiron/core/EventLog.hpp"
#include "apeiron/core/OpControl.hpp"

#include <cstdint>
#include <limits>
#include <optional>
#include <functional>
#include <string>
#include <vector>

namespace apeiron::systems {

// ---- Configuration ----------------------------------------------------------

/// Scope for consistency computation.
enum class ConsistencyScope : uint8_t {
    Global,    ///< Compute over all nodes and edges
    Local,     ///< Compute per-node (neighborhood only)
};

/// Which stalks and restriction maps define the sheaf (T2-20).
enum class SheafMode : uint8_t {
    Embedding,  ///< Stalks = embedding vectors R^d; restriction = projection
    Metadata,   ///< Stalks = discrete metadata fields over Z₂
};

/// Restriction-map specification for embedding stalks.
///
/// Identity compares whole embeddings (the historical behavior). Coordinates
/// selects per-endpoint stalk-coordinate subsets P_e^u, P_e^v with
/// optional per-comparison-coordinate weights — a diagonal linear map.
/// Keeping the map diagonal preserves the ±1 incidence structure of δ₀,
/// which is what makes the exact spanning-forest H¹ closed form available.
struct RestrictionSpec {
    enum class Kind : uint8_t { Identity, Coordinates };

    Kind kind = Kind::Identity;

    /// Stalk coordinates compared at the source endpoint (u < v).
    /// Duplicates are allowed (parallel comparison rows).
    std::vector<uint32_t> source_indices;

    /// Stalk coordinates compared at the target endpoint. Empty mirrors
    /// source_indices (symmetric projection).
    std::vector<uint32_t> target_indices;

    /// Per-comparison-coordinate weights. Empty = all 1. A zero weight
    /// drops that comparison coordinate entirely (from δ, from dim C¹ and
    /// from H¹).
    std::vector<float> weights;

    /// Comparison dimension k (number of comparison coordinates).
    /// Identity reports 0, meaning "the full stalk" (k = embed_dim).
    [[nodiscard]] uint32_t comparison_dim() const noexcept {
        return kind == Kind::Identity
            ? 0u
            : static_cast<uint32_t>(source_indices.size());
    }

    /// True when this spec is usable with stalks of dimension embed_dim:
    /// nonempty, matching lengths, indices below embed_dim, finite weights.
    /// An invalid spec is refused (SheafConfig::strict, the default); the
    /// legacy identity fallback needs strict = false.
    [[nodiscard]] bool valid(uint32_t embed_dim) const noexcept;
};

/// Configuration for sheaf consistency computation.
struct SheafConfig {
    float threshold        = 1.0f;     ///< Coboundary norm above which an edge is "inconsistent" (embedding mode; not applied in metadata mode)
    ConsistencyScope scope = ConsistencyScope::Global; ///< Reserved — no-op: the implementation never reads it (computation is always global).
    uint32_t sample        = 0;        ///< 0 = use all nodes; >0 = sample N nodes
    bool use_embeddings    = true;     ///< Reserved — no-op: the implementation never reads it.

    // -- T2-20: sheaf selection --

    /// Which stalks/restriction maps to use. The default (Embedding with
    /// identity restriction) reproduces the historical numbers exactly.
    SheafMode mode = SheafMode::Embedding;

    /// Restriction maps for embedding mode.
    RestrictionSpec restriction;

    /// Metadata-mode field selection: the comparable fields to compare.
    /// Empty = auto-detect (every top-level scalar field name that
    /// appears on at least one node).
    std::vector<std::string> metadata_fields;

    /// Worker threads for the parallel edge/metadata scan. 0 = one per
    /// hardware thread (capped at 16, matching util::parallel_reduce).
    /// Any value gives identical results: chunks are fixed by the input
    /// size and combined in a deterministic order.
    uint32_t threads = 0;

    /// Stop token and deadline (spec ARC-03), checked at the start of each
    /// scan chunk and per node in the metadata labeling. A stopped run
    /// reports nothing but the reason (ConsistencyResult::stop_reason).
    core::OpControl control{};

    /// Spec v1.1 STR-03: refuse an invalid restriction spec
    /// (ConsistencyResult::error) instead of silently comparing whole
    /// embeddings. false reproduces the historical identity fallback.
    bool strict = true;
};

// ---- Result types -----------------------------------------------------------

/// Per-node consistency information.
struct NodeConsistency {
    uint32_t node_id       = 0;
    float    score          = 0.0f;    ///< Legacy mean coboundary norm, unweighted (0 = perfectly consistent)
    /// Spec Part 13: the weighted RMS residual, sqrt(Σ w_e ‖r_e‖² / Σ w_e)
    /// over the evaluated incident relations; NaN (null) when their valid
    /// weight is zero.
    float    rms            = std::numeric_limits<float>::quiet_NaN();
    double   valid_weight   = 0.0;     ///< Σ w_e over the evaluated incident relations
    float    max_edge_delta = 0.0f;    ///< Worst-case edge disagreement
    uint32_t degree         = 0;       ///< Number of edges contributing
    bool     flagged        = false;   ///< score > threshold (embedding) / score > 0 (metadata)
};

/// Per-edge coboundary measurement.
struct EdgeCoboundary {
    uint32_t source = 0;
    uint32_t target = 0;
    float    delta  = 0.0f;           ///< ‖ρ_u·F(u) − ρ_v·F(v)‖₂ (metadata: 0/1 disagreement indicator)
    float    weight = 0.0f;           ///< The relation's weight, the larger of its two directions (0 when negative or non-finite)
    bool     consistent = true;       ///< delta <= threshold (embedding) / zero disagreement (metadata)
};

/// True-H¹ detail for one connected component (embedding mode).
struct ComponentH1 {
    uint32_t nodes         = 0;      ///< Nodes in the component
    uint32_t edges         = 0;      ///< Examined edges inside the component
    uint32_t h1_dimension  = 0;      ///< dim C¹_c − rank δ₀_c
};

/// Full result of a sheaf consistency computation.
///
/// Three different quantities, never to be conflated (spec v1.1 STR-03,
/// "one triangle, three answers"):
///   - residual (global_frobenius): ‖δ₀F‖ for THIS data — zero when the
///     node data agree under the restriction maps;
///   - dimension (h1_dimension): dim H¹ = dim C¹ − rank δ₀, a property
///     of the base graph and the maps, independent of the data — the
///     room for obstructions, not evidence of one;
///   - parity (parity_classes, metadata mode): the Z₂ class of the
///     disagreement indicator. Node-valued data always glue; an odd cycle
///     only says the field takes three or more values around it.
/// Persistent homology of a filled complex (HOMOLOGY) is a fourth,
/// unrelated number.
struct ConsistencyResult {
    /// Non-empty when the computation was refused (e.g. an invalid
    /// restriction spec under strict mode); nothing else is meaningful.
    std::string error;

    /// Why the run stopped early (None when it finished); `error` then
    /// says the same in words and nothing else is meaningful.
    core::StopReason stop_reason = core::StopReason::None;

    // -- What was computed (STR-03 provenance) --
    std::string base_space = "graph";   ///< 1-dimensional: no 2-cells, so H¹ = C¹ / im δ₀
    std::string field;                  ///< "real" (embedding) or "Z2" (metadata)
    std::string normalization = "none"; ///< Stalk data are compared as stored
    std::string rank_method;            ///< How rank δ₀ was obtained (exact, combinatorial)
    /// Comparison coordinates actually used (source side, zero-weight rows
    /// removed); empty under identity (= every coordinate).
    std::vector<uint32_t> selected_coordinates;
    /// Metadata fields present but not comparable (nested objects and
    /// arrays), sorted.
    std::vector<std::string> skipped_fields;
    /// dim C¹: comparison rows that entered δ₀ (zero-weight rows absent;
    /// repeated comparisons count separately).
    uint64_t active_rows = 0;

    // -- Per-node scores --
    std::vector<NodeConsistency> node_scores;

    // -- Flagged nodes (score > threshold) --
    std::vector<uint32_t> flagged_nodes;     ///< Sorted node IDs exceeding threshold

    // -- Global cohomological measures --
    uint32_t consistent_components = 0;      ///< H⁰ ≈ # connected components with all-consistent edges
    uint32_t total_components      = 0;      ///< Total connected components in the subgraph
    uint32_t inconsistent_edges    = 0;      ///< Number of edges with δ > threshold
    uint32_t total_edges           = 0;      ///< Total undirected edges examined

    // -- Aggregate statistics --
    float    global_frobenius = 0.0f;        ///< √(Σ δ²) over all edges (Frobenius norm of coboundary image)
    float    mean_delta       = 0.0f;        ///< Mean δ across all edges
    float    max_delta        = 0.0f;        ///< Maximum single-edge δ
    float    median_delta     = 0.0f;        ///< Median δ across all edges
    float    threshold_used   = 1.0f;        ///< The threshold that was applied

    // -- Top-K worst edges (for diagnostics) --
    std::vector<EdgeCoboundary> worst_edges; ///< Up to 10 highest-delta edges
    /// Relations evaluated, each once whichever way it points (both ends
    /// active, with a stalk); and relations left out because an end is not.
    uint64_t evaluated_relations = 0;
    uint64_t excluded_relations = 0;

    // -- Restriction-map provenance (T2-20) --
    /// "identity", "identity (fallback: invalid restriction spec)",
    /// "coordinates[k]" or "metadata".
    std::string restriction_mode;

    // -- H¹ (T2-20, STR-03): dimension, and parity apart from it --
    /// dim C¹ − rank δ₀. Embedding identity: d·β₁ summed over components;
    /// metadata: Σ over fields of β₁ of the field's constraint graph.
    uint32_t h1_dimension = 0;

    /// Metadata mode: (field, component) pairs whose disagreement
    /// indicator has a nonzero Z₂ class (an odd cycle of disagreements).
    uint32_t parity_classes = 0;
    /// Sorted names of the fields with a nonzero parity class.
    std::vector<std::string> parity_fields;
    /// Per-connected-component detail (embedding mode only).
    std::vector<ComponentH1> h1_components;

    // -- Metadata sheaf (Z₂) --
    uint32_t metadata_fields_compared        = 0;  ///< Selected comparable fields (auto-detected or configured)
    uint32_t metadata_edges_with_disagreement = 0;  ///< Edges where ≥1 shared field differs
    uint32_t metadata_edges_without_shared_fields = 0; ///< Edges sharing no comparable field (no constraint)
    /// v1 name of parity_fields (same list). Not a contradiction: see
    /// parity_classes.
    std::vector<std::string> metadata_conflict_fields;

    /// Metadata mode, one per compared field in name order (spec Part 13,
    /// "Metadata caveat": coverage, deterministic forest, field
    /// cardinality and a witness).
    struct MetadataField {
        std::string field;
        uint64_t rows = 0;          ///< Active rows holding the field
        uint64_t relations = 0;     ///< Relations comparing it (both ends hold it)
        uint64_t cardinality = 0;   ///< Distinct values among the rows holding it
        uint64_t dimension = 0;     ///< β₁ of its constraint graph: relations − rows touched + components
        uint32_t parity_classes = 0;///< Components carrying an odd disagreement cycle
        /// The disagreement bit is a binary encoding; with three or more
        /// values an odd cycle says the field varies, not that it conflicts.
        bool binary_encoding_mismatch = false;
        /// The first relation, in forest order, that closes an odd cycle.
        std::optional<std::pair<uint32_t, uint32_t>> witness;
    };
    std::vector<MetadataField> metadata_field_reports;

    /// Number of nodes examined.
    [[nodiscard]] uint32_t num_nodes() const noexcept {
        return static_cast<uint32_t>(node_scores.size());
    }

    /// Number of flagged nodes.
    [[nodiscard]] uint32_t num_flagged() const noexcept {
        return static_cast<uint32_t>(flagged_nodes.size());
    }
};

// ---- Computation API --------------------------------------------------------

/// Type alias for the vector accessor callback.
/// Given a node_id, returns a pointer to the embedding vector (dim floats),
/// or nullptr if the vector is not available.
using VectorAccessor = std::function<const float*(uint32_t node_id)>;

/// Type alias for the neighbor accessor callback.
/// Given a node_id, returns a list of (neighbor_id, edge_weight) pairs.
using NeighborAccessor = std::function<
    std::vector<std::pair<uint32_t, float>>(uint32_t node_id)>;

/// Type alias for the metadata accessor callback.
/// Given a node_id, returns the node's metadata JSON blob (the entity's
/// MetadataRef target), or an empty string when the node carries none.
using MetadataAccessor = std::function<std::string(uint32_t node_id)>;

/// Compute sheaf consistency over a graph.
///
/// @param get_vector      Callback to access embedding vectors per node
///                        (embedding mode; may be null in metadata mode).
/// @param get_neighbors   Callback to access neighbors per node.
/// @param num_nodes       Total number of nodes in the graph.
/// @param embed_dim       Embedding dimension (embedding mode; ignored in
///                        metadata mode).
/// @param config          Computation parameters (mode, restriction, fields).
/// @param get_metadata    Callback to access per-node metadata JSON blobs
///                        (metadata mode; optional otherwise).
/// @param event_log       Optional EventLog for viz replay. When non-null,
///                        one ConsistencyComputed event is recorded after the
///                        computation: source = flagged-node count, target =
///                        inconsistent-edge count, value = worst single-edge
///                        coboundary δ. Trivial early exits record nothing.
/// @returns               Full consistency result with per-node scores,
///                        H⁰ approximation and true H¹ measures.
[[nodiscard]] ConsistencyResult compute_consistency(
    const VectorAccessor& get_vector,
    const NeighborAccessor& get_neighbors,
    uint32_t num_nodes,
    uint32_t embed_dim,
    const SheafConfig& config = {},
    const MetadataAccessor& get_metadata = {},
    core::EventLog* event_log = nullptr);

/// Compute per-node consistency score for a single node.
/// Useful for local/incremental updates. Always uses the identity
/// restriction (this entry point takes no restriction config).
///
/// @param node_id         The node to score.
/// @param get_vector      Callback to access embedding vectors.
/// @param get_neighbors   Callback to access neighbors per node.
/// @param embed_dim       Embedding dimension.
/// @param threshold       Consistency threshold.
/// @returns               Node consistency data.
[[nodiscard]] NodeConsistency compute_node_consistency(
    uint32_t node_id,
    const VectorAccessor& get_vector,
    const NeighborAccessor& get_neighbors,
    uint32_t embed_dim,
    float threshold = 1.0f);

/// Format a consistency result as a human-readable report string.
///
/// @param result   The consistency result to format.
/// @param verbose  If true, include per-node breakdown (up to 50 nodes)
///                 and per-component H¹ detail (up to 10 components).
/// @returns        Formatted report string.
[[nodiscard]] std::string format_consistency(
    const ConsistencyResult& result,
    bool verbose = false);

} // namespace apeiron::systems
