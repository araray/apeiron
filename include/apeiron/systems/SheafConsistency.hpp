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
//       δ₀(F)(e=(u,v)) = ρ_{e,v}(F(v)) − ρ_{e,u}(F(u))
//
//   When δ₀ ≠ 0 on an edge, the data at its endpoints is inconsistent
//   under the sheaf structure. The cohomology H⁰ = ker(δ₀) captures
//   globally consistent sections; H¹ = ker(δ₁)/im(δ₀) captures
//   topological obstructions to consistency.
//
// Practical implementation:
//   - Stalks: embedding vectors F(v) ∈ R^d (from the HNSW/blob heap).
//   - Restriction maps: identity (compare raw embeddings). This is the
//     simplest meaningful sheaf — it checks whether neighbors have
//     similar representations. Future versions can add projection-based
//     or domain-specific restriction maps.
//   - Coboundary: δ(u,v) = ‖F(u) − F(v)‖₂ per edge.
//   - Per-node score: mean coboundary norm over incident edges.
//   - Global H⁰ ≈ connected components where all edges are consistent.
//   - Flagged nodes: score exceeds a user-specified threshold.
//
// References:
//   - Hansen, Ghrist: "Toward a Spectral Theory of Cellular Sheaves"
//     (2019), J. Applied and Computational Topology.
//   - Curry: "Sheaves, Cosheaves, and Applications" (2014), PhD thesis.
//   - Robinson: "Topological Signal Processing" (2014), Springer.
//   - Apeiron Spec §2.1.1: "Sheaf-Theoretic Data Model"
//   - Apeiron Spec §2.1.2: "Monoidal Aggregation"
//
// Thread safety: NOT thread-safe (reads graph + vectors).
//
// ============================================================================

#pragma once

#include <cstdint>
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

/// Configuration for sheaf consistency computation.
struct SheafConfig {
    float threshold        = 1.0f;     ///< Coboundary norm above which an edge is "inconsistent"
    ConsistencyScope scope = ConsistencyScope::Global; ///< Reserved — no-op: the implementation never reads it (computation is always global).
    uint32_t sample        = 0;        ///< 0 = use all nodes; >0 = sample N nodes
    bool use_embeddings    = true;     ///< Reserved — no-op: the implementation never reads it.
};

// ---- Result types -----------------------------------------------------------

/// Per-node consistency information.
struct NodeConsistency {
    uint32_t node_id       = 0;
    float    score          = 0.0f;    ///< Mean coboundary norm (0 = perfectly consistent)
    float    max_edge_delta = 0.0f;    ///< Worst-case edge disagreement
    uint32_t degree         = 0;       ///< Number of edges contributing
    bool     flagged        = false;   ///< score > threshold
};

/// Per-edge coboundary measurement.
struct EdgeCoboundary {
    uint32_t source = 0;
    uint32_t target = 0;
    float    delta  = 0.0f;           ///< ‖F(u) − F(v)‖₂
    bool     consistent = true;       ///< delta <= threshold
};

/// Full result of a sheaf consistency computation.
struct ConsistencyResult {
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

/// Compute sheaf consistency over a graph.
///
/// @param get_vector      Callback to access embedding vectors per node.
/// @param get_neighbors   Callback to access neighbors per node.
/// @param num_nodes       Total number of nodes in the graph.
/// @param embed_dim       Embedding dimension (number of floats per vector).
/// @param config          Computation parameters.
/// @returns               Full consistency result with per-node scores and
///                        global cohomological measures.
[[nodiscard]] ConsistencyResult compute_consistency(
    const VectorAccessor& get_vector,
    const NeighborAccessor& get_neighbors,
    uint32_t num_nodes,
    uint32_t embed_dim,
    const SheafConfig& config = {});

/// Compute per-node consistency score for a single node.
/// Useful for local/incremental updates.
///
/// @param node_id         The node to score.
/// @param get_vector      Callback to access embedding vectors.
/// @param get_neighbors   Callback to access neighbors.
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
/// @param verbose  If true, include per-node breakdown (up to 50 nodes).
/// @returns        Formatted report string.
[[nodiscard]] std::string format_consistency(
    const ConsistencyResult& result,
    bool verbose = false);

} // namespace apeiron::systems
