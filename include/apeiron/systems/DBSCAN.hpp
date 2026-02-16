// include/apeiron/systems/DBSCAN.hpp
// ============================================================================
// Apeiron — DBSCAN Clustering
// ============================================================================
//
// Density-Based Spatial Clustering of Applications with Noise (DBSCAN).
//
// Two modes of operation:
//   1. **Graph-based:** Uses hop-count or edge weight as the distance
//      metric over the existing Graph adjacency structure. Neighborhood
//      is defined by k-hop reachability with optional weight threshold.
//   2. **Point-based:** Uses Euclidean (L2) distance over embedding
//      vectors, leveraging the SIMD distance kernels from SimdVec.
//
// The graph-based mode is the primary usage within Apeiron's Mapper
// pipeline, where DBSCAN clusters nodes within each cover interval's
// preimage. Point-based mode is provided for embedding-space clustering.
//
// Algorithm (Ester et al., 1996):
//   1. For each unvisited point p:
//      a. Mark p as visited.
//      b. Find neighborhood N(p) = {q : distance(p, q) <= epsilon}.
//      c. If |N(p)| < min_points, mark p as noise.
//      d. Else start a new cluster C; expand C by recursively adding
//         density-reachable points.
//
// Complexity:
//   - Graph-based: O(N * avg_degree) per neighborhood query.
//   - Point-based: O(N^2 * dim) naïvely. For large datasets, consider
//     integrating with HNSW for approximate range queries (future work).
//
// Thread safety: NOT thread-safe. The DBSCAN instance is stateless
// between calls; concurrent calls on different data are safe.
//
// Spec reference: Implementation plan §2.2.2 (Mapper uses DBSCAN),
//                 Spec §2.2.2 (Mapper pipeline step 3).
//
// ============================================================================

#pragma once

#include "apeiron/core/Graph.hpp"

#include <cstdint>
#include <functional>
#include <span>
#include <vector>

namespace apeiron::systems {

// ---- Configuration --------------------------------------------------------

/// DBSCAN hyperparameters.
struct DBSCANConfig {
    /// Neighborhood radius. For graph-based mode, this is interpreted as
    /// the maximum edge weight for a neighbor to be considered "reachable"
    /// (edges with weight >= epsilon_weight_threshold are neighbors).
    /// For point-based mode, this is the L2 distance threshold.
    float epsilon = 0.5f;

    /// Minimum number of neighbors (including self) for a point to be
    /// classified as a core point.
    uint32_t min_points = 5;
};

// ---- Result ---------------------------------------------------------------

/// Output of a DBSCAN clustering run.
struct DBSCANResult {
    /// Cluster label for each input point/node.
    /// -1 indicates noise (not assigned to any cluster).
    /// Non-negative values are cluster IDs starting from 0.
    std::vector<int32_t> labels;

    /// Number of clusters found (excluding noise).
    uint32_t num_clusters = 0;

    /// Number of points classified as noise.
    uint32_t noise_count = 0;
};

// ---- Distance function type -----------------------------------------------

/// A user-provided distance function: distance(node_i, node_j) -> float.
/// Used for custom distance metrics in the generic clustering interface.
using DistanceFunction = std::function<float(uint32_t, uint32_t)>;

// ---- DBSCAN class ---------------------------------------------------------

/// DBSCAN density-based clustering algorithm.
///
/// Usage patterns:
///
/// ```cpp
/// // Graph-based clustering (for Mapper pipeline)
/// DBSCAN dbscan({.epsilon = 2.0f, .min_points = 3});
/// auto result = dbscan.cluster_graph(graph);
///
/// // Point-based clustering (for embedding space)
/// DBSCAN dbscan({.epsilon = 0.5f, .min_points = 5});
/// auto result = dbscan.cluster_points(points);
///
/// // Subset clustering (for Mapper cover intervals)
/// auto result = dbscan.cluster_graph_subset(graph, node_indices);
/// ```
class DBSCAN {
public:
    /// Construct with the given configuration.
    explicit DBSCAN(const DBSCANConfig& config = {});

    // -- Graph-based clustering -----------------------------------------------

    /// Cluster all nodes in the graph based on adjacency.
    ///
    /// Two nodes are "neighbors" if they share a direct edge. The epsilon
    /// parameter is used as a minimum edge weight threshold: an edge
    /// (u, v) with weight >= 0 is always considered a neighbor (epsilon
    /// is effectively the max hop distance = 1).
    ///
    /// For weighted graphs where edge weight represents similarity,
    /// only edges with weight >= config.epsilon are considered.
    ///
    /// @param graph   Input graph.
    /// @return        Clustering result with one label per node.
    [[nodiscard]] DBSCANResult cluster_graph(const core::Graph& graph) const;

    /// Cluster a subset of nodes in the graph.
    ///
    /// This is the primary interface used by the Mapper algorithm, which
    /// needs to cluster only the nodes falling within a cover interval.
    ///
    /// @param graph          Full graph (neighborhoods are still looked up here).
    /// @param node_indices   Subset of node IDs to cluster.
    /// @return               Result with labels.size() == node_indices.size().
    [[nodiscard]] DBSCANResult cluster_graph_subset(
        const core::Graph& graph,
        std::span<const uint32_t> node_indices) const;

    // -- Point-based clustering -----------------------------------------------

    /// Cluster points in Euclidean space using L2 distance.
    ///
    /// Each inner vector is a point; all must have the same dimensionality.
    /// Uses SIMD distance kernels for performance.
    ///
    /// @param points  Vector of points (each point is a vector of floats).
    /// @return        Clustering result with one label per point.
    [[nodiscard]] DBSCANResult cluster_points(
        const std::vector<std::vector<float>>& points) const;

    // -- Generic clustering with custom distance ------------------------------

    /// Cluster using an arbitrary distance function.
    ///
    /// @param num_items  Total number of items to cluster.
    /// @param dist_fn    Distance function: dist_fn(i, j) -> float distance.
    /// @return           Clustering result with one label per item.
    [[nodiscard]] DBSCANResult cluster_generic(
        uint32_t num_items,
        DistanceFunction dist_fn) const;

    // -- Accessors ------------------------------------------------------------

    /// Get the current configuration.
    [[nodiscard]] const DBSCANConfig& config() const noexcept { return config_; }

private:
    DBSCANConfig config_;

    /// Internal: expand a cluster from a core point.
    /// @param cluster_id  Current cluster being built.
    /// @param point_idx   Index of the core point to expand from.
    /// @param neighbors   Neighbor indices of point_idx.
    /// @param num_items   Total number of items.
    /// @param dist_fn     Distance function.
    /// @param labels      Label array (modified in-place).
    /// @param visited     Visited flags (modified in-place).
    void expand_cluster(
        int32_t cluster_id,
        uint32_t point_idx,
        std::vector<uint32_t>& neighbors,
        uint32_t num_items,
        const DistanceFunction& dist_fn,
        std::vector<int32_t>& labels,
        std::vector<bool>& visited) const;

    /// Internal: find all items within epsilon distance of item_idx.
    [[nodiscard]] std::vector<uint32_t> range_query(
        uint32_t item_idx,
        uint32_t num_items,
        const DistanceFunction& dist_fn) const;
};

} // namespace apeiron::systems
