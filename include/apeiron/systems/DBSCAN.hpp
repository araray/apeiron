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
// v0.9.0 — Added estimate_epsilon() free function (k-NN distance heuristic)
//           and kAutoEpsilon sentinel for automatic epsilon selection.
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

    /// k in the k-th-nearest-neighbor heuristic, used when epsilon ==
    /// kAutoEpsilon (point-based clustering only).
    uint32_t auto_epsilon_k = 5;

    /// Percentile of the sorted k-distances used when epsilon ==
    /// kAutoEpsilon (point-based clustering only).
    float auto_epsilon_percentile = 0.9f;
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

    /// Graph-subset mode (spec Part 13): a border point reachable from the
    /// cores of several clusters keeps the cluster with the smallest key and
    /// lists the others here (index into the input, the other labels
    /// ascending). Empty in the other modes.
    struct BorderChoice {
        uint32_t index = 0;
        std::vector<int32_t> alternatives;
    };
    std::vector<BorderChoice> border_alternatives;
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

    /// Cluster a generic set of items given a distance function.
    [[nodiscard]] DBSCANResult cluster_generic(
        uint32_t num_items,
        DistanceFunction dist_fn) const;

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
    /// Deterministic and independent of the subset's order (spec Part 13):
    /// a node's neighbors are the distinct other subset nodes it reaches by a
    /// relation of weight >= epsilon (min_affinity); it is a core when it
    /// and its neighbors number at least min_points (itself counted once).
    /// Cores joined by such a relation form a cluster; clusters are labelled
    /// by ascending key, the smallest node id among their cores, so a chain
    /// of non-core points never joins two dense groups. A border point goes
    /// to the smallest key among the cores that reach it; the others are in
    /// border_alternatives.
    ///
    /// @param graph          Full graph (neighborhoods are still looked up here).
    /// @param node_indices   Subset of node IDs to cluster.
    /// @return               Result with labels.size() == node_indices.size().
    [[nodiscard]] DBSCANResult cluster_graph_subset(
        const core::Graph& graph,
        std::span<const uint32_t> node_indices) const;

    /// Point mode over a subset (spec Part 13, `eps_distance`): the same
    /// deterministic rule as cluster_graph_subset, with neighbors the other
    /// subset nodes whose stored vectors lie within L2 distance `epsilon`.
    /// A node with no vector (`vector_of` returns null) is unmeasured: never
    /// a neighbor, labelled -1, and listed in `unmeasured` (input indices).
    [[nodiscard]] DBSCANResult cluster_points_subset(
        std::span<const uint32_t> node_indices,
        const std::function<const float*(uint32_t)>& vector_of, uint32_t dim,
        std::vector<uint32_t>* unmeasured = nullptr) const;

    /// The shared rule: from each node's distinct neighbors (input indices,
    /// ascending) and its key (a node id), cores, core components by key,
    /// border points by smallest key with the alternatives.
    [[nodiscard]] static DBSCANResult cluster_neighborhoods(
        const std::vector<std::vector<uint32_t>>& neighbors,
        std::span<const uint32_t> keys, uint32_t min_points);

    // -- Point-based clustering -----------------------------------------------

    /// Cluster points in Euclidean space using L2 distance.
    ///
    /// Each inner vector is a point; all must have the same dimensionality.
    /// Uses SIMD distance kernels for performance.
    ///
    /// When config.epsilon == kAutoEpsilon, the neighborhood radius is
    /// estimated from the data via estimate_epsilon() using
    /// config.auto_epsilon_k / config.auto_epsilon_percentile. This is the
    /// only entry that honors the sentinel (the graph-based entries treat
    /// epsilon as an edge-weight threshold).
    ///
    /// @param points  Vector of points (each point is a vector of floats).
    /// @return        Clustering result with one label per point.
    [[nodiscard]] DBSCANResult cluster_points(
        const std::vector<std::vector<float>>& points) const;

    [[nodiscard]] const DBSCANConfig& config() const noexcept { return config_; }

private:
    DBSCANConfig config_;

    /// Internal: cluster items with an explicit epsilon. Used to inject
    /// the auto-estimated epsilon when config.epsilon == kAutoEpsilon.
    [[nodiscard]] DBSCANResult cluster_with_epsilon(
        uint32_t num_items,
        DistanceFunction dist_fn,
        float epsilon) const;

    /// Internal: expand a cluster from a core point.
    /// @param cluster_id  Current cluster being built.
    /// @param point_idx   Index of the core point to expand from.
    /// @param neighbors   Neighbor indices of point_idx.
    /// @param num_items   Total number of items.
    /// @param dist_fn     Distance function.
    /// @param epsilon     Neighborhood radius.
    /// @param labels      Label array (modified in-place).
    /// @param visited     Visited flags (modified in-place).
    void expand_cluster(
        int32_t cluster_id,
        uint32_t point_idx,
        std::vector<uint32_t>& neighbors,
        uint32_t num_items,
        const DistanceFunction& dist_fn,
        float epsilon,
        std::vector<int32_t>& labels,
        std::vector<bool>& visited) const;

    /// Internal: find all items within epsilon distance of item_idx.
    [[nodiscard]] std::vector<uint32_t> range_query(
        uint32_t item_idx,
        uint32_t num_items,
        const DistanceFunction& dist_fn,
        float epsilon) const;
};

// ---------------------------------------------------------------------------
// Auto-epsilon estimation (k-NN distance heuristic)
// ---------------------------------------------------------------------------
//
// Standard approach: for each point compute the distance to its k-th nearest
// neighbor, sort those distances, and return the value at a configurable
// percentile (the "knee" of the sorted k-dist curve).
//
// Reference:
//   Ester, M. et al., "A density-based algorithm for discovering clusters
//   in large spatial databases with noise", KDD 1996.
//   Rahmah, N. & Sitanggang, I.S., "Determination of optimal epsilon (Eps)
//   value on DBSCAN algorithm", IOP Conf. Ser., 2016.
// ---------------------------------------------------------------------------

/// Sentinel value: pass as `DBSCANConfig::epsilon` to request auto-estimation.
/// Honored by the point-based entry (DBSCAN::cluster_points) only; the
/// graph-based entries treat epsilon as an edge-weight threshold, where a
/// k-NN distance heuristic is not meaningful.
inline constexpr float kAutoEpsilon = -1.0f;

/// Estimate a suitable DBSCAN epsilon using the k-th nearest neighbor
/// distance heuristic.
///
/// @param num_items     Number of data points.
/// @param dist_fn       Pairwise distance function.
/// @param k             The k in "k-th nearest neighbor" (typically min_points).
/// @param percentile    Which percentile of sorted k-distances to use [0,1].
///                      Default 0.9 picks the 90th percentile (robust to
///                      outliers while still capturing cluster density).
/// @return Estimated epsilon.  Returns 0.0f if num_items < k+1.
[[nodiscard]] float estimate_epsilon(
    uint32_t num_items,
    const DistanceFunction& dist_fn,
    uint32_t k = 5,
    float percentile = 0.9f);

/// Convenience overload for point-cloud data.
[[nodiscard]] float estimate_epsilon(
    const std::vector<std::vector<float>>& points,
    uint32_t k = 5,
    float percentile = 0.9f);

}  // namespace apeiron::systems
