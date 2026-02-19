// src/systems/DBSCAN.cpp
// ============================================================================
// Apeiron — DBSCAN Clustering Implementation
// ============================================================================
//
// Implements the DBSCAN algorithm for three distance paradigms:
//   1. Graph adjacency (hop-based, for Mapper pipeline)
//   2. Euclidean point cloud (for embedding-space clustering)
//   3. Generic user-provided distance function
//
// All three modes funnel through the same core expand_cluster/range_query
// logic, differing only in how "neighborhood" is computed.
//
// ============================================================================

#include "apeiron/systems/DBSCAN.hpp"
#include "apeiron/core/SimdVec.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <unordered_set>

namespace apeiron::systems {

// ---- Construction ---------------------------------------------------------

DBSCAN::DBSCAN(const DBSCANConfig &config) : config_(config) {}

// ---- Core algorithm helpers -----------------------------------------------

std::vector<uint32_t>
DBSCAN::range_query(uint32_t item_idx, uint32_t num_items,
                    const DistanceFunction &dist_fn) const {
  std::vector<uint32_t> neighbors;
  for (uint32_t j = 0; j < num_items; ++j) {
    if (dist_fn(item_idx, j) <= config_.epsilon) {
      neighbors.push_back(j);
    }
  }
  return neighbors;
}

void DBSCAN::expand_cluster(int32_t cluster_id, uint32_t point_idx,
                            std::vector<uint32_t> &neighbors,
                            uint32_t num_items, const DistanceFunction &dist_fn,
                            std::vector<int32_t> &labels,
                            std::vector<bool> &visited) const {
  labels[point_idx] = cluster_id;

  // Process the neighbor queue (may grow as we discover new core points).
  // Use index-based iteration since the vector may be appended to.
  for (std::size_t i = 0; i < neighbors.size(); ++i) {
    uint32_t q = neighbors[i];

    if (!visited[q]) {
      visited[q] = true;

      auto q_neighbors = range_query(q, num_items, dist_fn);
      if (q_neighbors.size() >= config_.min_points) {
        // q is a core point — add its neighbors to the expansion queue.
        for (uint32_t n : q_neighbors) {
          // Only add if not already in the neighbor list.
          // For correctness, we check if already labeled to this cluster
          // or already in the queue; a simpler approach is to just append
          // and let the visited check handle duplicates.
          if (labels[n] < 0) { // noise or unvisited
            neighbors.push_back(n);
          }
        }
      }
    }

    // Assign to cluster if not yet assigned (could be noise or unvisited)
    if (labels[q] < 0) {
      labels[q] = cluster_id;
    }
  }
}

// ---- Generic clustering ---------------------------------------------------

DBSCANResult DBSCAN::cluster_generic(uint32_t num_items,
                                     DistanceFunction dist_fn) const {
  DBSCANResult result;
  result.labels.assign(num_items, -1); // -1 = unvisited/noise

  if (num_items == 0) {
    return result;
  }

  std::vector<bool> visited(num_items, false);
  int32_t current_cluster = 0;

  for (uint32_t i = 0; i < num_items; ++i) {
    if (visited[i])
      continue;
    visited[i] = true;

    auto neighbors = range_query(i, num_items, dist_fn);

    if (neighbors.size() < config_.min_points) {
      // Mark as noise (may be reclaimed later by a neighboring cluster)
      result.labels[i] = -1;
    } else {
      // Start a new cluster
      expand_cluster(current_cluster, i, neighbors, num_items, dist_fn,
                     result.labels, visited);
      ++current_cluster;
    }
  }

  result.num_clusters = static_cast<uint32_t>(current_cluster);
  result.noise_count = static_cast<uint32_t>(
      std::count(result.labels.begin(), result.labels.end(), -1));

  return result;
}

// ---- Point-based clustering -----------------------------------------------

DBSCANResult
DBSCAN::cluster_points(const std::vector<std::vector<float>> &points) const {
  if (points.empty()) {
    return DBSCANResult{};
  }

  // Validate dimensionality consistency
  const std::size_t dim = points[0].size();
  for (std::size_t i = 1; i < points.size(); ++i) {
    if (points[i].size() != dim) {
      throw std::invalid_argument("DBSCAN::cluster_points: inconsistent point "
                                  "dimensionality at index " +
                                  std::to_string(i) + " (expected " +
                                  std::to_string(dim) + ", got " +
                                  std::to_string(points[i].size()) + ")");
    }
  }

  auto num_items = static_cast<uint32_t>(points.size());

  // Distance function using SIMD L2 distance
  DistanceFunction dist_fn = [&points, dim](uint32_t i, uint32_t j) -> float {
    return core::simd::distance_l2(points[i].data(), points[j].data(), dim);
  };

  return cluster_generic(num_items, std::move(dist_fn));
}

// ---- Graph-based clustering -----------------------------------------------

DBSCANResult DBSCAN::cluster_graph(const core::Graph &graph) const {
  uint32_t n = graph.num_nodes();
  if (n == 0) {
    return DBSCANResult{};
  }

  // For graph-based DBSCAN, "distance" between two nodes is based on
  // direct adjacency. If there's an edge u→v with weight >= 0, the
  // distance is defined as (1.0 / (1.0 + edge_weight)), giving small
  // distance for high-weight (high-similarity) edges. Alternatively,
  // we treat epsilon as a weight threshold: nodes are neighbors if
  // they share a direct edge (distance = 0 for connected, infinity for not).
  //
  // We use the simpler interpretation: two nodes are "epsilon-neighbors"
  // if they share a direct edge. The epsilon parameter becomes the
  // minimum edge weight required for the edge to count as a neighbor
  // connection.

  DistanceFunction dist_fn = [&graph, this](uint32_t i, uint32_t j) -> float {
    if (i == j)
      return 0.0f;
    if (i >= graph.num_nodes())
      return std::numeric_limits<float>::infinity();

    auto nbrs = graph.neighbors(i);
    for (const auto &e : nbrs) {
      if (e.target == j && e.weight >= config_.epsilon) {
        // Connected with sufficient weight: distance is 0 (within epsilon)
        return 0.0f;
      }
    }
    return std::numeric_limits<float>::infinity(); // Not neighbors
  };

  // For the graph-based mode, we need epsilon to be >= 0 (any distance of 0
  // should be within range). We use a small positive epsilon for range_query.
  // However, range_query checks dist <= epsilon. Since connected pairs have
  // dist = 0.0 and epsilon >= 0, all directly connected nodes with sufficient
  // weight will be captured. Let's temporarily adjust epsilon for the generic
  // algorithm to work correctly.

  // Build the result using a direct graph-neighbor approach for efficiency
  DBSCANResult result;
  result.labels.assign(n, -1);

  std::vector<bool> visited(n, false);
  int32_t current_cluster = 0;

  for (uint32_t i = 0; i < n; ++i) {
    if (visited[i])
      continue;
    visited[i] = true;

    // Find graph neighbors of i (all direct edges with weight >= epsilon)
    std::vector<uint32_t> neighbors;
    neighbors.push_back(i); // self is always a neighbor
    if (i < graph.num_nodes()) {
      auto nbrs = graph.neighbors(i);
      for (const auto &e : nbrs) {
        if (e.weight >= config_.epsilon) {
          neighbors.push_back(e.target);
        }
      }
    }

    if (neighbors.size() < config_.min_points) {
      result.labels[i] = -1; // noise
    } else {
      // Expand cluster using graph neighbors
      result.labels[i] = current_cluster;

      for (std::size_t qi = 1; qi < neighbors.size(); ++qi) {
        uint32_t q = neighbors[qi];

        if (!visited[q]) {
          visited[q] = true;

          // Get q's neighbors
          std::vector<uint32_t> q_nbrs;
          q_nbrs.push_back(q);
          if (q < graph.num_nodes()) {
            auto edges = graph.neighbors(q);
            for (const auto &e : edges) {
              if (e.weight >= config_.epsilon) {
                q_nbrs.push_back(e.target);
              }
            }
          }

          if (q_nbrs.size() >= config_.min_points) {
            // q is a core point — add its neighbors
            for (uint32_t nn : q_nbrs) {
              if (result.labels[nn] < 0) {
                neighbors.push_back(nn);
              }
            }
          }
        }

        if (result.labels[q] < 0) {
          result.labels[q] = current_cluster;
        }
      }
      ++current_cluster;
    }
  }

  result.num_clusters = static_cast<uint32_t>(current_cluster);
  result.noise_count = static_cast<uint32_t>(
      std::count(result.labels.begin(), result.labels.end(), -1));

  return result;
}

// ---- Graph subset clustering ----------------------------------------------

DBSCANResult
DBSCAN::cluster_graph_subset(const core::Graph &graph,
                             std::span<const uint32_t> node_indices) const {
  if (node_indices.empty()) {
    return DBSCANResult{};
  }

  // Build a set for O(1) membership lookup
  std::unordered_set<uint32_t> subset(node_indices.begin(), node_indices.end());
  uint32_t n = static_cast<uint32_t>(node_indices.size());

  // Build local index: local_idx -> global_node_id
  // and reverse: global_node_id -> local_idx
  std::vector<uint32_t> local_to_global(node_indices.begin(),
                                        node_indices.end());
  std::unordered_map<uint32_t, uint32_t> global_to_local;
  for (uint32_t li = 0; li < n; ++li) {
    global_to_local[local_to_global[li]] = li;
  }

  DBSCANResult result;
  result.labels.assign(n, -1);

  std::vector<bool> visited(n, false);
  int32_t current_cluster = 0;

  for (uint32_t li = 0; li < n; ++li) {
    if (visited[li])
      continue;
    visited[li] = true;

    uint32_t global_i = local_to_global[li];

    // Find neighbors: edges from global_i that connect to nodes in the subset
    std::vector<uint32_t> neighbors_local; // local indices
    neighbors_local.push_back(li);         // self

    if (global_i < graph.num_nodes()) {
      auto edges = graph.neighbors(global_i);
      for (const auto &e : edges) {
        if (e.weight >= config_.epsilon) {
          auto it = global_to_local.find(e.target);
          if (it != global_to_local.end()) {
            neighbors_local.push_back(it->second);
          }
        }
      }
    }

    if (neighbors_local.size() < config_.min_points) {
      result.labels[li] = -1; // noise
    } else {
      // Expand cluster
      result.labels[li] = current_cluster;

      for (std::size_t qi = 1; qi < neighbors_local.size(); ++qi) {
        uint32_t q_local = neighbors_local[qi];

        if (!visited[q_local]) {
          visited[q_local] = true;

          uint32_t q_global = local_to_global[q_local];

          // Get q's neighbors within subset
          std::vector<uint32_t> q_nbrs_local;
          q_nbrs_local.push_back(q_local);

          if (q_global < graph.num_nodes()) {
            auto edges = graph.neighbors(q_global);
            for (const auto &e : edges) {
              if (e.weight >= config_.epsilon) {
                auto it = global_to_local.find(e.target);
                if (it != global_to_local.end()) {
                  q_nbrs_local.push_back(it->second);
                }
              }
            }
          }

          if (q_nbrs_local.size() >= config_.min_points) {
            for (uint32_t nn_local : q_nbrs_local) {
              if (result.labels[nn_local] < 0) {
                neighbors_local.push_back(nn_local);
              }
            }
          }
        }

        if (result.labels[q_local] < 0) {
          result.labels[q_local] = current_cluster;
        }
      }
      ++current_cluster;
    }
  }

  result.num_clusters = static_cast<uint32_t>(current_cluster);
  result.noise_count = static_cast<uint32_t>(
      std::count(result.labels.begin(), result.labels.end(), -1));

  return result;
}

// ---------------------------------------------------------------------------
// Auto-epsilon: k-NN distance heuristic for automatic DBSCAN epsilon
// ---------------------------------------------------------------------------

float estimate_epsilon(uint32_t num_items,
                       const DistanceFunction& dist_fn,
                       uint32_t k,
                       float percentile) {
    if (num_items == 0 || k == 0) return 0.0f;
    if (num_items <= k) return 0.0f;

    // Clamp percentile to [0, 1].
    percentile = std::clamp(percentile, 0.0f, 1.0f);

    // For each point, find the distance to its k-th nearest neighbor.
    std::vector<float> k_distances(num_items, 0.0f);

    for (uint32_t i = 0; i < num_items; ++i) {
        // Collect distances to all other points.
        std::vector<float> dists;
        dists.reserve(num_items - 1);

        for (uint32_t j = 0; j < num_items; ++j) {
            if (i == j) continue;
            dists.push_back(dist_fn(i, j));
        }

        // Partial sort to find the k-th smallest distance.
        if (dists.size() >= k) {
            std::nth_element(dists.begin(),
                             dists.begin() + static_cast<std::ptrdiff_t>(k - 1),
                             dists.end());
            k_distances[i] = dists[k - 1];
        } else if (!dists.empty()) {
            // Fewer than k neighbors — use the largest distance.
            k_distances[i] = *std::max_element(dists.begin(), dists.end());
        }
    }

    // Sort the k-distances.
    std::sort(k_distances.begin(), k_distances.end());

    // Pick the value at the given percentile.
    auto idx = static_cast<std::size_t>(
        percentile * static_cast<float>(num_items - 1));
    idx = std::min(idx, static_cast<std::size_t>(num_items - 1));

    return k_distances[idx];
}

float estimate_epsilon(const std::vector<std::vector<float>>& points,
                       uint32_t k,
                       float percentile) {
    if (points.empty()) return 0.0f;

    const std::size_t dim = points[0].size();
    auto num_items = static_cast<uint32_t>(points.size());

    DistanceFunction dist_fn = [&points, dim](uint32_t i, uint32_t j) -> float {
        return core::simd::distance_l2(points[i].data(), points[j].data(), dim);
    };

    return estimate_epsilon(num_items, std::move(dist_fn), k, percentile);
}

} // namespace apeiron::systems
