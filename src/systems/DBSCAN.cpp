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
#include <numeric>
#include <cmath>
#include <stdexcept>
#include <unordered_set>

namespace apeiron::systems {

// ---- Construction ---------------------------------------------------------

DBSCAN::DBSCAN(const DBSCANConfig &config) : config_(config) {}

// ---- Core algorithm helpers -----------------------------------------------

std::vector<uint32_t>
DBSCAN::range_query(uint32_t item_idx, uint32_t num_items,
                    const DistanceFunction &dist_fn, float epsilon) const {
  std::vector<uint32_t> neighbors;
  for (uint32_t j = 0; j < num_items; ++j) {
    if (dist_fn(item_idx, j) <= epsilon) {
      neighbors.push_back(j);
    }
  }
  return neighbors;
}

void DBSCAN::expand_cluster(int32_t cluster_id, uint32_t point_idx,
                            std::vector<uint32_t> &neighbors,
                            uint32_t num_items, const DistanceFunction &dist_fn,
                            float epsilon, std::vector<int32_t> &labels,
                            std::vector<bool> &visited) const {
  labels[point_idx] = cluster_id;

  // Process the neighbor queue (may grow as we discover new core points).
  // Use index-based iteration since the vector may be appended to.
  for (std::size_t i = 0; i < neighbors.size(); ++i) {
    uint32_t q = neighbors[i];

    if (!visited[q]) {
      visited[q] = true;

      auto q_neighbors = range_query(q, num_items, dist_fn, epsilon);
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
  return cluster_with_epsilon(num_items, std::move(dist_fn), config_.epsilon);
}

DBSCANResult
DBSCAN::cluster_with_epsilon(uint32_t num_items, DistanceFunction dist_fn,
                             float epsilon) const {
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

    auto neighbors = range_query(i, num_items, dist_fn, epsilon);

    if (neighbors.size() < config_.min_points) {
      // Mark as noise (may be reclaimed later by a neighboring cluster)
      result.labels[i] = -1;
    } else {
      // Start a new cluster
      expand_cluster(current_cluster, i, neighbors, num_items, dist_fn,
                     epsilon, result.labels, visited);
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

  // Resolve the kAutoEpsilon sentinel via the k-NN distance heuristic.
  // (Point-mode only: the graph-based entries treat epsilon as an
  // edge-weight threshold, where a k-NN heuristic is not meaningful.)
  float epsilon = config_.epsilon;
  if (epsilon == kAutoEpsilon) {
    epsilon = estimate_epsilon(num_items, dist_fn, config_.auto_epsilon_k,
                               config_.auto_epsilon_percentile);
  }

  return cluster_with_epsilon(num_items, std::move(dist_fn), epsilon);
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
  DBSCANResult result;
  const auto n = static_cast<uint32_t>(node_indices.size());
  result.labels.assign(n, -1);
  if (n == 0) return result;

  std::unordered_map<uint32_t, uint32_t> local;
  for (uint32_t li = 0; li < n; ++li) local.emplace(node_indices[li], li);

  // Distinct other subset nodes reached by an eligible relation.
  std::vector<std::vector<uint32_t>> nbrs(n);
  for (uint32_t li = 0; li < n; ++li) {
    const uint32_t g = node_indices[li];
    if (g >= graph.num_nodes()) continue;
    for (const auto &e : graph.neighbors(g)) {
      if (!(e.weight >= config_.epsilon)) continue;
      if (const auto it = local.find(e.target); it != local.end() && it->second != li)
        nbrs[li].push_back(it->second);
    }
    std::sort(nbrs[li].begin(), nbrs[li].end());
    nbrs[li].erase(std::unique(nbrs[li].begin(), nbrs[li].end()), nbrs[li].end());
  }
  return cluster_neighborhoods(nbrs, node_indices, config_.min_points);
}

DBSCANResult DBSCAN::cluster_points_subset(std::span<const uint32_t> node_indices,
                                           const std::function<const float *(uint32_t)> &vector_of,
                                           uint32_t dim, std::vector<uint32_t> *unmeasured) const {
  const auto n = static_cast<uint32_t>(node_indices.size());
  std::vector<const float *> v(n, nullptr);
  for (uint32_t li = 0; li < n; ++li) {
    v[li] = dim > 0 ? vector_of(node_indices[li]) : nullptr;
    if (!v[li] && unmeasured) unmeasured->push_back(li);
  }
  const double eps2 = static_cast<double>(config_.epsilon) * static_cast<double>(config_.epsilon);
  std::vector<std::vector<uint32_t>> nbrs(n);
  for (uint32_t a = 0; a < n; ++a) {
    if (!v[a]) continue;
    for (uint32_t b = a + 1; b < n; ++b) {
      if (!v[b]) continue;
      double d2 = 0.0;
      for (uint32_t k = 0; k < dim && d2 <= eps2; ++k) {
        const double t = static_cast<double>(v[a][k]) - static_cast<double>(v[b][k]);
        d2 += t * t;
      }
      if (d2 <= eps2) {
        nbrs[a].push_back(b);
        nbrs[b].push_back(a);
      }
    }
  }
  return cluster_neighborhoods(nbrs, node_indices, config_.min_points);
}

DBSCANResult DBSCAN::cluster_neighborhoods(const std::vector<std::vector<uint32_t>> &nbrs,
                                           std::span<const uint32_t> node_indices, uint32_t min_points) {
  DBSCANResult result;
  const auto n = static_cast<uint32_t>(nbrs.size());
  result.labels.assign(n, -1);
  std::vector<char> core(n, 0);
  for (uint32_t li = 0; li < n; ++li)
    core[li] = (1 + nbrs[li].size() >= min_points) ? 1 : 0;

  // Core components through core-to-core relations (either direction).
  std::vector<uint32_t> parent(n);
  std::iota(parent.begin(), parent.end(), 0u);
  const auto find = [&](uint32_t x) {
    while (parent[x] != x) x = parent[x] = parent[parent[x]];
    return x;
  };
  for (uint32_t li = 0; li < n; ++li)
    if (core[li])
      for (const auto q : nbrs[li])
        if (core[q]) {
          const auto a = find(li), b = find(q);
          if (a != b) parent[std::max(a, b)] = std::min(a, b);
        }
  // Key: the smallest node id among a component's cores.
  std::unordered_map<uint32_t, uint32_t> key_of_root;
  for (uint32_t li = 0; li < n; ++li)
    if (core[li]) {
      const auto r = find(li);
      const auto it = key_of_root.find(r);
      if (it == key_of_root.end() || node_indices[li] < it->second) key_of_root[r] = node_indices[li];
    }
  std::vector<uint32_t> keys;
  for (const auto &[r, k] : key_of_root) keys.push_back(k);
  std::sort(keys.begin(), keys.end());
  std::unordered_map<uint32_t, int32_t> label_of_key;
  for (std::size_t i = 0; i < keys.size(); ++i) label_of_key[keys[i]] = static_cast<int32_t>(i);
  for (uint32_t li = 0; li < n; ++li)
    if (core[li]) result.labels[li] = label_of_key[key_of_root[find(li)]];

  // Border points: reached by a core; the smallest label wins.
  std::vector<std::vector<int32_t>> reach(n);
  for (uint32_t li = 0; li < n; ++li)
    if (core[li])
      for (const auto q : nbrs[li])
        reach[q].push_back(result.labels[li]);  // read for non-cores only
  for (uint32_t li = 0; li < n; ++li) {
    if (core[li] || reach[li].empty()) continue;
    auto &r = reach[li];
    std::sort(r.begin(), r.end());
    r.erase(std::unique(r.begin(), r.end()), r.end());
    result.labels[li] = r.front();
    if (r.size() > 1) result.border_alternatives.push_back({li, std::vector<int32_t>(r.begin() + 1, r.end())});
  }

  result.num_clusters = static_cast<uint32_t>(keys.size());
  result.noise_count = static_cast<uint32_t>(std::count(result.labels.begin(), result.labels.end(), -1));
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
