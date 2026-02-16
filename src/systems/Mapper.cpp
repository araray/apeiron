// src/systems/Mapper.cpp
// ============================================================================
// Apeiron — TDA Mapper Algorithm Implementation
// ============================================================================
//
// Implements the Mapper pipeline:
//   1. Evaluate lens function on all nodes
//   2. Build overlapping cover of the lens range
//   3. For each cover interval, cluster the preimage nodes via DBSCAN
//   4. Assemble the Reeb graph (nerve of the clustering)
//
// ============================================================================

#include "apeiron/systems/Mapper.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <queue>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>

namespace apeiron::systems {

// ============================================================================
// Built-in Lens Functions
// ============================================================================

LensFunction make_degree_lens(const core::Graph& graph) {
    // Precompute max degree for normalization
    uint32_t max_deg = 0;
    for (uint32_t i = 0; i < graph.num_nodes(); ++i) {
        max_deg = std::max(max_deg, graph.degree(i));
    }

    // Capture max_deg by value; graph by reference (caller must keep alive)
    float divisor = (max_deg > 0) ? static_cast<float>(max_deg) : 1.0f;
    return [&graph, divisor](uint32_t node_id) -> float {
        if (node_id >= graph.num_nodes()) return 0.0f;
        return static_cast<float>(graph.degree(node_id)) / divisor;
    };
}

LensFunction make_eccentricity_lens(const core::Graph& graph) {
    // Precompute eccentricity for all nodes via BFS.
    // eccentricity(v) = max_{u} d(v, u) where d is shortest path in hops.
    uint32_t n = graph.num_nodes();
    std::vector<float> eccentricity(n, 0.0f);

    for (uint32_t src = 0; src < n; ++src) {
        // BFS from src
        std::vector<int32_t> dist(n, -1);
        std::queue<uint32_t> q;
        dist[src] = 0;
        q.push(src);

        int32_t max_dist = 0;
        while (!q.empty()) {
            uint32_t u = q.front();
            q.pop();

            auto nbrs = graph.neighbors(u);
            for (const auto& e : nbrs) {
                if (e.target < n && dist[e.target] < 0) {
                    dist[e.target] = dist[u] + 1;
                    max_dist = std::max(max_dist, dist[e.target]);
                    q.push(e.target);
                }
            }
        }

        eccentricity[src] = static_cast<float>(max_dist);
    }

    // Normalize to [0, 1]
    float max_ecc = *std::max_element(eccentricity.begin(), eccentricity.end());
    if (max_ecc > 0.0f) {
        for (auto& e : eccentricity) {
            e /= max_ecc;
        }
    }

    return [ecc = std::move(eccentricity)](uint32_t node_id) -> float {
        if (node_id >= ecc.size()) return 0.0f;
        return ecc[node_id];
    };
}

LensFunction make_density_lens(const core::Graph& graph) {
    // Local edge density: ratio of edges among neighbors to max possible.
    // For node v with degree d, the max possible edges among its d neighbors
    // is d*(d-1)/2 (for an undirected graph).
    uint32_t n = graph.num_nodes();
    std::vector<float> density(n, 0.0f);

    for (uint32_t v = 0; v < n; ++v) {
        auto nbrs = graph.neighbors(v);
        uint32_t d = static_cast<uint32_t>(nbrs.size());
        if (d < 2) {
            density[v] = 0.0f;
            continue;
        }

        // Count edges among neighbors
        // Build a set of neighbor IDs for fast lookup
        std::unordered_set<uint32_t> nbr_set;
        for (const auto& e : nbrs) {
            nbr_set.insert(e.target);
        }

        uint32_t internal_edges = 0;
        for (const auto& e : nbrs) {
            auto target_nbrs = graph.neighbors(e.target);
            for (const auto& te : target_nbrs) {
                if (nbr_set.count(te.target) > 0) {
                    ++internal_edges;
                }
            }
        }

        // Each edge is counted twice (once from each endpoint), so divide by 2.
        // Maximum possible: d*(d-1)/2
        float max_edges = static_cast<float>(d) * static_cast<float>(d - 1) / 2.0f;
        density[v] = (max_edges > 0.0f)
                         ? (static_cast<float>(internal_edges) / 2.0f) / max_edges
                         : 0.0f;
    }

    return [dens = std::move(density)](uint32_t node_id) -> float {
        if (node_id >= dens.size()) return 0.0f;
        return dens[node_id];
    };
}

LensFunction make_component_lens(const core::Graph& graph) {
    // Assign each connected component a unique index, normalized to [0, 1].
    uint32_t n = graph.num_nodes();
    std::vector<int32_t> comp(n, -1);
    int32_t num_components = 0;

    for (uint32_t v = 0; v < n; ++v) {
        if (comp[v] >= 0) continue;

        // BFS to find connected component
        std::queue<uint32_t> q;
        q.push(v);
        comp[v] = num_components;

        while (!q.empty()) {
            uint32_t u = q.front();
            q.pop();

            auto nbrs = graph.neighbors(u);
            for (const auto& e : nbrs) {
                if (e.target < n && comp[e.target] < 0) {
                    comp[e.target] = num_components;
                    q.push(e.target);
                }
            }
        }

        ++num_components;
    }

    // Normalize: component_id / max(1, num_components - 1)
    float divisor = (num_components > 1)
                        ? static_cast<float>(num_components - 1)
                        : 1.0f;

    return [c = std::move(comp), divisor](uint32_t node_id) -> float {
        if (node_id >= c.size()) return 0.0f;
        return static_cast<float>(c[node_id]) / divisor;
    };
}

// ============================================================================
// Mapper Implementation
// ============================================================================

Mapper::Mapper(const MapperConfig& config) : config_(config) {
    if (config_.num_intervals == 0) {
        throw std::invalid_argument("Mapper: num_intervals must be > 0");
    }
    if (config_.overlap < 0.0f || config_.overlap >= 1.0f) {
        throw std::invalid_argument("Mapper: overlap must be in [0, 1)");
    }
}

// ---- Cover construction ---------------------------------------------------

std::vector<std::pair<float, float>> Mapper::build_cover(
    float min_val, float max_val) const
{
    std::vector<std::pair<float, float>> cover;

    if (min_val >= max_val) {
        // Degenerate case: all values are equal
        cover.emplace_back(min_val - 0.5f, max_val + 0.5f);
        return cover;
    }

    float range = max_val - min_val;

    // Each interval has base width:
    //   interval_width = range / (num_intervals - overlap * (num_intervals - 1))
    // Simplified: with overlap ratio r, the step between interval centers is:
    //   step = range / num_intervals
    // And each interval width = step / (1 - overlap)

    float step = range / static_cast<float>(config_.num_intervals);
    float interval_width = step / (1.0f - config_.overlap);

    // Add a small margin to ensure boundary points are captured
    float margin = range * 0.01f;

    for (uint32_t i = 0; i < config_.num_intervals; ++i) {
        float center = min_val + step * (static_cast<float>(i) + 0.5f);
        float low  = center - interval_width / 2.0f - margin;
        float high = center + interval_width / 2.0f + margin;

        // Clamp to data range with margin
        low  = std::max(low, min_val - margin);
        high = std::min(high, max_val + margin);

        cover.emplace_back(low, high);
    }

    return cover;
}

// ---- Preimage computation -------------------------------------------------

std::vector<uint32_t> Mapper::preimage(
    const std::vector<float>& lens_values,
    float low, float high) const
{
    std::vector<uint32_t> result;
    for (uint32_t i = 0; i < static_cast<uint32_t>(lens_values.size()); ++i) {
        if (lens_values[i] >= low && lens_values[i] <= high) {
            result.push_back(i);
        }
    }
    return result;
}

// ---- Main Mapper computation ----------------------------------------------

MapperResult Mapper::compute(
    const core::Graph& graph,
    LensFunction lens) const
{
    MapperResult result;
    uint32_t n = graph.num_nodes();

    if (n == 0) {
        return result;
    }

    // Step 1: Evaluate the lens function on all nodes
    result.lens_values.resize(n);
    float min_val = std::numeric_limits<float>::max();
    float max_val = std::numeric_limits<float>::lowest();

    for (uint32_t i = 0; i < n; ++i) {
        float val = lens(i);
        result.lens_values[i] = val;
        min_val = std::min(min_val, val);
        max_val = std::max(max_val, val);
    }

    // Step 2: Build the cover (overlapping intervals)
    result.intervals = build_cover(min_val, max_val);

    // Step 3: For each cover interval, get preimage and cluster with DBSCAN
    DBSCAN dbscan(config_.dbscan);
    result.node_to_reeb.resize(n);
    uint32_t reeb_node_counter = 0;

    // Track which Reeb nodes each original node belongs to (for nerve construction)
    // original_node -> {reeb_node_id_0, reeb_node_id_1, ...}
    std::unordered_map<uint32_t, std::vector<uint32_t>> node_reeb_map;

    for (uint32_t interval_idx = 0;
         interval_idx < static_cast<uint32_t>(result.intervals.size());
         ++interval_idx)
    {
        auto [low, high] = result.intervals[interval_idx];
        float center = (low + high) / 2.0f;

        // Get preimage: nodes whose lens value falls in [low, high]
        auto preimage_nodes = preimage(result.lens_values, low, high);

        if (preimage_nodes.empty()) continue;

        // Cluster the preimage nodes using DBSCAN
        // We use the subset-based graph clustering so that only edges
        // within the preimage are considered.
        auto clustering = dbscan.cluster_graph_subset(graph, preimage_nodes);

        // Create Reeb nodes from clusters
        // Gather members per cluster (skip noise points: label == -1)
        std::unordered_map<int32_t, std::vector<uint32_t>> clusters_map;
        for (uint32_t li = 0; li < static_cast<uint32_t>(preimage_nodes.size()); ++li) {
            int32_t label = clustering.labels[li];
            if (label >= 0) {
                clusters_map[label].push_back(preimage_nodes[li]);
            }
        }

        // If no clusters were formed (all noise), treat all preimage nodes
        // as a single cluster to avoid losing data.
        if (clusters_map.empty() && !preimage_nodes.empty()) {
            clusters_map[0] = std::vector<uint32_t>(
                preimage_nodes.begin(), preimage_nodes.end());
        }

        for (auto& [cluster_label, members] : clusters_map) {
            uint32_t reeb_id = reeb_node_counter++;

            ReebNode rn;
            rn.id = reeb_id;
            rn.interval_index = interval_idx;
            rn.members = std::move(members);
            rn.interval_center = center;

            // Record membership for nerve construction
            for (uint32_t orig : rn.members) {
                result.node_to_reeb[orig].push_back(reeb_id);
                node_reeb_map[orig].push_back(reeb_id);
            }

            result.nodes.push_back(std::move(rn));
        }
    }

    // Step 4: Build the Reeb graph (nerve)
    // Two Reeb nodes are connected if they share at least one original node.
    result.reeb_graph = core::Graph(reeb_node_counter);

    // For each original node that belongs to multiple Reeb nodes,
    // connect those Reeb nodes.
    std::unordered_set<uint64_t> added_edges; // packed (min, max) pair

    for (const auto& [orig_node, reeb_ids] : node_reeb_map) {
        if (reeb_ids.size() < 2) continue;

        for (std::size_t a = 0; a < reeb_ids.size(); ++a) {
            for (std::size_t b = a + 1; b < reeb_ids.size(); ++b) {
                uint32_t ra = reeb_ids[a];
                uint32_t rb = reeb_ids[b];

                // Pack edge as a single uint64_t for dedup
                uint32_t lo = std::min(ra, rb);
                uint32_t hi = std::max(ra, rb);
                uint64_t key = (static_cast<uint64_t>(lo) << 32) | hi;

                if (added_edges.insert(key).second) {
                    // New edge — weight = number of shared members
                    // (we'll count properly after, but start with 1.0)
                    result.reeb_graph.add_edge(ra, rb, 1.0f, 1.0f,
                                               core::EdgeType::Original);
                }
            }
        }
    }

    // Refine edge weights: weight = number of shared original nodes
    // (Jaccard similarity could also be used)
    for (const auto& edge_key : added_edges) {
        uint32_t ra = static_cast<uint32_t>(edge_key >> 32);
        uint32_t rb = static_cast<uint32_t>(edge_key & 0xFFFFFFFF);

        // Count shared members
        const auto& members_a = result.nodes[ra].members;
        const auto& members_b = result.nodes[rb].members;

        std::unordered_set<uint32_t> set_a(members_a.begin(), members_a.end());
        uint32_t shared = 0;
        for (uint32_t m : members_b) {
            if (set_a.count(m) > 0) ++shared;
        }

        if (shared > 0) {
            // Update weight with shared count
            auto nbrs = result.reeb_graph.neighbors_mut(ra);
            for (auto& e : nbrs) {
                if (e.target == rb) {
                    e.weight = static_cast<float>(shared);
                    break;
                }
            }
            auto nbrs_b = result.reeb_graph.neighbors_mut(rb);
            for (auto& e : nbrs_b) {
                if (e.target == ra) {
                    e.weight = static_cast<float>(shared);
                    break;
                }
            }
        }
    }

    return result;
}

} // namespace apeiron::systems
