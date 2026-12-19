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
#include <map>
#include <tuple>
#include <numeric>
#include <queue>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>

namespace apeiron::systems {

// ============================================================================
// Built-in Lens Functions
// ============================================================================

LensFunction make_degree_lens(const core::Graph &graph) {
  // Precompute max degree for normalization
  uint32_t max_deg = 0;
  for (uint32_t i = 0; i < graph.num_nodes(); ++i) {
    max_deg = std::max(max_deg, graph.degree(i));
  }

  // Capture max_deg by value; graph by reference (caller must keep alive)
  float divisor = (max_deg > 0) ? static_cast<float>(max_deg) : 1.0f;
  return [&graph, divisor](uint32_t node_id) -> float {
    if (node_id >= graph.num_nodes())
      return 0.0f;
    return static_cast<float>(graph.degree(node_id)) / divisor;
  };
}

LensFunction make_eccentricity_lens(const core::Graph &graph) {
  return make_eccentricity_lens(graph, core::OpControl{}, nullptr);
}

LensFunction make_eccentricity_lens(const core::Graph &graph,
                                    const core::OpControl &control,
                                    core::StopReason *stopped) {
  // Precompute eccentricity for all nodes via BFS.
  // eccentricity(v) = max_{u} d(v, u) where d is shortest path in hops.
  uint32_t n = graph.num_nodes();
  std::vector<float> eccentricity(n, 0.0f);

  core::OpMeter meter(control);
  for (uint32_t src = 0; src < n; ++src) {
    if (meter.check_now()) {
      if (stopped) *stopped = meter.reason();
      return {};
    }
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
      for (const auto &e : nbrs) {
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
    for (auto &e : eccentricity) {
      e /= max_ecc;
    }
  }

  return [ecc = std::move(eccentricity)](uint32_t node_id) -> float {
    if (node_id >= ecc.size())
      return 0.0f;
    return ecc[node_id];
  };
}

LensFunction make_density_lens(const core::Graph &graph) {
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
    for (const auto &e : nbrs) {
      nbr_set.insert(e.target);
    }

    uint32_t internal_edges = 0;
    for (const auto &e : nbrs) {
      auto target_nbrs = graph.neighbors(e.target);
      for (const auto &te : target_nbrs) {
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
    if (node_id >= dens.size())
      return 0.0f;
    return dens[node_id];
  };
}

LensFunction make_component_lens(const core::Graph &graph) {
  // Assign each connected component a unique index, normalized to [0, 1].
  uint32_t n = graph.num_nodes();
  std::vector<int32_t> comp(n, -1);
  int32_t num_components = 0;

  for (uint32_t v = 0; v < n; ++v) {
    if (comp[v] >= 0)
      continue;

    // BFS to find connected component
    std::queue<uint32_t> q;
    q.push(v);
    comp[v] = num_components;

    while (!q.empty()) {
      uint32_t u = q.front();
      q.pop();

      auto nbrs = graph.neighbors(u);
      for (const auto &e : nbrs) {
        if (e.target < n && comp[e.target] < 0) {
          comp[e.target] = num_components;
          q.push(e.target);
        }
      }
    }

    ++num_components;
  }

  // Normalize: component_id / max(1, num_components - 1)
  float divisor =
      (num_components > 1) ? static_cast<float>(num_components - 1) : 1.0f;

  return [c = std::move(comp), divisor](uint32_t node_id) -> float {
    if (node_id >= c.size())
      return 0.0f;
    return static_cast<float>(c[node_id]) / divisor;
  };
}

// ============================================================================
// Mapper Implementation
// ============================================================================

Mapper::Mapper(const MapperConfig &config) : config_(config) {
  if (config_.num_intervals == 0) {
    throw std::invalid_argument("Mapper: num_intervals must be > 0");
  }
  if (config_.overlap < 0.0f || config_.overlap >= 1.0f) {
    throw std::invalid_argument("Mapper: overlap must be in [0, 1)");
  }
}

// ---- Cover construction ---------------------------------------------------

std::vector<std::pair<float, float>> Mapper::build_cover(float min_val,
                                                         float max_val) const {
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
    float low = center - interval_width / 2.0f - margin;
    float high = center + interval_width / 2.0f + margin;

    // Clamp to data range with margin
    low = std::max(low, min_val - margin);
    high = std::min(high, max_val + margin);

    cover.emplace_back(low, high);
  }

  return cover;
}

// ---- Preimage computation -------------------------------------------------

std::vector<uint32_t> Mapper::preimage(const std::vector<float> &lens_values,
                                       float low, float high) const {
  std::vector<uint32_t> result;
  for (uint32_t i = 0; i < static_cast<uint32_t>(lens_values.size()); ++i) {
    if (lens_values[i] >= low && lens_values[i] <= high) {
      result.push_back(i);
    }
  }
  return result;
}

// ---- Main Mapper computation ----------------------------------------------

MapperResult Mapper::compute(const core::Graph &graph,
                             LensFunction lens) const {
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

  // Track which Reeb nodes each original node belongs to (for nerve
  // construction) original_node -> {reeb_node_id_0, reeb_node_id_1, ...}
  std::unordered_map<uint32_t, std::vector<uint32_t>> node_reeb_map;
  std::vector<uint8_t> was_noise(n, 0);

  for (uint32_t interval_idx = 0;
       interval_idx < static_cast<uint32_t>(result.intervals.size());
       ++interval_idx) {
    if (const auto stop = config_.control.check(); stop != core::StopReason::None) {
      MapperResult stopped;
      stopped.stop_reason = stop;
      return stopped;
    }
    auto [low, high] = result.intervals[interval_idx];
    float center = (low + high) / 2.0f;

    // Get preimage: nodes whose lens value falls in [low, high]
    auto preimage_nodes = preimage(result.lens_values, low, high);

    if (preimage_nodes.empty())
      continue;

    // Cluster the preimage nodes using DBSCAN
    // We use the subset-based graph clustering so that only edges
    // within the preimage are considered.
    std::vector<uint32_t> cell_unmeasured;
    auto clustering = config_.point_vector
                          ? dbscan.cluster_points_subset(preimage_nodes, config_.point_vector, config_.point_dim,
                                                         &cell_unmeasured)
                          : dbscan.cluster_graph_subset(graph, preimage_nodes);
    for (const auto li : cell_unmeasured) result.unmeasured.push_back(preimage_nodes[li]);

    // Create Reeb nodes from clusters
    // Gather members per cluster (skip noise points: label == -1)
    // Ordered by label, so Reeb ids follow the clusters' stable keys.
    std::map<int32_t, std::vector<uint32_t>> clusters_map;
    std::vector<uint32_t> cell_noise;
    for (uint32_t li = 0; li < static_cast<uint32_t>(preimage_nodes.size());
         ++li) {
      int32_t label = clustering.labels[li];
      if (label >= 0) {
        clusters_map[label].push_back(preimage_nodes[li]);
      } else if (!std::binary_search(cell_unmeasured.begin(), cell_unmeasured.end(), li)) {
        cell_noise.push_back(preimage_nodes[li]);  // unmeasured is not noise
      }
    }

    // Noise is not a group (STR-02). Only the explicit legacy option turns
    // an all-noise cell into one Reeb node.
    if (config_.group_noise && clusters_map.empty() && !preimage_nodes.empty()) {
      clusters_map[0] =
          std::vector<uint32_t>(preimage_nodes.begin(), preimage_nodes.end());
      cell_noise.clear();
    }
    for (uint32_t v : cell_noise) was_noise[v] = 1;

    std::map<int32_t, uint32_t> reeb_of_label;
    for (auto &[cluster_label, members] : clusters_map) {
      uint32_t reeb_id = reeb_node_counter++;
      reeb_of_label[cluster_label] = reeb_id;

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
    for (const auto &b : clustering.border_alternatives) {
      const auto own = reeb_of_label.find(clustering.labels[b.index]);
      if (own == reeb_of_label.end()) continue;
      MapperResult::BorderAlternative alt{preimage_nodes[b.index], own->second, {}};
      for (const auto l : b.alternatives)
        if (const auto it = reeb_of_label.find(l); it != reeb_of_label.end()) alt.alternatives.push_back(it->second);
      if (!alt.alternatives.empty()) result.border_alternatives.push_back(std::move(alt));
    }
  }

  std::sort(result.unmeasured.begin(), result.unmeasured.end());
  result.unmeasured.erase(std::unique(result.unmeasured.begin(), result.unmeasured.end()), result.unmeasured.end());

  // Step 4: Build the Reeb graph (nerve)
  // Two Reeb nodes are connected if they share at least one original node.
  result.reeb_graph = core::Graph(reeb_node_counter);

  // For each original node that belongs to multiple Reeb nodes,
  // connect those Reeb nodes.
  std::unordered_set<uint64_t> added_edges; // packed (min, max) pair

  for (const auto &[orig_node, reeb_ids] : node_reeb_map) {
    if (reeb_ids.size() < 2)
      continue;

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
  for (const auto &edge_key : added_edges) {
    uint32_t ra = static_cast<uint32_t>(edge_key >> 32);
    uint32_t rb = static_cast<uint32_t>(edge_key & 0xFFFFFFFF);

    // Count shared members
    const auto &members_a = result.nodes[ra].members;
    const auto &members_b = result.nodes[rb].members;

    std::unordered_set<uint32_t> set_a(members_a.begin(), members_a.end());
    uint32_t shared = 0;
    for (uint32_t m : members_b) {
      if (set_a.count(m) > 0)
        ++shared;
    }

    if (shared > 0) {
      // Update weight with shared count
      auto nbrs = result.reeb_graph.neighbors_mut(ra);
      for (auto &e : nbrs) {
        if (e.target == rb) {
          e.weight = static_cast<float>(shared);
          break;
        }
      }
      auto nbrs_b = result.reeb_graph.neighbors_mut(rb);
      for (auto &e : nbrs_b) {
        if (e.target == ra) {
          e.weight = static_cast<float>(shared);
          break;
        }
      }
    }
  }

  for (uint32_t v = 0; v < n; ++v) {
    if (was_noise[v]) result.noise_points.push_back(v);
    if (result.node_to_reeb[v].empty()) result.unassigned.push_back(v);
  }
  return result;
}

MapperSummary summarize(const MapperResult& m, const std::function<bool(uint32_t)>& visible) {
    MapperSummary s;
    s.cells = static_cast<uint32_t>(m.intervals.size());
    std::vector<bool> occupied(m.intervals.size(), false);
    std::vector<bool> noise(m.node_to_reeb.size(), false);
    for (const auto n : m.noise_points)
        if (n < noise.size()) noise[n] = true;
    uint64_t memberships = 0;
    for (uint32_t n = 0; n < m.node_to_reeb.size(); ++n) {
        if (!visible(n)) continue;
        ++s.points;
        if (n < m.lens_values.size())
            for (std::size_t i = 0; i < m.intervals.size(); ++i)
                if (m.lens_values[n] >= m.intervals[i].first && m.lens_values[n] <= m.intervals[i].second)
                    occupied[i] = true;
        const auto c = static_cast<uint32_t>(m.node_to_reeb[n].size());
        if (c == 0) {
            ++s.unassigned;
            if (noise[n]) ++s.noise_only;
            continue;
        }
        ++s.assigned;
        memberships += c;
        s.max_memberships = std::max(s.max_memberships, c);
        if (c > 1) ++s.multi_member;
    }
    for (const bool o : occupied) s.empty_cells += o ? 0u : 1u;
    if (s.points) s.assigned_fraction = static_cast<double>(s.assigned) / static_cast<double>(s.points);
    if (s.assigned) s.mean_memberships = static_cast<double>(memberships) / static_cast<double>(s.assigned);
    // The nerve over clusters with a visible member: union-find on links.
    std::vector<bool> live(m.nodes.size(), false);
    for (std::size_t i = 0; i < m.nodes.size(); ++i)
        live[i] = std::any_of(m.nodes[i].members.begin(), m.nodes[i].members.end(), visible);
    std::vector<uint32_t> parent(m.nodes.size());
    for (uint32_t i = 0; i < parent.size(); ++i) parent[i] = i;
    const auto find = [&](uint32_t v) {
        while (parent[v] != v) v = parent[v] = parent[parent[v]];
        return v;
    };
    std::vector<uint32_t> degree(m.nodes.size(), 0);
    m.reeb_graph.for_each_edge([&](uint32_t u, const core::HalfEdge& e) {
        const uint32_t v = e.target;
        if (u == v || u >= live.size() || v >= live.size() || !live[u] || !live[v] || u > v) return;
        ++degree[u];
        ++degree[v];
        parent[find(u)] = find(v);
    });
    for (uint32_t i = 0; i < m.nodes.size(); ++i) {
        if (!live[i]) continue;
        ++s.clusters;
        if (find(i) == i) ++s.components;
        if (degree[i] == 0) ++s.isolated_clusters;
    }
    return s;
}

namespace {

std::optional<std::unordered_set<uint64_t>> co_member_pairs(const MapperResult& m, const std::function<bool(uint32_t)>& visible,
                                                            uint64_t max_pairs) {
    std::unordered_set<uint64_t> pairs;
    for (const auto& c : m.nodes) {
        std::vector<uint32_t> v;
        for (const auto n : c.members)
            if (visible(n)) v.push_back(n);
        std::sort(v.begin(), v.end());
        v.erase(std::unique(v.begin(), v.end()), v.end());
        for (std::size_t i = 0; i < v.size(); ++i)
            for (std::size_t j = i + 1; j < v.size(); ++j) {
                pairs.insert((static_cast<uint64_t>(v[i]) << 32) | v[j]);
                if (pairs.size() > max_pairs) return std::nullopt;
            }
    }
    return pairs;
}

}  // namespace

std::optional<double> co_membership_jaccard(const MapperResult& a, const MapperResult& b,
                                            const std::function<bool(uint32_t)>& visible, uint64_t max_pairs) {
    const auto pa = co_member_pairs(a, visible, max_pairs);
    const auto pb = co_member_pairs(b, visible, max_pairs);
    if (!pa || !pb) return std::nullopt;
    uint64_t both = 0;
    for (const auto p : *pa) both += pb->count(p);
    const uint64_t either = pa->size() + pb->size() - both;
    if (either == 0) return std::nullopt;
    return static_cast<double>(both) / static_cast<double>(either);
}

MapperNerve mapper_nerve(const MapperResult& m, const std::function<bool(uint32_t)>& visible,
                         uint64_t max_triples) {
    MapperNerve out;
    const auto k = static_cast<uint32_t>(m.nodes.size());
    std::vector<uint64_t> size(k, 0);
    std::map<std::pair<uint32_t, uint32_t>, uint64_t> pairs;
    std::map<std::tuple<uint32_t, uint32_t, uint32_t>, uint64_t> triples;
    uint64_t work = 0;
    for (uint32_t p = 0; p < m.node_to_reeb.size(); ++p) {
        if (!visible(p)) continue;
        std::vector<uint32_t> cs(m.node_to_reeb[p]);
        std::sort(cs.begin(), cs.end());
        cs.erase(std::unique(cs.begin(), cs.end()), cs.end());
        for (const auto c : cs)
            if (c < k) ++size[c];
        for (std::size_t i = 0; i < cs.size(); ++i)
            for (std::size_t j = i + 1; j < cs.size(); ++j) {
                ++pairs[{cs[i], cs[j]}];
                for (std::size_t l = j + 1; l < cs.size(); ++l) {
                    if (work >= max_triples) {
                        out.complete = false;
                        continue;
                    }
                    ++work;
                    ++triples[{cs[i], cs[j], cs[l]}];
                }
            }
    }
    for (const auto& [ab, shared] : pairs) {
        const uint64_t either = size[ab.first] + size[ab.second] - shared;
        out.links.push_back({ab.first, ab.second, shared,
                             either ? static_cast<double>(shared) / static_cast<double>(either) : 0.0});
    }
    for (const auto& [abc, shared] : triples)
        out.triangles.push_back({std::get<0>(abc), std::get<1>(abc), std::get<2>(abc), shared});
    // Hollow triples: every pair linked, no common point.
    std::vector<std::vector<uint32_t>> adj(k);
    for (const auto& l : out.links) adj[l.a].push_back(l.b);
    for (uint32_t a = 0; a < k; ++a)
        for (std::size_t i = 0; i < adj[a].size(); ++i)
            for (std::size_t j = i + 1; j < adj[a].size(); ++j) {
                const uint32_t b = adj[a][i], c = adj[a][j];
                if (!pairs.count({b, c})) continue;
                if (!triples.count({a, b, c})) ++out.hollow_triples;
            }
    return out;
}

} // namespace apeiron::systems
