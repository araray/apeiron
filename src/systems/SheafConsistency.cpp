// src/systems/SheafConsistency.cpp
// ============================================================================
// Apeiron — Sheaf Consistency Engine Implementation
// ============================================================================
//
// Implements discrete sheaf cohomology over the knowledge graph:
//   1. Coboundary computation: δ(u,v) = ‖F(u) − F(v)‖₂ for each edge
//   2. Per-node scoring: mean/max coboundary norm over incident edges
//   3. Connected component analysis: H⁰ ≈ components with all-consistent edges
//   4. Global statistics: Frobenius norm, mean/median/max delta
//
// The algorithm processes edges once (undirected — each edge counted once
// using the convention source < target), computing SIMD-accelerated L2
// distances between embedding vectors.
//
// ============================================================================

#include "apeiron/systems/SheafConsistency.hpp"
#include "apeiron/core/SimdVec.hpp"

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <numeric>
#include <sstream>
#include <vector>

namespace apeiron::systems {

// ---- Union-Find for connected component analysis ----------------------------

namespace {

/// Disjoint-set (union-find) with path compression and union by rank.
/// Used to compute consistent connected components.
class UnionFind {
public:
    explicit UnionFind(uint32_t n)
        : parent_(n), rank_(n, 0) {
        std::iota(parent_.begin(), parent_.end(), 0u);
    }

    uint32_t find(uint32_t x) {
        while (parent_[x] != x) {
            parent_[x] = parent_[parent_[x]]; // Path halving
            x = parent_[x];
        }
        return x;
    }

    void unite(uint32_t a, uint32_t b) {
        a = find(a);
        b = find(b);
        if (a == b) return;
        if (rank_[a] < rank_[b]) std::swap(a, b);
        parent_[b] = a;
        if (rank_[a] == rank_[b]) ++rank_[a];
    }

    /// Count distinct components among the first n elements.
    [[nodiscard]] uint32_t count_components(uint32_t n) {
        std::vector<bool> seen(n, false);
        uint32_t count = 0;
        for (uint32_t i = 0; i < n; ++i) {
            uint32_t root = find(i);
            if (root < n && !seen[root]) {
                seen[root] = true;
                ++count;
            }
        }
        return count;
    }

private:
    std::vector<uint32_t> parent_;
    std::vector<uint32_t> rank_;
};

/// Compute the L2 distance between two embedding vectors.
/// Delegates to SIMD-accelerated kernel when available.
float embedding_distance(const float* a, const float* b, uint32_t dim) {
    return core::simd::distance_l2(a, b, static_cast<std::size_t>(dim));
}

} // anonymous namespace

// ---- Single-node consistency ------------------------------------------------

NodeConsistency compute_node_consistency(
    uint32_t node_id,
    const VectorAccessor& get_vector,
    const NeighborAccessor& get_neighbors,
    uint32_t embed_dim,
    float threshold)
{
    NodeConsistency nc;
    nc.node_id = node_id;

    const float* vec_u = get_vector(node_id);
    if (!vec_u || embed_dim == 0) {
        // No embedding available — cannot compute
        return nc;
    }

    auto neighbors = get_neighbors(node_id);
    nc.degree = static_cast<uint32_t>(neighbors.size());

    if (neighbors.empty()) {
        // Isolated node: trivially consistent (vacuously true)
        nc.score = 0.0f;
        nc.max_edge_delta = 0.0f;
        return nc;
    }

    double sum_delta = 0.0;
    float max_delta = 0.0f;

    for (auto& [nbr_id, _weight] : neighbors) {
        const float* vec_v = get_vector(nbr_id);
        if (!vec_v) continue; // Skip neighbors without vectors

        float delta = embedding_distance(vec_u, vec_v, embed_dim);
        sum_delta += static_cast<double>(delta);
        max_delta = std::max(max_delta, delta);
    }

    nc.score = (nc.degree > 0)
        ? static_cast<float>(sum_delta / static_cast<double>(nc.degree))
        : 0.0f;
    nc.max_edge_delta = max_delta;
    nc.flagged = nc.score > threshold;

    return nc;
}

// ---- Full graph consistency -------------------------------------------------

ConsistencyResult compute_consistency(
    const VectorAccessor& get_vector,
    const NeighborAccessor& get_neighbors,
    uint32_t num_nodes,
    uint32_t embed_dim,
    const SheafConfig& config)
{
    ConsistencyResult result;
    result.threshold_used = config.threshold;

    if (num_nodes == 0 || embed_dim == 0) {
        return result;
    }

    // -- Determine which nodes to process --
    std::vector<uint32_t> active_nodes;
    if (config.sample > 0 && config.sample < num_nodes) {
        // Deterministic sampling: evenly spaced nodes
        active_nodes.reserve(config.sample);
        float step = static_cast<float>(num_nodes) / static_cast<float>(config.sample);
        for (uint32_t i = 0; i < config.sample; ++i) {
            active_nodes.push_back(
                static_cast<uint32_t>(static_cast<float>(i) * step));
        }
    } else {
        // Use all nodes
        active_nodes.resize(num_nodes);
        std::iota(active_nodes.begin(), active_nodes.end(), 0u);
    }

    uint32_t n = static_cast<uint32_t>(active_nodes.size());

    // -- Build lookup set for active nodes (for edge dedup) --
    std::vector<bool> is_active(num_nodes, false);
    for (uint32_t nid : active_nodes) {
        if (nid < num_nodes) is_active[nid] = true;
    }

    // -- Per-node accumulators --
    struct NodeAcc {
        double sum_delta     = 0.0;
        float  max_delta     = 0.0f;
        uint32_t edge_count  = 0;
    };
    std::vector<NodeAcc> node_accs(num_nodes);

    // -- Collect edge coboundaries (undirected: source < target) --
    std::vector<EdgeCoboundary> all_edges;
    all_edges.reserve(n * 4u); // Heuristic pre-allocation

    double sum_sq = 0.0;  // For Frobenius norm
    double sum_delta = 0.0;
    float global_max = 0.0f;
    uint32_t inconsistent_count = 0;

    for (uint32_t uid : active_nodes) {
        const float* vec_u = get_vector(uid);
        if (!vec_u) continue;

        auto neighbors = get_neighbors(uid);
        for (auto& [vid, _weight] : neighbors) {
            // Undirected: only process each edge once (u < v)
            if (uid >= vid) continue;
            // Only count edges where both endpoints are active
            if (vid >= num_nodes || !is_active[vid]) continue;

            const float* vec_v = get_vector(vid);
            if (!vec_v) continue;

            float delta = embedding_distance(vec_u, vec_v, embed_dim);
            bool consistent = (delta <= config.threshold);

            all_edges.push_back(EdgeCoboundary{
                .source = uid,
                .target = vid,
                .delta = delta,
                .consistent = consistent
            });

            // Accumulate per-node
            node_accs[uid].sum_delta += static_cast<double>(delta);
            node_accs[uid].max_delta = std::max(node_accs[uid].max_delta, delta);
            node_accs[uid].edge_count++;

            node_accs[vid].sum_delta += static_cast<double>(delta);
            node_accs[vid].max_delta = std::max(node_accs[vid].max_delta, delta);
            node_accs[vid].edge_count++;

            // Global accumulators
            sum_sq += static_cast<double>(delta) * static_cast<double>(delta);
            sum_delta += static_cast<double>(delta);
            global_max = std::max(global_max, delta);

            if (!consistent) ++inconsistent_count;
        }
    }

    // -- Build per-node scores --
    result.node_scores.reserve(n);
    for (uint32_t nid : active_nodes) {
        auto& acc = node_accs[nid];
        NodeConsistency nc;
        nc.node_id = nid;
        nc.degree = acc.edge_count;
        nc.score = (acc.edge_count > 0)
            ? static_cast<float>(acc.sum_delta / static_cast<double>(acc.edge_count))
            : 0.0f;
        nc.max_edge_delta = acc.max_delta;
        nc.flagged = nc.score > config.threshold;

        if (nc.flagged) {
            result.flagged_nodes.push_back(nid);
        }

        result.node_scores.push_back(nc);
    }

    // Sort flagged nodes by score (worst first)
    std::sort(result.flagged_nodes.begin(), result.flagged_nodes.end(),
        [&node_accs](uint32_t a, uint32_t b) {
            double sa = (node_accs[a].edge_count > 0)
                ? node_accs[a].sum_delta / static_cast<double>(node_accs[a].edge_count)
                : 0.0;
            double sb = (node_accs[b].edge_count > 0)
                ? node_accs[b].sum_delta / static_cast<double>(node_accs[b].edge_count)
                : 0.0;
            return sa > sb;
        });

    // -- Global edge statistics --
    result.total_edges = static_cast<uint32_t>(all_edges.size());
    result.inconsistent_edges = inconsistent_count;
    result.global_frobenius = static_cast<float>(std::sqrt(sum_sq));
    result.max_delta = global_max;

    if (!all_edges.empty()) {
        result.mean_delta = static_cast<float>(
            sum_delta / static_cast<double>(all_edges.size()));

        // Compute median delta
        std::vector<float> deltas;
        deltas.reserve(all_edges.size());
        for (auto& e : all_edges) deltas.push_back(e.delta);
        std::sort(deltas.begin(), deltas.end());
        auto mid = deltas.size() / 2;
        result.median_delta = (deltas.size() % 2 == 0)
            ? (deltas[mid - 1] + deltas[mid]) / 2.0f
            : deltas[mid];
    }

    // -- Connected component analysis (H⁰) --
    // Build two union-find structures:
    //   1. Total components (all edges)
    //   2. Consistent components (only edges with δ ≤ threshold)
    UnionFind uf_total(num_nodes);
    UnionFind uf_consistent(num_nodes);

    for (auto& e : all_edges) {
        uf_total.unite(e.source, e.target);
        if (e.consistent) {
            uf_consistent.unite(e.source, e.target);
        }
    }

    result.total_components = uf_total.count_components(num_nodes);
    result.consistent_components = uf_consistent.count_components(num_nodes);

    // -- Top-K worst edges --
    std::sort(all_edges.begin(), all_edges.end(),
        [](const EdgeCoboundary& a, const EdgeCoboundary& b) {
            return a.delta > b.delta;
        });
    auto top_k = std::min(all_edges.size(), std::size_t{10});
    result.worst_edges.assign(all_edges.begin(), all_edges.begin() +
                              static_cast<std::ptrdiff_t>(top_k));

    return result;
}

// ---- Formatting -------------------------------------------------------------

std::string format_consistency(
    const ConsistencyResult& result,
    bool verbose)
{
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(4);

    oss << "Sheaf Consistency Report\n"
        << "========================\n"
        << "  Nodes examined:        " << result.num_nodes() << "\n"
        << "  Edges examined:        " << result.total_edges << "\n"
        << "  Threshold:             " << result.threshold_used << "\n"
        << "\n"
        << "Coboundary Statistics (δ₀):\n"
        << "  Mean δ:                " << result.mean_delta << "\n"
        << "  Median δ:              " << result.median_delta << "\n"
        << "  Max δ:                 " << result.max_delta << "\n"
        << "  Frobenius ‖δ₀‖_F:     " << result.global_frobenius << "\n"
        << "\n"
        << "Cohomology Approximation:\n"
        << "  H⁰ (consistent comp):  " << result.consistent_components << "\n"
        << "  Total components:       " << result.total_components << "\n"
        << "  Inconsistent edges:     " << result.inconsistent_edges
        << " / " << result.total_edges << "\n"
        << "\n"
        << "Flagged Nodes:            " << result.num_flagged()
        << " (score > " << result.threshold_used << ")\n";

    // Show worst edges
    if (!result.worst_edges.empty()) {
        oss << "\nTop inconsistent edges:\n";
        auto shown = std::min(result.worst_edges.size(), std::size_t{10});
        for (std::size_t i = 0; i < shown; ++i) {
            auto& e = result.worst_edges[i];
            oss << "  " << e.source << " -- " << e.target
                << "  δ=" << e.delta
                << (e.consistent ? "  ✓" : "  ✗") << "\n";
        }
    }

    // Verbose: per-node breakdown
    if (verbose && !result.node_scores.empty()) {
        oss << "\nPer-node scores";
        // Sort by score descending for display
        auto sorted = result.node_scores;
        std::sort(sorted.begin(), sorted.end(),
            [](const NodeConsistency& a, const NodeConsistency& b) {
                return a.score > b.score;
            });

        auto shown = std::min(sorted.size(), std::size_t{50});
        oss << " (top " << shown << " of " << sorted.size() << "):\n";
        oss << "  " << std::left
            << std::setw(8) << "NODE"
            << std::setw(10) << "SCORE"
            << std::setw(10) << "MAX_δ"
            << std::setw(8) << "DEGREE"
            << "FLAG\n";
        for (std::size_t i = 0; i < shown; ++i) {
            auto& nc = sorted[i];
            oss << "  " << std::left
                << std::setw(8) << nc.node_id
                << std::setw(10) << nc.score
                << std::setw(10) << nc.max_edge_delta
                << std::setw(8) << nc.degree
                << (nc.flagged ? "✗" : "✓") << "\n";
        }
        if (sorted.size() > shown) {
            oss << "  ... and " << (sorted.size() - shown) << " more\n";
        }
    }

    return oss.str();
}

} // namespace apeiron::systems
