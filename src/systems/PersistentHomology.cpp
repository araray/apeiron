// src/systems/PersistentHomology.cpp
// ============================================================================
// Apeiron — Persistent Homology Implementation
// ============================================================================
//
// Implements Vietoris-Rips persistent homology via:
//   - Dimension 0: Union-find on sorted edge filtration (Kruskal's style)
//   - Dimension 1: Standard persistence algorithm with Z/2Z boundary
//     matrix reduction on edges and triangles
//
// The implementation prioritizes correctness and clarity over extreme
// performance. For datasets up to ~10k points this is more than adequate.
// For larger datasets, consider the Ripser algorithm (apparent pairs,
// implicit matrix, clearing optimization).
//
// ============================================================================

#include "apeiron/systems/PersistentHomology.hpp"
#include "apeiron/core/SimdVec.hpp"

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <numeric>
#include <queue>
#include <set>
#include <sstream>
#include <unordered_map>

namespace apeiron::systems {

// ---- Internal helpers -------------------------------------------------------

namespace {

/// Union-Find (disjoint set) with path compression and union by rank.
/// Used for dimension 0 persistence computation.
class UnionFind {
public:
    explicit UnionFind(uint32_t n)
        : parent_(n), rank_(n, 0) {
        std::iota(parent_.begin(), parent_.end(), 0u);
    }

    /// Find the root of element x with path compression.
    uint32_t find(uint32_t x) {
        while (parent_[x] != x) {
            parent_[x] = parent_[parent_[x]]; // path halving
            x = parent_[x];
        }
        return x;
    }

    /// Unite the sets containing x and y.
    /// Returns (merged, root_that_died) — merged is true if x and y
    /// were in different sets.
    std::pair<bool, uint32_t> unite(uint32_t x, uint32_t y) {
        uint32_t rx = find(x), ry = find(y);
        if (rx == ry) return {false, 0};

        // The "younger" component (higher birth) dies.
        // For dim 0, all components are born at 0, so we merge by rank
        // and kill the smaller (or arbitrary if equal).
        if (rank_[rx] < rank_[ry]) std::swap(rx, ry);
        parent_[ry] = rx;
        if (rank_[rx] == rank_[ry]) ++rank_[rx];
        return {true, ry}; // ry is absorbed (dies)
    }

    /// True if x is currently a set root. Roots are vertex IDs, so a root
    /// names a concrete member of its component (used for dim-0
    /// birth-simplex tracking, viz spec §5.4).
    [[nodiscard]] bool is_root(uint32_t x) const {
        return parent_[x] == x;
    }

private:
    std::vector<uint32_t> parent_;
    std::vector<uint32_t> rank_;
};

/// Filtration edge: (distance, vertex_i, vertex_j).
struct FiltEdge {
    float    dist;
    uint32_t i;
    uint32_t j;

    bool operator<(const FiltEdge& o) const {
        if (dist != o.dist) return dist < o.dist;
        if (i != o.i) return i < o.i;
        return j < o.j;
    }
};

/// Filtration triangle: (max_edge_dist, v0, v1, v2, edge indices).
struct FiltTriangle {
    float    dist;    // Max edge weight (birth time)
    uint32_t v0, v1, v2;
    // Indices into the global edge array (for boundary computation)
    uint32_t edge_01, edge_02, edge_12;

    bool operator<(const FiltTriangle& o) const {
        return dist < o.dist;
    }
};

/// Sparse Z/2Z column represented as a sorted set of indices.
/// XOR (symmetric difference) is the fundamental operation.
using Z2Column = std::set<uint32_t>;

/// XOR-add source column into target (symmetric difference in-place).
void z2_add(Z2Column& target, const Z2Column& source) {
    for (auto idx : source) {
        auto [it, inserted] = target.insert(idx);
        if (!inserted) target.erase(it); // XOR: if already present, remove
    }
}

/// Get the "lowest one" (maximum index) of a Z/2Z column.
/// Returns UINT32_MAX if empty.
uint32_t lowest_one(const Z2Column& col) {
    if (col.empty()) return UINT32_MAX;
    return *col.rbegin();
}

/// Encode an ordered pair (i, j) with i < j into a single uint64_t key.
uint64_t edge_key(uint32_t i, uint32_t j) {
    return (static_cast<uint64_t>(i) << 32) | j;
}

/// Union-Find with member lists (small-to-large merging), used to
/// attribute dimension-0 merge heights to every member of the dying
/// component.
class UnionFindMembers {
public:
    explicit UnionFindMembers(uint32_t n)
        : parent_(n), members_(n) {
        std::iota(parent_.begin(), parent_.end(), 0u);
        for (uint32_t i = 0; i < n; ++i) members_[i].push_back(i);
    }

    /// Find the root of element x with path halving.
    uint32_t find(uint32_t x) {
        while (parent_[x] != x) {
            parent_[x] = parent_[parent_[x]];
            x = parent_[x];
        }
        return x;
    }

    /// Unite the sets containing x and y (small-to-large). Returns a pointer
    /// to the absorbed root's member list, or nullptr when already united.
    const std::vector<uint32_t>* unite(uint32_t x, uint32_t y) {
        uint32_t rx = find(x), ry = find(y);
        if (rx == ry) return nullptr;

        if (members_[rx].size() < members_[ry].size()) std::swap(rx, ry);
        parent_[ry] = rx;
        members_[rx].insert(members_[rx].end(),
                            members_[ry].begin(), members_[ry].end());
        return &members_[ry];
    }

private:
    std::vector<uint32_t> parent_;
    std::vector<std::vector<uint32_t>> members_;
};

/// Filtration edge set with the effective threshold.
struct Filtration {
    std::vector<FiltEdge> edges;   ///< Sorted by (dist, i, j).
    float threshold = 0.0f;         ///< Effective max filtration value.
};

/// Build and sort the edge filtration (shared by compute_persistence and
/// compute_dim0_merge_heights). When the number of candidate pairs
/// exceeds max_edges, retain the globally smallest max_edges distances
/// via a bounded max-heap keyed by distance; lexicographic-first
/// truncation would bias the filtration toward low-index vertices and can
/// split tight clusters.
///
/// @pre n >= 2.
[[nodiscard]] Filtration build_edge_filtration(
    const std::function<float(uint32_t, uint32_t)>& distance_fn,
    uint32_t n,
    const HomologyConfig& config) {

    uint64_t total_edges = static_cast<uint64_t>(n) * (n - 1) / 2;
    auto safe_edge_count = std::min(
        total_edges, static_cast<uint64_t>(config.max_edges));

    std::priority_queue<FiltEdge> retained;

    for (uint32_t i = 0; i < n; ++i) {
        for (uint32_t j = i + 1; j < n; ++j) {
            float d = distance_fn(i, j);
            if (config.max_threshold > 0.0f && d > config.max_threshold) continue;
            if (retained.size() < safe_edge_count) {
                retained.push(FiltEdge{.dist = d, .i = i, .j = j});
            } else if (d < retained.top().dist) {
                retained.pop();
                retained.push(FiltEdge{.dist = d, .i = i, .j = j});
            }
        }
    }

    Filtration filt;
    filt.edges.reserve(retained.size());

    float auto_threshold = 0.0f;
    while (!retained.empty()) {
        auto_threshold = std::max(auto_threshold, retained.top().dist);
        filt.edges.push_back(retained.top());
        retained.pop();
    }

    std::sort(filt.edges.begin(), filt.edges.end());

    filt.threshold = (config.max_threshold > 0.0f)
                         ? config.max_threshold
                         : auto_threshold;
    return filt;
}

} // anonymous namespace

// ---- Dimension 0: Union-Find ------------------------------------------------

/// Compute dimension 0 persistence using union-find on edge filtration.
static std::vector<PersistenceInterval> compute_dim0(
    const std::vector<FiltEdge>& edges,
    uint32_t n,
    float max_threshold) {

    std::vector<PersistenceInterval> intervals;
    UnionFind uf(n);

    for (auto& e : edges) {
        if (max_threshold > 0.0f && e.dist > max_threshold) break;

        auto [merged, dead_root] = uf.unite(e.i, e.j);
        if (merged) {
            // The dead component was born at 0 and dies at e.dist.
            // Simplex tracking (viz spec §5.4): every point is born at
            // filtration 0, so the reduction tracks no unique "first"
            // vertex — the absorbed union-find root (a member of the
            // dying component) is the recorded birth node, and the
            // merging edge is the death simplex.
            intervals.push_back(PersistenceInterval{
                .dimension = 0,
                .birth = 0.0f,
                .death = e.dist,
                .birth_simplex = {dead_root},
                .death_simplex = {e.i, e.j},
            });
        }
    }

    // Remaining components are infinite bars (born at 0, never die). One bar
    // per surviving set root, in increasing vertex order; the root is
    // the component's birth representative.
    for (uint32_t v = 0; v < n; ++v) {
        if (uf.is_root(v)) {
            intervals.push_back(PersistenceInterval{
                .dimension = 0,
                .birth = 0.0f,
                .death = kInfiniteBar,
                .birth_simplex = {v},
                .death_simplex = {},
            });
        }
    }

    return intervals;
}

// ---- Dimension 1: Boundary reduction ----------------------------------------

/// Compute dimension 1 persistence via boundary matrix reduction.
///
/// This uses the standard persistence algorithm:
/// 1. Build the Rips complex (edges + triangles) in filtration order.
/// 2. For each 1-simplex (edge): its boundary is the two vertices.
///    In the persistence algorithm, if adding this edge creates a 1-cycle
///    (both endpoints in the same component), it is a "positive" simplex
///    for dimension 1 (births a loop).
/// 3. For each 2-simplex (triangle): its boundary is three edges (Z/2Z).
///    If the boundary reduces to zero, the triangle is irrelevant.
///    Otherwise, it kills the youngest loop in its boundary.
///
/// We process edges AND triangles through the full persistence algorithm.
static std::vector<PersistenceInterval> compute_dim1(
    const std::vector<FiltEdge>& edges,
    uint32_t n,
    float max_threshold,
    uint32_t max_triangles) {

    std::vector<PersistenceInterval> intervals;

    // Step 1: Build edge index map for boundary computation.
    // Map (i,j) → edge_index for edges within threshold.
    std::unordered_map<uint64_t, uint32_t> edge_idx_map;
    edge_idx_map.reserve(edges.size());

    uint32_t num_edges = 0;
    for (auto& e : edges) {
        if (max_threshold > 0.0f && e.dist > max_threshold) break;
        edge_idx_map[edge_key(e.i, e.j)] = num_edges;
        ++num_edges;
    }

    if (num_edges == 0) return intervals;

    // Step 2: Enumerate triangles.
    // A triangle (a, b, c) exists when all three edges (a,b), (a,c), (b,c)
    // are in the filtration. Its birth time = max edge weight.
    std::vector<FiltTriangle> triangles;
    triangles.reserve(std::min(max_triangles, num_edges * 2));

    // Build adjacency list for edges within threshold
    std::vector<std::vector<uint32_t>> adj(n);
    for (uint32_t ei = 0; ei < num_edges; ++ei) {
        auto& e = edges[ei];
        adj[e.i].push_back(e.j);
        adj[e.j].push_back(e.i);
    }

    for (uint32_t a = 0; a < n && triangles.size() < max_triangles; ++a) {
        for (uint32_t ai = 0; ai < adj[a].size(); ++ai) {
            uint32_t b = adj[a][ai];
            if (b <= a) continue; // enforce a < b < c
            for (uint32_t bi = 0; bi < adj[b].size(); ++bi) {
                uint32_t c = adj[b][bi];
                if (c <= b) continue;
                // Check if edge (a, c) exists
                auto it_ac = edge_idx_map.find(edge_key(a, c));
                if (it_ac == edge_idx_map.end()) continue;

                auto it_ab = edge_idx_map.find(edge_key(a, b));
                auto it_bc = edge_idx_map.find(edge_key(b, c));
                if (it_ab == edge_idx_map.end() || it_bc == edge_idx_map.end())
                    continue;

                float max_dist = std::max({
                    edges[it_ab->second].dist,
                    edges[it_bc->second].dist,
                    edges[it_ac->second].dist});

                if (max_threshold > 0.0f && max_dist > max_threshold) continue;

                triangles.push_back(FiltTriangle{
                    .dist = max_dist,
                    .v0 = a, .v1 = b, .v2 = c,
                    .edge_01 = it_ab->second,
                    .edge_02 = it_ac->second,
                    .edge_12 = it_bc->second,
                });

                if (triangles.size() >= max_triangles) break;
            }
            if (triangles.size() >= max_triangles) break;
        }
    }
    std::sort(triangles.begin(), triangles.end());

    // Step 3: Standard persistence algorithm.
    //
    // Simplex ordering: vertices (dim 0), then edges (dim 1), then
    // triangles (dim 2), all sorted by filtration value within dimension.
    // Global indices:
    //   vertices:  0 .. n-1
    //   edges:     n .. n+num_edges-1
    //   triangles: n+num_edges .. n+num_edges+T-1

    uint32_t total_simplices = n + num_edges +
                               static_cast<uint32_t>(triangles.size());

    // low[i] = column index j whose lowest-1 is at row i, or UINT32_MAX
    std::vector<uint32_t> low(total_simplices, UINT32_MAX);

    // We only need to store reduced boundary columns for edges and
    // triangles (vertices have empty boundary). Use a map for sparsity.
    std::unordered_map<uint32_t, Z2Column> reduced_columns;

    // Track "positive" simplices: those that birth a new feature.
    // For dim-1, positive edges birth loops; negative triangles kill them.
    std::vector<float> simplex_birth(total_simplices, 0.0f);

    // Set birth times
    // Vertices: all born at 0
    for (uint32_t ei = 0; ei < num_edges; ++ei) {
        simplex_birth[n + ei] = edges[ei].dist;
    }
    for (uint32_t ti = 0; ti < static_cast<uint32_t>(triangles.size()); ++ti) {
        simplex_birth[n + num_edges + ti] = triangles[ti].dist;
    }

    // Process edges (dim 1 simplices)
    // We use union-find to identify which edges create cycles.
    UnionFind uf_dim1(n);

    for (uint32_t ei = 0; ei < num_edges; ++ei) {
        uint32_t simplex_idx = n + ei;
        auto& e = edges[ei];

        // Boundary of edge (i,j) = vertex_i ⊕ vertex_j
        Z2Column boundary;
        boundary.insert(e.i);
        boundary.insert(e.j);

        // Reduce
        while (!boundary.empty()) {
            uint32_t lo = lowest_one(boundary);
            if (low[lo] == UINT32_MAX) break;
            // XOR with the column that has the same lowest-1
            z2_add(boundary, reduced_columns[low[lo]]);
        }

        if (boundary.empty()) {
            // Edge is "positive" for dim 1 — it creates a 1-cycle.
            // Birth at edge's filtration value. Death TBD by a triangle.
            // (No action here; we'll find this edge as an un-killed cycle later.)
        } else {
            uint32_t lo = lowest_one(boundary);
            low[lo] = simplex_idx;
            reduced_columns[simplex_idx] = std::move(boundary);
            // This edge kills a dim-0 feature. Already handled by dim0.
        }

        // Also update union-find for dim-0 tracking within dim-1
        uf_dim1.unite(e.i, e.j);
    }

    // Process triangles (dim 2 simplices)
    for (uint32_t ti = 0; ti < static_cast<uint32_t>(triangles.size()); ++ti) {
        uint32_t simplex_idx = n + num_edges + ti;
        auto& t = triangles[ti];

        // Boundary of triangle (a,b,c) = edge_ab ⊕ edge_ac ⊕ edge_bc
        Z2Column boundary;
        boundary.insert(n + t.edge_01);  // edge (a,b)
        boundary.insert(n + t.edge_02);  // edge (a,c)
        boundary.insert(n + t.edge_12);  // edge (b,c)

        // Reduce
        while (!boundary.empty()) {
            uint32_t lo = lowest_one(boundary);
            if (low[lo] == UINT32_MAX) break;
            z2_add(boundary, reduced_columns[low[lo]]);
        }

        if (!boundary.empty()) {
            uint32_t lo = lowest_one(boundary);
            low[lo] = simplex_idx;
            reduced_columns[simplex_idx] = std::move(boundary);

            // This triangle kills a 1-cycle. The cycle was born at
            // the filtration value of simplex `lo` — the edge that
            // closed the loop (viz spec §5.4 birth simplex), captured
            // here from the pairing row; this triangle is the death
            // simplex.
            float birth_val = simplex_birth[lo];
            float death_val = simplex_birth[simplex_idx];
            if (death_val > birth_val) { // skip zero-persistence intervals
                PersistenceInterval iv{
                    .dimension = 1,
                    .birth = birth_val,
                    .death = death_val,
                    .birth_simplex = {},
                    .death_simplex = {t.v0, t.v1, t.v2},
                };
                // lo is a global simplex index; rows >= n are edges.
                // (A dim-1 kill always pairs with an edge, but stay
                // bounds-safe should a reduced boundary ever end on a
                // vertex row: then no birth edge is available.)
                if (lo >= n) {
                    const FiltEdge& birth_edge = edges[lo - n];
                    iv.birth_simplex.push_back(birth_edge.i);
                    iv.birth_simplex.push_back(birth_edge.j);
                }
                intervals.push_back(std::move(iv));
            }
        }
    }

    // Find unpaired positive edges (infinite dim-1 bars = essential
    // cycles): an edge creates a dim-1 cycle if and only if adding it does
    // NOT reduce the number of components, which we track with a separate
    // union-find pass.
    {
        UnionFind uf_check(n);
        for (uint32_t ei = 0; ei < num_edges; ++ei) {
            uint32_t simplex_idx = n + ei;
            auto& e = edges[ei];
            uint32_t ra = uf_check.find(e.i);
            uint32_t rb = uf_check.find(e.j);

            if (ra == rb) {
                // This edge creates a cycle.
                // Check if it was killed by a triangle.
                if (low[simplex_idx] == UINT32_MAX) {
                    // Infinite dim-1 bar: the cycle-creating edge is the
                    // birth simplex (viz spec §5.4); no death simplex.
                    intervals.push_back(PersistenceInterval{
                        .dimension = 1,
                        .birth = edges[ei].dist,
                        .death = kInfiniteBar,
                        .birth_simplex = {e.i, e.j},
                        .death_simplex = {},
                    });
                }
            } else {
                uf_check.unite(e.i, e.j);
            }
        }
    }

    return intervals;
}

// ---- Public API: compute_persistence ----------------------------------------

std::vector<PersistenceInterval> compute_persistence(
    const std::function<float(uint32_t, uint32_t)>& distance_fn,
    uint32_t n,
    const HomologyConfig& config) {

    if (n < 2) {
        // Single point or empty: one component, no features
        if (n == 1) {
            return {{.dimension = 0,
                     .birth = 0.0f,
                     .death = kInfiniteBar,
                     .birth_simplex = {0},
                     .death_simplex = {}}};
        }
        return {};
    }

    // Step 1: Build and sort the edge filtration (bounded max-heap
    // truncation + threshold; see build_edge_filtration).
    Filtration filt = build_edge_filtration(distance_fn, n, config);
    auto& edges = filt.edges;
    const float threshold = filt.threshold;

    // Step 2: Compute dim 0 persistence
    auto dim0 = compute_dim0(edges, n, threshold);

    // Step 3: Compute dim 1 persistence (if requested)
    std::vector<PersistenceInterval> dim1;
    if (config.max_dimension >= 1 && n >= 3) {
        dim1 = compute_dim1(edges, n, threshold, config.max_triangles);
    }

    // Combine and sort
    std::vector<PersistenceInterval> result;
    result.reserve(dim0.size() + dim1.size());
    result.insert(result.end(), dim0.begin(), dim0.end());
    result.insert(result.end(), dim1.begin(), dim1.end());

    std::sort(result.begin(), result.end(), [](auto& a, auto& b) {
        if (a.dimension != b.dimension) return a.dimension < b.dimension;
        return a.birth < b.birth;
    });

    return result;
}

std::vector<PersistenceInterval> compute_persistence(
    const std::vector<float>& condensed_dists,
    uint32_t n,
    const HomologyConfig& config) {

    auto distance_fn = [&condensed_dists, n](uint32_t i, uint32_t j) -> float {
        // Condensed index for (i,j) with i < j:
        // index = n*i - i*(i+1)/2 + (j - i - 1)
        uint32_t a = std::min(i, j);
        uint32_t b = std::max(i, j);
        auto idx = static_cast<std::size_t>(n) * a - a * (a + 1) / 2 + (b - a - 1);
        return condensed_dists[idx];
    };
    return compute_persistence(distance_fn, n, config);
}

std::vector<PersistenceInterval> compute_persistence_from_vectors(
    const float* vectors,
    uint32_t n,
    uint32_t dim,
    const HomologyConfig& config) {

    auto distance_fn = [vectors, dim](uint32_t i, uint32_t j) -> float {
        return core::simd::distance_l2(
            vectors + static_cast<std::size_t>(i) * dim,
            vectors + static_cast<std::size_t>(j) * dim,
            dim);
    };
    return compute_persistence(distance_fn, n, config);
}

// ---- Per-entity dimension-0 merge heights ------------------------------------

std::vector<float> compute_dim0_merge_heights(
    const std::function<float(uint32_t, uint32_t)>& distance_fn,
    uint32_t n,
    const HomologyConfig& config) {

    // Points that never merge keep the infinite-bar sentinel.
    std::vector<float> heights(n, kInfiniteBar);
    if (n < 2) return heights;

    // Same filtration as compute_persistence (bounded heap + threshold).
    const Filtration filt = build_edge_filtration(distance_fn, n, config);

    // Replay the merges in filtration order, attributing each merge height
    // to every member of the dying component.
    UnionFindMembers uf(n);
    for (const auto& e : filt.edges) {
        if (filt.threshold > 0.0f && e.dist > filt.threshold) break;
        const auto* absorbed = uf.unite(e.i, e.j);
        if (absorbed) {
            for (uint32_t m : *absorbed) heights[m] = e.dist;
        }
    }
    return heights;
}

std::vector<float> compute_dim0_merge_heights_from_vectors(
    const float* vectors,
    uint32_t n,
    uint32_t dim,
    const HomologyConfig& config) {

    auto distance_fn = [vectors, dim](uint32_t i, uint32_t j) -> float {
        return core::simd::distance_l2(
            vectors + static_cast<std::size_t>(i) * dim,
            vectors + static_cast<std::size_t>(j) * dim,
            dim);
    };
    return compute_dim0_merge_heights(distance_fn, n, config);
}

// ---- Statistics & formatting ------------------------------------------------

PersistenceStats persistence_stats(
    const std::vector<PersistenceInterval>& intervals) {

    PersistenceStats stats;
    double sum_pers_0 = 0.0, sum_pers_1 = 0.0;
    uint32_t finite_0 = 0, finite_1 = 0;

    for (auto& iv : intervals) {
        float pers = iv.persistence();
        bool is_inf = (iv.death == kInfiniteBar);

        if (iv.dimension == 0) {
            ++stats.total_intervals_0;
            if (is_inf) {
                ++stats.betti_0;
            } else {
                stats.max_persistence_0 = std::max(stats.max_persistence_0, pers);
                sum_pers_0 += static_cast<double>(pers);
                ++finite_0;
            }
        } else if (iv.dimension == 1) {
            ++stats.total_intervals_1;
            if (is_inf) {
                ++stats.betti_1;
            } else {
                stats.max_persistence_1 = std::max(stats.max_persistence_1, pers);
                sum_pers_1 += static_cast<double>(pers);
                ++finite_1;
            }
        }
    }

    if (finite_0 > 0)
        stats.mean_persistence_0 = static_cast<float>(sum_pers_0 / finite_0);
    if (finite_1 > 0)
        stats.mean_persistence_1 = static_cast<float>(sum_pers_1 / finite_1);

    return stats;
}

std::string format_barcodes(
    const std::vector<PersistenceInterval>& intervals,
    uint32_t max_bars) {

    std::ostringstream oss;
    auto stats = persistence_stats(intervals);

    oss << "Persistent Homology Barcodes:\n";
    oss << "  β₀ = " << stats.betti_0
        << " (components), β₁ = " << stats.betti_1 << " (loops)\n";
    oss << "  Dim 0: " << stats.total_intervals_0 << " intervals"
        << " (max persistence=" << std::fixed << std::setprecision(4)
        << stats.max_persistence_0 << ")\n";
    oss << "  Dim 1: " << stats.total_intervals_1 << " intervals"
        << " (max persistence=" << stats.max_persistence_1 << ")\n";

    if (intervals.empty()) return oss.str();

    // Find the max finite death for scaling the bar chart
    float max_val = 0.0f;
    for (auto& iv : intervals) {
        if (iv.death != kInfiniteBar)
            max_val = std::max(max_val, iv.death);
    }
    if (max_val <= 0.0f) max_val = 1.0f;

    constexpr uint32_t bar_width = 40;
    uint32_t shown = 0;

    for (uint8_t dim = 0; dim <= 1; ++dim) {
        oss << "\n  Dimension " << static_cast<int>(dim) << ":\n";
        for (auto& iv : intervals) {
            if (iv.dimension != dim) continue;
            if (shown >= max_bars) {
                oss << "  ... (truncated)\n";
                break;
            }

            float b = iv.birth / max_val;
            float d = (iv.death == kInfiniteBar) ? 1.0f : iv.death / max_val;
            auto start = static_cast<uint32_t>(b * bar_width);
            auto end = static_cast<uint32_t>(d * bar_width);
            start = std::min(start, bar_width);
            end = std::min(end, bar_width);

            oss << "    [" << std::fixed << std::setprecision(3)
                << iv.birth << ", ";
            if (iv.death == kInfiniteBar)
                oss << "  ∞  ";
            else
                oss << iv.death;
            oss << ") |";
            for (uint32_t x = 0; x < bar_width; ++x) {
                if (x >= start && x < end) oss << "█";
                else oss << " ";
            }
            if (iv.death == kInfiniteBar) oss << "→";
            oss << "|\n";
            ++shown;
        }
    }

    return oss.str();
}

} // namespace apeiron::systems
