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

#include "apeiron/core/Metrics.hpp"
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

    // Fixed tie order within a grade (spec TDA: "establish ties before
    // sorting"): vertex triple breaks equal filtration values.
    bool operator<(const FiltTriangle& o) const {
        if (dist != o.dist) return dist < o.dist;
        if (v0 != o.v0) return v0 < o.v0;
        if (v1 != o.v1) return v1 < o.v1;
        return v2 < o.v2;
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

/// Filtration edge set, cut at a whole grade.
struct Filtration {
    std::vector<FiltEdge> edges;   ///< Sorted by (dist, i, j).
    float threshold = 0.0f;         ///< Completed radius (last whole grade).
    uint64_t candidates = 0;        ///< Finite pairs within the request.
    bool truncated = false;         ///< The edge cap dropped a grade.
    float first_excluded = kInfiniteBar;  ///< Smallest dropped distance.
    std::string error;              ///< Non-empty: invalid input.
    bool stopped = false;           ///< The control stopped the build.
};

/// Build and sort the edge filtration (shared by the report and
/// compute_dim0_merge_heights). The edge cap keeps the globally smallest
/// distances via a bounded max-heap (lexicographic-first truncation would
/// bias toward low-index vertices); then, if any pair within the request
/// was left out, every edge at or above the first excluded distance is
/// dropped too, so the result is a COMPLETE filtration through its last
/// grade (a partial tied grade is never kept). +inf distances are absent
/// edges; NaN or negative distances are refused.
///
/// @pre n >= 2.
[[nodiscard]] Filtration build_edge_filtration(
    const std::function<float(uint32_t, uint32_t)>& distance_fn,
    uint32_t n,
    const HomologyConfig& config,
    core::OpMeter* meter = nullptr) {
    Filtration filt;
    if (config.max_edges == 0) {
        filt.error = "max_edges is zero";
        return filt;
    }
    const bool has_request = config.max_threshold >= 0.0f;
    const std::size_t cap = config.max_edges;
    std::priority_queue<FiltEdge> retained;
    for (uint32_t i = 0; i < n; ++i) {
        for (uint32_t j = i + 1; j < n; ++j) {
            if (meter && meter->tick()) {
                filt.stopped = true;
                return filt;
            }
            float d = distance_fn(i, j);
            if (std::isnan(d) || d < 0.0f) {
                filt.error = "invalid distance between " + std::to_string(i) +
                             " and " + std::to_string(j) +
                             " (NaN or negative)";
                return filt;
            }
            if (std::isinf(d)) continue;       // absent edge
            if (d == 0.0f) d = 0.0f;           // normalize -0
            if (has_request && d > config.max_threshold) continue;
            ++filt.candidates;
            const FiltEdge e{.dist = d, .i = i, .j = j};
            if (retained.size() < cap) {
                retained.push(e);
            } else if (e < retained.top()) {
                filt.first_excluded =
                    std::min(filt.first_excluded, retained.top().dist);
                retained.pop();
                retained.push(e);
            } else {
                filt.first_excluded = std::min(filt.first_excluded, d);
            }
        }
    }
    filt.edges.reserve(retained.size());
    while (!retained.empty()) {
        filt.edges.push_back(retained.top());
        retained.pop();
    }
    std::sort(filt.edges.begin(), filt.edges.end());
    if (filt.first_excluded != kInfiniteBar) {
        filt.truncated = true;
        const float cut = filt.first_excluded;
        std::erase_if(filt.edges, [cut](const FiltEdge& e) { return e.dist >= cut; });
        filt.threshold = filt.edges.empty() ? 0.0f : filt.edges.back().dist;
    } else {
        filt.threshold = has_request ? config.max_threshold
                         : (filt.edges.empty() ? 0.0f : filt.edges.back().dist);
    }
    return filt;
}

/// Forward adjacency (neighbors greater than the vertex, ascending) of the
/// edges with dist <= r.
std::vector<std::vector<uint32_t>> forward_adjacency(
    const std::vector<FiltEdge>& edges, uint32_t n, float r) {
    std::vector<std::vector<uint32_t>> fwd(n);
    for (const auto& e : edges) {
        if (e.dist > r) break;  // edges are sorted by distance
        fwd[std::min(e.i, e.j)].push_back(std::max(e.i, e.j));
    }
    for (auto& list : fwd) std::sort(list.begin(), list.end());
    return fwd;
}

/// Count triangles {a<b<c} whose three edges have dist <= r, stopping at
/// `limit` (the count saturates there: "count-first, saturating at the
/// remaining capacity plus one").
uint64_t count_triangles(const std::vector<FiltEdge>& edges, uint32_t n,
                         float r, uint64_t limit) {
    const auto fwd = forward_adjacency(edges, n, r);
    uint64_t count = 0;
    for (uint32_t a = 0; a < n; ++a) {
        const auto& fa = fwd[a];
        for (std::size_t bi = 0; bi < fa.size(); ++bi) {
            const auto& fb = fwd[fa[bi]];
            // c ∈ fwd[a] ∩ fwd[b], c > b (fwd[a] beyond position bi).
            auto x = fa.begin() + static_cast<std::ptrdiff_t>(bi) + 1;
            auto y = fb.begin();
            while (x != fa.end() && y != fb.end()) {
                if (*x < *y) ++x;
                else if (*y < *x) ++y;
                else {
                    if (++count >= limit) return count;
                    ++x;
                    ++y;
                }
            }
        }
    }
    return count;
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
        if (max_threshold >= 0.0f && e.dist > max_threshold) break;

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
    uint32_t max_triangles,
    core::OpMeter& meter,
    bool& stopped) {

    std::vector<PersistenceInterval> intervals;

    // Step 1: Build edge index map for boundary computation.
    // Map (i,j) → edge_index for edges within threshold.
    std::unordered_map<uint64_t, uint32_t> edge_idx_map;
    edge_idx_map.reserve(edges.size());

    uint32_t num_edges = 0;
    for (auto& e : edges) {
        if (max_threshold >= 0.0f && e.dist > max_threshold) break;
        edge_idx_map[edge_key(e.i, e.j)] = num_edges;
        ++num_edges;
    }

    if (num_edges == 0) return intervals;

    // Step 2: Enumerate EVERY triangle through the threshold. The caller
    // has already counted them against max_triangles (count-first), so
    // nothing is dropped here: a partial triangle set would create cycles
    // the Rips complex does not have.
    std::vector<FiltTriangle> triangles;
    triangles.reserve(max_triangles);
    {
        const float r = max_threshold >= 0.0f ? max_threshold : kInfiniteBar;
        const auto fwd = forward_adjacency(
            std::vector<FiltEdge>(edges.begin(), edges.begin() + num_edges), n, r);
        for (uint32_t a = 0; a < n; ++a) {
            const auto& fa = fwd[a];
            for (std::size_t bi = 0; bi < fa.size(); ++bi) {
                if (meter.tick()) {
                    stopped = true;
                    return {};
                }
                const uint32_t b = fa[bi];
                const auto& fb = fwd[b];
                auto x = fa.begin() + static_cast<std::ptrdiff_t>(bi) + 1;
                auto y = fb.begin();
                while (x != fa.end() && y != fb.end()) {
                    if (*x < *y) { ++x; continue; }
                    if (*y < *x) { ++y; continue; }
                    const uint32_t c = *x;
                    ++x;
                    ++y;
                    const uint32_t ab = edge_idx_map.at(edge_key(a, b));
                    const uint32_t ac = edge_idx_map.at(edge_key(a, c));
                    const uint32_t bc = edge_idx_map.at(edge_key(b, c));
                    triangles.push_back(FiltTriangle{
                        .dist = std::max({edges[ab].dist, edges[ac].dist,
                                          edges[bc].dist}),
                        .v0 = a, .v1 = b, .v2 = c,
                        .edge_01 = ab, .edge_02 = ac, .edge_12 = bc,
                    });
                }
            }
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

        if (meter.tick()) {
            stopped = true;
            return {};
        }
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

const char* homology_status_name(HomologyStatus s) noexcept {
    switch (s) {
    case HomologyStatus::Complete:     return "complete";
    case HomologyStatus::Truncated:    return "truncated";
    case HomologyStatus::H1Refused:    return "h1_refused";
    case HomologyStatus::InvalidInput: return "invalid_input";
    case HomologyStatus::Stopped:      return "stopped";
    }
    return "unknown";
}

namespace {
PersistenceReport persistence_report_unmetered(
    const std::function<float(uint32_t, uint32_t)>& distance_fn,
    uint32_t n,
    const HomologyConfig& config);
}  // namespace

PersistenceReport compute_persistence_report(
    const std::function<float(uint32_t, uint32_t)>& distance_fn,
    uint32_t n,
    const HomologyConfig& config) {
    PersistenceReport rep = persistence_report_unmetered(distance_fn, n, config);
    // Operational signal aprn_topology_stops_total: a report short of
    // complete, by status and by the dimensions asked for.
    if (rep.status != HomologyStatus::Complete)
        (void)core::metric_count("aprn_topology_stops_total",
                                 {{"reason", homology_status_name(rep.status)},
                                  {"mode", config.max_dimension == 0 ? "h0" : "h1"}});
    return rep;
}

namespace {
PersistenceReport persistence_report_unmetered(
    const std::function<float(uint32_t, uint32_t)>& distance_fn,
    uint32_t n,
    const HomologyConfig& config) {
    PersistenceReport rep;
    if (config.max_threshold >= 0.0f) rep.requested_radius = config.max_threshold;
    if (n < 2) {
        // Single point or empty: one component, no features
        if (n == 1) {
            rep.intervals = {{.dimension = 0,
                              .birth = 0.0f,
                              .death = kInfiniteBar,
                              .birth_simplex = {0},
                              .death_simplex = {}}};
        }
        return rep;
    }

    // Step 1: the edge filtration, cut at a whole grade. A stop here
    // publishes nothing (ARC-03).
    core::OpMeter meter(config.control);
    Filtration filt = build_edge_filtration(distance_fn, n, config, &meter);
    if (filt.stopped) {
        rep.status = HomologyStatus::Stopped;
        rep.stop_reason = meter.reason();
        rep.detail = std::string{"stopped ("} + core::stop_reason_name(meter.reason()) +
                     ") while building the filtration; nothing published";
        return rep;
    }
    if (!filt.error.empty()) {
        rep.status = HomologyStatus::InvalidInput;
        rep.detail = filt.error;
        return rep;
    }
    const auto& edges = filt.edges;
    const float threshold = filt.threshold;
    rep.candidate_pairs = filt.candidates;
    rep.edges = edges.size();
    rep.completed_radius = threshold;
    if (filt.truncated) {
        rep.status = HomologyStatus::Truncated;
        rep.detail = "edge cap " + std::to_string(config.max_edges) +
                     " reached: exact through radius " + std::to_string(threshold) +
                     "; the grade at " + std::to_string(filt.first_excluded) +
                     " and above was not processed";
    }

    // Step 2: dimension 0 (needs no triangles).
    auto dim0 = compute_dim0(edges, n, threshold);

    // Step 3: dimension 1, only when EVERY triangle fits (count first).
    // A stop from here on keeps H0 (exact over the completed filtration)
    // and drops H1, like a refusal.
    std::vector<PersistenceInterval> dim1;
    bool h1_stopped = false;
    if (config.max_dimension >= 1 && n >= 3 && meter.check_now()) {
        h1_stopped = true;
    } else if (config.max_dimension >= 1 && n >= 3) {
        const uint64_t cap = config.max_triangles;
        const float r = threshold > 0.0f ? threshold : kInfiniteBar;
        // Preflight a zero limit: no enumeration at all (count saturates
        // at 1 immediately when any triangle exists).
        rep.triangles_counted = count_triangles(edges, n, r, cap + 1);
        if (rep.triangles_counted > cap) {
            // Suggest the largest whole grade whose triangles fit.
            std::vector<float> grades;
            for (const auto& e : edges) {
                if (grades.empty() || grades.back() != e.dist) grades.push_back(e.dist);
            }
            std::size_t lo = 0, hi = grades.size();  // answer in [0, hi)
            while (lo < hi) {
                const std::size_t mid = (lo + hi) / 2;
                if (count_triangles(edges, n, grades[mid], cap + 1) <= cap) lo = mid + 1;
                else hi = mid;
            }
            rep.suggested_radius = lo > 0 ? grades[lo - 1] : 0.0f;
            rep.status = HomologyStatus::H1Refused;
            rep.detail = "H1 refused: more than " + std::to_string(cap) +
                         " triangles through radius " + std::to_string(threshold) +
                         " (" + std::to_string(edges.size()) +
                         " edges); try threshold=" +
                         std::to_string(rep.suggested_radius) +
                         " or a smaller sample. H0 is exact." +
                         (filt.truncated ? " " + rep.detail : std::string{});
        } else {
            dim1 = compute_dim1(edges, n, threshold, config.max_triangles, meter,
                                h1_stopped);
            if (!h1_stopped) rep.triangles = rep.triangles_counted;
        }
    }
    if (h1_stopped) {
        dim1.clear();
        rep.status = HomologyStatus::Stopped;
        rep.stop_reason = meter.reason();
        rep.detail = std::string{"stopped ("} + core::stop_reason_name(meter.reason()) +
                     ") during H1; H0 is exact through radius " +
                     std::to_string(threshold) + ", H1 was not published";
    }

    // Combine; a total order keeps equal-birth bars deterministic.
    rep.intervals.reserve(dim0.size() + dim1.size());
    rep.intervals.insert(rep.intervals.end(), dim0.begin(), dim0.end());
    rep.intervals.insert(rep.intervals.end(), dim1.begin(), dim1.end());
    std::sort(rep.intervals.begin(), rep.intervals.end(), [](auto& a, auto& b) {
        if (a.dimension != b.dimension) return a.dimension < b.dimension;
        if (a.birth != b.birth) return a.birth < b.birth;
        if (a.death != b.death) return a.death < b.death;
        return a.birth_simplex < b.birth_simplex;
    });
    return rep;
}
}  // namespace

std::vector<PersistenceInterval> compute_persistence(
    const std::function<float(uint32_t, uint32_t)>& distance_fn,
    uint32_t n,
    const HomologyConfig& config) {
    return compute_persistence_report(distance_fn, n, config).intervals;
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

    // Same filtration as compute_persistence (bounded heap, whole-grade
    // cut, threshold). Invalid distances leave every height infinite.
    core::OpMeter meter(config.control);
    const Filtration filt = build_edge_filtration(distance_fn, n, config, &meter);
    if (filt.stopped) return {};
    if (!filt.error.empty()) return heights;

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
