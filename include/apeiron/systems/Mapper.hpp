// include/apeiron/systems/Mapper.hpp
// ============================================================================
// Apeiron — TDA Mapper Algorithm
// ============================================================================
//
// Implements the Mapper algorithm (Singh, Mémoli, Carlsson, 2007) for
// Topological Data Analysis. Mapper produces a Reeb graph approximation
// that reveals the global "shape" of high-dimensional data in a
// comprehensible graph structure.
//
// Algorithm pipeline:
//   1. **Lens/Filter:** Apply a function f: nodes → ℝ^d that projects
//      high-dimensional data to a low-dimensional filter space.
//   2. **Cover:** Cover the range of f with overlapping open sets
//      (intervals in 1D, hypercubes in higher dimensions).
//   3. **Cluster:** For each cover element, take the preimage nodes and
//      cluster them using DBSCAN in the original metric space.
//   4. **Nerve:** Build the Reeb graph by creating one node per cluster
//      and connecting nodes that share at least one data point
//      (from the overlapping regions of the cover).
//
// The output Reeb graph captures the topological skeleton of the data:
//   - Connected components = major themes/clusters
//   - Loops = circular relationships or redundant pathways
//   - Flares = branching specializations
//   - Bridge nodes = critical connectors between otherwise separate groups
//
// Built-in lens functions:
//   - Degree centrality: f(v) = degree(v) / max_degree
//   - Eccentricity: f(v) = max shortest-path distance from v
//   - Component density: f(v) = local edge density
//   - Custom: any user-provided std::function<float(uint32_t)>
//
// Spec reference: Spec 7.5 (DESIGN_AND_SPEC v0.9.0)
//
// Thread safety: NOT thread-safe. Stateless between compute() calls.
//
// ============================================================================

#pragma once

#include "apeiron/core/Graph.hpp"
#include "apeiron/core/OpControl.hpp"
#include "apeiron/systems/DBSCAN.hpp"

#include <cmath>
#include <cstdint>
#include <functional>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace apeiron::systems {

// ---- Configuration --------------------------------------------------------

/// Mapper algorithm hyperparameters.
struct MapperConfig {
    /// Number of intervals covering the lens range.
    /// Higher values give finer resolution but more Reeb nodes.
    uint32_t num_intervals = 10;

    /// Overlap ratio between adjacent intervals, in [0, 1).
    /// Higher overlap captures more cross-interval structure but
    /// increases computation. Typical values: 0.25–0.5.
    float overlap = 0.3f;

    /// DBSCAN configuration for clustering within each cover interval.
    DBSCANConfig dbscan = {.epsilon = 0.0f, .min_points = 2};

    /// Point mode (spec Part 13, `eps_distance`): when set, a cell is
    /// clustered on stored vectors of `point_dim` components, with
    /// dbscan.epsilon the largest L2 distance between neighbors, instead of
    /// on relations of affinity at least dbscan.epsilon.
    std::function<const float*(uint32_t)> point_vector{};
    uint32_t point_dim = 0;

    /// Legacy behavior: a cover cell whose members are all noise becomes one
    /// Reeb node holding all of them. Off by default (spec STR-02;
    /// conformance review 7fea3c6, finding 11): an absence of connection
    /// must not appear as a discovered group, so noise stays unassigned and
    /// is counted in MapperResult::noise_points.
    bool group_noise = false;

    /// Stop token and deadline (spec ARC-03), checked before each cover
    /// interval. A stopped run returns an empty result with stop_reason set.
    core::OpControl control{};
};

// ---- Lens functions -------------------------------------------------------

/// A lens/filter function mapping a node ID to a scalar value.
using LensFunction = std::function<float(uint32_t node_id)>;

/// Built-in lens: degree centrality (degree / max_degree).
/// Returns values in [0, 1] for normalized centrality.
[[nodiscard]] LensFunction make_degree_lens(const core::Graph& graph);

/// Built-in lens: graph eccentricity via BFS.
/// Returns max shortest-path distance from each node (BFS-based).
/// Expensive for large graphs: O(N * (N + E)).
[[nodiscard]] LensFunction make_eccentricity_lens(const core::Graph& graph);

/// The eccentricity lens under a stop token (spec ARC-03): it runs one BFS
/// per node, checked before each. On a stop it returns an empty function
/// and sets `*stopped`.
[[nodiscard]] LensFunction make_eccentricity_lens(const core::Graph& graph,
                                                  const core::OpControl& control,
                                                  core::StopReason* stopped);

/// Built-in lens: local density under the undirected convention (spec
/// Part 13): the share of pairs of distinct neighbors (joined either way)
/// that are joined either way themselves. NaN, unmeasurable, for a node
/// with fewer than two neighbors.
[[nodiscard]] LensFunction make_density_lens(const core::Graph& graph);

/// A declared event time in days since 1970-01-01T00:00:00Z (spec Part 13,
/// time lens; Part 06: known times in UTC). Accepts an ISO 8601 calendar
/// date "YYYY-MM-DD" (midnight UTC) or a date-time
/// "YYYY-MM-DDTHH:MM[:SS[.fraction]]" ending in "Z" or a "+HH:MM" /
/// "-HH:MM" offset. A date-time without a zone, an impossible date or any
/// other text is nullopt: its instant is unknown.
[[nodiscard]] std::optional<double> parse_event_time_days(std::string_view text);

/// Built-in lens: component membership index.
/// Returns a unique ID per connected component, normalized to [0, 1].
[[nodiscard]] LensFunction make_component_lens(const core::Graph& graph);

// ---- Mapper result --------------------------------------------------------

/// A single node in the Reeb graph, representing a cluster from one
/// cover interval.
struct ReebNode {
    uint32_t id;                        ///< Reeb node ID (0-indexed)
    uint32_t interval_index;            ///< Which cover interval it belongs to
    std::vector<uint32_t> members;      ///< Original graph node IDs in this cluster
    float interval_center;              ///< Center of the cover interval
};

/// Output of the Mapper algorithm.
struct MapperResult {
    /// The output Reeb graph (skeleton of the data topology).
    /// Reeb node IDs correspond to indices in `nodes`.
    core::Graph reeb_graph;

    /// Detailed information for each Reeb node.
    std::vector<ReebNode> nodes;

    /// Mapping from original graph node → set of Reeb node IDs it belongs to.
    /// A data point in an overlap region will appear in multiple Reeb nodes.
    std::vector<std::vector<uint32_t>> node_to_reeb;

    /// The computed lens values for each original graph node.
    std::vector<float> lens_values;

    /// Cover interval boundaries: intervals[i] = {low, high}. Spec Part 13:
    /// on the lens range [a, b] with m intervals and overlap o, width
    /// w = (b - a) / (m - (m - 1) o), step w (1 - o), the last upper end
    /// pinned to b; a constant lens gives one closed cell [a, a].
    std::vector<std::pair<float, float>> intervals;

    /// Membership of a lens value in cell i: left-closed, right-open, the
    /// last cell closed. A non-finite value is in no cell.
    [[nodiscard]] bool in_cell(std::size_t i, float v) const noexcept {
        if (i >= intervals.size() || !std::isfinite(v)) return false;
        const auto [lo, hi] = intervals[i];
        return v >= lo && (i + 1 == intervals.size() ? v <= hi : v < hi);
    }

    /// Nodes whose lens value is not finite (ascending): unmeasurable by
    /// this lens, in no cell, and kept out of the lens range.
    std::vector<uint32_t> lens_excluded;

    /// Graph nodes DBSCAN labeled noise in some cover cell and that were
    /// left out of that cell's Reeb nodes (once per node, ascending). A
    /// node can be noise in one cell and a member in an overlapping one.
    std::vector<uint32_t> noise_points;

    /// Graph nodes in no Reeb node at all (ascending): unassigned.
    std::vector<uint32_t> unassigned;

    /// Border points that the cores of several clusters in one cell reach:
    /// the point, the cluster it joined (smallest key) and the others.
    struct BorderAlternative {
        uint32_t node = 0;
        uint32_t cluster = 0;
        std::vector<uint32_t> alternatives;
    };
    std::vector<BorderAlternative> border_alternatives;

    /// Point mode: graph nodes of some cell with no stored vector
    /// (ascending), left out of the clustering.
    std::vector<uint32_t> unmeasured;

    /// Why the run stopped early (None when it finished). A stopped result
    /// holds nothing else.
    core::StopReason stop_reason = core::StopReason::None;
};

// ---- Mapper class ---------------------------------------------------------

/// TDA Mapper: computes a Reeb graph approximation of the input graph's
/// topology through a user-specified lens function.
///
/// Example usage:
/// ```cpp
/// core::Graph g(100);
/// // ... build graph ...
///
/// Mapper mapper({.num_intervals = 15, .overlap = 0.4f,
///                .dbscan = {.epsilon = 0.0f, .min_points = 3}});
///
/// auto lens = make_degree_lens(g);
/// auto result = mapper.compute(g, lens);
///
/// // result.reeb_graph is the topological skeleton
/// // result.nodes[i].members gives the original nodes in each Reeb cluster
/// ```
class Mapper {
public:
    /// Construct with the given configuration.
    explicit Mapper(const MapperConfig& config = {});

    /// Compute the Mapper on the graph using the given lens function.
    ///
    /// @param graph  Input graph.
    /// @param lens   Lens function mapping node IDs to scalar filter values.
    /// @return       MapperResult containing the Reeb graph and metadata.
    [[nodiscard]] MapperResult compute(
        const core::Graph& graph,
        LensFunction lens) const;

    /// Get the current configuration.
    [[nodiscard]] const MapperConfig& config() const noexcept { return config_; }

private:
    MapperConfig config_;

    /// Build overlapping cover intervals for the given range [min_val, max_val].
    [[nodiscard]] std::vector<std::pair<float, float>> build_cover(
        float min_val, float max_val) const;

    /// The nodes whose lens value lies in cell `cell` (MapperResult::in_cell).
    [[nodiscard]] std::vector<uint32_t> preimage(const MapperResult& r, std::size_t cell) const;
};

/// STR-02: what a cover did with the points, over the visible points.
struct MapperSummary {
    uint64_t points = 0;            ///< Visible points
    uint64_t assigned = 0;          ///< In at least one cluster
    uint64_t noise_only = 0;        ///< Labelled noise and in no cluster
    uint64_t unassigned = 0;        ///< In no cluster (noise_only and lens_excluded included)
    uint64_t lens_excluded = 0;     ///< Unmeasurable by the lens: in no cell
    double assigned_fraction = 0;   ///< assigned / points (0 when no point)
    double mean_memberships = 0;    ///< Clusters per assigned point
    uint32_t max_memberships = 0;
    uint64_t multi_member = 0;      ///< Assigned points in two or more clusters
    uint32_t cells = 0;             ///< Cover intervals
    uint32_t empty_cells = 0;       ///< Intervals no visible point falls in
    uint32_t clusters = 0;          ///< Clusters with a visible member
    uint32_t components = 0;        ///< Connected components of the nerve over those clusters
    uint32_t isolated_clusters = 0; ///< Clusters linked to no other
};

[[nodiscard]] MapperSummary summarize(const MapperResult& m, const std::function<bool(uint32_t)>& visible);

/// Agreement of two covers' overlapping memberships, lossless: the Jaccard
/// index of the sets of visible point pairs that share a cluster. Null
/// when neither has such a pair, or when either set passes `max_pairs`.
[[nodiscard]] std::optional<double> co_membership_jaccard(const MapperResult& a, const MapperResult& b,
                                                          const std::function<bool(uint32_t)>& visible,
                                                          uint64_t max_pairs);

/// The nerve of a cover, built by inverting memberships (spec Part 13): a
/// pair of clusters is linked by the visible points they share, each point
/// counted once; three clusters form a 2-simplex only when some visible
/// point belongs to all three, never because the three pairs overlap.
struct NerveLink {
    uint32_t a = 0, b = 0;   ///< Cluster ids, a < b
    uint64_t shared = 0;     ///< Visible points in both
    double   jaccard = 0;    ///< shared / visible points in either
};
struct NerveTriangle {
    uint32_t a = 0, b = 0, c = 0;  ///< Cluster ids, a < b < c
    uint64_t shared = 0;           ///< Visible points in all three
};
struct MapperNerve {
    std::vector<NerveLink> links;          ///< Ascending (a, b)
    std::vector<NerveTriangle> triangles;  ///< Ascending (a, b, c)
    /// Pairwise-overlapping triples with no common point: what a nerve
    /// inferred from pairwise overlaps alone would wrongly fill.
    uint64_t hollow_triples = 0;
    /// False when the points' memberships passed `max_triples` triples in
    /// all: triangles are then a lower bound and hollow_triples unknown.
    bool complete = true;
};
[[nodiscard]] MapperNerve mapper_nerve(const MapperResult& m, const std::function<bool(uint32_t)>& visible,
                                       uint64_t max_triples);

} // namespace apeiron::systems
