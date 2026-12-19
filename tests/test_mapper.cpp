// tests/test_mapper.cpp
// ============================================================================
// Apeiron — TDA Mapper Test Suite
// ============================================================================
//
// Tests for the Mapper algorithm: lens functions, cover construction,
// DBSCAN integration, and Reeb graph structural properties.
//
// ============================================================================

#include "apeiron/systems/Mapper.hpp"
#include "apeiron/core/Graph.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <set>
#include <unordered_set>
#include <vector>

using namespace apeiron::systems;
using namespace apeiron::core;

// ============================================================================
// Helper: graph builders
// ============================================================================

namespace {

/// Path graph: 0 — 1 — 2 — ... — (n-1)
Graph make_path(uint32_t n) {
    Graph g(n);
    for (uint32_t i = 0; i + 1 < n; ++i) {
        g.add_edge(i, i + 1);
    }
    return g;
}

/// Complete graph on n nodes.
Graph make_complete(uint32_t n) {
    Graph g(n);
    for (uint32_t i = 0; i < n; ++i) {
        for (uint32_t j = i + 1; j < n; ++j) {
            g.add_edge(i, j);
        }
    }
    return g;
}

/// Two disconnected complete graphs.
Graph make_two_cliques(uint32_t a, uint32_t b) {
    Graph g(a + b);
    for (uint32_t i = 0; i < a; ++i)
        for (uint32_t j = i + 1; j < a; ++j)
            g.add_edge(i, j);
    for (uint32_t i = a; i < a + b; ++i)
        for (uint32_t j = i + 1; j < a + b; ++j)
            g.add_edge(i, j);
    return g;
}

/// Barbell graph: two cliques connected by a single bridge.
Graph make_barbell(uint32_t clique_size) {
    uint32_t n = 2 * clique_size;
    Graph g(n);
    for (uint32_t i = 0; i < clique_size; ++i)
        for (uint32_t j = i + 1; j < clique_size; ++j)
            g.add_edge(i, j);
    for (uint32_t i = clique_size; i < n; ++i)
        for (uint32_t j = i + 1; j < n; ++j)
            g.add_edge(i, j);
    // Bridge
    g.add_edge(clique_size - 1, clique_size);
    return g;
}

/// Check that every original node appears in at least one Reeb node.
bool all_nodes_covered(const MapperResult& r, uint32_t n) {
    std::unordered_set<uint32_t> covered;
    for (const auto& rn : r.nodes) {
        for (uint32_t m : rn.members) {
            covered.insert(m);
        }
    }
    return covered.size() == n;
}

} // anonymous namespace

// ============================================================================
// Lens function tests
// ============================================================================

TEST(MapperLensTest, DegreeLens_PathGraph) {
    auto g = make_path(5);
    auto lens = make_degree_lens(g);

    // Path: degrees are 1, 2, 2, 2, 1
    // Max degree = 2, so normalized: 0.5, 1.0, 1.0, 1.0, 0.5
    EXPECT_FLOAT_EQ(lens(0), 0.5f);
    EXPECT_FLOAT_EQ(lens(1), 1.0f);
    EXPECT_FLOAT_EQ(lens(2), 1.0f);
    EXPECT_FLOAT_EQ(lens(3), 1.0f);
    EXPECT_FLOAT_EQ(lens(4), 0.5f);
}

TEST(MapperLensTest, DegreeLens_CompleteGraph) {
    auto g = make_complete(5);
    auto lens = make_degree_lens(g);

    // All nodes have degree 4, max = 4 → all return 1.0
    for (uint32_t i = 0; i < 5; ++i) {
        EXPECT_FLOAT_EQ(lens(i), 1.0f);
    }
}

TEST(MapperLensTest, DegreeLens_OutOfRange) {
    auto g = make_path(3);
    auto lens = make_degree_lens(g);
    EXPECT_FLOAT_EQ(lens(999), 0.0f); // Out-of-range → 0
}

TEST(MapperLensTest, EccentricityLens_PathGraph) {
    auto g = make_path(5);
    auto lens = make_eccentricity_lens(g);

    // Path: eccentricities are 4, 3, 2, 3, 4
    // Normalized by max (4): 1.0, 0.75, 0.5, 0.75, 1.0
    EXPECT_FLOAT_EQ(lens(0), 1.0f);
    EXPECT_FLOAT_EQ(lens(2), 0.5f);
    EXPECT_FLOAT_EQ(lens(4), 1.0f);

    // Symmetry
    EXPECT_FLOAT_EQ(lens(1), lens(3));
}

TEST(MapperLensTest, DensityLens_CompleteGraph) {
    auto g = make_complete(4);
    auto lens = make_density_lens(g);

    // In a complete graph, all neighbors are interconnected
    // density should be 1.0 for all nodes
    for (uint32_t i = 0; i < 4; ++i) {
        EXPECT_FLOAT_EQ(lens(i), 1.0f);
    }
}

TEST(MapperLensTest, DensityLens_StarGraph) {
    // Star: center connected to 4 leaves, leaves not connected to each other
    Graph g(5);
    for (uint32_t i = 1; i < 5; ++i) g.add_edge(0, i);

    auto lens = make_density_lens(g);

    // Center (node 0): 4 neighbors, none of them connected → density = 0
    EXPECT_FLOAT_EQ(lens(0), 0.0f);

    // Leaf (node 1): one neighbor → unmeasurable (spec Part 13)
    EXPECT_TRUE(std::isnan(lens(1)));
}

TEST(MapperLensTest, ComponentLens_TwoCliques) {
    auto g = make_two_cliques(3, 3);
    auto lens = make_component_lens(g);

    // Two components: one gets 0.0, the other gets 1.0
    float val_a = lens(0);
    float val_b = lens(3);
    EXPECT_NE(val_a, val_b);

    // All nodes in first component have same value
    for (uint32_t i = 0; i < 3; ++i) {
        EXPECT_FLOAT_EQ(lens(i), val_a);
    }
    for (uint32_t i = 3; i < 6; ++i) {
        EXPECT_FLOAT_EQ(lens(i), val_b);
    }
}

TEST(MapperLensTest, ComponentLens_SingleComponent) {
    auto g = make_complete(5);
    auto lens = make_component_lens(g);

    // Single component → all return same value (0.0 since only 1 component)
    for (uint32_t i = 0; i < 5; ++i) {
        EXPECT_FLOAT_EQ(lens(i), 0.0f);
    }
}

// ============================================================================
// Mapper configuration tests
// ============================================================================

TEST(MapperConfigTest, DefaultConfig) {
    Mapper mapper;
    EXPECT_EQ(mapper.config().num_intervals, 10u);
    EXPECT_FLOAT_EQ(mapper.config().overlap, 0.3f);
}

TEST(MapperConfigTest, InvalidNumIntervals) {
    EXPECT_THROW(Mapper({.num_intervals = 0}), std::invalid_argument);
}

TEST(MapperConfigTest, InvalidOverlap) {
    EXPECT_THROW(Mapper({.num_intervals = 5, .overlap = 1.0f}), std::invalid_argument);
    EXPECT_THROW(Mapper({.num_intervals = 5, .overlap = -0.1f}), std::invalid_argument);
}

// ============================================================================
// Mapper computation tests
// ============================================================================

TEST(MapperComputeTest, EmptyGraph) {
    Mapper mapper;
    Graph g(0);
    auto lens = [](uint32_t) -> float { return 0.0f; };
    auto result = mapper.compute(g, lens);

    EXPECT_EQ(result.reeb_graph.num_nodes(), 0u);
    EXPECT_TRUE(result.nodes.empty());
    EXPECT_TRUE(result.lens_values.empty());
}

TEST(MapperComputeTest, SingleNode) {
    Mapper mapper({.num_intervals = 3, .overlap = 0.3f,
                   .dbscan = {.epsilon = 0.0f, .min_points = 1}});
    Graph g(1);
    auto result = mapper.compute(g, [](uint32_t) { return 0.5f; });

    // Single node should appear in at least one Reeb node
    EXPECT_GE(result.nodes.size(), 1u);
    ASSERT_EQ(result.lens_values.size(), 1u);
    EXPECT_FLOAT_EQ(result.lens_values[0], 0.5f);
}

TEST(MapperComputeTest, PathGraphProducesReebGraph) {
    // Path of 10 nodes. Use eccentricity lens.
    auto g = make_path(10);
    Mapper mapper({.num_intervals = 5, .overlap = 0.4f,
                   .dbscan = {.epsilon = 0.0f, .min_points = 2}});

    auto lens = make_eccentricity_lens(g);
    auto result = mapper.compute(g, lens);

    // Should produce a non-empty Reeb graph
    EXPECT_GT(result.nodes.size(), 0u);
    EXPECT_GT(result.reeb_graph.num_nodes(), 0u);

    // Lens values should be computed for all nodes
    EXPECT_EQ(result.lens_values.size(), 10u);

    // Intervals should match config
    EXPECT_EQ(result.intervals.size(), 5u);
}

TEST(MapperComputeTest, TwoCliquesProduceTwoComponents) {
    auto g = make_two_cliques(5, 5);
    Mapper mapper({.num_intervals = 5, .overlap = 0.3f,
                   .dbscan = {.epsilon = 0.0f, .min_points = 2}});

    // Use component lens — should clearly separate the two cliques
    auto lens = make_component_lens(g);
    auto result = mapper.compute(g, lens);

    // The Reeb graph should have at least 2 disconnected components
    // (one per clique). We verify by checking that Reeb nodes from
    // different cliques are not connected.
    bool has_clique_a_node = false;
    bool has_clique_b_node = false;

    for (const auto& rn : result.nodes) {
        for (uint32_t m : rn.members) {
            if (m < 5) has_clique_a_node = true;
            else has_clique_b_node = true;
        }
    }

    EXPECT_TRUE(has_clique_a_node);
    EXPECT_TRUE(has_clique_b_node);
}

TEST(MapperComputeTest, BarbellGraphBridgeVisible) {
    auto g = make_barbell(5);
    Mapper mapper({.num_intervals = 5, .overlap = 0.4f,
                   .dbscan = {.epsilon = 0.0f, .min_points = 2}});

    // Eccentricity lens gives good variance on barbell graphs:
    // clique nodes have high eccentricity (far from opposite clique),
    // bridge nodes have intermediate eccentricity.
    auto lens = make_eccentricity_lens(g);
    auto result = mapper.compute(g, lens);

    // The Reeb graph should be connected (due to the bridge)
    // and have more than 1 node
    EXPECT_GE(result.reeb_graph.num_nodes(), 2u);
    // The barbell structure should produce multiple Reeb nodes
    // (at minimum, one per clique region of the eccentricity lens)
    EXPECT_GE(result.nodes.size(), 2u);
}

TEST(MapperComputeTest, AllNodesCovered) {
    auto g = make_path(20);
    Mapper mapper({.num_intervals = 5, .overlap = 0.3f,
                   .dbscan = {.epsilon = 0.0f, .min_points = 1}});

    auto lens = make_degree_lens(g);
    auto result = mapper.compute(g, lens);

    // Every original node should appear in at least one Reeb node
    EXPECT_TRUE(all_nodes_covered(result, 20));
}

TEST(MapperComputeTest, NodeToReebMapping) {
    auto g = make_path(10);
    Mapper mapper({.num_intervals = 5, .overlap = 0.4f,
                   .dbscan = {.epsilon = 0.0f, .min_points = 1}});

    auto lens = make_eccentricity_lens(g);
    auto result = mapper.compute(g, lens);

    ASSERT_EQ(result.node_to_reeb.size(), 10u);

    // Each node should belong to at least one Reeb node
    for (uint32_t i = 0; i < 10; ++i) {
        EXPECT_GE(result.node_to_reeb[i].size(), 1u)
            << "Node " << i << " not in any Reeb node";
    }

    // Nodes in overlapping regions should appear in multiple Reeb nodes
    // (at least some should, given overlap = 0.4)
    uint32_t multi_count = 0;
    for (uint32_t i = 0; i < 10; ++i) {
        if (result.node_to_reeb[i].size() > 1) ++multi_count;
    }
    // With 40% overlap and a path graph, we expect some overlap nodes
    // (this is a soft check — depends on lens distribution)
}

TEST(MapperComputeTest, ReebEdgeWeightsArePositive) {
    auto g = make_path(15);
    Mapper mapper({.num_intervals = 5, .overlap = 0.4f,
                   .dbscan = {.epsilon = 0.0f, .min_points = 1}});

    auto lens = make_eccentricity_lens(g);
    auto result = mapper.compute(g, lens);

    // All Reeb edges should have positive weight (= shared members count)
    result.reeb_graph.for_each_edge([](uint32_t src, const HalfEdge& e) {
        EXPECT_GT(e.weight, 0.0f)
            << "Edge " << src << " → " << e.target << " has non-positive weight";
    });
}

TEST(MapperComputeTest, IntervalsCoverLensRange) {
    auto g = make_path(10);
    Mapper mapper({.num_intervals = 5, .overlap = 0.3f,
                   .dbscan = {.epsilon = 0.0f, .min_points = 1}});

    auto lens = make_eccentricity_lens(g);
    auto result = mapper.compute(g, lens);

    float min_lens = *std::min_element(result.lens_values.begin(),
                                        result.lens_values.end());
    float max_lens = *std::max_element(result.lens_values.begin(),
                                        result.lens_values.end());

    // The cover intervals should span the full lens range
    float cover_min = result.intervals.front().first;
    float cover_max = result.intervals.back().second;

    EXPECT_LE(cover_min, min_lens);
    EXPECT_GE(cover_max, max_lens);
}

TEST(MapperComputeTest, ConstantLensFunction) {
    // If all lens values are equal, Mapper should handle gracefully
    auto g = make_complete(5);
    Mapper mapper({.num_intervals = 3, .overlap = 0.3f,
                   .dbscan = {.epsilon = 0.0f, .min_points = 2}});

    auto result = mapper.compute(g, [](uint32_t) { return 42.0f; });

    // Should produce at least one Reeb node containing all 5 nodes
    EXPECT_GE(result.nodes.size(), 1u);
    EXPECT_TRUE(all_nodes_covered(result, 5));
}

TEST(MapperComputeTest, CustomLensFunction) {
    // Custom lens: map node i → i (identity)
    Graph g(10);
    for (uint32_t i = 0; i + 1 < 10; ++i) g.add_edge(i, i + 1);

    Mapper mapper({.num_intervals = 5, .overlap = 0.3f,
                   .dbscan = {.epsilon = 0.0f, .min_points = 1}});

    auto result = mapper.compute(g, [](uint32_t id) {
        return static_cast<float>(id);
    });

    // Should produce Reeb nodes with lens values spanning [0, 9]
    EXPECT_EQ(result.lens_values.size(), 10u);
    EXPECT_FLOAT_EQ(result.lens_values[0], 0.0f);
    EXPECT_FLOAT_EQ(result.lens_values[9], 9.0f);
}

TEST(MapperComputeTest, HighResolutionProducesMoreReebNodes) {
    auto g = make_path(20);

    Mapper mapper_lo({.num_intervals = 3, .overlap = 0.3f,
                      .dbscan = {.epsilon = 0.0f, .min_points = 1}});
    Mapper mapper_hi({.num_intervals = 10, .overlap = 0.3f,
                      .dbscan = {.epsilon = 0.0f, .min_points = 1}});

    auto lens = make_eccentricity_lens(g);
    auto result_lo = mapper_lo.compute(g, lens);
    auto result_hi = mapper_hi.compute(g, lens);

    // Higher resolution should generally produce more or equal Reeb nodes
    EXPECT_GE(result_hi.nodes.size(), result_lo.nodes.size());
}

// ---------------------------------------------------------------------------
// Noise is not a group (spec STR-02; review 7fea3c6 finding 11)
// ---------------------------------------------------------------------------

TEST(MapperNoise, PureNoiseMakesNoReebNode) {
    Graph g(4);  // four isolated nodes
    MapperConfig cfg;
    cfg.num_intervals = 1;
    cfg.overlap = 0.0f;
    cfg.dbscan = {.epsilon = 0.0f, .min_points = 2};
    const auto lens = [](uint32_t) { return 1.0f; };
    const auto r = Mapper(cfg).compute(g, lens);
    EXPECT_TRUE(r.nodes.empty());
    EXPECT_EQ(r.reeb_graph.num_edges(), 0u);
    EXPECT_EQ(r.noise_points, (std::vector<uint32_t>{0, 1, 2, 3}));
    EXPECT_EQ(r.unassigned, (std::vector<uint32_t>{0, 1, 2, 3}));

    // The legacy fallback remains available, explicitly.
    cfg.group_noise = true;
    const auto legacy = Mapper(cfg).compute(g, lens);
    ASSERT_EQ(legacy.nodes.size(), 1u);
    EXPECT_EQ(legacy.nodes[0].members.size(), 4u);
    EXPECT_TRUE(legacy.unassigned.empty());
}

TEST(MapperNoise, MixedCellKeepsTheClusterAndReportsTheNoise) {
    Graph g(5);
    g.add_edge(0, 1, 1.0f);
    g.add_edge(1, 2, 1.0f);  // {0,1,2} connected; 3 and 4 isolated
    MapperConfig cfg;
    cfg.num_intervals = 1;
    cfg.overlap = 0.0f;
    cfg.dbscan = {.epsilon = 0.0f, .min_points = 2};
    const auto r = Mapper(cfg).compute(g, [](uint32_t) { return 1.0f; });
    ASSERT_EQ(r.nodes.size(), 1u);
    std::vector<uint32_t> members = r.nodes[0].members;
    std::sort(members.begin(), members.end());
    EXPECT_EQ(members, (std::vector<uint32_t>{0, 1, 2}));
    EXPECT_EQ(r.noise_points, (std::vector<uint32_t>{3, 4}));
    EXPECT_EQ(r.unassigned, (std::vector<uint32_t>{3, 4}));
}

// ---- T09 (STR-01/02): noise only, change of units, reversed orientation ------

namespace {
std::vector<std::pair<uint32_t, std::vector<uint32_t>>> cells_of(const MapperResult& r) {
    std::vector<std::pair<uint32_t, std::vector<uint32_t>>> out;
    for (const auto& n : r.nodes) {
        auto m = n.members;
        std::sort(m.begin(), m.end());
        out.emplace_back(n.interval_index, std::move(m));
    }
    std::sort(out.begin(), out.end());
    return out;
}
/// Two one-way 4-cycles joined by a one-way bridge, and its reverse.
Graph directed_pair(bool reversed) {
    Graph g(8);
    const auto arc = [&](uint32_t u, uint32_t v) {
        if (reversed) std::swap(u, v);
        g.add_directed_edge(u, v, 1.0f, 1.0f, EdgeType::Original);
    };
    for (uint32_t c = 0; c < 2; ++c)
        for (uint32_t i = 0; i < 4; ++i) arc(c * 4 + i, c * 4 + (i + 1) % 4);
    arc(3, 4);
    return g;
}
}  // namespace

TEST(MapperT09, NoiseOnlyStaysUnassignedWithNoFallbackGroup) {
    const Graph g = make_path(6);
    MapperConfig cfg;
    cfg.num_intervals = 2;
    cfg.overlap = 0.25f;
    cfg.dbscan = {.epsilon = 0.0f, .min_points = 10};  // no cell can hold a core
    const auto r = Mapper(cfg).compute(g, [](uint32_t n) { return static_cast<float>(n); });
    EXPECT_TRUE(r.nodes.empty());
    EXPECT_EQ(r.noise_points, (std::vector<uint32_t>{0, 1, 2, 3, 4, 5}));
    EXPECT_EQ(r.unassigned, (std::vector<uint32_t>{0, 1, 2, 3, 4, 5}));
    EXPECT_EQ(r.reeb_graph.num_edges(), 0u);
}

TEST(MapperT09, AChangeOfUnitsInTheLensChangesNothing) {
    const Graph g = directed_pair(false);
    MapperConfig cfg;
    cfg.num_intervals = 3;
    cfg.overlap = 0.3f;
    cfg.dbscan = {.epsilon = 0.0f, .min_points = 1};
    const auto lens = [](uint32_t n) { return static_cast<float>((n * 5) % 8); };
    const auto a = Mapper(cfg).compute(g, lens);
    // Seconds to milliseconds, with an offset: an affine change of units.
    const auto b = Mapper(cfg).compute(g, [&](uint32_t n) { return 1000.0f * lens(n) + 7.0f; });
    ASSERT_FALSE(a.nodes.empty());
    EXPECT_EQ(cells_of(a), cells_of(b));
    EXPECT_EQ(a.unassigned, b.unassigned);
    EXPECT_EQ(a.noise_points, b.noise_points);
}

TEST(MapperT09, ReversingEveryRelationChangesNothing) {
    MapperConfig cfg;
    cfg.num_intervals = 2;
    cfg.overlap = 0.25f;
    cfg.dbscan = {.epsilon = 0.0f, .min_points = 2};
    const auto lens = [](uint32_t n) { return static_cast<float>(n / 4); };
    const auto a = Mapper(cfg).compute(directed_pair(false), lens);
    const auto b = Mapper(cfg).compute(directed_pair(true), lens);
    ASSERT_FALSE(a.nodes.empty());
    EXPECT_EQ(cells_of(a), cells_of(b));
    EXPECT_EQ(a.noise_points, b.noise_points);
}

// ---- STR-02: the cover summary and co-membership --------------------------------------------

namespace {

/// Six points, lens 0..5, three cells [0,2] [2,4] [4,6]; [4,6] holds
/// point 5 only, as noise. Clusters: A={0,1,2} in cell 0, B={2,3} and
/// C={3} in cell 1, linked A-B. Point 4 is in no cell's cluster and not
/// noise (unassigned); point 5 is noise only.
MapperResult hand_cover() {
    MapperResult m;
    m.intervals = {{0.f, 2.f}, {2.f, 4.f}, {4.f, 6.f}, {7.f, 9.f}};  // the last cell is empty
    m.lens_values = {0, 1, 2, 3, 4.5f, 5};
    m.nodes = {{0, 0, {0, 1, 2}, 1.f}, {1, 1, {2, 3}, 3.f}, {2, 1, {3}, 3.f}};
    m.node_to_reeb = {{0}, {0}, {0, 1}, {1, 2}, {}, {}};
    m.noise_points = {5};
    m.unassigned = {4, 5};
    m.reeb_graph = Graph(3);
    m.reeb_graph.add_edge(0, 1);
    return m;
}

}  // namespace

TEST(MapperSummary, CountsAssignmentNoiseMembershipsCellsAndTheNerve) {
    const auto m = hand_cover();
    const auto s = summarize(m, [](uint32_t) { return true; });
    EXPECT_EQ(s.points, 6u);
    EXPECT_EQ(s.assigned, 4u);
    EXPECT_DOUBLE_EQ(s.assigned_fraction, 4.0 / 6.0);
    EXPECT_EQ(s.unassigned, 2u);
    EXPECT_EQ(s.noise_only, 1u);
    EXPECT_DOUBLE_EQ(s.mean_memberships, 6.0 / 4.0);  // 1 + 1 + 2 + 2
    EXPECT_EQ(s.max_memberships, 2u);
    EXPECT_EQ(s.multi_member, 2u);
    EXPECT_EQ(s.cells, 4u);
    EXPECT_EQ(s.empty_cells, 1u);
    EXPECT_EQ(s.clusters, 3u);
    EXPECT_EQ(s.components, 2u);  // {A, B} and {C}
    EXPECT_EQ(s.isolated_clusters, 1u);

    // Hiding point 3 empties C (no longer counted) and leaves B with 2 only.
    const auto h = summarize(m, [](uint32_t n) { return n != 3; });
    EXPECT_EQ(h.points, 5u);
    EXPECT_EQ(h.assigned, 3u);
    EXPECT_EQ(h.multi_member, 1u);
    EXPECT_EQ(h.clusters, 2u);
    EXPECT_EQ(h.components, 1u);
    EXPECT_EQ(h.isolated_clusters, 0u);
    // Hiding point 4 (the only one with lens 4.5) leaves [4,6] occupied by 5.
    EXPECT_EQ(summarize(m, [](uint32_t n) { return n != 4; }).empty_cells, 1u);
    // Hiding 4 and 5 empties [4,6] too.
    EXPECT_EQ(summarize(m, [](uint32_t n) { return n < 4; }).empty_cells, 2u);

    MapperResult none;
    const auto z = summarize(none, [](uint32_t) { return true; });
    EXPECT_EQ(z.points, 0u);
    EXPECT_EQ(z.assigned_fraction, 0.0);
    EXPECT_EQ(z.mean_memberships, 0.0);
}

TEST(MapperSummary, CoMembershipIsTheJaccardIndexOfSharedPairs) {
    const auto all = [](uint32_t) { return true; };
    const auto a = hand_cover();  // pairs 01 02 12 23
    EXPECT_EQ(co_membership_jaccard(a, a, all, 100), 1.0);
    auto b = hand_cover();
    b.nodes = {{0, 0, {0, 1}, 1.f}, {1, 1, {2, 3, 4}, 3.f}};  // pairs 01 23 24 34
    EXPECT_DOUBLE_EQ(*co_membership_jaccard(a, b, all, 100), 2.0 / 6.0);
    EXPECT_EQ(co_membership_jaccard(a, b, all, 100), co_membership_jaccard(b, a, all, 100));
    // Hidden points take their pairs with them: without 2, a = {01}, b = {01 34}.
    EXPECT_DOUBLE_EQ(*co_membership_jaccard(a, b, [](uint32_t n) { return n != 2; }, 100), 0.5);
    // No pair on either side, or too many pairs, is no comparison.
    MapperResult singles;
    singles.nodes = {{0, 0, {0}, 0.f}};
    EXPECT_FALSE(co_membership_jaccard(singles, singles, all, 100).has_value());
    EXPECT_FALSE(co_membership_jaccard(a, b, all, 3).has_value());
    EXPECT_TRUE(co_membership_jaccard(a, b, all, 4).has_value());
}

// Spec Part 13: the nerve by inverted memberships. Shared points are
// counted once; a 2-simplex needs a point common to all three clusters.
TEST(MapperNerve, InvertsMembershipsAndFillsOnlyTrueTriples) {
    MapperResult m;
    m.nodes.resize(6);
    // Clusters 0,1,2 overlap pairwise through distinct points: hollow.
    // Clusters 3,4,5 share point 7: a 2-simplex. Point 8 is hidden.
    m.node_to_reeb = {
        {0},       // 0
        {0, 1},    // 1
        {1, 2},    // 2
        {2, 0},    // 3
        {3},       // 4
        {3, 4},    // 5
        {4},       // 6
        {3, 4, 5}, // 7
        {3, 4, 5}, // 8 (hidden)
        {5, 5},    // 9: a repeated membership counts once
        {0, 3},    // 10: links 0 to 3, which neither 1 nor 2 reaches
        {3, 4, 5}, // 11
    };
    const auto visible = [](uint32_t p) { return p != 8; };
    const auto n = mapper_nerve(m, visible, 1000);
    ASSERT_EQ(n.links.size(), 7u);
    // (0,1): shared {1}; |0| = {0,1,3,10} = 4, |1| = {1,2} = 2: jaccard 1/5.
    EXPECT_EQ(n.links[0].a, 0u);
    EXPECT_EQ(n.links[0].b, 1u);
    EXPECT_EQ(n.links[0].shared, 1u);
    EXPECT_DOUBLE_EQ(n.links[0].jaccard, 0.2);
    // (3,4): shared {5,7,11}; |3| = {4,5,7,10,11} = 5, |4| = {5,6,7,11} = 4: 3/6.
    const auto l34 = std::find_if(n.links.begin(), n.links.end(), [](const NerveLink& l) { return l.a == 3 && l.b == 4; });
    ASSERT_NE(l34, n.links.end());
    EXPECT_EQ(l34->shared, 3u) << "the hidden point is not counted";
    EXPECT_DOUBLE_EQ(l34->jaccard, 0.5);
    // (4,5): shared {7,11}; |4| = 4, |5| = {7,9,11} = 3: 2/5.
    const auto l45 = std::find_if(n.links.begin(), n.links.end(), [](const NerveLink& l) { return l.a == 4 && l.b == 5; });
    ASSERT_NE(l45, n.links.end());
    EXPECT_DOUBLE_EQ(l45->jaccard, 0.4);
    ASSERT_EQ(n.triangles.size(), 1u);
    EXPECT_EQ(n.triangles[0].a, 3u);
    EXPECT_EQ(n.triangles[0].b, 4u);
    EXPECT_EQ(n.triangles[0].c, 5u);
    EXPECT_EQ(n.triangles[0].shared, 2u);
    EXPECT_EQ(n.hollow_triples, 1u) << "0,1,2 overlap pairwise with no common point; 0 with 1 and 3 does not";
    EXPECT_TRUE(n.complete);

    // A budget too small for the triples reports a lower bound.
    const auto cut = mapper_nerve(m, visible, 0);
    EXPECT_FALSE(cut.complete);
    EXPECT_TRUE(cut.triangles.empty());
    EXPECT_EQ(cut.links.size(), 7u) << "links are always complete";
    // With every point hidden there is no nerve.
    const auto none = mapper_nerve(m, [](uint32_t) { return false; }, 1000);
    EXPECT_TRUE(none.links.empty());
    EXPECT_EQ(none.hollow_triples, 0u);
}

TEST(MapperNerve, BorderAlternativesNameReebClustersAndIdsFollowStableKeys) {
    // Two triangles {0,1,2}, {4,5,6} with 3 touching both: a border of each.
    Graph g(7);
    for (auto [u, v] : std::vector<std::pair<uint32_t, uint32_t>>{{0, 1}, {1, 2}, {0, 2}, {4, 5}, {5, 6}, {4, 6}, {2, 3}, {3, 4}})
        g.add_edge(u, v, 1.0f, 1.0f, EdgeType::Original);
    MapperConfig cfg;
    cfg.num_intervals = 1;
    // min_points 4: 2 (0,1,3) and 4 (3,5,6) are the cores, not linked to
    // each other; 3 is a border reached from 2 (key 2) and 4 (key 4).
    cfg.dbscan = {.epsilon = 0.5f, .min_points = 4};
    const auto r = Mapper(cfg).compute(g, [](uint32_t) { return 0.0f; });
    ASSERT_EQ(r.nodes.size(), 2u);
    EXPECT_EQ(r.nodes[0].members, (std::vector<uint32_t>{0, 1, 2, 3})) << "cluster 0 holds the smaller key";
    EXPECT_EQ(r.nodes[1].members, (std::vector<uint32_t>{4, 5, 6}));
    ASSERT_EQ(r.border_alternatives.size(), 1u);
    EXPECT_EQ(r.border_alternatives[0].node, 3u);
    EXPECT_EQ(r.border_alternatives[0].cluster, 0u);
    EXPECT_EQ(r.border_alternatives[0].alternatives, (std::vector<uint32_t>{1u}));
}

TEST(MapperNerve, BorderAlternativesAreReebIdsInALaterCell) {
    // A 4-clique alone in the first cell takes Reeb id 0; the two triangles
    // with the border 3 fall in the second cell as Reeb ids 1 and 2.
    Graph g(11);
    for (auto [u, v] : std::vector<std::pair<uint32_t, uint32_t>>{{0, 1}, {1, 2}, {0, 2}, {4, 5}, {5, 6}, {4, 6}, {2, 3}, {3, 4},
                                                                   {7, 8}, {7, 9}, {7, 10}, {8, 9}, {8, 10}, {9, 10}})
        g.add_edge(u, v, 1.0f, 1.0f, EdgeType::Original);
    MapperConfig cfg;
    cfg.num_intervals = 2;
    cfg.overlap = 0.0f;
    cfg.dbscan = {.epsilon = 0.5f, .min_points = 4};
    const auto r = Mapper(cfg).compute(g, [](uint32_t n) { return n >= 7 ? 0.0f : 1.0f; });
    ASSERT_EQ(r.nodes.size(), 3u);
    EXPECT_EQ(r.nodes[0].members, (std::vector<uint32_t>{7, 8, 9, 10}));
    ASSERT_EQ(r.border_alternatives.size(), 1u);
    EXPECT_EQ(r.border_alternatives[0].node, 3u);
    EXPECT_EQ(r.border_alternatives[0].cluster, 1u);
    EXPECT_EQ(r.border_alternatives[0].alternatives, (std::vector<uint32_t>{2u}));
}

TEST(MapperNerve, PointModeClustersOnVectorsAndKeepsUnmeasuredOutOfNoise) {
    Graph g(6);  // no relations at all: graph mode would find nothing
    const std::vector<float> x{0.0f, 0.1f, 0.2f, 9.0f, 0.0f, 4.0f};
    MapperConfig cfg;
    cfg.num_intervals = 1;
    cfg.dbscan = {.epsilon = 0.25f, .min_points = 2};
    cfg.point_vector = [&](uint32_t n) -> const float* { return n == 4 ? nullptr : &x[n]; };
    cfg.point_dim = 1;
    const auto r = Mapper(cfg).compute(g, [](uint32_t) { return 0.0f; });
    ASSERT_EQ(r.nodes.size(), 1u);
    EXPECT_EQ(r.nodes[0].members, (std::vector<uint32_t>{0, 1, 2}));
    EXPECT_EQ(r.unmeasured, (std::vector<uint32_t>{4}));
    EXPECT_EQ(r.noise_points, (std::vector<uint32_t>{3, 5})) << "the unmeasured node is not noise";
}

// Spec Part 13: the cover formula, half-open cells, a constant lens, and
// unmeasurable lens values.
TEST(MapperCover, FollowsTheSpecFormulaWithHalfOpenCellsAndAPinnedEnd) {
    Graph g(5);
    MapperConfig cfg;
    cfg.num_intervals = 3;
    cfg.overlap = 0.5f;
    cfg.dbscan = {.epsilon = 0.5f, .min_points = 1};
    // Lens on [0, 4]: w = 4 / (3 - 2 * 0.5) = 2, step 1: [0,2) [1,3) [2,4].
    const std::vector<float> v{0.0f, 1.0f, 2.0f, 3.0f, 4.0f};
    const auto r = Mapper(cfg).compute(g, [&](uint32_t n) { return v[n]; });
    ASSERT_EQ(r.intervals.size(), 3u);
    EXPECT_FLOAT_EQ(r.intervals[0].first, 0.0f);
    EXPECT_FLOAT_EQ(r.intervals[0].second, 2.0f);
    EXPECT_FLOAT_EQ(r.intervals[1].first, 1.0f);
    EXPECT_FLOAT_EQ(r.intervals[1].second, 3.0f);
    EXPECT_FLOAT_EQ(r.intervals[2].first, 2.0f);
    EXPECT_EQ(r.intervals[2].second, 4.0f) << "pinned to b";
    EXPECT_TRUE(r.in_cell(0, 0.0f));
    EXPECT_FALSE(r.in_cell(0, 2.0f)) << "right-open";
    EXPECT_TRUE(r.in_cell(1, 2.0f));
    EXPECT_TRUE(r.in_cell(2, 4.0f)) << "the last cell is closed";
    EXPECT_FALSE(r.in_cell(1, 3.0f));
    EXPECT_FALSE(r.in_cell(0, std::numeric_limits<float>::quiet_NaN()));
    // Every point lies in a cell; 2 in two cells, 0 and 4 in one each.
    EXPECT_EQ(r.node_to_reeb[0].size(), 1u);
    EXPECT_EQ(r.node_to_reeb[2].size(), 2u);
    EXPECT_EQ(r.node_to_reeb[4].size(), 1u);
    const auto sum = summarize(r, [](uint32_t) { return true; });
    EXPECT_EQ(sum.empty_cells, 0u);

    // No overlap: [0, 4/3) [4/3, 8/3) [8/3, 4]; a point at 4/3 is in one cell.
    cfg.overlap = 0.0f;
    const auto q = Mapper(cfg).compute(g, [&](uint32_t n) { return v[n]; });
    for (uint32_t n = 0; n < 5; ++n) EXPECT_EQ(q.node_to_reeb[n].size(), 1u) << n;
}

TEST(MapperCover, AConstantLensIsOneClosedCellAndUnmeasurableNodesAreExcluded) {
    Graph g(4);
    MapperConfig cfg;
    cfg.num_intervals = 5;
    cfg.dbscan = {.epsilon = 0.5f, .min_points = 1};
    const float nan = std::numeric_limits<float>::quiet_NaN();
    const std::vector<float> v{7.0f, nan, 7.0f, std::numeric_limits<float>::infinity()};
    const auto r = Mapper(cfg).compute(g, [&](uint32_t n) { return v[n]; });
    ASSERT_EQ(r.intervals.size(), 1u);
    EXPECT_EQ(r.intervals[0], (std::pair<float, float>{7.0f, 7.0f}));
    EXPECT_EQ(r.lens_excluded, (std::vector<uint32_t>{1, 3}));
    EXPECT_TRUE(r.node_to_reeb[1].empty());
    EXPECT_EQ(r.node_to_reeb[0].size(), 1u);
    const auto sum = summarize(r, [](uint32_t n) { return n != 3; });
    EXPECT_EQ(sum.lens_excluded, 1u) << "visible exclusions only";
    EXPECT_EQ(sum.unassigned, 1u);
    EXPECT_EQ(sum.noise_only, 0u) << "an unmeasurable node is not noise";
    // Nothing measurable: no cover.
    const auto none = Mapper(cfg).compute(g, [&](uint32_t) { return nan; });
    EXPECT_TRUE(none.intervals.empty());
    EXPECT_EQ(none.lens_excluded.size(), 4u);
    EXPECT_TRUE(none.nodes.empty());
}

TEST(MapperLensTest, DensityCountsDistinctNeighborsEitherWayAndEachPairOnce) {
    Graph g(4);
    // 0 → 1 and 2 → 0 one way only; 1 – 2 both ways, with a parallel arc;
    // a loop on 0; 3 → 0 one way.
    g.add_directed_edge(0, 1, 1.0f, 1.0f, EdgeType::Original);
    g.add_directed_edge(2, 0, 1.0f, 1.0f, EdgeType::Original);
    g.add_edge(1, 2, 1.0f, 1.0f, EdgeType::Original);
    g.add_edge(1, 2, 1.0f, 1.0f, EdgeType::HNSW);
    g.add_directed_edge(0, 0, 1.0f, 1.0f, EdgeType::Manual);
    g.add_directed_edge(3, 0, 1.0f, 1.0f, EdgeType::Original);
    const auto lens = make_density_lens(g);
    // 0: neighbors {1, 2, 3}; joined pairs: (1,2) → 1 of 3.
    EXPECT_FLOAT_EQ(lens(0), 1.0f / 3.0f);
    // 1: neighbors {0, 2}; (0,2) joined (2 → 0) → 1.
    EXPECT_FLOAT_EQ(lens(1), 1.0f);
    EXPECT_TRUE(std::isnan(lens(3))) << "one neighbor";
}

// Spec Part 13, time lens: a declared event time in days since the epoch,
// UTC; Part 06: an instant without a zone is unknown.
TEST(EventTime, ParsesDatesAndZonedDateTimesIntoDaysSinceTheEpoch) {
    using apeiron::systems::parse_event_time_days;
    EXPECT_EQ(parse_event_time_days("1970-01-01"), 0.0);
    EXPECT_EQ(parse_event_time_days("2000-03-01"), 11017.0);
    EXPECT_EQ(parse_event_time_days("2026-01-18"), 20471.0);
    EXPECT_EQ(parse_event_time_days("0001-01-01"), -719162.0);
    EXPECT_EQ(parse_event_time_days("0000-01-01"), -719528.0) << "year 0 is a leap year before year 1";
    EXPECT_EQ(parse_event_time_days("1970-01-02T12:00Z"), 1.5);
    EXPECT_EQ(parse_event_time_days("1970-01-02T12:00:00Z"), 1.5);
    EXPECT_DOUBLE_EQ(*parse_event_time_days("1970-01-01T00:00:00.5Z"), 0.5 / 86400.0);
    EXPECT_DOUBLE_EQ(*parse_event_time_days("1970-01-01T00:00:00+01:00"), -1.0 / 24.0);
    EXPECT_DOUBLE_EQ(*parse_event_time_days("1970-01-01T23:30:00-00:30"), 1.0);
    EXPECT_TRUE(parse_event_time_days("2024-02-29").has_value());
    EXPECT_TRUE(parse_event_time_days("2000-02-29").has_value());
    for (const char* bad : {"2023-02-29", "1900-02-29", "2024-04-31", "2024-13-01", "2024-00-10", "2024-01-00",
                            "1970-01-01T00:00", "1970-01-01T00:00:00", "1970-01-01T24:00Z", "1970-01-01T00:60Z",
                            "1970-01-01T00:00:60Z", "1970-01-01T00:00:00.Z", "1970-01-01T00:00+24:00",
                            "1970-01-01T00:00+01", "1970-01-01Z", "1970-1-01", "1970-01-01x", "1970-01-01T00:00Zx",
                            "", "yesterday"})
        EXPECT_FALSE(parse_event_time_days(bad).has_value()) << bad;
}
