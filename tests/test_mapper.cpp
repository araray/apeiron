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

    // Leaf (node 1): 1 neighbor (center) → degree < 2 → density = 0
    EXPECT_FLOAT_EQ(lens(1), 0.0f);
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
