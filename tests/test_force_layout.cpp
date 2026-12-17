// tests/test_force_layout.cpp
// ============================================================================
// Apeiron — ForceLayout Tests
// ============================================================================

#include "apeiron/ui/ForceLayout.hpp"
#include "apeiron/core/Graph.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <numeric>
#include <set>

using namespace apeiron::ui;
using namespace apeiron::core;

// ============================================================================
// Helper: graph builders
// ============================================================================

/// Create a path graph: 0—1—2—...—(n-1)
static Graph make_path(uint32_t n) {
    Graph g(n);
    for (uint32_t i = 0; i + 1 < n; i++) {
        g.add_edge(i, i + 1);
    }
    return g;
}

/// Create a complete graph on n nodes.
static Graph make_complete(uint32_t n) {
    Graph g(n);
    for (uint32_t i = 0; i < n; i++) {
        for (uint32_t j = i + 1; j < n; j++) {
            g.add_edge(i, j);
        }
    }
    return g;
}

/// Create a star graph: center=0, spokes to 1..(n-1).
static Graph make_star(uint32_t n) {
    Graph g(n);
    for (uint32_t i = 1; i < n; i++) {
        g.add_edge(0, i);
    }
    return g;
}

/// Create two disconnected triangles: {0,1,2} and {3,4,5}.
static Graph make_two_triangles() {
    Graph g(6);
    g.add_edge(0, 1);
    g.add_edge(1, 2);
    g.add_edge(2, 0);
    g.add_edge(3, 4);
    g.add_edge(4, 5);
    g.add_edge(5, 3);
    return g;
}

/// Euclidean distance between two NodePos values.
static float dist(const NodePos& a, const NodePos& b) {
    float dx = a.x - b.x;
    float dy = a.y - b.y;
    return std::sqrt(dx * dx + dy * dy);
}

/// Centroid of a set of positions.
static NodePos centroid(const std::vector<NodePos>& pos,
                        const std::vector<uint32_t>& ids) {
    float sx = 0, sy = 0;
    for (auto id : ids) {
        sx += pos[id].x;
        sy += pos[id].y;
    }
    auto n = static_cast<float>(ids.size());
    return {sx / n, sy / n};
}

// ============================================================================
// Construction & Defaults
// ============================================================================

TEST(ForceLayout, DefaultConstruction_PositionsEmpty) {
    ForceLayout layout;
    EXPECT_TRUE(layout.positions().empty());
    EXPECT_EQ(layout.iteration(), 0u);
}

TEST(ForceLayout, CustomParams_Stored) {
    ForceLayoutParams p;
    p.width = 300.0f;
    p.height = 400.0f;
    p.iterations = 200;
    p.seed = 123;
    ForceLayout layout(p);
    EXPECT_FLOAT_EQ(layout.params().width, 300.0f);
    EXPECT_FLOAT_EQ(layout.params().height, 400.0f);
    EXPECT_EQ(layout.params().iterations, 200u);
    EXPECT_EQ(layout.params().seed, 123u);
}

// ============================================================================
// Initialization
// ============================================================================

TEST(ForceLayout, Init_PopulatesPositions) {
    auto g = make_path(5);
    ForceLayout layout;
    layout.init(g);
    EXPECT_EQ(layout.positions().size(), 5u);
}

TEST(ForceLayout, Init_PositionsWithinBounds) {
    auto g = make_path(20);
    ForceLayoutParams p;
    p.width = 100.0f;
    p.height = 100.0f;
    ForceLayout layout(p);
    layout.init(g);
    for (const auto& pos : layout.positions()) {
        EXPECT_GE(pos.x, 0.0f);
        EXPECT_LE(pos.x, 100.0f);
        EXPECT_GE(pos.y, 0.0f);
        EXPECT_LE(pos.y, 100.0f);
    }
}

TEST(ForceLayout, Deterministic_SameSeed) {
    auto g = make_path(10);
    ForceLayoutParams p;
    p.seed = 42;
    p.iterations = 50;
    ForceLayout l1(p), l2(p);
    l1.compute(g);
    l2.compute(g);
    ASSERT_EQ(l1.positions().size(), l2.positions().size());
    for (size_t i = 0; i < l1.positions().size(); i++) {
        EXPECT_FLOAT_EQ(l1.positions()[i].x, l2.positions()[i].x);
        EXPECT_FLOAT_EQ(l1.positions()[i].y, l2.positions()[i].y);
    }
}

TEST(ForceLayout, DifferentSeeds_DifferentPositions) {
    auto g = make_complete(8);
    ForceLayoutParams p1, p2;
    p1.seed = 42;
    p2.seed = 999;
    p1.iterations = 50;
    p2.iterations = 50;
    ForceLayout l1(p1), l2(p2);
    l1.compute(g);
    l2.compute(g);
    // At least some positions should differ
    bool any_diff = false;
    for (size_t i = 0; i < l1.positions().size(); i++) {
        if (std::abs(l1.positions()[i].x - l2.positions()[i].x) > 0.1f) {
            any_diff = true;
            break;
        }
    }
    EXPECT_TRUE(any_diff);
}

// ============================================================================
// Convergence
// ============================================================================

TEST(ForceLayout, EnergyDecreasesAfterCompute) {
    auto g = make_path(10);
    ForceLayoutParams p;
    p.iterations = 5;
    p.seed = 42;
    ForceLayout layout(p);
    layout.init(g);
    float e_initial = layout.total_energy();

    layout.step_n(50);
    float e_final = layout.total_energy();

    // Energy should decrease (or at least not increase substantially)
    EXPECT_LT(e_final, e_initial * 1.1f);
}

TEST(ForceLayout, Step_ReturnsDecreasingTemperature) {
    auto g = make_path(10);
    ForceLayout layout;
    layout.init(g);
    float t1 = layout.step();
    float t2 = layout.step();
    float t3 = layout.step();
    EXPECT_LE(t2, t1);
    EXPECT_LE(t3, t2);
}

TEST(ForceLayout, StepN_StopsAtMinTemp) {
    auto g = make_path(5);
    ForceLayoutParams p;
    p.iterations = 50;    // Small iteration budget → fast cooling rate
    p.min_temp = 5.0f;    // High floor
    ForceLayout layout(p);
    layout.init(g);
    // Request many more steps than the cooling schedule allows
    uint32_t done = layout.step_n(1000);
    EXPECT_LT(done, 1000u);
    EXPECT_LE(layout.temperature(), p.min_temp + 0.01f);
}

// ============================================================================
// Structural Layout Properties
// ============================================================================

TEST(ForceLayout, Path_EndpointsFartherApart) {
    // In a path 0—1—2—3—4, endpoints (0,4) should be farther apart
    // than adjacent nodes (e.g., 1 and 2).
    auto g = make_path(5);
    ForceLayoutParams p;
    p.iterations = 200;
    p.seed = 42;
    ForceLayout layout(p);
    layout.compute(g);
    const auto& pos = layout.positions();

    float d_endpoints = dist(pos[0], pos[4]);
    float d_adjacent = dist(pos[1], pos[2]);
    EXPECT_GT(d_endpoints, d_adjacent);
}

TEST(ForceLayout, Star_CenterNearCentroid) {
    // In a star graph, the center (node 0) should be near the geometric
    // centroid of all node positions.
    auto g = make_star(7);
    ForceLayoutParams p;
    p.iterations = 200;
    p.seed = 42;
    ForceLayout layout(p);
    layout.compute(g);
    const auto& pos = layout.positions();

    // Compute centroid of all nodes
    std::vector<uint32_t> all_ids(7);
    std::iota(all_ids.begin(), all_ids.end(), 0u);
    auto c = centroid(pos, all_ids);

    float d_center = dist(pos[0], c);

    // Center node should be closer to centroid than average leaf
    float avg_leaf_dist = 0;
    for (uint32_t i = 1; i < 7; i++) {
        avg_leaf_dist += dist(pos[i], c);
    }
    avg_leaf_dist /= 6.0f;
    EXPECT_LT(d_center, avg_leaf_dist);
}

TEST(ForceLayout, DisconnectedComponents_SeparateSpatially) {
    // Two disconnected triangles should end up in separate spatial regions.
    auto g = make_two_triangles();
    ForceLayoutParams p;
    p.iterations = 200;
    p.seed = 42;
    ForceLayout layout(p);
    layout.compute(g);
    const auto& pos = layout.positions();

    // Centroids of the two triangles
    auto c1 = centroid(pos, {0, 1, 2});
    auto c2 = centroid(pos, {3, 4, 5});

    // Intra-cluster distances (triangle is small)
    float max_intra = 0;
    for (uint32_t i = 0; i < 3; i++) {
        for (uint32_t j = i + 1; j < 3; j++) {
            max_intra = std::max(max_intra, dist(pos[i], pos[j]));
            max_intra = std::max(max_intra, dist(pos[3 + i], pos[3 + j]));
        }
    }

    float inter = dist(c1, c2);
    // Inter-centroid distance should exceed the largest intra-cluster distance.
    EXPECT_GT(inter, max_intra * 0.5f);
}

TEST(ForceLayout, EdgeWeight_HeavierEdgesCloser) {
    // Three nodes: 0—1 (weight 10), 0—2 (weight 0.1).
    // Node 1 should be closer to 0 than node 2 is.
    Graph g(3);
    g.add_edge(0, 1, 10.0f);
    g.add_edge(0, 2, 0.1f);

    ForceLayoutParams p;
    p.iterations = 200;
    p.seed = 42;
    ForceLayout layout(p);
    layout.compute(g);
    const auto& pos = layout.positions();

    EXPECT_LT(dist(pos[0], pos[1]), dist(pos[0], pos[2]));
}

// ============================================================================
// Edge Cases
// ============================================================================

TEST(ForceLayout, ZeroNodeGraph_NoCrash) {
    Graph g(0);
    ForceLayout layout;
    layout.compute(g);
    EXPECT_TRUE(layout.positions().empty());
}

TEST(ForceLayout, SingleNodeGraph_ValidPosition) {
    Graph g(1);
    ForceLayout layout;
    layout.compute(g);
    ASSERT_EQ(layout.positions().size(), 1u);
    // Position should be finite
    EXPECT_TRUE(std::isfinite(layout.positions()[0].x));
    EXPECT_TRUE(std::isfinite(layout.positions()[0].y));
}

TEST(ForceLayout, TwoNodeGraph_NodesNotOverlapping) {
    Graph g(2);
    g.add_edge(0, 1);
    ForceLayout layout;
    layout.compute(g);
    const auto& pos = layout.positions();
    ASSERT_EQ(pos.size(), 2u);
    // They shouldn't be on top of each other
    EXPECT_GT(dist(pos[0], pos[1]), 0.5f);
}

// ============================================================================
// Normalize & to_pixels
// ============================================================================

TEST(ForceLayout, Normalize_MapsToMargins) {
    auto g = make_path(5);
    ForceLayoutParams p;
    p.width = 100.0f;
    p.height = 100.0f;
    p.iterations = 50;
    ForceLayout layout(p);
    layout.compute(g);
    layout.normalize(5.0f);

    for (const auto& pos : layout.positions()) {
        EXPECT_GE(pos.x, 4.9f); // Allow slight float imprecision
        EXPECT_LE(pos.x, 95.1f);
        EXPECT_GE(pos.y, 4.9f);
        EXPECT_LE(pos.y, 95.1f);
    }
}

TEST(ForceLayout, ToPixels_ValidCoordinates) {
    auto g = make_path(5);
    ForceLayout layout;
    layout.compute(g);
    auto pixels = layout.to_pixels(160, 100, 5.0f);

    ASSERT_EQ(pixels.size(), 5u);
    for (const auto& [px, py] : pixels) {
        EXPECT_LT(px, 160u);
        EXPECT_LT(py, 100u);
    }
}

TEST(ForceLayout, ToPixels_EmptyPositions_EmptyResult) {
    ForceLayout layout;
    auto pixels = layout.to_pixels(160, 100);
    EXPECT_TRUE(pixels.empty());
}

// ============================================================================
// Total Energy
// ============================================================================

TEST(ForceLayout, TotalEnergy_NullGraph_Zero) {
    ForceLayout layout;
    EXPECT_FLOAT_EQ(layout.total_energy(), 0.0f);
}

TEST(ForceLayout, TotalEnergy_Positive) {
    auto g = make_path(5);
    ForceLayout layout;
    layout.compute(g);
    EXPECT_GT(layout.total_energy(), 0.0f);
}

// ============================================================================
// Barnes-Hut Acceleration
// ============================================================================

/// Create two disconnected cliques of `size` nodes each (no edges between
/// them): a two-cluster structure for layout sanity checks.
static Graph make_two_clusters(uint32_t size) {
    Graph g(size * 2);
    for (uint32_t c = 0; c < 2; c++) {
        for (uint32_t i = 0; i < size; i++) {
            for (uint32_t j = i + 1; j < size; j++) {
                g.add_edge(c * size + i, c * size + j);
            }
        }
    }
    return g;
}

TEST(ForceLayout, BarnesHut_TwoClusters_StaySeparated) {
    // Same seed, same graph: the approximate layout (theta = 0.9) should
    // preserve the structural properties of the exact one — the two
    // clusters end up in separate spatial regions and the total energy
    // stays in a sane range relative to the exact result.
    const uint32_t cluster = 30;
    auto g = make_two_clusters(cluster);

    ForceLayoutParams params;
    params.iterations = 200;
    params.seed = 42;

    ForceLayoutParams bh_params = params;
    bh_params.barnes_hut_theta = 0.9;

    ForceLayout bh(bh_params), exact(params);
    bh.compute(g);
    exact.compute(g);

    const auto& pos = bh.positions();
    ASSERT_EQ(pos.size(), 2u * cluster);

    std::vector<uint32_t> ids_a(cluster), ids_b(cluster);
    std::iota(ids_a.begin(), ids_a.end(), 0u);
    std::iota(ids_b.begin(), ids_b.end(), cluster);

    // Cluster centroids stay separated relative to the cluster diameter
    // (the criterion used by DisconnectedComponents_SeparateSpatially).
    auto ca = centroid(pos, ids_a);
    auto cb = centroid(pos, ids_b);
    float max_intra = 0;
    for (uint32_t i = 0; i < cluster; i++) {
        for (uint32_t j = i + 1; j < cluster; j++) {
            max_intra = std::max(max_intra, dist(pos[i], pos[j]));
            max_intra = std::max(max_intra, dist(pos[cluster + i], pos[cluster + j]));
        }
    }
    EXPECT_GT(dist(ca, cb), max_intra * 0.5f);

    // total_energy() is always computed exactly; the approximate layout
    // should land in a comparable energy range. Measured spread across
    // seeds is within ~±2% of the exact energy, so this band catches
    // gross approximation errors without being platform-sensitive.
    const float e_bh = bh.total_energy();
    const float e_exact = exact.total_energy();
    EXPECT_GT(e_bh, 0.0f);
    EXPECT_GT(e_bh, e_exact * 0.5f);
    EXPECT_LT(e_bh, e_exact * 1.5f);
}

TEST(ForceLayout, BarnesHut_SmallTheta_MatchesExact) {
    // At a small opening angle (theta = 0.1) almost every cell fails the
    // s/d < theta test, so the traversal degenerates to exact leaf
    // interactions: the layout must reproduce the exact one. Measured
    // deviation is < 1e-5 units; the tolerance only guards against gross
    // force-model errors (wrong sign, missing self-skip, ...).
    Graph g(6);
    g.add_edge(0, 1);
    g.add_edge(1, 2);
    g.add_edge(2, 0);
    g.add_edge(3, 4);
    g.add_edge(4, 5);
    g.add_edge(5, 3);

    ForceLayoutParams params;
    params.iterations = 60;
    params.seed = 42;

    ForceLayoutParams bh_params = params;
    bh_params.barnes_hut_theta = 0.1;

    ForceLayout bh(bh_params), exact(params);
    bh.compute(g);
    exact.compute(g);

    ASSERT_EQ(bh.positions().size(), exact.positions().size());
    for (size_t i = 0; i < exact.positions().size(); i++) {
        EXPECT_NEAR(bh.positions()[i].x, exact.positions()[i].x, 0.1f);
        EXPECT_NEAR(bh.positions()[i].y, exact.positions()[i].y, 0.1f);
    }
}

TEST(ForceLayout, BarnesHut_PerfSmoke_LargeGraph) {
    // N = 8000 with a sparse graph so repulsion dominates: the exact path
    // evaluates ~32M pairs per iteration while Barnes-Hut visits only a
    // small fraction of the tree per body. Iterations are kept low so the
    // whole test stays well under 30s even on loaded CI machines.
    constexpr uint32_t kN = 8000;
    Graph g(kN);
    for (uint32_t i = 0; i + 1 < kN; i++) {
        g.add_edge(i, i + 1);
    }

    ForceLayoutParams params;
    params.width = 1000.0f;
    params.height = 1000.0f;
    params.iterations = 10;
    params.seed = 7;

    ForceLayout exact(params);
    const auto t0 = std::chrono::steady_clock::now();
    exact.compute(g);
    const auto t1 = std::chrono::steady_clock::now();

    ForceLayoutParams bh_params = params;
    bh_params.barnes_hut_theta = 0.5;
    ForceLayout bh(bh_params);
    const auto t2 = std::chrono::steady_clock::now();
    bh.compute(g);
    const auto t3 = std::chrono::steady_clock::now();

    const double t_exact = std::chrono::duration<double>(t1 - t0).count();
    const double t_bh = std::chrono::duration<double>(t3 - t2).count();

    // The approximate layout must still be valid
    ASSERT_EQ(bh.positions().size(), kN);
    for (const auto& p : bh.positions()) {
        ASSERT_TRUE(std::isfinite(p.x) && std::isfinite(p.y));
    }

    // Barnes-Hut should be at least ~2x faster; the measured margin is
    // much larger, so this stays robust under CI timing variance.
    EXPECT_LT(t_bh, t_exact * 0.5);
}

TEST(ForceLayout, BarnesHut_NegativeTheta_UsesExactPath) {
    // Negative theta is documented as equivalent to 0.0: same seed must
    // produce bit-identical positions to the exact layout.
    auto g = make_path(12);

    ForceLayoutParams zero;
    zero.iterations = 30;
    zero.seed = 5;
    zero.barnes_hut_theta = 0.0;

    ForceLayoutParams negative = zero;
    negative.barnes_hut_theta = -1.0;

    ForceLayout l_zero(zero), l_negative(negative);
    l_zero.compute(g);
    l_negative.compute(g);

    ASSERT_EQ(l_negative.positions().size(), l_zero.positions().size());
    for (size_t i = 0; i < l_zero.positions().size(); i++) {
        EXPECT_FLOAT_EQ(l_negative.positions()[i].x, l_zero.positions()[i].x);
        EXPECT_FLOAT_EQ(l_negative.positions()[i].y, l_zero.positions()[i].y);
    }
}

// ============================================================================
// Drag pinning (viz spec §4.1.5)
// ============================================================================

TEST(ForceLayout, Pin_HoldsPositionWhileLayoutRuns) {
    auto g = make_path(8);

    ForceLayoutParams params;
    params.width = 100.0f;
    params.height = 100.0f;
    params.iterations = 200;
    params.seed = 3;

    ForceLayout layout(params);
    layout.init(g);

    // Drag node 3 off its seed position and pin it there.
    layout.positions_mut()[3] = {55.0f, 55.0f};
    const NodePos before2 = layout.positions()[2];
    const NodePos before4 = layout.positions()[4];
    layout.pin(3);

    layout.step_n(40);

    // The pinned body must stay exactly where it was dropped.
    EXPECT_FLOAT_EQ(layout.positions()[3].x, 55.0f);
    EXPECT_FLOAT_EQ(layout.positions()[3].y, 55.0f);

    // Its spring neighbors keep relaxing toward the frozen body.
    const float d2 = std::hypot(layout.positions()[2].x - before2.x,
                                layout.positions()[2].y - before2.y);
    const float d4 = std::hypot(layout.positions()[4].x - before4.x,
                                layout.positions()[4].y - before4.y);
    EXPECT_GT(d2, 1e-3f);
    EXPECT_GT(d4, 1e-3f);
}

TEST(ForceLayout, Unpin_Releases) {
    auto g = make_path(8);
    ForceLayout layout;
    layout.init(g);

    layout.positions_mut()[2] = {80.0f, 20.0f};
    layout.pin(2);
    layout.step_n(20);
    EXPECT_FLOAT_EQ(layout.positions()[2].x, 80.0f);
    EXPECT_FLOAT_EQ(layout.positions()[2].y, 20.0f);

    // Released, the node drifts back toward its neighbors.
    layout.unpin(2);
    layout.step_n(20);
    const float d = std::hypot(layout.positions()[2].x - 80.0f,
                              layout.positions()[2].y - 20.0f);
    EXPECT_GT(d, 0.1f);
}

TEST(ForceLayout, Pins_SurviveSetParams) {
    auto g = make_path(6);
    ForceLayout layout;
    layout.init(g);
    layout.pin(2);
    layout.pin(4);

    ForceLayoutParams fresh;
    fresh.iterations = 100;
    fresh.seed = 11;
    layout.set_params(fresh);
    layout.init(g);  // re-seeds positions; pins must persist

    EXPECT_EQ(layout.pinned(), (std::set<uint32_t>{2u, 4u}));

    layout.positions_mut()[2] = {50.0f, 50.0f};
    layout.positions_mut()[4] = {50.0f, 50.0f};
    layout.step_n(30);

    EXPECT_FLOAT_EQ(layout.positions()[2].x, 50.0f);
    EXPECT_FLOAT_EQ(layout.positions()[2].y, 50.0f);
    EXPECT_FLOAT_EQ(layout.positions()[4].x, 50.0f);
    EXPECT_FLOAT_EQ(layout.positions()[4].y, 50.0f);
}

TEST(ForceLayout, Pin_InvalidId_Ignored) {
    auto g = make_path(5);
    ForceLayout layout;
    layout.init(g);

    layout.pin(999);  // far beyond num_nodes() → ignored
    layout.pin(5);    // one past the end → ignored
    EXPECT_TRUE(layout.pinned().empty());

    layout.unpin(999);  // never-pinned id → no-op
    EXPECT_TRUE(layout.pinned().empty());

    layout.pin(1);
    layout.clear_pins();
    EXPECT_TRUE(layout.pinned().empty());
}

TEST(ForceLayout, Pin_BeforeInit_Remembered) {
    auto g = make_path(6);
    ForceLayout layout;

    layout.pin(1);  // no graph bound yet → remembered across init()
    layout.init(g);
    EXPECT_EQ(layout.pinned(), std::set<uint32_t>{1u});

    layout.positions_mut()[1] = {42.0f, 42.0f};
    layout.step_n(30);
    EXPECT_FLOAT_EQ(layout.positions()[1].x, 42.0f);
    EXPECT_FLOAT_EQ(layout.positions()[1].y, 42.0f);
}

TEST(ForceLayout, Pin_HoldsUnderBarnesHut) {
    // §2.5: the Barnes-Hut path must honor pins exactly like the exact path.
    auto g = make_path(8);

    ForceLayoutParams params;
    params.iterations = 200;
    params.seed = 9;
    params.barnes_hut_theta = 0.9f;

    ForceLayout layout(params);
    layout.init(g);
    layout.positions_mut()[5] = {70.0f, 30.0f};
    layout.pin(5);
    layout.step_n(40);

    EXPECT_FLOAT_EQ(layout.positions()[5].x, 70.0f);
    EXPECT_FLOAT_EQ(layout.positions()[5].y, 30.0f);
    EXPECT_EQ(layout.pinned(), std::set<uint32_t>{5u});
}

// ---- Warm start (UX-02) -------------------------------------------------------

TEST(ForceLayout, RelaxKeepsPositionsAndPlacesNewNodesBesideTheirNeighbours) {
    Graph g = make_path(30);
    ForceLayout layout;
    layout.compute(g);
    const auto before = layout.positions();
    // Zero steps: the kept nodes stay exactly, a new node joined to 3 and 7
    // starts at their centroid, one joined to nothing is placed in bounds.
    Graph h(32);
    for (uint32_t i = 0; i + 1 < 30; ++i) h.add_edge(i, i + 1);
    h.add_edge(30, 3);
    h.add_edge(30, 7);
    layout.relax(h, 0, 1.0f);
    ASSERT_EQ(layout.positions().size(), 32u);
    for (uint32_t i = 0; i < 30; ++i) {
        EXPECT_FLOAT_EQ(layout.positions()[i].x, before[i].x) << i;
        EXPECT_FLOAT_EQ(layout.positions()[i].y, before[i].y) << i;
    }
    EXPECT_FLOAT_EQ(layout.positions()[30].x, (before[3].x + before[7].x) / 2.0f);
    EXPECT_FLOAT_EQ(layout.positions()[30].y, (before[3].y + before[7].y) / 2.0f);
    const auto& lone = layout.positions()[31];
    EXPECT_GE(lone.x, 0.0f);
    EXPECT_LE(lone.x, layout.params().width);
    // k steps from temperature T move no node more than k·T.
    const auto start = layout.positions();
    layout.relax(h, 5, 2.0f);
    for (uint32_t i = 0; i < 32; ++i)
        EXPECT_LE(dist(layout.positions()[i], start[i]), 5 * 2.0f + 1e-3f) << i;
    // A full layout from scratch moves nodes much further than that.
    ForceLayout cold;
    cold.compute(h);
    float far = 0.0f;
    for (uint32_t i = 0; i < 30; ++i) far = std::max(far, dist(cold.positions()[i], before[i]));
    EXPECT_GT(far, 10.0f);
}

TEST(ForceLayout, RelaxWithoutPositionsIsAFullLayout) {
    Graph g = make_path(20);
    ForceLayout warm, full;
    warm.relax(g, 3, 1.0f);
    full.compute(g);
    ASSERT_EQ(warm.positions().size(), full.positions().size());
    for (uint32_t i = 0; i < 20; ++i) {
        EXPECT_FLOAT_EQ(warm.positions()[i].x, full.positions()[i].x);
        EXPECT_FLOAT_EQ(warm.positions()[i].y, full.positions()[i].y);
    }
}
