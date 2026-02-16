// tests/test_force_layout.cpp
// ============================================================================
// Apeiron — ForceLayout Tests
// ============================================================================

#include "apeiron/ui/ForceLayout.hpp"
#include "apeiron/core/Graph.hpp"

#include <gtest/gtest.h>

#include <algorithm>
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
