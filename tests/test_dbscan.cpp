// tests/test_dbscan.cpp
// ============================================================================
// Apeiron — DBSCAN Test Suite
// ============================================================================
//
// Tests for the DBSCAN density-based clustering algorithm across all
// three operational modes: graph-based, point-based, and generic.
//
// ============================================================================

#include "apeiron/systems/DBSCAN.hpp"
#include "apeiron/core/Graph.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <numeric>
#include <set>
#include <queue>
#include <unordered_set>
#include <vector>

using namespace apeiron::systems;
using namespace apeiron::core;

// ============================================================================
// Helper: graph builders
// ============================================================================

namespace {

/// Create a path graph: 0 — 1 — 2 — ... — (n-1)
Graph make_path(uint32_t n) {
    Graph g(n);
    for (uint32_t i = 0; i + 1 < n; ++i) {
        g.add_edge(i, i + 1);
    }
    return g;
}

/// Create a complete graph on n nodes.
Graph make_complete(uint32_t n) {
    Graph g(n);
    for (uint32_t i = 0; i < n; ++i) {
        for (uint32_t j = i + 1; j < n; ++j) {
            g.add_edge(i, j);
        }
    }
    return g;
}

/// Create two disconnected complete graphs (cliques).
/// Nodes [0, size_a) form one clique, [size_a, size_a + size_b) form another.
Graph make_two_cliques(uint32_t size_a, uint32_t size_b) {
    Graph g(size_a + size_b);
    for (uint32_t i = 0; i < size_a; ++i) {
        for (uint32_t j = i + 1; j < size_a; ++j) {
            g.add_edge(i, j);
        }
    }
    for (uint32_t i = size_a; i < size_a + size_b; ++i) {
        for (uint32_t j = i + 1; j < size_a + size_b; ++j) {
            g.add_edge(i, j);
        }
    }
    return g;
}

/// Create a star graph: center node 0 connected to all others.
Graph make_star(uint32_t n) {
    Graph g(n);
    for (uint32_t i = 1; i < n; ++i) {
        g.add_edge(0, i);
    }
    return g;
}

/// Count distinct non-noise labels.
uint32_t count_clusters(const DBSCANResult& r) {
    std::set<int32_t> unique;
    for (auto l : r.labels) {
        if (l >= 0) unique.insert(l);
    }
    return static_cast<uint32_t>(unique.size());
}

/// Check that all nodes with the same label form a connected subgraph.
bool clusters_are_connected(const Graph& g, const DBSCANResult& r) {
    std::unordered_map<int32_t, std::vector<uint32_t>> cluster_nodes;
    for (uint32_t i = 0; i < r.labels.size(); ++i) {
        if (r.labels[i] >= 0) {
            cluster_nodes[r.labels[i]].push_back(i);
        }
    }

    for (const auto& [label, nodes] : cluster_nodes) {
        if (nodes.size() <= 1) continue;

        // BFS from first node; verify all cluster members are reachable
        std::unordered_set<uint32_t> cluster_set(nodes.begin(), nodes.end());
        std::unordered_set<uint32_t> visited;
        std::queue<uint32_t> q;
        q.push(nodes[0]);
        visited.insert(nodes[0]);

        while (!q.empty()) {
            uint32_t u = q.front();
            q.pop();
            auto nbrs = g.neighbors(u);
            for (const auto& e : nbrs) {
                if (cluster_set.count(e.target) > 0 && visited.count(e.target) == 0) {
                    visited.insert(e.target);
                    q.push(e.target);
                }
            }
        }

        if (visited.size() != nodes.size()) return false;
    }
    return true;
}

} // anonymous namespace

// ============================================================================
// Graph-based DBSCAN tests
// ============================================================================

TEST(DBSCANGraphTest, EmptyGraph) {
    Graph g(0);
    DBSCAN dbscan({.epsilon = 0.0f, .min_points = 2});
    auto result = dbscan.cluster_graph(g);

    EXPECT_TRUE(result.labels.empty());
    EXPECT_EQ(result.num_clusters, 0u);
    EXPECT_EQ(result.noise_count, 0u);
}

TEST(DBSCANGraphTest, SingleNode) {
    Graph g(1);
    DBSCAN dbscan({.epsilon = 0.0f, .min_points = 2});
    auto result = dbscan.cluster_graph(g);

    ASSERT_EQ(result.labels.size(), 1u);
    // Single node with min_points=2: must be noise (only has itself)
    EXPECT_EQ(result.labels[0], -1);
    EXPECT_EQ(result.num_clusters, 0u);
    EXPECT_EQ(result.noise_count, 1u);
}

TEST(DBSCANGraphTest, SingleNodeMinPoints1) {
    Graph g(1);
    DBSCAN dbscan({.epsilon = 0.0f, .min_points = 1});
    auto result = dbscan.cluster_graph(g);

    ASSERT_EQ(result.labels.size(), 1u);
    // With min_points=1, even a single node forms its own cluster
    EXPECT_EQ(result.labels[0], 0);
    EXPECT_EQ(result.num_clusters, 1u);
    EXPECT_EQ(result.noise_count, 0u);
}

TEST(DBSCANGraphTest, TwoConnectedNodes) {
    Graph g(2);
    g.add_edge(0, 1);
    DBSCAN dbscan({.epsilon = 0.0f, .min_points = 2});
    auto result = dbscan.cluster_graph(g);

    ASSERT_EQ(result.labels.size(), 2u);
    // Both have degree 1 + self = 2 neighbors → both are core points
    EXPECT_EQ(result.labels[0], result.labels[1]);
    EXPECT_GE(result.labels[0], 0);
    EXPECT_EQ(result.num_clusters, 1u);
    EXPECT_EQ(result.noise_count, 0u);
}

TEST(DBSCANGraphTest, TwoDisconnectedNodes) {
    Graph g(2);
    // No edges
    DBSCAN dbscan({.epsilon = 0.0f, .min_points = 2});
    auto result = dbscan.cluster_graph(g);

    ASSERT_EQ(result.labels.size(), 2u);
    // Both are noise (each has only 1 neighbor = self)
    EXPECT_EQ(result.labels[0], -1);
    EXPECT_EQ(result.labels[1], -1);
    EXPECT_EQ(result.num_clusters, 0u);
    EXPECT_EQ(result.noise_count, 2u);
}

TEST(DBSCANGraphTest, PathGraphMinPoints2) {
    auto g = make_path(5);
    DBSCAN dbscan({.epsilon = 0.0f, .min_points = 2});
    auto result = dbscan.cluster_graph(g);

    ASSERT_EQ(result.labels.size(), 5u);
    // Path: 0-1-2-3-4
    // Degrees: 0→1, 1→2, 2→2, 3→2, 4→1
    // With self: 0→2, 1→3, 2→3, 3→3, 4→2
    // All >= 2 → all are core points → single cluster
    EXPECT_EQ(result.num_clusters, 1u);
    for (auto l : result.labels) {
        EXPECT_EQ(l, 0);
    }
}

TEST(DBSCANGraphTest, PathGraphMinPoints3) {
    auto g = make_path(5);
    DBSCAN dbscan({.epsilon = 0.0f, .min_points = 3});
    auto result = dbscan.cluster_graph(g);

    ASSERT_EQ(result.labels.size(), 5u);
    // Degrees + self: 0→2, 1→3, 2→3, 3→3, 4→2
    // Core points: 1, 2, 3 (neighbor count >= 3)
    // Endpoints 0 and 4 have 2 neighbors (< min_points=3)
    // But 0 is reachable from core point 1, and 4 from core point 3
    // So they get absorbed into the cluster as border points
    EXPECT_EQ(result.num_clusters, 1u);

    // All should be in the same cluster (endpoints are border points)
    int32_t cluster_label = -2;
    for (auto l : result.labels) {
        if (l >= 0) {
            if (cluster_label == -2) cluster_label = l;
            EXPECT_EQ(l, cluster_label);
        }
    }
}

TEST(DBSCANGraphTest, CompleteGraphK4) {
    auto g = make_complete(4);
    DBSCAN dbscan({.epsilon = 0.0f, .min_points = 3});
    auto result = dbscan.cluster_graph(g);

    ASSERT_EQ(result.labels.size(), 4u);
    // Each node has degree 3 + self = 4 >= 3 → all core points
    EXPECT_EQ(result.num_clusters, 1u);
    EXPECT_EQ(result.noise_count, 0u);
}

TEST(DBSCANGraphTest, TwoDisconnectedCliques) {
    auto g = make_two_cliques(4, 4);
    DBSCAN dbscan({.epsilon = 0.0f, .min_points = 2});
    auto result = dbscan.cluster_graph(g);

    ASSERT_EQ(result.labels.size(), 8u);
    EXPECT_EQ(result.num_clusters, 2u);

    // First clique: nodes 0-3 should have same label
    int32_t label_a = result.labels[0];
    EXPECT_GE(label_a, 0);
    for (uint32_t i = 0; i < 4; ++i) {
        EXPECT_EQ(result.labels[i], label_a);
    }

    // Second clique: nodes 4-7 should have same (different) label
    int32_t label_b = result.labels[4];
    EXPECT_GE(label_b, 0);
    EXPECT_NE(label_a, label_b);
    for (uint32_t i = 4; i < 8; ++i) {
        EXPECT_EQ(result.labels[i], label_b);
    }
}

TEST(DBSCANGraphTest, TwoCliquesWithBridge) {
    auto g = make_two_cliques(4, 4);
    // Add a bridge between the cliques
    g.add_edge(3, 4);

    DBSCAN dbscan({.epsilon = 0.0f, .min_points = 2});
    auto result = dbscan.cluster_graph(g);

    ASSERT_EQ(result.labels.size(), 8u);
    // With bridge, all nodes should be reachable → single cluster
    EXPECT_EQ(result.num_clusters, 1u);
    EXPECT_EQ(result.noise_count, 0u);
}

TEST(DBSCANGraphTest, StarGraphMinPoints3) {
    auto g = make_star(6); // center 0, leaves 1-5
    DBSCAN dbscan({.epsilon = 0.0f, .min_points = 3});
    auto result = dbscan.cluster_graph(g);

    ASSERT_EQ(result.labels.size(), 6u);
    // Center (0): degree 5, +self = 6 → core point
    // Leaves (1-5): degree 1, +self = 2 → NOT core points (< 3)
    // But leaves are reachable from center → they become border points
    EXPECT_EQ(result.num_clusters, 1u);
}

TEST(DBSCANGraphTest, IsolatedNodesAreNoise) {
    Graph g(5);
    // Add edge only between 0 and 1
    g.add_edge(0, 1);
    // Nodes 2, 3, 4 are isolated

    DBSCAN dbscan({.epsilon = 0.0f, .min_points = 2});
    auto result = dbscan.cluster_graph(g);

    ASSERT_EQ(result.labels.size(), 5u);
    EXPECT_GE(result.labels[0], 0); // In a cluster
    EXPECT_EQ(result.labels[0], result.labels[1]); // Same cluster
    EXPECT_EQ(result.labels[2], -1); // Noise
    EXPECT_EQ(result.labels[3], -1);
    EXPECT_EQ(result.labels[4], -1);
    EXPECT_EQ(result.noise_count, 3u);
    EXPECT_EQ(result.num_clusters, 1u);
}

TEST(DBSCANGraphTest, WeightThresholdFiltering) {
    Graph g(4);
    g.add_edge(0, 1, 1.0f);  // weight 1.0 — above threshold
    g.add_edge(1, 2, 0.1f);  // weight 0.1 — below threshold
    g.add_edge(2, 3, 1.0f);  // weight 1.0 — above threshold

    // epsilon = 0.5 means only edges with weight >= 0.5 are neighbors
    DBSCAN dbscan({.epsilon = 0.5f, .min_points = 2});
    auto result = dbscan.cluster_graph(g);

    ASSERT_EQ(result.labels.size(), 4u);
    // Edge 1-2 is below threshold → effectively disconnected
    // Cluster {0,1} and cluster {2,3} should be separate
    EXPECT_EQ(result.num_clusters, 2u);
    EXPECT_EQ(result.labels[0], result.labels[1]);
    EXPECT_EQ(result.labels[2], result.labels[3]);
    EXPECT_NE(result.labels[0], result.labels[2]);
}

TEST(DBSCANGraphTest, ClustersAreConnected) {
    auto g = make_two_cliques(5, 5);
    DBSCAN dbscan({.epsilon = 0.0f, .min_points = 2});
    auto result = dbscan.cluster_graph(g);

    EXPECT_TRUE(clusters_are_connected(g, result));
}

TEST(DBSCANGraphTest, ResultCountsConsistent) {
    auto g = make_two_cliques(4, 3);
    DBSCAN dbscan({.epsilon = 0.0f, .min_points = 2});
    auto result = dbscan.cluster_graph(g);

    uint32_t n = g.num_nodes();
    ASSERT_EQ(result.labels.size(), n);

    // num_clusters + noise should account for all nodes
    uint32_t clustered = 0;
    for (auto l : result.labels) {
        if (l >= 0) ++clustered;
    }
    EXPECT_EQ(clustered + result.noise_count, n);
    EXPECT_EQ(count_clusters(result), result.num_clusters);
}

// ============================================================================
// Graph subset DBSCAN tests
// ============================================================================

TEST(DBSCANSubsetTest, EmptySubset) {
    Graph g(5);
    g.add_edge(0, 1);
    DBSCAN dbscan({.epsilon = 0.0f, .min_points = 2});

    std::vector<uint32_t> subset;
    auto result = dbscan.cluster_graph_subset(g, subset);

    EXPECT_TRUE(result.labels.empty());
    EXPECT_EQ(result.num_clusters, 0u);
}

TEST(DBSCANSubsetTest, SubsetOfOneClique) {
    auto g = make_two_cliques(5, 5);
    DBSCAN dbscan({.epsilon = 0.0f, .min_points = 2});

    // Select only the first clique
    std::vector<uint32_t> subset = {0, 1, 2, 3, 4};
    auto result = dbscan.cluster_graph_subset(g, subset);

    ASSERT_EQ(result.labels.size(), 5u);
    EXPECT_EQ(result.num_clusters, 1u);
    EXPECT_EQ(result.noise_count, 0u);
}

TEST(DBSCANSubsetTest, SubsetSpanningBothCliques) {
    auto g = make_two_cliques(5, 5);
    DBSCAN dbscan({.epsilon = 0.0f, .min_points = 2});

    // Select nodes from both cliques but they're not connected
    std::vector<uint32_t> subset = {0, 1, 2, 5, 6, 7};
    auto result = dbscan.cluster_graph_subset(g, subset);

    ASSERT_EQ(result.labels.size(), 6u);
    // Should find 2 clusters (one per clique subset)
    EXPECT_EQ(result.num_clusters, 2u);
}

TEST(DBSCANSubsetTest, SingleNodeSubset) {
    auto g = make_complete(5);
    DBSCAN dbscan({.epsilon = 0.0f, .min_points = 2});

    std::vector<uint32_t> subset = {2};
    auto result = dbscan.cluster_graph_subset(g, subset);

    ASSERT_EQ(result.labels.size(), 1u);
    // Single node can't satisfy min_points=2
    EXPECT_EQ(result.labels[0], -1);
    EXPECT_EQ(result.noise_count, 1u);
}

// ============================================================================
// Point-based DBSCAN tests
// ============================================================================

TEST(DBSCANPointTest, EmptyPointSet) {
    DBSCAN dbscan({.epsilon = 0.5f, .min_points = 2});
    std::vector<std::vector<float>> points;
    auto result = dbscan.cluster_points(points);

    EXPECT_TRUE(result.labels.empty());
    EXPECT_EQ(result.num_clusters, 0u);
}

TEST(DBSCANPointTest, SinglePoint) {
    DBSCAN dbscan({.epsilon = 1.0f, .min_points = 2});
    std::vector<std::vector<float>> points = {{1.0f, 2.0f}};
    auto result = dbscan.cluster_points(points);

    ASSERT_EQ(result.labels.size(), 1u);
    EXPECT_EQ(result.labels[0], -1); // noise
}

TEST(DBSCANPointTest, TwoCloseClusters2D) {
    DBSCAN dbscan({.epsilon = 1.5f, .min_points = 2});

    // Cluster A around (0, 0)
    // Cluster B around (10, 10)
    std::vector<std::vector<float>> points = {
        {0.0f, 0.0f}, {0.5f, 0.0f}, {0.0f, 0.5f}, {0.5f, 0.5f},
        {10.0f, 10.0f}, {10.5f, 10.0f}, {10.0f, 10.5f}, {10.5f, 10.5f},
    };

    auto result = dbscan.cluster_points(points);

    ASSERT_EQ(result.labels.size(), 8u);
    EXPECT_EQ(result.num_clusters, 2u);

    // First 4 points in one cluster, last 4 in another
    for (int i = 0; i < 4; ++i) {
        EXPECT_EQ(result.labels[i], result.labels[0]);
    }
    for (int i = 4; i < 8; ++i) {
        EXPECT_EQ(result.labels[i], result.labels[4]);
    }
    EXPECT_NE(result.labels[0], result.labels[4]);
}

TEST(DBSCANPointTest, NoisePoint) {
    DBSCAN dbscan({.epsilon = 1.0f, .min_points = 3});

    // Cluster of 4 near origin, one outlier at (100, 100)
    std::vector<std::vector<float>> points = {
        {0.0f, 0.0f}, {0.3f, 0.3f}, {0.5f, 0.0f}, {0.0f, 0.5f},
        {100.0f, 100.0f},
    };

    auto result = dbscan.cluster_points(points);

    ASSERT_EQ(result.labels.size(), 5u);
    // Outlier should be noise
    EXPECT_EQ(result.labels[4], -1);
    EXPECT_GE(result.labels[0], 0);
    EXPECT_EQ(result.noise_count, 1u);
}

TEST(DBSCANPointTest, ConsistentDimensionality) {
    DBSCAN dbscan({.epsilon = 1.0f, .min_points = 2});

    std::vector<std::vector<float>> points = {
        {1.0f, 2.0f},
        {1.0f, 2.0f, 3.0f}, // Different dimension!
    };

    EXPECT_THROW(dbscan.cluster_points(points), std::invalid_argument);
}

TEST(DBSCANPointTest, AllSamePoint) {
    DBSCAN dbscan({.epsilon = 0.1f, .min_points = 2});

    std::vector<std::vector<float>> points = {
        {1.0f, 1.0f}, {1.0f, 1.0f}, {1.0f, 1.0f}, {1.0f, 1.0f},
    };

    auto result = dbscan.cluster_points(points);

    ASSERT_EQ(result.labels.size(), 4u);
    // All identical → distance = 0 → all in one cluster
    EXPECT_EQ(result.num_clusters, 1u);
    EXPECT_EQ(result.noise_count, 0u);
}

TEST(DBSCANPointTest, HighDimensional) {
    DBSCAN dbscan({.epsilon = 2.0f, .min_points = 2});

    // Two clusters in 128-D space
    std::vector<std::vector<float>> points;
    for (int i = 0; i < 5; ++i) {
        std::vector<float> p(128, 0.0f);
        p[0] = static_cast<float>(i) * 0.1f; // Near origin
        points.push_back(p);
    }
    for (int i = 0; i < 5; ++i) {
        std::vector<float> p(128, 0.0f);
        p[0] = 100.0f + static_cast<float>(i) * 0.1f; // Far away
        points.push_back(p);
    }

    auto result = dbscan.cluster_points(points);

    ASSERT_EQ(result.labels.size(), 10u);
    EXPECT_EQ(result.num_clusters, 2u);
}

// ============================================================================
// Generic distance function tests
// ============================================================================

TEST(DBSCANGenericTest, CustomDistanceFunction) {
    // Cluster items 0-4 "close" to each other, 5-9 "close" to each other
    DBSCAN dbscan({.epsilon = 1.0f, .min_points = 3});

    auto dist = [](uint32_t i, uint32_t j) -> float {
        // Items in the same group (0-4 vs 5-9) have distance 0.5
        // Items in different groups have distance 10.0
        bool same_group = (i < 5 && j < 5) || (i >= 5 && j >= 5);
        return same_group ? 0.5f : 10.0f;
    };

    auto result = dbscan.cluster_generic(10, dist);

    ASSERT_EQ(result.labels.size(), 10u);
    EXPECT_EQ(result.num_clusters, 2u);
}

TEST(DBSCANGenericTest, ZeroItems) {
    DBSCAN dbscan({.epsilon = 1.0f, .min_points = 2});
    auto result = dbscan.cluster_generic(0, [](uint32_t, uint32_t) { return 0.0f; });
    EXPECT_TRUE(result.labels.empty());
}

// ============================================================================
// Configuration tests
// ============================================================================

TEST(DBSCANConfigTest, DefaultConfig) {
    DBSCAN dbscan;
    EXPECT_FLOAT_EQ(dbscan.config().epsilon, 0.5f);
    EXPECT_EQ(dbscan.config().min_points, 5u);
}

TEST(DBSCANConfigTest, CustomConfig) {
    DBSCAN dbscan({.epsilon = 2.5f, .min_points = 10});
    EXPECT_FLOAT_EQ(dbscan.config().epsilon, 2.5f);
    EXPECT_EQ(dbscan.config().min_points, 10u);
}
