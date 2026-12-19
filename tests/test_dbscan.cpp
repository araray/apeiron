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
    for (std::size_t i = 0; i < 4; ++i) {
        EXPECT_EQ(result.labels[i], result.labels[0]);
    }
    for (std::size_t i = 4; i < 8; ++i) {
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

// Spec Part 13: graph mode is deterministic and order-free; a border point
// reached from two clusters' cores joins the smallest key and reports the
// other; a chain of non-core points never joins two dense groups.
namespace {
apeiron::core::Graph two_triangles_and_a_bridge() {
    // Triangles {0,1,2} and {4,5,6}; 3 touches 2 and 4 (a border of both);
    // 7-8-9 is a sparse chain from 6 to 0 through non-core points.
    apeiron::core::Graph g(10);
    for (auto [u, v] : std::vector<std::pair<uint32_t, uint32_t>>{
             {0, 1}, {1, 2}, {0, 2}, {4, 5}, {5, 6}, {4, 6}, {2, 3}, {3, 4}, {6, 7}, {7, 8}, {8, 9}, {9, 0}})
        g.add_edge(u, v, 1.0f, 1.0f, apeiron::core::EdgeType::Original);
    return g;
}
}  // namespace

TEST(DBSCANSubsetTest, BorderPointsJoinTheSmallestCoreKeyAndReportTheOther) {
    const auto g = two_triangles_and_a_bridge();
    std::vector<uint32_t> all(10);
    std::iota(all.begin(), all.end(), 0u);
    // min_points 4: cores 0 (1,2,9), 2 (0,1,3), 4 (3,5,6) and 6 (4,5,7);
    // 1, 3, 5, 7, 8 and 9 have two neighbors.
    DBSCAN strict({.epsilon = 0.5f, .min_points = 4});
    const auto s = strict.cluster_graph_subset(g, all);
    ASSERT_EQ(s.num_clusters, 2u) << "0-2 and 4-6 are core pairs; 3 is a border, not a bridge";
    EXPECT_EQ(s.labels[0], 0);
    EXPECT_EQ(s.labels[2], 0);
    EXPECT_EQ(s.labels[4], 1);
    EXPECT_EQ(s.labels[6], 1);
    EXPECT_EQ(s.labels[3], 0) << "reached from cores 2 (key 0) and 4 (key 4): the smallest key";
    ASSERT_EQ(s.border_alternatives.size(), 1u);
    EXPECT_EQ(s.border_alternatives[0].index, 3u);
    EXPECT_EQ(s.border_alternatives[0].alternatives, (std::vector<int32_t>{1}));
    EXPECT_EQ(s.labels[8], -1) << "the chain's middle is reached by no core";
    EXPECT_EQ(s.labels[7], 1);
    EXPECT_EQ(s.labels[9], 0);

    // Reordering the subset changes nothing, by node.
    std::vector<uint32_t> rev(all.rbegin(), all.rend());
    const auto t = strict.cluster_graph_subset(g, rev);
    for (uint32_t i = 0; i < 10; ++i) EXPECT_EQ(t.labels[9 - i], s.labels[i]) << "node " << i;
    ASSERT_EQ(t.border_alternatives.size(), 1u);
    EXPECT_EQ(t.border_alternatives[0].index, 6u) << "node 3 at position 6";
}

TEST(DBSCANSubsetTest, ItselfCountsOnceAndParallelRelationsOnce) {
    apeiron::core::Graph g(3);
    g.add_edge(0, 1, 1.0f, 1.0f, apeiron::core::EdgeType::Original);
    g.add_edge(0, 1, 1.0f, 1.0f, apeiron::core::EdgeType::HNSW);  // parallel
    g.add_directed_edge(0, 0, 1.0f, 1.0f, apeiron::core::EdgeType::Manual);  // loop
    g.add_edge(1, 2, 0.1f, 1.0f, apeiron::core::EdgeType::Original);  // below min_affinity
    DBSCAN dbscan({.epsilon = 0.5f, .min_points = 3});
    std::vector<uint32_t> all{0, 1, 2};
    const auto r = dbscan.cluster_graph_subset(g, all);
    EXPECT_EQ(r.num_clusters, 0u) << "0 has itself and 1: two, whatever the loop and the parallel arc";
    EXPECT_EQ(r.noise_count, 3u);
    DBSCAN two({.epsilon = 0.5f, .min_points = 2});
    const auto q = two.cluster_graph_subset(g, all);
    EXPECT_EQ(q.num_clusters, 1u);
    EXPECT_EQ(q.labels[2], -1) << "a weak relation is no neighbor";
}

TEST(DBSCANSubsetTest, ClusterKeysAreTheSmallestCoreWhateverTheOrder) {
    // Two 4-cliques whose rows interleave: A = {0,5,6,7}, B = {1,2,3,4}.
    apeiron::core::Graph g(8);
    const auto clique = [&](std::vector<uint32_t> c) {
        for (std::size_t i = 0; i < c.size(); ++i)
            for (std::size_t j = i + 1; j < c.size(); ++j) g.add_edge(c[i], c[j], 1.0f, 1.0f, apeiron::core::EdgeType::Original);
    };
    clique({0, 5, 6, 7});
    clique({1, 2, 3, 4});
    DBSCAN dbscan({.epsilon = 0.5f, .min_points = 4});
    // B's first core in this order (1) comes before A's (7), but A holds 0.
    std::vector<uint32_t> order{7, 6, 5, 1, 2, 3, 4, 0};
    const auto r = dbscan.cluster_graph_subset(g, order);
    ASSERT_EQ(r.num_clusters, 2u);
    EXPECT_EQ(r.labels[7], 0) << "node 0 keys cluster 0";
    EXPECT_EQ(r.labels[0], 0);
    EXPECT_EQ(r.labels[3], 1) << "node 1 keys cluster 1";
}

TEST(DBSCANSubsetTest, PointModeUsesDistanceAndListsUnmeasuredNodes) {
    // 1-d points: dense groups at 0 and 5, a lone point at 2.5 between
    // them (within reach of neither), a border at 0.75 exactly 0.5 from the
    // core at 0.25 (values exact in binary), node 7 has no vector.
    const std::vector<float> x{0.0f, 0.125f, 0.25f, 5.0f, 5.25f, 5.5f, 2.5f, 0.0f, 0.75f};
    const auto vec = [&](uint32_t n) -> const float* { return n == 7 ? nullptr : &x[n]; };
    DBSCAN dbscan({.epsilon = 0.5f, .min_points = 3});
    std::vector<uint32_t> all{8, 7, 6, 5, 4, 3, 2, 1, 0};  // any order
    std::vector<uint32_t> unmeasured;
    const auto r = dbscan.cluster_points_subset(all, vec, 1, &unmeasured);
    ASSERT_EQ(r.num_clusters, 2u);
    const auto label = [&](uint32_t node) { return r.labels[8 - node]; };
    EXPECT_EQ(label(0), 0);
    EXPECT_EQ(label(1), 0);
    EXPECT_EQ(label(2), 0);
    EXPECT_EQ(label(3), 1);
    EXPECT_EQ(label(5), 1);
    EXPECT_EQ(label(6), -1) << "2.5 is 2.25 from 0.25 and 2.5 from 5";
    EXPECT_EQ(label(8), 0) << "the distance bound is inclusive";
    EXPECT_EQ(label(7), -1);
    EXPECT_EQ(unmeasured, (std::vector<uint32_t>{1u})) << "input index of node 7";
    EXPECT_EQ(r.noise_count, 2u) << "the lone point and the unmeasured one";
    // Without a dimension nothing is measured.
    std::vector<uint32_t> none;
    const auto z = dbscan.cluster_points_subset(all, vec, 0, &none);
    EXPECT_EQ(z.num_clusters, 0u);
    EXPECT_EQ(none.size(), all.size());
}
