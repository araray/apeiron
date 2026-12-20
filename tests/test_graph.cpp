// tests/test_graph.cpp
// ============================================================================
// Apeiron — Graph Tests
// ============================================================================

#include "apeiron/core/Graph.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <random>
#include <set>
#include <vector>

using namespace apeiron::core;

// ---- Node management --------------------------------------------------------

TEST(GraphTest, EmptyGraph) {
    Graph g;
    EXPECT_EQ(g.num_nodes(), 0u);
    EXPECT_EQ(g.num_edges(), 0u);
}

TEST(GraphTest, ConstructWithNodes) {
    Graph g(10);
    EXPECT_EQ(g.num_nodes(), 10u);
    EXPECT_EQ(g.num_edges(), 0u);
}

TEST(GraphTest, AddNode) {
    Graph g;
    uint32_t id0 = g.add_node();
    uint32_t id1 = g.add_node();
    EXPECT_EQ(id0, 0u);
    EXPECT_EQ(id1, 1u);
    EXPECT_EQ(g.num_nodes(), 2u);
}

TEST(GraphTest, EnsureNodes) {
    Graph g(5);
    g.ensure_nodes(10);
    EXPECT_EQ(g.num_nodes(), 10u);
    g.ensure_nodes(3); // Should be a no-op
    EXPECT_EQ(g.num_nodes(), 10u);
}

// ---- Edge management --------------------------------------------------------

TEST(GraphTest, AddUndirectedEdge) {
    Graph g(4);
    g.add_edge(0, 1, 0.8f, 1.0f, EdgeType::Original);

    EXPECT_TRUE(g.has_edge(0, 1));
    EXPECT_TRUE(g.has_edge(1, 0));
    // Two directed half-edges for one undirected edge
    EXPECT_EQ(g.num_edges(), 2u);
    EXPECT_EQ(g.degree(0), 1u);
    EXPECT_EQ(g.degree(1), 1u);
}

TEST(GraphTest, AddDirectedEdge) {
    Graph g(4);
    g.add_directed_edge(0, 1, 0.8f);

    EXPECT_TRUE(g.has_edge(0, 1));
    EXPECT_FALSE(g.has_edge(1, 0));
    EXPECT_EQ(g.num_edges(), 1u);
}

TEST(GraphTest, SelfLoop) {
    Graph g(3);
    g.add_edge(0, 0, 1.0f);
    // Self-loop: only one directed edge (not doubled)
    EXPECT_EQ(g.num_edges(), 1u);
    EXPECT_TRUE(g.has_edge(0, 0));
}

TEST(GraphTest, AnotherTypeOnAPairCoexistsUnderPrecedence) {
    Graph g(3);
    g.add_edge(0, 1, 0.5f, 1.0f, EdgeType::Original);
    EXPECT_TRUE(g.add_edge(0, 1, 0.9f, 0.5f, EdgeType::Hallucinated));

    // GRA-01: the lower-precedence proposal is kept, not written over the
    // declared relation; the visible view still has one arc per direction.
    EXPECT_EQ(g.num_edges(), 2u);
    EXPECT_EQ(g.num_suppressed(), 2u);
    auto nbrs = g.neighbors(0);
    ASSERT_EQ(nbrs.size(), 1u);
    EXPECT_FLOAT_EQ(nbrs[0].weight, 0.5f);
    EXPECT_EQ(nbrs[0].type, EdgeType::Original);
    ASSERT_EQ(g.suppressed(0, 1).size(), 1u);
    EXPECT_EQ(g.suppressed(0, 1)[0].type, EdgeType::Hallucinated);
    EXPECT_FLOAT_EQ(g.suppressed(0, 1)[0].weight, 0.9f);
}

TEST(GraphTest, OutOfRangeThrows) {
    Graph g(3);
    EXPECT_THROW(g.add_edge(0, 5, 1.0f), std::out_of_range);
    EXPECT_THROW(g.add_directed_edge(5, 0, 1.0f), std::out_of_range);
}

TEST(GraphTest, HasEdgeOutOfRange) {
    Graph g(3);
    EXPECT_FALSE(g.has_edge(5, 0));
    EXPECT_FALSE(g.has_edge(0, 5));
}

TEST(GraphTest, RemoveDirectedEdge) {
    Graph g(3);
    g.add_directed_edge(0, 1);
    g.add_directed_edge(0, 2);
    EXPECT_EQ(g.num_edges(), 2u);

    EXPECT_TRUE(g.remove_directed_edge(0, 1));
    EXPECT_EQ(g.num_edges(), 1u);
    EXPECT_FALSE(g.has_edge(0, 1));
    EXPECT_TRUE(g.has_edge(0, 2));

    // Remove non-existent
    EXPECT_FALSE(g.remove_directed_edge(0, 1));
}

TEST(GraphTest, RemoveUndirectedEdge) {
    Graph g(3);
    g.add_edge(0, 1);
    EXPECT_EQ(g.num_edges(), 2u);

    EXPECT_TRUE(g.remove_edge(0, 1));
    EXPECT_EQ(g.num_edges(), 0u);
    EXPECT_FALSE(g.has_edge(0, 1));
    EXPECT_FALSE(g.has_edge(1, 0));
}

// ---- Neighbor access --------------------------------------------------------

TEST(GraphTest, NeighborMetadata) {
    Graph g(3);
    g.add_edge(0, 1, 0.75f, 2.0f, EdgeType::HNSW, 1.5f);

    auto nbrs = g.neighbors(0);
    ASSERT_EQ(nbrs.size(), 1u);
    EXPECT_EQ(nbrs[0].target, 1u);
    EXPECT_FLOAT_EQ(nbrs[0].weight, 0.75f);
    EXPECT_FLOAT_EQ(nbrs[0].conductivity, 1.5f);
    EXPECT_FLOAT_EQ(nbrs[0].length, 2.0f);
    EXPECT_EQ(nbrs[0].type, EdgeType::HNSW);
}

TEST(GraphTest, NeighborsMut) {
    Graph g(3);
    g.add_edge(0, 1, 1.0f, 1.0f, EdgeType::Original, 1.0f);

    auto nbrs = g.neighbors_mut(0);
    nbrs[0].conductivity = 5.0f;

    EXPECT_FLOAT_EQ(g.neighbors(0)[0].conductivity, 5.0f);
}

TEST(GraphTest, DegreeEmpty) {
    Graph g(3);
    EXPECT_EQ(g.degree(0), 0u);
    EXPECT_EQ(g.degree(99), 0u); // Out of range returns 0
}

TEST(GraphTest, NeighborsOutOfRangeThrows) {
    Graph g(3);
    EXPECT_THROW((void)g.neighbors(5), std::out_of_range);
    EXPECT_THROW((void)g.neighbors_mut(5), std::out_of_range);
}

// ---- Bulk iteration ---------------------------------------------------------

TEST(GraphTest, ForEachEdge) {
    Graph g(4);
    g.add_edge(0, 1);
    g.add_edge(1, 2);
    g.add_edge(2, 3);

    std::size_t count = 0;
    g.for_each_edge([&](uint32_t /*src*/, const HalfEdge& /*e*/) {
        ++count;
    });
    EXPECT_EQ(count, 6u); // 3 undirected = 6 directed half-edges
}

TEST(GraphTest, ForEachEdgeMut) {
    Graph g(3);
    g.add_edge(0, 1, 1.0f, 1.0f, EdgeType::Original, 1.0f);
    g.add_edge(1, 2, 1.0f, 1.0f, EdgeType::Original, 1.0f);

    // Double all conductivities
    g.for_each_edge_mut([](uint32_t /*src*/, HalfEdge& e) {
        e.conductivity *= 2.0f;
    });

    EXPECT_FLOAT_EQ(g.neighbors(0)[0].conductivity, 2.0f);
    EXPECT_FLOAT_EQ(g.neighbors(1)[0].conductivity, 2.0f);
}

// ---- Common neighbors -------------------------------------------------------

TEST(GraphTest, CommonNeighbors_None) {
    Graph g(4);
    g.add_edge(0, 1);
    g.add_edge(2, 3);

    auto cn = g.common_neighbors(0, 2);
    EXPECT_TRUE(cn.empty());
}

TEST(GraphTest, CommonNeighbors_One) {
    // 0--1--2
    Graph g(3);
    g.add_edge(0, 1);
    g.add_edge(1, 2);

    // 0 and 2 share neighbor 1
    auto cn = g.common_neighbors(0, 2);
    ASSERT_EQ(cn.size(), 1u);
    EXPECT_EQ(cn[0], 1u);
}

TEST(GraphTest, CommonNeighbors_Multiple) {
    // Triangle: 0-1, 0-2, 1-2, plus 0-3, 1-3
    Graph g(4);
    g.add_edge(0, 1);
    g.add_edge(0, 2);
    g.add_edge(0, 3);
    g.add_edge(1, 2);
    g.add_edge(1, 3);

    // Common neighbors of 0 and 1: {2, 3}
    auto cn = g.common_neighbors(0, 1);
    std::set<uint32_t> cn_set(cn.begin(), cn.end());
    EXPECT_EQ(cn_set.size(), 2u);
    EXPECT_TRUE(cn_set.count(2));
    EXPECT_TRUE(cn_set.count(3));
}

TEST(GraphTest, CommonNeighbors_OutOfRange) {
    Graph g(3);
    auto cn = g.common_neighbors(0, 99);
    EXPECT_TRUE(cn.empty());
}

TEST(GraphTest, CommonNeighbors_PreservesProbeOrder) {
    // u=0 has neighbors [3, 2, 1] in insertion order; v=4 has [1, 2, 3].
    // Equal degrees, so u's list is the probe: the result follows u's
    // adjacency order, not sorted order.
    Graph g(5);
    g.add_edge(0, 3);
    g.add_edge(0, 2);
    g.add_edge(0, 1);
    g.add_edge(1, 4);
    g.add_edge(2, 4);
    g.add_edge(3, 4);

    auto cn = g.common_neighbors(0, 4);
    ASSERT_EQ(cn.size(), 3u);
    EXPECT_EQ(cn[0], 3u);
    EXPECT_EQ(cn[1], 2u);
    EXPECT_EQ(cn[2], 1u);
}

TEST(GraphTest, CommonNeighbors_SmallerListIsProbe) {
    // u=0 has 3 neighbors, v=1 has 2: the result follows v's (smaller)
    // adjacency order [4, 2].
    Graph g(6);
    g.add_edge(0, 3);
    g.add_edge(0, 2);
    g.add_edge(0, 4);
    g.add_edge(1, 4);
    g.add_edge(1, 2);

    auto cn = g.common_neighbors(0, 1);
    ASSERT_EQ(cn.size(), 2u);
    EXPECT_EQ(cn[0], 4u);
    EXPECT_EQ(cn[1], 2u);
}

TEST(GraphTest, CommonNeighbors_MatchesBruteForce) {
    std::mt19937 rng(123);
    constexpr uint32_t kN = 40;

    for (int trial = 0; trial < 20; ++trial) {
        Graph g(kN);
        for (uint32_t a = 0; a < kN; ++a) {
            for (uint32_t b = a + 1; b < kN; ++b) {
                if ((rng() % 3) == 0) {
                    g.add_edge(a, b);
                }
            }
        }

        for (int q = 0; q < 30; ++q) {
            const auto u = static_cast<uint32_t>(rng() % kN);
            const auto v = static_cast<uint32_t>(rng() % kN);

            auto cn = g.common_neighbors(u, v);

            // Reference: the smaller adjacency list's order (ties keep u)
            // filtered by membership in the other list.
            const auto nu = g.neighbors(u);
            const auto nv = g.neighbors(v);
            const bool u_is_probe = nu.size() <= nv.size();
            const auto &probe = u_is_probe ? nu : nv;
            const uint32_t other = u_is_probe ? v : u;

            std::vector<uint32_t> ref;
            for (const auto &e : probe) {
                if (g.has_edge(other, e.target)) {
                    ref.push_back(e.target);
                }
            }
            EXPECT_EQ(cn, ref) << "u=" << u << " v=" << v << " trial=" << trial;
        }
    }
}

// ---- Clear ------------------------------------------------------------------

TEST(GraphTest, ClearEdges) {
    Graph g(3);
    g.add_edge(0, 1);
    g.add_edge(1, 2);
    g.clear_edges();

    EXPECT_EQ(g.num_edges(), 0u);
    EXPECT_EQ(g.num_nodes(), 3u);
    EXPECT_FALSE(g.has_edge(0, 1));
}

TEST(GraphTest, ClearAll) {
    Graph g(3);
    g.add_edge(0, 1);
    g.clear();

    EXPECT_EQ(g.num_edges(), 0u);
    EXPECT_EQ(g.num_nodes(), 0u);
}

// ---- Entity mapping ---------------------------------------------------------

TEST(GraphTest, EntityMap) {
    Graph g(3);
    g.set_entity_map(0, 100);
    g.set_entity_map(2, 200);

    EXPECT_EQ(g.node_entity(0), 100u);
    EXPECT_EQ(g.node_entity(2), 200u);
    EXPECT_EQ(g.node_entity(1), apeiron::kInvalidEntity);
    EXPECT_EQ(g.node_entity(99), apeiron::kInvalidEntity);
}

// ---- Edge types coexist -----------------------------------------------------

TEST(GraphTest, MixedEdgeTypes) {
    Graph g(5);
    g.add_edge(0, 1, 1.0f, 1.0f, EdgeType::Original);
    g.add_edge(0, 2, 0.8f, 1.0f, EdgeType::HNSW);
    g.add_edge(0, 3, 0.5f, 1.0f, EdgeType::Hallucinated);
    g.add_edge(0, 4, 0.3f, 1.0f, EdgeType::Physarum);

    EXPECT_EQ(g.degree(0), 4u);

    auto nbrs = g.neighbors(0);
    std::set<EdgeType> types;
    for (const auto& e : nbrs) {
        types.insert(e.type);
    }
    EXPECT_EQ(types.size(), 4u);
}

// ---- Triangle graph (building block for CH tests) ---------------------------

TEST(GraphTest, TriangleGraph) {
    Graph g(3);
    g.add_edge(0, 1);
    g.add_edge(1, 2);
    g.add_edge(0, 2);

    EXPECT_EQ(g.num_edges(), 6u); // 3 undirected = 6 directed
    EXPECT_EQ(g.degree(0), 2u);
    EXPECT_EQ(g.degree(1), 2u);
    EXPECT_EQ(g.degree(2), 2u);
}

// Assignment keeps the relations under a visible one (spec GRA-01; review
// 7fea3c6 finding 07: a session's committed/working copies lost them).
TEST(GraphRelations, AssignmentKeepsSuppressedRelations) {
    apeiron::core::Graph g(2);
    g.add_edge(0, 1, 0.5f, 1.0f, apeiron::core::EdgeType::HNSW);
    g.add_edge(0, 1, 1.0f, 0.5f, apeiron::core::EdgeType::Manual);
    ASSERT_EQ(g.num_suppressed(), 2u);

    apeiron::core::Graph copy(0);
    copy = g;
    EXPECT_EQ(copy.num_suppressed(), 2u);
    ASSERT_TRUE(copy.remove_relation(0, 1, apeiron::core::EdgeType::Manual));
    EXPECT_TRUE(copy.has_edge(0, 1));  // the HNSW edge comes back

    apeiron::core::Graph moved(0);
    moved = std::move(g);
    EXPECT_EQ(moved.num_suppressed(), 2u);
    EXPECT_EQ(g.num_suppressed(), 0u);  // NOLINT(bugprone-use-after-move)
}

// Spec T17 (wave 196): a graph holds at most Graph::kMaxNodes nodes, and
// set_entity_map maps only nodes that exist (node + 1 wrapped to 0 for
// 2^32 - 1, and the write landed past the map).
TEST(Graph, NodeCountsPastTheCeilingAreRefused) {
    EXPECT_THROW(apeiron::core::Graph(apeiron::core::Graph::kMaxNodes + 1), std::length_error);
    EXPECT_THROW(apeiron::core::Graph(UINT32_MAX), std::length_error);
    apeiron::core::Graph g(4);
    EXPECT_THROW(g.ensure_nodes(apeiron::core::Graph::kMaxNodes + 1), std::length_error);
    EXPECT_EQ(g.num_nodes(), 4u);
    g.ensure_nodes(6);
    EXPECT_EQ(g.add_node(), 6u);
    EXPECT_THROW(g.set_entity_map(UINT32_MAX, 1), std::out_of_range);
    EXPECT_THROW(g.set_entity_map(7, 1), std::out_of_range);
    g.set_entity_map(6, 42);
    EXPECT_EQ(g.node_entity(6), 42u);
}
