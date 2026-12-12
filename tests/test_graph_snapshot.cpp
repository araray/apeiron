// tests/test_graph_snapshot.cpp
// ============================================================================
// Apeiron — GraphSnapshot tests (Tier-3, viz spec §2.2 / §9.1)
// ============================================================================
//
// Groundwork: struct shape + defaults only. The wave fills in the round-trip
// cases (msgpack + JSON, empty graph / single node / 1000 nodes).
//
// ============================================================================

#include <gtest/gtest.h>

#include "apeiron/core/GraphSnapshot.hpp"

TEST(GraphSnapshot, StructShapeAndDefaults)
{
    apeiron::core::GraphSnapshot snap;
    EXPECT_EQ(snap.version, 1u);
    EXPECT_EQ(snap.embed_dim, 0u);
    EXPECT_EQ(snap.timestamp, std::uint64_t{0});
    EXPECT_TRUE(snap.nodes.empty());
    EXPECT_TRUE(snap.edges.empty());
    EXPECT_TRUE(snap.persistence_bars.empty());
    EXPECT_TRUE(snap.worst_sheaf_edges.empty());
    EXPECT_TRUE(snap.mapper_nodes.empty());
    EXPECT_TRUE(snap.mapper_edges.empty());

    snap.arena_path = "arena.aprn";
    snap.embed_dim = 128;
    snap.timestamp = 1234567890;
    snap.nodes.push_back({/* id */ 0, /* community */ 3,
                         /* sheaf_score */ 0.5f, /* pos_x */ 1.0f,
                         /* pos_y */ -2.0f, /* degree */ 2,
                         "label", "snippet"});
    snap.edges.push_back({/* source */ 0, /* target */ 1,
                          /* weight */ 0.25f, /* conductivity */ 0.0f,
                          /* length */ 1.5f, /* type */ 0});
    EXPECT_EQ(snap.nodes.size(), 1u);
    EXPECT_EQ(snap.nodes[0].community, 3u);
    EXPECT_EQ(snap.nodes[0].label, "label");
    EXPECT_EQ(snap.edges.size(), 1u);
    EXPECT_FLOAT_EQ(snap.edges[0].weight, 0.25f);
}
