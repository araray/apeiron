// Spec v1.1 GRA-01: coexisting typed relations and stable relation keys.
//
//   - a relation of another type on a pair coexists; precedence picks the
//     visible one, and removing it reveals the next
//   - a repeated observation never overwrites a relation
//   - UNLINK-style removal loops sever every relation of the pair
//   - relation keys: symmetric relations canonicalize endpoints, directed
//     ones do not; type, scope and direction are part of the key
//   - SELECT lists a one-sided arc from its higher endpoint; typed MATCH
//     reaches suppressed relations

#include "apeiron/core/Graph.hpp"
#include "apeiron/query/Executor.hpp"

#include <gtest/gtest.h>

#include <vector>

using namespace apeiron;
using core::EdgeType;
using core::Graph;

TEST(Relations, LinkOverDerivedKeepsItAndRemovalRevealsIt)
{
    Graph g(2);
    ASSERT_TRUE(g.add_edge(0, 1, 0.4f, 2.5f, EdgeType::HNSW, 0.7f));
    ASSERT_TRUE(g.add_edge(0, 1, 2.0f, 0.5f, EdgeType::Manual));
    EXPECT_EQ(g.neighbors(0).front().type, EdgeType::Manual);
    ASSERT_EQ(g.suppressed(0, 1).size(), 1u);

    ASSERT_TRUE(g.remove_relation(0, 1, EdgeType::Manual));
    const auto& back = g.neighbors(0).front();
    EXPECT_EQ(back.type, EdgeType::HNSW);
    EXPECT_FLOAT_EQ(back.weight, 0.4f);
    EXPECT_FLOAT_EQ(back.length, 2.5f);
    EXPECT_FLOAT_EQ(back.conductivity, 0.7f);
    EXPECT_TRUE(g.suppressed(0, 1).empty());
    EXPECT_EQ(g.num_edges(), 2u);  // (1, 0) still has the Manual link
    EXPECT_EQ(g.neighbors(1).front().type, EdgeType::Manual);
}

TEST(Relations, RepeatedObservationNeverOverwrites)
{
    Graph g(2);
    ASSERT_TRUE(g.add_edge(0, 1, 0.4f, 2.5f, EdgeType::HNSW));
    ASSERT_TRUE(g.add_edge(0, 1, 2.0f, 0.5f, EdgeType::Manual));
    const uint64_t rev = g.revision();
    // Repeats of the visible and of the suppressed relation change nothing.
    EXPECT_FALSE(g.add_directed_edge(0, 1, 9.0f, 9.0f, EdgeType::Manual));
    EXPECT_FALSE(g.add_directed_edge(0, 1, 9.0f, 9.0f, EdgeType::HNSW));
    EXPECT_EQ(g.revision(), rev);
    EXPECT_FLOAT_EQ(g.neighbors(0).front().weight, 2.0f);
    EXPECT_FLOAT_EQ(g.suppressed(0, 1).front().weight, 0.4f);
    // A lower-precedence newcomer does not displace the visible relation.
    EXPECT_TRUE(g.add_directed_edge(0, 1, 9.0f, 9.0f, EdgeType::Hallucinated));
    EXPECT_EQ(g.neighbors(0).front().type, EdgeType::Manual);
    EXPECT_EQ(g.suppressed(0, 1).size(), 2u);
}

TEST(Relations, RemovalLoopSeversEveryRelation)
{
    Graph g(2);
    for (const auto t : {EdgeType::HNSW, EdgeType::Original, EdgeType::Manual,
                         EdgeType::Physarum}) {
        ASSERT_TRUE(g.add_directed_edge(0, 1, 1.0f, 1.0f, t));
    }
    EXPECT_EQ(g.num_edges(), 1u);
    EXPECT_EQ(g.num_suppressed(), 3u);
    // Visible relations come out in descending precedence.
    std::vector<EdgeType> order;
    while (g.has_edge(0, 1)) {
        order.push_back(g.neighbors(0).front().type);
        ASSERT_TRUE(g.remove_directed_edge(0, 1));
    }
    EXPECT_EQ(order, (std::vector<EdgeType>{EdgeType::Manual, EdgeType::Original,
                                            EdgeType::Physarum, EdgeType::HNSW}));
    EXPECT_EQ(g.num_edges(), 0u);
    EXPECT_EQ(g.num_suppressed(), 0u);
    EXPECT_FALSE(g.remove_directed_edge(0, 1));
}

TEST(Relations, ClearDropsSuppressedRelations)
{
    Graph g(2);
    ASSERT_TRUE(g.add_edge(0, 1, 1.0f, 1.0f, EdgeType::HNSW));
    ASSERT_TRUE(g.add_edge(0, 1, 1.0f, 1.0f, EdgeType::Manual));
    g.clear_edges();
    EXPECT_EQ(g.num_suppressed(), 0u);
    EXPECT_TRUE(g.suppressed(0, 1).empty());
    EXPECT_TRUE(g.add_edge(0, 1, 1.0f, 1.0f, EdgeType::HNSW));
    EXPECT_EQ(g.neighbors(0).front().type, EdgeType::HNSW);
}

TEST(Relations, KeysCanonicalizeOnlySymmetricRelations)
{
    using core::relation_key;
    EXPECT_EQ(relation_key(7, 3, EdgeType::HNSW, true, true),
              relation_key(3, 7, EdgeType::HNSW, true, true));
    EXPECT_NE(relation_key(7, 3, EdgeType::HNSW, false, true),
              relation_key(3, 7, EdgeType::HNSW, false, true));
    // Type, direction and scope are all part of the key.
    EXPECT_NE(relation_key(3, 7, EdgeType::HNSW, true, true),
              relation_key(3, 7, EdgeType::Manual, true, true));
    EXPECT_NE(relation_key(3, 7, EdgeType::HNSW, true, true),
              relation_key(3, 7, EdgeType::HNSW, false, true));
    EXPECT_NE(relation_key(3, 7, EdgeType::HNSW, true, true),
              relation_key(3, 7, EdgeType::HNSW, true, false));
    // Pinned: the derivation is part of the format.
    EXPECT_EQ(query::relation_key_hex(relation_key(0, 1, EdgeType::Original, true, false)),
              "2b5406241802da85");
}

TEST(Relations, RowKeysUseEntityIdsWhenMapped)
{
    Graph g(2);
    ASSERT_TRUE(g.add_edge(0, 1, 1.0f, 1.0f, EdgeType::HNSW));
    const auto before = query::make_edge_row(g, 0, g.neighbors(0).front()).key;
    g.set_entity_map(0, 40);
    g.set_entity_map(1, 41);
    const auto row = query::make_edge_row(g, 0, g.neighbors(0).front());
    EXPECT_NE(row.key, before);
    EXPECT_EQ(row.key, core::relation_key(40, 41, EdgeType::HNSW, true, true));
    // Both arcs of a symmetric relation share the key.
    EXPECT_EQ(query::make_edge_row(g, 1, g.neighbors(1).front()).key, row.key);
}

TEST(Relations, SelectListsOneSidedArcsAndSuppressedTypes)
{
    Graph g(6);
    ASSERT_TRUE(g.add_directed_edge(5, 2, 0.3f, 1.0f, EdgeType::Hallucinated));
    ASSERT_TRUE(g.add_edge(0, 1, 0.4f, 2.5f, EdgeType::HNSW));
    ASSERT_TRUE(g.add_edge(0, 1, 2.0f, 0.5f, EdgeType::Manual));
    query::ExecutorContext ctx;
    ctx.graph = &g;
    query::Executor exec(ctx);
    const auto r = exec.run("SELECT * FROM edges");
    ASSERT_TRUE(r.success) << r.message;
    const auto* rows = std::get_if<std::vector<query::EdgeRow>>(&r.data);
    ASSERT_NE(rows, nullptr);
    ASSERT_EQ(rows->size(), 2u);
    EXPECT_EQ((*rows)[0].source, 0u);
    EXPECT_EQ((*rows)[0].suppressed, "HNSW");
    EXPECT_EQ((*rows)[1].source, 5u);  // one-sided, from the higher id
    EXPECT_EQ((*rows)[1].target, 2u);

    const auto hnsw = exec.run("MATCH (a)-[e:HNSW]-(b)");
    ASSERT_TRUE(hnsw.success) << hnsw.message;
    const auto* hrows = std::get_if<std::vector<query::EdgeRow>>(&hnsw.data);
    ASSERT_EQ(hrows->size(), 1u);
    EXPECT_EQ(hrows->front().suppressed, "by Manual");
    EXPECT_FLOAT_EQ(hrows->front().weight, 0.4f);
    // An untyped pattern sees the visible view only.
    const auto any = exec.run("MATCH (a)-[e]-(b)");
    ASSERT_TRUE(any.success) << any.message;
    EXPECT_EQ(std::get_if<std::vector<query::EdgeRow>>(&any.data)->size(), 2u);
}
