// tests/test_cql_executor.cpp
// ============================================================================
// Apeiron — CQL Executor Tests
// ============================================================================

#include "apeiron/query/Executor.hpp"
#include "apeiron/query/Parser.hpp"
#include "apeiron/core/Graph.hpp"
#include "apeiron/core/HNSWIndex.hpp"
#include "apeiron/core/HyperArena.hpp"
#include "apeiron/ArenaSession.hpp"
#include "apeiron/systems/Curation.hpp"
#include "apeiron/systems/Ingest.hpp"
#include "apeiron/systems/TopologyPersistence.hpp"
#include "test_helpers.hpp"

#include <gtest/gtest.h>

#include <limits>

#include <algorithm>
#include <fstream>
#include <map>
#include <set>
#include <string>
#include <vector>

using namespace apeiron;
using namespace apeiron::query;
using namespace apeiron::core;
using apeiron::test::TempFile;

// ---- Test fixture: builds a small graph for executor tests ------------------

class CQLExecutorTest : public ::testing::Test {
protected:
    void SetUp() override {
        // Build a 10-node ring graph with some extras
        graph = Graph(10);
        for (uint32_t i = 0; i < 10; ++i) {
            graph.add_edge(i, (i + 1) % 10);
        }
        // Add a few cross edges to make it interesting
        graph.add_edge(0, 5, 0.5f, 1.0f, EdgeType::Hallucinated);
        graph.add_edge(2, 7, 0.3f, 1.0f, EdgeType::Physarum);

        // Community assignments: 3 groups
        communities = {0, 0, 0, 0, 1, 1, 1, 2, 2, 2};

        ctx.graph = &graph;
        ctx.communities = &communities;
    }

    Graph graph;
    std::vector<uint32_t> communities;
    ExecutorContext ctx;
};

// ---- HELP command -----------------------------------------------------------

TEST_F(CQLExecutorTest, Help) {
    Executor exec(ctx);
    auto result = exec.run("HELP");
    EXPECT_TRUE(result.success);
    EXPECT_NE(result.message.find("SELECT"), std::string::npos);
    EXPECT_NE(result.message.find("PREDICT"), std::string::npos);
    EXPECT_NE(result.message.find("PATHFIND"), std::string::npos);
}

// ---- STATS command ----------------------------------------------------------

TEST_F(CQLExecutorTest, Stats) {
    Executor exec(ctx);
    auto result = exec.run("STATS");
    EXPECT_TRUE(result.success);
    EXPECT_NE(result.message.find("Nodes:"), std::string::npos);
    EXPECT_NE(result.message.find("10"), std::string::npos);
    EXPECT_NE(result.message.find("Hallucinated:"), std::string::npos);
}

// ---- SELECT * FROM nodes (no filter) ----------------------------------------

TEST_F(CQLExecutorTest, SelectAllNodes) {
    Executor exec(ctx);
    auto result = exec.run("SELECT * FROM nodes");
    EXPECT_TRUE(result.success);

    auto* rows = std::get_if<std::vector<NodeRow>>(&result.data);
    ASSERT_NE(rows, nullptr);
    EXPECT_EQ(rows->size(), 10u);
}

// ---- SELECT with WHERE degree > N -------------------------------------------

TEST_F(CQLExecutorTest, SelectNodesDegreeFilter) {
    Executor exec(ctx);
    // Nodes 0, 5 have degree 3 (ring + hallucinated), 2, 7 have degree 3 (ring + physarum)
    // Ring-only nodes have degree 2
    auto result = exec.run("SELECT * FROM nodes WHERE degree > 2");
    EXPECT_TRUE(result.success);

    auto* rows = std::get_if<std::vector<NodeRow>>(&result.data);
    ASSERT_NE(rows, nullptr);
    // Nodes 0, 2, 5, 7 should have degree 3
    EXPECT_EQ(rows->size(), 4u);
}

// ---- SELECT with WHERE community = N ----------------------------------------

TEST_F(CQLExecutorTest, SelectNodesCommunityFilter) {
    Executor exec(ctx);
    auto result = exec.run("SELECT * FROM nodes WHERE community = 1");
    EXPECT_TRUE(result.success);

    auto* rows = std::get_if<std::vector<NodeRow>>(&result.data);
    ASSERT_NE(rows, nullptr);
    EXPECT_EQ(rows->size(), 3u);  // nodes 4, 5, 6
    for (auto& r : *rows) {
        EXPECT_EQ(r.community, 1u);
    }
}

// ---- SELECT with AND --------------------------------------------------------

TEST_F(CQLExecutorTest, SelectNodesAndCondition) {
    Executor exec(ctx);
    auto result = exec.run("SELECT * FROM nodes WHERE degree > 2 AND community = 0");
    EXPECT_TRUE(result.success);

    auto* rows = std::get_if<std::vector<NodeRow>>(&result.data);
    ASSERT_NE(rows, nullptr);
    // Nodes in community 0 (nodes 0,1,2,3) with degree > 2 => nodes 0, 2
    EXPECT_EQ(rows->size(), 2u);
}

// ---- SELECT with OR ---------------------------------------------------------

TEST_F(CQLExecutorTest, SelectNodesOrCondition) {
    Executor exec(ctx);
    auto result = exec.run("SELECT * FROM nodes WHERE community = 0 OR community = 2");
    EXPECT_TRUE(result.success);

    auto* rows = std::get_if<std::vector<NodeRow>>(&result.data);
    ASSERT_NE(rows, nullptr);
    // communities 0 (4 nodes) + 2 (3 nodes) = 7
    EXPECT_EQ(rows->size(), 7u);
}

// ---- SELECT with NOT --------------------------------------------------------

TEST_F(CQLExecutorTest, SelectNodesNotCondition) {
    Executor exec(ctx);
    auto result = exec.run("SELECT * FROM nodes WHERE NOT community = 1");
    EXPECT_TRUE(result.success);

    auto* rows = std::get_if<std::vector<NodeRow>>(&result.data);
    ASSERT_NE(rows, nullptr);
    EXPECT_EQ(rows->size(), 7u);  // 10 - 3
}

// ---- SELECT with function predicate: connected_to ---------------------------

TEST_F(CQLExecutorTest, SelectNodesConnectedTo) {
    Executor exec(ctx);
    // Node 0 is connected to: 1, 9 (ring), 5 (hallucinated)
    auto result = exec.run("SELECT * FROM nodes WHERE connected_to(0)");
    EXPECT_TRUE(result.success);

    auto* rows = std::get_if<std::vector<NodeRow>>(&result.data);
    ASSERT_NE(rows, nullptr);
    EXPECT_EQ(rows->size(), 3u);  // nodes 1, 5, 9
}

// ---- SELECT with function predicate: has_type -------------------------------

TEST_F(CQLExecutorTest, SelectNodesHasType) {
    Executor exec(ctx);
    auto result = exec.run("SELECT * FROM nodes WHERE has_type(Hallucinated)");
    EXPECT_TRUE(result.success);

    auto* rows = std::get_if<std::vector<NodeRow>>(&result.data);
    ASSERT_NE(rows, nullptr);
    // Nodes 0 and 5 have Hallucinated edges
    EXPECT_EQ(rows->size(), 2u);
}

// ---- SELECT FROM edges (no filter) ------------------------------------------

TEST_F(CQLExecutorTest, SelectAllEdges) {
    Executor exec(ctx);
    auto result = exec.run("SELECT * FROM edges");
    EXPECT_TRUE(result.success);

    auto* rows = std::get_if<std::vector<EdgeRow>>(&result.data);
    ASSERT_NE(rows, nullptr);
    // 10 ring edges + 1 hallucinated + 1 physarum = 12 undirected edges
    EXPECT_EQ(rows->size(), 12u);
}

// ---- SELECT FROM edges WHERE type filter ------------------------------------

TEST_F(CQLExecutorTest, SelectEdgesByType) {
    Executor exec(ctx);
    auto result = exec.run("SELECT * FROM edges WHERE type = \"Hallucinated\"");
    EXPECT_TRUE(result.success);

    auto* rows = std::get_if<std::vector<EdgeRow>>(&result.data);
    ASSERT_NE(rows, nullptr);
    EXPECT_EQ(rows->size(), 1u);
    EXPECT_EQ((*rows)[0].source, 0u);
    EXPECT_EQ((*rows)[0].target, 5u);
}

TEST_F(CQLExecutorTest, SelectEdgesByWeight) {
    Executor exec(ctx);
    auto result = exec.run("SELECT * FROM edges WHERE weight < 1.0");
    EXPECT_TRUE(result.success);

    auto* rows = std::get_if<std::vector<EdgeRow>>(&result.data);
    ASSERT_NE(rows, nullptr);
    // Hallucinated (0.5) and Physarum (0.3) edges
    EXPECT_EQ(rows->size(), 2u);
}

// ---- NEAREST ----------------------------------------------------------------

TEST_F(CQLExecutorTest, NearestGraphBased) {
    Executor exec(ctx);
    auto result = exec.run("NEAREST 0 k=3");
    EXPECT_TRUE(result.success);

    auto* rows = std::get_if<std::vector<NodeRow>>(&result.data);
    ASSERT_NE(rows, nullptr);
    EXPECT_EQ(rows->size(), 3u);  // 3 neighbors of node 0
}

TEST_F(CQLExecutorTest, NearestOutOfRange) {
    Executor exec(ctx);
    auto result = exec.run("NEAREST 999");
    EXPECT_FALSE(result.success);
    EXPECT_NE(result.message.find("out of range"), std::string::npos);
}

// ---- PATHFIND ---------------------------------------------------------------

TEST_F(CQLExecutorTest, PathfindBasic) {
    Executor exec(ctx);
    auto result = exec.run("PATHFIND 0 TO 5");
    EXPECT_TRUE(result.success);

    auto* pr = std::get_if<PathResult>(&result.data);
    ASSERT_NE(pr, nullptr);
    // There should be a path (the graph is connected)
    EXPECT_FALSE(pr->path.empty());
    // Path should start at 0 and end at 5
    EXPECT_EQ(pr->path.front(), 0u);
    EXPECT_EQ(pr->path.back(), 5u);
}

TEST_F(CQLExecutorTest, PathfindOutOfRange) {
    Executor exec(ctx);
    auto result = exec.run("PATHFIND 0 TO 999");
    EXPECT_FALSE(result.success);
}

// ---- PREDICT ----------------------------------------------------------------

TEST_F(CQLExecutorTest, PredictBasic) {
    Executor exec(ctx);
    auto result = exec.run("PREDICT threshold=0.1");
    EXPECT_TRUE(result.success);

    auto* pr = std::get_if<PredictionResult>(&result.data);
    ASSERT_NE(pr, nullptr);
    // In a ring graph, many 2-hop pairs share common neighbors
    EXPECT_GT(pr->candidates_evaluated, 0u);
}

// ---- MAPPER -----------------------------------------------------------------

TEST_F(CQLExecutorTest, MapperBasic) {
    Executor exec(ctx);
    auto result = exec.run("MAPPER intervals=5 overlap=0.3");
    EXPECT_TRUE(result.success);

    auto* rows = std::get_if<std::vector<ClusterRow>>(&result.data);
    ASSERT_NE(rows, nullptr);
    // With a ring graph, mapper should find some structure
    // (exact count depends on DBSCAN settings; just check it doesn't crash)
}

TEST_F(CQLExecutorTest, MapperThenSelectClusters) {
    Executor exec(ctx);
    // min_pts=2: under the default 3 every cell of this ring is noise, and
    // noise forms no Reeb node (STR-02); the pairs 3-4 and 8-9 cluster.
    auto m1 = exec.run("MAPPER intervals=5 overlap=0.3 min_pts=2");
    ASSERT_TRUE(m1.success);
    auto* m1rows = std::get_if<std::vector<ClusterRow>>(&m1.data);
    ASSERT_NE(m1rows, nullptr);
    ASSERT_FALSE(m1rows->empty());

    auto s1 = exec.run("SELECT * FROM clusters");
    EXPECT_TRUE(s1.success);
    auto* s1rows = std::get_if<std::vector<ClusterRow>>(&s1.data);
    ASSERT_NE(s1rows, nullptr);
    EXPECT_EQ(s1rows->size(), m1rows->size());

    // Re-running MAPPER replaces the published result
    auto m2 = exec.run("MAPPER intervals=3");
    ASSERT_TRUE(m2.success);
    auto* m2rows = std::get_if<std::vector<ClusterRow>>(&m2.data);
    ASSERT_NE(m2rows, nullptr);

    auto s2 = exec.run("SELECT * FROM clusters");
    ASSERT_TRUE(s2.success);
    auto* s2rows = std::get_if<std::vector<ClusterRow>>(&s2.data);
    ASSERT_NE(s2rows, nullptr);
    EXPECT_EQ(s2rows->size(), m2rows->size());
}

TEST_F(CQLExecutorTest, MapperUnknownLens) {
    Executor exec(ctx);
    auto result = exec.run("MAPPER lens=bogus");
    EXPECT_FALSE(result.success);
    EXPECT_NE(result.message.find("Unknown lens"), std::string::npos);
    EXPECT_NE(result.message.find("degree"), std::string::npos);
}

TEST_F(CQLExecutorTest, MapperLensEccentricity) {
    Executor exec(ctx);
    auto result = exec.run("MAPPER lens=eccentricity intervals=3");
    EXPECT_TRUE(result.success);
    EXPECT_NE(result.message.find("Reeb nodes"), std::string::npos);
}

// ---- Command defaults (spec §9.3) --------------------------------------------

TEST_F(CQLExecutorTest, PredictDefaultThreshold) {
    Executor exec(ctx);
    auto result = exec.run("PREDICT");
    EXPECT_TRUE(result.success);
    EXPECT_NE(result.message.find("threshold=0.1, support=evidence)"), std::string::npos) << result.message;
    EXPECT_NE(result.message.find("legacy_cn_v1"), std::string::npos);
}

TEST_F(CQLExecutorTest, NearestDefaultK) {
    ctx.nn_search = [](uint32_t id, uint32_t k) {
        std::vector<std::pair<uint32_t, float>> out;
        for (uint32_t i = 1; i <= k; ++i)
            out.emplace_back((id + i) % 10, 0.1f * static_cast<float>(i));
        return out;
    };
    Executor exec(ctx);
    auto result = exec.run("NEAREST 0");
    EXPECT_TRUE(result.success);

    auto* rows = std::get_if<std::vector<NodeRow>>(&result.data);
    ASSERT_NE(rows, nullptr);
    EXPECT_EQ(rows->size(), 5u);
}

TEST_F(CQLExecutorTest, SelectNodesHubPredicate) {
    Executor exec(ctx);
    auto result = exec.run("SELECT * FROM nodes WHERE hub()");
    EXPECT_TRUE(result.success);

    auto* rows = std::get_if<std::vector<NodeRow>>(&result.data);
    ASSERT_NE(rows, nullptr);
    // Degrees: nodes 0, 2, 5, 7 have 3; the rest have 2; mean = 2.4
    EXPECT_EQ(rows->size(), 4u);
}

TEST_F(CQLExecutorTest, HomologyNegativeThresholdAutoSample) {
    Executor exec(ctx);
    auto result = exec.run("HOMOLOGY threshold=-1");
    EXPECT_TRUE(result.success);
    EXPECT_TRUE(std::holds_alternative<HomologyResult>(result.data));
    // sample omitted → AUTO = min(n, cap) = 10 nodes
    EXPECT_NE(result.message.find("10 nodes"), std::string::npos);
}

// ---- Error handling ---------------------------------------------------------

TEST_F(CQLExecutorTest, ParseError) {
    Executor exec(ctx);
    auto result = exec.run("INVALID QUERY");
    EXPECT_FALSE(result.success);
    EXPECT_NE(result.message.find("parse error"), std::string::npos);
}

TEST_F(CQLExecutorTest, NoGraph) {
    ExecutorContext empty_ctx;
    Executor exec(empty_ctx);
    auto result = exec.run("STATS");
    EXPECT_FALSE(result.success);
    EXPECT_NE(result.message.find("No graph"), std::string::npos);
}

TEST_F(CQLExecutorTest, NoClusters) {
    Executor exec(ctx);
    auto result = exec.run("SELECT * FROM clusters");
    EXPECT_FALSE(result.success);
    EXPECT_NE(result.message.find("Mapper"), std::string::npos);
}

// ---- Result formatting ------------------------------------------------------

TEST_F(CQLExecutorTest, FormatNodeResult) {
    Executor exec(ctx);
    auto result = exec.run("SELECT * FROM nodes WHERE degree > 2");
    std::string formatted = result.format();
    EXPECT_NE(formatted.find("NODE"), std::string::npos);
    EXPECT_NE(formatted.find("DEGREE"), std::string::npos);
}

TEST_F(CQLExecutorTest, FormatEdgeResult) {
    Executor exec(ctx);
    auto result = exec.run("SELECT * FROM edges WHERE type = \"Hallucinated\"");
    std::string formatted = result.format();
    EXPECT_NE(formatted.find("SRC"), std::string::npos);
    EXPECT_NE(formatted.find("Hallucinated"), std::string::npos);
}

TEST_F(CQLExecutorTest, FormatErrorResult) {
    Executor exec(ctx);
    auto result = exec.run("BOGUS");
    std::string formatted = result.format();
    EXPECT_NE(formatted.find("Error"), std::string::npos);
}

TEST_F(CQLExecutorTest, FormatPathResult) {
    Executor exec(ctx);
    auto result = exec.run("PATHFIND 0 TO 5");
    std::string formatted = result.format();
    EXPECT_NE(formatted.find("Path"), std::string::npos);
}

// ---- Run convenience method -------------------------------------------------

TEST_F(CQLExecutorTest, RunConvenience) {
    Executor exec(ctx);
    // run() should parse + execute in one call
    auto r1 = exec.run("STATS");
    EXPECT_TRUE(r1.success);

    auto r2 = exec.run("HELP");
    EXPECT_TRUE(r2.success);

    auto r3 = exec.run("");
    EXPECT_FALSE(r3.success);
}

// ---- Parenthesized conditions -----------------------------------------------

TEST_F(CQLExecutorTest, SelectWithParens) {
    Executor exec(ctx);
    auto result = exec.run(
        "SELECT * FROM nodes WHERE (degree > 2 OR community = 2) AND connected_to(0)");
    EXPECT_TRUE(result.success);

    auto* rows = std::get_if<std::vector<NodeRow>>(&result.data);
    ASSERT_NE(rows, nullptr);
    // Node 9 is connected to 0, in community 2 => passes
    // Node 1 is connected to 0, degree 2, community 0 => fails (degree not > 2, community not 2)
    // Node 5 is connected to 0, degree 3 => passes (degree > 2)
    // So expect at least 2 results (nodes 5 and 9)
}

// ---- Edge condition combinations --------------------------------------------

TEST_F(CQLExecutorTest, SelectEdgesAndCondition) {
    Executor exec(ctx);
    auto result = exec.run(
        "SELECT * FROM edges WHERE weight < 1.0 AND type = \"Physarum\"");
    EXPECT_TRUE(result.success);

    auto* rows = std::get_if<std::vector<EdgeRow>>(&result.data);
    ASSERT_NE(rows, nullptr);
    EXPECT_EQ(rows->size(), 1u);  // Only the Physarum edge (0.3)
}

// ---- PATHFIND base config from ExecutorContext (T1C-01) ----------------------

TEST_F(CQLExecutorTest, PathfindUsesContextPhysarumConfig) {
    // The context cap drives the solve: 7 updates cannot converge on this
    // graph, which is an explicit failure (never a partial route).
    ctx.physarum.iterations = 7;
    Executor exec(ctx);
    auto result = exec.run("PATHFIND 0 TO 5");
    EXPECT_FALSE(result.success);
    EXPECT_NE(result.message.find("not_converged"), std::string::npos)
        << result.message;
    EXPECT_NE(result.message.find("7 updates"), std::string::npos);

    // CQL named args override the context config.
    auto overridden = exec.run("PATHFIND 0 TO 5 iterations=300");
    EXPECT_TRUE(overridden.success) << overridden.message;
    auto* pr2 = std::get_if<PathResult>(&overridden.data);
    ASSERT_NE(pr2, nullptr);
    EXPECT_GT(pr2->iterations, 7u);
    EXPECT_LE(pr2->iterations, 300u);
}

TEST_F(CQLExecutorTest, PathfindDefaultConfigConverges) {
    // Default PhysarumConfig: cap 200; `iterations` reports the updates
    // actually performed before convergence.
    Executor exec(ctx);
    auto result = exec.run("PATHFIND 0 TO 5");
    EXPECT_TRUE(result.success) << result.message;
    auto* pr = std::get_if<PathResult>(&result.data);
    ASSERT_NE(pr, nullptr);
    EXPECT_EQ(pr->status, "found");
    EXPECT_LE(pr->iterations, 200u);
    EXPECT_EQ(pr->hops, pr->path.size() - 1);
    EXPECT_LE(pr->conservation_error, 1e-8);
}

TEST_F(CQLExecutorTest, PathfindLeavesTheGraphUnchanged) {
    std::vector<std::tuple<uint32_t, uint32_t, float, float, int>> before, after;
    auto dump = [this](auto& out) {
        out.clear();
        graph.for_each_edge([&](uint32_t u, const HalfEdge& e) {
            out.emplace_back(u, e.target, e.length, e.conductivity,
                             static_cast<int>(e.type));
        });
    };
    dump(before);
    Executor exec(ctx);
    ASSERT_TRUE(exec.run("PATHFIND 0 TO 5").success);
    dump(after);
    EXPECT_EQ(after, before);
}

TEST_F(CQLExecutorTest, PathfindRetiredDecayAndBadEtaAreRefused) {
    Executor exec(ctx);
    auto decay = exec.run("PATHFIND 0 TO 5 decay=0.5");
    EXPECT_FALSE(decay.success);
    EXPECT_NE(decay.message.find("eta="), std::string::npos);
    auto eta = exec.run("PATHFIND 0 TO 5 eta=0");
    EXPECT_FALSE(eta.success);
    EXPECT_NE(eta.message.find("invalid_input"), std::string::npos);
    EXPECT_TRUE(exec.run("PATHFIND 0 TO 5 eta=0.5").success);
}

TEST_F(CQLExecutorTest, PathfindIdenticalAndUnreachable) {
    Executor exec(ctx);
    auto same = exec.run("PATHFIND 3 TO 3");
    ASSERT_TRUE(same.success);
    auto* sp = std::get_if<PathResult>(&same.data);
    ASSERT_NE(sp, nullptr);
    EXPECT_EQ(sp->status, "identical");
    EXPECT_EQ(sp->path, std::vector<uint32_t>{3});
    EXPECT_EQ(sp->hops, 0u);

    Graph split(4);
    split.add_edge(0, 1);
    split.add_edge(2, 3);
    ctx.graph = &split;
    Executor exec2(ctx);
    auto none = exec2.run("PATHFIND 0 TO 3");
    ASSERT_TRUE(none.success) << none.message;  // a complete answer
    auto* np = std::get_if<PathResult>(&none.data);
    ASSERT_NE(np, nullptr);
    EXPECT_EQ(np->status, "no_path");
    EXPECT_TRUE(np->path.empty());
    EXPECT_NE(none.format().find("No path"), std::string::npos);
}

// ---- format(): SEARCH TEXT column -------------------------------------------

TEST(QueryResultFormatTest, TextColumnWhenAnyRowHasSnippet) {
    // Row 0 has no snippet; the TEXT column must still appear because
    // row 1 carries one (regression: column was decided from row 0 only).
    QueryResult r;
    r.success = true;
    r.message = "2 result(s)";
    r.data = std::vector<NodeRow>{
        NodeRow{.node_id = 3, .degree = 2, .community = 0,
                .ch_score = 0.1f, .text_snippet = {}},
        NodeRow{.node_id = 7, .degree = 1, .community = 1,
                .ch_score = 0.2f, .text_snippet = "chunk with text"},
    };
    auto formatted = r.format();
    EXPECT_NE(formatted.find("TEXT"), std::string::npos);
    EXPECT_NE(formatted.find("chunk with text"), std::string::npos);
    // The snippet-less row still prints its numeric columns.
    EXPECT_NE(formatted.find("3"), std::string::npos);
}

TEST(QueryResultFormatTest, NoTextColumnWhenAllSnippetsEmpty) {
    QueryResult r;
    r.success = true;
    r.message = "1 result(s)";
    r.data = std::vector<NodeRow>{
        NodeRow{.node_id = 3, .degree = 2, .community = 0, .ch_score = 0.1f,
                .text_snippet = {}},
    };
    auto formatted = r.format();
    EXPECT_EQ(formatted.find("TEXT"), std::string::npos);
}

// ---- SELECT aggregates (T2-15) ----------------------------------------------

TEST_F(CQLExecutorTest, CountStarNodes) {
    Executor exec(ctx);
    auto result = exec.run("SELECT COUNT(*) FROM nodes");
    EXPECT_TRUE(result.success);
    EXPECT_TRUE(std::holds_alternative<std::monostate>(result.data));
    EXPECT_NE(result.message.find("1 group(s)"), std::string::npos);
    EXPECT_NE(result.message.find("COUNT(*)"), std::string::npos);
    EXPECT_NE(result.message.find("10"), std::string::npos);
}

TEST_F(CQLExecutorTest, CountStarWithWhere) {
    Executor exec(ctx);
    // Communities are 4/3/3 nodes.
    auto plain = exec.run("SELECT * FROM nodes WHERE community = 0");
    ASSERT_TRUE(plain.success);
    EXPECT_EQ(std::get_if<std::vector<NodeRow>>(&plain.data)->size(), 4u);

    auto r0 = exec.run("SELECT COUNT(*) FROM nodes WHERE community = 0");
    EXPECT_TRUE(r0.success);
    EXPECT_NE(r0.message.find("4"), std::string::npos);

    auto r1 = exec.run("SELECT COUNT(*) FROM nodes WHERE community = 1");
    EXPECT_TRUE(r1.success);
    EXPECT_NE(r1.message.find("3"), std::string::npos);
}

TEST_F(CQLExecutorTest, CountStarGroupByCommunity) {
    Executor exec(ctx);
    auto result = exec.run(
        "SELECT COUNT(*), community FROM nodes GROUP BY community");
    EXPECT_TRUE(result.success);
    EXPECT_TRUE(std::holds_alternative<std::monostate>(result.data));
    // 3 groups, all shown (no "of N" suffix).
    EXPECT_NE(result.message.find("3 group(s)"), std::string::npos);
    EXPECT_EQ(result.message.find("of 3"), std::string::npos);
    // Group key column header + first-appearance order 0, 1, 2.
    EXPECT_NE(result.message.find("COMMUNITY"), std::string::npos);
}

TEST_F(CQLExecutorTest, AggregateFunctionsOnEdges) {
    Executor exec(ctx);
    // 12 edges: 10 ring @ weight 1.0, hallucinated @ 0.5, physarum @ 0.3.
    auto avg = exec.run("SELECT AVG(weight) FROM edges");
    EXPECT_TRUE(avg.success);
    EXPECT_NE(avg.message.find("0.900"), std::string::npos);

    auto min = exec.run("SELECT MIN(weight) FROM edges");
    EXPECT_TRUE(min.success);
    EXPECT_NE(min.message.find("0.300"), std::string::npos);

    auto max = exec.run("SELECT MAX(weight) FROM edges");
    EXPECT_TRUE(max.success);
    EXPECT_NE(max.message.find("1.000"), std::string::npos);
}

TEST_F(CQLExecutorTest, AggregateFunctionsOnNodes) {
    Executor exec(ctx);
    // Degrees: 0, 2, 5, 7 have 3; the other six have 2 → sum 24, avg 2.4.
    auto sum = exec.run("SELECT SUM(degree) FROM nodes");
    EXPECT_TRUE(sum.success);
    EXPECT_NE(sum.message.find("24.000"), std::string::npos);

    auto avg = exec.run("SELECT AVG(degree) FROM nodes");
    EXPECT_TRUE(avg.success);
    EXPECT_NE(avg.message.find("2.400"), std::string::npos);
}

TEST_F(CQLExecutorTest, CountStringFieldAllowed) {
    Executor exec(ctx);
    // COUNT(field) may count string fields (here: every edge has a type).
    auto result = exec.run("SELECT COUNT(type) FROM edges");
    EXPECT_TRUE(result.success);
    EXPECT_NE(result.message.find("12"), std::string::npos);
}

TEST_F(CQLExecutorTest, AvgOnStringFieldRejected) {
    Executor exec(ctx);
    auto result = exec.run("SELECT AVG(type) FROM edges");
    EXPECT_FALSE(result.success);
    EXPECT_NE(result.message.find("numeric"), std::string::npos);
}

TEST_F(CQLExecutorTest, UnknownAggregateFieldRejected) {
    Executor exec(ctx);
    auto result = exec.run("SELECT SUM(bogus) FROM nodes");
    EXPECT_FALSE(result.success);
    EXPECT_NE(result.message.find("Unknown aggregation field"),
              std::string::npos);
}

TEST_F(CQLExecutorTest, CountStarFromClustersAfterMapper) {
    Executor exec(ctx);
    auto m = exec.run("MAPPER intervals=5 overlap=0.3");
    ASSERT_TRUE(m.success);
    auto result = exec.run("SELECT COUNT(*) FROM clusters");
    EXPECT_TRUE(result.success);
    EXPECT_NE(result.message.find("group(s)"), std::string::npos);
}

// ---- LIMIT / OFFSET (T2-15) ---------------------------------------------------

TEST_F(CQLExecutorTest, SelectLimit) {
    Executor exec(ctx);
    auto result = exec.run("SELECT * FROM nodes LIMIT 3");
    EXPECT_TRUE(result.success);
    auto* rows = std::get_if<std::vector<NodeRow>>(&result.data);
    ASSERT_NE(rows, nullptr);
    ASSERT_EQ(rows->size(), 3u);
    EXPECT_EQ((*rows)[0].node_id, 0u);
    EXPECT_EQ((*rows)[1].node_id, 1u);
    EXPECT_EQ((*rows)[2].node_id, 2u);
}

TEST_F(CQLExecutorTest, SelectLimitOffset) {
    Executor exec(ctx);
    auto result = exec.run("SELECT * FROM nodes LIMIT 3 OFFSET 8");
    EXPECT_TRUE(result.success);
    auto* rows = std::get_if<std::vector<NodeRow>>(&result.data);
    ASSERT_NE(rows, nullptr);
    ASSERT_EQ(rows->size(), 2u);  // only nodes 8, 9 remain
    EXPECT_EQ((*rows)[0].node_id, 8u);
    EXPECT_EQ((*rows)[1].node_id, 9u);
}

TEST_F(CQLExecutorTest, SelectLimitZeroMeansAll) {
    Executor exec(ctx);
    auto result = exec.run("SELECT * FROM nodes LIMIT 0");
    EXPECT_TRUE(result.success);
    auto* rows = std::get_if<std::vector<NodeRow>>(&result.data);
    ASSERT_NE(rows, nullptr);
    EXPECT_EQ(rows->size(), 10u);
}

TEST_F(CQLExecutorTest, SelectEdgesLimit) {
    Executor exec(ctx);
    auto result = exec.run("SELECT * FROM edges LIMIT 5");
    EXPECT_TRUE(result.success);
    auto* rows = std::get_if<std::vector<EdgeRow>>(&result.data);
    ASSERT_NE(rows, nullptr);
    EXPECT_EQ(rows->size(), 5u);
}

TEST_F(CQLExecutorTest, GroupPagingLimit) {
    Executor exec(ctx);
    auto result = exec.run(
        "SELECT COUNT(*), community FROM nodes GROUP BY community LIMIT 2");
    EXPECT_TRUE(result.success);
    EXPECT_NE(result.message.find("2 group(s) of 3"), std::string::npos);
}

TEST_F(CQLExecutorTest, GroupPagingLimitOffset) {
    Executor exec(ctx);
    auto result = exec.run(
        "SELECT COUNT(*), community FROM nodes GROUP BY community "
        "LIMIT 1 OFFSET 2");
    EXPECT_TRUE(result.success);
    // Only the third group (label 2) is shown.
    EXPECT_NE(result.message.find("1 group(s) of 3"), std::string::npos);
}

// ---- CONTAINS (T2-15) --------------------------------------------------------

TEST_F(CQLExecutorTest, TextContainsCaseInsensitive) {
    ctx.get_text = [](uint32_t id) -> std::string {
        if (id == 0) return "the ice ocean";
        if (id == 3) return "dry land";
        return "";
    };
    Executor exec(ctx);
    auto result = exec.run("SELECT * FROM nodes WHERE text CONTAINS \"ICE\"");
    EXPECT_TRUE(result.success);
    auto* rows = std::get_if<std::vector<NodeRow>>(&result.data);
    ASSERT_NE(rows, nullptr);
    ASSERT_EQ(rows->size(), 1u);
    EXPECT_EQ((*rows)[0].node_id, 0u);
}

TEST_F(CQLExecutorTest, TextContainsNoProviderMatchesNothing) {
    // Without a text callback every node is filtered out gracefully.
    Executor exec(ctx);
    auto result = exec.run("SELECT * FROM nodes WHERE text CONTAINS \"ice\"");
    EXPECT_TRUE(result.success);
    auto* rows = std::get_if<std::vector<NodeRow>>(&result.data);
    ASSERT_NE(rows, nullptr);
    EXPECT_TRUE(rows->empty());
}

TEST_F(CQLExecutorTest, EdgeTypeContains) {
    Executor exec(ctx);
    auto result = exec.run(
        "SELECT * FROM edges WHERE type CONTAINS \"hallu\"");
    EXPECT_TRUE(result.success);
    auto* rows = std::get_if<std::vector<EdgeRow>>(&result.data);
    ASSERT_NE(rows, nullptr);
    ASSERT_EQ(rows->size(), 1u);
    EXPECT_EQ((*rows)[0].source, 0u);
    EXPECT_EQ((*rows)[0].target, 5u);
}

TEST_F(CQLExecutorTest, NumericFieldContains) {
    // Degrees render as "2"/"3"; CONTAINS matches the formatted text.
    Executor exec(ctx);
    auto result = exec.run("SELECT * FROM nodes WHERE degree CONTAINS \"3\"");
    EXPECT_TRUE(result.success);
    auto* rows = std::get_if<std::vector<NodeRow>>(&result.data);
    ASSERT_NE(rows, nullptr);
    EXPECT_EQ(rows->size(), 4u);  // nodes 0, 2, 5, 7
}

// ---- Metadata predicates (T2-15) ----------------------------------------------

TEST_F(CQLExecutorTest, MetadataPredicateNumeric) {
    ctx.get_metadata = [](uint32_t id) -> std::string {
        switch (id) {
            case 0: return R"({"year":2021,"author":"Grace"})";
            case 1: return R"({"year":2019})";
            case 3: return R"({"year":2022.5,"tags":[1,2]})";
            default: return "";
        }
    };
    Executor exec(ctx);
    auto result = exec.run("SELECT * FROM nodes WHERE metadata[\"year\"] > 2020");
    EXPECT_TRUE(result.success);
    auto* rows = std::get_if<std::vector<NodeRow>>(&result.data);
    ASSERT_NE(rows, nullptr);
    ASSERT_EQ(rows->size(), 2u);
    EXPECT_EQ((*rows)[0].node_id, 0u);
    EXPECT_EQ((*rows)[1].node_id, 3u);
}

TEST_F(CQLExecutorTest, MetadataPredicateString) {
    ctx.get_metadata = [](uint32_t id) -> std::string {
        return id == 0 ? R"({"author":"Grace"})" : "";
    };
    Executor exec(ctx);
    auto result = exec.run(
        "SELECT * FROM nodes WHERE metadata[\"author\"] = \"Grace\"");
    EXPECT_TRUE(result.success);
    auto* rows = std::get_if<std::vector<NodeRow>>(&result.data);
    ASSERT_NE(rows, nullptr);
    ASSERT_EQ(rows->size(), 1u);
    EXPECT_EQ((*rows)[0].node_id, 0u);

    // CONTAINS over metadata is case-insensitive.
    auto ci = exec.run(
        "SELECT * FROM nodes WHERE metadata[\"author\"] CONTAINS \"grace\"");
    ASSERT_TRUE(ci.success);
    EXPECT_EQ(std::get_if<std::vector<NodeRow>>(&ci.data)->size(), 1u);
}

TEST_F(CQLExecutorTest, MetadataDottedSynonym) {
    ctx.get_metadata = [](uint32_t id) -> std::string {
        return id == 1 ? R"({"year":2019})" : "";
    };
    Executor exec(ctx);
    auto result = exec.run("SELECT * FROM nodes WHERE metadata.year = 2019");
    EXPECT_TRUE(result.success);
    auto* rows = std::get_if<std::vector<NodeRow>>(&result.data);
    ASSERT_NE(rows, nullptr);
    ASSERT_EQ(rows->size(), 1u);
    EXPECT_EQ((*rows)[0].node_id, 1u);
}

TEST_F(CQLExecutorTest, MetadataMissingKeyFiltersRow) {
    ctx.get_metadata = [](uint32_t id) -> std::string {
        return id == 0 ? R"({"year":2021})" : R"({"author":"x"})";
    };
    Executor exec(ctx);
    auto result = exec.run("SELECT * FROM nodes WHERE metadata[\"year\"] > 0");
    EXPECT_TRUE(result.success);
    auto* rows = std::get_if<std::vector<NodeRow>>(&result.data);
    ASSERT_NE(rows, nullptr);
    ASSERT_EQ(rows->size(), 1u);  // only node 0 carries "year"
}

TEST_F(CQLExecutorTest, MetadataNoProviderMatchesNothing) {
    Executor exec(ctx);
    auto result = exec.run("SELECT * FROM nodes WHERE metadata[\"year\"] > 0");
    EXPECT_TRUE(result.success);
    auto* rows = std::get_if<std::vector<NodeRow>>(&result.data);
    ASSERT_NE(rows, nullptr);
    EXPECT_TRUE(rows->empty());
}

TEST_F(CQLExecutorTest, MetadataCompositeValueRawJson) {
    ctx.get_metadata = [](uint32_t id) -> std::string {
        return id == 3 ? R"({"tags":[1,2]})" : "";
    };
    Executor exec(ctx);
    auto result = exec.run(
        "SELECT * FROM nodes WHERE metadata[\"tags\"] CONTAINS \"1\"");
    EXPECT_TRUE(result.success);
    auto* rows = std::get_if<std::vector<NodeRow>>(&result.data);
    ASSERT_NE(rows, nullptr);
    ASSERT_EQ(rows->size(), 1u);
    EXPECT_EQ((*rows)[0].node_id, 3u);
}

TEST_F(CQLExecutorTest, MetadataNumberStringCoercion) {
    ctx.get_metadata = [](uint32_t id) -> std::string {
        return id == 0 ? R"({"year":2021})" : R"({"year":"2019"})";
    };
    Executor exec(ctx);
    // JSON number vs quoted literal: the string side coerces.
    auto result = exec.run("SELECT * FROM nodes WHERE metadata[\"year\"] = \"2021\"");
    EXPECT_TRUE(result.success);
    auto* rows = std::get_if<std::vector<NodeRow>>(&result.data);
    ASSERT_NE(rows, nullptr);
    ASSERT_EQ(rows->size(), 1u);
    EXPECT_EQ((*rows)[0].node_id, 0u);
}

TEST_F(CQLExecutorTest, MetadataPredicateWithBooleanCombination) {
    ctx.get_metadata = [](uint32_t id) -> std::string {
        return id < 4 ? R"({"year":2021})" : "";
    };
    Executor exec(ctx);
    auto result = exec.run(
        "SELECT * FROM nodes WHERE metadata[\"year\"] > 2020 AND community = 1");
    EXPECT_TRUE(result.success);
    auto* rows = std::get_if<std::vector<NodeRow>>(&result.data);
    ASSERT_NE(rows, nullptr);
    EXPECT_TRUE(rows->empty());  // "year" nodes are all community 0
}

// ---- SEARCH FILTER IN community (T2-15) --------------------------------------

/// Fixture extension: a small arena-backed HNSW index over 6 entities.
class CQLSearchFilterTest : public CQLExecutorTest {
protected:
    static constexpr std::size_t kDim = 8;

    void SetUp() override {
        CQLExecutorTest::SetUp();
        arena_opts.path = tmp.path();
        arena_opts.size_mb = 16;
        arena_opts.entity_capacity = 10'000;
        arena_opts.create_if_missing = true;
        arena = std::make_unique<HyperArena>(arena_opts);

        // Deterministic vectors: entity i has (i+1) in slot 0, zeros after.
        for (uint64_t i = 0; i < 6; ++i) {
            std::vector<float> v(kDim, 0.0f);
            v[0] = static_cast<float>(i) + 1.0f;
            vectors[EntityId{i}] = std::move(v);
        }
        auto get_vec = [this](EntityId eid) -> const float* {
            auto it = vectors.find(eid);
            return it == vectors.end() ? nullptr : it->second.data();
        };
        HNSWConfig cfg{
            .M = 8,
            .ef_construction = 50,
            .ef_search = 20,
            .max_layers = 4,
            .dim = static_cast<uint32_t>(kDim),
            .metric = simd::Metric::L2,
        };
        index = std::make_unique<HNSWIndex>(*arena, cfg, get_vec);
        index->seed(7);
        for (uint64_t i = 0; i < 6; ++i) {
            auto eid = arena->entities().allocate();
            ASSERT_TRUE(eid.has_value());
            auto r = index->insert(*eid);
            ASSERT_TRUE(r.has_value());
        }

        ctx.hnsw_index = index.get();
        ctx.embed_dim = static_cast<uint32_t>(kDim);
        ctx.embed_text = [this](std::string_view, std::span<float> out) -> bool {
            const auto& q = vectors[EntityId{0}];
            std::copy(q.begin(), q.end(), out.begin());
            return true;
        };
        // Entities 0..5 map straight onto graph nodes 0..5.
        ctx.entity_to_node = [](EntityId eid) -> uint32_t {
            return eid <= 5 ? static_cast<uint32_t>(eid) : kInvalidNode;
        };
    }

    TempFile tmp;
    ArenaOptions arena_opts{};
    std::unique_ptr<HyperArena> arena;
    std::map<EntityId, std::vector<float>> vectors;
    std::unique_ptr<HNSWIndex> index;
};

TEST_F(CQLSearchFilterTest, SearchReturnsAllEntities) {
    Executor exec(ctx);
    auto result = exec.run("SEARCH \"anything\" k=10");
    EXPECT_TRUE(result.success);
    auto* rows = std::get_if<std::vector<NodeRow>>(&result.data);
    ASSERT_NE(rows, nullptr);
    EXPECT_EQ(rows->size(), 6u);
}

TEST_F(CQLSearchFilterTest, SearchFilterKeepsCommunityOnly) {
    Executor exec(ctx);
    // Fixture labels: nodes 0-3 → 0, nodes 4-6 → 1.
    auto result = exec.run(
        "SEARCH \"anything\" k=10 FILTER IN community[1]");
    EXPECT_TRUE(result.success);
    auto* rows = std::get_if<std::vector<NodeRow>>(&result.data);
    ASSERT_NE(rows, nullptr);
    EXPECT_EQ(rows->size(), 2u);  // nodes 4 and 5 only
    for (auto& r : *rows) {
        EXPECT_EQ(r.community, 1u);
        EXPECT_GE(r.node_id, 4u);
    }
}

TEST_F(CQLSearchFilterTest, SearchFilterMayReturnFewerThanK) {
    Executor exec(ctx);
    // Community 2 holds only nodes 7-9, which have no entities here:
    // the post-filter drops every candidate.
    auto result = exec.run(
        "SEARCH \"anything\" k=10 FILTER IN community[2]");
    EXPECT_TRUE(result.success);
    auto* rows = std::get_if<std::vector<NodeRow>>(&result.data);
    ASSERT_NE(rows, nullptr);
    EXPECT_TRUE(rows->empty());
}

TEST_F(CQLSearchFilterTest, SearchFilterWithoutCommunitiesFails) {
    ctx.communities = nullptr;
    Executor exec(ctx);
    auto result = exec.run(
        "SEARCH \"anything\" k=10 FILTER IN community[0]");
    EXPECT_FALSE(result.success);
    EXPECT_NE(result.message.find("Run COMMUNITY first"), std::string::npos);
}

TEST_F(CQLExecutorTest, SearchWithoutHnswFails) {
    Executor exec(ctx);
    auto result = exec.run("SEARCH \"anything\" k=5");
    EXPECT_FALSE(result.success);
    EXPECT_NE(result.message.find("HNSW"), std::string::npos);
}

// ---- DESCRIBE (T2-15) --------------------------------------------------------

TEST_F(CQLExecutorTest, DescribeGraphOnly) {
    Executor exec(ctx);
    auto result = exec.run("DESCRIBE");
    EXPECT_TRUE(result.success);
    EXPECT_TRUE(std::holds_alternative<std::monostate>(result.data));
    EXPECT_NE(result.message.find("Schema:"), std::string::npos);
    EXPECT_NE(result.message.find("Graph: 10 nodes, 12 edges (undirected)"),
              std::string::npos);
    EXPECT_NE(result.message.find("Original"), std::string::npos);
    EXPECT_NE(result.message.find("Hallucinated"), std::string::npos);
    EXPECT_NE(result.message.find("Physarum"), std::string::npos);
    EXPECT_NE(result.message.find("Communities: 3 distinct labels"),
              std::string::npos);
    // No registry wired: the components section is omitted gracefully.
    EXPECT_EQ(result.message.find("Components:"), std::string::npos);
}

TEST_F(CQLExecutorTest, DescribeEmptyContextFails) {
    ExecutorContext empty_ctx;
    Executor exec(empty_ctx);
    auto result = exec.run("DESCRIBE");
    EXPECT_FALSE(result.success);
    EXPECT_NE(result.message.find("Nothing to describe"), std::string::npos);
}

TEST_F(CQLExecutorTest, DescribeWithArenaSchema) {
    TempFile tmp;
    ArenaOptions opts{};
    opts.path = tmp.path();
    opts.size_mb = 16;
    opts.entity_capacity = 10'000;
    opts.create_if_missing = true;
    HyperArena arena(opts);
    ASSERT_TRUE(systems::ensure_topology_component(arena).has_value());
    ASSERT_TRUE(systems::ensure_metadata_component(arena).has_value());
    for (int i = 0; i < 3; ++i)
        ASSERT_TRUE(arena.entities().allocate().has_value());

    auto* arena_raw = &arena;
    ctx.registry = &arena.components();
    ctx.entity_census = [arena_raw]() {
        return std::make_pair(arena_raw->entities().count(),
                              arena_raw->entities().capacity());
    };

    Executor exec(ctx);
    auto result = exec.run("DESCRIBE");
    EXPECT_TRUE(result.success);
    EXPECT_NE(result.message.find("Entities: 3 live / 10000 capacity"),
              std::string::npos);
    EXPECT_NE(result.message.find("Components:"), std::string::npos);
    EXPECT_NE(result.message.find("TopologyComponent"), std::string::npos);
    EXPECT_NE(result.message.find("MetadataRef"), std::string::npos);
    EXPECT_NE(result.message.find("3/10000 slots"), std::string::npos);
}

// ---- T2-15: MATCH -----------------------------------------------------------

TEST_F(CQLExecutorTest, MatchDirectedListsEveryHalfEdge) {
    Executor exec(ctx);
    auto result = exec.run("MATCH (n)-[r]->(m)");
    EXPECT_TRUE(result.success);
    EXPECT_NE(result.message.find("24 match(es)"), std::string::npos);
    auto* rows = std::get_if<std::vector<EdgeRow>>(&result.data);
    ASSERT_NE(rows, nullptr);
    EXPECT_EQ(rows->size(), 24u);  // 10 ring + 2 cross pairs, both directions
}

TEST_F(CQLExecutorTest, MatchUndirectedPairsOnce) {
    Executor exec(ctx);
    auto result = exec.run("MATCH (n)-[r]-(m)");
    EXPECT_TRUE(result.success);
    auto* rows = std::get_if<std::vector<EdgeRow>>(&result.data);
    ASSERT_NE(rows, nullptr);
    EXPECT_EQ(rows->size(), 12u);  // 10 ring + 2 cross pairs, each once
    for (const auto& r : *rows) {
        EXPECT_LE(r.source, r.target);  // lower endpoint first
        EXPECT_TRUE(graph.has_edge(r.source, r.target));
    }
}

TEST_F(CQLExecutorTest, MatchTypedEdgeFilter) {
    Executor exec(ctx);
    auto hall = exec.run("MATCH (a)-[e:Hallucinated]->(b)");
    EXPECT_TRUE(hall.success);
    auto* hrows = std::get_if<std::vector<EdgeRow>>(&hall.data);
    ASSERT_NE(hrows, nullptr);
    EXPECT_EQ(hrows->size(), 2u);  // 0-5, both directions

    auto phys = exec.run("MATCH (a)-[e:Physarum]-(b)");
    EXPECT_TRUE(phys.success);
    auto* prows = std::get_if<std::vector<EdgeRow>>(&phys.data);
    ASSERT_NE(prows, nullptr);
    EXPECT_EQ(prows->size(), 1u);
    EXPECT_EQ((*prows)[0].source, 2u);
    EXPECT_EQ((*prows)[0].target, 7u);
}

TEST_F(CQLExecutorTest, MatchWhereHasEdgeOneArg) {
    // The 1-arg form aliases connected_to(N) against the prefixed
    // variable's node: b.has_edge(5) keeps rows whose destination is
    // adjacent to node 5 (targets 0, 4, 6 — three rows arrive at 0,
    // two each at 4 and 6).
    Executor exec(ctx);
    auto result = exec.run("MATCH (a)-[e]->(b) WHERE b.has_edge(5)");
    EXPECT_TRUE(result.success);
    auto* rows = std::get_if<std::vector<EdgeRow>>(&result.data);
    ASSERT_NE(rows, nullptr);
    ASSERT_EQ(rows->size(), 7u);
    for (const auto& r : *rows) {
        EXPECT_TRUE(r.target == 4u || r.target == 6u || r.target == 0u);
        EXPECT_TRUE(graph.has_edge(r.target, 5u));
    }
}

TEST_F(CQLExecutorTest, MatchWhereHasEdgeTwoArgs) {
    // The 2-arg form is a constant pair test: true for every row or none.
    Executor exec(ctx);
    auto yes = exec.run(
        "MATCH (a)-[e:Hallucinated]->(b) WHERE has_edge(0, 5)");
    EXPECT_TRUE(yes.success);
    auto* yrows = std::get_if<std::vector<EdgeRow>>(&yes.data);
    ASSERT_NE(yrows, nullptr);
    EXPECT_EQ(yrows->size(), 2u);

    auto no = exec.run(
        "MATCH (a)-[e:Physarum]-(b) WHERE has_edge(1, 5)");
    EXPECT_TRUE(no.success);
    auto* nrows = std::get_if<std::vector<EdgeRow>>(&no.data);
    ASSERT_NE(nrows, nullptr);
    EXPECT_EQ(nrows->size(), 0u);
}

TEST_F(CQLExecutorTest, MatchWhereDegreeOnBoundVariable) {
    Executor exec(ctx);
    // Nodes of degree 3 are 0, 2, 5, 7; each contributes 3 half-edges.
    auto result = exec.run("MATCH (a)-[e]->(b) WHERE a.degree > 2");
    EXPECT_TRUE(result.success);
    EXPECT_NE(result.message.find("12 match(es)"), std::string::npos);
}

TEST_F(CQLExecutorTest, MatchLimit) {
    Executor exec(ctx);
    auto result = exec.run("MATCH (n)-[r]->(m) LIMIT 5");
    EXPECT_TRUE(result.success);
    auto* rows = std::get_if<std::vector<EdgeRow>>(&result.data);
    ASSERT_NE(rows, nullptr);
    EXPECT_EQ(rows->size(), 5u);
}

TEST_F(CQLExecutorTest, HasEdgePredicateOneArgAliasesConnectedTo) {
    Executor exec(ctx);
    auto via_alias = exec.run("SELECT * FROM nodes WHERE has_edge(5)");
    EXPECT_TRUE(via_alias.success);
    auto* arows = std::get_if<std::vector<NodeRow>>(&via_alias.data);
    ASSERT_NE(arows, nullptr);
    ASSERT_EQ(arows->size(), 3u);  // 0, 4, 6

    auto via_original = exec.run(
        "SELECT * FROM nodes WHERE connected_to(5)");
    EXPECT_TRUE(via_original.success);
    auto* orows = std::get_if<std::vector<NodeRow>>(&via_original.data);
    ASSERT_NE(orows, nullptr);
    ASSERT_EQ(orows->size(), 3u);
    for (std::size_t i = 0; i < 3; ++i) {
        EXPECT_EQ((*arows)[i].node_id, (*orows)[i].node_id);
    }
}

TEST_F(CQLExecutorTest, HasEdgePredicateTwoArgsConstantPair) {
    Executor exec(ctx);
    auto yes = exec.run("SELECT * FROM nodes WHERE has_edge(0, 5)");
    EXPECT_TRUE(yes.success);
    auto* yrows = std::get_if<std::vector<NodeRow>>(&yes.data);
    ASSERT_NE(yrows, nullptr);
    EXPECT_EQ(yrows->size(), 10u);  // constant true: every row

    auto no = exec.run("SELECT * FROM nodes WHERE has_edge(1, 5)");
    EXPECT_TRUE(no.success);
    auto* nrows = std::get_if<std::vector<NodeRow>>(&no.data);
    ASSERT_NE(nrows, nullptr);
    EXPECT_EQ(nrows->size(), 0u);   // constant false: no row
}

// ---- T2-15: EXPORT round-trips -------------------------------------------------

TEST_F(CQLExecutorTest, ExportEdgesCsvRoundTrip) {
    TempFile out(".csv");
    const std::string q =
        "EXPORT SELECT * FROM edges INTO \"" + out.string() + "\"";
    Executor exec(ctx);
    auto result = exec.run(q);
    EXPECT_TRUE(result.success);
    EXPECT_NE(result.message.find("Exported 12 row(s)"), std::string::npos);

    std::ifstream in(out.path());
    ASSERT_TRUE(in.good());
    std::string header;
    ASSERT_TRUE(std::getline(in, header));
    EXPECT_EQ(header, "source,target,weight,conductivity,type,key,suppressed,assertions");

    std::size_t rows = 0;
    std::string line;
    while (std::getline(in, line)) {
        if (line.empty()) continue;
        ++rows;
        // Edge cells never need quoting (numbers + type names), so a plain
        // comma split is exact.
        std::vector<std::string> cells;
        std::size_t pos = 0;
        while (true) {
            const auto comma = line.find(',', pos);
            if (comma == std::string::npos) {
                cells.push_back(line.substr(pos));
                break;
            }
            cells.push_back(line.substr(pos, comma - pos));
            pos = comma + 1;
        }
        ASSERT_EQ(cells.size(), 8u);
        EXPECT_EQ(cells[5].size(), 16u);  // the relation key in hex
        const auto s = static_cast<uint32_t>(std::stoul(cells[0]));
        const auto t = static_cast<uint32_t>(std::stoul(cells[1]));
        EXPECT_LE(s, t);
        EXPECT_TRUE(graph.has_edge(s, t));
        EXPECT_TRUE(graph.has_edge(t, s));
        EXPECT_TRUE(cells[4] == "Original" || cells[4] == "HNSW" ||
                    cells[4] == "Hallucinated" ||
                    cells[4] == "Physarum" || cells[4] == "Manual");
    }
    EXPECT_EQ(rows, 12u);
}

TEST_F(CQLExecutorTest, ExportNodesJsonRoundTrip) {
    TempFile out(".json");
    const std::string q =
        "EXPORT SELECT * FROM nodes INTO \"" + out.string() + "\"";
    Executor exec(ctx);
    auto result = exec.run(q);
    EXPECT_TRUE(result.success);
    EXPECT_NE(result.message.find("Exported 10 row(s)"), std::string::npos);

    std::ifstream in(out.path());
    ASSERT_TRUE(in.good());
    std::string payload((std::istreambuf_iterator<char>(in)),
                        std::istreambuf_iterator<char>());
    EXPECT_NE(payload.find("\"success\":true"), std::string::npos);
    EXPECT_NE(payload.find(
                  "\"columns\":[\"node_id\",\"degree\",\"community\","
                  "\"ch_score\",\"text_snippet\",\"ref\"]"),
              std::string::npos);
    // Compact rows: "[0,2,0,...]", so the row count is one more than the
    // number of "],[" joins.
    std::size_t joins = 0;
    for (std::size_t pos = 0;
         (pos = payload.find("],[", pos)) != std::string::npos;
         pos += 3) {
        ++joins;
    }
    EXPECT_EQ(joins + 1, 10u);
}

TEST_F(CQLExecutorTest, ExportUnwritablePathFails) {
    Executor exec(ctx);
    auto result = exec.run(
        "EXPORT SELECT * FROM nodes INTO \"/nonexistent-dir/out.csv\"");
    EXPECT_FALSE(result.success);
    EXPECT_NE(result.message.find("cannot write"), std::string::npos);
}

// An export is written beside its target and renamed over it: one that
// cannot finish leaves the previous file whole, and none leaves a temporary.
TEST_F(CQLExecutorTest, AnExportThatCannotFinishLeavesThePreviousFileWhole) {
    if (::geteuid() == 0) GTEST_SKIP() << "permissions do not bind root";
    const auto dir = std::filesystem::temp_directory_path() /
                     ("aprn-export-atomic-" + std::to_string(::getpid()));
    std::filesystem::remove_all(dir);
    std::filesystem::create_directories(dir);
    const auto path = dir / "nodes.csv";
    Executor exec(ctx);
    const std::string q = "EXPORT SELECT * FROM nodes INTO \"" + path.string() + "\"";
    ASSERT_TRUE(exec.run(q).success);
    std::size_t entries = 0;
    for ([[maybe_unused]] const auto& e : std::filesystem::directory_iterator(dir)) ++entries;
    EXPECT_EQ(entries, 1u);
    const auto slurp = [&] {
        std::ifstream in(path, std::ios::binary);
        return std::string((std::istreambuf_iterator<char>(in)), {});
    };
    const std::string before = slurp();
    ASSERT_FALSE(before.empty());
    std::filesystem::permissions(dir, std::filesystem::perms::owner_read | std::filesystem::perms::owner_exec);
    auto again = exec.run("EXPORT SELECT * FROM nodes LIMIT 1 INTO \"" + path.string() + "\"");
    std::filesystem::permissions(dir, std::filesystem::perms::owner_all);
    EXPECT_FALSE(again.success);
    EXPECT_EQ(slurp(), before);
    std::filesystem::remove_all(dir);
}

// ---- T2-15: DML refusal without hooks (the default read-only session) -------------

TEST_F(CQLExecutorTest, DmlRefusedWithoutHooks) {
    Executor exec(ctx);
    for (const char* q : {
        "LINK 0 1",
        "UNLINK 0 1",
        "DELETE 0",
        "INSERT NODE \"text\"",
        "UPDATE 0 SET TAG \"x\"",
        "LOAD \"whatever.txt\"",
    }) {
        auto result = exec.run(q);
        EXPECT_FALSE(result.success) << q;
        EXPECT_EQ(result.message,
                  "arena opened read-only: use --write to enable DML") << q;
    }
}

// ---- T2-15: DML against a real writable ArenaSession ---------------------------

/// Fixture for the session-backed DML/LOAD tests: one temp arena holding
/// two seed entities (one JSONL run), opened per test as a writable
/// ArenaSession with the DML hooks wired exactly like `aprn cql --write`.
class CQLDmlTest : public ::testing::Test {
protected:
    static constexpr uint32_t kDim = 16;

    void SetUp() override {
        core::ArenaOptions opts;
        opts.path = arena_file_.path();
        opts.size_mb = 16;
        opts.entity_capacity = 10'000;
        opts.create_if_missing = true;
        arena_ = std::make_unique<core::HyperArena>(opts);

        // Two JSONL lines → two documents → two chunks → entities 0 and 1.
        TempFile doc(".jsonl");
        {
            std::ofstream out(doc.path());
            out << "{\"text\": \"first seeded document body, long enough\"}\n"
                << "{\"text\": \"second seeded document body, long enough\"}\n";
        }
        auto embedder =
            std::make_unique<systems::StubEmbeddingProvider>(kDim, 7);
        systems::IngestConfig cfg;
        cfg.graph_k = 4;
        // The seeding stub and the LOAD callback below stand in for one
        // model: declared on both runs, or ING-04 refuses the mix.
        cfg.embed_model = kFixtureModel;
        systems::IngestPipeline pipeline(*arena_, std::move(embedder), cfg);
        ASSERT_TRUE(pipeline.ingest_file(doc.path()).has_value());
        arena_->flush();
    }

    static constexpr const char* kFixtureModel = "test/fixture-model";

    /// Deterministic in-process embeddings for LOAD / INSERT-without-VECTOR.
    static bool fill_vector(std::string_view text, std::span<float> out) {
        for (std::size_t i = 0; i < out.size(); ++i) {
            out[i] = 0.01f * static_cast<float>((i % 7) + 1) +
                   0.001f * static_cast<float>(text.size() % 5);
        }
        return true;
    }

    /// Wire the DML hooks the same way `aprn cql --write` does (main.cpp's
    /// wire_mutation_hooks, mirrored here because tests cannot reach the
    /// CLI's anonymous namespace).
    static void wire_hooks(query::ExecutorContext& ctx,
                           ArenaSession& session) {
        ctx.link = [&session](EntityId a, EntityId b, float weight,
                               uint8_t type)
            -> ExecutorContext::MutationResult {
            return systems::link_typed(session, a, b, weight, type);
        };
        ctx.unlink = [&session](EntityId a, EntityId b, int type)
            -> ExecutorContext::MutationResult {
            if (type == ExecutorContext::kUnlinkAll) return systems::unlink(session, a, b);
            return systems::unlink_relation(session, a, b, static_cast<uint8_t>(type));
        };
        ctx.delete_entity = [&session](EntityId id) -> ExecutorContext::MutationResult {
            return systems::delete_entity(session, id);
        };
        ctx.insert_node = [&session](
            const std::string& text, const std::vector<float>& vector,
            bool has_vector, const std::string& metadata,
            bool has_metadata)
            -> std::expected<EntityId, std::string> {
            return session.insert_node(text, vector, has_vector, metadata,
                                       has_metadata);
        };
        ctx.load = [&session](const std::string& path,
                              const std::string& label,
                              const std::string& mapping_path, bool has_dim,
                              uint32_t dim, const core::OpControl& control)
            -> ExecutorContext::MutationResult {
            return session.load_file(path, label, mapping_path, has_dim, dim, control);
        };
        ctx.set_metadata = [&session](EntityId id,
                                     const std::string& json) -> ExecutorContext::MutationResult {
            return systems::edit_meta(session, id, json);
        };
        ctx.set_tag = [&session](EntityId id,
                                const std::string& tag) -> ExecutorContext::MutationResult {
            return systems::set_tags(
                session, id, std::span<const std::string>{&tag, 1});
        };
        ctx.add_note = [&session](EntityId id,
                                const std::string& note) -> ExecutorContext::MutationResult {
            return systems::add_note(session, id, note);
        };
    }

    /// Writable session (deterministic embeddings) with the hooks wired.
    std::optional<ArenaSession> open_writable() {
        ArenaSession::Options opts;
        opts.read_only = false;
        opts.embed_fn = &fill_vector;
        opts.embed_model = kFixtureModel;
        auto session = ArenaSession::open(arena_file_.string(), opts);
        if (session) {
            wire_hooks(session->executor_context(), *session);
        }
        return session;
    }

    /// Whole provenance log written beside the arena so far.
    std::string provenance_log() const {
        std::ifstream in(arena_file_.string() + ".log");
        return std::string((std::istreambuf_iterator<char>(in)),
                        std::istreambuf_iterator<char>());
    }

    TempFile arena_file_;
    std::unique_ptr<core::HyperArena> arena_;
};

TEST_F(CQLDmlTest, DmlFlowWithProvenance) {
    auto session = open_writable();
    ASSERT_TRUE(session.has_value());
    Executor exec(session->executor_context());

    // LINK (default Manual) + typed LINK.
    auto link = exec.run("LINK 0 1 WEIGHT 2");
    EXPECT_TRUE(link.success);
    EXPECT_NE(link.message.find("linked 0 <-> 1"), std::string::npos);
    EXPECT_NE(link.message.find("Manual"), std::string::npos);

    auto man = exec.run("MATCH (a)-[e:Manual]-(b)");
    ASSERT_TRUE(man.success);
    ASSERT_EQ(std::get_if<std::vector<EdgeRow>>(&man.data)->size(), 1u);

    auto typed = exec.run("LINK 0 1 TYPE Physarum WEIGHT 3");
    EXPECT_TRUE(typed.success);
    EXPECT_NE(typed.message.find("Physarum"), std::string::npos);
    // GRA-01: the Physarum relation coexists under the Manual link, and a
    // typed MATCH still finds it, naming the relation above it.
    auto phy = exec.run("MATCH (a)-[e:Physarum]-(b)");
    ASSERT_TRUE(phy.success);
    const auto* phy_rows = std::get_if<std::vector<EdgeRow>>(&phy.data);
    ASSERT_EQ(phy_rows->size(), 1u);
    EXPECT_EQ(phy_rows->front().suppressed, "by Manual");

    // INSERT: plain, then with explicit metadata.
    auto ins = exec.run("INSERT NODE \"inserted by cql\"");
    EXPECT_TRUE(ins.success);
    EXPECT_NE(ins.message.find("Inserted node 2"), std::string::npos);

    auto ins_meta = exec.run(
        "INSERT NODE \"with metadata\" METADATA \"{\\\"origin\\\":\\\"cql\\\"}\"");
    EXPECT_TRUE(ins_meta.success);
    EXPECT_NE(ins_meta.message.find("Inserted node 3"), std::string::npos);

    auto all = exec.run("SELECT * FROM nodes");
    ASSERT_TRUE(all.success);
    ASSERT_EQ(std::get_if<std::vector<NodeRow>>(&all.data)->size(), 4u);

    auto tagged = exec.run(
        "SELECT * FROM nodes WHERE metadata[\"origin\"] = \"cql\"");
    ASSERT_TRUE(tagged.success);
    ASSERT_EQ(std::get_if<std::vector<NodeRow>>(&tagged.data)->size(), 1u);

    // UPDATE of all three kinds.
    EXPECT_TRUE(exec.run("UPDATE 2 SET TAG \"curated\"").success);
    EXPECT_TRUE(exec.run("UPDATE 2 SET NOTE \"first note\"").success);
    EXPECT_TRUE(
        exec.run("UPDATE 2 SET METADATA \"{\\\"edited\\\": true}\"").success);

    // UNLINK removes only the Manual relation (what LINK added): the
    // Physarum and HNSW relations underneath remain, Physarum visible (spec GRA-04,
    // review 7fea3c6 finding 07).
    auto manual_only = exec.run("UNLINK 0 1");
    ASSERT_TRUE(manual_only.success) << manual_only.message;
    EXPECT_NE(manual_only.message.find("2 other relation(s) remain"), std::string::npos)
        << manual_only.message;
    {
        auto m = exec.run("MATCH (a)-[e:Manual]-(b)");
        ASSERT_EQ(std::get_if<std::vector<EdgeRow>>(&m.data)->size(), 0u);
        auto p = exec.run("MATCH (a)-[e:Physarum]-(b)");
        const auto* rows = std::get_if<std::vector<EdgeRow>>(&p.data);
        ASSERT_EQ(rows->size(), 1u);
        // Visible again, over the HNSW edge INSERT's neighbour pass added.
        EXPECT_EQ(rows->front().suppressed, "HNSW");
    }
    EXPECT_FALSE(exec.run("UNLINK 0 1 TYPE Nonsense").success);

    // UNLINK ... ALL severs every (0,1) half-edge of every type.
    EXPECT_TRUE(exec.run("LINK 0 1").success);
    auto un = exec.run("UNLINK 0 1 ALL");
    EXPECT_TRUE(un.success);
    EXPECT_NE(un.message.find("unlinked 0 <-> 1"), std::string::npos);
    for (const char* q : {"MATCH (a)-[e:Manual]-(b)",
                        "MATCH (a)-[e:Physarum]-(b)"}) {
        auto gone = exec.run(q);
        ASSERT_TRUE(gone.success);
        ASSERT_EQ(std::get_if<std::vector<EdgeRow>>(&gone.data)->size(), 0u);
    }

    // DELETE (the highest id, so the live set stays contiguous).
    auto del = exec.run("DELETE 3");
    EXPECT_TRUE(del.success);
    auto after = exec.run("SELECT * FROM nodes");
    ASSERT_TRUE(after.success);
    ASSERT_EQ(std::get_if<std::vector<NodeRow>>(&after.data)->size(), 3u);

    // Provenance log: one line per mutating op, ops in run order.
    const std::string log = provenance_log();
    EXPECT_NE(log.find("\"op\":\"link\""), std::string::npos);
    EXPECT_NE(log.find("\"op\":\"insert\""), std::string::npos);
    EXPECT_NE(log.find("\"chars\":15"), std::string::npos);
    EXPECT_NE(log.find("\"op\":\"tag\""), std::string::npos);
    EXPECT_NE(log.find("\"op\":\"note\""), std::string::npos);
    EXPECT_NE(log.find("\"op\":\"edit-meta\""), std::string::npos);
    EXPECT_NE(log.find("\"op\":\"unlink\""), std::string::npos);
    EXPECT_NE(log.find("\"op\":\"delete\""), std::string::npos);
}

TEST_F(CQLDmlTest, ReadOnlySessionRefusesDml) {
    // read-only open + no hooks: the CLI default. Every DML statement and
    // LOAD reports the pinned error.
    ArenaSession::Options opts;
    opts.read_only = true;
    auto session = ArenaSession::open(arena_file_.string(), opts);
    ASSERT_TRUE(session.has_value());
    Executor exec(session->executor_context());
    auto result = exec.run("LINK 0 1");
    EXPECT_FALSE(result.success);
    EXPECT_EQ(result.message,
              "arena opened read-only: use --write to enable DML");
}

TEST_F(CQLDmlTest, LinkUnknownTypeRejected) {
    auto session = open_writable();
    ASSERT_TRUE(session.has_value());
    Executor exec(session->executor_context());
    auto result = exec.run("LINK 0 1 TYPE Bogus");
    EXPECT_FALSE(result.success);
    EXPECT_NE(result.message.find("Unknown edge type 'Bogus'"),
              std::string::npos);
}

TEST_F(CQLDmlTest, LoadCsvWithMapping) {
    // A 2-row CSV + a mapping TOML in the temp directory.
    TempFile csv(".csv");
    {
        std::ofstream out(csv.path());
        out << "id,body,author\n"
            << "1,first csvrow body for the mapping load test,alice\n"
            << "2,second csvrow body for the mapping load test,bob\n";
    }
    TempFile map(".toml");
    {
        std::ofstream out(map.path());
        out << "[mapping]\n"
            << "text_column = \"body\"\n"
            << "metadata_columns = [\"author\"]\n";
    }

    auto session = open_writable();
    ASSERT_TRUE(session.has_value());
    Executor exec(session->executor_context());
    auto result = exec.run(
        "LOAD \"" + csv.string() + "\" AS extra MAPPING \"" +
        map.string() + "\" DIM " + std::to_string(kDim));
    EXPECT_TRUE(result.success) << result.message;
    EXPECT_NE(result.message.find("loaded 2 document(s)"), std::string::npos);
    EXPECT_NE(result.message.find("2 chunk(s), 2 entities added"),
              std::string::npos);
    EXPECT_NE(result.message.find("as 'extra'"), std::string::npos);

    auto count = exec.run("SELECT COUNT(*) FROM nodes");
    EXPECT_TRUE(count.success);
    EXPECT_NE(count.message.find("4"), std::string::npos);

    // The merged texts are queryable, and the mapping's metadata survived.
    auto texts = exec.run(
        "SELECT * FROM nodes WHERE text CONTAINS \"csvrow\"");
    ASSERT_TRUE(texts.success);
    ASSERT_EQ(std::get_if<std::vector<NodeRow>>(&texts.data)->size(), 2u);

    auto authors = exec.run(
        "SELECT * FROM nodes WHERE metadata[\"author\"] = \"alice\"");
    ASSERT_TRUE(authors.success);
    ASSERT_EQ(std::get_if<std::vector<NodeRow>>(&authors.data)->size(), 1u);

    const std::string log = provenance_log();
    EXPECT_NE(log.find("\"op\":\"load\""), std::string::npos);
    EXPECT_NE(log.find("\"label\":\"extra\""), std::string::npos);
    EXPECT_NE(log.find("\"documents\":2"), std::string::npos);
    EXPECT_NE(log.find("\"chunks\":2"), std::string::npos);
    EXPECT_NE(log.find("\"entities\":2"), std::string::npos);
}

// ARC-03: LOAD gets the statement's stop token; a stop before the
// pipeline publishes leaves the session and arena as they were.
TEST_F(CQLDmlTest, LoadStoppedLeavesTheArenaUnchanged) {
    TempFile csv(".csv");
    {
        std::ofstream out(csv.path());
        out << "id,body\n"
            << "1,first stopped load row\n"
            << "2,second stopped load row\n";
    }
    auto session = open_writable();
    ASSERT_TRUE(session.has_value());
    std::stop_source src;
    src.request_stop();
    session->executor_context().stop = src.get_token();
    Executor exec(session->executor_context());
    auto result = exec.run("LOAD \"" + csv.string() + "\" DIM " + std::to_string(kDim));
    EXPECT_FALSE(result.success);
    EXPECT_NE(result.message.find("ingest stopped (cancelled)"), std::string::npos)
        << result.message;
    EXPECT_EQ(result.status, Status::Canceled);

    session->executor_context().stop = {};
    Executor fresh(session->executor_context());
    auto count = fresh.run("SELECT COUNT(*) FROM nodes");
    ASSERT_TRUE(count.success);
    EXPECT_NE(count.message.find("2"), std::string::npos) << count.message;
    EXPECT_EQ(provenance_log().find("\"op\":\"load\""), std::string::npos);
}

TEST_F(CQLDmlTest, LoadDimMismatchRejected) {
    TempFile csv(".csv");
    {
        std::ofstream out(csv.path());
        out << "id,body\n1,some body text that is long enough to chunk\n";
    }

    auto session = open_writable();
    ASSERT_TRUE(session.has_value());
    Executor exec(session->executor_context());
    auto result = exec.run(
        "LOAD \"" + csv.string() + "\" DIM 32");
    EXPECT_FALSE(result.success);
    EXPECT_NE(result.message.find(
                  "embedding dimension 32 does not match arena "
                  "embedding dimension 16"),
              std::string::npos);
}

TEST_F(CQLDmlTest, LoadMissingFileRejected) {
    auto session = open_writable();
    ASSERT_TRUE(session.has_value());
    Executor exec(session->executor_context());
    auto result = exec.run("LOAD \"/nonexistent/path/doc.txt\"");
    EXPECT_FALSE(result.success);
    EXPECT_NE(result.message.find("not a readable file"),
              std::string::npos);
}

TEST_F(CQLDmlTest, InsertEmptyTextRejected) {
    auto session = open_writable();
    ASSERT_TRUE(session.has_value());
    Executor exec(session->executor_context());
    auto result = exec.run("INSERT NODE \"\"");
    EXPECT_FALSE(result.success);
    EXPECT_EQ(result.message, "INSERT NODE text must not be empty");
}

TEST_F(CQLDmlTest, DmlUnknownNodeRejected) {
    // A node id with no live entity must fail with a clear message, not
    // leak the invalid-entity sentinel into Curation's diagnostics.
    auto session = open_writable();
    ASSERT_TRUE(session.has_value());
    Executor exec(session->executor_context());

    auto link = exec.run("LINK 0 999");
    EXPECT_FALSE(link.success);
    EXPECT_EQ(link.message, "no such node: 999");

    auto unlink = exec.run("UNLINK 0 999");
    EXPECT_FALSE(unlink.success);
    EXPECT_EQ(unlink.message, "no such node: 999");

    auto del = exec.run("DELETE 999");
    EXPECT_FALSE(del.success);
    EXPECT_EQ(del.message, "no such node: 999");

    auto update = exec.run("UPDATE 999 SET TAG \"x\"");
    EXPECT_FALSE(update.success);
    EXPECT_EQ(update.message, "no such node: 999");
}

// ---- T3: SUBGRAPH (k-hop neighborhood, Apeiron-Viz spec §5.2) -------------------

TEST_F(CQLExecutorTest, SubgraphDefaultDepthOne) {
    Executor exec(ctx);
    auto result = exec.run("SUBGRAPH 3");
    EXPECT_TRUE(result.success);
    auto* sg = std::get_if<SubgraphResult>(&result.data);
    ASSERT_NE(sg, nullptr);
    // Ring neighbors of 3: 2 and 4 only.
    std::set<uint32_t> ids;
    for (auto& n : sg->nodes) ids.insert(n.node_id);
    EXPECT_EQ(ids, (std::set<uint32_t>{2, 3, 4}));
    EXPECT_EQ(sg->edges.size(), 2u);
}

TEST_F(CQLExecutorTest, SubgraphDepthOneHubNode) {
    Executor exec(ctx);
    auto result = exec.run("SUBGRAPH 0 depth=1");
    EXPECT_TRUE(result.success);
    auto* sg = std::get_if<SubgraphResult>(&result.data);
    ASSERT_NE(sg, nullptr);
    // Node 0 touches 1, 9 (ring) and 5 (hallucinated).
    std::set<uint32_t> ids;
    for (auto& n : sg->nodes) ids.insert(n.node_id);
    EXPECT_EQ(ids, (std::set<uint32_t>{0, 1, 5, 9}));
    EXPECT_EQ(sg->edges.size(), 3u);
}

TEST_F(CQLExecutorTest, SubgraphDepthTwo) {
    Executor exec(ctx);
    auto result = exec.run("SUBGRAPH 0 depth=2");
    EXPECT_TRUE(result.success);
    auto* sg = std::get_if<SubgraphResult>(&result.data);
    ASSERT_NE(sg, nullptr);
    // 2 hops from 0: the ring wing plus the hallucinated bridge.
    // Nodes 3 and 7 stay outside.
    std::set<uint32_t> ids;
    for (auto& n : sg->nodes) ids.insert(n.node_id);
    EXPECT_EQ(ids, (std::set<uint32_t>{0, 1, 2, 4, 5, 6, 8, 9}));
    EXPECT_EQ(sg->edges.size(), 7u);
}

TEST_F(CQLExecutorTest, SubgraphDeepRadiusReachesEverything) {
    Executor exec(ctx);
    // A depth beyond the diameter is not an error: it returns the
    // whole connected component.
    auto result = exec.run("SUBGRAPH 0 depth=50");
    EXPECT_TRUE(result.success);
    auto* sg = std::get_if<SubgraphResult>(&result.data);
    ASSERT_NE(sg, nullptr);
    EXPECT_EQ(sg->nodes.size(), 10u);
    EXPECT_EQ(sg->edges.size(), 12u);
}

TEST_F(CQLExecutorTest, SubgraphRowsCarryDegreeAndCommunity) {
    Executor exec(ctx);
    auto result = exec.run("SUBGRAPH 3");
    ASSERT_TRUE(result.success);
    auto* sg = std::get_if<SubgraphResult>(&result.data);
    ASSERT_NE(sg, nullptr);
    ASSERT_EQ(sg->nodes.size(), 3u);
    // Fixture communities: {0,0,0,0,1,1,1,2,2,2} → node 3 is in 0,
    // nodes 2 in 0, node 4 in 1.
    for (auto& n : sg->nodes) {
        EXPECT_EQ(n.degree, graph.degree(n.node_id));
        EXPECT_EQ(n.community, communities[n.node_id]);
    }
}

TEST_F(CQLExecutorTest, SubgraphEdgeRowShape) {
    Executor exec(ctx);
    auto result = exec.run("SUBGRAPH 2 depth=2");
    ASSERT_TRUE(result.success);
    auto* sg = std::get_if<SubgraphResult>(&result.data);
    ASSERT_NE(sg, nullptr);
    // Undirected pairs once, lower endpoint first — the FROM edges rule.
    for (auto& e : sg->edges) {
        EXPECT_LE(e.source, e.target);
        EXPECT_TRUE(graph.has_edge(e.source, e.target));
    }
    // The physarum bridge 2-7 is inside this radius.
    bool saw_bridge = false;
    for (auto& e : sg->edges)
        if (e.source == 2 && e.target == 7) saw_bridge = true;
    EXPECT_TRUE(saw_bridge);
}

TEST_F(CQLExecutorTest, SubgraphUnknownNodeRejected) {
    Executor exec(ctx);
    auto result = exec.run("SUBGRAPH 99");
    EXPECT_FALSE(result.success);
    EXPECT_NE(result.message.find("Node out of range"), std::string::npos);
    EXPECT_NE(result.message.find("10 nodes"), std::string::npos);
}

TEST_F(CQLExecutorTest, SubgraphParseErrorForZeroDepth) {
    Executor exec(ctx);
    auto result = exec.run("SUBGRAPH 0 depth=0");
    EXPECT_FALSE(result.success);
    EXPECT_NE(result.message.find("depth must be an integer of at least 1"),
              std::string::npos);
}

TEST_F(CQLExecutorTest, SubgraphWithoutGraphRejected) {
    ExecutorContext empty;
    Executor exec(empty);
    auto result = exec.run("SUBGRAPH 0");
    EXPECT_FALSE(result.success);
    EXPECT_EQ(result.message, "No graph loaded");
}

TEST_F(CQLExecutorTest, SubgraphFormatTextAndJson) {
    Executor exec(ctx);
    auto result = exec.run("SUBGRAPH 3");
    ASSERT_TRUE(result.success);
    // Text: a node table then an edge table under one message.
    EXPECT_NE(result.format().find("NODE"), std::string::npos);
    EXPECT_NE(result.format().find("SRC"), std::string::npos);
    // JSON: columns nodes/edges with nested row arrays.
    EXPECT_NE(result.format_json().find(
                  "\"columns\":[\"nodes\",\"edges\"]"),
              std::string::npos);
    EXPECT_NE(result.format_json().find("\"success\":true"), std::string::npos);
}

// ---- T3: LAYOUT (force layout, Apeiron-Viz spec §5.3) ------------------------

TEST_F(CQLExecutorTest, LayoutBasicRows) {
    Executor exec(ctx);
    auto result = exec.run("LAYOUT");
    EXPECT_TRUE(result.success);
    auto* lr = std::get_if<LayoutResult>(&result.data);
    ASSERT_NE(lr, nullptr);
    ASSERT_EQ(lr->positions.size(), 10u);

    std::vector<uint32_t> ids;
    ids.reserve(lr->positions.size());
    float x0 = lr->positions.empty() ? 0.0f : lr->positions[0].x;
    float y0 = lr->positions.empty() ? 0.0f : lr->positions[0].y;
    bool distinct = false;
    for (auto& p : lr->positions) {
        ids.push_back(p.node_id);
        // ForceLayout clamps positions into [0, width] × [0, height].
        EXPECT_GE(p.x, 0.0f);
        EXPECT_LE(p.x, 200.0f);
        EXPECT_GE(p.y, 0.0f);
        EXPECT_LE(p.y, 200.0f);
        if (p.x != x0 || p.y != y0) distinct = true;
    }
    std::sort(ids.begin(), ids.end());
    for (uint32_t i = 0; i < 10; ++i) EXPECT_EQ(ids[i], i);
    EXPECT_TRUE(distinct);  // all-coincident positions would be a bug
    EXPECT_NE(result.message.find("algorithm=fr"), std::string::npos);
    EXPECT_EQ(result.message.find("theta="), std::string::npos);
}

TEST_F(CQLExecutorTest, LayoutDeterministicSameGraphSameParams) {
    Executor exec_a(ctx);
    Executor exec_b(ctx);
    auto ra = exec_a.run("LAYOUT iterations=40");
    auto rb = exec_b.run("LAYOUT iterations=40");
    ASSERT_TRUE(ra.success);
    ASSERT_TRUE(rb.success);
    auto* la = std::get_if<LayoutResult>(&ra.data);
    auto* lb = std::get_if<LayoutResult>(&rb.data);
    ASSERT_NE(la, nullptr);
    ASSERT_NE(lb, nullptr);
    ASSERT_EQ(la->positions.size(), lb->positions.size());
    for (std::size_t i = 0; i < la->positions.size(); ++i) {
        EXPECT_EQ(la->positions[i].node_id, lb->positions[i].node_id);
        EXPECT_EQ(la->positions[i].x, lb->positions[i].x);
        EXPECT_EQ(la->positions[i].y, lb->positions[i].y);
    }
}

TEST_F(CQLExecutorTest, LayoutBarnesHut) {
    Executor exec(ctx);
    auto result = exec.run("LAYOUT algorithm=bh iterations=30 theta=0.9");
    EXPECT_TRUE(result.success);
    auto* lr = std::get_if<LayoutResult>(&result.data);
    ASSERT_NE(lr, nullptr);
    EXPECT_EQ(lr->positions.size(), 10u);
    EXPECT_NE(result.message.find("algorithm=bh"), std::string::npos);
    EXPECT_NE(result.message.find("theta="), std::string::npos);
}

TEST_F(CQLExecutorTest, LayoutIterationsRespected) {
    Executor exec(ctx);
    auto result = exec.run("LAYOUT iterations=5");
    EXPECT_TRUE(result.success);
    EXPECT_NE(result.message.find("iterations=5"), std::string::npos);
}

TEST_F(CQLExecutorTest, LayoutEmptyGraphRejected) {
    Graph empty;
    ExecutorContext c2;
    c2.graph = &empty;
    Executor exec(c2);
    auto result = exec.run("LAYOUT");
    EXPECT_FALSE(result.success);
    EXPECT_EQ(result.message, "Need at least 1 node for layout");
}

TEST_F(CQLExecutorTest, LayoutWithoutGraphRejected) {
    ExecutorContext empty;
    Executor exec(empty);
    auto result = exec.run("LAYOUT");
    EXPECT_FALSE(result.success);
    EXPECT_EQ(result.message, "No graph loaded");
}

// ---- T3: EXPORT SNAPSHOT (session hook, Apeiron-Viz spec §5.1) --------------

TEST_F(CQLExecutorTest, SnapshotExportStubSuccess) {
    TempFile marker(".aprn-snap");
    std::string seen_path, seen_format;
    bool seen_layout = false, seen_persistence = false, seen_mapper = false;
    int calls = 0;
    ctx.export_snapshot =
        [&](const std::string& path, const std::string& format,
            bool layout, const core::GraphSnapshot::Results& results) -> ExecutorContext::MutationResult {
        ++calls;
        seen_path = path;
        seen_format = format;
        seen_layout = layout;
        seen_persistence = results.persistence != nullptr;
        seen_mapper = results.mapper != nullptr;
        std::ofstream out(path, std::ios::binary | std::ios::trunc);
        out << "aprn-snap-stub";
        return "Snapshot written to " + path + " (" + format + ")";
    };
    Executor exec(ctx);
    auto result = exec.run(
        "EXPORT SNAPSHOT INTO \"" + marker.string() + "\"");
    EXPECT_TRUE(result.success);
    EXPECT_EQ(calls, 1);
    EXPECT_EQ(seen_path, marker.string());
    EXPECT_EQ(seen_format, "msgpack");
    EXPECT_TRUE(seen_layout);
    EXPECT_FALSE(seen_persistence);
    EXPECT_FALSE(seen_mapper);
    EXPECT_NE(result.message.find("Snapshot written to"), std::string::npos);

    std::ifstream in(marker.path());
    ASSERT_TRUE(in.good());
}

TEST_F(CQLExecutorTest, SnapshotExportStubReceivesAllFlags) {
    TempFile out(".aprn-snap.json");
    std::string seen_format;
    bool seen_layout = false, seen_persistence = false, seen_mapper = false;
    ctx.export_snapshot =
        [&](const std::string&, const std::string& format,
            bool layout, const core::GraphSnapshot::Results& results) -> ExecutorContext::MutationResult {
        seen_format = format;
        seen_layout = layout;
        seen_persistence = results.persistence != nullptr;
        seen_mapper = results.mapper != nullptr;
        return "ok";
    };
    Executor exec(ctx);
    auto result = exec.run(
        "EXPORT SNAPSHOT INTO \"" + out.string() +
        "\" format=json layout=false persistence=false mapper=false");
    EXPECT_TRUE(result.success);
    EXPECT_EQ(seen_format, "json");
    EXPECT_FALSE(seen_layout);
    EXPECT_FALSE(seen_persistence);
    EXPECT_FALSE(seen_mapper);

    // Persistence and Mapper blocks are not produced yet: asking for them
    // is refused before the hook runs (review 7fea3c6 finding 09).
    seen_format.clear();
    for (const char* flag : {"persistence=true", "mapper=true"}) {
        auto refused = exec.run("EXPORT SNAPSHOT INTO \"" + out.string() + "\" format=json " + flag);
        EXPECT_FALSE(refused.success) << flag;
        EXPECT_EQ(refused.status, Status::Unavailable) << flag;
    }
    EXPECT_TRUE(seen_format.empty());
}

TEST_F(CQLExecutorTest, SnapshotExportDefaultPathsFollowFormat) {
    // Without INTO the executor picks the format-derived spec §2.2.4
    // default; the stub only captures, nothing is written.
    std::vector<std::string> seen_paths;
    ctx.export_snapshot =
        [&](const std::string& path, const std::string&,
            bool, const core::GraphSnapshot::Results&) -> ExecutorContext::MutationResult {
        seen_paths.push_back(path);
        return "ok";
    };
    Executor exec(ctx);
    EXPECT_TRUE(exec.run("EXPORT SNAPSHOT").success);
    EXPECT_TRUE(exec.run("EXPORT SNAPSHOT format=json").success);
    ASSERT_EQ(seen_paths.size(), 2u);
    EXPECT_EQ(seen_paths[0], "snapshot.aprn-snap");
    EXPECT_EQ(seen_paths[1], "snapshot.aprn-snap.json");
}

TEST_F(CQLExecutorTest, SnapshotExportHookErrorPropagates) {
    ctx.export_snapshot =
        [](const std::string&, const std::string&,
            bool, const core::GraphSnapshot::Results&) -> ExecutorContext::MutationResult {
        return std::unexpected(std::string("disk full while writing snapshot"));
    };
    Executor exec(ctx);
    auto result = exec.run("EXPORT SNAPSHOT INTO \"x.aprn-snap\"");
    EXPECT_FALSE(result.success);
    EXPECT_EQ(result.message, "disk full while writing snapshot");
}

TEST_F(CQLExecutorTest, SnapshotExportUnsetHookRefused) {
    Executor exec(ctx);  // fixture context: no snapshot hook bound
    auto result = exec.run("EXPORT SNAPSHOT INTO \"x.aprn-snap\"");
    EXPECT_FALSE(result.success);
    EXPECT_EQ(result.message,
              "Snapshot export unavailable in this context: "
              "EXPORT SNAPSHOT requires a live arena session");
}

TEST_F(CQLExecutorTest, SnapshotExportExtensionMismatchRejected) {
    int calls = 0;
    ctx.export_snapshot =
        [&](const std::string&, const std::string&,
            bool, const core::GraphSnapshot::Results&) -> ExecutorContext::MutationResult {
        ++calls;
        return "ok";
    };
    Executor exec(ctx);
    auto json_path = exec.run(
        "EXPORT SNAPSHOT INTO \"a.aprn-snap\" format=json");
    EXPECT_FALSE(json_path.success);
    EXPECT_NE(json_path.message.find(
                  "ends with .aprn-snap, the msgpack snapshot convention"),
              std::string::npos);

    auto msgpack_path = exec.run(
        "EXPORT SNAPSHOT INTO \"b.aprn-snap.json\" format=msgpack");
    EXPECT_FALSE(msgpack_path.success);
    EXPECT_NE(msgpack_path.message.find(
                  "ends with .aprn-snap.json, the JSON snapshot convention"),
              std::string::npos);

    // Mismatches fail before the hook runs.
    EXPECT_EQ(calls, 0);
}

TEST_F(CQLExecutorTest, SnapshotExportOtherExtensionPassesThrough) {
    // A path outside the two conventions is the caller's choice.
    std::string seen_path;
    ctx.export_snapshot =
        [&](const std::string& path, const std::string&,
            bool, const core::GraphSnapshot::Results&) -> ExecutorContext::MutationResult {
        seen_path = path;
        return "ok";
    };
    Executor exec(ctx);
    auto result = exec.run("EXPORT SNAPSHOT INTO \"out.bin\" format=json");
    EXPECT_TRUE(result.success);
    EXPECT_EQ(seen_path, "out.bin");
}

TEST_F(CQLExecutorTest, SnapshotExportFlagsFirstIntoLastReachesHook) {
    // Regression (found in the 8c wave): with the flags-first ordering
    // the INTO clause used to be silently dropped, so the export fell
    // back to ./snapshot.aprn-snap.json in the CWD. The hook must
    // receive the full path in both orderings.
    std::vector<std::string> seen_paths;
    ctx.export_snapshot =
        [&](const std::string& path, const std::string& format,
            bool, const core::GraphSnapshot::Results&) -> ExecutorContext::MutationResult {
            seen_paths.push_back(path + ":" + format);
            return "ok";
        };
    Executor exec(ctx);
    EXPECT_TRUE(exec.run("EXPORT SNAPSHOT INTO \"a/name.aprn-snap.json\" "
                         "format=json").success);
    EXPECT_TRUE(exec.run("EXPORT SNAPSHOT format=json INTO "
                         "\"b/name.aprn-snap.json\"").success);
    ASSERT_EQ(seen_paths.size(), 2u);
    EXPECT_EQ(seen_paths[0], "a/name.aprn-snap.json:json");
    EXPECT_EQ(seen_paths[1], "b/name.aprn-snap.json:json");
}

TEST_F(CQLExecutorTest, SelectExportStillWorksAfterSnapshotAddition) {
    // The legacy EXPORT <select> grammar is untouched by the new form.
    TempFile out(".csv");
    Executor exec(ctx);
    auto result = exec.run(
        "EXPORT SELECT * FROM edges INTO \"" + out.string() + "\"");
    EXPECT_TRUE(result.success);
    EXPECT_NE(result.message.find("Exported 12 row(s)"), std::string::npos);
}

// ---- Protected references E@I (spec ID-04; review 7fea3c6 finding 07) ------

TEST_F(CQLDmlTest, StaleProtectedReferenceIsRefusedAndWritesNothing) {
    auto session = open_writable();
    ASSERT_TRUE(session.has_value());
    Executor exec(session->executor_context());

    // SELECT hands out protected references.
    auto sel = exec.run("SELECT * FROM nodes");
    ASSERT_TRUE(sel.success) << sel.message;
    const auto* rows = std::get_if<std::vector<NodeRow>>(&sel.data);
    ASSERT_GE(rows->size(), 2u);
    EXPECT_EQ(rows->at(0).ref, "0@0");
    EXPECT_EQ(rows->at(1).ref, "1@0");
    EXPECT_NE(sel.format_json().find("\"0@0\""), std::string::npos);

    // A current reference edits; ordinals still work as before.
    ASSERT_TRUE(exec.run("UPDATE 0@0 SET NOTE \"current\"").success);

    // Delete entity 0: ordinal 0 now points at entity 1, and 0@0 is stale.
    ASSERT_TRUE(exec.run("DELETE 0@0").success);
    auto gone = exec.run("UPDATE 0@0 SET NOTE \"old selection\"");
    EXPECT_FALSE(gone.success);
    EXPECT_EQ(gone.status, Status::Stale) << gone.message;
    EXPECT_NE(gone.message.find("is not alive"), std::string::npos) << gone.message;
    EXPECT_TRUE(exec.run("UPDATE 1@0 SET NOTE \"entity one\"").success);

    // Recycle id 0 with unrelated text: the old reference stays stale.
    ASSERT_TRUE(exec.run("INSERT NODE \"an unrelated replacement\"").success);
    ASSERT_TRUE(session->incarnation(0).has_value());
    EXPECT_EQ(*session->incarnation(0), 1u);
    for (const char* q : {"UPDATE 0@0 SET NOTE \"old selection\"", "DELETE 0@0",
                          "LINK 0@0 1@0", "UNLINK 1@0 0@0 ALL",
                          "UPDATE 0@0 SET TAG \"t\""}) {
        auto r = exec.run(q);
        EXPECT_FALSE(r.success) << q;
        EXPECT_EQ(r.status, Status::Stale) << q << ": " << r.message;
        EXPECT_NE(r.message.find("incarnation 1"), std::string::npos) << q << ": " << r.message;
    }
    EXPECT_TRUE(systems::get_notes(*session, 0).empty());  // nothing written

    // The new row's own reference works.
    ASSERT_TRUE(exec.run("UPDATE 0@1 SET NOTE \"replacement note\"").success);
    EXPECT_EQ(systems::get_notes(*session, 0),
              std::vector<std::string>{"replacement note"});
    auto again = exec.run("SELECT * FROM nodes");
    EXPECT_EQ(std::get_if<std::vector<NodeRow>>(&again.data)->at(0).ref, "0@1");
}

TEST(CQLProtectedRef, ParsesAndDumpsAndNeedsASession) {
    core::Graph g(2);
    ExecutorContext ctx;
    ctx.graph = &g;
    ctx.add_note = [](EntityId, const std::string&) -> ExecutorContext::MutationResult {
        return "noted";
    };
    Executor exec(ctx);
    auto r = exec.run("UPDATE 0@0 SET NOTE \"x\"");
    EXPECT_FALSE(r.success);
    EXPECT_EQ(r.status, Status::Unavailable) << r.message;
    EXPECT_TRUE(exec.run("UPDATE 0 SET NOTE \"x\"").success);  // ordinal form unchanged
    EXPECT_FALSE(exec.run("UPDATE 0@ SET NOTE \"x\"").success);
    EXPECT_FALSE(exec.run("UPDATE 0@-1 SET NOTE \"x\"").success);
}

// Signed relations are refused unless a named transformation is supplied
// (spec Part 08, "Typed composition").
TEST_F(CQLExecutorTest, CommunityRefusesASignedRelationUnlessTransformed) {
    graph.add_edge(1, 6, -1.0f, 1.0f, EdgeType::Original);
    const auto before = communities;
    Executor exec(ctx);
    auto r = exec.run("COMMUNITY seed=7");
    EXPECT_FALSE(r.success);
    EXPECT_NE(r.message.find("2 relation(s) carry a negative weight"), std::string::npos) << r.message;
    EXPECT_NE(r.message.find("signed=drop"), std::string::npos) << r.message;
    EXPECT_EQ(communities, before) << "labels unchanged";
    r = exec.run("COMMUNITY seed=7 signed=negate");
    EXPECT_FALSE(r.success);
    EXPECT_NE(r.message.find("signed is reject, drop or absolute"), std::string::npos) << r.message;
    r = exec.run("COMMUNITY seed=7 signed=drop");
    EXPECT_TRUE(r.success) << r.message;
    const auto dropped = communities;
    r = exec.run("COMMUNITY seed=7 signed=absolute");
    EXPECT_TRUE(r.success) << r.message;
    graph.add_directed_edge(3, 8, std::numeric_limits<float>::quiet_NaN(), 1.0f, EdgeType::Original);
    r = exec.run("COMMUNITY seed=7 signed=drop");
    EXPECT_FALSE(r.success);
    EXPECT_NE(r.message.find("1 relation(s) carry a non-finite weight"), std::string::npos) << r.message;
    (void)dropped;
}
