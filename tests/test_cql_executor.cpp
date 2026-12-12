// tests/test_cql_executor.cpp
// ============================================================================
// Apeiron — CQL Executor Tests
// ============================================================================

#include "apeiron/query/Executor.hpp"
#include "apeiron/query/Parser.hpp"
#include "apeiron/core/Graph.hpp"
#include "apeiron/core/HNSWIndex.hpp"
#include "apeiron/core/HyperArena.hpp"
#include "apeiron/systems/Ingest.hpp"
#include "apeiron/systems/TopologyPersistence.hpp"
#include "test_helpers.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <map>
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
    auto result = exec.run("PATHFIND 0 TO 5 iterations=50");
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
    auto m1 = exec.run("MAPPER intervals=5 overlap=0.3");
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
    EXPECT_NE(result.message.find("threshold=0.100000"), std::string::npos);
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
    auto result = exec.run("PATHFIND 0 TO 5 iterations=20");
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
    ctx.physarum.iterations = 7;
    Executor exec(ctx);

    // No named args → the context config drives the solve.
    auto result = exec.run("PATHFIND 0 TO 5");
    EXPECT_TRUE(result.success);
    auto* pr = std::get_if<PathResult>(&result.data);
    ASSERT_NE(pr, nullptr);
    EXPECT_EQ(pr->iterations, 7u);
    EXPECT_FALSE(pr->path.empty());

    // CQL named args override the context config.
    auto overridden = exec.run("PATHFIND 0 TO 5 iterations=20");
    EXPECT_TRUE(overridden.success);
    auto* pr2 = std::get_if<PathResult>(&overridden.data);
    ASSERT_NE(pr2, nullptr);
    EXPECT_EQ(pr2->iterations, 20u);
}

TEST_F(CQLExecutorTest, PathfindDefaultConfigIterations) {
    // Default-constructed PhysarumConfig: iterations = 100.
    Executor exec(ctx);
    auto result = exec.run("PATHFIND 0 TO 5");
    EXPECT_TRUE(result.success);
    auto* pr = std::get_if<PathResult>(&result.data);
    ASSERT_NE(pr, nullptr);
    EXPECT_EQ(pr->iterations, 100u);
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
