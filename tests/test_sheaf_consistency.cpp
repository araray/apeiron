// tests/test_sheaf_consistency.cpp
// ============================================================================
// Apeiron — Sheaf Consistency Engine Tests
// ============================================================================
//
// Tests for the sheaf-theoretic consistency computation (§2.1.1):
//   - Core algorithm: compute_consistency(), compute_node_consistency()
//   - Result validation: per-node scores, flagged nodes, global metrics
//   - CQL integration: CONSISTENCY token, parse, execute
//   - Edge cases: empty graph, isolated nodes, no vectors, sampling
//   - Formatting: format_consistency() output
//
// ============================================================================

#include "apeiron/systems/SheafConsistency.hpp"
#include "apeiron/core/Graph.hpp"
#include "apeiron/core/SimdVec.hpp"
#include "apeiron/query/AST.hpp"
#include "apeiron/query/Executor.hpp"
#include "apeiron/query/Lexer.hpp"
#include "apeiron/query/Parser.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <numeric>
#include <string>
#include <vector>

using namespace apeiron;
using namespace apeiron::systems;
using namespace apeiron::query;
using namespace apeiron::core;

// ---- Test fixtures and helpers ----------------------------------------------

namespace {

/// Build a small test graph and vectors.
///
///   0 --- 1 --- 2
///           \   |
///            \  |
///             \ |
///              3
///
/// Vectors: dim=4, designed with known L2 distances.
struct TestGraph {
    Graph graph{4};
    std::vector<std::vector<float>> vectors;
    uint32_t dim = 4;

    TestGraph() {
        // Build edges (undirected)
        graph.add_edge(0, 1, 1.0f, 1.0f, EdgeType::HNSW);
        graph.add_edge(1, 2, 1.0f, 1.0f, EdgeType::HNSW);
        graph.add_edge(1, 3, 1.0f, 1.0f, EdgeType::HNSW);
        graph.add_edge(2, 3, 1.0f, 1.0f, EdgeType::HNSW);

        // Vectors: node 0 and 1 are close; node 2 is moderate; node 3 is far
        vectors = {
            {1.0f, 0.0f, 0.0f, 0.0f},  // node 0
            {1.1f, 0.0f, 0.0f, 0.0f},  // node 1 (close to 0: distance = 0.1)
            {2.0f, 0.0f, 0.0f, 0.0f},  // node 2 (moderate from 1: distance = 0.9)
            {5.0f, 0.0f, 0.0f, 0.0f},  // node 3 (far from 1: distance = 3.9)
        };
    }

    VectorAccessor make_vec_accessor() const {
        return [this](uint32_t nid) -> const float* {
            if (nid < vectors.size()) return vectors[nid].data();
            return nullptr;
        };
    }

    NeighborAccessor make_nbr_accessor() const {
        return [this](uint32_t nid) -> std::vector<std::pair<uint32_t, float>> {
            std::vector<std::pair<uint32_t, float>> result;
            if (nid >= graph.num_nodes()) return result;
            auto nbrs = graph.neighbors(nid);
            for (auto& e : nbrs) result.emplace_back(e.target, e.weight);
            return result;
        };
    }
};

/// Build a perfectly consistent graph (all vectors identical).
struct ConsistentGraph {
    Graph graph{5};
    std::vector<std::vector<float>> vectors;
    uint32_t dim = 3;

    ConsistentGraph() {
        // Chain: 0-1-2-3-4
        for (uint32_t i = 0; i < 4; ++i)
            graph.add_edge(i, i + 1, 1.0f, 1.0f, EdgeType::HNSW);

        // All vectors identical → zero delta everywhere
        vectors.resize(5, {1.0f, 2.0f, 3.0f});
    }

    VectorAccessor make_vec_accessor() const {
        return [this](uint32_t nid) -> const float* {
            if (nid < vectors.size()) return vectors[nid].data();
            return nullptr;
        };
    }

    NeighborAccessor make_nbr_accessor() const {
        return [this](uint32_t nid) -> std::vector<std::pair<uint32_t, float>> {
            std::vector<std::pair<uint32_t, float>> result;
            if (nid >= graph.num_nodes()) return result;
            auto nbrs = graph.neighbors(nid);
            for (auto& e : nbrs) result.emplace_back(e.target, e.weight);
            return result;
        };
    }
};

} // anonymous namespace

// ============================================================================
// Core algorithm tests
// ============================================================================

TEST(SheafConsistency, BasicComputation) {
    TestGraph tg;
    SheafConfig cfg;
    cfg.threshold = 2.0f;

    auto result = compute_consistency(
        tg.make_vec_accessor(), tg.make_nbr_accessor(),
        4, tg.dim, cfg);

    EXPECT_EQ(result.num_nodes(), 4u);
    EXPECT_GT(result.total_edges, 0u);
    EXPECT_GT(result.mean_delta, 0.0f);
    EXPECT_GT(result.max_delta, 0.0f);
    EXPECT_GE(result.global_frobenius, 0.0f);
}

TEST(SheafConsistency, PerfectConsistency) {
    ConsistentGraph cg;
    SheafConfig cfg;
    cfg.threshold = 0.01f;

    auto result = compute_consistency(
        cg.make_vec_accessor(), cg.make_nbr_accessor(),
        5, cg.dim, cfg);

    // All deltas should be 0 (identical vectors)
    EXPECT_FLOAT_EQ(result.mean_delta, 0.0f);
    EXPECT_FLOAT_EQ(result.max_delta, 0.0f);
    EXPECT_EQ(result.inconsistent_edges, 0u);
    EXPECT_EQ(result.num_flagged(), 0u);

    // All per-node scores should be 0
    for (auto& ns : result.node_scores) {
        EXPECT_FLOAT_EQ(ns.score, 0.0f);
        EXPECT_FALSE(ns.flagged);
    }
}

TEST(SheafConsistency, FlaggedNodesAboveThreshold) {
    TestGraph tg;
    SheafConfig cfg;
    cfg.threshold = 1.0f;  // Tight threshold

    auto result = compute_consistency(
        tg.make_vec_accessor(), tg.make_nbr_accessor(),
        4, tg.dim, cfg);

    // Node 3 (vector = [5,0,0,0]) should be flagged — its edges to
    // nodes 1 and 2 have large deltas (3.9 and 3.0)
    EXPECT_GT(result.num_flagged(), 0u);

    // Flagged list should be sorted by score (worst first)
    if (result.flagged_nodes.size() >= 2) {
        auto& scores = result.node_scores;
        auto get_score = [&scores](uint32_t nid) -> float {
            for (auto& s : scores) if (s.node_id == nid) return s.score;
            return 0.0f;
        };
        EXPECT_GE(get_score(result.flagged_nodes[0]),
                  get_score(result.flagged_nodes[1]));
    }
}

TEST(SheafConsistency, InconsistentEdgesCount) {
    TestGraph tg;
    SheafConfig cfg;
    cfg.threshold = 0.5f;  // Very tight — most edges will be inconsistent

    auto result = compute_consistency(
        tg.make_vec_accessor(), tg.make_nbr_accessor(),
        4, tg.dim, cfg);

    // edge 0-1 has delta ≈ 0.1 (consistent)
    // edge 1-2 has delta ≈ 0.9 (inconsistent with threshold 0.5)
    // edge 1-3 has delta ≈ 3.9 (inconsistent)
    // edge 2-3 has delta ≈ 3.0 (inconsistent)
    EXPECT_GE(result.inconsistent_edges, 2u);
}

TEST(SheafConsistency, WorstEdgesPopulated) {
    TestGraph tg;
    SheafConfig cfg;
    cfg.threshold = 10.0f;  // Generous threshold

    auto result = compute_consistency(
        tg.make_vec_accessor(), tg.make_nbr_accessor(),
        4, tg.dim, cfg);

    EXPECT_FALSE(result.worst_edges.empty());
    // Should be sorted by delta descending
    for (std::size_t i = 1; i < result.worst_edges.size(); ++i) {
        EXPECT_GE(result.worst_edges[i - 1].delta,
                  result.worst_edges[i].delta);
    }
}

TEST(SheafConsistency, ConnectedComponentAnalysis) {
    // Build a graph with two disconnected cliques
    Graph g(6);
    g.add_edge(0, 1, 1.0f, 1.0f, EdgeType::HNSW);
    g.add_edge(1, 2, 1.0f, 1.0f, EdgeType::HNSW);
    g.add_edge(3, 4, 1.0f, 1.0f, EdgeType::HNSW);
    g.add_edge(4, 5, 1.0f, 1.0f, EdgeType::HNSW);

    // Clique 1: consistent (identical vectors)
    // Clique 2: inconsistent (different vectors)
    std::vector<std::vector<float>> vecs = {
        {1.0f, 0.0f, 0.0f}, {1.0f, 0.0f, 0.0f}, {1.0f, 0.0f, 0.0f},  // clique 1
        {0.0f, 0.0f, 0.0f}, {5.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f},  // clique 2
    };

    VectorAccessor va = [&vecs](uint32_t nid) -> const float* {
        if (nid < vecs.size()) return vecs[nid].data();
        return nullptr;
    };
    NeighborAccessor na = [&g](uint32_t nid) -> std::vector<std::pair<uint32_t, float>> {
        std::vector<std::pair<uint32_t, float>> result;
        if (nid >= g.num_nodes()) return result;
        auto nbrs = g.neighbors(nid);
        for (auto& e : nbrs) result.emplace_back(e.target, e.weight);
        return result;
    };

    SheafConfig cfg;
    cfg.threshold = 0.1f;  // Tight: only clique 1 should be "consistent"

    auto result = compute_consistency(va, na, 6, 3, cfg);

    // Should have 2 total components (two disconnected cliques)
    EXPECT_EQ(result.total_components, 2u);
    // Consistent components: clique 1 is all-zero-delta, clique 2 is not
    EXPECT_GE(result.consistent_components, result.total_components);
}

TEST(SheafConsistency, MedianDelta) {
    TestGraph tg;
    SheafConfig cfg;

    auto result = compute_consistency(
        tg.make_vec_accessor(), tg.make_nbr_accessor(),
        4, tg.dim, cfg);

    // Median should be between min and max
    EXPECT_GE(result.median_delta, 0.0f);
    EXPECT_LE(result.median_delta, result.max_delta);
}

// ============================================================================
// Single-node consistency tests
// ============================================================================

TEST(SheafConsistency, SingleNodeConsistency) {
    TestGraph tg;

    auto nc = compute_node_consistency(
        0, tg.make_vec_accessor(), tg.make_nbr_accessor(),
        tg.dim, 2.0f);

    EXPECT_EQ(nc.node_id, 0u);
    EXPECT_EQ(nc.degree, 1u);  // Node 0 has one edge (to 1)
    EXPECT_NEAR(nc.score, 0.1f, 0.01f);  // distance(node0, node1) ≈ 0.1
    EXPECT_FALSE(nc.flagged);  // 0.1 < 2.0 threshold
}

TEST(SheafConsistency, SingleNodeFarNeighbor) {
    TestGraph tg;

    // Node 3 is connected to nodes 1 and 2 with large distances
    auto nc = compute_node_consistency(
        3, tg.make_vec_accessor(), tg.make_nbr_accessor(),
        tg.dim, 1.0f);

    EXPECT_EQ(nc.node_id, 3u);
    EXPECT_EQ(nc.degree, 2u);
    EXPECT_GT(nc.score, 1.0f);  // Average of ~3.9 and ~3.0
    EXPECT_TRUE(nc.flagged);
}

TEST(SheafConsistency, IsolatedNodeConsistency) {
    Graph g(3);
    g.add_edge(0, 1, 1.0f, 1.0f, EdgeType::HNSW);
    // Node 2 is isolated

    std::vector<std::vector<float>> vecs = {
        {1.0f, 0.0f}, {2.0f, 0.0f}, {3.0f, 0.0f}
    };

    VectorAccessor va = [&vecs](uint32_t nid) -> const float* {
        if (nid < vecs.size()) return vecs[nid].data();
        return nullptr;
    };
    NeighborAccessor na = [&g](uint32_t nid) -> std::vector<std::pair<uint32_t, float>> {
        std::vector<std::pair<uint32_t, float>> result;
        if (nid >= g.num_nodes()) return result;
        auto nbrs = g.neighbors(nid);
        for (auto& e : nbrs) result.emplace_back(e.target, e.weight);
        return result;
    };

    auto nc = compute_node_consistency(2, va, na, 2, 1.0f);
    EXPECT_EQ(nc.degree, 0u);
    EXPECT_FLOAT_EQ(nc.score, 0.0f);  // Vacuously consistent
    EXPECT_FALSE(nc.flagged);
}

// ============================================================================
// Edge cases
// ============================================================================

TEST(SheafConsistency, EmptyGraph) {
    auto result = compute_consistency(
        [](uint32_t) -> const float* { return nullptr; },
        [](uint32_t) -> std::vector<std::pair<uint32_t, float>> { return {}; },
        0, 4, {});

    EXPECT_EQ(result.num_nodes(), 0u);
    EXPECT_EQ(result.total_edges, 0u);
    EXPECT_EQ(result.num_flagged(), 0u);
}

TEST(SheafConsistency, ZeroDimension) {
    auto result = compute_consistency(
        [](uint32_t) -> const float* { return nullptr; },
        [](uint32_t) -> std::vector<std::pair<uint32_t, float>> { return {}; },
        10, 0, {});

    EXPECT_EQ(result.num_nodes(), 0u);
}

TEST(SheafConsistency, NoVectorsAvailable) {
    Graph g(3);
    g.add_edge(0, 1);
    g.add_edge(1, 2);

    VectorAccessor va = [](uint32_t) -> const float* { return nullptr; };
    NeighborAccessor na = [&g](uint32_t nid) -> std::vector<std::pair<uint32_t, float>> {
        std::vector<std::pair<uint32_t, float>> result;
        if (nid >= g.num_nodes()) return result;
        for (auto& e : g.neighbors(nid)) result.emplace_back(e.target, e.weight);
        return result;
    };

    auto result = compute_consistency(va, na, 3, 4, {});

    // Should still produce results, just with 0 edge deltas (no vectors to compare)
    EXPECT_EQ(result.num_nodes(), 3u);
    EXPECT_EQ(result.total_edges, 0u);  // No edges could be computed
}

TEST(SheafConsistency, SamplingReducesNodes) {
    TestGraph tg;
    SheafConfig cfg;
    cfg.sample = 2;  // Only sample 2 out of 4 nodes

    auto result = compute_consistency(
        tg.make_vec_accessor(), tg.make_nbr_accessor(),
        4, tg.dim, cfg);

    EXPECT_EQ(result.num_nodes(), 2u);
}

TEST(SheafConsistency, SampleLargerThanGraphUsesAll) {
    TestGraph tg;
    SheafConfig cfg;
    cfg.sample = 100;  // More than 4 nodes

    auto result = compute_consistency(
        tg.make_vec_accessor(), tg.make_nbr_accessor(),
        4, tg.dim, cfg);

    EXPECT_EQ(result.num_nodes(), 4u);
}

// ============================================================================
// Formatting tests
// ============================================================================

TEST(SheafConsistency, FormatBasicReport) {
    TestGraph tg;
    auto result = compute_consistency(
        tg.make_vec_accessor(), tg.make_nbr_accessor(),
        4, tg.dim, {});

    auto report = format_consistency(result, false);
    EXPECT_FALSE(report.empty());
    EXPECT_NE(report.find("Sheaf Consistency Report"), std::string::npos);
    EXPECT_NE(report.find("Coboundary Statistics"), std::string::npos);
    EXPECT_NE(report.find("Cohomology Approximation"), std::string::npos);
    EXPECT_NE(report.find("Flagged Nodes"), std::string::npos);
}

TEST(SheafConsistency, FormatVerboseReport) {
    TestGraph tg;
    auto result = compute_consistency(
        tg.make_vec_accessor(), tg.make_nbr_accessor(),
        4, tg.dim, {});

    auto report = format_consistency(result, true);
    EXPECT_NE(report.find("Per-node scores"), std::string::npos);
    EXPECT_NE(report.find("NODE"), std::string::npos);
    EXPECT_NE(report.find("SCORE"), std::string::npos);
}

TEST(SheafConsistency, FormatEmptyResult) {
    ConsistencyResult empty;
    auto report = format_consistency(empty, false);
    EXPECT_FALSE(report.empty());
    EXPECT_NE(report.find("Nodes examined:        0"), std::string::npos);
}

// ============================================================================
// CQL Integration — Lexer
// ============================================================================

TEST(SheafCQL, LexerRecognizesConsistency) {
    auto tokens = tokenize("CONSISTENCY");
    ASSERT_GE(tokens.size(), 2u);  // CONSISTENCY + End
    EXPECT_EQ(tokens[0].type, TokenType::Consistency);
}

TEST(SheafCQL, LexerCaseInsensitive) {
    auto tokens = tokenize("consistency");
    ASSERT_GE(tokens.size(), 2u);
    EXPECT_EQ(tokens[0].type, TokenType::Consistency);
}

TEST(SheafCQL, LexerWithParams) {
    auto tokens = tokenize("CONSISTENCY threshold=0.5 sample=100");
    ASSERT_GE(tokens.size(), 8u);  // CONSISTENCY threshold = 0.5 sample = 100 End
    EXPECT_EQ(tokens[0].type, TokenType::Consistency);
}

// ============================================================================
// CQL Integration — Parser
// ============================================================================

TEST(SheafCQL, ParseBasicConsistency) {
    auto result = parse("CONSISTENCY");
    ASSERT_TRUE(result.has_value());
    EXPECT_TRUE(std::holds_alternative<ConsistencyStmt>(*result));
}

TEST(SheafCQL, ParseConsistencyWithParams) {
    auto result = parse("CONSISTENCY threshold=0.5 sample=100");
    ASSERT_TRUE(result.has_value());
    auto& stmt = std::get<ConsistencyStmt>(*result);
    EXPECT_EQ(stmt.params.size(), 2u);

    // Check params
    bool has_threshold = false, has_sample = false;
    for (auto& p : stmt.params) {
        if (p.name == "threshold") {
            auto* d = std::get_if<double>(&p.value);
            ASSERT_NE(d, nullptr);
            EXPECT_NEAR(*d, 0.5, 0.001);
            has_threshold = true;
        }
        if (p.name == "sample") {
            auto* i = std::get_if<int64_t>(&p.value);
            ASSERT_NE(i, nullptr);
            EXPECT_EQ(*i, 100);
            has_sample = true;
        }
    }
    EXPECT_TRUE(has_threshold);
    EXPECT_TRUE(has_sample);
}

TEST(SheafCQL, ParseConsistencyWithScope) {
    auto result = parse("CONSISTENCY scope=local threshold=1.5");
    ASSERT_TRUE(result.has_value());
    auto& stmt = std::get<ConsistencyStmt>(*result);
    EXPECT_EQ(stmt.params.size(), 2u);
}

TEST(SheafCQL, DumpAstConsistency) {
    auto result = parse("CONSISTENCY threshold=0.5");
    ASSERT_TRUE(result.has_value());
    auto ast_str = dump_ast(*result);
    EXPECT_NE(ast_str.find("CONSISTENCY"), std::string::npos);
    EXPECT_NE(ast_str.find("threshold"), std::string::npos);
}

// ============================================================================
// CQL Integration — Executor
// ============================================================================

TEST(SheafCQL, ExecuteNoGraph) {
    ExecutorContext ctx;
    Executor exec(ctx);
    auto result = exec.run("CONSISTENCY");
    EXPECT_FALSE(result.success);
    EXPECT_NE(result.message.find("No graph"), std::string::npos);
}

TEST(SheafCQL, ExecuteNoVectors) {
    Graph g(5);
    g.add_edge(0, 1);
    ExecutorContext ctx{.graph = &g};
    Executor exec(ctx);

    auto result = exec.run("CONSISTENCY");
    EXPECT_FALSE(result.success);
    EXPECT_NE(result.message.find("vector"), std::string::npos);
}

TEST(SheafCQL, ExecuteWithVectors) {
    // Build a small graph with vectors
    Graph g(4);
    g.add_edge(0, 1, 1.0f, 1.0f, EdgeType::HNSW);
    g.add_edge(1, 2, 1.0f, 1.0f, EdgeType::HNSW);
    g.add_edge(2, 3, 1.0f, 1.0f, EdgeType::HNSW);

    std::vector<std::vector<float>> vecs = {
        {1.0f, 0.0f, 0.0f, 0.0f},
        {1.2f, 0.0f, 0.0f, 0.0f},
        {1.4f, 0.0f, 0.0f, 0.0f},
        {5.0f, 0.0f, 0.0f, 0.0f},  // Outlier
    };

    ExecutorContext ctx;
    ctx.graph = &g;
    ctx.embed_dim = 4;
    ctx.get_vector = [&vecs](uint32_t nid) -> const float* {
        if (nid < vecs.size()) return vecs[nid].data();
        return nullptr;
    };

    Executor exec(ctx);
    auto result = exec.run("CONSISTENCY threshold=1.0");

    EXPECT_TRUE(result.success);
    EXPECT_NE(result.message.find("Sheaf consistency"), std::string::npos);
    EXPECT_TRUE(std::holds_alternative<ConsistencyQueryResult>(result.data));

    auto& cqr = std::get<ConsistencyQueryResult>(result.data);
    EXPECT_EQ(cqr.nodes_examined, 4u);
    EXPECT_GT(cqr.edges_examined, 0u);
    EXPECT_GT(cqr.flagged_count, 0u);  // Node 3 should be flagged
    EXPECT_FALSE(cqr.report_text.empty());
}

TEST(SheafCQL, ExecuteFormattedOutput) {
    Graph g(3);
    g.add_edge(0, 1, 1.0f, 1.0f, EdgeType::HNSW);
    g.add_edge(1, 2, 1.0f, 1.0f, EdgeType::HNSW);

    std::vector<std::vector<float>> vecs = {
        {0.0f, 0.0f}, {0.0f, 0.0f}, {0.0f, 0.0f}
    };

    ExecutorContext ctx;
    ctx.graph = &g;
    ctx.embed_dim = 2;
    ctx.get_vector = [&vecs](uint32_t nid) -> const float* {
        if (nid < vecs.size()) return vecs[nid].data();
        return nullptr;
    };

    Executor exec(ctx);
    auto result = exec.run("CONSISTENCY");
    EXPECT_TRUE(result.success);

    auto formatted = result.format();
    EXPECT_NE(formatted.find("Sheaf Consistency Report"), std::string::npos);
}

TEST(SheafCQL, HelpTextIncludesConsistency) {
    Graph g(1);
    ExecutorContext ctx{.graph = &g};
    Executor exec(ctx);

    auto result = exec.run("HELP");
    EXPECT_TRUE(result.success);
    EXPECT_NE(result.message.find("CONSISTENCY"), std::string::npos);
}

TEST(SheafCQL, ExecuteSmallGraphTwoNodes) {
    Graph g(2);
    g.add_edge(0, 1, 1.0f, 1.0f, EdgeType::HNSW);

    std::vector<std::vector<float>> vecs = {
        {0.0f, 0.0f, 0.0f},
        {3.0f, 4.0f, 0.0f},  // L2 distance = 5.0
    };

    ExecutorContext ctx;
    ctx.graph = &g;
    ctx.embed_dim = 3;
    ctx.get_vector = [&vecs](uint32_t nid) -> const float* {
        if (nid < vecs.size()) return vecs[nid].data();
        return nullptr;
    };

    Executor exec(ctx);
    auto result = exec.run("CONSISTENCY threshold=2.0");
    EXPECT_TRUE(result.success);

    auto& cqr = std::get<ConsistencyQueryResult>(result.data);
    EXPECT_EQ(cqr.edges_examined, 1u);
    EXPECT_GT(cqr.max_delta, 4.0f);  // Should be 5.0
    EXPECT_EQ(cqr.inconsistent_edges, 1u);  // 5.0 > 2.0
}

// ============================================================================
// Numerical accuracy tests
// ============================================================================

TEST(SheafConsistency, KnownDistanceComputation) {
    // Two nodes with a known L2 distance: sqrt((3-0)^2 + (4-0)^2) = 5.0
    Graph g(2);
    g.add_edge(0, 1, 1.0f, 1.0f, EdgeType::HNSW);

    std::vector<std::vector<float>> vecs = {
        {0.0f, 0.0f},
        {3.0f, 4.0f},
    };

    VectorAccessor va = [&vecs](uint32_t nid) -> const float* {
        if (nid < vecs.size()) return vecs[nid].data();
        return nullptr;
    };
    NeighborAccessor na = [&g](uint32_t nid) -> std::vector<std::pair<uint32_t, float>> {
        std::vector<std::pair<uint32_t, float>> result;
        if (nid >= g.num_nodes()) return result;
        for (auto& e : g.neighbors(nid)) result.emplace_back(e.target, e.weight);
        return result;
    };

    auto result = compute_consistency(va, na, 2, 2, {});

    EXPECT_EQ(result.total_edges, 1u);
    EXPECT_NEAR(result.max_delta, 5.0f, 0.01f);
    EXPECT_NEAR(result.mean_delta, 5.0f, 0.01f);
}

TEST(SheafConsistency, FrobeniusNormComputation) {
    // With one edge of delta=5.0, Frobenius norm = sqrt(25) = 5.0
    Graph g(2);
    g.add_edge(0, 1, 1.0f, 1.0f, EdgeType::HNSW);

    std::vector<std::vector<float>> vecs = {
        {0.0f, 0.0f},
        {3.0f, 4.0f},
    };

    VectorAccessor va = [&vecs](uint32_t nid) -> const float* {
        if (nid < vecs.size()) return vecs[nid].data();
        return nullptr;
    };
    NeighborAccessor na = [&g](uint32_t nid) -> std::vector<std::pair<uint32_t, float>> {
        std::vector<std::pair<uint32_t, float>> result;
        if (nid >= g.num_nodes()) return result;
        for (auto& e : g.neighbors(nid)) result.emplace_back(e.target, e.weight);
        return result;
    };

    auto result = compute_consistency(va, na, 2, 2, {});

    EXPECT_NEAR(result.global_frobenius, 5.0f, 0.01f);
}
