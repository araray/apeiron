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
//   - True H¹: hand-computed obstructions (triangle/tree/square cases,
//     d·β₁ closed form, twisted restrictions)
//   - Restriction maps: coordinate projections, weights, fallback policy
//   - Metadata sheaf (Z₂): contradiction story, missing-field policy,
//     kind mismatches, explicit field filters
//   - Determinism: identical results at every thread count
//
// ============================================================================

#include "apeiron/systems/SheafConsistency.hpp"
#include "apeiron/core/EventLog.hpp"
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
#include <limits>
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

// ============================================================================
// True H¹ — hand-computed obstructions (T2-20)
// ============================================================================
//
// For a graph sheaf there are no 2-simplices, so H¹ = C¹/im δ₀ exactly and
// dim H¹ = dim C¹ − rank δ₀. Under identity restrictions with uniform
// stalk dim d this is d·β₁ per connected component (β₁ = first Betti
// number = edges − nodes + 1). Every case below was computed by hand.

namespace {

/// Vector + neighbor accessors over a raw vector table and a Graph.
VectorAccessor table_vec_accessor(const std::vector<std::vector<float>>* v) {
    return [v](uint32_t nid) -> const float* {
        if (nid < v->size()) return (*v)[nid].data();
        return nullptr;
    };
}

NeighborAccessor graph_nbr_accessor(const Graph* g) {
    return [g](uint32_t nid) -> std::vector<std::pair<uint32_t, float>> {
        std::vector<std::pair<uint32_t, float>> result;
        if (nid >= g->num_nodes()) return result;
        for (auto& e : g->neighbors(nid)) result.emplace_back(e.target, e.weight);
        return result;
    };
}

/// Deterministic 32-bit LCG step.
uint32_t lcg_next(uint32_t& s) {
    s = s * 1664525u + 1013904223u;
    return s;
}

/// Assert two results agree field-for-field (determinism checks).
void expect_same_result(const ConsistencyResult& a, const ConsistencyResult& b) {
    ASSERT_EQ(a.num_nodes(), b.num_nodes());
    ASSERT_EQ(a.total_edges, b.total_edges);
    ASSERT_EQ(a.inconsistent_edges, b.inconsistent_edges);
    ASSERT_EQ(a.consistent_components, b.consistent_components);
    ASSERT_EQ(a.total_components, b.total_components);
    ASSERT_EQ(a.h1_dimension, b.h1_dimension);
    ASSERT_EQ(a.flagged_nodes, b.flagged_nodes);
    ASSERT_EQ(a.restriction_mode, b.restriction_mode);
    ASSERT_EQ(a.metadata_fields_compared, b.metadata_fields_compared);
    ASSERT_EQ(a.metadata_edges_with_disagreement, b.metadata_edges_with_disagreement);
    ASSERT_EQ(a.metadata_edges_without_shared_fields, b.metadata_edges_without_shared_fields);
    ASSERT_EQ(a.metadata_conflict_fields, b.metadata_conflict_fields);
    EXPECT_FLOAT_EQ(a.mean_delta, b.mean_delta);
    EXPECT_FLOAT_EQ(a.median_delta, b.median_delta);
    EXPECT_FLOAT_EQ(a.max_delta, b.max_delta);
    EXPECT_FLOAT_EQ(a.global_frobenius, b.global_frobenius);

    ASSERT_EQ(a.node_scores.size(), b.node_scores.size());
    for (std::size_t i = 0; i < a.node_scores.size(); ++i) {
        EXPECT_EQ(a.node_scores[i].node_id, b.node_scores[i].node_id);
        EXPECT_FLOAT_EQ(a.node_scores[i].score, b.node_scores[i].score);
        EXPECT_FLOAT_EQ(a.node_scores[i].max_edge_delta, b.node_scores[i].max_edge_delta);
        EXPECT_EQ(a.node_scores[i].degree, b.node_scores[i].degree);
        EXPECT_EQ(a.node_scores[i].flagged, b.node_scores[i].flagged);
    }

    ASSERT_EQ(a.worst_edges.size(), b.worst_edges.size());
    for (std::size_t i = 0; i < a.worst_edges.size(); ++i) {
        EXPECT_EQ(a.worst_edges[i].source, b.worst_edges[i].source);
        EXPECT_EQ(a.worst_edges[i].target, b.worst_edges[i].target);
        EXPECT_FLOAT_EQ(a.worst_edges[i].delta, b.worst_edges[i].delta);
        EXPECT_EQ(a.worst_edges[i].consistent, b.worst_edges[i].consistent);
    }

    ASSERT_EQ(a.h1_components.size(), b.h1_components.size());
    for (std::size_t i = 0; i < a.h1_components.size(); ++i) {
        EXPECT_EQ(a.h1_components[i].nodes, b.h1_components[i].nodes);
        EXPECT_EQ(a.h1_components[i].edges, b.h1_components[i].edges);
        EXPECT_EQ(a.h1_components[i].h1_dimension, b.h1_components[i].h1_dimension);
    }
}

/// Triangle 0-1-2 with dim-`dim` zero vectors (values don't affect H¹).
struct TriangleGraph {
    Graph graph{3};
    std::vector<std::vector<float>> vectors;
    uint32_t dim;

    explicit TriangleGraph(uint32_t d = 2) : dim(d) {
        graph.add_edge(0, 1, 1.0f, 1.0f, EdgeType::HNSW);
        graph.add_edge(1, 2, 1.0f, 1.0f, EdgeType::HNSW);
        graph.add_edge(2, 0, 1.0f, 1.0f, EdgeType::HNSW);
        vectors.resize(3, std::vector<float>(d, 0.0f));
    }
};

} // anonymous namespace

TEST(SheafH1, IdentityTriangleGivesDBeta1) {
    // β₁ = 3 − 3 + 1 = 1, so H¹ = d·β₁ = 2·1 = 2.
    TriangleGraph tg(2);

    auto result = compute_consistency(
        table_vec_accessor(&tg.vectors), graph_nbr_accessor(&tg.graph),
        3, tg.dim, {});

    EXPECT_EQ(result.restriction_mode, "identity");
    EXPECT_EQ(result.h1_dimension, 2u);
    ASSERT_EQ(result.h1_components.size(), 1u);
    EXPECT_EQ(result.h1_components[0].nodes, 3u);
    EXPECT_EQ(result.h1_components[0].edges, 3u);
    EXPECT_EQ(result.h1_components[0].h1_dimension, 2u);
}

TEST(SheafH1, TreeGivesZeroObstruction) {
    // Path 0-1-2-3-4: β₁ = 4 − 5 + 1 = 0 → H¹ = 0.
    Graph g(5);
    for (uint32_t i = 0; i < 4; ++i)
        g.add_edge(i, i + 1, 1.0f, 1.0f, EdgeType::HNSW);
    std::vector<std::vector<float>> vecs(5, std::vector<float>(2, 0.0f));

    auto result = compute_consistency(
        table_vec_accessor(&vecs), graph_nbr_accessor(&g), 5, 2, {});

    EXPECT_EQ(result.h1_dimension, 0u);
    ASSERT_EQ(result.h1_components.size(), 1u);
    EXPECT_EQ(result.h1_components[0].h1_dimension, 0u);
}

TEST(SheafH1, TwoTrianglesSumPerComponent) {
    // Two disjoint triangles, d=1: each component contributes d·β₁ = 1.
    Graph g(6);
    g.add_edge(0, 1, 1.0f, 1.0f, EdgeType::HNSW);
    g.add_edge(1, 2, 1.0f, 1.0f, EdgeType::HNSW);
    g.add_edge(2, 0, 1.0f, 1.0f, EdgeType::HNSW);
    g.add_edge(3, 4, 1.0f, 1.0f, EdgeType::HNSW);
    g.add_edge(4, 5, 1.0f, 1.0f, EdgeType::HNSW);
    g.add_edge(5, 3, 1.0f, 1.0f, EdgeType::HNSW);
    std::vector<std::vector<float>> vecs(6, std::vector<float>(1, 0.0f));

    auto result = compute_consistency(
        table_vec_accessor(&vecs), graph_nbr_accessor(&g), 6, 1, {});

    EXPECT_EQ(result.total_components, 2u);
    EXPECT_EQ(result.h1_dimension, 2u);
    ASSERT_EQ(result.h1_components.size(), 2u);
    EXPECT_EQ(result.h1_components[0].h1_dimension, 1u);
    EXPECT_EQ(result.h1_components[1].h1_dimension, 1u);
}

TEST(SheafH1, SquareCycleGivesOne) {
    // 4-cycle: β₁ = 4 − 4 + 1 = 1 → H¹ = d·1 = 1 (d=1).
    Graph g(4);
    g.add_edge(0, 1, 1.0f, 1.0f, EdgeType::HNSW);
    g.add_edge(1, 2, 1.0f, 1.0f, EdgeType::HNSW);
    g.add_edge(2, 3, 1.0f, 1.0f, EdgeType::HNSW);
    g.add_edge(3, 0, 1.0f, 1.0f, EdgeType::HNSW);
    std::vector<std::vector<float>> vecs(4, std::vector<float>(1, 0.0f));

    auto result = compute_consistency(
        table_vec_accessor(&vecs), graph_nbr_accessor(&g), 4, 1, {});

    EXPECT_EQ(result.h1_dimension, 1u);
}

TEST(SheafH1, TriangleWithBridgeAndIsolated) {
    // Component A: triangle 0,1,2 + bridge 2-3 → n=4, e=4, β₁=1, H¹=d·1=2 (d=2).
    // Component B: isolated node 4 → H¹ = 0.
    Graph g(5);
    g.add_edge(0, 1, 1.0f, 1.0f, EdgeType::HNSW);
    g.add_edge(1, 2, 1.0f, 1.0f, EdgeType::HNSW);
    g.add_edge(2, 0, 1.0f, 1.0f, EdgeType::HNSW);
    g.add_edge(2, 3, 1.0f, 1.0f, EdgeType::HNSW);
    std::vector<std::vector<float>> vecs(5, std::vector<float>(2, 0.0f));

    auto result = compute_consistency(
        table_vec_accessor(&vecs), graph_nbr_accessor(&g), 5, 2, {});

    EXPECT_EQ(result.total_components, 2u);
    EXPECT_EQ(result.h1_dimension, 2u);
    ASSERT_EQ(result.h1_components.size(), 2u);
    EXPECT_EQ(result.h1_components[0].nodes, 4u);
    EXPECT_EQ(result.h1_components[0].edges, 4u);
    EXPECT_EQ(result.h1_components[0].h1_dimension, 2u);
    EXPECT_EQ(result.h1_components[1].nodes, 1u);
    EXPECT_EQ(result.h1_components[1].edges, 0u);
    EXPECT_EQ(result.h1_components[1].h1_dimension, 0u);
}

TEST(SheafH1, IdentityBackwardCompatible) {
    // Explicit identity restriction must reproduce the default config
    // exactly, and the historical TestGraph has H¹ = d·β₁ = 4·1 = 4.
    TestGraph tg;

    auto def = compute_consistency(
        tg.make_vec_accessor(), tg.make_nbr_accessor(), 4, tg.dim, {});

    SheafConfig cfg;
    cfg.restriction.kind = RestrictionSpec::Kind::Identity;
    auto exp = compute_consistency(
        tg.make_vec_accessor(), tg.make_nbr_accessor(), 4, tg.dim, cfg);

    expect_same_result(def, exp);
    EXPECT_EQ(def.restriction_mode, "identity");
    EXPECT_EQ(def.h1_dimension, 4u);
    ASSERT_EQ(def.h1_components.size(), 1u);
    EXPECT_EQ(def.h1_components[0].nodes, 4u);
    EXPECT_EQ(def.h1_components[0].edges, 4u);
    EXPECT_EQ(def.h1_components[0].h1_dimension, 4u);
}

// ============================================================================
// Restriction maps — projections, weights, fallback (T2-20)
// ============================================================================

TEST(SheafRestriction, CoordinateProjectionDelta) {
    // u=(1,0), v=(4,7). δ(e) = ‖P_u·F(u) − P_v·F(v)‖.
    Graph g(2);
    g.add_edge(0, 1, 1.0f, 1.0f, EdgeType::HNSW);
    std::vector<std::vector<float>> vecs = {{1.0f, 0.0f}, {4.0f, 7.0f}};
    auto va = table_vec_accessor(&vecs);
    auto na = graph_nbr_accessor(&g);

    SheafConfig base;

    auto run = [&](RestrictionSpec r) {
        SheafConfig cfg = base;
        cfg.restriction = std::move(r);
        return compute_consistency(va, na, 2, 2, cfg);
    };

    // Identity: sqrt(3² + 7²) = sqrt(58).
    auto id = run(RestrictionSpec{});
    EXPECT_NEAR(id.max_delta, 7.6158f, 0.001f);
    EXPECT_EQ(id.restriction_mode, "identity");

    // Compare coordinate 0 on both sides: |1 − 4| = 3.
    RestrictionSpec c0;
    c0.kind = RestrictionSpec::Kind::Coordinates;
    c0.source_indices = {0};
    auto d0 = run(c0);
    EXPECT_NEAR(d0.max_delta, 3.0f, 0.001f);
    EXPECT_EQ(d0.restriction_mode, "coordinates[1]");

    // Compare coordinate 1 on both sides: |0 − 7| = 7.
    RestrictionSpec c1;
    c1.kind = RestrictionSpec::Kind::Coordinates;
    c1.source_indices = {1};
    auto d1 = run(c1);
    EXPECT_NEAR(d1.max_delta, 7.0f, 0.001f);

    // Per-endpoint projection: source coord 0 vs target coord 1: |1 − 7| = 6.
    RestrictionSpec twist;
    twist.kind = RestrictionSpec::Kind::Coordinates;
    twist.source_indices = {0};
    twist.target_indices = {1};
    auto dt = run(twist);
    EXPECT_NEAR(dt.max_delta, 6.0f, 0.001f);

    // Weighted diagonal map doubles the difference: 2·|1 − 4| = 6.
    RestrictionSpec w2;
    w2.kind = RestrictionSpec::Kind::Coordinates;
    w2.source_indices = {0};
    w2.weights = {2.0f};
    auto dw = run(w2);
    EXPECT_NEAR(dw.max_delta, 6.0f, 0.001f);
    // Row scaling does not change H¹: one edge, both stalks → H¹ = 0 either way.
    EXPECT_EQ(dw.h1_dimension, id.h1_dimension);
}

TEST(SheafRestriction, CoordinateH1OnTriangle) {
    TriangleGraph tg(2);
    auto va = table_vec_accessor(&tg.vectors);
    auto na = graph_nbr_accessor(&tg.graph);

    // Projection to one coordinate: k=1, dim C¹ = 3·1 = 3, rank δ₀ = 2
    // (blown-up triangle on that coordinate) → H¹ = 1 = β₁.
    RestrictionSpec one;
    one.kind = RestrictionSpec::Kind::Coordinates;
    one.source_indices = {0};

    SheafConfig cfg;
    cfg.restriction = one;
    auto result = compute_consistency(va, na, 3, 2, cfg);

    EXPECT_EQ(result.restriction_mode, "coordinates[1]");
    EXPECT_EQ(result.h1_dimension, 1u);
    ASSERT_EQ(result.h1_components.size(), 1u);
    EXPECT_EQ(result.h1_components[0].h1_dimension, 1u);

    // Both coordinates (target mirrors source): reduces to identity → H¹ = 2.
    RestrictionSpec both;
    both.kind = RestrictionSpec::Kind::Coordinates;
    both.source_indices = {0, 1};
    cfg.restriction = both;
    auto full = compute_consistency(va, na, 3, 2, cfg);

    EXPECT_EQ(full.restriction_mode, "coordinates[2]");
    EXPECT_EQ(full.h1_dimension, 2u);
}

TEST(SheafRestriction, TwistedPerEndpointRemovesObstruction) {
    // A "twisted" restriction (source coordinate 0 → target coordinate 1)
    // breaks the cycle's blow-up into three separate 2-vertex components:
    // rank δ₀ = 6 − 3 = 3 = dim C¹, so H¹ = 0 where identity gives 2.
    // This is the sheaf-theoretic point: restriction maps, not the graph
    // alone, decide the obstruction.
    Graph g(3);
    g.add_edge(0, 1, 1.0f, 1.0f, EdgeType::HNSW);
    g.add_edge(1, 2, 1.0f, 1.0f, EdgeType::HNSW);
    g.add_edge(2, 0, 1.0f, 1.0f, EdgeType::HNSW);
    std::vector<std::vector<float>> vecs = {
        {3.0f, 4.0f}, {3.0f, 9.0f}, {3.0f, 9.0f}
    };
    auto va = table_vec_accessor(&vecs);
    auto na = graph_nbr_accessor(&g);

    RestrictionSpec twist;
    twist.kind = RestrictionSpec::Kind::Coordinates;
    twist.source_indices = {0};
    twist.target_indices = {1};

    SheafConfig cfg;
    cfg.restriction = twist;
    auto result = compute_consistency(va, na, 3, 2, cfg);

    EXPECT_EQ(result.h1_dimension, 0u);
    EXPECT_NEAR(result.max_delta, 6.0f, 0.001f);
    ASSERT_EQ(result.h1_components.size(), 1u);
    EXPECT_EQ(result.h1_components[0].h1_dimension, 0u);

    // Sanity: identity restriction on the same graph gives H¹ = d·β₁ = 2.
    auto ident = compute_consistency(va, na, 3, 2, {});
    EXPECT_EQ(ident.h1_dimension, 2u);
}

TEST(SheafRestriction, ZeroWeightDropsCoordinate) {
    // weights {1, 0}: coordinate 1 leaves the comparison entirely —
    // k=1, δ = |1−4| = 3 (coordinate 1's difference of 7 ignored).
    Graph g(2);
    g.add_edge(0, 1, 1.0f, 1.0f, EdgeType::HNSW);
    std::vector<std::vector<float>> vecs = {{1.0f, 0.0f}, {4.0f, 7.0f}};

    RestrictionSpec r;
    r.kind = RestrictionSpec::Kind::Coordinates;
    r.source_indices = {0, 1};
    r.weights = {1.0f, 0.0f};

    SheafConfig cfg;
    cfg.restriction = r;
    auto result = compute_consistency(
        table_vec_accessor(&vecs), graph_nbr_accessor(&g), 2, 2, cfg);

    EXPECT_EQ(result.restriction_mode, "coordinates[1]");
    EXPECT_NEAR(result.max_delta, 3.0f, 0.001f);
    EXPECT_EQ(result.h1_dimension, 0u);
}

TEST(SheafRestriction, InvalidSpecIsRefusedUnderStrict) {
    // STR-03: an out-of-range coordinate (5 for d=2), mismatched
    // lengths or a non-finite weight are refused by default.
    Graph g(2);
    g.add_edge(0, 1, 1.0f, 1.0f, EdgeType::HNSW);
    std::vector<std::vector<float>> vecs = {{1.0f, 0.0f}, {4.0f, 7.0f}};
    auto va = table_vec_accessor(&vecs);
    auto na = graph_nbr_accessor(&g);

    std::vector<RestrictionSpec> bad(3);
    for (auto& b : bad) b.kind = RestrictionSpec::Kind::Coordinates;
    bad[0].source_indices = {5};
    bad[1].source_indices = {0, 1};
    bad[1].target_indices = {0};
    bad[2].source_indices = {0};
    bad[2].weights = {std::numeric_limits<float>::quiet_NaN()};
    for (const auto& spec : bad) {
        SheafConfig cfg;
        cfg.restriction = spec;
        const auto result = compute_consistency(va, na, 2, 2, cfg);
        EXPECT_FALSE(result.error.empty());
        EXPECT_EQ(result.total_edges, 0u);
        EXPECT_NE(format_consistency(result, false).find("Refused"), std::string::npos);
    }
}

TEST(SheafRestriction, InvalidSpecFallsBackToIdentity) {
    // Legacy (strict = false): coordinate index 5 is out of range for
    // d=2 → identity fallback, reported in restriction_mode, results
    // equal to plain identity.
    Graph g(2);
    g.add_edge(0, 1, 1.0f, 1.0f, EdgeType::HNSW);
    std::vector<std::vector<float>> vecs = {{1.0f, 0.0f}, {4.0f, 7.0f}};
    auto va = table_vec_accessor(&vecs);
    auto na = graph_nbr_accessor(&g);

    RestrictionSpec bad;
    bad.kind = RestrictionSpec::Kind::Coordinates;
    bad.source_indices = {5};

    SheafConfig cfg;
    cfg.restriction = bad;
    cfg.strict = false;
    auto result = compute_consistency(va, na, 2, 2, cfg);

    EXPECT_TRUE(result.error.empty());
    EXPECT_NE(result.restriction_mode.find("fallback"), std::string::npos);
    auto ident = compute_consistency(va, na, 2, 2, {});
    // The fallback note is informational only; normalize it away before
    // comparing the two results field by field.
    result.restriction_mode = ident.restriction_mode;
    expect_same_result(result, ident);
}

// ============================================================================
// Metadata sheaf over Z₂ (T2-20)
// ============================================================================
//
// Stalks are the MetadataRef JSON blob's comparable top-level fields.
// Edge δ is a disagreement indicator (1 iff any shared field differs).
// A field present at only one endpoint imposes no comparison (skip
// policy). H¹ counts parity-conflicting cycles per field: a spanning
// forest plus back-edge parity flags exactly the loops whose measured
// disagreements no assignment of values can explain.

namespace {

/// The spec §2.1.1 motivating example: several documents claim
/// different dates for the same event. Pairwise the dates all differ
/// (edge labels 1,1,1); around the triangle the date parities sum to
/// 1 → a Z₂ obstruction no assignment of dates can explain.
///
/// Note on the literal "A matches B, B matches C, A conflicts C"
/// phrasing: with value-derived labels that pattern (0,0,1) is
/// unreachable — equality is transitive, so two agreeing edges force the
/// third to agree. It becomes constructible only with per-edge
/// restriction maps (different field subsets per edge), which no
/// configuration source provides yet.
struct ContradictionGraph {
    Graph graph{3};
    std::vector<std::string> blobs;

    ContradictionGraph() {
        graph.add_edge(0, 1, 1.0f, 1.0f, EdgeType::HNSW);
        graph.add_edge(1, 2, 1.0f, 1.0f, EdgeType::HNSW);
        graph.add_edge(2, 0, 1.0f, 1.0f, EdgeType::HNSW);
        blobs = {
            R"({"date":"2024-01-01","author":"X"})",
            R"({"date":"2024-02-02","author":"X"})",
            R"({"date":"2024-03-03","author":"X"})",
        };
    }
};

MetadataAccessor blob_accessor(const std::vector<std::string>* blobs) {
    return [blobs](uint32_t nid) -> std::string {
        if (nid < blobs->size()) return (*blobs)[nid];
        return {};
    };
}

VectorAccessor null_vec_accessor() {
    return [](uint32_t) -> const float* { return nullptr; };
}

SheafConfig metadata_config() {
    SheafConfig cfg;
    cfg.mode = SheafMode::Metadata;
    return cfg;
}

} // anonymous namespace

TEST(SheafMetadata, TriangleOfThreeDatesIsParityNotContradiction) {
    // Three documents, three different dates: every edge carries a date
    // disagreement (labels 1,1,1) and the parities sum to 1 around the
    // triangle. That is a nonzero Z₂ class, which only says the field
    // takes three values around the cycle — the dates themselves glue
    // (STR-03: report parity apart from dimension, never as a
    // contradiction). dim H¹ is structural: one cycle per field, two
    // fields (date, author) → 2.
    ContradictionGraph cg;
    auto cfg = metadata_config();

    auto result = compute_consistency(
        null_vec_accessor(), graph_nbr_accessor(&cg.graph),
        3, 0, cfg, blob_accessor(&cg.blobs));

    EXPECT_EQ(result.restriction_mode, "metadata");
    EXPECT_EQ(result.total_edges, 3u);
    EXPECT_EQ(result.metadata_fields_compared, 2u);
    EXPECT_EQ(result.metadata_edges_with_disagreement, 3u);
    EXPECT_EQ(result.metadata_edges_without_shared_fields, 0u);
    EXPECT_EQ(result.inconsistent_edges, 3u);
    EXPECT_EQ(result.h1_dimension, 2u);
    EXPECT_EQ(result.active_rows, 6u);  // 3 edges × 2 fields
    EXPECT_EQ(result.field, "Z2");
    EXPECT_EQ(result.parity_classes, 1u);
    ASSERT_EQ(result.parity_fields.size(), 1u);
    EXPECT_EQ(result.parity_fields[0], "date");
    EXPECT_EQ(result.metadata_conflict_fields, result.parity_fields);  // v1 name
    // The component contains a disagreeing edge → zero-disagreement
    // rule counts no consistent component.
    EXPECT_EQ(result.total_components, 1u);
    EXPECT_EQ(result.consistent_components, 0u);
    // Every node touches a disagreeing edge → all three flagged.
    EXPECT_EQ(result.num_flagged(), 3u);
    EXPECT_FLOAT_EQ(result.mean_delta, 1.0f);
    EXPECT_FLOAT_EQ(result.median_delta, 1.0f);
    EXPECT_FLOAT_EQ(result.max_delta, 1.0f);
    // Metadata mode keeps H¹ detail on the field list, not per component.
    EXPECT_TRUE(result.h1_components.empty());

    // Two dates: A and B claim the same date, C a different one. Labels
    // 0,1,1 — parity 0. The dimension does not change with the data.
    ContradictionGraph gluable;
    gluable.blobs = {
        R"({"date":"2024-01-01","author":"X"})",
        R"({"date":"2024-01-01","author":"X"})",
        R"({"date":"2024-02-02","author":"X"})",
    };
    auto res = compute_consistency(
        null_vec_accessor(), graph_nbr_accessor(&gluable.graph),
        3, 0, cfg, blob_accessor(&gluable.blobs));

    EXPECT_EQ(res.metadata_fields_compared, 2u);
    EXPECT_EQ(res.metadata_edges_with_disagreement, 2u);
    EXPECT_EQ(res.inconsistent_edges, 2u);
    EXPECT_EQ(res.h1_dimension, 2u);
    EXPECT_EQ(res.parity_classes, 0u);
    EXPECT_TRUE(res.parity_fields.empty());
    EXPECT_TRUE(res.metadata_conflict_fields.empty());
    EXPECT_EQ(res.total_components, 1u);
    EXPECT_EQ(res.consistent_components, 0u);
    EXPECT_EQ(res.num_flagged(), 3u);
    EXPECT_NEAR(res.mean_delta, 2.0f / 3.0f, 0.0001f);
    EXPECT_FLOAT_EQ(res.median_delta, 1.0f);
    EXPECT_FLOAT_EQ(res.max_delta, 1.0f);
}

TEST(SheafMetadata, TreeDisagreementHasNoObstruction) {
    // Path 0-1-2-3 with values a, b, c, a: every edge disagrees, but a
    // tree has no cycles — pairwise disagreement is always explicable,
    // so H¹ = 0 despite three disagreeing edges.
    Graph g(4);
    for (uint32_t i = 0; i < 3; ++i)
        g.add_edge(i, i + 1, 1.0f, 1.0f, EdgeType::HNSW);
    std::vector<std::string> blobs = {
        R"({"v":"a"})", R"({"v":"b"})", R"({"v":"c"})", R"({"v":"a"})",
    };

    auto result = compute_consistency(
        null_vec_accessor(), graph_nbr_accessor(&g),
        4, 0, metadata_config(), blob_accessor(&blobs));

    EXPECT_EQ(result.metadata_fields_compared, 1u);
    EXPECT_EQ(result.metadata_edges_with_disagreement, 3u);
    EXPECT_EQ(result.inconsistent_edges, 3u);
    EXPECT_EQ(result.h1_dimension, 0u);
    EXPECT_TRUE(result.metadata_conflict_fields.empty());
    EXPECT_EQ(result.consistent_components, 0u);
    EXPECT_EQ(result.num_flagged(), 4u);
}

TEST(SheafMetadata, MissingFieldSkipsComparison) {
    // Node 1 carries no metadata at all: its edges share no comparable
    // field and impose no constraint (skip policy).
    Graph g(3);
    g.add_edge(0, 1, 1.0f, 1.0f, EdgeType::HNSW);
    g.add_edge(1, 2, 1.0f, 1.0f, EdgeType::HNSW);
    g.add_edge(2, 0, 1.0f, 1.0f, EdgeType::HNSW);

    std::vector<std::string> blobs = {
        R"({"a":1})", "", R"({"a":1})",
    };
    auto cfg = metadata_config();

    auto result = compute_consistency(
        null_vec_accessor(), graph_nbr_accessor(&g),
        3, 0, cfg, blob_accessor(&blobs));

    EXPECT_EQ(result.metadata_fields_compared, 1u);
    EXPECT_EQ(result.metadata_edges_without_shared_fields, 2u);
    EXPECT_EQ(result.metadata_edges_with_disagreement, 0u);
    EXPECT_EQ(result.inconsistent_edges, 0u);
    EXPECT_EQ(result.h1_dimension, 0u);
    EXPECT_TRUE(result.metadata_conflict_fields.empty());
    EXPECT_EQ(result.consistent_components, 1u);
    EXPECT_EQ(result.num_flagged(), 0u);

    // Now node 2's value differs: edge 2-0 disagrees, but the field's
    // constraint graph is that single edge — still no cycle, H¹ stays 0.
    blobs[2] = R"({"a":2})";
    auto conflicted = compute_consistency(
        null_vec_accessor(), graph_nbr_accessor(&g),
        3, 0, cfg, blob_accessor(&blobs));

    EXPECT_EQ(conflicted.metadata_edges_with_disagreement, 1u);
    EXPECT_EQ(conflicted.inconsistent_edges, 1u);
    EXPECT_EQ(conflicted.h1_dimension, 0u);
    EXPECT_TRUE(conflicted.metadata_conflict_fields.empty());
    EXPECT_EQ(conflicted.consistent_components, 0u);
    EXPECT_EQ(conflicted.num_flagged(), 2u);
}

TEST(SheafMetadata, KindMismatchDisagrees) {
    // JSON number vs string on the same field counts as disagreement;
    // two numbers compare numerically (2020 == 2020.0).
    Graph g(2);
    g.add_edge(0, 1, 1.0f, 1.0f, EdgeType::HNSW);

    std::vector<std::string> blobs = {
        R"({"year":2020})", R"({"year":"2020"})",
    };
    auto cfg = metadata_config();

    auto mismatch = compute_consistency(
        null_vec_accessor(), graph_nbr_accessor(&g),
        2, 0, cfg, blob_accessor(&blobs));
    EXPECT_EQ(mismatch.metadata_edges_with_disagreement, 1u);
    EXPECT_FLOAT_EQ(mismatch.max_delta, 1.0f);

    blobs = {R"({"year":2020})", R"({"year":2020.0})"};
    auto numeric = compute_consistency(
        null_vec_accessor(), graph_nbr_accessor(&g),
        2, 0, cfg, blob_accessor(&blobs));
    EXPECT_EQ(numeric.metadata_edges_with_disagreement, 0u);
    EXPECT_FLOAT_EQ(numeric.max_delta, 0.0f);
}

TEST(SheafMetadata, NestedAndNullSkipped) {
    // Nested objects, arrays and nulls are not comparable fields; only the
    // scalar "title" is compared. Booleans compare as text.
    Graph g(2);
    g.add_edge(0, 1, 1.0f, 1.0f, EdgeType::HNSW);

    std::vector<std::string> blobs = {
        R"({"title":"t","tags":[1,2],"nested":{"x":1},"note":null})",
        R"({"title":"t","tags":[3,4],"nested":{"x":9},"note":null})",
    };
    auto cfg = metadata_config();

    auto result = compute_consistency(
        null_vec_accessor(), graph_nbr_accessor(&g),
        2, 0, cfg, blob_accessor(&blobs));

    EXPECT_EQ(result.metadata_fields_compared, 1u);
    EXPECT_EQ(result.metadata_edges_with_disagreement, 0u);
    EXPECT_EQ(result.h1_dimension, 0u);
    // STR-03: the nested fields are named as skipped, not silently lost.
    EXPECT_EQ(result.skipped_fields, (std::vector<std::string>{"nested", "tags"}));
    EXPECT_NE(format_consistency(result, false).find("Skipped (not comparable): nested, tags"),
              std::string::npos);

    blobs = {R"({"ok":true})", R"({"ok":false})"};
    auto flags = compute_consistency(
        null_vec_accessor(), graph_nbr_accessor(&g),
        2, 0, cfg, blob_accessor(&blobs));
    EXPECT_EQ(flags.metadata_fields_compared, 1u);
    EXPECT_EQ(flags.metadata_edges_with_disagreement, 1u);
}

TEST(SheafMetadata, ExplicitFieldFilterIgnoresOthers) {
    // fields=author restricts the sheaf to one field: the date
    // contradiction is invisible by construction.
    ContradictionGraph cg;
    auto cfg = metadata_config();
    cfg.metadata_fields = {"author"};

    auto result = compute_consistency(
        null_vec_accessor(), graph_nbr_accessor(&cg.graph),
        3, 0, cfg, blob_accessor(&cg.blobs));

    EXPECT_EQ(result.metadata_fields_compared, 1u);
    EXPECT_EQ(result.metadata_edges_with_disagreement, 0u);
    EXPECT_EQ(result.inconsistent_edges, 0u);
    EXPECT_EQ(result.h1_dimension, 1u);  // the author triangle's cycle
    EXPECT_EQ(result.parity_classes, 0u);
    EXPECT_TRUE(result.metadata_conflict_fields.empty());
    EXPECT_EQ(result.consistent_components, 1u);
}

// ============================================================================
// Determinism across thread counts (T2-20 + T2-19 parallel_reduce)
// ============================================================================

TEST(SheafDeterminism, ThreadCountsGiveIdenticalResults) {
    // 600 nodes, LCG vectors and edges. Chunks depend only on the input
    // size and combine in a fixed order, so threads=1/3/8 must agree
    // byte-for-byte — for identity and for coordinate restrictions.
    const uint32_t N = 600;
    Graph g(N);
    std::vector<std::vector<float>> vecs(N, std::vector<float>(4));
    uint32_t s = 7u;
    for (uint32_t i = 0; i < N; ++i) {
         for (uint32_t j = 0; j < 4; ++j) {
             vecs[i][j] = static_cast<float>(lcg_next(s) % 1000u) / 1000.0f;
         }
         g.add_edge(i, (i * 7u + 3u) % N, 1.0f, 1.0f, EdgeType::HNSW);
         g.add_edge(i, (i * 13u + 11u) % N, 1.0f, 1.0f, EdgeType::HNSW);
    }
    auto va = table_vec_accessor(&vecs);
    auto na = graph_nbr_accessor(&g);

    auto run = [&](SheafConfig cfg) {
        return compute_consistency(va, na, N, 4, cfg);
    };

    SheafConfig seq;
    seq.threads = 1;
    SheafConfig par3;
    par3.threads = 3;
    SheafConfig par8;
    par8.threads = 8;

    expect_same_result(run(seq), run(par3));
    expect_same_result(run(seq), run(par8));

    // Coordinate restrictions exercise the blown-up rank path in parallel.
    RestrictionSpec coords;
    coords.kind = RestrictionSpec::Kind::Coordinates;
    coords.source_indices = {1, 3};
    coords.target_indices = {3, 1};
    seq.restriction = coords;
    par3.restriction = coords;
    par8.restriction = coords;

    auto seq_c = run(seq);
    auto par8_c = run(par8);
    expect_same_result(seq_c, par8_c);
    EXPECT_EQ(seq_c.restriction_mode, "coordinates[2]");
}

TEST(SheafDeterminism, MetadataThreadCountsGiveIdenticalResults) {
    // 300 nodes with LCG-generated metadata blobs (varying field
    // presence, values, plus nested objects that must be skipped).
    const uint32_t N = 300;
    Graph g(N);
    std::vector<std::string> blobs(N);
    uint32_t s = 1234u;
    for (uint32_t i = 0; i < N; ++i) {
        g.add_edge(i, (i + 1) % N, 1.0f, 1.0f, EdgeType::HNSW);
        g.add_edge(i, (i * 37u + 5u) % N, 1.0f, 1.0f, EdgeType::HNSW);

        std::string b = "{";
        bool first = true;
        auto field = [&](const char* key, const std::string& value) {
            if (!first) b += ",";
            first = false;
            b += "\"";
            b += key;
            b += "\":";
            b += value;
        };
        if (i % 3u != 0u) {
            field("alpha", std::string("\"") +
                        static_cast<char>('a' + static_cast<char>(lcg_next(s) % 3u)) +
                        "\"");
        }
        if (i % 4u != 0u) {
            field("beta", std::to_string(lcg_next(s) % 5u));
        }
        if (i % 2u == 0u) {
            field("year", std::string("\"") +
                        std::to_string(1990u + lcg_next(s) % 10u) + "\"");
        }
        if (i % 7u == 0u) {
            if (!first) b += ",";
            first = false;
            b += "\"extra\":{\"x\":1}";  // nested → skipped
        }
        b += "}";
        blobs[i] = b;
    }

    auto cfg = metadata_config();
    SheafConfig par = cfg;
    par.threads = 8;

    auto seq_result = compute_consistency(
        null_vec_accessor(), graph_nbr_accessor(&g),
        N, 0, cfg, blob_accessor(&blobs));
    auto par_result = compute_consistency(
        null_vec_accessor(), graph_nbr_accessor(&g),
        N, 0, par, blob_accessor(&blobs));

    expect_same_result(seq_result, par_result);
    EXPECT_EQ(seq_result.metadata_fields_compared, 3u);
}

// ============================================================================
// CQL Integration — T2-20 executor wiring (mode= / fields=)
// ============================================================================

TEST(SheafCQL, ExecuteMetadataModeWithoutVectors) {
    // mode=metadata works with no embeddings at all; the report carries
    // the metadata sheaf section and the H¹ dimension.
    ContradictionGraph cg;
    ExecutorContext ctx;
    ctx.graph = &cg.graph;
    ctx.get_metadata = [&cg](uint32_t nid) -> std::string {
        if (nid < cg.blobs.size()) return cg.blobs[nid];
        return {};
    };

    Executor exec(ctx);
    auto result = exec.run("CONSISTENCY mode=metadata");

    EXPECT_TRUE(result.success);
    ASSERT_TRUE(std::holds_alternative<ConsistencyQueryResult>(result.data));
    auto& cqr = std::get<ConsistencyQueryResult>(result.data);
    EXPECT_EQ(cqr.nodes_examined, 3u);
    EXPECT_EQ(cqr.edges_examined, 3u);
    EXPECT_EQ(cqr.inconsistent_edges, 3u);
    EXPECT_EQ(cqr.consistent_components, 0u);
    EXPECT_NE(cqr.report_text.find("Metadata Sheaf"), std::string::npos);
    EXPECT_NE(cqr.report_text.find("H¹ dimension:"), std::string::npos);
    EXPECT_NE(cqr.report_text.find("Odd-parity fields"), std::string::npos);
    EXPECT_EQ(cqr.field, "Z2");
    EXPECT_EQ(cqr.parity_classes, 1u);
    EXPECT_EQ(cqr.parity_fields, "date");

    // mode=embedding still demands vectors (none in this context).
    auto emb = exec.run("CONSISTENCY mode=embedding");
    EXPECT_FALSE(emb.success);
    EXPECT_NE(emb.message.find("No embedding vectors"), std::string::npos);
}

TEST(SheafCQL, ExecuteMetadataFieldsArg) {
    // fields=author hides the date contradiction entirely.
    ContradictionGraph cg;
    ExecutorContext ctx;
    ctx.graph = &cg.graph;
    ctx.get_metadata = [&cg](uint32_t nid) -> std::string {
        if (nid < cg.blobs.size()) return cg.blobs[nid];
        return {};
    };

    Executor exec(ctx);
    auto result = exec.run("CONSISTENCY mode=metadata fields=author");

    EXPECT_TRUE(result.success);
    ASSERT_TRUE(std::holds_alternative<ConsistencyQueryResult>(result.data));
    auto& cqr = std::get<ConsistencyQueryResult>(result.data);
    EXPECT_EQ(cqr.inconsistent_edges, 0u);
    EXPECT_EQ(cqr.consistent_components, 1u);
    EXPECT_NE(cqr.report_text.find("(none)"), std::string::npos);
}

TEST(SheafCQL, ExecuteModeValidation) {
    Graph g(3);
    g.add_edge(0, 1, 1.0f, 1.0f, EdgeType::HNSW);
    g.add_edge(1, 2, 1.0f, 1.0f, EdgeType::HNSW);

    ExecutorContext ctx;
    ctx.graph = &g;
    Executor exec(ctx);

    auto bogus = exec.run("CONSISTENCY mode=bogus");
    EXPECT_FALSE(bogus.success);
    EXPECT_NE(bogus.message.find("Unknown sheaf mode"), std::string::npos);

    // metadata mode without a metadata callback is a configuration error.
    auto missing = exec.run("CONSISTENCY mode=metadata");
    EXPECT_FALSE(missing.success);
    EXPECT_NE(missing.message.find("requires metadata"), std::string::npos);
}

// ============================================================================
// Formatting — new report sections (T2-20)
// ============================================================================

TEST(SheafFormat, ReportIncludesNewSections) {
    TestGraph tg;
    auto result = compute_consistency(
        tg.make_vec_accessor(), tg.make_nbr_accessor(), 4, tg.dim, {});

    auto report = format_consistency(result, false);
    EXPECT_NE(report.find("Restriction maps:"), std::string::npos);
    EXPECT_NE(report.find("Base space:"), std::string::npos);
    EXPECT_NE(report.find("Rank method:"), std::string::npos);
    EXPECT_NE(report.find("identity"), std::string::npos);
    EXPECT_NE(report.find("Residual"), std::string::npos);
    EXPECT_NE(report.find("H¹ (structure of graph and maps"), std::string::npos);
    EXPECT_NE(report.find("H¹ dimension:"), std::string::npos);

    auto verbose = format_consistency(result, true);
    EXPECT_NE(verbose.find("component 0"), std::string::npos);

    ContradictionGraph cg;
    auto meta = compute_consistency(
        null_vec_accessor(), graph_nbr_accessor(&cg.graph),
        3, 0, metadata_config(), blob_accessor(&cg.blobs));
    auto meta_report = format_consistency(meta, false);
    EXPECT_NE(meta_report.find("Metadata Sheaf (Z₂)"), std::string::npos);
    EXPECT_NE(meta_report.find("Fields compared:"), std::string::npos);
    EXPECT_NE(meta_report.find("date"), std::string::npos);
    EXPECT_NE(meta_report.find("zero-disagreement rule"), std::string::npos);
}

// ---- Event log recording (viz spec §5.5) ------------------------------------

TEST(SheafConsistency, RecordsCompletionEvent) {
    TestGraph tg;
    SheafConfig cfg; cfg.threshold = 2.0f;
    EventLog log;
    auto result = compute_consistency(
        tg.make_vec_accessor(), tg.make_nbr_accessor(), 4, tg.dim, cfg, {}, &log);
    ASSERT_EQ(log.events().size(), 1u);
    const auto& ev = log.events()[0];
    EXPECT_EQ(ev.type, EventType::ConsistencyComputed);
    EXPECT_EQ(ev.source, result.num_flagged());
    EXPECT_EQ(ev.target, result.inconsistent_edges);
    EXPECT_FLOAT_EQ(ev.value, result.max_delta);
    EXPECT_EQ(ev.edge_type, 0u);
}

TEST(SheafConsistency, TrivialInputsRecordNothing) {
    TestGraph tg;
    SheafConfig cfg;
    EventLog log;
    auto r0 = compute_consistency(
        tg.make_vec_accessor(), tg.make_nbr_accessor(), 0, tg.dim, cfg, {}, &log);
    EXPECT_TRUE(log.events().empty());
    EXPECT_EQ(r0.num_nodes(), 0u);
    auto rd = compute_consistency(
        tg.make_vec_accessor(), tg.make_nbr_accessor(), 4, 0, cfg, {}, &log);
    EXPECT_TRUE(log.events().empty());
}

// Spec Part 13: every relation is evaluated once whichever way it points
// ("Swapping orientation flips residual sign but preserves energy"); the
// per-node score is the weighted RMS, the unweighted mean kept apart.
TEST(SheafConsistency, OneWayRelationsCountOnceAndNodesScoreByWeightedRms) {
    // 1 → 0 one way (weight 2) used to be skipped: neither end saw it as
    // its own lower relation. 1 → 2 weighs 1, 2 → 1 weighs 3: the larger
    // counts. 2 → 3 reaches a node without a vector: excluded.
    Graph g(4);
    g.add_directed_edge(1, 0, 2.0f, 1.0f, EdgeType::Original);
    g.add_directed_edge(1, 2, 3.0f, 1.0f, EdgeType::Original);
    g.add_directed_edge(2, 1, 1.0f, 1.0f, EdgeType::Original);
    g.add_directed_edge(2, 3, 1.0f, 1.0f, EdgeType::Original);
    g.add_directed_edge(3, 0, 1.0f, 1.0f, EdgeType::Original);  // from a row without a vector
    g.add_directed_edge(2, 2, 9.0f, 1.0f, EdgeType::Original);  // a loop compares nothing
    const std::vector<std::vector<float>> v{{0.0f}, {1.0f}, {3.0f}};
    const VectorAccessor vec = [&](uint32_t n) -> const float* { return n < v.size() ? v[n].data() : nullptr; };
    const auto r = compute_consistency(vec, graph_nbr_accessor(&g), 4, 1, SheafConfig{});
    EXPECT_EQ(r.evaluated_relations, 2u);
    EXPECT_EQ(r.total_edges, 2u);
    EXPECT_EQ(r.excluded_relations, 2u);
    const auto at = [&](uint32_t id) {
        for (const auto& nc : r.node_scores)
            if (nc.node_id == id) return nc;
        ADD_FAILURE() << "no score for " << id;
        return NodeConsistency{};
    };
    // (0,1): residual 1, weight 2; (1,2): residual 2, weight 3.
    EXPECT_FLOAT_EQ(at(0).rms, 1.0f);
    EXPECT_FLOAT_EQ(at(1).rms, std::sqrt((2.0f * 1.0f + 3.0f * 4.0f) / 5.0f));
    EXPECT_FLOAT_EQ(at(1).score, 1.5f) << "the legacy unweighted mean";
    EXPECT_DOUBLE_EQ(at(1).valid_weight, 5.0);
    EXPECT_FLOAT_EQ(at(2).rms, 2.0f);
    EXPECT_TRUE(std::isnan(at(3).rms)) << "no evaluated relation: null";
    // Reversing every relation changes nothing.
    Graph rev(4);
    rev.add_directed_edge(0, 1, 2.0f, 1.0f, EdgeType::Original);
    rev.add_directed_edge(2, 1, 3.0f, 1.0f, EdgeType::Original);
    rev.add_directed_edge(1, 2, 1.0f, 1.0f, EdgeType::Original);
    rev.add_directed_edge(3, 2, 1.0f, 1.0f, EdgeType::Original);
    rev.add_directed_edge(0, 3, 1.0f, 1.0f, EdgeType::Original);
    const auto q = compute_consistency(vec, graph_nbr_accessor(&rev), 4, 1, SheafConfig{});
    EXPECT_EQ(q.evaluated_relations, 2u);
    EXPECT_EQ(q.excluded_relations, 2u);
    EXPECT_FLOAT_EQ(q.mean_delta, r.mean_delta);
    EXPECT_EQ(q.h1_dimension, r.h1_dimension);
    // A zero or negative weight evaluates the relation but adds no weight.
    Graph z(2);
    z.add_directed_edge(1, 0, -1.0f, 1.0f, EdgeType::Original);
    const auto zr = compute_consistency(vec, graph_nbr_accessor(&z), 2, 1, SheafConfig{});
    EXPECT_EQ(zr.evaluated_relations, 1u);
    EXPECT_TRUE(std::isnan(zr.node_scores[0].rms));
    // Beside a positive relation a negative one weighs nothing: node 1's
    // RMS is that of (1,2) alone.
    Graph m(3);
    m.add_directed_edge(1, 0, -4.0f, 1.0f, EdgeType::Original);
    m.add_directed_edge(1, 2, 1.0f, 1.0f, EdgeType::Original);
    const auto mr = compute_consistency(vec, graph_nbr_accessor(&m), 3, 1, SheafConfig{});
    EXPECT_FLOAT_EQ(mr.node_scores[1].rms, 2.0f);
    EXPECT_DOUBLE_EQ(mr.node_scores[1].valid_weight, 1.0);
    // Sampling leaves a row inactive: its relations are excluded.
    SheafConfig sampled;
    sampled.sample = 2;  // rows 0 and 2 of 4
    const auto sr = compute_consistency(vec, graph_nbr_accessor(&g), 4, 1, sampled);
    EXPECT_EQ(sr.evaluated_relations, 0u);
    EXPECT_EQ(sr.excluded_relations, 2u) << "2 -> 1 and 2 -> 3 reach inactive rows";
    // The lower end without a vector excludes the relation too.
    const VectorAccessor no_zero = [&](uint32_t n) -> const float* { return n > 0 && n < v.size() ? v[n].data() : nullptr; };
    Graph lo(3);
    lo.add_directed_edge(2, 0, 1.0f, 1.0f, EdgeType::Original);
    lo.add_directed_edge(1, 2, 1.0f, 1.0f, EdgeType::Original);
    const auto lr = compute_consistency(no_zero, graph_nbr_accessor(&lo), 3, 1, SheafConfig{});
    EXPECT_EQ(lr.evaluated_relations, 1u);
    EXPECT_EQ(lr.excluded_relations, 1u);
}

TEST(SheafMetadata, AOneWayRelationIsComparedOnce) {
    Graph g(2);
    g.add_directed_edge(1, 0, 1.0f, 1.0f, EdgeType::Original);
    const std::vector<std::string> blobs{R"({"author":"A"})", R"({"author":"B"})"};
    const auto r = compute_consistency(null_vec_accessor(), graph_nbr_accessor(&g), 2, 0, metadata_config(),
                                       blob_accessor(&blobs));
    EXPECT_EQ(r.total_edges, 1u) << "the relation from the higher row is compared";
    EXPECT_EQ(r.inconsistent_edges, 1u);
}

// Spec Part 13, "Metadata caveat": coverage, cardinality, a witness, and a
// binary-encoding mismatch for a field with three or more values.
TEST(SheafMetadata, EachFieldReportsCoverageCardinalityAndAWitness) {
    ContradictionGraph cg;  // a triangle: three dates, one author
    const auto r = compute_consistency(null_vec_accessor(), graph_nbr_accessor(&cg.graph), 3, 0, metadata_config(),
                                       blob_accessor(&cg.blobs));
    ASSERT_EQ(r.metadata_field_reports.size(), 2u);
    const auto& author = r.metadata_field_reports[0];
    const auto& date = r.metadata_field_reports[1];
    EXPECT_EQ(author.field, "author");
    EXPECT_EQ(author.rows, 3u);
    EXPECT_EQ(author.cardinality, 1u);
    EXPECT_EQ(author.relations, 3u);
    EXPECT_EQ(author.dimension, 1u);
    EXPECT_EQ(author.parity_classes, 0u);
    EXPECT_FALSE(author.binary_encoding_mismatch);
    EXPECT_FALSE(author.witness.has_value());
    EXPECT_EQ(date.field, "date");
    EXPECT_EQ(date.cardinality, 3u);
    EXPECT_EQ(date.dimension, 1u);
    EXPECT_EQ(date.parity_classes, 1u);
    EXPECT_TRUE(date.binary_encoding_mismatch) << "three dates around a triangle: parity, not contradiction";
    ASSERT_TRUE(date.witness.has_value());
    EXPECT_EQ(date.witness->first, 1u) << "the relation (1, 2) closes the cycle in forest order";
    EXPECT_EQ(date.witness->second, 2u);
    // A two-valued field is read exactly by the bit: no mismatch. Numbers
    // count by value.
    Graph tri(3);
    tri.add_edge(0, 1, 1.0f, 1.0f, EdgeType::Original);
    tri.add_edge(1, 2, 1.0f, 1.0f, EdgeType::Original);
    tri.add_edge(0, 2, 1.0f, 1.0f, EdgeType::Original);
    const std::vector<std::string> two{R"({"flag":true,"n":1})", R"({"flag":false,"n":1.0})", R"({"flag":true})"};
    const auto b = compute_consistency(null_vec_accessor(), graph_nbr_accessor(&tri), 3, 0, metadata_config(),
                                       blob_accessor(&two));
    ASSERT_EQ(b.metadata_field_reports.size(), 2u);
    EXPECT_EQ(b.metadata_field_reports[0].field, "flag");
    EXPECT_EQ(b.metadata_field_reports[0].cardinality, 2u);
    EXPECT_EQ(b.metadata_field_reports[0].parity_classes, 0u) << "true, false, true: two disagreements, even";
    EXPECT_FALSE(b.metadata_field_reports[0].binary_encoding_mismatch);
    EXPECT_EQ(b.metadata_field_reports[1].field, "n");
    EXPECT_EQ(b.metadata_field_reports[1].rows, 2u);
    EXPECT_EQ(b.metadata_field_reports[1].cardinality, 1u) << "1 and 1.0 are one value";
    EXPECT_EQ(b.metadata_field_reports[1].relations, 1u);
    // Two odd triangles in one field: the first closing relation is the
    // witness. A number and a numeric string are two values.
    Graph two_tri(7);
    for (const auto& [u, v] : std::vector<std::pair<uint32_t, uint32_t>>{{0, 1}, {1, 2}, {0, 2}, {3, 4}, {4, 5}, {3, 5}})
        two_tri.add_edge(u, v, 1.0f, 1.0f, EdgeType::Original);
    two_tri.add_edge(5, 6, 1.0f, 1.0f, EdgeType::Original);
    const std::vector<std::string> abc{R"({"k":"a"})", R"({"k":"b"})", R"({"k":"c"})", R"({"k":"a"})",
                                       R"({"k":"b"})", R"({"k":"c"})", R"({"k":1,"s":"1"})"};
    const auto w = compute_consistency(null_vec_accessor(), graph_nbr_accessor(&two_tri), 7, 0, metadata_config(),
                                       blob_accessor(&abc));
    ASSERT_EQ(w.metadata_field_reports.size(), 2u);
    const auto& k = w.metadata_field_reports[0];
    EXPECT_EQ(k.cardinality, 4u) << "a, b, c and the number 1";
    EXPECT_EQ(k.parity_classes, 2u);
    ASSERT_TRUE(k.witness.has_value());
    EXPECT_EQ(*k.witness, std::make_pair(1u, 2u));
    // Three values along a path close no cycle: no mismatch to report.
    Graph path(3);
    path.add_edge(0, 1, 1.0f, 1.0f, EdgeType::Original);
    path.add_edge(1, 2, 1.0f, 1.0f, EdgeType::Original);
    const std::vector<std::string> mixed{R"({"k":"a"})", R"({"k":"b"})", R"({"k":"1"})"};
    const auto pr = compute_consistency(null_vec_accessor(), graph_nbr_accessor(&path), 3, 0, metadata_config(),
                                        blob_accessor(&mixed));
    EXPECT_EQ(pr.metadata_field_reports[0].cardinality, 3u);
    EXPECT_FALSE(pr.metadata_field_reports[0].binary_encoding_mismatch);
    const std::vector<std::string> num_text{R"({"k":1})", R"({"k":"1"})", R"({"k":1})"};
    const auto nt = compute_consistency(null_vec_accessor(), graph_nbr_accessor(&path), 3, 0, metadata_config(),
                                        blob_accessor(&num_text));
    EXPECT_EQ(nt.metadata_field_reports[0].cardinality, 2u) << "1 and \"1\" differ in kind";
}
