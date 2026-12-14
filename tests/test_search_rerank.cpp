// tests/test_search_rerank.cpp
// ============================================================================
// Apeiron — Graph Reranker Tests (T1B-11: CH → HNSW feedback loop)
// ============================================================================
//
// Covers the rerank-by-graph-link contract:
//   - Hallucinated links outrank other edge types and promote linked
//     candidates past pure-distance order
//   - weight 0 / missing graph / unknown query node → exact passthrough
//   - determinism and pure-reorder (no candidate added or dropped)
//   - Executor wiring: wider candidate fetch (max(k, ef_search)) and
//     top-k after rerank, including an arena-backed HNSW end-to-end run
// ============================================================================

#include "apeiron/core/GraphReranker.hpp"
#include "apeiron/core/Graph.hpp"
#include "apeiron/core/HNSWIndex.hpp"
#include "apeiron/core/HyperArena.hpp"
#include "apeiron/query/Executor.hpp"
#include "test_helpers.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <map>
#include <memory>
#include <utility>
#include <vector>

using namespace apeiron;
using namespace apeiron::core;
using namespace apeiron::query;
using apeiron::test::TempFile;

// ---- Helpers ------------------------------------------------------------------

/// Build a SearchResult row (entity_id carries the graph node id).
static SearchResult cand(uint32_t node, float dist) {
    return SearchResult{.entity_id = static_cast<EntityId>(node),
                       .distance = dist};
}

/// Exact passthrough assertion: same size, same ids, same order, same scores.
static void expect_passthrough(const std::vector<SearchResult>& in,
                               const std::vector<SearchResult>& out) {
    ASSERT_EQ(out.size(), in.size());
    for (std::size_t i = 0; i < in.size(); ++i) {
        EXPECT_EQ(out[i].entity_id, in[i].entity_id) << "at index " << i;
        EXPECT_FLOAT_EQ(out[i].distance, in[i].distance) << "at index " << i;
    }
}

// ---- Reranker unit tests -------------------------------------------------------

// 6-node world. Query node 0 has an Original edge to node 1 and a
// Hallucinated edge (a Cannistraci-Hebb proposal) to node 4; nodes 2
// and 5 share a Physarum edge unrelated to the query.
class GraphRerankTest : public ::testing::Test {
protected:
    void SetUp() override {
        graph = Graph(6);
        graph.add_edge(0, 1, 1.0f, 1.0f, EdgeType::Original);
        graph.add_edge(2, 5, 0.7f, 1.0f, EdgeType::Physarum);
        graph.add_edge(0, 4, 0.5f, 2.0f, EdgeType::Hallucinated);
    }

    /// Candidates for query node 0 in pure HNSW distance order.
    static std::vector<SearchResult> make_candidates() {
        return {cand(1, 0.10f),   // Original-linked to 0
                cand(2, 0.20f), cand(3, 0.30f),
                cand(4, 0.40f),   // Hallucinated-linked to 0
                cand(5, 0.50f)};
    }

    Graph graph;
};

/// The pre-v1.1 configuration: predicted links earn the strongest bonus.
static GraphRerankConfig legacy() {
    GraphRerankConfig cfg;
    cfg.hallucinated_bonus = kLegacyPredictedBonus;
    return cfg;
}

TEST_F(GraphRerankTest, DefaultGivesPredictedLinksNoRank) {
    // Spec RET-02: by default a CH proposal (Hallucinated) earns nothing;
    // an observed link still does.
    GraphReranker reranker;
    auto ranked = reranker.rerank(0, make_candidates(), &graph);
    ASSERT_EQ(ranked.size(), 5u);
    for (std::size_t i = 0; i < ranked.size(); ++i) {
        EXPECT_EQ(ranked[i].entity_id, make_candidates()[i].entity_id);
    }
    // Observed link at 0.30 vs unlinked at 0.25: 0.30 - 0.075 < 0.25.
    auto observed = reranker.rerank(0, {cand(2, 0.25f), cand(1, 0.30f)}, &graph);
    EXPECT_EQ(observed[0].entity_id, 1u);
    // Predicted link at 0.26 vs unlinked at 0.25: no promotion.
    auto predicted = reranker.rerank(0, {cand(2, 0.25f), cand(4, 0.26f)}, &graph);
    EXPECT_EQ(predicted[0].entity_id, 2u);
}

TEST_F(GraphRerankTest, PromotesHallucinatedLink) {
    GraphReranker reranker(legacy());  // weight 0.15, predicted bonus 1.0
    auto ranked = reranker.rerank(0, make_candidates(), &graph);

    ASSERT_EQ(ranked.size(), 5u);
    // Adjusted: 1→0.10−0.075, 2→0.20, 4→0.40−0.15, 3→0.30, 5→0.50
    EXPECT_EQ(ranked[0].entity_id, 1u);
    EXPECT_EQ(ranked[1].entity_id, 2u);
    EXPECT_EQ(ranked[2].entity_id, 4u) << "CH link must promote node 4";
    EXPECT_EQ(ranked[3].entity_id, 3u);
    EXPECT_EQ(ranked[4].entity_id, 5u);

    // Reported distances stay the true HNSW distances (pure reorder).
    EXPECT_NEAR(ranked[2].distance, 0.40f, 1e-6f);
}

TEST_F(GraphRerankTest, HallucinatedOutranksOtherEdgeTypes) {
    // Two linked candidates: node 1 (Original, dist 0.30) and node 4
    // (Hallucinated, dist 0.35). The stronger Hallucinated bonus must
    // flip the pure-distance order: 0.35−0.15 < 0.30−0.075 (legacy only).
    GraphReranker reranker(legacy());
    auto ranked = reranker.rerank(
        0, {cand(1, 0.30f), cand(4, 0.35f)}, &graph);
    ASSERT_EQ(ranked.size(), 2u);
    EXPECT_EQ(ranked[0].entity_id, 4u);
    EXPECT_EQ(ranked[1].entity_id, 1u);
}

TEST_F(GraphRerankTest, WeightZeroPassthrough) {
    GraphRerankConfig cfg;
    cfg.weight = 0.0f;
    GraphReranker reranker(cfg);
    auto in = make_candidates();
    expect_passthrough(in, reranker.rerank(0, in, &graph));
}

TEST_F(GraphRerankTest, NoGraphPassthrough) {
    GraphReranker reranker;
    auto in = make_candidates();
    expect_passthrough(in, reranker.rerank(0, in, nullptr));
}

TEST_F(GraphRerankTest, UnknownQueryNodePassthrough) {
    GraphReranker reranker;
    auto in = make_candidates();
    expect_passthrough(in, reranker.rerank(999, in, &graph));
}

TEST_F(GraphRerankTest, CandidateOutOfRangeGetsNoBonus) {
    // A candidate id beyond the graph's node range must not throw and
    // must not be reordered ahead of better candidates.
    GraphReranker reranker;
    auto ranked = reranker.rerank(
        0, {cand(1, 0.30f), cand(500, 0.10f)}, &graph);
    ASSERT_EQ(ranked.size(), 2u);
    EXPECT_EQ(ranked[0].entity_id, 500u);  // unlinked → keeps distance rank
    EXPECT_EQ(ranked[1].entity_id, 1u);   // 0.30−0.075 still last
}

TEST_F(GraphRerankTest, DeterministicSameInputSameOutput) {
    GraphReranker reranker;
    auto a = reranker.rerank(0, make_candidates(), &graph);
    auto b = reranker.rerank(0, make_candidates(), &graph);
    ASSERT_EQ(a.size(), b.size());
    for (std::size_t i = 0; i < a.size(); ++i) {
        EXPECT_EQ(a[i].entity_id, b[i].entity_id);
        EXPECT_FLOAT_EQ(a[i].distance, b[i].distance);
    }
}

TEST_F(GraphRerankTest, PureReorderNeverAddsOrDrops) {
    GraphReranker reranker;
    auto in = make_candidates();
    auto out = reranker.rerank(0, in, &graph);

    ASSERT_EQ(out.size(), in.size());
    auto key = [](const SearchResult& r) {
        return std::pair<EntityId, float>(r.entity_id, r.distance);
    };
    std::vector<std::pair<EntityId, float>> before, after;
    for (std::size_t i = 0; i < in.size(); ++i) {
        before.push_back(key(in[i]));
        after.push_back(key(out[i]));
    }
    std::sort(before.begin(), before.end());
    std::sort(after.begin(), after.end());
    EXPECT_EQ(before, after);
}

TEST_F(GraphRerankTest, TiesKeepInputOrder) {
    // Nodes 2 and 3 are both unlinked to the query and tie on distance:
    // the incoming order must survive the stable rerank.
    GraphReranker reranker;
    auto ranked = reranker.rerank(
        0, {cand(2, 0.25f), cand(3, 0.25f)}, &graph);
    ASSERT_EQ(ranked.size(), 2u);
    EXPECT_EQ(ranked[0].entity_id, 2u);
    EXPECT_EQ(ranked[1].entity_id, 3u);
}

TEST_F(GraphRerankTest, DirectedReverseLinkStillCounts) {
    // One-sided link 3 → 0 (the query node is the target): candidate 3
    // is still a graph-neighbour of node 0 and must be promoted.
    Graph g(4);
    g.add_directed_edge(3, 0, 0.5f, 2.0f, EdgeType::Original);
    GraphReranker reranker;
    auto ranked = reranker.rerank(
        0, {cand(1, 0.30f), cand(2, 0.31f), cand(3, 0.35f)}, &g);
    // Adjusted: 1→0.30, 2→0.31, 3→0.35−0.075 (an observed link)
    ASSERT_EQ(ranked.size(), 3u);
    EXPECT_EQ(ranked[0].entity_id, 3u);
    EXPECT_EQ(ranked[1].entity_id, 1u);
    EXPECT_EQ(ranked[2].entity_id, 2u);
}

TEST_F(GraphRerankTest, ConfigDefaults) {
    GraphRerankConfig cfg;
    EXPECT_FLOAT_EQ(cfg.weight, 0.15f);
    EXPECT_FLOAT_EQ(cfg.hallucinated_bonus, 0.0f);  // RET-02
    EXPECT_LT(cfg.hallucinated_bonus, cfg.linked_bonus);
    EXPECT_FLOAT_EQ(cfg.linked_bonus, 0.5f);
    EXPECT_FLOAT_EQ(kLegacyPredictedBonus, 1.0f);
}

TEST_F(GraphRerankTest, ConfigAccessor) {
    GraphRerankConfig cfg;
    cfg.weight = 0.9f;
    GraphReranker reranker(cfg);
    EXPECT_FLOAT_EQ(reranker.config().weight, 0.9f);
}

// ---- Executor wiring (fake HNSW callback) --------------------------------------

class RerankExecutorTest : public ::testing::Test {
protected:
    void SetUp() override {
        graph = Graph(6);
        graph.add_edge(0, 1, 1.0f, 1.0f, EdgeType::Original);
        graph.add_edge(0, 4, 0.5f, 2.0f, EdgeType::Hallucinated);
        ctx.graph = &graph;
        ctx.graph_rerank_weight = 0.15f;
        ctx.graph_rerank_predicted_bonus = kLegacyPredictedBonus;  // legacy reproduction
        // Fake HNSW: returns up to k candidates in ascending distance
        // order; node 4 sits 4th by pure distance. Records the k the
        // executor asked for so tests can pin the widening behaviour.
        ctx.nn_search = [this](uint32_t, uint32_t k)
            -> std::vector<std::pair<uint32_t, float>> {
            requested = k;
            const std::pair<uint32_t, float> all[] = {
                {1, 0.10f}, {2, 0.20f}, {3, 0.30f}, {4, 0.40f}, {5, 0.50f}};
            const auto n = std::min<std::size_t>(k, 5);
            return std::vector<std::pair<uint32_t, float>>(all, all + n);
        };
    }

    Graph graph;
    ExecutorContext ctx;
    uint32_t requested = 0;
};

TEST_F(RerankExecutorTest, NearestReranksPromotedIntoTopK) {
    Executor exec(ctx);
    auto result = exec.run("NEAREST 0 k=3");
    EXPECT_TRUE(result.success);

    // Widened fetch: max(k=3, floor=50) — no HNSW index attached here.
    EXPECT_EQ(requested, 50u);

    auto* rows = std::get_if<std::vector<NodeRow>>(&result.data);
    ASSERT_NE(rows, nullptr);
    ASSERT_EQ(rows->size(), 3u);
    // Pure distance top-3 would be {1,2,3}; the Hallucinated link gives
    // node 4 an adjusted score of 0.25, beating node 3's 0.30.
    EXPECT_EQ((*rows)[0].node_id, 1u);
    EXPECT_EQ((*rows)[1].node_id, 2u);
    EXPECT_EQ((*rows)[2].node_id, 4u);
    EXPECT_NEAR((*rows)[2].ch_score, 0.40f, 1e-6f);  // true distance kept
    EXPECT_EQ(result.message.compare(0, 14, "3 nearest of 0"), 0);
}

TEST_F(RerankExecutorTest, NearestDefaultDoesNotPromotePredictedLinks) {
    ctx.graph_rerank_predicted_bonus = ExecutorContext{}.graph_rerank_predicted_bonus;
    EXPECT_FLOAT_EQ(ctx.graph_rerank_predicted_bonus, 0.0f);
    Executor exec(ctx);
    auto result = exec.run("NEAREST 0 k=3");
    ASSERT_TRUE(result.success);
    auto* rows = std::get_if<std::vector<NodeRow>>(&result.data);
    ASSERT_NE(rows, nullptr);
    ASSERT_EQ(rows->size(), 3u);
    // Node 4's only advantage was the predicted link: it stays out.
    EXPECT_EQ((*rows)[0].node_id, 1u);
    EXPECT_EQ((*rows)[1].node_id, 2u);
    EXPECT_EQ((*rows)[2].node_id, 3u);
}

TEST_F(RerankExecutorTest, NearestDisabledKeepsDistanceOrder) {
    ctx.graph_rerank_weight = 0.0f;
    Executor exec(ctx);
    auto result = exec.run("NEAREST 0 k=3");
    EXPECT_TRUE(result.success);

    // No widening when rerank is disabled: the fetch is exactly k.
    EXPECT_EQ(requested, 3u);

    auto* rows = std::get_if<std::vector<NodeRow>>(&result.data);
    ASSERT_NE(rows, nullptr);
    ASSERT_EQ(rows->size(), 3u);
    EXPECT_EQ((*rows)[0].node_id, 1u);
    EXPECT_EQ((*rows)[1].node_id, 2u);
    EXPECT_EQ((*rows)[2].node_id, 3u);
}

TEST_F(RerankExecutorTest, NearestRerankDeterministicAcrossRuns) {
    Executor exec(ctx);
    auto r1 = exec.run("NEAREST 0 k=3");
    auto r2 = exec.run("NEAREST 0 k=3");
    ASSERT_TRUE(r1.success);
    ASSERT_TRUE(r2.success);

    auto* a = std::get_if<std::vector<NodeRow>>(&r1.data);
    auto* b = std::get_if<std::vector<NodeRow>>(&r2.data);
    ASSERT_NE(a, nullptr);
    ASSERT_NE(b, nullptr);
    ASSERT_EQ(a->size(), b->size());
    for (std::size_t i = 0; i < a->size(); ++i) {
        EXPECT_EQ((*a)[i].node_id, (*b)[i].node_id);
        EXPECT_FLOAT_EQ((*a)[i].ch_score, (*b)[i].ch_score);
    }
}

// ---- Arena end-to-end: real HNSW + graph with a Hallucinated edge -------------

class RerankArenaTest : public ::testing::Test {
protected:
    static constexpr std::size_t kDim = 32;
    static constexpr uint32_t kNodes = 8;

    void SetUp() override {
        ArenaOptions opts{};
        opts.path = tmp_.path();
        opts.size_mb = 16;  // Small arena for tests
        opts.entity_capacity = 64;
        opts.create_if_missing = true;
        arena_ = std::make_unique<HyperArena>(opts);

        // Entity i's vector: i/10 along axis 0, so the L2 distance from
        // entity 0 (the all-zero vector) is i/10 — a known order.
        for (uint32_t i = 0; i < kNodes; ++i) {
            std::vector<float> v(kDim, 0.0f);
            v[0] = static_cast<float>(i) * 0.1f;
            vectors_[i] = std::move(v);
        }

        HNSWConfig cfg{
            .M = 8,
            .ef_construction = 50,
            .ef_search = 20,
            .max_layers = 4,
            .dim = static_cast<uint32_t>(kDim),
            .metric = simd::Metric::L2,
        };
        index_ = std::make_unique<HNSWIndex>(
            *arena_, cfg, [this](EntityId eid) -> const float* {
                auto it = vectors_.find(eid);
                return it == vectors_.end() ? nullptr : it->second.data();
            });
        index_->seed(42);
        // Index rows must be live entities: search() emits only those
        // (spec v1.1 RET-03), so allocate before inserting.
        for (uint32_t i = 0; i < kNodes; ++i) {
            ASSERT_EQ(arena_->entities().allocate(), std::optional<EntityId>{i});
            ASSERT_TRUE(index_->insert(i).has_value());
        }

        graph_ = std::make_unique<Graph>(kNodes);
        graph_->add_edge(0, 1, 1.0f, 1.0f, EdgeType::Original);
        graph_->add_edge(0, 4, 0.5f, 2.0f, EdgeType::Hallucinated);

        ctx_.graph = graph_.get();
        ctx_.hnsw_index = index_.get();
        ctx_.graph_rerank_weight = 0.15f;
        ctx_.graph_rerank_predicted_bonus = kLegacyPredictedBonus;  // legacy reproduction
        // Mirror the ArenaSession wiring: HNSW k-NN over the node's own
        // vector, entity ids translated to node ids, self excluded.
        auto* idx = index_.get();
        ctx_.nn_search = [this, idx](uint32_t node_id, uint32_t k)
            -> std::vector<std::pair<uint32_t, float>> {
            requested = k;
            auto it = vectors_.find(static_cast<EntityId>(node_id));
            if (it == vectors_.end()) return {};
            auto hits = idx->search(
                it->second.data(), static_cast<std::size_t>(k) + 1);
            std::vector<std::pair<uint32_t, float>> out;
            out.reserve(hits.size());
            for (auto& h : hits) {
                const auto nid = static_cast<uint32_t>(h.entity_id);
                if (nid == node_id) continue;
                out.emplace_back(nid, h.distance);
            }
            return out;
        };
    }

    TempFile tmp_;
    std::unique_ptr<HyperArena> arena_;
    std::map<EntityId, std::vector<float>> vectors_;
    std::unique_ptr<HNSWIndex> index_;
    std::unique_ptr<Graph> graph_;
    ExecutorContext ctx_;
    uint32_t requested = 0;
};

TEST_F(RerankArenaTest, NearestRerankEndToEnd) {
    Executor exec(ctx_);
    auto result = exec.run("NEAREST 0 k=3");
    EXPECT_TRUE(result.success);

    // Widened fetch: max(k=3, ef_search=20) from the attached index.
    EXPECT_EQ(requested, 20u);

    auto* rows = std::get_if<std::vector<NodeRow>>(&result.data);
    ASSERT_NE(rows, nullptr);
    ASSERT_EQ(rows->size(), 3u);
    // simd::Metric::L2 is SQUARED Euclidean (SimdVec.hpp), so the pure
    // distances are 0.01/0.04/0.09/0.16 for nodes 1/2/3/4 and the
    // pure-distance top-3 is {1,2,3}. The Hallucinated 0–4 link
    // adjusts node 4 to 0.16−0.15=0.01, beating node 2's 0.04 — a clean
    // promotion from distance-rank 4 into the top-3.
    EXPECT_EQ((*rows)[0].node_id, 1u);
    EXPECT_EQ((*rows)[1].node_id, 4u);
    EXPECT_EQ((*rows)[2].node_id, 2u);
    EXPECT_NEAR((*rows)[1].ch_score, 0.16f, 1e-5f);  // true distance kept
}

TEST_F(RerankArenaTest, NearestDisabledRestoresDistanceOrder) {
    ctx_.graph_rerank_weight = 0.0f;
    Executor exec(ctx_);
    auto result = exec.run("NEAREST 0 k=3");
    EXPECT_TRUE(result.success);

    EXPECT_EQ(requested, 3u);  // no widening when disabled

    auto* rows = std::get_if<std::vector<NodeRow>>(&result.data);
    ASSERT_NE(rows, nullptr);
    ASSERT_EQ(rows->size(), 3u);
    EXPECT_EQ((*rows)[0].node_id, 1u);
    EXPECT_EQ((*rows)[1].node_id, 2u);
    EXPECT_EQ((*rows)[2].node_id, 3u);
}
