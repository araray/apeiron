// ============================================================================
// Apeiron — DrilldownPanel model tests (viz spec phase 10 item 2)
// ============================================================================
//
// DrilldownPanel.cpp is the ImGui TU (it rides the APEIRON_BUILD_VIZ
// layer), but the pure model decisions are inline in the header, so these
// run in every suite — the GUI-less CI trees included:
//   - the honest computable path: identity restriction at the node's OWN
//     vector width (snap.embed_dim deliberately lied about), missing or
//     mismatched neighbor vectors skipped (core's policy) while still
//     diluting the score (compute_node_consistency's degree semantics),
//   - the worst-first row ranking with hand-checkable δ values, the
//     δ <= threshold verdict (at-threshold pins the <= edge), the
//     score > threshold flag (strict), self-loop-once and
//     parallel-edges rows, id-space rows on an id ≠ index snapshot,
//   - the endpoints/embeddings parallel alignment THROUGH the sort,
//   - cross-checks against systems::compute_consistency itself: the
//     per-edge δ (same kernel), the all-vectors score parity, and the
//     pinned divergence when a neighbor lacks a vector (the engine
//     divides by computable edges, the single-node entry point by all
//     incident ones),
//   - the pick's FeatureHighlight (pair and self-loop), the honest
//     no-embedding state, and the nothing-selected state
//
// ============================================================================

#include "apeiron/Apeiron.hpp"
// The umbrella pulls GraphSnapshot but neither the panel contract nor the
// panel header; include directly (header-only here: the inline model
// helpers + core's sheaf engine, so this links in GUI-less trees).
#include "apeiron/viz/DrilldownPanel.hpp"

#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <vector>

using namespace apeiron;
using apeiron::core::GraphSnapshot;
using apeiron::core::EdgeType;
using apeiron::viz::DrilldownPanel;
using DrilldownData = DrilldownPanel::DrilldownData;

namespace {

GraphSnapshot::Node make_node(uint32_t id,
                              std::vector<float> embedding = {}) {
    GraphSnapshot::Node node{};
    node.id = id;
    node.embedding = std::move(embedding);
    return node;
}

// Edges carry node indices (the from_session/GraphRenderer convention);
// corrupt ids are a fact of loaded files, so the helpers must skip them.
GraphSnapshot::Edge make_edge(uint32_t source, uint32_t target,
                             float weight = 0.5f) {
    return GraphSnapshot::Edge{
        source, target, weight, 0.0f, 0.0f,
        static_cast<uint8_t>(EdgeType::Original)};
}

/// Full-snapshot accessors for the engine cross-checks: the same
/// d-wide-vector rule build_drilldown applies, plus a both-sides
/// adjacency (compute_consistency dedups undirected edges itself).
systems::ConsistencyResult run_engine(const GraphSnapshot& snap,
                                     uint32_t d, float threshold = 1.0f) {
    const systems::VectorAccessor get_vector =
        [&snap, d](uint32_t idx) -> const float* {
            return idx < snap.nodes.size() &&
                           snap.nodes[idx].embedding.size() == d
                       ? snap.nodes[idx].embedding.data()
                       : nullptr;
        };
    std::vector<std::vector<std::pair<uint32_t, float>>> adj(
        snap.nodes.size());
    for (const auto& e : snap.edges) {
        if (e.source >= snap.nodes.size() ||
            e.target >= snap.nodes.size()) {
            continue;
        }
        adj[e.source].emplace_back(e.target, e.weight);
        if (e.source != e.target) {
            adj[e.target].emplace_back(e.source, e.weight);
        }
    }
    const systems::NeighborAccessor get_neighbors =
        [&adj](uint32_t idx) { return adj[idx]; };
    systems::SheafConfig config;
    config.threshold = threshold;
    return systems::compute_consistency(
        get_vector, get_neighbors,
        static_cast<uint32_t>(snap.nodes.size()), d, config);
}

} // namespace

// ---- nothing to drill ----------------------------------------------------

TEST(DrilldownModel, UnknownIdYieldsNothingToDrill) {
    GraphSnapshot snap;
    snap.nodes.push_back(make_node(0, {0.0f, 0.0f}));
    snap.nodes.push_back(make_node(1, {3.0f, 4.0f}));
    snap.edges.push_back(make_edge(0, 1));

    // An id that is not a node at all — kInvalidNode included.
    for (const uint32_t bad : {apeiron::core::kInvalidNode, 42u}) {
        const DrilldownData data = DrilldownPanel::build_drilldown(snap, bad);
        EXPECT_FALSE(data.ok);
        EXPECT_EQ(data.node, bad);  // echoed, never rewritten
        EXPECT_TRUE(data.edges.empty());
        EXPECT_TRUE(data.endpoint_embeddings.empty());
        EXPECT_TRUE(data.embedding.empty());
    }
    // Empty snapshot: the same nothing-selected state.
    GraphSnapshot empty;
    const DrilldownData none = DrilldownPanel::build_drilldown(empty, 0);
    EXPECT_FALSE(none.ok);

    // The index-space enumeration guards its own input too.
    EXPECT_TRUE(DrilldownPanel::incident_indices(snap, 99).empty());
}

// ---- incident edge enumeration --------------------------------------------

TEST(DrilldownModel, IncidentIndicesBothDirectionsSelfLoopCorrupt) {
    GraphSnapshot snap;
    for (uint32_t i = 0; i < 5; ++i) {
        snap.nodes.push_back(make_node(i));
    }
    snap.edges.push_back(make_edge(1, 0));  // reversed: lands from target
    snap.edges.push_back(make_edge(1, 2));
    snap.edges.push_back(make_edge(2, 1));  // parallel, other direction
    snap.edges.push_back(make_edge(1, 1));  // self-loop: once
    snap.edges.push_back(make_edge(1, 9));  // corrupt target
    snap.edges.push_back(make_edge(9, 1));  // corrupt source

    const auto incident = DrilldownPanel::incident_indices(snap, 1);
    ASSERT_EQ(incident.size(), std::size_t{4});
    // Scan order: (1,0), (1,2), (2,1), (1,1) — a self-loop once,
    // parallel edges apart, corrupt edges gone.
    EXPECT_EQ(incident[0].first, 0u);
    EXPECT_EQ(incident[1].first, 2u);
    EXPECT_EQ(incident[2].first, 2u);
    EXPECT_EQ(incident[3].first, 1u);
    EXPECT_FLOAT_EQ(incident[0].second, 0.5f);
}

// ---- the ranked rows ------------------------------------------------------

TEST(DrilldownModel, RowsWorstFirstDeltaAndVerdicts) {
    GraphSnapshot snap;
    snap.embed_dim = 2;
    snap.nodes.push_back(make_node(0, {0.0f, 0.0f}));
    snap.nodes.push_back(make_node(1, {3.0f, 4.0f}));   // δ = 5
    snap.nodes.push_back(make_node(2, {1.0f, 0.0f}));   // δ = 1
    snap.nodes.push_back(make_node(3, {0.0f, 3.0f}));   // δ = 3
    snap.edges.push_back(make_edge(0, 1));
    snap.edges.push_back(make_edge(0, 2));
    snap.edges.push_back(make_edge(3, 0));  // reversed: still incident

    const DrilldownData data =
        DrilldownPanel::build_drilldown(snap, 0, 1.0f);
    ASSERT_TRUE(data.ok);
    ASSERT_EQ(data.edges.size(), std::size_t{3});

    // Worst first: δ 5, 3, 1; ties would keep snapshot edge order.
    EXPECT_EQ(data.edges[0].source, 0u);
    EXPECT_EQ(data.edges[0].target, 1u);
    EXPECT_FLOAT_EQ(data.edges[0].delta, 5.0f);
    EXPECT_FALSE(data.edges[0].consistent);  // 5 > 1
    EXPECT_EQ(data.edges[1].target, 3u);
    EXPECT_FLOAT_EQ(data.edges[1].delta, 3.0f);
    EXPECT_FALSE(data.edges[1].consistent);  // 3 > 1
    EXPECT_EQ(data.edges[2].target, 2u);
    EXPECT_FLOAT_EQ(data.edges[2].delta, 1.0f);
    EXPECT_TRUE(data.edges[2].consistent);   // 1 <= 1

    // The score is core's single-node contract: mean over the three
    // δs (all neighbors carry vectors), flagged strictly above 1.
    EXPECT_EQ(data.score.node_id, 0u);
    EXPECT_EQ(data.score.degree, 3u);
    EXPECT_FLOAT_EQ(data.score.score, 3.0f);
    EXPECT_FLOAT_EQ(data.score.max_edge_delta, 5.0f);
    EXPECT_TRUE(data.score.flagged);

    // The endpoint embeddings rode the sort: [i] is edges[i]'s other
    // endpoint's vector.
    ASSERT_EQ(data.endpoint_embeddings.size(), std::size_t{3});
    EXPECT_EQ(data.endpoint_embeddings[0],
              (std::vector<float>{3.0f, 4.0f}));
    EXPECT_EQ(data.endpoint_embeddings[1],
              (std::vector<float>{0.0f, 3.0f}));
    EXPECT_EQ(data.endpoint_embeddings[2],
              (std::vector<float>{1.0f, 0.0f}));
    EXPECT_EQ(data.embedding, (std::vector<float>{0.0f, 0.0f}));
}

TEST(DrilldownModel, ThresholdMovesVerdictsNotScore) {
    GraphSnapshot snap;
    snap.nodes.push_back(make_node(0, {0.0f, 0.0f}));
    snap.nodes.push_back(make_node(1, {3.0f, 4.0f}));
    snap.nodes.push_back(make_node(2, {1.0f, 0.0f}));
    snap.nodes.push_back(make_node(3, {0.0f, 3.0f}));
    snap.edges.push_back(make_edge(0, 1));
    snap.edges.push_back(make_edge(0, 2));
    snap.edges.push_back(make_edge(0, 3));

    const DrilldownData data =
        DrilldownPanel::build_drilldown(snap, 0, 3.0f);
    ASSERT_EQ(data.edges.size(), std::size_t{3});
    // δ <= threshold: exactly-at pins consistent (the <= edge).
    EXPECT_FALSE(data.edges[0].consistent);  // 5 > 3
    EXPECT_TRUE(data.edges[1].consistent);    // 3 <= 3
    EXPECT_TRUE(data.edges[2].consistent);    // 1 <= 3
    // The score does not move with the threshold; the flag does — and
    // core's flag is strict: score 3 at threshold 3 does NOT flag.
    EXPECT_FLOAT_EQ(data.score.score, 3.0f);
    EXPECT_FALSE(data.score.flagged);
}

TEST(DrilldownModel, SelfLoopRowOnceAndHighlight) {
    GraphSnapshot snap;
    snap.nodes.push_back(make_node(0, {0.0f, 0.0f}));
    snap.nodes.push_back(make_node(1, {3.0f, 4.0f}));
    snap.edges.push_back(make_edge(0, 0));  // self-loop: one row, δ = 0
    snap.edges.push_back(make_edge(0, 1));

    const DrilldownData data =
        DrilldownPanel::build_drilldown(snap, 0, 1.0f);
    ASSERT_EQ(data.edges.size(), std::size_t{2});
    EXPECT_FLOAT_EQ(data.edges[0].delta, 5.0f);
    EXPECT_FLOAT_EQ(data.edges[1].delta, 0.0f);  // identity: ‖v − v‖ = 0
    EXPECT_EQ(data.edges[1].source, 0u);
    EXPECT_EQ(data.edges[1].target, 0u);         // node → itself
    EXPECT_TRUE(data.edges[1].consistent);
    // The self-loop counts once toward degree and dilutes the score.
    EXPECT_EQ(data.score.degree, 2u);
    EXPECT_FLOAT_EQ(data.score.score, 2.5f);

    // The pick's highlight: both endpoints, or one node for a self-loop.
    const viz::FeatureHighlight hl_pair =
        DrilldownPanel::picked_edge_highlight(4, 9);
    EXPECT_EQ(hl_pair.nodes, (std::vector<uint32_t>{4, 9}));
    ASSERT_EQ(hl_pair.edges.size(), std::size_t{1});
    EXPECT_EQ(hl_pair.edges[0].first, 4u);
    EXPECT_EQ(hl_pair.edges[0].second, 9u);
    const viz::FeatureHighlight hl_loop =
        DrilldownPanel::picked_edge_highlight(7, 7);
    EXPECT_EQ(hl_loop.nodes, (std::vector<uint32_t>{7}));
    ASSERT_EQ(hl_loop.edges.size(), std::size_t{1});
    EXPECT_EQ(hl_loop.edges[0].first, 7u);
    EXPECT_EQ(hl_loop.edges[0].second, 7u);
}

TEST(DrilldownModel, MissingVectorNeighborSkipsRowButDilutesScore) {
    GraphSnapshot snap;
    snap.nodes.push_back(make_node(0, {0.0f, 0.0f}));
    snap.nodes.push_back(make_node(1, {3.0f, 4.0f}));
    snap.nodes.push_back(make_node(2));           // no vector: no row
    snap.nodes.push_back(make_node(3, {1.0f, 0.0f}));
    snap.edges.push_back(make_edge(0, 1));
    snap.edges.push_back(make_edge(0, 2));
    snap.edges.push_back(make_edge(0, 3));

    const DrilldownData data =
        DrilldownPanel::build_drilldown(snap, 0, 1.0f);
    ASSERT_EQ(data.edges.size(), std::size_t{2});  // the δ 5 and δ 1 rows
    EXPECT_EQ(data.edges[0].target, 1u);
    EXPECT_EQ(data.edges[1].target, 3u);
    // Core's single-node contract: the missing neighbor has no δ but
    // still counts in degree, so the score is (5 + 1) / 3, not / 2.
    EXPECT_EQ(data.score.degree, 3u);
    EXPECT_FLOAT_EQ(data.score.score, 2.0f);
    EXPECT_FLOAT_EQ(data.score.max_edge_delta, 5.0f);
    EXPECT_TRUE(data.score.flagged);

    // The pinned divergence, in executable form: compute_consistency
    // divides by computable edges only, so the engine's node score for
    // the same node is (5 + 1) / 2 — the drill-down follows the
    // single-node entry point instead (header banner).
    const systems::ConsistencyResult engine = run_engine(snap, 2);
    ASSERT_LT(0u, engine.num_nodes());
    EXPECT_FLOAT_EQ(engine.node_scores[0].score, 3.0f);
    EXPECT_EQ(engine.node_scores[0].degree, 2u);
}

TEST(DrilldownModel, MismatchedWidthIsMissingAndEmbedDimIgnored) {
    GraphSnapshot snap;
    snap.embed_dim = 777;  // lying metadata: must not be consulted
    snap.nodes.push_back(make_node(0, {0.0f, 0.0f}));   // d = 2
    snap.nodes.push_back(make_node(1, {1.0f, 0.0f, 9.0f}));  // width 3
    snap.nodes.push_back(make_node(2, {3.0f, 4.0f}));
    snap.edges.push_back(make_edge(0, 1));
    snap.edges.push_back(make_edge(0, 2));

    const DrilldownData data =
        DrilldownPanel::build_drilldown(snap, 0, 1.0f);
    // The width-3 neighbor is core's missing-vector case: skipped from the
    // rows, counted in the degree.
    ASSERT_EQ(data.edges.size(), std::size_t{1});
    EXPECT_EQ(data.edges[0].target, 2u);
    EXPECT_FLOAT_EQ(data.edges[0].delta, 5.0f);
    EXPECT_EQ(data.score.degree, 2u);
    EXPECT_FLOAT_EQ(data.score.score, 2.5f);
}

TEST(DrilldownModel, NoEmbeddingIsTheHonestNoDataState) {
    GraphSnapshot snap;
    snap.embed_dim = 2;
    snap.nodes.push_back(make_node(0));           // the drilled node: no vector
    snap.nodes.push_back(make_node(1, {3.0f, 4.0f}));
    snap.edges.push_back(make_edge(0, 1));

    const DrilldownData data =
        DrilldownPanel::build_drilldown(snap, 0, 1.0f);
    EXPECT_TRUE(data.ok);           // the node exists…
    EXPECT_TRUE(data.embedding.empty());   // …but carries no vector
    EXPECT_TRUE(data.edges.empty());       // nothing computable
    EXPECT_TRUE(data.endpoint_embeddings.empty());
    // Core's early return for a vector-less node: score 0, degree 0,
    // not flagged — the panel shows the honest line instead of reading
    // these numbers as a consistency verdict.
    EXPECT_EQ(data.score.node_id, 0u);
    EXPECT_EQ(data.score.degree, 0u);
    EXPECT_FLOAT_EQ(data.score.score, 0.0f);
    EXPECT_FALSE(data.score.flagged);
}

TEST(DrilldownModel, RowsSpeakNodeIdsNotIndices) {
    GraphSnapshot snap;
    snap.nodes.push_back(make_node(7, {0.0f, 0.0f}));  // index 0
    snap.nodes.push_back(make_node(3, {3.0f, 4.0f}));  // index 1
    snap.nodes.push_back(make_node(5, {1.0f, 0.0f}));  // index 2
    snap.edges.push_back(make_edge(0, 1));             // ids 7 ↔ 3
    snap.edges.push_back(make_edge(1, 2));             // ids 3 ↔ 5

    const DrilldownData from7 = DrilldownPanel::build_drilldown(snap, 7);
    ASSERT_EQ(from7.edges.size(), std::size_t{1});
    EXPECT_EQ(from7.edges[0].source, 7u);
    EXPECT_EQ(from7.edges[0].target, 3u);
    EXPECT_FLOAT_EQ(from7.edges[0].delta, 5.0f);
    EXPECT_EQ(from7.score.node_id, 7u);

    // Node 3 (index 1) sees both its neighbors; δ(3,4 → 1,0) = √20.
    const DrilldownData from3 = DrilldownPanel::build_drilldown(snap, 3);
    ASSERT_EQ(from3.edges.size(), std::size_t{2});
    EXPECT_EQ(from3.edges[0].source, 3u);
    EXPECT_EQ(from3.edges[0].target, 7u);
    EXPECT_FLOAT_EQ(from3.edges[0].delta, 5.0f);
    EXPECT_EQ(from3.edges[1].target, 5u);
    EXPECT_FLOAT_EQ(from3.edges[1].delta, std::sqrt(20.0f));
    EXPECT_EQ(from3.score.node_id, 3u);
    EXPECT_EQ(from3.endpoint_embeddings[0],
              (std::vector<float>{0.0f, 0.0f}));
    EXPECT_EQ(from3.endpoint_embeddings[1],
              (std::vector<float>{1.0f, 0.0f}));
}

TEST(DrilldownModel, ParallelEdgesKeepTheirOwnRows) {
    GraphSnapshot snap;
    snap.nodes.push_back(make_node(0, {0.0f, 0.0f}));
    snap.nodes.push_back(make_node(1, {3.0f, 4.0f}));
    snap.edges.push_back(make_edge(0, 1, 0.4f));
    snap.edges.push_back(make_edge(0, 1, 0.6f));  // parallel: its own row

    const DrilldownData data =
        DrilldownPanel::build_drilldown(snap, 0, 1.0f);
    ASSERT_EQ(data.edges.size(), std::size_t{2});
    EXPECT_EQ(data.edges[0].target, 1u);
    EXPECT_EQ(data.edges[1].target, 1u);
    EXPECT_FLOAT_EQ(data.edges[0].delta, 5.0f);
    EXPECT_FLOAT_EQ(data.edges[1].delta, 5.0f);
    EXPECT_EQ(data.score.degree, 2u);
    EXPECT_FLOAT_EQ(data.score.score, 5.0f);
    EXPECT_EQ(data.endpoint_embeddings[0],
              (std::vector<float>{3.0f, 4.0f}));
    EXPECT_EQ(data.endpoint_embeddings[1],
              (std::vector<float>{3.0f, 4.0f}));
}

// ---- the engine cross-check --------------------------------------------------

TEST(DrilldownModel, DeltasMatchEngineComputeConsistency) {
    GraphSnapshot snap;
    snap.embed_dim = 2;
    snap.nodes.push_back(make_node(0, {0.0f, 0.0f}));
    snap.nodes.push_back(make_node(1, {3.0f, 4.0f}));
    snap.nodes.push_back(make_node(2, {1.0f, 0.0f}));
    snap.nodes.push_back(make_node(3, {0.0f, 3.0f}));
    snap.edges.push_back(make_edge(0, 1));
    snap.edges.push_back(make_edge(0, 2));
    snap.edges.push_back(make_edge(0, 3));
    snap.edges.push_back(make_edge(1, 2));

    const DrilldownData data =
        DrilldownPanel::build_drilldown(snap, 0, 1.0f);
    const systems::ConsistencyResult engine = run_engine(snap, 2);

    // Every drill row δ equals the engine's δ for the same unordered
    // endpoint pair (the engine orients u < v and speaks indices;
    // both ends map through snap.nodes[idx].id). 4 edges ≤ the
    // worst-10 cap, so all of them are in worst_edges.
    ASSERT_EQ(engine.worst_edges.size(), std::size_t{4});
    for (const auto& row : data.edges) {
        bool matched = false;
        for (const auto& we : engine.worst_edges) {
            const uint32_t lo_id = snap.nodes[we.source].id;
            const uint32_t hi_id = snap.nodes[we.target].id;
            const bool pair_match =
                (row.source == lo_id && row.target == hi_id) ||
                (row.source == hi_id && row.target == lo_id);
            if (pair_match) {
                EXPECT_FLOAT_EQ(row.delta, we.delta);
                EXPECT_EQ(row.consistent, we.consistent);
                matched = true;
            }
        }
        EXPECT_TRUE(matched);
    }

    // With every vector present the two entry points agree exactly: the
    // score, the max, the degree, the flag.
    EXPECT_FLOAT_EQ(data.score.score, engine.node_scores[0].score);
    EXPECT_FLOAT_EQ(data.score.max_edge_delta,
                    engine.node_scores[0].max_edge_delta);
    EXPECT_EQ(data.score.degree, engine.node_scores[0].degree);
    EXPECT_EQ(data.score.flagged, engine.node_scores[0].flagged);
}
