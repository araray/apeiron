// tests/test_louvain.cpp
// ============================================================================
// Apeiron — Louvain Community Detection Tests
// ============================================================================
//
// Tests for the Louvain method implementation:
//   - Two disjoint K5 cliques split cleanly with Q = 0.5 (hand-computed:
//     m2 = 40, each community has sigma_in = 20, sigma_tot = 20, so
//     Q = 2·[20/40 − (20/40)²] = 0.5 exactly)
//   - A path graph partitions into contiguous runs (a chain has no reason to
//     produce interleaved communities)
//   - Determinism: the same seed on the same graph reproduces every field
//   - Degenerate inputs: empty, singleton, and edgeless graphs
//
// ============================================================================

#include "apeiron/systems/Louvain.hpp"
#include "apeiron/core/Graph.hpp"

#include <gtest/gtest.h>

#include <limits>

#include <algorithm>
#include <cstdint>
#include <map>
#include <utility>
#include <vector>

using namespace apeiron::systems;
using namespace apeiron::core;

// ============================================================================
// Helper: graph builders
// ============================================================================

namespace {

/// Two disjoint K5 cliques: {0..4} and {5..9}.
Graph make_two_cliques() {
    Graph g(10);
    for (uint32_t i = 0; i < 4; ++i)
        for (uint32_t j = i + 1; j < 5; ++j)
            g.add_edge(i, j);
    for (uint32_t i = 5; i < 9; ++i)
        for (uint32_t j = i + 1; j < 10; ++j)
            g.add_edge(i, j);
    return g;
}

/// Path graph: 0 — 1 — 2 — ... — (n-1).
Graph make_path(uint32_t n) {
    Graph g(n);
    for (uint32_t i = 0; i + 1 < n; ++i)
        g.add_edge(i, i + 1);
    return g;
}

/// Barbell graph: two cliques joined by a single bridge edge.
Graph make_barbell(uint32_t clique_size) {
    uint32_t n = 2 * clique_size;
    Graph g(n);
    for (uint32_t i = 0; i < clique_size; ++i)
        for (uint32_t j = i + 1; j < clique_size; ++j)
            g.add_edge(i, j);
    for (uint32_t i = clique_size; i < n; ++i)
        for (uint32_t j = i + 1; j < n; ++j)
            g.add_edge(i, j);
    g.add_edge(clique_size - 1, clique_size);
    return g;
}

} // anonymous namespace

// ============================================================================
// Community structure tests
// ============================================================================

TEST(LouvainCommunityTest, TwoDisjointCliques) {
    Graph g = make_two_cliques();
    LouvainResult r = louvain(g);

    ASSERT_EQ(r.community_ids.size(), 10u);
    ASSERT_EQ(r.num_communities, 2u);

    // Clean split along the clique boundary.
    const uint32_t c0 = r.community_ids[0];
    const uint32_t c5 = r.community_ids[5];
    ASSERT_NE(c5, c0);
    for (uint32_t i = 0; i < 5; ++i)
        EXPECT_EQ(r.community_ids[i], c0) << "node " << i << " left clique 0";
    for (uint32_t i = 5; i < 10; ++i)
        EXPECT_EQ(r.community_ids[i], c5) << "node " << i << " left clique 1";

    // Q = 0.5 exactly in exact arithmetic; float rounding keeps it well
    // inside (0.45, 0.51].
    EXPECT_GT(r.modularity, 0.45f);
    EXPECT_LE(r.modularity, 0.51f);
}

TEST(LouvainCommunityTest, ChainGraphContiguousCommunities) {
    Graph g = make_path(20);
    LouvainResult r = louvain(g, LouvainConfig{.seed = 7});

    ASSERT_EQ(r.community_ids.size(), 20u);
    ASSERT_GE(r.num_communities, 1u);

    // Every community must form a contiguous run of chain indices: for each
    // id, all nodes between its min and max index share it.
    std::map<uint32_t, std::pair<uint32_t, uint32_t>> span;
    for (uint32_t i = 0; i < 20; ++i) {
        auto [it, inserted] = span.emplace(
            r.community_ids[i], std::make_pair(i, i));
        if (!inserted) {
            it->second.first = std::min(it->second.first, i);
            it->second.second = std::max(it->second.second, i);
        }
    }
    for (const auto& [id, ext] : span) {
        for (uint32_t i = ext.first; i <= ext.second; ++i) {
            ASSERT_EQ(r.community_ids[i], id)
                << "community " << id << " is not contiguous around node " << i;
        }
    }

    // A path's modularity is modest but can exceed 0.5 (the optimum for
    // 1D chains sits around 0.59 for n=20); Q > 0 rules out the
    // degenerate everything-in-one partition, the ceiling rules out nonsense.
    EXPECT_GT(r.modularity, 0.0f);
    EXPECT_LT(r.modularity, 0.7f);
}

TEST(LouvainCommunityTest, DeterministicUnderFixedSeed) {
    Graph g = make_barbell(6);

    LouvainResult a = louvain(g, LouvainConfig{.seed = 42});
    LouvainResult b = louvain(g, LouvainConfig{.seed = 42});
    EXPECT_EQ(a.community_ids, b.community_ids);
    EXPECT_FLOAT_EQ(a.modularity, b.modularity);
    EXPECT_EQ(a.num_communities, b.num_communities);
    EXPECT_EQ(a.levels, b.levels);

    LouvainResult c = louvain(g, LouvainConfig{.seed = 43});
    LouvainResult d = louvain(g, LouvainConfig{.seed = 43});
    EXPECT_EQ(c.community_ids, d.community_ids);
    EXPECT_FLOAT_EQ(c.modularity, d.modularity);
    EXPECT_EQ(c.num_communities, d.num_communities);
    EXPECT_EQ(c.levels, d.levels);
}

// ============================================================================
// Degenerate inputs
// ============================================================================

TEST(LouvainCommunityTest, EmptyAndSingletonGraphs) {
    LouvainResult empty = louvain(Graph(0));
    EXPECT_TRUE(empty.community_ids.empty());
    EXPECT_EQ(empty.num_communities, 0u);
    EXPECT_EQ(empty.levels, 0u);

    LouvainResult single = louvain(Graph(1));
    ASSERT_EQ(single.community_ids.size(), 1u);
    EXPECT_EQ(single.community_ids[0], 0u);
    EXPECT_EQ(single.num_communities, 1u);

    // Edgeless graph: m2 == 0 → singleton communities with Q = 0.
    LouvainResult edgeless = louvain(Graph(5));
    ASSERT_EQ(edgeless.community_ids.size(), 5u);
    for (uint32_t i = 0; i < 5; ++i)
        EXPECT_EQ(edgeless.community_ids[i], i);
    EXPECT_EQ(edgeless.num_communities, 5u);
    EXPECT_FLOAT_EQ(edgeless.modularity, 0.0f);
    EXPECT_EQ(edgeless.levels, 0u);
}

// ---- Resolution γ (spec STR-01) ---------------------------------------------

namespace {
/// Two 5-cliques joined by one bridge.
Graph bridged_cliques() {
    Graph g(10);
    for (uint32_t c = 0; c < 2; ++c)
        for (uint32_t i = 0; i < 5; ++i)
            for (uint32_t j = i + 1; j < 5; ++j) g.add_edge(c * 5 + i, c * 5 + j);
    g.add_edge(4, 5);
    return g;
}
}  // namespace

TEST(LouvainResolution, LowMergesHighSplitsAndTheScoreUsesGamma) {
    const Graph g = bridged_cliques();
    LouvainConfig cfg;
    cfg.seed = 7;
    const auto one = louvain(g, cfg);
    EXPECT_EQ(one.num_communities, 2u);
    // Q at γ=1 for the two cliques: m=21, each side has 10 internal edges
    // and degree total 21: 2·(20/42 − (21/42)²) = 0.452381.
    EXPECT_NEAR(one.modularity, 2.0 * (20.0 / 42.0 - 0.25), 1e-6);
    cfg.resolution = 0.01;
    const auto low = louvain(g, cfg);
    EXPECT_EQ(low.num_communities, 1u);
    EXPECT_NEAR(low.modularity, 1.0 - 0.01, 1e-6);  // all edges inside: 1 − γ
    cfg.resolution = 3.0;
    const auto high = louvain(g, cfg);
    EXPECT_GT(high.num_communities, 2u);
}

// ---- T09 (STR-01): reversed orientation, isolated rows, m = 0 ---------------

namespace {
/// Two one-way 4-cycles joined by a one-way bridge, optionally reversed.
Graph directed_cycles(bool reversed) {
    Graph g(8);
    const auto arc = [&](uint32_t u, uint32_t v) {
        if (reversed) std::swap(u, v);
        g.add_directed_edge(u, v, 1.0f, 1.0f, EdgeType::Original);
    };
    for (uint32_t c = 0; c < 2; ++c)
        for (uint32_t i = 0; i < 4; ++i) arc(c * 4 + i, c * 4 + (i + 1) % 4);
    arc(3, 4);
    return g;
}
}  // namespace

TEST(LouvainT09, ReversingEveryRelationGivesTheSamePartition) {
    LouvainConfig cfg;
    cfg.seed = 3;
    const auto a = louvain(directed_cycles(false), cfg);
    const auto b = louvain(directed_cycles(true), cfg);
    EXPECT_EQ(a.community_ids, b.community_ids);
    EXPECT_FLOAT_EQ(a.modularity, b.modularity);
    // The symmetric projection of a one-way relation is the undirected one.
    Graph u(8);
    for (uint32_t c = 0; c < 2; ++c)
        for (uint32_t i = 0; i < 4; ++i) u.add_edge(c * 4 + i, c * 4 + (i + 1) % 4);
    u.add_edge(3, 4);
    const auto c = louvain(u, cfg);
    EXPECT_EQ(a.community_ids, c.community_ids);
    EXPECT_FLOAT_EQ(a.modularity, c.modularity);
    EXPECT_EQ(a.num_communities, 2u);
    // m = 9: Q = 2·(4/9 − (9/18)²).
    EXPECT_NEAR(a.modularity, 2.0 * (4.0 / 9.0 - 0.25), 1e-6);
}

TEST(LouvainT09, AsymmetricWeightsTakeTheLargerDirection) {
    Graph g(2);
    g.add_directed_edge(0, 1, 2.0f, 1.0f, EdgeType::Original);
    g.add_directed_edge(1, 0, 5.0f, 1.0f, EdgeType::Original);
    Graph h(2);
    h.add_edge(0, 1, 5.0f);
    const auto a = louvain(g, {});
    const auto b = louvain(h, {});
    EXPECT_EQ(a.community_ids, b.community_ids);
    EXPECT_FLOAT_EQ(a.modularity, b.modularity);
    EXPECT_FLOAT_EQ(a.singleton_modularity, b.singleton_modularity);
}

TEST(LouvainT09, IsolatedRowsAreSingletonsAndNoRelationsIsUndefined) {
    Graph g(8);  // two triangles and two isolated rows
    for (uint32_t c = 0; c < 2; ++c)
        for (uint32_t i = 0; i < 3; ++i) g.add_edge(c * 3 + i, c * 3 + (i + 1) % 3);
    const auto r = louvain(g, {});
    EXPECT_TRUE(r.defined);
    EXPECT_EQ(r.num_communities, 4u);
    EXPECT_NE(r.community_ids[6], r.community_ids[7]);
    for (uint32_t i = 0; i < 6; ++i) {
        EXPECT_NE(r.community_ids[i], r.community_ids[6]);
        EXPECT_NE(r.community_ids[i], r.community_ids[7]);
    }
    EXPECT_NEAR(r.modularity, 0.5, 1e-6);          // 2·(3/6 − (6/12)²)
    EXPECT_NEAR(r.singleton_modularity, -1.0 / 6, 1e-6);  // −6·(2/12)²
    EXPECT_EQ(r.end, LouvainEnd::Converged);
    const auto none = louvain(Graph(5), {});
    EXPECT_FALSE(none.defined);
    EXPECT_EQ(none.end, LouvainEnd::NoRelations);
    EXPECT_EQ(none.num_communities, 5u);
    EXPECT_FALSE(louvain(Graph(0), {}).defined);
    EXPECT_FALSE(louvain(Graph(1), {}).defined);
}

TEST(LouvainT09, ALevelCapIsReported) {
    LouvainConfig cfg;
    cfg.max_iterations = 0;
    const auto r = louvain(bridged_cliques(), cfg);
    EXPECT_EQ(r.end, LouvainEnd::LevelCap);
    EXPECT_NEAR(r.modularity, r.singleton_modularity, 1e-6);  // nothing moved
}

TEST(LouvainT09, OneRowWithALoopIsOneCommunityWithQOneMinusGamma) {
    Graph g(1);
    g.add_edge(0, 0, 2.0f);
    LouvainConfig cfg;
    cfg.resolution = 0.5;
    const auto r = louvain(g, cfg);
    EXPECT_TRUE(r.defined);
    EXPECT_EQ(r.num_communities, 1u);
    EXPECT_NEAR(r.modularity, 0.5, 1e-6);
}

// ============================================================================
// Signed relations (spec Part 08, "Typed composition"): the ordinary
// community operator rejects a signed projection unless a named
// transformation is supplied.
// ============================================================================

TEST(LouvainCommunityTest, ANegativeRelationIsRefusedUnlessTransformed) {
    // Two cliques joined by a negative bridge (a "disputes" relation).
    Graph g = make_two_cliques();
    ASSERT_TRUE(g.add_edge(4, 5, -2.0f, 1.0f));
    LouvainConfig cfg;
    cfg.seed = 3;
    const auto refused = louvain(g, cfg);
    EXPECT_EQ(refused.end, LouvainEnd::SignedRelations);
    EXPECT_FALSE(refused.defined);
    EXPECT_EQ(refused.negative_arcs, 2u) << "both arcs of the symmetric relation";
    EXPECT_EQ(refused.num_communities, 10u) << "singleton labels: not a result";

    // drop: the same as the graph without the relation.
    cfg.signed_weights = SignedWeights::DropNegative;
    const auto dropped = louvain(g, cfg);
    const auto plain = louvain(make_two_cliques(), cfg);
    EXPECT_TRUE(dropped.defined);
    EXPECT_EQ(dropped.community_ids, plain.community_ids);
    EXPECT_FLOAT_EQ(dropped.modularity, plain.modularity);
    EXPECT_EQ(dropped.negative_arcs, 2u);
    EXPECT_EQ(g.neighbors(4).back().weight, -2.0f) << "the input graph is not written";

    // absolute: the same as the graph with |w|.
    cfg.signed_weights = SignedWeights::Absolute;
    const auto absolute = louvain(g, cfg);
    Graph positive = make_two_cliques();
    ASSERT_TRUE(positive.add_edge(4, 5, 2.0f, 1.0f));
    const auto pos = louvain(positive, cfg);
    EXPECT_TRUE(absolute.defined);
    EXPECT_EQ(absolute.community_ids, pos.community_ids);
    EXPECT_FLOAT_EQ(absolute.modularity, pos.modularity);

    // A one-way negative arc counts once.
    Graph one = make_two_cliques();
    ASSERT_TRUE(one.add_directed_edge(4, 5, -1.0f, 1.0f));
    cfg.signed_weights = SignedWeights::Reject;
    EXPECT_EQ(louvain(one, cfg).negative_arcs, 1u);
    // A zero weight is not signed.
    Graph zero = make_two_cliques();
    ASSERT_TRUE(zero.add_edge(4, 5, 0.0f, 1.0f));
    EXPECT_EQ(louvain(zero, cfg).end, LouvainEnd::Converged);
}

TEST(LouvainCommunityTest, ANonFiniteWeightIsAlwaysRefused) {
    for (const float bad : {std::numeric_limits<float>::quiet_NaN(), std::numeric_limits<float>::infinity(),
                            -std::numeric_limits<float>::infinity()}) {
        for (const auto policy : {SignedWeights::Reject, SignedWeights::DropNegative, SignedWeights::Absolute}) {
            Graph g = make_two_cliques();
            ASSERT_TRUE(g.add_directed_edge(0, 9, bad, 1.0f));
            LouvainConfig cfg;
            cfg.signed_weights = policy;
            const auto r = louvain(g, cfg);
            EXPECT_EQ(r.end, LouvainEnd::InvalidWeights) << bad << " " << signed_weights_name(policy);
            EXPECT_EQ(r.invalid_arcs, 1u);
            EXPECT_FALSE(r.defined);
        }
    }
}

TEST(LouvainCommunityTest, SignedPolicyNamesRoundTrip) {
    for (const auto policy : {SignedWeights::Reject, SignedWeights::DropNegative, SignedWeights::Absolute})
        EXPECT_EQ(parse_signed_weights(signed_weights_name(policy)), policy);
    EXPECT_STREQ(signed_weights_name(SignedWeights::DropNegative), "drop");
    EXPECT_STREQ(signed_weights_name(SignedWeights::Absolute), "absolute");
    EXPECT_FALSE(parse_signed_weights("negate").has_value());
}

TEST(PartitionModularity, ScoresAGivenLabelingUnderLouvainsConventions) {
    apeiron::core::Graph g(4);
    g.add_edge(0, 1, 1.0f, 1.0f, apeiron::core::EdgeType::Original);
    g.add_edge(2, 3, 1.0f, 1.0f, apeiron::core::EdgeType::Original);
    LouvainConfig cfg;
    // m2 = 4; each pair: in 2, tot 2 → 2 (2/4 − (2/4)²) = 0.5.
    EXPECT_DOUBLE_EQ(*partition_modularity(g, {0, 0, 1, 1}, cfg), 0.5);
    EXPECT_DOUBLE_EQ(*partition_modularity(g, {0, 0, 0, 0}, cfg), 0.0);
    // The same labeling Louvain finds scores what Louvain reports.
    const auto r = louvain(g, cfg);
    EXPECT_NEAR(*partition_modularity(g, r.community_ids, cfg), r.modularity, 1e-6);
    cfg.resolution = 2.0;
    EXPECT_DOUBLE_EQ(*partition_modularity(g, {0, 0, 1, 1}, cfg), 0.0) << "γ = 2: 2 (1/2 − 2 · 1/4)";
    // A one-way relation weighs as its symmetric projection.
    apeiron::core::Graph d(2);
    d.add_directed_edge(0, 1, 1.0f, 1.0f, apeiron::core::EdgeType::Original);
    EXPECT_DOUBLE_EQ(*partition_modularity(d, {0, 0}, LouvainConfig{}), 0.0);
    EXPECT_DOUBLE_EQ(*partition_modularity(d, {0, 1}, LouvainConfig{}), -0.5);
    // Signed weights follow the policy; no relations has no modularity.
    apeiron::core::Graph s(4);
    s.add_edge(0, 1, 1.0f, 1.0f, apeiron::core::EdgeType::Original);
    s.add_edge(2, 3, 1.0f, 1.0f, apeiron::core::EdgeType::Original);
    s.add_edge(1, 2, -5.0f, 1.0f, apeiron::core::EdgeType::Original);
    LouvainConfig rej;
    EXPECT_FALSE(partition_modularity(s, {0, 0, 1, 1}, rej).has_value());
    LouvainConfig drop;
    drop.signed_weights = SignedWeights::DropNegative;
    EXPECT_DOUBLE_EQ(*partition_modularity(s, {0, 0, 1, 1}, drop), 0.5);
    EXPECT_FALSE(partition_modularity(apeiron::core::Graph(3), {0, 1, 2}, cfg).has_value());
    apeiron::core::Graph bad(2);
    bad.add_edge(0, 1, std::numeric_limits<float>::infinity(), 1.0f, apeiron::core::EdgeType::Original);
    EXPECT_FALSE(partition_modularity(bad, {0, 0}, drop).has_value()) << "a non-finite weight is refused";
    EXPECT_THROW((void)partition_modularity(g, {0, 0, 1}, cfg), std::invalid_argument);
    EXPECT_THROW((void)partition_modularity(g, {0, 0, 1, 4}, cfg), std::invalid_argument);
}
