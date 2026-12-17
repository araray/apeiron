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
