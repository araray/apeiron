// ============================================================================
// Apeiron — PersistencePanel model tests (viz spec §4.3, §5.4)
// ============================================================================
//
// PersistencePanel.cpp is the ImGui/ImPlot TU (it rides the APEIRON_BUILD_VIZ
// layer), but the pure model decisions are inline in the header, so these
// run in every suite — the GUI-less CI trees included:
//   - the HOMOLOGY graph-distance parity (Executor.cpp:1549-1557):
//     either orientation, the `length` field (never weight), 100.0f absent,
//     first stored match wins, corrupt edges skipped
//   - compute_from_snapshot on hand-checkable fixtures (path graph,
//     complete triangle, square cycle, disconnected pair), cross-checked
//     against test_persistent_homology.cpp's expectations
//   - the min-persistence filter and the eternal-bar clamp
//   - the §5.4 highlight mapping for every interval kind, the
//     index→id mapping, corrupt-vertex skipping, malformed shapes
//   - the diagram and barcode pickers (slot math, slop boundaries,
//     tie rules, filter interaction)
//
// Cross-check note (9a brief vs the shipped PH): the brief expected "a
// triangle with 3 distinct lengths → exactly one dim-1 bar", but a
// complete 3-node graph's loop is born AND killed at its own longest
// edge (the triangle enters the filtration at max edge length), and
// compute_persistence skips zero-persistence pairs
// (PersistentHomology.cpp: the `death_val > birth_val` guard) —
// test_persistent_homology.cpp's TriangleNoHole asserts β₁ = 0 for the
// same fixture shape. The one-dim-1-bar expectation is therefore tested on
// the smallest fixture where it is achievable: a square cycle whose
// closing side is the longest edge and whose only triangles arrive at
// the 100.0f non-edge distance.
//
// ============================================================================

#include "apeiron/Apeiron.hpp"
// The umbrella pulls GraphSnapshot but not the 9a panel contract or the
// panel header; include directly (header-only here: the inline model
// helpers, no apeiron_viz symbols, so this links in GUI-less trees).
#include "apeiron/viz/PersistencePanel.hpp"

#include <gtest/gtest.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

using namespace apeiron;
using apeiron::core::GraphSnapshot;
using apeiron::core::EdgeType;
using apeiron::systems::PersistenceInterval;
using apeiron::systems::kInfiniteBar;
using apeiron::viz::PersistencePanel;
using apeiron::viz::FeatureHighlight;

namespace {

GraphSnapshot::Node make_node(uint32_t id) {
    GraphSnapshot::Node node{};
    node.id = id;
    return node;
}

// Snapshot edges carry node *indices* (the from_session/GraphRenderer
// convention) and speak the `length` field — the HOMOLOGY parity
// currency. `weight` stays distinct so a length/weight mix-up fails.
GraphSnapshot::Edge make_edge(uint32_t source, uint32_t target,
                             float length, float weight = 0.0f) {
    return GraphSnapshot::Edge{source, target, weight, 0.0f, length,
                             static_cast<uint8_t>(EdgeType::Original)};
}

PersistenceInterval make_iv(uint8_t dim, float birth, float death,
                          std::vector<uint32_t> birth_simplex = {},
                          std::vector<uint32_t> death_simplex = {}) {
    return PersistenceInterval{.dimension = dim,
                              .birth = birth,
                              .death = death,
                              .birth_simplex = std::move(birth_simplex),
                              .death_simplex = std::move(death_simplex)};
}

/// Count intervals with the given dimension.
uint32_t count_dim(const std::vector<PersistenceInterval>& ivs,
                   uint8_t dim) {
    uint32_t c = 0;
    for (const auto& iv : ivs) {
        if (iv.dimension == dim) ++c;
    }
    return c;
}

/// A snapshot of `n` plain nodes (ids == indices).
GraphSnapshot plain_snapshot(uint32_t n) {
    GraphSnapshot snap;
    for (uint32_t i = 0; i < n; ++i) {
        snap.nodes.push_back(make_node(i));
    }
    return snap;
}

} // namespace

// ---- HOMOLOGY distance parity (Executor.cpp:1549-1557) -----------------------

TEST(PersistencePanelDistance, EdgeMatchesEitherOrientation) {
    GraphSnapshot snap = plain_snapshot(4);
    snap.edges.push_back(make_edge(0, 1, 2.5f));
    snap.edges.push_back(make_edge(3, 2, 7.25f));  // stored "reversed"

    EXPECT_FLOAT_EQ(PersistencePanel::snapshot_distance(snap, 0, 1), 2.5f);
    EXPECT_FLOAT_EQ(PersistencePanel::snapshot_distance(snap, 1, 0), 2.5f);
    EXPECT_FLOAT_EQ(PersistencePanel::snapshot_distance(snap, 2, 3), 7.25f);
    EXPECT_FLOAT_EQ(PersistencePanel::snapshot_distance(snap, 3, 2), 7.25f);
}

TEST(PersistencePanelDistance, AbsentPairIsAbsent) {
    GraphSnapshot snap = plain_snapshot(4);
    snap.edges.push_back(make_edge(0, 1, 2.5f));
    snap.edges.push_back(make_edge(2, 3, 7.25f));

    // No snapshot edge spans these pairs: absent (+inf), as in the
    // executor's flag complex — the retired 100.0f stand-in is gone.
    EXPECT_TRUE(std::isinf(PersistencePanel::snapshot_distance(snap, 0, 2)));
    EXPECT_TRUE(std::isinf(PersistencePanel::snapshot_distance(snap, 1, 3)));
    EXPECT_TRUE(std::isinf(PersistencePanel::snapshot_distance(snap, 0, 99)));
}

TEST(PersistencePanelDistance, UsesLengthNotWeight) {
    GraphSnapshot snap = plain_snapshot(2);
    GraphSnapshot::Edge e = make_edge(0, 1, 3.0f);
    e.weight = 999.0f;  // a tempting wrong currency
    snap.edges.push_back(e);

    EXPECT_FLOAT_EQ(PersistencePanel::snapshot_distance(snap, 0, 1), 3.0f);
    EXPECT_FLOAT_EQ(PersistencePanel::snapshot_distance(snap, 1, 0), 3.0f);
}

TEST(PersistencePanelDistance, FirstStoredMatchWinsAndCorruptSkipped) {
    GraphSnapshot snap = plain_snapshot(4);
    snap.edges.push_back(make_edge(0, 1, 3.0f));
    snap.edges.push_back(make_edge(1, 0, 8.0f));  // parallel, later, reversed
                                               // a self-loop never matches an i<j pair
    snap.edges.push_back(make_edge(0, 1, 9.0f));  // parallel, later
    snap.edges.push_back(make_edge(0, 9, 42.0f)); // corrupt target
    snap.edges.push_back(make_edge(1, 1, 5.0f));  // self-loop

    // The executor's scan returns the FIRST adjacency hit; the snapshot
    // analogue is the first stored edge in edge order.
    EXPECT_FLOAT_EQ(PersistencePanel::snapshot_distance(snap, 0, 1), 3.0f);
    EXPECT_FLOAT_EQ(PersistencePanel::snapshot_distance(snap, 1, 0), 3.0f);
    // The corrupt edge never contributes.
    EXPECT_TRUE(std::isinf(PersistencePanel::snapshot_distance(snap, 0, 2)));
}

// ---- compute_from_snapshot: hand-checkable fixtures -----------------------------

TEST(PersistencePanelCompute, PathGraphBetti0OneNoDim1Bars) {
    // 0 -1.0- 1 -2.0- 2; the (0,2) pair is absent.
    GraphSnapshot snap = plain_snapshot(3);
    snap.edges.push_back(make_edge(0, 1, 1.0f));
    snap.edges.push_back(make_edge(1, 2, 2.0f));

    const auto ivs = PersistencePanel::compute_from_snapshot(snap).intervals;
    const auto stats = apeiron::systems::persistence_stats(ivs);

    // Dim 0: merges at 1.0 and 2.0, one component survives forever.
    EXPECT_EQ(stats.betti_0, 1u);
    EXPECT_EQ(stats.total_intervals_0, 3u);
    EXPECT_FLOAT_EQ(stats.max_persistence_0, 2.0f);
    // No cycle exists: the (0,2) pair is absent.
    EXPECT_EQ(count_dim(ivs, 1), 0u);
}

TEST(PersistencePanelCompute, CompleteTriangleHasNoDim1Bars) {
    // K3 with distinct lengths 1 < 2 < 3: the loop closes at the
    // longest edge (3.0) and the triangle enters at exactly 3.0 too,
    // so the pair is zero-persistence and skipped — the
    // TriangleNoHole cross-check (test_persistent_homology.cpp).
    GraphSnapshot snap = plain_snapshot(3);
    snap.edges.push_back(make_edge(0, 1, 1.0f));
    snap.edges.push_back(make_edge(0, 2, 2.0f));
    snap.edges.push_back(make_edge(1, 2, 3.0f));

    const auto ivs = PersistencePanel::compute_from_snapshot(snap).intervals;
    const auto stats = apeiron::systems::persistence_stats(ivs);

    EXPECT_EQ(stats.betti_0, 1u);
    EXPECT_EQ(stats.total_intervals_0, 3u);
    EXPECT_EQ(stats.betti_1, 0u);
    EXPECT_EQ(count_dim(ivs, 1), 0u);
}

TEST(PersistencePanelCompute, SquareWithoutDiagonalsKeepsAnOpenLoop) {
    // Square 0-1-2-3-0 with distinct side lengths 1 < 2 < 3 < 4 and no
    // diagonals. As a flag complex the diagonals are ABSENT, so no
    // triangle ever fills the cycle: one eternal dim-1 bar born when the
    // longest side (0,3) closes it at 4.0.
    GraphSnapshot snap = plain_snapshot(4);
    snap.edges.push_back(make_edge(0, 1, 1.0f));
    snap.edges.push_back(make_edge(1, 2, 2.0f));
    snap.edges.push_back(make_edge(2, 3, 3.0f));
    snap.edges.push_back(make_edge(0, 3, 4.0f));

    const auto ivs = PersistencePanel::compute_from_snapshot(snap).intervals;
    const auto stats = apeiron::systems::persistence_stats(ivs);

    EXPECT_EQ(stats.betti_0, 1u);
    ASSERT_EQ(count_dim(ivs, 1), 1u);
    const PersistenceInterval* loop = nullptr;
    for (const auto& iv : ivs) {
        if (iv.dimension == 1) loop = &iv;
    }
    ASSERT_NE(loop, nullptr);
    EXPECT_FLOAT_EQ(loop->birth, 4.0f);
    EXPECT_EQ(loop->death, kInfiniteBar);
    EXPECT_EQ(loop->birth_simplex, (std::vector<uint32_t>{0, 3}));
    EXPECT_TRUE(loop->death_simplex.empty());
}

TEST(PersistencePanelCompute, SquareCompletesAtSqrt2) {
    // Spec T01: the unit square with both diagonals. The loop is born
    // when the last side arrives (1) and dies when the diagonals and
    // their triangles arrive (sqrt 2).
    const float d = std::sqrt(2.0f);
    GraphSnapshot snap = plain_snapshot(4);
    snap.edges.push_back(make_edge(0, 1, 1.0f));
    snap.edges.push_back(make_edge(1, 2, 1.0f));
    snap.edges.push_back(make_edge(2, 3, 1.0f));
    snap.edges.push_back(make_edge(3, 0, 1.0f));
    snap.edges.push_back(make_edge(0, 2, d));
    snap.edges.push_back(make_edge(1, 3, d));

    const auto ivs = PersistencePanel::compute_from_snapshot(snap).intervals;
    ASSERT_EQ(count_dim(ivs, 1), 1u);
    for (const auto& iv : ivs) {
        if (iv.dimension != 1) continue;
        EXPECT_FLOAT_EQ(iv.birth, 1.0f);
        EXPECT_FLOAT_EQ(iv.death, d);
    }
}

TEST(PersistencePanelCompute, TwoDisconnectedNodesStayTwoComponents) {
    GraphSnapshot snap = plain_snapshot(2);  // no edges at all

    const auto ivs = PersistencePanel::compute_from_snapshot(snap).intervals;
    // No edge, no merge: two eternal components (the retired 100.0f
    // stand-in used to merge them at 100).
    ASSERT_EQ(ivs.size(), std::size_t{2});
    for (const auto& iv : ivs) {
        EXPECT_EQ(iv.dimension, 0);
        EXPECT_EQ(iv.death, kInfiniteBar);
    }
}

// ---- filter + clamp -----------------------------------------------------------

TEST(PersistencePanelFilter, ZeroPassesEverything) {
    EXPECT_TRUE(PersistencePanel::passes_filter(make_iv(0, 0, 1), 0.0f));
    EXPECT_TRUE(PersistencePanel::passes_filter(make_iv(1, 2, 5), 0.0f));
    EXPECT_TRUE(PersistencePanel::passes_filter(make_iv(0, 0, kInfiniteBar),
                                            0.0f));
}

TEST(PersistencePanelFilter, HighFiltersFiniteOnly) {
    EXPECT_FALSE(PersistencePanel::passes_filter(make_iv(0, 0, 1), 1.5f));
    // The threshold is inclusive (>= keeps the boundary bar).
    EXPECT_TRUE(PersistencePanel::passes_filter(make_iv(0, 0, 1), 1.0f));
    EXPECT_FALSE(PersistencePanel::passes_filter(make_iv(1, 2, 5), 3.1f));
}

TEST(PersistencePanelFilter, EternalAlwaysPasses) {
    EXPECT_TRUE(PersistencePanel::passes_filter(make_iv(0, 0, kInfiniteBar),
                                            1e9f));
    EXPECT_TRUE(PersistencePanel::passes_filter(make_iv(1, 2, kInfiniteBar),
                                            1e9f));
}

TEST(PersistencePanelClamp, BarcodeDeathClampsEternalOnly) {
    EXPECT_FLOAT_EQ(PersistencePanel::barcode_death(make_iv(0, 0, 7), 50.0f),
                     7.0f);
    EXPECT_FLOAT_EQ(
        PersistencePanel::barcode_death(make_iv(1, 2, kInfiniteBar), 50.0f),
        50.0f);
}

// ---- §5.4 highlight mapping ----------------------------------------------------

TEST(PersistencePanelHighlight, Dim0FiniteMergingEdge) {
    GraphSnapshot snap = plain_snapshot(4);
    snap.edges.push_back(make_edge(0, 1, 1.0f));
    snap.edges.push_back(make_edge(1, 2, 2.0f));

    // {root 1} born, {0,2} merges (a §5.4 shape; indices here).
    const FeatureHighlight hl = PersistencePanel::highlight_from_interval(
        snap, make_iv(0, 0, 1, {1}, {0, 2}));
    EXPECT_EQ(hl.nodes, (std::vector<uint32_t>{1, 0, 2}));
    ASSERT_EQ(hl.edges.size(), std::size_t{1});
    EXPECT_EQ(hl.edges[0], (std::pair<uint32_t, uint32_t>(0, 2)));
}

TEST(PersistencePanelHighlight, Dim0FiniteDedupesRootAtEndpoint) {
    GraphSnapshot snap = plain_snapshot(3);
    snap.edges.push_back(make_edge(0, 1, 1.0f));

    // The absorbed root (1) is also a merging-edge endpoint: the node
    // list dedupes to {1, 0}.
    const FeatureHighlight hl = PersistencePanel::highlight_from_interval(
        snap, make_iv(0, 0, 1, {1}, {0, 1}));
    EXPECT_EQ(hl.nodes, (std::vector<uint32_t>{1, 0}));
    ASSERT_EQ(hl.edges.size(), std::size_t{1});
    EXPECT_EQ(hl.edges[0], (std::pair<uint32_t, uint32_t>(0, 1)));
}

TEST(PersistencePanelHighlight, Dim0EternalRootOnly) {
    GraphSnapshot snap = plain_snapshot(3);
    const FeatureHighlight hl = PersistencePanel::highlight_from_interval(
        snap, make_iv(0, 0, kInfiniteBar, {2}));
    EXPECT_EQ(hl.nodes, (std::vector<uint32_t>{2}));
    EXPECT_TRUE(hl.edges.empty());
    EXPECT_FALSE(hl.empty());  // a node alone is a highlight
}

TEST(PersistencePanelHighlight, Dim1FiniteCollectsTriangleEdges) {
    // Triangle {0,1,2}; snapshot edges stored in mixed orientations with
    // a parallel reversed duplicate — every edge inside the triangle
    // contributes once, first stored orientation, corrupt edges never.
    GraphSnapshot snap = plain_snapshot(3);
    snap.edges.push_back(make_edge(1, 0, 1.0f));
    snap.edges.push_back(make_edge(2, 1, 2.0f));
    snap.edges.push_back(make_edge(1, 0, 9.0f));  // dup of {0,1}, later,
    snap.edges.push_back(make_edge(0, 2, 3.0f));  // the third side, last
    snap.edges.push_back(make_edge(0, 7, 5.0f)); // corrupt

    const FeatureHighlight hl = PersistencePanel::highlight_from_interval(
        snap, make_iv(1, 2, 5, {0, 1}, {0, 1, 2}));
    EXPECT_EQ(hl.nodes, (std::vector<uint32_t>{0, 1, 2}));
    ASSERT_EQ(hl.edges.size(), std::size_t{3});
    EXPECT_EQ(hl.edges[0], (std::pair<uint32_t, uint32_t>(1, 0)));
    EXPECT_EQ(hl.edges[1], (std::pair<uint32_t, uint32_t>(2, 1)));
    EXPECT_EQ(hl.edges[2], (std::pair<uint32_t, uint32_t>(0, 2)));
}

TEST(PersistencePanelHighlight, Dim1EternalEdgeOnlyWhenSnapshotHasIt) {
    GraphSnapshot with_edge = plain_snapshot(3);
    with_edge.edges.push_back(make_edge(1, 0, 1.0f));
    const FeatureHighlight linked =
        PersistencePanel::highlight_from_interval(
            with_edge, make_iv(1, 1, kInfiniteBar, {0, 1}));
    EXPECT_EQ(linked.nodes, (std::vector<uint32_t>{0, 1}));
    ASSERT_EQ(linked.edges.size(), std::size_t{1});
    // The edge follows the birth simplex's (u,v) order — the interval's
    // own vertex order, regardless of how the snapshot stores it.
    EXPECT_EQ(linked.edges[0], (std::pair<uint32_t, uint32_t>(0, 1)));

    // The closing edge exists in the filtration but not in the snapshot:
    // nodes still resolve, the edge link stays empty.
    GraphSnapshot without_edge = plain_snapshot(3);
    const FeatureHighlight unlinked =
        PersistencePanel::highlight_from_interval(
            without_edge, make_iv(1, 1, kInfiniteBar, {0, 1}));
    EXPECT_EQ(unlinked.nodes, (std::vector<uint32_t>{0, 1}));
    EXPECT_TRUE(unlinked.edges.empty());
}

TEST(PersistencePanelHighlight, Dim1EmptyBirthAndMalformedShapesEmpty) {
    GraphSnapshot snap = plain_snapshot(3);
    // The pathological cross-dimension row: no birth edge to show.
    EXPECT_TRUE(PersistencePanel::highlight_from_interval(
        snap, make_iv(1, 4, 100, {}, {0, 1, 2}))
        .empty());
    // Wrong shapes (the §5.4 sizes are part of the contract).
    EXPECT_TRUE(PersistencePanel::highlight_from_interval(
        snap, make_iv(1, 4, 100, {0}, {0, 1, 2}))
        .empty());  // birth must carry the closing edge pair
    EXPECT_TRUE(PersistencePanel::highlight_from_interval(
        snap, make_iv(0, 0, 1, {}, {0, 1}))
        .empty());  // dim-0 finite needs {root} + {u,v}
    EXPECT_TRUE(PersistencePanel::highlight_from_interval(
        snap, make_iv(0, 0, kInfiniteBar, {0, 1}))
        .empty());  // dim-0 eternal needs exactly {root}
    // Unknown dimensions carry no §5.4 mapping.
    EXPECT_TRUE(PersistencePanel::highlight_from_interval(
        snap, make_iv(2, 0, 1, {0}, {1, 2}))
        .empty());
}

TEST(PersistencePanelHighlight, MapsIndicesToNodeIds) {
    // Hand-loaded file: ids offset by 7 (index 0 ↔ id 7, ...).
    GraphSnapshot snap;
    for (uint32_t i = 0; i < 3; ++i) {
        snap.nodes.push_back(make_node(i + 7));
    }
    snap.edges.push_back(make_edge(0, 1, 1.0f));
    snap.edges.push_back(make_edge(1, 2, 2.0f));

    // dim 0 finite: {root idx 1, merge idx 0×2} → ids {8, 7, 9}.
    const FeatureHighlight h0 = PersistencePanel::highlight_from_interval(
        snap, make_iv(0, 0, 1, {1}, {0, 2}));
    EXPECT_EQ(h0.nodes, (std::vector<uint32_t>{8, 7, 9}));
    ASSERT_EQ(h0.edges.size(), std::size_t{1});
    EXPECT_EQ(h0.edges[0], (std::pair<uint32_t, uint32_t>(7, 9)));

    // dim 1 finite: triangle {0,1,2} → ids {7,8,9} + the snapshot's
    // in-triangle edges as id pairs.
    const FeatureHighlight h1 = PersistencePanel::highlight_from_interval(
        snap, make_iv(1, 2, 5, {0, 1}, {0, 1, 2}));
    EXPECT_EQ(h1.nodes, (std::vector<uint32_t>{7, 8, 9}));
    ASSERT_EQ(h1.edges.size(), std::size_t{2});
    EXPECT_EQ(h1.edges[0], (std::pair<uint32_t, uint32_t>(7, 8)));
    EXPECT_EQ(h1.edges[1], (std::pair<uint32_t, uint32_t>(8, 9)));
}

TEST(PersistencePanelHighlight, SkipsCorruptVertices) {
    GraphSnapshot snap = plain_snapshot(4);
    snap.edges.push_back(make_edge(0, 1, 1.0f));

    // Eternal dim-0 whose root index is out of bounds: nothing to show.
    EXPECT_TRUE(PersistencePanel::highlight_from_interval(
        snap, make_iv(0, 0, kInfiniteBar, {99}))
        .empty());
    // Finite dim-0 with one corrupt endpoint: the good vertices still
    // resolve, the merging edge link needs both and stays empty.
    const FeatureHighlight hl =
        PersistencePanel::highlight_from_interval(
            snap, make_iv(0, 0, 1, {0}, {0, 99}));
    EXPECT_EQ(hl.nodes, (std::vector<uint32_t>{0}));
    EXPECT_TRUE(hl.edges.empty());
}

// ---- compute → highlight end-to-end (§5.4 chain) -----------------------------

TEST(PersistencePanelEndToEnd, ComputedBarsHighlightTheirFeature) {
    // The square-cycle fixture with both diagonals at 5.0: the computed
    // dim-1 bar must map back to the graph feature that created it.
    GraphSnapshot snap = plain_snapshot(4);
    snap.edges.push_back(make_edge(0, 1, 1.0f));
    snap.edges.push_back(make_edge(1, 2, 2.0f));
    snap.edges.push_back(make_edge(2, 3, 3.0f));
    snap.edges.push_back(make_edge(0, 3, 4.0f));
    snap.edges.push_back(make_edge(0, 2, 5.0f));
    snap.edges.push_back(make_edge(1, 3, 5.0f));

    const auto ivs = PersistencePanel::compute_from_snapshot(snap).intervals;
    const PersistenceInterval* loop = nullptr;
    for (const auto& iv : ivs) {
        if (iv.dimension == 1) loop = &iv;
    }
    ASSERT_NE(loop, nullptr);

    const FeatureHighlight hl =
        PersistencePanel::highlight_from_interval(snap, *loop);
    // The loop's triangle is one of the two diagonal triangles containing
    // the closing edge {0,3}: nodes are its three vertices.
    ASSERT_EQ(hl.nodes.size(), std::size_t{3});
    EXPECT_NE(std::find(hl.nodes.begin(), hl.nodes.end(), 0u),
             hl.nodes.end());
    EXPECT_NE(std::find(hl.nodes.begin(), hl.nodes.end(), 3u),
             hl.nodes.end());
    // All three triangle edges are real snapshot edges (two square sides
    // and one diagonal), as id pairs in stored orientation.
    ASSERT_EQ(hl.edges.size(), std::size_t{3});

    // The first dim-0 merge: edge {0,1} at 1.0 absorbs root 1
    // (union by rank, rank tie → ry dies — the Dim0ThreeCollinearExact
    // reasoning), so the bar highlights the merging edge.
    const PersistenceInterval* merge = nullptr;
    for (const auto& iv : ivs) {
        if (iv.dimension == 0 && iv.death == 1.0f) merge = &iv;
    }
    ASSERT_NE(merge, nullptr);
    EXPECT_EQ(merge->birth_simplex, (std::vector<uint32_t>{1}));
    EXPECT_EQ(merge->death_simplex, (std::vector<uint32_t>{0, 1}));
    const FeatureHighlight h0 =
        PersistencePanel::highlight_from_interval(snap, *merge);
    EXPECT_EQ(h0.nodes, (std::vector<uint32_t>{1, 0}));
    ASSERT_EQ(h0.edges.size(), std::size_t{1});
    EXPECT_EQ(h0.edges[0], (std::pair<uint32_t, uint32_t>(0, 1)));
}

// ---- diagram pick (nearest_point) ---------------------------------------------

TEST(PersistencePanelPick, NearestPointWithinSlop) {
    const std::vector<PersistenceInterval> ivs = {
        make_iv(0, 0, 1),
        make_iv(0, 0, 2),
        make_iv(1, 2, 5),
    };
    // 10 px per unit on both axes, 8 px slop.
    EXPECT_EQ(PersistencePanel::nearest_point(ivs, 0, 0, 1, 10, 10, 8),
              std::size_t{0});
    EXPECT_EQ(PersistencePanel::nearest_point(ivs, 0, 2, 5, 10, 10, 8),
              std::size_t{2});
    // 5 px off the first point is still within the 8 px slop.
    EXPECT_EQ(PersistencePanel::nearest_point(ivs, 0, 0.5f, 1, 10, 10, 8),
              std::size_t{0});
}

TEST(PersistencePanelPick, NearestPointOutsideSlopIsNpos) {
    const std::vector<PersistenceInterval> ivs = {
        make_iv(0, 0, 1),
        make_iv(1, 3, 6),
    };
    EXPECT_EQ(PersistencePanel::nearest_point(ivs, 0, 0, 3, 10, 10, 8),
              PersistencePanel::npos);
    EXPECT_EQ(PersistencePanel::nearest_point(ivs, 0, 1, 1, 10, 10, 8),
              PersistencePanel::npos);
}

TEST(PersistencePanelPick, SlopBoundaryInclusive) {
    const std::vector<PersistenceInterval> ivs = {make_iv(0, 0, 1)};
    // Exactly 8 px → inside; a hair past → npos.
    EXPECT_EQ(PersistencePanel::nearest_point(ivs, 0, 0.8f, 1, 10, 10, 8),
              std::size_t{0});
    EXPECT_EQ(PersistencePanel::nearest_point(ivs, 0, 0.81f, 1, 10, 10, 8),
              PersistencePanel::npos);
}

TEST(PersistencePanelPick, TiesKeepEarliest) {
    const std::vector<PersistenceInterval> ivs = {
        make_iv(0, 0, 1),
        make_iv(0, 0, 1),  // identical point
    };
    EXPECT_EQ(PersistencePanel::nearest_point(ivs, 0, 0, 1, 10, 10, 8),
              std::size_t{0});
}

TEST(PersistencePanelPick, FilterHidesAndEternalNeverPicks) {
    const std::vector<PersistenceInterval> ivs = {
        make_iv(0, 0, 1),           // persistence 1
        make_iv(0, 0, 5),           // persistence 5
        make_iv(1, 2, kInfiniteBar),  // eternal: no diagram point
    };
    // Threshold 3 hides the first point: clicking the second point's
    // own location (0, 5) now picks it (a click at the first point's
    // location would find nothing — it is filtered out).
    EXPECT_EQ(PersistencePanel::nearest_point(ivs, 0, 0, 1, 10, 10, 8),
              std::size_t{0});
    EXPECT_EQ(PersistencePanel::nearest_point(ivs, 3, 0, 5, 10, 10, 8),
              std::size_t{1});
    // The eternal bar passes any filter but its +inf death never lands
    // within a pixel slop — clicking its birth column picks nothing.
    EXPECT_EQ(PersistencePanel::nearest_point(ivs, 1e9f, 2, 50, 10, 10, 8),
              PersistencePanel::npos);
}

// ---- barcode pick (nearest_barcode_bar) --------------------------------------

TEST(PersistencePanelPick, BarcodePicksBySlotAndClamp) {
    // Sorted by (dimension, birth): slots 0,1,2 at centers 5/15/25 px
    // slot_h = 10 px, slop = 5 px, eternal clamp = 100.
    const std::vector<PersistenceInterval> ivs = {
        make_iv(0, 0, 1),
        make_iv(0, 0, 2),
        make_iv(1, 2, kInfiniteBar),
    };
    EXPECT_EQ(PersistencePanel::nearest_barcode_bar(ivs, 0, 0.5f, 5, 10, 5,
                                                100),
              std::size_t{0});
    EXPECT_EQ(PersistencePanel::nearest_barcode_bar(ivs, 0, 2, 15, 10, 5,
                                                100),
              std::size_t{1});
    // The eternal bar's clamp sends its x-interval to [2, 100]: a click
    // at 100 lands on it (slot 2, center 25 px).
    EXPECT_EQ(PersistencePanel::nearest_barcode_bar(ivs, 0, 100, 25, 10, 5,
                                                100),
              std::size_t{2});
}

TEST(PersistencePanelPick, BarcodeSlotBoundaryAndXRanking) {
    // my = 9: 4 px from slot 0's center (candidate), 6 px from slot 1's
    // (not) — the y gate alone decides candidacy.
    const std::vector<PersistenceInterval> ivs = {
        make_iv(0, 0, 1),
        make_iv(0, 0, 2),
        make_iv(1, 2, kInfiniteBar),
    };
    EXPECT_EQ(PersistencePanel::nearest_barcode_bar(ivs, 0, 0, 9, 10, 5, 100),
              std::size_t{0});
    // my = 10.1: only slot 1 is within slop.
    EXPECT_EQ(PersistencePanel::nearest_barcode_bar(ivs, 0, 0, 10.1f, 10, 5,
                                                100),
              std::size_t{1});

    // Both slots in y-slop: the x preference decides, with the interval
    // distance (inside → 0, else the gap to the nearer endpoint).
    const std::vector<PersistenceInterval> two = {
        make_iv(0, 0, 1),   // slot 0, x-interval [0,1]
        make_iv(0, 5, 6),   // slot 1, x-interval [5,6]
    };
    EXPECT_EQ(PersistencePanel::nearest_barcode_bar(two, 0, 0, 5, 10, 5, 100),
              std::size_t{0});  // my=5 → both candidates? |5-5|=0 ✓,
                               // |5-15|=10 > 5 → only slot 0
    EXPECT_EQ(PersistencePanel::nearest_barcode_bar(two, 0, 5.5f, 10, 10, 5,
                                                100),
              std::size_t{1});  // my=10: both within 5; mx=5.5 inside [5,6]
    EXPECT_EQ(PersistencePanel::nearest_barcode_bar(two, 0, 3, 10, 10, 5, 100),
              std::size_t{0});  // tie: 2 px to [0,1] vs 2 px to [5,6] →
                               // earliest slot wins
}

TEST(PersistencePanelPick, BarcodeFilterRenumbersSlots) {
    // With the threshold at 2, the short first bar drops out and the
    // survivor takes slot 0.
    const std::vector<PersistenceInterval> ivs = {
        make_iv(0, 0, 10),
        make_iv(0, 0, 1),
    };
    EXPECT_EQ(PersistencePanel::nearest_barcode_bar(ivs, 0, 0, 5, 10, 5, 100),
              std::size_t{0});  // unfiltered: slot 0 = the long bar
    EXPECT_EQ(PersistencePanel::nearest_barcode_bar(ivs, 2, 0, 5, 10, 5,
                                                100),
              std::size_t{0});  // filtered: the short bar is gone, the
                               // long bar re-numbers into slot 0
    // A click in the dropped bar's slot region must not pick it.
    EXPECT_EQ(PersistencePanel::nearest_barcode_bar(ivs, 2, 0.5f, 5, 10, 5, 100),
              std::size_t{0});
}

TEST(PersistencePanelPick, BarcodeNoCandidateIsNpos) {
    const std::vector<PersistenceInterval> ivs = {
        make_iv(0, 0, 1),
        make_iv(1, 2, kInfiniteBar),
    };
    // Far below every slot center: no candidate.
    EXPECT_EQ(PersistencePanel::nearest_barcode_bar(ivs, 0, 0, 100, 10, 5,
                                                100),
              PersistencePanel::npos);
    // No threshold can hide the eternal bar: it survives as the only
    // slot (slot 0, center 5 px — the click sits on it).
    EXPECT_EQ(PersistencePanel::nearest_barcode_bar(ivs, 1e9f, 0, 5, 10, 5,
                                                100),
              std::size_t{1});
    // A finite-only list CAN be fully filtered: no slots at all.
    const std::vector<PersistenceInterval> finite_only = {make_iv(0, 0, 1)};
    EXPECT_EQ(PersistencePanel::nearest_barcode_bar(finite_only, 1e9f, 0, 5,
                                                10, 5, 100),
              PersistencePanel::npos);
}

// ---- A refused H1 is reported, not shown as "no loops" (review 7fea3c6 #09) --

TEST(PersistencePanelCompute, RefusedH1IsReportedNotEmpty) {
    // 110 vertices: a unit square 0-1-2-3 and every other pair at 2.0.
    // The square's loop is born at 1 and dies at 2. The full flag complex
    // has C(110,3) = 215,820 triangles.
    constexpr uint32_t n = 110;
    GraphSnapshot snap = plain_snapshot(n);
    const auto side = [](uint32_t a, uint32_t b) {
        return (a < 4 && b < 4 && (b - a == 1 || b - a == 3));
    };
    for (uint32_t a = 0; a < n; ++a) {
        for (uint32_t b = a + 1; b < n; ++b) {
            snap.edges.push_back(make_edge(a, b, side(a, b) ? 1.0f : 2.0f));
        }
    }
    apeiron::systems::HomologyConfig small;
    small.max_edges = 10000;
    small.max_triangles = 200000;
    const auto refused = PersistencePanel::compute_from_snapshot(snap, small);
    EXPECT_EQ(refused.status, apeiron::systems::HomologyStatus::H1Refused);
    EXPECT_EQ(count_dim(refused.intervals, 1), 0u);  // absent bars, status says why

    apeiron::systems::HomologyConfig enough = small;
    enough.max_triangles = 250000;
    const auto full = PersistencePanel::compute_from_snapshot(snap, enough);
    EXPECT_EQ(full.status, apeiron::systems::HomologyStatus::Complete);
    EXPECT_EQ(count_dim(full.intervals, 1), 1u);  // the real loop
}
