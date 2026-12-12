// ============================================================================
// Apeiron — MapperPanel model tests (viz spec §4.5)
// ============================================================================
//
// MapperPanel.cpp is the ImGui TU (it rides the APEIRON_BUILD_VIZ layer),
// but the pure model decisions are inline in the header, so these run in
// every suite — the GUI-less CI trees included:
//   - the deterministic seed layout: x by interval_center over the
//     [min, max] center range (degenerate → mid-pane), y by
//     interval_index round-robin lanes with same-lane sub-slot
//     alternation
//   - box sizing: sqrt-scaled against a reference count, monotonic,
//     clamped to the pixel band
//   - the kBlue → kMagenta lens-range gradient, anchors, midpoint and
//     degenerate range
//   - the shared-member intersection (the edge-click payload), unknown
//     ids, self-edges, disjoint clusters
//   - the §4.5 highlight payloads (members preserved in stored order /
//     shared members sorted; no edges)
//   - the box/edge pickers and the combined click semantics, including
//     box-beats-edge
//   - mapper_edges resolution: Reeb node IDS → indices, corrupt ids
//     skipped
//   - empty-snapshot honesty: every helper degrades to an empty
//     highlight / npos, never a crash
//
// ============================================================================

#include "apeiron/Apeiron.hpp"
// The umbrella pulls GraphSnapshot but not the 9a panel contract or the
// panel header; include directly (header-only here: the inline model
// helpers, no apeiron_viz symbols, so this links in GUI-less trees).
#include "apeiron/viz/MapperPanel.hpp"

#include <gtest/gtest.h>

#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

using namespace apeiron;
using apeiron::core::GraphSnapshot;
using apeiron::ui::Color;
using apeiron::viz::FeatureHighlight;
using apeiron::viz::MapperPanel;

namespace {

GraphSnapshot::MapperNode make_reeb(
    uint32_t id, uint32_t interval_index, float center,
    std::vector<uint32_t> members = {}) {
    return GraphSnapshot::MapperNode{id, interval_index, center,
                                     std::move(members)};
}

/// A Reeb edge. Snapshot mapper_edges speak Reeb node IDS (the
/// systems::Mapper currency — ReebNode.id + reeb_graph.add_edge);
/// `type` is irrelevant to the panel and stays 0.
GraphSnapshot::Edge make_reeb_edge(uint32_t source, uint32_t target) {
    return GraphSnapshot::Edge{source, target, 0.0f, 0.0f, 0.0f, 0};
}

/// The canonical seed fixture: five Reeb nodes, binary-exact centers spread
/// over [0, 1], interval indices 0..4 (the fifth wraps back to lane 0).
std::vector<GraphSnapshot::MapperNode> seed_reebs() {
    return {
        make_reeb(0, 0, 0.0f),
        make_reeb(1, 1, 0.25f),
        make_reeb(2, 2, 0.5f),
        make_reeb(3, 3, 0.75f),
        make_reeb(4, 4, 1.0f),
    };
}

} // namespace

// ---- seed layout (box_center) --------------------------------------------------

TEST(MapperPanelLayout, XFollowsCenterRangeWithMargins) {
    // Pane 200x100: 10% margins → x spans [20, 180] across the
    // binary-exact centers 0 .. 1.
    const auto reebs = seed_reebs();
    EXPECT_FLOAT_EQ(MapperPanel::box_center(reebs, 0, 200.0f, 100.0f).first,
                   20.0f);
    EXPECT_FLOAT_EQ(MapperPanel::box_center(reebs, 1, 200.0f, 100.0f).first,
                   60.0f);
    EXPECT_FLOAT_EQ(MapperPanel::box_center(reebs, 2, 200.0f, 100.0f).first,
                   100.0f);
    EXPECT_FLOAT_EQ(MapperPanel::box_center(reebs, 3, 200.0f, 100.0f).first,
                   140.0f);
    EXPECT_FLOAT_EQ(MapperPanel::box_center(reebs, 4, 200.0f, 100.0f).first,
                   180.0f);
}

TEST(MapperPanelLayout, YStacksIntervalIndexRoundRobin) {
    // kSeedRows = 4 lanes of 25 px; lane k centers at its quarter slot,
    // and interval 4 wraps back to lane 0 — the second lane-0 cluster
    // takes the three-quarter sub-slot.
    const auto reebs = seed_reebs();
    EXPECT_FLOAT_EQ(MapperPanel::box_center(reebs, 0, 200.0f, 100.0f).second,
                   6.25f);
    EXPECT_FLOAT_EQ(MapperPanel::box_center(reebs, 1, 200.0f, 100.0f).second,
                   31.25f);
    EXPECT_FLOAT_EQ(MapperPanel::box_center(reebs, 2, 200.0f, 100.0f).second,
                   56.25f);
    EXPECT_FLOAT_EQ(MapperPanel::box_center(reebs, 3, 200.0f, 100.0f).second,
                   81.25f);
    EXPECT_FLOAT_EQ(MapperPanel::box_center(reebs, 4, 200.0f, 100.0f).second,
                   18.75f);
}

TEST(MapperPanelLayout, SameLaneClustersAlternateSubSlots) {
    // Two clusters in one interval (DBSCAN can split a preimage):
    // interval 4 wraps back to lane 0, and the second lane-0 cluster
    // takes the three-quarter sub-slot, so the seeds never fully overlap.
    const std::vector<GraphSnapshot::MapperNode> reebs = {
        make_reeb(0, 4, 0.0f),
        make_reeb(1, 4, 1.0f),
    };
    EXPECT_FLOAT_EQ(MapperPanel::box_center(reebs, 0, 100.0f, 100.0f).second,
                   6.25f);
    EXPECT_FLOAT_EQ(MapperPanel::box_center(reebs, 1, 100.0f, 100.0f).second,
                   18.75f);
}

TEST(MapperPanelLayout, DegenerateCenterRangeSeedsMidPane) {
    // Every center equal → no range to grade along → mid-pane x, but
    // the lanes still stack.
    const std::vector<GraphSnapshot::MapperNode> reebs = {
        make_reeb(0, 0, 0.5f),
        make_reeb(1, 1, 0.5f),
    };
    EXPECT_FLOAT_EQ(MapperPanel::box_center(reebs, 0, 200.0f, 100.0f).first,
                   100.0f);
    EXPECT_FLOAT_EQ(MapperPanel::box_center(reebs, 1, 200.0f, 100.0f).first,
                   100.0f);
    EXPECT_FLOAT_EQ(MapperPanel::box_center(reebs, 0, 200.0f, 100.0f).second,
                   6.25f);
}

TEST(MapperPanelLayout, CenterOrderIsMonotonicInX) {
    // Shuffled interval indices: x still follows the center ordering.
    const std::vector<GraphSnapshot::MapperNode> reebs = {
        make_reeb(0, 9, 0.1f),
        make_reeb(1, 2, 0.4f),
        make_reeb(2, 5, 0.9f),
    };
    const float x0 =
        MapperPanel::box_center(reebs, 0, 200.0f, 100.0f).first;
    const float x1 =
        MapperPanel::box_center(reebs, 1, 200.0f, 100.0f).first;
    const float x2 =
        MapperPanel::box_center(reebs, 2, 200.0f, 100.0f).first;
    EXPECT_LT(x0, x1);
    EXPECT_LT(x1, x2);
}

TEST(MapperPanelLayout, OutOfRangeIndexSeedsMidPane) {
    const auto reebs = seed_reebs();
    const std::pair<float, float> c =
        MapperPanel::box_center(reebs, reebs.size(), 200.0f, 100.0f);
    EXPECT_FLOAT_EQ(c.first, 100.0f);
    EXPECT_FLOAT_EQ(c.second, 50.0f);
    // Determinism: the same call again gives the same seed.
    const std::pair<float, float> again =
        MapperPanel::box_center(reebs, reebs.size(), 200.0f, 100.0f);
    EXPECT_EQ(c, again);
}

// ---- box sizing (box_half_extent) ----------------------------------------------

TEST(MapperPanelBoxSize, EmptySeedsMinimumReferenceReachesMaximum) {
    constexpr float kMin = 10.0f;
    constexpr float kMax = 36.0f;
    EXPECT_FLOAT_EQ(MapperPanel::box_half_extent(0, kMin, kMax, 32), kMin);
    EXPECT_FLOAT_EQ(MapperPanel::box_half_extent(32, kMin, kMax, 32), kMax);
    // Past the reference the sqrt scale clamps at the maximum.
    EXPECT_FLOAT_EQ(MapperPanel::box_half_extent(64, kMin, kMax, 32), kMax);
    EXPECT_FLOAT_EQ(MapperPanel::box_half_extent(1000, kMin, kMax, 32),
                   kMax);
}

TEST(MapperPanelBoxSize, SqrtScaleHitsTheAnchorFractions) {
    // 8 of 32 members → sqrt(0.25) = 0.5 → halfway up the band.
    EXPECT_FLOAT_EQ(MapperPanel::box_half_extent(8, 10.0f, 36.0f, 32),
                   23.0f);
    // 2 of 32 → sqrt(1/16) = 0.25 → a quarter up the band.
    EXPECT_FLOAT_EQ(MapperPanel::box_half_extent(2, 10.0f, 36.0f, 32),
                   16.5f);
}

TEST(MapperPanelBoxSize, MonotonicNonDecreasingInMemberCount) {
    const uint32_t counts[] = {0, 1, 2, 4, 8, 16, 31, 32, 33, 64, 4096};
    float prev = -1.0f;
    for (const uint32_t count : counts) {
        const float half =
            MapperPanel::box_half_extent(count, 10.0f, 36.0f, 32);
        EXPECT_LE(prev, half);
        prev = half;
    }
}

TEST(MapperPanelBoxSize, DegenerateBandAndReferenceDegradeHonestly) {
    // max <= min collapses to the minimum (std::clamp(lo > hi) is UB,
    // so the guard must fire first).
    EXPECT_FLOAT_EQ(MapperPanel::box_half_extent(5, 30.0f, 10.0f, 32),
                   30.0f);
    // A zero reference: every non-empty cluster reads maximum.
    EXPECT_FLOAT_EQ(MapperPanel::box_half_extent(1, 10.0f, 36.0f, 0),
                   36.0f);
    EXPECT_FLOAT_EQ(MapperPanel::box_half_extent(0, 10.0f, 36.0f, 0), 10.0f);
}

// ---- the lens-range gradient (box_color) ------------------------------------------

TEST(MapperPanelColor, AnchorsAtTheRangeEnds) {
    EXPECT_EQ(MapperPanel::box_color(0.0f, 0.0f, 1.0f),
              apeiron::ui::colors::kBlue);
    EXPECT_EQ(MapperPanel::box_color(1.0f, 0.0f, 1.0f),
              apeiron::ui::colors::kMagenta);
    // Out-of-range centers pin to the nearer anchor.
    EXPECT_EQ(MapperPanel::box_color(-5.0f, 0.0f, 1.0f),
              apeiron::ui::colors::kBlue);
    EXPECT_EQ(MapperPanel::box_color(9.0f, 0.0f, 1.0f),
              apeiron::ui::colors::kMagenta);
}

TEST(MapperPanelColor, MidpointIsTheChannelAverage) {
    // Halfway kBlue(80,130,255) → kMagenta(220,80,220): channel
    // averages, rounded (255+220)/2 = 237.5 → 238.
    const Color mid = MapperPanel::box_color(0.5f, 0.0f, 1.0f);
    EXPECT_EQ(mid.r, uint8_t{150});
    EXPECT_EQ(mid.g, uint8_t{105});
    EXPECT_EQ(mid.b, uint8_t{238});
}

TEST(MapperPanelColor, DegenerateRangeKeepsTheLowAnchor) {
    EXPECT_EQ(MapperPanel::box_color(0.7f, 0.7f, 0.7f),
              apeiron::ui::colors::kBlue);
    EXPECT_EQ(MapperPanel::box_color(1.0f, 2.0f, 1.0f),
              apeiron::ui::colors::kBlue);
}

// ---- shared members (the edge-click payload) ------------------------------------

TEST(MapperPanelShared, IntersectionIsSorted) {
    const std::vector<GraphSnapshot::MapperNode> reebs = {
        make_reeb(42, 0, 0.1f, {9, 3, 5}),
        make_reeb(7, 1, 0.5f, {5, 11, 9, 2}),
    };
    EXPECT_EQ(MapperPanel::shared_members(reebs, 42, 7),
              (std::vector<uint32_t>{5, 9}));
    // Order of the id arguments is irrelevant.
    EXPECT_EQ(MapperPanel::shared_members(reebs, 7, 42),
              (std::vector<uint32_t>{5, 9}));
}

TEST(MapperPanelShared, DisjointClustersShareNothing) {
    const std::vector<GraphSnapshot::MapperNode> reebs = {
        make_reeb(0, 0, 0.0f, {1, 2}),
        make_reeb(1, 1, 1.0f, {3, 4}),
    };
    EXPECT_TRUE(MapperPanel::shared_members(reebs, 0, 1).empty());
}

TEST(MapperPanelShared, UnknownReebIdResolvesToNothing) {
    const std::vector<GraphSnapshot::MapperNode> reebs = {
        make_reeb(42, 0, 0.0f, {1, 2}),
        make_reeb(7, 1, 1.0f, {2, 3}),
    };
    EXPECT_TRUE(MapperPanel::shared_members(reebs, 42, 99).empty());
    EXPECT_TRUE(MapperPanel::shared_members(reebs, 99, 7).empty());
    EXPECT_TRUE(MapperPanel::shared_members({}, 42, 7).empty());
}

TEST(MapperPanelShared, SelfEdgeDegeneratesToOwnMembersSorted) {
    const std::vector<GraphSnapshot::MapperNode> reebs = {
        make_reeb(42, 0, 0.0f, {9, 3, 5}),
    };
    EXPECT_EQ(MapperPanel::shared_members(reebs, 42, 42),
              (std::vector<uint32_t>{3, 5, 9}));
}

// ---- the §4.5 highlight payloads -------------------------------------------------

TEST(MapperPanelHighlight, BoxClickPreservesMembersInStoredOrder) {
    const GraphSnapshot::MapperNode reeb = make_reeb(42, 3, 0.25f,
                                                      {9, 3, 5});
    const FeatureHighlight hl = MapperPanel::member_highlight(reeb);
    // Ids preserved, stored order kept — no re-sorting.
    EXPECT_EQ(hl.nodes, (std::vector<uint32_t>{9, 3, 5}));
    EXPECT_TRUE(hl.edges.empty());
    EXPECT_FALSE(hl.empty());
}

TEST(MapperPanelHighlight, EdgeClickCarriesTheSharedMembers) {
    const std::vector<GraphSnapshot::MapperNode> reebs = {
        make_reeb(42, 0, 0.1f, {9, 3, 5}),
        make_reeb(7, 1, 0.5f, {5, 11, 9, 2}),
    };
    const FeatureHighlight hl =
        MapperPanel::shared_highlight(reebs, 42, 7);
    EXPECT_EQ(hl.nodes, (std::vector<uint32_t>{5, 9}));
    EXPECT_TRUE(hl.edges.empty());
    EXPECT_FALSE(hl.empty());
}

TEST(MapperPanelHighlight, EmptyMembersIsAnEmptyHighlight) {
    const GraphSnapshot::MapperNode empty_reeb = make_reeb(0, 0, 0.0f);
    EXPECT_TRUE(MapperPanel::member_highlight(empty_reeb).empty());
}

// ---- pickers -------------------------------------------------------------------

TEST(MapperPanelPick, BoxPickInsideAndSlopBoundary) {
    const std::vector<MapperPanel::BoxGeom> boxes = {
        {50.0f, 50.0f, 10.0f},
    };
    EXPECT_EQ(MapperPanel::pick_box(boxes, 50.0f, 50.0f, 6.0f), std::size_t{0});
    // The box edge itself (10 px out) is reachable through the 6 px
    // slop: the slop-expanded rect spans ±16 px per axis.
    EXPECT_EQ(MapperPanel::pick_box(boxes, 34.0f, 50.0f, 6.0f),
              std::size_t{0});
    EXPECT_EQ(MapperPanel::pick_box(boxes, 33.0f, 50.0f, 6.0f),
              MapperPanel::npos);
    // The corner: the expansion applies to both axes at once.
    EXPECT_EQ(MapperPanel::pick_box(boxes, 35.0f, 35.0f, 6.0f),
              std::size_t{0});
    EXPECT_EQ(MapperPanel::pick_box(boxes, 33.0f, 35.0f, 6.0f),
              MapperPanel::npos);
    EXPECT_EQ(MapperPanel::pick_box({}, 50.0f, 50.0f, 6.0f),
              MapperPanel::npos);
}

TEST(MapperPanelPick, OverlappingBoxesPickTheNearestCenter) {
    const std::vector<MapperPanel::BoxGeom> boxes = {
        {50.0f, 50.0f, 10.0f},
        {58.0f, 50.0f, 10.0f},
    };
    // The cursor sits in both rects: the nearer center (box 1) wins.
    EXPECT_EQ(MapperPanel::pick_box(boxes, 55.0f, 50.0f, 0.0f),
              std::size_t{1});
    // An exact tie keeps the earliest box.
    const std::vector<MapperPanel::BoxGeom> twins = {
        {50.0f, 50.0f, 10.0f},
        {60.0f, 50.0f, 10.0f},
    };
    EXPECT_EQ(MapperPanel::pick_box(twins, 55.0f, 50.0f, 0.0f), std::size_t{0});
}

TEST(MapperPanelPick, EdgePickFollowsTheSegment) {
    const std::vector<MapperPanel::BoxGeom> boxes = {
        {20.0f, 50.0f, 10.0f},
        {80.0f, 50.0f, 10.0f},
    };
    const std::vector<std::pair<std::size_t, std::size_t>> edges = {
        {0, 1},
    };
    // On the segment, and within slop above/below it.
    EXPECT_EQ(MapperPanel::pick_edge(boxes, edges, 50.0f, 50.0f, 6.0f),
              std::size_t{0});
    EXPECT_EQ(MapperPanel::pick_edge(boxes, edges, 50.0f, 55.0f, 6.0f),
              std::size_t{0});
    EXPECT_EQ(MapperPanel::pick_edge(boxes, edges, 50.0f, 57.0f, 6.0f),
              MapperPanel::npos);
    // The metric never extends past an endpoint: 10 px left of box 0's
    // center is out of slop even though the line's direction continues.
    EXPECT_EQ(MapperPanel::pick_edge(boxes, edges, 10.0f, 50.0f, 6.0f),
              MapperPanel::npos);
    // A degenerate zero-length edge (a corrupt self-edge that resolved)
    // degrades to the point distance.
    const std::vector<std::pair<std::size_t, std::size_t>> self_loop = {
        {0, 0},
    };
    EXPECT_EQ(MapperPanel::pick_edge(boxes, self_loop, 20.0f, 53.0f, 6.0f),
              std::size_t{0});
    EXPECT_EQ(MapperPanel::pick_edge(boxes, self_loop, 30.0f, 50.0f, 6.0f),
              MapperPanel::npos);
}

TEST(MapperPanelPick, NearestEdgeWinsAndEarliestTies) {
    const std::vector<MapperPanel::BoxGeom> boxes = {
        {20.0f, 50.0f, 10.0f},
        {80.0f, 50.0f, 10.0f},
        {50.0f, 20.0f, 10.0f},
    };
    const std::vector<std::pair<std::size_t, std::size_t>> edges = {
        {0, 1},  // the horizontal segment y=50
        {0, 2},  // up-right diagonal
    };
    // A hair above the horizontal line is nearer to it than to the
    // diagonal; a hair below the midpoint of the diagonal is nearer to
    // the diagonal.
    EXPECT_EQ(MapperPanel::pick_edge(boxes, edges, 50.0f, 54.0f, 6.0f),
              std::size_t{0});
    EXPECT_EQ(MapperPanel::pick_edge(boxes, edges, 35.0f, 39.0f, 6.0f),
              std::size_t{1});
    // Out-of-range endpoint indices never pick (corrupt resolution).
    const std::vector<std::pair<std::size_t, std::size_t>> corrupt = {
        {0, 9},
    };
    EXPECT_EQ(MapperPanel::pick_edge(boxes, corrupt, 50.0f, 50.0f, 6.0f),
              MapperPanel::npos);
}

TEST(MapperPanelPick, BoxBeatsEdgeInTheCombinedPick) {
    // Half-side 5 boxes: their slop-expanded rects stay well clear of the
    // segment's midpoint, so the edge alone is clickable there.
    const std::vector<MapperPanel::BoxGeom> boxes = {
        {20.0f, 50.0f, 5.0f},
        {80.0f, 50.0f, 5.0f},
    };
    const std::vector<std::pair<std::size_t, std::size_t>> edges = {
        {0, 1},
    };
    // On the segment, inside neither rect: the edge wins.
    const MapperPanel::PickResult on_edge =
        MapperPanel::pick(boxes, edges, 50.0f, 50.0f, 6.0f);
    ASSERT_EQ(on_edge.kind, MapperPanel::PickResult::Kind::Edge);
    EXPECT_EQ(on_edge.index, std::size_t{0});

    // A box now sits exactly on that midpoint: the same click picks the
    // box, even though the edge passes beneath it.
    const std::vector<MapperPanel::BoxGeom> with_box = {
        {20.0f, 50.0f, 5.0f},
        {80.0f, 50.0f, 5.0f},
        {50.0f, 50.0f, 5.0f},
    };
    const MapperPanel::PickResult on_box =
        MapperPanel::pick(with_box, edges, 50.0f, 50.0f, 6.0f);
    ASSERT_EQ(on_box.kind, MapperPanel::PickResult::Kind::Box);
    EXPECT_EQ(on_box.index, std::size_t{2});

    // Empty space picks nothing.
    const MapperPanel::PickResult nowhere =
        MapperPanel::pick(boxes, edges, 10.0f, 10.0f, 6.0f);
    EXPECT_EQ(nowhere.kind, MapperPanel::PickResult::Kind::None);
    EXPECT_EQ(nowhere.index, MapperPanel::npos);
    // The default-constructed result is "nothing".
    const MapperPanel::PickResult fresh{};
    EXPECT_EQ(fresh.kind, MapperPanel::PickResult::Kind::None);
    EXPECT_EQ(fresh.index, MapperPanel::npos);
}

// ---- mapper_edges resolution ------------------------------------------------------

TEST(MapperPanelEdges, ResolvesIdsAndSkipsCorruptOnes) {
    // Non-contiguous Reeb ids in scrambled storage order: the mapper
    // counter's ids need not match positions.
    const std::vector<GraphSnapshot::MapperNode> reebs = {
        make_reeb(42, 0, 0.0f, {1}),
        make_reeb(7, 1, 0.5f, {2}),
        make_reeb(9, 2, 1.0f, {3}),
    };
    const std::vector<GraphSnapshot::Edge> edges = {
        make_reeb_edge(42, 7),   // resolves to (0, 1)
        make_reeb_edge(42, 99),   // corrupt target: skipped
        make_reeb_edge(5, 9),   // corrupt source: skipped
        make_reeb_edge(7, 9),   // resolves to (1, 2)
    };
    const auto resolved = MapperPanel::resolve_edges(reebs, edges);
    ASSERT_EQ(resolved.size(), std::size_t{2});
    EXPECT_EQ(resolved[0], (std::pair<std::size_t, std::size_t>(0, 1)));
    EXPECT_EQ(resolved[1], (std::pair<std::size_t, std::size_t>(1, 2)));

    EXPECT_EQ(MapperPanel::reeb_index_of(reebs, 9), std::size_t{2});
    EXPECT_EQ(MapperPanel::reeb_index_of(reebs, 99), MapperPanel::npos);
}

TEST(MapperPanelEdges, EmptyInputsResolveToNothing) {
    EXPECT_TRUE(MapperPanel::resolve_edges({}, {}).empty());
    const std::vector<GraphSnapshot::MapperNode> reebs = {
        make_reeb(42, 0, 0.0f, {1}),
    };
    EXPECT_TRUE(MapperPanel::resolve_edges(reebs, {}).empty());
    EXPECT_TRUE(MapperPanel::resolve_edges({}, {make_reeb_edge(0, 0)})
        .empty());
}

// ---- empty-snapshot honesty -------------------------------------------------------

TEST(MapperPanelEmpty, HelpersDegradeWithoutASkeleton) {
    // No mapper_nodes at all: every payload path stays empty, every pick
    // stays npos — the pane's honest empty state never crashes.
    EXPECT_TRUE(MapperPanel::shared_highlight({}, 0, 1).empty());
    EXPECT_TRUE(MapperPanel::resolve_edges({}, {make_reeb_edge(0, 1)})
        .empty());
    EXPECT_EQ(MapperPanel::pick({}, {}, 50.0f, 50.0f, 6.0f).kind,
              MapperPanel::PickResult::Kind::None);
    EXPECT_EQ(MapperPanel::pick_box({}, 50.0f, 50.0f, 6.0f),
              MapperPanel::npos);
    // A snapshot with a skeleton but no members anywhere still renders
    // (minimum-size boxes) and highlights nothing.
    const std::vector<GraphSnapshot::MapperNode> bare = {
        make_reeb(0, 0, 0.0f),
    };
    EXPECT_TRUE(MapperPanel::member_highlight(bare[0]).empty());
    EXPECT_FLOAT_EQ(MapperPanel::box_half_extent(
                        static_cast<uint32_t>(bare[0].members.size()),
                        10.0f, 36.0f, 32),
                    10.0f);
}
