// ============================================================================
// Apeiron — InspectorPanel model tests (viz spec §4.2)
// ============================================================================
//
// InspectorPanel.cpp is the ImGui TU (it rides the APEIRON_BUILD_VIZ
// layer), but the pure model decisions are inline in the header, so these
// run in every suite — the GUI-less CI trees included:
//   - §4.2 neighbors rows: id-sorted, corrupt-edge skip, one row per
//     incident edge side (self-loop once, parallel edges kept apart),
//     and the index→id mapping (rows speak node ids, never indices)
//   - §4.2 sheaf badge: the >= threshold edge, configurable thresholds,
//     and the renderer's degenerate-threshold guard
//   - §4.2 content preview: the UTF-8-safe byte-budget clip
//   - §4.2 Mapper membership: the containing Reeb node ids
//   - §4.2 item 4 embedding heatmap: the vector's own min/max range,
//     the clamped normalization t (with the flat/NaN/out-of-range
//     mid-pin), and the cells-per-row wrap math
//   - the plan's pinned case: a node with missing data (empty label,
//     degree 0, empty snippet, no neighbors, no embedding) composes a
//     renderable model — empty rows, sane badge, no crashes
//
// ============================================================================

#include "apeiron/Apeiron.hpp"
// The umbrella pulls GraphSnapshot but neither the 8d panel contract nor
// the panel header; include directly (header-only here: the inline model
// helpers, no apeiron_viz symbols, so this links in GUI-less trees).
#include "apeiron/viz/InspectorPanel.hpp"

#include <gtest/gtest.h>

#include <cstdint>
#include <limits>
#include <string>
#include <vector>

using namespace apeiron;
using apeiron::core::GraphSnapshot;
using apeiron::core::EdgeType;
using apeiron::viz::InspectorPanel;
using SheafBadge = InspectorPanel::SheafBadge;

namespace {

GraphSnapshot::Node make_node(uint32_t id) {
    GraphSnapshot::Node node{};
    node.id = id;
    return node;
}

// Edges carry node indices (the from_session/GraphRenderer convention);
// corrupt ids are a fact of loaded files, so the helpers must skip them.
GraphSnapshot::Edge make_edge(uint32_t source, uint32_t target,
                             float weight,
                             uint8_t type = static_cast<uint8_t>(
                                 EdgeType::Original)) {
    return GraphSnapshot::Edge{source, target, weight, 0.0f, 0.0f, type};
}

/// "é" × n (UTF-8 two-byte chars).
std::string repeat_utf8_2byte(int n) {
    std::string s;
    for (int i = 0; i < n; ++i) s += "\xC3\xA9";
    return s;
}

} // namespace

// ---- §4.2: neighbors rows ----------------------------------------------------

TEST(InspectorModel, NeighborsSortedByNeighborId) {
    GraphSnapshot snap;
    for (uint32_t i = 0; i < 5; ++i) {
        snap.nodes.push_back(make_node(i));
    }
    // Shuffled edge order, both directions, parallel edges, a self-loop.
    snap.edges.push_back(make_edge(3, 1, 0.3f));
    snap.edges.push_back(make_edge(2, 0, 0.5f,
                                static_cast<uint8_t>(EdgeType::HNSW)));
    snap.edges.push_back(make_edge(0, 3, 0.7f));
    snap.edges.push_back(make_edge(0, 2, 0.25f));
    snap.edges.push_back(make_edge(4, 0, 0.9f));
    snap.edges.push_back(make_edge(0, 0, 0.6f));  // self-loop: one row

    const std::vector<InspectorPanel::NeighborRow> rows =
        InspectorPanel::neighbors_of(snap, 0);
    // One row per matching edge side; the self-loop on node 0 counts once.
    ASSERT_EQ(rows.size(), std::size_t{5});
    // Sorted by neighbor id; parallel-edge rows (id 2 twice) keep their
    // scan order across the stable sort.
    const std::vector<uint32_t> want_ids{0, 2, 2, 3, 4};
    std::vector<uint32_t> got_ids;
    for (const auto& r : rows) got_ids.push_back(r.neighbor_id);
    EXPECT_EQ(got_ids, want_ids);

    EXPECT_FLOAT_EQ(rows[0].weight, 0.6f);  // self-loop row
    EXPECT_FLOAT_EQ(rows[1].weight, 0.5f);  // edge {2,0}: scanned first
    EXPECT_EQ(static_cast<int>(rows[1].edge_type),
             static_cast<int>(EdgeType::HNSW));
    EXPECT_FLOAT_EQ(rows[2].weight, 0.25f);  // edge {0,2}
    EXPECT_EQ(static_cast<int>(rows[2].edge_type),
             static_cast<int>(EdgeType::Original));
    EXPECT_FLOAT_EQ(rows[3].weight, 0.7f);  // edge {0,3}
    EXPECT_FLOAT_EQ(rows[4].weight, 0.9f);  // edge {4,0}
}

TEST(InspectorModel, NeighborsSkipCorruptEdgeIds) {
    GraphSnapshot snap;
    for (uint32_t i = 0; i < 5; ++i) {
        snap.nodes.push_back(make_node(i));
    }
    snap.edges.push_back(make_edge(1, 0, 0.4f));  // clean
    snap.edges.push_back(make_edge(1, 9, 0.5f));  // corrupt target
    snap.edges.push_back(make_edge(9, 2, 0.6f));  // corrupt source
    snap.edges.push_back(make_edge(1, 200, 0.7f));  // corrupt target
    const std::vector<InspectorPanel::NeighborRow> rows =
        InspectorPanel::neighbors_of(snap, 1);
    ASSERT_EQ(rows.size(), std::size_t{1});
    EXPECT_EQ(rows[0].neighbor_id, 0u);
    EXPECT_FLOAT_EQ(rows[0].weight, 0.4f);
    // Unknown ids — kInvalidNode included — resolve to no node, no rows.
    EXPECT_TRUE(InspectorPanel::neighbors_of(snap, 9).empty());
    EXPECT_TRUE(
        InspectorPanel::neighbors_of(snap, apeiron::core::kInvalidNode)
            .empty());
}

TEST(InspectorModel, NeighborsSpeakNodeIdsNotIndices) {
    // Snapshot writers keep id == index, but a hand-loaded file need not:
    // rows must speak the endpoint's id field, never its index.
    GraphSnapshot snap;
    snap.nodes.push_back(make_node(7));  // index 0
    snap.nodes.push_back(make_node(3));  // index 1
    snap.nodes.push_back(make_node(5));  // index 2
    snap.edges.push_back(make_edge(0, 1, 0.5f));  // indices: ids 7 ↔ 3

    const auto from7 = InspectorPanel::neighbors_of(snap, 7);
    ASSERT_EQ(from7.size(), std::size_t{1});
    EXPECT_EQ(from7[0].neighbor_id, 3u);
    const auto from3 = InspectorPanel::neighbors_of(snap, 3);
    ASSERT_EQ(from3.size(), std::size_t{1});
    EXPECT_EQ(from3[0].neighbor_id, 7u);
    EXPECT_TRUE(InspectorPanel::neighbors_of(snap, 5).empty());

    EXPECT_EQ(InspectorPanel::node_index_of(snap, 5), std::size_t{2});
    EXPECT_EQ(InspectorPanel::node_index_of(snap, 4), snap.nodes.size());
}

// ---- §4.2: sheaf badge ------------------------------------------------------

TEST(InspectorModel, BadgeDecisionAtThresholdEdge) {
    // Default threshold 1.0 (the renderer's sheaf_threshold default):
    // at the threshold the §4.1.1 ramp is fully red, so >= flags.
    EXPECT_EQ(InspectorPanel::badge_for(0.0f), SheafBadge::Consistent);
    EXPECT_EQ(InspectorPanel::badge_for(0.5f), SheafBadge::Consistent);
    EXPECT_EQ(InspectorPanel::badge_for(0.9999f), SheafBadge::Consistent);
    EXPECT_EQ(InspectorPanel::badge_for(1.0f), SheafBadge::Flagged);
    EXPECT_EQ(InspectorPanel::badge_for(4.0f), SheafBadge::Flagged);
    EXPECT_EQ(InspectorPanel::badge_for(-1.0f), SheafBadge::Consistent);
    // Configurable threshold, same >= rule.
    EXPECT_EQ(InspectorPanel::badge_for(0.49f, 0.5f),
             SheafBadge::Consistent);
    EXPECT_EQ(InspectorPanel::badge_for(0.5f, 0.5f), SheafBadge::Flagged);
    // Degenerate threshold: the renderer's sheaf_ramp_t guard — any
    // positive score flags, zero-or-below does not.
    EXPECT_EQ(InspectorPanel::badge_for(0.0f, 0.0f),
             SheafBadge::Consistent);
    EXPECT_EQ(InspectorPanel::badge_for(0.1f, 0.0f), SheafBadge::Flagged);
    EXPECT_EQ(InspectorPanel::badge_for(-2.0f, 0.0f),
             SheafBadge::Consistent);
}

// ---- §4.2: content preview clip ----------------------------------------------

TEST(InspectorModel, PreviewClipIdentityAndBoundaries) {
    EXPECT_EQ(InspectorPanel::preview_clip(""), std::string{});
    EXPECT_EQ(InspectorPanel::preview_clip("hello"), std::string{"hello"});
    // At exactly the budget: identity (no clip, no walk-back).
    const std::string exact(500, 'x');
    EXPECT_EQ(InspectorPanel::preview_clip(exact), exact);
    EXPECT_EQ(InspectorPanel::preview_clip(exact, 499).size(),
             std::size_t{499});
    // ASCII cuts land exactly on the budget; the default budget is 500.
    const std::string long_ascii(1000, 'x');
    EXPECT_EQ(InspectorPanel::preview_clip(long_ascii),
             std::string(500, 'x'));
    // A budget past the end is the whole text.
    EXPECT_EQ(InspectorPanel::preview_clip("hi", 500), std::string{"hi"});
}

TEST(InspectorModel, PreviewClipCutsAtMultibyteBoundary) {
    // "é" × 300 = 600 bytes; even offsets are the 0xC3 lead bytes.
    const std::string es = repeat_utf8_2byte(300);
    ASSERT_EQ(es.size(), std::size_t{600});
    // Cut at a lead byte: stays put.
    EXPECT_EQ(InspectorPanel::preview_clip(es, 500).size(),
             std::size_t{500});
    // Cut inside a character (byte 501 is a continuation): walks back to
    // the lead byte at 500 — still 500 bytes, never mid-character.
    const std::string clipped = InspectorPanel::preview_clip(es, 501);
    EXPECT_EQ(clipped.size(), std::size_t{500});
    EXPECT_EQ(clipped + es.substr(clipped.size()), es);  // round-trip

    // "a" + "€" × 10 (three-byte chars at offsets 4, 7, 10, ...).
    std::string euros = "a";
    for (int i = 0; i < 10; ++i) euros += "\xE2\x82\xAC";
    ASSERT_EQ(euros.size(), std::size_t{31});
    // Byte 6 is inside the second "€" (bytes 4..6): walks back to 4.
    const std::string walked = InspectorPanel::preview_clip(euros, 6);
    EXPECT_EQ(walked, std::string("a") + "\xE2\x82\xAC");
    // Byte 4 is that character's lead byte: the cut stays put.
    EXPECT_EQ(InspectorPanel::preview_clip(euros, 4), walked);

    // Malformed text that begins with continuation bytes clips to empty
    // (the walk stops at the string start, never underflows).
    const std::string malformed = "\xA9\xA9\xA9";
    EXPECT_EQ(InspectorPanel::preview_clip(malformed, 2), std::string{});
}

// ---- §4.2: Mapper membership -------------------------------------------------

TEST(InspectorModel, MapperMembersContaining) {
    GraphSnapshot snap;
    for (uint32_t i = 0; i < 4; ++i) {
        snap.nodes.push_back(make_node(i));
    }
    // Reeb ids deliberately differ from indices; node 2 sits in two
    // clusters (overlapping intervals are the Mapper point).
    snap.mapper_nodes.push_back({42, 0, 0.5f, {1, 2}});
    snap.mapper_nodes.push_back({7, 1, 1.5f, {2, 3}});
    snap.mapper_nodes.push_back({9, 2, 2.5f, {0}});

    EXPECT_EQ(InspectorPanel::mapper_members_containing(snap, 2),
              (std::vector<uint32_t>{42, 7}));
    EXPECT_EQ(InspectorPanel::mapper_members_containing(snap, 1),
              (std::vector<uint32_t>{42}));
    EXPECT_EQ(InspectorPanel::mapper_members_containing(snap, 3),
              (std::vector<uint32_t>{7}));
    EXPECT_EQ(InspectorPanel::mapper_members_containing(snap, 0),
              (std::vector<uint32_t>{9}));
    // A node in no cluster, and an id that is not a node at all.
    EXPECT_TRUE(InspectorPanel::mapper_members_containing(snap, 5).empty());
    EXPECT_TRUE(InspectorPanel::mapper_members_containing(
                  snap, apeiron::core::kInvalidNode)
                  .empty());
    // No mapper skeleton: empty for every node.
    snap.mapper_nodes.clear();
    EXPECT_TRUE(InspectorPanel::mapper_members_containing(snap, 2).empty());
}

// ---- §4.2 item 4: embedding heatmap -----------------------------------------

TEST(InspectorModel, EmbeddingRangeIsTheVectorsOwn) {
    // The normalization range is what THIS vector holds — never the
    // snapshot's embed_dim metadata, which can disagree freely.
    const std::vector<float> mixed{0.3f, -1.0f, 0.9f, 0.3f};
    const auto [mixed_lo, mixed_hi] =
        InspectorPanel::embedding_range(mixed);
    EXPECT_FLOAT_EQ(mixed_lo, -1.0f);
    EXPECT_FLOAT_EQ(mixed_hi, 0.9f);

    // A single cell and an all-equal vector: degenerate ranges.
    const std::vector<float> solo{2.5f};
    const auto [solo_lo, solo_hi] = InspectorPanel::embedding_range(solo);
    EXPECT_FLOAT_EQ(solo_lo, 2.5f);
    EXPECT_FLOAT_EQ(solo_hi, 2.5f);
    const std::vector<float> flat(6, 0.25f);
    const auto [flat_lo, flat_hi] = InspectorPanel::embedding_range(flat);
    EXPECT_FLOAT_EQ(flat_lo, 0.25f);
    EXPECT_FLOAT_EQ(flat_hi, 0.25f);

    // Empty vector: {0, 0}; the panel never draws a strip then.
    const auto [none_lo, none_hi] =
        InspectorPanel::embedding_range(std::vector<float>{});
    EXPECT_FLOAT_EQ(none_lo, 0.0f);
    EXPECT_FLOAT_EQ(none_hi, 0.0f);
}

TEST(InspectorModel, EmbeddingTNormalizesAndClamps) {
    const std::vector<float> ramp{0.0f, 0.5f, 1.0f};
    const auto [lo, hi] = InspectorPanel::embedding_range(ramp);
    EXPECT_FLOAT_EQ(InspectorPanel::embedding_t(ramp, 0, lo, hi), 0.0f);
    EXPECT_FLOAT_EQ(InspectorPanel::embedding_t(ramp, 1, lo, hi), 0.5f);
    EXPECT_FLOAT_EQ(InspectorPanel::embedding_t(ramp, 2, lo, hi), 1.0f);

    // The plain ratio against an explicit, wider range.
    EXPECT_FLOAT_EQ(InspectorPanel::embedding_t(ramp, 1, 0.0f, 2.0f),
                     0.25f);
    // Values outside the given range clamp to the ramp's anchors.
    const std::vector<float> wide{-1.0f, 0.0f, 2.0f};
    EXPECT_FLOAT_EQ(InspectorPanel::embedding_t(wide, 0, 0.0f, 1.0f),
                  0.0f);
    EXPECT_FLOAT_EQ(InspectorPanel::embedding_t(wide, 2, 0.0f, 1.0f),
                  1.0f);
}

TEST(InspectorModel, EmbeddingTNoInformationPinsMidRamp) {
    // A flat vector has no spread: every cell pins to the ramp's exact
    // middle, one calm color instead of a divide-by-zero.
    const std::vector<float> flat(5, 0.4f);
    const auto [lo, hi] = InspectorPanel::embedding_range(flat);
    for (std::size_t i = 0; i < flat.size(); ++i) {
        EXPECT_FLOAT_EQ(InspectorPanel::embedding_t(flat, i, lo, hi),
                        0.5f);
    }
    // An inverted range carries no ordering either: the same pin.
    EXPECT_FLOAT_EQ(InspectorPanel::embedding_t(flat, 2, 1.0f, 0.0f),
                     0.5f);
    // A non-finite cell must never reach viridis's segment cast: it pins.
    const float nan = std::numeric_limits<float>::quiet_NaN();
    const std::vector<float> with_nan{0.0f, nan, 1.0f};
    EXPECT_FLOAT_EQ(InspectorPanel::embedding_t(with_nan, 1, 0.0f, 1.0f),
                   0.5f);
    // An index past the vector: the same no-information pin, never a read
    // out of range.
    EXPECT_FLOAT_EQ(InspectorPanel::embedding_t(flat, 99, lo, hi), 0.5f);
}

TEST(InspectorModel, HeatmapCellsPerRowWrapsToWidth) {
    // 10 px cells with a 1 px gap (an 11 px stride): k cells need
    // k*11 − 1 px, so the floor never overflows the width.
    EXPECT_EQ(InspectorPanel::heatmap_cells_per_row(21.0f, 10.0f, 1.0f),
              std::size_t{2});
    EXPECT_EQ(InspectorPanel::heatmap_cells_per_row(31.9f, 10.0f, 1.0f),
              std::size_t{2});  // three cells would need 32 px
    EXPECT_EQ(InspectorPanel::heatmap_cells_per_row(32.0f, 10.0f, 1.0f),
              std::size_t{3});
    // Widths under one full stride still draw one (clipped) cell.
    EXPECT_EQ(InspectorPanel::heatmap_cells_per_row(10.0f, 10.0f, 1.0f),
              std::size_t{1});
    EXPECT_EQ(InspectorPanel::heatmap_cells_per_row(1.0f, 8.0f, 1.0f),
              std::size_t{1});
    // Degenerate widths and NaN: one cell, never a zero row count.
    EXPECT_EQ(InspectorPanel::heatmap_cells_per_row(0.0f, 10.0f, 1.0f),
              std::size_t{1});
    EXPECT_EQ(InspectorPanel::heatmap_cells_per_row(-5.0f, 10.0f, 1.0f),
              std::size_t{1});
    EXPECT_EQ(InspectorPanel::heatmap_cells_per_row(
                  std::numeric_limits<float>::quiet_NaN(), 10.0f, 1.0f),
              std::size_t{1});
}

// ---- the plan's pinned case: missing data must still render ---------------------

TEST(InspectorModel, MissingDataNodeProducesRenderableModel) {
    GraphSnapshot snap;
    GraphSnapshot::Node healthy = make_node(0);
    healthy.label = "healthy";
    healthy.degree = 3;
    snap.nodes.push_back(healthy);
    // The pinned sparse node: empty label, degree 0, empty snippet,
    // no incident edges, zero sheaf score.
    snap.nodes.push_back(make_node(1));

    const std::size_t si = InspectorPanel::node_index_of(snap, 1);
    ASSERT_EQ(si, std::size_t{1});
    EXPECT_TRUE(snap.nodes[si].label.empty());
    EXPECT_EQ(snap.nodes[si].degree, 0u);
    EXPECT_TRUE(snap.nodes[si].snippet.empty());

    // The §4.2 model composes without a single crash: empty rows, the
    // consistent badge, an empty preview, no mapper data.
    EXPECT_TRUE(InspectorPanel::neighbors_of(snap, 1).empty());
    EXPECT_EQ(InspectorPanel::badge_for(snap.nodes[si].sheaf_score),
             SheafBadge::Consistent);
    EXPECT_EQ(InspectorPanel::preview_clip(snap.nodes[si].snippet),
             std::string{});
    EXPECT_TRUE(InspectorPanel::mapper_members_containing(snap, 1).empty());
    // §4.2 item 4: no vector on this node either — the honest-line
    // branch, never a fake strip.
    EXPECT_TRUE(snap.nodes[si].embedding.empty());
    const auto [lo, hi] =
        InspectorPanel::embedding_range(snap.nodes[si].embedding);
    EXPECT_FLOAT_EQ(lo, 0.0f);
    EXPECT_FLOAT_EQ(hi, 0.0f);

    // kInvalidNode composes the same way (renders "(nothing selected)").
    EXPECT_EQ(InspectorPanel::node_index_of(snap, apeiron::core::kInvalidNode),
             snap.nodes.size());
    EXPECT_TRUE(
        InspectorPanel::neighbors_of(snap, apeiron::core::kInvalidNode)
            .empty());
}
