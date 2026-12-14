// tests/test_selection_model.cpp
// ============================================================================
// Apeiron — Selection + SubgraphModel tests (viz spec phase 10, items 3+5)
// ============================================================================
//
// Selection.hpp and SubgraphModel.hpp are the phase-10 model half: pure,
// GUI-less, header-inline (the InspectorPanel/LensControls precedent),
// so these run in every suite — the GUI-less CI trees included:
//   - Selection: pick order survives, duplicates collapse, toggle/insert/
//     erase/replace/clear/contains semantics, the core::kInvalidNode
//     sentinel guard, and the 9a FeatureHighlight payload
//   - lasso_classify: even-odd point-in-polygon over world coordinates
//     (the canvas applies the camera transform before calling),
//     degenerate polygons, parity vs winding, non-finite positions
//   - extract_k_hop: depth 0 = the single node (self-loop included), 1/2
//     hop closures, edge re-indexing to the subset array, original ids kept
//     when ids differ from indices, component reach, corrupt centers and
//     edges, per-node fields + header carried whole
//   - extract_induced: the lasso path over a Selection, snapshot order,
//     unknown ids skipped, id resolution
//   - predict_links: the CH3-L3 chords on a 4-cycle (hand-computed
//     scores), existing edges never re-proposed, threshold/cap config,
//     degenerate subgraphs, and the extract→predict drilldown flow
//
// The expected CH scores below are hand-derived from the rule
// (CannistraciHebb.hpp): S = Σ 1/(1 + ext_deg) over common neighbors,
// ext_deg = deg(k) − |common| — and cross-checked against the system's
// own suite (tests/test_cannistraci_hebb.cpp).
//
// ============================================================================

#include "apeiron/Apeiron.hpp"
// The umbrella pulls GraphSnapshot but neither phase-10 header; include
// them directly (header-only here: inline model helpers + the
// apeiron_core CannistraciHebbSystem, so this links in GUI-less trees).
#include "apeiron/viz/Selection.hpp"
#include "apeiron/viz/SubgraphModel.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <utility>
#include <vector>

using namespace apeiron;
using apeiron::core::GraphSnapshot;
using apeiron::core::EdgeType;
using apeiron::core::kInvalidNode;
using apeiron::viz::LinkProposal;
using apeiron::viz::Selection;
using apeiron::viz::Vec2;
using apeiron::viz::extract_induced;
using apeiron::viz::extract_k_hop;
using apeiron::viz::lasso_classify;
using apeiron::viz::node_index_of;
using apeiron::viz::predict_links;
using apeiron::systems::CannistraciHebbConfig;

namespace {

GraphSnapshot::Node make_node(uint32_t id) {
    GraphSnapshot::Node node{};
    node.id = id;
    return node;
}

GraphSnapshot::Node make_node_at(uint32_t id, float x, float y) {
    GraphSnapshot::Node node = make_node(id);
    node.pos_x = x;
    node.pos_y = y;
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

/// The edge list as bare endpoint pairs (GraphSnapshot::Edge has no
/// operator==; this is the comparison the extraction tests need).
[[nodiscard]] std::vector<std::pair<uint32_t, uint32_t>> edge_ends(
    const GraphSnapshot& snap) {
    std::vector<std::pair<uint32_t, uint32_t>> out;
    out.reserve(snap.edges.size());
    for (const auto& e : snap.edges) {
        out.emplace_back(e.source, e.target);
    }
    return out;
}

/// Proposals as bare id pairs, sorted — predict() sorts by descending
/// score and std::sort is not stable, so equal-score proposals must be
/// compared order-free.
[[nodiscard]] std::vector<std::pair<uint32_t, uint32_t>> proposal_pairs(
    std::vector<LinkProposal> proposals) {
    std::vector<std::pair<uint32_t, uint32_t>> out;
    out.reserve(proposals.size());
    for (const auto& p : proposals) {
        out.emplace_back(p.source_id, p.target_id);
    }
    std::sort(out.begin(), out.end());
    return out;
}

/// A square (x0,y0)..(x1,y1) as a lasso polygon (CCW).
[[nodiscard]] std::vector<Vec2> rect_polygon(float x0, float y0,
                                            float x1, float y1) {
    return {{x0, y0}, {x1, y0}, {x1, y1}, {x0, y1}};
}

} // namespace

// ---- Selection: the ordered unique id set --------------------------------------

TEST(SelectionModel, SelectionKeepsPickOrderAndUniqueness) {
    Selection sel;
    EXPECT_TRUE(sel.empty());
    EXPECT_EQ(sel.size(), std::size_t{0});

    EXPECT_TRUE(sel.insert(3));
    EXPECT_TRUE(sel.insert(1));
    EXPECT_TRUE(sel.insert(2));
    EXPECT_EQ(sel.ids(), (std::vector<uint32_t>{3, 1, 2}));
    EXPECT_EQ(sel.size(), std::size_t{3});

    // Re-inserting a member is a no-op that keeps the pick order.
    EXPECT_FALSE(sel.insert(1));
    EXPECT_FALSE(sel.insert(3));
    EXPECT_EQ(sel.ids(), (std::vector<uint32_t>{3, 1, 2}));

    EXPECT_TRUE(sel.contains(1));
    EXPECT_TRUE(sel.contains(2));
    EXPECT_TRUE(sel.contains(3));
    EXPECT_FALSE(sel.contains(0));
}

TEST(SelectionModel, SelectionToggleInsertsAndErases) {
    Selection sel;
    // Absent → insert (true); present → erase (false).
    EXPECT_TRUE(sel.toggle(5));
    EXPECT_TRUE(sel.contains(5));
    EXPECT_FALSE(sel.toggle(5));
    EXPECT_FALSE(sel.contains(5));

    // Erasing a middle pick preserves the survivors' relative order;
    // re-toggling appends at the tail (pick order, not sorted order).
    sel.replace({3, 1, 2});
    EXPECT_FALSE(sel.toggle(1));
    EXPECT_EQ(sel.ids(), (std::vector<uint32_t>{3, 2}));
    EXPECT_TRUE(sel.toggle(1));
    EXPECT_EQ(sel.ids(), (std::vector<uint32_t>{3, 2, 1}));

    // Erasing an absent id changes nothing.
    EXPECT_FALSE(sel.erase(9));
    EXPECT_EQ(sel.size(), std::size_t{3});
}

TEST(SelectionModel, SelectionReplaceNormalizesAndRejectsTheSentinel) {
    Selection sel;
    // First-occurrence order, duplicates collapsed.
    sel.replace({5, 5, 3, 5});
    EXPECT_EQ(sel.ids(), (std::vector<uint32_t>{5, 3}));

    // kInvalidNode is the app's "no node" sentinel (the SelectionSink
    // contract clears on it) — the set model stores nothing for it.
    EXPECT_FALSE(sel.insert(kInvalidNode));
    EXPECT_FALSE(sel.toggle(kInvalidNode));
    EXPECT_FALSE(sel.contains(kInvalidNode));
    sel.replace({7, kInvalidNode, 9, kInvalidNode});
    EXPECT_EQ(sel.ids(), (std::vector<uint32_t>{7, 9}));

    sel.replace({});
    EXPECT_TRUE(sel.empty());
    sel.insert(2);
    sel.clear();
    EXPECT_TRUE(sel.empty());
    EXPECT_EQ(sel.ids(), std::vector<uint32_t>{});
}

TEST(SelectionModel, SelectionAsHighlightSpeaksIds) {
    Selection sel;
    sel.insert(4);
    sel.insert(2);

    const apeiron::viz::FeatureHighlight hl = sel.as_highlight();
    EXPECT_EQ(hl.nodes, (std::vector<uint32_t>{4, 2}));
    EXPECT_TRUE(hl.edges.empty());
    EXPECT_FALSE(hl.empty());

    sel.clear();
    EXPECT_TRUE(sel.as_highlight().empty());
}

TEST(SelectionModel, NodeIndexOfResolvesIdsNotPositions) {
    GraphSnapshot snap;
    snap.nodes.push_back(make_node(7));  // index 0
    snap.nodes.push_back(make_node(3));  // index 1
    snap.nodes.push_back(make_node(5));  // index 2

    EXPECT_EQ(node_index_of(snap, 7), std::size_t{0});
    EXPECT_EQ(node_index_of(snap, 3), std::size_t{1});
    EXPECT_EQ(node_index_of(snap, 5), std::size_t{2});
    // Unknown ids — kInvalidNode included — resolve to the count.
    EXPECT_EQ(node_index_of(snap, 4), snap.nodes.size());
    EXPECT_EQ(node_index_of(snap, kInvalidNode), snap.nodes.size());
}

// ---- lasso_classify: even-odd over world coordinates ----------------------------

TEST(SelectionModel, LassoDegeneratePolygonsClassifyNothing) {
    GraphSnapshot snap;
    snap.nodes.push_back(make_node_at(0, 5.0f, 5.0f));

    EXPECT_TRUE(lasso_classify(snap, {}).empty());
    EXPECT_TRUE(lasso_classify(snap, {{5.0f, 5.0f}}).empty());
    // A segment (or a back-and-forth drag) encloses no area either.
    EXPECT_TRUE(lasso_classify(snap, {{0.0f, 0.0f}, {10.0f, 10.0f}})
        .empty());
    EXPECT_TRUE(lasso_classify(snap, {{0.0f, 0.0f}, {10.0f, 10.0f},
                                   {0.0f, 0.0f}})
        .empty());
}

TEST(SelectionModel, LassoClassifiesWorldSquareInSnapshotOrder) {
    GraphSnapshot snap;
    // Negative and positive world coordinates — the canvas has already
    // applied the camera transform to the polygon, and node positions
    // are the world-space layout, so one space suffices here.
    snap.nodes.push_back(make_node_at(20, -5.0f, -5.0f));   // inside
    snap.nodes.push_back(make_node_at(21, 20.0f, 0.0f));    // outside
    snap.nodes.push_back(make_node_at(22, 5.0f, 5.0f));     // inside
    snap.nodes.push_back(make_node_at(23, 0.0f, 20.0f));    // outside
    snap.nodes.push_back(make_node_at(24, -9.9f, 9.9f));    // inside
    snap.nodes.push_back(make_node_at(25, 10.0f, 10.0f));   // boundary: skip

    const std::vector<uint32_t> hits =
        lasso_classify(snap, rect_polygon(-10.0f, -10.0f, 10.0f, 10.0f));
    // Snapshot order, ids (not indices) — id != index is pinned by 20..25.
    EXPECT_EQ(hits, (std::vector<uint32_t>{20, 22, 24}));
}

TEST(SelectionModel, LassoUsesEvenOddParity) {
    GraphSnapshot snap;
    snap.nodes.push_back(make_node_at(0, 2.0f, 5.0f));   // bowtie left lobe
    snap.nodes.push_back(make_node_at(1, 8.0f, 5.0f));   // bowtie right lobe
    snap.nodes.push_back(make_node_at(2, 5.0f, 1.0f));   // below the pinch
    snap.nodes.push_back(make_node_at(3, 5.0f, 9.0f));   // above the pinch

    // Bowtie (0,0)→(10,10)→(10,0)→(0,10): the two lobes enclose, the
    // over/under wedges do not.
    const std::vector<uint32_t> bowtie = lasso_classify(
        snap, {{0.0f, 0.0f}, {10.0f, 10.0f}, {10.0f, 0.0f}, {0.0f, 10.0f}});
    EXPECT_EQ(bowtie, (std::vector<uint32_t>{0, 1}));

    // A square wound twice: even-odd counts 4 boundary crossings for the
    // center point → outside. A nonzero-winding rule would keep it in;
    // the spec's lasso must not.
    GraphSnapshot dbl;
    dbl.nodes.push_back(make_node_at(0, 5.0f, 5.0f));
    dbl.nodes.push_back(make_node_at(1, 15.0f, 5.0f));
    const std::vector<Vec2> twice = {
        {0.0f, 0.0f}, {10.0f, 0.0f}, {10.0f, 10.0f}, {0.0f, 10.0f},
        {0.0f, 0.0f}, {10.0f, 0.0f}, {10.0f, 10.0f}, {0.0f, 10.0f}};
    EXPECT_TRUE(lasso_classify(dbl, twice).empty());
}

TEST(SelectionModel, LassoSkipsNonFinitePositions) {
    GraphSnapshot snap;
    const float nan = std::numeric_limits<float>::quiet_NaN();
    snap.nodes.push_back(make_node_at(0, nan, 5.0f));
    snap.nodes.push_back(make_node_at(1, 5.0f, nan));
    snap.nodes.push_back(make_node_at(2, 5.0f, 5.0f));

    const std::vector<uint32_t> hits =
        lasso_classify(snap, rect_polygon(0.0f, 0.0f, 10.0f, 10.0f));
    // A NaN coordinate never classifies inside (every crossing test reads
    // false); the healthy node still does.
    EXPECT_EQ(hits, (std::vector<uint32_t>{2}));
}

// ---- extract_k_hop: the BFS closure ---------------------------------------------

TEST(SelectionModel, KHopDepthZeroIsTheSingleNode) {
    GraphSnapshot snap;
    for (uint32_t i = 0; i < 3; ++i) {
        snap.nodes.push_back(make_node(i));
    }
    snap.edges.push_back(make_edge(0, 1, 0.5f));
    snap.edges.push_back(make_edge(1, 2, 0.6f));
    snap.edges.push_back(make_edge(1, 1, 0.7f));  // self-loop on the center

    const GraphSnapshot sub = extract_k_hop(snap, 1, 0);
    ASSERT_EQ(sub.nodes.size(), std::size_t{1});
    EXPECT_EQ(sub.nodes[0].id, 1u);
    // Both endpoints of the self-loop sit in the closure → it is kept,
    // re-indexed to the singleton array.
    ASSERT_EQ(sub.edges.size(), std::size_t{1});
    EXPECT_EQ(sub.edges[0].source, 0u);
    EXPECT_EQ(sub.edges[0].target, 0u);
    EXPECT_FLOAT_EQ(sub.edges[0].weight, 0.7f);
}

TEST(SelectionModel, KHopOneHopClosureCarriesWholeGraphDegree) {
    GraphSnapshot snap;
    for (uint32_t i = 0; i < 6; ++i) {
        snap.nodes.push_back(make_node(i));
    }
    snap.edges.push_back(make_edge(0, 1, 0.1f));
    snap.edges.push_back(make_edge(0, 2, 0.2f));
    snap.edges.push_back(make_edge(0, 3, 0.3f));
    snap.edges.push_back(make_edge(0, 4, 0.4f));
    snap.edges.push_back(make_edge(3, 5, 0.5f));  // 5 is 2 hops out
    // Whole-graph degrees (from_session would stamp them; make_node does
    // not): hub 0 has 4, node 3 has 2 — one spoke inside the closure and
    // one tail (3,5) outside it.
    snap.nodes[0].degree = 4;
    for (uint32_t i = 1; i < 5; ++i) {
        snap.nodes[i].degree = 1;
    }
    snap.nodes[3].degree = 2;

    const GraphSnapshot sub = extract_k_hop(snap, 0, 1);
    ASSERT_EQ(sub.nodes.size(), std::size_t{5});
    for (uint32_t i = 0; i < 5; ++i) {
        EXPECT_EQ(sub.nodes[i].id, i);
    }
    EXPECT_EQ(edge_ends(sub),
              (std::vector<std::pair<uint32_t, uint32_t>>{
                  {0, 1}, {0, 2}, {0, 3}, {0, 4}}));

    // degree is the carried whole-graph value: node 3 has degree 2 in the
    // full graph but degree 1 inside the closure — carried means carried.
    EXPECT_EQ(sub.nodes[3].degree, 2u);
}

TEST(SelectionModel, KHopTwoHopsOnAChain) {
    GraphSnapshot snap;
    for (uint32_t i = 0; i < 6; ++i) {
        snap.nodes.push_back(make_node(i));
    }
    for (uint32_t i = 0; i < 5; ++i) {
        snap.edges.push_back(make_edge(i, i + 1, 0.5f));
    }

    const GraphSnapshot from0 = extract_k_hop(snap, 0, 2);
    ASSERT_EQ(from0.nodes.size(), std::size_t{3});
    EXPECT_EQ(edge_ends(from0),
              (std::vector<std::pair<uint32_t, uint32_t>>{{0, 1}, {1, 2}}));

    // Off-center: 2 hops from the middle of the chain reaches 5 nodes
    // (index 5 sits 3 hops out and is excluded).
    const GraphSnapshot from2 = extract_k_hop(snap, 2, 2);
    ASSERT_EQ(from2.nodes.size(), std::size_t{5});
    for (uint32_t i = 0; i < 5; ++i) {
        EXPECT_EQ(from2.nodes[i].id, i);
    }
    EXPECT_EQ(from2.edges.size(), std::size_t{4});
}

TEST(SelectionModel, KHopReIndexesEdgesToTheSubsetArray) {
    GraphSnapshot snap;
    for (uint32_t i = 0; i < 6; ++i) {
        snap.nodes.push_back(make_node(i));
    }
    // Closure around 4 at depth 1 is the non-contiguous index set
    // {2, 4, 5} — the remap to the output array is the point here.
    snap.edges.push_back(make_edge(0, 2, 0.1f));
    snap.edges.push_back(make_edge(2, 4, 0.2f));
    snap.edges.push_back(make_edge(4, 5, 0.3f));
    snap.edges.push_back(make_edge(1, 3, 0.4f));

    const GraphSnapshot sub = extract_k_hop(snap, 4, 1);
    ASSERT_EQ(sub.nodes.size(), std::size_t{3});
    EXPECT_EQ(sub.nodes[0].id, 2u);
    EXPECT_EQ(sub.nodes[1].id, 4u);
    EXPECT_EQ(sub.nodes[2].id, 5u);
    // (0,2) and (1,3) lost an endpoint; the two kept edges re-index.
    EXPECT_EQ(edge_ends(sub),
              (std::vector<std::pair<uint32_t, uint32_t>>{
                  {0, 1}, {1, 2}}));
}

TEST(SelectionModel, KHopKeepsOriginalIdsWhenIdsDifferFromIndices) {
    GraphSnapshot snap;
    snap.nodes.push_back(make_node(7));  // index 0
    snap.nodes.push_back(make_node(3));  // index 1
    snap.nodes.push_back(make_node(5));  // index 2
    // Edges speak indices (the snapshot convention): 7↔3↔5 as a chain.
    snap.edges.push_back(make_edge(0, 1, 0.5f));
    snap.edges.push_back(make_edge(1, 2, 0.6f));

    // Center id 3 (index 1), depth 1: ids keep their values, positions
    // order stays snapshot order.
    const GraphSnapshot sub = extract_k_hop(snap, 3, 1);
    ASSERT_EQ(sub.nodes.size(), std::size_t{3});
    EXPECT_EQ(sub.nodes[0].id, 7u);
    EXPECT_EQ(sub.nodes[1].id, 3u);
    EXPECT_EQ(sub.nodes[2].id, 5u);
    EXPECT_EQ(edge_ends(sub),
              (std::vector<std::pair<uint32_t, uint32_t>>{
                  {0, 1}, {1, 2}}));

    // depth 0 on id 5: one node, id intact, no edges survive.
    const GraphSnapshot solo = extract_k_hop(snap, 5, 0);
    ASSERT_EQ(solo.nodes.size(), std::size_t{1});
    EXPECT_EQ(solo.nodes[0].id, 5u);
    EXPECT_TRUE(solo.edges.empty());
}

TEST(SelectionModel, KHopDeepRequestsReachTheComponent) {
    GraphSnapshot snap;
    for (uint32_t i = 0; i < 6; ++i) {
        snap.nodes.push_back(make_node(i));
    }
    // Two components: 0-1-2-3 and 4-5.
    snap.edges.push_back(make_edge(0, 1, 0.5f));
    snap.edges.push_back(make_edge(1, 2, 0.5f));
    snap.edges.push_back(make_edge(2, 3, 0.5f));
    snap.edges.push_back(make_edge(4, 5, 0.5f));

    // A depth far beyond the node count is clamped to the component.
    const GraphSnapshot whole = extract_k_hop(snap, 1, 99);
    ASSERT_EQ(whole.nodes.size(), std::size_t{4});
    EXPECT_EQ(edge_ends(whole),
              (std::vector<std::pair<uint32_t, uint32_t>>{
                  {0, 1}, {1, 2}, {2, 3}}));

    const GraphSnapshot other = extract_k_hop(snap, 4, 99);
    ASSERT_EQ(other.nodes.size(), std::size_t{2});
    EXPECT_EQ(edge_ends(other),
              (std::vector<std::pair<uint32_t, uint32_t>>{{0, 1}}));
}

TEST(SelectionModel, KHopUnknownCenterYieldsHeaderOnlyEmpty) {
    GraphSnapshot snap;
    snap.arena_path = "/tmp/x.aprn-snap";
    snap.timestamp = 12345;
    for (uint32_t i = 0; i < 3; ++i) {
        snap.nodes.push_back(make_node(i));
    }
    snap.edges.push_back(make_edge(0, 1, 0.5f));
    snap.edges.push_back(make_edge(0, 9, 0.6f));  // corrupt target
    snap.edges.push_back(make_edge(9, 2, 0.7f));  // corrupt source

    // Unknown center ids — kInvalidNode included — resolve to no node.
    for (uint32_t bad : {8u, kInvalidNode}) {
        const GraphSnapshot sub = extract_k_hop(snap, bad, 2);
        EXPECT_TRUE(sub.nodes.empty());
        EXPECT_TRUE(sub.edges.empty());
        // Header-only: the empty subgraph stays attributable.
        EXPECT_EQ(sub.arena_path, "/tmp/x.aprn-snap");
        EXPECT_EQ(sub.timestamp, 12345u);
    }

    // A valid center with corrupt edges in the list: the BFS ignores
    // them and the extraction drops them, without a crash.
    const GraphSnapshot sub = extract_k_hop(snap, 1, 1);
    ASSERT_EQ(sub.nodes.size(), std::size_t{2});
    EXPECT_EQ(edge_ends(sub),
              (std::vector<std::pair<uint32_t, uint32_t>>{{0, 1}}));
}

TEST(SelectionModel, KHopCarriesPerNodeFieldsAndHeader) {
    GraphSnapshot snap;
    snap.arena_path = "/tmp/arena.aprn";
    snap.timestamp = 4242;
    snap.embed_dim = 3;

    GraphSnapshot::Node rich = make_node(11);
    rich.community = 4;
    rich.sheaf_score = 0.75f;
    rich.pos_x = 12.5f;
    rich.pos_y = -3.25f;
    rich.degree = 7;
    rich.label = "L";
    rich.snippet = "S";
    rich.embedding = {0.1f, 0.2f, 0.3f};
    snap.nodes.push_back(rich);
    snap.nodes.push_back(make_node(12));
    snap.edges.push_back(make_edge(0, 1, 0.5f));
    // The analysis vectors describe whole-graph runs; the extraction
    // contract keeps them out of the subgraph (from_session's honest
    // scope) — pin that even when the input carries them.
    snap.persistence_bars.push_back({1, 0.0f, 1.0f});
    snap.mapper_nodes.push_back({42, 0, 0.5f, {11, 12}});

    const GraphSnapshot sub = extract_k_hop(snap, 11, 0);
    ASSERT_EQ(sub.nodes.size(), std::size_t{1});
    const GraphSnapshot::Node& n = sub.nodes[0];
    EXPECT_EQ(n.id, 11u);
    EXPECT_EQ(n.community, 4u);
    EXPECT_FLOAT_EQ(n.sheaf_score, 0.75f);
    EXPECT_FLOAT_EQ(n.pos_x, 12.5f);
    EXPECT_FLOAT_EQ(n.pos_y, -3.25f);
    EXPECT_EQ(n.degree, 7u);
    EXPECT_EQ(n.label, std::string{"L"});
    EXPECT_EQ(n.snippet, std::string{"S"});
    EXPECT_EQ(n.embedding, (std::vector<float>{0.1f, 0.2f, 0.3f}));

    EXPECT_EQ(sub.version, 1u);
    EXPECT_EQ(sub.embed_dim, 3u);
    EXPECT_EQ(sub.arena_path, "/tmp/arena.aprn");
    EXPECT_EQ(sub.timestamp, 4242u);
    EXPECT_TRUE(sub.persistence_bars.empty());
    EXPECT_TRUE(sub.mapper_nodes.empty());
}

// ---- extract_induced: the lasso path -------------------------------------------

TEST(SelectionModel, InducedOnSelectionKeepsSnapshotOrder) {
    GraphSnapshot snap;
    for (uint32_t i = 0; i < 5; ++i) {
        snap.nodes.push_back(make_node(i));
    }
    snap.edges.push_back(make_edge(0, 1, 0.1f));
    snap.edges.push_back(make_edge(1, 2, 0.2f));
    snap.edges.push_back(make_edge(2, 3, 0.3f));
    snap.edges.push_back(make_edge(3, 4, 0.4f));
    snap.edges.push_back(make_edge(0, 4, 0.5f));

    Selection sel;
    sel.replace({1, 2, 3});
    const GraphSnapshot sub = extract_induced(snap, sel);
    ASSERT_EQ(sub.nodes.size(), std::size_t{3});
    EXPECT_EQ(sub.nodes[0].id, 1u);
    EXPECT_EQ(sub.nodes[1].id, 2u);
    EXPECT_EQ(sub.nodes[2].id, 3u);
    // Selection pick order is 1,2,3 — the extraction still emits
    // snapshot order; the two interior edges re-index.
    EXPECT_EQ(edge_ends(sub),
              (std::vector<std::pair<uint32_t, uint32_t>>{
                  {0, 1}, {1, 2}}));
}

TEST(SelectionModel, InducedSkipsUnknownIdsAndToleratesEmpty) {
    GraphSnapshot snap;
    for (uint32_t i = 0; i < 4; ++i) {
        snap.nodes.push_back(make_node(i));
    }
    snap.edges.push_back(make_edge(0, 1, 0.5f));
    snap.arena_path = "/tmp/a.aprn";
    snap.timestamp = 77;

    Selection sel;
    sel.replace({1, 42, 0, kInvalidNode});  // 42 + sentinel: foreign
    const GraphSnapshot sub = extract_induced(snap, sel);
    ASSERT_EQ(sub.nodes.size(), std::size_t{2});
    EXPECT_EQ(sub.nodes[0].id, 0u);
    EXPECT_EQ(sub.nodes[1].id, 1u);
    EXPECT_EQ(edge_ends(sub),
              (std::vector<std::pair<uint32_t, uint32_t>>{{0, 1}}));

    // An empty selection (or all-foreign) yields the header-only empty.
    const GraphSnapshot none = extract_induced(snap, Selection{});
    EXPECT_TRUE(none.nodes.empty());
    EXPECT_TRUE(none.edges.empty());
    EXPECT_EQ(none.arena_path, "/tmp/a.aprn");
    EXPECT_EQ(none.timestamp, 77u);
}

TEST(SelectionModel, InducedResolvesIdsNotIndices) {
    GraphSnapshot snap;
    snap.nodes.push_back(make_node(7));  // index 0
    snap.nodes.push_back(make_node(3));  // index 1
    snap.nodes.push_back(make_node(5));  // index 2
    snap.edges.push_back(make_edge(1, 2, 0.5f));  // ids 3↔5

    Selection sel;
    sel.replace({5, 3});
    const GraphSnapshot sub = extract_induced(snap, sel);
    // Ids 3 and 5 live at indices 1 and 2: the selection resolves
    // them, keeps snapshot order, and re-indexes the edge.
    ASSERT_EQ(sub.nodes.size(), std::size_t{2});
    EXPECT_EQ(sub.nodes[0].id, 3u);
    EXPECT_EQ(sub.nodes[1].id, 5u);
    EXPECT_EQ(edge_ends(sub),
              (std::vector<std::pair<uint32_t, uint32_t>>{{0, 1}}));
}

// ---- predict_links: CH over the subgraph ----------------------------------------

TEST(SelectionModel, PredictLinksProposesMissingChordsInIds) {
    // A 4-cycle on ids 10..13 misses its two chords; each chord pair
    // shares both other nodes as common neighbors (ext_deg 0 each) so
    // the CH3-L3 score is 1/(1+0) + 1/(1+0) = 2.0 — at or over the
    // default threshold 0.5.
    GraphSnapshot sub;
    sub.nodes.push_back(make_node(10));
    sub.nodes.push_back(make_node(11));
    sub.nodes.push_back(make_node(12));
    sub.nodes.push_back(make_node(13));
    sub.edges.push_back(make_edge(0, 1, 0.5f));  // 10↔11
    sub.edges.push_back(make_edge(1, 2, 0.5f));  // 11↔12
    sub.edges.push_back(make_edge(2, 3, 0.5f));  // 12↔13
    sub.edges.push_back(make_edge(3, 0, 0.5f));  // 13↔10

    const std::vector<LinkProposal> proposals = predict_links(sub);
    ASSERT_EQ(proposals.size(), std::size_t{2});
    EXPECT_EQ(proposal_pairs(proposals),
              (std::vector<std::pair<uint32_t, uint32_t>>{
                  {10, 12}, {11, 13}}));
    for (const auto& p : proposals) {
        EXPECT_FLOAT_EQ(p.ch_score, 2.0f);
    }
}

TEST(SelectionModel, PredictLinksThresholdAndCapConfigureTheScan) {
    GraphSnapshot cycle;
    for (uint32_t id = 10; id < 14; ++id) {
        cycle.nodes.push_back(make_node(id));
    }
    cycle.edges.push_back(make_edge(0, 1, 0.5f));
    cycle.edges.push_back(make_edge(1, 2, 0.5f));
    cycle.edges.push_back(make_edge(2, 3, 0.5f));
    cycle.edges.push_back(make_edge(3, 0, 0.5f));

    // Above the 2.0 scores: nothing proposes.
    CannistraciHebbConfig strict;
    strict.threshold = 2.5f;
    EXPECT_TRUE(predict_links(cycle, strict).empty());

    // At the score (the >= rule): both chords survive.
    CannistraciHebbConfig at_edge;
    at_edge.threshold = 2.0f;
    EXPECT_EQ(predict_links(cycle, at_edge).size(), std::size_t{2});

    // The proposal cap trims mid-scan (predict's early exit).
    CannistraciHebbConfig capped;
    capped.max_proposals = 1;
    const std::vector<LinkProposal> one = predict_links(cycle, capped);
    ASSERT_EQ(one.size(), std::size_t{1});
    EXPECT_FLOAT_EQ(one[0].ch_score, 2.0f);
}

TEST(SelectionModel, PredictLinksNeverProposesExistingEdges) {
    // Path 0-1-2: the only 2-hop pair is (0,2) — the connected
    // pairs (0,1) and (1,2) must never come back. Its lone common
    // neighbor 1 has degree 2, ext_deg = 2-1 = 1, so the score is 0.5
    // (exactly the default threshold → proposed).
    GraphSnapshot path;
    for (uint32_t i = 0; i < 3; ++i) {
        path.nodes.push_back(make_node(i));
    }
    path.edges.push_back(make_edge(0, 1, 0.5f));
    path.edges.push_back(make_edge(1, 2, 0.5f));

    const std::vector<LinkProposal> proposals = predict_links(path);
    ASSERT_EQ(proposals.size(), std::size_t{1});
    EXPECT_EQ(proposals[0].source_id, 0u);
    EXPECT_EQ(proposals[0].target_id, 2u);
    EXPECT_FLOAT_EQ(proposals[0].ch_score, 0.5f);
}

TEST(SelectionModel, PredictLinksDegenerateSubgraphsProposeNothing) {
    GraphSnapshot empty;
    EXPECT_TRUE(predict_links(empty).empty());

    GraphSnapshot solo;
    solo.nodes.push_back(make_node(0));
    EXPECT_TRUE(predict_links(solo).empty());

    GraphSnapshot pair;
    pair.nodes.push_back(make_node(0));
    pair.nodes.push_back(make_node(1));
    pair.edges.push_back(make_edge(0, 1, 0.5f));
    EXPECT_TRUE(predict_links(pair).empty());
}

TEST(SelectionModel, PredictLinksOnAnExtractedSubgraph) {
    // The drilldown flow: extract the 1-hop closure of node 0 on a
    // 6-cycle, then predict on the extracted snapshot. The closure is a
    // star 1-0-5 (ids kept, edges re-indexed to (0,1),(2,0)) and the
    // only latent pair is (1,5): common neighbor 0, degree 2, ext_deg 1,
    // score 0.5.
    GraphSnapshot snap;
    for (uint32_t i = 0; i < 6; ++i) {
        snap.nodes.push_back(make_node(i));
    }
    for (uint32_t i = 0; i < 6; ++i) {
        snap.edges.push_back(make_edge(i, (i + 1) % 6, 0.5f));
    }

    const GraphSnapshot sub = extract_k_hop(snap, 0, 1);
    ASSERT_EQ(sub.nodes.size(), std::size_t{3});
    EXPECT_EQ(edge_ends(sub),
              (std::vector<std::pair<uint32_t, uint32_t>>{
                  {0, 1}, {2, 0}}));

    const std::vector<LinkProposal> proposals = predict_links(sub);
    ASSERT_EQ(proposals.size(), std::size_t{1});
    EXPECT_EQ(proposals[0].source_id, 1u);
    EXPECT_EQ(proposals[0].target_id, 5u);
    EXPECT_FLOAT_EQ(proposals[0].ch_score, 0.5f);
}

// ---- the phase-10 flow: lasso → Selection → induced → predict -------------------

TEST(SelectionModel, LassoToInducedDrilldownFlow) {
    // Three clusters on the world canvas; the lasso rectangle grabs the
    // left cluster only, the induced subgraph keeps it whole, and CH
    // proposes the chord the cluster is missing.
    GraphSnapshot snap;
    snap.nodes.push_back(make_node_at(0, 1.0f, 1.0f));
    snap.nodes.push_back(make_node_at(1, 2.0f, 1.0f));
    snap.nodes.push_back(make_node_at(2, 1.0f, 2.0f));
    snap.nodes.push_back(make_node_at(3, 1.5f, 1.5f));  // hub of the left quad
    snap.nodes.push_back(make_node_at(4, 20.0f, 1.0f));  // right, outside
    snap.nodes.push_back(make_node_at(5, 21.0f, 2.0f));  // outside
    snap.edges.push_back(make_edge(0, 3, 0.5f));
    snap.edges.push_back(make_edge(1, 3, 0.5f));
    snap.edges.push_back(make_edge(2, 3, 0.5f));
    snap.edges.push_back(make_edge(4, 5, 0.5f));

    const std::vector<uint32_t> hits =
        lasso_classify(snap, rect_polygon(0.0f, 0.0f, 3.0f, 3.0f));
    EXPECT_EQ(hits, (std::vector<uint32_t>{0, 1, 2, 3}));

    Selection sel;
    sel.replace(hits);
    const GraphSnapshot sub = extract_induced(snap, sel);
    ASSERT_EQ(sub.nodes.size(), std::size_t{4});
    EXPECT_EQ(edge_ends(sub),
              (std::vector<std::pair<uint32_t, uint32_t>>{
                  {0, 3}, {1, 3}, {2, 3}}));

    // The star's latent pairs — (0,1), (0,2), (1,2) — each share the hub
    // as their only common neighbor: deg(3) = 3, |common| = 1, ext_deg =
    // 3-1 = 2, score = 1/(1+2) ≈ 0.3333 < 0.5 → no proposals at 0.5.
    CannistraciHebbConfig strict;
    strict.threshold = 0.5f;
    EXPECT_TRUE(predict_links(sub, strict).empty());

    // At a threshold the star's latent pairs clear, all three come back.
    CannistraciHebbConfig loose;
    loose.threshold = 1.0f / 3.0f;
    const std::vector<LinkProposal> proposals = predict_links(sub, loose);
    EXPECT_EQ(proposal_pairs(proposals),
              (std::vector<std::pair<uint32_t, uint32_t>>{
                  {0, 1}, {0, 2}, {1, 2}}));
    for (const auto& p : proposals) {
        EXPECT_FLOAT_EQ(p.ch_score, 1.0f / 3.0f);
    }
}
