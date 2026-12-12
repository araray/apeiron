// tests/test_snapshot_query.cpp
// ============================================================================
// Apeiron — Snapshot → CQL bridge + Command Bar state tests (viz spec §4.6)
// ============================================================================
//
// The 8d command bar runs CQL against the loaded snapshot through the
// SnapshotQuery.hpp bridge (a core::Graph + communities rebuilt from the
// frozen snapshot, a query::Executor with only the snapshot's text wired).
// These run in every suite — the bridge and CommandBar.hpp's helpers are
// ImGui-free and apeiron_core carries the query layer:
//   - graph_from_snapshot: node/edge counts, the corrupt-endpoint skip,
//     degree agreement with the snapshot's own degree fields
//   - run_snapshot_query: the pinned STATS + WHERE degree pair, SUBGRAPH
//     neighborhood, the get_text snippet rule, and the executor's honest
//     refusals (NEAREST out of range, INSERT/SEARCH without hooks,
//     EXPORT SNAPSHOT without the session hook) — plus the documented
//     NEAREST graph-neighbor fallback (no HNSW ≠ refusal)
//   - run_snapshot_query_full (9b §4.4 overlay seam): PATHFIND
//     publishes the structured overlay (pressure field, post-solve edge
//     conductivities, id-mapped primary path), SELECT leaves it absent,
//     a disconnected pair pins the present-but-empty-path behavior,
//     ids ≠ indices prove the path's id mapping, and corrupt edges
//     keep edge_conductivity aligned on the snapshot's stored values
//   - CommandBar state helpers: the 1000-line history cap on push, save
//     and load, and append_result_lines' newline split
//
// ============================================================================

#include "apeiron/viz/CommandBar.hpp"
#include "apeiron/viz/SnapshotQuery.hpp"
#include "test_helpers.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <cstdint>
#include <fstream>
#include <string>
#include <vector>

using namespace apeiron;
using apeiron::core::EdgeType;
using apeiron::core::GraphSnapshot;
using apeiron::viz::CommandBarState;
using apeiron::test::TempFile;

namespace {

/// ~10-node fixture: a hub (node 0, degree 6), a triangle 7-8-9, typed
/// cross edges, three communities, one label-less node whose snippet is what
/// get_text must serve (the §4.1.1 rule), and two corrupt-endpoint edges
/// that must be skipped without touching any degree.
GraphSnapshot make_snapshot() {
    GraphSnapshot snap;
    snap.arena_path = "<snapshot-query-test>";
    snap.embed_dim = 128;

    for (uint32_t i = 0; i < 10; ++i) {
        GraphSnapshot::Node node{};
        node.id = i;
        node.community = i / 4;  // 0-3, 4-7, 8-9
        node.degree = 0;
        node.label = "node " + std::to_string(i);
        node.snippet = "text " + std::to_string(i);
        snap.nodes.push_back(node);
    }
    snap.nodes[3].label.clear();
    snap.nodes[3].snippet = "the needle lives here";

    const auto add_edge = [&snap](uint32_t a, uint32_t b, EdgeType type,
                                  float weight) {
        snap.edges.push_back(GraphSnapshot::Edge{
            a, b, weight, 0.0f, 1.0f, static_cast<uint8_t>(type)});
        snap.nodes[a].degree += 1;
        snap.nodes[b].degree += 1;
    };

    // Valid edges (14): hub star, one extra ring link, triangle, typed cross links.
    add_edge(0, 1, EdgeType::Original, 0.9f);
    add_edge(0, 2, EdgeType::Original, 0.9f);
    add_edge(0, 3, EdgeType::Original, 0.9f);
    add_edge(0, 4, EdgeType::Original, 0.9f);
    add_edge(0, 5, EdgeType::Original, 0.9f);
    add_edge(0, 6, EdgeType::Original, 0.9f);
    add_edge(1, 2, EdgeType::Original, 0.8f);
    add_edge(7, 8, EdgeType::Original, 0.7f);
    add_edge(7, 9, EdgeType::Original, 0.7f);
    add_edge(8, 9, EdgeType::Original, 0.7f);
    add_edge(2, 7, EdgeType::Physarum, 0.6f);
    add_edge(5, 9, EdgeType::Hallucinated, 0.5f);
    add_edge(3, 8, EdgeType::Manual, 0.4f);
    add_edge(4, 9, EdgeType::HNSW, 0.6f);

    // Corrupt endpoint ids: skipped by convention, no degree side effects.
    snap.edges.push_back(GraphSnapshot::Edge{
        0, 999, 1.0f, 0.0f, 1.0f,
        static_cast<uint8_t>(EdgeType::Original)});
    snap.edges.push_back(GraphSnapshot::Edge{
        1000, 1, 1.0f, 0.0f, 1.0f,
        static_cast<uint8_t>(EdgeType::Original)});
    return snap;
}

/// Overlay-seam fixture (§4.4): six nodes — the 0-1-2-3-4 chain, the
/// 0-4 shortcut and the dangling 2-5 branch — every edge Original with
/// the solver-friendly base conductivity 1.0 (writer-built snapshots ship
/// 0.0 and the solver floors them at min_conductivity; a clean 1.0
/// keeps the adaptation deltas unambiguous). The dangling branch is the
/// guaranteed "conductivity moved" witness: its tip's pressure
/// converges to its parent's, so the tube's flux hits zero and the
/// decay term shrinks it strictly every iteration. `ids` (when given)
/// overrides the node ids — writer-built snapshots use id == index, a
/// hand-loaded file need not.
GraphSnapshot make_pathfind_snapshot(
    const std::vector<uint32_t>* ids = nullptr) {
    const std::vector<uint32_t> index_ids{0, 1, 2, 3, 4, 5};
    const std::vector<uint32_t>& node_ids = ids ? *ids : index_ids;

    GraphSnapshot snap;
    snap.arena_path = "<snapshot-overlay-test>";
    snap.embed_dim = 4;
    for (uint32_t i = 0; i < 6; ++i) {
        GraphSnapshot::Node node{};
        node.id = node_ids[i];
        node.community = 0;
        node.degree = 0;
        node.label = "node " + std::to_string(i);
        node.snippet = "text " + std::to_string(i);
        snap.nodes.push_back(node);
    }
    const auto add_edge = [&snap](uint32_t a, uint32_t b) {
        snap.edges.push_back(GraphSnapshot::Edge{
            a, b, 1.0f, 1.0f, 1.0f,
            static_cast<uint8_t>(EdgeType::Original)});
        snap.nodes[a].degree += 1;
        snap.nodes[b].degree += 1;
    };
    add_edge(0, 1);
    add_edge(1, 2);
    add_edge(2, 3);
    add_edge(3, 4);
    add_edge(0, 4);  // shortcut: the flow highway
    add_edge(2, 5);  // dangling branch: zero steady flux, strictly decays
    return snap;
}

/// Two disjoint chains — {0,1,2} and {3,4,5} — for the failed-solve
/// pin: PATHFIND 0 TO 3 clears every trivial rejection and runs a full
/// solve (pressure field published) but no route exists.
GraphSnapshot make_split_snapshot() {
    GraphSnapshot snap;
    snap.arena_path = "<snapshot-overlay-split-test>";
    snap.embed_dim = 4;
    for (uint32_t i = 0; i < 6; ++i) {
        GraphSnapshot::Node node{};
        node.id = i;
        node.community = i / 3;
        node.degree = 0;
        node.label = "node " + std::to_string(i);
        node.snippet = "text " + std::to_string(i);
        snap.nodes.push_back(node);
    }
    const auto add_edge = [&snap](uint32_t a, uint32_t b) {
        snap.edges.push_back(GraphSnapshot::Edge{
            a, b, 1.0f, 1.0f, 1.0f,
            static_cast<uint8_t>(EdgeType::Original)});
        snap.nodes[a].degree += 1;
        snap.nodes[b].degree += 1;
    };
    add_edge(0, 1);
    add_edge(1, 2);
    add_edge(3, 4);
    add_edge(4, 5);
    return snap;
}

} // namespace

// ---- graph_from_snapshot ------------------------------------------------------

TEST(SnapshotQuery, GraphFromSnapshotCountsAndCorruptSkip) {
    const GraphSnapshot snap = make_snapshot();
    const apeiron::core::Graph graph =
        apeiron::viz::graph_from_snapshot(snap);

    // 10 nodes; 14 undirected edges → 28 directed half-edges.
    EXPECT_EQ(graph.num_nodes(), 10u);
    EXPECT_EQ(graph.num_edges(),
              static_cast<std::size_t>(28));
    // The two corrupt-endpoint edges never landed.
    EXPECT_FALSE(graph.has_edge(0, 999));
    EXPECT_FALSE(graph.has_edge(1, 1000));
}

TEST(SnapshotQuery, GraphFromSnapshotDegreeAgreement) {
    const GraphSnapshot snap = make_snapshot();
    const apeiron::core::Graph graph =
        apeiron::viz::graph_from_snapshot(snap);
    for (uint32_t i = 0; i < snap.nodes.size(); ++i) {
        EXPECT_EQ(graph.degree(i), snap.nodes[i].degree) << "node " << i;
    }
    // Spot pins: the hub carries degree 6, the isolated-ish node 6 degree 1.
    EXPECT_EQ(snap.nodes[0].degree, 6u);
    EXPECT_EQ(snap.nodes[6].degree, 1u);
}

TEST(SnapshotQuery, CommunitiesFromSnapshotParallelArray) {
    const GraphSnapshot snap = make_snapshot();
    const std::vector<uint32_t> communities =
        apeiron::viz::communities_from_snapshot(snap);
    ASSERT_EQ(communities.size(), snap.nodes.size());
    for (std::size_t i = 0; i < snap.nodes.size(); ++i) {
        EXPECT_EQ(communities[i], snap.nodes[i].community) << "node " << i;
    }
}

// ---- run_snapshot_query: success paths -------------------------------------------

TEST(SnapshotQuery, RunStatsReportsCounts) {
    const auto result = apeiron::viz::run_snapshot_query(
        make_snapshot(), "STATS");
    ASSERT_TRUE(result.success);
    EXPECT_NE(result.message.find("Graph Statistics:"),
              std::string::npos);
    EXPECT_NE(result.message.find("Nodes:"), std::string::npos);
    EXPECT_NE(result.message.find("10"), std::string::npos);
    EXPECT_NE(result.message.find("Edges:"), std::string::npos);
    EXPECT_NE(result.message.find("14"), std::string::npos);  // 28/2
}

TEST(SnapshotQuery, RunSelectDegreeFilter) {
    const auto result = apeiron::viz::run_snapshot_query(
        make_snapshot(), "SELECT * FROM nodes WHERE degree > 5");
    ASSERT_TRUE(result.success);
    const auto* rows =
        std::get_if<std::vector<query::NodeRow>>(&result.data);
    ASSERT_NE(rows, nullptr);
    // Only the hub (degree 6) clears the bar.
    ASSERT_EQ(rows->size(), 1u);
    EXPECT_EQ((*rows)[0].node_id, 0u);
    EXPECT_EQ((*rows)[0].degree, 6u);
}

TEST(SnapshotQuery, RunSelectTextContainsServesSnippet) {
    // WHERE text CONTAINS exercises ctx.get_text: the label-less node 3
    // must be served by its snippet, every labeled node by its label.
    const auto result = apeiron::viz::run_snapshot_query(
        make_snapshot(), "SELECT * FROM nodes WHERE text CONTAINS \"needle\"");
    ASSERT_TRUE(result.success);
    const auto* rows =
        std::get_if<std::vector<query::NodeRow>>(&result.data);
    ASSERT_NE(rows, nullptr);
    ASSERT_EQ(rows->size(), 1u);
    EXPECT_EQ((*rows)[0].node_id, 3u);
}

TEST(SnapshotQuery, RunSubgraphNeighborhood) {
    const auto result = apeiron::viz::run_snapshot_query(
        make_snapshot(), "SUBGRAPH 7 depth=1");
    ASSERT_TRUE(result.success);
    const auto* sub =
        std::get_if<query::SubgraphResult>(&result.data);
    ASSERT_NE(sub, nullptr);
    // 1-hop neighborhood of node 7: itself, 8, 9 and the Physarum 2-7.
    ASSERT_EQ(sub->nodes.size(), 4u);
    std::vector<uint32_t> ids;
    for (const auto& row : sub->nodes) {
        ids.push_back(row.node_id);
    }
    const std::vector<uint32_t> want{2, 7, 8, 9};
    EXPECT_EQ(ids, want);
    // Each undirected pair once: 2-7, 7-8, 7-9, 8-9.
    EXPECT_EQ(sub->edges.size(), 4u);
}

// ---- run_snapshot_query: honest refusals + the documented fallback -------

TEST(SnapshotQuery, RunNearestOutOfRangeHonestFailure) {
    // NEAREST's honest failure: a node id outside the rebuilt graph.
    const auto result = apeiron::viz::run_snapshot_query(
        make_snapshot(), "NEAREST 999");
    EXPECT_FALSE(result.success);
    EXPECT_NE(result.message.find("out of range"), std::string::npos);
}

TEST(SnapshotQuery, RunNearestGraphFallbackSucceeds) {
    // Documented behavior: without HNSW wiring NEAREST does NOT refuse —
    // it honestly falls back to the graph's own adjacency (the
    // NearestGraphBased executor precedent), capped at k. Graph
    // adjacency is append-only, so node 0's first k neighbors are the
    // star edges 0-1, 0-2, 0-3 in insertion order.
    const auto result = apeiron::viz::run_snapshot_query(
        make_snapshot(), "NEAREST 0 k=3");
    ASSERT_TRUE(result.success);
    const auto* rows =
        std::get_if<std::vector<query::NodeRow>>(&result.data);
    ASSERT_NE(rows, nullptr);
    ASSERT_EQ(rows->size(), 3u);
    EXPECT_EQ((*rows)[0].node_id, 1u);  // 0-1, 1-2
    EXPECT_EQ((*rows)[0].degree, 2u);
    EXPECT_EQ((*rows)[1].node_id, 2u);  // 0-2, 1-2, 2-7
    EXPECT_EQ((*rows)[1].degree, 3u);
    EXPECT_EQ((*rows)[2].node_id, 3u);  // 0-3, 3-8
    EXPECT_EQ((*rows)[2].degree, 2u);
}

TEST(SnapshotQuery, RunInsertNodeHonestRefusal) {
    const auto result = apeiron::viz::run_snapshot_query(
        make_snapshot(), "INSERT NODE \"x\"");
    EXPECT_FALSE(result.success);
    EXPECT_NE(result.message.find("read-only"), std::string::npos);
}

TEST(SnapshotQuery, RunSearchHonestRefusal) {
    const auto result = apeiron::viz::run_snapshot_query(
        make_snapshot(), "SEARCH \"needle\"");
    EXPECT_FALSE(result.success);
    EXPECT_NE(result.message.find("No HNSW index available"),
              std::string::npos);
}

TEST(SnapshotQuery, RunExportSnapshotHonestRefusal) {
    const auto result = apeiron::viz::run_snapshot_query(
        make_snapshot(), "EXPORT SNAPSHOT INTO \"out.aprn-snap\"");
    EXPECT_FALSE(result.success);
    EXPECT_NE(result.message.find("unavailable"), std::string::npos);
}

// ---- run_snapshot_query_full: the §4.4 Physarum overlay seam --------------

TEST(SnapshotQuery, FullPathfindPublishesOverlay) {
    const GraphSnapshot snap = make_pathfind_snapshot();
    const apeiron::viz::SnapshotRun run =
        apeiron::viz::run_snapshot_query_full(snap, "PATHFIND 0 TO 4");
    ASSERT_TRUE(run.qr.success);

    ASSERT_TRUE(run.overlay.has_value());
    const apeiron::viz::PhysarumOverlay& overlay = *run.overlay;
    EXPECT_FALSE(overlay.empty());

    // Pressure field: one entry per snapshot node, boundaries pinned.
    ASSERT_EQ(overlay.pressures.size(), snap.nodes.size());
    EXPECT_FLOAT_EQ(overlay.pressures[0], 1.0f);  // source, fixed
    EXPECT_FLOAT_EQ(overlay.pressures[4], 0.0f);   // sink, fixed

    // Primary path: a real route with the endpoint ids honored, every hop
    // an actual snapshot edge.
    ASSERT_FALSE(overlay.path.empty());
    EXPECT_EQ(overlay.path.front(), snap.nodes[0].id);
    EXPECT_EQ(overlay.path.back(), snap.nodes[4].id);
    for (std::size_t i = 0; i + 1 < overlay.path.size(); ++i) {
        const uint32_t a = overlay.path[i];
        const uint32_t b = overlay.path[i + 1];
        bool adjacent = false;
        for (const auto& edge : snap.edges) {
            if ((edge.source == a && edge.target == b) ||
                (edge.source == b && edge.target == a)) {
                adjacent = true;
                break;
            }
        }
        EXPECT_TRUE(adjacent) << "path hop " << a << " -> " << b;
    }
    EXPECT_GT(overlay.path_conductivity, 0.0f);

    // Post-solve conductivities: one per snapshot edge, and the solve
    // moved at least one off its stored 1.0 — the dangling 2-5 edge
    // (snapshot edge index 5) decays strictly, flux zero in the steady
    // state.
    ASSERT_EQ(overlay.edge_conductivity.size(), snap.edges.size());
    EXPECT_LT(overlay.edge_conductivity[5], 1.0f);
}

TEST(SnapshotQuery, FullSelectHasNoOverlay) {
    const GraphSnapshot snap = make_pathfind_snapshot();
    const apeiron::viz::SnapshotRun run =
        apeiron::viz::run_snapshot_query_full(
            snap, "SELECT * FROM nodes WHERE degree >= 2");
    ASSERT_TRUE(run.qr.success);
    const auto* rows =
        std::get_if<std::vector<query::NodeRow>>(&run.qr.data);
    ASSERT_NE(rows, nullptr);
    EXPECT_EQ(rows->size(), 5u);  // everyone but the dangling tip

    // Only PATHFIND fills the out-hook; a SELECT leaves it untouched,
    // so the structured overlay stays absent.
    EXPECT_FALSE(run.overlay.has_value());
}

TEST(SnapshotQuery, FullPathfindNoRouteOverlayPresentEmptyPath) {
    // Pinned behavior (documented on SnapshotRun): a disconnected
    // pair still runs a full solve — the executor reports success and
    // the solver still publishes its pressure field — so the overlay
    // is PRESENT with an empty path and bottleneck 0; the empty path
    // is the honest "no route".
    const GraphSnapshot snap = make_split_snapshot();
    const apeiron::viz::SnapshotRun run =
        apeiron::viz::run_snapshot_query_full(snap, "PATHFIND 0 TO 3");

    ASSERT_TRUE(run.qr.success);
    const auto* path = std::get_if<query::PathResult>(&run.qr.data);
    ASSERT_NE(path, nullptr);
    EXPECT_TRUE(path->path.empty());  // the executor's honest no-route

    ASSERT_TRUE(run.overlay.has_value());
    EXPECT_FALSE(run.overlay->empty());      // pressures published
    EXPECT_TRUE(run.overlay->path.empty());  // no route in the seam
    EXPECT_EQ(run.overlay->path_conductivity, 0.0f);
    ASSERT_EQ(run.overlay->pressures.size(), snap.nodes.size());
    ASSERT_EQ(run.overlay->edge_conductivity.size(), snap.edges.size());
}

TEST(SnapshotQuery, FullPathfindMapsIndicesToSnapshotIds) {
    // Hand-loaded snapshots need not have id == index. CQL speaks
    // rebuilt-graph indices; the overlay contract speaks snapshot ids.
    const std::vector<uint32_t> ids{100u, 42u, 7u, 255u, 3000u, 99999u};
    const GraphSnapshot snap = make_pathfind_snapshot(&ids);
    const apeiron::viz::SnapshotRun run =
        apeiron::viz::run_snapshot_query_full(snap, "PATHFIND 0 TO 4");
    ASSERT_TRUE(run.qr.success);

    // The text result carries the solver's graph indices...
    const auto* pr = std::get_if<query::PathResult>(&run.qr.data);
    ASSERT_NE(pr, nullptr);
    ASSERT_FALSE(pr->path.empty());
    EXPECT_EQ(pr->path.front(), 0u);
    EXPECT_EQ(pr->path.back(), 4u);

    // ...while the overlay carries the snapshot's node ids.
    ASSERT_TRUE(run.overlay.has_value());
    ASSERT_FALSE(run.overlay->path.empty());
    EXPECT_EQ(run.overlay->path.front(), 100u);
    EXPECT_EQ(run.overlay->path.back(), 3000u);
    for (uint32_t id : run.overlay->path) {
        EXPECT_NE(std::find(ids.begin(), ids.end(), id), ids.end())
            << "overlay path id " << id << " is not a snapshot id";
    }
}

TEST(SnapshotQuery, FullPathfindCorruptEdgesKeepAlignment) {
    // Corrupt-endpoint edges never reach the rebuilt graph; the overlay
    // still carries one entry per snapshot edge (parallel alignment),
    // with the snapshot's stored conductivity marking the untouched
    // gap. 0.75 is distinct from the valid edges' base 1.0 and from
    // anything the solver produces.
    GraphSnapshot snap = make_pathfind_snapshot();
    constexpr float kMarker = 0.75f;
    snap.edges.insert(
        snap.edges.begin() + 2,
        GraphSnapshot::Edge{0, 999, 1.0f, kMarker, 1.0f,
                           static_cast<uint8_t>(EdgeType::Original)});
    snap.edges.insert(
        snap.edges.begin() + 5,
        GraphSnapshot::Edge{1000, 3, 1.0f, kMarker, 1.0f,
                           static_cast<uint8_t>(EdgeType::Original)});
    // snap.edges now: 0-1, 1-2, [0-999], 2-3, 3-4, [1000-3], 0-4, 2-5.

    const apeiron::viz::SnapshotRun run =
        apeiron::viz::run_snapshot_query_full(snap, "PATHFIND 0 TO 4");
    ASSERT_TRUE(run.qr.success);
    ASSERT_TRUE(run.overlay.has_value());
    const auto& ec = run.overlay->edge_conductivity;

    // Alignment survives: 8 entries for 8 snapshot edges.
    ASSERT_EQ(ec.size(), snap.edges.size());
    ASSERT_EQ(ec.size(), 8u);
    // The corrupt entries keep the snapshot's stored marker value.
    EXPECT_FLOAT_EQ(ec[2], kMarker);
    EXPECT_FLOAT_EQ(ec[5], kMarker);
    // The valid entries carry post-solve values: the dangling branch
    // (now edge index 7) strictly decayed below its stored 1.0.
    EXPECT_LT(ec[7], 1.0f);
    // And the solve still found its route through the valid edges.
    ASSERT_FALSE(run.overlay->path.empty());
    EXPECT_EQ(run.overlay->path.front(), snap.nodes[0].id);
    EXPECT_EQ(run.overlay->path.back(), snap.nodes[4].id);
}

// ---- CommandBar state helpers ---------------------------------------------------

TEST(CommandBar, PushSaveLoadHonorThousandLineCap) {
    CommandBarState state;
    const TempFile tmp(".history");
    state.history_path = tmp.path();

    // Empty input is not a command.
    apeiron::viz::push_history(state, "");
    EXPECT_TRUE(state.history.empty());

    // 1005 pushes → the newest 1000 survive in memory (entries 5..1004).
    for (int i = 0; i < 1005; ++i) {
        apeiron::viz::push_history(state,
                                 "cmd " + std::to_string(i));
    }
    EXPECT_EQ(state.history.size(), apeiron::viz::kHistoryCap);
    EXPECT_EQ(state.history.front(), "cmd 5");
    EXPECT_EQ(state.history.back(), "cmd 1004");
    EXPECT_EQ(state.history_cursor, state.history.size());

    // The file carries the same cap.
    apeiron::viz::save_history(state);
    std::ifstream in(tmp.path());
    int file_lines = 0;
    std::string line;
    while (std::getline(in, line)) {
        ++file_lines;
    }
    EXPECT_EQ(file_lines, 1000);

    // A fresh bar loads the file back and starts at the live input.
    CommandBarState fresh;
    fresh.history_path = tmp.path();
    apeiron::viz::load_history(fresh);
    EXPECT_EQ(fresh.history.size(), apeiron::viz::kHistoryCap);
    EXPECT_EQ(fresh.history.front(), "cmd 5");
    EXPECT_EQ(fresh.history.back(), "cmd 1004");
    EXPECT_EQ(fresh.history_cursor, fresh.history.size());
}

TEST(CommandBar, LoadMissingFileLeavesHistoryEmpty) {
    CommandBarState state;
    const TempFile tmp(".history");  // never written → absent on disk
    state.history_path = tmp.path();
    apeiron::viz::load_history(state);
    EXPECT_TRUE(state.history.empty());
    EXPECT_EQ(state.history_cursor, 0u);

    // History still works after a failed load.
    apeiron::viz::push_history(state, "STATS");
    ASSERT_EQ(state.history.size(), 1u);
    EXPECT_EQ(state.history.back(), "STATS");
    EXPECT_EQ(state.history_cursor, 1u);
}

TEST(CommandBar, AppendResultLinesSplitsFormatOutput) {
    CommandBarState state;
    const auto result = apeiron::viz::run_snapshot_query(
        make_snapshot(), "STATS");
    ASSERT_TRUE(result.success);
    apeiron::viz::append_result_lines(state, result);

    ASSERT_FALSE(state.output_lines.empty());
    EXPECT_EQ(state.output_lines.front(), "Graph Statistics:");
    EXPECT_FALSE(state.output_lines.back().empty());  // no trailing blank
    EXPECT_TRUE(state.scroll_to_bottom);

    // A refused query renders as its single "Error: ..." line.
    const auto refused = apeiron::viz::run_snapshot_query(
        make_snapshot(), "INSERT NODE \"x\"");
    const std::size_t before = state.output_lines.size();
    apeiron::viz::append_result_lines(state, refused);
    ASSERT_EQ(state.output_lines.size(), before + 1);
    EXPECT_EQ(state.output_lines.back(), "Error: " + refused.message);
}
