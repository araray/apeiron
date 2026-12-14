// tests/test_replay_model.cpp
// ============================================================================
// Apeiron — replay model tests (viz spec §5.5, phase 10 item 1)
// ============================================================================
//
// ReplayPanel.cpp is the ImGui TU (it rides the APEIRON_BUILD_VIZ layer),
// but the timeline model, the merge primitive and the playhead frame
// math are inline in the header, so these run in every suite — the
// GUI-less CI trees included:
//   - the timeline: degenerate [0, 0] on an empty log; the span is the
//     first/last recorded instant; the frozen image is chronologically
//     sorted (the two-recorder interleave the engine's own log can
//     hold), equal stamps keeping log order
//   - index_at: the state boundary (events at or before T = the
//     [0, index_at(T)) prefix), clamped to [0, count] at both ends
//   - the normalized <-> instant mapping, both directions, plus the
//     single-instant degenerate span
//   - apply_graph_event per type: insert + degree bumps, duplicate-add
//     rewrite, erase + clamped drop, corrupt ids ignored whole,
//     score-only / label-only node events, marker events mutating
//     nothing
//   - record_replay_insertion, the score-channel twin of the merge
//     primitive: insert / duplicate-rewrite / erase / no-op per event
//     type, the oriented-pair key packing, and the mirror contract —
//     the map's keys and scores are exactly the pairs and weights the
//     same prefix left inserted in the snapshot
//   - the round-trip the phase-10 plan pins: the SAME events applied
//     through the IPC apply helpers (the wire shape of each event —
//     exactly what IpcServer::broadcast_loop puts on the wire for
//     edge events, and the NodeDelta carrying the same information for
//     node events) must produce the byte-identical snapshot image as
//     the replay primitive
//   - the app's reconstruction recipe end to end: events() prefix at
//     index_at(T) applied over a base snapshot = the state as of T
//   - the playhead advance: speed x real time across the µs span,
//     stopping (playing -> false) at the final frame
//
// ============================================================================

#include "apeiron/viz/ReplayPanel.hpp"
// The IPC apply helpers — the merge semantics the replay primitive must
// mirror, and the EdgeDelta/NodeDelta wire shapes (all inline in
// IpcClient.hpp/Protocol.hpp, so this links in GUI-less trees).
#include "apeiron/ipc/IpcClient.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

using namespace apeiron;
using apeiron::core::EventLog;
using apeiron::core::EventType;
using apeiron::core::GraphEvent;
using apeiron::ipc::EdgeDelta;
using apeiron::ipc::EdgeDeltaKind;
using apeiron::ipc::NodeDelta;
using Snapshot = apeiron::core::GraphSnapshot;
using apeiron::viz::ReplayPanel;
using apeiron::viz::ReplayPanelState;
using apeiron::viz::ReplayTimeline;

namespace {

/// One replay event, timestamped by hand (record(const GraphEvent&)
/// keeps the caller's stamp — the wire timeline the replay wants).
/// GraphEvent aggregate order: type, timestamp, source, target, value,
/// edge_type.
[[nodiscard]] GraphEvent ev(EventType type, uint64_t ts, uint32_t source,
                            uint32_t target, float value,
                            uint8_t edge_type = 0)
{
    return GraphEvent{type, ts, source, target, value, edge_type};
}

/// Four nodes (id == index), one edge (0,1) with matching degrees
/// (1,1,0,0) — the honest starting state every apply test reasons
/// from (the test_ipc_viz.cpp base).
[[nodiscard]] Snapshot base_snapshot()
{
    Snapshot snap;
    snap.arena_path = "file.aprn";
    snap.embed_dim = 4;
    for (uint32_t i = 0; i < 4; ++i) {
        Snapshot::Node n{};
        n.id = i;
        n.community = i;
        n.sheaf_score = 0.1f * static_cast<float>(i);
        n.pos_x = 10.0f * static_cast<float>(i);
        n.pos_y = 20.0f * static_cast<float>(i);
        n.degree = (i == 0 || i == 1) ? 1u : 0u;
        n.label = "node " + std::to_string(i);
        snap.nodes.push_back(n);
    }
    // Edge aggregate order: source, target, weight, conductivity, length, type.
    snap.edges.push_back(Snapshot::Edge{0, 1, 1.0f, 0.5f, 2.0f, 2});
    return snap;
}

/// The same four nodes with no edges — the pristine base the prefix
/// reconstruction grows from.
[[nodiscard]] Snapshot bare_snapshot()
{
    Snapshot snap = base_snapshot();
    snap.edges.clear();
    for (auto& node : snap.nodes) {
        node.degree = 0;
    }
    return snap;
}

/// The snapshot's serialized image — the byte-exact cross-check
/// currency (two structurally identical snapshots serialize
/// identically: fixed key order, no ambient state).
[[nodiscard]] std::vector<std::byte> image_of(const Snapshot& snap)
{
    std::vector<std::byte> out;
    snap.write_msgpack_bytes(out);
    return out;
}

/// First snapshot edge row matching the oriented pair, or end().
[[nodiscard]] std::vector<Snapshot::Edge>::const_iterator
find_edge(const Snapshot& snap, uint32_t source, uint32_t target)
{
    return std::find_if(snap.edges.begin(), snap.edges.end(),
                       [source, target](const Snapshot::Edge& e) {
                           return e.source == source && e.target == target;
                       });
}

/// The IPC wire shape of one replay event — what IpcServer's broadcast
/// loop (src/ipc/IpcServer.cpp) puts on the wire for the edge kinds
/// (an EdgeDelta whose unset fields stay zero-filled, exactly like the
/// engine builds it), and for the node kinds the NodeDelta carrying
/// the same information the replay primitive applies: the field the
/// event moves plus a restatement of the field it does not
/// (apply_node_delta writes both unconditionally, so the unmoved one
/// rides along unchanged — a no-op by construction). Marker-only
/// events have no live-delta counterpart and apply nothing.
void apply_via_ipc(Snapshot& snap, const GraphEvent& event)
{
    switch (event.type) {
    case EventType::EdgeAdded:
    case EventType::EdgeRemoved: {
        // EdgeDelta aggregate order: kind, source, target, weight, length,
        // conductivity, edge_type.
        EdgeDelta delta{};
        delta.kind = event.type == EventType::EdgeAdded
                        ? EdgeDeltaKind::Add
                        : EdgeDeltaKind::Remove;
        delta.source = event.source;
        delta.target = event.target;
        delta.weight = event.value;
        delta.edge_type = event.edge_type;
        apeiron::ipc::apply_edge_delta(snap, delta);
        break;
    }
    case EventType::NodeScoreUpdated:
        if (event.source < snap.nodes.size()) {
            apeiron::ipc::apply_node_delta(
                snap, NodeDelta{event.source,
                                snap.nodes[event.source].community,
                                event.value});
        }
        break;
    case EventType::CommunityChanged:
        if (event.source < snap.nodes.size()) {
            const float label =
                (event.value >= 0.0f) ? event.value : 0.0f;
            apeiron::ipc::apply_node_delta(
                snap, NodeDelta{event.source,
                                static_cast<uint32_t>(label),
                                snap.nodes[event.source].sheaf_score});
        }
        break;
    case EventType::PhysarumSolveCompleted:
    case EventType::ConsistencyComputed:
        break;
    }
}

/// A timeline built by recording `events` into a fresh log, in the
/// given order (hand-stamped — the caller controls the clock).
[[nodiscard]] ReplayTimeline
    timeline_of(const std::vector<GraphEvent>& events)
{
    EventLog log;
    for (const GraphEvent& event : events) {
        log.record(event);
    }
    return ReplayTimeline(log);
}

} // namespace

// ---- ReplayTimeline ----------------------------------------------------------

TEST(ReplayTimeline, EmptyLogIsDegenerateZeroZero)
{
    const ReplayTimeline timeline{EventLog{}};

    EXPECT_EQ(timeline.t0(), std::uint64_t{0});
    EXPECT_EQ(timeline.t1(), std::uint64_t{0});
    EXPECT_EQ(timeline.event_count(), std::size_t{0});
    EXPECT_TRUE(timeline.empty());
    EXPECT_TRUE(timeline.degenerate());
    // Every query stays total on the degenerate span, never a crash.
    EXPECT_EQ(timeline.index_at(0), std::size_t{0});
    EXPECT_EQ(timeline.index_at(1'000'000), std::size_t{0});
    EXPECT_FLOAT_EQ(timeline.normalized_at(0), 0.0f);
    EXPECT_EQ(timeline.time_at(0.0f), std::uint64_t{0});
    EXPECT_EQ(timeline.time_at(0.75f), std::uint64_t{0});
    EXPECT_EQ(timeline.time_at(1.0f), std::uint64_t{0});
}

TEST(ReplayTimeline, SpanIsFirstAndLastInstantChronologicallySorted)
{
    // Recorded out of clock order — the shape the engine's own log can
    // hold: two recording threads share one lock, so append order is
    // scheduler order (the 300 stamp landed before both 100 stamps).
    const ReplayTimeline timeline = timeline_of({
        ev(EventType::EdgeAdded, 300, 1, 2, 0.5f, 2),
        ev(EventType::EdgeAdded, 100, 2, 3, 0.5f, 1),
        ev(EventType::NodeScoreUpdated, 200, 3, 0, 0.9f),
        ev(EventType::EdgeAdded, 100, 0, 3, 0.25f, 3),
    });

    EXPECT_EQ(timeline.t0(), std::uint64_t{100});
    EXPECT_EQ(timeline.t1(), std::uint64_t{300});
    EXPECT_EQ(timeline.event_count(), std::size_t{4});
    EXPECT_FALSE(timeline.empty());
    EXPECT_FALSE(timeline.degenerate());

    // The frozen image is the clock order, and the equal stamps keep
    // the log's own order (stable — the truth is unknowable below one
    // clock tick, and stability keeps the replay deterministic).
    ASSERT_EQ(timeline.events().size(), std::size_t{4});
    EXPECT_EQ(timeline.events()[0].timestamp, std::uint64_t{100});
    EXPECT_EQ(timeline.events()[0].source, 2u);  // first of the 100s
    EXPECT_EQ(timeline.events()[1].timestamp, std::uint64_t{100});
    EXPECT_EQ(timeline.events()[1].source, 0u);  // second of the 100s
    EXPECT_EQ(timeline.events()[2].timestamp, std::uint64_t{200});
    EXPECT_EQ(timeline.events()[3].timestamp, std::uint64_t{300});
}

TEST(ReplayTimeline, IndexAtClampsBothEnds)
{
    const ReplayTimeline timeline = timeline_of({
        ev(EventType::EdgeAdded, 10, 0, 1, 0.5f),
        ev(EventType::EdgeAdded, 20, 1, 2, 0.5f),
        ev(EventType::EdgeAdded, 30, 2, 3, 0.5f),
        ev(EventType::EdgeAdded, 40, 3, 0, 0.5f),
    });

    // Below everything: nothing applied yet.
    EXPECT_EQ(timeline.index_at(0), std::size_t{0});
    EXPECT_EQ(timeline.index_at(9), std::size_t{0});
    // At an event's own stamp the event counts as applied (strictly
    // greater defines the boundary): the state as of T=10 includes
    // the first event.
    EXPECT_EQ(timeline.index_at(10), std::size_t{1});
    EXPECT_EQ(timeline.index_at(15), std::size_t{1});
    EXPECT_EQ(timeline.index_at(20), std::size_t{2});
    EXPECT_EQ(timeline.index_at(39), std::size_t{3});
    // At the last instant and past it: everything applied, clamped.
    EXPECT_EQ(timeline.index_at(40), std::size_t{4});
    EXPECT_EQ(timeline.index_at(999), std::size_t{4});
}

TEST(ReplayTimeline, NormalizedMappingRoundTrips)
{
    const ReplayTimeline timeline = timeline_of({
        ev(EventType::EdgeAdded, 100, 0, 1, 0.5f),
        ev(EventType::EdgeAdded, 300, 1, 2, 0.5f),
    });

    // T -> normalized, with the ends and the outside clamps.
    EXPECT_FLOAT_EQ(timeline.normalized_at(100), 0.0f);
    EXPECT_FLOAT_EQ(timeline.normalized_at(200), 0.5f);
    EXPECT_FLOAT_EQ(timeline.normalized_at(300), 1.0f);
    EXPECT_FLOAT_EQ(timeline.normalized_at(50), 0.0f);
    EXPECT_FLOAT_EQ(timeline.normalized_at(350), 1.0f);

    // Normalized -> T, both ends exact.
    EXPECT_EQ(timeline.time_at(0.0f), std::uint64_t{100});
    EXPECT_EQ(timeline.time_at(0.25f), std::uint64_t{150});
    EXPECT_EQ(timeline.time_at(0.5f), std::uint64_t{200});
    EXPECT_EQ(timeline.time_at(1.0f), std::uint64_t{300});
    // A wild head clamps into the span.
    EXPECT_EQ(timeline.time_at(-1.0f), std::uint64_t{100});
    EXPECT_EQ(timeline.time_at(2.0f), std::uint64_t{300});

    // The composition is the identity on the span (quarters of a
    // 200us span are float-exact).
    for (const uint64_t t : {std::uint64_t{100}, std::uint64_t{150},
                             std::uint64_t{200}, std::uint64_t{250},
                             std::uint64_t{300}}) {
        EXPECT_EQ(timeline.time_at(timeline.normalized_at(t)), t);
    }
}

TEST(ReplayTimeline, DegenerateSingleInstantTimeline)
{
    const ReplayTimeline timeline = timeline_of({
        ev(EventType::EdgeAdded, 77, 0, 1, 0.5f),
    });

    EXPECT_EQ(timeline.t0(), std::uint64_t{77});
    EXPECT_EQ(timeline.t1(), std::uint64_t{77});
    EXPECT_EQ(timeline.event_count(), std::size_t{1});
    EXPECT_TRUE(timeline.degenerate());  // one shared instant: no length

    // The single instant is the timeline's end: at it, the event is
    // already applied (index_at's boundary rule), so normalized_at
    // pins it to 1 — the two mappings agree.
    EXPECT_EQ(timeline.index_at(76), std::size_t{0});
    EXPECT_EQ(timeline.index_at(77), std::size_t{1});
    EXPECT_EQ(timeline.index_at(78), std::size_t{1});
    EXPECT_FLOAT_EQ(timeline.normalized_at(76), 0.0f);
    EXPECT_FLOAT_EQ(timeline.normalized_at(77), 1.0f);
    EXPECT_EQ(timeline.time_at(0.0f), std::uint64_t{77});
    EXPECT_EQ(timeline.time_at(1.0f), std::uint64_t{77});
}

// ---- apply_graph_event --------------------------------------------------------

TEST(ReplayApply, EdgeAddedInsertsAndBumpsDegrees)
{
    Snapshot snap = base_snapshot();
    // The event carries weight (value) and edge type only: the row
    // lands with conductivity/length 0 — the same row the engine's
    // EdgeDelta conversion inserts (EdgeDelta{} zero-fills the rest).
    apeiron::viz::apply_graph_event(
        snap, ev(EventType::EdgeAdded, 10, 2, 3, 0.5f, 2));

    ASSERT_EQ(snap.edges.size(), 2u);
    const auto it = find_edge(snap, 2, 3);
    ASSERT_TRUE(it != snap.edges.end());
    EXPECT_FLOAT_EQ(it->weight, 0.5f);
    EXPECT_FLOAT_EQ(it->conductivity, 0.0f);
    EXPECT_FLOAT_EQ(it->length, 0.0f);
    EXPECT_EQ(it->type, 2u);
    EXPECT_EQ(snap.nodes[2].degree, 1u);
    EXPECT_EQ(snap.nodes[3].degree, 1u);
    EXPECT_EQ(snap.nodes[0].degree, 1u);  // untouched
    EXPECT_EQ(snap.nodes[1].degree, 1u);  // untouched

    // Duplicate add on the oriented pair: rewrite, not re-insert — no
    // second row, no degree drift (absence decides, kind is advisory).
    apeiron::viz::apply_graph_event(
        snap, ev(EventType::EdgeAdded, 20, 2, 3, 9.0f, 1));
    EXPECT_EQ(snap.edges.size(), 2u);
    const auto rewritten = find_edge(snap, 2, 3);
    ASSERT_TRUE(rewritten != snap.edges.end());
    EXPECT_FLOAT_EQ(rewritten->weight, 9.0f);
    EXPECT_FLOAT_EQ(rewritten->conductivity, 0.0f);
    EXPECT_FLOAT_EQ(rewritten->length, 0.0f);
    EXPECT_EQ(rewritten->type, 1u);
    EXPECT_EQ(snap.nodes[2].degree, 1u);
    EXPECT_EQ(snap.nodes[3].degree, 1u);
}

TEST(ReplayApply, EdgeRemovedErasesClampedAtZero)
{
    Snapshot snap = base_snapshot();
    apeiron::viz::apply_graph_event(
        snap, ev(EventType::EdgeRemoved, 10, 0, 1, 0.0f));

    EXPECT_TRUE(snap.edges.empty());
    EXPECT_EQ(snap.nodes[0].degree, 0u);
    EXPECT_EQ(snap.nodes[1].degree, 0u);

    // Removing an absent pair is a no-op — the counters never wrap.
    apeiron::viz::apply_graph_event(
        snap, ev(EventType::EdgeRemoved, 20, 0, 1, 0.0f));
    EXPECT_TRUE(snap.edges.empty());
    EXPECT_EQ(snap.nodes[0].degree, 0u);
    EXPECT_EQ(snap.nodes[1].degree, 0u);

    // A hand-built inconsistent state (an edge whose endpoint claims
    // degree 0): the erase still removes the row but the counter
    // clamps at 0 instead of wrapping past it.
    Snapshot inconsistent = base_snapshot();
    inconsistent.nodes[0].degree = 0;
    apeiron::viz::apply_graph_event(
        inconsistent, ev(EventType::EdgeRemoved, 30, 0, 1, 0.0f));
    EXPECT_TRUE(inconsistent.edges.empty());
    EXPECT_EQ(inconsistent.nodes[0].degree, 0u);
    EXPECT_EQ(inconsistent.nodes[1].degree, 0u);
}

TEST(ReplayApply, CorruptIdsIgnoredWhole)
{
    Snapshot snap = base_snapshot();
    const std::vector<std::byte> before = image_of(snap);

    // Edge events with a corrupt endpoint, node events with an
    // unknown id — every one ignored whole, nothing invented.
    apeiron::viz::apply_graph_event(
        snap, ev(EventType::EdgeAdded, 10, 0, 99, 1.0f, 1));
    apeiron::viz::apply_graph_event(
        snap, ev(EventType::EdgeAdded, 20, 99, 1, 1.0f, 1));
    apeiron::viz::apply_graph_event(
        snap, ev(EventType::EdgeRemoved, 30, 99, 0, 0.0f));
    apeiron::viz::apply_graph_event(
        snap, ev(EventType::NodeScoreUpdated, 40, 99, 0, 0.5f));
    apeiron::viz::apply_graph_event(
        snap, ev(EventType::CommunityChanged, 50, 99, 0, 7.0f));

    EXPECT_EQ(snap.nodes.size(), 4u);
    EXPECT_EQ(snap.edges.size(), 1u);
    EXPECT_EQ(image_of(snap), before);  // byte-identical: nothing moved
}

TEST(ReplayApply, NodeScoreUpdatedMovesScoreOnly)
{
    Snapshot snap = base_snapshot();
    apeiron::viz::apply_graph_event(
        snap, ev(EventType::NodeScoreUpdated, 10, 2, 0, 0.9f));

    EXPECT_FLOAT_EQ(snap.nodes[2].sheaf_score, 0.9f);
    // The label, the degree, the positions: all stay — the score is the
    // only field the event carries.
    EXPECT_EQ(snap.nodes[2].community, 2u);
    EXPECT_EQ(snap.nodes[2].degree, 0u);
    EXPECT_EQ(snap.nodes[2].label, "node 2");
    EXPECT_FLOAT_EQ(snap.nodes[2].pos_x, 20.0f);
    EXPECT_FLOAT_EQ(snap.nodes[0].sheaf_score, 0.0f);  // neighbors stay
}

TEST(ReplayApply, CommunityChangedMovesLabelOnly)
{
    Snapshot snap = base_snapshot();
    apeiron::viz::apply_graph_event(
        snap, ev(EventType::CommunityChanged, 10, 2, 0, 7.0f));

    EXPECT_EQ(snap.nodes[2].community, 7u);
    EXPECT_FLOAT_EQ(snap.nodes[2].sheaf_score, 0.2f);  // the score stays
    EXPECT_EQ(snap.nodes[2].degree, 0u);
    EXPECT_EQ(snap.nodes[1].community, 1u);  // neighbors stay

    // A negative label is corrupt: it pins to 0 (the cast must stay
    // defined), and it still touches nothing else.
    apeiron::viz::apply_graph_event(
        snap, ev(EventType::CommunityChanged, 20, 1, 0, -3.0f));
    EXPECT_EQ(snap.nodes[1].community, 0u);
    EXPECT_FLOAT_EQ(snap.nodes[1].sheaf_score, 0.1f);
}

TEST(ReplayApply, MarkersMutateNothing)
{
    Snapshot snap = base_snapshot();
    const std::vector<std::byte> before = image_of(snap);

    // The solve/consistency markers only date the timeline; their
    // payloads (endpoints, counts, deltas) are results that ride the
    // live IPC paths, never the replay reconstruction.
    apeiron::viz::apply_graph_event(
        snap, ev(EventType::PhysarumSolveCompleted, 10, 1, 2, 0.42f));
    apeiron::viz::apply_graph_event(
        snap, ev(EventType::ConsistencyComputed, 20, 3, 5, 0.9f));

    EXPECT_EQ(image_of(snap), before);  // byte-identical: no mutation
}

// ---- record_replay_insertion (the phase-10 score channel) -------------

TEST(ReplayInsert, EdgeAddedRecordsScoreAndInstant)
{
    apeiron::viz::ReplayInsertions inserts;
    apeiron::viz::record_replay_insertion(
        inserts, ev(EventType::EdgeAdded, 300, 2, 3, 1.75f, 2));

    ASSERT_EQ(inserts.size(), 1u);
    const auto entry =
        inserts.find(apeiron::viz::replay_insertion_key(2, 3));
    ASSERT_TRUE(entry != inserts.end());
    EXPECT_FLOAT_EQ(entry->second.score, 1.75f);
    EXPECT_EQ(entry->second.event_us, std::uint64_t{300});
}

TEST(ReplayInsert, DuplicateAddRewritesNotReInserts)
{
    apeiron::viz::ReplayInsertions inserts;
    apeiron::viz::record_replay_insertion(
        inserts, ev(EventType::EdgeAdded, 300, 2, 3, 1.75f, 2));
    apeiron::viz::record_replay_insertion(
        inserts, ev(EventType::EdgeAdded, 500, 2, 3, 0.5f, 1));

    // One entry carrying the LATEST score and instant — the same rewrite
    // rule apply_graph_event's duplicate add follows.
    ASSERT_EQ(inserts.size(), 1u);
    const auto entry =
        inserts.find(apeiron::viz::replay_insertion_key(2, 3));
    ASSERT_TRUE(entry != inserts.end());
    EXPECT_FLOAT_EQ(entry->second.score, 0.5f);
    EXPECT_EQ(entry->second.event_us, std::uint64_t{500});
}

TEST(ReplayInsert, EdgeRemovedErases)
{
    apeiron::viz::ReplayInsertions inserts;
    apeiron::viz::record_replay_insertion(
        inserts, ev(EventType::EdgeAdded, 300, 2, 3, 1.75f, 2));
    apeiron::viz::record_replay_insertion(
        inserts, ev(EventType::EdgeRemoved, 400, 2, 3, 0.0f));

    EXPECT_TRUE(inserts.empty());
}

TEST(ReplayInsert, RemoveAbsentIsNoOp)
{
    apeiron::viz::ReplayInsertions inserts;
    apeiron::viz::record_replay_insertion(
        inserts, ev(EventType::EdgeRemoved, 100, 7, 9, 0.0f));

    EXPECT_TRUE(inserts.empty());
}

TEST(ReplayInsert, ReAddAfterRemove)
{
    apeiron::viz::ReplayInsertions inserts;
    apeiron::viz::record_replay_insertion(
        inserts, ev(EventType::EdgeAdded, 300, 2, 3, 1.75f, 2));
    apeiron::viz::record_replay_insertion(
        inserts, ev(EventType::EdgeRemoved, 400, 2, 3, 0.0f));
    apeiron::viz::record_replay_insertion(
        inserts, ev(EventType::EdgeAdded, 600, 2, 3, 2.0f, 2));

    // The re-added pair is a fresh insertion: one entry, the newest values.
    ASSERT_EQ(inserts.size(), 1u);
    const auto entry =
        inserts.find(apeiron::viz::replay_insertion_key(2, 3));
    ASSERT_TRUE(entry != inserts.end());
    EXPECT_FLOAT_EQ(entry->second.score, 2.0f);
    EXPECT_EQ(entry->second.event_us, std::uint64_t{600});
}

TEST(ReplayInsert, NonEdgeEventsAreNoOps)
{
    apeiron::viz::ReplayInsertions inserts;
    apeiron::viz::record_replay_insertion(
        inserts, ev(EventType::NodeScoreUpdated, 10, 2, 0, 0.9f));
    apeiron::viz::record_replay_insertion(
        inserts, ev(EventType::CommunityChanged, 20, 1, 0, 7.0f));
    apeiron::viz::record_replay_insertion(
        inserts, ev(EventType::PhysarumSolveCompleted, 30, 0, 1, 0.42f));
    apeiron::viz::record_replay_insertion(
        inserts, ev(EventType::ConsistencyComputed, 40, 3, 5, 0.9f));

    EXPECT_TRUE(inserts.empty());
}

TEST(ReplayInsert, KeyPacksOrientedPair)
{
    EXPECT_EQ(apeiron::viz::replay_insertion_key(0, 0), std::uint64_t{0});
    EXPECT_EQ(apeiron::viz::replay_insertion_key(0, 1), std::uint64_t{1});
    EXPECT_EQ(apeiron::viz::replay_insertion_key(1, 0),
              std::uint64_t{1} << 32);
    EXPECT_EQ(apeiron::viz::replay_insertion_key(0x12345678u, 0x9ABCDEF0u),
              (std::uint64_t{0x12345678} << 32) | 0x9ABCDEF0);
    // Oriented: a reversed pair is a distinct key, exactly as the
    // snapshot's edge rows distinguish them.
    EXPECT_NE(apeiron::viz::replay_insertion_key(2, 3),
              apeiron::viz::replay_insertion_key(3, 2));
}

TEST(ReplayInsert, MirrorsApplyInsertedPairs)
{
    // The mirror contract: the same script through the merge primitive
    // and the score channel must agree on WHICH pairs are inserted —
    // the map's keys are exactly the oriented pairs the
    // reconstruction holds as edges, each carrying the same value the
    // snapshot row took as its weight.
    const std::vector<GraphEvent> script = {
        ev(EventType::EdgeAdded, 10, 0, 1, 0.75f, 2),
        ev(EventType::EdgeAdded, 20, 2, 3, 1.5f, 1),
        ev(EventType::NodeScoreUpdated, 30, 2, 0, 0.9f),
        ev(EventType::EdgeAdded, 40, 0, 1, 0.9f, 2),  // duplicate add
        ev(EventType::EdgeAdded, 50, 3, 3, 2.0f, 3),  // self-loop
        ev(EventType::PhysarumSolveCompleted, 60, 0, 1, 0.42f),
        ev(EventType::EdgeRemoved, 70, 2, 3, 0.0f),
        ev(EventType::ConsistencyComputed, 80, 3, 2, 0.9f),
        ev(EventType::EdgeAdded, 90, 2, 3, 0.5f, 1),  // re-add after remove
    };
    Snapshot snap = bare_snapshot();
    apeiron::viz::ReplayInsertions inserts;
    for (const GraphEvent& event : script) {
        apeiron::viz::apply_graph_event(snap, event);
        apeiron::viz::record_replay_insertion(inserts, event);
    }

    // Equal sizes + every snapshot pair found = the two sets are the same
    // (a bijection, so no stale map entry and no missing one).
    ASSERT_EQ(snap.edges.size(), std::size_t{3});
    ASSERT_EQ(inserts.size(), snap.edges.size());
    for (const auto& edge : snap.edges) {
        const auto entry = inserts.find(
            apeiron::viz::replay_insertion_key(edge.source,
                                                  edge.target));
        ASSERT_TRUE(entry != inserts.end())
            << "pair (" << edge.source << ',' << edge.target
            << ") missing from the insertion map";
        EXPECT_FLOAT_EQ(entry->second.score, edge.weight);
    }
}

// ---- the IPC round-trip cross-check ------------------------------------------

TEST(ReplayApply, MatchesIpcApplyImage)
{
    // A mixed, chronological script exercising every mapping: a
    // duplicate add, a fresh add, a self-loop (both endpoint bumps land
    // on one node), the two node kinds in sequence, corrupt ids of both
    // kinds, both markers, an erase of the base edge, and an erase of
    // an added edge.
    const std::vector<GraphEvent> script = {
        ev(EventType::EdgeAdded, 10, 0, 1, 0.75f, 2),
        ev(EventType::EdgeAdded, 20, 2, 3, 0.5f, 1),
        ev(EventType::NodeScoreUpdated, 30, 2, 0, 0.9f),
        ev(EventType::CommunityChanged, 40, 1, 0, 7.0f),
        ev(EventType::EdgeAdded, 50, 0, 99, 1.0f, 0),
        ev(EventType::NodeScoreUpdated, 60, 99, 0, 0.4f),
        ev(EventType::EdgeAdded, 70, 3, 3, 0.25f, 3),
        ev(EventType::PhysarumSolveCompleted, 80, 0, 1, 0.42f),
        ev(EventType::EdgeRemoved, 90, 0, 1, 0.0f),
        ev(EventType::ConsistencyComputed, 100, 3, 2, 0.9f),
        ev(EventType::CommunityChanged, 110, 2, 0, 5.0f),
        ev(EventType::EdgeRemoved, 120, 2, 3, 0.0f),
    };

    Snapshot replayed = base_snapshot();
    for (const GraphEvent& event : script) {
        apeiron::viz::apply_graph_event(replayed, event);
    }
    Snapshot via_ipc = base_snapshot();
    for (const GraphEvent& event : script) {
        apply_via_ipc(via_ipc, event);
    }

    // THE cross-check: the same events, the two merge paths, byte-identical
    // images.
    ASSERT_EQ(image_of(replayed), image_of(via_ipc));

    // And the script's arithmetic, read directly off the replay side:
    // (0,1) rewritten then removed -> gone; (2,3) added then removed
    // -> gone; the self-loop (3,3) is the one surviving row.
    ASSERT_EQ(replayed.edges.size(), 1u);
    const auto loop = find_edge(replayed, 3, 3);
    ASSERT_TRUE(loop != replayed.edges.end());
    EXPECT_FLOAT_EQ(loop->weight, 0.25f);
    EXPECT_FLOAT_EQ(loop->conductivity, 0.0f);
    EXPECT_FLOAT_EQ(loop->length, 0.0f);
    EXPECT_EQ(loop->type, 3u);
    // Degrees: 0/1 gave their base edge back (1 -> 0); 2 took and
    // returned the (2,3) bump (0 -> 1 -> 0); 3 kept the loop — the
    // (2,3) add/erase cancel (+1 -1) and the self-loop bumps it twice
    // (both endpoint bumps land on one node) for a net 2.
    EXPECT_EQ(replayed.nodes[0].degree, 0u);
    EXPECT_EQ(replayed.nodes[1].degree, 0u);
    EXPECT_EQ(replayed.nodes[2].degree, 0u);
    EXPECT_EQ(replayed.nodes[3].degree, 2u);
    // Node fields: score-then-label on node 2, label-only on node 1,
    // the corrupt id touched nothing.
    EXPECT_FLOAT_EQ(replayed.nodes[2].sheaf_score, 0.9f);
    EXPECT_EQ(replayed.nodes[2].community, 5u);
    EXPECT_EQ(replayed.nodes[1].community, 7u);
    EXPECT_FLOAT_EQ(replayed.nodes[1].sheaf_score, 0.1f);
    EXPECT_FLOAT_EQ(replayed.nodes[0].sheaf_score, 0.0f);
    EXPECT_EQ(replayed.nodes[0].community, 0u);
}

// ---- the reconstruction recipe end to end -------------------------------------

TEST(ReplayTimeline, PrefixReconstructionIsStateAsOfT)
{
    // The app's recipe, exactly: a base snapshot, the timeline's sorted
    // image, and events()[0, index_at(T)) applied in order = the state
    // as of instant T.
    const ReplayTimeline timeline = timeline_of({
        ev(EventType::EdgeAdded, 10, 0, 1, 0.5f, 2),
        ev(EventType::EdgeAdded, 20, 2, 3, 0.5f, 1),
        ev(EventType::EdgeRemoved, 30, 0, 1, 0.0f),
    });

    // T = 15: only the first event is in the prefix.
    Snapshot as_of_15 = bare_snapshot();
    const std::size_t i15 = timeline.index_at(15);
    ASSERT_EQ(i15, std::size_t{1});
    for (std::size_t i = 0; i < i15; ++i) {
        apeiron::viz::apply_graph_event(as_of_15, timeline.events()[i]);
    }
    EXPECT_EQ(as_of_15.edges.size(), 1u);
    EXPECT_TRUE(find_edge(as_of_15, 0, 1) != as_of_15.edges.end());
    EXPECT_FALSE(find_edge(as_of_15, 2, 3) != as_of_15.edges.end());
    EXPECT_EQ(as_of_15.nodes[0].degree, 1u);
    EXPECT_EQ(as_of_15.nodes[2].degree, 0u);

    // T = 25: both edges present.
    Snapshot as_of_25 = bare_snapshot();
    const std::size_t i25 = timeline.index_at(25);
    ASSERT_EQ(i25, std::size_t{2});
    for (std::size_t i = 0; i < i25; ++i) {
        apeiron::viz::apply_graph_event(as_of_25, timeline.events()[i]);
    }
    EXPECT_EQ(as_of_25.edges.size(), 2u);
    EXPECT_EQ(as_of_25.nodes[0].degree, 1u);
    EXPECT_EQ(as_of_25.nodes[3].degree, 1u);

    // T = 30 (the last instant): the removal is in the prefix too.
    Snapshot as_of_30 = bare_snapshot();
    const std::size_t i30 = timeline.index_at(30);
    ASSERT_EQ(i30, std::size_t{3});
    for (std::size_t i = 0; i < i30; ++i) {
        apeiron::viz::apply_graph_event(as_of_30, timeline.events()[i]);
    }
    EXPECT_EQ(as_of_30.edges.size(), 1u);
    EXPECT_TRUE(find_edge(as_of_30, 2, 3) != as_of_30.edges.end());
    EXPECT_FALSE(find_edge(as_of_30, 0, 1) != as_of_30.edges.end());
    EXPECT_EQ(as_of_30.nodes[0].degree, 0u);
    EXPECT_EQ(as_of_30.nodes[1].degree, 0u);
    EXPECT_EQ(as_of_30.nodes[2].degree, 1u);
}

// ---- the playhead ------------------------------------------------------------

TEST(ReplayPlayhead, AdvanceMovesHeadAndStopsAtEnd)
{
    const ReplayTimeline timeline = timeline_of({
        ev(EventType::EdgeAdded, 0, 0, 1, 0.5f),
        ev(EventType::EdgeAdded, 2'000'000, 1, 2, 0.5f),
    });

    // Paused: no motion, whatever dt says.
    ReplayPanelState paused;
    paused.t_normalized = 0.25f;
    ReplayPanel::advance(paused, timeline, 10.0f);
    EXPECT_FLOAT_EQ(paused.t_normalized, 0.25f);
    EXPECT_FALSE(paused.playing);

    // Playing: 0.5s of real time at 2x crosses 1e6 engine us = half the
    // 2e6 span.
    ReplayPanelState playing;
    playing.playing = true;
    playing.speed = 2.0f;
    ReplayPanel::advance(playing, timeline, 0.5f);
    EXPECT_FLOAT_EQ(playing.t_normalized, 0.5f);
    EXPECT_TRUE(playing.playing);  // mid-movie: still going

    // Reaching the final frame stops the movie (playing -> false) and
    // clamps the head at 1.
    ReplayPanelState ending;
    ending.playing = true;
    ending.speed = 120.0f;
    ending.t_normalized = 0.9f;
    ReplayPanel::advance(ending, timeline, 60.0f);
    EXPECT_FLOAT_EQ(ending.t_normalized, 1.0f);
    EXPECT_FALSE(ending.playing);

    // A degenerate span has no length to cross: the head stays and the
    // toggle keeps the user's own value.
    const ReplayTimeline single = timeline_of({
        ev(EventType::EdgeAdded, 77, 0, 1, 0.5f),
    });
    ReplayPanelState stuck;
    stuck.playing = true;
    stuck.t_normalized = 0.0f;
    ReplayPanel::advance(stuck, single, 1.0f);
    EXPECT_FLOAT_EQ(stuck.t_normalized, 0.0f);
    EXPECT_TRUE(stuck.playing);

    // A negative speed is not a rewind (the scrub slider is); its
    // contribution clamps at 0.
    ReplayPanelState rewind;
    rewind.playing = true;
    rewind.speed = -8.0f;
    rewind.t_normalized = 0.5f;
    ReplayPanel::advance(rewind, timeline, 1.0f);
    EXPECT_FLOAT_EQ(rewind.t_normalized, 0.5f);
    EXPECT_TRUE(rewind.playing);
}

// ---------------------------------------------------------------------------
// Backward playback (spec v1.1 replay contract item 4): rewind the live
// state to the window start; steps without an earlier value are counted.
// ---------------------------------------------------------------------------

TEST(ReplayRewind, EdgeHistoryRewindsExactly)
{
    const Snapshot start = bare_snapshot();
    const std::vector<GraphEvent> events = {
        ev(EventType::EdgeAdded, 10, 0, 1, 0.5f, 2),
        ev(EventType::EdgeAdded, 20, 1, 2, 0.7f, 2),
        ev(EventType::EdgeRemoved, 30, 1, 2, 0.0f, 2),
        ev(EventType::EdgeAdded, 40, 0, 1, 0.8f, 3),  // an update of (0,1)
        ev(EventType::PhysarumSolveCompleted, 50, 0, 0, 0.0f),
    };
    Snapshot live = start;
    for (const auto& e : events) apeiron::viz::apply_graph_event(live, e);
    ASSERT_EQ(live.edges.size(), 1u);
    EXPECT_FLOAT_EQ(live.edges[0].weight, 0.8f);

    const auto rewound = apeiron::viz::rewind_to_window_start(live, events);
    EXPECT_EQ(rewound.inferred, 0u);
    EXPECT_EQ(image_of(rewound.start), image_of(start));

    // Scrubbing back to the middle: start + the first two events.
    Snapshot mid = rewound.start;
    apeiron::viz::apply_graph_event(mid, events[0]);
    apeiron::viz::apply_graph_event(mid, events[1]);
    EXPECT_EQ(mid.edges.size(), 2u);
    EXPECT_EQ(mid.nodes[1].degree, 2u);
    EXPECT_FLOAT_EQ(find_edge(mid, 0, 1)->weight, 0.5f);
}

TEST(ReplayRewind, UnknownEarlierValuesAreCountedNotInvented)
{
    Snapshot live = base_snapshot();  // edge (0,1), node 2 score 0.2
    const std::vector<GraphEvent> events = {
        ev(EventType::EdgeRemoved, 10, 2, 3, 0.0f, 1),     // no earlier add
        ev(EventType::NodeScoreUpdated, 20, 2, 0, 0.9f),  // no earlier score
        ev(EventType::NodeScoreUpdated, 30, 2, 0, 0.2f),  // previous: 0.9
        ev(EventType::CommunityChanged, 40, 3, 0, 1.0f),  // no earlier label
    };
    const auto rewound = apeiron::viz::rewind_to_window_start(live, events);
    EXPECT_EQ(rewound.inferred, 3u);
    // The removed edge is back with an unknown (zero) weight.
    const auto restored = find_edge(rewound.start, 2, 3);
    ASSERT_NE(restored, rewound.start.edges.end());
    EXPECT_FLOAT_EQ(restored->weight, 0.0f);
    // Node 2's score before #30 is 0.9; before #20 it is unknown, so the
    // rewind stops at 0.9 rather than inventing a value.
    EXPECT_FLOAT_EQ(rewound.start.nodes[2].sheaf_score, 0.9f);
    EXPECT_EQ(rewound.start.nodes[3].community, 3u);  // live label kept
    EXPECT_EQ(rewound.start.edges.size(), 2u);
}
