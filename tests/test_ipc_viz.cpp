// tests/test_ipc_viz.cpp
// ============================================================================
// Apeiron — viz-side IPC client tests (Tier-3, viz spec §6.4, phase 9c)
// ============================================================================
//
// Coverage required by the 9c plan:
//   - apply_snapshot: wholesale replace (old contents fully gone).
//   - apply_edge_delta: an Add inserts and bumps BOTH endpoint degrees,
//     a duplicate Add updates instead of re-inserting, an Update
//     rewrites in place, a Remove erases and drops both degrees (clamped
//     at 0), corrupt endpoint ids are ignored whole.
//   - apply_node_delta / apply_layout_update: in-range upsert, corrupt
//     ids skipped without blocking the rest.
//   - append_event_batch: the replay log grows and keeps the WIRE
//     timestamps (the engine's timeline, for the phase-10 replay).
//   - The 1-frame guarantee, model side: one applied Add makes the edge
//     row and both degree counters visible in the snapshot immediately —
//     no settling step exists between apply and render.
//   - IpcClient round-trips against a real UnixSocketServer standing in
//     for the engine (single-threaded: the server side drives the
//     framing layer directly): CommandRequest -> CommandResult echo,
//     Heartbeat -> FullSnapshot, one poll() draining a mixed burst,
//     the poisoned-stream drop, and a clean disconnect/reconnect.
//   - §6.4 step 4 auto-reconnect (wave-11): poll() alone picks up a
//     restarted engine re-listening on the SAME path (within one
//     kAutoReconnectIntervalMs) and applies its fresh FullSnapshot;
//     a late-appearing engine is picked up the same way; and
//     set_auto_reconnect(false) restores manual-only reconnect.
//   - wave 13 (§5.5): a FullSnapshot's embedded event history
//     REPLACES the replay log (the engine's timeline is ground
//     truth), a later EventBatch appends on top of the preloaded
//     history, and an empty-image snapshot clears it.
//
// ============================================================================

#include "apeiron/ipc/Connection.hpp"
#include "apeiron/ipc/IpcClient.hpp"
#include "apeiron/ipc/Protocol.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <span>
#include <string>
#include <thread>
#include <unistd.h>
#include <vector>

namespace {

using apeiron::ipc::CommandResult;
using apeiron::ipc::EdgeDelta;
using apeiron::ipc::EdgeDeltaKind;
using apeiron::ipc::IpcClient;
using apeiron::ipc::IncomingFrame;
using apeiron::ipc::LayoutUpdate;
using apeiron::ipc::MessageType;
using apeiron::ipc::NodeDelta;
using apeiron::ipc::UnixSocketServer;
using Snapshot = apeiron::core::GraphSnapshot;

/// A unique, collision-free socket path per test process/run.
[[nodiscard]] std::string unique_socket_path()
{
    static std::atomic<int> counter{0};
    const int n = counter.fetch_add(1);
    return "/tmp/aprn-ipc-viz-test-" + std::to_string(::getpid()) + "-" +
           std::to_string(n) + ".sock";
}

/// Four nodes (id == index), one edge (0,1) with matching degrees
/// (1,1,0,0) — the honest starting state every delta test reasons from.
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

/// A second, unrelated snapshot — the engine's ground truth.
[[nodiscard]] Snapshot engine_snapshot()
{
    Snapshot snap;
    snap.arena_path = "engine.aprn";
    snap.embed_dim = 8;
    snap.timestamp = 777;
    Snapshot::Node a{};
    a.id = 0;
    a.community = 5;
    a.sheaf_score = 0.75f;
    a.pos_x = -1.0f;
    a.pos_y = -2.0f;
    a.degree = 2;
    a.label = "engine alpha";
    Snapshot::Node b{};
    b.id = 1;
    b.community = 6;
    b.sheaf_score = 0.25f;
    b.pos_x = 3.0f;
    b.pos_y = 4.0f;
    b.degree = 2;
    b.label = "engine beta";
    snap.nodes = {a, b};
    snap.edges = {Snapshot::Edge{0, 1, 0.9f, 1.5f, 0.25f, 2},
                 Snapshot::Edge{1, 0, 0.9f, 1.5f, 0.25f, 2}};
    return snap;
}

[[nodiscard]] apeiron::core::GraphEvent wire_event(apeiron::core::EventType type,
                                                std::uint64_t ts)
{
    apeiron::core::GraphEvent ev{};
    ev.type = type;
    ev.timestamp = ts;
    ev.source = 11;
    ev.target = 22;
    ev.value = 0.75f;
    ev.edge_type = 2;
    return ev;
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

} // namespace

// ---- Pure apply helpers -------------------------------------------------------

TEST(IpcApply, SnapshotReplacesWholesale)
{
    Snapshot snap = base_snapshot();
    const Snapshot full = engine_snapshot();

    apeiron::ipc::apply_snapshot(snap, full);
    EXPECT_EQ(snap.arena_path, "engine.aprn");
    EXPECT_EQ(snap.embed_dim, 8u);
    EXPECT_EQ(snap.timestamp, 777u);
    // The old four-node contents are fully gone, not merged.
    ASSERT_EQ(snap.nodes.size(), 2u);
    EXPECT_EQ(snap.nodes[0].label, "engine alpha");
    EXPECT_EQ(snap.nodes[0].community, 5u);
    EXPECT_FLOAT_EQ(snap.nodes[0].sheaf_score, 0.75f);
    ASSERT_EQ(snap.edges.size(), 2u);
    EXPECT_FLOAT_EQ(snap.edges[0].weight, 0.9f);
}

TEST(IpcApply, EdgeDeltaAddInsertsAndBumpsBothDegrees)
{
    Snapshot snap = base_snapshot();
    // EdgeDelta aggregate order: kind, source, target, weight, length,
    // conductivity, edge_type.
    apeiron::ipc::apply_edge_delta(
        snap, EdgeDelta{EdgeDeltaKind::Add, 2, 3, 0.5f, 1.0f, 0.25f, 2});

    ASSERT_EQ(snap.edges.size(), 2u);
    const auto it = find_edge(snap, 2, 3);
    ASSERT_TRUE(it != snap.edges.end());
    EXPECT_FLOAT_EQ(it->weight, 0.5f);
    EXPECT_FLOAT_EQ(it->length, 1.0f);
    EXPECT_FLOAT_EQ(it->conductivity, 0.25f);
    EXPECT_EQ(it->type, 2u);
    // Both endpoint degrees moved; untouched nodes did not.
    EXPECT_EQ(snap.nodes[2].degree, 1u);
    EXPECT_EQ(snap.nodes[3].degree, 1u);
    EXPECT_EQ(snap.nodes[0].degree, 1u);
    EXPECT_EQ(snap.nodes[1].degree, 1u);
}

TEST(IpcApply, EdgeDeltaDuplicateAddUpdatesInsteadOfInserting)
{
    Snapshot snap = base_snapshot();
    // (0,1) already exists: the broadcast updates the row in place —
    // no second edge, no degree drift (kind is advisory; absence decides).
    apeiron::ipc::apply_edge_delta(
        snap, EdgeDelta{EdgeDeltaKind::Add, 0, 1, 9.0f, 8.0f, 7.0f, 1});

    EXPECT_EQ(snap.edges.size(), 1u);
    const auto it = find_edge(snap, 0, 1);
    ASSERT_TRUE(it != snap.edges.end());
    EXPECT_FLOAT_EQ(it->weight, 9.0f);
    EXPECT_FLOAT_EQ(it->length, 8.0f);
    EXPECT_FLOAT_EQ(it->conductivity, 7.0f);
    EXPECT_EQ(it->type, 1u);
    EXPECT_EQ(snap.nodes[0].degree, 1u);
    EXPECT_EQ(snap.nodes[1].degree, 1u);
}

TEST(IpcApply, EdgeDeltaUpdateRewritesInPlace)
{
    Snapshot snap = base_snapshot();
    apeiron::ipc::apply_edge_delta(
        snap, EdgeDelta{EdgeDeltaKind::Update, 0, 1, 4.0f, 5.0f, 6.0f, 3});

    EXPECT_EQ(snap.edges.size(), 1u);
    const auto it = find_edge(snap, 0, 1);
    ASSERT_TRUE(it != snap.edges.end());
    EXPECT_FLOAT_EQ(it->weight, 4.0f);
    EXPECT_FLOAT_EQ(it->length, 5.0f);
    EXPECT_FLOAT_EQ(it->conductivity, 6.0f);
    EXPECT_EQ(it->type, 3u);
    EXPECT_EQ(snap.nodes[0].degree, 1u);

    // An Update for a pair that is not there never inserts.
    apeiron::ipc::apply_edge_delta(
        snap, EdgeDelta{EdgeDeltaKind::Update, 2, 3, 1.0f, 1.0f, 1.0f, 0});
    EXPECT_EQ(snap.edges.size(), 1u);
}

TEST(IpcApply, EdgeDeltaRemoveErasesAndDropsDegrees)
{
    Snapshot snap = base_snapshot();
    apeiron::ipc::apply_edge_delta(
        snap, EdgeDelta{EdgeDeltaKind::Remove, 0, 1, 0.0f, 0.0f, 0.0f, 0});

    EXPECT_TRUE(snap.edges.empty());
    EXPECT_EQ(snap.nodes[0].degree, 0u);
    EXPECT_EQ(snap.nodes[1].degree, 0u);

    // Removing an absent pair is a no-op — the counters never wrap.
    apeiron::ipc::apply_edge_delta(
        snap, EdgeDelta{EdgeDeltaKind::Remove, 0, 1, 0.0f, 0.0f, 0.0f, 0});
    EXPECT_TRUE(snap.edges.empty());
    EXPECT_EQ(snap.nodes[0].degree, 0u);
}

TEST(IpcApply, EdgeDeltaCorruptEndpointsIgnoredWhole)
{
    Snapshot snap = base_snapshot();
    const auto before_edges = snap.edges;
    const auto before_degrees = std::vector<uint32_t>{
        snap.nodes[0].degree, snap.nodes[1].degree, snap.nodes[2].degree,
        snap.nodes[3].degree};

    apeiron::ipc::apply_edge_delta(
        snap, EdgeDelta{EdgeDeltaKind::Add, 0, 99, 1.0f, 1.0f, 1.0f, 0});
    apeiron::ipc::apply_edge_delta(
        snap, EdgeDelta{EdgeDeltaKind::Add, 99, 1, 1.0f, 1.0f, 1.0f, 0});
    apeiron::ipc::apply_edge_delta(
        snap, EdgeDelta{EdgeDeltaKind::Remove, 99, 0, 0.0f, 0.0f, 0.0f, 0});
    apeiron::ipc::apply_edge_delta(
        snap, EdgeDelta{EdgeDeltaKind::Update, 1, 99, 1.0f, 1.0f, 1.0f, 0});

    EXPECT_EQ(snap.edges.size(), before_edges.size());
    EXPECT_TRUE(std::memcmp(snap.edges.data(), before_edges.data(),
                           snap.edges.size() * sizeof(Snapshot::Edge)) == 0);
    for (uint32_t i = 0; i < 4; ++i) {
        EXPECT_EQ(snap.nodes[i].degree, before_degrees[i]);
    }
}

TEST(IpcApply, EdgeDeltaDegreeClampsAtZero)
{
    // A hand-built inconsistent state (an edge whose endpoint claims
    // degree 0): the erase still removes the row but the counter
    // clamps at 0 instead of wrapping past it.
    Snapshot snap = base_snapshot();
    snap.nodes[0].degree = 0;

    apeiron::ipc::apply_edge_delta(
        snap, EdgeDelta{EdgeDeltaKind::Remove, 0, 1, 0.0f, 0.0f, 0.0f, 0});
    EXPECT_TRUE(snap.edges.empty());
    EXPECT_EQ(snap.nodes[0].degree, 0u);  // clamped, never wrapped
    EXPECT_EQ(snap.nodes[1].degree, 0u);
}

TEST(IpcApply, NodeDeltaUpdatesScoreAndCommunity)
{
    Snapshot snap = base_snapshot();
    apeiron::ipc::apply_node_delta(snap, NodeDelta{2, 7, 0.9f});

    EXPECT_EQ(snap.nodes[2].community, 7u);
    EXPECT_FLOAT_EQ(snap.nodes[2].sheaf_score, 0.9f);
    // Only the two score fields move.
    EXPECT_EQ(snap.nodes[2].label, "node 2");
    EXPECT_EQ(snap.nodes[2].degree, 0u);
    EXPECT_EQ(snap.nodes[0].community, 0u);

    // Out-of-range id: ignored, never inventing a node.
    apeiron::ipc::apply_node_delta(snap, NodeDelta{99, 1, 0.5f});
    EXPECT_EQ(snap.nodes.size(), 4u);
    EXPECT_EQ(snap.nodes[0].community, 0u);
}

TEST(IpcApply, LayoutUpdateUpsertsInRangeOnly)
{
    Snapshot snap = base_snapshot();
    LayoutUpdate update;
    update.positions = {{0, -5.0f, -6.0f}, {99, 1.0f, 1.0f}, {3, 30.0f, 60.0f}};
    apeiron::ipc::apply_layout_update(snap, update);

    EXPECT_FLOAT_EQ(snap.nodes[0].pos_x, -5.0f);
    EXPECT_FLOAT_EQ(snap.nodes[0].pos_y, -6.0f);
    EXPECT_FLOAT_EQ(snap.nodes[3].pos_x, 30.0f);
    EXPECT_FLOAT_EQ(snap.nodes[3].pos_y, 60.0f);
    // The corrupt id was skipped; untouched nodes kept their positions.
    EXPECT_FLOAT_EQ(snap.nodes[1].pos_x, 10.0f);
    EXPECT_FLOAT_EQ(snap.nodes[2].pos_y, 40.0f);
}

TEST(IpcApply, EventBatchGrowsLogWithWireTimestamps)
{
    apeiron::core::EventLog replay;
    std::vector<apeiron::core::GraphEvent> batch = {
        wire_event(apeiron::core::EventType::EdgeAdded, 100),
        wire_event(apeiron::core::EventType::NodeScoreUpdated, 200),
        wire_event(apeiron::core::EventType::ConsistencyComputed, 300),
    };

    apeiron::ipc::append_event_batch(replay, batch);
    ASSERT_EQ(replay.events().size(), 3u);
    for (std::size_t i = 0; i < batch.size(); ++i) {
        EXPECT_EQ(replay.events()[i].type, batch[i].type);
        // The engine's timeline is preserved, not restamped at drain time.
        EXPECT_EQ(replay.events()[i].timestamp, batch[i].timestamp);
        EXPECT_EQ(replay.events()[i].source, batch[i].source);
        EXPECT_FLOAT_EQ(replay.events()[i].value, batch[i].value);
    }

    apeiron::ipc::append_event_batch(replay, batch);
    EXPECT_EQ(replay.events().size(), 6u);  // append-only: it grows
}

TEST(IpcApply, EdgeAddVisibleWithinOneFrame)
{
    // §6.4 success criterion at model level: the drain of one render
    // frame is exactly one apply call — right after it, with no further
    // processing, the edge row and both degree counters are visible to
    // the canvas's snapshot read. There is no settling step between
    // apply and render, so "within 1 frame" holds by construction.
    Snapshot snap = base_snapshot();
    apeiron::ipc::apply_edge_delta(
        snap, EdgeDelta{EdgeDeltaKind::Add, 1, 2, 0.75f, 1.25f, 0.5f, 2});

    EXPECT_TRUE(find_edge(snap, 1, 2) != snap.edges.end());
    EXPECT_EQ(snap.nodes[1].degree, 2u);
    EXPECT_EQ(snap.nodes[2].degree, 1u);
}

// ---- IpcClient over a real socket pair ----------------------------------------

TEST(IpcClient, ConnectFailsWithoutEngineAndPollIsSafe)
{
    const std::string path = unique_socket_path();  // nobody listens here
    IpcClient client(path);
    EXPECT_FALSE(client.connect());
    EXPECT_FALSE(client.is_connected());

    // A dead client must be a quiet no-op, never a crash or a stall.
    Snapshot snap = base_snapshot();
    apeiron::core::EventLog replay;
    client.poll(10, snap, replay, {});
    EXPECT_EQ(snap.nodes.size(), 4u);
    EXPECT_EQ(snap.edges.size(), 1u);
    EXPECT_EQ(replay.events().size(), 0u);
    EXPECT_FALSE(client.send_command(1, "HELP"));
    EXPECT_FALSE(client.send_heartbeat());
}

TEST(IpcClient, CommandRequestEchoesAsCommandResult)
{
    const std::string path = unique_socket_path();
    UnixSocketServer server(path);
    IpcClient client(path);
    ASSERT_TRUE(client.connect());

    auto engine = server.accept_connection(2000);
    ASSERT_TRUE(engine != nullptr);

    // Viz -> engine: one command.
    ASSERT_TRUE(client.send_command(7, "PREDICT node:1"));
    std::vector<std::byte> server_buffer;
    IncomingFrame frame{};
    ASSERT_TRUE(apeiron::ipc::receive_frame(*engine, server_buffer, 2000,
                                            frame,
                                            apeiron::ipc::kMaxIpcPayloadBytes));
    EXPECT_EQ(frame.type, MessageType::CommandRequest);
    const auto request = apeiron::ipc::decode_command_request(frame.payload);
    ASSERT_TRUE(request.has_value());
    EXPECT_EQ(request->id, 7u);
    EXPECT_EQ(request->cql, "PREDICT node:1");

    // Engine -> viz: the result; one frame's drain delivers it to the sink.
    ASSERT_TRUE(apeiron::ipc::send_frame(
        *engine,
        apeiron::ipc::encode_command_result(CommandResult{7, true, "3 links"})));

    std::vector<CommandResult> results;
    Snapshot snap = base_snapshot();
    apeiron::core::EventLog replay;
    client.poll(500, snap, replay,
               [&results](const CommandResult& r) { results.push_back(r); });
    ASSERT_EQ(results.size(), 1u);
    EXPECT_EQ(results[0].id, 7u);
    EXPECT_TRUE(results[0].ok);
    EXPECT_EQ(results[0].message, "3 links");
    EXPECT_TRUE(client.is_connected());  // the exchange kept the link
}

TEST(IpcClient, HeartbeatAnswersWithFullSnapshot)
{
    const std::string path = unique_socket_path();
    UnixSocketServer server(path);
    IpcClient client(path);
    ASSERT_TRUE(client.connect());
    auto engine = server.accept_connection(2000);
    ASSERT_TRUE(engine != nullptr);

    // §6.4 step 2: the opening Heartbeat; the engine answers with the
    // FullSnapshot the drain then applies wholesale.
    ASSERT_TRUE(client.send_heartbeat());
    std::vector<std::byte> server_buffer;
    IncomingFrame frame{};
    ASSERT_TRUE(apeiron::ipc::receive_frame(*engine, server_buffer, 2000,
                                            frame,
                                            apeiron::ipc::kMaxIpcPayloadBytes));
    EXPECT_EQ(frame.type, MessageType::Heartbeat);

    ASSERT_TRUE(apeiron::ipc::send_frame(
        *engine, apeiron::ipc::encode_full_snapshot(engine_snapshot())));

    Snapshot snap = base_snapshot();
    apeiron::core::EventLog replay;
    client.poll(500, snap, replay, {});
    EXPECT_EQ(snap.arena_path, "engine.aprn");
    ASSERT_EQ(snap.nodes.size(), 2u);
    ASSERT_EQ(snap.edges.size(), 2u);
    EXPECT_EQ(snap.nodes[1].label, "engine beta");
}

TEST(IpcClient, FullSnapshotPreloadsReplayThenBatchAppends)
{
    // Wave 13 (§5.5): the three states a live viz cycles through — the
    // snapshot's embedded history REPLACES the replay log (whatever
    // junk it held; the engine's timeline is ground truth), a later
    // EventBatch appends on top of the preloaded history, and a
    // snapshot without an image clears the timeline.
    const std::string path = unique_socket_path();
    UnixSocketServer server(path);
    IpcClient client(path);
    ASSERT_TRUE(client.connect());
    auto engine = server.accept_connection(2000);
    ASSERT_TRUE(engine != nullptr);

    // The engine's pre-attach history, embedded exactly the way
    // from_session does it (a staging log writes the image; the
    // record(const GraphEvent&) path keeps the wire timestamps).
    Snapshot snap = engine_snapshot();
    apeiron::core::EventLog history;
    history.record(wire_event(apeiron::core::EventType::EdgeAdded, 10));
    history.record(
        wire_event(apeiron::core::EventType::NodeScoreUpdated, 20));
    history.record(
        wire_event(apeiron::core::EventType::PhysarumSolveCompleted, 30));
    history.write_to(snap.event_log_image);

    ASSERT_TRUE(apeiron::ipc::send_frame(
        *engine, apeiron::ipc::encode_full_snapshot(snap)));
    Snapshot model = base_snapshot();
    apeiron::core::EventLog replay;
    replay.record(apeiron::core::GraphEvent{});  // stale junk: replaced
    client.poll(500, model, replay, {});
    ASSERT_EQ(model.arena_path, "engine.aprn");  // the snapshot applied
    ASSERT_EQ(replay.events().size(), 3u);       // the history loaded
    EXPECT_EQ(replay.events()[0].timestamp, std::uint64_t{10});
    EXPECT_EQ(replay.events()[1].source, 11u);
    EXPECT_EQ(replay.events()[2].timestamp, std::uint64_t{30});

    // A broadcast EventBatch appends on top of the preloaded history.
    const std::vector<apeiron::core::GraphEvent> batch = {
        wire_event(apeiron::core::EventType::ConsistencyComputed, 100)};
    ASSERT_TRUE(apeiron::ipc::send_frame(
        *engine, apeiron::ipc::encode_event_batch(batch)));
    client.poll(500, model, replay, {});
    ASSERT_EQ(replay.events().size(), 4u);  // replace, then append
    EXPECT_EQ(replay.events()[3].timestamp, std::uint64_t{100});

    // A snapshot without an image is ground truth for "no events": the
    // next replace clears the preloaded timeline (an engine restarted
    // fresh, or a hand-built demo snapshot).
    const Snapshot bare = base_snapshot();  // event_log_image empty
    ASSERT_TRUE(apeiron::ipc::send_frame(
        *engine, apeiron::ipc::encode_full_snapshot(bare)));
    client.poll(500, model, replay, {});
    EXPECT_TRUE(replay.events().empty());
}

TEST(IpcClient, OnePollDrainsABroadcastBurst)
{
    // The client-level 1-frame proof: the engine broadcasts a burst (a
    // CH-added edge among more deltas, a layout pass, an event batch),
    // and ONE poll call — the drain a single render frame performs —
    // lands every effect in the snapshot and the replay log.
    const std::string path = unique_socket_path();
    UnixSocketServer server(path);
    IpcClient client(path);
    ASSERT_TRUE(client.connect());
    auto engine = server.accept_connection(2000);
    ASSERT_TRUE(engine != nullptr);

    ASSERT_TRUE(apeiron::ipc::send_frame(
        *engine, apeiron::ipc::encode_edge_delta(
                       EdgeDelta{EdgeDeltaKind::Add, 0, 3, 0.5f, 1.0f, 0.25f, 2})));
    ASSERT_TRUE(apeiron::ipc::send_frame(
        *engine, apeiron::ipc::encode_edge_delta(
                       EdgeDelta{EdgeDeltaKind::Add, 1, 2, 0.6f, 1.1f, 0.2f, 2})));
    ASSERT_TRUE(apeiron::ipc::send_frame(
        *engine, apeiron::ipc::encode_edge_delta(
                       EdgeDelta{EdgeDeltaKind::Add, 2, 3, 0.7f, 1.2f, 0.1f, 2})));
    ASSERT_TRUE(apeiron::ipc::send_frame(
        *engine, apeiron::ipc::encode_node_delta(NodeDelta{2, 7, 0.9f})));
    LayoutUpdate update;
    update.positions = {{0, -5.0f, -6.0f}, {99, 1.0f, 1.0f}};
    ASSERT_TRUE(apeiron::ipc::send_frame(
        *engine, apeiron::ipc::encode_layout_update(update)));
    std::vector<apeiron::core::GraphEvent> batch = {
        wire_event(apeiron::core::EventType::EdgeAdded, 100),
        wire_event(apeiron::core::EventType::PhysarumSolveCompleted, 200),
        wire_event(apeiron::core::EventType::ConsistencyComputed, 300),
    };
    ASSERT_TRUE(apeiron::ipc::send_frame(
        *engine, apeiron::ipc::encode_event_batch(batch)));

    Snapshot snap = base_snapshot();
    apeiron::core::EventLog replay;
    client.poll(2000, snap, replay, {});

    // The three broadcast edges are visible, with degrees to match.
    ASSERT_EQ(snap.edges.size(), 4u);
    EXPECT_TRUE(find_edge(snap, 0, 3) != snap.edges.end());
    EXPECT_TRUE(find_edge(snap, 1, 2) != snap.edges.end());
    EXPECT_TRUE(find_edge(snap, 2, 3) != snap.edges.end());
    EXPECT_EQ(snap.nodes[0].degree, 2u);
    EXPECT_EQ(snap.nodes[1].degree, 2u);
    EXPECT_EQ(snap.nodes[2].degree, 2u);
    EXPECT_EQ(snap.nodes[3].degree, 2u);
    // The node delta and the in-range layout positions applied; the corrupt
    // layout id did not invent anything.
    EXPECT_EQ(snap.nodes[2].community, 7u);
    EXPECT_FLOAT_EQ(snap.nodes[0].pos_x, -5.0f);
    EXPECT_FLOAT_EQ(snap.nodes[1].pos_x, 10.0f);
    // The batch landed in the phase-10 replay log, wire timestamps kept.
    ASSERT_EQ(replay.events().size(), 3u);
    EXPECT_EQ(replay.events()[0].timestamp, 100u);
    EXPECT_EQ(replay.events()[2].timestamp, 300u);
    EXPECT_TRUE(client.is_connected());
}

TEST(IpcClient, OversizedStreamDropsConnection)
{
    // §6.2: a length prefix declaring more than the ceiling is never
    // consumed, so a poisoned stream would clog every later poll — the
    // client drops the connection instead of re-hitting it each frame.
    const std::string path = unique_socket_path();
    UnixSocketServer server(path);
    IpcClient client(path);
    ASSERT_TRUE(client.connect());
    auto engine = server.accept_connection(2000);
    ASSERT_TRUE(engine != nullptr);

    const std::vector<std::byte> poison = {
        static_cast<std::byte>(0xFF), static_cast<std::byte>(0xFF),
        static_cast<std::byte>(0xFF), static_cast<std::byte>(0x00)};
    ASSERT_TRUE(engine->send(
        std::span<const std::byte>(poison.data(), poison.size())));

    Snapshot snap = base_snapshot();
    apeiron::core::EventLog replay;
    for (int i = 0; i < 5 && client.is_connected(); ++i) {
        client.poll(100, snap, replay, {});
    }
    EXPECT_FALSE(client.is_connected());
    EXPECT_EQ(snap.edges.size(), 1u);  // the snapshot was left alone
    EXPECT_FALSE(client.send_command(1, "HELP"));
}

TEST(IpcClient, DisconnectReconnectClean)
{
    const std::string path = unique_socket_path();
    UnixSocketServer server(path);
    IpcClient client(path);
    ASSERT_TRUE(client.connect());
    auto engine = server.accept_connection(2000);
    ASSERT_TRUE(engine != nullptr);

    client.disconnect();
    EXPECT_FALSE(client.is_connected());

    // The engine side observes the EOF on its next poll.
    EXPECT_TRUE(engine->receive(500).empty());
    EXPECT_FALSE(engine->is_connected());

    // §6.4 step 4: the listener stayed up; the same client object
    // reconnects fresh and the handshake repeats.
    ASSERT_TRUE(client.connect());
    EXPECT_TRUE(client.is_connected());
    auto engine_again = server.accept_connection(2000);
    ASSERT_TRUE(engine_again != nullptr);

    ASSERT_TRUE(client.send_heartbeat());
    std::vector<std::byte> server_buffer;
    IncomingFrame frame{};
    ASSERT_TRUE(apeiron::ipc::receive_frame(*engine_again, server_buffer, 2000,
                                            frame,
                                            apeiron::ipc::kMaxIpcPayloadBytes));
    EXPECT_EQ(frame.type, MessageType::Heartbeat);
}

// ---- Auto-reconnect (§6.4 step 4, wave-11) ---------------------------------

TEST(IpcClient, AutoReconnectsAfterListenerRestart)
{
    // The full §6.4 step 4 loop, viz side: live -> engine killed (poll
    // shows down) -> a poll-driven attempt fails while no engine
    // exists -> engine re-listens on the SAME path -> the plain
    // per-frame poll() cadence reconnects within one interval (the
    // pacing means no retry before the window reopens) and the fresh
    // FullSnapshot lands through the normal apply path — no restart,
    // no manual connect() anywhere.
    const std::string path = unique_socket_path();
    IpcClient client(path);
    {
        UnixSocketServer server(path);
        ASSERT_TRUE(client.connect());
        auto engine = server.accept_connection(2000);
        ASSERT_TRUE(engine != nullptr);
        engine.reset();  // the engine face dies first...
    }                    // ...then the listener (its dtor unlinks)

    Snapshot snap = base_snapshot();
    apeiron::core::EventLog replay;
    client.poll(100, snap, replay, {});  // drains the EOF: down, shown
    EXPECT_FALSE(client.is_connected());
    client.poll(100, snap, replay, {});  // the first auto-attempt
                                         // fires against no engine: fails

    // Engine restart on the same path; keep polling at a frame-ish
    // cadence until the pacer's next due attempt lands the link.
    UnixSocketServer server_again(path);
    const auto reconnected_at = std::chrono::steady_clock::now();
    const auto deadline = reconnected_at + std::chrono::seconds(8);
    while (!client.is_connected() &&
           std::chrono::steady_clock::now() < deadline) {
        client.poll(50, snap, replay, {});
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    ASSERT_TRUE(client.is_connected());
    const auto elapsed_ms =
        std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::steady_clock::now() - reconnected_at)
            .count();
    // Paced: the failed attempt above holds the next one back until the
    // interval window reopens, so the link cannot come back instantly —
    // and it does come back within one interval (plus scheduling
    // slack for the poll loop and the transport's internal retry).
    EXPECT_GE(elapsed_ms, 1000);
    EXPECT_LE(elapsed_ms,
             static_cast<std::int64_t>(
                 apeiron::ipc::kAutoReconnectIntervalMs) +
                 2500);

    // The reconnect attempt sent a Heartbeat; serve it and answer with
    // the fresh FullSnapshot, which the next poll applies wholesale.
    auto engine_again = server_again.accept_connection(2000);
    ASSERT_TRUE(engine_again != nullptr);
    std::vector<std::byte> server_buffer;
    IncomingFrame frame{};
    ASSERT_TRUE(apeiron::ipc::receive_frame(*engine_again, server_buffer,
                                            2000, frame,
                                            apeiron::ipc::kMaxIpcPayloadBytes));
    EXPECT_EQ(frame.type, MessageType::Heartbeat);

    ASSERT_TRUE(apeiron::ipc::send_frame(
        *engine_again, apeiron::ipc::encode_full_snapshot(engine_snapshot())));
    client.poll(500, snap, replay, {});
    EXPECT_EQ(snap.arena_path, "engine.aprn");
    ASSERT_EQ(snap.nodes.size(), 2u);
    EXPECT_EQ(snap.nodes[1].label, "engine beta");
    EXPECT_TRUE(client.is_connected());
}

TEST(IpcClient, AutoReconnectPicksUpLateEngine)
{
    // The other startup half of §6.4 step 4: the engine was never up
    // when the viz started, then appears. The same poll() cadence —
    // with no explicit connect() — brings the link live and the
    // opening snapshot through.
    const std::string path = unique_socket_path();
    IpcClient client(path);
    EXPECT_FALSE(client.connect());  // no engine there yet

    UnixSocketServer server(path);  // the engine comes up
    Snapshot snap = base_snapshot();
    apeiron::core::EventLog replay;
    const auto deadline = std::chrono::steady_clock::now() +
                         std::chrono::seconds(8);
    while (!client.is_connected() &&
           std::chrono::steady_clock::now() < deadline) {
        client.poll(50, snap, replay, {});
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    ASSERT_TRUE(client.is_connected());

    auto engine = server.accept_connection(2000);
    ASSERT_TRUE(engine != nullptr);
    std::vector<std::byte> server_buffer;
    IncomingFrame frame{};
    ASSERT_TRUE(apeiron::ipc::receive_frame(*engine, server_buffer, 2000,
                                            frame,
                                            apeiron::ipc::kMaxIpcPayloadBytes));
    EXPECT_EQ(frame.type, MessageType::Heartbeat);

    ASSERT_TRUE(apeiron::ipc::send_frame(
        *engine, apeiron::ipc::encode_full_snapshot(engine_snapshot())));
    client.poll(500, snap, replay, {});
    EXPECT_EQ(snap.arena_path, "engine.aprn");
    ASSERT_EQ(snap.nodes.size(), 2u);
}

TEST(IpcClient, AutoReconnectCanBeDisabled)
{
    // set_auto_reconnect(false) restores the 9c behavior: a down
    // client stays down across polls — every reconnect belongs to the
    // caller — and the explicit connect() path still works.
    const std::string path = unique_socket_path();
    IpcClient client(path);
    EXPECT_FALSE(client.connect());  // no engine yet
    client.set_auto_reconnect(false);

    UnixSocketServer server(path);  // an engine IS there now
    Snapshot snap = base_snapshot();
    apeiron::core::EventLog replay;
    for (int i = 0; i < 10; ++i) {
        client.poll(10, snap, replay, {});
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    EXPECT_FALSE(client.is_connected());  // polls never retried
    EXPECT_EQ(snap.nodes.size(), 4u);    // quiet no-op, nothing applied

    // The manual path is unaffected.
    ASSERT_TRUE(client.connect());
    auto engine = server.accept_connection(2000);
    ASSERT_TRUE(engine != nullptr);
    ASSERT_TRUE(client.send_heartbeat());
    std::vector<std::byte> server_buffer;
    IncomingFrame frame{};
    ASSERT_TRUE(apeiron::ipc::receive_frame(*engine, server_buffer, 2000,
                                            frame,
                                            apeiron::ipc::kMaxIpcPayloadBytes));
    EXPECT_EQ(frame.type, MessageType::Heartbeat);
}
