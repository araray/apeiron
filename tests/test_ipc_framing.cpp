// tests/test_ipc_framing.cpp
// ============================================================================
// Apeiron — IPC framing + codec tests (Tier-3, viz spec §6.2 / §6.3)
// ============================================================================
//
// Coverage required by the viz plan (phase 9c groundwork):
//   - Frame round-trip: append/extract, multiple frames in one buffer.
//   - Split feeds: a frame delivered in pieces is stitched from the
//     partial buffer across extract calls.
//   - Oversized guard: a declared length beyond the caller's ceiling
//     is refused without consuming the buffer.
//   - Codec round-trip for EVERY message type, plus rejection of
//     payloads whose leading "type" does not match the decoder.
//   - Socket loopback: real UnixSocketServer <-> UnixSocketClient pair,
//     framed messages both directions, reconnect after disconnect.
//
// ============================================================================

#include "apeiron/ipc/Connection.hpp"
#include "apeiron/ipc/IpcClient.hpp"
#include "apeiron/ipc/Protocol.hpp"

#include <gtest/gtest.h>

#include <atomic>
#include <chrono>
#include <cstring>
#include <string>
#include <thread>
#include <unistd.h>
#include <vector>

namespace {

using apeiron::ipc::CommandRequest;
using apeiron::ipc::CommandResult;
using apeiron::ipc::Connection;
using apeiron::ipc::EdgeDelta;
using apeiron::ipc::EdgeDeltaKind;
using apeiron::ipc::FrameStatus;
using apeiron::ipc::Heartbeat;
using apeiron::ipc::IncomingFrame;
using apeiron::ipc::LayoutRequest;
using apeiron::ipc::LayoutUpdate;
using apeiron::ipc::MessageType;
using apeiron::ipc::NodeDelta;
using apeiron::ipc::SubgraphRequest;
using apeiron::ipc::UnixSocketClient;
using apeiron::ipc::UnixSocketServer;
using Snapshot = apeiron::core::GraphSnapshot;

/// A unique, collision-free socket path per test process/run.
[[nodiscard]] std::string unique_socket_path()
{
    static std::atomic<int> counter{0};
    const int n = counter.fetch_add(1);
    return "/tmp/aprn-ipc-test-" + std::to_string(::getpid()) + "-" +
           std::to_string(n) + ".sock";
}

[[nodiscard]] std::vector<std::byte> byte_string(std::string_view text)
{
    const auto* raw = reinterpret_cast<const std::byte*>(text.data());
    return std::vector<std::byte>(raw, raw + text.size());
}

[[nodiscard]] bool same_bytes(std::span<const std::byte> a,
                            std::span<const std::byte> b)
{
    if (a.size() != b.size()) return false;
    return std::memcmp(a.data(), b.data(), a.size()) == 0;
}

[[nodiscard]] apeiron::core::GraphEvent sample_event(apeiron::core::EventType type,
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

[[nodiscard]] Snapshot sample_snapshot()
{
    Snapshot snap;
    snap.version = 1;
    snap.arena_path = "test.aprn";
    snap.embed_dim = 4;
    snap.timestamp = 12345;
    Snapshot::Node a{};
    a.id = 0;
    a.community = 1;
    a.sheaf_score = 0.25f;
    a.pos_x = 10.0f;
    a.pos_y = 20.0f;
    a.degree = 3;
    a.label = "alpha";
    a.snippet = "the first node";
    a.embedding = {0.1f, -0.2f, 0.3f, -0.4f};
    Snapshot::Node b{};
    b.id = 1;
    b.community = 2;
    b.sheaf_score = 0.5f;
    b.pos_x = 30.0f;
    b.pos_y = 40.0f;
    b.degree = 1;
    b.label = "beta";
    b.snippet = "the second node";
    snap.nodes = {a, b};
    snap.edges = {Snapshot::Edge{0, 1, 0.9f, 1.5f, 0.25f, 2}};
    return snap;
}

} // namespace

// ---- Pure framing ------------------------------------------------------------

TEST(IpcFraming, AppendExtractRoundTrip)
{
    const std::vector<std::byte> first = byte_string("hello frame");
    const std::vector<std::byte> second = byte_string("second frame");

    std::vector<std::byte> wire;
    apeiron::ipc::append_frame(wire, first);
    apeiron::ipc::append_frame(wire, second);
    // 4-byte length prefix per frame.
    EXPECT_EQ(wire.size(), first.size() + 4 + second.size() + 4);

    std::vector<std::byte> out;
    ASSERT_EQ(apeiron::ipc::extract_frame(wire, out, 1024 * 1024),
              FrameStatus::Ok);
    EXPECT_TRUE(same_bytes(out, first));
    ASSERT_EQ(apeiron::ipc::extract_frame(wire, out, 1024 * 1024),
              FrameStatus::Ok);
    EXPECT_TRUE(same_bytes(out, second));
    EXPECT_TRUE(wire.empty());

    // Nothing left: the next extract reports Incomplete, not Ok.
    EXPECT_EQ(apeiron::ipc::extract_frame(wire, out, 1024 * 1024),
              FrameStatus::Incomplete);
}

TEST(IpcFraming, ExtractStitchesSplitFeeds)
{
    const std::vector<std::byte> payload = byte_string("split me");
    std::vector<std::byte> wire;
    apeiron::ipc::append_frame(wire, payload);

    // Feed the first 5 bytes, then the rest, as separate arrivals.
    std::vector<std::byte> buffer(wire.begin(), wire.begin() + 5);
    std::vector<std::byte> out;
    EXPECT_EQ(apeiron::ipc::extract_frame(buffer, out, 1024 * 1024),
              FrameStatus::Incomplete);
    EXPECT_TRUE(out.empty());

    buffer.insert(buffer.end(), wire.begin() + 5, wire.end());
    ASSERT_EQ(apeiron::ipc::extract_frame(buffer, out, 1024 * 1024),
              FrameStatus::Ok);
    EXPECT_TRUE(same_bytes(out, payload));
    EXPECT_TRUE(buffer.empty());
}

TEST(IpcFraming, ExtractRefusesOversizedDeclarations)
{
    // A 32-bit length prefix declaring more than the ceiling: the guard
    // fires and the buffer is left untouched for the caller to act.
    std::vector<std::byte> buffer;
    const auto huge = 0x00FF'FFFFu;
    buffer.push_back(static_cast<std::byte>(huge & 0xFFu));
    buffer.push_back(static_cast<std::byte>((huge >> 8) & 0xFFu));
    buffer.push_back(static_cast<std::byte>((huge >> 16) & 0xFFu));
    buffer.push_back(static_cast<std::byte>((huge >> 24) & 0xFFu));

    const std::size_t ceiling = 64;
    std::vector<std::byte> out;
    ASSERT_EQ(apeiron::ipc::extract_frame(buffer, out, ceiling),
              FrameStatus::Oversized);
    EXPECT_TRUE(out.empty());
    EXPECT_EQ(buffer.size(), 4u);  // untouched
}

TEST(IpcFraming, PeekMessageTypeAll)
{
    EXPECT_EQ(apeiron::ipc::peek_message_type(
                  apeiron::ipc::encode_heartbeat(Heartbeat{})),
              MessageType::Heartbeat);
    EXPECT_EQ(apeiron::ipc::peek_message_type(apeiron::ipc::encode_edge_delta(
                  EdgeDelta{EdgeDeltaKind::Add, 1, 2, 0.5f, 1.0f, 0.1f, 2})),
              MessageType::EdgeDelta);
    EXPECT_EQ(apeiron::ipc::peek_message_type(apeiron::ipc::encode_layout_request(
                  LayoutRequest{})),
              MessageType::LayoutRequest);

    // Not a payload at all, or a map without the leading type key:
    // nullopt, never a crash.
    EXPECT_EQ(apeiron::ipc::peek_message_type({}), std::nullopt);
    EXPECT_EQ(apeiron::ipc::peek_message_type(byte_string("garbage")),
              std::nullopt);
}

// ---- Codec round-trips --------------------------------------------------------

TEST(IpcCodec, FullSnapshotRoundTrip)
{
    const Snapshot snap = sample_snapshot();
    const auto payload = apeiron::ipc::encode_full_snapshot(snap);
    EXPECT_EQ(apeiron::ipc::peek_message_type(payload),
              MessageType::FullSnapshot);

    const auto back = apeiron::ipc::decode_full_snapshot(payload);
    ASSERT_TRUE(back.has_value());
    ASSERT_EQ(back->nodes.size(), 2u);
    EXPECT_EQ(back->version, snap.version);
    EXPECT_EQ(back->arena_path, snap.arena_path);
    EXPECT_EQ(back->embed_dim, snap.embed_dim);
    EXPECT_EQ(back->timestamp, snap.timestamp);
    EXPECT_EQ(back->nodes[0].embedding,
              (std::vector<float>{0.1f, -0.2f, 0.3f, -0.4f}));
    EXPECT_TRUE(back->nodes[1].embedding.empty());
    ASSERT_EQ(back->edges.size(), 1u);
    EXPECT_EQ(back->edges[0].source, 0u);
    EXPECT_EQ(back->edges[0].target, 1u);
    EXPECT_FLOAT_EQ(back->edges[0].weight, 0.9f);
    EXPECT_EQ(back->edges[0].type, 2u);
}

TEST(IpcCodec, EdgeDeltaRoundTripAndTypeMismatch)
{
    const EdgeDelta delta{EdgeDeltaKind::Remove, 5, 9, 0.25f, 1.75f, 0.5f, 2};
    const auto payload = apeiron::ipc::encode_edge_delta(delta);
    const auto back = apeiron::ipc::decode_edge_delta(payload);
    ASSERT_TRUE(back.has_value());
    EXPECT_EQ(back->kind, EdgeDeltaKind::Remove);
    EXPECT_EQ(back->source, 5u);
    EXPECT_EQ(back->target, 9u);
    EXPECT_FLOAT_EQ(back->weight, 0.25f);
    EXPECT_FLOAT_EQ(back->length, 1.75f);
    EXPECT_FLOAT_EQ(back->conductivity, 0.5f);
    EXPECT_EQ(back->edge_type, 2u);

    // A NodeDelta payload fed to decode_edge_delta is rejected — the
    // leading type must match the decoder.
    const auto wrong = apeiron::ipc::decode_edge_delta(
        apeiron::ipc::encode_node_delta(NodeDelta{1, 2, 0.5f}));
    EXPECT_FALSE(wrong.has_value());
}

TEST(IpcCodec, NodeDeltaRoundTrip)
{
    const NodeDelta delta{42, 3, 0.875f};
    const auto back =
        apeiron::ipc::decode_node_delta(apeiron::ipc::encode_node_delta(delta));
    ASSERT_TRUE(back.has_value());
    EXPECT_EQ(back->id, 42u);
    EXPECT_EQ(back->community, 3u);
    EXPECT_FLOAT_EQ(back->sheaf_score, 0.875f);
}

// ---- Event sequence (spec v1.1 ARC-04, wave 20) -------------------------------

TEST(IpcCodec, SnapshotWatermarkRoundTripsAndOldDecoderReadsIt)
{
    const auto payload = apeiron::ipc::encode_full_snapshot(sample_snapshot(), 41);
    const auto frame = apeiron::ipc::decode_snapshot_frame(payload);
    ASSERT_TRUE(frame.has_value());
    EXPECT_EQ(frame->watermark, 41u);
    EXPECT_EQ(frame->snapshot.nodes.size(), 2u);
    // The plain decoder still reads the snapshot; an unsequenced frame has
    // watermark 0.
    EXPECT_TRUE(apeiron::ipc::decode_full_snapshot(payload).has_value());
    const auto plain = apeiron::ipc::decode_snapshot_frame(
        apeiron::ipc::encode_full_snapshot(sample_snapshot()));
    ASSERT_TRUE(plain.has_value());
    EXPECT_EQ(plain->watermark, 0u);
}

TEST(IpcCodec, DeltaSequenceAndNodePresenceRoundTrip)
{
    EdgeDelta edge{EdgeDeltaKind::Add, 1, 2, 0.5f, 1.0f, 1.0f, 0};
    edge.seq = 9;
    const auto e = apeiron::ipc::decode_edge_delta(apeiron::ipc::encode_edge_delta(edge));
    ASSERT_TRUE(e.has_value());
    EXPECT_EQ(e->seq, 9u);

    NodeDelta score_only{};
    score_only.id = 4;
    score_only.sheaf_score = 0.25f;
    score_only.has_community = false;
    score_only.seq = 10;
    const auto n = apeiron::ipc::decode_node_delta(apeiron::ipc::encode_node_delta(score_only));
    ASSERT_TRUE(n.has_value());
    EXPECT_EQ(n->seq, 10u);
    EXPECT_FALSE(n->has_community);
    EXPECT_TRUE(n->has_sheaf_score);
    EXPECT_FLOAT_EQ(n->sheaf_score, 0.25f);

    // Applying it leaves the node's community alone (review gap G4).
    Snapshot snap = sample_snapshot();
    snap.nodes[0].community = 7;
    NodeDelta onto_zero = *n;
    onto_zero.id = 0;
    apeiron::ipc::apply_node_delta(snap, onto_zero);
    EXPECT_EQ(snap.nodes[0].community, 7u);
    EXPECT_FLOAT_EQ(snap.nodes[0].sheaf_score, 0.25f);

    // An unsequenced, fully populated delta (the 9c shape) is unchanged.
    const auto legacy = apeiron::ipc::decode_node_delta(
        apeiron::ipc::encode_node_delta(NodeDelta{1, 2, 0.5f}));
    ASSERT_TRUE(legacy.has_value());
    EXPECT_EQ(legacy->seq, 0u);
    EXPECT_TRUE(legacy->has_community);
    EXPECT_EQ(legacy->community, 2u);
}

TEST(IpcCodec, EventBatchFirstSequenceRoundTrips)
{
    const std::vector<apeiron::core::GraphEvent> events = {
        sample_event(apeiron::core::EventType::EdgeAdded, 1),
        sample_event(apeiron::core::EventType::EdgeRemoved, 2),
    };
    const auto frame = apeiron::ipc::decode_event_batch_frame(
        apeiron::ipc::encode_event_batch(events, 17));
    ASSERT_TRUE(frame.has_value());
    EXPECT_EQ(frame->first_seq, 17u);
    ASSERT_EQ(frame->events.size(), 2u);
    EXPECT_EQ(frame->events[1].type, apeiron::core::EventType::EdgeRemoved);
}

TEST(IpcCodec, LayoutUpdateRoundTrip)
{
    LayoutUpdate update;
    update.positions = {{0, 1.5f, 2.5f}, {1, 3.5f, 4.5f}, {7, -1.0f, -2.0f}};
    const auto back = apeiron::ipc::decode_layout_update(
        apeiron::ipc::encode_layout_update(update));
    ASSERT_TRUE(back.has_value());
    ASSERT_EQ(back->positions.size(), 3u);
    EXPECT_EQ(back->positions[0].id, 0u);
    EXPECT_FLOAT_EQ(back->positions[0].x, 1.5f);
    EXPECT_FLOAT_EQ(back->positions[0].y, 2.5f);
    EXPECT_EQ(back->positions[2].id, 7u);
    EXPECT_FLOAT_EQ(back->positions[2].x, -1.0f);
    EXPECT_FLOAT_EQ(back->positions[2].y, -2.0f);

    // An empty update (re-layout produced nothing) round-trips too.
    const auto empty = apeiron::ipc::decode_layout_update(
        apeiron::ipc::encode_layout_update(LayoutUpdate{}));
    ASSERT_TRUE(empty.has_value());
    EXPECT_TRUE(empty->positions.empty());
}

TEST(IpcCodec, CommandResultAndRequestRoundTrip)
{
    const CommandRequest request{77, "PREDICT node:1"};
    const auto back_request = apeiron::ipc::decode_command_request(
        apeiron::ipc::encode_command_request(request));
    ASSERT_TRUE(back_request.has_value());
    EXPECT_EQ(back_request->id, 77u);
    EXPECT_EQ(back_request->cql, "PREDICT node:1");

    const CommandResult result{77, true, "3 links inserted"};
    const auto back_result = apeiron::ipc::decode_command_result(
        apeiron::ipc::encode_command_result(result));
    ASSERT_TRUE(back_result.has_value());
    EXPECT_EQ(back_result->id, 77u);
    EXPECT_TRUE(back_result->ok);
    EXPECT_EQ(back_result->message, "3 links inserted");

    const CommandResult failure{78, false, "parse error"};
    const auto back_failure = apeiron::ipc::decode_command_result(
        apeiron::ipc::encode_command_result(failure));
    ASSERT_TRUE(back_failure.has_value());
    EXPECT_FALSE(back_failure->ok);
    EXPECT_EQ(back_failure->message, "parse error");
}

TEST(IpcCodec, EventBatchRoundTrip)
{
    std::vector<apeiron::core::GraphEvent> events = {
        sample_event(apeiron::core::EventType::EdgeAdded, 100),
        sample_event(apeiron::core::EventType::NodeScoreUpdated, 200),
        sample_event(apeiron::core::EventType::ConsistencyComputed, 300),
    };
    const auto payload = apeiron::ipc::encode_event_batch(events);
    EXPECT_EQ(apeiron::ipc::peek_message_type(payload),
              MessageType::EventBatch);

    const auto back = apeiron::ipc::decode_event_batch(payload);
    ASSERT_TRUE(back.has_value());
    ASSERT_EQ(back->size(), 3u);
    for (std::size_t i = 0; i < events.size(); ++i) {
        EXPECT_EQ((*back)[i].type, events[i].type);
        EXPECT_EQ((*back)[i].timestamp, events[i].timestamp);
        EXPECT_EQ((*back)[i].source, events[i].source);
        EXPECT_EQ((*back)[i].target, events[i].target);
        EXPECT_FLOAT_EQ((*back)[i].value, events[i].value);
        EXPECT_EQ((*back)[i].edge_type, events[i].edge_type);
    }

    // An empty batch is a valid message (nothing to replay).
    const auto empty = apeiron::ipc::decode_event_batch(
        apeiron::ipc::encode_event_batch({}));
    ASSERT_TRUE(empty.has_value());
    EXPECT_TRUE(empty->empty());
}

TEST(IpcCodec, SimpleRequestsRoundTrip)
{
    const auto layout =
        apeiron::ipc::decode_layout_request(apeiron::ipc::encode_layout_request(
            LayoutRequest{}));
    ASSERT_TRUE(layout.has_value());

    const SubgraphRequest sub{15, 3};
    const auto back_sub = apeiron::ipc::decode_subgraph_request(
        apeiron::ipc::encode_subgraph_request(sub));
    ASSERT_TRUE(back_sub.has_value());
    EXPECT_EQ(back_sub->center, 15u);
    EXPECT_EQ(back_sub->hops, 3u);

    const auto beat = apeiron::ipc::decode_heartbeat(
        apeiron::ipc::encode_heartbeat(Heartbeat{}));
    ASSERT_TRUE(beat.has_value());
}

// ---- Socket loopback ---------------------------------------------------------

TEST(IpcSocket, LoopbackFrameExchangeBothDirections)
{
    const std::string path = unique_socket_path();
    UnixSocketServer server(path);
    ASSERT_TRUE(server.is_listening());

    UnixSocketClient client(path);
    ASSERT_TRUE(client.is_connected());

    auto server_side = server.accept_connection(2000);
    ASSERT_TRUE(server_side != nullptr);
    EXPECT_TRUE(server_side->is_connected());
    // The server's own Connection face addresses the same client.
    EXPECT_TRUE(server.is_connected());

    // Viz -> engine: a command request.
    CommandRequest request{7, "PREDICT node:1"};
    ASSERT_TRUE(apeiron::ipc::send_frame(
        client, apeiron::ipc::encode_command_request(request)));

    std::vector<std::byte> server_buffer;
    IncomingFrame frame{};
    ASSERT_TRUE(apeiron::ipc::receive_frame(*server_side, server_buffer, 2000,
                                            frame, 1024 * 1024));
    EXPECT_EQ(frame.type, MessageType::CommandRequest);
    const auto got_request = apeiron::ipc::decode_command_request(frame.payload);
    ASSERT_TRUE(got_request.has_value());
    EXPECT_EQ(got_request->cql, "PREDICT node:1");

    // Engine -> viz: the result, plus a snapshot through the server's own
    // face (both faces share the socket).
    ASSERT_TRUE(apeiron::ipc::send_frame(
        *server_side,
        apeiron::ipc::encode_command_result(CommandResult{7, true, "ok"})));
    ASSERT_TRUE(apeiron::ipc::send_frame(
        server, apeiron::ipc::encode_full_snapshot(sample_snapshot())));

    std::vector<std::byte> client_buffer;
    ASSERT_TRUE(apeiron::ipc::receive_frame(client, client_buffer, 2000, frame,
                                            1024 * 1024));
    EXPECT_EQ(frame.type, MessageType::CommandResult);
    const auto got_result = apeiron::ipc::decode_command_result(frame.payload);
    ASSERT_TRUE(got_result.has_value());
    EXPECT_TRUE(got_result->ok);

    // Frames arrive in order: the snapshot follows the result.
    ASSERT_TRUE(apeiron::ipc::receive_frame(client, client_buffer, 2000, frame,
                                            1024 * 1024));
    EXPECT_EQ(frame.type, MessageType::FullSnapshot);
    const auto got_snap = apeiron::ipc::decode_full_snapshot(frame.payload);
    ASSERT_TRUE(got_snap.has_value());
    EXPECT_EQ(got_snap->nodes.size(), 2u);
}

TEST(IpcSocket, LoopbackStitchesFramesSplitAcrossSends)
{
    const std::string path = unique_socket_path();
    UnixSocketServer server(path);
    UnixSocketClient client(path);
    auto server_side = server.accept_connection(2000);
    ASSERT_TRUE(server_side != nullptr);

    // Deliver one frame in two deliberate pieces.
    const auto payload = apeiron::ipc::encode_edge_delta(
        EdgeDelta{EdgeDeltaKind::Add, 1, 2, 0.5f, 1.0f, 0.25f, 1});
    std::vector<std::byte> wire;
    apeiron::ipc::append_frame(wire, payload);
    ASSERT_TRUE(server_side->send(
        std::span<const std::byte>(wire.data(), wire.size() / 2)));
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
    ASSERT_TRUE(server_side->send(
        std::span<const std::byte>(wire.data() + wire.size() / 2,
                                   wire.size() - wire.size() / 2)));

    std::vector<std::byte> client_buffer;
    IncomingFrame frame{};
    ASSERT_TRUE(apeiron::ipc::receive_frame(client, client_buffer, 2000, frame,
                                            1024 * 1024));
    EXPECT_EQ(frame.type, MessageType::EdgeDelta);
    const auto delta = apeiron::ipc::decode_edge_delta(frame.payload);
    ASSERT_TRUE(delta.has_value());
    EXPECT_EQ(delta->kind, EdgeDeltaKind::Add);
    EXPECT_EQ(delta->source, 1u);
    EXPECT_EQ(delta->target, 2u);
}

TEST(IpcSocket, DisconnectIsVisibleToThePeer)
{
    const std::string path = unique_socket_path();
    UnixSocketServer server(path);
    UnixSocketClient client(path);
    auto server_side = server.accept_connection(2000);
    ASSERT_TRUE(server_side != nullptr);

    client.disconnect();
    EXPECT_FALSE(client.is_connected());

    // The next poll on the server side sees the EOF and drops its fd.
    EXPECT_TRUE(server_side->receive(500).empty());
    EXPECT_FALSE(server_side->is_connected());

    // The listener stays up: a fresh client reconnects cleanly (§6.4).
    UnixSocketClient again(path);
    auto reconnected = server.accept_connection(2000);
    ASSERT_TRUE(reconnected != nullptr);
    ASSERT_TRUE(apeiron::ipc::send_frame(
        again, apeiron::ipc::encode_heartbeat(Heartbeat{})));
    IncomingFrame frame{};
    std::vector<std::byte> server_buffer;
    ASSERT_TRUE(apeiron::ipc::receive_frame(*reconnected, server_buffer, 2000,
                                            frame, 1024 * 1024));
    EXPECT_EQ(frame.type, MessageType::Heartbeat);
}

TEST(IpcSocket, HeartbeatHandshakeMimicsLifecycle)
{
    // §6.4 steps 2-3 in miniature: viz sends Heartbeat, engine answers
    // with FullSnapshot, then a stream of EdgeDeltas follows.
    const std::string path = unique_socket_path();
    UnixSocketServer server(path);
    UnixSocketClient client(path);
    auto engine_face = server.accept_connection(2000);
    ASSERT_TRUE(engine_face != nullptr);

    ASSERT_TRUE(apeiron::ipc::send_frame(
        client, apeiron::ipc::encode_heartbeat(Heartbeat{})));
    IncomingFrame frame{};
    std::vector<std::byte> server_buffer;
    ASSERT_TRUE(apeiron::ipc::receive_frame(*engine_face, server_buffer, 2000,
                                            frame, 1024 * 1024));
    EXPECT_EQ(frame.type, MessageType::Heartbeat);

    ASSERT_TRUE(apeiron::ipc::send_frame(
        *engine_face, apeiron::ipc::encode_full_snapshot(sample_snapshot())));
    std::vector<std::byte> client_buffer;
    ASSERT_TRUE(apeiron::ipc::receive_frame(client, client_buffer, 2000, frame,
                                            1024 * 1024));
    EXPECT_EQ(frame.type, MessageType::FullSnapshot);

    for (uint32_t i = 0; i < 3; ++i) {
        ASSERT_TRUE(apeiron::ipc::send_frame(
            *engine_face,
            apeiron::ipc::encode_edge_delta(EdgeDelta{
                EdgeDeltaKind::Add, i, i + 1, 0.1f * static_cast<float>(i),
                1.0f, 0.0f, 2})));
    }
    for (uint32_t i = 0; i < 3; ++i) {
        ASSERT_TRUE(apeiron::ipc::receive_frame(client, client_buffer, 2000,
                                              frame, 1024 * 1024));
        EXPECT_EQ(frame.type, MessageType::EdgeDelta);
        const auto delta = apeiron::ipc::decode_edge_delta(frame.payload);
        ASSERT_TRUE(delta.has_value());
        EXPECT_EQ(delta->source, i);
    }
}
