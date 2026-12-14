// tests/test_ipc_engine.cpp
// ============================================================================
// Apeiron — engine-side IPC server tests (Tier-3, viz spec §6.4)
// ============================================================================
//
// Coverage required by the 9c plan (deliverable 3): a real IpcServer over a
// real arena session —
//   - connect delivers a FullSnapshot; every Heartbeat is answered
//     with a fresh one (§6.4 steps 1-2); node count matches the session;
//   - the engine's own wiring (event hook → IpcServer::enqueue) fans
//     recorded events out as EdgeDelta/NodeDelta broadcasts followed by
//     one EventBatch (this server's documented flush order), content
//     round-tripping;
//   - wave 13 (§5.5/§6.4): the connect snapshot embeds the session's
//     recorded event history — a viz attaching after the event burst
//     replays it from the first frame — and the Heartbeat rebuild
//     carries the same history;
//   - CommandRequest runs real CQL through a query::Executor over
//     session->executor_context(): valid CQL → ok + id echo + a
//     non-empty message; invalid CQL → ok=false;
//   - two concurrent clients are both served, and the max_clients cap
//     refuses a third without a FullSnapshot, then frees the slot for
//     a reconnect that gets a fresh FullSnapshot (§6.4 step 4);
//   - stop() is clean and idempotent: socket file unlinked, a late
//     enqueue dropped, new connects refused, no hangs.
//
// Every wait is bounded (no unbounded recvs); the headless arrangement
// — this test thread plus the server threads — is the verified
// executor-serialization path documented in IpcServer.hpp.
//
// ============================================================================

#include "apeiron/Apeiron.hpp"

#include "apeiron/ipc/Connection.hpp"
#include "apeiron/ipc/IpcConfig.hpp"
#include "apeiron/ipc/IpcServer.hpp"
#include "apeiron/ipc/Protocol.hpp"

#include "test_helpers.hpp"

#include <gtest/gtest.h>

#include <chrono>
#include <cstddef>
#include <filesystem>
#include <fstream>
#include <memory>
#include <optional>
#include <string>
#include <thread>
#include <utility>
#include <vector>

using namespace apeiron;
using apeiron::test::TempFile;
using apeiron::ipc::IncomingFrame;
using apeiron::ipc::MessageType;
using apeiron::ipc::UnixSocketClient;
using Snapshot = apeiron::core::GraphSnapshot;

namespace {

constexpr uint32_t kDim = 16;
constexpr uint64_t kSeed = 12345;

/// Generous but strictly bounded: covers the connect-snapshot build (a
/// force layout) plus every thread tick, so a regression shows up as a
/// timeout instead of a hang.
constexpr uint32_t kReceiveTimeoutMs = 5000;
constexpr std::size_t kMaxPayloadBytes = 1024 * 1024;

/// Multi-chunk document text (test_arena_session.cpp's shape).
std::string sample_document(int tag)
{
    std::string text = "Document " + std::to_string(tag) + ":\n";
    for (int i = 0; i < 20; ++i) {
        text += "This is sentence number " + std::to_string(i) +
               " in our test document. ";
    }
    return text;
}

} // namespace

class IpcEngineTest : public ::testing::Test {
protected:
    void SetUp() override
    {
        // Real arena + real ingestion, then a live session over it.
        core::ArenaOptions opts;
        opts.path = arena_file_.path();
        opts.size_mb = 8;
        opts.entity_capacity = 1024;
        arena_ = std::make_unique<core::HyperArena>(opts);
        ingest_document(sample_document(1));
        ingest_document(sample_document(2));
        session_ = ArenaSession::open(arena_file_.string());
        ASSERT_TRUE(session_.has_value());
        ASSERT_GT(session_->node_count(), 1u);
        executor_ =
            std::make_unique<query::Executor>(session_->executor_context());

        // Enabled [ipc] config on a temp socket; two client slots are
        // enough for every case below (the cap test exercises exactly
        // two plus one refused). A short heartbeat keeps the server
        // tick snappy.
        cfg_.enabled = true;
        cfg_.socket_path = socket_file_.string();
        cfg_.max_clients = 2;
        cfg_.buffer_size_kb = 1024;
        cfg_.heartbeat_interval_ms = 50;

        server_ = apeiron::ipc::IpcServer::start(cfg_, delegates());
        ASSERT_NE(server_, nullptr);

        // The engine's exact wiring (src/main.cpp): the session log's
        // hook is the single event source.
        session_->event_log().set_event_hook(
            [this](const core::GraphEvent& ev) {
                server_->enqueue(ev, session_->event_log().recorded_total());
            });
    }

    void TearDown() override
    {
        // Mirror the engine's exit discipline: unwire the hook first
        // (its lock proves no hook call is still in flight), stop the
        // server before anything it observes dies.
        if (session_) session_->event_log().set_event_hook(nullptr);
        if (server_) server_->stop();
    }

    /// The host bindings under test: a real snapshot factory and a real
    /// CQL executor over the live session.
    apeiron::ipc::IpcServer::Delegates delegates()
    {
        return {
            [this]() -> Snapshot {
                return Snapshot::from_session(*session_, true, true,
                                               true);
            },
            [this](uint32_t /*id*/,
                   const std::string& cql)
                -> std::pair<bool, std::string> {
                const auto result = executor_->run(cql);
                return {result.success, result.message};
            }};
    }

    void ingest_document(const std::string& text)
    {
        TempFile doc(".txt");
        {
            std::ofstream out(doc.path());
            out << text;
        }

        auto embedder =
            std::make_unique<systems::StubEmbeddingProvider>(kDim, kSeed);
        systems::IngestConfig cfg;
        cfg.chunk.chunk_size = 128;
        cfg.chunk.chunk_overlap = 16;
        cfg.chunk.min_chunk_len = 16;
        cfg.graph_k = 5;

        systems::IngestPipeline pipeline(*arena_, std::move(embedder),
                                        cfg);
        auto result = pipeline.ingest_file(doc.path());
        ASSERT_TRUE(result.has_value()) << result.error();
        arena_->flush();
    }

    /// One bounded receive; call sites ASSERT on it.
    [[nodiscard]] bool receive_one(UnixSocketClient& client,
                                  std::vector<std::byte>& buffer,
                                  IncomingFrame& out)
    {
        return apeiron::ipc::receive_frame(client, buffer,
                                          kReceiveTimeoutMs, out,
                                          kMaxPayloadBytes);
    }

    /// Consumes one FullSnapshot from a just-connected client and checks
    /// it against the session.
    void expect_connect_snapshot(UnixSocketClient& client,
                                 std::vector<std::byte>& buffer)
    {
        IncomingFrame frame{};
        ASSERT_TRUE(receive_one(client, buffer, frame));
        ASSERT_EQ(frame.type, MessageType::FullSnapshot);
        const auto snap = apeiron::ipc::decode_full_snapshot(frame.payload);
        ASSERT_TRUE(snap.has_value());
        EXPECT_EQ(snap->nodes.size(), static_cast<std::size_t>(
                                        session_->node_count()));
        EXPECT_EQ(snap->embed_dim, kDim);
        ASSERT_FALSE(snap->nodes.empty());
        EXPECT_EQ(snap->nodes.front().embedding.size(),
                  static_cast<std::size_t>(kDim));
    }

    TempFile arena_file_;
    TempFile socket_file_{".sock"};
    std::unique_ptr<core::HyperArena> arena_;
    std::optional<ArenaSession> session_;
    std::unique_ptr<query::Executor> executor_;
    apeiron::ipc::IpcConfig cfg_{};
    std::unique_ptr<apeiron::ipc::IpcServer> server_;
};

// ---------------------------------------------------------------------------
// FullSnapshot on connect and on Heartbeat (§6.4 steps 1-2)
// ---------------------------------------------------------------------------

TEST_F(IpcEngineTest, ConnectThenHeartbeatEachDeliverFullSnapshot)
{
    UnixSocketClient client(cfg_.resolved_socket_path());
    std::vector<std::byte> buffer;

    // The connect itself delivers a FullSnapshot...
    expect_connect_snapshot(client, buffer);

    // ...and so does every Heartbeat: a fresh build, not a cached copy.
    ASSERT_TRUE(apeiron::ipc::send_frame(
        client, apeiron::ipc::encode_heartbeat(apeiron::ipc::Heartbeat{})));
    IncomingFrame frame{};
    ASSERT_TRUE(receive_one(client, buffer, frame));
    ASSERT_EQ(frame.type, MessageType::FullSnapshot);
    const auto again = apeiron::ipc::decode_full_snapshot(frame.payload);
    ASSERT_TRUE(again.has_value());
    EXPECT_EQ(again->nodes.size(),
              static_cast<std::size_t>(session_->node_count()));
}

// ---------------------------------------------------------------------------
// Event fan-out through the engine wiring (§6.4 step 3)
// ---------------------------------------------------------------------------

TEST_F(IpcEngineTest, RecordedEventsFanOutAsDeltasThenBatch)
{
    UnixSocketClient client(cfg_.resolved_socket_path());
    std::vector<std::byte> buffer;
    expect_connect_snapshot(client, buffer);

    // This server's documented flush order: per-event deltas first, then
    // one EventBatch with the raw events. Each record's fan-out is
    // fully drained before the next record, so the assertions hold
    // regardless of where the flush tick lands.
    session_->event_log().record(core::EventType::EdgeAdded, 1u, 2u,
                                 0.5f, 2u);
    IncomingFrame frame{};
    ASSERT_TRUE(receive_one(client, buffer, frame));
    ASSERT_EQ(frame.type, MessageType::EdgeDelta);
    const auto edge = apeiron::ipc::decode_edge_delta(frame.payload);
    ASSERT_TRUE(edge.has_value());
    EXPECT_EQ(edge->kind, apeiron::ipc::EdgeDeltaKind::Add);
    EXPECT_EQ(edge->source, 1u);
    EXPECT_EQ(edge->target, 2u);
    EXPECT_FLOAT_EQ(edge->weight, 0.5f);
    EXPECT_EQ(edge->edge_type, 2u);

    ASSERT_TRUE(receive_one(client, buffer, frame));
    ASSERT_EQ(frame.type, MessageType::EventBatch);
    auto batch = apeiron::ipc::decode_event_batch(frame.payload);
    ASSERT_TRUE(batch.has_value());
    ASSERT_EQ(batch->size(), 1u);
    EXPECT_EQ((*batch)[0].type, core::EventType::EdgeAdded);
    EXPECT_EQ((*batch)[0].source, 1u);
    EXPECT_EQ((*batch)[0].target, 2u);
    EXPECT_FLOAT_EQ((*batch)[0].value, 0.5f);
    EXPECT_EQ((*batch)[0].edge_type, 2u);

    // A node-score event maps to a NodeDelta (id = source, score = value).
    // The event carries no community, so the delta carries none (review gap
    // G4): the viewer keeps the node's label.
    session_->event_log().record(core::EventType::NodeScoreUpdated, 3u, 0u,
                                 0.75f, 0u);
    ASSERT_TRUE(receive_one(client, buffer, frame));
    ASSERT_EQ(frame.type, MessageType::NodeDelta);
    const auto node = apeiron::ipc::decode_node_delta(frame.payload);
    ASSERT_TRUE(node.has_value());
    EXPECT_EQ(node->id, 3u);
    EXPECT_FALSE(node->has_community);
    EXPECT_TRUE(node->has_sheaf_score);
    EXPECT_FLOAT_EQ(node->sheaf_score, 0.75f);
    EXPECT_EQ(node->seq, session_->event_log().recorded_total());

    ASSERT_TRUE(receive_one(client, buffer, frame));
    ASSERT_EQ(frame.type, MessageType::EventBatch);
    batch = apeiron::ipc::decode_event_batch(frame.payload);
    ASSERT_TRUE(batch.has_value());
    ASSERT_EQ(batch->size(), 1u);
    EXPECT_EQ((*batch)[0].type, core::EventType::NodeScoreUpdated);
    EXPECT_EQ((*batch)[0].source, 3u);
    EXPECT_FLOAT_EQ((*batch)[0].value, 0.75f);
}

TEST_F(IpcEngineTest, ConsistencyEventIsReplayOnly)
{
    // G4: ConsistencyComputed's source is the flagged-node COUNT, not a
    // node id. It must not become a NodeDelta that overwrites node 5.
    UnixSocketClient client(cfg_.resolved_socket_path());
    std::vector<std::byte> buffer;
    expect_connect_snapshot(client, buffer);

    session_->event_log().record(core::EventType::ConsistencyComputed, 5u, 0u,
                                 0.9f, 0u);
    IncomingFrame frame{};
    ASSERT_TRUE(receive_one(client, buffer, frame));
    ASSERT_EQ(frame.type, MessageType::EventBatch);
    const auto batch = apeiron::ipc::decode_event_batch_frame(frame.payload);
    ASSERT_TRUE(batch.has_value());
    ASSERT_EQ(batch->events.size(), 1u);
    EXPECT_EQ(batch->events[0].type, core::EventType::ConsistencyComputed);
    EXPECT_EQ(batch->first_seq, session_->event_log().recorded_total());
}

// ---------------------------------------------------------------------------
// Wave 13 (§5.5/§6.4): the connect snapshot carries the event history
// ---------------------------------------------------------------------------

TEST_F(IpcEngineTest, ConnectSnapshotCarriesPreConnectHistory)
{
    // The E2E bug at unit scale: the engine's events all happened
    // BEFORE the viz attached (a converged automaton's burst), so only
    // the snapshot's embedded history can populate the replay timeline.
    constexpr int kRecorded = 50;
    core::EventLog& log = session_->event_log();
    for (int i = 0; i < kRecorded; ++i) {
        log.record(core::EventType::EdgeAdded, 1u, 2u, 0.5f, 2u);
    }

    // Settle past one broadcast tick: the pre-connect events fan out to zero
    // clients now, so the later connect delivers them exactly once —
    // through the embedded history, never as a duplicate EventBatch.
    std::this_thread::sleep_for(std::chrono::milliseconds(200));

    UnixSocketClient client(cfg_.resolved_socket_path());
    std::vector<std::byte> buffer;
    IncomingFrame frame{};
    ASSERT_TRUE(receive_one(client, buffer, frame));
    ASSERT_EQ(frame.type, MessageType::FullSnapshot);
    const auto snap = apeiron::ipc::decode_full_snapshot(frame.payload);
    ASSERT_TRUE(snap.has_value());
    ASSERT_FALSE(snap->event_log_image.empty());

    // The client-side replay log (what the viz fills from the snapshot):
    // exactly the recorded history, wire timestamps intact.
    core::EventLog replay;
    replay.read_from(snap->event_log_image);
    ASSERT_EQ(replay.events().size(), static_cast<std::size_t>(kRecorded));
    for (std::size_t i = 0; i < replay.events().size(); ++i) {
        EXPECT_EQ(replay.events()[i].timestamp, log.events()[i].timestamp)
            << "replay event " << i << " is not the recorded one";
        EXPECT_EQ(replay.events()[i].source, 1u);
        EXPECT_EQ(replay.events()[i].edge_type, 2u);
        EXPECT_FLOAT_EQ(replay.events()[i].value, 0.5f);
    }

    // A Heartbeat's rebuilt snapshot carries the same history (§6.4 step
    // 4: a reconnecting viz re-receives it) — the replace on every
    // snapshot stays idempotent.
    ASSERT_TRUE(apeiron::ipc::send_frame(
        client, apeiron::ipc::encode_heartbeat(apeiron::ipc::Heartbeat{})));
    IncomingFrame again{};
    ASSERT_TRUE(receive_one(client, buffer, again));
    ASSERT_EQ(again.type, MessageType::FullSnapshot);
    const auto rebuilt = apeiron::ipc::decode_full_snapshot(again.payload);
    ASSERT_TRUE(rebuilt.has_value());
    EXPECT_EQ(rebuilt->event_log_image, snap->event_log_image);
}

// ---------------------------------------------------------------------------
// CQL command bridge (§6.4: CommandRequest → CommandResult)
// ---------------------------------------------------------------------------

TEST_F(IpcEngineTest, CommandRequestRunsRealCql)
{
    UnixSocketClient client(cfg_.resolved_socket_path());
    std::vector<std::byte> buffer;
    expect_connect_snapshot(client, buffer);

    // Valid CQL through the real executor: ok, id echoed, message set.
    const apeiron::ipc::CommandRequest valid{7u,
                                             "SELECT COUNT(*) FROM nodes"};
    ASSERT_TRUE(apeiron::ipc::send_frame(
        client, apeiron::ipc::encode_command_request(valid)));
    IncomingFrame frame{};
    ASSERT_TRUE(receive_one(client, buffer, frame));
    ASSERT_EQ(frame.type, MessageType::CommandResult);
    const auto ok_result =
        apeiron::ipc::decode_command_result(frame.payload);
    ASSERT_TRUE(ok_result.has_value());
    EXPECT_EQ(ok_result->id, 7u);
    EXPECT_TRUE(ok_result->ok);
    EXPECT_FALSE(ok_result->message.empty());

    // Invalid CQL: ok=false, the id is still echoed, the message carries
    // the parser's error.
    const apeiron::ipc::CommandRequest bogus{8u, "THIS IS NOT CQL"};
    ASSERT_TRUE(apeiron::ipc::send_frame(
        client, apeiron::ipc::encode_command_request(bogus)));
    ASSERT_TRUE(receive_one(client, buffer, frame));
    ASSERT_EQ(frame.type, MessageType::CommandResult);
    const auto bad_result =
        apeiron::ipc::decode_command_result(frame.payload);
    ASSERT_TRUE(bad_result.has_value());
    EXPECT_EQ(bad_result->id, 8u);
    EXPECT_FALSE(bad_result->ok);
    EXPECT_FALSE(bad_result->message.empty());
}

// ---------------------------------------------------------------------------
// Two concurrent clients (§6.4: broadcasts reach every connection)
// ---------------------------------------------------------------------------

TEST_F(IpcEngineTest, TwoClientsBothServed)
{
    UnixSocketClient a(cfg_.resolved_socket_path());
    UnixSocketClient b(cfg_.resolved_socket_path());
    std::vector<std::byte> buffer_a;
    std::vector<std::byte> buffer_b;

    expect_connect_snapshot(a, buffer_a);
    expect_connect_snapshot(b, buffer_b);

    // One recorded event reaches BOTH clients.
    session_->event_log().record(core::EventType::EdgeAdded, 5u, 6u, 0.25f,
                                 1u);
    for (auto* client : {&a, &b}) {
        auto& buffer = client == &a ? buffer_a : buffer_b;
        IncomingFrame frame{};
        ASSERT_TRUE(receive_one(*client, buffer, frame));
        ASSERT_EQ(frame.type, MessageType::EdgeDelta);
        const auto delta = apeiron::ipc::decode_edge_delta(frame.payload);
        ASSERT_TRUE(delta.has_value());
        EXPECT_EQ(delta->kind, apeiron::ipc::EdgeDeltaKind::Add);
        EXPECT_EQ(delta->source, 5u);
        EXPECT_EQ(delta->target, 6u);
        EXPECT_FLOAT_EQ(delta->weight, 0.25f);
        EXPECT_EQ(delta->edge_type, 1u);

        ASSERT_TRUE(receive_one(*client, buffer, frame));
        ASSERT_EQ(frame.type, MessageType::EventBatch);
        const auto batch =
            apeiron::ipc::decode_event_batch(frame.payload);
        ASSERT_TRUE(batch.has_value());
        ASSERT_EQ(batch->size(), 1u);
        EXPECT_EQ((*batch)[0].source, 5u);
    }

    // A Heartbeat from the second client is still answered while the first
    // stays quiet — each connection has its own service thread.
    ASSERT_TRUE(apeiron::ipc::send_frame(
        b, apeiron::ipc::encode_heartbeat(apeiron::ipc::Heartbeat{})));
    IncomingFrame frame{};
    ASSERT_TRUE(receive_one(b, buffer_b, frame));
    ASSERT_EQ(frame.type, MessageType::FullSnapshot);
}

// ---------------------------------------------------------------------------
// max_clients cap: refusal, then slot reuse (§6.4 step 4)
// ---------------------------------------------------------------------------

TEST_F(IpcEngineTest, ThirdConnectionBeyondCapIsRefusedThenSlotFrees)
{
    const std::string path = cfg_.resolved_socket_path();
    UnixSocketClient a(path);
    UnixSocketClient b(path);
    std::vector<std::byte> buffer_a;
    std::vector<std::byte> buffer_b;
    expect_connect_snapshot(a, buffer_a);
    expect_connect_snapshot(b, buffer_b);

    // The documented cap policy: connect() succeeds (the listener's
    // backlog takes it), but the server accepts-then-closes without
    // ever sending a FullSnapshot — the client sees a clean EOF.
    UnixSocketClient c(path);
    std::vector<std::byte> buffer_c;
    IncomingFrame frame{};
    EXPECT_FALSE(apeiron::ipc::receive_frame(c, buffer_c,
                                              kReceiveTimeoutMs, frame,
                                              kMaxPayloadBytes));
    EXPECT_FALSE(c.is_connected());

    // A live slot still works after the refusal (the two registered
    // clients were untouched — each is served through its own
    // descriptor).
    ASSERT_TRUE(apeiron::ipc::send_frame(
        a, apeiron::ipc::encode_heartbeat(apeiron::ipc::Heartbeat{})));
    ASSERT_TRUE(receive_one(a, buffer_a, frame));
    ASSERT_EQ(frame.type, MessageType::FullSnapshot);

    // Free a slot: once the server reaps the dead client, a reconnect
    // gets a fresh FullSnapshot. The reaping takes a tick or two, so
    // retry (bounded) instead of assuming the first attempt wins.
    b.disconnect();
    bool reconnected = false;
    for (int attempt = 0; attempt < 20 && !reconnected; ++attempt) {
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
        try {
            UnixSocketClient fresh(path);
            std::vector<std::byte> buffer;
            IncomingFrame reconnect_frame{};
            if (apeiron::ipc::receive_frame(fresh, buffer,
                                              kReceiveTimeoutMs,
                                              reconnect_frame,
                                              kMaxPayloadBytes) &&
                reconnect_frame.type == MessageType::FullSnapshot) {
                const auto snap =
                    apeiron::ipc::decode_full_snapshot(
                        reconnect_frame.payload);
                EXPECT_TRUE(snap.has_value());
                EXPECT_EQ(snap->nodes.size(),
                          static_cast<std::size_t>(
                              session_->node_count()));
                reconnected = true;
            }
        } catch (const std::exception&) {
            // Refused mid-reaping (the socket briefly still exists but
            // the slot is taken): retry.
        }
    }
    ASSERT_TRUE(reconnected) << "slot never freed for the reconnect";
}

// ---------------------------------------------------------------------------
// stop(): clean, idempotent, socket gone (§6.4 step 4's engine-side half)
// ---------------------------------------------------------------------------

TEST_F(IpcEngineTest, StopIsCleanAndIdempotent)
{
    const std::string path = cfg_.resolved_socket_path();
    UnixSocketClient client(path);
    std::vector<std::byte> buffer;
    expect_connect_snapshot(client, buffer);

    // The engine's exit discipline: unwire first, then stop; the second
    // stop() (also what the destructor does) must be a no-op.
    session_->event_log().set_event_hook(nullptr);
    server_->stop();
    server_->stop();

    EXPECT_FALSE(std::filesystem::exists(path));

    // A recorder that raced the shutdown is dropped, not fatal.
    server_->enqueue(core::GraphEvent{});

    // The listener is gone: new connects fail (the client retries briefly
    // inside its constructor, then throws — bounded).
    EXPECT_THROW((UnixSocketClient{path}), std::runtime_error);
}
