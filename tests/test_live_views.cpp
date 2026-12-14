// tests/test_live_views.cpp
// ============================================================================
// Apeiron — live views (spec v1.1 S1-13a, UX-03, UX-04, EXP-03, T19)
// ============================================================================
//
// T19: "Old file, bounded history, repeated and missing events, restart
// and slow subscriber. No double insertion or unlabeled reconstruction."
// Acceptance: "with a real listener and offline file".
//
//   - LiveSequencer: the spec's worked stream (frame through 104, tail
//     98–104; 104, 105, 107; replacement through 110; late 106), a new
//     stream after a restart, and the UX-03 labels.
//   - IpcClient against a raw socket: repeats dropped, a conflicting
//     repeat and a hole each stop incremental application and ask for a
//     frame (a Heartbeat), and nothing is appended twice.
//   - Files: an old snapshot says its history is unknown; a bounded tail
//     says where it starts; both formats keep the range.
//   - A real IpcServer: a slow subscriber is resynchronized from a fresh
//     frame without blocking the recorder, and a restarted server is a
//     new stream.
// ============================================================================

#include "apeiron/core/EventLog.hpp"
#include "apeiron/core/GraphSnapshot.hpp"
#include "apeiron/ipc/Connection.hpp"
#include "apeiron/ipc/IpcClient.hpp"
#include "apeiron/ipc/IpcConfig.hpp"
#include "apeiron/ipc/IpcServer.hpp"
#include "apeiron/ipc/LiveSequencer.hpp"
#include "apeiron/ipc/Protocol.hpp"

#include "test_helpers.hpp"

#include <gtest/gtest.h>

#include <atomic>
#include <chrono>
#include <cstdint>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#ifndef _WIN32
#include <unistd.h>
#endif

using apeiron::core::EventLog;
using apeiron::core::EventType;
using apeiron::core::GraphEvent;
using apeiron::ipc::LiveSequencer;
using apeiron::ipc::LiveState;
using apeiron::ipc::SeqVerdict;
using Snapshot = apeiron::core::GraphSnapshot;

namespace {

constexpr uint64_t kStream = 0xA11CE5EEDull;

Snapshot frame_snapshot(uint64_t stream, uint64_t first, uint64_t last, bool truncated)
{
    Snapshot snap;
    snap.timestamp = 1'700'000'000;
    for (uint32_t i = 0; i < 4; ++i) {
        Snapshot::Node n{};
        n.id = i;
        snap.nodes.push_back(n);
    }
    snap.stream_id = stream;
    snap.history_known = true;
    snap.history_first_seq = first;
    snap.history_last_seq = last;
    snap.history_truncated = truncated;
    return snap;
}

GraphEvent event_for(uint64_t seq)
{
    GraphEvent ev{};
    ev.type = EventType::NodeScoreUpdated;
    ev.timestamp = seq * 10;
    ev.source = static_cast<uint32_t>(seq % 4);
    ev.value = static_cast<float>(seq);
    return ev;
}

/// A snapshot through `last` whose tail holds events first..last.
Snapshot frame_with_tail(uint64_t stream, uint64_t first, uint64_t last)
{
    Snapshot snap = frame_snapshot(stream, first, last, first > 1);
    EventLog tail;
    for (uint64_t s = first; s <= last; ++s) tail.record(event_for(s));
    tail.write_to(snap.event_log_image);
    return snap;
}

std::vector<GraphEvent> events_for(uint64_t first, uint64_t last)
{
    std::vector<GraphEvent> out;
    for (uint64_t s = first; s <= last; ++s) out.push_back(event_for(s));
    return out;
}

} // namespace

// ---------------------------------------------------------------------------
// The sequencer alone
// ---------------------------------------------------------------------------

TEST(LiveSequencer, WorkedStreamFromTheSpec)
{
    LiveSequencer seq;
    seq.install(frame_snapshot(kStream, 98, 104, true), 104);
    EXPECT_EQ(seq.state(), LiveState::Live);
    EXPECT_EQ(seq.applied_through(), 104u);

    // 104 is a repeat, 105 continues the stream, 107 leaves a hole.
    EXPECT_EQ(seq.batch(kStream, 104, 1).verdict, SeqVerdict::Duplicate);
    const auto next = seq.batch(kStream, 105, 1);
    EXPECT_EQ(next.verdict, SeqVerdict::Apply);
    EXPECT_EQ(next.skip, 0u);
    EXPECT_EQ(seq.applied_through(), 105u);
    EXPECT_EQ(seq.batch(kStream, 107, 1).verdict, SeqVerdict::Gap);
    EXPECT_EQ(seq.state(), LiveState::Resync);
    EXPECT_NE(seq.origin_label().find("missing after #105"), std::string::npos)
        << seq.origin_label();
    EXPECT_FALSE(seq.edits_allowed());
    EXPECT_TRUE(seq.take_resync_request());
    EXPECT_FALSE(seq.take_resync_request());  // asked once

    // Nothing incremental while waiting; the replacement subsumes the gap.
    EXPECT_EQ(seq.delta(kStream, 108), SeqVerdict::Hold);
    seq.install(frame_snapshot(kStream, 98, 110, true), 110);
    EXPECT_EQ(seq.state(), LiveState::Live);
    EXPECT_EQ(seq.batch(kStream, 106, 1).verdict, SeqVerdict::Duplicate);  // late 106
    EXPECT_EQ(seq.delta(kStream, 106), SeqVerdict::Duplicate);
    EXPECT_EQ(seq.delta(kStream, 111), SeqVerdict::Apply);
    EXPECT_EQ(seq.delta(kStream, 111), SeqVerdict::Duplicate);
    EXPECT_EQ(seq.resyncs(), 1u);
}

TEST(LiveSequencer, OverlappingBatchSkipsOnlyTheRepeatedPrefix)
{
    LiveSequencer seq;
    seq.install(frame_snapshot(kStream, 1, 10, false), 10);
    const auto v = seq.batch(kStream, 8, 6);  // 8..13
    EXPECT_EQ(v.verdict, SeqVerdict::Apply);
    EXPECT_EQ(v.skip, 3u);
    EXPECT_EQ(seq.applied_through(), 13u);
    EXPECT_EQ(seq.duplicates_dropped(), 3u);
}

TEST(LiveSequencer, RestartIsANewStream)
{
    LiveSequencer seq;
    seq.install(frame_snapshot(kStream, 1, 50, false), 50);
    // An item from another stream cannot be compared: resync.
    EXPECT_EQ(seq.delta(kStream + 1, 1), SeqVerdict::Gap);
    EXPECT_NE(seq.origin_label().find("engine identity changed"), std::string::npos);
    // The restarted engine's frame resets every comparison: its 1 is new.
    seq.install(frame_snapshot(kStream + 1, 0, 0, false), 0);
    EXPECT_EQ(seq.state(), LiveState::Live);
    EXPECT_EQ(seq.batch(kStream + 1, 1, 1).verdict, SeqVerdict::Apply);
    EXPECT_EQ(seq.applied_through(), 1u);
    // A late item of the old stream is refused, not applied.
    EXPECT_EQ(seq.batch(kStream, 51, 1).verdict, SeqVerdict::Gap);
}

TEST(LiveSequencer, LegacyAndOfflineAreLabeledHonestly)
{
    LiveSequencer legacy;
    Snapshot old;  // no stream, no history: an older engine
    legacy.install(old, 0);
    EXPECT_EQ(legacy.state(), LiveState::Legacy);
    EXPECT_NE(legacy.origin_label().find("legacy ordering"), std::string::npos);
    EXPECT_EQ(legacy.delta(0, 0), SeqVerdict::Apply);
    EXPECT_NE(legacy.history_label(0).find("earlier changes are unknown"), std::string::npos);

    LiveSequencer file;
    file.open_file(frame_snapshot(0, 40, 60, true));
    EXPECT_EQ(file.state(), LiveState::Offline);
    EXPECT_EQ(file.origin_label(), "File snapshot · captured at 2023-11-14 22:13:20 UTC");
    EXPECT_EQ(file.history_label(21), "Showing changes since #40; earlier history was not kept");

    LiveSequencer complete;
    complete.open_file(frame_snapshot(0, 1, 5, false));
    EXPECT_EQ(complete.history_label(5), "Complete history from #1");

    LiveSequencer stale;
    stale.install(frame_snapshot(kStream, 1, 7, false), 7);
    stale.disconnected();
    EXPECT_EQ(stale.state(), LiveState::Stale);
    EXPECT_NE(stale.origin_label().find("Last live frame (through #7)"), std::string::npos);
    EXPECT_FALSE(stale.edits_allowed());
}

// ---------------------------------------------------------------------------
// Files: old, bounded and complete history
// ---------------------------------------------------------------------------

TEST(LiveViewFiles, BoundedHistoryNamesItsLeftBoundaryInBothFormats)
{
    EventLog log;
    for (uint64_t s = 1; s <= 500; ++s) log.record(event_for(s));
    Snapshot snap;
    snap.timestamp = 1'700'000'000;
    const auto range = log.write_recent_to(snap.event_log_image, 8 + 22 * 100);
    EXPECT_EQ(range.first, 401u);
    EXPECT_EQ(range.last, 500u);
    EXPECT_TRUE(range.truncated());
    snap.history_known = true;
    snap.history_first_seq = range.first;
    snap.history_last_seq = range.last;
    snap.history_truncated = range.truncated();
    snap.stream_id = kStream;

    apeiron::test::TempFile mp(".aprn-snap");
    apeiron::test::TempFile js(".aprn-snap.json");
    snap.write_msgpack(mp.path());
    snap.write_json(js.path());
    for (const auto& back : {Snapshot::read_msgpack(mp.path()), Snapshot::read_json(js.path())}) {
        ASSERT_TRUE(back.has_value()) << back.error();
        EXPECT_TRUE(back->history_known);
        EXPECT_EQ(back->history_first_seq, 401u);
        EXPECT_EQ(back->history_last_seq, 500u);
        EXPECT_TRUE(back->history_truncated);
        EXPECT_EQ(back->stream_id, kStream);
        LiveSequencer file;
        file.open_file(*back);
        EXPECT_EQ(file.history_label(100), "Showing changes since #401; earlier history was not kept");
    }

    // After clear() the log keeps its sequence: nothing kept, still truncated.
    log.clear();
    std::vector<std::byte> none;
    const auto empty = log.write_recent_to(none, 1 << 16);
    EXPECT_EQ(empty.first, 0u);
    EXPECT_EQ(empty.recorded, 500u);
    EXPECT_TRUE(empty.truncated());
}

TEST(LiveViewFiles, OldFileSaysItsHistoryIsUnknown)
{
    Snapshot legacy;  // written by an engine before wave 32
    legacy.timestamp = 1'700'000'000;
    apeiron::test::TempFile mp(".aprn-snap");
    legacy.write_msgpack(mp.path());
    const auto back = Snapshot::read_msgpack(mp.path());
    ASSERT_TRUE(back.has_value()) << back.error();
    EXPECT_FALSE(back->history_known);
    EXPECT_EQ(back->stream_id, 0u);
    LiveSequencer file;
    file.open_file(*back);
    // An empty event list from a legacy frame says nothing about the past.
    EXPECT_EQ(file.history_label(0),
              "History not recorded in this source; earlier changes are unknown");
}

#ifndef _WIN32

// ---------------------------------------------------------------------------
// IpcClient against a raw socket: repeats, conflicts and holes
// ---------------------------------------------------------------------------

namespace {

std::string socket_path(const char* tag)
{
    static std::atomic<int> counter{0};
    return "/tmp/aprn-live-" + std::string(tag) + "-" + std::to_string(::getpid()) + "-" +
           std::to_string(counter.fetch_add(1)) + ".sock";
}

void send_batch(apeiron::ipc::Connection& engine, uint64_t first, uint64_t last,
                uint64_t stream = kStream)
{
    const auto events = events_for(first, last);
    ASSERT_TRUE(apeiron::ipc::send_frame(
        engine, apeiron::ipc::encode_event_batch(events, first, stream)));
}

bool heartbeat_arrives(apeiron::ipc::Connection& engine, std::vector<std::byte>& buffer)
{
    apeiron::ipc::IncomingFrame frame{};
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
    while (std::chrono::steady_clock::now() < deadline) {
        if (apeiron::ipc::receive_frame(engine, buffer, 100, frame,
                                        apeiron::ipc::kMaxIpcPayloadBytes)) {
            if (frame.type == apeiron::ipc::MessageType::Heartbeat) return true;
        }
    }
    return false;
}

} // namespace

TEST(LiveViewClient, RepeatsDropHolesAskForAFrameAndNothingIsAppendedTwice)
{
    const auto path = socket_path("client");
    apeiron::ipc::UnixSocketServer server(path);
    apeiron::ipc::IpcClient client(path);
    client.set_auto_reconnect(false);
    ASSERT_TRUE(client.connect());
    auto engine = server.accept_connection(2000);
    ASSERT_NE(engine, nullptr);

    Snapshot view;
    EventLog replay;
    std::vector<std::byte> inbound;

    ASSERT_TRUE(apeiron::ipc::send_frame(
        *engine, apeiron::ipc::encode_full_snapshot(frame_with_tail(kStream, 98, 104), 104)));
    client.poll(500, view, replay, {});
    ASSERT_EQ(client.sequencer().state(), LiveState::Live);
    EXPECT_EQ(replay.events().size(), 7u);  // the tail indexes the timeline

    send_batch(*engine, 104, 105);  // 104 repeats, 105 is new
    client.poll(500, view, replay, {});
    EXPECT_EQ(replay.events().size(), 8u);  // 105 once
    EXPECT_EQ(client.sequencer().applied_through(), 105u);

    send_batch(*engine, 107, 107);  // hole at 106
    client.poll(500, view, replay, {});
    EXPECT_EQ(client.sequencer().state(), LiveState::Resync);
    EXPECT_EQ(replay.events().size(), 8u);
    EXPECT_TRUE(heartbeat_arrives(*engine, inbound));  // a frame is requested

    send_batch(*engine, 108, 108);  // held while waiting
    client.poll(500, view, replay, {});
    EXPECT_EQ(replay.events().size(), 8u);

    ASSERT_TRUE(apeiron::ipc::send_frame(
        *engine, apeiron::ipc::encode_full_snapshot(frame_with_tail(kStream, 98, 110), 110)));
    send_batch(*engine, 106, 106);  // late 106 from the same stream
    send_batch(*engine, 111, 111);
    client.poll(500, view, replay, {});
    EXPECT_EQ(client.sequencer().state(), LiveState::Live);
    EXPECT_EQ(client.sequencer().applied_through(), 111u);
    EXPECT_EQ(replay.events().size(), 14u);  // 98..111, each once
    for (std::size_t i = 0; i < replay.events().size(); ++i) {
        EXPECT_EQ(replay.events()[i].timestamp, (98 + i) * 10) << i;
    }
}

TEST(LiveViewClient, ConflictingRepeatResynchronizes)
{
    const auto path = socket_path("conflict");
    apeiron::ipc::UnixSocketServer server(path);
    apeiron::ipc::IpcClient client(path);
    client.set_auto_reconnect(false);
    ASSERT_TRUE(client.connect());
    auto engine = server.accept_connection(2000);
    ASSERT_NE(engine, nullptr);

    Snapshot view;
    EventLog replay;
    std::vector<std::byte> inbound;
    ASSERT_TRUE(apeiron::ipc::send_frame(
        *engine, apeiron::ipc::encode_full_snapshot(frame_with_tail(kStream, 1, 5), 5)));
    client.poll(500, view, replay, {});
    ASSERT_EQ(client.sequencer().state(), LiveState::Live);

    // Sequence 5 again, with a different value: the stream disagrees with
    // itself, so the view is rebuilt rather than trusted.
    auto events = events_for(5, 6);
    events[0].value = -1.0f;
    ASSERT_TRUE(apeiron::ipc::send_frame(*engine, apeiron::ipc::encode_event_batch(events, 5, kStream)));
    client.poll(500, view, replay, {});
    EXPECT_EQ(client.sequencer().state(), LiveState::Resync);
    EXPECT_NE(client.sequencer().origin_label().find("differs"), std::string::npos);
    EXPECT_EQ(replay.events().size(), 5u);  // 6 was not appended
    EXPECT_TRUE(heartbeat_arrives(*engine, inbound));
}

// UX-03 "Paused for inspection": pinned frames wait; resume catches up
// through the same checks; a hole found on resume still resyncs.
TEST(LiveSequencer, PinnedViewBuffersWithinBudget)
{
    LiveSequencer seq;
    EXPECT_FALSE(seq.pause(4));  // nothing live to pin
    seq.install(frame_snapshot(kStream, 1, 10, false), 10);
    ASSERT_TRUE(seq.pause(2));
    EXPECT_EQ(seq.state(), LiveState::Pinned);
    EXPECT_FALSE(seq.edits_allowed());
    EXPECT_TRUE(seq.note_buffered());
    EXPECT_TRUE(seq.note_buffered());
    EXPECT_EQ(seq.origin_label(), "Pinned at #10 · 2 later changes buffered; resume to catch up");
    ASSERT_TRUE(seq.resume());
    EXPECT_EQ(seq.state(), LiveState::Live);
    EXPECT_EQ(seq.pending_changes(), 0u);

    // Over budget: the buffer is dropped and the view resyncs.
    ASSERT_TRUE(seq.pause(1));
    EXPECT_TRUE(seq.note_buffered());
    EXPECT_FALSE(seq.note_buffered());
    EXPECT_EQ(seq.state(), LiveState::Resync);
    EXPECT_NE(seq.origin_label().find("pause buffer filled (2 changes)"), std::string::npos)
        << seq.origin_label();
    EXPECT_TRUE(seq.take_resync_request());
    EXPECT_FALSE(seq.resume());
}

TEST(LiveViewClient, PausedViewCatchesUpOnResume)
{
    const auto path = socket_path("pinned");
    apeiron::ipc::UnixSocketServer server(path);
    apeiron::ipc::IpcClient client(path);
    client.set_auto_reconnect(false);
    ASSERT_TRUE(client.connect());
    auto engine = server.accept_connection(2000);
    ASSERT_NE(engine, nullptr);

    Snapshot view;
    EventLog replay;
    std::vector<std::byte> inbound;
    ASSERT_TRUE(apeiron::ipc::send_frame(
        *engine, apeiron::ipc::encode_full_snapshot(frame_with_tail(kStream, 1, 5), 5)));
    client.poll(500, view, replay, {});
    ASSERT_EQ(client.sequencer().state(), LiveState::Live);

    ASSERT_TRUE(client.pause(8));
    send_batch(*engine, 6, 7);
    send_batch(*engine, 8, 8);
    client.poll(500, view, replay, {});
    EXPECT_EQ(replay.events().size(), 5u);  // nothing applied while pinned
    EXPECT_EQ(client.sequencer().pending_changes(), 2u);
    EXPECT_EQ(client.sequencer().applied_through(), 5u);

    ASSERT_TRUE(client.resume(view, replay, {}));
    EXPECT_EQ(client.sequencer().state(), LiveState::Live);
    EXPECT_EQ(client.sequencer().applied_through(), 8u);
    ASSERT_EQ(replay.events().size(), 8u);  // 1..8, each once, in order
    for (std::size_t i = 0; i < replay.events().size(); ++i) {
        EXPECT_EQ(replay.events()[i].timestamp, (1 + i) * 10) << i;
    }

    // A hole inside the buffer is found on resume and asks for a frame.
    ASSERT_TRUE(client.pause(8));
    send_batch(*engine, 10, 10);
    client.poll(500, view, replay, {});
    ASSERT_TRUE(client.resume(view, replay, {}));
    EXPECT_EQ(client.sequencer().state(), LiveState::Resync);
    EXPECT_EQ(replay.events().size(), 8u);
    EXPECT_TRUE(heartbeat_arrives(*engine, inbound));
}

TEST(LiveViewClient, PauseBufferOverBudgetResyncs)
{
    const auto path = socket_path("pinfull");
    apeiron::ipc::UnixSocketServer server(path);
    apeiron::ipc::IpcClient client(path);
    client.set_auto_reconnect(false);
    ASSERT_TRUE(client.connect());
    auto engine = server.accept_connection(2000);
    ASSERT_NE(engine, nullptr);

    Snapshot view;
    EventLog replay;
    std::vector<std::byte> inbound;
    ASSERT_TRUE(apeiron::ipc::send_frame(
        *engine, apeiron::ipc::encode_full_snapshot(frame_with_tail(kStream, 1, 5), 5)));
    client.poll(500, view, replay, {});
    ASSERT_TRUE(client.pause(2));
    for (uint64_t s = 6; s <= 8; ++s) send_batch(*engine, s, s);
    client.poll(500, view, replay, {});
    EXPECT_EQ(client.sequencer().state(), LiveState::Resync);
    EXPECT_EQ(replay.events().size(), 5u);
    EXPECT_TRUE(heartbeat_arrives(*engine, inbound));  // a fresh frame is requested

    // The fresh frame ends the episode: live again, nothing replayed twice.
    ASSERT_TRUE(apeiron::ipc::send_frame(
        *engine, apeiron::ipc::encode_full_snapshot(frame_with_tail(kStream, 1, 8), 8)));
    client.poll(500, view, replay, {});
    EXPECT_EQ(client.sequencer().state(), LiveState::Live);
    EXPECT_EQ(replay.events().size(), 8u);
}

// ---------------------------------------------------------------------------
// A real IpcServer: slow subscriber and restart
// ---------------------------------------------------------------------------

namespace {

/// A minimal engine: an event log and a capture that reads the tail and
/// the watermark under the log's lock (one instant, UX-04).
struct MiniEngine {
    EventLog log;
    std::unique_ptr<apeiron::ipc::IpcServer> server;

    bool start(const std::string& path, int buffer_kb)
    {
        apeiron::ipc::IpcConfig cfg;
        cfg.enabled = true;
        cfg.socket_path = path;
        cfg.max_clients = 2;
        cfg.buffer_size_kb = buffer_kb;
        cfg.heartbeat_interval_ms = 10;
        apeiron::ipc::IpcServer::Delegates d;
        d.capture = [this] {
            apeiron::ipc::IpcServer::SnapshotCapture cap;
            cap.snapshot = frame_snapshot(0, 0, 0, false);
            const auto range = log.write_recent_to(cap.snapshot.event_log_image, 16 * 1024);
            cap.snapshot.history_first_seq = range.first;
            cap.snapshot.history_last_seq = range.first == 0 ? range.recorded : range.last;
            cap.snapshot.history_truncated = range.truncated();
            cap.watermark = range.recorded;
            return cap;
        };
        server = apeiron::ipc::IpcServer::start(cfg, std::move(d));
        if (!server) return false;
        log.set_event_hook([this](const GraphEvent& ev) {
            server->enqueue(ev, log.recorded_total());
        });
        return true;
    }

    void stop()
    {
        log.set_event_hook(nullptr);
        if (server) server->stop();
        server.reset();
    }
};

bool poll_until(apeiron::ipc::IpcClient& client, Snapshot& view, EventLog& replay,
                const std::function<bool()>& done, int seconds = 20)
{
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(seconds);
    while (std::chrono::steady_clock::now() < deadline) {
        client.poll(50, view, replay, {});
        if (done()) return true;
    }
    return false;
}

} // namespace

TEST(LiveViewServer, SlowSubscriberIsResynchronizedWithoutBlockingTheRecorder)
{
    const auto path = socket_path("slow");
    MiniEngine engine;
    ASSERT_TRUE(engine.start(path, 64));  // queue budget 256 KiB

    apeiron::ipc::IpcClient client(path);
    client.set_auto_reconnect(false);
    ASSERT_TRUE(client.connect());
    Snapshot view;
    EventLog replay;
    ASSERT_TRUE(poll_until(client, view, replay, [&] {
        return client.sequencer().state() == LiveState::Live;
    }));
    EXPECT_EQ(client.sequencer().stream_id(), engine.server->stream_id());

    // The viewer stops reading. The recorder keeps going at full speed.
    constexpr uint64_t kEvents = 60'000;
    const auto t0 = std::chrono::steady_clock::now();
    for (uint64_t s = 1; s <= kEvents; ++s) engine.log.record(event_for(s));
    const auto spent = std::chrono::steady_clock::now() - t0;
    EXPECT_LT(spent, std::chrono::seconds(5));
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
    while (engine.server->queue_overflows() == 0 && std::chrono::steady_clock::now() < deadline) {
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
    }
    EXPECT_GT(engine.server->queue_overflows(), 0u);

    // Reading again, the viewer catches up through a fresh frame, applying
    // each event at most once.
    ASSERT_TRUE(poll_until(client, view, replay, [&] {
        return client.sequencer().applied_through() == kEvents;
    })) << client.sequencer().origin_label();
    EXPECT_EQ(client.sequencer().state(), LiveState::Live);
    EXPECT_LE(replay.events().size(), kEvents);
    // The frame's tail is bounded: its left edge is labeled, not implied.
    EXPECT_NE(client.sequencer().history_label(replay.events().size()).find("Showing changes since"),
              std::string::npos);
    engine.stop();
}

TEST(LiveViewServer, RestartedEngineIsANewStream)
{
    const auto path = socket_path("restart");
    auto first = std::make_unique<MiniEngine>();
    ASSERT_TRUE(first->start(path, 256));
    for (uint64_t s = 1; s <= 30; ++s) first->log.record(event_for(s));

    apeiron::ipc::IpcClient client(path);
    client.set_auto_reconnect(false);
    ASSERT_TRUE(client.connect());
    Snapshot view;
    EventLog replay;
    ASSERT_TRUE(poll_until(client, view, replay, [&] {
        return client.sequencer().applied_through() == 30;
    }));
    const uint64_t old_stream = client.sequencer().stream_id();
    first->stop();
    first.reset();
    client.poll(50, view, replay, {});
    client.disconnect();
    EXPECT_EQ(client.sequencer().state(), LiveState::Stale);

    MiniEngine second;
    ASSERT_TRUE(second.start(path, 256));
    second.log.record(event_for(1));
    ASSERT_TRUE(client.connect());
    ASSERT_TRUE(poll_until(client, view, replay, [&] {
        return client.sequencer().state() == LiveState::Live &&
               client.sequencer().applied_through() == 1;
    })) << client.sequencer().origin_label();
    EXPECT_NE(client.sequencer().stream_id(), old_stream);
    EXPECT_EQ(client.sequencer().stream_id(), second.server->stream_id());
    // Sequence 1 of the new stream is new; the old stream's 30 events are
    // gone from the timeline, not merged with it.
    EXPECT_EQ(replay.events().size(), 1u);
    second.stop();
}

#endif
