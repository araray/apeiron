// tests/test_owner_lane.cpp
// ============================================================================
// Apeiron — owner lane and IPC ordering (spec v1.1 ARC-04, test T18)
// ============================================================================
//
// T18: "exercise the owner queue, UI, IPC capture, callback and cancellation
// concurrently; verify one command outcome per request and a matching frame
// watermark."
//
//   - OwnerLane alone: exclusive and re-entrant; bounded admission answers
//     Busy; close() wakes waiters with Closed and waits for the holder.
//   - A real IpcServer and real IpcClients over a small edge model that a
//     "UI" thread, IPC commands and heartbeat captures all race on:
//       * every request id gets exactly one CommandResult;
//       * each client's replay log ends equal to the engine's, event for
//         event — no event lost or applied twice across snapshot answers
//         (the watermark) — and its edge set equals the model's;
//   - shutdown: a request queued behind a held lane is answered once with
//     the cancellation, never run.
//
// Every wait is bounded; a regression shows up as a failure, not a hang.
// ============================================================================

#include "apeiron/core/EventLog.hpp"
#include "apeiron/core/GraphSnapshot.hpp"
#include "apeiron/core/OwnerLane.hpp"
#include "apeiron/ipc/IpcClient.hpp"
#include "apeiron/ipc/IpcConfig.hpp"
#include "apeiron/ipc/IpcServer.hpp"
#include "apeiron/ipc/Protocol.hpp"

#include "test_helpers.hpp"

#include <gtest/gtest.h>

#include <atomic>
#include <chrono>
#include <cstdint>
#include <map>
#include <memory>
#include <mutex>
#include <random>
#include <set>
#include <sstream>
#include <string>
#include <thread>
#include <utility>
#include <vector>

using apeiron::core::EventLog;
using apeiron::core::EventType;
using apeiron::core::GraphEvent;
using apeiron::core::GraphSnapshot;
using apeiron::core::OwnerLane;
using apeiron::ipc::CommandResult;
using apeiron::ipc::IpcClient;
using apeiron::ipc::IpcServer;
using apeiron::test::TempFile;
using namespace std::chrono_literals;

namespace {

/// Polls `done` until it holds or `limit` passes.
template <typename Pred>
bool wait_until(Pred done, std::chrono::milliseconds limit = 10s)
{
    const auto deadline = std::chrono::steady_clock::now() + limit;
    while (!done()) {
        if (std::chrono::steady_clock::now() > deadline) return false;
        std::this_thread::sleep_for(1ms);
    }
    return true;
}

} // namespace

// ---------------------------------------------------------------------------
// OwnerLane on its own
// ---------------------------------------------------------------------------

TEST(OwnerLaneTest, ExclusiveAcrossThreadsAndReentrantWithin)
{
    OwnerLane lane;
    long counter = 0;  // deliberately not atomic: the lane is the guard
    auto work = [&] {
        for (int i = 0; i < 20000; ++i) {
            auto outer = lane.acquire();
            auto inner = lane.acquire();  // re-entrant: no self-deadlock
            ASSERT_TRUE(outer);
            ASSERT_TRUE(inner);
            ++counter;
        }
    };
    std::thread a(work), b(work);
    a.join();
    b.join();
    EXPECT_EQ(counter, 40000);
    EXPECT_EQ(lane.granted(), 40000u);  // outermost acquisitions only
}

TEST(OwnerLaneTest, AdmissionIsBoundedWhileTheLaneIsHeld)
{
    OwnerLane lane(/*max_waiting=*/1);
    auto held = lane.acquire();

    std::atomic<int> outcome{-1};
    std::thread waiter([&] {
        auto [admission, access] = lane.admit();
        outcome = static_cast<int>(admission);
    });
    ASSERT_TRUE(wait_until([&] { return lane.waiting() == 1; }));

    // The queue is full: another thread is refused at once, not queued.
    // (Not this thread: it holds the lane, so it would re-enter.)
    std::thread late([&] {
        auto [busy, none] = lane.admit();
        EXPECT_EQ(busy, OwnerLane::Admission::Busy);
        EXPECT_FALSE(none);
    });
    late.join();

    held.reset();
    waiter.join();
    EXPECT_EQ(outcome.load(), static_cast<int>(OwnerLane::Admission::Granted));

    // A free lane admits even with max_waiting = 0 (nobody to wait on).
    OwnerLane strict(/*max_waiting=*/0);
    auto [granted, access] = strict.admit();
    EXPECT_EQ(granted, OwnerLane::Admission::Granted);
    EXPECT_TRUE(access);
}

TEST(OwnerLaneTest, CloseWakesWaitersAndWaitsForTheHolder)
{
    OwnerLane lane;
    auto held = lane.acquire();

    std::atomic<int> waiter_outcome{-1};
    std::thread waiter([&] {
        auto [admission, access] = lane.admit();
        waiter_outcome = static_cast<int>(admission);
    });
    ASSERT_TRUE(wait_until([&] { return lane.waiting() == 1; }));

    std::atomic<bool> closed{false};
    std::thread closer([&] {
        lane.close();
        closed = true;
    });
    waiter.join();  // woken by close(), refused
    EXPECT_EQ(waiter_outcome.load(), static_cast<int>(OwnerLane::Admission::Closed));

    // close() is still waiting for the holder.
    std::this_thread::sleep_for(20ms);
    EXPECT_FALSE(closed.load());
    held.reset();
    closer.join();
    EXPECT_TRUE(closed.load());

    EXPECT_FALSE(lane.acquire());
    EXPECT_EQ(lane.admit().first, OwnerLane::Admission::Closed);
}

TEST(OwnerLaneTest, HolderMayCloseWithoutWaitingForItself)
{
    OwnerLane lane;
    auto held = lane.acquire();
    lane.close();  // returns: the caller is the holder
    EXPECT_TRUE(lane.closed());
    auto again = lane.acquire();  // re-entrant even after close
    EXPECT_TRUE(again);
}

// ---------------------------------------------------------------------------
// The engine side: a model, its event log and an IpcServer
// ---------------------------------------------------------------------------

namespace {

constexpr uint32_t kNodes = 12;

/// A toy session: an undirected edge set that only changes under the lane,
/// recording one event per change (value = a unique change number).
struct Model {
    OwnerLane lane{/*max_waiting=*/64};
    EventLog log;
    std::set<std::pair<uint32_t, uint32_t>> edges;
    uint32_t changes = 0;

    /// Caller holds the lane.
    void toggle(uint32_t u, uint32_t v)
    {
        if (u > v) std::swap(u, v);
        if (u == v) return;
        const float stamp = static_cast<float>(++changes);
        if (edges.erase({u, v}) > 0) {
            log.record(EventType::EdgeRemoved, u, v, stamp, 0);
        } else {
            edges.insert({u, v});
            log.record(EventType::EdgeAdded, u, v, stamp, 0);
        }
    }

    /// State and watermark in one admission; the layout after release.
    IpcServer::SnapshotCapture capture()
    {
        IpcServer::SnapshotCapture cap;
        {
            auto access = lane.acquire();
            if (!access) return cap;
            cap.snapshot.version = 1;
            for (uint32_t i = 0; i < kNodes; ++i) {
                GraphSnapshot::Node node{};
                node.id = i;
                cap.snapshot.nodes.push_back(node);
            }
            for (const auto& [u, v] : edges) {
                cap.snapshot.edges.push_back(GraphSnapshot::Edge{u, v, 1.0f, 1.0f, 1.0f, 0});
                ++cap.snapshot.nodes[u].degree;
                ++cap.snapshot.nodes[v].degree;
            }
            log.write_recent_to(cap.snapshot.event_log_image, 1u << 20);
            cap.watermark = log.recorded_total();
        }
        // Outside the lane: widen the window in which events race ahead.
        cap.snapshot.apply_force_layout();
        std::this_thread::yield();
        return cap;
    }

    /// "toggle u v" or "slow u v" under a stop token (T18): a slow command
    /// works for a while, checking the token, before it is admitted; a
    /// stopped one changes nothing.
    std::pair<bool, std::string> command_stoppable(const std::string& cql, std::stop_token stop)
    {
        std::istringstream in(cql);
        std::string verb;
        in >> verb;
        if (verb == "slow") {
            const auto until = std::chrono::steady_clock::now() + std::chrono::milliseconds(3);
            while (std::chrono::steady_clock::now() < until) {
                if (stop.stop_requested()) return {false, "stopped (cancelled)"};
                std::this_thread::sleep_for(std::chrono::microseconds(100));
            }
            return command("toggle" + cql.substr(4));
        }
        if (stop.stop_requested()) return {false, "stopped (cancelled)"};
        return command(cql);
    }

    /// "toggle u v" under remote admission.
    std::pair<bool, std::string> command(const std::string& cql)
    {
        auto [admission, access] = lane.admit();
        if (admission == OwnerLane::Admission::Busy) return {false, "busy"};
        if (admission == OwnerLane::Admission::Closed) return {false, "cancelled: closing"};
        std::istringstream in(cql);
        std::string verb;
        uint32_t u = 0, v = 0;
        in >> verb >> u >> v;
        if (verb != "toggle" || u >= kNodes || v >= kNodes) return {false, "bad"};
        toggle(u, v);
        return {true, "toggled"};
    }
};

/// One viz-side client on its own thread-confined IpcClient.
struct Viz {
    explicit Viz(const std::string& path) : client(path) { client.set_auto_reconnect(false); }

    void poll(uint32_t ms = 5)
    {
        client.poll(ms, snap, replay, [this](const CommandResult& r) {
            std::lock_guard<std::mutex> lock(mutex);
            ++replies[r.id];
            messages[r.id] = r.message;
            if (r.ok) ++ok;
        });
    }

    std::size_t reply_count()
    {
        std::lock_guard<std::mutex> lock(mutex);
        return replies.size();
    }

    IpcClient client;
    GraphSnapshot snap;
    EventLog replay;
    std::mutex mutex;
    std::map<uint32_t, int> replies;
    std::map<uint32_t, std::string> messages;
    int ok = 0;
};

std::set<std::pair<uint32_t, uint32_t>> edge_set(const GraphSnapshot& snap)
{
    std::set<std::pair<uint32_t, uint32_t>> out;
    for (const auto& e : snap.edges) out.insert({e.source, e.target});
    return out;
}

/// The replay timeline as (type, source, target, change number) tuples.
std::vector<std::tuple<int, uint32_t, uint32_t, float>> timeline(std::span<const GraphEvent> events)
{
    std::vector<std::tuple<int, uint32_t, uint32_t, float>> out;
    for (const auto& e : events) {
        out.emplace_back(static_cast<int>(e.type), e.source, e.target, e.value);
    }
    return out;
}

} // namespace

class OwnerLaneIpcTest : public ::testing::Test {
protected:
    void SetUp() override
    {
        cfg_.enabled = true;
        cfg_.socket_path = socket_file_.string();
        cfg_.max_clients = 4;
        cfg_.buffer_size_kb = 1024;
        cfg_.heartbeat_interval_ms = 20;
        server_ = IpcServer::start(
            cfg_, IpcServer::Delegates{
                      {},
                      [this](uint32_t, const std::string& cql) { return model_.command(cql); },
                      [this] { return model_.capture(); }});
        ASSERT_NE(server_, nullptr);
        // The engine's wiring: the hook passes the event's own sequence.
        model_.log.set_event_hook([this](const GraphEvent& ev) {
            server_->enqueue(ev, model_.log.recorded_total());
        });
    }

    void TearDown() override
    {
        model_.log.set_event_hook(nullptr);
        if (server_) server_->stop();
    }

    TempFile socket_file_{".sock"};
    apeiron::ipc::IpcConfig cfg_{};
    Model model_;
    std::unique_ptr<IpcServer> server_;
};

TEST_F(OwnerLaneIpcTest, UiCommandsAndCapturesRaceToOneConsistentTimeline)
{
    constexpr int kClients = 3;
    constexpr uint32_t kCommandsPerClient = 120;
    constexpr int kUiChanges = 600;

    std::vector<std::unique_ptr<Viz>> viz;
    for (int c = 0; c < kClients; ++c) {
        viz.push_back(std::make_unique<Viz>(cfg_.resolved_socket_path()));
        ASSERT_TRUE(viz.back()->client.connect());
    }

    // The local owner (the dashboard): steady changes under the lane.
    std::atomic<bool> ui_done{false};
    std::thread ui([&] {
        std::mt19937 rng(7);
        std::uniform_int_distribution<uint32_t> node(0, kNodes - 1);
        for (int i = 0; i < kUiChanges; ++i) {
            {
                auto access = model_.lane.acquire();
                model_.toggle(node(rng), node(rng));
            }
            if (i % 8 == 0) std::this_thread::sleep_for(200us);
        }
        ui_done = true;
    });

    // Remote clients: commands interleaved with heartbeats (each answered
    // by a fresh capture placed by its watermark).
    std::vector<std::thread> remotes;
    for (int c = 0; c < kClients; ++c) {
        remotes.emplace_back([&, c] {
            Viz& v = *viz[static_cast<std::size_t>(c)];
            std::mt19937 rng(static_cast<uint32_t>(100 + c));
            std::uniform_int_distribution<uint32_t> node(0, kNodes - 1);
            for (uint32_t i = 0; i < kCommandsPerClient; ++i) {
                const uint32_t id = static_cast<uint32_t>(c) * 1000u + i;
                ASSERT_TRUE(v.client.send_command(
                    id, "toggle " + std::to_string(node(rng)) + " " + std::to_string(node(rng))));
                if (i % 5 == 0) {
                    ASSERT_TRUE(v.client.send_heartbeat());
                }
                v.poll(1);
            }
            ASSERT_TRUE(wait_until([&] {
                v.poll(5);
                return v.reply_count() == kCommandsPerClient;
            }));
        });
    }
    ui.join();
    for (auto& t : remotes) t.join();
    ASSERT_TRUE(ui_done.load());

    // Quiet now. Every client converges on the engine without a new
    // snapshot: deltas after its last watermark, each exactly once.
    std::vector<GraphEvent> engine_events;
    std::set<std::pair<uint32_t, uint32_t>> engine_edges;
    {
        auto access = model_.lane.acquire();
        engine_events.assign(model_.log.events().begin(), model_.log.events().end());
        engine_edges = model_.edges;
    }
    const auto expected = timeline(engine_events);
    for (int c = 0; c < kClients; ++c) {
        SCOPED_TRACE("client " + std::to_string(c));
        Viz& v = *viz[static_cast<std::size_t>(c)];
        ASSERT_TRUE(wait_until([&] {
            v.poll(5);
            return v.replay.events().size() >= expected.size();
        }));
        v.poll(20);  // anything extra (a duplicate) would land now

        // One outcome per request, every one of them run.
        EXPECT_EQ(v.replies.size(), kCommandsPerClient);
        for (const auto& [id, count] : v.replies) EXPECT_EQ(count, 1) << "request " << id;
        EXPECT_EQ(v.ok, static_cast<int>(kCommandsPerClient));

        EXPECT_EQ(timeline(v.replay.events()), expected);
        EXPECT_EQ(edge_set(v.snap), engine_edges);
    }
}

TEST_F(OwnerLaneIpcTest, CancellationsJoinTheRaceAndEveryRequestHasOneOutcome)
{
    // T18 with cancellation in the same run: the local owner changes the
    // graph, three clients send commands (some slow, checking their stop
    // token) with heartbeats, and one of them cancels every third command
    // it sent, queued or running. Each request has exactly one outcome; a
    // cancelled command leaves no event, so the engine holds the UI's
    // changes plus one per successful reply; every client's replay still
    // matches the engine's timeline and its capture the engine's edges.
    server_->stop();
    model_.log.set_event_hook(nullptr);
    server_ = IpcServer::start(
        cfg_, IpcServer::Delegates{
                  {}, {}, [this] { return model_.capture(); },
                  [this](uint32_t, const std::string& cql, std::stop_token stop) {
                      return model_.command_stoppable(cql, std::move(stop));
                  }});
    ASSERT_NE(server_, nullptr);
    model_.log.set_event_hook([this](const GraphEvent& ev) { server_->enqueue(ev, model_.log.recorded_total()); });

    constexpr int kClients = 3;
    constexpr uint32_t kCommandsPerClient = 90;
    constexpr int kUiChanges = 400;
    constexpr int kCanceller = 1;
    std::vector<std::unique_ptr<Viz>> viz;
    for (int c = 0; c < kClients; ++c) {
        viz.push_back(std::make_unique<Viz>(cfg_.resolved_socket_path()));
        ASSERT_TRUE(viz.back()->client.connect());
    }
    // Two distinct nodes: a self-pair is a no-op that records nothing, and
    // the event count below relies on one event per change.
    const auto pair = [](std::mt19937& rng) {
        std::uniform_int_distribution<uint32_t> node(0, kNodes - 1);
        const uint32_t u = node(rng);
        uint32_t v = node(rng);
        while (v == u) v = node(rng);
        return std::pair{u, v};
    };
    std::thread ui([&] {
        std::mt19937 rng(11);
        for (int i = 0; i < kUiChanges; ++i) {
            {
                auto access = model_.lane.acquire();
                const auto [u, v] = pair(rng);
                model_.toggle(u, v);
            }
            if (i % 8 == 0) std::this_thread::sleep_for(200us);
        }
    });
    std::atomic<uint32_t> cancels_sent{0};
    std::vector<std::thread> remotes;
    for (int c = 0; c < kClients; ++c) {
        remotes.emplace_back([&, c] {
            Viz& v = *viz[static_cast<std::size_t>(c)];
            std::mt19937 rng(static_cast<uint32_t>(200 + c));
            for (uint32_t i = 0; i < kCommandsPerClient; ++i) {
                const uint32_t id = static_cast<uint32_t>(c) * 1000u + i;
                const std::string verb = i % 2 == 0 ? "slow " : "toggle ";
                const auto [a, b] = pair(rng);
                ASSERT_TRUE(v.client.send_command(id, verb + std::to_string(a) + " " + std::to_string(b)));
                if (c == kCanceller && i % 3 == 0) {
                    ASSERT_TRUE(v.client.send_cancel(id));
                    ++cancels_sent;
                }
                if (i % 5 == 0) { ASSERT_TRUE(v.client.send_heartbeat()); }
                v.poll(1);
            }
            ASSERT_TRUE(wait_until([&] {
                v.poll(5);
                return v.reply_count() == kCommandsPerClient;
            }));
        });
    }
    ui.join();
    for (auto& t : remotes) t.join();
    ASSERT_EQ(cancels_sent.load(), (kCommandsPerClient + 2) / 3);

    std::vector<GraphEvent> engine_events;
    std::set<std::pair<uint32_t, uint32_t>> engine_edges;
    {
        auto access = model_.lane.acquire();
        engine_events.assign(model_.log.events().begin(), model_.log.events().end());
        engine_edges = model_.edges;
    }
    int ok_total = 0, cancelled = 0;
    for (int c = 0; c < kClients; ++c) {
        SCOPED_TRACE("client " + std::to_string(c));
        Viz& v = *viz[static_cast<std::size_t>(c)];
        ASSERT_TRUE(wait_until([&] {
            v.poll(5);
            return v.replay.events().size() >= engine_events.size();
        }));
        v.poll(20);
        EXPECT_EQ(v.replies.size(), kCommandsPerClient);
        for (const auto& [id, count] : v.replies) EXPECT_EQ(count, 1) << "request " << id;
        for (const auto& [id, message] : v.messages) {
            const bool was_cancelled = message == "cancelled: stopped before it ran" || message == "stopped (cancelled)";
            if (was_cancelled) {
                ++cancelled;
                EXPECT_EQ(c, kCanceller) << "request " << id << " was cancelled but nobody asked";
                EXPECT_EQ((id % 1000u) % 3, 0u) << "request " << id;
            } else {
                EXPECT_EQ(message, "toggled") << "request " << id;
            }
        }
        ok_total += v.ok;
        EXPECT_EQ(timeline(v.replay.events()), timeline(engine_events));
        EXPECT_EQ(edge_set(v.snap), engine_edges);
    }
    // Every request ran or was cancelled, and only what ran left an event.
    EXPECT_EQ(ok_total + cancelled, static_cast<int>(kClients * kCommandsPerClient));
    EXPECT_EQ(engine_events.size(), static_cast<std::size_t>(kUiChanges + ok_total));
    // A cancel that arrives after its command finished is too late; some
    // must still have landed while the command was queued or running.
    EXPECT_GT(cancelled, 0);
}

TEST_F(OwnerLaneIpcTest, RequestQueuedAtShutdownIsAnsweredOnceAndNeverRun)
{
    Viz v(cfg_.resolved_socket_path());
    ASSERT_TRUE(v.client.connect());
    ASSERT_TRUE(wait_until([&] {
        v.poll(5);
        return !v.snap.nodes.empty();
    }));

    // The dashboard holds the lane; a remote request queues behind it.
    auto held = model_.lane.acquire();
    ASSERT_TRUE(v.client.send_command(7, "toggle 1 2"));
    ASSERT_TRUE(wait_until([&] { return model_.lane.waiting() == 1; }));

    // Shutdown, the engine's order: close the lane (as its holder), then
    // release. The queued request is refused, not run.
    model_.lane.close();
    held.reset();

    ASSERT_TRUE(wait_until([&] {
        v.poll(5);
        return v.reply_count() == 1;
    }));
    v.poll(20);
    EXPECT_EQ(v.replies[7], 1);
    EXPECT_EQ(v.ok, 0);
    EXPECT_NE(v.messages[7].find("cancelled"), std::string::npos);
    EXPECT_TRUE(model_.edges.empty());
    EXPECT_EQ(model_.log.recorded_total(), 0u);
}

TEST_F(OwnerLaneIpcTest, UnreadRequestsAreCancelledWhenTheServerStops)
{
    // A request that reached the socket but was never handled still gets
    // its one reply. Hold the command path so the second request stays in
    // the receive buffer while the server stops.
    Viz v(cfg_.resolved_socket_path());
    ASSERT_TRUE(v.client.connect());
    ASSERT_TRUE(wait_until([&] {
        v.poll(5);
        return !v.snap.nodes.empty();
    }));

    auto held = model_.lane.acquire();
    ASSERT_TRUE(v.client.send_command(1, "toggle 1 2"));
    ASSERT_TRUE(v.client.send_command(2, "toggle 3 4"));
    ASSERT_TRUE(wait_until([&] { return model_.lane.waiting() == 1; }));

    std::thread stopper([&] { server_->stop(); });
    std::this_thread::sleep_for(30ms);  // stop() is now waiting on the service thread
    held.reset();                       // request 1 runs; request 2 is cancelled
    stopper.join();

    ASSERT_TRUE(wait_until([&] {
        v.poll(5);
        return v.reply_count() == 2;
    }, 3s));
    EXPECT_EQ(v.replies[1], 1);
    EXPECT_EQ(v.replies[2], 1);
    EXPECT_EQ(v.messages[1], "toggled");
    EXPECT_NE(v.messages[2].find("cancelled"), std::string::npos);
    EXPECT_EQ(model_.edges.size(), 1u);
}

TEST_F(OwnerLaneIpcTest, OversizedSnapshotDropsEmbeddingsToFitTheFrame)
{
    // G3: a capture larger than the frame cap goes out without node
    // embeddings instead of as a frame the client must refuse.
    server_->stop();
    cfg_.buffer_size_kb = 64;
    server_ = IpcServer::start(
        cfg_, IpcServer::Delegates{
                  {},
                  {},
                  [] {
                      IpcServer::SnapshotCapture cap;
                      cap.snapshot.version = 1;
                      cap.snapshot.embed_dim = 128;
                      for (uint32_t i = 0; i < 200; ++i) {
                          GraphSnapshot::Node node{};
                          node.id = i;
                          node.embedding.assign(128, 0.5f);  // ~100 KiB in all
                          cap.snapshot.nodes.push_back(node);
                      }
                      return cap;
                  }});
    ASSERT_NE(server_, nullptr);

    Viz v(cfg_.resolved_socket_path());
    ASSERT_TRUE(v.client.connect());
    ASSERT_TRUE(wait_until([&] {
        v.poll(5);
        return !v.snap.nodes.empty();
    }));
    EXPECT_EQ(v.snap.nodes.size(), 200u);
    EXPECT_TRUE(v.snap.nodes.front().embedding.empty());
    EXPECT_TRUE(v.client.is_connected());
}
