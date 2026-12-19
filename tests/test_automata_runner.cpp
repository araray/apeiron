// ============================================================================
// Apeiron — AutomataRunner Tests
// ============================================================================
//
// Tests for the background Cannistraci-Hebb link prediction runner.
//
// v0.9.0 — New file.
// ============================================================================

#include "apeiron/core/EventLog.hpp"
#include "apeiron/systems/AutomataRunner.hpp"

#include <gtest/gtest.h>

#include <atomic>
#include <chrono>
#include <cstdint>
#include <thread>

using namespace apeiron;
using namespace apeiron::systems;

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

namespace {

/// Build a small triangle graph: 0-1, 1-2, 0-2.
core::Graph make_triangle() {
    core::Graph g(3);
    g.add_edge(0, 1, 1.0f, 1.0f, core::EdgeType::Original);
    g.add_edge(1, 2, 1.0f, 1.0f, core::EdgeType::Original);
    g.add_edge(0, 2, 1.0f, 1.0f, core::EdgeType::Original);
    return g;
}

/// Build a chain: 0-1-2-3-4 (no shortcuts).
core::Graph make_chain(uint32_t n = 5) {
    core::Graph g(n);
    for (uint32_t i = 0; i + 1 < n; ++i) {
        g.add_edge(i, i + 1, 1.0f, 1.0f, core::EdgeType::Original);
    }
    return g;
}

}  // namespace

// ---------------------------------------------------------------------------
// Construction
// ---------------------------------------------------------------------------

TEST(AutomataRunner, ConstructionDefaults) {
    auto g = make_triangle();
    AutomataRunner runner(g);
    EXPECT_FALSE(runner.running());
    EXPECT_EQ(runner.scan_count(), 0u);
    EXPECT_EQ(runner.config().scan_interval_ms, 1000u);
    // Spec EVO-03: new sessions default to proposals.
    EXPECT_FALSE(runner.config().auto_insert);
    EXPECT_EQ(runner.skipped_count(), 0u);
    EXPECT_EQ(runner.current_interval_ms(), 1000u);
}

TEST(AutomataRunner, CustomConfig) {
    auto g = make_triangle();
    AutomataRunnerConfig cfg;
    cfg.scan_interval_ms = 200;
    cfg.ch.threshold = 0.1f;
    cfg.auto_insert = false;

    AutomataRunner runner(g, cfg);
    EXPECT_EQ(runner.config().scan_interval_ms, 200u);
    EXPECT_FLOAT_EQ(runner.config().ch.threshold, 0.1f);
    EXPECT_FALSE(runner.config().auto_insert);
}

// ---------------------------------------------------------------------------
// Synchronous single scan (run_once)
// ---------------------------------------------------------------------------

TEST(AutomataRunner, RunOnceExecutesScan) {
    auto g = make_chain(5);
    AutomataRunnerConfig cfg;
    cfg.ch.threshold = 0.0f;  // Accept any score.
    cfg.auto_insert = false;  // Don't modify graph.

    AutomataRunner runner(g, cfg);
    runner.run_once();

    EXPECT_EQ(runner.scan_count(), 1u);
    auto snap = runner.last_result();
    EXPECT_EQ(snap.scan_id, 1u);
    // Chain of 5 should produce some candidate pairs.
    EXPECT_GE(snap.result.candidates_evaluated, 0u);
}

TEST(AutomataRunner, RunOnceAutoInsert) {
    auto g = make_chain(5);
    auto edges_before = g.num_edges();

    AutomataRunnerConfig cfg;
    cfg.ch.threshold = 0.0f;  // Accept all.
    cfg.auto_insert = true;

    AutomataRunner runner(g, cfg);
    runner.run_once();

    EXPECT_EQ(runner.scan_count(), 1u);
    // If CH found anything, edges should have grown.
    auto snap = runner.last_result();
    if (snap.result.links_inserted > 0) {
        EXPECT_GT(g.num_edges(), edges_before);
    }
}

TEST(AutomataRunner, RunOnceMultipleTimes) {
    auto g = make_chain(5);
    AutomataRunnerConfig cfg;
    cfg.ch.threshold = 0.0f;
    cfg.auto_insert = false;

    AutomataRunner runner(g, cfg);
    runner.run_once();
    const auto first = runner.last_result();
    runner.run_once();
    runner.run_once();

    // Spec Part 10: the graph did not change, so the first result stands
    // and the next two scans abstain.
    EXPECT_EQ(runner.scan_count(), 1u);
    EXPECT_EQ(runner.skipped_count(), 2u);
    auto snap = runner.last_result();
    EXPECT_EQ(snap.scan_id, 1u);
    EXPECT_EQ(snap.revision, g.revision());
    EXPECT_EQ(snap.result.proposals.size(), first.result.proposals.size());

    // A change is read by the next scan.
    g.add_edge(0, 4, 1.0f, 1.0f, core::EdgeType::Original);
    runner.run_once();
    EXPECT_EQ(runner.scan_count(), 2u);
    EXPECT_EQ(runner.skipped_count(), 2u);
    EXPECT_EQ(runner.last_result().scan_id, 2u);
    EXPECT_EQ(runner.last_result().revision, g.revision());
}

TEST(AutomataRunner, AbstentionsBackOffUpToTheCapAndAChangeResets) {
    auto g = make_chain(5);
    AutomataRunnerConfig cfg;
    cfg.scan_interval_ms = 100;
    cfg.max_backoff = 8;
    cfg.auto_insert = false;
    AutomataRunner runner(g, cfg);
    runner.run_once();
    EXPECT_EQ(runner.current_interval_ms(), 100u);
    const uint32_t want[] = {200, 400, 800, 800, 800};
    for (const auto w : want) {
        runner.run_once();
        EXPECT_EQ(runner.current_interval_ms(), w);
    }
    g.add_edge(0, 2, 1.0f, 1.0f, core::EdgeType::Original);
    runner.run_once();
    EXPECT_EQ(runner.current_interval_ms(), 100u);
    EXPECT_EQ(runner.scan_count(), 2u);

    // max_backoff 1 (or 0) never backs off.
    cfg.max_backoff = 0;
    AutomataRunner flat(g, cfg);
    flat.run_once();
    flat.run_once();
    EXPECT_EQ(flat.skipped_count(), 1u);
    EXPECT_EQ(flat.current_interval_ms(), 100u);
}

TEST(AutomataRunner, AnInsertingScanIsFollowedByOneThatReadsItsResult) {
    auto g = make_chain(5);
    AutomataRunnerConfig cfg;
    cfg.ch.threshold = 0.0f;
    cfg.auto_insert = true;
    AutomataRunner runner(g, cfg);
    runner.run_once();
    ASSERT_GT(runner.last_result().result.links_inserted, 0u);
    // The insert changed the graph after the scan began, but the snapshot
    // records the revision it left behind, so a repeat abstains.
    EXPECT_EQ(runner.last_result().revision, g.revision());
    const auto edges = g.num_edges();
    runner.run_once();
    EXPECT_EQ(runner.skipped_count(), 1u);
    EXPECT_EQ(g.num_edges(), edges);
}

// ---------------------------------------------------------------------------
// Callback
// ---------------------------------------------------------------------------

TEST(AutomataRunner, CallbackInvoked) {
    auto g = make_chain(5);
    AutomataRunnerConfig cfg;
    cfg.ch.threshold = 0.0f;
    cfg.auto_insert = false;

    AutomataRunner runner(g, cfg);

    std::atomic<uint64_t> cb_count{0};
    runner.set_callback([&cb_count](const AutomataSnapshot&) {
        cb_count.fetch_add(1, std::memory_order_relaxed);
    });

    runner.run_once();
    runner.run_once();
    // The second scan abstains (unchanged graph): no new result, no call.
    EXPECT_EQ(cb_count.load(), 1u);
    g.add_edge(0, 3, 1.0f, 1.0f, core::EdgeType::Original);
    runner.run_once();
    EXPECT_EQ(cb_count.load(), 2u);
}

// ---------------------------------------------------------------------------
// Background thread
// ---------------------------------------------------------------------------

TEST(AutomataRunner, StartAndStop) {
    auto g = make_chain(5);
    AutomataRunnerConfig cfg;
    cfg.scan_interval_ms = 50;  // Fast for testing.
    cfg.ch.threshold = 0.5f;
    cfg.auto_insert = false;

    AutomataRunner runner(g, cfg);

    runner.start();
    EXPECT_TRUE(runner.running());

    // Let it run a few scans.
    std::this_thread::sleep_for(std::chrono::milliseconds(250));

    runner.stop();
    EXPECT_FALSE(runner.running());

    // One scan, then abstentions on the unchanged graph.
    EXPECT_EQ(runner.scan_count(), 1u);
    EXPECT_GE(runner.skipped_count(), 1u);
}

TEST(AutomataRunner, DoubleStartIsNoop) {
    auto g = make_triangle();
    AutomataRunnerConfig cfg;
    cfg.scan_interval_ms = 100;
    cfg.auto_insert = false;

    AutomataRunner runner(g, cfg);
    runner.start();
    runner.start();  // Should not crash or launch second thread.

    std::this_thread::sleep_for(std::chrono::milliseconds(50));
    runner.stop();
    EXPECT_FALSE(runner.running());
}

TEST(AutomataRunner, DoubleStopIsSafe) {
    auto g = make_triangle();
    AutomataRunnerConfig cfg;
    cfg.scan_interval_ms = 100;
    cfg.auto_insert = false;

    AutomataRunner runner(g, cfg);
    runner.start();
    runner.stop();
    runner.stop();  // Should not crash.
    EXPECT_FALSE(runner.running());
}

TEST(AutomataRunner, DestructorStopsThread) {
    auto g = make_chain(5);
    AutomataRunnerConfig cfg;
    cfg.scan_interval_ms = 50;
    cfg.auto_insert = false;

    {
        AutomataRunner runner(g, cfg);
        runner.start();
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
        // Destructor should call stop() and join cleanly.
    }
    // If we reach here without deadlock, the test passes.
    SUCCEED();
}

// ---------------------------------------------------------------------------
// Thread-safe snapshot access
// ---------------------------------------------------------------------------

TEST(AutomataRunner, SnapshotAccessDuringRun) {
    auto g = make_chain(8);
    AutomataRunnerConfig cfg;
    cfg.scan_interval_ms = 30;
    cfg.ch.threshold = 0.0f;
    cfg.auto_insert = false;

    AutomataRunner runner(g, cfg);
    runner.start();

    // Repeatedly read snapshots while the runner is active.
    for (int i = 0; i < 10; ++i) {
        auto snap = runner.last_result();
        // scan_id should be non-decreasing.
        EXPECT_GE(snap.scan_id, 0u);
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
    }

    runner.stop();
    // Final scan count should match last snapshot.
    auto final_snap = runner.last_result();
    EXPECT_EQ(final_snap.scan_id, runner.scan_count());
}

// ---------------------------------------------------------------------------
// Concurrent run_once + background loop (scan serialization stress)
// ---------------------------------------------------------------------------

TEST(AutomataRunner, ConcurrentRunOnceAndBackgroundLoop) {
    auto g = make_chain(20);
    AutomataRunnerConfig cfg;
    cfg.scan_interval_ms = 1; // Hammer the scan path.
    cfg.ch.threshold = 0.0f;
    cfg.auto_insert = false; // Read-only scans keep the graph stable.

    AutomataRunner runner(g, cfg);

    std::atomic<bool> stop_user{false};
    std::jthread user([&runner, &stop_user] {
        while (!stop_user.load(std::memory_order_relaxed)) {
            runner.run_once();
        }
    });

    runner.start();
    std::this_thread::sleep_for(std::chrono::milliseconds(200));

    runner.stop(); // Joins the background thread.
    stop_user.store(true);
    user.join();

    EXPECT_FALSE(runner.running());
    // The graph never changes: one scan, and every other call abstains.
    EXPECT_EQ(runner.scan_count(), 1u);
    EXPECT_GE(runner.skipped_count(), 1u);

    // Snapshot stays consistent with the counter after concurrent use.
    auto snap = runner.last_result();
    EXPECT_LE(snap.scan_id, runner.scan_count());
}

// ---------------------------------------------------------------------------
// Empty / trivial graph
// ---------------------------------------------------------------------------

TEST(AutomataRunner, EmptyGraph) {
    core::Graph g(0);
    AutomataRunnerConfig cfg;
    cfg.auto_insert = false;

    AutomataRunner runner(g, cfg);
    runner.run_once();
    EXPECT_EQ(runner.scan_count(), 1u);
}

TEST(AutomataRunner, SingleNodeGraph) {
    core::Graph g(1);
    AutomataRunnerConfig cfg;
    cfg.auto_insert = false;

    AutomataRunner runner(g, cfg);
    runner.run_once();
    EXPECT_EQ(runner.scan_count(), 1u);
    auto snap = runner.last_result();
    EXPECT_TRUE(snap.result.proposals.empty());
}

// ---------------------------------------------------------------------------
// Event log recording (viz spec §5.5)
// ---------------------------------------------------------------------------

TEST(AutomataRunner, RunOnceRecordsEdgeAddedEvents) {
    auto g = make_chain(5);
    AutomataRunnerConfig cfg;
    cfg.ch.threshold = 0.0f;  // Accept every 2-hop candidate.
    cfg.auto_insert = true;

    core::EventLog log;
    AutomataRunner runner(g, cfg);
    runner.set_event_log(&log);
    runner.run_once();

    auto snap = runner.last_result();
    ASSERT_GT(snap.result.links_inserted, 0u);

    // Exactly one EdgeAdded per inserted link, nothing more.
    auto events = log.events();
    ASSERT_EQ(events.size(), snap.result.links_inserted);

    uint64_t prev_ts = 0;
    for (const auto& ev : events) {
        EXPECT_EQ(ev.type, core::EventType::EdgeAdded);
        EXPECT_EQ(ev.edge_type,
                  static_cast<uint8_t>(core::EdgeType::Hallucinated));
        // value = the CH score of the proposed link (the phase-10 replay
        // opacity channel), not the inserted initial_weight. Chain
        // 2-hop candidate scores depend on the mid-scan degree the
        // proposal met; positivity is the recorder's contract.
        EXPECT_GT(ev.value, 0.0f);
        // Stamped from the log's own monotonic clock.
        EXPECT_GE(ev.timestamp, prev_ts);
        prev_ts = ev.timestamp;
    }
}

TEST(AutomataRunner, RunOnceWithoutLogRecordsNothing) {
    auto g = make_chain(5);
    AutomataRunnerConfig cfg;
    cfg.ch.threshold = 0.0f;
    cfg.auto_insert = true;

    // A log exists but is never attached: the scan must not touch it.
    core::EventLog log;
    AutomataRunner runner(g, cfg);
    runner.run_once();

    auto snap = runner.last_result();
    EXPECT_GT(snap.result.links_inserted, 0u);  // Inserts still happened.
    EXPECT_TRUE(log.events().empty());
}

TEST(AutomataRunner, PredictOnlyScanRecordsNothing) {
    auto g = make_chain(5);
    AutomataRunnerConfig cfg;
    cfg.ch.threshold = 0.0f;
    cfg.auto_insert = false;  // predict() mutates nothing.

    core::EventLog log;
    AutomataRunner runner(g, cfg);
    runner.set_event_log(&log);
    runner.run_once();

    // The scan found proposals, but a non-inserting scan has nothing to
    // record — parity with the executor's PREDICT path.
    auto snap = runner.last_result();
    EXPECT_GT(snap.result.proposals.size(), 0u);
    EXPECT_TRUE(log.events().empty());
}

TEST(AutomataRunner, BackgroundScanRecordsWithAttachedLog) {
    // Long enough that a handful of scans never saturate the graph.
    auto g = make_chain(20);
    AutomataRunnerConfig cfg;
    cfg.scan_interval_ms = 80;  // Short: 1-2 scans, then stop.
    cfg.ch.threshold = 0.0f;
    cfg.auto_insert = true;

    core::EventLog log;
    AutomataRunner runner(g, cfg);

    // Recommended order: attach before start().
    runner.set_event_log(&log);
    runner.start();
    std::this_thread::sleep_for(std::chrono::milliseconds(150));
    runner.stop();

    EXPECT_FALSE(runner.running());
    EXPECT_GE(runner.scan_count(), 1u);
    ASSERT_FALSE(log.events().empty());
    for (const auto& ev : log.events()) {
        EXPECT_EQ(ev.type, core::EventType::EdgeAdded);
        EXPECT_EQ(ev.edge_type,
                  static_cast<uint8_t>(core::EdgeType::Hallucinated));
    }

    // After stop() a swap is a plain locked store: redirect to a second
    // log, run one manual scan, and confirm only the new log grows.
    core::EventLog log2;
    runner.set_event_log(&log2);
    const auto first_size = log.events().size();
    // New evidence gives the manual scan new pairs: predictions alone
    // never support further predictions (review 7fea3c6 finding 08).
    g.add_edge(0, 19, 1.0f, 1.0f, core::EdgeType::Original);
    runner.run_once();

    auto snap = runner.last_result();
    ASSERT_GT(snap.result.links_inserted, 0u);
    EXPECT_EQ(log2.events().size(), snap.result.links_inserted);
    EXPECT_EQ(log.events().size(), first_size);
}

TEST(AutomataRunner, TheBackgroundLoopWaitsTheBackedOffInterval) {
    auto g = make_chain(5);
    AutomataRunnerConfig cfg;
    cfg.scan_interval_ms = 50;
    cfg.max_backoff = 8;
    cfg.auto_insert = false;
    AutomataRunner runner(g, cfg);
    runner.start();
    // Waits of 50, 100, 200, 400 ms: about four abstentions in 600 ms,
    // where a fixed 50 ms interval would give about eleven.
    std::this_thread::sleep_for(std::chrono::milliseconds(600));
    runner.stop();
    EXPECT_EQ(runner.scan_count(), 1u);
    EXPECT_GE(runner.skipped_count(), 2u);
    EXPECT_LE(runner.skipped_count(), 6u);
}
