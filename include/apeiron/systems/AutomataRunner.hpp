// ============================================================================
// Apeiron — AutomataRunner: Background Cannistraci-Hebb Link Prediction
// ============================================================================
//
// The spec (§2.3.1) states that the CH automata "continuously runs in the
// background".  This component wraps CannistraciHebbSystem in an std::jthread
// with a configurable scan interval, feeding predicted links back into the
// live Graph as EdgeType::Hallucinated edges.
//
// Thread-safety contract:
//   - The runner holds a std::mutex that serialises each scan: the
//     background loop and user run_once() calls never interleave scans.
//   - Callers may read scan results (last_result()) at any time; a copy
//     is returned under the lock.
//   - Scan callbacks are invoked without the lock held, on a snapshot
//     copy, so they may call back into the runner (e.g. last_result()).
//   - The attached EventLog pointer is stored under the same mutex and
//     copied into a local inside the locked scan section, so event
//     recording is serialized against user calls exactly like the scan
//     itself (set_event_log() before start() is the recommended order,
//     but the lock makes a mid-run swap safe too).
//   - The Graph& reference must remain valid for the runner's lifetime.
//     Concurrent reads of the graph by other threads are safe (Graph's
//     adjacency list is append-only for add_edge); however, graph mutation
//     by other threads while a scan is in progress is *not* protected.
//     In practice the runner is the only writer during background scans.
//
// Lifecycle:
//   1. Construct with Graph&, config, interval.
//   2. Call start() to launch the background jthread.
//   3. Call stop() (or destroy) to request cancellation and join.
//
// v0.9.0 — New file.
// ============================================================================

#pragma once

#include "apeiron/core/EventLog.hpp"
#include "apeiron/core/Graph.hpp"
#include "apeiron/systems/CannistraciHebb.hpp"

#include <atomic>
#include <chrono>
#include <cstdint>
#include <functional>
#include <mutex>
#include <stop_token>
#include <thread>

namespace apeiron::systems {

// ---------------------------------------------------------------------------
// Configuration
// ---------------------------------------------------------------------------

struct AutomataRunnerConfig {
    /// Milliseconds between successive CH scans.
    uint32_t scan_interval_ms = 1000;

    /// CH parameters forwarded to CannistraciHebbSystem.
    CannistraciHebbConfig ch = {};

    /// If true, predicted links are inserted into the graph. Off by default
    /// (spec EVO-03: new sessions default to proposals); true is the old
    /// behaviour, kept for compatibility.
    bool auto_insert = false;

    /// Longest wait, as a multiple of scan_interval_ms, while scans keep
    /// finding the graph unchanged (spec Part 10, "skip compute and back
    /// off"). 1 never backs off.
    uint32_t max_backoff = 8;
};

// ---------------------------------------------------------------------------
// Scan result snapshot (returned under lock)
// ---------------------------------------------------------------------------

struct AutomataSnapshot {
    CannistraciHebbResult result;   ///< Most recent CH result.
    uint64_t              scan_id = 0;  ///< Monotonically increasing scan counter.
    std::chrono::steady_clock::time_point timestamp;
    uint64_t              revision = 0; ///< Graph revision the result scored
};

// ---------------------------------------------------------------------------
// Optional callback invoked after each scan (on the runner thread).
// ---------------------------------------------------------------------------

using AutomataScanCallback = std::function<void(const AutomataSnapshot&)>;

// ---------------------------------------------------------------------------
// AutomataRunner
// ---------------------------------------------------------------------------

class AutomataRunner {
public:
    /// Construct (does NOT start the background thread).
    ///
    /// @param graph      Mutable reference — the runner inserts hallucinated edges.
    /// @param config     Runner + CH configuration.
    explicit AutomataRunner(core::Graph& graph,
                            const AutomataRunnerConfig& config = {});

    ~AutomataRunner();

    // Non-copyable, non-movable (owns a jthread).
    AutomataRunner(const AutomataRunner&) = delete;
    AutomataRunner& operator=(const AutomataRunner&) = delete;
    AutomataRunner(AutomataRunner&&) = delete;
    AutomataRunner& operator=(AutomataRunner&&) = delete;

    // -----------------------------------------------------------------------
    // Lifecycle
    // -----------------------------------------------------------------------

    /// Launch the background scan thread.  No-op if already running.
    void start();

    /// Request stop and join.  Safe to call multiple times.
    void stop();

    /// @return true from start() until the background thread has exited
    /// (stop() joins, so it is false once stop() returns).
    [[nodiscard]] bool running() const noexcept;

    // -----------------------------------------------------------------------
    // Results
    // -----------------------------------------------------------------------

    /// Thread-safe copy of the latest scan result.
    [[nodiscard]] AutomataSnapshot last_result() const;

    /// Total number of completed scans since construction (atomic read).
    [[nodiscard]] uint64_t scan_count() const noexcept;

    /// Scans abstained from because the graph was unchanged since the last
    /// completed one: its result stands (spec Part 10, coalescing runner).
    [[nodiscard]] uint64_t skipped_count() const noexcept;

    /// The current wait between background scans: scan_interval_ms, doubled
    /// after each abstention up to max_backoff times it, reset by a change.
    [[nodiscard]] uint32_t current_interval_ms() const noexcept;

    // -----------------------------------------------------------------------
    // Callbacks
    // -----------------------------------------------------------------------

    /// Register a callback invoked on the runner thread after each
    /// completed scan (not after an abstention).
    void set_callback(AutomataScanCallback cb);

    // -----------------------------------------------------------------------
    // Event recording (viz spec §5.5)
    // -----------------------------------------------------------------------

    /// Attach the EventLog that scans record graph-evolution events
    /// into: with auto_insert on, each scan appends one EdgeAdded per
    /// inserted hallucinated link.  Pass nullptr to detach.
    ///
    /// The log must outlive the runner (or be detached before it dies).
    /// The runner is the only graph writer during background scans, so it
    /// is also the only EdgeAdded recorder for those mutations — the
    /// executor-driven PREDICT path records its own inserts through
    /// ExecutorContext into the same log.
    void set_event_log(core::EventLog* log);

    // -----------------------------------------------------------------------
    // Configuration
    // -----------------------------------------------------------------------

    [[nodiscard]] const AutomataRunnerConfig& config() const noexcept { return config_; }

    /// Run exactly one scan synchronously (on the calling thread).
    /// Useful for testing without starting the background thread.
    ///
    /// With auto_insert on, the scan passes the attached log into
    /// predict_and_insert(), recording one EdgeAdded per inserted link.
    /// The plain predict() path (auto_insert off) mutates nothing and
    /// therefore records nothing, log or no log.
    void run_once();

private:
    core::Graph&          graph_;
    AutomataRunnerConfig  config_;
    CannistraciHebbSystem ch_system_;

    mutable std::mutex    mu_;
    AutomataSnapshot      snapshot_;
    std::atomic<uint64_t> scan_count_{0};
    std::atomic<uint64_t> skipped_{0};
    std::atomic<uint32_t> interval_ms_{0};
    bool                  scanned_{false};  ///< guarded by mu_
    std::atomic<bool>     running_{false};
    AutomataScanCallback  callback_;

    /// EventLog for viz replay (§5.5); guarded by mu_ like callback_.
    core::EventLog*       event_log_{nullptr};

    std::jthread          thread_;

    /// Main loop executed on the jthread.
    void loop(std::stop_token stoken);
};

}  // namespace apeiron::systems
