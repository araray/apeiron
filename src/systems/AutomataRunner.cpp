// ============================================================================
// Apeiron — AutomataRunner Implementation
// ============================================================================
//
// Background thread that periodically runs Cannistraci-Hebb link prediction
// on the live graph. By default it only proposes (spec EVO-03); with
// auto_insert it inserts hallucinated edges and records one EdgeAdded event
// per inserted link into an optional EventLog (viz spec §5.5). A scan of an
// unchanged graph is skipped and the loop backs off (spec Part 10).
//
// v0.9.0 — New file.
// ============================================================================

#include "apeiron/systems/AutomataRunner.hpp"

#include <algorithm>
#include <cstdint>
#include <utility>

namespace apeiron::systems {

// ---------------------------------------------------------------------------
// Construction / Destruction
// ---------------------------------------------------------------------------

AutomataRunner::AutomataRunner(core::Graph& graph,
                               const AutomataRunnerConfig& config)
    : graph_(graph),
      config_(config),
      ch_system_(config.ch),
      interval_ms_(config.scan_interval_ms) {}

AutomataRunner::~AutomataRunner() {
    stop();
}

// ---------------------------------------------------------------------------
// Lifecycle
// ---------------------------------------------------------------------------

void AutomataRunner::start() {
    // Guard against double-start.
    if (thread_.joinable()) return;

    running_.store(true, std::memory_order_release);
    thread_ = std::jthread([this](std::stop_token stoken) {
        loop(std::move(stoken));
    });
}

void AutomataRunner::stop() {
    if (thread_.joinable()) {
        thread_.request_stop();
        thread_.join();
    }
}

bool AutomataRunner::running() const noexcept {
    return running_.load(std::memory_order_acquire);
}

// ---------------------------------------------------------------------------
// Results
// ---------------------------------------------------------------------------

AutomataSnapshot AutomataRunner::last_result() const {
    std::lock_guard lock(mu_);
    return snapshot_;
}

uint64_t AutomataRunner::scan_count() const noexcept {
    return scan_count_.load(std::memory_order_relaxed);
}

uint64_t AutomataRunner::skipped_count() const noexcept {
    return skipped_.load(std::memory_order_relaxed);
}

uint32_t AutomataRunner::current_interval_ms() const noexcept {
    return interval_ms_.load(std::memory_order_relaxed);
}

// ---------------------------------------------------------------------------
// Callback
// ---------------------------------------------------------------------------

void AutomataRunner::set_callback(AutomataScanCallback cb) {
    std::lock_guard lock(mu_);
    callback_ = std::move(cb);
}

// ---------------------------------------------------------------------------
// Event log (viz spec §5.5)
// ---------------------------------------------------------------------------

void AutomataRunner::set_event_log(core::EventLog* log) {
    std::lock_guard lock(mu_);
    event_log_ = log;
}

// ---------------------------------------------------------------------------
// Single scan (public, synchronous)
// ---------------------------------------------------------------------------

void AutomataRunner::run_once() {
    AutomataSnapshot local;
    AutomataScanCallback cb_copy;
    {
        // Serialize the entire scan: the background loop and user calls
        // must not interleave CH scans over the same Graph.  The log
        // pointer is copied under the same lock so a concurrent
        // set_event_log() cannot detach the log mid-scan.
        std::unique_lock lock(mu_);
        core::EventLog* log = event_log_;

        // Equal revisions of one graph mean equal content (ARC-01), so the
        // last result is the answer: abstain and back off.
        if (scanned_ && graph_.revision() == snapshot_.revision) {
            skipped_.fetch_add(1, std::memory_order_relaxed);
            const uint64_t cap = uint64_t(config_.scan_interval_ms) * std::max<uint32_t>(1, config_.max_backoff);
            const uint64_t next = std::min<uint64_t>(cap, uint64_t(interval_ms_.load()) * 2);
            interval_ms_.store(static_cast<uint32_t>(std::min<uint64_t>(next, UINT32_MAX)));
            return;
        }
        interval_ms_.store(config_.scan_interval_ms);

        CannistraciHebbResult result;
        if (config_.auto_insert) {
            result = ch_system_.predict_and_insert(graph_, log);
        } else {
            // Read-only scan: nothing is inserted, so there is nothing
            // to record — parity with the executor's PREDICT, which
            // only records on insert.
            result = ch_system_.predict(graph_);
        }

        local.result    = std::move(result);
        local.scan_id   = scan_count_.fetch_add(1, std::memory_order_relaxed) + 1;
        local.timestamp = std::chrono::steady_clock::now();
        // After an insert the graph moved on: the next scan reads it.
        local.revision  = graph_.revision();
        scanned_ = true;

        snapshot_ = local;
        cb_copy   = callback_;
    }

    // Callback runs outside the lock, on the local copy — never the
    // member snapshot, which another scan may overwrite meanwhile.
    if (cb_copy) {
        cb_copy(local);
    }
}

// ---------------------------------------------------------------------------
// Background loop
// ---------------------------------------------------------------------------

void AutomataRunner::loop(std::stop_token stoken) {
    while (!stoken.stop_requested()) {
        run_once();
        const auto interval = std::chrono::milliseconds(interval_ms_.load());

        // Interruptible sleep: wake early if stop is requested.
        // We split the interval into small chunks for responsive shutdown.
        auto deadline = std::chrono::steady_clock::now() + interval;
        while (std::chrono::steady_clock::now() < deadline) {
            if (stoken.stop_requested()) {
                running_.store(false, std::memory_order_release);
                return;
            }
            // Sleep in 50ms increments for responsive cancellation.
            auto remaining = deadline - std::chrono::steady_clock::now();
            auto chunk = std::chrono::duration_cast<decltype(remaining)>(
                            std::chrono::milliseconds(50));
            auto sleep_time = std::min(remaining, chunk);
            if (sleep_time.count() > 0) {
                std::this_thread::sleep_for(sleep_time);
            }
        }
    }
    running_.store(false, std::memory_order_release);
}

}  // namespace apeiron::systems
