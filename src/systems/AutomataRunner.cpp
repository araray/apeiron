// ============================================================================
// Apeiron — AutomataRunner Implementation
// ============================================================================
//
// Background thread that periodically runs Cannistraci-Hebb link prediction
// on the live graph and inserts hallucinated edges.
//
// v0.9.0 — New file.
// ============================================================================

#include "apeiron/systems/AutomataRunner.hpp"

#include <utility>

namespace apeiron::systems {

// ---------------------------------------------------------------------------
// Construction / Destruction
// ---------------------------------------------------------------------------

AutomataRunner::AutomataRunner(core::Graph& graph,
                               const AutomataRunnerConfig& config)
    : graph_(graph),
      config_(config),
      ch_system_(config.ch) {}

AutomataRunner::~AutomataRunner() {
    stop();
}

// ---------------------------------------------------------------------------
// Lifecycle
// ---------------------------------------------------------------------------

void AutomataRunner::start() {
    // Guard against double-start.
    if (thread_.joinable()) return;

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
    return thread_.joinable() && !thread_.get_stop_token().stop_requested();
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

// ---------------------------------------------------------------------------
// Callback
// ---------------------------------------------------------------------------

void AutomataRunner::set_callback(AutomataScanCallback cb) {
    std::lock_guard lock(mu_);
    callback_ = std::move(cb);
}

// ---------------------------------------------------------------------------
// Single scan (public, synchronous)
// ---------------------------------------------------------------------------

void AutomataRunner::run_once() {
    CannistraciHebbResult result;
    if (config_.auto_insert) {
        result = ch_system_.predict_and_insert(graph_);
    } else {
        result = ch_system_.predict(graph_);
    }

    auto now = std::chrono::steady_clock::now();
    auto id  = scan_count_.fetch_add(1, std::memory_order_relaxed) + 1;

    AutomataScanCallback cb_copy;
    {
        std::lock_guard lock(mu_);
        snapshot_.result    = result;
        snapshot_.scan_id   = id;
        snapshot_.timestamp = now;
        cb_copy = callback_;
    }

    if (cb_copy) {
        cb_copy(snapshot_);
    }
}

// ---------------------------------------------------------------------------
// Background loop
// ---------------------------------------------------------------------------

void AutomataRunner::loop(std::stop_token stoken) {
    const auto interval = std::chrono::milliseconds(config_.scan_interval_ms);

    while (!stoken.stop_requested()) {
        run_once();

        // Interruptible sleep: wake early if stop is requested.
        // We split the interval into small chunks for responsive shutdown.
        auto deadline = std::chrono::steady_clock::now() + interval;
        while (std::chrono::steady_clock::now() < deadline) {
            if (stoken.stop_requested()) return;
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
}

}  // namespace apeiron::systems
