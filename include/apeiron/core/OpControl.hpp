// include/apeiron/core/OpControl.hpp
// ============================================================================
// Apeiron — OpControl: stop token and deadline for one operation (spec ARC-03)
// ============================================================================
//
// "Every expensive operator receives a stop token, monotonic deadline,
// scratch ceiling and work counters. Check before allocation, between HNSW
// batches, after each linear solve block, at each filtration grade and at
// most every 4,096 candidate visits inside long loops."
//
// OpControl carries the caller's std::stop_token and a steady-clock
// deadline; both default to "never". Operators call check() at their
// natural boundaries (a source, an outer update, a grade, a pass) and use
// an OpMeter inside long loops, which consults the clock only once per
// kCheckInterval visits.
//
// What a stop means is the operator's contract, not this header's: the
// rule throughout Apeiron is that a stopped operation publishes nothing it
// did not finish. A stopped PREDICT returns no proposals and inserts none;
// a stopped PATHFIND returns no route; a stopped COMMUNITY leaves the
// labels; a stopped HOMOLOGY keeps only the grades it completed (the same
// contract as its edge cap). The reason is always reported.
//
// Work counters stay with each operator (PREDICT's max_work, Physarum's
// iteration count, homology's edge cap): they are deterministic, while a
// deadline is not, so a reproducible run uses the counters.
// ============================================================================

#pragma once

#include <chrono>
#include <cstdint>
#include <stop_token>

namespace apeiron::core {

/// Why an operation stopped early (None = it did not).
enum class StopReason : uint8_t {
    None,       ///< Running, or finished normally
    Cancelled,  ///< The caller requested a stop
    Deadline,   ///< The monotonic deadline passed
};

/// Stable lowercase name ("none", "cancelled", "deadline").
[[nodiscard]] constexpr const char* stop_reason_name(StopReason r) noexcept {
    switch (r) {
    case StopReason::Cancelled: return "cancelled";
    case StopReason::Deadline:  return "deadline";
    case StopReason::None:      break;
    }
    return "none";
}

struct OpControl {
    using Clock = std::chrono::steady_clock;

    /// Visits between clock reads inside a long loop (spec: at most 4,096).
    static constexpr uint32_t kCheckInterval = 4096;

    std::stop_token stop{};                       ///< Default: never requested
    Clock::time_point deadline = Clock::time_point::max();  ///< Default: none

    /// Control that stops after `ms` milliseconds from now (0 = no deadline).
    [[nodiscard]] static OpControl with_deadline_ms(uint64_t ms, std::stop_token token = {}) {
        OpControl c;
        c.stop = std::move(token);
        if (ms > 0) c.deadline = Clock::now() + std::chrono::milliseconds(ms);
        return c;
    }

    /// True when neither a token nor a deadline can ever stop the operation.
    [[nodiscard]] bool unlimited() const noexcept {
        return !stop.stop_possible() && deadline == Clock::time_point::max();
    }

    /// Cancellation first (it is the caller's explicit intent), then time.
    [[nodiscard]] StopReason check() const noexcept {
        if (stop.stop_requested()) return StopReason::Cancelled;
        if (deadline != Clock::time_point::max() && Clock::now() >= deadline) {
            return StopReason::Deadline;
        }
        return StopReason::None;
    }
};

/// Amortized checker for one thread's long loop: tick() is a counter
/// increment, and every kCheckInterval ticks it consults the control. Once
/// stopped it stays stopped.
class OpMeter {
public:
    explicit OpMeter(const OpControl& control) noexcept
        : control_(&control), unlimited_(control.unlimited()) {}

    /// Count one visit; true when the operation must stop.
    [[nodiscard]] bool tick() noexcept {
        if (reason_ != StopReason::None) return true;
        if (unlimited_) return false;
        if (++visits_ < OpControl::kCheckInterval) return false;
        visits_ = 0;
        reason_ = control_->check();
        return reason_ != StopReason::None;
    }

    /// Check now (at a natural boundary), regardless of the visit count.
    [[nodiscard]] bool check_now() noexcept {
        if (reason_ == StopReason::None && !unlimited_) reason_ = control_->check();
        return reason_ != StopReason::None;
    }

    [[nodiscard]] StopReason reason() const noexcept { return reason_; }

private:
    const OpControl* control_;
    bool unlimited_;
    uint32_t visits_ = 0;
    StopReason reason_ = StopReason::None;
};

} // namespace apeiron::core
