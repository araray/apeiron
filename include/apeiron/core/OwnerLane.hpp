// include/apeiron/core/OwnerLane.hpp
// ============================================================================
// Apeiron — OwnerLane: one owner for a live session (spec v1.1 ARC-04, S0)
// ============================================================================
//
// A session's graph, executor and event log are not thread-safe. When a
// dashboard and the IPC server share one session, every reader and writer
// takes the session's OwnerLane first, so exactly one of them touches the
// session at a time:
//
//   - the dashboard's event handling and frame rendering (local owner);
//   - REPL statements after the dashboard drops to the shell;
//   - IPC CommandRequests (remote requests);
//   - IPC snapshot capture, which reads state and the event watermark as
//     one operation, then RELEASES the lane before the expensive force
//     layout, encoding and client I/O.
//
// Admission (S0's "serialized queue with bounded depth"): local acquire()
// always waits its turn. Remote admit() is refused with Busy when
// `max_waiting` requests are already queued, and with Closed once the lane
// is closed — the caller still answers its request exactly once with that
// refusal. close() refuses newcomers, wakes every waiter with Closed and
// waits for the current holder to finish.
//
// Re-entrant per thread: a holder that acquires again (the renderer
// calling a resolver that also guards itself) gets the access at once and
// the lane is released when the outermost Access ends. Holders must not
// block on another thread that needs the lane.
//
// Header-only and dependency-free so core, ipc and the CLI can share it.
// ============================================================================

#pragma once

#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <thread>
#include <utility>

namespace apeiron::core {

class OwnerLane {
public:
    /// Outcome of a remote admission.
    enum class Admission : uint8_t {
        Granted,  ///< The returned Access holds the lane
        Busy,     ///< Too many requests already waiting; not run
        Closed,   ///< The lane is closed (shutdown); not run
    };

    /// RAII holder of the lane. Empty (operator bool false) when refused.
    class Access {
    public:
        Access() = default;
        Access(const Access&) = delete;
        Access& operator=(const Access&) = delete;
        Access(Access&& o) noexcept : lane_(std::exchange(o.lane_, nullptr)) {}
        Access& operator=(Access&& o) noexcept {
            if (this != &o) {
                reset();
                lane_ = std::exchange(o.lane_, nullptr);
            }
            return *this;
        }
        ~Access() { reset(); }

        explicit operator bool() const noexcept { return lane_ != nullptr; }

        /// Release early.
        void reset() noexcept {
            if (lane_) std::exchange(lane_, nullptr)->release();
        }

    private:
        friend class OwnerLane;
        explicit Access(OwnerLane* lane) noexcept : lane_(lane) {}
        OwnerLane* lane_ = nullptr;
    };

    explicit OwnerLane(std::size_t max_waiting = 16) noexcept
        : max_waiting_(max_waiting) {}

    OwnerLane(const OwnerLane&) = delete;
    OwnerLane& operator=(const OwnerLane&) = delete;

    /// Local owner: wait for the lane. Empty only once the lane is closed.
    [[nodiscard]] Access acquire() {
        std::unique_lock<std::mutex> lock(mutex_);
        return enter(lock, /*bounded=*/false).second;
    }

    /// Remote request: refused when the queue is full or the lane closed.
    [[nodiscard]] std::pair<Admission, Access> admit() {
        std::unique_lock<std::mutex> lock(mutex_);
        return enter(lock, /*bounded=*/true);
    }

    /// Refuse new admissions, wake waiters (they get Closed) and wait for
    /// the current holder to release. Called by a holder, it returns
    /// without waiting for itself.
    void close() {
        std::unique_lock<std::mutex> lock(mutex_);
        closed_ = true;
        cv_.notify_all();
        if (owner_ == std::this_thread::get_id()) return;
        cv_.wait(lock, [this] { return depth_ == 0; });
    }

    [[nodiscard]] bool closed() const {
        std::lock_guard<std::mutex> lock(mutex_);
        return closed_;
    }

    /// Requests currently waiting (tests and diagnostics).
    [[nodiscard]] std::size_t waiting() const {
        std::lock_guard<std::mutex> lock(mutex_);
        return waiting_;
    }

    /// Accesses granted so far (outermost acquisitions; tests).
    [[nodiscard]] uint64_t granted() const {
        std::lock_guard<std::mutex> lock(mutex_);
        return granted_;
    }

private:
    std::pair<Admission, Access> enter(std::unique_lock<std::mutex>& lock, bool bounded) {
        const auto self = std::this_thread::get_id();
        if (depth_ > 0 && owner_ == self) {  // re-entrant
            ++depth_;
            return {Admission::Granted, Access(this)};
        }
        if (closed_) return {Admission::Closed, Access{}};
        if (bounded && waiting_ >= max_waiting_ && depth_ > 0) {
            return {Admission::Busy, Access{}};
        }
        ++waiting_;
        cv_.wait(lock, [this] { return depth_ == 0 || closed_; });
        --waiting_;
        if (closed_) return {Admission::Closed, Access{}};
        owner_ = self;
        depth_ = 1;
        ++granted_;
        return {Admission::Granted, Access(this)};
    }

    void release() noexcept {
        std::lock_guard<std::mutex> lock(mutex_);
        if (depth_ > 0 && --depth_ == 0) {
            owner_ = std::thread::id{};
            cv_.notify_all();
        }
    }

    mutable std::mutex mutex_;
    std::condition_variable cv_;
    std::thread::id owner_{};
    unsigned depth_ = 0;
    std::size_t waiting_ = 0;
    std::size_t max_waiting_;
    uint64_t granted_ = 0;
    bool closed_ = false;
};

} // namespace apeiron::core
