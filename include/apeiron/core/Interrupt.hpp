// include/apeiron/core/Interrupt.hpp
// ============================================================================
// Apeiron — Ctrl-C as a stop request for one statement (spec ARC-03)
// ============================================================================
//
// InterruptScope turns SIGINT into a std::stop_token request for the
// duration of one statement:
//
//   - The constructor installs a SIGINT handler and hands out a fresh token
//     (token()); the destructor restores the previous disposition, so at
//     the prompt Ctrl-C keeps its usual meaning.
//   - The handler does only async-signal-safe work: it writes one byte to
//     a pipe. A watcher thread reads it and calls request_stop(), which is
//     not safe inside a handler.
//   - A second Ctrl-C during the same statement restores the default
//     disposition and raises SIGINT again: a statement that never checks
//     its token can still be killed.
//
// One scope at a time per process (scopes do not nest).
// ============================================================================

#pragma once

#include <csignal>
#include <stop_token>
#include <thread>

namespace apeiron::core {

class InterruptScope {
public:
    InterruptScope();
    ~InterruptScope();

    InterruptScope(const InterruptScope&) = delete;
    InterruptScope& operator=(const InterruptScope&) = delete;

    /// The statement's stop token: requested by the first Ctrl-C.
    [[nodiscard]] std::stop_token token() const noexcept { return source_.get_token(); }

    /// True once Ctrl-C was pressed in this scope.
    [[nodiscard]] bool interrupted() const noexcept { return source_.stop_requested(); }

    /// False when the handler or the pipe could not be set up; the scope
    /// then never requests a stop.
    [[nodiscard]] bool active() const noexcept { return active_; }

private:
    std::stop_source source_;
    std::thread watcher_;
    int pipe_[2] = {-1, -1};
    struct sigaction previous_ {};
    bool active_ = false;
};

} // namespace apeiron::core
