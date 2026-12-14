// src/core/Interrupt.cpp
// ============================================================================
// Apeiron — Ctrl-C as a stop request for one statement. See Interrupt.hpp.
// ============================================================================

#include "apeiron/core/Interrupt.hpp"

#include <atomic>
#include <cerrno>

#include <fcntl.h>
#include <unistd.h>

namespace apeiron::core {

namespace {

// The handler's whole world: the pipe's write end and a press count.
std::atomic<int> g_write_fd{-1};
std::atomic<int> g_presses{0};

constexpr char kInterrupt = 'i';
constexpr char kClose = 'c';

extern "C" void on_sigint(int)
{
    const int saved = errno;
    if (g_presses.fetch_add(1) >= 1) {
        // Second press: the default action (terminate) after all.
        std::signal(SIGINT, SIG_DFL);
        std::raise(SIGINT);
    } else {
        const int fd = g_write_fd.load();
        if (fd >= 0) {
            const char byte = kInterrupt;
            (void)!::write(fd, &byte, 1);
        }
    }
    errno = saved;
}

} // namespace

InterruptScope::InterruptScope()
{
    if (::pipe(pipe_) != 0) return;
    ::fcntl(pipe_[0], F_SETFD, FD_CLOEXEC);
    ::fcntl(pipe_[1], F_SETFD, FD_CLOEXEC);
    g_presses.store(0);
    g_write_fd.store(pipe_[1]);
    watcher_ = std::thread([this] {
        char byte = 0;
        while (true) {
            const ssize_t got = ::read(pipe_[0], &byte, 1);
            if (got < 0 && errno == EINTR) continue;
            if (got <= 0 || byte == kClose) return;
            source_.request_stop();
        }
    });
    struct sigaction sa {};
    sa.sa_handler = on_sigint;
    sigemptyset(&sa.sa_mask);
    sa.sa_flags = SA_RESTART;
    active_ = ::sigaction(SIGINT, &sa, &previous_) == 0;
}

InterruptScope::~InterruptScope()
{
    if (active_) ::sigaction(SIGINT, &previous_, nullptr);
    g_write_fd.store(-1);
    if (watcher_.joinable()) {
        const char byte = kClose;
        (void)!::write(pipe_[1], &byte, 1);
        watcher_.join();
    }
    if (pipe_[0] >= 0) ::close(pipe_[0]);
    if (pipe_[1] >= 0) ::close(pipe_[1]);
}

} // namespace apeiron::core
