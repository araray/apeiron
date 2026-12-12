// src/ipc/UnixConnection.cpp
// ============================================================================
// Apeiron — Unix-domain socket transport (Tier-3, viz spec §6.1)
// ============================================================================
//
// POSIX implementation of the Connection contract: a listening server
// (bind/listen/accept) and a connecting client, both with bounded-wait
// polling on receive. Writes loop over short writes and never raise
// SIGPIPE (MSG_NOSIGNAL on Linux, SO_NOSIGPIPE on macOS). The server
// unlinks a stale socket file before binding and removes its own file on
// shutdown; the client retries briefly against a listener that may still
// be coming up.
//
// Wave-11: this TU also defines the POSIX halves of the platform
// factories in Connection.hpp (make_server_listener /
// make_client_connection). Everything below the Connection.hpp include
// is _WIN32-excluded: a Windows toolchain compiles this file as the
// header alone (the factories bind WinConnection.cpp instead), which
// keeps the translation unit non-empty there.
//
// ============================================================================

#include "apeiron/ipc/Connection.hpp"

#ifndef _WIN32

#include <cerrno>
#include <chrono>
#include <cstring>
#include <stdexcept>
#include <thread>
#include <utility>

#include <poll.h>
#include <sys/socket.h>
#include <sys/un.h>
#include <unistd.h>

#ifdef SO_NOSIGPIPE
#include <netinet/in.h>
#endif

namespace apeiron::ipc {

namespace {

constexpr std::size_t kReceiveChunk = 64 * 1024;

/// True when the descriptor is readable (or hangup/error) within the
/// timeout, false on timeout or bad descriptor. A signal landing mid-
/// poll re-arms with the time still owed instead of surfacing as a
/// bogus timeout (the engine's console handlers do raise signals).
[[nodiscard]] bool wait_readable(int fd, uint32_t timeout_ms)
{
    if (fd < 0) return false;
    const auto deadline = std::chrono::steady_clock::now() +
                         std::chrono::milliseconds(timeout_ms);
    for (;;) {
        const auto remaining_ms = std::chrono::duration_cast<
            std::chrono::milliseconds>(deadline -
            std::chrono::steady_clock::now())
            .count();
        int wait_ms = 0;
        if (remaining_ms > 0) {
            // poll() takes an int; clamp the u32 budget to the largest
            // wait it can express.
            wait_ms = remaining_ms > 0x7FFF'FFFF
                          ? 0x7FFF'FFFF
                          : static_cast<int>(remaining_ms);
        }
        ::pollfd pfd{};
        pfd.fd = fd;
        pfd.events = POLLIN;
        const int ready = ::poll(&pfd, 1, wait_ms);
        if (ready > 0) {
            return (pfd.revents & (POLLIN | POLLERR | POLLHUP)) != 0;
        }
        if (ready == 0 || errno != EINTR) return false;  // timed out / hard error
    }
}

/// Suppresses SIGPIPE-as-signal on platforms where the socket option
/// exists (macOS); Linux uses MSG_NOSIGNAL per-send instead.
void quiet_pipe_signals(int fd)
{
#ifdef SO_NOSIGPIPE
    int one = 1;
    ::setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &one, sizeof one);
#else
    (void)fd;
#endif
}

[[nodiscard]] bool write_all(int fd, std::span<const std::byte> data)
{
    std::size_t sent = 0;
    while (sent < data.size()) {
        const auto* cursor = reinterpret_cast<const char*>(data.data()) + sent;
        const auto remaining = data.size() - sent;
        const auto chunk =
            static_cast<std::size_t>(remaining) > 0x7FFF'FFFFull
                ? 0x7FFF'FFFFull
                : remaining;
        const ssize_t n =
#ifdef MSG_NOSIGNAL
            ::send(fd, cursor, chunk, MSG_NOSIGNAL);
#else
            ::send(fd, cursor, chunk, 0);
#endif
        if (n > 0) {
            sent += static_cast<std::size_t>(n);
            continue;
        }
        if (n < 0 && errno == EINTR) continue;
        return false;  // EPIPE, ECONNRESET, or a hard error
    }
    return true;
}

/// One bounded read: waits up to timeout_ms for the first byte, then
/// returns whatever arrived. An empty result means timeout (fd alive) or
/// peer-closed (fd reset to -1).
[[nodiscard]] std::vector<std::byte> read_chunk(int& fd,
                                               uint32_t timeout_ms)
{
    if (fd < 0) return {};
    if (!wait_readable(fd, timeout_ms)) return {};

    // A landing zone reused across calls: recv() needs its full chunk
    // size every time, and re-zeroing 64 KiB per poll would dominate the
    // small-frame hot path (§6.5 throughput budget), so the scratch
    // keeps its storage for the thread instead.
    thread_local std::vector<std::byte> scratch(kReceiveChunk);
    ssize_t n = ::recv(fd, scratch.data(), kReceiveChunk, 0);
    while (n < 0 && errno == EINTR) {
        // poll() already vouched for readability; a signal merely
        // interrupted the attempt, so take the bytes that are there.
        n = ::recv(fd, scratch.data(), kReceiveChunk, 0);
    }
    if (n > 0) {
        const auto* first = scratch.data();
        return std::vector<std::byte>(first,
                                     first + static_cast<std::size_t>(n));
    }
    if (n == 0 || (n < 0 && errno != EAGAIN)) {
        // Peer closed (graceful EOF or reset): drop our side too.
        ::close(fd);
        fd = -1;
    }
    return {};
}

} // namespace

// ---- UnixSocketClient --------------------------------------------------------

UnixSocketClient::UnixSocketClient(std::string path) : path_(std::move(path))
{
    // The engine may still be binding its listener (viz startup race, or a
    // reconnect right after an engine restart): retry briefly before
    // giving up.
    constexpr int kMaxAttempts = 50;
    for (int attempt = 0; attempt < kMaxAttempts; ++attempt) {
        const int fd = ::socket(AF_UNIX, SOCK_STREAM, 0);
        if (fd < 0) break;

        ::sockaddr_un addr{};
        addr.sun_family = AF_UNIX;
        if (path_.size() >= sizeof addr.sun_path) {
            ::close(fd);
            throw std::runtime_error(
                "ipc::UnixSocketClient: socket path too long: '" + path_ +
                "'");
        }
        std::memcpy(addr.sun_path, path_.c_str(), path_.size() + 1);

        if (::connect(fd, reinterpret_cast<const ::sockaddr*>(&addr),
                      sizeof addr) == 0) {
            fd_ = fd;
            quiet_pipe_signals(fd_);
            return;
        }
        const int saved_errno = errno;
        ::close(fd);
        if (saved_errno != ENOENT && saved_errno != ECONNREFUSED) break;
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    throw std::runtime_error("ipc::UnixSocketClient: cannot connect to '" +
                            path_ + "'");
}

UnixSocketClient::UnixSocketClient(int connected_fd, std::string path)
    : path_(std::move(path)), fd_(connected_fd)
{
    quiet_pipe_signals(fd_);
}

UnixSocketClient::~UnixSocketClient()
{
    disconnect();
}

bool UnixSocketClient::send(std::span<const std::byte> data)
{
    if (fd_ < 0) return false;
    if (data.empty()) return true;
    if (!write_all(fd_, data)) {
        ::close(fd_);
        fd_ = -1;
        return false;
    }
    return true;
}

std::vector<std::byte> UnixSocketClient::receive(uint32_t timeout_ms)
{
    return read_chunk(fd_, timeout_ms);
}

bool UnixSocketClient::is_connected() const
{
    return fd_ >= 0;
}

void UnixSocketClient::disconnect() noexcept
{
    if (fd_ >= 0) {
        ::close(fd_);
        fd_ = -1;
    }
}

// ---- UnixSocketServer --------------------------------------------------------

std::unique_ptr<Connection>
UnixSocketServer::accept(uint32_t timeout_ms)
{
    // The portable face of accept_connection(): the same accepted
    // wrapper, up-converted to the Connection holder (safe here, with
    // UnixSocketClient complete).
    return accept_connection(timeout_ms);
}

UnixSocketServer::UnixSocketServer(std::string path, int backlog)
    : path_(std::move(path))
{
    const int fd = ::socket(AF_UNIX, SOCK_STREAM, 0);
    if (fd < 0) {
        throw std::runtime_error(
            "ipc::UnixSocketServer: cannot create socket");
    }

    ::sockaddr_un addr{};
    addr.sun_family = AF_UNIX;
    if (path_.size() >= sizeof addr.sun_path) {
        ::close(fd);
        throw std::runtime_error(
            "ipc::UnixSocketServer: socket path too long: '" + path_ +
            "'");
    }
    std::memcpy(addr.sun_path, path_.c_str(), path_.size() + 1);

    // A socket file left over from a dead engine is not an error —
    // unlink it and bind our own.
    ::unlink(path_.c_str());

    if (::bind(fd, reinterpret_cast<const ::sockaddr*>(&addr),
               sizeof addr) != 0 ||
        ::listen(fd, backlog) != 0) {
        const int saved_errno = errno;
        ::close(fd);
        ::unlink(path_.c_str());
        throw std::runtime_error(
            "ipc::UnixSocketServer: cannot listen on '" + path_ +
            "': errno " + std::to_string(saved_errno));
    }
    listen_fd_ = fd;
}

UnixSocketServer::~UnixSocketServer()
{
    close_client();
    if (listen_fd_ >= 0) {
        ::close(listen_fd_);
        listen_fd_ = -1;
    }
    if (!path_.empty()) {
        ::unlink(path_.c_str());
    }
}

bool UnixSocketServer::is_listening() const noexcept
{
    return listen_fd_ >= 0;
}

std::unique_ptr<UnixSocketClient>
UnixSocketServer::accept_connection(uint32_t timeout_ms)
{
    if (listen_fd_ < 0 || !wait_readable(listen_fd_, timeout_ms)) {
        return nullptr;
    }
    const int accepted = ::accept(listen_fd_, nullptr, nullptr);
    if (accepted < 0) {
        return nullptr;
    }
    quiet_pipe_signals(accepted);

    // The wrapper gets its own descriptor for the same socket, so the
    // server's Connection face and the registry entry stay independent.
    const int duplicate = ::dup(accepted);
    if (duplicate < 0) {
        ::close(accepted);
        return nullptr;
    }

    if (client_fd_ >= 0) {
        ::close(client_fd_);
    }
    client_fd_ = accepted;
    return std::unique_ptr<UnixSocketClient>(
        new UnixSocketClient(duplicate, path_));
}

bool UnixSocketServer::send(std::span<const std::byte> data)
{
    if (client_fd_ < 0) return false;
    if (data.empty()) return true;
    if (!write_all(client_fd_, data)) {
        ::close(client_fd_);
        client_fd_ = -1;
        return false;
    }
    return true;
}

std::vector<std::byte> UnixSocketServer::receive(uint32_t timeout_ms)
{
    return read_chunk(client_fd_, timeout_ms);
}

bool UnixSocketServer::is_connected() const
{
    return client_fd_ >= 0;
}

void UnixSocketServer::close_client() noexcept
{
    if (client_fd_ >= 0) {
        ::close(client_fd_);
        client_fd_ = -1;
    }
}

// ---- Platform factories (§6.1, POSIX half) -------------------------------------

std::unique_ptr<ConnectionServer> make_server_listener(std::string path)
{
    return std::make_unique<UnixSocketServer>(std::move(path));
}

std::unique_ptr<Connection> make_client_connection(std::string path)
{
    return std::make_unique<UnixSocketClient>(std::move(path));
}

} // namespace apeiron::ipc

#endif // !_WIN32
