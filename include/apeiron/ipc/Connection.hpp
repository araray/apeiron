// include/apeiron/ipc/Connection.hpp
// ============================================================================
// Apeiron — IPC transport abstraction (Tier-3, viz spec §6.1)
// ============================================================================
//
// One byte-stream contract behind every engine<->viz transport: send a span,
// receive whatever arrived within a bounded wait, ask whether the peer is
// still there. Wire framing (§6.2) is layered on top by Protocol.hpp —
// a Connection itself only moves raw bytes.
//
// Unix domain sockets carry Linux/macOS. Named pipes are the Windows
// counterpart and are declared only under _WIN32: on other platforms
// the classes do not exist, so portable code never sees a stub that
// cannot work (the Win32 declarations themselves still throw — the
// pipe I/O paths are future platform work, tracked in the gap log).
//
// Implementations wrap raw OS descriptors and are not thread-safe: each
// connection is created, polled and closed by exactly one owner (the
// engine's server thread or the viz main loop).
//
// ============================================================================

#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace apeiron::ipc {

/// Byte-stream transport (viz spec §6.1).
class Connection {
public:
    virtual ~Connection() = default;

    /// Writes the whole span (looping over short writes). Returns false
    /// when the peer is gone or the OS reports an error.
    virtual bool send(std::span<const std::byte> data) = 0;

    /// Reads whatever has arrived, waiting up to timeout_ms for the first
    /// byte. An empty result means "nothing arrived in time"; pair it
    /// with is_connected() to tell a quiet peer from a closed one.
    virtual std::vector<std::byte> receive(uint32_t timeout_ms = 100) = 0;

    virtual bool is_connected() const = 0;
};

/// Listening Unix-domain socket. The Connection face addresses the most
/// recently accepted client; accept_connection() additionally hands the
/// caller a dedicated wrapper sharing that client, so the engine's
/// multi-client server can keep a registry of independent Connections
/// served by a single listener.
class UnixSocketServer : public Connection {
public:
    /// Binds and listens on path (a stale socket file left by a dead
    /// engine is unlinked first). Throws std::runtime_error when the
    /// socket cannot be established.
    explicit UnixSocketServer(std::string path, int backlog = 8);
    ~UnixSocketServer() override;

    UnixSocketServer(const UnixSocketServer&) = delete;
    UnixSocketServer& operator=(const UnixSocketServer&) = delete;

    bool is_listening() const noexcept;

    /// Waits up to timeout_ms for a pending client. Returns a connected
    /// wrapper (sharing the accepted socket through a duplicated
    /// descriptor) or nullptr on timeout. The server keeps its own
    /// handle, so its own send/receive keep addressing this client.
    std::unique_ptr<class UnixSocketClient>
    accept_connection(uint32_t timeout_ms = 100);

    bool send(std::span<const std::byte> data) override;
    std::vector<std::byte> receive(uint32_t timeout_ms = 100) override;
    bool is_connected() const override;

    /// Drops the held client; the listener stays up for reconnects
    /// (§6.4 step 4: the engine keeps running either way).
    void close_client() noexcept;

private:
    std::string path_;
    int listen_fd_ = -1;
    int client_fd_ = -1;
};

/// Connected client end of a Unix-domain socket. Construction against a
/// live listener retries briefly (the engine may still be binding), so
/// viz startup and reconnects tolerate a small startup race.
class UnixSocketClient : public Connection {
public:
    /// Connects to the server listening at path.
    explicit UnixSocketClient(std::string path);
    ~UnixSocketClient() override;

    UnixSocketClient(const UnixSocketClient&) = delete;
    UnixSocketClient& operator=(const UnixSocketClient&) = delete;

    bool send(std::span<const std::byte> data) override;
    std::vector<std::byte> receive(uint32_t timeout_ms = 100) override;
    bool is_connected() const override;

    /// Closes the socket; a later construction reconnects fresh
    /// (viz-side reconnect, §6.4 step 4).
    void disconnect() noexcept;

private:
    friend class UnixSocketServer;
    UnixSocketClient(int connected_fd, std::string path);

    std::string path_;
    int fd_ = -1;
};

#ifdef _WIN32
/// Windows named-pipe counterparts (§6.1). Declared so the class set
/// matches the spec on Win32 toolchains; the I/O paths are not
/// implemented yet — every operation throws.
class NamedPipeServer : public Connection {
public:
    explicit NamedPipeServer(std::string path);
    bool send(std::span<const std::byte> data) override;
    std::vector<std::byte> receive(uint32_t timeout_ms = 100) override;
    bool is_connected() const override;
};

class NamedPipeClient : public Connection {
public:
    explicit NamedPipeClient(std::string path);
    bool send(std::span<const std::byte> data) override;
    std::vector<std::byte> receive(uint32_t timeout_ms = 100) override;
    bool is_connected() const override;
};
#endif

} // namespace apeiron::ipc
