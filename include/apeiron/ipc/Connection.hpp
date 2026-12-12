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
// Platform split (§6.1): Unix-domain sockets carry Linux/macOS, named
// pipes carry Windows. Three portable seams keep that split invisible
// to the holders (IpcClient, IpcServer), which then compile
// identically everywhere and never name a platform class:
//
//   Connection        — the byte-stream face both sides talk to;
//   ConnectionServer  — the listener face (bounded accept + client
//                       drop), the shape UnixSocketServer always had;
//   make_client_connection() / make_server_listener() — the platform
//                       factories: POSIX hands back the Unix-domain
//                       pair, _WIN32 the named-pipe pair.
//
// The named-pipe pair (src/ipc/WinConnection.cpp, wave-11) mirrors the
// Unix semantics handle-for-handle — a multi-instance listener with a
// bounded accept, a client with a brief startup-race retry, peek-based
// bounded receive, looping short sends — but its RUNTIME BEHAVIOR IS
// UNVERIFIED: this tree builds and runs its battery on POSIX only, so
// the Win32 paths are compile-verified (mingw) and nothing more until
// a Windows host runs the tests.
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

/// Listening half of the platform transport (viz spec §6.1): what the
/// engine's server holds. Its own Connection face addresses the most
/// recently accepted client; accept() additionally hands the caller a
/// wrapper behind the portable base, so the engine's multi-client
/// server keeps a registry of independent Connections served by a
/// single listener.
class ConnectionServer : public Connection {
public:
    /// Waits up to timeout_ms for a pending client. Returns nullptr
    /// on timeout. The server keeps its own face, so its own
    /// send/receive keep addressing this client.
    [[nodiscard]] virtual std::unique_ptr<Connection>
    accept(uint32_t timeout_ms = 100) = 0;

    /// Drops the held client; the listener stays up for reconnects
    /// (§6.4 step 4: the engine keeps running either way).
    virtual void close_client() noexcept = 0;
};

/// Listening Unix-domain socket (§6.1). accept_connection() hands back
/// the concrete wrapper (the tests pin that exact type); accept() is
/// the same accept behind the portable ConnectionServer face the
/// engine's server talks to.
class UnixSocketServer : public ConnectionServer {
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

    /// ConnectionServer face of accept_connection(): the same accept,
    /// behind the portable holder the engine's server stores (defined
    /// out-of-line in UnixConnection.cpp, where UnixSocketClient is
    /// complete and the wrapper up-converts).
    std::unique_ptr<Connection> accept(uint32_t timeout_ms) override;

    bool send(std::span<const std::byte> data) override;
    std::vector<std::byte> receive(uint32_t timeout_ms = 100) override;
    bool is_connected() const override;

    /// Drops the held client; the listener stays up for reconnects
    /// (§6.4 step 4: the engine keeps running either way).
    void close_client() noexcept override;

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
/// Windows named-pipe server (§6.1), mirroring UnixSocketServer's
/// listener/accept shape. The first instance claims the pipe name
/// (FILE_FLAG_FIRST_PIPE_INSTANCE); later ones are anonymous
/// multi-instance slots (PIPE_UNLIMITED_INSTANCES) that keep the
/// listener up after every accept, exactly as the Unix listen fd does.
class NamedPipeServer : public ConnectionServer {
public:
    /// Creates the first pipe instance and claims the pipe name — the
    /// bind-failure analog of the Unix listener (pipe names leave no
    /// file behind, so a stale name has nothing to unlink). Throws
    /// std::runtime_error when the pipe cannot be established.
    explicit NamedPipeServer(std::string path);
    ~NamedPipeServer() override;

    NamedPipeServer(const NamedPipeServer&) = delete;
    NamedPipeServer& operator=(const NamedPipeServer&) = delete;

    bool is_listening() const noexcept;

    /// Bounded accept: instances listen in PIPE_NOWAIT mode, so
    /// ConnectNamedPipe is probed on a short sleep cadence until a
    /// client lands or the deadline passes (the poll(2)-on-listen-fd
    /// analog). The adopted instance is flipped back to blocking WAIT
    /// mode and becomes the server's own client face; the wrapper
    /// shares it through DuplicateHandle — the dup(2) analog.
    std::unique_ptr<Connection> accept(uint32_t timeout_ms) override;

    /// Drops the held client face (disconnecting it first, so the viz
    /// side sees a clean end); the listener stays up for reconnects
    /// (§6.4 step 4).
    void close_client() noexcept override;

    bool send(std::span<const std::byte> data) override;
    std::vector<std::byte> receive(uint32_t timeout_ms = 100) override;
    bool is_connected() const override;

private:
    /// Raw pipe handles, kept as void* so this header never needs
    /// windows.h; nullptr means "no handle" — WinConnection.cpp
    /// normalizes Win32's INVALID_HANDLE_VALUE to nullptr.
    std::string path_;
    void* client_handle_ = nullptr;  ///< most recently accepted face
    void* listen_handle_ = nullptr;  ///< pending instance (NOWAIT)
};

/// Connected client end of a Windows named pipe. Construction retries
/// briefly against a listener that is still creating its first
/// instance (WaitNamedPipeA + CreateFileA, mirroring the Unix
/// client's startup race).
class NamedPipeClient : public Connection {
public:
    /// Connects to the server listening at path; throws
    /// std::runtime_error when the brief retry window passes without
    /// a listener.
    explicit NamedPipeClient(std::string path);
    ~NamedPipeClient() override;

    NamedPipeClient(const NamedPipeClient&) = delete;
    NamedPipeClient& operator=(const NamedPipeClient&) = delete;

    bool send(std::span<const std::byte> data) override;
    std::vector<std::byte> receive(uint32_t timeout_ms = 100) override;
    bool is_connected() const override;

    /// Closes the pipe; a later construction reconnects fresh
    /// (viz-side reconnect, §6.4 step 4).
    void disconnect() noexcept;

private:
    friend class NamedPipeServer;
    NamedPipeClient(void* connected_handle, std::string path);

    std::string path_;
    void* handle_ = nullptr;  ///< raw HANDLE; nullptr = closed
};
#endif

/// Platform factory (§6.1): builds the listening half — the Unix-domain
/// server on POSIX, the named-pipe server under _WIN32 — behind the
/// portable ConnectionServer face (IpcServer's listener_).
[[nodiscard]] std::unique_ptr<ConnectionServer>
make_server_listener(std::string path);

/// Platform factory (§6.1): builds the connecting half — the
/// Unix-domain client on POSIX, the named-pipe client under _WIN32 —
/// behind the portable Connection face (IpcClient's connection_).
[[nodiscard]] std::unique_ptr<Connection>
make_client_connection(std::string path);

} // namespace apeiron::ipc
