// src/ipc/WinConnection.cpp
// ============================================================================
// Apeiron — Windows named-pipe transport (Tier-3, viz spec §6.1)
// ============================================================================
//
// The _WIN32 half of the Connection contract, mirroring the Unix-domain
// semantics in UnixConnection.cpp handle-for-handle:
//
//   server — CreateNamedPipeA multi-instance listener. The FIRST
//            instance carries FILE_FLAG_FIRST_PIPE_INSTANCE, so a
//            second engine on the same pipe name fails to construct
//            (the bind-failure analog; pipe names leave no file behind
//            to unlink). Accept instances listen in PIPE_NOWAIT mode
//            and ConnectNamedPipe is probed on a short sleep cadence
//            until the deadline; the adopted instance is flipped back
//            to blocking WAIT mode (SetNamedPipeHandleState) so the
//            client face behaves exactly like the client's own handle,
//            and a fresh instance keeps the listener up after every
//            accept — the multi-instance stand-in for the listen fd.
//   client — CreateFileA against WaitNamedPipeA, retrying briefly
//            (the startup race, mirroring the Unix client's
//            ENOENT/ECONNREFUSED loop).
//   both   — receive is a bounded PeekNamedPipe probe loop + ReadFile
//            drain (the poll(2)/recv(2) analog); send loops over short
//            WriteFile writes; a broken pipe (ERROR_BROKEN_PIPE /
//            ERROR_NO_DATA) drops the handle like the POSIX side drops
//            its descriptor on EOF.
//
// HONEST LIMITATION (wave-11): this tree builds and runs its battery
// on POSIX only. Everything here is compile-verified under
// x86_64-w64-mingw32 (see the wave-11 report for the exact command
// lines); no Windows host has ever executed these paths. Two known
// coarse edges follow from that: the default Windows timer makes the
// Sleep-paced probe loops coarser than the POSIX poll() waits, and the
// pipe-instance accept/replace dance (ERROR_NO_DATA handling especially)
// is written to the documented Win32 contract but unproven against
// the real kernel. Treat pipe runtime behavior as unverified until a
// Windows host runs the ipc battery.
//
// The whole implementation sits behind the _WIN32 block; the
// unconditional Connection.hpp include above keeps the translation unit
// non-empty on POSIX toolchains (where CMake never compiles it
// anyway — see the guarded row in CMakeLists.txt).
//
// ============================================================================

#include "apeiron/ipc/Connection.hpp"

#ifdef _WIN32

#ifndef _WIN32_WINNT
#define _WIN32_WINNT 0x0600
#endif
#include <windows.h>

#include <chrono>
#include <stdexcept>
#include <thread>
#include <utility>

namespace apeiron::ipc {

namespace {

constexpr std::size_t kReceiveChunk = 64 * 1024;
/// Probe cadence for the NOWAIT accept loop and the peek receive loop.
constexpr DWORD kProbeSleepMs = 2;
/// Startup-race retry window, mirroring the Unix client's 50 x 10 ms.
constexpr int kMaxAttempts = 50;
constexpr DWORD kRetrySleepMs = 10;

/// HANDLE-normalizing close: Win32 signals failure with
/// INVALID_HANDLE_VALUE; this TU stores nullptr for "no handle".
void close_handle(void*& handle) noexcept
{
    if (handle != nullptr) {
        ::CloseHandle(handle);
        handle = nullptr;
    }
}

/// One bounded read: PeekNamedPipe probes without consuming until bytes
/// arrive or the deadline passes, then ReadFile drains them. A failed
/// peek or read is a broken pipe (the peer closed) or a hard error —
/// either way this handle is finished, the recv-EOF analog of the POSIX
/// side dropping its descriptor.
[[nodiscard]] std::vector<std::byte> read_pipe(void*& handle,
                                              uint32_t timeout_ms)
{
    if (handle == nullptr) return {};
    const auto deadline = std::chrono::steady_clock::now() +
                         std::chrono::milliseconds(timeout_ms);

    // A landing zone reused across calls, matching the POSIX scratch
    // (re-zeroing 64 KiB per probe would dominate the small-frame
    // hot path, §6.5).
    thread_local std::vector<std::byte> scratch(kReceiveChunk);
    for (;;) {
        DWORD available = 0;
        if (::PeekNamedPipe(handle, nullptr, 0, nullptr, &available,
                            nullptr) == 0) {
            close_handle(handle);
            return {};
        }
        if (available > 0) {
            const DWORD want =
                available < static_cast<DWORD>(kReceiveChunk)
                    ? available
                    : static_cast<DWORD>(kReceiveChunk);
            DWORD got = 0;
            if (::ReadFile(handle, scratch.data(), want, &got, nullptr) == 0 ||
                got == 0) {
                close_handle(handle);  // the peer closed mid-read
                return {};
            }
            const auto* first = scratch.data();
            return std::vector<std::byte>(
                first, first + static_cast<std::size_t>(got));
        }
        if (std::chrono::steady_clock::now() >= deadline) return {};
        ::Sleep(kProbeSleepMs);
    }
}

/// Whole-buffer write, looping over short writes exactly like the POSIX
/// write_all. A failed or zero-progress write is a broken pipe; the
/// caller drops the handle.
[[nodiscard]] bool write_pipe(void* handle, std::span<const std::byte> data)
{
    if (handle == nullptr) return false;
    if (data.empty()) return true;
    std::size_t sent = 0;
    while (sent < data.size()) {
        const auto* cursor = reinterpret_cast<const char*>(data.data()) + sent;
        const std::size_t remaining = data.size() - sent;
        const DWORD want =
            remaining > kReceiveChunk
                ? static_cast<DWORD>(kReceiveChunk)
                : static_cast<DWORD>(remaining);
        DWORD wrote = 0;
        if (::WriteFile(handle, cursor, want, &wrote, nullptr) == 0 ||
            wrote == 0) {
            return false;
        }
        sent += static_cast<std::size_t>(wrote);
    }
    return true;
}

/// Creates one pipe instance. The first claims the name exclusively
/// (FILE_FLAG_FIRST_PIPE_INSTANCE: a second engine gets
/// ERROR_ACCESS_DENIED, the bind-failure analog); every later one is an
/// anonymous multi-instance slot. Accept instances listen in PIPE_NOWAIT
/// so ConnectNamedPipe can never block the accept loop.
[[nodiscard]] void* create_pipe_instance(const std::string& path, bool first)
{
    const DWORD open_mode =
        PIPE_ACCESS_DUPLEX | (first ? FILE_FLAG_FIRST_PIPE_INSTANCE : 0);
    const DWORD pipe_mode =
        PIPE_TYPE_BYTE | PIPE_READMODE_BYTE | PIPE_NOWAIT;
    void* instance =
        ::CreateNamedPipeA(path.c_str(), open_mode, pipe_mode,
                            PIPE_UNLIMITED_INSTANCES,
                            static_cast<DWORD>(kReceiveChunk),
                            static_cast<DWORD>(kReceiveChunk), 0, nullptr);
    if (instance == INVALID_HANDLE_VALUE) return nullptr;
    return instance;
}

} // namespace

// ---- NamedPipeClient ---------------------------------------------------------

NamedPipeClient::NamedPipeClient(std::string path) : path_(std::move(path))
{
    // The engine may still be creating its first instance (viz startup
    // race, §6.4 step 4, or a reconnect right after an engine
    // restart): retry briefly before giving up — the WaitNamedPipeA /
    // CreateFileA analog of the Unix client's ENOENT loop.
    for (int attempt = 0; attempt < kMaxAttempts; ++attempt) {
        // WaitNamedPipeA returns once an instance is ready for a
        // client; with no listener at all it fails at once.
        if (::WaitNamedPipeA(path_.c_str(), kRetrySleepMs) != 0) {
            void* handle =
                ::CreateFileA(path_.c_str(), GENERIC_READ | GENERIC_WRITE,
                              0, nullptr, OPEN_EXISTING, 0, nullptr);
            if (handle != INVALID_HANDLE_VALUE) {
                handle_ = handle;
                return;
            }
            const DWORD connect_err = ::GetLastError();
            if (connect_err != ERROR_PIPE_BUSY &&
                connect_err != ERROR_SEM_TIMEOUT &&
                connect_err != ERROR_FILE_NOT_FOUND) {
                break;  // hard error (e.g. access denied): give up now
            }
        } else {
            const DWORD wait_err = ::GetLastError();
            if (wait_err != ERROR_FILE_NOT_FOUND &&
                wait_err != ERROR_PIPE_BUSY && wait_err != ERROR_SEM_TIMEOUT) {
                break;
            }
        }
        ::Sleep(kRetrySleepMs);
    }
    throw std::runtime_error("ipc::NamedPipeClient: cannot connect to '" +
                            path_ + "'");
}

NamedPipeClient::NamedPipeClient(void* connected_handle, std::string path)
    : path_(std::move(path)), handle_(connected_handle)
{
}

NamedPipeClient::~NamedPipeClient()
{
    disconnect();
}

bool NamedPipeClient::send(std::span<const std::byte> data)
{
    if (handle_ == nullptr) return false;
    if (data.empty()) return true;
    if (!write_pipe(handle_, data)) {
        close_handle(handle_);
        return false;
    }
    return true;
}

std::vector<std::byte> NamedPipeClient::receive(uint32_t timeout_ms)
{
    return read_pipe(handle_, timeout_ms);
}

bool NamedPipeClient::is_connected() const
{
    return handle_ != nullptr;
}

void NamedPipeClient::disconnect() noexcept
{
    close_handle(handle_);
}

// ---- NamedPipeServer ---------------------------------------------------------

NamedPipeServer::NamedPipeServer(std::string path) : path_(std::move(path))
{
    listen_handle_ = create_pipe_instance(path_, true);
    if (listen_handle_ == nullptr) {
        const DWORD err = ::GetLastError();
        throw std::runtime_error(
            "ipc::NamedPipeServer: cannot listen on '" + path_ +
            "': error " + std::to_string(err));
    }
}

NamedPipeServer::~NamedPipeServer()
{
    close_client();
    close_handle(listen_handle_);
    // No unlink: a pipe name disappears with its last instance
    // handle (§6.4 step 4, engine-side teardown).
}

bool NamedPipeServer::is_listening() const noexcept
{
    return listen_handle_ != nullptr;
}

std::unique_ptr<Connection> NamedPipeServer::accept(uint32_t timeout_ms)
{
    if (listen_handle_ == nullptr) return nullptr;
    const auto deadline = std::chrono::steady_clock::now() +
                         std::chrono::milliseconds(timeout_ms);
    for (;;) {
        // NOWAIT accept: ConnectNamedPipe returns at once — nonzero (or
        // FALSE with ERROR_PIPE_CONNECTED) when a client is on the
        // instance, FALSE with ERROR_PIPE_LISTENING while none is.
        if (::ConnectNamedPipe(listen_handle_, nullptr) != 0 ||
            ::GetLastError() == ERROR_PIPE_CONNECTED) {
            // Adopt the instance: back to blocking WAIT mode it becomes
            // the server's own client face; the wrapper shares the
            // same instance through DuplicateHandle.
            DWORD wait_mode = PIPE_READMODE_BYTE | PIPE_WAIT;
            if (::SetNamedPipeHandleState(listen_handle_, &wait_mode,
                                          nullptr, nullptr) == 0) {
                // Without WAIT mode the face could zero-write; refuse the
                // adoption — the client sees a clean disconnect (its
                // retry covers it) and a fresh instance stays up.
                ::DisconnectNamedPipe(listen_handle_);
                close_handle(listen_handle_);
                listen_handle_ = create_pipe_instance(path_, false);
                if (listen_handle_ == nullptr) return nullptr;
                continue;
            }

            close_client();  // the previous face, if any, is dropped
            client_handle_ = listen_handle_;

            void* duplicate = nullptr;
            ::DuplicateHandle(::GetCurrentProcess(), client_handle_,
                               ::GetCurrentProcess(), &duplicate, 0, FALSE,
                               DUPLICATE_SAME_ACCESS);
            std::unique_ptr<Connection> wrapper;
            if (duplicate != nullptr) {
                wrapper.reset(new NamedPipeClient(duplicate, path_));
            } else {
                // Could not share the instance: drop the client too —
                // the viz side sees a clean disconnect and retries.
                close_client();
            }

            // A fresh instance keeps the listener up for the next
            // client; if it cannot be created the listener is down
            // until the server object is rebuilt.
            listen_handle_ = create_pipe_instance(path_, false);
            return wrapper;
        }
        if (::GetLastError() != ERROR_PIPE_LISTENING) {
            // A dead instance (e.g. ERROR_NO_DATA after a crashed
            // client): replace it once and keep the deadline.
            close_handle(listen_handle_);
            listen_handle_ = create_pipe_instance(path_, false);
            if (listen_handle_ == nullptr) return nullptr;
            continue;
        }
        if (std::chrono::steady_clock::now() >= deadline) {
            return nullptr;  // bounded: no client this window
        }
        ::Sleep(kProbeSleepMs);
    }
}

bool NamedPipeServer::send(std::span<const std::byte> data)
{
    if (client_handle_ == nullptr) return false;
    if (data.empty()) return true;
    if (!write_pipe(client_handle_, data)) {
        close_handle(client_handle_);
        return false;
    }
    return true;
}

std::vector<std::byte> NamedPipeServer::receive(uint32_t timeout_ms)
{
    return read_pipe(client_handle_, timeout_ms);
}

bool NamedPipeServer::is_connected() const
{
    return client_handle_ != nullptr;
}

void NamedPipeServer::close_client() noexcept
{
    if (client_handle_ != nullptr) {
        // Graceful: disconnect the client before the handle goes, so
        // the viz side sees a clean end rather than a broken pipe.
        ::DisconnectNamedPipe(client_handle_);
    }
    close_handle(client_handle_);
}

// ---- Platform factories (§6.1, Windows half) ---------------------------------

std::unique_ptr<ConnectionServer> make_server_listener(std::string path)
{
    return std::make_unique<NamedPipeServer>(std::move(path));
}

std::unique_ptr<Connection> make_client_connection(std::string path)
{
    return std::make_unique<NamedPipeClient>(std::move(path));
}

} // namespace apeiron::ipc

#endif // _WIN32
