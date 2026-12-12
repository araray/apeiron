// include/apeiron/ipc/IpcConfig.hpp
// ============================================================================
// Apeiron — IPC configuration (Tier-3, viz spec §6.5)
// ============================================================================
//
// The [ipc] table of apeiron.toml:
//
//   [ipc]
//   enabled = false                       # listener off unless asked
//   socket_path = "/tmp/aprn-{pid}.sock"  # {pid} expands to engine PID
//   max_clients = 4                       # concurrent visualizers
//   buffer_size_kb = 1024                 # per-frame payload ceiling
//   heartbeat_interval_ms = 5000           # keep-alive cadence
//
// The socket_path default is per-platform (§6.1): a Unix-domain
// socket file on POSIX, a named pipe under _WIN32 —
// "\\.\pipe\aprn-{pid}". Both sides load the same keys: the engine
// decides whether to listen, the viz reads the path to connect to.
// Absent or wrongly-typed keys fall back on the spec defaults.
//
// ============================================================================

#pragma once

#include <string>

namespace apeiron::ipc {

struct IpcConfig {
    bool enabled = false;
#ifdef _WIN32
    /// §6.1 named-pipe default; {pid} expands to the engine PID.
    std::string socket_path = "\\\\.\\pipe\\aprn-{pid}";
#else
    std::string socket_path = "/tmp/aprn-{pid}.sock";
#endif
    int max_clients = 4;
    int buffer_size_kb = 1024;
    int heartbeat_interval_ms = 5000;

    /// Loads the [ipc] keys from the config file found by the CLI rule
    /// (explicit path, else ./apeiron.toml, else ./config/apeiron.toml,
    /// else defaults only), mirroring src/viz/main_viz.cpp's loader.
    /// Absent config_path with no file on disk yields pure defaults.
    [[nodiscard]] static IpcConfig load(const std::string& config_path);

    /// Replaces the "{pid}" placeholder with the current process id.
    [[nodiscard]] static std::string
    expand_pid(const std::string& pattern);

    /// The socket path with {pid} expanded for THIS process.
    [[nodiscard]] std::string resolved_socket_path() const;
};

} // namespace apeiron::ipc
