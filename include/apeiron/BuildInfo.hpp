// include/apeiron/BuildInfo.hpp
// ============================================================================
// Apeiron — what this build is and what this host permits (spec v1.1
// OPS-02, UX-01, T22)
// ============================================================================
//
// OPS-02: a diagnostic report names the Git revision, build options and
// the compiled and selected SIMD variants, and keeps a disabled feature
// apart from an unsupported one. Three different statements about live
// IPC are therefore kept apart:
//   compiled   — this build carries a transport (Unix socket / named pipe);
//   configured — ipc.enabled in the effective configuration;
//   permitted  — the host actually lets this process bind a local socket
//                (sandboxes and some containers refuse; T22 separates
//                socket-denied from socket-enabled hosts).
//
// The revision is the one at CMake configure time ("unknown" outside a
// Git checkout); a "+dirty" suffix marks uncommitted changes then.
// ============================================================================

#pragma once

#include <string>
#include <vector>

namespace apeiron {

struct BuildInfo {
    std::string version;        ///< "MAJOR.MINOR.PATCH"
    std::string revision;       ///< Git revision at configure time, or "unknown"
    std::string build_type;     ///< CMAKE_BUILD_TYPE
    std::string compiler;       ///< Compiler id and version
    std::string arch;           ///< "x86_64", "arm64" or "other"
    std::vector<std::string> simd_compiled;  ///< Backends in the dispatch table
    std::string simd_selected;  ///< The backend this host dispatches to
    bool viz = false;           ///< aprn-viz was configured (APEIRON_BUILD_VIZ)
    bool plugins = false;       ///< Example plugins were built
    std::string ipc_transport;  ///< "unix-socket", "named-pipe" or "none"
    std::string cql_dialect = "cql-v1";
};

/// This build's description (computed once).
[[nodiscard]] const BuildInfo& build_info();

/// Try to bind and close a local socket in `dir` (default: the system
/// temporary directory). Empty when the host permits it, else the reason
/// ("socket: Operation not permitted", ...). Never leaves a file behind.
[[nodiscard]] std::string probe_local_socket(const std::string& dir = {});

} // namespace apeiron
