// src/BuildInfo.cpp
// ============================================================================
// Apeiron — build description and the local-socket probe. See BuildInfo.hpp.
// ============================================================================

#include "apeiron/BuildInfo.hpp"

#include "apeiron/core/SimdVec.hpp"

#include <cerrno>
#include <cstring>
#include <filesystem>
#include <string>

#if !defined(_WIN32)
#include <sys/socket.h>
#include <sys/un.h>
#include <unistd.h>
#endif

#ifndef APEIRON_GIT_REVISION
#define APEIRON_GIT_REVISION "unknown"
#endif
#ifndef APEIRON_BUILD_TYPE_NAME
#define APEIRON_BUILD_TYPE_NAME "unknown"
#endif

namespace apeiron {

namespace {

std::string compiler_name()
{
#if defined(__clang__)
    return "clang " + std::to_string(__clang_major__) + "." + std::to_string(__clang_minor__);
#elif defined(__GNUC__)
    return "gcc " + std::to_string(__GNUC__) + "." + std::to_string(__GNUC_MINOR__);
#elif defined(_MSC_VER)
    return "msvc " + std::to_string(_MSC_VER);
#else
    return "unknown";
#endif
}

} // namespace

const BuildInfo& build_info()
{
    static const BuildInfo info = [] {
        BuildInfo b;
        b.version = std::to_string(APEIRON_VERSION_MAJOR) + "." +
                    std::to_string(APEIRON_VERSION_MINOR) + "." +
                    std::to_string(APEIRON_VERSION_PATCH);
        b.revision = APEIRON_GIT_REVISION;
        b.build_type = APEIRON_BUILD_TYPE_NAME;
        b.compiler = compiler_name();
#if defined(APEIRON_ARCH_X86_64)
        b.arch = "x86_64";
#elif defined(APEIRON_ARCH_ARM64)
        b.arch = "arm64";
#else
        b.arch = "other";
#endif
        for (const char* name : {"scalar", "avx2", "avx512", "neon"}) {
            if (core::simd::detail::backend_compiled(name)) b.simd_compiled.emplace_back(name);
        }
        b.simd_selected = core::simd::active_backend();
#if defined(APEIRON_VIZ_CONFIGURED)
        b.viz = true;
#endif
#if defined(APEIRON_PLUGINS_CONFIGURED)
        b.plugins = true;
#endif
#if defined(_WIN32)
        b.ipc_transport = "named-pipe";
#else
        b.ipc_transport = "unix-socket";
#endif
        return b;
    }();
    return info;
}

std::string probe_local_socket(const std::string& dir)
{
#if defined(_WIN32)
    (void)dir;
    return {};  // named pipes need no filesystem permission to probe
#else
    std::error_code ec;
    const std::filesystem::path base =
        dir.empty() ? std::filesystem::temp_directory_path(ec) : std::filesystem::path(dir);
    if (ec) return "no temporary directory: " + ec.message();
    const std::string path =
        (base / ("aprn-probe-" + std::to_string(::getpid()) + ".sock")).string();
    ::sockaddr_un addr{};
    if (path.size() >= sizeof(addr.sun_path)) return "socket path too long: " + path;
    const int fd = ::socket(AF_UNIX, SOCK_STREAM, 0);
    if (fd < 0) return std::string("socket: ") + std::strerror(errno);
    addr.sun_family = AF_UNIX;
    std::memcpy(addr.sun_path, path.c_str(), path.size() + 1);
    ::unlink(path.c_str());
    std::string failure;
    if (::bind(fd, reinterpret_cast<const ::sockaddr*>(&addr), sizeof(addr)) != 0) {
        failure = std::string("bind: ") + std::strerror(errno);
    } else if (::listen(fd, 1) != 0) {
        failure = std::string("listen: ") + std::strerror(errno);
    }
    ::close(fd);
    ::unlink(path.c_str());
    return failure;
#endif
}

} // namespace apeiron
