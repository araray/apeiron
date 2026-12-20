// src/ipc/IpcConfig.cpp
// ============================================================================
// Apeiron — IPC configuration loader (Tier-3, viz spec §6.5)
// ============================================================================

#include "apeiron/ipc/IpcConfig.hpp"
#include "apeiron/ConfigKeys.hpp"

#include <confy/Config.hpp>

#include <cstdio>
#include <filesystem>

#if defined(_WIN32)
#include <process.h>
#else
#include <unistd.h>
#endif

namespace apeiron::ipc {

namespace {

/// The CLI config-discovery rule (mirrors src/viz/main_viz.cpp and the
/// aprn CLI in src/main.cpp): explicit path wins, then ./apeiron.toml,
/// then ./config/apeiron.toml, then nothing.
[[nodiscard]] std::string
find_config_path(const std::string& explicit_path)
{
    if (!explicit_path.empty()) return explicit_path;
    if (std::filesystem::exists("apeiron.toml")) return "apeiron.toml";
    if (std::filesystem::exists("config/apeiron.toml")) {
        return "config/apeiron.toml";
    }
    return {};
}

/// Typed [ipc] readers: fall back on absent OR wrongly-typed keys.
[[nodiscard]] int conf_int(const confy::Config& cfg, const char* path,
                           int fallback)
{
    const auto v = cfg.get_optional(path);
    return v && v->is_number_integer() ? v->get<int>() : fallback;
}

[[nodiscard]] std::string conf_string(const confy::Config& cfg,
                                     const char* path,
                                     std::string fallback)
{
    const auto v = cfg.get_optional(path);
    return v && v->is_string() ? v->get<std::string>()
                                : std::move(fallback);
}

[[nodiscard]] bool conf_bool(const confy::Config& cfg, const char* path,
                            bool fallback)
{
    const auto v = cfg.get_optional(path);
    return v && v->is_boolean() ? v->get<bool>() : fallback;
}

[[nodiscard]] int current_pid()
{
#if defined(_WIN32)
    return _getpid();
#else
    return static_cast<int>(::getpid());
#endif
}

} // namespace

std::string IpcConfig::expand_pid(const std::string& pattern)
{
    static const std::string kToken = "{pid}";
    const std::string pid = std::to_string(current_pid());
    std::string out = pattern;
    for (std::size_t at = out.find(kToken); at != std::string::npos;
         at = out.find(kToken, at)) {
        out.replace(at, kToken.size(), pid);
        at += pid.size();
    }
    return out;
}

std::string IpcConfig::resolved_socket_path() const
{
    return expand_pid(socket_path);
}

IpcConfig IpcConfig::load(const std::string& config_path)
{
    // The defaults mirror the per-platform struct defaults — the socket
    // path differs under _WIN32 (§6.1: named pipe vs Unix socket file),
    // so the table cannot hardcode the POSIX path.
    const IpcConfig fallback;
    confy::LoadOptions opts;
    opts.defaults = {
        {"ipc",
         {{"enabled", fallback.enabled},
          {"socket_path", fallback.socket_path},
          {"max_clients", fallback.max_clients},
          {"buffer_size_kb", fallback.buffer_size_kb},
          {"heartbeat_interval_ms", fallback.heartbeat_interval_ms}}},
    };
    opts.prefix = "APRN";
    opts.load_dotenv_file = false;

    const std::string path = find_config_path(config_path);
    if (!path.empty()) {
        if (std::filesystem::exists(path)) {
            opts.file_path = path;
        } else {
            std::fprintf(stderr,
                          "aprn: config file '%s' not found; using "
                          "IPC defaults\n",
                          path.c_str());
        }
    }

    confy::Config cfg = confy::Config::load(opts);
    apeiron::apply_registry_environment(cfg);  // every APRN_IPC_ key, whatever the file holds
    IpcConfig ipc;
    ipc.enabled = conf_bool(cfg, "ipc.enabled", ipc.enabled);
    ipc.socket_path = conf_string(cfg, "ipc.socket_path", ipc.socket_path);
    ipc.max_clients = conf_int(cfg, "ipc.max_clients", ipc.max_clients);
    ipc.buffer_size_kb =
        conf_int(cfg, "ipc.buffer_size_kb", ipc.buffer_size_kb);
    ipc.heartbeat_interval_ms =
        conf_int(cfg, "ipc.heartbeat_interval_ms", ipc.heartbeat_interval_ms);
    return ipc;
}

} // namespace apeiron::ipc
