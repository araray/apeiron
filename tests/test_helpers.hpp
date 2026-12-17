// tests/test_helpers.hpp
// ============================================================================
// Apeiron — Test Helpers
// ============================================================================

#pragma once

#include <cstdio>
#include <filesystem>
#include <string>
#include <utility>

#ifdef _WIN32
#include <process.h>
#define getpid _getpid
#else
#include <sys/wait.h>
#include <unistd.h>
#endif

namespace apeiron::test {

/// RAII temporary file that auto-deletes on destruction.
class TempFile {
public:
    explicit TempFile(const std::string& suffix = ".aprn") {
        // Use PID + counter + random for uniqueness across parallel CTest processes
        auto tmp_dir = std::filesystem::temp_directory_path();
        auto pid = static_cast<int>(getpid());
        path_ = tmp_dir / ("apeiron_test_" + std::to_string(pid) + "_" + std::to_string(counter_++) + suffix);
        // Ensure it doesn't exist from a previous crashed test
        std::filesystem::remove(path_);
    }

    ~TempFile() {
        std::error_code ec;
        std::filesystem::remove(path_, ec);
        // Companion written beside an arena by every ingest (Lineage.hpp).
        std::filesystem::remove(path_.string() + ".lineage.jsonl", ec);
        // Writer-lock sidecar a writable session takes (WriterLock.hpp).
        std::filesystem::remove(path_.string() + ".lock", ec);
        // Projection sidecar a read-only session writes (ProjectionCache.hpp).
        std::filesystem::remove(path_.string() + ".projection", ec);
    }

    TempFile(const TempFile&) = delete;
    TempFile& operator=(const TempFile&) = delete;

    [[nodiscard]] const std::filesystem::path& path() const { return path_; }
    [[nodiscard]] std::string string() const { return path_.string(); }

private:
    std::filesystem::path path_;
    static inline int counter_ = 0;
};

#ifndef _WIN32
/// The aprn binary next to the test binary (build/bin/aprn), or empty.
inline std::filesystem::path aprn_binary_path() {
    std::error_code ec;
    const auto self = std::filesystem::read_symlink("/proc/self/exe", ec);
    if (ec) return {};
    const auto bin = self.parent_path() / "bin" / "aprn";
    return std::filesystem::exists(bin) ? bin : std::filesystem::path{};
}

/// Run `[env] aprn <args>` through the shell: exit code and stdout. The
/// code is -1 when the binary is missing or did not exit normally.
inline std::pair<int, std::string> run_aprn(const std::string& args,
                                            const std::string& env = {}) {
    const auto bin = aprn_binary_path();
    if (bin.empty()) return {-1, {}};
    const std::string cmd = env + (env.empty() ? "" : " ") + "\"" + bin.string() +
                            "\" " + args + " 2>/dev/null";
    FILE* pipe = popen(cmd.c_str(), "r");
    if (pipe == nullptr) return {-1, {}};
    std::string out;
    char buf[4096];
    std::size_t n = 0;
    while ((n = std::fread(buf, 1, sizeof(buf), pipe)) > 0) out.append(buf, n);
    const int status = pclose(pipe);
    return {WIFEXITED(status) ? WEXITSTATUS(status) : -1, out};
}
#endif

} // namespace apeiron::test
