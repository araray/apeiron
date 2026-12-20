// tests/test_helpers.hpp
// ============================================================================
// Apeiron — Test Helpers
// ============================================================================

#pragma once

#include <cstdio>
#include <filesystem>
#include <random>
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
        // PID + counter + a random part: unique across parallel CTest
        // processes, and across a recycled PID meeting files an earlier
        // process left behind (a stale ledger beside a fresh arena made
        // proposal tests fail intermittently).
        auto tmp_dir = std::filesystem::temp_directory_path();
        auto pid = static_cast<int>(getpid());
        static thread_local std::mt19937_64 rng{std::random_device{}()};
        char tag[20];
        std::snprintf(tag, sizeof(tag), "%08llx", static_cast<unsigned long long>(rng() & 0xffffffffULL));
        path_ = tmp_dir / ("apeiron_test_" + std::to_string(pid) + "_" + std::to_string(counter_++) + "_" + tag + suffix);
        // Ensure neither it nor a sidecar exists from a previous crashed test
        remove_all_of(path_);
    }

    ~TempFile() { remove_all_of(path_); }

    TempFile(const TempFile&) = delete;
    TempFile& operator=(const TempFile&) = delete;

    [[nodiscard]] const std::filesystem::path& path() const { return path_; }
    [[nodiscard]] std::string string() const { return path_.string(); }

private:
    /// The file and every sidecar the engine writes beside an arena path.
    static void remove_all_of(const std::filesystem::path& p) {
        std::error_code ec;
        std::filesystem::remove(p, ec);
        for (const char* side : {".lineage.jsonl", ".lock", ".projection", ".proposals.jsonl", ".assertions.jsonl",
                                 ".log", ".history", ".journal", ".map.jsonl", ".export.csv", ".tmp", ".migrating"})
            std::filesystem::remove(p.string() + side, ec);
        std::filesystem::remove_all(p.string() + ".projections", ec);
    }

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
/// with_stderr captures stderr too, for checking an error message.
inline std::pair<int, std::string> run_aprn(const std::string& args,
                                            const std::string& env = {},
                                            bool with_stderr = false) {
    const auto bin = aprn_binary_path();
    if (bin.empty()) return {-1, {}};
    const std::string cmd = env + (env.empty() ? "" : " ") + "\"" + bin.string() +
                            "\" " + args + (with_stderr ? " 2>&1" : " 2>/dev/null");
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
