// tests/test_helpers.hpp
// ============================================================================
// Apeiron — Test Helpers
// ============================================================================

#pragma once

#include <cstdio>
#include <filesystem>
#include <string>

#ifdef _WIN32
#include <process.h>
#define getpid _getpid
#else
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
    }

    TempFile(const TempFile&) = delete;
    TempFile& operator=(const TempFile&) = delete;

    [[nodiscard]] const std::filesystem::path& path() const { return path_; }
    [[nodiscard]] std::string string() const { return path_.string(); }

private:
    std::filesystem::path path_;
    static inline int counter_ = 0;
};

} // namespace apeiron::test
