// tests/test_theme_state.cpp
// ============================================================================
// Apeiron — theme sidecar persistence tests (viz spec §4.7, 11-bh)
// ============================================================================
//
// theme_state_path()/save_theme()/load_theme() are the GUI-less helpers at
// the top of apeiron/viz/Theme.hpp (header-inline, plain ofstream, no
// confy), so these run in every tree — GUI-less CI included:
//   - save/load round-trip, including overwrite
//   - absent file and garbage file → nullopt
//   - a `theme` key outside [viz] does not count; tolerant variants
//     (CRLF, stray whitespace, comments, single/double quotes, bare
//     unquoted values) do parse
//   - sidecar-path derivation: next to the config, bare-filename fallback
//     to the current directory, the ~/.config/aprn branch under a
//     redirected $HOME, and the no-$HOME current-directory fallback
//   - save_theme's honest-false refusal on an unwritable path
//
// $HOME is redirected only inside the two derivation tests, save/restored
// around each (gtest runs cases sequentially in one process).
//
// ============================================================================

#include "apeiron/viz/Theme.hpp"

#include "test_helpers.hpp"

#include <gtest/gtest.h>

#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <optional>
#include <set>
#include <string>

namespace viz = apeiron::viz;
namespace fs = std::filesystem;

namespace {

/// RAII guard: swap $HOME for a scratch directory, restore on scope exit.
class HomeSwap {
public:
    explicit HomeSwap(const fs::path& home)
        : had_home_(std::getenv("HOME") != nullptr) {
        if (had_home_)
            old_home_ = std::getenv("HOME");
        ::setenv("HOME", home.string().c_str(), /*overwrite=*/1);
    }

    ~HomeSwap() {
        if (had_home_)
            ::setenv("HOME", old_home_.c_str(), /*overwrite=*/1);
        else
            ::unsetenv("HOME");
    }

    HomeSwap(const HomeSwap&) = delete;
    HomeSwap& operator=(const HomeSwap&) = delete;

private:
    bool had_home_;
    std::string old_home_;
};

/// Unique scratch directory (PID-tagged like TempFile), removed on exit.
class TempDir {
public:
    TempDir() {
        path_ = fs::temp_directory_path() /
               ("apeiron_theme_state_" +
                std::to_string(static_cast<long>(::getpid())));
        fs::remove_all(path_);
        fs::create_directories(path_);
    }
    ~TempDir() { fs::remove_all(path_); }

    TempDir(const TempDir&) = delete;
    TempDir& operator=(const TempDir&) = delete;

    [[nodiscard]] const fs::path& path() const { return path_; }

private:
    fs::path path_;
};

} // namespace

// ============================================================================
// Round-trip
// ============================================================================

TEST(ThemeState, SaveLoadRoundTrip) {
    apeiron::test::TempFile file(".toml");
    EXPECT_TRUE(viz::save_theme(file.string(), "solarized"));
    auto loaded = viz::load_theme(file.string());
    ASSERT_TRUE(loaded.has_value());
    EXPECT_EQ(*loaded, "solarized");

    // Overwrite: the second save wins.
    EXPECT_TRUE(viz::save_theme(file.string(), "light"));
    loaded = viz::load_theme(file.string());
    ASSERT_TRUE(loaded.has_value());
    EXPECT_EQ(*loaded, "light");

    // The written shape is exactly the documented sidecar format.
    std::ifstream in(file.string());
    std::string content((std::istreambuf_iterator<char>(in)),
                        std::istreambuf_iterator<char>());
    EXPECT_EQ(content, "[viz]\ntheme = \"light\"\n");
}

// ============================================================================
// Absent / garbage → nullopt
// ============================================================================

TEST(ThemeState, LoadAbsentFile_Null) {
    apeiron::test::TempFile file(".toml");  // never written
    const auto loaded = viz::load_theme(file.string());
    EXPECT_FALSE(loaded.has_value());
}

TEST(ThemeState, LoadGarbageFile_Null) {
    apeiron::test::TempFile file(".toml");
    {
        std::ofstream out(file.string(), std::ios::binary);
        out << "!!! not toml at all\n[[[\n\x01\x02 binary junk";
    }
    EXPECT_FALSE(viz::load_theme(file.string()).has_value());
}

TEST(ThemeState, LoadThemeKeyOutsideViz_Null) {
    // The sidecar format is ours: a bare top-level `theme` key does not
    // count — only [viz] does.
    apeiron::test::TempFile file(".toml");
    {
        std::ofstream out(file.string());
        out << "theme = \"dark\"\n";
    }
    EXPECT_FALSE(viz::load_theme(file.string()).has_value());
}

TEST(ThemeState, LoadTolerantVariants) {
    // CRLF, padding, comments, single quotes and a bare unquoted value
    // all parse to the same theme name. The writer closes before the
    // read in every block: a small ofstream write is still buffered.
    {
        apeiron::test::TempFile file(".toml");
        std::ofstream out(file.string());
        out << "# persisted by aprn-viz\r\n[ viz ]\r\n  theme\t="
            << "\t\"dark\"  # cycled\r\n";
        out.close();
        const auto loaded = viz::load_theme(file.string());
        ASSERT_TRUE(loaded.has_value());
        EXPECT_EQ(*loaded, "dark");
    }
    {
        apeiron::test::TempFile file(".toml");
        std::ofstream out(file.string());
        out << "[viz]\ntheme = 'solarized'\n";
        out.close();
        const auto loaded = viz::load_theme(file.string());
        ASSERT_TRUE(loaded.has_value());
        EXPECT_EQ(*loaded, "solarized");
    }
    {
        apeiron::test::TempFile file(".toml");
        std::ofstream out(file.string());
        out << "[viz]\ntheme=light\n";
        out.close();
        const auto loaded = viz::load_theme(file.string());
        ASSERT_TRUE(loaded.has_value());
        EXPECT_EQ(*loaded, "light");
    }
    {
        // Unterminated quote and an empty value are garbage / skipped.
        apeiron::test::TempFile file(".toml");
        std::ofstream out(file.string());
        out << "[viz]\ntheme = \"dark\n";
        out.close();
        EXPECT_FALSE(viz::load_theme(file.string()).has_value());
    }
    {
        apeiron::test::TempFile file(".toml");
        std::ofstream out(file.string());
        out << "[viz]\ntheme =\ntheme = \"light\"\n";
        out.close();
        const auto loaded = viz::load_theme(file.string());
        ASSERT_TRUE(loaded.has_value());
        EXPECT_EQ(*loaded, "light");
    }
}

// ============================================================================
// Sidecar-path derivation
// ============================================================================

TEST(ThemeState, StatePath_SidecarNextToConfig) {
    TempDir dir;
    const auto config = dir.path() / "apeiron.toml";
    const auto sidecar = viz::theme_state_path(config.string());
    EXPECT_EQ(sidecar, (dir.path() / "apron-viz-state.toml").string());
    // The parent directory was created as needed.
    EXPECT_TRUE(fs::is_directory(dir.path()));
}

TEST(ThemeState, StatePath_BareConfigFilename_CurrentDirectory) {
    // A config file in the current directory has no parent directory:
    // the sidecar lands beside it in the current directory.
    EXPECT_EQ(viz::theme_state_path("apeiron.toml"), "apron-viz-state.toml");
}

TEST(ThemeState, StatePath_NoConfig_UsesHome) {
    TempDir home;
    const HomeSwap swap(home.path());
    const auto sidecar = viz::theme_state_path();
    EXPECT_EQ(sidecar,
              (home.path() / ".config" / "aprn" / "apron-viz-state.toml")
                  .string());
    EXPECT_TRUE(fs::is_directory(home.path() / ".config" / "aprn"));
}

TEST(ThemeState, StatePath_NoHome_CurrentDirectoryFallback) {
    // $HOME unset: derive nothing, fall back to the current directory.
    const char* real = std::getenv("HOME");
    ::unsetenv("HOME");
    EXPECT_EQ(viz::theme_state_path(), "apron-viz-state.toml");
    if (real != nullptr)
        ::setenv("HOME", real, /*overwrite=*/1);
}

// ============================================================================
// Honest-false save refusal
// ============================================================================

TEST(ThemeState, SaveUnwritablePath_False) {
    const auto bad = fs::temp_directory_path() /
                     "apeiron-theme-state-missing-dir" / "state.toml";
    EXPECT_FALSE(fs::exists(bad.parent_path()));
    EXPECT_FALSE(viz::save_theme(bad.string(), "dark"));
}
