// tests/test_doctor.cpp
// ============================================================================
// Apeiron — build, host and configuration report (spec v1.1 OPS-02, UX-01,
// T22)
// ============================================================================
//
// T22: "Default, minimal and advanced profiles on socket-denied and
// socket-enabled hosts. Report capability precisely; keep file analysis
// unaffected." The doctor keeps compiled, configured and permitted apart,
// names where each configuration value came from, and reads an arena
// without writing to it.
// ============================================================================

#include "apeiron/BuildInfo.hpp"

#include "test_helpers.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>

#ifndef _WIN32
#include <sys/stat.h>
#endif

using namespace apeiron;

namespace {

std::string slurp(const std::filesystem::path& p)
{
    std::ifstream in(p, std::ios::binary);
    return {std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
}

bool has(const std::string& text, const std::string& needle)
{
    return text.find(needle) != std::string::npos;
}

} // namespace

TEST(BuildInfo, DescribesThisBuild)
{
    const auto& b = build_info();
    EXPECT_EQ(b.version, std::to_string(APEIRON_VERSION_MAJOR) + "." +
                             std::to_string(APEIRON_VERSION_MINOR) + "." +
                             std::to_string(APEIRON_VERSION_PATCH));
    EXPECT_FALSE(b.revision.empty());
    EXPECT_FALSE(b.compiler.empty());
    ASSERT_FALSE(b.simd_compiled.empty());
    EXPECT_EQ(b.simd_compiled.front(), "scalar");  // always compiled
    // The selected backend is one of the compiled ones: a host claim is
    // never made for a backend this build does not carry.
    EXPECT_NE(std::find(b.simd_compiled.begin(), b.simd_compiled.end(), b.simd_selected),
              b.simd_compiled.end());
    EXPECT_EQ(b.cql_dialect, "cql-v1");
}

#ifndef _WIN32

TEST(BuildInfo, SocketProbeTellsPermittedFromDenied)
{
    test::TempFile scratch("probe");
    const auto dir = scratch.path().string() + "_dir";
    std::filesystem::create_directories(dir);

    // A writable directory permits a local socket and keeps no file.
    EXPECT_EQ(probe_local_socket(dir), "");
    EXPECT_TRUE(std::filesystem::is_empty(dir));

    // A missing directory is a denial with a reason, not a crash.
    const auto missing = probe_local_socket(dir + "/absent");
    EXPECT_TRUE(has(missing, "bind:")) << missing;

    // A read-only directory denies the bind (root ignores the mode bits).
    if (::geteuid() != 0) {
        ASSERT_EQ(::chmod(dir.c_str(), 0555), 0);
        const auto denied = probe_local_socket(dir);
        ::chmod(dir.c_str(), 0755);
        EXPECT_TRUE(has(denied, "bind:")) << denied;
    }
    std::filesystem::remove_all(dir);
}

TEST(Doctor, ReportsBuildIpcAndConfigurationSources)
{
    auto [rc, out] = test::run_aprn("doctor --json", "APRN_QUERY_DEADLINE_MS=250");
    if (rc == -1) GTEST_SKIP() << "aprn binary not built";
    ASSERT_EQ(rc, 0) << out;
    EXPECT_TRUE(has(out, "\"revision\":\"" + build_info().revision + "\""));
    EXPECT_TRUE(has(out, "\"simd_selected\":\"" + build_info().simd_selected + "\""));
    // compiled / configured / permitted are three separate statements.
    EXPECT_TRUE(has(out, "\"transport\":\"unix-socket\""));
    EXPECT_TRUE(has(out, "\"configured\":"));
    EXPECT_TRUE(has(out, "\"permitted\":"));
    EXPECT_TRUE(has(out,
        "{\"key\":\"query.deadline_ms\",\"value\":250,\"source\":\"env APRN_QUERY_DEADLINE_MS\"}"))
        << out;
    EXPECT_FALSE(has(out, "\"arena\":"));  // no arena asked about

    auto [trc, text] = test::run_aprn("doctor", "APRN_QUERY_DEADLINE_MS=250");
    ASSERT_EQ(trc, 0);
    EXPECT_TRUE(has(text, "Live IPC"));
    EXPECT_TRUE(has(text, "query.deadline_ms = 250  [env APRN_QUERY_DEADLINE_MS]")) << text;
}

TEST(Doctor, ReadsAnArenaWithoutWritingIt)
{
    test::TempFile arena;
    const auto path = arena.path().string();
    auto [irc, iout] = test::run_aprn("init \"" + path + "\"");
    if (irc == -1) GTEST_SKIP() << "aprn binary not built";
    ASSERT_EQ(irc, 0) << iout;
    const auto before = slurp(arena.path());

    auto [rc, out] = test::run_aprn("doctor \"" + path + "\" --json");
    ASSERT_EQ(rc, 0) << out;
    EXPECT_TRUE(has(out, "\"arena\":{\"path\":")) << out;
    EXPECT_TRUE(has(out, "\"format_version\":1"));
    EXPECT_TRUE(has(out, "\"graph_source\":"));
    EXPECT_TRUE(has(out, "\"provenance_log\":false"));
    EXPECT_EQ(slurp(arena.path()), before);  // byte-for-byte unchanged

    EXPECT_TRUE(has(out, "\"write_journal\":\"none\"")) << out;

    // An interrupted write (spec T16): reported, never applied by a reader.
    { std::ofstream(path + ".journal") << "APRNJRN1"; }
    auto [jrc, jout] = test::run_aprn("doctor \"" + path + "\" --json");
    EXPECT_EQ(jrc, 1);
    EXPECT_TRUE(has(jout, "\"write_journal\":\"unfinished\"")) << jout;
    EXPECT_TRUE(has(jout, "unfinished write")) << jout;
    auto [trc, text] = test::run_aprn("doctor \"" + path + "\"");
    EXPECT_TRUE(has(text, "Write journal: an interrupted write left")) << text;
    EXPECT_EQ(slurp(arena.path()), before);
    std::filesystem::remove(path + ".journal");

    auto [mrc, missing] = test::run_aprn("doctor \"" + path + ".absent\" --json");
    EXPECT_EQ(mrc, 1);
    EXPECT_TRUE(has(missing, "\"error\":\"arena not found\"")) << missing;

    auto [urc, usage] = test::run_aprn("doctor --bogus");
    EXPECT_EQ(urc, 1);
}

#endif
