// tests/test_ingest_checkpoints.cpp
// ============================================================================
// In-run checkpoints for `aprn ingest --checkpoint-every N` (spec v1.1
// ING-03). Each batch of N sources is published as its own lineage run, in
// input order; a failure or interruption rolls back only the batch in
// progress, and `--resume` continues after the last published batch. The
// finished arena holds the same rows, in the same order, with the same
// metadata, as one uninterrupted run.
// ============================================================================

#include "apeiron/Apeiron.hpp"
#include "apeiron/core/WriteJournal.hpp"
#include "apeiron/systems/Lineage.hpp"

#include "test_helpers.hpp"

#include <gtest/gtest.h>

#include <cstdio>
#include <algorithm>
#include <sstream>
#include <vector>
#include <filesystem>
#include <fstream>
#include <string>
#include <sys/wait.h>
#include <unistd.h>

using namespace apeiron;
namespace fs = std::filesystem;

namespace {

struct Dir {
    fs::path p;
    Dir() {
        p = fs::temp_directory_path() / ("aprn-ckpt-" + std::to_string(::getpid()) + "-" +
                                         std::to_string(reinterpret_cast<uintptr_t>(this)));
        fs::create_directories(p);
    }
    ~Dir() {
        std::error_code ec;
        fs::remove_all(p, ec);
    }
};

/// `aprn <args>` with stdout and stderr together.
std::pair<int, std::string> aprn(const std::string& args) {
    const auto bin = test::aprn_binary_path();
    if (bin.empty()) return {-1, {}};
    const std::string cmd = "\"" + bin.string() + "\" " + args + " 2>&1";
    FILE* pipe = popen(cmd.c_str(), "r");
    if (pipe == nullptr) return {-1, {}};
    std::string out;
    char buf[4096];
    for (std::size_t n; (n = std::fread(buf, 1, sizeof buf, pipe)) > 0;) out.append(buf, n);
    const int status = pclose(pipe);
    return {WIFEXITED(status) ? WEXITSTATUS(status) : -1, out};
}

bool has(const std::string& hay, const std::string& needle) { return hay.find(needle) != std::string::npos; }

constexpr const char* kTopics[] = {"river", "glacier", "salt marsh", "forest", "dune", "reef", "delta", "tundra",
                                   "lagoon", "canyon"};

/// Ten sources, one passage each; row 7 carries the failure marker.
void write_notes(const fs::path& file) {
    std::ofstream out(file);
    for (int i = 0; i < 10; ++i) {
        out << R"({"text":"Field note )" << i << " on the " << kTopics[i]
            << (i == 7 ? " MARKER" : "") << R"( survey, gauges read at dawn.","site":")" << kTopics[i]
            << R"(","year":)" << 2010 + i << "}\n";
    }
}

/// A one-chunk encoder: eight floats from the text's bytes. With the flag
/// file present it fails on the marked passage.
void write_encoder(const fs::path& script, const fs::path& flag) {
    std::ofstream out(script);
    out << "import os, sys\n"
           "t = sys.stdin.read()\n"
           "if 'MARKER' in t and os.path.exists(" << '"' << flag.string() << '"' << "):\n"
           "    sys.exit(3)\n"
           "v = [0.0] * 8\n"
           "for i, b in enumerate(t.encode()):\n"
           "    v[i % 8] += (b % 31) / 31.0\n"
           "n = sum(x * x for x in v) ** 0.5 or 1.0\n"
           "print(*[x / n for x in v])\n";
}

/// Rows a reader sees, in node order: text and metadata.
std::string rows(const fs::path& arena) {
    ArenaSession::Options o;
    o.read_only = true;
    auto s = ArenaSession::open(arena.string(), o);
    if (!s) return "<unopenable>";
    std::string out;
    const auto& ctx = s->executor_context();
    for (uint32_t n = 0; n < ctx.graph->num_nodes(); ++n) {
        out += std::string(ctx.get_text(n)) + " | " + ctx.get_metadata(n) + "\n";
    }
    return out;
}

class IngestCheckpoints : public ::testing::Test {
protected:
    Dir dir;
    fs::path notes = dir.p / "notes.jsonl";
    fs::path flag = dir.p / "fail.flag";
    fs::path enc = dir.p / "enc.py";
    std::string common;

    void SetUp() override {
        write_notes(notes);
        write_encoder(enc, flag);
        common = "--dim 8 --chunk-size 400 --embed-cmd \"python3 " + enc.string() + "\"";
        if (test::aprn_binary_path().empty()) GTEST_SKIP() << "aprn binary not built";
    }

    std::pair<int, std::string> ingest(const fs::path& arena, const std::string& extra) {
        return aprn("ingest \"" + notes.string() + "\" -o \"" + arena.string() + "\" " + common + " " + extra);
    }
};

}  // namespace

TEST_F(IngestCheckpoints, ACheckpointedRunHoldsWhatOneRunHolds) {
    const fs::path one = dir.p / "one.aprn", cp = dir.p / "cp.aprn";
    auto [rc1, out1] = ingest(one, "");
    ASSERT_EQ(rc1, 0) << out1;
    auto [rc2, out2] = ingest(cp, "--checkpoint-every 3");
    ASSERT_EQ(rc2, 0) << out2;
    EXPECT_TRUE(has(out2, "Checkpoints:  4 batches of up to 3 source(s)")) << out2;
    EXPECT_TRUE(has(out2, "Checkpoint 4 of 4: 10 of 10 source(s) published")) << out2;
    EXPECT_EQ(systems::recorded_runs(cp).size(), 4u);
    EXPECT_EQ(systems::recorded_runs(one).size(), 1u);
    const auto expected = rows(one);
    EXPECT_EQ(std::count(expected.begin(), expected.end(), '\n'), 10);
    EXPECT_EQ(rows(cp), expected);
    EXPECT_FALSE(core::write_journal_pending(cp));
    // Every source is recorded: a retry is a receipt.
    auto [rc3, out3] = ingest(cp, "--resume --checkpoint-every 3");
    EXPECT_EQ(rc3, 0) << out3;
    EXPECT_TRUE(has(out3, "Nothing to ingest: all 10 source(s) are already recorded")) << out3;
}

TEST_F(IngestCheckpoints, AFailedCheckpointKeepsTheEarlierOnesAndResumeFinishes) {
    const fs::path one = dir.p / "one.aprn", cp = dir.p / "cp.aprn";
    ASSERT_EQ(ingest(one, "").first, 0);
    { std::ofstream(flag) << "1"; }
    auto [rc, out] = ingest(cp, "--checkpoint-every 3");
    EXPECT_EQ(rc, 1) << out;
    EXPECT_TRUE(has(out, "checkpoint 3 of 4 was rolled back; 6 of 10 source(s) are published")) << out;
    EXPECT_TRUE(has(out, "--resume")) << out;
    EXPECT_FALSE(core::write_journal_pending(cp));
    EXPECT_EQ(systems::recorded_runs(cp).size(), 2u);
    const auto partial = rows(cp);
    EXPECT_EQ(std::count(partial.begin(), partial.end(), '\n'), 6);
    EXPECT_EQ(partial, rows(one).substr(0, partial.size()));

    fs::remove(flag);
    auto [rrc, rout] = ingest(cp, "--resume --checkpoint-every 3");
    ASSERT_EQ(rrc, 0) << rout;
    EXPECT_TRUE(has(rout, "Resume:       6 of 10 source(s) already recorded")) << rout;
    EXPECT_TRUE(has(rout, "Checkpoints:  2 batches of up to 3 source(s)")) << rout;
    EXPECT_EQ(systems::recorded_runs(cp).size(), 4u);
    EXPECT_EQ(rows(cp), rows(one));
}

TEST_F(IngestCheckpoints, AFailureInTheFirstBatchOfAFreshArenaRecordsNoRun) {
    std::ofstream(notes) << R"({"text":"only MARKER here, a note on the river survey","site":"x"})" << "\n";
    { std::ofstream(flag) << "1"; }
    const fs::path cp = dir.p / "cp.aprn";
    auto [rc, out] = ingest(cp, "--checkpoint-every 3");
    EXPECT_NE(rc, 0) << out;
    EXPECT_FALSE(fs::exists(cp) && systems::recorded_runs(cp).size() > 0) << out;
}

TEST_F(IngestCheckpoints, ExtendingAnExistingArenaStagesTheFirstBatchAndJournalsTheRest) {
    const fs::path one = dir.p / "one.aprn", cp = dir.p / "cp.aprn";
    ASSERT_EQ(ingest(one, "").first, 0);
    // The first four sources as an earlier run.
    {
        std::ifstream in(notes);
        std::ofstream head(dir.p / "head.jsonl");
        std::string line;
        for (int i = 0; i < 4 && std::getline(in, line); ++i) head << line << "\n";
    }
    auto [hrc, hout] = aprn("ingest \"" + (dir.p / "head.jsonl").string() + "\" -o \"" + cp.string() + "\" " + common);
    ASSERT_EQ(hrc, 0) << hout;
    auto [rc, out] = ingest(cp, "--resume --checkpoint-every 2");
    ASSERT_EQ(rc, 0) << out;
    EXPECT_TRUE(has(out, "Resume:       4 of 10 source(s) already recorded")) << out;
    EXPECT_TRUE(has(out, "Checkpoints:  3 batches of up to 2 source(s)")) << out;
    EXPECT_EQ(systems::recorded_runs(cp).size(), 4u);
    EXPECT_EQ(rows(cp), rows(one));
}

TEST_F(IngestCheckpoints, BadValuesAndAMatrixAreRefused) {
    const fs::path cp = dir.p / "cp.aprn";
    for (const char* bad : {"0", "-2", "abc", "3x", ""}) {
        auto [rc, out] = ingest(cp, std::string("--checkpoint-every \"") + bad + "\"");
        EXPECT_EQ(rc, 1) << bad << ": " << out;
        EXPECT_TRUE(has(out, "--checkpoint-every needs a positive number of sources")) << out;
    }
    std::ofstream(dir.p / "m.npy") << "x";
    auto [rc, out] = aprn("ingest \"" + notes.string() + "\" -o \"" + cp.string() + "\" --embeddings \"" +
                          (dir.p / "m.npy").string() + "\" --checkpoint-every 3");
    EXPECT_EQ(rc, 1) << out;
    EXPECT_TRUE(has(out, "cannot be combined with --embeddings")) << out;
    EXPECT_FALSE(fs::exists(cp));
}

// T07 (review 6ae6cee §6): a reordered retry with one batch missing and a
// foreign receipt. The first run publishes two batches and rolls back the
// third; the retry reads the sources in reverse order. Resume skips by each
// source's digest, not its position, so it ingests exactly the four missing
// sources and the arena holds the ten rows of one run, each once. A ledger
// copied from another arena (whose receipts cover all ten) is refused before
// anything is skipped or written.
TEST_F(IngestCheckpoints, AReorderedRetryFillsTheMissingBatchAndAForeignReceiptIsRefused) {
    const fs::path one = dir.p / "one.aprn", cp = dir.p / "cp.aprn", other = dir.p / "other.aprn";
    ASSERT_EQ(ingest(one, "").first, 0);
    const auto sorted = [](const std::string& s) {
        std::vector<std::string> v;
        std::istringstream in(s);
        for (std::string l; std::getline(in, l);) v.push_back(l);
        std::sort(v.begin(), v.end());
        return v;
    };
    { std::ofstream(flag) << "1"; }
    ASSERT_EQ(ingest(cp, "--checkpoint-every 3").first, 1);
    ASSERT_EQ(ingest(other, "--checkpoint-every 3").first, 1);
    fs::remove(flag);
    const auto partial = rows(cp);
    ASSERT_EQ(std::count(partial.begin(), partial.end(), '\n'), 6);

    // The sources again, last first.
    const fs::path reversed = dir.p / "reversed.jsonl";
    {
        std::ifstream in(notes);
        std::vector<std::string> lines;
        for (std::string l; std::getline(in, l);) lines.push_back(l);
        std::ofstream out(reversed);
        for (auto it = lines.rbegin(); it != lines.rend(); ++it) out << *it << "\n";
    }
    const auto retry = [&](const fs::path& arena) {
        return aprn("ingest \"" + reversed.string() + "\" -o \"" + arena.string() + "\" " + common +
                    " --resume --checkpoint-every 3");
    };
    auto [rc, out] = retry(cp);
    ASSERT_EQ(rc, 0) << out;
    EXPECT_TRUE(has(out, "Resume:       6 of 10 source(s) already recorded")) << out;
    EXPECT_TRUE(has(out, "Checkpoints:  2 batches of up to 3 source(s)")) << out;
    const auto filled = rows(cp);
    EXPECT_EQ(sorted(filled), sorted(rows(one)));
    EXPECT_NE(filled, rows(one)) << "the four came last, in the retry's order";
    EXPECT_FALSE(core::write_journal_pending(cp));
    auto [again, again_out] = retry(cp);
    EXPECT_EQ(again, 0) << again_out;
    EXPECT_TRUE(has(again_out, "Nothing to ingest: all 10 source(s) are already recorded")) << again_out;

    // The foreign receipt: other's own ledger replaced by one's.
    const std::string before = rows(other);
    fs::copy_file(systems::lineage_path(one), systems::lineage_path(other), fs::copy_options::overwrite_existing);
    auto [frc, fout] = retry(other);
    EXPECT_EQ(frc, 1) << fout;
    EXPECT_TRUE(has(fout, "cannot trust the lineage ledger")) << fout;
    EXPECT_EQ(rows(other), before);
}
