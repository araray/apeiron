// tests/test_publication_boundary.cpp
// ============================================================================
// The publication boundary across operations (conformance review 6ae6cee,
// findings 2.1, 2.3, 3.1 and 3.2):
//   - An ingest after an interrupted in-place write rolls that write back
//     on the arena itself before it reads or copies anything, so its own
//     acknowledged rows survive every later reopen.
//   - A resume trusts only the arena's own ledger: a copied, edited or
//     missing ledger never certifies sources as already ingested.
//   - A symlink, another spelling or a hard link is not a second writer.
//   - The query encoder is chosen from a verified ledger only: with the
//     ledger missing or foreign, the implicit stub may not stand in for the
//     encoder of the stored vectors.
// ============================================================================

#include "apeiron/Apeiron.hpp"
#include "apeiron/core/WriteJournal.hpp"
#include "apeiron/core/WriterLock.hpp"
#include "apeiron/systems/Lineage.hpp"

#include "test_helpers.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <set>
#include <string>
#include <fcntl.h>
#include <sys/file.h>
#include <sys/wait.h>
#include <unistd.h>

using namespace apeiron;
namespace fs = std::filesystem;

namespace {

struct Dir {
    fs::path p;
    Dir() {
        p = fs::temp_directory_path() / ("aprn-pubb-" + std::to_string(::getpid()) + "-" +
                                         std::to_string(reinterpret_cast<uintptr_t>(this)));
        fs::create_directories(p);
    }
    ~Dir() {
        std::error_code ec;
        fs::remove_all(p, ec);
    }
};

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

constexpr const char* kTopics[] = {"river", "glacier", "salt marsh", "forest", "dune", "reef",
                                   "delta", "tundra", "lagoon", "canyon", "fjord", "steppe"};

/// Notes `from`..`to` (exclusive), one passage each.
void write_notes(const fs::path& file, int from, int to) {
    std::ofstream out(file);
    for (int i = from; i < to; ++i) {
        out << R"({"text":"Field note )" << i << " on the " << kTopics[i]
            << R"( survey, gauges read at dawn.","site":")" << kTopics[i] << R"("})" << "\n";
    }
}

/// A deterministic eight-float encoder over the text's bytes.
void write_encoder(const fs::path& script) {
    std::ofstream out(script);
    out << "import sys\n"
           "t = sys.stdin.read()\n"
           "v = [0.0] * 8\n"
           "for i, b in enumerate(t.encode()):\n"
           "    v[i % 8] += (b % 31) / 31.0\n"
           "n = sum(x * x for x in v) ** 0.5 or 1.0\n"
           "print(*[x / n for x in v])\n";
}

std::string g_pause_at;
void die_here(std::string_view where) {
    if (where == g_pause_at) ::_exit(42);
}

// A writer that pauses at a journal boundary: it reports through `ready`
// and waits for one byte on `go`: 'c' carries on to the commit, anything
// else dies there.
int g_ready = -1, g_go = -1;
void pause_here(std::string_view where) {
    if (where != g_pause_at) return;
    char c = 'r';
    (void)!::write(g_ready, &c, 1);
    if (::read(g_go, &c, 1) != 1 || c != 'c') ::_exit(42);
}

/// Texts a reader sees, sorted.
std::vector<std::string> texts(const fs::path& arena) {
    ArenaSession::Options o;
    o.read_only = true;
    auto s = ArenaSession::open(arena.string(), o);
    if (!s) return {"<unopenable>"};
    std::vector<std::string> out;
    const auto& ctx = s->executor_context();
    for (uint32_t n = 0; n < ctx.graph->num_nodes(); ++n) out.emplace_back(ctx.get_text(n));
    std::sort(out.begin(), out.end());
    return out;
}

bool holds(const std::vector<std::string>& rows, const std::string& needle) {
    return std::any_of(rows.begin(), rows.end(), [&](const std::string& r) { return has(r, needle); });
}

std::string slurp(const fs::path& p) {
    std::ifstream in(p, std::ios::binary);
    return {std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
}

/// Equal bytes, or the first offset where they differ (no dump of the file).
::testing::AssertionResult same_bytes(const std::string& now, const std::string& before) {
    if (now == before) return ::testing::AssertionSuccess();
    std::size_t i = 0;
    while (i < now.size() && i < before.size() && now[i] == before[i]) ++i;
    return ::testing::AssertionFailure() << "sizes " << now.size() << " and " << before.size()
                                         << ", first difference at byte " << i;
}

class PublicationBoundary : public ::testing::Test {
protected:
    Dir dir;
    fs::path enc = dir.p / "enc.py";
    fs::path first = dir.p / "first.jsonl";
    fs::path last = dir.p / "last.jsonl";
    std::string common;

    void SetUp() override {
        if (test::aprn_binary_path().empty()) GTEST_SKIP() << "aprn binary not built";
        write_encoder(enc);
        write_notes(first, 0, 6);
        write_notes(last, 6, 12);
        common = "--dim 8 --chunk-size 400 --graph-k 3 --embed-cmd \"python3 " + enc.string() + "\"";
    }

    std::pair<int, std::string> ingest(const fs::path& src, const fs::path& arena,
                                       const std::string& extra = "") {
        return aprn("ingest \"" + src.string() + "\" -o \"" + arena.string() + "\" " + common + " " + extra);
    }

    fs::path make(const std::string& name, const fs::path& src) {
        const fs::path a = dir.p / (name + ".aprn");
        auto [rc, out] = ingest(src, a);
        EXPECT_EQ(rc, 0) << out;
        return a;
    }

    /// A writable LOAD of `doc` into `arena` in a child that dies at `boundary`.
    void interrupt_load(const fs::path& arena, const fs::path& doc, const std::string& boundary) {
        const pid_t pid = ::fork();
        if (pid == 0) {
            ArenaSession::Options o;
            o.read_only = false;
            o.graph_k = 3;
            o.embed_cmd = "python3 " + enc.string();
            std::string why;
            auto s = ArenaSession::open(arena.string(), o, why);
            if (!s) ::_exit(3);
            g_pause_at = boundary;
            core::WriteJournal::crash_hook = &die_here;
            (void)s->load_file(doc.string(), "", "", false, 0, {});
            ::_exit(5);
        }
        int status = 0;
        ::waitpid(pid, &status, 0);
        ASSERT_TRUE(WIFEXITED(status));
        ASSERT_EQ(WEXITSTATUS(status), 42) << "the child did not reach " << boundary;
        ASSERT_TRUE(core::write_journal_pending(arena));
    }

    /// A LOAD of `doc` into `arena` in a child paused at `boundary`.
    struct Paused {
        pid_t pid = -1;
        int ready = -1, go = -1;
    };
    Paused pause_load(const fs::path& arena, const fs::path& doc, const std::string& boundary) {
        int r[2], g[2];
        EXPECT_EQ(::pipe(r), 0);
        EXPECT_EQ(::pipe(g), 0);
        const pid_t pid = ::fork();
        if (pid == 0) {
            ::close(r[0]);
            ::close(g[1]);
            g_ready = r[1];
            g_go = g[0];
            ArenaSession::Options o;
            o.read_only = false;
            o.graph_k = 3;
            o.embed_cmd = "python3 " + enc.string();
            std::string why;
            auto s = ArenaSession::open(arena.string(), o, why);
            if (!s) ::_exit(3);
            g_pause_at = boundary;
            core::WriteJournal::crash_hook = &pause_here;
            auto done = s->load_file(doc.string(), "", "", false, 0, {});
            ::_exit(done ? 0 : 4);
        }
        ::close(r[1]);
        ::close(g[0]);
        char c = 0;
        EXPECT_EQ(::read(r[0], &c, 1), 1) << "the writer did not reach " << boundary;
        return Paused{pid, r[0], g[1]};
    }
    static int finish(Paused& p, char how) {
        (void)!::write(p.go, &how, 1);
        int status = 0;
        ::waitpid(p.pid, &status, 0);
        ::close(p.ready);
        ::close(p.go);
        return WIFEXITED(status) ? WEXITSTATUS(status) : -1;
    }
};

}  // namespace

// Finding 2.1: the reviewer's sequence. A LOAD dies after flushing, before
// its commit; an ordinary ingest of another note follows. The ingest rolls
// the LOAD back on the arena first, so its own note survives every reopen
// and the interrupted passage never appears.
TEST_F(PublicationBoundary, AnIngestAfterAnInterruptedWriteKeepsItsOwnRowsThroughRecovery) {
    const fs::path pending = dir.p / "pending.txt";
    std::ofstream(pending) << "A deliberately temporary passage awaiting a decision about this transaction.";
    const fs::path later = dir.p / "later.jsonl";
    std::ofstream(later) << R"({"text":"A separately acknowledged note about the next set of observations."})" << "\n";
    for (const std::string boundary : {"journal", "pipeline", "adopted", "flushed"}) {
        SCOPED_TRACE(boundary);
        const fs::path a = make("a-" + boundary, first);
        interrupt_load(a, pending, boundary);
        auto [rc, out] = ingest(later, a);
        ASSERT_EQ(rc, 0) << out;
        EXPECT_TRUE(has(out, "rolled back an unfinished LOAD") || has(out, "discarded an incomplete"))
            << out;
        EXPECT_FALSE(core::write_journal_pending(a));
        for (int reopen = 0; reopen < 2; ++reopen) {
            // A writable open recovers nothing now: the acknowledged row stays.
            {
                ArenaSession::Options o;
                o.read_only = false;
                o.graph_k = 3;
                std::string why;
                auto s = ArenaSession::open(a.string(), o, why);
                ASSERT_TRUE(s.has_value()) << why;
                EXPECT_EQ(s->arena().journal_recovery().action, core::JournalRecovery::Action::None);
            }
            const auto rows = texts(a);
            EXPECT_EQ(rows.size(), 7u);
            EXPECT_TRUE(holds(rows, "separately acknowledged note"));
            EXPECT_FALSE(holds(rows, "deliberately temporary passage"));
        }
        // The ledger is the arena's own and records both runs.
        const auto bound = [&] {
            core::ArenaOptions o;
            o.path = a;
            o.read_only = true;
            o.create_if_missing = false;
            core::HyperArena h(o);
            return h.superblock().lineage_digest;
        }();
        const auto ledger = systems::read_ledger(a, bound);
        EXPECT_EQ(ledger.trust, systems::LedgerTrust::Verified);
        EXPECT_EQ(systems::recorded_runs(ledger).size(), 2u);
    }
}

// Finding 2.1, the receipt variant: after the interrupted LOAD, a resume of
// the same passage must ingest it (the LOAD never committed), not report it
// as already recorded.
TEST_F(PublicationBoundary, AResumeAfterAnInterruptedWriteIngestsWhatNeverCommitted) {
    const fs::path one = dir.p / "one.jsonl";
    std::ofstream(one) << R"({"text":"A deliberately temporary passage awaiting a decision about this transaction."})"
                       << "\n";
    const fs::path a = make("receipt", first);
    interrupt_load(a, one, "flushed");
    auto [rc, out] = ingest(one, a, "--resume");
    ASSERT_EQ(rc, 0) << out;
    EXPECT_FALSE(has(out, "already recorded")) << out;
    const auto rows = texts(a);
    EXPECT_EQ(rows.size(), 7u);
    EXPECT_TRUE(holds(rows, "deliberately temporary passage"));
    // And now the receipt is real.
    auto [rc2, out2] = ingest(one, a, "--resume");
    EXPECT_EQ(rc2, 0) << out2;
    EXPECT_TRUE(has(out2, "Nothing to ingest")) << out2;
}

// Finding 3.1: a ledger copied from another arena listed sources this one
// never held. A resume refuses it, writes nothing, and keeps the rows.
TEST_F(PublicationBoundary, AForeignOrMissingLedgerNeverCertifiesAResume) {
    const fs::path a = make("a", first);
    const fs::path b = make("b", last);
    const auto rows_before = texts(a);
    fs::copy_file(b.string() + ".lineage.jsonl", a.string() + ".lineage.jsonl",
                  fs::copy_options::overwrite_existing);
    const std::string arena_bytes = slurp(a);
    auto [rc, out] = ingest(last, a, "--resume");
    EXPECT_EQ(rc, 1) << out;
    EXPECT_TRUE(has(out, "cannot trust the lineage ledger")) << out;
    EXPECT_TRUE(has(out, "does not match the ledger this arena last recorded")) << out;
    EXPECT_FALSE(has(out, "already recorded")) << out;
    EXPECT_EQ(slurp(a), arena_bytes);
    EXPECT_EQ(texts(a), rows_before);

    fs::remove(a.string() + ".lineage.jsonl");
    auto [rc2, out2] = ingest(last, a, "--resume");
    EXPECT_EQ(rc2, 1) << out2;
    EXPECT_TRUE(has(out2, "is missing, but this arena recorded one")) << out2;
    EXPECT_EQ(slurp(a), arena_bytes);

    // Accepting the unknown lineage ingests every source as new.
    auto [rc3, out3] = ingest(last, a, "--resume --accept-unknown-lineage");
    EXPECT_EQ(rc3, 0) << out3;
    const auto rows = texts(a);
    EXPECT_EQ(rows.size(), 12u);
    EXPECT_TRUE(holds(rows, "Field note 6 on the delta"));
}

// The honest receipt still works: the same input twice against the
// arena's own ledger.
TEST_F(PublicationBoundary, AResumeAgainstTheArenasOwnLedgerIsAReceipt) {
    const fs::path a = make("own", first);
    auto [rc, out] = ingest(first, a, "--resume");
    EXPECT_EQ(rc, 0) << out;
    EXPECT_TRUE(has(out, "Nothing to ingest: all 6 source(s) are already recorded")) << out;
}

// Finding 2.3: two names for one arena are one writer.
TEST_F(PublicationBoundary, ASymlinkOrAnotherSpellingIsTheSameWriter) {
    const fs::path a = make("w", first);
    const fs::path link = dir.p / "alias.aprn";
    fs::create_symlink(a, link);
    fs::create_directories(dir.p / "sub");
    const fs::path spelled = dir.p / "sub" / ".." / "w.aprn";
    ArenaSession::Options o;
    o.read_only = false;
    o.graph_k = 3;
    std::string why;
    auto first_writer = ArenaSession::open(a.string(), o, why);
    ASSERT_TRUE(first_writer.has_value()) << why;
    for (const fs::path& alias : {link, spelled}) {
        SCOPED_TRACE(alias.string());
        auto second = ArenaSession::open(alias.string(), o, why);
        EXPECT_FALSE(second.has_value());
        EXPECT_TRUE(has(why, "is open for writing by another session")) << why;
    }
    // A reader through the alias sees the arena and its companions.
    ArenaSession::Options ro;
    ro.read_only = true;
    auto reader = ArenaSession::open(link.string(), ro, why);
    ASSERT_TRUE(reader.has_value()) << why;
    EXPECT_EQ(reader->arena_path(), fs::canonical(a).string());
    first_writer.reset();
    // Once the first writer is gone, the alias writes the same file, with
    // the same companions.
    auto via_link = ArenaSession::open(link.string(), o, why);
    ASSERT_TRUE(via_link.has_value()) << why;
    EXPECT_EQ(via_link->arena_path(), fs::canonical(a).string());
    EXPECT_FALSE(fs::exists(link.string() + ".lock"));
}

TEST_F(PublicationBoundary, AHardLinkedArenaIsRefusedWritableUnderEitherName) {
    const fs::path a = make("h", first);
    const fs::path link = dir.p / "hard.aprn";
    fs::create_hard_link(a, link);
    ArenaSession::Options o;
    o.read_only = false;
    o.graph_k = 3;
    for (const fs::path& name : {a, link}) {
        SCOPED_TRACE(name.string());
        std::string why;
        EXPECT_FALSE(ArenaSession::open(name.string(), o, why).has_value());
        EXPECT_TRUE(has(why, "has 2 names (hard links)")) << why;
    }
    // The CLI ingest refuses it too, and writes nothing.
    const std::string bytes = slurp(a);
    auto [rc, out] = ingest(last, link);
    EXPECT_EQ(rc, 1) << out;
    EXPECT_TRUE(has(out, "hard links")) << out;
    EXPECT_EQ(slurp(a), bytes);
    // Reading is fine, and one name again is writable.
    ArenaSession::Options ro;
    ro.read_only = true;
    EXPECT_TRUE(ArenaSession::open(link.string(), ro).has_value());
    fs::remove(link);
    std::string why;
    EXPECT_TRUE(ArenaSession::open(a.string(), o, why).has_value()) << why;
}

// The writer lock also covers the file itself: a lock taken through one
// name keeps a lock through a name the canonical path cannot see.
TEST_F(PublicationBoundary, TheWriterLockHoldsTheFileItself) {
    const fs::path a = make("f", first);
    auto held = core::WriterLock::acquire(a.string());
    ASSERT_TRUE(held.has_value()) << held.error();
    // A hard link made after the first lock: refused for its name count,
    // and its file lock is held regardless.
    const fs::path link = dir.p / "late.aprn";
    fs::create_hard_link(a, link);
    auto second = core::WriterLock::acquire(link.string());
    ASSERT_FALSE(second.has_value());
    EXPECT_TRUE(has(second.error(), "hard links")) << second.error();
    fs::remove(link);
    auto third = core::WriterLock::acquire((dir.p / "." / "f.aprn").string());
    ASSERT_FALSE(third.has_value());
    EXPECT_TRUE(has(third.error(), "is open for writing")) << third.error();
    held = std::unexpected(std::string("released"));
    // A writer that reached the file under a name the canonical path does
    // not see (a bind mount) holds the file's own lock: the sidecar is
    // free, and the open is still refused.
    const int fd = ::open(a.c_str(), O_RDONLY | O_CLOEXEC);
    ASSERT_GE(fd, 0);
    ASSERT_EQ(::flock(fd, LOCK_EX | LOCK_NB), 0);
    auto fourth = core::WriterLock::acquire(a.string());
    ASSERT_FALSE(fourth.has_value());
    EXPECT_TRUE(has(fourth.error(), "is open for writing")) << fourth.error();
    EXPECT_TRUE(has(fourth.error(), fs::canonical(a).string() + " is held")) << fourth.error();
    ::close(fd);
    EXPECT_TRUE(core::WriterLock::acquire(a.string()).has_value());
}

// Finding 3.2: with the ledger missing or foreign, a text query without a
// named encoder is refused instead of ranked by the stub; a named encoder
// is used as given, and lexical search is unaffected.
TEST_F(PublicationBoundary, AnUnverifiedLedgerNeverChoosesTheQueryEncoder) {
    const fs::path a = make("q", first);
    // A ledger from a stub-encoded arena, to swap in.
    const fs::path stub = dir.p / "stub.aprn";
    {
        auto [rc, out] = aprn("ingest \"" + first.string() + "\" -o \"" + stub.string() +
                              "\" --dim 8 --chunk-size 400 --graph-k 3");
        ASSERT_EQ(rc, 0) << out;
    }
    const std::string named = " --embed-cmd \"python3 " + enc.string() + "\"";
    const auto search = [&](const std::string& extra) {
        return aprn("cql -f \"" + a.string() + "\" --json" + extra + " 'SEARCH \"salt marsh survey\" k=2'");
    };
    // Intact: the named encoder answers; the implicit stub is refused for drift.
    EXPECT_EQ(search(named).first, 0);
    EXPECT_NE(search("").first, 0);
    const fs::path ledger = a.string() + ".lineage.jsonl";
    const std::string own = slurp(ledger);
    for (const std::string state : {"missing", "swapped"}) {
        SCOPED_TRACE(state);
        if (state == "missing") fs::remove(ledger);
        else fs::copy_file(stub.string() + ".lineage.jsonl", ledger, fs::copy_options::overwrite_existing);
        auto [rc, out] = search("");
        EXPECT_NE(rc, 0) << out;
        EXPECT_TRUE(has(out, "encoder of the stored vectors is unknown")) << out;
        auto [nrc, nout] = search(named);
        EXPECT_EQ(nrc, 0) << nout;
        auto [lrc, lout] = aprn("cql -f \"" + a.string() +
                                "\" --dialect 2 --json 'SEARCH \"salt\" mode=lexical k=2'");
        EXPECT_EQ(lrc, 0) << lout;
        EXPECT_TRUE(has(lout, "\"status\":\"OK\"")) << lout;
        // Dialect 2's dense search reports the same refusal as an error.
        auto [drc, dout] = aprn("cql -f \"" + a.string() +
                                "\" --dialect 2 --json 'SEARCH \"salt\" mode=dense k=2'");
        EXPECT_NE(drc, 0) << dout;
        EXPECT_FALSE(has(dout, "\"status\":\"OK\"")) << dout;
        std::ofstream(ledger, std::ios::binary | std::ios::trunc) << own;
    }
}

// Finding 2.2: a reader in another process never sees a write between its
// journal and its commit. While the writer is paused at each boundary, a
// session, `aprn cql` and `aprn export` are refused; a second writer is
// refused; after a crash the reader is refused until recovery, after a
// commit it sees the committed rows.
TEST_F(PublicationBoundary, AReaderNeverSeesAWriteInProgress) {
    const fs::path pending = dir.p / "pending.txt";
    std::ofstream(pending) << "A deliberately temporary passage awaiting a decision about this transaction.";
    for (const std::string boundary : {"journal", "pipeline", "adopted", "flushed"}) {
        for (const char how : {'x', 'c'}) {
            SCOPED_TRACE(boundary + (how == 'c' ? " then commit" : " then die"));
            const fs::path a = make(std::string("r-") + boundary + how, first);
            auto paused = pause_load(a, pending, boundary);
            ArenaSession::Options ro;
            ro.read_only = true;
            std::string why;
            EXPECT_FALSE(ArenaSession::open(a.string(), ro, why).has_value());
            EXPECT_TRUE(has(why, "is being written in place")) << why;
            auto [qrc, qout] = aprn("cql -f \"" + a.string() + "\" --json STATS");
            EXPECT_NE(qrc, 0) << qout;
            auto [erc, eout] = aprn("export \"" + a.string() + "\" --format json");
            EXPECT_NE(erc, 0) << eout;
            EXPECT_FALSE(has(eout, "deliberately temporary passage")) << eout;
            auto [wrc, wout] = aprn("cql -f \"" + a.string() + "\" --write --json STATS");
            EXPECT_NE(wrc, 0) << wout;
            const int code = finish(paused, how);
            if (how == 'c') {
                ASSERT_EQ(code, 0);
                const auto rows = texts(a);
                EXPECT_EQ(rows.size(), 7u);
                EXPECT_TRUE(holds(rows, "deliberately temporary passage"));
            } else {
                ASSERT_EQ(code, 42);
                EXPECT_FALSE(ArenaSession::open(a.string(), ro, why).has_value());
                EXPECT_TRUE(has(why, "unfinished write")) << why;
                {
                    ArenaSession::Options w;
                    w.read_only = false;
                    w.graph_k = 3;
                    ASSERT_TRUE(ArenaSession::open(a.string(), w, why).has_value()) << why;
                }
                const auto rows = texts(a);
                EXPECT_EQ(rows.size(), 6u);
                EXPECT_FALSE(holds(rows, "deliberately temporary passage"));
            }
        }
    }
}

// The other direction: a write does not begin under an open reader, in
// another process or this one, and leaves the arena as it was.
TEST_F(PublicationBoundary, AnInPlaceWriteWaitsForNoReaderAndIsRefused) {
    const fs::path a = make("held", first);
    const fs::path more = dir.p / "more.txt";
    std::ofstream(more) << "Another passage about the river survey, read at dusk.";
    ArenaSession::Options ro;
    ro.read_only = true;
    ArenaSession::Options w;
    w.read_only = false;
    w.graph_k = 3;
    w.embed_cmd = "python3 " + enc.string();
    std::string why;
    // A first writable session registers its component types; the bytes
    // compared below are the arena after that, so only a refused write
    // could change them.
    ASSERT_TRUE(ArenaSession::open(a.string(), w, why).has_value()) << why;
    const std::string bytes = slurp(a);
    {
        auto reader = ArenaSession::open(a.string(), ro, why);
        ASSERT_TRUE(reader.has_value()) << why;
        // Another process.
        auto [rc, out] = aprn("cql -f \"" + a.string() + "\" --write --embed-cmd \"python3 " + enc.string() +
                              "\" --json 'LOAD \"" + more.string() + "\"'");
        EXPECT_NE(rc, 0) << out;
        EXPECT_TRUE(has(out, "open read-only elsewhere")) << out;
        EXPECT_TRUE(same_bytes(slurp(a), bytes)) << "after the refused LOAD in another process";
        // This process.
        auto writer = ArenaSession::open(a.string(), w, why);
        ASSERT_TRUE(writer.has_value()) << why;
        auto r = writer->load_file(more.string(), "", "", false, 0, {});
        ASSERT_FALSE(r.has_value());
        EXPECT_TRUE(has(r.error(), "open read-only elsewhere")) << r.error();
        EXPECT_FALSE(core::write_journal_pending(a));
        EXPECT_TRUE(same_bytes(slurp(a), bytes)) << "after the refused LOAD in this process";
        // A read-only HyperArena counts the same as a session.
        EXPECT_EQ(reader->live_entities().size(), 6u);
    }
    EXPECT_TRUE(same_bytes(slurp(a), bytes)) << "after the writer closed";
    {
        auto writer = ArenaSession::open(a.string(), w, why);
        ASSERT_TRUE(writer.has_value()) << why;
        auto r = writer->load_file(more.string(), "", "", false, 0, {});
        ASSERT_TRUE(r.has_value()) << r.error();
    }
    EXPECT_EQ(texts(a).size(), 7u);
    // The admission sidecar sits beside the canonical path and is reused.
    EXPECT_TRUE(fs::exists(fs::canonical(a).string() + ".readers"));
}

// ---- Graph images (finding 2.4) ----------------------------------------------

namespace {

/// The relation pairs (lower node first) a reader sees.
std::set<std::pair<uint32_t, uint32_t>> pairs_of(const fs::path& arena) {
    ArenaSession::Options o;
    o.read_only = true;
    std::set<std::pair<uint32_t, uint32_t>> out;
    auto s = ArenaSession::open(arena.string(), o);
    if (!s) return {{UINT32_MAX, UINT32_MAX}};
    s->graph().for_each_edge([&](uint32_t a, const core::HalfEdge& e) {
        out.emplace(std::min(a, e.target), std::max(a, e.target));
    });
    return out;
}

core::Superblock superblock_of(const fs::path& arena) {
    core::Superblock sb{};
    std::ifstream in(arena, std::ios::binary);
    in.read(reinterpret_cast<char*>(&sb), sizeof sb);
    return sb;
}

/// The first pair of nodes below `n` that `pairs` does not hold.
std::pair<uint32_t, uint32_t> unlinked(const std::set<std::pair<uint32_t, uint32_t>>& pairs, uint32_t n,
                                       std::pair<uint32_t, uint32_t> skip = {UINT32_MAX, UINT32_MAX}) {
    for (uint32_t i = 0; i < n; ++i)
        for (uint32_t j = i + 1; j < n; ++j)
            if (!pairs.contains({i, j}) && std::pair{i, j} != skip) return {i, j};
    return {0, 0};
}

uint64_t g_die_at_record = 0;
void die_at_record(uint64_t written) {
    if (written == g_die_at_record) ::_exit(42);
}

}  // namespace

// The review's model: the live image of one valid save is partly
// overwritten with records of the next while the header still names the
// first. Every record is well formed, so only the committed digest tells;
// the reader then answers nothing from the graph, in either dialect, and
// says why, instead of showing a graph that is neither save.
TEST_F(PublicationBoundary, AMixedGraphImageIsRefusedNotShown) {
    write_notes(first, 0, 12);
    const fs::path a = make("mixed-a", first);
    const fs::path b = dir.p / "mixed-b.aprn";
    fs::copy_file(a, b);
    fs::copy_file(a.string() + ".lineage.jsonl", b.string() + ".lineage.jsonl");
    const auto before = pairs_of(a);
    ASSERT_GT(before.size(), 6u);
    const auto [x, y] = unlinked(before, 12);
    ASSERT_NE(x, y);
    // A fresh ingest's entity ids are its node ids.
    auto [lrc, lout] = aprn("cql -f \"" + b.string() + "\" --write --json 'LINK " + std::to_string(x) + " " +
                            std::to_string(y) + "'");
    ASSERT_EQ(lrc, 0) << lout;
    const auto after = pairs_of(b);
    ASSERT_EQ(after.size(), before.size() + 1);
    const core::Superblock sa = superblock_of(a), sbb = superblock_of(b);
    ASSERT_EQ(sa.version, kArenaVersionEdgeImage);
    ASSERT_NE(sa.edge_store_digest, 0u);
    // The save after the LINK went beside the live image.
    EXPECT_NE(sbb.edge_store_image, sa.edge_store_image);
    const std::string bbytes = slurp(b);
    for (const uint64_t n : {uint64_t{4}, sa.edge_count}) {
        SCOPED_TRACE("first " + std::to_string(n) + " records");
        const fs::path d = dir.p / ("mixed-" + std::to_string(n) + ".aprn");
        fs::copy_file(a, d);
        {
            std::fstream io(d, std::ios::in | std::ios::out | std::ios::binary);
            io.seekp(static_cast<std::streamoff>(sa.edge_store_offset + sa.edge_store_image));
            io.write(bbytes.data() + sbb.edge_store_offset + sbb.edge_store_image,
                     static_cast<std::streamsize>(n * 24));
        }
        ArenaSession::Options ro;
        ro.read_only = true;
        std::string why;
        auto s = ArenaSession::open(d.string(), ro, why);
        ASSERT_TRUE(s.has_value()) << why;
        EXPECT_EQ(s->graph_source(), ArenaSession::GraphSource::Withheld);
        EXPECT_TRUE(has(s->graph_source_detail(), "digest")) << s->graph_source_detail();
        auto [rc1, out1] = aprn("cql -f \"" + d.string() + "\" --json STATS");
        EXPECT_NE(rc1, 0) << out1;
        EXPECT_TRUE(has(out1, "withheld")) << out1;
        auto [rc2, out2] = aprn("cql -f \"" + d.string() + "\" --dialect 2 --json STATS");
        EXPECT_EQ(rc2, 4) << out2;
        EXPECT_TRUE(has(out2, "UNAVAILABLE")) << out2;
        EXPECT_TRUE(has(out2, "withheld")) << out2;
        auto [rc3, out3] = aprn("cql -f \"" + d.string() + "\" --json HELP");
        EXPECT_EQ(rc3, 0) << out3;
        // Nothing overwrites it either.
        auto [rc4, out4] = aprn("cql -f \"" + d.string() + "\" --write --json 'LINK " + std::to_string(x) + " " +
                                std::to_string(y) + "'");
        EXPECT_NE(rc4, 0) << out4;
    }
}

// A relation op changes the edge store and the assertion history, and the
// two publish together: a LINK that dies inside the store's record loop
// leaves a journal, and the next writable open restores both.
TEST_F(PublicationBoundary, AnInterruptedLinkRestoresRelationsAndAssertionsTogether) {
    write_notes(first, 0, 12);
    const fs::path a = make("link", first);
    const fs::path assertions = a.string() + ".assertions.jsonl";
    ArenaSession::Options w;
    w.read_only = false;
    w.graph_k = 3;
    std::string why;
    // One committed manual link first, so the history exists.
    const auto first_pair = unlinked(pairs_of(a), 12);
    {
        auto s = ArenaSession::open(a.string(), w, why);
        ASSERT_TRUE(s.has_value()) << why;
        const auto& live = s->live_entities();
        ASSERT_TRUE(systems::link(*s, live[first_pair.first], live[first_pair.second], 0.5f).has_value());
    }
    ASSERT_TRUE(fs::exists(assertions));
    const auto before = pairs_of(a);
    const auto [x, y] = unlinked(before, 12);
    ASSERT_NE(x, y);
    const std::string history = slurp(assertions);
    for (const uint64_t at : {uint64_t{0}, uint64_t{2}}) {
        SCOPED_TRACE("dies after record " + std::to_string(at));
        const pid_t pid = ::fork();
        if (pid == 0) {
            auto s = ArenaSession::open(a.string(), w, why);
            if (!s) ::_exit(3);
            const auto& live = s->live_entities();
            g_die_at_record = at;
            core::EdgeStore::crash_hook = &die_at_record;
            (void)systems::link(*s, live[x], live[y], 0.5f);
            ::_exit(5);
        }
        int status = 0;
        ::waitpid(pid, &status, 0);
        ASSERT_TRUE(WIFEXITED(status));
        ASSERT_EQ(WEXITSTATUS(status), 42);
        ASSERT_TRUE(core::write_journal_pending(a));
        EXPECT_GT(slurp(assertions).size(), history.size());  // the history was written first
        {
            auto s = ArenaSession::open(a.string(), w, why);
            ASSERT_TRUE(s.has_value()) << why;
        }
        EXPECT_FALSE(core::write_journal_pending(a));
        EXPECT_EQ(slurp(assertions), history);
        EXPECT_EQ(pairs_of(a), before);
    }
    // Uninterrupted, both change; a reader holds it off.
    {
        ArenaSession::Options ro;
        ro.read_only = true;
        auto reader = ArenaSession::open(a.string(), ro, why);
        ASSERT_TRUE(reader.has_value()) << why;
        auto s = ArenaSession::open(a.string(), w, why);
        ASSERT_TRUE(s.has_value()) << why;
        const auto& live = s->live_entities();
        auto refused = systems::link(*s, live[x], live[y], 0.5f);
        ASSERT_FALSE(refused.has_value());
        EXPECT_TRUE(has(refused.error(), "open read-only elsewhere")) << refused.error();
    }
    EXPECT_EQ(slurp(assertions), history);
    {
        auto s = ArenaSession::open(a.string(), w, why);
        ASSERT_TRUE(s.has_value()) << why;
        const auto& live = s->live_entities();
        ASSERT_TRUE(systems::link(*s, live[x], live[y], 0.5f).has_value());
    }
    EXPECT_GT(slurp(assertions).size(), history.size());
    EXPECT_EQ(pairs_of(a).size(), before.size() + 1);
    EXPECT_FALSE(core::write_journal_pending(a));
}
