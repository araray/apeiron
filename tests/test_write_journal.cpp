// tests/test_write_journal.cpp
// ============================================================================
// The rollback journal for in-place writes (spec v1.1 ING-01, STO-01, T16:
// "fail after each staging boundary"). A LOAD or INSERT interrupted at any
// boundary leaves the arena, on the next writable open, exactly as it was
// before the write; the same write then gives the same result as on an
// untouched copy. In-process failures roll back too. Incomplete journals
// are discarded, corrupt ones refused, and readers refuse a write in
// progress and any pending journal.
// ============================================================================

#include "apeiron/Apeiron.hpp"
#include "apeiron/core/WriteJournal.hpp"
#include "apeiron/core/WriterLock.hpp"
#include "apeiron/query/Executor.hpp"

#include "test_helpers.hpp"

#include <gtest/gtest.h>

#include <cstddef>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <regex>
#include <sstream>
#include <string>
#include <sys/wait.h>
#include <unistd.h>

using namespace apeiron;
namespace fs = std::filesystem;

namespace {

constexpr uint32_t kDim = 8;

struct ScratchDir {
    fs::path p;
    ScratchDir() {
        p = fs::temp_directory_path() /
            ("aprn-journal-" + std::to_string(::getpid()) + "-" + std::to_string(reinterpret_cast<uintptr_t>(this)));
        fs::create_directories(p);
    }
    ~ScratchDir() {
        std::error_code ec;
        fs::remove_all(p, ec);
    }
};

std::string prose(int seed, int words) {
    static const char* w[] = {"river", "salt", "marker", "station", "reading", "ice", "ocean", "delta",
                              "survey", "basin", "current", "shelf", "tide", "gauge", "silt"};
    std::string out;
    unsigned s = static_cast<unsigned>(seed) * 2654435761u + 7u;
    for (int i = 0; i < words; ++i) {
        s = s * 1103515245u + 12345u;
        out += w[(s >> 16) % 15];
        out += (i % 12 == 11) ? ". " : " ";
    }
    return out;
}

/// A 12-row arena with a stored graph, then closed.
void build_arena(const fs::path& arena, uint64_t capacity = 1024) {
    core::ArenaOptions opts;
    opts.path = arena;
    opts.size_mb = 8;
    opts.entity_capacity = capacity;
    core::HyperArena a(opts);
    systems::IngestConfig cfg;
    cfg.chunk.chunk_size = 160;
    cfg.chunk.chunk_overlap = 0;
    cfg.chunk.min_chunk_len = 16;
    cfg.build_graph = true;
    cfg.graph_k = 3;
    cfg.hnsw.dim = kDim;
    systems::IngestPipeline pipeline(a, std::make_unique<systems::StubEmbeddingProvider>(kDim), cfg);
    const fs::path doc = arena.string() + ".seed.txt";
    std::ofstream(doc) << prose(1, 4000);
    auto r = pipeline.ingest_file(doc);
    ASSERT_TRUE(r.has_value()) << r.error();
    auto saved = core::EdgeStore::save_graph(a, pipeline.graph());
    ASSERT_TRUE(saved.ok) << saved.error;
    a.flush();
    fs::remove(doc);
}

std::optional<ArenaSession> open_session(const fs::path& arena, bool writable, std::string* why = nullptr) {
    ArenaSession::Options o;
    o.read_only = !writable;
    o.graph_k = 3;
    std::string w;
    auto s = ArenaSession::open(arena.string(), o, w);
    if (why) *why = w;
    return s;
}

/// Everything a reader can observe, without the generation counter.
std::string fingerprint(const fs::path& arena) {
    auto s = open_session(arena, false);
    if (!s) return "<unopenable>";
    query::Executor ex(s->executor_context());
    std::string out;
    for (const char* q : {"STATS", "SELECT * FROM nodes LIMIT 10000", "SELECT * FROM edges LIMIT 10000",
                          "NEAREST 0 k=5", "NEAREST 3 k=5"}) {
        out += ex.run(q).format_json();
        out += "\n";
    }
    for (uint32_t n = 0; n < s->executor_context().graph->num_nodes(); ++n) {
        out += s->executor_context().get_text ? std::string(s->executor_context().get_text(n)) : "";
        out += "|";
        out += s->executor_context().get_metadata ? s->executor_context().get_metadata(n) : "";
        out += "\n";
    }
    for (const auto& suffix : core::WriteJournal::companion_suffixes()) {
        const fs::path p = arena.string() + suffix;
        std::error_code ec;
        out += suffix + "=" + (fs::exists(p, ec) ? std::to_string(fs::file_size(p, ec)) : "-") + "\n";
    }
    static const std::regex gen(R"("generation":\d+,?)");
    return std::regex_replace(out, gen, "");
}

/// Bytes that differ between two arena files of the same size, outside
/// the flip epoch and the checksum over it, in both superblock copies (a
/// recovering open flips once more than an untouched copy).
std::size_t differing_bytes(const fs::path& a, const fs::path& b) {
    std::ifstream fa(a, std::ios::binary), fb(b, std::ios::binary);
    std::string x((std::istreambuf_iterator<char>(fa)), {}), y((std::istreambuf_iterator<char>(fb)), {});
    if (x.size() != y.size()) return std::max(x.size(), y.size());
    core::Superblock sb;
    std::memcpy(&sb, x.data(), sizeof sb);
    const auto masked = [&](std::size_t i) {
        for (const std::size_t base : {std::size_t{0}, static_cast<std::size_t>(sb.backup_sb_offset)}) {
            if (i >= base + offsetof(core::Superblock, sb_epoch) &&
                i < base + offsetof(core::Superblock, sb_checksum) + sizeof(uint64_t))
                return true;
        }
        return false;
    };
    std::size_t n = 0;
    for (std::size_t i = 0; i < x.size(); ++i) n += x[i] != y[i] && !masked(i);
    return n;
}

/// The live HNSW bytes of an arena file (header, used node slots, used
/// upper-layer pool), read independently of the journal's own ranges.
std::string live_hnsw(const fs::path& arena) {
    std::ifstream f(arena, std::ios::binary);
    std::string x((std::istreambuf_iterator<char>(f)), {});
    core::Superblock sb;
    std::memcpy(&sb, x.data(), sizeof sb);
    core::HNSWHeader h;
    std::memcpy(&h, x.data() + sb.graph_offset, sizeof h);
    const std::size_t entry = sizeof(core::HNSWNodeMeta) + std::size_t{h.M0} * 4;
    const std::size_t nodes = sb.graph_offset + sizeof h;
    const std::size_t upper = nodes + std::size_t{h.max_nodes} * entry;
    return x.substr(sb.graph_offset, sizeof h + h.node_count * entry) + "|" + x.substr(upper, h.upper_pool_used);
}

uint32_t upper_pool_used(const fs::path& arena) {
    std::ifstream f(arena, std::ios::binary);
    std::string x((std::istreambuf_iterator<char>(f)), {});
    core::Superblock sb;
    std::memcpy(&sb, x.data(), sizeof sb);
    core::HNSWHeader h;
    std::memcpy(&h, x.data() + sb.graph_offset, sizeof h);
    return h.upper_pool_used;
}

void copy_arena(const fs::path& from, const fs::path& to) {
    fs::copy_file(from, to, fs::copy_options::overwrite_existing);
    for (const auto& suffix : core::WriteJournal::companion_suffixes()) {
        std::error_code ec;
        if (fs::exists(from.string() + suffix)) fs::copy_file(from.string() + suffix, to.string() + suffix,
                                                             fs::copy_options::overwrite_existing, ec);
    }
}

std::expected<std::string, std::string> load(const fs::path& arena, const fs::path& doc) {
    auto s = open_session(arena, true);
    if (!s) return std::unexpected(std::string("cannot open"));
    return s->load_file(doc.string(), "", "", false, 0, {});
}

std::string g_crash_at;
void crash_here(std::string_view where) {
    if (where == g_crash_at) ::_exit(42);
}

/// Run `body` in a child that dies at `boundary`; the exit status.
template <class F>
int crash_child(const std::string& boundary, F&& body) {
    const pid_t pid = ::fork();
    if (pid == 0) {
        g_crash_at = boundary;
        core::WriteJournal::crash_hook = &crash_here;
        body();
        ::_exit(0);
    }
    int status = 0;
    ::waitpid(pid, &status, 0);
    return WIFEXITED(status) ? WEXITSTATUS(status) : -1;
}

class WriteJournalTest : public ::testing::Test {
protected:
    ScratchDir dir;
    fs::path arena = dir.p / "a.aprn";
    fs::path pristine = dir.p / "pristine.aprn";
    fs::path doc = dir.p / "more.txt";

    void SetUp() override {
        build_arena(arena);
        std::ofstream(doc) << prose(2, 8000);
        // A writable open migrates legacy fields once; do it before
        // taking the reference copy so both start from the same bytes.
        { auto s = open_session(arena, true); ASSERT_TRUE(s.has_value()); }
        copy_arena(arena, pristine);
    }
};

}  // namespace

TEST_F(WriteJournalTest, ACommittedLoadLeavesNoJournal) {
    const std::string before = fingerprint(arena);
    auto r = load(arena, doc);
    ASSERT_TRUE(r.has_value()) << r.error();
    EXPECT_FALSE(core::write_journal_pending(arena));
    EXPECT_NE(fingerprint(arena), before);
    auto s = open_session(arena, true);
    ASSERT_TRUE(s.has_value());
    EXPECT_EQ(s->arena().journal_recovery().action, core::JournalRecovery::Action::None);
}

TEST_F(WriteJournalTest, ALoadInterruptedAtAnyBoundaryRollsBackAndThenReplaysTheSame) {
    const std::string before = fingerprint(arena);
    auto expected = load(pristine, doc);
    ASSERT_TRUE(expected.has_value()) << expected.error();
    const std::string after = fingerprint(pristine);
    const std::string hnsw_before = live_hnsw(arena);
    ASSERT_GT(upper_pool_used(arena), 0u) << "the arena needs upper HNSW layers for this test";
    ASSERT_GT(upper_pool_used(pristine), upper_pool_used(arena)) << "the load must add upper-layer nodes";
    for (const std::string boundary : {"journal", "pipeline", "adopted", "flushed"}) {
        SCOPED_TRACE(boundary);
        const fs::path work = dir.p / ("crash-" + boundary + ".aprn");
        copy_arena(arena, work);
        const int code = crash_child(boundary, [&] { (void)load(work, doc); });
        ASSERT_EQ(code, 42) << "the child did not reach " << boundary;
        ASSERT_TRUE(core::write_journal_pending(work));
        // A reader refuses the torn file while no writer holds the lock.
        std::string why;
        EXPECT_FALSE(open_session(work, false, &why).has_value());
        EXPECT_NE(why.find("unfinished write"), std::string::npos) << why;
        {
            auto s = open_session(work, true, &why);
            ASSERT_TRUE(s.has_value()) << why;
            EXPECT_EQ(s->arena().journal_recovery().action, core::JournalRecovery::Action::RolledBack);
            EXPECT_EQ(s->arena().journal_recovery().operation, "LOAD");
        }
        EXPECT_FALSE(core::write_journal_pending(work));
        EXPECT_EQ(fingerprint(work), before);
        EXPECT_TRUE(live_hnsw(work) == hnsw_before) << "the stored HNSW index was not restored";
        auto again = load(work, doc);
        ASSERT_TRUE(again.has_value()) << again.error();
        EXPECT_EQ(*again, *expected);
        EXPECT_EQ(fingerprint(work), after);
        // The replay starts from the same bytes, so it writes the same file.
        EXPECT_EQ(differing_bytes(work, pristine), 0u);
    }
}

TEST_F(WriteJournalTest, AnInterruptedInsertRollsBackItsMetadataSlotToo) {
    const std::string before = fingerprint(arena);
    const int code = crash_child("adopted", [&] {
        auto s = open_session(arena, true);
        (void)s->insert_node("a gauge reading with notes", {}, false, R"({"site":"north"})", true);
    });
    ASSERT_EQ(code, 42);
    { auto s = open_session(arena, true); ASSERT_TRUE(s.has_value()); }
    EXPECT_EQ(fingerprint(arena), before);
    // The id is reused by an insert without metadata: it must not inherit
    // the rolled-back row's metadata.
    auto s = open_session(arena, true);
    auto id = s->insert_node("a plain gauge reading", {}, false, "", false);
    ASSERT_TRUE(id.has_value()) << id.error();
    const auto node = s->node_of(*id);
    ASSERT_TRUE(node.has_value());
    EXPECT_EQ(s->executor_context().get_metadata(*node), "");
}

TEST_F(WriteJournalTest, AFailedLoadInProcessRollsBack) {
    const std::string before = fingerprint(arena);
    {
        ArenaSession::Options o;
        o.read_only = false;
        o.graph_k = 3;
        o.embed_cmd = "false";  // the encoder fails on the first chunk
        auto s = ArenaSession::open(arena.string(), o);
        ASSERT_TRUE(s.has_value());
        auto r = s->load_file(doc.string(), "", "", false, 0, {});
        ASSERT_FALSE(r.has_value());
        EXPECT_NE(r.error().find("rolled back"), std::string::npos) << r.error();
        EXPECT_FALSE(core::write_journal_pending(arena));
    }
    EXPECT_EQ(fingerprint(arena), before);
}

TEST_F(WriteJournalTest, AnIncompleteJournalIsDiscardedAndACorruptOneRefused) {
    const fs::path work = dir.p / "w.aprn";
    copy_arena(arena, work);
    ASSERT_EQ(crash_child("journal", [&] { (void)load(work, doc); }), 42);
    const fs::path j = core::WriteJournal::path_for(work);
    const auto size = fs::file_size(j);
    // Corrupt: a flipped byte inside a complete journal.
    {
        std::fstream f(j, std::ios::in | std::ios::out | std::ios::binary);
        f.seekg(100);
        char c = 0;
        f.read(&c, 1);
        c = static_cast<char>(c ^ 0x5A);
        f.seekp(100);
        f.write(&c, 1);
    }
    std::string why;
    EXPECT_FALSE(open_session(work, true, &why).has_value());
    EXPECT_NE(why.find("cannot be applied"), std::string::npos) << why;
    EXPECT_TRUE(fs::exists(j));  // nothing guessed, nothing removed
    // Incomplete: cut before its trailer. The write had not started.
    fs::resize_file(j, size - 3);
    {
        auto s = open_session(work, true, &why);
        ASSERT_TRUE(s.has_value()) << why;
        EXPECT_EQ(s->arena().journal_recovery().action, core::JournalRecovery::Action::DiscardedIncomplete);
    }
    EXPECT_FALSE(fs::exists(j));
    EXPECT_EQ(fingerprint(work), fingerprint(arena));
}

// Review 6ae6cee, finding 2.2: a reader is never admitted to bytes that
// are not committed. A live writer's in-place write holds the readers'
// sidecar exclusively, so a reader is refused for that; a journal on disk
// is refused whether or not a writer holds the writer lock (it is either
// a write in progress or a write that died).
TEST_F(WriteJournalTest, AReaderRefusesAWriteInProgressAndAnyPendingJournal) {
    std::string why;
    {
        auto lock = core::WriterLock::acquire(arena.string());
        ASSERT_TRUE(lock.has_value());
        EXPECT_FALSE(core::writer_lock_held(dir.p / "nothing.aprn"));
        EXPECT_TRUE(core::writer_lock_held(arena));
        EXPECT_TRUE(open_session(arena, false).has_value());  // no write in progress
        auto writing = core::ReaderLock::exclude_readers(arena.string());
        ASSERT_TRUE(writing.has_value()) << writing.error();
        EXPECT_FALSE(open_session(arena, false, &why).has_value());
        EXPECT_NE(why.find("is being written in place"), std::string::npos) << why;
        writing = std::unexpected(std::string("released"));
        std::ofstream(core::WriteJournal::path_for(arena)) << "APRNJRN1";
        EXPECT_FALSE(open_session(arena, false, &why).has_value());
        EXPECT_NE(why.find("unfinished write"), std::string::npos) << why;
    }
    EXPECT_FALSE(core::writer_lock_held(arena));
    EXPECT_FALSE(open_session(arena, false, &why).has_value());
    fs::remove(core::WriteJournal::path_for(arena));
    EXPECT_TRUE(open_session(arena, false).has_value());
    // And the other way round: a journal does not begin under a reader.
    auto reader = open_session(arena, false);
    ASSERT_TRUE(reader.has_value());
    core::ArenaOptions o;
    o.path = arena;
    o.create_if_missing = false;
    core::HyperArena a(o);
    auto j = core::WriteJournal::begin(a, arena, "probe");
    ASSERT_FALSE(j.has_value());
    EXPECT_NE(j.error().find("open read-only elsewhere"), std::string::npos) << j.error();
    EXPECT_FALSE(core::write_journal_pending(arena));
}

TEST_F(WriteJournalTest, AWriteRefusesToBeginOverAPendingJournal) {
    auto s = open_session(arena, true);
    ASSERT_TRUE(s.has_value());
    std::ofstream(core::WriteJournal::path_for(arena)) << "x";
    auto r = s->load_file(doc.string(), "", "", false, 0, {});
    ASSERT_FALSE(r.has_value());
    EXPECT_NE(r.error().find("refused before writing"), std::string::npos) << r.error();
    fs::remove(core::WriteJournal::path_for(arena));
}

TEST_F(WriteJournalTest, ARollbackRestoresTheRegistryTheFreeListAndComponentSlots) {
    struct Probe {
        uint64_t v;
    };
    core::ArenaOptions o;
    o.path = arena;
    o.create_if_missing = false;
    core::HyperArena a(o);
    const uint32_t registered = a.components().registered_count();
    const uint64_t live = a.entities().count();
    auto j = core::WriteJournal::begin(a, arena, "probe");
    ASSERT_TRUE(j.has_value()) << j.error();
    EXPECT_GT(j->saved_bytes(), 0u);
    const auto comp = a.components().register_component<Probe>("JournalProbe");
    ASSERT_TRUE(comp.has_value());
    const auto e = a.entities().allocate();
    ASSERT_TRUE(e.has_value());
    a.components().get<Probe>(*comp, *e)->v = 77;
    ASSERT_TRUE(j->rollback(a).has_value());
    EXPECT_FALSE(core::write_journal_pending(arena));
    EXPECT_EQ(a.components().registered_count(), registered);
    EXPECT_FALSE(a.components().find("JournalProbe").has_value());
    EXPECT_EQ(a.entities().count(), live);
    EXPECT_FALSE(a.entities().is_alive(*e));
    // The same writes again find clean space: the id and the array slot.
    const auto again = a.components().register_component<Probe>("JournalProbe");
    ASSERT_TRUE(again.has_value());
    EXPECT_EQ(a.entities().allocate(), e);
    EXPECT_EQ(a.components().get<Probe>(*again, *e)->v, 0u);
}

TEST_F(WriteJournalTest, ALoadThatRunsOutOfEntityCapacityMidwayRollsBack) {
    const fs::path small = dir.p / "small.aprn";
    build_arena(small, 256);
    { auto w = open_session(small, true); ASSERT_TRUE(w.has_value()); }
    const std::string before = fingerprint(small);
    const fs::path big = dir.p / "big.txt";
    std::ofstream(big) << prose(3, 100000);  // more chunks than ids remain
    auto s = open_session(small, true);
    ASSERT_TRUE(s.has_value());
    const auto live = s->arena().entities().count();
    auto r = s->load_file(big.string(), "", "", false, 0, {});
    ASSERT_FALSE(r.has_value());
    EXPECT_NE(r.error().find("Entity capacity exceeded"), std::string::npos) << r.error();
    EXPECT_NE(r.error().find("rolled back"), std::string::npos) << r.error();
    EXPECT_EQ(s->arena().entities().count(), live);
    EXPECT_FALSE(core::write_journal_pending(small));
    s.reset();
    EXPECT_EQ(fingerprint(small), before);
}
