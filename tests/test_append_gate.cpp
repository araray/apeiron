// tests/test_append_gate.cpp
// ============================================================================
// Apeiron — appending to a populated arena (spec v1.1 STO-01 / ING-04, T16)
// ============================================================================
//
// S0-08 "keep positive paths": a compatible append keeps working, and an
// unsafe gap is refused BEFORE anything is written.
//
//   - T16: one batch of 12 documents and 6 + 6 (the second six through the
//     session merge route) give the same survivors: the same ids, texts,
//     vectors and exact-match HNSW hits, in the live session and after a
//     read-only reopen.
//   - A LOAD-style ingest into an arena whose deletions left a gap is
//     refused with nothing written: entity count, blob heap, HNSW nodes
//     and vector base unchanged.
//   - INSERT adds exactly one row, so it may fill a single hole; with two
//     holes it is refused before writing.
//   - Tail deletions in any order: new rows take the lowest free id, so
//     the append stays contiguous (it used to take the last-deleted id and
//     fail after writing).
// ============================================================================

#include "apeiron/ArenaSession.hpp"
#include "apeiron/core/EdgeStore.hpp"
#include "apeiron/core/HyperArena.hpp"
#include "apeiron/systems/Curation.hpp"
#include "apeiron/systems/Ingest.hpp"

#include "test_helpers.hpp"

#include <gtest/gtest.h>

#include <sys/wait.h>

#include <cstdio>
#include <filesystem>
#include <iterator>

#include <expected>
#include <fstream>
#include <memory>
#include <optional>
#include <string>
#include <vector>

using namespace apeiron;
using apeiron::test::TempFile;
using systems::IngestConfig;
using systems::IngestPipeline;
using systems::StructuredDocument;
using systems::StubEmbeddingProvider;

namespace {

constexpr uint32_t kDim = 4;

/// Document i: single-chunk text and a distinct explicit vector.
StructuredDocument doc(uint32_t i)
{
    const float fi = 0.2f + 0.05f * static_cast<float>(i);
    return {"Append gate document " + std::to_string(i) +
                " carrying enough text for a single chunk.",
            {fi, 0.5f - fi, -1.0f + fi, 0.125f * fi}, ""};
}

std::vector<StructuredDocument> docs(uint32_t first, uint32_t count)
{
    std::vector<StructuredDocument> out;
    for (uint32_t i = first; i < first + count; ++i) out.push_back(doc(i));
    return out;
}

IngestConfig config()
{
    IngestConfig icfg;
    icfg.chunk.chunk_size = 256;
    icfg.chunk.chunk_overlap = 64;
    icfg.chunk.min_chunk_len = 8;
    icfg.build_graph = true;
    icfg.graph_k = 4;
    icfg.hnsw.seed = 42;
    return icfg;
}

/// A fresh arena holding `batch` through the raw pipeline (the CLI's
/// fresh-target path), graph persisted.
void create_arena(const TempFile& file, const std::vector<StructuredDocument>& batch,
                  uint64_t capacity = 1024)
{
    core::ArenaOptions opts{.path = file.path(), .size_mb = 8, .entity_capacity = capacity};
    core::HyperArena arena(opts);
    IngestPipeline pipeline(arena, std::make_unique<StubEmbeddingProvider>(kDim), config());
    auto run = pipeline.ingest_structured(batch);
    ASSERT_TRUE(run.has_value()) << run.error();
    ASSERT_EQ(run->entities_stored, batch.size());
    ASSERT_TRUE(core::EdgeStore::save_graph(arena, pipeline.graph()).ok);
    arena.flush();
}

/// The session merge route (what `aprn ingest` into a populated arena uses).
std::expected<systems::IngestResult, std::string>
append(ArenaSession& session, const std::vector<StructuredDocument>& batch)
{
    return session.ingest_documents(batch, std::make_unique<StubEmbeddingProvider>(kDim),
                                    config(), "ingest", "{\"input\":\"test\"}");
}

std::optional<ArenaSession> open(const TempFile& file, bool read_only)
{
    ArenaSession::Options o;
    o.read_only = read_only;
    return ArenaSession::open(file.string(), o);
}

/// Every write-relevant counter of an arena, to prove "nothing written".
struct Footprint {
    uint64_t entity_count, blob_heap_used, vector_base, text_count;
    uint32_t hnsw_nodes;
    bool operator==(const Footprint&) const = default;
};

Footprint footprint(const ArenaSession& s)
{
    const auto& sb = s.arena().superblock();
    return {sb.entity_count, sb.blob_heap_used, sb.vector_base_offset, sb.text_offset_count,
            s.hnsw().node_count()};
}

void expect_survivor(const ArenaSession& s, uint32_t id)
{
    SCOPED_TRACE("entity " + std::to_string(id));
    const StructuredDocument d = doc(id);
    const float* v = s.get_vector(id);
    ASSERT_NE(v, nullptr);
    for (uint32_t k = 0; k < kDim; ++k) EXPECT_EQ(v[k], d.embedding[k]);
    EXPECT_EQ(s.get_text(id), d.text);
    const auto hit = s.hnsw().search(d.embedding.data(), 1);
    ASSERT_EQ(hit.size(), 1u);
    EXPECT_EQ(hit[0].entity_id, id);
    EXPECT_NEAR(hit[0].distance, 0.0f, 1e-6f);
}

std::size_t files_provenance_lines(const TempFile& file)
{
    std::ifstream in(systems::provenance_log_path(file.path()));
    std::size_t n = 0;
    for (std::string line; std::getline(in, line);) ++n;
    return n;
}

} // namespace

// ---------------------------------------------------------------------------
// T16: one batch of 12 vs 6 + 6
// ---------------------------------------------------------------------------

TEST(AppendGate, SixPlusSixMatchesOneBatchOfTwelve)
{
    TempFile whole(".aprn");
    create_arena(whole, docs(0, 12));

    TempFile split(".aprn");
    create_arena(split, docs(0, 6));
    {
        auto session = open(split, false);
        ASSERT_TRUE(session.has_value());
        auto second = append(*session, docs(6, 6));
        ASSERT_TRUE(second.has_value()) << second.error();
        EXPECT_EQ(second->entities_stored, 6u);
        for (uint32_t id = 0; id < 12; ++id) expect_survivor(*session, id);
    }

    auto a = open(whole, true);
    auto b = open(split, true);
    ASSERT_TRUE(a.has_value());
    ASSERT_TRUE(b.has_value());
    EXPECT_EQ(a->node_count(), 12u);
    EXPECT_EQ(b->node_count(), 12u);
    EXPECT_EQ(a->live_entities(), b->live_entities());
    EXPECT_EQ(a->hnsw().node_count(), b->hnsw().node_count());
    for (uint32_t id = 0; id < 12; ++id) {
        expect_survivor(*a, id);
        expect_survivor(*b, id);
    }
}

// ---------------------------------------------------------------------------
// Gaps are refused before anything is written
// ---------------------------------------------------------------------------

TEST(AppendGate, IngestIntoAGappedArenaWritesNothing)
{
    TempFile file(".aprn");
    create_arena(file, docs(0, 8));
    auto session = open(file, false);
    ASSERT_TRUE(session.has_value());
    ASSERT_TRUE(systems::delete_entity(*session, 3).has_value());

    const Footprint before = footprint(*session);
    const std::size_t log_before = files_provenance_lines(file);
    auto refused = append(*session, docs(8, 2));
    ASSERT_FALSE(refused.has_value());
    EXPECT_NE(refused.error().find("refused before writing"), std::string::npos) << refused.error();
    EXPECT_NE(refused.error().find("entity id 3"), std::string::npos) << refused.error();
    EXPECT_EQ(footprint(*session), before);
    EXPECT_EQ(files_provenance_lines(file), log_before);
    EXPECT_FALSE(session->arena().entities().is_alive(3));

    // The arena is still whole: survivors are intact after a reopen.
    session.reset();
    auto ro = open(file, true);
    ASSERT_TRUE(ro.has_value());
    EXPECT_EQ(ro->node_count(), 7u);
}

TEST(AppendGate, InsertMayFillOneHoleButNotTwo)
{
    TempFile file(".aprn");
    create_arena(file, docs(0, 8));
    auto session = open(file, false);
    ASSERT_TRUE(session.has_value());
    const std::vector<float> vec = doc(20).embedding;

    // One hole: INSERT adds one row, takes id 2 and closes the gap.
    ASSERT_TRUE(systems::delete_entity(*session, 2).has_value());
    auto filled = session->insert_node("fills the hole", vec, true, "", false);
    ASSERT_TRUE(filled.has_value()) << filled.error();
    EXPECT_EQ(*filled, 2u);
    EXPECT_EQ(session->node_count(), 8u);

    // Two holes: one row cannot close them, so nothing is written.
    ASSERT_TRUE(systems::delete_entity(*session, 1).has_value());
    ASSERT_TRUE(systems::delete_entity(*session, 5).has_value());
    const Footprint before = footprint(*session);
    auto refused = session->insert_node("would leave a gap", vec, true, "", false);
    ASSERT_FALSE(refused.has_value());
    EXPECT_NE(refused.error().find("INSERT refused before writing"), std::string::npos)
        << refused.error();
    EXPECT_EQ(footprint(*session), before);
}

TEST(AppendGate, TailDeletionsInAnyOrderStillAppendContiguously)
{
    TempFile file(".aprn");
    create_arena(file, docs(0, 8));
    auto session = open(file, false);
    ASSERT_TRUE(session.has_value());

    // Delete 6, then 7: the free stack's top is 7. Live ids are 0..5 —
    // contiguous — so the append is allowed, and lowest-first order gives
    // the new row id 6 (taking 7 would leave 6 as a gap after writing).
    ASSERT_TRUE(systems::delete_entity(*session, 6).has_value());
    ASSERT_TRUE(systems::delete_entity(*session, 7).has_value());
    auto added = append(*session, docs(30, 1));
    ASSERT_TRUE(added.has_value()) << added.error();
    EXPECT_EQ(session->live_entities(), (std::vector<EntityId>{0, 1, 2, 3, 4, 5, 6}));
}

// ---------------------------------------------------------------------------
// Review 7fea3c6 finding 01: a run that cannot fit is refused before writing
// ---------------------------------------------------------------------------

TEST(AppendGate, CapacityShortfallIsRefusedBeforeAnyWrite)
{
    TempFile file(".aprn");
    create_arena(file, docs(0, 60), /*capacity=*/64);
    auto session = open(file, false);
    ASSERT_TRUE(session.has_value());
    const Footprint before = footprint(*session);
    const std::size_t log_before = files_provenance_lines(file);
    for (const uint32_t extra : {12u, 5u}) {
        SCOPED_TRACE("60 + " + std::to_string(extra));
        auto refused = append(*session, docs(60, extra));
        ASSERT_FALSE(refused.has_value());
        EXPECT_NE(refused.error().find("Entity capacity exceeded"), std::string::npos)
            << refused.error();
        EXPECT_NE(refused.error().find("nothing was written"), std::string::npos)
            << refused.error();
        EXPECT_EQ(footprint(*session), before);
        EXPECT_EQ(session->arena().entities().count(), 60u);  // no slot allocated
        EXPECT_EQ(files_provenance_lines(file), log_before);
    }
    // Exactly enough room: the append completes.
    auto fits = append(*session, docs(60, 4));
    ASSERT_TRUE(fits.has_value()) << fits.error();
    session.reset();
    auto ro = open(file, true);
    ASSERT_TRUE(ro.has_value());
    EXPECT_EQ(ro->node_count(), 64u);
    EXPECT_EQ(ro->arena().superblock().entity_count, 64u);
    EXPECT_EQ(ro->hnsw().node_count(), 64u);
    for (uint32_t id = 0; id < 64; ++id) expect_survivor(*ro, id);
}

TEST(AppendGate, BlobShortfallIsRefusedBeforeAnyWrite)
{
    TempFile file(".aprn");
    create_arena(file, docs(0, 6));
    auto session = open(file, false);
    ASSERT_TRUE(session.has_value());
    const Footprint before = footprint(*session);
    auto big = docs(6, 2);
    big[1].metadata_json = "{\"blob\":\"" + std::string(9u << 20, 'x') + "\"}";  // > 8 MiB
    auto refused = append(*session, big);
    ASSERT_FALSE(refused.has_value());
    EXPECT_NE(refused.error().find("Blob heap too small"), std::string::npos) << refused.error();
    EXPECT_EQ(footprint(*session), before);
    EXPECT_EQ(session->arena().entities().count(), 6u);
}

// ---------------------------------------------------------------------------
// The CLI extends an existing arena through a staged copy
// ---------------------------------------------------------------------------

namespace {

std::filesystem::path aprn_binary()
{
    std::error_code ec;
    const auto self = std::filesystem::read_symlink("/proc/self/exe", ec);
    if (ec) return {};
    const auto bin = self.parent_path() / "bin" / "aprn";
    return std::filesystem::exists(bin) ? bin : std::filesystem::path{};
}

int run_cli(const std::string& args)
{
    const std::string cmd = "\"" + aprn_binary().string() + "\" " + args + " >/dev/null 2>&1";
    const int status = std::system(cmd.c_str());
    return WIFEXITED(status) ? WEXITSTATUS(status) : -1;
}

std::string slurp(const std::filesystem::path& p)
{
    std::ifstream in(p, std::ios::binary);
    return {std::istreambuf_iterator<char>(in), {}};
}

void write_jsonl(const std::filesystem::path& p, uint32_t first, uint32_t count)
{
    std::ofstream out(p);
    for (uint32_t i = first; i < first + count; ++i) {
        out << "{\"text\":\"Field note " << i << " about rivers, ice and soil, long enough "
            << "to make one chunk.\"}\n";
    }
}

}  // namespace

TEST(AppendGate, CliFailedAppendLeavesTheOriginalByteForByte)
{
    if (aprn_binary().empty()) GTEST_SKIP() << "build/bin/aprn not found";
    TempFile dir_anchor(".d");
    const auto dir = std::filesystem::path(dir_anchor.path()).string() + ".dir";
    std::filesystem::create_directories(dir);
    const std::string arena = dir + "/a.aprn";
    const std::string cfg = dir + "/c.toml";
    {
        std::ofstream c(cfg);
        c << "[arena]\nsize_mb = 16\nentity_capacity = 64\n";
    }
    write_jsonl(dir + "/first.jsonl", 0, 60);
    write_jsonl(dir + "/more.jsonl", 60, 12);
    write_jsonl(dir + "/few.jsonl", 72, 4);
    const std::string common = " -o \"" + arena + "\" --config \"" + cfg + "\" --dim 8";
    ASSERT_EQ(run_cli("ingest \"" + dir + "/first.jsonl\"" + common), 0);

    const std::string bytes = slurp(arena);
    const std::string ledger = slurp(arena + ".lineage.jsonl");
    ASSERT_FALSE(ledger.empty());
    EXPECT_EQ(run_cli("ingest \"" + dir + "/more.jsonl\"" + common), 1);
    EXPECT_TRUE(slurp(arena) == bytes) << "the refused append changed the arena";
    EXPECT_EQ(slurp(arena + ".lineage.jsonl"), ledger);
    for (const auto& e : std::filesystem::directory_iterator(dir)) {
        EXPECT_EQ(e.path().string().find(".staging."), std::string::npos) << e.path();
    }

    // An append that fits is published whole.
    ASSERT_EQ(run_cli("ingest \"" + dir + "/few.jsonl\"" + common), 0);
    {
        ArenaSession::Options ro;
        ro.read_only = true;
        auto s = ArenaSession::open(arena, ro);
        ASSERT_TRUE(s.has_value());
        EXPECT_EQ(s->node_count(), 64u);
        EXPECT_EQ(s->arena().superblock().entity_count, 64u);
        EXPECT_EQ(s->hnsw().node_count(), 64u);
    }
    EXPECT_GT(slurp(arena + ".lineage.jsonl").size(), ledger.size());
    std::filesystem::remove_all(dir);
}
