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
#include "apeiron/core/Digest.hpp"
#include "apeiron/core/EdgeStore.hpp"
#include "apeiron/core/HyperArena.hpp"
#include "apeiron/systems/Compact.hpp"
#include "apeiron/systems/Curation.hpp"
#include "apeiron/systems/Ingest.hpp"
#include "apeiron/systems/Lineage.hpp"

#include "test_helpers.hpp"

#include <gtest/gtest.h>

#include <sys/wait.h>

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <iterator>

#include <expected>
#include <fstream>
#include <memory>
#include <optional>
#include <set>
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

TEST(AppendGate, SixPlusSixRecordsTheSameSpansAndTwoGenerations)
{
    // T16, source spans and generation: the split arena records every
    // passage with the same key, stream span, chunk and text digest as the
    // single batch, from a source with the same digest, revision and
    // format; and it records the two batches as two runs, the second
    // publishing a later generation that names the six it stored.
    TempFile whole(".aprn");
    create_arena(whole, docs(0, 12));
    TempFile split(".aprn");
    create_arena(split, docs(0, 6));
    uint64_t first_epoch = 0;
    {
        auto session = open(split, false);
        ASSERT_TRUE(session.has_value());
        first_epoch = session->arena().superblock().sb_epoch;
        ASSERT_TRUE(append(*session, docs(6, 6)).has_value());
    }
    auto a = open(whole, true);
    auto b = open(split, true);
    ASSERT_TRUE(a.has_value());
    ASSERT_TRUE(b.has_value());
    EXPECT_GT(b->arena().superblock().sb_epoch, first_epoch) << "the append publishes a later generation";

    const auto la = systems::LineageIndex::load(whole.path());
    const auto lb = systems::LineageIndex::load(split.path());
    ASSERT_TRUE(la.present());
    ASSERT_TRUE(lb.present());
    EXPECT_EQ(la.runs(), 1u);
    EXPECT_EQ(lb.runs(), 2u);
    std::set<std::string> runs_first, runs_second;
    for (EntityId e = 0; e < 12; ++e) {
        const auto* pa = la.find(e);
        const auto* pb = lb.find(e);
        ASSERT_NE(pa, nullptr) << e;
        ASSERT_NE(pb, nullptr) << e;
        EXPECT_EQ(pa->passage, pb->passage) << e;
        EXPECT_EQ(pa->begin, pb->begin) << e;
        EXPECT_EQ(pa->end, pb->end) << e;
        EXPECT_EQ(pa->chunk, pb->chunk) << e;
        EXPECT_EQ(pa->text_sha256, pb->text_sha256) << e;
        const auto* sa = la.source(*pa);
        const auto* sb = lb.source(*pb);
        ASSERT_NE(sa, nullptr) << e;
        ASSERT_NE(sb, nullptr) << e;
        EXPECT_EQ(sa->sha256, sb->sha256) << e;
        EXPECT_EQ(sa->revision, sb->revision) << e;
        EXPECT_EQ(sa->format, sb->format) << e;
        EXPECT_EQ(sa->bytes, sb->bytes) << e;
        // Traceable, not only equal: a single-chunk document's span is its
        // whole stream, and the digests are of its own text.
        const std::string text = doc(static_cast<uint32_t>(e)).text;
        const std::string digest = core::to_hex(core::Sha256::of(text));
        EXPECT_EQ(pb->begin, 0u) << e;
        EXPECT_EQ(pb->end, text.size()) << e;
        EXPECT_EQ(pb->text_sha256, digest) << e;
        EXPECT_EQ(sb->sha256, digest) << e;
        EXPECT_EQ(sb->bytes, text.size()) << e;
        EXPECT_EQ(pb->passage, systems::passage_key(digest, 0, text.size(), digest)) << e;
        EXPECT_EQ(std::string(b->get_text(*b->node_of(e))), text) << e;
        (e < 6 ? runs_first : runs_second).insert(pb->run);
    }
    ASSERT_EQ(runs_first.size(), 1u) << "the first six came from one run";
    ASSERT_EQ(runs_second.size(), 1u) << "the second six from another";
    EXPECT_NE(*runs_first.begin(), *runs_second.begin());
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

// ---- Repair gaps: compaction into a new arena (ING-04, T16) -----------------

TEST(AppendGate, CompactionClosesGapsAndKeepsRowsFieldsAndCuratedRelations)
{
    TempFile src(".aprn");
    TempFile dst_slot(".aprn");
    const std::filesystem::path dst = dst_slot.path();
    std::filesystem::remove(dst);  // the destination must not exist
    create_arena(src, docs(0, 12));
    {
        auto s = open(src, false);
        ASSERT_TRUE(s.has_value());
        ASSERT_TRUE(systems::edit_meta(*s, 2, "{\"year\":2019}").has_value());
        ASSERT_TRUE(systems::link(*s, 2, 9, 0.75f).has_value());
        ASSERT_TRUE(systems::link_typed(*s, 5, 10, 0.5f,
                                        static_cast<uint8_t>(core::EdgeType::Original)).has_value());
        const std::vector<std::string> tags{"kept"};
        ASSERT_TRUE(systems::set_tags(*s, 9, tags).has_value());
        ASSERT_TRUE(systems::add_note(*s, 10, "checked").has_value());
        ASSERT_TRUE(systems::delete_entity(*s, 3).has_value());
        ASSERT_TRUE(systems::delete_entity(*s, 7).has_value());
        // The gap refuses an append.
        ASSERT_FALSE(append(*s, docs(12, 1)).has_value());
    }
    const std::string src_bytes = [&] {
        std::ifstream in(src.path(), std::ios::binary);
        return std::string((std::istreambuf_iterator<char>(in)), {});
    }();

    auto report = systems::compact_arena(src.path(), dst, config());
    ASSERT_TRUE(report.has_value()) << report.error();
    EXPECT_EQ(report->rows.size(), 10u);
    EXPECT_EQ(report->gaps, 2u);
    EXPECT_EQ(report->relations_restored, 2u);
    EXPECT_EQ(report->tags_restored, 1u);
    EXPECT_EQ(report->notes_restored, 1u);
    {
        std::ifstream in(src.path(), std::ios::binary);
        EXPECT_EQ(std::string((std::istreambuf_iterator<char>(in)), {}), src_bytes)
            << "the source must not change";
    }

    // The map: ascending old ids, dense new ids, old 3 and 7 gone.
    const std::vector<EntityId> old_ids{0, 1, 2, 4, 5, 6, 8, 9, 10, 11};
    std::ifstream map(systems::compact_map_path(dst));
    std::string line;
    std::size_t lines = 0;
    while (std::getline(map, line)) ++lines;
    EXPECT_EQ(lines, 10u);
    auto ro_src = open(src, true);
    ArenaSession::Options o;
    auto out = ArenaSession::open(dst.string(), o);
    ASSERT_TRUE(ro_src.has_value() && out.has_value());
    for (uint32_t i = 0; i < old_ids.size(); ++i) {
        SCOPED_TRACE("new " + std::to_string(i));
        EXPECT_EQ(report->rows[i].old_id, old_ids[i]);
        EXPECT_EQ(report->rows[i].new_id, i);
        EXPECT_EQ(out->get_text(i), ro_src->get_text(*ro_src->node_of(old_ids[i])));
        const float* a = out->get_vector(i);
        const float* b = ro_src->get_vector(old_ids[i]);
        ASSERT_TRUE(a && b);
        EXPECT_EQ(std::memcmp(a, b, kDim * sizeof(float)), 0);  // never re-embedded
        // Exact self-match through the rebuilt index.
        const auto hits = out->hnsw().search(a, 1);
        ASSERT_FALSE(hits.empty());
        EXPECT_EQ(hits[0].entity_id, i);
    }
    EXPECT_EQ(systems::read_meta(*out, 2).value_or(""), "{\"year\":2019}");
    EXPECT_EQ(systems::get_tags(*out, 7), std::vector<std::string>{"kept"});    // old 9
    EXPECT_EQ(systems::get_notes(*out, 8), std::vector<std::string>{"checked"}); // old 10
    // Curated relations, by identity: Manual 2-9 is new 2-7; Original 5-10 is new 4-8.
    bool manual = false, original = false;
    const auto look = [&](uint32_t u, const core::HalfEdge& e) {
        if (u == 2 && e.target == 7 && e.type == core::EdgeType::Manual) manual = true;
        if (u == 4 && e.target == 8 && e.type == core::EdgeType::Original) original = true;
    };
    out->graph().for_each_edge(look);
    out->graph().for_each_suppressed(look);
    EXPECT_TRUE(manual);
    EXPECT_TRUE(original);

    // The compacted arena has no gap, keeps the source's profile, and appends.
    auto grown = append(*out, docs(12, 2));
    ASSERT_TRUE(grown.has_value()) << grown.error();
    EXPECT_EQ(out->arena().entities().count(), 12u);

    // A second compaction onto an existing destination is refused.
    auto again = systems::compact_arena(src.path(), dst, config());
    ASSERT_FALSE(again.has_value());
    EXPECT_NE(again.error().find("exists"), std::string::npos) << again.error();
    out.reset();
    for (const auto& f : {dst, systems::lineage_path(dst), systems::provenance_log_path(dst),
                          systems::compact_map_path(dst)}) {
        std::filesystem::remove(f);
    }
}

// STO-01 for compaction: the new arena and its companions are built in
// DEST.compacting/ and take their names only when complete, the arena
// last. A process that dies before naming leaves no arena at DEST; the
// staging directory, or a companion left without its arena, is refused.
TEST(AppendGate, AnInterruptedCompactionLeavesNoArenaAtTheDestination)
{
    TempFile src(".aprn");
    TempFile dst_slot(".aprn");
    const std::filesystem::path dst = dst_slot.path();
    std::filesystem::remove(dst);
    create_arena(src, docs(0, 8));
    {
        auto s = open(src, false);
        ASSERT_TRUE(s.has_value());
        ASSERT_TRUE(systems::delete_entity(*s, 2).has_value());
    }
    const std::string before = slurp(src.path());
    const std::filesystem::path stage = dst.string() + ".compacting";

    // A process that dies with the arena complete but unnamed.
    const pid_t pid = ::fork();
    if (pid == 0) {
        systems::compact_stage_hook = [](const std::filesystem::path&) { ::_exit(42); };
        systems::IngestConfig cfg;
        (void)systems::compact_arena(src.path(), dst, cfg);
        ::_exit(0);
    }
    int status = 0;
    ::waitpid(pid, &status, 0);
    ASSERT_TRUE(WIFEXITED(status));
    ASSERT_EQ(WEXITSTATUS(status), 42) << "the child did not reach the naming step";
    EXPECT_FALSE(std::filesystem::exists(dst)) << "a compaction that never finished took the name";
    for (const auto& side : systems::companion_paths(dst)) EXPECT_FALSE(std::filesystem::exists(side)) << side;
    EXPECT_TRUE(std::filesystem::exists(stage / dst.filename()));
    EXPECT_EQ(slurp(src.path()), before);
    systems::IngestConfig cfg;
    auto refused = systems::compact_arena(src.path(), dst, cfg);
    ASSERT_FALSE(refused.has_value());
    EXPECT_NE(refused.error().find("was interrupted"), std::string::npos) << refused.error();
    std::filesystem::remove_all(stage);

    // A companion left without its arena is refused too.
    std::ofstream(systems::compact_map_path(dst)) << "{}\n";
    refused = systems::compact_arena(src.path(), dst, cfg);
    ASSERT_FALSE(refused.has_value());
    EXPECT_NE(refused.error().find(".map.jsonl exists"), std::string::npos) << refused.error();
    EXPECT_FALSE(std::filesystem::exists(stage));
    std::filesystem::remove(systems::compact_map_path(dst));

    // A compaction that fails in process removes its staging directory.
    auto failed = systems::compact_arena(src.path().string() + ".missing", dst, cfg);
    ASSERT_FALSE(failed.has_value());
    EXPECT_FALSE(std::filesystem::exists(stage));
    EXPECT_FALSE(std::filesystem::exists(dst));

    // A clean run names the arena and its companions and leaves no stage.
    auto done = systems::compact_arena(src.path(), dst, cfg);
    ASSERT_TRUE(done.has_value()) << done.error();
    EXPECT_TRUE(std::filesystem::exists(dst));
    EXPECT_TRUE(std::filesystem::exists(systems::compact_map_path(dst)));
    EXPECT_FALSE(std::filesystem::exists(stage));
    auto reopened = open(dst_slot, true);
    ASSERT_TRUE(reopened.has_value());
    EXPECT_EQ(reopened->live_entities().size(), 7u);
    EXPECT_EQ(slurp(src.path()), before);
    for (const auto& side : systems::companion_paths(dst)) std::filesystem::remove(side);
}

// ---------------------------------------------------------------------------
// Alignment: vectors are handed out as float pointers into the blob heap
// (the C ABI, the bindings, the distance kernels). Each vector block starts
// on kBlobBlockAlignment, so after any number of appends, whatever text and
// metadata came before, every vector is aligned for float.
// ---------------------------------------------------------------------------

TEST(AppendGate, EveryVectorBlockIsAlignedAfterAppends)
{
    TempFile file(".aprn");
    // Odd-length texts and metadata, so the heap ends unaligned after each batch.
    auto odd = [](uint32_t first, uint32_t n) {
        auto batch = docs(first, n);
        for (auto& d : batch) {
            d.text += std::string(1 + d.text.size() % 7, '!');
            d.metadata_json = "{\"k\":\"" + std::string(3 + d.text.size() % 5, 'x') + "\"}";
        }
        return batch;
    };
    create_arena(file, odd(0, 5));
    auto session = open(file, false);
    ASSERT_TRUE(session.has_value());
    for (uint32_t first = 5; first < 20; first += 5) {
        auto more = append(*session, odd(first, 5));
        ASSERT_TRUE(more.has_value()) << more.error();
        for (uint32_t id = 0; id < first + 5; ++id) {
            const float* v = session->get_vector(id);
            ASSERT_NE(v, nullptr);
            EXPECT_EQ(reinterpret_cast<std::uintptr_t>(v) % alignof(float), 0u) << "entity " << id;
        }
        // The block of the first live entity starts on the block alignment.
        const float* v0 = session->get_vector(0);
        EXPECT_EQ(reinterpret_cast<std::uintptr_t>(v0) % core::HyperArena::kBlobBlockAlignment, 0u);
    }
    for (uint32_t id = 0; id < 20; ++id) EXPECT_EQ(session->get_text(id), odd(id - id % 5, 5)[id % 5].text);
}

// T16 (review 6ae6cee §6): one batch of 12 committed 22 pairs and 6 + 6
// committed 25. The stored graph keeps its history: each ingest commits the
// k-NN choices of the rows it read over the index as it stood, and an append
// adds the new rows' choices to the relations already stored. The canonical
// derivation (a named projection built from the live rows) does not: both
// arenas derive the same pairs.
TEST(AppendGate, TheStoredGraphKeepsItsHistoryAndTheCanonicalDerivationDoesNot)
{
    TempFile whole(".aprn");
    create_arena(whole, docs(0, 12));
    TempFile split(".aprn");
    create_arena(split, docs(0, 6));
    {
        auto session = open(split, false);
        ASSERT_TRUE(session.has_value());
        ASSERT_TRUE(append(*session, docs(6, 6)).has_value());
    }
    using Pairs = std::set<std::pair<EntityId, EntityId>>;
    const auto pairs_of = [](const ArenaSession& s) {
        Pairs out;
        const auto& g = s.graph();
        g.for_each_edge([&](uint32_t u, const core::HalfEdge& e) {
            const EntityId a = g.node_entity(u), b = g.node_entity(e.target);
            if (a != b) out.insert(std::minmax(a, b));
        });
        return out;
    };
    Pairs stored_whole, stored_split;
    {
        auto a = open(whole, true);
        auto b = open(split, true);
        ASSERT_TRUE(a.has_value());
        ASSERT_TRUE(b.has_value());
        stored_whole = pairs_of(*a);
        stored_split = pairs_of(*b);
    }
    ASSERT_FALSE(stored_whole.empty());
    ASSERT_FALSE(stored_split.empty());
    RecordProperty("stored_pairs_one_batch", static_cast<int>(stored_whole.size()));
    RecordProperty("stored_pairs_six_plus_six", static_cast<int>(stored_split.size()));
    // History: the append kept every relation the first six committed, and
    // each new row added at most graph_k choices of its own: the run's
    // width, not the session's (opened here with the default 10), recorded
    // with both runs.
    TempFile first(".aprn");
    create_arena(first, docs(0, 6));
    Pairs stored_first;
    {
        auto f = open(first, true);
        ASSERT_TRUE(f.has_value());
        stored_first = pairs_of(*f);
    }
    for (const auto& p : stored_first) EXPECT_TRUE(stored_split.count(p)) << p.first << "-" << p.second;
    std::size_t added = 0;
    for (const auto& [a, b] : stored_split) {
        if (stored_first.count({a, b})) continue;
        ++added;
        EXPECT_GE(b, 6u) << a << "-" << b << ": only the new rows choose";
    }
    EXPECT_GT(added, 0u);
    EXPECT_LE(added, 6u * config().graph_k);
    EXPECT_LT(stored_split.size(), stored_first.size() + 6u * 10u) << "the session's width would allow this many";
    const auto runs = systems::recorded_runs(split.path());
    ASSERT_EQ(runs.size(), 2u);
    for (const auto& r : runs) EXPECT_EQ(r.graph_k, std::optional<uint32_t>(config().graph_k)) << r.run;

    const auto canonical = [&](const TempFile& file) {
        ArenaSession::Options o;
        o.read_only = true;
        o.graph_k = config().graph_k;
        o.projection_name = "canonical";
        o.projection_build = core::ProjectionRecipe::Union;
        o.projection_self = core::SelfPolicy::Exclude;
        auto s = ArenaSession::open(file.string(), o);
        EXPECT_TRUE(s.has_value());
        Pairs p = s ? pairs_of(*s) : Pairs{};
        s.reset();
        std::filesystem::remove_all(file.string() + ".projections");
        return p;
    };
    const Pairs derived_whole = canonical(whole);
    const Pairs derived_split = canonical(split);
    EXPECT_FALSE(derived_whole.empty());
    EXPECT_EQ(derived_whole, derived_split);
}
