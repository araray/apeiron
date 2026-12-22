// ============================================================================
// Apeiron — migration to format 2 without guessing (spec v1.1 Part 05)
// ============================================================================

#include "apeiron/ArenaSession.hpp"
#include "apeiron/core/EdgeStore.hpp"
#include "apeiron/core/FormatV2.hpp"
#include "apeiron/core/HyperArena.hpp"
#include "apeiron/systems/Curation.hpp"
#include "apeiron/systems/Ingest.hpp"
#include "apeiron/systems/Lineage.hpp"
#include "apeiron/systems/Migrate.hpp"

#include "test_helpers.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <fstream>
#include <functional>
#include <iterator>
#include <string>
#include <vector>

using namespace apeiron;
using apeiron::test::TempFile;
namespace v2 = apeiron::core::v2;

namespace {

constexpr uint32_t kDim = 4;

void create_arena(const TempFile& file, uint32_t rows) {
    core::ArenaOptions opts{.path = file.path(), .size_mb = 8, .entity_capacity = 64};
    core::HyperArena arena(opts);
    systems::IngestConfig cfg;
    cfg.chunk = {.chunk_size = 256, .chunk_overlap = 0, .min_chunk_len = 8};
    cfg.build_graph = true;
    cfg.graph_k = 3;
    cfg.hnsw.seed = 42;
    std::vector<systems::StructuredDocument> batch;
    for (uint32_t i = 0; i < rows; ++i) {
        const float f = 0.05f + 0.07f * static_cast<float>(i);
        batch.push_back({"Migration row " + std::to_string(i) + " with a sentence of its own.",
                         {f, 1.0f - f, 0.25f * f, -f}, ""});
    }
    systems::IngestPipeline pipeline(arena, std::make_unique<systems::StubEmbeddingProvider>(kDim), cfg);
    auto run = pipeline.ingest_structured(batch);
    ASSERT_TRUE(run.has_value()) << run.error();
    ASSERT_TRUE(core::EdgeStore::save_graph(arena, pipeline.graph()).ok);
    arena.flush();
}

std::string slurp(const std::filesystem::path& p) {
    std::ifstream in(p, std::ios::binary);
    return {std::istreambuf_iterator<char>(in), {}};
}

} // namespace

TEST(Migrate, ADryRunReportsEverythingAndWritesNothing) {
    TempFile src(".aprn");
    create_arena(src, 8);
    {
        auto s = ArenaSession::open(src.string(), ArenaSession::Options{});
        ASSERT_TRUE(s.has_value());
        const std::vector<std::string> tags{"t"};
        ASSERT_TRUE(systems::set_tags(*s, 1, tags).has_value());
        ASSERT_TRUE(systems::delete_entity(*s, 4).has_value());
    }
    const std::string before = slurp(src.path());
    TempFile slot(".aprn");
    std::filesystem::remove(slot.path());
    auto r = systems::migrate_v2(src.path(), slot.path(), {.dry_run = true});
    ASSERT_TRUE(r.has_value()) << r.error();
    EXPECT_TRUE(r->ok());
    EXPECT_FALSE(r->compared);
    EXPECT_FALSE(std::filesystem::exists(slot.path()));
    EXPECT_EQ(slurp(src.path()), before);
    EXPECT_EQ(r->live_rows, 7u);
    EXPECT_EQ(r->rows_with_text, 7u);
    EXPECT_EQ(r->rows_without_text, 0u);
    EXPECT_EQ(r->intervals_checked, 7u);
    EXPECT_EQ(r->intervals_mismatched, 0u);
    EXPECT_EQ(r->exported.lineage_identity, 7u);
    EXPECT_EQ(r->exported.dimension, kDim);
    EXPECT_FALSE(r->exported.model.empty());
    EXPECT_GT(r->exported.bytes, 4096u);
    bool tagged = false;
    for (const auto& u : r->unavailable) tagged = tagged || u == "tagged rows: 1";
    EXPECT_TRUE(tagged);

    const auto json = systems::migrate_json(*r, src.string(), slot.string(), true);
    EXPECT_NE(json.find("\"schema\":\"aprn.migrate/1\""), std::string::npos);
    EXPECT_NE(json.find("\"dry_run\":true,\"ok\":true,\"live_rows\":7"), std::string::npos) << json;
    EXPECT_NE(json.find("\"compared\":false"), std::string::npos);
}

TEST(Migrate, AWrittenMigrationReopensAloneAndMatchesRowByRow) {
    TempFile src(".aprn");
    create_arena(src, 12);
    {
        auto s = ArenaSession::open(src.string(), ArenaSession::Options{});
        ASSERT_TRUE(s.has_value());
        ASSERT_TRUE(systems::delete_entity(*s, 0).has_value());
        ASSERT_TRUE(systems::delete_entity(*s, 7).has_value());
    }
    const std::string before = slurp(src.path());
    TempFile slot(".aprn");
    std::filesystem::remove(slot.path());
    auto r = systems::migrate_v2(src.path(), slot.path(), {.top_k = 4, .queries = 5});
    ASSERT_TRUE(r.has_value()) << r.error();
    EXPECT_TRUE(r->ok()) << (r->problems.empty() ? "" : r->problems.front());
    EXPECT_TRUE(r->compared);
    EXPECT_EQ(r->rows_compared, 10u);
    EXPECT_EQ(r->text_mismatches, 0u);
    EXPECT_EQ(r->vector_mismatches, 0u);
    EXPECT_EQ(r->topk_queries, 5u);
    EXPECT_EQ(r->topk_mismatches, 0u);
    EXPECT_EQ(slurp(src.path()), before) << "the old file must not change";
    // Nothing beside the new file: no lineage, lock or projection sidecar.
    for (const char* suffix : {".lineage.jsonl", ".projection", ".lock"})
        EXPECT_FALSE(std::filesystem::exists(slot.path().string() + suffix)) << suffix;
    EXPECT_TRUE(v2::verify_file(slot.path(), v2::Level::Full).ok);

    // The destination is never replaced.
    auto again = systems::migrate_v2(src.path(), slot.path());
    ASSERT_FALSE(again.has_value());
    EXPECT_NE(again.error().find("already exists"), std::string::npos);
}

TEST(Migrate, AFileDamagedBetweenWritingAndCheckingFailsAndIsRemoved) {
    TempFile src(".aprn");
    create_arena(src, 6);
    TempFile slot(".aprn");
    std::filesystem::remove(slot.path());
    systems::MigrateOptions o;
    o.after_write = [](const std::filesystem::path& p) {
        const auto v = v2::verify_file(p, v2::Level::Lazy);
        uint64_t at = 0;
        for (const auto& e : v.entries)
            if (e.type == static_cast<uint32_t>(v2::SectionType::Vectors)) at = e.offset;
        std::fstream io(p, std::ios::binary | std::ios::in | std::ios::out);
        io.seekg(static_cast<std::streamoff>(at));
        const char c = static_cast<char>(io.get());
        io.seekp(static_cast<std::streamoff>(at));
        io.put(static_cast<char>(c ^ 1));
    };
    auto r = systems::migrate_v2(src.path(), slot.path(), o);
    ASSERT_TRUE(r.has_value()) << r.error();
    EXPECT_FALSE(r->ok());
    ASSERT_FALSE(r->problems.empty());
    EXPECT_NE(r->problems.front().find("does not reopen"), std::string::npos) << r->problems.front();
    EXPECT_NE(r->problems.front().find("checksum mismatch"), std::string::npos) << r->problems.front();
    EXPECT_FALSE(std::filesystem::exists(slot.path()));
}

namespace {

/// Replace the written file with a valid image of the same rows, changed by
/// `change`: a forgery that verifies, so only the comparison can catch it.
void forge(const std::filesystem::path& p, const std::function<void(v2::WriteSnapshot&)>& change) {
    auto snap = v2::Snapshot::open(p, v2::Level::Full);
    ASSERT_TRUE(snap.has_value()) << snap.error();
    v2::WriteSnapshot w;
    for (uint64_t i = 0; i < snap->source_records(); ++i) w.sources.emplace_back(snap->source_record(i));
    v2::WriteProfile prof;
    const auto& sp = snap->profiles()[0];
    prof.id = sp.id;
    prof.dimension = sp.dimension;
    prof.metric = sp.metric;
    for (uint64_t r = 0; r < snap->rows(); ++r) {
        const auto row = snap->row(r);
        w.passages.push_back({row.digest, row.revision,
                              row.text ? std::optional<std::string>(std::string(*row.text)) : std::nullopt, row.source});
        const auto v = snap->vector(0, r);
        prof.row_map.push_back(prof.vectors.size() / sp.dimension);
        prof.vectors.insert(prof.vectors.end(), v.begin(), v.end());
    }
    w.profiles.push_back(prof);
    change(w);
    auto image = v2::encode(w);
    ASSERT_TRUE(image.has_value()) << image.error();
    std::ofstream out(p, std::ios::binary | std::ios::trunc);
    out.write(reinterpret_cast<const char*>(image->data()), static_cast<std::streamsize>(image->size()));
}

systems::MigrateReport migrate_forged(const std::function<void(v2::WriteSnapshot&)>& change) {
    TempFile src(".aprn");
    create_arena(src, 8);
    TempFile slot(".aprn");
    std::filesystem::remove(slot.path());
    systems::MigrateOptions o;
    o.top_k = 3;
    o.queries = 8;
    o.after_write = [&](const std::filesystem::path& p) { forge(p, change); };
    auto r = systems::migrate_v2(src.path(), slot.path(), o);
    EXPECT_TRUE(r.has_value());
    EXPECT_FALSE(std::filesystem::exists(slot.path())) << "a failed migration leaves no file";
    return r.value_or(systems::MigrateReport{});
}

bool has_problem(const systems::MigrateReport& r, const std::string& text) {
    for (const auto& p : r.problems)
        if (p.find(text) != std::string::npos) return true;
    return false;
}

} // namespace

TEST(Migrate, AValidForgeryIsCaughtByTheRowComparison) {
    {
        SCOPED_TRACE("an unchanged rebuild passes");
        TempFile src(".aprn");
        create_arena(src, 8);
        TempFile slot(".aprn");
        std::filesystem::remove(slot.path());
        systems::MigrateOptions o;
        o.after_write = [](const std::filesystem::path& p) { forge(p, [](v2::WriteSnapshot&) {}); };
        auto r = systems::migrate_v2(src.path(), slot.path(), o);
        ASSERT_TRUE(r.has_value());
        EXPECT_TRUE(r->ok()) << (r->problems.empty() ? "" : r->problems.front());
    }
    {
        auto r = migrate_forged([](v2::WriteSnapshot& w) { (*w.passages[2].text)[0] = 'X'; });
        EXPECT_EQ(r.text_mismatches, 1u);
        EXPECT_TRUE(has_problem(r, "text digest differs"));
    }
    {
        auto r = migrate_forged([](v2::WriteSnapshot& w) { w.passages[3].text.reset(); });
        EXPECT_EQ(r.text_mismatches, 1u);
    }
    {
        auto r = migrate_forged([](v2::WriteSnapshot& w) { std::swap(w.profiles[0].row_map[0], w.profiles[0].row_map[5]); });
        EXPECT_EQ(r.vector_mismatches, 2u);
        EXPECT_GT(r.topk_mismatches, 0u);
        EXPECT_TRUE(has_problem(r, "vector bytes differ"));
        EXPECT_TRUE(has_problem(r, "exact top-3 of entity"));
    }
    {
        auto r = migrate_forged([](v2::WriteSnapshot& w) {
            w.passages.pop_back();
            auto& p = w.profiles[0];
            const uint64_t gone = p.row_map.back();
            p.row_map.pop_back();
            p.vectors.erase(p.vectors.begin() + static_cast<std::ptrdiff_t>(gone * p.dimension),
                            p.vectors.begin() + static_cast<std::ptrdiff_t>((gone + 1) * p.dimension));
            for (auto& m : p.row_map) if (m > gone) --m;
        });
        EXPECT_TRUE(has_problem(r, "1 live row(s) missing from the written file"));
    }
    {
        auto r = migrate_forged([](v2::WriteSnapshot& w) { w.passages[1].source = w.passages[0].source; });
        EXPECT_TRUE(has_problem(r, "appears twice"));
    }
    {
        auto r = migrate_forged([](v2::WriteSnapshot& w) { w.sources[0] = R"({"entity":999,"identity":"text"})"; });
        EXPECT_TRUE(has_problem(r, "names entity 999, which is not live"));
    }
    {
        auto r = migrate_forged([](v2::WriteSnapshot& w) { w.passages[4].source = v2::kAbsent; });
        EXPECT_TRUE(has_problem(r, "has no evidence record"));
    }
}

TEST(Migrate, ARecordedIntervalThatMissesItsTextIsReported) {
    TempFile src(".aprn");
    create_arena(src, 4);
    const auto ledger_path = systems::lineage_path(src.path());
    std::string ledger = slurp(ledger_path);
    const auto at = ledger.find("\"end\":");
    ASSERT_NE(at, std::string::npos);
    ledger.insert(at + 6, "1");  // "end":N becomes "end":1N
    {
        std::ofstream out(ledger_path, std::ios::binary | std::ios::trunc);
        out << ledger;
    }
    TempFile slot(".aprn");
    std::filesystem::remove(slot.path());
    auto r = systems::migrate_v2(src.path(), slot.path(), {.dry_run = true});
    ASSERT_TRUE(r.has_value()) << r.error();
    EXPECT_EQ(r->intervals_checked, 4u);
    EXPECT_EQ(r->intervals_mismatched, 1u);
}

#ifndef _WIN32
TEST(Migrate, TheMigrateCommandDryRunsMigratesAndRefuses) {
    if (apeiron::test::aprn_binary_path().empty()) GTEST_SKIP() << "aprn binary not built";
    TempFile src(".aprn");
    create_arena(src, 5);
    TempFile slot(".aprn");
    std::filesystem::remove(slot.path());
    const std::string s = "\"" + src.string() + "\"", d = "\"" + slot.string() + "\"";
    auto [code, out] = apeiron::test::run_aprn("migrate " + s + " --out " + d + " --dry-run");
    EXPECT_EQ(code, 0) << out;
    EXPECT_NE(out.find("Dry run: "), std::string::npos) << out;
    EXPECT_NE(out.find("Rows:      5 live, 5 index nodes; 5 with text, 0 without"), std::string::npos) << out;
    EXPECT_NE(out.find("verified in memory; nothing written"), std::string::npos) << out;
    EXPECT_FALSE(std::filesystem::exists(slot.path()));
    std::tie(code, out) = apeiron::test::run_aprn("migrate " + s + " --out " + d);
    EXPECT_EQ(code, 0) << out;
    EXPECT_NE(out.find("Compared:  5 rows (0 text, 0 vector differences), 5 exact top-k (0 differ)"),
              std::string::npos) << out;
    EXPECT_NE(out.find("Migrated; "), std::string::npos) << out;
    std::tie(code, out) = apeiron::test::run_aprn("migrate " + s + " --out " + d + " --json");
    EXPECT_EQ(code, 1);
    EXPECT_EQ(apeiron::test::run_aprn("migrate " + s).first, 1);
}
#endif

// T06 (STO-01/02/03): at every failed migration checkpoint the old arena
// stays byte for byte as it was and nothing takes the destination's name.
// The image is written and checked as DEST.migrating; a process that dies
// after writing it leaves only that file, never an unchecked DEST, and the
// next run refuses until it is removed.
TEST(Migrate, EveryFailedCheckpointKeepsTheOldFileAndNamesNothing) {
    TempFile src(".aprn");
    create_arena(src, 8);
    const std::string before = slurp(src.path());
    TempFile slot(".aprn");
    std::filesystem::remove(slot.path());
    const std::filesystem::path staged = slot.string() + ".migrating";

    // Damaged after writing: the comparison fails, the staging file goes.
    systems::MigrateOptions damage;
    damage.after_write = [](const std::filesystem::path& p) {
        std::fstream io(p, std::ios::binary | std::ios::in | std::ios::out);
        io.seekp(0, std::ios::end);
        const auto end = static_cast<std::streamoff>(io.tellp());
        io.seekg(end - 1);
        const char c = static_cast<char>(io.get());
        io.seekp(end - 1);
        io.put(static_cast<char>(c ^ 1));
    };
    auto r = systems::migrate_v2(src.path(), slot.path(), damage);
    ASSERT_TRUE(r.has_value()) << r.error();
    EXPECT_FALSE(r->ok());
    EXPECT_FALSE(std::filesystem::exists(slot.path()));
    EXPECT_FALSE(std::filesystem::exists(staged));
    EXPECT_EQ(slurp(src.path()), before);

    // A process that dies between writing and checking.
    const pid_t pid = ::fork();
    if (pid == 0) {
        systems::MigrateOptions die;
        die.after_write = [](const std::filesystem::path&) { ::_exit(42); };
        (void)systems::migrate_v2(src.path(), slot.path(), die);
        ::_exit(0);
    }
    int status = 0;
    ::waitpid(pid, &status, 0);
    ASSERT_TRUE(WIFEXITED(status));
    ASSERT_EQ(WEXITSTATUS(status), 42) << "the child did not reach the write";
    EXPECT_FALSE(std::filesystem::exists(slot.path())) << "an unchecked image took the destination's name";
    EXPECT_TRUE(std::filesystem::exists(staged));
    EXPECT_EQ(slurp(src.path()), before);
    auto refused = systems::migrate_v2(src.path(), slot.path());
    ASSERT_FALSE(refused.has_value());
    EXPECT_NE(refused.error().find("was interrupted"), std::string::npos) << refused.error();

    // Removed, the next run succeeds and leaves no staging file.
    std::filesystem::remove(staged);
    r = systems::migrate_v2(src.path(), slot.path());
    ASSERT_TRUE(r.has_value()) << r.error();
    EXPECT_TRUE(r->ok()) << (r->problems.empty() ? "" : r->problems.front());
    EXPECT_TRUE(std::filesystem::exists(slot.path()));
    EXPECT_FALSE(std::filesystem::exists(staged));
    EXPECT_TRUE(v2::verify_file(slot.path(), v2::Level::Full).ok);
    EXPECT_EQ(slurp(src.path()), before);

    // A destination that appears while the image is checked is not replaced.
    TempFile late(".aprn");
    std::filesystem::remove(late.path());
    systems::MigrateOptions race;
    race.after_write = [&late](const std::filesystem::path&) { std::ofstream(late.path()) << "someone else"; };
    r = systems::migrate_v2(src.path(), late.path(), race);
    ASSERT_TRUE(r.has_value()) << r.error();
    EXPECT_FALSE(r->ok());
    EXPECT_EQ(slurp(late.path()), "someone else");
    EXPECT_FALSE(std::filesystem::exists(late.string() + ".migrating"));
    EXPECT_EQ(slurp(src.path()), before);
}

// S3 (review 6ae6cee): a sealed export that passes every comparison still
// omits curation. --strict refuses instead, naming each section the source
// holds and format 2 does not carry; derived relations alone do not count,
// since a rebuild derives them again.
TEST(Migrate, StrictRefusesCurationFormatTwoCannotCarry) {
    TempFile plain(".aprn");
    create_arena(plain, 6);
    TempFile curated(".aprn");
    create_arena(curated, 6);
    {
        auto s = ArenaSession::open(curated.string(), ArenaSession::Options{});
        ASSERT_TRUE(s.has_value());
        const std::vector<std::string> tags{"t"};
        ASSERT_TRUE(systems::set_tags(*s, 1, tags).has_value());
        ASSERT_TRUE(systems::link(*s, 0, 5, 1.0f).has_value());
    }
    const std::string before = slurp(curated.path());
    TempFile slot(".aprn");
    std::filesystem::remove(slot.path());
    const std::string staged = slot.string() + ".migrating";

    for (const bool dry : {true, false}) {
        auto r = systems::migrate_v2(curated.path(), slot.path(), {.dry_run = dry, .strict = true});
        ASSERT_TRUE(r.has_value()) << r.error();
        EXPECT_FALSE(r->ok()) << "dry=" << dry;
        EXPECT_FALSE(r->compared);
        bool rel = false, tag = false, derived = false;
        for (const auto& p : r->problems) {
            EXPECT_EQ(p.rfind("strict: ", 0), 0u) << p;
            rel = rel || p.find("curated relations") != std::string::npos;
            tag = tag || p.find("1 tagged rows") != std::string::npos;
            derived = derived || p.find("derived") != std::string::npos;
        }
        EXPECT_TRUE(rel);
        EXPECT_TRUE(tag);
        EXPECT_FALSE(derived);
        EXPECT_FALSE(std::filesystem::exists(slot.path()));
        EXPECT_FALSE(std::filesystem::exists(staged));
        EXPECT_EQ(slurp(curated.path()), before);
        const auto json = systems::migrate_json(*r, curated.string(), slot.string(), dry, true);
        EXPECT_NE(json.find("\"strict\":true"), std::string::npos) << json;
        EXPECT_NE(json.find("\"ok\":false"), std::string::npos) << json;
        EXPECT_NE(json.find("\"strict_refuses\":[\"curated_relations\",\"tags\",\"notes\",\"assertions\","
                            "\"proposal_sets\"]"),
                  std::string::npos)
            << json;
    }
    // Without --strict the same source migrates, listing what it leaves.
    auto loose = systems::migrate_v2(curated.path(), slot.path(), {.top_k = 3, .queries = 3});
    ASSERT_TRUE(loose.has_value()) << loose.error();
    EXPECT_TRUE(loose->ok());
    EXPECT_TRUE(std::filesystem::exists(slot.path()));
    std::filesystem::remove(slot.path());

    // A source with derived relations only is carried in full.
    auto full = systems::migrate_v2(plain.path(), slot.path(), {.strict = true, .top_k = 3, .queries = 3});
    ASSERT_TRUE(full.has_value()) << full.error();
    EXPECT_TRUE(full->ok()) << (full->problems.empty() ? "" : full->problems.front());
    EXPECT_GT(full->exported.derived_relations, 0u);
    EXPECT_TRUE(v2::verify_file(slot.path(), v2::Level::Full).ok);

    // The capability list names every section once, in one of two lists.
    const auto& caps = systems::migrate_capabilities();
    for (const auto& s : caps.strict_refuses)
        EXPECT_NE(std::find(caps.omits.begin(), caps.omits.end(), s), caps.omits.end()) << s;
    for (const auto& s : caps.carries)
        EXPECT_EQ(std::find(caps.omits.begin(), caps.omits.end(), s), caps.omits.end()) << s;

#ifndef _WIN32
    if (!apeiron::test::aprn_binary_path().empty()) {
        TempFile other(".aprn");
        std::filesystem::remove(other.path());
        const std::string cmd = "migrate \"" + curated.string() + "\" --out \"" + other.string() + "\" --strict";
        auto [code, out] = apeiron::test::run_aprn(cmd);
        EXPECT_EQ(code, 2) << out;
        EXPECT_NE(out.find("REFUSED (--strict)"), std::string::npos) << out;
        EXPECT_FALSE(std::filesystem::exists(other.path()));
        std::tie(code, out) = apeiron::test::run_aprn(cmd + " --json");
        EXPECT_EQ(code, 2) << out;
        EXPECT_NE(out.find("\"strict\":true"), std::string::npos) << out;
        EXPECT_NE(out.find("\"capabilities\":{\"carries\":["), std::string::npos) << out;
        EXPECT_FALSE(std::filesystem::exists(other.path()));
    }
#endif
}
