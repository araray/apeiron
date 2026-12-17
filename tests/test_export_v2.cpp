// ============================================================================
// Apeiron — format 1 arena exported as a format 2 snapshot (spec v1.1
// "Compatibility decisions": open read-only, expose identity confidence,
// export v2 to another path)
// ============================================================================

#include "apeiron/ArenaSession.hpp"
#include "apeiron/core/EdgeStore.hpp"
#include "apeiron/core/FormatV2.hpp"
#include "apeiron/core/HyperArena.hpp"
#include "apeiron/systems/Curation.hpp"
#include "apeiron/systems/ExportV2.hpp"
#include "apeiron/systems/Ingest.hpp"
#include "apeiron/systems/Lineage.hpp"

#include "test_helpers.hpp"

#include <confy/Value.hpp>
#include <gtest/gtest.h>

#include <fstream>
#include <iterator>
#include <map>
#include <sstream>
#include <string>
#include <vector>

using namespace apeiron;
using apeiron::test::TempFile;
namespace v2 = apeiron::core::v2;

namespace {

constexpr uint32_t kDim = 4;

std::vector<systems::StructuredDocument> docs() {
    std::vector<systems::StructuredDocument> out;
    for (uint32_t i = 0; i < 6; ++i) {
        const float f = 0.2f + 0.05f * static_cast<float>(i);
        // Rows 4 and 5 carry the same sentence.
        const std::string text = i >= 4 ? std::string("The same sentence, twice over.")
                                        : "Export document " + std::to_string(i) + " with its own sentence.";
        out.push_back({text, {f, 0.5f - f, -1.0f + f, 0.125f * f}, ""});
    }
    return out;
}

void create_arena(const TempFile& file) {
    core::ArenaOptions opts{.path = file.path(), .size_mb = 8, .entity_capacity = 64};
    core::HyperArena arena(opts);
    systems::IngestConfig cfg;
    cfg.chunk = {.chunk_size = 256, .chunk_overlap = 0, .min_chunk_len = 8};
    cfg.build_graph = true;
    cfg.graph_k = 3;
    cfg.hnsw.seed = 42;
    systems::IngestPipeline pipeline(arena, std::make_unique<systems::StubEmbeddingProvider>(kDim), cfg);
    auto run = pipeline.ingest_structured(docs());
    ASSERT_TRUE(run.has_value()) << run.error();
    ASSERT_TRUE(core::EdgeStore::save_graph(arena, pipeline.graph()).ok);
    arena.flush();
}

std::vector<std::byte> slurp(const std::filesystem::path& p) {
    std::ifstream in(p, std::ios::binary);
    std::vector<char> raw((std::istreambuf_iterator<char>(in)), {});
    const auto b = std::as_bytes(std::span(raw));
    return {b.begin(), b.end()};
}

uint64_t get64(const std::vector<std::byte>& b, uint64_t at) {
    uint64_t v = 0;
    for (std::size_t i = 0; i < 8; ++i) v |= std::to_integer<uint64_t>(b[at + i]) << (8 * i);
    return v;
}

std::string hex_at(const std::vector<std::byte>& b, uint64_t at) {
    core::Sha256::Digest d{};
    for (std::size_t i = 0; i < 32; ++i) d[i] = std::to_integer<uint8_t>(b[at + i]);
    return core::to_hex(d);
}

/// The exported rows, read back by section id: text, evidence and digest
/// for each source entity.
struct Exported {
    std::string text;
    confy::Value evidence;
    std::string digest;
    std::string revision;
};

std::map<uint64_t, Exported> read_back(const std::filesystem::path& path, confy::Value& manifest) {
    const auto image = slurp(path);
    const auto v = v2::verify(image, v2::Level::Full);
    EXPECT_TRUE(v.ok) << v2::verification_json(v, path.string());
    std::map<uint64_t, const v2::Entry*> by_id;
    for (const auto& e : v.entries) by_id[e.section_id] = &e;
    const auto str = [&](uint64_t id) {
        const auto* e = by_id.at(id);
        return std::string(reinterpret_cast<const char*>(image.data() + e->offset), e->stored_bytes);
    };
    manifest = confy::Value::parse(str(1));
    std::vector<confy::Value> evidence;
    {
        std::istringstream lines(str(manifest["sources"]["section"].get<uint64_t>()));
        for (std::string line; std::getline(lines, line);) evidence.push_back(confy::Value::parse(line));
    }
    const std::string text = manifest["text"].is_null() ? "" : str(manifest["text"]["section"].get<uint64_t>());
    std::map<uint64_t, Exported> out;
    const auto* pe = by_id.at(2);
    for (uint64_t r = 0; r < pe->row_count; ++r) {
        const uint64_t at = pe->offset + r * 96;
        const auto& ev = evidence.at(get64(image, at + 80));
        Exported x;
        if ((get64(image, at + 88) & 1u) == 0) x.text = text.substr(get64(image, at + 64), get64(image, at + 72));
        x.evidence = ev;
        x.digest = hex_at(image, at);
        x.revision = hex_at(image, at + 32);
        out[ev["entity"].get<uint64_t>()] = x;
    }
    return out;
}

} // namespace

TEST(ExportV2, AnArenaExportsWithLineageIdentityAndExplicitOmissions) {
    TempFile src(".aprn");
    create_arena(src);
    {
        ArenaSession::Options o;
        auto s = ArenaSession::open(src.string(), o);
        ASSERT_TRUE(s.has_value());
        ASSERT_TRUE(systems::edit_meta(*s, 1, "{\"year\":2019}").has_value());
        ASSERT_TRUE(systems::link(*s, 0, 3, 0.75f).has_value());
        const std::vector<std::string> tags{"kept"};
        ASSERT_TRUE(systems::set_tags(*s, 2, tags).has_value());
        ASSERT_TRUE(systems::add_note(*s, 2, "checked").has_value());
        ASSERT_TRUE(systems::delete_entity(*s, 3).has_value());
    }
    const auto before = slurp(src.path());
    TempFile slot(".aprn");
    std::filesystem::remove(slot.path());

    auto r = systems::export_v2(src.path(), slot.path());
    ASSERT_TRUE(r.has_value()) << r.error();
    EXPECT_EQ(r->rows, 5u);
    EXPECT_EQ(r->lineage_identity, 5u);
    EXPECT_EQ(r->text_identity, 0u);
    EXPECT_EQ(r->absent_text, 0u);
    EXPECT_EQ(r->dimension, kDim);
    EXPECT_EQ(r->tagged_rows, 1u);
    EXPECT_EQ(r->notes, 1u);
    EXPECT_GT(r->derived_relations, 0u);
    EXPECT_EQ(slurp(src.path()), before) << "the source must not change";

    confy::Value manifest;
    const auto rows = read_back(slot.path(), manifest);
    ASSERT_EQ(rows.size(), 5u);
    EXPECT_FALSE(rows.contains(3)) << "a deleted row is not exported";
    EXPECT_EQ(manifest["build"]["identity"]["lineage"], 5);
    EXPECT_EQ(manifest["omitted"]["tagged_rows"], 1);
    EXPECT_EQ(manifest["omitted"]["notes"], 1);
    EXPECT_EQ(manifest["omitted"]["derived_relations"].get<uint64_t>(), r->derived_relations);
    EXPECT_EQ(manifest["omitted"]["curated_relations"].get<uint64_t>(), r->curated_relations);
    EXPECT_EQ(manifest["profiles"][0]["dimension"], kDim);
    EXPECT_EQ(manifest["profiles"][0]["id"].get<std::string>(), r->profile_id);

    const auto lineage = systems::LineageIndex::load(src.path());
    const auto all = docs();
    for (const uint64_t eid : {0u, 1u, 2u, 4u, 5u}) {
        SCOPED_TRACE(eid);
        const auto& x = rows.at(eid);
        EXPECT_EQ(x.text, all[eid].text);
        EXPECT_EQ(x.evidence["identity"], "lineage");
        EXPECT_EQ(x.evidence["lineage"], "verified");
        const auto* lp = lineage.find(static_cast<EntityId>(eid));
        ASSERT_NE(lp, nullptr);
        EXPECT_EQ(x.digest, lp->passage);
        EXPECT_EQ(x.evidence["passage"].get<std::string>(), lp->passage);
        EXPECT_EQ(x.evidence["begin"], lp->begin);
        EXPECT_EQ(x.evidence["end"], lp->end);
        EXPECT_EQ(x.revision, lineage.source(*lp)->revision);
        EXPECT_EQ(x.evidence["source"]["sha256"].get<std::string>(), lineage.source(*lp)->sha256);
    }
    EXPECT_EQ(rows.at(1).evidence["metadata"]["year"], 2019);
    // The same sentence twice stays two rows.
    EXPECT_EQ(rows.at(4).digest, rows.at(5).digest);

    // The destination is never replaced.
    const auto again = systems::export_v2(src.path(), slot.path());
    ASSERT_FALSE(again.has_value());
    EXPECT_NE(again.error().find("already exists"), std::string::npos);
}

TEST(ExportV2, WithoutLineageTheIdentityComesFromTheTextAndSaysSo) {
    TempFile src(".aprn");
    create_arena(src);
    std::filesystem::remove(systems::lineage_path(src.path()));
    TempFile slot(".aprn");
    std::filesystem::remove(slot.path());
    auto r = systems::export_v2(src.path(), slot.path());
    ASSERT_TRUE(r.has_value()) << r.error();
    EXPECT_EQ(r->lineage_identity, 0u);
    EXPECT_EQ(r->text_identity, 6u);
    confy::Value manifest;
    const auto rows = read_back(slot.path(), manifest);
    EXPECT_EQ(manifest["build"]["identity"]["text"], 6);
    for (const auto& [eid, x] : rows) {
        SCOPED_TRACE(eid);
        const std::string t = core::to_hex(core::Sha256::of(x.text));
        EXPECT_EQ(x.evidence["identity"], "text");
        EXPECT_EQ(x.evidence["lineage"], "unknown");
        EXPECT_EQ(x.digest, systems::passage_key(t, 0, x.text.size(), t));
        EXPECT_EQ(x.revision, t);
        EXPECT_FALSE(x.evidence.contains("source"));
    }
}

TEST(ExportV2, RefusalsLeaveNoDestination) {
    TempFile slot(".aprn");
    std::filesystem::remove(slot.path());
    EXPECT_FALSE(systems::export_v2(slot.path().string() + ".none", slot.path()).has_value());
    EXPECT_FALSE(std::filesystem::exists(slot.path()));
}

#ifndef _WIN32
TEST(ExportV2, TheExportCommandWritesASnapshotThatVerifies) {
    if (apeiron::test::aprn_binary_path().empty()) GTEST_SKIP() << "aprn binary not built";
    TempFile src(".aprn");
    create_arena(src);
    TempFile slot(".aprn");
    std::filesystem::remove(slot.path());
    const std::string s = "\"" + src.string() + "\"", d = "\"" + slot.string() + "\"";
    auto [code, out] = apeiron::test::run_aprn("export " + s + " --format v2 -o " + d);
    EXPECT_EQ(code, 0) << out;
    EXPECT_NE(out.find("Exported 6 rows to"), std::string::npos) << out;
    EXPECT_NE(out.find("Identity: 6 from verified lineage, 0 from text alone"), std::string::npos) << out;
    EXPECT_NE(out.find("Omitted (no format 2 section yet):"), std::string::npos) << out;
    std::tie(code, out) = apeiron::test::run_aprn("verify " + d + " --full");
    EXPECT_EQ(code, 0) << out;
    EXPECT_NE(out.find("verified (full; checked 6 of 6 section(s))"), std::string::npos) << out;
    // Again: refused, file kept. Without -o: refused.
    EXPECT_EQ(apeiron::test::run_aprn("export " + s + " --format v2 -o " + d).first, 1);
    EXPECT_EQ(apeiron::test::run_aprn("verify " + d).first, 0);
    EXPECT_EQ(apeiron::test::run_aprn("export " + s + " --format v2").first, 1);
}
#endif
