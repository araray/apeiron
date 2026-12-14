// tests/test_cql_contract.cpp
// ============================================================================
// Spec v1.1 T17 (CQL-03, INT-02) — the v1 command surface, held to account
// ============================================================================
//
//   - Every statement in docs/CQL_USAGE.md still parses (the v1 grammar
//     stays usable).
//   - Unknown options, repeated options and values of the wrong shape are
//     refused by name, for every command that takes named options — the
//     pre-wave-19 parser dropped them silently.
//   - Accepted-but-ignored keys are refused (CONSISTENCY scope=local,
//     fields= outside metadata mode).
//   - A zero-work limit emits no changes: PREDICT max=0 and max_work=0,
//     COMMUNITY iterations=0, PATHFIND iterations=0.
//   - Arena writes and file exports are distinct effects: each statement
//     declares its effects, and a context can permit one without the other.
// ============================================================================

#include "apeiron/core/EventLog.hpp"
#include "apeiron/core/Graph.hpp"
#include "apeiron/query/Executor.hpp"
#include "apeiron/query/Parser.hpp"

#include <gtest/gtest.h>

#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

using namespace apeiron;
using namespace apeiron::query;

namespace {

/// The documented statements (docs/CQL_USAGE.md, every ```sql block).
const char* const kDocumented[] = {
    "SELECT * FROM nodes WHERE degree >= 3 AND NOT isolated()",
    "SELECT * FROM graph WHERE connected_to(0) OR hub()",
    "SELECT * FROM edges WHERE type = \"HNSW\" AND weight >= 0.8",
    "SELECT * FROM nodes WHERE has_type(Hallucinated)",
    "SELECT * FROM nodes LIMIT 20 OFFSET 40",
    "SELECT COUNT(*) FROM nodes",
    "SELECT COUNT(*), community FROM nodes GROUP BY community",
    "SELECT AVG(weight), MIN(weight), MAX(weight) FROM edges",
    "SELECT SUM(degree) FROM nodes WHERE community = 0",
    "SELECT COUNT(type) FROM edges",
    "SELECT * FROM nodes WHERE metadata[\"year\"] > 2020",
    "SELECT * FROM nodes WHERE metadata.author = \"Grace\"",
    "SELECT * FROM nodes WHERE metadata[\"title\"] CONTAINS \"ocean\"",
    "SEARCH \"ice ocean salt\" k=3",
    "SEARCH \"ice ocean salt\" k=10 FILTER IN community[0]",
    "NEAREST 0 k=5",
    "PREDICT threshold=0.2 max=3",
    "PATHFIND 0 TO 7 iterations=400 eta=0.2",
    "COMMUNITY seed=7 iterations=20",
    "MAPPER lens=degree intervals=3 overlap=0.4 eps=0.45 min_pts=2",
    "SELECT * FROM clusters",
    "HOMOLOGY max_dim=1 threshold=-1 sample=100",
    "CONSISTENCY threshold=1.0 sample=0",
    "CONSISTENCY mode=metadata fields=\"year,author\"",
    "DESCRIBE",
    "MATCH (a)-[e]->(b) WHERE a.degree > 2 LIMIT 5",
    "MATCH (a)-[e:Hallucinated]-(b)",
    "EXPORT SELECT * FROM edges INTO \"edges.csv\"",
    "EXPORT SELECT * FROM nodes WHERE degree >= 3 INTO \"nodes.json\" FORMAT json",
    "EXPORT SNAPSHOT INTO \"run.aprn-snap\"",
    "EXPORT SNAPSHOT format=json layout=true persistence=true mapper=true",
    "SUBGRAPH 3",
    "SUBGRAPH 0 depth=2",
    "LAYOUT iterations=50",
    "LAYOUT algorithm=bh theta=0.7",
    "LOAD \"papers.jsonl\" AS docs",
    "LOAD \"rows.csv\" AS extra MAPPING \"map.toml\"",
    "LINK 3 7",
    "LINK 3 7 WEIGHT 0.5 TYPE Hallucinated",
    "UNLINK 3 7",
    "DELETE 4",
    "INSERT NODE \"ice ocean salt passage\"",
    "UPDATE 4 SET TAG \"seedling\"",
    "UPDATE 4 SET NOTE \"check citations\"",
    "HOMOLOGY dim=0",
    "STATS",
    "HELP",
};

std::string parse_error(const char* q) {
    auto r = parse(q);
    return r ? std::string{} : r.error().format();
}

/// A 6-cycle with one chord: some wedges, nothing trivial.
struct Fixture {
    core::Graph graph{6};
    std::vector<uint32_t> communities = {9, 9, 9, 9, 9, 9};
    core::EventLog log;
    ExecutorContext ctx;

    Fixture() {
        for (uint32_t i = 0; i < 6; ++i) graph.add_edge(i, (i + 1) % 6, 1.0f, 1.0f);
        graph.add_edge(0, 3, 1.0f, 1.0f);
        ctx.graph = &graph;
        ctx.communities = &communities;
        ctx.event_log = &log;
    }
};

} // namespace

TEST(CqlContract, DocumentedStatementsStillParse) {
    for (const char* q : kDocumented) {
        EXPECT_EQ(parse_error(q), "") << q;
    }
}

TEST(CqlContract, UnknownOptionsAreRefusedByName) {
    const char* const cases[] = {
        "PREDICT thresh=0.2",       "PATHFIND 0 TO 1 iters=3",
        "NEAREST 0 kk=3",           "SEARCH \"x\" top=3",
        "HOMOLOGY radius=2",        "CONSISTENCY tol=1",
        "COMMUNITY resolution=2",   "MAPPER bins=3",
    };
    for (const char* q : cases) {
        const std::string err = parse_error(q);
        EXPECT_NE(err.find("unknown"), std::string::npos) << q << " -> " << err;
        EXPECT_NE(err.find("expected"), std::string::npos) << q << " -> " << err;
    }
}

TEST(CqlContract, RepeatedOptionsAndWrongShapesAreRefused) {
    EXPECT_NE(parse_error("PREDICT max=3 max=4").find("duplicate"), std::string::npos);
    EXPECT_NE(parse_error("HOMOLOGY dim=1 max_dim=0").find("duplicate"), std::string::npos);
    EXPECT_NE(parse_error("PREDICT max=1.5").find("integer"), std::string::npos);
    EXPECT_NE(parse_error("PREDICT threshold=high").find("number"), std::string::npos);
    EXPECT_NE(parse_error("COMMUNITY seed=x").find("integer"), std::string::npos);
    EXPECT_NE(parse_error("MAPPER lens=3").find("text"), std::string::npos);
    EXPECT_NE(parse_error("NEAREST 0 k=-1").find("non-negative"), std::string::npos);
    // The retired PATHFIND option names its replacement.
    EXPECT_NE(parse_error("PATHFIND 0 TO 1 decay=0.1").find("eta="), std::string::npos);
    // Option names are case-insensitive and normalized.
    auto r = parse("PREDICT MAX=2");
    ASSERT_TRUE(r.has_value());
    EXPECT_EQ(std::get<PredictStmt>(*r).params.at(0).name, "max");
}

TEST(CqlContract, OutOfRangeValuesAreRefusedByTheExecutor) {
    Fixture f;
    Executor ex(f.ctx);
    for (const char* q : {"PREDICT threshold=-1", "PREDICT max=-1", "PREDICT max_work=-5",
                          "COMMUNITY iterations=-1", "COMMUNITY seed=-3",
                          "HOMOLOGY max_dim=2", "HOMOLOGY sample=-1"}) {
        const auto r = ex.run(q);
        EXPECT_FALSE(r.success) << q << " -> " << r.message;
    }
}

TEST(CqlContract, AcceptedButIgnoredKeysAreRefused) {
    Fixture f;
    std::vector<float> v(6 * 2, 0.25f);
    f.ctx.embed_dim = 2;
    f.ctx.get_vector = [&v](uint32_t i) -> const float* { return v.data() + i * 2; };
    Executor ex(f.ctx);
    EXPECT_TRUE(ex.run("CONSISTENCY scope=global").success);
    const auto local = ex.run("CONSISTENCY scope=local");
    EXPECT_FALSE(local.success);
    EXPECT_NE(local.message.find("not implemented"), std::string::npos);
    const auto fields = ex.run("CONSISTENCY fields=year");
    EXPECT_FALSE(fields.success);
    EXPECT_NE(fields.message.find("mode=metadata"), std::string::npos);
}

TEST(CqlContract, ZeroWorkLimitsEmitNoChanges) {
    Fixture f;
    Executor ex(f.ctx);
    const std::size_t edges = f.graph.num_edges();
    const std::size_t events = f.log.events().size();

    for (const char* q : {"PREDICT max=0 threshold=0", "PREDICT max_work=0 threshold=0"}) {
        const auto r = ex.run(q);
        ASSERT_TRUE(r.success) << q << " -> " << r.message;
        const auto* pr = std::get_if<PredictionResult>(&r.data);
        ASSERT_NE(pr, nullptr);
        EXPECT_EQ(pr->links_inserted, 0u) << q;
        EXPECT_EQ(pr->candidates_evaluated, 0u) << q;
        EXPECT_EQ(f.graph.num_edges(), edges) << q;
        EXPECT_EQ(f.log.events().size(), events) << q;
    }

    const auto c = ex.run("COMMUNITY iterations=0");
    ASSERT_TRUE(c.success) << c.message;
    EXPECT_EQ(f.communities, (std::vector<uint32_t>(6, 9)));

    const auto p = ex.run("PATHFIND 0 TO 2 iterations=0");
    EXPECT_FALSE(p.success);  // nothing converged: refused, not faked
    EXPECT_EQ(f.graph.num_edges(), edges);
}

TEST(CqlContract, PredictReportsAlgorithmAndExactTopK) {
    Fixture f;
    Executor ex(f.ctx);
    const auto r = ex.run("PREDICT threshold=0 max=1");
    ASSERT_TRUE(r.success) << r.message;
    EXPECT_NE(r.message.find("legacy_cn_v1"), std::string::npos);
    EXPECT_NE(r.message.find("[complete]"), std::string::npos);
    const auto* pr = std::get_if<PredictionResult>(&r.data);
    ASSERT_NE(pr, nullptr);
    EXPECT_EQ(pr->algorithm, "legacy_cn_v1");
    EXPECT_EQ(pr->status, "complete");
    ASSERT_EQ(pr->proposals.size(), 1u);
    EXPECT_GT(pr->candidates_above_threshold, 1u);
    EXPECT_EQ(pr->links_inserted, 1u);
}

TEST(CqlContract, WriteAndExportAreDistinctEffects) {
    auto effects = [](const char* q) {
        auto r = parse(q);
        EXPECT_TRUE(r.has_value()) << q;
        return r ? statement_effects(*r) : kNoEffects;
    };
    EXPECT_EQ(effects("SELECT * FROM nodes"), kNoEffects);
    EXPECT_EQ(effects("PATHFIND 0 TO 1"), kNoEffects);
    EXPECT_EQ(effects("PREDICT"), effect_bit(Effect::SessionGraph));
    EXPECT_EQ(effects("COMMUNITY"), effect_bit(Effect::Labels));
    EXPECT_EQ(effects("LINK 1 2"), effect_bit(Effect::ArenaWrite));
    EXPECT_EQ(effects("UPDATE 1 SET NOTE \"n\""), effect_bit(Effect::ArenaWrite));
    EXPECT_EQ(effects("EXPORT SELECT * FROM nodes INTO \"x.json\""),
              effect_bit(Effect::FileExport));
    EXPECT_EQ(effects("EXPORT SNAPSHOT INTO \"x.snap\""), effect_bit(Effect::FileExport));
    EXPECT_EQ(effect_names(effect_bit(Effect::ArenaWrite) | effect_bit(Effect::FileExport)),
              "arena_write, file_export");

    // A session that may write but not export refuses the export before
    // any file is created; one that may export runs it.
    const auto dir = std::filesystem::temp_directory_path() / "aprn_t17_effects";
    std::filesystem::create_directories(dir);
    const auto out = dir / "rows.json";
    std::filesystem::remove(out);
    const std::string q = "EXPORT SELECT * FROM nodes INTO \"" + out.string() + "\"";

    Fixture f;
    f.ctx.permitted_effects =
        static_cast<EffectMask>(kAllEffects & ~effect_bit(Effect::FileExport));
    const auto refused = Executor(f.ctx).run(q);
    EXPECT_FALSE(refused.success);
    EXPECT_NE(refused.message.find("file_export"), std::string::npos) << refused.message;
    EXPECT_FALSE(std::filesystem::exists(out));

    f.ctx.permitted_effects = effect_bit(Effect::FileExport);
    const auto ran = Executor(f.ctx).run(q);
    EXPECT_TRUE(ran.success) << ran.message;
    EXPECT_TRUE(std::filesystem::exists(out));
    // ... and that export-only session cannot change the working graph.
    const std::size_t edges = f.graph.num_edges();
    EXPECT_FALSE(Executor(f.ctx).run("PREDICT threshold=0").success);
    EXPECT_EQ(f.graph.num_edges(), edges);
    std::filesystem::remove_all(dir);
}
