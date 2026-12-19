// tests/test_shadow.cpp — shadow mode and the retrieval ablations (arms C–H)
#include "apeiron/Apeiron.hpp"
#include "apeiron/query/Cql2Session.hpp"
#include "apeiron/query/Shadow.hpp"
#include "apeiron/systems/Lineage.hpp"
#include "apeiron/systems/Proposals.hpp"
#include "apeiron/util/Json.hpp"

#include "test_helpers.hpp"

#include <gtest/gtest.h>

#include <confy/Value.hpp>

#include <cmath>
#include <deque>
#include <filesystem>
#include <fstream>
#include <map>
#include <set>
#include <sstream>
#include <string>
#include <unistd.h>
#include <vector>

using namespace apeiron;
using namespace apeiron::query;
using apeiron::test::TempFile;
using Json = confy::Value;

namespace {

const std::string P1 = "passage:" + std::string(64, '1');
const std::string P2 = "passage:" + std::string(64, '2');
const std::string P3 = "passage:" + std::string(64, '3');
const std::string P4 = "passage:" + std::string(64, '4');

}  // namespace

TEST(ShadowMetrics, NdcgAndReciprocalRank) {
    const std::map<std::string, int> g = {{P1, 3}, {P2, 1}};
    // Ideal: 7/log2(2) + 1/log2(3).
    const double ideal = 7.0 + 1.0 / std::log2(3.0);
    EXPECT_DOUBLE_EQ(*shadow::ndcg_at({P1, P2}, g, 10), 1.0);
    EXPECT_DOUBLE_EQ(*shadow::ndcg_at({P2, P1}, g, 10), (1.0 + 7.0 / std::log2(3.0)) / ideal);
    EXPECT_DOUBLE_EQ(*shadow::ndcg_at({P3, P1}, g, 10), (7.0 / std::log2(3.0)) / ideal);
    // The cut applies to the shown list and to the ideal.
    EXPECT_DOUBLE_EQ(*shadow::ndcg_at({P3, P1}, g, 1), 0.0);
    EXPECT_DOUBLE_EQ(*shadow::ndcg_at({P1, P3}, g, 1), 1.0);
    EXPECT_DOUBLE_EQ(*shadow::ndcg_at({}, g, 10), 0.0);
    EXPECT_FALSE(shadow::ndcg_at({P1}, {}, 10).has_value()) << "no relevant passage: undefined, not zero";
    EXPECT_FALSE(shadow::ndcg_at({P1}, g, 0).has_value());
    // The ideal orders grades high to low, whatever the keys' order.
    EXPECT_DOUBLE_EQ(*shadow::ndcg_at({P2}, {{P1, 1}, {P2, 3}}, 1), 1.0);
    EXPECT_DOUBLE_EQ(*shadow::reciprocal_rank({P3, P4, P2}, g), 1.0 / 3.0);
    EXPECT_DOUBLE_EQ(*shadow::reciprocal_rank({P1}, g), 1.0);
    EXPECT_DOUBLE_EQ(*shadow::reciprocal_rank({P3}, g), 0.0);
    EXPECT_FALSE(shadow::reciprocal_rank({P1}, {}).has_value());
}

TEST(ShadowMetrics, EvidenceFacetsAndContradiction) {
    shadow::Task t;
    t.relevant = {{P1, 2}};
    t.facets = {{"a", {P1}}, {"b", {P2, P3}}, {"unjudged", {}}};
    t.against = "no";
    t.counter = {P4};
    auto e = shadow::evidence_of(t, {P1, P3});
    EXPECT_DOUBLE_EQ(*e.recall, 2.0 / 3.0) << "required: P1, P2, P3";
    EXPECT_TRUE(*e.all_facets) << "a facet with no named evidence is not judged";
    EXPECT_EQ(e.facets_covered, 2u);
    EXPECT_FALSE(*e.contradiction);
    e = shadow::evidence_of(t, {P4, P2});
    EXPECT_FALSE(*e.all_facets);
    EXPECT_EQ(e.facets_covered, 1u);
    EXPECT_TRUE(*e.contradiction);
    shadow::Task bare;
    e = shadow::evidence_of(bare, {P1});
    EXPECT_FALSE(e.recall.has_value());
    EXPECT_FALSE(e.all_facets.has_value());
    EXPECT_FALSE(e.contradiction.has_value());
}

TEST(ShadowMetrics, TasksParseClosedAndChecked) {
    auto t = shadow::parse_task(R"({"schema":"aprn.task/1","id":"t","question":"q","relevant":{")" + P1 +
                                R"(":3,")" + P2 + R"(":0},"facets":[{"text":"f","evidence":[")" + P1 +
                                R"("]}],"against":"c","counter":[")" + P4 + R"("],"withhold":["family:)" +
                                std::string(64, 'a') + R"("]})");
    ASSERT_TRUE(t.has_value()) << t.error();
    EXPECT_EQ(t->relevant.size(), 1u) << "grade 0 is not relevant";
    EXPECT_EQ(t->facets[0].evidence, std::vector<std::string>{P1});
    EXPECT_EQ(t->withhold.size(), 1u);
    t = shadow::parse_task(R"({"id":"t","question":"q","relevant":[")" + P1 + R"("]})");
    ASSERT_TRUE(t.has_value());
    EXPECT_EQ(t->relevant.at(P1), 1);
    for (const std::string& bad :
         {std::string("not json"), std::string("[]"), std::string(R"({"question":"q"})"),
          std::string(R"({"id":" ","question":"q"})"), std::string(R"({"id":"t","question":"q","extra":1})"),
          std::string(R"({"schema":"aprn.task/2","id":"t","question":"q"})"),
          std::string(R"({"id":"t","question":"q","relevant":{"row:)") + std::string(64, 'a') + R"(":1}})",
          std::string(R"({"id":"t","question":"q","relevant":{")") + P1 + R"(":4}})",
          std::string(R"({"id":"t","question":"q","relevant":[")") + P1 + R"(",")" + P1 + R"("]})",
          std::string(R"({"id":"t","question":"q","facets":[{"text":"a|b"}]})"),
          std::string(R"({"id":"t","question":"q","facets":[{"text":"a","why":1}]})"),
          std::string(R"({"id":"t","question":"q","counter":[")") + P1 + R"("]})",
          std::string(R"({"id":"t","question":"q","withhold":["edge:)") + std::string(64, 'a') + R"("]})"}) {
        EXPECT_FALSE(shadow::parse_task(bad).has_value()) << bad;
    }
}

namespace {

constexpr uint32_t kDim = 8;

class ShadowArena : public ::testing::Test {
protected:
    TempFile arena_file_;
    std::deque<TempFile> docs_;
    std::optional<ArenaSession> s_;
    std::vector<std::string> keys_;

    static constexpr const char* kTexts[] = {
        "Salt water freezes at a lower temperature than fresh water does.",
        "Sea ice rejects salt as it grows and leaves brine channels behind.",
        "Fresh water lakes freeze from the top down every winter.",
        "Volcanic vents add minerals and heat to the deep ocean floor.",
        "Rivers carry dissolved salt from rocks into the ocean basins.",
        "Glaciers grind rock into fine silt that rivers carry away.",
    };

    void SetUp() override {
        core::ArenaOptions opts;
        opts.path = arena_file_.path();
        opts.size_mb = 8;
        opts.entity_capacity = 256;
        {
            core::HyperArena arena(opts);
            systems::IngestConfig cfg;
            cfg.chunk.chunk_size = 256;
            cfg.chunk.chunk_overlap = 0;
            cfg.chunk.min_chunk_len = 8;
            cfg.build_graph = true;
            cfg.graph_k = 3;
            cfg.hnsw.dim = kDim;
            systems::IngestPipeline pipeline(arena, std::make_unique<systems::StubEmbeddingProvider>(kDim, 42), cfg);
            for (const char* t : kTexts) {
                docs_.emplace_back(".txt");
                std::ofstream(docs_.back().path()) << t;
                ASSERT_TRUE(pipeline.ingest_file(docs_.back().path()).has_value());
            }
            ASSERT_TRUE(core::EdgeStore::save_graph(arena, pipeline.graph()).ok);
            arena.flush();
        }
        ArenaSession::Options o;
        o.read_only = true;
        o.graph_k = 3;
        s_ = ArenaSession::open(arena_file_.string(), o);
        ASSERT_TRUE(s_.has_value());
        for (const char* t : kTexts) {
            cql2::Session q(*s_);
            const auto r = q.run("SEARCH " + util::json_quote(t) + " mode=lexical k=1", false);
            keys_.push_back(Json::parse(r.outcomes.back().json)["result"]["rows"][0]["passage_id"].get<std::string>());
        }
    }

    void TearDown() override {
        s_.reset();
        std::error_code ec;
        for (const auto& p : {systems::lineage_path(arena_file_.path()), systems::provenance_log_path(arena_file_.path()),
                              systems::ProposalStore::path_for(arena_file_.path())})
            std::filesystem::remove(p, ec);
    }

    shadow::Task salt_task() {
        shadow::Task t;
        t.id = "salt";
        t.question = "why does salt water freeze lower";
        t.relevant = {{keys_[0], 3}, {keys_[1], 2}};
        t.facets = {{"salt water freezes", {keys_[0]}}, {"brine channels", {keys_[1]}}};
        t.against = "fresh water freezes";
        t.counter = {keys_[2]};
        return t;
    }

    static std::vector<Json> lines(const std::string& text) {
        std::vector<Json> out;
        std::istringstream in(text);
        for (std::string l; std::getline(in, l);) out.push_back(Json::parse(l));
        return out;
    }
};

}  // namespace

TEST_F(ShadowArena, EveryArmRunsAndIsMeasured) {
    shadow::Options o;
    o.k = 3;
    o.budget = 2000;
    o.clock_override = "2026-12-17T00:00:00Z";
    std::ostringstream out;
    const auto sum = shadow::run(*s_, {salt_task()}, o, out);
    EXPECT_EQ(sum.tasks, 1u);
    EXPECT_EQ(sum.records, 7u);
    EXPECT_EQ(sum.failed, 0u) << out.str();
    const auto recs = lines(out.str());
    ASSERT_EQ(recs.size(), 8u);
    std::map<std::string, Json> by_arm;
    for (std::size_t i = 0; i < 7; ++i) {
        const auto& r = recs[i];
        EXPECT_EQ(r["schema"], "aprn.shadow/1");
        EXPECT_EQ(r["kind"], "arm");
        EXPECT_EQ(r["task"], "salt");
        EXPECT_TRUE(r["ok"].get<bool>()) << r.dump();
        EXPECT_LE(r["shown"].size(), 3u);
        EXPECT_TRUE(r["judgments"]["answer_accuracy"].is_null());
        EXPECT_EQ(r["metrics"]["retries"], 0);
        by_arm[r["arm"].get<std::string>()] = r;
    }
    EXPECT_EQ(std::vector<std::string>({recs[0]["arm"], recs[1]["arm"], recs[2]["arm"], recs[3]["arm"], recs[4]["arm"],
                                        recs[5]["arm"], recs[6]["arm"]}),
              (std::vector<std::string>{"C.lex", "C", "D", "E", "F", "G", "H"}));
    EXPECT_NE(by_arm["C.lex"]["statement"].get<std::string>().find("mode=lexical k=3"), std::string::npos);
    EXPECT_NE(by_arm["D"]["statement"].get<std::string>().find("rerank=approved"), std::string::npos);
    EXPECT_NE(by_arm["E"]["statement"].get<std::string>().find("EXPLORE"), std::string::npos);
    // The best lexical match ranks first: MRR 1, and nDCG is computed at k.
    EXPECT_EQ(by_arm["C.lex"]["shown"][0], keys_[0]);
    EXPECT_DOUBLE_EQ(by_arm["C.lex"]["metrics"]["mrr"].get<double>(), 1.0);
    std::vector<std::string> shown;
    for (const auto& k : by_arm["C.lex"]["shown"]) shown.push_back(k.get<std::string>());
    EXPECT_DOUBLE_EQ(by_arm["C.lex"]["metrics"]["ndcg_at_k"].get<double>(), *shadow::ndcg_at(shown, salt_task().relevant, 3));
    // G packs only what E retrieved, under the cap; packets have no ranking metrics.
    std::set<std::string> e_rows;
    for (const auto& k : by_arm["E"]["shown"]) e_rows.insert(k.get<std::string>());
    for (const auto& k : by_arm["G"]["shown"]) EXPECT_TRUE(e_rows.count(k.get<std::string>())) << k;
    EXPECT_NE(by_arm["G"]["statement"].get<std::string>().find("candidates="), std::string::npos);
    EXPECT_TRUE(by_arm["G"]["metrics"]["ndcg_at_k"].is_null());
    EXPECT_LE(by_arm["G"]["metrics"]["tokens"].get<uint64_t>(), 2000u);
    EXPECT_FALSE(by_arm["G"]["metrics"]["contradiction_covered"].is_null());
    EXPECT_TRUE(by_arm["G"].contains("replay"));
    // F searches as deep as E's pool and shows the first k.
    EXPECT_NE(by_arm["F"]["statement"].get<std::string>().find("mode=hybrid k="), std::string::npos);
    // H withholds G's first item's family (the task names none), and that source is gone.
    ASSERT_EQ(by_arm["H"]["withheld"].size(), 1u);
    const std::string withheld = by_arm["H"]["withheld"][0].get<std::string>();
    EXPECT_EQ(withheld.rfind("family:", 0), 0u);
    EXPECT_EQ(by_arm["H"]["shown"].dump().find(by_arm["G"]["shown"][0].get<std::string>()), std::string::npos);
    EXPECT_NE(by_arm["H"]["statement"].get<std::string>().find("EXCLUDE FAMILY \"" + withheld + "\""), std::string::npos);

    const auto& s = recs[7];
    EXPECT_EQ(s["kind"], "summary");
    EXPECT_EQ(s["tasks"], 1);
    EXPECT_EQ(s["arms"]["C.lex"]["mrr"]["mean"], 1.0);
    EXPECT_EQ(s["arms"]["C.lex"]["mrr"]["n"], 1);
    EXPECT_FALSE(s["arms"]["G"].contains("ndcg_at_k"));
    std::set<std::string> pairs;
    for (const auto& p : s["paired"]) pairs.insert(p["left"].get<std::string>() + "-" + p["right"].get<std::string>());
    EXPECT_EQ(pairs, (std::set<std::string>{"C-C.lex", "D-C", "E-C", "E-F", "G-H"}));
    // Each paired difference is left minus right on the task both measured.
    bool nonzero = false;
    for (const auto& p : s["paired"]) {
        const std::string m = p["metric"].get<std::string>();
        const double want = by_arm[p["left"].get<std::string>()]["metrics"][m].get<double>() -
                            by_arm[p["right"].get<std::string>()]["metrics"][m].get<double>();
        EXPECT_DOUBLE_EQ(p["mean_difference"].get<double>(), want) << p.dump();
        nonzero |= want != 0.0;
    }
    EXPECT_TRUE(nonzero) << s.dump();
    EXPECT_EQ(s["unjudged"]["judgments"], 21);
}

TEST_F(ShadowArena, ShadowNeverAltersTheArenaAndReplaysAlike) {
    const auto digest = [&] {
        std::ifstream in(arena_file_.path(), std::ios::binary);
        std::ostringstream b;
        b << in.rdbuf();
        return std::hash<std::string>{}(b.str());
    };
    const auto before = digest();
    auto t = salt_task();
    t.id = "salt-withheld";
    t.withhold = {keys_[0]};
    shadow::Options o;
    o.k = 3;
    o.clock_override = "2026-12-17T00:00:00Z";
    std::ostringstream a, b;
    (void)shadow::run(*s_, {t, salt_task()}, o, a);
    (void)shadow::run(*s_, {t, salt_task()}, o, b);
    EXPECT_EQ(digest(), before);
    EXPECT_FALSE(std::filesystem::exists(systems::ProposalStore::path_for(arena_file_.path())));
    // Paired replay: the same records but for wall time.
    auto ra = lines(a.str()), rb = lines(b.str());
    ASSERT_EQ(ra.size(), rb.size());
    for (std::size_t i = 0; i < ra.size(); ++i) {
        if (ra[i]["kind"] == "arm") {
            ra[i]["metrics"].erase("wall_ms");
            rb[i]["metrics"].erase("wall_ms");
        } else {
            for (auto* r : {&ra[i], &rb[i]})
                for (auto& [arm, m] : (*r)["arms"].items()) m.erase("wall_ms");
        }
        EXPECT_EQ(ra[i], rb[i]) << i;
    }
    // The named passage is withheld in H: never shown there, and recall drops.
    for (const auto& r : ra)
        if (r["kind"] == "arm" && r["task"] == "salt-withheld" && r["arm"] == "H") {
            EXPECT_EQ(r["withheld"], Json::array({keys_[0]}));
            EXPECT_EQ(r["shown"].dump().find(keys_[0]), std::string::npos) << r.dump();
        }
    // Only the arms asked for run.
    shadow::Options only = o;
    only.arms = {"C", "G"};
    std::ostringstream c;
    const auto sum = shadow::run(*s_, {salt_task()}, only, c);
    EXPECT_EQ(sum.records, 2u);
    const auto rc = lines(c.str());
    EXPECT_EQ(rc[0]["arm"], "C");
    EXPECT_EQ(rc[1]["arm"], "G") << "G runs E for its pool without reporting it";
}

TEST_F(ShadowArena, TheCliWritesANewFileAndATable) {
    if (apeiron::test::aprn_binary_path().empty()) GTEST_SKIP() << "build/bin/aprn not found";
    const auto dir = std::filesystem::temp_directory_path() / ("aprn-shadow-" + std::to_string(::getpid()));
    std::filesystem::create_directories(dir);
    const auto tasks = dir / "tasks.jsonl", out = dir / "out.jsonl";
    std::ofstream(tasks) << R"({"id":"salt","question":"salt water","relevant":[")" << keys_[0] << "\"]}\n\n"
                         << R"({"id":"ice","question":"sea ice brine"})" << "\n";
    const std::string a = "\"" + arena_file_.string() + "\"";
    const std::string common = "shadow -f " + a + " --tasks \"" + tasks.string() + "\" --out \"" + out.string() + "\"";
    auto [code, text] = apeiron::test::run_aprn(common + " -k 2 --arms C.lex,G 2>&1");
    EXPECT_EQ(code, 0) << text;
    EXPECT_NE(text.find("2 task(s), 4 record(s), 0 failed"), std::string::npos) << text;
    EXPECT_NE(text.find("C.lex"), std::string::npos);
    EXPECT_EQ(lines([&] {
                  std::ifstream in(out);
                  std::ostringstream b;
                  b << in.rdbuf();
                  return b.str();
              }()).size(),
              5u);
    // The records file must be new; options and tasks are checked.
    EXPECT_EQ(apeiron::test::run_aprn(common + " 2>/dev/null").first, 2);
    std::filesystem::remove(out);
    EXPECT_EQ(apeiron::test::run_aprn(common + " --arms C,Z 2>/dev/null").first, 2);
    EXPECT_EQ(apeiron::test::run_aprn(common + " --budget 10 --reserve 10 2>/dev/null").first, 2);
    std::ofstream(tasks) << R"({"id":"a","question":"q"})" << "\n" << R"({"id":"a","question":"q"})" << "\n";
    EXPECT_EQ(apeiron::test::run_aprn(common).first, 2) << "a repeated task id (the helper drops stderr)";
    EXPECT_FALSE(std::filesystem::exists(out));
    std::ofstream(tasks) << R"({"id":"a","question":"q"})" << "\n";
    EXPECT_EQ(apeiron::test::run_aprn("shadow -f /nonexistent.aprn --tasks \"" + tasks.string() + "\" --out \"" +
                                      out.string() + "\" 2>/dev/null")
                  .first,
              3);
    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
}

TEST(ShadowMetrics, TheExpansionRule) {
    EXPECT_FALSE(shadow::expansion_verdict(10, 10, 0.1, 0.0).has_value());
    EXPECT_FALSE(shadow::expansion_verdict(12, 10, 0.1, std::nullopt).has_value()) << "nDCG unmeasured";
    EXPECT_EQ(*shadow::expansion_verdict(9, 10, 0.5, 0.5), "9 task(s) measured both E and F; 10 are needed");
    EXPECT_EQ(*shadow::expansion_verdict(0, 0, 0.5, 0.5), "0 task(s) measured both E and F; 1 are needed");
    EXPECT_EQ(*shadow::expansion_verdict(10, 10, 0.0, 0.5), "E's evidence recall does not exceed the cost-matched F's");
    EXPECT_EQ(*shadow::expansion_verdict(10, 10, std::nullopt, 0.5), "E's evidence recall does not exceed the cost-matched F's");
    EXPECT_EQ(*shadow::expansion_verdict(10, 10, 0.2, -0.01), "E's nDCG is below the cost-matched F's");
}

TEST(ShadowMetrics, OnlyAValidatedSummaryOptsIntoExpansion) {
    const std::string corpus = "corpus:" + std::string(64, 'c'), projection = "projection:" + std::string(64, 'p');
    const auto summary = [&](bool validated, const std::string& extra = "") {
        return R"({"schema":"aprn.shadow/1","kind":"summary","corpus":")" + corpus + R"(","projection":")" + projection +
               R"(","profile":{"k":10,"hops":1,"additions":40,"mode":"hybrid"},"expansion":{"n":12,)" +
               R"("evidence_recall_difference":0.25,"ndcg_difference":0.1,"validated":)" + (validated ? "true" : "false") +
               R"(,"reason":)" + (validated ? "null" : R"("too few")") + "}" + extra + "}";
    };
    auto p = shadow::validated_expansion(summary(true));
    ASSERT_TRUE(p.has_value()) << p.error();
    EXPECT_EQ(p->corpus, corpus);
    EXPECT_EQ(p->projection, projection);
    EXPECT_EQ(p->hops, 1u);
    EXPECT_EQ(p->additions, 40u);
    EXPECT_EQ(p->tasks, 12u);
    EXPECT_DOUBLE_EQ(p->recall_gain, 0.25);
    p = shadow::validated_expansion(summary(false));
    ASSERT_FALSE(p.has_value());
    EXPECT_NE(p.error().find("too few"), std::string::npos) << p.error();
    EXPECT_FALSE(shadow::validated_expansion("{").has_value());
    EXPECT_FALSE(shadow::validated_expansion(R"({"schema":"aprn.shadow/1","kind":"arm"})").has_value());
    EXPECT_FALSE(shadow::validated_expansion(R"({"schema":"aprn.shadow/1","kind":"summary"})").has_value());
}

TEST_F(ShadowArena, TheSummaryValidatesExpansionByItsRule) {
    shadow::Options o;
    o.k = 2;
    o.arms = {"E", "F"};
    o.min_validation_tasks = 1000;
    std::ostringstream out;
    (void)shadow::run(*s_, {salt_task()}, o, out);
    auto recs = lines(out.str());
    auto s = recs.back();
    EXPECT_EQ(s["corpus"].get<std::string>().rfind("corpus:", 0), 0u);
    EXPECT_EQ(s["projection"].get<std::string>().rfind("projection:", 0), 0u);
    EXPECT_EQ(s["profile"]["hops"], 2);
    EXPECT_FALSE(s["expansion"]["validated"].get<bool>());
    EXPECT_NE(s["expansion"]["reason"].get<std::string>().find("1 task(s) measured both E and F; 1000 are needed"),
              std::string::npos);
    EXPECT_FALSE(shadow::validated_expansion(recs.back().dump()).has_value());
    // With the bar at one task, the verdict follows the measured differences.
    o.min_validation_tasks = 1;
    for (const auto& t : {salt_task(), [&] {
                              auto u = salt_task();
                              u.relevant = {{keys_[5], 3}};
                              u.facets.clear();
                              u.counter.clear();
                              return u;
                          }()}) {
        std::ostringstream o2;
        (void)shadow::run(*s_, {t}, o, o2);
        const auto sum = lines(o2.str()).back();
        const auto& e = sum["expansion"];
        const double rd = e["evidence_recall_difference"].get<double>();
        const bool want = rd > 0 && (e["ndcg_difference"].is_null() || e["ndcg_difference"].get<double>() >= 0);
        EXPECT_EQ(e["validated"].get<bool>(), want) << sum.dump();
        EXPECT_EQ(shadow::validated_expansion(sum.dump()).has_value(), want);
    }
    // Without both E and F nothing is validated.
    o.arms = {"E"};
    std::ostringstream o3;
    (void)shadow::run(*s_, {salt_task()}, o, o3);
    EXPECT_FALSE(lines(o3.str()).back()["expansion"]["validated"].get<bool>());
}
