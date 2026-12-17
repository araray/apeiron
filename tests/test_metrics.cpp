// Operational signals (spec v1.1): the metrics registry and its JSON Lines
// sink, and the signals recorded by the query engines, the flow solver and
// the topology report.

#include "apeiron/core/Metrics.hpp"
#include "apeiron/Apeiron.hpp"
#include "apeiron/query/Cql2Session.hpp"
#include "apeiron/query/Executor.hpp"
#include "apeiron/systems/CannistraciHebb.hpp"
#include "apeiron/systems/LinkScores.hpp"
#include "apeiron/systems/PersistentHomology.hpp"
#include "apeiron/systems/PhysarumSolver.hpp"

#include "test_helpers.hpp"

#include <gtest/gtest.h>

#include <cmath>
#include <fstream>
#include <regex>
#include <sstream>
#include <thread>

using namespace apeiron;
using namespace apeiron::core;

namespace {
std::vector<std::string> lines_of(const std::string& text) {
    std::vector<std::string> out;
    std::istringstream in(text);
    for (std::string l; std::getline(in, l);) out.push_back(l);
    return out;
}
}  // namespace

TEST(Metrics, TheCatalogueIsTheSpecsEightSignals) {
    const auto& c = metric_catalogue();
    ASSERT_EQ(c.size(), 8u);
    for (const char* name : {"aprn_query_seconds", "aprn_candidates_total", "aprn_pinned_bytes",
                             "aprn_projection_build_seconds", "aprn_proposal_decisions_total",
                             "aprn_flow_failures_total", "aprn_topology_stops_total", "aprn_publish_total"}) {
        bool found = false;
        for (const auto& s : c) found = found || s.name == name;
        EXPECT_TRUE(found) << name;
    }
}

TEST(Metrics, LabelValuesAreShortIdentifiersNeverIds) {
    for (const char* ok : {"accepted", "h1_refused", "cql2", "explain_search", "v1.2", "a"})
        EXPECT_TRUE(metric_label_ok(ok)) << ok;
    for (const char* bad : {"", "123", "4.5", "row:12", "/tmp/x", "a b", "node 7",
                            "abcdefghijklmnopqrstuvwxyzabcdefghijklmno"})
        EXPECT_FALSE(metric_label_ok(bad)) << bad;
}

TEST(Metrics, RecordsOnlyCatalogueSignalsWithTheirLabelKeys) {
    metrics_reset();
    EXPECT_TRUE(metric_count("aprn_publish_total", {{"outcome", "confirmed"}}));
    EXPECT_TRUE(metric_count("aprn_publish_total", {{"outcome", "confirmed"}}, 2));
    EXPECT_EQ(metric_counter("aprn_publish_total", {{"outcome", "confirmed"}}), 3u);
    EXPECT_EQ(metric_counter("aprn_publish_total", {{"outcome", "rejected"}}), 0u);
    // Refused: unknown name, wrong kind, wrong or missing keys, an id value.
    EXPECT_FALSE(metric_count("aprn_made_up_total", {{"outcome", "x"}}));
    EXPECT_FALSE(metric_observe("aprn_publish_total", {{"outcome", "x"}}, 1.0));
    EXPECT_FALSE(metric_count("aprn_publish_total", {{"result", "x"}}));
    EXPECT_FALSE(metric_count("aprn_publish_total", {}));
    EXPECT_FALSE(metric_count("aprn_topology_stops_total", {{"mode", "h1"}, {"reason", "stopped"}}));
    EXPECT_FALSE(metric_count("aprn_publish_total", {{"outcome", "42"}}));
    EXPECT_EQ(metric_dropped(), 6u);
    EXPECT_EQ(metric_counter("aprn_publish_total", {{"outcome", "confirmed"}}), 3u);
    metrics_reset();
    EXPECT_EQ(metric_dropped(), 0u);
    EXPECT_TRUE(metrics_jsonl().empty());
}

TEST(Metrics, JsonLinesCarryTheRunIdAndCumulativeBuckets) {
    metrics_reset();
    ASSERT_TRUE(metric_observe("aprn_projection_build_seconds", {{"recipe", "evidence"}}, 0.003));
    // A value on a bound counts in that bucket (le).
    ASSERT_TRUE(metric_observe("aprn_projection_build_seconds", {{"recipe", "edge"}}, 0.01));
    ASSERT_TRUE(metric_observe("aprn_projection_build_seconds", {{"recipe", "evidence"}}, 0.2));
    ASSERT_TRUE(metric_observe("aprn_projection_build_seconds", {{"recipe", "evidence"}}, 100.0));
    ASSERT_TRUE(metric_set("aprn_pinned_bytes", {{"owner", "viewer"}}, 10.0));
    ASSERT_TRUE(metric_set("aprn_pinned_bytes", {{"owner", "viewer"}}, 4096.0));
    ASSERT_TRUE(metric_count("aprn_flow_failures_total", {{"reason", "stopped"}}));
    auto lines = lines_of(metrics_jsonl());
    ASSERT_EQ(lines.size(), 4u);  // sorted by name, then labels
    EXPECT_NE(lines[2].find("\"labels\":{\"recipe\":\"edge\"},\"count\":1,\"sum\":0.01,\"buckets\":[[0.001,0],"
                            "[0.005,0],[0.01,1],"),
              std::string::npos)
        << lines[2];
    lines.erase(lines.begin() + 2);
    EXPECT_EQ(metric_run_id().size(), 8u);
    const std::string run = "{\"run\":\"" + metric_run_id() + "\",";
    for (const auto& l : lines) EXPECT_EQ(l.rfind(run, 0), 0u) << l;
    EXPECT_NE(lines[0].find("\"metric\":\"aprn_flow_failures_total\",\"kind\":\"counter\",\"labels\":{\"reason\":"
                            "\"stopped\"},\"value\":1}"),
              std::string::npos)
        << lines[0];
    EXPECT_NE(lines[1].find("\"metric\":\"aprn_pinned_bytes\",\"kind\":\"gauge\",\"labels\":{\"owner\":\"viewer\"},"
                            "\"value\":4096}"),
              std::string::npos)
        << lines[1];
    // 0.003 lands in le=0.005, 0.2 in le=0.5, 100 past the last bound.
    EXPECT_NE(lines[2].find("\"count\":3,\"sum\":100.203,\"buckets\":[[0.001,0],[0.005,1],[0.01,1],[0.05,1],"
                            "[0.1,1],[0.5,2],[1,2],[5,2],[10,2],[60,2],[null,3]]}"),
              std::string::npos)
        << lines[2];
    // The sink appends.
    apeiron::test::TempFile f(".jsonl");
    ASSERT_TRUE(write_metrics_jsonl(f.path()));
    ASSERT_TRUE(write_metrics_jsonl(f.path()));
    std::ifstream in(f.path());
    std::stringstream all;
    all << in.rdbuf();
    EXPECT_EQ(lines_of(all.str()).size(), 8u);  // 4 series, twice
    EXPECT_FALSE(write_metrics_jsonl("/nonexistent-dir/m.jsonl"));
    metrics_reset();
}

TEST(Metrics, ATimerObservesOnceWithItsFinalLabelsUnlessCancelled) {
    metrics_reset();
    {
        MetricTimer t("aprn_query_seconds", {{"operation", "stats"}, {"mode", "cql1"}, {"status", "ok"}});
        t.set_label("status", "partial");
    }
    {
        MetricTimer t("aprn_query_seconds", {{"operation", "stats"}, {"mode", "cql1"}, {"status", "ok"}});
        t.cancel();
    }
    EXPECT_EQ(metric_histogram_count("aprn_query_seconds",
                                     {{"operation", "stats"}, {"mode", "cql1"}, {"status", "partial"}}),
              1u);
    EXPECT_EQ(metric_histogram_count("aprn_query_seconds",
                                     {{"operation", "stats"}, {"mode", "cql1"}, {"status", "ok"}}),
              0u);
    metrics_reset();
}

TEST(Metrics, ConcurrentRecordsAreAllCounted) {
    metrics_reset();
    std::vector<std::thread> ts;
    for (int t = 0; t < 4; ++t)
        ts.emplace_back([] {
            for (int i = 0; i < 1000; ++i) (void)metric_count("aprn_publish_total", {{"outcome", "uncertain"}});
        });
    for (auto& t : ts) t.join();
    EXPECT_EQ(metric_counter("aprn_publish_total", {{"outcome", "uncertain"}}), 4000u);
    metrics_reset();
}

TEST(Metrics, FlowFailuresAndTopologyStopsAreCounted) {
    metrics_reset();
    // A diamond with an iteration cap of 2 does not converge.
    core::Graph g(4);
    g.add_edge(0, 1, 1.0f, 1.0f, core::EdgeType::Original, 1.0f);
    g.add_edge(1, 3, 1.0f, 1.0f, core::EdgeType::Original, 1.0f);
    g.add_edge(0, 2, 1.0f, 1.5f, core::EdgeType::Original, 1.0f);
    g.add_edge(2, 3, 1.0f, 1.5f, core::EdgeType::Original, 1.0f);
    systems::PhysarumConfig cfg;
    cfg.iterations = 2;
    const auto r = systems::PhysarumSolver(cfg).solve(g, 0, 3);
    ASSERT_EQ(r.status, systems::PathStatus::NotConverged);
    EXPECT_EQ(metric_counter("aprn_flow_failures_total", {{"reason", "not_converged"}}), 1u);
    (void)systems::PhysarumSolver(cfg).solve_multi(g, {0}, 3);
    EXPECT_EQ(metric_counter("aprn_flow_failures_total", {{"reason", "not_converged"}}), 2u);
    // A found route and an invalid input are not flow failures.
    (void)systems::PhysarumSolver().solve(g, 0, 3);
    (void)systems::PhysarumSolver().solve(g, 0, 99);
    EXPECT_EQ(lines_of(metrics_jsonl()).size(), 1u);

    // A truncated report (edge cap inside a tied grade), asked for H1.
    const float s2 = std::sqrt(2.0f);
    auto dist = [s2](uint32_t i, uint32_t j) { return (j - i == 2) ? s2 : 1.0f; };
    systems::HomologyConfig hc;
    hc.max_edges = 5;
    ASSERT_EQ(systems::compute_persistence_report(dist, 4, hc).status, systems::HomologyStatus::Truncated);
    EXPECT_EQ(metric_counter("aprn_topology_stops_total", {{"reason", "truncated"}, {"mode", "h1"}}), 1u);
    hc.max_dimension = 0;
    (void)systems::compute_persistence_report(dist, 4, hc);
    EXPECT_EQ(metric_counter("aprn_topology_stops_total", {{"reason", "truncated"}, {"mode", "h0"}}), 1u);
    // A complete report is no stop.
    (void)systems::compute_persistence_report(dist, 4, systems::HomologyConfig{});
    EXPECT_EQ(lines_of(metrics_jsonl()).size(), 3u);
    metrics_reset();
}

TEST(Metrics, TheExecutorTimesEachStatementUnderItsStatus) {
    metrics_reset();
    core::Graph g(3);
    g.add_edge(0, 1);
    query::ExecutorContext ctx;
    ctx.graph = &g;
    query::Executor exec(ctx);
    ASSERT_TRUE(exec.run("STATS").success);
    ASSERT_TRUE(exec.run("STATS").success);
    (void)exec.run("SUBGRAPH 99");
    EXPECT_EQ(metric_histogram_count("aprn_query_seconds", {{"operation", "stats"}, {"mode", "cql1"}, {"status", "ok"}}),
              2u);
    // A failed statement is timed under its own status.
    EXPECT_EQ(lines_of(metrics_jsonl()).size(), 2u);
    // A parse error never reaches execution: nothing timed.
    (void)exec.run("NOT A STATEMENT");
    EXPECT_EQ(lines_of(metrics_jsonl()).size(), 2u);
    metrics_reset();
}

// The CLI appends the process's signals at exit when
// observability.metrics_path is set (here through the APRN_ environment
// override), for both query dialects; unset, nothing is written.
TEST(Metrics, TheCliAppendsItsSignalsAsJsonLinesAtExit) {
    if (apeiron::test::aprn_binary_path().empty()) GTEST_SKIP() << "needs the aprn CLI";
    apeiron::test::TempFile text(".txt");
    {
        std::ofstream(text.path()) << "Rain over the moor.\n\nWind across the fen and the moor.\n\n"
                                      "A heron by the fen.\n\nThe moor at dusk with rain.\n";
    }
    apeiron::test::TempFile arena(".aprn");
    std::filesystem::remove(arena.path());
    ASSERT_EQ(apeiron::test::run_aprn("ingest \"" + text.string() + "\" -o \"" + arena.string() + "\"").first, 0);
    apeiron::test::TempFile sink(".jsonl");
    std::filesystem::remove(sink.path());
    const std::string env = "APRN_OBSERVABILITY_METRICS_PATH=\"" + sink.string() + "\"";
    ASSERT_EQ(apeiron::test::run_aprn("cql -f \"" + arena.string() + "\" STATS", env).first, 0);
    ASSERT_EQ(apeiron::test::run_aprn("cql --dialect 2 -f \"" + arena.string() + "\" STATS", env).first, 0);
    std::ifstream in(sink.path());
    std::stringstream all;
    all << in.rdbuf();
    const auto lines = lines_of(all.str());
    ASSERT_EQ(lines.size(), 2u) << all.str();
    const std::regex row(R"re(\{"run":"[0-9a-f]{8}","metric":"aprn_query_seconds","kind":"histogram",)re"
                         R"re("labels":\{"operation":"stats","mode":"cql([12])","status":"ok"\},"count":1,.*\})re");
    std::smatch m0, m1;
    ASSERT_TRUE(std::regex_match(lines[0], m0, row)) << lines[0];
    ASSERT_TRUE(std::regex_match(lines[1], m1, row)) << lines[1];
    EXPECT_EQ(m0[1].str() + m1[1].str(), "12");
    // Two processes, two run ids.
    EXPECT_NE(lines[0].substr(8, 8), lines[1].substr(8, 8));
    // Unset: no file.
    std::filesystem::remove(sink.path());
    ASSERT_EQ(apeiron::test::run_aprn("cql -f \"" + arena.string() + "\" STATS").first, 0);
    EXPECT_FALSE(std::filesystem::exists(sink.path()));
}

TEST(Metrics, ProjectionBuildsAreTimedByRecipe) {
    metrics_reset();
    core::Graph g(5);
    for (uint32_t i = 0; i + 1 < 5; ++i) g.add_edge(i, i + 1);
    systems::LinkScoreConfig cfg;
    (void)systems::score_links(g, cfg);
    cfg.evidence_only = false;
    (void)systems::score_links(g, cfg);
    systems::LinkExclusions ex;
    ex.nodes.push_back(4);
    (void)systems::explain_link(g, 0, 2, systems::LinkMethod::Ch3L2, ex, true);
    (void)systems::CannistraciHebbSystem(systems::CannistraciHebbConfig{}).predict(g);
    const auto h = [](const char* recipe) {
        return metric_histogram_count("aprn_projection_build_seconds", {{"recipe", recipe}});
    };
    EXPECT_EQ(h("evidence"), 1u);
    EXPECT_EQ(h("all_relations"), 1u);
    EXPECT_EQ(h("evidence_excluding"), 1u);
    EXPECT_GE(h("legacy_all_relations") + h("legacy_evidence"), 1u);
    metrics_reset();
}
