// tests/test_bench_harness.cpp
// ============================================================================
// Apeiron — Benchmark Harness Tests (T1E-07)
// ============================================================================
//
// Two jobs, both kept fast so ctest stays quick:
//
//   1. Smoke: a tiny-N sanity run of every benchmark scenario
//      (benchmarks/bench_scenarios.cpp), asserting each reports sane,
//      non-empty metrics.
//
//   2. Determinism proof: on a seeded 5K-node graph, the thread-parallel
//      CannistraciHebbSystem::predict() must produce EXACTLY the same
//      proposal list (sources, targets, bitwise-equal scores), the same
//      candidate count and the same early-exit behaviour at max_proposals
//      as the sequential scan.
// ============================================================================

#include "benchmarks/bench_scenarios.hpp"

#include "apeiron/core/Graph.hpp"
#include "apeiron/systems/CannistraciHebb.hpp"

#include <gtest/gtest.h>

#include <string>

using namespace apeiron;
using namespace apeiron::core;
using namespace apeiron::systems;

// ============================================================================
// Scenario smoke runs (tiny N, seconds at most)
// ============================================================================

TEST(BenchHarnessSmoke, HnswTinyScaleRun) {
    bench::HnswParams p;
    p.n = 200;
    p.dim = 16;
    p.queries = 5;

    auto rows = bench::run_hnsw(p);
    ASSERT_EQ(rows.size(), 1u);
    const auto& r = rows.front();
    ASSERT_TRUE(r.ok) << r.error;

    const std::string* build = r.find("build");
    const std::string* mean = r.find("mean");
    const std::string* p99 = r.find("p99");
    const std::string* recall = r.find("recall@10");
    const std::string* nodes = r.find("nodes");
    ASSERT_NE(build, nullptr);
    ASSERT_NE(mean, nullptr);
    ASSERT_NE(p99, nullptr);
    ASSERT_NE(recall, nullptr);
    ASSERT_NE(nodes, nullptr);

    EXPECT_EQ(*nodes, std::to_string(p.n));
    EXPECT_GT(r.seconds, 0.0);
    EXPECT_GT(std::stod(*recall), 0.0) << "recall@10 should be non-zero";
}

TEST(BenchHarnessSmoke, IngestTinyRun) {
    bench::IngestParams p;
    p.documents = 4;
    p.target_chunks = 30;
    p.dim = 16;

    auto rows = bench::run_ingest(p);
    ASSERT_EQ(rows.size(), 1u);
    const auto& r = rows.front();
    ASSERT_TRUE(r.ok) << r.error;

    const std::string* chunks = r.find("chunks");
    const std::string* rate = r.find("chunks/s");
    const std::string* mbps = r.find("MB/s");
    const std::string* edges = r.find("graph-edges");
    ASSERT_NE(chunks, nullptr);
    ASSERT_NE(rate, nullptr);
    ASSERT_NE(mbps, nullptr);
    ASSERT_NE(edges, nullptr);

    EXPECT_GE(std::stoul(*chunks), p.documents) << "each document yields >= 1 chunk";
    EXPECT_GT(std::stod(*rate), 0.0);
    EXPECT_GT(std::stod(*mbps), 0.0);
    EXPECT_GT(std::stoul(*edges), 0u) << "kNN graph must be built";
}

TEST(BenchHarnessSmoke, ChPredictTinyRun_ReportsBothModes) {
    bench::ChPredictParams p;
    p.nodes = 400;   // >= 128, so the threaded path engages
    p.edges = 1'600;

    auto rows = bench::run_ch_predict(p);
    ASSERT_EQ(rows.size(), 2u) << "sequential + threaded rows";
    ASSERT_TRUE(rows[0].ok) << rows[0].error;
    ASSERT_TRUE(rows[1].ok) << rows[1].error;

    EXPECT_EQ(*rows[0].find("threads"), "1");
    ASSERT_NE(rows[1].find("speedup"), nullptr);
    EXPECT_EQ(*rows[1].find("matches-seq"), "yes")
        << "parallel result must match the sequential one";
}

#ifdef APEIRON_HAS_TUI
TEST(BenchHarnessSmoke, RenderTinyRun) {
    bench::RenderParams p;
    p.nodes = 100;
    p.edges = 400;
    p.chars_w = 40;
    p.chars_h = 12;
    p.frames = 10;
    p.time_budget_s = 5;

    auto rows = bench::run_render(p);
    ASSERT_EQ(rows.size(), 1u);
    const auto& r = rows.front();
    ASSERT_TRUE(r.ok) << r.error;

    const std::string* frames = r.find("frames");
    const std::string* ms = r.find("ms/frame");
    const std::string* fps = r.find("fps");
    ASSERT_NE(frames, nullptr);
    ASSERT_NE(ms, nullptr);
    ASSERT_NE(fps, nullptr);

    EXPECT_GE(std::stoul(*frames), 1u);
    EXPECT_GT(std::stod(*fps), 0.0);
}
#else
TEST(BenchHarnessSmoke, RenderSkippedWithoutTui) {
    auto rows = bench::run_render(bench::RenderParams{});
    ASSERT_EQ(rows.size(), 1u);
    EXPECT_FALSE(rows.front().ok);
    EXPECT_NE(rows.front().error.find("without TUI"), std::string::npos);
}
#endif

// ============================================================================
// Determinism proof: parallel CH predict == sequential CH predict
// ============================================================================

namespace {

/// Seeded 5K-node graph with plenty of 2-hop candidates.
Graph make_seeded_graph() {
    return bench::make_benchmark_graph(5'000, 15'000, 12345);
}

/// Elementwise equality: same order, same endpoints, bitwise-equal scores.
void expect_identical(const CannistraciHebbResult& seq,
                      const CannistraciHebbResult& par) {
    ASSERT_EQ(seq.candidates_evaluated, par.candidates_evaluated);
    ASSERT_EQ(seq.proposals.size(), par.proposals.size());
    for (std::size_t i = 0; i < seq.proposals.size(); ++i) {
        ASSERT_EQ(seq.proposals[i].source, par.proposals[i].source)
            << "proposal " << i << " source differs";
        ASSERT_EQ(seq.proposals[i].target, par.proposals[i].target)
            << "proposal " << i << " target differs";
        ASSERT_EQ(seq.proposals[i].ch_score, par.proposals[i].ch_score)
            << "proposal " << i << " score differs";
    }
}

} // namespace

TEST(ChParallelDeterminism, SeqVsParallel_Seeded5K_Identical) {
    const auto graph = make_seeded_graph();

    CannistraciHebbConfig cfg;
    cfg.threshold = 0.01f;             // low bar: rich proposal set
    cfg.max_proposals = 10'000'000;     // no cap: full-scan comparison

    CannistraciHebbConfig seq_cfg = cfg;
    seq_cfg.threads = 1;
    CannistraciHebbConfig par_cfg = cfg;
    par_cfg.threads = 16;

    const auto seq = CannistraciHebbSystem(seq_cfg).predict(graph);
    const auto par = CannistraciHebbSystem(par_cfg).predict(graph);

    ASSERT_FALSE(seq.proposals.empty());
    EXPECT_GT(seq.candidates_evaluated, 0u);
    expect_identical(seq, par);

    // Both must be sorted by descending score.
    for (std::size_t i = 1; i < par.proposals.size(); ++i) {
        EXPECT_GE(par.proposals[i - 1].ch_score, par.proposals[i].ch_score);
    }
}

TEST(ChParallelDeterminism, SeqVsParallel_MaxProposalsCap_Identical) {
    const auto graph = make_seeded_graph();

    CannistraciHebbConfig cfg;
    cfg.threshold = 0.01f;
    cfg.max_proposals = 64;  // hits the early-exit mid-scan

    CannistraciHebbConfig seq_cfg = cfg;
    seq_cfg.threads = 1;
    CannistraciHebbConfig par_cfg = cfg;
    par_cfg.threads = 16;

    const auto seq = CannistraciHebbSystem(seq_cfg).predict(graph);
    const auto par = CannistraciHebbSystem(par_cfg).predict(graph);

    EXPECT_LE(seq.proposals.size(), 64u);
    ASSERT_EQ(seq.proposals.size(), par.proposals.size());
    ASSERT_GE(seq.proposals.size(), 1u);
    expect_identical(seq, par);
}

TEST(ChParallelDeterminism, SeqVsParallel_ZeroCapEdgeCase_Identical) {
    // max_proposals == 0 stops the sequential scan right after the first
    // proposal; the parallel replay must reproduce that exact quirk.
    const auto graph = make_seeded_graph();

    CannistraciHebbConfig cfg;
    cfg.threshold = 0.01f;
    cfg.max_proposals = 0;

    CannistraciHebbConfig seq_cfg = cfg;
    seq_cfg.threads = 1;
    CannistraciHebbConfig par_cfg = cfg;
    par_cfg.threads = 16;

    const auto seq = CannistraciHebbSystem(seq_cfg).predict(graph);
    const auto par = CannistraciHebbSystem(par_cfg).predict(graph);

    ASSERT_EQ(seq.proposals.size(), 1u);
    expect_identical(seq, par);
}

TEST(ChParallelDeterminism, SmallGraphsTakeSequentialPath_Identical) {
    // Below the parallel threshold the thread count is ignored; output must
    // equal the historical single-threaded result.
    Graph g(5);
    g.add_edge(0, 1);
    g.add_edge(1, 2);
    g.add_edge(1, 3);
    g.add_edge(1, 4);

    CannistraciHebbConfig cfg;
    cfg.threshold = 0.01f;

    CannistraciHebbConfig par_cfg = cfg;
    par_cfg.threads = 16;  // forced, but tiny graph -> sequential anyway

    const auto seq = CannistraciHebbSystem(cfg).predict(g);
    const auto par = CannistraciHebbSystem(par_cfg).predict(g);
    expect_identical(seq, par);
    EXPECT_GT(seq.proposals.size(), 0u);
}
