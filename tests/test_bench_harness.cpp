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
//      §9.3 coverage (wave 11): layout (exact + Barnes-Hut rows),
//      louvain, snapshot (msgpack write/read) and ipc (EdgeDelta
//      loopback) smoke here alongside the original four.
//
//   2. Determinism proof: on a seeded 5K-node graph, the thread-parallel
//      CannistraciHebbSystem::predict() must produce EXACTLY the same
//      proposal list (sources, targets, bitwise-equal scores), the same
//      candidate counts and the same status as the single-worker scan,
//      including the exact top-k at a binding max_proposals.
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
// UX-02: input-to-paint over the complete path, navigation and edits apart.
TEST(BenchHarnessSmoke, FrameTinyRun_NavigateAndEditRows) {
    bench::FrameParams p;
    p.nodes = 100;
    p.edges = 400;
    p.chars_w = 40;
    p.chars_h = 12;
    p.navigations = 20;
    p.edits = 2;
    p.time_budget_s = 20;
    auto rows = bench::run_frames(p);
    ASSERT_EQ(rows.size(), 3u);
    for (const auto& r : rows) {
        ASSERT_TRUE(r.ok) << r.error;
        EXPECT_EQ(r.scenario, "frame");
        const double p50 = std::stod(*r.find("p50-ms")), p95 = std::stod(*r.find("p95-ms")),
                     mx = std::stod(*r.find("max-ms"));
        EXPECT_LE(p50, p95);
        EXPECT_LE(p95, mx);
        EXPECT_GT(mx, 0.0);
        ASSERT_NE(r.find("raster-ms"), nullptr);
        ASSERT_NE(r.find("write-ms"), nullptr);
    }
    EXPECT_EQ(rows[0].label.rfind("navigate", 0), 0u);
    EXPECT_EQ(*rows[0].find("inputs"), "20");
    ASSERT_NE(rows[0].find("60fps-target"), nullptr);
    EXPECT_EQ(rows[1].label.rfind("edit", 0), 0u);
    EXPECT_EQ(rows[2].label.rfind("relayout", 0), 0u);
    for (std::size_t i : {1u, 2u}) {
        EXPECT_EQ(*rows[i].find("inputs"), "2");
        // An edit lays the graph out: its layout time is part of the path.
        EXPECT_GT(std::stod(*rows[i].find("layout-ms")), 0.0);
    }
}
#else
TEST(BenchHarnessSmoke, RenderSkippedWithoutTui) {
    auto rows = bench::run_render(bench::RenderParams{});
    ASSERT_EQ(rows.size(), 1u);
    EXPECT_FALSE(rows.front().ok);
    EXPECT_NE(rows.front().error.find("without TUI"), std::string::npos);
}
#endif

TEST(BenchHarnessSmoke, LayoutTinyRun_ThreeRows) {
    bench::LayoutParams p;
    p.exact_nodes = 60;
    p.bh_nodes_10k = 80;
    p.bh_nodes_50k = 100;
    p.edges_per_node = 3;
    p.iterations = 3;

    auto rows = bench::run_layout(p);
    ASSERT_EQ(rows.size(), 3u) << "exact + two Barnes-Hut rows";
    for (const auto& r : rows) {
        ASSERT_TRUE(r.ok) << r.error;
        ASSERT_NE(r.find("ms/iter"), nullptr);
        ASSERT_NE(r.find("iters"), nullptr);
        ASSERT_NE(r.find("path"), nullptr) << "records which engine ran";
        EXPECT_GT(r.seconds, 0.0);
    }
    // Row order is fixed: exact first, Barnes-Hut rows after.
    EXPECT_NE(rows[0].find("path")->find("exact"), std::string::npos);
    EXPECT_NE(rows[1].find("path")->find("Barnes-Hut"), std::string::npos);
    EXPECT_NE(rows[2].find("path")->find("Barnes-Hut"), std::string::npos);
}

TEST(BenchHarnessSmoke, LouvainTinyRun) {
    bench::LouvainParams p;
    p.nodes = 800;
    p.edges = 3'000;

    auto rows = bench::run_louvain(p);
    ASSERT_EQ(rows.size(), 1u);
    const auto& r = rows.front();
    ASSERT_TRUE(r.ok) << r.error;

    const std::string* communities = r.find("communities");
    const std::string* modularity = r.find("modularity");
    const std::string* levels = r.find("levels");
    const std::string* total_ms = r.find("total-ms");
    ASSERT_NE(communities, nullptr);
    ASSERT_NE(modularity, nullptr);
    ASSERT_NE(levels, nullptr);
    ASSERT_NE(total_ms, nullptr);

    EXPECT_GE(std::stoul(*communities), 1u);
    EXPECT_LE(std::stoul(*communities),
              static_cast<unsigned long long>(p.nodes));
    EXPECT_GT(r.seconds, 0.0);
    // Modularity is a signed score in [-0.5, 1]; stod accepts the sign.
    EXPECT_GE(std::stod(*modularity), -0.5);
    EXPECT_LE(std::stod(*modularity), 1.0);
}

TEST(BenchHarnessSmoke, SnapshotTinyRun) {
    bench::SnapshotParams p;
    p.nodes = 300;

    auto rows = bench::run_snapshot(p);
    ASSERT_EQ(rows.size(), 1u);
    const auto& r = rows.front();
    ASSERT_TRUE(r.ok) << r.error;

    const std::string* write_ms = r.find("write-ms");
    const std::string* size_kb = r.find("size-KB");
    const std::string* read_ms = r.find("read-ms");
    const std::string* nodes = r.find("nodes");
    const std::string* edges = r.find("edges");
    ASSERT_NE(write_ms, nullptr);
    ASSERT_NE(size_kb, nullptr);
    ASSERT_NE(read_ms, nullptr);
    ASSERT_NE(nodes, nullptr);
    ASSERT_NE(edges, nullptr);

    EXPECT_GT(std::stod(*write_ms), 0.0);
    EXPECT_GT(std::stod(*size_kb), 0.0) << "file must exist and be nonzero";
    EXPECT_GT(std::stod(*read_ms), 0.0);
    EXPECT_EQ(*nodes, std::to_string(p.nodes));
    EXPECT_EQ(*edges, std::to_string(p.nodes)) << "ring backbone";
}

TEST(BenchHarnessSmoke, IpcTinyRun) {
    bench::IpcParams p;
    p.deltas = 300;
    p.warmup_deltas = 50;
    p.nodes = 16;   // too few for 350 distinct pairs: the runner raises it
    p.deadline_s = 10;

    auto rows = bench::run_ipc(p);
    ASSERT_EQ(rows.size(), 1u);
    const auto& r = rows.front();
    ASSERT_TRUE(r.ok) << r.error;

    const std::string* mps = r.find("msgs/s");
    const std::string* applied = r.find("applied");
    const std::string* path = r.find("path");
    ASSERT_NE(mps, nullptr);
    ASSERT_NE(applied, nullptr);
    ASSERT_NE(path, nullptr);

    EXPECT_GT(std::stod(*mps), 0.0);
    EXPECT_EQ(*applied, std::to_string(p.deltas + p.warmup_deltas))
        << "every distinct Add must have landed as one edge";
    EXPECT_NE(path->find("IpcClient"), std::string::npos);
}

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
    // max_proposals == 0 means zero (spec LNK-02): an empty, complete
    // result with nothing scanned — for every worker count. (Before wave
    // 19 it returned one proposal, an early-exit quirk.)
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

    EXPECT_TRUE(seq.proposals.empty());
    EXPECT_EQ(seq.candidates_evaluated, 0u);
    EXPECT_EQ(seq.status, PredictStatus::Complete);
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
