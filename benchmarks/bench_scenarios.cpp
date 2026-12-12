// benchmarks/bench_scenarios.cpp
// ============================================================================
// Apeiron — Benchmark Scenarios Implementation (T1E-07)
// ============================================================================

#include "benchmarks/bench_scenarios.hpp"

#include "apeiron/core/SimdVec.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <random>
#include <thread>

#ifdef _WIN32
#include <process.h>
#define getpid _getpid
#else
#include <unistd.h>
#endif

namespace apeiron::bench {

namespace {

using Clock = std::chrono::steady_clock;

double elapsed_s(Clock::time_point t0) {
    return std::chrono::duration<double>(Clock::now() - t0).count();
}

/// 12.5KB-ish formatted human count: 10000 -> "10K", 1536000 -> "1.5M".
std::string human_count(uint64_t v) {
    if (v >= 1'000'000) {
        char buf[32];
        std::snprintf(buf, sizeof(buf), "%.2fM",
                      static_cast<double>(v) / 1e6);
        return buf;
    }
    if (v >= 1'000) {
        char buf[32];
        std::snprintf(buf, sizeof(buf), "%zuK",
                      static_cast<std::size_t>(v / 1'000));
        return buf;
    }
    return std::to_string(v);
}

/// Fixed width for a seconds cell.
std::string fmt_s(double s) {
    char buf[32];
    std::snprintf(buf, sizeof(buf), "%8.3f s", s);
    return buf;
}

/// Latency cell in microseconds.
std::string fmt_us(double us) {
    char buf[32];
    std::snprintf(buf, sizeof(buf), "%.1f us", us);
    return buf;
}

/// Percentile of a sorted-or-unsorted sample (sorts a copy).
double percentile(std::vector<double> sample, double q) {
    if (sample.empty())
        return 0.0;
    std::sort(sample.begin(), sample.end());
    const auto idx = static_cast<std::size_t>(
        std::ceil(q * static_cast<double>(sample.size())) - 1);
    return sample[std::min(idx, sample.size() - 1)];
}

/// Arena size (MiB) that guarantees HNSW capacity for `n` nodes with the
/// given M. Layout: the graph region is 20% of the file; the edge store
/// (T2-01) carves max(1 MiB, 25% of the region) off its tail, leaving
/// 15% of the file HNSW-usable; node entries get 80% of that, entry size
/// = 16 + 8*M bytes.
std::size_t arena_mb_for_hnsw(uint32_t n, uint16_t M) {
    const double entry = 16.0 + 8.0 * static_cast<double>(M);
    // total >= n * entry / 0.8 / 0.15, plus fixed regions and 15% headroom
    // (the additive slack also covers the 1 MiB edge-store floor).
    const double need =
        static_cast<double>(n) * entry * 8.3333 * 1.15 + (4 << 20);
    const auto mb = static_cast<std::size_t>(std::ceil(need / (1 << 20)));
    return std::max<std::size_t>(mb, 16);
}

} // namespace

// ---- ScenarioReport ----------------------------------------------------------

const std::string* ScenarioReport::find(std::string_view name) const {
    for (const auto& m : metrics) {
        if (m.name == name) {
            return &m.value;
        }
    }
    return nullptr;
}

// ---- TempArenaFile -----------------------------------------------------------

namespace {

/// Process-wide counter for unique arena file names.
std::atomic<uint32_t> g_arena_counter{0};

} // namespace

TempArenaFile::TempArenaFile() {
    auto tmp = std::filesystem::temp_directory_path();
    path_ = tmp / ("aprn_bench_" + std::to_string(::getpid()) + "_" +
                   std::to_string(g_arena_counter.fetch_add(1u)) + ".aprn");
    std::filesystem::remove(path_);
}

TempArenaFile::~TempArenaFile() { std::filesystem::remove(path_); }

// ---- Seeded generators --------------------------------------------------------

core::Graph make_benchmark_graph(uint32_t nodes, uint32_t edges,
                                  uint64_t seed) {
    core::Graph g(nodes);

    // Ring backbone: connectivity + every node has 2-hop candidates.
    for (uint32_t i = 0; i < nodes; ++i) {
        g.add_edge(i, (i + 1) % nodes);
    }

    // Random edges until the target undirected edge count is reached.
    // add_edge() updates existing edges in place, so duplicates merely
    // waste a trial and the loop converges deterministically.
    std::mt19937_64 rng(seed);
    while (g.num_edges() / 2 < edges) {
        const uint32_t u = static_cast<uint32_t>(rng() % nodes);
        const uint32_t v = static_cast<uint32_t>(rng() % nodes);
        if (u != v) {
            g.add_edge(u, v);
        }
    }
    return g;
}

std::vector<std::string> make_benchmark_documents(uint32_t documents,
                                                 uint32_t target_chunks,
                                                 uint64_t seed) {
    static constexpr const char* kWords[] = {
        "autopoietic",   "semantic",   "arena",      "memory",
        "entity",        "graph",      "hnsw",       "embedding",
        "physarum",      "conductivity", "hallucinated", "link",
        "prediction",     "topology",   "sheaf",      "consistency",
        "query",          "language",   "braille",    "canvas",
        "automata",       "ingest",     "chunk",      "vector",
        "neighbor",       "distance",   "cluster",    "homology",
        "persistence",    "layout",     "force",      "friction"};

    // Default chunker: 512-char chunks, 64 overlap -> 448-char stride.
    // Size each document so the split yields per_doc chunks.
    const uint32_t per_doc =
        std::max<uint32_t>(1, (target_chunks + documents - 1) / documents);
    const std::size_t doc_len =
        512 + static_cast<std::size_t>(per_doc - 1) * 448 + 16;

    std::mt19937_64 rng(seed);
    std::vector<std::string> docs;
    docs.reserve(documents);
    for (uint32_t d = 0; d < documents; ++d) {
        std::string doc;
        doc.reserve(doc_len + 32);
        while (doc.size() < doc_len) {
            doc += kWords[rng() % std::size(kWords)];
            doc += ' ';
        }
        docs.push_back(std::move(doc));
    }
    return docs;
}

// ---- Scenario: HNSW scale ----------------------------------------------------

std::vector<ScenarioReport> run_hnsw(const HnswParams& p) {
    ScenarioReport row;
    row.scenario = "hnsw";
    row.label = "N=" + human_count(p.n) + " dim=" + std::to_string(p.dim) +
               " (L2, M=" + std::to_string(p.M) + ")";

    TempArenaFile arena_file;
    core::ArenaOptions opts;
    opts.path = arena_file.path();
    opts.size_mb = arena_mb_for_hnsw(p.n, p.M);
    opts.entity_capacity = static_cast<uint64_t>(p.n) * 2 + 1024;
    opts.create_if_missing = true;

    try {
        core::HyperArena arena(opts);

        // Seeded vector store: entity i's vector lives at slot i
        // (fresh arena allocates ids 0..n-1 in insertion order).
        std::vector<float> data(static_cast<std::size_t>(p.n) * p.dim);
        {
            std::mt19937_64 rng(p.seed);
            std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
            for (auto& x : data) {
                x = dist(rng);
            }
        }

        core::HNSWConfig cfg;
        cfg.M = p.M;
        cfg.ef_construction = p.ef_construction;
        cfg.ef_search = p.ef_search;
        cfg.dim = p.dim;
        cfg.metric = core::simd::Metric::L2;

        core::HNSWIndex idx(arena, cfg, [&data, dim = p.dim](EntityId eid)
                                     -> const float* {
            return data.data() +
                   static_cast<std::size_t>(eid) * dim;
        });
        idx.seed(p.seed);

        // Build: one entity + one index insert per vector.
        const auto t0 = Clock::now();
        for (uint32_t i = 0; i < p.n; ++i) {
            (void)arena.entities().allocate();
            if (!idx.insert(EntityId{i}).has_value()) {
                row.ok = false;
                row.error = "HNSW index full at vector " + std::to_string(i);
                return {row};
            }
        }
        const double build_s = elapsed_s(t0);

        // Queries: seeded, disjoint from the data seed.
        const uint32_t qn = p.queries;
        std::vector<std::vector<float>> queries(qn);
        {
            std::mt19937_64 rng(p.seed ^ 0x9E3779B97F4A7C15ull);
            std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
            for (auto& q : queries) {
                q.resize(p.dim);
                for (auto& x : q) {
                    x = dist(rng);
                }
            }
        }

        // Warmup (page faults on the mmap'd graph region), then timed runs.
        for (int w = 0; w < 3; ++w) {
            (void)idx.search(queries[static_cast<std::size_t>(w) % qn].data(),
                             10);
        }

        std::vector<double> lat_us;
        lat_us.reserve(qn);
        double recall_sum = 0.0;
        const auto t1 = Clock::now();
        for (uint32_t q = 0; q < qn; ++q) {
            const auto* qv = queries[q].data();
            const auto ts = Clock::now();
            auto found = idx.search(qv, 10);
            lat_us.push_back(
                std::chrono::duration<double, std::micro>(Clock::now() - ts)
                    .count());

            // Exact brute-force ground truth for recall@10.
            struct Hit {
                EntityId eid;
                float d;
            };
            std::vector<Hit> hits;
            hits.reserve(p.n);
            for (uint32_t i = 0; i < p.n; ++i) {
                const float d = core::simd::distance(
                    qv, data.data() + static_cast<std::size_t>(i) * p.dim,
                    p.dim, core::simd::Metric::L2);
                hits.push_back({EntityId{i}, d});
            }
            std::sort(hits.begin(), hits.end(),
                      [](const Hit& a, const Hit& b) { return a.d < b.d; });
            if (hits.size() > 10) {
                hits.resize(10);
            }

            std::size_t common = 0;
            for (const auto& f : found) {
                for (const auto& h : hits) {
                    if (f.entity_id == h.eid) {
                        ++common;
                        break;
                    }
                }
            }
            recall_sum += static_cast<double>(common) /
                          static_cast<double>(hits.size());
        }
        const double search_s = elapsed_s(t1);

        double mean_us = 0.0;
        for (double x : lat_us) {
            mean_us += x;
        }
        mean_us /= static_cast<double>(lat_us.size());

        row.seconds = build_s + search_s;
        row.metrics.push_back({"build", fmt_s(build_s)});
        row.metrics.push_back({"mean", fmt_us(mean_us)});
        row.metrics.push_back({"p99", fmt_us(percentile(lat_us, 0.99))});
        char buf[32];
        std::snprintf(buf, sizeof(buf), "%.3f",
                      recall_sum / static_cast<double>(qn));
        row.metrics.push_back({"recall@10", buf});
        row.metrics.push_back({"nodes", std::to_string(idx.node_count())});
    } catch (const std::exception& e) {
        row.ok = false;
        row.error = e.what();
    }

    return {row};
}

// ---- Scenario: ingest throughput ---------------------------------------------

std::vector<ScenarioReport> run_ingest(const IngestParams& p) {
    ScenarioReport row;
    row.scenario = "ingest";
    row.label = "~" + human_count(p.target_chunks) + " chunks, dim=" +
               std::to_string(p.dim) + " (stub provider)";

    TempArenaFile arena_file;
    core::ArenaOptions opts;
    opts.path = arena_file.path();
    opts.size_mb = 64;
    opts.entity_capacity =
        static_cast<uint64_t>(p.target_chunks) * 2 + 4096;
    opts.create_if_missing = true;

    try {
        core::HyperArena arena(opts);

        auto docs = make_benchmark_documents(p.documents, p.target_chunks,
                                            p.seed);
        std::size_t total_bytes = 0;
        for (const auto& d : docs) {
            total_bytes += d.size();
        }

        systems::IngestConfig cfg;
        cfg.hnsw.dim = p.dim;  // Match the provider (index reads dim floats).
        cfg.graph_k = 10;

        auto embedder =
            std::make_unique<systems::StubEmbeddingProvider>(p.dim, p.seed);
        systems::IngestPipeline pipeline(arena, std::move(embedder), cfg);

        auto result = pipeline.ingest_documents(docs);
        if (!result.has_value()) {
            row.ok = false;
            row.error = result.error();
            return {row};
        }

        const double ingest_s = result->elapsed_ms / 1000.0;
        row.seconds = ingest_s;
        row.metrics.push_back(
            {"chunks", std::to_string(result->chunks_created)});
        char mbuf[32];
        std::snprintf(mbuf, sizeof(mbuf), "%.2f",
                      static_cast<double>(total_bytes) / 1.0e6);
        row.metrics.push_back({"text-MB", mbuf});
        char buf[64];
        std::snprintf(buf, sizeof(buf), "%.0f",
                      static_cast<double>(result->chunks_created) / ingest_s);
        row.metrics.push_back({"chunks/s", buf});
        std::snprintf(buf, sizeof(buf), "%.1f",
                      static_cast<double>(total_bytes) / (1000.0 * 1000.0) /
                          ingest_s);
        row.metrics.push_back({"MB/s", buf});
        row.metrics.push_back({"graph-edges",
                              std::to_string(result->graph_edges)});
    } catch (const std::exception& e) {
        row.ok = false;
        row.error = e.what();
    }

    return {row};
}

// ---- Scenario: CH predict (sequential vs threaded) ----------------------------

std::vector<ScenarioReport> run_ch_predict(const ChPredictParams& p) {
    std::vector<ScenarioReport> rows;

    const auto graph = make_benchmark_graph(p.nodes, p.edges, p.seed);

    systems::CannistraciHebbConfig base;
    base.threshold = p.threshold;
    base.max_proposals = p.max_proposals;

    // Sequential mode (threads=1). One warmup run primes the allocator,
    // then the timed run.
    systems::CannistraciHebbConfig seq_cfg = base;
    seq_cfg.threads = 1;
    systems::CannistraciHebbSystem seq_ch(seq_cfg);
    (void)seq_ch.predict(graph);

    ScenarioReport seq_row;
    seq_row.scenario = "ch-predict";
    seq_row.label = "N=" + human_count(p.nodes) + " E=" +
                    human_count(p.edges) + ", sequential";
    const auto t0 = Clock::now();
    auto seq_result = seq_ch.predict(graph);
    seq_row.seconds = elapsed_s(t0);
    seq_row.metrics.push_back({"threads", "1"});
    seq_row.metrics.push_back({"candidates",
                               std::to_string(seq_result.candidates_evaluated)});
    seq_row.metrics.push_back({"proposals",
                               std::to_string(seq_result.proposals.size())});
    seq_row.metrics.push_back({"scan", fmt_s(seq_row.seconds)});
    rows.push_back(std::move(seq_row));

    // Threaded mode. Also verifies the parallel result against the
    // sequential one element-by-element (source, target, bitwise float).
    const uint32_t threads = [&] {
        if (p.threads != 0) {
            return std::min<uint32_t>(16, p.threads);
        }
        const unsigned hw = std::thread::hardware_concurrency();
        return hw == 0 ? 1u
                        : std::min<uint32_t>(16, static_cast<uint32_t>(hw));
    }();

    systems::CannistraciHebbConfig par_cfg = base;
    par_cfg.threads = threads;
    systems::CannistraciHebbSystem par_ch(par_cfg);
    (void)par_ch.predict(graph);  // warmup

    ScenarioReport row;
    row.scenario = "ch-predict";
    row.label = "N=" + human_count(p.nodes) + " E=" +
                human_count(p.edges) + ", threaded";
    const auto t1 = Clock::now();
    auto par_result = par_ch.predict(graph);
    row.seconds = elapsed_s(t1);

    bool identical =
        par_result.candidates_evaluated == seq_result.candidates_evaluated &&
        par_result.proposals.size() == seq_result.proposals.size();
    if (identical) {
        for (std::size_t i = 0; i < seq_result.proposals.size(); ++i) {
            const auto& a = seq_result.proposals[i];
            const auto& b = par_result.proposals[i];
            if (a.source != b.source || a.target != b.target ||
                a.ch_score != b.ch_score) {
                identical = false;
                break;
            }
        }
    }

    char buf[32];
    std::snprintf(buf, sizeof(buf), "%.2fx", rows.front().seconds / row.seconds);

    row.metrics.push_back({"threads", std::to_string(threads)});
    row.metrics.push_back({"candidates",
                           std::to_string(par_result.candidates_evaluated)});
    row.metrics.push_back({"proposals",
                           std::to_string(par_result.proposals.size())});
    row.metrics.push_back({"scan", fmt_s(row.seconds)});
    row.metrics.push_back({"speedup", buf});
    row.metrics.push_back({"matches-seq", identical ? "yes" : "NO"});
    rows.push_back(std::move(row));

    return rows;
}

// ---- Scenario: Braille render throughput --------------------------------------

std::vector<ScenarioReport> run_render(const RenderParams& p) {
    ScenarioReport row;
    row.scenario = "render";
    row.label = std::to_string(p.chars_w) + "x" + std::to_string(p.chars_h) +
               " cells, N=" + human_count(p.nodes);

#ifdef APEIRON_HAS_TUI
    try {
        const auto graph = make_benchmark_graph(p.nodes, p.edges, p.seed);

        ui::TuiApp app;
        ui::ForceLayoutParams layout;
        layout.barnes_hut_theta = 0.5f;  // O(N log N): exact is O(N^2)/iter
        app.set_layout_params(layout);
        app.set_graph(graph);

        // Warmup frame: computes the force layout once; afterwards the
        // layout is cached and each frame is draw + UTF-8 encode only,
        // matching the TUI's steady-state per-tick cost.
        (void)app.render_frame(p.chars_w, p.chars_h);

        uint32_t rendered = 0;
        const auto t0 = Clock::now();
        const auto deadline =
            t0 + std::chrono::seconds(p.time_budget_s);
        while (rendered < p.frames && Clock::now() < deadline) {
            (void)app.render_frame(p.chars_w, p.chars_h);
            ++rendered;
        }
        row.seconds = elapsed_s(t0);

        const double fps =
            static_cast<double>(rendered) / row.seconds;
        const double ms_per_frame =
            row.seconds * 1000.0 / static_cast<double>(rendered);

        char buf[32];
        row.metrics.push_back({"frames", std::to_string(rendered)});
        std::snprintf(buf, sizeof(buf), "%.2f", ms_per_frame);
        row.metrics.push_back({"ms/frame", buf});
        std::snprintf(buf, sizeof(buf), "%.1f", fps);
        row.metrics.push_back({"fps", buf});
        row.metrics.push_back({"60fps-target", fps >= 60.0 ? "met" : "NOT met"});
        row.metrics.push_back(
            {"canvas-px",
             std::to_string(p.chars_w * 2) + "x" + std::to_string(p.chars_h * 4)});
    } catch (const std::exception& e) {
        row.ok = false;
        row.error = e.what();
    }
#else
    (void)p;
    row.ok = false;
    row.error = "skipped: this binary was built without TUI "
                "(APEIRON_BUILD_TUI=OFF)";
#endif

    return {row};
}

} // namespace apeiron::bench
