// benchmarks/bench_scenarios.cpp
// ============================================================================
// Apeiron — Benchmark Scenarios Implementation (T1E-07)
// ============================================================================

#include "benchmarks/bench_scenarios.hpp"

#include "apeiron/core/Workers.hpp"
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

/// Latency cell in milliseconds.
std::string fmt_ms(double ms) {
    char buf[32];
    std::snprintf(buf, sizeof(buf), "%.2f ms", ms);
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

/// The arena and every companion it may acquire. Names repeat when a pid
/// is reused, so a companion left by an earlier process (a lineage ledger
/// above all, which refuses an append to an arena it does not describe)
/// is removed before use as well as after.
static void remove_arena_files(const std::filesystem::path& path) {
    std::error_code ec;
    std::filesystem::remove(path, ec);
    for (const char* suffix : {".lineage.jsonl", ".lock", ".log", ".assertions.jsonl",
                               ".proposals.jsonl", ".map.jsonl"}) {
        std::filesystem::path c = path;
        c += suffix;
        std::filesystem::remove(c, ec);
    }
}

TempArenaFile::TempArenaFile() {
    auto tmp = std::filesystem::temp_directory_path();
    path_ = tmp / ("aprn_bench_" + std::to_string(::getpid()) + "_" +
                   std::to_string(g_arena_counter.fetch_add(1u)) + ".aprn");
    remove_arena_files(path_);
}

TempArenaFile::~TempArenaFile() { remove_arena_files(path_); }

// ---- TempSocketPath ----------------------------------------------------------

TempSocketPath::TempSocketPath() {
    path_ = std::filesystem::temp_directory_path() /
            ("aprn_bench_" + std::to_string(::getpid()) + "_" +
             std::to_string(g_arena_counter.fetch_add(1u)) + ".sock");
    std::filesystem::remove(path_);
}

TempSocketPath::~TempSocketPath() { std::filesystem::remove(path_); }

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
        // Enough decimals that a small, slow run never prints as zero.
        std::snprintf(buf, sizeof(buf), "%.1f",
                      static_cast<double>(result->chunks_created) / ingest_s);
        row.metrics.push_back({"chunks/s", buf});
        std::snprintf(buf, sizeof(buf), "%.3f",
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
    // Requested: the flag, else the process worker limit (spec ARC-02).
    const uint32_t threads = p.threads != 0 ? std::min<uint32_t>(16, p.threads)
                                            : core::worker_limit();
    // What a background section actually runs on: never above the worker
    // limit, less the helper held for the foreground lane.
    const uint32_t running =
        std::max(1u, std::min(threads, core::worker_limit() - core::foreground_reserve()));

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

    row.metrics.push_back({"threads", std::to_string(running)});
    if (running != threads) row.metrics.push_back({"requested", std::to_string(threads)});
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
        app.set_visible_node_ceiling(0);  // every node drawn: rasterization at full size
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

// ---- Scenario: input-to-paint frames (UX-02) ---------------------------------

namespace {

// The frame scenario that uses these needs the TUI; a TUI-off build keeps
// them unused.

/// Percentile by nearest rank over a copy.
[[maybe_unused]] double percentile_ms(std::vector<double> v, double q) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    const auto rank = static_cast<std::size_t>(std::ceil(q * static_cast<double>(v.size())));
    return v[std::min(v.size(), std::max<std::size_t>(rank, 1)) - 1];
}

[[maybe_unused]] double mean_ms(const std::vector<double>& v) {
    if (v.empty()) return 0.0;
    double s = 0.0;
    for (const double x : v) s += x;
    return s / static_cast<double>(v.size());
}

[[maybe_unused]] std::string plain_ms(double ms) {
    char buf[32];
    std::snprintf(buf, sizeof(buf), "%.2f", ms);
    return buf;
}

}  // namespace

std::vector<ScenarioReport> run_frames(const FrameParams& p) {
    const std::string size = std::to_string(p.chars_w) + "x" + std::to_string(p.chars_h) + " cells, N=" +
                             human_count(p.nodes);
    ScenarioReport nav, edit, cold;
    nav.scenario = edit.scenario = cold.scenario = "frame";
    nav.label = "navigate, " + size;
    edit.label = "edit, " + size;
    cold.label = "relayout, " + size;
#ifdef APEIRON_HAS_TUI
    try {
        auto graph = make_benchmark_graph(p.nodes, p.edges, p.seed);
#ifdef _WIN32
        const std::unique_ptr<std::FILE, int (*)(std::FILE*)> sink(std::fopen("NUL", "wb"), &std::fclose);
#else
        const std::unique_ptr<std::FILE, int (*)(std::FILE*)> sink(std::fopen("/dev/null", "wb"), &std::fclose);
#endif
        if (!sink) throw std::runtime_error("cannot open the null device");
        const auto write_frame = [&](const std::string& frame) {
            std::fwrite(frame.data(), 1, frame.size(), sink.get());
            std::fflush(sink.get());
        };
        const auto ms_since = [](Clock::time_point t) {
            return std::chrono::duration<double, std::milli>(Clock::now() - t).count();
        };

        ui::TuiApp app;
        ui::ForceLayoutParams layout;
        layout.barnes_hut_theta = 0.5f;
        app.set_layout_params(layout);
        app.set_graph(graph);
        write_frame(app.render_frame(p.chars_w, p.chars_h));  // first paint, not timed

        const auto deadline = Clock::now() + std::chrono::seconds(p.time_budget_s);
        // Navigation: the selection moves; nothing is laid out again.
        std::vector<double> total, input, raster, write;
        const auto t_nav = Clock::now();
        for (uint32_t i = 0; i < p.navigations && Clock::now() < deadline; ++i) {
            const auto t0 = Clock::now();
            app.select_node(i % p.nodes);
            const auto t1 = Clock::now();
            const std::string frame = app.render_frame(p.chars_w, p.chars_h);
            const auto t2 = Clock::now();
            write_frame(frame);
            input.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
            raster.push_back(std::chrono::duration<double, std::milli>(t2 - t1).count());
            write.push_back(ms_since(t2));
            total.push_back(ms_since(t0));
        }
        nav.seconds = elapsed_s(t_nav);
        nav.metrics.push_back({"inputs", std::to_string(total.size())});
        nav.metrics.push_back({"p50-ms", plain_ms(percentile_ms(total, 0.50))});
        nav.metrics.push_back({"p95-ms", plain_ms(percentile_ms(total, 0.95))});
        nav.metrics.push_back({"max-ms", plain_ms(percentile_ms(total, 1.0))});
        nav.metrics.push_back({"input-ms", plain_ms(mean_ms(input))});
        nav.metrics.push_back({"raster-ms", plain_ms(mean_ms(raster))});
        nav.metrics.push_back({"write-ms", plain_ms(mean_ms(write))});
        nav.metrics.push_back({"60fps-target",
                               !total.empty() && percentile_ms(total, 0.95) <= 1000.0 / 60.0 ? "met" : "NOT met"});

        // An edit (one more edge) published to the view: warm, the layout
        // relaxing from the current positions (update_graph); and cold, a
        // full layout from scratch (set_graph), for comparison.
        std::mt19937_64 rng(p.seed + 1);
        const auto edits = [&](ScenarioReport& row, bool warm) {
            std::vector<double> etotal, lay, eraster, ewrite;
            const auto t_edit = Clock::now();
            for (uint32_t i = 0; i < p.edits && Clock::now() < deadline; ++i) {
                const uint32_t u = static_cast<uint32_t>(rng() % p.nodes);
                const uint32_t v = (u + 1 + static_cast<uint32_t>(rng() % (p.nodes - 1))) % p.nodes;
                graph.add_edge(u, v);
                // Publishing is a pointer swap; the call lays out before it
                // returns.
                const auto t0 = Clock::now();
                if (warm) app.update_graph(graph);
                else app.set_graph(graph);
                const auto t2 = Clock::now();
                const std::string frame = app.render_frame(p.chars_w, p.chars_h);
                const auto t3 = Clock::now();
                write_frame(frame);
                lay.push_back(std::chrono::duration<double, std::milli>(t2 - t0).count());
                eraster.push_back(std::chrono::duration<double, std::milli>(t3 - t2).count());
                ewrite.push_back(ms_since(t3));
                etotal.push_back(ms_since(t0));
            }
            row.seconds = elapsed_s(t_edit);
            row.metrics.push_back({"inputs", std::to_string(etotal.size())});
            row.metrics.push_back({"p50-ms", plain_ms(percentile_ms(etotal, 0.50))});
            row.metrics.push_back({"p95-ms", plain_ms(percentile_ms(etotal, 0.95))});
            row.metrics.push_back({"max-ms", plain_ms(percentile_ms(etotal, 1.0))});
            row.metrics.push_back({"layout-ms", plain_ms(mean_ms(lay))});
            row.metrics.push_back({"raster-ms", plain_ms(mean_ms(eraster))});
            row.metrics.push_back({"write-ms", plain_ms(mean_ms(ewrite))});
            if (etotal.empty()) throw std::runtime_error("the time budget ran out before any edit");
        };
        edits(edit, true);
        edits(cold, false);
        if (total.empty()) throw std::runtime_error("the time budget ran out before any input");
    } catch (const std::exception& e) {
        nav.ok = edit.ok = cold.ok = false;
        nav.error = edit.error = cold.error = e.what();
    }
#else
    (void)p;
    nav.ok = edit.ok = cold.ok = false;
    nav.error = edit.error = cold.error = "skipped: this binary was built without TUI (APEIRON_BUILD_TUI=OFF)";
#endif
    return {nav, edit, cold};
}

// ---- Scenario: force layout (§9.3 rows 1-3) --------------------------------
//
// One measured row: `iterations` timed ForceLayout steps after a two-step
// warmup on a seeded graph. The cooling schedule spans warmup + timed
// steps, so every timed step does full work. theta 0 selects the exact
// O(N²) repulsion; theta > 0 the Barnes-Hut approximation inside the
// existing ForceLayout (the "path" metric records which one ran — the
// standalone ForceLayoutBH engine is sibling wave-11 work, reconciled
// post-merge by rerunning this row on it).

namespace {

ScenarioReport layout_row(uint32_t nodes, uint32_t edges_per_node,
                          double theta, double target_ms,
                          const LayoutParams& p) {
    ScenarioReport row;
    row.scenario = "layout";
    {
        char tbuf[16];
        std::snprintf(tbuf, sizeof(tbuf), "%.2f", theta);
        row.label = theta > 0.0
                       ? "N=" + human_count(nodes) + " Barnes-Hut theta=" + tbuf
                       : "N=" + human_count(nodes) + " O(N^2) exact";
    }

    const auto graph =
        make_benchmark_graph(nodes, nodes * edges_per_node, p.seed);

    ui::ForceLayoutParams fp;
    fp.barnes_hut_theta = theta;
    fp.iterations = 2 + p.iterations;
    fp.seed = p.seed;

    ui::ForceLayout layout(fp);
    layout.init(graph);
    layout.step();  // warmup: primes allocators and page faults
    layout.step();

    const auto t0 = Clock::now();
    const uint32_t done = layout.step_n(p.iterations);
    row.seconds = elapsed_s(t0);

    const double ms_per_iter =
        row.seconds * 1000.0 / static_cast<double>(std::max(done, 1u));

    char buf[32];
    std::snprintf(buf, sizeof(buf), "%.2f", ms_per_iter);
    row.metrics.push_back({"ms/iter", buf});
    row.metrics.push_back({"iters", std::to_string(done)});
    row.metrics.push_back({"edges",
                           std::to_string(graph.num_edges() / 2)});
    row.metrics.push_back(
        {"path", theta > 0.0 ? "ForceLayout Barnes-Hut (core)"
                              : "ForceLayout exact O(N^2)"});
    row.metrics.push_back({"ms/iter-target",
                           ms_per_iter < target_ms ? "met" : "NOT met"});
    return row;
}

} // namespace

std::vector<ScenarioReport> run_layout(const LayoutParams& p) {
    return {
        layout_row(p.exact_nodes, p.edges_per_node, 0.0, 10.0, p),
        layout_row(p.bh_nodes_10k, p.edges_per_node, p.bh_theta, 20.0, p),
        layout_row(p.bh_nodes_50k, p.edges_per_node, p.bh_theta, 100.0, p),
    };
}

// ---- Scenario: Louvain community detection (§9.3 row 4) -----------------------

std::vector<ScenarioReport> run_louvain(const LouvainParams& p) {
    ScenarioReport row;
    row.scenario = "louvain";
    row.label = "N=" + human_count(p.nodes) + " E=" + human_count(p.edges);

    try {
        const auto graph = make_benchmark_graph(p.nodes, p.edges, p.seed);

        systems::LouvainConfig cfg;
        cfg.seed = p.seed;  // fixed visit order: the run is reproducible

        const auto t0 = Clock::now();
        const auto result = systems::louvain(graph, cfg);
        row.seconds = elapsed_s(t0);

        row.metrics.push_back({"total-ms", fmt_ms(row.seconds * 1000.0)});
        row.metrics.push_back(
            {"communities", std::to_string(result.num_communities)});
        char buf[32];
        std::snprintf(buf, sizeof(buf), "%.4f", result.modularity);
        row.metrics.push_back({"modularity", buf});
        row.metrics.push_back({"levels", std::to_string(result.levels)});
        row.metrics.push_back({"100ms-target",
                               row.seconds * 1000.0 < 100.0 ? "met"
                                                            : "NOT met"});
    } catch (const std::exception& e) {
        row.ok = false;
        row.error = e.what();
    }

    return {row};
}

// ---- Scenario: snapshot msgpack persistence (§9.3 rows 5-6) ------------------

std::vector<ScenarioReport> run_snapshot(const SnapshotParams& p) {
    ScenarioReport row;
    row.scenario = "snapshot";
    row.label = "N=" + human_count(p.nodes) + " msgpack (ring E=N)";

    TempArenaFile file;  // fresh throwaway path, auto-removed

    try {
        // The canonical large-snapshot shape (tests/test_graph_snapshot.cpp's
        // thousand_node_snapshot, scaled): ring backbone, per-node label +
        // snippet, seeded float content, no embedding vectors (the
        // "session without vectors" file shape).
        core::GraphSnapshot snap;
        snap.arena_path = "bench.aprn";
        snap.timestamp = 42;

        std::mt19937_64 rng(p.seed);
        std::uniform_real_distribution<float> unit(0.0f, 1.0f);

        snap.nodes.reserve(p.nodes);
        for (uint32_t i = 0; i < p.nodes; ++i) {
            core::GraphSnapshot::Node node{};
            node.id = i;
            node.community = i / 100u;
            node.sheaf_score = unit(rng);
            node.pos_x = static_cast<float>(i % 160u);
            node.pos_y = static_cast<float>(i / 160u);
            node.degree = 2;
            node.label = "node " + std::to_string(i);
            node.snippet = "content of node " + std::to_string(i);
            snap.nodes.push_back(node);
        }

        snap.edges.reserve(p.nodes);
        for (uint32_t i = 0; i < p.nodes; ++i) {  // ring backbone
            snap.edges.push_back(core::GraphSnapshot::Edge{
                i, (i + 1) % p.nodes, unit(rng), 0.0f, 1.0f,
                static_cast<uint8_t>(i % 5u)});
        }

        const auto t0 = Clock::now();
        snap.write_msgpack(file.path());
        const double write_s = elapsed_s(t0);

        const auto bytes = std::filesystem::file_size(file.path());

        const auto t1 = Clock::now();
        auto back = core::GraphSnapshot::read_msgpack(file.path());
        const double read_s = elapsed_s(t1);

        if (!back.has_value()) {
            row.ok = false;
            row.error = back.error();
            return {row};
        }
        if (back->nodes.size() != snap.nodes.size() ||
            back->edges.size() != snap.edges.size()) {
            row.ok = false;
            row.error = "round-trip lost data: " +
                        std::to_string(back->nodes.size()) + "/" +
                        std::to_string(back->edges.size()) + " of " +
                        std::to_string(snap.nodes.size()) + "/" +
                        std::to_string(snap.edges.size());
            return {row};
        }

        row.seconds = write_s + read_s;
        row.metrics.push_back({"write-ms", fmt_ms(write_s * 1000.0)});
        char buf[32];
        std::snprintf(buf, sizeof(buf), "%.1f",
                      static_cast<double>(bytes) / 1024.0);
        row.metrics.push_back({"size-KB", buf});
        row.metrics.push_back({"read-ms", fmt_ms(read_s * 1000.0)});
        row.metrics.push_back({"nodes", std::to_string(snap.nodes.size())});
        row.metrics.push_back({"edges", std::to_string(snap.edges.size())});
        row.metrics.push_back({"50ms-write-target",
                               write_s * 1000.0 < 50.0 ? "met"
                                                        : "NOT met"});
        row.metrics.push_back(
            {"1MB-size-target",
             bytes < static_cast<std::uintmax_t>(1u << 20) ? "met"
                                                            : "NOT met"});
        row.metrics.push_back({"30ms-read-target",
                               read_s * 1000.0 < 30.0 ? "met" : "NOT met"});
        // Where the bytes go (the writer's own accounting), as KB per part.
        const auto prof = snap.byte_profile();
        const auto kb = [](uint64_t b) {
            char v[32];
            std::snprintf(v, sizeof(v), "%.1f", static_cast<double>(b) / 1024.0);
            return std::string(v);
        };
        row.metrics.push_back({"keys-KB", kb(prof.keys)});
        row.metrics.push_back({"text-KB", kb(prof.text)});
        row.metrics.push_back({"geometry-KB", kb(prof.geometry)});
        row.metrics.push_back({"embeddings-KB", kb(prof.embeddings)});
        row.metrics.push_back({"history-KB", kb(prof.history)});
        row.metrics.push_back({"edges-KB", kb(prof.edges)});
        row.metrics.push_back({"other-KB", kb(prof.node_fields + prof.analysis + prof.header)});
    } catch (const std::exception& e) {
        row.ok = false;
        row.error = e.what();
    }

    return {row};
}

// ---- Scenario: IPC delta throughput (§9.3 row 7) -----------------------------
//
// In-process loopback over the real §6.4 wire: the engine side frames and
// sends N EdgeDelta messages (encode + append + send syscall each, the
// broadcast cost); a drain thread — the viz side — receives them through
// IpcClient::poll, which stitches frames, decodes each payload and
// applies it to a live snapshot. Throughput = timed deltas / wall time
// of the engine-side send loop (first timed send to the last send); the
// clock stops before the drain thread is joined, so the rate is what the
// viewer keeps up with, not an end-to-end apply time.
//
// Distinct-pair scheme: with V nodes and index i < V*(V-1),
// source = i % V, t = i / V, target = (source + 1 + t) % V is injective
// and never a self-loop, so every Add inserts exactly one edge and the
// snapshot's edge count IS the applied-message count.

std::vector<ScenarioReport> run_ipc(const IpcParams& p) {
    ScenarioReport row;
    row.scenario = "ipc";
    row.label = "N=" + human_count(p.deltas) + " EdgeDelta frames, loopback";

    const uint64_t total =
        static_cast<uint64_t>(p.deltas) + p.warmup_deltas;
    uint32_t v = std::max<uint32_t>(p.nodes, 2u);
    while (static_cast<uint64_t>(v) * (v - 1u) < total) {
        ++v;
    }

    TempSocketPath sock;

    try {
        ipc::UnixSocketServer server(sock.path());

        // Viz-side state: V nodes, no edges yet.
        core::GraphSnapshot snap;
        snap.arena_path = "bench.aprn";
        for (uint32_t i = 0; i < v; ++i) {
            snap.nodes.push_back({i, 0, 0.0f, 0.0f, 0.0f, 0u,
                                 "node " + std::to_string(i), "", {}});
        }
        core::EventLog replay;

        std::mt19937_64 rng(p.seed);
        std::uniform_real_distribution<float> unit(0.0f, 1.0f);
        const auto make_delta = [&](uint64_t i) {
            const uint32_t source = static_cast<uint32_t>(i % v);
            const uint32_t target =
                (source + 1u + static_cast<uint32_t>(i / v)) % v;
            ipc::EdgeDelta d;
            d.kind = ipc::EdgeDeltaKind::Add;
            d.source = source;
            d.target = target;
            d.weight = unit(rng);
            d.length = 1.0f;
            d.conductivity = unit(rng);
            d.edge_type = static_cast<uint8_t>(i % 5u);
            return d;
        };

        // Viz-side drain thread. Its verdict (viz_ok / viz_error / snap)
        // is read by main only after the join barrier below.
        std::atomic<bool> viz_ok{true};
        std::string viz_error;
        std::thread viz_thread([&]() {
            ipc::IpcClient client(sock.path());
            if (!client.connect()) {
                viz_error = "viz-side connect failed";
                viz_ok = false;
                return;
            }
            const auto deadline =
                Clock::now() + std::chrono::seconds(p.deadline_s);
            while (snap.edges.size() < total) {
                if (Clock::now() >= deadline) {
                    viz_error = "drain stalled at " +
                                std::to_string(snap.edges.size()) + "/" +
                                std::to_string(total) + " deltas";
                    viz_ok = false;
                    return;
                }
                client.poll(p.poll_budget_ms, snap, replay, {});
                if (!client.is_connected()) {
                    viz_error = "viz-side link dropped mid-drain";
                    viz_ok = false;
                    return;
                }
            }
        });

        bool ok = true;
        std::string error;
        {
            // Joins the drain thread on every path out of this scope,
            // including exception unwinding.
            struct ScopedJoin {
                std::thread& t;
                ~ScopedJoin() {
                    if (t.joinable()) {
                        t.join();
                    }
                }
            } join{viz_thread};

            auto engine = server.accept_connection(2000);
            if (engine == nullptr) {
                ok = false;
                error = "loopback accept timed out";
            }

            // Untimed priming stream.
            for (uint64_t i = 0; ok && i < p.warmup_deltas; ++i) {
                if (!ipc::send_frame(
                        *engine,
                        ipc::encode_edge_delta(make_delta(i)))) {
                    ok = false;
                    error = "engine send failed during warmup";
                }
            }

            // Timed stream: encode + frame + send per delta.
            if (ok) {
                const auto t0 = Clock::now();
                for (uint32_t i = 0; i < p.deltas; ++i) {
                    if (!ipc::send_frame(
                            *engine,
                            ipc::encode_edge_delta(
                                make_delta(p.warmup_deltas + i)))) {
                        ok = false;
                        error =
                            "engine send failed at delta " +
                            std::to_string(i);
                        break;
                    }
                }
                if (ok) {
                    row.seconds = elapsed_s(t0);
                }
            }

            if (!ok) {
                // Drop the held client so the drain thread sees the
                // disconnect and exits now instead of at its deadline.
                server.close_client();
            }
        }

        if (!ok) {
            row.ok = false;
            row.error = error;
        } else if (!viz_ok.load()) {
            row.ok = false;
            row.error = viz_error;
        } else {
            const double mps =
                static_cast<double>(p.deltas) / row.seconds;
            char buf[32];
            std::snprintf(buf, sizeof(buf), "%.0f", mps);
            row.metrics.push_back({"msgs/s", buf});
            row.metrics.push_back(
                {"applied", std::to_string(snap.edges.size())});
            row.metrics.push_back(
                {"path", "UnixSocketServer->IpcClient poll drain"});
            row.metrics.push_back({"10K/s-target",
                                   mps > 10'000.0 ? "met" : "NOT met"});
        }
    } catch (const std::exception& e) {
        row.ok = false;
        row.error = e.what();
    }

    return {row};
}

} // namespace apeiron::bench
