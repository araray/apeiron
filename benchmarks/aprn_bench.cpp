// benchmarks/aprn_bench.cpp
// ============================================================================
// Apeiron — Benchmark Driver (T1E-07)
// ============================================================================
//
// Standalone measurement executable (CMake option APEIRON_BUILD_BENCH, default
// OFF). Runs every scenario on seeded synthetic data, prints a results
// table and writes benchmarks/BENCHMARKS.md with the measured numbers.
//
// Usage (from the repository root, so BENCHMARKS.md lands in benchmarks/):
//
//   cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DAPEIRON_BUILD_BENCH=ON
//   cmake --build build -j
//   ./build/bin/aprn_bench [--threads N] [--hnsw-1m] [--filter NAME]
//                         [--quick] [--out PATH]
//
// Options:
//   --threads N    worker threads for the threaded CH scan
//                  (default: auto = the process worker limit, see
//                  APRN_WORKERS;
//                  the APRN_BENCH_THREADS environment variable is honored
//                  when the flag is absent)
//   --hnsw-1m      also run the optional 1M-vector HNSW scenario
//   --filter NAME   run only scenarios whose name contains NAME
//                   (one of: hnsw, ingest, ch, render, layout,
//                   louvain, snapshot, ipc)
//   --quick         reduced sizes for a fast smoke pass
//   --out PATH      report output path (default benchmarks/BENCHMARKS.md)
//   --help          this message
//
// No OpenMP, no TBB: the only parallelism exercised is the std::thread
// worker pool inside CannistraciHebbSystem::predict() and the IPC
// loopback's viz-side drain thread.
// ============================================================================

#include "apeiron/core/Workers.hpp"
#include "benchmarks/bench_scenarios.hpp"

#include "apeiron/core/SimdVec.hpp"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <optional>
#include <string>
#include <thread>
#include <vector>

namespace {

using apeiron::bench::ScenarioReport;

/// Quick-pass scenario runners (reduced N, seconds at most).
std::vector<ScenarioReport> hnsw_quick() {
    apeiron::bench::HnswParams p;
    p.n = 2'000;
    p.queries = 20;
    return apeiron::bench::run_hnsw(p);
}

std::vector<ScenarioReport> hnsw_10k() {
    return apeiron::bench::run_hnsw({});  // N=10K, dim=128, defaults
}

std::vector<ScenarioReport> hnsw_100k() {
    apeiron::bench::HnswParams p;
    p.n = 100'000;
    return apeiron::bench::run_hnsw(p);
}

std::vector<ScenarioReport> hnsw_1m() {
    apeiron::bench::HnswParams p;
    p.n = 1'000'000;
    return apeiron::bench::run_hnsw(p);
}

std::vector<ScenarioReport> ingest_quick() {
    apeiron::bench::IngestParams p;
    p.documents = 8;
    p.target_chunks = 300;
    return apeiron::bench::run_ingest(p);
}

std::vector<ScenarioReport> ingest_full() {
    return apeiron::bench::run_ingest({});
}

std::vector<ScenarioReport> ch_quick() {
    apeiron::bench::ChPredictParams p;
    p.nodes = 2'000;
    p.edges = 10'000;
    return apeiron::bench::run_ch_predict(p);
}

std::vector<ScenarioReport> render_quick() {
    apeiron::bench::RenderParams p;
    p.nodes = 2'000;
    p.edges = 10'000;
    p.frames = 50;
    p.time_budget_s = 5;
    return apeiron::bench::run_render(p);
}

std::vector<ScenarioReport> render_full() {
    return apeiron::bench::run_render({});
}

std::vector<ScenarioReport> frame_quick() {
    apeiron::bench::FrameParams p;
    p.nodes = 2'000;
    p.edges = 10'000;
    p.navigations = 50;
    p.edits = 3;
    p.time_budget_s = 20;
    return apeiron::bench::run_frames(p);
}

std::vector<ScenarioReport> frame_full() {
    return apeiron::bench::run_frames({});
}

std::vector<ScenarioReport> layout_quick() {
    apeiron::bench::LayoutParams p;
    p.exact_nodes = 500;
    p.bh_nodes_10k = 1'000;
    p.bh_nodes_50k = 2'000;
    p.iterations = 5;
    return apeiron::bench::run_layout(p);
}

std::vector<ScenarioReport> layout_full() {
    return apeiron::bench::run_layout({});
}

std::vector<ScenarioReport> louvain_quick() {
    apeiron::bench::LouvainParams p;
    p.nodes = 2'000;
    p.edges = 10'000;
    return apeiron::bench::run_louvain(p);
}

std::vector<ScenarioReport> louvain_full() {
    return apeiron::bench::run_louvain({});
}

std::vector<ScenarioReport> snapshot_quick() {
    apeiron::bench::SnapshotParams p;
    p.nodes = 500;
    return apeiron::bench::run_snapshot(p);
}

std::vector<ScenarioReport> snapshot_full() {
    return apeiron::bench::run_snapshot({});
}

std::vector<ScenarioReport> ipc_quick() {
    apeiron::bench::IpcParams p;
    p.deltas = 2'000;
    p.warmup_deltas = 64;
    p.nodes = 32;
    p.deadline_s = 10;
    return apeiron::bench::run_ipc(p);
}

std::vector<ScenarioReport> ipc_full() {
    return apeiron::bench::run_ipc({});
}

/// Render one row of the console table.
void print_row(const ScenarioReport& r) {
    char buf[32];
    std::snprintf(buf, sizeof(buf), "%9.3f s", r.seconds);

    std::cout << "  ";
    std::cout.width(11);
    std::cout << std::left << r.scenario;
    std::cout.width(36);
    std::cout << std::left << r.label;
    std::cout << std::left << buf;
    if (!r.ok) {
        std::cout << "  FAILED: " << r.error << "\n";
        return;
    }
    for (const auto& m : r.metrics) {
        std::cout << "  " << m.name << "=" << m.value;
    }
    std::cout << "\n";
}

/// "2026-12-12 14:03 UTC" style stamp for the report header.
std::string date_stamp() {
    char buf[64];
    const auto now = std::chrono::system_clock::now();
    const auto t = std::chrono::system_clock::to_time_t(now);
    std::strftime(buf, sizeof(buf), "%Y-%m-%d %H:%M UTC", std::gmtime(&t));
    return buf;
}

/// CPU model string from /proc/cpuinfo (Linux), "unknown" otherwise.
std::string cpu_model() {
#if defined(__linux__)
    std::ifstream in("/proc/cpuinfo");
    std::string line;
    while (std::getline(in, line)) {
        if (line.starts_with("model name")) {
            const auto pos = line.find(':');
            if (pos != std::string::npos) {
                auto s = line.substr(pos + 1);
                while (!s.empty() && (s.front() == ' ' || s.front() == '\t')) {
                    s.erase(s.begin());
                }
                return s;
            }
        }
    }
#endif
    return "unknown";
}

std::string compiler_stamp() {
#if defined(__clang__)
    return "Clang " + std::to_string(__clang_major__) + "." +
           std::to_string(__clang_minor__);
#elif defined(__GNUC__)
    return "GCC " + std::to_string(__GNUC__) + "." +
           std::to_string(__GNUC_MINOR__);
#else
    return "unknown";
#endif
}

/// Markdown table row; metrics are joined with "<br>" into one cell.
void write_md_row(std::ofstream& out, const ScenarioReport& r) {
    char buf[32];
    std::snprintf(buf, sizeof(buf), "%.3f", r.seconds);

    out << "| " << r.scenario << " | " << r.label << " | " << buf << " | ";
    if (!r.ok) {
        out << "**FAILED**: " << r.error;
    } else {
        for (std::size_t i = 0; i < r.metrics.size(); ++i) {
            if (i > 0) {
                out << "<br>";
            }
            out << r.metrics[i].name << ": " << r.metrics[i].value;
        }
    }
    out << " |\n";
}

void write_report(const std::filesystem::path& path,
                 const std::vector<ScenarioReport>& rows,
                 double total_s, uint32_t threads_note) {
    std::error_code ec;
    if (path.has_parent_path()) {
        std::filesystem::create_directories(path.parent_path(), ec);
    }

    std::ofstream out(path);
    if (!out) {
        std::cerr << "aprn_bench: cannot write " << path << "\n";
        return;
    }

    out << "# Apeiron benchmarks — measured results\n\n";
    out << "Generated by `aprn_bench` on " << date_stamp() << ".\n\n";
    out << "- Machine: " << cpu_model() << " ("
        << std::to_string(std::thread::hardware_concurrency())
        << " hardware threads)\n";
    out << "- Compiler: " << compiler_stamp() << ", Release build\n";
    out << "- Threaded CH scan: " << std::to_string(threads_note)
        << " workers\n";
    out << "- Total runtime: " << total_s << " s\n\n";
    out << "See `benchmarks/README.md` for what each scenario measures and "
           "how to reproduce these numbers.\n\n";
    out << "| Scenario | Configuration | Time (s) | Metrics |\n";
    out << "|---|---|---|---|\n";
    for (const auto& r : rows) {
        write_md_row(out, r);
    }
    out << "\n";
}

} // namespace

int main(int argc, char* argv[]) {
    std::optional<uint32_t> threads_flag;
    bool with_hnsw_1m = false;
    bool quick = false;
    std::string filter;
    std::filesystem::path out_path = "benchmarks/BENCHMARKS.md";

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        auto next = [&]() -> const char* {
            if (i + 1 >= argc) {
                std::cerr << "aprn_bench: missing value for " << arg << "\n";
                return nullptr;
            }
            return argv[++i];
        };
        if (arg == "--help" || arg == "-h") {
            std::cout
                << "usage: aprn_bench [--threads N] [--hnsw-1m] "
                   "[--filter NAME] [--quick] [--out PATH]\n"
                << "  --filter: hnsw|ingest|ch|render|layout|louvain|"
                   "snapshot|ipc\n";
            return 0;
        } else if (arg == "--threads") {
            const char* v = next();
            if (v == nullptr) {
                return 2;
            }
            threads_flag = static_cast<uint32_t>(std::strtoul(v, nullptr, 10));
        } else if (arg == "--hnsw-1m") {
            with_hnsw_1m = true;
        } else if (arg == "--filter") {
            const char* v = next();
            if (v == nullptr) {
                return 2;
            }
            filter = v;
        } else if (arg == "--quick") {
            quick = true;
        } else if (arg == "--out") {
            const char* v = next();
            if (v == nullptr) {
                return 2;
            }
            out_path = v;
        } else {
            std::cerr << "aprn_bench: unknown argument " << arg
                      << " (see --help)\n";
            return 2;
        }
    }

    if (!threads_flag) {
        if (const char* env = std::getenv("APRN_BENCH_THREADS")) {
            threads_flag =
                static_cast<uint32_t>(std::strtoul(env, nullptr, 10));
        }
    }

    // ARC-02: an automatic thread count is the engine's worker limit.
    // The header states what the scan runs on (the row's `threads`): a
    // background section leaves the foreground lane's helper free.
    const uint32_t threads_note = std::max(
        1u, std::min({threads_flag ? std::min<uint32_t>(16, *threads_flag) : apeiron::core::worker_limit(),
                      apeiron::core::worker_limit() - apeiron::core::foreground_reserve()}));

    using SlotFn = std::vector<ScenarioReport> (*)();
    struct Slot {
        const char* name;        // --filter key
        SlotFn quick_fn;
        SlotFn full_fn;
        bool extra;              // 1M slot: only with --hnsw-1m
    };

    static const Slot slots[] = {
        {"hnsw", hnsw_quick, hnsw_10k, false},
        {"hnsw", hnsw_quick, hnsw_100k, false},
        {"hnsw", hnsw_quick, hnsw_1m, true},
        {"ingest", ingest_quick, ingest_full, false},
        {"ch", ch_quick, nullptr, false},  // full pass wired below
        {"render", render_quick, render_full, false},
        {"frame", frame_quick, frame_full, false},
        {"layout", layout_quick, layout_full, false},
        {"louvain", louvain_quick, louvain_full, false},
        {"snapshot", snapshot_quick, snapshot_full, false},
        {"ipc", ipc_quick, ipc_full, false},
    };

    std::vector<ScenarioReport> rows;
    std::vector<std::string> quick_ran;  // dedupe quick pass by name
    const auto t0 = std::chrono::steady_clock::now();

    std::cout << "aprn_bench — " << (quick ? "quick" : "full")
              << " pass, " << std::to_string(threads_note)
              << " CH workers, SIMD backend: "
              << apeiron::core::simd::active_backend() << "\n\n";
    std::cout << "  SCENARIO    CONFIGURATION                            TIME       "
                 "METRICS\n";
    std::cout << "  -------------------------------------------------------"
                 "----------------------\n";

    for (const auto& slot : slots) {
        if (slot.extra && !with_hnsw_1m) {
            continue;
        }
        if (!filter.empty() &&
            std::string(slot.name).find(filter) == std::string::npos) {
            continue;
        }

        std::vector<ScenarioReport> produced;
        if (quick) {
            // One quick run per scenario name is enough coverage.
            if (std::find(quick_ran.begin(), quick_ran.end(),
                           std::string(slot.name)) != quick_ran.end()) {
                continue;
            }
            quick_ran.emplace_back(slot.name);
            produced = slot.quick_fn();
        } else if (slot.full_fn != nullptr) {
            produced = slot.full_fn();
        } else {
            // CH full pass: sequential vs threaded with the resolved
            // thread count (flag, env, or auto).
            apeiron::bench::ChPredictParams p;
            p.threads = threads_flag.value_or(0);
            produced = apeiron::bench::run_ch_predict(p);
        }

        for (const auto& r : produced) {
            print_row(r);
            rows.push_back(r);
        }
    }

    const double total_s =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - t0)
            .count();

    std::cout << "\n  total: " << total_s << " s\n";
    write_report(out_path, rows, total_s, threads_note);
    std::cout << "  report written to " << out_path.string() << "\n";

    for (const auto& r : rows) {
        if (!r.ok) {
            return 1;
        }
    }
    return 0;
}
