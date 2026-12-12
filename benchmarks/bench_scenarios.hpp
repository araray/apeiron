// benchmarks/bench_scenarios.hpp
// ============================================================================
// Apeiron — Benchmark Scenarios (T1E-07: scale benchmarks & hot loops)
// ============================================================================
//
// Seeded, self-contained scenario runners shared by two frontends:
//
//   - benchmarks/aprn_bench.cpp  — the standalone measurement executable
//     (CMake option APEIRON_BUILD_BENCH, default OFF);
//   - tests/test_bench_harness.cpp — the ctest smoke coverage, which calls
//     the same functions with tiny N so the harness stays green in CI.
//
// Every scenario is deterministic given its params (fixed seeds, seeded
// generators) and returns machine-readable rows. All synthetic data is
// generated in-process; no corpus files are required.
//
// Thread safety: scenarios are single-threaded drivers except where a scenario
// itself exercises a parallel code path (CH threaded mode). Run scenarios
// sequentially; each opens its own temporary arena.
// ============================================================================

#pragma once

#include "apeiron/core/Graph.hpp"
#include "apeiron/core/HNSWIndex.hpp"
#include "apeiron/core/HyperArena.hpp"
#include "apeiron/systems/CannistraciHebb.hpp"
#include "apeiron/systems/Ingest.hpp"
#include "apeiron/ui/TuiApp.hpp"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <string>
#include <string_view>
#include <vector>

namespace apeiron::bench {

// ---- Reports -----------------------------------------------------------------

/// One key/value cell in a scenario report.
struct Metric {
    std::string name;
    std::string value;
};

/// Result of one measured run (one table row).
struct ScenarioReport {
    std::string scenario;             ///< hnsw | ingest | ch-predict | render
    std::string label;                 ///< e.g. "N=10K dim=128"
    double seconds = 0.0;              ///< Wall time of the measured phase.
    std::vector<Metric> metrics;       ///< Ordered key/value cells.
    bool ok = true;                    ///< false on setup/run failure.
    std::string error;                  ///< Detail when ok == false.

    /// Value of the first metric with this name, or nullptr.
    [[nodiscard]] const std::string* find(std::string_view name) const;
};

// ---- Scenario parameters ------------------------------------------------------

/// HNSW scale scenario: build + search + recall vs brute force.
struct HnswParams {
    uint32_t n = 10'000;              ///< Vectors to index
    uint32_t dim = 128;                ///< Embedding dimension
    uint32_t queries = 100;            ///< Random queries timed
    uint16_t M = 16;                   ///< HNSW connections per layer
    uint16_t ef_construction = 200;    ///< Build beam width
    uint16_t ef_search = 50;           ///< Query beam width
    uint64_t seed = 42;                ///< Data/query RNG seed
};

/// Ingest throughput scenario: stub embedding provider, full pipeline.
struct IngestParams {
    uint32_t documents = 50;          ///< Synthetic source documents
    uint32_t target_chunks = 2000;     ///< Chunk count aimed for (~)
    uint32_t dim = 128;                ///< Embedding dimension
    uint64_t seed = 7;                 ///< Text RNG seed
};

/// Cannistraci-Hebb predict scenario: sequential vs threaded scan.
struct ChPredictParams {
    uint32_t nodes = 10'000;
    uint32_t edges = 50'000;            ///< Undirected edges target
    float threshold = 0.05f;           ///< CH proposal threshold
    uint32_t max_proposals = 10'000'000; ///< High cap: measure the full scan
    uint32_t threads = 0;               ///< Threaded mode (0 = auto, cap 16)
    uint64_t seed = 99;
};

/// Braille render scenario: steady-state frames on the TUI canvas.
struct RenderParams {
    uint32_t nodes = 10'000;
    uint32_t edges = 50'000;
    uint32_t chars_w = 120;              ///< Canvas width in Braille cells
    uint32_t chars_h = 40;               ///< Canvas height in Braille cells
    uint32_t frames = 300;               ///< Frames to render (timed)
    uint32_t time_budget_s = 10;         ///< Stop early after this long
    uint64_t seed = 5;
};

// ---- Scenario runners ---------------------------------------------------------
//
// Each returns one row per measured configuration (CH returns the sequential
// row, the threaded row — carrying the speedup — and nothing else).

[[nodiscard]] std::vector<ScenarioReport> run_hnsw(const HnswParams& p);
[[nodiscard]] std::vector<ScenarioReport> run_ingest(const IngestParams& p);
[[nodiscard]] std::vector<ScenarioReport> run_ch_predict(const ChPredictParams& p);
[[nodiscard]] std::vector<ScenarioReport> run_render(const RenderParams& p);

// ---- Shared seeded generators --------------------------------------------------

/// Seeded synthetic graph: ring backbone (connectivity, guaranteed 2-hop
/// candidates) plus random edges until `edges` undirected edges exist.
[[nodiscard]] core::Graph make_benchmark_graph(uint32_t nodes,
                                                uint32_t edges,
                                                uint64_t seed);

/// Seeded synthetic documents sized so the default chunker (512/64/32)
/// produces roughly `target_chunks` chunks across `documents` documents.
[[nodiscard]] std::vector<std::string> make_benchmark_documents(
    uint32_t documents, uint32_t target_chunks, uint64_t seed);

/// RAII temporary arena file (unique name, auto-removed). Benchmarks and
/// tests both run against throwaway arenas.
class TempArenaFile {
public:
    TempArenaFile();
    ~TempArenaFile();

    TempArenaFile(const TempArenaFile&) = delete;
    TempArenaFile& operator=(const TempArenaFile&) = delete;

    [[nodiscard]] const std::filesystem::path& path() const noexcept {
        return path_;
    }

private:
    std::filesystem::path path_;
};

} // namespace apeiron::bench
