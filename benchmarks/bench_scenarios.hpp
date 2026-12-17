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
// Scenario set (viz spec §9.3 benchmark table): hnsw, ingest,
// ch-predict, render, layout (exact + Barnes-Hut rows), louvain,
// snapshot (msgpack write/read), ipc (EdgeDelta loopback).
//
// Thread safety: scenarios are single-threaded drivers except where a scenario
// itself exercises a parallel code path (CH threaded mode, the IPC loopback's
// viz-side drain thread). Run scenarios sequentially; each opens its own
// temporary arena.
// ============================================================================

#pragma once

#include "apeiron/core/Graph.hpp"
#include "apeiron/core/GraphSnapshot.hpp"
#include "apeiron/core/HNSWIndex.hpp"
#include "apeiron/core/HyperArena.hpp"
#include "apeiron/ipc/IpcClient.hpp"
#include "apeiron/systems/CannistraciHebb.hpp"
#include "apeiron/systems/Ingest.hpp"
#include "apeiron/systems/Louvain.hpp"
#include "apeiron/ui/ForceLayout.hpp"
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
                                       ///< | layout | louvain | snapshot | ipc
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

/// Frame scenario (spec UX-02): input-to-paint over the complete path, not
/// rasterization alone. Each input is timed from the input to the frame's
/// last byte written: navigation inputs (select the next node: no layout
/// work) and edit inputs (publish a graph with one more edge: the view
/// takes the new graph and lays it out again). Each is split into input or
/// layout (publishing is a pointer swap inside set_graph, which lays out),
/// raster (draw and UTF-8 encode) and write (the frame written to
/// /dev/null, standing in for the terminal).
struct FrameParams {
    uint32_t nodes = 10'000;
    uint32_t edges = 50'000;
    uint32_t chars_w = 120;
    uint32_t chars_h = 40;
    uint32_t navigations = 200;     ///< Navigation inputs (timed)
    uint32_t edits = 5;             ///< Edit inputs (timed; each lays out again)
    uint32_t time_budget_s = 60;    ///< Stop early after this long
    uint64_t seed = 5;
};

[[nodiscard]] std::vector<ScenarioReport> run_frames(const FrameParams& p);

/// Force-layout scenario (§9.3 rows 1-3): ms/iteration on three
/// configurations — exact O(N²) at 1K nodes and Barnes-Hut at 10K/50K.
/// The Barnes-Hut rows drive the EXISTING ForceLayout's core approximation
/// path (ForceLayoutParams::barnes_hut_theta > 0); the standalone
/// ForceLayoutBH engine is sibling wave-11 work. Each row's "path" metric
/// records which engine was measured, so a post-merge rerun on
/// ForceLayoutBH is a comparable row.
struct LayoutParams {
    uint32_t exact_nodes = 1'000;     ///< exact O(N²) row node count
    uint32_t bh_nodes_10k = 10'000;    ///< Barnes-Hut row node counts
    uint32_t bh_nodes_50k = 50'000;
    uint32_t edges_per_node = 5;        ///< undirected edges per node
    uint32_t iterations = 20;          ///< timed iterations per row
    double bh_theta = 0.5;             ///< Barnes-Hut opening angle
    uint64_t seed = 11;
};

/// Louvain community detection (§9.3 row 4): total wall ms, one seeded graph.
struct LouvainParams {
    uint32_t nodes = 10'000;
    uint32_t edges = 50'000;            ///< undirected edges target
    uint64_t seed = 23;
};

/// GraphSnapshot persistence (§9.3 rows 5-6): msgpack write (ms + file
/// size) and read (ms) of one seeded snapshot — a ring graph with
/// per-node label/snippet, mirroring the canonical large-snapshot shape
/// of tests/test_graph_snapshot.cpp.
struct SnapshotParams {
    uint32_t nodes = 10'000;
    uint64_t seed = 31;                 ///< edge weight / sheaf score stream
};

/// IPC delta throughput (§9.3 row 7): framed EdgeDelta messages/sec over
/// an in-process UnixSocketServer <-> IpcClient loopback. The engine
/// side frames + sends N deltas; the viz side drains them through
/// IpcClient::poll (the real §6.4 receive path: framing, decode, apply).
struct IpcParams {
    uint32_t deltas = 50'000;          ///< timed EdgeDelta frames
    uint32_t warmup_deltas = 256;       ///< untimed priming frames
    uint32_t nodes = 256;               ///< viz-side snapshot node count
                                       ///< (raised if too few for distinct
                                       ///< delta pairs)
    uint32_t poll_budget_ms = 5;        ///< viz-side poll() budget
    uint32_t deadline_s = 20;           ///< drain failsafe
    uint64_t seed = 77;
};

// ---- Scenario runners ---------------------------------------------------------
//
// Each returns one row per measured configuration (CH returns the sequential
// row and the threaded row — carrying the speedup; layout returns the
// exact row and the two Barnes-Hut rows).

[[nodiscard]] std::vector<ScenarioReport> run_hnsw(const HnswParams& p);
[[nodiscard]] std::vector<ScenarioReport> run_ingest(const IngestParams& p);
[[nodiscard]] std::vector<ScenarioReport> run_ch_predict(const ChPredictParams& p);
[[nodiscard]] std::vector<ScenarioReport> run_render(const RenderParams& p);
[[nodiscard]] std::vector<ScenarioReport> run_layout(const LayoutParams& p);
[[nodiscard]] std::vector<ScenarioReport> run_louvain(const LouvainParams& p);
[[nodiscard]] std::vector<ScenarioReport> run_snapshot(const SnapshotParams& p);
[[nodiscard]] std::vector<ScenarioReport> run_ipc(const IpcParams& p);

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

/// RAII temporary Unix-socket path (unique name, auto-unlinked). The IPC
/// loopback scenario and its smoke test both bind throwaway sockets.
class TempSocketPath {
public:
    TempSocketPath();
    ~TempSocketPath();

    TempSocketPath(const TempSocketPath&) = delete;
    TempSocketPath& operator=(const TempSocketPath&) = delete;

    [[nodiscard]] const std::string& path() const noexcept {
        return path_;
    }

private:
    std::string path_;
};

} // namespace apeiron::bench
