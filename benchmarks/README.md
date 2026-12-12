# Apeiron benchmarks

Standalone performance harness for the hot loops identified in T1E-07:
HNSW vector search at scale, ingest throughput, Cannistraci-Hebb link
prediction (sequential vs threaded), and Braille rendering. Everything runs
on seeded synthetic data generated in-process — no corpus files needed — and a
full pass finishes in well under 10 minutes.

## Building and running

The benchmark executable is behind a CMake option, off by default:

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DAPEIRON_BUILD_BENCH=ON
cmake --build build -j
./build/bin/aprn_bench          # run from the repo root (see below)
```

Run `aprn_bench` from the repository root so the report lands in
`benchmarks/BENCHMARKS.md`. If the dependency FetchContent sources are already
on disk (e.g. from a prior build of the main worktree), point the overrides
at them instead of downloading; GTest resolves system-wide and needs no
override:

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DAPEIRON_BUILD_BENCH=ON \
  -DFETCHCONTENT_SOURCE_DIR_CONFY=/media/araray/kilgharrah/repos/apeiron/build/_deps/confy-src \
  -DFETCHCONTENT_SOURCE_DIR_FTXUI=/media/araray/kilgharrah/repos/apeiron/build/_deps/ftxui-src \
  -DFETCHCONTENT_SOURCE_DIR_TOMLPLUSPLUS=/media/araray/kilgharrah/repos/apeiron/build/_deps/tomlplusplus-src \
  -DFETCHCONTENT_SOURCE_DIR_CXXOPTS=/media/araray/kilgharrah/repos/apeiron/build/_deps/cxxopts-src
```

That second command is the exact configuration used for the measured numbers
below. The smoke coverage (`tests/test_bench_harness.cpp`) is part of
`apeiron_tests` and runs with the normal test suite — no extra flags.

### CLI

```
aprn_bench [--threads N] [--hnsw-1m] [--filter NAME] [--quick] [--out PATH]
```

| Option | Meaning |
|---|---|
| `--threads N` | Worker threads for the threaded CH scan. Default: auto = `min(16, hardware_concurrency)`. The `APRN_BENCH_THREADS` environment variable is honored when the flag is absent. |
| `--hnsw-1m` | Also run the optional 1M-vector HNSW scenario (see "The 1M scenario" below). |
| `--filter NAME` | Run only scenarios whose name contains `NAME` (`hnsw`, `ingest`, `ch`, `render`). |
| `--quick` | Reduced sizes for a fast smoke pass (seconds total). |
| `--out PATH` | Report output path (default `benchmarks/BENCHMARKS.md`). |

Results are printed as a console table and written to the Markdown report with
a machine/compiler stamp. The exit code is non-zero if any scenario failed.

## What each scenario measures

**hnsw** — index build plus query latency and accuracy at two scales
(N=10K and N=100K, dim=128, L2, M=16, `ef_construction=200`,
`ef_search=50`). Build inserts one vector at a time; then 100 seeded random
queries are timed for mean and p99 latency, and recall@10 is computed
against an exact brute-force scan. Each run gets a fresh temporary arena
(RAII, auto-removed).

**ingest** — the full chunk → embed → entity → HNSW insert → graph-edges
pipeline over ~2000 chunks from 50 synthetic documents, using the stub
embedding provider (no network, seeded). Reports chunks/s, text MB/s, and
graph edges created. The bench sets `hnsw.dim=128` to match the provider —
the index reads `dim` floats per embedding.

**ch-predict** — the Cannistraci-Hebb epitopological scan on a 10K-node /
50K-edge seeded graph (ring backbone plus random edges), run twice: once
sequential (`threads=1`) and once with the threaded scan, reporting
candidates evaluated, proposals emitted, wall time, speedup, and a
`matches-seq` check (see the determinism section below).

**render** — steady-state Braille rendering on a 120×40-cell canvas
(240×160 dots) of a 10K-node force layout, 300 frames after a warmup frame
that computes the layout. Reports ms/frame and fps, and checks the 60 FPS
target.

## Parallel CH predict: design and determinism

`CannistraciHebbConfig::threads` selects the mode: `1` (or any value ≤ 1)
runs the scan exactly as before, sequentially; `0` means auto
(`min(16, hardware_concurrency)`). Graphs under 128 nodes always take the
sequential path.

The threaded scan splits source nodes into blocks of 64 and hands them out via
an atomic work-stealing counter (the calling thread participates). Each worker
records, per source node, the same per-node scan result the sequential code
produces — candidate accounting is identical because the candidate sets are
built fresh per node and the `max_proposals` early exit is checked at the
same points. The merge phase then replays the per-node records in source
order, reproducing the sequential proposal list and the final sort exactly.
Workers use per-thread scratch that replicates `Graph::common_neighbors`'s
visit order bit for bit (the shared scratch in `Graph` is not thread-safe).

Determinism is proven three ways:

- `tests/test_bench_harness.cpp` builds a seeded 5K-node / 15K-edge graph
  and asserts the parallel output is element-wise identical to the
  sequential one — including bitwise-equal `ch_score` floats and equal
  `candidates_evaluated` — in the uncapped case, under `max_proposals=64`
  (early-exit path), and for the `max_proposals=0` edge case.
- The bench's `matches-seq` metric performs the same element-wise comparison
  at 10K/50K on every full run.
- A small graph (<128 nodes) exercises the sequential-path fallback.

No OpenMP, no TBB — plain `std::thread` and one `std::atomic`.

## Single-writer note

The arena is single-writer by design, and the benchmark keeps it that way:
the parallelism added in T1E-07 is confined to the **read-only scan**
inside `CannistraciHebbSystem::predict()`. The insert side
(`predict_and_insert`) runs its parallel predict and then inserts
sequentially; the ingest scenario is fully sequential end to end.
`AutomataRunner` needed no changes: its `run_once` calls
`predict`/`predict_and_insert`, so it picks up the parallel scan through
the config, its own mutex already serializes concurrent scans, and the arena
is never touched from worker threads.

## HNSW recall and `ef_search`

Recall@10 in the table below is measured at the shipped default
`ef_search=50`, which trades accuracy for latency. It is a configuration
knob, not a fixed property — a probe sweeping `ef_search` on the same
seeded datasets measured:

| Dataset | ef=50 | ef=100 | ef=200 | ef=400 |
|---|---|---|---|---|
| 10K, dim=128 | 0.714 | 0.854 | 0.941 | 0.986 |
| 100K, dim=128 | 0.361 | 0.484 | 0.657 | 0.764 |

At 10K a wide beam nearly recovers exact search. At 100K recall improves with
`ef_search` but plateaus lower: the index uses the simple neighbor selection
(truncated sorted list, not the heuristic variant — see the header comment
in `src/core/HNSWIndex.cpp`), which limits graph quality at scale. The
measured table reports the defaults, as shipped.

## The 1M scenario

`--hnsw-1m` runs the HNSW scenario at N=1M. It is excluded from the
measured results below: the 100K build alone takes ~135 s on this machine
and 1M extrapolates to roughly 20–30 minutes of build time, over the
10-minute budget for a full pass.

## Measured results

Full pass, 2026-12-12 — AMD Ryzen 7 3800X (16 hardware threads), GCC 13.4,
Release build, 16 CH workers, total runtime 149 s. Regenerated on every run
in `benchmarks/BENCHMARKS.md`.

| Scenario | Configuration | Time (s) | Metrics |
|---|---|---|---|
| hnsw | N=10K dim=128 (L2, M=16) | 4.126 | build 4.034 s · mean 240.4 µs · p99 359.3 µs · recall@10 0.714 |
| hnsw | N=100K dim=128 (L2, M=16) | 135.879 | build 134.869 s · mean 661.0 µs · p99 837.1 µs · recall@10 0.361 |
| ingest | ~2K chunks, dim=128 (stub provider) | 0.930 | 2050 chunks · 2205 chunks/s · 1.0 MB/s · 10884 graph edges |
| ch-predict | N=10K E=50K, sequential | 0.092 | 1 thread · 486686 candidates · 485104 proposals |
| ch-predict | N=10K E=50K, threaded | 0.027 | 16 threads · same counts · speedup 3.39× · matches-seq yes |
| render | 120×40 cells, N=10K | 3.701 | 300 frames · 12.34 ms/frame · 81.1 fps · 60 FPS target met |
