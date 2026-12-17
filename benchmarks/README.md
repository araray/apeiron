# Apeiron benchmarks

[Documentation](../docs/README.md) · [Build guide](../docs/guides/build.md) · [Recorded results](BENCHMARKS.md)

Measure HNSW recall and latency, ingestion throughput, parallel link prediction, Braille rendering, force layout (exact and Barnes-Hut), Louvain community detection, snapshot persistence and IPC delta throughput on generated data. No input corpus is required.

## Building and running

Enable the optional executable from the repository root. Use a separate report path to preserve the published results.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DAPEIRON_BUILD_BENCH=ON
cmake --build build --target aprn_bench --parallel 4
./build/bin/aprn_bench --quick --out build/quick.md
./build/bin/aprn_bench --out build/benchmarks.md
```

See [offline configuration](../docs/guides/build.md#reuse-a-local-dependency-cache) to reuse dependency sources. The [test suite](../tests/test_bench_harness.cpp) exercises small scenarios even when the standalone executable is disabled.

### CLI

```
aprn_bench [--threads N] [--hnsw-1m] [--filter NAME] [--quick] [--out PATH]
```

| Option | Meaning |
|---|---|
| `--threads N` | Worker threads for the threaded CH scan. Default: auto = `min(16, hardware_concurrency)`. The `APRN_BENCH_THREADS` environment variable is honored when the flag is absent. |
| `--hnsw-1m` | Also run the optional 1M-vector HNSW scenario (see "The 1M scenario" below). |
| `--filter NAME` | Run only scenarios whose name contains `NAME` (`hnsw`, `ingest`, `ch`, `render`, `frame`, `layout`, `louvain`, `snapshot`, `ipc`). |
| `--quick` | Reduced sizes for a fast smoke pass. The quick CH scenario chooses its own worker count. Consult the row’s `threads` metric even when the report header shows a requested count. |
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

**render** — steady-state Braille rendering, every node drawn (no visible-node ceiling), on a 120×40-cell canvas
(240×160 dots) of a 10K-node force layout, 300 frames after a warmup frame
that computes the layout. Reports ms/frame and fps, and checks the 60 FPS
target.

**frame** — input-to-paint over the complete path (spec UX-02), which **render** leaves out: each input is timed from the input to the frame's last byte written to a descriptor (`/dev/null`, standing in for the terminal), on the same 10K-node graph and 120×40-cell canvas. Three rows:
- `navigate` — 200 inputs that move the selection; no layout work.
- `edit` — 5 inputs that each add one relation and publish the graph to the view, which relaxes the layout from the shown positions (`TuiApp::update_graph`).
- `relayout` — the same 5 edits laid out from scratch (`set_graph`), for comparison.

Each row reports p50, p95 and maximum milliseconds per input and the mean per stage: input or layout, raster (draw and UTF-8 encode) and write. `navigate` checks p95 against the 60 FPS frame budget. Publishing is a pointer swap; the layout stage holds the rest of an edit's cost.

**layout** — force-directed layout ms/iteration on the §9.3 rows: exact
O(N²) repulsion at 1K nodes (target < 10 ms/iter) and the Barnes-Hut
approximation at 10K and 50K nodes (targets < 20 ms / < 100 ms), 20 timed
iterations per row after a two-step warmup on the seeded ring-plus-random
graph (5 undirected edges per node). The Barnes-Hut rows drive the
ForceLayout's in-class approximation path
(`ForceLayoutParams::barnes_hut_theta = 0.5`). The standalone
ForceLayoutBH engine is merged (wave 11) but no scenario drives it yet;
each row's `path` metric records which engine ran, so a ForceLayoutBH
row would be directly comparable.

**louvain** — the full Louvain method (seeded local-moving order,
aggregation levels until convergence) on the 10K-node / 50K-edge seeded
graph. Reports total ms (target < 100 ms), community count, modularity
and aggregation levels.

**snapshot** — GraphSnapshot msgpack persistence of the canonical
large-snapshot shape (tests/test_graph_snapshot.cpp's builder scaled to
10K nodes: ring backbone, per-node label + snippet, seeded float content,
no embedding vectors). Reports write ms (target < 50 ms), file size
(target < 1 MB) and read ms (target < 30 ms), plus a round-trip
node/edge count check. Note on the size target: the schema-evolution
format stores every node as a msgpack map with 9 string keys (~68 B of
key bytes per node before any content), so a 10K-node snapshot with ring
edges lands around 2 MB — the file-size miss is format overhead, not I/O
cost; a compact array-based encoding is the lever if the target must be
met.

**ipc** — framed EdgeDelta throughput over an in-process
UnixSocketServer ↔ IpcClient loopback (target > 10,000 messages/s): the
engine side encodes + frames + sends 50K deltas; a drain thread receives
them through `IpcClient::poll` — the real §6.4 viz-side path (frame
stitching, msgpack decode, apply into a live snapshot). The stream uses
distinct (source, target) pairs, so the snapshot's edge count is exactly
the applied-message count (warmup plus timed). Throughput = timed
deltas / wall time of the engine-side send loop, from the first timed
send to the last; the drain thread may still be applying when the clock
stops, so the figure is the send rate the viewer keeps up with, not an
end-to-end apply latency.

## Parallel CH predict: design and determinism

`CannistraciHebbConfig::threads` selects the mode: `1` runs the scan
exactly as before, sequentially; `0` (the default) means auto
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
measured results below: the 100K build alone takes ~100 s on this machine
and 1M extrapolates to roughly 20–30 minutes of build time, over the
10-minute budget for a full pass.

## Measured results

Full pass, 2026-12-12 23:34 UTC — AMD Ryzen 7 3800X (16 hardware
threads), GCC 13.4, Release build, 16 CH workers, total runtime 120.6 s.
This table copies the tracked [`BENCHMARKS.md`](BENCHMARKS.md), which
every run regenerates; trust that file when the two differ.

| Scenario | Configuration | Time (s) | Metrics |
|---|---|---|---|
| hnsw | N=10K dim=128 (L2, M=16) | 2.695 | build: 2.591 s · mean: 217.0 µs · p99: 491.8 µs · recall@10: 0.714 |
| hnsw | N=100K dim=128 (L2, M=16) | 100.219 | build: 99.123 s · mean: 520.5 µs · p99: 796.7 µs · recall@10: 0.361 |
| ingest | ~2K chunks, dim=128 (stub provider) | 0.721 | chunks: 2050 · 2844 chunks/s · 1.2 MB/s · 10884 graph edges |
| ch-predict | N=10K E=50K, sequential | 0.112 | threads: 1 · 486686 candidates · 485104 proposals |
| ch-predict | N=10K E=50K, threaded | 0.032 | threads: 16 · same counts · speedup: 3.47x · matches-seq: yes |
| render | 120x40 cells, N=10K | 3.879 | frames: 300 · ms/frame: 12.93 · fps: 77.3 · 60fps-target: met |
| layout | N=1K O(N^2) exact | 0.042 | ms/iter: 2.12 · iters: 20 · edges: 5000 · path: ForceLayout exact O(N^2) · ms/iter-target: met |
| layout | N=10K Barnes-Hut theta=0.50 | 0.873 | ms/iter: 43.63 · iters: 20 · edges: 50000 · path: ForceLayout Barnes-Hut (core) · ms/iter-target: NOT met |
| layout | N=50K Barnes-Hut theta=0.50 | 6.012 | ms/iter: 300.61 · iters: 20 · edges: 250000 · path: ForceLayout Barnes-Hut (core) · ms/iter-target: NOT met |
| louvain | N=10K E=50K | 0.074 | total-ms: 73.77 · communities: 20 · modularity: 0.2621 · levels: 4 · 100ms-target: met |
| snapshot | N=10K msgpack (ring E=N) | 0.013 | write-ms: 3.79 · size-KB: 1698.0 · read-ms: 9.28 · nodes: 10000 · edges: 10000 · 50ms-write-target: met · 1MB-size-target: NOT met · 30ms-read-target: met |
| ipc | N=50K EdgeDelta frames, loopback | 0.539 | msgs/s: 92767 · applied: 50256 · path: UnixSocketServer->IpcClient poll drain · 10K/s-target: met |

§9.3 target verdicts on this machine, measured honestly:

- **Met**: exact layout 1K (2.12 ms/iter vs < 10), Louvain 10K
  (73.8 ms vs < 100), snapshot write/read (3.8 ms / 9.3 ms vs < 50 / < 30),
  IPC delta throughput (93K msgs/s vs > 10K).
- **Not met, existing core path**: the Barnes-Hut rows measured on
  ForceLayout's in-class approximation (43.6 ms/iter at 10K vs < 20;
  301 ms/iter at 50K vs < 100). The phase-8b success criterion —
  "Barnes-Hut layout handles 50k nodes at < 1 second per iteration" —
  IS met with a ~3.3× margin. The standalone ForceLayoutBH engine is
  merged but not yet benchmarked (see the layout note above).
- **Not met, format property**: snapshot file size (1698 KB vs < 1 MB) —
  msgpack map-key overhead per node (see the snapshot note above), not I/O
  cost; write/read timings are comfortably inside their targets.
