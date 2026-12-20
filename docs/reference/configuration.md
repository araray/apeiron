# Configuration reference

[Documentation](../README.md) · [CLI](cli.md) · [Default TOML](../../config/apeiron.toml)

## Resolution order

For commands that load configuration, the CLI starts with built-in defaults, reads one TOML file, then applies `APRN_` environment overrides through confy. Explicit command options take precedence where supported. Named CQL arguments override the corresponding session settings. The CLI disables dotenv loading.

The first candidate wins in this order.

1. Explicit `--config FILE` after the command.
2. `./apeiron.toml`.
3. `./config/apeiron.toml`.

Paths are relative to the process working directory. An explicit `--config` file that does not exist is an error. `info` and `render` do not use these settings.

The file is checked whole before any command runs, by `aprn` and `aprn-viz` alike. Every key in it must be one listed on this page. A misspelled key, a section nothing reads or a retired key stops the command with exit status 1. The error lists each offender, with the closest known key or its replacement, instead of quietly applying the default:

```text
Error: apeiron.toml sets 2 keys no command reads:
  query.snipet_max_len (did you mean query.snippet_max_len?)
  physarum.decay_rate (retired with fixed-pressure Physarum; use physarum.eta)
```

A file that does not parse is refused the same way.

Once the keys are known, their values are checked against the [types and ranges](#value-types-and-ranges) below. A value of another type, outside its range or not finite stops the command with exit status 1. Each such value is listed with what the key takes:

```text
Error: apeiron.toml sets 2 values no command can use:
  arena.entity_capacity = -1: takes an integer from 1 to 1099511627776
  hnsw.selection = "fast": takes one of "diversified", "simple"
```

Unknown keys are reported first, on their own: a misspelled key is the likelier fault. Before this check, a wrong type aborted most commands. Out-of-range values were handled inconsistently:
- a negative capacity wrapped to a huge one;
- `hnsw.M = 65538` became 2 through a 16-bit cast;
- the viewer and the `[ipc]` section quietly used the default.

Each key's environment override is `APRN_` followed by the key in upper case, with its dot as an underscore: `APRN_ARENA_SIZE_MB` for `arena.size_mb`, `APRN_HNSW_M` for `hnsw.M`. It applies whatever the file holds. Before, an override was silently ignored when the file had the key's section but not the key: `APRN_ARENA_SIZE_MB=8` did nothing with a file whose `[arena]` set only `entity_capacity`.

The values are parsed as `true` or `false`, an integer, a float, a JSON list, or else a string. They are checked like the file's, under the name "the APRN_ environment". Other `APRN_` names are not checked, since `APRN_` also names settings of the bindings, such as `APRN_LIB`.

```sh
APRN_PHYSARUM_ITERATIONS=37 ./build/bin/aprn cql 'PATHFIND 0 TO 7'
```

Look for `Iterations: 37`. Adding `iterations=12` to the statement should produce 12. In a shell, scope environment changes to the intended command.

## Value types and ranges

An integer is a TOML integer: `8.0` is a float and is refused where an integer is expected. A number is an integer or a float, and must be finite: `nan` and `inf` are refused. The ranges are what the readers can use:
- a key read as a 32-bit integer stops at 2147483647;
- the HNSW bounds are the index's own;
- arena sizes stay where the file's byte arithmetic cannot overflow;
- a key read as a single-precision float stops at FLT_MAX (about 3.4e38).

0 is allowed where the tables below give it a meaning, such as "none", "off" or "follow vsync".

| Key | Takes |
| --- | --- |
| `arena.size_mb` | integer, 1 to 2^26 (67108864) |
| `arena.entity_capacity` | integer, 1 to 2^40 (1099511627776) |
| `embedding.dimension` | integer, 1 to 2^20 (1048576) |
| `hnsw.M` | integer, 2 to 127 |
| `hnsw.ef_construction` | integer, 2 to 65535 |
| `hnsw.ef_search` | integer, 1 to 65535 |
| `hnsw.max_layers` | integer, 1 to 32 |
| `hnsw.seed` | integer, any |
| `hnsw.selection` | one of `"diversified"`, `"simple"` |
| `physarum.iterations` | integer, 0 to 2147483647 |
| `physarum.eta` | number, above 0 to 1 |
| `automata.ch_threshold` | number, 0 to FLT_MAX |
| `automata.scan_interval_ms` | integer, 1 to 2147483647 |
| `automata.auto_insert` | true or false |
| `community.algorithm` | one of `"louvain"` |
| `community.max_iterations` | integer, 0 to 2147483647 |
| `community.convergence_theta` | number, 0 to FLT_MAX |
| `community.seed` | integer, any |
| `tui.braille_enabled` | true or false |
| `tui.color_mode` | string |
| `tui.refresh_rate_ms` | integer, 1 to 2147483647 |
| `tui.command_history_lines` | integer, 1 to 2147483647 |
| `query.snippet_max_len` | integer, 0 to 2147483647 |
| `query.homology_sample_cap` | integer, 0 to 2147483647 |
| `query.graph_rerank_weight` | number, 0 to FLT_MAX |
| `query.graph_rerank_predicted_bonus` | number, 0 to FLT_MAX |
| `query.deadline_ms` | integer, 0 to INT64_MAX |
| `query.max_rows` | integer, 0 to INT64_MAX |
| `query.max_statement_bytes` | integer, 0 to INT64_MAX |
| `query.max_tokens` | integer, 0 to INT64_MAX |
| `query.max_ast_depth` | integer, 0 to INT64_MAX |
| `query.max_plan_work` | integer, 0 to INT64_MAX |
| `query.max_results` | integer, 0 to INT64_MAX |
| `query.homology_max_edges` | integer, 0 to INT64_MAX |
| `query.homology_max_triangles` | integer, 0 to INT64_MAX |
| `ingest.chunk_size` | integer, 1 to 2147483647 |
| `ingest.chunk_overlap` | integer, 0 to 2147483647 |
| `ingest.min_chunk_len` | integer, 0 to 2147483647 |
| `ingest.embedding_provider` | one of `"stub"`, `"file"`, `"external"` |
| `ingest.embedding_file` | string |
| `ingest.embedding_dim` | integer, 1 to 2^20 (1048576) |
| `ingest.graph_k` | integer, 0 to 2147483647 |
| `ingest.threads` | integer, 1 to 2147483647 |
| `dbscan.auto_epsilon_k` | integer, 1 to 2147483647 |
| `dbscan.auto_epsilon_percentile` | number, 0 to 1 |
| `plugins.directory` | string |
| `plugins.libraries` | list of strings |
| `observability.metrics_path` | string |
| `observability.trace_path` | string |
| `observability.log_max_bytes` | integer, 0 to INT64_MAX |
| `observability.log_retain` | integer, 0 to 1000 |
| `ipc.enabled` | true or false |
| `ipc.socket_path` | string |
| `ipc.max_clients` | integer, 0 to 2147483647 |
| `ipc.buffer_size_kb` | integer, 1 to 2^22 (4194304) |
| `ipc.heartbeat_interval_ms` | integer, 1 to 2147483647 |
| `viz.backend` | one of `"imgui_sdl3"` |
| `viz.window_width` | integer, 1 to 65535 |
| `viz.window_height` | integer, 1 to 65535 |
| `viz.target_fps` | integer, 0 to 2147483647 |
| `viz.theme` | one of `"dark"`, `"light"`, `"solarized"`, `"high-contrast"` |
| `viz.msaa_samples` | integer, 0 to 16 |
| `viz.default_layout` | one of `"fruchterman_reingold"`, `"barnes_hut"` |
| `viz.layout_theta` | number, 0 to FLT_MAX |
| `viz.layout_steps_per_frame` | integer, 1 to 2147483647 |
| `viz.zoom_threshold_overview` | number, above 0 to FLT_MAX |
| `viz.zoom_threshold_labels` | number, above 0 to FLT_MAX |
| `viz.zoom_threshold_detail` | number, above 0 to FLT_MAX |
| `viz.max_visible_nodes` | integer, 0 to 2147483647 |
| `viz.max_visible_edges` | integer, 0 to 2147483647 |
| `viz.edge_width_base` | number, 0 to FLT_MAX |
| `viz.edge_width_physarum_scale` | number, 0 to FLT_MAX |
| `viz.edge_dash_length` | number, above 0 to FLT_MAX |
| `viz.edge_dash_gap` | number, 0 to FLT_MAX |
| `viz.node_radius_base` | number, 0 to FLT_MAX |
| `viz.node_radius_degree_scale` | number, 0 to FLT_MAX |
| `viz.node_border_width` | number, 0 to FLT_MAX |
| `viz.node_border_width_selected` | number, 0 to FLT_MAX |
| `viz.export_format` | string |
| `viz.reduce_motion` | true or false |

## Arena and ingestion

| TOML key | Default | Consumer and behavior |
| --- | --- | --- |
| `arena.size_mb` | 256 | `init` and `ingest`, in MiB. Allow space in every region. |
| `arena.entity_capacity` | 1048576 | Maximum entity slots. Typed arrays reserve for the full capacity. |
| `embedding.dimension` | 128 | Global runtime fallback for ingestion |
| `ingest.embedding_dim` | 128 | Width before CLI options. When this value equals 128 and the global value differs, the global one wins. |
| `ingest.embedding_provider` | `"stub"` | `"stub"`, `"file"` or `"external"` |
| `ingest.embedding_file` | `""` | Matrix path for `file` or shell command for `external`. An empty path selects the stub; a provider outside `"stub"`, `"file"` and `"external"` is refused. |
| `ingest.chunk_size` | 512 | Positive target width in bytes |
| `ingest.chunk_overlap` | 64 | Prefer a value smaller than the shortest typical chunk |
| `ingest.min_chunk_len` | 32 | Shortest chunk a whitespace break may produce. No chunk is ever dropped. |
| `ingest.graph_k` | 10 | Index hits per passage when `ingest` builds the stored graph. Sessions (`cql`, `shell`, `tui`) load the stored edges and use this only to rebuild the graph of an arena without an edge store. |
| `ingest.threads` | 1 | Worker threads for the parallel ingest stages. Values above 1 keep the arena content identical to a sequential run; clamped to the engine's worker limit (see [Workers](#workers)). |

`--dim` applies after the runtime fallback. A file provider takes its dimension from the file header. `APEIRON_EMBED_DIM` is a separate CMake setting for the typed C++ `VectorComponent`. It does not choose an embedding model or resize the blob vectors.

## HNSW

| Key | Default | Use |
| --- | ---: | --- |
| `hnsw.M` | 16 | Upper-layer degree budget. Layer zero reserves twice this. Preserve the uppercase M in TOML. |
| `hnsw.ef_construction` | 200 | Candidate beam during insertion |
| `hnsw.ef_search` | 50 | Stored search beam on creation and call-time override in `aprn query` |
| `hnsw.max_layers` | 6 | Maximum layer count at index creation |
| `hnsw.seed` | 42 | Layer-assignment RNG seed. `0` picks a random seed each run; any nonzero value makes `ingest` graphs reproducible. |
| `hnsw.selection` | `"diversified"` | How a new index chooses neighbors: `"diversified"` (the HNSW heuristic) or `"simple"` (keep the nearest; every index built before this option). The choice is stored in the index, which keeps it when the setting changes later. |

An attached HNSW index uses the persisted header. Rebuild into a fresh arena to change its geometry. CQL uses the attached search settings. Check `aprn info` to see what was saved.

## Analysis and display

| Key | Default | Use |
| --- | ---: | --- |
| `physarum.iterations` | 200 | Cap on conductivity updates in `PATHFIND`; reaching it reports `not_converged` |
| `physarum.eta` | 0.2 | Update step, 0 < eta ≤ 1. The retired `decay_rate` and `adaptation_step` keys are refused in a file; as environment overrides they only warn. |
| `community.max_iterations` | 20 | Louvain passes and level bound |
| `community.convergence_theta` | 1e-7 | Minimum gain for continuing aggregation |
| `community.seed` | 0 | Node visit order seed |
| `automata.ch_threshold` | 0.3 | Background `legacy_cn_v1` score cutoff with `tui --automata` (the CQL `PREDICT` default is 0.1) |
| `automata.scan_interval_ms` | 1000 | Background scan interval in milliseconds |
| `automata.auto_insert` | false | Proposals only (spec EVO-03). `true` is a compatibility setting that inserts proposals in the session graph and warns at start. |
| `query.snippet_max_len` | 120 | `SEARCH` byte budget including ellipsis. Values below 3 skip truncation. |
| `query.homology_sample_cap` | 500 | Maximum automatic sample. A positive explicit `sample` uses its own clamp. |
| `query.graph_rerank_weight` | 0.15 | Bonus strength for index-backed `NEAREST`. Use 0 to disable. |
| `query.graph_rerank_predicted_bonus` | 0.0 | Bonus a predicted (`PREDICT`) link earns in that rerank. Observed links earn 0.5. Set 1.0 only to reproduce results from before this default. |
| `query.deadline_ms` | 0 | Per-statement time limit in milliseconds for `PREDICT`, `PATHFIND`, `HOMOLOGY`, `COMMUNITY`, `MAPPER` and `CONSISTENCY`; 0 means none. A statement past its deadline fails and publishes nothing it did not finish. `HOMOLOGY` keeps its exact H0. Use work limits such as `max_work=` and `iterations=` for reproducible runs, because where a deadline lands depends on the machine. |
| `query.max_rows` | 10000 | Rows a statement may ask for (`k`, `LIMIT`) and return (spec CQL-02). Asking for more is refused with status `limit` before anything runs. A row list that comes back longer is cut to this many with status `partial` and the total in the message; a `SUBGRAPH` or `LAYOUT` over it is refused with status `limit`, because cutting it would leave edges without their nodes. 0 means none |
| `query.max_results` | 1000 | Named results (`AS name`) a CQL 2 session keeps. A submission that would define more is refused with `LIMIT` (exit 5) before it runs. 0 means none |
| `query.homology_max_edges` | 500000 | Most filtration edges a CQL 2 `HOMOLOGY` keeps. When the requested range needs more, `mode=exact` is refused with `LIMIT` and `mode=prefix` stops at the last whole grade that fits. 0 means none |
| `query.homology_max_triangles` | 200000 | Most triangles a CQL 2 `HOMOLOGY` counts for dimension 1; past it `mode=exact` is refused with `LIMIT` and the radius that fits, and `mode=prefix` narrows dimension 1 to it. 0 means none |
| `query.max_statement_bytes` | 65536 | Statement text size; a longer statement is refused with status `limit` before parsing. 0 means none |
| `query.max_tokens` | 100000 | Lexical tokens per statement; refused with status `limit` past it. 0 means none |
| `query.max_ast_depth` | 64 | Deepest parenthesized `WHERE` nesting; deeper is refused with status `limit`. 0, or anything above 128, means 128, in both dialects: the parser recurses once per level, and 128 levels fit a 256 KB thread stack |
| `query.max_plan_work` | 4000000000 | Estimated work a `SELECT`, `MATCH` or `LAYOUT` may plan: rows or arcs scanned, or for `LAYOUT` iterations × (n² exact, n log n Barnes-Hut, plus arcs). Over it the statement is refused with status `limit` at stage `plan` before it runs. 0 means none |
| `tui.command_history_lines` | 4 | Recent history entries, minimum 1. Prompts and responses are separate entries. |
| `tui.refresh_rate_ms` | 16 | Dashboard redraw interval in milliseconds (`tui` and the shell's `:tui`) |

`community.algorithm` defaults to `"louvain"`. Louvain is the only implementation. The CLI reserves `tui.braille_enabled` (true), `tui.color_mode` (`"truecolor"`), `dbscan.auto_epsilon_k` (5) and `dbscan.auto_epsilon_percentile` (0.9). Changing these keys currently has no effect on the CLI. Point-mode DBSCAN exposes its own C++ options.

## Workers

Every parallel section of the engine draws its helper threads from one process-wide budget (spec ARC-02). The sections are link scoring and prediction, the parallel map-reduce under sheaf consistency, and the ingest stages. The limit, the calling thread included, is the smaller of 8 and the process's CPU allowance, and never below 1. The allowance is the CPU affinity mask, bounded by a cgroup v2 `cpu.max` quota when one is set. The `APRN_WORKERS` environment variable (a whole number from 1 to 64) replaces the cap of 8; the allowance still bounds it. It is read once per process.

The calling thread always works. A section that starts while others hold helpers, or inside another one, gets only what is left, at worst none, and then runs on its caller alone; a single request cannot multiply the pool. A `threads` setting (`ingest.threads`, or a prediction's or sheaf check's worker count) asks for at most that many workers, and 0 where accepted asks for the limit. No result depends on the number of workers: sections merge by stable key or in unit order.

With a limit of 3 or more, one helper is a foreground lane for interactive work: a command typed in the TUI, or a command sent by `aprn-viz`. Background work, such as a batch prediction or an ingest, never takes it, so an interactive request beside a long batch still gets a second thread.

Link scoring cuts its sources into blocks by an estimate of the paths each one opens: its wedges for length 2, one hop further for length 3. A hub whose estimate reaches a block's share is a block of its own. A run of light sources therefore never waits behind it on one worker. The blocks are ranges of ascending sources, so the result and a `max_work` cut stay the same for any worker count.

## Plugins

`aprn` loads plug-in modules before command dispatch (spec v1r1 §Plug-in Mechanisms). Both keys default to empty, so nothing loads unless configured. Loaded plugins are announced on stderr with their name, version and kind.

| TOML key | Default | Consumer and behavior |
| --- | --- | --- |
| `plugins.directory` | `""` | Drop-in folder: every `*.so` inside is loaded at startup, sorted by file name for determinism. Drop a new library in and the next run picks it up. |
| `plugins.libraries` | `[]` | Explicit `.so` paths loaded at startup, before the directory scan. Files the scan already loaded, and repeated paths, are skipped. |

```toml
[plugins]
directory = "/opt/apeiron/plugins"      # drop-in folder
libraries = ["/opt/apeiron/special.so"]
```

`APRN_PLUGINS_DIRECTORY` overrides the folder key through the environment; the array key is TOML-only, since the environment layer has no list syntax. A malformed `[plugins]` value is reported and skipped — it does not abort the command.

Plugins register component columns through the runtime `ComponentRegistry`. When no arena is open yet at autoload time, the registration is deferred and replayed once a registry is bound. Loading Python modules as plugins is planned follow-up work; the C++ contract and in-tree examples are documented in the [C++ reference](cpp.md#plugin-architecture).

## Observability

| TOML key | Default | Consumer and behavior |
| --- | --- | --- |
| `observability.metrics_path` | `""` | When set, `aprn` appends its operational signals to this file as JSON Lines when it exits. Empty means off |
| `observability.trace_path` | `""` | When set, each finished trace span is appended to this file as a JSON line. Empty means off |
| `observability.log_max_bytes` | `10485760` | Both files rotate before a write would take them past this size. `0` means never rotate |
| `observability.log_retain` | `3` | Number of rotated files kept: `path.1`, the newest, up to `path.N`. With `0` the old content is dropped |

Each line is one series, tagged with the process's 8-digit hexadecimal run id:

```json
{"run":"3f9c01a2","metric":"aprn_query_seconds","kind":"histogram","labels":{"operation":"stats","mode":"cql1","status":"ok"},"count":1,"sum":0.000412,"buckets":[[0.001,1],[0.005,1],…,[null,1]]}
```

A histogram's buckets are cumulative counts at each upper bound in seconds; the last, `null`, is +∞. A counter's `value` is its total and a gauge's `value` its last setting.

The signals recorded now:

- `aprn_query_seconds`, a histogram by `operation`, `mode` (`cql1` or `cql2`) and `status`, timing every executed statement. A statement refused while parsing is not timed.
- `aprn_proposal_decisions_total`, a counter by `reason`, counting every review decision. The reason is the state it reached, `duplicate` for a repeated operation, `stale` for a revision mismatch, or `refused`.
- `aprn_flow_failures_total`, a counter by `reason`: a flow that did not settle (`not_converged`, `numerical_failure`, `route_disconnected` or `stopped`).
- `aprn_topology_stops_total`, a counter by `reason` and `mode` (`h0` or `h1`): a persistence report short of complete.

- `aprn_candidates_total`, a counter by `stage` and `disposition`, tracing where each `SEARCH` candidate goes:
  - in the `dense` stage, what the index `retrieved`, split into `kept`, `deleted`, `masked` (hidden on this branch), `duplicate` and `over_limit`;
  - in the `lexical` stage, what BM25 `retrieved`;
  - in the `result` stage, what was `returned` and what `k` `cut`.
- `aprn_pinned_bytes`, a gauge by `owner` (`pinned_view`): the estimated bytes of pinned read views still alive, including old ones a slow consumer still holds.
- `aprn_projection_build_seconds`, a histogram by `recipe`:
  - link-scoring projections `evidence` or `all_relations` (with `_excluding` when passages or relations are excluded);
  - the legacy engine's `legacy_evidence` or `legacy_all_relations`;
  - a session's k-NN graph, as `knn_load` from a valid sidecar or `knn_derive` from the index. Their ratio shows whether the sidecar is saving work.
- `aprn_publish_total`, a counter by `outcome` for every collection publication:
  - `confirmed`;
  - `uncertain`, when the commit may not have reached the disk;
  - `no_change`, when the operation was already published;
  - `rejected`.

Label values are short identifiers: letters, digits, `_`, `-` and `.`, at most 40 characters, with at least one letter. A record whose labels break this rule, or that names a signal or label outside the catalogue, is dropped. So no individual row, node, query or path can become a label. Lines are only appended, so one file can collect several runs.

```sh
APRN_OBSERVABILITY_METRICS_PATH=metrics.jsonl ./build/bin/aprn cql -f notes.aprn STATS
```

### Trace spans

A trace is a tree of spans, one JSON line per span as it ends, carrying the same run id:

```json
{"run":"3f9c01a2","span":7,"parent":3,"stage":"index_search","seconds":0.000183,"status":"ok","counters":{"candidates":12}}
```

- `parent` is the span open on the same thread when this one began, or `null` for a root.
- A child ends, and is written, before its parent.
- `profile` appears when the program sets a profile version.

The stages:

- an ingest run, `ingest`, is the root of `extraction` (chunking, with the chunk count), `embedding` and `graph_build` (index and neighbour graph);
- opening an arena session, `open`, is the root of:
  - `mapping` (the file's bytes);
  - `validation` for edge-store verification (`withheld` when it fails) and for hashing the file into the projection sidecar key, often most of a sidecar open;
  - `graph_build`, the sidecar load, whose status is the cache state (`hit`, `missing`, `stale` or `invalid`).

  A read-only session derives a missing k-NN graph later, under the first statement that needs it, as a `graph_build` span with its row count;
- a query statement, `statement`, follows the dialect 2 script's `validation` and holds the steps it ran:
  - `index_search` (dense or lexical, with the candidate count);
  - `filtering` (retrieved, masked, kept);
  - `fusion` for hybrid search;
  - `formatting` of the rows;
  - `scoring` with its projection `graph_build`, for link scoring;
  - `publication` of a collection revision, with its outcome as status.

A span carries only a duration, counters and identifiers. Counter names and status follow the label rule above. Passage text, queries, provider command arguments and file paths never appear.

```sh
APRN_OBSERVABILITY_TRACE_PATH=trace.jsonl ./build/bin/aprn ingest notes.txt -o notes.aprn
```

## IPC

The engine side of the viewer's [live view](cli.md#live-view-over-ipc). Only `aprn tui -f PATH` reads this section and starts the listener; `aprn-viz` never reads it and takes the socket path from `--connect`.

| TOML key | Default | Consumer and behavior |
| --- | --- | --- |
| `ipc.enabled` | false | Start the listener when an arena is open |
| `ipc.socket_path` | `"/tmp/aprn-{pid}.sock"` (`"\\.\pipe\aprn-{pid}"` on Windows) | Socket path; `{pid}` expands to the engine's process id |
| `ipc.max_clients` | 4 | Viewers served at once |
| `ipc.buffer_size_kb` | 1024 | Per-frame payload ceiling, in KiB. A larger snapshot goes out without node embeddings; if that still does not fit, the viewer is dropped with a stderr line naming the sizes |
| `ipc.heartbeat_interval_ms` | 5000 | Keep-alive cadence, in milliseconds |

## Viewer

`aprn-viz` reads a `[viz]` section from its own `--config` file or the same two discovery paths. Its keys and defaults are listed in the [viewer configuration](cli.md#configuration).

## Compare graph density

The graph is built once, at ingestion, and stored in the arena; every later session loads it, so changing `graph_k` for a `cql` run does not change an ingested file. With the [walkthrough variables](../../USAGE.md) still set, build a second arena with a wider search and compare.

```sh
"$aprn" ingest docs/examples/fieldnotes.jsonl -o "$work/k8.aprn" --config "$cfg" --embed-cmd "$embed" --graph-k 8
"$aprn" cql -f "$arena" --config "$cfg" STATS
"$aprn" cql -f "$work/k8.aprn" --config "$cfg" STATS
```

On the sample run this changed the number of undirected edges from 22 to 48. Raising the width can add incoming links as well as outgoing ones.
