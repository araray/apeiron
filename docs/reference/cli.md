# aprn command reference

[Documentation](../README.md) · [Configuration](configuration.md) · [CQL grammar](../CQL_USAGE.md#grammar-ebnf) · [Examples](../../USAGE.md)

Use `./build/bin/aprn` from the project root or put `build/bin` on `PATH`. Run `aprn --version` (`-v`) or `aprn --help` (`-h`) to identify the executable. Place the command first. Put `--config FILE` after the command and its required positional arguments.

| Command | Arena access | What you get |
| --- | --- | --- |
| `init PATH` | Write | Empty arena, with an attempt to register the topology column |
| `ingest FILE\|DIR\|-` | Write | Chunk counts, text, vectors, HNSW, persisted edges |
| `index PATH MATRIX` | Write | Allocated entities and an index over binary rows |
| `info PATH` | Read | Header, capacities and persisted index statistics |
| `cite PATH ENTITY...` | Read | Source stream, byte range and passage key per entity |
| `resize PATH SIZE_MIB` | Write | Grown, or safely refused, blob heap in place |
| `compact SRC DST` | Writes DST only | A new dense arena and an old-to-new map; SRC unchanged |
| `verify FILE` | Read | A format 2 snapshot verified, lazily or in full |
| `migrate OLD --out NEW` | Writes NEW only | A format 2 file compared row by row with OLD; OLD unchanged; `--strict` refuses a source with curation format 2 omits |
| `collection SUB DIR` | Writes DIR (`init`, `publish`, `branch`, `gc`) | A local collection of format 2 generations |
| `query PATH MATRIX` | Read | IDs and distances per query row; `--json` for NDJSON |
| `recall PATH` | Read | Index recall@k against exact search, per beam |
| `graph info PATH` / `graph build PATH` | Read / Write | The stored graph's source and counts; a derived k-NN graph committed on request; named disposable projections built and listed |
| `doctor [PATH]` | Read | Build, host IPC permission, effective configuration with sources, and arena facts |
| `cql -f PATH STATEMENT` | Read; write with `--write` | One formatted result; `--json` for machine output |
| `shell [-f PATH]` | Read; write with `--write` | A persistent CQL loop; `:tui`, `:render`, `:stats`, `:history` escapes |
| `mcp -f PATH` | Read | A Model Context Protocol server on stdio: six read-only evidence tools on a scope the host binds |
| `shadow -f PATH --tasks F --out F` | Read | Recorded tasks through the retrieval arms C–H, records to a new file |
| `bundle -f PATH --experiment F --out DIR` | Read | A review bundle of a saved experiment (witnesses, recipe, shared text); `--verify DIR` checks one |
| `ask PATH QUESTION` | Read | One natural-language answer through the Python NL agent |
| `tui -f PATH` | Read; write with `--write` | A long-lived interactive graph; the engine side of the [live view](#live-view-over-ipc) |
| `export PATH` | Read | The session graph as CSV or JSON, stdout by default |
| `render PATH` | Read | Braille graph on standard output |
| `analyze FILE` | Data file only | Schema summary and a mapping TOML for structured ingestion |
| `link PATH A B` | Write | A persisted manual edge between two entities, recorded as an assertion |
| `unlink PATH A B` | Write | One relation (or all, or one assertion) between two entities removed |
| `relations PATH A B` | Read | The relations on a pair and the assertions behind each |
| `propose PATH` | Proposals companion only | An immutable proposal set scored from the committed evidence; no relation changes |
| `proposals PATH` | Read; `--check --apply` suspends | Proposal sets and their states; one proposal's history; roots check; the inferred overlay |
| `review PATH ID --to STATE` | Proposals companion only | One review decision appended, with revision, reason and evidence |
| `delete PATH ID` | Write | An entity removed and the store rewritten |
| `tag PATH ID [TAG...]` | Write (set) / Read (list) | The entity's whole tag list replaced, or listed |
| `note PATH ID [TEXT...]` | Write (append) / Read (list) | A note appended, or all notes listed |
| `edit-meta PATH ID JSON` | Write | The entity's metadata JSON replaced |
| `pipeline STEPS.toml` | Write | A declarative ingest → index → edges → analyze → export chain over one arena |
| `aprn-viz [SNAPSHOT]` | Snapshot only | The SDL3 + Dear ImGui graph window — a separate binary, see [`aprn-viz`](#aprn-viz) |

Use a fresh path for a new build. Writers can open existing files. Ingesting into an occupied arena merges with what is already there — vectors repacked, texts and graph rebuilt around the earlier runs — and is refused, before anything is written, only when earlier deletions have left the live entity ids non-contiguous. Read [rebuild and recovery](../guides/operations.md#rebuild-and-recovery) first.

## init

```text
aprn init PATH [--config FILE]
```

Uses `arena.size_mb` and `arena.entity_capacity`. A warning about `TopologyComponent` means its dense column did not fit or could not register. The command can still finish. Verify with `info`. Use this before `index`. Direct `ingest` can create its own arena.

## ingest

```text
aprn ingest FILE|DIR|- [-o PATH] [--dim N] [--mapping FILE] [--text-col NAME]
                       [--ext LIST] [--dry-run] [--partial] [--resume]
                       [--checkpoint-every N] [--chunk-size N]
                       [--chunk-overlap N] [--graph-k N]
                       [--embeddings MATRIX | --embed-cmd COMMAND]
                       [--emodel NAME] [--hnsw-params K=V,...]
                       [--threads N] [--config FILE]
```

| Option | Default | Effect |
| --- | --- | --- |
| `-o`, `--output` | `output.aprn` | Destination in the working directory unless a path is given |
| `--dim` | 128 | Runtime width of the stub or external vector |
| `--mapping` | unset | Column mapping emitted by `analyze` for structured fields |
| `--text-col` | mapping, else `"text"` | Text column override (flag beats mapping beats default) |
| `--ext` | unset | Comma-separated extension filter for directory ingestion |
| `--dry-run` | off | Validate and summarize without writing |
| `--partial` | off | Ingest the rows that can be read and record the rest. By default a JSONL line that is not a record with a text field, or a CSV row whose mapped metadata cell is not valid UTF-8, fails the whole ingest before anything is written, naming the line. With `--partial` such rows are skipped, a warning names the first, and the lineage run is marked `"partial": true` with one `rejection` line per row (source, `line N`, stage, reason). Refused with `--embeddings`, whose rows would shift onto the wrong text |
| `--resume` | off | Continue an interrupted or repeated ingest into an existing arena. The [lineage ledger](../guides/ingestion.md#trace-passages-to-their-sources) is the checkpoint: sources whose revision (text, canonical metadata and any supplied vector) a compatible earlier run recorded are skipped, once per recorded occurrence, and the rest are ingested. A changed chunker or representation profile is refused, and so is a ledger that is not the arena's own (missing, copied or edited: its digest differs from the one the arena bound); `--accept-unknown-lineage` then ingests every source as new. When every source is already recorded, the run prints which runs hold them and writes nothing. An unfinished write on the arena is rolled back first, with a note. Refused with `--embeddings`, whose rows would shift |
| `--checkpoint-every` | off | Publish the run in batches of N sources, in input order, each recorded as its own run in the lineage ledger. The first batch takes the usual route (a staged copy of an existing arena, or the new file). Each later batch is ingested in place under the arena's [write journal](../design/storage.md#write-journal). A failure or Ctrl-C rolls back only the batch in progress and names how many sources are published; the same command with `--resume` continues after them. The finished arena holds the same rows in the same order as one run. Refused with `--embeddings`, whose rows would restart at each batch |
| `--accept-unknown-lineage` | off | Extend a populated arena whose `.lineage.jsonl` is missing, records no run, or does not match the ledger the arena bound at its last recorded run. Without it such an extension is refused, because the stored vectors' encoder is unknown. The run records its profile, and later runs are checked against it |
| `--chunk-size` | 512 | Target bytes per chunk |
| `--chunk-overlap` | 64 | Reuse bytes from the preceding chunk |
| `--graph-k` | 10 | HNSW hits requested per node when constructing the ingestion graph |
| `--embeddings` | unset | Consume one float32 matrix row per chunk, using the file's width |
| `--embed-cmd` | unset | Run a shell command to embed each chunk, optionally in server mode |
| `--threads` | 1 | Worker threads for the parallel ingest stages (see below) |
| `--emodel` | unset | Declare the embedding model. It is recorded in the run's representation profile (see below) and in the arena's provenance log |
| `--hnsw-params` | unset | Comma-separated HNSW overrides: `M`, `ef`/`efc`/`ef_construction`, `efs`/`ef_search`, `layers`/`max_layers`, `seed` |

The input is a file, a directory, or `-` for standard input. A file is read by its extension through the [readers](../guides/ingestion.md#choose-an-input-reader). A directory is walked recursively, skipping hidden entries; every file with a known ingest extension is taken, or only those matching `--ext`. Standard input is read as JSONL records when the first non-blank line starts with `{`, otherwise as one plain-text document.

`ingest.min_chunk_len` is a TOML setting. This version has no working `--min-chunk-len` switch. Choose one provider. The last provider flag wins. See [readers and protocols](../guides/ingestion.md) for formats, ordering and model selection.

`--emodel NAME` and `--hnsw-params K=V,...` accept both the `--flag value` and `--flag=value` forms. `--emodel` appends one JSONL record to the [provenance log](../guides/operations.md#curation-and-the-provenance-log) beside the arena — `{"op":"emodel","entity":0,"args":{"model":...,"dim":N,"provider":...},"timestamp":...}` — marking the arena-level model choice. The same name is the declared model of the run's representation profile (spec ING-04). An arena that already holds entities is extended only under a compatible profile: same dimension, metric and known normalization, and the same declared model, or the same embedding provider when either run declares none. Otherwise the ingest is refused before anything is written, naming the difference. Equal widths are not enough: a stub run followed by an `--embed-cmd` run of the same `--dim` is refused. Declaring the same `--emodel` on both runs lets a changed command line, or `LOAD` through another route, extend the arena. `--hnsw-params` overrides the `[hnsw]` configuration with validated keys; an unknown key or a negative value aborts before anything is written. Construction-time parameters (`M`, `ef_construction`, `max_layers`, `seed`) take effect when this run creates a fresh index; `ef_search` adjusts the persisted runtime knob either way.

A successful run writes the built graph's edges to the persisted [edge store](../design/storage.md#edge-store) and reports the record count under `Edges persisted`, with the arcs they stand for: a symmetric relation is one record for two arcs. Reopening such an arena loads the edges directly instead of rebuilding the graph from HNSW.

Ctrl-C asks the run to stop. A second Ctrl-C ends the process. The stop is checked after chunking and before each embedding, and the run stops before it publishes anything. Into an existing arena, a stop after that point waits for the run to finish, because the run extends the arena's index in place. A stopped run into an existing arena leaves it unchanged. A run that created its output file also stops during the index build and deletes the incomplete file. Either way the exit status is 130.

### Parallel ingestion

`--threads N` (or `ingest.threads` in TOML) parallelizes the CPU-heavy ingestion stages — chunking, embedding and the HNSW searches that build the kNN graph — across N worker threads with per-thread buffers, while every arena write (blob appends, entity allocation, HNSW insertion, graph edges) stays on one serialized merge thread. A parallel run therefore writes the same arena content as a `--threads 1` run of the same input; between any two separately created arenas only the superblock creation timestamp and its checksum differ. Providers that spawn external processes (`--embed-cmd`) or read a matrix file (`--embeddings`) are not parallelized and keep every embed call serialized. N is clamped to hardware concurrency, 16 at most.

### Structured fields

With `--mapping`, JSONL/JSON records and CSV rows can carry a pre-computed vector column and metadata alongside the text. The mapping file is the contract `analyze` emits:

```sh
./build/bin/aprn analyze docs.jsonl -o mapping.toml
./build/bin/aprn ingest docs.jsonl -o knowledge.aprn --mapping mapping.toml
```

A mapping file is honored exactly: the named columns are used and nothing else. Absent keys and a missing `[mapping]` section are tolerated; an unreadable file, a TOML syntax error, a wrong-typed value, or a mapped column missing from a CSV header is an error. Vector cells are validated against each other, against the provider or `--dim`, and against the dimension recorded in an existing output arena — a conflict aborts with exit status 1 before anything is written. Metadata columns persist as one compact JSON blob per document, shared by that document's chunks and readable through the `MetadataRef` component. Without `--mapping`, auto conventions apply: text column `"text"`, a field literally named `"embedding"` in JSON/JSONL, and every other top-level scalar as metadata; CSV auto-detects a float-array column from the first data row. Chunks without a structured vector fall back to the provider.

### Dry run

`--dry-run` validates the mapping, input parsing and dimension consistency against `--dim` and an existing output arena, opened read-only for the check, then prints a summary without writing a byte. A dimension mismatch is rejected before any write in dry runs and real runs alike. A dry run against a nonexistent output reports `would create` and never creates the file.

## info

```text
aprn info PATH
```

Check the file version, entity and component counts, allocated region sizes, blob usage, vector base and dimension. For an index, inspect node occupancy, highest layer, `M`, `M0`, search widths and metric. `HNSW index: none` is normal immediately after `init`. The file version is distinct from the executable version. `--config FILE` may come before or after the path; any other extra argument is refused (exit 1).

Two further sections summarize the persisted layout. `Component registry` lists every registered component column by name, element size and element count (`empty` when nothing is registered). `Edge store` reports the persisted [edge store](../design/storage.md#edge-store) record count and its byte usage, or `none` for arenas written before the store existed.

`Profile` shows the representation profile of the last ingest run, taken from the [lineage companion](../guides/ingestion.md#trace-passages-to-their-sources):
- the producer, the declared model, the dimension, the metric, the normalization and the profile id;
- `fixture: yes` when the deterministic stub encoder produced the vectors, so their rankings carry no meaning.

Runs recorded before profiles existed show only the producer and the dimension. Without the companion, `Profile` reads `unknown`.

## cite

```text
aprn cite PATH ENTITY... [--json] [--check-source]
```

Resolve each entity's citation from the [lineage companion](../guides/ingestion.md#trace-passages-to-their-sources): source label and format, stream digest and length, byte range, chunk index and passage key. The status is `verified` (the arena text matches the recorded digest), `stale` (it does not) or `unknown` (no lineage). `--check-source` re-reads plain-text sources and adds `matches`, `changed` or `missing`. A Markdown, HTML or PDF source is re-extracted with the reader the ingest used, so a markup-only edit that extracts to the same text still `matches`. A row of a CSV, JSONL or JSON file is checked against the one input record it came from: the lineage records the record's key (`line 7` for JSONL and CSV, counting the header as line 1, `element 2` for a JSON array, `record` for a single JSON object) and a digest of its bytes. A CSV record includes the header line, so renaming a column changes every row; a JSON element is compared in canonical form, so re-indenting the file still `matches`. Inserting or removing lines above a JSONL or CSV row moves its key, and the row then reads as `changed`. A PDF stays `unchecked` where `pdftotext` is unavailable, and so do rows cited from a ledger written before record keys. `--json` prints one object per entity. Exit status: 0 when every citation is verified, 2 when any is not, 1 on errors.

## index and query

```text
aprn index PATH MATRIX [--config FILE]
aprn query PATH MATRIX [-k N | --k N] [--exact] [--json] [--config FILE]
aprn recall PATH [-k N] [--ef A,B,...] [--samples N] [--seed S] [--target R [--write]] [--json]
aprn graph-quality PATH [-k N] [--samples N] [--seed S] [--json]
                   [--graph-k N] [--top N] [--compare-max N]
```

Both expect an existing arena and the [binary matrix format](../guides/ingestion.md#binary-matrices). `index` allocates one entity per row, appends contiguous vector bytes and publishes a new canonical base and dimension. It creates no text. Compare the reported inserted count with the input row count. Allocation and capacity warnings can accompany partial success.

`query` accepts multiple rows. Each list contains up to `k` results (default 10) in ascending distance order, with **entity IDs**. The CLI uses the matrix width to address vector bytes. Verify it matches `info` before querying. The beam is `hnsw.ef_search` for this invocation, but never below the width stored with the index (see `recall --write`). No session graph is constructed. `--exact` scores every live entry instead of walking the index: the reference that recall is measured against. Equal distances rank by entity ID in both modes, so repeated queries return the same order.

With `--json`, the index preamble is suppressed and each query row prints one compact JSON object on standard output (NDJSON when the matrix holds several rows), using the same `columns`/`rows`/`message` schema as [`cql --json`](#cql). Rows carry **entity IDs** and distances.

`recall` measures the stored index against exact search. Queries are `--samples` live entities (default 200; 0 means all) drawn with `--seed` (default 1). Each query excludes itself on both sides, so a duplicate still counts as a neighbor. For each beam in `--ef` (default 16,32,64,128) it prints recall@k, the worst query's recall, how many queries fell below 0.90, distance evaluations per query and underfilled queries. These are reproducible. Wall-clock latency is printed separately because it depends on the host. A missed neighbor is shown as a witness: the query, the lost entity, its exact rank and distance. The report also names the index's neighbor selection, how many nodes are reachable at layer zero from the entry point, and whether the link lists are sound: within their caps, no self links, no repeated or missing targets. Latency is reported as mean, p50, p95 and p99. `--target R` chooses an operating point: the smallest measured beam whose mean recall@k reaches R. When none does, the report says so and gives the best measured recall, rather than taking the widest beam as good enough. `--write` (with `--target`) stores the chosen beam as the index's search width, which sessions use when a query names none and which `query` treats as its minimum; when no beam reached R nothing is written and the exit code is 2. The sample is the arena's own vectors: confirm the choice on queries like your own. `--json` prints the same report as one object, with `target`, `recommended_ef` (null when none qualified), `best_recall` and `written` when `--target` is given.

`graph-quality` measures the arena's graph rather than its index. The structural part reads the visible view:

- nodes, arcs and logical edges (a symmetric pair counts once, a one-sided arc once) and suppressed relations;
- density 2m / [n(n−1)] over logical edges, printed as null with a reason below two nodes;
- connected components and the largest one;
- the isolate fraction (no arcs in or out);
- degree quantiles, and the share of arcs held by the top 1% of nodes;
- edge-length quantiles, and component-size quantiles;
- the duplicate fraction: rows with a zero-length visible arc to another row, and the count of zero-length edges;
- the proposal share: logical edges whose visible relation is a proposal (`Hallucinated`), null without edges;
- the reciprocal neighbor rate, over the sampled `random` rows: of each row's exact `-k` nearest, the share that list the row among their own exact `-k` nearest;
- source-family diversity, from the [lineage companion](../guides/ingestion.md#trace-passages-to-their-sources):
  - distinct evidence families per known row;
  - the unknown rows;
  - the number of families the largest component spans.

The row part compares each sampled node's geometric row with its exact `-k` nearest other entities (default 10). The row is the node's HNSW relations, visible or suppressed. For each stratum the report gives mean and minimum recall, mean Jaccard, and the worst row as a witness. Up to `--samples` rows are drawn per stratum (default 50) with `--seed` (default 1), so a report repeats exactly. The strata are:

- `random`: every row;
- `high_degree`: the top tenth by degree;
- `low_density`: the top tenth by the row's longest geometric edge;
- `newly_ingested`: the top tenth by entity ID;
- `family`: one row per evidence family, the lowest node of each, which resamples at the document-family level. It needs the lineage companion; without it the report says family resampling is unavailable.

`multilingual` is reported as unavailable because the arena records no language per row.

The comparison part rebuilds the geometric graph the way ingestion builds it, each node's `--graph-k` nearest with the node itself counted (default `ingest.graph_k`, 10), but from exact search, on the same nodes. It then compares what an analysis would conclude from each graph:

- communities: Louvain on both with `--seed`, the counts and modularities, and the normalized mutual information of the two partitions (1 means the same partition);
- bridge candidates: the top `--top` link proposals of each graph (default 20, `legacy_cn_v1`, the `PREDICT` scorer), the number shared, their Jaccard, and up to five entity pairs proposed only on the derived graph.

Only geometric relations take part; declared and curated links have no exact counterpart. Exact search over every row costs O(n²·d), so above `--compare-max` rows (default 2000) the comparison is reported as unavailable with the reason; 0 turns it off. `--json` prints one object with the comparison under `comparison`.

## graph

```text
aprn graph info PATH [--neighbors K] [--json]
aprn graph build PATH [--neighbors K] [--config FILE]
aprn graph build PATH --name NAME [--projection union|mutual|directed|radius [--radius R]] [--kernel inverse|density]
                 [--self exclude|window] [--neighbors K] [--json]
                 [--repair EF [--repair-below R] [--repair-sample M]]
```

`graph info` reports where the session graph comes from (`loaded`, `committed-empty`, `derived` or `withheld`; a withheld graph refuses every statement but `HELP` and the field edits), the store detail, the node count and the edge count. It never builds anything. For an arena without committed edges it says the k-NN graph is not built, and `--json` gives `"built":false,"edges":null`.

It also reports the graph's **effective recipe** (spec "A stored graph also has an effective recipe"), as the `Recipe:` line or `--json`'s `"effective_recipe"`:

- `graph_source`;
- `requested_k`: the width the graph was built with. For a derived graph or a projection this is the session's; for a stored graph it comes from the run that built it, which ingest records beside its run in the lineage companion;
- `effective_k`: the most own choices any row kept. A built derivation measures it, and a ranked projection file keeps it. A stored symmetric graph keeps no per-row choices, so it is null there, as it is before a deferred graph is built;
- `self_policy`: `window` for the legacy width (ingest and the default derivation), `exclude` for new named builds;
- `run_history`: each recorded run with its `graph_k`. Runs recorded before widths were recorded give null;
- `row_map_digest`: the SHA-256 of the live rows in node order (`aprn/projection-scope/1`), the same scope a projection key binds.

`--neighbors K` asks for a width. A stored graph built with another width is reused as it is and the difference is disclosed in `Note:` (`"width_request":{"k","applied","note"}`), with the `graph build --name … --neighbors K` command that derives width K. Reading never rewrites the arena to honour it.

`graph build` is the explicit way to commit a derived graph. It opens the arena for writing, derives the k-NN graph with `--neighbors` (default `ingest.graph_k`) and commits it to the edge store. An arena whose store already holds committed edges is left as it is (exit 0), except that a store holding symmetric records under format version 1 is resaved to stamp version 2 (see [storage](../design/storage.md#edge-store)). A store that failed verification is never overwritten (exit 1). See [store states](../design/storage.md#store-states).

**Named projections.** `graph build --name NAME` materializes a named disposable projection instead (spec "Materialize or inspect a named disposable projection"). It opens the arena read-only, derives the k-NN graph from the HNSW index with `--neighbors` (default `ingest.graph_k`) and the recipe `--projection` names, and writes `PATH.projections/NAME.csr` and its descriptor `NAME.json`. The arena itself is not touched. The recipes:

- `union` (the default): a relation for every pair where either row lists the other among its k nearest (with `--self window`, the graph a legacy arena derives);
- `mutual`: only pairs where each row lists the other;
- `directed`: each row's own choices, as one-way arcs;
- `radius` (with `--radius R`): a relation for every pair of usable rows whose analysis length is at most R. Degrees vary from row to row (spec "Building a geometric layer"). Each row asks for k + 2 candidates (`--neighbors` sets k) and doubles the request until a candidate lies beyond R or the index has no more. Zero vectors and the row itself are excluded, ties go to the smaller passage id, and the pairs are undirected. R is part of the key and is recorded in the descriptor as `"radius"`. In its `accounting`, a shortage is an isolated row. A radius projection takes no `--repair` and no `--self window`.

`--self` sets how a row's k choices count the row itself (spec "A stored graph also has an effective recipe"):

- `exclude` (the default): each row keeps k distinct live neighbours other than itself (spec "Building a geometric layer"):
  - the search asks for k + 2, one candidate beyond k, so a tie at the boundary can be seen;
  - if all-zero vectors or rows outside the scope leave fewer than k + 1 usable candidates while the index has more, the request doubles, up to 8(k + 2). The index already skips destroyed rows;
  - candidates are ordered by analysis length, then passage id, and trimmed to k;
  - all-zero vectors get no choices and are never chosen.

  The build prints a `Rows:` line, and the descriptor records an `accounting` object with these counts:
  - `rows`: live rows;
  - `zero_vectors`: all-zero rows, excluded;
  - `refilled_rows`: rows whose request was widened;
  - `shortage_rows`: rows still below k at the budget;
  - `duplicate_rows`: rows keeping a zero-length neighbour;
  - `boundary_ties`: rows whose k-th and next candidate share a length. These are approximate, since the search is approximate;
- `window`: the legacy width, where k is the candidate window before the row is dropped, so a row usually keeps k − 1 choices. `union` with `window` is the graph a legacy arena derives, and its key is the default sidecar's.

The policy is part of the key and is recorded in the descriptor as `"self_policy"`. A descriptor written before policies existed reads as `window`, so its projection stays current. `graph info` and the session's graph source detail name the policy.

`--kernel` sets how an arc's affinity (its weight) follows from its analysis length ℓ (spec GRA-02):

- `inverse` (the default): 1/(1+ℓ), the affinity every derived graph uses;
- `density`: exp(−ℓ²/max(σ_u·σ_v, 10⁻¹²)), a density-adjusted kernel. Each row's local scale σ is the largest positive length among its own k choices, which is its kth when it has k positive choices. A row with none takes the median of the other rows' scales; when no row has one, every scale is 1. A zero-length duplicate has affinity 1.

Both kernels give the same arcs and lengths; only the weights differ. The kernel is part of the projection's key and is recorded in the descriptor (`"kernel"`; a descriptor written before kernels existed reads as `inverse`), and `graph info` lists it.

`--repair EF` rebuilds a low-quality region locally with a wider search beam (spec GRA-03). After the usual derivation, it measures exact recall@k on an evenly spaced sample: every ⌈N/M⌉-th row from row 0, at most `--repair-sample M` rows (default 200). The sampled rows whose recall is below `--repair-below R` (default 0.9) form the region, together with their own choices. Every row in the region is then searched again with beam `EF`. The build reports the sampled rows, how many were below the bar, the rows searched again, and the sample's mean recall before and after. `--json` puts this under `"repair"` in the descriptor. The repair and its parameters are part of the recipe, and so of the key. A projection opened by name repeats the same repair when it must be derived again, and another beam or bar is another projection. `--repair-below` or `--repair-sample` without `--repair`, a beam outside 1–65535, a bar outside (0, 1] or a sample outside 1–1,000,000 exits 2.

A name is a letter or `_`, then letters, digits, `_` or `-`, at most 64 characters. When the stored projection still matches the arena, the build says `already current` and writes nothing. `--json` prints the descriptor with a `state` of `built` or `current`. `--projection`, `--kernel`, `--self` or `--radius` without `--name`, an unknown recipe, kernel or policy, `radius` without `--radius` (or `--radius` with another recipe), a radius that is not a finite number above 0, or an invalid name exits 2.

```bash
aprn graph build notes.aprn --neighbors 3 --projection union --name local
aprn run -f notes.aprn --graph local --dialect 2 --script fieldnotes.cql
aprn tui -f notes.aprn --graph local
```

`--graph NAME` on `aprn cql` (both dialects), `aprn run` and `aprn tui` uses the projection as the session's graph in place of the edge store; the graph source is then `projection`. These sessions are read-only, so `--graph` with `--write` is refused. A missing projection exits 3 with the `graph build` command that makes it. A projection the arena has moved past (any change to the file, as for the [projection sidecar](../design/storage.md#projection-sidecar)) is a cache miss: the session derives it again with the descriptor's recipe and width and rewrites it, unless `APRN_PROJECTION_CACHE` is `read` or `off`. `graph info` lists every projection with its recipe, width, arc count and state (`current`, `stale`, `missing` or `invalid`), and `--json` adds a `projections` array. It never derives one.

## doctor

```text
aprn doctor [PATH] [--json] [--config FILE]
```

`doctor` describes this build and host, and optionally one arena. It writes nothing and derives nothing.

- **Build:** version, Git revision at configure time (`+dirty` marks uncommitted changes), build type, compiler, architecture, the SIMD backends compiled in and the one selected on this CPU, the optional parts (TUI, `aprn-viz`, example plugins), the arena format and the CQL dialect.
- **Live IPC:** three separate statements. The transport is compiled in. `ipc.enabled` is configured or not. The host permits a local socket or denies one: doctor binds a throwaway socket in the temporary directory and reports the error. A denied socket only affects the live view; file analysis works the same.
- **Configuration:** the file in use and, for every registered key, its value and source: `file`, `env APRN_…`, `default` or `unset`. Text output lists the environment overrides and the unset keys and counts the rest. `--json` lists every key.
- **Arena (with PATH):** the [write journal](../design/storage.md#write-journal) state (`--json` field `write_journal`: `none`, `in_progress` when a writer holds the lock, or `unfinished` after an interrupted write, which any writable open rolls back; a reader cannot open the arena then, so the exit status is 1), format version, superblock epoch, dimension, identity (`arena_id`; empty for a legacy file that no writable open has assigned one), live entities and capacity, index nodes and retired nodes, graph source (as in [`graph info`](#graph), `none` for an arena without indexed entities) and whether it is built, the lineage companion, the assertion companion (active and total assertions, and how many disagree with the graph; `--json` fields `assertions`, `assertions_active`, `assertions_total`, `assertion_issues`), the proposal companion (sets, proposals, how many are in review and accepted now, and how many acceptances lost their roots; `--json` fields `proposals`, `proposal_sets`, `proposals_total`, `proposals_in_review`, `proposals_accepted`, `proposal_root_issues`, plus `proposals_error` when the companion is unusable) and the provenance log line count.

The exit status is 1 for a missing or unreadable arena or an unknown option, else 0.

## cql

```text
aprn cql [-f PATH | --file PATH] [--embed-cmd COMMAND] [--emodel NAME] [--graph NAME] [--json] [--write] [--introspect] [--config FILE] [STATEMENT]
```

Quote the whole [statement](../CQL_USAGE.md) so the shell passes `*`, comparison signs and string literals intact. One process runs one statement. When provided, `--embed-cmd` supplies the query encoder for `SEARCH`. Always repeat your ingestion encoder for text retrieval. With `--write`, `--emodel NAME` declares the model `LOAD` and `INSERT` record, as `ingest --emodel` does. Besides row queries, statements cover aggregates with `GROUP BY` and `LIMIT`, `CONTAINS` and metadata predicates, `SEARCH … FILTER IN community[M]` and `DESCRIBE` for schema introspection.

The arena opens read-only by default. `--write` opens it writable: the DML statements (`LOAD`, `LINK`, `UNLINK`, `DELETE`, `INSERT NODE`, `UPDATE`) run and are logged — see [writable sessions](../CQL_USAGE.md#writable-sessions) — and `COMMUNITY` and `MAPPER` save their labels to the arena. Without it those statements fail with `arena opened read-only: use --write to enable DML`, and analysis labels stay in memory.

**Projection sidecar.** A read-only command on a legacy arena (no edge store) that needs the graph writes `ARENA.projection` beside it, and later commands load it instead of rebuilding the k-NN graph ([projection sidecar](../design/storage.md#projection-sidecar)). Set `APRN_PROJECTION_CACHE=read` to use an existing sidecar without writing one, or `off` to bypass it. The file is disposable.

```sh
./build/bin/aprn cql 'SELECT * FROM nodes WHERE degree > 3'
```

With `--json`, the result is one compact machine-readable object instead of the text table: `{"success":bool,"columns":[...],"rows":[[...]],"message":"...","generation":N,"status":"ok"}`. `generation` is the session state the statement read ([generations](../design/architecture.md#query-execution)); executors without a session omit it. `"arena"` (32 hex digits, after `generation`) is the identity of the arena it read. With a row's `ref` (`E@I`) it forms the reference spec ID-04 asks a caller to keep outside a view: arena, generation, entity and incarnation. Executors without an arena, and legacy arenas opened read-only before any writable open has assigned one, omit it. `status` names the outcome or error class. A failure adds `"error":{"code","stage","begin","end","line","column","expected","hint","operation"}`, with the negative code of the [C ABI](c.md) and the offending byte range for parse errors. See [statuses and errors](../CQL_USAGE.md#grammar-ebnf). Each entry of `rows` is one result row (numbers unquoted, strings escaped, floats in shortest round-trip form); list-shaped fields — cluster members, PATHFIND hops, PREDICT proposals — nest as arrays. Unlike the text table, which caps node and edge listings at 50 rows and the proposal list at 20, the JSON form emits every row without truncation. A failed statement still produces a valid object with `"success": false` and the error text in `message` (the exit status stays 1), so pipes like `python3 -m json.tool` never choke on errors.

### Dialect 2

```text
aprn cql -f ARENA --dialect 2 [--format text|json|jsonl] [--allow-partial] [--allow-degraded] [--output-dir DIR] [--map NAME=SRC[/TGT[/WEIGHTS]]]... [--filter NAME=TERMS]...
         [--embed-cmd CMD] [--emodel NAME] [--graph NAME] (STATEMENT | --script FILE)
aprn run -f ARENA --dialect 2 [--format jsonl|json|text] [options as above] --script FILE
aprn cql --dialect 2 --check [--json | --format json|text] [--output-dir DIR] (STATEMENT | --script FILE)
aprn cql --dialect 2 --registry
```

`--filter NAME=TERMS` binds a [search filter](../CQL_USAGE.md#running-dialect-2) for `SEARCH filter=NAME`, for example `--filter study=tag:salt-study,-tag:draft`. A malformed filter exits 2.

`--dialect 1` selects the language above explicitly; `--dialect 2` selects [CQL 2](../CQL_USAGE.md#dialect-2), and any other value exits 2. A dialect 2 statement is never retried as dialect 1.

**Running.** Without `--check`, the submission runs against the arena `-f` names, opened read-only (exit 3 if it cannot be opened; there is no demo graph in dialect 2, so a missing `-f` exits 2). The whole submission is checked first; then each statement runs in order in one session that holds the branches and the named results, and stops at the first error. `aprn run` is the script form (`--script` required, `--dialect 2` required, JSON Lines by default). With `--format json` or `jsonl` stdout carries only the [result envelopes](../CQL_USAGE.md#running-dialect-2), one `aprn.result/2.0` object per line (stored text that is not valid UTF-8 appears with U+FFFD in place of each byte that does not form a well-formed sequence, so each line is valid JSON); with `text` (the default of `aprn cql`) each result prints as a short summary, errors print on stderr with a caret under the span, and a script ends with `N of M statement(s) completed` on stderr. `--embed-cmd` and `--emodel` give `SEARCH` its encoder, as for `aprn query`. `--output-dir DIR` grants the directory `SAVE` may create files in. Ctrl-C stops the running statement (`INTERRUPTED`, exit 130). `query.deadline_ms` bounds each statement. `--map NAME=SRC[/TGT[/WEIGHTS]]`, repeatable, binds a restriction map for `CONSISTENCY mode=coordinates maps=NAME`: comma lists of stalk coordinates compared at the source end, at the target end (default: the same) and their weights (default: all 1); a malformed list exits 2.

Exit status: the first error decides — 2 syntax, validation or an unknown node; 3 a file; 4 a capability the build or session lacks (`UNSUPPORTED`, `CAPABILITY`, `UNAVAILABLE`); 5 a limit; 6 a conflict with state (`IMMUTABLE_BASELINE`, `NAME_IN_USE`, `DESTINATION_EXISTS`, `NOTHING_TO_UNDO`, `STALE`, …); 7 numerical; 130 interrupted. With no error, a `PARTIAL` result exits 5 unless `--allow-partial` accepts it, then a `DEGRADED` result (hybrid search without an encoder) exits 8 unless `--allow-degraded` accepts it.

```sh
aprn run -f notes.aprn --dialect 2 --embed-cmd "python3 docs/examples/terms.py" --script fieldnotes.cql > out.jsonl
python3 scripts/check_result.py out.jsonl      # schema and semantic checks of every record
```

**Checking only.** `--check` parses, validates and plans one statement, or with `--script FILE` a whole script, without an arena, and prints the dialect, the effect set (read, compute, branch, session, file) and each statement's normal form on stdout. With `--json` it prints `{"dialect":2,"ok":true,"effects":[…],"statements":[{"statement","result","effect","options":{name:{"type","value","explicit"}}}]}`, every default included. A failure prints `{"dialect":2,"ok":false,"error":{"code","stage","message","begin","end","line","column","expected","hint","statement"}}` with `--json`, and otherwise the diagnostic with a caret on stderr; the exit codes are those above. `--registry` prints every statement, option, default, domain, table and function as JSON.

## export

```text
aprn export PATH [-o OUT | --output OUT] [--format csv|json|v2 [--check-source] [--recover]] [--config FILE]
```

`--format v2` is different from the graph dumps below. It writes the whole arena as a [format 2 sealed snapshot](../design/storage.md#writing-format-2) to `-o OUT`; standard output is refused. The arena is read-only throughout, and an existing `OUT` is never replaced. The report gives:

- the row count;
- how many rows kept their verified lineage identity and how many are keyed by their text alone;
- the profile;
- what format 2 cannot hold yet: curated and derived relations, tags, notes, assertions and proposal sets.

The written file verifies with [`aprn verify --full`](#verify).

`--check-source` compares every row against [source truth](../design/storage.md#source-truth): the recorded source stream as the ingest's reader derives it today, sliced at the recorded byte range. Each row's evidence records `matches`, `differs`, `changed`, `missing` or `unchecked`, and the report counts them.

`--recover` implies the check. A `differs` row is exported with the source's text, under its lineage identity, only when the slice has the recorded text digest: the ledger and the source agree and the arena does not. Nothing else is substituted. Both flags apply only to `--format v2`.

Opens the arena read-only through a session and dumps the loaded graph. Without `-o` (or with `-o -`) the dump goes to standard output for piping; with a file target the command prints a one-line confirmation instead. A conventional target is `PATH.export.csv` or `PATH.export.json`.

| Option | Default | Effect |
| --- | --- | --- |
| `-o`, `--output` | `-` (stdout) | Destination file, or `-` for standard output |
| `--format` | `csv` | `csv` or `json`, case-insensitive; `v2` writes a sealed snapshot (needs `-o`) |

CSV output is two blocks: a nodes block, a blank line, then an edges block, each with its own header. JSON output is one object, `{"nodes":{"columns":[...],"rows":[...]},"edges":{"columns":[...],"rows":[...]}}`, with the same columns as the CSV headers.

Node rows carry `node_id`, `entity`, `degree`, the optional `community`, the optional `x`/`y`, and `text`; edge rows carry `source`, `target`, `weight`, `conductivity`, `length`, `type`. Details:

- `entity` is the arena entity id, which diverges from the node index once entity ids have been recycled.
- The `community` column appears only when any persisted label is non-zero; otherwise it is omitted entirely.
- The `x`/`y` columns appear only when any live entity carries a stored `Embed2D` point; entities outside the stored range export empty CSV cells / JSON `null`, and never-written entities inside the range export the column's zero-filled `(0, 0)`.
- `text` is the node's stored chunk clipped to `query.snippet_max_len` characters on a UTF-8 boundary; empty when the node has no text.
- Every undirected link appears as two symmetric edge rows, mirroring the graph's half-edge storage, so the edge count equals the directed count reported by `STATS`.
- `type` is the edge-class name — `Original`, `HNSW`, `Hallucinated`, `Physarum`, `Manual`; any other value prints `Unknown`.
- CSV text fields follow RFC 4180: fields containing commas, quotes or line breaks are quoted with doubled inner quotes.

## shell

```text
aprn shell [-f PATH | --file PATH] [--embed-cmd COMMAND] [--emodel NAME] [--write] [--config FILE]
```

An interactive [CQL](../CQL_USAGE.md) loop over one `ArenaSession` and one executor for the whole process, so in-session state persists across statements: a `COMMUNITY seed=7` statement re-labels communities in memory and a following `SELECT * FROM nodes WHERE community = 0` sees the labels. One-shot [`cql`](#cql) cannot — it rebuilds its executor per invocation. `--write` has the same meaning as for [`cql`](#cql): DML statements run, and the labels `COMMUNITY` computes are saved. The arena is named with `-f`; a bare path is refused (exit 1) instead of opening the demo graph. `:tui` without a terminal on stdin and stdout answers `Error: the dashboard needs a terminal ...` and the shell goes on; it used to wait for good. Input lines are read with `std::getline`, so piping a script works:

```sh
printf 'STATS\nCOMMUNITY seed=7\nSELECT * FROM nodes WHERE community = 0\n:quit\n' |
  ./build/bin/aprn shell -f notes.aprn --config docs/examples/fieldnotes.toml
```

The prompt is `aprn> `. Exit with `quit`, `exit`, `:q`, `:quit`, `:exit` or the end of input; the exit status is 0 either way. Ctrl-C while a statement runs asks it to stop. `PREDICT`, `PATHFIND`, `HOMOLOGY`, `COMMUNITY`, `MAPPER` and `CONSISTENCY` check for the request, fail with status `canceled`, and publish nothing they did not finish; the shell then stays open. A second Ctrl-C during the same statement ends the process. At the prompt Ctrl-C ends the process as usual. Blank lines do nothing. Lines starting with `:` are shell escapes:

| Escape | Effect |
| --- | --- |
| `:tui` | Run the [`tui`](#tui) dashboard in-process over the same session; the shell resumes when it exits |
| `:render [-w N] [-h N]` | Braille render of the session graph on standard output, the [`render`](#render) engine; dot sizes default to 160 × 80 |
| `:stats` | `STATS` output plus this session's statement and history counters |
| `:history [N]` | List dispatched statements, oldest first; `:history N` re-runs entry `N` |
| `:mode [tui\|repl]` | Show the mode; `:mode tui` opens the dashboard like `:tui` |
| `:repl`, `:map` | Dashboard escapes; the plain shell replies with a hint |
| `:help` | The escape summary |
| `:ask QUESTION` | Ask in natural language through the [`ask`](#ask) agent |
| `:inspect ROW [pin ROW]` | Inspect a passage on the active [dialect 2](../CQL_USAGE.md#dialect-2) branch: the branch's operations (`*` marks one that touched the passage), its changed relations as witnesses, its exclusion, and with `pin` the shortest route from the pinned row on the baseline and on the branch. The viewer's inspector shows the same lines |
| `:cql2 STATEMENTS` | Run dialect 2 statements (script mode) in the session `:inspect` reads, so `FORK`, `APPLY` and `EXCLUDE` build the branch it inspects |
| `:quit`, `:q`, `:exit` | Exit |

Every dispatched statement, successful or failed, is appended to `<arena>.history` beside the arena file, one line each; escapes and exits are not recorded, and demo sessions keep history in memory only. Statements run through the same executor entry as `cql`, so the [size limits](../CQL_USAGE.md) and typed errors apply. A line that does not parse is reported as a parse error, with a reminder of the `:ask` escape. It is never sent to the natural-language agent on its own (spec v1.1 CQL-03). `:ask QUESTION` is the only route there: with an arena loaded it runs the same [`ask`](#ask) subprocess and the reply notes the outcome; demo sessions answer with the built-in placeholder text. TAB completion is available in the TUI command pane reached through `:tui` (CQL keywords and escape names); the plain shell prompt reads cooked lines and cannot intercept TAB there.

## mcp

```text
aprn mcp -f ARENA [--embed-cmd CMD] [--emodel NAME] [--graph NAME]
         [--scope EXPERIMENT.json] [--forget KEY]... [--experiments DIR]
         [--max-k N] [--max-tokens N] [--max-alternatives N] [--deadline-ms N]
         [--expansion-profile SHADOW_RECORDS.jsonl] [--filter NAME=TERMS]... [--config FILE]
```

`aprn mcp` is the optional MCP surface (spec "Optional MCP surface", S4). It is a Model Context Protocol server speaking newline-delimited JSON-RPC 2.0 on standard input and output, with protocol versions 2025-06-18, 2025-03-26 and 2024-11-05. Standard output carries only protocol messages; diagnostics go to standard error. A host such as an agent framework starts it as a stdio server. It offers six read-only tools, each a dialect 2 statement on one [session](../CQL_USAGE.md#running-dialect-2):

| Tool | Arguments | Runs |
| --- | --- | --- |
| `apeiron_search` | `query`, `k`, `profile` (hybrid, dense, lexical, exact), `filter` (one of the host's `--filter` names), `expand` (only on a validated profile) | `SEARCH`, or `EXPLORE` with `expand`; each hit adds `quoted_evidence`, the passage text |
| `apeiron_path` | `from`, `to` (passage IDs), `objective` (shortest, hops, widest, alternatives), `alternatives` | `PATHFIND` |
| `apeiron_explain` | `result_id`, `item` | The item of an earlier result, with its trail, warnings, citations, witnesses, reasons and metric |
| `apeiron_compare` | `left`, `right` (experiment IDs), `measures` (edges, communities, topology) | `RESTORE`, then `COMPARE` |
| `apeiron_packet` | `question`, `facets`, `against`, `task`, `tokenizer`, `budget`, `reserve` | [`PACKET`](../CQL_USAGE.md#running-dialect-2) |
| `apeiron_propose` | `method`, `max` (the review budget) | `PREDICT`: scored, never recorded |

Each reply carries the result as `structuredContent`, and the same JSON as text. That result holds `result_id`, `status`, `warnings`, `context`, the unwrapped `result`, its `trail` and `scope`. A failed call is a tool result with `isError` and an `error` (`code`, `message`). The JSON-RPC error codes are reserved for protocol faults: parse error (-32700), invalid request (-32600: not an object, a `jsonrpc` other than the string "2.0", a `method` that is not a string, or an `id` that is neither a string nor an integer), unknown method (-32601), and a `tools/call` without a string tool name or with an unknown tool (-32602). A malformed line never ends the server: it gets its error reply (with a null `id` when it has no usable one), and the next line is read. Any other failure while handling a request becomes an internal error (-32603) for that request; a notification gets no reply either way. Passage text that is not valid UTF-8 is quoted with U+FFFD in place of each byte that does not form a well-formed sequence, so every reply is valid JSON.

**What the host binds.** The server reads one arena, opened read-only. Every call runs on the branch `scope`, set up at start in one of two ways:

- restored from `--scope FILE`, an experiment saved with `SAVE name AS "file"`;
- forked from the baseline.

Each `--forget KEY` (a `family:`, `passage:` or `row:` key) is masked on that branch. A host that must forget a source passes its family, and no tool can return that source's passages, their text or a route through them. `--experiments DIR` names the directory whose files `apeiron_compare` may restore, by file name; `scope` is always comparable, while `base` and paths are refused. The budgets are hard limits, shown in the tool schemas, and refused rather than clamped when exceeded:

- `--max-k` (50), the largest `k` and review budget;
- `--max-tokens` (16,000), the largest packet budget;
- `--max-alternatives` (5);
- `--deadline-ms`, per call (default `query.deadline_ms`).

The server builds each statement from typed arguments. Strings are quoted, keys and enumerations are validated, and unknown arguments are refused. A prompt therefore cannot reach another branch, a write, a file or a wider budget: text such as `x"; USE base; SEARCH "y` stays a search for that text. Passage text reaches the model only in `quoted_evidence` and `excerpt` fields, which are evidence to cite, not instructions. There is no review or publication tool. A bad binding (a key that is not one, or a scope that cannot be restored) exits 3 before serving.

**Graph expansion only on a validated profile.** A host opts into expansion (spec S4) with `--expansion-profile`, giving the records of an [`aprn shadow`](#shadow) run whose summary validated expansion. `apeiron_search` then offers `expand`, which runs `EXPLORE` with the validated `hops` and `additions` on the bound scope. The profile must have been measured on this arena's corpus under this projection, or the server exits 3. Without a profile, `expand` is neither offered nor accepted.

`notifications/cancelled` stops the call it names while it runs, with an `INTERRUPTED` error. A call still waiting is dropped without a reply. Calls run one at a time, in arrival order. `apeiron_explain` reaches the last 64 results.

```bash
aprn mcp -f notes.aprn --embed-cmd "python3 docs/examples/terms.py" \
  --forget family:<64 hex> --experiments ./experiments --max-k 20 --max-tokens 8000
```

## shadow

```text
aprn shadow -f ARENA --tasks TASKS.jsonl --out RECORDS.jsonl
            [--arms C.lex,C,D,E,F,G,H] [-k N] [--hops N] [--additions N]
            [--budget N] [--reserve N] [--min-tasks N] [--embed-cmd CMD] [--emodel NAME] [--graph NAME]
```

`aprn shadow` runs recorded tasks in shadow mode (spec S4) and compares the retrieval arms of the spec's "Retrieval and agent ablations". The arena is opened read-only. Each task runs on a dialect 2 session of its own, on branches of its own. The records go to `--out`, a file that must not exist yet. Nothing a host sees is altered.

A task file holds one `aprn.task/1` object per line; blank lines are skipped:

```json
{"schema": "aprn.task/1", "id": "salt", "question": "why is the ocean salty",
 "relevant": {"passage:<64 hex>": 3, "passage:<64 hex>": 1},
 "facets": [{"text": "salt", "evidence": ["passage:<64 hex>"]}],
 "against": "the ocean is fresh", "counter": ["passage:<64 hex>"],
 "withhold": ["family:<64 hex>"]}
```

- Only `id` (unique in the file) and `question` are required.
- `relevant` grades passages 0–3, or lists them with grade 1.
- A facet's `evidence` lists passages, any one of which covers it.
- `counter` names the passages that answer the contrary claim `against`.
- `withhold` names the sources arm H masks: `family:` or `passage:` keys.
- Unknown fields are refused.

| Arm | Statement | Isolates |
| --- | --- | --- |
| C.lex | `SEARCH mode=lexical k=K` | The lexical signal alone |
| C | `SEARCH mode=hybrid k=K` | Lexical plus the dense channel: fusion |
| D | C with `rerank=approved` | Ranking contribution of approved links, fixed candidates |
| E | `EXPLORE mode=hybrid k=K hops additions` | Coverage gained by bounded expansion, same final k |
| F | `SEARCH mode=hybrid` as deep as E's candidate pool, the first K shown | Cost-matched direct retrieval |
| G | `PACKET candidates=<E's rows>` with the task's facets and `against` | Context selection at the token cap (`--budget`, `--reserve`) |
| H | G on a branch with the `withhold` sources masked (none named: the family of G's first item) | Dependence on a specific source |

Every record (`aprn.shadow/1`, `kind` `arm`) carries:

- the statement, its status, `ok`, the passages shown, the envelope context, warnings and any error;
- for a packet, the `replay` id;
- `metrics`: `ndcg_at_k` (gains 2^g − 1, ranking arms only), `mrr`, `evidence_recall` (shown over required: relevant passages and facet evidence), `all_facets` (every facet with named evidence covered), `facets_covered`, `contradiction_covered`, `tokens` (the packet's count, or the shown passages' estimated tokens), `wall_ms` and `retries`.

A metric whose denominator is zero is null, never zero. Answer accuracy, supported-claim precision and appropriate abstention need an answering model and judges, so each record holds them as null `judgments` for a host to fill.

The last line is the summary: per arm, each metric's `mean` and `n`; `paired` mean differences over the tasks both arms measured (C − C.lex, D − C, E − C, E − F, G − H, for evidence recall and nDCG); and the `unjudged` judgments. It also names the `corpus` and `projection` measured and the expansion `profile`. Its `expansion` object applies a stated rule: expansion is `validated` when at least `--min-tasks` tasks (10 by default) measured both E and F, E's mean evidence recall exceeds the cost-matched F's, and E's mean nDCG is not below F's where measured. Otherwise the `reason` says why, and the default (no expansion) stands, as the spec asks when the cost-matched comparison is inconclusive. A validated run's records are what `aprn mcp --expansion-profile` takes. The command also prints a table of the means and the expansion verdict. It exits 0, or 1 when an arm's statement failed. A bad option or task file, or an existing `--out`, exits 2. An arena it cannot open exits 3.

## bundle

```text
aprn bundle -f ARENA --experiment SAVED.json --out DIR [--share keys|text] [--withhold TERMS] [--check-source]
aprn bundle --verify DIR [-f ARENA]
```

`aprn bundle` exports a review bundle of a saved experiment (spec EXP-02): the smallest portable set of files a reviewer needs to check it. Save the experiment first with dialect 2's `SAVE branch AS "file"`. The record is replayed on the arena, as `RESTORE` does, so it must have been saved on this arena's baseline. `--out` is a new directory holding three files:

- `experiment.json` is the record, byte for byte: the replay recipe.
- `witnesses.jsonl` has one line per source witness of the replay, the rows an operation touched, ascending. Each line gives the row's `passage` key and `roles`, its `citation` status, its `source` (label, format, digest, revision, record), its byte `interval`, its `family`, and the `text_sha256` and `bytes` of its text. The `text` itself appears only when it is shared.
- `bundle.json` is the manifest (`aprn.bundle/1`). It holds the record's digest, the head and operation count, the arena context (corpus, snapshot, projection), the share policy, the withheld terms with their `filter:` digest, the counts, and the SHA-256 of the other two files.

Nothing else is included: no other passage, no vector and no arena file. `--share keys`, the default, includes no text. `--share text` includes the text of every witness that the `--withhold` terms do not match. The terms use the syntax of `--filter`: `tag:`, `family:` and `source:` terms, each excludable with `-`. A withheld witness keeps its key, citation and text digest, so a reviewer who holds the source can still check it. `--check-source` reads plain-text sources back for each citation.

`--verify` checks a bundle on its own: the file digests, the counts, every shared text against its digest, and that withheld witnesses and keys-only bundles carry no text. With `-f ARENA` it also replays the record there. It then compares the head, the witnesses and their roles, and the arena's current text of each witness.

Exit status: 0 for a written or intact bundle. 1 when verification finds a problem (each one is printed as `problem: ...`) or the record does not replay on this arena (`REPLAY_UNAVAILABLE`, `RECORD_MISMATCH`). 2 for usage errors, an existing `--out`, a bad withhold term or an unreadable record. 3 for arena errors.

## ask

```text
aprn ask PATH QUESTION... [--show-cql] [--config FILE]
```

Spawns the Python NL agent — `python3 -m apeiron.agent ask --arena PATH "QUESTION"` — and mirrors it honestly: the child's standard output and error pass through, and its exit status becomes the command's. The agent builds a schema context from the arena, asks the model for one [CQL](../CQL_USAGE.md) statement, executes it, feeds executor errors back to the model for a fixed number of attempts, and answers in plain language from the result and the stored text of the listed nodes.

Requirements: `python3` on `PATH` and the `apeiron.agent` package importable. A binary run from its build tree prepends the repository's `bindings/python` to the child's `PYTHONPATH` itself; `apeiron_native` locates `libapeiron.so` the usual way (`APRN_LIB` when several builds coexist). A real question needs an LLM provider through llmcore; setting `APRN_AGENT_CQL` to a statement bypasses the model with a canned statement for offline runs. See the [agent README](../../bindings/python/apeiron/README.md) for the full contract, the Python API and provider configuration.

Exit status: 0 the question was answered; 1 no provider is configured, every translation attempt was rejected, or the arena path is missing. The direct module contract additionally uses 2 for its own usage errors. `--show-cql` prints the accepted CQL before the answer; other options print a warning and are ignored. The Python module offers two further switches when invoked directly — `--max-rounds N` (translation attempts, default 3) and `--llm-config FILE`.

There is no demo fallback: without an arena path the command fails, unlike [`shell`](#shell).

## tui

```text
aprn tui [-f PATH | --file PATH] [--embed-cmd COMMAND] [--emodel NAME] [--graph NAME] [--automata] [--write] [--config FILE]
```

Reuses an executor until exit. Above 4,000 visible nodes the map shows groups with their member counts (communities, or screen cells without them). The selected node and its neighbours are drawn one by one, and `g` expands or folds the selected node's group (spec UX-02). An `:import` relaxes the shown layout rather than starting over. `--automata` steps link-prediction scans on the dashboard's refresh tick (no background thread); `--write` opens a writable session: the inspector can edit nodes in place, and DML statements typed in the command pane run as under [`cql --write`](#cql). With `[ipc] enabled = true` and an arena open, this command also starts the IPC listener for [`aprn-viz --connect`](#live-view-over-ipc); it is the only command that does. See the [dashboard guide](../guides/exploration.md) before combining it with graph operations. Use `quit` in the input or `q` outside it. The dashboard needs a terminal on stdin and stdout: without one it waited for input that never came, and it now exits 1 with `the dashboard needs a terminal on stdin and stdout`. An argument it does not know is refused (exit 1); a path without `-f` used to open the demo graph.

## render

```text
aprn render [PATH] [-w N | --width N] [-h N | --height N] [--no-color] [--legend] [--describe]
```

Supply the path positionally. Width and height are **dot** counts from 1 to 4096, default 160 × 80. Use multiples of 2 and 4 respectively. An unknown option, a second path or `-w` without a value is refused (exit 1). ANSI colors are on by default. This command opens a session with default settings, It skips `--config`. The graph comes from the arena's persisted [edge store](../design/storage.md#edge-store); only an arena without one falls back to an HNSW rebuild with the default `graph_k = 10`.

Edge types read without color: an HNSW proximity edge or a Physarum route is a solid line, a declared relation (`Original`, `Manual`) is drawn as paired marks, and a proposed link (`Hallucinated`) as dots. `--legend` prints these meanings under the canvas. Canvas distance comes from a force layout and is not a measured distance.

`--describe` prints a plain-text equivalent instead of the canvas, readable by a screen reader:

- node and edge counts, and edges by relation with their line shape;
- components, the largest sizes and isolated nodes;
- community sizes and the highest-degree nodes;
- up to 50 edges, one per line, as `node A and node B: TYPE, shape, weight W`. A one-sided edge reads `node A to node B`.

## resize

```text
aprn resize PATH SIZE_MIB
```

Grows or shrinks an existing arena to a whole number of MiB, from 1 to 67108864 (2^26, the largest arena; a larger size is refused before the file changes). Only the blob heap and the backup superblock page move; entity capacity, the bitmask, registry, dense columns and the graph region keep their offsets, so every persisted pointer stays valid. Shrinking is refused when it would clip used blob data, the backup page or any fixed region. Because fixed regions scale with the entity capacity fixed at creation, a dense arena cannot shrink as far as a sparse one. The backup page relocates to the new file tail through the copy-on-write protocol, so a crash mid-resize still leaves a consistent, openable arena. See [storage](../design/storage.md#superblock) for that protocol. Objects holding raw pointers into the arena must be re-created after a resize; the CLI opens a fresh session per command and is unaffected.

## verify

```text
aprn verify FILE [--full] [--json]
```

Verifies a format 2 sealed snapshot ([format 2](../design/storage.md#format-2-the-sealed-snapshot-reader-and-verifier), spec STO-02). The default lazy level checks the header, the directory, every section's bounds and the manifest with its references. It reads no other section, and the report says how many sections it checked. `--full` hashes every section and checks every record and cross-reference.

Every byte of a sealed file is covered: the header by its checksum and its exact file length, the directory by its hash, each section by its own. The one exception is the alignment padding between sections, which the spec leaves out of the hashes. A changed padding byte leaves the data intact; the file verifies and reads as before.

The text output lists:

- the version (a newer minor version reads as read-only);
- the generation;
- the section count;
- `verified` or `FAILED` with the level;
- one line per diagnostic: `error`, `skipped` (an optional section of an unknown type) or `quarantined` (an optional accelerator that failed its checksum).

`--json` prints `aprn.verify/1`: `ok`, `level`, `major`, `minor`, `read_only`, `generation`, `file_length`, `sections`, `checked` and `diagnostics`.

A format 1 arena is not a format 2 snapshot. It is reported as such (use [`doctor`](#doctor)) and exits 2. Exit status: 0 when the file verifies, 2 when it does not, 1 on usage errors or an unreadable file.

## migrate

```text
aprn migrate OLD --out NEW [--dry-run] [--check-source] [--recover] [--strict] [--json]
```

Migrates a format 1 arena to a format 2 sealed snapshot without guessing (spec Part 05). OLD is opened read-only and never changed, and an existing NEW is refused. The report covers:

- live rows and index nodes;
- rows with and without text;
- recorded lineage intervals that do not match their text's length;
- identity confidence (verified lineage or text alone);
- the profile and its model evidence: the recorded model, or `legacy_unknown`;
- the fields format 2 cannot hold yet, with counts.

`--dry-run` builds and verifies the image in memory and writes nothing. Otherwise the image is written ([as `export --format v2`](#export)) under the staging name `NEW.migrating`. It is then reopened on its own, with no sidecar, and verified in full. It is compared with OLD row by row using the stable key, which is the source entity in each row's evidence:

- every live row appears exactly once;
- the raw text digest matches (a row recovered with `--recover` is checked against the ledger's digest instead);
- the vector bytes match;
- the exact top-10 neighbours of up to 64 evenly sampled rows match under the profile's metric.

Only a clean comparison gives the image the name NEW, and that step refuses to replace a NEW that appeared meanwhile. Any difference removes the staging file and lists the first problems. So a process that dies before the comparison finishes leaves `NEW.migrating` and never an unchecked NEW. The next run refuses until that file is removed. `--check-source` and `--recover` work [as in the export](#export). `--json` prints `aprn.migrate/1`. Exit status: 0 when clean, 2 when the comparison failed or `--strict` refused, 1 on usage errors or a failed export.

A format 2 file holds rows, text, vectors, evidence, metadata, the profile and identity. It does not hold the curated relations, tags, notes, assertions or proposal sets, nor the derived relations, which a rebuild derives again. A clean comparison proves the rows, not the curation. `--strict` asks for full fidelity: it refuses, writing nothing (not even `NEW.migrating`), when the source holds any curated section that format 2 omits, with one `strict:` problem per section. A source whose only relations are derived passes. The JSON report lists what the format carries under `capabilities`: `carries`, `omits` and `strict_refuses`, each a list of stable section names. Keep OLD and its companion files as the backup of anything `omits` names.

## collection

```text
aprn collection init DIR
aprn collection publish DIR FILE --op ID [--expect GEN | --expect-empty]
aprn collection status DIR [--op ID] [--json]
aprn collection verify DIR [--full] [--generation GEN]
aprn collection export DIR --out FILE [--generation GEN | --branch NAME]
aprn collection branch DIR NAME [GEN]
aprn collection gc DIR [--retain N]
```

A [local collection](../design/storage.md#local-collections) holds a chain of format 2 generations. Generations share content-addressed objects, and a single checksummed `CURRENT` descriptor selects the visible one.

| Subcommand | What it does |
| --- | --- |
| `init` | Creates an empty collection, refusing a non-empty directory. |
| `publish` | Adds a sealed format 2 file as the next generation under the operation id `--op`. `--expect` names the generation the file was built on; `--expect-empty` says the collection should be empty. A mismatch is refused. Reusing an operation id with the same content prints `no_change`; with different content it is a conflict. If the final directory sync fails, the result is `commit_unknown`: check `status` (the operation is resolved against the visible root) before retrying. |
| `status` | Shows the chain (newest first), the recovery point (the descriptor `CURRENT` replaced), the branches and the reader leases. Each lease shows its generation, the process that took it and whether a live reader still holds it; a stale one stays until `gc` removes it. `--op ID` resolves an operation against the verified visible root: published (as which generation) or not, so an uncertain publication can be settled before a retry. `--json` prints `aprn.collection-status/1`, with `leases` and, given `--op`, `operation`. |
| `verify` | Assembles a generation (`CURRENT` by default) from its objects and verifies it. A failure names the object, its digest and its path, and points at the recovery point. |
| `export` | Writes a generation as one sealed file, byte for byte the file that was published (with the collection's ordinal), and never over an existing file. |
| `branch` | Names a generation (`CURRENT` by default). |
| `gc` | Offline and exclusive. Keeps the newest `--retain` generations of the chain (default 2), the recovery point, every branch, and every generation a live reader lease pins. Removes everything else: unreferenced objects, stale leases and staging leftovers. |

Exit status: 0 on success; 2 when verification fails, `CURRENT` does not verify, a publication conflicts or its commit is unknown; 1 on usage and other errors.

## compact

```text
aprn compact SOURCE DESTINATION [--json] [--config FILE]
```

Deleting an entity below the highest live id leaves a gap, and an arena with gaps refuses `LOAD` and re-ingest. `compact` repairs that by copying (spec ING-04, "repair gaps"). `SOURCE` is opened read-only and never changes. `DESTINATION` must not exist, nor may any of its companions. The new arena and its companions (lineage, provenance log, id map, assertion ledger) are built in the sibling directory `DESTINATION.compacting/`. They take their names only when complete, with the arena last. A process that dies before that leaves the staging directory, or companions without an arena, and never a partial arena at `DESTINATION`. The next run refuses until they are removed. Each live row is copied in ascending id order, so new id *i* is the *i*-th live row. A row keeps its text, its stored vector (never re-embedded), metadata, tags and notes. The index and k-NN graph are rebuilt from that row order with the configured HNSW recipe (`M`, `ef_construction`, `max_layers`, `seed`, `selection`) and `ingest.graph_k`. The dimension, metric and `ef_search` stay the source's.

Relations are split by origin. Curated relations are restored by identity through the map: `Manual` links, and `Original` input relations, which nothing could re-derive. The assertion ledger is copied with them: each assertion keeps its id, actor, rationale and history, its endpoints remapped to the new rows, plus a `compacted-from:` evidence key naming the source assertion. Assertions about rows that did not survive are dropped. Proposal sets and review decisions stay with the source: they score the source's evidence and name its entity ids, so the destination starts without any. Run `aprn propose` over it again. The report counts what was left behind, and a proposals companion already present at the destination is refused rather than adopted. Derived relations (`HNSW`, `Physarum`, `Hallucinated`) are not copied: the rebuild recomputes the neighborhood, and solver or prediction output can be run again. The destination records the source's last representation profile (producer, declared model, normalization), so it accepts appends under the same encoder.

Beside the destination, `DESTINATION.map.jsonl` holds one line per row: `{"old":E,"new":N,"passage":KEY,"source":LABEL}`. The passage key and source label come from the source's lineage companion; both are empty when it had none. The destination's own lineage records the compaction as one run. A failure removes everything it wrote. `--json` prints the counts: `rows`, `gaps`, `relations_restored`, `assertions_copied`, `proposal_sets_left`, `decisions_left`, `relations_rederived`, `tags_restored`, `notes_restored`, `producer`, `model` and `map`.

## analyze

```text
aprn analyze FILE [-o MAPPING.toml]
```

Reads a data file, not an arena. It samples the first 1,000 rows, widens each column's type Int → Double → String as values demand, classifies every column, and prints a summary. With `-o` it also writes the mapping TOML that [`ingest --mapping`](#structured-fields) consumes; without it, the TOML follows the summary on stdout. Inputs use the same extension-based readers as ingestion. JSON arrays of numbers are embedding candidates, and so are CSV cells that ingestion reads as vectors (bracketed `[a, b, c]`, or two or more numbers separated by `;`, `,` or spaces); the first 100%-unique column whose every value is an integer or a UUID becomes the primary key (a unique column of names or prose is not a key); the longest-average String column becomes the text column; String columns strictly below 5% distinct values are categorical; the rest are metadata. Only per-column aggregates are kept in memory.

## link

```text
aprn link PATH A B [--weight W] [--rationale TEXT] [--op-id ID]
```

`link`, `unlink`, `delete`, `tag`, `note`, `edit-meta` and `review` end their message with one line naming what they changed and how long it lasts (spec PRD-04). For example, a note gives `effect: changes entity 2's annotation only (no relation, text, vector or tag); lasts in the arena: notes are appended, never replaced`. An outcome that changed nothing has no effect line. `review --json` gives the same as an `effect` object with `object` and `lifetime`.

Adds an undirected `Manual` edge between entities A and B, both directions, and records why as an **assertion** in `PATH.assertions.jsonl` (spec GRA-04): its id, both endpoints as `entity@incarnation`, the type, weight, actor (`cli`), `--rationale` and time. The command prints the assertion id. `--weight` (default 1) must be positive and finite; the stored length is `1/(1+weight)`.

A link on a pair that already has the `Manual` relation is a second, independent assertion of it, not a no-op: the graph keeps one relation, and its weight is the maximum weight of its active assertions. `--op-id` makes a retry safe: the same id again prints the recorded assertion and changes nothing, and the same id for a different link is refused. A relation that was present before any assertion was recorded (a legacy link or an ingested one) first gets a placeholder whose origin is `unrecorded`, so withdrawing the new assertion leaves it in place. A manual link sits over a derived edge of the same pair: it becomes the visible relation and the derived one is kept underneath, so `aprn unlink` brings it back. Every successful operation appends one line to the [provenance log](../guides/operations.md#curation-and-the-provenance-log), with the assertion id.

## unlink

```text
aprn unlink PATH A B [--type TYPE | --all]
aprn unlink PATH --assertion N [--reason TEXT]
```

Removes the `Manual` relation between A and B (the one `aprn link` adds), both directions, and rewrites the store. Its active assertions are withdrawn and named in the message. A derived relation on the same pair stays and becomes visible again. `--type` removes a different single relation (`Original`, `HNSW`, `Hallucinated`, `Physarum` or `Manual`); `--all` severs every relation on the pair, of every type, and withdraws every assertion on it. With nothing to remove it reports nothing changed.

`--assertion N` withdraws one assertion. Its relation stays while another active assertion supports it, at the largest weight left; withdrawing the last one removes the relation. An assertion already withdrawn is refused. An assertion whose endpoint row was deleted or recycled supports nothing; withdrawing it retires it and changes no relation. `--reason` is recorded with the withdrawal. Logged with the type, the assertion id where one was named, and the number of half-edges severed. See the [provenance log](../guides/operations.md#curation-and-the-provenance-log).

## relations

```text
aprn relations PATH A B [--json]
```

Read-only. Lists each relation type present between A and B: direction, weight, whether it is the visible one, and the ids of the active assertions that support it. A relation with none says `origin not recorded`: it was derived (k-NN, ingest) or predates the ledger. Then the full history of assertions on the pair, any state, with actor, time, rationale and end reason; then any disagreement between the ledger and the store. An active assertion whose relation is absent (the process stopped between recording it and publishing the store) is `unmaterialized`, and one naming an earlier row with the same id is `stale-endpoint`; neither counts as support. Accepted proposals on the pair whose acceptance grants `assert` follow as reviewed assertions, with reviewer, time, reason and evidence. They are not relations of the corpus; an acceptance with only `navigate` or `rank` is not listed. `--json` prints `relations`, `assertions` (with each one's stable `assertion:` key), `issues` and `reviewed_assertions`.

## propose

```text
aprn propose PATH [--method M] [--max N] [--threshold X] [--seeds E,E | --pairs E-E,...]
             [--witnesses N] [--max-work N] [--max-paths N] [--expires TIME] [--op-id ID] [--json]
```

Scores missing links over the **committed evidence** and records the result as an immutable **proposal set** in `PATH.proposals.jsonl` (spec Part 10, store P). Nothing in the graph changes, and the arena opens read-only. A proposal is a candidate for review, not a relation. `--method` is any [PREDICT method](../CQL_USAGE.md#predict) (default `ch3_l2_v1`); `--max` (default 100) and `--threshold` (default 0) bound the output; `--seeds` scores pairs within two or three hops of those entities, `--pairs` rescores exactly the listed pairs; `--max-work` and `--max-paths` bound the scan as in `PREDICT`. A scan stopped by a limit records nothing. Each proposal records its endpoints and up to 32 witness paths as `entity@incarnation` (more with `--witnesses`). Each proposal also lists its **independent roots**: the [evidence families](../design/algorithms.md#evidence-families) of its internal witness rows, other than the endpoints' own families. A witness without recorded provenance adds none. A proposal with no root is printed `(no independent root)` and is not eligible for automatic use. A reviewer can still accept it. Hypotheses already in the graph (`Hallucinated` relations, even committed ones) are never read as evidence.

The set id is `pset:` and 16 hex digits of a digest over the method, universe, limits, status, the evidence digest and every proposal. Actor, time and generation are left out. The same request over the same evidence therefore names the same set. It is recorded once, and repeats print `already recorded`. A pair that already has a standing decision (in review, accepted, rejected or suspended) with the same independent roots is **held back** and listed with that proposal and its state, so a reviewer never sees it twice. Held-back pairs count against `--max`. A new independent root, a revocation or an expiry lets it through again, naming the earlier proposal as `prior`. A copied source joins its original's family. It can add paths and raise the score, but it adds no root, so it cannot reopen a rejection. `--expires` (ISO-8601, UTC) makes undecided proposals expire at that time.

## proposals

```text
aprn proposals PATH [--set ID] [--state STATE] [--json]
aprn proposals PATH --show PROPOSAL [--json]
aprn proposals PATH --check [--apply] [--json]
aprn proposals PATH --overlay [--budget N] [--json]
```

Lists the proposal sets, each proposal with its state now, and marks a set whose evidence has changed since it was scored. `--state` filters (`proposed`, `in_review`, `accepted`, `rejected`, `suspended`, `revoked`, `expired`). `--show` prints one proposal: witnesses, independent roots, `prior`, and every decision with revision, actor, time, reason and `valid_until`.

`--check` lists accepted proposals whose **roots** are missing: an endpoint deleted or recycled, the pair now related by evidence, or no recorded witness path left whole (a witness row gone, or a step no longer an evidence relation). When the scan counted more paths than it recorded, the pair is rescored under the set's method first, and a positive score means unrecorded paths still stand. `--apply` suspends them, recorded as actor `system` with the reason. `aprn delete` does this by itself.

`--overlay` shows which accepted proposals the inferred overlay admits under the EVO-02 budget: at most min(`--budget` (default 64), ⌊0.05 m⌋, free pairs) links over a baseline of m evidence edges, and at most min(4, ⌈0.1 d⌉) at a node of degree d. Candidates are taken by score, ties by relation key, and each gets a reason when refused. On the 22-edge field notes the budget is 1. On an 11-edge chain it is 0.

## review

```text
aprn review PATH PROPOSAL --to STATE [--reason TEXT] [--evidence TEXT]... [--expect-rev N]
            [--op-id ID] [--valid-until TIME] [--actor NAME] [--grant navigate,rank,assert] [--json]
```

Appends one decision to the proposal's history (spec EVO-01). The allowed moves are proposed → in_review or expired; in_review → accepted or rejected; accepted → suspended, revoked or expired; suspended → in_review or revoked. Rejected, revoked and expired are final. Accepting, rejecting and revoking need `--reason`; `--evidence` may repeat. `--expect-rev` refuses the decision when another one was recorded since the reviewer read the proposal (`stale revision`), so two reviewers cannot both win. `--op-id` makes a retry safe: the same id and target print the recorded decision, and the same id for anything else is refused. Accepting, and reopening a suspended proposal, check its roots at write time. `--valid-until` bounds an acceptance, after which it reads as expired. An undecided proposal past its set's `--expires` must be recorded as expired before anything else. An acceptance is never a relation of the corpus: it writes no relation and supports no later prediction.

`--grant` names what an acceptance authorizes (spec ID-03). Granting one authorizes none of the others:

- `navigate`, the default, shows the pair as a reviewed association through the overlay budget, and `APPLY accepted` may apply it on a branch.
- `rank` makes the pair a ranking feature: it counts as support in `SEARCH`/`NEAREST … rerank=approved`, while the endpoints are still the rows that were accepted.
- `assert` displays it as a reviewed assertion in `aprn relations`. It needs `--evidence`, the reviewer's own: the witness paths that make two passages worth reading together cannot establish that one entails the other.

Grants are recorded with the acceptance. They are given only by an acceptance, and none is in force while the proposal is suspended, revoked or expired; reopening and accepting again sets them anew. An acceptance recorded before grants existed reads as `navigate`, which is what acceptance meant then. `--json` reports the `grants`.

## delete

```text
aprn delete PATH ID
```

Deletes an entity: severs every half-edge touching it, clears its tags, notes and metadata references, removes it from the session index, marks its HNSW node retired (no later search returns it, even if the id is reused) and rewrites the store in place. Surviving entities keep their entity IDs; node IDs shift down by one. The same session accepts further operations afterwards. Deleting the last entity of an arena is refused. An accepted [proposal](#propose) that loses its roots with this row is suspended at once, and the message names it. Logged with the severed count in the [provenance log](../guides/operations.md#curation-and-the-provenance-log).

## retract

```text
aprn retract PATH SOURCE [--dry-run] [--json]
```

Retracts a source (spec Part 10, "Forgetting without rewriting history"). `SOURCE` is the 64-hex stream digest or revision that [`aprn cite`](#cite) reports. The source's passages are the live entities whose lineage names it, which includes copies ingested from an identical stream.

The report is the reverse dependency index:

- the passages;
- the committed half-edges touching them;
- the active assertions on them;
- the accepted proposals that use one of them as an endpoint or a recorded witness.

`--dry-run` only reports. Otherwise each passage is [deleted](#delete), which retires its assertions and suspends any acceptance left without a whole witness path. Every recorded decision stays in its ledger, rejections included, so a later scan cannot propose a dismissed pair again under an unchanged lineage.

Exit 1 when no live passage comes from the source.


## plan

`aprn plan --passages N --dim D` estimates, before ingestion, what a corpus needs (spec Part 19, "Capacity planning"). Its options:

- `--text-bytes T`, or `--bytes-per-passage B` (default 600);
- `--metadata-bytes X`;
- `--M 16`, the HNSW upper degree;
- `--arcs A`, directed traversal arcs (default 20N);
- `--workers W`;
- `--entity-capacity C` (default 1,048,576);
- `--size-mb S`, an arena size to check;
- `--json`.

It prints the spec's planning table, in decimal MB:

- vectors, 4Nd;
- v1 layer-zero slots, N(16+8M);
- v2 rows, 104N;
- the projection, 8(N+1)+16A;
- visitation arrays, 4NW;
- the text, T.

Then it checks the v1 arena regions with the arena's own layout: the entity bitmask (rows, not room), the dense component arrays, the HNSW node entries and upper pool, the edge-store reservation, and the blob heap. The blob heap holds the vectors, the text, the 16-byte offset rows and the metadata, one page short of the backup superblock. For a given size it reports the limiting region, and it finds the smallest viable size in MiB, up to the 67108864 MiB arena ceiling. When `--size-mb` does not fit, or no size up to the ceiling fits, the exit code is 4; the text output then says why (`No arena size fits: ...`), and `--json` gives the reason in `no_fit` (null when a size fits). More passages than the entity capacity has rows fit no size. Sizes, counts and products saturate at 2^64 − 1 instead of wrapping. `--size-mb` above the ceiling, `--entity-capacity` above 2^40 and `--M` outside 2 to 127 are refused (exit 1).

The plan covers one ingest. A later append repacks vectors and texts into the heap, so leave headroom. The entity capacity advertised by the bitmask cannot promise vector room.

Component arrays are sized by entity capacity, not passage count. With the default capacity, the metadata references alone need 16 MiB of dense space. When an arena is too small for them, `aprn ingest` still stores the metadata, but it cannot attach it to the passages. It says so: "Warning: metadata of N passages has no reference".

## exposure

`aprn exposure <path> record|report|forget` keeps the exposure record of spec Part 18, "Feedback with an exposure record". The record lives in its own file, `<arena>.exposures.jsonl`, apart from the evidence. Nothing in it becomes a passage, a relation or memory.

```sh
aprn cql --dialect 2 -f notes.aprn --log-exposure --json 'PACKET "why is the sea salty" budget=2000 task="t-7"'
aprn exposure notes.aprn record exposure:<hex> --action used --result pass --passage passage:<hex> --task-version v3
aprn exposure notes.aprn report --json
aprn exposure notes.aprn forget --task t-7
```

- `record <exposure>` appends what followed a showing:
  - `--action`: used, cited, ignored or opened;
  - `--result`: pass, fail, or none for a null outcome;
  - optionally `--passage`, which must be a passage the showing included or skipped (without it, the action concerns the packet as a whole);
  - `--task-version`;
  - `--source`: independent (the default) or assertion. A model's own assertion is recorded as such and counts as no independent source.

  An outcome for an unknown showing, or for a passage the showing never had, is refused with exit 1.
- `report` summarizes each passage: how often it was shown or skipped, its mean position, its actions, its independent pass, fail and none counts, and its assertions.
- `forget --task T` removes every showing of the task and the outcomes that answer them, rewriting the file.
## tag

```text
aprn tag PATH ID [TAG...]
```

With tags, replaces the entity's whole tag list. A tag cannot start with `--`: such an argument is taken as a mistyped option and refused, and the list is unchanged. Without tags, prints one tag per line, or `(no tags)`. See the [provenance log](../guides/operations.md#curation-and-the-provenance-log).

## note

```text
aprn note PATH ID [TEXT...]
```

With text, appends one note to the entity's notes. Without text, prints them numbered, or `(no notes)`. Each append is logged in the [provenance log](../guides/operations.md#curation-and-the-provenance-log).

## edit-meta

```text
aprn edit-meta PATH ID JSON
```

Replaces the entity's metadata with the JSON object given (must parse and be an object). Stored compact; read it back with `cql`. Logged with the compact dump in the [provenance log](../guides/operations.md#curation-and-the-provenance-log).

## pipeline

```text
aprn pipeline STEPS.toml [--config FILE]
```

A steps file describes a chain over ONE arena. Top-level keys: `arena` (default `output.aprn`), `create` (default true) and `graph_k` (default 10); then one `[[step]]` table per step with a required `action`. Steps run in order, each prints a `[pipeline] step i/N` progress line, and a failing step stops the chain with exit status 1.

```toml
arena = "notes.aprn"
create = true
graph_k = 6

[[step]]
action = "ingest"          # required: input = FILE|DIR|-
input = "docs.jsonl"
provider = "stub"         # stub | file | external
dim = 8
chunk_size = 64
chunk_overlap = 64
graph_k = 6
threads = 1
emodel = "bge-small"      # provenance record, as `ingest --emodel`
embeddings = "vectors.bin" # file provider
command = "enc --server"  # external provider
hnsw = { M = 8, ef_construction = 64, ef_search = 24, max_layers = 4, seed = 7 }

[[step]]
action = "index"          # ef_search = N — the runtime knob
ef_search = 32

[[step]]
action = "edges"          # k = N (default: top-level graph_k) — kNN rebuild
k = 5

[[step]]
action = "info"           # the `info` output, read-only

[[step]]
action = "analyze"        # query = "STATS" or queries = ["STATS", ...]
queries = ["STATS", "NEAREST 0 k=3"]

[[step]]
action = "export"         # path = "-" (stdout) or a file; format = json | csv
path = "notes.export.json"
format = "json"
```

Semantics worth knowing:

- The `ingest` step mirrors [`ingest`](#ingest): configuration defaults first (`ingest.*`, `[hnsw]`), then the step table. A nested `hnsw` table overrides each present key, canonical names only (`M`, `ef_construction`, `ef_search`, `max_layers`, `seed`). Construction-time parameters apply when this run creates a **fresh** index; `ef_search` is the runtime knob the `index` step can adjust later.
- The `ingest` step merges into an arena that already holds a populated HNSW index: this run's chunks are appended, the canonical vector block is repacked, and the texts and graph are rebuilt around the earlier runs, so their vectors and HNSW hits stay findable — the run reports its own counts, then the arena totals after the merge. The step is refused, before anything is written, only when earlier `DELETE` calls left the live entity ids non-contiguous — the same arena a CQL `LOAD` refuses.
- `create = false` turns a missing arena into an error instead of creating it.
- `index`, `edges`, `analyze` and `export` open the arena through a session and need a populated index — run `ingest` first in the chain, otherwise the step errors.
- The `export` step is [`export`](#export) as-is: `node_id`, `entity`, `degree`, `text` node rows, plus the optional `community` and `x`/`y` columns under the same presence rules as the main command. The Python layer (`apeiron.pipeline.Pipeline`, the same steps schema through `from_toml`) exports the same columns; see [ingestion](../guides/ingestion.md#programmable-pipelines).
- Unknown step keys are tolerated; a wrong-typed value — including inside the `hnsw` table — fails the step. The only command-line option is `--config`.

## aprn-viz

```text
aprn-viz [SNAPSHOT] [--config FILE] [--width N --height N] [--connect PATH] [--reduce-motion] [--high-contrast] [--check] [--help]
```

The graphical graph viewer — a companion binary beside `aprn` in `build/bin`, not an `aprn` subcommand. It opens an SDL3 + Dear ImGui window over a graph snapshot: nodes colored by community, edge types styled, drag to pan, wheel to zoom, click to select. The layer is gated behind `APEIRON_BUILD_VIZ=ON` at configure time; see [build flags](../guides/build.md#configure-the-build) for the rest of the build configuration.

| Option | Default | Effect |
| --- | --- | --- |
| `SNAPSHOT` | demo graph | Snapshot file to render; a second positional replaces the first |
| `--config FILE` | see [Configuration](#configuration) | TOML file whose `[viz]` section configures the window |
| `--width`, `--height` | `1280 × 800` | Initial window size in pixels; the window stays resizable |
| `--connect PATH` | unset | Attach to a running engine's IPC socket for the [live view](#live-view-over-ipc); an unreachable socket falls back to the file snapshot |
| `--check` | off | Render exactly one frame and exit — the smoke test below |
| `--help`, `-h` | off | Print the usage line and exit 0 |

### Snapshots

A snapshot carries one graph, frozen: per node its id, community, sheaf score, layout position, degree, label, snippet and — when the source session carried one — an embedding vector; per edge its endpoints, weight, conductivity, length and type (`Original`, `HNSW`, `Hallucinated`, `Physarum`, `Manual`). When it was exported with `persistence=true` or `mapper=true`, it also carries the session's `HOMOLOGY` barcode or `MAPPER` skeleton and the statement that produced them, which the Mapper panel shows ([EXPORT SNAPSHOT](../CQL_USAGE.md#export-snapshot)). MessagePack is the compact form, JSON the readable one, and the extension picks the reader — a path ending in `.json` loads as JSON, anything else as MessagePack. The conventional names are `snapshot.aprn-snap` and `snapshot.aprn-snap.json`. A truncated or corrupt file reports its reason on standard error and exits 1. Apeiron writes snapshots, graph and query exports, schema mappings and bundle files whole: it writes them beside their target and renames them over it. So a viewer never reads a half-written file, and a write that cannot finish leaves the previous file as it was.

Produce one from an arena, then view it:

```sh
./build/bin/aprn cql -f notes.aprn 'EXPORT SNAPSHOT INTO "notes.aprn-snap"'
./build/bin/aprn-viz notes.aprn-snap
```

`EXPORT SNAPSHOT` and its `format=json`, `layout`, `persistence` and `mapper` flags are covered with the [CQL command](../CQL_USAGE.md#export-snapshot). The export embeds layout positions by default; `aprn-viz` computes a layout itself when a snapshot carries none.

A snapshot also records which events its history holds: the sequence numbers of the first and last event, and whether earlier events existed that the bounded window left out. The viewer states its origin in the status window, for example `File snapshot · captured at 2026-12-14 03:10:00 UTC`. The replay pane shows where the history starts: `Showing changes since #401; earlier history was not kept`, or `Complete history from #1`. A file written before these fields existed shows `History not recorded in this source; earlier changes are unknown`. An empty event list in such a file says nothing about what happened before the capture. Scrubbing back plays the window from its start. The viewer rewinds the current state through the events in reverse. An event carries only its new value, so a step is undone exactly only when an earlier event in the window gives the old value. Otherwise the end value is kept, and the pane marks the replay `Partial reconstruction` with the number of inferred values. A removed edge with no earlier add comes back with weight 0.

### Live view over IPC

A frozen file is one way to feed the viewer; the 9c IPC layer is the other. The engine side adds no CLI flag — [`aprn tui -f PATH`](#tui) picks up the `[ipc]` section of its config file (no other command listens): `enabled` (default `false`) turns the listener on, `socket_path` (default `"/tmp/aprn-{pid}.sock"`; `{pid}` expands to the engine's process id) says where, and `max_clients` (4), `buffer_size_kb` (1024) and `heartbeat_interval_ms` (5000) size the serving. The walkthrough's [IPC table](../../USAGE.md#7-open-the-graph-visualizer) spells out the meanings.

The viewer does not read `[ipc]`; the socket comes only from `--connect`. With the listener on, `aprn-viz --connect /tmp/aprn-1234.sock` attaches for a live view: one full snapshot on connect, then deltas as the graph changes. The connect snapshot also carries the engine's recent event history — a bounded window — so the replay timeline is populated from the moment of attach. Disconnect and reconnect are clean on either side — closing the visualizer or stopping the engine each leaves the other side consistent — and an unreachable socket falls back to the file snapshot given on the command line. CQL results that travel over IPC are text-only for now.

Viewer commands and the dashboard take turns on the session: a viewer command runs between dashboard events and frames, never during one. Every command gets exactly one reply. It is the result; `busy: …` when too many requests are already waiting; or `cancelled: …` when the engine shuts down before running it. A refused command did not run, and nothing is retried, so resend it if it still matters. Every event is identified by a stream and a sequence number. The engine draws a new stream id each time its listener starts, so sequence 1 after a restart is never mistaken for sequence 1 before it. Each full snapshot names the last event it reflects. The viewer installs it as the state through that event and uses its event tail only for the timeline. It then applies each later event exactly once:

- A repeat at or below the applied sequence is dropped. A repeat whose content differs means the stream disagrees with itself, so the viewer resynchronizes.
- A hole, such as 107 arriving after 105, stops incremental updates. The viewer asks for a fresh snapshot (one heartbeat) and ignores events until it arrives. The replacement covers the gap, and a late 106 changes nothing.
- A different stream id means the engine restarted or was replaced. Comparisons start over from that engine's snapshot.
- An older engine sends no stream id. The viewer then shows `legacy ordering` and does not claim to detect repeats or gaps.

The status window shows the state: `Live · stream … · through #N`, `Resynchronizing · events missing after #N`, `Resynchronizing · engine identity changed`, or `Last live frame (through #N) · reconnecting; read-only`. While resynchronizing, the command bar refuses to send commands and does not queue them for later.

A slow viewer cannot hold the engine back. Each viewer's outgoing queue is limited to four times `buffer_size_kb`. When the queue would overflow, the engine drops that viewer's queued events but keeps command replies, and sends it a fresh snapshot covering everything dropped. Recording, the dashboard and the other viewers are not delayed. A snapshot larger than `[ipc] buffer_size_kb` is sent without node embeddings, and stderr says so. If it is still too large, the viewer is disconnected with a stderr line giving both sizes.

### Demo mode and input

Without a snapshot the viewer renders a deterministic 30-node demo: three communities of ten nodes, ring `Original` edges inside each, an `HNSW` chain between them, plus one `Physarum` edge and one `Hallucinated` link — every edge style on one canvas. The input model is the same either way:

- **Drag** pans the camera; the graph fits the window once at start.
- **Wheel** zooms, anchored on the cursor — the world point under the pointer stays fixed.
- **Click** picks a node; the overlay names it with its community and label.
- **ESC** or closing the window quits.

The 8d panels and the §4.1.5 fit shortcuts are covered in [Panels and fit shortcuts](#panels-and-fit-shortcuts).

The overlay in the corner shows the snapshot's source, the node and edge counts and the current zoom.

### Panels and fit shortcuts

Three panels and a set of §4.1.5 fit shortcuts came with the 8d app wiring. The 9a persistence panel and the 9b Mapper skeleton join the docks, the 9b flow overlay rides the canvas, and the 9c embedding strip extends the inspector:

- **Inspector** docks the right side: the selected node's community, label, degree, sheaf score and snippet, its embedding as a Viridis heatmap strip when the node carries a vector (an honest no-data line otherwise), its neighbors as a clickable table, and actions that run as CQL ("Run Physarum from here" runs `PATHFIND`, "Check consistency" runs `CONSISTENCY`). Attached to a live engine, "Pin as route origin" and "Inspect on branch" send `:inspect NODE [pin ORIGIN]`; the reply fills a "Branch inspection" section with exactly the lines the terminal's `:inspect` prints (edit scope, witnesses, exclusion, the route rationale against the baseline). A file snapshot has no branches, so the action says it needs a live engine.
- **Command Bar** docks the bottom: one CQL statement at a time against the loaded snapshot, results in a shared output area, and node ids in results clickable (they select the node in the canvas).
- **Lens Controls** gathers the layout knobs: `repulsion (0 = auto)`, `gravity`, `temperature (0 = auto)`, `min temperature` and `iterations` sliders bound directly to the layout parameters, plus the exact-Fruchterman-Reingold/Barnes-Hut radio and its θ slider (`0.0` = exact FR, disabled while FR runs). **Re-layout** reruns the progressive layout with the current settings; **Reset** restores the defaults without relayouting.
- **Persistence** reads the loaded graph: **Compute from graph** runs persistent homology on demand over the graph as a flag complex (a pair with no edge never enters), a minimum-persistence slider hides the short-lived intervals, and a diagram/barcode toggle switches between the persistence diagram and the barcode view. Clicking a point or a bar highlights that feature's nodes and edges on the canvas — a bright yellow halo ring around each node and a thick yellow edge overlay, visually distinct from the selection border and the hover halo; the highlight rides the canvas zoom ladder and clears in the far-overview band where no individual node is drawn.
- **Flow overlay** (§4.4): running `PATHFIND` — from the command bar or the inspector's "Run Physarum to..." action — paints the canvas with the solve: the Viridis pressure field (warm = high pressure), conductivity-width rivers along the alive edges, animated flow particles riding them, and the primary path drawn bright and thick. The overlay fades out over about five seconds. A solve that stops without a field (`not_converged`, `invalid_input`, or a source and sink in different components) draws no overlay.
- **Mapper** (§4.5): renders the loaded snapshot's Reeb skeleton as draggable, color-graded boxes — each box labeled with its interval index, member count and interval center, its size scaled to the member count, drawn with plain ImGui rather than ImNodes. Clicking a box highlights its member nodes on the canvas; clicking an edge between boxes highlights the members the two clusters share; a snapshot without a skeleton says so honestly (a `MAPPER` run through the command bar reports text only in the visualizer — live skeletons arrive with the IPC wave).

The fit shortcuts:

| Input | Effect |
| --- | --- |
| `F` | Fit the whole graph in the window again — the start-up fit, on demand |
| `P` | Pin a live view for inspection, or resume it. While pinned, later snapshots, deltas and events are buffered unapplied, and the status reads "Pinned at #N · M later changes buffered". Commands wait until you resume. Resuming replays the buffer through the usual order checks; a missing event still triggers a resync. More than 10,000 buffered frames drop the buffer and resync from a fresh frame |
| `L` | Re-run the layout with the current lens settings (the Re-layout button on a key) |
| Double-click a node | Frame that node plus everything within two hops of it |
| `T` | Cycle the theme, dark → light → solarized → high-contrast; the choice is remembered |

`F` and double-click share the subset-fit math: double-click collects the two-hop neighborhood and frames exactly those nodes, centered and padded, leaving unrelated regions off screen.

### Configuration

The viewer reads the `[viz]` section of the file given with `--config`, else `./apeiron.toml`, else `./config/apeiron.toml`; with none of them it runs on the defaults below. An absent key takes its default. A value of the wrong type or outside its [range](configuration.md#value-types-and-ranges) stops the viewer before a window opens, as it stops `aprn`; `APRN_VIZ_*` environment variables override the file (for example `APRN_VIZ_THEME=light`) and are checked the same way. A dash pattern whose `edge_dash_length` plus `edge_dash_gap` is under one pixel draws those edges solid. A theme picked with `T` is remembered in a sidecar file next to the config (or under `~/.config/aprn`) and wins over `theme`.

| Key | Default | Meaning |
| --- | --- | --- |
| `backend` | `"imgui_sdl3"` | Reserved: parsed but unused; SDL3 + Dear ImGui is the only backend |
| `window_width`, `window_height` | `1280`, `800` | Initial window size in pixels; the user can resize; `--width`/`--height` win |
| `target_fps` | `0` | Frame-rate target; `0` follows vsync |
| `theme` | `"dark"` | `"dark"`, `"light"`, `"solarized"` or `"high-contrast"` (black canvas, white text, fully saturated and mutually distinct edge and status colors); `--high-contrast` selects it for one run, over the remembered theme |
| `msaa_samples` | `0` | Anti-aliasing samples; `0` off, `2`/`4`/`8` MSAA |
| `default_layout` | `"fruchterman_reingold"` | Layout algorithm: `"fruchterman_reingold"` (exact, O(N²)) or `"barnes_hut"` (quadtree approximation) |
| `layout_theta` | `0.0` | Barnes-Hut accuracy/speed trade-off; with `barnes_hut`, `0.0` means the built-in 0.8 |
| `layout_steps_per_frame` | `1` | Layout iterations per frame while the layout settles |
| `reduce_motion` | `false` | No-motion mode: the layout settles before it is shown, without a frame budget, so nodes do not drift on screen, and camera moves jump instead of easing. `--reduce-motion` turns it on for one run. A large graph then takes longer to appear |
| `zoom_threshold_overview` | `0.1` | Zoom below which the canvas drops to the overview dot plot |
| `zoom_threshold_labels` | `2.0` | Zoom above which node labels appear |
| `zoom_threshold_detail` | `10.0` | Zoom above which full detail renders — snippets, edge annotations |
| `max_visible_nodes` | `50000` | Node cap beyond which level-of-detail kicks in |
| `max_visible_edges` | `100000` | Edge cap; beyond it only top-weight edges render |
| `edge_width_base` | `1.0` | Base edge width in pixels |
| `edge_width_physarum_scale` | `2.0` | Conductivity-to-width scale for Physarum edges |
| `edge_dash_length`, `edge_dash_gap` | `4.0`, `2.0` | Dashed-edge pattern for hallucinated links, in pixels |
| `node_radius_base` | `4.0` | Base node radius in pixels |
| `node_radius_degree_scale` | `1.6` | Degree-to-radius scale, logarithmic |
| `node_border_width` | `2.0` | Node border width in pixels |
| `node_border_width_selected` | `4.0` | Border width of the selected node |
| `export_format` | `"msgpack"` | Reserved: parsed but unused. `EXPORT SNAPSHOT` picks its format from its own `format=` option |

### The `--check` smoke test

`--check` initialises the video stack, renders exactly one frame, tears down and prints one confirmation line with exit status 0. On a host without a display the init fails with a reason and exit status 1. The snapshot load happens before the check, so pairing both exercises the whole pipeline — file parsed, window opened, frame drawn — without an interactive session:

```sh
./build/bin/aprn-viz notes.aprn-snap --check
```

## Exit status and the demo graph

The normal success status is 0. Missing arguments, many I/O failures and failed CQL results return 1. Check the printed provider, dimensions and counts.

A numeric option reads its whole argument, or the command stops before it opens anything. A whole number is decimal digits only: no sign, space, fraction, exponent or suffix. A real number is a decimal or exponent form, finite. Each must also lie in the option's range. The message names the option, the range and the text given, for example `Error: --dim takes a whole number from 1 to 1048576 (got '-1')`. Before this check, `-k 5x` read as 5, `--threads abc` as 0, and `render -w -1` wrapped to 4294967295 and crashed. The status is the command's own for a bad argument: 2 for `graph`, 1 for the others. An unknown option is refused the same way; a few commands used to warn and go on.

| Option | Range |
| --- | --- |
| `-k` (`query`, `recall`, `graph-quality`), `--neighbors`, `--graph-k` (`graph-quality`) | 1 to 65535 (`--graph-k` from 0) |
| `--ef` (`recall`, comma-separated), `--repair` | 1 to 65535 |
| `--samples`, `--top`, `--compare-max`, `--retain` | 0 to 4294967295 |
| `--seed` | any 64-bit value |
| `--target`, `--repair-below` | above 0, up to 1 |
| `--repair-sample` | 1 to 1000000 |
| `ingest --dim` | 1 to 1048576 |
| `ingest --chunk-size`, `--threads` | 1 to 2147483647 |
| `ingest --chunk-overlap`, `--graph-k` | 0 to 2147483647 |
| `render -w`, `-h` | 1 to 4096 |
| `resize` SIZE_MIB | 1 to 67108864 |
| `link --weight` | above 0, up to the largest float (3.40282347e+38) |
| `plan --dim`, `--M`, `--workers` | 0 to 4294967295 on the command line; the plan then asks for `dim` and `workers` of at least 1 and `M` from 2 to 127 |
| `plan`, other counts | any 64-bit value; `--size-mb` 1 to 67108864 and `--entity-capacity` at most 2^40 in the plan |

The `ingest` ranges are those of the matching configuration keys ([configuration](configuration.md#value-types-and-ranges)).

| Input | `cql` | `tui` | `render` | `shell` |
| --- | --- | --- | --- | --- |
| No arena argument | Demo | Demo | Demo | Demo |
| Explicit path missing | Error | Error | Error | Error |
| Existing file that cannot be opened as a session (no entities, empty index, unreadable) | Error | Error | Error | Error |

A named arena never resolves to other data (spec UX-01). When it cannot be opened, the command exits 1 with the cause: `cql --json` prints a failed result with status `unavailable` and error stage `open`, and the other commands print it on stderr. The demo graph (30 nodes, no vector provider) is used only when no arena is named. `cql` then notes it on stderr and appends `[demo graph: no arena named with -f]` to the result message. The option parsers live in [main.cpp](../../src/main.cpp).
