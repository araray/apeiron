# Operate and troubleshoot an arena

[Documentation](../README.md) · [Storage internals](../design/storage.md) · [Configuration](../reference/configuration.md)

## Size a new arena

Three budgets can fill independently. The entity capacity controls ID slots. It does not guarantee enough room for equally many vectors or index entries. After fixed metadata, a new arena allocates approximately half the remaining bytes for dense columns, one fifth for HNSW and three tenths for blobs.

For `N` chunks of dimension `D` and `T` bytes of **post-chunking** text, allow at least the following.

| Budget | Estimate |
| --- | --- |
| Blob heap | `N × (4 × D + 16) + T` bytes for one ingest |
| Layer-zero HNSW entries | `N × (16 + 8 × M)` bytes, plus 256 bytes for the header and space for upper layers |
| Dense topology column | `16 × entity_capacity` bytes, plus alignment |
| RAM | Input documents, copied chunks, graph adjacency, HNSW work buffers and algorithm scratch |

For 50,000 chunks, 384 dimensions and 400 text bytes per chunk, the blob alone takes 97,600,000 bytes (about 93.1 MiB). This exceeds the roughly 76.8 MiB blob budget of a default 256 MiB arena. At 512 MiB, the blob budget is around 153.6 MiB. Check the other regions too.

Save a TOML file for the build. Leave headroom for overlap, additional columns and larger-than-expected text.

```toml
[arena]
size_mb = 512
entity_capacity = 100000

[ingest]
embedding_dim = 384
chunk_size = 512
chunk_overlap = 64
graph_k = 10
```

## Verify a build

1. Record the input revision, order, model, exact provider command, TOML, CLI options and `aprn doctor --json` (build revision, SIMD backend, configuration sources).
2. Compare documents and chunks against the source. More chunks than documents can be normal. Check that entities and indexed rows match the intended chunk count.
3. Run `aprn info FILE`. Check the index, dimension, region usage and vector base. A nonzero base is valid.
4. Reopen in a separate process with `aprn cql -f FILE --config CONFIG STATS`. Confirm the node count. Inspect stderr for demo fallback.
5. Query a known passage with the same encoder. Check returned **text** and spot-check a raw vector before trusting rankings.

## Parallel ingestion

`aprn ingest --threads N` (or `ingest.threads` in TOML) splits the CPU-heavy stages — chunking, embedding and the HNSW searches that build the kNN graph — across N worker threads, while every arena write stays on one serialized merge thread. The written arena content is identical to a sequential run of the same input, which makes `--threads` safe to add to a recorded build recipe. Between any two separately created arenas only the superblock creation timestamp and its checksum differ, so zero those bytes before comparing arena files byte-for-byte. Providers that spawn external processes (`--embed-cmd`) or read a matrix file (`--embeddings`) are not parallelized and keep every call serialized. N is clamped to hardware concurrency, 16 at most, and `--threads 1` runs the historical sequential path.

## Rebuild and recovery

A writable mapping can change the arena before a command finishes. `flush` requests synchronization of mapped bytes. `LOAD`, `INSERT`, the session route of `ingest` and the relation operations (link, unlink, delete, retraction) run under a [rollback journal](../design/storage.md#write-journal): a failure rolls the arena back, and a crash leaves the journal for the next writable open to apply. Other in-place commands have no rollback, and there is no CLI repair command. An edge store whose records fail verification is withheld rather than rebuilt: the session shows zero edges, prints the first failing record, and refuses every write that would overwrite the store, so the records stay available for recovery. See [store states](../design/storage.md#store-states). The superblock itself is copy-on-write: each flush writes the data, then a checksummed backup superblock with a bumped epoch, then flips the primary, so an interrupted flush leaves at least one valid copy and the next open selects it.

- Keep one writer. Writable sessions and `aprn ingest` enforce this through `<arena>.lock` beside the arena's canonical path (symlinks resolved) and a lock on the file itself; a second writer is refused (open it read-only, or close the first). A hard-linked arena is refused writable under every name: copy it instead of linking it. A reader (any read-only open) and an in-place write (`LOAD`, `INSERT`, the later batches of `--checkpoint-every`) exclude each other through `<arena>.readers`: whichever comes second is refused and can be retried, so a long-lived read-only session (a dashboard, an MCP server) holds off in-place writes until it closes. Leave the `.lock` and `.readers` files in place: they are empty and reused. Stop writers and close active mappings before copying a dataset. Preserve the original until a replacement passes the checks above.
- Upgrade readers before writers. Any edge-store save by this build stamps format version 3 ([publication of the edge store](../design/storage.md#publication-of-the-edge-store)). Earlier builds cannot read it, but their command-line tools do not fail: they print `Unsupported arena version` on standard error and exit 0 with an unrelated demonstration graph. So exit status alone does not show the hazard. Upgrade every consuming binary first, pin consumers by revision rather than by version string, and have a consumer check the corpus identity it expects (`aprn graph info`, the `corpus:` of a result). A copy of an arena that an older tool still has to read must be taken before this build writes to it.
- For a different model, dimension, corpus or chunking strategy, build a separate file. Reusing a path is not a clean rebuild: `ingest` merges the new rows into what is already there, and `index` publishes a new canonical vector base.
- After an interrupted build, retain the input and logs. Use `info` for diagnosis, then restore a known-good copy or repeat the build at a fresh path. Avoid `init` as a repair operation.
- A larger mapping does not redistribute an existing header's region budgets. `aprn resize PATH SIZE_MIB` grows the **blob heap** in place and safely refuses a shrink that would clip anything. To grow a full dense or HNSW region, rebuild with a larger configured size. `aprn compact SRC DST` copies the live rows of an arena with deleted-id gaps into a new dense arena and writes an old-to-new id map ([compact](../reference/cli.md#compact)).

For a private snapshot of the finished [tutorial arena](../../USAGE.md), after exiting the dashboard, use a fresh destination.

```sh
backup=$(mktemp -d)
cp "$arena" "$backup/notes.aprn"
cmp "$arena" "$backup/notes.aprn"
"$aprn" info "$backup/notes.aprn"
```

## Back up and restore a collection

A sealed snapshot (`aprn migrate`, `export --format v2`) carries rows, text, vectors, evidence, metadata, the profile and identity. It does not carry curated relations, tags, notes, assertions or proposal sets. A migration that passes every comparison has therefore checked the rows, not the curation. Keep the format 1 arena, which holds the tags and notes, and its companion files (`.lineage.jsonl`, `.assertions.jsonl`, `.proposals.jsonl`) as the backup of a curated dataset, and run `aprn migrate --strict` where a sealed file must be complete: it refuses a source with curation the format omits. The report's `capabilities` list (`carries`, `omits`, `strict_refuses`) states the scope ([migrate](../reference/cli.md#migrate)).


A format 2 [collection](../reference/cli.md#collection) generation is immutable and content addressed. Back up a named one, not whatever `CURRENT` happens to be at the time:

```sh
aprn collection branch "$coll" backup-2026-12           # name the root to keep
aprn collection export "$coll" --branch backup-2026-12 --out backup.aprn
aprn verify backup.aprn --full                           # every section and object digest
```

Restore into an empty location and check it before selecting it:

```sh
aprn collection init "$restore"                          # refuses a non-empty directory
aprn collection publish "$restore" backup.aprn --op restore-2026-12 --expect-empty
aprn collection verify "$restore" --full                 # assembles and digest-checks every object
aprn collection export "$restore" --out check.aprn && cmp backup.aprn check.aprn
```

Export reproduces the published file byte for byte, so `cmp` compares the restored generation with the backup's manifest and every section. No command runs queries on a format 2 file yet. Until one does, run your probe queries on the format 1 arena the snapshot came from, before you retire it. Exercise this restore before relying on the backup.

What survives which failure:

- **Process termination** (a kill, a crash, an out-of-memory exit). This is tested.
  - The journal tests stop a child process at each write boundary and check that the next open rolls back or replays to the same bytes.
  - The collection tests inject a failure at each publication step (after the objects, after the manifest, at the root replacement) and check that the previous generation stays selected and readable.
- **Power loss or a kernel crash.** This rests on the storage device honouring `fsync` and is not tested; no process-kill campaign can test it.
  - The journal and collection writers sync each file and its directory before the step that depends on them.
  - A publication whose final directory sync fails reports `commit_unknown` instead of success (see [troubleshooting](#troubleshooting)).
  - A format 1 arena relies on `msync` of its mapping and on the [copy-on-write superblock](../design/storage.md#copy-on-write-publication): an older valid header can be recovered, but payload pages already overwritten in place cannot be rolled back.

## Curation and the provenance log

The curation commands — `link`, `unlink`, `delete`, `tag`, `note` and `edit-meta` — mutate an arena in place. Every successful operation appends exactly one JSON line to `PATH.log`, a sibling of the arena:

```json
{"op":"link","entity":3,"args":{"a":3,"b":7,"weight":1,"assertion":12},"timestamp":"2026-12-12T10:00:00Z"}
```

The `op` field names the command, `entity` is the target entity ID, `args` carries the operation's arguments, and `timestamp` is UTC. The log is append-only and never rewritten; removals and deletions are recorded there, so the arena plus its log together tell the whole story. Ingestion is not a curation command, but an ingest that merges into an occupied arena appends an `ingest` line and a CQL `LOAD` a `load` line; the first ingest into a fresh path writes none.

Each mutation commits only what it names. Notes, tags and metadata edits write their own field and leave the edge store alone. Links, unlinks and deletes apply their change to the arena's committed relations and rewrite the edge store in place (no tombstones, no stale rows). Links that `PREDICT` or the automata added in the same session, and conductivities `PATHFIND` changed, stay in that session's working graph: a later curation command does not save them. Reopening the arena returns the committed relations exactly. Entity IDs of survivors never change; deleting an entity severs its edges, drops its tags, notes and metadata, and shifts the graph node IDs of later entities down by one.

A link also records an assertion in `PATH.assertions.jsonl`: who linked the pair, why and when, with the entity incarnations it was about. Several assertions can support one relation; withdrawing one (`aprn unlink --assertion N`) leaves the relation while another supports it. `aprn relations PATH A B` shows them, and `aprn doctor PATH` reports whether the ledger agrees with the graph ([storage](../design/storage.md#assertions-behind-a-relation)).

Proposals and review decisions live in `PATH.proposals.jsonl` ([storage](../design/storage.md#proposals-and-review-decisions)). An acceptance there writes no relation. `aprn doctor PATH` counts the accepted proposals and those that lost their roots, and `aprn proposals PATH --check --apply` suspends the latter.

Keep the `.log`, `.assertions.jsonl` and `.proposals.jsonl` files with the arena when copying or backing up a curated dataset; the arena itself does not record provenance. Keep `PATH.lineage.jsonl` as well: it holds each passage's source and byte range ([lineage](ingestion.md#trace-passages-to-their-sources)), and citations become `unknown` without it.

## Tune retrieval

Measure answers and latency together, but report them apart. `aprn recall PATH --ef 16,32,64,128` compares the index's top k with exact neighbors under the same metric on sampled in-corpus queries. It excludes self matches and ranks ties by entity ID. For each beam it reports recall@k, the work done and a witness for the worst miss, with latency on a separate line. `aprn query --exact` answers single queries the same exhaustive way. A beam at least as large as the index is always exhaustive.

Change one variable at a time. Start with the search width: `aprn recall PATH --ef 50,100,200,400,800 --target 0.95` measures recall@10 and latency per width on this arena and names the smallest width that reaches the target; `--write` stores it with the index. The default width of 50 is low for large collections: on 100,000 uniform 128-dimensional vectors it gave recall@10 of about 0.33, and 0.95 needed a width near 1,600. Then try `hnsw.ef_search` on `query`. Larger beams can improve recall at additional cost. Vary `M` or `ef_construction` by rebuilding. Measure `NEAREST` separately because its graph bonus changes ordering. `graph_k` sets how many neighbors ingestion links per passage; reopening a file loads the stored graph, so compare densities by ingesting at fresh paths. The [published runs](../../benchmarks/BENCHMARKS.md) use synthetic data. See [methodology](../../benchmarks/README.md) before comparing numbers.

## Ask questions in natural language

`aprn ask PATH "QUESTION"` hands the question to the Python NL agent, which builds the arena's schema context, translates the question to one CQL statement, executes it and answers in plain language. A rejected statement is retried with the executor's exact error text for up to three attempts before the agent reports failure honestly. The same path serves the shell through its `:ask QUESTION` escape. A line that fails CQL parsing stays a parse error and is not routed to the agent. Real questions need an llmcore provider; setting `APRN_AGENT_CQL` to a statement runs it canned, with no model, for offline checks. See [ask in the CLI reference](../reference/cli.md#ask) and the [agent README](../../bindings/python/apeiron/README.md).

## Troubleshooting

| Symptom | Likely explanation | Next check |
| --- | --- | --- |
| Unexpected 30 nodes | Demo fallback | Confirm the path, `info` output and nonempty index. |
| `No text chunks produced` | No matching fields or empty extraction | Inspect the JSONL key or CSV header. Run `pdftotext -layout input.pdf -` for PDF. |
| `Embedding failed at chunk` | Wrong row count, width, exit status or protocol | Run the encoder alone. Check for stray stdout and verify the frame length. The run's vector blobs are rewound, so the message ends with "the arena is unchanged". |
| Results look random | Stub, hash fallback, mismatched model or preprocessing | Look for a `FIXTURE` badge on the results and `fixture: yes` under `Profile` in `aprn info`. If neither appears, verify the encoder on both sides with a known sentence. Recovery: restore the encoder the profile names, or rebuild under a new profile at a fresh path. |
| Opening is slow | Mapping, verification and the projection each cost separately | Set `observability.trace_path` and read the `open` span's children: `mapping`, `validation` (edge-store verification, or the sidecar key's file hash) and `graph_build` (the sidecar load and its cache state). A later `graph_build` with a row count is a k-NN derivation. Recovery: let read-only commands keep the projection sidecar (`APRN_PROJECTION_CACHE` unset), or commit the graph once with `aprn graph build`. |
| Missing rows after migration or compaction | Rows dropped by gaps, deletion or a changed source | `aprn migrate OLD --out NEW --dry-run` compares live rows, text digests, vectors and exact neighbours by stable key, and lists the first rows missing. `compact` writes an old-to-new id map; look a lost row up there. `aprn cite --check-source` shows which rows' sources changed. Recovery: OLD is never changed, so keep it and re-extract from the authoritative source (`--check-source`, `--recover`) into a fresh destination. |
| Saturating graph: many shortcuts, falling diversity | Proposals admitted as relations, or same-origin evidence | Compare `aprn graph-quality` runs: a rising `proposal_share`, or a `families` diversity that falls while the largest component grows. In dialect 2, `STATS` shows `overlay` against `relations` and the `families` count. Recovery: suspend automatic use (`aprn proposals PATH --check --apply` suspends acceptances whose roots are gone) and work from the base view. |
| Unstable paths | Zero-distance duplicates, a solver that did not settle, or the flow mode | Check `duplicate_fraction` and `zero_length_edges` in `aprn graph-quality`, then the solver: dialect 1 `PATHFIND` reports its status and conservation error, and dialect 2 says whether a `flow` route `converged`. Recovery: use `mode=shortest`, which has stable ties, and inspect the flow's numerical report. |
| Barcodes change when rows are reordered | A different sample, an incomplete grade, or ties | Compare the result's `sample` digest, `completed_radius` and `cutoff_complete`. A sample of the same rows has the same digest whatever their order. Recovery: rerun both with `mode=exact` (no landmarks) at a shared `threshold=` radius. A grade is exact and its ties are ordered canonically, so equal inputs give equal bars. |
| A publication ended `commit_unknown` | The final directory sync failed after the rename | Run `aprn collection status DIR --op ID`: it says whether the operation is visible under the verified root, and as which generation. Recovery: settle it before retrying. A retry with the same operation and content is `no_change`, so nothing is published twice, and both complete generations stay. |
| Pinned bytes keep growing | Slow readers retain old views or generations | `aprn_pinned_bytes` in the [metrics](../reference/configuration.md#observability) shows a process's live pinned views. `aprn collection status DIR` lists reader leases, held or stale. Recovery: close obsolete views or readers, then run `aprn collection gc` in an offline window; it removes stale leases and the generations only they kept. |
| `No embedding provider available` | C ABI context without a text callback | Use a query vector or configure a CLI or C++ session. |
| `No Mapper result` | A new executor was created | Run both statements in the same `shell`, TUI or C++ executor. |
| Community labels vanish | The session was opened without `--write` | Rerun `COMMUNITY` on a copy under `cql`, `shell` or `tui --write` (or [writable C++](../reference/cpp.md#save-community-labels)) and check for `persisted to TopologyComponent`. |
| `HNSW index full` | The run needs more index nodes than the graph region holds | Nothing was written. Rebuild with a larger `arena.size_mb`. |
| Too few indexed rows | The index's upper-layer pool ran out mid-run (a warning names the count) | Rebuild with more capacity. |
| `Blob heap full` | Text or vector budget exhausted | Estimate bytes per chunk, reduce overlap or enlarge the arena. |
| Layout appears as boxes | Font or terminal lacks Braille | Try a UTF-8 terminal with a Braille-capable font and `--no-color`. |
| Wrong library or missing symbol | Multiple builds or stale bindings | Set `APRN_LIB` to an absolute path. Rebuild the library and consumer together. |
| Different numbers in `STATS` and a binding | Different graphs or edge units | C-backed graph handles start empty. Raw graph counts use directed half-edges. |
| The live view never connects | IPC disabled in the configuration, or the host denies local sockets | Run `aprn doctor`: the Live IPC section tells "disabled" from "denied". Snapshots and every file command work either way. |
| `aprn ask` exits 1 with `no LLM provider is configured` | llmcore has no usable provider | Configure llmcore, or set `APRN_AGENT_CQL` to a canned statement for an offline check. |
| `ModuleNotFoundError` from `aprn ask` | The `apeiron` package is not importable | Run the binary from its build tree (it prepends `bindings/python` itself) or set `PYTHONPATH` to the repository's `bindings/python`. |
