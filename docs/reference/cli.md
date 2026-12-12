# aprn command reference

[Documentation](../README.md) · [Configuration](configuration.md) · [CQL grammar](../CQL_USAGE.md#grammar-ebnf) · [Examples](../../USAGE.md)

Use `./build/bin/aprn` from the project root or put `build/bin` on `PATH`. Run `aprn --version` (`-v`) or `aprn --help` (`-h`) to identify the executable. Place the command first. Put `--config FILE` after the command and its required positional arguments.

| Command | Arena access | What you get |
| --- | --- | --- |
| `init PATH` | Write | Empty arena, with an attempt to register the topology column |
| `ingest FILE\|DIR\|-` | Write | Chunk counts, text, vectors, HNSW, persisted edges |
| `index PATH MATRIX` | Write | Allocated entities and an index over binary rows |
| `info PATH` | Read | Header, capacities and persisted index statistics |
| `resize PATH SIZE_MIB` | Write | Grown, or safely refused, blob heap in place |
| `query PATH MATRIX` | Read | IDs and distances for each binary query row |
| `cql -f PATH STATEMENT` | Read | One formatted result |
| `tui -f PATH` | Read | A long-lived interactive graph |
| `render PATH` | Read | Braille graph on standard output |
| `analyze FILE` | Data file only | Schema summary and a mapping TOML for structured ingestion |

Use a fresh path for a new build. Writers can open existing files. Re-ingestion or indexing an occupied arena can change the vector base and break earlier row associations. Read [rebuild and recovery](../guides/operations.md#rebuild-and-recovery) first.

## init

```text
aprn init PATH [--config FILE]
```

Uses `arena.size_mb` and `arena.entity_capacity`. A warning about `TopologyComponent` means its dense column did not fit or could not register. The command can still finish. Verify with `info`. Use this before `index`. Direct `ingest` can create its own arena.

## ingest

```text
aprn ingest FILE|DIR|- [-o PATH] [--dim N] [--mapping FILE] [--text-col NAME]
                       [--ext LIST] [--dry-run] [--chunk-size N]
                       [--chunk-overlap N] [--graph-k N]
                       [--embeddings MATRIX | --embed-cmd COMMAND]
                       [--config FILE]
```

| Option | Default | Effect |
| --- | --- | --- |
| `-o`, `--output` | `output.aprn` | Destination in the working directory unless a path is given |
| `--dim` | 128 | Runtime width of the stub or external vector |
| `--mapping` | unset | Column mapping emitted by `analyze` for structured fields |
| `--text-col` | mapping, else `"text"` | Text column override (flag beats mapping beats default) |
| `--ext` | unset | Comma-separated extension filter for directory ingestion |
| `--dry-run` | off | Validate and summarize without writing |
| `--chunk-size` | 512 | Target bytes per chunk |
| `--chunk-overlap` | 64 | Reuse bytes from the preceding chunk |
| `--graph-k` | 10 | HNSW hits requested per node when constructing the ingestion graph |
| `--embeddings` | unset | Consume one float32 matrix row per chunk, using the file's width |
| `--embed-cmd` | unset | Run a shell command to embed each chunk, optionally in server mode |

The input is a file, a directory, or `-` for standard input. A file is read by its extension through the [readers](../guides/ingestion.md#choose-an-input-reader). A directory is walked recursively, skipping hidden entries; every file with a known ingest extension is taken, or only those matching `--ext`. Standard input is read as JSONL records when the first non-blank line starts with `{`, otherwise as one plain-text document.

`ingest.min_chunk_len` is a TOML setting. This version has no working `--min-chunk-len` switch. Choose one provider. The last provider flag wins. See [readers and protocols](../guides/ingestion.md) for formats, ordering and model selection.

A successful run writes the built graph's edges to the persisted [edge store](../design/storage.md#edge-store) and reports the record count under `Edges persisted`. Reopening such an arena loads the edges directly instead of rebuilding the graph from HNSW.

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

Check the file version, entity and component counts, allocated region sizes, blob usage, vector base and dimension. For an index, inspect node occupancy, highest layer, `M`, `M0`, search widths and metric. `HNSW index: none` is normal immediately after `init`. The file version is distinct from the executable version.

## index and query

```text
aprn index PATH MATRIX [--config FILE]
aprn query PATH MATRIX [-k N | --k N] [--config FILE]
```

Both expect an existing arena and the [binary matrix format](../guides/ingestion.md#binary-matrices). `index` allocates one entity per row, appends contiguous vector bytes and publishes a new canonical base and dimension. It creates no text. Compare the reported inserted count with the input row count. Allocation and capacity warnings can accompany partial success.

`query` accepts multiple rows. Each list contains up to `k` results (default 10) in ascending distance order, with **entity IDs**. The CLI uses the matrix width to address vector bytes. Verify it matches `info` before querying. `hnsw.ef_search` overrides the beam for this invocation. No session graph is constructed.

## cql

```text
aprn cql [-f PATH | --file PATH] [--embed-cmd COMMAND] [--config FILE] STATEMENT
```

Quote the whole [statement](../CQL_USAGE.md) so the shell passes `*`, comparison signs and string literals intact. One process runs one statement. When provided, `--embed-cmd` supplies the query encoder for `SEARCH`. Always repeat your ingestion encoder for text retrieval.

```sh
./build/bin/aprn cql 'SELECT * FROM nodes WHERE degree > 3'
```

## tui

```text
aprn tui [-f PATH | --file PATH] [--embed-cmd COMMAND] [--automata] [--config FILE]
```

Reuses an executor until exit. `--automata` starts a background link predictor only for a loaded arena. See the [dashboard guide](../guides/exploration.md) before combining it with graph operations. Use `quit` in the input or `q` outside it.

## render

```text
aprn render [PATH] [-w N | --width N] [-h N | --height N] [--no-color]
```

Supply the path positionally. Width and height are **dot** counts, default 160 × 80. Use multiples of 2 and 4 respectively. ANSI colors are on by default. This command opens a session with default settings, including `graph_k = 10`. It skips `--config`.

## resize

```text
aprn resize PATH SIZE_MIB
```

Grows or shrinks an existing arena to a whole number of MiB. Only the blob heap and the backup superblock page move; entity capacity, the bitmask, registry, dense columns and the graph region keep their offsets, so every persisted pointer stays valid. Shrinking is refused when it would clip used blob data, the backup page or any fixed region. Because fixed regions scale with the entity capacity fixed at creation, a dense arena cannot shrink as far as a sparse one. The backup page relocates to the new file tail through the copy-on-write protocol, so a crash mid-resize still leaves a consistent, openable arena. See [storage](../design/storage.md#superblock) for that protocol. Objects holding raw pointers into the arena must be re-created after a resize; the CLI opens a fresh session per command and is unaffected.

## analyze

```text
aprn analyze FILE [-o MAPPING.toml]
```

Reads a data file, not an arena. It samples the first 1,000 rows, widens each column's type Int → Double → String as values demand, classifies every column, and prints a summary. With `-o` it also writes the mapping TOML that [`ingest --mapping`](#structured-fields) consumes; without it, the TOML follows the summary on stdout. Inputs use the same extension-based readers as ingestion. JSON arrays of numbers are embedding candidates; the first 100%-unique Int/String column becomes the primary key; the longest-average String column becomes the text column; String columns strictly below 5% distinct values are categorical; the rest are metadata. Only per-column aggregates are kept in memory.

## Exit status and demo fallback

The normal success status is 0. Missing arguments, many I/O failures and failed CQL results return 1. Some options are silently ignored. Check the printed provider, dimensions and counts.

| Input | `cql` | `tui` | `render` |
| --- | --- | --- | --- |
| No arena argument | Demo | Demo | Demo |
| Explicit path missing | Error | Demo | Error |
| Existing file but session creation returns empty | Can use demo | Can use demo | Warning and demo |

The demo graph has 30 nodes and no vector provider. For scripted use, run `info` first, confirm a populated index, capture stderr and compare `STATS` with the expected count. A successful exit alone cannot distinguish demo output. The option parsers live in [main.cpp](../../src/main.cpp).
