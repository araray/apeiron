# aprn command reference

[Documentation](../README.md) · [Configuration](configuration.md) · [CQL grammar](../CQL_USAGE.md#grammar-ebnf) · [Examples](../../USAGE.md)

Use `./build/bin/aprn` from the project root or put `build/bin` on `PATH`. Run `aprn --version` (`-v`) or `aprn --help` (`-h`) to identify the executable. Place the command first. Put `--config FILE` after the command and its required positional arguments.

| Command | Arena access | What you get |
| --- | --- | --- |
| `init PATH` | Write | Empty arena, with an attempt to register the topology column |
| `ingest FILE` | Write | Chunk counts, text, vectors and HNSW |
| `index PATH MATRIX` | Write | Allocated entities and an index over binary rows |
| `info PATH` | Read | Header, capacities and persisted index statistics |
| `query PATH MATRIX` | Read | IDs and distances for each binary query row |
| `cql -f PATH STATEMENT` | Read | One formatted result |
| `tui -f PATH` | Read | A long-lived interactive graph |
| `render PATH` | Read | Braille graph on standard output |

Use a fresh path for a new build. Writers can open existing files. Re-ingestion or indexing an occupied arena can change the vector base and break earlier row associations. Read [rebuild and recovery](../guides/operations.md#rebuild-and-recovery) first.

## init

```text
aprn init PATH [--config FILE]
```

Uses `arena.size_mb` and `arena.entity_capacity`. A warning about `TopologyComponent` means its dense column did not fit or could not register. The command can still finish. Verify with `info`. Use this before `index`. Direct `ingest` can create its own arena.

## ingest

```text
aprn ingest FILE [-o PATH] [--dim N] [--chunk-size N] [--chunk-overlap N]
                 [--graph-k N] [--embeddings MATRIX | --embed-cmd COMMAND]
                 [--config FILE]
```

| Option | Default | Effect |
| --- | --- | --- |
| `-o`, `--output` | `output.aprn` | Destination in the working directory unless a path is given |
| `--dim` | 128 | Runtime width of the stub or external vector |
| `--chunk-size` | 512 | Target bytes per chunk |
| `--chunk-overlap` | 64 | Reuse bytes from the preceding chunk |
| `--graph-k` | 10 | HNSW hits requested per node when constructing the ingestion graph |
| `--embeddings` | unset | Consume one float32 matrix row per chunk, using the file's width |
| `--embed-cmd` | unset | Run a shell command to embed each chunk, optionally in server mode |

`ingest.min_chunk_len` is a TOML setting. This version has no working `--min-chunk-len` switch. Choose one provider. The last provider flag wins. See [readers and protocols](../guides/ingestion.md) for formats, ordering and model selection.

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

## Exit status and demo fallback

The normal success status is 0. Missing arguments, many I/O failures and failed CQL results return 1. Some options are silently ignored. Check the printed provider, dimensions and counts.

| Input | `cql` | `tui` | `render` |
| --- | --- | --- | --- |
| No arena argument | Demo | Demo | Demo |
| Explicit path missing | Error | Demo | Error |
| Existing file but session creation returns empty | Can use demo | Can use demo | Warning and demo |

The demo graph has 30 nodes and no vector provider. For scripted use, run `info` first, confirm a populated index, capture stderr and compare `STATS` with the expected count. A successful exit alone cannot distinguish demo output. The option parsers live in [main.cpp](../../src/main.cpp).
