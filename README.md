# Apeiron

![Apeiron. Vector search, graph dynamics and topology in one engine.](docs/assets/apeiron.svg)

**[Interactive project tour](https://x-y.dev/projects/apeiron/) · [User manual](USAGE.md) · [All documentation](docs/README.md) · [CQL](docs/CQL_USAGE.md) · [API reference](docs/reference/cpp.md) · [Cheat sheet](docs/cheat-sheet.md)**

Apeiron is a C++23 engine for exploring relationships between passages. Start with a similarity search, follow a path through neighboring passages, then look for communities, missing links or outliers. The same data is available from the `aprn` terminal application, C++, C, Python and Rust.

One memory-mapped `.aprn` file holds the text, vectors, entities, HNSW search index and a weighted graph of neighboring passages, built at ingestion and stored as an edge list. A query session loads that graph. You can change it while exploring; a session opened without `--write` never writes the file, so reopening it starts again.

## Try it

From the repository root on Linux, use CMake 3.25+, a C++23 toolchain such as GCC 13+, and Git. The first configure fetches dependencies. See the [build guide](docs/guides/build.md) for offline builds, tests and platform notes.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel 4
./build/bin/aprn cql 'STATS'
```

That command uses a built-in 30-node graph. To explore real text, try the included [field notes](docs/examples/fieldnotes.jsonl). The example uses Python 3 and a small [term counter](docs/examples/terms.py) so you can inspect every dimension. No model download is needed.

```sh
aprn=./build/bin/aprn
work=$(mktemp -d)
arena="$work/notes.aprn"
cfg=docs/examples/fieldnotes.toml
embed="python3 docs/examples/terms.py"

"$aprn" ingest docs/examples/fieldnotes.jsonl -o "$arena" --config "$cfg" --embed-cmd "$embed"
"$aprn" info "$arena"
"$aprn" cql -f "$arena" --config "$cfg" --embed-cmd "$embed" 'SEARCH "ice ocean salt" k=3'
"$aprn" cql -f "$arena" --config "$cfg" 'PATHFIND 0 TO 7'
```

The two sea-ice notes share all three search terms. The measured route reached the forest through ocean spray and salt in dry soil. The index uses randomized layers, and equally close passages can change the route. The [walkthrough](USAGE.md) explains how to read the route, change the graph and reproduce the run.

![A field note becomes a vector and an indexed entity. The session reconstructs its links.](docs/assets/workflow.svg)

## Choose a workflow

| Goal | Start here |
| --- | --- |
| Bring your own files, model or vectors | [Ingestion and embeddings](docs/guides/ingestion.md) |
| Explore a map in the terminal | [Dashboard and analysis](docs/guides/exploration.md) |
| Look up a flag, query or setting | [CLI](docs/reference/cli.md) · [CQL](docs/CQL_USAGE.md) · [Configuration](docs/reference/configuration.md) |
| Embed the engine | [C++](docs/reference/cpp.md) · [C ABI](docs/reference/c.md) · [Python and Rust](docs/reference/bindings.md) |
| Understand the design | [Architecture](docs/design/architecture.md) · [File format](docs/design/storage.md) · [Algorithms](docs/design/algorithms.md) |
| Size an arena or investigate a result | [Operations](docs/guides/operations.md) · [Benchmarks](benchmarks/README.md) |

## Before using your own corpus

- The default embedder generates deterministic test vectors. For semantic retrieval, supply the same trained model and preprocessing at ingestion and query time.
- Use a fresh output path for each corpus build. Keep the original documents and embedding configuration. A failed write can leave a partial arena.
- `aprn cql` runs one statement. Use `aprn shell`, `aprn tui` or a long-lived C++ executor to inspect changes across statements. The CLI opens query sessions read-only unless you pass `--write` to `cql`, `shell` or `tui`, which enables the DML statements and lets `COMMUNITY` save its labels.

The **0.10.0** release writes edge-store version 3. Upgrade readers before writing existing arenas. See [storage and upgrades](https://x-y.dev/projects/apeiron/storage/). [Design status](docs/design/architecture.md#implementation-boundary) distinguishes active behavior from proposed extensions.

## License

MIT
