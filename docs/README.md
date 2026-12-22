# Apeiron documentation

[Project home](../README.md) · [User manual](../USAGE.md) · [Cheat sheet](cheat-sheet.md) · [Printable reference card](assets/reference-card.pdf)

![Apeiron field notes, with an example route through four passages.](assets/fieldnotes.svg)

Prefer a single file? [Build the offline handbook](guides/maintenance.md#offline-handbook) with embedded diagrams, examples and a chapter index.

## Learn by doing

1. [Build and test](guides/build.md) the executable, shared library and optional benchmarks.
2. [Work through twelve field notes](../USAGE.md) from ingestion to a path through the graph. All examples use the same [dataset](examples/fieldnotes.jsonl), [settings](examples/fieldnotes.toml) and [eight-term embedder](examples/terms.py).
3. [Explore the terminal dashboard](guides/exploration.md). Compare predictions, run Mapper and inspect a community in one session.
4. [Bring your own data](guides/ingestion.md). Choose a reader, connect an embedding server or import a matrix.
5. [Operate an arena](guides/operations.md). Estimate space, verify a build, preserve a copy or investigate unexpected output.

## Look something up

| Reference | Contents |
| --- | --- |
| [Command line](reference/cli.md) | Positional arguments, flags, defaults, outputs and fallback behavior |
| [Configuration](reference/configuration.md) | TOML, environment overrides, build settings and reserved keys |
| [Categorical Query Language](CQL_USAGE.md) | All 23 statements, predicates, grammar, session effects and defaults |
| [Cheat sheet](cheat-sheet.md) | Copyable recipes and a [single-page SVG](assets/reference-card.svg) |
| [C++ manual](reference/cpp.md) | Ownership, persistent analysis, custom components and subsystem entry points |
| [C ABI](reference/c.md) | Handles, function contracts, memory ownership and return values |
| [Python and Rust](reference/bindings.md) | Library discovery, array views, lifetimes, integration tests and API comparison |
| [Regression catalog](reference/regressions.md) | The spec's fixtures T01–T22, the tests behind each clause and the open gaps |

## Understand the engine

- [Architecture and design choices](design/architecture.md) traces the read and write paths, ID translations and ownership rules.
- [Arena format](design/storage.md) describes the superblock by byte offset, region budgets, HNSW storage and blob addressing.
- [Algorithm guide](design/algorithms.md) explains the scores, equations and limits behind the results.
- [Benchmark methodology](../benchmarks/README.md) and [recorded measurements](../benchmarks/BENCHMARKS.md) cover scale, recall, threading and rendering.

## Conventions

Commands assume a POSIX shell in the repository root. Unless a page says otherwise, `build` is the CMake output directory. Use `./build/bin/aprn` wherever examples abbreviate it to `aprn`. CQL blocks contain separate statements to enter one at a time. Commands that reuse prior state explicitly call for a single session.

For 0.10.0, review the [edge store upgrade precautions](guides/operations.md) before changing an existing arena. Example measurements illustrate one build. For reproducible changes, keep the build revision, input order, configuration, model and commands together. [Maintenance notes](guides/maintenance.md) explain how to recheck the examples and figures.
