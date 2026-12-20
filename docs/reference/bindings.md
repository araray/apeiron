# Python and Rust integration

[Documentation](../README.md) · [C ABI](c.md) · [C++](cpp.md) · [Python package](../../bindings/python/README.md) · [Rust crate](../../bindings/rust/README.md)

Both bindings use the same C interface. You can open a file created by the CLI, read vectors and search HNSW without re-ingesting. Use the [walkthrough](../../USAGE.md) to set `arena` and `work`. These examples also assume a Linux [build](../guides/build.md) under `build`.

```sh
export APRN_LIB="$PWD/build/libapeiron.so"
```

## Inspect the walkthrough from Python

Use Python 3 with NumPy. Set `PYTHONPATH` to the package root. The package uses ctypes and loads the shared library at runtime.

```sh
PYTHONPATH=bindings/python python3 docs/examples/read_notes.py "$arena"
```

[read_notes.py](../examples/read_notes.py) computes the mapping size from the file, opens read-only and prints the `(12, 8)` vector shape and first passage. It then compares raw HNSW results with CQL. Two rows have distance zero to the first vector. The CQL graph in this example has nodes and no links, so its degrees are zero. It is the ctypes graph, `ap.ctypes_api.Graph`: when the nanobind extension is built, the top-level `ap.Graph` name is the nanobind class instead, which is not a context manager and is not accepted by the ctypes `ap.cql`.

### Array ownership

| Call | What the caller receives |
| --- | --- |
| `arena.get_vector(eid)` | A copied float32 vector |
| `arena.blob_read(offset, length)` | Copied bytes |
| `arena.vector_block()[eid]` | A read-only NumPy row backed by a file mapping |
| `arena.vector_block().block(start, count)` | A two-dimensional mapped slice |
| `arena.vector_block().entity_ids` | Entity IDs in index insertion order |
| `arena.text_block().chunk_bytes(slot)` | Mapped bytes for an insertion slot |
| `arena.text_block().text(slot)` | Decoded text for a slot |
| `arena.text_block().entity_text(eid)` | Decoded text resolved through the entity mapping |

Use views on a completed, stable file. Avoid resizing or replacing that file while views exist. Take a copy for an independent snapshot. The superblock view is cached by the Python arena object. Reopen after an external writer publishes new metadata. See [row addressing](../design/storage.md#vector-and-text-addresses) for multi-run limitations.

### Create and search a small test index

```sh
PYTHONPATH=bindings/python python3 - <<'PY'
from pathlib import Path
from tempfile import TemporaryDirectory
import apeiron_native as ap

with TemporaryDirectory() as tmp:
    path = Path(tmp) / "test.aprn"
    with ap.Arena(path, size_mb=16, entity_capacity=4096) as a:
        with ap.Pipeline.stub(a, embed_dim=8) as pipeline:
            chunks, indexed = pipeline.ingest_file("docs/examples/fieldnotes.jsonl")
            assert chunks == indexed == 12
        a.flush()
        with ap.Hnsw(a, dim=a.embedding_dim) as idx:
            print(idx.search(a.get_vector(0), k=3))
PY
```

For a Python callable that stays loaded across chunks, use `apeiron_native.embed_server.embed_cmd("package.module:function", dim=384)` as the command passed to `Pipeline.external`. Make the module importable in the subprocess. The callable receives raw bytes and returns exactly the specified number of floats. The [adapter](../../bindings/python/apeiron_native/embed_server.py) handles framing.

These examples use the pure-ctypes layer, where query-time CQL still lacks a Python callback. The nanobind extension (built with `bindings/python/build_native.sh`, documented in the [package README](../../bindings/python/README.md)) closes that gap in-process: `ArenaSession.open(path, embed=callable)` and `Executor(embed=callable)` re-enter Python for every CQL `SEARCH`, and its zero-copy vector views are writable on read-write arenas. `ArenaSession.open` is read-only by default, so inspection never repairs a legacy file (spec STO-01); pass `read_only=False` to write.

For natural-language questions over an arena, the [apeiron.agent subpackage](../../bindings/python/apeiron/README.md) drives this same C ABI: it translates questions to CQL with an LLM, executes them through a native session (the same resolver as `aprn cql -f`), and answers in plain language. The ctypes layer exposes that session as `Session(path, read_only=True, graph_k=0, effects=None)`, with `cql(query, json=False)`, `query(query)` (parsed JSON), `introspect()` and `close()`; see [C sessions](c.md#sessions). The `aprn ask` CLI command shells out to it.

## Read the same file from Rust

The crate uses a hand-written [FFI mirror](../../bindings/rust/src/ffi.rs), Rust 2021 and no third-party Rust dependencies. Its manifest declares Rust 1.64 as the minimum. The [example](../examples/read_notes.rs) creates an independent consumer under the walkthrough directory. Use a fresh directory for each `cargo new`.

```sh
cargo new --quiet --vcs none --edition 2021 "$work/read_notes"
printf 'apeiron = { path = "%s/bindings/rust" }\n' "$PWD" >> "$work/read_notes/Cargo.toml"
cp docs/examples/read_notes.rs "$work/read_notes/src/main.rs"
LD_LIBRARY_PATH="$PWD/build${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
  cargo run --quiet --offline --manifest-path "$work/read_notes/Cargo.toml" -- "$arena"
```

`APRN_LIB` points the build script to the shared object. A separate consumer may also need the library directory on its runtime loader path, as shown above. `Arena::open_read_only` derives the mapping size from file metadata. Index and pipeline types borrow the arena. Drop them before the owner. Rust vectors and blob reads return owned copies.

## API comparison

| Operation | Python | Rust |
| --- | --- | --- |
| Create | `Arena(path, size_mb=16, entity_capacity=4096)` | `Arena::create(path, 16, 4096)?` |
| Read only | `Arena(path, size_mb=mib, create=False, read_only=True)` | `Arena::open_read_only(path)?` |
| Attach index | `Hnsw(a, dim=a.embedding_dim)` | `Hnsw::create(&a, a.embedding_dim(), 0, 0, 0)?` |
| Search | `idx.search(row, k=3)` returns pairs | `idx.search(&row, 3)?` returns result records |
| Create graph | `ap.ctypes_api.Graph(n)` (a context manager) | `Graph::create(n)?` |
| Build pipeline | `Pipeline.stub`, `.file`, `.external` | `Pipeline::create_stub`, `::create_file`, `::create_external` |
| Ingest | `pipeline.ingest_file(path)` returns a pair | `pipeline.ingest_file(path)?` returns `IngestStats` |
| Run CQL | `ap.cql("STATS", graph, idx)` with that ctypes graph | `cql::execute("STATS", Some(&graph), Some(&idx))?` |
| Limit effects | `ap.cql(q, graph, effects=["file_export"])`; `effects=()` is inspection only | `cql::execute_with_effects(q, Some(&graph), None, cql::Effects::NONE)?` |
| Handle failures | `ApeironError`, argument errors | `Result` and `Option` |
| CQL dialect 2 | `cql2.Cql2Session(path).execute(script, script=True)` | `Cql2Session::open(&session, None, None)?.run(script, true)?` |

## CQL dialect 2

Both bindings run [CQL 2](../CQL_USAGE.md#running-dialect-2) through the [C ABI](c.md#cql-dialect-2), with the engine `aprn cql --dialect 2` uses, so the same script over the same arena yields the same records in the CLI, C, C++, Python and Rust, apart from the operation ids and the evaluation time. A session keeps its branches and named results across calls.

```python
from apeiron_native.cql2 import Cql2Session, Cql2Error

with Cql2Session("notes.aprn", output_dir="out", embed_cmd="python3 docs/examples/terms.py") as q:
    run = q.execute("PREDICT max=10 AS bridges; FORK rain FROM base; USE rain; "
                    "APPLY bridges max=1; PATHFIND 0 TO 7", script=True)
    route = run.results[-1]
    print(route.kind, route.data["nodes"], route.context.snapshot)
    try:
        q.execute("PREDICT max=-1")
    except Cql2Error as e:                       # Cql2InputError here: exit 2
        print(e.code, e.begin, e.end)            # RANGE 12 14
```

- `run()` never raises for a statement that failed: the error record is last and `Run.exit_code` is its UX-01 class. `execute()` raises the class of that error — `Cql2InputError` (2), `Cql2FileError` (3), `Cql2CapabilityError` (4), `Cql2LimitError` (5), `Cql2ConflictError` (6), `Cql2NumericalError` (7), `Cql2Interrupted` (130), all under `ApeironError` — with `code`, `stage`, byte range and the run so far on `exc.run`. A `PARTIAL` result raises `Cql2PartialError` unless `allow_partial=True`, and a `DEGRADED` one `Cql2DegradedError` (8) unless `allow_degraded=True`; `Run.degraded` tells.
- A `Result` is a frozen dataclass: `status`, `context` (a frozen `Context`, `None` before execution), `warnings`, `kind`, `data` (the result object, read-only mappings and tuples) and `envelope`, the record as the engine wrote it. Results stay valid after the session closes.
- `limits={"max_rows": 100}` or `set_limit(name, value)` sets the `[query]` limits; `embed_cmd` gives `SEARCH` its encoder (the command string the arena was ingested with). A `Cql2Session` built over an open `Session` shares it; that session may close first.
- `cancel()` stops the running submission from another thread. `close()` cancels a running submission and waits for it. `await q.arun(text)` runs off the event loop; cancelling the awaiting task cancels the native run and waits for it.
- A library whose ABI major differs from `cql2.ABI_MAJOR` is refused when the session opens.

In Rust, `Cql2Session::open(&session, output_dir, operation_prefix)?` returns a session whose `run(text, script)?` gives a `Run { exit_code, records }` of envelope strings (the crate has no JSON dependency); `set_limit`, `cancel`, `result(name)` and `environment()` mirror the C calls, and `Session::open_with_encoder` opens a session with an encoder for `SEARCH`.

### Typed results (ABI 2)

The [typed-result ABI](c.md#typed-results-abi-2) (`aprn_v2_*`) has an adapter in each binding, all with one shape: open a session over an arena (inspect mode by default, `experiments=True` for branches, an options object as in `apeiron_v2.h`), then one statement per call, each returning the C status and its envelope. A domain error is a reply with a negative status; only a failed open raises, with the ERROR envelope.

```python
from apeiron_native import abi2

with abi2.open_session("notes.aprn", backend="ctypes",          # or "nanobind"
                       experiments=True, options={"output_dir": "out"}) as q:
    reply = q.execute("PATHFIND 0 TO 7")
    reply.status, reply.result.kind, reply.result.data["nodes"]
    q.capabilities()["statements"]
```

Python has two adapters over the same symbols: `abi2.Abi2Session` calls them through ctypes, and `backend="nanobind"` through the compiled extension (`_native.Abi2`). Both return a `Reply(status, result)` with the frozen `Result` of the CQL 2 module; `abi2.CancelToken().request()` cancels an execute that was given it. In Rust, `apeiron::abi2::Abi2Session::open(path, experiments, options_json)` returns the session or an `OpenError { status, envelope }`; `execute(statement)` and `execute_with(statement, Some(&token))` return a `Reply { status, envelope }`.

**Golden requests.** [contracts/golden](../../contracts/golden/README.md) holds one request set and the records it must produce: every client runs `fieldnotes.cql` over the field-notes arena, one statement per call, and compares the statuses and normalized envelopes with `fieldnotes.expected`, byte for byte. The C++ test, both Python adapters and Rust run it, so a client that drifts fails against the same file. The request set reaches every result variant, including two evidence packets (one `PARTIAL`), and [contracts/fixtures](../../contracts/fixtures/) keeps one envelope of each, checked against the [result schema](../../contracts/result.schema.json).

## Why answers differ from the CLI

- An `ArenaSession` loads the arena's stored edges. A C-backed `Graph(n)` begins empty. Construct the edges you need before using graph statistics or analysis.
- Index-backed CLI `NEAREST` excludes the selected node. The C ABI callback can include it. To control this explicitly, request extra raw hits and filter by **entity ID**. Keep distinct entities at distance zero.
- For dialect 1, both bindings return formatted CQL strings. A query error can arrive inside that string. `SEARCH` needs an encoder callback. Embed the query externally and pass the vector to the index instead.
- Each CQL call uses a new executor. For retained Mapper results or writable topology fields use the [C++ API](cpp.md).

## Arguments the bindings refuse

The nanobind classes raise a Python exception for an argument that would miss its target, and leave the arena or file as it was:

- A vector read (`vector_view`, `get_vector`, `vector_block`, on `HyperArena` or `ArenaSession`) takes an entity ID below the arena's capacity and the arena's own dimension (1 to 1,048,576 when none is recorded). A block is at most 4 GiB. Before, an ID near 2^59 wrapped to vector 0, and an oversized block mapped past the file.
- Writes on a read-only arena raise `RuntimeError` with `read-only`: `blob_append`, `entities().allocate()` and `destroy()`, a new `register_component`, and `HNSWIndex.insert`. They used to fault in the mapping. Looking up an existing component still works.
- `HyperArena(path)` opens or creates only an arena, a missing file or an empty one. Any other file raises `RuntimeError` (`not an Apeiron arena`) and is left as it was. With `create=True`, the default, it used to be extended and formatted. A read-only open never creates. A new arena needs `entity_capacity` of at least 1, and a path may not hold a NUL. An existing arena keeps its own size: `size_mb` applies only to creation. The default of 256 used to grow a smaller arena's file to 256 MiB.
- `HNSWIndex` checks its configuration (M from 2 to 127, `max_layers` from 1 to 32) even when an index is already stored. `node_entity`, `node_level` and `node_retired` raise `IndexError` past the node count. `insert` raises `IndexError` for an ID at or past the arena's capacity, and returns `None` when the index is full or the entity has no vector.
- `Graph(n)` and `ensure_nodes(n)` raise `ValueError` above 2^28 nodes, and `set_entity_map` raises `IndexError` for a node the graph lacks.
- An exception raised by a callback (`embed=` or `get_vector=`) reaches the caller as itself, and the session stays usable.

## Verify the installation

```sh
python3 -m pytest -q bindings/python/tests
cargo test --locked --manifest-path bindings/rust/Cargo.toml
```

When multiple builds coexist, set `APRN_LIB` explicitly before loading either binding. Python's CLI test fixture also searches for an `aprn` executable under nearby build directories. Confirm that executable matches the library if results disagree.
