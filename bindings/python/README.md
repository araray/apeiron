# apeiron_native — Python bindings for Apeiron

[Documentation](../../docs/README.md) · [Bindings overview](../../docs/reference/bindings.md) · [C ABI](../../docs/reference/c.md)

One package, two binding layers over a single `libapeiron.so` mapping:

- the **nanobind extension** (`apeiron_native/_native.*.so`, built from
  [`src/nanobind_module.cpp`](src/nanobind_module.cpp)): typed classes —
  `HyperArena`, `HNSWIndex`, `Graph`, `Executor`/`QueryResult`,
  `SchemaDiscoverer`, and the `ArenaSession` facade — with zero-copy,
  writable `numpy` views of the mapped vector block and Python embedding
  callbacks wired straight into the engine;
- the **pure-ctypes layer** ([`apeiron_native.ctypes_api`](apeiron_native/ctypes_api)):
  the historical surface (`Arena`, `Hnsw`, `Pipeline`, `cql`, …),
  importable and functional with no compilation at all.

## Building the extension

Build the engine first — the extension links `libapeiron.so` from a sibling
build tree:

```sh
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
```

Two supported paths build `_native.*.so` into `apeiron_native/` in place.
Nothing is pip-installed; the interpreter only needs
`nanobind`, `numpy` and `pytest` available.

**Standalone (recommended).** From `bindings/python`:

```sh
./build_native.sh                 # uses .venv-nb if present, else python3
./build_native.sh /path/to/python  # or an explicit interpreter
```

The script checks that `nanobind` is importable, then configures and
builds `build-ext/` (see [`build_native.sh`](build_native.sh)).

**In-tree.** The root `CMakeLists.txt` option `APEIRON_BUILD_PYTHON`
(default **OFF**) pulls this directory into the main build:

```sh
cmake -B build-py -DAPEIRON_BUILD_PYTHON=ON \
      -DPython_EXECUTABLE=/path/to/venv/bin/python
cmake --build build-py --target _native -j
```

With the option left OFF (the default), configuring and building the
engine needs no Python, no nanobind and no venv at all.

## Install-free usage

```sh
cd bindings/python
PYTHONPATH=. python3 examples/quickstart.py
```

[`examples/quickstart.py`](examples/quickstart.py) tours both layers in
one run: stub ingest, zero-copy vector reads, HNSW search, CQL, the
external-embedder command, and an `ArenaSession` with a live vector
mutation.

## The nanobind surface

| Class | Surface |
|---|---|
| `HyperArena` | `HyperArena(path, size_mb=256, entity_capacity=1048576, create=True, read_only=False)`; `entities()`, `components()`; `blob_append`, `blob_read`, `blob_view(off, len)→uint8 ndarray`; `vector_view(eid)`, `vector_block()`; `flush(async_flush=False)`; props `entity_count`, `entity_capacity`, `embedding_dim`, `magic`, `path`, `read_only` |
| `EntityManager` | `allocate()→id`, `destroy(id)→bool`, `is_alive(id)`, `live_entities()`, `count()` |
| `ComponentRegistry` | `register_component(name, element_size, element_alignment)→id` (`None` on conflict, oversize name or an array that does not fit the dense region); `find`, `names`, `meta(id)`, `registered_count` |
| `HNSWIndex` | `HNSWIndex(arena, dim=0, M=0, ef_construction=0, ef_search=0, max_layers=6, seed=0, get_vector=None)`; `insert(eid)→node id` (`None` when the entity has no vector); `search(query, k)→[(eid, distance)]` (live entities only); `retire_entity(eid)` before destroying an entity so a recycled id is never answered by its old node, `node_retired(node)`; `set_ef_search`, `seed`; props `dim`, `node_count`, `metric` |
| `Graph` | `Graph()` / `Graph(n)` — **not** a context manager (the ctypes one is); `add_edge(u, v, weight, length, type, conductivity)`, `add_directed_edge`, `remove_edge`, `neighbors`, `degree`, `has_edge`, `num_nodes`, `num_edges` (counts both half-edges), `ensure_nodes`, `common_neighbors` |
| `Executor` | `Executor(graph, hnsw=None, arena=None, embed=None, embed_dim=0)`; `run(cql)→QueryResult`, `capabilities()` (the callbacks its context provides) (`success`, `message`, `rows`, `generation` — the session state read, 0 without a session; `status` — `"ok"`, `"partial"`, `"invalid_input"`, …; `error` — `None` or a dict with code, stage, byte range, line, column, expected, hint and operation; an external `embed_cmd` is an `ArenaSession.open` option) |
| `QueryResult` | `success`, `message`, `rows` (list of dicts, or one dict, or `None`), `format()→str`, `format_json()→str` |
| `SchemaDiscoverer` | `SchemaDiscoverer(max_rows=1000, categorical_max_ratio=0.05, min_key_rows=2)`; `analyze(path)→SchemaMapping` (raises `RuntimeError` on unreadable files) |
| `SchemaMapping` | `format`, `rows_sampled`, `primary_key`, `text_column`, `embedding_column`, `categorical_columns`, `metadata_columns`, `columns` (`ColumnStats`: `name`, `kind`, `rows_seen`, `null_count`, `distinct`, `all_unique`, `mean_len`, `max_len`, `array_len`, `array_len_consistent`), `emit_toml()` |
| `ArenaSession` | `ArenaSession.open(path, read_only=True, graph_k=10, embed=None, embed_cmd='', …)` — the facade. It opens read-only, like the ctypes `Session`, so inspecting a legacy arena never migrates it; pass `read_only=False` to write (a writable open of a legacy arena commits its derived edges once, a write effect reported on stderr); `arena()`, `hnsw()`, `graph()`, `executor()`, `run(cql)`, `identity()` (dict with `generation` and the state it summarizes), `introspect()` (graph source, generation, counts, edge types, capabilities — as `aprn cql --introspect` prints), `pinned_executor()` (read-only executor over an immutable copy; effects refused; survives `close()`), `close()` / `closed` (later calls raise "session is closed"); props `embed_dim`, `vec_bytes`, `node_count`, `vector_layout`, `vector_base_offset`; `vector_view(eid)`, `vector_block()`, `vector_rows()`, `get_vector(eid)`, `get_text(node)`, `node_of(eid)`, `entity_of(node)`, `live_entities()`, `persist_edges()`, `forget_entity(eid)`; proposals and review (spec Part 10): `propose(method='ch3_l2_v1', max=100, threshold=0.0, seeds=None, pairs=None, expires='', actor='python', op_id='')` → dict with `set`, `existed`, `status`, `projection` and `proposals` (each with `roots`, `independent_roots`, `eligible` and `ineligible_reason`); `proposals(state=None)` → list of dicts with state, revision and history; `review(proposal, to, reason='', evidence=[], expect_rev=None, op_id='', valid_until='', actor='python', grants=[])` raises on a stale revision, a disallowed transition or missing roots; `grants` (accepting only, spec ID-03) are `navigate` (the default), `rank` and `assert` (which needs `evidence`), each authorizing only its own use, and the result reports them; `check_proposals(apply=False)` |

CQL row shapes: `SELECT … FROM nodes` / `NEAREST` / `SEARCH` return
`{node_id, degree, community, ch_score, text_snippet, ref}` dicts (`ref` is the protected reference `E@I` for `SELECT` rows in an arena session, else `None`); edge rows
are `{source, target, weight, conductivity, type}`; `STATS` has no row
payload (report text in `message`); a parse error is `success=False`
with the offset in `message`, never an exception.

## Zero-copy views

`vector_view` / `vector_block` / `blob_view` return `numpy` ndarrays
that wrap the arena's mapped memory directly: the ndarray names its
`HyperArena`/`ArenaSession` wrapper as its owner, so there is no
per-call copy, the mapping stays alive as long as any view exists, and a
read-only arena yields non-writeable views. On a writable arena the
mutation is visible to the engine and persists through `flush()`:

```python
import numpy as np
import apeiron_native as ap

session = ap.ArenaSession.open("notes.aprn", read_only=False)
view = session.vector_view(1)              # ndarray over the mmap, writable
old = np.array(view, copy=True)
d_before = session.hnsw().search(old.tolist(), 1)[0][1]

view[0] = 5.0                              # one NumPy write ...
d_after = session.hnsw().search(old.tolist(), 1)[0][1]
assert d_after > d_before                    # ... is live to the engine

session.arena().flush()                     # msync persists it
ro = ap.ArenaSession.open("notes.aprn", read_only=True)
assert not np.array_equal(ro.vector_view(1), old)
```

The entity-indexed layout satisfies the documented file-offset formula —
entity `e`'s vector sits at `blob_heap_offset + vector_base_offset +
e * vec_bytes` (byte-for-byte, see
[`tests/test_views.py`](tests/test_views.py)).

**Slot-indexed arenas (recycled entity ids).** `vector_base_offset` is
republished by every ingest run — last writer wins — so views always
expose the most recent run's vector window. When a run's entity ids
were contiguous from 0, the session reports
`vector_layout == "entity-indexed"` and row `e` of `vector_block()`
is entity `e`. When ids came from recycled holes, the arena is
`"slot-indexed"`: `vector_rows()` returns the entity id per row,
`vector_view(eid)` serves only entities inside the window (others raise),
and the linear per-entity formula above no longer applies — use the
views, which are layout-aware. The whole path is exercised in
[`tests/test_session.py`](tests/test_session.py).

## Python-callable embedding providers

Two mechanisms, one per layer:

- **In-process (nanobind).** Pass a callable to `ArenaSession.open(embed=…)`
  or `Executor(embed=…, embed_dim=…)`: every CQL `SEARCH` re-enters
  Python with the query text and expects exactly `embed_dim` floats back.
  A `None` return is a graceful miss; a wrong-length return raises
  `ValueError` naming the callback contract. `HNSWIndex(get_vector=…)`
  is the same hook for index construction; results are cached per entity,
  so searching does not re-enter Python.

```python
def embed(text: str) -> list[float]:   # your model; return dim floats
    ...

session = ap.ArenaSession.open("notes.aprn", embed=embed)
result = session.run("SEARCH 'ice ocean salt' k=3")
```

- **Subprocess (ctypes, pre-existing).** The C ABI has no in-process
  callback, so the ctypes layer serves any callable over the same
  length-prefixed protocol as `scripts/embed.py --server`:

```python
from apeiron_native.embed_server import embed_cmd

cmd = embed_cmd("mypkg.embedders:embed", dim=384)
with ap.Pipeline.external(arena, cmd, embed_dim=384) as pipe:
    pipe.ingest_file("docs.txt")
```

## The ctypes layer

`apeiron_native.ctypes_api` is the full historical package: same
`libapeiron.so`, pure `ctypes`, no compilation. Only one name moved:
the **top-level `apeiron_native.Graph` is the nanobind class** (richer
surface, no context manager), while the historical ctypes `Graph` —
constructor `Graph(n)`, `with` support — lives at
`apeiron_native.ctypes_api.Graph`. Everything else (`Arena`, `Hnsw`,
`Pipeline`, `cql`, `Superblock`, views, loaders) is re-exported at the
top level unchanged.

Import order is fixed in [`apeiron_native/__init__.py`](apeiron_native/__init__.py):
`libapeiron.so` is loaded with `ctypes.CDLL(..., RTLD_GLOBAL)`
*before* `_native` is imported, so the extension's dependency resolves
to the already-mapped library (matched by SONAME) instead of a second
mapping of the same file. When `_native` is missing,
`NANOBIND_AVAILABLE` is `False`, nanobind names raise `ImportError`
with a build hint, and the ctypes layer keeps working.

The ctypes `Arena.vector_block()` remains a whole-file `np.memmap`
with strided rows (`VectorBlockView`); its addressing rules are
documented in [the layout reader](apeiron_native/ctypes_api/_layout.py) and
[arena format](../../docs/design/storage.md).

## CQL dialect 2

`apeiron_native.cql2.Cql2Session` runs CQL 2 statements and scripts over an
arena through the C ABI, keeping branches and named results across calls.
Results are frozen dataclasses that outlive the session; failures are typed
(`Cql2InputError`, `Cql2CapabilityError`, `Cql2ConflictError`, …, all under
`ApeironError`) with byte ranges; `cancel()`, `close()` and `arun()` stop a
running submission. See [the bindings reference](../../docs/reference/bindings.md#cql-dialect-2).

## Tests

From `bindings/python` with pytest available:

```sh
PYTHONPATH=. .venv-nb/bin/python -m pytest tests/ -q
```

137 tests, all offline (they include the `apeiron.agent` suite): library resolution and ctypes RAII, arena lifecycle,
entity manager and component registry, blob round-trips against raw
file bytes, both binding layers over one library, HNSW attach/search
and the callback cache, CQL round-trips with structured rows, the
zero-copy mutation proof (live visibility, flush persistence, read-only
reopen, raw disk bytes), slot-indexed (recycled-id) sessions,
schema discovery and TOML emission, the external embed-server
subprocess end-to-end, and arenas built by the `aprn` CLI opened
through the package, and CQL dialect 2 (records equal to `aprn run`,
frozen results, typed errors, limits, partial results, cancellation).

## Limitations

- `HNSWIndex`'s constructor attaches to an index already in the arena
  and writes a fresh header only when there is none, so over a
  read-only arena construct it only after an ingest has built the index
  (`HNSWIndex(arena)` with no `dim`).
- `HyperArena.blob_read` copies; use `blob_view` for mapped bytes.
  Writable views exist only because the binding `const_cast`s after
  checking `read_only` — the engine itself hands out const spans only.
- The ctypes layer has no entity allocate/destroy wrappers; entity
  lifecycle is nanobind- (`EntityManager`) or CLI-side.
