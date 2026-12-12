# apeiron_native — Python bindings for Apeiron (pure ctypes)

`apeiron_native` wraps the Apeiron engine's stable C API
(`include/apeiron/bindings/apeiron_c.h`, built as `libapeiron.so`) with
plain `ctypes` + `numpy`. There is nothing to compile and nothing to
install: the C API already covers arenas, blob-heap and vector access,
HNSW insert/search, graphs, the ingestion pipeline and CQL, so the whole
engine is reachable from Python as-is.

> **Tier-2 upgrade path:** these bindings are deliberately thin. When an
> in-process embedding callback (CQL `SEARCH`), GIL-free concurrency or
> lower per-call overhead is needed, the documented upgrade is
> **nanobind** (or pybind11) over the same C API — mirrored on the Rust
> side by `bindings/rust`. Everything in this package is additive, so a
> nanobind package can land beside it without churn.

## Install-free usage

```bash
# build the engine once (repo root):
cmake -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build -j16

cd bindings/python
PYTHONPATH=. python3 examples/quickstart.py   # auto-finds ../../build/libapeiron.so
```

Library lookup order: the `APRN_LIB` environment variable → automatic
`build*/libapeiron.so` discovery by walking parent directories → system
loader. Point `APRN_LIB` at the library when several checkouts coexist.

Nothing here pip-installs anything. `pyproject.toml` exists for
packaging metadata only (`apeiron-native`, dependency `numpy`, pytest
under the `test` extra); running the tests uses the interpreter's
already-present `numpy`/`pytest`:

```bash
cd bindings/python
PYTHONPATH=. APRN_LIB=<repo>/build/libapeiron.so python3 -m pytest tests/ -q
```

## API tour

```python
import numpy as np
import apeiron_native as ap

ap.version()                                   # engine version string
ap.load_library("/path/libapeiron.so")         # optional explicit load

with ap.Arena("docs.aprn") as arena:           # create/open (RAII)
    arena.entity_count, arena.capacity, arena.embedding_dim

    # ingestion — three embedding providers:
    with ap.Pipeline.stub(arena, embed_dim=8) as pipe:      # random vecs
        chunks, nodes = pipe.ingest_file("doc.txt")
    # ap.Pipeline.external(arena, cmd, embed_dim=384)      # subprocess (below)
    # ap.Pipeline.file(arena, "emb.bin", embed_dim=384)    # precomputed

    v = arena.get_vector(0)                      # copying access -> ndarray
    row = arena.vector_block()[0]                 # zero-copy row (see below)
    chunk0 = arena.text_block().entity_text(0)    # zero-copy text lookup

    with ap.Hnsw(arena, 8) as index:             # attaches to persisted index
        index.search(v, k=3)                     # [(entity_id, distance), ...]
        index.node_count

    with ap.Graph(arena.entity_count) as graph:
        graph.add_edge(0, 1, weight=0.9, length=0.5)
        print(ap.cql("STATS", graph=graph))
        with ap.Hnsw(arena, 8) as index:
            print(ap.cql("NEAREST 0 k=2", graph=graph, hnsw=index))
```

All failures raise `ap.ApeironError`, whose `.last_error` carries the text
of the library's `aprn_last_error()` (and `.api` names the failing
`aprn_*` function when known).

| Class | Surface |
|---|---|
| `Arena` | context manager; `flush()`, `close()`; `entity_count`, `capacity`, `embedding_dim`; `get_vector(eid)→ndarray`, `blob_read(off, len)→bytes`; `vector_block()`, `text_block()`, `superblock()` |
| `Hnsw` | context manager; `insert(eid)→node id`, `search(query, k)→[(eid, dist)]`, `node_count` |
| `Graph` | context manager; `add_edge(src, dst, weight, length)`, `degree(node)`, `num_nodes`, `num_edges` (directed count; `add_edge` stores both directions) |
| `Pipeline` | context manager; constructors `stub`/`external`/`file`; `ingest_file(path)→(chunks, hnsw_nodes)` |
| `cql(query, graph=None, hnsw=None)→str` | CQL execution; result text is freed via `aprn_free_string` |
| `embed_server` | serve a Python callable as the external embedder (below) |

## Zero-copy views (true `np.memmap`)

`Arena.vector_block()` returns a `VectorBlockView` backed by one
read-only `np.memmap` of the arena file; rows are strided `np.ndarray`
views sharing that mapping (`np.shares_memory` is true, views are
read-only, pages fault in lazily — no copying). A single whole-file memmap
is used because `np.memmap` requires page-aligned data offsets while
blob-heap offsets are arbitrary byte positions.

Every offset is **derived from the repo's own headers, not guessed** —
the derivation is documented line-by-line in
`apeiron_native/_layout.py`:

- the 4096-byte superblock sits at file offset 0
  (`include/apeiron/core/Superblock.hpp`, `static_assert`-pinned);
- blob-heap offsets are relative to `blob_heap_offset` (byte 112), so
  entity `e`'s vector is at absolute
  `blob_heap_offset + vector_base_offset (byte 152) + e*dim*4` — the
  exact formula `aprn_get_vector` uses;
- the text region base is pinned by the persisted offset table itself
  (last entry's end), mirroring `aprn_cql_execute`;
- `entity_text(eid)` resolves entity→chunk through the persisted HNSW
  node metadata (256-byte header + 16-byte per-node meta, node order ==
  chunk order).

`tests/test_views.py` asserts every memmap row is byte-equal with
`aprn_get_vector`, and that the HNSW-derived `entity_ids` match the
ingested entities — the derivations are verified, not assumed.

**Scope note (inherited from the C API's own conventions):**
`vector_base_offset` is republished by every ingest/`aprn index` run —
last writer wins — so the view (like `aprn_get_vector`) exposes the most
recent run's vector block. Entities from older runs are not addressable by
the linear formula once a newer run republishes the base; on arenas
built by a single ingest run (the common case) every live entity is
covered. When an ingest run's entity ids did not start at 0 (recycled
ids), leading rows of the block belong to older blob data — check
`VectorBlockView.entity_ids` for the exact live mapping.

## Python-callable embedding providers

The C ABI has no in-process embedding callback, so `apeiron_native`
serves any Python callable in a subprocess over the same
length-prefixed protocol as `scripts/embed.py --server`
(u32-LE length + raw bytes in, u32-LE length + float32-LE out; stdin
EOF = clean shutdown):

```python
from apeiron_native.embed_server import embed_cmd

def embed(text_bytes: bytes) -> list[float]:   # your model/callable
    ...                                        # return exactly dim floats

cmd = embed_cmd("mypkg.embedders:embed", dim=384)
with ap.Pipeline.external(arena, cmd, embed_dim=384) as pipe:
    pipe.ingest_file("docs.txt")
```

The subprocess must be able to import `apeiron_native` and your module
(usually just `PYTHONPATH`). `embed_cmd` always embeds the `--server`
token, which is what switches Apeiron into the persistent-protocol mode.

## Known gaps (honest, by design)

- **`Hnsw.insert` positive path:** a *fresh* insert of an entity that
  has a vector but no HNSW node yet is not reachable purely through the C
  API — there is no `aprn_blob_append`, so vectors can only appear via
  the pipeline or `aprn index`, and both insert everything they
  ingest. `insert()` is implemented (it works whenever such vectors
  exist, e.g. multi-run arenas whose insert stopped early) and its guard
  paths are tested; full standalone insert coverage arrives with the
  nanobind upgrade or a future `aprn_blob_append`.
- **CQL `SEARCH`** requires a text→vector embedding callback the C ABI
  does not provide yet; it fails gracefully with "No embedding provider
  available" (the embed-server subprocess above covers ingestion, and a
  nanobind callback would cover querying).
- **`Arena.blob_read` returns a copy** (the C pointer's lifetime is
  tied to the arena handle); the zero-copy path is the vector/text
  views.

## Tests

```bash
cd bindings/python
PYTHONPATH=. APRN_LIB=<repo>/build/libapeiron.so python3 -m pytest tests/ -q
```

The suite covers: library resolution (`APRN_LIB`, auto-search, bogus path),
arena lifecycle and counts, blob reads vs raw file bytes, stub/file
ingest (file vectors round-trip **exactly**), the external
embed-server subprocess end-to-end, HNSW attach/search/guards, CQL
HELP/STATS/SELECT/NEAREST/SEARCH roundtrips, zero-copy view consistency
vs `aprn_get_vector`, the embed-server protocol (in-process and
subprocess), and arenas built by the `aprn` CLI opened through the
package.
