# apeiron_native — Python bindings for Apeiron

[Documentation](../../docs/README.md) · [Read the sample arena](../../docs/reference/bindings.md#inspect-the-walkthrough-from-python) · [C ABI](../../docs/reference/c.md)

The package uses ctypes to call `libapeiron.so` and NumPy to expose mapped vector rows and text bytes. It needs the shared library and NumPy. No compiled Python extension is required.

## Install-free usage

From the repository root, build the shared library and CLI, then run the example in the package directory.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --target apeiron aprn --parallel 4
export APRN_LIB="$PWD/build/libapeiron.so"
cd bindings/python
PYTHONPATH=. python3 examples/quickstart.py
```

The loader checks an explicit `load_library(path)`, then `APRN_LIB`, nearby `build*/libapeiron.so` files and the system loader. Set the environment variable before importing the package when several builds coexist.

## API tour

```python
from tempfile import TemporaryDirectory
from pathlib import Path
import apeiron_native as ap

print(ap.version())
with TemporaryDirectory() as tmp, ap.Arena(Path(tmp) / "docs.aprn") as arena:
    arena.entity_count, arena.capacity, arena.embedding_dim

    # ingestion — three embedding providers:
    with ap.Pipeline.stub(arena, embed_dim=8) as pipe:      # random vecs
        chunks, nodes = pipe.ingest_file("../../docs/examples/fieldnotes.jsonl")
    # ap.Pipeline.external(arena, cmd, embed_dim=384)      # subprocess (below)
    # ap.Pipeline.file(arena, "emb.bin", embed_dim=384)    # precomputed

    v = arena.get_vector(0)                      # copying access -> ndarray
    row = arena.vector_block()[0]                 # zero-copy row (see below)
    chunk0 = arena.text_block().entity_text(0)    # decoded string

    with ap.Hnsw(arena, 8) as index:             # attaches to persisted index
        index.search(v, k=3)                     # [(entity_id, distance), ...]
        index.node_count

    with ap.Graph(arena.entity_count) as graph:
        graph.add_edge(0, 1, weight=0.9, length=0.5)
        print(ap.cql("STATS", graph=graph))
        with ap.Hnsw(arena, 8) as index:
            print(ap.cql("NEAREST 0 k=2", graph=graph, hnsw=index))
```

Native call failures can raise `ap.ApeironError` with `.last_error` and `.api`. Argument validation can also raise Python exceptions. CQL errors may appear inside the formatted response. An explicit `Graph(n)` starts with no edges. Unlike the CLI session, this C-backed `NEAREST` can include the input node.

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
read-only, pages fault in lazily — no copying). The whole-file mapping allows the package to address arbitrary blob offsets. See [the layout reader](apeiron_native/_layout.py) and [arena format](../../docs/design/storage.md) for details.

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

## Limitations

- The normal ingestion path already indexes the vectors it writes. `Hnsw.insert` requires a preexisting row without an index entry, and the C ABI lacks a standalone blob append function.
- `SEARCH` requires a text encoder callback that the C ABI does not expose. For a vector you have already computed, call `Hnsw.search`.
- `Arena.blob_read` and `Arena.get_vector` copy data. For mapped slices use `vector_block` or `text_block().chunk_bytes`.

## Tests

From `bindings/python` with pytest available, run the following.

```sh
PYTHONPATH=. APRN_LIB="$PWD/../../build/libapeiron.so" python3 -m pytest tests/ -q
```

The suite covers library resolution (`APRN_LIB`, auto-search, bogus path),
arena lifecycle and counts, blob reads vs raw file bytes, stub/file
ingest (file vectors round-trip **exactly**), the external
embed-server subprocess end-to-end, HNSW attach/search/guards, CQL
HELP/STATS/SELECT/NEAREST/SEARCH roundtrips, zero-copy view consistency
vs `aprn_get_vector`, the embed-server protocol (in-process and
subprocess), and arenas built by the `aprn` CLI opened through the
package.
