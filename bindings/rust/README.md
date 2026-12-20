# Apeiron Rust bindings

[Documentation](../../docs/README.md) · [Read the sample arena](../../docs/reference/bindings.md#read-the-same-file-from-rust) · [C ABI](../../docs/reference/c.md)

Safe, zero-dependency Rust bindings for the Apeiron engine's C API
(`libapeiron.so`). Each opaque C handle (`aprn_arena_t`, `aprn_hnsw_t`,
`aprn_graph_t`, `aprn_pipeline_t`) is wrapped in an owning RAII type; the
raw declarations live in `src/ffi.rs` and are **hand-written** — no bindgen,
so no libclang prerequisite, but the declarations are kept in sync with
`include/apeiron/bindings/apeiron_c.h` by hand (every item in `ffi.rs`
names the header function and line range it mirrors). The mirror is not
complete: `aprn_graph_add_edge_full` (typed edges with conductivity) has
no declaration yet, so Rust graphs carry only weight and length.

## Toolchain

* Verified with `rustc 1.100.1 (20ddd0171 2026-11-25)` / `cargo 1.100.1 (3acc79c0c 2026-11-05)`.
* MSRV: **1.64** (the crate uses nothing newer than `core::ffi::*`, which
  stabilized in 1.64). No `dependencies` or `dev-dependencies` —
  `cargo` needs no network access for this crate.
* Edition 2021, crate name `apeiron`, lib name `apeiron`.

## How `libapeiron.so` is found

The Rust side links against the shared library produced by the C++ build.
`build.rs` resolves it at **link time**, in this order:

1. `$APRN_LIB` — explicit path to a `libapeiron.so`, if the file exists.
2. `<crate>/../../build/libapeiron.so` — the in-tree CMake build (i.e.
   `<repository>/build/libapeiron.so`).

If neither exists, `cargo` fails in `build.rs` with instructions that name
`$APRN_LIB` when it is set, else the default lookup path. The resolved directory
is emitted as both a linker search path (`cargo:rustc-link-search`) and an
rpath (`cargo:rustc-link-arg=-Wl,-rpath,…`), so test/example binaries
find the `.so` at run time with **no environment variables**.
`LD_LIBRARY_PATH` still overrides the embedded rpath if you want to point
runs at a different build.

## Build

From the repository root, build the shared library, then the crate. The [build guide](../../docs/guides/build.md) also covers local dependency caches.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --target apeiron --parallel 4
export APRN_LIB="$PWD/build/libapeiron.so"
cd bindings/rust
cargo build --locked
```

Run the next commands from `bindings/rust`. If you use this crate as a dependency of another executable, make sure that executable's loader can find the library at runtime.

## Test

```sh
cargo test                 # 25 integration tests + doc tests, no env vars needed
APRN_LIB=/path/to/libapeiron.so cargo test   # equivalent, explicit lib
LD_LIBRARY_PATH=/path/to/dir cargo test       # override at run time only
```

The integration tests are real end-to-end runs against the engine: they
create arenas in the system temp dir, ingest generated prose through the
stub pipeline, attach to the persisted HNSW index, search by vector, build
graphs, and execute CQL (`HELP`, `STATS`, `NEAREST`, `SEARCH`).

## Examples

```sh
cargo run --example open_and_stats      # create arena, metadata, CQL HELP/STATS
cargo run --example ingest_and_query   # ingest -> hnsw search -> CQL NEAREST/STATS
```

Both write a small `demo.aprn` under `/tmp/apeiron-rust-eg*` and print its
path so you can inspect it with `aprn info`.

## API tour

This excerpt assumes a fresh output path and an input that yields at least two chunks. For a runnable program, see [ingest_and_query.rs](examples/ingest_and_query.rs).

```rust
use apeiron::prelude::*;

// Arena: create-or-open, flush, metadata, vector/blob reads.
let arena = Arena::create("/tmp/demo.aprn".as_ref(), 8, 1024)?;
assert_eq!(arena.entity_count(), 0);  // use a fresh file
arena.flush();

// Ingestion pipeline: stub / external-command / file-backed embedders.
let mut pipeline = Pipeline::create_stub(&arena, 16, 256, 5)?;
let stats = pipeline.ingest_file("/tmp/input.txt".as_ref())?;
// stats.chunks, stats.hnsw_nodes

// HNSW: attach to the index the pipeline built, then search by vector.
let hnsw = Hnsw::create(&arena, 16, 0, 0, 0)?;      // 0 = C++ defaults
let query = arena.get_vector(0, 16).unwrap();
let hits: Vec<SearchResult> = hnsw.search(&query, 5)?; // {entity_id, distance}

// Graph: undirected edges; add_edge stores both directions.
let mut graph = Graph::create(arena.entity_count() as u32)?;
graph.add_edge(0, 1, 1.0, 0.5)?;
assert_eq!(graph.degree(0), 1);
assert_eq!(graph.num_edges(), 2);

// CQL: result strings; parse/runtime errors arrive inside the string.
let out = cql::execute("NEAREST 0 k=5", Some(&graph), Some(&hnsw))?;

// A session resolves the arena like `aprn cql -f`: stored edges, text,
// vectors. Results carry the generation; introspect() is JSON text.
let session = Session::open("notes.aprn", true, 0)?;
let json = session.cql_json("STATS", cql::Effects::NONE)?;
let info = session.introspect()?;

// CQL dialect 2: branches and named results across calls, one
// aprn.result/2.0 envelope (JSON text) per statement, the UX-01 exit class.
let q = Cql2Session::open(&session, None, None)?;
let run = q.run("PREDICT max=10 AS p; FORK b FROM base; USE b; APPLY p", true)?;
assert_eq!(run.exit_code, 0);

version() // engine version string, e.g. "0.9.0"
```

## Error model

Every fallible entry point returns `apeiron::Result<T>`. `Error` is a
hand-rolled enum (no thiserror):

| Variant | Raised when |
|---|---|
| `Error::LastApi(String)` | an `aprn_*` call failed; text copied from `aprn_last_error()` (a placeholder text is used when the C side fails without setting the buffer) |
| `Error::NulString(..)` | a path/command/query contained an interior NUL byte |
| `Error::NonUtf8(..)` | a path was not valid UTF-8 (the C API takes UTF-8) |
| `Error::Io(..)` | a wrapper-side filesystem op failed |
| `Error::DimensionMismatch { .. }` | a vector length (or attach-time `dim`) disagrees with what the C side would read — rejected because passing it on would read out of bounds |
| `Error::NodeOutOfRange { .. }` | a graph node id >= `num_nodes` — rejected because the C++ side would throw `std::out_of_range` across the C ABI |

CQL parse errors and in-query runtime errors (e.g. `SEARCH` without an
embedding provider) come back **inside** the returned `String` as
`"Error: ..."` — only a NULL return (allocation failure, NULL query) maps
to `Err`.

## Safety notes

* **One handle, one owner, freed once.** Each wrapper holds exactly one raw
  handle in a private field, is not `Clone`, and its `Drop` calls the
  matching `_destroy` exactly once. `Hnsw`/`Pipeline` additionally
  borrow the `Arena` (`Hnsw<'a>`), which makes the C API's "arena must
  outlive the handle" contract a compile-time guarantee.
* **No `Send`/`Sync`, on purpose.** The wrappers hold raw pointers,
  Apeiron arenas are single-writer, and the C API does no internal
  locking while its error channel (`aprn_last_error`) is thread-local.
  Handles are meant to stay on the thread that created them; the
  auto-trait negativity of raw pointers does this for free.
* **Zero-copy C pointers are copied immediately** (`get_vector` →
  `Vec<f32>`, `blob_read` → `Vec<u8>`): the C pointers are only valid
  while the owning arena handle lives, so borrowing them out would be
  unsound in any API that also offers `Drop`-based ownership.
* `cql::execute` frees the engine's result string with
  `aprn_free_string` on both the success and the NULL/error path, and
  captures `aprn_last_error()` before any further `aprn_*` call (the
  message pointer is only valid until the next call on that thread).

## C API rough edges found while writing these bindings

These were engine and header issues, not binding issues. Most are fixed on the C side now; what remains is guarded in the wrapper or documented on the method:

1. *(Fixed in wave 194.)* `aprn_graph_add_edge` let `std::out_of_range` cross the C ABI, and `aprn_graph_create` had no error handling. Every C entry point now catches; an edge past the node count adds nothing and sets `aprn_last_error`, and `aprn_graph_create` returns NULL above 2^28 nodes. The wrapper still checks node ids first, to report the offending id.
2. *(Fixed in the header.)* `aprn_blob_read` is all-or-nothing, and the header now says so: any range past the used heap, or one whose end would pass 2^64, returns 0 bytes. The wrapper maps that to `None`.
3. *(Fixed in the engine.)* `aprn_arena_open` used to honour a stale `size_mb` on reopen and serve garbage. An existing arena now maps at its own size, and a file that is not an arena is refused and left as it was (wave 196; it used to be formatted). `Arena::open_read_only` still passes the file's length, which is harmless.
4. *(Fixed in waves 194 and 197.)* `aprn_hnsw_insert` returned `UINT32_MAX` without setting `aprn_last_error`. It now names the reason: an id past the entity capacity, an entity without a vector, a full index, or a read-only arena.
5. Through the pure C API, a *successful* `aprn_hnsw_insert` is unreachable: insert requires the entity's vector to exist, and any pipeline ingest persists a pre-populated HNSW index that later `aprn_hnsw_create` calls attach to (the header says those nodes "must not be inserted again"). The bindings cover insert via its failure paths and search via attach.
6. There is no C accessor for an HNSW index's persisted dimension. `aprn_hnsw_create` refuses a `dim` other than the arena's recorded `embedding_dim` (wave 194), and the wrapper checks it first, reporting `DimensionMismatch`, and enforces query lengths against it.
7. *(Fixed in wave 194.)* `aprn_get_vector` performed no validation, so an id near 2^59 wrapped to vector 0 and another `dim` read across vectors. It now takes the arena's dimension, an id below the capacity and an offset that cannot wrap. Within those bounds it cannot tell a live entity from a free slot: use ids from ingestion.
8. `aprn_cql_execute` can return NULL without setting `aprn_last_error` (allocation failure), and `SEARCH` is documented to fail with "No embedding provider available" until the ABI grows a text→vector callback.

## Upgrading to bindgen

`src/ffi.rs` is a faithful, line-referenced mirror of `apeiron_c.h`, so
switching to generated bindings later is mechanical: install `bindgen`
(requires libclang), generate from `include/apeiron/bindings/apeiron_c.h`,
and diff against `ffi.rs` — the declarations, names, and types match the
header exactly, so any drift the generator finds is exactly the drift a
hand-maintained file would need to fix. Until then, header changes must
be applied to `ffi.rs` by hand; the layout guard at the bottom of the
file catches ABI drift of `aprn_search_result_t` at compile time.

## Layout

```
bindings/rust/
├── build.rs              # locates libapeiron.so, emits -L and rpath
├── Cargo.toml             # zero dependencies, MSRV 1.64, edition 2021
├── examples/              # open_and_stats, ingest_and_query
├── src/
│   ├── ffi.rs              # raw extern "C" mirror of apeiron_c.h
│   ├── error.rs            # hand-rolled Error enum + Result alias
│   ├── arena.rs            # Arena (open/create/flush/metadata/vectors)
│   ├── hnsw.rs             # Hnsw (insert/search/node_count), SearchResult
│   ├── graph.rs            # Graph (add_edge/degree/num_*)
│   ├── pipeline.rs          # Pipeline (stub/external/file), IngestStats
│   ├── cql.rs              # cql::execute, execute_with_effects, Effects
│   ├── session.rs          # Session (same resolver as `aprn cql -f`)
│   └── lib.rs              # prelude, version(), crate docs
└── tests/                  # 6 integration suites + shared helpers
```
