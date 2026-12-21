# Architecture and design decisions

[Documentation](../README.md) · [Arena format](storage.md) · [Algorithms](algorithms.md) · [C++ manual](../reference/cpp.md)

Apeiron uses two kinds of neighborhood. The first answers “which vectors are close?” The second answers “what relationships can I traverse, infer or measure?” Keeping them separate lets an analyst test a new link without rebuilding the search index or changing distances for every other reader.

![The CLI and TUI use ArenaSession. C clients provide handles. The query executor uses mapped data and an in-memory graph.](../assets/architecture.svg)

## Ownership and boundaries

| Layer | Owns or controls | Main entry points |
| --- | --- | --- |
| Platform | File descriptor or handle, mapping and synchronization | [MemoryMap](../../src/platform/MemoryMap.cpp) |
| Persistent state | Superblock, live bits, component metadata, dense storage, index and blob regions | [HyperArena](../../src/core/HyperArena.cpp), [Superblock](../../include/apeiron/core/Superblock.hpp) |
| Index | Search layers and entity references in the mapped graph region. A callback resolves vectors. | [HNSWIndex](../../src/core/HNSWIndex.cpp), [SIMD kernels](../../src/core/SimdVec.cpp) |
| Working graph | Adjacency lists, edge properties, node-to-entity mapping and mutable scratch | [Graph](../../src/core/Graph.cpp) |
| Stored edges | Fixed-size edge records persisted in the arena, loaded into the working graph on open | [EdgeStore](../../src/core/EdgeStore.cpp) |
| Systems | Ingestion, graph updates, clustering, persistence intervals and consistency reports | [Systems headers](../../include/apeiron/systems/) |
| Session | Arena, attached index, graph, ID maps, text table, community labels and embedding provider | [ArenaSession](../../src/ArenaSession.cpp) |
| Query | Token stream, typed statement, dispatch and formatted or structured result | [Query implementation](../../src/query/) |
| Clients | Configuration, handle lifetime, rendering and interaction | [CLI](../../src/main.cpp), [TUI](../../src/ui/TuiApp.cpp), [C boundary](../../src/bindings/apeiron_c.cpp), [viewer](../../src/viz/main_viz.cpp) |
| IPC | Engine-to-viewer stream of snapshots, deltas and events | [IpcServer](../../src/ipc/IpcServer.cpp), [Protocol](../../include/apeiron/ipc/Protocol.hpp) |

The public C++ namespace is `apeiron`. The [umbrella header](../../include/apeiron/Apeiron.hpp) includes the core, systems, query, session and UI types. C consumers include a separate [C header](../../include/apeiron/bindings/apeiron_c.h).

## Write path

1. `cmd_ingest` resolves settings, opens or creates an arena and chooses a provider. `read_documents` selects a reader by extension. `DocumentChunker` emits ordered byte slices.
2. `IngestPipeline` embeds chunks in order and appends contiguous float rows. A second pass appends text, then its offset table. Publishing the table, width and vector base makes them discoverable on reopen.
3. The entity manager allocates IDs. The pipeline tracks the association between allocated IDs and insertion slots. When possible, it shifts the published vector base to preserve direct addressing.
4. HNSW inserts references to the allocated IDs and obtains vector data through a callback. The pipeline builds the kNN graph from `graph_k` HNSW hits per passage, and the run saves it to the persisted [edge store](storage.md#edge-store). The CLI finishes with a flush.

The ordering favors consecutive vector reads and small, simple address calculations. It also means a failure after appending vectors can precede any entity allocation. Counts alone cannot roll back partial writes. See [recovery](../guides/operations.md#rebuild-and-recovery).

The binary `index` path starts with entity allocation, writes a matrix and publishes the vector base. It bypasses extraction and the text table. Use it on an empty arena.

## Read path

**Binary query.** `cmd_query` attaches directly to the stored HNSW index and supplies a blob-backed vector accessor. It issues a search for each input row. This avoids building a full analysis graph and returns arena entity IDs.

**Arena-backed CQL, dashboard and rendering.** `ArenaSession::open` maps the existing file, resolves the dimension from the header or HNSW fallback and attaches to the index. It enumerates live entities in ascending order and loads the graph from the persisted edge store. Only an arena without committed edges falls back to the historical rebuild: for each available vector it requests `graph_k` hits, translates the results, removes self-matches and adds undirected links.

A read-only session performs that rebuild only when something needs the graph: any CQL statement except `HELP`, `graph()`, a pin, or introspection. Vector, text and index reads never pay for it, so `aprn recall` and `aprn cite` on a legacy file build no graph. A writable open of an arena with no store carved rebuilds at once and commits the result, which is the legacy migration. A carved but never-saved store is not written implicitly: `persist_edges()`, `aprn graph build` or a curation write commits it. It reads available community labels and reconstructs text lookup. Reuse a session for multiple questions.

**One resolver for every client.** `aprn cql -f`, the C `aprn_session_*` calls, the Python `ArenaSession` and ctypes `Session`, the agent backend and the Rust `Session` all open the arena through `ArenaSession`. They report the same introspection — graph source, generation, counts, edge types and capabilities — and return the same rows. Only `backend` differs.

**C ABI graph handles.** `aprn_cql_execute` constructs a temporary context around handles supplied by the caller. It can attach vector and text callbacks through an index. It does not load the session's stored graph or attach a text encoder. An empty graph with N allocated nodes has N isolated nodes. A caller wanting graph analysis must supply edges.

## Three identities for one passage

A fresh run can make every ID look identical. Deletion and reuse reveal the distinction.

| Identifier | Width | Interpretation |
| --- | --- | --- |
| Arena entity | 64 bits | Slot in the live bitmask and component columns. May be recycled. |
| HNSW node | 32 bits | Insertion slot. Its metadata holds the actual entity ID. |
| Graph node | 32 bits | Dense position in the session's sorted live-entity list. Used by CQL. |

Suppose insertion order is `[9, 2, 5]` and these are the only live entities. The session enumerates `[2, 5, 9]`. HNSW slot 0 refers to entity 9, which is graph node 2. In a matching single-run text table the passage is entry 0. Treat this as an ID translation example. A noncontiguous vector block has additional [addressing constraints](storage.md#vector-and-text-addresses).

Use `node_of(entity)` and `entity_of(node)`. Store your own document key if identity must survive a complete rebuild. A graph node ID alone is meaningful only in its graph.

## Query execution

The lexer emits tokens with offsets. The recursive-descent parser produces a variant of typed statements. `Executor::run` handles parse errors and `execute` dispatches with `std::visit`. `ExecutorContext` connects the executor to its environment through pointers and functions for vectors, text, embedding, entity translation and nearest-neighbor search.

The executor copies the context. It retains the latest Mapper result inside that copy. This is why reusing the **executor** matters even when two executors share one graph. A graph update is visible to both. A Mapper result stored by one executor is private to it. The dashboard holds its executor across input events. See the [statement table](../CQL_USAGE.md#commands) for effects.

**One owner per live session.** The graph, executor and event log are not thread-safe. In `aprn tui` with IPC on, every user of the session goes through one owner lane ([OwnerLane](../../include/apeiron/core/OwnerLane.hpp)): the dashboard holds it for each input event and frame, the shell for each statement, and the IPC server for each viewer command and each snapshot capture. A capture reads the graph and the event watermark in one turn and releases the lane before the force layout, encoding and socket writes. Viewer commands wait in a bounded queue: a full queue answers `busy`, shutdown answers `cancelled`, and neither runs the command. Each request gets exactly one reply and none is retried. A viewer's commands run one at a time, in arrival order, on a runner thread of their own, so the server keeps reading that viewer's frames meanwhile. A `CancelRequest` (type `0x84`, carrying the command's id) answers a queued command `cancelled` without running it. For the running command it requests a stop, and the command answers with its own stopped result. A viewer that only disconnects cancels nothing.

**Malformed frames are refused, unknown ones are ignored.** Each decoder in [Protocol](../../include/apeiron/ipc/Protocol.hpp) returns an error for a payload that is not a map of the requested type, or whose fields are missing or wrongly typed. A header that declares more elements than the payload has bytes is refused before anything is reserved, in the decoders and in snapshot files alike ([MsgpackLimit](../../include/apeiron/core/MsgpackLimit.hpp)); MessagePack would otherwise reserve the declared count first, 128 GiB for five bytes declaring 2^32 - 1 map entries. Refusal also covers an integer wider than its field: an edge change's kind and edge type are one byte each, so 256 is refused rather than wrapped to 0 (an add). A value that fits but that this build does not know is kept: an event type or edge-change kind from a newer engine decodes, and the viewer applies it as nothing, so an older viewer keeps up with a newer engine. Unknown map keys are skipped for the same reason. `IpcFuzz.*` holds the decoders to this with seeded mutations of every message type.

**Live views are sequenced.** Events are identified by (stream, sequence): a new listener is a new stream ([LiveSequencer](../../include/apeiron/ipc/LiveSequencer.hpp)). A snapshot is installed as state through its watermark. Its event tail, with its sequence range and a truncation flag, indexes the timeline only. Later events are applied once: repeats are dropped, a conflicting repeat or a hole stops incremental application until a fresh frame arrives, and a stream change starts over. A viewer whose queue overflows (four times the frame cap) loses its queued events and gets a fresh snapshot instead; the recorder never waits on it. The viewer labels its origin as a file, live, pinned, resynchronizing, legacy or stale. A pinned view buffers incoming frames unapplied, within a budget, and replays them through the same checks when it resumes. A buffer over budget is dropped and the view resyncs.

**Generations and pinned views.** A session numbers its readable state. `ArenaSession::identity()` returns a `generation` and the parts it summarizes: the graph source, the working and committed graph revisions, and digests of the community labels and live rows. The generation advances whenever any of these changes. Every statement's result records the generation it was admitted at, before it ran. A `PREDICT` result therefore names the state it read, not the state it left. A stopped statement changes nothing, so the generation stays. `ArenaSession::pin()` returns a [PinnedView](../../include/apeiron/PinnedView.hpp): an immutable copy of the graph, labels, live rows, text table and metadata values. One copy serves each generation. Later predictions, edits, deletes, inserts or `COMMUNITY` runs never change its answers; a `WHERE metadata[...]` on a view reads the values of its generation, and a metadata, tag or note edit advances the generation. Its executor context refuses every effect and can run on another thread while the owner continues. Vector and text bytes are still read from the arena mapping at the addresses captured at pin time. Arena writes append, so those bytes do not change, but the session must stay open while views are in use. `NEAREST` on a view uses the pinned graph, not the live HNSW index.

## Persistence and lifetime

| State | Lifetime | After reopening |
| --- | --- | --- |
| Entity mask, component descriptions and arrays | File | Reattached |
| Canonical vectors, raw text, latest text table and HNSW | File | Reused through offsets |
| Community labels | Session vector, optionally a typed column | Loaded if previously written |
| Mapper memberships | Executor | Recompute. Only one cluster ID per entity can be saved. |
| Dimension-zero merge heights | Optional topology column | Available to component readers |
| Session graph | Edge store in the file; edits in memory | Loaded from the edge store. `graph_k` matters only for the HNSW rebuild of an arena without one |
| Predicted links and path conductivities | Session working graph | Lost. Curation and DML save only the committed relations; an explicit C++ `persist_edges()` saves the whole working graph ([curation](../guides/operations.md#curation-and-the-provenance-log)) |
| Force positions and sheaf highlighting | UI | Recomputed at launch |

**One writer.** A writable session (and `aprn ingest` into an existing arena) holds an exclusive advisory lock on the sidecar `<arena>.lock` for its lifetime ([WriterLock.hpp](../../include/apeiron/core/WriterLock.hpp)). A second writable open, in the same process or another, is refused with the cause instead of working on a private copy whose save would erase the first writer's acknowledged changes (conformance review 7fea3c6, finding 03). The lock, the journal and the companions follow the arena's canonical path, so a symlink, a symlinked directory or another spelling of the path reaches the same lock and the same ledger. A writer also locks the arena file itself, which every name of it shares, and a writable open refuses a file with more than one name (hard links): each name would keep its own companions (conformance review 6ae6cee, finding 2.3). Platforms without `flock` refuse writable opens. Readers do not take the writer lock; they take a shared lock on `<arena>.readers`, which an in-place write (anything under the [write journal](storage.md#write-journal)) holds exclusively until its commit, so a reader is never admitted to uncommitted bytes and a write never begins under a reader (finding 2.2). The lock is advisory: raw `HyperArena` writers and other tools that ignore it are not stopped. There is no general transaction across operations; a stale writer is refused at open rather than reconciled at publication. Keep mappings alive while any attached index, borrowed span or callback may access them. Session resources held through owning pointers keep their addresses stable when the session moves. Destroy executors and stop workers before releasing their backing resources.

**Parallel prediction.** A scan can distribute scoring across workers with per-thread scratch over a shared, read-only simple projection. The merge runs in source order, so the top-k, counters and partial cut are identical for every worker count. Insertion is sequential. The runner serializes its own scans, while unrelated readers and writers still require coordination. Even `Graph::common_neighbors` uses mutable scratch. See [benchmark design](../../benchmarks/README.md).

## Implementation boundary

The original design called for a knowledge engine that could infer connections and feed them back into discovery. In 0.9.0, prediction changes a working graph and the graph can change `NEAREST` ranking. This preserves the distance-based HNSW structure.

The persistent [edge store](storage.md#edge-store) is active: ingestion writes the kNN graph into it, curation operations update it, and every session loads it on open. The superblock is published copy-on-write with an epoch, a checksum and a backup copy, so an interrupted flush leaves a valid header for the next open. Appends through `aprn ingest` are staged and published by rename, writable sessions hold the writer lock, and `LOAD`, `INSERT` and session ingests run under a [rollback journal](storage.md#write-journal) that a failure or the next writable open after a crash applies. Curation edits have no transactional rollback.

The Python package has a ctypes layer with NumPy views and a nanobind extension (`apeiron_native._native`) with in-process sessions and callbacks; Rust uses a hand-written C ABI mirror. The `apeiron.agent` natural-language agent backs `aprn ask` and needs an llmcore provider for real questions. The graphical viewer `aprn-viz` reads snapshots or attaches to `aprn tui` over [IPC](../reference/cli.md#live-view-over-ipc).
