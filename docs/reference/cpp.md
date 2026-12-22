# C++ developer manual

[Documentation](../README.md) · [C ABI](c.md) · [Bindings](bindings.md) · [Design](../design/architecture.md)

Use `apeiron::ArenaSession` to explore a populated arena. Use `apeiron::core::HyperArena` to create storage or manage components. Both are movable, noncopyable owners. Objects returned by reference, callbacks and spans generally borrow from them.

## Build a session client

The complete [session.cpp](../examples/session.cpp) reads the [user manual's arena](../../USAGE.md), runs several queries through one executor and prints the entity and passage for node zero. From the repository root, with `work` and `arena` still set, build against the shared library.

```sh
c++ -std=c++23 -Iinclude docs/examples/session.cpp -Lbuild -lapeiron \
  -Wl,-rpath,"$PWD/build" -o "$work/session"
"$work/session" "$arena"
```

For a CMake application that adds this source tree as a subdirectory, link the `apeiron_core` target for the static core or `apeiron` for the shared build. Enable C++23 in the application too. The targets propagate include paths and component dimension definitions. If compiling by hand, match the library's `APEIRON_EMBED_DIM` when using typed vector components. The dashboard (`ui::TuiApp`) is not in either library: link the separate `apeiron_tui` target, built when `APEIRON_BUILD_TUI` is on.

### Save community labels

The example opens read-only unless given `--save`. Test persistence on a private copy of the field notes.

```sh
cp "$arena" "$work/labels.aprn"
"$work/session" "$work/labels.aprn" --save
"$work/session" "$work/labels.aprn"
```

Look for `persisted to TopologyComponent` on the first run. The second reads the labels before running any community detection. In the reference run nodes 0–3 appeared in community 0. A different partition can change membership. A successful Louvain computation alone does not guarantee a successful column write.

## Sessions and query results

[ArenaSession::open](../../include/apeiron/ArenaSession.hpp) returns an optional and reports common load failures to stderr; the overload `open(path, options, why)` also returns the cause in `why`, so a caller that named a file can refuse with it. It expects an existing, populated index. Text search (`SEARCH`) is refused with `encoder_unavailable` when the session's encoder (`embed_cmd`, the stub, or an `embed_fn` with a declared `embed_model`) does not match the profile the arena's ledger recorded; an `embed_fn` without a declared model is used as given. Its default `Options::read_only` is **false**. Pass true explicitly for inspection. A writable open can register the topology column.

| Member | Contract |
| --- | --- |
| `arena()`, `hnsw()`, `graph()`, `communities()` | References owned by the session |
| `node_count()`, `live_entities()` | Size and ascending entity list of the session graph |
| `node_of(eid)`, `entity_of(node)` | Optional node, or entity with `kInvalidEntity` on failure |
| `get_vector(eid)`, `get_node_vector(node)` | Borrowed float pointer or null. Use `embed_dim()` elements. |
| `get_text(node)` | Copied string, empty if unavailable |
| `vec_bytes()`, `vector_base_offset()` | Row width in bytes and blob-relative base |
| `executor_context()` | Graph and callback bundle. Create `query::Executor` while its session is alive. |
| `graph_source()`, `graph_source_detail()` | Where the graph came from at open: `Loaded`, `CommittedEmpty`, `Derived` or `Withheld` ([store states](../design/storage.md#store-states)), with a one-line explanation |
| `committed_graph()` | The committed relations the edge store holds; `nullptr` on a read-only session or a withheld store |
| `apply_relation_delta(fn)`, `persist_committed()` | Apply a declared relation change to the committed relations and the working graph; save the committed relations |
| `persist_edges()` | Explicitly saves the whole working graph, predictions included, and makes it the committed relations |
| `forget_entity(eid)` | Re-indexes the session after a destroyed entity; false when alive or no node |

Set `graph_k`, `projection_cache` (the [projection sidecar](../design/storage.md#projection-sidecar) mode: `Auto`, `Off`, `Read` or `ReadWrite`), `embed_cmd`, `snippet_max_len`, `homology_sample_cap`, `graph_rerank_weight`, `graph_rerank_predicted_bonus` (0 by default), `physarum` and `community` on the options before opening. A read-only session can use a [named projection](../design/storage.md#projection-sidecar) as its graph: set `projection_name`, and `projection_build` (a `core::ProjectionRecipe`) to build or rebuild it with `graph_k`; without `projection_build` the descriptor gives the recipe and width, and a missing descriptor throws. `probe_projection()` reads the stored projection without deriving: it returns `hit` (and loads it), `missing`, `stale`, `invalid` or `off`. The helpers `named_projections`, `read_projection_descriptor` and `write_projection_descriptor` are in [ProjectionCache.hpp](../../include/apeiron/core/ProjectionCache.hpp). The C++ API does not automatically read the CLI's TOML file.

`query::parse` yields a statement or a parse error. `Executor::run` parses and executes. `execute` accepts a parsed statement. Inspect `success` before using `data`. The formatted view limits node and edge tables to 50 entries and proposal lists to 20. For complete data use [the result variant](../../include/apeiron/query/Executor.hpp).

| CQL | `QueryResult::data` alternative |
| --- | --- |
| `SELECT`, `NEAREST`, `SEARCH` | `std::vector<NodeRow>`, `std::vector<EdgeRow>` or `std::vector<ClusterRow>` according to the source. Indexed search stores raw distance in `NodeRow::ch_score`. An aggregate `SELECT` (`COUNT`, `GROUP BY`, …) returns its table as text in `message` with `std::monostate`. |
| `MATCH` | `std::vector<EdgeRow>` |
| `MAPPER` | `std::vector<ClusterRow>` with member IDs |
| `PATHFIND`, `PREDICT` | `PathResult` (mode, steps with relation keys and costs, alternatives; [`systems::find_routes`](../../include/apeiron/systems/Routes.hpp) for the search modes) or `PredictionResult` (each proposal with its path count and witness paths) |
| `EXPLAIN LINK` | `LinkExplanationResult`: every path, contribution and internal node, as [`systems::explain_link`](../../include/apeiron/systems/LinkScores.hpp) returns it. `systems::score_links` is the scan itself. |
| `HOMOLOGY`, `CONSISTENCY` | `HomologyResult` or `ConsistencyQueryResult` |
| `SUBGRAPH`, `LAYOUT` | `SubgraphResult` or `LayoutResult` |
| `STATS`, `HELP`, `DESCRIBE`, `COMMUNITY` | `std::monostate` with a message. Community detection also updates attached labels. |
| `EXPORT`, `EXPORT SNAPSHOT`, `LOAD`, `LINK`, `UNLINK`, `DELETE`, `INSERT`, `UPDATE` | `std::monostate` with a status message |

Each statement declares its possible effects: `query::statement_effects(stmt)` returns a mask of `SessionGraph`, `Labels`, `ArenaWrite` and `FileExport`. Set `ExecutorContext::permitted_effects` to refuse, before execution, anything outside the mask — for example, allow curation without file exports.

Every `QueryResult` carries `generation`, the session state the statement was admitted against. It also carries `status` (`query::Status`, [Status.hpp](../../include/apeiron/query/Status.hpp)). Its values are `Ok`, `Degraded` and `Partial`, or a negative error code matching the C ABI's reserved values. A failure also carries `error` (`QueryError`): the stage, the byte range and line and column for parse errors, what was expected, a hint, and the executor's statement number. `success` equals `status_ok(status)`; branch on the status, not on message text. For read-only work off the owner thread, `session.pin()` returns an immutable `PinnedView`. Run its `read_context()` in an `Executor`: answers never change after later edits, and every effect is refused. See [generations and pinned views](../design/architecture.md#query-execution).

Long operators can be stopped. Set `ExecutorContext::stop` to a `std::stop_token`, `deadline_ms` to a per-statement limit, or both. When calling a system directly, fill the `control` field of its config (`core::OpControl` in [OpControl.hpp](../../include/apeiron/core/OpControl.hpp)). `PREDICT`, `PATHFIND`, `HOMOLOGY` and `COMMUNITY` check the control at least every 4,096 steps. `MAPPER` checks it before each cover interval and before each breadth-first search of the eccentricity lens. `CONSISTENCY` checks it at the start of each scan chunk and per node in the metadata labeling. `IngestPipeline` reads `IngestConfig::control` after chunking and before each embedding. A stop there rewinds the run's vector blobs (`HyperArena::blob_rewind`) and returns an error starting with `kIngestStoppedPrefix`, with the arena unchanged. After the text table publishes, the run completes unless `IngestConfig::stop_in_index_build` is set. That flag is only for an output the caller discards: the run then also checks between HNSW insert batches of 64. `core::InterruptScope` ([Interrupt.hpp](../../include/apeiron/core/Interrupt.hpp)) turns Ctrl-C into a stop request for one statement, as the shell does. A stopped operator publishes nothing it did not finish and reports a `stop_reason` of `cancelled` or `deadline`. The work limits (`max_work`, `iterations`, edge and triangle caps) stay the reproducible way to bound a run.

## Create an arena and a custom column

`HyperArena` opens an arena, or creates one at a missing or empty path. Any other file throws `std::runtime_error` before anything is mapped, so it is never extended or formatted. An existing arena maps at its own size: `size_mb` applies only to creation, and `resize()` grows a file. On a read-only arena, `blob_append`, `EntityManager::allocate` and `destroy`, and a `register_component` that would add a type all throw `std::runtime_error`. `register_component` refuses an alignment that is not a power of two, and an array the dense region cannot hold. Vectors are entity-indexed: `vector_offset(id, dim)` and `vector_of(id, dim)` refuse IDs past the capacity and offsets that would wrap, and `vector_dim_problem(dim)` says why a dimension cannot address them. `Graph` holds at most `Graph::kMaxNodes` (2^28) nodes; past that it throws `std::length_error`.

This standalone example stores a numeric source key alongside a text blob. It demonstrates storage only. No HNSW index is created. Supply a fresh filename to the program.

```cpp
#include <apeiron/Apeiron.hpp>
#include <cstdint>
#include <iostream>

struct Source { std::uint64_t key; };

int main(int argc, char** argv) {
    if (argc != 2) return 2;
    using namespace apeiron;
    core::HyperArena store({.path = argv[1], .size_mb = 8, .entity_capacity = 1024});
    auto col = store.components().register_component<Source>("SourceV1");
    if (!col) return 1;
    auto id = store.entities().allocate();
    if (!id) return 1;
    auto* src = store.components().get<Source>(*col, *id);
    if (!src) return 1;
    src->key = 42;
    auto offset = store.blob_append("ice");
    if (!offset) return 1;
    store.flush();
    std::cout << src->key << " " << store.blob_read_string(*offset, 3) << '\n';
}
```

Use trivially copyable records with stable layouts. Keep strings, pointers and owning containers out of mapped columns. Store offsets and lengths for variable-size data. Check registration and allocation results. `get<T>` requires the correct registered type and a valid in-capacity ID. Check `is_alive` for IDs from outside the current allocation path.

| Interface | Operations and constraints |
| --- | --- |
| [HyperArena](../../include/apeiron/core/HyperArena.hpp) | `ArenaOptions` takes path, size in MiB, capacity, creation policy and read-only flag. Existing mappings need the actual size. Construction can throw. `flush(false)` requests synchronous writeback. |
| [EntityManager](../../include/apeiron/core/EntityManager.hpp) | `allocate`, `destroy`, `is_alive`, `count`, `capacity`, `for_each_alive`. Recycled IDs can refer to different data. |
| [ComponentRegistry](../../include/apeiron/core/ComponentRegistry.hpp) | `register_component<T>`, `find`, `meta`, `get<T>`, `array_span<T>`. Full columns include inactive slots. |
| [Components](../../include/apeiron/components/Components.hpp) | Typed vectors, topology, automata state and text references. Pipeline vectors and text use the blob heap. |
| [Blob access](../../src/core/HyperArena.cpp) | `blob_append` returns an optional offset. `blob_read` and `blob_read_string` return borrowed views. Offset zero is valid. |

## Ingest documents and search vectors

The following complete program builds a small test index. Its stub produces deterministic vectors for exercising the API. Use `FileEmbeddingProvider` or `ExternalEmbeddingProvider` for a different source of vectors.

```cpp
#include <apeiron/Apeiron.hpp>
#include <iostream>
#include <memory>

int main(int argc, char** argv) {
    if (argc != 2) return 2;
    using namespace apeiron;
    core::HyperArena arena({.path = argv[1], .size_mb = 8, .entity_capacity = 1024});
    systems::IngestConfig cfg;
    cfg.graph_k = 3;
    systems::IngestPipeline pipeline(
        arena, std::make_unique<systems::StubEmbeddingProvider>(8), cfg);
    auto run = pipeline.ingest_documents({"ocean ice", "ice and salt", "forest soil"});
    if (!run) {
        std::cerr << run.error() << '\n';
        return 1;
    }
    if (run->hnsw_nodes != run->chunks_created || !pipeline.hnsw()) return 1;
    auto get = pipeline.vector_accessor();
    const float* row = get(0);
    if (!row) return 1;
    for (const auto& hit : pipeline.hnsw()->search(row, 2))
        std::cout << hit.entity_id << " " << hit.distance << '\n';
    arena.flush();
}
```

The [pipeline](../../include/apeiron/systems/Ingest.hpp) takes ownership of its provider and borrows the arena. `ingest_file` and `ingest_documents` return `std::expected<IngestResult, std::string>`. `set_progress_callback` receives two counts. Keep the pipeline alive while using its graph, index or vector accessor. Before writing to an arena that already holds entities, the pipeline compares this run's representation profile with the arena's last recorded run (`last_recorded_run`, `profile_drift` in [Lineage.hpp](../../include/apeiron/systems/Lineage.hpp)) and refuses a different encoder, even at the same dimension (spec ING-04). Set `IngestConfig::embed_model`, or `ArenaSession::Options::embed_model` for `LOAD` and `INSERT`, to declare the model. A provider can report its own through `EmbeddingProvider::model_identity()` and `normalization()`.

For manual indexing, construct [HNSWIndex](../../include/apeiron/core/HNSWIndex.hpp) with an arena, `HNSWConfig` and an `EntityId → const float*` accessor. Keep backing rows stable. Insert each eligible entity once; it must be allocated (alive) in the arena. `insert` returns an optional internal slot. `search(query, k, ef)` returns entity and distance pairs for live entities only: a node whose entity is no longer alive, or that `retire_entity(eid)` marked retired, still guides the traversal but is never returned, and the beam widens when deletions would leave fewer than `k` hits. Retire an entity before destroying it so a recycled ID is never answered by its old node; curation's delete does this. Use `node_entity` to translate a slot. A positive explicit beam affects that search only. `set_ef_search` writes header state and requires a writable arena.

## Thread safety

The concurrency contract covers the hot allocation and search paths; anything that writes shared arena state still needs a single writer.

| Interface | Concurrent-call contract |
| --- | --- |
| [EntityManager](../../include/apeiron/core/EntityManager.hpp) | `allocate`, `destroy`, `is_alive`, `count` and `for_each_alive` are safe to call from any number of threads. Liveness bits are claimed and released with atomics on the bitmask words (`std::atomic_ref`), `entity_count` is an atomic counter, and the recycled-ID free stack is guarded by a small mutex covering only push/pop. An ID may be reused by another thread immediately after `destroy` returns. Construction, reopen and arena resize need external serialization, and component writes for one entity are not synchronized by the manager. |
| [HNSWIndex](../../include/apeiron/core/HNSWIndex.hpp) | `search` is `const` and safe from many threads at once: it only reads the graph and draws its candidate heaps and visited marks from `thread_local` scratch, so results are identical to a sequential search of the same query. `insert` (and fresh-index construction) mutates the shared graph and stays single-writer; do not run it concurrently with `search`. The vector accessor callback runs on the calling thread and must be safe for parallel reads. |
| [IngestPipeline](../../include/apeiron/systems/Ingest.hpp) | The pipeline runs from one calling thread. With `IngestConfig::threads` above 1 it parallelizes the pure CPU stages — chunking, embedding when `EmbeddingProvider::concurrent_embed_safe()` is true, and the HNSW searches that build the kNN graph — over worker threads with per-thread buffers, then merges on the calling thread. Every arena mutation happens in that serialized merge in chunk order, so a parallel run writes the same arena content as a sequential run. Providers that are not concurrent-safe keep every `embed` call serialized. |

`EmbeddingProvider::concurrent_embed_safe()` defaults to `false`; override it only for genuinely reentrant implementations. The stub provider reports `true` because it is a pure seeded hash.

## Graph and systems API

[Graph](../../include/apeiron/core/Graph.hpp) uses contiguous node IDs. `add_edge(u, v, weight, length, type, conductivity)` updates both half-edges and returns **bool**, rejecting an edge that already exists with the same target and type — check the result when several systems insert into one pair. Defaults are 1, 1, `Original` and 1 for the last four arguments. `add_directed_edge` updates one direction and returns bool with the same duplicate guard. `neighbors` borrows adjacency storage. Do not retain a span during graph mutations.

```cpp
#include <apeiron/Apeiron.hpp>
#include <iostream>

int main() {
    using namespace apeiron;
    core::Graph graph(4);
    graph.add_edge(0, 1);
    graph.add_edge(1, 2);
    graph.add_edge(2, 3);
    systems::CannistraciHebbSystem predictor;
    auto proposals = predictor.predict(graph);
    std::cout << proposals.proposals.size() << " proposals\n";
    systems::PhysarumSolver flow;
    auto result = flow.solve(graph, 0, 3);
    std::cout << systems::path_status_name(result.status) << ':';
    for (auto node : result.primary_path) std::cout << ' ' << node;
    std::cout << '\n' << ui::render_graph(graph, 80, 32, {}, false) << '\n';
}
```

| Need | Entry points |
| --- | --- |
| Distance kernels | [SimdVec](../../include/apeiron/core/SimdVec.hpp) exposes `distance_l2`, `distance_l2_sq`, `distance_cosine`, `distance_ip`, `dot_product`, `norm_sq`, `normalize` and `active_backend`. Pass matching float arrays and the element count. Kernels dispatch at runtime to the best SIMD tier the host CPU offers (scalar, AVX2, AVX-512 on x86-64; NEON on ARM64); `active_backend()` names the tier in use. On x86-64 every tier returns the same bits ([one summation order](../guides/build.md)). |
| Proposals and routes | [CannistraciHebbSystem](../../include/apeiron/systems/CannistraciHebb.hpp) separates `predict` and `predict_and_insert`; it computes `legacy_cn_v1` (`result.algorithm`), returns the exact top `max_proposals`, and reports `status` (`Partial` when `max_work` stopped it, in which case nothing is inserted). [PhysarumSolver](../../include/apeiron/systems/PhysarumSolver.hpp) `solve` takes the graph by const reference and never changes it; check `result.status` (`ok()` is true for `Found` and `Identical`) before reading `primary_path`. |
| Background scans | [AutomataRunner](../../include/apeiron/systems/AutomataRunner.hpp) borrows the graph. Use `run_once` or `start`, `last_result`, `scan_count` and `stop`. Coordinate all other graph access. |
| Communities | [louvain](../../include/apeiron/systems/Louvain.hpp) returns labels and modularity. Use [topology writers](../../include/apeiron/systems/TopologyPersistence.hpp) to save reductions with node-to-entity translation. |
| Clustering | [DBSCAN](../../include/apeiron/systems/DBSCAN.hpp) provides point, graph and subset modes. [Mapper](../../include/apeiron/systems/Mapper.hpp) takes a graph and scalar lens. |
| Topology | [PersistentHomology](../../include/apeiron/systems/PersistentHomology.hpp) accepts vectors or distances; `compute_persistence_report` adds the status (`Complete`, `Truncated`, `H1Refused`, `InvalidInput`), completed radius, counts and a suggested radius. Return `+inf` for a pair with no edge. [SheafConsistency](../../include/apeiron/systems/SheafConsistency.hpp) accepts vector and neighbor callbacks. |
| Terminal | [BrailleCanvas](../../include/apeiron/ui/BrailleCanvas.hpp) draws dots and lines. [ForceLayout](../../include/apeiron/ui/ForceLayout.hpp) computes positions; `relax` lays an edited graph out from the current ones. [TuiApp](../../include/apeiron/ui/TuiApp.hpp), in the `apeiron_tui` target, binds graph, labels, node resolver and command handler. `set_graph` shows a new graph laid out from scratch. `update_graph` shows an edited one, keeping the selection and relaxing the shown layout. Above a visible-node ceiling (`set_visible_node_ceiling`, default 4,000; 0 for none), the map draws groups with member counts: communities, or grid cells without them. The selected node and its neighbours are drawn one by one, and `g` (or `toggle_selected_group`) expands the selected node's group. `map_summary` reports what the last frame drew. Keep their owners alive through `run`. |

## Persisted edges, durability and resize

A writable session keeps two adjacency images: `graph()`, the working copy that `PREDICT` and the automata change, and `committed_graph()`, what the edge store holds. Curation saves only the committed relations. To make the working graph durable, call `persist_edges()` explicitly; it returns true when the records were stored and the working graph becomes the committed relations. [EdgeStore::save_graph](../../include/apeiron/core/EdgeStore.hpp) is the lower-level entry point and also reports stored and duplicate-skipped counts. On open, a populated store is loaded into the graph directly and the k-NN rebuild stays a fallback for legacy arenas. A read-only session defers that rebuild until `graph()`, `pin()`, `introspect_json()` or a statement other than `HELP` needs it; `graph_deferred()` reports whether it is still pending. That rebuild loads a matching [projection sidecar](../design/storage.md#projection-sidecar) instead when one exists, and writes one otherwise; `projection_cache_json()` reports which happened.

```cpp
if (session.persist_edges())
    std::cout << "edges stored\n";
arena.resize(512 * 1024 * 1024);   // blob heap only; throws on a clipping shrink
```

`HyperArena::resize(bytes)` grows or shrinks only the blob heap and relocates the backup superblock page to the new file tail. It requires a nonzero multiple of 4096 bytes and throws `std::invalid_argument` for a shrink that would clip used blob data, the backup page or any fixed region. A resize can move the mapping base: the arena re-wires its own sub-systems, but objects holding raw pointers into the arena, such as `HNSWIndex`, must be re-created afterward. Every flush writes the data pages, then a checksummed backup superblock with a bumped epoch, and only then flips the primary in place, so a crash leaves at least one valid copy; on open the valid copy with the higher epoch wins.

`WriteJournal` ([WriteJournal.hpp](../../include/apeiron/core/WriteJournal.hpp)) is the rollback journal `ArenaSession::load_file`, `insert_node` and `ingest_documents` run under. `WriteJournal::begin(arena, path, operation)` flushes the arena and writes `<path>.journal` durably; it fails on a read-only arena or when a journal is already pending. `commit(arena)` flushes and removes the journal; `rollback(arena)` restores the saved bytes into the mapping, truncates the companions and removes it. A journal destroyed without either stays on disk, as after a crash. A writable `HyperArena` applies a pending journal when it opens and reports what it did in `journal_recovery()`; a read-only one throws unless `writer_lock_held(path)`. `recover_write_journal(path)` and `write_journal_pending(path)` are the same steps as free functions. See [the storage design](../design/storage.md#write-journal) for the saved ranges.

```cpp
auto journal = apeiron::core::WriteJournal::begin(arena, path, "my-write");
if (!journal) { report(journal.error()); return; }
if (!my_write(arena)) { (void)journal->rollback(arena); return; }
if (auto done = journal->commit(arena); !done) report(done.error());
```

`GraphSnapshot::byte_profile()` reports where the bytes of a snapshot's MessagePack image go, as counted by the writer while it packs. The parts sum exactly to `total`, the image size:

- `geometry`: node positions;
- `embeddings`;
- `text`: labels, snippets and the arena path;
- `history`: the event log, stream id and history range;
- `node_fields`: ids, communities, scores and degrees;
- `edges`;
- `analysis`: barcodes, sheaf diagnostics and the Mapper skeleton;
- `keys`: field names repeated in every node and edge record;
- `header`.

Nothing is written or reduced; the export stays lossless. Profile a snapshot this way before trimming any of its detail. `GraphSnapshot::adopt_layout(reference)` keeps an earlier snapshot's coordinates for the nodes the two share. Any other node goes to its placed neighbours' centroid. It returns how many nodes it kept. `from_session` applies it when `Results::layout_reference` is set, and EXPORT SNAPSHOT `layout_from` sets it.

```cpp
const auto p = snapshot.byte_profile();
std::cout << p.keys << " of " << p.total << " bytes are field names\n";
```

## Curation

The free functions in [systems/Curation.hpp](../../include/apeiron/systems/Curation.hpp) curate an open, writable session. Each mutator returns `CurationResult`, a `std::expected<std::string, std::string>` holding a human-readable summary or an error. The read helpers return plain values: `get_tags` and `get_notes` a `std::vector<std::string>`, `read_meta` a `std::optional<std::string>`. A read-only session refuses every mutation with an error.

```cpp
if (auto r = apeiron::systems::link(session, 3, 7, 0.75f))
    std::cout << *r << '\n';      // "linked 3 <-> 7 (Manual, weight 0.75)"
else
    std::cout << r.error() << '\n';
```

`link` adds a persisted `EdgeType::Manual` pair and overrides a derived edge of the same nodes in place; `unlink` severs every edge between two entities; `delete_entity` removes an entity, severs its half-edges, clears its tags, notes and metadata, then calls `forget_entity` to re-index the session. `set_tags` replaces the whole tag list, `add_note` appends, `edit_meta` takes a JSON object and stores it compact; `get_tags`, `get_notes` and `read_meta` read them back. Every successful mutation re-persists the edge store and appends one JSON line to the arena's provenance log, `PATH.log`. See the [operations guide](../guides/operations.md#curation-and-the-provenance-log).

### Proposals and review

[systems/Proposals.hpp](../../include/apeiron/systems/Proposals.hpp) records scored proposals and decisions beside the arena (spec Part 10). It works on any session, read-only included, and writes only `PATH.proposals.jsonl`:

```cpp
namespace sys = apeiron::systems;
sys::ProposeOptions opt;
opt.score.method = sys::LinkMethod::Ch3L2;
opt.score.max = 5;
auto rep = sys::propose(session, opt);            // std::expected<ProposeReport, std::string>
const std::string id = rep->set->proposals[0].id; // "pset:<16 hex>/1"

sys::ProposalStore::Transition t;
t.to = sys::ProposalState::InReview;
t.expected_revision = 0;
auto d = sys::review(session, id, t);             // std::expected<Decision, std::string>
```

`propose` scores the committed evidence (`evidence_only` is forced) and records the set once (`rep->existed` on a repeat). `review` checks the state machine, the expected revision, the operation id, the reason and, for an acceptance, the roots. `reconcile(session, apply)` lists acceptances that lost their roots and suspends them when `apply` is set. `accepted_overlay(session, 64)` and `select_overlay(baseline, candidates, 64)` apply the EVO-02 budget (`overlay_budget`, `overlay_node_cap`). `load_proposals` reads the companion into a `ProposalStore`, whose `effective_state(p, now)` accounts for expiry.

### CQL dialect 2

[query/Cql2.hpp](../../include/apeiron/query/Cql2.hpp) is the dialect-2 front end. `cql2::parse(text, script_mode)` returns the statements with byte spans, `cql2::check(text, script_mode, env)` adds typed validation against the registry and plans the script against an `Environment` (active branch, branches, live named results, granted save root), and `cql2::normalize` prints a statement's canonical form. Every failure is a `cql2::Diagnostic` with `code`, `stage`, `span`, `line`, `column`, `expected` and `hint`. `cql2::registry()` and `cql2::registry_json()` describe every statement and option.

```cpp
namespace c2 = apeiron::query::cql2;
auto r = c2::check("PREDICT max=10 AS bridges; FORK rain FROM base; USE rain; APPLY bridges", true, {});
if (r.error) std::cerr << c2::diagnostic_json(*r.error);
else std::cout << r.statements[0].options.at("method").text;  // "ch3_l2_v1", the default
```

`cql2::registry_json(topic)` returns one statement's spec or one table's fields, or an empty string for an unknown topic; `HELP` prints it.

[query/Cql2Session.hpp](../../include/apeiron/query/Cql2Session.hpp) runs dialect 2. A `cql2::Session` wraps an open `ArenaSession` and keeps a `systems::Experiment` (the base and its branches), the named results and the latest result per branch and kind across `run` calls. `run(text, script_mode)` checks the whole submission against `environment()`, then executes statement by statement until the first error, and returns a `RunReport`: one `Outcome` per statement that ran (or one for the check failure), with `status` (`OK`, `PARTIAL`, `ERROR`), the result `kind`, the error `code`, its `exit_code`, the `aprn.result/2.0` envelope in `json`, a one-line `text` summary and, for an error with a span, the `Diagnostic`. `SessionOptions` sets the limits, the directory `SAVE` may write into, the APPLY budget, a clock and an operation-id prefix (both fixed in tests for reproducible envelopes), a stop token, a per-statement deadline and `experiments` (false refuses `FORK`, `APPLY`, `EXCLUDE`, `UNDO`, `REDO` and `RESTORE` as `CAPABILITY` at plan: the inspect mode of the [typed-result C ABI](c.md#typed-results-abi-2)). `apply_named_limit(limits, name, value)` sets one limit by its `query.*` name. `run(text, script_mode, stop_token)` uses that token for one run only, so a cancelled run leaves later runs free; a stop requested before a statement starts ends it `INTERRUPTED` without running it. `limits()`, `set_limits` and `set_deadline_ms` change the limits for later submissions. `result_json(name)` returns a named result's envelope; `exit_code_for(code)` maps an error code to the UX-01 exit class. `bind_restriction_map(name, spec)` binds a map for `CONSISTENCY mode=coordinates`. `inspect(passage, pinned)` describes one passage (a row number or a key) on the active branch, for an inspector: the branch's operations in view (`scope`, each with its operation id, a one-line summary and whether it touched the passage), the passage's relations that differ from the baseline (`witnesses`: `added` by an APPLY with its proposal, score and roots, `hidden` by an EXCLUDE, or `masked_neighbour`), whether the passage itself is masked and by which operation, and — with `pinned` — the shortest route from the pinned passage on the baseline and on the branch, with `rationale_changed`. `render_inspection` turns it into the plain-text lines every client shows, so the terminal and the viewer read the same facts; `inspection_json` gives it as `aprn.inspect/1` with those lines included. Branch operations carry the statement's operation id (`t.4` in the record and the inspection). The session never writes to the arena: `PREDICT` uses `systems::score_proposal_set` and `ProposalStore::prepare_set`, which score and identify a proposal set without recording it.

```cpp
namespace c2 = apeiron::query::cql2;
c2::SessionOptions so;
so.save_root = "out";
c2::Session q(*session, so);
auto run = q.run("PREDICT max=10 AS bridges; FORK rain FROM base; USE rain; APPLY bridges; "
                 "PATHFIND 0 TO 7; SAVE rain AS \"rain.json\"", true);
for (const auto& o : run.outcomes) std::cout << o.json << "\n";
if (!run.complete) return run.outcomes.back().exit_code;
```

### MCP server

[`mcp::Server`](../../include/apeiron/mcp/McpServer.hpp) is the server behind [`aprn mcp`](cli.md#mcp). Construct it on an open read-only `ArenaSession` with `mcp::Bindings`:

- `scope_file`, `forget` and `experiments`: the scope and the experiments a comparison may name;
- `max_k`, `max_tokens`, `max_alternatives` and `deadline_ms`: the budgets;
- `kept_results`: how many results `apeiron_explain` can reach.

Check `setup_error()` first. `handle(line, stop)` answers one JSON-RPC message, or returns nullopt for a notification. `serve(in, out)` runs the stdio loop with cancellation. `tools_json()` gives the tool descriptors. The library has no network or provider dependency: the host process owns the transport.

### Branches and experiments

[systems/Branches.hpp](../../include/apeiron/systems/Branches.hpp) runs what-if experiments over a session's committed evidence without writing the arena (spec Part 14). An `Experiment` pins the baseline and starts with the read-only branch `base`:

```cpp
namespace sys = apeiron::systems;
sys::Experiment x(session);
x.fork("rain", "base");
x.use("rain");
auto set = sys::propose(session, opt);                 // a complete proposal set
auto applied = x.apply(*set->set, sys::ApplyOptions{}); // max=1 under the EVO-02 budget
auto masked = x.exclude(sys::ExcludeKind::Family, "fam:01d234dce952494f", {});
sys::CompareOptions c;
c.paths = c.coverage = true;
c.reference = std::pair{0ull, 7ull};
auto diff = x.compare("base", "rain", c);              // relations, routes, source coverage
x.undo();
x.save("rain", "rain.experiment.json");                // never overwrites

sys::Experiment y(session);                            // later, in another process
auto rec = sys::read_experiment("rain.experiment.json"); // digest, baseline, replayable
auto back = y.restore("rain", *rec);                   // the same head and witnesses
```

`read_experiment` reads a saved record without a session: its `sha256` digest, the branch, the head and the baseline it was saved on (arena, projection, generation, lineage, profile), and whether it carries the replay fields (`aprn/experiment-replay/1`: link incarnations and witness paths, relation weights and lengths). `restore(name, record)` rebuilds the record's operations as the new branch `name` on the same baseline, recomputes every operation digest and the head, and compares them with the record (`record_mismatch`); on another baseline, or without the replay fields, it is `replay_unavailable` and the message names the prerequisites that differ. `witnesses(name)` lists the rows a branch's operations touched, with their lineage passage keys and roles.

Every call returns `std::expected<…, BranchError>`, where `code` is one of `immutable_baseline`, `stale_parent`, `parent_mismatch`, `incomplete_set`, `invalid_target`, `limit`, `nothing_to_undo`, `op_conflict` and the others listed in the header. `apply` and `exclude` report every examined candidate as accepted or skipped with a reason, and the masked rows, relations and hidden overlay links with their missing roots. A no-op records nothing. `view(name)` gives the replayed graph and `view(name, true)` the branch's pinned baseline. `sync()` re-pins after the committed evidence changes: older branches stay readable, and writing to them is a `stale_parent` conflict. Pass `op_id` in the options to make retries safe.

See the [algorithm guide](../design/algorithms.md) for score interpretation and the [test sources](../../tests/) for smaller API examples.

## Monoid primitives

[util/Monoid.hpp](../../include/apeiron/util/Monoid.hpp) types the two recurring data-combination patterns as monoids (the v1r0 mathematical-foundation spec, §2.1.2): `ListMergeMonoid<T>` — ordered list concatenation with the empty list as identity — and `FilterMonoid<X>` — predicates under logical AND, with accept-everything as identity. Because both operations are associative, partial results computed on any partition recombine to the same outcome; `parallel_reduce(threads, units, make_part)` exploits exactly that: it computes one partial value per unit on a work-stealing worker pool, then recombines the partials with an adjacent-pair combine tree that preserves unit order, so the result equals the sequential fold at every thread count.

```cpp
namespace au = apeiron::util;
using M = au::ListMergeMonoid<std::uint32_t>;
// scan_chunk(u) filters unit u's slice and returns its survivors;
// the merged result is exactly the sequential scan's output.
M::Value hits = au::parallel_reduce<M>(8, units, scan_chunk);
```

See the [test sources](../../tests/test_monoids.cpp) for the law proofs (identity, associativity, commutativity of the filter monoid) and the parallel-equals-sequential evidence.

## Plugin architecture

[systems/PluginManager.hpp](../../include/apeiron/systems/PluginManager.hpp) implements the plug-in mechanism (spec v1r1 §Plug-in Mechanisms): a registry of loaded plugins (name, version, kind) plus the capabilities they registered. A plugin is a shared library exporting one `extern "C"` entry, `aprn_plugin_register`. The host hands it a C-ABI table of function pointers and it returns a borrowed descriptor:

```cpp
// my_plugin.cpp — build: c++ -std=c++23 -fPIC -shared my_plugin.cpp -o my_plugin.so
#include "apeiron/systems/PluginManager.hpp"

namespace {
const aprn_plugin_descriptor_t kDescriptor{"my_plugin", "0.1.0",
                                          APRN_PLUGIN_KIND_COMPONENT};
}

extern "C" const aprn_plugin_descriptor_t*
aprn_plugin_register(const aprn_plugin_api_t* api) {
    if (api == nullptr || api->abi_version != APRN_PLUGIN_ABI_VERSION)
        return nullptr;                    // refuse on an ABI mismatch
    api->register_component(api->host, "MyComponent", 4, 4);
    api->log(api->host, "my_plugin ready");
    return &kDescriptor;                  // borrowed; must outlive the module
}
```

The table belongs to the `PluginManager`, not to the call: it stays valid and unchanged for as long as the manager lives, so a plugin may keep the pointer and log or register through it later (from a callback, say). The descriptor runs the other way and must stay valid for as long as the module is loaded.

The host side loads modules with dlopen (`load_shared_library`, `scan_directory` for the drop-in folder, `autoload_from_config` for the `[plugins]` keys) or invokes the same entry in-process (`register_in_process` — no dlopen, used by tests and embedders):

```cpp
apeiron::systems::PluginManager pm(&arena.components());
pm.scan_directory("plugins/");            // every *.so, sorted by name
for (const auto& p : pm.plugins())
    std::cout << p.name << " v" << p.version << '\n';
```

Component registration is deferred when no arena registry is bound yet (the CLI autoloads before any arena opens): the request is recorded and replayed on `bind_registry`, so a plugin-registered column behaves exactly like `ensure_topology_component` self-registration. `IGraphAlgorithm`, `IImporter` and `IVisualLens` are the isolation seams for the other three plugin kinds — minimal abstract bases whose instances cross the boundary as borrowed pointers (write nothing through them after the manager is destroyed). The graph seam passes a plain CSR `GraphSnapshot` rather than `core::Graph`, so the plugin ABI does not depend on heap types. Interface instances are borrowed from the plugin module, so host and plugins must share one compiler ABI — in-tree builds always do.

The in-tree examples live in [plugins/](../../plugins/): a sentiment component plugin (deterministic length-based scorer, `aprn_sentiment_score`) and a common-neighbor link predictor. `APEIRON_BUILD_PLUGINS=ON` (the default) builds them into `build/plugins/`. Loading Python modules as plugins, and deep integration of the registered algorithms, importers and lenses into CQL, ingestion and the TUI, are planned follow-ups; see the [configuration reference](configuration.md#plugins) for the `[plugins]` keys.
