# C ABI reference

[Documentation](../README.md) · [Header and signatures](../../include/apeiron/bindings/apeiron_c.h) · [Implementation](../../src/bindings/apeiron_c.cpp) · [Python and Rust](bindings.md)

Include `<apeiron/bindings/apeiron_c.h>`. The shared library exports `aprn_*` functions with C linkage. The four opaque pointer types represent arenas, HNSW indexes, graphs and ingestion pipelines. A pipeline or index borrows its arena. Destroy both before destroying the arena. A graph created through this API owns separate adjacency storage.

## Compile a reader

The [complete C11 reader](../examples/search.c) expects the 16 MiB, 12-entity [walkthrough arena](../../USAGE.md). It checks the file size and dimension, attaches to the index and queries with entity 0's vector. Compile the source as C and link with the C++ driver so the runtime matches the engine.

```sh
cc -std=c11 -Iinclude -c docs/examples/search.c -o "$work/search.o"
c++ "$work/search.o" -Lbuild -lapeiron -Wl,-rpath,"$PWD/build" -o "$work/search"
"$work/search" "$arena"
```

Expect two zero-distance hits because rows 0 and 1 are identical. A raw index search can return the input entity. Copy any borrowed data you need before closing the mapping.

## Version and errors

| Call | Contract |
| --- | --- |
| `aprn_version()` | Borrowed, process-lifetime C string with the engine version |
| `aprn_last_error()` | Borrowed thread-local diagnostic or `NULL`. Copy it immediately after a failed call. |
| `aprn_abi_version()` | `(major << 16) \| minor` of this library's C ABI. The header's `APRN_ABI_MAJOR` and `APRN_ABI_MINOR` are what a client was built against; a different major must not be used, and a newer minor only adds symbols. This edition is 1.1, which adds `aprn_session_open_ex` and the `aprn_cql2_*` calls. |

Many operations clear the thread-local string on entry. Some sentinel returns have no diagnostic. Check the documented return value first. Validate non-null paths, IDs, dimensions and buffer lengths in the caller. Some functions, including graph mutation, do not catch all C++ exceptions.

## Arena and data access

| Call | Return and lifetime |
| --- | --- |
| `aprn_arena_open(path, size_mb, entity_cap, create, read_only)` | Owned `aprn_arena_t*` or `NULL`. Flags are integers. Creation is conditional on absence. |
| `aprn_arena_entity_count(a)` | u64 live count |
| `aprn_arena_entity_capacity(a)` | u64 slot capacity |
| `aprn_arena_embedding_dim(a)` | u32 published width, possibly zero before indexing |
| `aprn_blob_read(a, offset, length, &ptr)` | Byte count. The offset is blob-relative. Out-of-range requests return zero. Read `ptr` only on success. |
| `aprn_get_vector(a, entity_id, dim, &row)` | 1 on success, 0 otherwise. Borrowed `const float*` with `dim` elements. |
| `aprn_arena_flush(a)` | Request synchronous writeback after mutations |
| `aprn_arena_destroy(a)` | Release mapping and owner |

When reopening an existing file (`create=0`), the supplied `size_mb` is ignored and the mapping size is derived from the file itself, so a caller can neither clip nor over-extend the arena. `size_mb` and `entity_cap` apply only to creation. A successful vector byte lookup does not establish that the entity is alive or the row belongs to it. Use a known valid indexed ID and the published dimension.

## HNSW

| Call | Contract |
| --- | --- |
| `aprn_hnsw_create(a, dim, M, ef_con, ef_srch)` | Owned `aprn_hnsw_t*` or `NULL`. Zero tuning values select defaults on creation. Existing headers supply geometry. Match `dim` to the stored width. |
| `aprn_hnsw_node_count(idx)` | u32 count of indexed nodes |
| `aprn_hnsw_insert(idx, eid)` | Internal u32 slot or `UINT32_MAX`. Requires writable storage and an existing vector. |
| `aprn_hnsw_search(idx, query, k, results)` | u32 number written, up to k. Supply `dim` float inputs and storage for k result structures. |
| `aprn_hnsw_destroy(idx)` | Destroy the index handle before its arena |

Each `aprn_search_result_t` contains `uint64_t entity_id` and `float distance`. Respect native struct alignment in other languages. For a read-only attach, first confirm an initialized index with `aprn info`. The C surface provides no standalone blob append. Ingestion indexes the rows it creates, so normal callers attach and search without reinserting them.

## Graph

| Call | Contract |
| --- | --- |
| `aprn_graph_create(n)` | Owned `aprn_graph_t*` with n nodes and no edges |
| `aprn_graph_add_edge(g, u, v, weight, length)` | Add an undirected `Original` link, per direction: a repeat of a relation already present (same endpoints and type) is skipped. A relation of a different type on the same pair coexists with it: the higher precedence (Manual, Original, Physarum, HNSW, Hallucinated) is the visible half-edge and the other is kept suppressed. Require both endpoints below n. The function has no status return. |
| `aprn_graph_add_edge_full(g, u, v, weight, length, conductivity, type)` | Add an undirected link with the same repeat and coexistence rule, carrying explicit conductivity and a persisted edge type code: 0 Original, 1 HNSW, 2 Hallucinated, 3 Physarum, 4 Manual. Any other type value is ignored. |
| `aprn_graph_degree(g, node)` | u32 outgoing adjacency count |
| `aprn_graph_num_nodes(g)` | u32 node count |
| `aprn_graph_num_edges(g)` | `size_t` half-edge count. An ordinary undirected pair contributes two. |
| `aprn_graph_destroy(g)` | Release this graph |

When combining a graph with HNSW, use one graph node per live entity in ascending entity order. A graph allocated to match the count still needs explicit edges for topology analysis. No automatic arena graph rebuild occurs here.

## Ingestion

| Call | Contract |
| --- | --- |
| `aprn_pipeline_create_stub(a, dim, chunk_size, graph_k)` | Owned pipeline with deterministic test vectors |
| `aprn_pipeline_create_external(a, command, dim, chunk_size, graph_k)` | Owned pipeline running the [embedding protocol](../guides/ingestion.md#keep-a-model-loaded) |
| `aprn_pipeline_create_file(a, path, dim, chunk_size, graph_k)` | Owned pipeline consuming a matrix. Width zero accepts the file width. A nonzero mismatch fails. |
| `aprn_pipeline_ingest_file(p, path, &chunks, &nodes)` | **0 on success**, 1 on failure. Both optional output pointers receive u32 counts on success. |
| `aprn_pipeline_destroy(p)` | Release provider and pipeline before the arena |

Constructors can return `NULL`. Use a writable arena. Chunk sizes use bytes. Compare the two counts and flush the arena explicitly. The graph built inside the pipeline is not returned by these calls.

## CQL and allocation

`aprn_cql_execute(query, graph, hnsw)` returns an allocated, terminated UTF-8 result or `NULL`. Free each successful allocation exactly once with `aprn_free_string(result)`. A non-null result can contain a formatted query error. The C API does not expose `QueryResult::success` separately.

`aprn_cql_execute_effects(query, graph, hnsw, permitted)` is the same call with a permitted-effect mask. The bits are `APRN_EFFECT_SESSION_GRAPH`, `APRN_EFFECT_LABELS`, `APRN_EFFECT_ARENA_WRITE` and `APRN_EFFECT_FILE_EXPORT`; `APRN_EFFECTS_NONE` permits inspection only. A statement that may have any effect outside the mask is refused before it runs. Its reply starts with `Error: ` and names the missing effects. Bits outside `APRN_EFFECTS_ALL` return `NULL` and set `aprn_last_error`. `aprn_cql_execute` is this call with `APRN_EFFECTS_ALL`.

```c
#include <apeiron/bindings/apeiron_c.h>
#include <stdio.h>

int main(void) {
    aprn_graph_t *graph = aprn_graph_create(3);
    if (!graph) return 1;
    aprn_graph_add_edge(graph, 0, 1, 0.9f, 0.5f);
    char *answer = aprn_cql_execute("STATS", graph, NULL);
    int status = answer ? 0 : 1;
    if (answer) puts(answer);
    aprn_free_string(answer);
    aprn_graph_destroy(graph);
    return status;
}
```

A null graph supplies an empty graph for commands such as `HELP`. An attached index enables vector access and neighbor callbacks. This callback can include self. `SEARCH` still needs a text encoder unavailable in this ABI. Each call creates a new executor. Graph mutations can survive through the caller's graph handle, while Mapper results and session label state do not.

## Sessions

A session resolves an arena the same way `aprn cql -f`, the Python `ArenaSession` and the agent do. It reads the live rows and the verified edge store; a store that fails verification is withheld, not replayed. A legacy arena without a store gets the k-NN rebuild. Text and vector callbacks are attached. Use a session rather than a graph handle when results should match the CLI.

`aprn_session_open(path, read_only, graph_k)` returns a handle or `NULL` with `aprn_last_error` set: a missing file, an empty arena or one without an index. `read_only != 0` maps the file read-only. `graph_k` is the k for a legacy rebuild; 0 means 10. `aprn_session_close(session)` releases it and accepts `NULL`.

`aprn_session_cql(session, query, permitted, json)` runs one statement under a permitted-effect mask. With `json == 0` it returns the text reply, which starts with `Error: ` on failure. Otherwise it returns the `--json` object, whose `generation` names the session state the statement read. A `NULL` session or query, or unknown effect bits, return `NULL` with `aprn_last_error` set.

`aprn_session_cql_status(session, query, query_len, permitted, json, &out)` is the typed form of the same call. The query is `query_len` bytes of UTF-8 with no terminator needed. A null pointer is allowed only with length 0, and an embedded NUL is invalid input. `*out` is set to `NULL` before any work, then receives the reply. The reply is also present when the statement fails, so test the returned status before reading it. Statuses are `APRN_OK` (0), `APRN_DEGRADED` (1), `APRN_PARTIAL` (2), and the negative errors `APRN_E_INVALID_INPUT` (−1), `APRN_E_UNAVAILABLE` (−2), `APRN_E_IO` (−3), `APRN_E_LIMIT` (−4), `APRN_E_CANCELED` (−5), `APRN_E_STALE` (−6), `APRN_E_NUMERICAL` (−7), `APRN_E_INTERNAL` (−8) and `APRN_E_UNSUPPORTED_VERSION` (−9). A `NULL` session or `out`, or unknown effect bits, return `APRN_E_INVALID_INPUT` with `aprn_last_error` set. `aprn_status_name(status)` returns the status's name (`"ok"`, `"limit"`, …) as a static string, or `"unknown"`. Python's `Session.cql_status` and Rust's `Session::cql_status` return `(status, name, reply)`.

`aprn_session_introspect(session)` returns one JSON object: `backend` (`"c"`), `dialect`, `read_only`, `graph_source` and `graph_source_detail`, `projection_cache` (the [projection sidecar](../design/storage.md#projection-sidecar) report, null unless the graph is derived), `generation`, `nodes`, `edges` (linked pairs), `edge_types`, `embedder` and `capabilities`. Other clients report the same object with their own `backend`, so differences between clients show up directly. Free both strings with `aprn_free_string`.

`aprn_session_open_ex(path, read_only, graph_k, embed_cmd, embed_model)` opens the same session with an encoder for `SEARCH` and `LOAD`: `embed_cmd` is the shell command `aprn --embed-cmd` takes (text on stdin, floats on stdout) and `embed_model` the declared model name, `NULL` or empty for none. The arena records the encoder profile it was built with, and `SEARCH` refuses a different one with `UNAVAILABLE` (`encoder_unavailable: the stored vectors were produced under another profile …`), so pass the command string the arena was ingested with.

## CQL dialect 2

A dialect 2 session runs [CQL 2](../CQL_USAGE.md#running-dialect-2) statements and scripts with the same engine as `aprn cql --dialect 2`. It keeps the branches, the named results and the latest result of each kind across calls, and shares ownership of its arena session, so `aprn_session_close` may come first. Each statement yields one `aprn.result/2.0` envelope ([contracts/result.schema.json](../../contracts/result.schema.json)).

| Call | Contract |
| --- | --- |
| `aprn_cql2_open(session, abi_major, output_dir, operation_prefix, &out)` | `APRN_OK` and a handle in `*out`, or a negative status with `*out` `NULL`: `APRN_E_UNSUPPORTED_VERSION` when `abi_major` is not this library's major, `APRN_E_INVALID_INPUT` for a `NULL` session or `out`. `output_dir` grants `SAVE` a directory (`NULL`: `SAVE` is refused at check). `operation_prefix` fixes the operation ids `<prefix>.<n>` (`NULL`: derived from the arena and the start time). |
| `aprn_cql2_run(cql2, text, text_len, script, &out)` | Checks the whole submission (`script != 0` for a script), then runs it until the first error. `*out` receives the envelopes, one JSON object per line, also when a statement failed; free it with `aprn_free_string`. Returns the [UX-01 exit class](cli.md#dialect-2): 0, 2 input, 3 file, 4 capability, 5 a limit or a `PARTIAL` result, 6 a state conflict, 7 numerical, 8 a `DEGRADED` result, 130 interrupted. A `NULL` handle or `out`, a `NULL` text with a nonzero length, or an embedded NUL return `APRN_E_INVALID_INPUT` with `*out` `NULL`. Byte ranges in error records count bytes of the UTF-8 text. |
| `aprn_cql2_set_limit(cql2, name, value)` | Sets one limit for later submissions by its `query.*` name: `max_rows`, `max_results`, `max_statement_bytes`, `max_tokens`, `max_ast_depth`, `max_statements`, `homology_max_edges`, `homology_max_triangles` or `deadline_ms`; 0 means none. `APRN_E_INVALID_INPUT` for an unknown name or a value the field cannot hold. The defaults are the configuration defaults. |
| `aprn_cql2_bind_map(cql2, name, source, count, target, weights)` | Binds (or replaces) a restriction map for `CONSISTENCY mode=coordinates maps=NAME` in later submissions: `count` stalk coordinates compared at the source end, as many at the target end (`NULL`: the same) and their weights (`NULL`: all 1; 0 drops a comparison). The map is checked against the stalk dimension when a statement uses it (`INVALID_INPUT`). `APRN_E_INVALID_INPUT` for a `NULL` handle, name or source, an empty name or `count` 0. |
| `aprn_cql2_cancel(cql2)` | From any thread: the running `aprn_cql2_run` stops, its current or next statement ending `INTERRUPTED` (exit 130). Later runs are unaffected; with nothing running it does nothing. |
| `aprn_cql2_result(cql2, name)` | The envelope of a named result (`AS name`), or `NULL`. Named results are immutable. |
| `aprn_cql2_environment(cql2)` | `{"active","branches":[…],"results":{name:kind}}`. |
| `aprn_cql2_close(cql2)` | Releases the handle (`NULL` is accepted). Strings it returned stay valid until freed. |

Calls on one handle are serialized; only `aprn_cql2_cancel` is meant to come from another thread. Python wraps this as `apeiron_native.cql2.Cql2Session` and Rust as `apeiron::cql2::Cql2Session`; see [the bindings](bindings.md#cql-dialect-2).

```c
aprn_session_t* s = aprn_session_open("notes.aprn", 1, 0);
aprn_cql2_t* q = NULL;
if (aprn_cql2_open(s, APRN_ABI_MAJOR, NULL, NULL, &q) != APRN_OK) { /* aprn_last_error() */ }
aprn_session_close(s);                         /* q keeps the arena session */
const char* script = "PREDICT max=10 AS p; FORK b FROM base; USE b; APPLY p; PATHFIND 0 TO 7";
char* lines = NULL;
int code = aprn_cql2_run(q, script, strlen(script), 1, &lines);
fputs(lines, stdout);                          /* one aprn.result/2.0 record per line */
aprn_free_string(lines);
aprn_cql2_close(q);
return code;
```
