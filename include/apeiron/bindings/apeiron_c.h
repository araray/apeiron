// include/apeiron/bindings/apeiron_c.h
// ============================================================================
// Apeiron — C API (Foundation for Python/Rust Bindings)
// ============================================================================
//
// This header defines a stable C ABI for the Apeiron engine, providing the
// foundation for cross-language bindings:
//
//   Python: pybind11 or ctypes/cffi wrapping this C API
//   Rust:   bindgen or cxx crate wrapping this C API
//
// Design principles:
//   - All functions use C linkage (extern "C") and C-compatible types.
//   - Opaque handle types for internal C++ objects (arena, index, pipeline).
//   - Error handling via return codes + aprn_last_error() string retrieval.
//     No call lets a C++ exception or a bad argument end the process: a
//     NULL handle, an id or node past what the handle holds, a dimension
//     other than the arena's, or a size past the engine's limits returns
//     the call's error value (NULL, 0, UINT32_MAX or 1) with the reason in
//     aprn_last_error().
//   - Zero-copy access to arena memory via raw pointers + sizes.
//   - All strings are null-terminated UTF-8.
//
// Memory model:
//   - Caller owns handles and must call the corresponding _destroy() function.
//   - Pointers returned by _data() functions point into mmap'd memory and
//     are valid only while the owning arena handle is alive.
//   - The C API does NOT do any internal locking. Callers must synchronize
//     concurrent access externally.
//
// Spec reference: §3.3.2 (Cross-Language Bindings)
//
// ============================================================================

#ifndef APEIRON_C_H
#define APEIRON_C_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// ============================================================================
// Version
// ============================================================================

/// Return the Apeiron version string (e.g., "0.8.0").
const char* aprn_version(void);

/// The C ABI version (spec v1.1 API-02). A client built against another
/// major must not use this library; a newer minor only adds symbols.
#define APRN_ABI_MAJOR 1
#define APRN_ABI_MINOR 1

/// The library's ABI version: (major << 16) | minor.
uint32_t aprn_abi_version(void);

// ============================================================================
// Error Handling
// ============================================================================

/// Return the last error message from any aprn_* call, or NULL if no error.
/// The returned pointer is valid until the next aprn_* call on the same thread.
const char* aprn_last_error(void);

// ============================================================================
// Opaque Handle Types
// ============================================================================

/// Opaque handle to a HyperArena (memory-mapped file engine).
typedef struct aprn_arena_t aprn_arena_t;

/// Opaque handle to an HNSW nearest-neighbor index.
typedef struct aprn_hnsw_t aprn_hnsw_t;

/// Opaque handle to a Graph.
typedef struct aprn_graph_t aprn_graph_t;

/// Opaque handle to an IngestPipeline.
typedef struct aprn_pipeline_t aprn_pipeline_t;

/// Opaque handle to an arena session (arena + index + stored graph +
/// executor context): the same resolver the CLI and nanobind use.
typedef struct aprn_session_t aprn_session_t;

// ============================================================================
// Arena Lifecycle
// ============================================================================

/// Create or open an arena file.
///
/// @param path          Path to the arena file (UTF-8).
/// @param size_mb       Size in MiB. Ignored when the file already exists —
///                     the actual file size is used instead (reopening with
///                     a stale size_mb would remap a wrong-sized window
///                     and serve garbage data).
/// @param entity_cap    Entity capacity (used only when creating).
/// @param create        If true, create the file if it doesn't exist.
/// @param read_only     If true, open in read-only mode.
/// @returns             Arena handle, or NULL on error (check aprn_last_error).
aprn_arena_t* aprn_arena_open(const char* path,
                              size_t size_mb,
                              uint64_t entity_cap,
                              int create,
                              int read_only);

/// Flush dirty pages to disk.
void aprn_arena_flush(aprn_arena_t* arena);

/// Close and free the arena handle.
void aprn_arena_destroy(aprn_arena_t* arena);

/// Get the number of live entities.
uint64_t aprn_arena_entity_count(const aprn_arena_t* arena);

/// Get the entity capacity.
uint64_t aprn_arena_entity_capacity(const aprn_arena_t* arena);

/// Get the embedding dimension stored in the superblock (0 if not set).
uint32_t aprn_arena_embedding_dim(const aprn_arena_t* arena);

// ============================================================================
// Blob Heap (Zero-Copy Data Access)
// ============================================================================

/// Read raw bytes from the blob heap.
///
/// @param arena   Arena handle.
/// @param offset  Byte offset into the blob heap.
/// @param length  Number of bytes to read.
/// @param out     Output pointer (set to point into mmap'd memory).
/// @returns       length when [offset, offset + length) lies inside the used
///                heap, else 0 (also when the sum would pass 2^64).
size_t aprn_blob_read(const aprn_arena_t* arena,
                      uint64_t offset,
                      uint32_t length,
                      const void** out);

/// Get a pointer to a vector for a given entity (zero-copy).
///
/// The vector block base is taken from the arena superblock
/// (vector_base_offset); arenas written before that field existed use base 0.
/// The vector for `entity_id` lives at
/// `vector_base_offset + entity_id * dim * sizeof(float)` in the blob heap.
///
/// @param arena      Arena handle.
/// @param entity_id  Entity index, below the arena's entity capacity.
/// @param dim        Embedding dimension, 1 to 2^20; the arena's own when it
///                   records one (aprn_arena_embedding_dim), since another
///                   would read across vector boundaries.
/// @param out        Output pointer to dim floats.
/// @returns          1 on success, 0 if the vector is not available or an
///                   argument is refused (aprn_last_error says which).
int aprn_get_vector(const aprn_arena_t* arena,
                    uint64_t entity_id,
                    uint32_t dim,
                    const float** out);

// ============================================================================
// HNSW Index
// ============================================================================

/// Create or attach to the HNSW index in an arena.
///
/// If the arena already contains an HNSW index (e.g. one built by the
/// ingestion pipeline), the existing index is attached instead of a fresh
/// one: aprn_hnsw_node_count() then reflects the persisted nodes, which must
/// not be inserted again.
///
/// @param arena   Arena handle (must outlive the index).
/// @param dim     Embedding dimension, 1 to 2^20; the arena's own when it
///                records one.
/// @param M       Max connections per upper layer (0 = use default 16).
/// @param ef_con  Build-time beam width (0 = use default 200).
/// @param ef_srch Query-time beam width (0 = use default 50).
/// @returns       HNSW handle, or NULL on error.
aprn_hnsw_t* aprn_hnsw_create(aprn_arena_t* arena,
                              uint32_t dim,
                              uint16_t M,
                              uint16_t ef_con,
                              uint16_t ef_srch);

/// Insert an entity into the HNSW index.
/// @returns The internal node ID, or UINT32_MAX on failure, with
///          aprn_last_error naming the reason: the id is at or past the
///          arena's entity capacity, the entity has no vector, the index is
///          full, or the arena is open read-only.
uint32_t aprn_hnsw_insert(aprn_hnsw_t* idx, uint64_t entity_id);

/// Search result entry.
typedef struct {
    uint64_t entity_id;
    float    distance;
} aprn_search_result_t;

/// Search for k nearest neighbors.
///
/// @param idx      HNSW handle.
/// @param query    Pointer to dim floats (query vector).
/// @param k        Number of neighbors to find.
/// @param results  Output array (must have room for min(k, node count)
///                 entries; a k past the node count is fine).
/// @returns        Number of results found (may be < k).
uint32_t aprn_hnsw_search(const aprn_hnsw_t* idx,
                          const float* query,
                          size_t k,
                          aprn_search_result_t* results);

/// Get the number of nodes in the index.
uint32_t aprn_hnsw_node_count(const aprn_hnsw_t* idx);

/// Destroy the HNSW handle.
void aprn_hnsw_destroy(aprn_hnsw_t* idx);

// ============================================================================
// Graph
// ============================================================================

/// Create a graph with the given node count, at most 2^28 (each node holds
/// an adjacency list); NULL with aprn_last_error set above that.
aprn_graph_t* aprn_graph_create(uint32_t num_nodes);

/// Add an edge to the graph (type 0, conductivity 1). Both ends must be
/// below the node count; otherwise nothing is added and aprn_last_error
/// says why.
void aprn_graph_add_edge(aprn_graph_t* g,
                         uint32_t source,
                         uint32_t target,
                         float weight,
                         float length);

/// Add an edge with explicit type and conductivity.
///
/// `type` uses the persisted EdgeType codes: 0 Original, 1 HNSW,
/// 2 Hallucinated, 3 Physarum, 4 Manual. An edge of a type above 4, or with
/// an end past the node count, is not added (aprn_last_error set).
void aprn_graph_add_edge_full(aprn_graph_t* g,
                             uint32_t source,
                             uint32_t target,
                             float weight,
                             float length,
                             float conductivity,
                             uint8_t type);

/// Get the degree (number of edges) of a node; 0 for a node past the count.
uint32_t aprn_graph_degree(const aprn_graph_t* g, uint32_t node);

/// Get the number of nodes in the graph.
uint32_t aprn_graph_num_nodes(const aprn_graph_t* g);

/// Get the total number of directed edges.
size_t aprn_graph_num_edges(const aprn_graph_t* g);

/// Destroy the graph handle.
void aprn_graph_destroy(aprn_graph_t* g);

// ============================================================================
// Ingestion Pipeline
// ============================================================================

/// Create an ingestion pipeline with a stub embedding provider.
///
/// @param arena      Arena handle (must outlive the pipeline).
/// @param embed_dim  Embedding dimension for the stub provider: 1 to 2^20,
///                   and the arena's own when it records one.
/// @param chunk_size Target chunk size in characters.
/// @param graph_k    k for building kNN graph.
/// @returns          Pipeline handle, or NULL on error.
aprn_pipeline_t* aprn_pipeline_create_stub(aprn_arena_t* arena,
                                           uint32_t embed_dim,
                                           uint32_t chunk_size,
                                           uint32_t graph_k);

/// Create an ingestion pipeline with an external embedding command.
///
/// @param arena      Arena handle.
/// @param command    Shell command for embedding (stdin→stdout protocol).
/// @param embed_dim  Expected embedding dimension (as for the stub).
/// @param chunk_size Target chunk size.
/// @param graph_k    k for kNN graph.
/// @returns          Pipeline handle, or NULL on error.
aprn_pipeline_t* aprn_pipeline_create_external(aprn_arena_t* arena,
                                               const char* command,
                                               uint32_t embed_dim,
                                               uint32_t chunk_size,
                                               uint32_t graph_k);

/// Create an ingestion pipeline with pre-computed embeddings from a file.
///
/// File format (little-endian): uint32 count, uint32 dim, then count*dim
/// row-major floats. Vectors are served sequentially: the first chunk uses
/// vector 0, the second vector 1, and so on (a file with more vectors than
/// chunks is fine; fewer is an ingestion error).
///
/// @param arena           Arena handle (must outlive the pipeline).
/// @param embeddings_path Path to the binary embeddings file (UTF-8).
/// @param embed_dim       Expected embedding dimension; 0 accepts whatever
///                        the file declares. A non-zero value that disagrees
///                        with the file header is an error, and so is a
///                        file dimension outside 1 to 2^20 or other than
///                        the arena's own.
/// @param chunk_size      Target chunk size in characters.
/// @param graph_k         k for building kNN graph.
/// @returns               Pipeline handle, or NULL on error.
aprn_pipeline_t* aprn_pipeline_create_file(aprn_arena_t* arena,
                                           const char* embeddings_path,
                                           uint32_t embed_dim,
                                           uint32_t chunk_size,
                                           uint32_t graph_k);

/// Ingest a file.
///
/// @param pipeline   Pipeline handle.
/// @param path       Path to input file (UTF-8).
/// @param out_chunks Output: number of chunks created.
/// @param out_nodes  Output: number of HNSW nodes.
/// @returns          0 on success, non-zero on error (check aprn_last_error).
int aprn_pipeline_ingest_file(aprn_pipeline_t* pipeline,
                              const char* path,
                              uint32_t* out_chunks,
                              uint32_t* out_nodes);

/// Destroy the pipeline handle.
void aprn_pipeline_destroy(aprn_pipeline_t* pipeline);

// ============================================================================
// CQL Query Execution
// ============================================================================

/// Execute a CQL query string against a graph and (optionally) an HNSW index.
///
/// When `hnsw` is non-NULL the executor context is wired for vector-aware
/// statements:
///   - NEAREST resolves neighbours through the HNSW index instead of falling
///     back to graph edges. The node id argument is an arena entity id, and
///     returned neighbour ids are positions in the arena's ordered list of
///     live entities (the graph-node space).
///   - HOMOLOGY reads node vectors from the arena's vector block.
///   - SEARCH results would carry text snippets from the persisted text
///     offset table (see aprn_pipeline_create_stub / _file / _external).
///
/// SEARCH additionally requires a text→vector embedding callback, which the
/// C ABI does not provide yet; SEARCH over the C API therefore fails
/// gracefully with "No embedding provider available" until such a callback
/// is added in a future revision.
///
/// @param query   CQL query string (UTF-8, null-terminated).
/// @param graph   Graph handle (may be NULL for HELP/STATS).
/// @param hnsw    Optional HNSW handle (must be created from the arena the
///                graph describes; enables NEAREST/HOMOLOGY vector paths).
/// @returns       Result string (caller must free with aprn_free_string).
char* aprn_cql_execute(const char* query,
                       aprn_graph_t* graph,
                       aprn_hnsw_t* hnsw);

/// Effect bits for aprn_cql_execute_effects (spec v1.1 INT-02 / T17); the
/// values match apeiron::query::Effect.
#define APRN_EFFECT_SESSION_GRAPH 0x01u  ///< changes the in-memory graph (PREDICT)
#define APRN_EFFECT_LABELS        0x02u  ///< replaces derived labels (COMMUNITY, …)
#define APRN_EFFECT_ARENA_WRITE   0x04u  ///< curation / DML on the arena
#define APRN_EFFECT_FILE_EXPORT   0x08u  ///< creates or overwrites a file
#define APRN_EFFECTS_NONE         0x00u  ///< inspection only
#define APRN_EFFECTS_ALL          0x0Fu

/// aprn_cql_execute with a permitted-effect mask: a statement that may have
/// an effect outside `permitted_effects` is refused before it runs (the
/// reply starts with "Error: " and names the missing effects), so a caller
/// such as an agent can grant inspection only. aprn_cql_execute is this
/// call with APRN_EFFECTS_ALL. Returns NULL (aprn_last_error set) for
/// bits outside APRN_EFFECTS_ALL.
char* aprn_cql_execute_effects(const char* query,
                               aprn_graph_t* graph,
                               aprn_hnsw_t* hnsw,
                               uint32_t permitted_effects);

// ============================================================================
// Sessions (spec v1.1 API-03 / T21)
// ============================================================================
//
// A session resolves row identity, liveness, the stored graph and its
// source exactly as `aprn cql -f` and the nanobind ArenaSession do: one
// native resolver, so every client reports the same graph_source and
// generation for the same file.

/// Open an arena session. read_only != 0 maps the file read-only (no
/// statement can write it). graph_k is the k for the legacy k-NN rebuild
/// (0 = default 10). Returns NULL (aprn_last_error set) on failure, e.g.
/// an empty arena or a missing index.
aprn_session_t* aprn_session_open(const char* path, int read_only, uint32_t graph_k);

/// As aprn_session_open, with an encoder for SEARCH and LOAD: embed_cmd is
/// a shell command (text on stdin, floats on stdout, as `aprn --embed-cmd`)
/// and embed_model the declared model name; NULL or "" for none (SEARCH
/// is then unavailable). ABI 1.1.
aprn_session_t* aprn_session_open_ex(const char* path, int read_only, uint32_t graph_k,
                                     const char* embed_cmd, const char* embed_model);

/// Close a session (NULL is accepted). The handle is invalid afterwards.
void aprn_session_close(aprn_session_t* session);

/// Run one CQL statement on the session with a permitted-effect mask.
/// json != 0 returns the --json object (with "generation"); otherwise the
/// text reply, which starts with "Error: " on failure. Returns NULL
/// (aprn_last_error set) for a NULL session or query or unknown bits.
/// Free with aprn_free_string.
char* aprn_session_cql(aprn_session_t* session, const char* query,
                       uint32_t permitted_effects, int json);

/// Result statuses (spec v1.1 API-02): 0 ok, 1 degraded, 2 partial, and
/// negative codes for errors. The values match apeiron::query::Status.
#define APRN_OK                   0
#define APRN_DEGRADED             1
#define APRN_PARTIAL              2
#define APRN_E_INVALID_INPUT     (-1)
#define APRN_E_UNAVAILABLE       (-2)
#define APRN_E_IO                (-3)
#define APRN_E_LIMIT             (-4)
#define APRN_E_CANCELED          (-5)
#define APRN_E_STALE             (-6)
#define APRN_E_NUMERICAL         (-7)
#define APRN_E_INTERNAL          (-8)
#define APRN_E_UNSUPPORTED_VERSION (-9)

/// The name of a status ("ok", "invalid_input", ...); "unknown" otherwise.
/// The string is static.
const char* aprn_status_name(int status);

/// Run one statement and return its status (spec v1.1 API-02). The query
/// is query_len bytes of UTF-8 (no terminator needed; NULL only with
/// length 0, and an embedded NUL is invalid input). *out is set to NULL
/// before any work and then receives the reply, as aprn_session_cql would
/// return it (the --json object when json != 0), also for a failed
/// statement: test the status before reading it. A NULL session or out,
/// or unknown effect bits, return APRN_E_INVALID_INPUT with
/// aprn_last_error set and *out left NULL. Free *out with
/// aprn_free_string.
int aprn_session_cql_status(aprn_session_t* session, const char* query, size_t query_len,
                            uint32_t permitted_effects, int json, char** out);

/// The session's introspection object (backend "c"): dialect, read_only,
/// graph_source and detail, generation, nodes, edges, embedder and
/// capabilities. Free with aprn_free_string; NULL for a NULL session.
char* aprn_session_introspect(aprn_session_t* session);

// ============================================================================
// CQL dialect 2 (spec v1.1 Part 15, API-01; ABI 1.1)
// ============================================================================

/// A dialect 2 session: the branches over the session's baseline, the named
/// results and the latest result per kind, kept across aprn_cql2_run calls.
/// It shares ownership of its arena session, so closing the session handle
/// first is allowed. One call at a time per handle, except aprn_cql2_cancel.
typedef struct aprn_cql2_t aprn_cql2_t;

/// Open a dialect 2 session over `session`. abi_major must be the
/// APRN_ABI_MAJOR the caller was built with (else APRN_E_UNSUPPORTED_VERSION).
/// output_dir grants SAVE a directory (NULL: SAVE is refused at check).
/// operation_prefix fixes the operation ids `<prefix>.<n>` (NULL: derived
/// from the arena and the start time). *out is NULL on failure. Returns
/// APRN_OK or a negative status with aprn_last_error set.
int aprn_cql2_open(aprn_session_t* session, uint32_t abi_major, const char* output_dir,
                   const char* operation_prefix, aprn_cql2_t** out);

/// Close a dialect 2 session (NULL is accepted). Strings it returned stay
/// valid until freed.
void aprn_cql2_close(aprn_cql2_t* cql2);

/// Check `text` (text_len bytes of UTF-8; script != 0 for a script), then
/// run it until the first error. *out receives the result envelopes, one
/// aprn.result/2.0 JSON object per line, also on failure. Returns the
/// spec UX-01 exit class (0; 2 input; 3 file; 4 capability; 5 limit or an
/// unaccepted PARTIAL; 6 state conflict; 7 numerical; 8 an unaccepted
/// DEGRADED result; 130 interrupted),
/// or APRN_E_INVALID_INPUT with *out NULL for a NULL handle or out, a NULL
/// text with nonzero length, or an embedded NUL. Free *out with
/// aprn_free_string.
int aprn_cql2_run(aprn_cql2_t* cql2, const char* text, size_t text_len, int script, char** out);

/// Set one limit for later submissions, by its `query.*` configuration
/// name: max_rows, max_results, max_statement_bytes, max_tokens,
/// max_ast_depth, max_statements, homology_max_edges,
/// homology_max_triangles or deadline_ms. 0 means none, as in the
/// configuration. Returns APRN_OK, or APRN_E_INVALID_INPUT for a NULL
/// handle or name, an unknown name, or a value its field cannot hold.
int aprn_cql2_set_limit(aprn_cql2_t* cql2, const char* name, uint64_t value);

/// Bind (or replace) a restriction map for CONSISTENCY mode=coordinates
/// maps=NAME in later submissions: `count` stalk coordinates compared at
/// the source endpoint, the same number at the target endpoint (NULL:
/// the source coordinates) and their weights (NULL: all 1; a zero weight
/// drops the comparison). The map is checked against the stalk dimension
/// when a statement uses it. Returns APRN_OK, or APRN_E_INVALID_INPUT for a
/// NULL handle, name or source, an empty name or count 0.
int aprn_cql2_bind_map(aprn_cql2_t* cql2, const char* name, const uint32_t* source, size_t count,
                       const uint32_t* target, const float* weights);

/// Ask the running aprn_cql2_run on this handle to stop (any thread). The
/// running statement ends INTERRUPTED; later runs are not affected. No
/// effect when nothing runs.
void aprn_cql2_cancel(aprn_cql2_t* cql2);

/// The envelope of a named result, or NULL when there is none. Free with
/// aprn_free_string.
char* aprn_cql2_result(aprn_cql2_t* cql2, const char* name);

/// {"active","branches":[...],"results":{name:kind}}. Free with
/// aprn_free_string; NULL for a NULL handle.
char* aprn_cql2_environment(aprn_cql2_t* cql2);

/// Free a string returned by aprn_cql_execute, aprn_session_* or aprn_cql2_*.
void aprn_free_string(char* str);

#ifdef __cplusplus
} // extern "C"
#endif

#endif // APEIRON_C_H
