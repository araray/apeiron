// bindings/rust/src/ffi.rs
// ============================================================================
// Apeiron — raw FFI declarations mirroring include/apeiron/bindings/apeiron_c.h
// ============================================================================
//
// These declarations are hand-written (no bindgen, so no libclang needed) and
// map 1:1 onto apeiron_c.h. Every declaration below carries a comment
// naming the header function it mirrors and the line range it was taken
// from. When the header changes, update this file by hand (see README.md
// for the upgrade path to bindgen).
//
// Naming follows the C header exactly (aprn_*, opaque *_t types) so that a
// side-by-side diff against apeiron_c.h stays mechanical; that is why this
// module opts out of the camel-case lint.
//
// Safety: everything here is `unsafe` to call; use the safe wrappers in
// the sibling modules (arena, hnsw, graph, pipeline, cql) instead.

#![allow(non_camel_case_types)]

use core::ffi::{c_char, c_int, c_void};

// -- Opaque handle types (apeiron_c.h:59-69) --------------------------------
//
// Zero-sized: these exist only to name the C ABI's opaque pointers; they are
// never constructed by value.

/// Opaque handle to a HyperArena. Mirrors `aprn_arena_t` (apeiron_c.h:60).
#[repr(C)]
pub struct aprn_arena_t {
    /// Never read; keeps the type unconstructible.
    _opaque: [u8; 0],
}

/// Opaque handle to an HNSW index. Mirrors `aprn_hnsw_t` (apeiron_c.h:63).
#[repr(C)]
pub struct aprn_hnsw_t {
    _opaque: [u8; 0],
}

/// Opaque handle to a Graph. Mirrors `aprn_graph_t` (apeiron_c.h:66).
#[repr(C)]
pub struct aprn_graph_t {
    _opaque: [u8; 0],
}

/// Opaque handle to a CQL dialect 2 session. Mirrors `aprn_cql2_t`.
#[repr(C)]
pub struct aprn_cql2_t {
    _private: [u8; 0],
}

/// Opaque handle to a typed-result ABI session. Mirrors `aprn_v2_session`.
#[repr(C)]
pub struct aprn_v2_session {
    _private: [u8; 0],
}

/// Opaque handle to a typed result. Mirrors `aprn_v2_result`.
#[repr(C)]
pub struct aprn_v2_result {
    _private: [u8; 0],
}

/// Opaque cancel token. Mirrors `aprn_v2_cancel`.
#[repr(C)]
pub struct aprn_v2_cancel {
    _private: [u8; 0],
}

/// UTF-8 bytes with an explicit size. Mirrors `aprn_v2_bytes`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct aprn_v2_bytes {
    /// The bytes (NULL only with size 0).
    pub data: *const u8,
    /// Their count.
    pub size: usize,
}

/// Open options. Mirrors `aprn_v2_options` (struct_size 0, abi_major 4,
/// max_scratch_bytes 8, max_workers 16, flags 20, options_json 24).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct aprn_v2_options {
    /// `size_of::<aprn_v2_options>()` as the caller compiled it.
    pub struct_size: u32,
    /// 2.
    pub abi_major: u32,
    /// 0: the engine's default.
    pub max_scratch_bytes: u64,
    /// 0: the engine's default.
    pub max_workers: u32,
    /// Bit 0: transient experiments.
    pub flags: u32,
    /// The options object as JSON (empty: `{}`).
    pub options_json: aprn_v2_bytes,
}

/// Opaque handle to an arena session. Mirrors `aprn_session_t`.
#[repr(C)]
pub struct aprn_session_t {
    _opaque: [u8; 0],
}

/// Opaque handle to an IngestPipeline. Mirrors `aprn_pipeline_t`
/// (apeiron_c.h:69).
#[repr(C)]
pub struct aprn_pipeline_t {
    _opaque: [u8; 0],
}

// -- Search result (apeiron_c.h:166-169) ---------------------------------------
//
// The only non-opaque struct: exact C fields are
// `uint64_t entity_id; float distance;`.

/// Search-result entry produced by [`aprn_hnsw_search`].
#[repr(C)]
pub struct aprn_search_result_t {
    /// Arena entity id of the hit.
    pub entity_id: u64,
    /// Distance from the query vector (metric per index config).
    pub distance: f32,
}

// Layout guards: must match the C ABI exactly (u64 id, f32 distance).
const _: () = assert!(core::mem::size_of::<aprn_search_result_t>() == 16);
const _: () = assert!(core::mem::align_of::<aprn_search_result_t>() == 8);

// The library we link against. The search path and rpath are emitted by
// build.rs from APRN_LIB or <crate>/../../build/libapeiron.so.
#[link(name = "apeiron")]
extern "C" {
    /// -- Version -----------------------------------------------------------

    /// Return the Apeiron version string (e.g. "0.9.0").
    /// Mirrors `aprn_version` (apeiron_c.h:45).
    pub fn aprn_version() -> *const c_char;

    /// -- Error handling -----------------------------------------------------

    /// Return the last error message from any aprn_* call, or NULL if no
    /// error. Valid until the next aprn_* call on the same thread
    /// (the buffer is thread-local).
    /// Mirrors `aprn_last_error` (apeiron_c.h:53).
    pub fn aprn_last_error() -> *const c_char;

    /// -- Arena lifecycle ----------------------------------------------------

    /// Create or open an arena file. Returns NULL on error
    /// (check `aprn_last_error`).
    /// Mirrors `aprn_arena_open` (apeiron_c.h:83-87).
    pub fn aprn_arena_open(path: *const c_char,
                          size_mb: usize,
                          entity_cap: u64,
                          create: c_int,
                          read_only: c_int)
                          -> *mut aprn_arena_t;

    /// Flush dirty pages to disk. Mirrors `aprn_arena_flush` (apeiron_c.h:90).
    pub fn aprn_arena_flush(arena: *mut aprn_arena_t);

    /// Close and free the arena handle. Mirrors `aprn_arena_destroy`
    /// (apeiron_c.h:93).
    pub fn aprn_arena_destroy(arena: *mut aprn_arena_t);

    /// Number of live entities. Mirrors `aprn_arena_entity_count`
    /// (apeiron_c.h:96).
    pub fn aprn_arena_entity_count(arena: *const aprn_arena_t) -> u64;

    /// Entity capacity. Mirrors `aprn_arena_entity_capacity` (apeiron_c.h:99).
    pub fn aprn_arena_entity_capacity(arena: *const aprn_arena_t) -> u64;

    /// Embedding dimension from the superblock (0 if not set).
    /// Mirrors `aprn_arena_embedding_dim` (apeiron_c.h:102).
    pub fn aprn_arena_embedding_dim(arena: *const aprn_arena_t) -> u32;

    /// -- Blob heap (zero-copy data access) -----------------------------------

    /// Read raw bytes from the blob heap; sets `*out` to point into mmap'd
    /// memory (valid while the arena handle is alive). Returns the number of
    /// bytes available, or 0 on error / out-of-bounds.
    /// Mirrors `aprn_blob_read` (apeiron_c.h:116-119).
    pub fn aprn_blob_read(arena: *const aprn_arena_t,
                          offset: u64,
                          length: u32,
                          out: *mut *const c_void)
                          -> usize;

    /// Pointer to the vector of `entity_id` (zero-copy; `dim` floats at
    /// `vector_base_offset + entity_id * dim * 4` in the blob heap).
    /// Returns 1 on success, 0 if the vector is not available.
    /// Mirrors `aprn_get_vector` (apeiron_c.h:133-136).
    pub fn aprn_get_vector(arena: *const aprn_arena_t,
                          entity_id: u64,
                          dim: u32,
                          out: *mut *const f32)
                          -> c_int;

    /// -- HNSW index ---------------------------------------------------------

    /// Create or attach to the HNSW index in an arena (attaches when the
    /// arena already holds a persisted index, e.g. one built by the
    /// ingestion pipeline). `M`/`ef_con`/`ef_srch` of 0 select the C++
    /// defaults (16/200/50). Returns NULL on error.
    /// Mirrors `aprn_hnsw_create` (apeiron_c.h:155-159).
    pub fn aprn_hnsw_create(arena: *mut aprn_arena_t,
                            dim: u32,
                            M: u16,
                            ef_con: u16,
                            ef_srch: u16)
                            -> *mut aprn_hnsw_t;

    /// Insert an entity; returns the internal node id or `u32::MAX` on
    /// failure. Mirrors `aprn_hnsw_insert` (apeiron_c.h:163).
    pub fn aprn_hnsw_insert(idx: *mut aprn_hnsw_t, entity_id: u64) -> u32;

    /// Search for `k` nearest neighbors into `results` (room for `k`
    /// entries required); returns the number of results found (may be < k).
    /// Mirrors `aprn_hnsw_search` (apeiron_c.h:178-181).
    pub fn aprn_hnsw_search(idx: *const aprn_hnsw_t,
                            query: *const f32,
                            k: usize,
                            results: *mut aprn_search_result_t)
                            -> u32;

    /// Number of nodes in the index. Mirrors `aprn_hnsw_node_count`
    /// (apeiron_c.h:184).
    pub fn aprn_hnsw_node_count(idx: *const aprn_hnsw_t) -> u32;

    /// Destroy the HNSW handle. Mirrors `aprn_hnsw_destroy` (apeiron_c.h:187).
    pub fn aprn_hnsw_destroy(idx: *mut aprn_hnsw_t);

    /// -- Graph ---------------------------------------------------------------

    /// Create a graph with `num_nodes` nodes. Mirrors `aprn_graph_create`
    /// (apeiron_c.h:194).
    pub fn aprn_graph_create(num_nodes: u32) -> *mut aprn_graph_t;

    /// Add an *undirected* edge (the C++ side stores both directions).
    /// NOTE: the C++ implementation throws `std::out_of_range` on node ids
    /// \>= num_nodes and the C wrapper does not catch it — the safe wrapper
    /// bounds-checks first (see graph::Graph::add_edge).
    /// Mirrors `aprn_graph_add_edge` (apeiron_c.h:197-201).
    pub fn aprn_graph_add_edge(g: *mut aprn_graph_t,
                              source: u32,
                              target: u32,
                              weight: f32,
                              length: f32);

    /// Degree (outgoing half-edges) of a node; 0 for out-of-range ids.
    /// Mirrors `aprn_graph_degree` (apeiron_c.h:204).
    pub fn aprn_graph_degree(g: *const aprn_graph_t, node: u32) -> u32;

    /// Number of nodes. Mirrors `aprn_graph_num_nodes` (apeiron_c.h:207).
    pub fn aprn_graph_num_nodes(g: *const aprn_graph_t) -> u32;

    /// Total number of directed half-edges. Mirrors `aprn_graph_num_edges`
    /// (apeiron_c.h:210).
    pub fn aprn_graph_num_edges(g: *const aprn_graph_t) -> usize;

    /// Destroy the graph handle. Mirrors `aprn_graph_destroy`
    /// (apeiron_c.h:213).
    pub fn aprn_graph_destroy(g: *mut aprn_graph_t);

    /// -- Ingestion pipeline --------------------------------------------------

    /// Pipeline with the deterministic stub embedding provider.
    /// Mirrors `aprn_pipeline_create_stub` (apeiron_c.h:226-229).
    pub fn aprn_pipeline_create_stub(arena: *mut aprn_arena_t,
                                     embed_dim: u32,
                                     chunk_size: u32,
                                     graph_k: u32)
                                     -> *mut aprn_pipeline_t;

    /// Pipeline with an external embedding command (stdin→stdout protocol;
    /// the command must print `embed_dim` ASCII floats per chunk).
    /// Mirrors `aprn_pipeline_create_external` (apeiron_c.h:239-242).
    pub fn aprn_pipeline_create_external(arena: *mut aprn_arena_t,
                                        command: *const c_char,
                                        embed_dim: u32,
                                        chunk_size: u32,
                                        graph_k: u32)
                                        -> *mut aprn_pipeline_t;

    /// Pipeline with pre-computed embeddings from a binary file
    /// (u32 count, u32 dim, count*dim little-endian floats).
    /// Mirrors `aprn_pipeline_create_file` (apeiron_c.h:260-264).
    pub fn aprn_pipeline_create_file(arena: *mut aprn_arena_t,
                                     embeddings_path: *const c_char,
                                     embed_dim: u32,
                                     chunk_size: u32,
                                     graph_k: u32)
                                     -> *mut aprn_pipeline_t;

    /// Ingest a file; 0 on success, non-zero on error (check
    /// `aprn_last_error`). Mirrors `aprn_pipeline_ingest_file`
    /// (apeiron_c.h:273-276).
    pub fn aprn_pipeline_ingest_file(pipeline: *mut aprn_pipeline_t,
                                    path: *const c_char,
                                    out_chunks: *mut u32,
                                    out_nodes: *mut u32)
                                    -> c_int;

    /// Destroy the pipeline handle. Mirrors `aprn_pipeline_destroy`
    /// (apeiron_c.h:279).
    pub fn aprn_pipeline_destroy(pipeline: *mut aprn_pipeline_t);

    /// -- CQL query execution --------------------------------------------------

    /// Execute a CQL query against a graph and (optionally) an HNSW index.
    /// Returns a malloc'd string the caller must free with
    /// `aprn_free_string`, or NULL on error. Parse/runtime errors inside
    /// the executor come back as formatted "Error: ..." strings, not NULL.
    /// Mirrors `aprn_cql_execute` (apeiron_c.h:307-309).
    pub fn aprn_cql_execute(query: *const c_char,
                            graph: *mut aprn_graph_t,
                            hnsw: *mut aprn_hnsw_t)
                            -> *mut c_char;

    /// `aprn_cql_execute` with a permitted-effect mask (`APRN_EFFECT_*`):
    /// a statement with an effect outside the mask is refused before it
    /// runs. NULL for bits outside `APRN_EFFECTS_ALL`.
    pub fn aprn_cql_execute_effects(query: *const c_char,
                                    graph: *mut aprn_graph_t,
                                    hnsw: *mut aprn_hnsw_t,
                                    permitted_effects: u32)
                                    -> *mut c_char;

    /// -- Sessions (spec API-03 / T21) -------------------------------------

    /// Open an arena session (read_only != 0 maps it read-only; graph_k 0
    /// = default). NULL on failure (aprn_last_error set).
    pub fn aprn_session_open(path: *const c_char, read_only: c_int, graph_k: u32)
                             -> *mut aprn_session_t;

    /// Close a session (NULL is allowed).
    pub fn aprn_session_close(session: *mut aprn_session_t);

    /// One CQL statement on the session; text, or the --json object when
    /// json != 0. Free with `aprn_free_string`; NULL on argument errors.
    pub fn aprn_session_cql(session: *mut aprn_session_t, query: *const c_char,
                            permitted_effects: u32, json: c_int) -> *mut c_char;

    /// The session's introspection JSON (backend "c"). Free with
    /// `aprn_free_string`; NULL for a NULL session.
    pub fn aprn_session_introspect(session: *mut aprn_session_t) -> *mut c_char;

    /// One statement through the typed ABI (spec v1.1 API-02): returns the
    /// status (0 ok, 1 degraded, 2 partial, negative errors); `*out` is
    /// NULL before any work, then the reply (also for failed statements).
    pub fn aprn_session_cql_status(session: *mut aprn_session_t, query: *const c_char,
                                   query_len: usize, permitted_effects: u32, json: c_int,
                                   out: *mut *mut c_char) -> c_int;

    /// A status code's name ("ok", "limit", ...); static storage.
    pub fn aprn_status_name(status: c_int) -> *const c_char;

    /// -- ABI version and CQL dialect 2 (ABI 1.1) ---------------------------

    /// `(major << 16) | minor` of the library's C ABI.
    pub fn aprn_abi_version() -> u32;

    /// As `aprn_session_open`, with an encoder command and model (NULL or
    /// "" for none).
    pub fn aprn_session_open_ex(path: *const c_char, read_only: c_int, graph_k: u32,
                                embed_cmd: *const c_char, embed_model: *const c_char)
                                -> *mut aprn_session_t;

    /// Open a dialect 2 session (shares the arena session). Returns 0 or a
    /// negative status (-9 for another ABI major); `*out` NULL on failure.
    pub fn aprn_cql2_open(session: *mut aprn_session_t, abi_major: u32,
                          output_dir: *const c_char, operation_prefix: *const c_char,
                          out: *mut *mut aprn_cql2_t) -> c_int;

    /// Close a dialect 2 session (NULL is allowed).
    pub fn aprn_cql2_close(cql2: *mut aprn_cql2_t);

    /// Check and run a submission: the UX-01 exit class, or -1 for invalid
    /// arguments. `*out` gets one envelope per line.
    pub fn aprn_cql2_run(cql2: *mut aprn_cql2_t, text: *const c_char, text_len: usize,
                         script: c_int, out: *mut *mut c_char) -> c_int;

    /// Set a `[query]` limit by name for later submissions (0 is none).
    pub fn aprn_cql2_set_limit(cql2: *mut aprn_cql2_t, name: *const c_char, value: u64) -> c_int;

    /// Bind a restriction map for `CONSISTENCY mode=coordinates maps=NAME`.
    pub fn aprn_cql2_bind_map(cql2: *mut aprn_cql2_t, name: *const c_char, source: *const u32,
                              count: usize, target: *const u32, weights: *const f32) -> c_int;

    /// Stop the running submission on this handle (any thread).
    pub fn aprn_cql2_cancel(cql2: *mut aprn_cql2_t);

    /// A named result's envelope, or NULL.
    pub fn aprn_cql2_result(cql2: *mut aprn_cql2_t, name: *const c_char) -> *mut c_char;

    /// The session's branches and named results as JSON.
    pub fn aprn_cql2_environment(cql2: *mut aprn_cql2_t) -> *mut c_char;

    /// The typed-result ABI major (2).
    pub fn aprn_v2_abi_major() -> u32;

    /// Open a typed-result session; `*error` gets an ERROR envelope on failure.
    pub fn aprn_v2_open(path: aprn_v2_bytes, options: *const aprn_v2_options,
                        out: *mut *mut aprn_v2_session, error: *mut *mut aprn_v2_result) -> i32;

    /// Run one statement; `*out` is its envelope.
    pub fn aprn_v2_execute(session: *mut aprn_v2_session, cql: aprn_v2_bytes,
                           token: *const aprn_v2_cancel, out: *mut *mut aprn_v2_result) -> i32;

    /// The session's capabilities (aprn.capabilities/1).
    pub fn aprn_v2_capabilities(session: *mut aprn_v2_session, out: *mut *mut aprn_v2_result) -> i32;

    /// The result's JSON, valid until the result is released.
    pub fn aprn_v2_result_json(result: *const aprn_v2_result, out: *mut aprn_v2_bytes) -> i32;

    /// The status of the call that produced the result.
    pub fn aprn_v2_result_status(result: *const aprn_v2_result) -> i32;

    /// A new cancel token, or NULL.
    pub fn aprn_v2_cancel_new() -> *mut aprn_v2_cancel;
    /// Request cancellation (any thread).
    pub fn aprn_v2_cancel_request(token: *mut aprn_v2_cancel);
    /// Release a token (NULL is allowed).
    pub fn aprn_v2_cancel_release(token: *mut aprn_v2_cancel);
    /// Release a result (NULL is allowed).
    pub fn aprn_v2_result_release(result: *mut aprn_v2_result);
    /// Close a session (NULL is allowed).
    pub fn aprn_v2_close(session: *mut aprn_v2_session);

    /// Free a string returned by `aprn_cql_execute` (NULL is allowed).
    /// Mirrors `aprn_free_string` (apeiron_c.h:312).
    pub fn aprn_free_string(str: *mut c_char);
}
