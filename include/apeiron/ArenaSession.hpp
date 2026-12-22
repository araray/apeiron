// ============================================================================
// Apeiron — ArenaSession: Shared Arena Initialization Helper
// ============================================================================
//
// Factored out of cmd_cql() and cmd_tui() in main.cpp to eliminate ~80 lines
// of duplicated arena → HNSW → graph → executor context setup logic.
//
// Usage:
//   apeiron::ArenaSession::Options opts;
//   opts.graph_k = 12;
//   auto session = apeiron::ArenaSession::open("path/to/arena.aprn", opts);
//   if (session) {
//       auto& ctx = session->executor_context();
//       // ... use ctx with Executor, TUI, etc.
//   }
//
//   ArenaSession::open(path) also works with default options.
//
// v0.9.0 — New file (Audit T2-4).
// ============================================================================

#pragma once

#include "apeiron/core/EventLog.hpp"
#include "apeiron/core/Graph.hpp"
#include "apeiron/core/GraphReranker.hpp"
#include "apeiron/core/HNSWIndex.hpp"
#include "apeiron/core/HyperArena.hpp"
#include "apeiron/core/ProjectionCache.hpp"
#include "apeiron/core/Types.hpp"
#include "apeiron/core/WriterLock.hpp"
#include "apeiron/PinnedView.hpp"
#include "apeiron/query/Executor.hpp"
#include "apeiron/systems/Ingest.hpp"
#include "apeiron/systems/Louvain.hpp"
#include "apeiron/systems/PhysarumSolver.hpp"
#include "apeiron/systems/SheafConsistency.hpp"

#include <cstddef>
#include <cstdint>
#include <expected>
#include <filesystem>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace apeiron {

// ---------------------------------------------------------------------------
// Named constants for executor defaults (Audit T2-6)
// ---------------------------------------------------------------------------

/// Default snippet truncation length for SEARCH results.
inline constexpr std::size_t kDefaultSnippetMaxLen = 120;

/// Default sample size cap for HOMOLOGY command.
inline constexpr std::size_t kDefaultHomologySampleCap = 500;

/// Number of command history lines shown in the TUI command pane.
inline constexpr std::size_t kTuiCommandHistoryLines = 4;

// ---------------------------------------------------------------------------
// ArenaSession — one-shot loader for arena + HNSW + graph + executor context
// ---------------------------------------------------------------------------

class ArenaSession {
public:
    /// Options for ArenaSession::open(). All fields have safe defaults so
    /// open(path) alone keeps working.
    struct Options {
        /// Open the arena read-only (PROT_READ mapping). Query commands use
        /// this so they cannot mutate the arena file; HNSWIndex skips the
        /// graph_used superblock write when the persisted value is already
        /// current, so attaching to an up-to-date index stays write-free.
        bool read_only = false;

        /// k for the k-NN graph rebuild from HNSW search results.
        uint32_t graph_k = 10;

        /// The projection sidecar (core/ProjectionCache.hpp) a read-only
        /// session uses for a derived k-NN graph: Auto follows the
        /// APRN_PROJECTION_CACHE environment variable ("off", "read" or
        /// "on"; unset means on); Read loads a matching sidecar but never
        /// writes one; ReadWrite also writes the derived projection.
        enum class ProjectionCache : uint8_t { Auto, Off, Read, ReadWrite };
        ProjectionCache projection_cache = ProjectionCache::Auto;

        /// A named disposable projection (`<arena>.projections/<name>`) to
        /// use as the graph instead of the edge store or the default
        /// derivation; read-only sessions only. Without projection_build
        /// its descriptor must exist (it names the recipe and width); a
        /// stale or missing projection file is a cache miss, re-derived
        /// with that recipe and, unless the cache mode forbids it, written.
        std::string projection_name;
        /// Build (or rebuild) the named projection with this recipe and
        /// graph_k, writing its file and descriptor.
        std::optional<core::ProjectionRecipe> projection_build;
        /// The affinity kernel of a projection built with projection_build
        /// (a named projection read back uses its descriptor's).
        core::ProjectionKernel projection_kernel = core::ProjectionKernel::Inverse;
        /// A local rebuild of low-recall rows for a projection built with
        /// projection_build (spec GRA-03).
        std::optional<core::ProjectionRepair> projection_repair;
        /// How a projection built with projection_build counts its k
        /// choices: new builds count k distinct non-self neighbours.
        core::SelfPolicy projection_self = core::SelfPolicy::Exclude;
        /// The radius recipe's r: every pair whose analysis length is at
        /// most r. Required by ProjectionRecipe::Radius, refused otherwise.
        std::optional<double> projection_radius;

        /// Shell command for ExternalEmbeddingProvider (text in on stdin,
        /// floats out on stdout). Empty → StubEmbeddingProvider.
        std::string embed_cmd;

        /// In-process embedding callback — same signature as
        /// query::ExecutorContext::EmbedCallback (text, output span) →
        /// success. When set it takes precedence over embed_cmd/stub wiring,
        /// so an embedding host (e.g. the Python binding) supplies vectors
        /// without shelling out. Default (empty) keeps the old behaviour.
        std::function<bool(std::string_view, std::span<float>)> embed_fn;

        /// Declared model identity for LOAD/INSERT runs (ING-04, see
        /// IngestConfig::embed_model): lets the same model reached
        /// through a callback and through the CLI extend one arena.
        std::string embed_model;

        /// ExecutorContext::snippet_max_len override (query.snippet_max_len).
        std::size_t snippet_max_len = kDefaultSnippetMaxLen;

        /// ExecutorContext::homology_sample_cap override
        /// (query.homology_sample_cap).
        std::size_t homology_sample_cap = kDefaultHomologySampleCap;

        /// ExecutorContext::graph_rerank_weight override
        /// (query.graph_rerank_weight; 0 disables NEAREST rerank).
        float graph_rerank_weight = core::kDefaultGraphRerankWeight;

        /// ExecutorContext::graph_rerank_predicted_bonus override
        /// (query.graph_rerank_predicted_bonus; 0 = RET-02 default).
        float graph_rerank_predicted_bonus = 0.0f;

        /// ExecutorContext::deadline_ms (query.deadline_ms): per-statement
        /// deadline for PREDICT, PATHFIND, HOMOLOGY and COMMUNITY; 0 = none.
        uint64_t deadline_ms = 0;

        /// ExecutorContext::limits (query.max_rows, query.max_statement_bytes,
        /// query.max_tokens, query.max_ast_depth; spec v1.1 CQL-02).
        query::QueryLimits limits{};

        /// Base Physarum config for PATHFIND (physarum.* config keys).
        systems::PhysarumConfig physarum;

        /// Base Louvain config for COMMUNITY (community.* config keys).
        systems::LouvainConfig community;
    };

    /// Try to open an arena file at `path` and build the HNSW index,
    /// k-NN graph, text accessor, and executor context, using default
    /// options.
    ///
    /// @param path  Path to the .aprn arena file.
    /// @return A fully-initialised session, or std::nullopt on failure.
    ///         Errors are printed to stderr.
    [[nodiscard]] static std::optional<ArenaSession> open(
        const std::string& path) {
        return open(path, Options{});
    }

    /// Try to open an arena file at `path` and build the HNSW index,
    /// k-NN graph, text accessor, and executor context.
    ///
    /// @param path     Path to the .aprn arena file.
    /// @param options  Behaviour toggles (see Options).
    /// @return A fully-initialised session, or std::nullopt on failure.
    ///         Errors are printed to stderr.
    [[nodiscard]] static std::optional<ArenaSession> open(
        const std::string& path, const Options& options);

    /// As open(path, options), and on failure `why` names the cause
    /// ("arena not found", "arena has no entities", ...), so a caller that
    /// named a file can refuse with it instead of substituting other data.
    [[nodiscard]] static std::optional<ArenaSession> open(
        const std::string& path, const Options& options, std::string& why);

    // Move-only (unique_ptr members).
    ArenaSession(ArenaSession&&) noexcept = default;
    ArenaSession& operator=(ArenaSession&&) noexcept = default;
    ArenaSession(const ArenaSession&) = delete;
    ArenaSession& operator=(const ArenaSession&) = delete;

    // -----------------------------------------------------------------------
    // Accessors
    // -----------------------------------------------------------------------

    [[nodiscard]] core::HyperArena& arena() noexcept { return *arena_; }
    [[nodiscard]] const core::HyperArena& arena() const noexcept { return *arena_; }

    [[nodiscard]] core::HNSWIndex& hnsw() noexcept { return *hnsw_; }
    /// The projection sidecar's report as a JSON object ({"mode", "state",
    /// "detail", "key"}), or "null" when the graph is not derived here.
    [[nodiscard]] std::string projection_cache_json() const;

    /// The k of the k-NN graph this session derives (Options::graph_k).
    [[nodiscard]] uint32_t graph_k() const noexcept { return opts_.graph_k; }
    [[nodiscard]] const core::HNSWIndex& hnsw() const noexcept { return *hnsw_; }

    /// The working graph. On a read-only session over an arena with no
    /// committed edge store, the first call derives the k-NN graph from
    /// the HNSW index (spec S1-12: derivation on request, not at open).
    [[nodiscard]] core::Graph& graph() { ensure_graph(); return *graph_; }
    [[nodiscard]] const core::Graph& graph() const { ensure_graph(); return *graph_; }

    /// True while a derived graph is still pending: the arena has no
    /// committed store and nothing has asked for the graph yet. Reads that
    /// need only vectors, text or the index never build it.
    /// For a session over a named projection, or a deferred derived graph:
    /// the sidecar's state (hit, missing, stale, invalid, off) without
    /// deriving anything; a hit loads the graph.
    [[nodiscard]] std::string probe_projection() const;

    /// Both input ranks of the derived k-NN arc u -> v (spec GRA-02):
    /// v's 1-based place among u's own choices and u's among v's, 0 when
    /// that row did not choose the other. nullopt when the graph was not
    /// derived from the HNSW index (a committed store, or a projection
    /// file without ranks) or holds no such arc. Builds a pending graph.
    [[nodiscard]] std::optional<std::pair<uint32_t, uint32_t>> arc_ranks(uint32_t u, uint32_t v) const;

    /// The graph's effective recipe (spec "A stored graph also has an
    /// effective recipe"), as JSON: graph_source, requested_k, effective_k,
    /// self_policy, run_history ([{run, graph_k}] from the lineage
    /// companion) and row_map_digest (the live rows in node order). Null
    /// where a value cannot be reconstructed: a stored symmetric graph
    /// keeps no per-row choices, so its effective_k is null, and a run
    /// recorded before widths were recorded gives a null graph_k. Never
    /// builds a pending graph (its effective_k is null until it is built).
    [[nodiscard]] std::string effective_recipe_json() const;

    [[nodiscard]] bool graph_deferred() const noexcept {
        return deferred_ && deferred_->pending;
    }

    [[nodiscard]] std::vector<uint32_t>& communities() noexcept { return *communities_; }
    [[nodiscard]] const std::vector<uint32_t>& communities() const noexcept { return *communities_; }

    [[nodiscard]] uint32_t embed_dim() const noexcept { return embed_dim_; }
    [[nodiscard]] std::size_t vec_bytes() const noexcept { return vec_bytes_; }
    [[nodiscard]] uint32_t node_count() const noexcept { return node_count_; }

    /// Log-owned event timeline (viz spec §5.5): engines with a
    /// ctx_.event_log pointer append graph-evolution events here.
    /// The const overload is the read face GraphSnapshot::from_session
    /// serializes the bounded tail from (the graph()/executor_context()
    /// pair pattern).
    [[nodiscard]] core::EventLog& event_log() noexcept { return *event_log_; }
    [[nodiscard]] const core::EventLog& event_log() const noexcept { return *event_log_; }

    /// Filesystem path the arena was opened from (snapshot provenance).
    [[nodiscard]] const std::string& arena_path() const noexcept { return arena_path_; }

    /// Blob-heap byte offset where the canonical vector block begins
    /// (superblock.vector_base_offset; 0 for legacy base-0 arenas).
    [[nodiscard]] uint64_t vector_base_offset() const noexcept { return vector_base_offset_; }

    /// Pre-built executor context, ready to pass to query::Executor.
    [[nodiscard]] query::ExecutorContext& executor_context() noexcept { return exec_ctx_; }
    [[nodiscard]] const query::ExecutorContext& executor_context() const noexcept { return exec_ctx_; }

    // -----------------------------------------------------------------------
    // Entity ↔ graph-node translation
    //
    // HNSW stores real arena entity ids, which are not graph node indices
    // once ids are recycled. Graph node i corresponds to the i-th entry of
    // the ascending list of live entity ids (EntityManager::for_each_alive
    // iterates the bitmask low-to-high).
    // -----------------------------------------------------------------------

    /// Ascending list of live entity ids; node i ↔ live_entities()[i].
    [[nodiscard]] const std::vector<EntityId>& live_entities() const noexcept;

    /// Graph node index of a live entity, or std::nullopt if the entity is
    /// dead or has no graph node.
    [[nodiscard]] std::optional<uint32_t> node_of(EntityId eid) const;

    /// The entity's incarnation (spec ID-04, RET-03): how many earlier
    /// rows held its id, counted from the vector index's retired nodes.
    /// nullopt when the entity is not alive or has no indexed vector.
    /// With the entity id it forms the protected reference `E@I` that CQL
    /// DML accepts and refuses as stale once the row is gone or recycled.
    [[nodiscard]] std::optional<uint32_t> incarnation(EntityId eid) const;

    /// Entity id at a graph node index (kInvalidEntity if out of range).
    [[nodiscard]] EntityId entity_of(uint32_t node_id) const noexcept;

    /// Accessor for reading vectors by entity ID.
    [[nodiscard]] const float* get_vector(EntityId eid) const;

    /// Accessor for reading a graph node's vector (translates node → entity).
    [[nodiscard]] const float* get_node_vector(uint32_t node_id) const;

    /// Accessor for reading text by node ID.
    [[nodiscard]] std::string get_text(uint32_t node_id) const;

    // -----------------------------------------------------------------------
    // Committed relations vs the working graph (spec v1.1 EVO-03, PRD-04)
    //
    // A writable session holds TWO adjacency images:
    //   committed  — exactly what the arena's edge store holds (as loaded
    //                or reconstructed at open), plus every relation change
    //                a durable operation has declared since.
    //   graph()    — the working analysis copy every executor, automaton
    //                and solver reads and mutates: PREDICT insertions,
    //                PATHFIND conductivity, automata links live here only.
    // Durable operations never serialize the working graph implicitly:
    // a note, tag or metadata edit writes only its field; link / unlink /
    // delete apply their declared delta to BOTH images and publish the
    // committed one. Predictions therefore cannot reach disk as a side
    // effect of an unrelated write (the 22 -> 50 edge leak of spec Part 02
    // Experiment D). Read-only sessions never publish, so they keep no
    // committed copy (committed_graph() is nullptr there).
    // -----------------------------------------------------------------------

    /// Where the session's graph came from at open (spec v1.1 T14 / OPS-02).
    enum class GraphSource : uint8_t {
        Loaded,          ///< Verified records from a populated edge store
        CommittedEmpty,  ///< A committed empty store: zero arcs, no rebuild
        Derived,         ///< No committed store (absent or unsaved): k-NN
                         ///< rebuilt from the HNSW index
        Withheld,        ///< The store failed verification: zero arcs shown,
                         ///< every write that would overwrite it refused
        Projection,      ///< A named disposable projection (Options::projection_name)
    };

    [[nodiscard]] GraphSource graph_source() const noexcept { return graph_source_; }

    /// One-line explanation of graph_source() (store state, counts, and
    /// for Withheld the first failing record and why).
    [[nodiscard]] const std::string& graph_source_detail() const noexcept {
        return graph_source_detail_;
    }

    /// Short name of a GraphSource ("loaded", "committed-empty", ...).
    [[nodiscard]] static const char* graph_source_name(GraphSource s) noexcept;

    /// The identity of the readable state now (spec ARC-01): advances the
    /// generation when the graph, committed set, labels or live rows
    /// changed since the last call. See PinnedView.hpp.
    [[nodiscard]] SessionIdentity identity() const;

    /// Introspection (spec API-03 / T21): one JSON object every client
    /// reports the same way — {"backend","dialect","read_only",
    /// "graph_source","graph_source_detail","generation","nodes",
    /// "edges" (undirected pairs, self-loops once),"edge_types" (sorted
    /// names present),"embedder"
    /// ("callback"|"command"|"stub"),"capabilities":[...]}.
    /// `backend` names the client ("cli", "c", "nanobind", ...); the
    /// rest comes from this session, so equal arenas compare equal.
    [[nodiscard]] std::string introspect_json(std::string_view backend) const;

    /// An immutable copy of the readable state for read-only work off the
    /// owner (spec ARC-01, T05). Reused while the generation is unchanged.
    /// Shares the arena mapping, so it stays valid after the session closes.
    [[nodiscard]] std::shared_ptr<const PinnedView> pin() const;

    /// The committed relation set, or nullptr on a read-only session.
    [[nodiscard]] const core::Graph* committed_graph() const noexcept {
        return committed_.get();
    }

    /// Apply one declared relation change to the committed set (when the
    /// session has one) and then to the working graph, without publishing.
    /// `delta` runs once per image; `is_committed` tells it which (callers
    /// report counts from the committed pass). Node ids are the session's
    /// current indexing, which both images share.
    void apply_relation_delta(
        const std::function<void(core::Graph& g, bool is_committed)>& delta);

    /// Publish the committed relation set into the arena's edge store
    /// (EdgeStore::save_graph). The working graph is not consulted.
    /// @returns false on a read-only session or when the save fails.
    bool persist_committed();

    /// Record that a committed entity field (tag, note, metadata) changed,
    /// so the next result's generation differs from earlier ones (spec
    /// ARC-01; conformance review 7fea3c6, finding 05: a field edit kept
    /// the generation and a cache keyed on it would serve stale rows).
    /// Curation's field operations call it.
    void note_field_change() noexcept {
        if (identity_) ++identity_->field_revision;
    }

    /// EXPLICIT publication of the whole working graph: saves graph() into
    /// the edge store and makes it the new committed set. This is the one
    /// way session-local changes (predictions, flow state) become durable,
    /// and it only happens when a caller asks for it by name (the pipeline
    /// `edges` step, Python `Session.persist_edges()`).
    /// @returns true when the edges were persisted.
    bool persist_edges();

    /// Remove a DESTROYED entity from the session's live bookkeeping and
    /// re-express the working graph, the committed set, node index,
    /// community labels and text-entry map in the resulting node indexing
    /// (curation deletes, T2-11). Nothing is published here.
    ///
    /// Every node id above the entity's old position shifts down by one:
    /// the surviving half-edges are snapshotted as entity pairs and
    /// re-added after the shift, so the heap graph stays an exact image
    /// of the arena minus the dead entity and the SAME session accepts
    /// further operations. Vectors only shrink or are rewritten in place
    /// (no reallocation), so raw pointers captured in the executor
    /// context stay valid. The HNSW index keeps its dead slot (no removal
    /// API) — raw HNSW search can still return the dead id until the
    /// arena is re-indexed.
    ///
    /// @pre `eid` has already been destroyed in the EntityManager.
    /// @returns false when the entity is still alive or has no node.
    bool forget_entity(EntityId eid);

    // -----------------------------------------------------------------------
    // Session mutations (T2-15: CQL LOAD / INSERT under --write)
    // -----------------------------------------------------------------------

    /// LOAD "path" [AS label] [MAPPING "toml"] [DIM n] on a writable
    /// session: ingest `path` through the real ingestion pipeline into this
    /// open arena and re-index the whole session around the added
    /// entities — vectors repacked into one canonical block, texts and the
    /// offset table merged, graph rebuilt (surviving COMMITTED edges + kNN
    /// edges for the new entities), edge store rewritten, provenance line
    /// appended. Working-graph-only changes (PREDICT insertions, PATHFIND
    /// conductivity) are discarded: the working graph restarts from the
    /// new committed state rather than publishing them.
    ///
    /// `label` only names the load in the summary and provenance line.
    /// `mapping_path` selects an `aprn analyze`-shaped TOML mapping.
    /// `dim` (when `has_dim`) must match the arena's embedding dimension.
    ///
    /// Fails cleanly when the live entity ids (old and new together) are
    /// not contiguous: the canonical vector block cannot be laid out for
    /// them, so the session stays un-re-indexed and the arena should be
    /// reopened.
    ///
    /// `control` stops the run (ARC-03) up to the point where the pipeline
    /// publishes; a stopped LOAD fails with "ingest stopped ..." and the
    /// arena and session are unchanged.
    [[nodiscard]] query::ExecutorContext::MutationResult load_file(
        const std::string& path, const std::string& label,
        const std::string& mapping_path, bool has_dim, uint32_t dim,
        const core::OpControl& control = {});

    /// INSERT NODE "text" [VECTOR [..]] [METADATA "json"] on a writable
    /// session: one new entity from `text` through the real pipeline
    /// (exactly one chunk). `vector` is stored as-is when `has_vector`
    /// (its size must match the arena's embedding dimension); otherwise
    /// the text is embedded with the session's provider. `metadata`
    /// (when `has_metadata`) must be a JSON object. Returns the new
    /// entity id.
    [[nodiscard]] std::expected<EntityId, std::string> insert_node(
        const std::string& text, const std::vector<float>& vector,
        bool has_vector, const std::string& metadata, bool has_metadata);

    /// Ingest pre-read structured documents into this open arena and
    /// re-index the session around the added entities — the same
    /// snapshot → pipeline → adopt_ingest flow load_file uses, but for
    /// documents the caller already collected (the `aprn ingest`
    /// populated-arena route). The pipeline runs with build_graph=false
    /// (the session graph is rebuilt by the adopt) and
    /// merge_populated=false (the adopt merges after the run; a double
    /// merge would only waste blob space); the caller's chunking, HNSW
    /// and thread settings are kept.
    ///
    /// `embedder` supplies vectors for chunks without a structured
    /// vector; its dimension must match the arena's embedding
    /// dimension. `provenance_op` / `provenance_args` label the
    /// adopt's provenance line (args must be a JSON object body; empty
    /// means `{}`). `progress` (when set) is forwarded to the
    /// pipeline's per-100-chunks callback.
    [[nodiscard]] std::expected<systems::IngestResult, std::string>
    ingest_documents(
        const std::vector<systems::StructuredDocument>& documents,
        std::unique_ptr<systems::EmbeddingProvider> embedder,
        const systems::IngestConfig& config,
        std::string_view provenance_op,
        std::string_view provenance_args,
        systems::IngestPipeline::ProgressCallback progress = {});

    // -----------------------------------------------------------------------
    // Embed2D coordinates (T2-18: stored 2-D projections)
    // -----------------------------------------------------------------------

    /// Write the 2-D projection point (e.g. a UMAP coordinate) for one
    /// entity. Registers the Embed2D column on demand through
    /// ensure_embed2d_component(). Returns false when the column cannot
    /// be resolved (read-only unregistered arena, registry overflow) or the
    /// entity exceeds the arena's entity capacity.
    bool set_embed2d(EntityId eid, float x, float y);

    /// Read back one entity's 2-D point; std::nullopt when the Embed2D
    /// column is not registered.
    [[nodiscard]] std::optional<std::pair<float, float>>
    get_embed2d(EntityId eid) const;

private:
    ArenaSession() = default;

    /// Entity-id ↔ graph-node bookkeeping. Heap-allocated so callbacks
    /// captured in ExecutorContext keep valid addresses across session moves.
    /// The two blob bases live here too: executor-context lambdas capture
    /// `this`-independent pointers only, so a session mutation that
    /// relocates a blob region (T2-15 vector repack / text merge) updates
    /// the base here and every captured accessor sees it.
    struct EntityIndex {
        std::vector<EntityId> live;                        ///< Ascending live ids.
        std::unordered_map<EntityId, uint32_t> to_node;    ///< id → node index.
        uint64_t vector_base = 0;   ///< Canonical vector block base (superblock mirror).
        uint64_t text_base = 0;      ///< Text region base (derived, not persisted).
        /// Incarnation cache (spec ID-04): retired index nodes per entity
        /// and the entities with a live node. Rebuilt when the index grows
        /// or an entity is forgotten (inc_dirty).
        std::unordered_map<EntityId, uint32_t> inc_retired;
        std::unordered_map<EntityId, bool>     inc_indexed;
        uint32_t inc_nodes = UINT32_MAX;
        bool     inc_dirty = true;
    };

    /// incarnation() over heap-held parts, for the executor hook.
    static std::optional<uint32_t> incarnation_of(const core::HyperArena* arena,
                                                  const core::HNSWIndex* hnsw,
                                                  EntityIndex* ix, EntityId eid);

    /// A k-NN graph to derive on first use (S1-12). Heap-held with raw
    /// pointers to heap-held members, like graph_, so the executor's
    /// prepare hook stays valid across open()'s return-by-value move.
    struct DeferredGraph {
        bool pending = false;
        core::Graph* graph = nullptr;
        const core::HNSWIndex* hnsw = nullptr;
        const EntityIndex* index = nullptr;
        std::function<const float*(EntityId)> vector;
        uint32_t k = 0;

        // The projection sidecar (read-only sessions; ProjectionCache.hpp).
        const core::HyperArena* arena = nullptr;
        std::string arena_path;
        Options::ProjectionCache cache = Options::ProjectionCache::Off;
        std::string cache_state = "off";   ///< off, pending, hit, missing, stale, invalid
        std::string cache_detail;          ///< Why a miss, and what was written
        std::string cache_key;             ///< Key digest (hex) once computed

        // A named projection (Options::projection_name).
        std::string name;                  ///< Empty: the default sidecar
        core::ProjectionRecipe recipe = core::ProjectionRecipe::Union;
        core::ProjectionKernel kernel = core::ProjectionKernel::Inverse;
        /// Both input ranks per arc (key u << 32 | v), from the derivation
        /// or a ranked projection file.
        std::unordered_map<uint64_t, std::pair<uint32_t, uint32_t>> ranks;
        std::optional<core::ProjectionRepair> repair;  ///< GRA-03 local rebuild
        std::optional<double> radius;                  ///< The radius recipe's r
        core::SelfPolicy self = core::SelfPolicy::Window;  ///< The default derivation is legacy
        std::optional<uint32_t> effective_k;  ///< Most own choices any row kept; set once built
        core::ProjectionRepairReport repair_report;    ///< Filled by a derivation that repaired
        std::optional<core::ProjectionAccounting> accounting;  ///< Filled by an exclude derivation
        void keep_ranks(const core::CsrProjection& projection);
        bool probed = false;
        std::optional<core::Sha256::Digest> key;
        std::filesystem::path sidecar;

        /// Compute the key and read the sidecar; a hit loads the graph.
        void probe();
        /// Derive now if still pending; afterwards a no-op.
        void ensure();
    };

    /// Pre-run snapshot for adopt_ingest (T2-15): everything the ingest
    /// pipeline overwrites or renumbers, captured before load_file /
    /// insert_node run the pipeline.
    struct IngestSnapshot {
        /// Surviving graph half-edges as entity pairs.
        struct PairEdge {
            EntityId src;
            EntityId dst;
            float    weight;
            float    length;
            core::EdgeType type;
            float    conductivity;
        };
        std::vector<PairEdge>    edges;       ///< Old edges, entity-keyed.
        std::vector<EntityId>    live;        ///< Old live ids (ascending).
        std::vector<uint32_t>    labels;      ///< Old community label per live[i].
        std::vector<TextOffsetEntry> text_table;  ///< Old table, HNSW-node order.
        uint64_t                 vector_base = 0;  ///< Old canonical vector base.
        uint64_t                 text_base = 0;     ///< Old text region base.
        uint32_t                 hnsw_nodes = 0;    ///< Old HNSW node count.
    };

    /// Capture the pre-mutation session state (see IngestSnapshot).
    [[nodiscard]] IngestSnapshot take_ingest_snapshot() const;

    /// Pre-write gate for an appending ingest (spec v1.1 STO-01, S0-08):
    /// refuses, before anything is written, when the run could leave the
    /// live entity ids other than a contiguous 0..N-1 range — the merge
    /// repacks the canonical vector block (base + id * vec_bytes) and
    /// cannot place rows around a gap. On success it orders free ids
    /// lowest first, so the run fills any holes and then appends, and the
    /// post-run contiguity check holds. `rows` is the exact number of rows
    /// the run adds when known (INSERT: 1): a run that fills every hole is
    /// allowed. Unknown (LOAD): any hole refuses. `op` names the statement.
    [[nodiscard]] std::expected<void, std::string> prepare_append(
        std::string_view op, std::optional<uint64_t> rows = std::nullopt);

    /// Shared tail of load_file/insert_node: adopt an already-run
    /// pipeline's outcome into the live session — repack vectors, merge
    /// texts + table, rebuild the entity index / graph / labels / text
    /// map, persist edges, flush, append the provenance line. Returns the
    /// entity ids the run allocated.
    /// The new rows' k-NN choices are searched with `knn_k`: the run's
    /// own width for an ingest, the session's for LOAD and INSERT.
    [[nodiscard]] std::expected<std::vector<EntityId>, std::string>
    adopt_ingest(systems::IngestPipeline& pipeline,
                 const IngestSnapshot& snap,
                 std::string_view provenance_op,
                 std::string_view provenance_args,
                 uint32_t knn_k);

    /// Fresh embedding provider mirroring the open() wiring (embed_fn
    /// callback wins, then embed_cmd, then the stub). A separate instance
    /// from the session's query-time embedder_: the pipeline takes
    /// ownership and dies with the load/insert call.
    [[nodiscard]] std::unique_ptr<systems::EmbeddingProvider>
    make_embedder(uint32_t dim) const;

    // graph_ / communities_ are heap-indirected for the same reason: the
    // executor context holds raw pointers to them and open() returns the
    // session by value (a move must not invalidate those pointers).
    // Shared so a PinnedView keeps the mapping its vector and text reads
    // use alive after the session closes (ARC-01).
    /// Held by a writable session for its lifetime (one writer per arena,
    /// see WriterLock.hpp). Declared before arena_ so it is released after
    /// the mapping and everything that writes through it.
    std::unique_ptr<core::WriterLock> writer_lock_;
    std::shared_ptr<core::HyperArena> arena_;
    std::unique_ptr<core::HNSWIndex>  hnsw_;
    std::unique_ptr<systems::EmbeddingProvider> embedder_;
    std::unique_ptr<EntityIndex>      entity_index_;
    std::unique_ptr<core::Graph>            graph_;
    std::unique_ptr<std::vector<uint32_t>>  communities_;

    uint32_t               embed_dim_  = 0;
    std::size_t            vec_bytes_  = 0;
    uint32_t               node_count_ = 0;
    uint64_t               vector_base_offset_ = 0;

    // Committed relation set (see "Committed relations vs the working
    // graph" above); null on read-only sessions.
    std::unique_ptr<core::Graph>            committed_;

    GraphSource graph_source_ = GraphSource::Derived;
    std::string graph_source_detail_;

    // Set when the graph is derived lazily (read-only, no committed store).
    std::unique_ptr<DeferredGraph> deferred_;
    void ensure_graph() const {
        if (deferred_) deferred_->ensure();
    }

    // Heap-indirected like graph_ so the executor context's raw
    // event_log pointer survives open()'s return-by-value move.
    std::unique_ptr<core::EventLog> event_log_;
    std::string           arena_path_;

    // Text offset table + node→entry map are heap-indirected like graph_/
    // communities_ above: the executor context's get_text lambda captures
    // their addresses, and T2-15 adopt_ingest GROWS them (a realloc must
    // not invalidate the captures).
    std::unique_ptr<std::vector<TextOffsetEntry>> text_offsets_;
    uint64_t                                     text_blob_base_ = 0;

    // Graph node id → text-table entry index (kInvalidNode when the node's
    // entity has no table entry). The persisted table is in ingest (slot)
    // order — entry i belongs to the entity inserted as HNSW node i — while
    // graph node ids are positions in the ascending live-entity list; the
    // two orders differ once entity ids are recycled.
    std::unique_ptr<std::vector<uint32_t>> text_entry_for_node_;

    // Options this session was opened with (T2-15): load_file/insert_node
    // rebuild the embedding provider from them.
    Options opts_;

    query::ExecutorContext exec_ctx_;

    // Identity tracking (ARC-01). Heap-indirected like graph_: the
    // executor context's generation callback captures its address.
    struct IdentityState {
        const core::Graph* graph = nullptr;
        const core::Graph* committed = nullptr;
        const std::vector<uint32_t>* labels = nullptr;
        const EntityIndex* index = nullptr;
        const char* source = "";
        uint64_t field_revision = 0;     ///< Bumped by note_field_change()
        SessionIdentity last{};          ///< generation 0 = never computed
        std::shared_ptr<const PinnedView> pinned;  ///< Cache for pin()

        SessionIdentity refresh();
    };
    std::unique_ptr<IdentityState> identity_;
};

// ---------------------------------------------------------------------------
// T2-18: Embed2D — persisted 2-D projection coordinates
// ---------------------------------------------------------------------------

/// Registered name of the persisted 2-D coordinate column.
inline constexpr std::string_view kEmbed2DComponentName = "Embed2D";

/// Find the persisted Embed2D column, registering it when the arena is
/// writable and the column is absent — the same pattern as
/// systems::ensure_topology_component / systems::ensure_metadata_component.
/// Returns std::nullopt on read-only unregistered arenas (or when
/// registration fails), in which case callers skip 2-D persistence
/// gracefully.
[[nodiscard]] std::optional<ComponentTypeId>
ensure_embed2d_component(core::HyperArena& arena);

// ---------------------------------------------------------------------------
// T2-12: machine-readable output helpers (`aprn export` / `aprn info`)
// ---------------------------------------------------------------------------

/// Output format for session_graph_export().
enum class ExportFormat {
    CSV,  ///< Two blocks: nodes (header + rows), blank line, edges (header + rows).
    JSON,  ///< {"nodes":{"columns":[..],"rows":[..]},"edges":{...}}
};

/// Serialize a session's graph as a machine-readable dump (T2-12:
/// `aprn export`).
///
/// Node rows: one per graph node — `node_id`, `entity` (arena id, not the
/// node index), `degree`, `community` (only when labels exist, i.e. any
/// label is non-zero), `x`,`y` (the stored Embed2D point; the columns
/// exist only when any live entity carries one — the Python layer's
/// presence rule; a registered column reads (0,0) for never-written
/// entities), `text` (the first `snippet_max_len` characters of the
/// node's text, UTF-8-boundary safe, empty when none).
///
/// Edge rows: one per directed half-edge — `source`, `target`, `weight`,
/// `conductivity`, `length`, `type` (name; undirected links appear as two
/// symmetric rows, mirroring the graph's storage).
///
/// CSV: a nodes block, a blank line, then an edges block; each block starts
/// with its own header line. JSON: one object with a per-table
/// {"columns","rows"} pair, matching QueryResult::format_json()'s schema.
/// Floats use shortest round-trip form; nothing is truncated silently.
[[nodiscard]] std::string session_graph_export(
    const ArenaSession& session, ExportFormat format,
    std::size_t snippet_max_len = kDefaultSnippetMaxLen);

/// The introspection block appended by `aprn info` (T2-12): one line per
/// registered component column (name, element size, element count from the
/// registry metadata) plus the persisted edge-store usage line
/// (`edge_count` records, used/capacity bytes; "none" when the arena
/// predates the store). The caller keeps printing the pre-existing info
/// lines; this returns only the new block.
[[nodiscard]] std::string arena_component_listing(
    const core::HyperArena& arena);

}  // namespace apeiron