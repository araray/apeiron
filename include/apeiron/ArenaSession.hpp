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

#include "apeiron/core/Graph.hpp"
#include "apeiron/core/GraphReranker.hpp"
#include "apeiron/core/HNSWIndex.hpp"
#include "apeiron/core/HyperArena.hpp"
#include "apeiron/core/Types.hpp"
#include "apeiron/query/Executor.hpp"
#include "apeiron/systems/Ingest.hpp"
#include "apeiron/systems/Louvain.hpp"
#include "apeiron/systems/PhysarumSolver.hpp"
#include "apeiron/systems/SheafConsistency.hpp"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <string>
#include <unordered_map>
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

        /// Shell command for ExternalEmbeddingProvider (text in on stdin,
        /// floats out on stdout). Empty → StubEmbeddingProvider.
        std::string embed_cmd;

        /// ExecutorContext::snippet_max_len override (query.snippet_max_len).
        std::size_t snippet_max_len = kDefaultSnippetMaxLen;

        /// ExecutorContext::homology_sample_cap override
        /// (query.homology_sample_cap).
        std::size_t homology_sample_cap = kDefaultHomologySampleCap;

        /// ExecutorContext::graph_rerank_weight override
        /// (query.graph_rerank_weight; 0 disables NEAREST rerank).
        float graph_rerank_weight = core::kDefaultGraphRerankWeight;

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
    [[nodiscard]] const core::HNSWIndex& hnsw() const noexcept { return *hnsw_; }

    [[nodiscard]] core::Graph& graph() noexcept { return *graph_; }
    [[nodiscard]] const core::Graph& graph() const noexcept { return *graph_; }

    [[nodiscard]] std::vector<uint32_t>& communities() noexcept { return *communities_; }
    [[nodiscard]] const std::vector<uint32_t>& communities() const noexcept { return *communities_; }

    [[nodiscard]] uint32_t embed_dim() const noexcept { return embed_dim_; }
    [[nodiscard]] std::size_t vec_bytes() const noexcept { return vec_bytes_; }
    [[nodiscard]] uint32_t node_count() const noexcept { return node_count_; }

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

    /// Entity id at a graph node index (kInvalidEntity if out of range).
    [[nodiscard]] EntityId entity_of(uint32_t node_id) const noexcept;

    /// Accessor for reading vectors by entity ID.
    [[nodiscard]] const float* get_vector(EntityId eid) const;

    /// Accessor for reading a graph node's vector (translates node → entity).
    [[nodiscard]] const float* get_node_vector(uint32_t node_id) const;

    /// Accessor for reading text by node ID.
    [[nodiscard]] std::string get_text(uint32_t node_id) const;

    /// Persist the session's current graph edges into the arena's edge
    /// store (EdgeStore::save_graph). Intended for writable sessions that
    /// mutate the graph after open (e.g., automata-inserted links):
    /// read-only sessions keep their arenas untouched and report failure.
    /// Writable legacy arenas are migrated (store carved) by open()
    /// itself, so this call always faces an existing store.
    /// @returns true when the edges were persisted.
    bool persist_edges();

private:
    ArenaSession() = default;

    /// Entity-id ↔ graph-node bookkeeping. Heap-allocated so callbacks
    /// captured in ExecutorContext keep valid addresses across session moves.
    struct EntityIndex {
        std::vector<EntityId> live;                        ///< Ascending live ids.
        std::unordered_map<EntityId, uint32_t> to_node;    ///< id → node index.
    };

    // graph_ / communities_ are heap-indirected for the same reason: the
    // executor context holds raw pointers to them and open() returns the
    // session by value (a move must not invalidate those pointers).
    std::unique_ptr<core::HyperArena> arena_;
    std::unique_ptr<core::HNSWIndex>  hnsw_;
    std::unique_ptr<systems::EmbeddingProvider> embedder_;
    std::unique_ptr<EntityIndex>      entity_index_;
    std::unique_ptr<core::Graph>            graph_;
    std::unique_ptr<std::vector<uint32_t>>  communities_;

    uint32_t               embed_dim_  = 0;
    std::size_t            vec_bytes_  = 0;
    uint32_t               node_count_ = 0;
    uint64_t               vector_base_offset_ = 0;

    // Text offset table (copied from arena blob for lifetime safety).
    std::vector<TextOffsetEntry> text_offsets_;
    uint64_t                     text_blob_base_ = 0;

    // Graph node id → text-table entry index (kInvalidNode when the node's
    // entity has no table entry). The persisted table is in ingest (slot)
    // order — entry i belongs to the entity inserted as HNSW node i — while
    // graph node ids are positions in the ascending live-entity list; the
    // two orders differ once entity ids are recycled.
    std::vector<uint32_t> text_entry_for_node_;

    query::ExecutorContext exec_ctx_;
};

}  // namespace apeiron