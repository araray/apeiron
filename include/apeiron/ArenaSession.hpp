// ============================================================================
// Apeiron — ArenaSession: Shared Arena Initialization Helper
// ============================================================================
//
// Factored out of cmd_cql() and cmd_tui() in main.cpp to eliminate ~80 lines
// of duplicated arena → HNSW → graph → executor context setup logic.
//
// Usage:
//   auto session = ArenaSession::open("path/to/arena.aprn", load_config());
//   if (session) {
//       auto& ctx = session->executor_context();
//       // ... use ctx with Executor, TUI, etc.
//   }
//
// v0.9.0 — New file (Audit T2-4).
// ============================================================================

#pragma once

#include "apeiron/core/Graph.hpp"
#include "apeiron/core/HNSWIndex.hpp"
#include "apeiron/core/HyperArena.hpp"
#include "apeiron/core/Types.hpp"
#include "apeiron/query/Executor.hpp"
#include "apeiron/systems/Ingest.hpp"
#include "apeiron/systems/SheafConsistency.hpp"

#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace apeiron {

// ---------------------------------------------------------------------------
// Named constants for executor defaults (Audit T2-6)
// ---------------------------------------------------------------------------

/// Default snippet truncation length for SEARCH results.
inline constexpr uint32_t kDefaultSnippetMaxLen = 120;

/// Default sample size cap for HOMOLOGY command.
inline constexpr uint32_t kDefaultHomologySampleCap = 500;

/// Number of command history lines shown in the TUI command pane.
inline constexpr std::size_t kTuiCommandHistoryLines = 4;

// ---------------------------------------------------------------------------
// ArenaSession — one-shot loader for arena + HNSW + graph + executor context
// ---------------------------------------------------------------------------

class ArenaSession {
public:
    /// Try to open an arena file at `path` and build the HNSW index,
    /// k-NN graph, text accessor, and executor context.
    ///
    /// @param path   Path to the .aprn arena file.
    /// @return A fully-initialised session, or std::nullopt on failure.
    ///         Errors are printed to stderr.
    [[nodiscard]] static std::optional<ArenaSession> open(
        const std::string& path);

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

    [[nodiscard]] core::Graph& graph() noexcept { return graph_; }
    [[nodiscard]] const core::Graph& graph() const noexcept { return graph_; }

    [[nodiscard]] std::vector<uint32_t>& communities() noexcept { return communities_; }
    [[nodiscard]] const std::vector<uint32_t>& communities() const noexcept { return communities_; }

    [[nodiscard]] uint32_t embed_dim() const noexcept { return embed_dim_; }
    [[nodiscard]] std::size_t vec_bytes() const noexcept { return vec_bytes_; }
    [[nodiscard]] uint32_t node_count() const noexcept { return node_count_; }

    /// Pre-built executor context, ready to pass to query::Executor.
    [[nodiscard]] query::ExecutorContext& executor_context() noexcept { return exec_ctx_; }
    [[nodiscard]] const query::ExecutorContext& executor_context() const noexcept { return exec_ctx_; }

    /// Accessor for reading vectors by entity ID.
    [[nodiscard]] const float* get_vector(EntityId eid) const;

    /// Accessor for reading text by node ID.
    [[nodiscard]] std::string get_text(uint32_t node_id) const;

private:
    ArenaSession() = default;

    std::unique_ptr<core::HyperArena> arena_;
    std::unique_ptr<core::HNSWIndex>  hnsw_;
    std::unique_ptr<systems::StubEmbeddingProvider> embedder_;

    core::Graph            graph_{0};
    std::vector<uint32_t>  communities_;
    uint32_t               embed_dim_  = 0;
    std::size_t            vec_bytes_  = 0;
    uint32_t               node_count_ = 0;

    // Text offset table (copied from arena blob for lifetime safety).
    std::vector<TextOffsetEntry> text_offsets_;
    uint64_t                     text_blob_base_ = 0;

    query::ExecutorContext exec_ctx_;
};

}  // namespace apeiron
