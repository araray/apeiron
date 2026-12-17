// include/apeiron/PinnedView.hpp
// ============================================================================
// Apeiron — session identity and pinned read views (spec v1.1 ARC-01, T05)
// ============================================================================
//
// ARC-01: "Resolve an operation to immutable values at admission ... A
// result carries those identities." S1's first step on the current tree:
//
//   SessionIdentity — what a session holds right now: a monotonic
//     `generation` plus the parts it summarizes (graph source, working and
//     committed graph revisions, label and live-row digests, vector base).
//     ArenaSession::identity() advances the generation whenever any part
//     changed since the last call, so equal generations of one session
//     mean the same readable state.
//
//   PinnedView — an immutable copy of that state for read-only work that
//     leaves the owner (a background analysis, a layout, a capture). It
//     holds its own graph, labels, live rows and text table, so later
//     edits, predictions, deletions or a cancelled operation never change
//     what it answers. ArenaSession::pin() reuses the last view while the
//     generation is unchanged, so repeated pins cost one copy.
//
// Metadata values are copied at pin time, so a pinned WHERE metadata[...]
// answers with the values of the pinned generation.
//
// What a view does NOT copy: vector and text bytes are read from the
// arena mapping at the addresses captured at pin time. Arena writes
// append (a merge writes a fresh vector block and text region), so those
// bytes stay as they were. The view shares ownership of the mapping, so
// it stays valid after the session closes; do not read a view's vectors
// or text concurrently with an arena resize. NEAREST on a view answers
// from the pinned graph (the session's HNSW index is live state).
//
// A view's executor context permits no effects: PREDICT, COMMUNITY,
// exports and DML are refused before they run (spec INT-02 / T17).
// ============================================================================

#pragma once

#include "apeiron/core/Graph.hpp"
#include "apeiron/core/Types.hpp"
#include "apeiron/query/Executor.hpp"

#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace apeiron {

namespace core { class HyperArena; }

/// The identity of a session's readable state (see the banner).
struct SessionIdentity {
    uint64_t generation = 0;          ///< Monotonic; advances on any change below
    std::string graph_source;         ///< "loaded", "committed-empty", "derived", "withheld"
    uint64_t graph_revision = 0;      ///< Working graph's core::Graph::revision()
    uint64_t committed_revision = 0;  ///< Committed set's revision (0 = none)
    uint64_t labels_digest = 0;       ///< FNV-1a of the community labels
    uint64_t live_rows = 0;           ///< Live entity count
    uint64_t live_digest = 0;         ///< FNV-1a of the live entity ids
    uint64_t vector_base = 0;         ///< Canonical vector block base
    uint64_t field_revision = 0;      ///< Count of committed field edits (tags, notes, metadata)

    /// Same state, ignoring the generation number itself.
    [[nodiscard]] bool same_state(const SessionIdentity& o) const noexcept {
        return graph_source == o.graph_source && graph_revision == o.graph_revision &&
               committed_revision == o.committed_revision &&
               labels_digest == o.labels_digest && live_rows == o.live_rows &&
               live_digest == o.live_digest && vector_base == o.vector_base &&
               field_revision == o.field_revision;
    }
};

/// FNV-1a 64 over a span of integers (identity digests).
template <class T>
[[nodiscard]] uint64_t identity_digest(const std::vector<T>& values) noexcept {
    uint64_t h = 1469598103934665603ull;
    for (const T& v : values) {
        auto x = static_cast<uint64_t>(v);
        for (int i = 0; i < 8; ++i) {
            h ^= (x & 0xFFu);
            h *= 1099511628211ull;
            x >>= 8;
        }
    }
    return h;
}

/// An immutable copy of a session's readable state (see the banner).
class PinnedView {
public:
    /// What a view holds. Built by ArenaSession::pin().
    struct Data {
        SessionIdentity identity;
        core::Graph graph;
        std::vector<uint32_t> communities;
        std::vector<EntityId> live;
        std::unordered_map<EntityId, uint32_t> to_node;
        std::vector<TextOffsetEntry> text_table;
        std::vector<uint32_t> text_entry_for_node;
        uint64_t text_base = 0;
        uint32_t embed_dim = 0;
        std::shared_ptr<const core::HyperArena> arena;  ///< For vector/text bytes
        /// Metadata JSON per node as of the pin (spec ARC-01, T05; review
        /// 7fea3c6 finding 05): a later UPDATE ... SET METADATA must not
        /// change what a pinned WHERE metadata[...] reads. Empty when the
        /// session had no metadata accessor.
        std::vector<std::string> metadata;
        bool has_metadata = false;
        std::string arena_id;  ///< The arena's identity (spec ID-04); empty when unassigned
        /// The copy's estimated size, counted into pinned_bytes_in_use()
        /// by account() and out again when the data is freed.
        uint64_t bytes = 0;

        Data() = default;
        Data(const Data&) = delete;
        Data& operator=(const Data&) = delete;
        ~Data();
        /// Estimate `bytes` and add it to the process total (once).
        void account();
    };

    explicit PinnedView(std::shared_ptr<Data> data) : data_(std::move(data)) {}

    /// Bytes held by pinned view copies still alive in this process (the
    /// operational signal aprn_pinned_bytes, owner "pinned_view"): a view
    /// a slow consumer keeps after the session moved on stays counted.
    [[nodiscard]] static uint64_t pinned_bytes_in_use() noexcept;

    [[nodiscard]] const SessionIdentity& identity() const noexcept { return data_->identity; }
    [[nodiscard]] uint64_t generation() const noexcept { return data_->identity.generation; }
    [[nodiscard]] const core::Graph& graph() const noexcept { return data_->graph; }
    [[nodiscard]] const std::vector<uint32_t>& communities() const noexcept {
        return data_->communities;
    }
    [[nodiscard]] const std::vector<EntityId>& live_entities() const noexcept {
        return data_->live;
    }
    [[nodiscard]] uint32_t node_count() const noexcept { return data_->graph.num_nodes(); }

    /// Vector of a graph node as pinned (nullptr when absent).
    [[nodiscard]] const float* get_node_vector(uint32_t node_id) const;

    /// Stored text of a graph node as pinned (empty when absent).
    [[nodiscard]] std::string get_text(uint32_t node_id) const;

    /// A read-only executor context over this view: no effects permitted,
    /// every result stamped with the pinned generation. The context keeps
    /// the view's data alive on its own.
    [[nodiscard]] query::ExecutorContext read_context() const;

private:
    std::shared_ptr<Data> data_;
};

} // namespace apeiron
