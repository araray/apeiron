// include/apeiron/core/Graph.hpp
// ============================================================================
// Apeiron — Graph (Weighted Adjacency Structure)
// ============================================================================
//
// A lightweight in-memory graph that stores edges with weights, conductivities,
// and type tags. Designed for use by the PhysarumSolver and
// CannistraciHebbSystem.
//
// Features:
//   - Dynamic edge insertion (no pre-allocation required).
//   - Fast neighbor traversal via adjacency list.
//   - Edge metadata: weight, conductivity, length, type.
//   - Can be built from HNSW layer-0 edges.
//   - Undirected by default (add_edge creates both directions).
//
// Memory model:
//   This graph lives on the heap (not in the mmap arena). Since the edge
//   store landed (EdgeStore.hpp, T2-01) its edges persist in the arena
//   itself, in an append-only record array at the graph-region tail: opens
//   load from a populated store instead of rebuilding from HNSW, and
//   EdgeStore::save_graph writes the current edges back on save/flush.
//   The HNSW index and blob heap remain the sources of truth for
//   vectors and text; with an absent or empty store, the edges are still
//   reconstructed on startup from the HNSW k-NN graph, exactly as before.
//
// Thread safety:
//   NOT thread-safe. External synchronization required.
//
// ============================================================================

#pragma once

#include "apeiron/core/Types.hpp"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <span>
#include <vector>

namespace apeiron::core {

// ---- Edge type tags ---------------------------------------------------------

/// Classification of how an edge was created.
///
/// Numeric values are persisted in edge records and the executor's STATS
/// output; append new types only — never renumber the existing ones.
enum class EdgeType : uint8_t {
    Original     = 0,  ///< From the input data (e.g., citation, co-occurrence)
    HNSW         = 1,  ///< From the HNSW nearest-neighbor graph
    Hallucinated = 2,  ///< Proposed by Cannistraci-Hebb automata
    Physarum     = 3,  ///< Emerged as high-conductivity path from Physarum solver
    Manual       = 4,  ///< Human curation link (`aprn link`, T2-11)
};

// ---- Edge and neighbor entries ---------------------------------------------

/// A directed half-edge stored in an adjacency list.
struct HalfEdge {
    uint32_t target;           ///< Target node ID
    float    weight;           ///< Semantic weight (e.g., similarity score)
    float    conductivity;     ///< Physarum tube conductivity D_ij
    float    length;           ///< Semantic length (e.g., 1/(1+similarity))
    EdgeType type;             ///< How the edge was created
    uint8_t  _pad[3] = {};

    bool operator==(const HalfEdge& rhs) const noexcept {
        return target == rhs.target;
    }
};

static_assert(sizeof(HalfEdge) == 20, "HalfEdge must be 20 bytes");

// ---- Graph -----------------------------------------------------------------

/// In-memory weighted graph with adjacency list representation.
///
/// Nodes are identified by contiguous uint32_t IDs in [0, num_nodes()).
/// Edges are stored as directed half-edges; undirected edges are represented
/// by two symmetric half-edges.
class Graph {
public:
    /// Construct an empty graph.
    Graph() = default;

    /// Construct a graph with the given number of nodes (no edges).
    explicit Graph(uint32_t num_nodes);

    // A copy or move keeps the source's revision. Assigning INTO a graph
    // replaces its content, so its revision moves past both its own and
    // the source's: equal revisions of one object always mean equal
    // content (ARC-01; e.g. the session's committed = working publish).
    Graph(const Graph&) = default;
    Graph(Graph&&) noexcept = default;
    Graph& operator=(const Graph& other);
    Graph& operator=(Graph&& other) noexcept;
    ~Graph() = default;

    // -- Node management ------------------------------------------------------

    /// Current number of nodes.
    [[nodiscard]] uint32_t num_nodes() const noexcept {
        return static_cast<uint32_t>(adj_.size());
    }

    /// Add a new node and return its ID.
    uint32_t add_node();

    /// Ensure the graph has at least `n` nodes (expands if needed).
    void ensure_nodes(uint32_t n);

    // -- Edge management ------------------------------------------------------

    /// Add an undirected edge between u and v (both directions).
    ///
    /// Duplicate guard (T2-11 precondition): when a direction already
    /// holds a half-edge with the exact same (target, type) pair, that
    /// direction is SKIPPED — no metadata update, no insertion. A
    /// same-target half-edge with a different type is still updated in
    /// place (historical behaviour), so every directed pair keeps
    /// appearing at most once per adjacency list.
    ///
    /// @param u     Source node.
    /// @param v     Target node.
    /// @param weight     Semantic weight/similarity.
    /// @param length     Semantic length (typically 1/(1+weight)).
    /// @param type       Edge classification.
    /// @param conductivity Initial Physarum conductivity (default 1.0).
    /// @returns true when either direction was inserted or updated;
    ///          false when both directions were exact (target, type)
    ///          duplicates and nothing changed.
    bool add_edge(uint32_t u, uint32_t v,
                  float weight = 1.0f,
                  float length = 1.0f,
                  EdgeType type = EdgeType::Original,
                  float conductivity = 1.0f);

    /// Add a directed half-edge from u to v.
    /// Use add_edge() for undirected graphs (adds both directions).
    ///
    /// Duplicate guard: an exact (u, v, type) match skips the call.
    /// @returns true when the half-edge was inserted or updated (a
    ///          same-target entry with a different type got the new
    ///          metadata), false when it was an exact duplicate.
    bool add_directed_edge(uint32_t u, uint32_t v,
                           float weight = 1.0f,
                           float length = 1.0f,
                           EdgeType type = EdgeType::Original,
                           float conductivity = 1.0f);

    /// Check if a directed edge from u to v exists.
    [[nodiscard]] bool has_edge(uint32_t u, uint32_t v) const;

    /// Remove a directed edge from u to v (if exists).
    /// Returns true if the edge was found and removed.
    bool remove_directed_edge(uint32_t u, uint32_t v);

    /// Remove an undirected edge between u and v (both directions).
    /// Returns true if at least one direction was found and removed.
    bool remove_edge(uint32_t u, uint32_t v);

    // -- Neighbor access ------------------------------------------------------

    /// Get the adjacency list (half-edges) of a node.
    [[nodiscard]] std::span<const HalfEdge> neighbors(uint32_t node) const;

    /// Get a mutable reference to the adjacency list of a node.
    [[nodiscard]] std::span<HalfEdge> neighbors_mut(uint32_t node);

    /// Degree of a node (number of outgoing half-edges).
    [[nodiscard]] uint32_t degree(uint32_t node) const;

    // -- Bulk access ----------------------------------------------------------

    /// Total number of directed half-edges in the graph.
    [[nodiscard]] std::size_t num_edges() const noexcept { return edge_count_; }

    /// Iterate over all edges. Callback receives (source, half_edge).
    void for_each_edge(std::function<void(uint32_t src, const HalfEdge& e)> fn) const;

    /// Iterate over all edges with mutable access. Callback receives (source, half_edge).
    void for_each_edge_mut(std::function<void(uint32_t src, HalfEdge& e)> fn);

    // -- Graph construction helpers -------------------------------------------

    /// Find the intersection of neighbor sets of u and v.
    /// Returns a vector of node IDs that are neighbors of both u and v,
    /// in the adjacency-list order of the smaller of the two lists.
    /// O(deg(u) + deg(v)) via a generation-stamped membership array.
    [[nodiscard]] std::vector<uint32_t> common_neighbors(uint32_t u, uint32_t v) const;

    /// Clear all edges (keep nodes).
    void clear_edges();

    /// Revision (spec ARC-01): bumped by every call that changes, or hands
    /// out mutable access to, nodes or edges (add/remove/update, clear,
    /// neighbors_mut, for_each_edge_mut, set_entity_map). Equal revisions
    /// of one graph object mean equal content; a copy keeps the revision
    /// it was taken at. Pinned views key their copies on it.
    [[nodiscard]] uint64_t revision() const noexcept { return revision_; }

    /// Clear everything (nodes and edges).
    void clear();

    // -- Mapping to/from EntityId ---------------------------------------------

    /// Optional: store EntityId→node mapping for integration with ECS.
    /// These are stored here for convenience but are not used by graph algorithms.
    void set_entity_map(uint32_t node, EntityId eid);
    [[nodiscard]] EntityId node_entity(uint32_t node) const;

private:
    /// Per-node adjacency list.
    std::vector<std::vector<HalfEdge>> adj_;

    /// Total number of directed half-edges.
    std::size_t edge_count_ = 0;

    /// See revision().
    uint64_t revision_ = 0;

    /// Optional node→entity ID mapping (sized to num_nodes or empty).
    std::vector<EntityId> entity_map_;

    /// Scratch for common_neighbors: generation-stamped membership array
    /// (lazy-sized to num_nodes). Mutable so the intersection keeps its
    /// const API; Graph is documented as not thread-safe, so the
    /// unsynchronized reuse is fine. Copies/moves behave as plain data.
    mutable std::vector<uint32_t> cn_stamp_;
    mutable uint32_t              cn_stamp_seq_ = 0;

    /// Find a half-edge from u to v (returns iterator into adj_[u]).
    [[nodiscard]] auto find_edge(uint32_t u, uint32_t v)
        -> std::vector<HalfEdge>::iterator;
    [[nodiscard]] auto find_edge(uint32_t u, uint32_t v) const
        -> std::vector<HalfEdge>::const_iterator;
};

} // namespace apeiron::core
