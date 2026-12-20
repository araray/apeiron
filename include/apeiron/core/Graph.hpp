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
#include <map>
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

/// Which relation of a directed pair the analytic view sees (spec v1.1
/// GRA-01 and "Typed composition"): relations of different types on one
/// pair coexist, and the highest precedence is visible. Curated links
/// outrank declared input relations, which outrank solver-reinforced,
/// geometric and proposed ones: Manual 4, Original 3, Physarum 2, HNSW 1,
/// Hallucinated 0.
[[nodiscard]] constexpr int relation_precedence(EdgeType t) noexcept {
    switch (t) {
        case EdgeType::Manual:       return 4;
        case EdgeType::Original:     return 3;
        case EdgeType::Physarum:     return 2;
        case EdgeType::HNSW:         return 1;
        case EdgeType::Hallucinated: return 0;
    }
    return 0;
}

/// Stable relation key (spec v1.1 GRA-01): 64-bit FNV-1a over a versioned
/// tuple of scope, endpoints, relation type and direction. A symmetric
/// relation canonicalizes its endpoints (smaller first), so both arcs get
/// one key; a directed relation keeps its order. The scope says whether
/// the endpoints are entity ids (stable across rebuilds) or graph node
/// ids. The same inputs give the same key in every build.
[[nodiscard]] uint64_t relation_key(uint64_t a, uint64_t b, EdgeType type, bool symmetric,
                                    bool entity_scope) noexcept;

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

    /// Most nodes a graph holds. Each costs an adjacency list, so 2^32 - 1
    /// ran for minutes before running out of memory (spec T17).
    static constexpr uint32_t kMaxNodes = uint32_t{1} << 28;

    /// Construct a graph with the given number of nodes (no edges).
    /// @throws std::length_error above kMaxNodes.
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
    /// @throws std::length_error when the graph holds kMaxNodes already.
    uint32_t add_node();

    /// Ensure the graph has at least `n` nodes (expands if needed).
    /// @throws std::length_error above kMaxNodes.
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
    /// Relations of different types on one pair coexist (spec v1.1
    /// GRA-01): the one with the highest relation_precedence() is the
    /// visible half-edge, and the others are kept as suppressed relations
    /// (see suppressed()). A repeat of a (u, v, type) relation already
    /// present, visible or suppressed, changes nothing: a repeated
    /// observation never overwrites a relation.
    /// @returns true when a relation was added (visible or suppressed),
    ///          false when it was a repeat.
    bool add_directed_edge(uint32_t u, uint32_t v,
                           float weight = 1.0f,
                           float length = 1.0f,
                           EdgeType type = EdgeType::Original,
                           float conductivity = 1.0f);

    /// Check if a directed edge from u to v exists.
    [[nodiscard]] bool has_edge(uint32_t u, uint32_t v) const;

    /// Remove the visible directed relation from u to v, if any. When the
    /// pair holds suppressed relations, the one with the highest precedence
    /// becomes visible, so a loop until false removes every relation.
    /// Returns true if a relation was removed.
    bool remove_directed_edge(uint32_t u, uint32_t v);

    /// Remove the (u, v, type) relation, visible or suppressed; a removed
    /// visible relation is replaced as in remove_directed_edge().
    /// Returns true if it was present.
    bool remove_relation(uint32_t u, uint32_t v, EdgeType type);

    /// The relations on the directed pair (u, v) that the visible half-edge
    /// suppresses, in no particular order; empty when there are none.
    [[nodiscard]] std::span<const HalfEdge> suppressed(uint32_t u, uint32_t v) const;

    /// Number of suppressed relations in the whole graph (not counted by
    /// num_edges(), which counts visible half-edges).
    [[nodiscard]] std::size_t num_suppressed() const noexcept { return suppressed_count_; }

    /// Visit every suppressed relation as (source, half_edge), in
    /// (source, target) order.
    void for_each_suppressed(
        const std::function<void(uint32_t src, const HalfEdge& e)>& fn) const;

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
    /// @throws std::out_of_range for a node past num_nodes() (node + 1
    /// wrapped to 0 for 2^32 - 1 and the write landed past the map).
    void set_entity_map(uint32_t node, EntityId eid);
    [[nodiscard]] EntityId node_entity(uint32_t node) const;

private:
    /// Per-node adjacency list.
    std::vector<std::vector<HalfEdge>> adj_;

    /// Total number of directed half-edges.
    std::size_t edge_count_ = 0;

    /// Suppressed relations per directed pair, keyed (u << 32) | v. A pair
    /// has an entry only while it also has a visible half-edge.
    std::map<uint64_t, std::vector<HalfEdge>> suppressed_;
    std::size_t suppressed_count_ = 0;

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
