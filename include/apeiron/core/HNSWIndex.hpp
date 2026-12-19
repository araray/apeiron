// include/apeiron/core/HNSWIndex.hpp
// ============================================================================
// Apeiron — HNSW Index (Hierarchical Navigable Small World)
// ============================================================================
//
// Implements approximate nearest-neighbor search directly on top of the
// memory-mapped arena. The HNSW graph is stored in the arena's graph
// region so it persists across process restarts.
//
// Design:
//   - Uses compact uint32_t internal node IDs (decoupled from EntityId).
//   - Layer-0 neighbors stored inline in fixed-size node entries.
//   - Upper-layer neighbors stored in a variable-size pool.
//   - All state is in the mmap'd graph region — no heap allocations for
//     the persistent graph structure.
//
// Graph Region Layout:
//   [HNSWHeader: 256 bytes]
//   [Node entries: max_nodes * node_entry_size bytes]
//   [Upper-layer pool: remaining space]
//   [Edge store (T2-01): reservation at the tail, growing downward
//    from the region end — HNSW growth is capped below it]
//
// References:
//   Malkov & Yashunin, "Efficient and robust approximate nearest neighbor
//   search using Hierarchical Navigable Small World graphs", 2018.
//   https://arxiv.org/abs/1603.09320
//
// ============================================================================

#pragma once

#include "apeiron/core/SimdVec.hpp"
#include "apeiron/core/Types.hpp"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <optional>
#include <random>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace apeiron::core {

// Forward declaration
class HyperArena;

// ---- HNSW Configuration ---------------------------------------------------

/// How a node's neighbor list is chosen (spec v1.1 "Repairing HNSW").
///   Simple      — keep the nearest candidates; on overflow replace the
///                 farthest (the legacy policy; every older index).
///   Diversified — the HNSW paper's heuristic: visit candidates by
///                 increasing distance to the node and admit c only when
///                 every admitted s satisfies d(c, s) >= d(c, node). The
///                 same selection is applied to the whole overflowing
///                 reciprocal list, the new candidate included.
/// Persisted in the index header (0 = Simple), so an index keeps the
/// recipe it was built with whatever the configuration says later.
enum class NeighborSelection : uint8_t { Simple = 0, Diversified = 1 };

[[nodiscard]] inline const char* neighbor_selection_name(NeighborSelection s) noexcept
{
    return s == NeighborSelection::Diversified ? "diversified" : "simple";
}

/// Parameters for the HNSW index.
struct HNSWConfig {
    uint16_t    M               = 16;    ///< Max connections per upper layer
    uint16_t    ef_construction = 200;   ///< Build-time beam width
    uint16_t    ef_search       = 50;    ///< Query-time beam width
    uint8_t     max_layers      = 6;     ///< Maximum number of layers
    uint32_t    dim             = 1536;  ///< Embedding dimension
    uint64_t    seed            = 0;     ///< RNG seed (0 = nondeterministic)
    simd::Metric metric         = simd::Metric::Cosine; ///< Distance metric
    NeighborSelection selection = NeighborSelection::Diversified; ///< New indexes only

    /// M0 = 2*M (connections at layer 0). Computed, not configurable directly.
    [[nodiscard]] uint16_t M0() const noexcept { return static_cast<uint16_t>(2 * M); }

    /// Level generation multiplier: 1/ln(M).
    [[nodiscard]] float mL() const noexcept {
        return 1.0f / std::log(static_cast<float>(M));
    }

    /// Why these parameters cannot build an index, or empty. M >= 2 (the
    /// level multiplier divides by ln M), M <= 127 (layer 0 holds 2M links
    /// in a one-byte count), ef_construction >= M, 1 <= max_layers <= 32,
    /// dim > 0.
    [[nodiscard]] std::string error() const
    {
        if (M < 2) return "hnsw M must be at least 2 (got " + std::to_string(M) + ")";
        if (M > 127) {
            return "hnsw M must be at most 127 (layer 0 keeps 2M links in one byte; got " +
                   std::to_string(M) + ")";
        }
        if (ef_construction < M) {
            return "hnsw ef_construction must be at least M (got " +
                   std::to_string(ef_construction) + " < " + std::to_string(M) + ")";
        }
        if (max_layers < 1 || max_layers > 32) {
            return "hnsw max_layers must be between 1 and 32 (got " +
                   std::to_string(max_layers) + ")";
        }
        if (dim == 0) return "hnsw dim must be positive";
        return {};
    }
};

// ---- On-disk structures ---------------------------------------------------

/// Magic bytes for the HNSW header: 'H', 'N', 'S', 'W'
inline constexpr uint32_t kHNSWMagic = 0x57534E48; // "HNSW" in little-endian

/// Sentinel for "no node".
inline constexpr uint32_t kInvalidNode = std::numeric_limits<uint32_t>::max();

/// On-disk header at the start of the graph region (256 bytes).
struct alignas(64) HNSWHeader {
    uint32_t magic;              ///< Must equal kHNSWMagic
    uint32_t max_nodes;          ///< Maximum capacity of the index
    uint32_t node_count;         ///< Current number of indexed nodes
    uint32_t entry_point;        ///< Node ID of the top entry point (kInvalidNode if empty)

    uint8_t  current_max_layer;  ///< Highest layer with any node
    uint8_t  max_layers;         ///< Configured max layers
    uint16_t M;                  ///< Max connections per upper layer
    uint16_t M0;                 ///< Max connections for layer 0 (= 2*M)
    uint16_t ef_construction;    ///< Build-time beam width

    uint16_t ef_search;          ///< Query-time beam width
    uint16_t _pad1;
    uint32_t dim;                ///< Embedding dimension

    uint8_t  metric;             ///< 0=L2, 1=Cosine, 2=IP
    uint8_t  selection;          ///< NeighborSelection (0 = Simple; legacy padding)
    uint8_t  _pad2[2];
    float    mL;                 ///< Level multiplier = 1/ln(M)
    uint32_t upper_pool_used;    ///< Bytes consumed in the upper-layer pool

    // Pad to 256 bytes
    uint8_t  reserved[256 - 48];
};

static_assert(sizeof(HNSWHeader) == 256, "HNSWHeader must be exactly 256 bytes");

/// On-disk per-node metadata (precedes inline layer-0 neighbors).
/// Total entry size = sizeof(HNSWNodeMeta) + M0 * sizeof(uint32_t).
struct HNSWNodeMeta {
    uint64_t entity_id;          ///< The ECS entity this node represents
    uint32_t upper_offset;       ///< Byte offset into upper pool (0 if level==0)
    uint8_t  level;              ///< Highest layer this node is on
    uint8_t  layer0_count;       ///< Current number of layer-0 neighbors
    uint8_t  flags;              ///< kNodeRetired; 0 on every legacy node
    uint8_t  _pad;
};

/// HNSWNodeMeta::flags bit: the node's entity was deleted (spec v1.1
/// T15, RET-03). A retired node stays in the graph as a traversal
/// waypoint — removing it would need neighbour rewiring — but search()
/// never emits it, so a recycled EntityId can never be answered with its
/// previous incarnation's node. The byte was always-zero padding, so
/// legacy indexes read every node as live; older builds ignore the bit.
inline constexpr uint8_t kNodeRetired = 0x01;

static_assert(sizeof(HNSWNodeMeta) == 16, "HNSWNodeMeta must be 16 bytes");

// ---- Search result --------------------------------------------------------

/// A single search result: entity ID + distance to query.
/// Work done by one search (spec RET-01 / T08: report visited work and
/// underfill).
struct SearchStats {
    uint64_t distance_evaluations = 0;  ///< Vector distance computations
    std::size_t final_ef = 0;           ///< Beam width after any widening (0 = exact)
    bool underfilled = false;           ///< Fewer than k results came back
};

struct SearchResult {
    EntityId entity_id;
    float    distance;

    /// Stable order (spec T08): ascending distance, ties by entity id, so
    /// equal distances always rank the same way.
    bool operator<(const SearchResult& rhs) const noexcept {
        return distance < rhs.distance ||
               (distance == rhs.distance && entity_id < rhs.entity_id);
    }
};

// ---- HNSW Index -----------------------------------------------------------

/// The HNSW nearest-neighbor index.
///
/// Operates directly on the memory-mapped graph region of a HyperArena.
/// The index is initialized from an existing graph region or set up fresh
/// in a newly created arena.
///
/// Thread safety:
///   - search() is const and safe to call from any number of threads
///     concurrently: it only reads the shared graph, and each thread
///     draws its search scratch (candidate/result heaps + visited marks)
///     from a thread_local pool — no locking and no cross-thread
///     sharing. Results are identical to a single-threaded search of the
///     same query (the traversal order is data-determined, not
///     schedule-determined).
///   - insert() (and construction of a fresh index) MUTATES the shared
///     graph and must be serialized externally — single-writer. It must
///     not run concurrently with search() on the same index.
///   - The get_vector callback supplied at construction runs on whichever
///     thread calls search()/insert(); it must be safe for concurrent
///     reads if searches are parallelized.
class HNSWIndex {
public:
    /// Attach to or initialize the HNSW index in the given arena.
    ///
    /// @param arena       The arena owning the graph region.
    /// @param config      HNSW parameters (used only for fresh initialization).
    /// @param get_vector  Callback to retrieve the embedding for an entity.
    ///                    Must return a pointer to `dim` contiguous floats.
    ///                    The pointer must remain valid during the call.
    HNSWIndex(
        HyperArena& arena,
        const HNSWConfig& config,
        std::function<const float*(EntityId)> get_vector
    );

    /// Non-copyable, movable.
    HNSWIndex(const HNSWIndex&) = delete;
    HNSWIndex& operator=(const HNSWIndex&) = delete;
    HNSWIndex(HNSWIndex&&) noexcept = default;
    HNSWIndex& operator=(HNSWIndex&&) noexcept = default;

    ~HNSWIndex() = default;

    // -- Insertion -----------------------------------------------------------

    /// Insert an entity into the HNSW index.
    ///
    /// The entity must be allocated (alive) in the arena: search() emits
    /// only live, unretired entities, so a row for an unallocated id is
    /// never returned.
    /// The entity must already have a VectorComponent (the get_vector callback
    /// must return a valid pointer for it).
    ///
    /// @param eid The entity to insert.
    /// @returns The internal node ID, or std::nullopt if the index is
    ///          full or the next entry would cross the graph-region
    ///          ceiling (the edge-store reservation carved at the tail).
    [[nodiscard]] std::optional<uint32_t> insert(EntityId eid);

    // -- Search -------------------------------------------------------------

    /// Find the k nearest neighbors to a query vector.
    ///
    /// Only eligible nodes are emitted (spec v1.1 RET-03): not retired,
    /// entity alive in the arena, one result per entity. Ineligible nodes
    /// still guide the traversal. Eligibility is applied BEFORE the top-k
    /// cut; when the beam yields fewer than k eligible hits the beam is
    /// widened (doubling, up to node_count) so deletions do not underfill
    /// the answer while live nodes remain reachable.
    ///
    /// @param query Pointer to `dim` floats (the query embedding).
    /// @param k     Number of neighbors to return.
    /// @param ef    Search beam width (0 = use default ef_search). A beam of
    ///              node_count() or more — asked for, or reached while
    ///              widening against underfill — answers exhaustively with
    ///              exact_search(): the graph walk alone cannot reach every
    ///              node under IP.
    /// @param stats Optional work report (distance evaluations, final beam,
    ///              underfill).
    /// @returns Up to k results in SearchResult order (distance, then
    ///          entity id), one per entity.
    [[nodiscard]] std::vector<SearchResult> search(
        const float* query, std::size_t k, std::size_t ef = 0,
        SearchStats* stats = nullptr) const;

    /// Exact reference search (spec T08): every eligible node is scored,
    /// one result per entity at its best distance, in SearchResult order.
    /// The ground truth for recall; O(nodes x dim).
    [[nodiscard]] std::vector<SearchResult> exact_search(
        const float* query, std::size_t k, SearchStats* stats = nullptr) const;

    /// Nonnegative analysis length for a kNN edge between `query` and the
    /// hit `other` at search distance `distance` (spec GRA-02): the
    /// distance itself for L2 (squared) and cosine, clamped at 0; under
    /// IP, whose distances are negative dot products, the cosine distance
    /// of the two vectors, recomputed. Edge affinity is 1 / (1 + length).
    [[nodiscard]] float analysis_length(const float* query, EntityId other,
                                        float distance) const;

    // -- Retirement ---------------------------------------------------------

    /// Retire every node that represents `eid` (normally one). Call when
    /// the entity is deleted, before its id can be recycled. Requires a
    /// writable arena; returns the number of nodes newly retired.
    std::size_t retire_entity(EntityId eid);

    /// True when the node carries kNodeRetired.
    [[nodiscard]] bool node_retired(uint32_t node_id) const;

    /// True when search() may emit the node (not retired, entity alive).
    [[nodiscard]] bool node_eligible(uint32_t node_id) const;

    // -- Accessors ----------------------------------------------------------

    /// Number of nodes currently in the index.
    [[nodiscard]] uint32_t node_count() const noexcept;

    /// Maximum capacity (nodes).
    [[nodiscard]] uint32_t max_nodes() const noexcept;

    /// How many more nodes the arena's graph region can hold, without
    /// constructing (or initializing) an index: the existing index's free
    /// node entries, or a fresh index's capacity under `config`. Node
    /// entries only; the upper-layer pool is sized for the same count.
    /// A preflight for ingest (review 7fea3c6 finding 01).
    [[nodiscard]] static uint64_t node_room(const HyperArena& arena, const HNSWConfig& config);

    /// The current highest layer.
    [[nodiscard]] uint8_t current_max_layer() const noexcept;

    /// The configured embedding dimension.
    [[nodiscard]] uint32_t dim() const noexcept;

    /// The configured distance metric.
    [[nodiscard]] simd::Metric metric() const noexcept;

    /// The neighbor selection this index was built with (header byte).
    [[nodiscard]] NeighborSelection selection() const noexcept;

    /// Nodes reachable at layer 0 from the entry point, retired nodes
    /// included (they stay waypoints): a connectivity diagnostic.
    [[nodiscard]] uint32_t reachable_from_entry() const;

    /// A node's neighbor ids at `layer` (empty above its level).
    [[nodiscard]] std::vector<uint32_t> neighbors_of(uint32_t node_id, uint8_t layer) const;

    /// The first structural problem in the link lists, or empty: a count
    /// above its cap (M0 at layer 0, M above), a self link, a repeated
    /// target, a target out of range or a target missing that layer.
    [[nodiscard]] std::string link_problem() const;

    /// What is wrong with a persisted header for a graph region of
    /// `capacity` bytes (the whole region: an index built before the edge
    /// store was carved may extend into it), or empty.
    /// Checks every field that becomes a size, count or offset; a reopen
    /// refuses a header with a problem rather than read past the region.
    [[nodiscard]] static std::string header_problem(const HNSWHeader& header,
                                                    std::size_t capacity);

    /// Get the EntityId for an internal node ID.
    [[nodiscard]] EntityId node_entity(uint32_t node_id) const;

    /// The vector of an entity through the index's accessor (nullptr when
    /// it has none).
    [[nodiscard]] const float* vector_of(EntityId eid) const { return get_vector_(eid); }

    /// Get the entry point node ID (kInvalidNode if empty).
    [[nodiscard]] uint32_t entry_point() const noexcept;

    /// Get the node's max layer.
    [[nodiscard]] uint8_t node_level(uint32_t node_id) const;

    /// Set ef_search parameter for future queries.
    void set_ef_search(uint16_t ef) noexcept;

    /// The configured query-time beam width.
    /// (Read-only accessor; the index exposes no edge-modifying API.)
    [[nodiscard]] uint16_t ef_search() const noexcept {
        return header_->ef_search;
    }

    /// Seed the random number generator (for reproducible testing).
    void seed(uint64_t s) { rng_.seed(s); }

private:
    // -- Internal types -----------------------------------------------------

    /// Internal candidate: node ID + distance.
    struct Candidate {
        uint32_t node_id;
        float    dist;
        bool operator>(const Candidate& rhs) const noexcept { return dist > rhs.dist; }
        bool operator<(const Candidate& rhs) const noexcept { return dist < rhs.dist; }
    };

    // -- Graph region pointers (into mmap) ----------------------------------

    HNSWHeader*   header_     = nullptr;  ///< Start of graph region
    std::byte*    nodes_base_ = nullptr;  ///< Start of node entries
    std::byte*    upper_base_ = nullptr;  ///< Start of upper-layer pool
    HyperArena*   arena_      = nullptr;  ///< Owning arena (graph_used sync)

    std::size_t   node_entry_size_ = 0;   ///< Bytes per node entry (meta + M0 neighbors)

    // -- Vector accessor ----------------------------------------------------

    std::function<const float*(EntityId)> get_vector_;

    // -- RNG ----------------------------------------------------------------

    mutable std::mt19937_64 rng_;

    // -- Node entry accessors -----------------------------------------------

    /// Get pointer to the HNSWNodeMeta for a node.
    [[nodiscard]] HNSWNodeMeta* node_meta(uint32_t node_id);
    [[nodiscard]] const HNSWNodeMeta* node_meta(uint32_t node_id) const;

    /// Get pointer to the layer-0 neighbor array for a node.
    [[nodiscard]] uint32_t* layer0_neighbors(uint32_t node_id);
    [[nodiscard]] const uint32_t* layer0_neighbors(uint32_t node_id) const;

    /// Get neighbor count and pointer for an upper layer.
    /// @returns {count, pointer_to_neighbor_ids}, or {0, nullptr} if not on that layer.
    [[nodiscard]] std::pair<uint8_t, const uint32_t*>
    upper_neighbors(uint32_t node_id, uint8_t layer) const;

    /// Whether a node's upper-layer block lies inside the used upper pool.
    [[nodiscard]] bool upper_block_ok(const HNSWNodeMeta& meta) const noexcept;

    /// Get mutable upper neighbor array.
    [[nodiscard]] std::pair<uint8_t&, uint32_t*>
    upper_neighbors_mut(uint32_t node_id, uint8_t layer);

    /// Allocate upper layer storage for a node being inserted at the given level.
    /// Fails cleanly (std::nullopt) when the block would cross the
    /// graph-region ceiling — the edge-store reservation stays untouched.
    /// @returns Byte offset into the upper pool.
    [[nodiscard]] std::optional<uint32_t> alloc_upper(uint8_t level);

    /// Bytes of the graph region usable by the HNSW index: the full
    /// region minus the edge-store reservation carved at its tail (T2-01).
    /// Read from the superblock live, so a store carved mid-session (legacy
    /// migration) is respected by subsequent inserts.
    [[nodiscard]] std::size_t graph_region_ceiling() const noexcept;

    /// Publish actual graph-region consumption (header + node entries +
    /// upper pool) to the superblock's graph_used field.
    void sync_graph_used() noexcept;

    // -- HNSW algorithms ----------------------------------------------------

    /// Generate a random level for a new node.
    [[nodiscard]] uint8_t random_level();

    /// Compute distance between query vector and a node's vector.
    [[nodiscard]] float compute_distance(const float* query, uint32_t node_id) const;

    /// Search a single layer for nearest neighbors (greedy beam search).
    /// Returns up to `ef` nearest candidates.
    /// Dedupe by entity (best distance), stable-sort, cut to k.
    static void finish_results(std::vector<SearchResult>& results, std::size_t k);

    [[nodiscard]] std::vector<Candidate> search_layer(
        const float* query,
        const std::vector<Candidate>& entry_points,
        std::size_t ef,
        uint8_t layer) const;

    /// Select at most M_max neighbors from candidates sorted by (distance,
    /// node id), under the index's NeighborSelection.
    [[nodiscard]] std::vector<Candidate> select_neighbors(
        const std::vector<Candidate>& candidates, std::size_t M_max) const;

    /// The node's vector, or nullptr when unavailable.
    [[nodiscard]] const float* node_vector(uint32_t node_id) const;

    /// Rewrite a full neighbor list of `src` to admit `dst` (at distance
    /// `d` from src) under the index's selection; returns the new count.
    uint8_t prune_into(uint32_t src, uint32_t* nbrs, uint8_t count, uint8_t capacity,
                       uint32_t dst, float d);

    /// Add a bidirectional link between two nodes at the given layer.
    void connect(uint32_t from, uint32_t to, float dist, uint8_t layer);

    /// Get all neighbors of a node at a given layer.
    [[nodiscard]] std::vector<uint32_t> get_neighbors(uint32_t node_id, uint8_t layer) const;
};

} // namespace apeiron::core
