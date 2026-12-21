// include/apeiron/core/EdgeStore.hpp
// ============================================================================
// Apeiron — EdgeStore (Persisted Graph Edges, T2-01)
// ============================================================================
//
// Append-only storage for graph edges, carved from the TAIL of the arena's
// graph region:
//
//   [graph region: HNSW header | node entries | upper pool | ... unused]
//   [edge store:  Record array, growing upward from edge_store_offset]
//
//   edge_store_offset = graph_offset + graph_size - edge_store_capacity
//
// The reservation is made when a fresh arena is created (HyperArena's create
// path calls carve()) and — for pre-T2-01 "legacy" arenas — lazily on the
// first save (EdgeStore::save_graph), which doubles as the one-time
// migration. All-zero edge fields in the superblock mean "no store"; in that
// state the heap Graph is rebuilt from HNSW k-NN exactly as before, and
// once a store holds records, opens LOAD from it instead of rebuilding.
//
// Superblock fields owned by this store:
//   edge_store_offset    file-absolute start of the store (0 = absent)
//   edge_store_capacity  reserved bytes (>= 1 MiB, 25% of graph_size)
//   edge_store_used      bytes consumed (== edge_count * 24)
//   edge_count           number of persisted records (logical relations)
//   edge_record_size     24 while a store exists (0 when absent)
//
// Records carry raw (src, dst) graph-node ids — there is no per-node index
// on disk; the in-memory Graph IS the index.
//
// One record per logical relation (spec v1.1 GRA-01: "store a single
// logical symmetric relation and two traversal arcs"): when both arcs of a
// pair carry the same type, weight, length and conductivity, one record
// with src < dst and bit 7 of its type byte set (kSymmetricBit) stands for
// both, and loading restores the two arcs. Any other relation is a
// directed record. Builds before this encoding validate the type byte and
// report such a store invalid instead of reading half the arcs. HNSW growth is capped below
// edge_store_offset (see HNSWIndex::graph_region_ceiling()).
//
// Thread safety: NOT thread-safe. External synchronization required, like
// every other arena-bound subsystem.
//
// ============================================================================

#pragma once

#include "apeiron/core/Graph.hpp"
#include "apeiron/core/HyperArena.hpp"
#include "apeiron/core/Superblock.hpp"
#include "apeiron/core/Types.hpp"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string>

namespace apeiron::core {

/// Append-only edge record array at the tail of the graph region.
class EdgeStore {
public:
    /// On-disk edge record — exactly 24 bytes.
    struct Record {
        uint32_t src;           ///< Source graph-node id
        uint32_t dst;           ///< Target graph-node id
        float    weight;         ///< Semantic weight (e.g., similarity score)
        float    conductivity;   ///< Physarum tube conductivity D_ij
        float    length;         ///< Semantic length (e.g., 1/(1+similarity))
        EdgeType type;           ///< Edge classification
        uint8_t  _pad[3];      ///< Reserved — must be zero
    };

    static_assert(sizeof(Record) == 24, "EdgeStore record must be 24 bytes");
    static_assert(offsetof(Record, weight) == 8,
                  "EdgeStore record weight must live at byte offset 8");
    static_assert(offsetof(Record, type) == 20,
                  "EdgeStore record type must live at byte offset 20");

    /// Bytes per record (mirrors superblock.edge_record_size).
    static constexpr std::size_t kRecordSize = sizeof(Record);

    /// Bit of Record::type marking a symmetric record (GRA-01).
    static constexpr uint8_t kSymmetricBit = 0x80;

    /// The relation type of a record, without the symmetric bit.
    [[nodiscard]] static EdgeType record_type(const Record& r) noexcept {
        return static_cast<EdgeType>(static_cast<uint8_t>(r.type) &
                                     static_cast<uint8_t>(~kSymmetricBit));
    }

    /// True when the record stands for both arcs of its pair.
    [[nodiscard]] static bool record_symmetric(const Record& r) noexcept {
        return (static_cast<uint8_t>(r.type) & kSymmetricBit) != 0;
    }

    /// Minimum reservation carved for the store (the floor of the formula).
    static constexpr std::size_t kMinCapacityBytes = 1024 * 1024;

    /// Minimum space that must remain for HNSW below the store: one page,
    /// enough for the HNSW header plus a first node entry.
    static constexpr std::size_t kCarveFloorBytes = 4096;

    // -- Result types ---------------------------------------------------------

    /// Outcome of EdgeStore::save_graph().
    struct SaveResult {
        bool        ok = false;        ///< All edges persisted (or none needed)
        uint64_t    stored = 0;       ///< Records written (deduplicated; one per symmetric pair)
        uint64_t    arcs = 0;         ///< Traversal arcs the records stand for
        uint64_t    duplicates = 0;    ///< Same-(src,dst,type) half-edges dropped
        std::string error;             ///< Human-readable failure reason
    };

    /// What the superblock says about the persisted store (counters and
    /// flags only; no record bytes are read). See kSbFlagEdgeStoreCommitted.
    enum class State : uint8_t {
        Absent,          ///< No store carved (legacy arena)
        Unsaved,         ///< Carved, zero records, never committed (legacy-ambiguous)
        CommittedEmpty,  ///< Zero records, committed: zero arcs by declaration
        Populated,       ///< One or more records (verify before use)
        Invalid,         ///< Counters, record size or bounds are inconsistent
    };

    /// Outcome of EdgeStore::verify(): every record checked before a graph
    /// built from them is made visible (spec v1.1 Part 05, "verify the
    /// whole store before making a partially loaded graph visible").
    struct Verification {
        bool        ok = true;
        uint64_t    bad_records = 0;   ///< Records failing any check (0 when the store as a whole fails: its digest)
        uint64_t    first_bad = 0;     ///< Index of the first failing record
        std::string reason;            ///< Why the first failing record failed
    };

    /// Outcome of EdgeStore::load_into().
    struct LoadResult {
        uint64_t applied = 0;     ///< Records that inserted/updated edges
        uint64_t duplicates = 0;   ///< Records skipped: exact (src,dst,type) dup
        uint64_t skipped = 0;      ///< Records skipped: node id out of range
    };

    // -- Superblock-level operations (no arena binding needed) ---------------

    /// Classify the store from the superblock alone.
    [[nodiscard]] static State classify(const Superblock& sb) noexcept;

    /// Short human-readable name of a State ("absent", "unsaved", ...).
    [[nodiscard]] static const char* state_name(State s) noexcept;

    /// True when the superblock describes a present edge store.
    /// All-zero fields (the legacy state) mean "absent".
    [[nodiscard]] static bool present(const Superblock& sb) noexcept {
        return sb.edge_store_offset != 0 && sb.edge_store_capacity != 0;
    }

    /// Capacity carved for a fresh store: max(1 MiB, 25% of the graph
    /// region), rounded up to cache-line alignment.
    [[nodiscard]] static std::size_t
    default_capacity(std::size_t graph_size) noexcept {
        const std::size_t quarter = graph_size / 4;
        return align_up(quarter > kMinCapacityBytes ? quarter
                                                   : kMinCapacityBytes,
                      kCacheLineSize);
    }

    /// Carve the store reservation into the superblock's edge fields.
    /// Refuses (returns false, touching nothing) when the reservation does
    /// not fit inside the graph region below the live HNSW data — the
    /// arena keeps its legacy all-zero state. On success sets offset,
    /// capacity, used=0, count=0 and edge_record_size=24.
    static bool carve(Superblock& sb) noexcept;

    // -- Arena-bound operations ----------------------------------------------

    /// File-absolute pointer to the first byte of the store region
    /// (nullptr when no store is present).
    [[nodiscard]] static std::byte* region_base(HyperArena& arena) noexcept;

    /// Bind to the edge store of an arena.
    /// @returns The bound store, or std::nullopt when no store is present
    ///          or the persisted edge_record_size is not kRecordSize.
    [[nodiscard]] static std::optional<EdgeStore>
    attach(HyperArena& arena) noexcept;

    /// Persist every edge of `graph` into the arena's store, replacing its
    /// previous contents. Doubles as the legacy migration: an absent store
    /// is carved first (carve() may refuse — reported via SaveResult).
    ///
    /// Dedup: the edge list is deduplicated by exact (src, dst, type).
    /// A pair whose two arcs agree in type, weight, length and
    /// conductivity is written as one symmetric record.
    /// Overflow: when the deduplicated edges do not fit the reservation,
    /// NOTHING is written and the previous store stays fully intact.
    /// Publication (review 6ae6cee, finding 2.4): the new records are
    /// written beside the live image (before it when they fit there, else
    /// after it), made durable, and only then do the superblock's image
    /// offset, counters and digest name them, so an interrupted save leaves
    /// the previous image whole and a reader sees one image or the other.
    /// When the store has no room for a second image, the save runs in
    /// place under a write journal (its own, or the operation's that is
    /// already open), which a crash leaves for the next writable open to
    /// roll back.
    [[nodiscard]] static SaveResult
    save_graph(HyperArena& arena, const Graph& graph);

    /// The digest of an image: the first 8 bytes of the SHA-256 of its
    /// record count and records (never 0).
    [[nodiscard]] static uint64_t image_digest(std::span<const Record> records) noexcept;

    /// Test seam: called with the index of each record a save has written.
    /// A test sets it to simulate a crash inside the record loop.
    static void (*crash_hook)(uint64_t written);

    // -- Bounded record operations (on a bound store) ----------------------

    /// Append one record. Fails cleanly (false, no state change) when the
    /// store is full or the arena was opened read-only.
    bool append(const Record& rec) noexcept;

    /// Drop all records (used = count = 0). No-op on read-only arenas.
    void clear() noexcept;

    /// Read-only view of the persisted records.
    [[nodiscard]] std::span<const Record> records() const noexcept;

    /// Number of persisted records.
    [[nodiscard]] uint64_t count() const noexcept;

    /// Maximum number of records the reservation can hold.
    [[nodiscard]] uint64_t capacity_records() const noexcept;

    /// True when one more append would not fit.
    [[nodiscard]] bool full() const noexcept;

    /// Apply every persisted record into `graph`: a directed record adds
    /// its half-edge (one-sided links stay one-sided), a symmetric record
    /// adds both; exact (src,dst,type) duplicates collapse via the Graph
    /// guard. `applied` counts records that added at least one arc.
    /// Records whose node ids are out of range for `graph` are skipped
    /// and counted.
    [[nodiscard]] LoadResult load_into(Graph& graph) const;

    /// Check the image against its committed digest (when the file has one:
    /// a mismatch is a save that never finished or bytes changed since),
    /// then every record against a graph of `num_nodes` nodes: endpoints
    /// in range, finite weight / length / conductivity, a known EdgeType,
    /// zero reserved bytes, and a symmetric record with src < dst.
    /// load_into() stays tolerant (it skips bad records); a session must
    /// call this first and withhold the view when it fails.
    [[nodiscard]] Verification verify(uint32_t num_nodes) const;

private:
    EdgeStore() = default;

    HyperArena* arena_ = nullptr;  ///< Owning arena (counter bookkeeping)
    std::byte*  base_   = nullptr;  ///< First byte of the store region
};

} // namespace apeiron::core
