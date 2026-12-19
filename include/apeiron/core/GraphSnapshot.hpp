// include/apeiron/core/GraphSnapshot.hpp
// ============================================================================
// Apeiron — GraphSnapshot (Viz Interchange Format)
// ============================================================================
//
// Tier-3 (Apeiron-Viz spec §2.2): a frozen, serializable, self-contained
// representation of the complete visualization state. The visualizer never
// links the engine — it consumes snapshots written by the engine side
// (file-based first, IPC deltas later).
//
// Formats (spec §2.2.3/§2.2.4):
//   - MessagePack (primary): `.aprn-snap`
//   - JSON (debug/interop):  `.aprn-snap.json`
//
// Name note: this is apeiron::core::GraphSnapshot, the viz interchange
// struct. The unrelated apeiron::systems::GraphSnapshot
// (PluginManager.hpp) is the plugin-ABI CSR view — different namespace,
// different purpose, both stay.
//
// ============================================================================
#pragma once

#include <cstddef>
#include <cstdint>
#include <expected>
#include <filesystem>
#include <span>
#include <string>
#include <vector>

namespace apeiron {

class ArenaSession;

namespace systems {
struct MapperResult;
struct PersistenceReport;
}

namespace core {

/// Serializable snapshot of graph state for visualization.
/// Designed for efficient serialization with MessagePack.
/// Where the bytes of a MessagePack snapshot image go (spec: "Profile
/// geometry, embeddings, text and history bytes before reducing snapshot
/// detail"). Counted by the writer itself as it packs, so the parts sum to
/// `total`, the image size, exactly. Map keys inside node and edge records
/// count as `keys`; every other key counts with the part it introduces.
struct SnapshotByteProfile {
    uint64_t total = 0;
    uint64_t geometry = 0;     ///< Node positions (pos_x, pos_y)
    uint64_t embeddings = 0;   ///< Node embedding arrays
    uint64_t text = 0;         ///< Labels, snippets and the arena path
    uint64_t history = 0;      ///< Event log image, stream id and history range
    uint64_t node_fields = 0;  ///< Ids, communities, sheaf scores, degrees, record headers
    uint64_t edges = 0;        ///< Edge records (values and headers)
    uint64_t analysis = 0;     ///< Barcodes, sheaf diagnostics, Mapper skeleton
    uint64_t keys = 0;         ///< Field names repeated in every node and edge record
    uint64_t header = 0;       ///< Version, sizes, section names, provenance
};

struct GraphSnapshot {
    // --- Header ---
    uint32_t version          = 1;        ///< Snapshot format version
    std::string arena_path;               ///< Source arena path (informational)
    uint32_t embed_dim        = 0;        ///< Embedding dimension
    uint64_t timestamp        = 0;        ///< Unix epoch seconds when snapshot was taken

    // --- Node data ---
    struct Node {
        uint32_t    id;                   ///< Graph node ID
        uint32_t    community;            ///< Community/cluster assignment
        float       sheaf_score;          ///< Sheaf consistency score
        float       pos_x;               ///< Pre-computed layout X
        float       pos_y;               ///< Pre-computed layout Y
        uint32_t    degree;               ///< Degree in the graph
        std::string label;                ///< Human-readable label
        std::string snippet;              ///< Content preview (truncated)
        // Phase 9c (§4.2 embedding heatmap): the node's embedding
        // vector, embed_dim floats. EMPTY = absent (old files, sessions
        // and IPC snapshots without vectors); the inspector renders a
        // heatmap strip only when non-empty. Serialized as the optional
        // "embedding" float array in BOTH formats (the file formats share
        // key names) — readers skip unknown keys, so the field rides the
        // existing version 1.
        std::vector<float> embedding{};
    };
    std::vector<Node> nodes;

    // --- Edge data ---
    struct Edge {
        uint32_t source;
        uint32_t target;
        float    weight;                  ///< Semantic weight
        float    conductivity;            ///< Physarum conductivity
        float    length;                  ///< Semantic length
        uint8_t  type;                    ///< EdgeType enum value
    };
    std::vector<Edge> edges;

    // --- Persistence barcodes (optional) ---
    //
    // A bar that never dies has death = +infinity. MessagePack carries it
    // exactly; JSON writes it as null, and the reader reads a null death
    // (only there) as +infinity.
    struct PersistenceBar {
        uint8_t dimension;
        float   birth;
        float   death;
    };
    std::vector<PersistenceBar> persistence_bars;

    // --- Sheaf diagnostics (optional) ---
    struct SheafEdge {
        uint32_t source;
        uint32_t target;
        float    delta;                   ///< Coboundary norm
    };
    std::vector<SheafEdge> worst_sheaf_edges;

    // --- Mapper skeleton (optional) ---
    struct MapperNode {
        uint32_t id;
        uint32_t interval_index;
        float    interval_center;
        std::vector<uint32_t> members;
    };
    std::vector<MapperNode> mapper_nodes;
    std::vector<Edge> mapper_edges;       ///< Reeb graph edges

    // --- Event history (wave 13, viz spec §5.5) ---
    //
    // The serialized EventLog image (the §5.5 fixed layout, written by
    // EventLog::write_recent_to): the most recent events of the source
    // session, so a viz attaching after the fact — connect snapshot,
    // heartbeat answer or frozen file alike — finds its replay timeline
    // populated from the first frame. EMPTY = no history (an old file,
    // a session that recorded nothing). Serialized as the optional
    // "event_log" member in BOTH formats: a BIN blob on the wire, a
    // per-event map array in the readable JSON form; readers keep the
    // field empty when the member is absent.
    std::vector<std::byte> event_log_image;

    // --- Origin and history range (spec v1.1 UX-03/UX-04, wave 32) ---
    //
    // stream_id names the engine run a live frame came from (a new run is
    // a new stream; 0 = a file written offline or an older engine). The
    // history range says which events event_log_image holds: sequences
    // [history_first_seq, history_last_seq], with the state reflecting
    // every event through history_last_seq. history_truncated marks that
    // earlier events exist and are not in the image. history_known is
    // false for files and frames without these fields: their empty or
    // short event list says nothing about what happened before capture.
    // Serialized as the optional "stream_id" and "history" members.
    uint64_t stream_id = 0;
    bool     history_known = false;
    uint64_t history_first_seq = 0;
    uint64_t history_last_seq = 0;
    bool     history_truncated = false;

    // GRA-04: an edge here is one relation per (pair, type); the assertions
    // behind it are collapsed. When known, `assertions_active` counts the
    // active assertions on the exported relations and `assertions_collapsed`
    // how many the export folded away (active − distinct asserted
    // relations), so a reader sees the reduction. Serialized as the
    // optional "assertions" member; absent = unknown (older writer).
    bool     assertions_known = false;
    uint64_t assertions_active = 0;
    uint64_t assertions_collapsed = 0;

    // Wave 98: where persistence_bars and the Mapper skeleton came from.
    // `known` is set when the snapshot carries a computed result (then an
    // empty array means "computed, none found"); unset, the arrays are
    // empty because nothing was exported. `statement` is the statement as
    // run, `rows` the rows it covered (HOMOLOGY: its sample, the first
    // `rows` nodes) and `radius` the persistence radius it asked for (a
    // negative value = the full range; bars alive at a finite radius are
    // infinite). Serialized as the optional "persistence" and "mapper"
    // members.
    struct ResultSource {
        bool        known = false;
        std::string statement;
        uint32_t    rows = 0;
    };
    ResultSource persistence_source;
    float        persistence_radius = -1.0f;
    ResultSource mapper_source;

    /// Computed results to carry (EXPORT SNAPSHOT hands the executor's
    /// latest ones over); a null pointer exports nothing for that part.
    /// The persistence report must be complete (from_session throws
    /// std::invalid_argument otherwise).
    struct Results {
        const systems::PersistenceReport* persistence = nullptr;
        ResultSource persistence_source;
        float persistence_radius = -1.0f;
        const systems::MapperResult* mapper = nullptr;
        ResultSource mapper_source;
        /// An earlier snapshot whose coordinates to keep (adopt_layout),
        /// so two exports compared side by side share positions; null =
        /// a fresh layout. Used only when the layout is included.
        const GraphSnapshot* layout_reference = nullptr;
    };

    // --- Serialization ---
    //
    // Map-based encodings with string keys, one nested map per node/edge/bar
    // (spec §2.2.3: schema evolution): readers skip unknown keys and keep
    // defaults for absent optional fields; only "version" is required and it
    // must be 1.
    //
    // Failure policy: the writers throw std::runtime_error on IO failure (the
    // MemoryMap precedent for void-returning IO); the readers never throw —
    // a truncated, corrupt or wrongly-versioned file comes back as an
    // error string. The JSON text format cannot carry non-finite floats
    // (util::json_number writes them as null and the reader rejects a
    // null in a float field); the MessagePack path round-trips floats
    // bit-exactly.
    void write_msgpack(const std::filesystem::path& path) const;
    [[nodiscard]] static std::expected<GraphSnapshot, std::string>
        read_msgpack(const std::filesystem::path& path);

    void write_json(const std::filesystem::path& path) const;
    [[nodiscard]] static std::expected<GraphSnapshot, std::string>
        read_json(const std::filesystem::path& path);

    // --- In-memory MessagePack (phase 9c: IPC FullSnapshot payload) ---
    //
    // The wire form of the file format: write_msgpack_bytes appends the
    // same map image the file writer produces to a byte buffer (an IPC
    // frame payload), and from_msgpack_bytes parses one complete image
    // from the front of a buffer — trailing bytes beyond the image are
    // rejected, mirroring the file reader's trailing-bytes rule.
    void write_msgpack_bytes(std::vector<std::byte>& out) const;

    /// Keep an earlier snapshot's coordinates (spec: "reuse pinned
    /// coordinates across comparisons"). A node whose id is in `reference`
    /// takes its position exactly. Any other node goes to the centroid of
    /// its neighbours placed so far, in ascending id. A node with none
    /// keeps its own position. Returns how many nodes kept a reference
    /// position.
    uint32_t adopt_layout(const GraphSnapshot& reference);

    /// The byte profile of this snapshot's MessagePack image (the image is
    /// packed and discarded; nothing is written). The export stays lossless:
    /// the profile reports, it reduces nothing.
    [[nodiscard]] SnapshotByteProfile byte_profile() const;
    [[nodiscard]] static std::expected<GraphSnapshot, std::string>
        from_msgpack_bytes(std::span<const std::byte> buffer);

    // --- Construction from live state ---
    // Spec names this from_context(const DataContext&); the engine's live
    // context today is ArenaSession, so the factory reads the session
    // (graph, communities, texts, layout state) read-only.
    //
    // Honest scope:
    //  - sheaf_score is 0 for every node — SheafConsistency runs on demand
    //    by callers, never inside the factory.
    //  - edges carry the graph's own weight, conductivity and length
    //    (wave 20, review gap G5; before, the latter two were 0).
    //  - include_persistence / include_mapper copy the latest HOMOLOGY /
    //    MAPPER result held by the session's own executor context, with
    //    its provenance, when that result is complete and was computed on
    //    the current generation; otherwise the source stays unknown and
    //    the array empty. An executor (which copies the context) passes
    //    its results explicitly through the Results overload.
    //  - arena_path stays empty — the caller/hook stamps the real path.
    //  - label = the node's first text line, snippet = its opening text;
    //    both clipped at kDefaultSnippetMaxLen bytes, UTF-8-boundary safe.
    //  - pos_x/pos_y come from a ForceLayout pass mapped to a 160x100
    //    pixel canvas (0/0 when include_layout is false or the graph is
    //    empty); layout is deterministic (fixed seed).
    //  - event_log_image carries the session log's most recent events
    //    under the kSnapshotEventBudgetBytes window (GraphSnapshot.cpp —
    //    the IPC server rebuilds a snapshot on every Heartbeat answer,
    //    so the history rides as a bounded tail); empty when the
    //    session recorded nothing.
    [[nodiscard]] static GraphSnapshot from_session(
        const ArenaSession& session,
        bool include_persistence = false,
        bool include_mapper      = false,
        bool include_layout      = true);

    /// As above, carrying `results` (persistence bars, the Mapper skeleton
    /// and their provenance) instead of looking them up.
    [[nodiscard]] static GraphSnapshot from_session(
        const ArenaSession& session, const Results& results,
        bool include_layout = true);

    /// Recompute pos_x/pos_y from this snapshot's own nodes and edges
    /// (the same deterministic ForceLayout pass from_session runs). Lets a
    /// caller capture with include_layout = false under its owner lane and
    /// lay the copy out after releasing it (spec ARC-04: release owner
    /// access before expensive layout). Edges with an endpoint outside the
    /// node list are skipped.
    void apply_force_layout();
};

} // namespace apeiron::core

} // namespace apeiron
