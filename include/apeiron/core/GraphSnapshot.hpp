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

#include <cstdint>
#include <expected>
#include <filesystem>
#include <string>
#include <vector>

namespace apeiron {

class ArenaSession;

namespace core {

/// Serializable snapshot of graph state for visualization.
/// Designed for efficient serialization with MessagePack.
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

    // --- Serialization ---
    void write_msgpack(const std::filesystem::path& path) const;
    [[nodiscard]] static std::expected<GraphSnapshot, std::string>
        read_msgpack(const std::filesystem::path& path);

    void write_json(const std::filesystem::path& path) const;
    [[nodiscard]] static std::expected<GraphSnapshot, std::string>
        read_json(const std::filesystem::path& path);

    // --- Construction from live state ---
    // Spec names this from_context(const DataContext&); the engine's live
    // context today is ArenaSession, so the factory reads the session
    // (graph, communities, sheaf scores, layout state) read-only.
    [[nodiscard]] static GraphSnapshot from_session(
        const ArenaSession& session,
        bool include_persistence = false,
        bool include_mapper      = false,
        bool include_layout      = true);
};

} // namespace apeiron::core

} // namespace apeiron
