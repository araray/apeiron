// include/apeiron/viz/SnapshotQuery.hpp
// ============================================================================
// Apeiron — Snapshot → CQL bridge (viz spec §4.6, phase 8d)
// ============================================================================
//
// The command bar runs CQL against the LOADED SNAPSHOT, not the live engine
// (the visualizer never links ArenaSession). This header rebuilds the
// query layer's inputs from a frozen core::GraphSnapshot:
//
//   - graph_from_snapshot(): a core::Graph with one node per snapshot
//     node (snapshot node i ↔ graph node i — the snapshot ids are the
//     contiguous graph node ids) and every edge whose endpoints survive the
//     corrupt-id convention (endpoint ≥ nodes.size() → skip, exactly
//     like GraphRenderer and main_viz's layout seeding).
//   - communities_from_snapshot(): the parallel community array the
//     executor's WHERE community / SELECT community paths read.
//   - run_snapshot_query(): a one-shot query::Executor over a local
//     graph + communities (both outlive the run), with the snapshot's
//     text served through ctx.get_text (label, or the snippet when the
//     label is empty — the §4.1.1 label rule). Nothing is special-cased:
//     the whole statement goes through the real parse+execute, so success
//     results and the executor's own honest refusals (no HNSW, no
//     mutation hooks, no session hook) all come back as QueryResult.
//
// Header-only and ImGui-free; it links in the GUI-less suite because
// apeiron_core (graph + query layers) is always linked.
//
// ============================================================================

#pragma once

#include "apeiron/core/Graph.hpp"
#include "apeiron/core/GraphSnapshot.hpp"
#include "apeiron/query/Executor.hpp"

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace apeiron::viz {

/// The snapshot's graph as a core::Graph: nodes 0..n-1 plus every edge
/// with valid endpoints (weight/length/conductivity carried over, the
/// type byte cast to core::EdgeType). Corrupt endpoint ids are skipped,
/// never fatal — the GraphRenderer convention.
[[nodiscard]] inline core::Graph graph_from_snapshot(
    const core::GraphSnapshot& snap) {
    core::Graph graph(static_cast<uint32_t>(snap.nodes.size()));
    for (const auto& edge : snap.edges) {
        if (edge.source >= snap.nodes.size() ||
            edge.target >= snap.nodes.size()) {
            continue;  // corrupt snapshot: skip rather than crash
        }
        graph.add_edge(edge.source, edge.target, edge.weight, edge.length,
                      static_cast<core::EdgeType>(edge.type),
                      edge.conductivity);
    }
    return graph;
}

/// Community labels as the executor expects them: one entry per node,
/// parallel to snap.nodes.
[[nodiscard]] inline std::vector<uint32_t> communities_from_snapshot(
    const core::GraphSnapshot& snap) {
    std::vector<uint32_t> communities;
    communities.reserve(snap.nodes.size());
    for (const auto& node : snap.nodes) {
        communities.push_back(node.community);
    }
    return communities;
}

/// Run one CQL statement against the snapshot through the REAL executor
/// (parse + execute, no command special-casing — the executor's own
/// messages are the output). The graph and communities are locals here and
/// outlive the executor run; every optional context hook stays unset, so
/// statements needing live wiring come back as honest refusals.
[[nodiscard]] inline query::QueryResult run_snapshot_query(
    const core::GraphSnapshot& snap, std::string_view cql) {
    core::Graph graph = graph_from_snapshot(snap);
    std::vector<uint32_t> communities = communities_from_snapshot(snap);

    query::ExecutorContext ctx;  // all optional hooks unset
    ctx.graph = &graph;
    ctx.communities = &communities;
    ctx.embed_dim = snap.embed_dim;
    ctx.get_text = [&snap](uint32_t node_id) -> std::string {
        if (node_id >= snap.nodes.size()) return {};
        const auto& node = snap.nodes[node_id];
        return node.label.empty() ? node.snippet : node.label;
    };

    query::Executor exec(ctx);
    return exec.run(cql);
}

} // namespace apeiron::viz
