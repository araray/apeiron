// include/apeiron/viz/SnapshotQuery.hpp
// ============================================================================
// Apeiron — Snapshot → CQL bridge (viz spec §4.6 phase 8d; §4.4 overlay 9b)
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
//   - run_snapshot_query_full(): a one-shot query::Executor over a
//     local graph + communities (both outlive the run), with the
//     snapshot's text served through ctx.get_text (label, or the
//     snippet when the label is empty — the §4.1.1 label rule) and
//     the executor's PhysarumResult out-hook pointed at a local
//     result. Nothing is special-cased: the whole statement goes
//     through the real parse+execute, so success results and the
//     executor's own honest refusals (no HNSW, no mutation hooks, no
//     session hook) all come back as QueryResult. When the statement
//     was a PATHFIND solve, the structured §4.4 overlay is extracted
//     from the out-hook result plus the local graph the solver just
//     mutated (per-half-edge conductivity adaptation, path edge
//     re-typing) — the frozen snapshot itself is never touched.
//   - run_snapshot_query(): thin wrapper over the full run keeping
//     only the text result — the 8d text-only contract, unchanged.
//
// Header-only and ImGui-free; it links in the GUI-less suite because
// apeiron_core (graph + query layers) is always linked.
//
// ============================================================================

#pragma once

#include "apeiron/core/Graph.hpp"
#include "apeiron/core/GraphSnapshot.hpp"
#include "apeiron/query/Executor.hpp"
#include "apeiron/viz/panels.hpp"

#include <cstdint>
#include <optional>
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

/// One snapshot query run: the text result for the command bar plus, when
/// the statement was a successful PATHFIND, the structured §4.4 overlay.
///
/// Overlay presence is pinned to what the executor and the solver
/// actually do, never re-derived from the text result:
///   - PATHFIND is the only statement that fills the PhysarumResult
///     out-hook, and a solve that clears the solver's trivial rejections
///     (empty graph, out-of-range or equal endpoints) always publishes
///     an n-sized pressure field — a non-empty pressure field is the
///     "a solve really ran" signal and the only condition under which
///     the overlay is built.
///   - A solve that finds no route (disconnected pair) still publishes
///     its pressure field, so the overlay is PRESENT with an empty
///     path and path_conductivity 0 — the canvas can still render the
///     pressure field; the empty path is the honest "no route".
///   - A PATHFIND refused before the solve (an out-of-range endpoint
///     in exec_pathfind, or equal endpoints — the solver's trivial
///     rejection) leaves the overlay absent alongside the failed
///     QueryResult, and non-PATHFIND statements never fill the hook.
struct SnapshotRun {
    query::QueryResult qr;
    std::optional<PhysarumOverlay> overlay;
};

/// Run one CQL statement against the snapshot through the REAL executor
/// and capture the structured §4.4 Physarum overlay for PATHFIND
/// solves. Same construction as the 8d bridge — a local graph +
/// communities (both outlive the run), the snapshot's text through
/// ctx.get_text, every live-engine hook unset — plus the executor's
/// PhysarumResult out-hook pointed at a local result that outlives
/// the run. The solve mutates that local graph in place (per-half-edge
/// conductivity adaptation + primary-path edge re-typing), which is
/// why the overlay's conductivities are read out of the same graph
/// right after the run; the frozen snapshot is never touched.
[[nodiscard]] inline SnapshotRun run_snapshot_query_full(
    const core::GraphSnapshot& snap, std::string_view cql) {
    core::Graph graph = graph_from_snapshot(snap);
    std::vector<uint32_t> communities = communities_from_snapshot(snap);

    query::ExecutorContext ctx;  // hooks unset except the seam below
    ctx.graph = &graph;
    ctx.communities = &communities;
    ctx.embed_dim = snap.embed_dim;
    ctx.get_text = [&snap](uint32_t node_id) -> std::string {
        if (node_id >= snap.nodes.size()) return {};
        const auto& node = snap.nodes[node_id];
        return node.label.empty() ? node.snippet : node.label;
    };

    // Stays default-constructed unless exec_pathfind fills it.
    systems::PhysarumResult phys;
    ctx.physarum_out = &phys;

    query::Executor exec(ctx);
    query::QueryResult qr = exec.run(cql);

    SnapshotRun run{.qr = std::move(qr), .overlay = std::nullopt};

    // The filled signal: a real solve always publishes an n-sized
    // pressure field, so an empty one means no PATHFIND ran at all
    // (or the solver's trivial rejection left it untouched).
    if (phys.pressures.empty()) {
        return run;
    }

    PhysarumOverlay overlay;
    overlay.pressures = std::move(phys.pressures);
    overlay.path_conductivity = phys.path_conductivity;

    // The solver speaks rebuilt-graph indices; the overlay contract
    // speaks snapshot node ids (writer-built snapshots have id == index,
    // a hand-loaded file need not). Out-of-range indices cannot occur
    // (the solver only walks the rebuilt graph) but are skipped, never
    // fatal — the corrupt-id convention this bridge already follows.
    overlay.path.reserve(phys.primary_path.size());
    for (const uint32_t idx : phys.primary_path) {
        if (idx >= snap.nodes.size()) continue;
        overlay.path.push_back(snap.nodes[idx].id);
    }

    // Post-solve conductivity per snapshot edge, parallel to snap.edges.
    // The rebuilt graph stores both orientations of every valid edge and
    // at most one half-edge per directed pair, so the live value is
    // the first hit in the snapshot edge's source list — the snapshot's
    // source/target order never matters. Corrupt-endpoint edges never
    // reached the graph (and a hypothetical unmatched valid pair would
    // find no half-edge either), so those entries keep the snapshot's
    // stored conductivity: index alignment with snap.edges survives any
    // corrupt input, and the untouched value marks the gap.
    overlay.edge_conductivity.reserve(snap.edges.size());
    for (const auto& edge : snap.edges) {
        float conductivity = edge.conductivity;
        if (edge.source < snap.nodes.size() &&
            edge.target < snap.nodes.size()) {
            for (const auto& half : graph.neighbors(edge.source)) {
                if (half.target == edge.target) {
                    conductivity = half.conductivity;
                    break;
                }
            }
        }
        overlay.edge_conductivity.push_back(conductivity);
    }

    run.overlay = std::move(overlay);
    return run;
}

/// Run one CQL statement against the snapshot through the REAL executor
/// (parse + execute, no command special-casing — the executor's own
/// messages are the output). Thin wrapper over run_snapshot_query_full()
/// keeping only the text result; the 8d text-only contract is
/// unchanged for existing callers.
[[nodiscard]] inline query::QueryResult run_snapshot_query(
    const core::GraphSnapshot& snap, std::string_view cql) {
    return run_snapshot_query_full(snap, cql).qr;
}

} // namespace apeiron::viz
