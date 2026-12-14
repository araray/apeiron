// include/apeiron/viz/SubgraphModel.hpp
// ============================================================================
// Apeiron — Subgraph model: extraction + link prediction (viz spec phase
// 10, items 3+5)
// ============================================================================
//
// The drilldown model behind selection (phase 10): frozen core::GraphSnapshot
// in, smaller frozen GraphSnapshot out — the visualizer never links the
// engine, so "focus this region" is a pure snapshot-to-snapshot
// transform:
//
//   - extract_k_hop(center, depth): the BFS closure around one node,
//     generalized from the §4.1.5 neighborhood_2hop (LensControls.hpp)
//     to any depth. depth 0 is the single node; a depth at or beyond the
//     node count reaches the whole connected component.
//   - extract_induced(selection): the lasso path — the induced
//     subgraph on the selected ids (the Selection.hpp set).
//   - predict_links(sub): Cannistraci-Hebb over the subgraph, with
//     proposals mapped back to node ids.
//
// Extraction contract (both paths share extract_members):
//   - Nodes keep their original ids (a hand-loaded file with
//     id != index stays truthful), carried whole — community, sheaf
//     score, position, degree, label, snippet and embedding all ride
//     along unchanged. degree is the carried whole-graph value, not
//     recomputed on the subgraph (the honest reading of "carried": the
//     inspector still reports the node's real degree).
//   - Kept nodes stay in snapshot order, so the subset's relative
//     order never shuffles.
//   - Edges: every snapshot edge with both endpoints in the kept set,
//     edge order preserved. Snapshot edges speak array indices (the
//     GraphRenderer / InspectorPanel convention), so the kept edges
//     are re-indexed to the output array while node.id fields keep
//     their original values — the output snapshot obeys the same
//     index-vs-id discipline its consumers already assume.
//   - Corrupt edges (an endpoint at or beyond nodes.size()) are a
//     fact of loaded files: skipped whole, never fatal.
//   - Header carried: version, embed_dim, arena_path, timestamp — a
//     subgraph stays attributable to its source.
//   - Honest scope: persistence_bars / worst_sheaf_edges / mapper
//     vectors stay empty (the from_session precedent — they describe
//     whole-graph analyses the app recomputes on demand for a
//     subgraph; copying them would lie about the subset).
//
// predict_links, honestly (verified against src/systems/
// CannistraciHebb.cpp): predict() reads only the graph structure —
// adjacency lists and degrees. The legacy_cn_v1 score (not CH3-L3)
// discounts common neighbors by their external degree on the simple
// projection; it never touches node vectors, so
// Node.embedding (carried through extraction for the inspector heatmap
// and the lens) plays no part in scoring. What the rebuild feeds the
// graph is the subgraph's own edge list — weight/length/type/
// conductivity loaded per the from_session inverse (GraphSnapshot.cpp)
// so a later insert phase reuses the snapshot's metadata; the score
// itself ignores them. predict() never proposes a pair that is already
// an edge, skips self-pairs, and evaluates each unordered pair once
// (source < target). The rebuilt core::Graph numbers nodes 0..n-1 in the
// subgraph's own array order, so proposals are translated back to node
// ids here — the selection currency. The default config is the
// system's (threshold 0.1, exact top 1000 by score then ids, threads
// auto — every worker count gives the same result).
//
// Header-only and ImGui-free (the InspectorPanel precedent); apeiron_core
// (Graph + CannistraciHebbSystem) is always linked, so the GUI-less
// suite exercises everything below.
//
// ============================================================================

#pragma once

#include "apeiron/core/Graph.hpp"
#include "apeiron/core/GraphSnapshot.hpp"
#include "apeiron/systems/CannistraciHebb.hpp"
// The selection set + the id→index resolver (phase 10 items 3+5 share
// the id currency).
#include "apeiron/viz/Selection.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

namespace apeiron::viz {

/// One CH link proposal, in node-id space: the pair the app may insert
/// (or highlight) plus the CH3-L3 score that proposed it.
struct LinkProposal {
    uint32_t source_id;
    uint32_t target_id;
    float    ch_score;  ///< CH3-L3 score (higher = stronger evidence)
};

/// The shared extraction core: the subgraph on exactly the nodes whose
/// `member` flag is set (snapshot order, fields carried whole), plus
/// every edge with both endpoints among them, re-indexed to the output
/// array. An empty membership — corrupt center, empty selection —
/// yields the header-only empty snapshot. `member` must be sized to
/// snap.nodes.size() by the caller (the two public extracts below are
/// the only intended callers).
[[nodiscard]] inline core::GraphSnapshot extract_members(
    const core::GraphSnapshot& snap, const std::vector<uint8_t>& member) {
    constexpr uint32_t kNotKept = std::numeric_limits<uint32_t>::max();

    core::GraphSnapshot out;
    out.version = snap.version;
    out.embed_dim = snap.embed_dim;
    out.arena_path = snap.arena_path;
    out.timestamp = snap.timestamp;

    const auto count = static_cast<uint32_t>(snap.nodes.size());
    std::vector<uint32_t> remap(count, kNotKept);
    out.nodes.reserve(snap.nodes.size());
    for (uint32_t i = 0; i < count; ++i) {
        if (member[i] == 0) continue;
        remap[i] = static_cast<uint32_t>(out.nodes.size());
        out.nodes.push_back(snap.nodes[i]);
    }

    out.edges.reserve(snap.edges.size());
    for (const auto& edge : snap.edges) {
        if (edge.source >= count || edge.target >= count) {
            continue;  // corrupt snapshot: skip rather than crash
        }
        if (remap[edge.source] == kNotKept ||
            remap[edge.target] == kNotKept) {
            continue;  // not induced: an endpoint fell outside the set
        }
        out.edges.push_back(core::GraphSnapshot::Edge{
            remap[edge.source], remap[edge.target], edge.weight,
            edge.conductivity, edge.length, edge.type});
    }
    return out;
}

/// The k-hop closure around `center` (a node ID — the selection
/// currency; it resolves through node_index_of, so id == index
/// snapshots are identity and hand-loaded files behave), as a new
/// snapshot per the extraction contract above. BFS runs over the flat
/// edge list (the neighborhood_2hop pattern, generalized): one pass
/// per level, expanding only nodes at exactly that level, bailing out
/// the moment a level adds nothing (the whole component is reached —
/// which is also why depth values beyond the node count are harmless).
/// An unknown center id (core::kInvalidNode included) resolves to no
/// node → the header-only empty snapshot.
[[nodiscard]] inline core::GraphSnapshot extract_k_hop(
    const core::GraphSnapshot& snap, uint32_t center, uint32_t depth) {
    constexpr uint32_t kUnreached = std::numeric_limits<uint32_t>::max();
    const auto count = static_cast<uint32_t>(snap.nodes.size());

    std::vector<uint8_t> member(count, 0);
    const std::size_t seed = node_index_of(snap, center);
    if (seed < snap.nodes.size()) {
        // Longest possible shortest path in a graph of n nodes is n-1,
        // so a deeper request is the whole component — clamp keeps the
        // level counter small (and the d+1 below overflow-free).
        const uint32_t hops =
            std::min(depth, count > 0 ? count - 1 : 0u);

        std::vector<uint32_t> dist(count, kUnreached);
        dist[seed] = 0;
        for (uint32_t level = 0; level < hops; ++level) {
            const uint32_t next = level + 1;
            bool grew = false;
            for (const auto& edge : snap.edges) {
                if (edge.source >= count || edge.target >= count) {
                    continue;  // corrupt snapshot: skip rather than crash
                }
                if (dist[edge.source] == level &&
                    dist[edge.target] > next) {
                    dist[edge.target] = next;
                    grew = true;
                }
                if (dist[edge.target] == level &&
                    dist[edge.source] > next) {
                    dist[edge.source] = next;
                    grew = true;
                }
            }
            if (!grew) break;  // component exhausted: deeper levels add nothing
        }
        for (uint32_t i = 0; i < count; ++i) {
            if (dist[i] != kUnreached) {
                member[i] = 1;
            }
        }
    }
    return extract_members(snap, member);
}

/// The lasso path: the induced subgraph on the selection — every node
/// whose id is selected (resolved through node_index_of; unknown or
/// foreign ids are a fact of live selection state and are skipped),
/// every edge with both endpoints selected. An empty selection (or one
/// holding no ids this snapshot knows) yields the header-only empty
/// snapshot. Same extraction contract as extract_k_hop.
[[nodiscard]] inline core::GraphSnapshot extract_induced(
    const core::GraphSnapshot& snap, const Selection& selection) {
    const auto count = static_cast<uint32_t>(snap.nodes.size());
    std::vector<uint8_t> member(count, 0);
    for (uint32_t id : selection.ids()) {
        const std::size_t i = node_index_of(snap, id);
        if (i < snap.nodes.size()) {
            member[i] = 1;
        }
    }
    return extract_members(snap, member);
}

/// legacy_cn_v1 link prediction over a subgraph: rebuild the core::Graph from
/// `sub`'s own edge list (the from_session inverse — nodes 0..n-1 in
/// array order, corrupt edges skipped, weight/length/type/conductivity
/// loaded), run CannistraciHebbSystem::predict, and translate the
/// proposals back to node ids. See the file header for the honest
/// account of what predict consumes (structure only — no node vectors)
/// and never proposes (existing edges, self-pairs).
[[nodiscard]] inline std::vector<LinkProposal> predict_links(
    const core::GraphSnapshot& sub,
    const systems::CannistraciHebbConfig& config = {}) {
    const auto count = static_cast<uint32_t>(sub.nodes.size());
    core::Graph graph(count);
    for (const auto& edge : sub.edges) {
        if (edge.source >= count || edge.target >= count) {
            continue;  // corrupt snapshot: skip rather than crash
        }
        graph.add_edge(edge.source, edge.target, edge.weight, edge.length,
                      static_cast<core::EdgeType>(edge.type),
                      edge.conductivity);
    }

    const systems::CannistraciHebbSystem ch(config);
    const systems::CannistraciHebbResult result = ch.predict(graph);

    std::vector<LinkProposal> out;
    out.reserve(result.proposals.size());
    for (const auto& p : result.proposals) {
        if (p.source >= count || p.target >= count) {
            continue;  // cannot happen (graph sized to count): stay safe
        }
        out.push_back({sub.nodes[p.source].id, sub.nodes[p.target].id,
                      p.ch_score});
    }
    return out;
}

} // namespace apeiron::viz
