// include/apeiron/viz/DrilldownPanel.hpp
// ============================================================================
// Apeiron — DrilldownPanel (viz spec phase 10 item 2: sheaf consistency
// drill-down)
// ============================================================================
//
// The consistency drill-down for the selected node: the §2.1.1 sheaf
// coboundary examined one edge at a time.
//   - header: the node's score with the §4.2 CONSISTENT/FLAGGED badge
//     (InspectorPanel::badge_for) and a live threshold control,
//   - the per-edge coboundary table: every incident edge with a
//     computable coboundary, ranked worst first, one row per edge —
//     "source → target", its δ, and the delta-vs-threshold verdict,
//   - picking a row drills into that edge: the canvas gets a
//     FeatureHighlight (the edge plus both endpoints), the app gets the
//     far endpoint's id through the "go to" out-param (camera
//     centering is the coordinator's wiring), and the two endpoint
//     embeddings render side by side as §4.2 item 4 heatmap strips
//     built on the 9c InspectorPanel inline helpers
//     (embedding_range/embedding_t/heatmap_cells_per_row),
//   - the honest "(no embedding data for this node)" state when the
//     node carries no vector: no score, no badge, no rows that frame —
//     the coboundary is not computable and the panel says so.
//
// Honest computable path (pinned against SheafConsistency.hpp): the
// snapshot carries per-node embedding vectors and nothing else the sheaf
// engine consumes — no metadata JSON blobs (Metadata mode's stalks are
// unreadable from a snapshot) and no restriction maps (RestrictionSpec
// has no snapshot representation) — so the drill-down always runs the
// Embedding sheaf with the identity restriction, which is exactly what
// systems::compute_node_consistency implements ("this entry point takes
// no restriction config"). Consequences pinned below and in tests:
//   - The comparison dimension is the drilled node's OWN vector width,
//     never snap.embed_dim (the §4.2 item 4 rule: a hand-loaded vector
//     can be any width). A neighbor is comparable only when its vector
//     is that same width; anything else is core's missing-vector skip.
//   - The per-node score is core's single-node entry point verbatim:
//     mean δ over the neighbors that carry vectors, divided by the FULL
//     incident-edge count (a vector-less neighbor dilutes the score
//     toward 0), flagged when score > threshold. compute_consistency's
//     node_scores divide by computable edges only, so the two core
//     entry points disagree when neighbors lack vectors; the drill-down
//     follows the single-node contract it is built on.
//   - δ(e) = ‖F(u) − F(v)‖₂ through core::simd::distance_l2 — the
//     same kernel compute_node_consistency calls, so a row's δ is the
//     score's contribution bit-for-bit. Row verdict: δ <= threshold,
//     EdgeCoboundary's own field (compute_consistency parity).
//
// Like the 8d/9a panels, the header stays ImGui-free (the draw
// declaration takes plain floats and the out-param; DrilldownPanel.cpp is
// the only TU that includes <imgui.h> here) so the always-built
// GUI-less suite exercises the model helpers without linking apeiron_viz.
//
// ============================================================================

#pragma once

#include "apeiron/core/GraphSnapshot.hpp"
// core::simd::distance_l2 — the engine's own δ kernel (SheafConsistency
// delegates to it for identity restrictions).
#include "apeiron/core/SimdVec.hpp"
// NodeConsistency / EdgeCoboundary / compute_node_consistency.
#include "apeiron/systems/SheafConsistency.hpp"
// The 9a panel contract: FeatureHighlight (shared, coordinator-owned —
// panels include it, never edit it).
#include "apeiron/viz/panels.hpp"
// The 9c inspector helpers this panel reuses: node_index_of (id→index)
// and the §4.2 item 4 heatmap math.
#include "apeiron/viz/InspectorPanel.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <utility>
#include <vector>

namespace apeiron::viz {

class DrilldownPanel {
public:
    /// "No pick" for the picked row (std-style npos, the PersistencePanel
    /// precedent: never a valid row index).
    static constexpr std::size_t npos =
        std::numeric_limits<std::size_t>::max();

    /// The pure drill-down model for one node (viz spec phase 10 item 2).
    /// `edges` and `endpoint_embeddings` are parallel: [i] is a copy of
    /// the OTHER endpoint's vector for edges[i]. Both are non-empty by
    /// construction (a row exists only when both endpoints carry a
    /// comparable vector), so the picked row's side-by-side heatmaps
    /// always have data. The copies cost O(degree · dim) floats per
    /// call — the panel rebuilds this fresh every frame.
    struct DrilldownData {
        /// The drilled node id, as passed (kInvalidNode and unknown ids
        /// echo through with ok = false).
        uint32_t node = 0;
        /// False when the id resolves to no snapshot node — nothing to
        /// drill; the panel renders "(nothing selected)".
        bool ok = false;
        /// Core's single-node score, with node_id rewritten into id space
        /// (core speaks the snapshot index; the panel's currency is ids).
        systems::NodeConsistency score{};
        /// Every incident edge with a computable coboundary, worst
        /// first (δ descending; ties keep snapshot edge order), oriented
        /// node → other, in node-ID space. A self-loop is one row
        /// (δ = 0 under the identity restriction); parallel edges keep
        /// their own rows.
        std::vector<systems::EdgeCoboundary> edges;
        /// The drilled node's own vector (copy; empty = absent — the
        /// honest no-embedding state).
        std::vector<float> embedding;
        /// [i] = the other endpoint's vector copy, parallel to `edges`.
        std::vector<std::vector<float>> endpoint_embeddings;
    };

    /// Draw the pane. `origin_x/y` + `width/height` are the pane rect
    /// in screen coordinates (the app owns it; the pane is placed there
    /// every frame). `selected` is a graph node id. `go_to_node`, when
    /// non-null, receives the picked row's far-endpoint id — the
    /// camera-centering hook the app wires; it is written on a pick
    /// only and never cleared here (the app resets its own variable
    /// after acting). The threshold control is panel state (threshold_)
    /// and rebuilds the model live.
    void render(const core::GraphSnapshot& snap, uint32_t selected,
               float origin_x, float origin_y, float width, float height,
               uint32_t* go_to_node = nullptr) const;

    /// The canvas highlight for the picked row (empty until a pick; the
    /// picked edge plus both endpoints, node-id space).
    [[nodiscard]] const FeatureHighlight& current_highlight()
        const noexcept {
        return highlight_;
    }

    // -- pure model helpers (inline: exercised by the GUI-less suite) --

    /// The node's incident edges in INDEX space: one (other_index,
    /// weight) entry per matching edge side, a self-loop once, parallel
    /// edges apart — InspectorPanel::neighbors_of's policy before its
    /// id translation. Corrupt edges (an endpoint >= nodes.size()) are
    /// skipped by the snapshot-wide convention; `self` out of range
    /// yields nothing.
    [[nodiscard]] static std::vector<std::pair<uint32_t, float>>
        incident_indices(const core::GraphSnapshot& snap,
                         std::size_t self) {
        std::vector<std::pair<uint32_t, float>> out;
        if (self >= snap.nodes.size()) return out;
        for (const auto& edge : snap.edges) {
            if (edge.source >= snap.nodes.size() ||
                edge.target >= snap.nodes.size()) {
                continue;  // corrupt snapshot: skip rather than crash
            }
            if (edge.source == self && edge.target == self) {
                out.emplace_back(static_cast<uint32_t>(self), edge.weight);
            } else if (edge.source == self) {
                out.emplace_back(edge.target, edge.weight);
            } else if (edge.target == self) {
                out.emplace_back(edge.source, edge.weight);
            }
        }
        return out;
    }

    /// The drill-down model for one node. `threshold` defaults to
    /// SheafConfig's own default (1.0, the renderer's sheaf_threshold).
    /// See the header banner for the pinned semantics: identity
    /// restriction, the node's own vector width, core's single-node
    /// score with its missing-neighbor dilution, and the δ <= threshold
    /// row verdict.
    [[nodiscard]] static DrilldownData build_drilldown(
        const core::GraphSnapshot& snap, uint32_t node,
        float threshold = 1.0f) {
        DrilldownData out;
        out.node = node;
        const std::size_t self = InspectorPanel::node_index_of(snap, node);
        if (self >= snap.nodes.size()) return out;  // unknown id
        out.ok = true;

        const std::vector<float>& own = snap.nodes[self].embedding;
        out.embedding = own;  // copy; empty = the honest no-data state
        const uint32_t d = static_cast<uint32_t>(own.size());

        const std::vector<std::pair<uint32_t, float>> incident =
            incident_indices(snap, self);

        // Core's single-node score through the accessors. A vector
        // counts only when it is `d` wide (the drilled node's own
        // width — a mismatched neighbor is exactly core's missing-vector
        // case). With d == 0 core early-returns score 0 / degree 0;
        // the panel shows the honest no-data line instead of reading
        // those numbers.
        const systems::VectorAccessor get_vector =
            [&snap, d](uint32_t idx) -> const float* {
                return idx < snap.nodes.size() &&
                               snap.nodes[idx].embedding.size() == d
                           ? snap.nodes[idx].embedding.data()
                           : nullptr;
            };
        const systems::NeighborAccessor get_neighbors =
            [&incident](uint32_t) { return incident; };
        out.score = systems::compute_node_consistency(
            static_cast<uint32_t>(self), get_vector, get_neighbors, d,
            threshold);
        // Core spoke the index; the panel speaks node ids.
        out.score.node_id = node;

        // Per-edge rows: only computable edges (both endpoints carry a
        // d-wide vector — core's skip policy), oriented node → other,
        // in node-ID space. The embeddings ride along so the
        // worst-first sort below keeps the arrays aligned.
        std::vector<std::pair<systems::EdgeCoboundary,
            std::vector<float>>>
            rows;
        rows.reserve(incident.size());
        for (const auto& [other, _weight] : incident) {
            const std::vector<float>& vec = snap.nodes[other].embedding;
            if (d == 0 || vec.size() != d) continue;  // not computable
            const float delta = core::simd::distance_l2(
                own.data(), vec.data(), static_cast<std::size_t>(d));
            rows.emplace_back(
                systems::EdgeCoboundary{
                    .source = node,
                    .target = snap.nodes[other].id,
                    .delta = delta,
                    .consistent = delta <= threshold},
                vec);
        }
        // Worst first; ties keep snapshot edge order (stable sort).
        std::stable_sort(rows.begin(), rows.end(),
                          [](const auto& a, const auto& b) {
                              return a.first.delta > b.first.delta;
                          });
        out.edges.reserve(rows.size());
        out.endpoint_embeddings.reserve(rows.size());
        for (auto& [edge, vec] : rows) {
            out.edges.push_back(std::move(edge));
            out.endpoint_embeddings.push_back(std::move(vec));
        }
        return out;
    }

    /// The canvas highlight a row pick emits: the edge plus both its
    /// endpoints (one node for a self-loop), in node-ID space.
    [[nodiscard]] static FeatureHighlight picked_edge_highlight(
        uint32_t node, uint32_t other) {
        FeatureHighlight out;
        out.nodes.push_back(node);
        if (other != node) out.nodes.push_back(other);
        out.edges.emplace_back(node, other);
        return out;
    }

private:
    /// Per-frame interactive state (the inspector's const-render-with-
    /// mutable-UI-state precedent): the threshold control's value, the
    /// picked row (an index into the model's edge list — rebuilt every
    /// frame in the same order for a static snapshot, so the index
    /// stays meaningful frame to frame; a pick that outlives its rows
    /// resets to npos with the highlight), and the cross-panel
    /// highlight the app reads back every frame.
    mutable float threshold_ = 1.0f;
    mutable std::size_t picked_ = npos;
    mutable FeatureHighlight highlight_;
};

} // namespace apeiron::viz
