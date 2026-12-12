// include/apeiron/viz/LensControls.hpp
// ============================================================================
// Apeiron — Lens Controls panel (viz spec §4.1.5, phase 8d)
// ============================================================================
//
// The layout lens: an ImGui panel of ForceLayoutParams sliders plus the
// pure half of the §4.1.5 double-click fit. Per the 8d panel contract
// (panels.hpp), this header stays ImGui-free and self-contained — the
// panel's own state struct and draw entry point live here, main_viz.cpp
// owns the state object and calls draw_lens_controls() each frame, and
// the cross-panel sinks are untouched (this panel's effects stay local:
// it mutates the params it is handed and reports a relayout request).
//
// neighborhood_2hop() is the pure, testable half of the §4.1.5
// double-click fit: the app collects the 2-hop set of the double-clicked
// node and frames it with Camera2D::fit_nodes(). It is defined inline
// here so the always-built suite (viz OFF, spec §10.3) exercises it.
//
// ============================================================================

#pragma once

#include "apeiron/core/GraphSnapshot.hpp"
#include "apeiron/ui/ForceLayout.hpp"

#include <cstdint>
#include <vector>

namespace apeiron::viz {

/// Lens panel state (main_viz.cpp owns the instance; the panel touches
/// it only through the references draw_lens_controls() is handed).
struct LensState {
    /// Barnes-Hut vs exact Fruchterman-Reingold. The panel re-derives
    /// it from params.barnes_hut_theta every frame (theta 0 ⇔ exact FR)
    /// and the radio writes 0.0 / 0.8 back into params; the app may read
    /// it to label the active algorithm.
    bool algorithm_barnes_hut = false;
    /// True while `params` carries changes the layout has not run with
    /// yet: the panel sets it on any slider/radio/reset edit and clears
    /// it on "Re-layout"; the app may also clear it when it consumes
    /// the params its own way (persisting them, say).
    bool params_dirty = false;
};

/// Draw the lens controls into the rect (x, y, w, h) — screen pixels,
/// the app's chosen dock. The sliders bind directly to `params`
/// (apeiron::ui::ForceLayoutParams: 0-valued repulsion/temperature
/// mean "auto", theta 0 means exact Fruchterman-Reingold); the FR/BH
/// radio and the theta slider reconcile through
/// params.barnes_hut_theta alone. Returns true exactly when the user
/// requested a relayout ("Re-layout"); "Reset" restores
/// ForceLayoutParams{} defaults and requests nothing.
bool draw_lens_controls(LensState& state,
                        apeiron::ui::ForceLayoutParams& params,
                        float x, float y, float w, float h);

/// The §4.1.5 double-click fit set: `seed` plus every node within 2
/// hops over snap.edges (undirected, deduplicated, ascending node order,
/// seed included). Endpoints at or beyond the node count are corrupt —
/// the snapshot convention — and those edges are skipped entirely; a
/// corrupt seed yields an empty set (nothing to frame).
[[nodiscard]] inline std::vector<uint32_t> neighborhood_2hop(
    const core::GraphSnapshot& snap, uint32_t seed) {
    constexpr uint8_t kUnreached = 3;
    const auto count = static_cast<uint32_t>(snap.nodes.size());
    if (seed >= count) {
        return {};
    }

    // dist[i]: 0/1/2 = hops from the seed, kUnreached = beyond. One pass
    // over the flat edge list per depth: only nodes at exactly `depth`
    // expand, so a node discovered mid-pass (depth+1) can never expand
    // within the same pass — the level structure holds without an
    // adjacency build.
    std::vector<uint8_t> dist(count, kUnreached);
    dist[seed] = 0;
    for (int depth = 0; depth < 2; ++depth) {
        const uint8_t next = static_cast<uint8_t>(depth + 1);
        for (const auto& edge : snap.edges) {
            if (edge.source >= count || edge.target >= count) continue;
            if (dist[edge.source] == depth && dist[edge.target] > next) {
                dist[edge.target] = next;
            }
            if (dist[edge.target] == depth && dist[edge.source] > next) {
                dist[edge.source] = next;
            }
        }
    }

    std::vector<uint32_t> out;
    for (uint32_t i = 0; i < count; ++i) {
        if (dist[i] < kUnreached) {
            out.push_back(i);
        }
    }
    return out;
}

} // namespace apeiron::viz
