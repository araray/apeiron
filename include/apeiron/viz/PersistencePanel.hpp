// include/apeiron/viz/PersistencePanel.hpp
// ============================================================================
// Apeiron — PersistencePanel (viz spec §4.3, §5.4)
// ============================================================================
//
// The persistence panel (§4.3): the Vietoris-Rips barcode of the loaded
// snapshot as a diagram (birth×death scatter, dimension 0 blue /
// dimension 1 red — the §4.3 palette, shared with the TUI barcodes) or a
// barcode view (one horizontal bar per interval, eternal bars clamped), plus
// the §5.4 diagram↔graph link: clicking a point/bar picks the interval
// and turns its birth/death simplices into a FeatureHighlight (nodes +
// edge pairs in node-id space) the canvas overlays.
//
// Deviations from the spec's data flow, by design (9a wave scope):
//   - Compute is on demand ("Compute from graph" button), straight from
//     the snapshot through systems::compute_persistence with the
//     HOMOLOGY command's graph-distance parity (Executor.cpp: an edge
//     in either orientation contributes its `length`, every other pair is
//     an absent edge, +inf). The snapshot's own persistence_bars field is IGNORED:
//     the factory never populates it (GraphSnapshot.hpp honest-scope
//     note), and on-demand compute keeps the panel and the command bar
//     on one code path.
//   - The executor samples the graph to ctx_.homology_sample_cap before
//     computing; the panel computes over the FULL snapshot node set.
//     Parity with the command bar is exact whenever the snapshot fits
//     that cap; the sampling itself is deliberately not replicated.
//   - ImPlot v0.16 horizontal bars anchor at x=0 (PlotBars spans
//     [0, value]), so a barcode bar renders [0, death]. Dimension-0
//     bars are born at 0, so theirs are exact; a dimension-1 bar carries
//     its pre-birth span visually. The pick window still ranks clicks by
//     [birth, death].
//   - An eternal bar has no death value, so it has no diagram point
//     (a +inf coordinate cannot be plotted); it stays visible in the
//     barcode view through the barcode_death clamp. compute_persistence
//     also never emits zero-persistence pairs (death == birth is
//     skipped), so the diagram has no zero-length clutter.
//
// The header stays ImGui-free (the InspectorPanel precedent: the draw
// declaration takes plain floats, the pure model decisions are inline
// below, and PersistencePanel.cpp is the only TU that includes
// <imgui.h>/<implot.h> here) so the always-built test suite exercises
// the helpers without linking apeiron_viz.
//
// ============================================================================
#pragma once

#include "apeiron/core/GraphSnapshot.hpp"
// The 9a panel contract: FeatureHighlight (shared, coordinator-owned —
// panels include it, never edit it).
#include "apeiron/viz/panels.hpp"
// PersistenceInterval / HomologyConfig / kInfiniteBar.
#include "apeiron/systems/PersistentHomology.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <unordered_map>
#include <utility>
#include <vector>

namespace apeiron::viz {

class PersistencePanel {
public:
    /// "No hit" for the two nearest-* pickers. std-stylenpos: the max
    /// size_t, never a valid interval index.
    static constexpr std::size_t npos =
        std::numeric_limits<std::size_t>::max();

    /// Draw the pane. `origin_x/y` + `width/height` are the pane rect in
    /// screen coordinates (the app owns it). Not computed yet → the honest
    /// empty state with the on-demand compute button; computed → the
    /// min-persistence slider, the barcode toggle, the honest count line,
    /// and the diagram/barcode plot with click-to-highlight.
    void render(const core::GraphSnapshot& snap, float origin_x,
               float origin_y, float width, float height) const;

    /// The §5.4 highlight the canvas is currently overlaying (empty
    /// until a point/bar is picked; a click on empty space clears it).
    [[nodiscard]] const FeatureHighlight& current_highlight() const noexcept {
        return highlight_;
    }

    // -- pure model helpers (inline: exercised by the GUI-less suite) ------

    /// Snapshot distance with the HOMOLOGY graph-fallback parity
    /// (Executor.cpp:1549-1557): an edge matching the pair in EITHER
    /// orientation contributes that edge's `length` field (never its
    /// weight); any other pair is absent (+inf: a flag complex keeps absent
    /// edges absent, spec TDA-01 — the retired 100.0f stand-in is gone).
    /// Corrupt edges (an endpoint >= nodes.size()) are skipped by the
    /// snapshot-wide convention; the first stored match wins, matching the
    /// executor's first-adjacency-hit scan. Straightforward scan —
    /// compute_from_snapshot uses the O(1) builder below.
    [[nodiscard]] static float snapshot_distance(
        const core::GraphSnapshot& snap, uint32_t i, uint32_t j) {
        const std::size_t n = snap.nodes.size();
        constexpr float kAbsent = std::numeric_limits<float>::infinity();
        if (i >= n || j >= n) return kAbsent;  // out-of-range pair: no edge
        for (const auto& e : snap.edges) {
            if (e.source >= n || e.target >= n) continue;  // corrupt
            if ((e.source == i && e.target == j) ||
                (e.source == j && e.target == i)) {
                return e.length;
            }
        }
        return kAbsent;
    }

    /// On-demand compute: build the O(1) edge-length lookup (packed
    /// (min,max) index pair → length; first stored edge wins, corrupt
    /// edges and self-loops skipped — a self-loop can never match an
    /// i<j query), wrap it in the parity distance, and run
    /// systems::compute_persistence_report over the FULL snapshot node set.
    /// The whole report is returned, not only its intervals (review
    /// 7fea3c6 finding 09): a refused H1 has no dimension-1 bars, which
    /// must not read as "no loops".
    [[nodiscard]] static systems::PersistenceReport
        compute_from_snapshot(const core::GraphSnapshot& snap,
                              const systems::HomologyConfig& config = {}) {
        const std::size_t n = snap.nodes.size();
        std::unordered_map<uint64_t, float> lengths;
        lengths.reserve(snap.edges.size());
        const auto pack = [](uint32_t a, uint32_t b) -> uint64_t {
            const uint32_t lo = std::min(a, b);
            const uint32_t hi = std::max(a, b);
            return (static_cast<uint64_t>(lo) << 32) |
                   static_cast<uint64_t>(hi);
        };
        for (const auto& e : snap.edges) {
            if (e.source >= n || e.target >= n || e.source == e.target) {
                continue;  // corrupt, or a self-loop (no i<j pair)
            }
            lengths.emplace(pack(e.source, e.target), e.length);
        }
        const auto dist = [&lengths, &pack](uint32_t i, uint32_t j) -> float {
            const auto it = lengths.find(pack(i, j));
            // Absent edges stay absent (spec TDA-01): +inf, never a
            // substituted distance.
            return it != lengths.end()
                       ? it->second
                       : std::numeric_limits<float>::infinity();
        };
        return systems::compute_persistence_report(
            dist, static_cast<uint32_t>(n), config);
    }

    /// Min-persistence filter: eternal bars always pass (a +inf lifetime
    /// clears any threshold); finite bars pass when their persistence
    /// reaches the threshold.
    [[nodiscard]] static bool passes_filter(
        const systems::PersistenceInterval& iv,
        float min_persistence) noexcept {
        if (iv.death == systems::kInfiniteBar) return true;
        return iv.persistence() >= min_persistence;
    }

    /// The barcode x value of a bar: its death, with eternal bars clamped
    /// to `clamp_to` (the caller's max finite death, so an eternal bar
    /// reaches the right edge of the plot).
    [[nodiscard]] static float barcode_death(
        const systems::PersistenceInterval& iv, float clamp_to) noexcept {
        return iv.death == systems::kInfiniteBar ? clamp_to : iv.death;
    }

    /// The §5.4 graph feature behind one interval, in node-ID space.
    /// Simplex vertices are node INDICES (compute_persistence's point
    /// numbering); every vertex maps through snap.nodes[idx].id with a
    /// bounds guard, so a corrupt index is SKIPPED (contributes nothing).
    /// A structurally wrong simplex (wrong size — including the
    /// pathological empty dim-1 birth) yields an EMPTY highlight.
    ///   - dim 0 finite ({root} born, {u,v} merges): nodes {root,u,v}
    ///     deduped (the root can be an edge endpoint — Dim0ThreeCollinear),
    ///     edges {(u,v)} when both endpoints resolve.
    ///   - dim 0 infinite: nodes {root}.
    ///   - dim 1 finite ({u,v} closes, {u,v,w} fills): nodes {u,v,w}, and
    ///     EVERY snapshot edge (either orientation) with both endpoints in
    /// the triangle, deduped on the unordered pair (the first stored
    /// orientation is the one emitted).
    ///   - dim 1 infinite: nodes {u,v}, plus the {(u,v)} edge only when
    ///     the snapshot actually carries that edge.
    ///   - any other dimension: empty.
    [[nodiscard]] static FeatureHighlight highlight_from_interval(
        const core::GraphSnapshot& snap,
        const systems::PersistenceInterval& iv) {
        FeatureHighlight out;
        const std::size_t n = snap.nodes.size();
        const auto id_of = [&snap, n](uint32_t idx, uint32_t& id) -> bool {
            if (idx >= n) return false;  // corrupt index: skip
            id = snap.nodes[idx].id;
            return true;
        };
        // Order-preserving unique push (at most 3 ids per call).
        const auto push_unique = [](std::vector<uint32_t>& ids,
                                   uint32_t id) {
            if (std::find(ids.begin(), ids.end(), id) == ids.end()) {
                ids.push_back(id);
            }
        };
        const bool eternal = iv.death == systems::kInfiniteBar;

        if (iv.dimension == 0) {
            if (eternal) {
                if (iv.birth_simplex.size() != 1) return out;
                uint32_t root = 0;
                if (id_of(iv.birth_simplex[0], root)) {
                    out.nodes.push_back(root);
                }
                return out;
            }
            if (iv.birth_simplex.size() != 1 ||
                iv.death_simplex.size() != 2) {
                return out;  // malformed shapes
            }
            uint32_t root = 0, u = 0, v = 0;
            const bool root_ok = id_of(iv.birth_simplex[0], root);
            const bool u_ok = id_of(iv.death_simplex[0], u);
            const bool v_ok = id_of(iv.death_simplex[1], v);
            if (root_ok) push_unique(out.nodes, root);
            if (u_ok) push_unique(out.nodes, u);
            if (v_ok) push_unique(out.nodes, v);
            if (u_ok && v_ok) out.edges.emplace_back(u, v);
            return out;
        }

        if (iv.dimension == 1) {
            // The pathological cross-dimension row leaves birth empty
            // (PersistentHomology.hpp §5.4 note) — nothing to show.
            if (iv.birth_simplex.size() != 2) return out;
            uint32_t u = 0, v = 0;
            const bool u_ok = id_of(iv.birth_simplex[0], u);
            const bool v_ok = id_of(iv.birth_simplex[1], v);
            if (eternal) {
                if (u_ok) push_unique(out.nodes, u);
                if (v_ok) push_unique(out.nodes, v);
                // The closing edge exists in the filtration, but the
                // snapshot need not carry it — link only what it does.
                for (const auto& e : snap.edges) {
                    if (e.source >= n || e.target >= n) continue;
                    if ((e.source == iv.birth_simplex[0] &&
                         e.target == iv.birth_simplex[1]) ||
                        (e.source == iv.birth_simplex[1] &&
                         e.target == iv.birth_simplex[0])) {
                        if (u_ok && v_ok) out.edges.emplace_back(u, v);
                        break;
                    }
                }
                return out;
            }
            if (iv.death_simplex.size() != 3) return out;
            for (const uint32_t idx : iv.death_simplex) {
                uint32_t id = 0;
                if (id_of(idx, id)) push_unique(out.nodes, id);
            }
            // Every clean snapshot edge inside the triangle, deduped on the
            // unordered index pair; the first stored orientation wins.
            std::vector<uint64_t> seen;
            for (const auto& e : snap.edges) {
                if (e.source >= n || e.target >= n) continue;
                const bool src_in = std::find(iv.death_simplex.begin(),
                                              iv.death_simplex.end(),
                                              e.source) !=
                                          iv.death_simplex.end();
                const bool dst_in = std::find(iv.death_simplex.begin(),
                                              iv.death_simplex.end(),
                                              e.target) !=
                                          iv.death_simplex.end();
                if (!src_in || !dst_in) continue;
                const uint32_t lo = std::min(e.source, e.target);
                const uint32_t hi = std::max(e.source, e.target);
                const uint64_t key =
                    (static_cast<uint64_t>(lo) << 32) |
                    static_cast<uint64_t>(hi);
                if (std::find(seen.begin(), seen.end(), key) != seen.end()) {
                    continue;
                }
                seen.push_back(key);
                // A corrupt triangle vertex matched no clean edge above,
                // so both endpoints resolve here.
                out.edges.emplace_back(snap.nodes[e.source].id,
                                       snap.nodes[e.target].id);
            }
            return out;
        }

        return out;  // unknown dimension: nothing to show
    }

    /// Diagram pick: the filter-passing interval whose (birth, death)
    /// point is nearest to the plot-space mouse (mx, my in birth/death
    /// units; scale_x/y are the plot's pixels-per-unit, so the comparison
    /// happens in pixels), within `slop_px`. An eternal bar has no
    /// point (death = +inf is never within a pixel slop). Ties keep the
    /// earliest interval; nothing within slop → npos.
    [[nodiscard]] static std::size_t nearest_point(
        const std::vector<systems::PersistenceInterval>& intervals,
        float min_persistence, float mx, float my,
        float scale_x, float scale_y, float slop_px) {
        std::size_t best = npos;
        float best_px = slop_px;
        for (std::size_t i = 0; i < intervals.size(); ++i) {
            const auto& iv = intervals[i];
            if (!passes_filter(iv, min_persistence)) continue;
            const float px = std::hypot((mx - iv.birth) * scale_x,
                                       (my - iv.death) * scale_y);
            if (px <= slop_px && (best == npos || px < best_px)) {
                best = i;
                best_px = px;
            }
        }
        return best;
    }

    /// Barcode pick. Space is mixed by construction: `mx` is in birth/
    /// death (filtration) units — the x axis's own coordinates — while
    /// `my` is PIXELS below the plot-area top and the passing
    /// intervals' slot centers are (k + 0.5) * slot_h_px pixels (k
    /// counts the passing intervals in list order; the caller derives
    /// slot_h_px from the plot height). A bar is a candidate when
    /// |my - center| <= slop_px; among candidates the smallest
    /// distance from mx to the clamped x-interval [birth,
    /// barcode_death(iv, clamp_to)] wins (inside → 0; outside → the gap
    /// to the nearer endpoint; ties keep the earliest slot). No
    /// candidate → npos. The returned index is into `intervals`.
    [[nodiscard]] static std::size_t nearest_barcode_bar(
        const std::vector<systems::PersistenceInterval>& intervals,
        float min_persistence, float mx, float my,
        float slot_h_px, float slop_px, float clamp_to) {
        std::size_t best = npos;
        float best_dx = 0.0f;
        std::size_t slot = 0;
        for (std::size_t i = 0; i < intervals.size(); ++i) {
            const auto& iv = intervals[i];
            if (!passes_filter(iv, min_persistence)) continue;
            const float center =
                (static_cast<float>(slot) + 0.5f) * slot_h_px;
            if (std::fabs(my - center) <= slop_px) {
                const float b = iv.birth;
                const float d = barcode_death(iv, clamp_to);
                float dx = 0.0f;  // inside the interval
                if (mx < b)      dx = b - mx;
                else if (mx > d) dx = mx - d;
                if (best == npos || dx < best_dx) {
                    best = i;
                    best_dx = dx;
                }
            }
            ++slot;
        }
        return best;
    }

private:
    /// Per-frame interactive state (the inspector's const-render-with-
    /// mutable-UI-state precedent): the compute is on demand, the
    /// slider/toggle/plot widgets own their values, and the highlight
    /// is the cross-panel output the app reads back every frame.
    mutable std::vector<systems::PersistenceInterval> intervals_;
    mutable systems::PersistenceReport report_;  ///< Status of intervals_
    mutable bool computed_ = false;
    mutable float min_persistence_ = 0.0f;
    mutable bool barcode_view_ = false;
    mutable FeatureHighlight highlight_;
};

} // namespace apeiron::viz
