// include/apeiron/viz/MapperPanel.hpp
// ============================================================================
// Apeiron — MapperPanel (viz spec §4.5)
// ============================================================================
//
// The Mapper skeleton panel (§4.5): the snapshot's Reeb graph drawn as a
// node-link diagram of draggable boxes —
//   - one box per GraphSnapshot::MapperNode, labeled "R<id> n=<members>
//     c=<center>" (interval index, member count, interval center),
//   - box color graded along the lens-function range (kBlue → kMagenta,
//     the terminal palette anchors),
//   - box area scaled to the member count (half side ∝ sqrt(members),
//     clamped to a pixel band),
//   - one link per mapper_edges entry — two Reeb boxes connect when their
//     clusters share data points (the nerve construction,
//     systems::Mapper.cpp: two Reeb nodes join when they share at least
//     one original node),
//   - §5.4-style links back to the canvas: a box click highlights all
//     its member nodes (a FeatureHighlight in node-id space, the 9a
//     contract the app polls), an edge click highlights the shared
//     members, a click on empty space clears.
//
// Settled deviation from the spec's "ImNodes" wording (the §21 precedent:
// the inspector ships plain ImGui, not ImNodes): this panel is plain
// ImGui + ImDrawList — manually drawn, draggable boxes. What §4.5 needs
// (draggable boxes, click picking) needs no node-editor dependency, and a
// new FetchContent pin is not justified by it.
//
// Data currency (verified against the writers):
//   - mapper_edges source/target are Reeb node IDS, not positions:
//     systems::Mapper numbers ReebNode.id from its own counter and
//     reeb_graph.add_edge(ra, rb, ...) speaks those ids (Mapper.hpp /
//     Mapper.cpp); the snapshot round-trip fixture
//     (tests/test_graph_snapshot.cpp) pairs Edge{0,1} with Reeb ids 0/1.
//     The panel resolves ids → indices through reeb_index_of; a corrupt
//     id (no such Reeb node) is skipped, never an out-of-range index.
//   - MapperNode.members carry original graph node IDS (the
//     InspectorPanel::mapper_members_containing precedent), so the
//     highlight payload needs no id translation.
//
// The header stays ImGui-free (the InspectorPanel/PersistencePanel
// precedent): the pure model decisions — the deterministic seed
// layout, box sizing, the color gradient, the shared-member
// intersection, the highlight payloads, the pickers and the edge
// resolution — are inline below, shared with the GUI-less test suite;
// MapperPanel.cpp is the only TU that includes <imgui.h> here.
//
// ============================================================================
#pragma once

#include "apeiron/core/GraphSnapshot.hpp"
// The 9a panel contract: FeatureHighlight (shared, coordinator-owned —
// panels include it, never edit it).
#include "apeiron/viz/panels.hpp"
// apeiron::ui::Color + the colors anchors (kBlue/kMagenta), the same
// ImGui-free core palette the TUI and the other panes draw from.
#include "apeiron/ui/BrailleCanvas.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <limits>
#include <utility>
#include <unordered_map>
#include <vector>

namespace apeiron::viz {

class MapperPanel {
public:
    /// "No hit" for the pickers and the edge resolution. std-style npos:
    /// the max size_t, never a valid box/edge index.
    static constexpr std::size_t npos =
        std::numeric_limits<std::size_t>::max();

    /// Seed-layout lane count (box_center below): interval indices
    /// round-robin across this many horizontal rows.
    static constexpr std::size_t kSeedRows = 4;

    /// One Reeb box's canvas geometry: pane-local center + half side.
    /// The pickers' currency — plain floats, no ImGui types, so they
    /// stay exercisable from the GUI-less suite.
    struct BoxGeom {
        float cx = 0.0f;
        float cy = 0.0f;
        float half_side = 0.0f;
    };

    /// What a canvas click landed on. `index` is a box index into the
    /// geometry vector (Kind::Box), an edge index into the resolved
    /// edge-pair vector (Kind::Edge), or npos (Kind::None).
    struct PickResult {
        enum class Kind : uint8_t { None, Box, Edge };
        Kind kind = Kind::None;
        std::size_t index = npos;
    };

    /// Draw the pane. `origin_x/y` + `width/height` are the pane rect in
    /// screen coordinates (the app owns it). No mapper_nodes → the
    /// honest empty state; otherwise an honest count line and the
    /// skeleton canvas: edges under boxes, drag to move a box, click a
    /// box/edge/empty space per §4.5.
    void render(const core::GraphSnapshot& snap, float origin_x,
               float origin_y, float width, float height) const;

    /// The §5.4-style highlight the canvas is currently overlaying
    /// (empty until a box/edge is clicked; empty space clears it).
    [[nodiscard]] const FeatureHighlight& current_highlight()
        const noexcept {
        return highlight_;
    }

    // -- pure model helpers (inline: exercised by the GUI-less suite) ------

    /// Deterministic seed position of Reeb node i's box, in PANE-LOCAL
    /// pixels (the cpp adds the canvas's screen origin):
    ///   - x: interval_center normalized over the [min, max] center
    ///     range across ALL the Reeb nodes, mapped into a 10%-margined
    ///     band; a degenerate range (every center equal — or an empty
    ///     vector) → mid-pane, so a single-interval skeleton still
    ///     centers.
    ///   - y: lane = interval_index % kSeedRows (round-robin rows);
    ///     same-lane clusters (two clusters in one interval — DBSCAN can
    ///     split a preimage) alternate between the lane's quarter and
    ///     three-quarter sub-slots in list order, so they never seed
    ///     fully overlapped. A user drag overrides the seed afterwards.
    [[nodiscard]] static std::pair<float, float> box_center(
        const std::vector<core::GraphSnapshot::MapperNode>& reebs,
        std::size_t i, float pane_w, float pane_h) {
        if (i >= reebs.size()) {
            return {0.5f * pane_w, 0.5f * pane_h};  // no such box: mid-pane
        }
        float cmin = reebs[0].interval_center;
        float cmax = cmin;
        for (const auto& reeb : reebs) {
            cmin = std::min(cmin, reeb.interval_center);
            cmax = std::max(cmax, reeb.interval_center);
        }
        float x = 0.5f * pane_w;  // degenerate center range → mid-pane
        if (cmax > cmin) {
            const float margin = 0.1f * pane_w;
            float t = (reebs[i].interval_center - cmin) / (cmax - cmin);
            if (t < 0.0f) t = 0.0f;
            if (t > 1.0f) t = 1.0f;
            x = margin + t * (pane_w - 2.0f * margin);
        }
        const float lane_h =
            pane_h / static_cast<float>(kSeedRows);
        const std::size_t lane = reebs[i].interval_index % kSeedRows;
        std::size_t ordinal = 0;  // earlier same-lane clusters, list order
        for (std::size_t j = 0; j < i; ++j) {
            if (reebs[j].interval_index % kSeedRows == lane) ++ordinal;
        }
        const float sub = (ordinal % 2 == 0) ? 0.25f : 0.75f;
        const float y =
            (static_cast<float>(lane) + sub) * lane_h;
        return {x, y};
    }

    /// Half side of a Reeb box: sqrt-scaled against `ref_members`
    /// (area ∝ member count — a box twice as populated reads twice as
    /// big), clamped to [min_half_px, max_half_px]. Monotonic
    /// non-decreasing in member_count; an empty cluster seeds at the
    /// minimum; a zero reference treats every non-empty cluster as the
    /// maximum; a degenerate clamp band (max <= min) collapses to the
    /// minimum (std::clamp with lo > hi would be UB, so the guard
    /// precedes it).
    [[nodiscard]] static float box_half_extent(
        uint32_t member_count, float min_half_px, float max_half_px,
        uint32_t ref_members) noexcept {
        if (max_half_px <= min_half_px) return min_half_px;
        if (member_count == 0) return min_half_px;
        float t = 1.0f;  // ref_members == 0: every cluster reads maximum
        if (ref_members > 0) {
            t = std::sqrt(static_cast<float>(member_count) /
                          static_cast<float>(ref_members));
            if (t > 1.0f) t = 1.0f;
        }
        return min_half_px + t * (max_half_px - min_half_px);
    }

    /// Box color: the lens-range gradient between the palette anchors
    /// kBlue (low center) → kMagenta (high center), channels
    /// interpolated at the clamped position t ∈ [0,1] (a center
    /// outside [cmin, cmax] pins to the nearer anchor). A degenerate
    /// range (cmax <= cmin) → the low anchor, so a single-interval
    /// skeleton stays one honest color.
    [[nodiscard]] static apeiron::ui::Color box_color(
        float interval_center, float cmin, float cmax) noexcept {
        if (cmax <= cmin) return apeiron::ui::colors::kBlue;
        float t = (interval_center - cmin) / (cmax - cmin);
        if (t < 0.0f) t = 0.0f;
        if (t > 1.0f) t = 1.0f;
        const apeiron::ui::Color& lo = apeiron::ui::colors::kBlue;
        const apeiron::ui::Color& hi = apeiron::ui::colors::kMagenta;
        const auto lerp = [t](uint8_t a, uint8_t b) -> uint8_t {
            const float v = static_cast<float>(a) +
                           t * (static_cast<float>(b) -
                                static_cast<float>(a));
            return static_cast<uint8_t>(v + 0.5f);  // round, stay in range
        };
        return apeiron::ui::Color{lerp(lo.r, hi.r), lerp(lo.g, hi.g),
                                 lerp(lo.b, hi.b)};
    }

    /// Index of the Reeb node whose id == `reeb_id`; npos when no such
    /// node. Snapshot ids are Mapper-allocated and need not equal the
    /// storage position (a hand-built snapshot may store them in any
    /// order), so every lookup resolves rather than trusting id == i.
    [[nodiscard]] static std::size_t reeb_index_of(
        const std::vector<core::GraphSnapshot::MapperNode>& reebs,
        uint32_t reeb_id) {
        for (std::size_t i = 0; i < reebs.size(); ++i) {
            if (reebs[i].id == reeb_id) return i;
        }
        return npos;
    }

    /// The members two Reeb nodes share (the edge-click payload: the nerve
    /// edge exists exactly because these data points sit in both
    /// intervals' overlap), as the sorted intersection of the two
    /// member vectors. An unknown Reeb id (corrupt edge) resolves to
    /// no node → empty; a self-edge degenerates to that node's own
    /// members, sorted.
    [[nodiscard]] static std::vector<uint32_t> shared_members(
        const std::vector<core::GraphSnapshot::MapperNode>& reebs,
        uint32_t reeb_a, uint32_t reeb_b) {
        std::vector<uint32_t> out;
        if (reeb_a == reeb_b) {
            const std::size_t i = reeb_index_of(reebs, reeb_a);
            if (i == npos) return out;
            out = reebs[i].members;
            std::sort(out.begin(), out.end());
            return out;
        }
        std::vector<uint32_t> a;
        std::vector<uint32_t> b;
        for (const auto& reeb : reebs) {
            if (reeb.id == reeb_a) {
                a = reeb.members;
            } else if (reeb.id == reeb_b) {
                b = reeb.members;
            }
        }
        if (a.empty() || b.empty()) return out;  // unknown id(s)
        std::sort(a.begin(), a.end());
        std::sort(b.begin(), b.end());
        std::set_intersection(a.begin(), a.end(), b.begin(), b.end(),
                              std::back_inserter(out));
        return out;
    }

    /// §4.5 box-click payload: the Reeb node's member graph nodes as a
    /// highlight, ids preserved in stored order, no edges (the canvas
    /// overlay style is the 9a highlight, shared with the persistence
    /// panel).
    [[nodiscard]] static FeatureHighlight member_highlight(
        const core::GraphSnapshot::MapperNode& reeb) {
        FeatureHighlight out;
        out.nodes = reeb.members;
        return out;
    }

    /// §4.5 edge-click payload: the shared members as a highlight
    /// (nodes only, sorted by shared_members; empty edges).
    [[nodiscard]] static FeatureHighlight shared_highlight(
        const std::vector<core::GraphSnapshot::MapperNode>& reebs,
        uint32_t reeb_a, uint32_t reeb_b) {
        FeatureHighlight out;
        out.nodes = shared_members(reebs, reeb_a, reeb_b);
        return out;
    }

    /// mapper_edges → resolved (box a, box b) index pairs, edge order
    /// preserved; an edge whose source/target matches no Reeb node id
    /// is corrupt and skipped (never an out-of-range index downstream).
    [[nodiscard]] static std::vector<
        std::pair<std::size_t, std::size_t>>
        resolve_edges(
            const std::vector<core::GraphSnapshot::MapperNode>& reebs,
            const std::vector<core::GraphSnapshot::Edge>& edges) {
        std::vector<std::pair<std::size_t, std::size_t>> out;
        out.reserve(edges.size());
        for (const auto& edge : edges) {
            const std::size_t a = reeb_index_of(reebs, edge.source);
            const std::size_t b = reeb_index_of(reebs, edge.target);
            if (a == npos || b == npos) continue;
            out.emplace_back(a, b);
        }
        return out;
    }

    /// Distance from point (px, py) to the segment (ax, ay)–(bx, by),
    /// the edge-pick metric. A degenerate zero-length segment degrades to
    /// the point distance (the projection clamp keeps t at 0).
    [[nodiscard]] static float point_segment_distance(
        float px, float py, float ax, float ay, float bx,
        float by) noexcept {
        const float sx = bx - ax;
        const float sy = by - ay;
        const float len2 = sx * sx + sy * sy;
        float t = 0.0f;
        if (len2 > 0.0f) {
            t = ((px - ax) * sx + (py - ay) * sy) / len2;
            if (t < 0.0f) t = 0.0f;
            if (t > 1.0f) t = 1.0f;
        }
        return std::hypot(px - (ax + t * sx), py - (ay + t * sy));
    }

    /// Box pick: the box whose slop-expanded rect contains the mouse,
    /// ranked by squared center distance (overlapping seed boxes: the
    /// nearest center is the topmost read; ties keep the earliest
    /// box). Nothing contains it → npos.
    [[nodiscard]] static std::size_t pick_box(
        const std::vector<BoxGeom>& boxes, float mx, float my,
        float slop_px) {
        std::size_t best = npos;
        float best_d = 0.0f;
        for (std::size_t i = 0; i < boxes.size(); ++i) {
            const BoxGeom& g = boxes[i];
            const float dx = std::fabs(mx - g.cx);
            const float dy = std::fabs(my - g.cy);
            if (dx > g.half_side + slop_px ||
                dy > g.half_side + slop_px) {
                continue;  // outside the slop-expanded rect
            }
            const float d = dx * dx + dy * dy;
            if (best == npos || d < best_d) {
                best = i;
                best_d = d;
            }
        }
        return best;
    }

    /// Edge pick: the resolved edge whose center-to-center segment comes
    /// within `slop_px` of the mouse, nearest wins, ties keep the
    /// earliest edge. Out-of-range endpoint indices (a corrupt
    /// resolution) are skipped. Nothing within slop → npos.
    [[nodiscard]] static std::size_t pick_edge(
        const std::vector<BoxGeom>& boxes,
        const std::vector<std::pair<std::size_t, std::size_t>>&
            edge_ends,
        float mx, float my, float slop_px) {
        std::size_t best = npos;
        float best_d = slop_px;
        for (std::size_t i = 0; i < edge_ends.size(); ++i) {
            const std::size_t a = edge_ends[i].first;
            const std::size_t b = edge_ends[i].second;
            if (a >= boxes.size() || b >= boxes.size()) continue;
            const float d =
                point_segment_distance(mx, my, boxes[a].cx, boxes[a].cy,
                                        boxes[b].cx, boxes[b].cy);
            if (d <= slop_px && (best == npos || d < best_d)) {
                best = i;
                best_d = d;
            }
        }
        return best;
    }

    /// §4.5 click semantics, combined: a box pick wins over an edge
    /// pick (the box is the topmost thing under the cursor, even where
    /// an edge passes beneath it); only when no box matches does an
    /// edge match; neither → None.
    [[nodiscard]] static PickResult pick(
        const std::vector<BoxGeom>& boxes,
        const std::vector<std::pair<std::size_t, std::size_t>>&
            edge_ends,
        float mx, float my, float slop_px) {
        PickResult out;
        const std::size_t box = pick_box(boxes, mx, my, slop_px);
        if (box != npos) {
            out.kind = PickResult::Kind::Box;
            out.index = box;
            return out;
        }
        const std::size_t edge = pick_edge(boxes, edge_ends, mx, my,
                                         slop_px);
        if (edge != npos) {
            out.kind = PickResult::Kind::Edge;
            out.index = edge;
        }
        return out;
    }

private:
    /// Per-frame interactive state (the inspector's const-render-with-
    /// mutable-UI-state precedent):
    ///   - positions_: each Reeb box's pane-local center, keyed by Reeb
    ///     id so it survives snapshot reloads that keep the ids; seeded
    /// from box_center the first time an id appears (deterministic),
    /// then the user's drags own it.
    ///   - the press bookkeeping separates click from drag: the pick is
    ///     captured at mouse-down, a drag past ImGui's threshold moves
    /// the grabbed box, and a release without a drag applies the
    /// §4.5 click semantics.
    ///   - highlight_ is the cross-panel output the app reads back every
    ///     frame (the PersistencePanel precedent).
    mutable std::unordered_map<uint32_t, std::pair<float, float>>
        positions_;
    mutable PickResult down_pick_{};
    mutable bool down_valid_ = false;
    mutable std::size_t drag_box_ = npos;
    mutable float grab_dx_ = 0.0f;
    mutable float grab_dy_ = 0.0f;
    mutable bool drag_moved_ = false;
    mutable FeatureHighlight highlight_;
};

} // namespace apeiron::viz
