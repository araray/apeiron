// include/apeiron/viz/GraphRenderer.hpp
// ============================================================================
// Apeiron — GraphRenderer (viz spec §4.1)
// ============================================================================
//
// Draws a core::GraphSnapshot onto an ImGui ImDrawList per the §4.1
// encoding tables:
//   - §4.1.1 nodes: community fill (the golden-ratio hue walk shared with
//     the Braille renderer), degree→radius, sheaf-score border ramp
//     (green → yellow → red), 2/4 px selected border, hovered halo, and a
//     small diamond overlay on nodes with hallucinated links.
//   - §4.1.2 edges: per-EdgeType color/style/width table (dashed
//     hallucinated links, Physarum width by conductivity + glow), later
//     types drawn on top.
//   - §4.1.4 semantic zoom: the LOD ladder (community hulls → dot plot
//     → full graph → labeled graph → rich detail), with band transitions
//     alpha-blended over a few frames.
//   - §5.4 feature highlight (9a): the persistence panel's picked
//     interval overlaid on top of the scene — a translucent yellow
//     halo + crisp ring per node, a thick yellow segment per edge
//     pair — visually distinct from selection/hover and gated by the
//     same §4.1.4 ladder (node_highlight_visible /
//     edge_highlight_visible below).
//   - §4.4 Physarum flow overlay (9b): a transient PATHFIND solve
//     result painted over the scene and fading over 5 s — Viridis
//     pressure discs on the nodes, conductivity-scaled Viridis river
//     strokes on the edges, white flow particles riding each carrier
//     edge down the pressure gradient, and the primary path as a
//     bright yellow chain on top of everything.
//   - Phase 10 (§5.5 deliverable 1): replay insertion opacity —
//     during the §5.5 time-lapse, edges the replayed EdgeAdded
//     events inserted draw at CH-score-scaled opacity
//     (score/(1+score), the exact complement of the engine's own
//     score→length map), fading in over 0.2 s of engine time from
//     each event's own instant (insert_opacity below; the map rides
//     the trailing (inserts, head) pair on the render overloads).
//
// The header stays ImGui-free (ImDrawList is only forward-declared; all
// viewport/cursor values are plain floats) so the viz-core seams compile
// without SDL3/ImGui; GraphRenderer.cpp is the only TU that includes
// <imgui.h> here. The pure decision math (radius, band classification,
// sheaf ramp, blend easing) is defined inline below so the always-built
// test suite can exercise it without linking apeiron_viz.
//
// ============================================================================

#pragma once

#include "apeiron/core/GraphSnapshot.hpp"
// Terminal palette: the sheaf border ramp anchors reuse apeiron::ui::colors
// so TUI and GUI agree. BrailleCanvas lives in apeiron_core (ImGui-free).
#include "apeiron/ui/BrailleCanvas.hpp"
#include "apeiron/viz/Camera2D.hpp"
// The 9a highlight contract: FeatureHighlight carries the persistence
// panel's picked feature as node ids + edge pairs (viz spec §5.4),
// which render() draws as a canvas overlay. panels.hpp is ImGui-free
// and self-contained, so this include adds no cycle.
#include "apeiron/viz/panels.hpp"
// The phase-10 replay contract: ReplayInsertions — the map of the
// links the replayed EdgeAdded events inserted, which the render
// overloads fade in at CH-score-scaled opacity. ReplayPanel.hpp is
// ImGui-free and does not include this header, so no cycle either.
#include "apeiron/viz/ReplayPanel.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <limits>
#include <numeric>
#include <vector>

struct ImDrawList;

namespace apeiron::viz {

/// One frame's §4.4 overlay inputs; null data (or empty overlay) = no
/// draw. The app owns both clocks and simply reports them per frame:
/// `age_s` drives the 5 s fade (overlay_alpha below) and `dt_s`
/// advances the flow particles (particle_step below).
struct PhysarumFrame {
    const PhysarumOverlay* data = nullptr;
    float age_s = 0.0f;   ///< seconds since the solve completed
    float dt_s  = 0.0f;   ///< this frame's step for the particles
};

class GraphRenderer {
public:
    /// §4.1.4 semantic-zoom bands, ordered coarse → fine (values matter:
    /// relational comparisons walk the ladder).
    enum class LodBand : uint8_t {
        CommunityBlobs,  ///< < 0.1×: communities as colored hulls, no nodes
        DotPlot,         ///< 0.1×–0.5×: 2–4 px dots, no edges, no labels
        FullGraph,       ///< 0.5×–2×: circles + edges, no labels
        LabeledGraph,   ///< 2×–10×: + node labels
        RichDetail,      ///< > 10×: full labels, snippets on hover, weights
    };

    struct Options {
        // -- §4.1.1 node encoding ----------------------------------------
        /// Node radius: r = base_radius + log2(1 + degree) * radius_scale
        /// (spec §4.1.1 "Degree → Radius"), in world units.
        float base_radius     = 4.0f;
        float radius_scale     = 1.6f;
        /// Border width: 2 px normal, 4 px selected (§4.1.1).
        float border_width    = 2.0f;
        float selected_border = 4.0f;
        /// Sheaf border ramp saturation point (§4.1.1 "Green (consistent) →
        /// Yellow → Red (inconsistent)"): scores are mean coboundary
        /// norms, 0 = perfectly consistent, and the ramp is fully red at
        /// the threshold — the same default TuiApp::set_sheaf_scores
        /// uses for its red/inconsistent cutoff.
        float sheaf_threshold = 1.0f;
        // -- §4.1.4 semantic-zoom ladder ----------------------------------
        /// Band edges, straight from the spec table: < blobs_below =
        /// community hulls; [blobs_below, dots_below) = dot plot;
        /// [dots_below, labels_above) = full graph; [labels_above,
        /// rich_above] = labeled graph; > rich_above = rich detail (the
        /// spec pins both extremes with strict inequalities). The app layer
        /// can stamp apeiron.toml values here (spec: "thresholds are
        /// configurable in apeiron.toml").
        float lod_blobs_below  = 0.1f;
        float lod_dots_below   = 0.5f;
        float lod_labels_above = 2.0f;
        float lod_rich_above  = 10.0f;
        /// Band transitions alpha-blend over this many rendered frames
        /// (§4.1.4 "smooth ... not abrupt"). 0 = snap.
        uint32_t blend_frames = 5;
        /// Dot-plot band: nodes as small dots, 2–4 px (§4.1.4) — the
        /// degree-scaled radius clamped to this screen-px radius range.
        float dot_radius_min = 1.0f;
        float dot_radius_max = 2.0f;
        /// Labeled-graph band: labels longer than this clip to "..."
        /// (§4.1.1: label text is the label field or a truncated
        /// snippet; rich-detail band shows labels unclipped).
        uint32_t label_max_chars = 24;
        // -- §4.1.2 edge styling ------------------------------------------
        /// Hallucinated-link dash rhythm (§4.1.2: 4 px dash, 2 px gap).
        float dash_length     = 4.0f;
        float dash_gap        = 2.0f;
        /// pick_node slop beyond the drawn radius (screen px).
        float pick_slop      = 2.0f;
        // -- §4.1.2 widths + §7.1 visibility caps -------------------------
        /// Base edge width (px); Physarum rivers grow on top of it by
        /// log2(1 + conductivity) * physarum_width_scale (§4.1.2).
        float edge_width_base = 1.0f;
        float physarum_width_scale = 2.0f;
        /// §7.1 caps for very large snapshots: past the node cap only the
        /// highest-degree nodes stay visible; past the edge cap only the
        /// heaviest edges draw. 0 = unlimited.
        uint32_t max_visible_nodes = 50000;
        uint32_t max_visible_edges = 100000;
    };

    /// Render the snapshot into `dl`. `origin_x/y` + `viewport_w/h` are
    /// the canvas region in screen coordinates (the whole window for the
    /// 8c MVP). `selected`/`hovered` are graph node ids
    /// (UINT32_MAX = none). The LOD band comes from `camera.zoom`
    /// (§4.1.4); band transitions are alpha-blended over
    /// options().blend_frames calls of this function.
    ///
    /// Phase 10 (§5.5 deliverable 1): `inserts` is the replay
    /// insertion map (ReplayPanel.hpp) and `replay_head_us` the play
    /// head's instant on the engine's clock; an edge whose oriented
    /// pair the map holds draws at insert_opacity() of the CH
    /// score its event carried, fading in from the event's instant.
    /// A null or empty map — the everyday call — draws every edge
    /// exactly as before.
    void render(ImDrawList* dl, const core::GraphSnapshot& snap,
               const Camera2D& camera, float origin_x, float origin_y,
               float viewport_w, float viewport_h,
               uint32_t selected = UINT32_MAX,
               uint32_t hovered = UINT32_MAX,
               const ReplayInsertions* inserts = nullptr,
               uint64_t replay_head_us = 0) const;

    /// 9a feature-highlight overlay (§5.4): the base scene exactly as
    /// render() above draws it (selected/hovered included — this call
    /// owns the one-per-frame LOD blend step), then — when `highlight`
    /// is non-null and non-empty — the picked persistence feature
    /// painted on top into the same draw list: per listed node a
    /// translucent yellow halo (1.6× the drawn radius) plus a crisp
    /// 2 px ring (1.3×), per listed edge pair a straight 3 px yellow
    /// segment. `nodes`/`edges` speak node IDS (the panel's currency,
    /// not indices) and are resolved per call; unknown ids and
    /// §7.1-culled nodes draw nothing, and an edge pair draws
    /// pos-to-pos without needing to exist in the snapshot's edge
    /// list. Both overlays follow the hard §4.1.4 band of the camera
    /// zoom (node_highlight_visible / edge_highlight_visible below).
    /// nullptr or an empty highlight is pure delegation — zero extra
    /// draw calls. Fully explicit on the pre-phase-10 arguments (the
    /// `= {}` struct rule above does not reach a plain pointer, but
    /// the panel wiring states its highlight plainly either way); the
    /// trailing replay pair keeps pointer-nullptr / integer-0 defaults
    /// — plain scalar defaults never hit the GCC <14 nested-NSDMI
    /// ctor issue that rule guards against — so every pre-phase-10
    /// call site stays source-compatible.
    void render(ImDrawList* dl, const core::GraphSnapshot& snap,
               const Camera2D& camera, float origin_x, float origin_y,
               float viewport_w, float viewport_h, uint32_t selected,
               uint32_t hovered, const FeatureHighlight* highlight,
               const ReplayInsertions* inserts = nullptr,
               uint64_t replay_head_us = 0) const;

    /// 9b Physarum flow overlay (§4.4): the base scene plus the 9a
    /// highlight exactly as the overload above draws them (that call
    /// owns this frame's single LOD blend step), then — when
    /// `physarum.data` points at a non-empty PhysarumOverlay whose
    /// 5 s fade has not expired — the transient flow layers on top,
    /// in z-order: conductivity-scaled Viridis river strokes per edge,
    /// translucent Viridis pressure discs per node, white flow
    /// particles riding each carrier edge down the pressure gradient,
    /// and the primary path as a bright kYellow chain above all.
    /// Node pressures and edge conductivities are snapshot-index-
    /// aligned and probed per element (a stale overlay draws only
    /// what still aligns); path entries are node ids resolved per call
    /// like the highlight's. Culled §7.1 geometry skips; the disc
    /// layer follows the node-bearing bands (node_highlight_visible)
    /// and the three edge-like layers wait for the full-graph band
    /// (edge_highlight_visible). Fully explicit on the pre-phase-10
    /// arguments; the trailing replay pair defaults (nullptr / 0) like
    /// the 9a overload above.
    void render(ImDrawList* dl, const core::GraphSnapshot& snap,
               const Camera2D& camera, float origin_x, float origin_y,
               float viewport_w, float viewport_h, uint32_t selected,
               uint32_t hovered, const FeatureHighlight* highlight,
               const PhysarumFrame& physarum,
               const ReplayInsertions* inserts = nullptr,
               uint64_t replay_head_us = 0) const;

    /// Topmost node whose screen-space distance from (sx, sy) is within
    /// its drawn radius (+pick_slop); UINT32_MAX when none. Follows the
    /// hard §4.1.4 band of `camera.zoom`: below lod_blobs_below no
    /// individual node is rendered, so nothing is pickable there. At
    /// every node-bearing band the pick radius covers BOTH adjacent
    /// representations (clamped dot and degree-scaled circle), so
    /// picking never misses a node that is visible mid-blend.
    // (Overloads rather than `= {}`: GCC <14 rejects default arguments
    // needing a nested NSDMI'd struct's implicit ctor.)
    [[nodiscard]] static uint32_t pick_node(
        const core::GraphSnapshot& snap, const Camera2D& camera,
        float origin_x, float origin_y, float viewport_w, float viewport_h,
        float sx, float sy);
    [[nodiscard]] static uint32_t pick_node(
        const core::GraphSnapshot& snap, const Camera2D& camera,
        float origin_x, float origin_y, float viewport_w, float viewport_h,
        float sx, float sy, const Options& options);

    // -- Pure decision math (inline: exercised by the GUI-less suite) ------
    //
    // These encode the §4.1 tables exactly; render() and pick_node()
    // both route through them so the drawn and pickable geometry can
    // never disagree.

    /// Whether a dash pattern can be drawn as dashes: a positive dash and a
    /// stride (dash + gap) of at least one pixel. Anything else (zero,
    /// negative, NaN, or a stride too small to advance a float position)
    /// draws the edge solid instead of looping without end.
    [[nodiscard]] static bool dash_pattern_usable(float dash, float gap) noexcept {
        return dash > 0.0f && dash + gap >= 1.0f;
    }

    /// The node's radius in world units: base + log2(1+degree)*scale
    /// (§4.1.1) — shared by the LOD math, render and pick.
    [[nodiscard]] static float node_radius(
        const core::GraphSnapshot::Node& node,
        const Options& options) noexcept {
        return options.base_radius +
               std::log2(1.0f + static_cast<float>(node.degree)) *
                   options.radius_scale;
    }

    /// The §4.1.4 band a camera zoom falls into (see Options for the
    /// exact interval ends).
    [[nodiscard]] static LodBand lod_band(float zoom,
                                          const Options& options) noexcept {
        if (zoom < options.lod_blobs_below) return LodBand::CommunityBlobs;
        if (zoom < options.lod_dots_below) return LodBand::DotPlot;
        if (zoom < options.lod_labels_above) return LodBand::FullGraph;
        if (zoom <= options.lod_rich_above) return LodBand::LabeledGraph;
        return LodBand::RichDetail;
    }

    /// The screen-px radius the current band draws this node at
    /// (§4.1.4): 0 in the hull band (no individual nodes), the
    /// 2–4 px clamped dot radius in the dot-plot band, and the raw
    /// degree-scaled circle radius elsewhere.
    [[nodiscard]] static float drawn_radius(
        const core::GraphSnapshot::Node& node, float zoom,
        const Options& options) noexcept {
        switch (lod_band(zoom, options)) {
            case LodBand::CommunityBlobs:
                return 0.0f;
            case LodBand::DotPlot: {
                const float r = node_radius(node, options) * zoom;
                return std::clamp(r, options.dot_radius_min,
                                  options.dot_radius_max);
            }
            default:
                return node_radius(node, options) * zoom;
        }
    }

    /// Normalized inconsistency 0..1 for the §4.1.1 border ramp
    /// (0 = consistent; 1 = at/over the threshold).
    [[nodiscard]] static float sheaf_ramp_t(float sheaf_score,
                                            const Options& options) noexcept {
        if (options.sheaf_threshold <= 0.0f) {
            return sheaf_score > 0.0f ? 1.0f : 0.0f;
        }
        return std::clamp(sheaf_score / options.sheaf_threshold, 0.0f, 1.0f);
    }

    /// §4.1.1 border color: green (consistent) → yellow → red
    /// (inconsistent). Anchors mirror the terminal palette
    /// (apeiron::ui::colors) so TUI and GUI readings agree.
    [[nodiscard]] static apeiron::ui::Color sheaf_border_color(
        float sheaf_score, const Options& options) noexcept {
        const float t = sheaf_ramp_t(sheaf_score, options);
        if (t <= 0.5f) {
            return lerp_color(apeiron::ui::colors::kGreen,
                             apeiron::ui::colors::kYellow, t * 2.0f);
        }
        return lerp_color(apeiron::ui::colors::kYellow,
                         apeiron::ui::colors::kRed, (t - 0.5f) * 2.0f);
    }

    /// §4.1.4 blend easing: the weight `elapsed` steps into a
    /// `total`-step transition from `start` toward `target`
    /// (smoothstep; lands exactly on the target at step == total —
    /// the Camera2D::animate_to precedent).
    [[nodiscard]] static float blend_weight(float start, float target,
                                           uint32_t elapsed,
                                           uint32_t total) noexcept {
        if (total == 0 || elapsed >= total) return target;
        const float t =
            static_cast<float>(elapsed) / static_cast<float>(total);
        const float s = t * t * (3.0f - 2.0f * t);
        return start + (target - start) * s;
    }

    /// §7.1 node visibility under a cap: marks every node visible (the
    /// vector is resized to the range) while the count fits; past the cap
    /// exactly `cap` winners stay — highest degree first, index order
    /// breaking ties, so the cull is deterministic across runs. cap 0 =
    /// everyone visible.
    template <typename NodeRange>
    static void mark_visible_nodes(const NodeRange& nodes, uint32_t cap,
                                  std::vector<uint8_t>& visible) {
        visible.assign(std::size(nodes), uint8_t{1});
        if (cap == 0 || nodes.size() <= cap) return;
        std::vector<uint32_t> order(nodes.size());
        std::iota(order.begin(), order.end(), 0u);
        std::partial_sort(
            order.begin(), order.begin() + static_cast<std::ptrdiff_t>(cap),
            order.end(), [&nodes](uint32_t a, uint32_t b) {
                const uint32_t da = nodes[a].degree;
                const uint32_t db = nodes[b].degree;
                return da > db || (da == db && a < b);
            });
        std::fill(visible.begin(), visible.end(), uint8_t{0});
        for (uint32_t i = 0; i < cap; ++i) {
            visible[order[i]] = 1;
        }
    }

    /// §7.1 edge gate under a cap: the weight an edge must reach to draw
    /// when more than `cap` edges exist — the cap'th largest weight
    /// (edges at or above it pass, so ties can draw a few extra). A
    /// fitting count or cap 0 = no gate (−∞).
    template <typename EdgeRange>
    [[nodiscard]] static float edge_weight_cutoff(const EdgeRange& edges,
                                                 uint32_t cap) {
        if (cap == 0 || edges.size() <= cap) {
            return -std::numeric_limits<float>::infinity();
        }
        std::vector<float> weights;
        weights.reserve(edges.size());
        for (const auto& edge : edges) {
            weights.push_back(edge.weight);
        }
        std::partial_sort(
            weights.begin(), weights.begin() + static_cast<std::ptrdiff_t>(cap),
            weights.end(), [](float a, float b) { return a > b; });
        return weights[cap - 1];
    }

    // -- §5.4 9a highlight gates (inline: exercised with the ladder) ----

    /// 9a node-highlight gate (§4.1.4 + §5.4): true in every band
    /// where an individual node exists to carry a halo — false only in
    /// the community-blob extreme overview, where nodes dissolve into
    /// hulls. The halo itself scales off drawn_radius(), so in the
    /// dot-plot band it hugs the 2-4 px dot and in the full-graph
    /// bands the degree-scaled circle. Hard-band rule: the gate reads
    /// the hard band of `zoom`, never the mid-blend weights, so
    /// mid-transition frames still follow the band the zoom sits in —
    /// a halo must never mark a node the band cannot show.
    [[nodiscard]] static bool node_highlight_visible(
        float zoom, const Options& options) noexcept {
        return lod_band(zoom, options) != LodBand::CommunityBlobs;
    }

    /// 9a edge-highlight gate (§4.1.4 + §5.4): true only in the bands
    /// where the base render() draws edges — the full-graph bands and
    /// above, exactly the `band >= FullGraph` membership that drives
    /// render()'s edge pass (the dot plot draws nodes but no edges, so
    /// a highlighted pair would float over nothing there). Mid-blend
    /// nuance: the base edges fade in/out over blend_frames through the
    /// Graph feature's blend weight, while this gate follows the hard
    /// band — the yellow segment appears and disappears crisply at
    /// the band edge, never over a band that draws no edges.
    [[nodiscard]] static bool edge_highlight_visible(
        float zoom, const Options& options) noexcept {
        return lod_band(zoom, options) >= LodBand::FullGraph;
    }

    // -- §4.4 9b Physarum overlay math (inline: exercised GUI-less) ---

    /// §4.4 pressure colormap: the canonical Viridis ramp (chosen for
    /// perceptual uniformity — cool low pressure, warm high), drawn as a
    /// piecewise-linear walk over its six anchor stops:
    ///     t = 0.0  #440154      t = 0.6  #22A884
    ///     t = 0.2  #414487      t = 0.8  #7AD151
    ///     t = 0.4  #2A788E      t = 1.0  #FDE725
    /// t is clamped to [0,1] and the five segments are equal-width. A t
    /// expressed as i/5 lands exactly on its anchor: t·5 can round a
    /// hair past a segment boundary (float 0.6 × 5 = 3 + 2⁻²³), so a
    /// fraction within kStopEps of either end snaps to it — the ramp
    /// is flat to the eye there, and callers normalized like
    /// pressure_t hit the anchor bytes cleanly.
    [[nodiscard]] static apeiron::ui::Color viridis(float t) noexcept {
        t = std::clamp(t, 0.0f, 1.0f);
        constexpr std::array<apeiron::ui::Color, 6> kStops{
            apeiron::ui::Color{0x44, 0x01, 0x54},
            apeiron::ui::Color{0x41, 0x44, 0x87},
            apeiron::ui::Color{0x2A, 0x78, 0x8E},
            apeiron::ui::Color{0x22, 0xA8, 0x84},
            apeiron::ui::Color{0x7A, 0xD1, 0x51},
            apeiron::ui::Color{0xFD, 0xE7, 0x25},
        };
        // Covers several ULPs of boundary wobble at the top of [0,5].
        constexpr float kStopEps = 1.0e-6f;
        const float scaled = t * 5.0f;  // five segments span the anchors
        const std::size_t segment = std::min<std::size_t>(
            static_cast<std::size_t>(scaled), std::size_t{4});
        float frac = scaled - static_cast<float>(segment);
        if (frac < kStopEps) {
            frac = 0.0f;
        } else if (frac > 1.0f - kStopEps) {
            frac = 1.0f;
        }
        return lerp_color(kStops[segment], kStops[segment + 1], frac);
    }

    /// §4.4 clamp-normalized pressure over [pmin, pmax] for the
    /// Viridis fill: (pressure − pmin) / (pmax − pmin), clamped to
    /// [0,1]. A degenerate range (pmax <= pmin — a flat or inverted
    /// field) maps to 0, so every node reads the calm low anchor
    /// instead of a NaN.
    [[nodiscard]] static float pressure_t(float pressure, float pmin,
                                         float pmax) noexcept {
        if (pmax <= pmin) return 0.0f;
        return std::clamp((pressure - pmin) / (pmax - pmin), 0.0f, 1.0f);
    }

    /// §4.4 transient: the overlay's opacity `age_s` seconds after the
    /// solve — 1 at age 0, fading linearly to 0 at `duration_s`,
    /// clamped past the end. A negative age (the solve clock has not
    /// started) reads as full opacity. A non-positive duration is an
    /// already-expired transient: 0 at any age >= 0.
    [[nodiscard]] static float overlay_alpha(float age_s,
                                           float duration_s) noexcept {
        if (age_s < 0.0f) return 1.0f;
        const float done =
            duration_s > 0.0f ? age_s / duration_s : 1.0f;
        return std::clamp(1.0f - done, 0.0f, 1.0f);
    }

    /// §4.4 particle-carrier predicate: an edge carries flow particles
    /// once its overlay conductivity reaches `threshold` (>= — the
    /// threshold is a floor to reach, not a wall to stop at). Default
    /// 0.05: after convergence a Physarum network holds O(1)
    /// conductivity along the flow corridor while decayed edges fall
    /// toward 0, so 5% of unit conductivity separates the carriers
    /// from the dead edges whatever parameter scale the solver ran at.
    [[nodiscard]] static bool alive_edge(
        float conductivity, float threshold = 0.05f) noexcept {
        return conductivity >= threshold;
    }

    /// §4.4 particle advance: move an edge parameter t ∈ [0,1) by
    /// speed·dt (edge-lengths per second × seconds), wrapping modulo 1
    /// so a dot that reaches the downstream node re-enters at the
    /// upstream one. A negative dt (a stalled or rewound frame
    /// clock) freezes the particle instead of running it backwards.
    [[nodiscard]] static float particle_step(float pos, float speed,
                                            float dt) noexcept {
        const float step = speed * (dt < 0.0f ? 0.0f : dt);
        return std::fmod(pos + step, 1.0f);
    }

    // -- Phase-10 replay insertion opacity (inline: exercised GUI-less) --

    /// Phase-10 opacity floor: CH scores are strictly > 0 but
    /// unbounded above, and score/(1+score) collapses toward 0 as the
    /// score does — the floor keeps a barely-endorsed link visible on
    /// the canvas at all.
    static constexpr float kInsertAlphaFloor = 0.15f;

    /// Phase-10 fade window: 0.2 s of ENGINE time. The replay clock is
    /// the engine's own µs context clock (the events' timestamps are
    /// on it), so the fade crosses the same 200 ms the live view
    /// would.
    static constexpr uint64_t kInsertFadeUs = 200'000;

    /// Phase 10 (§5.5 deliverable 1): the opacity of one replayed
    /// event-inserted link — clamp(score/(1+score), floor, 1) ×
    /// fade, where fade = clamp((head_us − event_us)/fade_us, 0, 1)
    /// with head_us <= event_us reading 0 (the play head has not
    /// reached the insertion yet) and a zero window reading 1 (the
    /// fade is instant — the alive_edge defaulted-parameter precedent
    /// for the window). The score term is the exact complement of
    /// the engine's own score → length map (length = 1/(1+score),
    /// CannistraciHebb.cpp: higher score = shorter semantic length),
    /// so higher score = more opaque — monotone, saturating at 1
    /// the way the score itself does instead of clamping there. A
    /// non-finite score reads as the floor, and so does any other
    /// corrupt non-positive one (the score → 0⁺ limit already lands
    /// on the floor, and a negative must never render MORE opaque
    /// than a real score) — never a NaN alpha on the draw list.
    [[nodiscard]] static float insert_opacity(
        float score, uint64_t head_us, uint64_t event_us,
        uint64_t fade_us = kInsertFadeUs) noexcept {
        float opaque;
        if (!std::isfinite(score) || score <= 0.0f) {
            opaque = kInsertAlphaFloor;
        } else {
            opaque = std::clamp(score / (1.0f + score),
                                 kInsertAlphaFloor, 1.0f);
        }
        float fade;
        if (head_us <= event_us) {
            fade = 0.0f;
        } else if (fade_us == 0) {
            fade = 1.0f;
        } else {
            const double elapsed = static_cast<double>(head_us) -
                                 static_cast<double>(event_us);
            fade = static_cast<float>(std::clamp(
                elapsed / static_cast<double>(fade_us), 0.0, 1.0));
        }
        return opaque * fade;
    }

    [[nodiscard]] const Options& options() const noexcept { return options_; }
    void set_options(const Options& o) noexcept { options_ = o; }

private:
    [[nodiscard]] static apeiron::ui::Color lerp_color(
        const apeiron::ui::Color& a, const apeiron::ui::Color& b,
        float u) noexcept {
        const auto lerp = [u](uint8_t ca, uint8_t cb) {
            return static_cast<uint8_t>(
                static_cast<float>(ca) +
                (static_cast<float>(cb) - static_cast<float>(ca)) * u);
        };
        return apeiron::ui::Color{lerp(a.r, b.r), lerp(a.g, b.g),
                                 lerp(a.b, b.b)};
    }

    /// §4.1.4 per-feature blend tracks (render() is const, so the
    /// in-flight LOD fade is mutable state owned by the renderer; the
    /// feature zooms through at most one retarget per frame).
    enum class LodFeature : uint8_t {
        Blobs, Dots, Graph, Labels, Rich,
    };
    static constexpr std::size_t kLodFeatureCount = 5;

    struct BlendTrack {
        float value = 0.0f;   ///< current blended weight
        float start = 0.0f;   ///< weight when the retarget began
        float target = 0.0f;  ///< band membership (0 or 1)
        uint32_t elapsed = 0;  ///< blend steps taken since the retarget
    };

    /// Advance the LOD blend tracks toward the current band (one step per
    /// render() call); returns the blended feature weights through the
    /// mutable tracks. Defined in GraphRenderer.cpp (stateful, not
    /// header-pure).
    void step_lod_blend_(float zoom) const;

    Options options_;
    mutable std::array<BlendTrack, kLodFeatureCount> lod_blend_{};
    mutable bool lod_blend_init_ = false;

    /// §4.4 flow-particle phases, one per snapshot edge, lazily sized on
    /// first overlay use and seeded with a golden-ratio stagger (frac
    /// of φ·index) so the dots never march in lockstep. render() is
    /// const, so — like the LOD blend tracks — the phase vector is
    /// mutable renderer-owned state: it advances only while an
    /// overlay is on screen and freezes across fade gaps, so a new
    /// solve's flow resumes mid-river instead of snapping back to the
    /// seed phases.
    mutable std::vector<float> particle_pos_;
};

} // namespace apeiron::viz
