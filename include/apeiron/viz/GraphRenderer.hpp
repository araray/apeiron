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
    void render(ImDrawList* dl, const core::GraphSnapshot& snap,
               const Camera2D& camera, float origin_x, float origin_y,
               float viewport_w, float viewport_h,
               uint32_t selected = UINT32_MAX,
               uint32_t hovered = UINT32_MAX) const;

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
    /// draw calls. Fully explicit, no default arguments (the `= {}`
    /// struct rule above does not reach a plain pointer, but the panel
    /// wiring states its highlight plainly either way).
    void render(ImDrawList* dl, const core::GraphSnapshot& snap,
               const Camera2D& camera, float origin_x, float origin_y,
               float viewport_w, float viewport_h, uint32_t selected,
               uint32_t hovered, const FeatureHighlight* highlight) const;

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
};

} // namespace apeiron::viz
