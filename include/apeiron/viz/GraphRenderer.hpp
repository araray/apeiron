// include/apeiron/viz/GraphRenderer.hpp
// ============================================================================
// Apeiron — GraphRenderer (viz spec §4.1)
// ============================================================================
//
// Draws a core::GraphSnapshot onto an ImGui ImDrawList: nodes as filled
// circles colored by community (the golden-ratio hue walk shared with the
// Braille renderer), radius by degree, and edges styled per EdgeType
// (color table §4.1.2; dashed for hallucinated links; Physarum width by
// conductivity). Edge draw order follows the spec: later types on top.
//
// The header stays ImGui-free (ImDrawList is only forward-declared; all
// viewport/cursor values are plain floats) so the viz-core seams compile
// without SDL3/ImGui; GraphRenderer.cpp is the only TU that includes
// <imgui.h> here.
//
// ============================================================================

#pragma once

#include "apeiron/core/GraphSnapshot.hpp"
#include "apeiron/viz/Camera2D.hpp"

#include <cstdint>

struct ImDrawList;

namespace apeiron::viz {

class GraphRenderer {
public:
    struct Options {
        /// Node radius: r = base_radius + log2(1 + degree) * radius_scale
        /// (spec §4.1.1 "Degree → Radius").
        float base_radius     = 4.0f;
        float radius_scale     = 1.6f;
        /// Border width: 2 px normal, 4 px selected (§4.1.1).
        float border_width    = 2.0f;
        float selected_border = 4.0f;
        /// Labels appear only above this zoom (§4.1.4 semantic zoom; the
        /// 8c MVP keeps the constant — the full LOD ladder lands with the
        /// wave).
        float label_zoom_threshold = 2.0f;
        /// Hallucinated-link dash rhythm (§4.1.2: 4 px dash, 2 px gap).
        float dash_length     = 4.0f;
        float dash_gap        = 2.0f;
    };

    /// Render the snapshot into `dl`. `origin_x/y` + `viewport_w/h` are
    /// the canvas region in screen coordinates (the whole window for the
    /// 8c MVP). `selected`/`hovered` are graph node ids
    /// (UINT32_MAX = none).
    void render(ImDrawList* dl, const core::GraphSnapshot& snap,
               const Camera2D& camera, float origin_x, float origin_y,
               float viewport_w, float viewport_h,
               uint32_t selected = UINT32_MAX,
               uint32_t hovered = UINT32_MAX) const;

    /// Topmost node whose screen-space distance from (sx, sy) is within
    /// its rendered radius (+2 px slop); UINT32_MAX when none.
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

    /// The node's rendered radius in world units (shared by render and
    /// pick so the two can never disagree).
    [[nodiscard]] static float node_radius(
        const core::GraphSnapshot::Node& node, const Options& options);

    [[nodiscard]] const Options& options() const noexcept { return options_; }
    void set_options(const Options& o) noexcept { options_ = o; }

private:
    Options options_;
};

} // namespace apeiron::viz
