// include/apeiron/viz/Camera2D.hpp
// ============================================================================
// Apeiron — Camera2D (viz spec §4.1.3)
// ============================================================================
//
// The graph canvas camera: world-center + zoom, with cursor-anchored zoom
// (the Google Maps / Figma model — the point under the mouse stays fixed
// while zooming) and animated fly-to.
//
// Deliberately ImGui-free: the spec's sketch used ImVec2, but CI builds the
// suite with APEIRON_BUILD_VIZ=OFF (spec §10.3 — no GPU in CI), and the
// camera round-trip test must run everywhere. GraphRenderer converts
// between ImVec2 and these floats at the ImGui boundary, so the pure
// math stays linkable against apeiron_core alone.
//
// ============================================================================

#pragma once

#include <cstdint>
#include <vector>

namespace apeiron::core {
struct GraphSnapshot;
}

namespace apeiron::viz {

/// Minimal 2-D point (screen or world space).
struct Vec2 {
    float x = 0.0f;
    float y = 0.0f;

    friend bool operator==(const Vec2& a, const Vec2& b) noexcept {
        return a.x == b.x && a.y == b.y;
    }
};

/// Pan/zoom camera for the 2-D graph canvas.
class Camera2D {
public:
    // -- State (spec §4.1.3 defaults) ---------------------------------------
    float center_x   = 0.0f;   ///< World-space center X
    float center_y   = 0.0f;   ///< World-space center Y
    float zoom       = 1.0f;   ///< Zoom factor (pixels per world unit)
    float min_zoom   = 0.01f;  ///< Minimum zoom (overview)
    float max_zoom   = 100.0f; ///< Maximum zoom (single-node)
    float zoom_speed  = 0.15f;  ///< Per-scroll-tick zoom factor (app-side)
    /// No-motion mode (spec v1.1 "Visual language"): animate_to() jumps to
    /// its target at once instead of easing over frames.
    bool  reduce_motion = false;

    // -- Transforms ----------------------------------------------------------
    //
    // world→screen: screen = (world − center) · zoom + viewport/2
    // screen→world is the exact inverse (picking relies on the round-trip).

    [[nodiscard]] Vec2 world_to_screen(float wx, float wy,
                                      Vec2 viewport_size) const noexcept;
    [[nodiscard]] Vec2 screen_to_world(float sx, float sy,
                                       Vec2 viewport_size) const noexcept;

    // -- Input handlers -------------------------------------------------------
    //
    // Drag deltas arrive in screen pixels; dragging the content by +dx
    // moves the world center by −dx/zoom.
    void pan_by(float screen_dx, float screen_dy) noexcept;

    /// Zoom by `factor`, keeping the world point under the screen anchor
    /// (the cursor) fixed. `factor` > 1 zooms in. The zoom is clamped
    /// to [min_zoom, max_zoom]; a clamped zoom still re-anchors, so the
    /// content under the cursor never slides.
    void zoom_at(float factor, float anchor_sx, float anchor_sy,
                 Vec2 viewport_size) noexcept;

    // -- Animated fly-to -----------------------------------------------------
    //
    // animate_to() records a target; the app calls step_animation() once
    // per frame until animating() turns false. Easing is smoothstep over
    // `frames` frames; the last step lands exactly on the target.

    void animate_to(float target_x, float target_y, float target_zoom,
                    uint32_t frames = 30) noexcept;
    void step_animation() noexcept;
    [[nodiscard]] bool animating() const noexcept { return anim_frames_ > 0; }

    /// Reset any in-flight animation (next pan/zoom cancels it).
    void cancel_animation() noexcept { anim_frames_ = 0; }

    // -- Fit ------------------------------------------------------------------
    //
    // Center + zoom so [min,max] bounds fill the viewport with `padding`
    // (a 0.1 padding leaves 10% margin on every side). Degenerate
    // bounds (a single point) fall back to the zoom clamp, never NaN.
    void fit_to_bounds(float min_x, float min_y, float max_x, float max_y,
                       Vec2 viewport_size, float padding = 0.1f) noexcept;

    // -- Subset fit (§4.1.5 double-click fit) ---------------------------------
    //
    // A camera framed on exactly the given node subset: the bounding box
    // of those nodes' snapshot positions, centered and zoomed by the
    // same math and clamps as fit_to_bounds, with `padding` in screen
    // pixels this time. Returns a fitted COPY — *this is untouched — so
    // the app can either assign the result (snap onto the subset) or
    // animate_to() its center/zoom (fly there). The fitted copy has any
    // in-flight animation cancelled, so assigning it sticks; the no-op
    // paths below return *this verbatim, animation state included.
    //
    // node_ids index snap.nodes (the snapshot id convention); ids beyond
    // the node count are corrupt and skipped. An empty list — or one
    // with no valid ids — changes nothing.
    [[nodiscard]] Camera2D fit_nodes(const core::GraphSnapshot& snap,
                                    const std::vector<uint32_t>& node_ids,
                                    float viewport_w, float viewport_h,
                                    float padding = 20.0f) const noexcept;

private:
    // In-flight animation: lerp from the recorded start to the target.
    float anim_start_x_ = 0.0f;
    float anim_start_y_ = 0.0f;
    float anim_start_zoom_ = 1.0f;
    float anim_target_x_ = 0.0f;
    float anim_target_y_ = 0.0f;
    float anim_target_zoom_ = 1.0f;
    uint32_t anim_frames_ = 0;      ///< 0 = idle; N → N steps remain
    uint32_t anim_elapsed_ = 0;    ///< steps taken of the current flight
    uint32_t anim_total_ = 1;     ///< total steps of the current flight

    [[nodiscard]] float clamp_zoom(float z) const noexcept;
};

} // namespace apeiron::viz
