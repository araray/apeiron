// src/viz/Camera2D.cpp
// ============================================================================
// Apeiron — Camera2D implementation (viz spec §4.1.3)
// ============================================================================

#include "apeiron/viz/Camera2D.hpp"

#include "apeiron/core/GraphSnapshot.hpp"

#include <algorithm>
#include <cmath>

namespace apeiron::viz {

namespace {

/// Smoothstep easing in [0, 1] (the animated fly-to curve).
float smoothstep(float t) noexcept {
    t = std::clamp(t, 0.0f, 1.0f);
    return t * t * (3.0f - 2.0f * t);
}

float lerp(float a, float b, float t) noexcept {
    return a + (b - a) * t;
}

/// The shared fit core behind fit_to_bounds and fit_nodes: center on the
/// bbox midpoint, then zoom so the bbox fills the usable viewport
/// region (tight axis wins). Degenerate bounds (a single point) fall
/// back to a 1-unit extent, so the zoom clamp decides instead of a
/// division by zero. `usable_w/h` are the viewport dimensions already
/// reduced by the padding; the caller clamps the resulting zoom.
struct FitCore {
    float center_x = 0.0f;
    float center_y = 0.0f;
    float zoom     = 1.0f;
};

[[nodiscard]] FitCore fit_core(float min_x, float min_y, float max_x, float max_y,
                            float usable_w, float usable_h) noexcept {
    const float half_w = (max_x - min_x) * 0.5f;
    const float half_h = (max_y - min_y) * 0.5f;
    const float eff_w = half_w > 0.0f ? half_w : 1.0f;
    const float eff_h = half_h > 0.0f ? half_h : 1.0f;
    return FitCore{min_x + half_w, min_y + half_h,
                  std::min(usable_w * 0.5f / eff_w,
                           usable_h * 0.5f / eff_h)};
}

} // namespace

Vec2 Camera2D::world_to_screen(float wx, float wy,
                              Vec2 viewport_size) const noexcept {
    return Vec2{
        (wx - center_x) * zoom + viewport_size.x * 0.5f,
        (wy - center_y) * zoom + viewport_size.y * 0.5f,
    };
}

Vec2 Camera2D::screen_to_world(float sx, float sy,
                              Vec2 viewport_size) const noexcept {
    // zoom is kept in [min_zoom, max_zoom] with min_zoom > 0, so the
    // division is always safe.
    return Vec2{
        (sx - viewport_size.x * 0.5f) / zoom + center_x,
        (sy - viewport_size.y * 0.5f) / zoom + center_y,
    };
}

void Camera2D::pan_by(float screen_dx, float screen_dy) noexcept {
    cancel_animation();
    center_x -= screen_dx / zoom;
    center_y -= screen_dy / zoom;
}

float Camera2D::clamp_zoom(float z) const noexcept {
    return std::clamp(z, min_zoom, max_zoom);
}

void Camera2D::zoom_at(float factor, float anchor_sx, float anchor_sy,
                      Vec2 viewport_size) noexcept {
    // World point under the anchor must stay under the anchor after the
    // zoom changes — solve for the center that keeps it there.
    cancel_animation();
    const Vec2 anchor_world =
        screen_to_world(anchor_sx, anchor_sy, viewport_size);
    zoom = clamp_zoom(zoom * factor);
    center_x = anchor_world.x - (anchor_sx - viewport_size.x * 0.5f) / zoom;
    center_y = anchor_world.y - (anchor_sy - viewport_size.y * 0.5f) / zoom;
}

void Camera2D::animate_to(float target_x, float target_y, float target_zoom,
                          uint32_t frames) noexcept {
    if (reduce_motion) {
        center_x = target_x;
        center_y = target_y;
        zoom = clamp_zoom(target_zoom);
        anim_frames_ = 0;
        return;
    }
    anim_start_x_ = center_x;
    anim_start_y_ = center_y;
    anim_start_zoom_ = zoom;
    anim_target_x_ = target_x;
    anim_target_y_ = target_y;
    anim_target_zoom_ = clamp_zoom(target_zoom);
    anim_total_ = frames == 0 ? 1 : frames;
    anim_elapsed_ = 0;
    anim_frames_ = anim_total_;
}

void Camera2D::step_animation() noexcept {
    if (anim_frames_ == 0) return;
    ++anim_elapsed_;
    if (anim_elapsed_ >= anim_total_) {
        // Land exactly on the target.
        center_x = anim_target_x_;
        center_y = anim_target_y_;
        zoom = anim_target_zoom_;
        anim_frames_ = 0;
        return;
    }
    const float t =
        smoothstep(static_cast<float>(anim_elapsed_) /
                  static_cast<float>(anim_total_));
    center_x = lerp(anim_start_x_, anim_target_x_, t);
    center_y = lerp(anim_start_y_, anim_target_y_, t);
    zoom = lerp(anim_start_zoom_, anim_target_zoom_, t);
}

void Camera2D::fit_to_bounds(float min_x, float min_y, float max_x, float max_y,
                             Vec2 viewport_size, float padding) noexcept {
    // Fractional padding (0.1 leaves 10% of each viewport axis as
    // margin): clamped to [0, 0.45], with the usable share floored
    // at 0.1.
    const float usable = std::clamp(
        1.0f - 2.0f * std::clamp(padding, 0.0f, 0.45f), 0.1f, 1.0f);
    const FitCore fit = fit_core(min_x, min_y, max_x, max_y,
                              viewport_size.x * usable,
                              viewport_size.y * usable);
    center_x = fit.center_x;
    center_y = fit.center_y;
    zoom = clamp_zoom(fit.zoom);
}

Camera2D Camera2D::fit_nodes(const core::GraphSnapshot& snap,
                            const std::vector<uint32_t>& node_ids,
                            float viewport_w, float viewport_h,
                            float padding) const noexcept {
    if (node_ids.empty()) {
        return *this;
    }

    // Bounding box of the subset's snapshot positions; ids beyond the
    // node count are corrupt (the snapshot convention) and skipped.
    const auto count = static_cast<uint32_t>(snap.nodes.size());
    bool any = false;
    float min_x = 0.0f, min_y = 0.0f;
    float max_x = 0.0f, max_y = 0.0f;
    for (const uint32_t id : node_ids) {
        if (id >= count) continue;
        const auto& node = snap.nodes[id];
        if (!any) {
            min_x = max_x = node.pos_x;
            min_y = max_y = node.pos_y;
            any = true;
            continue;
        }
        min_x = std::min(min_x, node.pos_x);
        min_y = std::min(min_y, node.pos_y);
        max_x = std::max(max_x, node.pos_x);
        max_y = std::max(max_y, node.pos_y);
    }
    if (!any) {
        return *this;
    }

    // Pixel padding, clamped the same way as the fractional path: at most
    // 45% of an axis, with the usable region floored at 10% of it.
    const float pad_x = std::clamp(padding, 0.0f, 0.45f * viewport_w);
    const float pad_y = std::clamp(padding, 0.0f, 0.45f * viewport_h);
    const float usable_w =
        std::max(viewport_w - 2.0f * pad_x, 0.1f * viewport_w);
    const float usable_h =
        std::max(viewport_h - 2.0f * pad_y, 0.1f * viewport_h);

    const FitCore fit = fit_core(min_x, min_y, max_x, max_y, usable_w, usable_h);
    Camera2D fitted = *this;
    fitted.center_x = fit.center_x;
    fitted.center_y = fit.center_y;
    fitted.zoom = clamp_zoom(fit.zoom);
    // A fresh fit replaces any in-flight flight, so assigning the result
    // sticks instead of being flown away on the next step.
    fitted.cancel_animation();
    return fitted;
}

} // namespace apeiron::viz
