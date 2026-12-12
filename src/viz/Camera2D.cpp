// src/viz/Camera2D.cpp
// ============================================================================
// Apeiron — Camera2D implementation (viz spec §4.1.3)
// ============================================================================

#include "apeiron/viz/Camera2D.hpp"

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
    const float half_w = (max_x - min_x) * 0.5f;
    const float half_h = (max_y - min_y) * 0.5f;
    center_x = min_x + half_w;
    center_y = min_y + half_h;

    // Degenerate bounds (single point / empty): keep the zoom clamp
    // decision rather than divide by zero.
    const float eff_w = half_w > 0.0f ? half_w : 1.0f;
    const float eff_h = half_h > 0.0f ? half_h : 1.0f;
    const float usable = std::clamp(1.0f - 2.0f * std::clamp(padding, 0.0f, 0.45f),
                                0.1f, 1.0f);
    const float fit_w = viewport_size.x * 0.5f * usable / eff_w;
    const float fit_h = viewport_size.y * 0.5f * usable / eff_h;
    zoom = clamp_zoom(std::min(fit_w, fit_h));
}

} // namespace apeiron::viz
