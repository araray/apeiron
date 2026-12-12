// ============================================================================
// Apeiron — Camera2D tests (viz spec §4.1.3)
// ============================================================================
//
// The camera is the viz-core seam that must stay ImGui-free (CI builds viz
// OFF, spec §10.3), so these run in every suite. Coverage:
//   - center mapping + the world→screen→world round-trip identity
//     (the spec's named camera test)
//   - cursor-anchored zoom (the world point under the cursor is fixed)
//   - pan, zoom clamping, fit-to-bounds (incl. degenerate bounds)
//   - animated fly-to: reaches the target in exactly N steps
//
// ============================================================================

#include "apeiron/Apeiron.hpp"

#include <gtest/gtest.h>

#include <cmath>

using namespace apeiron;
using apeiron::viz::Camera2D;
using apeiron::viz::Vec2;

namespace {

constexpr Vec2 kViewport{800.0f, 600.0f};

void expect_vec2_eq(const Vec2& a, const Vec2& b) {
    EXPECT_FLOAT_EQ(a.x, b.x);
    EXPECT_FLOAT_EQ(a.y, b.y);
}

} // namespace

TEST(Camera2D, CenterMapsToViewportCenter) {
    Camera2D cam;
    cam.center_x = 42.0f;
    cam.center_y = -7.5f;
    const auto s = cam.world_to_screen(42.0f, -7.5f, kViewport);
    EXPECT_FLOAT_EQ(s.x, kViewport.x * 0.5f);
    EXPECT_FLOAT_EQ(s.y, kViewport.y * 0.5f);
}

TEST(Camera2D, ScreenToWorldOfViewportCenterIsCameraCenter) {
    Camera2D cam;
    cam.center_x = 13.0f;
    cam.center_y = 71.0f;
    cam.zoom = 3.5f;
    const auto w =
        cam.screen_to_world(400.0f, 300.0f, kViewport);
    EXPECT_FLOAT_EQ(w.x, cam.center_x);
    EXPECT_FLOAT_EQ(w.y, cam.center_y);
}

// The spec's named test: world→screen→world = identity, across zooms
// (including below-1 sub-pixel zooms) and off-center cameras.
TEST(Camera2D, WorldScreenRoundTripIsIdentity) {
    struct Case { float cx, cy, zoom, wx, wy; };
    const Case cases[] = {
        {0.0f, 0.0f, 1.0f, 0.0f, 0.0f},
        {0.0f, 0.0f, 1.0f, 123.4f, -55.6f},
        {10.0f, -20.0f, 2.5f, -300.0f, 900.0f},
        {-1000.0f, 1000.0f, 0.031f, 50000.0f, -50000.0f},
        {7.0f, 8.0f, 17.2f, -1.0f, 2.0f},
        {0.0f, 0.0f, 0.01f, 1e6f, 1e6f},
    };
    for (const auto& c : cases) {
        Camera2D cam;
        cam.center_x = c.cx;
        cam.center_y = c.cy;
        cam.zoom = c.zoom;
        const auto s = cam.world_to_screen(c.wx, c.wy, kViewport);
        const auto w = cam.screen_to_world(s.x, s.y, kViewport);
        EXPECT_FLOAT_EQ(w.x, c.wx);
        EXPECT_FLOAT_EQ(w.y, c.wy);
    }
}

TEST(Camera2D, ZoomAtKeepsCursorPointFixed) {
    Camera2D cam;
    cam.center_x = 100.0f;
    cam.center_y = 100.0f;
    cam.zoom = 1.0f;
    const float anchor_x = 613.0f;
    const float anchor_y = 141.0f;
    const auto before =
        cam.screen_to_world(anchor_x, anchor_y, kViewport);

    cam.zoom_at(1.25f, anchor_x, anchor_y, kViewport);
    cam.zoom_at(0.8f, anchor_x, anchor_y, kViewport);
    cam.zoom_at(3.0f, anchor_x, anchor_y, kViewport);

    const auto after =
        cam.screen_to_world(anchor_x, anchor_y, kViewport);
    EXPECT_FLOAT_EQ(after.x, before.x);
    EXPECT_FLOAT_EQ(after.y, before.y);
}

TEST(Camera2D, ZoomIsClamped) {
    Camera2D cam;
    cam.max_zoom = 100.0f;
    cam.min_zoom = 0.01f;
    for (int i = 0; i < 40; ++i) {
        cam.zoom_at(10.0f, 400.0f, 300.0f, kViewport);
    }
    EXPECT_FLOAT_EQ(cam.zoom, cam.max_zoom);
    for (int i = 0; i < 40; ++i) {
        cam.zoom_at(0.1f, 400.0f, 300.0f, kViewport);
    }
    EXPECT_FLOAT_EQ(cam.zoom, cam.min_zoom);
}

TEST(Camera2D, ClampedZoomStillAnchors) {
    // A zoom request that clamps must not slide the content either.
    Camera2D cam;
    cam.zoom = cam.max_zoom;  // already at the ceiling
    const float ax = 500.0f;
    const float ay = 200.0f;
    const auto before = cam.screen_to_world(ax, ay, kViewport);
    cam.zoom_at(2.0f, ax, ay, kViewport);
    const auto after = cam.screen_to_world(ax, ay, kViewport);
    expect_vec2_eq(before, after);
}

TEST(Camera2D, PanByShiftsCenter) {
    Camera2D cam;
    cam.zoom = 4.0f;
    cam.pan_by(80.0f, -40.0f);
    EXPECT_FLOAT_EQ(cam.center_x, -20.0f);
    EXPECT_FLOAT_EQ(cam.center_y, 10.0f);
}

TEST(Camera2D, FitToBoundsShowsEverything) {
    Camera2D cam;
    const float min_x = -100.0f, min_y = -50.0f;
    const float max_x = 300.0f, max_y = 150.0f;
    cam.fit_to_bounds(min_x, min_y, max_x, max_y, kViewport, 0.1f);

    // All four corners land inside the viewport (10% padding leaves margin).
    const Vec2 tl = cam.world_to_screen(min_x, min_y, kViewport);
    const Vec2 br = cam.world_to_screen(max_x, max_y, kViewport);
    EXPECT_GT(tl.x, 0.0f);
    EXPECT_GT(tl.y, 0.0f);
    EXPECT_LT(br.x, kViewport.x);
    EXPECT_LT(br.y, kViewport.y);

    // Center of the bounds maps to the center of the viewport.
    const Vec2 mid = cam.world_to_screen(100.0f, 50.0f, kViewport);
    EXPECT_FLOAT_EQ(mid.x, kViewport.x * 0.5f);
    EXPECT_FLOAT_EQ(mid.y, kViewport.y * 0.5f);
}

TEST(Camera2D, FitDegenerateBoundsIsSafe) {
    Camera2D cam;
    cam.fit_to_bounds(5.0f, 5.0f, 5.0f, 5.0f, kViewport, 0.1f);
    EXPECT_FALSE(std::isnan(cam.zoom));
    EXPECT_FALSE(std::isnan(cam.center_x));
    EXPECT_LE(cam.zoom, cam.max_zoom);
    EXPECT_GE(cam.zoom, cam.min_zoom);
    EXPECT_FLOAT_EQ(cam.center_x, 5.0f);
    EXPECT_FLOAT_EQ(cam.center_y, 5.0f);
}

TEST(Camera2D, FitRespectsZoomClamp) {
    Camera2D cam;
    cam.max_zoom = 10.0f;
    // Huge viewport vs tiny bounds would fit at zoom 1000+ — clamped.
    cam.fit_to_bounds(-1.0f, -1.0f, 1.0f, 1.0f, kViewport, 0.1f);
    EXPECT_FLOAT_EQ(cam.zoom, cam.max_zoom);
}

TEST(Camera2D, AnimateToReachesTargetInExactFrames) {
    Camera2D cam;
    cam.center_x = 0.0f;
    cam.center_y = 0.0f;
    cam.zoom = 1.0f;

    cam.animate_to(100.0f, -50.0f, 8.0f, 10);
    EXPECT_TRUE(cam.animating());
    for (uint32_t i = 0; i < 10; ++i) {
        cam.step_animation();
    }
    EXPECT_FALSE(cam.animating());
    EXPECT_FLOAT_EQ(cam.center_x, 100.0f);
    EXPECT_FLOAT_EQ(cam.center_y, -50.0f);
    EXPECT_FLOAT_EQ(cam.zoom, 8.0f);

    // Extra steps after landing are harmless no-ops.
    cam.step_animation();
    EXPECT_FLOAT_EQ(cam.center_x, 100.0f);
}

TEST(Camera2D, PanCancelsAnimation) {
    Camera2D cam;
    cam.animate_to(100.0f, 0.0f, 5.0f, 50);
    ASSERT_TRUE(cam.animating());
    cam.pan_by(10.0f, 0.0f);
    EXPECT_FALSE(cam.animating());
}
