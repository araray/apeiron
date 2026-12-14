// ============================================================================
// Apeiron — Camera2D tests (viz spec §4.1.3)
// ============================================================================
//
// The camera is the viz-core seam that must stay ImGui-free (CI builds viz
// OFF, spec §10.3), so these run in every suite. Coverage:
//   - center mapping + the world→screen→world round-trip identity
//     (the spec's named camera test)
//   - cursor-anchored zoom (the world point under the cursor is fixed)
//     in both directions, zoom-in and zoom-out
//   - pan, zoom clamping, fit-to-bounds (incl. degenerate bounds and
//     the padding clamp)
//   - animated fly-to: reaches the target in exactly N steps, clamps
//     the zoom target, the frames=0 one-step contract, symmetric
//     smoothstep easing, cancel-by-input (pan and zoom_at), and the
//     idle no-op contract (the app steps once per frame unconditionally)
//   - fit_nodes (§4.1.5 subset framing): anchors the subset centroid,
//     shares the fit_to_bounds core (proved by the zero-padding
//     equivalence), respects the padding and zoom clamps, and no-ops
//     on empty or all-corrupt id lists
//   - neighborhood_2hop (§4.1.5 double-click fit, LensControls.hpp):
//     seed + both rings on a hand-built snapshot, undirected with
//     dedup, corrupt edges and corrupt seeds skipped
//
// ============================================================================

#include "apeiron/Apeiron.hpp"
// The umbrella pulls Camera2D but not the lens header; include it
// directly (header-only here: the inline neighborhood_2hop, no
// apeiron_viz symbols, so this links in GUI-less trees).
#include "apeiron/viz/LensControls.hpp"

#include <gtest/gtest.h>

#include <cmath>
#include <vector>

using namespace apeiron;
using apeiron::core::GraphSnapshot;
using apeiron::viz::Camera2D;
using apeiron::viz::Vec2;
using apeiron::viz::neighborhood_2hop;

namespace {

constexpr Vec2 kViewport{800.0f, 600.0f};

void expect_vec2_eq(const Vec2& a, const Vec2& b) {
    EXPECT_FLOAT_EQ(a.x, b.x);
    EXPECT_FLOAT_EQ(a.y, b.y);
}

GraphSnapshot::Node snap_node(uint32_t id, float x, float y) {
    GraphSnapshot::Node node{};
    node.id = id;
    node.community = 0;
    node.sheaf_score = 0.0f;
    node.pos_x = x;
    node.pos_y = y;
    node.degree = 0;
    return node;
}

GraphSnapshot::Edge snap_edge(uint32_t source, uint32_t target) {
    return GraphSnapshot::Edge{source, target, 1.0f, 0.0f, 0.0f,
                              static_cast<uint8_t>(core::EdgeType::Original)};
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

// Zoom-out (factor < 1) anchors like zoom-in: the world point under the
// cursor stays put on every step while the zoom shrinks toward the
// floor. Halvings stay exact in float, so the final zoom is bit-exact.
TEST(Camera2D, ZoomOutStillAnchors) {
    Camera2D cam;
    cam.center_x = 100.0f;
    cam.center_y = 100.0f;
    cam.zoom = 50.0f;
    const float ax = 613.0f;
    const float ay = 141.0f;
    const Vec2 before = cam.screen_to_world(ax, ay, kViewport);
    for (int i = 0; i < 10; ++i) {
        cam.zoom_at(0.5f, ax, ay, kViewport);
        const Vec2 under = cam.screen_to_world(ax, ay, kViewport);
        // The anchor survives each step up to float rounding of the
        // solve (world units at this zoom are sub-pixel).
        EXPECT_NEAR(under.x, before.x, 1e-3f);
        EXPECT_NEAR(under.y, before.y, 1e-3f);
    }
    EXPECT_FLOAT_EQ(cam.zoom, 50.0f / 1024.0f);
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

// fit_to_bounds clamps padding into [0, 0.45] before computing the usable
// fraction, which itself floors at 0.1: padding at the 0.45 ceiling, an
// absurd 0.5 and any value beyond all produce the identical fit, while
// padding 0 (or negative) fits the tighter axis edge-to-edge.
TEST(Camera2D, FitPaddingIsClamped) {
    const float min_x = -100.0f, min_y = -50.0f;
    const float max_x = 300.0f, max_y = 150.0f;

    Camera2D at_ceiling;
    at_ceiling.fit_to_bounds(min_x, min_y, max_x, max_y, kViewport, 0.45f);
    Camera2D beyond;
    beyond.fit_to_bounds(min_x, min_y, max_x, max_y, kViewport, 0.5f);
    // usable bottoms out at 0.1: fit = (800/2) * 0.1 / 200 = 0.2.
    EXPECT_FLOAT_EQ(at_ceiling.zoom, 0.2f);
    EXPECT_FLOAT_EQ(beyond.zoom, at_ceiling.zoom);

    // Negative padding clamps to 0 → usable 1 → the width axis (the
    // tighter one) fills the viewport exactly.
    Camera2D tight;
    tight.fit_to_bounds(min_x, min_y, max_x, max_y, kViewport, -1.0f);
    EXPECT_FLOAT_EQ(tight.zoom, 2.0f);
    const Vec2 tl = tight.world_to_screen(min_x, min_y, kViewport);
    const Vec2 br = tight.world_to_screen(max_x, max_y, kViewport);
    EXPECT_FLOAT_EQ(tl.x, 0.0f);
    EXPECT_FLOAT_EQ(br.x, kViewport.x);
    EXPECT_GE(tl.y, 0.0f);
    EXPECT_LE(br.y, kViewport.y);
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

// The app steps the camera once per frame unconditionally, so stepping a
// camera that was never given a flight must be a no-op.
TEST(Camera2D, StepAnimationOnIdleCameraIsNoOp) {
    Camera2D cam;
    cam.center_x = 5.0f;
    cam.center_y = -2.0f;
    cam.zoom = 2.0f;
    EXPECT_FALSE(cam.animating());
    cam.step_animation();
    EXPECT_FALSE(cam.animating());
    EXPECT_FLOAT_EQ(cam.center_x, 5.0f);
    EXPECT_FLOAT_EQ(cam.center_y, -2.0f);
    EXPECT_FLOAT_EQ(cam.zoom, 2.0f);
}

// The actual frames=0 contract: the implementation maps a zero frame count
// to a single-step flight (anim_total_ = frames==0 ? 1 : frames), so
// animate_to(..., 0) is NOT a no-op — it is a one-step jump that still
// animates() and still lands exactly on the target.
TEST(Camera2D, AnimateToFramesZeroLandsInOneStep) {
    Camera2D cam;
    cam.animate_to(100.0f, -50.0f, 8.0f, 0);
    EXPECT_TRUE(cam.animating());
    cam.step_animation();
    EXPECT_FALSE(cam.animating());
    EXPECT_FLOAT_EQ(cam.center_x, 100.0f);
    EXPECT_FLOAT_EQ(cam.center_y, -50.0f);
    EXPECT_FLOAT_EQ(cam.zoom, 8.0f);
}

// animate_to clamps the zoom target when recording it: a request beyond
// max_zoom flies to (and lands on) the ceiling — never past it — and a
// request below the floor lands on min_zoom. The centers land exactly
// either way.
TEST(Camera2D, AnimateToClampsZoomTarget) {
    Camera2D cam;
    cam.animate_to(10.0f, 20.0f, 500.0f, 10);
    for (uint32_t i = 0; i < 10; ++i) {
        cam.step_animation();
        EXPECT_LE(cam.zoom, cam.max_zoom);  // lerping toward 100, not 500
    }
    EXPECT_FALSE(cam.animating());
    EXPECT_FLOAT_EQ(cam.zoom, cam.max_zoom);
    EXPECT_FLOAT_EQ(cam.center_x, 10.0f);
    EXPECT_FLOAT_EQ(cam.center_y, 20.0f);

    cam.animate_to(-10.0f, -20.0f, 0.0f, 5);
    for (uint32_t i = 0; i < 5; ++i) {
        cam.step_animation();
        EXPECT_GE(cam.zoom, cam.min_zoom);
    }
    EXPECT_FALSE(cam.animating());
    EXPECT_FLOAT_EQ(cam.zoom, cam.min_zoom);
    EXPECT_FLOAT_EQ(cam.center_x, -10.0f);
    EXPECT_FLOAT_EQ(cam.center_y, -20.0f);
}

// Smoothstep eases symmetric about its midpoint: a quarter of the frames
// covers only ~15.6% of the distance (the slow start), half the frames
// covers exactly half, and the flight advances monotonically throughout.
TEST(Camera2D, SmoothstepEasingIsSymmetric) {
    Camera2D cam;
    cam.animate_to(100.0f, 0.0f, 5.0f, 20);
    float previous = 0.0f;
    for (uint32_t i = 0; i < 5; ++i) {
        cam.step_animation();
        EXPECT_GT(cam.center_x, previous);
        previous = cam.center_x;
    }
    // t = smoothstep(0.25) = 0.15625 — under a quarter of the way.
    EXPECT_NEAR(cam.center_x, 15.625f, 1e-4f);
    for (uint32_t i = 0; i < 5; ++i) {
        cam.step_animation();
        EXPECT_GT(cam.center_x, previous);
        previous = cam.center_x;
    }
    // t = smoothstep(0.5) = 0.5 exactly — the halfway point.
    EXPECT_FLOAT_EQ(cam.center_x, 50.0f);
    EXPECT_FLOAT_EQ(cam.zoom, 3.0f);
    for (uint32_t i = 0; i < 10; ++i) {
        cam.step_animation();
        EXPECT_GT(cam.center_x, previous);
        previous = cam.center_x;
    }
    EXPECT_FALSE(cam.animating());
    EXPECT_FLOAT_EQ(cam.center_x, 100.0f);
    EXPECT_FLOAT_EQ(cam.zoom, 5.0f);
}

// zoom_at cancels an in-flight animation exactly like pan_by — and the
// zoom itself still applies from wherever the camera currently is.
TEST(Camera2D, ZoomAtCancelsAnimation) {
    Camera2D cam;
    cam.animate_to(100.0f, 0.0f, 5.0f, 50);
    ASSERT_TRUE(cam.animating());
    cam.zoom_at(2.0f, 400.0f, 300.0f, kViewport);
    EXPECT_FALSE(cam.animating());
    // The flight had not stepped yet, so the doubling applies to zoom 1.
    EXPECT_FLOAT_EQ(cam.zoom, 2.0f);
    // Steps after the cancel are no-ops: the camera stays put.
    cam.step_animation();
    EXPECT_FLOAT_EQ(cam.zoom, 2.0f);
    EXPECT_FLOAT_EQ(cam.center_x, 0.0f);
}

// ---- fit_nodes: §4.1.5 subset framing ---------------------------------------

// The subset fit centers on the subset's own bounding box — not the
// whole-graph center — and leaves *this untouched: the caller either
// assigns the result or flies to its center/zoom.
TEST(Camera2D, FitNodesAnchorsSubsetCentroid) {
    // A tight trio plus two far-flung outliers.
    GraphSnapshot snap;
    snap.nodes = {
        snap_node(0, 100.0f, 100.0f),
        snap_node(1, 120.0f, 140.0f),
        snap_node(2, 140.0f, 100.0f),
        snap_node(3, -8000.0f, 9000.0f),
        snap_node(4, 7000.0f, -6000.0f),
    };

    Camera2D cam;
    cam.center_x = -100.0f;  // nowhere near either center
    cam.center_y = 200.0f;
    cam.zoom = 0.5f;

    const Camera2D fitted =
        cam.fit_nodes(snap, {0u, 1u, 2u}, 800.0f, 600.0f);
    // *this is untouched — the fit lands on the returned copy only.
    EXPECT_FLOAT_EQ(cam.center_x, -100.0f);
    EXPECT_FLOAT_EQ(cam.center_y, 200.0f);
    EXPECT_FLOAT_EQ(cam.zoom, 0.5f);

    // The subset bbox midpoint (120, 120) is the new center and maps to
    // the viewport center; all three subset corners stay on screen.
    EXPECT_FLOAT_EQ(fitted.center_x, 120.0f);
    EXPECT_FLOAT_EQ(fitted.center_y, 120.0f);
    const Vec2 mid = fitted.world_to_screen(120.0f, 120.0f, kViewport);
    EXPECT_FLOAT_EQ(mid.x, kViewport.x * 0.5f);
    EXPECT_FLOAT_EQ(mid.y, kViewport.y * 0.5f);
    const Vec2 tl = fitted.world_to_screen(100.0f, 100.0f, kViewport);
    const Vec2 br = fitted.world_to_screen(140.0f, 140.0f, kViewport);
    EXPECT_GT(tl.x, 0.0f);
    EXPECT_GT(tl.y, 0.0f);
    EXPECT_LT(br.x, kViewport.x);
    EXPECT_LT(br.y, kViewport.y);

    // The whole-graph center (-500, 1500) lands far off screen: the fit
    // framed the subset, not the snapshot.
    const Vec2 whole =
        fitted.world_to_screen(-500.0f, 1500.0f, kViewport);
    EXPECT_LT(whole.x, 0.0f);
    EXPECT_GT(whole.y, kViewport.y);
}

// Pixel padding shrinks the usable viewport (more padding, less zoom),
// clamps at 45% per axis into the 10% usable floor, clamps to zero,
// and the resulting zoom always respects the camera's own limits.
TEST(Camera2D, FitNodesRespectsPaddingClampAndZoomLimits) {
    GraphSnapshot snap;
    snap.nodes = {
        snap_node(0, 100.0f, 100.0f),
        snap_node(1, 500.0f, 400.0f),  // bbox 400 x 300 → halves 200 x 150
    };
    const std::vector<uint32_t> ids = {0u, 1u};

    Camera2D cam;
    // padding 20 px → usable 760 x 560 → zoom = min(1.9, 280/150).
    const Camera2D p20 = cam.fit_nodes(snap, ids, 800.0f, 600.0f, 20.0f);
    EXPECT_FLOAT_EQ(p20.zoom, 280.0f / 150.0f);
    // More padding always means less zoom.
    const Camera2D p100 = cam.fit_nodes(snap, ids, 800.0f, 600.0f, 100.0f);
    EXPECT_LT(p100.zoom, p20.zoom);
    // Absurd padding clamps at 45% per axis → the 10% usable floor:
    // usable 80 x 60 → zoom = min(40/200, 30/150) = 0.2 exactly.
    const Camera2D absurd =
        cam.fit_nodes(snap, ids, 800.0f, 600.0f, 10000.0f);
    EXPECT_FLOAT_EQ(absurd.zoom, 0.2f);
    EXPECT_GE(absurd.zoom, cam.min_zoom);
    // Negative padding clamps to 0 → the tightest fit fills both axes
    // exactly on the wider one.
    const Camera2D tight =
        cam.fit_nodes(snap, ids, 800.0f, 600.0f, -50.0f);
    EXPECT_FLOAT_EQ(tight.zoom, 2.0f);
    EXPECT_LE(tight.zoom, cam.max_zoom);
}

// A single-node subset is the degenerate case: the center lands on the
// node, the zoom decision falls to the clamp, and nothing is NaN.
TEST(Camera2D, FitNodesDegenerateSubsetIsSafe) {
    GraphSnapshot snap;
    snap.nodes = {
        snap_node(0, 10.0f, -20.0f),
        snap_node(1, 500.0f, 400.0f),
    };

    Camera2D cam;
    const Camera2D fitted = cam.fit_nodes(snap, {1u}, 800.0f, 600.0f);
    EXPECT_FALSE(std::isnan(fitted.zoom));
    EXPECT_FALSE(std::isnan(fitted.center_x));
    EXPECT_FALSE(std::isnan(fitted.center_y));
    EXPECT_FLOAT_EQ(fitted.zoom, cam.max_zoom);
    EXPECT_FLOAT_EQ(fitted.center_x, 500.0f);
    EXPECT_FLOAT_EQ(fitted.center_y, 400.0f);
}

// Empty — or entirely corrupt — id lists change nothing: the result is
// *this verbatim, in-flight animation included (only a real fit
// cancels a flight, so assigning a no-op never interrupts one).
TEST(Camera2D, FitNodesEmptySubsetIsNoOp) {
    GraphSnapshot snap;
    snap.nodes = {snap_node(0, 10.0f, 20.0f)};

    Camera2D cam;
    cam.center_x = 42.0f;
    cam.center_y = -7.5f;
    cam.zoom = 3.5f;
    cam.animate_to(1000.0f, -2000.0f, 9.0f, 30);
    ASSERT_TRUE(cam.animating());

    const Camera2D empty = cam.fit_nodes(snap, {}, 800.0f, 600.0f);
    EXPECT_FLOAT_EQ(empty.center_x, 42.0f);
    EXPECT_FLOAT_EQ(empty.center_y, -7.5f);
    EXPECT_FLOAT_EQ(empty.zoom, 3.5f);
    EXPECT_TRUE(empty.animating());

    // All-invalid ids are the same no-op: 9 is beyond the one node,
    // kInvalidNode is corrupt by definition.
    const Camera2D invalid = cam.fit_nodes(
        snap, {9u, core::kInvalidNode}, 800.0f, 600.0f);
    EXPECT_FLOAT_EQ(invalid.center_x, 42.0f);
    EXPECT_FLOAT_EQ(invalid.zoom, 3.5f);
    EXPECT_TRUE(invalid.animating());
}

// fit_nodes reuses the fit_to_bounds core rather than forking it:
// fitting every node with zero padding must agree with a whole-bounds
// fit at zero fractional padding, bit for bit.
TEST(Camera2D, FitNodesMatchesFitToBoundsAtZeroPadding) {
    GraphSnapshot snap;
    snap.nodes = {
        snap_node(0, -100.0f, -50.0f),
        snap_node(1, 300.0f, 150.0f),
        snap_node(2, 0.0f, 0.0f),
    };
    const std::vector<uint32_t> all = {0u, 1u, 2u};

    Camera2D whole;
    whole.fit_to_bounds(-100.0f, -50.0f, 300.0f, 150.0f, kViewport, 0.0f);
    const Camera2D subset =
        Camera2D{}.fit_nodes(snap, all, 800.0f, 600.0f, 0.0f);
    EXPECT_FLOAT_EQ(subset.center_x, whole.center_x);
    EXPECT_FLOAT_EQ(subset.center_y, whole.center_y);
    EXPECT_FLOAT_EQ(subset.zoom, whole.zoom);
}

// ---- neighborhood_2hop: §4.1.5 double-click fit set --------------------------

// Seed plus both rings, undirected (an edge entered backwards still
// walks), deduplicated (a repeated edge adds nothing), depth-3 nodes
// excluded, and an isolated self-loop unreached.
TEST(LensControls, Neighborhood2HopReturnsSeedAndBothRings) {
    GraphSnapshot snap;
    snap.nodes = {
        snap_node(0, 0.0f, 0.0f),
        snap_node(1, 1.0f, 0.0f),
        snap_node(2, 2.0f, 0.0f),
        snap_node(3, 3.0f, 0.0f),
        snap_node(4, 4.0f, 0.0f),
        snap_node(5, 5.0f, 0.0f),
        snap_node(6, 6.0f, 0.0f),
        snap_node(7, 7.0f, 0.0f),
    };
    snap.edges = {
        snap_edge(0, 1),  // ring 1
        snap_edge(0, 2),  // ring 1
        snap_edge(1, 3),  // ring 2
        snap_edge(4, 1),  // ring 2 — entered backwards
        snap_edge(2, 5),  // ring 2
        snap_edge(3, 6),  // depth 3 — excluded
        snap_edge(7, 7),  // isolated self-loop — unreached
        snap_edge(0, 1),  // duplicate — dedup no-op
    };

    const std::vector<uint32_t> ring = neighborhood_2hop(snap, 0);
    const std::vector<uint32_t> want = {0u, 1u, 2u, 3u, 4u, 5u};
    EXPECT_EQ(ring, want);
}

// Corrupt edges (an endpoint beyond the node count) are skipped whole —
// the walk crosses only honest edges — and corrupt seeds yield an
// empty set; an isolated seed is just itself.
TEST(LensControls, Neighborhood2HopSkipsCorruptEdgesAndSeed) {
    GraphSnapshot snap;
    snap.nodes = {
        snap_node(0, 0.0f, 0.0f),
        snap_node(1, 1.0f, 0.0f),
        snap_node(2, 2.0f, 0.0f),
        snap_node(3, 3.0f, 0.0f),
    };
    snap.edges = {
        snap_edge(0, 1),
        snap_edge(0, 99),  // corrupt target — skipped
        snap_edge(99, 2),  // corrupt source — skipped
        snap_edge(1, 2),   // the honest depth-2 hop
    };

    // Node 2 is reached at depth 2 through the valid edge, never via 99.
    const std::vector<uint32_t> from0 = neighborhood_2hop(snap, 0);
    EXPECT_EQ(from0, (std::vector<uint32_t>{0u, 1u, 2u}));

    // Corrupt seeds have nothing to frame.
    EXPECT_TRUE(neighborhood_2hop(snap, 99).empty());
    EXPECT_TRUE(neighborhood_2hop(snap, core::kInvalidNode).empty());

    // An isolated seed is exactly itself.
    const std::vector<uint32_t> solo = neighborhood_2hop(snap, 3);
    EXPECT_EQ(solo, (std::vector<uint32_t>{3u}));
}

// Spec v1.1 "Visual language": no-motion mode jumps instead of easing.
TEST(Camera2D, ReduceMotionJumpsToTheTarget)
{
    apeiron::viz::Camera2D cam;
    cam.reduce_motion = true;
    cam.animate_to(10.0f, -4.0f, 2.0f, 30);
    EXPECT_FALSE(cam.animating());
    EXPECT_FLOAT_EQ(cam.center_x, 10.0f);
    EXPECT_FLOAT_EQ(cam.center_y, -4.0f);
    EXPECT_FLOAT_EQ(cam.zoom, 2.0f);

    apeiron::viz::Camera2D eased;  // the default still eases over frames
    eased.animate_to(10.0f, -4.0f, 2.0f, 30);
    EXPECT_TRUE(eased.animating());
    eased.step_animation();
    EXPECT_LT(eased.center_x, 10.0f);
}
