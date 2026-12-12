// tests/test_quadtree.cpp
// ============================================================================
// Apeiron — public QuadTree tests (viz spec §2.5.2, §9.1 test table)
// ============================================================================
//
// The spec's §9.1 quadtree rows, against the public class in
// include/apeiron/ui/ForceLayoutBH.hpp (the one quadtree implementation
// the layout engine delegates to):
//   - build + compute_force vs a brute-force N-body reference at
//     theta = 0 — no cell passes the s/d < θ test, so every pair is
//     visited exactly: equivalence up to float summation order
//   - degenerate all-coincident points: the min-cell body chains make
//     insertion terminate (no infinite subdivision) and every force is
//     finite — exactly zero, since coincident others push along a
//     zero-length direction
//   - a two-pile fixture at an aggressive θ: a far pile acts as one
//     combined mass, matching the brute-force sum of its members
//   - large-N build + query smoke under a generous ceiling, with the
//     measured wall time printed for the wave report
//   - edges: empty positions and a single body (self-excluded)
//
// ============================================================================

#include "apeiron/ui/ForceLayout.hpp"
// The umbrella-shaped include order: QuadTree lives here, alongside the
// BH params/engine; ForceLayout.hpp above brings NodePos in first.
#include "apeiron/ui/ForceLayoutBH.hpp"

#include <gtest/gtest.h>

#include <chrono>
#include <cmath>
#include <cstdint>
#include <random>
#include <vector>

using namespace apeiron::ui;

namespace {

/// Fixed-seed uniform points in [0, 100]².
std::vector<NodePos> random_points(uint32_t n, uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> coord(0.0f, 100.0f);
    std::vector<NodePos> points;
    points.reserve(n);
    for (uint32_t i = 0; i < n; i++)
        points.push_back({coord(rng), coord(rng)});
    return points;
}

/// Brute-force N-body reference: the engine's exact force model, k²/d along
/// the unit separation with the same 0.01 epsilon clamp.
void brute_force(const std::vector<NodePos>& points, uint32_t self,
                 float k_sq, float& fx, float& fy) {
    constexpr float kEpsilon = 0.01f;
    fx = 0.0f;
    fy = 0.0f;
    for (uint32_t j = 0; j < points.size(); j++) {
        if (j == self)
            continue;
        const float dx = points[self].x - points[j].x;
        const float dy = points[self].y - points[j].y;
        float dist_sq = dx * dx + dy * dy;
        if (dist_sq < kEpsilon)
            dist_sq = kEpsilon;
        const float dist = std::sqrt(dist_sq);
        const float force = k_sq / dist;
        fx += (dx / dist) * force;
        fy += (dy / dist) * force;
    }
}

} // namespace

// ============================================================================
// theta = 0: exact equivalence vs brute force
// ============================================================================

TEST(QuadTree, ThetaZero_MatchesBruteForce) {
    // At theta = 0 the s/d < θ test never passes, so the traversal visits
    // every leaf: the per-body force must equal the all-pairs reference
    // up to float summation order (measured deviation is ~1e-4 on this
    // fixture; the band only guards against gross force-model errors).
    const uint32_t n = 200;
    const float k_sq = 25.0f;
    const auto points = random_points(n, /*seed=*/7);

    QuadTree qtree;
    qtree.build(points);

    for (uint32_t i = 0; i < n; i++) {
        float fx = 0.0f, fy = 0.0f;
        qtree.compute_force(points[i].x, points[i].y, 0.0f, k_sq, fx, fy, i);
        float bfx = 0.0f, bfy = 0.0f;
        brute_force(points, i, k_sq, bfx, bfy);
        EXPECT_NEAR(fx, bfx, 1e-2f);
        EXPECT_NEAR(fy, bfy, 1e-2f);
    }
}

// ============================================================================
// Degenerate input: all points coincident
// ============================================================================

TEST(QuadTree, AllCoincident_TerminatesForcesFinite) {
    // Sixty-four bodies on one spot: the min-cell floor keeps insertion
    // finite (shared cells chain instead of subdividing forever), and a
    // coincident other pushes along a zero-length direction, so the net
    // force is exactly zero.
    const uint32_t n = 64;
    std::vector<NodePos> points(n, {7.5f, 3.25f});

    QuadTree qtree;
    qtree.build(points);  // Must return (no hang)

    for (uint32_t i = 0; i < n; i++) {
        float fx = 123.0f, fy = 456.0f;
        qtree.compute_force(7.5f, 3.25f, 0.8f, 1.0f, fx, fy, i);
        EXPECT_TRUE(std::isfinite(fx));
        EXPECT_TRUE(std::isfinite(fy));
        EXPECT_FLOAT_EQ(fx, 0.0f);
        EXPECT_FLOAT_EQ(fy, 0.0f);
    }
}

TEST(QuadTree, TwoPiles_FarPileActsAsCombinedMass) {
    // Two coincident piles far apart at an aggressive theta: the whole far
    // pile is aggregated into one cell whose mass is its body count, so a
    // body's force must match the brute-force sum of the far members.
    const uint32_t half = 32;
    const float k_sq = 4.0f;
    std::vector<NodePos> points;
    for (uint32_t i = 0; i < half; i++)
        points.push_back({10.0f, 10.0f});
    for (uint32_t i = 0; i < half; i++)
        points.push_back({90.0f, 90.0f});

    QuadTree qtree;
    qtree.build(points);

    for (uint32_t i = 0; i < points.size(); i++) {
        float fx = 0.0f, fy = 0.0f;
        qtree.compute_force(points[i].x, points[i].y, 1.2f, k_sq, fx, fy, i);
        float bfx = 0.0f, bfy = 0.0f;
        brute_force(points, i, k_sq, bfx, bfy);
        // The near pile contributes exactly zero (coincident), the far
        // pile either as 32 equal terms or one 32-mass cell.
        EXPECT_NEAR(fx, bfx, 1e-2f);
        EXPECT_NEAR(fy, bfy, 1e-2f);
    }
}

// ============================================================================
// Large-N build + query smoke
// ============================================================================

TEST(QuadTree, LargeN_BuildQuerySmoke) {
    // 20k bodies: build once, query every body at the spec's default
    // opening angle. Only a generous completion ceiling is asserted (CI
    // timing varies); the measured wall time is printed for the report.
    const uint32_t n = 20000;
    const float k_sq = 100.0f;
    const auto points = random_points(n, /*seed=*/11);

    const auto t0 = std::chrono::steady_clock::now();
    QuadTree qtree;
    qtree.build(points);
    double max_force = 0.0;
    for (uint32_t i = 0; i < n; i++) {
        float fx = 0.0f, fy = 0.0f;
        qtree.compute_force(points[i].x, points[i].y, 0.8f, k_sq, fx, fy, i);
        ASSERT_TRUE(std::isfinite(fx));
        ASSERT_TRUE(std::isfinite(fy));
        max_force = std::max(max_force,
                             static_cast<double>(std::abs(fx) +
                                                 std::abs(fy)));
    }
    const auto t1 = std::chrono::steady_clock::now();
    const double ms =
        std::chrono::duration<double, std::milli>(t1 - t0).count();

    EXPECT_GT(max_force, 0.0);  // The queries actually felt something
    EXPECT_LT(ms, 10000.0);   // Generous ceiling: measured ≪ 1s
    std::cout << "[QuadTree] " << n << " bodies build+query: " << ms
              << " ms (" << ms / static_cast<double>(n) << " ms/1k bodies)\n";
}

// ============================================================================
// Edges
// ============================================================================

TEST(QuadTree, EmptyPositions_ZeroForce) {
    QuadTree qtree;
    const std::vector<NodePos> no_positions;
    qtree.build(no_positions);
    float fx = 9.0f, fy = 9.0f;
    qtree.compute_force(1.0f, 1.0f, 0.8f, 1.0f, fx, fy, 0u);
    EXPECT_FLOAT_EQ(fx, 0.0f);
    EXPECT_FLOAT_EQ(fy, 0.0f);
}

TEST(QuadTree, SingleBody_SelfExcluded_OthersFeelIt) {
    QuadTree qtree;
    // build() borrows the positions vector (documented contract), so it
    // must outlive the tree — bind it, never pass a temporary.
    const std::vector<NodePos> body{{3.0f, 4.0f}};
    qtree.build(body);

    // Self-exclusion: the only body cannot repel itself.
    float fx = 0.0f, fy = 0.0f;
    qtree.compute_force(3.0f, 4.0f, 0.8f, 1.0f, fx, fy, 0u);
    EXPECT_FLOAT_EQ(fx, 0.0f);
    EXPECT_FLOAT_EQ(fy, 0.0f);

    // A different query point feels the single body: k²/d along (7,6)/√85.
    fx = 0.0f;
    fy = 0.0f;
    qtree.compute_force(10.0f, 10.0f, 0.8f, 1.0f, fx, fy, 99u);
    const float dist = std::sqrt(7.0f * 7.0f + 6.0f * 6.0f);
    EXPECT_NEAR(fx, 7.0f / dist / dist, 1e-5f);
    EXPECT_NEAR(fy, 6.0f / dist / dist, 1e-5f);
}

TEST(QuadTree, Clear_DropsTree) {
    QuadTree qtree;
    const auto points = random_points(50, /*seed=*/3);
    qtree.build(points);
    qtree.clear();
    float fx = 9.0f, fy = 9.0f;
    qtree.compute_force(50.0f, 50.0f, 0.8f, 1.0f, fx, fy, 0u);
    EXPECT_FLOAT_EQ(fx, 0.0f);
    EXPECT_FLOAT_EQ(fy, 0.0f);
}
