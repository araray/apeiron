// tests/test_force_layout_bh.cpp
// ============================================================================
// Apeiron — ForceLayoutBH tests (viz spec §2.5, §2.5.3, §9.1 test table)
// ============================================================================
//
// The spec's drop-in engine (include/apeiron/ui/ForceLayoutBH.hpp), which
// forwards to the one shared ForceLayout engine with theta wired into its
// Barnes-Hut switch:
//   - theta = 0 must reproduce the exact ForceLayout run bit-for-bit
//     (same engine, same seed, same parameters — the house
//     Deterministic_SameSeed assertion strength)
//   - empty graph and single node: no crash, sane (finite) positions
//   - a 10k-node convergence run on the Barnes-Hut path that must
//     complete under a generous ceiling; the measured wall time and
//     ms/iteration are printed for the wave report (total_energy() is
//     deliberately NOT called here: it is exact O(N²), which is the very
//     cost the approximation exists to avoid)
//   - §4.1.5 pinning through the drop-in surface (forwarded to the
//     engine; pinned bodies hold while neighbors re-relax)
//
// ============================================================================

#include "apeiron/ui/ForceLayout.hpp"
#include "apeiron/ui/ForceLayoutBH.hpp"
#include "apeiron/core/Graph.hpp"

#include <gtest/gtest.h>

#include <chrono>
#include <cmath>
#include <cstdint>
#include <set>
#include <vector>

using namespace apeiron::ui;
using namespace apeiron::core;

namespace {

/// Euclidean distance between two NodePos values.
float dist(const NodePos& a, const NodePos& b) {
    const float dx = a.x - b.x;
    const float dy = a.y - b.y;
    return std::sqrt(dx * dx + dy * dy);
}

/// The two-triangle fixture from test_force_layout.cpp (two disconnected
/// triangles): enough structure to converge, small enough to compare
/// against the exact engine cheaply.
Graph two_triangles() {
    Graph g(6);
    g.add_edge(0, 1);
    g.add_edge(1, 2);
    g.add_edge(2, 0);
    g.add_edge(3, 4);
    g.add_edge(4, 5);
    g.add_edge(5, 3);
    return g;
}

} // namespace

// ============================================================================
// Drop-in parity with ForceLayout
// ============================================================================

TEST(ForceLayoutBH, ThetaZero_MatchesExactForceLayout) {
    // theta = 0 selects the engine's exact path, and the wrapper copies
    // every other parameter field unchanged, so the two runs share the
    // engine bit-for-bit: assert at the Deterministic_SameSeed strength.
    auto g = two_triangles();

    ForceLayoutBHParams bh_params;
    bh_params.theta = 0.0f;
    bh_params.iterations = 60;
    bh_params.seed = 42;
    ForceLayoutBH bh(bh_params);
    bh.compute(g);

    ForceLayoutParams exact_params;
    exact_params.iterations = 60;
    exact_params.seed = 42;
    ForceLayout exact(exact_params);
    exact.compute(g);

    ASSERT_EQ(bh.positions().size(), exact.positions().size());
    for (size_t i = 0; i < exact.positions().size(); i++) {
        EXPECT_FLOAT_EQ(bh.positions()[i].x, exact.positions()[i].x);
        EXPECT_FLOAT_EQ(bh.positions()[i].y, exact.positions()[i].y);
    }
}

TEST(ForceLayoutBH, DefaultTheta_StillConverges) {
    // The spec default theta = 0.8: structure must survive the
    // approximation (the two triangles stay separated, as the exact
    // engine's DisconnectedComponents test demands).
    auto g = two_triangles();

    ForceLayoutBHParams bh_params;  // theta = 0.8 default
    bh_params.iterations = 200;
    bh_params.seed = 42;
    ForceLayoutBH bh(bh_params);
    bh.compute(g);

    const auto& pos = bh.positions();
    ASSERT_EQ(pos.size(), 6u);
    const NodePos c1 = {(pos[0].x + pos[1].x + pos[2].x) / 3.0f,
                        (pos[0].y + pos[1].y + pos[2].y) / 3.0f};
    const NodePos c2 = {(pos[3].x + pos[4].x + pos[5].x) / 3.0f,
                        (pos[3].y + pos[4].y + pos[5].y) / 3.0f};
    float max_intra = 0.0f;
    for (uint32_t i = 0; i < 3; i++)
        for (uint32_t j = i + 1; j < 3; j++)
            max_intra = std::max(max_intra, dist(pos[i], pos[j]));
    EXPECT_GT(dist(c1, c2), max_intra * 0.5f);
}

// ============================================================================
// Edge cases
// ============================================================================

TEST(ForceLayoutBH, EmptyGraph_NoCrash) {
    Graph g(0);
    ForceLayoutBH bh;
    bh.compute(g);
    EXPECT_TRUE(bh.positions().empty());
    EXPECT_EQ(bh.iteration(), 0u);
}

TEST(ForceLayoutBH, SingleNode_ValidPosition) {
    Graph g(1);
    ForceLayoutBH bh;
    bh.compute(g);
    ASSERT_EQ(bh.positions().size(), 1u);
    EXPECT_TRUE(std::isfinite(bh.positions()[0].x));
    EXPECT_TRUE(std::isfinite(bh.positions()[0].y));
}

// ============================================================================
// 10k-node convergence run (Barnes-Hut path)
// ============================================================================

TEST(ForceLayoutBH, LargeGraph10k_ConvergenceRun) {
    // 10k nodes on a path graph, laid out through the Barnes-Hut path
    // (theta = 0.8): the run must complete well under the generous
    // ceiling. Only completion is asserted — CI timing varies — and the
    // measured wall time / ms per iteration are printed for the report.
    constexpr uint32_t kN = 10000;
    Graph g(kN);
    for (uint32_t i = 0; i + 1 < kN; i++)
        g.add_edge(i, i + 1);

    ForceLayoutBHParams params;
    params.width = 2000.0f;
    params.height = 2000.0f;
    params.iterations = 100;
    params.seed = 7;
    params.theta = 0.8f;

    ForceLayoutBH bh(params);
    const auto t0 = std::chrono::steady_clock::now();
    bh.compute(g);
    const auto t1 = std::chrono::steady_clock::now();
    const double ms =
        std::chrono::duration<double, std::milli>(t1 - t0).count();

    ASSERT_EQ(bh.positions().size(), kN);
    for (const auto& p : bh.positions()) {
        ASSERT_TRUE(std::isfinite(p.x));
        ASSERT_TRUE(std::isfinite(p.y));
    }
    // The full cooling schedule ran (min_temp is not reached early).
    EXPECT_EQ(bh.iteration(), 100u);
    EXPECT_LE(bh.temperature(), bh.params().min_temp + 0.01f);
    // Generous ceiling: the measured run is far below it.
    EXPECT_LT(ms, 30000.0);
    std::cout << "[ForceLayoutBH] " << kN << " nodes, theta=0.8: " << ms
              << " ms total, "
              << ms / static_cast<double>(bh.iteration())
              << " ms/iteration (" << bh.iteration() << " iterations)\n";
}

// ============================================================================
// Pinning through the drop-in surface (§4.1.5)
// ============================================================================

TEST(ForceLayoutBH, Pin_HoldsPosition) {
    // A pin through ForceLayoutBH is the engine's pin: the pinned body
    // holds bit-exactly while the layout re-relaxes everything else.
    auto g = two_triangles();

    ForceLayoutBHParams params;
    params.iterations = 200;
    params.seed = 42;
    ForceLayoutBH bh(params);
    bh.init(g);

    const NodePos dragged{60.0f, 60.0f};
    bh.positions_mut()[2] = dragged;
    bh.pin(2);
    EXPECT_EQ(bh.pinned(), std::set<uint32_t>{2u});

    bh.step_n(40);
    EXPECT_FLOAT_EQ(bh.positions()[2].x, dragged.x);
    EXPECT_FLOAT_EQ(bh.positions()[2].y, dragged.y);

    bh.clear_pins();
    EXPECT_TRUE(bh.pinned().empty());
}
