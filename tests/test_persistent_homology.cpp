// tests/test_persistent_homology.cpp
// ============================================================================
// Apeiron — Persistent Homology Tests
// ============================================================================
//
// Tests for the Vietoris-Rips persistent homology implementation.
//
// Topology refresher for test design:
//   - β₀ = number of connected components
//   - β₁ = number of independent loops/holes
//   - A simplex [a,b] (edge) exists at threshold ε when dist(a,b) ≤ ε
//   - A simplex [a,b,c] (triangle) exists when all 3 edges exist
//
// ============================================================================

#include "apeiron/systems/PersistentHomology.hpp"
#include "apeiron/core/SimdVec.hpp"
#include "apeiron/core/Graph.hpp"
#include "apeiron/query/Parser.hpp"
#include "apeiron/query/Executor.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <set>
#include <vector>

using namespace apeiron::systems;

// ============================================================================
// Helpers
// ============================================================================

/// Count intervals with the given dimension.
static uint32_t count_dim(const std::vector<PersistenceInterval>& ivs, uint8_t dim) {
    uint32_t c = 0;
    for (auto& iv : ivs) if (iv.dimension == dim) ++c;
    return c;
}

/// Count infinite bars in the given dimension.
static uint32_t count_infinite(const std::vector<PersistenceInterval>& ivs, uint8_t dim) {
    uint32_t c = 0;
    for (auto& iv : ivs) if (iv.dimension == dim && iv.death == kInfiniteBar) ++c;
    return c;
}

/// Count finite bars in the given dimension.
static uint32_t count_finite(const std::vector<PersistenceInterval>& ivs, uint8_t dim) {
    return count_dim(ivs, dim) - count_infinite(ivs, dim);
}

/// Find the longest finite persistence bar in the given dimension.
static float max_finite_persistence(const std::vector<PersistenceInterval>& ivs, uint8_t dim) {
    float mx = 0.0f;
    for (auto& iv : ivs) {
        if (iv.dimension == dim && iv.death != kInfiniteBar)
            mx = std::max(mx, iv.persistence());
    }
    return mx;
}

// ============================================================================
// TEST GROUP: Edge Cases / Degenerate Inputs
// ============================================================================

TEST(PersistentHomology, EmptyInput) {
    auto result = compute_persistence(
        [](uint32_t, uint32_t) -> float { return 0.0f; }, 0);
    EXPECT_TRUE(result.empty());
}

TEST(PersistentHomology, SinglePoint) {
    auto result = compute_persistence(
        [](uint32_t, uint32_t) -> float { return 0.0f; }, 1);
    ASSERT_EQ(result.size(), 1u);
    EXPECT_EQ(result[0].dimension, 0);
    EXPECT_FLOAT_EQ(result[0].birth, 0.0f);
    EXPECT_EQ(result[0].death, kInfiniteBar);
}

TEST(PersistentHomology, TwoPointsClose) {
    // Two points at distance 1.0
    auto result = compute_persistence(
        [](uint32_t, uint32_t) -> float { return 1.0f; }, 2);

    // β₀ should be 1 (one infinite bar after merge)
    auto stats = persistence_stats(result);
    EXPECT_EQ(stats.betti_0, 1u);  // One surviving component
    EXPECT_EQ(stats.total_intervals_0, 2u);  // 2 components total: one dies at 1.0

    // The finite dim-0 bar should have persistence 1.0
    auto finite_0 = count_finite(result, 0);
    EXPECT_EQ(finite_0, 1u);
    EXPECT_FLOAT_EQ(max_finite_persistence(result, 0), 1.0f);
}

TEST(PersistentHomology, TwoPointsFar) {
    auto result = compute_persistence(
        [](uint32_t, uint32_t) -> float { return 100.0f; }, 2);

    // Threshold defaults to auto (100.0)
    auto stats = persistence_stats(result);
    EXPECT_EQ(stats.betti_0, 1u);
    EXPECT_FLOAT_EQ(stats.max_persistence_0, 100.0f);
}

// ============================================================================
// TEST GROUP: Dimension 0 — Connected Components
// ============================================================================

TEST(PersistentHomologyDim0, ThreeCollinearPoints) {
    // Points: 0, 1, 3 on a line.
    // dist(0,1) = 1, dist(0,2) = 3, dist(1,2) = 2
    // At ε=1: {0,1} merge. At ε=2: {0,1,2} merge.
    auto dist_fn = [](uint32_t i, uint32_t j) -> float {
        float pts[] = {0.0f, 1.0f, 3.0f};
        return std::abs(pts[i] - pts[j]);
    };

    auto result = compute_persistence(dist_fn, 3, {.max_dimension = 0});
    auto stats = persistence_stats(result);

    EXPECT_EQ(stats.betti_0, 1u);       // One final component
    EXPECT_EQ(stats.total_intervals_0, 3u); // 3 components total
    EXPECT_EQ(count_finite(result, 0), 2u);
}

TEST(PersistentHomologyDim0, FourClustersWellSeparated) {
    // 4 points at 0, 100, 200, 300
    auto dist_fn = [](uint32_t i, uint32_t j) -> float {
        return std::abs(static_cast<float>(i) - static_cast<float>(j)) * 100.0f;
    };

    HomologyConfig cfg{.max_dimension = 0, .max_threshold = 50.0f};
    auto result = compute_persistence(dist_fn, 4, cfg);

    // At threshold 50, no edges exist → 4 components all infinite
    auto stats = persistence_stats(result);
    EXPECT_EQ(stats.betti_0, 4u);
    EXPECT_EQ(count_finite(result, 0), 0u);
}

TEST(PersistentHomologyDim0, FourClustersWithThreshold) {
    // 4 points at 0, 1, 10, 11
    // Clusters: {0,1} merge at ε=1, {2,3} merge at ε=1, all merge at ε=9
    auto dist_fn = [](uint32_t i, uint32_t j) -> float {
        float pts[] = {0.0f, 1.0f, 10.0f, 11.0f};
        return std::abs(pts[i] - pts[j]);
    };

    auto result = compute_persistence(dist_fn, 4, {.max_dimension = 0});
    auto stats = persistence_stats(result);
    EXPECT_EQ(stats.betti_0, 1u);
}

TEST(PersistentHomologyDim0, AllSameDistance) {
    // Equidistant: all pairs at distance 1.0
    auto result = compute_persistence(
        [](uint32_t, uint32_t) -> float { return 1.0f; }, 5,
        {.max_dimension = 0});

    // All merge at ε=1 → 4 finite bars at death=1.0, 1 infinite
    auto stats = persistence_stats(result);
    EXPECT_EQ(stats.betti_0, 1u);
    EXPECT_EQ(count_finite(result, 0), 4u);
}

TEST(PersistentHomologyDim0, ChainTopology) {
    // Points on a line: 0, 1, 2, 3, 4 (uniform spacing)
    auto dist_fn = [](uint32_t i, uint32_t j) -> float {
        return std::abs(static_cast<float>(i) - static_cast<float>(j));
    };

    auto result = compute_persistence(dist_fn, 5, {.max_dimension = 0});
    auto stats = persistence_stats(result);
    EXPECT_EQ(stats.betti_0, 1u);  // One component at the end
    EXPECT_EQ(stats.total_intervals_0, 5u);
    // All finite bars die at ε=1 (nearest neighbor distance)
    for (auto& iv : result) {
        if (iv.dimension == 0 && iv.death != kInfiniteBar)
            EXPECT_FLOAT_EQ(iv.death, 1.0f);
    }
}

// ============================================================================
// TEST GROUP: Dimension 1 — Loops/Holes
// ============================================================================

TEST(PersistentHomologyDim1, TriangleNoHole) {
    // 3 equidistant points (equilateral triangle) → triangle filled → no loop
    auto result = compute_persistence(
        [](uint32_t, uint32_t) -> float { return 1.0f; }, 3);

    auto stats = persistence_stats(result);
    // β₁ = 0: the triangle fills the cycle immediately
    EXPECT_EQ(stats.betti_1, 0u);
}

TEST(PersistentHomologyDim1, SquareWithHole) {
    // 4 points forming a unit square: (0,0), (1,0), (1,1), (0,1)
    // Edges: sides=1.0, diagonals=√2≈1.414
    // At ε=1: 4 edges form a cycle (square) → β₁ = 1
    // At ε=√2: diagonals appear, triangles fill the hole → β₁ = 0
    float sq2 = std::sqrt(2.0f);
    auto dist_fn = [sq2](uint32_t i, uint32_t j) -> float {
        float pts[][2] = {{0,0}, {1,0}, {1,1}, {0,1}};
        float dx = pts[i][0] - pts[j][0];
        float dy = pts[i][1] - pts[j][1];
        return std::sqrt(dx*dx + dy*dy);
    };

    auto result = compute_persistence(dist_fn, 4);
    auto stats = persistence_stats(result);

    // There should be at least one dim-1 interval
    EXPECT_GE(stats.total_intervals_1, 1u);

    // The loop should be born at ε=1.0 and die around ε=√2
    bool found_loop = false;
    for (auto& iv : result) {
        if (iv.dimension == 1 && iv.death != kInfiniteBar) {
            // Birth ≈ 1.0 (square sides complete the cycle)
            // Death ≈ √2 (diagonal creates triangles)
            if (iv.birth >= 0.9f && iv.birth <= 1.1f &&
                iv.death >= 1.3f && iv.death <= 1.5f) {
                found_loop = true;
            }
        }
    }
    EXPECT_TRUE(found_loop) << "Expected a loop born at ~1.0 dying at ~√2";
}

TEST(PersistentHomologyDim1, PentagonWithHole) {
    // 5 points forming a regular pentagon (radius 1)
    // Should have a persistent dim-1 hole
    constexpr float pi = 3.14159265358979f;
    auto dist_fn = [pi](uint32_t i, uint32_t j) -> float {
        float ai = 2.0f * pi * static_cast<float>(i) / 5.0f;
        float aj = 2.0f * pi * static_cast<float>(j) / 5.0f;
        float dx = std::cos(ai) - std::cos(aj);
        float dy = std::sin(ai) - std::sin(aj);
        return std::sqrt(dx*dx + dy*dy);
    };

    auto result = compute_persistence(dist_fn, 5);
    auto stats = persistence_stats(result);

    // A regular pentagon has a clear dim-1 hole
    EXPECT_GE(stats.total_intervals_1, 1u);
}

TEST(PersistentHomologyDim1, Dim0OnlyConfig) {
    // With max_dimension=0, should not compute any dim-1 features
    auto result = compute_persistence(
        [](uint32_t, uint32_t) -> float { return 1.0f; }, 5,
        {.max_dimension = 0});

    EXPECT_EQ(count_dim(result, 1), 0u);
}

TEST(PersistentHomologyDim1, TwoDisconnectedTriangles) {
    // 6 points: two equilateral triangles far apart
    // Triangle 1: (0,0), (1,0), (0.5, √3/2) — sides ≈ 1.0
    // Triangle 2: (10,0), (11,0), (10.5, 10+√3/2) — sides ≈ 1.0
    float h = std::sqrt(3.0f) / 2.0f;
    float pts[][2] = {
        {0.0f, 0.0f}, {1.0f, 0.0f}, {0.5f, h},
        {10.0f, 0.0f}, {11.0f, 0.0f}, {10.5f, h}
    };
    auto dist_fn = [&pts](uint32_t i, uint32_t j) -> float {
        float dx = pts[i][0] - pts[j][0];
        float dy = pts[i][1] - pts[j][1];
        return std::sqrt(dx*dx + dy*dy);
    };

    HomologyConfig cfg{.max_dimension = 1, .max_threshold = 5.0f};
    auto result = compute_persistence(dist_fn, 6, cfg);
    auto stats = persistence_stats(result);

    // At threshold 5.0, the two triangles are separate → β₀ = 2
    EXPECT_EQ(stats.betti_0, 2u);
    // Each triangle fills immediately → no dim-1 holes
    EXPECT_EQ(stats.betti_1, 0u);
}

// ============================================================================
// TEST GROUP: Simplex tracking (viz spec §5.4)
// ============================================================================

TEST(PersistentHomologySimplex, SinglePointBirthNode) {
    // The lone vertex is both the component and its birth simplex.
    auto result = compute_persistence(
        [](uint32_t, uint32_t) -> float { return 0.0f; }, 1);
    ASSERT_EQ(result.size(), 1u);
    ASSERT_EQ(result[0].death, kInfiniteBar);
    EXPECT_EQ(result[0].birth_simplex, (std::vector<uint32_t>{0}));
    EXPECT_TRUE(result[0].death_simplex.empty());
}

TEST(PersistentHomologySimplex, Dim0ThreeCollinearExact) {
    // Same fixture as ThreeCollinearPoints (points 0, 1, 3 on a line;
    // d(0,1)=1, d(1,2)=2, d(0,2)=3). Union by rank absorbs root 1 at the
    // ε=1 merge (edge {0,1}) and root 2 at the ε=2 merge (edge {1,2});
    // vertex 0's component survives forever.
    auto dist_fn = [](uint32_t i, uint32_t j) -> float {
        float pts[] = {0.0f, 1.0f, 3.0f};
        return std::abs(pts[i] - pts[j]);
    };

    auto result = compute_persistence(dist_fn, 3, {.max_dimension = 0});
    ASSERT_EQ(count_finite(result, 0), 2u);
    ASSERT_EQ(count_infinite(result, 0), 1u);

    const auto find_finite =
        [&result](float death) -> const PersistenceInterval* {
        for (auto& iv : result)
            if (iv.dimension == 0 && iv.death == death) return &iv;
        return nullptr;
    };

    auto* bar1 = find_finite(1.0f);
    ASSERT_NE(bar1, nullptr) << "no dim-0 bar dying at ε=1";
    EXPECT_EQ(bar1->death_simplex, (std::vector<uint32_t>{0, 1}));
    EXPECT_EQ(bar1->birth_simplex, (std::vector<uint32_t>{1}));

    auto* bar2 = find_finite(2.0f);
    ASSERT_NE(bar2, nullptr) << "no dim-0 bar dying at ε=2";
    EXPECT_EQ(bar2->death_simplex, (std::vector<uint32_t>{1, 2}));
    EXPECT_EQ(bar2->birth_simplex, (std::vector<uint32_t>{2}));

    bool found_survivor = false;
    for (auto& iv : result) {
        if (iv.dimension == 0 && iv.death == kInfiniteBar) {
            EXPECT_EQ(iv.birth_simplex, (std::vector<uint32_t>{0}));
            EXPECT_TRUE(iv.death_simplex.empty());
            found_survivor = true;
        }
    }
    EXPECT_TRUE(found_survivor);
}

TEST(PersistentHomologySimplex, Dim0ChainNearestNeighborMerges) {
    // ChainTopology fixture (0..4 uniform spacing): every finite dim-0
    // bar dies on a nearest-neighbor edge {i, i+1} and carries exactly
    // one birth vertex; the surviving component carries one birth
    // vertex and no death simplex.
    auto dist_fn = [](uint32_t i, uint32_t j) -> float {
        return std::abs(static_cast<float>(i) - static_cast<float>(j));
    };

    auto result = compute_persistence(dist_fn, 5, {.max_dimension = 0});
    ASSERT_EQ(count_finite(result, 0), 4u);

    for (auto& iv : result) {
        if (iv.dimension != 0) continue;
        if (iv.death == kInfiniteBar) {
            EXPECT_EQ(iv.birth_simplex.size(), 1u);
            EXPECT_TRUE(iv.death_simplex.empty());
        } else {
            ASSERT_EQ(iv.birth_simplex.size(), 1u);
            ASSERT_EQ(iv.death_simplex.size(), 2u);
            EXPECT_EQ(iv.death_simplex[0] + 1u, iv.death_simplex[1])
                << "merge edges of the chain are nearest-neighbor pairs";
        }
    }
}

TEST(PersistentHomologySimplex, Dim1SquareHoleSimplexes) {
    // SquareWithHole fixture: the loop is born when edge {2,3} — the
    // last square side — closes the cycle at ε=1, and dies at ε=√2 when
    // one of the four diagonal-borne triangles fills it. Which triangle
    // kills depends on the (unstable) tie order of the triangle sort,
    // so the death simplex is asserted as membership in that set;
    // the birth edge {2,3} is tie-independent.
    float sq2 = std::sqrt(2.0f);
    auto dist_fn = [sq2](uint32_t i, uint32_t j) -> float {
        float pts[][2] = {{0,0},{1,0},{1,1},{0,1}};
        float dx = pts[i][0] - pts[j][0];
        float dy = pts[i][1] - pts[j][1];
        return std::sqrt(dx*dx + dy*dy);
    };

    auto result = compute_persistence(dist_fn, 4);

    const PersistenceInterval* loop = nullptr;
    for (auto& iv : result) {
        if (iv.dimension == 1 && iv.death != kInfiniteBar &&
            iv.birth >= 0.9f && iv.birth <= 1.1f &&
            iv.death >= 1.3f && iv.death <= 1.5f) {
            loop = &iv;
        }
    }
    ASSERT_NE(loop, nullptr) << "expected the square's (1.0, √2) loop bar";

    EXPECT_EQ(loop->birth_simplex, (std::vector<uint32_t>{2, 3}));
    ASSERT_EQ(loop->death_simplex.size(), 3u);
    std::set<std::vector<uint32_t>> triangles = {
        {0, 1, 2}, {0, 1, 3}, {0, 2, 3}, {1, 2, 3},
    };
    EXPECT_NE(triangles.count(loop->death_simplex), std::size_t{0})
        << "death simplex must be one of the four √2 triangles";
}

TEST(PersistentHomologySimplex, Dim1InfiniteLoopSimplex) {
    // Square fixture with max_threshold=1.1: the diagonals (√2) never
    // enter the filtration, no triangle is ever born, and the square's
    // loop persists forever. The cycle-creating edge {2,3} is the
    // birth simplex; an infinite bar carries no death simplex.
    auto dist_fn = [](uint32_t i, uint32_t j) -> float {
        float pts[][2] = {{0,0},{1,0},{1,1},{0,1}};
        float dx = pts[i][0] - pts[j][0];
        float dy = pts[i][1] - pts[j][1];
        return std::sqrt(dx*dx + dy*dy);
    };

    auto result = compute_persistence(dist_fn, 4, {.max_threshold = 1.1f});
    ASSERT_EQ(count_infinite(result, 1), 1u);

    bool checked = false;
    for (auto& iv : result) {
        if (iv.dimension == 1 && iv.death == kInfiniteBar) {
            EXPECT_EQ(iv.birth_simplex, (std::vector<uint32_t>{2, 3}));
            EXPECT_TRUE(iv.death_simplex.empty());
            checked = true;
        }
    }
    EXPECT_TRUE(checked);
}

// ============================================================================
// TEST GROUP: Condensed Distance Matrix API
// ============================================================================

TEST(PersistentHomology, CondensedDistanceMatrix) {
    // 3 points with distances: d(0,1)=1, d(0,2)=3, d(1,2)=2
    std::vector<float> condensed = {1.0f, 3.0f, 2.0f};

    auto result = compute_persistence(condensed, 3, {.max_dimension = 0});
    auto stats = persistence_stats(result);
    EXPECT_EQ(stats.betti_0, 1u);
    EXPECT_EQ(stats.total_intervals_0, 3u);
}

TEST(PersistentHomology, CondensedDistMatrix4Points) {
    // 4 equidistant points, distance = 2.0
    // condensed: d(0,1)=2, d(0,2)=2, d(0,3)=2, d(1,2)=2, d(1,3)=2, d(2,3)=2
    std::vector<float> condensed = {2.0f, 2.0f, 2.0f, 2.0f, 2.0f, 2.0f};

    auto result = compute_persistence(condensed, 4);
    auto stats = persistence_stats(result);
    EXPECT_EQ(stats.betti_0, 1u);
}

// ============================================================================
// TEST GROUP: Vector-based API
// ============================================================================

TEST(PersistentHomology, FromVectors2D) {
    // 4 points in 2D forming a square
    float vecs[] = {0, 0,  1, 0,  1, 1,  0, 1};
    auto result = compute_persistence_from_vectors(vecs, 4, 2);

    auto stats = persistence_stats(result);
    EXPECT_EQ(stats.betti_0, 1u);
    EXPECT_GE(stats.total_intervals_1, 1u);
}

TEST(PersistentHomology, FromVectors3D) {
    // 3 points in 3D forming a line
    float vecs[] = {0,0,0,  1,0,0,  2,0,0};
    auto result = compute_persistence_from_vectors(vecs, 3, 3, {.max_dimension = 0});

    auto stats = persistence_stats(result);
    EXPECT_EQ(stats.betti_0, 1u);
    EXPECT_EQ(count_finite(result, 0), 2u);
}

TEST(PersistentHomology, FromVectorsHighDim) {
    // 5 random-ish vectors in 8D
    float vecs[40];
    for (int i = 0; i < 40; ++i) vecs[i] = static_cast<float>(i % 7) * 0.3f;

    auto result = compute_persistence_from_vectors(vecs, 5, 8);
    auto stats = persistence_stats(result);
    EXPECT_EQ(stats.betti_0, 1u);
}

// ============================================================================
// TEST GROUP: Configuration & Limits
// ============================================================================

TEST(PersistentHomologyConfig, ThresholdLimitsEdges) {
    // 4 points: (0), (1), (10), (11). Threshold = 2 should yield 2 components.
    auto dist_fn = [](uint32_t i, uint32_t j) -> float {
        float pts[] = {0.0f, 1.0f, 10.0f, 11.0f};
        return std::abs(pts[i] - pts[j]);
    };

    HomologyConfig cfg{.max_dimension = 0, .max_threshold = 2.0f};
    auto result = compute_persistence(dist_fn, 4, cfg);
    auto stats = persistence_stats(result);
    EXPECT_EQ(stats.betti_0, 2u);
}

TEST(PersistentHomologyConfig, MaxEdgesLimit) {
    // Set max_edges very low to test safety limit
    HomologyConfig cfg{.max_dimension = 0, .max_edges = 2};
    auto result = compute_persistence(
        [](uint32_t, uint32_t) -> float { return 1.0f; }, 5, cfg);
    // Should not crash, even though it can't process all edges
    EXPECT_FALSE(result.empty());
}

TEST(PersistentHomologyConfig, MaxEdgesKeepsSmallestDistances) {
    // Cluster A: {0.0, 0.1, 0.25}; cluster B: {10.0, 10.05}.
    // max_threshold = 1.0 leaves 4 candidate pairs; max_edges = 3 forces
    // truncation. Lexicographic-first truncation would keep the pairs
    // (0,1), (0,2), (1,2) — splitting cluster B (β₀ = 3). Retaining the
    // globally smallest distances keeps (3,4), (0,1), (1,2), so both
    // clusters stay connected (β₀ = 2).
    float pts[] = {0.0f, 0.1f, 0.25f, 10.0f, 10.05f};
    auto dist_fn = [&pts](uint32_t i, uint32_t j) -> float {
        return std::abs(pts[i] - pts[j]);
    };

    HomologyConfig cfg{.max_dimension = 0, .max_threshold = 1.0f,
                       .max_edges = 3};
    auto result = compute_persistence(dist_fn, 5, cfg);
    auto stats = persistence_stats(result);

    EXPECT_EQ(stats.betti_0, 2u);

    // The far cluster's intra pair (3,4) at distance 0.05 must survive
    // truncation: a finite dim-0 bar dies at exactly 0.05.
    bool found_close_pair = false;
    for (auto& iv : result) {
        if (iv.dimension == 0 && iv.death != kInfiniteBar &&
            std::abs(iv.death - 0.05f) < 1e-6f) {
            found_close_pair = true;
        }
    }
    EXPECT_TRUE(found_close_pair)
        << "Expected the 0.05-distance pair to survive truncation";
}

TEST(PersistentHomologyConfig, MaxTrianglesLimit) {
    // With max_triangles=0, should still compute dim-0 correctly
    HomologyConfig cfg{.max_dimension = 1, .max_triangles = 0};
    auto result = compute_persistence(
        [](uint32_t, uint32_t) -> float { return 1.0f; }, 4, cfg);
    auto stats = persistence_stats(result);
    EXPECT_EQ(stats.betti_0, 1u);
}

// ============================================================================
// TEST GROUP: Statistics & Formatting
// ============================================================================

TEST(PersistentHomology, StatsComputation) {
    std::vector<PersistenceInterval> ivs = {
        {.dimension = 0, .birth = 0.0f, .death = 1.0f,
         .birth_simplex = {}, .death_simplex = {}},
        {.dimension = 0, .birth = 0.0f, .death = 2.0f,
         .birth_simplex = {}, .death_simplex = {}},
        {.dimension = 0, .birth = 0.0f, .death = kInfiniteBar,
         .birth_simplex = {}, .death_simplex = {}},
        {.dimension = 1, .birth = 1.0f, .death = 3.0f,
         .birth_simplex = {}, .death_simplex = {}},
        {.dimension = 1, .birth = 1.5f, .death = kInfiniteBar,
         .birth_simplex = {}, .death_simplex = {}},
    };

    auto stats = persistence_stats(ivs);
    EXPECT_EQ(stats.betti_0, 1u);
    EXPECT_EQ(stats.betti_1, 1u);
    EXPECT_EQ(stats.total_intervals_0, 3u);
    EXPECT_EQ(stats.total_intervals_1, 2u);
    EXPECT_FLOAT_EQ(stats.max_persistence_0, 2.0f);
    EXPECT_FLOAT_EQ(stats.max_persistence_1, 2.0f);  // 3.0 - 1.0
    EXPECT_FLOAT_EQ(stats.mean_persistence_0, 1.5f);  // (1+2)/2
    EXPECT_FLOAT_EQ(stats.mean_persistence_1, 2.0f);  // only one finite
}

TEST(PersistentHomology, StatsEmpty) {
    auto stats = persistence_stats({});
    EXPECT_EQ(stats.betti_0, 0u);
    EXPECT_EQ(stats.betti_1, 0u);
    EXPECT_EQ(stats.total_intervals_0, 0u);
}

TEST(PersistentHomology, FormatBarcodesNotEmpty) {
    std::vector<PersistenceInterval> ivs = {
        {.dimension = 0, .birth = 0.0f, .death = 1.0f,
         .birth_simplex = {}, .death_simplex = {}},
        {.dimension = 0, .birth = 0.0f, .death = kInfiniteBar,
         .birth_simplex = {}, .death_simplex = {}},
        {.dimension = 1, .birth = 0.5f, .death = 2.0f,
         .birth_simplex = {}, .death_simplex = {}},
    };
    auto text = format_barcodes(ivs);
    EXPECT_FALSE(text.empty());
    EXPECT_NE(text.find("Persistent Homology"), std::string::npos);
    EXPECT_NE(text.find("Dimension 0"), std::string::npos);
    EXPECT_NE(text.find("Dimension 1"), std::string::npos);
}

TEST(PersistentHomology, FormatBarcodesEmpty) {
    auto text = format_barcodes({});
    EXPECT_NE(text.find("β₀ = 0"), std::string::npos);
}

TEST(PersistentHomology, FormatBarcodesMaxBars) {
    std::vector<PersistenceInterval> ivs;
    for (int i = 0; i < 50; ++i) {
        ivs.push_back({.dimension = 0,
                        .birth = 0.0f,
                        .death = static_cast<float>(i) + 1.0f,
                        .birth_simplex = {},
                        .death_simplex = {}});
    }
    auto text = format_barcodes(ivs, 5);
    EXPECT_NE(text.find("truncated"), std::string::npos);
}

TEST(PersistentHomology, PersistenceIntervalPersistence) {
    PersistenceInterval iv{.dimension = 0,
                           .birth = 1.5f,
                           .death = 3.7f,
                           .birth_simplex = {},
                           .death_simplex = {}};
    EXPECT_NEAR(iv.persistence(), 2.2f, 1e-5f);

    PersistenceInterval inf_iv{.dimension = 1,
                            .birth = 1.0f,
                            .death = kInfiniteBar,
                            .birth_simplex = {7u, 9u},
                            .death_simplex = {}};
    EXPECT_EQ(inf_iv.persistence(), kInfiniteBar);
    // Populated simplex vectors do not affect the bar arithmetic.
    EXPECT_EQ(inf_iv.birth_simplex, (std::vector<uint32_t>{7u, 9u}));
}

// ============================================================================
// TEST GROUP: CQL Integration (Parser + Executor)
// ============================================================================

TEST(PersistentHomologyCQL, LexerRecognizesHomology) {
    // The HOMOLOGY token should be recognized
    auto result = apeiron::query::parse("HOMOLOGY");
    ASSERT_TRUE(result.has_value());
    EXPECT_TRUE(std::holds_alternative<apeiron::query::HomologyStmt>(*result));
}

TEST(PersistentHomologyCQL, ParserWithParams) {
    auto result = apeiron::query::parse("HOMOLOGY max_dim=0 threshold=5.0 sample=100");
    ASSERT_TRUE(result.has_value());
    auto* stmt = std::get_if<apeiron::query::HomologyStmt>(&*result);
    ASSERT_NE(stmt, nullptr);
    EXPECT_EQ(stmt->params.size(), 3u);
}

TEST(PersistentHomologyCQL, ParserNoParams) {
    auto result = apeiron::query::parse("HOMOLOGY");
    ASSERT_TRUE(result.has_value());
    auto* stmt = std::get_if<apeiron::query::HomologyStmt>(&*result);
    ASSERT_NE(stmt, nullptr);
    EXPECT_TRUE(stmt->params.empty());
}

TEST(PersistentHomologyCQL, DumpAst) {
    auto result = apeiron::query::parse("HOMOLOGY max_dim=1");
    ASSERT_TRUE(result.has_value());
    auto text = apeiron::query::dump_ast(*result);
    EXPECT_NE(text.find("HOMOLOGY"), std::string::npos);
}

TEST(PersistentHomologyCQL, ExecutorNoGraph) {
    apeiron::query::ExecutorContext ctx;
    apeiron::query::Executor exec(ctx);
    auto result = exec.run("HOMOLOGY");
    EXPECT_FALSE(result.success);
}

TEST(PersistentHomologyCQL, ExecutorWithGraph) {
    // Build a small graph with known topology
    apeiron::core::Graph g(6);
    // Square: 0-1-2-3-0, with cross edge 0-2 (fills one triangle)
    g.add_edge(0, 1, 1.0f, 1.0f, apeiron::core::EdgeType::HNSW);
    g.add_edge(1, 2, 1.0f, 1.0f, apeiron::core::EdgeType::HNSW);
    g.add_edge(2, 3, 1.0f, 1.0f, apeiron::core::EdgeType::HNSW);
    g.add_edge(3, 0, 1.0f, 1.0f, apeiron::core::EdgeType::HNSW);
    g.add_edge(4, 5, 1.0f, 1.0f, apeiron::core::EdgeType::HNSW);

    apeiron::query::ExecutorContext ctx;
    ctx.graph = &g;
    apeiron::query::Executor exec(ctx);

    auto result = exec.run("HOMOLOGY");
    EXPECT_TRUE(result.success);
    EXPECT_TRUE(std::holds_alternative<apeiron::query::HomologyResult>(result.data));

    auto& hr = std::get<apeiron::query::HomologyResult>(result.data);
    EXPECT_GT(hr.total_intervals, 0u);
    EXPECT_FALSE(hr.barcode_text.empty());
}

TEST(PersistentHomologyCQL, ExecutorWithSampleParam) {
    apeiron::core::Graph g(10);
    for (uint32_t i = 0; i < 9; ++i)
        g.add_edge(i, i+1, 1.0f, 1.0f, apeiron::core::EdgeType::HNSW);

    apeiron::query::ExecutorContext ctx;
    ctx.graph = &g;
    apeiron::query::Executor exec(ctx);

    auto result = exec.run("HOMOLOGY sample=5");
    EXPECT_TRUE(result.success);
    // Should have computed on only 5 nodes
    EXPECT_NE(result.message.find("5 nodes"), std::string::npos);
}

TEST(PersistentHomologyCQL, HelpShowsHomology) {
    apeiron::core::Graph g(1);
    apeiron::query::ExecutorContext ctx;
    ctx.graph = &g;
    apeiron::query::Executor exec(ctx);

    auto result = exec.run("HELP");
    EXPECT_TRUE(result.success);
    EXPECT_NE(result.format().find("HOMOLOGY"), std::string::npos);
}
