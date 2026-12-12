// ============================================================================
// Apeiron — DBSCAN Auto-Epsilon Tests
// ============================================================================
//
// Tests for the k-NN distance heuristic epsilon estimation.
//
// v0.9.0 — New file.
// ============================================================================

#include "apeiron/systems/DBSCAN.hpp"

#include <gtest/gtest.h>

#include <cmath>
#include <random>
#include <vector>

using namespace apeiron::systems;

// ---------------------------------------------------------------------------
// Edge cases
// ---------------------------------------------------------------------------

TEST(EstimateEpsilon, EmptyReturnsZero) {
    DistanceFunction dist = [](uint32_t, uint32_t) -> float { return 1.0f; };
    EXPECT_FLOAT_EQ(estimate_epsilon(0, dist, 5), 0.0f);
}

TEST(EstimateEpsilon, FewPointsReturnsZero) {
    // 3 items, k=5 → not enough neighbors.
    DistanceFunction dist = [](uint32_t i, uint32_t j) -> float {
        return std::abs(static_cast<float>(i) - static_cast<float>(j));
    };
    EXPECT_FLOAT_EQ(estimate_epsilon(3, dist, 5), 0.0f);
}

TEST(EstimateEpsilon, KZeroReturnsZero) {
    DistanceFunction dist = [](uint32_t, uint32_t) -> float { return 1.0f; };
    EXPECT_FLOAT_EQ(estimate_epsilon(10, dist, 0), 0.0f);
}

// ---------------------------------------------------------------------------
// Basic correctness
// ---------------------------------------------------------------------------

TEST(EstimateEpsilon, UniformLine) {
    // Points at 0, 1, 2, ..., 9 on a line.
    uint32_t n = 10;
    DistanceFunction dist = [](uint32_t i, uint32_t j) -> float {
        return std::abs(static_cast<float>(i) - static_cast<float>(j));
    };

    // k=1: each point's nearest neighbor is at distance 1 (except endpoints).
    float eps = estimate_epsilon(n, dist, 1, 0.5f);
    EXPECT_GT(eps, 0.0f);
    EXPECT_LE(eps, 2.0f);  // Should be ~1.0 at median.
}

TEST(EstimateEpsilon, TwoClusters) {
    // Two tight clusters: {0,1,2,3,4} and {100,101,102,103,104}.
    std::vector<float> positions = {0, 1, 2, 3, 4, 100, 101, 102, 103, 104};
    uint32_t n = static_cast<uint32_t>(positions.size());

    DistanceFunction dist = [&positions](uint32_t i, uint32_t j) -> float {
        return std::abs(positions[i] - positions[j]);
    };

    // With k=3, intra-cluster distances are ~1-3, inter-cluster ~96-104.
    // At 90th percentile, epsilon should reflect intra-cluster distances
    // for 8/10 points (90%), so should be a small value.
    float eps = estimate_epsilon(n, dist, 3, 0.8f);

    // Should be well below the inter-cluster gap.
    EXPECT_LT(eps, 50.0f);
    EXPECT_GT(eps, 0.0f);
}

TEST(EstimateEpsilon, PercentileMonotonic) {
    // Higher percentile → higher (or equal) epsilon.
    uint32_t n = 20;
    DistanceFunction dist = [](uint32_t i, uint32_t j) -> float {
        return std::abs(static_cast<float>(i) - static_cast<float>(j));
    };

    float eps_50 = estimate_epsilon(n, dist, 3, 0.5f);
    float eps_90 = estimate_epsilon(n, dist, 3, 0.9f);
    EXPECT_GE(eps_90, eps_50);
}

TEST(EstimateEpsilon, KMonotonic) {
    // Larger k → larger k-th NN distance → larger epsilon.
    uint32_t n = 20;
    DistanceFunction dist = [](uint32_t i, uint32_t j) -> float {
        return std::abs(static_cast<float>(i) - static_cast<float>(j));
    };

    float eps_k1 = estimate_epsilon(n, dist, 1, 0.5f);
    float eps_k5 = estimate_epsilon(n, dist, 5, 0.5f);
    EXPECT_GE(eps_k5, eps_k1);
}

// ---------------------------------------------------------------------------
// Point-cloud overload
// ---------------------------------------------------------------------------

TEST(EstimateEpsilon, PointCloudOverload) {
    // 2D points in two clusters.
    std::vector<std::vector<float>> points;
    // Cluster A around (0, 0).
    for (int i = 0; i < 10; ++i) {
        points.push_back({static_cast<float>(i) * 0.1f, 0.0f});
    }
    // Cluster B around (10, 0).
    for (int i = 0; i < 10; ++i) {
        points.push_back({10.0f + static_cast<float>(i) * 0.1f, 0.0f});
    }

    float eps = estimate_epsilon(points, 3, 0.9f);
    EXPECT_GT(eps, 0.0f);
    EXPECT_LT(eps, 5.0f);  // Should capture intra-cluster spacing.
}

TEST(EstimateEpsilon, PointCloudEmpty) {
    std::vector<std::vector<float>> points;
    EXPECT_FLOAT_EQ(estimate_epsilon(points, 3), 0.0f);
}

// ---------------------------------------------------------------------------
// Integration: auto-epsilon feeds into DBSCAN
// ---------------------------------------------------------------------------

TEST(EstimateEpsilon, IntegrationWithDBSCAN) {
    // Two tight clusters of 1D points.
    std::vector<std::vector<float>> points;
    for (int i = 0; i < 10; ++i) {
        points.push_back({static_cast<float>(i) * 0.1f});
    }
    for (int i = 0; i < 10; ++i) {
        points.push_back({10.0f + static_cast<float>(i) * 0.1f});
    }

    float eps = estimate_epsilon(points, 3, 0.9f);
    ASSERT_GT(eps, 0.0f);

    DBSCANConfig cfg;
    cfg.epsilon = eps;
    cfg.min_points = 3;

    DBSCAN dbscan(cfg);
    auto result = dbscan.cluster_points(points);

    // Should find exactly 2 clusters.
    EXPECT_EQ(result.num_clusters, 2u);
}

// ---------------------------------------------------------------------------
// kAutoEpsilon sentinel wired into DBSCAN::cluster_points
// ---------------------------------------------------------------------------

TEST(EstimateEpsilon, AutoEpsilonSentinelFindsTwoClusters) {
    // Two well-separated 1D blobs. With epsilon = kAutoEpsilon, the
    // point-based entry must estimate epsilon via the k-NN heuristic
    // (auto_epsilon_k = 5, auto_epsilon_percentile = 0.9 by default) and
    // still find both clusters.
    std::vector<std::vector<float>> points;
    for (int i = 0; i < 12; ++i) {
        points.push_back({static_cast<float>(i) * 0.05f, 0.0f});
    }
    for (int i = 0; i < 12; ++i) {
        points.push_back({20.0f + static_cast<float>(i) * 0.05f, 0.0f});
    }

    DBSCANConfig cfg;
    cfg.epsilon = kAutoEpsilon;
    cfg.min_points = 4;

    DBSCAN dbscan(cfg);
    auto result = dbscan.cluster_points(points);

    ASSERT_EQ(result.labels.size(), 24u);
    EXPECT_EQ(result.num_clusters, 2u);
    EXPECT_EQ(result.noise_count, 0u);

    for (std::size_t i = 0; i < 12; ++i) {
        EXPECT_EQ(result.labels[i], result.labels[0]);
    }
    for (std::size_t i = 12; i < 24; ++i) {
        EXPECT_EQ(result.labels[i], result.labels[12]);
    }
    EXPECT_NE(result.labels[0], result.labels[12]);
}

// ---------------------------------------------------------------------------
// Percentile clamping
// ---------------------------------------------------------------------------

TEST(EstimateEpsilon, PercentileClampedLow) {
    uint32_t n = 10;
    DistanceFunction dist = [](uint32_t i, uint32_t j) -> float {
        return std::abs(static_cast<float>(i) - static_cast<float>(j));
    };

    // Negative percentile should be clamped to 0.
    float eps = estimate_epsilon(n, dist, 2, -0.5f);
    EXPECT_GE(eps, 0.0f);
}

TEST(EstimateEpsilon, PercentileClampedHigh) {
    uint32_t n = 10;
    DistanceFunction dist = [](uint32_t i, uint32_t j) -> float {
        return std::abs(static_cast<float>(i) - static_cast<float>(j));
    };

    // Percentile > 1 should be clamped to 1.
    float eps = estimate_epsilon(n, dist, 2, 1.5f);
    EXPECT_GE(eps, 0.0f);
}
