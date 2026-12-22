// tests/test_simd_vec.cpp
// ============================================================================
// Apeiron — SIMD Vector Distance Kernel Tests
// ============================================================================

#include "apeiron/core/SimdVec.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <numeric>
#include <random>
#include <vector>

using namespace apeiron::core::simd;

// ---- Helpers --------------------------------------------------------------

/// Generate a vector of n random floats in [-1, 1].
static std::vector<float> random_vec(std::size_t n, uint64_t seed = 42) {
    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    std::vector<float> v(n);
    for (auto& x : v) x = dist(rng);
    return v;
}

/// Naive scalar dot product for reference.
static float naive_dot(const float* a, const float* b, std::size_t dim) {
    double sum = 0.0; // double for precision comparison
    for (std::size_t i = 0; i < dim; ++i) {
        sum += static_cast<double>(a[i]) * static_cast<double>(b[i]);
    }
    return static_cast<float>(sum);
}

/// Naive scalar L2 squared distance for reference.
static float naive_l2_sq(const float* a, const float* b, std::size_t dim) {
    double sum = 0.0;
    for (std::size_t i = 0; i < dim; ++i) {
        double d = static_cast<double>(a[i]) - static_cast<double>(b[i]);
        sum += d * d;
    }
    return static_cast<float>(sum);
}

/// Naive cosine distance for reference.
static float naive_cosine(const float* a, const float* b, std::size_t dim) {
    double ab = 0.0, aa = 0.0, bb = 0.0;
    for (std::size_t i = 0; i < dim; ++i) {
        ab += static_cast<double>(a[i]) * static_cast<double>(b[i]);
        aa += static_cast<double>(a[i]) * static_cast<double>(a[i]);
        bb += static_cast<double>(b[i]) * static_cast<double>(b[i]);
    }
    double denom = std::sqrt(aa * bb);
    if (denom < 1e-30) return 1.0f;
    double cos_sim = ab / denom;
    cos_sim = std::max(-1.0, std::min(1.0, cos_sim));
    return static_cast<float>(1.0 - cos_sim);
}

// ============================================================================
// Backend identification
// ============================================================================

TEST(SimdVec, BackendIdentification) {
    const char* backend = active_backend();
    ASSERT_NE(backend, nullptr);
    // Must be one of the known backends
    EXPECT_TRUE(
        std::string(backend) == "scalar" ||
        std::string(backend) == "avx2" ||
        std::string(backend) == "avx512" ||
        std::string(backend) == "neon"
    ) << "Unknown backend: " << backend;
}

// ============================================================================
// Dot Product
// ============================================================================

TEST(SimdVec, DotProduct_ZeroVectors) {
    std::vector<float> a(128, 0.0f);
    std::vector<float> b(128, 0.0f);
    EXPECT_FLOAT_EQ(dot_product(a.data(), b.data(), 128), 0.0f);
}

TEST(SimdVec, DotProduct_IdenticalVectors) {
    std::vector<float> a = {1.0f, 2.0f, 3.0f, 4.0f};
    float expected = 1.0f + 4.0f + 9.0f + 16.0f; // 30.0
    EXPECT_FLOAT_EQ(dot_product(a.data(), a.data(), 4), expected);
}

TEST(SimdVec, DotProduct_OrthogonalVectors) {
    std::vector<float> a = {1.0f, 0.0f, 0.0f, 0.0f};
    std::vector<float> b = {0.0f, 1.0f, 0.0f, 0.0f};
    EXPECT_FLOAT_EQ(dot_product(a.data(), b.data(), 4), 0.0f);
}

TEST(SimdVec, DotProduct_SmallDimensions) {
    // Test with dim=1, 2, 3, 5, 7 (non-SIMD-aligned sizes)
    for (const std::size_t dim : std::initializer_list<std::size_t>{1, 2, 3, 5, 7}) {
        auto a = random_vec(dim, 100 + dim);
        auto b = random_vec(dim, 200 + dim);
        float expected = naive_dot(a.data(), b.data(), dim);
        float actual = dot_product(a.data(), b.data(), dim);
        EXPECT_NEAR(actual, expected, std::abs(expected) * 1e-5f + 1e-6f)
            << "dim=" << dim;
    }
}

TEST(SimdVec, DotProduct_LargeDimension_1536) {
    auto a = random_vec(1536, 42);
    auto b = random_vec(1536, 43);
    float expected = naive_dot(a.data(), b.data(), 1536);
    float actual = dot_product(a.data(), b.data(), 1536);
    EXPECT_NEAR(actual, expected, std::abs(expected) * 1e-4f + 1e-5f);
}

TEST(SimdVec, DotProduct_NonAlignedDimensions) {
    // Test dims that are not multiples of 8 (AVX2) or 4 (NEON)
    for (const std::size_t dim : std::initializer_list<std::size_t>{9, 15, 17, 31, 33, 63, 65, 127, 129}) {
        auto a = random_vec(dim, dim * 7);
        auto b = random_vec(dim, dim * 13);
        float expected = naive_dot(a.data(), b.data(), dim);
        float actual = dot_product(a.data(), b.data(), dim);
        EXPECT_NEAR(actual, expected, std::abs(expected) * 1e-4f + 1e-5f)
            << "dim=" << dim;
    }
}

// ============================================================================
// L2 Squared Distance
// ============================================================================

TEST(SimdVec, L2Sq_ZeroDistance) {
    auto a = random_vec(256, 77);
    EXPECT_FLOAT_EQ(distance_l2_sq(a.data(), a.data(), 256), 0.0f);
}

TEST(SimdVec, L2Sq_KnownDistance) {
    std::vector<float> a = {0.0f, 0.0f, 0.0f};
    std::vector<float> b = {3.0f, 4.0f, 0.0f};
    EXPECT_FLOAT_EQ(distance_l2_sq(a.data(), b.data(), 3), 25.0f);
}

TEST(SimdVec, L2Sq_Symmetric) {
    auto a = random_vec(384, 10);
    auto b = random_vec(384, 20);
    float d_ab = distance_l2_sq(a.data(), b.data(), 384);
    float d_ba = distance_l2_sq(b.data(), a.data(), 384);
    EXPECT_FLOAT_EQ(d_ab, d_ba);
}

TEST(SimdVec, L2Sq_NonNegative) {
    auto a = random_vec(512, 30);
    auto b = random_vec(512, 40);
    EXPECT_GE(distance_l2_sq(a.data(), b.data(), 512), 0.0f);
}

TEST(SimdVec, L2Sq_MatchesNaive_1536) {
    auto a = random_vec(1536, 50);
    auto b = random_vec(1536, 60);
    float expected = naive_l2_sq(a.data(), b.data(), 1536);
    float actual = distance_l2_sq(a.data(), b.data(), 1536);
    EXPECT_NEAR(actual, expected, std::abs(expected) * 1e-4f + 1e-5f);
}

TEST(SimdVec, L2Sq_SmallDimensions) {
    for (const std::size_t dim : std::initializer_list<std::size_t>{1, 2, 3, 5, 7, 11}) {
        auto a = random_vec(dim, 300 + dim);
        auto b = random_vec(dim, 400 + dim);
        float expected = naive_l2_sq(a.data(), b.data(), dim);
        float actual = distance_l2_sq(a.data(), b.data(), dim);
        EXPECT_NEAR(actual, expected, std::abs(expected) * 1e-5f + 1e-6f)
            << "dim=" << dim;
    }
}

// ============================================================================
// Cosine Distance
// ============================================================================

TEST(SimdVec, Cosine_IdenticalVectors) {
    auto a = random_vec(128, 55);
    // Cosine distance of a vector with itself = 0
    EXPECT_NEAR(distance_cosine(a.data(), a.data(), 128), 0.0f, 1e-5f);
}

TEST(SimdVec, Cosine_OppositeVectors) {
    auto a = random_vec(64, 66);
    std::vector<float> neg_a(64);
    for (std::size_t i = 0; i < 64; ++i) neg_a[i] = -a[i];
    // Cosine distance of a vector with its negation = 2
    EXPECT_NEAR(distance_cosine(a.data(), neg_a.data(), 64), 2.0f, 1e-5f);
}

TEST(SimdVec, Cosine_OrthogonalVectors) {
    std::vector<float> a = {1.0f, 0.0f};
    std::vector<float> b = {0.0f, 1.0f};
    // Cosine distance of orthogonal vectors = 1
    EXPECT_NEAR(distance_cosine(a.data(), b.data(), 2), 1.0f, 1e-5f);
}

TEST(SimdVec, Cosine_ZeroVector) {
    std::vector<float> zero(128, 0.0f);
    auto a = random_vec(128, 77);
    // Zero vector → cosine distance = 1 (treated as orthogonal)
    EXPECT_FLOAT_EQ(distance_cosine(a.data(), zero.data(), 128), 1.0f);
}

TEST(SimdVec, Cosine_Symmetric) {
    auto a = random_vec(768, 88);
    auto b = random_vec(768, 99);
    float d_ab = distance_cosine(a.data(), b.data(), 768);
    float d_ba = distance_cosine(b.data(), a.data(), 768);
    EXPECT_NEAR(d_ab, d_ba, 1e-6f);
}

TEST(SimdVec, Cosine_InRange) {
    auto a = random_vec(1536, 110);
    auto b = random_vec(1536, 120);
    float d = distance_cosine(a.data(), b.data(), 1536);
    EXPECT_GE(d, 0.0f);
    EXPECT_LE(d, 2.0f);
}

TEST(SimdVec, Cosine_MatchesNaive_1536) {
    auto a = random_vec(1536, 130);
    auto b = random_vec(1536, 140);
    float expected = naive_cosine(a.data(), b.data(), 1536);
    float actual = distance_cosine(a.data(), b.data(), 1536);
    EXPECT_NEAR(actual, expected, 1e-4f);
}

// ============================================================================
// Inner Product Distance
// ============================================================================

TEST(SimdVec, IP_NegatedDot) {
    auto a = random_vec(256, 150);
    auto b = random_vec(256, 160);
    float dp = dot_product(a.data(), b.data(), 256);
    float ip = distance_ip(a.data(), b.data(), 256);
    EXPECT_FLOAT_EQ(ip, -dp);
}

// ============================================================================
// Norm
// ============================================================================

TEST(SimdVec, NormSq_KnownVector) {
    std::vector<float> a = {3.0f, 4.0f};
    EXPECT_FLOAT_EQ(norm_sq(a.data(), 2), 25.0f);
}

TEST(SimdVec, NormSq_ZeroVector) {
    std::vector<float> a(128, 0.0f);
    EXPECT_FLOAT_EQ(norm_sq(a.data(), 128), 0.0f);
}

TEST(SimdVec, NormSq_UnitVector) {
    std::vector<float> a(512, 0.0f);
    a[0] = 1.0f;
    EXPECT_FLOAT_EQ(norm_sq(a.data(), 512), 1.0f);
}

// ============================================================================
// Normalize
// ============================================================================

TEST(SimdVec, Normalize_UnitLength) {
    auto a = random_vec(384, 170);
    float orig_norm = normalize(a.data(), 384);
    EXPECT_GT(orig_norm, 0.0f);
    float new_norm_sq = norm_sq(a.data(), 384);
    EXPECT_NEAR(new_norm_sq, 1.0f, 1e-4f);
}

TEST(SimdVec, Normalize_ZeroVector_Unchanged) {
    std::vector<float> a(64, 0.0f);
    float result = normalize(a.data(), 64);
    EXPECT_FLOAT_EQ(result, 0.0f);
    for (auto v : a) {
        EXPECT_FLOAT_EQ(v, 0.0f);
    }
}

TEST(SimdVec, Normalize_PreservesDirection) {
    auto a = random_vec(128, 180);
    auto original = a;
    normalize(a.data(), 128);

    // After normalization, direction should be the same:
    // a_normalized should be proportional to original
    float ratio = original[0] != 0.0f ? a[0] / original[0] : 0.0f;
    for (std::size_t i = 1; i < 128; ++i) {
        if (std::abs(original[i]) > 1e-6f) {
            float r = a[i] / original[i];
            EXPECT_NEAR(r, ratio, 1e-4f) << "index=" << i;
        }
    }
}

// ============================================================================
// Distance dispatcher
// ============================================================================

TEST(SimdVec, DistanceDispatcher_L2) {
    auto a = random_vec(64, 190);
    auto b = random_vec(64, 200);
    EXPECT_FLOAT_EQ(
        distance(a.data(), b.data(), 64, Metric::L2),
        distance_l2_sq(a.data(), b.data(), 64));
}

TEST(SimdVec, DistanceDispatcher_Cosine) {
    auto a = random_vec(64, 210);
    auto b = random_vec(64, 220);
    EXPECT_FLOAT_EQ(
        distance(a.data(), b.data(), 64, Metric::Cosine),
        distance_cosine(a.data(), b.data(), 64));
}

TEST(SimdVec, DistanceDispatcher_IP) {
    auto a = random_vec(64, 230);
    auto b = random_vec(64, 240);
    EXPECT_FLOAT_EQ(
        distance(a.data(), b.data(), 64, Metric::IP),
        distance_ip(a.data(), b.data(), 64));
}

// ============================================================================
// Function multiversioning: dispatch table, forcing hook, cross-backend
// equivalence (spec v1r1 §Graph)
// ============================================================================

/// Restores automatic runtime backend detection when the test scope ends,
/// whatever the assertions inside did.
struct BackendGuard {
    ~BackendGuard() { detail::force_backend_for_tests("auto"); }
};

TEST(SimdVec, ForceBackend_RejectsUnknownName) {
    BackendGuard guard;
    const std::string before = active_backend();
    EXPECT_FALSE(detail::force_backend_for_tests("sse2"));
    EXPECT_EQ(std::string(active_backend()), before);
}

TEST(SimdVec, ForcedScalar_MatchesNaive) {
    // The scalar tier is the default only on hosts without AVX2, so pin its
    // correctness explicitly by forcing it against the double-precision
    // reference. Dims include non-multiples of 4 (scalar tail path).
    BackendGuard guard;
    ASSERT_TRUE(detail::force_backend_for_tests("scalar"));
    EXPECT_STREQ(active_backend(), "scalar");

    for (const std::size_t dim : std::initializer_list<std::size_t>{1, 2, 3, 5, 7, 8, 9, 15, 16, 17, 31, 33, 63, 65,
                            127, 128, 129, 1536}) {
        auto a = random_vec(dim, 900 + dim);
        auto b = random_vec(dim, 910 + dim);

        float expected_dot = naive_dot(a.data(), b.data(), dim);
        float expected_l2 = naive_l2_sq(a.data(), b.data(), dim);
        float expected_norm = naive_dot(a.data(), a.data(), dim);

        EXPECT_NEAR(dot_product(a.data(), b.data(), dim),
                    expected_dot, std::abs(expected_dot) * 1e-4f + 1e-5f)
            << "dim=" << dim;
        EXPECT_NEAR(distance_l2_sq(a.data(), b.data(), dim),
                    expected_l2, std::abs(expected_l2) * 1e-4f + 1e-5f)
            << "dim=" << dim;
        EXPECT_NEAR(norm_sq(a.data(), dim),
                    expected_norm, std::abs(expected_norm) * 1e-4f + 1e-5f)
            << "dim=" << dim;
    }
}

namespace {

uint32_t bits(float f) {
    uint32_t u;
    std::memcpy(&u, &f, sizeof u);
    return u;
}

/// The canonical order of SimdVec.cpp, written out independently: sixteen
/// partial sums over whole blocks of 16, one block of 8 into the low eight,
/// the fold (s[j] + s[j+8], then + 4 apart, then pairs), then the tail in
/// order; every product and sum rounded on its own.
float canonical_sum(const std::vector<float>& x, const std::vector<float>& y) {
    volatile float s[16] = {};
    std::size_t i = 0;
    const std::size_t n = x.size();
    for (; i + 16 <= n; i += 16)
        for (std::size_t j = 0; j < 16; ++j) {
            const volatile float p = x[i + j] * y[i + j];
            s[j] = s[j] + p;
        }
    if (i + 8 <= n) {
        for (std::size_t j = 0; j < 8; ++j) {
            const volatile float p = x[i + j] * y[i + j];
            s[j] = s[j] + p;
        }
        i += 8;
    }
    volatile float t[8], u[4];
    for (std::size_t j = 0; j < 8; ++j) t[j] = s[j] + s[j + 8];
    for (std::size_t j = 0; j < 4; ++j) u[j] = t[j] + t[j + 4];
    const volatile float lo = u[0] + u[1], hi = u[2] + u[3];
    volatile float r = lo + hi;
    for (; i < n; ++i) {
        const volatile float p = x[i] * y[i];
        r = r + p;
    }
    return r;
}

/// Compare a vector clone with the scalar kernels on every tail shape.
/// Runs whenever the host can execute the clone, whichever one the
/// resolver selected.
void expect_clone_matches_scalar(const char* clone) {
    if (!detail::backend_compiled(clone)) {
        GTEST_SKIP() << clone << " clone not compiled by this toolchain";
    }
    if (!detail::backend_supported(clone)) {
        GTEST_SKIP() << "host CPU cannot execute the " << clone << " clone";
    }

    BackendGuard guard;

    // Dims include non-multiples of 8/16 to exercise every tail shape.
    for (const std::size_t dim : std::initializer_list<std::size_t>{1, 2, 3, 5, 7, 8, 9, 15, 16, 17, 31, 33, 63,
                            64, 65, 127, 128, 129, 1536}) {
        auto a = random_vec(dim, 950 + dim);
        auto b = random_vec(dim, 960 + dim);

        ASSERT_TRUE(detail::force_backend_for_tests("scalar"));
        float s_dot = dot_product(a.data(), b.data(), dim);
        float s_l2 = distance_l2_sq(a.data(), b.data(), dim);
        float s_norm = norm_sq(a.data(), dim);
        float s_cos = distance_cosine(a.data(), b.data(), dim);

        ASSERT_TRUE(detail::force_backend_for_tests(clone));
        EXPECT_STREQ(active_backend(), clone);
        float v_dot = dot_product(a.data(), b.data(), dim);
        float v_l2 = distance_l2_sq(a.data(), b.data(), dim);
        float v_norm = norm_sq(a.data(), dim);
        float v_cos = distance_cosine(a.data(), b.data(), dim);

        // One summation order for every x86 backend (review 6ae6cee): the
        // clone computes the same rounded operations in the same order, so
        // the results are equal bit for bit, not merely close.
        EXPECT_EQ(bits(s_dot), bits(v_dot)) << clone << " dot dim=" << dim;
        EXPECT_EQ(bits(s_l2), bits(v_l2)) << clone << " l2 dim=" << dim;
        EXPECT_EQ(bits(s_norm), bits(v_norm)) << clone << " norm dim=" << dim;
        EXPECT_EQ(bits(s_cos), bits(v_cos)) << clone << " cosine dim=" << dim;
    }
}

} // namespace

TEST(SimdVec, ForcedBackend_ScalarVsAvx2_Equivalence) {
    expect_clone_matches_scalar("avx2");
}

TEST(SimdVec, ForcedBackend_ScalarVsAvx512_Equivalence) {
    expect_clone_matches_scalar("avx512");
}

TEST(SimdVec, BackendSupportFollowsTheCpuNotTheSelection) {
    // The selected backend is always executable, scalar always is, and a
    // host that selected AVX-512 can also run the AVX2 clone when built.
    EXPECT_TRUE(detail::backend_supported("scalar"));
    EXPECT_TRUE(detail::backend_supported(active_backend()));
    EXPECT_FALSE(detail::backend_supported("no-such-backend"));
    if (std::string(active_backend()) == "avx512" && detail::backend_compiled("avx2")) {
        EXPECT_TRUE(detail::backend_supported("avx2"));
    }
}

TEST(SimdVec, Avx512Clone_PresentInDispatchTable_CompileOnly) {
    // Verifies the AVX-512 clone exists and is selectable in the dispatch
    // table WITHOUT executing it: the development host has no AVX-512, and
    // calling the clone there would fault. Only the table lookup runs.
    if (!detail::backend_compiled("avx512")) {
        GTEST_SKIP() << "avx512 clone not compiled by this toolchain";
    }

    const std::string auto_name = active_backend();
    BackendGuard guard;

    ASSERT_TRUE(detail::force_backend_for_tests("avx512"));
    EXPECT_STREQ(active_backend(), "avx512");

    // Restoring auto re-detects from CPU capabilities.
    ASSERT_TRUE(detail::force_backend_for_tests("auto"));
    EXPECT_EQ(std::string(active_backend()), auto_name);
}

// The scalar baseline (which every clone matches bit for bit) follows the
// documented canonical order exactly, so the order is pinned on any host,
// including one without an AVX clone.
TEST(SimdVec, TheScalarKernelsFollowTheCanonicalOrder) {
    BackendGuard guard;
    ASSERT_TRUE(detail::force_backend_for_tests("scalar"));
    for (const std::size_t dim : std::initializer_list<std::size_t>{1, 7, 8, 9, 15, 16, 17, 23, 24, 25, 31, 32,
                                                                    33, 40, 47, 48, 63, 64, 65, 129, 384, 1536}) {
        const auto a = random_vec(dim, 1700 + dim);
        const auto b = random_vec(dim, 1800 + dim);
        std::vector<float> d(dim);
        for (std::size_t i = 0; i < dim; ++i) {
            const volatile float x = a[i] - b[i];
            d[i] = x;
        }
        EXPECT_EQ(bits(dot_product(a.data(), b.data(), dim)), bits(canonical_sum(a, b))) << "dot dim=" << dim;
        EXPECT_EQ(bits(distance_l2_sq(a.data(), b.data(), dim)), bits(canonical_sum(d, d))) << "l2 dim=" << dim;
        EXPECT_EQ(bits(norm_sq(a.data(), dim)), bits(canonical_sum(a, a))) << "norm dim=" << dim;
    }
}
