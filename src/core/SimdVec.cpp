// src/core/SimdVec.cpp
// ============================================================================
// Apeiron — SIMD Vector Distance Kernels Implementation
// ============================================================================
//
// Three-tier implementation:
//   - AVX2+FMA: Processes 8 floats per cycle using 256-bit registers.
//   - NEON: Processes 4 floats per cycle using 128-bit registers.
//   - Scalar: Portable 4-way unrolled loop.
//
// Design notes:
//   - All kernels handle arbitrary dimensions (not just multiples of 8).
//   - Tail elements after the SIMD-width boundary are handled with a scalar
//     loop, keeping the hot path branch-free.
//   - Horizontal reduction uses pairwise adds for numerical stability.
//
// ============================================================================

#include "apeiron/core/SimdVec.hpp"

#include <algorithm>
#include <cmath>

namespace apeiron::core::simd {

// ============================================================================
// AVX2 + FMA implementation
// ============================================================================
#if defined(APEIRON_SIMD_AVX2)

float dot_product(const float* a, const float* b, std::size_t dim) noexcept {
    std::size_t i = 0;
    __m256 sum0 = _mm256_setzero_ps();
    __m256 sum1 = _mm256_setzero_ps();

    // Main loop: 16 elements per iteration (2 x 8-wide FMA)
    const std::size_t limit16 = (dim / 16) * 16;
    for (; i < limit16; i += 16) {
        __m256 va0 = _mm256_loadu_ps(a + i);
        __m256 vb0 = _mm256_loadu_ps(b + i);
        __m256 va1 = _mm256_loadu_ps(a + i + 8);
        __m256 vb1 = _mm256_loadu_ps(b + i + 8);
        sum0 = _mm256_fmadd_ps(va0, vb0, sum0);
        sum1 = _mm256_fmadd_ps(va1, vb1, sum1);
    }

    // Handle remaining 8-element block
    if (i + 8 <= dim) {
        __m256 va = _mm256_loadu_ps(a + i);
        __m256 vb = _mm256_loadu_ps(b + i);
        sum0 = _mm256_fmadd_ps(va, vb, sum0);
        i += 8;
    }

    // Merge accumulators
    sum0 = _mm256_add_ps(sum0, sum1);

    // Horizontal reduction: 8 → 4 → 2 → 1
    __m128 hi = _mm256_extractf128_ps(sum0, 1);
    __m128 lo = _mm256_castps256_ps128(sum0);
    __m128 s  = _mm_add_ps(lo, hi);
    s = _mm_hadd_ps(s, s);
    s = _mm_hadd_ps(s, s);
    float result = _mm_cvtss_f32(s);

    // Scalar tail
    for (; i < dim; ++i) {
        result += a[i] * b[i];
    }
    return result;
}

float distance_l2_sq(const float* a, const float* b, std::size_t dim) noexcept {
    std::size_t i = 0;
    __m256 sum0 = _mm256_setzero_ps();
    __m256 sum1 = _mm256_setzero_ps();

    const std::size_t limit16 = (dim / 16) * 16;
    for (; i < limit16; i += 16) {
        __m256 d0 = _mm256_sub_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i));
        __m256 d1 = _mm256_sub_ps(_mm256_loadu_ps(a + i + 8), _mm256_loadu_ps(b + i + 8));
        sum0 = _mm256_fmadd_ps(d0, d0, sum0);
        sum1 = _mm256_fmadd_ps(d1, d1, sum1);
    }

    if (i + 8 <= dim) {
        __m256 d = _mm256_sub_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i));
        sum0 = _mm256_fmadd_ps(d, d, sum0);
        i += 8;
    }

    sum0 = _mm256_add_ps(sum0, sum1);

    __m128 hi = _mm256_extractf128_ps(sum0, 1);
    __m128 lo = _mm256_castps256_ps128(sum0);
    __m128 s  = _mm_add_ps(lo, hi);
    s = _mm_hadd_ps(s, s);
    s = _mm_hadd_ps(s, s);
    float result = _mm_cvtss_f32(s);

    for (; i < dim; ++i) {
        float d = a[i] - b[i];
        result += d * d;
    }
    return result;
}

float norm_sq(const float* a, std::size_t dim) noexcept {
    std::size_t i = 0;
    __m256 sum = _mm256_setzero_ps();

    const std::size_t limit8 = (dim / 8) * 8;
    for (; i < limit8; i += 8) {
        __m256 va = _mm256_loadu_ps(a + i);
        sum = _mm256_fmadd_ps(va, va, sum);
    }

    __m128 hi = _mm256_extractf128_ps(sum, 1);
    __m128 lo = _mm256_castps256_ps128(sum);
    __m128 s  = _mm_add_ps(lo, hi);
    s = _mm_hadd_ps(s, s);
    s = _mm_hadd_ps(s, s);
    float result = _mm_cvtss_f32(s);

    for (; i < dim; ++i) {
        result += a[i] * a[i];
    }
    return result;
}

// ============================================================================
// NEON implementation
// ============================================================================
#elif defined(APEIRON_SIMD_NEON)

float dot_product(const float* a, const float* b, std::size_t dim) noexcept {
    std::size_t i = 0;
    float32x4_t sum0 = vdupq_n_f32(0.0f);
    float32x4_t sum1 = vdupq_n_f32(0.0f);

    const std::size_t limit8 = (dim / 8) * 8;
    for (; i < limit8; i += 8) {
        float32x4_t va0 = vld1q_f32(a + i);
        float32x4_t vb0 = vld1q_f32(b + i);
        float32x4_t va1 = vld1q_f32(a + i + 4);
        float32x4_t vb1 = vld1q_f32(b + i + 4);
        sum0 = vfmaq_f32(sum0, va0, vb0);
        sum1 = vfmaq_f32(sum1, va1, vb1);
    }

    if (i + 4 <= dim) {
        float32x4_t va = vld1q_f32(a + i);
        float32x4_t vb = vld1q_f32(b + i);
        sum0 = vfmaq_f32(sum0, va, vb);
        i += 4;
    }

    sum0 = vaddq_f32(sum0, sum1);
    float result = vaddvq_f32(sum0);

    for (; i < dim; ++i) {
        result += a[i] * b[i];
    }
    return result;
}

float distance_l2_sq(const float* a, const float* b, std::size_t dim) noexcept {
    std::size_t i = 0;
    float32x4_t sum0 = vdupq_n_f32(0.0f);
    float32x4_t sum1 = vdupq_n_f32(0.0f);

    const std::size_t limit8 = (dim / 8) * 8;
    for (; i < limit8; i += 8) {
        float32x4_t d0 = vsubq_f32(vld1q_f32(a + i), vld1q_f32(b + i));
        float32x4_t d1 = vsubq_f32(vld1q_f32(a + i + 4), vld1q_f32(b + i + 4));
        sum0 = vfmaq_f32(sum0, d0, d0);
        sum1 = vfmaq_f32(sum1, d1, d1);
    }

    if (i + 4 <= dim) {
        float32x4_t d = vsubq_f32(vld1q_f32(a + i), vld1q_f32(b + i));
        sum0 = vfmaq_f32(sum0, d, d);
        i += 4;
    }

    sum0 = vaddq_f32(sum0, sum1);
    float result = vaddvq_f32(sum0);

    for (; i < dim; ++i) {
        float d = a[i] - b[i];
        result += d * d;
    }
    return result;
}

float norm_sq(const float* a, std::size_t dim) noexcept {
    std::size_t i = 0;
    float32x4_t sum = vdupq_n_f32(0.0f);

    const std::size_t limit4 = (dim / 4) * 4;
    for (; i < limit4; i += 4) {
        float32x4_t va = vld1q_f32(a + i);
        sum = vfmaq_f32(sum, va, va);
    }

    float result = vaddvq_f32(sum);

    for (; i < dim; ++i) {
        result += a[i] * a[i];
    }
    return result;
}

// ============================================================================
// Scalar fallback
// ============================================================================
#else

float dot_product(const float* a, const float* b, std::size_t dim) noexcept {
    float sum0 = 0.0f, sum1 = 0.0f, sum2 = 0.0f, sum3 = 0.0f;

    const std::size_t limit4 = (dim / 4) * 4;
    std::size_t i = 0;
    for (; i < limit4; i += 4) {
        sum0 += a[i]     * b[i];
        sum1 += a[i + 1] * b[i + 1];
        sum2 += a[i + 2] * b[i + 2];
        sum3 += a[i + 3] * b[i + 3];
    }
    float result = (sum0 + sum1) + (sum2 + sum3);

    for (; i < dim; ++i) {
        result += a[i] * b[i];
    }
    return result;
}

float distance_l2_sq(const float* a, const float* b, std::size_t dim) noexcept {
    float sum0 = 0.0f, sum1 = 0.0f, sum2 = 0.0f, sum3 = 0.0f;

    const std::size_t limit4 = (dim / 4) * 4;
    std::size_t i = 0;
    for (; i < limit4; i += 4) {
        float d0 = a[i]     - b[i];
        float d1 = a[i + 1] - b[i + 1];
        float d2 = a[i + 2] - b[i + 2];
        float d3 = a[i + 3] - b[i + 3];
        sum0 += d0 * d0;
        sum1 += d1 * d1;
        sum2 += d2 * d2;
        sum3 += d3 * d3;
    }
    float result = (sum0 + sum1) + (sum2 + sum3);

    for (; i < dim; ++i) {
        float d = a[i] - b[i];
        result += d * d;
    }
    return result;
}

float norm_sq(const float* a, std::size_t dim) noexcept {
    float sum = 0.0f;
    for (std::size_t i = 0; i < dim; ++i) {
        sum += a[i] * a[i];
    }
    return sum;
}

#endif // SIMD tier selection

// ============================================================================
// SIMD backend identification (must be in this TU to reflect actual flags)
// ============================================================================

const char* simd_backend() noexcept {
#if defined(APEIRON_SIMD_AVX2)
    return "AVX2+FMA";
#elif defined(APEIRON_SIMD_NEON)
    return "NEON";
#else
    return "Scalar";
#endif
}

// ============================================================================
// Shared implementations (use the tier-specific dot_product / norm_sq)
// ============================================================================

float distance_l2(const float* a, const float* b, std::size_t dim) noexcept {
    return std::sqrt(distance_l2_sq(a, b, dim));
}

float distance_cosine(const float* a, const float* b, std::size_t dim) noexcept {
    float ab = dot_product(a, b, dim);
    float na = norm_sq(a, dim);
    float nb = norm_sq(b, dim);

    // Guard against zero-norm vectors
    float denom = std::sqrt(na * nb);
    if (denom < 1e-30f) {
        return 1.0f; // Undefined; treat as orthogonal
    }

    float cos_sim = ab / denom;
    // Clamp to [-1, 1] to handle floating-point rounding
    cos_sim = std::max(-1.0f, std::min(1.0f, cos_sim));
    return 1.0f - cos_sim;
}

float distance_ip(const float* a, const float* b, std::size_t dim) noexcept {
    return -dot_product(a, b, dim);
}

float normalize(float* a, std::size_t dim) noexcept {
    float ns = norm_sq(a, dim);
    if (ns < 1e-30f) {
        return 0.0f;
    }
    float inv_norm = 1.0f / std::sqrt(ns);
    for (std::size_t i = 0; i < dim; ++i) {
        a[i] *= inv_norm;
    }
    return std::sqrt(ns);
}

} // namespace apeiron::core::simd
