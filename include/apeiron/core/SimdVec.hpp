// include/apeiron/core/SimdVec.hpp
// ============================================================================
// Apeiron — SIMD Vector Distance Kernels
// ============================================================================
//
// Provides high-performance distance computations for embedding vectors.
// Supported metrics:
//   - L2 squared distance (Euclidean squared)
//   - Cosine distance (1 - cosine_similarity)
//   - Inner product (dot product)
//
// Implementation tiers (compile-time selection):
//   1. AVX2 + FMA (x86_64 with -mavx2 -mfma)
//   2. NEON (ARM64)
//   3. Scalar fallback (portable)
//
// All functions operate on raw float arrays for zero-copy compatibility
// with memory-mapped VectorComponent data.
//
// ============================================================================

#pragma once

#include <cstddef>
#include <cstdint>
#include <cmath>

// Detect SIMD capabilities at compile time
#if defined(__AVX2__) && defined(__FMA__)
    #define APEIRON_SIMD_AVX2 1
    #include <immintrin.h>
#elif defined(__ARM_NEON) || defined(__ARM_NEON__)
    #define APEIRON_SIMD_NEON 1
    #include <arm_neon.h>
#else
    #define APEIRON_SIMD_SCALAR 1
#endif

namespace apeiron::core::simd {

// ---- Distance metric enumeration ------------------------------------------

/// Supported distance metrics for HNSW.
enum class Metric : uint8_t {
    L2,     ///< Squared Euclidean distance: sum((a-b)^2)
    Cosine, ///< Cosine distance: 1 - (a·b) / (|a|·|b|)
    IP,     ///< Inner product distance: -a·b (for max inner product search)
};

// ---- Core kernel declarations ---------------------------------------------

/// Compute the dot product of two float vectors.
/// @param a First vector (must have at least `dim` elements).
/// @param b Second vector (must have at least `dim` elements).
/// @param dim Number of dimensions.
/// @returns The dot product a·b.
[[nodiscard]] float dot_product(const float* a, const float* b, std::size_t dim) noexcept;

/// Compute squared L2 (Euclidean) distance: sum((a[i] - b[i])^2).
/// @returns Squared Euclidean distance (always >= 0).
[[nodiscard]] float distance_l2_sq(const float* a, const float* b, std::size_t dim) noexcept;

/// Compute L2 (Euclidean) distance: sqrt(sum((a[i] - b[i])^2)).
/// @returns Euclidean distance (always >= 0).
[[nodiscard]] float distance_l2(const float* a, const float* b, std::size_t dim) noexcept;

/// Compute cosine distance: 1 - cosine_similarity(a, b).
/// @returns Value in [0, 2]. Returns 1.0 if either vector is zero-norm.
[[nodiscard]] float distance_cosine(const float* a, const float* b, std::size_t dim) noexcept;

/// Compute inner product distance: -(a·b).
/// Useful for maximum inner product search (MIPS) — lower is "closer".
[[nodiscard]] float distance_ip(const float* a, const float* b, std::size_t dim) noexcept;

/// Compute the L2 norm squared of a vector: sum(a[i]^2).
[[nodiscard]] float norm_sq(const float* a, std::size_t dim) noexcept;

/// Normalize a vector in-place to unit length.
/// @returns The original norm. If zero, vector is unchanged.
float normalize(float* a, std::size_t dim) noexcept;

// ---- Generic distance dispatcher ------------------------------------------

/// Compute distance between two vectors using the specified metric.
[[nodiscard]] inline float distance(
    const float* a, const float* b, std::size_t dim, Metric metric) noexcept
{
    switch (metric) {
        case Metric::L2:     return distance_l2_sq(a, b, dim);
        case Metric::Cosine: return distance_cosine(a, b, dim);
        case Metric::IP:     return distance_ip(a, b, dim);
    }
    return distance_l2_sq(a, b, dim); // unreachable
}

// ---- Compile-time SIMD info -----------------------------------------------

/// Returns a string identifying the active SIMD backend.
/// Defined in SimdVec.cpp so it reflects the SIMD flags applied to that TU.
[[nodiscard]] const char* simd_backend() noexcept;

} // namespace apeiron::core::simd
