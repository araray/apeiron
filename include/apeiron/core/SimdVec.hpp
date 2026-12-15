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
// Backend selection — Function Multiversioning (spec v1r1 §Graph):
//   - x86-64 (GCC/Clang): the kernels are compiled as a portable scalar
//     baseline plus optional target-attributed clones (AVX2+FMA and
//     AVX-512F+DQ). The best clone is chosen at RUNTIME from the host
//     CPU's capabilities, so one binary runs on any x86-64 CPU and still
//     uses the widest instruction set available. CMake's probes decide
//     which clones the compiler can build and pass that as the
//     APEIRON_FMV_AVX2 / APEIRON_FMV_AVX512 compile definitions.
//   - ARM64: NEON is architecture baseline; the NEON tier is compiled
//     unconditionally (APEIRON_FMV_NEON) and selected at compile time.
//   - Everything else — including MSVC, which has no target-attribute
//     multiversioning — uses the portable scalar tier.
//
// All functions operate on raw float arrays for zero-copy compatibility
// with memory-mapped VectorComponent data.
//
// ============================================================================

#pragma once

#include <cstddef>
#include <cstdint>
#include <cmath>
#include <string_view>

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

// ---- Runtime backend observability ----------------------------------------

/// Returns the name of the SIMD backend the kernels dispatch to, resolved
/// once per process from the host CPU's capabilities:
/// "scalar", "avx2", "avx512" (x86-64) or "neon" (ARM64).
[[nodiscard]] const char* active_backend() noexcept;

// ---- Testing hooks ---------------------------------------------------------

namespace detail {

/// Force the kernel dispatch table to a named backend for tests.
/// @param backend One of "scalar", "avx2", "avx512", "neon" — or "auto"
///                (or an empty view) to restore runtime detection.
/// @returns false, changing nothing, when the named backend was not
///          compiled into this build (see backend_compiled).
bool force_backend_for_tests(std::string_view backend) noexcept;

/// True when the named backend ("scalar", "avx2", "avx512", "neon")
/// is compiled into this build and can be selected. "auto" is always true.
[[nodiscard]] bool backend_compiled(std::string_view backend) noexcept;

/// True when the named backend is compiled AND this CPU can execute it.
/// A host whose resolver picks AVX-512 also runs the AVX2 clone, so tests
/// compare every clone the host supports, not only the selected one
/// (conformance review 7fea3c6: the AVX2 comparison skipped on AVX-512).
[[nodiscard]] bool backend_supported(std::string_view backend) noexcept;

} // namespace detail

} // namespace apeiron::core::simd
