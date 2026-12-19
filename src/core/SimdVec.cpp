// src/core/SimdVec.cpp
// ============================================================================
// Apeiron — SIMD Vector Distance Kernels Implementation
// ============================================================================
//
// Function Multiversioning (spec v1r1 §Graph): this translation unit is
// compiled WITHOUT global SIMD flags, so the baseline code runs on any CPU
// of its architecture. Faster tiers are compiled as clones guarded by
// target attributes and selected ONCE at runtime:
//
//   x86-64 (GCC/Clang): scalar baseline + "avx2,fma" clone +
//                         "avx512f,avx512dq" clone, for whichever clones
//                         the CMake probes could build (APEIRON_FMV_AVX2 /
//                         APEIRON_FMV_AVX512). Chosen via
//                         __builtin_cpu_supports at first use.
//   ARM64:                NEON is architecture baseline; the NEON kernels
//                         are the compiled tier (compile-time selection).
//   MSVC + /arch:AVX2:   single compile-time AVX2 tier (MSVC has no
//                         target-attribute multiversioning).
//
// Design notes:
//   - All kernels handle arbitrary dimensions (not just multiples of the
//     SIMD width); tail elements run through a scalar loop.
//   - distance_l2 / distance_cosine / distance_ip / normalize are shared
//     above the dispatch and reach SIMD only through the three dispatched
//     primitives: dot_product, distance_l2_sq, norm_sq.
//   - The dispatch table is resolved once (relaxed atomic; concurrent first
//     calls all store the same deterministic pick) and can be overridden
//     for tests via simd::detail::force_backend_for_tests.
//
// ============================================================================

#include "apeiron/core/SimdVec.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <string_view>

// x86 intrinsics are usable inside target-attributed clones without any
// global SIMD flags; include them only when a clone (or a compile-time
// AVX tier) can exist.
#if defined(APEIRON_FMV_AVX2) || defined(APEIRON_FMV_AVX512) || \
    (defined(_MSC_VER) && defined(__AVX2__))
    #include <immintrin.h>
#endif
#if defined(APEIRON_FMV_NEON)
    #include <arm_neon.h>
#endif

namespace apeiron::core::simd {

// Vectors may come straight from the arena's blob heap, where a block
// appended after variable-length text has no alignment. The SIMD loops use
// unaligned loads; scalar reads go through ld(), which reads the bytes
// (the same single load on x86) instead of dereferencing a misaligned
// float*, which is undefined behaviour.
static inline float ld(const float *p, std::size_t i) noexcept {
  float v;
  std::memcpy(&v, reinterpret_cast<const unsigned char *>(p) + i * sizeof(float), sizeof v);
  return v;
}

namespace {

// ---- Which kernel sets this build contains ----------------------------------
//
// The CMake probes (CMakeLists.txt) are the single source of truth for the
// x86 clones. MSVC keeps a compile-time AVX2 tier when the user passed
// /arch:AVX2 globally (the binary then requires an AVX2 host).
#if defined(APEIRON_FMV_AVX2) || (defined(_MSC_VER) && defined(__AVX2__) && defined(__FMA__))
    #define APEIRON_KERN_AVX2 1
#endif
#if defined(APEIRON_FMV_AVX512)
    #define APEIRON_KERN_AVX512 1
#endif

// Runtime dispatch needs the GCC/Clang target attribute plus
// __builtin_cpu_supports. CMake verified the exact mechanism before
// defining APEIRON_FMV_AVX2 / APEIRON_FMV_AVX512.
#if defined(__x86_64__) && !defined(_MSC_VER) && \
    (defined(__GNUC__) || defined(__clang__))
    #define APEIRON_FMV_RUNTIME 1
    #define APEIRON_TARGET(isa) __attribute__((target(isa)))
#else
    #define APEIRON_TARGET(isa)
#endif

// ---- Dispatch table ---------------------------------------------------------

struct Kernels {
    float (*dot)(const float*, const float*, std::size_t) noexcept;
    float (*l2_sq)(const float*, const float*, std::size_t) noexcept;
    float (*norm_sq)(const float*, std::size_t) noexcept;
    const char* name;
};

// ============================================================================
// Scalar kernels (portable baseline, always compiled on non-NEON targets)
// ============================================================================
#if !defined(APEIRON_FMV_NEON)

float dot_scalar(const float *a, const float *b, std::size_t dim) noexcept {
  float sum0 = 0.0f, sum1 = 0.0f, sum2 = 0.0f, sum3 = 0.0f;

  const std::size_t limit4 = (dim / 4) * 4;
  std::size_t i = 0;
  for (; i < limit4; i += 4) {
    sum0 += ld(a, i) * ld(b, i);
    sum1 += ld(a, i + 1) * ld(b, i + 1);
    sum2 += ld(a, i + 2) * ld(b, i + 2);
    sum3 += ld(a, i + 3) * ld(b, i + 3);
  }
  float result = (sum0 + sum1) + (sum2 + sum3);

  for (; i < dim; ++i) {
    result += ld(a, i) * ld(b, i);
  }
  return result;
}

float l2_sq_scalar(const float *a, const float *b, std::size_t dim) noexcept {
  float sum0 = 0.0f, sum1 = 0.0f, sum2 = 0.0f, sum3 = 0.0f;

  const std::size_t limit4 = (dim / 4) * 4;
  std::size_t i = 0;
  for (; i < limit4; i += 4) {
    float d0 = ld(a, i) - ld(b, i);
    float d1 = ld(a, i + 1) - ld(b, i + 1);
    float d2 = ld(a, i + 2) - ld(b, i + 2);
    float d3 = ld(a, i + 3) - ld(b, i + 3);
    sum0 += d0 * d0;
    sum1 += d1 * d1;
    sum2 += d2 * d2;
    sum3 += d3 * d3;
  }
  float result = (sum0 + sum1) + (sum2 + sum3);

  for (; i < dim; ++i) {
    float d = ld(a, i) - ld(b, i);
    result += d * d;
  }
  return result;
}

float norm_sq_scalar(const float *a, std::size_t dim) noexcept {
  float sum = 0.0f;
  for (std::size_t i = 0; i < dim; ++i) {
    sum += ld(a, i) * ld(a, i);
  }
  return sum;
}

constexpr Kernels k_baseline{dot_scalar, l2_sq_scalar, norm_sq_scalar, "scalar"};

#endif // scalar baseline

// ============================================================================
// NEON kernels (ARM64 baseline — compile-time tier, as NEON is mandatory
// in ARMv8-A)
// ============================================================================
#if defined(APEIRON_FMV_NEON)

float dot_neon(const float *a, const float *b, std::size_t dim) noexcept {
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
    result += ld(a, i) * ld(b, i);
  }
  return result;
}

float l2_sq_neon(const float *a, const float *b, std::size_t dim) noexcept {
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
    float d = ld(a, i) - ld(b, i);
    result += d * d;
  }
  return result;
}

float norm_sq_neon(const float *a, std::size_t dim) noexcept {
  std::size_t i = 0;
  float32x4_t sum = vdupq_n_f32(0.0f);

  const std::size_t limit4 = (dim / 4) * 4;
  for (; i < limit4; i += 4) {
    float32x4_t va = vld1q_f32(a + i);
    sum = vfmaq_f32(sum, va, va);
  }

  float result = vaddvq_f32(sum);

  for (; i < dim; ++i) {
    result += ld(a, i) * ld(a, i);
  }
  return result;
}

constexpr Kernels k_baseline{dot_neon, l2_sq_neon, norm_sq_neon, "neon"};

#endif // NEON baseline

// ============================================================================
// AVX2 + FMA clone — 256-bit registers, 8 floats per instruction
// ============================================================================
#if defined(APEIRON_KERN_AVX2)

APEIRON_TARGET("avx2,fma")
float dot_avx2(const float *a, const float *b, std::size_t dim) noexcept {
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
  __m128 s = _mm_add_ps(lo, hi);
  s = _mm_hadd_ps(s, s);
  s = _mm_hadd_ps(s, s);
  float result = _mm_cvtss_f32(s);

  // Scalar tail
  for (; i < dim; ++i) {
    result += ld(a, i) * ld(b, i);
  }
  return result;
}

APEIRON_TARGET("avx2,fma")
float l2_sq_avx2(const float *a, const float *b, std::size_t dim) noexcept {
  std::size_t i = 0;
  __m256 sum0 = _mm256_setzero_ps();
  __m256 sum1 = _mm256_setzero_ps();

  const std::size_t limit16 = (dim / 16) * 16;
  for (; i < limit16; i += 16) {
    __m256 d0 = _mm256_sub_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i));
    __m256 d1 =
        _mm256_sub_ps(_mm256_loadu_ps(a + i + 8), _mm256_loadu_ps(b + i + 8));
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
  __m128 s = _mm_add_ps(lo, hi);
  s = _mm_hadd_ps(s, s);
  s = _mm_hadd_ps(s, s);
  float result = _mm_cvtss_f32(s);

  for (; i < dim; ++i) {
    float d = ld(a, i) - ld(b, i);
    result += d * d;
  }
  return result;
}

APEIRON_TARGET("avx2,fma")
float norm_sq_avx2(const float *a, std::size_t dim) noexcept {
  std::size_t i = 0;
  __m256 sum = _mm256_setzero_ps();

  const std::size_t limit8 = (dim / 8) * 8;
  for (; i < limit8; i += 8) {
    __m256 va = _mm256_loadu_ps(a + i);
    sum = _mm256_fmadd_ps(va, va, sum);
  }

  __m128 hi = _mm256_extractf128_ps(sum, 1);
  __m128 lo = _mm256_castps256_ps128(sum);
  __m128 s = _mm_add_ps(lo, hi);
  s = _mm_hadd_ps(s, s);
  s = _mm_hadd_ps(s, s);
  float result = _mm_cvtss_f32(s);

  for (; i < dim; ++i) {
    result += ld(a, i) * ld(a, i);
  }
  return result;
}

constexpr Kernels k_avx2{dot_avx2, l2_sq_avx2, norm_sq_avx2, "avx2"};

#endif // AVX2 clone

// ============================================================================
// AVX-512 clone — 512-bit registers, 16 floats per instruction
// (v1r0 plan: "AVX-512 processes 16 floats at once")
// ============================================================================
#if defined(APEIRON_KERN_AVX512)

APEIRON_TARGET("avx512f,avx512dq")
float dot_avx512(const float *a, const float *b, std::size_t dim) noexcept {
  std::size_t i = 0;
  __m512 sum0 = _mm512_setzero_ps();
  __m512 sum1 = _mm512_setzero_ps();

  // Main loop: 32 elements per iteration (2 x 16-wide FMA)
  const std::size_t limit32 = (dim / 32) * 32;
  for (; i < limit32; i += 32) {
    __m512 va0 = _mm512_loadu_ps(a + i);
    __m512 vb0 = _mm512_loadu_ps(b + i);
    __m512 va1 = _mm512_loadu_ps(a + i + 16);
    __m512 vb1 = _mm512_loadu_ps(b + i + 16);
    sum0 = _mm512_fmadd_ps(va0, vb0, sum0);
    sum1 = _mm512_fmadd_ps(va1, vb1, sum1);
  }

  // Handle remaining 16-element block
  if (i + 16 <= dim) {
    __m512 va = _mm512_loadu_ps(a + i);
    __m512 vb = _mm512_loadu_ps(b + i);
    sum0 = _mm512_fmadd_ps(va, vb, sum0);
    i += 16;
  }

  // Merge accumulators
  sum0 = _mm512_add_ps(sum0, sum1);
  float result = _mm512_reduce_add_ps(sum0);

  // Scalar tail
  for (; i < dim; ++i) {
    result += ld(a, i) * ld(b, i);
  }
  return result;
}

APEIRON_TARGET("avx512f,avx512dq")
float l2_sq_avx512(const float *a, const float *b, std::size_t dim) noexcept {
  std::size_t i = 0;
  __m512 sum0 = _mm512_setzero_ps();
  __m512 sum1 = _mm512_setzero_ps();

  const std::size_t limit32 = (dim / 32) * 32;
  for (; i < limit32; i += 32) {
    __m512 d0 = _mm512_sub_ps(_mm512_loadu_ps(a + i), _mm512_loadu_ps(b + i));
    __m512 d1 = _mm512_sub_ps(_mm512_loadu_ps(a + i + 16),
                             _mm512_loadu_ps(b + i + 16));
    sum0 = _mm512_fmadd_ps(d0, d0, sum0);
    sum1 = _mm512_fmadd_ps(d1, d1, sum1);
  }

  if (i + 16 <= dim) {
    __m512 d = _mm512_sub_ps(_mm512_loadu_ps(a + i), _mm512_loadu_ps(b + i));
    sum0 = _mm512_fmadd_ps(d, d, sum0);
    i += 16;
  }

  sum0 = _mm512_add_ps(sum0, sum1);
  float result = _mm512_reduce_add_ps(sum0);

  for (; i < dim; ++i) {
    float d = ld(a, i) - ld(b, i);
    result += d * d;
  }
  return result;
}

APEIRON_TARGET("avx512f,avx512dq")
float norm_sq_avx512(const float *a, std::size_t dim) noexcept {
  std::size_t i = 0;
  __m512 sum = _mm512_setzero_ps();

  const std::size_t limit16 = (dim / 16) * 16;
  for (; i < limit16; i += 16) {
    __m512 va = _mm512_loadu_ps(a + i);
    sum = _mm512_fmadd_ps(va, va, sum);
  }

  float result = _mm512_reduce_add_ps(sum);

  for (; i < dim; ++i) {
    result += ld(a, i) * ld(a, i);
  }
  return result;
}

constexpr Kernels k_avx512{dot_avx512, l2_sq_avx512, norm_sq_avx512, "avx512"};

#endif // AVX-512 clone

// ============================================================================
// Runtime resolver
// ============================================================================

/// Pick the best compiled backend for this host CPU. Deterministic per
/// process, so concurrent first calls all store the same choice.
const Kernels *detect() noexcept {
#if defined(APEIRON_FMV_RUNTIME)
#if defined(APEIRON_KERN_AVX512)
  if (__builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512dq")) {
    return &k_avx512;
  }
#endif
#if defined(APEIRON_KERN_AVX2)
  if (__builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma")) {
    return &k_avx2;
  }
#endif
  return &k_baseline;
#elif defined(APEIRON_KERN_AVX2)
  // MSVC compile-time tier: the whole TU was built with /arch:AVX2.
  return &k_avx2;
#else
  return &k_baseline;
#endif
}

/// Active dispatch table; nullptr means "not resolved yet / reset to auto".
std::atomic<const Kernels *> g_active{nullptr};

/// Resolve the dispatch table once; tests may override it via
/// simd::detail::force_backend_for_tests.
const Kernels &resolve_kernels() noexcept {
  const Kernels *k = g_active.load(std::memory_order_relaxed);
  if (k == nullptr) {
    k = detect();
    g_active.store(k, std::memory_order_relaxed);
  }
  return *k;
}

} // namespace

// ============================================================================
// Dispatched kernel entry points
// ============================================================================

float dot_product(const float *a, const float *b, std::size_t dim) noexcept {
  return resolve_kernels().dot(a, b, dim);
}

float distance_l2_sq(const float *a, const float *b, std::size_t dim) noexcept {
  return resolve_kernels().l2_sq(a, b, dim);
}

float norm_sq(const float *a, std::size_t dim) noexcept {
  return resolve_kernels().norm_sq(a, dim);
}

// ============================================================================
// Runtime backend identification
// ============================================================================

const char *active_backend() noexcept {
  return resolve_kernels().name;
}

// ============================================================================
// Testing hooks
// ============================================================================

namespace detail {

bool force_backend_for_tests(std::string_view backend) noexcept {
  if (backend.empty() || backend == "auto") {
    g_active.store(nullptr, std::memory_order_relaxed); // re-detect on next use
    return true;
  }
  const Kernels *pick = nullptr;
  if (backend == k_baseline.name) {
    pick = &k_baseline;
  }
#if defined(APEIRON_KERN_AVX2)
  else if (backend == k_avx2.name) {
    pick = &k_avx2;
  }
#endif
#if defined(APEIRON_KERN_AVX512)
  else if (backend == k_avx512.name) {
    pick = &k_avx512;
  }
#endif
  if (pick == nullptr) {
    return false;
  }
  g_active.store(pick, std::memory_order_relaxed);
  return true;
}

bool backend_compiled(std::string_view backend) noexcept {
  if (backend == "auto") {
    return true;
  }
  if (backend == k_baseline.name) {
    return true;
  }
#if defined(APEIRON_KERN_AVX2)
  if (backend == k_avx2.name) {
    return true;
  }
#endif
#if defined(APEIRON_KERN_AVX512)
  if (backend == k_avx512.name) {
    return true;
  }
#endif
  return false;
}

bool backend_supported(std::string_view backend) noexcept {
  if (!backend_compiled(backend)) {
    return false;
  }
  if (backend == "auto" || backend == k_baseline.name) {
    return true;
  }
#if defined(APEIRON_FMV_RUNTIME)
#if defined(APEIRON_KERN_AVX2)
  if (backend == k_avx2.name) {
    return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
  }
#endif
#if defined(APEIRON_KERN_AVX512)
  if (backend == k_avx512.name) {
    return __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512dq");
  }
#endif
  return false;
#else
  // Compile-time tier: the clone the build targets is the one detect() picks.
  return backend == detect()->name;
#endif
}

} // namespace detail

// ============================================================================
// Shared implementations (reach SIMD through the dispatched primitives)
// ============================================================================

float distance_l2(const float *a, const float *b, std::size_t dim) noexcept {
  return std::sqrt(distance_l2_sq(a, b, dim));
}

float distance_cosine(const float *a, const float *b,
                      std::size_t dim) noexcept {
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

float distance_ip(const float *a, const float *b, std::size_t dim) noexcept {
  return -dot_product(a, b, dim);
}

float normalize(float *a, std::size_t dim) noexcept {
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
