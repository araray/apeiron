// include/apeiron/systems/PersistentHomology.hpp
// ============================================================================
// Apeiron — Persistent Homology (TDA Core)
// ============================================================================
//
// Computes Vietoris-Rips persistent homology barcodes for a point cloud.
//
// Two levels of computation:
//   - Dimension 0 (connected components): Union-find on the edge filtration.
//     Time complexity: O(E · α(N)) where E = edges, α = inverse Ackermann.
//   - Dimension 1 (loops/holes): Boundary matrix reduction over Z/2Z on
//     the Rips complex up to dimension 2 (triangles). Time: O(E + T²) where
//     T = number of triangles in the complex.
//
// References:
//   - Edelsbrunner, Harer: "Computational Topology" (2010), Ch. VII
//   - Bauer: "Ripser: efficient computation of Vietoris-Rips persistence
//     barcodes" (2021), JACT. Algorithmic ideas for optimization.
//   - Zomorodian, Carlsson: "Computing Persistent Homology" (2005), DCG.
//
// Thread safety: NOT thread-safe (stateful internal structures).
//
// ============================================================================

#pragma once

#include "apeiron/core/OpControl.hpp"
#include <cstdint>
#include <functional>
#include <limits>
#include <string>
#include <vector>

namespace apeiron::systems {

// ---- Result types -----------------------------------------------------------

/// A single persistence interval: [birth, death) in the filtration.
///
/// - dimension 0: connected components (birth = 0 for the first point
///   in each component; death = edge weight that merges the component)
/// - dimension 1: loops/holes (birth = triangle weight, death = ∞ or
///   a higher-dimensional simplex that fills the loop)
///
/// Infinite death is represented by `kInfiniteBar`.
///
/// Simplex tracking (Apeiron-Viz spec §5.4) links a bar back to the
/// graph feature that created/killed it, enabling diagram↔graph
/// selection in the visualizer:
///   - dim 0 finite bar: birth_simplex = {node_id} (a representative
///     vertex of the dying component), death_simplex = {u, v} (the
///     merging edge). All points appear at filtration 0, so no unique
///     "first" vertex exists; the union-find root of the absorbed
///     component is recorded (always a member of that component).
///   - dim 0 infinite bar: birth_simplex = {root vertex} of the
///     surviving component, death_simplex = {}.
///   - dim 1 finite bar: birth_simplex = {u, v} (the edge that closed
///     the loop), death_simplex = {u, v, w} (the triangle that filled
///     it). If a pairing's creator is not an edge simplex (a
///     pathological cross-dimension row), birth_simplex stays empty.
///   - dim 1 infinite bar: birth_simplex = {u, v}, death_simplex = {}.
/// Both vectors default to empty, so pre-existing aggregate uses and
/// statistics are unaffected.
struct PersistenceInterval {
    uint8_t dimension = 0;   ///< Homological dimension (0, 1, or 2)
    float   birth     = 0.0f; ///< Filtration value at birth
    float   death     = 0.0f; ///< Filtration value at death

    /// Vertices of the simplex whose addition created this feature.
    std::vector<uint32_t> birth_simplex;

    /// Vertices of the simplex whose addition killed this feature.
    /// Empty for infinite bars (the feature never dies).
    std::vector<uint32_t> death_simplex;

    /// Persistence (lifetime) of this feature.
    [[nodiscard]] float persistence() const noexcept {
        return death - birth;
    }
};

/// Sentinel for features that never die (infinite bars).
inline constexpr float kInfiniteBar = std::numeric_limits<float>::infinity();

/// Summary statistics for persistence intervals.
struct PersistenceStats {
    uint32_t betti_0 = 0;               ///< β₀: connected components (infinite bars in dim 0)
    uint32_t betti_1 = 0;               ///< β₁: loops/holes (infinite bars in dim 1)
    uint32_t total_intervals_0 = 0;     ///< Total intervals in dimension 0
    uint32_t total_intervals_1 = 0;     ///< Total intervals in dimension 1
    float    max_persistence_0 = 0.0f;  ///< Longest finite bar in dim 0
    float    max_persistence_1 = 0.0f;  ///< Longest finite bar in dim 1
    float    mean_persistence_0 = 0.0f; ///< Mean finite persistence in dim 0
    float    mean_persistence_1 = 0.0f; ///< Mean finite persistence in dim 1
};

// ---- Configuration ----------------------------------------------------------

/// Configuration for persistent homology computation.
struct HomologyConfig {
    uint8_t  max_dimension = 1;       ///< Maximum homological dimension (0 or 1)
    float    max_threshold = -1.0f;   ///< Max filtration radius: >= 0 is a request (0 = grade zero), < 0 the full range
    uint32_t max_edges     = 500000;  ///< Safety limit on edges to process
    uint32_t max_triangles = 200000;  ///< Safety limit on triangles to enumerate

    /// Stop token and deadline (spec ARC-03), checked every 4,096 pairs,
    /// triangles or column steps. Stopped while building the filtration:
    /// nothing is published. Stopped later: H0 (already exact) is kept and
    /// H1 is dropped, with status Stopped.
    core::OpControl control{};
};

// ---- Grade-complete reporting (spec v1.1 TDA-01, T01, wave 18) ---------------
//
// A grade is one exact distance value at which edges arrive. The report
// only ever describes WHOLE grades:
//   - The edge cap keeps the smallest distances; if any pair within the
//     requested radius had to be left out, the entire grade of the first
//     excluded distance (and everything above it) is dropped, so the
//     result is the exact Rips filtration through `completed_radius`
//     (status Truncated, an explicit stop).
//   - Triangles are COUNTED before any is materialized. When the count
//     through the completed radius exceeds max_triangles, H1 is refused
//     (status H1Refused) with the count and a suggested radius whose
//     triangles fit; H0 — independent of triangles — is still returned.
//     A capped triangle list is never reduced: dropping a triangle whose
//     edges are present would manufacture cycles that the Rips complex
//     does not have.
// Distances: +infinity means "absent" (a flag complex keeps absent edges
// absent); NaN or negative values are invalid input; -0 is normalized to 0.

enum class HomologyStatus : uint8_t {
    Complete,     ///< Exact through the requested radius
    Truncated,    ///< Exact through completed_radius (edge cap), then stopped
    H1Refused,    ///< H0 exact; H1 refused, its triangles exceed the cap
    InvalidInput, ///< A NaN or negative distance, or a zero cap
    Stopped,      ///< Cancelled or past its deadline (stop_reason); see config
};

[[nodiscard]] const char* homology_status_name(HomologyStatus s) noexcept;

struct PersistenceReport {
    std::vector<PersistenceInterval> intervals;  ///< As compute_persistence
    HomologyStatus status = HomologyStatus::Complete;
    std::string detail;               ///< Why it stopped / what was refused
    float    requested_radius = kInfiniteBar;   ///< max_threshold, or ∞ (auto)
    float    completed_radius = 0.0f; ///< Last whole grade processed
    uint64_t candidate_pairs = 0;     ///< Finite pairs within the request
    uint64_t edges = 0;               ///< Edges in the reported filtration
    uint64_t triangles = 0;           ///< Triangles reduced (0 when refused)
    uint64_t triangles_counted = 0;   ///< Saturated count (cap + 1 when over)
    float    suggested_radius = 0.0f; ///< H1Refused: largest radius that fits
    core::StopReason stop_reason = core::StopReason::None;  ///< Status Stopped only
};

/// Compute persistence with the grade-complete contract above. Infinite
/// bars mean "alive at completed_radius" (censored when Truncated).
[[nodiscard]] PersistenceReport compute_persistence_report(
    const std::function<float(uint32_t, uint32_t)>& distance_fn,
    uint32_t n,
    const HomologyConfig& config = {});

// ---- Computation API --------------------------------------------------------

/// Compute Vietoris-Rips persistent homology from a distance function.
/// Equivalent to compute_persistence_report(...).intervals: a refused H1
/// contributes no dimension-1 bars, a truncated run stops at its
/// completed radius. Use the report form to see which happened.
///
/// @param distance_fn  Symmetric pairwise distance: (i, j) → float, i < j.
/// @param n            Number of points.
/// @param config       Computation parameters.
/// @returns            Persistence intervals sorted by (dimension, birth).
[[nodiscard]] std::vector<PersistenceInterval> compute_persistence(
    const std::function<float(uint32_t, uint32_t)>& distance_fn,
    uint32_t n,
    const HomologyConfig& config = {});

/// Convenience: compute from a condensed distance matrix.
///
/// The matrix stores the upper triangle in row-major order:
///   dist(0,1), dist(0,2), ..., dist(0,n-1), dist(1,2), ..., dist(n-2,n-1)
/// Total entries: n*(n-1)/2.
[[nodiscard]] std::vector<PersistenceInterval> compute_persistence(
    const std::vector<float>& condensed_dists,
    uint32_t n,
    const HomologyConfig& config = {});

/// Convenience: compute from raw vectors using L2 distance.
///
/// Vectors are stored contiguously: vectors[i * dim ... (i+1) * dim).
///
/// @param vectors  Pointer to n × dim float array.
/// @param n        Number of points.
/// @param dim      Embedding dimension.
/// @param config   Computation parameters.
[[nodiscard]] std::vector<PersistenceInterval> compute_persistence_from_vectors(
    const float* vectors,
    uint32_t n,
    uint32_t dim,
    const HomologyConfig& config = {});

/// Per-entity dimension-0 persistence (merge heights).
///
/// For each point, returns the filtration value at which the connected
/// component containing that point merges with another component — the death
/// of the point's dimension-0 bar (all dimension-0 bars are born at 0,
/// so the merge height is also the bar's persistence). Points whose
/// component never merges (they belong to a final connected component)
/// receive `kInfiniteBar`.
///
/// This is the per-entity aggregation of the dimension-0 barcode used to
/// populate `TopologyComponent::persistence`: each merge in the
/// filtration is attributed to every member of the dying component.
///
/// @param distance_fn  Symmetric pairwise distance: (i, j) → float, i < j.
/// @param n            Number of points.
/// @param config       Computation parameters (filtration building matches
///                     compute_persistence exactly).
/// @returns            Merge height per point (size n); EMPTY when
///                     config.control stopped the build (nothing to save).
[[nodiscard]] std::vector<float> compute_dim0_merge_heights(
    const std::function<float(uint32_t, uint32_t)>& distance_fn,
    uint32_t n,
    const HomologyConfig& config = {});

/// Convenience: per-entity dimension-0 merge heights from raw vectors
/// using L2 distance (same layout as compute_persistence_from_vectors).
[[nodiscard]] std::vector<float> compute_dim0_merge_heights_from_vectors(
    const float* vectors,
    uint32_t n,
    uint32_t dim,
    const HomologyConfig& config = {});

/// Compute summary statistics from persistence intervals.
[[nodiscard]] PersistenceStats persistence_stats(
    const std::vector<PersistenceInterval>& intervals);

/// Format persistence intervals as a human-readable barcode string.
[[nodiscard]] std::string format_barcodes(
    const std::vector<PersistenceInterval>& intervals,
    uint32_t max_bars = 30);

} // namespace apeiron::systems
