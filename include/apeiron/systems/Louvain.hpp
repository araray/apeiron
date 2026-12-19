// include/apeiron/systems/Louvain.hpp
// ============================================================================
// Apeiron — Louvain Community Detection
// ============================================================================
//
// Implements the Louvain method (Blondel, Guillaume, Lambiotte, Lefebvre,
// 2008) for weighted undirected graphs. Louvain greedily optimizes the
// Newman-Girvan modularity
//
//     Q = Σ_c [ sigma_in(c)/m2 − (sigma_tot(c)/m2)² ]
//
// over two alternating phases:
//   1. **Local moving:** nodes are visited in a seeded random order and each
//      one moves to the neighbouring community that yields the largest
//      modularity gain (ties keep the current community, so the result is
//      deterministic for a fixed seed).
//   2. **Aggregation:** communities are contracted into super-nodes;
//      intra-community edges become self-loops. Local moving restarts on
//      the contracted graph until the node count stops shrinking.
//
// Conventions (weighted, self-loops allowed):
//   - The internal adjacency stores A_ii = 2·w for a self-loop of edge
//     weight w (a self-loop adds 2w to the node degree), matching the
//     standard modularity formulation.
//   - m2 = Σ_i k_i = Σ_ij A_ij, i.e. twice the total edge weight; the
//     aggregation step preserves m2 exactly.
//
// References:
//   - Blondel et al.: "Fast unfolding of communities in large networks"
//     (2008), JSTAT.
//   - Traag, Waltman, van Eck: "From Louvain to Leiden" (2019), Sci. Rep.
//     (algorithmic background; this implementation is the classic Louvain).
//
// Thread safety: stateless between calls; each louvain() invocation is
// independent (NOT the same object across threads, but safe to call on
// distinct graphs concurrently).
//
// ============================================================================

#pragma once

#include "apeiron/core/OpControl.hpp"
#include "apeiron/core/Graph.hpp"

#include <cstdint>
#include <optional>
#include <string_view>
#include <vector>

namespace apeiron::systems {

// ---- Configuration ---------------------------------------------------------

/// What to do with a relation of negative weight (spec Part 08, "Typed
/// composition": "The ordinary positive-weight path and community
/// operators reject signed projections unless a named transformation is
/// supplied"). A disputing assertion is evidence, not a negative
/// conductance: modularity over signed weights is not defined here.
enum class SignedWeights : uint8_t {
    Reject,        ///< Refuse the graph (the default)
    DropNegative,  ///< Named transformation: leave negative arcs out
    Absolute,      ///< Named transformation: use |w|
};
[[nodiscard]] const char* signed_weights_name(SignedWeights s) noexcept;
[[nodiscard]] std::optional<SignedWeights> parse_signed_weights(std::string_view name) noexcept;

/// Louvain hyperparameters.
struct LouvainConfig {
    /// Maximum local-moving passes per level, and maximum levels (aggregation
    /// rounds). Both bounds are defensive: convergence normally occurs far
    /// earlier.
    uint32_t max_iterations = 20;

    /// Minimum modularity gain (per level) required to keep iterating.
    float convergence_theta = 1e-7f;

    /// RNG seed for the node visit order (splitmix64 stream). The same seed
    /// on the same graph always yields the same partition.
    uint64_t seed = 0;

    /// Resolution γ of the modularity objective, Q_γ = Σ_c [σin/2m −
    /// γ (σtot/2m)²] (spec STR-01; default 1). Applied in every local move,
    /// in the per-level convergence check and in the final score;
    /// aggregation is independent of it. Higher values favour smaller
    /// communities. Must be positive and finite.
    double resolution = 1.0;

    /// Stop token and deadline (spec ARC-03), checked before every
    /// local-moving pass. A stopped run sets stop_reason; its labels are
    /// not a result and callers must not apply them.
    core::OpControl control{};

    /// Negative weights: refused unless a named transformation is given.
    /// A non-finite weight is always refused.
    SignedWeights signed_weights = SignedWeights::Reject;
};

// ---- Result -----------------------------------------------------------------

/// Why the method ended (spec STR-01 "stop reason").
enum class LouvainEnd : uint8_t {
    Converged,    ///< No move or no gain above convergence_theta, no contraction left
    PassCap,      ///< Some level used max_iterations passes and was still moving
    LevelCap,     ///< max_iterations aggregation levels were used
    NoRelations,  ///< m = 0: singleton labels, modularity undefined
    SignedRelations,  ///< Negative weights under Reject: refused, singleton labels, undefined
    InvalidWeights,   ///< A non-finite weight: refused, singleton labels, undefined
};

/// Output of the Louvain method.
struct LouvainResult {
    /// Community id per input node. Ids are densely renumbered by first
    /// appearance (community ids 0..num_communities-1).
    std::vector<uint32_t> community_ids;

    /// Final modularity Q_γ of the partition, computed on the original
    /// graph's symmetric projection. Meaningless when !defined.
    float modularity = 0.0f;

    /// False when the graph has no relations (m = 0): the modularity is
    /// undefined and the labels are singletons (spec STR-01).
    bool defined = true;

    /// Q_γ of the starting singleton partition; the achieved gain is
    /// modularity − singleton_modularity.
    float singleton_modularity = 0.0f;

    /// How the run ended (when not stopped by control).
    LouvainEnd end = LouvainEnd::Converged;

    /// Number of distinct communities.
    uint32_t num_communities = 0;

    /// Aggregation levels performed (0 = one local-moving level sufficed).
    uint32_t levels = 0;

    /// Arcs with a negative weight: refused under Reject, else transformed.
    uint64_t negative_arcs = 0;
    /// Arcs with a non-finite weight (the run is refused when any).
    uint64_t invalid_arcs = 0;

    /// None unless config.control stopped the run.
    core::StopReason stop_reason = core::StopReason::None;
};

// ---- Computation API --------------------------------------------------------

/// Run Louvain community detection on a weighted undirected graph.
///
/// @param graph  Input graph (self-loops allowed; weights are used).
/// @param config Algorithm parameters.
/// @returns     Community ids, modularity, community count, level count.
///
/// The graph is read through a symmetric projection: the relation u–v
/// weighs max(w(u→v), w(v→u)), so a one-way relation counts at its weight
/// and reversing every arc gives the same partition.
///
/// Degenerate inputs: an empty graph yields an empty result; a graph with
/// no edges (m2 == 0) yields singleton communities, defined = false and
/// end = NoRelations.
[[nodiscard]] LouvainResult louvain(
    const core::Graph& graph,
    const LouvainConfig& config = {});

/// Modularity Q_γ of a given labeling (one label per node, each below the
/// node count) on the same symmetric projection and under the same signed
/// policy as louvain(). None when the run would be refused (invalid or, under
/// Reject, negative weights) or the graph has no relations.
[[nodiscard]] std::optional<double> partition_modularity(const core::Graph& graph,
                                                         const std::vector<uint32_t>& labels,
                                                         const LouvainConfig& config);

} // namespace apeiron::systems
