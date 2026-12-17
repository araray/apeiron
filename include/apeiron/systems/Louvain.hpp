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
#include <vector>

namespace apeiron::systems {

// ---- Configuration ---------------------------------------------------------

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
};

// ---- Result -----------------------------------------------------------------

/// Output of the Louvain method.
struct LouvainResult {
    /// Community id per input node. Ids are densely renumbered by first
    /// appearance (community ids 0..num_communities-1).
    std::vector<uint32_t> community_ids;

    /// Final modularity of the partition, computed on the original graph.
    float modularity = 0.0f;

    /// Number of distinct communities.
    uint32_t num_communities = 0;

    /// Aggregation levels performed (0 = one local-moving level sufficed).
    uint32_t levels = 0;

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
/// Degenerate inputs: an empty graph yields an empty result; a graph with
/// no edges (m2 == 0) yields singleton communities with Q = 0.
[[nodiscard]] LouvainResult louvain(
    const core::Graph& graph,
    const LouvainConfig& config = {});

} // namespace apeiron::systems
