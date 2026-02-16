// include/apeiron/systems/CannistraciHebb.hpp
// ============================================================================
// Apeiron — Cannistraci-Hebb Link Prediction (Epitopological Engine)
// ============================================================================
//
// Implements the CH3-L3 rule for discovering latent links in the knowledge
// graph. This is the "hallucination" engine: it finds node pairs (i, j) that
// should be connected based on their shared neighborhood structure.
//
// CH3-L3 Rule:
//   S_CH(i,j) = Σ_{k ∈ N(i)∩N(j)} 1 / (1 + deg_ext(k))
//
//   where deg_ext(k) = degree(k) - |N(i)∩N(j)|
//   (external degree = how many of k's connections are outside the local
//   community of i and j).
//
// Intuition:
//   - Common neighbors that are "hubs" (high external degree) contribute
//     little signal — they connect to everything.
//   - Common neighbors that are tightly embedded in the local community
//     (low external degree) are strong evidence for a missing link.
//
// The system proposes new edges of type EdgeType::Hallucinated when the
// CH score exceeds a configurable threshold.
//
// References:
//   Cannistraci et al., "From link-prediction in brain connectomes
//   and protein interactomes to the local-community-paradigm in
//   complex networks", Scientific Reports 3 (2013).
//   https://doi.org/10.1038/srep01613
//
// ============================================================================

#pragma once

#include "apeiron/core/Graph.hpp"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace apeiron::systems {

// ---- Configuration ----------------------------------------------------------

/// Parameters for the Cannistraci-Hebb link prediction system.
struct CannistraciHebbConfig {
    float    threshold      = 0.5f;   ///< Minimum CH score to propose a link
    uint32_t max_proposals  = 1000;   ///< Max new edges per run (avoid runaway)
    float    initial_weight = 0.1f;   ///< Weight for newly hallucinated edges
    float    initial_conductivity = 0.5f; ///< Initial Physarum conductivity
    bool     symmetric      = true;   ///< Add links in both directions
};

// ---- Proposed link ----------------------------------------------------------

/// A proposed new link with its CH score.
struct ProposedLink {
    uint32_t source;
    uint32_t target;
    float    ch_score;    ///< CH3-L3 score (higher = stronger evidence)
};

// ---- Result -----------------------------------------------------------------

/// Result of a CH link prediction run.
struct CannistraciHebbResult {
    /// Links proposed (above threshold, up to max_proposals).
    std::vector<ProposedLink> proposals;

    /// Total candidate pairs evaluated.
    std::size_t candidates_evaluated = 0;

    /// Number of links actually inserted into the graph.
    std::size_t links_inserted = 0;
};

// ---- Cannistraci-Hebb System ------------------------------------------------

/// The epitopological learning engine.
///
/// Usage:
///   CannistraciHebbSystem ch(config);
///
///   // Option A: Just propose links (inspect before inserting)
///   auto result = ch.predict(graph);
///   for (auto& link : result.proposals) { ... }
///
///   // Option B: Predict and insert in one step
///   auto result = ch.predict_and_insert(graph);
///   // graph now has new Hallucinated edges
class CannistraciHebbSystem {
public:
    /// Construct with the given configuration.
    explicit CannistraciHebbSystem(const CannistraciHebbConfig& config = {});

    /// Predict missing links without modifying the graph.
    /// Scans all 2-hop candidate pairs and computes CH3-L3 scores.
    ///
    /// @param graph The graph to analyze (read-only).
    /// @returns Proposed links sorted by descending CH score.
    [[nodiscard]] CannistraciHebbResult predict(const core::Graph& graph) const;

    /// Predict missing links AND insert them into the graph.
    /// Proposed edges are added as EdgeType::Hallucinated.
    ///
    /// @param graph The graph to analyze and modify.
    /// @returns Result with proposals and insertion count.
    [[nodiscard]] CannistraciHebbResult predict_and_insert(core::Graph& graph) const;

    /// Compute the CH3-L3 score for a specific node pair.
    /// Returns 0.0 if the pair has no common neighbors.
    ///
    /// @param graph The graph.
    /// @param u     First node.
    /// @param v     Second node.
    /// @returns The CH3-L3 score.
    [[nodiscard]] float score(
        const core::Graph& graph,
        uint32_t u, uint32_t v) const;

    /// Access the config.
    [[nodiscard]] const CannistraciHebbConfig& config() const noexcept {
        return config_;
    }

private:
    CannistraciHebbConfig config_;
};

} // namespace apeiron::systems
