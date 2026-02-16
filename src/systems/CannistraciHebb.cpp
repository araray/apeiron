// src/systems/CannistraciHebb.cpp
// ============================================================================
// Apeiron — Cannistraci-Hebb Implementation
// ============================================================================

#include "apeiron/systems/CannistraciHebb.hpp"

#include <algorithm>
#include <cmath>
#include <unordered_set>

namespace apeiron::systems {

// ---- Construction -----------------------------------------------------------

CannistraciHebbSystem::CannistraciHebbSystem(const CannistraciHebbConfig& config)
    : config_(config) {}

// ---- CH3-L3 score for a single pair -----------------------------------------

float CannistraciHebbSystem::score(
    const core::Graph& graph,
    uint32_t u, uint32_t v) const
{
    if (u >= graph.num_nodes() || v >= graph.num_nodes() || u == v) {
        return 0.0f;
    }

    // Find common neighbors
    auto cn = graph.common_neighbors(u, v);
    if (cn.empty()) return 0.0f;

    const auto cn_size = static_cast<int>(cn.size());

    float ch_score = 0.0f;
    for (uint32_t k : cn) {
        // External degree: total degree of k minus the number of common
        // neighbors (i.e., links k has outside the local i-j community).
        int deg_k = static_cast<int>(graph.degree(k));
        int ext_deg = std::max(0, deg_k - cn_size);
        ch_score += 1.0f / (1.0f + static_cast<float>(ext_deg));
    }

    return ch_score;
}

// ---- Predict (read-only) ----------------------------------------------------

CannistraciHebbResult CannistraciHebbSystem::predict(
    const core::Graph& graph) const
{
    CannistraciHebbResult result;
    const uint32_t n = graph.num_nodes();

    // For each node i, look at 2-hop candidates (neighbors of neighbors)
    for (uint32_t i = 0; i < n; ++i) {
        // Build set of i's direct neighbors for O(1) lookup
        std::unordered_set<uint32_t> nbrs_i;
        for (const auto& e : graph.neighbors(i)) {
            nbrs_i.insert(e.target);
        }

        // Collect 2-hop candidates (neighbors of i's neighbors)
        std::unordered_set<uint32_t> candidates;
        for (const auto& e : graph.neighbors(i)) {
            for (const auto& f : graph.neighbors(e.target)) {
                uint32_t j = f.target;
                // Skip: self-loop, already connected, already seen
                if (j == i || nbrs_i.count(j) || j < i) continue;
                // j < i: avoid evaluating pair (i,j) and (j,i) twice
                candidates.insert(j);
            }
        }

        // Evaluate each candidate
        for (uint32_t j : candidates) {
            ++result.candidates_evaluated;

            float s = score(graph, i, j);
            if (s >= config_.threshold) {
                result.proposals.push_back(ProposedLink{
                    .source = i,
                    .target = j,
                    .ch_score = s,
                });

                // Early exit if we've reached max proposals
                if (result.proposals.size() >= config_.max_proposals) {
                    goto done;
                }
            }
        }
    }

done:
    // Sort by descending CH score
    std::sort(result.proposals.begin(), result.proposals.end(),
              [](const ProposedLink& a, const ProposedLink& b) {
                  return a.ch_score > b.ch_score;
              });

    return result;
}

// ---- Predict and insert -----------------------------------------------------

CannistraciHebbResult CannistraciHebbSystem::predict_and_insert(
    core::Graph& graph) const
{
    // Run prediction on the current graph state
    auto result = predict(graph);

    // Insert proposed links into the graph
    for (const auto& link : result.proposals) {
        // Compute semantic length from the CH score (higher score = shorter length)
        float length = 1.0f / (1.0f + link.ch_score);

        if (config_.symmetric) {
            graph.add_edge(
                link.source, link.target,
                config_.initial_weight,
                length,
                core::EdgeType::Hallucinated,
                config_.initial_conductivity);
        } else {
            graph.add_directed_edge(
                link.source, link.target,
                config_.initial_weight,
                length,
                core::EdgeType::Hallucinated,
                config_.initial_conductivity);
        }
        ++result.links_inserted;
    }

    return result;
}

} // namespace apeiron::systems
