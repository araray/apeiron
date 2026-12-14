// include/apeiron/core/GraphReranker.hpp
// ============================================================================
// Apeiron — Graph Reranker (CH → HNSW Feedback Loop, gap item T1B-11)
// ============================================================================
//
// Rerank-by-graph-link. Closes the Cannistraci-Hebb → HNSW feedback loop
// by letting graph structure influence the RANKING of NEAREST results —
// and nothing else.
//
// Settled design decision (T1B-11): the loop does NOT inject edges into
// HNSW. HNSW is a proximity index whose greedy beam search depends on
// metric locality; injecting semantic or hallucinated edges would
// corrupt its navigation invariants and the on-disk graph_used
// accounting. Instead, Cannistraci-Hebb proposes Hallucinated edges into
// the heap Graph (CannistraciHebbSystem::predict_and_insert), and this
// module re-scores NEAREST candidates for SORTING only — HNSW itself
// stays metric-pure:
//
//   adjusted(c) = distance(c) − weight · bonus(edge type, query ↔ c)
//
//   Bonus multipliers: every observed link type 0.5 (Original / HNSW /
//   Physarum / Manual); a predicted link (Hallucinated, a CH proposal)
//   0 by default — spec v1.1 RET-02 disables the blanket predicted-edge
//   advantage: a hypothesis is not evidence for the answer it would
//   promote. Legacy reproduction sets it back to kLegacyPredictedBonus
//   (1.0) by explicit request ([query] graph_rerank_predicted_bonus).
//   Everything is scaled by the weight ([query] graph_rerank_weight,
//   default 0.15; 0 disables rerank).
//
// Guarantees (tested in tests/test_search_rerank.cpp):
//   - Deterministic: a pure function of its inputs; candidates with
//     equal adjusted scores keep their incoming order.
//   - Pure reorder: never adds or drops candidates; the result is a
//     permutation of the input. Stored distances are NOT rewritten, so
//     reported distances remain the true HNSW distances.
//   - Exact passthrough when degenerate: no graph attached, unknown
//     query node, or weight ≤ 0 (or NaN) return the input unchanged.
//
// ID convention: candidates arrive as SearchResult rows whose entity_id
// carries the GRAPH NODE id — the executor boundary convention (the
// executor speaks node ids; entity ↔ node translation happens in the
// nn_search / entity_to_node hooks before results reach this code).
//
// Thread safety: const and stateless after construction; safe for
// concurrent reads.
//
// ============================================================================

#pragma once

#include "apeiron/core/Graph.hpp"
#include "apeiron/core/HNSWIndex.hpp"  // SearchResult

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numeric>
#include <utility>
#include <vector>

namespace apeiron::core {

// ---- Configuration -----------------------------------------------------------

/// Parameters for graph-structure reranking of NEAREST results.
struct GraphRerankConfig {
    /// Overall rerank strength. Wired from the [query]
    /// graph_rerank_weight config key; 0 (or negative / NaN) disables.
    float weight = 0.15f;

    /// Bonus multiplier for a Hallucinated link (Cannistraci-Hebb
    /// proposal). 0 by default (RET-02): a predicted link earns no rank.
    /// kLegacyPredictedBonus reproduces the pre-v1.1 behaviour.
    float hallucinated_bonus = 0.0f;

    /// Bonus multiplier for any other link type (Original / HNSW /
    /// Physarum).
    float linked_bonus = 0.5f;
};

/// Default for [query] graph_rerank_weight.
inline constexpr float kDefaultGraphRerankWeight = 0.15f;

/// The pre-v1.1 predicted-link multiplier ([query]
/// graph_rerank_predicted_bonus = 1.0): legacy reproduction only.
inline constexpr float kLegacyPredictedBonus = 1.0f;

/// Candidate-set floor used when NEAREST fetches a wider set for rerank in
/// executor contexts without an attached HNSW index (mirrors the default
/// [hnsw] ef_search; HNSW-backed contexts use the index's own
/// ef_search instead).
inline constexpr std::size_t kRerankCandidateFloor = 50;

// ---- Reranker ----------------------------------------------------------------

/// Reorders HNSW candidates by graph-structure bonus. See the file header
/// for the design rationale and the guaranteed properties.
class GraphReranker {
public:
    explicit GraphReranker(const GraphRerankConfig& config = {}) noexcept
        : config_(config) {}

    /// Reorder `candidates` by adjusted score (see file header).
    ///
    /// @param query_node  Graph node id the query point maps to.
    /// @param candidates  Wider-than-k candidate set, ascending by
    ///                    distance; entity_id carries the graph node id.
    /// @param graph       The heap Graph; null is an exact passthrough.
    /// @returns The same candidates stably sorted by adjusted score
    ///          ascending. Row distances are left untouched.
    [[nodiscard]] std::vector<SearchResult> rerank(
        uint32_t query_node,
        std::vector<SearchResult> candidates,
        const Graph* graph) const;

    /// Access the config.
    [[nodiscard]] const GraphRerankConfig& config() const noexcept {
        return config_;
    }

private:
    /// Bonus multiplier for an edge type, before weight scaling.
    [[nodiscard]] float type_multiplier(EdgeType type) const noexcept {
        return (type == EdgeType::Hallucinated) ? config_.hallucinated_bonus
                                                 : config_.linked_bonus;
    }

    GraphRerankConfig config_;
};

// ---- Implementation ----------------------------------------------------------

inline std::vector<SearchResult> GraphReranker::rerank(
    uint32_t query_node,
    std::vector<SearchResult> candidates,
    const Graph* graph) const
{
    // Degenerate inputs are exact passthroughs (documented guarantee):
    // no graph, empty candidate set, or disabled weight (≤ 0 or NaN).
    if (!graph || candidates.empty() || !(config_.weight > 0.0f)) {
        return candidates;
    }
    const uint32_t n = graph->num_nodes();
    if (query_node >= n) {
        return candidates;  // query entity maps to no graph node
    }

    // Weight-scaled bonuses from the query node's outgoing half-edges.
    // Graph::add_directed_edge updates in place, so each directed pair
    // appears at most once and the targets here are unique.
    std::vector<std::pair<uint32_t, float>> linked;
    for (const HalfEdge& e : graph->neighbors(query_node)) {
        linked.emplace_back(e.target, config_.weight * type_multiplier(e.type));
    }

    // Bonus for one candidate node: consult the outgoing half-edges of the
    // query node first, then the candidate's own half-edges back to the
    // query node (a one-sided link still makes it a graph-neighbour);
    // the stronger of the two directions wins.
    const auto bonus_of = [&](uint32_t node) -> float {
        float bonus = 0.0f;
        for (const auto& [target, b] : linked) {
            if (target == node) {
                bonus = b;
                break;
            }
        }
        for (const HalfEdge& e : graph->neighbors(node)) {
            if (e.target == query_node) {
                bonus = std::max(bonus,
                                 config_.weight * type_multiplier(e.type));
                break;  // one half-edge per directed pair
            }
        }
        return bonus;
    };

    // Adjusted sort keys. The stored distances stay untouched so reported
    // distances remain the true HNSW distances; only the order
    // changes. A non-finite key (defensive: NaN distance) sorts last.
    const float unreachable = std::numeric_limits<float>::max();
    std::vector<float> adjusted;
    adjusted.reserve(candidates.size());
    for (const SearchResult& c : candidates) {
        float bonus = 0.0f;
        if (c.entity_id < n) {
            bonus = bonus_of(static_cast<uint32_t>(c.entity_id));
        }
        const float adj = c.distance - bonus;
        adjusted.push_back(std::isfinite(adj) ? adj : unreachable);
    }

    // Stable sort by adjusted score: equal keys keep the incoming
    // (distance) order, which keeps the reorder deterministic.
    std::vector<std::size_t> order(candidates.size());
    std::iota(order.begin(), order.end(), std::size_t{0});
    std::stable_sort(order.begin(), order.end(),
                     [&adjusted](std::size_t a, std::size_t b) {
                         return adjusted[a] < adjusted[b];
                     });

    std::vector<SearchResult> ranked;
    ranked.reserve(candidates.size());
    for (std::size_t i : order) {
        ranked.push_back(std::move(candidates[i]));
    }
    return ranked;
}

} // namespace apeiron::core
