// include/apeiron/systems/LinkScores.hpp
// ============================================================================
// Apeiron — Link prediction model family (spec v1.1 Part 09, LNK-01..03)
// ============================================================================
//
// The reproducible score definitions of Part 09 over the unweighted,
// undirected SIMPLE projection of a graph (parallel arcs collapse,
// self-loops dropped; predicted `Hallucinated` arcs are left out unless
// `evidence_only` is false, so a hypothesis never supports another).
//
// For an unordered candidate pair u < v, P_h(u,v) is the set of simple
// paths from u to v with exactly h edges and C_h the union of their
// internal vertices. For an internal vertex z:
//
//   d_i(z) = |N(z) ∩ C_h|        d_e(z) = |N(z) \ (C_h ∪ {u, v})|
//
//   common_neighbors     |C_2|
//   resource_allocation  Σ_{z ∈ C_2} 1 / d(z)
//   legacy_cn_v1         Σ_{z ∈ C_2} 1 / (1 + max(0, d(z) − |C_2|))
//   ch2_l2_v1            Σ_{z ∈ C_2} (1 + d_i(z)) / (1 + d_e(z))
//   ch3_l2_v1            Σ_{z ∈ C_2} 1 / (1 + d_e(z))
//   ch3_l3_v1            Σ_{(u,a,b,v) ∈ P_3} 1 / sqrt((1 + d_e(a)) (1 + d_e(b)))
//
// An empty family scores zero. For L3 every distinct ordered internal
// tuple (a, b) counts once with the endpoints fixed; a shared internal
// vertex contributes through each path containing it. Sums run in float64
// in canonical order (ascending z; ascending (a, b)). Scores can exceed
// one and thresholds are algorithm-specific. Worked controls (Part 09):
// on 0–1–2–3, (0,2) has legacy 0.5, CH3-L2 1 and CH3-L3 0; (0,3) has
// CH3-L2 0 and CH3-L3 1, and 1/√2 after a leaf 4 joins 1. A diamond u,v –
// a,b with an a–b edge has CH3-L2 2 and CH3-L3 2; without a–b, L3 is 0.
//
// Candidate universe (LNK-01): `global` examines every non-adjacent pair
// joined by a path of the method's length (2 for the L2 family, 3 for
// L3); `local` keeps those with at least one endpoint in `seeds`;
// `rerank` scores only the supplied `pairs`. Eligible = complete, score
// > 0 and score >= threshold.
//
// Top-k (LNK-02): `max` limits returned proposals, never the scan, and
// `max = 0` returns an empty complete result without scanning. Ordering:
// descending score, ascending source, ascending target — identical for
// every worker count. `max_work` bounds candidate pairs evaluated at
// whole-source granularity; reaching it gives Partial with the first
// unexamined source and no global top-k claim. A pair whose path family
// exceeds `max_paths_per_pair` is not scored from a truncated family (that
// would change C_h): it is counted incomplete and never proposed.
//
// Witnesses (LNK-03): each proposal carries its path and internal-vertex
// counts and its strongest witness paths. explain_link() returns the
// complete provenance record — every path, every internal vertex with its
// degree, d_i, d_e and which of its neighbors counted as external — and
// can recompute it with nodes or edges excluded, so an analyst can see
// whether removing a witness changes the decision.
//
// ============================================================================

#pragma once

#include "apeiron/core/Graph.hpp"
#include "apeiron/core/OpControl.hpp"
#include "apeiron/systems/CannistraciHebb.hpp"

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace apeiron::systems {

/// The Part 09 score definitions.
enum class LinkMethod : uint8_t {
    CommonNeighbors,
    ResourceAllocation,
    LegacyCn,
    Ch2L2,
    Ch3L2,
    Ch3L3,
};

/// Stable algorithm id ("common_neighbors", ..., "ch3_l3_v1").
[[nodiscard]] const char* link_method_id(LinkMethod m) noexcept;

/// Parse an algorithm id; nullopt for an unknown one.
[[nodiscard]] std::optional<LinkMethod> parse_link_method(std::string_view id) noexcept;

/// Path length the method scores: 2 or 3.
[[nodiscard]] constexpr uint32_t link_method_length(LinkMethod m) noexcept {
    return m == LinkMethod::Ch3L3 ? 3u : 2u;
}

/// Which pairs a scan examines (LNK-01).
enum class LinkUniverse : uint8_t { Global, Local, Rerank };

[[nodiscard]] const char* link_universe_name(LinkUniverse u) noexcept;

struct LinkScoreConfig {
    LinkMethod   method = LinkMethod::Ch3L2;
    double       threshold = 0.0;       ///< Eligible: score > 0 and score >= threshold
    uint32_t     max = 100;             ///< Proposals returned (0 = none, no scan)
    uint64_t     max_work = kUnlimitedWork;  ///< Candidate pairs evaluated
    uint32_t     witnesses = 3;         ///< Witness paths kept per proposal
    uint64_t     max_paths_per_pair = 0;   ///< 0 = no cap; above it a pair is incomplete
    LinkUniverse universe = LinkUniverse::Global;
    std::vector<uint32_t> seeds;        ///< Local universe: seed nodes
    std::vector<std::pair<uint32_t, uint32_t>> pairs;  ///< Rerank universe
    bool         evidence_only = true;  ///< Leave Hallucinated arcs out
    uint32_t     threads = 0;           ///< 0 = auto (as CannistraciHebbConfig)
    core::OpControl control{};
};

/// One scored candidate pair (source < target).
struct LinkCandidate {
    uint32_t source = 0;
    uint32_t target = 0;
    double   score = 0.0;
    uint64_t paths = 0;        ///< |P_h(u, v)|
    uint32_t internal = 0;     ///< |C_h|
    /// Strongest witness paths, each [u, z, v] or [u, a, b, v]: largest
    /// contribution first, ties in canonical order.
    std::vector<std::vector<uint32_t>> witnesses;
};

struct LinkScoreResult {
    LinkMethod  method = LinkMethod::Ch3L2;
    LinkUniverse universe = LinkUniverse::Global;
    std::vector<LinkCandidate> proposals;   ///< Exact top-k of eligible candidates
    uint64_t candidates_evaluated = 0;
    uint64_t candidates_eligible = 0;       ///< >= proposals.size()
    uint64_t incomplete_pairs = 0;          ///< Families above max_paths_per_pair
    PredictStatus status = PredictStatus::Complete;
    uint32_t next_source = 0;               ///< Partial: first unexamined source
    uint64_t wedge_estimate = 0;            ///< Σ_z C(d_z, 2)
    uint64_t l3_estimate = 0;               ///< Σ_{(a,b) ∈ E} (d_a − 1)(d_b − 1)
    core::StopReason stop_reason = core::StopReason::None;
};

/// Score candidate links with the configured method and universe.
/// Read-only over `graph`.
[[nodiscard]] LinkScoreResult score_links(const core::Graph& graph, const LinkScoreConfig& config);

/// Score one pair (0 when the family is empty or the pair is adjacent).
[[nodiscard]] double link_score(const core::Graph& graph, uint32_t u, uint32_t v, LinkMethod m,
                                bool evidence_only = true);

/// Parse "3,9,12" (node ids; spaces allowed). nullopt on any bad item or an
/// empty list.
[[nodiscard]] std::optional<std::vector<uint32_t>> parse_link_nodes(std::string_view text);

/// Parse "0-3,2-7" (undirected pairs). nullopt on any bad item, a self
/// pair or an empty list.
[[nodiscard]] std::optional<std::vector<std::pair<uint32_t, uint32_t>>>
parse_link_pairs(std::string_view text);

/// What to leave out of the projection before recomputing (LNK-03).
struct LinkExclusions {
    std::vector<uint32_t> nodes;
    std::vector<std::pair<uint32_t, uint32_t>> edges;  ///< Undirected
};

/// One internal vertex of a family, with the counts its term uses.
struct LinkInternal {
    uint32_t node = 0;
    uint32_t degree = 0;
    uint32_t d_internal = 0;
    uint32_t d_external = 0;
    std::vector<uint32_t> external;   ///< Neighbors that counted as external
};

/// The complete provenance record of one pair's score.
struct LinkExplanation {
    LinkMethod method = LinkMethod::Ch3L2;
    uint32_t source = 0;
    uint32_t target = 0;
    bool     adjacent = false;          ///< The pair is already linked: not a candidate
    double   score = 0.0;
    std::vector<std::vector<uint32_t>> paths;   ///< Every path, canonical order
    std::vector<double> contributions;          ///< Per path (L3) or per internal vertex (L2)
    std::vector<LinkInternal> internal;         ///< C_h, ascending
    LinkExclusions excluded;                    ///< What was left out
};

/// Explain `u`–`v` under `m`, optionally with nodes or edges excluded.
[[nodiscard]] LinkExplanation explain_link(const core::Graph& graph, uint32_t u, uint32_t v,
                                           LinkMethod m, const LinkExclusions& exclude = {},
                                           bool evidence_only = true);

} // namespace apeiron::systems
