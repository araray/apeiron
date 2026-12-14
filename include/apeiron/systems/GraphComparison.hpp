// include/apeiron/systems/GraphComparison.hpp
// ============================================================================
// Apeiron — derived graph against an exact reconstruction (spec v1.1 GRA-03:
// "then compare derived communities and top bridge candidates")
// ============================================================================
//
// compare_with_exact() rebuilds the geometric graph the way ingestion builds
// it from the index (each node's k nearest, self skipped, an arc of weight
// 1/(1+length)), but from exact search instead of the HNSW walk, over the same
// node numbering. It then asks the questions an analyst would ask of either
// graph and reports how far the answers agree:
//
//   - communities: Louvain on each graph with the same seed; the counts, the
//     modularity of each, and the normalized mutual information of the two
//     labelings, NMI = 2 I(D;E) / (H(D) + H(E)) (1 when both are one
//     community);
//   - bridge candidates: the top-N link proposals of each graph
//     (CannistraciHebbSystem, legacy_cn_v1) as unordered entity pairs; the
//     overlap, its Jaccard, and up to five pairs proposed only on the
//     derived graph as witnesses.
//
// Only geometric (HNSW-typed) relations of the derived graph take part,
// visible or suppressed: declared and curated relations have no exact
// counterpart. Exact search over every row costs O(n^2 d), so the comparison
// refuses above `max_rows` rows with a reason instead of running.
// ============================================================================

#pragma once

#include "apeiron/core/Graph.hpp"
#include "apeiron/core/HNSWIndex.hpp"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace apeiron::systems {

/// Default cap on rows for the exact reconstruction.
inline constexpr std::size_t kDefaultCompareMaxRows = 2000;

struct GraphComparison {
    std::string unavailable;      ///< Why nothing was compared (empty when it was)
    std::size_t rows = 0;         ///< Nodes with a vector
    std::size_t graph_k = 0;      ///< Construction k (the node itself included, as ingestion)
    std::size_t max_rows = 0;
    uint64_t seed = 0;
    uint64_t derived_arcs = 0;    ///< Geometric arcs of the derived graph
    uint64_t exact_arcs = 0;

    // Communities
    uint32_t derived_communities = 0;
    uint32_t exact_communities = 0;
    double derived_modularity = 0.0;
    double exact_modularity = 0.0;
    double nmi = 0.0;

    // Bridge candidates
    std::string bridge_method;
    std::size_t top_n = 0;
    std::size_t derived_candidates = 0;
    std::size_t exact_candidates = 0;
    std::size_t candidate_overlap = 0;
    std::optional<double> candidate_jaccard;  ///< Null when neither graph proposes anything
    std::vector<std::pair<EntityId, EntityId>> derived_only;  ///< Up to five witnesses
};

/// Compare `derived` with its exact reconstruction from `index`.
[[nodiscard]] GraphComparison compare_with_exact(const core::Graph& derived,
                                                 const core::HNSWIndex& index,
                                                 std::size_t graph_k, std::size_t top_n,
                                                 uint64_t seed,
                                                 std::size_t max_rows = kDefaultCompareMaxRows);

/// Normalized mutual information of two labelings of the same nodes.
[[nodiscard]] double normalized_mutual_information(const std::vector<uint32_t>& a,
                                                   const std::vector<uint32_t>& b);

/// The comparison as one JSON object.
[[nodiscard]] std::string graph_comparison_json(const GraphComparison& c);

} // namespace apeiron::systems
