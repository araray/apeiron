// include/apeiron/core/GraphQuality.hpp
// ============================================================================
// Apeiron — graph quality as an output (spec v1.1 "Graph quality is an
// output", GRA-03)
// ============================================================================
//
// graph_quality() reports two things about a graph built from an index:
//
//   - Structure, read from the visible view: nodes, arcs and logical edges
//     (a symmetric pair counts once, a one-sided arc once), suppressed
//     relations, density 2m / [n(n-1)] over logical edges (null with a
//     reason below two nodes), connected components and the largest,
//     isolate fraction, degree quantiles and concentration (the share of
//     arcs held by the top 1% of nodes by degree), edge-length quantiles.
//   - Row quality (GRA-03): rows sampled per stratum with a fixed seed and
//     compared with the exact in-corpus k nearest others. A row is the
//     node's geometric (HNSW-typed) relations, visible or suppressed. Each
//     stratum reports mean and minimum recall (|row ∩ exact| / |exact|) and
//     mean Jaccard (|row ∩ exact| / |row ∪ exact|), with the worst row as
//     a witness. Strata:
//       random          every row with a vector
//       high_degree     the top decile by visible degree
//       low_density     the top decile by the row's longest geometric edge
//                       (its local scale)
//       newly_ingested  the top decile by entity id (the latest rows)
//       multilingual    unavailable: the arena records no language
//       family          one row per evidence family (the lowest node with a
//                       vector), when the caller supplies families:
//                       resampling at the document-family level
//     A stratum with no rows says why.
//   - The rest of the spec's list: component size quantiles, the duplicate
//     fraction (rows with a zero-length visible arc to another row), the
//     proposal share (logical edges whose visible relation is a proposal,
//     Hallucinated), the reciprocal neighbor rate (over the random
//     stratum: of each sampled row's exact k nearest, the share that list
//     the row among their own exact k nearest) and, with families, the
//     source-family diversity (distinct families per known row, and the
//     families the largest component spans).
// ============================================================================

#pragma once

#include "apeiron/core/Graph.hpp"
#include "apeiron/core/HNSWIndex.hpp"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

namespace apeiron::core {

/// Order statistics of a sample (nearest-rank quantiles).
struct Quantiles {
    double min = 0.0;
    double p50 = 0.0;
    double p90 = 0.0;
    double p99 = 0.0;
    double max = 0.0;
};

/// Row quality of one stratum.
struct StratumQuality {
    std::string name;
    std::size_t population = 0;   ///< Rows in the stratum
    std::size_t rows = 0;         ///< Rows sampled
    double mean_recall = 0.0;
    double min_recall = 0.0;
    double mean_jaccard = 0.0;
    uint32_t worst_node = 0;      ///< Witness: the sampled row with the lowest recall
    std::string unavailable;      ///< Why the stratum has no rows (empty when it has)
};

/// The whole report.
struct GraphQualityReport {
    uint32_t nodes = 0;
    uint64_t arcs = 0;               ///< Visible half-edges
    uint64_t logical_edges = 0;      ///< Symmetric pairs once, one-sided arcs once
    uint64_t suppressed = 0;         ///< Suppressed relations (GRA-01)
    std::optional<double> density;   ///< 2m / [n(n-1)] over logical edges
    std::string density_note;        ///< Why density is null
    uint32_t components = 0;
    uint32_t largest_component = 0;
    double isolate_fraction = 0.0;
    Quantiles degree;
    double top_percent_arc_share = 0.0;  ///< Arcs held by the top 1% of nodes
    std::optional<Quantiles> length;     ///< Edge lengths; null without edges
    std::optional<Quantiles> component_size;  ///< Sizes of the components; null without nodes
    double duplicate_fraction = 0.0;     ///< Rows with a zero-length visible arc to another row
    uint64_t zero_length_edges = 0;      ///< Logical edges of length 0
    std::optional<double> proposal_share;  ///< Proposed (Hallucinated) logical edges; null without edges
    std::optional<double> reciprocal_rate;  ///< Over the random stratum; null when nothing was sampled
    uint64_t reciprocal_pairs = 0;       ///< Neighbor choices the rate was measured on

    /// Source-family diversity, when families were supplied.
    struct Families {
        uint64_t known = 0;             ///< Rows with a family
        uint64_t unknown = 0;           ///< Rows without one
        uint64_t families = 0;          ///< Distinct families
        double diversity = 0.0;         ///< families / known (1 = every row its own source)
        uint64_t largest_component_families = 0;  ///< Families the largest component spans
    };
    std::optional<Families> families;

    std::size_t k = 0;
    std::size_t per_stratum = 0;
    uint64_t seed = 0;
    std::string metric;
    std::vector<StratumQuality> strata;
    std::string family_resampling;   ///< How rows were resampled by family, or why not
};

/// Measure `graph` and, against exact search on `index`, the quality of
/// up to `per_stratum` sampled rows in each stratum (k exact neighbors per
/// row). Graph nodes map to entities through Graph::node_entity, or are
/// their own entity ids when unmapped. `families` maps entities to their
/// evidence family (systems::evidence_families); null = unknown.
[[nodiscard]] GraphQualityReport graph_quality(const Graph& graph, const HNSWIndex& index,
                                               std::size_t k, std::size_t per_stratum,
                                               uint64_t seed,
                                               const std::unordered_map<EntityId, std::string>* families = nullptr);

/// The report as one JSON object.
[[nodiscard]] std::string graph_quality_json(const GraphQualityReport& report);

} // namespace apeiron::core
