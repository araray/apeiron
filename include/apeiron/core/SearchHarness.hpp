// include/apeiron/core/SearchHarness.hpp
// ============================================================================
// Apeiron — recall harness against the exact reference (spec v1.1 S1-11, T08)
// ============================================================================
//
// recall_curve() measures the HNSW index against HNSWIndex::exact_search on
// in-corpus queries:
//
//   - Queries are live entities sampled with a fixed seed (reproducible);
//     each query excludes itself on both sides (k + 1 searched, the query
//     entity dropped, then cut to k), so a duplicate of the query still
//     counts as a neighbor and self is never one.
//   - For each beam width ef the report gives recall@k (|approx ∩ exact| /
//     |exact|), mean distance evaluations and underfilled queries — the
//     reproducible quantities — and, separately, wall-clock latency
//     (mean and p95), which varies by host.
//   - A rank witness names the worst miss: the query, the exact neighbor
//     the index lost, its exact rank and distance, so a recall drop can be
//     checked by hand.
// ============================================================================

#pragma once

#include "apeiron/core/HNSWIndex.hpp"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace apeiron::core {

/// The worst miss at one beam width.
struct RankWitness {
    EntityId query = kInvalidEntity;
    EntityId missing = kInvalidEntity;  ///< Exact neighbor not returned
    std::size_t exact_rank = 0;         ///< 1-based rank in the exact list
    float distance = 0.0f;
    double query_recall = 1.0;          ///< That query's recall@k
};

struct RecallPoint {
    std::size_t ef = 0;
    double recall = 0.0;              ///< Mean recall@k over queries
    double min_recall = 1.0;
    double mean_evaluations = 0.0;    ///< Distance evaluations per query
    std::size_t underfilled = 0;      ///< Queries with fewer than k results
    double mean_latency_us = 0.0;     ///< Wall clock; host dependent
    double p50_latency_us = 0.0;
    double p95_latency_us = 0.0;
    double p99_latency_us = 0.0;
    std::size_t below_090 = 0;        ///< Queries with recall < 0.90 (Part 20 floor)
    RankWitness witness;              ///< Valid when min_recall < 1
};

struct RecallReport {
    std::size_t k = 0;
    std::size_t queries = 0;
    uint64_t seed = 0;
    std::string metric;
    std::string selection;          ///< The index's neighbor selection
    uint32_t nodes = 0;             ///< Index nodes
    uint32_t reachable = 0;         ///< Reachable at layer 0 from the entry point
    std::string link_problem;       ///< HNSWIndex::link_problem (empty = sound)
    double exact_mean_evaluations = 0.0;
    double exact_mean_latency_us = 0.0;
    std::vector<RecallPoint> curve;
};

/// Measure recall@k at each beam width in `efs` over `samples` live
/// entities drawn with `seed` (all of them when samples is 0 or larger).
[[nodiscard]] RecallReport recall_curve(const HNSWIndex& index, std::size_t k,
                                        const std::vector<std::size_t>& efs,
                                        std::size_t samples, uint64_t seed);

/// An operating point chosen from a curve (spec RET-02, Part 20): the
/// smallest measured beam width whose mean recall@k reaches `target`.
/// found is false when no measured width does; the caller should widen
/// the sweep or use exact search, not take the widest as good enough.
struct OperatingPoint {
    bool found = false;
    std::size_t ef = 0;
    double recall = 0.0;
    double p95_latency_us = 0.0;
    double best_recall = 0.0;         ///< Highest measured mean recall
};
[[nodiscard]] OperatingPoint choose_operating_point(const RecallReport& report,
                                                    double target);

/// The report as one JSON object.
[[nodiscard]] std::string recall_report_json(const RecallReport& report);

} // namespace apeiron::core
