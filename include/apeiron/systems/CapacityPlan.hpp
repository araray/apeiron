#pragma once
// Spec Part 19, "Capacity planning": estimate what a corpus needs before
// ingestion, find the arena region that limits it and the smallest viable
// arena size. The v1 regions are computed with the arena's own layout
// (init_superblock), the HNSW node and upper-pool rules and the edge-store
// reservation; the v2 rows are the spec's planning estimates. All sizes are
// checked 64-bit byte counts.
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace apeiron::systems {

struct PlanInput {
    uint64_t passages = 0;          ///< N
    uint32_t dim = 0;               ///< d
    uint32_t M = 16;                ///< HNSW upper degree (layer 0 holds 2M)
    uint64_t text_bytes = 0;        ///< T, stored text
    uint64_t metadata_bytes = 0;    ///< Per-document metadata JSON, in all
    uint64_t arcs = 0;              ///< A, directed traversal arcs (0: 20N)
    uint32_t workers = 1;           ///< W
    uint64_t entity_capacity = 0;   ///< 0: the default (1,048,576)
    std::optional<uint64_t> size_mib;  ///< An arena size to check
};

/// One requirement against one region of an arena of a given size.
struct RegionFit {
    std::string region;   ///< entities, dense, hnsw_nodes, hnsw_upper, edge_store, blob
    uint64_t need = 0;    ///< Bytes (entities: rows)
    uint64_t room = 0;    ///< Bytes (entities: rows)
    bool fits = false;
    [[nodiscard]] double load() const noexcept { return room ? static_cast<double>(need) / static_cast<double>(room) : 1e300; }
};

struct PlanEstimate {
    std::string item;
    std::string formula;
    uint64_t bytes = 0;
};

struct CapacityPlan {
    std::vector<PlanEstimate> estimates;   ///< The spec's planning table
    std::vector<RegionFit> at_size;        ///< Fits at size_mib, when given
    std::string limiting;                  ///< The most loaded region at size_mib
    bool fits = false;                     ///< Every region fits at size_mib
    std::optional<uint64_t> smallest_mib;  ///< Smallest arena size where all fit
    std::string no_fit;                    ///< Without smallest_mib: why no size fits
    std::vector<RegionFit> at_smallest;
    std::string limiting_at_smallest;
    std::string error;                     ///< Non-empty: the input cannot be planned
};

[[nodiscard]] CapacityPlan plan_capacity(const PlanInput& in);

/// The region fits of an arena of `size_mib` MiB for `in`.
[[nodiscard]] std::vector<RegionFit> region_fits(const PlanInput& in, uint64_t size_mib);

}  // namespace apeiron::systems
