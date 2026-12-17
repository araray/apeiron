#pragma once
// Distance matrices of graph spaces for persistent homology (spec v1.1
// TDA-01): shortest-path lengths, and the flag complex's edge filtration.
// Infinity marks a pair the filtration never joins (different components,
// or no relation in a flag complex); no substitute distance is used.

#include "apeiron/core/Graph.hpp"
#include "apeiron/core/OpControl.hpp"

#include <cstdint>
#include <expected>
#include <functional>
#include <string>
#include <vector>

namespace apeiron::systems {

struct GraphMatrix {
    std::vector<float> d;        ///< Row-major, rows.size() squared, symmetric
    uint64_t arcs = 0;           ///< flag: visible arcs among the rows
    uint64_t unreachable = 0;    ///< graph distance: pairs never joined
    core::StopReason stopped = core::StopReason::None;
};

/// Shortest-path lengths between `rows` over the graph's visible relations,
/// never through a node `blocked` refuses; a directed pair takes the
/// shorter direction. A negative or non-finite length is an error.
[[nodiscard]] std::expected<GraphMatrix, std::string> graph_distance_matrix(
    const core::Graph& graph, const std::vector<uint32_t>& rows, const std::function<bool(uint32_t)>& blocked,
    const core::OpControl& control = {});

/// The flag complex filtration: a pair's value is the shortest visible
/// relation between them, infinity without one.
[[nodiscard]] std::expected<GraphMatrix, std::string> flag_matrix(const core::Graph& graph,
                                                                  const std::vector<uint32_t>& rows);

}  // namespace apeiron::systems
