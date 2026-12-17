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
#include <unordered_map>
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

/// Shortest-path lengths from one node over the visible relations, never
/// through a blocked node; unreachable nodes are absent.
[[nodiscard]] std::expected<std::unordered_map<uint32_t, float>, std::string> single_source_lengths(
    const core::Graph& graph, uint32_t source, const std::function<bool(uint32_t)>& blocked);

/// Max-min (farthest point) landmarks among `n` candidates: start at
/// `first`, then repeatedly take the candidate farthest from its nearest
/// landmark (ties: the lower index). `from(i)` gives candidate i's
/// distances to every candidate (infinity: unreachable). `coverage`
/// receives the largest distance from a candidate to its nearest
/// landmark (infinity when one cannot reach any).
[[nodiscard]] std::vector<std::size_t> maxmin_landmarks(std::size_t n, std::size_t k, std::size_t first,
                                                        const std::function<std::vector<double>(std::size_t)>& from,
                                                        double* coverage = nullptr);

/// The flag complex filtration: a pair's value is the shortest visible
/// relation between them, infinity without one.
[[nodiscard]] std::expected<GraphMatrix, std::string> flag_matrix(const core::Graph& graph,
                                                                  const std::vector<uint32_t>& rows);

}  // namespace apeiron::systems
