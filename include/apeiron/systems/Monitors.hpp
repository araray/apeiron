// include/apeiron/systems/Monitors.hpp
//
// Graph-evolution monitors (spec Part 10, "Monitors and interventions").
//
// Diagnostics of one graph, and the signals that compare a branch with its
// base. Each signal is a hypothesis for evaluation, never an intervention
// by itself. Non-finite weights are a hard invariant: they stop
// publication, so a reader must not trust a graph that carries them.
#pragma once

#include "apeiron/core/Graph.hpp"

#include <cstdint>
#include <functional>
#include <optional>
#include <string>
#include <vector>

namespace apeiron::systems {

struct GraphMonitors {
    uint64_t nodes = 0;              ///< Rows considered
    uint64_t relations = 0;          ///< Distinct unordered pairs joined, loops excluded
    double density = 0.0;            ///< relations / C(nodes, 2); 0 below two nodes
    uint64_t isolates = 0;           ///< Rows with no relation
    uint64_t components = 0;         ///< Undirected, isolates included
    double degree_gini = 0.0;        ///< Degree inequality in [0, 1); 0 without relations
    double degree_entropy = 0.0;     ///< Shannon entropy (bits) of the degree share
    /// Relations whose two ends have known, different source families,
    /// among relations whose two ends both have one; null when none do.
    std::optional<double> cross_family_share;
    uint64_t nonfinite = 0;          ///< Half-edges with a non-finite weight, length or conductivity
};

/// The monitors of `graph`, leaving out the rows `skip` names.
[[nodiscard]] GraphMonitors graph_monitors(
    const core::Graph& graph, const std::function<std::optional<std::string>(uint32_t)>& family_of,
    const std::function<bool(uint32_t)>& skip = {});

/// One signal of the Part 10 table, raised by comparing `now` with `base`.
struct MonitorSignal {
    std::string name;            ///< redundant_shortcuts, fragmentation, same_origin, nonfinite_weights
    std::string interpretation;  ///< The table's example interpretation
    std::string response;        ///< The table's response
};

/// Signals for a branch against its base (`base` absent: only those that
/// need no comparison).
[[nodiscard]] std::vector<MonitorSignal> monitor_signals(const GraphMonitors& now,
                                                         const std::optional<GraphMonitors>& base);

}  // namespace apeiron::systems
