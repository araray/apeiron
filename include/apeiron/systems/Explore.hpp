#pragma once
// Graph expansion for EXPLORE (spec v1.1 Part 07, RET-02).
//
// Breadth-first from each seed over the graph's visible links. At each step
// a seed's frontier (the passages it reached at the previous depth, in tie
// order) offers its eligible arcs strongest first; at most `per_seed_step`
// arcs are followed per seed per step, and at most `additions` new
// passages join the union. A passage already in the union is visited but
// not added again; the first seed to reach a passage owns it. Ranking is
// not done here: expansion only proposes candidates (the caller checks
// each against the query).

#include "apeiron/core/Graph.hpp"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <unordered_map>
#include <vector>

namespace apeiron::systems {

struct Expansion {
    std::vector<uint32_t> added;                    ///< New passages, in the order reached
    std::unordered_map<uint32_t, uint32_t> parent;  ///< Added passage -> the node it was reached from
    std::unordered_map<uint32_t, uint32_t> origin;  ///< Added passage -> its seed
    uint64_t visited = 0;                           ///< Arcs followed
    bool capped = false;                            ///< Stopped at `additions`
    bool stopped = false;                           ///< `stop` asked to end the walk

    /// The nodes from the seed to `n` (the seed alone for a seed or an
    /// unknown node).
    [[nodiscard]] std::vector<uint32_t> path_to(uint32_t n) const;
};

[[nodiscard]] Expansion expand_links(const core::Graph& graph, const std::vector<uint32_t>& seeds, uint64_t hops,
                                     std::size_t per_seed_step, uint64_t additions,
                                     const std::function<bool(uint32_t)>& eligible,
                                     const std::function<bool(uint32_t, uint32_t)>& tie_less,
                                     const std::function<bool()>& stop = {});

}  // namespace apeiron::systems
