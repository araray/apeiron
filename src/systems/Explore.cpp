#include "apeiron/systems/Explore.hpp"

#include <algorithm>
#include <unordered_set>

namespace apeiron::systems {

std::vector<uint32_t> Expansion::path_to(uint32_t n) const {
    std::vector<uint32_t> path{n};
    for (auto it = parent.find(n); it != parent.end(); it = parent.find(it->second)) path.push_back(it->second);
    std::reverse(path.begin(), path.end());
    return path;
}

Expansion expand_links(const core::Graph& graph, const std::vector<uint32_t>& seeds, uint64_t hops,
                       std::size_t per_seed_step, uint64_t additions, const std::function<bool(uint32_t)>& eligible,
                       const std::function<bool(uint32_t, uint32_t)>& tie_less, const std::function<bool()>& stop) {
    Expansion out;
    std::unordered_set<uint32_t> in_union(seeds.begin(), seeds.end());
    std::vector<std::vector<uint32_t>> frontier;  // per seed, the passages at the current depth
    frontier.reserve(seeds.size());
    for (const uint32_t s : seeds) frontier.push_back({s});
    for (uint64_t h = 1; h <= hops && !out.capped; ++h) {
        for (std::size_t i = 0; i < seeds.size() && !out.capped; ++i) {
            std::vector<uint32_t> next;
            std::sort(frontier[i].begin(), frontier[i].end(), tie_less);
            std::size_t taken = 0;
            for (const uint32_t u : frontier[i]) {
                if (stop && stop()) {
                    out.stopped = true;
                    return out;
                }
                std::vector<const core::HalfEdge*> arcs;
                for (const auto& e : graph.neighbors(u))
                    if (eligible(e.target)) arcs.push_back(&e);
                std::sort(arcs.begin(), arcs.end(), [&](const core::HalfEdge* a, const core::HalfEdge* b) {
                    return a->weight != b->weight ? a->weight > b->weight : tie_less(a->target, b->target);
                });
                for (const auto* e : arcs) {
                    if (taken == per_seed_step) break;
                    ++out.visited;
                    ++taken;
                    if (in_union.count(e->target)) continue;
                    if (out.added.size() == additions) {
                        out.capped = true;
                        break;
                    }
                    in_union.insert(e->target);
                    out.added.push_back(e->target);
                    out.parent.emplace(e->target, u);
                    out.origin.emplace(e->target, seeds[i]);
                    next.push_back(e->target);
                }
                if (out.capped || taken == per_seed_step) break;
            }
            frontier[i] = std::move(next);
        }
    }
    return out;
}

}  // namespace apeiron::systems
