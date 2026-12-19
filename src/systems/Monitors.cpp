// src/systems/Monitors.cpp — graph-evolution monitors (spec Part 10).
#include "apeiron/systems/Monitors.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <set>
#include <utility>

namespace apeiron::systems {

GraphMonitors graph_monitors(const core::Graph& g,
                             const std::function<std::optional<std::string>(uint32_t)>& family_of,
                             const std::function<bool(uint32_t)>& skip) {
    GraphMonitors m;
    const uint32_t n = g.num_nodes();
    const auto skipped = [&](uint32_t v) { return skip && skip(v); };
    std::set<std::pair<uint32_t, uint32_t>> pairs;
    g.for_each_edge([&](uint32_t u, const core::HalfEdge& e) {
        if (!std::isfinite(e.weight) || !std::isfinite(e.length) || !std::isfinite(e.conductivity)) ++m.nonfinite;
        if (u == e.target || skipped(u) || skipped(e.target)) return;
        pairs.emplace(std::min(u, e.target), std::max(u, e.target));
    });
    std::vector<uint64_t> degree(n, 0);
    std::vector<uint32_t> parent(n);
    std::iota(parent.begin(), parent.end(), 0u);
    const auto find = [&](uint32_t v) {
        while (parent[v] != v) v = parent[v] = parent[parent[v]];
        return v;
    };
    uint64_t known = 0, cross = 0;
    for (const auto& [a, b] : pairs) {
        ++degree[a];
        ++degree[b];
        parent[find(a)] = find(b);
        const auto fa = family_of(a), fb = family_of(b);
        if (fa && fb) {
            ++known;
            cross += *fa != *fb;
        }
    }
    std::vector<uint64_t> d;
    for (uint32_t v = 0; v < n; ++v) {
        if (skipped(v)) continue;
        d.push_back(degree[v]);
        m.isolates += degree[v] == 0;
        m.components += find(v) == v;
    }
    m.nodes = d.size();
    m.relations = pairs.size();
    if (m.nodes >= 2) m.density = static_cast<double>(m.relations) / (static_cast<double>(m.nodes) * static_cast<double>(m.nodes - 1) / 2.0);
    const double total = 2.0 * static_cast<double>(m.relations);
    if (total > 0) {
        // Gini of the degrees: sum_i (2i - n - 1) x_(i) / (n sum x).
        std::sort(d.begin(), d.end());
        double acc = 0.0;
        for (std::size_t i = 0; i < d.size(); ++i)
            acc += (2.0 * static_cast<double>(i + 1) - static_cast<double>(d.size()) - 1.0) * static_cast<double>(d[i]);
        m.degree_gini = acc / (static_cast<double>(d.size()) * total);
        for (const auto x : d)
            if (x > 0) {
                const double p = static_cast<double>(x) / total;
                m.degree_entropy -= p * std::log2(p);
            }
    }
    if (known > 0) m.cross_family_share = static_cast<double>(cross) / static_cast<double>(known);
    return m;
}

std::vector<MonitorSignal> monitor_signals(const GraphMonitors& now, const std::optional<GraphMonitors>& base) {
    std::vector<MonitorSignal> out;
    if (now.nonfinite > 0)
        out.push_back({"nonfinite_weights", "a weight or length is not a finite number",
                       "hard invariant: stop publication"});
    if (now.cross_family_share && *now.cross_family_share < 0.5)
        out.push_back({"same_origin", "most relations join rows of one source family: apparent agreement is correlated",
                       "collapse roots and require a fresh source"});
    if (base) {
        const bool denser = now.density > base->density;
        const bool less_diverse = now.cross_family_share && base->cross_family_share &&
                                  *now.cross_family_share < *base->cross_family_share;
        if (denser && less_diverse)
            out.push_back({"redundant_shortcuts", "higher density with falling source diversity",
                           "freeze admissions and compare roots"});
        if (now.isolates > base->isolates)
            out.push_back({"fragmentation", "more isolated rows than the base: structure was fragmented",
                           "inspect component coverage before interpreting any gain"});
    }
    return out;
}

}  // namespace apeiron::systems
