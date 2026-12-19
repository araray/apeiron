#include "apeiron/systems/CommunityAlign.hpp"
#include "apeiron/systems/GraphComparison.hpp"

#include <algorithm>
#include <map>
#include <set>
#include <stdexcept>
#include <unordered_map>

namespace apeiron::systems {

namespace {

double pairs(uint64_t n) { return static_cast<double>(n) * static_cast<double>(n > 0 ? n - 1 : 0) / 2.0; }

/// label -> anchor node (first member in node order) and size.
struct Group {
    uint32_t anchor = 0;
    uint64_t size = 0;
};

std::map<uint32_t, Group> groups(const Partition& p, const std::function<bool(uint32_t, uint32_t)>& node_less) {
    std::map<uint32_t, Group> out;
    for (uint32_t n = 0; n < p.size(); ++n) {
        if (!p[n]) continue;
        auto [it, fresh] = out.try_emplace(*p[n], Group{n, 0});
        if (!fresh && node_less(n, it->second.anchor)) it->second.anchor = n;
        ++it->second.size;
    }
    return out;
}

}  // namespace

std::optional<double> adjusted_rand_index(const std::vector<uint32_t>& a, const std::vector<uint32_t>& b) {
    const std::size_t n = std::min(a.size(), b.size());
    if (n < 2) return std::nullopt;
    std::map<std::pair<uint32_t, uint32_t>, uint64_t> cell;
    std::unordered_map<uint32_t, uint64_t> rows, cols;
    for (std::size_t i = 0; i < n; ++i) {
        ++cell[{a[i], b[i]}];
        ++rows[a[i]];
        ++cols[b[i]];
    }
    double index = 0, sum_a = 0, sum_b = 0;
    for (const auto& [k, c] : cell) index += pairs(c);
    for (const auto& [k, c] : rows) sum_a += pairs(c);
    for (const auto& [k, c] : cols) sum_b += pairs(c);
    const double expected = sum_a * sum_b / pairs(n);
    const double maximum = (sum_a + sum_b) / 2.0;
    if (maximum == expected) return 1.0;
    return (index - expected) / (maximum - expected);
}

CommunityAlignment align_communities(const Partition& left, const Partition& right,
                                     const std::function<bool(uint32_t, uint32_t)>& node_less) {
    CommunityAlignment out;
    const auto lg = groups(left, node_less), rg = groups(right, node_less);
    std::map<std::pair<uint32_t, uint32_t>, uint64_t> overlap;
    std::vector<uint32_t> la, ra;
    const std::size_t n = std::min(left.size(), right.size());
    for (uint32_t i = 0; i < n; ++i) {
        if (!left[i] || !right[i]) continue;
        ++overlap[{*left[i], *right[i]}];
        la.push_back(*left[i]);
        ra.push_back(*right[i]);
    }
    out.shared = la.size();
    out.adjusted_rand = adjusted_rand_index(la, ra);
    struct Cand {
        uint32_t l, r;
        uint64_t overlap;
        double jaccard;
    };
    std::vector<Cand> cands;
    for (const auto& [k, c] : overlap) {
        const auto ls = lg.at(k.first).size, rs = rg.at(k.second).size;
        cands.push_back({k.first, k.second, c, static_cast<double>(c) / static_cast<double>(ls + rs - c)});
    }
    std::sort(cands.begin(), cands.end(), [&](const Cand& a, const Cand& b) {
        if (a.overlap != b.overlap) return a.overlap > b.overlap;
        if (a.jaccard != b.jaccard) return a.jaccard > b.jaccard;
        const uint32_t al = lg.at(a.l).anchor, bl = lg.at(b.l).anchor;
        if (al != bl) return node_less(al, bl);
        return node_less(rg.at(a.r).anchor, rg.at(b.r).anchor);
    });
    std::set<uint32_t> used_l, used_r;
    uint64_t paired = 0;
    for (const auto& c : cands) {
        if (used_l.count(c.l) || used_r.count(c.r)) continue;
        used_l.insert(c.l);
        used_r.insert(c.r);
        paired += c.overlap;
        out.matches.push_back({lg.at(c.l).anchor, rg.at(c.r).anchor, lg.at(c.l).size, rg.at(c.r).size, c.overlap,
                               c.jaccard});
    }
    out.moved = out.shared - paired;
    std::vector<CommunityMatch> lone_l, lone_r;
    for (const auto& [k, g] : lg)
        if (!used_l.count(k)) lone_l.push_back({g.anchor, std::nullopt, g.size, 0, 0, 0.0});
    for (const auto& [k, g] : rg)
        if (!used_r.count(k)) lone_r.push_back({std::nullopt, g.anchor, 0, g.size, 0, 0.0});
    std::sort(lone_l.begin(), lone_l.end(), [&](const auto& a, const auto& b) { return node_less(*a.left, *b.left); });
    std::sort(lone_r.begin(), lone_r.end(), [&](const auto& a, const auto& b) { return node_less(*a.right, *b.right); });
    out.matches.insert(out.matches.end(), lone_l.begin(), lone_l.end());
    out.matches.insert(out.matches.end(), lone_r.begin(), lone_r.end());
    return out;
}

namespace {

/// The connected parts of each community, joined by relations in either
/// direction (Louvain reads the symmetric projection): per community label
/// in ascending order, its parts, ordered by smallest member.
std::map<uint32_t, std::vector<std::vector<uint32_t>>> community_parts(const core::Graph& graph,
                                                                        const Partition& p) {
    const uint32_t n = std::min<uint32_t>(static_cast<uint32_t>(p.size()), graph.num_nodes());
    std::vector<std::vector<uint32_t>> adj(n);
    for (uint32_t u = 0; u < n; ++u)
        for (const auto& e : graph.neighbors(u))
            if (e.target < n && e.target != u) {
                adj[u].push_back(e.target);
                adj[e.target].push_back(u);
            }
    std::map<uint32_t, std::vector<std::vector<uint32_t>>> out;
    std::vector<uint8_t> seen(n, 0);
    for (uint32_t s = 0; s < n; ++s) {
        if (!p[s] || seen[s]) continue;
        const uint32_t label = *p[s];
        std::vector<uint32_t> part{s}, stack{s};
        seen[s] = 1;
        while (!stack.empty()) {
            const uint32_t u = stack.back();
            stack.pop_back();
            for (const auto v : adj[u]) {
                if (seen[v] || !p[v] || *p[v] != label) continue;
                seen[v] = 1;
                part.push_back(v);
                stack.push_back(v);
            }
        }
        out[label].push_back(std::move(part));
    }
    return out;
}

}  // namespace

uint64_t disconnected_communities(const core::Graph& graph, const Partition& p) {
    uint64_t out = 0;
    for (const auto& [label, parts] : community_parts(graph, p)) out += parts.size() > 1 ? 1u : 0u;
    return out;
}

SplitPartition split_disconnected(const core::Graph& graph, const Partition& p) {
    SplitPartition out;
    out.partition.assign(p.size(), std::nullopt);
    uint32_t next = 0;
    for (const auto& [label, parts] : community_parts(graph, p)) {
        if (parts.size() > 1) ++out.split;
        for (const auto& part : parts) {
            for (const auto v : part) out.partition[v] = next;
            ++next;
        }
    }
    out.communities = next;
    return out;
}

SeedStability seed_stability(const std::vector<uint32_t>& base,
                             const std::vector<std::vector<uint32_t>>& others) {
    SeedStability out;
    uint32_t k = 0;
    for (const auto l : base) k = std::max(k, l + 1);
    out.size.assign(k, 0);
    for (const auto l : base) ++out.size[l];
    out.jaccard_mean.assign(k, 0.0);
    out.jaccard_min.assign(k, others.empty() ? 1.0 : 2.0);
    for (const auto& o : others) {
        if (o.size() != base.size())
            throw std::invalid_argument("seed_stability: every labeling must cover the same items");
        const std::size_t n = base.size();
        out.ari.push_back(adjusted_rand_index(base, o).value_or(1.0));
        out.nmi.push_back(normalized_mutual_information(base, o));
        // Matched overlap: each base community's best Jaccard in this run.
        std::map<uint32_t, uint64_t> other_size;
        std::map<std::pair<uint32_t, uint32_t>, uint64_t> both;
        for (std::size_t i = 0; i < n; ++i) {
            ++other_size[o[i]];
            ++both[{base[i], o[i]}];
        }
        std::vector<double> best(k, 0.0);
        for (const auto& [cd, shared] : both) {
            const double j = static_cast<double>(shared) /
                             static_cast<double>(out.size[cd.first] + other_size[cd.second] - shared);
            best[cd.first] = std::max(best[cd.first], j);
        }
        for (uint32_t c = 0; c < k; ++c) {
            out.jaccard_mean[c] += best[c] / static_cast<double>(others.size());
            out.jaccard_min[c] = std::min(out.jaccard_min[c], best[c]);
        }
    }
    if (others.empty()) out.jaccard_mean.assign(k, 1.0);
    return out;
}

}  // namespace apeiron::systems
