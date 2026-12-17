#include "apeiron/systems/GraphSpaces.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <queue>
#include <unordered_map>

namespace apeiron::systems {

namespace {

constexpr float kAbsent = std::numeric_limits<float>::infinity();

std::string bad_length(float len) {
    return "a visible relation has a negative or non-finite length (" + std::to_string(len) + ")";
}

bool valid(float len) { return std::isfinite(len) && len >= 0.0f; }

}  // namespace

std::expected<std::unordered_map<uint32_t, float>, std::string> single_source_lengths(
    const core::Graph& graph, uint32_t source, const std::function<bool(uint32_t)>& blocked) {
    std::unordered_map<uint32_t, float> dist{{source, 0.0f}};
    using Item = std::pair<float, uint32_t>;
    std::priority_queue<Item, std::vector<Item>, std::greater<>> pq;
    pq.push({0.0f, source});
    while (!pq.empty()) {
        const auto [d, u] = pq.top();
        pq.pop();
        if (d > dist.at(u)) continue;
        for (const auto& e : graph.neighbors(u)) {
            if (blocked && blocked(e.target)) continue;
            if (!valid(e.length)) return std::unexpected(bad_length(e.length));
            const float nd = d + e.length;
            const auto it = dist.find(e.target);
            if (it == dist.end() || nd < it->second) {
                dist[e.target] = nd;
                pq.push({nd, e.target});
            }
        }
    }
    return dist;
}

std::vector<std::size_t> maxmin_landmarks(std::size_t n, std::size_t k, std::size_t first,
                                          const std::function<std::vector<double>(std::size_t)>& from,
                                          double* coverage) {
    std::vector<std::size_t> chosen;
    if (n == 0 || k == 0) {
        if (coverage) *coverage = 0.0;
        return chosen;
    }
    std::vector<double> nearest = from(first);
    chosen.push_back(first);
    while (chosen.size() < std::min(k, n)) {
        std::size_t pick = 0;
        double best = -1.0;
        for (std::size_t i = 0; i < n; ++i)
            if (nearest[i] > best) {
                best = nearest[i];
                pick = i;
            }
        if (best <= 0.0) break;  // every candidate is already a landmark's twin
        chosen.push_back(pick);
        const auto d = from(pick);
        for (std::size_t i = 0; i < n; ++i) nearest[i] = std::min(nearest[i], d[i]);
    }
    if (coverage) *coverage = *std::max_element(nearest.begin(), nearest.end());
    return chosen;
}

std::expected<GraphMatrix, std::string> graph_distance_matrix(const core::Graph& graph,
                                                              const std::vector<uint32_t>& rows,
                                                              const std::function<bool(uint32_t)>& blocked,
                                                              const core::OpControl& control) {
    GraphMatrix out;
    const std::size_t m = rows.size();
    out.d.assign(m * m, kAbsent);
    for (std::size_t i = 0; i < m; ++i) {
        if (const auto why = control.check(); why != core::StopReason::None) {
            out.stopped = why;
            return out;
        }
        auto lengths = single_source_lengths(graph, rows[i], blocked);
        if (!lengths) return std::unexpected(lengths.error());
        const auto& dist = *lengths;
        for (std::size_t j = 0; j < m; ++j)
            if (const auto it = dist.find(rows[j]); it != dist.end()) out.d[i * m + j] = it->second;
    }
    for (std::size_t i = 0; i < m; ++i)
        for (std::size_t j = i + 1; j < m; ++j) {
            const float v = std::min(out.d[i * m + j], out.d[j * m + i]);
            out.d[i * m + j] = out.d[j * m + i] = v;
            if (v == kAbsent) ++out.unreachable;
        }
    return out;
}

std::expected<GraphMatrix, std::string> flag_matrix(const core::Graph& graph, const std::vector<uint32_t>& rows) {
    GraphMatrix out;
    const std::size_t m = rows.size();
    out.d.assign(m * m, kAbsent);
    std::unordered_map<uint32_t, std::size_t> index;
    for (std::size_t i = 0; i < m; ++i) index.emplace(rows[i], i);
    for (std::size_t i = 0; i < m; ++i) {
        out.d[i * m + i] = 0.0f;
        for (const auto& e : graph.neighbors(rows[i])) {
            const auto it = index.find(e.target);
            if (it == index.end() || it->second == i) continue;
            if (!valid(e.length)) return std::unexpected(bad_length(e.length));
            float& a = out.d[i * m + it->second];
            float& b = out.d[it->second * m + i];
            a = b = std::min(a, e.length);
            ++out.arcs;
        }
    }
    return out;
}

}  // namespace apeiron::systems
