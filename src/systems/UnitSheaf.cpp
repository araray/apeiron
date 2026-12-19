// src/systems/UnitSheaf.cpp
// ============================================================================
// Apeiron — unit-aware typed restriction maps (spec Part 13, STR-03)
// ============================================================================

#include "apeiron/systems/UnitSheaf.hpp"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <map>
#include <numeric>
#include <set>

namespace apeiron::systems {

namespace {

struct UnitRow {
    const char* symbol;
    const char* dimension;
    const char* canonical;
    double mul;
    double div;
};

// Exact factors: a sub-unit divides (3000 ms / 1000 = 3 exactly).
constexpr UnitRow kUnits[] = {
    {"ns", "time", "s", 1, 1e9},        {"us", "time", "s", 1, 1e6},       {"µs", "time", "s", 1, 1e6},
    {"ms", "time", "s", 1, 1e3},        {"s", "time", "s", 1, 1},          {"sec", "time", "s", 1, 1},
    {"min", "time", "s", 60, 1},        {"h", "time", "s", 3600, 1},       {"d", "time", "s", 86400, 1},
    {"mm", "length", "m", 1, 1e3},      {"cm", "length", "m", 1, 1e2},     {"m", "length", "m", 1, 1},
    {"km", "length", "m", 1e3, 1},      {"mg", "mass", "kg", 1, 1e6},      {"g", "mass", "kg", 1, 1e3},
    {"kg", "mass", "kg", 1, 1},         {"t", "mass", "kg", 1e3, 1},       {"B", "data", "B", 1, 1},
    {"kB", "data", "B", 1e3, 1},        {"KB", "data", "B", 1e3, 1},       {"MB", "data", "B", 1e6, 1},
    {"GB", "data", "B", 1e9, 1},        {"TB", "data", "B", 1e12, 1},      {"KiB", "data", "B", 1024.0, 1},
    {"MiB", "data", "B", 1048576.0, 1}, {"GiB", "data", "B", 1073741824.0, 1},
    {"TiB", "data", "B", 1099511627776.0, 1},
};

std::string_view trim(std::string_view s) {
    while (!s.empty() && (s.front() == ' ' || s.front() == '\t')) s.remove_prefix(1);
    while (!s.empty() && (s.back() == ' ' || s.back() == '\t')) s.remove_suffix(1);
    return s;
}

}  // namespace

std::optional<UnitInfo> unit_info(std::string_view symbol) {
    for (const auto& u : kUnits)
        if (symbol == u.symbol) return UnitInfo{u.dimension, u.canonical, u.mul, u.div};
    return std::nullopt;
}

std::optional<Quantity> make_quantity(double value, std::string_view unit) {
    if (!std::isfinite(value)) return std::nullopt;
    const auto info = unit_info(trim(unit));
    if (!info) return std::nullopt;
    const double canonical = value * info->mul / info->div;
    if (!std::isfinite(canonical)) return std::nullopt;
    return Quantity{canonical, info->dimension, std::string(trim(unit)), info->canonical_unit};
}

std::optional<Quantity> parse_quantity(std::string_view text) {
    text = trim(text);
    double value = 0.0;
    const auto [end, ec] = std::from_chars(text.data(), text.data() + text.size(), value);
    if (ec != std::errc() || end == text.data()) return std::nullopt;
    const std::string_view unit = trim(std::string_view(end, static_cast<std::size_t>(text.data() + text.size() - end)));
    return make_quantity(value, unit);
}

ConsistencyResult compute_unit_consistency(const QuantityAccessor& quantity_of, const NeighborAccessor& get_neighbors,
                                           uint32_t num_nodes, const std::string& field, double threshold,
                                           const core::OpControl& control, UnitFieldReport* report) {
    ConsistencyResult result;
    result.field = "real";
    result.restriction_mode = "units";
    result.rank_method = "exact: nonzero scalar unit factors, edges - nodes + components on the compared relations";
    result.threshold_used = static_cast<float>(threshold);
    UnitFieldReport rep;
    rep.field = field;

    // Stalks: one quantity per row, or none.
    std::vector<std::optional<Quantity>> q(num_nodes);
    std::map<std::string, std::string> dims;  // dimension -> canonical unit
    for (uint32_t n = 0; n < num_nodes; ++n) {
        bool present = false;
        q[n] = quantity_of(n, &present);
        if (q[n]) {
            ++rep.rows;
            dims.emplace(q[n]->dimension, q[n]->canonical_unit);
        } else if (present) {
            ++rep.unparsed;
        }
    }
    if (dims.size() == 1) {
        rep.dimension = dims.begin()->first;
        rep.canonical_unit = dims.begin()->second;
    } else if (dims.size() > 1) {
        rep.dimension = "mixed";
    }

    // Relations once whichever way they point, the larger weight.
    std::map<std::pair<uint32_t, uint32_t>, float> relations;
    for (uint32_t u = 0; u < num_nodes; ++u) {
        if (control.check() != core::StopReason::None) break;
        for (const auto& [v, w] : get_neighbors(u)) {
            if (v == u || v >= num_nodes) continue;
            const float weight = std::isfinite(w) && w > 0.0f ? w : 0.0f;
            auto [it, fresh] = relations.emplace(std::make_pair(std::min(u, v), std::max(u, v)), weight);
            if (!fresh) it->second = std::max(it->second, weight);
        }
    }
    if (const auto stop = control.check(); stop != core::StopReason::None) {
        result.stop_reason = stop;
        result.error = std::string("stopped (") + core::stop_reason_name(stop) + ")";
        return result;
    }

    struct Acc {
        double sum = 0.0, sum_w_sq = 0.0, sum_w = 0.0;
        float max = 0.0f;
        uint32_t degree = 0;
    };
    std::vector<Acc> acc(num_nodes);
    std::vector<uint32_t> parent(num_nodes), cparent(num_nodes);
    std::iota(parent.begin(), parent.end(), 0u);
    std::iota(cparent.begin(), cparent.end(), 0u);
    const auto find = [](std::vector<uint32_t>& p, uint32_t x) {
        while (p[x] != x) x = p[x] = p[p[x]];
        return x;
    };
    std::vector<bool> touched(num_nodes, false);
    std::vector<float> deltas;
    double sum_sq = 0.0, sum = 0.0;
    for (const auto& [ends, weight] : relations) {
        const auto [u, v] = ends;
        if (!q[u] || !q[v]) {
            ++result.excluded_relations;
            continue;
        }
        if (q[u]->dimension != q[v]->dimension) {
            ++rep.incomparable;
            ++result.excluded_relations;
            continue;
        }
        ++rep.compared;
        const double diff = std::fabs(q[u]->canonical - q[v]->canonical);
        const double tol = 1e-12 * std::max(std::fabs(q[u]->canonical), std::fabs(q[v]->canonical));
        const bool consistent = diff <= threshold + tol;
        const float delta = consistent && diff <= tol ? 0.0f : static_cast<float>(diff);
        result.worst_edges.push_back(EdgeCoboundary{.source = u, .target = v, .delta = delta, .weight = weight,
                                                    .consistent = consistent});
        deltas.push_back(delta);
        sum += delta;
        sum_sq += static_cast<double>(delta) * delta;
        if (!consistent) ++result.inconsistent_edges;
        for (const uint32_t n : {u, v}) {
            touched[n] = true;
            acc[n].sum += delta;
            acc[n].max = std::max(acc[n].max, delta);
            ++acc[n].degree;
            acc[n].sum_w_sq += static_cast<double>(weight) * delta * delta;
            acc[n].sum_w += weight;
        }
        parent[find(parent, u)] = find(parent, v);
        if (consistent) cparent[find(cparent, u)] = find(cparent, v);
    }

    // Structural H¹ and components over the rows holding a quantity.
    uint64_t components = 0, touched_vertices = 0, touched_components = 0;
    std::set<uint32_t> consistent_roots;
    for (uint32_t n = 0; n < num_nodes; ++n) {
        if (!q[n]) continue;
        if (find(parent, n) == n) ++components;
        consistent_roots.insert(find(cparent, n));
        if (!touched[n]) continue;
        ++touched_vertices;
        if (find(parent, n) == n) ++touched_components;
    }
    result.total_components = static_cast<uint32_t>(components);
    result.consistent_components = static_cast<uint32_t>(consistent_roots.size());
    result.h1_dimension = static_cast<uint32_t>(rep.compared + touched_components - touched_vertices);
    result.active_rows = rep.compared;
    result.total_edges = static_cast<uint32_t>(rep.compared);
    result.evaluated_relations = rep.compared;

    if (!deltas.empty()) {
        result.mean_delta = static_cast<float>(sum / static_cast<double>(deltas.size()));
        result.global_frobenius = static_cast<float>(std::sqrt(sum_sq));
        result.max_delta = *std::max_element(deltas.begin(), deltas.end());
        std::vector<float> sorted = deltas;
        std::sort(sorted.begin(), sorted.end());
        const std::size_t m = sorted.size();
        result.median_delta = m % 2 ? sorted[m / 2] : (sorted[m / 2 - 1] + sorted[m / 2]) / 2.0f;
    }
    std::stable_sort(result.worst_edges.begin(), result.worst_edges.end(),
                     [](const EdgeCoboundary& a, const EdgeCoboundary& b) { return a.delta > b.delta; });
    if (result.worst_edges.size() > 10) result.worst_edges.resize(10);

    for (uint32_t n = 0; n < num_nodes; ++n) {
        if (!q[n]) continue;
        NodeConsistency nc;
        nc.node_id = n;
        nc.degree = acc[n].degree;
        nc.score = acc[n].degree > 0 ? static_cast<float>(acc[n].sum / acc[n].degree) : 0.0f;
        nc.max_edge_delta = acc[n].max;
        nc.valid_weight = acc[n].sum_w;
        if (acc[n].sum_w > 0.0) nc.rms = static_cast<float>(std::sqrt(acc[n].sum_w_sq / acc[n].sum_w));
        nc.flagged = !std::isnan(nc.rms) && nc.rms > threshold;
        if (nc.flagged) result.flagged_nodes.push_back(n);
        result.node_scores.push_back(nc);
    }
    if (report) *report = std::move(rep);
    return result;
}

}  // namespace apeiron::systems
