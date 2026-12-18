// src/systems/LayerMix.cpp — see include/apeiron/systems/LayerMix.hpp.

#include "apeiron/systems/LayerMix.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <optional>
#include <set>

namespace apeiron::systems {
namespace {

std::optional<core::EdgeType> type_of(std::string_view name) {
    const auto eq = [&](std::string_view b) {
        if (name.size() != b.size()) return false;
        for (std::size_t i = 0; i < b.size(); ++i)
            if (std::tolower(static_cast<unsigned char>(name[i])) != std::tolower(static_cast<unsigned char>(b[i])))
                return false;
        return true;
    };
    if (eq("Original")) return core::EdgeType::Original;
    if (eq("HNSW")) return core::EdgeType::HNSW;
    if (eq("Hallucinated")) return core::EdgeType::Hallucinated;
    if (eq("Physarum")) return core::EdgeType::Physarum;
    if (eq("Manual")) return core::EdgeType::Manual;
    return std::nullopt;
}

std::string_view trim(std::string_view s) {
    while (!s.empty() && std::isspace(static_cast<unsigned char>(s.front()))) s.remove_prefix(1);
    while (!s.empty() && std::isspace(static_cast<unsigned char>(s.back()))) s.remove_suffix(1);
    return s;
}

}  // namespace

std::expected<std::vector<LayerWeight>, std::string> parse_layer_weights(std::string_view text) {
    std::vector<LayerWeight> out;
    std::set<core::EdgeType> seen;
    double total = 0.0;
    while (true) {
        const auto comma = text.find(',');
        const auto item = trim(text.substr(0, comma));
        if (item.empty()) return std::unexpected("layers: an empty entry");
        const auto colon = item.find(':');
        const auto name = trim(item.substr(0, colon));
        const auto t = type_of(name);
        if (!t)
            return std::unexpected("layers: unknown relation type '" + std::string(name) +
                                   "' (Original, HNSW, Hallucinated, Physarum or Manual)");
        if (!seen.insert(*t).second) return std::unexpected("layers: '" + std::string(name) + "' is named twice");
        double c = 1.0;
        if (colon != std::string_view::npos) {
            const std::string num(trim(item.substr(colon + 1)));
            char* end = nullptr;
            c = std::strtod(num.c_str(), &end);
            if (num.empty() || end != num.c_str() + num.size() || !std::isfinite(c) || c < 0.0)
                return std::unexpected("layers: the coefficient of '" + std::string(name) +
                                       "' must be a finite number >= 0");
        }
        total += c;
        out.push_back({*t, c});
        if (comma == std::string_view::npos) break;
        text.remove_prefix(comma + 1);
    }
    if (!(total > 0.0)) return std::unexpected("layers: the coefficients sum to zero");
    return out;
}

std::expected<LayerComposition, std::string> compose_layers(const core::Graph& graph,
                                                            const std::vector<LayerWeight>& layers) {
    LayerComposition out;
    std::map<core::EdgeType, double> coef;
    for (const auto& l : layers) {
        if (!std::isfinite(l.coefficient) || l.coefficient < 0.0)
            return std::unexpected("a layer coefficient must be a finite number >= 0");
        if (!coef.emplace(l.type, l.coefficient).second) return std::unexpected("a layer is selected twice");
        out.denominator += l.coefficient;
    }
    if (!(out.denominator > 0.0)) return std::unexpected("the layer coefficients sum to zero");

    const uint32_t n = graph.num_nodes();
    // Every relation, visible or suppressed, by unordered pair and layer:
    // the maximum affinity, and how many arcs met it.
    struct Cell {
        float best = 0.0f;
        float length = 0.0f;
        uint32_t arcs = 0;
    };
    std::map<std::pair<uint32_t, uint32_t>, std::map<core::EdgeType, Cell>> cells;
    std::string error;
    const auto take = [&](uint32_t s, const core::HalfEdge& e) {
        if (!coef.count(e.type)) {
            ++out.unselected;
            return;
        }
        if (!std::isfinite(e.weight) || e.weight < 0.0f) {
            if (error.empty())
                error = "a relation of a selected layer has a negative or non-finite weight (" +
                        std::to_string(s) + " -> " + std::to_string(e.target) + ")";
            return;
        }
        auto& c = cells[{std::min(s, e.target), std::max(s, e.target)}][e.type];
        if (c.arcs == 0 || e.weight > c.best) {
            c.best = e.weight;
            c.length = e.length;
        }
        ++c.arcs;
    };
    for (uint32_t u = 0; u < n; ++u)
        for (const auto& e : graph.neighbors(u)) take(u, e);
    graph.for_each_suppressed([&](uint32_t s, const core::HalfEdge& e) { take(s, e); });
    if (!error.empty()) return std::unexpected(error);

    out.graph = core::Graph(n);
    for (uint32_t u = 0; u < n; ++u) out.graph.set_entity_map(u, graph.node_entity(u));
    for (const auto& [pair, by_layer] : cells) {
        ComposedPair p;
        p.u = pair.first;
        p.v = pair.second;
        double sum = 0.0, best = -1.0;
        float length = 0.0f;
        for (const auto& [type, c] : by_layer) {
            ++out.pairs_per_layer[type];
            out.parallel += c.arcs - 1;  // every arc but the one that set the maximum
            p.per_layer[type] = c.best;
            const double contribution = coef.at(type) * c.best;
            sum += contribution;
            if (contribution > best ||
                (contribution == best && core::relation_precedence(type) > core::relation_precedence(p.witness))) {
                best = contribution;
                p.witness = type;
                length = c.length;
            }
        }
        p.weight = sum / out.denominator;
        (void)out.graph.add_edge(p.u, p.v, static_cast<float>(p.weight), length, p.witness);
        out.pairs.push_back(std::move(p));
    }
    return out;
}

}  // namespace apeiron::systems
