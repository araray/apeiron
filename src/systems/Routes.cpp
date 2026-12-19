// src/systems/Routes.cpp
// ============================================================================
// Apeiron — Paths by objective (spec v1.1 Part 11)
// ============================================================================

#include "apeiron/systems/Routes.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <map>
#include <queue>
#include <set>
#include <sstream>
#include <tuple>
#include <utility>

namespace apeiron::systems {

namespace {

constexpr uint32_t kNone = std::numeric_limits<uint32_t>::max();

/// The relation an arc offers under the exclusions, or nothing.
const core::HalfEdge* eligible(const core::Graph& g, uint32_t u, const core::HalfEdge& e,
                               const std::vector<core::EdgeType>& excluded) {
    const auto allowed = [&](core::EdgeType t) {
        return std::find(excluded.begin(), excluded.end(), t) == excluded.end();
    };
    if (allowed(e.type)) return &e;
    const core::HalfEdge* best = nullptr;
    for (const auto& s : g.suppressed(u, e.target)) {
        if (!allowed(s.type)) continue;
        if (!best || core::relation_precedence(s.type) > core::relation_precedence(best->type))
            best = &s;
    }
    return best;
}

bool has_type(const core::Graph& g, uint32_t u, uint32_t v, core::EdgeType t) {
    for (const auto& e : g.neighbors(u)) {
        if (e.target != v) continue;
        if (e.type == t) return true;
        for (const auto& s : g.suppressed(u, v))
            if (s.type == t) return true;
        return false;
    }
    return false;
}

std::string arc_name(uint32_t u, uint32_t v) {
    return std::to_string(u) + "->" + std::to_string(v);
}

/// Search state shared across the searches of one request.
struct Budget {
    uint64_t limit = kUnlimitedRouteWork;
    uint64_t used = 0;
    core::OpMeter meter;
    explicit Budget(const RouteConfig& c) : limit(c.max_work), meter(c.control) {}
};

/// A label: what a node has been reached with.
struct Label {
    double   value = 0.0;   ///< Cost (min) or width (max)
    uint32_t hops = 0;
};

enum class SearchOutcome : uint8_t { Found, NoPath, Limit, Stopped };

struct Search {
    const core::Graph& g;
    const RouteConfig& cfg;
    Budget& budget;
    /// The objective this run optimizes. Widest runs twice: once for the
    /// best bottleneck (Widest), then fewest hops (Hops) over the arcs
    /// whose capacity reaches it — a max-min label with a hop tie-break is
    /// not monotone under extension, so one pass cannot do both.
    RouteMode active = RouteMode::Shortest;
    double min_capacity = -1.0;   ///< Phase two: arcs below are left out

    [[nodiscard]] bool widest() const noexcept { return active == RouteMode::Widest; }

    /// a better than b?
    [[nodiscard]] bool better(const Label& a, const Label& b) const noexcept {
        if (widest()) return a.value > b.value;
        return a.value < b.value;
    }

    [[nodiscard]] double step_cost(const core::HalfEdge& r) const {
        if (active == RouteMode::Hops) return 1.0;
        if (widest()) return static_cast<double>(r.weight);
        double c = cfg.cost == RouteCost::Length ? static_cast<double>(r.length)
                                                 : -std::log(static_cast<double>(r.weight));
        c += cfg.hop_penalty;
        if (r.type == core::EdgeType::Hallucinated) c += cfg.inferred_penalty;
        return c;
    }

    [[nodiscard]] bool traversable(const core::HalfEdge& r) const {
        if (static_cast<double>(r.weight) < min_capacity) return false;
        if (cfg.mode == RouteMode::Widest) return r.weight > 0.0f;
        if (cfg.mode != RouteMode::Hops && cfg.cost == RouteCost::NegLog) return r.weight > 0.0f;
        return true;
    }

    /// Run from `s` toward `t` with banned nodes and arcs. Fills `nodes`.
    SearchOutcome run(uint32_t s, uint32_t t, const std::vector<uint8_t>& banned_node,
                      const std::set<std::pair<uint32_t, uint32_t>>& banned_arc,
                      std::vector<uint32_t>& nodes) {
        const uint32_t n = g.num_nodes();
        std::vector<Label> label(n);
        std::vector<uint8_t> reached(n, 0), settled(n, 0);
        std::vector<uint32_t> pred(n, kNone);
        // Queue entries: (label, node); the comparator puts the best on top.
        using Entry = std::pair<Label, uint32_t>;
        auto worse = [this](const Entry& a, const Entry& b) {
            if (better(a.first, b.first)) return false;
            if (better(b.first, a.first)) return true;
            return a.second > b.second;
        };
        std::priority_queue<Entry, std::vector<Entry>, decltype(worse)> pq(worse);
        label[s] = Label{.value = widest() ? std::numeric_limits<double>::infinity() : 0.0,
                         .hops = 0};
        reached[s] = 1;
        pq.emplace(label[s], s);
        while (!pq.empty()) {
            const auto [lab, u] = pq.top();
            pq.pop();
            if (settled[u]) continue;
            if (better(label[u], lab) || better(lab, label[u])) continue;  // stale entry
            if (budget.used >= budget.limit) return SearchOutcome::Limit;
            if (budget.meter.tick()) return SearchOutcome::Stopped;
            ++budget.used;
            settled[u] = 1;
            if (u == t) {
                nodes.clear();
                for (uint32_t x = t; x != kNone; x = pred[x]) nodes.push_back(x);
                std::reverse(nodes.begin(), nodes.end());
                return SearchOutcome::Found;
            }
            for (const auto& e : g.neighbors(u)) {
                const uint32_t v = e.target;
                if (v == u || v >= n || settled[v] || banned_node[v]) continue;
                if (!banned_arc.empty() && banned_arc.count({u, v})) continue;
                const core::HalfEdge* r = eligible(g, u, e, cfg.exclude_types);
                if (!r || !traversable(*r)) continue;
                const double c = step_cost(*r);
                Label next{.value = widest() ? std::min(lab.value, c) : lab.value + c,
                           .hops = lab.hops + 1};
                if (!reached[v] || better(next, label[v])) {
                    label[v] = next;
                    pred[v] = u;
                    reached[v] = 1;
                    pq.emplace(next, v);
                } else if (!better(label[v], next) && u < pred[v]) {
                    pred[v] = u;  // equally good: the smaller predecessor
                }
            }
        }
        return SearchOutcome::NoPath;
    }
};

/// Validate every eligible arc's inputs; the first bad one, else empty.
std::string check_inputs(const core::Graph& g, const RouteConfig& cfg) {
    const uint32_t n = g.num_nodes();
    for (uint32_t u = 0; u < n; ++u) {
        for (const auto& e : g.neighbors(u)) {
            if (e.target == u || e.target >= n) continue;
            const core::HalfEdge* r = eligible(g, u, e, cfg.exclude_types);
            if (!r) continue;
            if (cfg.mode == RouteMode::Widest) {
                if (!std::isfinite(r->weight) || r->weight < 0.0f)
                    return "arc " + arc_name(u, e.target) + " has capacity (weight) " +
                           std::to_string(r->weight) + "; capacities must be finite and >= 0";
                continue;
            }
            if (cfg.mode == RouteMode::Hops) continue;
            if (cfg.cost == RouteCost::Length) {
                if (!std::isfinite(r->length) || r->length < 0.0f)
                    return "arc " + arc_name(u, e.target) + " has length " +
                           std::to_string(r->length) +
                           "; lengths must be finite and >= 0 (none is substituted)";
            } else if (!std::isfinite(r->weight) || r->weight < 0.0f || r->weight > 1.0f) {
                return "arc " + arc_name(u, e.target) + " has weight " +
                       std::to_string(r->weight) +
                       "; cost=neglog needs a utility in (0, 1] (0 is left out)";
            }
        }
    }
    return {};
}

Route build_route(const core::Graph& g, const Search& s, const std::vector<uint32_t>& nodes) {
    Route r;
    r.nodes = nodes;
    r.hops = nodes.empty() ? 0 : static_cast<uint32_t>(nodes.size() - 1);
    double width = std::numeric_limits<double>::infinity();
    for (std::size_t i = 0; i + 1 < nodes.size(); ++i) {
        const uint32_t u = nodes[i], v = nodes[i + 1];
        const core::HalfEdge* rel = nullptr;
        for (const auto& e : g.neighbors(u)) {
            if (e.target != v) continue;
            rel = eligible(g, u, e, s.cfg.exclude_types);
            break;
        }
        if (!rel) continue;  // cannot happen for a searched route
        RouteStep st{.source = u, .target = v, .type = rel->type,
                     .symmetric = has_type(g, v, u, rel->type), .length = rel->length,
                     .weight = rel->weight, .cost = s.step_cost(*rel)};
        r.length += static_cast<double>(rel->length);
        width = std::min(width, static_cast<double>(rel->weight));
        if (rel->type == core::EdgeType::Hallucinated) ++r.inferred;
        if (s.widest()) {
            r.cost = width;
        } else {
            r.cost += st.cost;
        }
        r.steps.push_back(st);
    }
    if (!r.steps.empty()) r.bottleneck = width;
    return r;
}

double edge_jaccard(const Route& a, const Route& b) {
    std::set<std::pair<uint32_t, uint32_t>> ea, eb;
    for (const auto& s : a.steps) ea.emplace(std::min(s.source, s.target), std::max(s.source, s.target));
    for (const auto& s : b.steps) eb.emplace(std::min(s.source, s.target), std::max(s.source, s.target));
    if (ea.empty() && eb.empty()) return 1.0;
    std::size_t both = 0;
    for (const auto& e : ea) both += eb.count(e);
    return static_cast<double>(both) / static_cast<double>(ea.size() + eb.size() - both);
}

}  // namespace

const char* route_mode_name(RouteMode m) noexcept {
    switch (m) {
        case RouteMode::Hops:         return "hops";
        case RouteMode::Widest:       return "widest";
        case RouteMode::Alternatives: return "alternatives";
        case RouteMode::Shortest:     break;
    }
    return "shortest";
}

const char* route_cost_name(RouteCost c) noexcept {
    return c == RouteCost::NegLog ? "neglog" : "length";
}

std::optional<std::vector<core::EdgeType>> parse_edge_types(std::string_view text) {
    static constexpr std::pair<std::string_view, core::EdgeType> kNames[] = {
        {"original", core::EdgeType::Original},     {"hnsw", core::EdgeType::HNSW},
        {"hallucinated", core::EdgeType::Hallucinated}, {"physarum", core::EdgeType::Physarum},
        {"manual", core::EdgeType::Manual},
    };
    std::vector<core::EdgeType> out;
    std::size_t at = 0;
    while (true) {
        const std::size_t k = text.find(',', at);
        std::string item(text.substr(at, k == std::string_view::npos ? std::string_view::npos : k - at));
        item.erase(0, item.find_first_not_of(' '));
        item.erase(item.find_last_not_of(' ') + 1);
        for (auto& c : item) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
        bool found = false;
        for (const auto& [name, t] : kNames) {
            if (item == name) {
                if (std::find(out.begin(), out.end(), t) == out.end()) out.push_back(t);
                found = true;
            }
        }
        if (!found) return std::nullopt;
        if (k == std::string_view::npos) break;
        at = k + 1;
    }
    return out;
}

const char* route_direction_name(RouteDirection d) noexcept {
    switch (d) {
        case RouteDirection::Out: return "out";
        case RouteDirection::In: return "in";
        case RouteDirection::Both: return "both";
    }
    return "out";
}

std::optional<RouteDirection> parse_route_direction(std::string_view name) noexcept {
    for (const auto d : {RouteDirection::Out, RouteDirection::In, RouteDirection::Both})
        if (name == route_direction_name(d)) return d;
    return std::nullopt;
}

namespace {

bool holds(const core::Graph& g, uint32_t u, uint32_t v, core::EdgeType t) {
    if (u >= g.num_nodes()) return false;
    for (const auto& e : g.neighbors(u))
        if (e.target == v && e.type == t) return true;
    for (const auto& e : g.suppressed(u, v))
        if (e.type == t) return true;
    return false;
}

}  // namespace

core::Graph oriented_view(const core::Graph& graph, RouteDirection d) {
    const uint32_t n = graph.num_nodes();
    core::Graph view(n);
    for (uint32_t u = 0; u < n; ++u) view.set_entity_map(u, graph.node_entity(u));
    const auto put = [&](uint32_t s, const core::HalfEdge& e) {
        if (d != RouteDirection::In)
            (void)view.add_directed_edge(s, e.target, e.weight, e.length, e.type, e.conductivity);
        if (d != RouteDirection::Out)
            (void)view.add_directed_edge(e.target, s, e.weight, e.length, e.type, e.conductivity);
    };
    for (uint32_t u = 0; u < n; ++u)
        for (const auto& e : graph.neighbors(u)) put(u, e);
    graph.for_each_suppressed(put);
    return view;
}

RouteStep stored_step(const core::Graph& original, RouteStep step) {
    if (!holds(original, step.source, step.target, step.type)) std::swap(step.source, step.target);
    step.symmetric = holds(original, step.source, step.target, step.type) &&
                     holds(original, step.target, step.source, step.type);
    return step;
}

std::vector<RouteStep> route_steps(const core::Graph& graph, const std::vector<uint32_t>& nodes) {
    const RouteConfig cfg;
    Budget b(cfg);
    Search s{graph, cfg, b, cfg.mode};
    return build_route(graph, s, nodes).steps;
}

RouteResult find_routes(const core::Graph& g, uint32_t source, uint32_t sink,
                        const RouteConfig& cfg) {
    RouteResult result;
    result.mode = cfg.mode;
    const uint32_t n = g.num_nodes();
    if (source >= n || sink >= n) {
        result.status = PathStatus::InvalidInput;
        result.detail = "endpoint out of range (graph has " + std::to_string(n) + " nodes)";
        return result;
    }
    if (!(cfg.hop_penalty >= 0.0) || !std::isfinite(cfg.hop_penalty) ||
        !(cfg.inferred_penalty >= 0.0) || !std::isfinite(cfg.inferred_penalty)) {
        result.status = PathStatus::InvalidInput;
        result.detail = "penalties must be finite and >= 0";
        return result;
    }
    if (cfg.mode == RouteMode::Alternatives && cfg.k == 0) {
        result.status = PathStatus::InvalidInput;
        result.detail = "k must be at least 1";
        return result;
    }
    if (source == sink) {
        result.status = PathStatus::Identical;
        Route r;
        r.nodes = {source};
        result.routes.push_back(std::move(r));
        result.exact = true;
        return result;
    }
    if (auto bad = check_inputs(g, cfg); !bad.empty()) {
        result.status = PathStatus::InvalidInput;
        result.detail = std::move(bad);
        return result;
    }

    Budget budget(cfg);
    Search search{g, cfg, budget, cfg.mode == RouteMode::Alternatives ? RouteMode::Shortest : cfg.mode};
    std::vector<uint8_t> no_nodes(n, 0);
    const std::set<std::pair<uint32_t, uint32_t>> no_arcs;
    auto finish = [&](SearchOutcome o) {
        result.settled = budget.used;
        switch (o) {
            case SearchOutcome::Limit:
                result.limited = true;
                result.status = PathStatus::Limit;
                result.detail = "max_work=" + std::to_string(cfg.max_work) +
                                " settled nodes reached before the sink was decided";
                break;
            case SearchOutcome::Stopped:
                result.status = PathStatus::Stopped;
                result.stop_reason = budget.meter.reason();
                result.routes.clear();
                break;
            case SearchOutcome::NoPath:
                result.status = PathStatus::NoPath;
                result.detail = "the sink is unreachable over the eligible relations";
                break;
            case SearchOutcome::Found:
                result.status = PathStatus::Found;
                break;
        }
    };

    std::vector<uint32_t> nodes;
    SearchOutcome first = search.run(source, sink, no_nodes, no_arcs, nodes);
    if (first == SearchOutcome::Found && cfg.mode == RouteMode::Widest) {
        // Phase two: the fewest hops among the routes with that bottleneck.
        double width = std::numeric_limits<double>::infinity();
        for (std::size_t i = 0; i + 1 < nodes.size(); ++i) {
            for (const auto& e : g.neighbors(nodes[i])) {
                if (e.target != nodes[i + 1]) continue;
                width = std::min(width, static_cast<double>(eligible(g, nodes[i], e, cfg.exclude_types)->weight));
                break;
            }
        }
        Search hops{g, cfg, budget, RouteMode::Hops, width};
        first = hops.run(source, sink, no_nodes, no_arcs, nodes);
    }
    if (first != SearchOutcome::Found) {
        finish(first);
        return result;
    }
    result.routes.push_back(build_route(g, search, nodes));
    if (cfg.mode != RouteMode::Alternatives || cfg.k == 1) {
        result.exact = true;
        finish(SearchOutcome::Found);
        return result;
    }

    // Yen: each next route deviates from the previous one at a spur node.
    auto key = [](const Route& r) { return std::make_tuple(r.cost, r.nodes); };
    std::vector<Route> pool;
    std::set<std::vector<uint32_t>> known{result.routes[0].nodes};
    SearchOutcome outcome = SearchOutcome::Found;
    while (result.routes.size() < cfg.k) {
        const Route prev = result.routes.back();
        for (std::size_t i = 0; i + 1 < prev.nodes.size(); ++i) {
            const uint32_t spur = prev.nodes[i];
            std::set<std::pair<uint32_t, uint32_t>> banned_arc;
            for (const auto& a : result.routes) {
                if (a.nodes.size() > i + 1 &&
                    std::equal(prev.nodes.begin(), prev.nodes.begin() + static_cast<std::ptrdiff_t>(i) + 1,
                               a.nodes.begin())) {
                    banned_arc.emplace(a.nodes[i], a.nodes[i + 1]);
                }
            }
            std::vector<uint8_t> banned_node(n, 0);
            for (std::size_t j = 0; j < i; ++j) banned_node[prev.nodes[j]] = 1;
            std::vector<uint32_t> tail;
            const SearchOutcome o = search.run(spur, sink, banned_node, banned_arc, tail);
            if (o == SearchOutcome::Limit || o == SearchOutcome::Stopped) {
                outcome = o;
                break;
            }
            if (o != SearchOutcome::Found) continue;
            std::vector<uint32_t> whole(prev.nodes.begin(),
                                        prev.nodes.begin() + static_cast<std::ptrdiff_t>(i));
            whole.insert(whole.end(), tail.begin(), tail.end());
            if (!known.insert(whole).second) continue;
            pool.push_back(build_route(g, search, whole));
        }
        if (outcome != SearchOutcome::Found) break;
        if (pool.empty()) break;  // every loopless route has been found
        const auto best = std::min_element(pool.begin(), pool.end(), [&](const Route& a, const Route& b) {
            return key(a) < key(b);
        });
        result.routes.push_back(*best);
        pool.erase(best);
    }
    for (auto& r : result.routes) r.overlap = edge_jaccard(r, result.routes.front());
    if (outcome == SearchOutcome::Found) {
        result.exact = true;
        finish(SearchOutcome::Found);
    } else {
        finish(outcome);
        if (outcome == SearchOutcome::Limit) {
            result.detail = "max_work=" + std::to_string(cfg.max_work) + " reached after " +
                            std::to_string(result.routes.size()) +
                            " route(s); these are not the exact top " + std::to_string(cfg.k);
        }
    }
    return result;
}

RouteEvidence route_evidence(const std::vector<Route>& routes,
                             const std::function<std::optional<std::string>(uint32_t)>& family_of) {
    RouteEvidence out;
    std::vector<std::set<std::string>> fams(routes.size());
    out.routes.resize(routes.size());
    for (std::size_t i = 0; i < routes.size(); ++i) {
        const auto& nodes = routes[i].nodes;
        for (std::size_t k = 1; k + 1 < nodes.size(); ++k) {
            if (const auto f = family_of(nodes[k])) fams[i].insert(*f);
            else ++out.routes[i].unknown;
        }
    }
    for (std::size_t i = 0; i < routes.size(); ++i) {
        auto& r = out.routes[i];
        r.families.assign(fams[i].begin(), fams[i].end());
        for (const auto& f : fams[i]) r.shared_with_shortest += fams[0].count(f);
    }
    for (std::size_t i = 1; i < routes.size(); ++i) {
        if (!out.independent) {
            out.independent = i;
            continue;
        }
        const std::size_t j = *out.independent;
        const auto a = out.routes[i].shared_with_shortest, b = out.routes[j].shared_with_shortest;
        if (a < b || (a == b && routes[i].overlap < routes[j].overlap)) out.independent = i;
    }
    for (std::size_t i = 0; i < routes.size() && !out.avoiding_inferred; ++i)
        if (routes[i].inferred == 0) out.avoiding_inferred = i;
    if (!routes.empty()) {
        std::set<std::string> shared = fams[0];
        for (std::size_t i = 1; i < routes.size(); ++i)
            std::erase_if(shared, [&](const std::string& f) { return !fams[i].count(f); });
        out.shared_families.assign(shared.begin(), shared.end());
    }
    return out;
}

core::Graph masked_view(const core::Graph& graph, const std::function<bool(uint32_t)>& masked) {
    const uint32_t n = graph.num_nodes();
    core::Graph view(n);
    for (uint32_t u = 0; u < n; ++u) view.set_entity_map(u, graph.node_entity(u));
    const auto put = [&](uint32_t s, const core::HalfEdge& e) {
        if (masked(s) || masked(e.target)) return;
        (void)view.add_directed_edge(s, e.target, e.weight, e.length, e.type, e.conductivity);
    };
    for (uint32_t u = 0; u < n; ++u)
        for (const auto& e : graph.neighbors(u)) put(u, e);
    graph.for_each_suppressed(put);
    return view;
}

const char* fragility_status_name(RouteFragility::Status s) noexcept {
    switch (s) {
    case RouteFragility::Status::Computed: return "computed";
    case RouteFragility::Status::NoRoute: return "no_route";
    case RouteFragility::Status::AboveCeiling: return "above_ceiling";
    case RouteFragility::Status::Unsupported: return "unsupported";
    case RouteFragility::Status::Stopped: return "stopped";
    }
    return "unknown";
}

RouteFragility route_fragility(const core::Graph& graph, uint32_t source, uint32_t sink, const FragilityConfig& config,
                               const std::function<std::optional<std::string>(uint32_t)>& family_of) {
    RouteFragility out;
    std::map<std::string, std::vector<uint32_t>> members;
    std::vector<std::optional<std::string>> fam(graph.num_nodes());
    for (uint32_t n = 0; n < graph.num_nodes(); ++n) {
        fam[n] = family_of(n);
        if (fam[n] && n != source && n != sink) members[*fam[n]].push_back(n);
    }
    // One rerun without the given families: the best route, or none.
    struct Run {
        std::optional<Route> route;
        std::string failure;  // "" within the ceiling
        bool stopped = false;
        core::StopReason reason = core::StopReason::None;
    };
    const auto run = [&](const std::set<std::string>& removed) {
        Run r;
        ++out.searches;
        std::vector<char> hidden(graph.num_nodes(), 0);
        for (const auto& f : removed)
            if (const auto it = members.find(f); it != members.end())
                for (const auto n : it->second) hidden[n] = 1;
        const auto view = removed.empty() ? graph : masked_view(graph, [&](uint32_t n) { return hidden[n] != 0; });
        auto cfg = config.route;
        cfg.k = 1;
        const auto res = find_routes(view, source, sink, cfg);
        if (res.status == PathStatus::Stopped || res.status == PathStatus::Limit) {
            r.stopped = true;
            r.reason = res.stop_reason;
            return r;
        }
        if (res.routes.empty()) {
            r.failure = "no_route";
            return r;
        }
        r.route = res.routes.front();
        if (config.ceiling && r.route->cost > *config.ceiling) r.failure = "above_ceiling";
        return r;
    };
    const auto internal = [](const Route& r) {
        std::vector<uint32_t> v;
        for (std::size_t i = 1; i + 1 < r.nodes.size(); ++i) v.push_back(r.nodes[i]);
        std::sort(v.begin(), v.end());
        v.erase(std::unique(v.begin(), v.end()), v.end());
        return v;
    };
    const auto witnesses = [&](const Route& r, uint64_t* unknown) {
        std::set<std::string> f;
        for (const auto n : internal(r)) {
            if (fam[n]) f.insert(*fam[n]);
            else if (unknown) ++*unknown;
        }
        return std::vector<std::string>(f.begin(), f.end());
    };
    const auto base = run({});
    if (base.stopped) {
        out.status = RouteFragility::Status::Stopped;
        out.stop_reason = base.reason;
        return out;
    }
    out.baseline = base.route;
    if (!base.route) {
        out.status = RouteFragility::Status::NoRoute;
        return out;
    }
    if (!base.failure.empty()) {
        out.status = RouteFragility::Status::AboveCeiling;
        return out;
    }
    out.families = witnesses(*base.route, &out.unknown);
    if (out.families.empty()) {
        out.status = RouteFragility::Status::Unsupported;
        return out;
    }
    out.refuted_below = 1;  // the empty set: the baseline is within the ceiling
    const auto before = internal(*base.route);
    for (const auto& f : out.families) {
        if (out.searches >= config.max_searches) {
            out.capped = true;
            break;
        }
        const auto r = run({f});
        if (r.stopped) {
            out.status = RouteFragility::Status::Stopped;
            out.stop_reason = r.reason;
            return out;
        }
        FamilyRemoval m;
        m.family = f;
        m.failure = r.failure;
        m.destroyed = !r.failure.empty();
        m.route = r.route;
        if (r.route) {
            m.families = witnesses(*r.route, nullptr);
            const auto after = internal(*r.route);
            std::set_difference(before.begin(), before.end(), after.begin(), after.end(), std::back_inserter(m.lost));
            std::set_difference(after.begin(), after.end(), before.begin(), before.end(), std::back_inserter(m.gained));
        } else {
            m.lost = before;
        }
        out.destroyed += m.destroyed;
        out.removals.push_back(std::move(m));
    }
    out.fragility = static_cast<double>(out.destroyed) / static_cast<double>(out.removals.size());
    // Minimum removal set: depth 1 is the single removals above.
    for (const auto& m : out.removals)
        if (m.destroyed) {
            out.minimum = std::vector<std::string>{m.family};
            out.minimum_failure = m.failure;
            out.minimum_exact = true;
            return out;
        }
    if (out.capped) return out;
    out.refuted_below = 2;
    std::set<std::set<std::string>> seen;
    bool exhausted = false;  // the budget ran out: every later search returns at once
    std::function<bool(const std::set<std::string>&, uint32_t)> search =
        [&](const std::set<std::string>& removed, uint32_t left) -> bool {
        if (!seen.insert(removed).second) return false;
        if (out.searches >= config.max_searches) {
            exhausted = true;
            return false;
        }
        const auto r = run(removed);
        if (r.stopped) {
            out.status = RouteFragility::Status::Stopped;
            out.stop_reason = r.reason;
            exhausted = true;
            return false;
        }
        if (!r.failure.empty()) {
            out.minimum = std::vector<std::string>(removed.begin(), removed.end());
            out.minimum_failure = r.failure;
            return true;
        }
        if (left == 0) return false;
        for (const auto& f : witnesses(*r.route, nullptr)) {
            if (removed.count(f)) continue;
            auto next = removed;
            next.insert(f);
            if (search(next, left - 1)) return true;
        }
        return false;
    };
    for (uint32_t size = 2; size <= std::min<uint32_t>(config.max_set, 3); ++size) {
        seen.clear();
        bool found = false;
        for (const auto& f : out.families) {
            if (search({f}, size - 1)) {
                found = true;
                break;
            }
        }
        if (found) {
            // Every smaller size was refuted in full: a budget that ran out
            // returned before (an exhausted search finds nothing later).
            out.minimum_exact = true;
            return out;
        }
        if (exhausted) return out;
        out.refuted_below = size + 1;
    }
    return out;
}

}  // namespace apeiron::systems
