// src/systems/PhysarumSolver.cpp
// ============================================================================
// Apeiron — Physarum Solver Implementation (fixed-throughput flow model)
// ============================================================================
//
// See the header for the model and the contract. Implementation notes:
//
//   - The projection is built once: every half-edge contributes to its
//     undirected logical edge {a, b} (a < b), whose length is the minimum
//     over the half-edges present (a one-sided link still projects).
//   - Zero-length logical edges are contracted with a union-find; the
//     solve runs over component representatives, renumbered densely in
//     BFS order from the sink's component (deterministic).
//   - All arithmetic is float64. The graph's float fields are read once.
//
// ============================================================================

#include "apeiron/core/Metrics.hpp"
#include "apeiron/systems/PhysarumSolver.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <map>
#include <numeric>
#include <queue>
#include <unordered_map>

namespace apeiron::systems {

const char* path_status_name(PathStatus s) noexcept {
    switch (s) {
    case PathStatus::Found:             return "found";
    case PathStatus::Identical:         return "identical";
    case PathStatus::NoPath:            return "no_path";
    case PathStatus::NotConverged:      return "not_converged";
    case PathStatus::NumericalFailure:  return "numerical_failure";
    case PathStatus::InvalidInput:      return "invalid_input";
    case PathStatus::RouteDisconnected: return "route_disconnected";
    case PathStatus::Stopped:           return "stopped";
    case PathStatus::Limit:             return "limit";
    }
    return "unknown";
}

namespace {

constexpr uint32_t kNone = std::numeric_limits<uint32_t>::max();
constexpr double kFlowFloor = 1e-8;

struct Dsu {
    std::vector<uint32_t> parent;
    explicit Dsu(uint32_t n) : parent(n) {
        std::iota(parent.begin(), parent.end(), 0u);
    }
    uint32_t find(uint32_t x) {
        while (parent[x] != x) {
            parent[x] = parent[parent[x]];
            x = parent[x];
        }
        return x;
    }
    void unite(uint32_t a, uint32_t b) {
        a = find(a);
        b = find(b);
        if (a != b) parent[std::max(a, b)] = std::min(a, b);
    }
};

uint64_t pair_key(uint32_t a, uint32_t b) {
    if (a > b) std::swap(a, b);
    return (static_cast<uint64_t>(a) << 32) | b;
}

/// Deterministic BFS over zero-length adjacency; empty when unreachable.
std::vector<uint32_t> zero_witness(
    const std::unordered_map<uint32_t, std::vector<uint32_t>>& zadj,
    uint32_t from, uint32_t to) {
    if (from == to) return {from};
    std::unordered_map<uint32_t, uint32_t> parent;
    parent[from] = from;
    std::queue<uint32_t> q;
    q.push(from);
    while (!q.empty()) {
        const uint32_t u = q.front();
        q.pop();
        auto it = zadj.find(u);
        if (it == zadj.end()) continue;
        for (uint32_t v : it->second) {
            if (parent.count(v)) continue;
            parent[v] = u;
            if (v == to) {
                std::vector<uint32_t> path{to};
                for (uint32_t x = to; x != from;) {
                    x = parent[x];
                    path.push_back(x);
                }
                std::reverse(path.begin(), path.end());
                return path;
            }
            q.push(v);
        }
    }
    return {};
}

/// Solved component: dense nodes 0..k-1, sink index `t`.
struct Component {
    uint32_t k = 0;
    uint32_t t = 0;
    struct Edge {
        uint32_t i, j;     // dense endpoints
        double   len;      // scaled length (> 0)
        double   raw_len;  // graph length
        uint32_t a, b;     // graph endpoints of the logical edge
    };
    std::vector<Edge> edges;
};

/// Jacobi-preconditioned CG on the grounded Laplacian. Writes p (k-sized,
/// p[t] = 0). Returns false when the budget runs out or values go bad.
bool solve_pressures(const Component& c, const std::vector<double>& g,
                     const std::vector<double>& b, uint32_t budget,
                     std::vector<double>& p) {
    const uint32_t k = c.k;
    std::vector<double> diag(k, 0.0);
    for (std::size_t e = 0; e < c.edges.size(); ++e) {
        diag[c.edges[e].i] += g[e];
        diag[c.edges[e].j] += g[e];
    }
    auto apply = [&](const std::vector<double>& x, std::vector<double>& y) {
        std::fill(y.begin(), y.end(), 0.0);
        for (std::size_t e = 0; e < c.edges.size(); ++e) {
            const auto& ed = c.edges[e];
            const double xi = ed.i == c.t ? 0.0 : x[ed.i];
            const double xj = ed.j == c.t ? 0.0 : x[ed.j];
            const double d = g[e] * (xi - xj);
            y[ed.i] += d;
            y[ed.j] -= d;
        }
        y[c.t] = 0.0;
    };
    p.assign(k, 0.0);
    std::vector<double> r(b), z(k), s(k), as(k);
    r[c.t] = 0.0;
    auto precond = [&](const std::vector<double>& in, std::vector<double>& out) {
        for (uint32_t i = 0; i < k; ++i)
            out[i] = (i == c.t || diag[i] <= 0.0) ? 0.0 : in[i] / diag[i];
    };
    auto dot = [&](const std::vector<double>& x, const std::vector<double>& y) {
        double acc = 0.0;
        for (uint32_t i = 0; i < k; ++i) acc += x[i] * y[i];
        return acc;
    };
    double bnorm = std::sqrt(dot(r, r));
    if (bnorm == 0.0) return true;
    precond(r, z);
    s = z;
    double rz = dot(r, z);
    for (uint32_t it = 0; it < budget; ++it) {
        apply(s, as);
        const double sas = dot(s, as);
        if (!(sas > 0.0) || !std::isfinite(sas)) return false;
        const double alpha = rz / sas;
        for (uint32_t i = 0; i < k; ++i) {
            p[i] += alpha * s[i];
            r[i] -= alpha * as[i];
        }
        p[c.t] = 0.0;
        if (std::sqrt(dot(r, r)) <= 1e-13 * bnorm) return true;
        precond(r, z);
        const double rz_next = dot(r, z);
        if (!std::isfinite(rz_next)) return false;
        const double beta = rz_next / rz;
        rz = rz_next;
        for (uint32_t i = 0; i < k; ++i) s[i] = z[i] + beta * s[i];
    }
    return false;
}

} // namespace

PhysarumSolver::PhysarumSolver(const PhysarumConfig& config) : config_(config) {}

namespace {
// Operational signal aprn_flow_failures_total: a flow that did not settle
// (not converged, numerically failed, no forward route, stopped). Found,
// identical, no path, invalid input and a work limit are not failures of
// the flow itself.
void count_flow_failure(PathStatus s) {
    if (s == PathStatus::NotConverged || s == PathStatus::NumericalFailure ||
        s == PathStatus::RouteDisconnected || s == PathStatus::Stopped)
        (void)core::metric_count("aprn_flow_failures_total", {{"reason", path_status_name(s)}});
}
}  // namespace

PhysarumResult PhysarumSolver::solve(const core::Graph& graph, uint32_t source,
                                     uint32_t sink,
                                     core::EventLog* event_log) const {
    PhysarumResult r = solve_impl(graph, {source}, sink);
    count_flow_failure(r.status);
    if (event_log &&
        (r.status == PathStatus::Found || r.status == PathStatus::NoPath)) {
        event_log->record(core::EventType::PhysarumSolveCompleted, source, sink,
                          r.has_bottleneck ? r.path_conductivity : 0.0f);
    }
    return r;
}

PhysarumResult PhysarumSolver::solve_multi(const core::Graph& graph,
                                           const std::vector<uint32_t>& sources,
                                           uint32_t sink) const {
    PhysarumResult r = solve_impl(graph, sources, sink);
    count_flow_failure(r.status);
    return r;
}

PhysarumResult PhysarumSolver::solve_impl(const core::Graph& graph,
                                          const std::vector<uint32_t>& sources_in,
                                          uint32_t sink) const {
    PhysarumResult r;
    const uint32_t n = graph.num_nodes();
    auto fail = [&r](PathStatus st, std::string why) {
        r.status = st;
        r.detail = std::move(why);
        r.primary_path.clear();
        r.pressures.clear();
        r.edge_conductivity.clear();
        return r;
    };

    // ---- 1. Validate endpoints and configuration --------------------------
    if (sink >= n) {
        return fail(PathStatus::InvalidInput,
                    "sink " + std::to_string(sink) + " out of range (graph has " +
                        std::to_string(n) + " nodes)");
    }
    std::vector<uint32_t> sources(sources_in);
    std::sort(sources.begin(), sources.end());
    sources.erase(std::unique(sources.begin(), sources.end()), sources.end());
    if (sources.empty()) return fail(PathStatus::InvalidInput, "no source given");
    for (uint32_t s : sources) {
        if (s >= n) {
            return fail(PathStatus::InvalidInput,
                        "source " + std::to_string(s) + " out of range (graph has " +
                            std::to_string(n) + " nodes)");
        }
    }
    const auto& cfg = config_;
    if (!(cfg.eta > 0.0 && cfg.eta <= 1.0)) {
        return fail(PathStatus::InvalidInput, "eta must satisfy 0 < eta <= 1");
    }
    if (!(cfg.d_min > 0.0 && cfg.d_min <= cfg.d_max && std::isfinite(cfg.d_max))) {
        return fail(PathStatus::InvalidInput,
                    "conductivity bounds must be positive, finite and ordered");
    }
    if (cfg.iterations == 0) {
        return fail(PathStatus::InvalidInput, "iterations must be at least 1");
    }
    if (sources.size() == 1 && sources[0] == sink) {
        r.status = PathStatus::Identical;
        r.detail = "source and sink are the same node";
        r.primary_path = {sink};
        return r;
    }

    // ---- 2. Validate every half-edge; build the logical projection --------
    std::map<uint64_t, double> logical;  // pair_key → min length
    for (uint32_t u = 0; u < n; ++u) {
        for (const auto& e : graph.neighbors(u)) {
            if (e.target >= n || !std::isfinite(e.length) || e.length < 0.0f ||
                !std::isfinite(e.conductivity)) {
                return fail(PathStatus::InvalidInput,
                            "edge " + std::to_string(u) + "->" +
                                std::to_string(e.target) +
                                " has an invalid length or conductivity");
            }
            if (e.target == u) continue;
            const uint64_t key = pair_key(u, e.target);
            const double len = static_cast<double>(e.length);
            auto it = logical.find(key);
            if (it == logical.end() || len < it->second) logical[key] = len;
        }
    }

    // ---- 3. Contract zero-length components ---------------------------------
    Dsu dsu(n);
    std::unordered_map<uint32_t, std::vector<uint32_t>> zadj;
    for (const auto& [key, len] : logical) {
        if (len != 0.0) continue;
        const auto a = static_cast<uint32_t>(key >> 32);
        const auto b = static_cast<uint32_t>(key & 0xffffffffu);
        dsu.unite(a, b);
        zadj[a].push_back(b);
        zadj[b].push_back(a);
    }
    for (auto& [v, list] : zadj) std::sort(list.begin(), list.end());

    const uint32_t sink_rep = dsu.find(sink);
    for (uint32_t s : sources) {
        if (dsu.find(s) != sink_rep) continue;
        // Zero-cost reachability: return the witness, no solve.
        r.status = PathStatus::Found;
        r.detail = "zero-length route (no flow solve needed)";
        r.primary_path = zero_witness(zadj, s, sink);
        r.hops = static_cast<uint32_t>(r.primary_path.size() - 1);
        return r;
    }

    // ---- 4. Reachable contracted component from the sink --------------------
    std::unordered_map<uint32_t, std::vector<std::pair<uint32_t, uint64_t>>> cadj;
    for (const auto& [key, len] : logical) {
        if (len == 0.0) continue;
        const uint32_t ra = dsu.find(static_cast<uint32_t>(key >> 32));
        const uint32_t rb = dsu.find(static_cast<uint32_t>(key & 0xffffffffu));
        if (ra == rb) continue;
        cadj[ra].push_back({rb, key});
        cadj[rb].push_back({ra, key});
    }
    std::unordered_map<uint32_t, uint32_t> dense;  // rep → dense index
    std::vector<uint32_t> order{sink_rep};
    dense[sink_rep] = 0;
    for (std::size_t h = 0; h < order.size(); ++h) {
        auto it = cadj.find(order[h]);
        if (it == cadj.end()) continue;
        auto nbrs = it->second;
        std::sort(nbrs.begin(), nbrs.end());
        for (const auto& [rep, key] : nbrs) {
            (void)key;
            if (dense.emplace(rep, static_cast<uint32_t>(order.size())).second) {
                order.push_back(rep);
            }
        }
    }
    std::vector<uint32_t> active;
    std::string excluded;
    for (uint32_t s : sources) {
        if (dense.count(dsu.find(s))) {
            active.push_back(s);
        } else {
            excluded += (excluded.empty() ? "" : ", ") + std::to_string(s);
        }
    }
    if (active.empty()) {
        r.status = PathStatus::NoPath;
        r.detail = "sink " + std::to_string(sink) + " is unreachable from source " +
                   excluded + " (complete search)";
        return r;
    }

    Component comp;
    comp.k = static_cast<uint32_t>(order.size());
    comp.t = 0;
    std::unordered_map<uint64_t, std::size_t> edge_of_key;
    for (const auto& [key, len] : logical) {
        if (len == 0.0) continue;
        const auto a = static_cast<uint32_t>(key >> 32);
        const auto b = static_cast<uint32_t>(key & 0xffffffffu);
        const uint32_t ra = dsu.find(a), rb = dsu.find(b);
        if (ra == rb) continue;
        auto ia = dense.find(ra);
        if (ia == dense.end()) continue;
        edge_of_key[key] = comp.edges.size();
        comp.edges.push_back({ia->second, dense.at(rb), len, len, a, b});
    }

    // Dimensionless lengths: scale by the median; refuse extreme ranges.
    {
        std::vector<double> lens;
        lens.reserve(comp.edges.size());
        for (const auto& e : comp.edges) lens.push_back(e.raw_len);
        std::sort(lens.begin(), lens.end());
        const double ref = lens[lens.size() / 2];
        if (lens.back() / lens.front() > cfg.max_length_range) {
            return fail(PathStatus::NumericalFailure,
                        "edge length dynamic range exceeds " +
                            std::to_string(cfg.max_length_range));
        }
        for (auto& e : comp.edges) e.len = e.raw_len / ref;
    }

    // Demand: +1 split over active sources, −1 at the sink.
    std::vector<double> b(comp.k, 0.0);
    for (uint32_t s : active) {
        b[dense.at(dsu.find(s))] += 1.0 / static_cast<double>(active.size());
    }
    b[comp.t] = -1.0;

    // ---- 5. Outer updates -------------------------------------------------------
    const std::size_t m = comp.edges.size();
    std::vector<double> d(m, std::clamp(1.0, cfg.d_min, cfg.d_max));
    std::vector<double> g(m), p, q(m);
    const uint32_t budget = cfg.cg_max_iterations != 0
                                ? cfg.cg_max_iterations
                                : 20u * comp.k + 1000u;

    auto solve_field = [&]() -> bool {
        for (std::size_t e = 0; e < m; ++e) g[e] = d[e] / comp.edges[e].len;
        if (!solve_pressures(comp, g, b, budget, p)) {
            r.detail = "pressure solve did not converge within " +
                       std::to_string(budget) + " iterations";
            return false;
        }
        std::vector<double> res(comp.k, 0.0);
        for (std::size_t e = 0; e < m; ++e) {
            const auto& ed = comp.edges[e];
            q[e] = g[e] * (p[ed.i] - p[ed.j]);
            if (!std::isfinite(q[e])) {
                r.detail = "non-finite flow";
                return false;
            }
            res[ed.i] += q[e];
            res[ed.j] -= q[e];
        }
        double worst = 0.0;
        for (uint32_t v = 0; v < comp.k; ++v)
            worst = std::max(worst, std::fabs(res[v] - b[v]));
        r.conservation_error = worst;  // ‖b‖∞ == 1
        if (!(worst <= cfg.conservation_tol)) {
            r.detail = "flow conservation residual " + std::to_string(worst) +
                       " exceeds tolerance";
            return false;
        }
        return true;
    };

    // ARC-03: checked after each linear solve; a stop publishes nothing.
    core::OpMeter meter(cfg.control);
    auto stopped = [&]() {
        r.stop_reason = meter.reason();
        return fail(PathStatus::Stopped,
                    std::string{"stopped ("} + core::stop_reason_name(meter.reason()) +
                        ") after " + std::to_string(r.iterations_done) +
                        " updates; no route or field published");
    };

    uint32_t stable = 0;
    for (uint32_t it = 0; it < cfg.iterations; ++it) {
        if (meter.check_now()) return stopped();
        if (!solve_field()) return fail(PathStatus::NumericalFailure, r.detail);
        double change = 0.0, dmax = 0.0;
        for (std::size_t e = 0; e < m; ++e) {
            const double raw = (1.0 - cfg.eta) * d[e] + cfg.eta * std::fabs(q[e]);
            const double next = std::clamp(raw, cfg.d_min, cfg.d_max);
            if (next != raw) ++r.clipped;
            change = std::max(change, std::fabs(next - d[e]));
            dmax = std::max(dmax, d[e]);
            d[e] = next;
        }
        r.iterations_done = it + 1;
        stable = change / std::max(1.0, dmax) <= cfg.change_tol ? stable + 1 : 0;
        if (stable >= cfg.stable_updates) {
            r.converged = true;
            break;
        }
    }
    if (!r.converged) {
        return fail(PathStatus::NotConverged,
                    "field did not converge within " +
                        std::to_string(cfg.iterations) +
                        " updates; near-equal routes converge slowly — raise "
                        "iterations= (e.g. " + std::to_string(cfg.iterations * 2) +
                        ") or eta=");
    }
    if (!solve_field()) return fail(PathStatus::NumericalFailure, r.detail);

    // ---- 6. Extract the route along the flow orientation -------------------
    struct Arc { uint32_t to; std::size_t edge; double cost; };
    std::vector<std::vector<Arc>> fwd(comp.k);
    for (std::size_t e = 0; e < m; ++e) {
        const auto& ed = comp.edges[e];
        const double cost = ed.len / std::max(std::fabs(q[e]), kFlowFloor);
        if (q[e] > 0.0) fwd[ed.i].push_back({ed.j, e, cost});
        else if (q[e] < 0.0) fwd[ed.j].push_back({ed.i, e, cost});
    }
    auto dijkstra = [&](uint32_t from, std::vector<std::size_t>& via) -> double {
        const double inf = std::numeric_limits<double>::infinity();
        std::vector<double> dist(comp.k, inf);
        std::vector<std::size_t> pred(comp.k, SIZE_MAX);
        using Item = std::pair<double, uint32_t>;
        std::priority_queue<Item, std::vector<Item>, std::greater<>> pq;
        dist[from] = 0.0;
        pq.push({0.0, from});
        while (!pq.empty()) {
            auto [du, u] = pq.top();
            pq.pop();
            if (du > dist[u]) continue;
            if (u == comp.t) break;
            for (const auto& a : fwd[u]) {
                const double nd = du + a.cost;
                if (nd < dist[a.to]) {
                    dist[a.to] = nd;
                    pred[a.to] = a.edge;
                    pq.push({nd, a.to});
                }
            }
        }
        via.clear();
        if (dist[comp.t] == inf) return inf;
        for (uint32_t v = comp.t; v != from;) {
            const std::size_t e = pred[v];
            via.push_back(e);
            const auto& ed = comp.edges[e];
            v = ed.i == v ? ed.j : ed.i;
        }
        std::reverse(via.begin(), via.end());
        return dist[comp.t];
    };
    uint32_t best_source = kNone;
    std::vector<std::size_t> best_via;
    double best_cost = std::numeric_limits<double>::infinity();
    for (uint32_t s : active) {
        std::vector<std::size_t> via;
        const double cost = dijkstra(dense.at(dsu.find(s)), via);
        if (cost < best_cost) {
            best_cost = cost;
            best_source = s;
            best_via = std::move(via);
        }
    }
    if (best_source == kNone) {
        return fail(PathStatus::RouteDisconnected,
                    "the converged flow field has no forward route to the sink");
    }

    // ---- 7. Expand contracted components and verify the route -------------
    std::vector<uint32_t> path{best_source};
    uint32_t cur = best_source;
    float bottleneck = std::numeric_limits<float>::infinity();
    auto append = [&path](const std::vector<uint32_t>& w) {
        path.insert(path.end(), w.begin() + 1, w.end());
    };
    for (std::size_t e : best_via) {
        const auto& ed = comp.edges[e];
        uint32_t u = ed.a, v = ed.b;
        if (dsu.find(u) != dsu.find(cur)) std::swap(u, v);
        const auto w = zero_witness(zadj, cur, u);
        if (w.empty()) {
            return fail(PathStatus::NumericalFailure,
                        "route expansion failed inside a zero-length component");
        }
        append(w);
        path.push_back(v);
        cur = v;
        bottleneck = std::min(bottleneck, static_cast<float>(d[e]));
    }
    const auto tail = zero_witness(zadj, cur, sink);
    if (tail.empty()) {
        return fail(PathStatus::NumericalFailure,
                    "route expansion failed at the sink's component");
    }
    append(tail);
    double length = 0.0;
    for (std::size_t i = 0; i + 1 < path.size(); ++i) {
        auto it = logical.find(pair_key(path[i], path[i + 1]));
        if (it == logical.end()) {
            return fail(PathStatus::NumericalFailure,
                        "route verification failed at " + std::to_string(path[i]) +
                            "-" + std::to_string(path[i + 1]));
        }
        length += it->second;
    }

    // ---- 8. Publish the field (the graph is untouched) -----------------------
    r.status = PathStatus::Found;
    if (!excluded.empty()) r.detail = "sources excluded (unreachable): " + excluded;
    r.primary_path = std::move(path);
    r.hops = static_cast<uint32_t>(r.primary_path.size() - 1);
    r.path_length = length;
    r.has_bottleneck = !best_via.empty();
    r.path_conductivity = r.has_bottleneck ? bottleneck : 0.0f;
    r.pressures.assign(n, 0.0f);
    for (uint32_t v = 0; v < n; ++v) {
        auto it = dense.find(dsu.find(v));
        if (it != dense.end()) r.pressures[v] = static_cast<float>(p[it->second]);
    }
    r.edge_conductivity.resize(n);
    for (uint32_t u = 0; u < n; ++u) {
        const auto nbrs = graph.neighbors(u);
        auto& out = r.edge_conductivity[u];
        out.reserve(nbrs.size());
        for (const auto& e : nbrs) {
            float value = e.conductivity;
            if (e.target != u) {
                auto it = edge_of_key.find(pair_key(u, e.target));
                if (it != edge_of_key.end()) value = static_cast<float>(d[it->second]);
            }
            out.push_back(value);
            if (value > cfg.conductivity_threshold) ++r.alive_edges;
        }
    }
    return r;
}

} // namespace apeiron::systems
