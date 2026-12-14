// src/core/GraphQuality.cpp
// ============================================================================
// Apeiron — graph quality as an output. See GraphQuality.hpp.
// ============================================================================

#include "apeiron/core/GraphQuality.hpp"

#include "apeiron/util/Json.hpp"

#include <algorithm>
#include <numeric>
#include <random>
#include <unordered_map>
#include <unordered_set>

namespace apeiron::core {

namespace {

/// Nearest-rank quantiles of `v` (sorted here); `v` must not be empty.
Quantiles quantiles(std::vector<double> v)
{
    std::sort(v.begin(), v.end());
    const auto at = [&v](double q) {
        const auto rank = static_cast<std::size_t>(q * static_cast<double>(v.size()) + 0.999999);
        return v[std::min(v.size() - 1, rank == 0 ? 0 : rank - 1)];
    };
    return Quantiles{.min = v.front(), .p50 = at(0.50), .p90 = at(0.90), .p99 = at(0.99),
                     .max = v.back()};
}

const char* metric_name(simd::Metric m)
{
    switch (m) {
        case simd::Metric::L2:     return "l2";
        case simd::Metric::Cosine: return "cosine";
        case simd::Metric::IP:     return "ip";
    }
    return "unknown";
}

/// Nodes ordered by descending score, ties by node id; the top decile
/// (at least one node when any qualify).
std::vector<uint32_t> top_decile(const std::vector<uint32_t>& nodes,
                                 const std::vector<double>& score)
{
    std::vector<uint32_t> order = nodes;
    std::sort(order.begin(), order.end(), [&score](uint32_t a, uint32_t b) {
        if (score[a] != score[b]) return score[a] > score[b];
        return a < b;
    });
    const std::size_t take = std::max<std::size_t>(1, (order.size() + 9) / 10);
    if (order.size() > take) order.resize(take);
    return order;
}

} // namespace

GraphQualityReport graph_quality(const Graph& g, const HNSWIndex& index, std::size_t k,
                                 std::size_t per_stratum, uint64_t seed)
{
    GraphQualityReport r;
    r.nodes = g.num_nodes();
    r.arcs = g.num_edges();
    r.suppressed = g.num_suppressed();
    r.k = k;
    r.per_stratum = per_stratum;
    r.seed = seed;
    r.metric = metric_name(index.metric());
    r.family_resampling = "unavailable: the arena stores no document-family ids";
    const uint32_t n = r.nodes;

    // ---- Structure -------------------------------------------------------
    std::vector<double> lengths;
    g.for_each_edge([&](uint32_t src, const HalfEdge& e) {
        bool reverse = false;
        if (src != e.target) {
            for (const auto& b : g.neighbors(e.target)) {
                if (b.target == src) { reverse = true; break; }
            }
        }
        // A symmetric pair counts once (from its lower endpoint).
        if (!reverse || src <= e.target) {
            ++r.logical_edges;
            lengths.push_back(static_cast<double>(e.length));
        }
    });
    if (n < 2) {
        r.density_note = "fewer than two vertices";
    } else {
        r.density = 2.0 * static_cast<double>(r.logical_edges) /
                    (static_cast<double>(n) * static_cast<double>(n - 1));
    }
    if (!lengths.empty()) r.length = quantiles(lengths);

    // Components over the visible view, arcs taken as undirected.
    std::vector<std::vector<uint32_t>> undirected(n);
    g.for_each_edge([&](uint32_t src, const HalfEdge& e) {
        if (src == e.target) return;
        undirected[src].push_back(e.target);
        undirected[e.target].push_back(src);
    });
    std::vector<uint32_t> comp(n, UINT32_MAX);
    std::vector<uint32_t> stack;
    uint32_t isolates = 0;
    for (uint32_t s = 0; s < n; ++s) {
        if (g.degree(s) == 0 && undirected[s].empty()) ++isolates;
        if (comp[s] != UINT32_MAX) continue;
        const uint32_t id = r.components++;
        uint32_t size = 0;
        stack.assign(1, s);
        comp[s] = id;
        while (!stack.empty()) {
            const uint32_t u = stack.back();
            stack.pop_back();
            ++size;
            for (const uint32_t v : undirected[u]) {
                if (comp[v] == UINT32_MAX) {
                    comp[v] = id;
                    stack.push_back(v);
                }
            }
        }
        r.largest_component = std::max(r.largest_component, size);
    }
    if (n > 0) {
        r.isolate_fraction = static_cast<double>(isolates) / static_cast<double>(n);
        std::vector<double> degrees(n);
        for (uint32_t u = 0; u < n; ++u) degrees[u] = g.degree(u);
        r.degree = quantiles(degrees);
        std::vector<double> desc = degrees;
        std::sort(desc.begin(), desc.end(), std::greater<>());
        const std::size_t top = std::max<std::size_t>(1, (n + 99) / 100);
        const double held = std::accumulate(desc.begin(), desc.begin() + static_cast<long>(top), 0.0);
        r.top_percent_arc_share = r.arcs == 0 ? 0.0 : held / static_cast<double>(r.arcs);
    }

    // ---- Row quality (GRA-03) --------------------------------------------
    const auto entity_of = [&g](uint32_t node) -> EntityId {
        const EntityId e = g.node_entity(node);
        return e == kInvalidEntity ? static_cast<EntityId>(node) : e;
    };
    std::unordered_map<EntityId, uint32_t> node_of;
    std::vector<uint32_t> rows;  // nodes with a vector
    for (uint32_t u = 0; u < n; ++u) {
        node_of.emplace(entity_of(u), u);
        if (index.vector_of(entity_of(u)) != nullptr) rows.push_back(u);
    }
    // A row: the node's geometric relations, visible or suppressed.
    const auto row_of = [&g](uint32_t u) {
        std::unordered_set<uint32_t> out;
        for (const auto& e : g.neighbors(u)) {
            if (e.type == EdgeType::HNSW && e.target != u) out.insert(e.target);
            for (const auto& h : g.suppressed(u, e.target)) {
                if (h.type == EdgeType::HNSW && h.target != u) out.insert(h.target);
            }
        }
        return out;
    };
    std::vector<double> degree_score(n, 0.0), scale_score(n, 0.0), recency_score(n, 0.0);
    for (const uint32_t u : rows) {
        degree_score[u] = g.degree(u);
        recency_score[u] = static_cast<double>(entity_of(u));
        double longest = 0.0;
        const auto consider = [&](const HalfEdge& e) {
            if (e.type == EdgeType::HNSW) longest = std::max(longest, static_cast<double>(e.length));
        };
        for (const auto& e : g.neighbors(u)) {
            consider(e);
            for (const auto& h : g.suppressed(u, e.target)) consider(h);
        }
        scale_score[u] = longest;
    }

    struct Stratum {
        const char* name;
        std::vector<uint32_t> population;
        std::string unavailable;
    };
    std::vector<Stratum> strata;
    strata.push_back({"random", rows, {}});
    strata.push_back({"high_degree", rows.empty() ? rows : top_decile(rows, degree_score), {}});
    strata.push_back({"low_density", rows.empty() ? rows : top_decile(rows, scale_score), {}});
    strata.push_back({"newly_ingested", rows.empty() ? rows : top_decile(rows, recency_score), {}});
    strata.push_back({"multilingual", {}, "the arena records no language per row"});

    std::unordered_map<uint32_t, std::pair<double, double>> measured;  // node -> (recall, jaccard)
    const auto measure = [&](uint32_t u) {
        if (auto hit = measured.find(u); hit != measured.end()) return hit->second;
        const float* vec = index.vector_of(entity_of(u));
        auto exact = index.exact_search(vec, k + 1);
        std::unordered_set<uint32_t> truth;
        for (const auto& x : exact) {
            if (x.entity_id == entity_of(u)) continue;
            if (auto it = node_of.find(x.entity_id); it != node_of.end()) truth.insert(it->second);
            if (truth.size() == k) break;
        }
        const auto row = row_of(u);
        std::size_t hit = 0;
        for (const uint32_t v : row) hit += truth.count(v);
        const double recall = truth.empty() ? 1.0
                                            : static_cast<double>(hit) / static_cast<double>(truth.size());
        const std::size_t uni = row.size() + truth.size() - hit;
        const double jaccard = uni == 0 ? 1.0 : static_cast<double>(hit) / static_cast<double>(uni);
        return measured.emplace(u, std::pair{recall, jaccard}).first->second;
    };

    for (std::size_t si = 0; si < strata.size(); ++si) {
        auto& s = strata[si];
        StratumQuality q{.name = s.name, .population = s.population.size(), .unavailable = {}};
        if (s.population.empty()) {
            q.unavailable = s.unavailable.empty() ? "no rows with vectors" : s.unavailable;
            r.strata.push_back(std::move(q));
            continue;
        }
        if (k == 0 || per_stratum == 0) {
            q.unavailable = "nothing sampled (k or the sample size is 0)";
            r.strata.push_back(std::move(q));
            continue;
        }
        std::vector<uint32_t> pick = s.population;
        std::sort(pick.begin(), pick.end());
        if (pick.size() > per_stratum) {
            std::mt19937_64 rng(seed + si);  // one stream per stratum
            std::shuffle(pick.begin(), pick.end(), rng);
            pick.resize(per_stratum);
            std::sort(pick.begin(), pick.end());
        }
        q.rows = pick.size();
        q.min_recall = 2.0;
        double recall_sum = 0.0, jaccard_sum = 0.0;
        for (const uint32_t u : pick) {
            const auto [recall, jaccard] = measure(u);
            recall_sum += recall;
            jaccard_sum += jaccard;
            if (recall < q.min_recall) {
                q.min_recall = recall;
                q.worst_node = u;
            }
        }
        q.mean_recall = recall_sum / static_cast<double>(q.rows);
        q.mean_jaccard = jaccard_sum / static_cast<double>(q.rows);
        r.strata.push_back(std::move(q));
    }
    return r;
}

std::string graph_quality_json(const GraphQualityReport& r)
{
    util::JsonWriter w;
    const auto quant = [&w](const Quantiles& q) {
        w.begin_object();
        w.key("min"); w.value(q.min);
        w.key("p50"); w.value(q.p50);
        w.key("p90"); w.value(q.p90);
        w.key("p99"); w.value(q.p99);
        w.key("max"); w.value(q.max);
        w.end_object();
    };
    w.begin_object();
    w.key("nodes");         w.value(r.nodes);
    w.key("arcs");          w.value(r.arcs);
    w.key("logical_edges"); w.value(r.logical_edges);
    w.key("suppressed");    w.value(r.suppressed);
    w.key("density");
    if (r.density) {
        w.value(*r.density);
    } else {
        w.null_value();
        w.key("density_note"); w.value(r.density_note);
    }
    w.key("components");        w.value(r.components);
    w.key("largest_component"); w.value(r.largest_component);
    w.key("isolate_fraction");  w.value(r.isolate_fraction);
    w.key("degree");            quant(r.degree);
    w.key("top_percent_arc_share"); w.value(r.top_percent_arc_share);
    w.key("length");
    if (r.length) quant(*r.length); else w.null_value();
    w.key("rows");
    w.begin_object();
    w.key("k");           w.value(static_cast<uint64_t>(r.k));
    w.key("per_stratum"); w.value(static_cast<uint64_t>(r.per_stratum));
    w.key("seed");        w.value(r.seed);
    w.key("metric");      w.value(r.metric);
    w.key("family_resampling"); w.value(r.family_resampling);
    w.key("strata");
    w.begin_array();
    for (const auto& s : r.strata) {
        w.begin_object();
        w.key("name");       w.value(s.name);
        w.key("population"); w.value(static_cast<uint64_t>(s.population));
        w.key("rows");       w.value(static_cast<uint64_t>(s.rows));
        if (s.rows == 0) {
            w.key("unavailable"); w.value(s.unavailable);
        } else {
            w.key("mean_recall");  w.value(s.mean_recall);
            w.key("min_recall");   w.value(s.min_recall);
            w.key("mean_jaccard"); w.value(s.mean_jaccard);
            w.key("worst_node");   w.value(s.worst_node);
        }
        w.end_object();
    }
    w.end_array();
    w.end_object();
    w.end_object();
    return w.take();
}

} // namespace apeiron::core
