// src/systems/GraphComparison.cpp
// ============================================================================
// Apeiron — derived graph against an exact reconstruction. See
// GraphComparison.hpp.
// ============================================================================

#include "apeiron/systems/GraphComparison.hpp"

#include "apeiron/systems/CannistraciHebb.hpp"
#include "apeiron/systems/Louvain.hpp"
#include "apeiron/util/Json.hpp"

#include <algorithm>
#include <cmath>
#include <map>
#include <set>
#include <unordered_map>

namespace apeiron::systems {

namespace {

/// Entropy (nats) of a labeling given its label counts.
double entropy(const std::map<uint32_t, std::size_t>& counts, double n)
{
    double h = 0.0;
    for (const auto& [label, c] : counts) {
        const double p = static_cast<double>(c) / n;
        h -= p * std::log(p);
    }
    return h;
}

std::set<std::pair<EntityId, EntityId>> candidate_pairs(const core::Graph& g,
                                                        const CannistraciHebbResult& r)
{
    std::set<std::pair<EntityId, EntityId>> out;
    for (const auto& link : r.proposals) {
        EntityId a = g.node_entity(link.source);
        EntityId b = g.node_entity(link.target);
        if (a == kInvalidEntity) a = link.source;
        if (b == kInvalidEntity) b = link.target;
        if (b < a) std::swap(a, b);
        out.emplace(a, b);
    }
    return out;
}

} // namespace

double normalized_mutual_information(const std::vector<uint32_t>& a,
                                     const std::vector<uint32_t>& b)
{
    const std::size_t n = std::min(a.size(), b.size());
    if (n == 0) return 1.0;
    std::map<uint32_t, std::size_t> ca, cb;
    std::map<std::pair<uint32_t, uint32_t>, std::size_t> joint;
    for (std::size_t i = 0; i < n; ++i) {
        ++ca[a[i]];
        ++cb[b[i]];
        ++joint[{a[i], b[i]}];
    }
    const double dn = static_cast<double>(n);
    const double ha = entropy(ca, dn);
    const double hb = entropy(cb, dn);
    if (ha + hb == 0.0) return 1.0;  // both labelings are one community
    double mi = 0.0;
    for (const auto& [pair, c] : joint) {
        const double pxy = static_cast<double>(c) / dn;
        const double px = static_cast<double>(ca[pair.first]) / dn;
        const double py = static_cast<double>(cb[pair.second]) / dn;
        mi += pxy * std::log(pxy / (px * py));
    }
    return std::clamp(2.0 * mi / (ha + hb), 0.0, 1.0);
}

GraphComparison compare_with_exact(const core::Graph& derived, const core::HNSWIndex& index,
                                   std::size_t graph_k, std::size_t top_n, uint64_t seed,
                                   std::size_t max_rows)
{
    GraphComparison c;
    c.graph_k = graph_k;
    c.top_n = top_n;
    c.seed = seed;
    c.max_rows = max_rows;
    c.bridge_method = kLegacyCnAlgorithmId;
    const uint32_t n = derived.num_nodes();

    const auto entity_of = [&derived](uint32_t node) -> EntityId {
        const EntityId e = derived.node_entity(node);
        return e == kInvalidEntity ? static_cast<EntityId>(node) : e;
    };
    std::unordered_map<EntityId, uint32_t> node_of;
    for (uint32_t u = 0; u < n; ++u) {
        node_of.emplace(entity_of(u), u);
        if (index.vector_of(entity_of(u)) != nullptr) ++c.rows;
    }
    if (max_rows == 0) {
        c.unavailable = "disabled (the row cap is 0)";
        return c;
    }
    if (c.rows > max_rows) {
        c.unavailable = std::to_string(c.rows) + " rows exceed the exact-comparison cap of " +
                        std::to_string(max_rows) + " (exact search costs O(n^2 d))";
        return c;
    }
    if (c.rows < 2 || graph_k < 2) {
        c.unavailable = c.rows < 2 ? "fewer than two rows with vectors"
                                   : "graph k below 2 (the node itself is one of k)";
        return c;
    }

    // The derived graph's geometric relations, visible or suppressed, on the
    // same node numbering.
    core::Graph geo(n);
    core::Graph exact(n);
    for (uint32_t u = 0; u < n; ++u) {
        geo.set_entity_map(u, entity_of(u));
        exact.set_entity_map(u, entity_of(u));
    }
    derived.for_each_edge([&](uint32_t u, const core::HalfEdge& e) {
        const auto take = [&](const core::HalfEdge& h) {
            if (h.type == core::EdgeType::HNSW && h.target != u) {
                geo.add_directed_edge(u, h.target, h.weight, h.length, core::EdgeType::HNSW);
            }
        };
        take(e);
        for (const auto& h : derived.suppressed(u, e.target)) take(h);
    });

    // The exact reconstruction: ingestion's rule over exact search.
    for (uint32_t u = 0; u < n; ++u) {
        const float* vec = index.vector_of(entity_of(u));
        if (vec == nullptr) continue;
        for (const auto& hit : index.exact_search(vec, graph_k)) {
            const auto it = node_of.find(hit.entity_id);
            if (it == node_of.end() || it->second == u) continue;
            const float len = index.analysis_length(vec, hit.entity_id, hit.distance);
            exact.add_edge(u, it->second, 1.0f / (1.0f + len), len, core::EdgeType::HNSW);
        }
    }
    c.derived_arcs = geo.num_edges();
    c.exact_arcs = exact.num_edges();

    // Communities.
    LouvainConfig lc;
    lc.seed = seed;
    const auto dl = louvain(geo, lc);
    const auto el = louvain(exact, lc);
    c.derived_communities = dl.num_communities;
    c.exact_communities = el.num_communities;
    c.derived_modularity = dl.modularity;
    c.exact_modularity = el.modularity;
    c.nmi = normalized_mutual_information(dl.community_ids, el.community_ids);

    // Bridge candidates.
    CannistraciHebbConfig hc;
    hc.max_proposals = static_cast<uint32_t>(top_n);
    hc.threads = 1;
    const CannistraciHebbSystem ch(hc);
    const auto dp = candidate_pairs(geo, ch.predict(geo));
    const auto ep = candidate_pairs(exact, ch.predict(exact));
    c.derived_candidates = dp.size();
    c.exact_candidates = ep.size();
    for (const auto& p : dp) {
        if (ep.count(p) != 0) {
            ++c.candidate_overlap;
        } else if (c.derived_only.size() < 5) {
            c.derived_only.push_back(p);
        }
    }
    const std::size_t uni = dp.size() + ep.size() - c.candidate_overlap;
    if (uni > 0) {
        c.candidate_jaccard = static_cast<double>(c.candidate_overlap) / static_cast<double>(uni);
    }
    return c;
}

std::string graph_comparison_json(const GraphComparison& c)
{
    util::JsonWriter w;
    w.begin_object();
    w.key("rows");     w.value(static_cast<uint64_t>(c.rows));
    w.key("graph_k");  w.value(static_cast<uint64_t>(c.graph_k));
    w.key("max_rows"); w.value(static_cast<uint64_t>(c.max_rows));
    w.key("seed");     w.value(c.seed);
    if (!c.unavailable.empty()) {
        w.key("unavailable"); w.value(c.unavailable);
        w.end_object();
        return w.take();
    }
    w.key("derived_arcs"); w.value(c.derived_arcs);
    w.key("exact_arcs");   w.value(c.exact_arcs);
    w.key("communities");
    w.begin_object();
    w.key("derived");            w.value(c.derived_communities);
    w.key("exact");              w.value(c.exact_communities);
    w.key("derived_modularity"); w.value(c.derived_modularity);
    w.key("exact_modularity");   w.value(c.exact_modularity);
    w.key("nmi");                w.value(c.nmi);
    w.end_object();
    w.key("bridge_candidates");
    w.begin_object();
    w.key("method");   w.value(c.bridge_method);
    w.key("top_n");    w.value(static_cast<uint64_t>(c.top_n));
    w.key("derived");  w.value(static_cast<uint64_t>(c.derived_candidates));
    w.key("exact");    w.value(static_cast<uint64_t>(c.exact_candidates));
    w.key("overlap");  w.value(static_cast<uint64_t>(c.candidate_overlap));
    w.key("jaccard");
    if (c.candidate_jaccard) w.value(*c.candidate_jaccard); else w.null_value();
    w.key("derived_only");
    w.begin_array();
    for (const auto& [a, b] : c.derived_only) {
        w.begin_array();
        w.value(static_cast<uint64_t>(a));
        w.value(static_cast<uint64_t>(b));
        w.end_array();
    }
    w.end_array();
    w.end_object();
    w.end_object();
    return w.take();
}

} // namespace apeiron::systems
