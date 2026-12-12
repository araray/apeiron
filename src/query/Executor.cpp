// src/query/Executor.cpp
// ============================================================================
// Apeiron — CQL Executor Implementation
// ============================================================================

#include "apeiron/query/Executor.hpp"
#include "apeiron/query/Parser.hpp"
#include "apeiron/systems/CannistraciHebb.hpp"
#include "apeiron/systems/Mapper.hpp"
#include "apeiron/systems/PersistentHomology.hpp"
#include "apeiron/systems/PhysarumSolver.hpp"
#include "apeiron/systems/SheafConsistency.hpp"

#include <algorithm>
#include <iomanip>
#include <sstream>

namespace apeiron::query {

// ---- Internal helpers (file-local) ------------------------------------------

namespace {

std::optional<double> value_as_double(const Value& v) {
    if (auto* i = std::get_if<int64_t>(&v)) return static_cast<double>(*i);
    if (auto* d = std::get_if<double>(&v))   return *d;
    return std::nullopt;
}

std::optional<std::string> value_as_string(const Value& v) {
    if (auto* s = std::get_if<std::string>(&v)) return *s;
    return std::nullopt;
}

bool compare_double(double lhs, CompOp op, double rhs) {
    switch (op) {
        case CompOp::Eq:  return lhs == rhs;
        case CompOp::Neq: return lhs != rhs;
        case CompOp::Lt:  return lhs < rhs;
        case CompOp::Gt:  return lhs > rhs;
        case CompOp::Lte: return lhs <= rhs;
        case CompOp::Gte: return lhs >= rhs;
    }
    return false;
}

bool compare_string(const std::string& lhs, CompOp op, const std::string& rhs) {
    switch (op) {
        case CompOp::Eq:  return lhs == rhs;
        case CompOp::Neq: return lhs != rhs;
        case CompOp::Lt:  return lhs < rhs;
        case CompOp::Gt:  return lhs > rhs;
        case CompOp::Lte: return lhs <= rhs;
        case CompOp::Gte: return lhs >= rhs;
    }
    return false;
}

std::string edge_type_str(core::EdgeType type) {
    switch (type) {
        case core::EdgeType::Original:     return "Original";
        case core::EdgeType::HNSW:         return "HNSW";
        case core::EdgeType::Hallucinated: return "Hallucinated";
        case core::EdgeType::Physarum:     return "Physarum";
    }
    return "Unknown";
}

bool eval_func_pred(
    const FunctionPred& pred, uint32_t node_id, const core::Graph& g) {

    if (pred.name == "connected_to") {
        if (pred.args.empty()) return false;
        auto target = value_as_double(pred.args[0]);
        if (!target) return false;
        return g.has_edge(node_id, static_cast<uint32_t>(*target));
    }
    if (pred.name == "has_type") {
        if (pred.args.empty()) return false;
        auto type_name = value_as_string(pred.args[0]);
        if (!type_name) return false;
        for (auto& e : g.neighbors(node_id)) {
            if (edge_type_str(e.type) == *type_name) return true;
        }
        return false;
    }
    if (pred.name == "isolated") {
        return g.degree(node_id) == 0;
    }
    if (pred.name == "hub") {
        double avg_deg = 0.0;
        uint32_t n = g.num_nodes();
        if (n == 0) return false;
        for (uint32_t i = 0; i < n; ++i)
            avg_deg += static_cast<double>(g.degree(i));
        avg_deg /= static_cast<double>(n);
        return static_cast<double>(g.degree(node_id)) > avg_deg;
    }
    return false;
}

} // anonymous namespace

// ---- QueryResult::format ----------------------------------------------------

std::string QueryResult::format() const {
    if (!success) return "Error: " + message;

    std::ostringstream oss;
    std::visit([&](auto& d) {
        using T = std::decay_t<decltype(d)>;

        if constexpr (std::is_same_v<T, std::monostate>) {
            oss << message;
        } else if constexpr (std::is_same_v<T, std::vector<NodeRow>>) {
            oss << message << "\n";
            if (d.empty()) { oss << "  (no matching nodes)"; return; }
            bool has_text = std::any_of(
                d.begin(), d.end(),
                [](const NodeRow& row) { return !row.text_snippet.empty(); });
            oss << "  " << std::left
                << std::setw(8) << "NODE" << std::setw(8) << "DEGREE"
                << std::setw(10) << "COMMUNITY"
                << (has_text ? "  TEXT" : "") << "\n";
            auto shown = std::min(d.size(), std::size_t{50});
            for (std::size_t i = 0; i < shown; ++i) {
                oss << "  " << std::left << std::setw(8) << d[i].node_id
                    << std::setw(8) << d[i].degree
                    << std::setw(10) << d[i].community;
                if (has_text && !d[i].text_snippet.empty())
                    oss << "  " << d[i].text_snippet;
                oss << "\n";
            }
            if (d.size() > shown)
                oss << "  ... and " << (d.size() - shown) << " more\n";
        } else if constexpr (std::is_same_v<T, std::vector<EdgeRow>>) {
            oss << message << "\n";
            if (d.empty()) { oss << "  (no matching edges)"; return; }
            oss << "  " << std::left
                << std::setw(8) << "SRC" << std::setw(8) << "DST"
                << std::setw(10) << "WEIGHT" << std::setw(12) << "TYPE" << "\n";
            auto shown = std::min(d.size(), std::size_t{50});
            for (std::size_t i = 0; i < shown; ++i)
                oss << "  " << std::left << std::setw(8) << d[i].source
                    << std::setw(8) << d[i].target
                    << std::setw(10) << std::fixed << std::setprecision(3) << d[i].weight
                    << std::setw(12) << edge_type_str(static_cast<core::EdgeType>(d[i].type))
                    << "\n";
            if (d.size() > shown)
                oss << "  ... and " << (d.size() - shown) << " more\n";
        } else if constexpr (std::is_same_v<T, std::vector<ClusterRow>>) {
            oss << message << "\n";
            if (d.empty()) { oss << "  (no clusters)"; return; }
            for (auto& c : d)
                oss << "  Cluster " << c.cluster_id << ": " << c.member_count
                    << " members (center=" << std::fixed << std::setprecision(3)
                    << c.center_value << ")\n";
        } else if constexpr (std::is_same_v<T, PathResult>) {
            oss << message << "\n";
            if (d.path.empty()) { oss << "  No path found."; return; }
            oss << "  Path (" << d.path.size() << " hops): ";
            for (std::size_t i = 0; i < d.path.size(); ++i) {
                if (i > 0) oss << " -> ";
                oss << d.path[i];
            }
            oss << "\n  Conductivity: " << std::fixed << std::setprecision(4)
                << d.total_conductivity << "  |  Alive edges: " << d.alive_edges
                << "  |  Iterations: " << d.iterations;
        } else if constexpr (std::is_same_v<T, PredictionResult>) {
            oss << message << "\n  Candidates evaluated: " << d.candidates_evaluated
                << "  |  Links inserted: " << d.links_inserted << "\n";
            if (!d.proposals.empty()) {
                oss << "  Top proposals:\n";
                auto shown = std::min(d.proposals.size(), std::size_t{20});
                for (std::size_t i = 0; i < shown; ++i)
                    oss << "    " << d.proposals[i].source << " -- "
                        << d.proposals[i].target << "  score="
                        << std::fixed << std::setprecision(4)
                        << d.proposals[i].score << "\n";
                if (d.proposals.size() > shown)
                    oss << "    ... and " << (d.proposals.size() - shown) << " more\n";
            }
        } else if constexpr (std::is_same_v<T, HomologyResult>) {
            oss << message << "\n" << d.barcode_text;
        } else if constexpr (std::is_same_v<T, ConsistencyQueryResult>) {
            oss << message << "\n" << d.report_text;
        }
    }, data);
    return oss.str();
}

// ---- Executor ---------------------------------------------------------------

Executor::Executor(ExecutorContext ctx) : ctx_(std::move(ctx)) {}

QueryResult Executor::run(std::string_view query) {
    auto result = parse(query);
    if (!result) return QueryResult{.success = false, .message = result.error().format(), .data = {}};
    return execute(*result);
}

QueryResult Executor::execute(const Statement& stmt) {
    return std::visit([this](auto& s) -> QueryResult {
        using T = std::decay_t<decltype(s)>;
        if constexpr (std::is_same_v<T, SelectStmt>)   return exec_select(s);
        if constexpr (std::is_same_v<T, PredictStmt>)  return exec_predict(s);
        if constexpr (std::is_same_v<T, PathfindStmt>) return exec_pathfind(s);
        if constexpr (std::is_same_v<T, NearestStmt>)  return exec_nearest(s);
        if constexpr (std::is_same_v<T, MapperStmt>)   return exec_mapper(s);
        if constexpr (std::is_same_v<T, SearchStmt>)   return exec_search(s);
        if constexpr (std::is_same_v<T, HomologyStmt>) return exec_homology(s);
        if constexpr (std::is_same_v<T, ConsistencyStmt>) return exec_consistency(s);
        if constexpr (std::is_same_v<T, CommunityStmt>) return exec_community(s);
        if constexpr (std::is_same_v<T, StatsStmt>)    return exec_stats(s);
        if constexpr (std::is_same_v<T, HelpStmt>)     return exec_help(s);
    }, stmt);
}

QueryResult Executor::exec_select(const SelectStmt& stmt) {
    if (!ctx_.graph) return QueryResult{.success = false, .message = "No graph loaded", .data = {}};
    auto& g = *ctx_.graph;

    if (stmt.source == SelectSource::Nodes || stmt.source == SelectSource::Graph) {
        std::vector<NodeRow> rows;
        for (uint32_t i = 0; i < g.num_nodes(); ++i) {
            if (stmt.where && !eval_condition(*stmt.where, i)) continue;
            rows.push_back(NodeRow{
                .node_id = i, .degree = g.degree(i),
                .community = (ctx_.communities && i < ctx_.communities->size())
                             ? (*ctx_.communities)[i] : 0u, .text_snippet = {}});
        }
        return QueryResult{.success = true,
                           .message = std::to_string(rows.size()) + " node(s) matched",
                           .data = std::move(rows)};
    }
    if (stmt.source == SelectSource::Edges) {
        std::vector<EdgeRow> rows;
        g.for_each_edge([&](uint32_t src, const core::HalfEdge& e) {
            if (src > e.target) return;
            if (stmt.where && !eval_edge_condition(*stmt.where, src, e)) return;
            rows.push_back(EdgeRow{.source = src, .target = e.target,
                                   .weight = e.weight, .conductivity = e.conductivity,
                                   .type = static_cast<uint8_t>(e.type)});
        });
        return QueryResult{.success = true,
                           .message = std::to_string(rows.size()) + " edge(s) matched",
                           .data = std::move(rows)};
    }
    if (stmt.source == SelectSource::Clusters) {
        const systems::MapperResult* mr = nullptr;
        if (ctx_.mapper_result_owned) {
            mr = ctx_.mapper_result_owned.get();
        } else if (ctx_.mapper_result) {
            mr = static_cast<const systems::MapperResult*>(ctx_.mapper_result);
        }
        if (!mr)
            return QueryResult{.success = false,
                               .message = "No Mapper result. Run MAPPER first.", .data = {}};
        std::vector<ClusterRow> rows;
        for (auto& rn : mr->nodes)
            rows.push_back(ClusterRow{.cluster_id = rn.id,
                                      .member_count = static_cast<uint32_t>(rn.members.size()),
                                      .center_value = rn.interval_center,
                                      .members = rn.members});
        return QueryResult{.success = true,
                           .message = std::to_string(rows.size()) + " cluster(s)",
                           .data = std::move(rows)};
    }
    return QueryResult{.success = false, .message = "Unsupported source", .data = {}};
}

// ---- get_arg template specializations ---------------------------------------
// (must appear before first use in exec_predict et al.)

template<> float Executor::get_arg(
    const std::vector<NamedArg>& args, const std::string& name, float dv) const {
    for (auto& a : args) {
        if (a.name != name) continue;
        if (auto* d = std::get_if<double>(&a.value)) return static_cast<float>(*d);
        if (auto* i = std::get_if<int64_t>(&a.value)) return static_cast<float>(*i);
    }
    return dv;
}

template<> double Executor::get_arg(
    const std::vector<NamedArg>& args, const std::string& name, double dv) const {
    for (auto& a : args) {
        if (a.name != name) continue;
        if (auto* d = std::get_if<double>(&a.value)) return *d;
        if (auto* i = std::get_if<int64_t>(&a.value)) return static_cast<double>(*i);
    }
    return dv;
}

template<> int64_t Executor::get_arg(
    const std::vector<NamedArg>& args, const std::string& name, int64_t dv) const {
    for (auto& a : args) {
        if (a.name != name) continue;
        if (auto* i = std::get_if<int64_t>(&a.value)) return *i;
        if (auto* d = std::get_if<double>(&a.value)) return static_cast<int64_t>(*d);
    }
    return dv;
}

template<> std::string Executor::get_arg(
    const std::vector<NamedArg>& args, const std::string& name, std::string dv) const {
    for (auto& a : args) {
        if (a.name != name) continue;
        if (auto* s = std::get_if<std::string>(&a.value)) return *s;
    }
    return dv;
}

// ---- Statement executors ----------------------------------------------------

QueryResult Executor::exec_predict(const PredictStmt& stmt) {
    if (!ctx_.graph) return QueryResult{.success = false, .message = "No graph loaded", .data = {}};
    systems::CannistraciHebbConfig cfg;
    cfg.threshold = get_arg(stmt.params, "threshold", 0.1f);  // spec §9.3
    cfg.max_proposals = static_cast<uint32_t>(
        get_arg(stmt.params, "max", static_cast<int64_t>(cfg.max_proposals)));
    systems::CannistraciHebbSystem ch(cfg);
    auto result = ch.predict_and_insert(*ctx_.graph);
    PredictionResult pr;
    pr.candidates_evaluated = result.candidates_evaluated;
    pr.links_inserted = result.links_inserted;
    for (auto& p : result.proposals)
        pr.proposals.push_back({p.source, p.target, p.ch_score});
    return QueryResult{.success = true,
                       .message = "CH link prediction (threshold=" +
                                  std::to_string(cfg.threshold) + ")",
                       .data = std::move(pr)};
}

QueryResult Executor::exec_pathfind(const PathfindStmt& stmt) {
    if (!ctx_.graph) return QueryResult{.success = false, .message = "No graph loaded", .data = {}};
    auto& g = *ctx_.graph;
    if (stmt.source >= g.num_nodes() || stmt.target >= g.num_nodes())
        return QueryResult{.success = false,
                           .message = "Node out of range (graph has " +
                                      std::to_string(g.num_nodes()) + " nodes)", .data = {}};
    // Context config is the base; CQL named args override when provided.
    systems::PhysarumConfig cfg = ctx_.physarum;
    cfg.iterations = static_cast<uint32_t>(
        get_arg(stmt.params, "iterations", static_cast<int64_t>(cfg.iterations)));
    cfg.decay_rate = static_cast<float>(
        get_arg(stmt.params, "decay", static_cast<double>(cfg.decay_rate)));
    systems::PhysarumSolver solver(cfg);
    auto result = solver.solve(g, stmt.source, stmt.target);
    return QueryResult{.success = true,
                       .message = "Physarum: " + std::to_string(stmt.source) +
                                  " -> " + std::to_string(stmt.target),
                       .data = PathResult{.path = std::move(result.primary_path),
                                          .total_conductivity = result.path_conductivity,
                                          .alive_edges = static_cast<uint32_t>(result.alive_edges),
                                          .iterations = result.iterations_done}};
}

QueryResult Executor::exec_nearest(const NearestStmt& stmt) {
    if (!ctx_.graph) return QueryResult{.success = false, .message = "No graph loaded", .data = {}};
    auto& g = *ctx_.graph;
    if (stmt.node_id >= g.num_nodes())
        return QueryResult{.success = false, .message = "Node out of range", .data = {}};

    if (ctx_.nn_search) {
        // T1B-11 CH→HNSW feedback loop: fetch a wider candidate set
        // (max(k, ef_search)) so graph rerank has room to promote
        // graph-linked candidates past pure-distance order, rerank, then
        // keep the top-k. With rerank disabled the fetch is exactly k,
        // so the pre-rerank behaviour is preserved bit for bit.
        const float w = ctx_.graph_rerank_weight;
        std::size_t fetch = static_cast<std::size_t>(stmt.k);
        if (w > 0.0f) {
            const std::size_t ef = ctx_.hnsw_index
                ? static_cast<std::size_t>(ctx_.hnsw_index->ef_search())
                : core::kRerankCandidateFloor;
            fetch = std::max<std::size_t>(fetch, ef);
        }
        auto results = ctx_.nn_search(stmt.node_id, static_cast<uint32_t>(fetch));

        // nn_search speaks graph node ids (executor boundary convention);
        // stage the candidates as SearchResult rows for the reranker.
        std::vector<core::SearchResult> cands;
        cands.reserve(results.size());
        for (auto& [nid, dist] : results)
            cands.push_back(core::SearchResult{
                .entity_id = static_cast<EntityId>(nid),
                .distance = dist});

        if (w > 0.0f) {
            const core::GraphReranker reranker(
                core::GraphRerankConfig{.weight = w});
            cands = reranker.rerank(stmt.node_id, std::move(cands), &g);
        }
        if (cands.size() > static_cast<std::size_t>(stmt.k))
            cands.resize(static_cast<std::size_t>(stmt.k));

        std::vector<NodeRow> rows;
        rows.reserve(cands.size());
        for (auto& r : cands) {
            const auto nid = static_cast<uint32_t>(r.entity_id);
            rows.push_back(NodeRow{.node_id = nid, .degree = g.degree(nid),
                                   .ch_score = r.distance, .text_snippet = {}});
        }
        return QueryResult{.success = true,
                           .message = std::to_string(rows.size()) + " nearest of " +
                                      std::to_string(stmt.node_id),
                           .data = std::move(rows)};
    }
    // Fallback: graph neighbors
    auto nbrs = g.neighbors(stmt.node_id);
    std::vector<NodeRow> rows;
    uint32_t count = 0;
    for (auto& e : nbrs) {
        if (count >= stmt.k) break;
        rows.push_back(NodeRow{.node_id = e.target, .degree = g.degree(e.target),
                               .community = (ctx_.communities && e.target < ctx_.communities->size())
                                            ? (*ctx_.communities)[e.target] : 0u, .text_snippet = {}});
        ++count;
    }
    return QueryResult{.success = true,
                       .message = std::to_string(rows.size()) + " neighbor(s) of " +
                                  std::to_string(stmt.node_id),
                       .data = std::move(rows)};
}

QueryResult Executor::exec_mapper(const MapperStmt& stmt) {
    if (!ctx_.graph) return QueryResult{.success = false, .message = "No graph loaded", .data = {}};
    systems::MapperConfig cfg;
    cfg.num_intervals = static_cast<uint32_t>(
        get_arg(stmt.params, "intervals", static_cast<int64_t>(cfg.num_intervals)));
    cfg.overlap = static_cast<float>(
        get_arg(stmt.params, "overlap", static_cast<double>(cfg.overlap)));
    cfg.dbscan.epsilon = static_cast<float>(
        get_arg(stmt.params, "eps", 0.5));  // spec §9.3
    cfg.dbscan.min_points = static_cast<uint32_t>(
        get_arg(stmt.params, "min_pts", int64_t{3}));  // spec §9.3

    auto& g = *ctx_.graph;
    systems::LensFunction lens;
    if (stmt.lens == "degree")              lens = systems::make_degree_lens(g);
    else if (stmt.lens == "eccentricity")   lens = systems::make_eccentricity_lens(g);
    else if (stmt.lens == "density")        lens = systems::make_density_lens(g);
    else if (stmt.lens == "component")      lens = systems::make_component_lens(g);
    else
        return QueryResult{.success = false,
                           .message = "Unknown lens '" + stmt.lens +
                                      "'. Valid lenses: degree, eccentricity, density, component", .data = {}};

    systems::Mapper mapper(cfg);
    auto owned = std::make_shared<systems::MapperResult>(
        mapper.compute(g, lens));
    ctx_.mapper_result_owned = owned;  // publish for SELECT * FROM clusters

    if (ctx_.arena && ctx_.node_entity) {
        systems::persist_mapper_clusters(*ctx_.arena, *owned, ctx_.node_entity);
    }

    std::vector<ClusterRow> rows;
    for (auto& rn : owned->nodes)
        rows.push_back(ClusterRow{.cluster_id = rn.id,
                                  .member_count = static_cast<uint32_t>(rn.members.size()),
                                  .center_value = rn.interval_center, .members = rn.members});
    return QueryResult{.success = true,
                       .message = "Mapper: " + std::to_string(owned->nodes.size()) + " Reeb nodes, " +
                                  std::to_string(owned->reeb_graph.num_edges() / 2) + " Reeb edges",
                       .data = std::move(rows)};
}

QueryResult Executor::exec_search(const SearchStmt& stmt) {
    // SEARCH requires: HNSW index + embedding callback
    if (!ctx_.hnsw_index) {
        return QueryResult{.success = false,
                           .message = "No HNSW index available. Load data first.", .data = {}};
    }
    if (!ctx_.embed_text || ctx_.embed_dim == 0) {
        return QueryResult{.success = false,
                           .message = "No embedding provider available.", .data = {}};
    }

    // Embed the query text
    std::vector<float> query_vec(ctx_.embed_dim);
    if (!ctx_.embed_text(stmt.query_text, query_vec)) {
        return QueryResult{.success = false,
                           .message = "Failed to embed query text.", .data = {}};
    }

    // Search the HNSW index
    auto results = ctx_.hnsw_index->search(
        query_vec.data(), static_cast<std::size_t>(stmt.k));

    // Convert to NodeRow results. HNSW results carry real entity ids;
    // translate them to graph node ids when the caller supplied a hook
    // (graph-only contexts fall back to the direct cast).
    std::vector<NodeRow> rows;
    rows.reserve(results.size());
    for (auto& r : results) {
        uint32_t nid;
        if (ctx_.entity_to_node) {
            nid = ctx_.entity_to_node(r.entity_id);
            if (nid == core::kInvalidNode) continue;  // entity has no node
        } else {
            nid = static_cast<uint32_t>(r.entity_id);
        }
        uint32_t deg = 0;
        uint32_t comm = 0;
        if (ctx_.graph && nid < ctx_.graph->num_nodes()) {
            deg = ctx_.graph->degree(nid);
        }
        if (ctx_.communities && nid < ctx_.communities->size()) {
            comm = (*ctx_.communities)[nid];
        }
        std::string snippet;
        if (ctx_.get_text) {
            snippet = ctx_.get_text(nid);
            if (ctx_.snippet_max_len >= 3 && snippet.size() > ctx_.snippet_max_len) {
                snippet.resize(ctx_.snippet_max_len - 3);
                snippet += "...";
            }
        }
        rows.push_back(NodeRow{
            .node_id = nid,
            .degree = deg,
            .community = comm,
            .ch_score = r.distance,  // Re-use ch_score field for distance
            .text_snippet = std::move(snippet),
        });
    }

    return QueryResult{.success = true,
                       .message = std::to_string(rows.size()) +
                                  " result(s) for SEARCH \"" + stmt.query_text + "\"",
                       .data = std::move(rows)};
}

QueryResult Executor::exec_homology(const HomologyStmt& stmt) {
    if (!ctx_.graph) {
        return QueryResult{.success = false, .message = "No graph loaded", .data = {}};
    }

    auto& g = *ctx_.graph;
    uint32_t n = g.num_nodes();
    if (n < 2) {
        return QueryResult{.success = false,
                           .message = "Need at least 2 nodes for homology", .data = {}};
    }

    // Parse parameters
    uint8_t max_dim = 1;
    float threshold = -1.0f;
    uint32_t sample = 0;  // 0 → AUTO: min(n, homology_sample_cap)
    for (auto& arg : stmt.params) {
        if (arg.name == "max_dim" || arg.name == "dim") {
            if (auto* v = std::get_if<int64_t>(&arg.value))
                max_dim = static_cast<uint8_t>(std::clamp(*v, int64_t{0}, int64_t{1}));
        } else if (arg.name == "threshold") {
            if (auto* v = std::get_if<double>(&arg.value))
                threshold = static_cast<float>(*v);
            else if (auto* vi = std::get_if<int64_t>(&arg.value))
                threshold = static_cast<float>(*vi);
        } else if (arg.name == "sample") {
            if (auto* v = std::get_if<int64_t>(&arg.value)) {
                if (*v > 0)
                    sample = static_cast<uint32_t>(std::clamp(*v, int64_t{2}, int64_t{5000}));
            }
        }
    }
    if (sample == 0)
        sample = std::min<uint32_t>(n, static_cast<uint32_t>(ctx_.homology_sample_cap));
    else
        sample = std::min(sample, n);

    // Build distance function from graph or vectors
    systems::HomologyConfig cfg;
    cfg.max_dimension = max_dim;
    cfg.max_threshold = threshold;

    std::vector<systems::PersistenceInterval> intervals;
    std::vector<float> merge_heights;

    if (ctx_.get_vector && ctx_.embed_dim > 0) {
        // Use raw vectors for distance computation (more accurate)
        // Collect vectors for the sample
        std::vector<float> sample_vecs(static_cast<std::size_t>(sample) * ctx_.embed_dim);
        for (uint32_t i = 0; i < sample; ++i) {
            const float* v = ctx_.get_vector(i);
            if (v) {
                std::copy(v, v + ctx_.embed_dim,
                          sample_vecs.data() + static_cast<std::size_t>(i) * ctx_.embed_dim);
            }
        }
        intervals = systems::compute_persistence_from_vectors(
            sample_vecs.data(), sample, ctx_.embed_dim, cfg);
        if (ctx_.arena && ctx_.node_entity) {
            merge_heights = systems::compute_dim0_merge_heights_from_vectors(
                sample_vecs.data(), sample, ctx_.embed_dim, cfg);
        }
    } else {
        // Fall back to graph-based shortest-path distance
        auto dist_fn = [&g](uint32_t i, uint32_t j) -> float {
            if (g.has_edge(i, j)) {
                for (auto& e : g.neighbors(i)) {
                    if (e.target == j) return e.length;
                }
            }
            return 100.0f; // Large distance for disconnected pairs
        };
        intervals = systems::compute_persistence(dist_fn, sample, cfg);
        if (ctx_.arena && ctx_.node_entity) {
            merge_heights = systems::compute_dim0_merge_heights(dist_fn, sample, cfg);
        }
    }

    if (!merge_heights.empty() && ctx_.arena && ctx_.node_entity) {
        systems::persist_persistence(*ctx_.arena, merge_heights, ctx_.node_entity);
    }

    auto stats = systems::persistence_stats(intervals);
    auto barcode_text = systems::format_barcodes(intervals);

    HomologyResult hr;
    hr.betti_0 = stats.betti_0;
    hr.betti_1 = stats.betti_1;
    hr.total_intervals = stats.total_intervals_0 + stats.total_intervals_1;
    hr.max_persistence_0 = stats.max_persistence_0;
    hr.max_persistence_1 = stats.max_persistence_1;
    hr.barcode_text = std::move(barcode_text);

    return QueryResult{
        .success = true,
        .message = "Persistent homology computed on " +
                   std::to_string(sample) + " nodes",
        .data = std::move(hr)};
}

QueryResult Executor::exec_consistency(const ConsistencyStmt& stmt) {
    if (!ctx_.graph) {
        return QueryResult{.success = false, .message = "No graph loaded", .data = {}};
    }
    if (!ctx_.get_vector || ctx_.embed_dim == 0) {
        return QueryResult{.success = false,
                           .message = "No embedding vectors available. "
                                      "CONSISTENCY requires vectors (load data with embeddings first).", .data = {}};
    }

    auto& g = *ctx_.graph;
    uint32_t n = g.num_nodes();
    if (n < 2) {
        return QueryResult{.success = false,
                           .message = "Need at least 2 nodes for consistency check", .data = {}};
    }

    // Parse parameters
    systems::SheafConfig cfg;
    cfg.threshold = get_arg(stmt.params, "threshold", cfg.threshold);
    cfg.sample = static_cast<uint32_t>(
        get_arg(stmt.params, "sample", static_cast<int64_t>(0)));

    // scope= is accepted for forward compatibility but reserved: the
    // sheaf implementation does not currently read the scope setting.
    [[maybe_unused]] auto scope_str = get_arg(stmt.params, "scope", std::string{"global"});

    // Build accessors that bridge ExecutorContext → SheafConsistency API
    systems::VectorAccessor vec_fn = [this](uint32_t nid) -> const float* {
        return ctx_.get_vector(nid);
    };

    systems::NeighborAccessor nbr_fn = [&g](uint32_t nid)
        -> std::vector<std::pair<uint32_t, float>> {
        std::vector<std::pair<uint32_t, float>> result;
        if (nid >= g.num_nodes()) return result;
        auto nbrs = g.neighbors(nid);
        result.reserve(nbrs.size());
        for (auto& e : nbrs) {
            result.emplace_back(e.target, e.weight);
        }
        return result;
    };

    auto result = systems::compute_consistency(
        vec_fn, nbr_fn, n, ctx_.embed_dim, cfg);

    auto report = systems::format_consistency(result, /*verbose=*/true);

    ConsistencyQueryResult cqr;
    cqr.nodes_examined = result.num_nodes();
    cqr.edges_examined = result.total_edges;
    cqr.flagged_count = result.num_flagged();
    cqr.consistent_components = result.consistent_components;
    cqr.total_components = result.total_components;
    cqr.inconsistent_edges = result.inconsistent_edges;
    cqr.mean_delta = result.mean_delta;
    cqr.max_delta = result.max_delta;
    cqr.frobenius_norm = result.global_frobenius;
    cqr.threshold = result.threshold_used;
    cqr.report_text = std::move(report);

    return QueryResult{
        .success = true,
        .message = "Sheaf consistency on " + std::to_string(result.num_nodes()) +
                   " nodes, " + std::to_string(result.total_edges) + " edges" +
                   " (" + std::to_string(result.num_flagged()) + " flagged)",
        .data = std::move(cqr)};
}

QueryResult Executor::exec_community(const CommunityStmt& stmt) {
    if (!ctx_.graph) {
        return QueryResult{.success = false, .message = "No graph loaded", .data = {}};
    }
    auto& g = *ctx_.graph;
    if (g.num_nodes() == 0) {
        return QueryResult{.success = false, .message = "Graph is empty", .data = {}};
    }

    // Context config is the base; CQL named args override when provided.
    systems::LouvainConfig cfg = ctx_.community;
    cfg.max_iterations = static_cast<uint32_t>(
        get_arg(stmt.params, "iterations", static_cast<int64_t>(cfg.max_iterations)));
    cfg.seed = static_cast<uint64_t>(
        get_arg(stmt.params, "seed", static_cast<int64_t>(cfg.seed)));

    auto result = systems::louvain(g, cfg);

    // Refresh the in-memory labels so SELECT/WHERE see the new partition.
    if (ctx_.communities) {
        ctx_.communities->assign(result.community_ids.begin(),
                                 result.community_ids.end());
    }

    const bool persisted = (ctx_.arena && ctx_.node_entity)
        ? systems::persist_communities(
              *ctx_.arena, result.community_ids, ctx_.node_entity)
        : false;

    std::ostringstream oss;
    oss << "Louvain: " << result.num_communities << " communities, modularity "
        << std::fixed << std::setprecision(4) << result.modularity
        << (persisted ? " (persisted to TopologyComponent)"
                      : " (arena not writable: labels in memory only)");
    return QueryResult{.success = true, .message = oss.str(), .data = {}};
}

QueryResult Executor::exec_stats([[maybe_unused]] const StatsStmt& stmt) {
    if (!ctx_.graph) return QueryResult{.success = false, .message = "No graph loaded", .data = {}};
    auto& g = *ctx_.graph;
    uint32_t n = g.num_nodes();
    auto m = g.num_edges() / 2;
    uint32_t max_deg = 0, min_deg = (n > 0) ? g.degree(0) : 0;
    double sum_deg = 0.0;
    uint32_t original = 0, hnsw_e = 0, hallucinated = 0, physarum_e = 0;
    for (uint32_t i = 0; i < n; ++i) {
        uint32_t d = g.degree(i);
        max_deg = std::max(max_deg, d);
        min_deg = std::min(min_deg, d);
        sum_deg += static_cast<double>(d);
    }
    g.for_each_edge([&](uint32_t src, const core::HalfEdge& e) {
        if (src > e.target) return;
        switch (e.type) {
            case core::EdgeType::Original:     ++original; break;
            case core::EdgeType::HNSW:         ++hnsw_e; break;
            case core::EdgeType::Hallucinated: ++hallucinated; break;
            case core::EdgeType::Physarum:     ++physarum_e; break;
        }
    });
    double avg_deg = (n > 0) ? sum_deg / static_cast<double>(n) : 0.0;
    std::ostringstream oss;
    oss << "Graph Statistics:\n"
        << "  Nodes:          " << n << "\n"
        << "  Edges:          " << m << "\n"
        << "  Avg degree:     " << std::fixed << std::setprecision(2) << avg_deg << "\n"
        << "  Min degree:     " << min_deg << "\n"
        << "  Max degree:     " << max_deg << "\n"
        << "  Original:       " << original << "\n"
        << "  HNSW:           " << hnsw_e << "\n"
        << "  Hallucinated:   " << hallucinated << "\n"
        << "  Physarum:       " << physarum_e;
    return QueryResult{.success = true, .message = oss.str(), .data = {}};
}

QueryResult Executor::exec_help([[maybe_unused]] const HelpStmt& stmt) {
    return QueryResult{.success = true,
        .message =
        "Apeiron CQL — Categorical Query Language\n\n"
        "Commands:\n"
        "  SELECT * FROM nodes [WHERE condition]     Query nodes\n"
        "  SELECT * FROM edges [WHERE condition]     Query edges\n"
        "  SELECT * FROM clusters                    Query Mapper clusters\n"
        "  PREDICT [threshold=F] [max=N]             CH link prediction (threshold=0.1, max=1000)\n"
        "  PATHFIND src TO dst [iterations=N] [decay=F]  Physarum pathfinding (defaults: physarum.* config)\n"
        "  NEAREST node_id [k=N]                     k-NN with graph-link rerank (k=5)\n"
        "  SEARCH \"text\" [k=N]                       Semantic search by text (k=10)\n"
        "  HOMOLOGY [max_dim=N] [threshold=F] [sample=N]  Persistence barcodes (sample=0 = auto)\n"
        "  CONSISTENCY [threshold=F] [sample=N] [scope=global|local]  Sheaf check (scope reserved)\n"
        "  MAPPER [intervals=N] [overlap=F] [eps=F] [min_pts=N] [lens=degree|eccentricity|density|component]\n"
        "                                            TDA Mapper (intervals=10, overlap=0.3, eps=0.5, min_pts=3)\n"
        "  COMMUNITY [iterations=N] [seed=N]            Louvain communities (persisted when arena writable)\n"
        "  STATS                                     Show graph statistics\n"
        "  HELP                                      This help text\n\n"
        "WHERE conditions:\n"
        "  degree > N         Node degree filter\n"
        "  community = N      Community/cluster membership (alias: cluster_id)\n"
        "  node_id = N        Node identity (alias: id)\n"
        "  type = Name        Edge type (Original/Hallucinated/Physarum/HNSW)\n"
        "  weight > F         Edge weight filter\n"
        "  conductivity > F   Edge conductivity filter\n"
        "  connected_to(N)    Node is neighbor of N\n"
        "  has_type(Name)     Node has edge of given type\n"
        "  isolated()         Node has degree 0\n"
        "  hub()              Node degree above graph mean\n"
        "  cond AND cond      Boolean conjunction\n"
        "  cond OR cond       Boolean disjunction\n"
        "  NOT cond           Boolean negation\n"
        "  (cond)             Grouping", .data = {}};
}

// ---- Condition evaluation ---------------------------------------------------

bool Executor::eval_condition(const Condition& cond, uint32_t node_id) const {
    return std::visit([&](auto& n) -> bool {
        using T = std::decay_t<decltype(n)>;
        if constexpr (std::is_same_v<T, Comparison>) {
            auto fv = node_field(node_id, n.field);
            if (!fv) return false;
            auto lhs = value_as_double(*fv);
            auto rhs = value_as_double(n.value);
            if (lhs && rhs) return compare_double(*lhs, n.op, *rhs);
            auto ls = value_as_string(*fv);
            auto rs = value_as_string(n.value);
            if (ls && rs) return compare_string(*ls, n.op, *rs);
            return false;
        } else if constexpr (std::is_same_v<T, FunctionPred>) {
            return eval_func_pred(n, node_id, *ctx_.graph);
        } else if constexpr (std::is_same_v<T, BoolOp>) {
            bool l = eval_condition(*n.left, node_id);
            return (n.op == BoolOpType::And) ? (l && eval_condition(*n.right, node_id))
                                             : (l || eval_condition(*n.right, node_id));
        } else if constexpr (std::is_same_v<T, NotOp>) {
            return !eval_condition(*n.operand, node_id);
        }
    }, cond.node);
}

bool Executor::eval_edge_condition(
    const Condition& cond, uint32_t src, const core::HalfEdge& edge) const {
    return std::visit([&](auto& n) -> bool {
        using T = std::decay_t<decltype(n)>;
        if constexpr (std::is_same_v<T, Comparison>) {
            auto fv = edge_field(src, edge, n.field);
            if (!fv) return false;
            auto lhs = value_as_double(*fv);
            auto rhs = value_as_double(n.value);
            if (lhs && rhs) return compare_double(*lhs, n.op, *rhs);
            auto ls = value_as_string(*fv);
            auto rs = value_as_string(n.value);
            if (ls && rs) return compare_string(*ls, n.op, *rs);
            return false;
        } else if constexpr (std::is_same_v<T, BoolOp>) {
            bool l = eval_edge_condition(*n.left, src, edge);
            return (n.op == BoolOpType::And) ? (l && eval_edge_condition(*n.right, src, edge))
                                             : (l || eval_edge_condition(*n.right, src, edge));
        } else if constexpr (std::is_same_v<T, NotOp>) {
            return !eval_edge_condition(*n.operand, src, edge);
        } else { return false; }
    }, cond.node);
}

// ---- Field accessors --------------------------------------------------------

std::optional<Value> Executor::node_field(uint32_t node_id, const std::string& field) const {
    auto& g = *ctx_.graph;
    if (field == "degree") return Value{static_cast<int64_t>(g.degree(node_id))};
    if (field == "node_id" || field == "id") return Value{static_cast<int64_t>(node_id)};
    if (field == "community" || field == "cluster_id") {
        if (ctx_.communities && node_id < ctx_.communities->size())
            return Value{static_cast<int64_t>((*ctx_.communities)[node_id])};
        return Value{int64_t{0}};
    }
    return std::nullopt;
}

std::optional<Value> Executor::edge_field(
    uint32_t src, const core::HalfEdge& edge, const std::string& field) const {
    if (field == "weight")       return Value{static_cast<double>(edge.weight)};
    if (field == "conductivity") return Value{static_cast<double>(edge.conductivity)};
    if (field == "length")       return Value{static_cast<double>(edge.length)};
    if (field == "type")         return Value{edge_type_str(edge.type)};
    if (field == "source" || field == "src") return Value{static_cast<int64_t>(src)};
    if (field == "target" || field == "dst") return Value{static_cast<int64_t>(edge.target)};
    return std::nullopt;
}

} // namespace apeiron::query
