// tests/test_routes.cpp
// ============================================================================
// Apeiron — Paths by objective (spec v1.1 Part 11, PTH-01)
// ============================================================================
//
// Every mode is checked against an oracle that enumerates all simple paths
// of a small graph and scores them directly; it shares no code with
// Routes.cpp.
//
// ============================================================================

#include "apeiron/core/Graph.hpp"
#include "apeiron/query/Executor.hpp"
#include "apeiron/query/Parser.hpp"
#include "apeiron/systems/Routes.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <functional>
#include <limits>
#include <map>
#include <optional>
#include <string>
#include <random>
#include <vector>

using namespace apeiron;
using namespace apeiron::systems;
using core::EdgeType;
using core::Graph;

namespace {

struct Arc {
    uint32_t u, v;
    float length, weight;
    EdgeType type;
};

/// Visible arcs only (these graphs have no suppressed relations).
std::vector<Arc> arcs_of(const Graph& g) {
    std::vector<Arc> out;
    for (uint32_t u = 0; u < g.num_nodes(); ++u)
        for (const auto& e : g.neighbors(u)) out.push_back({u, e.target, e.length, e.weight, e.type});
    return out;
}

struct Oracle {
    uint32_t n;
    std::vector<std::vector<Arc>> out;
    explicit Oracle(const Graph& g) : n(g.num_nodes()), out(n) {
        for (const auto& a : arcs_of(g)) out[a.u].push_back(a);
    }

    void dfs(uint32_t at, uint32_t t, std::vector<uint32_t>& path, std::vector<Arc>& used,
             std::vector<std::vector<Arc>>& all) const {
        if (at == t) {
            all.push_back(used);
            return;
        }
        for (const auto& a : out[at]) {
            if (std::find(path.begin(), path.end(), a.v) != path.end()) continue;
            path.push_back(a.v);
            used.push_back(a);
            dfs(a.v, t, path, used, all);
            used.pop_back();
            path.pop_back();
        }
    }

    std::vector<std::vector<Arc>> all_paths(uint32_t s, uint32_t t) const {
        std::vector<std::vector<Arc>> all;
        std::vector<uint32_t> path{s};
        std::vector<Arc> used;
        dfs(s, t, path, used, all);
        return all;
    }

    static double length_cost(const std::vector<Arc>& p, double hop = 0, double inferred = 0) {
        double c = 0;
        for (const auto& a : p) c += a.length + hop + (a.type == EdgeType::Hallucinated ? inferred : 0);
        return c;
    }
    static double width(const std::vector<Arc>& p) {
        double w = std::numeric_limits<double>::infinity();
        for (const auto& a : p) w = std::min(w, static_cast<double>(a.weight));
        return w;
    }
};

Graph random_graph(uint32_t n, uint32_t m, uint32_t seed) {
    Graph g(n);
    std::mt19937 rng(seed);
    std::uniform_int_distribution<uint32_t> pick(0, n - 1);
    std::uniform_int_distribution<int> len(1, 6), wt(1, 4);
    for (uint32_t k = 0; k < m; ++k) {
        const uint32_t a = pick(rng), b = pick(rng);
        if (a == b) continue;
        const float l = static_cast<float>(len(rng)) * 0.5f;  // exact binary values
        const float w = static_cast<float>(wt(rng)) * 0.25f;
        if (k % 4 == 0) g.add_directed_edge(a, b, w, l);
        else g.add_edge(a, b, w, l);
    }
    return g;
}

RouteConfig mode(RouteMode m) {
    RouteConfig c;
    c.mode = m;
    return c;
}

/// The route is a real walk over visible arcs and its cost is its steps'.
void expect_valid(const Graph& g, const Route& r, uint32_t s, uint32_t t) {
    ASSERT_FALSE(r.nodes.empty());
    EXPECT_EQ(r.nodes.front(), s);
    EXPECT_EQ(r.nodes.back(), t);
    EXPECT_EQ(r.hops, r.nodes.size() - 1);
    ASSERT_EQ(r.steps.size(), r.hops);
    std::vector<uint32_t> sorted = r.nodes;
    std::sort(sorted.begin(), sorted.end());
    EXPECT_EQ(std::adjacent_find(sorted.begin(), sorted.end()), sorted.end()) << "a loop";
    for (std::size_t i = 0; i < r.steps.size(); ++i) {
        EXPECT_EQ(r.steps[i].source, r.nodes[i]);
        EXPECT_EQ(r.steps[i].target, r.nodes[i + 1]);
        EXPECT_TRUE(g.has_edge(r.nodes[i], r.nodes[i + 1]));
    }
}

}  // namespace

// ---- Each mode against the oracle ---------------------------------------------

TEST(Routes, ShortestHopsAndWidestMatchTheOracleOnEveryPair) {
    for (uint32_t seed = 1; seed <= 5; ++seed) {
        const Graph g = random_graph(9, 18, seed);
        const Oracle o(g);
        for (uint32_t s = 0; s < 9; ++s) {
            for (uint32_t t = 0; t < 9; ++t) {
                if (s == t) continue;
                const auto all = o.all_paths(s, t);
                const auto shortest = find_routes(g, s, t, mode(RouteMode::Shortest));
                const auto hops = find_routes(g, s, t, mode(RouteMode::Hops));
                const auto widest = find_routes(g, s, t, mode(RouteMode::Widest));
                if (all.empty()) {
                    EXPECT_EQ(shortest.status, PathStatus::NoPath);
                    EXPECT_EQ(hops.status, PathStatus::NoPath);
                    EXPECT_EQ(widest.status, PathStatus::NoPath);
                    continue;
                }
                double best = 1e300, fewest = 1e300, wide = -1;
                std::size_t wide_hops = SIZE_MAX;
                for (const auto& p : all) {
                    best = std::min(best, Oracle::length_cost(p));
                    fewest = std::min(fewest, static_cast<double>(p.size()));
                    const double w = Oracle::width(p);
                    if (w > wide || (w == wide && p.size() < wide_hops)) {
                        wide = w;
                        wide_hops = p.size();
                    }
                }
                ASSERT_EQ(shortest.status, PathStatus::Found);
                EXPECT_DOUBLE_EQ(shortest.routes[0].cost, best);
                expect_valid(g, shortest.routes[0], s, t);
                ASSERT_EQ(hops.status, PathStatus::Found);
                EXPECT_EQ(hops.routes[0].hops, fewest);
                expect_valid(g, hops.routes[0], s, t);
                ASSERT_EQ(widest.status, PathStatus::Found);
                EXPECT_DOUBLE_EQ(*widest.routes[0].bottleneck, wide);
                EXPECT_EQ(widest.routes[0].hops, wide_hops);
                expect_valid(g, widest.routes[0], s, t);
            }
        }
    }
}

TEST(Routes, AlternativesAreTheExactCheapestLooplessRoutes) {
    for (uint32_t seed = 11; seed <= 15; ++seed) {
        const Graph g = random_graph(8, 16, seed);
        const Oracle o(g);
        for (const auto& [s, t] : {std::pair{0u, 7u}, std::pair{2u, 5u}, std::pair{6u, 1u}}) {
            auto all = o.all_paths(s, t);
            std::vector<double> costs;
            for (const auto& p : all) costs.push_back(Oracle::length_cost(p));
            std::sort(costs.begin(), costs.end());
            RouteConfig c = mode(RouteMode::Alternatives);
            c.k = 5;
            const auto r = find_routes(g, s, t, c);
            if (all.empty()) {
                EXPECT_EQ(r.status, PathStatus::NoPath);
                continue;
            }
            ASSERT_EQ(r.status, PathStatus::Found);
            EXPECT_TRUE(r.exact);
            const std::size_t want = std::min<std::size_t>(5, costs.size());
            ASSERT_EQ(r.routes.size(), want);
            for (std::size_t i = 0; i < want; ++i) {
                EXPECT_DOUBLE_EQ(r.routes[i].cost, costs[i]) << "route " << i;
                expect_valid(g, r.routes[i], s, t);
                for (std::size_t j = 0; j < i; ++j) EXPECT_NE(r.routes[i].nodes, r.routes[j].nodes);
            }
            EXPECT_DOUBLE_EQ(r.routes[0].overlap, 1.0);
        }
    }
}

// ---- PTH-01 outcomes ---------------------------------------------------------------

TEST(Routes, IdenticalEndpointsGiveASingletonWithNoBottleneck) {
    const Graph g = random_graph(5, 6, 3);
    for (const auto m : {RouteMode::Shortest, RouteMode::Hops, RouteMode::Widest, RouteMode::Alternatives}) {
        const auto r = find_routes(g, 2, 2, mode(m));
        EXPECT_EQ(r.status, PathStatus::Identical);
        ASSERT_EQ(r.routes.size(), 1u);
        EXPECT_EQ(r.routes[0].nodes, (std::vector<uint32_t>{2}));
        EXPECT_EQ(r.routes[0].hops, 0u);
        EXPECT_EQ(r.routes[0].cost, 0.0);
        EXPECT_FALSE(r.routes[0].bottleneck.has_value());
    }
}

TEST(Routes, AnUnreachableSinkIsNoPathAndAnUndecidedOneIsLimit) {
    Graph g(6);
    g.add_edge(0, 1, 1.0f, 1.0f);
    g.add_edge(1, 2, 1.0f, 1.0f);
    g.add_edge(3, 4, 1.0f, 1.0f);
    const auto none = find_routes(g, 0, 4, mode(RouteMode::Shortest));
    EXPECT_EQ(none.status, PathStatus::NoPath);
    EXPECT_TRUE(none.routes.empty());
    EXPECT_EQ(none.settled, 3u);  // the whole component was searched
    RouteConfig c = mode(RouteMode::Shortest);
    c.max_work = 1;
    const auto limited = find_routes(g, 0, 2, c);
    EXPECT_EQ(limited.status, PathStatus::Limit);
    EXPECT_TRUE(limited.routes.empty());
    EXPECT_TRUE(limited.limited);
    c.max_work = 3;  // enough to settle 0, 1 and 2
    EXPECT_EQ(find_routes(g, 0, 2, c).status, PathStatus::Found);
}

TEST(Routes, LimitedAlternativesKeepWhatTheyFoundButClaimNoTopK) {
    const Graph g = random_graph(10, 30, 21);
    RouteConfig c = mode(RouteMode::Alternatives);
    c.k = 6;
    const auto full = find_routes(g, 0, 9, c);
    ASSERT_EQ(full.status, PathStatus::Found);
    ASSERT_GE(full.routes.size(), 3u);
    c.max_work = full.settled / 2;
    const auto part = find_routes(g, 0, 9, c);
    EXPECT_EQ(part.status, PathStatus::Limit);
    EXPECT_FALSE(part.exact);
    ASSERT_FALSE(part.routes.empty());
    EXPECT_LT(part.routes.size(), full.routes.size());
    for (std::size_t i = 0; i < part.routes.size(); ++i)
        EXPECT_EQ(part.routes[i].nodes, full.routes[i].nodes);
}

TEST(Routes, BadInputsAreRefusedNeverSubstituted) {
    for (const float bad : {std::nanf(""), -1.0f, std::numeric_limits<float>::infinity()}) {
        Graph g(3);
        g.add_edge(0, 1, 1.0f, 1.0f);
        g.add_edge(1, 2, 1.0f, bad);
        const auto r = find_routes(g, 0, 2, mode(RouteMode::Shortest));
        EXPECT_EQ(r.status, PathStatus::InvalidInput);
        EXPECT_NE(r.detail.find("1->2"), std::string::npos) << r.detail;
        // Hop counting does not read lengths.
        EXPECT_EQ(find_routes(g, 0, 2, mode(RouteMode::Hops)).status, PathStatus::Found);
    }
    Graph g(3);
    g.add_edge(0, 1, 2.0f, 1.0f);  // weight 2 is no utility
    g.add_edge(1, 2, 1.0f, 1.0f);
    RouteConfig neglog = mode(RouteMode::Shortest);
    neglog.cost = RouteCost::NegLog;
    EXPECT_EQ(find_routes(g, 0, 2, neglog).status, PathStatus::InvalidInput);
    EXPECT_EQ(find_routes(g, 0, 9, mode(RouteMode::Shortest)).status, PathStatus::InvalidInput);
    RouteConfig neg = mode(RouteMode::Shortest);
    neg.hop_penalty = -1.0;
    EXPECT_EQ(find_routes(g, 0, 2, neg).status, PathStatus::InvalidInput);
}

TEST(Routes, NegLogCostLeavesZeroUtilityOut) {
    // 0–1–3 with utilities 1 and 0 (left out); 0–2–3 with 0.5 and 0.5.
    Graph g(4);
    g.add_edge(0, 1, 1.0f, 1.0f);
    g.add_edge(1, 3, 0.0f, 1.0f);
    g.add_edge(0, 2, 0.5f, 1.0f);
    g.add_edge(2, 3, 0.5f, 1.0f);
    RouteConfig c = mode(RouteMode::Shortest);
    c.cost = RouteCost::NegLog;
    const auto r = find_routes(g, 0, 3, c);
    ASSERT_EQ(r.status, PathStatus::Found);
    EXPECT_EQ(r.routes[0].nodes, (std::vector<uint32_t>{0, 2, 3}));
    EXPECT_NEAR(r.routes[0].cost, 2.0 * std::log(2.0), 1e-12);
    // Without the other branch, the zero-utility arc is no route at all.
    Graph only(4);
    only.add_edge(0, 1, 1.0f, 1.0f);
    only.add_edge(1, 3, 0.0f, 1.0f);
    EXPECT_EQ(find_routes(only, 0, 3, c).status, PathStatus::NoPath);
}

// ---- Determinism, direction, layers, penalties ---------------------------------

TEST(Routes, EqualCostRoutesBreakTiesByTheSmallerPredecessor) {
    for (const bool reverse : {false, true}) {
        Graph g(4);
        std::vector<std::pair<uint32_t, uint32_t>> es = {{0, 2}, {2, 3}, {0, 1}, {1, 3}};
        if (reverse) std::reverse(es.begin(), es.end());
        for (auto [a, b] : es) g.add_edge(a, b, 1.0f, 1.0f);
        for (const auto m : {RouteMode::Shortest, RouteMode::Hops, RouteMode::Widest}) {
            const auto r = find_routes(g, 0, 3, mode(m));
            EXPECT_EQ(r.routes[0].nodes, (std::vector<uint32_t>{0, 1, 3})) << route_mode_name(m);
        }
    }
}

TEST(Routes, ALaterEqualPredecessorWithASmallerIdTakesOver) {
    // 2 settles first (distance 1) and reaches 3 at 3; 1 settles later
    // (distance 2) and reaches 3 at 3 too: the smaller id wins.
    Graph g(4);
    g.add_edge(0, 2, 1.0f, 1.0f);
    g.add_edge(2, 3, 1.0f, 2.0f);
    g.add_edge(0, 1, 1.0f, 2.0f);
    g.add_edge(1, 3, 1.0f, 1.0f);
    const auto r = find_routes(g, 0, 3, mode(RouteMode::Shortest));
    EXPECT_EQ(r.routes[0].nodes, (std::vector<uint32_t>{0, 1, 3}));
}

TEST(Routes, DirectedRelationsAreFollowedOnlyForward) {
    Graph g(3);
    g.add_directed_edge(0, 1, 1.0f, 1.0f);
    g.add_directed_edge(2, 1, 1.0f, 1.0f);
    EXPECT_EQ(find_routes(g, 0, 1, mode(RouteMode::Shortest)).status, PathStatus::Found);
    EXPECT_EQ(find_routes(g, 1, 0, mode(RouteMode::Shortest)).status, PathStatus::NoPath);
    EXPECT_EQ(find_routes(g, 0, 2, mode(RouteMode::Shortest)).status, PathStatus::NoPath);
    const auto r = find_routes(g, 0, 1, mode(RouteMode::Shortest));
    EXPECT_FALSE(r.routes[0].steps[0].symmetric);
}

TEST(Routes, AnExcludedLayerFallsThroughToTheRelationUnderIt) {
    // Manual 0–1 over HNSW 0–1; a long Original detour 0–2–1.
    Graph g(3);
    g.add_edge(0, 1, 0.9f, 3.0f, EdgeType::HNSW);
    g.add_edge(0, 1, 1.0f, 1.0f, EdgeType::Manual);
    g.add_edge(0, 2, 1.0f, 2.5f, EdgeType::Original);
    g.add_edge(2, 1, 1.0f, 2.5f, EdgeType::Original);
    const auto plain = find_routes(g, 0, 1, mode(RouteMode::Shortest));
    EXPECT_EQ(plain.routes[0].steps[0].type, EdgeType::Manual);
    EXPECT_DOUBLE_EQ(plain.routes[0].cost, 1.0);
    RouteConfig c = mode(RouteMode::Shortest);
    c.exclude_types = {EdgeType::Manual};
    const auto under = find_routes(g, 0, 1, c);
    ASSERT_EQ(under.status, PathStatus::Found);
    EXPECT_EQ(under.routes[0].steps[0].type, EdgeType::HNSW);
    EXPECT_DOUBLE_EQ(under.routes[0].cost, 3.0);
    c.exclude_types = {EdgeType::Manual, EdgeType::HNSW};
    const auto detour = find_routes(g, 0, 1, c);
    EXPECT_EQ(detour.routes[0].nodes, (std::vector<uint32_t>{0, 2, 1}));
    c.exclude_types = {EdgeType::Manual, EdgeType::HNSW, EdgeType::Original};
    EXPECT_EQ(find_routes(g, 0, 1, c).status, PathStatus::NoPath);
}

TEST(Routes, PenaltiesChangeTheChoiceAsStated) {
    // Direct predicted 0–3 (length 2) versus three evidence steps of 1.
    Graph g(4);
    g.add_edge(0, 3, 0.5f, 2.0f, EdgeType::Hallucinated);
    g.add_edge(0, 1, 1.0f, 1.0f);
    g.add_edge(1, 2, 1.0f, 1.0f);
    g.add_edge(2, 3, 1.0f, 1.0f);
    RouteConfig c = mode(RouteMode::Shortest);
    EXPECT_EQ(find_routes(g, 0, 3, c).routes[0].hops, 1u);
    c.inferred_penalty = 1.5;  // 3.5 > 3
    const auto evid = find_routes(g, 0, 3, c);
    EXPECT_EQ(evid.routes[0].hops, 3u);
    EXPECT_EQ(evid.routes[0].inferred, 0u);
    c.hop_penalty = 1.0;  // 3 + 3 = 6 > 2 + 1.5 + 1 = 4.5
    EXPECT_EQ(find_routes(g, 0, 3, c).routes[0].hops, 1u);
}

TEST(Routes, SeriesLengthsAddAndTheCheaperParallelBranchWins) {
    Graph g(4);
    g.add_edge(0, 1, 1.0f, 0.5f);
    g.add_edge(1, 3, 1.0f, 0.25f);
    g.add_edge(0, 2, 1.0f, 0.25f);
    g.add_edge(2, 3, 1.0f, 1.0f);
    const auto r = find_routes(g, 0, 3, mode(RouteMode::Shortest));
    EXPECT_EQ(r.routes[0].nodes, (std::vector<uint32_t>{0, 1, 3}));
    EXPECT_DOUBLE_EQ(r.routes[0].cost, 0.75);
    EXPECT_DOUBLE_EQ(r.routes[0].length, 0.75);
}

TEST(Routes, TheGraphIsNeverChanged) {
    Graph g = random_graph(12, 40, 31);
    const auto before = arcs_of(g);
    for (const auto m : {RouteMode::Shortest, RouteMode::Hops, RouteMode::Widest, RouteMode::Alternatives}) {
        RouteConfig c = mode(m);
        c.k = 4;
        (void)find_routes(g, 0, 11, c);
    }
    const auto after = arcs_of(g);
    ASSERT_EQ(before.size(), after.size());
    for (std::size_t i = 0; i < before.size(); ++i) {
        EXPECT_EQ(before[i].u, after[i].u);
        EXPECT_EQ(before[i].v, after[i].v);
        EXPECT_EQ(before[i].length, after[i].length);
        EXPECT_EQ(before[i].weight, after[i].weight);
    }
}

TEST(Routes, EdgeTypeListsParse) {
    EXPECT_EQ(*parse_edge_types("Hallucinated, physarum"),
              (std::vector<EdgeType>{EdgeType::Hallucinated, EdgeType::Physarum}));
    EXPECT_FALSE(parse_edge_types("Hallucinated,").has_value());
    EXPECT_FALSE(parse_edge_types("Nope").has_value());
}

// ---- CQL --------------------------------------------------------------------------

namespace {

query::QueryResult run(Graph& g, const std::string& q) {
    query::ExecutorContext ctx;
    ctx.graph = &g;
    query::Executor ex(ctx);
    return ex.run(q);
}

Graph square() {
    Graph g(5);
    g.add_edge(0, 1, 1.0f, 1.0f);
    g.add_edge(1, 3, 1.0f, 1.0f);
    g.add_edge(0, 2, 0.5f, 1.5f);
    g.add_edge(2, 3, 0.5f, 1.5f);
    g.add_edge(3, 4, 1.0f, 1.0f, EdgeType::Hallucinated);
    return g;
}

}  // namespace

TEST(RoutesCql, ShortestReportsEveryStepWithItsRelationKey) {
    Graph g = square();
    const auto r = run(g, "PATHFIND 0 TO 4 mode=shortest");
    ASSERT_TRUE(r.success) << r.message;
    const auto& p = std::get<query::PathResult>(r.data);
    EXPECT_EQ(p.mode, "shortest");
    EXPECT_EQ(p.cost_model, "length");
    EXPECT_EQ(p.path, (std::vector<uint32_t>{0, 1, 3, 4}));
    EXPECT_EQ(p.hops, 3u);
    EXPECT_DOUBLE_EQ(p.cost, 3.0);
    ASSERT_EQ(p.steps.size(), 3u);
    EXPECT_EQ(p.steps[2].type, static_cast<uint8_t>(EdgeType::Hallucinated));
    EXPECT_NE(p.steps[0].key, 0u);
    const std::string json = r.format_json();
    EXPECT_NE(json.find("\"steps\""), std::string::npos);
    EXPECT_NE(json.find("\"type\":\"Hallucinated\""), std::string::npos);
    EXPECT_NE(r.format().find("Cost: 3"), std::string::npos);
    const auto avoid = run(g, "PATHFIND 0 TO 4 mode=shortest exclude_types=\"Hallucinated\"");
    EXPECT_TRUE(avoid.success);
    EXPECT_EQ(std::get<query::PathResult>(avoid.data).status, "no_path");
    EXPECT_EQ(std::get<query::PathResult>(avoid.data).excluded_types,
              (std::vector<std::string>{"Hallucinated"}));
}

TEST(RoutesCql, AlternativesListRoutesWithOverlap) {
    Graph g = square();
    const auto r = run(g, "PATHFIND 0 TO 3 mode=alternatives k=3");
    ASSERT_TRUE(r.success) << r.message;
    const auto& p = std::get<query::PathResult>(r.data);
    ASSERT_EQ(p.routes.size(), 2u);  // every loopless route there is
    EXPECT_TRUE(p.exact);
    EXPECT_DOUBLE_EQ(p.routes[0].cost, 2.0);
    EXPECT_DOUBLE_EQ(p.routes[1].cost, 3.0);
    EXPECT_DOUBLE_EQ(p.routes[1].overlap, 0.0);
    EXPECT_NE(r.message.find("every loopless route"), std::string::npos);
}

TEST(RoutesCql, AnUndecidedSearchIsALimitAndPartialAlternativesArePartial) {
    Graph g = random_graph(10, 30, 21);
    const auto lim = run(g, "PATHFIND 0 TO 9 mode=shortest max_work=1");
    EXPECT_FALSE(lim.success);
    EXPECT_EQ(lim.status, query::Status::Limit);
    ASSERT_TRUE(lim.error.has_value());
    EXPECT_NE(lim.error->hint.find("max_work"), std::string::npos);
    RouteConfig c = mode(RouteMode::Alternatives);
    c.k = 6;
    const auto full = find_routes(g, 0, 9, c);
    const auto part = run(g, "PATHFIND 0 TO 9 mode=alternatives k=6 max_work=" +
                                 std::to_string(full.settled / 2));
    EXPECT_TRUE(part.success) << part.message;
    EXPECT_EQ(part.status, query::Status::Partial);
    EXPECT_FALSE(std::get<query::PathResult>(part.data).exact);
}

TEST(RoutesCql, OptionsAModeWouldIgnoreAreRefused) {
    for (const char* bad :
         {"PATHFIND 0 TO 3 mode=shortest iterations=10", "PATHFIND 0 TO 3 mode=hops cost=neglog",
          "PATHFIND 0 TO 3 mode=shortest k=2", "PATHFIND 0 TO 3 exclude_types=\"HNSW\"",
          "PATHFIND 0 TO 3 max_work=5", "PATHFIND 0 TO 3 mode=fastest",
          "PATHFIND 0 TO 3 mode=alternatives k=0", "PATHFIND 0 TO 3 mode=shortest cost=time",
          "PATHFIND 0 TO 3 mode=shortest hop_penalty=-1",
          "PATHFIND 0 TO 3 mode=widest exclude_types=\"Edges\"",
          "PATHFIND 0 TO 3 mode=widest inferred_penalty=1"}) {
        EXPECT_FALSE(query::parse(bad).has_value()) << bad;
    }
    EXPECT_TRUE(query::parse("PATHFIND 0 TO 3 mode=alternatives k=4 cost=neglog hop_penalty=0.5 "
                             "inferred_penalty=1 exclude_types=\"Physarum\" max_work=100")
                    .has_value());
}

TEST(RoutesCql, FlowStaysTheDialectOneDefaultAndNowReportsItsSteps) {
    Graph g = square();
    const auto r = run(g, "PATHFIND 0 TO 3");
    ASSERT_TRUE(r.success) << r.message;
    const auto& p = std::get<query::PathResult>(r.data);
    EXPECT_EQ(p.mode, "flow");
    ASSERT_FALSE(p.path.empty());
    EXPECT_EQ(p.steps.size(), p.hops);
    EXPECT_DOUBLE_EQ(p.cost, p.length);
}

// Direction (spec Part 08, "Typed composition"): a directed relation is
// never reversed silently; in and both are explicit views.
TEST(Routes, OrientedViewsReverseOrSymmetrizeEveryRelationExplicitly) {
    core::Graph g(4);
    ASSERT_TRUE(g.add_directed_edge(0, 1, 0.5f, 2.0f, core::EdgeType::Original));   // one way
    ASSERT_TRUE(g.add_edge(1, 2, 0.7f, 1.0f, core::EdgeType::HNSW));                // both ways
    ASSERT_TRUE(g.add_directed_edge(2, 3, 0.9f, 1.0f, core::EdgeType::Manual));     // one way, visible
    ASSERT_TRUE(g.add_directed_edge(2, 3, 0.4f, 3.0f, core::EdgeType::HNSW));       // suppressed under it
    ASSERT_EQ(g.num_suppressed(), 1u);
    const auto arcs = [](const core::Graph& v, uint32_t u) {
        std::vector<std::pair<uint32_t, core::EdgeType>> out;
        for (const auto& e : v.neighbors(u)) out.push_back({e.target, e.type});
        std::sort(out.begin(), out.end());
        return out;
    };
    using P = std::pair<uint32_t, core::EdgeType>;
    const auto in = systems::oriented_view(g, systems::RouteDirection::In);
    EXPECT_TRUE(arcs(in, 0).empty());
    EXPECT_EQ(arcs(in, 1), (std::vector<P>{{0, core::EdgeType::Original}, {2, core::EdgeType::HNSW}}));
    EXPECT_EQ(arcs(in, 3), (std::vector<P>{{2, core::EdgeType::Manual}}));
    EXPECT_EQ(in.suppressed(3, 2).size(), 1u) << "the suppressed relation is reversed too";
    EXPECT_TRUE(arcs(in, 2).size() == 1u) << "2 keeps only the reversed HNSW arc to 1";
    const auto both = systems::oriented_view(g, systems::RouteDirection::Both);
    EXPECT_EQ(arcs(both, 0), (std::vector<P>{{1, core::EdgeType::Original}}));
    EXPECT_EQ(arcs(both, 1), (std::vector<P>{{0, core::EdgeType::Original}, {2, core::EdgeType::HNSW}}));
    EXPECT_EQ(both.num_edges(), 6u) << "three relations, two arcs each";
    for (const auto& e : both.neighbors(0)) EXPECT_FLOAT_EQ(e.weight, 0.5f) << "a forward arc keeps its weight";
    for (const auto& e : both.neighbors(1))
        if (e.target == 0) {
            EXPECT_FLOAT_EQ(e.weight, 0.5f);
            EXPECT_FLOAT_EQ(e.length, 2.0f);
        }
    const auto out = systems::oriented_view(g, systems::RouteDirection::Out);
    EXPECT_EQ(arcs(out, 0), arcs(g, 0));
    EXPECT_EQ(out.num_edges(), g.num_edges());

    // A step of the view names the stored relation.
    systems::RouteStep st;
    st.source = 1;
    st.target = 0;
    st.type = core::EdgeType::Original;
    auto s = systems::stored_step(g, st);
    EXPECT_EQ(s.source, 0u);
    EXPECT_EQ(s.target, 1u);
    EXPECT_FALSE(s.symmetric);
    st = {};
    st.source = 2;
    st.target = 1;
    st.type = core::EdgeType::HNSW;
    s = systems::stored_step(g, st);
    EXPECT_EQ(s.source, 2u) << "a symmetric relation keeps the step's way";
    EXPECT_TRUE(s.symmetric);
    st = {};
    st.source = 3;
    st.target = 2;
    st.type = core::EdgeType::HNSW;
    s = systems::stored_step(g, st);
    EXPECT_EQ(s.source, 2u) << "a suppressed relation is found too";
    EXPECT_FALSE(s.symmetric);
    st = {};
    st.source = 2;
    st.target = 3;
    st.type = core::EdgeType::HNSW;
    s = systems::stored_step(g, st);
    EXPECT_EQ(s.source, 2u) << "the suppressed relation in the step's own direction is not reversed";
    EXPECT_EQ(s.target, 3u);

    for (const auto d : {systems::RouteDirection::Out, systems::RouteDirection::In, systems::RouteDirection::Both})
        EXPECT_EQ(systems::parse_route_direction(systems::route_direction_name(d)), d);
    EXPECT_FALSE(systems::parse_route_direction("reverse").has_value());

    // A route from 3 to 0 exists only against the stored direction.
    systems::RouteConfig cfg;
    cfg.mode = systems::RouteMode::Hops;
    EXPECT_EQ(systems::find_routes(g, 3, 0, cfg).routes.size(), 0u);
    const auto r = systems::find_routes(in, 3, 0, cfg);
    ASSERT_EQ(r.routes.size(), 1u);
    EXPECT_EQ(r.routes[0].nodes, (std::vector<uint32_t>{3, 2, 1, 0}));
}

namespace {
systems::Route route_through(std::vector<uint32_t> nodes, double overlap, uint32_t inferred = 0) {
    systems::Route r;
    r.nodes = std::move(nodes);
    r.overlap = overlap;
    r.inferred = inferred;
    return r;
}
}  // namespace

TEST(RouteEvidence, FamiliesComeFromInternalPassagesAndTheIndependentRouteSharesFewest) {
    // Rows 10.. are internal; 0 and 9 are the endpoints. Families by row:
    // 10, 11 -> A; 12 -> B; 13 -> C; 14 has none; the endpoints are Z.
    const auto family = [](uint32_t n) -> std::optional<std::string> {
        if (n == 0 || n == 9) return std::string("Z");
        if (n == 10 || n == 11) return std::string("A");
        if (n == 12) return std::string("B");
        if (n == 13) return std::string("C");
        return std::nullopt;
    };
    // Route 1 shares one family (A) but no relation with route 0; route 2
    // shares none but more relations. Families decide before relations.
    const std::vector<systems::Route> routes = {
        route_through({0, 10, 12, 9}, 1.0, 1),
        route_through({0, 11, 9}, 0.0, 1),
        route_through({0, 13, 14, 9}, 0.5, 0),
        route_through({0, 13, 9}, 0.5, 0),
    };
    const auto ev = systems::route_evidence(routes, family);
    ASSERT_EQ(ev.routes.size(), 4u);
    EXPECT_EQ(ev.routes[0].families, (std::vector<std::string>{"A", "B"}));  // not Z
    EXPECT_EQ(ev.routes[0].shared_with_shortest, 2u);
    EXPECT_EQ(ev.routes[1].shared_with_shortest, 1u);
    EXPECT_EQ(ev.routes[2].families, (std::vector<std::string>{"C"}));
    EXPECT_EQ(ev.routes[2].unknown, 1u);
    EXPECT_EQ(ev.routes[0].unknown, 0u);
    EXPECT_EQ(ev.independent, std::optional<std::size_t>(2));  // ties with 3 keep cost order
    EXPECT_EQ(ev.avoiding_inferred, std::optional<std::size_t>(2));
    EXPECT_TRUE(ev.shared_families.empty());
}

TEST(RouteEvidence, EqualFamilySharingFallsBackToEdgeOverlap) {
    const auto family = [](uint32_t n) -> std::optional<std::string> { return "F" + std::to_string(n % 2); };
    const std::vector<systems::Route> routes = {
        route_through({0, 2, 9}, 1.0),
        route_through({0, 4, 9}, 0.6),
        route_through({0, 6, 9}, 0.2),
        route_through({0, 8, 9}, 0.4),
    };
    const auto ev = systems::route_evidence(routes, family);
    EXPECT_EQ(ev.independent, std::optional<std::size_t>(2));
    // Every route rests on F0: it is the bottleneck.
    EXPECT_EQ(ev.shared_families, (std::vector<std::string>{"F0"}));
    EXPECT_EQ(ev.avoiding_inferred, std::optional<std::size_t>(0));
}

TEST(RouteEvidence, OneRouteHasNoIndependentAlternativeAndNoneHaveNoRoles) {
    const auto family = [](uint32_t) -> std::optional<std::string> { return std::string("F"); };
    auto ev = systems::route_evidence({route_through({0, 5, 9}, 1.0, 2)}, family);
    EXPECT_FALSE(ev.independent);
    EXPECT_FALSE(ev.avoiding_inferred);
    EXPECT_EQ(ev.shared_families, (std::vector<std::string>{"F"}));
    ev = systems::route_evidence({}, family);
    EXPECT_TRUE(ev.routes.empty());
    EXPECT_TRUE(ev.shared_families.empty());
    // A single edge has no internal passages, so no families at all.
    ev = systems::route_evidence({route_through({0, 9}, 1.0)}, family);
    EXPECT_TRUE(ev.routes[0].families.empty());
    EXPECT_EQ(ev.routes[0].unknown, 0u);
}

// ---- Route fragility (spec Part 14, "Worked dependency analysis") ----

namespace {
std::function<std::optional<std::string>(uint32_t)> fams(std::map<uint32_t, std::string> m) {
    return [m](uint32_t n) -> std::optional<std::string> {
        const auto it = m.find(n);
        return it == m.end() ? std::nullopt : std::optional<std::string>(it->second);
    };
}
}  // namespace

TEST(RouteFragility, AChainRestsOnEachWitnessAndOneRemovalIsTheExactMinimum) {
    Graph g(4);
    g.add_edge(0, 1, 1, 1);
    g.add_edge(1, 2, 1, 1);
    g.add_edge(2, 3, 1, 1);
    const auto f = route_fragility(g, 0, 3, {}, fams({{1, "F"}, {2, "G"}}));
    ASSERT_EQ(f.status, RouteFragility::Status::Computed);
    EXPECT_EQ(f.families, (std::vector<std::string>{"F", "G"}));
    ASSERT_EQ(f.removals.size(), 2u);
    EXPECT_TRUE(f.removals[0].destroyed);
    EXPECT_EQ(f.removals[0].failure, "no_route");
    EXPECT_FALSE(f.removals[0].route.has_value());
    EXPECT_EQ(f.removals[0].lost, (std::vector<uint32_t>{1, 2}));
    EXPECT_DOUBLE_EQ(*f.fragility, 1.0);
    ASSERT_TRUE(f.minimum.has_value());
    EXPECT_EQ(*f.minimum, (std::vector<std::string>{"F"}));
    EXPECT_TRUE(f.minimum_exact);
    EXPECT_EQ(f.refuted_below, 1u);
    EXPECT_EQ(f.searches, 3u) << "the baseline and one rerun per witness family";
}

TEST(RouteFragility, ADetourSurvivesOneRemovalAndThePairIsTheMinimum) {
    // 0-1-3 costs 2; 0-2-3 costs 4.
    Graph g(4);
    g.add_edge(0, 1, 1, 1);
    g.add_edge(1, 3, 1, 1);
    g.add_edge(0, 2, 1, 2);
    g.add_edge(2, 3, 1, 2);
    const auto fam = fams({{1, "F"}, {2, "G"}});
    auto f = route_fragility(g, 0, 3, {}, fam);
    ASSERT_EQ(f.status, RouteFragility::Status::Computed);
    EXPECT_EQ(f.families, (std::vector<std::string>{"F"}));
    ASSERT_EQ(f.removals.size(), 1u);
    const auto& m = f.removals[0];
    EXPECT_FALSE(m.destroyed);
    EXPECT_TRUE(m.failure.empty());
    ASSERT_TRUE(m.route.has_value()) << "a surviving route is its own witness";
    EXPECT_DOUBLE_EQ(m.route->cost, 4.0);
    EXPECT_EQ(m.families, (std::vector<std::string>{"G"}));
    EXPECT_EQ(m.lost, (std::vector<uint32_t>{1}));
    EXPECT_EQ(m.gained, (std::vector<uint32_t>{2}));
    EXPECT_DOUBLE_EQ(*f.fragility, 0.0);
    ASSERT_TRUE(f.minimum.has_value());
    EXPECT_EQ(*f.minimum, (std::vector<std::string>{"F", "G"}));
    EXPECT_TRUE(f.minimum_exact);
    EXPECT_EQ(f.minimum_failure, "no_route");
    EXPECT_EQ(f.refuted_below, 2u);
    // A ceiling of 3 rejects the detour: one removal is then enough.
    FragilityConfig c;
    c.ceiling = 3.0;
    f = route_fragility(g, 0, 3, c, fam);
    ASSERT_EQ(f.removals.size(), 1u);
    EXPECT_TRUE(f.removals[0].destroyed);
    EXPECT_EQ(f.removals[0].failure, "above_ceiling");
    ASSERT_TRUE(f.removals[0].route.has_value()) << "the route over the ceiling is still shown";
    EXPECT_EQ(*f.minimum, (std::vector<std::string>{"F"}));
    // A ceiling under the baseline: nothing to remove.
    c.ceiling = 1.5;
    f = route_fragility(g, 0, 3, c, fam);
    EXPECT_EQ(f.status, RouteFragility::Status::AboveCeiling);
    EXPECT_FALSE(f.fragility.has_value());
    EXPECT_TRUE(f.removals.empty());
    // max_set=1 searches no pair: robust to single removals only.
    FragilityConfig one;
    one.max_set = 1;
    f = route_fragility(g, 0, 3, one, fam);
    EXPECT_FALSE(f.minimum.has_value());
    EXPECT_EQ(f.refuted_below, 2u);
}

TEST(RouteFragility, ThreeIndependentRoutesNeedThreeRemovalsFoundByBranching) {
    // Three disjoint two-hop routes of costs 2, 3 and 4 through A, B, C.
    Graph g(5);
    const std::vector<std::pair<uint32_t, float>> mids{{1, 1.0f}, {2, 1.5f}, {3, 2.0f}};
    for (const auto& [m, l] : mids) {
        g.add_edge(0, m, 1, l);
        g.add_edge(m, 4, 1, l);
    }
    const auto fam = fams({{1, "A"}, {2, "B"}, {3, "C"}});
    FragilityConfig c;
    c.max_set = 3;
    auto f = route_fragility(g, 0, 4, c, fam);
    ASSERT_TRUE(f.minimum.has_value());
    EXPECT_EQ(*f.minimum, (std::vector<std::string>{"A", "B", "C"}));
    EXPECT_TRUE(f.minimum_exact);
    EXPECT_EQ(f.refuted_below, 3u);
    c.max_set = 2;
    f = route_fragility(g, 0, 4, c, fam);
    EXPECT_FALSE(f.minimum.has_value());
    EXPECT_EQ(f.refuted_below, 3u) << "every pair was refuted";
    // The baseline, A alone, {A} again and {A, B}: four searches refute
    // every pair (only {A, B} can matter) and the triple goes unsearched.
    c.max_set = 3;
    c.max_searches = 4;
    f = route_fragility(g, 0, 4, c, fam);
    EXPECT_FALSE(f.minimum.has_value());
    EXPECT_EQ(f.refuted_below, 3u);
    EXPECT_EQ(f.searches, 4u);
    // Three cannot reach {A, B}: no pair is refuted, no guarantee either way.
    c.max_searches = 3;
    f = route_fragility(g, 0, 4, c, fam);
    EXPECT_FALSE(f.minimum.has_value());
    EXPECT_EQ(f.refuted_below, 2u);
    EXPECT_EQ(f.searches, 3u);
}

TEST(RouteFragility, OneFamilyOnEveryRouteIsASingleRemoval) {
    Graph g(4);
    g.add_edge(0, 1, 1, 1);
    g.add_edge(1, 3, 1, 1);
    g.add_edge(0, 2, 1, 2);
    g.add_edge(2, 3, 1, 2);
    const auto f = route_fragility(g, 0, 3, {}, fams({{1, "F"}, {2, "F"}}));
    ASSERT_EQ(f.removals.size(), 1u);
    EXPECT_TRUE(f.removals[0].destroyed) << "removing a family hides every passage of it";
    EXPECT_EQ(f.removals[0].lost, (std::vector<uint32_t>{1}));
}

TEST(RouteFragility, EndpointsAreNeverRemovedAndUnattributedRoutesHaveNoStatistic) {
    // The endpoint 0 shares family F with the internal passage 1; a direct
    // relation 0-2 of cost 5 survives F's removal.
    Graph g(3);
    g.add_edge(0, 1, 1, 1);
    g.add_edge(1, 2, 1, 1);
    g.add_edge(0, 2, 1, 5);
    auto f = route_fragility(g, 0, 2, {}, fams({{0, "F"}, {1, "F"}}));
    ASSERT_EQ(f.removals.size(), 1u);
    EXPECT_FALSE(f.removals[0].destroyed);
    ASSERT_TRUE(f.removals[0].route.has_value());
    EXPECT_EQ(f.removals[0].route->nodes, (std::vector<uint32_t>{0, 2}));
    // No family on the internal passage: the statistic is undefined.
    f = route_fragility(g, 0, 2, {}, fams({}));
    EXPECT_EQ(f.status, RouteFragility::Status::Unsupported);
    EXPECT_EQ(f.unknown, 1u);
    EXPECT_FALSE(f.fragility.has_value());
    // Disconnected: no route.
    Graph h(3);
    h.add_edge(0, 1, 1, 1);
    f = route_fragility(h, 0, 2, {}, fams({{1, "F"}}));
    EXPECT_EQ(f.status, RouteFragility::Status::NoRoute);
    EXPECT_FALSE(f.baseline.has_value());
}

TEST(RouteFragility, ABudgetCapsTheTestedFamiliesAndSaysSo) {
    Graph g(5);
    for (uint32_t i = 0; i < 4; ++i) g.add_edge(i, i + 1, 1, 1);
    FragilityConfig c;
    c.max_searches = 2;
    const auto f = route_fragility(g, 0, 4, c, fams({{1, "A"}, {2, "B"}, {3, "C"}}));
    EXPECT_TRUE(f.capped);
    ASSERT_EQ(f.removals.size(), 1u);
    EXPECT_EQ(f.removals[0].family, "A");
    EXPECT_DOUBLE_EQ(*f.fragility, 1.0) << "over the tested subset";
    // Capped with a surviving removal: no pair search, and no claim that
    // every single removal was refuted.
    Graph d(4);
    d.add_edge(0, 1, 1, 1);
    d.add_edge(1, 2, 1, 1);
    d.add_edge(2, 3, 1, 1);
    d.add_edge(0, 3, 1, 10);
    const auto e = route_fragility(d, 0, 3, c, fams({{1, "A"}, {2, "B"}}));
    EXPECT_TRUE(e.capped);
    ASSERT_EQ(e.removals.size(), 1u);
    EXPECT_FALSE(e.removals[0].destroyed);
    EXPECT_FALSE(e.minimum.has_value());
    EXPECT_EQ(e.refuted_below, 1u);
    EXPECT_EQ(e.searches, 2u);
}

TEST(RouteFragility, ASetReachedByTwoBranchesIsSearchedOnce) {
    // 0-1-2-5 costs 3 (A, B); without A, 0-3-2-5 (C, B); without B,
    // 0-1-4-5 (A, D); 0-6-5 (E) costs 10 and survives every pair tried.
    Graph g(7);
    g.add_edge(0, 1, 1, 1);
    g.add_edge(1, 2, 1, 1);
    g.add_edge(2, 5, 1, 1);
    g.add_edge(0, 3, 1, 1.5f);
    g.add_edge(3, 2, 1, 1.5f);
    g.add_edge(1, 4, 1, 1.5f);
    g.add_edge(4, 5, 1, 1.5f);
    g.add_edge(0, 6, 1, 5);
    g.add_edge(6, 5, 1, 5);
    const auto f = route_fragility(g, 0, 5, {}, fams({{1, "A"}, {2, "B"}, {3, "C"}, {4, "D"}, {6, "E"}}));
    EXPECT_FALSE(f.minimum.has_value());
    EXPECT_EQ(f.refuted_below, 3u);
    // The baseline, A, B; then {A}, {A,B}, {A,C}, {B}, {B,D}: {B,A} again
    // is not searched.
    EXPECT_EQ(f.searches, 8u);
}

TEST(RouteFragility, AMaskedViewDropsEveryArcTouchingAMaskedNode) {
    Graph g(3);
    g.add_edge(0, 1, 1, 1);
    g.add_edge(1, 2, 1, 1);
    g.add_edge(0, 2, 1, 1);
    const auto v = masked_view(g, [](uint32_t n) { return n == 1; });
    EXPECT_FALSE(v.has_edge(0, 1));
    EXPECT_FALSE(v.has_edge(2, 1));
    EXPECT_FALSE(v.has_edge(1, 0)) << "nor any arc leaving it";
    EXPECT_FALSE(v.has_edge(1, 2));
    EXPECT_TRUE(v.has_edge(0, 2));
    EXPECT_TRUE(v.has_edge(2, 0));
}
