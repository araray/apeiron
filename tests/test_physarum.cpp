// tests/test_physarum.cpp
// ============================================================================
// Apeiron — Physarum Solver Tests (fixed-throughput flow model)
// ============================================================================
//
// Spec v1.1 Part 11 acceptance (PTH-01/PTH-02, T02): a single edge,
// coincident endpoints, zero-length components, a series chain with
// additive resistance, a parallel pair, an unreachable sink, two sources,
// tiny positive lengths, input-order permutations and a balanced diamond.
// Every case confirms conservation numerically and that the graph is
// unchanged by the solve.
// ============================================================================

#include "apeiron/core/EventLog.hpp"
#include "apeiron/core/Graph.hpp"
#include "apeiron/systems/PhysarumSolver.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <limits>
#include <numeric>
#include <tuple>
#include <vector>

using namespace apeiron::core;
using namespace apeiron::systems;

namespace {

/// Float fields as bit patterns, so a NaN compares equal to itself.
using EdgeRow = std::tuple<uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, int>;

/// Every half-edge, field for field — the "graph unchanged" witness.
std::vector<EdgeRow> dump(const Graph& g) {
    std::vector<EdgeRow> rows;
    g.for_each_edge([&](uint32_t u, const HalfEdge& e) {
        rows.emplace_back(u, e.target, std::bit_cast<uint32_t>(e.weight),
                          std::bit_cast<uint32_t>(e.length),
                          std::bit_cast<uint32_t>(e.conductivity),
                          static_cast<int>(e.type));
    });
    std::sort(rows.begin(), rows.end());
    return rows;
}

Graph chain(const std::vector<float>& lengths) {
    Graph g(static_cast<uint32_t>(lengths.size() + 1));
    for (uint32_t i = 0; i < lengths.size(); ++i)
        g.add_edge(i, i + 1, 1.0f, lengths[i], EdgeType::Original, 1.0f);
    return g;
}

Graph diamond(float upper = 1.0f, float lower = 1.0f) {
    Graph g(4);  // 0-1-3 (upper), 0-2-3 (lower)
    g.add_edge(0, 1, 1.0f, upper, EdgeType::Original, 1.0f);
    g.add_edge(1, 3, 1.0f, upper, EdgeType::Original, 1.0f);
    g.add_edge(0, 2, 1.0f, lower, EdgeType::Original, 1.0f);
    g.add_edge(2, 3, 1.0f, lower, EdgeType::Original, 1.0f);
    return g;
}

float field_at(const PhysarumResult& r, const Graph& g, uint32_t u, uint32_t v) {
    const auto nbrs = g.neighbors(u);
    for (std::size_t h = 0; h < nbrs.size(); ++h)
        if (nbrs[h].target == v) return r.edge_conductivity.at(u).at(h);
    return std::numeric_limits<float>::quiet_NaN();
}

/// Solve and check the invariants every case shares.
PhysarumResult solve_checked(const Graph& g, uint32_t s, uint32_t t,
                             PhysarumConfig cfg = {}) {
    const auto before = dump(g);
    const auto r = PhysarumSolver(cfg).solve(g, s, t);
    EXPECT_EQ(dump(g), before) << "the solve modified the graph";
    EXPECT_TRUE(std::isfinite(r.path_conductivity));
    EXPECT_TRUE(std::isfinite(r.path_length));
    EXPECT_LE(r.conservation_error, cfg.conservation_tol);
    for (float p : r.pressures) EXPECT_TRUE(std::isfinite(p));
    for (const auto& row : r.edge_conductivity)
        for (float c : row) EXPECT_TRUE(std::isfinite(c));
    if (r.ok()) {
        EXPECT_EQ(r.hops, r.primary_path.size() - 1);
        EXPECT_EQ(r.primary_path.front(), s);
        EXPECT_EQ(r.primary_path.back(), t);
    } else {
        EXPECT_TRUE(r.primary_path.empty());
    }
    return r;
}

} // namespace

// ---- Endpoints and degenerate inputs ------------------------------------------

TEST(PhysarumTest, EmptyGraphIsInvalidInput) {
    Graph g;
    EXPECT_EQ(solve_checked(g, 0, 1).status, PathStatus::InvalidInput);
}

TEST(PhysarumTest, OutOfRangeEndpointIsInvalidInput) {
    auto g = chain({1, 1});
    EXPECT_EQ(solve_checked(g, 0, 99).status, PathStatus::InvalidInput);
    EXPECT_EQ(solve_checked(g, 99, 0).status, PathStatus::InvalidInput);
}

TEST(PhysarumTest, CoincidentEndpointsReturnASingleton) {
    auto g = chain({1, 1});
    const auto r = solve_checked(g, 1, 1);
    EXPECT_EQ(r.status, PathStatus::Identical);
    EXPECT_EQ(r.primary_path, std::vector<uint32_t>{1});
    EXPECT_EQ(r.hops, 0u);
    EXPECT_EQ(r.path_length, 0.0);
    EXPECT_FALSE(r.has_bottleneck);
}

TEST(PhysarumTest, InvalidLengthsAreRefused) {
    for (float bad : {-1.0f, std::numeric_limits<float>::quiet_NaN(),
                      std::numeric_limits<float>::infinity()}) {
        auto g = chain({1, bad, 1});
        EXPECT_EQ(solve_checked(g, 0, 3).status, PathStatus::InvalidInput) << bad;
    }
}

TEST(PhysarumTest, InvalidConfigIsRefused) {
    auto g = chain({1});
    PhysarumConfig cfg;
    cfg.eta = 0.0;
    EXPECT_EQ(solve_checked(g, 0, 1, cfg).status, PathStatus::InvalidInput);
    cfg = {};
    cfg.d_min = 3.0;  // above d_max
    EXPECT_EQ(solve_checked(g, 0, 1, cfg).status, PathStatus::InvalidInput);
}

// ---- T02: zero lengths and unit flow --------------------------------------------

TEST(PhysarumTest, ZeroLengthPairHasNoNonfiniteStateOrSentinel) {
    auto g = chain({0});
    const auto r = solve_checked(g, 0, 1);
    EXPECT_EQ(r.status, PathStatus::Found);
    EXPECT_EQ(r.primary_path, (std::vector<uint32_t>{0, 1}));
    EXPECT_EQ(r.hops, 1u);
    EXPECT_EQ(r.path_length, 0.0);
    EXPECT_FALSE(r.has_bottleneck);
    EXPECT_EQ(r.path_conductivity, 0.0f);  // not FLT_MAX, not NaN
}

TEST(PhysarumTest, DirectUnitFlowIsConservedAndTheFieldStaysAtOne) {
    // One positive edge: unit demand forces unit flow; from D0 = 1 the
    // update (1−η)·1 + η·1 stays at 1 (the regression against the old
    // fixed-pressure growth to ~5,529 after 100 updates).
    auto g = chain({1});
    const auto r = solve_checked(g, 0, 1);
    ASSERT_EQ(r.status, PathStatus::Found);
    EXPECT_TRUE(r.converged);
    EXPECT_TRUE(r.has_bottleneck);
    EXPECT_FLOAT_EQ(r.path_conductivity, 1.0f);
    EXPECT_FLOAT_EQ(field_at(r, g, 0, 1), 1.0f);
    EXPECT_FLOAT_EQ(field_at(r, g, 1, 0), 1.0f);
    EXPECT_EQ(r.clipped, 0u);
}

TEST(PhysarumTest, ZeroLengthComponentsAreContractedAndExpanded) {
    // 0 =0= 1 =0= 2 --1-- 3 =0= 4
    auto g = chain({0, 0, 1, 0});
    const auto r = solve_checked(g, 0, 4);
    ASSERT_EQ(r.status, PathStatus::Found);
    EXPECT_EQ(r.primary_path, (std::vector<uint32_t>{0, 1, 2, 3, 4}));
    EXPECT_EQ(r.hops, 4u);
    EXPECT_DOUBLE_EQ(r.path_length, 1.0);
}

TEST(PhysarumTest, TinyPositiveLengthsStayFinite) {
    auto g = chain({1e-9f, 1.0f, 1e-9f});
    const auto r = solve_checked(g, 0, 3);
    EXPECT_EQ(r.status, PathStatus::Found);
}

// ---- Structure ---------------------------------------------------------------------------

TEST(PhysarumTest, SeriesChainHasAdditiveResistance) {
    // Lengths 1, 2, 3 scale by their median (2): resistances 0.5, 1, 1.5.
    // At D = 1 the unit flow needs a source pressure equal to their sum.
    auto g = chain({1, 2, 3});
    const auto r = solve_checked(g, 0, 3);
    ASSERT_EQ(r.status, PathStatus::Found);
    EXPECT_EQ(r.primary_path, (std::vector<uint32_t>{0, 1, 2, 3}));
    EXPECT_DOUBLE_EQ(r.path_length, 6.0);
    EXPECT_NEAR(r.pressures[0], 3.0f, 1e-5f);
    EXPECT_NEAR(r.pressures[1], 2.5f, 1e-5f);
    EXPECT_NEAR(r.pressures[2], 1.5f, 1e-5f);
    EXPECT_EQ(r.pressures[3], 0.0f);
}

TEST(PhysarumTest, ParallelPairConvergesOnTheShorterBranch) {
    // Direct 0-1 (length 1) against 0-2-1 (length 2): the initial field
    // splits the unit flow 2:1; the adaptation then starves the long branch.
    Graph g(3);
    g.add_edge(0, 1, 1.0f, 1.0f, EdgeType::Original, 1.0f);
    g.add_edge(0, 2, 1.0f, 1.0f, EdgeType::Original, 1.0f);
    g.add_edge(2, 1, 1.0f, 1.0f, EdgeType::Original, 1.0f);
    const auto r = solve_checked(g, 0, 1);
    ASSERT_EQ(r.status, PathStatus::Found);
    EXPECT_EQ(r.primary_path, (std::vector<uint32_t>{0, 1}));
    EXPECT_GT(field_at(r, g, 0, 1), 0.99f);
    EXPECT_LT(field_at(r, g, 0, 2), 0.01f);
}

TEST(PhysarumTest, BalancedDiamondKeepsSymmetricBranchesEqual) {
    auto g = diamond();
    const auto r = solve_checked(g, 0, 3);
    ASSERT_EQ(r.status, PathStatus::Found);
    EXPECT_FLOAT_EQ(field_at(r, g, 0, 1), field_at(r, g, 0, 2));
    EXPECT_FLOAT_EQ(field_at(r, g, 1, 3), field_at(r, g, 2, 3));
    EXPECT_NEAR(field_at(r, g, 0, 1), 0.5f, 1e-5f);
    EXPECT_EQ(r.hops, 2u);
    // Deterministic: the same answer every time.
    EXPECT_EQ(solve_checked(g, 0, 3).primary_path, r.primary_path);
}

TEST(PhysarumTest, UnbalancedDiamondPicksTheShortBranch) {
    auto g = diamond(1.0f, 3.0f);
    const auto r = solve_checked(g, 0, 3);
    ASSERT_EQ(r.status, PathStatus::Found);
    EXPECT_EQ(r.primary_path, (std::vector<uint32_t>{0, 1, 3}));
    EXPECT_DOUBLE_EQ(r.path_length, 2.0);
}

TEST(PhysarumTest, InputOrderPermutationGivesTheSameRoute) {
    // Relabel the unbalanced diamond (perm maps old → new id).
    const std::vector<uint32_t> perm{3, 0, 2, 1};
    Graph g(4);
    auto add = [&](uint32_t a, uint32_t b, float len) {
        g.add_edge(perm[a], perm[b], 1.0f, len, EdgeType::Original, 1.0f);
    };
    add(2, 3, 3.0f);
    add(0, 2, 3.0f);
    add(1, 3, 1.0f);
    add(0, 1, 1.0f);
    const auto r = solve_checked(g, perm[0], perm[3]);
    ASSERT_EQ(r.status, PathStatus::Found);
    EXPECT_EQ(r.primary_path, (std::vector<uint32_t>{perm[0], perm[1], perm[3]}));
}

TEST(PhysarumTest, UnreachableSinkIsNoPathWithoutAField) {
    Graph g(4);
    g.add_edge(0, 1, 1.0f, 1.0f, EdgeType::Original, 1.0f);
    g.add_edge(2, 3, 1.0f, 1.0f, EdgeType::Original, 1.0f);
    const auto r = solve_checked(g, 0, 3);
    EXPECT_EQ(r.status, PathStatus::NoPath);
    EXPECT_TRUE(r.pressures.empty());
    EXPECT_FALSE(r.detail.empty());
}

TEST(PhysarumTest, OneSidedLinkStillProjects) {
    Graph g(3);
    g.add_directed_edge(0, 1, 1.0f, 1.0f, EdgeType::Manual, 1.0f);
    g.add_directed_edge(2, 1, 1.0f, 1.0f, EdgeType::Manual, 1.0f);
    const auto r = solve_checked(g, 0, 2);
    ASSERT_EQ(r.status, PathStatus::Found);
    EXPECT_EQ(r.primary_path, (std::vector<uint32_t>{0, 1, 2}));
}

TEST(PhysarumTest, TwoSourcesSplitTheDemand) {
    // 0 - 2 - 4 and 1 - 3 - 4: both sources reach sink 4.
    Graph g(5);
    g.add_edge(0, 2, 1.0f, 1.0f, EdgeType::Original, 1.0f);
    g.add_edge(2, 4, 1.0f, 1.0f, EdgeType::Original, 1.0f);
    g.add_edge(1, 3, 1.0f, 2.0f, EdgeType::Original, 1.0f);
    g.add_edge(3, 4, 1.0f, 2.0f, EdgeType::Original, 1.0f);
    const auto before = dump(g);
    const auto r = PhysarumSolver().solve_multi(g, {0, 1}, 4);
    EXPECT_EQ(dump(g), before);
    ASSERT_EQ(r.status, PathStatus::Found);
    EXPECT_LE(r.conservation_error, 1e-8);
    EXPECT_NEAR(field_at(r, g, 2, 4), 0.5f, 1e-5f);
    EXPECT_NEAR(field_at(r, g, 3, 4), 0.5f, 1e-5f);
    EXPECT_EQ(r.primary_path, (std::vector<uint32_t>{0, 2, 4}));  // cheaper
}

TEST(PhysarumTest, MultiSourceExcludesUnreachableSources) {
    Graph g(4);
    g.add_edge(0, 1, 1.0f, 1.0f, EdgeType::Original, 1.0f);
    const auto r = PhysarumSolver().solve_multi(g, {0, 3}, 1);
    ASSERT_EQ(r.status, PathStatus::Found);
    EXPECT_NE(r.detail.find("3"), std::string::npos);
    EXPECT_EQ(PhysarumSolver().solve_multi(g, {}, 1).status,
              PathStatus::InvalidInput);
}

TEST(PhysarumTest, IterationCapWithoutConvergenceReturnsNoRoute) {
    auto g = diamond(1.0f, 1.5f);
    PhysarumConfig cfg;
    cfg.iterations = 2;
    const auto r = solve_checked(g, 0, 3, cfg);
    EXPECT_EQ(r.status, PathStatus::NotConverged);
    EXPECT_TRUE(r.pressures.empty());
    EXPECT_TRUE(r.edge_conductivity.empty());
}

TEST(PhysarumTest, GridFindsAShortestLengthRoute) {
    Graph g(9);
    for (uint32_t r = 0; r < 3; ++r)
        for (uint32_t c = 0; c < 2; ++c)
            g.add_edge(r * 3 + c, r * 3 + c + 1, 1.0f, 1.0f, EdgeType::Original, 1.0f);
    for (uint32_t r = 0; r < 2; ++r)
        for (uint32_t c = 0; c < 3; ++c)
            g.add_edge(r * 3 + c, (r + 1) * 3 + c, 1.0f, 1.0f, EdgeType::Original, 1.0f);
    const auto r = solve_checked(g, 0, 8);
    ASSERT_EQ(r.status, PathStatus::Found);
    EXPECT_EQ(r.hops, 4u);
    EXPECT_DOUBLE_EQ(r.path_length, 4.0);
}

TEST(PhysarumTest, StatusNamesAreStable) {
    EXPECT_STREQ(path_status_name(PathStatus::Found), "found");
    EXPECT_STREQ(path_status_name(PathStatus::NoPath), "no_path");
    EXPECT_STREQ(path_status_name(PathStatus::NumericalFailure), "numerical_failure");
}

// ---- Event log (viz spec §5.5): only complete answers are recorded ---------------

TEST(PhysarumTest, FoundRouteRecordsOneCompletionEvent) {
    auto g = chain({1, 1, 1, 1});
    EventLog log;
    const auto r = PhysarumSolver().solve(g, 0, 4, &log);
    ASSERT_EQ(log.events().size(), 1u);
    const auto& ev = log.events()[0];
    EXPECT_EQ(ev.type, EventType::PhysarumSolveCompleted);
    EXPECT_EQ(ev.source, 0u);
    EXPECT_EQ(ev.target, 4u);
    EXPECT_FLOAT_EQ(ev.value, r.path_conductivity);
}

TEST(PhysarumTest, NoPathRecordsWithZeroValue) {
    Graph g(4);
    g.add_edge(0, 1, 1.0f, 1.0f, EdgeType::Original, 1.0f);
    EventLog log;
    (void)PhysarumSolver().solve(g, 0, 3, &log);
    ASSERT_EQ(log.events().size(), 1u);
    EXPECT_FLOAT_EQ(log.events()[0].value, 0.0f);
}

TEST(PhysarumTest, RejectionsAndFailuresRecordNothing) {
    EventLog log;
    Graph empty;
    (void)PhysarumSolver().solve(empty, 0, 1, &log);
    auto g = diamond(1.0f, 1.5f);
    (void)PhysarumSolver().solve(g, 2, 2, &log);
    PhysarumConfig cfg;
    cfg.iterations = 2;
    (void)PhysarumSolver(cfg).solve(g, 0, 3, &log);
    EXPECT_TRUE(log.events().empty());
}
