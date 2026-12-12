// tests/test_physarum.cpp
// ============================================================================
// Apeiron — Physarum Solver Tests
// ============================================================================

#include "apeiron/core/EventLog.hpp"
#include "apeiron/core/Graph.hpp"
#include "apeiron/systems/PhysarumSolver.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <numeric>
#include <set>

using namespace apeiron::core;
using namespace apeiron::systems;

// ---- Helper: build common test graphs ---------------------------------------

/// Linear chain: 0 -- 1 -- 2 -- ... -- (n-1)
static Graph make_chain(uint32_t n) {
    Graph g(n);
    for (uint32_t i = 0; i + 1 < n; ++i) {
        g.add_edge(i, i + 1, 1.0f, 1.0f, EdgeType::Original, 1.0f);
    }
    return g;
}

/// Diamond: 0--1, 0--2, 1--3, 2--3 (two paths: 0→1→3 and 0→2→3)
static Graph make_diamond() {
    Graph g(4);
    g.add_edge(0, 1, 1.0f, 1.0f, EdgeType::Original, 1.0f);
    g.add_edge(0, 2, 1.0f, 1.0f, EdgeType::Original, 1.0f);
    g.add_edge(1, 3, 1.0f, 1.0f, EdgeType::Original, 1.0f);
    g.add_edge(2, 3, 1.0f, 1.0f, EdgeType::Original, 1.0f);
    return g;
}

/// Grid graph 3x3 (9 nodes, 12 edges)
static Graph make_grid_3x3() {
    Graph g(9);
    // Row connections
    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 2; ++c) {
            g.add_edge(r * 3 + c, r * 3 + c + 1, 1.0f, 1.0f,
                       EdgeType::Original, 1.0f);
        }
    }
    // Column connections
    for (int r = 0; r < 2; ++r) {
        for (int c = 0; c < 3; ++c) {
            g.add_edge(r * 3 + c, (r + 1) * 3 + c, 1.0f, 1.0f,
                       EdgeType::Original, 1.0f);
        }
    }
    return g;
}

// ---- Basic tests ------------------------------------------------------------

TEST(PhysarumTest, EmptyGraph) {
    Graph g;
    PhysarumSolver solver;
    auto result = solver.solve(g, 0, 1);

    EXPECT_TRUE(result.primary_path.empty());
    EXPECT_EQ(result.iterations_done, 0u);
}

TEST(PhysarumTest, SourceEqualsSink) {
    auto g = make_chain(3);
    PhysarumSolver solver;
    auto result = solver.solve(g, 1, 1);

    EXPECT_TRUE(result.primary_path.empty());
}

TEST(PhysarumTest, SourceOutOfRange) {
    auto g = make_chain(3);
    PhysarumSolver solver;
    auto result = solver.solve(g, 99, 0);

    EXPECT_TRUE(result.primary_path.empty());
}

// ---- Chain graph tests ------------------------------------------------------

TEST(PhysarumTest, Chain_FindsPath) {
    auto g = make_chain(5); // 0-1-2-3-4
    PhysarumConfig cfg;
    cfg.iterations = 50;
    cfg.relaxation_sweeps = 10;

    PhysarumSolver solver(cfg);
    auto result = solver.solve(g, 0, 4);

    ASSERT_FALSE(result.primary_path.empty());
    EXPECT_EQ(result.primary_path.front(), 0u);
    EXPECT_EQ(result.primary_path.back(), 4u);
    EXPECT_EQ(result.primary_path.size(), 5u);
    EXPECT_GT(result.path_conductivity, 0.0f);
}

TEST(PhysarumTest, Chain_PressureMonotonic) {
    auto g = make_chain(5);
    PhysarumConfig cfg;
    cfg.iterations = 100;
    cfg.relaxation_sweeps = 10;

    PhysarumSolver solver(cfg);
    auto result = solver.solve(g, 0, 4);

    // Pressure should be monotonically decreasing from source to sink
    EXPECT_FLOAT_EQ(result.pressures[0], cfg.pressure_src);
    EXPECT_FLOAT_EQ(result.pressures[4], cfg.pressure_sink);
    for (uint32_t i = 0; i + 1 < 5; ++i) {
        EXPECT_GE(result.pressures[i], result.pressures[i + 1])
            << "Pressure should be monotonically decreasing at node " << i;
    }
}

TEST(PhysarumTest, Chain_IterationsReported) {
    auto g = make_chain(3);
    PhysarumConfig cfg;
    cfg.iterations = 42;

    PhysarumSolver solver(cfg);
    auto result = solver.solve(g, 0, 2);

    EXPECT_EQ(result.iterations_done, 42u);
}

// ---- Diamond graph tests ----------------------------------------------------

TEST(PhysarumTest, Diamond_FindsPath) {
    auto g = make_diamond(); // 0→{1,2}→3
    PhysarumConfig cfg;
    cfg.iterations = 100;
    cfg.relaxation_sweeps = 10;

    PhysarumSolver solver(cfg);
    auto result = solver.solve(g, 0, 3);

    ASSERT_FALSE(result.primary_path.empty());
    EXPECT_EQ(result.primary_path.front(), 0u);
    EXPECT_EQ(result.primary_path.back(), 3u);
    // Path should go through either node 1 or node 2
    EXPECT_EQ(result.primary_path.size(), 3u);
}

TEST(PhysarumTest, Diamond_AsymmetricWeights) {
    // Make one path shorter (lower length = higher conductance)
    auto g = make_diamond();
    // Override: path through 1 has length 0.5 (fast), path through 2 has length 2.0 (slow)
    g.add_edge(0, 1, 1.0f, 0.5f, EdgeType::Original, 1.0f);
    g.add_edge(1, 3, 1.0f, 0.5f, EdgeType::Original, 1.0f);
    g.add_edge(0, 2, 1.0f, 2.0f, EdgeType::Original, 1.0f);
    g.add_edge(2, 3, 1.0f, 2.0f, EdgeType::Original, 1.0f);

    PhysarumConfig cfg;
    cfg.iterations = 200;
    cfg.relaxation_sweeps = 10;
    cfg.decay_rate = 0.2f;

    PhysarumSolver solver(cfg);
    auto result = solver.solve(g, 0, 3);

    ASSERT_FALSE(result.primary_path.empty());
    EXPECT_EQ(result.primary_path.front(), 0u);
    EXPECT_EQ(result.primary_path.back(), 3u);

    // The solver should prefer the shorter path (through node 1)
    ASSERT_EQ(result.primary_path.size(), 3u);
    EXPECT_EQ(result.primary_path[1], 1u);
}

// ---- Dead-end trap regression -----------------------------------------------

TEST(PhysarumTest, DeadEndBranch_StillFindsPath) {
    // Corridor 0-1-2-3 (source 0, sink 3) with a dead-end tip 2-5. The tip
    // edge starts with a high conductivity and the corridor link 2-3 is
    // long (weak), so after a few iterations the tip still carries a much
    // higher conductivity than the corridor link. A pure
    // highest-conductivity walk steps into the tip and dead-ends there;
    // the pressure-guided walk must instead follow the pressure field down
    // to the sink.
    Graph g(6);
    g.add_edge(0, 1, 1.0f, 1.0f, EdgeType::Original, 1.0f);
    g.add_edge(1, 2, 1.0f, 1.0f, EdgeType::Original, 1.0f);
    g.add_edge(2, 3, 1.0f, 100.0f, EdgeType::Original, 1.0f); // weak corridor link
    g.add_edge(2, 5, 1.0f, 0.01f, EdgeType::Original, 100.0f); // strong dead-end tip

    PhysarumConfig cfg;
    cfg.iterations = 10;
    cfg.decay_rate = 0.3f;
    cfg.relaxation_sweeps = 10;

    PhysarumSolver solver(cfg);
    auto result = solver.solve(g, 0, 3);

    ASSERT_FALSE(result.primary_path.empty());
    EXPECT_EQ(result.primary_path.front(), 0u);
    EXPECT_EQ(result.primary_path.back(), 3u);
}

// ---- Grid tests -------------------------------------------------------------

TEST(PhysarumTest, Grid_FindsPath) {
    auto g = make_grid_3x3();
    PhysarumConfig cfg;
    cfg.iterations = 100;
    cfg.relaxation_sweeps = 10;

    PhysarumSolver solver(cfg);
    auto result = solver.solve(g, 0, 8); // Top-left to bottom-right

    ASSERT_FALSE(result.primary_path.empty());
    EXPECT_EQ(result.primary_path.front(), 0u);
    EXPECT_EQ(result.primary_path.back(), 8u);
    EXPECT_GE(result.primary_path.size(), 5u); // Minimum path length is 5
}

TEST(PhysarumTest, Grid_ConductivityAdaptation) {
    auto g = make_grid_3x3();
    PhysarumConfig cfg;
    cfg.iterations = 200;
    cfg.relaxation_sweeps = 10;
    cfg.decay_rate = 0.3f;

    PhysarumSolver solver(cfg);
    auto result = solver.solve(g, 0, 8);

    ASSERT_FALSE(result.primary_path.empty());

    // Collect conductivities of path edges vs non-path edges
    std::set<std::pair<uint32_t, uint32_t>> path_edges;
    for (std::size_t i = 0; i + 1 < result.primary_path.size(); ++i) {
        uint32_t u = result.primary_path[i];
        uint32_t v = result.primary_path[i + 1];
        path_edges.insert({u, v});
        path_edges.insert({v, u});
    }

    float sum_path_cond = 0.0f;
    std::size_t count_path = 0;
    float sum_other_cond = 0.0f;
    std::size_t count_other = 0;

    g.for_each_edge([&](uint32_t src, const HalfEdge& e) {
        if (path_edges.count({src, e.target})) {
            sum_path_cond += e.conductivity;
            ++count_path;
        } else {
            sum_other_cond += e.conductivity;
            ++count_other;
        }
    });

    // Path edges should have higher average conductivity than non-path edges
    ASSERT_GT(count_path, 0u);
    ASSERT_GT(count_other, 0u);
    float avg_path = sum_path_cond / static_cast<float>(count_path);
    float avg_other = sum_other_cond / static_cast<float>(count_other);
    EXPECT_GT(avg_path, avg_other)
        << "Path edges (avg=" << avg_path
        << ") should have higher conductivity than non-path edges (avg="
        << avg_other << ")";
}

// ---- Disconnected graph tests -----------------------------------------------

TEST(PhysarumTest, DisconnectedGraph_NoPath) {
    Graph g(4);
    g.add_edge(0, 1);
    // Nodes 2 and 3 are isolated from 0, 1

    PhysarumConfig cfg;
    cfg.iterations = 50;

    PhysarumSolver solver(cfg);
    auto result = solver.solve(g, 0, 3);

    EXPECT_TRUE(result.primary_path.empty());
}

// ---- Alive edges count ------------------------------------------------------

TEST(PhysarumTest, AliveEdgesCount) {
    auto g = make_chain(5);
    PhysarumConfig cfg;
    cfg.iterations = 50;
    cfg.conductivity_threshold = 0.01f;

    PhysarumSolver solver(cfg);
    auto result = solver.solve(g, 0, 4);

    // All edges on the chain should be alive (they're all on the path)
    EXPECT_GT(result.alive_edges, 0u);
}

// ---- Multi-source solver ----------------------------------------------------

TEST(PhysarumTest, MultiSource_FindsPath) {
    // Star: 4 is center, 0,1,2,3 are tips
    Graph g(5);
    g.add_edge(0, 4, 1.0f, 1.0f, EdgeType::Original, 1.0f);
    g.add_edge(1, 4, 1.0f, 1.0f, EdgeType::Original, 1.0f);
    g.add_edge(2, 4, 1.0f, 1.0f, EdgeType::Original, 1.0f);
    g.add_edge(3, 4, 1.0f, 1.0f, EdgeType::Original, 1.0f);

    PhysarumConfig cfg;
    cfg.iterations = 50;
    cfg.relaxation_sweeps = 10;

    PhysarumSolver solver(cfg);
    auto result = solver.solve_multi(g, {0, 1, 2}, 3);

    ASSERT_FALSE(result.primary_path.empty());
    EXPECT_EQ(result.primary_path.back(), 3u);
}

TEST(PhysarumTest, MultiSource_EmptySources) {
    auto g = make_chain(3);
    PhysarumSolver solver;
    auto result = solver.solve_multi(g, {}, 2);

    EXPECT_TRUE(result.primary_path.empty());
}

// ---- Configuration ----------------------------------------------------------

TEST(PhysarumTest, ConfigDefaults) {
    PhysarumConfig cfg;
    EXPECT_EQ(cfg.iterations, 100u);
    EXPECT_GT(cfg.decay_rate, 0.0f);
    EXPECT_GT(cfg.adapt_rate, 0.0f);
    EXPECT_GT(cfg.pressure_src, cfg.pressure_sink);
}

TEST(PhysarumTest, ConfigAccessor) {
    PhysarumConfig cfg;
    cfg.iterations = 42;
    PhysarumSolver solver(cfg);
    EXPECT_EQ(solver.config().iterations, 42u);
}

// ---- Primary path edge tagging ----------------------------------------------

TEST(PhysarumTest, PrimaryPathEdgesTaggedPhysarum) {
    // Chain 0-1-2-3 where edge 0-1 carries HNSW provenance: it must keep
    // its type, while the Original edges on the path become Physarum.
    Graph g(4);
    g.add_edge(0, 1, 1.0f, 1.0f, EdgeType::HNSW, 1.0f);
    g.add_edge(1, 2, 1.0f, 1.0f, EdgeType::Original, 1.0f);
    g.add_edge(2, 3, 1.0f, 1.0f, EdgeType::Original, 1.0f);

    PhysarumConfig cfg;
    cfg.iterations = 50;
    PhysarumSolver solver(cfg);
    auto result = solver.solve(g, 0, 3);

    ASSERT_FALSE(result.primary_path.empty());

    auto type_between = [&g](uint32_t u, uint32_t v) -> EdgeType {
        for (const auto& e : g.neighbors(u)) {
            if (e.target == v)
                return e.type;
        }
        return EdgeType::Original; // Unreachable in this test
    };

    // Both half-edges of each on-path Original edge are re-tagged ...
    EXPECT_EQ(type_between(1, 2), EdgeType::Physarum);
    EXPECT_EQ(type_between(2, 1), EdgeType::Physarum);
    EXPECT_EQ(type_between(2, 3), EdgeType::Physarum);
    EXPECT_EQ(type_between(3, 2), EdgeType::Physarum);
    // ... while HNSW edges keep their vector-space provenance.
    EXPECT_EQ(type_between(0, 1), EdgeType::HNSW);
    EXPECT_EQ(type_between(1, 0), EdgeType::HNSW);
}

TEST(PhysarumTest, EdgeTaggingCoversExactlyPathEdges) {
    // Diamond: whichever branch the walk takes, exactly the path edges
    // become Physarum and the off-path branch edges stay Original.
    auto g = make_diamond();
    PhysarumConfig cfg;
    cfg.iterations = 100;
    cfg.relaxation_sweeps = 10;

    PhysarumSolver solver(cfg);
    auto result = solver.solve(g, 0, 3);

    ASSERT_FALSE(result.primary_path.empty());

    std::set<std::pair<uint32_t, uint32_t>> path_edges;
    for (std::size_t i = 0; i + 1 < result.primary_path.size(); ++i) {
        uint32_t u = result.primary_path[i];
        uint32_t v = result.primary_path[i + 1];
        path_edges.insert({u, v});
        path_edges.insert({v, u});
    }
    ASSERT_EQ(path_edges.size(), 4u); // 2 undirected edges, both directions

    g.for_each_edge([&](uint32_t src, const HalfEdge& e) {
        bool on_path = path_edges.count({src, e.target}) > 0;
        if (on_path) {
            EXPECT_EQ(e.type, EdgeType::Physarum);
        } else {
            EXPECT_EQ(e.type, EdgeType::Original);
        }
    });
}

// ---- Edge conductivity preservation -----------------------------------------

TEST(PhysarumTest, ConductivityModifiedInPlace) {
    auto g = make_chain(3);

    // Record original conductivities
    float orig_01 = g.neighbors(0)[0].conductivity;

    PhysarumConfig cfg;
    cfg.iterations = 50;
    PhysarumSolver solver(cfg);
    [[maybe_unused]] auto result = solver.solve(g, 0, 2);

    // Conductivities should have changed
    float new_01 = g.neighbors(0)[0].conductivity;
    EXPECT_NE(new_01, orig_01);
}

// ---- Event log recording (viz spec §5.5) ------------------------------------

TEST(PhysarumTest, Solve_RecordsCompletionEvent) {
    auto g = make_chain(5);
    PhysarumConfig cfg; cfg.iterations = 50; cfg.relaxation_sweeps = 10;
    EventLog log;
    PhysarumSolver solver(cfg);
    auto result = solver.solve(g, 0, 4, &log);
    ASSERT_EQ(log.events().size(), 1u);
    const auto& ev = log.events()[0];
    EXPECT_EQ(ev.type, EventType::PhysarumSolveCompleted);
    EXPECT_EQ(ev.source, 0u); EXPECT_EQ(ev.target, 4u);
    EXPECT_FLOAT_EQ(ev.value, result.path_conductivity);
    EXPECT_EQ(ev.edge_type, 0u);
    EXPECT_GT(ev.timestamp, std::uint64_t{0});
}

TEST(PhysarumTest, Solve_TrivialRejectionRecordsNothing) {
    Graph g;  // empty graph → early return, no event
    EventLog log;
    PhysarumSolver solver;
    [[maybe_unused]] auto result = solver.solve(g, 0, 1, &log);
    EXPECT_TRUE(log.events().empty());
}

TEST(PhysarumTest, Solve_NoPathStillRecords) {
    Graph g(4);  // 0-1 connected; 2,3 isolated → solve runs, finds no path
    g.add_edge(0, 1, 1.0f, 1.0f, EdgeType::Original, 1.0f);
    PhysarumConfig cfg; cfg.iterations = 10;
    EventLog log;
    PhysarumSolver solver(cfg);
    auto result = solver.solve(g, 0, 3, &log);
    EXPECT_TRUE(result.primary_path.empty());
    ASSERT_EQ(log.events().size(), 1u);
    EXPECT_FLOAT_EQ(log.events()[0].value, 0.0f);
}
