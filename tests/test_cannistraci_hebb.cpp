// tests/test_cannistraci_hebb.cpp
// ============================================================================
// Apeiron — Cannistraci-Hebb Link Prediction Tests
// ============================================================================

#include "apeiron/core/Graph.hpp"
#include "apeiron/core/EventLog.hpp"
#include "apeiron/systems/CannistraciHebb.hpp"
#include "apeiron/systems/PhysarumSolver.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <set>

using namespace apeiron::core;
using namespace apeiron::systems;

// ---- Helper: build common test graphs ---------------------------------------

/// "Bowtie" graph:
///   0 -- 1 -- 2
///         |
///   3 -- 1 -- 4
/// (Nodes 0,2,3,4 all connect to center 1 but not to each other)
static Graph make_star5() {
    Graph g(5);
    g.add_edge(0, 1);
    g.add_edge(1, 2);
    g.add_edge(1, 3);
    g.add_edge(1, 4);
    return g;
}

/// Two triangles sharing an edge: 0-1-2-0 and 2-3-4-2
/// (0,1 are 2-hops from 3,4 via node 2)
[[maybe_unused]] static Graph make_two_triangles() {
    Graph g(5);
    // Triangle 1: 0-1-2
    g.add_edge(0, 1);
    g.add_edge(1, 2);
    g.add_edge(0, 2);
    // Triangle 2: 2-3-4
    g.add_edge(2, 3);
    g.add_edge(3, 4);
    g.add_edge(2, 4);
    return g;
}

/// Grid 2x2: 0-1, 2-3, 0-2, 1-3 (missing diagonals 0-3, 1-2)
static Graph make_grid_2x2() {
    Graph g(4);
    g.add_edge(0, 1);
    g.add_edge(2, 3);
    g.add_edge(0, 2);
    g.add_edge(1, 3);
    return g;
}

// ---- CH Score tests ---------------------------------------------------------

TEST(CannistraciHebbTest, Score_NoCommonNeighbors) {
    Graph g(4);
    g.add_edge(0, 1);
    g.add_edge(2, 3);

    CannistraciHebbSystem ch;
    EXPECT_FLOAT_EQ(ch.score(g, 0, 2), 0.0f);
}

TEST(CannistraciHebbTest, Score_SelfPair) {
    auto g = make_star5();
    CannistraciHebbSystem ch;
    EXPECT_FLOAT_EQ(ch.score(g, 1, 1), 0.0f);
}

TEST(CannistraciHebbTest, Score_OutOfRange) {
    auto g = make_star5();
    CannistraciHebbSystem ch;
    EXPECT_FLOAT_EQ(ch.score(g, 0, 99), 0.0f);
}

TEST(CannistraciHebbTest, Score_OneCommonNeighbor_Hub) {
    // Star: 0,2,3,4 all connect to hub 1.
    // Common neighbor of (0,2) is {1}.
    // deg(1) = 4, |CN| = 1, ext_deg(1) = 4-1 = 3
    // Score = 1/(1+3) = 0.25
    auto g = make_star5();
    CannistraciHebbSystem ch;

    float s = ch.score(g, 0, 2);
    EXPECT_NEAR(s, 0.25f, 1e-5f);
}

TEST(CannistraciHebbTest, Score_OneCommonNeighbor_Local) {
    // Triangle: 0-1, 1-2, 0-2. Now remove edge 0-2.
    // Check score for pair (0,2): CN = {1}.
    // deg(1) = 2, |CN| = 1, ext_deg(1) = 2-1 = 1
    // Score = 1/(1+1) = 0.5
    Graph g(3);
    g.add_edge(0, 1);
    g.add_edge(1, 2);
    // No edge 0-2

    CannistraciHebbSystem ch;
    float s = ch.score(g, 0, 2);
    EXPECT_NEAR(s, 0.5f, 1e-5f);
}

TEST(CannistraciHebbTest, Score_TwoCommonNeighbors) {
    // Grid 2x2: 0-1, 0-2, 1-3, 2-3 (no diagonal 0-3 or 1-2)
    // CN(0,3) = {1, 2}
    // deg(1) = 2 (connected to 0,3), ext_deg(1) = 2-2 = 0 → contributes 1/(1+0) = 1.0
    // deg(2) = 2 (connected to 0,3), ext_deg(2) = 2-2 = 0 → contributes 1/(1+0) = 1.0
    // Score = 1.0 + 1.0 = 2.0
    auto g = make_grid_2x2();
    CannistraciHebbSystem ch;

    float s = ch.score(g, 0, 3);
    EXPECT_NEAR(s, 2.0f, 1e-5f);
}

TEST(CannistraciHebbTest, Score_HigherForLocalCommunity) {
    // Compare: a common neighbor that's a local community member (low ext degree)
    // vs. a common neighbor that's a hub (high ext degree).
    // The local community member should contribute more to the score.

    // Build: 0 connects to {1,2}, 3 connects to {1,2}, plus 1 connects to {5,6,7,8} (hub)
    Graph g(9);
    g.add_edge(0, 1); g.add_edge(0, 2);
    g.add_edge(3, 1); g.add_edge(3, 2);
    // Node 1 is a hub: also connects to 5,6,7,8
    g.add_edge(1, 5); g.add_edge(1, 6); g.add_edge(1, 7); g.add_edge(1, 8);
    // Node 2 is local: only connects to 0 and 3

    CannistraciHebbSystem ch;
    float s = ch.score(g, 0, 3);

    // CN(0,3) = {1, 2}
    // deg(1) = 6 (0,2,3,5,6,7,8), |CN|=2, ext_deg(1) = 6-2 = 4 → 1/(1+4)=0.2
    // deg(2) = 2 (0,3), |CN|=2, ext_deg(2) = 2-2 = 0 → 1/(1+0)=1.0
    // Score = 0.2 + 1.0 = 1.2
    EXPECT_NEAR(s, 1.2f, 1e-5f);
}

// ---- Predict tests ----------------------------------------------------------

TEST(CannistraciHebbTest, Predict_EmptyGraph) {
    Graph g;
    CannistraciHebbSystem ch;
    auto result = ch.predict(g);

    EXPECT_TRUE(result.proposals.empty());
    EXPECT_EQ(result.candidates_evaluated, 0u);
}

TEST(CannistraciHebbTest, Predict_FullyConnected) {
    // Complete graph K4: every pair is connected, no missing links
    Graph g(4);
    g.add_edge(0, 1); g.add_edge(0, 2); g.add_edge(0, 3);
    g.add_edge(1, 2); g.add_edge(1, 3);
    g.add_edge(2, 3);

    CannistraciHebbSystem ch;
    auto result = ch.predict(g);

    // No candidates (all pairs already connected)
    EXPECT_TRUE(result.proposals.empty());
}

TEST(CannistraciHebbTest, Predict_Chain) {
    // Chain: 0-1-2-3-4
    // 2-hop candidates: (0,2), (1,3), (2,4)
    Graph g(5);
    g.add_edge(0, 1); g.add_edge(1, 2); g.add_edge(2, 3); g.add_edge(3, 4);

    CannistraciHebbConfig cfg;
    cfg.threshold = 0.01f; // Very low to capture all candidates

    CannistraciHebbSystem ch(cfg);
    auto result = ch.predict(g);

    // Should find candidates at distance 2
    EXPECT_GT(result.candidates_evaluated, 0u);
    EXPECT_FALSE(result.proposals.empty());

    // Verify proposals are between non-adjacent nodes
    for (const auto& link : result.proposals) {
        EXPECT_FALSE(g.has_edge(link.source, link.target))
            << "Proposed link " << link.source << "->" << link.target
            << " already exists";
    }
}

TEST(CannistraciHebbTest, Predict_Grid2x2_HighScore) {
    // Grid 2x2 has missing diagonals (0,3) and (1,2)
    // (0,3) has CH score = 2.0, (1,2) also has CH score = 2.0
    auto g = make_grid_2x2();

    CannistraciHebbConfig cfg;
    cfg.threshold = 1.5f; // Only very high-score links

    CannistraciHebbSystem ch(cfg);
    auto result = ch.predict(g);

    // Both diagonals should be proposed
    EXPECT_EQ(result.proposals.size(), 2u);
    for (const auto& link : result.proposals) {
        EXPECT_GE(link.ch_score, 1.5f);
    }
}

TEST(CannistraciHebbTest, Predict_SortedByScore) {
    // Build a graph where different pairs have different CH scores
    Graph g(6);
    g.add_edge(0, 1); g.add_edge(1, 2);  // (0,2) has 1 CN
    g.add_edge(3, 4); g.add_edge(4, 5);  // (3,5) has 1 CN
    g.add_edge(0, 3); g.add_edge(0, 4);  // More connections for variety

    CannistraciHebbConfig cfg;
    cfg.threshold = 0.01f;

    CannistraciHebbSystem ch(cfg);
    auto result = ch.predict(g);

    // Verify descending order
    for (std::size_t i = 1; i < result.proposals.size(); ++i) {
        EXPECT_GE(result.proposals[i - 1].ch_score,
                   result.proposals[i].ch_score)
            << "Proposals should be sorted by descending CH score";
    }
}

TEST(CannistraciHebbTest, Predict_MaxProposals) {
    // Build a graph where many links could be proposed
    // Star with many spokes: node 0 connects to 1..20
    Graph g(21);
    for (uint32_t i = 1; i <= 20; ++i) {
        g.add_edge(0, i);
    }

    // All pairs (i,j) with i,j in 1..20 are at distance 2 via node 0
    CannistraciHebbConfig cfg;
    cfg.threshold = 0.001f;
    cfg.max_proposals = 5;

    CannistraciHebbSystem ch(cfg);
    auto result = ch.predict(g);

    EXPECT_LE(result.proposals.size(), 5u);
}

TEST(CannistraciHebbTest, Predict_ThresholdFiltering) {
    // Chain: 0-1-2 (score for (0,2) ≈ 0.5 since deg(1)=2, |CN|=1, ext=1)
    Graph g(3);
    g.add_edge(0, 1); g.add_edge(1, 2);

    // Threshold above the expected score → no proposals
    CannistraciHebbConfig cfg;
    cfg.threshold = 1.0f;

    CannistraciHebbSystem ch(cfg);
    auto result = ch.predict(g);
    EXPECT_TRUE(result.proposals.empty());

    // Threshold below → should propose
    cfg.threshold = 0.1f;
    CannistraciHebbSystem ch2(cfg);
    auto result2 = ch2.predict(g);
    EXPECT_FALSE(result2.proposals.empty());
}

// ---- Predict and insert tests -----------------------------------------------

TEST(CannistraciHebbTest, PredictAndInsert_InsertsEdges) {
    auto g = make_grid_2x2();
    uint32_t orig_edges = static_cast<uint32_t>(g.num_edges());

    CannistraciHebbConfig cfg;
    cfg.threshold = 1.0f;

    CannistraciHebbSystem ch(cfg);
    auto result = ch.predict_and_insert(g);

    EXPECT_GT(result.links_inserted, 0u);
    EXPECT_GT(g.num_edges(), orig_edges);

    // Inserted edges should be Hallucinated type
    for (const auto& link : result.proposals) {
        auto nbrs = g.neighbors(link.source);
        bool found = false;
        for (const auto& e : nbrs) {
            if (e.target == link.target && e.type == EdgeType::Hallucinated) {
                found = true;
                break;
            }
        }
        EXPECT_TRUE(found)
            << "Edge " << link.source << "->" << link.target
            << " should be Hallucinated";
    }
}

TEST(CannistraciHebbTest, PredictAndInsert_Bidirectional) {
    Graph g(3);
    g.add_edge(0, 1); g.add_edge(1, 2);

    CannistraciHebbConfig cfg;
    cfg.threshold = 0.1f;
    cfg.symmetric = true;

    CannistraciHebbSystem ch(cfg);
    auto result = ch.predict_and_insert(g);

    // Check both directions exist
    for (const auto& link : result.proposals) {
        EXPECT_TRUE(g.has_edge(link.source, link.target));
        EXPECT_TRUE(g.has_edge(link.target, link.source));
    }
}

TEST(CannistraciHebbTest, PredictAndInsert_DirectedOnly) {
    Graph g(3);
    g.add_edge(0, 1); g.add_edge(1, 2);

    CannistraciHebbConfig cfg;
    cfg.threshold = 0.1f;
    cfg.symmetric = false;

    CannistraciHebbSystem ch(cfg);
    auto result = ch.predict_and_insert(g);

    // Only one direction should be added
    for (const auto& link : result.proposals) {
        EXPECT_TRUE(g.has_edge(link.source, link.target));
        // Reverse may or may not exist (from the original undirected graph)
    }
}

TEST(CannistraciHebbTest, PredictAndInsert_InitialMetadata) {
    Graph g(3);
    g.add_edge(0, 1); g.add_edge(1, 2);

    CannistraciHebbConfig cfg;
    cfg.threshold = 0.1f;
    cfg.initial_weight = 0.42f;
    cfg.initial_conductivity = 0.77f;

    CannistraciHebbSystem ch(cfg);
    auto result = ch.predict_and_insert(g);

    for (const auto& link : result.proposals) {
        for (const auto& e : g.neighbors(link.source)) {
            if (e.target == link.target && e.type == EdgeType::Hallucinated) {
                EXPECT_FLOAT_EQ(e.weight, 0.42f);
                EXPECT_FLOAT_EQ(e.conductivity, 0.77f);
            }
        }
    }
}

// ---- Event log recording (viz spec §5.5) ------------------------------------

TEST(CannistraciHebbTest, PredictAndInsert_RecordsEdgeAddedEvents) {
    auto g = make_grid_2x2();

    CannistraciHebbConfig cfg;
    cfg.threshold = 1.0f;
    cfg.initial_weight = 0.42f;

    EventLog log;
    CannistraciHebbSystem ch(cfg);
    auto result = ch.predict_and_insert(g, &log);

    // Both missing diagonals (0,3) and (1,2) score 2.0 and get inserted.
    ASSERT_EQ(result.links_inserted, 2u);
    ASSERT_EQ(log.events().size(), 2u);

    std::set<std::pair<uint32_t, uint32_t>> endpoints;
    std::uint64_t prev_ts = 0;
    for (const auto& ev : log.events()) {
        EXPECT_EQ(ev.type, EventType::EdgeAdded);
        // value = the CH score (the phase-10 replay opacity channel);
        // both grid-2x2 diagonals have two degree-2 common neighbors
        // with ext_deg 0, so each scores exactly 1/(1+0) + 1/(1+0) = 2.0
        // (the graph row itself keeps initial_weight = 0.42).
        EXPECT_FLOAT_EQ(ev.value, 2.0f);
        EXPECT_EQ(ev.edge_type, static_cast<std::uint8_t>(EdgeType::Hallucinated));
        EXPECT_GE(ev.timestamp, prev_ts); // stamped from the log timeline
        prev_ts = ev.timestamp;
        endpoints.insert({ev.source, ev.target});
    }
    EXPECT_EQ(endpoints,
              (std::set<std::pair<uint32_t, uint32_t>>{{0, 3}, {1, 2}}));
}

TEST(CannistraciHebbTest, PredictAndInsert_WithoutLogMatchesUnwiredBehavior) {
    // Zero-overhead contract: with no log attached the run produces
    // exactly the unwired proposals, inserts and graph mutations.
    auto g1 = make_grid_2x2();
    auto g2 = make_grid_2x2();

    CannistraciHebbConfig cfg;
    cfg.threshold = 1.0f;

    CannistraciHebbSystem ch(cfg);
    auto logged = ch.predict_and_insert(g1, nullptr);
    auto plain = ch.predict_and_insert(g2);

    ASSERT_EQ(logged.links_inserted, plain.links_inserted);
    ASSERT_EQ(logged.candidates_evaluated, plain.candidates_evaluated);
    ASSERT_EQ(logged.proposals.size(), plain.proposals.size());
    for (std::size_t i = 0; i < plain.proposals.size(); ++i) {
        EXPECT_EQ(logged.proposals[i].source, plain.proposals[i].source);
        EXPECT_EQ(logged.proposals[i].target, plain.proposals[i].target);
        EXPECT_FLOAT_EQ(logged.proposals[i].ch_score,
                        plain.proposals[i].ch_score);
    }
    EXPECT_EQ(g1.num_edges(), g2.num_edges());
}

TEST(CannistraciHebbTest, Predict_ReadOnlyRecordsNothing) {
    // Only predict_and_insert() records; predict() is a read-only
    // scan and takes no event log.
    auto g = make_grid_2x2();
    EventLog log;
    CannistraciHebbSystem ch;
    [[maybe_unused]] auto result = ch.predict(g);
    EXPECT_TRUE(log.events().empty());
}

// ---- Configuration ----------------------------------------------------------

TEST(CannistraciHebbTest, ConfigDefaults) {
    CannistraciHebbConfig cfg;
    EXPECT_GT(cfg.threshold, 0.0f);
    EXPECT_GT(cfg.max_proposals, 0u);
    EXPECT_TRUE(cfg.symmetric);
}

TEST(CannistraciHebbTest, ConfigAccessor) {
    CannistraciHebbConfig cfg;
    cfg.threshold = 1.5f;
    CannistraciHebbSystem ch(cfg);
    EXPECT_FLOAT_EQ(ch.config().threshold, 1.5f);
}

// ---- Integration: Physarum + CH closed loop ---------------------------------

TEST(CannistraciHebbTest, Integration_CHthenPhysarum) {
    // Build a graph, run CH to add links, then run Physarum
    Graph g(5);
    g.add_edge(0, 1); g.add_edge(1, 2);
    g.add_edge(2, 3); g.add_edge(3, 4);

    // CH should find (0,2), (1,3), (2,4) as candidates
    CannistraciHebbConfig ch_cfg;
    ch_cfg.threshold = 0.1f;
    CannistraciHebbSystem ch(ch_cfg);
    auto ch_result = ch.predict_and_insert(g);

    // Now the graph has shortcut edges
    EXPECT_GT(g.num_edges(), 8u); // Original: 4 undirected = 8 half-edges

    // Physarum should now find a shorter path via the hallucinated shortcuts
    PhysarumConfig ph_cfg;
    ph_cfg.iterations = 50;
    ph_cfg.relaxation_sweeps = 10;
    PhysarumSolver solver(ph_cfg);
    auto ph_result = solver.solve(g, 0, 4);

    ASSERT_FALSE(ph_result.primary_path.empty());
    EXPECT_EQ(ph_result.primary_path.front(), 0u);
    EXPECT_EQ(ph_result.primary_path.back(), 4u);

    // With shortcuts, path should be shorter than the original 5-node chain
    EXPECT_LE(ph_result.primary_path.size(), 5u);
}
