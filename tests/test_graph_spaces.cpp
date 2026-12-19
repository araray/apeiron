// Graph-space distance matrices for persistent homology (spec v1.1 TDA-01).

#include "apeiron/systems/GraphSpaces.hpp"

#include <gtest/gtest.h>

#include <cmath>
#include <limits>

using namespace apeiron;

namespace {
const auto kNone = [](uint32_t) { return false; };
}

TEST(GraphDistanceMatrix, ShortestPathsComponentsAndBlockedRows) {
    // 0 -1- 1 -2- 2, a shortcut 0 -5- 2, and 3 alone.
    core::Graph g(4);
    g.add_edge(0, 1, 1.0f, 1.0f);
    g.add_edge(1, 2, 1.0f, 2.0f);
    g.add_edge(0, 2, 1.0f, 5.0f);
    const std::vector<uint32_t> rows{0, 2, 3};
    auto m = systems::graph_distance_matrix(g, rows, kNone);
    ASSERT_TRUE(m.has_value());
    EXPECT_FLOAT_EQ(m->d[0 * 3 + 1], 3.0f);  // via 1, cheaper than the shortcut
    EXPECT_FLOAT_EQ(m->d[1 * 3 + 0], 3.0f);
    EXPECT_TRUE(std::isinf(m->d[0 * 3 + 2]));  // 3 is another component: never joined
    EXPECT_EQ(m->unreachable, 2u);
    // Blocking row 1 forces the shortcut; a path never passes a blocked row.
    m = systems::graph_distance_matrix(g, rows, [](uint32_t n) { return n == 1; });
    EXPECT_FLOAT_EQ(m->d[0 * 3 + 1], 5.0f);
}

TEST(GraphDistanceMatrix, ADirectedPairTakesTheShorterDirection) {
    core::Graph g(2);
    g.add_directed_edge(1, 0, 1.0f, 4.0f);  // only 1 -> 0: row 0 cannot reach row 1
    const auto m = systems::graph_distance_matrix(g, {0, 1}, kNone);
    ASSERT_TRUE(m.has_value());
    EXPECT_FLOAT_EQ(m->d[1], 4.0f);
    EXPECT_FLOAT_EQ(m->d[2], 4.0f);
}

TEST(FlagMatrix, OnlyRelationsJoinAndBadLengthsAreRefused) {
    core::Graph g(3);
    g.add_edge(0, 1, 1.0f, 2.0f);
    g.add_edge(1, 2, 1.0f, 3.0f);
    const auto m = systems::flag_matrix(g, {0, 1, 2});
    ASSERT_TRUE(m.has_value());
    EXPECT_FLOAT_EQ(m->d[0 * 3 + 1], 2.0f);
    EXPECT_FLOAT_EQ(m->d[1 * 3 + 2], 3.0f);
    EXPECT_TRUE(std::isinf(m->d[0 * 3 + 2]));  // no relation: absent, not a long edge
    EXPECT_EQ(m->arcs, 4u);
    core::Graph bad(2);
    bad.add_edge(0, 1, 1.0f, -1.0f);
    EXPECT_FALSE(systems::flag_matrix(bad, {0, 1}).has_value());
    EXPECT_FALSE(systems::graph_distance_matrix(bad, {0, 1}, kNone).has_value());
    core::Graph inf(2);
    inf.add_edge(0, 1, 1.0f, std::numeric_limits<float>::infinity());
    EXPECT_FALSE(systems::graph_distance_matrix(inf, {0, 1}, kNone).has_value());
}

TEST(MaxminLandmarks, FarthestFirstAndCoverage) {
    const std::vector<double> x{0, 1, 2, 10};
    const auto from = [&](std::size_t i) {
        std::vector<double> d;
        for (const double v : x) d.push_back(std::abs(v - x[i]));
        return d;
    };
    double cover = -1;
    EXPECT_EQ(systems::maxmin_landmarks(4, 3, 0, from, &cover), (std::vector<std::size_t>{0, 3, 2}));
    EXPECT_DOUBLE_EQ(cover, 1.0);
    EXPECT_EQ(systems::maxmin_landmarks(4, 1, 1, from, &cover), (std::vector<std::size_t>{1}));
    EXPECT_DOUBLE_EQ(cover, 9.0);
    // Equal distances: the lower index wins.
    const std::vector<double> y{0, -5, 5};
    const auto from_y = [&](std::size_t i) {
        std::vector<double> d;
        for (const double v : y) d.push_back(std::abs(v - y[i]));
        return d;
    };
    EXPECT_EQ(systems::maxmin_landmarks(3, 2, 0, from_y), (std::vector<std::size_t>{0, 1}));
    // Duplicates: no landmark is chosen twice.
    const auto twin = [](std::size_t) { return std::vector<double>{0, 0}; };
    EXPECT_EQ(systems::maxmin_landmarks(2, 2, 0, twin, &cover).size(), 1u);
    // An unreachable candidate: infinite coverage until it is chosen.
    const auto apart = [](std::size_t i) {
        return i == 0 ? std::vector<double>{0, INFINITY} : std::vector<double>{INFINITY, 0};
    };
    EXPECT_EQ(systems::maxmin_landmarks(2, 2, 0, apart, &cover), (std::vector<std::size_t>{0, 1}));
    EXPECT_DOUBLE_EQ(cover, 0.0);
    EXPECT_EQ(systems::maxmin_landmarks(2, 1, 0, apart, &cover), (std::vector<std::size_t>{0}));
    EXPECT_TRUE(std::isinf(cover));
}
