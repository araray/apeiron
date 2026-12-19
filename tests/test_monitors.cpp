// tests/test_monitors.cpp — graph-evolution monitors (spec Part 10).
#include "apeiron/systems/Monitors.hpp"

#include <gtest/gtest.h>

#include <cmath>
#include <limits>

using namespace apeiron;
using systems::GraphMonitors;
using systems::monitor_signals;

namespace {

core::Graph graph(uint32_t n, std::initializer_list<std::pair<uint32_t, uint32_t>> edges) {
    core::Graph g(n);
    for (const auto& [a, b] : edges) {
        g.add_edge(a, b, 1.0f, 1.0f, core::EdgeType::Original);
        g.add_edge(b, a, 1.0f, 1.0f, core::EdgeType::Original);
    }
    return g;
}

const auto kNoFamily = [](uint32_t) -> std::optional<std::string> { return std::nullopt; };

std::vector<std::string> names(const std::vector<systems::MonitorSignal>& s) {
    std::vector<std::string> out;
    for (const auto& x : s) out.push_back(x.name);
    return out;
}

}  // namespace

TEST(Monitors, AStarIsUnequalAPathLessAndIsolatesAreTheirOwnComponents) {
    // Star 0–1, 0–2, 0–3, plus isolated 4. Degrees 3,1,1,1,0.
    const auto star = systems::graph_monitors(graph(5, {{0, 1}, {0, 2}, {0, 3}}), kNoFamily);
    EXPECT_EQ(star.nodes, 5u);
    EXPECT_EQ(star.relations, 3u);  // each pair once, though stored both ways
    EXPECT_DOUBLE_EQ(star.density, 3.0 / 10.0);
    EXPECT_EQ(star.isolates, 1u);
    EXPECT_EQ(star.components, 2u);
    // Gini of 0,1,1,1,3: sum (2i-6) x_i / (5*6) = (-4*0 -2*1 +0*1 +2*1 +4*3)/30.
    EXPECT_NEAR(star.degree_gini, 12.0 / 30.0, 1e-12);
    // Shares 3/6, 1/6 ×3: entropy = 0.5·1 + 3·(1/6)·log2 6.
    EXPECT_NEAR(star.degree_entropy, 0.5 + 0.5 * std::log2(6.0), 1e-12);
    EXPECT_FALSE(star.cross_family_share);
    // A regular cycle is perfectly equal.
    const auto ring = systems::graph_monitors(graph(4, {{0, 1}, {1, 2}, {2, 3}, {3, 0}}), kNoFamily);
    EXPECT_NEAR(ring.degree_gini, 0.0, 1e-12);
    EXPECT_NEAR(ring.degree_entropy, 2.0, 1e-12);
    EXPECT_EQ(ring.components, 1u);
    EXPECT_EQ(ring.isolates, 0u);
    // No relations, one row: nothing divides by zero.
    const auto lone = systems::graph_monitors(core::Graph(1), kNoFamily);
    EXPECT_EQ(lone.density, 0.0);
    EXPECT_EQ(lone.degree_gini, 0.0);
    EXPECT_EQ(lone.components, 1u);
}

TEST(Monitors, LoopsSkippedRowsAndFamiliesAreCountedAsDeclared) {
    auto g = graph(4, {{0, 1}, {1, 2}, {2, 3}});
    g.add_edge(2, 2, 1.0f, 1.0f, core::EdgeType::Original);  // a loop is no relation
    // Families: 0,1 → A; 2 → B; 3 unknown.
    const auto fam = [](uint32_t v) -> std::optional<std::string> {
        if (v <= 1) return std::string("A");
        if (v == 2) return std::string("B");
        return std::nullopt;
    };
    auto m = systems::graph_monitors(g, fam);
    EXPECT_EQ(m.relations, 3u);
    // Known on both ends: 0–1 (same), 1–2 (cross); 2–3 has an unknown end.
    ASSERT_TRUE(m.cross_family_share);
    EXPECT_DOUBLE_EQ(*m.cross_family_share, 0.5);
    // Skipping row 1 drops its relations and the row itself.
    m = systems::graph_monitors(g, fam, [](uint32_t v) { return v == 1; });
    EXPECT_EQ(m.nodes, 3u);
    EXPECT_EQ(m.relations, 1u);
    EXPECT_EQ(m.isolates, 1u);  // row 0
    EXPECT_EQ(m.components, 2u);
    EXPECT_FALSE(m.cross_family_share);  // 2–3 has an unknown end
}

TEST(Monitors, NonFiniteValuesAreCountedPerHalfEdge) {
    auto g = graph(3, {{0, 1}, {1, 2}});
    EXPECT_EQ(systems::graph_monitors(g, kNoFamily).nonfinite, 0u);
    int k = 0;
    g.for_each_edge_mut([&](uint32_t, core::HalfEdge& e) {
        if (k == 0) e.weight = std::numeric_limits<float>::quiet_NaN();
        if (k == 1) e.length = std::numeric_limits<float>::infinity();
        if (k == 2) e.conductivity = -std::numeric_limits<float>::infinity();
        ++k;
    });
    const auto m = systems::graph_monitors(g, kNoFamily);
    EXPECT_EQ(m.nonfinite, 3u);
    EXPECT_EQ(names(systems::monitor_signals(m, std::nullopt)), std::vector<std::string>{"nonfinite_weights"});
}

TEST(Monitors, SignalsFollowThePart10Table) {
    GraphMonitors base;
    base.density = 0.2;
    base.isolates = 1;
    base.cross_family_share = 0.8;
    GraphMonitors now = base;
    EXPECT_TRUE(monitor_signals(now, base).empty());
    // Denser and less diverse: redundant shortcuts. Either alone is not.
    now.density = 0.3;
    EXPECT_TRUE(monitor_signals(now, base).empty());
    now.cross_family_share = 0.6;
    EXPECT_EQ(names(monitor_signals(now, base)), std::vector<std::string>{"redundant_shortcuts"});
    now.density = 0.2;
    EXPECT_TRUE(monitor_signals(now, base).empty());
    // More isolates than the base: fragmentation; equal is not.
    now = base;
    now.isolates = 2;
    EXPECT_EQ(names(monitor_signals(now, base)), std::vector<std::string>{"fragmentation"});
    // Same-origin dominance needs no base; exactly half is not dominance.
    now = base;
    now.cross_family_share = 0.4;
    EXPECT_EQ(names(monitor_signals(now, std::nullopt)), std::vector<std::string>{"same_origin"});
    now.cross_family_share = 0.5;
    EXPECT_TRUE(monitor_signals(now, std::nullopt).empty());
    // Without a base, comparisons raise nothing.
    now = base;
    now.isolates = 9;
    now.density = 0.9;
    EXPECT_TRUE(monitor_signals(now, std::nullopt).empty());
    // Unknown diversity on either side is no evidence of a fall.
    now = base;
    now.density = 0.3;
    now.cross_family_share.reset();
    EXPECT_TRUE(monitor_signals(now, base).empty());
}
