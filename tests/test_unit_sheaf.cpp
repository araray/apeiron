// tests/test_unit_sheaf.cpp
// ============================================================================
// Unit-aware typed restriction maps (spec Part 13, STR-03; the worked
// comparison: 3,000 ms against 3 s leaves zero, against 5 s leaves 2).
// ============================================================================

#include "apeiron/systems/UnitSheaf.hpp"
#include "apeiron/core/Graph.hpp"

#include <gtest/gtest.h>

#include <cmath>
#include <limits>
#include <string>
#include <vector>

using namespace apeiron::systems;
using apeiron::core::EdgeType;
using apeiron::core::Graph;

namespace {

NeighborAccessor nbrs(const Graph* g) {
    return [g](uint32_t n) {
        std::vector<std::pair<uint32_t, float>> out;
        if (n < g->num_nodes())
            for (const auto& e : g->neighbors(n)) out.emplace_back(e.target, e.weight);
        return out;
    };
}

/// Quantities from strings; "" is absent, an unreadable string is present.
QuantityAccessor table(const std::vector<std::string>* t) {
    return [t](uint32_t n, bool* present) -> std::optional<Quantity> {
        if (n >= t->size() || (*t)[n].empty()) return std::nullopt;
        *present = true;
        return parse_quantity((*t)[n]);
    };
}

}  // namespace

TEST(UnitSheaf, ParsesQuantitiesIntoTheirCanonicalUnitExactly) {
    EXPECT_EQ(parse_quantity("3000 ms")->canonical, 3.0);
    EXPECT_EQ(parse_quantity("3s")->canonical, 3.0);
    EXPECT_EQ(parse_quantity("100 ms")->canonical, parse_quantity("0.1 s")->canonical);
    EXPECT_EQ(parse_quantity("9 ms")->canonical, parse_quantity("0.009 s")->canonical) << "9 × 0.001 is not 0.009";
    EXPECT_EQ(parse_quantity(" 1.5 h ")->canonical, 5400.0);
    EXPECT_EQ(parse_quantity("2 d")->canonical, 172800.0);
    EXPECT_EQ(parse_quantity("5 km")->canonical, 5000.0);
    EXPECT_EQ(parse_quantity("250 g")->canonical, 0.25);
    EXPECT_EQ(parse_quantity("2.5 GiB")->canonical, 2684354560.0);
    EXPECT_EQ(parse_quantity("3 MB")->canonical, 3e6);
    EXPECT_EQ(parse_quantity("4 µs")->canonical, 4e-6);
    const auto q = parse_quantity("3000 ms");
    EXPECT_EQ(q->dimension, "time");
    EXPECT_EQ(q->unit, "ms");
    EXPECT_EQ(q->canonical_unit, "s");
    EXPECT_EQ(parse_quantity("7 kg")->canonical_unit, "kg");
    EXPECT_EQ(parse_quantity("7 B")->dimension, "data");
    for (const char* bad : {"3 parsecs", "ms", "3", "x ms", "3 MS", "3 mb", "", "1e999 s", "s 3"})
        EXPECT_FALSE(parse_quantity(bad).has_value()) << bad;
    EXPECT_FALSE(make_quantity(std::numeric_limits<double>::infinity(), "s").has_value());
    EXPECT_FALSE(make_quantity(1e300, "TiB").has_value()) << "an overflowing conversion";
    EXPECT_EQ(make_quantity(3000, "ms")->canonical, 3.0);
    EXPECT_FALSE(unit_info("furlong").has_value());
}

TEST(UnitSheaf, TheWorkedComparisonLeavesZeroThenTwo) {
    // 0 — 1 — 2: 3,000 ms, 3 s, 5 s; then a triangle closing 2 — 0.
    Graph path(3);
    path.add_edge(0, 1, 1.0f, 1.0f, EdgeType::Original);
    path.add_edge(1, 2, 1.0f, 1.0f, EdgeType::Original);
    const std::vector<std::string> v{"3000 ms", "3 s", "5 s"};
    UnitFieldReport rep;
    const auto r = compute_unit_consistency(table(&v), nbrs(&path), 3, "timeout", 0.0, {}, &rep);
    EXPECT_EQ(rep.field, "timeout");
    EXPECT_EQ(rep.dimension, "time");
    EXPECT_EQ(rep.canonical_unit, "s");
    EXPECT_EQ(rep.rows, 3u);
    EXPECT_EQ(rep.compared, 2u);
    EXPECT_EQ(r.total_edges, 2u);
    EXPECT_EQ(r.inconsistent_edges, 1u);
    EXPECT_FLOAT_EQ(r.max_delta, 2.0f);
    EXPECT_FLOAT_EQ(r.mean_delta, 1.0f);
    EXPECT_EQ(r.h1_dimension, 0u);
    EXPECT_EQ(r.worst_edges[0].delta, 2.0f);
    EXPECT_EQ(r.worst_edges[1].delta, 0.0f) << "3,000 ms against 3 s: zero";
    ASSERT_EQ(r.node_scores.size(), 3u);
    EXPECT_FLOAT_EQ(r.node_scores[0].rms, 0.0f);
    EXPECT_FLOAT_EQ(r.node_scores[1].rms, std::sqrt(2.0f));
    EXPECT_FLOAT_EQ(r.node_scores[2].rms, 2.0f);
    EXPECT_EQ(r.flagged_nodes, (std::vector<uint32_t>{1, 2}));
    EXPECT_EQ(r.total_components, 1u);
    EXPECT_EQ(r.consistent_components, 2u) << "the consistent relation joins 0 and 1; 2 stands apart";
    // Within a threshold of 2 the pair agrees.
    const auto loose = compute_unit_consistency(table(&v), nbrs(&path), 3, "timeout", 2.0, {}, nullptr);
    EXPECT_EQ(loose.inconsistent_edges, 0u);
    EXPECT_TRUE(loose.flagged_nodes.empty());
    // A cycle adds one dimension; reversing every relation changes nothing.
    Graph tri(3);
    tri.add_directed_edge(1, 0, 1.0f, 1.0f, EdgeType::Original);
    tri.add_directed_edge(2, 1, 1.0f, 1.0f, EdgeType::Original);
    tri.add_directed_edge(0, 2, 1.0f, 1.0f, EdgeType::Original);
    const auto t = compute_unit_consistency(table(&v), nbrs(&tri), 3, "timeout", 0.0, {}, nullptr);
    EXPECT_EQ(t.h1_dimension, 1u);
    EXPECT_EQ(t.total_edges, 3u);
    EXPECT_EQ(t.inconsistent_edges, 2u);
    // A row holding a quantity but no relation adds a component, not a cycle.
    Graph tri_iso(4);
    tri_iso.add_edge(0, 1, 1.0f, 1.0f, EdgeType::Original);
    tri_iso.add_edge(1, 2, 1.0f, 1.0f, EdgeType::Original);
    tri_iso.add_edge(0, 2, 1.0f, 1.0f, EdgeType::Original);
    const std::vector<std::string> v4{"3000 ms", "3 s", "5 s", "1 s"};
    const auto ti = compute_unit_consistency(table(&v4), nbrs(&tri_iso), 4, "timeout", 0.0, {}, nullptr);
    EXPECT_EQ(ti.h1_dimension, 1u);
    EXPECT_EQ(ti.total_components, 2u);
    // Held both ways, a relation weighs the larger direction: node 1 has
    // (0,1) at residual 2 weighing 3 and (1,2) at residual 0 weighing 1.
    Graph both(3);
    both.add_directed_edge(0, 1, 3.0f, 1.0f, EdgeType::Original);
    both.add_directed_edge(1, 0, 1.0f, 1.0f, EdgeType::Original);
    both.add_edge(1, 2, 1.0f, 1.0f, EdgeType::Original);
    const std::vector<std::string> b{"5 s", "3 s", "3000 ms"};
    const auto bw = compute_unit_consistency(table(&b), nbrs(&both), 3, "timeout", 0.0, {}, nullptr);
    EXPECT_FLOAT_EQ(bw.node_scores[1].rms, std::sqrt(3.0f));
    // Rounding below the relative tolerance is no residual at all.
    Graph pair(2);
    pair.add_edge(0, 1, 1.0f, 1.0f, EdgeType::Original);
    const std::vector<std::string> rounding{"0.30000000000000004 s", "0.3 s"};
    const auto rr = compute_unit_consistency(table(&rounding), nbrs(&pair), 2, "x", 0.0, {}, nullptr);
    EXPECT_EQ(rr.inconsistent_edges, 0u);
    EXPECT_EQ(rr.max_delta, 0.0f);
}

TEST(UnitSheaf, DifferentDimensionsAreIncomparableAndMissingValuesExcluded) {
    // 0 — 1 — 2 — 3 — 4: time, length, time, unreadable, absent.
    Graph g(5);
    for (uint32_t i = 0; i + 1 < 5; ++i) g.add_edge(i, i + 1, 1.0f, 1.0f, EdgeType::Original);
    const std::vector<std::string> v{"3 s", "3 m", "3 s", "fast", ""};
    UnitFieldReport rep;
    const auto r = compute_unit_consistency(table(&v), nbrs(&g), 5, "x", 0.0, {}, &rep);
    EXPECT_EQ(rep.dimension, "mixed");
    EXPECT_EQ(rep.canonical_unit, "");
    EXPECT_EQ(rep.rows, 3u);
    EXPECT_EQ(rep.unparsed, 1u);
    EXPECT_EQ(rep.compared, 0u);
    EXPECT_EQ(rep.incomparable, 2u);
    EXPECT_EQ(r.excluded_relations, 4u);
    EXPECT_EQ(r.evaluated_relations, 0u);
    EXPECT_EQ(r.node_scores.size(), 3u) << "only rows holding a quantity are scored";
    EXPECT_TRUE(std::isnan(r.node_scores[0].rms)) << "no compared relation: null";
    EXPECT_EQ(r.total_components, 3u);
    // A negative weight compares but weighs nothing.
    Graph n(2);
    n.add_directed_edge(0, 1, -1.0f, 1.0f, EdgeType::Original);
    const std::vector<std::string> w{"1 s", "2 s"};
    const auto nr = compute_unit_consistency(table(&w), nbrs(&n), 2, "x", 0.0, {}, nullptr);
    EXPECT_EQ(nr.inconsistent_edges, 1u);
    EXPECT_TRUE(std::isnan(nr.node_scores[0].rms));
    EXPECT_FLOAT_EQ(nr.node_scores[0].score, 1.0f) << "the unweighted mean still reads it";
    EXPECT_TRUE(nr.flagged_nodes.empty()) << "flagging reads the weighted RMS, null here";
    // Beside a positive relation a negative one weighs nothing.
    Graph mixed(3);
    mixed.add_directed_edge(0, 1, -1.0f, 1.0f, EdgeType::Original);
    mixed.add_directed_edge(1, 2, 1.0f, 1.0f, EdgeType::Original);
    const std::vector<std::string> m{"0 s", "1 s", "3 s"};
    const auto mr = compute_unit_consistency(table(&m), nbrs(&mixed), 3, "x", 0.0, {}, nullptr);
    EXPECT_FLOAT_EQ(mr.node_scores[1].rms, 2.0f);
}
