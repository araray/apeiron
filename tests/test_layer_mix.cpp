// tests/test_layer_mix.cpp — mixed-layer composition (spec v1.1 Part 08,
// "Typed composition"): within a layer the maximum per pair, across layers
// a fixed denominator with missing layers counting zero, witnesses kept
// and alternatives counted.

#include "apeiron/systems/LayerMix.hpp"

#include <gtest/gtest.h>

#include <cmath>
#include <limits>

using namespace apeiron;
using core::EdgeType;
using systems::compose_layers;
using systems::parse_layer_weights;

namespace {

/// 0–1: Manual 1 and HNSW 0.5 (both symmetric); 1–2: HNSW 0.8 only;
/// 2–3: HNSW 0.3 one way and 0.6 the other; 3–4: Hallucinated 0.9 only;
/// 4–5: Manual 0.5 and HNSW 0.5.
core::Graph layered() {
    core::Graph g(6);
    EXPECT_TRUE(g.add_edge(0, 1, 1.0f, 0.1f, EdgeType::Manual));
    EXPECT_TRUE(g.add_edge(0, 1, 0.5f, 0.2f, EdgeType::HNSW));
    EXPECT_TRUE(g.add_edge(1, 2, 0.8f, 0.3f, EdgeType::HNSW));
    EXPECT_TRUE(g.add_directed_edge(2, 3, 0.3f, 0.4f, EdgeType::HNSW));
    EXPECT_TRUE(g.add_directed_edge(3, 2, 0.6f, 0.5f, EdgeType::HNSW));
    EXPECT_TRUE(g.add_edge(3, 4, 0.9f, 0.6f, EdgeType::Hallucinated));
    EXPECT_TRUE(g.add_edge(4, 5, 0.5f, 0.7f, EdgeType::Manual));
    EXPECT_TRUE(g.add_edge(4, 5, 0.5f, 0.8f, EdgeType::HNSW));
    return g;
}

const core::HalfEdge* arc(const core::Graph& g, uint32_t u, uint32_t v) {
    for (const auto& e : g.neighbors(u))
        if (e.target == v) return &e;
    return nullptr;
}

const systems::ComposedPair* find(const systems::LayerComposition& c, uint32_t u, uint32_t v) {
    for (const auto& p : c.pairs)
        if (p.u == u && p.v == v) return &p;
    return nullptr;
}

}  // namespace

TEST(LayerMix, LayersCombineOverAFixedDenominatorWithMissingLayersAsZero) {
    const auto g = layered();
    ASSERT_GT(g.num_suppressed(), 0u) << "the HNSW relations under Manual are suppressed, and still count";
    const auto c = compose_layers(g, {{EdgeType::Manual, 1.0}, {EdgeType::HNSW, 1.0}});
    ASSERT_TRUE(c.has_value()) << c.error();
    EXPECT_DOUBLE_EQ(c->denominator, 2.0);
    ASSERT_EQ(c->pairs.size(), 4u) << "3–4 holds only an unselected layer";
    const auto* a = find(*c, 0, 1);
    ASSERT_NE(a, nullptr);
    EXPECT_DOUBLE_EQ(a->weight, (1.0 + 0.5) / 2.0);
    EXPECT_EQ(a->witness, EdgeType::Manual);
    EXPECT_EQ(a->per_layer.at(EdgeType::HNSW), 0.5f);
    const auto* b = find(*c, 1, 2);
    ASSERT_NE(b, nullptr);
    EXPECT_NEAR(b->weight, 0.8 / 2.0, 1e-7) << "a missing layer counts zero: not renormalised to 0.8";
    EXPECT_EQ(b->witness, EdgeType::HNSW);
    const auto* d = find(*c, 2, 3);
    ASSERT_NE(d, nullptr);
    EXPECT_NEAR(d->weight, 0.6 / 2.0, 1e-7) << "parallel evidence in a layer: the maximum";
    EXPECT_EQ(find(*c, 3, 4), nullptr);
    const auto* e = find(*c, 4, 5);
    ASSERT_NE(e, nullptr);
    EXPECT_EQ(e->witness, EdgeType::Manual) << "equal contributions: the higher precedence wins";
    EXPECT_EQ(c->unselected, 2u) << "both arcs of the Hallucinated relation";
    EXPECT_EQ(c->parallel, 6u) << "one losing arc per layer per pair: 0–1 twice, 1–2, 2–3, 4–5 twice";
    EXPECT_EQ(c->pairs_per_layer.at(EdgeType::Manual), 2u);
    EXPECT_EQ(c->pairs_per_layer.at(EdgeType::HNSW), 4u);

    // The composed graph: symmetric, one relation per pair, the witness's
    // type and length.
    EXPECT_EQ(c->graph.num_nodes(), 6u);
    EXPECT_EQ(c->graph.num_edges(), 8u);
    EXPECT_EQ(c->graph.num_suppressed(), 0u);
    for (const auto& p : c->pairs) {
        const auto* fwd = arc(c->graph, p.u, p.v);
        const auto* back = arc(c->graph, p.v, p.u);
        ASSERT_NE(fwd, nullptr);
        ASSERT_NE(back, nullptr);
        EXPECT_FLOAT_EQ(fwd->weight, static_cast<float>(p.weight));
        EXPECT_FLOAT_EQ(back->weight, static_cast<float>(p.weight));
        EXPECT_EQ(fwd->type, p.witness);
    }
    EXPECT_FLOAT_EQ(arc(c->graph, 2, 3)->length, 0.5f) << "the length of the arc that set the maximum";
    EXPECT_FLOAT_EQ(arc(c->graph, 0, 1)->length, 0.1f);
}

TEST(LayerMix, CoefficientsWeighLayersAndAZeroCoefficientStillCountsInTheSelection) {
    const auto g = layered();
    auto c = compose_layers(g, {{EdgeType::Manual, 3.0}, {EdgeType::HNSW, 1.0}});
    ASSERT_TRUE(c.has_value());
    EXPECT_DOUBLE_EQ(find(*c, 0, 1)->weight, (3.0 * 1.0 + 1.0 * 0.5) / 4.0);
    EXPECT_NEAR(find(*c, 1, 2)->weight, 0.8 / 4.0, 1e-7);
    // HNSW at 0: its pairs stay, at weight 0 where it is alone.
    c = compose_layers(g, {{EdgeType::Manual, 1.0}, {EdgeType::HNSW, 0.0}});
    ASSERT_TRUE(c.has_value());
    EXPECT_DOUBLE_EQ(c->denominator, 1.0);
    EXPECT_DOUBLE_EQ(find(*c, 0, 1)->weight, 1.0);
    EXPECT_DOUBLE_EQ(find(*c, 1, 2)->weight, 0.0);
    EXPECT_EQ(c->unselected, 2u);
}

TEST(LayerMix, ASignedOrInvalidRelationInASelectedLayerIsRefused) {
    auto g = layered();
    ASSERT_TRUE(g.add_directed_edge(0, 5, -0.5f, 1.0f, EdgeType::Original));
    // Not selected: counted as an alternative, never read.
    const auto fine = compose_layers(g, {{EdgeType::Manual, 1.0}});
    ASSERT_TRUE(fine.has_value());
    EXPECT_EQ(fine->unselected, 2u + 8u + 1u) << "arcs: Hallucinated 2, HNSW 8 (four pairs, two arcs each), Original 1";
    EXPECT_FALSE(compose_layers(g, {{EdgeType::Original, 1.0}}).has_value());
    core::Graph nan(2);
    ASSERT_TRUE(nan.add_edge(0, 1, std::numeric_limits<float>::quiet_NaN(), 1.0f, EdgeType::HNSW));
    EXPECT_FALSE(compose_layers(nan, {{EdgeType::HNSW, 1.0}}).has_value());
    EXPECT_FALSE(compose_layers(g, {{EdgeType::HNSW, -1.0}}).has_value());
    EXPECT_FALSE(compose_layers(g, {{EdgeType::HNSW, 0.0}}).has_value());
    EXPECT_FALSE(compose_layers(g, {{EdgeType::HNSW, 1.0}, {EdgeType::HNSW, 2.0}}).has_value());
}

TEST(LayerMix, LayerListsParse) {
    const auto ok = parse_layer_weights(" manual:2 , HNSW:0.5,Original");
    ASSERT_TRUE(ok.has_value()) << ok.error();
    ASSERT_EQ(ok->size(), 3u);
    EXPECT_EQ((*ok)[0].type, EdgeType::Manual);
    EXPECT_DOUBLE_EQ((*ok)[0].coefficient, 2.0);
    EXPECT_EQ((*ok)[1].type, EdgeType::HNSW);
    EXPECT_DOUBLE_EQ((*ok)[1].coefficient, 0.5);
    EXPECT_EQ((*ok)[2].type, EdgeType::Original);
    EXPECT_DOUBLE_EQ((*ok)[2].coefficient, 1.0) << "a bare name weighs 1";
    for (const char* bad : {"", "Manual,", "Bogus:1", "Manual:1,manual:2", "Manual:-1", "Manual:nan", "Manual:1x",
                            "Manual:", "Manual:0,HNSW:0", "Manual:inf"})
        EXPECT_FALSE(parse_layer_weights(bad).has_value()) << bad;
}
