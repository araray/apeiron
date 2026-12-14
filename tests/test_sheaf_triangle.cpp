// tests/test_sheaf_triangle.cpp
// ============================================================================
// Apeiron — one triangle, three answers (spec v1.1 S1-13b, STR-03, T20)
// ============================================================================
//
// T20: "Constant triangle, zero-weight coordinates, invalid projection and
// three distinct categories. Report residual, dimension and parity
// separately."
//
//   - Three equal d-dimensional vectors on a triangle: the residual is 0,
//     the identity sheaf's H¹ dimension is d, and the filled Rips complex
//     (HOMOLOGY) has H₁ = 0 — three different numbers, three labels.
//   - Zero-weight coordinates are absent from C¹ (active rows, dimension);
//     repeated comparisons are separate rows and change the cokernel.
//   - Metadata with one, two and three categories around a triangle: the
//     dimension stays 1, the residual grows with the disagreements, and
//     only three categories give a nonzero parity — reported as parity,
//     never as a contradiction.
//   (Invalid projections are refused: SheafRestriction tests.)
// ============================================================================

#include "apeiron/core/Graph.hpp"
#include "apeiron/query/Executor.hpp"
#include "apeiron/systems/SheafConsistency.hpp"

#include <gtest/gtest.h>

#include <cmath>
#include <string>
#include <vector>

using namespace apeiron;
using namespace apeiron::systems;

namespace {

constexpr uint32_t kDim = 4;

core::Graph triangle()
{
    core::Graph g(3);
    (void)g.add_edge(0, 1, 1.0f, 1.0f, core::EdgeType::HNSW);
    (void)g.add_edge(1, 2, 1.0f, 1.0f, core::EdgeType::HNSW);
    (void)g.add_edge(0, 2, 1.0f, 1.0f, core::EdgeType::HNSW);
    return g;
}

NeighborAccessor neighbors_of(const core::Graph* g)
{
    return [g](uint32_t node) {
        std::vector<std::pair<uint32_t, float>> out;
        for (const auto& e : g->neighbors(node)) out.emplace_back(e.target, e.weight);
        return out;
    };
}

ConsistencyResult run_metadata(const std::vector<std::string>& blobs)
{
    static const core::Graph g = triangle();
    SheafConfig cfg;
    cfg.mode = SheafMode::Metadata;
    return compute_consistency([](uint32_t) -> const float* { return nullptr; },
                               neighbors_of(&g), 3, 0, cfg,
                               [&blobs](uint32_t n) { return blobs[n]; });
}

} // namespace

TEST(SheafTriangle, ConstantTriangleGivesThreeDifferentAnswers)
{
    auto g = triangle();
    const std::vector<float> same = {0.5f, -1.0f, 2.0f, 0.25f};
    query::ExecutorContext ctx;
    ctx.graph = &g;
    ctx.embed_dim = kDim;
    ctx.get_vector = [&same](uint32_t) -> const float* { return same.data(); };
    query::Executor exec(ctx);

    // Sheaf: residual 0 (the stalks agree), dimension d (the room a cycle
    // leaves in an identity sheaf), with labels that say so.
    const auto sheaf = exec.run("CONSISTENCY");
    ASSERT_TRUE(sheaf.success) << sheaf.message;
    const auto& c = std::get<query::ConsistencyQueryResult>(sheaf.data);
    EXPECT_FLOAT_EQ(c.frobenius_norm, 0.0f);
    EXPECT_EQ(c.h1_dimension, kDim);
    EXPECT_EQ(c.active_rows, 3u * kDim);
    EXPECT_EQ(c.field, "real");
    EXPECT_NE(c.report_text.find("Residual"), std::string::npos);
    EXPECT_NE(c.report_text.find("not of the data"), std::string::npos);

    // Filled Rips complex: the triangle enters at radius 0, so H₁ = 0.
    const auto rips = exec.run("HOMOLOGY max_dim=1");
    ASSERT_TRUE(rips.success) << rips.message;
    const auto& h = std::get<query::HomologyResult>(rips.data);
    EXPECT_EQ(h.betti_1, 0u);
    EXPECT_EQ(h.betti_0, 1u);
}

TEST(SheafTriangle, ZeroWeightRowsAreAbsentAndRepeatsAreSeparateRows)
{
    const auto g = triangle();
    std::vector<std::vector<float>> vecs = {
        {1.0f, 2.0f, 3.0f, 4.0f}, {1.0f, 9.0f, 3.0f, 4.0f}, {1.0f, 5.0f, 3.0f, 0.0f}};
    const VectorAccessor va = [&vecs](uint32_t n) -> const float* { return vecs[n].data(); };

    SheafConfig weighted;
    weighted.restriction.kind = RestrictionSpec::Kind::Coordinates;
    weighted.restriction.source_indices = {0, 1, 2};
    weighted.restriction.weights = {1.0f, 0.0f, 1.0f};
    const auto w = compute_consistency(va, neighbors_of(&g), 3, kDim, weighted);
    ASSERT_TRUE(w.error.empty()) << w.error;
    EXPECT_EQ(w.selected_coordinates, (std::vector<uint32_t>{0, 2}));
    EXPECT_EQ(w.active_rows, 3u * 2u);       // coordinate 1 contributes nothing
    EXPECT_EQ(w.h1_dimension, 2u);           // one cycle per surviving coordinate
    EXPECT_FLOAT_EQ(w.global_frobenius, 0.0f);  // coordinates 0 and 2 agree

    const auto coordinates = [](std::vector<uint32_t> indices) {
        SheafConfig cfg;
        cfg.restriction.kind = RestrictionSpec::Kind::Coordinates;
        cfg.restriction.source_indices = std::move(indices);
        return cfg;
    };
    const SheafConfig once = coordinates(std::vector<uint32_t>(1, 0));
    const SheafConfig twice = coordinates(std::vector<uint32_t>(2, 0));
    const auto r1 = compute_consistency(va, neighbors_of(&g), 3, kDim, once);
    const auto r2 = compute_consistency(va, neighbors_of(&g), 3, kDim, twice);
    EXPECT_EQ(r1.active_rows, 3u);
    EXPECT_EQ(r2.active_rows, 6u);
    // rank δ₀ is 2 either way (three (node, 0) vertices, one component),
    // so the repeated row raises the cokernel from 1 to 4.
    EXPECT_EQ(r1.h1_dimension, 1u);
    EXPECT_EQ(r2.h1_dimension, 4u);
    EXPECT_EQ(r1.rank_method, r2.rank_method);
}

TEST(SheafTriangle, CategoriesChangeResidualAndParityButNotDimension)
{
    const auto one = run_metadata({R"({"kind":"a"})", R"({"kind":"a"})", R"({"kind":"a"})"});
    const auto two = run_metadata({R"({"kind":"a"})", R"({"kind":"a"})", R"({"kind":"b"})"});
    const auto three = run_metadata({R"({"kind":"a"})", R"({"kind":"b"})", R"({"kind":"c"})"});

    for (const auto* r : {&one, &two, &three}) {
        EXPECT_EQ(r->field, "Z2");
        EXPECT_EQ(r->h1_dimension, 1u);  // one field, one cycle: structure only
        EXPECT_EQ(r->active_rows, 3u);
    }
    EXPECT_FLOAT_EQ(one.global_frobenius, 0.0f);
    EXPECT_FLOAT_EQ(two.global_frobenius, std::sqrt(2.0f));
    EXPECT_FLOAT_EQ(three.global_frobenius, std::sqrt(3.0f));

    EXPECT_EQ(one.parity_classes, 0u);
    EXPECT_EQ(two.parity_classes, 0u);
    EXPECT_EQ(three.parity_classes, 1u);
    EXPECT_EQ(three.parity_fields, (std::vector<std::string>{"kind"}));

    const auto report = format_consistency(three, false);
    EXPECT_NE(report.find("not a contradiction"), std::string::npos);
    EXPECT_EQ(report.find("conflict"), std::string::npos) << report;
}
