// Spec v1.1 GRA-03: "then compare derived communities and top bridge
// candidates".
//
//   - NMI is 1 for the same partition under other label names and for two
//     one-community labelings, and near 0 for unrelated labelings
//   - a derived graph built by ingestion's rule from exact search agrees
//     with the reconstruction completely: same arcs, NMI 1, the same
//     bridge candidates
//   - declared relations take no part; a damaged geometric graph shows up
//     as lost agreement with witnesses proposed only on the derived graph
//   - above the row cap (or with the cap at 0) nothing runs, with a reason

#include "apeiron/core/Graph.hpp"
#include "apeiron/core/HNSWIndex.hpp"
#include "apeiron/core/HyperArena.hpp"
#include "apeiron/systems/GraphComparison.hpp"

#include "test_helpers.hpp"

#include <gtest/gtest.h>

#include <memory>
#include <random>
#include <vector>

using namespace apeiron;
using namespace apeiron::core;
using apeiron::systems::compare_with_exact;
using apeiron::systems::normalized_mutual_information;
using apeiron::test::TempFile;

namespace {

constexpr uint32_t kDim = 8;

class GraphComparisonTest : public ::testing::Test {
protected:
    void SetUp() override
    {
        ArenaOptions opts{};
        opts.path = tmp_.path();
        opts.size_mb = 16;
        opts.entity_capacity = 4'000;
        opts.create_if_missing = true;
        arena_ = std::make_unique<HyperArena>(opts);
    }

    /// Three well-separated clusters of `per` points each.
    void build(std::size_t per, uint64_t seed = 11)
    {
        std::mt19937_64 rng(seed);
        std::normal_distribution<float> g(0.0f, 0.15f);
        vectors_.clear();
        for (int c = 0; c < 3; ++c) {
            for (std::size_t i = 0; i < per; ++i) {
                std::vector<float> v(kDim);
                for (auto& x : v) x = g(rng);
                v[static_cast<std::size_t>(c)] += 3.0f;
                vectors_.push_back(std::move(v));
            }
        }
        HNSWConfig cfg;
        cfg.M = 8;
        cfg.ef_construction = 64;
        cfg.ef_search = 32;
        cfg.max_layers = 4;
        cfg.dim = kDim;
        cfg.seed = 3;
        cfg.metric = simd::Metric::L2;
        index_ = std::make_unique<HNSWIndex>(*arena_, cfg, [this](EntityId e) -> const float* {
            return e < vectors_.size() ? vectors_[e].data() : nullptr;
        });
        for (EntityId e = 0; e < vectors_.size(); ++e) {
            (void)arena_->entities().allocate();
            ASSERT_TRUE(index_->insert(e).has_value());
        }
    }

    /// Ingestion's rule (k includes the node itself) over exact search.
    Graph exact_rule_graph(std::size_t graph_k)
    {
        const auto n = static_cast<uint32_t>(vectors_.size());
        Graph g(n);
        for (uint32_t u = 0; u < n; ++u) {
            for (const auto& r : index_->exact_search(vectors_[u].data(), graph_k)) {
                if (r.entity_id == u) continue;
                const float len = index_->analysis_length(vectors_[u].data(), r.entity_id,
                                                          r.distance);
                g.add_edge(u, static_cast<uint32_t>(r.entity_id), 1.0f / (1.0f + len), len,
                           EdgeType::HNSW);
            }
        }
        return g;
    }

    TempFile tmp_;
    std::unique_ptr<HyperArena> arena_;
    std::unique_ptr<HNSWIndex> index_;
    std::vector<std::vector<float>> vectors_;
};

} // namespace

TEST(NormalizedMutualInformation, Bounds)
{
    EXPECT_DOUBLE_EQ(normalized_mutual_information({0, 0, 1, 1, 2, 2}, {5, 5, 9, 9, 7, 7}), 1.0);
    EXPECT_DOUBLE_EQ(normalized_mutual_information({0, 0, 0}, {3, 3, 3}), 1.0);
    // One labeling splits what the other keeps whole: no information.
    EXPECT_NEAR(normalized_mutual_information({0, 0, 0, 0}, {0, 1, 0, 1}), 0.0, 1e-12);
    const double half = normalized_mutual_information({0, 0, 1, 1}, {0, 0, 0, 1});
    EXPECT_GT(half, 0.0);
    EXPECT_LT(half, 1.0);
}

TEST_F(GraphComparisonTest, AnExactlyBuiltGraphAgreesCompletely)
{
    build(12);
    const Graph derived = exact_rule_graph(5);
    const auto c = compare_with_exact(derived, *index_, 5, 20, 7);
    ASSERT_TRUE(c.unavailable.empty()) << c.unavailable;
    EXPECT_EQ(c.rows, 36u);
    EXPECT_EQ(c.derived_arcs, c.exact_arcs);
    EXPECT_GT(c.exact_arcs, 0u);
    EXPECT_EQ(c.derived_communities, c.exact_communities);
    EXPECT_DOUBLE_EQ(c.nmi, 1.0);
    EXPECT_EQ(c.derived_candidates, c.exact_candidates);
    EXPECT_EQ(c.candidate_overlap, c.derived_candidates);
    ASSERT_TRUE(c.candidate_jaccard.has_value());
    EXPECT_DOUBLE_EQ(*c.candidate_jaccard, 1.0);
    EXPECT_TRUE(c.derived_only.empty());
}

TEST_F(GraphComparisonTest, DeclaredRelationsTakeNoPart)
{
    build(12);
    Graph derived = exact_rule_graph(5);
    // Curated links across the clusters: not geometric, so ignored.
    ASSERT_TRUE(derived.add_edge(0, 12, 1.0f, 1.0f, EdgeType::Manual));
    ASSERT_TRUE(derived.add_edge(13, 30, 1.0f, 1.0f, EdgeType::Original));
    // A curated link on a geometric pair hides the geometric relation in
    // the visible view; it still belongs to the derived graph.
    const uint32_t near = derived.neighbors(1).front().target;
    ASSERT_TRUE(derived.add_edge(1, near, 1.0f, 1.0f, EdgeType::Manual));
    ASSERT_FALSE(derived.suppressed(1, near).empty());  // Manual outranks HNSW
    const auto c = compare_with_exact(derived, *index_, 5, 20, 7);
    ASSERT_TRUE(c.unavailable.empty());
    EXPECT_EQ(c.derived_arcs, c.exact_arcs);
    EXPECT_DOUBLE_EQ(c.nmi, 1.0);
    EXPECT_TRUE(c.derived_only.empty());
}

TEST_F(GraphComparisonTest, ADamagedGeometricGraphLosesAgreement)
{
    build(12);
    Graph derived = exact_rule_graph(5);
    // Wrong geometric links tie the clusters together.
    for (uint32_t i = 0; i < 12; ++i) {
        derived.add_edge(i, 12 + i, 1.0f, 0.1f, EdgeType::HNSW);
        derived.add_edge(12 + i, 24 + i, 1.0f, 0.1f, EdgeType::HNSW);
    }
    const auto c = compare_with_exact(derived, *index_, 5, 20, 7);
    ASSERT_TRUE(c.unavailable.empty());
    EXPECT_GT(c.derived_arcs, c.exact_arcs);
    EXPECT_LT(c.nmi, 1.0);
    ASSERT_TRUE(c.candidate_jaccard.has_value());
    EXPECT_LT(*c.candidate_jaccard, 1.0);
    EXPECT_FALSE(c.derived_only.empty());
}

TEST_F(GraphComparisonTest, TheRowCapRefusesWithAReason)
{
    build(4);
    const Graph derived = exact_rule_graph(3);
    const auto over = compare_with_exact(derived, *index_, 3, 10, 1, 5);
    EXPECT_NE(over.unavailable.find("12 rows exceed the exact-comparison cap of 5"),
              std::string::npos)
        << over.unavailable;
    EXPECT_EQ(over.exact_arcs, 0u);
    const auto off = compare_with_exact(derived, *index_, 3, 10, 1, 0);
    EXPECT_NE(off.unavailable.find("disabled"), std::string::npos);
    const auto json = systems::graph_comparison_json(over);
    EXPECT_NE(json.find("\"unavailable\""), std::string::npos);
}
