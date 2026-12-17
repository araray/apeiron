// Spec v1.1 "Graph quality is an output" and GRA-03.
//
//   - structure on a known graph: arcs vs logical edges, density over
//     logical edges, components, isolates
//   - density is null with a reason below two vertices
//   - a graph whose geometric rows are the exact kNN scores recall 1 in
//     every stratum; removing one row's neighbor names that row as worst
//   - a suppressed geometric relation still belongs to its row
//   - strata: decile populations, multilingual and family resampling
//     unavailable with reasons, reproducible for a seed

#include "apeiron/core/Graph.hpp"
#include "apeiron/core/GraphQuality.hpp"
#include "apeiron/core/HNSWIndex.hpp"
#include "apeiron/core/HyperArena.hpp"

#include "test_helpers.hpp"

#include <gtest/gtest.h>

#include <memory>
#include <random>
#include <set>
#include <unordered_map>
#include <vector>

using namespace apeiron;
using namespace apeiron::core;
using apeiron::test::TempFile;

namespace {

constexpr uint32_t kDim = 8;

class GraphQualityTest : public ::testing::Test {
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

    void build(std::size_t n, uint64_t seed = 5)
    {
        std::mt19937_64 rng(seed);
        std::normal_distribution<float> g(0.0f, 1.0f);
        vectors_.assign(n, std::vector<float>(kDim));
        for (auto& v : vectors_) for (auto& x : v) x = g(rng);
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
        for (EntityId e = 0; e < n; ++e) {
            (void)arena_->entities().allocate();
            ASSERT_TRUE(index_->insert(e).has_value());
        }
    }

    /// The exact kNN graph (union of rows, HNSW-typed, self excluded).
    Graph exact_graph(std::size_t k)
    {
        Graph g(static_cast<uint32_t>(vectors_.size()));
        for (EntityId e = 0; e < vectors_.size(); ++e) {
            std::size_t taken = 0;
            for (const auto& r : index_->exact_search(vectors_[e].data(), k + 1)) {
                if (r.entity_id == e || taken == k) continue;
                g.add_edge(static_cast<uint32_t>(e), static_cast<uint32_t>(r.entity_id), 1.0f,
                           r.distance, EdgeType::HNSW);
                ++taken;
            }
        }
        return g;
    }

    const StratumQuality& stratum(const GraphQualityReport& r, const std::string& name)
    {
        for (const auto& s : r.strata) {
            if (s.name == name) return s;
        }
        ADD_FAILURE() << "no stratum " << name;
        return r.strata.front();
    }

    TempFile tmp_;
    std::unique_ptr<HyperArena> arena_;
    std::unique_ptr<HNSWIndex> index_;
    std::vector<std::vector<float>> vectors_;
};

} // namespace

TEST_F(GraphQualityTest, StructureOnAKnownGraph)
{
    build(6);
    Graph g(6);
    ASSERT_TRUE(g.add_edge(0, 1, 1.0f, 0.5f, EdgeType::HNSW));
    ASSERT_TRUE(g.add_edge(1, 2, 1.0f, 0.5f, EdgeType::HNSW));
    ASSERT_TRUE(g.add_edge(0, 2, 1.0f, 0.5f, EdgeType::HNSW));
    ASSERT_TRUE(g.add_directed_edge(3, 4, 1.0f, 2.0f, EdgeType::Hallucinated));
    const auto r = graph_quality(g, *index_, 2, 10, 1);
    EXPECT_EQ(r.nodes, 6u);
    EXPECT_EQ(r.arcs, 7u);
    EXPECT_EQ(r.logical_edges, 4u);  // three symmetric pairs, one one-sided arc
    ASSERT_TRUE(r.density.has_value());
    EXPECT_DOUBLE_EQ(*r.density, 2.0 * 4.0 / (6.0 * 5.0));
    EXPECT_EQ(r.components, 3u);  // {0,1,2}, {3,4}, {5}
    EXPECT_EQ(r.largest_component, 3u);
    EXPECT_DOUBLE_EQ(r.isolate_fraction, 1.0 / 6.0);  // node 4 has an incoming arc
    EXPECT_DOUBLE_EQ(r.degree.max, 2.0);
    ASSERT_TRUE(r.length.has_value());
    EXPECT_DOUBLE_EQ(r.length->max, 2.0);
}

TEST_F(GraphQualityTest, DensityIsNullBelowTwoVertices)
{
    build(1);
    Graph g(1);
    const auto r = graph_quality(g, *index_, 2, 10, 1);
    EXPECT_FALSE(r.density.has_value());
    EXPECT_EQ(r.density_note, "fewer than two vertices");
    EXPECT_NE(graph_quality_json(r).find("\"density\":null"), std::string::npos);
}

TEST_F(GraphQualityTest, ExactRowsScoreOneAndALostNeighborIsTheWitness)
{
    build(200);
    constexpr std::size_t k = 5;
    Graph g = exact_graph(k);
    auto r = graph_quality(g, *index_, k, 1000, 1);
    for (const auto& s : r.strata) {
        if (s.rows == 0) continue;
        EXPECT_DOUBLE_EQ(s.mean_recall, 1.0) << s.name;
        EXPECT_DOUBLE_EQ(s.min_recall, 1.0) << s.name;
        EXPECT_LE(s.mean_jaccard, 1.0) << s.name;  // union rows may hold more
    }

    // Drop node 17's nearest neighbor from its row (both arcs).
    uint32_t nearest = 0;
    for (const auto& x : index_->exact_search(vectors_[17].data(), 2)) {
        if (x.entity_id != 17) { nearest = static_cast<uint32_t>(x.entity_id); break; }
    }
    ASSERT_TRUE(g.remove_edge(17, nearest));
    r = graph_quality(g, *index_, k, 1000, 1);
    const auto& random = stratum(r, "random");
    EXPECT_EQ(random.rows, 200u);
    EXPECT_LT(random.min_recall, 1.0);
    EXPECT_LT(random.mean_recall, 1.0);
}

TEST_F(GraphQualityTest, ASuppressedGeometricRelationStaysInItsRow)
{
    build(60);
    constexpr std::size_t k = 4;
    Graph g = exact_graph(k);
    const uint32_t v = g.neighbors(9).front().target;
    ASSERT_TRUE(g.add_edge(9, v, 2.0f, 0.3f, EdgeType::Manual));  // HNSW now suppressed
    ASSERT_EQ(g.neighbors(9).front().type, EdgeType::Manual);
    const auto r = graph_quality(g, *index_, k, 1000, 1);
    EXPECT_DOUBLE_EQ(stratum(r, "random").min_recall, 1.0);
    EXPECT_EQ(r.suppressed, 2u);
}

TEST_F(GraphQualityTest, StrataPopulationsReasonsAndReproducibility)
{
    build(95);
    Graph g = exact_graph(4);
    const auto r = graph_quality(g, *index_, 4, 7, 42);
    EXPECT_EQ(stratum(r, "random").population, 95u);
    EXPECT_EQ(stratum(r, "random").rows, 7u);
    EXPECT_EQ(stratum(r, "high_degree").population, 10u);  // ceil(95 / 10)
    EXPECT_EQ(stratum(r, "low_density").population, 10u);
    EXPECT_EQ(stratum(r, "newly_ingested").population, 10u);
    const auto& multi = stratum(r, "multilingual");
    EXPECT_EQ(multi.rows, 0u);
    EXPECT_FALSE(multi.unavailable.empty());
    EXPECT_FALSE(r.family_resampling.empty());
    // The same seed gives the same report.
    EXPECT_EQ(graph_quality_json(r), graph_quality_json(graph_quality(g, *index_, 4, 7, 42)));
}

// The rest of the spec's list: component sizes, duplicates, the proposal
// share, the reciprocal neighbor rate and source-family diversity, with
// family-level resampling (GRA-03).
TEST_F(GraphQualityTest, DuplicatesProposalsReciprocityAndFamilies)
{
    build(6);
    Graph g(6);
    ASSERT_TRUE(g.add_edge(0, 1, 1.0f, 0.0f, EdgeType::HNSW));  // a duplicate pair
    ASSERT_TRUE(g.add_edge(1, 2, 1.0f, 0.5f, EdgeType::HNSW));
    ASSERT_TRUE(g.add_directed_edge(3, 4, 1.0f, 2.0f, EdgeType::Hallucinated));
    ASSERT_TRUE(g.add_edge(4, 5, 1.0f, 1.0f, EdgeType::Hallucinated));
    // A one-sided declared arc at zero distance: its target is a duplicate
    // too, and a declared relation is not a proposal.
    ASSERT_TRUE(g.add_directed_edge(5, 3, 1.0f, 0.0f, EdgeType::Original));
    auto r = graph_quality(g, *index_, 2, 10, 1);
    EXPECT_EQ(r.logical_edges, 5u);
    EXPECT_EQ(r.zero_length_edges, 2u);
    EXPECT_DOUBLE_EQ(r.duplicate_fraction, 4.0 / 6.0);  // 0, 1, 3 and 5
    ASSERT_TRUE(r.proposal_share.has_value());
    EXPECT_DOUBLE_EQ(*r.proposal_share, 2.0 / 5.0);
    ASSERT_TRUE(r.component_size.has_value());
    EXPECT_DOUBLE_EQ(r.component_size->min, 3.0);
    EXPECT_DOUBLE_EQ(r.component_size->max, 3.0);
    EXPECT_FALSE(r.families.has_value());
    EXPECT_EQ(r.family_resampling.rfind("unavailable", 0), 0u);
    for (const auto& s : r.strata) EXPECT_NE(s.name, "family");
    const std::string json = graph_quality_json(r);
    EXPECT_NE(json.find("\"proposal_share\":0.4"), std::string::npos) << json;
    EXPECT_NE(json.find("\"families\":null"), std::string::npos) << json;

    // Families: 0-2 share "a", 3 is "b", 4 is "c", 5 is unknown.
    const std::unordered_map<EntityId, std::string> fam{{0, "a"}, {1, "a"}, {2, "a"}, {3, "b"}, {4, "c"}};
    r = graph_quality(g, *index_, 2, 10, 1, &fam);
    ASSERT_TRUE(r.families.has_value());
    EXPECT_EQ(r.families->known, 5u);
    EXPECT_EQ(r.families->unknown, 1u);
    EXPECT_EQ(r.families->families, 3u);
    EXPECT_DOUBLE_EQ(r.families->diversity, 3.0 / 5.0);
    // Two components of 3: the first found, {0,1,2}, is the largest.
    EXPECT_EQ(r.families->largest_component_families, 1u);
    EXPECT_EQ(stratum(r, "family").population, 3u);  // rows 0, 3 and 4
    EXPECT_EQ(stratum(r, "family").rows, 3u);
    EXPECT_EQ(r.family_resampling.rfind("family stratum", 0), 0u);
    EXPECT_NE(graph_quality_json(r).find("\"families\":{\"known\":5,\"unknown\":1,\"families\":3"),
              std::string::npos);
    // A family is represented by its lowest row.
    const std::unordered_map<EntityId, std::string> one{{1, "a"}, {2, "a"}, {4, "a"}};
    r = graph_quality(g, *index_, 2, 10, 1, &one);
    ASSERT_EQ(stratum(r, "family").rows, 1u);
    EXPECT_EQ(stratum(r, "family").worst_node, 1u);
}

TEST_F(GraphQualityTest, TheReciprocalRateMatchesExactNeighborLists)
{
    build(120);
    constexpr std::size_t k = 4;
    Graph g = exact_graph(k);
    const auto r = graph_quality(g, *index_, k, 1000, 1);  // every row sampled
    std::vector<std::set<EntityId>> lists(120);
    for (EntityId e = 0; e < 120; ++e)
        for (const auto& x : index_->exact_search(vectors_[e].data(), k + 1))
            if (x.entity_id != e && lists[e].size() < k) lists[e].insert(x.entity_id);
    uint64_t mutual = 0, pairs = 0;
    for (EntityId u = 0; u < 120; ++u)
        for (const EntityId v : lists[u]) {
            ++pairs;
            mutual += lists[v].count(u);
        }
    EXPECT_EQ(r.reciprocal_pairs, pairs);
    ASSERT_TRUE(r.reciprocal_rate.has_value());
    EXPECT_DOUBLE_EQ(*r.reciprocal_rate, static_cast<double>(mutual) / static_cast<double>(pairs));
    EXPECT_LT(*r.reciprocal_rate, 1.0);  // kNN is not symmetric on random points
    // Nothing sampled: no rate.
    EXPECT_FALSE(graph_quality(g, *index_, k, 0, 1).reciprocal_rate.has_value());
}
