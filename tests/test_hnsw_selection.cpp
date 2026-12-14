// tests/test_hnsw_selection.cpp
// ============================================================================
// Apeiron — HNSW neighbor selection and negative inner products (spec v1.1
// S1-11 "Repairing HNSW", T08)
// ============================================================================
//
// T08: "Negative IP, duplicate ties, filtering, self exclusion and rank
// witnesses." Exact reference, ties, self exclusion and witnesses are
// covered by test_search_harness.cpp; this file covers construction:
//   - parameters are validated before narrowing (M >= 2, M <= 127,
//     ef_construction >= M, layer bounds);
//   - the selection policy is persisted with the index;
//   - with all-negative inner-product distances the simple overflow keeps
//     the nearest (it used to evict slot 0 every time);
//   - diversified selection keeps clustered data connected where the
//     simple policy strands most of it, and its lists respect caps,
//     unique targets and levels;
//   - duplicate vectors and ties build reproducibly.
// ============================================================================

#include "apeiron/core/HNSWIndex.hpp"
#include "apeiron/core/HyperArena.hpp"
#include "apeiron/core/SearchHarness.hpp"
#include "apeiron/core/SimdVec.hpp"

#include "test_helpers.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <filesystem>
#include <memory>
#include <random>
#include <stdexcept>
#include <vector>

using namespace apeiron;
using namespace apeiron::core;
using apeiron::test::TempFile;

namespace {

constexpr uint32_t kDim = 16;

class HnswSelectionTest : public ::testing::Test {
protected:
    void SetUp() override { open_arena(); }

    void open_arena()
    {
        ArenaOptions opts{};
        opts.path = tmp_.path();
        opts.size_mb = 32;
        opts.entity_capacity = 20'000;
        opts.create_if_missing = true;
        arena_ = std::make_unique<HyperArena>(opts);
    }

    HNSWConfig config(NeighborSelection selection, simd::Metric metric, uint16_t M = 8) const
    {
        HNSWConfig cfg;
        cfg.M = M;
        cfg.ef_construction = 64;
        cfg.ef_search = 32;
        cfg.max_layers = 4;
        cfg.dim = kDim;
        cfg.seed = 11;
        cfg.metric = metric;
        cfg.selection = selection;
        return cfg;
    }

    std::unique_ptr<HNSWIndex> build(const HNSWConfig& cfg)
    {
        auto idx = std::make_unique<HNSWIndex>(*arena_, cfg, accessor());
        for (EntityId e = 0; e < vectors_.size(); ++e) {
            (void)arena_->entities().allocate();
            EXPECT_TRUE(idx->insert(e).has_value());
        }
        return idx;
    }

    std::function<const float*(EntityId)> accessor()
    {
        return [this](EntityId e) -> const float* {
            return e < vectors_.size() ? vectors_[e].data() : nullptr;
        };
    }

    void clustered(std::size_t n, std::size_t clusters, float spread, uint64_t seed)
    {
        std::mt19937_64 rng(seed);
        std::normal_distribution<float> g(0.0f, 1.0f);
        std::vector<std::vector<float>> centers(clusters, std::vector<float>(kDim));
        for (auto& c : centers) for (auto& x : c) x = g(rng);
        vectors_.clear();
        for (std::size_t i = 0; i < n; ++i) {
            std::vector<float> v = centers[i % clusters];
            for (auto& x : v) x += spread * g(rng);
            vectors_.push_back(std::move(v));
        }
    }

    TempFile tmp_;
    std::unique_ptr<HyperArena> arena_;
    std::vector<std::vector<float>> vectors_;
};

} // namespace

TEST(HnswConfig, ParametersAreValidatedBeforeNarrowing)
{
    HNSWConfig ok;
    EXPECT_EQ(ok.error(), "");
    HNSWConfig c = ok;
    c.M = 1;
    EXPECT_NE(c.error().find("at least 2"), std::string::npos);
    c = ok;
    c.M = 128;  // layer 0 would need 256 links in a one-byte count
    EXPECT_NE(c.error().find("at most 127"), std::string::npos);
    c = ok;
    c.M = 127;
    c.ef_construction = 127;
    EXPECT_EQ(c.error(), "");
    c.ef_construction = 126;
    EXPECT_NE(c.error().find("ef_construction must be at least M"), std::string::npos);
    c = ok;
    c.max_layers = 0;
    EXPECT_NE(c.error().find("max_layers"), std::string::npos);
}

TEST_F(HnswSelectionTest, InvalidParametersRefuseANewIndex)
{
    HNSWConfig bad = config(NeighborSelection::Simple, simd::Metric::L2, 128);
    EXPECT_THROW(HNSWIndex(*arena_, bad, accessor()), std::invalid_argument);
}

TEST_F(HnswSelectionTest, SelectionIsPersistedWithTheIndex)
{
    clustered(50, 5, 0.3f, 3);
    {
        auto idx = build(config(NeighborSelection::Diversified, simd::Metric::L2));
        EXPECT_EQ(idx->selection(), NeighborSelection::Diversified);
    }
    // Reopened under a different configuration: the index keeps its recipe.
    HNSWIndex again(*arena_, config(NeighborSelection::Simple, simd::Metric::L2), accessor());
    EXPECT_EQ(again.selection(), NeighborSelection::Diversified);
    EXPECT_EQ(again.node_count(), 50u);
}

TEST_F(HnswSelectionTest, AllNegativeInnerProductKeepsTheNearestOnOverflow)
{
    // Positive coordinates: every inner product is positive, so every
    // distance -<x, y> is negative. With M = 2 each layer-0 list (cap 4)
    // overflows constantly, which is where the farthest is chosen.
    std::mt19937_64 rng(5);
    std::uniform_real_distribution<float> u(0.05f, 1.0f);
    vectors_.clear();
    for (int i = 0; i < 400; ++i) {
        std::vector<float> v(kDim);
        for (auto& x : v) x = u(rng);
        vectors_.push_back(std::move(v));
    }
    auto idx = build(config(NeighborSelection::Simple, simd::Metric::IP, 2));
    EXPECT_EQ(idx->link_problem(), "");
    // A zero-seeded "farthest" never beats a negative distance, so every
    // overflow overwrote slot 0 and the lists filled with late arrivals.
    // Retrieval shows it directly:
    const auto report = recall_curve(*idx, 5, {64}, 200, 1);
    ASSERT_EQ(report.curve.size(), 1u);
    EXPECT_GT(report.curve[0].recall, 0.6) << "overflow evicted the wrong link";
}

TEST_F(HnswSelectionTest, NegativeDistanceOverflowEvictsTheFarthestNotSlotZero)
{
    // A hub A = 10·e and B1..B10 = s·e with s = 1..10, inserted in that
    // order. Under inner product d(A, Bs) = -10s: all negative, nearer for
    // larger s. Every B selects A first, so A's layer-0 list (cap 4 with
    // M = 2) overflows six times and must end with B7..B10. The legacy
    // zero seed never found a "farther" link than 0 and overwrote slot 0
    // each time, ending with {B10, B2, B3, B4}.
    vectors_.clear();
    std::vector<float> a(kDim, 0.0f);
    a[0] = 10.0f;
    vectors_.push_back(a);
    for (int s = 1; s <= 10; ++s) {
        std::vector<float> b(kDim, 0.0f);
        b[0] = static_cast<float>(s);
        vectors_.push_back(b);
    }
    auto idx = build(config(NeighborSelection::Simple, simd::Metric::IP, 2));
    ASSERT_EQ(idx->node_entity(0), 0u);
    auto hub = idx->neighbors_of(0, 0);
    std::sort(hub.begin(), hub.end());
    EXPECT_EQ(hub, (std::vector<uint32_t>{7, 8, 9, 10}));
    EXPECT_EQ(idx->link_problem(), "");
}

TEST_F(HnswSelectionTest, DiversifiedKeepsClusteredDataConnected)
{
    clustered(1500, 30, 0.35f, 7);
    double simple_recall = 0.0;
    uint32_t simple_reach = 0;
    {
        auto simple = build(config(NeighborSelection::Simple, simd::Metric::Cosine));
        const auto r = recall_curve(*simple, 10, {64}, 300, 1);
        simple_recall = r.curve[0].recall;
        simple_reach = r.reachable;
        EXPECT_EQ(r.link_problem, "");
    }
    arena_.reset();
    std::filesystem::remove(tmp_.path());
    open_arena();
    auto div = build(config(NeighborSelection::Diversified, simd::Metric::Cosine));
    const auto r = recall_curve(*div, 10, {64}, 300, 1);
    EXPECT_EQ(r.selection, "diversified");
    EXPECT_EQ(r.link_problem, "");
    EXPECT_GE(r.reachable, 1485u);  // >= 99% from the entry point
    EXPECT_GE(r.curve[0].recall, 0.95);
    EXPECT_GT(r.curve[0].recall, simple_recall);
    EXPECT_GT(r.reachable, simple_reach);
}

TEST_F(HnswSelectionTest, DuplicatesAndTiesBuildReproducibly)
{
    // Many exact duplicates: every comparison among them is a tie, which
    // the total order (distance, node id) settles the same way each run.
    clustered(30, 3, 0.2f, 9);
    for (int copy = 0; copy < 3; ++copy) {
        for (int i = 0; i < 30; ++i) vectors_.push_back(vectors_[static_cast<std::size_t>(i)]);
    }
    std::vector<std::vector<uint32_t>> first;
    {
        auto idx = build(config(NeighborSelection::Diversified, simd::Metric::L2));
        EXPECT_EQ(idx->link_problem(), "");
        for (uint32_t u = 0; u < idx->node_count(); ++u) first.push_back(idx->neighbors_of(u, 0));
    }
    arena_.reset();
    std::filesystem::remove(tmp_.path());
    open_arena();
    auto again = build(config(NeighborSelection::Diversified, simd::Metric::L2));
    for (uint32_t u = 0; u < again->node_count(); ++u) {
        EXPECT_EQ(again->neighbors_of(u, 0), first[u]) << "node " << u;
    }
    // A duplicate's exact twin is found at distance 0.
    const auto hits = again->search(vectors_[0].data(), 4, 64);
    ASSERT_FALSE(hits.empty());
    EXPECT_FLOAT_EQ(hits.front().distance, 0.0f);
}
