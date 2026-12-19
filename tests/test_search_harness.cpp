// tests/test_search_harness.cpp
// ============================================================================
// Apeiron — exact reference, stable ties and the recall harness (spec v1.1
// S1-11, T08: "Negative IP, duplicate ties, filtering, self exclusion and
// rank witnesses")
// ============================================================================
//
//   - Duplicate vectors tie; ties rank by entity id in search() and
//     exact_search(), identically on every call.
//   - exact_search() equals an independent brute force in (distance, id)
//     order for L2, cosine and IP.
//   - IP distances are negative dot products: search() returns the largest
//     inner products first, matching the exact reference, and the kNN
//     analysis length is the recomputed cosine distance — nonnegative and
//     finite — instead of a negative length with an unbounded 1/(1+d).
//   - Retired entities never appear; asking for more than remain reports
//     underfill; SearchStats counts distance evaluations.
//   - recall_curve() excludes self, reaches recall 1 with a full beam, and
//     every rank witness is a real miss at its stated exact rank.
// ============================================================================

#include "apeiron/core/HNSWIndex.hpp"
#include "apeiron/core/HyperArena.hpp"
#include "apeiron/core/SearchHarness.hpp"
#include "apeiron/core/SimdVec.hpp"

#include "test_helpers.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <map>
#include <memory>
#include <random>
#include <vector>

using namespace apeiron;
using namespace apeiron::core;
using apeiron::test::TempFile;

namespace {

constexpr uint32_t kDim = 16;

class SearchHarnessTest : public ::testing::Test {
protected:
    void SetUp() override
    {
        ArenaOptions opts{};
        opts.path = tmp_.path();
        opts.size_mb = 16;
        opts.entity_capacity = 10'000;
        opts.create_if_missing = true;
        arena_ = std::make_unique<HyperArena>(opts);
    }

    /// Index `vectors` (entity id = position) under `metric`.
    std::unique_ptr<HNSWIndex> build(std::vector<std::vector<float>> vectors, simd::Metric metric,
                                     uint16_t ef_construction = 64)
    {
        vectors_ = std::move(vectors);
        HNSWConfig cfg{.M = 8, .ef_construction = ef_construction, .ef_search = 32,
                       .max_layers = 4, .dim = kDim, .seed = 11, .metric = metric};
        auto idx = std::make_unique<HNSWIndex>(*arena_, cfg, [this](EntityId e) -> const float* {
            return e < vectors_.size() ? vectors_[e].data() : nullptr;
        });
        for (EntityId e = 0; e < vectors_.size(); ++e) {
            (void)arena_->entities().allocate();
            EXPECT_TRUE(idx->insert(e).has_value());
        }
        return idx;
    }

    static std::vector<float> random_vec(std::mt19937_64& rng, float scale = 1.0f)
    {
        std::uniform_real_distribution<float> u(-1.0f, 1.0f);
        std::vector<float> v(kDim);
        for (auto& x : v) x = u(rng) * scale;
        return v;
    }

    /// Brute force in (distance, id) order, independent of the index.
    std::vector<SearchResult> brute(const float* q, std::size_t k, simd::Metric m) const
    {
        std::vector<SearchResult> out;
        for (EntityId e = 0; e < vectors_.size(); ++e) {
            out.push_back({e, simd::distance(q, vectors_[e].data(), kDim, m)});
        }
        std::sort(out.begin(), out.end(), [](const SearchResult& a, const SearchResult& b) {
            return a.distance < b.distance || (a.distance == b.distance && a.entity_id < b.entity_id);
        });
        out.resize(std::min(k, out.size()));
        return out;
    }

    TempFile tmp_;
    std::unique_ptr<HyperArena> arena_;
    std::vector<std::vector<float>> vectors_;
};

std::vector<EntityId> ids(const std::vector<SearchResult>& r)
{
    std::vector<EntityId> out;
    for (const auto& x : r) out.push_back(x.entity_id);
    return out;
}

} // namespace

TEST_F(SearchHarnessTest, DuplicateTiesRankByEntityIdEveryTime)
{
    std::mt19937_64 rng(3);
    const auto base = random_vec(rng);
    std::vector<std::vector<float>> vs;
    for (int i = 0; i < 40; ++i) vs.push_back(random_vec(rng));
    for (int i = 0; i < 12; ++i) vs.push_back(base);  // entities 40..51 tie exactly
    auto idx = build(vs, simd::Metric::L2);

    const auto first = idx->search(base.data(), 8, 200);
    ASSERT_EQ(first.size(), 8u);
    for (std::size_t i = 0; i < first.size(); ++i) {
        EXPECT_EQ(first[i].entity_id, 40u + i);  // all at distance 0, by id
        EXPECT_EQ(first[i].distance, 0.0f);
    }
    for (int rep = 0; rep < 20; ++rep) EXPECT_EQ(ids(idx->search(base.data(), 8, 200)), ids(first));
    EXPECT_EQ(ids(idx->exact_search(base.data(), 8)), ids(first));
}

TEST_F(SearchHarnessTest, ExactSearchMatchesBruteForceForEveryMetric)
{
    for (auto metric : {simd::Metric::L2, simd::Metric::Cosine, simd::Metric::IP}) {
        SCOPED_TRACE(static_cast<int>(metric));
        std::mt19937_64 rng(17);
        std::vector<std::vector<float>> vs;
        for (int i = 0; i < 150; ++i) vs.push_back(random_vec(rng));
        TearDown();
        arena_.reset();
        std::filesystem::remove(tmp_.path());
        SetUp();
        auto idx = build(vs, metric);
        for (int q = 0; q < 10; ++q) {
            const auto query = random_vec(rng);
            const auto got = idx->exact_search(query.data(), 12);
            const auto want = brute(query.data(), 12, metric);
            ASSERT_EQ(ids(got), ids(want));
            for (std::size_t i = 0; i < got.size(); ++i) EXPECT_FLOAT_EQ(got[i].distance, want[i].distance);
        }
    }
}

TEST_F(SearchHarnessTest, NegativeInnerProductsRankAndProjectSafely)
{
    std::mt19937_64 rng(23);
    std::vector<std::vector<float>> vs;
    for (int i = 0; i < 200; ++i) vs.push_back(random_vec(rng, 3.0f));  // dots well beyond ±1
    auto idx = build(vs, simd::Metric::IP, 200);
    std::size_t negative = 0;
    for (int q = 0; q < 20; ++q) {
        const auto query = random_vec(rng, 3.0f);
        // A beam covering every node is exhaustive. The graph walk alone
        // loses high-norm nodes under IP (they were unreachable at
        // ef = node count before the exact fallback).
        const auto approx = idx->search(query.data(), 10, idx->node_count());
        const auto exact = idx->exact_search(query.data(), 10);
        EXPECT_EQ(ids(approx), ids(exact));
        ASSERT_FALSE(exact.empty());
        EXPECT_LT(exact.front().distance, 0.0f);  // largest dot product first
        for (const auto& r : exact) {
            if (r.distance < -1.0f) ++negative;  // 1/(1+d) would be negative
            const float len = idx->analysis_length(query.data(), r.entity_id, r.distance);
            EXPECT_GE(len, 0.0f);
            EXPECT_LE(len, 2.0f);
            const float cosine = simd::distance_cosine(query.data(), vs[r.entity_id].data(), kDim);
            EXPECT_NEAR(len, cosine, 1e-5f);
            EXPECT_TRUE(std::isfinite(1.0f / (1.0f + len)));
        }
    }
    EXPECT_GT(negative, 0u) << "the fixture must reach distances below -1";

    // The harness measures IP like any metric: negative distances, a
    // real recall below 1 at a narrow beam, and witnesses that hold.
    const auto report = recall_curve(*idx, 10, {10, 50, 200}, 0, 1);
    EXPECT_EQ(report.metric, "ip");
    EXPECT_DOUBLE_EQ(report.curve.back().recall, 1.0);
    EXPECT_LT(report.curve.front().recall, 1.0);
}

TEST_F(SearchHarnessTest, RetiredEntitiesAreFilteredAndUnderfillIsReported)
{
    std::mt19937_64 rng(31);
    std::vector<std::vector<float>> vs;
    for (int i = 0; i < 30; ++i) vs.push_back(random_vec(rng));
    auto idx = build(vs, simd::Metric::Cosine);
    for (EntityId e = 0; e < 25; ++e) ASSERT_EQ(idx->retire_entity(e), 1u);

    SearchStats stats;
    const auto r = idx->search(vs[3].data(), 10, 0, &stats);
    EXPECT_EQ(r.size(), 5u);
    for (const auto& x : r) EXPECT_GE(x.entity_id, 25u);
    EXPECT_TRUE(stats.underfilled);
    EXPECT_GT(stats.distance_evaluations, 0u);
    EXPECT_GE(stats.final_ef, 10u);

    SearchStats exact_stats;
    const auto e = idx->exact_search(vs[3].data(), 10, &exact_stats);
    EXPECT_EQ(ids(e), ids(r));
    EXPECT_EQ(exact_stats.distance_evaluations, 5u);  // only eligible nodes are scored
    EXPECT_TRUE(exact_stats.underfilled);
}

TEST_F(SearchHarnessTest, RecallCurveExcludesSelfAndWitnessesRealMisses)
{
    std::mt19937_64 rng(41);
    std::vector<std::vector<float>> vs;
    for (int i = 0; i < 600; ++i) vs.push_back(random_vec(rng));
    vs.push_back(vs[5]);  // entity 600 duplicates entity 5
    auto idx = build(vs, simd::Metric::L2, 16);  // a weak graph, so small beams miss

    const auto report = recall_curve(*idx, 10, {1, 4, 1000}, 120, 9);
    EXPECT_EQ(report.queries, 120u);
    EXPECT_EQ(report.metric, "l2");
    ASSERT_EQ(report.curve.size(), 3u);
    EXPECT_DOUBLE_EQ(report.curve.back().recall, 1.0);  // full beam = exact
    EXPECT_GT(report.exact_mean_evaluations, 600.0);
    EXPECT_LT(report.curve.front().mean_evaluations, report.curve.back().mean_evaluations);

    // Same seed, same queries, same recall: the reproducible part.
    const auto again = recall_curve(*idx, 10, {1, 4, 1000}, 120, 9);
    for (std::size_t i = 0; i < 3; ++i) {
        EXPECT_DOUBLE_EQ(again.curve[i].recall, report.curve[i].recall);
        EXPECT_DOUBLE_EQ(again.curve[i].mean_evaluations, report.curve[i].mean_evaluations);
    }

    bool witnessed = false;
    for (const auto& p : report.curve) {
        if (p.min_recall >= 1.0) continue;
        witnessed = true;
        const auto& w = p.witness;
        // The witness is a real miss at its stated exact rank, self excluded.
        auto exact = idx->exact_search(vs[w.query].data(), 11);
        exact.erase(std::remove_if(exact.begin(), exact.end(),
                                   [&](const SearchResult& r) { return r.entity_id == w.query; }),
                    exact.end());
        exact.resize(10);
        ASSERT_GE(w.exact_rank, 1u);
        EXPECT_EQ(exact[w.exact_rank - 1].entity_id, w.missing);
        EXPECT_NE(w.missing, w.query);
        const auto approx = idx->search(vs[w.query].data(), 11, p.ef);
        for (const auto& r : approx) EXPECT_NE(r.entity_id, w.missing);
    }
    EXPECT_TRUE(witnessed) << "a weak graph at ef=1 should miss somewhere";

    // Self exclusion keeps a duplicate as a neighbor: 600 is 5's nearest.
    const auto full = recall_curve(*idx, 1, {1000}, 0, 1);
    EXPECT_EQ(full.queries, vs.size());
    EXPECT_DOUBLE_EQ(full.curve[0].recall, 1.0);
    EXPECT_NE(recall_report_json(report).find("\"witness\""), std::string::npos);
}

// ---- Operating point (spec RET-02, Part 20; review 7fea3c6 recall sweep) ----

TEST_F(SearchHarnessTest, OperatingPointIsTheSmallestWidthReachingTheTarget)
{
    std::mt19937_64 rng(43);
    std::vector<std::vector<float>> vs;
    for (int i = 0; i < 600; ++i) vs.push_back(random_vec(rng));
    auto idx = build(vs, simd::Metric::L2, 16);

    // Widths out of order: the choice is by width, not by list position.
    const auto report = recall_curve(*idx, 10, {1000, 1, 4}, 120, 9);
    ASSERT_EQ(report.curve.size(), 3u);
    for (const auto& p : report.curve) {
        EXPECT_LE(p.p50_latency_us, p.p95_latency_us);
        EXPECT_LE(p.p95_latency_us, p.p99_latency_us);
        EXPECT_LE(p.below_090, report.queries);
        if (p.min_recall >= 0.90) { EXPECT_EQ(p.below_090, 0u); }
        if (p.min_recall < 0.90) { EXPECT_GT(p.below_090, 0u); }  // some query fell below
    }

    const auto op = choose_operating_point(report, 1.0);
    ASSERT_TRUE(op.found);  // the full beam is exact
    EXPECT_DOUBLE_EQ(op.recall, 1.0);
    for (const auto& p : report.curve) {
        if (p.ef < op.ef) { EXPECT_LT(p.recall, 1.0) << "a smaller width already qualified"; }
    }

    const auto low = report.curve[1];  // ef 1
    const auto easy = choose_operating_point(report, low.recall);
    ASSERT_TRUE(easy.found);
    EXPECT_EQ(easy.ef, 1u);

    // No measured width reaches the target: not found, best reported.
    const auto narrow = recall_curve(*idx, 10, {1}, 120, 9);
    if (narrow.curve[0].recall < 1.0) {
        const auto none = choose_operating_point(narrow, 1.0);
        EXPECT_FALSE(none.found);
        EXPECT_DOUBLE_EQ(none.best_recall, narrow.curve[0].recall);
    }
    EXPECT_NE(recall_report_json(report).find("\"p99_latency_us\""), std::string::npos);
}
