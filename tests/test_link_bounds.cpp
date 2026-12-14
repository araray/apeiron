// tests/test_link_bounds.cpp
// ============================================================================
// Spec v1.1 T04 (LNK-01/02) — bounded, exact link prediction (wave 19)
// ============================================================================
//
// The predictor's contract, checked against an INDEPENDENT enumerator that
// shares no code with src/systems/CannistraciHebb.cpp: it walks every
// unordered pair, builds neighbor sets with std::set and applies the
// legacy_cn_v1 formula from the spec text.
//
//   - Worked controls from the spec (path 0–1–2–3, diamond).
//   - The returned list is the exact top-k (descending score, ascending
//     source, ascending target) for 1, 4 and 16 workers, bit for bit.
//   - A late high score: a weak wedge at small ids and a strong diamond at
//     large ids — with max=1 the diamond wins (the pre-wave-19 scan stopped
//     at the first proposal and returned the wedge).
//   - Renumbering, shuffled insertion and reversed orientation change
//     nothing but the labels.
//   - Zero means zero: max=0 scans nothing and inserts nothing; max_work=0
//     inserts nothing; a partial scan reports and never applies.
//   - Parallel edges and self-loops do not move a score (simple projection).
// ============================================================================

#include "apeiron/core/Graph.hpp"
#include "apeiron/systems/CannistraciHebb.hpp"
#include "apeiron/query/Executor.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <random>
#include <set>
#include <tuple>
#include <utility>
#include <vector>

using namespace apeiron;
using systems::CannistraciHebbConfig;
using systems::CannistraciHebbResult;
using systems::CannistraciHebbSystem;
using systems::PredictStatus;
using systems::ProposedLink;

namespace {

using Edge = std::pair<uint32_t, uint32_t>;

core::Graph build(uint32_t n, const std::vector<Edge>& edges) {
    core::Graph g(n);
    for (const auto& [a, b] : edges) g.add_edge(a, b);
    return g;
}

/// Independent reference: every unordered non-adjacent pair with at least
/// one common neighbor, scored straight from the spec formula.
struct Oracle {
    std::vector<ProposedLink> all;  ///< every candidate (any score)
    uint64_t candidates = 0;
};

Oracle enumerate(uint32_t n, const std::vector<Edge>& edges) {
    std::vector<std::set<uint32_t>> nb(n);
    for (const auto& [a, b] : edges) {
        if (a == b) continue;
        nb[a].insert(b);
        nb[b].insert(a);
    }
    Oracle o;
    for (uint32_t u = 0; u < n; ++u) {
        for (uint32_t v = u + 1; v < n; ++v) {
            if (nb[u].count(v)) continue;
            std::vector<uint32_t> cn;
            std::set_intersection(nb[u].begin(), nb[u].end(), nb[v].begin(), nb[v].end(),
                                  std::back_inserter(cn));
            if (cn.empty()) continue;
            ++o.candidates;
            double s = 0.0;
            for (uint32_t z : cn) {
                const double ext = std::max(0.0, static_cast<double>(nb[z].size()) -
                                                     static_cast<double>(cn.size()));
                s += 1.0 / (1.0 + ext);
            }
            o.all.push_back({u, v, static_cast<float>(s)});
        }
    }
    return o;
}

bool better(const ProposedLink& a, const ProposedLink& b) {
    if (a.ch_score != b.ch_score) return a.ch_score > b.ch_score;
    if (a.source != b.source) return a.source < b.source;
    return a.target < b.target;
}

std::vector<ProposedLink> top_k(std::vector<ProposedLink> all, float threshold, std::size_t k) {
    std::erase_if(all, [threshold](const ProposedLink& p) { return p.ch_score < threshold; });
    std::sort(all.begin(), all.end(), better);
    if (all.size() > k) all.resize(k);
    return all;
}

void expect_same_links(const std::vector<ProposedLink>& got,
                       const std::vector<ProposedLink>& want, const char* what) {
    ASSERT_EQ(got.size(), want.size()) << what;
    for (std::size_t i = 0; i < got.size(); ++i) {
        EXPECT_EQ(got[i].source, want[i].source) << what << " #" << i;
        EXPECT_EQ(got[i].target, want[i].target) << what << " #" << i;
        EXPECT_EQ(std::bit_cast<uint32_t>(got[i].ch_score),
                  std::bit_cast<uint32_t>(want[i].ch_score))
            << what << " #" << i << ": " << got[i].ch_score << " vs " << want[i].ch_score;
    }
}

CannistraciHebbResult run(const core::Graph& g, float threshold, uint32_t k,
                          uint32_t threads, uint64_t max_work = systems::kUnlimitedWork) {
    CannistraciHebbConfig cfg;
    cfg.threshold = threshold;
    cfg.max_proposals = k;
    cfg.threads = threads;
    cfg.max_work = max_work;
    return CannistraciHebbSystem(cfg).predict(g);
}

/// A random multigraph (parallel edges and self-loops included) large
/// enough to take the multi-worker path (>= 128 nodes).
std::vector<Edge> random_edges(uint32_t n, uint32_t m, uint64_t seed) {
    std::mt19937_64 rng(seed);
    std::uniform_int_distribution<uint32_t> pick(0, n - 1);
    std::vector<Edge> e;
    for (uint32_t i = 0; i < m; ++i) e.emplace_back(pick(rng), pick(rng));
    for (uint32_t i = 0; i < m / 20; ++i) e.push_back(e[i]);  // parallel copies
    return e;
}

} // namespace

TEST(LinkBounds, SpecWorkedControls) {
    // Path 0–1–2–3: (0,2) shares 1, d(1)=2, |C2|=1 → 1/(1+1) = 0.5.
    const auto path = build(4, {{0, 1}, {1, 2}, {2, 3}});
    const CannistraciHebbSystem ch;
    EXPECT_FLOAT_EQ(ch.score(path, 0, 2), 0.5f);
    EXPECT_FLOAT_EQ(ch.score(path, 0, 3), 0.0f);  // no common neighbor
    // Diamond u=0, v=3 with a, b = 1, 2 and the a–b edge: d(1)=d(2)=3,
    // |C2|=2 → each 1/(1+1) → 1.0; without a–b each d=2 → 1/(1+0) → 2.0.
    const auto diamond = build(4, {{0, 1}, {0, 2}, {1, 3}, {2, 3}, {1, 2}});
    EXPECT_FLOAT_EQ(ch.score(diamond, 0, 3), 1.0f);
    const auto open = build(4, {{0, 1}, {0, 2}, {1, 3}, {2, 3}});
    EXPECT_FLOAT_EQ(ch.score(open, 0, 3), 2.0f);
}

TEST(LinkBounds, ExactTopKAgreesWithIndependentEnumerationForEveryWorkerCount) {
    const uint32_t n = 400;
    const auto edges = random_edges(n, 1600, 42);
    const auto g = build(n, edges);
    const Oracle o = enumerate(n, edges);
    for (const float threshold : {0.0f, 0.3f, 1.0f}) {
        for (const uint32_t k : {1u, 7u, 100u, 1000000u}) {
            const auto want = top_k(o.all, threshold, k);
            const std::size_t above = static_cast<std::size_t>(std::count_if(
                o.all.begin(), o.all.end(),
                [threshold](const ProposedLink& p) { return p.ch_score >= threshold; }));
            for (const uint32_t threads : {1u, 4u, 16u}) {
                const auto r = run(g, threshold, k, threads);
                SCOPED_TRACE(::testing::Message() << "threshold=" << threshold << " k=" << k
                                                  << " threads=" << threads);
                EXPECT_EQ(r.status, PredictStatus::Complete);
                EXPECT_EQ(r.candidates_evaluated, o.candidates);
                EXPECT_EQ(r.candidates_above_threshold, above);
                EXPECT_EQ(r.next_source, n);
                expect_same_links(r.proposals, want, "top-k");
            }
        }
    }
}

TEST(LinkBounds, LateHighScoreWinsAtKOne) {
    // A weak star at small ids: hub 1 tied to 0, 2, 3, 4, 5 → every leaf
    // pair scores 1/(1+4) = 0.2. A strong open diamond at large ids:
    // 100–101, 100–102, 101–103, 102–103 → (100,103) and (101,102) both
    // score 2.0, and the tie goes to the smaller source.
    std::vector<Edge> e{{0, 1}, {1, 2}, {1, 3}, {1, 4}, {1, 5},
                        {100, 101}, {100, 102}, {101, 103}, {102, 103}};
    const auto g = build(104, e);
    for (const uint32_t threads : {1u, 16u}) {
        const auto r = run(g, 0.1f, 1, threads);
        ASSERT_EQ(r.proposals.size(), 1u);
        EXPECT_EQ(r.proposals[0].source, 100u);
        EXPECT_EQ(r.proposals[0].target, 103u);
        EXPECT_FLOAT_EQ(r.proposals[0].ch_score, 2.0f);
        EXPECT_GT(r.candidates_above_threshold, 1u);
    }
}

TEST(LinkBounds, RelabelingShufflingAndOrientationChangeOnlyLabels) {
    const uint32_t n = 200;
    const auto edges = random_edges(n, 700, 7);
    const auto base = run(build(n, edges), 0.2f, 50, 4);

    // Renumber with a random permutation, shuffle insertion order, reverse
    // every edge's orientation.
    std::vector<uint32_t> perm(n);
    std::iota(perm.begin(), perm.end(), 0u);
    std::mt19937_64 rng(99);
    std::shuffle(perm.begin(), perm.end(), rng);
    std::vector<Edge> moved;
    for (const auto& [a, b] : edges) moved.emplace_back(perm[b], perm[a]);
    std::shuffle(moved.begin(), moved.end(), rng);
    const auto relabeled = run(build(n, moved), 0.2f, 1000000, 1);

    // Map the relabeled full list back and take its top 50 under the
    // original labels: it must equal the original top 50.
    std::vector<uint32_t> inv(n);
    for (uint32_t i = 0; i < n; ++i) inv[perm[i]] = i;
    std::vector<ProposedLink> back;
    for (const auto& p : relabeled.proposals) {
        const uint32_t a = inv[p.source], b = inv[p.target];
        back.push_back({std::min(a, b), std::max(a, b), p.ch_score});
    }
    std::sort(back.begin(), back.end(), better);
    back.resize(std::min<std::size_t>(back.size(), 50));
    expect_same_links(base.proposals, back, "relabeled");
}

TEST(LinkBounds, EqualScoresBreakTiesByAscendingIds) {
    // Two identical disjoint wedges: equal scores, the smaller ids first.
    const auto g = build(10, {{7, 8}, {8, 9}, {0, 1}, {1, 2}});
    const auto r = run(g, 0.0f, 2, 1);
    ASSERT_EQ(r.proposals.size(), 2u);
    EXPECT_EQ(r.proposals[0].source, 0u);
    EXPECT_EQ(r.proposals[1].source, 7u);
    const auto one = run(g, 0.0f, 1, 1);
    ASSERT_EQ(one.proposals.size(), 1u);
    EXPECT_EQ(one.proposals[0].source, 0u);
}

TEST(LinkBounds, ZeroCapScansNothingAndInsertsNothing) {
    auto g = build(5, {{0, 1}, {1, 2}, {2, 3}, {3, 4}});
    const std::size_t before = g.num_edges();
    CannistraciHebbConfig cfg;
    cfg.max_proposals = 0;
    cfg.threshold = 0.0f;
    const auto r = CannistraciHebbSystem(cfg).predict_and_insert(g);
    EXPECT_TRUE(r.proposals.empty());
    EXPECT_EQ(r.candidates_evaluated, 0u);
    EXPECT_EQ(r.wedge_estimate, 0u);  // nothing ran
    EXPECT_EQ(r.links_inserted, 0u);
    EXPECT_EQ(r.status, PredictStatus::Complete);
    EXPECT_EQ(g.num_edges(), before);
}

TEST(LinkBounds, WorkLimitIsPartialDeterministicAndNeverApplied) {
    const uint32_t n = 400;
    const auto edges = random_edges(n, 1600, 11);
    const auto full = run(build(n, edges), 0.0f, 1000000, 1);
    ASSERT_GT(full.candidates_evaluated, 100u);
    const uint64_t limit = full.candidates_evaluated / 3;

    const auto seq = run(build(n, edges), 0.0f, 1000000, 1, limit);
    EXPECT_EQ(seq.status, PredictStatus::Partial);
    EXPECT_LE(seq.candidates_evaluated, limit);
    EXPECT_LT(seq.next_source, n);
    for (const auto& p : seq.proposals) EXPECT_LT(p.source, seq.next_source);
    for (const uint32_t threads : {4u, 16u}) {
        const auto par = run(build(n, edges), 0.0f, 1000000, threads, limit);
        EXPECT_EQ(par.status, PredictStatus::Partial);
        EXPECT_EQ(par.next_source, seq.next_source);
        EXPECT_EQ(par.candidates_evaluated, seq.candidates_evaluated);
        expect_same_links(par.proposals, seq.proposals, "partial");
    }

    // A partial scan reports but never inserts; max_work=0 does nothing.
    for (const uint64_t work : {limit, uint64_t{0}}) {
        auto g = build(n, edges);
        const std::size_t before = g.num_edges();
        CannistraciHebbConfig cfg;
        cfg.threshold = 0.0f;
        cfg.max_work = work;
        const auto r = CannistraciHebbSystem(cfg).predict_and_insert(g);
        EXPECT_EQ(r.status, PredictStatus::Partial);
        EXPECT_EQ(r.links_inserted, 0u);
        EXPECT_EQ(g.num_edges(), before);
    }
}

TEST(LinkBounds, ParallelEdgesAndSelfLoopsDoNotMoveScores) {
    const auto simple = build(4, {{0, 1}, {1, 2}, {2, 3}});
    const auto multi = build(4, {{0, 1}, {1, 0}, {1, 2}, {1, 2}, {2, 3}, {1, 1}});
    const CannistraciHebbSystem ch;
    EXPECT_EQ(ch.score(simple, 0, 2), ch.score(multi, 0, 2));
    const auto a = run(simple, 0.0f, 100, 1);
    const auto b = run(multi, 0.0f, 100, 1);
    expect_same_links(b.proposals, a.proposals, "multigraph");
    EXPECT_EQ(a.wedge_estimate, b.wedge_estimate);
}

// ---- Predictions never support predictions (review 7fea3c6 finding 08) ----

namespace {

core::Graph path_graph(uint32_t n)
{
    core::Graph g(n);
    for (uint32_t i = 0; i + 1 < n; ++i) g.add_edge(i, i + 1, 1.0f, 1.0f, core::EdgeType::Original);
    return g;
}

std::size_t pairs(const core::Graph& g)
{
    std::size_t p = 0;
    g.for_each_edge([&p](uint32_t s, const core::HalfEdge& e) { if (s < e.target) ++p; });
    return p;
}

}  // namespace

TEST(LinkEvidence, RepeatedScansOverUnchangedEvidenceAreStable)
{
    auto g = path_graph(12);
    systems::CannistraciHebbConfig cfg;
    cfg.threshold = 0.1f;
    systems::CannistraciHebbSystem ch(cfg);
    const auto first = ch.predict_and_insert(g);
    ASSERT_GT(first.links_inserted, 0u);
    const std::size_t after_first = pairs(g);
    for (int round = 0; round < 100; ++round) {
        systems::CannistraciHebbConfig c = cfg;
        c.threads = 1u + static_cast<uint32_t>(round % 4);  // 1..4 workers
        const auto again = systems::CannistraciHebbSystem(c).predict_and_insert(g);
        EXPECT_EQ(again.links_inserted, 0u) << "round " << round;
        ASSERT_EQ(again.proposals.size(), first.proposals.size());
        for (std::size_t i = 0; i < first.proposals.size(); ++i) {
            EXPECT_EQ(again.proposals[i].source, first.proposals[i].source);
            EXPECT_EQ(again.proposals[i].target, first.proposals[i].target);
            EXPECT_EQ(again.proposals[i].ch_score, first.proposals[i].ch_score);
        }
    }
    EXPECT_EQ(pairs(g), after_first);
    EXPECT_LT(pairs(g), 66u);
}

TEST(LinkEvidence, LegacyRecursiveModeStillReachesTheCompleteGraph)
{
    auto g = path_graph(12);
    systems::CannistraciHebbConfig cfg;
    cfg.threshold = 0.1f;
    cfg.evidence_only = false;
    systems::CannistraciHebbSystem ch(cfg);
    for (int round = 0; round < 6; ++round) (void)ch.predict_and_insert(g);
    EXPECT_EQ(pairs(g), 66u);  // the reported 11 -> 21 -> 38 -> 60 -> 66
}

TEST(LinkEvidence, CqlSupportOption)
{
    auto g = path_graph(12);
    query::ExecutorContext ctx;
    ctx.graph = &g;
    query::Executor exec(std::move(ctx));
    ASSERT_TRUE(exec.run("PREDICT threshold=0.1").success);
    const std::size_t after_first = pairs(g);
    const auto again = exec.run("PREDICT threshold=0.1");
    ASSERT_TRUE(again.success) << again.message;
    EXPECT_EQ(std::get<query::PredictionResult>(again.data).links_inserted, 0u);
    EXPECT_EQ(pairs(g), after_first);
    EXPECT_TRUE(exec.run("PREDICT threshold=0.1 support=all").success);
    EXPECT_GT(pairs(g), after_first);
    EXPECT_FALSE(exec.run("PREDICT support=maybe").success);

    // apply=false proposes and changes nothing.
    const std::size_t before_pure = pairs(g);
    const auto pure = exec.run("PREDICT threshold=0.1 support=all apply=false");
    ASSERT_TRUE(pure.success) << pure.message;
    EXPECT_FALSE(std::get<query::PredictionResult>(pure.data).proposals.empty());
    EXPECT_EQ(std::get<query::PredictionResult>(pure.data).links_inserted, 0u);
    EXPECT_EQ(pairs(g), before_pure);
    EXPECT_FALSE(exec.run("PREDICT apply=maybe").success);
}
