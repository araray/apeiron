// tests/test_link_scores.cpp
// ============================================================================
// Apeiron — Link prediction model family (spec v1.1 Part 09, T04)
// ============================================================================
//
// The engine is checked against an independent enumerator written from the
// definitions alone: a dense adjacency matrix, simple paths by depth-first
// search, C_h, d_i and d_e counted per pair. It shares no code with
// LinkScores.cpp.
//
// ============================================================================

#include "apeiron/core/Graph.hpp"
#include "apeiron/query/Executor.hpp"
#include "apeiron/query/Parser.hpp"
#include "apeiron/systems/CannistraciHebb.hpp"
#include "apeiron/systems/LinkScores.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <map>
#include <numeric>
#include <random>
#include <set>
#include <vector>

using namespace apeiron;
using namespace apeiron::systems;
using core::EdgeType;
using core::Graph;

namespace {

constexpr LinkMethod kAll[] = {LinkMethod::CommonNeighbors, LinkMethod::ResourceAllocation,
                               LinkMethod::LegacyCn,        LinkMethod::Ch2L2,
                               LinkMethod::Ch3L2,           LinkMethod::Ch3L3};

// ---- Independent enumerator ---------------------------------------------------

struct Brute {
    uint32_t n = 0;
    std::vector<std::vector<uint8_t>> adj;

    explicit Brute(const Graph& g, bool evidence_only = true,
                   const std::set<uint32_t>& gone = {},
                   const std::set<std::pair<uint32_t, uint32_t>>& cut = {})
        : n(g.num_nodes()), adj(n, std::vector<uint8_t>(n, 0)) {
        for (uint32_t u = 0; u < n; ++u) {
            for (const auto& e : g.neighbors(u)) {
                if (e.target == u) continue;
                if (evidence_only && e.type == EdgeType::Hallucinated) continue;
                if (gone.count(u) || gone.count(e.target)) continue;
                if (cut.count({std::min(u, e.target), std::max(u, e.target)})) continue;
                adj[u][e.target] = adj[e.target][u] = 1;
            }
        }
    }

    uint32_t deg(uint32_t z) const {
        return static_cast<uint32_t>(std::count(adj[z].begin(), adj[z].end(), 1));
    }

    void dfs(uint32_t at, uint32_t v, uint32_t h, std::vector<uint32_t>& path,
             std::vector<std::vector<uint32_t>>& out) const {
        if (path.size() == h + 1) {
            if (at == v) out.push_back(path);
            return;
        }
        for (uint32_t w = 0; w < n; ++w) {
            if (!adj[at][w]) continue;
            if (std::find(path.begin(), path.end(), w) != path.end()) continue;
            if (w == v && path.size() != h) continue;  // v only as the last vertex
            path.push_back(w);
            dfs(w, v, h, path, out);
            path.pop_back();
        }
    }

    std::vector<std::vector<uint32_t>> paths(uint32_t u, uint32_t v, uint32_t h) const {
        std::vector<std::vector<uint32_t>> out;
        std::vector<uint32_t> path{u};
        dfs(u, v, h, path, out);
        return out;
    }

    double score(uint32_t u, uint32_t v, LinkMethod m) const {
        if (adj[u][v]) return 0.0;
        const uint32_t h = m == LinkMethod::Ch3L3 ? 3 : 2;
        const auto ps = paths(u, v, h);
        std::set<uint32_t> C;
        for (const auto& p : ps)
            for (std::size_t k = 1; k + 1 < p.size(); ++k) C.insert(p[k]);
        auto di = [&](uint32_t z) {
            uint32_t c = 0;
            for (const uint32_t y : C) c += adj[z][y];
            return c;
        };
        auto de = [&](uint32_t z) {
            uint32_t c = 0;
            for (uint32_t y = 0; y < n; ++y)
                if (adj[z][y] && !C.count(y) && y != u && y != v) ++c;
            return c;
        };
        double s = 0.0;
        if (h == 2) {
            for (const uint32_t z : C) {
                const double d = deg(z), c2 = static_cast<double>(C.size());
                switch (m) {
                    case LinkMethod::CommonNeighbors: s += 1.0; break;
                    case LinkMethod::ResourceAllocation: s += 1.0 / d; break;
                    case LinkMethod::LegacyCn: s += 1.0 / (1.0 + std::max(0.0, d - c2)); break;
                    case LinkMethod::Ch2L2: s += (1.0 + di(z)) / (1.0 + de(z)); break;
                    case LinkMethod::Ch3L2: s += 1.0 / (1.0 + de(z)); break;
                    case LinkMethod::Ch3L3: break;
                }
            }
            if (m == LinkMethod::LegacyCn) s = static_cast<float>(s);
        } else {
            for (const auto& p : ps) s += 1.0 / std::sqrt((1.0 + de(p[1])) * (1.0 + de(p[2])));
        }
        return s;
    }

    /// Every eligible pair (u < v) with its score, by the Part 09 order.
    std::vector<std::tuple<uint32_t, uint32_t, double>> ranked(LinkMethod m, double threshold) const {
        std::vector<std::tuple<uint32_t, uint32_t, double>> out;
        for (uint32_t u = 0; u < n; ++u)
            for (uint32_t v = u + 1; v < n; ++v) {
                const double s = score(u, v, m);
                if (s > 0.0 && s >= threshold) out.emplace_back(u, v, s);
            }
        std::sort(out.begin(), out.end(), [](const auto& a, const auto& b) {
            if (std::get<2>(a) != std::get<2>(b)) return std::get<2>(a) > std::get<2>(b);
            if (std::get<0>(a) != std::get<0>(b)) return std::get<0>(a) < std::get<0>(b);
            return std::get<1>(a) < std::get<1>(b);
        });
        return out;
    }
};

Graph random_graph(uint32_t n, uint32_t m, uint32_t seed, bool some_predicted = false) {
    Graph g(n);
    std::mt19937 rng(seed);
    std::uniform_int_distribution<uint32_t> pick(0, n - 1);
    for (uint32_t k = 0; k < m; ++k) {
        const uint32_t a = pick(rng), b = pick(rng);
        if (a == b) continue;
        const bool predicted = some_predicted && (k % 7 == 0);
        if (k % 5 == 0) {
            g.add_directed_edge(a, b, 1.0f, 1.0f,
                                predicted ? EdgeType::Hallucinated : EdgeType::Original);
        } else {
            g.add_edge(a, b, 1.0f, 1.0f,
                       predicted ? EdgeType::Hallucinated : EdgeType::Original);
        }
    }
    return g;
}

Graph path0123(bool leaf = false) {
    Graph g(leaf ? 5 : 4);
    g.add_edge(0, 1);
    g.add_edge(1, 2);
    g.add_edge(2, 3);
    if (leaf) g.add_edge(1, 4);
    return g;
}

/// u=0, v=1, a=2, b=3: u and v both adjacent to a and b.
Graph diamond(bool ab) {
    Graph g(4);
    g.add_edge(0, 2);
    g.add_edge(0, 3);
    g.add_edge(1, 2);
    g.add_edge(1, 3);
    if (ab) g.add_edge(2, 3);
    return g;
}

LinkScoreConfig cfg_for(LinkMethod m, uint32_t max = 1000) {
    LinkScoreConfig c;
    c.method = m;
    c.max = max;
    return c;
}

}  // namespace

// ---- Worked controls (Part 09) -------------------------------------------------

TEST(LinkScores, WorkedControlsOnAPath) {
    const Graph g = path0123();
    EXPECT_DOUBLE_EQ(link_score(g, 0, 2, LinkMethod::LegacyCn), 0.5);
    EXPECT_DOUBLE_EQ(link_score(g, 0, 2, LinkMethod::Ch3L2), 1.0);
    EXPECT_DOUBLE_EQ(link_score(g, 0, 2, LinkMethod::Ch3L3), 0.0);
    EXPECT_DOUBLE_EQ(link_score(g, 0, 3, LinkMethod::Ch3L2), 0.0);
    EXPECT_DOUBLE_EQ(link_score(g, 0, 3, LinkMethod::Ch3L3), 1.0);
    const Graph leafy = path0123(true);
    EXPECT_DOUBLE_EQ(link_score(leafy, 0, 3, LinkMethod::Ch3L3), 1.0 / std::sqrt(2.0));
}

TEST(LinkScores, WorkedControlsOnADiamond) {
    EXPECT_DOUBLE_EQ(link_score(diamond(true), 0, 1, LinkMethod::Ch3L2), 2.0);
    EXPECT_DOUBLE_EQ(link_score(diamond(true), 0, 1, LinkMethod::Ch3L3), 2.0);
    EXPECT_DOUBLE_EQ(link_score(diamond(false), 0, 1, LinkMethod::Ch3L2), 2.0);
    EXPECT_DOUBLE_EQ(link_score(diamond(false), 0, 1, LinkMethod::Ch3L3), 0.0);
    // The other baselines on the same diamond: two common neighbors of
    // degree 3 (with a–b) or 2.
    EXPECT_DOUBLE_EQ(link_score(diamond(true), 0, 1, LinkMethod::CommonNeighbors), 2.0);
    EXPECT_DOUBLE_EQ(link_score(diamond(true), 0, 1, LinkMethod::ResourceAllocation), 2.0 / 3.0);
    EXPECT_DOUBLE_EQ(link_score(diamond(true), 0, 1, LinkMethod::Ch2L2), 4.0);  // (1+1)/(1+0) twice
    EXPECT_DOUBLE_EQ(link_score(diamond(false), 0, 1, LinkMethod::Ch2L2), 2.0);
}

TEST(LinkScores, MethodIdsRoundTripAndUnknownIsRefused) {
    for (const auto m : kAll) {
        const auto back = parse_link_method(link_method_id(m));
        ASSERT_TRUE(back.has_value());
        EXPECT_EQ(*back, m);
    }
    EXPECT_FALSE(parse_link_method("ch3_l3").has_value());  // the old mislabel
    EXPECT_FALSE(parse_link_method("").has_value());
}

// ---- Independent enumeration (T04) -----------------------------------------------

TEST(LinkScores, EveryMethodMatchesTheIndependentEnumerator) {
    for (uint32_t seed = 1; seed <= 6; ++seed) {
        const Graph g = random_graph(24, 50, seed, /*some_predicted=*/true);
        const Brute brute(g);
        for (const auto m : kAll) {
            SCOPED_TRACE(std::string(link_method_id(m)) + " seed " + std::to_string(seed));
            const auto expect = brute.ranked(m, 0.0);
            const auto got = score_links(g, cfg_for(m));
            ASSERT_EQ(got.status, PredictStatus::Complete);
            ASSERT_EQ(got.proposals.size(), expect.size());
            for (std::size_t k = 0; k < expect.size(); ++k) {
                EXPECT_EQ(got.proposals[k].source, std::get<0>(expect[k]));
                EXPECT_EQ(got.proposals[k].target, std::get<1>(expect[k]));
                EXPECT_NEAR(got.proposals[k].score, std::get<2>(expect[k]), 1e-12);
                const uint32_t h = link_method_length(m);
                EXPECT_EQ(got.proposals[k].paths,
                          brute.paths(std::get<0>(expect[k]), std::get<1>(expect[k]), h).size());
            }
            EXPECT_EQ(got.candidates_eligible, expect.size());
        }
    }
}

TEST(LinkScores, PredictedArcsSupportNothingUnlessAsked) {
    // 0–1–2 evidence, 2–3 predicted: (1,3) has a wedge only through a hypothesis.
    Graph g(4);
    g.add_edge(0, 1);
    g.add_edge(1, 2);
    g.add_edge(2, 3, 1.0f, 1.0f, EdgeType::Hallucinated);
    EXPECT_DOUBLE_EQ(link_score(g, 1, 3, LinkMethod::Ch3L2), 0.0);
    EXPECT_DOUBLE_EQ(link_score(g, 1, 3, LinkMethod::Ch3L2, /*evidence_only=*/false), 1.0);
}

TEST(LinkScores, LegacyMethodEqualsTheLegacyEngine) {
    for (uint32_t seed = 11; seed <= 16; ++seed) {
        const Graph g = random_graph(200, 700, seed, true);
        CannistraciHebbConfig old;
        old.max_proposals = 50;
        old.threshold = 0.2f;
        const auto a = CannistraciHebbSystem(old).predict(g);
        LinkScoreConfig c = cfg_for(LinkMethod::LegacyCn, 50);
        c.threshold = 0.2f;  // the same float threshold, widened
        const auto b = score_links(g, c);
        ASSERT_EQ(a.proposals.size(), b.proposals.size());
        for (std::size_t k = 0; k < a.proposals.size(); ++k) {
            EXPECT_EQ(a.proposals[k].source, b.proposals[k].source);
            EXPECT_EQ(a.proposals[k].target, b.proposals[k].target);
            EXPECT_EQ(static_cast<double>(a.proposals[k].ch_score), b.proposals[k].score);
        }
        EXPECT_EQ(a.candidates_evaluated, b.candidates_evaluated);
        EXPECT_EQ(a.candidates_above_threshold, b.candidates_eligible);
        EXPECT_EQ(a.wedge_estimate, b.wedge_estimate);
    }
}

// ---- Top-k and determinism (LNK-02) --------------------------------------------

TEST(LinkScores, CapZeroReturnsAnEmptyCompleteSetWithoutScanning) {
    const Graph g = random_graph(40, 100, 3);
    for (const auto m : kAll) {
        auto c = cfg_for(m, 0);
        const auto r = score_links(g, c);
        EXPECT_EQ(r.status, PredictStatus::Complete);
        EXPECT_TRUE(r.proposals.empty());
        EXPECT_EQ(r.candidates_evaluated, 0u);
        EXPECT_EQ(r.wedge_estimate, 0u);  // not even the projection was built
    }
}

namespace {

/// A weak wedge at small ids and a diamond (with a–b) at large ids, in
/// `order` of insertion, optionally renumbered by `perm`.
Graph motifs(const std::vector<uint32_t>& perm, bool reverse_insert, bool flip) {
    std::vector<std::pair<uint32_t, uint32_t>> es = {
        {0, 1}, {1, 2},                                  // wedge 0–1–2
        {10, 12}, {10, 13}, {11, 12}, {11, 13}, {12, 13}  // diamond u=10 v=11
    };
    if (reverse_insert) std::reverse(es.begin(), es.end());
    Graph g(14);
    for (auto [a, b] : es) {
        a = perm[a];
        b = perm[b];
        if (flip) std::swap(a, b);
        g.add_directed_edge(a, b);
    }
    return g;
}

}  // namespace

TEST(LinkScores, ALateHighScoreWinsTheOnlySlot) {
    std::vector<uint32_t> ident(14);
    std::iota(ident.begin(), ident.end(), 0u);
    std::vector<uint32_t> perm = ident;
    std::mt19937 rng(7);
    std::shuffle(perm.begin(), perm.end(), rng);
    for (const auto m : {LinkMethod::Ch3L2, LinkMethod::Ch2L2, LinkMethod::CommonNeighbors}) {
        for (const auto& p : {ident, perm}) {
            for (const bool rev : {false, true}) {
                for (const bool flip : {false, true}) {
                    const Graph g = motifs(p, rev, flip);
                    const auto r = score_links(g, cfg_for(m, 1));
                    ASSERT_EQ(r.proposals.size(), 1u);
                    const auto u = std::min(p[10], p[11]), v = std::max(p[10], p[11]);
                    EXPECT_EQ(r.proposals[0].source, u) << link_method_id(m);
                    EXPECT_EQ(r.proposals[0].target, v) << link_method_id(m);
                }
            }
        }
    }
}

TEST(LinkScores, EqualScoresBreakByEndpoints) {
    // Two identical wedges: 5–6–7 and 0–3–4. The lower source wins the slot.
    Graph g(8);
    g.add_edge(5, 6);
    g.add_edge(6, 7);
    g.add_edge(0, 3);
    g.add_edge(3, 4);
    const auto r = score_links(g, cfg_for(LinkMethod::Ch3L2, 1));
    ASSERT_EQ(r.proposals.size(), 1u);
    EXPECT_EQ(r.proposals[0].source, 0u);
    EXPECT_EQ(r.proposals[0].target, 4u);
}

TEST(LinkScores, WorkerCountsAgree) {
    const Graph g = random_graph(600, 2400, 21, true);
    for (const auto m : {LinkMethod::Ch3L2, LinkMethod::Ch3L3, LinkMethod::LegacyCn}) {
        LinkScoreConfig c = cfg_for(m, 40);
        c.threads = 1;
        const auto one = score_links(g, c);
        for (const uint32_t t : {2u, 5u, 16u}) {
            c.threads = t;
            const auto many = score_links(g, c);
            ASSERT_EQ(one.proposals.size(), many.proposals.size());
            for (std::size_t k = 0; k < one.proposals.size(); ++k) {
                EXPECT_EQ(one.proposals[k].source, many.proposals[k].source);
                EXPECT_EQ(one.proposals[k].target, many.proposals[k].target);
                EXPECT_EQ(one.proposals[k].score, many.proposals[k].score);
                EXPECT_EQ(one.proposals[k].witnesses, many.proposals[k].witnesses);
            }
            EXPECT_EQ(one.candidates_evaluated, many.candidates_evaluated);
            EXPECT_EQ(one.candidates_eligible, many.candidates_eligible);
        }
    }
}

TEST(LinkScores, MaxWorkGivesTheSamePartialCutForAnyWorkerCount) {
    const Graph g = random_graph(600, 2400, 22);
    LinkScoreConfig c = cfg_for(LinkMethod::Ch3L2, 20);
    c.max_work = 5000;
    c.threads = 1;
    const auto one = score_links(g, c);
    ASSERT_EQ(one.status, PredictStatus::Partial);
    EXPECT_LE(one.candidates_evaluated, 5000u);
    EXPECT_GT(one.next_source, 0u);
    EXPECT_LT(one.next_source, 600u);
    for (const uint32_t t : {3u, 8u}) {
        c.threads = t;
        const auto many = score_links(g, c);
        EXPECT_EQ(many.status, PredictStatus::Partial);
        EXPECT_EQ(many.next_source, one.next_source);
        EXPECT_EQ(many.candidates_evaluated, one.candidates_evaluated);
        ASSERT_EQ(many.proposals.size(), one.proposals.size());
        for (std::size_t k = 0; k < one.proposals.size(); ++k)
            EXPECT_EQ(many.proposals[k].score, one.proposals[k].score);
    }
    // Every proposal comes from a source before the cut.
    for (const auto& p : one.proposals) EXPECT_LT(p.source, one.next_source);
}

TEST(LinkScores, ThresholdIsAlgorithmSpecificAndZeroScoresNeverQualify) {
    const Graph g = random_graph(30, 70, 5);
    const Brute brute(g);
    LinkScoreConfig c = cfg_for(LinkMethod::Ch2L2);
    c.threshold = 1.5;  // above one: CH2-L2 terms can exceed one
    const auto r = score_links(g, c);
    const auto expect = brute.ranked(LinkMethod::Ch2L2, 1.5);
    ASSERT_EQ(r.proposals.size(), expect.size());
    for (const auto& p : r.proposals) EXPECT_GE(p.score, 1.5);
    // A pair joined only through paths of length three scores zero under L2
    // and is not an L2 candidate at all.
    const auto l2 = score_links(path0123(), cfg_for(LinkMethod::Ch3L2));
    for (const auto& p : l2.proposals) EXPECT_FALSE(p.source == 0 && p.target == 3);
}

// ---- Universes (LNK-01) ------------------------------------------------------------

TEST(LinkScores, LocalUniverseIsGlobalFilteredBySeedEndpoints) {
    const Graph g = random_graph(60, 160, 31);
    for (const auto m : {LinkMethod::Ch3L2, LinkMethod::Ch3L3}) {
        // Large enough that neither list is cut by max.
        const auto all = score_links(g, cfg_for(m, 100000));
        ASSERT_LT(all.proposals.size(), 100000u);
        LinkScoreConfig c = cfg_for(m, 100000);
        c.universe = LinkUniverse::Local;
        c.seeds = {7, 41, 7};
        const auto local = score_links(g, c);
        std::vector<std::pair<uint32_t, uint32_t>> want, got;
        for (const auto& p : all.proposals)
            if (p.source == 7 || p.target == 7 || p.source == 41 || p.target == 41)
                want.emplace_back(p.source, p.target);
        for (const auto& p : local.proposals) got.emplace_back(p.source, p.target);
        EXPECT_EQ(got.size(), want.size()) << link_method_id(m);
        EXPECT_EQ(got, want) << link_method_id(m);
        EXPECT_EQ(local.universe, LinkUniverse::Local);
    }
}

TEST(LinkScores, RerankScoresOnlyTheSuppliedPairs) {
    const Graph g = path0123(true);
    LinkScoreConfig c = cfg_for(LinkMethod::Ch3L3);
    c.universe = LinkUniverse::Rerank;
    c.pairs = {{3, 0}, {0, 1}, {2, 4}};  // reversed pair, an adjacent pair, an L3-empty pair
    const auto r = score_links(g, c);
    ASSERT_EQ(r.proposals.size(), 1u);
    EXPECT_EQ(r.proposals[0].source, 0u);
    EXPECT_EQ(r.proposals[0].target, 3u);
    EXPECT_DOUBLE_EQ(r.proposals[0].score, 1.0 / std::sqrt(2.0));
    EXPECT_EQ(r.candidates_evaluated, 2u);  // the adjacent pair is not a candidate
}

TEST(LinkScores, APairAboveThePathCapIsIncompleteNotTruncated) {
    // Hub pair 0,1 with five common neighbors; a lone wedge 10–11–12.
    Graph g(13);
    for (uint32_t z = 2; z <= 6; ++z) {
        g.add_edge(0, z);
        g.add_edge(1, z);
    }
    g.add_edge(10, 11);
    g.add_edge(11, 12);
    LinkScoreConfig c = cfg_for(LinkMethod::Ch3L2);
    c.max_paths_per_pair = 3;
    const auto r = score_links(g, c);
    EXPECT_GT(r.incomplete_pairs, 0u);
    for (const auto& p : r.proposals) {
        EXPECT_FALSE(p.source == 0 && p.target == 1) << "scored from a truncated family";
        EXPECT_LE(p.paths, 3u);
    }
    bool lone = false;
    for (const auto& p : r.proposals) lone |= p.source == 10 && p.target == 12;
    EXPECT_TRUE(lone);
}

// ---- Witnesses and provenance (LNK-03) -------------------------------------------

TEST(LinkScores, WitnessesAreTheStrongestPathsFirst) {
    // u=0, v=1; z=2 has no external neighbors, z=3 has two.
    Graph g(6);
    g.add_edge(0, 2);
    g.add_edge(1, 2);
    g.add_edge(0, 3);
    g.add_edge(1, 3);
    g.add_edge(3, 4);
    g.add_edge(3, 5);
    LinkScoreConfig c = cfg_for(LinkMethod::Ch3L2);
    c.universe = LinkUniverse::Rerank;
    c.pairs = {{0, 1}};
    c.witnesses = 1;
    const auto r = score_links(g, c);
    ASSERT_EQ(r.proposals.size(), 1u);
    ASSERT_EQ(r.proposals[0].witnesses.size(), 1u);
    EXPECT_EQ(r.proposals[0].witnesses[0], (std::vector<uint32_t>{0, 2, 1}));
    EXPECT_EQ(r.proposals[0].paths, 2u);
    EXPECT_EQ(r.proposals[0].internal, 2u);
}

TEST(LinkScores, ExplanationRecomputesTheScoreAndNamesExternalNeighbors) {
    const Graph g = random_graph(20, 45, 41);
    const Brute brute(g);
    for (const auto m : {LinkMethod::Ch3L2, LinkMethod::Ch3L3, LinkMethod::Ch2L2}) {
        const auto ranked = brute.ranked(m, 0.0);
        ASSERT_FALSE(ranked.empty());
        const auto [u, v, want] = ranked.front();
        const auto e = explain_link(g, u, v, m);
        EXPECT_NEAR(e.score, want, 1e-12);
        // The record is enough to recompute the score by hand.
        std::map<uint32_t, uint32_t> de;
        for (const auto& i : e.internal) {
            EXPECT_EQ(i.external.size(), i.d_external);
            EXPECT_EQ(i.degree, brute.deg(i.node));
            EXPECT_EQ(i.d_internal + i.d_external +
                          static_cast<uint32_t>(brute.adj[i.node][u] + brute.adj[i.node][v]),
                      i.degree);
            de[i.node] = i.d_external;
        }
        double again = 0.0;
        if (m == LinkMethod::Ch3L3) {
            ASSERT_EQ(e.contributions.size(), e.paths.size());
            for (const auto& p : e.paths) again += 1.0 / std::sqrt((1.0 + de[p[1]]) * (1.0 + de[p[2]]));
        } else {
            for (const auto c : e.contributions) again += c;
        }
        EXPECT_NEAR(again, e.score, 1e-12);
        EXPECT_EQ(e.paths, brute.paths(u, v, link_method_length(m)));
    }
}

TEST(LinkScores, ExcludingAWitnessRecomputesTheFamily) {
    // Diamond with a–b, plus a leaf on a: excluding the leaf raises CH3-L3;
    // excluding b changes the family itself.
    Graph g(5);
    g.add_edge(0, 2);
    g.add_edge(0, 3);
    g.add_edge(1, 2);
    g.add_edge(1, 3);
    g.add_edge(2, 3);
    g.add_edge(2, 4);
    const auto base = explain_link(g, 0, 1, LinkMethod::Ch3L3);
    const auto no_leaf = explain_link(g, 0, 1, LinkMethod::Ch3L3, {.nodes = {4}, .edges = {}});
    const auto no_b = explain_link(g, 0, 1, LinkMethod::Ch3L3, {.nodes = {3}, .edges = {}});
    const auto no_ab = explain_link(g, 0, 1, LinkMethod::Ch3L3, {.nodes = {}, .edges = {{3, 2}}});
    EXPECT_NEAR(base.score, 2.0 / std::sqrt(2.0), 1e-12);
    EXPECT_DOUBLE_EQ(no_leaf.score, 2.0);
    EXPECT_DOUBLE_EQ(no_b.score, 0.0);
    EXPECT_DOUBLE_EQ(no_ab.score, 0.0);
    EXPECT_EQ(no_leaf.excluded.nodes, (std::vector<uint32_t>{4}));
    // Each recomputation equals the enumerator on the graph without them.
    EXPECT_NEAR(no_leaf.score, Brute(g, true, {4}).score(0, 1, LinkMethod::Ch3L3), 1e-12);
    EXPECT_NEAR(no_ab.score, Brute(g, true, {}, {{2, 3}}).score(0, 1, LinkMethod::Ch3L3), 1e-12);
}

TEST(LinkScores, AnAdjacentPairIsExplainedAsNotACandidate) {
    const auto e = explain_link(path0123(), 0, 1, LinkMethod::Ch3L2);
    EXPECT_TRUE(e.adjacent);
    EXPECT_EQ(e.score, 0.0);
    EXPECT_TRUE(e.paths.empty());
}

TEST(LinkScores, EstimatesAreReportedBeforeScoring) {
    const Graph g = path0123(true);  // degrees 1,3,2,1,1
    const auto r = score_links(g, cfg_for(LinkMethod::Ch3L3));
    EXPECT_EQ(r.wedge_estimate, 3u + 1u);  // C(3,2) + C(2,2)
    // Edges (0,1):0·2 (1,2):2·1 (2,3):1·0 (1,4):2·0
    EXPECT_EQ(r.l3_estimate, 2u);
}

TEST(LinkScores, ListParsersRefuseMalformedInput) {
    EXPECT_EQ(*parse_link_nodes("3, 9,12"), (std::vector<uint32_t>{3, 9, 12}));
    EXPECT_FALSE(parse_link_nodes("").has_value());
    EXPECT_FALSE(parse_link_nodes("3,,4").has_value());
    EXPECT_FALSE(parse_link_nodes("-1").has_value());
    EXPECT_FALSE(parse_link_nodes("4294967296").has_value());
    const auto pairs = parse_link_pairs("0-3, 7-2");
    ASSERT_TRUE(pairs.has_value());
    EXPECT_EQ(pairs->size(), 2u);
    EXPECT_FALSE(parse_link_pairs("3-3").has_value());
    EXPECT_FALSE(parse_link_pairs("1-2-3").has_value());
    EXPECT_FALSE(parse_link_pairs("1").has_value());
}

// ---- CQL ----------------------------------------------------------------------------

namespace {

struct CqlFixture {
    Graph graph = path0123(true);
    query::ExecutorContext ctx;
    CqlFixture() { ctx.graph = &graph; }
    query::QueryResult run(const std::string& q) {
        query::Executor ex(ctx);
        return ex.run(q);
    }
};

}  // namespace

TEST(LinkScoresCql, PredictWithAMethodReportsWitnessesAndChangesNothingWithoutApply) {
    CqlFixture f;
    const auto arcs = f.graph.num_edges();
    const auto r = f.run("PREDICT method=ch3_l3_v1 apply=false");
    ASSERT_TRUE(r.success) << r.message;
    const auto* pr = std::get_if<query::PredictionResult>(&r.data);
    ASSERT_NE(pr, nullptr);
    EXPECT_EQ(pr->algorithm, "ch3_l3_v1");
    ASSERT_FALSE(pr->proposals.empty());
    EXPECT_EQ(pr->proposals[0].source, 0u);
    EXPECT_EQ(pr->proposals[0].target, 3u);
    EXPECT_EQ(pr->proposals[0].witnesses.front(), (std::vector<uint32_t>{0, 1, 2, 3}));
    EXPECT_EQ(f.graph.num_edges(), arcs);
    const std::string json = r.format_json();
    EXPECT_NE(json.find("\"l3_estimate\""), std::string::npos);
    EXPECT_NE(json.find("[[0,1,2,3]]"), std::string::npos);
    EXPECT_EQ(query::statement_effects(*query::parse("PREDICT apply=false")), query::kNoEffects);
    EXPECT_NE(query::statement_effects(*query::parse("PREDICT")), query::kNoEffects);
}

TEST(LinkScoresCql, LegacyDefaultIsUnchangedAndApplyInsertsTheProposals) {
    CqlFixture f;
    const auto r = f.run("PREDICT max=1");
    ASSERT_TRUE(r.success) << r.message;
    const auto& pr = std::get<query::PredictionResult>(r.data);
    EXPECT_EQ(pr.algorithm, "legacy_cn_v1");
    EXPECT_EQ(pr.links_inserted, 1u);
    // The float score is written at float precision.
    const std::string json = r.format_json();
    EXPECT_EQ(json.find("0.3333333432674408"), std::string::npos);
}

TEST(LinkScoresCql, UniverseOptionsAreCheckedBeforeAnythingRuns) {
    for (const char* bad : {"PREDICT method=ch3_l3", "PREDICT universe=local",
                            "PREDICT universe=rerank", "PREDICT seeds=\"1,2\"",
                            "PREDICT pairs=\"0-3\"", "PREDICT universe=local seeds=\"1,,2\"",
                            "PREDICT universe=rerank pairs=\"3-3\"", "PREDICT universe=everything",
                            "PREDICT witnesses=-1", "EXPLAIN LINK 0 0", "EXPLAIN 0 3",
                            "EXPLAIN LINK 0 3 method=nope", "EXPLAIN LINK 0 3 colour=1"}) {
        EXPECT_FALSE(query::parse(bad).has_value()) << bad;
    }
    CqlFixture f;
    const auto local = f.run("PREDICT method=ch3_l2_v1 universe=local seed_node=4 apply=false");
    ASSERT_TRUE(local.success) << local.message;
    for (const auto& p : std::get<query::PredictionResult>(local.data).proposals)
        EXPECT_TRUE(p.source == 4 || p.target == 4);
    const auto out = f.run("PREDICT universe=local seed_node=99 apply=false");
    EXPECT_FALSE(out.success);
    EXPECT_EQ(out.status, query::Status::InvalidInput);
    const auto rr = f.run("PREDICT method=ch3_l3_v1 universe=rerank pairs=\"3-0\" apply=false");
    ASSERT_TRUE(rr.success) << rr.message;
    EXPECT_EQ(std::get<query::PredictionResult>(rr.data).universe, "rerank");
}

TEST(LinkScoresCql, ExplainLinkGivesTheRecordAndTheEffectOfAnExclusion) {
    CqlFixture f;
    const auto r = f.run("EXPLAIN LINK 3 0 method=ch3_l3_v1 exclude_nodes=\"4\"");
    ASSERT_TRUE(r.success) << r.message;
    const auto& e = std::get<query::LinkExplanationResult>(r.data);
    EXPECT_EQ(e.source, 0u);
    EXPECT_EQ(e.target, 3u);
    EXPECT_DOUBLE_EQ(e.score, 1.0);
    ASSERT_TRUE(e.baseline_score.has_value());
    EXPECT_DOUBLE_EQ(*e.baseline_score, 1.0 / std::sqrt(2.0));
    EXPECT_NE(r.format().find("external"), std::string::npos);
    EXPECT_NE(r.format_json().find("\"baseline_score\""), std::string::npos);
    EXPECT_EQ(query::statement_effects(*query::parse("EXPLAIN LINK 0 3")), query::kNoEffects);
    // Round trip through the dump.
    const auto stmt = query::parse("explain link 0 3 method=ch3_l2_v1");
    ASSERT_TRUE(stmt.has_value());
    EXPECT_EQ(query::dump_ast(*stmt), "EXPLAIN LINK 0 3 method=\"ch3_l2_v1\"");
    const auto endpoint = f.run("EXPLAIN LINK 0 3 exclude_nodes=\"3\"");
    EXPECT_FALSE(endpoint.success);
}

TEST(LinkScoresCql, APartialScanIsReportedButNeverApplied) {
    Graph g = random_graph(400, 1600, 61);
    query::ExecutorContext ctx;
    ctx.graph = &g;
    const auto arcs = g.num_edges();
    query::Executor ex(ctx);
    const auto r = ex.run("PREDICT method=ch3_l2_v1 max=5 max_work=200");
    ASSERT_TRUE(r.success) << r.message;
    EXPECT_EQ(r.status, query::Status::Partial);
    const auto& pr = std::get<query::PredictionResult>(r.data);
    EXPECT_EQ(pr.status, "partial");
    EXPECT_FALSE(pr.proposals.empty());
    EXPECT_EQ(pr.links_inserted, 0u);
    EXPECT_EQ(g.num_edges(), arcs);
    EXPECT_NE(r.message.find("nothing was inserted"), std::string::npos);
    // The same request without the bound is complete and applies.
    const auto full = ex.run("PREDICT method=ch3_l2_v1 max=5");
    EXPECT_EQ(std::get<query::PredictionResult>(full.data).links_inserted, 5u);
    EXPECT_EQ(g.num_edges(), arcs + 10);
}

// ARC-02: blocks are cut by estimated path counts, so hubs sit in blocks of
// their own; the result and the max_work cut stay the same for any worker
// count on a graph whose work is concentrated at a few hubs.
TEST(LinkScores, HubHeavyGraphsGiveTheSameResultAndCutForAnyWorkerCount) {
    Graph g = random_graph(800, 1600, 23);
    for (uint32_t hub : {5u, 300u, 640u})
        for (uint32_t v = 0; v < 800; v += 3)
            if (v != hub) g.add_edge(hub, v);
    for (const auto m : {LinkMethod::Ch3L2, LinkMethod::Ch3L3}) {
        for (const uint64_t max_work : {kUnlimitedWork, uint64_t{20000}}) {
            LinkScoreConfig c = cfg_for(m, 30);
            c.max_work = max_work;
            c.threads = 1;
            const auto one = score_links(g, c);
            if (max_work != kUnlimitedWork) { EXPECT_EQ(one.status, PredictStatus::Partial); }
            for (const uint32_t t : {2u, 4u, 8u}) {
                c.threads = t;
                const auto many = score_links(g, c);
                EXPECT_EQ(many.status, one.status);
                EXPECT_EQ(many.next_source, one.next_source);
                EXPECT_EQ(many.candidates_evaluated, one.candidates_evaluated);
                ASSERT_EQ(many.proposals.size(), one.proposals.size());
                for (std::size_t k = 0; k < one.proposals.size(); ++k) {
                    EXPECT_EQ(many.proposals[k].source, one.proposals[k].source);
                    EXPECT_EQ(many.proposals[k].target, one.proposals[k].target);
                    EXPECT_EQ(many.proposals[k].score, one.proposals[k].score);
                }
            }
        }
    }
}
