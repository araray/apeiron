// tests/test_lexical.cpp
// ============================================================================
// The lexical channel and reciprocal rank fusion (spec v1.1 Part 07,
// "Lexical and hybrid retrieval"): analyzer aprn.lex/1, BM25 with k1=1.2,
// b=0.75 and distinct query terms counted once, statistics over the
// eligible passages only, and weighted RRF with the spec's worked example.
// ============================================================================

#include "apeiron/systems/Lexical.hpp"

#include <gtest/gtest.h>

#include <cmath>
#include <string>
#include <vector>

using namespace apeiron::systems;

TEST(LexicalAnalyzer, LowercasesAsciiAndKeepsAccentsAndNonAsciiCase) {
    EXPECT_EQ(lexical_terms("Ação, ÉCOLE x-y snake_case 42"),
              (std::vector<std::string>{"ação", "École", "x", "y", "snake_case", "42"}));
    EXPECT_TRUE(lexical_terms(" ,.;- ").empty());
    // Accents are not folded: "acao" and "ação" are different terms.
    EXPECT_NE(lexical_terms("acao"), lexical_terms("ação"));
}

TEST(LexicalIndex, Bm25MatchesTheFormulaByHand) {
    const std::vector<std::string> docs = {"river delta river", "salt marsh", "river gauge reading at dawn"};
    const auto ix = LexicalIndex::build(3, [&](uint32_t d) { return docs[d]; });
    LexicalStats st;
    const auto hits = ix.search("river", nullptr, &st);
    EXPECT_EQ(st.visible, 3u);
    EXPECT_DOUBLE_EQ(st.average_length, 10.0 / 3.0);
    ASSERT_EQ(hits.size(), 2u);
    const double idf = std::log(1.0 + (3.0 - 2.0 + 0.5) / (2.0 + 0.5));
    const auto bm25 = [&](double tf, double len) {
        return idf * tf * 2.2 / (tf + 1.2 * (1.0 - 0.75 + 0.75 * len / (10.0 / 3.0)));
    };
    EXPECT_EQ(hits[0].doc, 0u);
    EXPECT_NEAR(hits[0].score, bm25(2, 3), 1e-12);
    EXPECT_EQ(hits[1].doc, 2u);
    EXPECT_NEAR(hits[1].score, bm25(1, 5), 1e-12);
    EXPECT_TRUE(ix.search("ocean", nullptr).empty());
}

TEST(LexicalIndex, ARepeatedQueryTermCountsOnce) {
    const std::vector<std::string> docs = {"river delta", "salt marsh river river"};
    const auto ix = LexicalIndex::build(2, [&](uint32_t d) { return docs[d]; });
    const auto once = ix.search("river", nullptr);
    const auto twice = ix.search("River river RIVER", nullptr);
    ASSERT_EQ(once.size(), twice.size());
    for (std::size_t i = 0; i < once.size(); ++i) {
        EXPECT_EQ(once[i].doc, twice[i].doc);
        EXPECT_DOUBLE_EQ(once[i].score, twice[i].score);
    }
}

TEST(LexicalIndex, StatisticsCoverOnlyEligiblePassages) {
    const std::vector<std::string> docs = {"river", "river", "salt"};
    const auto ix = LexicalIndex::build(3, [&](uint32_t d) { return docs[d]; });
    LexicalStats all, some;
    const auto a = ix.search("river", nullptr, &all);
    const auto b = ix.search("river", [](uint32_t d) { return d != 1; }, &some);
    EXPECT_EQ(all.visible, 3u);
    EXPECT_EQ(some.visible, 2u);
    ASSERT_EQ(b.size(), 1u);
    EXPECT_EQ(b[0].doc, 0u);
    // Document frequency drops from 2 to 1, so the term weighs more.
    EXPECT_GT(b[0].score, a[0].score);
    EXPECT_NEAR(b[0].score, std::log(1.0 + (2.0 - 1.0 + 0.5) / 1.5), 1e-12);  // tf=1, |d|=avg
}

TEST(ReciprocalRankFusion, TheSpecExampleBothChannelsBeatOneHighRank) {
    // A at ranks 1 and 20 scores 0.028893; B at ranks 3 and 3 scores 0.031746.
    std::vector<uint32_t> one(20), two(20);
    for (uint32_t i = 0; i < 20; ++i) {  // fillers each channel lists alone
        one[i] = 100 + i;
        two[i] = 200 + i;
    }
    const uint32_t A = 0, B = 1;
    one[0] = A;
    two[19] = A;
    one[2] = B;
    two[2] = B;
    const auto fused = reciprocal_rank_fusion({{"dense", 1.0, one}, {"lexical", 1.0, two}}, nullptr);
    ASSERT_GE(fused.size(), 2u);
    const auto find = [&](uint32_t d) {
        for (const auto& h : fused)
            if (h.doc == d) return h;
        return FusedHit{};
    };
    EXPECT_NEAR(find(A).score, 0.028893, 5e-7);
    EXPECT_NEAR(find(B).score, 0.031746, 5e-7);
    EXPECT_EQ(fused[0].doc, B);
    EXPECT_EQ(find(A).ranks, (std::vector<std::optional<uint32_t>>{1u, 20u}));
}

TEST(ReciprocalRankFusion, AbsentEntriesAddNothingWeightsScaleAndTiesUseTheGivenOrder) {
    const auto fused = reciprocal_rank_fusion({{"a", 2.0, {7, 8}}, {"b", 1.0, {9}}},
                                              [](uint32_t x, uint32_t y) { return x > y; });
    ASSERT_EQ(fused.size(), 3u);
    EXPECT_DOUBLE_EQ(fused[0].score, 2.0 / 61.0);
    EXPECT_EQ(fused[0].doc, 7u);
    EXPECT_FALSE(fused[0].ranks[1].has_value());
    // 8 (2/62) and 9 (1/61) differ; a tie needs equal F: order by tie_less.
    const auto tie = reciprocal_rank_fusion({{"a", 1.0, {3}}, {"b", 1.0, {5}}},
                                            [](uint32_t x, uint32_t y) { return x > y; });
    ASSERT_EQ(tie.size(), 2u);
    EXPECT_EQ(tie[0].doc, 5u);
    // A channel listing a document twice counts its first rank only.
    const auto dup = reciprocal_rank_fusion({{"a", 1.0, {4, 4}}}, nullptr);
    ASSERT_EQ(dup.size(), 1u);
    EXPECT_DOUBLE_EQ(dup[0].score, 1.0 / 61.0);
}
