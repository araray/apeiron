// Comparing community partitions (spec v1.1 Part 16): label-free pairing,
// coverage, adjusted Rand index and disconnected communities.

#include "apeiron/systems/CommunityAlign.hpp"

#include <gtest/gtest.h>

using namespace apeiron;
using systems::Partition;

namespace {
const auto kLess = [](uint32_t a, uint32_t b) { return a < b; };
}

TEST(AdjustedRandIndex, RelabelingIsIdentityAndCrossingIsNegative) {
    EXPECT_DOUBLE_EQ(*systems::adjusted_rand_index({0, 0, 1, 1}, {0, 0, 1, 1}), 1.0);
    EXPECT_DOUBLE_EQ(*systems::adjusted_rand_index({5, 5, 9, 9}, {0, 0, 1, 1}), 1.0);
    // Every pair split differently: index 0, expected 4/6, maximum 2.
    EXPECT_DOUBLE_EQ(*systems::adjusted_rand_index({0, 0, 1, 1}, {0, 1, 0, 1}), -0.5);
    EXPECT_DOUBLE_EQ(*systems::adjusted_rand_index({3, 3, 3}, {1, 1, 1}), 1.0);  // trivial and identical
    // One cluster against singletons: no agreement beyond chance.
    EXPECT_DOUBLE_EQ(*systems::adjusted_rand_index({0, 0, 0}, {0, 1, 2}), 0.0);
    EXPECT_FALSE(systems::adjusted_rand_index({0}, {0}).has_value());
}

TEST(AlignCommunities, PairsByOverlapIgnoringNumericLabels) {
    // Left {0,1,2} {3,4}; right {0,1} {2,3,4} under labels 7 and 3.
    const Partition left{0, 0, 0, 1, 1}, right{7, 7, 3, 3, 3};
    const auto a = systems::align_communities(left, right, kLess);
    EXPECT_EQ(a.shared, 5u);
    EXPECT_EQ(a.moved, 1u);  // node 2 changed community
    ASSERT_EQ(a.matches.size(), 2u);
    // Equal overlap and Jaccard: the left anchor order decides.
    EXPECT_EQ(a.matches[0].left, 0u);
    EXPECT_EQ(a.matches[0].right, 0u);
    EXPECT_EQ(a.matches[0].left_size, 3u);
    EXPECT_EQ(a.matches[0].right_size, 2u);
    EXPECT_EQ(a.matches[0].overlap, 2u);
    EXPECT_DOUBLE_EQ(a.matches[0].jaccard, 2.0 / 3.0);
    EXPECT_EQ(a.matches[1].left, 3u);
    EXPECT_EQ(a.matches[1].right, 2u);
    // Swapping the labels changes nothing.
    const auto b = systems::align_communities(left, Partition{1, 1, 0, 0, 0}, kLess);
    EXPECT_EQ(b.matches[0].right, a.matches[0].right);
    EXPECT_EQ(b.moved, a.moved);
    EXPECT_DOUBLE_EQ(*b.adjusted_rand, *a.adjusted_rand);
}

TEST(AlignCommunities, CoverageAndUnpairedCommunities) {
    // Node 4 is not covered on the right; left has a third community.
    const Partition left{0, 0, 1, 1, 2}, right{0, 0, 1, 1, std::nullopt};
    const auto a = systems::align_communities(left, right, kLess);
    EXPECT_EQ(a.shared, 4u);
    EXPECT_EQ(a.moved, 0u);
    EXPECT_DOUBLE_EQ(*a.adjusted_rand, 1.0);
    ASSERT_EQ(a.matches.size(), 3u);
    EXPECT_EQ(a.matches[2].left, 4u);
    EXPECT_FALSE(a.matches[2].right.has_value());
    EXPECT_EQ(a.matches[2].left_size, 1u);
    // A right community with no shared member is unpaired too, listed last.
    const auto b = systems::align_communities(Partition{0, 0, std::nullopt}, Partition{0, 0, 5}, kLess);
    ASSERT_EQ(b.matches.size(), 2u);
    EXPECT_FALSE(b.matches[1].left.has_value());
    EXPECT_EQ(b.matches[1].right, 2u);
    // Node order, not numbering, picks the anchor.
    const auto c = systems::align_communities(Partition{0, 0}, Partition{0, 0},
                                              [](uint32_t x, uint32_t y) { return x > y; });
    EXPECT_EQ(c.matches[0].left, 1u);
}

TEST(DisconnectedCommunities, CountsCommunitiesSplitInsideTheGraph) {
    core::Graph g(4);
    for (uint32_t i = 0; i < 3; ++i) g.add_edge(i, i + 1);
    EXPECT_EQ(systems::disconnected_communities(g, Partition{0, 0, 1, 1}), 0u);
    EXPECT_EQ(systems::disconnected_communities(g, Partition{0, 0, 1, 0}), 1u);  // 3 cut off from {0,1}
    // An uncovered (masked) member does not connect the others, whatever
    // label it had before it was masked.
    Partition masked{0, 0, 0, 2};
    masked[1].reset();
    EXPECT_EQ(systems::disconnected_communities(g, masked), 1u);
    // ... nor joins a connected community it borders.
    Partition edge{0, 0, 0, 2};
    edge[2].reset();
    EXPECT_EQ(systems::disconnected_communities(g, edge), 0u);
}

TEST(AlignCommunities, EqualOverlapsPreferTheHigherJaccard) {
    // Left {0,1} {2,3,4}; right {0,2} {1} {3,4}. After the 2-overlap pair,
    // left {0,1} shares one member with right {0,2} (Jaccard 1/3) and one
    // with right {1} (Jaccard 1/2): the second wins.
    const auto a = systems::align_communities(Partition{0, 0, 1, 1, 1}, Partition{0, 1, 0, 2, 2}, kLess);
    ASSERT_GE(a.matches.size(), 2u);
    EXPECT_EQ(a.matches[0].left, 2u);
    EXPECT_EQ(a.matches[0].right, 3u);
    EXPECT_EQ(a.matches[1].left, 0u);
    EXPECT_EQ(a.matches[1].right, 1u);
    EXPECT_DOUBLE_EQ(a.matches[1].jaccard, 0.5);
    EXPECT_EQ(a.moved, 2u);  // nodes 0 and 2
}

// Spec Part 13 (STR-01): stability compares memberships, never labels.
TEST(SeedStability, RelabelledRunsAgreeAndMovedMembersLowerTheMatchedOverlap) {
    const std::vector<uint32_t> base{0, 0, 1, 1};
    const std::vector<uint32_t> relabelled{5, 5, 7, 7};
    const std::vector<uint32_t> crossed{0, 1, 0, 1};
    const auto same = apeiron::systems::seed_stability(base, {relabelled});
    ASSERT_EQ(same.ari.size(), 1u);
    EXPECT_DOUBLE_EQ(same.ari[0], 1.0);
    EXPECT_NEAR(same.nmi[0], 1.0, 1e-12);
    EXPECT_EQ(same.size, (std::vector<uint64_t>{2, 2}));
    EXPECT_DOUBLE_EQ(same.jaccard_mean[0], 1.0);
    EXPECT_DOUBLE_EQ(same.jaccard_min[1], 1.0);
    const auto mixed = apeiron::systems::seed_stability(base, {crossed, relabelled});
    // Against `crossed`, {0,1} best matches {0,2} or {1,3}: Jaccard 1/3.
    EXPECT_DOUBLE_EQ(mixed.jaccard_mean[0], (1.0 + 1.0 / 3.0) / 2.0);
    EXPECT_DOUBLE_EQ(mixed.jaccard_min[0], 1.0 / 3.0);
    EXPECT_LT(mixed.ari[0], 0.0) << "crossed agrees less than chance";
    EXPECT_NEAR(mixed.nmi[0], 0.0, 1e-12);
    // The best match, not the last one visited: {0,1,2} meets {0,1} (2/3)
    // and {2,3} (1/4).
    const auto uneven = apeiron::systems::seed_stability({0, 0, 0, 1}, {{0, 0, 1, 1}});
    EXPECT_DOUBLE_EQ(uneven.jaccard_mean[0], 2.0 / 3.0);
    EXPECT_DOUBLE_EQ(uneven.jaccard_mean[1], 0.5);
    EXPECT_THROW((void)apeiron::systems::seed_stability(base, {{0, 0, 1}}), std::invalid_argument);
    const auto none = apeiron::systems::seed_stability(base, {});
    EXPECT_TRUE(none.ari.empty());
    EXPECT_DOUBLE_EQ(none.jaccard_mean[0], 1.0);
    EXPECT_DOUBLE_EQ(none.jaccard_min[0], 1.0);
}

TEST(SplitDisconnected, ARelationJoinsEitherWayAndDisconnectedCommunitiesSplitIntoParts) {
    apeiron::core::Graph g(6);
    g.add_directed_edge(1, 0, 1.0f, 1.0f, apeiron::core::EdgeType::Original);  // one way, toward the first member
    g.add_edge(2, 3, 1.0f, 1.0f, apeiron::core::EdgeType::Original);
    g.add_edge(4, 5, 1.0f, 1.0f, apeiron::core::EdgeType::Original);
    // {0,1} joined only by 1 → 0; {2,3,4,5} is two parts; 5 hidden in one test.
    const Partition p{0u, 0u, 1u, 1u, 1u, 1u};
    EXPECT_EQ(systems::disconnected_communities(g, p), 1u) << "a one-way relation still joins its ends";
    const auto s = systems::split_disconnected(g, p);
    EXPECT_EQ(s.communities, 3u);
    EXPECT_EQ(s.split, 1u);
    EXPECT_EQ(s.partition, (Partition{0u, 0u, 1u, 1u, 2u, 2u})) << "parts by community, then smallest member";
    const Partition hidden{0u, 0u, 1u, 1u, std::nullopt, 1u};
    const auto h = systems::split_disconnected(g, hidden);
    EXPECT_EQ(h.partition, (Partition{0u, 0u, 1u, 1u, std::nullopt, 2u})) << "a hidden row joins nothing";
    EXPECT_EQ(systems::disconnected_communities(g, hidden), 1u);
}
