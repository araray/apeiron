// Graph expansion for EXPLORE (spec v1.1 RET-02): ceilings, eligibility,
// breadth-first depth and witnesses.

#include "apeiron/systems/Explore.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <set>

using namespace apeiron;
using systems::expand_links;

namespace {

const auto kAll = [](uint32_t) { return true; };
const auto kLess = [](uint32_t a, uint32_t b) { return a < b; };

}  // namespace

TEST(ExpandLinks, AtMostSixteenNeighboursPerSeedPerStepStrongestFirst) {
    // A star: node 0 linked to 1..20, weight rising with the id.
    core::Graph g(21);
    for (uint32_t i = 1; i <= 20; ++i) g.add_edge(0, i, static_cast<float>(i));
    const auto ex = expand_links(g, {0}, 1, 16, 128, kAll, kLess);
    EXPECT_EQ(ex.visited, 16u);
    ASSERT_EQ(ex.added.size(), 16u);
    EXPECT_EQ(std::set<uint32_t>(ex.added.begin(), ex.added.end()).count(1), 0u);  // weakest left out
    EXPECT_EQ(ex.added.front(), 20u);
    EXPECT_FALSE(ex.capped);
}

TEST(ExpandLinks, IneligiblePassagesAreNeitherAddedNorWalkedThrough) {
    // 0 - 1 - 2 and 0 - 3: with 1 masked, 2 is out of reach.
    core::Graph g(4);
    g.add_edge(0, 1);
    g.add_edge(1, 2);
    g.add_edge(0, 3);
    const auto ex = expand_links(g, {0}, 3, 16, 128, [](uint32_t n) { return n != 1; }, kLess);
    EXPECT_EQ(ex.added, (std::vector<uint32_t>{3}));
    EXPECT_EQ(ex.visited, 2u);  // 0->3, then 3->0
}

TEST(ExpandLinks, BreadthFirstByDepthAndEachStepWalksOnlyTheNewFrontier) {
    // A path 0 - 1 - 2 - 3 - 4 from seed 0.
    core::Graph g(5);
    for (uint32_t i = 0; i < 4; ++i) g.add_edge(i, i + 1);
    const auto one = expand_links(g, {0}, 1, 16, 128, kAll, kLess);
    EXPECT_EQ(one.added, (std::vector<uint32_t>{1}));
    EXPECT_EQ(one.visited, 1u);
    const auto two = expand_links(g, {0}, 2, 16, 128, kAll, kLess);
    EXPECT_EQ(two.added, (std::vector<uint32_t>{1, 2}));
    EXPECT_EQ(two.visited, 3u);  // 0->1; then 1->0 and 1->2 — the seed is not walked again
    EXPECT_EQ(two.path_to(2), (std::vector<uint32_t>{0, 1, 2}));
    EXPECT_EQ(two.path_to(0), (std::vector<uint32_t>{0}));
    EXPECT_EQ(two.origin.at(2), 0u);
    EXPECT_TRUE(expand_links(g, {0}, 0, 16, 128, kAll, kLess).added.empty());
}

TEST(ExpandLinks, TheAdditionsCapAndTheFirstSeedOwnsASharedNeighbour) {
    // Seeds 0 and 2 share neighbour 1; 0 also has 3 and 4.
    core::Graph g(5);
    g.add_edge(0, 1);
    g.add_edge(2, 1);
    g.add_edge(0, 3);
    g.add_edge(0, 4);
    const auto ex = expand_links(g, {0, 2}, 1, 16, 128, kAll, kLess);
    EXPECT_EQ(ex.origin.at(1), 0u);
    EXPECT_EQ(ex.added.size(), 3u);
    const auto capped = expand_links(g, {0, 2}, 2, 16, 2, kAll, kLess);
    EXPECT_EQ(capped.added.size(), 2u);
    EXPECT_TRUE(capped.capped);
    int calls = 0;
    const auto stopped = expand_links(g, {0, 2}, 2, 16, 128, kAll, kLess, [&calls] { return ++calls > 1; });
    EXPECT_TRUE(stopped.stopped);
}
