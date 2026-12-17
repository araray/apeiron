// Bottleneck distance between persistence diagrams (spec v1.1 Part 16,
// topology comparison).

#include "apeiron/systems/DiagramDistance.hpp"

#include <gtest/gtest.h>

using namespace apeiron;
using systems::Bar;
using systems::bottleneck_distance;

TEST(BottleneckDistance, ByHand) {
    EXPECT_DOUBLE_EQ(*bottleneck_distance({{0, 4}, {1, 2}}, {{1, 2}, {0, 4}}).bottleneck, 0.0);
    // One bar against nothing: to the diagonal, half its length.
    EXPECT_DOUBLE_EQ(*bottleneck_distance({{0, 4}}, {}).bottleneck, 2.0);
    // Moving the birth by 1 beats sending both bars to the diagonal (2).
    EXPECT_DOUBLE_EQ(*bottleneck_distance({{0, 4}}, {{1, 4}}).bottleneck, 1.0);
    // A short extra bar goes to the diagonal; the long ones match exactly.
    EXPECT_DOUBLE_EQ(*bottleneck_distance({{0, 1}, {0, 10}}, {{0, 10}}).bottleneck, 0.5);
    // Two crossing choices: (0,3)->(0,4) and (5,9)->(5,8) cost 1 each;
    // the swap would cost 5.
    EXPECT_DOUBLE_EQ(*bottleneck_distance({{0, 3}, {5, 9}}, {{5, 8}, {0, 4}}).bottleneck, 1.0);
    // L-infinity, not L1: both ends moved by 1 cost 1.
    EXPECT_DOUBLE_EQ(*bottleneck_distance({{0, 10}}, {{1, 11}}).bottleneck, 1.0);
    // Symmetric.
    EXPECT_DOUBLE_EQ(*bottleneck_distance({{0, 1}, {2, 7}}, {{0, 6}}).bottleneck,
                     *bottleneck_distance({{0, 6}}, {{0, 1}, {2, 7}}).bottleneck);
}

TEST(BottleneckDistance, EssentialBarsMatchAmongThemselves) {
    const auto d = bottleneck_distance({{0, std::nullopt}, {0, 2}}, {{0.5, std::nullopt}, {0, 2}});
    EXPECT_DOUBLE_EQ(*d.bottleneck, 0.5);
    EXPECT_EQ(d.essential_left, 1u);
    EXPECT_EQ(d.finite_right, 1u);
    // A component more on one side: infinitely far, reported as none.
    const auto e = bottleneck_distance({{0, std::nullopt}, {0, std::nullopt}}, {{0, std::nullopt}, {0, 1}});
    EXPECT_FALSE(e.bottleneck.has_value());
    EXPECT_EQ(e.essential_left, 2u);
    EXPECT_EQ(e.essential_right, 1u);
}

TEST(TruncateBars, ThroughACommonRadius) {
    const auto t = systems::truncate_bars({{0, 1}, {0, 5}, {3, std::nullopt}, {4, 6}}, 3.5);
    ASSERT_EQ(t.size(), 3u);  // born at 4: dropped
    EXPECT_EQ(t[0].death, 1.0);
    EXPECT_FALSE(t[1].death.has_value());  // alive at the cutoff
    EXPECT_FALSE(t[2].death.has_value());
    EXPECT_EQ(systems::truncate_bars({{0, 3.5}}, 3.5)[0].death, 3.5);
}
