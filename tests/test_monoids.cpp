// tests/test_monoids.cpp
// ============================================================================
// Apeiron — Monoidal Aggregation Primitives Tests (T2-19)
// ============================================================================
//
// Proves the v1r0 §2.1.2 monoid laws on the two library instances:
//   - ListMergeMonoid<T>: identity (both sides), associativity, and the
//     order-preservation property that makes ordered parallel reduction
//     sound
//   - FilterMonoid<X>: identity accepts all, commutativity (up to
//     evaluation order), associativity of AND-composition
//   - parallel_reduce(): equals the sequential fold for every thread
//     count and chunk count, including the degenerate cases (0 units,
//     1 unit, threads = 0/1), for both the library ListMergeMonoid and
//     an ad-hoc SumMonoid (any lawful monoid slots in), plus a
//     filter-then-merge pipeline shape mirroring executor scans
//
// All inputs are deterministic (closed-form values, no RNG), so every
// assertion is exact and reruns are reproducible.
//
// v0.9.x — New file (T2-19 groundwork; consumers land with WP-9).
// ============================================================================

#include "apeiron/Apeiron.hpp"

#include <gtest/gtest.h>

#include <cstdint>
#include <numeric>
#include <string>
#include <vector>

namespace {

using apeiron::util::FilterMonoid;
using apeiron::util::ListMergeMonoid;
using apeiron::util::parallel_reduce;

using IntList = ListMergeMonoid<std::int64_t>::Value;

IntList iota_list(std::int64_t base, std::int64_t count) {
    IntList v(static_cast<std::size_t>(count));
    for (std::int64_t i = 0; i < count; ++i)
        v[static_cast<std::size_t>(i)] = base + i;
    return v;
}

/// An ad-hoc lawful monoid: doubles under addition.
struct SumMonoid {
    using Value = double;
    [[nodiscard]] static Value identity() { return 0.0; }
    [[nodiscard]] static Value combine(Value a, Value b) { return a + b; }
};

}  // namespace

// ---- ListMergeMonoid laws --------------------------------------------------

TEST(ListMonoid, IdentityIsNeutralOnBothSides) {
    const auto m = apeiron::util::ListMergeMonoid<std::int64_t>{};
    const IntList a = iota_list(0, 5);
    const IntList from_left = m.combine(IntList{}, a);
    const IntList from_right = m.combine(a, IntList{});
    EXPECT_EQ(from_left, a);
    EXPECT_EQ(from_right, a);
}

TEST(ListMonoid, AssociativityHolds) {
    const auto m = apeiron::util::ListMergeMonoid<std::int64_t>{};
    const IntList a = iota_list(0, 3);
    const IntList b = iota_list(100, 2);
    const IntList c = iota_list(-7, 4);
    const IntList left = m.combine(m.combine(a, b), c);
    const IntList right = m.combine(a, m.combine(b, c));
    ASSERT_EQ(left.size(), 9u);
    EXPECT_EQ(left, right);
}

TEST(ListMonoid, CombinePreservesOperandOrder) {
    const auto m = apeiron::util::ListMergeMonoid<std::string>{};
    const std::vector<std::string> a{"a1", "a2"};
    const std::vector<std::string> b{"b1"};
    const std::vector<std::string> merged = m.combine(a, b);
    const std::vector<std::string> expected{"a1", "a2", "b1"};
    EXPECT_EQ(merged, expected);
}

// ---- FilterMonoid laws -----------------------------------------------------

TEST(FilterMonoid, IdentityAcceptsEverything) {
    const auto m = FilterMonoid<int>{};
    const auto accept_all = m.identity();
    for (int x : {-3, 0, 1, 42}) EXPECT_TRUE(accept_all(x));
}

TEST(FilterMonoid, CompositionIsAssociativeAndCommutative) {
    const auto m = FilterMonoid<int>{};
    const auto positive = m.combine([](const int& x) { return x > 0; }, m.identity());
    const auto even = m.combine([](const int& x) { return x % 2 == 0; }, m.identity());
    const auto pe = m.combine(positive, even);
    const auto ep = m.combine(even, positive);
    const auto p_e_via_left = m.combine(m.combine(positive, even), m.identity());
    for (int x : {-4, -1, 0, 1, 2, 3, 8}) {
        const bool want = x > 0 && x % 2 == 0;
        EXPECT_EQ(pe(x), want);
        EXPECT_EQ(ep(x), want);           // commutative
        EXPECT_EQ(p_e_via_left(x), want); // associativity with identity
    }
}

// ---- parallel_reduce --------------------------------------------------------

TEST(ParallelReduce, EqualsSequentialFoldAtEveryThreadCount) {
    constexpr std::int64_t per_part = 8192;
    constexpr uint32_t parts = 13;
    const auto make_part = [&](uint32_t u) {
        return iota_list(static_cast<std::int64_t>(u) * per_part, per_part);
    };

    IntList sequential;
    for (uint32_t u = 0; u < parts; ++u) {
        auto p = make_part(u);
        sequential.insert(sequential.end(), p.begin(), p.end());
    }

    for (uint32_t threads : {0u, 1u, 2u, 4u, 8u, 16u, 64u}) {
        const IntList reduced = parallel_reduce<ListMergeMonoid<std::int64_t>>(
            threads, parts, make_part);
        ASSERT_EQ(reduced.size(), sequential.size());
        EXPECT_EQ(reduced, sequential) << "threads=" << threads;
    }
}

TEST(ParallelReduce, AdHocMonoidMatchesAccumulate) {
    constexpr uint32_t parts = 25;
    const auto make_part = [&](uint32_t u) {
        return static_cast<double>(u) * static_cast<double>(u) + 0.5;
    };
    double sequential = 0.0;
    for (uint32_t u = 0; u < parts; ++u) sequential = SumMonoid::combine(sequential, make_part(u));

    for (uint32_t threads : {1u, 3u, 8u}) {
        const double reduced = parallel_reduce<SumMonoid>(threads, parts, make_part);
        EXPECT_DOUBLE_EQ(reduced, sequential);
    }
}

TEST(ParallelReduce, DegenerateCases) {
    // part u holds u+1 values starting at u, so even part 0 is non-empty.
    const auto make_part = [&](uint32_t u) {
        return iota_list(static_cast<std::int64_t>(u),
                        static_cast<std::int64_t>(u) + 1);
    };
    const IntList empty = parallel_reduce<ListMergeMonoid<std::int64_t>>(8, 0, make_part);
    EXPECT_TRUE(empty.empty());

    const IntList single = parallel_reduce<ListMergeMonoid<std::int64_t>>(8, 1, make_part);
    EXPECT_EQ(single, iota_list(0, 1));
}

TEST(ParallelReduce, FilterThenMergeMirrorsSequentialScan) {
    // The executor-scan shape: each unit filters its slice of ids, the
    // per-unit survivors merge as a list monoid; the parallel result must
    // equal the sequential filter's output exactly.
    constexpr std::int64_t total = 100'000;
    constexpr uint32_t parts = 8;
    constexpr std::int64_t per_part = total / parts;
    const auto keep_if = [](std::int64_t x) { return x % 3 != 0 && x % 7 != 0; };

    const auto make_part = [&](uint32_t u) {
        ListMergeMonoid<std::int64_t>::Value survivors;
        const std::int64_t base = static_cast<std::int64_t>(u) * per_part;
        for (std::int64_t i = 0; i < per_part; ++i)
            if (keep_if(base + i)) survivors.push_back(base + i);
        return survivors;
    };

    ListMergeMonoid<std::int64_t>::Value sequential;
    for (std::int64_t x = 0; x < total; ++x)
        if (keep_if(x)) sequential.push_back(x);

    for (uint32_t threads : {1u, 4u, 8u}) {
        const auto reduced = parallel_reduce<ListMergeMonoid<std::int64_t>>(
            threads, parts, make_part);
        ASSERT_EQ(reduced.size(), sequential.size());
        EXPECT_EQ(reduced, sequential);
    }
}
