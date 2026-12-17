// tests/test_workers.cpp — one bounded worker budget for the engine (ARC-02)
#include "apeiron/core/Workers.hpp"
#include "apeiron/util/Monoid.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <thread>
#include <vector>

using namespace apeiron::core;

TEST(Workers, TheLimitIsTheSmallerOfEightAndTheAllowanceWithAFloorOfOne) {
    EXPECT_EQ(worker_limit_for(32, std::nullopt), 8u);
    EXPECT_EQ(worker_limit_for(4, std::nullopt), 4u);
    EXPECT_EQ(worker_limit_for(1, std::nullopt), 1u);
    EXPECT_EQ(worker_limit_for(0, std::nullopt), 1u);
    // APRN_WORKERS replaces the cap of 8; the allowance still bounds it.
    EXPECT_EQ(worker_limit_for(32, "16"), 16u);
    EXPECT_EQ(worker_limit_for(4, "16"), 4u);
    EXPECT_EQ(worker_limit_for(32, "2"), 2u);
    for (const char* bad : {"0", "65", "x", "", "-3", "4 "}) EXPECT_EQ(worker_limit_for(32, bad), 8u) << bad;
    EXPECT_GE(cpu_allowance(), 1u);
    EXPECT_GE(worker_limit(), 1u);
    EXPECT_LE(worker_limit(), std::max(cpu_allowance(), 1u));
}

TEST(Workers, LeasesShareOneBudgetAndTheCallerAlwaysWorks) {
    const uint32_t limit = worker_limit();
    ASSERT_EQ(helpers_in_use(), 0u);
    const ForegroundScope interactive;  // the whole budget, reserve included
    {
        WorkerLease one(1);
        EXPECT_EQ(one.threads(), 1u);
        EXPECT_EQ(helpers_in_use(), 0u);
    }
    {
        WorkerLease outer(1000);
        EXPECT_EQ(outer.threads(), limit);  // never above the limit
        EXPECT_EQ(helpers_in_use(), limit - 1);
        // Nested: nothing is left, so the caller works alone.
        WorkerLease inner(1000);
        EXPECT_EQ(inner.threads(), 1u);
        EXPECT_EQ(inner.helpers(), 0u);
    }
    EXPECT_EQ(helpers_in_use(), 0u);
    if (limit >= 3) {
        WorkerLease a(2);
        EXPECT_EQ(a.threads(), 2u);
        WorkerLease b(1000);
        EXPECT_EQ(b.threads(), limit - 1);  // what a left
    }
    EXPECT_EQ(helpers_in_use(), 0u);
}

TEST(Workers, BackgroundWorkLeavesTheForegroundLaneFree) {
    const uint32_t limit = worker_limit();
    ASSERT_EQ(helpers_in_use(), 0u);
    EXPECT_FALSE(in_foreground());
    EXPECT_EQ(foreground_reserve(), limit >= 3 ? 1u : 0u);
    {
        // A batch section takes all it may: the reserve stays free.
        WorkerLease batch(1000);
        EXPECT_EQ(batch.helpers(), limit - 1 - foreground_reserve());
        {
            // An interactive request beside it gets the reserved helper.
            const ForegroundScope interactive;
            EXPECT_TRUE(in_foreground());
            {
                const ForegroundScope nested;
                EXPECT_TRUE(in_foreground());
            }
            EXPECT_TRUE(in_foreground());
            WorkerLease request(1000);
            EXPECT_EQ(request.helpers(), foreground_reserve());
            // A second background lease still finds nothing.
        }
        EXPECT_FALSE(in_foreground());
        WorkerLease other(1000);
        EXPECT_EQ(other.helpers(), 0u);
    }
    // The scope is per thread: another thread is background.
    const ForegroundScope here;
    bool there = true;
    std::thread([&] { there = in_foreground(); }).join();
    EXPECT_FALSE(there);
    EXPECT_EQ(helpers_in_use(), 0u);
}

TEST(Workers, ConcurrentSectionsNeverExceedTheBudget) {
    const uint32_t budget = worker_limit() - 1;
    std::atomic<uint32_t> peak{0};
    std::atomic<bool> over{false};
    std::vector<std::thread> callers;
    for (int c = 0; c < 6; ++c)
        callers.emplace_back([&] {
            for (int i = 0; i < 2000; ++i) {
                WorkerLease l(1 + static_cast<uint32_t>(i % 5));
                const uint32_t now = helpers_in_use();
                if (now > budget) over = true;
                uint32_t p = peak.load();
                while (now > p && !peak.compare_exchange_weak(p, now)) {
                }
            }
        });
    for (auto& t : callers) t.join();
    EXPECT_FALSE(over.load());
    EXPECT_LE(peak.load(), budget);
    EXPECT_EQ(helpers_in_use(), 0u);
}

namespace {
struct Sum {
    using Value = uint64_t;
    static Value identity() { return 0; }
    static Value combine(Value a, Value b) { return a + b; }
};
}  // namespace

TEST(Workers, ANestedReduceTakesNoExtraWorkersAndGivesTheSameValue) {
    // An outer reduce whose every part runs an inner reduce: the inner ones
    // find the budget taken and run on their callers, and the helpers in
    // use never exceed the budget.
    // Measured by the parts that actually run at once, not by the lease
    // count: without the budget, 8 outer workers each starting 8 would run
    // far more than the limit together.
    const uint32_t budget = worker_limit() - 1;
    std::atomic<uint32_t> peak{0}, running{0}, peak_running{0};
    const auto value = apeiron::util::parallel_reduce<Sum>(64, 16, [&](uint32_t u) {
        return apeiron::util::parallel_reduce<Sum>(64, 8, [&](uint32_t v) {
            const uint32_t now = helpers_in_use();
            uint32_t p = peak.load();
            while (now > p && !peak.compare_exchange_weak(p, now)) {
            }
            const uint32_t r = running.fetch_add(1) + 1;
            uint32_t q = peak_running.load();
            while (r > q && !peak_running.compare_exchange_weak(q, r)) {
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
            running.fetch_sub(1);
            return static_cast<uint64_t>(u * 8 + v);
        });
    });
    EXPECT_EQ(value, 127u * 128u / 2u);
    EXPECT_LE(peak.load(), budget);
    EXPECT_LE(peak_running.load(), worker_limit());
    EXPECT_EQ(helpers_in_use(), 0u);
}

TEST(Workers, PartitionByWorkGivesHubsBlocksOfTheirOwn) {
    // Light units fill a block up to the target; a hub stands alone.
    const std::vector<uint64_t> w = {1, 1, 1, 1, 50, 1, 1, 2, 2, 60, 70, 1};
    const auto s = partition_by_work(w, 4, 64);
    EXPECT_EQ(s, (std::vector<uint32_t>{0, 4, 5, 8, 9, 10, 11}));
    // The units are covered once, ascending from 0, every block non-empty.
    ASSERT_FALSE(s.empty());
    EXPECT_EQ(s.front(), 0u);
    for (std::size_t i = 1; i < s.size(); ++i) EXPECT_LT(s[i - 1], s[i]);
    EXPECT_LT(s.back(), w.size());
    // max_units caps a block of light units.
    const std::vector<uint64_t> flat(10, 1);
    EXPECT_EQ(partition_by_work(flat, 1000, 4), (std::vector<uint32_t>{0, 4, 8}));
    // A target of 0 is taken as 1: units of no work share a block.
    EXPECT_EQ(partition_by_work(std::vector<uint64_t>(10, 0), 0, 64).size(), 1u);
    EXPECT_TRUE(partition_by_work({}, 4, 64).empty());
    // One hub at the end, one at the start.
    EXPECT_EQ(partition_by_work(std::vector<uint64_t>{9, 1, 1}, 5, 64), (std::vector<uint32_t>{0, 1}));
    EXPECT_EQ(partition_by_work(std::vector<uint64_t>{1, 1, 9}, 5, 64), (std::vector<uint32_t>{0, 2}));
}
