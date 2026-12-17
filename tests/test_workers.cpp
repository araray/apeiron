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
