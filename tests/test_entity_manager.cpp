// tests/test_entity_manager.cpp
// ============================================================================
// Apeiron — EntityManager Tests
// ============================================================================

#include "apeiron/core/EntityManager.hpp"
#include "apeiron/core/HyperArena.hpp"
#include "test_helpers.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <atomic>
#include <set>
#include <thread>
#include <vector>

using namespace apeiron;
using namespace apeiron::core;
using namespace apeiron::test;

class EntityManagerTest : public ::testing::Test {
protected:
    void SetUp() override {
        arena_ = std::make_unique<HyperArena>(ArenaOptions{
            .path = tmp_.path(),
            .size_mb = 4,
            .entity_capacity = 1024,
        });
    }

    TempFile tmp_;
    std::unique_ptr<HyperArena> arena_;
};

// ---- Basic allocation and destruction -------------------------------------

TEST_F(EntityManagerTest, AllocateReturnsSequentialIds) {
    auto& em = arena_->entities();

    auto e0 = em.allocate();
    auto e1 = em.allocate();
    auto e2 = em.allocate();

    ASSERT_TRUE(e0.has_value());
    ASSERT_TRUE(e1.has_value());
    ASSERT_TRUE(e2.has_value());

    EXPECT_EQ(*e0, 0u);
    EXPECT_EQ(*e1, 1u);
    EXPECT_EQ(*e2, 2u);
}

TEST_F(EntityManagerTest, AllocateIncrementsCount) {
    auto& em = arena_->entities();

    EXPECT_EQ(em.count(), 0u);

    [[maybe_unused]] auto _ = em.allocate();
    EXPECT_EQ(em.count(), 1u);

    [[maybe_unused]] auto _2 = em.allocate();
    EXPECT_EQ(em.count(), 2u);
}

TEST_F(EntityManagerTest, IsAliveAfterAllocate) {
    auto& em = arena_->entities();

    auto eid = em.allocate();
    ASSERT_TRUE(eid.has_value());

    EXPECT_TRUE(em.is_alive(*eid));
    EXPECT_FALSE(em.is_alive(999)); // Not allocated
}

TEST_F(EntityManagerTest, DestroyMakesEntityDead) {
    auto& em = arena_->entities();

    auto eid = em.allocate();
    ASSERT_TRUE(eid.has_value());
    EXPECT_TRUE(em.is_alive(*eid));

    EXPECT_TRUE(em.destroy(*eid));
    EXPECT_FALSE(em.is_alive(*eid));
    EXPECT_EQ(em.count(), 0u);
}

TEST_F(EntityManagerTest, DestroyInvalidEntityReturnsFalse) {
    auto& em = arena_->entities();
    EXPECT_FALSE(em.destroy(42)); // Never allocated
    EXPECT_FALSE(em.destroy(kInvalidEntity));
}

TEST_F(EntityManagerTest, DoubleDestroyReturnsFalse) {
    auto& em = arena_->entities();

    auto eid = em.allocate();
    ASSERT_TRUE(eid.has_value());

    EXPECT_TRUE(em.destroy(*eid));
    EXPECT_FALSE(em.destroy(*eid)); // Already dead
}

TEST_F(EntityManagerTest, ReallocateAfterDestroy) {
    auto& em = arena_->entities();

    auto e0 = em.allocate();
    auto e1 = em.allocate();
    ASSERT_TRUE(e0.has_value());
    ASSERT_TRUE(e1.has_value());

    em.destroy(*e0);

    // Next allocate should reuse e0's slot (via free list or scan)
    auto e2 = em.allocate();
    ASSERT_TRUE(e2.has_value());
    EXPECT_EQ(*e2, *e0); // Recycled ID
    EXPECT_TRUE(em.is_alive(*e2));
}

// ---- Free-stack reuse ------------------------------------------------------

TEST_F(EntityManagerTest, DestroyPushesAllOntoFreeStack) {
    auto& em = arena_->entities();

    auto a = em.allocate();
    auto b = em.allocate();
    auto c = em.allocate();
    ASSERT_TRUE(a.has_value());
    ASSERT_TRUE(b.has_value());
    ASSERT_TRUE(c.has_value());

    // Destroy out of allocation order: B then A.
    ASSERT_TRUE(em.destroy(*b));
    ASSERT_TRUE(em.destroy(*a));

    // free_list_head mirrors the stack top (last destroyed).
    EXPECT_EQ(arena_->superblock().free_list_head, *a);

    // LIFO: the most recently destroyed ID is reused first.
    auto n0 = em.allocate();
    auto n1 = em.allocate();
    ASSERT_TRUE(n0.has_value());
    ASSERT_TRUE(n1.has_value());
    EXPECT_EQ(*n0, *a);
    EXPECT_EQ(*n1, *b);

    // Stack now empty — head resets, and the next allocation comes from
    // the first-fit scan.
    EXPECT_EQ(arena_->superblock().free_list_head, kInvalidEntity);
    auto n2 = em.allocate();
    ASSERT_TRUE(n2.has_value());
    EXPECT_EQ(*n2, 3u);
    EXPECT_TRUE(em.is_alive(*c)); // C was never destroyed.
}

TEST_F(EntityManagerTest, FreeStackRebuiltOnReopen) {
    EntityId freed_id;
    {
        auto& em = arena_->entities();
        auto e0 = em.allocate();
        auto e1 = em.allocate();
        auto e2 = em.allocate();
        ASSERT_TRUE(e0.has_value());
        ASSERT_TRUE(e1.has_value());
        ASSERT_TRUE(e2.has_value());

        freed_id = *e1;
        ASSERT_TRUE(em.destroy(freed_id));
        arena_->flush(false);
        arena_.reset(); // Unmap; the file persists.
    }

    HyperArena reopened(ArenaOptions{
        .path = tmp_.path(),
        .size_mb = 4,
        .entity_capacity = 1024,
        .create_if_missing = false,
    });

    auto& em = reopened.entities();
    EXPECT_EQ(em.count(), 2u); // e0 and e2 are still live.

    // The hole from the previous session is immediately reusable
    // (the only hole — the stack rebuild must find it).
    auto reused = em.allocate();
    ASSERT_TRUE(reused.has_value());
    EXPECT_EQ(*reused, freed_id);
    EXPECT_TRUE(em.is_alive(freed_id));
}

// ---- Capacity limits ------------------------------------------------------

TEST_F(EntityManagerTest, AllocateFailsWhenFull) {
    // Create a tiny arena
    TempFile tiny_tmp;
    HyperArena tiny_arena(ArenaOptions{
        .path = tiny_tmp.path(),
        .size_mb = 1,
        .entity_capacity = 64,
    });

    auto& em = tiny_arena.entities();

    // Fill it up
    for (uint64_t i = 0; i < 64; ++i) {
        auto eid = em.allocate();
        ASSERT_TRUE(eid.has_value()) << "Failed at allocation " << i;
    }

    EXPECT_EQ(em.count(), 64u);

    // Next allocation should fail
    auto overflow = em.allocate();
    EXPECT_FALSE(overflow.has_value());
}

// ---- Iteration ------------------------------------------------------------

TEST_F(EntityManagerTest, ForEachAliveVisitsAllLive) {
    auto& em = arena_->entities();

    // Allocate some entities
    std::set<EntityId> expected;
    for (int i = 0; i < 10; ++i) {
        auto eid = em.allocate();
        ASSERT_TRUE(eid.has_value());
        expected.insert(*eid);
    }

    // Destroy a few
    em.destroy(2);
    em.destroy(5);
    em.destroy(7);
    expected.erase(2);
    expected.erase(5);
    expected.erase(7);

    // Iterate and collect
    std::set<EntityId> visited;
    em.for_each_alive([&](EntityId id) {
        visited.insert(id);
    });

    EXPECT_EQ(visited, expected);
}

TEST_F(EntityManagerTest, ForEachAliveEmptyArena) {
    auto& em = arena_->entities();
    int count = 0;
    em.for_each_alive([&](EntityId) { ++count; });
    EXPECT_EQ(count, 0);
}

// ---- Boundary conditions --------------------------------------------------

TEST_F(EntityManagerTest, IsAliveOutOfRange) {
    auto& em = arena_->entities();
    EXPECT_FALSE(em.is_alive(9999));
    EXPECT_FALSE(em.is_alive(kInvalidEntity));
}

TEST_F(EntityManagerTest, CapacityMatchesConfig) {
    auto& em = arena_->entities();
    EXPECT_EQ(em.capacity(), 1024u);
}

TEST_F(EntityManagerTest, BulkAllocateDestroy) {
    auto& em = arena_->entities();

    // Allocate 100 entities
    std::vector<EntityId> ids;
    for (int i = 0; i < 100; ++i) {
        auto eid = em.allocate();
        ASSERT_TRUE(eid.has_value());
        ids.push_back(*eid);
    }
    EXPECT_EQ(em.count(), 100u);

    // Destroy all
    for (auto id : ids) {
        EXPECT_TRUE(em.destroy(id));
    }
    EXPECT_EQ(em.count(), 0u);

    // All should be dead
    for (auto id : ids) {
        EXPECT_FALSE(em.is_alive(id));
    }
}

// ---- Concurrency (T2-04) --------------------------------------------------
//
// allocate()/destroy() are safe to call from many threads at once: the
// liveness bit is claimed/released atomically and the free stack is
// mutex-guarded, so an ID is never handed to two threads.

TEST_F(EntityManagerTest, ConcurrentAllocateYieldsUniqueIds) {
    auto& em = arena_->entities();
    constexpr std::size_t kThreads = 8;
    constexpr std::size_t kPerThread = 100;  // 800 total < capacity 1024

    std::vector<std::vector<EntityId>> ids(kThreads);
    std::vector<std::thread> pool;
    for (std::size_t t = 0; t < kThreads; ++t) {
        pool.emplace_back([&, t] {
            ids[t].reserve(kPerThread);
            for (std::size_t i = 0; i < kPerThread; ++i) {
                auto eid = em.allocate();
                ASSERT_TRUE(eid.has_value());
                ids[t].push_back(*eid);
            }
        });
    }
    for (auto& th : pool) th.join();

    std::vector<EntityId> all;
    for (const auto& v : ids) all.insert(all.end(), v.begin(), v.end());
    ASSERT_EQ(all.size(), kThreads * kPerThread);
    std::sort(all.begin(), all.end());
    for (std::size_t i = 1; i < all.size(); ++i) {
        EXPECT_NE(all[i - 1], all[i]) << "Entity id handed out twice";
    }
    for (EntityId id : all) {
        EXPECT_LT(id, em.capacity());
        EXPECT_TRUE(em.is_alive(id));
    }
    EXPECT_EQ(em.count(), kThreads * kPerThread);
}

TEST_F(EntityManagerTest, ConcurrentAllocDestroyChurn) {
    auto& em = arena_->entities();
    constexpr int kThreads = 8;
    constexpr int kIters = 200;

    // owner[id] == 0 while free, == t+1 while thread t holds it. A
    // successful compare_exchange proves no two threads ever held the
    // same ID simultaneously.
    std::vector<std::atomic<uint32_t>> owner(em.capacity());
    for (auto& o : owner) o.store(0);

    std::vector<std::thread> pool;
    for (int t = 0; t < kThreads; ++t) {
        pool.emplace_back([&, t] {
            const uint32_t mine = static_cast<uint32_t>(t) + 1;
            for (int i = 0; i < kIters; ++i) {
                auto eid = em.allocate();
                ASSERT_TRUE(eid.has_value());
                const auto slot = static_cast<std::size_t>(*eid);
                uint32_t expected = 0;
                ASSERT_TRUE(owner[slot].compare_exchange_strong(expected, mine))
                    << "Entity " << *eid << " handed to two threads";
                // Release the bookkeeping slot before destroy(): once
                // destroy() returns, another thread's allocate() may
                // hand this ID out and claim it immediately. Storing
                // after destroy would clobber that claim and break the
                // uniqueness proof above.
                owner[slot].store(0);
                ASSERT_TRUE(em.destroy(*eid));
            }
        });
    }
    for (auto& th : pool) th.join();

    EXPECT_EQ(em.count(), 0u);
}

TEST_F(EntityManagerTest, ConcurrentAllocateFillsCapacityExactly) {
    auto& em = arena_->entities();
    constexpr int kThreads = 8;
    const uint64_t capacity = em.capacity();  // 1024 from the fixture

    std::atomic<uint64_t> successes{0};
    std::vector<std::thread> pool;
    for (int t = 0; t < kThreads; ++t) {
        pool.emplace_back([&] {
            for (;;) {
                auto eid = em.allocate();
                if (!eid.has_value()) break;
                successes.fetch_add(1);
            }
        });
    }
    for (auto& th : pool) th.join();

    EXPECT_EQ(successes.load(), capacity);
    EXPECT_EQ(em.count(), capacity);
    for (uint64_t id = 0; id < capacity; ++id) {
        EXPECT_TRUE(em.is_alive(id));
    }
}
