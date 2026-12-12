// tests/test_entity_manager.cpp
// ============================================================================
// Apeiron — EntityManager Tests
// ============================================================================

#include "apeiron/core/EntityManager.hpp"
#include "apeiron/core/HyperArena.hpp"
#include "test_helpers.hpp"

#include <gtest/gtest.h>

#include <set>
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
