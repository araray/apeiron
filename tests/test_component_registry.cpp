// tests/test_component_registry.cpp
// ============================================================================
// Apeiron — ComponentRegistry Tests
// ============================================================================

#include "apeiron/core/ComponentRegistry.hpp"
#include "apeiron/core/HyperArena.hpp"
#include "apeiron/components/Components.hpp"
#include "test_helpers.hpp"

#include <gtest/gtest.h>

#include <cstring>

using namespace apeiron;
using namespace apeiron::core;
using namespace apeiron::components;
using namespace apeiron::test;

class ComponentRegistryTest : public ::testing::Test {
protected:
    void SetUp() override {
        arena_ = std::make_unique<HyperArena>(ArenaOptions{
            .path = tmp_.path(),
            .size_mb = 64,         // Need enough space for large component arrays
            .entity_capacity = 1024,
        });
    }

    TempFile tmp_;
    std::unique_ptr<HyperArena> arena_;
};

// ---- Registration ---------------------------------------------------------

TEST_F(ComponentRegistryTest, RegisterSimpleComponent) {
    auto& reg = arena_->components();

    auto id = reg.register_component<TopologyComponent>("Topology");
    ASSERT_TRUE(id.has_value());

    EXPECT_EQ(reg.registered_count(), 1u);

    const auto* m = reg.meta(*id);
    ASSERT_NE(m, nullptr);
    EXPECT_STREQ(m->name, "Topology");
    EXPECT_EQ(m->element_size, sizeof(TopologyComponent));
    EXPECT_EQ(m->element_alignment, alignof(TopologyComponent));
}

TEST_F(ComponentRegistryTest, RegisterMultipleComponents) {
    auto& reg = arena_->components();

    auto topo_id = reg.register_component<TopologyComponent>("Topology");
    auto auto_id = reg.register_component<AutomataState>("Automata");
    auto text_id = reg.register_component<TextRef>("TextRef");

    ASSERT_TRUE(topo_id.has_value());
    ASSERT_TRUE(auto_id.has_value());
    ASSERT_TRUE(text_id.has_value());

    // All should have distinct IDs
    EXPECT_NE(*topo_id, *auto_id);
    EXPECT_NE(*auto_id, *text_id);
    EXPECT_EQ(reg.registered_count(), 3u);
}

TEST_F(ComponentRegistryTest, IdempotentRegistration) {
    auto& reg = arena_->components();

    auto id1 = reg.register_component<TopologyComponent>("Topology");
    auto id2 = reg.register_component<TopologyComponent>("Topology");

    ASSERT_TRUE(id1.has_value());
    ASSERT_TRUE(id2.has_value());
    EXPECT_EQ(*id1, *id2);
    EXPECT_EQ(reg.registered_count(), 1u); // Not double-counted
}

TEST_F(ComponentRegistryTest, ConflictingRegistrationFails) {
    auto& reg = arena_->components();

    auto id1 = reg.register_component<TopologyComponent>("Topology");
    ASSERT_TRUE(id1.has_value());

    // Same name, different type (TextRef has different element_size/alignment on this platform)
    // Use a raw registration with explicitly different size to guarantee conflict.
    auto id2 = reg.register_component("Topology", 128, 64);
    EXPECT_FALSE(id2.has_value());
}

TEST_F(ComponentRegistryTest, FindByName) {
    auto& reg = arena_->components();

    auto id = reg.register_component<TopologyComponent>("Topology");
    ASSERT_TRUE(id.has_value());

    auto found = reg.find("Topology");
    ASSERT_TRUE(found.has_value());
    EXPECT_EQ(*found, *id);

    auto not_found = reg.find("Nonexistent");
    EXPECT_FALSE(not_found.has_value());
}

TEST_F(ComponentRegistryTest, EmptyNameRejected) {
    auto& reg = arena_->components();
    auto id = reg.register_component("", 16, 4);
    EXPECT_FALSE(id.has_value());
}

TEST_F(ComponentRegistryTest, ZeroSizeRejected) {
    auto& reg = arena_->components();
    auto id = reg.register_component("Bad", 0, 1);
    EXPECT_FALSE(id.has_value());
}

// ---- Data Access ----------------------------------------------------------

TEST_F(ComponentRegistryTest, GetAndSetComponentData) {
    auto& reg = arena_->components();
    auto& em  = arena_->entities();

    auto comp_id = reg.register_component<TopologyComponent>("Topology");
    ASSERT_TRUE(comp_id.has_value());

    auto eid = em.allocate();
    ASSERT_TRUE(eid.has_value());

    // Write
    auto* topo = reg.get<TopologyComponent>(*comp_id, *eid);
    ASSERT_NE(topo, nullptr);
    topo->cluster_id = 42;
    topo->centrality = 0.95f;

    // Read back
    const auto* topo_r = std::as_const(reg).get<TopologyComponent>(*comp_id, *eid);
    ASSERT_NE(topo_r, nullptr);
    EXPECT_EQ(topo_r->cluster_id, 42u);
    EXPECT_FLOAT_EQ(topo_r->centrality, 0.95f);
}

TEST_F(ComponentRegistryTest, ArraySpanBulkAccess) {
    auto& reg = arena_->components();
    auto& em  = arena_->entities();

    auto comp_id = reg.register_component<AutomataState>("Automata");
    ASSERT_TRUE(comp_id.has_value());

    // Allocate several entities
    for (int i = 0; i < 10; ++i) {
        auto eid = em.allocate();
        ASSERT_TRUE(eid.has_value());

        auto* state = reg.get<AutomataState>(*comp_id, *eid);
        state->activation = static_cast<float>(i) * 0.1f;
    }

    // Read via span
    auto span = std::as_const(reg).array_span<AutomataState>(*comp_id);
    EXPECT_GE(span.size(), 1024u); // Full capacity

    for (int i = 0; i < 10; ++i) {
        EXPECT_FLOAT_EQ(span[static_cast<std::size_t>(i)].activation,
                         static_cast<float>(i) * 0.1f);
    }
}

TEST_F(ComponentRegistryTest, ArrayPtrInvalidIdReturnsNull) {
    auto& reg = arena_->components();
    EXPECT_EQ(reg.array_ptr(kInvalidComponentType), nullptr);
    EXPECT_EQ(reg.array_ptr(255), nullptr); // Not registered
}

// ---- Persistence across re-open -------------------------------------------

TEST_F(ComponentRegistryTest, RegistrationPersistsAcrossReopen) {
    auto comp_id_original = ComponentTypeId{};

    // Register in first session
    {
        auto id = arena_->components().register_component<TopologyComponent>("Topology");
        ASSERT_TRUE(id.has_value());
        comp_id_original = *id;

        auto eid = arena_->entities().allocate();
        ASSERT_TRUE(eid.has_value());

        auto* topo = arena_->components().get<TopologyComponent>(*id, *eid);
        topo->cluster_id = 777;

        arena_->flush();
    }

    // Reopen
    arena_ = std::make_unique<HyperArena>(ArenaOptions{
        .path = tmp_.path(),
        .size_mb = 64,
        .entity_capacity = 1024,
        .create_if_missing = false,
    });

    auto& reg = arena_->components();
    EXPECT_EQ(reg.registered_count(), 1u);

    auto found = reg.find("Topology");
    ASSERT_TRUE(found.has_value());
    EXPECT_EQ(*found, comp_id_original);

    // Data should still be there
    auto* topo = reg.get<TopologyComponent>(*found, 0);
    EXPECT_EQ(topo->cluster_id, 777u);
}
