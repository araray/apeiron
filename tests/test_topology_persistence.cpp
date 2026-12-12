// ============================================================================
// Apeiron — Topology Persistence Tests
// ============================================================================
//
// Tests for the TopologyComponent persistence bridge:
//   - Values survive close/reopen: Mapper cluster ids (smallest Reeb id,
//     noise keeps prior), Louvain community ids, per-entity persistence
//     (infinite merge heights clamp to the largest finite input)
//   - Read-only arenas: all writers are no-ops; ensure_topology_component
//     returns nullopt when unregistered and the existing id when the
//     column was registered by a writable handle
//   - The COMMUNITY executor command refreshes the in-memory labels and
//     persists them; without an arena it still succeeds in memory; the
//     lowercase spelling parses
//
// ============================================================================

#include "apeiron/Apeiron.hpp"

#include "test_helpers.hpp"

#include <gtest/gtest.h>

#include <cstdint>
#include <vector>

using namespace apeiron;
using apeiron::test::TempFile;

namespace {

/// node id == entity id (valid while the arena allocates ascending).
systems::NodeEntityFn identity_map() {
    return [](uint32_t node) -> EntityId { return node; };
}

} // anonymous namespace

// ---------------------------------------------------------------------------
// Fixture
// ---------------------------------------------------------------------------

class TopologyPersistenceTest : public ::testing::Test {
protected:
    void SetUp() override {
        core::ArenaOptions opts;
        opts.path = arena_file_.path();
        opts.size_mb = 8;
        opts.entity_capacity = 1024;
        arena_ = std::make_unique<core::HyperArena>(opts);
    }

    /// Open the fixture arena read-only for verification.
    core::HyperArena reopen_read_only() {
        core::ArenaOptions opts;
        opts.path = arena_file_.path();
        opts.size_mb = 8;
        opts.entity_capacity = 1024;
        opts.create_if_missing = false;
        opts.read_only = true;
        return core::HyperArena(opts);
    }

    TempFile arena_file_;
    std::unique_ptr<core::HyperArena> arena_;
};

// ---------------------------------------------------------------------------
// Value round-trips
// ---------------------------------------------------------------------------

TEST_F(TopologyPersistenceTest, ValuesSurviveReopen) {
    for (int i = 0; i < 3; ++i) {
        auto eid = arena_->entities().allocate();
        ASSERT_TRUE(eid.has_value());
    }
    const auto identity = identity_map();

    // Community ids.
    const std::vector<uint32_t> comm = {5, 9, 2};
    EXPECT_TRUE(systems::persist_communities(*arena_, comm, identity));

    // Persistence values; the infinite bar clamps to the largest finite.
    const std::vector<float> heights = {0.25f, 0.5f, systems::kInfiniteBar};
    EXPECT_TRUE(systems::persist_persistence(*arena_, heights, identity));

    // Mapper clusters: overlap nodes take the smallest Reeb id; noise nodes
    // keep their prior value.
    systems::MapperResult mr;
    mr.node_to_reeb = {{7}, {7}, {7}};
    EXPECT_TRUE(systems::persist_mapper_clusters(*arena_, mr, identity));
    mr.node_to_reeb = {{1}, {0, 1}, {}};
    EXPECT_TRUE(systems::persist_mapper_clusters(*arena_, mr, identity));

    arena_->flush();

    core::HyperArena ro = reopen_read_only();
    auto comp = systems::ensure_topology_component(ro);
    ASSERT_TRUE(comp.has_value());
    auto& reg = ro.components();

    const auto* tc0 = reg.get<components::TopologyComponent>(*comp, 0);
    ASSERT_NE(tc0, nullptr);
    EXPECT_EQ(tc0->cluster_id, 1u);
    EXPECT_EQ(tc0->community_id, 5u);
    EXPECT_FLOAT_EQ(tc0->persistence, 0.25f);

    const auto* tc1 = reg.get<components::TopologyComponent>(*comp, 1);
    ASSERT_NE(tc1, nullptr);
    EXPECT_EQ(tc1->cluster_id, 0u);  // smallest of {0, 1}
    EXPECT_EQ(tc1->community_id, 9u);
    EXPECT_FLOAT_EQ(tc1->persistence, 0.5f);

    const auto* tc2 = reg.get<components::TopologyComponent>(*comp, 2);
    ASSERT_NE(tc2, nullptr);
    EXPECT_EQ(tc2->cluster_id, 7u);  // noise node: prior value kept
    EXPECT_EQ(tc2->community_id, 2u);
    EXPECT_FLOAT_EQ(tc2->persistence, 0.5f);  // clamped from infinite
}

// ---------------------------------------------------------------------------
// Read-only arenas
// ---------------------------------------------------------------------------

TEST(TopologyPersistenceReadOnlyTest, ReadOnlyArenaSkipsWrites) {
    TempFile file;
    {
        core::ArenaOptions opts;
        opts.path = file.path();
        opts.size_mb = 8;
        opts.entity_capacity = 1024;
        core::HyperArena writable(opts);
        EXPECT_EQ(writable.components().registered_count(), 0u);
    }

    core::ArenaOptions ro_opts;
    ro_opts.path = file.path();
    ro_opts.size_mb = 8;
    ro_opts.entity_capacity = 1024;
    ro_opts.create_if_missing = false;
    ro_opts.read_only = true;

    const auto identity = identity_map();
    const std::vector<uint32_t> comm = {1, 2};
    const std::vector<float> heights = {0.1f, 0.2f};
    systems::MapperResult mr;
    mr.node_to_reeb = {{0}, {1}};

    // Unregistered + read-only: ensure fails, every writer is a no-op.
    {
        core::HyperArena ro(ro_opts);
        EXPECT_FALSE(systems::ensure_topology_component(ro).has_value());
        EXPECT_FALSE(
            ro.components().find(systems::kTopologyComponentName).has_value());
        EXPECT_FALSE(systems::persist_communities(ro, comm, identity));
        EXPECT_FALSE(systems::persist_persistence(ro, heights, identity));
        EXPECT_FALSE(systems::persist_mapper_clusters(ro, mr, identity));
    }

    // Register through a writable handle.
    {
        core::ArenaOptions opts = ro_opts;
        opts.read_only = false;
        core::HyperArena writable(opts);
        EXPECT_TRUE(systems::ensure_topology_component(writable).has_value());
    }

    // Registered + read-only: ensure finds the column; writers stay no-ops.
    core::HyperArena ro(ro_opts);
    auto comp = systems::ensure_topology_component(ro);
    ASSERT_TRUE(comp.has_value());
    EXPECT_FALSE(systems::persist_communities(ro, comm, identity));
    EXPECT_FALSE(systems::persist_persistence(ro, heights, identity));
    EXPECT_FALSE(systems::persist_mapper_clusters(ro, mr, identity));
}

// ---------------------------------------------------------------------------
// Executor round-trip
// ---------------------------------------------------------------------------

TEST_F(TopologyPersistenceTest, CommunityCommandExecutorRoundTrip) {
    std::vector<EntityId> eids;
    for (int i = 0; i < 6; ++i) {
        auto eid = arena_->entities().allocate();
        ASSERT_TRUE(eid.has_value());
        eids.push_back(*eid);
    }
    for (uint32_t i = 0; i < eids.size(); ++i) {
        ASSERT_EQ(eids[i], i);  // fresh arena allocates ascending ids
    }

    // Two disjoint triangles: one community per triangle is the optimum.
    core::Graph g(6);
    g.add_edge(0, 1);
    g.add_edge(1, 2);
    g.add_edge(2, 0);
    g.add_edge(3, 4);
    g.add_edge(4, 5);
    g.add_edge(5, 3);

    std::vector<uint32_t> labels(6, 0u);
    query::ExecutorContext ctx;
    ctx.graph = &g;
    ctx.communities = &labels;
    ctx.arena = arena_.get();
    ctx.node_entity = identity_map();

    query::Executor exec(ctx);
    auto result = exec.run("COMMUNITY iterations=10 seed=1");
    EXPECT_TRUE(result.success);
    EXPECT_NE(result.message.find("Louvain"), std::string::npos);
    EXPECT_EQ(result.message.find("memory only"), std::string::npos);

    // In-memory labels match a direct louvain run with the same config.
    const auto direct = systems::louvain(
        g, systems::LouvainConfig{.max_iterations = 10, .seed = 1});
    EXPECT_EQ(labels, direct.community_ids);

    // The labels were also persisted per entity.
    arena_->flush();
    auto comp = systems::ensure_topology_component(*arena_);
    ASSERT_TRUE(comp.has_value());
    auto& reg = arena_->components();
    for (uint32_t i = 0; i < 6; ++i) {
        const auto* tc = reg.get<components::TopologyComponent>(*comp, i);
        ASSERT_NE(tc, nullptr);
        EXPECT_EQ(tc->community_id, labels[i]) << "entity " << i;
    }

    // Without an arena the command still succeeds (labels in memory only).
    std::vector<uint32_t> labels2(6, 0u);
    query::ExecutorContext ctx2;
    ctx2.graph = &g;
    ctx2.communities = &labels2;
    query::Executor exec2(ctx2);
    auto result2 = exec2.run("COMMUNITY iterations=10 seed=1");
    EXPECT_TRUE(result2.success);
    EXPECT_EQ(labels2, direct.community_ids);
    EXPECT_NE(result2.message.find("memory only"), std::string::npos);

    // Lowercase spelling parses (case-insensitive dispatch).
    auto result3 = exec2.run("community iterations=5");
    EXPECT_TRUE(result3.success);
}
