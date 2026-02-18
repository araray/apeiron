// tests/test_c_api.cpp
// ============================================================================
// Apeiron — C API Binding Tests (IP-AUDIT-0003+0004)
// ============================================================================
//
// Tests for the C ABI functions defined in apeiron_c.h.
// These verify the opaque handle lifecycle and basic functionality.
//
// ============================================================================

#include "apeiron/bindings/apeiron_c.h"
#include "test_helpers.hpp"

#include <gtest/gtest.h>

#include <cstring>
#include <string>

using apeiron::test::TempFile;

// ============================================================================
// Version
// ============================================================================

TEST(CApi, Version) {
    const char* ver = aprn_version();
    ASSERT_NE(ver, nullptr);
    // Should contain major.minor.patch format
    std::string v(ver);
    EXPECT_NE(v.find('.'), std::string::npos);
}

// ============================================================================
// Error Handling
// ============================================================================

TEST(CApi, LastErrorInitiallyNull) {
    // After a fresh call sequence, no error should be set
    const char* err = aprn_last_error();
    // May or may not be null depending on previous tests, but calling
    // a valid function should clear it
    TempFile tf(".aprn");
    auto* arena = aprn_arena_open(tf.path().c_str(), 4, 1024, 1, 0);
    ASSERT_NE(arena, nullptr);
    EXPECT_EQ(aprn_last_error(), nullptr);
    aprn_arena_destroy(arena);
}

// ============================================================================
// Arena Lifecycle
// ============================================================================

TEST(CApi, ArenaCreateAndQuery) {
    TempFile tf(".aprn");
    auto* arena = aprn_arena_open(tf.path().c_str(), 4, 1024, 1, 0);
    ASSERT_NE(arena, nullptr);

    EXPECT_EQ(aprn_arena_entity_count(arena), 0u);
    EXPECT_EQ(aprn_arena_entity_capacity(arena), 1024u);
    EXPECT_EQ(aprn_arena_embedding_dim(arena), 0u); // No ingestion yet

    aprn_arena_flush(arena);
    aprn_arena_destroy(arena);
}

TEST(CApi, ArenaOpenNonExistent) {
    auto* arena = aprn_arena_open("/nonexistent/path.aprn", 4, 1024, 0, 0);
    EXPECT_EQ(arena, nullptr);
    const char* err = aprn_last_error();
    EXPECT_NE(err, nullptr);
}

TEST(CApi, ArenaNullHandleSafe) {
    // Should not crash on null handles
    aprn_arena_flush(nullptr);
    aprn_arena_destroy(nullptr);
    EXPECT_EQ(aprn_arena_entity_count(nullptr), 0u);
    EXPECT_EQ(aprn_arena_entity_capacity(nullptr), 0u);
}

// ============================================================================
// Graph
// ============================================================================

TEST(CApi, GraphCreateAndQuery) {
    auto* g = aprn_graph_create(10);
    ASSERT_NE(g, nullptr);

    EXPECT_EQ(aprn_graph_num_nodes(g), 10u);
    EXPECT_EQ(aprn_graph_num_edges(g), 0u);

    aprn_graph_add_edge(g, 0, 1, 1.0f, 0.5f);
    aprn_graph_add_edge(g, 1, 2, 0.8f, 0.3f);

    EXPECT_GT(aprn_graph_num_edges(g), 0u);
    EXPECT_GT(aprn_graph_degree(g, 0), 0u);
    EXPECT_GT(aprn_graph_degree(g, 1), 0u);

    aprn_graph_destroy(g);
}

TEST(CApi, GraphNullSafe) {
    EXPECT_EQ(aprn_graph_num_nodes(nullptr), 0u);
    EXPECT_EQ(aprn_graph_num_edges(nullptr), 0u);
    EXPECT_EQ(aprn_graph_degree(nullptr, 0), 0u);
    aprn_graph_destroy(nullptr);
}

// ============================================================================
// Pipeline
// ============================================================================

TEST(CApi, PipelineStubCreate) {
    TempFile tf(".aprn");
    auto* arena = aprn_arena_open(tf.path().c_str(), 8, 1024, 1, 0);
    ASSERT_NE(arena, nullptr);

    auto* pipeline = aprn_pipeline_create_stub(arena, 16, 256, 5);
    ASSERT_NE(pipeline, nullptr);

    aprn_pipeline_destroy(pipeline);
    aprn_arena_destroy(arena);
}

TEST(CApi, PipelineNullArena) {
    auto* pipeline = aprn_pipeline_create_stub(nullptr, 16, 256, 5);
    EXPECT_EQ(pipeline, nullptr);
    EXPECT_NE(aprn_last_error(), nullptr);
}

// ============================================================================
// CQL Execution
// ============================================================================

TEST(CApi, CQLHelp) {
    auto* g = aprn_graph_create(5);
    char* result = aprn_cql_execute("HELP", g, nullptr);
    ASSERT_NE(result, nullptr);
    std::string out(result);
    EXPECT_NE(out.find("SELECT"), std::string::npos);
    aprn_free_string(result);
    aprn_graph_destroy(g);
}

TEST(CApi, CQLStats) {
    auto* g = aprn_graph_create(10);
    aprn_graph_add_edge(g, 0, 1, 1.0f, 0.5f);
    char* result = aprn_cql_execute("STATS", g, nullptr);
    ASSERT_NE(result, nullptr);
    std::string out(result);
    EXPECT_NE(out.find("10"), std::string::npos); // Should mention 10 nodes
    aprn_free_string(result);
    aprn_graph_destroy(g);
}

TEST(CApi, CQLNullQuery) {
    char* result = aprn_cql_execute(nullptr, nullptr, nullptr);
    EXPECT_EQ(result, nullptr);
    EXPECT_NE(aprn_last_error(), nullptr);
}

// ============================================================================
// HNSW
// ============================================================================

TEST(CApi, HNSWNullArena) {
    auto* idx = aprn_hnsw_create(nullptr, 16, 0, 0, 0);
    EXPECT_EQ(idx, nullptr);
    EXPECT_NE(aprn_last_error(), nullptr);
}

TEST(CApi, HNSWNullSafe) {
    EXPECT_EQ(aprn_hnsw_node_count(nullptr), 0u);
    EXPECT_EQ(aprn_hnsw_insert(nullptr, 0), UINT32_MAX);
    aprn_hnsw_destroy(nullptr);
}
