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

// The C ABI exposes no blob writer, so fixtures are laid down through the
// C++ engine side and then read back through the C API.
#include "apeiron/core/HyperArena.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <span>
#include <string>
#include <vector>

using apeiron::test::TempFile;

namespace {

/// Deterministic prose-like filler (word-separated, so the chunker's
/// word-boundary logic behaves like real text).
std::string make_prose_text(std::size_t approx_chars) {
    static const char* const kWords[] = {
        "arena", "vector", "graph",  "entity",  "cluster", "node",
        "edge",  "search", "embed",  "index",   "chunk",   "blob",
        "query", "hnsw",   "community"};
    std::string text;
    uint32_t seed = 1234567u;
    while (text.size() < approx_chars) {
        seed = seed * 1103515245u + 12345u;
        text += kWords[(seed >> 16) % 15];
        text += ' ';
    }
    return text;
}

std::span<const std::byte> as_float_bytes(const std::vector<float>& v) {
    return std::as_bytes(std::span<const float>{v.data(), v.size()});
}

apeiron::core::ArenaOptions fixture_opts(const std::filesystem::path& p,
                                         std::size_t size_mb) {
    apeiron::core::ArenaOptions opts{};
    opts.path = p;
    opts.size_mb = size_mb;
    opts.entity_capacity = 1024;
    opts.create_if_missing = true;
    return opts;
}

} // anonymous namespace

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
    (void)aprn_last_error();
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

// ============================================================================
// Blob Heap — happy path
// ============================================================================

TEST(CApi, BlobReadRoundTrip) {
    TempFile tf(".aprn");
    const std::string payload =
        "apeiron-blob-heap-round-trip-payload-0123456789";
    {
        apeiron::core::HyperArena arena(fixture_opts(tf.path(), 4));
        auto off = arena.blob_append(payload);
        ASSERT_TRUE(off.has_value());
        EXPECT_EQ(*off, 0u); // first append starts at blob-heap offset 0
        arena.flush();
    }

    auto* arena = aprn_arena_open(tf.path().c_str(), 4, 1024, 0, 0);
    ASSERT_NE(arena, nullptr);

    const void* out = nullptr;
    auto n = aprn_blob_read(arena, 0,
                            static_cast<uint32_t>(payload.size()), &out);
    ASSERT_EQ(n, payload.size());
    EXPECT_EQ(std::memcmp(out, payload.data(), payload.size()), 0);

    // Out-of-range read reports failure instead of crashing.
    EXPECT_EQ(aprn_blob_read(arena, 1ull << 40, 16, &out), 0u);

    aprn_arena_destroy(arena);
}

// ============================================================================
// Vector access — superblock base correction
// ============================================================================

TEST(CApi, GetVectorLegacyBaseZero) {
    TempFile tf(".aprn");
    const uint32_t dim = 4;
    {
        apeiron::core::HyperArena arena(fixture_opts(tf.path(), 4));
        std::vector<float> v0 = {1.f, 2.f, 3.f, 4.f};
        std::vector<float> v1 = {5.f, 6.f, 7.f, 8.f};
        ASSERT_TRUE(arena.blob_append(as_float_bytes(v0)).has_value());
        ASSERT_TRUE(arena.blob_append(as_float_bytes(v1)).has_value());
        for (int i = 0; i < 2; ++i) {
            ASSERT_TRUE(arena.entities().allocate().has_value());
        }
        // Legacy layout: vectors at blob-heap offset 0.
        EXPECT_EQ(arena.superblock().vector_base_offset, 0u);
        arena.flush();
    }

    auto* arena = aprn_arena_open(tf.path().c_str(), 4, 1024, 0, 0);
    ASSERT_NE(arena, nullptr);

    const float* out = nullptr;
    ASSERT_EQ(aprn_get_vector(arena, 0, dim, &out), 1);
    EXPECT_FLOAT_EQ(out[0], 1.f);
    EXPECT_FLOAT_EQ(out[3], 4.f);

    ASSERT_EQ(aprn_get_vector(arena, 1, dim, &out), 1);
    EXPECT_FLOAT_EQ(out[0], 5.f);
    EXPECT_FLOAT_EQ(out[3], 8.f);

    // Past the written block: unavailable.
    EXPECT_EQ(aprn_get_vector(arena, 2, dim, &out), 0);
    // Null-safety.
    EXPECT_EQ(aprn_get_vector(nullptr, 0, dim, &out), 0);

    aprn_arena_destroy(arena);
}

TEST(CApi, GetVectorHonorsSuperblockBase) {
    TempFile tf(".aprn");
    const uint32_t dim = 4;
    constexpr uint64_t kBase = 64; // padding region precedes the vectors
    {
        apeiron::core::HyperArena arena(fixture_opts(tf.path(), 4));
        std::vector<std::byte> pad(kBase, std::byte{0xAB});
        ASSERT_TRUE(arena.blob_append(pad).has_value());
        std::vector<std::vector<float>> vecs = {
            {1.f, 2.f, 3.f, 4.f},
            {5.f, 6.f, 7.f, 8.f},
            {9.f, 10.f, 11.f, 12.f},
        };
        for (const auto& v : vecs) {
            ASSERT_TRUE(arena.blob_append(as_float_bytes(v)).has_value());
        }
        arena.superblock().vector_base_offset = kBase;
        for (int i = 0; i < 3; ++i) {
            ASSERT_TRUE(arena.entities().allocate().has_value());
        }
        arena.flush();
    }

    auto* arena = aprn_arena_open(tf.path().c_str(), 4, 1024, 0, 0);
    ASSERT_NE(arena, nullptr);

    const float* out = nullptr;
    // Entity 2 lives at base + 2*dim*4; without base correction the read
    // would land in the 0xAB padding region.
    ASSERT_EQ(aprn_get_vector(arena, 2, dim, &out), 1);
    EXPECT_FLOAT_EQ(out[0], 9.f);
    EXPECT_FLOAT_EQ(out[3], 12.f);

    ASSERT_EQ(aprn_get_vector(arena, 0, dim, &out), 1);
    EXPECT_FLOAT_EQ(out[0], 1.f);

    // Past the written block: unavailable.
    EXPECT_EQ(aprn_get_vector(arena, 3, dim, &out), 0);

    aprn_arena_destroy(arena);
}

// ============================================================================
// HNSW — insert / search happy path
// ============================================================================

TEST(CApi, HNSWInsertSearchRoundTrip) {
    TempFile tf(".aprn");
    const uint32_t dim = 4;
    constexpr uint64_t kBase = 32;
    {
        apeiron::core::HyperArena arena(fixture_opts(tf.path(), 8));
        std::vector<std::byte> pad(kBase, std::byte{0xCD});
        ASSERT_TRUE(arena.blob_append(pad).has_value());
        // Two entities per one-hot direction; entity i's vector is vecs[i].
        std::vector<std::vector<float>> vecs = {
            {1.f, 0.f, 0.f, 0.f}, {1.f, 0.f, 0.f, 0.f},
            {0.f, 1.f, 0.f, 0.f}, {0.f, 1.f, 0.f, 0.f},
            {0.f, 0.f, 1.f, 0.f}, {0.f, 0.f, 1.f, 0.f},
            {0.f, 0.f, 0.f, 1.f}, {0.f, 0.f, 0.f, 1.f},
        };
        for (const auto& v : vecs) {
            ASSERT_TRUE(arena.blob_append(as_float_bytes(v)).has_value());
        }
        arena.superblock().vector_base_offset = kBase;
        for (int i = 0; i < 8; ++i) {
            ASSERT_TRUE(arena.entities().allocate().has_value());
        }
        arena.flush();
    }

    auto* arena = aprn_arena_open(tf.path().c_str(), 8, 1024, 0, 0);
    ASSERT_NE(arena, nullptr);

    auto* idx = aprn_hnsw_create(arena, dim, 0, 0, 0);
    ASSERT_NE(idx, nullptr);

    // Insert out of entity order so node ids and entity ids diverge:
    // node i holds entity order[i].
    const std::vector<uint64_t> order = {4, 5, 6, 7, 0, 1, 2, 3};
    for (uint32_t i = 0; i < order.size(); ++i) {
        EXPECT_EQ(aprn_hnsw_insert(idx, order[i]), i);
    }
    EXPECT_EQ(aprn_hnsw_node_count(idx), 8u);

    // Query with entity 4's vector (one-hot along dim 2).
    std::vector<float> query = {0.f, 0.f, 1.f, 0.f};
    aprn_search_result_t results[3] = {};
    auto n = aprn_hnsw_search(idx, query.data(), 3, results);
    ASSERT_EQ(n, 3u);
    EXPECT_LT(results[0].distance, 0.01f); // identical vector
    // The two entities sharing that direction occupy the top two slots and
    // are reported as REAL entity ids (4 and 5), not internal node ids.
    std::vector<uint64_t> top2 = {results[0].entity_id, results[1].entity_id};
    std::sort(top2.begin(), top2.end());
    EXPECT_EQ(top2[0], 4u);
    EXPECT_EQ(top2[1], 5u);
    EXPECT_GT(results[2].distance, 0.5f); // orthogonal direction

    aprn_hnsw_destroy(idx);
    aprn_arena_destroy(arena);
}

// ============================================================================
// Pipeline — file-backed embeddings
// ============================================================================

TEST(CApi, PipelineCreateFileNullAndDimChecks) {
    EXPECT_EQ(aprn_pipeline_create_file(nullptr, "x.bin", 0, 256, 5), nullptr);
    EXPECT_NE(aprn_last_error(), nullptr);

    TempFile tf(".aprn");
    auto* arena = aprn_arena_open(tf.path().c_str(), 4, 1024, 1, 0);
    ASSERT_NE(arena, nullptr);

    EXPECT_EQ(aprn_pipeline_create_file(arena, nullptr, 0, 256, 5), nullptr);
    EXPECT_NE(aprn_last_error(), nullptr);

    EXPECT_EQ(aprn_pipeline_create_file(arena, "/nonexistent/apeiron_vecs.bin",
                                        0, 256, 5),
              nullptr);
    EXPECT_NE(aprn_last_error(), nullptr);

    aprn_arena_destroy(arena);
}

TEST(CApi, PipelineCreateFileAndIngest) {
    // Documented binary format: u32 count, u32 dim, count*dim row-major
    // little-endian floats.
    TempFile vecs(".bin");
    {
        std::ofstream out(vecs.path(), std::ios::binary);
        const uint32_t count = 128;
        const uint32_t dim = 8;
        out.write(reinterpret_cast<const char*>(&count), sizeof(count));
        out.write(reinterpret_cast<const char*>(&dim), sizeof(dim));
        for (uint32_t j = 0; j < count * dim; ++j) {
            float v = static_cast<float>(static_cast<int>(j % 17) - 8) * 0.125f;
            out.write(reinterpret_cast<const char*>(&v), sizeof(v));
        }
    }
    TempFile txt(".txt");
    {
        std::ofstream out(txt.path());
        out << make_prose_text(4000);
    }
    TempFile tf(".aprn");
    auto* arena = aprn_arena_open(tf.path().c_str(), 8, 1024, 1, 0);
    ASSERT_NE(arena, nullptr);

    // Non-zero dim disagreeing with the file header must be rejected.
    EXPECT_EQ(aprn_pipeline_create_file(arena, vecs.path().c_str(), 16, 256, 5),
              nullptr);
    EXPECT_NE(aprn_last_error(), nullptr);

    auto* pipeline = aprn_pipeline_create_file(arena, vecs.path().c_str(), 8, 256, 5);
    ASSERT_NE(pipeline, nullptr);

    uint32_t chunks = 0, nodes = 0;
    ASSERT_EQ(aprn_pipeline_ingest_file(pipeline, txt.path().c_str(),
                                        &chunks, &nodes),
              0);
    EXPECT_GT(chunks, 0u);
    EXPECT_EQ(nodes, chunks); // one HNSW node per chunk
    EXPECT_EQ(aprn_arena_entity_count(arena), static_cast<uint64_t>(chunks));
    EXPECT_EQ(aprn_arena_embedding_dim(arena), 8u); // persisted by pipeline

    aprn_pipeline_destroy(pipeline);
    aprn_arena_destroy(arena);
}

// ============================================================================
// CQL over the C ABI — vector-aware wiring end-to-end
// ============================================================================

TEST(CApi, CQLWithHnswEndToEnd) {
    TempFile tf(".aprn");
    auto* arena = aprn_arena_open(tf.path().c_str(), 8, 1024, 1, 0);
    ASSERT_NE(arena, nullptr);

    TempFile txt(".txt");
    {
        std::ofstream out(txt.path());
        out << make_prose_text(4000);
    }

    auto* pipeline = aprn_pipeline_create_stub(arena, 16, 256, 5);
    ASSERT_NE(pipeline, nullptr);
    uint32_t chunks = 0, nodes = 0;
    ASSERT_EQ(aprn_pipeline_ingest_file(pipeline, txt.path().c_str(),
                                        &chunks, &nodes),
              0);
    ASSERT_GE(chunks, 6u); // room for k=5 neighbours
    aprn_pipeline_destroy(pipeline);

    const uint64_t n = aprn_arena_entity_count(arena);
    ASSERT_GE(n, 6u);

    // Attach to the index the pipeline built; its nodes already exist.
    auto* idx = aprn_hnsw_create(arena, 16, 0, 0, 0);
    ASSERT_NE(idx, nullptr);
    EXPECT_EQ(aprn_hnsw_node_count(idx), static_cast<uint32_t>(n));

    auto* g = aprn_graph_create(static_cast<uint32_t>(n));
    ASSERT_NE(g, nullptr);

    // STATS is unaffected by the vector wiring.
    char* stats = aprn_cql_execute("STATS", g, idx);
    ASSERT_NE(stats, nullptr);
    std::string stats_out(stats);
    EXPECT_NE(stats_out.find("Nodes:"), std::string::npos);
    aprn_free_string(stats);

    // NEAREST must go through the wired HNSW nn_search callback: the graph
    // has no edges, so the unwired fallback would report "0 neighbor(s)".
    char* nearest = aprn_cql_execute("NEAREST 0 k=5", g, idx);
    ASSERT_NE(nearest, nullptr);
    std::string nearest_out(nearest);
    EXPECT_EQ(nearest_out.substr(0, 14), "5 nearest of 0");
    EXPECT_EQ(nearest_out.find("neighbor(s)"), std::string::npos);
    aprn_free_string(nearest);

    // SEARCH degrades gracefully: the C ABI has no embedding callback yet.
    char* search = aprn_cql_execute("SEARCH \"cluster collapse\" k=3", g, idx);
    ASSERT_NE(search, nullptr);
    std::string search_out(search);
    EXPECT_NE(search_out.find("Error:"), std::string::npos);
    EXPECT_NE(search_out.find("embedding"), std::string::npos);
    aprn_free_string(search);

    aprn_graph_destroy(g);
    aprn_hnsw_destroy(idx);
    aprn_arena_destroy(arena);
}

// ============================================================================
// Arena open — size_mb is derived from the file when it exists
// ============================================================================

TEST(CApi, ArenaOpenIgnoresMismatchedSizeMb) {
    TempFile tf(".aprn");
    constexpr uint32_t dim = 8;
    std::vector<float> v0;
    uint64_t count = 0;
    {
        auto* arena = aprn_arena_open(tf.path().c_str(), 8, 1024, 1, 0);
        ASSERT_NE(arena, nullptr);

        auto* pipeline = aprn_pipeline_create_stub(arena, dim, 256, 5);
        ASSERT_NE(pipeline, nullptr);

        TempFile txt(".txt");
        {
            std::ofstream out(txt.path());
            out << make_prose_text(4000);
        }
        uint32_t chunks = 0, nodes = 0;
        ASSERT_EQ(aprn_pipeline_ingest_file(pipeline, txt.path().c_str(),
                                          &chunks, &nodes),
                  0);
        EXPECT_GT(chunks, 0u);

        count = aprn_arena_entity_count(arena);
        EXPECT_EQ(count, static_cast<uint64_t>(chunks));
        EXPECT_EQ(aprn_arena_embedding_dim(arena), dim);

        const float* vec = nullptr;
        ASSERT_EQ(aprn_get_vector(arena, 0, dim, &vec), 1);
        v0.assign(vec, vec + dim);

        aprn_pipeline_destroy(pipeline);
        aprn_arena_flush(arena);
        aprn_arena_destroy(arena);
    }

    // Reopen with a wildly wrong SMALL size: the file must not be truncated
    // to 1 MiB — the real file size is used instead.
    {
        auto* arena = aprn_arena_open(tf.path().c_str(), 1, 0, 0, 0);
        ASSERT_NE(arena, nullptr);
        EXPECT_EQ(aprn_arena_entity_count(arena), count);
        EXPECT_EQ(aprn_arena_embedding_dim(arena), dim);
        const float* vec = nullptr;
        ASSERT_EQ(aprn_get_vector(arena, 0, dim, &vec), 1);
        EXPECT_EQ(std::memcmp(vec, v0.data(), v0.size() * sizeof(float)), 0);
        aprn_arena_destroy(arena);
    }

    // Reopen with a wildly wrong LARGE size: the file must not be extended
    // to 4096 MiB either.
    {
        auto* arena = aprn_arena_open(tf.path().c_str(), 4096, 0, 0, 0);
        ASSERT_NE(arena, nullptr);
        EXPECT_EQ(aprn_arena_entity_count(arena), count);
        aprn_arena_destroy(arena);
    }

    EXPECT_EQ(std::filesystem::file_size(tf.path()), 8ull * 1024 * 1024);
}

// ============================================================================
// Hostile arguments (spec T17): every call returns its error value with
// aprn_last_error set; none crashes, hangs or answers from the wrong place.
// ============================================================================

namespace {

/// An arena with 16-dimensional stub vectors and the index ingest built.
struct IngestedArena {
    TempFile file{".aprn"};
    aprn_arena_t* arena = nullptr;
    uint64_t count = 0;
    explicit IngestedArena(int read_only = 0) {
        TempFile txt(".txt");
        { std::ofstream(txt.path()) << make_prose_text(4000); }
        auto* a = aprn_arena_open(file.path().c_str(), 8, 1024, 1, 0);
        auto* p = aprn_pipeline_create_stub(a, 16, 256, 5);
        uint32_t chunks = 0, nodes = 0;
        if (p == nullptr || aprn_pipeline_ingest_file(p, txt.path().c_str(), &chunks, &nodes) != 0) {
            ADD_FAILURE() << "fixture ingest failed: " << (aprn_last_error() ? aprn_last_error() : "");
        }
        aprn_pipeline_destroy(p);
        count = aprn_arena_entity_count(a);
        aprn_arena_destroy(a);
        arena = aprn_arena_open(file.path().c_str(), 0, 0, 0, read_only);
    }
    ~IngestedArena() { aprn_arena_destroy(arena); }
};

std::string last_error() { return aprn_last_error() ? aprn_last_error() : ""; }

}  // namespace

TEST(CApiHostile, BlobReadsNeverWrapPastTheHeap) {
    IngestedArena f;
    ASSERT_NE(f.arena, nullptr);
    const void* p = nullptr;
    EXPECT_GT(aprn_blob_read(f.arena, 0, 16, &p), 0u);
    // offset + length wrapped below the heap's end and read wild memory.
    EXPECT_EQ(aprn_blob_read(f.arena, UINT64_MAX, 16, &p), 0u);
    EXPECT_EQ(aprn_blob_read(f.arena, UINT64_MAX - 3, 16, &p), 0u);
    EXPECT_EQ(aprn_blob_read(f.arena, uint64_t{1} << 63, UINT32_MAX, &p), 0u);
}

TEST(CApiHostile, VectorsAreReadOnlyForTheArenasDimensionAndIds) {
    IngestedArena f;
    ASSERT_NE(f.arena, nullptr);
    ASSERT_EQ(aprn_arena_embedding_dim(f.arena), 16u);
    const float* v = nullptr;
    const float* w = nullptr;
    ASSERT_EQ(aprn_get_vector(f.arena, 1, 16, &v), 1);
    ASSERT_EQ(aprn_get_vector(f.arena, f.count - 1, 16, &w), 1);
    EXPECT_NE(v, w);
    // 2^59 * 64 bytes wrapped to offset 0 and returned vector 0.
    for (const uint64_t id : {uint64_t{1} << 58, uint64_t{1} << 59, UINT64_MAX, aprn_arena_entity_capacity(f.arena)}) {
        EXPECT_EQ(aprn_get_vector(f.arena, id, 16, &v), 0) << id;
        EXPECT_NE(last_error().find("capacity"), std::string::npos) << id;
    }
    // A damaged vector base near 2^64: base + id * 64 wrapped to a small,
    // readable offset.
    {
        aprn_arena_destroy(f.arena);
        {
            apeiron::core::HyperArena raw(apeiron::core::ArenaOptions{.path = f.file.path()});
            raw.superblock().vector_base_offset = UINT64_MAX - 10;
            raw.flush();
        }
        f.arena = aprn_arena_open(f.file.path().c_str(), 0, 0, 0, 0);
        ASSERT_NE(f.arena, nullptr);
        EXPECT_EQ(aprn_get_vector(f.arena, 1, 16, &v), 0);
        EXPECT_EQ(aprn_get_vector(f.arena, 0, 16, &v), 0);
    }
    // A dimension other than the arena's read across vector boundaries.
    for (const uint32_t dim : {0u, 8u, 17u, UINT32_MAX}) {
        EXPECT_EQ(aprn_get_vector(f.arena, 1, dim, &v), 0) << dim;
        EXPECT_NE(last_error().find("dim"), std::string::npos) << dim;
    }
}

TEST(CApiHostile, IndexesTakeTheArenasDimensionAndARefusedInsertLeavesThemAsTheyWere) {
    {
        IngestedArena f;
        ASSERT_NE(f.arena, nullptr);
        // dim 0 attached and read every vector as empty.
        for (const uint32_t dim : {0u, 8u, (1u << 20) + 1, UINT32_MAX}) {
            EXPECT_EQ(aprn_hnsw_create(f.arena, dim, 0, 0, 0), nullptr) << dim;
            EXPECT_NE(last_error().find("dim"), std::string::npos) << dim;
        }
        auto* idx = aprn_hnsw_create(f.arena, 16, 0, 0, 0);
        ASSERT_NE(idx, nullptr);
        std::vector<float> q(16, 0.25f);
        std::vector<aprn_search_result_t> res(f.count);
        EXPECT_EQ(aprn_hnsw_search(idx, q.data(), 0, res.data()), 0u);
        EXPECT_EQ(aprn_hnsw_search(idx, q.data(), SIZE_MAX, res.data()), static_cast<uint32_t>(f.count));
        aprn_hnsw_destroy(idx);
    }
    // A read-only arena: the insert wrote into the read-only mapping (SIGSEGV).
    IngestedArena ro(1);
    ASSERT_NE(ro.arena, nullptr);
    auto* idx = aprn_hnsw_create(ro.arena, 16, 0, 0, 0);
    ASSERT_NE(idx, nullptr);
    const uint32_t before = aprn_hnsw_node_count(idx);
    EXPECT_EQ(aprn_hnsw_insert(idx, 0), UINT32_MAX);
    EXPECT_NE(last_error().find("read-only"), std::string::npos) << last_error();
    EXPECT_EQ(aprn_hnsw_node_count(idx), before);
    aprn_hnsw_destroy(idx);
}

TEST(CApiHostile, GraphsKeepToTheirNodesAndASizeTheyCanHold) {
    // 2^32 - 1 nodes ran for minutes; an edge past the nodes aborted.
    EXPECT_EQ(aprn_graph_create(UINT32_MAX), nullptr);
    EXPECT_NE(last_error().find("at most"), std::string::npos);
    EXPECT_EQ(aprn_graph_create((1u << 28) + 1), nullptr);
    auto* empty = aprn_graph_create(0);
    ASSERT_NE(empty, nullptr);
    aprn_graph_add_edge(empty, 0, 0, 1.0f, 1.0f);
    EXPECT_EQ(aprn_graph_num_edges(empty), 0u);
    aprn_graph_destroy(empty);

    auto* g = aprn_graph_create(3);
    ASSERT_NE(g, nullptr);
    aprn_graph_add_edge(g, 5, 7, 1.0f, 1.0f);
    EXPECT_NE(last_error().find("outside"), std::string::npos);
    aprn_graph_add_edge(g, 0, UINT32_MAX, 1.0f, 1.0f);
    aprn_graph_add_edge(g, 3, 0, 1.0f, 1.0f);  // n itself is past the last node
    aprn_graph_add_edge_full(g, 0, 1, 1.0f, 1.0f, 1.0f, 5);
    EXPECT_EQ(aprn_graph_num_edges(g), 0u);
    aprn_graph_add_edge(g, 0, 2, 1.0f, 1.0f);
    EXPECT_EQ(last_error(), "");
    EXPECT_EQ(aprn_graph_num_edges(g), 2u);  // one arc each way
    EXPECT_EQ(aprn_graph_degree(g, 0), 1u);
    EXPECT_EQ(aprn_graph_degree(g, 3), 0u);
    EXPECT_EQ(aprn_graph_degree(g, UINT32_MAX), 0u);
    aprn_graph_destroy(g);
}

TEST(CApiHostile, PipelinesTakeAUsableDimensionAndIngestErrorsComeBackAsStatuses) {
    TempFile tf(".aprn");
    auto* arena = aprn_arena_open(tf.path().c_str(), 8, 1024, 1, 0);
    ASSERT_NE(arena, nullptr);
    for (const uint32_t dim : {0u, (1u << 20) + 1, UINT32_MAX}) {
        EXPECT_EQ(aprn_pipeline_create_stub(arena, dim, 256, 5), nullptr) << dim;
        EXPECT_NE(last_error().find("dim must be from 1 to 1048576"), std::string::npos) << dim;
        EXPECT_EQ(aprn_pipeline_create_external(arena, "cat", dim, 256, 5), nullptr) << dim;
    }
    // An embeddings file declaring 2^21 floats a vector.
    TempFile emb(".bin");
    {
        std::ofstream out(emb.path(), std::ios::binary);
        const uint32_t header[2] = {1, 1u << 21};
        out.write(reinterpret_cast<const char*>(header), sizeof header);
        std::vector<float> row(1u << 21, 0.5f);
        out.write(reinterpret_cast<const char*>(row.data()), static_cast<std::streamsize>(row.size() * sizeof(float)));
    }
    EXPECT_EQ(aprn_pipeline_create_file(arena, emb.path().c_str(), 0, 256, 5), nullptr);
    EXPECT_NE(last_error().find("embeddings file: dim"), std::string::npos) << last_error();

    auto* p = aprn_pipeline_create_stub(arena, 16, 256, 5);
    ASSERT_NE(p, nullptr);
    // A directory threw out of the call and aborted the process.
    EXPECT_EQ(aprn_pipeline_ingest_file(p, std::filesystem::temp_directory_path().c_str(), nullptr, nullptr), 1);
    EXPECT_NE(last_error(), "");
    TempFile txt(".txt");
    { std::ofstream(txt.path()) << make_prose_text(2000); }
    EXPECT_EQ(aprn_pipeline_ingest_file(p, txt.path().c_str(), nullptr, nullptr), 0) << last_error();
    aprn_pipeline_destroy(p);
    // The arena now records 16: another dimension is refused before any work.
    EXPECT_EQ(aprn_pipeline_create_stub(arena, 8, 256, 5), nullptr);
    EXPECT_NE(last_error().find("arena's embedding dimension 16"), std::string::npos) << last_error();
    aprn_arena_destroy(arena);
}

// Wave 197: every refused insert said "the index is full"; it names the
// reason, and an id past the capacity is refused before any read.
TEST(CApiHostile, ARefusedInsertNamesItsReason) {
    IngestedArena f;
    ASSERT_NE(f.arena, nullptr);
    auto* idx = aprn_hnsw_create(f.arena, 16, 0, 0, 0);
    ASSERT_NE(idx, nullptr);
    const uint32_t before = aprn_hnsw_node_count(idx);
    const uint64_t cap = aprn_arena_entity_capacity(f.arena);
    for (const uint64_t id : {cap, cap + 1, UINT64_MAX}) {
        EXPECT_EQ(aprn_hnsw_insert(idx, id), UINT32_MAX) << id;
        EXPECT_EQ(last_error(), "entity " + std::to_string(id) + " is past the arena's capacity of " +
                                    std::to_string(cap));
    }
    EXPECT_EQ(aprn_hnsw_insert(idx, cap - 1), UINT32_MAX);
    EXPECT_EQ(last_error(), "entity " + std::to_string(cap - 1) + " has no vector");
    EXPECT_EQ(aprn_hnsw_node_count(idx), before);
    aprn_hnsw_destroy(idx);
}
