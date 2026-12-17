// tests/test_ingest.cpp
// ============================================================================
// Apeiron — Ingestion Pipeline Tests (Phase 5)
// ============================================================================
//
// Tests for:
//   - StubEmbeddingProvider  (determinism, normalization, edge cases)
//   - FileEmbeddingProvider  (binary load, sequential serving)
//   - DocumentChunker        (splitting, overlap, word boundaries)
//   - Input format detection (extension-based)
//   - read_documents         (PlainText, CSV, JSONL)
//   - IngestPipeline         (full end-to-end flow)
//
// ============================================================================

#include "apeiron/systems/Ingest.hpp"
#include "apeiron/systems/Lineage.hpp"
#include "apeiron/core/HyperArena.hpp"
#include "apeiron/core/HNSWIndex.hpp"
#include "apeiron/core/Types.hpp"
#include "test_helpers.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <chrono>
#include <memory>
#include <span>
#include <stop_token>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <atomic>
#include <numeric>
#include <string>
#include <sstream>
#include <thread>
#include <vector>

using namespace apeiron;
using namespace apeiron::systems;
using namespace apeiron::core;
using apeiron::test::TempFile;

// ============================================================================
// StubEmbeddingProvider Tests
// ============================================================================

TEST(StubEmbedding, ProducesCorrectDimension) {
    constexpr uint32_t dim = 64;
    StubEmbeddingProvider stub(dim);
    EXPECT_EQ(stub.dim(), dim);
    EXPECT_EQ(stub.name(), "StubEmbeddingProvider");

    std::vector<float> vec(dim);
    EXPECT_TRUE(stub.embed("hello world", vec));
}

TEST(StubEmbedding, OutputIsL2Normalized) {
    constexpr uint32_t dim = 128;
    StubEmbeddingProvider stub(dim);

    std::vector<float> vec(dim);
    ASSERT_TRUE(stub.embed("test text for normalization", vec));

    float norm_sq = 0.0f;
    for (auto v : vec) norm_sq += v * v;
    EXPECT_NEAR(std::sqrt(norm_sq), 1.0f, 1e-5f);
}

TEST(StubEmbedding, DeterministicSameText) {
    constexpr uint32_t dim = 32;
    StubEmbeddingProvider stub1(dim, 42);
    StubEmbeddingProvider stub2(dim, 42);

    std::vector<float> v1(dim), v2(dim);
    ASSERT_TRUE(stub1.embed("identical input", v1));
    ASSERT_TRUE(stub2.embed("identical input", v2));

    for (uint32_t i = 0; i < dim; ++i) {
        EXPECT_FLOAT_EQ(v1[i], v2[i]) << "Mismatch at dim " << i;
    }
}

TEST(StubEmbedding, DifferentTextProducesDifferentVectors) {
    constexpr uint32_t dim = 32;
    StubEmbeddingProvider stub(dim);

    std::vector<float> v1(dim), v2(dim);
    ASSERT_TRUE(stub.embed("alpha", v1));
    ASSERT_TRUE(stub.embed("beta", v2));

    // At least some components should differ
    bool any_diff = false;
    for (uint32_t i = 0; i < dim; ++i) {
        if (v1[i] != v2[i]) { any_diff = true; break; }
    }
    EXPECT_TRUE(any_diff);
}

TEST(StubEmbedding, DifferentSeedsProduceDifferentVectors) {
    constexpr uint32_t dim = 32;
    StubEmbeddingProvider stub1(dim, 1);
    StubEmbeddingProvider stub2(dim, 2);

    std::vector<float> v1(dim), v2(dim);
    ASSERT_TRUE(stub1.embed("same text", v1));
    ASSERT_TRUE(stub2.embed("same text", v2));

    bool any_diff = false;
    for (uint32_t i = 0; i < dim; ++i) {
        if (v1[i] != v2[i]) { any_diff = true; break; }
    }
    EXPECT_TRUE(any_diff);
}

TEST(StubEmbedding, FailsOnTooSmallBuffer) {
    StubEmbeddingProvider stub(64);
    std::vector<float> small_buf(32);  // Too small
    EXPECT_FALSE(stub.embed("test", small_buf));
}

TEST(StubEmbedding, EmptyTextStillEmbeds) {
    constexpr uint32_t dim = 16;
    StubEmbeddingProvider stub(dim);
    std::vector<float> vec(dim);
    // Empty text should still produce a vector (from seed alone)
    EXPECT_TRUE(stub.embed("", vec));
    float norm_sq = 0.0f;
    for (auto v : vec) norm_sq += v * v;
    EXPECT_NEAR(std::sqrt(norm_sq), 1.0f, 1e-5f);
}

// ============================================================================
// FileEmbeddingProvider Tests
// ============================================================================

/// Helper: write a binary embedding file.
static void write_embedding_file(const std::filesystem::path& path,
                                 uint32_t count, uint32_t dim,
                                 const std::vector<float>& data) {
    std::ofstream out(path, std::ios::binary);
    out.write(reinterpret_cast<const char*>(&count), sizeof(count));
    out.write(reinterpret_cast<const char*>(&dim), sizeof(dim));
    out.write(reinterpret_cast<const char*>(data.data()),
              static_cast<std::streamsize>(data.size() * sizeof(float)));
}

TEST(FileEmbedding, LoadsAndServesSequentially) {
    TempFile tf(".bin");
    constexpr uint32_t count = 3, dim = 4;
    std::vector<float> data(count * dim);
    // Fill with recognizable pattern: vec[i] = {i+0.1, i+0.2, i+0.3, i+0.4}
    for (uint32_t i = 0; i < count; ++i) {
        for (uint32_t d = 0; d < dim; ++d) {
            data[i * dim + d] = static_cast<float>(i) + (static_cast<float>(d) + 1.0f) * 0.1f;
        }
    }
    write_embedding_file(tf.path(), count, dim, data);

    FileEmbeddingProvider fep(tf.path());
    EXPECT_EQ(fep.dim(), dim);
    EXPECT_EQ(fep.count(), count);
    EXPECT_EQ(fep.position(), 0u);
    EXPECT_EQ(fep.name(), "FileEmbeddingProvider");

    std::vector<float> buf(dim);
    // Vector 0
    ASSERT_TRUE(fep.embed("ignored", buf));
    EXPECT_EQ(fep.position(), 1u);
    for (uint32_t d = 0; d < dim; ++d) {
        EXPECT_FLOAT_EQ(buf[d], data[d]);
    }

    // Vector 1
    ASSERT_TRUE(fep.embed("also ignored", buf));
    EXPECT_EQ(fep.position(), 2u);
    for (uint32_t d = 0; d < dim; ++d) {
        EXPECT_FLOAT_EQ(buf[d], data[dim + d]);
    }

    // Vector 2
    ASSERT_TRUE(fep.embed("still ignored", buf));
    EXPECT_EQ(fep.position(), 3u);

    // Exhausted — should fail
    EXPECT_FALSE(fep.embed("no more", buf));
}

TEST(FileEmbedding, ThrowsOnMissingFile) {
    EXPECT_THROW(FileEmbeddingProvider("/nonexistent/file.bin"),
                 std::runtime_error);
}

TEST(FileEmbedding, ThrowsOnInvalidHeader) {
    TempFile tf(".bin");
    // Write a file with count=0
    std::ofstream out(tf.path(), std::ios::binary);
    uint32_t zero = 0, one = 1;
    out.write(reinterpret_cast<const char*>(&zero), sizeof(zero));
    out.write(reinterpret_cast<const char*>(&one), sizeof(one));
    out.close();

    EXPECT_THROW(FileEmbeddingProvider(tf.path()), std::runtime_error);
}

// ============================================================================
// DocumentChunker Tests
// ============================================================================

TEST(Chunker, EmptyText) {
    DocumentChunker chunker;
    auto chunks = chunker.chunk("");
    EXPECT_TRUE(chunks.empty());
}

TEST(Chunker, ShortTextSingleChunk) {
    DocumentChunker chunker({.chunk_size = 100, .chunk_overlap = 10, .min_chunk_len = 5});
    auto chunks = chunker.chunk("Hello, world!");
    ASSERT_EQ(chunks.size(), 1u);
    EXPECT_EQ(chunks[0].text, "Hello, world!");
    EXPECT_EQ(chunks[0].source_index, 0u);
    EXPECT_EQ(chunks[0].chunk_index, 0u);
    EXPECT_EQ(chunks[0].char_offset, 0u);
}

TEST(Chunker, SplitsLongText) {
    DocumentChunker chunker({.chunk_size = 20, .chunk_overlap = 5, .min_chunk_len = 5});
    // Create text longer than chunk_size
    std::string text = "The quick brown fox jumps over the lazy dog near the river bank";
    auto chunks = chunker.chunk(text);
    EXPECT_GT(chunks.size(), 1u);

    // Check monotonically increasing char offsets
    for (std::size_t i = 1; i < chunks.size(); ++i) {
        EXPECT_GT(chunks[i].char_offset, chunks[i - 1].char_offset);
    }

    // Check chunk indices are sequential
    for (uint32_t i = 0; i < chunks.size(); ++i) {
        EXPECT_EQ(chunks[i].chunk_index, i);
    }
}

TEST(Chunker, SourceIndexPropagated) {
    DocumentChunker chunker({.chunk_size = 100, .chunk_overlap = 10, .min_chunk_len = 5});
    auto chunks = chunker.chunk("Some text here.", 7);
    ASSERT_GE(chunks.size(), 1u);
    EXPECT_EQ(chunks[0].source_index, 7u);
}

TEST(Chunker, OverlapCreatesRedundancy) {
    // With overlap, chunks should share some text
    DocumentChunker chunker({.chunk_size = 50, .chunk_overlap = 20, .min_chunk_len = 10});
    // Generate text with known structure
    std::string text(200, 'a');  // 200 chars, no word boundaries
    auto chunks = chunker.chunk(text);

    // With overlap=20 and size=50, step=30, so we expect ~7 chunks
    EXPECT_GT(chunks.size(), 3u);

    // Verify overlap: chunk[i+1].char_offset < chunk[i].char_offset + chunk[i].text.size()
    for (std::size_t i = 0; i + 1 < chunks.size(); ++i) {
        auto end_i = chunks[i].char_offset + chunks[i].text.size();
        EXPECT_LT(chunks[i + 1].char_offset, end_i)
            << "No overlap between chunk " << i << " and " << (i + 1);
    }
}

TEST(Chunker, MinLengthFiltersShortChunks) {
    DocumentChunker chunker({.chunk_size = 50, .chunk_overlap = 0, .min_chunk_len = 20});
    // 52 chars total => first chunk 50, second chunk 2 (below min)
    std::string text(52, 'x');
    auto chunks = chunker.chunk(text);
    // The short tail should still appear (as the last chunk, exception to min_len)
    // But a mid-chunk that's below min_len should be dropped
    EXPECT_GE(chunks.size(), 1u);
}

// ============================================================================
// Format Detection Tests
// ============================================================================

TEST(FormatDetect, PlainText) {
    EXPECT_EQ(detect_format("notes.txt"), InputFormat::PlainText);
    EXPECT_EQ(detect_format("readme.md"), InputFormat::Markdown);
    EXPECT_EQ(detect_format("file"), InputFormat::PlainText);
}

TEST(FormatDetect, CSV) {
    EXPECT_EQ(detect_format("data.csv"), InputFormat::CSV);
    EXPECT_EQ(detect_format("DATA.CSV"), InputFormat::CSV);
    EXPECT_EQ(detect_format("export.tsv"), InputFormat::CSV);
}

TEST(FormatDetect, JSONL) {
    EXPECT_EQ(detect_format("corpus.jsonl"), InputFormat::JSONL);
    EXPECT_EQ(detect_format("stream.ndjson"), InputFormat::JSONL);
}

// ============================================================================
// read_documents Tests
// ============================================================================

TEST(ReadDocs, PlainText) {
    TempFile tf(".txt");
    {
        std::ofstream out(tf.path());
        out << "Hello world.\nThis is a test document.\nThree lines.";
    }
    auto result = read_documents(tf.path(), InputFormat::PlainText);
    ASSERT_TRUE(result.has_value());
    ASSERT_EQ(result->size(), 1u);
    EXPECT_NE(result->at(0).find("Hello world."), std::string::npos);
    EXPECT_NE(result->at(0).find("Three lines."), std::string::npos);
}

TEST(ReadDocs, CSV) {
    TempFile tf(".csv");
    {
        std::ofstream out(tf.path());
        out << "id,text,label\n"
            << "1,\"First document\",pos\n"
            << "2,\"Second document\",neg\n"
            << "3,\"Third with \"\"quotes\"\"\",neutral\n";
    }
    auto result = read_documents(tf.path(), InputFormat::CSV, "text");
    ASSERT_TRUE(result.has_value());
    ASSERT_EQ(result->size(), 3u);
    EXPECT_EQ(result->at(0), "First document");
    EXPECT_EQ(result->at(1), "Second document");
    EXPECT_EQ(result->at(2), "Third with \"quotes\"");
}

TEST(ReadDocs, CSVFallbackToFirstColumn) {
    TempFile tf(".csv");
    {
        std::ofstream out(tf.path());
        out << "content,label\n"
            << "Alpha,A\n"
            << "Beta,B\n";
    }
    // Requesting "text" column which doesn't exist => falls back to first column
    auto result = read_documents(tf.path(), InputFormat::CSV, "text");
    ASSERT_TRUE(result.has_value());
    ASSERT_EQ(result->size(), 2u);
    EXPECT_EQ(result->at(0), "Alpha");
    EXPECT_EQ(result->at(1), "Beta");
}

TEST(ReadDocs, JSONL) {
    TempFile tf(".jsonl");
    {
        std::ofstream out(tf.path());
        out << R"({"text": "First line document", "id": 1})" << "\n"
            << R"({"id": 2, "text": "Second line document"})" << "\n"
            << R"({"text": "Escaped \"quotes\" here", "meta": {}})" << "\n";
    }
    auto result = read_documents(tf.path(), InputFormat::JSONL);
    ASSERT_TRUE(result.has_value());
    ASSERT_EQ(result->size(), 3u);
    EXPECT_EQ(result->at(0), "First line document");
    EXPECT_EQ(result->at(1), "Second line document");
    EXPECT_EQ(result->at(2), "Escaped \"quotes\" here");
}

TEST(ReadDocs, MissingFileReturnsError) {
    auto result = read_documents("/nonexistent/path.txt", InputFormat::PlainText);
    ASSERT_FALSE(result.has_value());
    EXPECT_NE(result.error().find("Cannot open"), std::string::npos);
}

// ============================================================================
// IngestPipeline Tests
// ============================================================================

/// Test fixture that creates a temporary arena for ingestion tests.
class IngestTest : public ::testing::Test {
protected:
    static constexpr uint32_t kDim = 16;
    static constexpr uint64_t kSeed = 12345;

    void SetUp() override {
        ArenaOptions opts;
        opts.path = arena_file_.path();
        opts.size_mb = 8;  // Small arena for tests
        opts.entity_capacity = 1024;
        arena_ = std::make_unique<HyperArena>(opts);
    }

    /// Create an IngestPipeline with a StubEmbeddingProvider.
    IngestPipeline make_pipeline(const IngestConfig& cfg = {}) {
        auto embedder = std::make_unique<StubEmbeddingProvider>(kDim, kSeed);
        return IngestPipeline(*arena_, std::move(embedder), cfg);
    }

    /// Write a text file with some content.
    void write_text_file(const std::filesystem::path& path,
                         const std::string& content) {
        std::ofstream out(path);
        out << content;
    }

    TempFile arena_file_;
    std::unique_ptr<HyperArena> arena_;
};

TEST_F(IngestTest, IngestPlainTextFile) {
    TempFile doc_file(".txt");
    // Write enough text to produce multiple chunks
    std::string text;
    for (int i = 0; i < 20; ++i) {
        text += "This is sentence number " + std::to_string(i) +
                " in our test document. ";
    }
    write_text_file(doc_file.path(), text);

    IngestConfig cfg;
    cfg.chunk.chunk_size = 128;
    cfg.chunk.chunk_overlap = 16;
    cfg.chunk.min_chunk_len = 16;
    cfg.graph_k = 3;

    auto pipeline = make_pipeline(cfg);
    auto result = pipeline.ingest_file(doc_file.path());

    ASSERT_TRUE(result.has_value()) << result.error();
    EXPECT_EQ(result->documents_read, 1u);
    EXPECT_GT(result->chunks_created, 1u);
    EXPECT_EQ(result->entities_stored, result->chunks_created);
    EXPECT_EQ(result->hnsw_nodes, result->entities_stored);
    EXPECT_GT(result->graph_nodes, 0u);
    EXPECT_GT(result->graph_edges, 0u);
    EXPECT_GT(result->elapsed_ms, 0.0);
    EXPECT_EQ(result->embedding_provider, "StubEmbeddingProvider");
}

TEST_F(IngestTest, IngestDocuments) {
    std::vector<std::string> docs = {
        "The mitochondria is the powerhouse of the cell.",
        "Neural networks are inspired by biological brains.",
        "Topological data analysis reveals the shape of data."
    };

    IngestConfig cfg;
    cfg.chunk.chunk_size = 256;  // Large enough to keep each doc as one chunk
    cfg.chunk.min_chunk_len = 10;
    cfg.graph_k = 2;

    auto pipeline = make_pipeline(cfg);
    auto result = pipeline.ingest_documents(docs);

    ASSERT_TRUE(result.has_value()) << result.error();
    EXPECT_EQ(result->documents_read, 3u);
    EXPECT_EQ(result->chunks_created, 3u);
    EXPECT_EQ(result->entities_stored, 3u);
    EXPECT_EQ(result->hnsw_nodes, 3u);
}

TEST_F(IngestTest, GraphBuiltFromHNSW) {
    // Ingest enough nodes to build a meaningful graph
    std::vector<std::string> docs;
    for (int i = 0; i < 15; ++i) {
        docs.push_back("Document " + std::to_string(i) +
                        " with unique content " +
                        std::string(50, static_cast<char>('A' + i % 26)));
    }

    IngestConfig cfg;
    cfg.chunk.chunk_size = 512;
    cfg.chunk.min_chunk_len = 10;
    cfg.build_graph = true;
    cfg.graph_k = 3;

    auto pipeline = make_pipeline(cfg);
    auto result = pipeline.ingest_documents(docs);
    ASSERT_TRUE(result.has_value()) << result.error();

    auto& graph = pipeline.graph();
    EXPECT_EQ(graph.num_nodes(), static_cast<uint32_t>(docs.size()));
    EXPECT_GT(graph.num_edges(), 0u);

    // Every node should have at least 1 edge (connected to nearest neighbor)
    for (uint32_t i = 0; i < graph.num_nodes(); ++i) {
        EXPECT_GT(graph.degree(i), 0u)
            << "Node " << i << " has no edges";
    }
}

TEST_F(IngestTest, HNSWSearchAfterIngest) {
    std::vector<std::string> docs = {
        "Cats are wonderful pets.",
        "Dogs are loyal companions.",
        "Fish swim in the ocean.",
    };

    IngestConfig cfg;
    cfg.chunk.chunk_size = 256;
    cfg.chunk.min_chunk_len = 5;
    cfg.graph_k = 2;

    auto pipeline = make_pipeline(cfg);
    auto result = pipeline.ingest_documents(docs);
    ASSERT_TRUE(result.has_value()) << result.error();
    ASSERT_NE(pipeline.hnsw(), nullptr);

    // Embed a query and search
    StubEmbeddingProvider query_embedder(kDim, kSeed);
    std::vector<float> query_vec(kDim);
    ASSERT_TRUE(query_embedder.embed("Cats are wonderful pets.", query_vec));

    auto search_results = pipeline.hnsw()->search(query_vec.data(), 2);
    EXPECT_LE(search_results.size(), 2u);
    // The first result should be entity 0 (exact match embedding)
    if (!search_results.empty()) {
        EXPECT_EQ(search_results[0].entity_id, EntityId{0});
        EXPECT_NEAR(search_results[0].distance, 0.0f, 1e-4f);
    }
}

TEST_F(IngestTest, VectorAccessorReturnsValidPointers) {
    std::vector<std::string> docs = {"Alpha", "Beta", "Gamma"};

    IngestConfig cfg;
    cfg.chunk.chunk_size = 256;
    cfg.chunk.min_chunk_len = 1;

    auto pipeline = make_pipeline(cfg);
    auto result = pipeline.ingest_documents(docs);
    ASSERT_TRUE(result.has_value()) << result.error();

    auto accessor = pipeline.vector_accessor();
    for (uint32_t i = 0; i < result->entities_stored; ++i) {
        const float* vec = accessor(static_cast<EntityId>(i));
        ASSERT_NE(vec, nullptr) << "Null vector for entity " << i;

        // Verify L2 norm is close to 1 (StubEmbeddingProvider normalizes)
        float norm_sq = 0.0f;
        for (uint32_t d = 0; d < kDim; ++d) {
            norm_sq += vec[d] * vec[d];
        }
        EXPECT_NEAR(std::sqrt(norm_sq), 1.0f, 1e-4f)
            << "Non-unit vector for entity " << i;
    }
}

TEST_F(IngestTest, GraphUsesRealEntityIdsWhenNonContiguous) {
    // Pre-allocate and destroy entities so the ids handed out during ingest
    // are non-contiguous (free-list pop first, then first-free scan).
    std::vector<EntityId> pre;
    for (int i = 0; i < 4; ++i) {
        auto eid = arena_->entities().allocate();
        ASSERT_TRUE(eid.has_value());
        pre.push_back(*eid);
    }
    // Destroy ids 1 and 3; ids 0 and 2 stay alive.
    ASSERT_TRUE(arena_->entities().destroy(pre[1]));
    ASSERT_TRUE(arena_->entities().destroy(pre[3]));

    std::vector<EntityId> alive_before;
    for (EntityId e = 0; e < arena_->entities().capacity(); ++e) {
        if (arena_->entities().is_alive(e)) alive_before.push_back(e);
    }

    // Five chunks; docs 0 and 1 are identical so they must end up connected.
    std::vector<std::string> docs = {
        "Identical twin document for neighbor testing.",
        "Identical twin document for neighbor testing.",
        "Completely unrelated content about quantum flux capacitors.",
        "Another distinct document about marine biology today.",
        "Yet another distinct document about compiler design.",
    };

    IngestConfig cfg;
    cfg.chunk.chunk_size = 256;
    cfg.chunk.min_chunk_len = 5;
    cfg.build_graph = true;
    cfg.graph_k = 3;

    auto pipeline = make_pipeline(cfg);
    auto result = pipeline.ingest_documents(docs);
    ASSERT_TRUE(result.has_value()) << result.error();
    ASSERT_EQ(result->entities_stored, 5u);
    ASSERT_EQ(result->hnsw_nodes, 5u);

    // Entity ids allocated during this ingest run.
    std::vector<EntityId> new_ids;
    for (EntityId e = 0; e < arena_->entities().capacity(); ++e) {
        if (arena_->entities().is_alive(e) &&
            std::find(alive_before.begin(), alive_before.end(), e) ==
                alive_before.end()) {
            new_ids.push_back(e);
        }
    }
    ASSERT_EQ(new_ids.size(), 5u);

    // Every graph node must map to one of the entities allocated during
    // ingest — not to a synthetic chunk index — and the mapping must be a
    // bijection onto those ids.
    auto& graph = pipeline.graph();
    ASSERT_EQ(graph.num_nodes(), 5u);
    std::vector<EntityId> mapped;
    for (uint32_t i = 0; i < graph.num_nodes(); ++i) {
        EntityId eid = graph.node_entity(i);
        EXPECT_NE(std::find(new_ids.begin(), new_ids.end(), eid), new_ids.end())
            << "Graph node " << i << " maps to entity " << eid
            << ", which was not allocated during ingest";
        mapped.push_back(eid);
    }
    for (EntityId id : new_ids) {
        EXPECT_NE(std::find(mapped.begin(), mapped.end(), id), mapped.end())
            << "Entity " << id << " has no graph node";
    }

    // The HNSW index must agree with the graph's entity mapping.
    for (uint32_t i = 0; i < graph.num_nodes(); ++i) {
        EXPECT_EQ(pipeline.hnsw()->node_entity(i), graph.node_entity(i));
    }

    // Identical docs 0 and 1 are nearest neighbors: their nodes must be
    // connected.
    bool connected = false;
    for (const auto& he : graph.neighbors(0)) {
        if (he.target == 1) { connected = true; break; }
    }
    EXPECT_TRUE(connected) << "Identical documents not connected";
}

TEST_F(IngestTest, VectorBaseOffsetPersisted) {
    // Occupy the head of the blob heap so the pipeline's vector block
    // starts at a non-zero base.
    std::string filler(64, 'x');
    ASSERT_TRUE(arena_->blob_append(filler).has_value());
    uint64_t expected_base = arena_->superblock().blob_heap_used;
    ASSERT_GT(expected_base, 0u);

    std::vector<std::string> docs = {"Document one for base offset test."};
    auto pipeline = make_pipeline();
    auto result = pipeline.ingest_documents(docs);
    ASSERT_TRUE(result.has_value()) << result.error();

    // The superblock must record where the vector block starts so that
    // later sessions can find the vectors.
    EXPECT_EQ(arena_->superblock().vector_base_offset, expected_base);
}

TEST_F(IngestTest, MultiBatchIngestPublishesShiftedEntityBase) {
    const std::size_t vec_bytes = kDim * sizeof(float);

    // Batch 1 on a fresh arena: entity ids 0..1, first id 0 -> the
    // published base is the raw block origin (no shift).
    auto p1 = make_pipeline();
    ASSERT_TRUE(p1.ingest_documents({"Batch one doc alpha.",
                                     "Batch one doc beta."})
                    .has_value());
    ASSERT_EQ(arena_->superblock().vector_base_offset, 0u);

    // Batch 2: entity ids 2..3 — strictly ascending and contiguous — so
    // the published base shifts by first_id * vec_bytes and readers using
    // the entity-indexed convention (base + E * vec_bytes) find batch 2's
    // vectors. Earlier batches remain slot-accessor-only (same semantics
    // as `aprn index` re-basing).
    auto p2 = make_pipeline();
    ASSERT_TRUE(p2.ingest_documents({"Batch two doc gamma.",
                                     "Batch two doc delta."})
                    .has_value());
    const uint64_t base2 = arena_->superblock().vector_base_offset;
    ASSERT_GT(base2, 0u);

    for (uint64_t eid : {2u, 3u}) {
        auto raw = arena_->blob_read(base2 + eid * vec_bytes,
                                     static_cast<uint32_t>(vec_bytes));
        ASSERT_FALSE(raw.empty()) << "entity " << eid << " out of bounds";
        const float* acc = p2.vector_accessor()(static_cast<EntityId>(eid));
        ASSERT_NE(acc, nullptr) << "pipeline accessor lost entity " << eid;
        const float* actual = reinterpret_cast<const float*>(raw.data());
        EXPECT_EQ(actual[0], acc[0]);
        EXPECT_EQ(actual[kDim - 1], acc[kDim - 1]);
    }
}

TEST_F(IngestTest, ProgressCallbackFires) {
    std::vector<std::string> docs;
    for (int i = 0; i < 5; ++i) {
        docs.push_back("Document " + std::to_string(i) +
                        std::string(40, ' '));
    }

    IngestConfig cfg;
    cfg.chunk.chunk_size = 256;
    cfg.chunk.min_chunk_len = 5;

    auto pipeline = make_pipeline(cfg);

    uint32_t last_current = 0;
    uint32_t last_total = 0;
    int callback_count = 0;
    pipeline.set_progress_callback(
        [&](uint32_t current, uint32_t total) {
            last_current = current;
            last_total = total;
            ++callback_count;
        });

    auto result = pipeline.ingest_documents(docs);
    ASSERT_TRUE(result.has_value()) << result.error();

    // Progress callback should have fired at least once
    EXPECT_GT(callback_count, 0);
    // Last callback should report completion
    EXPECT_EQ(last_current, last_total);
}

TEST_F(IngestTest, NoGraphBuild) {
    std::vector<std::string> docs = {"Hello", "World"};

    IngestConfig cfg;
    cfg.chunk.chunk_size = 256;
    cfg.chunk.min_chunk_len = 1;
    cfg.build_graph = false;

    auto pipeline = make_pipeline(cfg);
    auto result = pipeline.ingest_documents(docs);
    ASSERT_TRUE(result.has_value()) << result.error();

    EXPECT_EQ(result->graph_nodes, 0u);
    EXPECT_EQ(result->graph_edges, 0u);
}

TEST_F(IngestTest, EmptyDocumentsReturnsError) {
    std::vector<std::string> empty_docs;

    auto pipeline = make_pipeline();
    auto result = pipeline.ingest_documents(empty_docs);
    EXPECT_FALSE(result.has_value());
}

TEST_F(IngestTest, CSVIngestion) {
    TempFile doc_file(".csv");
    {
        std::ofstream out(doc_file.path());
        out << "id,text,label\n"
            << "1,\"Machine learning is transformative\",tech\n"
            << "2,\"Natural language processing advances\",tech\n"
            << "3,\"Graph neural networks for molecules\",bio\n";
    }

    IngestConfig cfg;
    cfg.chunk.chunk_size = 256;
    cfg.chunk.min_chunk_len = 5;
    cfg.graph_k = 2;

    auto pipeline = make_pipeline(cfg);
    auto result = pipeline.ingest_file(doc_file.path());

    ASSERT_TRUE(result.has_value()) << result.error();
    EXPECT_EQ(result->documents_read, 3u);
    EXPECT_EQ(result->chunks_created, 3u);
}

TEST_F(IngestTest, JSONLIngestion) {
    TempFile doc_file(".jsonl");
    {
        std::ofstream out(doc_file.path());
        out << R"({"text": "Sheaf theory unifies local data"})" << "\n"
            << R"({"text": "Persistent homology captures topology"})" << "\n";
    }

    IngestConfig cfg;
    cfg.chunk.chunk_size = 256;
    cfg.chunk.min_chunk_len = 5;
    cfg.graph_k = 2;

    auto pipeline = make_pipeline(cfg);
    auto result = pipeline.ingest_file(doc_file.path());

    ASSERT_TRUE(result.has_value()) << result.error();
    EXPECT_EQ(result->documents_read, 2u);
}

TEST_F(IngestTest, MissingFileReturnsError) {
    auto pipeline = make_pipeline();
    auto result = pipeline.ingest_file("/nonexistent/document.txt");
    EXPECT_FALSE(result.has_value());
}

// ============================================================================
// New File Format Tests (IP-AUDIT-0010)
// ============================================================================

TEST(FormatDetect, MarkdownExtension) {
    EXPECT_EQ(detect_format("docs/readme.md"), InputFormat::Markdown);
    EXPECT_EQ(detect_format("notes.markdown"), InputFormat::Markdown);
}

TEST(FormatDetect, HTMLExtension) {
    EXPECT_EQ(detect_format("page.html"), InputFormat::HTML);
    EXPECT_EQ(detect_format("index.htm"), InputFormat::HTML);
}

TEST(FormatDetect, JSONExtension) {
    EXPECT_EQ(detect_format("data.json"), InputFormat::JSON);
}

TEST(FormatDetect, PDFExtension) {
    EXPECT_EQ(detect_format("paper.pdf"), InputFormat::PDF);
    EXPECT_EQ(detect_format("PAPER.PDF"), InputFormat::PDF);
}

TEST(ReadDocs, Markdown) {
    TempFile tf(".md");
    {
        std::ofstream out(tf.path());
        out << "# Header One\n\n"
            << "This is a **bold** paragraph with *emphasis*.\n\n"
            << "## Sub-header\n\n"
            << "A [link](http://example.com) and `inline code`.\n\n"
            << "```\ncode block\n```\n\n"
            << "> Blockquote text here\n";
    }
    auto result = read_documents(tf.path(), InputFormat::Markdown);
    ASSERT_TRUE(result.has_value());
    ASSERT_EQ(result->size(), 1u);
    // Should contain "Header One", "bold paragraph", etc. but NOT the # or **
    auto& text = result->at(0);
    EXPECT_NE(text.find("Header One"), std::string::npos);
    EXPECT_NE(text.find("bold"), std::string::npos);
    EXPECT_NE(text.find("emphasis"), std::string::npos);
    EXPECT_NE(text.find("link"), std::string::npos);
    EXPECT_NE(text.find("code block"), std::string::npos);
    EXPECT_NE(text.find("Blockquote"), std::string::npos);
    // Should NOT contain markdown markers
    EXPECT_EQ(text.find("##"), std::string::npos);
    EXPECT_EQ(text.find("```"), std::string::npos);
}

TEST(ReadDocs, HTML) {
    TempFile tf(".html");
    {
        std::ofstream out(tf.path());
        out << "<html><head><title>Test</title>"
            << "<style>body { color: red; }</style></head>\n"
            << "<body><h1>Hello World</h1>\n"
            << "<p>This is a &amp; test &lt;paragraph&gt;.</p>\n"
            << "<script>alert('xss');</script>\n"
            << "<p>Second paragraph.</p></body></html>\n";
    }
    auto result = read_documents(tf.path(), InputFormat::HTML);
    ASSERT_TRUE(result.has_value());
    ASSERT_EQ(result->size(), 1u);
    auto& text = result->at(0);
    EXPECT_NE(text.find("Hello World"), std::string::npos);
    EXPECT_NE(text.find("& test <paragraph>"), std::string::npos);
    EXPECT_NE(text.find("Second paragraph"), std::string::npos);
    // Should NOT contain HTML tags or script content
    EXPECT_EQ(text.find("<h1>"), std::string::npos);
    EXPECT_EQ(text.find("alert"), std::string::npos);
    EXPECT_EQ(text.find("color: red"), std::string::npos);
}

TEST(ReadDocs, JSON) {
    TempFile tf(".json");
    {
        std::ofstream out(tf.path());
        out << R"({
            "documents": [
                {"text": "First document here", "id": 1},
                {"text": "Second document here", "id": 2}
            ],
            "description": "A collection of test documents"
        })";
    }
    auto result = read_documents(tf.path(), InputFormat::JSON);
    ASSERT_TRUE(result.has_value());
    // Should extract text fields and description
    EXPECT_GE(result->size(), 2u);  // At least the two text fields
    bool found_first = false, found_second = false;
    for (const auto& doc : *result) {
        if (doc.find("First document") != std::string::npos) found_first = true;
        if (doc.find("Second document") != std::string::npos) found_second = true;
    }
    EXPECT_TRUE(found_first);
    EXPECT_TRUE(found_second);
}

TEST(ReadDocs, JSONNestedAndEscapes) {
    TempFile tf(".json");
    {
        std::ofstream out(tf.path());
        out << R"({
            "meta": {"title": "Top title", "tags": ["alpha", "beta"]},
            "items": [
                {"body": "Line one\nwith a \"quoted\" word and back\\slash"},
                {"nested": {"deep": {"content": "Buried content"}}},
                {"text": 42, "note": "not a string key value"}
            ]
        })";
    }
    auto result = read_documents(tf.path(), InputFormat::JSON);
    ASSERT_TRUE(result.has_value());
    // text-like keys at any depth: title, body, content
    ASSERT_EQ(result->size(), 3u);
    bool found_title = false, found_body = false, found_content = false;
    for (const auto& doc : *result) {
        if (doc == "Top title") found_title = true;
        if (doc == "Line one\nwith a \"quoted\" word and back\\slash") found_body = true;
        if (doc == "Buried content") found_content = true;
    }
    EXPECT_TRUE(found_title);
    EXPECT_TRUE(found_body);
    EXPECT_TRUE(found_content);
}

TEST(ReadDocs, PDF) {
    // Minimal valid one-page PDF with a text content stream (xref offsets
    // verified against poppler pdftotext).
    static const char kMinimalPdf[] = R"PDF(%PDF-1.4
1 0 obj
<< /Type /Catalog /Pages 2 0 R >>
endobj
2 0 obj
<< /Type /Pages /Kids [3 0 R] /Count 1 >>
endobj
3 0 obj
<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >>
endobj
4 0 obj
<< /Length 58 >>
stream
BT /F1 24 Tf 72 720 Td (Apeiron PDF ingestion works) Tj ET
endstream
endobj
5 0 obj
<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>
endobj
xref
0 6
0000000000 65535 f 
0000000009 00000 n 
0000000058 00000 n 
0000000115 00000 n 
0000000241 00000 n 
0000000349 00000 n 
trailer
<< /Size 6 /Root 1 0 R >>
startxref
419
%%EOF
)PDF";

    TempFile tf(".pdf");
    {
        std::ofstream out(tf.path(), std::ios::binary);
        out.write(kMinimalPdf, sizeof(kMinimalPdf) - 1);
    }

    // Skip gracefully when the extraction tooling is absent.
    if (std::system("pdftotext -v > /dev/null 2>&1") != 0) {
        GTEST_SKIP() << "pdftotext (poppler-utils) not available";
    }

    auto result = read_documents(tf.path(), InputFormat::PDF);
    ASSERT_TRUE(result.has_value()) << result.error();
    ASSERT_EQ(result->size(), 1u);
    EXPECT_NE(result->at(0).find("Apeiron PDF ingestion works"),
              std::string::npos);
}

TEST(ReadDocs, PDFInvalidFile) {
    TempFile tf(".pdf");
    {
        std::ofstream out(tf.path());
        out << "this is definitely not a PDF file";
    }

    if (std::system("pdftotext -v > /dev/null 2>&1") != 0) {
        GTEST_SKIP() << "pdftotext (poppler-utils) not available";
    }

    auto result = read_documents(tf.path(), InputFormat::PDF);
    ASSERT_FALSE(result.has_value());
    EXPECT_NE(result.error().find("pdftotext"), std::string::npos);
}

TEST_F(IngestTest, MarkdownIngestion) {
    TempFile doc_file(".md");
    {
        std::ofstream out(doc_file.path());
        out << "# Apeiron Design\n\n"
            << "The engine uses **topological** methods for data discovery.\n\n"
            << "## Architecture\n\n"
            << "Built on memory-mapped arenas with HNSW indexing.\n";
    }

    IngestConfig cfg;
    cfg.chunk.chunk_size = 256;
    cfg.chunk.min_chunk_len = 10;
    cfg.graph_k = 2;

    auto pipeline = make_pipeline(cfg);
    auto result = pipeline.ingest_file(doc_file.path());
    ASSERT_TRUE(result.has_value()) << result.error();
    EXPECT_EQ(result->documents_read, 1u);
    EXPECT_GT(result->chunks_created, 0u);
}

TEST_F(IngestTest, HTMLIngestion) {
    TempFile doc_file(".html");
    {
        std::ofstream out(doc_file.path());
        out << "<html><body>"
            << "<h1>Research Paper</h1>"
            << "<p>Graph neural networks enable learning on irregular domains.</p>"
            << "<p>Applications include molecular property prediction.</p>"
            << "</body></html>";
    }

    IngestConfig cfg;
    cfg.chunk.chunk_size = 256;
    cfg.chunk.min_chunk_len = 10;
    cfg.graph_k = 2;

    auto pipeline = make_pipeline(cfg);
    auto result = pipeline.ingest_file(doc_file.path());
    ASSERT_TRUE(result.has_value()) << result.error();
    EXPECT_EQ(result->documents_read, 1u);
    EXPECT_GT(result->chunks_created, 0u);
}

// ============================================================================
// ExternalEmbeddingProvider Tests (IP-AUDIT-0005)
// ============================================================================

TEST(ExternalEmbed, ConstructionValidation) {
    // Empty command should throw
    EXPECT_THROW(
        ExternalEmbeddingProvider("", 128),
        std::runtime_error);
    // Zero dimension should throw
    EXPECT_THROW(
        ExternalEmbeddingProvider("echo 1.0", 0),
        std::runtime_error);
}

TEST(ExternalEmbed, BasicEchoCommand) {
    // Use a shell command that echoes the right number of floats
    // This tests the subprocess protocol without needing Python
    constexpr uint32_t dim = 4;
    std::string cmd = "echo '0.5 0.5 0.5 0.5'";

    ExternalEmbeddingProvider provider(cmd, dim);
    EXPECT_EQ(provider.dim(), dim);
    EXPECT_EQ(provider.name(), "ExternalEmbeddingProvider");

    std::vector<float> out(dim);
    bool ok = provider.embed("test text", out);
    EXPECT_TRUE(ok);
    EXPECT_NEAR(out[0], 0.5f, 1e-5f);
    EXPECT_NEAR(out[1], 0.5f, 1e-5f);
    EXPECT_NEAR(out[2], 0.5f, 1e-5f);
    EXPECT_NEAR(out[3], 0.5f, 1e-5f);
    EXPECT_EQ(provider.count(), 1u);
}

TEST(ExternalEmbed, InsufficientOutput) {
    // Command outputs fewer floats than expected
    constexpr uint32_t dim = 8;
    std::string cmd = "echo '1.0 2.0'";  // Only 2 floats for dim=8

    ExternalEmbeddingProvider provider(cmd, dim);
    std::vector<float> out(dim);
    bool ok = provider.embed("test", out);
    EXPECT_FALSE(ok);  // Should fail due to insufficient output
}

TEST(ExternalEmbed, FailingCommand) {
    constexpr uint32_t dim = 4;
    std::string cmd = "false";  // Always exits non-zero

    ExternalEmbeddingProvider provider(cmd, dim);
    std::vector<float> out(dim);
    bool ok = provider.embed("test", out);
    EXPECT_FALSE(ok);
}

// ============================================================================
// ExternalEmbeddingProvider server-mode Tests (T1E-05)
// ============================================================================

namespace {

/// Deterministic test double for the length-prefixed server protocol.
/// Output mirrors: values[i] = ((sum(text_bytes) * (i+1) + i) % 8) * 0.125
/// (multiples of 0.125 are exact in float32 and float64, so the C++ side can
/// reproduce them bit-for-bit). Appends one line to the marker file per
/// startup. With --die-after N it crashes (exit 3, message on stderr) when
/// the (N+1)-th request arrives, before responding.
const char* const kServerDoubleScript = R"PY(
import argparse
import struct
import sys

ap = argparse.ArgumentParser()
ap.add_argument("--dim", type=int, required=True)
ap.add_argument("--marker", type=str, required=True)
ap.add_argument("--die-after", type=int, default=-1)
ap.add_argument("--server", action="store_true")  # accepted, ignored
args = ap.parse_args()

with open(args.marker, "a") as f:
    f.write("start\n")

served = 0
rbuf = sys.stdin.buffer
wbuf = sys.stdout.buffer
while True:
    header = rbuf.read(4)
    if header == b"":
        break
    if len(header) != 4:
        sys.exit(1)
    (n,) = struct.unpack("<I", header)
    data = rbuf.read(n)
    if len(data) != n:
        sys.exit(1)
    if args.die_after >= 0 and served >= args.die_after:
        print("simulated server crash", file=sys.stderr)
        sys.stderr.flush()
        sys.exit(3)
    total = sum(data)
    values = [float(((total * (i + 1) + i) % 8)) * 0.125
              for i in range(args.dim)]
    payload = struct.pack("<%df" % len(values), *values)
    wbuf.write(struct.pack("<I", len(payload)))
    wbuf.write(payload)
    wbuf.flush()
    served += 1
)PY";

/// Recompute the double's deterministic output for a chunk of text.
std::vector<float> expected_double_vector(const std::string& text,
                                          uint32_t dim) {
    uint64_t total = 0;
    for (char c : text) total += static_cast<unsigned char>(c);
    std::vector<float> out(dim);
    for (uint32_t i = 0; i < dim; ++i) {
        out[i] = static_cast<float>(
                     (total * (static_cast<uint64_t>(i) + 1) + i) % 8) *
                 0.125f;
    }
    return out;
}

int count_lines(const std::filesystem::path& path) {
    std::ifstream in(path);
    if (!in) return 0;
    int n = 0;
    std::string line;
    while (std::getline(in, line)) ++n;
    return n;
}

} // anonymous namespace

class ExternalServerTest : public ::testing::Test {
protected:
    void SetUp() override {
        if (std::system("python3 --version > /dev/null 2>&1") != 0) {
            GTEST_SKIP() << "python3 not available";
        }
        {
            std::ofstream out(script_.path(), std::ios::trunc);
            out << kServerDoubleScript;
        }
    }

    std::string make_command(uint32_t dim,
                             const std::string& extra = "") const {
        return "python3 " + script_.path().string() +
               " --server --dim " + std::to_string(dim) +
               " --marker " + marker_.path().string() +
               (extra.empty() ? std::string() : " " + extra);
    }

    TempFile script_{".py"};
    TempFile marker_{".txt"};
};

TEST_F(ExternalServerTest, AutoDetectedServerModeStartsProcessExactlyOnce) {
    constexpr uint32_t dim = 16;
    // server_mode is left false; the "--server" token in the command must
    // auto-enable server mode.
    ExternalEmbeddingProvider provider(make_command(dim), dim);
    ASSERT_TRUE(provider.server_mode());

    std::vector<float> out(dim);
    for (int i = 0; i < 5; ++i) {
        std::string text = "chunk number " + std::to_string(i) +
                           " with enough bytes to be meaningful";
        ASSERT_TRUE(provider.embed(text, out)) << provider.last_error();
        auto expected = expected_double_vector(text, dim);
        for (uint32_t d = 0; d < dim; ++d) {
            ASSERT_FLOAT_EQ(out[d], expected[d])
                << "chunk " << i << ", dim " << d;
        }
    }
    EXPECT_EQ(provider.count(), 5u);
    EXPECT_EQ(count_lines(marker_.path()), 1)
        << "server mode must reuse a single subprocess";
}

TEST_F(ExternalServerTest, ExplicitServerModeParameter) {
    constexpr uint32_t dim = 8;
    // No --server token in the command: only the constructor flag opts in.
    std::string cmd = "python3 " + script_.path().string() +
                      " --dim " + std::to_string(dim) +
                      " --marker " + marker_.path().string();
    ExternalEmbeddingProvider provider(cmd, dim, /*server_mode=*/true);
    ASSERT_TRUE(provider.server_mode());

    std::vector<float> out(dim);
    ASSERT_TRUE(provider.embed("explicit mode chunk", out))
        << provider.last_error();
    auto expected = expected_double_vector("explicit mode chunk", dim);
    for (uint32_t d = 0; d < dim; ++d) {
        ASSERT_FLOAT_EQ(out[d], expected[d]) << "dim " << d;
    }
    EXPECT_EQ(count_lines(marker_.path()), 1);
}

TEST_F(ExternalServerTest, MultiLineAndUnicodeSurviveLengthPrefixProtocol) {
    constexpr uint32_t dim = 12;
    ExternalEmbeddingProvider provider(make_command(dim), dim);

    const std::string text =
        "line one\nline two\r\n\tünïcödé — emoji 🚀\ttabbed \"quotes\"";
    std::vector<float> out(dim);
    ASSERT_TRUE(provider.embed(text, out)) << provider.last_error();
    auto expected = expected_double_vector(text, dim);
    for (uint32_t d = 0; d < dim; ++d) {
        ASSERT_FLOAT_EQ(out[d], expected[d]) << "dim " << d;
    }

    // Empty text is legal (zero-length payload).
    std::vector<float> out2(dim);
    ASSERT_TRUE(provider.embed("", out2)) << provider.last_error();
    auto expected2 = expected_double_vector("", dim);
    for (uint32_t d = 0; d < dim; ++d) {
        ASSERT_FLOAT_EQ(out2[d], expected2[d]) << "dim " << d;
    }

    // The process is still the same one.
    EXPECT_EQ(count_lines(marker_.path()), 1);
}

TEST_F(ExternalServerTest, RestartsOnceThenSurfacesErrorWithStderr) {
    constexpr uint32_t dim = 8;
    ExternalEmbeddingProvider provider(make_command(dim, "--die-after 2"), dim);

    std::vector<float> out(dim);
    // Calls 1-2 are served; call 3 kills the server, triggering the single
    // allowed restart; call 3 is retried on the fresh server (served), call 4
    // is served; call 5 hits the crash again -> no more restarts -> hard
    // error carrying the server's stderr.
    for (int i = 0; i < 4; ++i) {
        ASSERT_TRUE(provider.embed("payload " + std::to_string(i), out))
            << "call " << i << ": " << provider.last_error();
    }
    EXPECT_FALSE(provider.embed("final payload", out));
    EXPECT_NE(provider.last_error().find("simulated server crash"),
              std::string::npos)
        << "stderr of the dead server must be surfaced";
    EXPECT_NE(provider.last_error().find("died again"), std::string::npos);
    EXPECT_EQ(provider.count(), 4u);
    EXPECT_EQ(count_lines(marker_.path()), 2)
        << "exactly one automatic restart";
}

// ============================================================================
// Parallel-ingest determinism (T2-04)
// ============================================================================
//
// threads > 1 parallelizes chunking, embedding and the graph-building
// searches with per-thread buffers and one serialized merge, so the arena
// bytes and the IngestResult must match a sequential run exactly.

namespace {

/// Zero the run-varying superblock bytes — creation_timestamp (offset 8),
/// sb_checksum (offset 200) and arena_id (offset 232) — in the primary page and in the backup
/// page, so two separately created arenas of identical content compare
/// equal. The backup page offset is the uint64 little-endian value at
/// offset 208.
void normalize_superblock_variability(const std::filesystem::path& p) {
    std::fstream f(p, std::ios::in | std::ios::out | std::ios::binary);
    ASSERT_TRUE(f.is_open());
    constexpr std::size_t kZeroed = 8;
    static constexpr char zeros[kZeroed] = {};

    auto zero_at = [&](std::size_t off) {
        f.seekp(static_cast<std::streamoff>(off));
        f.write(zeros, kZeroed);
    };

    zero_at(8);    // creation_timestamp (wall clock at creation)
    zero_at(200);  // sb_checksum (covers the timestamp)
    zero_at(232);  // arena_id (random per arena, spec ID-04) ...
    zero_at(240);  // ... 16 bytes

    unsigned char raw[8];
    f.seekg(208);
    f.read(reinterpret_cast<char*>(raw), sizeof(raw));
    ASSERT_EQ(f.gcount(), static_cast<std::streamsize>(sizeof(raw)));
    uint64_t backup_off = 0;
    for (unsigned i = 0; i < sizeof(raw); ++i) {
        backup_off |= static_cast<uint64_t>(raw[i]) << (8 * i);
    }
    ASSERT_GT(backup_off, 0u);
    zero_at(static_cast<std::size_t>(backup_off) + 8);
    zero_at(static_cast<std::size_t>(backup_off) + 200);
    zero_at(static_cast<std::size_t>(backup_off) + 232);
    zero_at(static_cast<std::size_t>(backup_off) + 240);
}

}  // namespace

TEST_F(IngestTest, ParallelThreadsProduceByteIdenticalArena) {
    // A corpus with several chunks per document.
    std::vector<std::string> docs;
    for (int d = 0; d < 12; ++d) {
        std::string text;
        for (int i = 0; i < 20; ++i) {
            text += "Document " + std::to_string(d) + " sentence " +
                    std::to_string(i) + " with measured content. ";
        }
        docs.push_back(text);
    }

    IngestConfig base_cfg;
    base_cfg.chunk.chunk_size = 128;
    base_cfg.chunk.chunk_overlap = 16;
    base_cfg.chunk.min_chunk_len = 16;
    base_cfg.graph_k = 5;
    base_cfg.hnsw.seed = 42;  // Reproducible HNSW layer assignment

    TempFile seq_file(".aprn");
    TempFile par_file(".aprn");

    IngestResult seq_result;
    IngestResult par_result;
    {
        ArenaOptions opts;
        opts.path = seq_file.path();
        opts.size_mb = 8;
        opts.entity_capacity = 1024;
        HyperArena arena(opts);
        IngestConfig cfg = base_cfg;
        cfg.threads = 1;
        IngestPipeline pipeline(
            arena, std::make_unique<StubEmbeddingProvider>(kDim, kSeed), cfg);
        auto r = pipeline.ingest_documents(docs);
        ASSERT_TRUE(r.has_value()) << r.error();
        seq_result = *r;
        arena.flush(false);
    }
    {
        ArenaOptions opts;
        opts.path = par_file.path();
        opts.size_mb = 8;
        opts.entity_capacity = 1024;
        HyperArena arena(opts);
        IngestConfig cfg = base_cfg;
        cfg.threads = 4;
        IngestPipeline pipeline(
            arena, std::make_unique<StubEmbeddingProvider>(kDim, kSeed), cfg);
        auto r = pipeline.ingest_documents(docs);
        ASSERT_TRUE(r.has_value()) << r.error();
        par_result = *r;
        arena.flush(false);
    }

    // IngestResult: every field except wall-clock elapsed must match.
    EXPECT_EQ(par_result.documents_read, seq_result.documents_read);
    EXPECT_EQ(par_result.chunks_created, seq_result.chunks_created);
    EXPECT_EQ(par_result.entities_stored, seq_result.entities_stored);
    EXPECT_EQ(par_result.hnsw_nodes, seq_result.hnsw_nodes);
    EXPECT_EQ(par_result.graph_nodes, seq_result.graph_nodes);
    EXPECT_EQ(par_result.graph_edges, seq_result.graph_edges);
    EXPECT_EQ(par_result.structured_vectors, seq_result.structured_vectors);
    EXPECT_EQ(par_result.metadata_refs, seq_result.metadata_refs);
    EXPECT_EQ(par_result.embedding_provider, seq_result.embedding_provider);

    // Arena bytes: identical after normalizing the run-varying
    // superblock fields (creation timestamp + its checksum).
    normalize_superblock_variability(seq_file.path());
    normalize_superblock_variability(par_file.path());
    ASSERT_EQ(std::filesystem::file_size(seq_file.path()),
              std::filesystem::file_size(par_file.path()));
    {
        std::ifstream a(seq_file.path(), std::ios::binary);
        std::ifstream b(par_file.path(), std::ios::binary);
        ASSERT_TRUE(a.good());
        ASSERT_TRUE(b.good());
        std::vector<char> buf_a(4096), buf_b(4096);
        for (;;) {
            a.read(buf_a.data(), static_cast<std::streamsize>(buf_a.size()));
            b.read(buf_b.data(), static_cast<std::streamsize>(buf_b.size()));
            const std::streamsize na = a.gcount();
            ASSERT_EQ(na, b.gcount());
            if (na == 0) break;
            EXPECT_EQ(0, std::memcmp(buf_a.data(), buf_b.data(),
                                    static_cast<std::size_t>(na)))
                << "arena files diverge";
        }
    }
}

// ============================================================================
// ARC-03 stop checks
// ============================================================================

namespace {

/// Wraps the stub and requests a stop after `after` embeddings.
class StoppingEmbedder final : public EmbeddingProvider {
public:
    StoppingEmbedder(uint32_t dim, std::stop_source& src, uint32_t after)
        : stub_(dim), src_(src), after_(after) {}
    bool embed(std::string_view text, std::span<float> out) override {
        if (++calls_ >= after_) src_.request_stop();
        return stub_.embed(text, out);
    }
    [[nodiscard]] uint32_t dim() const noexcept override { return stub_.dim(); }
    [[nodiscard]] std::string_view name() const noexcept override { return "stopping"; }
    uint32_t calls_ = 0;
private:
    StubEmbeddingProvider stub_;
    std::stop_source& src_;
    uint32_t after_;
};

struct SbFields {
    uint64_t blob_used, entities, text_count, text_table, vector_base;
    bool operator==(const SbFields&) const = default;
};
SbFields fields(HyperArena& a) {
    const auto& sb = a.superblock();
    return {sb.blob_heap_used, sb.entity_count, sb.text_offset_count,
            sb.text_offset_table, sb.vector_base_offset};
}

std::vector<std::string> stop_docs() {
    std::vector<std::string> docs;
    for (int i = 0; i < 12; ++i) {
        docs.push_back("document number " + std::to_string(i) +
                       " about stopping an ingest run cleanly");
    }
    return docs;
}

std::unique_ptr<HyperArena> small_arena(const TempFile& f) {
    ArenaOptions opts;
    opts.path = f.path();
    opts.size_mb = 8;
    opts.entity_capacity = 1024;
    return std::make_unique<HyperArena>(opts);
}

}  // namespace

TEST(IngestStop, StopBeforeTheRunLeavesTheArenaUnchanged)
{
    TempFile f(".aprn");
    auto arena = small_arena(f);
    const SbFields before = fields(*arena);
    std::stop_source src;
    src.request_stop();
    IngestConfig cfg;
    cfg.hnsw.dim = 16;
    cfg.control.stop = src.get_token();
    IngestPipeline pipeline(*arena, std::make_unique<StubEmbeddingProvider>(16), cfg);
    auto r = pipeline.ingest_documents(stop_docs());
    ASSERT_FALSE(r.has_value());
    EXPECT_EQ(r.error().rfind("ingest stopped (cancelled) after chunking", 0), 0u) << r.error();
    EXPECT_EQ(fields(*arena), before);
}

TEST(IngestStop, StopWhileEmbeddingRewindsTheVectorBlobs)
{
    TempFile f(".aprn");
    auto arena = small_arena(f);
    const SbFields before = fields(*arena);
    std::stop_source src;
    IngestConfig cfg;
    cfg.hnsw.dim = 16;
    cfg.control.stop = src.get_token();
    auto emb = std::make_unique<StoppingEmbedder>(16, src, 5);
    auto* raw = emb.get();
    IngestPipeline pipeline(*arena, std::move(emb), cfg);
    auto r = pipeline.ingest_documents(stop_docs());
    ASSERT_FALSE(r.has_value());
    EXPECT_NE(r.error().find("while embedding"), std::string::npos) << r.error();
    EXPECT_NE(r.error().find("the arena is unchanged"), std::string::npos);
    EXPECT_EQ(raw->calls_, 5u);  // the next embedding never started
    EXPECT_EQ(fields(*arena), before);  // blob heap rewound, nothing published
}

TEST(IngestStop, PassedDeadlineIsReportedAsDeadline)
{
    TempFile f(".aprn");
    auto arena = small_arena(f);
    IngestConfig cfg;
    cfg.hnsw.dim = 16;
    cfg.control.deadline = OpControl::Clock::now() - std::chrono::milliseconds(1);
    IngestPipeline pipeline(*arena, std::make_unique<StubEmbeddingProvider>(16), cfg);
    auto r = pipeline.ingest_documents(stop_docs());
    ASSERT_FALSE(r.has_value());
    EXPECT_EQ(r.error().rfind("ingest stopped (deadline)", 0), 0u) << r.error();
}

TEST(IngestStop, IndexBuildStopsOnlyForADisposableOutput)
{
    // The stop arrives during entity allocation (after publication): by
    // default the run completes; with stop_in_index_build it stops at the
    // first HNSW batch boundary.
    for (const bool disposable : {false, true}) {
        TempFile f(".aprn");
        auto arena = small_arena(f);
        std::stop_source src;
        IngestConfig cfg;
        cfg.hnsw.dim = 16;
        cfg.control.stop = src.get_token();
        cfg.stop_in_index_build = disposable;
        IngestPipeline pipeline(*arena, std::make_unique<StubEmbeddingProvider>(16), cfg);
        pipeline.set_progress_callback([&src](uint32_t, uint32_t) { src.request_stop(); });
        auto r = pipeline.ingest_documents(stop_docs());
        if (disposable) {
            ASSERT_FALSE(r.has_value());
            EXPECT_NE(r.error().find("during the index build after 0 of 12 inserts"),
                      std::string::npos) << r.error();
        } else {
            ASSERT_TRUE(r.has_value()) << r.error();
            EXPECT_EQ(r->hnsw_nodes, 12u);
        }
    }
}

// ---- A failed embedding rewinds like a stop (review 7fea3c6 finding 01) -----

namespace {

/// Wraps the stub and fails from the `at`-th embedding on.
class FailingEmbedder final : public EmbeddingProvider {
public:
    FailingEmbedder(uint32_t dim, uint32_t at, bool concurrent)
        : stub_(dim), at_(at), concurrent_(concurrent) {}
    bool embed(std::string_view text, std::span<float> out) override {
        if (calls_.fetch_add(1) + 1 >= at_) return false;
        return stub_.embed(text, out);
    }
    [[nodiscard]] uint32_t dim() const noexcept override { return stub_.dim(); }
    [[nodiscard]] std::string_view name() const noexcept override { return "failing"; }
    [[nodiscard]] bool concurrent_embed_safe() const noexcept override { return concurrent_; }
private:
    StubEmbeddingProvider stub_;
    std::atomic<uint32_t> calls_{0};
    uint32_t at_;
    bool concurrent_;
};

}  // namespace

TEST(IngestStop, AFailedEmbeddingLeavesTheArenaUnchanged)
{
    for (const bool parallel : {false, true}) {
        TempFile f(".aprn");
        auto arena = small_arena(f);
        // A first run so the failure is an append to a populated arena.
        {
            IngestConfig cfg;
            cfg.hnsw.dim = 16;
            cfg.embed_model = "same-model";  // one declared model for both runs
            IngestPipeline first(*arena, std::make_unique<StubEmbeddingProvider>(16), cfg);
            ASSERT_TRUE(first.ingest_documents(stop_docs()).has_value());
        }
        const SbFields before = fields(*arena);
        IngestConfig cfg;
        cfg.hnsw.dim = 16;
        cfg.embed_model = "same-model";
        cfg.threads = parallel ? 4 : 1;
        IngestPipeline pipeline(*arena, std::make_unique<FailingEmbedder>(16, 5, parallel), cfg);
        auto r = pipeline.ingest_documents(stop_docs());
        ASSERT_FALSE(r.has_value()) << (parallel ? "parallel" : "sequential");
        EXPECT_NE(r.error().find("Embedding failed at chunk"), std::string::npos) << r.error();
        EXPECT_NE(r.error().find("the arena is unchanged"), std::string::npos) << r.error();
        EXPECT_EQ(fields(*arena), before) << (parallel ? "parallel" : "sequential");
        std::filesystem::remove(systems::lineage_path(f.path()));
    }
}

// ---- An index that cannot hold the run is refused before any write ----------

TEST(IngestStop, IndexShortfallIsRefusedBeforeAnyWrite)
{
    TempFile f(".aprn");
    ArenaOptions opts;
    opts.path = f.path();
    opts.size_mb = 2;             // a small graph region ...
    opts.entity_capacity = 8192;  // ... under a large entity table
    HyperArena arena(opts);
    IngestConfig cfg;
    cfg.hnsw.dim = 4;
    cfg.hnsw.M = 64;              // 528-byte node entries
    cfg.chunk.min_chunk_len = 1;
    const uint64_t room = HNSWIndex::node_room(arena, cfg.hnsw);
    ASSERT_GT(room, 50u);
    ASSERT_LT(room, 4000u);
    std::vector<std::string> many;
    for (uint64_t i = 0; i < room + 10; ++i) many.push_back("note " + std::to_string(i));

    const SbFields before = fields(arena);
    IngestPipeline pipeline(arena, std::make_unique<StubEmbeddingProvider>(4), cfg);
    auto r = pipeline.ingest_documents(many);
    ASSERT_FALSE(r.has_value());
    EXPECT_NE(r.error().find("HNSW index full"), std::string::npos) << r.error();
    EXPECT_NE(r.error().find("nothing was written"), std::string::npos) << r.error();
    EXPECT_EQ(fields(arena), before);

    // A run that fits indexes every passage.
    many.resize(40);
    IngestPipeline fits(arena, std::make_unique<StubEmbeddingProvider>(4), cfg);
    auto ok = fits.ingest_documents(many);
    ASSERT_TRUE(ok.has_value()) << ok.error();
    EXPECT_EQ(ok->hnsw_nodes, ok->entities_stored);
    // The index now exists: its own free entries are the room.
    EXPECT_EQ(HNSWIndex::node_room(arena, cfg.hnsw), room - 40);
    std::filesystem::remove(systems::lineage_path(f.path()));
}

// Shell-mode encoders in two processes (here: two providers on two threads,
// each starting its own count at 0) once shared /tmp/aprn_embed_<count>.txt:
// one run removed or overwrote the other's input between write and read.
TEST(ExternalEmbeddingOneShot, ConcurrentProvidersNeverShareAnInputFile) {
    constexpr uint32_t dim = 4;
    const auto run = [](std::string text, std::atomic<int>& wrong) {
        // The command sleeps before reading, so a shared file would be
        // replaced by the other thread in the meantime.
        systems::ExternalEmbeddingProvider enc("sleep 0.02; cat", dim);
        std::vector<float> v(dim);
        for (int i = 0; i < 15; ++i) {
            if (!enc.embed(text, v)) {
                ++wrong;
                continue;
            }
            std::ostringstream got;
            got << v[0] << " " << v[1] << " " << v[2] << " " << v[3];
            if (got.str() != text) ++wrong;
        }
    };
    std::atomic<int> wrong_a{0}, wrong_b{0};
    std::thread a(run, std::string("1 2 3 4"), std::ref(wrong_a));
    std::thread b(run, std::string("5 6 7 8"), std::ref(wrong_b));
    a.join();
    b.join();
    EXPECT_EQ(wrong_a.load(), 0);
    EXPECT_EQ(wrong_b.load(), 0);
}
