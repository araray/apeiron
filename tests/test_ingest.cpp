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
#include "apeiron/core/HyperArena.hpp"
#include "apeiron/core/Types.hpp"
#include "test_helpers.hpp"

#include <gtest/gtest.h>

#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <numeric>
#include <string>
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
    EXPECT_EQ(detect_format("readme.md"), InputFormat::PlainText);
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
