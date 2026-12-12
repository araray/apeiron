// include/apeiron/systems/Ingest.hpp
// ============================================================================
// Apeiron — Ingestion Pipeline (Phase 5)
// ============================================================================
//
// Provides the data pipeline to load real-world documents into the
// HyperArena. The pipeline:
//   1. Reads documents from files (text, CSV, JSONL).
//   2. Chunks text into entity-sized pieces.
//   3. Embeds each chunk via an EmbeddingProvider.
//   4. Stores text in the blob heap (TextRef) and vectors in HNSW.
//   5. Builds the Graph from HNSW layer-0 edges.
//
// Design:
//   - EmbeddingProvider is an abstract interface for pluggable embedding.
//   - StubEmbeddingProvider generates deterministic random vectors (testing).
//   - FileEmbeddingProvider reads pre-computed vectors from a binary file.
//   - DocumentChunker splits text into overlapping chunks.
//   - IngestPipeline orchestrates the full ingestion flow.
//
// Thread safety: NOT thread-safe. Single-threaded ingestion.
//
// ============================================================================

#pragma once

#include "apeiron/core/Graph.hpp"
#include "apeiron/core/HNSWIndex.hpp"
#include "apeiron/core/HyperArena.hpp"
#include "apeiron/core/Types.hpp"

#include <cstddef>
#include <cstdint>
#include <expected>
#include <filesystem>
#include <functional>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace apeiron::systems {

// ---- Embedding Provider Interface -------------------------------------------

/// Abstract interface for embedding text into dense vectors.
///
/// Implementations may use random vectors (stub), pre-computed files,
/// local models, or external APIs.
class EmbeddingProvider {
public:
    virtual ~EmbeddingProvider() = default;

    /// Embed a single text chunk into a dense vector.
    ///
    /// @param text  The input text to embed.
    /// @param out   Output buffer of at least `dim()` floats.
    /// @returns     true on success, false on failure.
    [[nodiscard]] virtual bool embed(std::string_view text,
                                     std::span<float> out) = 0;

    /// The embedding dimension produced by this provider.
    [[nodiscard]] virtual uint32_t dim() const noexcept = 0;

    /// Human-readable name of this provider.
    [[nodiscard]] virtual std::string_view name() const noexcept = 0;
};

// ---- Stub Embedding Provider ------------------------------------------------

/// Generates deterministic pseudo-random unit vectors from text.
/// Used for testing and development when no real model is available.
///
/// The vectors are seeded from a hash of the input text, so the same
/// text always produces the same vector. Vectors are L2-normalized.
class StubEmbeddingProvider final : public EmbeddingProvider {
public:
    /// @param dim  Embedding dimension to produce.
    /// @param seed Base seed for the RNG (combined with text hash).
    explicit StubEmbeddingProvider(uint32_t dim, uint64_t seed = 42);

    [[nodiscard]] bool embed(std::string_view text,
                             std::span<float> out) override;
    [[nodiscard]] uint32_t dim() const noexcept override { return dim_; }
    [[nodiscard]] std::string_view name() const noexcept override {
        return "StubEmbeddingProvider";
    }

private:
    uint32_t dim_;
    uint64_t seed_;
};

// ---- File Embedding Provider ------------------------------------------------

/// Reads pre-computed embeddings from a binary file.
///
/// File format (little-endian):
///   uint32_t count    — number of vectors
///   uint32_t dim      — embedding dimension
///   float[count*dim]  — vector data (row-major)
///
/// Vectors are served sequentially: the first embed() call returns
/// vector 0, the second returns vector 1, etc.
class FileEmbeddingProvider final : public EmbeddingProvider {
public:
    /// Load pre-computed embeddings from a binary file.
    /// @throws std::runtime_error on file read errors.
    explicit FileEmbeddingProvider(const std::filesystem::path& path);

    [[nodiscard]] bool embed(std::string_view text,
                             std::span<float> out) override;
    [[nodiscard]] uint32_t dim() const noexcept override { return dim_; }
    [[nodiscard]] std::string_view name() const noexcept override {
        return "FileEmbeddingProvider";
    }

    /// Number of vectors available.
    [[nodiscard]] uint32_t count() const noexcept { return count_; }

    /// Current position (next vector index to serve).
    [[nodiscard]] uint32_t position() const noexcept { return pos_; }

private:
    std::vector<float> data_;
    uint32_t count_ = 0;
    uint32_t dim_   = 0;
    uint32_t pos_   = 0;
};

// ---- External Embedding Provider -------------------------------------------

/// Calls an external subprocess to produce real embedding vectors.
///
/// Two protocols are supported:
///
/// ONE-SHOT MODE (default; one subprocess per embed() call):
///   - Apeiron writes the text chunk as a single line to the process's stdin
///     (newlines/CRs in the text are replaced with spaces).
///   - The process writes `dim` space-separated decimal floats to stdout.
///   - The process exits with code 0 on success; a non-zero exit or a
///     partial/insufficient float list is a failure.
///   Example:
///     aprn ingest docs.txt --embed-cmd "python3 scripts/embed.py --dim 384"
///
/// SERVER MODE (one long-lived subprocess for the whole run; selected by
/// passing `server_mode = true` OR by the command string containing the
/// token `--server`, so `--embed-cmd "... --server"` gets it for free):
///   Length-prefixed binary protocol, binary-safe (chunk text may contain
///   arbitrary bytes, including newlines and NULs). All integers are
///   unsigned 32-bit little-endian.
///     Request  (Apeiron -> server stdin):
///       u32 byte-length N, followed by N bytes of raw UTF-8 text.
///     Response (server stdout -> Apeiron):
///       u32 byte-length M, followed by M bytes holding M/4 little-endian
///       float32 values; M MUST equal `dim * 4` exactly.
///   The server keeps running across embed() calls and reads text from its
///   stdin; EOF on stdin means "shut down cleanly". The subprocess is
///   spawned lazily on the first embed() and is stopped by the destructor
///   (stdin closed, then a bounded wait, then SIGKILL if still alive). If the
///   server dies mid-run it is restarted exactly once and the failed embed()
///   retried; a second failure surfaces as a failed embed() with details
///   (including the server's captured stderr) in last_error(). The server's
///   stderr is captured into a buffer and NEVER mixed into the response
///   stream. A reference implementation of the server protocol is provided
///   in scripts/embed.py (`--server`).
class ExternalEmbeddingProvider final : public EmbeddingProvider {
public:
    /// @param command      Shell command to invoke (must accept text on
    ///                     stdin, produce floats on stdout).
    /// @param dim          Expected embedding dimension.
    /// @param server_mode  Keep the subprocess alive across embed() calls
    ///                     (length-prefixed protocol). Also enabled
    ///                     automatically when `command` contains "--server".
    /// @throws std::runtime_error on empty command or zero dimension.
    explicit ExternalEmbeddingProvider(std::string command, uint32_t dim,
                                       bool server_mode = false);

    ~ExternalEmbeddingProvider() override;

    ExternalEmbeddingProvider(const ExternalEmbeddingProvider&) = delete;
    ExternalEmbeddingProvider& operator=(const ExternalEmbeddingProvider&) = delete;

    [[nodiscard]] bool embed(std::string_view text,
                             std::span<float> out) override;
    [[nodiscard]] uint32_t dim() const noexcept override { return dim_; }
    [[nodiscard]] std::string_view name() const noexcept override {
        return "ExternalEmbeddingProvider";
    }

    /// Number of successful embeddings produced so far.
    [[nodiscard]] uint32_t count() const noexcept { return count_; }

    /// True when server mode is active (explicit or auto-detected).
    [[nodiscard]] bool server_mode() const noexcept { return server_mode_; }

    /// Diagnostic message describing the most recent failure (empty when the
    /// last operation succeeded). In server mode includes the server's
    /// captured stderr output. One-shot mode failures carry only the static
    /// reason.
    [[nodiscard]] const std::string& last_error() const noexcept {
        return last_error_;
    }

private:
    /// One-shot popen path (legacy behavior, unchanged).
    bool embed_oneshot(std::string_view text, std::span<float> out);

    /// Server-mode exchange: one request/response round trip on the live
    /// subprocess. Returns false on EOF, write/read error, or protocol
    /// violation (the subprocess is then considered dead and will be reaped).
    bool server_exchange(std::string_view text, std::span<float> out);

    /// Spawn the server subprocess if it is not running.
    bool start_server(std::string& err);

    /// Close the server's stdin, wait up to ~2s for it to exit, then SIGKILL
    /// and reap it. Closes all pipe descriptors.
    void stop_server();

    /// Kill and reap the server subprocess immediately (mid-run failure path).
    void reap_server();

    /// Drain whatever the server has written to stderr into server_stderr_
    /// (non-blocking; bounded buffer).
    void drain_server_stderr();

    /// Compose last_error_ from a failure phase and the captured stderr.
    void record_server_error(const char* phase);

    std::string command_;
    uint32_t dim_;
    uint32_t count_ = 0;
    bool server_mode_ = false;
    std::string last_error_;

    // Server-mode process state (POSIX). All descriptors/pid are -1 when the
    // server is not running.
    int server_pid_   = -1;
    int server_in_fd_ = -1;   ///< Parent -> server stdin (request bytes).
    int server_out_fd_ = -1;  ///< Server stdout -> parent (response bytes).
    int server_err_fd_ = -1;  ///< Server stderr -> parent (diagnostics).
    std::string server_stderr_;  ///< Bounded capture of server stderr.
    bool restarted_ = false;    ///< One automatic restart is allowed.
};

// ---- Document Chunker -------------------------------------------------------

/// Configuration for text chunking.
struct ChunkConfig {
    uint32_t chunk_size    = 512;   ///< Target chunk size in characters
    uint32_t chunk_overlap = 64;    ///< Overlap between consecutive chunks
    uint32_t min_chunk_len = 32;    ///< Minimum chunk length (discard shorter)
};

/// A single chunk of text with source metadata.
struct TextChunk {
    std::string text;                ///< The chunk content
    uint32_t    source_index = 0;    ///< Index of the source document
    uint32_t    chunk_index  = 0;    ///< Index within the source document
    uint64_t    char_offset  = 0;    ///< Character offset in the source
};

/// Splits text documents into overlapping chunks.
class DocumentChunker {
public:
    explicit DocumentChunker(const ChunkConfig& config = {});

    /// Chunk a single text document.
    /// @param text          The full document text.
    /// @param source_index  Index of this document in the corpus.
    /// @returns             Vector of text chunks.
    [[nodiscard]] std::vector<TextChunk> chunk(
        std::string_view text, uint32_t source_index = 0) const;

private:
    ChunkConfig config_;
};

// ---- Input File Format Detection --------------------------------------------

/// Supported input file formats.
enum class InputFormat : uint8_t {
    PlainText,   ///< Raw text file (one document)
    CSV,         ///< CSV with a text column
    JSONL,       ///< JSON Lines (one JSON object per line, "text" field)
    Markdown,    ///< Markdown file (formatting stripped to plain text)
    HTML,        ///< HTML file (tags stripped, text content extracted)
    JSON,        ///< JSON file (text fields extracted from nested structure)
    PDF,         ///< PDF file (text extracted via pdftotext, poppler-utils)
};

/// Detect input file format from extension.
[[nodiscard]] InputFormat detect_format(const std::filesystem::path& path);

/// Read documents from a file. Returns a vector of document strings.
/// For PlainText: returns a single document (the file content).
/// For CSV: returns one document per row (using the first text column).
/// For JSONL: returns one document per line (the "text" field).
/// For PDF: runs `pdftotext -layout` (poppler-utils) and returns one
/// document; fails with an error if the tool is unavailable.
///
/// @param path     File path.
/// @param format   File format.
/// @param text_col CSV column name containing text (default: "text").
/// @returns        Vector of document strings.
[[nodiscard]] std::expected<std::vector<std::string>, std::string>
read_documents(const std::filesystem::path& path,
               InputFormat format,
               const std::string& text_col = "text");

// ---- Ingestion Pipeline -----------------------------------------------------

/// Configuration for the ingestion pipeline.
struct IngestConfig {
    ChunkConfig chunk = {};                     ///< Chunking parameters
    core::HNSWConfig hnsw = {};                 ///< HNSW index parameters
    bool build_graph = true;                    ///< Build Graph from HNSW edges
    uint32_t graph_k = 10;                      ///< k for building kNN graph
};

/// Result of an ingestion run.
struct IngestResult {
    uint32_t documents_read   = 0;   ///< Number of source documents
    uint32_t chunks_created   = 0;   ///< Number of text chunks
    uint32_t entities_stored  = 0;   ///< Number of entities in arena
    uint32_t hnsw_nodes       = 0;   ///< Number of HNSW index nodes
    uint32_t graph_nodes      = 0;   ///< Number of graph nodes
    std::size_t graph_edges   = 0;   ///< Number of graph edges (undirected)
    double   elapsed_ms       = 0.0; ///< Wall-clock time in milliseconds
    std::string embedding_provider;  ///< Name of the embedding provider used
};

/// Orchestrates the full document ingestion pipeline.
///
/// Usage:
/// @code
///   HyperArena arena(opts);
///   auto embedder = std::make_unique<StubEmbeddingProvider>(dim);
///   IngestPipeline pipeline(arena, std::move(embedder));
///   auto result = pipeline.ingest_file("docs.txt");
///   auto& graph = pipeline.graph();  // Use the built graph
/// @endcode
class IngestPipeline {
public:
    /// Construct a pipeline attached to an arena with an embedding provider.
    ///
    /// @param arena    The arena to store data in.
    /// @param embedder The embedding provider (pipeline takes ownership).
    /// @param config   Pipeline configuration.
    IngestPipeline(core::HyperArena& arena,
                   std::unique_ptr<EmbeddingProvider> embedder,
                   const IngestConfig& config = {});

    /// Ingest documents from a file.
    ///
    /// @param path  Path to the input file.
    /// @returns     Ingestion result, or error string.
    [[nodiscard]] std::expected<IngestResult, std::string>
    ingest_file(const std::filesystem::path& path);

    /// Ingest pre-chunked text documents.
    ///
    /// @param documents  Vector of document strings.
    /// @returns          Ingestion result, or error string.
    [[nodiscard]] std::expected<IngestResult, std::string>
    ingest_documents(const std::vector<std::string>& documents);

    /// Access the built Graph (valid after ingestion with build_graph=true).
    [[nodiscard]] core::Graph& graph() noexcept { return graph_; }
    [[nodiscard]] const core::Graph& graph() const noexcept { return graph_; }

    /// Access the HNSW index (valid after ingestion).
    /// @note Returns nullptr if no index has been built.
    [[nodiscard]] core::HNSWIndex* hnsw() noexcept { return hnsw_.get(); }
    [[nodiscard]] const core::HNSWIndex* hnsw() const noexcept { return hnsw_.get(); }

    /// Get the vector accessor function (for use with HNSWIndex/Executor).
    /// Returns a function that retrieves vectors from the blob heap.
    [[nodiscard]] std::function<const float*(EntityId)> vector_accessor() const;

    /// Progress callback: called with (current_chunk, total_chunks).
    using ProgressCallback = std::function<void(uint32_t, uint32_t)>;

    /// Set a progress callback for monitoring ingestion.
    void set_progress_callback(ProgressCallback cb) { progress_cb_ = std::move(cb); }

private:
    core::HyperArena& arena_;
    std::unique_ptr<EmbeddingProvider> embedder_;
    IngestConfig config_;
    core::Graph graph_;
    std::unique_ptr<core::HNSWIndex> hnsw_;
    ProgressCallback progress_cb_;

    /// Base offset in the blob heap where vectors start.
    uint64_t vec_blob_base_ = 0;

    /// Base offset in the blob heap where text starts.
    uint64_t text_blob_base_ = 0;

    /// Entity ids allocated during the current ingest run, in chunk order.
    std::vector<EntityId> entity_ids_;

    /// Maps an entity id to its chunk slot (index into the contiguous
    /// vector block). Entity ids may be non-contiguous after recycling,
    /// so slots must never be derived from ids arithmetically.
    std::unordered_map<EntityId, uint32_t> entity_slot_;

    /// Build the kNN graph from HNSW layer-0 edges.
    void build_graph_from_hnsw();
};

} // namespace apeiron::systems
