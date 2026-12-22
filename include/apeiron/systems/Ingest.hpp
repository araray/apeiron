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
// Thread safety (T2-04):
//   IngestPipeline::ingest_* may be called from one thread at a time.
//   With IngestConfig::threads > 1 the pipeline parallelizes the pure
//   CPU stages internally — chunking, embedding (only for providers
//   whose concurrent_embed_safe() is true) and the HNSW searches that
//   build the kNN graph — using per-thread buffers and a work-stealing
//   counter, then merges on the calling thread. Every arena mutation
//   (blob appends, entity allocation, component registration, HNSW
//   insertion, graph edge insertion) happens in that single serialized
//   merge, in chunk order, so a parallel run writes the same arena
//   content as a sequential run of the same input. Providers that are
//   not concurrent-embed-safe (file/external) keep every embed() call
//   on the merge thread in chunk order.
//
// ============================================================================

#pragma once

#include "apeiron/components/Components.hpp"
#include "apeiron/core/Graph.hpp"
#include "apeiron/core/HNSWIndex.hpp"
#include "apeiron/core/HyperArena.hpp"
#include "apeiron/core/OpControl.hpp"
#include "apeiron/core/Trace.hpp"
#include "apeiron/core/Types.hpp"
#include "apeiron/systems/Lineage.hpp"

#include <cstddef>
#include <cstdint>
#include <expected>
#include <filesystem>
#include <functional>
#include <istream>
#include <memory>
#include <optional>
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

    /// The model this provider runs, when it knows it (spec "Embedding
    /// profile"); empty when undeclared. IngestConfig::embed_model, set
    /// by the caller, takes precedence.
    [[nodiscard]] virtual std::string model_identity() const { return {}; }

    /// "l2" when every vector is unit length, else "as-produced".
    [[nodiscard]] virtual std::string_view normalization() const noexcept {
        return "as-produced";
    }

    /// True when embed() may be called from several threads at once
    /// (stateless, deterministic implementations). When false — the
    /// default — the ingestion pipeline keeps every embed() call on its
    /// single merge thread, in chunk order (T2-04). Callers must not
    /// rely on the default being safe: override this only when the
    /// implementation is genuinely reentrant.
    [[nodiscard]] virtual bool concurrent_embed_safe() const noexcept {
        return false;
    }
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
    /// Seeded unit vectors; the producer name identifies them (the seed
    /// is fixed by every caller), so no model is reported.
    [[nodiscard]] std::string_view normalization() const noexcept override { return "l2"; }
    /// Pure function of the text (seeded hash) — safe to call from
    /// several threads at once.
    [[nodiscard]] bool concurrent_embed_safe() const noexcept override {
        return true;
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
    /// The command line, as the model identity when none is declared.
    [[nodiscard]] std::string model_identity() const override { return "cmd:" + command_; }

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
    uint32_t chunk_size    = 512;   ///< Target chunk size in bytes
    uint32_t chunk_overlap = 64;    ///< Overlap between consecutive chunks, bytes
    uint32_t min_chunk_len = 32;    ///< Shortest chunk a whitespace break may make
};

/// Chunking policy version recorded in lineage (bump when boundaries move).
/// 3: cluster boundaries follow UAX #29 (Hangul, spacing marks, Prepend,
/// Indic conjuncts, emoji ZWJ sequences, flag pairs).
inline constexpr std::string_view kChunkPolicy = "aprn/chunk/3";

/// Whether byte `p` of UTF-8 `text` is an extended grapheme cluster
/// boundary (UAX #29, rules GB1-GB13, plus GB9c of Unicode 15.1); 0 and
/// text.size() always are. A chunk begins and ends only on one. Malformed
/// bytes are single clusters; a continuation byte is never a boundary.
[[nodiscard]] bool grapheme_boundary(std::string_view text, std::size_t p) noexcept;

/// A single chunk of text with source metadata.
struct TextChunk {
    std::string text;                ///< The chunk content
    uint32_t    source_index = 0;    ///< Index of the source document
    uint32_t    chunk_index  = 0;    ///< Index within the source document
    uint64_t    char_offset  = 0;    ///< Byte offset in the source text
};

/// Splits text documents into overlapping byte ranges that never split a
/// UTF-8 character or a combining sequence and never drop text (ING-02).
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

/// Lineage name of a format: "plain", "csv", "jsonl", "markdown", "html",
/// "json" or "pdf".
[[nodiscard]] std::string_view input_format_name(InputFormat format) noexcept;

/// Detect input file format from extension.
[[nodiscard]] InputFormat detect_format(const std::filesystem::path& path);

/// Split a single CSV line into fields (double-quoted, ""-escaped).
/// Exposed for the schema discoverer (T2-06) so CSV row sampling
/// shares the ingest parser.
[[nodiscard]] std::vector<std::string> parse_csv_row(std::string_view line);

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

// ---- Structured Field Mapping (T2-07) ---------------------------------------

/// A CSV cell read as a vector: bracketed `[a, b, c]`, or two or more bare
/// numbers separated by `;`, `,` or whitespace (a single bare number is a
/// scalar). The rule ingestion applies to CSV cells, shared with analyze.
[[nodiscard]] std::optional<std::vector<float>> csv_float_array(std::string_view cell);

/// Column mapping for structured ingestion, mirroring the TOML shape emitted
/// by `aprn analyze <file>`:
///
/// @code
///   [source]
///   format = "jsonl"
///   rows_sampled = 1000
///
///   [mapping]
///   text_column = "body"          # best long-text column
///   embedding_column = "embedding"  # float-array column; "" when none
///   primary_key = "id"           # unique integer or UUID column; "" when none
///   metadata_columns = ["author", "year"]
///   categorical_columns = ["lang"]
/// @endcode
///
/// `from_mapping_file` distinguishes an explicit mapping (columns honored
/// exactly as listed; a mapping file with no [mapping] section means "text
/// column only") from the default auto-detection conventions used when no
/// mapping was given:
///   - text:      `text_column` (default "text", today's convention)
///   - embedding: the field literally named "embedding" when it holds a
///                float array (JSON/JSONL only)
///   - metadata:  every other top-level scalar field (JSON/JSONL only)
///   - CSV:       a cell that parses as a float array is a vector column;
///                no auto metadata
///
/// `primary_key` and `categorical_columns` are parsed and carried for
/// completeness (the analyze contract) but are not consumed by ingestion:
/// categorical columns are simply a subset of the metadata columns.
struct FieldMapping {
    std::string text_column = "text";          ///< Long-text column
    std::string embedding_column;                ///< Float-array column; "" = none
    std::vector<std::string> metadata_columns;   ///< Columns persisted as metadata
    std::string primary_key;                     ///< Acknowledged; unused here
    std::vector<std::string> categorical_columns; ///< Acknowledged; unused here
    bool from_mapping_file = false;               ///< true = honor columns exactly
};

/// Load a field mapping from an `aprn analyze`-shaped TOML file.
///
/// Absent keys and absent sections are tolerated (defaults apply); only an
/// unreadable file, a TOML syntax error, or a wrong-typed value is an
/// error. Parsed with the confy config library.
///
/// @param path  Path to the mapping TOML.
/// @returns     The parsed mapping, or a human-readable error.
[[nodiscard]] std::expected<FieldMapping, std::string>
load_field_mapping(const std::filesystem::path& path);

/// One document with optional structured fields (T2-07).
///
/// `embedding` holds a pre-computed vector parsed from the input (empty =
/// the pipeline embeds the text with its provider instead). `metadata_json`
/// is the compact serialization of the mapped metadata fields as a single
/// JSON object (e.g. `{"author":"Ada","year":1995}`; empty = none).
struct StructuredDocument {
    std::string text;              ///< Long-text content (chunked downstream)
    std::vector<float> embedding;   ///< Pre-computed vector; empty = provider
    std::string metadata_json;      ///< Compact JSON metadata object; empty = none
    /// Lineage (ID-02): the file this text was extracted from and its
    /// format name; read_structured_documents fills both, in-memory
    /// documents leave them empty ("inline").
    std::string source_label{};
    std::string source_format{};
    /// The input record this document came from, for row formats (CSV,
    /// JSONL, JSON): its key ("line 7", "element 2", "record",
    /// "document") and the SHA-256 (hex) of its bytes as source_records()
    /// defines them. Empty for one-stream formats and in-memory documents.
    std::string source_record{};
    std::string record_sha256{};
};

/// One record of a row-format file: its key and the digest of its bytes.
struct SourceRecord {
    std::string key;
    std::string sha256;
};

/// The records of a CSV, JSONL or JSON file, keyed as the structured
/// reader keys them (spec ID-02 locators; `aprn cite --check-source`):
///   - JSONL: "line N" (1-based file line) over the line without its CR;
///     blank lines are not records.
///   - CSV: "line N" over the header line, a newline and the row line, so
///     a renamed column changes every row; blank lines are not records.
///   - JSON: "element I" (0-based) over the element's canonical dump for a
///     top-level array, "record" over the canonical dump of a top-level
///     object, "document" over the raw bytes of anything else.
/// Other formats have no records (empty result).
[[nodiscard]] std::expected<std::vector<SourceRecord>, std::string>
source_records(const std::filesystem::path& path, InputFormat format);

/// One input row an ingest could not use (spec v1.1 ING-01): which
/// document (file and row key, e.g. "line 7"), at which stage, and why.
struct IngestRejection {
    std::string source;
    std::string key;
    std::string stage;
    std::string reason;
};

/// Read documents with structured fields from a file (T2-07).
///
/// JSONL: one record per line; JSON: a top-level array is one record per
/// element, a top-level object is one record; both fall back to the legacy
/// text-only extraction when a record carries no usable text column (in
/// which case embedding/metadata are not attached for that record). CSV:
/// text column per `mapping`, float-array cells become vectors, mapped
/// metadata cells are persisted (numbers stay numbers). Other formats are
/// text-only and delegate to read_documents().
///
/// @param path    File path.
/// @param format  File format (from detect_format()).
/// @param mapping Field mapping (default: auto conventions).
/// A JSONL line that is neither a record with a text field nor carries
/// one is rejected (ING-01). With `rejected` null the read is all or
/// nothing: the first rejection fails it, naming the line. With a vector,
/// rejections are appended to it and the remaining rows are returned
/// (partial mode; the caller records them in the lineage ledger).
///
/// @returns       Structured documents, or an error for unreadable
///                 input, a rejected row (all-or-nothing) or a mapping
///                 that names absent CSV columns.
[[nodiscard]] std::expected<std::vector<StructuredDocument>, std::string>
read_structured_documents(const std::filesystem::path& path,
                         InputFormat format,
                         const FieldMapping& mapping = {},
                         std::vector<IngestRejection>* rejected = nullptr);

/// Read a document stream from an open input (T2-08 stdin support).
///
/// Format sniffing: when the first non-blank line starts with '{' the stream
/// is treated as JSONL (one record per line, structured fields per
/// `mapping`); otherwise the whole stream is one PlainText document.
///
/// @param in      Open input stream (read to EOF).
/// @param mapping  Field mapping for the JSONL case.
/// @returns        Structured documents, or an error on an empty stream.
[[nodiscard]] std::expected<std::vector<StructuredDocument>, std::string>
read_documents_stream(std::istream& in,
                     const FieldMapping& mapping = {});

// ---- Input Collection (T2-08 directory ingestion) ---------------------------

/// Recursively collect ingestable files under a directory.
///
/// The walk is recursive and skips hidden entries (names starting with '.').
/// With an empty `extensions` list every file with a known ingest
/// extension is collected (.txt, .csv, .tsv, .jsonl, .ndjson, .md, .markdown,
/// .html, .htm, .json, .pdf); a non-empty list narrows the filter to those
/// extensions (a leading dot is optional, matching is case-insensitive).
/// The result is sorted by path for deterministic ingestion order.
///
/// @param dir         Directory to walk.
/// @param extensions  Optional extension whitelist (e.g. {".json", ".csv"}).
/// @returns            Sorted file list, or an error when `dir` is not a
///                     directory or no file matches.
[[nodiscard]] std::expected<std::vector<std::filesystem::path>, std::string>
collect_input_files(const std::filesystem::path& dir,
                    const std::vector<std::string>& extensions = {});

// ---- MetadataRef persistence (T2-07) ---------------------------------------

/// Registered name of the persisted metadata column.
inline constexpr std::string_view kMetadataComponentName = "MetadataRef";

/// Find the persisted MetadataRef column, registering it when the arena is
/// writable and the column is absent — the same pattern as
/// systems::ensure_topology_component. Returns std::nullopt on read-only
/// unregistered arenas (or when registration fails), in which case callers
/// skip metadata persistence gracefully.
[[nodiscard]] std::optional<ComponentTypeId>
ensure_metadata_component(core::HyperArena& arena);

// ---- Ingestion Pipeline -----------------------------------------------------

/// Configuration for the ingestion pipeline.
struct IngestConfig {
    ChunkConfig chunk = {};                     ///< Chunking parameters
    core::HNSWConfig hnsw = {};                ///< HNSW index parameters
    bool build_graph = true;                     ///< Build Graph from HNSW edges
    uint32_t graph_k = 10;                       ///< k for building kNN graph
    /// With build_graph off: the width a session merge derives the new
    /// rows' k-NN choices with, recorded as the run's graph_k.
    std::optional<uint32_t> recorded_graph_k{};
    /// Worker threads for the internal parallel stages (T2-04). 1 (the
    /// default) runs the historical all-sequential path; N > 1 parallelizes
    /// chunking, embedding and graph-building searches over N threads with
    /// per-thread buffers and one serialized merge — a parallel run
    /// writes a byte-identical arena to a sequential run of the same
    /// input.
    uint32_t threads = 1;

    /// Re-ingest safety: merge after a run into a POPULATED arena —
    /// repack the canonical vector block, merge the text offset table,
    /// rebuild the graph around the surviving edges and persist it, the
    /// same steps ArenaSession::adopt_ingest performs for CQL LOAD,
    /// done here at the engine level so the plain-CLI and ctypes routes
    /// are covered too. On by default; the session routes (load_file,
    /// insert_node, ArenaSession::ingest_documents) turn it off because
    /// adopt_ingest merges for them after the run (a double merge would
    /// only waste blob space). The merge refuses up front — before any
    /// writes — when the live entity ids are not a hole-free 0..N-1
    /// range, which the repack's eid-indexed layout requires.
    bool merge_populated = true;

    /// Stop token and deadline (spec ARC-03). The run checks them after
    /// chunking, before each embedding and before the first write that
    /// publishes anything (the text table and superblock bases). A stop
    /// there rewinds this run's vector blobs and returns an error that
    /// starts with "ingest stopped": the arena is as it was. After that
    /// point the run completes, because it extends the published HNSW
    /// index in place, unless `stop_in_index_build` is set.
    core::OpControl control{};

    /// Also honor a stop between HNSW insert batches. Only for an output
    /// the caller will discard on a stop (a fresh file `aprn ingest`
    /// created): the arena is left incomplete.
    bool stop_in_index_build = false;

    /// Partial mode (ING-01): rows the reader rejects are recorded instead
    /// of failing the run. The lineage run is marked partial and lists
    /// them, with `rejections` (rows the caller's own reader already
    /// rejected). Off by default: a rejected row fails the run before
    /// anything is written.
    bool partial = false;
    std::vector<IngestRejection> rejections{};

    /// Declared model identity for the representation profile (ING-04),
    /// e.g. "nomic-embed-text-v1.5". Overrides the provider's own; empty
    /// uses the provider's. An arena is extended only by runs whose
    /// profile is compatible with its last recorded run (see
    /// profile_drift() in Lineage.hpp): the check runs before any write.
    std::string embed_model{};

    /// Extend a populated arena whose `<arena>.lineage.jsonl` is missing or
    /// records no run (spec ING-04, OPS-01; conformance review 7fea3c6,
    /// finding 06). Without a ledger the stored vectors' profile is unknown,
    /// so by default such an extension is refused: deleting the companion
    /// let another encoder's rows join the index. With this set the run
    /// proceeds and records its profile, which later runs are checked
    /// against.
    bool accept_unknown_lineage = false;
};

/// The representation profile a run with `embedder` under `config`
/// records and is checked against (ING-04; see Lineage.hpp).
[[nodiscard]] RepresentationProfile representation_profile(const EmbeddingProvider& embedder,
                                                           const IngestConfig& config);

/// Prefix of the error a stopped ingest returns.
inline constexpr std::string_view kIngestStoppedPrefix = "ingest stopped";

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
    uint32_t structured_vectors = 0; ///< Chunks whose vector came from input (T2-07)
    uint32_t metadata_refs      = 0;  ///< Entities with a MetadataRef written (T2-07)
    /// Entities whose document carried metadata but got no MetadataRef: the
    /// arena is read-only or its dense region cannot hold the reference
    /// array (sized by entity capacity; spec Part 19, `aprn plan`). The
    /// metadata stays in the blob heap, unreachable from the entity.
    uint32_t metadata_dropped   = 0;
    std::string lineage_run;          ///< Lineage run key (hex); empty when nothing stored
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
/// The producer name of the deterministic test encoder (spec v1.1 profile
/// mode `fixture`): StubEmbeddingProvider::name().
inline constexpr std::string_view kFixtureProducer = "StubEmbeddingProvider";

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
    /// Structured fields (pre-computed vectors, metadata) are honored for
    /// JSONL/JSON/CSV inputs per `mapping` (T2-07).
    ///
    /// @param path    Path to the input file.
    /// @param mapping Field mapping (default: auto conventions).
    /// @returns       Ingestion result, or error string.
    [[nodiscard]] std::expected<IngestResult, std::string>
    ingest_file(const std::filesystem::path& path,
               const FieldMapping& mapping = {});

    /// Ingest pre-chunked text documents.
    ///
    /// @param documents  Vector of document strings.
    /// @returns          Ingestion result, or error string.
    [[nodiscard]] std::expected<IngestResult, std::string>
    ingest_documents(const std::vector<std::string>& documents);

    /// Ingest documents with structured fields (T2-07).
    ///
    /// Chunks without a structured vector are embedded through the provider;
    /// chunks with one reuse it (all chunks of a document share the
    /// document-level vector). Structured vectors must be dimensionally
    /// consistent with each other, with the provider, and with a
    /// non-empty arena embedding_dim — otherwise the input is rejected with
    /// a clear error before anything is written.
    ///
    /// Metadata blobs are appended to the blob heap and referenced by a
    /// MetadataRef component per entity (chunks of one document share the
    /// reference). Registration follows the ensure_* pattern and is a
    /// graceful no-op on read-only arenas.
    ///
    /// @param documents  Structured documents.
    /// @returns          Ingestion result, or error string.
    [[nodiscard]] std::expected<IngestResult, std::string>
    ingest_structured(const std::vector<StructuredDocument>& documents);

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

    /// Raw base of THIS run's vector block in the blob heap (chunk-slot
    /// order, not the entity-convention base the superblock publishes).
    /// Exposed for session-level repacking after a run (T2-15).
    [[nodiscard]] uint64_t run_vector_base() const noexcept {
        return vec_blob_base_;
    }

    /// Base of THIS run's appended text region (entries in the persisted
    /// table are relative to it). Exposed for session-level text merges
    /// after a run (T2-15).
    [[nodiscard]] uint64_t run_text_base() const noexcept {
        return text_blob_base_;
    }

    /// Entity ids allocated by this run, in chunk order (T2-15 callers
    /// need the concrete ids; slot order is not id order).
    [[nodiscard]] const std::vector<EntityId>& run_entity_ids()
        const noexcept {
        return entity_ids_;
    }

    /// Entity id → chunk-slot map for this run (ids are not slot indices).
    [[nodiscard]] const std::unordered_map<EntityId, uint32_t>&
    run_entity_slots() const noexcept {
        return entity_slot_;
    }

    /// Progress callback: called with (current_chunk, total_chunks).
    using ProgressCallback = std::function<void(uint32_t, uint32_t)>;

    /// Set a progress callback for monitoring ingestion.
    void set_progress_callback(ProgressCallback cb) { progress_cb_ = std::move(cb); }

private:
    std::expected<IngestResult, std::string> ingest_structured_traced(const std::vector<StructuredDocument>& documents, core::TraceSpan& run_span);
    core::HyperArena& arena_;
    std::unique_ptr<EmbeddingProvider> embedder_;
    IngestConfig config_;
    core::Graph graph_;
    std::unique_ptr<core::HNSWIndex> hnsw_;
    ProgressCallback progress_cb_;

    /// Base offset in the blob heap where vectors start.
    uint64_t vec_blob_base_ = 0;
    /// Canonical (eid-indexed) vector base as it was BEFORE this run
    /// appended anything — captured so the vector accessor can fall back
    /// to it for entities from earlier runs (re-ingest / LOAD into a
    /// populated arena). Same assumption as the session-level repack:
    /// valid whenever the prior run published the eid convention.
    uint64_t prior_vector_base_ = 0;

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
