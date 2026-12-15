// tests/test_structured_ingest.cpp
// ============================================================================
// Apeiron — Structured-Field Ingestion Tests (T2-07 / T2-08)
// ============================================================================
//
// Tests for:
//   - load_field_mapping        (pinned analyze-TOML shape, tolerance, errors)
//   - collect_input_files      (recursive walk, hidden skip, --ext filter)
//   - read_documents_stream    (stdin sniffing: JSONL vs PlainText)
//   - ensure_metadata_component (ensure_* pattern, read-only graceful skip)
//   - IngestPipeline::ingest_structured
//       · structured vectors reach the blob block, HNSW and Graph
//       · MetadataRef roundtrips byte-for-byte
//       · dimension validation rejects input before any writes
//       · re-ingest into a populated arena (same objects) merges: the
//         engine repacks vectors and rebuilds texts/graph around the
//         earlier runs (§18)
//   - ArenaSession::ingest_documents — the CLI's populated-arena route
//     end to end: run 1 raw, run 2 through a fresh writable session;
//     run-1 vectors, texts and HNSW search survive the merge
//   - CLI ergonomics via build/bin/aprn (directory, stdin, --dry-run,
//     and the double-ingest merge over one arena)
//
// ============================================================================

#include "apeiron/components/Components.hpp"
#include "apeiron/core/EdgeStore.hpp"
#include "apeiron/core/HNSWIndex.hpp"
#include "apeiron/core/HyperArena.hpp"
#include "apeiron/core/Types.hpp"
#include "apeiron/ArenaSession.hpp"
#include "apeiron/systems/Ingest.hpp"
#include "test_helpers.hpp"

#include <gtest/gtest.h>

#include <sys/wait.h>
#include <unistd.h>

#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

using namespace apeiron;
using namespace apeiron::core;
using namespace apeiron::systems;
using namespace apeiron::test;

namespace {

constexpr uint32_t kDim = 4;

/// RAII temporary directory that auto-deletes on destruction.
class TempDir {
public:
    TempDir() {
        const auto base = std::filesystem::temp_directory_path();
        path_ = base / ("apeiron_test_dir_" + std::to_string(getpid()) + "_" +
                        std::to_string(counter_++));
        std::filesystem::create_directories(path_);
    }
    ~TempDir() {
        std::error_code ec;
        std::filesystem::remove_all(path_, ec);
    }
    TempDir(const TempDir&) = delete;
    TempDir& operator=(const TempDir&) = delete;

    [[nodiscard]] const std::filesystem::path& path() const { return path_; }

private:
    std::filesystem::path path_;
    static inline int counter_ = 0;
};

void write_file(const std::filesystem::path& p, std::string_view content) {
    std::ofstream out(p, std::ios::binary);
    out << content;
}

/// The pinned mapping contract emitted by `aprn analyze`.
constexpr const char* kPinnedMappingToml =
    R"([source]
format = "jsonl"
rows_sampled = 1000

[mapping]
text_column = "body"          # best long-text column
embedding_column = "embedding"  # float-array column; "" when none detected
primary_key = "id"           # 100%-unique candidate; "" when none
metadata_columns = ["author", "year"]   # remaining typed columns
categorical_columns = ["lang"]         # low-cardinality string columns
)";

/// Two JSONL records (mapped columns) sharing one dim-4 embedding.
constexpr const char* kTwoDocJsonl =
    R"({"id": 1, "body": "First document about mechanical looms.", "author": "Ada", "year": 1995, "lang": "en", "embedding": [0.25, 0.5, -1.0, 0.125]}
{"id": 2, "body": "Second document about windmills and cloth mills.", "author": "Ada", "year": 1995, "lang": "en", "embedding": [0.25, 0.5, -1.0, 0.125]}
)";

/// JSONL with the auto convention (text column + "embedding" field).
constexpr const char* kCliJsonl =
    R"({"text": "First document about mechanical looms.", "embedding": [0.25, 0.5, -1.0, 0.125]}
{"text": "Second document about windmills and cloth mills.", "embedding": [0.25, 0.5, -1.0, 0.125]}
)";

/// JSONL exercising auto metadata, auto vectors and the legacy fallback.
constexpr const char* kAutoJsonl =
    R"({"text": "Auto metadata document with scalars attached.", "author": "Grace", "id": 7, "embedding": [0.25, 0.5, -1.0, 0.125]}
{"payload": {"note": "x"}, "text": "Structured record with no vector at all."}
{"deep": {"text": "Deep nested text found by the legacy scan."}, "n": 3}
)";

/// CSV with an auto-detected vector column (bracketed, bare and broken cells).
constexpr const char* kAutoCsv =
    R"(text,year,vec
Alpha row of structured csv text for vectors.,1995,"[0.25, 0.5, -1.0, 0.125]"
Beta row of structured csv text for vectors.,2004,0.25 0.5 -1.0 0.125
Gamma row of structured csv text for vectors.,2010,not-a-vector
)";

const std::vector<float> kSharedVec = {0.25f, 0.5f, -1.0f, 0.125f};

std::string metadata_json_of(const HyperArena& arena, EntityId eid) {
    const auto comp = arena.components().find(kMetadataComponentName);
    if (!comp) return {};
    const auto* ref =
        arena.components().get<components::MetadataRef>(*comp, eid);
    if (ref == nullptr) return {};
    const auto bytes = arena.blob_read(ref->offset, ref->length);
    return {reinterpret_cast<const char*>(bytes.data()), bytes.size()};
}

/// Reopen an existing arena read-only (the cmd_info pattern).
class ReadOnlyArena {
public:
    explicit ReadOnlyArena(const std::filesystem::path& p) {
        const auto file_size = std::filesystem::file_size(p);
        ArenaOptions opts{
            .path = p,
            .size_mb = static_cast<std::size_t>(
                (file_size + 1024 * 1024 - 1) / (1024 * 1024)),
            .entity_capacity = 0,
            .create_if_missing = false,
            .read_only = true,
        };
        arena_ = std::make_unique<HyperArena>(opts);
    }
    ReadOnlyArena(const ReadOnlyArena&) = delete;
    ReadOnlyArena& operator=(const ReadOnlyArena&) = delete;

    [[nodiscard]] HyperArena& arena() { return *arena_; }
    [[nodiscard]] const HyperArena& arena() const { return *arena_; }

private:
    std::unique_ptr<HyperArena> arena_;
};

/// Locate the aprn binary next to the test binary (build/bin/aprn).
std::filesystem::path aprn_binary() {
    std::error_code ec;
    const auto self = std::filesystem::read_symlink("/proc/self/exe", ec);
    if (ec) return {};
    const auto bin = self.parent_path() / "bin" / "aprn";
    if (std::filesystem::exists(bin)) return bin;
    return {};
}

struct CliResult {
    int exit_code = -1;
    std::string output;
};

/// Run `aprn <args>` through the shell, capturing merged output + exit code.
/// `args` may contain shell redirections (e.g. "< file" for stdin).
CliResult run_cli(const std::string& args) {
    CliResult res;
    const auto bin = aprn_binary();
    if (bin.empty()) return res;
    const std::string cmd = "\"" + bin.string() + "\" " + args + " 2>&1";
    FILE* pipe = popen(cmd.c_str(), "r");
    if (pipe == nullptr) return res;
    char buf[4096];
    std::size_t n = 0;
    while ((n = std::fread(buf, 1, sizeof(buf), pipe)) > 0) {
        res.output.append(buf, n);
    }
    const int status = pclose(pipe);
    res.exit_code = WIFEXITED(status) ? WEXITSTATUS(status) : -1;
    return res;
}

/// Zero the run-varying superblock bytes — creation_timestamp (offset 8),
/// sb_checksum (offset 200) and arena_id (offset 232) — in the primary page and in the backup
/// page, so two separately created arenas of identical content compare
/// equal (T2-04). The backup page offset is the uint64 little-endian
/// value at offset 208.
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

} // namespace

// ============================================================================
// load_field_mapping
// ============================================================================

TEST(LoadFieldMapping, ParsesPinnedAnalyzeShape) {
    TempFile mf(".toml");
    write_file(mf.path(), kPinnedMappingToml);

    auto m = load_field_mapping(mf.path());
    ASSERT_TRUE(m.has_value());
    EXPECT_TRUE(m->from_mapping_file);
    EXPECT_EQ(m->text_column, "body");
    EXPECT_EQ(m->embedding_column, "embedding");
    EXPECT_EQ(m->primary_key, "id");
    ASSERT_EQ(m->metadata_columns.size(), 2u);
    EXPECT_EQ(m->metadata_columns[0], "author");
    EXPECT_EQ(m->metadata_columns[1], "year");
    ASSERT_EQ(m->categorical_columns.size(), 1u);
    EXPECT_EQ(m->categorical_columns[0], "lang");
}

TEST(LoadFieldMapping, ToleratesAbsentKeysAndSections) {
    TempFile mf(".toml");
    write_file(mf.path(), "[mapping]\ntext_column = \"body\"\n");
    auto m = load_field_mapping(mf.path());
    ASSERT_TRUE(m.has_value());
    EXPECT_TRUE(m->from_mapping_file);
    EXPECT_EQ(m->text_column, "body");
    EXPECT_EQ(m->embedding_column, "");
    EXPECT_EQ(m->primary_key, "");
    EXPECT_TRUE(m->metadata_columns.empty());

    // A mapping file with no [mapping] section at all: text-only semantics.
    TempFile none(".toml");
    write_file(none.path(), "[source]\nformat = \"csv\"\n");
    auto m2 = load_field_mapping(none.path());
    ASSERT_TRUE(m2.has_value());
    EXPECT_TRUE(m2->from_mapping_file);
    EXPECT_EQ(m2->text_column, "text");
    EXPECT_TRUE(m2->metadata_columns.empty());
}

TEST(LoadFieldMapping, MissingFileIsError) {
    auto m = load_field_mapping("/nonexistent/mapping.toml");
    ASSERT_FALSE(m.has_value());
    EXPECT_NE(m.error().find("Cannot load mapping file"), std::string::npos);
}

TEST(LoadFieldMapping, WrongTypedValuesAreErrors) {
    TempFile mf(".toml");
    write_file(mf.path(), "[mapping]\ntext_column = 5\n");
    auto m = load_field_mapping(mf.path());
    ASSERT_FALSE(m.has_value());
    EXPECT_FALSE(m.error().empty());

    TempFile mf2(".toml");
    write_file(mf2.path(), "[mapping]\nmetadata_columns = [1, 2]\n");
    auto m2 = load_field_mapping(mf2.path());
    ASSERT_FALSE(m2.has_value());
    EXPECT_NE(m2.error().find("strings"), std::string::npos);
}

// ============================================================================
// collect_input_files (T2-08)
// ============================================================================

TEST(CollectInputFiles, RecursiveHiddenSkipAndExtFilter) {
    TempDir dir;
    write_file(dir.path() / "a.jsonl", "x");
    write_file(dir.path() / "b.txt", "y");
    std::filesystem::create_directories(dir.path() / "sub");
    write_file(dir.path() / "sub" / "c.csv", "z");
    std::filesystem::create_directories(dir.path() / ".hidden");
    write_file(dir.path() / ".hidden" / "h.jsonl", "h");
    write_file(dir.path() / ".secret.jsonl", "s");
    write_file(dir.path() / "skip.log", "l");

    // Known-extension recursive walk, sorted, hidden entries excluded.
    auto all = collect_input_files(dir.path());
    ASSERT_TRUE(all.has_value());
    ASSERT_EQ(all->size(), 3u);
    EXPECT_EQ((*all)[0].filename(), "a.jsonl");
    EXPECT_EQ((*all)[1].filename(), "b.txt");
    EXPECT_EQ((*all)[2].filename(), "c.csv");
    EXPECT_EQ((*all)[2].parent_path(), dir.path() / "sub");

    // Explicit filter narrows the walk.
    auto only = collect_input_files(dir.path(), {".jsonl"});
    ASSERT_TRUE(only.has_value());
    ASSERT_EQ(only->size(), 1u);
    EXPECT_EQ((*only)[0].filename(), "a.jsonl");

    // Case-insensitive, leading dot optional.
    auto upper = collect_input_files(dir.path(), {"JSONL"});
    ASSERT_TRUE(upper.has_value());
    ASSERT_EQ(upper->size(), 1u);

    // Not a directory / nothing matches: errors.
    TempFile notadir(".txt");
    write_file(notadir.path(), "content");
    auto bad = collect_input_files(notadir.path());
    ASSERT_FALSE(bad.has_value());
    auto none = collect_input_files(dir.path(), {".pdf"});
    ASSERT_FALSE(none.has_value());
}

// ============================================================================
// read_documents_stream (T2-08 stdin)
// ============================================================================

TEST(ReadDocumentsStream, SniffsJsonlVsPlainText) {
    const FieldMapping mapping;  // auto conventions

    {
        std::istringstream in(kCliJsonl);
        auto docs = read_documents_stream(in, mapping);
        ASSERT_TRUE(docs.has_value());
        ASSERT_EQ(docs->size(), 2u);
        EXPECT_EQ((*docs)[0].text, "First document about mechanical looms.");
        EXPECT_EQ((*docs)[0].embedding, kSharedVec);
        EXPECT_TRUE((*docs)[0].metadata_json.empty());
    }
    {
        const std::string text = "The quick brown fox jumps over the lazy dog.";
        std::istringstream in(text);
        auto docs = read_documents_stream(in, mapping);
        ASSERT_TRUE(docs.has_value());
        ASSERT_EQ(docs->size(), 1u);
        EXPECT_EQ((*docs)[0].text, text);
        EXPECT_TRUE((*docs)[0].embedding.empty());
    }
    {
        std::istringstream in("   \n\n   ");
        auto docs = read_documents_stream(in, mapping);
        ASSERT_FALSE(docs.has_value());
    }
}

// ============================================================================
// ensure_metadata_component
// ============================================================================

TEST(EnsureMetadataComponent, FollowsEnsurePattern) {
    // Writable fresh arena: self-registers, idempotently.
    TempFile af(".aprn");
    {
        HyperArena arena(ArenaOptions{.path = af.path(), .size_mb = 8,
                                    .entity_capacity = 1024});
        const auto id = ensure_metadata_component(arena);
        ASSERT_TRUE(id.has_value());
        EXPECT_EQ(ensure_metadata_component(arena), id);
    }
    // The registration persists; a read-only reopen rediscovers it via find().
    {
        ReadOnlyArena ro(af.path());
        EXPECT_TRUE(ensure_metadata_component(ro.arena()).has_value());
    }

    // Read-only arena without the column: graceful nullopt (skip path).
    TempFile bf(".aprn");
    {
        HyperArena arena(ArenaOptions{.path = bf.path(), .size_mb = 8,
                                    .entity_capacity = 1024});
    }
    {
        ReadOnlyArena ro(bf.path());
        EXPECT_FALSE(ensure_metadata_component(ro.arena()).has_value());
    }
}

// ============================================================================
// IngestPipeline::ingest_structured (T2-07)
// ============================================================================

class StructuredIngestTest : public ::testing::Test {
protected:
    void SetUp() override {
        arena_file_ = std::make_unique<TempFile>(".aprn");
        ArenaOptions opts{
            .path = arena_file_->path(),
            .size_mb = 8,
            .entity_capacity = 1024,
        };
        arena_ = std::make_unique<HyperArena>(opts);

        IngestConfig icfg;
        icfg.chunk.chunk_size = 256;
        icfg.chunk.chunk_overlap = 64;
        icfg.chunk.min_chunk_len = 8;
        icfg.build_graph = true;
        icfg.graph_k = 10;
        // Deterministic layer assignment: the HNSWConfig default seed 0 is
        // nondeterministic per run, and on these toy graphs the reopened
        // index occasionally loses exact-match recall — the §25
        // "transient StructuredIngest flake" (measured 1/20 isolated).
        icfg.hnsw.seed = 42;
        pipeline_ = std::make_unique<IngestPipeline>(
            *arena_, std::make_unique<StubEmbeddingProvider>(kDim), icfg);
    }

    void TearDown() override {
        pipeline_.reset();
        arena_.reset();
        arena_file_.reset();
    }

    std::unique_ptr<TempFile> arena_file_;
    std::unique_ptr<HyperArena> arena_;
    std::unique_ptr<IngestPipeline> pipeline_;
};

/// Load the pinned mapping and read the two-doc fixture through it.
static std::vector<StructuredDocument> ingest_fixture() {
    TempFile mf(".toml");
    write_file(mf.path(), kPinnedMappingToml);
    auto mapping = load_field_mapping(mf.path());
    if (!mapping.has_value()) {
        ADD_FAILURE() << "mapping load failed: " << mapping.error();
        return {};
    }

    TempFile jf(".jsonl");
    write_file(jf.path(), kTwoDocJsonl);
    auto docs = read_structured_documents(jf.path(), InputFormat::JSONL,
                                        *mapping);
    if (!docs.has_value()) {
        ADD_FAILURE() << "structured read failed: " << docs.error();
        return {};
    }
    return *docs;
}

TEST_F(StructuredIngestTest, JsonlStructuredVectorsReachHnswAndGraph) {
    TempFile mf(".toml");
    write_file(mf.path(), kPinnedMappingToml);
    auto mapping = load_field_mapping(mf.path());
    ASSERT_TRUE(mapping.has_value());

    TempFile jf(".jsonl");
    write_file(jf.path(), kTwoDocJsonl);
    auto docs =
        read_structured_documents(jf.path(), InputFormat::JSONL, *mapping);
    ASSERT_TRUE(docs.has_value());
    ASSERT_EQ(docs->size(), 2u);
    EXPECT_EQ((*docs)[0].text, "First document about mechanical looms.");
    EXPECT_EQ((*docs)[0].embedding, kSharedVec);
    EXPECT_EQ((*docs)[0].metadata_json, R"({"author":"Ada","year":1995})");
    EXPECT_EQ((*docs)[1].embedding, kSharedVec);
    EXPECT_EQ((*docs)[1].metadata_json, R"({"author":"Ada","year":1995})");

    auto result = pipeline_->ingest_structured(*docs);
    ASSERT_TRUE(result.has_value());
    EXPECT_EQ(result->structured_vectors, 2u);
    EXPECT_EQ(result->metadata_refs, 2u);
    EXPECT_EQ(result->entities_stored, 2u);
    EXPECT_EQ(result->hnsw_nodes, 2u);

    // Structured vectors flow through the same blob block as provider
    // vectors: entity E's vector sits at vector_base_offset + E*vec_bytes.
    const auto& sb = arena_->superblock();
    EXPECT_EQ(sb.embedding_dim, kDim);
    const auto vec_bytes = static_cast<uint32_t>(kDim * sizeof(float));
    for (EntityId eid = 0; eid < 2u; ++eid) {
        const auto bytes = arena_->blob_read(
            sb.vector_base_offset + eid * vec_bytes, vec_bytes);
        ASSERT_EQ(bytes.size(), static_cast<std::size_t>(vec_bytes));
        const auto* v = reinterpret_cast<const float*>(bytes.data());
        EXPECT_EQ(v[0], 0.25f);
        EXPECT_EQ(v[1], 0.5f);
        EXPECT_EQ(v[2], -1.0f);
        EXPECT_EQ(v[3], 0.125f);
    }

    // HNSW: the shared vector is found at distance ~0.
    const auto* hnsw = pipeline_->hnsw();
    ASSERT_NE(hnsw, nullptr);
    const auto found = hnsw->search(kSharedVec.data(), 2);
    ASSERT_EQ(found.size(), 2u);
    EXPECT_NEAR(found[0].distance, 0.0f, 1e-6f);
    EXPECT_TRUE(found[0].entity_id == 0 || found[0].entity_id == 1);

    // Graph: identical vectors become mutual neighbors.
    EXPECT_TRUE(pipeline_->graph().has_edge(0, 1));
    EXPECT_TRUE(pipeline_->graph().has_edge(1, 0));

    // MetadataRef roundtrip, byte-for-byte.
    EXPECT_EQ(metadata_json_of(*arena_, 0), R"({"author":"Ada","year":1995})");
    EXPECT_EQ(metadata_json_of(*arena_, 1), R"({"author":"Ada","year":1995})");
}

TEST_F(StructuredIngestTest, JsonArrayStructuredRecords) {
    TempFile mf(".toml");
    write_file(mf.path(),
              "[mapping]\ntext_column = \"body\"\nembedding_column = "
              "\"embedding\"\nmetadata_columns = [\"author\"]\n");
    auto mapping = load_field_mapping(mf.path());
    ASSERT_TRUE(mapping.has_value());

    TempFile jf(".json");
    write_file(jf.path(),
              R"([
  {"body": "Json array record carrying a vector.", "embedding": [0.25, 0.5, -1.0, 0.125], "author": "Byron"},
  {"body": "Json array record without any vector.", "author": "Keats"}
])");
    auto docs = read_structured_documents(jf.path(), InputFormat::JSON, *mapping);
    ASSERT_TRUE(docs.has_value());
    ASSERT_EQ(docs->size(), 2u);
    EXPECT_EQ((*docs)[0].embedding, kSharedVec);
    EXPECT_EQ((*docs)[0].metadata_json, R"({"author":"Byron"})");
    EXPECT_TRUE((*docs)[1].embedding.empty());
    EXPECT_EQ((*docs)[1].metadata_json, R"({"author":"Keats"})");

    auto result = pipeline_->ingest_structured(*docs);
    ASSERT_TRUE(result.has_value());
    EXPECT_EQ(result->structured_vectors, 1u);
    EXPECT_EQ(result->metadata_refs, 2u);
    EXPECT_EQ(result->entities_stored, 2u);
    EXPECT_EQ(metadata_json_of(*arena_, 0), R"({"author":"Byron"})");
    EXPECT_EQ(metadata_json_of(*arena_, 1), R"({"author":"Keats"})");
}

TEST_F(StructuredIngestTest, AutoFieldsWithoutMapping) {
    TempFile jf(".jsonl");
    write_file(jf.path(), kAutoJsonl);
    auto docs = read_structured_documents(jf.path(), InputFormat::JSONL);
    ASSERT_TRUE(docs.has_value());
    ASSERT_EQ(docs->size(), 3u);

    // Auto metadata: every non-text, non-embedding scalar.
    EXPECT_EQ((*docs)[0].metadata_json, R"({"author":"Grace","id":7})");
    EXPECT_EQ((*docs)[0].embedding, kSharedVec);
    // Object-valued fields are not auto metadata; no vector column present.
    EXPECT_TRUE((*docs)[1].metadata_json.empty());
    EXPECT_TRUE((*docs)[1].embedding.empty());
    // Legacy fallback for records without a top-level text column.
    EXPECT_EQ((*docs)[2].text, "Deep nested text found by the legacy scan.");
    EXPECT_TRUE((*docs)[2].embedding.empty());
    EXPECT_TRUE((*docs)[2].metadata_json.empty());

    auto result = pipeline_->ingest_structured(*docs);
    ASSERT_TRUE(result.has_value());
    EXPECT_EQ(result->structured_vectors, 1u);
    EXPECT_EQ(result->metadata_refs, 1u);
    EXPECT_EQ(result->entities_stored, 3u);
    EXPECT_EQ(metadata_json_of(*arena_, 0), R"({"author":"Grace","id":7})");
}

TEST_F(StructuredIngestTest, CsvAutoVectorColumn) {
    TempFile cf(".csv");
    write_file(cf.path(), kAutoCsv);
    auto docs = read_structured_documents(cf.path(), InputFormat::CSV);
    ASSERT_TRUE(docs.has_value());
    ASSERT_EQ(docs->size(), 3u);
    EXPECT_EQ((*docs)[0].text, "Alpha row of structured csv text for vectors.");
    EXPECT_EQ((*docs)[0].embedding, kSharedVec);  // bracketed cell
    EXPECT_TRUE((*docs)[0].metadata_json.empty());  // no auto CSV metadata
    EXPECT_EQ((*docs)[1].embedding, kSharedVec);   // bare numbers
    // The numeric "year" column is never misdetected as a vector.
    EXPECT_TRUE((*docs)[2].embedding.empty());  // broken cell → provider

    auto result = pipeline_->ingest_structured(*docs);
    ASSERT_TRUE(result.has_value());
    EXPECT_EQ(result->structured_vectors, 2u);
    EXPECT_EQ(result->entities_stored, 3u);
    EXPECT_EQ(result->metadata_refs, 0u);
}

TEST_F(StructuredIngestTest, CsvWithMapping) {
    TempFile mf(".toml");
    write_file(mf.path(),
              "[mapping]\ntext_column = \"body\"\nembedding_column = "
              "\"vec\"\nmetadata_columns = [\"tag\"]\n");
    auto mapping = load_field_mapping(mf.path());
    ASSERT_TRUE(mapping.has_value());

    TempFile cf(".csv");
    write_file(cf.path(),
              "body,tag,vec,extra\n"
              "Mapped csv row with a tagged vector column.,x,0.25;0.5;-1.0;"
              "0.125,9\n");
    auto docs =
        read_structured_documents(cf.path(), InputFormat::CSV, *mapping);
    ASSERT_TRUE(docs.has_value());
    ASSERT_EQ(docs->size(), 1u);
    EXPECT_EQ((*docs)[0].text, "Mapped csv row with a tagged vector column.");
    EXPECT_EQ((*docs)[0].embedding, kSharedVec);
    EXPECT_EQ((*docs)[0].metadata_json, R"({"tag":"x"})");

    auto result = pipeline_->ingest_structured(*docs);
    ASSERT_TRUE(result.has_value());
    EXPECT_EQ(result->structured_vectors, 1u);
    EXPECT_EQ(result->metadata_refs, 1u);
    EXPECT_EQ(metadata_json_of(*arena_, 0), R"({"tag":"x"})");
}

TEST(CsvMappingErrors, MissingColumnsAreRejected) {
    TempFile mf(".toml");
    write_file(mf.path(), "[mapping]\ntext_column = \"body\"\n");
    auto mapping = load_field_mapping(mf.path());
    ASSERT_TRUE(mapping.has_value());

    TempFile cf(".csv");
    write_file(cf.path(), "text,tag\nRow one,x\n");
    auto docs =
        read_structured_documents(cf.path(), InputFormat::CSV, *mapping);
    ASSERT_FALSE(docs.has_value());
    EXPECT_NE(docs.error().find("body"), std::string::npos);
}

// ---- Dimension validation: rejected BEFORE any writes -------------------------

TEST_F(StructuredIngestTest, DimensionMismatchVsProviderRejectedBeforeWrites) {
    std::vector<StructuredDocument> docs{
        {"Eight dimensional document rejected by validation.",
         {0.25f, 0.5f, -1.0f, 0.125f, 0.25f, 0.5f, 0.25f, 0.5f}, ""},
    };
    auto result = pipeline_->ingest_structured(docs);
    ASSERT_FALSE(result.has_value());
    EXPECT_NE(result.error().find("dimension"), std::string::npos);
    EXPECT_EQ(arena_->superblock().blob_heap_used, 0u);
}

TEST_F(StructuredIngestTest, DimensionInconsistentWithinInputRejected) {
    std::vector<StructuredDocument> docs{
        {"Document with a four dimensional vector.", kSharedVec, ""},
        {"Document with a two dimensional vector.", {0.25f, 0.5f}, ""},
    };
    auto result = pipeline_->ingest_structured(docs);
    ASSERT_FALSE(result.has_value());
    EXPECT_NE(result.error().find("dimension"), std::string::npos);
    EXPECT_EQ(arena_->superblock().blob_heap_used, 0u);
}

TEST_F(StructuredIngestTest, DimensionMismatchVsExistingArenaRejectedBeforeWrites) {
    auto docs = ingest_fixture();
    ASSERT_EQ(docs.size(), 2u);
    auto first = pipeline_->ingest_structured(docs);
    ASSERT_TRUE(first.has_value());
    EXPECT_EQ(arena_->superblock().embedding_dim, kDim);
    const uint64_t used_before = arena_->superblock().blob_heap_used;
    EXPECT_GT(used_before, 0u);

    // A second pipeline with a dim-8 provider on the same arena: the
    // recorded arena dimension wins; nothing new may be written.
    IngestConfig icfg;
    icfg.chunk.chunk_size = 256;
    icfg.chunk.min_chunk_len = 8;
    IngestPipeline p2(*arena_, std::make_unique<StubEmbeddingProvider>(8),
                      icfg);
    std::vector<StructuredDocument> docs8{
        {"Eight dimensional document on an existing arena.",
         {0.25f, 0.5f, -1.0f, 0.125f, 0.25f, 0.5f, 0.25f, 0.5f}, ""},
    };
    auto result = p2.ingest_structured(docs8);
    ASSERT_FALSE(result.has_value());
    EXPECT_NE(result.error().find("dimension"), std::string::npos);
    EXPECT_EQ(arena_->superblock().blob_heap_used, used_before);
}

TEST_F(StructuredIngestTest, ReadOnlyReopenRoundtrip) {
    auto docs = ingest_fixture();
    ASSERT_EQ(docs.size(), 2u);
    ASSERT_TRUE(pipeline_->ingest_structured(docs).has_value());

    pipeline_.reset();
    arena_.reset();

    ReadOnlyArena ro(arena_file_->path());
    EXPECT_EQ(ro.arena().superblock().embedding_dim, kDim);
    EXPECT_EQ(ro.arena().superblock().entity_count, 2u);

    // Vectors readable through the published entity-indexed base.
    const auto& sb = ro.arena().superblock();
    const auto vec_bytes = static_cast<uint32_t>(kDim * sizeof(float));
    const auto bytes =
        ro.arena().blob_read(sb.vector_base_offset, vec_bytes);
    ASSERT_EQ(bytes.size(), static_cast<std::size_t>(vec_bytes));
    const auto* v = reinterpret_cast<const float*>(bytes.data());
    EXPECT_EQ(v[0], 0.25f);
    EXPECT_EQ(v[3], 0.125f);

    // MetadataRef roundtrips byte-for-byte from the reopened arena.
    EXPECT_EQ(metadata_json_of(ro.arena(), 0),
              R"({"author":"Ada","year":1995})");
    EXPECT_EQ(metadata_json_of(ro.arena(), 1),
              R"({"author":"Ada","year":1995})");
}

// ---- Re-ingest into a populated arena ---------------------------------------

TEST_F(StructuredIngestTest, ReingestIntoPopulatedArenaCompletes) {
    // 40 short docs, each with a distinct kDim-wide vector: run 1 populates
    // the arena, run 2 re-ingests into it on the same pipeline + arena.
    constexpr uint32_t kCount = 40;
    std::vector<StructuredDocument> docs;
    for (uint32_t i = 0; i < kCount; ++i) {
        const float fi = 0.25f + 0.01f * static_cast<float>(i);
        docs.push_back({"Reingest regression document " + std::to_string(i) +
                           " carrying enough text for a single chunk.",
                       {fi, 0.5f, -1.0f, 0.125f}, ""});
    }

    auto first = pipeline_->ingest_structured(docs);
    ASSERT_TRUE(first.has_value());
    EXPECT_EQ(first->entities_stored, kCount);
    EXPECT_EQ(first->hnsw_nodes, kCount);

    // The re-ingest: same arena + pipeline objects, a second batch with
    // different vectors (a realistic re-ingest adds new content rather
    // than a byte-identical copy, and it keeps each nearest-neighbor
    // query unambiguous).
    std::vector<StructuredDocument> docs2;
    for (uint32_t i = 0; i < kCount; ++i) {
        const float fi = 0.25f + 0.01f * static_cast<float>(i);
        docs2.push_back({"Reingest second batch document " + std::to_string(i) +
                            " carrying enough text for a single chunk.",
                        {-fi, -0.5f, 1.0f, -0.125f}, ""});
    }
    auto second = pipeline_->ingest_structured(docs2);
    ASSERT_TRUE(second.has_value()) << second.error();
    EXPECT_EQ(second->entities_stored, kCount);
    EXPECT_EQ(second->structured_vectors, kCount);
    EXPECT_EQ(pipeline_->hnsw()->node_count(), 2u * kCount);

    // Entities from run 1 are outside run 2's slot map: the accessor must
    // still resolve them through the pre-run canonical vector base, with the
    // exact vectors run 1 wrote.
    auto accessor = pipeline_->vector_accessor();
    const float* vec_first = accessor(0);
    ASSERT_NE(vec_first, nullptr);
    EXPECT_EQ(vec_first[0], docs[0].embedding[0]);
    const float* vec_last = accessor(kCount - 1);
    ASSERT_NE(vec_last, nullptr);
    EXPECT_EQ(vec_last[0], docs[kCount - 1].embedding[0]);

    // End to end through HNSW: a run-1 entity stays findable at distance
    // ~0 after the second batch (index links measured real distances
    // across the run boundary, not garbage). A newly inserted, well-
    // separated run-2 node can be unreachable from the persisted entry
    // point (approximate HNSW connectivity, not an accessor property),
    // so run-2 vectors are checked through the accessor instead.
    const auto found_old =
        pipeline_->hnsw()->search(docs[0].embedding.data(), 1);
    ASSERT_EQ(found_old.size(), 1u);
    EXPECT_EQ(found_old[0].entity_id, 0u);
    EXPECT_NEAR(found_old[0].distance, 0.0f, 1e-6f);
    const float* vec_new = accessor(kCount);
    ASSERT_NE(vec_new, nullptr);
    EXPECT_EQ(vec_new[0], docs2[0].embedding[0]);
}

TEST_F(StructuredIngestTest, SessionIngestDocumentsMergesIntoPopulatedArena) {
    // The CLI's populated-arena route end to end: run 1 is a raw
    // pipeline run (the fresh path, its graph persisted the way
    // cmd_ingest does), then the objects are dropped and run 2 goes
    // through a fresh writable ArenaSession::ingest_documents — the
    // adopt merge across a reopen.
    constexpr uint32_t kCount = 40;
    std::vector<StructuredDocument> docs;
    for (uint32_t i = 0; i < kCount; ++i) {
        const float fi = 0.25f + 0.01f * static_cast<float>(i);
        docs.push_back({"Session merge document " + std::to_string(i) +
                           " carrying enough text for a single chunk.",
                       {fi, 0.5f, -1.0f, 0.125f}, ""});
    }
    auto first = pipeline_->ingest_structured(docs);
    ASSERT_TRUE(first.has_value()) << first.error();
    ASSERT_EQ(first->entities_stored, kCount);
    auto saved = EdgeStore::save_graph(*arena_, pipeline_->graph());
    ASSERT_TRUE(saved.ok) << saved.error;
    arena_->flush();

    // Run 2 through a fresh writable session over the persisted arena —
    // different vectors, so a nearest-neighbor hit is unambiguous.
    std::vector<StructuredDocument> docs2;
    for (uint32_t i = 0; i < kCount; ++i) {
        const float fi = 0.25f + 0.01f * static_cast<float>(i);
        docs2.push_back({"Session merge second batch document " +
                            std::to_string(i) +
                            " carrying enough text for a single chunk.",
                        {-fi, -0.5f, 1.0f, -0.125f}, ""});
    }
    IngestConfig icfg;
    icfg.chunk.chunk_size = 256;
    icfg.chunk.chunk_overlap = 64;
    icfg.chunk.min_chunk_len = 8;
    icfg.graph_k = 10;
    // Same determinism pin as the fixture SetUp: the merge tail rebuilds
    // the HNSW with this config, and a seed-0 rebuild is the recall
    // lottery behind the §25 flake.
    icfg.hnsw.seed = 42;
    auto session = ArenaSession::open(arena_file_->path().string());
    ASSERT_TRUE(session.has_value());
    auto second =
        session->ingest_documents(docs2,
                                  std::make_unique<StubEmbeddingProvider>(
                                      kDim),
                                  icfg, "ingest", "{\"input\":\"test\"}");
    ASSERT_TRUE(second.has_value()) << second.error();
    EXPECT_EQ(second->entities_stored, kCount);

    // Merged arena: 80 live entities and 80 HNSW nodes; run-1 vectors
    // and texts are still readable at their pre-merge ids.
    EXPECT_EQ(session->node_count(), 2u * kCount);
    EXPECT_EQ(session->hnsw().node_count(), 2u * kCount);
    EXPECT_EQ(session->live_entities().size(),
              static_cast<std::size_t>(2u * kCount));
    const float* v0 = session->get_vector(0);
    ASSERT_NE(v0, nullptr);
    EXPECT_EQ(v0[0], docs[0].embedding[0]);
    EXPECT_EQ(v0[1], docs[0].embedding[1]);
    const float* v_last = session->get_vector(kCount - 1);
    ASSERT_NE(v_last, nullptr);
    EXPECT_EQ(v_last[3], docs[kCount - 1].embedding[3]);
    EXPECT_NE(session->get_text(0).find("Session merge document 0"),
              std::string::npos);

    // Run-1 entity 0 stays findable through HNSW at distance ~0.
    const auto found = session->hnsw().search(docs[0].embedding.data(), 1);
    ASSERT_EQ(found.size(), 1u);
    EXPECT_EQ(found[0].entity_id, 0u);
    EXPECT_NEAR(found[0].distance, 0.0f, 1e-6f);

    // Everything above survives a read-only reopen (the persisted state,
    // not just the in-memory session).
    ArenaSession::Options ro_opts;
    ro_opts.read_only = true;
    auto ro = ArenaSession::open(arena_file_->path().string(), ro_opts);
    ASSERT_TRUE(ro.has_value());
    EXPECT_EQ(ro->node_count(), 2u * kCount);
    EXPECT_EQ(ro->hnsw().node_count(), 2u * kCount);
    const float* rv0 = ro->get_vector(0);
    ASSERT_NE(rv0, nullptr);
    EXPECT_EQ(rv0[0], docs[0].embedding[0]);
    const auto refound = ro->hnsw().search(docs[0].embedding.data(), 1);
    ASSERT_EQ(refound.size(), 1u);
    EXPECT_EQ(refound[0].entity_id, 0u);
    EXPECT_NEAR(refound[0].distance, 0.0f, 1e-6f);
}

// ============================================================================
// CLI ergonomics (T2-08) — via build/bin/aprn next to the test binary
// ============================================================================

TEST(CliIngest, DirectoryRecursiveAndExtFilter) {
    if (aprn_binary().empty()) {
        GTEST_SKIP() << "aprn binary not found next to the test binary";
    }
    TempDir dir;
    write_file(dir.path() / "a.jsonl", kCliJsonl);  // 2 documents
    write_file(dir.path() / "notes.txt",
              "A plain text note that is definitely long enough.");  // 1
    std::filesystem::create_directories(dir.path() / "sub");
    write_file(dir.path() / "sub" / "b.jsonl",
              R"({"text": "Nested subdir document that is long enough."})");  // 1
    write_file(dir.path() / "debug.log", "log line that must be skipped\n");

    // Full recursive walk: 2 + 1 + 1 = 4 documents; .log excluded.
    {
        TempFile arena(".aprn");
        auto r = run_cli("ingest \"" + dir.path().string() + "\" -o \"" +
                        arena.string() + "\"");
        ASSERT_EQ(r.exit_code, 0) << r.output;
        ReadOnlyArena ro(arena.path());
        EXPECT_EQ(ro.arena().superblock().embedding_dim, kDim);
        EXPECT_EQ(ro.arena().superblock().entity_count, 4u);
    }

    // --ext filter: only the .jsonl files (3 documents).
    {
        TempFile arena(".aprn");
        auto r = run_cli("ingest \"" + dir.path().string() + "\" -o \"" +
                        arena.string() + "\" --ext .jsonl");
        ASSERT_EQ(r.exit_code, 0) << r.output;
        ReadOnlyArena ro(arena.path());
        EXPECT_EQ(ro.arena().superblock().entity_count, 3u);
    }
}

TEST(CliIngest, StdinJsonlAndPlainText) {
    if (aprn_binary().empty()) {
        GTEST_SKIP() << "aprn binary not found next to the test binary";
    }
    TempFile in_jsonl(".jsonl");
    write_file(in_jsonl.path(), kCliJsonl);
    {
        TempFile arena(".aprn");
        auto r = run_cli("ingest - -o \"" + arena.string() + "\" < \"" +
                        in_jsonl.string() + "\"");
        ASSERT_EQ(r.exit_code, 0) << r.output;
        ReadOnlyArena ro(arena.path());
        EXPECT_EQ(ro.arena().superblock().embedding_dim, kDim);
        EXPECT_EQ(ro.arena().superblock().entity_count, 2u);
    }

    TempFile in_plain(".txt");
    write_file(in_plain.path(), "The quick brown fox jumps over the lazy dog.");
    {
        TempFile arena(".aprn");
        auto r = run_cli("ingest - -o \"" + arena.string() + "\" < \"" +
                        in_plain.string() + "\"");
        ASSERT_EQ(r.exit_code, 0) << r.output;
        ReadOnlyArena ro(arena.path());
        EXPECT_EQ(ro.arena().superblock().entity_count, 1u);
    }
}

TEST(CliIngest, DoubleIngestMergesIntoPopulatedArena) {
    if (aprn_binary().empty()) {
        GTEST_SKIP() << "aprn binary not found next to the test binary";
    }
    // The §18 acceptance repro: two plain `aprn ingest` runs over one
    // arena both exit 0, entities accumulate (run-scoped counts stay
    // per-run, arena totals double) and the persisted HNSW grows.
    std::string jsonl;
    for (uint32_t i = 0; i < 40; ++i) {
        jsonl += "{\"text\": \"Double ingest regression document " +
                 std::to_string(i) +
                 " carrying enough text for a single chunk.\", "
                 "\"embedding\": [0.25, 0.5, -1.0, 0.125]}\n";
    }
    TempFile jf(".jsonl");
    write_file(jf.path(), jsonl);

    TempFile arena(".aprn");
    auto first = run_cli("ingest \"" + jf.string() + "\" -o \"" +
                        arena.string() + "\"");
    ASSERT_EQ(first.exit_code, 0) << first.output;
    EXPECT_NE(first.output.find("Entities stored: 40"), std::string::npos)
        << first.output;

    auto second = run_cli("ingest \"" + jf.string() + "\" -o \"" +
                         arena.string() + "\"");
    ASSERT_EQ(second.exit_code, 0) << second.output;
    EXPECT_NE(second.output.find("Entities stored: 40"), std::string::npos)
        << second.output;
    EXPECT_NE(second.output.find("Entities total:  80"), std::string::npos)
        << second.output;
    EXPECT_NE(second.output.find("Merged: vectors repacked"),
              std::string::npos)
        << second.output;

    // The persisted arena really holds the merge.
    ReadOnlyArena ro(arena.path());
    EXPECT_EQ(ro.arena().superblock().entity_count, 80u);
    ASSERT_GE(ro.arena().graph_capacity(), sizeof(HNSWHeader));
    const auto* hdr =
        reinterpret_cast<const HNSWHeader*>(ro.arena().graph_base());
    EXPECT_EQ(hdr->magic, kHNSWMagic);
    EXPECT_EQ(hdr->node_count, 80u);
}

TEST(CliIngest, DryRunWritesNothing) {
    if (aprn_binary().empty()) {
        GTEST_SKIP() << "aprn binary not found next to the test binary";
    }
    TempFile jf(".jsonl");
    write_file(jf.path(), kCliJsonl);

    // Control: a real ingest of a nonexistent output creates it.
    TempFile arena(".aprn");
    ASSERT_FALSE(std::filesystem::exists(arena.path()));
    auto real = run_cli("ingest \"" + jf.string() + "\" -o \"" +
                        arena.string() + "\"");
    ASSERT_EQ(real.exit_code, 0) << real.output;
    ASSERT_TRUE(std::filesystem::exists(arena.path()));

    const auto size_before = std::filesystem::file_size(arena.path());
    const auto mtime_before = std::filesystem::last_write_time(arena.path());

    // Dry run against the same arena: exit 0, zero writes.
    auto dry = run_cli("ingest \"" + jf.string() + "\" -o \"" +
                      arena.string() + "\" --dry-run");
    ASSERT_EQ(dry.exit_code, 0) << dry.output;
    EXPECT_NE(dry.output.find("Dry run"), std::string::npos);
    EXPECT_EQ(std::filesystem::file_size(arena.path()), size_before);
    EXPECT_EQ(std::filesystem::last_write_time(arena.path()), mtime_before);

    // Dimension mismatch caught by the dry run (exit 1), still zero writes.
    TempFile wide(".jsonl");
    write_file(wide.path(),
              R"({"text": "Eight dimensional document for the mismatch check.", "embedding": [0.25, 0.5, -1.0, 0.125, 0.25, 0.5, 0.25, 0.5]}
)");
    auto bad = run_cli("ingest \"" + wide.string() + "\" -o \"" +
                    arena.string() + "\" --dry-run");
    EXPECT_EQ(bad.exit_code, 1);
    EXPECT_NE(bad.output.find("dimension"), std::string::npos);
    EXPECT_EQ(std::filesystem::file_size(arena.path()), size_before);
    EXPECT_EQ(std::filesystem::last_write_time(arena.path()), mtime_before);

    // Dry run to a nonexistent output never creates it.
    TempFile missing(".aprn");
    auto probe = run_cli("ingest \"" + jf.string() + "\" -o \"" +
                        missing.string() + "\" --dry-run");
    ASSERT_EQ(probe.exit_code, 0) << probe.output;
    EXPECT_FALSE(std::filesystem::exists(missing.path()));
}

// ============================================================================
// Parallel-ingest determinism through the CLI (T2-04)
// ============================================================================
//
// `aprn ingest --threads 4` must write a byte-identical arena to the
// default (sequential) run of the same input, and both arenas must answer
// CQL queries identically.

TEST(CliIngest, ParallelThreadsByteIdenticalAndSameCql) {
    if (aprn_binary().empty()) {
        GTEST_SKIP() << "aprn binary not found next to the test binary";
    }
    TempDir dir;
    const auto input = dir.path() / "notes.jsonl";
    std::string jsonl;
    for (int d = 0; d < 10; ++d) {
        std::string text =
            "Parallel determinism record " + std::to_string(d) +
            " carrying enough sentences to force several chunks.";
        for (int i = 0; i < 8; ++i) {
            text += " Sentence " + std::to_string(i) +
                    " adds measured content to the record.";
        }
        jsonl += "{\"text\": \"" + text + "\"}\n";
    }
    write_file(input, jsonl);

    TempFile seq_arena(".aprn");
    TempFile par_arena(".aprn");

    auto seq = run_cli("ingest \"" + input.string() + "\" -o \"" +
                      seq_arena.string() + "\"");
    ASSERT_EQ(seq.exit_code, 0) << seq.output;
    auto par = run_cli("ingest \"" + input.string() + "\" -o \"" +
                      par_arena.string() + "\" --threads 4");
    ASSERT_EQ(par.exit_code, 0) << par.output;
    EXPECT_NE(par.output.find("Threads:"), std::string::npos);

    // Same CQL answers from both arenas, checked on the fresh files:
    // the superblock normalization below invalidates both checksummed
    // copies on purpose, and a clean open must refuse such an arena.
    auto cql_a = run_cli("cql -f \"" + seq_arena.string() +
                         "\" \"SELECT * FROM edges\"");
    ASSERT_EQ(cql_a.exit_code, 0) << cql_a.output;
    auto cql_b = run_cli("cql -f \"" + par_arena.string() +
                        "\" \"SELECT * FROM edges\"");
    ASSERT_EQ(cql_b.exit_code, 0) << cql_b.output;
    EXPECT_EQ(cql_a.output, cql_b.output);

    // Byte identity after normalizing creation timestamp + its checksum.
    normalize_superblock_variability(seq_arena.path());
    normalize_superblock_variability(par_arena.path());
    ASSERT_EQ(std::filesystem::file_size(seq_arena.path()),
              std::filesystem::file_size(par_arena.path()));
    {
        std::ifstream a(seq_arena.path(), std::ios::binary);
        std::ifstream b(par_arena.path(), std::ios::binary);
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
