// tests/test_lineage.cpp
// ============================================================================
// Apeiron — identity digests, Unicode-safe chunking and ingest lineage
// (spec v1.1 ID-01, ID-02, ING-02, T07)
// ============================================================================
//
// T07: "Unicode reconstruction, traceable source spans, missing and
// reordered batches."
//   - SHA-256 matches FIPS 180-4 vectors; ID-01 framing separates missing,
//     empty and null and pins field boundaries.
//   - Chunks over mixed scripts (CJK without spaces, combining marks, ZWJ
//     emoji, flags) are valid UTF-8, never split a cluster, cover every
//     byte, overlap or touch, and strictly advance — for many sizes.
//   - Every ingested passage cites its source file and byte range; the
//     source bytes in that range are exactly the arena text.
//   - Passage keys depend on content only: ingesting sources in another
//     order, or without one of them, gives the same keys for the rest.
//   - A missing companion reports unknown; changed arena text reports
//     stale; a changed or deleted source file is detected on request.
// ============================================================================

#include "apeiron/ArenaSession.hpp"
#include "apeiron/core/Digest.hpp"
#include "apeiron/core/EdgeStore.hpp"
#include "apeiron/core/HyperArena.hpp"
#include "apeiron/systems/Curation.hpp"
#include "apeiron/systems/Ingest.hpp"
#include "apeiron/systems/Lineage.hpp"

#include "test_helpers.hpp"

#include <gtest/gtest.h>

#include <filesystem>
#include <fstream>
#include <map>
#include <memory>
#include <random>
#include <set>
#include <span>
#include <sstream>
#include <string>
#include <vector>

using namespace apeiron;
using apeiron::test::TempFile;

namespace {

std::string hex_of(std::string_view s) { return core::to_hex(core::Sha256::of(s)); }

/// Strict UTF-8 validation (no overlongs, no surrogates, max U+10FFFF).
bool valid_utf8(std::string_view s)
{
    std::size_t i = 0;
    while (i < s.size()) {
        const auto b = static_cast<unsigned char>(s[i]);
        std::size_t len = 0;
        char32_t cp = 0, min = 0;
        if (b < 0x80) { ++i; continue; }
        if ((b & 0xE0) == 0xC0) { len = 2; cp = b & 0x1F; min = 0x80; }
        else if ((b & 0xF0) == 0xE0) { len = 3; cp = b & 0x0F; min = 0x800; }
        else if ((b & 0xF8) == 0xF0) { len = 4; cp = b & 0x07; min = 0x10000; }
        else return false;
        if (i + len > s.size()) return false;
        for (std::size_t k = 1; k < len; ++k) {
            const auto c = static_cast<unsigned char>(s[i + k]);
            if ((c & 0xC0) != 0x80) return false;
            cp = (cp << 6) | (c & 0x3F);
        }
        if (cp < min || cp > 0x10FFFF || (cp >= 0xD800 && cp <= 0xDFFF)) return false;
        i += len;
    }
    return true;
}

/// Mixed-script text whose clusters are all multi-byte or attached.
std::string mixed_text(uint32_t seed, int pieces)
{
    static const std::vector<std::string> kParts = {
        "東京都の天気は晴れです",            // CJK, no spaces
        "e\xCC\x81tude ",                     // e + combining acute
        "\xF0\x9F\x91\xA8\xE2\x80\x8D\xF0\x9F\x91\xA9\xE2\x80\x8D\xF0\x9F\x91\xA7",  // family ZWJ
        "\xF0\x9F\x87\xA7\xF0\x9F\x87\xB7",   // flag BR
        "\xF0\x9F\x91\x8D\xF0\x9F\x8F\xBD",   // thumbs up + skin tone
        "naïve café ",
        "plain words ",
        "\xD8\xA7\xD9\x84\xD8\xB3\xD9\x84\xD8\xA7\xD9\x85",  // Arabic
    };
    std::mt19937 rng(seed);
    std::string out;
    for (int i = 0; i < pieces; ++i) out += kParts[rng() % kParts.size()];
    return out;
}

/// Positions inside a cluster the chunker must never cut at.
std::set<std::size_t> forbidden_cuts(std::string_view t)
{
    std::set<std::size_t> out;
    for (std::size_t p = 1; p < t.size(); ++p) {
        const auto b = static_cast<unsigned char>(t[p]);
        if ((b & 0xC0) == 0x80) out.insert(p);                   // inside a code point
        if (t.substr(p, 2) == "\xCC\x81") out.insert(p);          // before U+0301
        if (t.substr(p, 3) == "\xE2\x80\x8D") out.insert(p);      // before ZWJ
        if (p >= 3 && t.substr(p - 3, 3) == "\xE2\x80\x8D") out.insert(p);  // after ZWJ
        if (t.substr(p, 4) == "\xF0\x9F\x8F\xBD") out.insert(p);  // before skin tone
        if (p >= 4 && t.substr(p, 3) == "\xF0\x9F\x87" && t.substr(p - 4, 3) == "\xF0\x9F\x87") {
            // Between flag halves: regional indicators pair from the start
            // of their run (UAX #29 GB12/13), so an odd count before p
            // means p splits a flag; between two whole flags is a boundary.
            std::size_t run = 0;
            for (std::size_t q = p; q >= 4 && t.substr(q - 4, 3) == "\xF0\x9F\x87"; q -= 4) ++run;
            if (run % 2 == 1) out.insert(p);
        }
    }
    return out;
}

} // namespace

// ---- Digests ------------------------------------------------------------------

TEST(Digest, Sha256MatchesFipsVectors)
{
    EXPECT_EQ(hex_of(""), "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
    EXPECT_EQ(hex_of("abc"), "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
    EXPECT_EQ(hex_of("abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq"),
              "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1");
    EXPECT_EQ(hex_of(std::string(1000000, 'a')),
              "cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0");

    // Incremental updates in uneven pieces equal the one-shot digest.
    const std::string text = mixed_text(5, 200);
    core::Sha256 h;
    for (std::size_t i = 0, step = 1; i < text.size(); i += step, step = step % 97 + 13) {
        h.update(std::string_view(text).substr(i, step));
    }
    EXPECT_EQ(core::to_hex(h.finish()), hex_of(text));
}

TEST(Digest, HardwareAndPortableBlockFunctionsAgree)
{
    // Both block functions on the FIPS vectors and on pseudo-random inputs
    // of every length around the block and padding boundaries.
    std::string data(4096 + 129, '\0');
    uint64_t x = 0x9e3779b97f4a7c15ull;
    for (auto& c : data) {
        x ^= x << 13; x ^= x >> 7; x ^= x << 17;
        c = static_cast<char>(x);
    }
    std::vector<std::string> inputs = {"", "abc", std::string(1000000, 'a')};
    for (std::size_t len : {1u, 55u, 56u, 63u, 64u, 65u, 119u, 128u, 1000u, 4096u + 129u})
        inputs.push_back(data.substr(0, len));
    std::vector<std::string> fast;
    for (const auto& in : inputs) fast.push_back(hex_of(in));
    core::Sha256::force_portable(true);
    EXPECT_FALSE(core::Sha256::hardware_accelerated());
    for (std::size_t i = 0; i < inputs.size(); ++i)
        EXPECT_EQ(hex_of(inputs[i]), fast[i]) << "length " << inputs[i].size();
    EXPECT_EQ(hex_of("abc"), "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
    core::Sha256::force_portable(false);
    // Uneven incremental updates take both the buffered and the bulk path.
    core::Sha256 h;
    for (std::size_t i = 0, step = 1; i < data.size(); i += step, step = step * 3 % 257 + 1)
        h.update(std::string_view(data).substr(i, step));
    EXPECT_EQ(core::to_hex(h.finish()), hex_of(data));
    RecordProperty("sha_ni", core::Sha256::hardware_accelerated() ? "yes" : "no");
#if defined(__linux__) && defined(__x86_64__)
    // A CPU that reports the SHA extensions gets the hardware path.
    std::ifstream cpuinfo("/proc/cpuinfo");
    std::string line;
    bool has_sha = false, has_sse41 = false, has_ssse3 = false;
    while (std::getline(cpuinfo, line)) {
        if (line.rfind("flags", 0) != 0) continue;
        has_sha = line.find(" sha_ni") != std::string::npos;
        has_sse41 = line.find(" sse4_1") != std::string::npos;
        has_ssse3 = line.find(" ssse3") != std::string::npos;
        break;
    }
    if (has_sha && has_sse41 && has_ssse3) { EXPECT_TRUE(core::Sha256::hardware_accelerated()); }
#endif
}

TEST(Digest, FramingSeparatesMissingEmptyNullAndBoundaries)
{
    const auto key = [](auto&& fill) {
        core::FramedDigest d("aprn/test/1");
        fill(d);
        return core::to_hex(d.finish());
    };
    const auto missing = key([](core::FramedDigest& d) { d.missing(); });
    const auto empty = key([](core::FramedDigest& d) { d.bytes(""); });
    const auto null = key([](core::FramedDigest& d) { d.null(); });
    EXPECT_NE(missing, empty);
    EXPECT_NE(empty, null);
    EXPECT_NE(missing, null);
    EXPECT_NE(key([](core::FramedDigest& d) { d.bytes("ab").bytes("c"); }),
              key([](core::FramedDigest& d) { d.bytes("a").bytes("bc"); }));
    EXPECT_NE(key([](core::FramedDigest& d) { d.u64(1); }),
              key([](core::FramedDigest& d) { d.bytes(std::string("\x01", 1)); }));
    core::FramedDigest other("aprn/other/1");
    EXPECT_NE(core::to_hex(other.missing().finish()), missing);
}

// ---- Chunking (ING-02, T07 Unicode reconstruction) ------------------------------

TEST(UnicodeChunking, ChunksAreWholeClustersThatCoverTheText)
{
    for (uint32_t seed = 1; seed <= 12; ++seed) {
        const std::string text = mixed_text(seed, 60 + static_cast<int>(seed) * 7);
        ASSERT_TRUE(valid_utf8(text));
        const auto forbidden = forbidden_cuts(text);
        for (uint32_t size : {7u, 16u, 33u, 64u, 200u}) {
            for (uint32_t overlap : {0u, 3u, size / 2}) {
                SCOPED_TRACE("seed " + std::to_string(seed) + " size " + std::to_string(size) +
                             " overlap " + std::to_string(overlap));
                systems::DocumentChunker chunker(
                    {.chunk_size = size, .chunk_overlap = overlap, .min_chunk_len = 4});
                const auto chunks = chunker.chunk(text, 3);
                ASSERT_FALSE(chunks.empty());
                EXPECT_EQ(chunks.front().char_offset, 0u);
                std::size_t covered = 0;
                for (std::size_t i = 0; i < chunks.size(); ++i) {
                    const auto& c = chunks[i];
                    const std::size_t begin = c.char_offset;
                    const std::size_t end = begin + c.text.size();
                    ASSERT_TRUE(valid_utf8(c.text)) << "chunk " << i;
                    ASSERT_EQ(c.text, text.substr(begin, c.text.size()));
                    EXPECT_EQ(forbidden.count(begin), 0u) << "starts inside a cluster at " << begin;
                    EXPECT_EQ(forbidden.count(end), 0u) << "ends inside a cluster at " << end;
                    EXPECT_LE(begin, covered) << "gap before chunk " << i;
                    if (i > 0) {
                        EXPECT_GT(begin, chunks[i - 1].char_offset);
                    }
                    EXPECT_EQ(c.chunk_index, i);
                    EXPECT_EQ(c.source_index, 3u);
                    covered = std::max(covered, end);
                }
                EXPECT_EQ(covered, text.size());
            }
        }
    }
}

TEST(UnicodeChunking, ShortPiecesAreNeverDropped)
{
    // chunk_size below min_chunk_len used to drop every interior chunk.
    systems::DocumentChunker chunker({.chunk_size = 10, .chunk_overlap = 0, .min_chunk_len = 32});
    const std::string text(95, 'x');
    const auto chunks = chunker.chunk(text);
    std::string joined;
    for (const auto& c : chunks) joined += c.text;
    EXPECT_EQ(joined, text);
}

TEST(UnicodeChunking, AnOversizedClusterIsKeptWhole)
{
    // A 25-byte ZWJ family with chunk_size 8: one chunk holds it whole.
    const std::string family =
        "\xF0\x9F\x91\xA8\xE2\x80\x8D\xF0\x9F\x91\xA9\xE2\x80\x8D\xF0\x9F\x91\xA7";
    systems::DocumentChunker chunker({.chunk_size = 8, .chunk_overlap = 2, .min_chunk_len = 1});
    const auto chunks = chunker.chunk(family + "ab");
    ASSERT_GE(chunks.size(), 1u);
    EXPECT_EQ(chunks.front().text.substr(0, family.size()), family);
}

// ---- Lineage (ID-01, ID-02, T07) ------------------------------------------------

namespace {

constexpr uint32_t kDim = 8;

/// A top-level scalar of a lineage line (no escapes in these values).
std::string json_field(const std::string& line, const std::string& key)
{
    const std::string needle = "\"" + key + "\":";
    const auto at = line.find(needle);
    if (at == std::string::npos) return {};
    auto start = at + needle.size();
    if (line[start] == '"') {
        ++start;
        return line.substr(start, line.find('"', start) - start);
    }
    return line.substr(start, line.find_first_of(",}", start) - start);
}

struct Ingested {
    std::map<std::string, std::vector<std::string>> keys_by_source;  ///< label -> passage keys
};

/// Ingest `files` in order (one run each) into `arena`.
Ingested ingest(const std::filesystem::path& arena_path, const std::vector<std::filesystem::path>& files)
{
    core::ArenaOptions opts;
    opts.path = arena_path;
    opts.size_mb = 8;
    opts.entity_capacity = 2048;
    {
        core::HyperArena arena(opts);
        for (const auto& f : files) {
            systems::IngestConfig cfg;
            cfg.chunk = {.chunk_size = 48, .chunk_overlap = 8, .min_chunk_len = 8};
            cfg.build_graph = true;
            cfg.graph_k = 3;
            cfg.hnsw.dim = kDim;
            systems::IngestPipeline pipeline(
                arena, std::make_unique<systems::StubEmbeddingProvider>(kDim, 1), cfg);
            auto r = pipeline.ingest_file(f);
            EXPECT_TRUE(r.has_value()) << (r ? "" : r.error());
            EXPECT_EQ(r->lineage_run.size(), 64u);
            arena.flush();
        }
    }
    Ingested out;
    std::ifstream in(systems::lineage_path(arena_path));
    std::string line;
    std::map<std::string, std::string> label_of;  // run/index -> label
    while (std::getline(in, line)) {
        const auto kind = json_field(line, "kind");
        if (kind == "source") {
            label_of[json_field(line, "run") + "/" + json_field(line, "index")] =
                json_field(line, "label");
        } else if (kind == "passage") {
            const auto key = json_field(line, "run") + "/" + json_field(line, "source");
            out.keys_by_source[label_of.at(key)].push_back(json_field(line, "passage"));
        }
    }
    return out;
}

} // namespace

class LineageTest : public ::testing::Test {
protected:
    void SetUp() override
    {
        for (int i = 0; i < 3; ++i) {
            auto f = std::make_unique<TempFile>(".txt");
            std::ofstream(f->path(), std::ios::binary) << mixed_text(40 + static_cast<uint32_t>(i), 50);
            files_.push_back(std::move(f));
        }
    }

    std::filesystem::path file(int i) const { return files_[static_cast<std::size_t>(i)]->path(); }

    std::vector<std::unique_ptr<TempFile>> files_;
    TempFile arena_a_;
    TempFile arena_b_;
};

TEST_F(LineageTest, EveryPassageCitesItsSourceBytes)
{
    ingest(arena_a_.path(), {file(0), file(1)});
    ArenaSession::Options opts;
    opts.read_only = true;
    auto session = ArenaSession::open(arena_a_.string(), opts);
    ASSERT_TRUE(session.has_value());
    const auto index = systems::LineageIndex::load(arena_a_.path());
    ASSERT_TRUE(index.present());
    EXPECT_EQ(index.runs(), 2u);
    EXPECT_EQ(index.skipped_lines(), 0u);

    std::size_t cited = 0;
    for (EntityId eid : session->live_entities()) {
        const std::string text = session->get_text(*session->node_of(eid));
        const auto c = systems::cite(index, eid, text, /*check_source=*/true);
        ASSERT_EQ(c.status, systems::Citation::Status::Verified) << c.detail;
        ASSERT_TRUE(c.source && c.passage);
        EXPECT_EQ(c.source->format, "plain");
        EXPECT_EQ(c.source_check, "matches");
        // Reconstruction: the cited byte range of the source file is the text.
        std::ifstream in(c.source->label, std::ios::binary);
        const std::string bytes((std::istreambuf_iterator<char>(in)), {});
        ASSERT_LE(c.passage->end, bytes.size());
        EXPECT_EQ(bytes.substr(c.passage->begin, c.passage->end - c.passage->begin), text);
        EXPECT_EQ(c.passage->passage,
                  systems::passage_key(hex_of(bytes), c.passage->begin, c.passage->end, hex_of(text)));
        ++cited;
    }
    EXPECT_EQ(cited, session->live_entities().size());
}

TEST_F(LineageTest, PassageKeysIgnoreOrderAndMissingSources)
{
    const auto a = ingest(arena_a_.path(), {file(0), file(1), file(2)});
    const auto b = ingest(arena_b_.path(), {file(2), file(0)});  // reordered, file 1 missing
    for (int i : {0, 2}) {
        const auto label = file(i).string();
        ASSERT_TRUE(a.keys_by_source.count(label));
        EXPECT_EQ(a.keys_by_source.at(label), b.keys_by_source.at(label)) << label;
    }
    EXPECT_EQ(b.keys_by_source.count(file(1).string()), 0u);
}

TEST_F(LineageTest, UnknownStaleAndChangedSourcesAreReported)
{
    ingest(arena_a_.path(), {file(0)});
    const auto index = systems::LineageIndex::load(arena_a_.path());
    const auto* p = index.find(0);
    ASSERT_NE(p, nullptr);

    EXPECT_EQ(systems::cite(index, 0, "different text").status, systems::Citation::Status::Stale);
    EXPECT_EQ(systems::cite(index, 999, "").status, systems::Citation::Status::Unknown);

    std::ofstream(file(0), std::ios::app) << "edited";
    EXPECT_EQ(systems::cite(index, 0, "x", true).source_check, "changed");
    std::filesystem::remove(file(0));
    EXPECT_EQ(systems::cite(index, 0, "x", true).source_check, "missing");

    // Losing the companion loses citations, never the arena.
    std::filesystem::remove(systems::lineage_path(arena_a_.path()));
    const auto gone = systems::LineageIndex::load(arena_a_.path());
    EXPECT_FALSE(gone.present());
    const auto c = systems::cite(gone, 0, "x");
    EXPECT_EQ(c.status, systems::Citation::Status::Unknown);
    EXPECT_NE(systems::citation_json(0, c).find("\"status\":\"unknown\""), std::string::npos);
    ArenaSession::Options opts;
    opts.read_only = true;
    EXPECT_TRUE(ArenaSession::open(arena_a_.string(), opts).has_value());
}

// ---------------------------------------------------------------------------
// ING-01: all-or-nothing by default; partial mode keeps a rejection ledger
// ---------------------------------------------------------------------------

namespace {

void write_jsonl_with_bad_line(const std::filesystem::path& p)
{
    std::ofstream(p, std::ios::binary)
        << "{\"text\":\"the first record has plenty of text in it\"}\n"
        << "{\"title\":\"no text here\"}\n"
        << "\n"
        << "{\"text\":\"the third record also has plenty of text\"}\n";
}

std::vector<std::string> lineage_lines(const std::filesystem::path& arena_path)
{
    std::vector<std::string> out;
    std::ifstream in(systems::lineage_path(arena_path));
    for (std::string line; std::getline(in, line);) out.push_back(line);
    return out;
}

}  // namespace

TEST(IngestRejections, ReaderIsAllOrNothingByDefault)
{
    TempFile input(".jsonl");
    write_jsonl_with_bad_line(input.path());
    auto all = systems::read_structured_documents(input.path(), systems::InputFormat::JSONL);
    ASSERT_FALSE(all.has_value());
    EXPECT_NE(all.error().find("line 2: not a JSON record with a text field"), std::string::npos)
        << all.error();
    EXPECT_NE(all.error().find("nothing was ingested"), std::string::npos);

    std::vector<systems::IngestRejection> rejected;
    auto some = systems::read_structured_documents(input.path(), systems::InputFormat::JSONL, {},
                                                   &rejected);
    ASSERT_TRUE(some.has_value()) << some.error();
    EXPECT_EQ(some->size(), 2u);  // the blank line is not a row
    ASSERT_EQ(rejected.size(), 1u);
    EXPECT_EQ(rejected[0].key, "line 2");
    EXPECT_EQ(rejected[0].stage, "read");
    EXPECT_EQ(rejected[0].source, input.path().string());
}

// A CSV metadata cell that is not UTF-8 cannot be stored as JSON. It used to
// throw out of the reader and abort `aprn ingest`; now the row is a
// rejection like a JSONL line that is not a record.
TEST(IngestRejections, ACsvRowWithNonUtf8MetadataIsRejectedNotFatal)
{
    TempFile input(".csv");
    {
        std::ofstream out(input.path(), std::ios::binary);
        out << "text,src\n"
            << "first passage,alpha\n"
            << "second passage,b\xa2\xff\n"
            << "third passage,gamma\n";
    }
    systems::FieldMapping mapping;
    mapping.from_mapping_file = true;
    mapping.text_column = "text";
    mapping.metadata_columns = {"src"};

    auto all = systems::read_structured_documents(input.path(), systems::InputFormat::CSV, mapping);
    ASSERT_FALSE(all.has_value());
    EXPECT_NE(all.error().find("line 3: a metadata cell is not valid UTF-8"), std::string::npos)
        << all.error();
    EXPECT_NE(all.error().find("nothing was ingested"), std::string::npos);

    std::vector<systems::IngestRejection> rejected;
    auto some = systems::read_structured_documents(input.path(), systems::InputFormat::CSV, mapping,
                                                   &rejected);
    ASSERT_TRUE(some.has_value()) << some.error();
    ASSERT_EQ(some->size(), 2u);
    EXPECT_EQ((*some)[1].text, "third passage");
    EXPECT_EQ((*some)[1].metadata_json, R"({"src":"gamma"})");
    ASSERT_EQ(rejected.size(), 1u);
    EXPECT_EQ(rejected[0].key, "line 3");
    EXPECT_EQ(rejected[0].stage, "read");
}

TEST(IngestRejections, DefaultRunWritesNothingPartialRunRecordsTheLedger)
{
    TempFile input(".jsonl");
    write_jsonl_with_bad_line(input.path());
    TempFile arena_file(".aprn");
    core::ArenaOptions opts;
    opts.path = arena_file.path();
    opts.size_mb = 8;
    opts.entity_capacity = 1024;
    core::HyperArena arena(opts);

    systems::IngestConfig cfg;
    cfg.hnsw.dim = kDim;
    {
        systems::IngestPipeline pipeline(
            arena, std::make_unique<systems::StubEmbeddingProvider>(kDim, 1), cfg);
        auto r = pipeline.ingest_file(input.path());
        ASSERT_FALSE(r.has_value());
        EXPECT_EQ(arena.entities().count(), 0u);
        EXPECT_TRUE(lineage_lines(arena_file.path()).empty());
    }

    cfg.partial = true;
    systems::IngestPipeline pipeline(
        arena, std::make_unique<systems::StubEmbeddingProvider>(kDim, 1), cfg);
    auto r = pipeline.ingest_file(input.path());
    ASSERT_TRUE(r.has_value()) << r.error();
    EXPECT_EQ(r->documents_read, 2u);

    const auto lines = lineage_lines(arena_file.path());
    ASSERT_FALSE(lines.empty());
    EXPECT_EQ(json_field(lines.front(), "kind"), "run");
    EXPECT_EQ(json_field(lines.front(), "partial"), "true");
    EXPECT_EQ(json_field(lines.front(), "rejected"), "1");
    std::size_t rejections = 0;
    for (const auto& line : lines) {
        if (json_field(line, "kind") != "rejection") continue;
        ++rejections;
        EXPECT_EQ(json_field(line, "run"), r->lineage_run);
        EXPECT_EQ(json_field(line, "key"), "line 2");
        EXPECT_EQ(json_field(line, "stage"), "read");
    }
    EXPECT_EQ(rejections, 1u);
}

TEST(IngestRejections, PartialRunKeyDiffersAndCompleteKeysAreUnchanged)
{
    systems::LineageRun a;
    a.provider = "stub";
    a.dim = 8;
    a.sources.push_back(systems::LineageSource{.index = 0, .label = "f", .format = "jsonl",
                                               .sha256 = "ab", .bytes = 2});
    systems::LineageRun b = a;
    systems::make_run_key(a);
    b.partial = true;
    b.rejections.push_back(systems::LineageRejection{"f", "line 2", "read", "x"});
    systems::make_run_key(b);
    EXPECT_NE(a.run, b.run);
    systems::LineageRun c = a;
    c.run.clear();
    systems::make_run_key(c);
    EXPECT_EQ(a.run, c.run);  // deterministic; the partial fields add nothing when off
}

// ---- Representation profiles (spec "Embedding profile", ING-04) -----------

namespace {

/// Same width as the stub, another encoder.
class OtherEncoder final : public systems::EmbeddingProvider {
public:
    bool embed(std::string_view text, std::span<float> out) override
    {
        for (std::size_t i = 0; i < out.size(); ++i) {
            out[i] = 0.1f * static_cast<float>((text.size() + i) % 9 + 1);
        }
        return true;
    }
    uint32_t dim() const noexcept override { return kDim; }
    std::string_view name() const noexcept override { return "OtherEncoder"; }
};

systems::RepresentationProfile profile_of(std::string producer, std::string model,
                                          std::string normalization = "l2")
{
    systems::RepresentationProfile p;
    p.producer = std::move(producer);
    p.model = std::move(model);
    p.dim = kDim;
    p.metric = "cosine";
    p.normalization = std::move(normalization);
    systems::fill_profile_id(p);
    return p;
}

void write_text(const std::filesystem::path& p, const std::string& text)
{
    std::ofstream(p, std::ios::binary) << text;
}

}  // namespace

TEST(RepresentationProfile, DriftRules)
{
    using systems::profile_drift;
    const auto stub = profile_of("StubEmbeddingProvider", "");
    EXPECT_FALSE(profile_drift(stub, stub));

    // Equal width, another encoder: refused (ING-04).
    EXPECT_TRUE(profile_drift(stub, profile_of("OtherEncoder", "", "as-produced")));

    auto wider = stub;
    wider.dim = kDim * 2;
    EXPECT_TRUE(profile_drift(stub, wider));
    auto l2 = stub;
    l2.metric = "l2";
    EXPECT_TRUE(profile_drift(stub, l2));
    // An unknown normalization matches.
    EXPECT_FALSE(profile_drift(stub, profile_of("StubEmbeddingProvider", "", "as-produced")));
    EXPECT_TRUE(profile_drift(profile_of("A", "", "l2"), profile_of("A", "", "none")));

    // The same declared model through another producer (CLI command vs a
    // Python callback) may extend the arena; another model may not.
    const auto cli = profile_of("ExternalEmbeddingProvider", "nomic-v1.5", "as-produced");
    const auto py = profile_of("CallbackEmbeddingProvider", "nomic-v1.5", "as-produced");
    EXPECT_FALSE(profile_drift(cli, py));
    EXPECT_TRUE(profile_drift(cli, profile_of("CallbackEmbeddingProvider", "bge-m3", "as-produced")));

    // A model declared on one side only is not evidence of the same model.
    EXPECT_TRUE(profile_drift(profile_of("ExternalEmbeddingProvider", "cmd:embed.py"),
                              profile_of("ExternalEmbeddingProvider", "")));

    // The id covers every field.
    EXPECT_NE(cli.id, py.id);
    EXPECT_EQ(cli.id, profile_of("ExternalEmbeddingProvider", "nomic-v1.5", "as-produced").id);
}

TEST(RepresentationProfile, AppendUnderAnotherEncoderIsRefusedBeforeAnyWrite)
{
    TempFile first(".txt");
    TempFile second(".txt");
    write_text(first.path(), "the first file talks about rivers and the sea for a while");
    write_text(second.path(), "the second file talks about mountains and snow for a while");
    TempFile arena_file(".aprn");
    core::ArenaOptions opts;
    opts.path = arena_file.path();
    opts.size_mb = 8;
    opts.entity_capacity = 1024;
    core::HyperArena arena(opts);

    systems::IngestConfig cfg;
    cfg.hnsw.dim = kDim;
    {
        systems::IngestPipeline pipeline(
            arena, std::make_unique<systems::StubEmbeddingProvider>(kDim, 1), cfg);
        ASSERT_TRUE(pipeline.ingest_file(first.path()).has_value());
    }
    const auto recorded = systems::last_recorded_run(arena_file.path());
    ASSERT_TRUE(recorded.has_value());
    ASSERT_TRUE(recorded->profile.has_value());
    EXPECT_EQ(recorded->profile->producer, "StubEmbeddingProvider");
    EXPECT_EQ(recorded->profile->metric, "cosine");
    EXPECT_EQ(recorded->profile->normalization, "l2");
    EXPECT_EQ(recorded->profile->dim, kDim);
    EXPECT_EQ(recorded->profile->id.size(), 64u);

    const auto entities = arena.entities().count();
    const auto blob_used = arena.superblock().blob_heap_used;
    const auto lines = lineage_lines(arena_file.path()).size();
    {
        systems::IngestPipeline pipeline(arena, std::make_unique<OtherEncoder>(), cfg);
        auto r = pipeline.ingest_file(second.path());
        ASSERT_FALSE(r.has_value());
        EXPECT_NE(r.error().find("representation profile drift"), std::string::npos) << r.error();
        EXPECT_NE(r.error().find("producer StubEmbeddingProvider vs OtherEncoder"),
                  std::string::npos)
            << r.error();
    }
    EXPECT_EQ(arena.entities().count(), entities);
    EXPECT_EQ(arena.superblock().blob_heap_used, blob_used);
    EXPECT_EQ(lineage_lines(arena_file.path()).size(), lines);

    // The same encoder extends it.
    systems::IngestPipeline same(
        arena, std::make_unique<systems::StubEmbeddingProvider>(kDim, 1), cfg);
    auto r = same.ingest_file(second.path());
    ASSERT_TRUE(r.has_value()) << r.error();
    EXPECT_GT(arena.entities().count(), entities);
}

TEST(RepresentationProfile, ADeclaredModelLetsAnotherProducerExtendTheArena)
{
    TempFile first(".txt");
    TempFile second(".txt");
    write_text(first.path(), "the first file talks about rivers and the sea for a while");
    write_text(second.path(), "the second file talks about mountains and snow for a while");
    TempFile arena_file(".aprn");
    core::ArenaOptions opts;
    opts.path = arena_file.path();
    opts.size_mb = 8;
    opts.entity_capacity = 1024;
    core::HyperArena arena(opts);

    systems::IngestConfig cfg;
    cfg.hnsw.dim = kDim;
    cfg.embed_model = "test/shared-model";
    {
        systems::IngestPipeline pipeline(
            arena, std::make_unique<systems::StubEmbeddingProvider>(kDim, 1), cfg);
        ASSERT_TRUE(pipeline.ingest_file(first.path()).has_value());
    }
    {
        auto other = cfg;
        other.embed_model = "test/another-model";
        systems::IngestPipeline pipeline(arena, std::make_unique<OtherEncoder>(), other);
        auto r = pipeline.ingest_file(second.path());
        ASSERT_FALSE(r.has_value());
        EXPECT_NE(r.error().find("model \"test/shared-model\" vs \"test/another-model\""),
                  std::string::npos)
            << r.error();
    }
    systems::IngestPipeline pipeline(arena, std::make_unique<OtherEncoder>(), cfg);
    auto r = pipeline.ingest_file(second.path());
    ASSERT_TRUE(r.has_value()) << r.error();
    const auto last = systems::last_recorded_run(arena_file.path());
    ASSERT_TRUE(last && last->profile);
    EXPECT_EQ(last->profile->producer, "OtherEncoder");
    EXPECT_EQ(last->profile->model, "test/shared-model");
}

TEST(RepresentationProfile, ADeclaredModelJoinsTheRunKeyAndUndeclaredKeysAreUnchanged)
{
    systems::LineageRun a;
    a.provider = "StubEmbeddingProvider";
    a.dim = 8;
    a.sources.push_back(systems::LineageSource{.index = 0, .label = "f", .format = "plain",
                                               .sha256 = "ab", .bytes = 2});
    systems::LineageRun undeclared = a;
    undeclared.profile = profile_of("StubEmbeddingProvider", "");
    systems::LineageRun declared = a;
    declared.profile = profile_of("StubEmbeddingProvider", "m1");
    systems::make_run_key(a);
    systems::make_run_key(undeclared);
    systems::make_run_key(declared);
    EXPECT_EQ(a.run, undeclared.run);
    EXPECT_NE(a.run, declared.run);
}

TEST(RepresentationProfile, RejectionRowsAreNotCountedAsMalformed)
{
    TempFile input(".jsonl");
    write_jsonl_with_bad_line(input.path());
    TempFile arena_file(".aprn");
    core::ArenaOptions opts;
    opts.path = arena_file.path();
    opts.size_mb = 8;
    opts.entity_capacity = 1024;
    {
        core::HyperArena arena(opts);
        systems::IngestConfig cfg;
        cfg.hnsw.dim = kDim;
        cfg.partial = true;
        systems::IngestPipeline pipeline(
            arena, std::make_unique<systems::StubEmbeddingProvider>(kDim, 1), cfg);
        ASSERT_TRUE(pipeline.ingest_file(input.path()).has_value());
    }
    const auto index = systems::LineageIndex::load(arena_file.path());
    EXPECT_EQ(index.runs(), 1u);
    EXPECT_EQ(index.skipped_lines(), 0u);
}

// ---- Resume checkpoints (spec ING-03) --------------------------------------

namespace {

systems::RecordedRunSources run_of(std::string key, std::vector<std::string> digests,
                                   uint32_t size = 512)
{
    systems::RecordedRunSources r;
    r.run = std::move(key);
    r.provider = "StubEmbeddingProvider";
    r.chunk_size = size;
    r.chunk_overlap = 64;
    r.min_chunk_len = 32;
    r.profile = profile_of("StubEmbeddingProvider", "");
    r.source_digests = std::move(digests);
    return r;
}

}  // namespace

TEST(ResumeCheckpoint, RecordedRunsReadTheLedger)
{
    TempFile a(".txt");
    TempFile b(".txt");
    write_text(a.path(), "the first file talks about rivers and the sea for a while");
    write_text(b.path(), "the second file talks about mountains and snow for a while");
    TempFile arena_file(".aprn");
    core::ArenaOptions opts;
    opts.path = arena_file.path();
    opts.size_mb = 8;
    opts.entity_capacity = 1024;
    core::HyperArena arena(opts);
    systems::IngestConfig cfg;
    cfg.hnsw.dim = kDim;
    for (const auto* f : {&a, &b}) {
        systems::IngestPipeline pipeline(
            arena, std::make_unique<systems::StubEmbeddingProvider>(kDim, 1), cfg);
        ASSERT_TRUE(pipeline.ingest_file(f->path()).has_value());
    }
    const auto runs = systems::recorded_runs(arena_file.path());
    ASSERT_EQ(runs.size(), 2u);
    EXPECT_EQ(runs[0].chunk_size, cfg.chunk.chunk_size);
    EXPECT_EQ(runs[0].chunk_overlap, cfg.chunk.chunk_overlap);
    ASSERT_TRUE(runs[1].profile.has_value());
    ASSERT_EQ(runs[0].source_digests.size(), 1u);
    EXPECT_EQ(runs[0].source_digests[0],
              hex_of("the first file talks about rivers and the sea for a while"));

    // The run's own profile resumes cleanly: both sources are receipts.
    systems::StubEmbeddingProvider stub(kDim, 1);
    const auto plan = systems::plan_resume(
        runs, cfg.chunk.chunk_size, cfg.chunk.chunk_overlap, cfg.chunk.min_chunk_len,
        systems::representation_profile(stub, cfg),
        {runs[1].source_digests[0], runs[0].source_digests[0], hex_of("new")});
    EXPECT_TRUE(plan.refusal.empty()) << plan.refusal;
    EXPECT_EQ(plan.skipped, 2u);
    EXPECT_EQ(plan.skip, (std::vector<bool>{true, true, false}));
    EXPECT_EQ(plan.receipts, (std::vector<std::string>{runs[0].run, runs[1].run}));
}

TEST(ResumeCheckpoint, ChangedIdentityRefusesAndOnlyCompatibleRunsCount)
{
    const auto stub = profile_of("StubEmbeddingProvider", "");
    // Chunker changed since the last run: refused.
    auto plan = systems::plan_resume({run_of("r1", {"d1"})}, 256, 64, 32, stub, {"d1"});
    EXPECT_NE(plan.refusal.find("chunker size/overlap/min 512/64/32 vs 256/64/32"),
              std::string::npos)
        << plan.refusal;
    // Provider identity changed: refused.
    plan = systems::plan_resume({run_of("r1", {"d1"})}, 512, 64, 32,
                                profile_of("OtherEncoder", "", "as-produced"), {"d1"});
    EXPECT_NE(plan.refusal.find("producer StubEmbeddingProvider vs OtherEncoder"),
              std::string::npos)
        << plan.refusal;
    // An earlier run under another chunker does not vouch for its sources.
    plan = systems::plan_resume({run_of("old", {"d1"}, 256), run_of("r2", {"d2"})}, 512, 64,
                                32, stub, {"d1", "d2"});
    EXPECT_TRUE(plan.refusal.empty());
    EXPECT_EQ(plan.skip, (std::vector<bool>{false, true}));
    EXPECT_EQ(plan.receipts, (std::vector<std::string>{"r2"}));
    // No ledger: nothing to resume, nothing skipped.
    plan = systems::plan_resume({}, 512, 64, 32, stub, {"d1"});
    EXPECT_TRUE(plan.refusal.empty());
    EXPECT_EQ(plan.skipped, 0u);
}

// ---- Source revisions (review 7fea3c6 finding 05; ID-01, ING-03) ----------

TEST(SourceRevision, CoversFieldsAndVectorsNotKeyOrder)
{
    const std::string text = "a note about the river";
    // Text only: the text digest, so older ledgers still match.
    EXPECT_EQ(systems::source_revision(text, "", {}), hex_of(text));
    const auto y2020 = systems::source_revision(text, R"({"year":2020,"site":"a"})", {});
    EXPECT_NE(y2020, hex_of(text));
    EXPECT_EQ(systems::source_revision(text, R"({"site":"a","year":2020})", {}), y2020);
    EXPECT_NE(systems::source_revision(text, R"({"year":2026,"site":"a"})", {}), y2020);
    EXPECT_NE(systems::source_revision(text, R"({"year":null,"site":"a"})", {}),
              systems::source_revision(text, R"({"site":"a"})", {}));
    const std::vector<float> v{1.0f, 0.0f};
    const std::vector<float> w{1.0f, 0.5f};
    EXPECT_NE(systems::source_revision(text, "", v), hex_of(text));
    EXPECT_NE(systems::source_revision(text, "", v), systems::source_revision(text, "", w));
}

TEST(SourceRevision, ResumeIngestsAChangedYearAndCountsOccurrences)
{
    TempFile arena_file(".aprn");
    core::ArenaOptions opts;
    opts.path = arena_file.path();
    opts.size_mb = 8;
    opts.entity_capacity = 1024;
    systems::IngestConfig cfg;
    cfg.hnsw.dim = kDim;
    systems::StructuredDocument doc{"a field note about the river delta in spring", {},
                                    R"({"year":2020})"};
    {
        core::HyperArena arena(opts);
        systems::IngestPipeline pipeline(
            arena, std::make_unique<systems::StubEmbeddingProvider>(kDim, 1), cfg);
        ASSERT_TRUE(pipeline.ingest_structured({doc}).has_value());
    }
    const auto runs = systems::recorded_runs(arena_file.path());
    ASSERT_EQ(runs.size(), 1u);
    systems::StubEmbeddingProvider stub(kDim, 1);
    const auto profile = systems::representation_profile(stub, cfg);
    const auto plan_for = [&](const std::vector<std::string>& revisions) {
        return systems::plan_resume(runs, cfg.chunk.chunk_size, cfg.chunk.chunk_overlap,
                                    cfg.chunk.min_chunk_len, profile, revisions);
    };
    const auto same = systems::source_revision(doc.text, R"({"year":2020})", {});
    const auto edited = systems::source_revision(doc.text, R"({"year":2026})", {});
    EXPECT_EQ(runs[0].source_digests, std::vector<std::string>{same});
    EXPECT_EQ(plan_for({same}).skipped, 1u);        // unchanged retry: a receipt
    EXPECT_EQ(plan_for({edited}).skipped, 0u);      // the edit is ingested
    EXPECT_EQ(plan_for({hex_of(doc.text)}).skipped, 0u);  // text alone is not the source
    // One recorded occurrence vouches for one input occurrence.
    EXPECT_EQ(plan_for({same, same}).skip, (std::vector<bool>{true, false}));
}

// ---- A missing ledger is unknown lineage (review 7fea3c6 finding 06) -------

TEST(UnknownLineage, ExtensionWithoutALedgerIsRefusedUnlessAccepted)
{
    TempFile arena_file(".aprn");
    core::ArenaOptions opts;
    opts.path = arena_file.path();
    opts.size_mb = 8;
    opts.entity_capacity = 1024;
    systems::IngestConfig cfg;
    cfg.hnsw.dim = kDim;
    core::HyperArena arena(opts);
    const auto run = [&](const std::string& text, bool accept) {
        auto c = cfg;
        c.accept_unknown_lineage = accept;
        systems::IngestPipeline pipeline(
            arena, std::make_unique<systems::StubEmbeddingProvider>(kDim, 1), c);
        return pipeline.ingest_structured({{text, {}, ""}});
    };
    ASSERT_TRUE(run("the first note talks about rivers for a while", false).has_value());
    std::filesystem::remove(systems::lineage_path(arena_file.path()));
    const uint64_t before = arena.superblock().entity_count;

    const auto refused = run("the second note talks about mountains for a while", false);
    ASSERT_FALSE(refused.has_value());
    EXPECT_NE(refused.error().find("unknown lineage"), std::string::npos) << refused.error();
    EXPECT_EQ(arena.superblock().entity_count, before);

    ASSERT_TRUE(run("the second note talks about mountains for a while", true).has_value());
    EXPECT_TRUE(systems::last_recorded_run(arena_file.path()).has_value());
    // From then on the recorded profile is checked again, without the flag.
    EXPECT_TRUE(run("the third note talks about snow for a while", false).has_value());
}

TEST(UnknownLineage, ALedgerFromAnotherArenaOrEditedIsNotThisArenasLineage)
{
    // Review 7fea3c6 finding 06: the same 12-note file copied twice, one
    // copy with a ledger that is not its own, accepted an append under a
    // different encoder. The superblock now binds the ledger.
    TempFile a_file(".aprn"), b_file(".aprn");
    systems::IngestConfig cfg;
    cfg.hnsw.dim = kDim;
    const auto make = [&](const std::filesystem::path& p) {
        core::ArenaOptions opts;
        opts.path = p;
        opts.size_mb = 8;
        opts.entity_capacity = 1024;
        return std::make_unique<core::HyperArena>(opts);
    };
    auto a = make(a_file.path());
    auto b = make(b_file.path());
    const auto run = [&](core::HyperArena& arena, const std::string& text, bool accept) {
        auto c = cfg;
        c.accept_unknown_lineage = accept;
        // A declares another model: its ledger, read as B's, would drift.
        if (&arena == a.get()) c.embed_model = "model-of-arena-a";
        systems::IngestPipeline pipeline(
            arena, std::make_unique<systems::StubEmbeddingProvider>(kDim, 1), c);
        return pipeline.ingest_structured({{text, {}, ""}});
    };
    ASSERT_TRUE(run(*a, "arena a holds a note about rivers and their deltas", false).has_value());
    ASSERT_TRUE(run(*b, "arena b holds a note about mountains and their passes", false).has_value());
    EXPECT_NE(a->superblock().lineage_digest, 0u);
    EXPECT_EQ(a->superblock().lineage_digest, systems::ledger_digest(a_file.path()));

    // B's companion replaced by A's: a valid ledger, but not B's.
    std::filesystem::copy_file(systems::lineage_path(a_file.path()),
                               systems::lineage_path(b_file.path()),
                               std::filesystem::copy_options::overwrite_existing);
    const uint64_t before = b->superblock().entity_count;
    const auto refused = run(*b, "a further note about glaciers on the passes", false);
    ASSERT_FALSE(refused.has_value());
    EXPECT_NE(refused.error().find("does not match"), std::string::npos) << refused.error();
    EXPECT_EQ(b->superblock().entity_count, before);

    // An edited ledger is refused the same way; A's own still extends A.
    {
        std::ofstream out(systems::lineage_path(a_file.path()), std::ios::app);
        out << "\n";
    }
    EXPECT_FALSE(run(*a, "another note about rivers and their floods", false).has_value());

    // Accepting rebinds: the run is recorded and later runs check it.
    ASSERT_TRUE(run(*b, "a further note about glaciers on the passes", true).has_value());
    EXPECT_EQ(b->superblock().lineage_digest, systems::ledger_digest(b_file.path()));
    EXPECT_TRUE(run(*b, "and one about the snow line in spring", false).has_value());
    std::filesystem::remove(systems::lineage_path(a_file.path()));
    std::filesystem::remove(systems::lineage_path(b_file.path()));
}

// ---- Field edits advance the result generation (finding 05, ARC-01) --------

TEST(SourceRevision, FieldEditAdvancesTheGeneration)
{
    TempFile arena_file(".aprn");
    {
        core::ArenaOptions opts;
        opts.path = arena_file.path();
        opts.size_mb = 8;
        opts.entity_capacity = 1024;
        core::HyperArena arena(opts);
        systems::IngestConfig cfg;
        cfg.hnsw.dim = kDim;
        systems::IngestPipeline pipeline(
            arena, std::make_unique<systems::StubEmbeddingProvider>(kDim, 1), cfg);
        ASSERT_TRUE(pipeline
                        .ingest_structured({{"a note about the river", {}, R"({"year":2019})"},
                                            {"a note about the sea", {}, R"({"year":2021})"}})
                        .has_value());
        ASSERT_TRUE(core::EdgeStore::save_graph(arena, pipeline.graph()).ok);
        arena.flush();
    }
    auto s = ArenaSession::open(arena_file.string());
    ASSERT_TRUE(s.has_value());
    query::Executor exec(s->executor_context());
    const auto before = exec.run("SELECT * FROM nodes WHERE metadata[\"year\"] > 2020");
    ASSERT_TRUE(before.success) << before.message;
    const auto again = exec.run("SELECT * FROM nodes WHERE metadata[\"year\"] > 2020");
    EXPECT_EQ(again.generation, before.generation);  // nothing changed
    ASSERT_TRUE(systems::edit_meta(*s, 0, R"({"year":2026})").has_value());
    const auto after = exec.run("SELECT * FROM nodes WHERE metadata[\"year\"] > 2020");
    ASSERT_TRUE(after.success);
    EXPECT_NE(after.generation, before.generation);
}

// ---- Extracted streams are re-derived for --check-source ---------------------

TEST(LineageRederive, MarkdownAndHtmlStreamsAreReExtractedAndCompared)
{
    struct Case { const char* ext; std::string body; std::string markup_only; std::string text_edit; };
    const std::string para = "Graphs carry relations between passages, and each passage keeps "
                             "its source so a citation can be checked again later on.";
    const std::vector<Case> cases = {
        {".md", "# Notes\n\n" + para + "\n", "## Notes\n\n" + para + "\n",
         "# Notes\n\n" + para + " Edited.\n"},
        {".html", "<html><body><h1>Notes</h1><p>" + para + "</p></body></html>",
         "<html><body><h1 class=\"t\">Notes</h1><p>" + para + "</p></body></html>",
         "<html><body><h1>Notes</h1><p>" + para + " Edited.</p></body></html>"},
    };
    for (const auto& k : cases) {
        SCOPED_TRACE(k.ext);
        TempFile src(k.ext);
        TempFile arena_file(".aprn");
        std::ofstream(src.path(), std::ios::binary) << k.body;
        {
            core::ArenaOptions opts;
            opts.path = arena_file.path();
            opts.size_mb = 8;
            opts.entity_capacity = 256;
            core::HyperArena arena(opts);
            systems::IngestConfig cfg;
            cfg.chunk = {.chunk_size = 48, .chunk_overlap = 8, .min_chunk_len = 8};
            cfg.hnsw.dim = kDim;
            systems::IngestPipeline pipeline(
                arena, std::make_unique<systems::StubEmbeddingProvider>(kDim, 1), cfg);
            auto r = pipeline.ingest_file(src.path());
            ASSERT_TRUE(r.has_value()) << r.error();
            arena.flush();
        }
        const auto index = systems::LineageIndex::load(arena_file.path());
        ASSERT_NE(index.find(0), nullptr);
        const auto check = [&] { return systems::cite(index, 0, "x", true).source_check; };
        const auto c = systems::cite(index, 0, "x", true);
        ASSERT_TRUE(c.source.has_value());
        EXPECT_EQ(c.source->format, std::string(k.ext) == ".md" ? "markdown" : "html");
        EXPECT_EQ(check(), "matches");
        // Markup that extracts to the same stream still matches.
        std::ofstream(src.path(), std::ios::binary | std::ios::trunc) << k.markup_only;
        EXPECT_EQ(check(), "matches");
        std::ofstream(src.path(), std::ios::binary | std::ios::trunc) << k.text_edit;
        EXPECT_EQ(check(), "changed");
        std::filesystem::remove(src.path());
        EXPECT_EQ(check(), "missing");
        EXPECT_EQ(systems::cite(index, 0, "x", false).source_check, "unchecked");
    }
}

// ---- Row sources under --check-source (ID-02; "Still open" item) -----------

namespace {

/// Ingest `file` (a row format) into a fresh arena; per entity, the cited
/// record key and its check, as "key=check".
struct RowArena {
    TempFile arena{".aprn"};
    std::vector<EntityId> ids;

    void ingest(const std::filesystem::path& file, systems::InputFormat fmt) {
        auto docs = systems::read_structured_documents(file, fmt);
        ASSERT_TRUE(docs.has_value()) << docs.error();
        core::ArenaOptions opts;
        opts.path = arena.path();
        opts.size_mb = 8;
        opts.entity_capacity = 1024;
        core::HyperArena a(opts);
        systems::IngestConfig cfg;
        cfg.hnsw.dim = kDim;
        systems::IngestPipeline pipeline(a, std::make_unique<systems::StubEmbeddingProvider>(kDim, 1), cfg);
        auto r = pipeline.ingest_structured(*docs);
        ASSERT_TRUE(r.has_value()) << r.error();
        ids = pipeline.run_entity_ids();
    }

    std::vector<std::string> checks() const {
        const auto index = systems::LineageIndex::load(arena.path());
        std::vector<std::string> out;
        for (const auto id : ids) {
            const auto c = systems::cite(index, id, "", true);
            out.push_back((c.source ? c.source->record : std::string("?")) + "=" + c.source_check);
        }
        return out;
    }
};

}  // namespace

TEST(RowSourceCheck, JsonlRowsAreKeyedByLineAndCheckedOneByOne)
{
    TempFile f(".jsonl");
    std::ofstream(f.path()) << R"({"text":"the river gauge read high at dawn","year":2020})" "\n"
                               "\n"
                               R"({"text":"salt marsh survey notes from the north shore","year":2021})" "\n"
                               R"({"text":"glacier melt measured at the lower station","year":2022})" "\n";
    RowArena ra;
    ra.ingest(f.path(), systems::InputFormat::JSONL);
    ASSERT_EQ(ra.ids.size(), 3u);
    EXPECT_EQ(ra.checks(), (std::vector<std::string>{"line 1=matches", "line 3=matches", "line 4=matches"}));
    {
        // Blank lines are not records.
        auto recs = systems::source_records(f.path(), systems::InputFormat::JSONL);
        ASSERT_TRUE(recs.has_value());
        std::vector<std::string> keys;
        for (const auto& r : *recs) keys.push_back(r.key);
        EXPECT_EQ(keys, (std::vector<std::string>{"line 1", "line 3", "line 4"}));
    }

    // Only the edited record changes, also when only a field changes.
    std::ofstream(f.path()) << R"({"text":"the river gauge read high at dawn","year":2020})" "\n"
                               "\n"
                               R"({"text":"salt marsh survey notes from the north shore","year":2026})" "\n"
                               R"({"text":"glacier melt measured at the lower station","year":2022})" "\n";
    EXPECT_EQ(ra.checks(), (std::vector<std::string>{"line 1=matches", "line 3=changed", "line 4=matches"}));

    // A record that is gone is changed; the whole file gone is missing.
    std::ofstream(f.path()) << R"({"text":"the river gauge read high at dawn","year":2020})" "\n";
    EXPECT_EQ(ra.checks(), (std::vector<std::string>{"line 1=matches", "line 3=changed", "line 4=changed"}));
    std::filesystem::remove(f.path());
    EXPECT_EQ(ra.checks(), (std::vector<std::string>{"line 1=missing", "line 3=missing", "line 4=missing"}));
}

TEST(RowSourceCheck, CsvRowsIncludeTheHeaderSoARenamedColumnChangesEveryRow)
{
    TempFile f(".csv");
    const auto write = [&](const std::string& header, const std::string& second) {
        std::ofstream(f.path()) << header << "\n"
                                << "the river gauge read high at dawn,north\n"
                                << second << "\n";
    };
    write("text,site", "glacier melt measured at the lower station,south");
    RowArena ra;
    ra.ingest(f.path(), systems::InputFormat::CSV);
    ASSERT_EQ(ra.ids.size(), 2u);
    EXPECT_EQ(ra.checks(), (std::vector<std::string>{"line 2=matches", "line 3=matches"}));
    write("text,site", "glacier melt measured at the lower station,east");
    EXPECT_EQ(ra.checks(), (std::vector<std::string>{"line 2=matches", "line 3=changed"}));
    write("text,place", "glacier melt measured at the lower station,south");
    EXPECT_EQ(ra.checks(), (std::vector<std::string>{"line 2=changed", "line 3=changed"}));
}

TEST(RowSourceCheck, JsonElementsCompareCanonicallySoLayoutDoesNotCount)
{
    TempFile f(".json");
    std::ofstream(f.path()) << R"([{"text":"the river gauge read high at dawn","year":2020},)"
                               R"({"text":"glacier melt measured at the lower station","year":2022}])";
    RowArena ra;
    ra.ingest(f.path(), systems::InputFormat::JSON);
    ASSERT_EQ(ra.ids.size(), 2u);
    EXPECT_EQ(ra.checks(), (std::vector<std::string>{"element 0=matches", "element 1=matches"}));
    std::ofstream(f.path()) << "[\n  { \"text\": \"the river gauge read high at dawn\", \"year\": 2020 },\n"
                               "  { \"text\": \"glacier melt measured at the lower station\", \"year\": 1999 }\n]\n";
    EXPECT_EQ(ra.checks(), (std::vector<std::string>{"element 0=matches", "element 1=changed"}));
}

TEST(RowSourceCheck, LedgersWithoutRecordKeysStayUnchecked)
{
    TempFile f(".jsonl");
    std::ofstream(f.path()) << R"({"text":"the river gauge read high at dawn"})" "\n";
    RowArena ra;
    ra.ingest(f.path(), systems::InputFormat::JSONL);
    // Strip the record fields, as a ledger written before them.
    const auto ledger = systems::lineage_path(ra.arena.path());
    std::ifstream in(ledger);
    std::string all((std::istreambuf_iterator<char>(in)), {}), out;
    in.close();
    std::istringstream lines(all);
    for (std::string line; std::getline(lines, line);) {
        const auto at = line.find(",\"record\":");
        if (at != std::string::npos) line = line.substr(0, at) + "}";
        out += line + "\n";
    }
    std::ofstream(ledger, std::ios::trunc) << out;
    EXPECT_EQ(ra.checks(), (std::vector<std::string>{"=unchecked"}));
}

// ---- Source retraction (spec Part 10) ---------------------------------------

TEST(SourceRetraction, ASourceWithFieldsIsFoundByItsStreamOrItsRevisionAndOnlyLivePassagesCount)
{
    TempFile arena_file(".aprn");
    {
        core::ArenaOptions opts;
        opts.path = arena_file.path();
        opts.size_mb = 8;
        opts.entity_capacity = 1024;
        core::HyperArena arena(opts);
        systems::IngestConfig cfg;
        cfg.hnsw.dim = kDim;
        systems::IngestPipeline pipeline(
            arena, std::make_unique<systems::StubEmbeddingProvider>(kDim, 1), cfg);
        ASSERT_TRUE(pipeline
                        .ingest_structured({{"a note about the river", {}, R"({"year":2019})"},
                                            {"a note about the sea", {}, R"({"year":2021})"},
                                            {"a note about the hills", {}, ""}})
                        .has_value());
        ASSERT_TRUE(core::EdgeStore::save_graph(arena, pipeline.graph()).ok);
        arena.flush();
    }
    auto s = ArenaSession::open(arena_file.string(), {});
    ASSERT_TRUE(s.has_value());
    const auto lineage = systems::LineageIndex::load(arena_file.path());
    const EntityId river = s->graph().node_entity(0);
    const auto* p = lineage.find(river);
    ASSERT_NE(p, nullptr);
    const auto* src = lineage.source(*p);
    ASSERT_NE(src, nullptr);
    // A source with fields: its revision covers them, so it differs from the
    // stream digest, and either names the source.
    ASSERT_NE(src->revision, src->sha256);
    for (const auto& key : {src->sha256, src->revision}) {
        const auto deps = systems::source_dependents(*s, key);
        ASSERT_TRUE(deps.has_value()) << deps.error();
        EXPECT_EQ(deps->passages, std::vector<EntityId>{river}) << key;
    }
    // Retracted, its passage is gone, though its lineage line remains.
    const auto done = systems::retract_source(*s, src->revision);
    ASSERT_TRUE(done.has_value()) << done.error();
    EXPECT_EQ(done->passages, std::vector<EntityId>{river});
    ASSERT_NE(systems::LineageIndex::load(arena_file.path()).find(river), nullptr) << "history is kept";
    const auto after = systems::source_dependents(*s, src->sha256);
    ASSERT_TRUE(after.has_value());
    EXPECT_TRUE(after->passages.empty());
}
