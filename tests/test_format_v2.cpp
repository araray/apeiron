// ============================================================================
// Apeiron — format 2 reader and verifier (spec v1.1 Part 05, STO-02; S3:
// "create independent tiny byte fixtures for little-endian numbers,
// optional sections and bounds" before the writer exists)
// ============================================================================
//
// The fixtures are assembled here byte by byte with their own little-endian
// encoder; nothing in this file uses an apeiron writer. A valid snapshot
// holds three passages (two with text, one without), two source records and
// one two-dimensional profile with two vectors; each test changes one thing
// and expects the verifier to name it.
// ============================================================================

#include "apeiron/core/FormatV2.hpp"

#include "test_helpers.hpp"

#include <gtest/gtest.h>

#include <bit>
#include <cmath>
#include <cstring>
#include <fstream>
#include <limits>
#include <optional>
#include <sstream>
#include <string>
#include <vector>

using namespace apeiron;
using apeiron::test::TempFile;
namespace v2 = apeiron::core::v2;

namespace {

constexpr uint64_t kNone = std::numeric_limits<uint64_t>::max();

void put16(std::vector<uint8_t>& b, std::size_t at, uint16_t v) {
    for (std::size_t i = 0; i < 2; ++i) b[at + i] = static_cast<uint8_t>(v >> (8 * i));
}
void put32(std::vector<uint8_t>& b, std::size_t at, uint32_t v) {
    for (std::size_t i = 0; i < 4; ++i) b[at + i] = static_cast<uint8_t>(v >> (8 * i));
}
void put64(std::vector<uint8_t>& b, std::size_t at, uint64_t v) {
    for (std::size_t i = 0; i < 8; ++i) b[at + i] = static_cast<uint8_t>(v >> (8 * i));
}
void append64(std::vector<uint8_t>& b, uint64_t v) {
    b.resize(b.size() + 8);
    put64(b, b.size() - 8, v);
}
void append_f32(std::vector<uint8_t>& b, float f) {
    b.resize(b.size() + 4);
    put32(b, b.size() - 4, std::bit_cast<uint32_t>(f));
}
std::vector<uint8_t> bytes_of(std::string_view s) { return {s.begin(), s.end()}; }

core::Sha256::Digest sha(const std::vector<uint8_t>& b, std::size_t from = 0, std::size_t n = std::string::npos) {
    if (n == std::string::npos) n = b.size() - from;
    core::Sha256 h;
    h.update(std::as_bytes(std::span(b.data() + from, n)));
    return h.finish();
}

struct Section {
    uint32_t type = 0;
    uint16_t flags = 1;
    uint64_t id = 0;
    std::vector<uint8_t> body;
    uint64_t rows = 0;
    uint32_t stride = 0;
    uint32_t alignment = 64;
    // Overrides for broken fixtures.
    std::optional<uint64_t> offset{};
    std::optional<uint64_t> raw{};
    uint64_t entry_tail = 0;  // bytes 88-95
};

struct Fixture {
    std::vector<Section> sections;
    uint16_t major = 2;
    uint16_t minor = 0;
    uint32_t header_size = 4096;
    uint32_t stride = 96;
    uint64_t dir_offset = 4096;
    uint64_t generation = 7;
    uint64_t required_features = 0;
    uint64_t optional_features = 0;
    std::optional<uint32_t> entry_count;

    /// The sealed image: header, directory, sections in directory order.
    std::vector<uint8_t> build() const {
        const uint64_t dir_bytes = static_cast<uint64_t>(sections.size()) * stride;
        uint64_t at = dir_offset + dir_bytes;
        std::vector<uint64_t> offsets;
        for (const auto& s : sections) {
            at = (at + 63) / 64 * 64;
            offsets.push_back(s.offset.value_or(at));
            at += s.body.size();
        }
        std::vector<uint8_t> b(static_cast<std::size_t>(std::max<uint64_t>(at, dir_offset + dir_bytes)), 0);
        for (std::size_t i = 0; i < sections.size(); ++i) {
            const auto& s = sections[i];
            const uint64_t off = offsets[i];
            if (off + s.body.size() <= b.size())
                std::memcpy(b.data() + off, s.body.data(), s.body.size());
            const std::size_t e = static_cast<std::size_t>(dir_offset + i * stride);
            put32(b, e, s.type);
            put16(b, e + 4, 1);
            put16(b, e + 6, s.flags);
            put64(b, e + 8, s.id);
            put64(b, e + 16, off);
            put64(b, e + 24, s.body.size());
            put64(b, e + 32, s.raw.value_or(s.body.size()));
            put64(b, e + 40, s.rows);
            put32(b, e + 48, s.stride);
            put32(b, e + 52, s.alignment);
            const auto d = sha(s.body);
            std::memcpy(b.data() + e + 56, d.data(), 32);
            put64(b, e + 88, s.entry_tail);
        }
        static constexpr uint8_t magic[8] = {0x41, 0x50, 0x52, 0x4e, 0x32, 0x0d, 0x0a, 0x1a};
        std::memcpy(b.data(), magic, 8);
        put16(b, 8, major);
        put16(b, 10, minor);
        put32(b, 12, header_size);
        put64(b, 16, b.size());
        put64(b, 24, generation);
        for (const auto& s : sections) {
            if (s.type == 1) {
                const auto d = sha(s.body);
                std::memcpy(b.data() + 32, d.data(), 32);
                break;
            }
        }
        const auto dd = sha(b, static_cast<std::size_t>(dir_offset), static_cast<std::size_t>(dir_bytes));
        std::memcpy(b.data() + 64, dd.data(), 32);
        put64(b, 96, dir_offset);
        put32(b, 104, entry_count.value_or(static_cast<uint32_t>(sections.size())));
        put32(b, 108, stride);
        put64(b, 112, required_features);
        put64(b, 120, optional_features);
        reseal(b);
        return b;
    }

    /// Recompute the header checksum after a test edits header bytes.
    static void reseal(std::vector<uint8_t>& b) {
        std::vector<uint8_t> h(b.begin(), b.begin() + 4096);
        std::fill(h.begin() + 128, h.begin() + 160, 0);
        const auto d = sha(h);
        std::memcpy(b.data() + 128, d.data(), 32);
    }

    Section& by_id(uint64_t id) {
        for (auto& s : sections)
            if (s.id == id) return s;
        throw std::runtime_error("no section");
    }
};

const std::string kManifest =
    R"({"format":"aprn/2.0","passages":{"rows":3,"section":2},"profiles":[{"dimension":2,"id":"p1",)"
    R"("metric":"cosine","row_map":{"section":9},"vectors":{"rows":2,"section":4}}],)"
    R"("sources":{"rows":2,"schema":"aprn.source/1","section":5},"text":{"section":3}})";

std::vector<uint8_t> passage_rows(const std::vector<std::array<uint64_t, 4>>& rows) {
    // Each row: digest byte, offset, length, source ordinal; flags derived.
    std::vector<uint8_t> b;
    for (const auto& r : rows) {
        const std::size_t at = b.size();
        b.resize(at + 96, 0);
        std::fill(b.begin() + static_cast<std::ptrdiff_t>(at), b.begin() + static_cast<std::ptrdiff_t>(at + 32),
                  static_cast<uint8_t>(r[0]));
        std::fill(b.begin() + static_cast<std::ptrdiff_t>(at + 32), b.begin() + static_cast<std::ptrdiff_t>(at + 64), 0xAB);
        put64(b, at + 64, r[1]);
        put64(b, at + 72, r[2]);
        put64(b, at + 80, r[3]);
        put64(b, at + 88, r[1] == kNone ? 1u : 0u);
    }
    return b;
}

Fixture valid() {
    Fixture f;
    std::vector<uint8_t> vectors;
    for (float x : {1.0f, 0.0f, 0.0f, 1.0f}) append_f32(vectors, x);
    std::vector<uint8_t> row_map;
    for (uint64_t v : {uint64_t{0}, uint64_t{1}, kNone}) append64(row_map, v);
    f.sections = {
        {.type = 1, .id = 1, .body = bytes_of(kManifest)},
        {.type = 2, .id = 2, .body = passage_rows({{1, 0, 5, 0}, {2, 6, 4, 1}, {3, kNone, 0, kNone}}), .rows = 3, .stride = 96},
        {.type = 3, .id = 3, .body = bytes_of("alpha beta")},
        {.type = 4, .id = 4, .body = vectors, .rows = 2, .stride = 8},
        {.type = 5, .id = 5, .body = bytes_of("{\"label\":\"a.txt\"}\n{\"label\":\"b.txt\"}\n"), .rows = 2},
        {.type = 9, .id = 9, .body = row_map, .rows = 3, .stride = 8},
    };
    return f;
}

v2::Verification check(const std::vector<uint8_t>& b, v2::Level level = v2::Level::Full) {
    return v2::verify(std::as_bytes(std::span(b)), level);
}

/// The verification fails with an error whose message contains `text`.
::testing::AssertionResult fails_with(const v2::Verification& v, const std::string& text) {
    if (v.ok) return ::testing::AssertionFailure() << "verified, expected: " << text;
    for (const auto& d : v.diagnostics)
        if (d.kind == v2::Diagnostic::Kind::Error && d.message.find(text) != std::string::npos)
            return ::testing::AssertionSuccess();
    auto r = ::testing::AssertionFailure() << "no error containing '" << text << "'; got:";
    for (const auto& d : v.diagnostics) r << "\n  " << v2::diagnostic_kind_name(d.kind) << ": " << d.message;
    return r;
}

} // namespace

TEST(FormatV2, AValidSnapshotVerifiesLazilyAndInFull) {
    const auto b = valid().build();
    const auto lazy = check(b, v2::Level::Lazy);
    ASSERT_TRUE(lazy.ok) << v2::verification_json(lazy, "fixture");
    EXPECT_EQ(lazy.checked, (std::vector<uint64_t>{1}));  // the manifest only
    EXPECT_FALSE(lazy.read_only);
    EXPECT_EQ(lazy.header.generation, 7u);
    EXPECT_EQ(lazy.entries.size(), 6u);

    const auto full = check(b);
    ASSERT_TRUE(full.ok) << v2::verification_json(full, "fixture");
    EXPECT_EQ(full.checked, (std::vector<uint64_t>{1, 2, 3, 4, 5, 9}));
    EXPECT_TRUE(full.diagnostics.empty());

    const auto json = v2::verification_json(full, "x.aprn");
    EXPECT_NE(json.find("\"schema\":\"aprn.verify/1\""), std::string::npos);
    EXPECT_NE(json.find("\"level\":\"full\""), std::string::npos);
    EXPECT_NE(json.find("\"checked\":[1,2,3,4,5,9]"), std::string::npos);

    TempFile file{".aprn"};
    {
        std::ofstream out(file.path(), std::ios::binary);
        out.write(reinterpret_cast<const char*>(b.data()), static_cast<std::streamsize>(b.size()));
    }
    EXPECT_TRUE(v2::verify_file(file.path(), v2::Level::Full).ok);
    EXPECT_TRUE(v2::has_v2_magic(std::as_bytes(std::span(b))));
    EXPECT_FALSE(v2::verify_file(file.path().string() + ".missing", v2::Level::Lazy).ok);
}

TEST(FormatV2, TheHeaderIsCheckedFieldByField) {
    auto b = valid().build();
    { auto x = b; x[0] = 0x42; EXPECT_TRUE(fails_with(check(x), "magic mismatch")); }
    { auto x = std::vector<uint8_t>(b.begin(), b.begin() + 100); EXPECT_TRUE(fails_with(check(x), "shorter than the 4096-byte header")); }
    { auto f = valid(); f.major = 3; EXPECT_TRUE(fails_with(check(f.build()), "unknown major version 3")); }
    { auto f = valid(); f.header_size = 2048; EXPECT_TRUE(fails_with(check(f.build()), "header size 2048")); }
    { auto x = b; x.push_back(0); EXPECT_TRUE(fails_with(check(x), "but the file is")); }
    { auto x = b; x[24] ^= 1; EXPECT_TRUE(fails_with(check(x), "header checksum mismatch")); }
    { auto x = b; x[2000] = 1; Fixture::reseal(x); EXPECT_TRUE(fails_with(check(x), "bytes 160-4095 are not zero")); }
    { auto f = valid(); f.required_features = 4; EXPECT_TRUE(fails_with(check(f.build()), "unknown required feature mask 0x4")); }
    {
        auto f = valid();
        f.optional_features = 8;  // an unknown optional feature is fine
        EXPECT_TRUE(check(f.build()).ok);
    }
    {
        // A newer minor opens read-only when every required section is understood.
        auto f = valid();
        f.minor = 1;
        const auto v = check(f.build());
        EXPECT_TRUE(v.ok);
        EXPECT_TRUE(v.read_only);
    }
}

TEST(FormatV2, TheDirectoryIsBoundedAndHashed) {
    { auto f = valid(); f.stride = 64; EXPECT_TRUE(fails_with(check(f.build()), "entry stride 64")); }
    { auto f = valid(); f.dir_offset = 4100; EXPECT_TRUE(fails_with(check(f.build()), "not 64-byte aligned")); }
    { auto f = valid(); f.entry_count = 1000000; EXPECT_TRUE(fails_with(check(f.build()), "runs past the file end")); }
    {
        auto b = valid().build();
        b[4096 + 40] ^= 1;  // an entry's row count, not resealed
        EXPECT_TRUE(fails_with(check(b), "directory checksum mismatch"));
    }
}

TEST(FormatV2, EntriesAreUniqueOrderedAlignedAndInBounds) {
    { auto f = valid(); f.by_id(3).id = 2; EXPECT_TRUE(fails_with(check(f.build()), "duplicate section id 2")); }
    { auto f = valid(); std::swap(f.sections[2], f.sections[3]); EXPECT_TRUE(fails_with(check(f.build()), "not in ascending section id order")); }
    { auto f = valid(); f.by_id(3).flags = 3; EXPECT_TRUE(fails_with(check(f.build()), "reserved flag bits 0x2")); }
    { auto f = valid(); f.by_id(3).entry_tail = 1; EXPECT_TRUE(fails_with(check(f.build()), "reserved entry bytes 88-95")); }
    {
        auto f = valid();
        f.sections.push_back({.type = 42, .flags = 1, .id = 20, .body = bytes_of("x")});
        EXPECT_TRUE(fails_with(check(f.build()), "section 20 (type 42): unsupported required section"));
    }
    {
        auto f = valid();
        f.sections.push_back({.type = 42, .flags = 0, .id = 20, .body = bytes_of("x")});
        const auto v = check(f.build());
        EXPECT_TRUE(v.ok) << v2::verification_json(v, "f");
        ASSERT_EQ(v.diagnostics.size(), 1u);
        EXPECT_EQ(v.diagnostics[0].kind, v2::Diagnostic::Kind::Skipped);
        EXPECT_EQ(v.diagnostics[0].section, 20u);
    }
    { auto f = valid(); f.by_id(3).alignment = 48; EXPECT_TRUE(fails_with(check(f.build()), "invalid alignment 48")); }
    { auto f = valid(); f.by_id(3).alignment = 0; EXPECT_TRUE(fails_with(check(f.build()), "invalid alignment 0")); }
    { auto f = valid(); f.by_id(3).offset = 4096 + 6 * 96 + 64 * 30 + 8; EXPECT_TRUE(fails_with(check(f.build()), "is not aligned")); }
    { auto f = valid(); f.by_id(3).alignment = 128; f.by_id(3).offset = 4096 + 64 * 25; EXPECT_TRUE(fails_with(check(f.build()), "is not aligned")); }
    { auto f = valid(); f.by_id(3).raw = 99; EXPECT_TRUE(fails_with(check(f.build()), "stored and raw lengths differ")); }
    { auto f = valid(); f.by_id(3).offset = 4096; EXPECT_TRUE(fails_with(check(f.build()), "outside the section area")); }
    {
        auto b = valid().build();
        auto f = valid();
        f.by_id(9).offset = (b.size() + 64) / 64 * 64;  // past the end
        EXPECT_TRUE(fails_with(check(f.build()), "outside the section area"));
    }
    { auto f = valid(); f.by_id(4).rows = 3; EXPECT_TRUE(fails_with(check(f.build()), "3 rows of 8 bytes do not make 16")); }
    {
        // Two sections over the same bytes.
        auto f = valid();
        const auto b = f.build();
        const auto v = check(b);
        uint64_t text_at = 0;
        for (const auto& e : v.entries) if (e.section_id == 3) text_at = e.offset;
        f.by_id(5).offset = text_at;
        EXPECT_TRUE(fails_with(check(f.build()), "overlaps section 3"));
    }
    {
        auto f = valid();
        f.sections.erase(f.sections.begin() + 1);  // no passages
        EXPECT_TRUE(fails_with(check(f.build()), "0 passage sections, expected exactly one"));
    }
    {
        auto f = valid();
        f.sections.push_back({.type = 1, .id = 30, .body = bytes_of(kManifest)});
        EXPECT_TRUE(fails_with(check(f.build()), "2 manifest sections"));
    }
}

TEST(FormatV2, TheManifestIsCanonicalAndItsReferencesResolve) {
    const auto with_manifest = [](std::string m) {
        auto f = valid();
        f.by_id(1).body = bytes_of(m);
        return check(f.build(), v2::Level::Lazy);
    };
    {
        auto b = valid().build();
        const auto v = check(b);
        uint64_t at = 0;
        for (const auto& e : v.entries) if (e.section_id == 1) at = e.offset;
        b[at + 3] ^= 1;  // the manifest bytes change under both digests
        EXPECT_TRUE(fails_with(check(b, v2::Level::Lazy), "manifest checksum mismatch"));
    }
    EXPECT_TRUE(fails_with(with_manifest("{\"format\": \"aprn/2.0\"}"), "not in canonical form"));
    EXPECT_TRUE(fails_with(with_manifest("{not json"), "manifest is not JSON"));
    EXPECT_TRUE(fails_with(with_manifest("[1,2]"), "not a JSON object"));
    EXPECT_TRUE(fails_with(with_manifest(std::string("{\"format\":\"\xff\"}")), "not valid UTF-8"));
    const auto edit = [&](std::string_view from, std::string_view to) {
        std::string m = kManifest;
        const auto at = m.find(from);
        EXPECT_NE(at, std::string::npos) << from;
        m.replace(at, from.size(), to);
        return with_manifest(m);
    };
    EXPECT_TRUE(fails_with(edit("aprn/2.0", "aprn/3.0"), "format is not aprn/2.x"));
    EXPECT_TRUE(fails_with(edit("\"passages\":{\"rows\":3,\"section\":2},", ""), "no passages member"));
    EXPECT_TRUE(fails_with(edit("\"passages\":{\"rows\":3,\"section\":2}", "\"passages\":{\"rows\":3,\"section\":7}"),
                           "names section 7, which the directory does not hold"));
    EXPECT_TRUE(fails_with(edit("\"passages\":{\"rows\":3,\"section\":2}", "\"passages\":{\"rows\":3,\"section\":3}"),
                           "names section 3 of type text, not passages"));
    EXPECT_TRUE(fails_with(edit("\"passages\":{\"rows\":3,", "\"passages\":{\"rows\":4,"), "passages rows do not match section 2"));
    EXPECT_TRUE(fails_with(edit("\"dimension\":2", "\"dimension\":3"), "stride 8, expected 4 x 3"));
    EXPECT_TRUE(fails_with(edit("\"metric\":\"cosine\",", ""), "has no known metric"));
    EXPECT_TRUE(fails_with(edit("\"schema\":\"aprn.source/1\",", ""), "declare no schema revision"));
    EXPECT_TRUE(fails_with(edit(",\"text\":{\"section\":3}", ""), "section 3 (text) is not referenced"));
    EXPECT_TRUE(fails_with(edit("\"row_map\":{\"section\":9}", "\"row_map\":{\"section\":4}"),
                           "names section 4 of type vectors, not row_map"));
    {
        // A row map with one entry per passage.
        auto f = valid();
        f.by_id(9).body.resize(16);
        f.by_id(9).rows = 2;
        EXPECT_TRUE(fails_with(check(f.build(), v2::Level::Lazy), "2 entries for 3 passages"));
    }
}

TEST(FormatV2, FullVerificationHashesEverySectionAndQuarantinesAccelerators) {
    auto f = valid();
    f.sections.push_back({.type = 7, .flags = 0, .id = 12, .body = bytes_of("projection bytes")});
    auto b = f.build();
    ASSERT_TRUE(check(b).ok);
    const auto offset_of = [&](uint64_t id) {
        for (const auto& e : check(b, v2::Level::Lazy).entries) if (e.section_id == id) return e.offset;
        return uint64_t{0};
    };
    {
        // A corrupt required section: lazy verification did not read it, and says so.
        auto x = b;
        x[offset_of(4)] ^= 1;
        const auto lazy = check(x, v2::Level::Lazy);
        EXPECT_TRUE(lazy.ok);
        EXPECT_EQ(lazy.checked, (std::vector<uint64_t>{1}));
        EXPECT_TRUE(fails_with(check(x), "section 4 (vectors): checksum mismatch"));
    }
    {
        // A corrupt optional accelerator is quarantined; the file still verifies.
        auto x = b;
        x[offset_of(12)] ^= 1;
        const auto v = check(x);
        EXPECT_TRUE(v.ok) << v2::verification_json(v, "x");
        ASSERT_EQ(v.diagnostics.size(), 1u);
        EXPECT_EQ(v.diagnostics[0].kind, v2::Diagnostic::Kind::Quarantined);
        EXPECT_EQ(v.diagnostics[0].section, 12u);
        EXPECT_EQ(std::count(v.checked.begin(), v.checked.end(), 12u), 0);
    }
}

TEST(FormatV2, FullVerificationChecksEveryRecordAndCrossReference) {
    const auto with = [](auto change) {
        auto f = valid();
        change(f);
        return check(f.build());
    };
    EXPECT_TRUE(fails_with(with([](Fixture& f) {
        f.by_id(2).body = passage_rows({{2, 0, 5, 0}, {1, 6, 4, 1}, {3, kNone, 0, kNone}});
    }), "passage row 1 is not ordered by passage digest"));
    EXPECT_TRUE(with([](Fixture& f) {  // equal digests (two revisions) are allowed
        f.by_id(2).body = passage_rows({{1, 0, 5, 0}, {1, 6, 4, 1}, {3, kNone, 0, kNone}});
    }).ok);
    EXPECT_TRUE(fails_with(with([](Fixture& f) {
        f.by_id(2).body = passage_rows({{1, 0, 5, 0}, {2, 6, 5, 1}, {3, kNone, 0, kNone}});
    }), "passage row 1: text [6, +5) runs past the text section"));
    EXPECT_TRUE(fails_with(with([](Fixture& f) {
        auto rows = passage_rows({{1, 0, 5, 0}, {2, 6, 4, 1}, {3, kNone, 0, kNone}});
        put64(rows, 2 * 96 + 72, 4);  // absent text with a length
        f.by_id(2).body = rows;
    }), "passage row 2: absent text with an offset or length"));
    EXPECT_TRUE(fails_with(with([](Fixture& f) {
        auto rows = passage_rows({{1, 0, 5, 0}, {2, 6, 4, 1}, {3, kNone, 0, kNone}});
        put64(rows, 88, 4);
        f.by_id(2).body = rows;
    }), "passage row 0: reserved flag bits 0x4"));
    EXPECT_TRUE(fails_with(with([](Fixture& f) {
        f.by_id(2).body = passage_rows({{1, 0, 5, 0}, {2, 6, 4, 2}, {3, kNone, 0, kNone}});
    }), "passage row 1: source record 2 of 2"));
    EXPECT_TRUE(fails_with(with([](Fixture& f) { f.by_id(3).body = {'a', 'l', 0xC3, 'h', 'a', ' ', 'b', 'e', 't', 'a'}; }),
                           "passage row 0: text is not valid UTF-8"));
    EXPECT_TRUE(fails_with(with([](Fixture& f) { f.by_id(5).body.pop_back(); }), "does not end with LF"));
    EXPECT_TRUE(fails_with(with([](Fixture& f) {
        f.by_id(5).body = bytes_of("{\"label\":\"a.txt\"}\n{\"label\":\"b.txt\"}\n{\"label\":\"c.txt\"}\n");
    }), "3 records, the directory says 2"));
    EXPECT_TRUE(fails_with(with([](Fixture& f) {
        f.by_id(5).body = bytes_of("{\"label\": \"a.txt\"}\n{\"label\":\"b.txt\"}\n");
    }), "record 0 is not a canonical JSON object"));
    EXPECT_TRUE(fails_with(with([](Fixture& f) {
        put32(f.by_id(4).body, 4, std::bit_cast<uint32_t>(std::numeric_limits<float>::quiet_NaN()));
    }), "vector row 0 holds a non-finite value"));
    EXPECT_TRUE(fails_with(with([](Fixture& f) { put64(f.by_id(9).body, 0, 5); }), "passage 0 maps to vector row 5 of 2"));
    EXPECT_TRUE(fails_with(with([](Fixture& f) { put64(f.by_id(9).body, 8, 0); }), "vector row 0 resolves to more than one passage"));
    EXPECT_TRUE(fails_with(with([](Fixture& f) { put64(f.by_id(9).body, 8, kNone); }), "1 of 2 vector rows resolve to no passage"));
}

#ifndef _WIN32
TEST(FormatV2, TheVerifyCommandReportsLazyAndFullResults) {
    if (apeiron::test::aprn_binary_path().empty()) GTEST_SKIP() << "aprn binary not built";
    auto f = valid();
    auto b = f.build();
    TempFile file{".aprn"};
    const auto write = [&](const std::vector<uint8_t>& bytes) {
        std::ofstream out(file.path(), std::ios::binary | std::ios::trunc);
        out.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
    };
    write(b);
    const std::string p = "\"" + file.string() + "\"";
    auto [code, out] = apeiron::test::run_aprn("verify " + p);
    EXPECT_EQ(code, 0) << out;
    EXPECT_NE(out.find("format 2.0, generation 7, 6 section(s)"), std::string::npos) << out;
    EXPECT_NE(out.find("verified (lazy; checked 1 of 6 section(s))"), std::string::npos) << out;
    std::tie(code, out) = apeiron::test::run_aprn("verify " + p + " --full --json");
    EXPECT_EQ(code, 0) << out;
    EXPECT_NE(out.find("\"ok\":true,\"level\":\"full\""), std::string::npos) << out;

    // Corrupt the vectors: lazy still verifies (and says what it read), full does not.
    for (const auto& e : check(b, v2::Level::Lazy).entries)
        if (e.section_id == 4) b[e.offset] ^= 1;
    write(b);
    std::tie(code, out) = apeiron::test::run_aprn("verify " + p);
    EXPECT_EQ(code, 0) << out;
    std::tie(code, out) = apeiron::test::run_aprn("verify " + p + " --full");
    EXPECT_EQ(code, 2) << out;
    EXPECT_NE(out.find("FAILED (full; checked 5 of 6 section(s))"), std::string::npos) << out;
    EXPECT_NE(out.find("  error [section 4]: section 4 (vectors): checksum mismatch"), std::string::npos) << out;

    // Not a format 2 file, a missing file, and no file at all.
    write(bytes_of("APRNsomething else entirely"));
    EXPECT_EQ(apeiron::test::run_aprn("verify " + p).first, 2);
    EXPECT_EQ(apeiron::test::run_aprn("verify \"" + file.string() + ".none\"").first, 1);
    EXPECT_EQ(apeiron::test::run_aprn("verify").first, 1);
}
#endif

// ---- Sealing writer (S3: "then add the sealing writer") -------------------------------
//
// The writer's image is read back with this file's own decoding (get64 and
// the section table the verifier reports), not with the writer's code.

namespace {

uint64_t get64(const std::vector<std::byte>& b, std::size_t at) {
    uint64_t v = 0;
    for (std::size_t i = 0; i < 8; ++i) v |= std::to_integer<uint64_t>(b[at + i]) << (8 * i);
    return v;
}

core::Sha256::Digest digest_of_byte(uint8_t first) {
    core::Sha256::Digest d{};
    d[0] = first;
    return d;
}

v2::WriteSnapshot small_snapshot() {
    v2::WriteSnapshot s;
    s.generation = 3;
    // Input order is not digest order; passage 1 has no text.
    s.passages = {
        {digest_of_byte(9), digest_of_byte(1), std::string("third"), 0},
        {digest_of_byte(2), digest_of_byte(1), std::nullopt, v2::kAbsent},
        {digest_of_byte(5), digest_of_byte(7), std::string("second"), 1},
        {digest_of_byte(5), digest_of_byte(3), std::string("second"), 2},  // same sentence, earlier revision
    };
    s.sources = {R"({"b":1, "a":"x"})", R"({"n":2})", R"({"n":3})"};
    v2::WriteProfile p;
    p.id = "fixture";
    p.dimension = 2;
    p.metric = "cosine";
    p.normalization = "l2";
    p.vectors = {1, 0, 0, 1, 0.6f, 0.8f};
    p.row_map = {2, v2::kAbsent, 0, 1};
    s.profiles.push_back(p);
    s.extra_json = R"({"build":{"from":"fixture"}})";
    return s;
}

struct ReadBack {
    v2::Verification v;
    const std::vector<std::byte>* image;
    const v2::Entry& section(uint64_t id) const {
        for (const auto& e : v.entries)
            if (e.section_id == id) return e;
        throw std::runtime_error("no section " + std::to_string(id));
    }
    std::string text(uint64_t id) const {
        const auto& e = section(id);
        return {reinterpret_cast<const char*>(image->data() + e.offset), static_cast<std::size_t>(e.stored_bytes)};
    }
};

} // namespace

TEST(FormatV2Writer, ASealedImageReadsBackInDigestOrderWithItsRowMapsFollowing) {
    const auto image = v2::encode(small_snapshot());
    ASSERT_TRUE(image.has_value()) << image.error();
    ReadBack rb{v2::verify(*image, v2::Level::Full), &*image};
    ASSERT_TRUE(rb.v.ok) << v2::verification_json(rb.v, "image");
    EXPECT_EQ(rb.v.header.generation, 3u);
    EXPECT_EQ(rb.v.checked, (std::vector<uint64_t>{1, 2, 3, 4, 5, 6}));

    // Manifest: canonical, the extra member kept, the profile described.
    EXPECT_EQ(rb.text(1),
              R"({"build":{"from":"fixture"},"format":"aprn/2.0","passages":{"rows":4,"section":2},)"
              R"("profiles":[{"dimension":2,"id":"fixture","metric":"cosine","normalization":"l2","role":"passage",)"
              R"("row_map":{"section":6},"vectors":{"rows":3,"section":5}}],)"
              R"("sources":{"rows":3,"schema":"aprn.evidence/1","section":4},"text":{"section":3}})");
    EXPECT_EQ(rb.text(4), "{\"a\":\"x\",\"b\":1}\n{\"n\":2}\n{\"n\":3}\n");

    // Rows: digest 2 (absent), 5 rev 3, 5 rev 7, 9.
    const auto& pe = rb.section(2);
    const std::string text = rb.text(3);
    const auto row = [&](std::size_t r, std::size_t field) { return get64(*image, pe.offset + r * 96 + field); };
    const std::vector<uint8_t> digests{2, 5, 5, 9}, revisions{1, 3, 7, 1};
    const std::vector<std::string> texts{"", "second", "second", "third"};
    const std::vector<uint64_t> sources{v2::kAbsent, 2, 1, 0}, vector_rows{v2::kAbsent, 1, 0, 2};
    for (std::size_t r = 0; r < 4; ++r) {
        SCOPED_TRACE(r);
        EXPECT_EQ(std::to_integer<uint8_t>((*image)[pe.offset + r * 96]), digests[r]);
        EXPECT_EQ(std::to_integer<uint8_t>((*image)[pe.offset + r * 96 + 32]), revisions[r]);
        if (r == 0) {
            EXPECT_EQ(row(r, 64), v2::kAbsent);
            EXPECT_EQ(row(r, 72), 0u);
            EXPECT_EQ(row(r, 88), 1u);
        } else {
            EXPECT_EQ(text.substr(row(r, 64), row(r, 72)), texts[r]);
            EXPECT_EQ(row(r, 88), 0u);
        }
        EXPECT_EQ(row(r, 80), sources[r]);
        EXPECT_EQ(get64(*image, rb.section(6).offset + 8 * r), vector_rows[r]);
    }

    // Deterministic: the same snapshot gives the same bytes.
    EXPECT_EQ(*v2::encode(small_snapshot()), *image);
}

TEST(FormatV2Writer, InputsTheReaderWouldRejectAreRefusedBeforeAnyByteIsWritten) {
    const auto refused = [](auto change, const std::string& text) {
        auto s = small_snapshot();
        change(s);
        const auto r = v2::encode(s);
        if (r.has_value()) return ::testing::AssertionFailure() << "encoded; expected: " << text;
        if (r.error().find(text) == std::string::npos)
            return ::testing::AssertionFailure() << "'" << r.error() << "' lacks '" << text << "'";
        return ::testing::AssertionSuccess();
    };
    EXPECT_TRUE(refused([](auto& s) { s.extra_json = R"({"profiles":[]})"; }, "'profiles' is reserved"));
    EXPECT_TRUE(refused([](auto& s) { s.extra_json = "[1]"; }, "not a JSON object"));
    EXPECT_TRUE(refused([](auto& s) { s.extra_json = "{"; }, "extra manifest members are not JSON"));
    EXPECT_TRUE(refused([](auto& s) { s.sources[1] = "nope"; }, "source record 1 is not JSON"));
    EXPECT_TRUE(refused([](auto& s) { s.sources[1] = "7"; }, "source record 1 is not a JSON object"));
    EXPECT_TRUE(refused([](auto& s) { s.passages[0].source = 3; }, "passage 0 names source record 3 of 3"));
    EXPECT_TRUE(refused([](auto& s) { s.profiles[0].row_map.pop_back(); }, "maps 3 of 4 passages"));
    EXPECT_TRUE(refused([](auto& s) { s.profiles[0].vectors.pop_back(); }, "not whole rows of 2"));
    EXPECT_TRUE(refused([](auto& s) { s.profiles[0].dimension = 0; }, "dimension 0"));
    // What only the proof catches.
    EXPECT_TRUE(refused([](auto& s) { s.profiles[0].vectors[1] = std::numeric_limits<float>::infinity(); },
                        "does not verify: section 5 (vectors): vector row 0 holds a non-finite value"));
    EXPECT_TRUE(refused([](auto& s) { s.profiles[0].row_map[2] = 1; }, "resolves to more than one passage"));
    EXPECT_TRUE(refused([](auto& s) { s.profiles[0].metric = "hamming"; }, "has no known metric"));
    EXPECT_TRUE(refused([](auto& s) { s.passages[2].text = std::string("\xc3("); }, "text is not valid UTF-8"));
}

TEST(FormatV2Writer, PublishingIsWholeAndNeverReplacesAFile) {
    TempFile slot{".aprn"};
    const auto path = slot.path();
    std::filesystem::remove(path);
    auto written = v2::write_sealed(path, small_snapshot());
    ASSERT_TRUE(written.has_value()) << written.error();
    EXPECT_EQ(written->passages, 4u);
    EXPECT_EQ(written->sections, 6u);
    EXPECT_EQ(written->bytes, std::filesystem::file_size(path));
    const auto v = v2::verify_file(path, v2::Level::Full);
    EXPECT_TRUE(v.ok);
    EXPECT_EQ(written->manifest_sha, v.header.manifest_sha);

    // A second write is refused and the file is untouched.
    auto other = small_snapshot();
    other.generation = 4;
    const auto again = v2::write_sealed(path, other);
    ASSERT_FALSE(again.has_value());
    EXPECT_NE(again.error().find("already exists"), std::string::npos) << again.error();
    EXPECT_EQ(v2::verify_file(path, v2::Level::Lazy).header.generation, 3u);

    // A refused encoding publishes nothing.
    TempFile slot2{".aprn"};
    std::filesystem::remove(slot2.path());
    auto bad = small_snapshot();
    bad.profiles[0].row_map[2] = 1;
    EXPECT_FALSE(v2::write_sealed(slot2.path(), bad).has_value());
    EXPECT_FALSE(std::filesystem::exists(slot2.path()));
    for (const auto& entry : std::filesystem::directory_iterator(slot2.path().parent_path()))
        EXPECT_EQ(entry.path().string().find(slot2.path().filename().string() + ".tmp"), std::string::npos)
            << entry.path();
}

// ---- Read interface ---------------------------------------------------------------------

TEST(FormatV2Snapshot, AWrittenFileReopensAloneWithRowsRecordsVectorsAndExactNeighbours) {
    TempFile slot{".aprn"};
    std::filesystem::remove(slot.path());
    auto s = small_snapshot();
    s.profiles[0].model = "fixture-model";
    ASSERT_TRUE(v2::write_sealed(slot.path(), s).has_value());
    auto snap = v2::Snapshot::open(slot.path(), v2::Level::Full);
    ASSERT_TRUE(snap.has_value()) << snap.error();
    EXPECT_EQ(snap->rows(), 4u);
    EXPECT_EQ(snap->verification().checked.size(), 6u);
    EXPECT_NE(snap->manifest_json().find("\"model\":\"fixture-model\""), std::string_view::npos);

    EXPECT_FALSE(snap->row(0).text.has_value());
    EXPECT_EQ(snap->row(0).source, v2::kAbsent);
    EXPECT_EQ(snap->row(1).text, "second");
    EXPECT_EQ(snap->row(3).text, "third");
    EXPECT_EQ(snap->row(3).digest, digest_of_byte(9));
    EXPECT_EQ(snap->row(1).revision, digest_of_byte(3));
    EXPECT_EQ(snap->source_records(), 3u);
    EXPECT_EQ(snap->source_record(snap->row(1).source), "{\"n\":3}");
    EXPECT_EQ(snap->source_record(0), "{\"a\":\"x\",\"b\":1}");
    EXPECT_THROW((void)snap->row(4), std::out_of_range);

    ASSERT_EQ(snap->profiles().size(), 1u);
    const auto& p = snap->profiles()[0];
    EXPECT_EQ(p.id, "fixture");
    EXPECT_EQ(p.dimension, 2u);
    EXPECT_EQ(p.metric, "cosine");
    EXPECT_EQ(p.role, "passage");
    EXPECT_EQ(p.normalization, "l2");
    EXPECT_EQ(p.model, "fixture-model");
    EXPECT_EQ(p.vectors, 3u);
    EXPECT_TRUE(snap->vector(0, 0).empty());
    EXPECT_EQ(snap->vector(0, 1), (std::vector<float>{0, 1}));
    EXPECT_EQ(snap->vector(0, 2), (std::vector<float>{1, 0}));
    EXPECT_EQ(snap->vector(0, 3), (std::vector<float>{0.6f, 0.8f}));

    const std::vector<float> q{1, 0};
    const auto nn = snap->exact_top_k(0, q, 3);
    ASSERT_EQ(nn.size(), 3u);
    EXPECT_EQ(nn[0].row, 2u);
    EXPECT_DOUBLE_EQ(nn[0].distance, 0.0);
    EXPECT_EQ(nn[1].row, 3u);
    EXPECT_NEAR(nn[1].distance, 0.4, 1e-7);
    EXPECT_EQ(nn[2].row, 1u);
    EXPECT_EQ(snap->exact_top_k(0, q, 10).size(), 3u);  // the row without a vector is skipped
    // Ties go to the lower row.
    const std::vector<float> diag{1, 1};
    const auto tie = snap->exact_top_k(0, diag, 2);
    EXPECT_EQ(tie[0].row, 3u);
    EXPECT_EQ(tie[1].row, 1u);

    const std::vector<float> a{1, 2}, b{3, -1};
    EXPECT_DOUBLE_EQ(v2::exact_distance("l2", a, b), 13.0);
    EXPECT_DOUBLE_EQ(v2::exact_distance("ip", a, b), -1.0);
    EXPECT_NEAR(v2::exact_distance("cosine", a, b), 1.0 - 1.0 / (std::sqrt(5.0) * std::sqrt(10.0)), 1e-12);
}

TEST(FormatV2Snapshot, AFileThatDoesNotVerifyDoesNotOpen) {
    TempFile slot{".aprn"};
    std::filesystem::remove(slot.path());
    ASSERT_TRUE(v2::write_sealed(slot.path(), small_snapshot()).has_value());
    auto bytes = [&] {
        std::ifstream in(slot.path(), std::ios::binary);
        return std::vector<char>((std::istreambuf_iterator<char>(in)), {});
    }();
    const auto v = v2::verify_file(slot.path(), v2::Level::Lazy);
    for (const auto& e : v.entries)
        if (e.section_id == 5) bytes[e.offset] ^= 1;  // a vector byte
    {
        std::ofstream out(slot.path(), std::ios::binary | std::ios::trunc);
        out.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
    }
    EXPECT_TRUE(v2::Snapshot::open(slot.path(), v2::Level::Lazy).has_value());  // lazy reads only the manifest
    const auto full = v2::Snapshot::open(slot.path(), v2::Level::Full);
    ASSERT_FALSE(full.has_value());
    EXPECT_NE(full.error().find("section 5 (vectors): checksum mismatch"), std::string::npos) << full.error();
    EXPECT_FALSE(v2::Snapshot::open(slot.path().string() + ".none").has_value());
}

TEST(FormatV2Snapshot, EqualDistancesRankByRow) {
    v2::WriteSnapshot s;
    v2::WriteProfile p;
    p.id = "ties";
    p.dimension = 2;
    p.metric = "l2";
    for (uint8_t i = 0; i < 40; ++i) {
        s.passages.push_back({digest_of_byte(i), digest_of_byte(0), std::string("row"), v2::kAbsent});
        // Every fourth row is closer; the rest tie in groups.
        const float x = (i % 4 == 0) ? 0.0f : 1.0f;
        p.vectors.insert(p.vectors.end(), {x, 0.0f});
        p.row_map.push_back(39 - i);  // vector rows reversed, so file order is not vector order
    }
    // Re-lay the vectors to follow the reversed map.
    std::vector<float> laid(p.vectors.size());
    for (std::size_t i = 0; i < 40; ++i) {
        laid[2 * p.row_map[i]] = p.vectors[2 * i];
        laid[2 * p.row_map[i] + 1] = p.vectors[2 * i + 1];
    }
    p.vectors = laid;
    s.profiles.push_back(p);
    TempFile slot{".aprn"};
    std::filesystem::remove(slot.path());
    ASSERT_TRUE(v2::write_sealed(slot.path(), s).has_value());
    auto snap = v2::Snapshot::open(slot.path());
    ASSERT_TRUE(snap.has_value()) << snap.error();
    const std::vector<float> q{0, 0};
    const auto nn = snap->exact_top_k(0, q, 25);
    ASSERT_EQ(nn.size(), 25u);
    std::vector<uint64_t> got, want;
    for (const auto& n : nn) got.push_back(n.row);
    for (uint64_t r = 0; r < 40; r += 4) want.push_back(r);   // the ten closest, by row
    for (uint64_t r = 1; want.size() < 25; ++r)
        if (r % 4 != 0) want.push_back(r);                     // then the tied rest, by row
    EXPECT_EQ(got, want);
}

TEST(FormatV2Snapshot, EveryFlippedBitOutsideAlignmentPaddingAndEveryTruncationIsRefused) {
    // Hardening (spec Part 05, STO-02): a written image with any single bit
    // flipped, or cut at any length, is refused by full verification with an
    // Error diagnostic, and opening it fails with a message, never a crash.
    // The one exception is the external alignment padding between sections:
    // the spec hashes "the exact stored section bytes excluding external
    // alignment padding" and gives padding no value, so a flip there leaves
    // the data intact and the file is read as before. The writer pads with
    // zeros.
    const auto image = v2::encode(small_snapshot());
    ASSERT_TRUE(image.has_value()) << image.error();
    const auto clean = v2::verify(*image, v2::Level::Full);
    ASSERT_TRUE(clean.ok);
    std::vector<bool> padding(image->size(), false);
    for (std::size_t k = 0; k < clean.entries.size(); ++k) {
        const auto end = clean.entries[k].offset + clean.entries[k].stored_bytes;
        const auto next = k + 1 < clean.entries.size() ? clean.entries[k + 1].offset : image->size();
        for (auto b = end; b < next; ++b) padding[b] = true;
    }
    std::size_t gap = 0;
    for (std::size_t b = 0; b < image->size(); ++b)
        if (padding[b]) {
            ++gap;
            EXPECT_EQ((*image)[b], std::byte{0}) << "padding byte " << b;
        }
    ASSERT_GT(gap, 0u);  // the fixture has gaps to exercise

    const auto refused = [](const v2::Verification& v) {
        return !v.ok && v.errors() > 0 && !v.diagnostics.empty() && !v.diagnostics.front().message.empty();
    };
    std::vector<std::string> wrong;
    for (std::size_t at = 0; at < image->size(); ++at)
        for (int bit = 0; bit < 8; ++bit) {
            auto damaged = *image;
            damaged[at] ^= static_cast<std::byte>(1u << bit);
            const auto v = v2::verify(damaged, v2::Level::Full);
            if (padding[at] ? !v.ok : !refused(v))
                wrong.push_back((padding[at] ? "padding byte " : "byte ") + std::to_string(at) + " bit " +
                                std::to_string(bit));
            // Opening the same image (sampled: one bit a byte) agrees.
            if (bit == static_cast<int>(at % 8)) {
                const auto s = v2::Snapshot::from_image(damaged, v2::Level::Full, "damaged");
                if (s.has_value() != padding[at]) wrong.push_back("open: byte " + std::to_string(at));
                else if (!s.has_value() && s.error().empty()) wrong.push_back("no message: byte " + std::to_string(at));
            }
        }
    EXPECT_TRUE(wrong.empty()) << wrong.size() << " of " << image->size() * 8 << " flips misjudged, first "
                               << (wrong.empty() ? "" : wrong.front());

    // Padding of any value reads the same snapshot.
    auto filled = *image;
    for (std::size_t b = 0; b < filled.size(); ++b)
        if (padding[b]) filled[b] = std::byte{0xff};
    const auto a = v2::Snapshot::from_image(*image, v2::Level::Full, "clean");
    const auto f = v2::Snapshot::from_image(filled, v2::Level::Full, "filled");
    ASSERT_TRUE(a.has_value() && f.has_value());
    EXPECT_EQ(f->verification().entries.size(), a->verification().entries.size());
    EXPECT_EQ(f->verification().checked, a->verification().checked);

    for (std::size_t len = 0; len < image->size(); ++len) {
        const std::vector<std::byte> cut(image->begin(), image->begin() + static_cast<std::ptrdiff_t>(len));
        EXPECT_TRUE(refused(v2::verify(cut, v2::Level::Lazy))) << "cut at " << len << " of " << image->size();
        EXPECT_FALSE(v2::Snapshot::from_image(cut, v2::Level::Lazy, "cut").has_value()) << "cut at " << len;
    }
    // A byte appended after the sealed length is refused: the header names
    // the exact length.
    auto longer = *image;
    longer.push_back(std::byte{0});
    EXPECT_TRUE(refused(v2::verify(longer, v2::Level::Lazy)));
}
