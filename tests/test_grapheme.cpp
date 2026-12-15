// tests/test_grapheme.cpp
// ============================================================================
// Apeiron — extended grapheme cluster boundaries (UAX #29; spec ING-02, T07)
// ============================================================================
//
// Every case of the Unicode GraphemeBreakTest suite (tests/data, 14.0, the
// version the tables are generated from) holds at every code point
// boundary, and the chunker never cuts a cluster: Hangul syllables built
// from jamo, Indic spacing marks and conjuncts (GB9c, Unicode 15.1), emoji
// ZWJ sequences and flags, which pair up.
// ============================================================================

#include "apeiron/systems/Ingest.hpp"

#include <gtest/gtest.h>

#include <fstream>
#include <sstream>
#include <string>
#include <vector>

using apeiron::systems::grapheme_boundary;

namespace {

/// UTF-8 bytes of a code point. Surrogates (the suite uses U+D800 as a
/// control) are encoded the generalized way, as three bytes.
void append_utf8(std::string& out, char32_t c)
{
    if (c < 0x80) {
        out += static_cast<char>(c);
    } else if (c < 0x800) {
        out += static_cast<char>(0xC0 | (c >> 6));
        out += static_cast<char>(0x80 | (c & 0x3F));
    } else if (c < 0x10000) {
        out += static_cast<char>(0xE0 | (c >> 12));
        out += static_cast<char>(0x80 | ((c >> 6) & 0x3F));
        out += static_cast<char>(0x80 | (c & 0x3F));
    } else {
        out += static_cast<char>(0xF0 | (c >> 18));
        out += static_cast<char>(0x80 | ((c >> 12) & 0x3F));
        out += static_cast<char>(0x80 | ((c >> 6) & 0x3F));
        out += static_cast<char>(0x80 | (c & 0x3F));
    }
}

std::string utf8(std::initializer_list<char32_t> cps)
{
    std::string s;
    for (char32_t c : cps) append_utf8(s, c);
    return s;
}

/// The byte offsets where `s` splits into clusters (excluding 0 and size).
std::vector<std::size_t> cuts(const std::string& s)
{
    std::vector<std::size_t> out;
    for (std::size_t p = 1; p < s.size(); ++p) {
        if (grapheme_boundary(s, p)) out.push_back(p);
    }
    return out;
}

}  // namespace

TEST(Grapheme, UnicodeConformanceSuite)
{
    std::ifstream in(std::string(APEIRON_SOURCE_DIR) + "/tests/data/GraphemeBreakTest-14.0.0.txt");
    ASSERT_TRUE(in.good());
    std::string line;
    std::size_t cases = 0;
    while (std::getline(in, line)) {
        line = line.substr(0, line.find('#'));
        if (line.find_first_not_of(" \t") == std::string::npos) continue;
        std::istringstream fields(line);
        std::string token;
        std::string text;
        std::vector<std::pair<std::size_t, bool>> expect;  // byte offset, boundary
        while (fields >> token) {
            if (token == "\xC3\xB7") {          // ÷
                expect.emplace_back(text.size(), true);
            } else if (token == "\xC3\x97") {   // ×
                expect.emplace_back(text.size(), false);
            } else {
                append_utf8(text, static_cast<char32_t>(std::stoul(token, nullptr, 16)));
            }
        }
        ++cases;
        for (const auto& [at, boundary] : expect) {
            EXPECT_EQ(grapheme_boundary(text, at), boundary) << line << " at byte " << at;
        }
    }
    EXPECT_EQ(cases, 602u);
}

TEST(Grapheme, ScriptsAndSequencesStayWhole)
{
    // Hangul from conjoining jamo: L V T is one syllable; two syllables split once.
    const std::string jamo = utf8({0x1100, 0x1161, 0x11A8, 0x1100, 0x1161});
    EXPECT_EQ(cuts(jamo), std::vector<std::size_t>{9});
    // A precomposed LV syllable takes a trailing T jamo.
    EXPECT_TRUE(cuts(utf8({0xAC00, 0x11A8})).empty());
    // Devanagari: consonant + spacing vowel sign is one cluster (GB9a).
    EXPECT_TRUE(cuts(utf8({0x0915, 0x093F})).empty());
    // Devanagari conjunct ksha: KA VIRAMA SSA is one cluster (GB9c, 15.1).
    EXPECT_TRUE(cuts(utf8({0x0915, 0x094D, 0x0937})).empty());
    // ... and a ZWJ between virama and consonant does not break it either.
    EXPECT_TRUE(cuts(utf8({0x0915, 0x094D, 0x200D, 0x0937})).empty());
    // Two consonants without a virama are two clusters.
    EXPECT_EQ(cuts(utf8({0x0915, 0x0937})).size(), 1u);
    // Emoji ZWJ sequence (woman, ZWJ, laptop) is one cluster; ZWJ before a letter is not.
    EXPECT_TRUE(cuts(utf8({0x1F469, 0x200D, 0x1F4BB})).empty());
    EXPECT_EQ(cuts(utf8({0x0061, 0x200D, 0x0062})), std::vector<std::size_t>{4});
    // Three flags' worth of regional indicators pair from the left.
    const std::string flags = utf8({0x1F1E7, 0x1F1F7, 0x1F1EF, 0x1F1F5, 0x1F1FA});
    EXPECT_EQ(cuts(flags), (std::vector<std::size_t>{8, 16}));
    // Prepend attaches forward (Arabic number sign before a digit).
    EXPECT_TRUE(cuts(utf8({0x0600, 0x0661})).empty());
    // CR LF stays together; LF then a letter splits.
    EXPECT_EQ(cuts("\r\na"), std::vector<std::size_t>{2});
}

TEST(Grapheme, ChunksNeverCutACluster)
{
    // A long run of conjuncts and jamo syllables with no whitespace, cut
    // with a chunk size that falls inside clusters.
    std::string text;
    for (int i = 0; i < 40; ++i) {
        text += utf8({0x0915, 0x094D, 0x0937, 0x093F});   // 12 bytes
        text += utf8({0x1100, 0x1161, 0x11A8});            // 9 bytes
    }
    for (uint32_t size : {5u, 7u, 13u, 20u}) {
        SCOPED_TRACE(size);
        apeiron::systems::DocumentChunker chunker({.chunk_size = size, .chunk_overlap = 0,
                                                   .min_chunk_len = 1});
        const auto chunks = chunker.chunk(text, 0);
        ASSERT_FALSE(chunks.empty());
        std::size_t covered = 0;
        for (const auto& c : chunks) {
            EXPECT_TRUE(grapheme_boundary(text, c.char_offset));
            EXPECT_TRUE(grapheme_boundary(text, c.char_offset + c.text.size()));
            EXPECT_EQ(text.compare(c.char_offset, c.text.size(), c.text), 0);
            covered = std::max<std::size_t>(covered, c.char_offset + c.text.size());
        }
        EXPECT_EQ(covered, text.size());
    }
}
