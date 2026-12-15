// ============================================================================
// Grapheme.cpp — extended grapheme cluster boundaries (UAX #29)
// ============================================================================
//
// The chunker may begin or end a chunk only on a cluster boundary (spec
// v1.1 ING-02). This is the UAX #29 extended grapheme cluster algorithm,
// rules GB3–GB13, over the Grapheme_Cluster_Break and
// Extended_Pictographic tables generated from the Unicode Character
// Database (scripts/gen_grapheme_tables.py; currently 14.0), checked
// against the Unicode GraphemeBreakTest suite. It adds GB9c from Unicode
// 15.1: an Indic conjunct (consonant, virama, consonant) in Devanagari,
// Bengali, Gujarati, Oriya, Telugu and Malayalam stays one cluster. That
// rule's Indic_Conjunct_Break values are listed here, since the 14.0
// database predates them.
// ============================================================================

#include "apeiron/systems/Ingest.hpp"

#include <algorithm>
#include <cstdint>
#include <optional>
#include <utility>

namespace apeiron::systems {

namespace {

enum class Gcb : uint8_t {
    Other, CR, LF, Control, Extend, ZWJ, Regional_Indicator, Prepend, SpacingMark,
    L, V, T, LV, LVT,
};

struct GraphemeRange {
    char32_t lo;
    char32_t hi;
    Gcb cls;
};

#include "GraphemeTables.inc"

template <std::size_t N>
const GraphemeRange* find(const GraphemeRange (&table)[N], char32_t c) noexcept
{
    const auto* it = std::upper_bound(std::begin(table), std::end(table), c,
                                      [](char32_t v, const GraphemeRange& r) { return v < r.lo; });
    if (it == std::begin(table)) return nullptr;
    --it;
    return c <= it->hi ? it : nullptr;
}

Gcb gcb(char32_t c) noexcept
{
    if (c >= 0xAC00 && c <= 0xD7A3) return (c - 0xAC00) % 28 == 0 ? Gcb::LV : Gcb::LVT;
    const auto* r = find(kGraphemeBreak, c);
    return r ? r->cls : Gcb::Other;
}

bool extended_pictographic(char32_t c) noexcept { return find(kExtendedPictographic, c) != nullptr; }

/// Indic_Conjunct_Break=Linker (Unicode 15.1): the viramas of the six scripts.
bool incb_linker(char32_t c) noexcept
{
    return c == 0x094D || c == 0x09CD || c == 0x0ACD || c == 0x0B4D || c == 0x0C4D || c == 0x0D4D;
}

/// Indic_Conjunct_Break=Consonant (Unicode 15.1).
bool incb_consonant(char32_t c) noexcept
{
    static constexpr std::pair<char32_t, char32_t> kRanges[] = {
        {0x0915, 0x0939}, {0x0958, 0x095F}, {0x0978, 0x097F},                    // Devanagari
        {0x0995, 0x09A8}, {0x09AA, 0x09B0}, {0x09B2, 0x09B2}, {0x09B6, 0x09B9},  // Bengali
        {0x09DC, 0x09DD}, {0x09DF, 0x09DF}, {0x09F0, 0x09F1},
        {0x0A95, 0x0AA8}, {0x0AAA, 0x0AB0}, {0x0AB2, 0x0AB3}, {0x0AB5, 0x0AB9},  // Gujarati
        {0x0AF9, 0x0AF9},
        {0x0B15, 0x0B28}, {0x0B2A, 0x0B30}, {0x0B32, 0x0B33}, {0x0B35, 0x0B39},  // Oriya
        {0x0B5C, 0x0B5D}, {0x0B5F, 0x0B5F}, {0x0B71, 0x0B71},
        {0x0C15, 0x0C28}, {0x0C2A, 0x0C39}, {0x0C58, 0x0C5A},                    // Telugu
        {0x0D15, 0x0D3A},                                                        // Malayalam
    };
    for (const auto& [lo, hi] : kRanges) {
        if (c >= lo && c <= hi) return true;
    }
    return false;
}

/// The code point starting at byte p (U+FFFD for a malformed sequence)
/// and its byte length (1 for a malformed byte, so a scan always moves).
std::pair<char32_t, std::size_t> decode_at(std::string_view t, std::size_t p) noexcept
{
    const auto b0 = static_cast<unsigned char>(t[p]);
    if (b0 < 0x80) return {b0, 1};
    std::size_t len = 0;
    char32_t cp = 0;
    if ((b0 & 0xE0) == 0xC0) { len = 2; cp = b0 & 0x1F; }
    else if ((b0 & 0xF0) == 0xE0) { len = 3; cp = b0 & 0x0F; }
    else if ((b0 & 0xF8) == 0xF0) { len = 4; cp = b0 & 0x07; }
    else return {0xFFFD, 1};
    if (p + len > t.size()) return {0xFFFD, 1};
    for (std::size_t i = 1; i < len; ++i) {
        const auto b = static_cast<unsigned char>(t[p + i]);
        if ((b & 0xC0) != 0x80) return {0xFFFD, 1};
        cp = (cp << 6) | (b & 0x3F);
    }
    return {cp, len};
}

/// The code point that ends at byte `end` and where it starts; U+FFFD
/// for bytes that do not decode to a sequence ending exactly there.
std::pair<char32_t, std::size_t> decode_before(std::string_view t, std::size_t end) noexcept
{
    std::size_t q = end - 1;
    while (q > 0 && end - q < 4 && (static_cast<unsigned char>(t[q]) & 0xC0) == 0x80) --q;
    const auto [cp, len] = decode_at(t, q);
    if (q + len != end) return {0xFFFD, end - 1};
    return {cp, q};
}

bool control(Gcb g) noexcept { return g == Gcb::Control || g == Gcb::CR || g == Gcb::LF; }

}  // namespace

bool grapheme_boundary(std::string_view t, std::size_t p) noexcept
{
    if (p == 0 || p >= t.size()) return true;                          // GB1, GB2
    if ((static_cast<unsigned char>(t[p]) & 0xC0) == 0x80) return false;  // inside a sequence
    const char32_t cur = decode_at(t, p).first;
    const auto [prev, prev_start] = decode_before(t, p);
    const Gcb a = gcb(prev);
    const Gcb b = gcb(cur);

    if (a == Gcb::CR && b == Gcb::LF) return false;                       // GB3
    if (control(a) || control(b)) return true;                            // GB4, GB5
    if (a == Gcb::L && (b == Gcb::L || b == Gcb::V || b == Gcb::LV || b == Gcb::LVT)) {
        return false;                                                     // GB6
    }
    if ((a == Gcb::LV || a == Gcb::V) && (b == Gcb::V || b == Gcb::T)) return false;  // GB7
    if ((a == Gcb::LVT || a == Gcb::T) && b == Gcb::T) return false;      // GB8
    if (b == Gcb::Extend || b == Gcb::ZWJ) return false;                  // GB9
    if (b == Gcb::SpacingMark) return false;                              // GB9a
    if (a == Gcb::Prepend) return false;                                  // GB9b

    // GB9c: Consonant [Extend Linker]* Linker [Extend Linker]* x Consonant.
    if (incb_consonant(cur)) {
        bool linker = false;
        std::size_t at = p;
        while (at > 0) {
            const auto [c, start] = decode_before(t, at);
            if (incb_linker(c)) {
                linker = true;
            } else if (gcb(c) != Gcb::Extend && gcb(c) != Gcb::ZWJ) {
                if (linker && incb_consonant(c)) return false;
                break;
            }
            at = start;
        }
    }

    // GB11: ExtPict Extend* ZWJ x ExtPict.
    if (a == Gcb::ZWJ && extended_pictographic(cur)) {
        std::size_t at = prev_start;
        while (at > 0) {
            const auto [c, start] = decode_before(t, at);
            if (gcb(c) == Gcb::Extend) {
                at = start;
                continue;
            }
            if (extended_pictographic(c)) return false;
            break;
        }
    }

    // GB12, GB13: regional indicators pair up from the start of their run.
    if (a == Gcb::Regional_Indicator && b == Gcb::Regional_Indicator) {
        std::size_t run = 0;
        std::size_t at = p;
        while (at > 0) {
            const auto [c, start] = decode_before(t, at);
            if (gcb(c) != Gcb::Regional_Indicator) break;
            ++run;
            at = start;
        }
        return run % 2 == 0;
    }
    return true;                                                          // GB999
}

}  // namespace apeiron::systems
