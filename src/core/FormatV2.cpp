// src/core/FormatV2.cpp
// ============================================================================
// Apeiron — format 2 reader and verifier (see FormatV2.hpp)
// ============================================================================

#include "apeiron/core/FormatV2.hpp"

#include "apeiron/util/Json.hpp"

#include <confy/Value.hpp>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iterator>
#include <map>
#include <optional>
#include <set>
#include <sstream>

namespace apeiron::core::v2 {

namespace {

// ---- Bounded little-endian decoding -------------------------------------------

uint16_t u16_at(std::span<const std::byte> b, std::size_t at) {
    return static_cast<uint16_t>(std::to_integer<uint16_t>(b[at]) |
                                 (std::to_integer<uint16_t>(b[at + 1]) << 8));
}
uint32_t u32_at(std::span<const std::byte> b, std::size_t at) {
    uint32_t v = 0;
    for (std::size_t i = 0; i < 4; ++i) v |= std::to_integer<uint32_t>(b[at + i]) << (8 * i);
    return v;
}
uint64_t u64_at(std::span<const std::byte> b, std::size_t at) {
    uint64_t v = 0;
    for (std::size_t i = 0; i < 8; ++i) v |= std::to_integer<uint64_t>(b[at + i]) << (8 * i);
    return v;
}
Sha256::Digest digest_at(std::span<const std::byte> b, std::size_t at) {
    Sha256::Digest d{};
    for (std::size_t i = 0; i < d.size(); ++i) d[i] = std::to_integer<uint8_t>(b[at + i]);
    return d;
}
Sha256::Digest sha_of(std::span<const std::byte> b) {
    Sha256 h;
    h.update(b);
    return h.finish();
}

bool add_ok(uint64_t a, uint64_t b, uint64_t& out) { return !__builtin_add_overflow(a, b, &out); }
bool mul_ok(uint64_t a, uint64_t b, uint64_t& out) { return !__builtin_mul_overflow(a, b, &out); }

std::string hex64(uint64_t v) {
    std::ostringstream s;
    s << "0x" << std::hex << v;
    return s.str();
}

std::string type_name(uint32_t type) {
    switch (static_cast<SectionType>(type)) {
    case SectionType::Manifest:   return "manifest";
    case SectionType::Passages:   return "passages";
    case SectionType::Text:       return "text";
    case SectionType::Vectors:    return "vectors";
    case SectionType::Sources:    return "sources";
    case SectionType::AnnIndex:   return "ann_index";
    case SectionType::Projection: return "projection";
    case SectionType::Analysis:   return "analysis";
    case SectionType::RowMap:     return "row_map";
    case SectionType::Lexical:    return "lexical";
    }
    return "type " + std::to_string(type);
}

bool known_type(uint32_t type) { return type >= 1 && type <= 10; }

/// Optional accelerators and reports: a failing one is quarantined.
bool accelerator(uint32_t type) {
    return type == static_cast<uint32_t>(SectionType::AnnIndex) ||
           type == static_cast<uint32_t>(SectionType::Projection) ||
           type == static_cast<uint32_t>(SectionType::Analysis) ||
           type == static_cast<uint32_t>(SectionType::Lexical);
}

bool valid_utf8(std::span<const std::byte> s) {
    std::size_t i = 0;
    while (i < s.size()) {
        const auto c = std::to_integer<uint8_t>(s[i]);
        std::size_t n = 0;
        uint32_t cp = 0;
        if (c < 0x80) { ++i; continue; }
        if ((c & 0xE0) == 0xC0) { n = 1; cp = c & 0x1F; }
        else if ((c & 0xF0) == 0xE0) { n = 2; cp = c & 0x0F; }
        else if ((c & 0xF8) == 0xF0) { n = 3; cp = c & 0x07; }
        else return false;
        if (i + n >= s.size()) return false;  // needs bytes i+1 .. i+n
        for (std::size_t k = 1; k <= n; ++k) {
            const auto cc = std::to_integer<uint8_t>(s[i + k]);
            if ((cc & 0xC0) != 0x80) return false;
            cp = (cp << 6) | (cc & 0x3F);
        }
        if ((n == 1 && cp < 0x80) || (n == 2 && cp < 0x800) || (n == 3 && cp < 0x10000) ||
            cp > 0x10FFFF || (cp >= 0xD800 && cp <= 0xDFFF))
            return false;
        i += n + 1;
    }
    return true;
}

std::string_view as_text(std::span<const std::byte> b) {
    return {reinterpret_cast<const char*>(b.data()), b.size()};
}

struct Checker {
    std::span<const std::byte> file;
    Verification& out;

    void error(uint64_t section, std::string message) {
        out.diagnostics.push_back({Diagnostic::Kind::Error, section, std::move(message)});
    }
    void note(Diagnostic::Kind kind, uint64_t section, std::string message) {
        out.diagnostics.push_back({kind, section, std::move(message)});
    }
    std::string where(const Entry& e) const {
        return "section " + std::to_string(e.section_id) + " (" + type_name(e.type) + ")";
    }
    std::span<const std::byte> bytes_of(const Entry& e) const {
        return file.subspan(static_cast<std::size_t>(e.offset), static_cast<std::size_t>(e.stored_bytes));
    }
};

} // namespace

std::string_view diagnostic_kind_name(Diagnostic::Kind kind) noexcept {
    switch (kind) {
    case Diagnostic::Kind::Error:       return "error";
    case Diagnostic::Kind::Skipped:     return "skipped";
    case Diagnostic::Kind::Quarantined: return "quarantined";
    }
    return "error";
}

std::size_t Verification::errors() const noexcept {
    return static_cast<std::size_t>(std::count_if(diagnostics.begin(), diagnostics.end(), [](const Diagnostic& d) {
        return d.kind == Diagnostic::Kind::Error;
    }));
}

bool has_v2_magic(std::span<const std::byte> bytes) noexcept {
    if (bytes.size() < kMagic.size()) return false;
    for (std::size_t i = 0; i < kMagic.size(); ++i)
        if (std::to_integer<uint8_t>(bytes[i]) != kMagic[i]) return false;
    return true;
}

Verification verify(std::span<const std::byte> file, Level level) {
    Verification out;
    out.level = level;
    Checker c{file, out};
    const auto finish = [&out]() -> Verification {
        out.ok = out.errors() == 0;
        return out;
    };

    // ---- Header -------------------------------------------------------------------
    if (!has_v2_magic(file)) {
        c.error(kAbsent, "not a format 2 file (magic mismatch)");
        return finish();
    }
    if (file.size() < kHeaderSize) {
        c.error(kAbsent, "file is " + std::to_string(file.size()) + " bytes, shorter than the 4096-byte header");
        return finish();
    }
    Header& h = out.header;
    h.major = u16_at(file, 8);
    h.minor = u16_at(file, 10);
    h.header_size = u32_at(file, 12);
    h.file_length = u64_at(file, 16);
    h.generation = u64_at(file, 24);
    h.manifest_sha = digest_at(file, 32);
    h.directory_sha = digest_at(file, 64);
    h.directory_offset = u64_at(file, 96);
    h.entry_count = u32_at(file, 104);
    h.entry_stride = u32_at(file, 108);
    h.required_features = u64_at(file, 112);
    h.optional_features = u64_at(file, 120);
    h.header_sha = digest_at(file, 128);

    if (h.major != 2) {
        c.error(kAbsent, "unknown major version " + std::to_string(h.major));
        return finish();
    }
    out.read_only = h.minor > 0;
    if (h.header_size != kHeaderSize) {
        c.error(kAbsent, "header size " + std::to_string(h.header_size) + ", expected 4096");
        return finish();
    }
    if (h.file_length != file.size()) {
        c.error(kAbsent, "sealed length " + std::to_string(h.file_length) + " but the file is " +
                             std::to_string(file.size()) + " bytes");
        return finish();
    }
    {
        std::vector<std::byte> header(file.begin(), file.begin() + kHeaderSize);
        std::fill(header.begin() + 128, header.begin() + 160, std::byte{0});
        if (sha_of(header) != h.header_sha) {
            c.error(kAbsent, "header checksum mismatch");
            return finish();
        }
    }
    if (h.minor == 0 &&
        std::any_of(file.begin() + 160, file.begin() + kHeaderSize, [](std::byte b) { return b != std::byte{0}; }))
        c.error(kAbsent, "header bytes 160-4095 are not zero");
    if (h.required_features != 0)
        c.error(kAbsent, "unknown required feature mask " + hex64(h.required_features));

    // ---- Directory ------------------------------------------------------------------
    if (h.entry_stride != kEntryStride && !(h.minor > 0 && h.entry_stride > kEntryStride)) {
        c.error(kAbsent, "entry stride " + std::to_string(h.entry_stride) + ", expected 96");
        return finish();
    }
    uint64_t dir_bytes = 0;
    uint64_t dir_end = 0;
    if (h.directory_offset < kHeaderSize || h.directory_offset % kSectionAlignment != 0) {
        c.error(kAbsent, "directory offset " + std::to_string(h.directory_offset) +
                             " is not 64-byte aligned after the header");
        return finish();
    }
    if (!mul_ok(h.entry_count, h.entry_stride, dir_bytes) || !add_ok(h.directory_offset, dir_bytes, dir_end) ||
        dir_end > file.size()) {
        c.error(kAbsent, "directory of " + std::to_string(h.entry_count) + " entries runs past the file end");
        return finish();
    }
    const auto dir = file.subspan(static_cast<std::size_t>(h.directory_offset), static_cast<std::size_t>(dir_bytes));
    if (sha_of(dir) != h.directory_sha) {
        c.error(kAbsent, "directory checksum mismatch");
        return finish();
    }

    out.entries.reserve(h.entry_count);
    for (uint32_t i = 0; i < h.entry_count; ++i) {
        const std::size_t at = static_cast<std::size_t>(i) * h.entry_stride;
        Entry e;
        e.type = u32_at(dir, at);
        e.version = u16_at(dir, at + 4);
        e.flags = u16_at(dir, at + 6);
        e.section_id = u64_at(dir, at + 8);
        e.offset = u64_at(dir, at + 16);
        e.stored_bytes = u64_at(dir, at + 24);
        e.raw_bytes = u64_at(dir, at + 32);
        e.row_count = u64_at(dir, at + 40);
        e.stride = u32_at(dir, at + 48);
        e.alignment = u32_at(dir, at + 52);
        e.sha = digest_at(dir, at + 56);
        if (h.minor == 0 && u64_at(dir, at + 88) != 0)
            c.error(e.section_id, c.where(e) + ": reserved entry bytes 88-95 are not zero");
        out.entries.push_back(e);
    }

    // ---- Entries: identity, bounds, alignment, counts -------------------------------
    std::vector<bool> in_bounds(out.entries.size(), false);
    for (std::size_t i = 0; i < out.entries.size(); ++i) {
        const Entry& e = out.entries[i];
        const std::string w = c.where(e);
        if (i > 0) {
            const uint64_t prev = out.entries[i - 1].section_id;
            if (e.section_id == prev) c.error(e.section_id, "duplicate section id " + std::to_string(e.section_id));
            else if (e.section_id < prev)
                c.error(e.section_id, "directory is not in ascending section id order at " + std::to_string(e.section_id));
        }
        if ((e.flags & static_cast<uint16_t>(~kFlagRequired)) != 0 && h.minor == 0)
            c.error(e.section_id, w + ": reserved flag bits " + hex64(static_cast<uint16_t>(e.flags & static_cast<uint16_t>(~kFlagRequired))));
        if (!known_type(e.type)) {
            if (e.required()) c.error(e.section_id, w + ": unsupported required section");
            else c.note(Diagnostic::Kind::Skipped, e.section_id, w + ": optional section of an unknown type, skipped");
        }
        if (e.alignment == 0 || !std::has_single_bit(e.alignment)) {
            c.error(e.section_id, w + ": invalid alignment " + std::to_string(e.alignment));
            continue;
        }
        if (e.offset % std::max<uint64_t>(kSectionAlignment, e.alignment) != 0) {
            c.error(e.section_id, w + ": offset " + std::to_string(e.offset) + " is not aligned");
            continue;
        }
        if (e.stored_bytes != e.raw_bytes) {
            c.error(e.section_id, w + ": stored and raw lengths differ (no codec in 2.0)");
            continue;
        }
        uint64_t end = 0;
        if (!add_ok(e.offset, e.stored_bytes, end) || end > file.size() || e.offset < dir_end) {
            c.error(e.section_id, w + ": range [" + std::to_string(e.offset) + ", +" +
                                      std::to_string(e.stored_bytes) + ") is outside the section area");
            continue;
        }
        if (e.stride > 0) {
            uint64_t expect = 0;
            if (!mul_ok(e.row_count, e.stride, expect) || expect != e.raw_bytes) {
                c.error(e.section_id, w + ": " + std::to_string(e.row_count) + " rows of " +
                                          std::to_string(e.stride) + " bytes do not make " +
                                          std::to_string(e.raw_bytes));
                continue;
            }
        }
        in_bounds[i] = true;
    }
    {
        std::vector<std::pair<uint64_t, uint64_t>> ranges;  // (start, entry index)
        for (std::size_t i = 0; i < out.entries.size(); ++i)
            if (in_bounds[i] && out.entries[i].stored_bytes > 0)
                ranges.push_back({out.entries[i].offset, i});
        std::sort(ranges.begin(), ranges.end());
        uint64_t prev_end = dir_end;
        uint64_t prev_id = kAbsent;
        for (const auto& [start, idx] : ranges) {
            const Entry& e = out.entries[idx];
            if (start < prev_end) {
                c.error(e.section_id, c.where(e) + " overlaps " +
                                          (prev_id == kAbsent ? std::string("the directory")
                                                              : "section " + std::to_string(prev_id)));
            }
            prev_end = std::max(prev_end, start + e.stored_bytes);
            prev_id = e.section_id;
        }
    }

    std::map<uint64_t, std::size_t> by_id;
    std::map<uint32_t, std::vector<std::size_t>> by_type;
    for (std::size_t i = 0; i < out.entries.size(); ++i) {
        by_id.emplace(out.entries[i].section_id, i);
        by_type[out.entries[i].type].push_back(i);
    }
    const auto count_of = [&](SectionType t) { return by_type[static_cast<uint32_t>(t)].size(); };
    if (count_of(SectionType::Manifest) != 1)
        c.error(kAbsent, std::to_string(count_of(SectionType::Manifest)) + " manifest sections, expected exactly one");
    if (count_of(SectionType::Passages) != 1)
        c.error(kAbsent, std::to_string(count_of(SectionType::Passages)) + " passage sections, expected exactly one");
    if (out.errors() > 0) return finish();

    // ---- Manifest (both levels) ------------------------------------------------------
    const std::size_t mi = by_type[static_cast<uint32_t>(SectionType::Manifest)].front();
    const Entry& me = out.entries[mi];
    const auto mbytes = c.bytes_of(me);
    const auto msha = sha_of(mbytes);
    if (msha != me.sha || msha != h.manifest_sha) {
        c.error(me.section_id, "manifest checksum mismatch");
        return finish();
    }
    out.checked.push_back(me.section_id);
    if (!valid_utf8(mbytes)) {
        c.error(me.section_id, "manifest is not valid UTF-8");
        return finish();
    }
    confy::Value m;
    try {
        m = confy::Value::parse(as_text(mbytes));
    } catch (const std::exception& ex) {
        c.error(me.section_id, std::string("manifest is not JSON: ") + ex.what());
        return finish();
    }
    if (!m.is_object()) {
        c.error(me.section_id, "manifest is not a JSON object");
        return finish();
    }
    if (m.dump() != as_text(mbytes))
        c.error(me.section_id, "manifest is not in canonical form (compact, keys sorted)");
    if (!m.contains("format") || !m["format"].is_string() ||
        m["format"].get<std::string>().rfind("aprn/2.", 0) != 0)
        c.error(me.section_id, "manifest format is not aprn/2.x");

    // A reference {"section": ID, ...} to a section of `type`.
    const auto ref = [&](const confy::Value& v, std::string_view what, SectionType type) -> std::optional<std::size_t> {
        if (!v.is_object() || !v.contains("section") || !v["section"].is_number_unsigned()) {
            c.error(me.section_id, "manifest " + std::string(what) + " has no section id");
            return std::nullopt;
        }
        const uint64_t id = v["section"].get<uint64_t>();
        const auto it = by_id.find(id);
        if (it == by_id.end()) {
            c.error(me.section_id, "manifest " + std::string(what) + " names section " + std::to_string(id) +
                                       ", which the directory does not hold");
            return std::nullopt;
        }
        if (out.entries[it->second].type != static_cast<uint32_t>(type)) {
            c.error(me.section_id, "manifest " + std::string(what) + " names section " + std::to_string(id) +
                                       " of type " + type_name(out.entries[it->second].type) + ", not " +
                                       type_name(static_cast<uint32_t>(type)));
            return std::nullopt;
        }
        return it->second;
    };
    const auto rows_of = [&](const confy::Value& v, std::string_view what, const Entry& e) {
        if (!v.contains("rows") || !v["rows"].is_number_unsigned() || v["rows"].get<uint64_t>() != e.row_count)
            c.error(me.section_id, "manifest " + std::string(what) + " rows do not match section " +
                                       std::to_string(e.section_id) + " (" + std::to_string(e.row_count) + " rows)");
    };

    std::optional<std::size_t> pi, ti, si;
    if (m.contains("passages")) {
        pi = ref(m["passages"], "passages", SectionType::Passages);
        if (pi) {
            rows_of(m["passages"], "passages", out.entries[*pi]);
            if (out.entries[*pi].stride != kPassageStride)
                c.error(out.entries[*pi].section_id, "passage rows have stride " +
                                                         std::to_string(out.entries[*pi].stride) + ", expected 96");
        }
    } else {
        c.error(me.section_id, "manifest has no passages member");
    }
    if (m.contains("text") && !m["text"].is_null()) ti = ref(m["text"], "text", SectionType::Text);
    if (m.contains("sources") && !m["sources"].is_null()) {
        si = ref(m["sources"], "sources", SectionType::Sources);
        if (si) {
            rows_of(m["sources"], "sources", out.entries[*si]);
            if (!m["sources"].contains("schema") || !m["sources"]["schema"].is_string())
                c.error(me.section_id, "manifest sources declare no schema revision");
        }
    }
    struct Profile {
        std::string id;
        uint64_t dimension = 0;
        std::size_t vectors = 0;
        std::size_t row_map = 0;
    };
    std::vector<Profile> profiles;
    std::set<std::size_t> referenced;
    if (pi) referenced.insert(*pi);
    if (ti) referenced.insert(*ti);
    if (si) referenced.insert(*si);
    referenced.insert(mi);
    if (m.contains("profiles") && m["profiles"].is_array()) {
        std::set<std::string> ids;
        for (const auto& pv : m["profiles"]) {
            Profile p;
            if (!pv.is_object() || !pv.contains("id") || !pv["id"].is_string() || pv["id"].get<std::string>().empty()) {
                c.error(me.section_id, "a manifest profile has no id");
                continue;
            }
            p.id = pv["id"].get<std::string>();
            const std::string what = "profile " + p.id;
            if (!ids.insert(p.id).second) c.error(me.section_id, "manifest names " + what + " twice");
            if (!pv.contains("dimension") || !pv["dimension"].is_number_unsigned() || pv["dimension"].get<uint64_t>() == 0) {
                c.error(me.section_id, "manifest " + what + " has no dimension");
                continue;
            }
            p.dimension = pv["dimension"].get<uint64_t>();
            if (!pv.contains("metric") || !pv["metric"].is_string() ||
                (pv["metric"] != "cosine" && pv["metric"] != "l2" && pv["metric"] != "ip"))
                c.error(me.section_id, "manifest " + what + " has no known metric");
            const auto vi = pv.contains("vectors") ? ref(pv["vectors"], what + " vectors", SectionType::Vectors)
                                                   : std::nullopt;
            const auto ri = pv.contains("row_map") ? ref(pv["row_map"], what + " row_map", SectionType::RowMap)
                                                   : std::nullopt;
            if (!pv.contains("vectors") || !pv.contains("row_map")) {
                c.error(me.section_id, "manifest " + what + " lacks its vectors or row_map");
                continue;
            }
            if (!vi || !ri) continue;
            const Entry& ve = out.entries[*vi];
            const Entry& re = out.entries[*ri];
            rows_of(pv["vectors"], what + " vectors", ve);
            uint64_t vstride = 0;
            if (!mul_ok(p.dimension, 4, vstride) || ve.stride != vstride)
                c.error(ve.section_id, c.where(ve) + ": stride " + std::to_string(ve.stride) + ", expected 4 x " +
                                           std::to_string(p.dimension));
            if (re.stride != 8) c.error(re.section_id, c.where(re) + ": stride " + std::to_string(re.stride) + ", expected 8");
            if (pi && re.row_count != out.entries[*pi].row_count)
                c.error(re.section_id, c.where(re) + ": " + std::to_string(re.row_count) +
                                           " entries for " + std::to_string(out.entries[*pi].row_count) + " passages");
            if (!referenced.insert(*vi).second || !referenced.insert(*ri).second)
                c.error(me.section_id, "manifest " + what + " shares a section with another role");
            p.vectors = *vi;
            p.row_map = *ri;
            profiles.push_back(p);
        }
    } else {
        c.error(me.section_id, "manifest has no profiles array");
    }
    for (std::size_t i = 0; i < out.entries.size(); ++i) {
        const auto t = static_cast<SectionType>(out.entries[i].type);
        if ((t == SectionType::Vectors || t == SectionType::RowMap || t == SectionType::Text ||
             t == SectionType::Sources) &&
            !referenced.contains(i))
            c.error(out.entries[i].section_id, c.where(out.entries[i]) + " is not referenced by the manifest");
    }
    if (level == Level::Lazy || out.errors() > 0) return finish();

    // ---- Full: every section's bytes ---------------------------------------------------
    std::set<std::size_t> intact;
    for (std::size_t i = 0; i < out.entries.size(); ++i) {
        const Entry& e = out.entries[i];
        if (i == mi) { intact.insert(i); continue; }
        if (!known_type(e.type)) continue;  // skipped above
        if (sha_of(c.bytes_of(e)) != e.sha) {
            if (accelerator(e.type) && !e.required())
                c.note(Diagnostic::Kind::Quarantined, e.section_id, c.where(e) + ": checksum mismatch; quarantined");
            else
                c.error(e.section_id, c.where(e) + ": checksum mismatch");
            continue;
        }
        out.checked.push_back(e.section_id);
        intact.insert(i);
    }
    if (out.errors() > 0) return finish();

    // Passage rows.
    const Entry& pe = out.entries[*pi];
    const auto pbytes = c.bytes_of(pe);
    const uint64_t text_size = ti ? out.entries[*ti].stored_bytes : 0;
    const uint64_t source_rows = si ? out.entries[*si].row_count : 0;
    for (uint64_t r = 0; r < pe.row_count; ++r) {
        const std::size_t at = static_cast<std::size_t>(r * kPassageStride);
        const std::string row = "passage row " + std::to_string(r);
        if (r > 0 && std::memcmp(pbytes.data() + at - kPassageStride, pbytes.data() + at, 32) > 0)
            c.error(pe.section_id, row + " is not ordered by passage digest");
        const uint64_t off = u64_at(pbytes, at + 64);
        const uint64_t len = u64_at(pbytes, at + 72);
        const uint64_t src = u64_at(pbytes, at + 80);
        const uint64_t flags = u64_at(pbytes, at + 88);
        if ((flags & ~uint64_t{1}) != 0) c.error(pe.section_id, row + ": reserved flag bits " + hex64(flags));
        if (flags & 1u) {
            if (off != kAbsent || len != 0) c.error(pe.section_id, row + ": absent text with an offset or length");
        } else {
            uint64_t end = 0;
            if (!ti) {
                c.error(pe.section_id, row + ": has text but the manifest names no text section");
            } else if (!add_ok(off, len, end) || end > text_size) {
                c.error(pe.section_id, row + ": text [" + std::to_string(off) + ", +" + std::to_string(len) +
                                           ") runs past the text section");
            } else if (!valid_utf8(c.bytes_of(out.entries[*ti]).subspan(static_cast<std::size_t>(off),
                                                                         static_cast<std::size_t>(len)))) {
                c.error(pe.section_id, row + ": text is not valid UTF-8");
            }
        }
        if (src != kAbsent && src >= source_rows)
            c.error(pe.section_id, row + ": source record " + std::to_string(src) + " of " + std::to_string(source_rows));
    }

    // Source records: canonical JSON Lines, LF-terminated, one per row.
    if (si) {
        const Entry& se = out.entries[*si];
        const std::string_view text = as_text(c.bytes_of(se));
        if (!text.empty() && text.back() != '\n') c.error(se.section_id, c.where(se) + ": does not end with LF");
        uint64_t lines = 0;
        std::size_t at = 0;
        while (at < text.size()) {
            const std::size_t nl = text.find('\n', at);
            const std::size_t end = nl == std::string_view::npos ? text.size() : nl;
            const std::string_view line = text.substr(at, end - at);
            try {
                const auto v = confy::Value::parse(line);
                if (!v.is_object() || v.dump() != line)
                    c.error(se.section_id, c.where(se) + ": record " + std::to_string(lines) +
                                               " is not a canonical JSON object");
            } catch (const std::exception&) {
                c.error(se.section_id, c.where(se) + ": record " + std::to_string(lines) + " is not JSON");
            }
            ++lines;
            at = end + 1;
        }
        if (lines != se.row_count)
            c.error(se.section_id, c.where(se) + ": " + std::to_string(lines) + " records, the directory says " +
                                       std::to_string(se.row_count));
    }

    // Vectors and row maps.
    for (const auto& p : profiles) {
        const Entry& ve = out.entries[p.vectors];
        const Entry& re = out.entries[p.row_map];
        const auto vbytes = c.bytes_of(ve);
        for (uint64_t i = 0; i < ve.raw_bytes / 4; ++i) {
            if (!std::isfinite(std::bit_cast<float>(u32_at(vbytes, static_cast<std::size_t>(4 * i))))) {
                c.error(ve.section_id, c.where(ve) + ": vector row " + std::to_string(i / p.dimension) +
                                           " holds a non-finite value");
                break;
            }
        }
        const auto rbytes = c.bytes_of(re);
        std::vector<bool> seen(static_cast<std::size_t>(ve.row_count), false);
        uint64_t present = 0;
        for (uint64_t r = 0; r < re.row_count; ++r) {
            const uint64_t v = u64_at(rbytes, static_cast<std::size_t>(8 * r));
            if (v == kAbsent) continue;
            if (v >= ve.row_count) {
                c.error(re.section_id, c.where(re) + ": passage " + std::to_string(r) + " maps to vector row " +
                                           std::to_string(v) + " of " + std::to_string(ve.row_count));
                continue;
            }
            if (seen[static_cast<std::size_t>(v)]) {
                c.error(re.section_id, c.where(re) + ": vector row " + std::to_string(v) +
                                           " resolves to more than one passage");
                continue;
            }
            seen[static_cast<std::size_t>(v)] = true;
            ++present;
        }
        if (present != ve.row_count)
            c.error(re.section_id, c.where(re) + ": " + std::to_string(ve.row_count - present) + " of " +
                                       std::to_string(ve.row_count) + " vector rows resolve to no passage");
    }
    return finish();
}

Verification verify_file(const std::filesystem::path& path, Level level) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        Verification v;
        v.level = level;
        v.diagnostics.push_back({Diagnostic::Kind::Error, kAbsent, "cannot read " + path.string()});
        return v;
    }
    std::vector<char> raw((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    return verify(std::as_bytes(std::span<const char>(raw)), level);
}

std::string verification_json(const Verification& v, const std::string& path) {
    util::JsonWriter w;
    w.begin_object();
    w.key("schema");    w.value("aprn.verify/1");
    w.key("path");      w.value(path);
    w.key("ok");        w.value(v.ok);
    w.key("level");     w.value(v.level == Level::Full ? "full" : "lazy");
    w.key("major");     w.value(static_cast<uint32_t>(v.header.major));
    w.key("minor");     w.value(static_cast<uint32_t>(v.header.minor));
    w.key("read_only"); w.value(v.read_only);
    w.key("generation"); w.value(v.header.generation);
    w.key("file_length"); w.value(v.header.file_length);
    w.key("sections");
    w.begin_array();
    for (const auto& e : v.entries) {
        util::JsonWriter row;
        row.begin_object();
        row.key("id");       row.value(e.section_id);
        row.key("type");     row.value(type_name(e.type));
        row.key("required"); row.value(e.required());
        row.key("offset");   row.value(e.offset);
        row.key("bytes");    row.value(e.stored_bytes);
        row.key("rows");     row.value(e.row_count);
        row.end_object();
        w.raw(row.take());
    }
    w.end_array();
    w.key("checked");
    w.begin_array();
    for (const auto id : v.checked) w.value(id);
    w.end_array();
    w.key("diagnostics");
    w.begin_array();
    for (const auto& d : v.diagnostics) {
        util::JsonWriter row;
        row.begin_object();
        row.key("kind");    row.value(diagnostic_kind_name(d.kind));
        row.key("section");
        if (d.section == kAbsent) row.null_value(); else row.value(d.section);
        row.key("message"); row.value(d.message);
        row.end_object();
        w.raw(row.take());
    }
    w.end_array();
    w.end_object();
    return w.take();
}

} // namespace apeiron::core::v2
