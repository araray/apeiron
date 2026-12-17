// src/core/FormatV2Writer.cpp
// ============================================================================
// Apeiron — format 2 sealing writer (see FormatV2.hpp)
// ============================================================================

#include "apeiron/core/AtomicFile.hpp"
#include "apeiron/core/Collection.hpp"
#include "apeiron/core/FormatV2.hpp"

#include <confy/Value.hpp>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <numeric>

namespace apeiron::core::v2 {

namespace {

void put16(std::vector<std::byte>& b, std::size_t at, uint16_t v) {
    for (std::size_t i = 0; i < 2; ++i) b[at + i] = static_cast<std::byte>(v >> (8 * i));
}
void put32(std::vector<std::byte>& b, std::size_t at, uint32_t v) {
    for (std::size_t i = 0; i < 4; ++i) b[at + i] = static_cast<std::byte>(v >> (8 * i));
}
void put64(std::vector<std::byte>& b, std::size_t at, uint64_t v) {
    for (std::size_t i = 0; i < 8; ++i) b[at + i] = static_cast<std::byte>(v >> (8 * i));
}
void put_digest(std::vector<std::byte>& b, std::size_t at, const Sha256::Digest& d) {
    std::memcpy(b.data() + at, d.data(), d.size());
}
Sha256::Digest sha_of(std::span<const std::byte> b) {
    Sha256 h;
    h.update(b);
    return h.finish();
}
std::vector<std::byte> bytes_of(std::string_view s) {
    const auto b = std::as_bytes(std::span(s.data(), s.size()));
    return {b.begin(), b.end()};
}

struct Built {
    SectionType type;
    uint64_t id = 0;
    std::vector<std::byte> body;
    uint64_t rows = 0;
    uint32_t stride = 0;
};

const char* const kReserved[] = {"format", "passages", "text", "sources", "profiles"};

} // namespace

std::expected<std::vector<std::byte>, std::string> encode(const WriteSnapshot& s) {
    const std::size_t n = s.passages.size();

    // ---- Inputs ------------------------------------------------------------------------
    confy::Value extra;
    try {
        extra = confy::Value::parse(s.extra_json.empty() ? std::string("{}") : s.extra_json);
    } catch (const std::exception& ex) {
        return std::unexpected(std::string("extra manifest members are not JSON: ") + ex.what());
    }
    if (!extra.is_object()) return std::unexpected("extra manifest members are not a JSON object");
    for (const char* key : kReserved)
        if (extra.contains(key)) return std::unexpected(std::string("extra manifest member '") + key + "' is reserved");

    std::vector<std::string> sources;
    sources.reserve(s.sources.size());
    for (std::size_t i = 0; i < s.sources.size(); ++i) {
        try {
            const auto v = confy::Value::parse(s.sources[i]);
            if (!v.is_object()) return std::unexpected("source record " + std::to_string(i) + " is not a JSON object");
            sources.push_back(v.dump());
        } catch (const std::exception&) {
            return std::unexpected("source record " + std::to_string(i) + " is not JSON");
        }
    }
    for (std::size_t i = 0; i < n; ++i) {
        const auto src = s.passages[i].source;
        if (src != kAbsent && src >= sources.size())
            return std::unexpected("passage " + std::to_string(i) + " names source record " + std::to_string(src) +
                                   " of " + std::to_string(sources.size()));
    }
    for (const auto& p : s.profiles) {
        if (p.dimension == 0) return std::unexpected("profile " + p.id + " has dimension 0");
        if (p.vectors.size() % p.dimension != 0)
            return std::unexpected("profile " + p.id + " vectors are not whole rows of " + std::to_string(p.dimension));
        if (p.row_map.size() != n)
            return std::unexpected("profile " + p.id + " maps " + std::to_string(p.row_map.size()) + " of " +
                                   std::to_string(n) + " passages");
    }

    // ---- Passage order: digest, revision, input order ------------------------------------
    std::vector<std::size_t> order(n);
    std::iota(order.begin(), order.end(), std::size_t{0});
    std::stable_sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) {
        const auto& pa = s.passages[a];
        const auto& pb = s.passages[b];
        if (pa.digest != pb.digest) return pa.digest < pb.digest;
        return pa.revision < pb.revision;
    });

    // ---- Sections ----------------------------------------------------------------------
    std::vector<Built> built;
    bool any_text = false;
    for (const auto& p : s.passages) any_text = any_text || p.text.has_value();
    const bool any_source = !sources.empty();

    Built passages{SectionType::Passages, 2, std::vector<std::byte>(n * kPassageStride), n, kPassageStride};
    Built text{SectionType::Text, 3, {}, 0, 0};
    for (std::size_t r = 0; r < n; ++r) {
        const auto& p = s.passages[order[r]];
        const std::size_t at = r * kPassageStride;
        put_digest(passages.body, at, p.digest);
        put_digest(passages.body, at + 32, p.revision);
        if (p.text) {
            put64(passages.body, at + 64, text.body.size());
            put64(passages.body, at + 72, p.text->size());
            const auto tb = std::as_bytes(std::span(p.text->data(), p.text->size()));
            text.body.insert(text.body.end(), tb.begin(), tb.end());
            put64(passages.body, at + 88, 0);
        } else {
            put64(passages.body, at + 64, kAbsent);
            put64(passages.body, at + 72, 0);
            put64(passages.body, at + 88, 1);
        }
        put64(passages.body, at + 80, p.source);
    }
    Built source_section{SectionType::Sources, 4, {}, sources.size(), 0};
    for (const auto& line : sources) {
        const auto lb = bytes_of(line);
        source_section.body.insert(source_section.body.end(), lb.begin(), lb.end());
        source_section.body.push_back(std::byte{'\n'});
    }

    confy::Value manifest = extra;
    manifest["format"] = "aprn/2.0";
    manifest["passages"] = {{"section", 2}, {"rows", n}};
    manifest["text"] = any_text ? confy::Value{{"section", 3}} : confy::Value(nullptr);
    manifest["sources"] = any_source ? confy::Value{{"section", 4}, {"rows", sources.size()}, {"schema", s.source_schema}}
                                     : confy::Value(nullptr);
    manifest["profiles"] = confy::Value::array();

    uint64_t next_id = 5;
    std::vector<Built> profile_sections;
    for (const auto& p : s.profiles) {
        const uint64_t rows = p.vectors.size() / p.dimension;
        Built vec{SectionType::Vectors, next_id++, std::vector<std::byte>(p.vectors.size() * 4), rows, p.dimension * 4};
        for (std::size_t i = 0; i < p.vectors.size(); ++i) put32(vec.body, 4 * i, std::bit_cast<uint32_t>(p.vectors[i]));
        Built map{SectionType::RowMap, next_id++, std::vector<std::byte>(n * 8), n, 8};
        for (std::size_t r = 0; r < n; ++r) put64(map.body, 8 * r, p.row_map[order[r]]);
        confy::Value pv = {{"id", p.id},
                           {"dimension", p.dimension},
                           {"metric", p.metric},
                           {"role", p.role},
                           {"vectors", {{"section", vec.id}, {"rows", rows}}},
                           {"row_map", {{"section", map.id}}}};
        if (!p.normalization.empty()) pv["normalization"] = p.normalization;
        if (!p.model.empty()) pv["model"] = p.model;
        manifest["profiles"].push_back(pv);
        profile_sections.push_back(std::move(vec));
        profile_sections.push_back(std::move(map));
    }
    Built manifest_section{SectionType::Manifest, 1, bytes_of(manifest.dump()), 0, 0};

    built.push_back(std::move(manifest_section));
    built.push_back(std::move(passages));
    if (any_text) built.push_back(std::move(text));
    if (any_source) built.push_back(std::move(source_section));
    for (auto& b : profile_sections) built.push_back(std::move(b));

    // ---- Layout ------------------------------------------------------------------------
    const uint64_t dir_bytes = built.size() * uint64_t{kEntryStride};
    uint64_t at = kHeaderSize + dir_bytes;
    std::vector<uint64_t> offsets;
    for (const auto& b : built) {
        at = (at + kSectionAlignment - 1) / kSectionAlignment * kSectionAlignment;
        offsets.push_back(at);
        at += b.body.size();
    }
    std::vector<std::byte> out(static_cast<std::size_t>(at), std::byte{0});
    for (std::size_t i = 0; i < built.size(); ++i) {
        const auto& b = built[i];
        if (!b.body.empty()) std::memcpy(out.data() + offsets[i], b.body.data(), b.body.size());
        const std::size_t e = kHeaderSize + i * kEntryStride;
        put32(out, e, static_cast<uint32_t>(b.type));
        put16(out, e + 4, 1);
        put16(out, e + 6, kFlagRequired);
        put64(out, e + 8, b.id);
        put64(out, e + 16, offsets[i]);
        put64(out, e + 24, b.body.size());
        put64(out, e + 32, b.body.size());
        put64(out, e + 40, b.rows);
        put32(out, e + 48, b.stride);
        put32(out, e + 52, static_cast<uint32_t>(kSectionAlignment));
        put_digest(out, e + 56, sha_of(b.body));
    }
    for (std::size_t i = 0; i < kMagic.size(); ++i) out[i] = static_cast<std::byte>(kMagic[i]);
    put16(out, 8, 2);
    put16(out, 10, 0);
    put32(out, 12, kHeaderSize);
    put64(out, 16, out.size());
    put64(out, 24, s.generation);
    put_digest(out, 32, sha_of(built.front().body));
    put_digest(out, 64, sha_of(std::span(out).subspan(kHeaderSize, static_cast<std::size_t>(dir_bytes))));
    put64(out, 96, kHeaderSize);
    put32(out, 104, static_cast<uint32_t>(built.size()));
    put32(out, 108, kEntryStride);
    put64(out, 112, 0);
    put64(out, 120, 0);
    put_digest(out, 128, sha_of(std::span(out).first(kHeaderSize)));  // bytes 128-159 are still zero

    // ---- Proof -------------------------------------------------------------------------
    const auto v = verify(out, Level::Full);
    if (!v.ok) {
        std::string why = "the sealed image does not verify:";
        for (const auto& d : v.diagnostics)
            if (d.kind == Diagnostic::Kind::Error) why += " " + d.message + ";";
        return std::unexpected(why);
    }
    return out;
}

void reseal_generation(std::vector<std::byte>& image, uint64_t generation) {
    if (image.size() < kHeaderSize) return;
    put64(image, 24, generation);
    std::fill(image.begin() + 128, image.begin() + 160, std::byte{0});
    put_digest(image, 128, sha_of(std::span(image).first(kHeaderSize)));
}

std::expected<WriteReport, std::string> write_sealed(const std::filesystem::path& path, const WriteSnapshot& snapshot) {
    auto image = encode(snapshot);
    if (!image) return std::unexpected(image.error());
    if (auto why = publish_atomically(path, *image, PublishMode::NoReplace)) return std::unexpected(*why);
    WriteReport r;
    r.bytes = image->size();
    r.passages = snapshot.passages.size();
    const auto v = verify(*image, Level::Lazy);
    r.sections = v.entries.size();
    r.manifest_sha = v.header.manifest_sha;
    return r;
}

} // namespace apeiron::core::v2
