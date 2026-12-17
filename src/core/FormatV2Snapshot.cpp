// src/core/FormatV2Snapshot.cpp
// ============================================================================
// Apeiron — format 2 read interface (see FormatV2.hpp)
// ============================================================================

#include "apeiron/core/FormatV2.hpp"

#include <confy/Value.hpp>

#include <algorithm>
#include <bit>
#include <cmath>
#include <fstream>
#include <iterator>
#include <map>
#include <stdexcept>

namespace apeiron::core::v2 {

namespace {

uint64_t u64_at(const std::vector<std::byte>& b, uint64_t at) {
    uint64_t v = 0;
    for (std::size_t i = 0; i < 8; ++i) v |= std::to_integer<uint64_t>(b[at + i]) << (8 * i);
    return v;
}
uint32_t u32_at(const std::vector<std::byte>& b, uint64_t at) {
    uint32_t v = 0;
    for (std::size_t i = 0; i < 4; ++i) v |= std::to_integer<uint32_t>(b[at + i]) << (8 * i);
    return v;
}
Sha256::Digest digest_at(const std::vector<std::byte>& b, uint64_t at) {
    Sha256::Digest d{};
    for (std::size_t i = 0; i < d.size(); ++i) d[i] = std::to_integer<uint8_t>(b[at + i]);
    return d;
}
std::string str_or(const confy::Value& v, const char* key) {
    return v.contains(key) && v[key].is_string() ? v[key].get<std::string>() : std::string();
}

} // namespace

double exact_distance(std::string_view metric, std::span<const float> a, std::span<const float> b) {
    const std::size_t n = std::min(a.size(), b.size());
    double dot = 0, na = 0, nb = 0, l2 = 0;
    for (std::size_t i = 0; i < n; ++i) {
        const double x = a[i], y = b[i];
        dot += x * y;
        na += x * x;
        nb += y * y;
        l2 += (x - y) * (x - y);
    }
    if (metric == "l2") return l2;
    if (metric == "ip") return -dot;
    const double norm = std::sqrt(na) * std::sqrt(nb);
    return norm > 0 ? 1.0 - dot / norm : 1.0;
}

std::expected<Snapshot, std::string> Snapshot::open(const std::filesystem::path& path, Level level) {
    std::ifstream in(path, std::ios::binary);
    if (!in) return std::unexpected("cannot read " + path.string());
    std::vector<char> raw((std::istreambuf_iterator<char>(in)), {});
    const auto b = std::as_bytes(std::span(raw));
    return from_image(std::vector<std::byte>(b.begin(), b.end()), level, path.string());
}

std::expected<Snapshot, std::string> Snapshot::from_image(std::vector<std::byte> image, Level level,
                                                          const std::string& name) {
    Snapshot s;
    s.image_ = std::move(image);
    s.verification_ = verify(s.image_, level);
    if (!s.verification_.ok) {
        std::string why = name + " does not verify:";
        for (const auto& d : s.verification_.diagnostics)
            if (d.kind == Diagnostic::Kind::Error) why += " " + d.message + ";";
        return std::unexpected(why);
    }
    std::map<uint64_t, const Entry*> by_id;
    for (const auto& e : s.verification_.entries) by_id[e.section_id] = &e;
    const Entry* manifest = nullptr;
    for (const auto& e : s.verification_.entries)
        if (e.type == static_cast<uint32_t>(SectionType::Manifest)) manifest = &e;
    s.manifest_offset_ = manifest->offset;
    s.manifest_bytes_ = manifest->stored_bytes;
    // The verifier has proven every reference below.
    const auto m = confy::Value::parse(s.manifest_json());
    const Entry* pe = by_id.at(m["passages"]["section"].get<uint64_t>());
    s.passages_offset_ = pe->offset;
    s.rows_ = pe->row_count;
    if (m.contains("text") && !m["text"].is_null())
        s.text_offset_ = by_id.at(m["text"]["section"].get<uint64_t>())->offset;
    if (m.contains("sources") && !m["sources"].is_null()) {
        const Entry* se = by_id.at(m["sources"]["section"].get<uint64_t>());
        uint64_t at = se->offset;
        const uint64_t end = se->offset + se->stored_bytes;
        while (at < end) {
            uint64_t nl = at;
            while (nl < end && s.image_[nl] != std::byte{'\n'}) ++nl;
            s.source_lines_.emplace_back(at, nl - at);
            at = nl + 1;
        }
    }
    for (const auto& pv : m["profiles"]) {
        Profile p;
        p.id = pv["id"].get<std::string>();
        p.dimension = pv["dimension"].get<uint32_t>();
        p.metric = str_or(pv, "metric");
        p.role = str_or(pv, "role");
        p.normalization = str_or(pv, "normalization");
        p.model = str_or(pv, "model");
        const Entry* ve = by_id.at(pv["vectors"]["section"].get<uint64_t>());
        const Entry* re = by_id.at(pv["row_map"]["section"].get<uint64_t>());
        p.vectors = ve->row_count;
        s.profiles_.push_back(p);
        s.sections_.push_back({ve->offset, re->offset});
    }
    return s;
}

std::string_view Snapshot::manifest_json() const noexcept {
    return {reinterpret_cast<const char*>(image_.data() + manifest_offset_), static_cast<std::size_t>(manifest_bytes_)};
}

Snapshot::Row Snapshot::row(uint64_t r) const {
    if (r >= rows_) throw std::out_of_range("passage row " + std::to_string(r) + " of " + std::to_string(rows_));
    const uint64_t at = passages_offset_ + r * kPassageStride;
    Row out;
    out.digest = digest_at(image_, at);
    out.revision = digest_at(image_, at + 32);
    out.source = u64_at(image_, at + 80);
    if ((u64_at(image_, at + 88) & 1u) == 0) {
        const uint64_t off = u64_at(image_, at + 64), len = u64_at(image_, at + 72);
        out.text = std::string_view(reinterpret_cast<const char*>(image_.data() + text_offset_ + off),
                                    static_cast<std::size_t>(len));
    }
    return out;
}

std::string_view Snapshot::source_record(uint64_t ordinal) const {
    const auto& [at, len] = source_lines_.at(static_cast<std::size_t>(ordinal));
    return {reinterpret_cast<const char*>(image_.data() + at), static_cast<std::size_t>(len)};
}

std::vector<float> Snapshot::vector(std::size_t profile, uint64_t r) const {
    const auto& p = profiles_.at(profile);
    if (r >= rows_) throw std::out_of_range("passage row " + std::to_string(r) + " of " + std::to_string(rows_));
    const uint64_t vr = u64_at(image_, sections_[profile].row_map_offset + 8 * r);
    if (vr == kAbsent) return {};
    std::vector<float> v(p.dimension);
    const uint64_t at = sections_[profile].vectors_offset + vr * uint64_t{p.dimension} * 4;
    for (uint32_t i = 0; i < p.dimension; ++i) v[i] = std::bit_cast<float>(u32_at(image_, at + 4 * uint64_t{i}));
    return v;
}

std::vector<Snapshot::Neighbor> Snapshot::exact_top_k(std::size_t profile, std::span<const float> query,
                                                      std::size_t k) const {
    const auto& p = profiles_.at(profile);
    std::vector<Neighbor> all;
    all.reserve(static_cast<std::size_t>(rows_));
    for (uint64_t r = 0; r < rows_; ++r) {
        const auto v = vector(profile, r);
        if (v.empty()) continue;
        all.push_back({r, exact_distance(p.metric, query, v)});
    }
    const auto less = [](const Neighbor& a, const Neighbor& b) {
        return a.distance != b.distance ? a.distance < b.distance : a.row < b.row;
    };
    const std::size_t keep = std::min(k, all.size());
    std::partial_sort(all.begin(), all.begin() + static_cast<std::ptrdiff_t>(keep), all.end(), less);
    all.resize(keep);
    return all;
}

} // namespace apeiron::core::v2
