// src/core/ProjectionCache.cpp
// ============================================================================
// Apeiron — the S1 projection sidecar (see ProjectionCache.hpp)
// ============================================================================

#include "apeiron/core/ProjectionCache.hpp"

#include "apeiron/core/AtomicFile.hpp"
#include "apeiron/util/Json.hpp"

#include <confy/Value.hpp>

#include <algorithm>
#include <span>
#include <bit>
#include <cerrno>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iterator>
#include <system_error>

#ifndef _WIN32
#include <fcntl.h>
#include <unistd.h>
#endif

namespace apeiron::core {

namespace {

constexpr char kMagic[8] = {'A', 'P', 'R', 'N', 'P', 'R', 'J', '1'};
constexpr uint32_t kCodecVersion = 2;
constexpr uint32_t kRecordSize = 24;
constexpr std::size_t kHeaderSize = 8 + 4 + 4 + 32 + 8 + 8 + 4 + 4;
constexpr uint32_t kFlagSymmetric = 1u;
constexpr uint32_t kFlagRanked = 2u;

void put_u32(std::string& out, uint32_t v) {
    for (int i = 0; i < 4; ++i) out.push_back(static_cast<char>((v >> (8 * i)) & 0xFFu));
}
void put_u64(std::string& out, uint64_t v) {
    for (int i = 0; i < 8; ++i) out.push_back(static_cast<char>((v >> (8 * i)) & 0xFFu));
}
void put_f32(std::string& out, float v) { put_u32(out, std::bit_cast<uint32_t>(v)); }

uint32_t get_u32(const std::string& in, std::size_t at) {
    uint32_t v = 0;
    for (int i = 0; i < 4; ++i)
        v |= static_cast<uint32_t>(static_cast<unsigned char>(in[at + static_cast<std::size_t>(i)])) << (8 * i);
    return v;
}
uint64_t get_u64(const std::string& in, std::size_t at) {
    uint64_t v = 0;
    for (int i = 0; i < 8; ++i)
        v |= static_cast<uint64_t>(static_cast<unsigned char>(in[at + static_cast<std::size_t>(i)])) << (8 * i);
    return v;
}
float get_f32(const std::string& in, std::size_t at) { return std::bit_cast<float>(get_u32(in, at)); }

Sha256::Digest digest_of(const std::string& bytes, std::size_t length) {
    Sha256 h;
    h.update(std::string_view(bytes.data(), length));
    return h.finish();
}

/// The bytes of a sidecar, trailer included.
std::string encode(const Sha256::Digest& key, const CsrProjection& p) {
    std::string out;
    out.reserve(kHeaderSize + 8 * p.offsets.size() + kRecordSize * p.arcs.size() + 32);
    out.append(kMagic, sizeof kMagic);
    put_u32(out, kCodecVersion);
    put_u32(out, kRecordSize);
    out.append(reinterpret_cast<const char*>(key.data()), key.size());
    put_u64(out, p.rows());
    put_u64(out, p.arcs.size());
    put_u32(out, (p.symmetric ? kFlagSymmetric : 0u) | (p.ranked ? kFlagRanked : 0u));
    put_u32(out, 0u);
    for (const uint64_t o : p.offsets) put_u64(out, o);
    for (const auto& a : p.arcs) {
        put_u32(out, a.target);
        put_f32(out, a.affinity);
        put_f32(out, a.length);
        put_u32(out, a.edge_ordinal);
        put_u32(out, a.rank_out);
        put_u32(out, a.rank_in);
    }
    const auto sum = digest_of(out, out.size());
    out.append(reinterpret_cast<const char*>(sum.data()), sum.size());
    return out;
}


} // namespace

Sha256::Digest ProjectionKey::digest() const {
    FramedDigest d("aprn/projection-key/1");
    d.digest(file);
    d.bytes(recipe);
    d.digest(scope);
    if (model) d.bytes(*model); else d.null();
    d.digest(ann);
    d.u64(k);
    d.bytes(tie_policy);
    d.bytes(codec);
    return d.finish();
}

CsrProjection projection_from_graph(const Graph& graph, EdgeType type) {
    CsrProjection p;
    const uint32_t n = graph.num_nodes();
    p.offsets.reserve(static_cast<std::size_t>(n) + 1);
    p.offsets.push_back(0);
    for (uint32_t u = 0; u < n; ++u) {
        const std::size_t row_start = p.arcs.size();
        for (const auto& e : graph.neighbors(u)) {
            if (e.type != type) continue;
            p.arcs.push_back({e.target, e.weight, e.length,
                              static_cast<uint32_t>(p.arcs.size())});
        }
        std::sort(p.arcs.begin() + static_cast<std::ptrdiff_t>(row_start), p.arcs.end(),
                  [](const ProjectionArc& a, const ProjectionArc& b) { return a.target < b.target; });
        p.offsets.push_back(p.arcs.size());
    }
    // Symmetric when every arc has an equal mirror.
    p.symmetric = true;
    for (uint32_t u = 0; u < n && p.symmetric; ++u) {
        for (uint64_t i = p.offsets[u]; i < p.offsets[u + 1]; ++i) {
            const auto& a = p.arcs[i];
            const auto first = p.arcs.begin() + static_cast<std::ptrdiff_t>(p.offsets[a.target]);
            const auto last = p.arcs.begin() + static_cast<std::ptrdiff_t>(p.offsets[a.target + 1]);
            const auto it = std::lower_bound(first, last, u, [](const ProjectionArc& x, uint32_t t) {
                return x.target < t;
            });
            if (it == last || it->target != u || it->affinity != a.affinity || it->length != a.length) {
                p.symmetric = false;
                break;
            }
        }
    }
    return p;
}

void rank_projection(CsrProjection& p, const std::vector<std::vector<uint32_t>>& choices) {
    const auto rank_of = [&](uint32_t u, uint32_t v) -> uint32_t {
        if (u >= choices.size()) return 0;
        const auto& c = choices[u];
        const auto it = std::find(c.begin(), c.end(), v);
        return it == c.end() ? 0u : static_cast<uint32_t>(it - c.begin()) + 1u;
    };
    for (uint32_t u = 0; u < p.rows(); ++u)
        for (uint64_t i = p.offsets[u]; i < p.offsets[u + 1]; ++i) {
            auto& a = p.arcs[i];
            a.rank_out = rank_of(u, a.target);
            a.rank_in = rank_of(a.target, u);
        }
    p.ranked = true;
}

void projection_into_graph(const CsrProjection& p, Graph& graph, EdgeType type) {
    const uint32_t n = p.rows();
    std::vector<const ProjectionArc*> row;
    for (uint32_t u = 0; u < n; ++u) {
        row.clear();
        for (uint64_t i = p.offsets[u]; i < p.offsets[u + 1]; ++i) row.push_back(&p.arcs[i]);
        // Missing ordinals sort last, keeping target order among them.
        std::stable_sort(row.begin(), row.end(), [](const ProjectionArc* a, const ProjectionArc* b) {
            return a->edge_ordinal < b->edge_ordinal;
        });
        for (const auto* a : row)
            (void)graph.add_directed_edge(u, a->target, a->affinity, a->length, type, 1.0f);
    }
}

std::optional<std::string> validate_projection(const CsrProjection& p, uint32_t rows) {
    if (p.offsets.size() != static_cast<std::size_t>(rows) + 1)
        return "offsets hold " + std::to_string(p.offsets.size()) + " entries for " +
               std::to_string(rows) + " rows";
    if (p.arcs.size() >= kMissingOrdinal)
        return "arc count " + std::to_string(p.arcs.size()) + " exceeds the codec";
    if (p.offsets.front() != 0) return "offset[0] is not 0";
    if (p.offsets.back() != p.arcs.size())
        return "offset[N] is " + std::to_string(p.offsets.back()) + ", not the arc count " +
               std::to_string(p.arcs.size());
    std::vector<char> seen;
    for (uint32_t u = 0; u < rows; ++u) {
        const uint64_t begin = p.offsets[u];
        const uint64_t end = p.offsets[u + 1];
        if (end < begin) return "offsets decrease at row " + std::to_string(u);
        const uint64_t len = end - begin;
        bool any_missing = false;
        bool any_present = false;
        seen.assign(len, 0);
        for (uint64_t i = begin; i < end; ++i) {
            const auto& a = p.arcs[i];
            if (a.target >= rows)
                return "record " + std::to_string(i) + " targets row " + std::to_string(a.target) +
                       " of " + std::to_string(rows);
            if (i > begin && !(p.arcs[i - 1].target < a.target))
                return "row " + std::to_string(u) + " is not sorted by target";
            if (!std::isfinite(a.affinity) || !std::isfinite(a.length) || a.length < 0.0f)
                return "record " + std::to_string(i) + " holds a non-finite or negative value";
            if (!p.ranked && (a.rank_out != 0u || a.rank_in != 0u))
                return "record " + std::to_string(i) + " holds ranks, but the projection is not ranked";
            if (p.ranked && a.rank_out == 0u && a.rank_in == 0u)
                return "record " + std::to_string(i) + " was chosen by neither row";
            if (p.ranked && a.rank_out != 0u)
                for (uint64_t j = begin; j < i; ++j)
                    if (p.arcs[j].rank_out == a.rank_out)
                        return "row " + std::to_string(u) + " repeats rank " + std::to_string(a.rank_out);
            if (a.edge_ordinal == kMissingOrdinal) {
                any_missing = true;
                continue;
            }
            any_present = true;
            if (a.edge_ordinal < begin || a.edge_ordinal >= end || seen[a.edge_ordinal - begin])
                return "row " + std::to_string(u) + " edge ordinals are not its record ordinals";
            seen[a.edge_ordinal - begin] = 1;
        }
        if (any_missing && any_present)
            return "row " + std::to_string(u) + " mixes missing and present edge ordinals";
    }
    if (p.symmetric) {
        for (uint32_t u = 0; u < rows; ++u) {
            for (uint64_t i = p.offsets[u]; i < p.offsets[u + 1]; ++i) {
                const auto& a = p.arcs[i];
                const auto first = p.arcs.begin() + static_cast<std::ptrdiff_t>(p.offsets[a.target]);
                const auto last = p.arcs.begin() + static_cast<std::ptrdiff_t>(p.offsets[a.target + 1]);
                const auto it = std::lower_bound(first, last, u, [](const ProjectionArc& x, uint32_t t) {
                    return x.target < t;
                });
                if (it == last || it->target != u || it->affinity != a.affinity || it->length != a.length ||
                    it->rank_out != a.rank_in || it->rank_in != a.rank_out)
                    return "marked symmetric, but " + std::to_string(u) + " -> " +
                           std::to_string(a.target) + " has no equal reverse arc";
            }
        }
    }
    return std::nullopt;
}

std::string_view sidecar_state_name(SidecarState state) noexcept {
    switch (state) {
    case SidecarState::Hit:     return "hit";
    case SidecarState::Missing: return "missing";
    case SidecarState::Stale:   return "stale";
    case SidecarState::Invalid: return "invalid";
    }
    return "invalid";
}

std::filesystem::path projection_sidecar_path(const std::filesystem::path& arena) {
    return std::filesystem::path(arena.string() + ".projection");
}

SidecarRead read_projection_sidecar(const std::filesystem::path& path,
                                    const Sha256::Digest& key, uint32_t rows) {
    SidecarRead out;
    std::error_code ec;
    if (!std::filesystem::exists(path, ec)) {
        out.state = SidecarState::Missing;
        return out;
    }
    const auto invalid = [&out](std::string why) {
        out.state = SidecarState::Invalid;
        out.reason = std::move(why);
        out.projection = {};
        return out;
    };
    std::ifstream in(path, std::ios::binary);
    if (!in) return invalid("cannot be read");
    std::string bytes((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    if (bytes.size() < kHeaderSize + 8 + 32) return invalid("truncated header");
    if (std::memcmp(bytes.data(), kMagic, sizeof kMagic) != 0) return invalid("not a projection sidecar");
    if (get_u32(bytes, 8) == 1u) {
        // The older codec cannot carry ranks: a cache miss, derived again.
        out.state = SidecarState::Stale;
        out.reason = "written by the older codec csr16/1, without input ranks";
        return out;
    }
    if (get_u32(bytes, 8) != kCodecVersion)
        return invalid("codec version " + std::to_string(get_u32(bytes, 8)) + " is not supported");
    if (get_u32(bytes, 12) != kRecordSize) return invalid("record size is not 24");
    const uint64_t n = get_u64(bytes, 48);
    const uint64_t arcs = get_u64(bytes, 56);
    const uint32_t flags = get_u32(bytes, 64);
    if (n >= kMissingOrdinal || arcs >= kMissingOrdinal) return invalid("counts exceed the codec");
    if ((flags & ~(kFlagSymmetric | kFlagRanked)) != 0u || get_u32(bytes, 68) != 0u)
        return invalid("unknown flags");
    const uint64_t expected = kHeaderSize + 8 * (n + 1) + kRecordSize * arcs + 32;
    if (bytes.size() != expected)
        return invalid("size " + std::to_string(bytes.size()) + " bytes, expected " + std::to_string(expected));
    const auto sum = digest_of(bytes, bytes.size() - 32);
    if (std::memcmp(sum.data(), bytes.data() + bytes.size() - 32, 32) != 0)
        return invalid("checksum mismatch");
    if (std::memcmp(bytes.data() + 16, key.data(), key.size()) != 0) {
        out.state = SidecarState::Stale;
        out.reason = "bound to another arena state or recipe";
        return out;
    }
    if (n != rows)
        return invalid("holds " + std::to_string(n) + " rows, the arena " + std::to_string(rows));
    CsrProjection p;
    p.symmetric = (flags & kFlagSymmetric) != 0u;
    p.ranked = (flags & kFlagRanked) != 0u;
    p.offsets.resize(static_cast<std::size_t>(n) + 1);
    std::size_t at = kHeaderSize;
    for (auto& o : p.offsets) { o = get_u64(bytes, at); at += 8; }
    p.arcs.resize(static_cast<std::size_t>(arcs));
    for (auto& a : p.arcs) {
        a.target = get_u32(bytes, at);
        a.affinity = get_f32(bytes, at + 4);
        a.length = get_f32(bytes, at + 8);
        a.edge_ordinal = get_u32(bytes, at + 12);
        a.rank_out = get_u32(bytes, at + 16);
        a.rank_in = get_u32(bytes, at + 20);
        at += kRecordSize;
    }
    if (auto why = validate_projection(p, rows)) return invalid(*why);
    out.state = SidecarState::Hit;
    out.projection = std::move(p);
    return out;
}

std::optional<std::string> write_projection_sidecar(const std::filesystem::path& path,
                                                    const Sha256::Digest& key,
                                                    const CsrProjection& projection) {
    if (auto why = validate_projection(projection, projection.rows()))
        return "refused: " + *why;
    const std::string bytes = encode(key, projection);
    return publish_atomically(path, std::as_bytes(std::span<const char>(bytes)));
}

// ---- Named projections ----------------------------------------------------------------

std::string_view projection_recipe_name(ProjectionRecipe r) noexcept {
    switch (r) {
    case ProjectionRecipe::Union: return "union";
    case ProjectionRecipe::Mutual: return "mutual";
    case ProjectionRecipe::Directed: return "directed";
    case ProjectionRecipe::Radius: return "radius";
    }
    return "union";
}

std::string_view self_policy_name(SelfPolicy p) noexcept {
    return p == SelfPolicy::Exclude ? "exclude" : "window";
}

std::optional<SelfPolicy> parse_self_policy(std::string_view name) noexcept {
    for (const auto p : {SelfPolicy::Window, SelfPolicy::Exclude})
        if (self_policy_name(p) == name) return p;
    return std::nullopt;
}

std::string_view projection_kernel_name(ProjectionKernel k) noexcept {
    return k == ProjectionKernel::Density ? "density" : "inverse";
}

std::optional<ProjectionKernel> parse_projection_kernel(std::string_view name) noexcept {
    for (const auto k : {ProjectionKernel::Inverse, ProjectionKernel::Density})
        if (projection_kernel_name(k) == name) return k;
    return std::nullopt;
}

std::vector<double> density_scales(const std::vector<std::vector<float>>& lengths) {
    std::vector<double> sigma(lengths.size(), 0.0);
    std::vector<double> found;
    for (std::size_t u = 0; u < lengths.size(); ++u) {
        for (const float l : lengths[u])
            if (l > 0.0f && std::isfinite(l)) sigma[u] = std::max(sigma[u], static_cast<double>(l));
        if (sigma[u] > 0.0) found.push_back(sigma[u]);
    }
    double fallback = 1.0;
    if (!found.empty()) {
        std::sort(found.begin(), found.end());
        const std::size_t m = found.size() / 2;
        fallback = found.size() % 2 ? found[m] : 0.5 * (found[m - 1] + found[m]);
    }
    for (double& s : sigma)
        if (s <= 0.0) s = fallback;
    return sigma;
}

float density_affinity(float length, double sigma_u, double sigma_v) noexcept {
    if (!(length > 0.0f)) return 1.0f;
    const double l = static_cast<double>(length);
    return static_cast<float>(std::exp(-(l * l) / std::max(sigma_u * sigma_v, 1e-12)));
}

std::optional<ProjectionRecipe> parse_projection_recipe(std::string_view name) noexcept {
    for (const auto r : {ProjectionRecipe::Union, ProjectionRecipe::Mutual, ProjectionRecipe::Directed,
                         ProjectionRecipe::Radius})
        if (projection_recipe_name(r) == name) return r;
    return std::nullopt;
}

bool valid_projection_name(std::string_view n) noexcept {
    if (n.empty() || n.size() > 64) return false;
    const auto letter = [](char c) { return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c == '_'; };
    if (!letter(n[0])) return false;
    return std::all_of(n.begin(), n.end(),
                       [&](char c) { return letter(c) || (c >= '0' && c <= '9') || c == '-'; });
}

std::filesystem::path named_projection_dir(const std::filesystem::path& arena) {
    return std::filesystem::path(arena.string() + ".projections");
}

std::filesystem::path named_projection_csr(const std::filesystem::path& arena, std::string_view name) {
    return named_projection_dir(arena) / (std::string(name) + ".csr");
}

std::filesystem::path named_projection_descriptor(const std::filesystem::path& arena, std::string_view name) {
    return named_projection_dir(arena) / (std::string(name) + ".json");
}

std::string projection_descriptor_json(const ProjectionDescriptor& d) {
    util::JsonWriter w;
    w.begin_object();
    w.key("format"); w.value("aprn.projection/1");
    w.key("name"); w.value(d.name);
    w.key("recipe"); w.value(projection_recipe_name(d.recipe));
    w.key("kernel"); w.value(projection_kernel_name(d.kernel));
    w.key("self_policy"); w.value(self_policy_name(d.self_policy));
    if (d.radius) {
        w.key("radius"); w.value(*d.radius);
    }
    if (d.repair) {
        w.key("repair");
        w.begin_object();
        w.key("ef"); w.value(d.repair->ef);
        w.key("below"); w.value(d.repair->below);
        w.key("sample"); w.value(d.repair->sample);
        if (d.repair_report) {
            w.key("sampled"); w.value(d.repair_report->sampled);
            w.key("low_rows"); w.value(d.repair_report->low_rows);
            w.key("rebuilt_rows"); w.value(d.repair_report->rebuilt_rows);
            w.key("recall_before"); w.value(d.repair_report->recall_before);
            w.key("recall_after"); w.value(d.repair_report->recall_after);
        }
        w.end_object();
    }
    if (d.accounting) {
        const auto& a = *d.accounting;
        w.key("accounting");
        w.begin_object();
        w.key("rows"); w.value(a.rows);
        w.key("zero_vectors"); w.value(a.zero_vectors);
        w.key("refilled_rows"); w.value(a.refilled_rows);
        w.key("shortage_rows"); w.value(a.shortage_rows);
        w.key("duplicate_rows"); w.value(a.duplicate_rows);
        w.key("boundary_ties"); w.value(a.boundary_ties);
        w.end_object();
    }
    w.key("k"); w.value(d.k);
    w.key("key"); w.value(d.key);
    w.key("arcs"); w.value(d.arcs);
    w.key("symmetric"); w.value(d.symmetric);
    w.end_object();
    return w.take();
}

std::optional<ProjectionDescriptor> read_projection_descriptor(const std::filesystem::path& path, std::string& why) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        why = "no descriptor " + path.filename().string();
        return std::nullopt;
    }
    const std::string text{std::istreambuf_iterator<char>(in), {}};
    try {
        const auto v = confy::Value::parse(text);
        if (v.value("format", std::string()) != "aprn.projection/1") {
            why = path.filename().string() + " is not an aprn.projection/1 descriptor";
            return std::nullopt;
        }
        ProjectionDescriptor d;
        d.name = v.at("name").get<std::string>();
        const auto r = parse_projection_recipe(v.at("recipe").get<std::string>());
        if (!r || !valid_projection_name(d.name)) {
            why = path.filename().string() + " names an unknown recipe or an invalid name";
            return std::nullopt;
        }
        d.recipe = *r;
        if (v.contains("kernel")) {
            const auto kn = parse_projection_kernel(v.at("kernel").get<std::string>());
            if (!kn) {
                why = path.filename().string() + " names an unknown kernel";
                return std::nullopt;
            }
            d.kernel = *kn;
        }
        if (v.contains("self_policy")) {
            const auto sp = parse_self_policy(v.at("self_policy").get<std::string>());
            if (!sp) {
                why = path.filename().string() + " names an unknown self policy";
                return std::nullopt;
            }
            d.self_policy = *sp;
        }
        if (v.contains("repair")) {
            const auto& r = v.at("repair");
            ProjectionRepair pr;
            pr.ef = r.at("ef").get<uint32_t>();
            pr.below = r.at("below").get<double>();
            pr.sample = r.at("sample").get<uint32_t>();
            if (pr.ef == 0 || pr.sample == 0 || !(pr.below > 0.0 && pr.below <= 1.0)) {
                why = path.filename().string() + " names an invalid repair";
                return std::nullopt;
            }
            d.repair = pr;
            if (r.contains("sampled")) {
                ProjectionRepairReport rr;
                rr.sampled = r.at("sampled").get<uint32_t>();
                rr.low_rows = r.at("low_rows").get<uint32_t>();
                rr.rebuilt_rows = r.at("rebuilt_rows").get<uint32_t>();
                rr.recall_before = r.at("recall_before").get<double>();
                rr.recall_after = r.at("recall_after").get<double>();
                d.repair_report = rr;
            }
        }
        if (v.contains("radius")) d.radius = v.at("radius").get<double>();
        if ((d.recipe == ProjectionRecipe::Radius) != d.radius.has_value() ||
            (d.radius && !(std::isfinite(*d.radius) && *d.radius > 0.0))) {
            why = path.filename().string() + " names an invalid radius";
            return std::nullopt;
        }
        if (v.contains("accounting")) {
            const auto& a = v.at("accounting");
            ProjectionAccounting pa;
            pa.rows = a.at("rows").get<uint32_t>();
            pa.zero_vectors = a.at("zero_vectors").get<uint32_t>();
            pa.refilled_rows = a.at("refilled_rows").get<uint32_t>();
            pa.shortage_rows = a.at("shortage_rows").get<uint32_t>();
            pa.duplicate_rows = a.at("duplicate_rows").get<uint32_t>();
            pa.boundary_ties = a.at("boundary_ties").get<uint32_t>();
            d.accounting = pa;
        }
        d.k = v.at("k").get<uint32_t>();
        d.key = v.at("key").get<std::string>();
        d.arcs = v.at("arcs").get<uint64_t>();
        d.symmetric = v.at("symmetric").get<bool>();
        if (d.k == 0) {
            why = path.filename().string() + " has a zero neighbour width";
            return std::nullopt;
        }
        return d;
    } catch (const std::exception& e) {
        why = path.filename().string() + " is malformed: " + e.what();
        return std::nullopt;
    }
}

std::optional<std::string> write_projection_descriptor(const std::filesystem::path& path,
                                                       const ProjectionDescriptor& d) {
    std::error_code ec;
    std::filesystem::create_directories(path.parent_path(), ec);
    if (ec) return "cannot create " + path.parent_path().string() + ": " + ec.message();
    const std::string text = projection_descriptor_json(d) + "\n";
    return publish_atomically(path, std::as_bytes(std::span(text.data(), text.size())));
}

std::vector<std::string> named_projections(const std::filesystem::path& arena) {
    std::vector<std::string> out;
    std::error_code ec;
    for (const auto& e : std::filesystem::directory_iterator(named_projection_dir(arena), ec)) {
        const auto p = e.path();
        if (p.extension() == ".json" && valid_projection_name(p.stem().string())) out.push_back(p.stem().string());
    }
    std::sort(out.begin(), out.end());
    return out;
}


} // namespace apeiron::core
