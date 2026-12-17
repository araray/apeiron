// src/core/ProjectionCache.cpp
// ============================================================================
// Apeiron — the S1 projection sidecar (see ProjectionCache.hpp)
// ============================================================================

#include "apeiron/core/ProjectionCache.hpp"

#include <algorithm>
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
constexpr uint32_t kCodecVersion = 1;
constexpr uint32_t kRecordSize = 16;
constexpr std::size_t kHeaderSize = 8 + 4 + 4 + 32 + 8 + 8 + 4 + 4;
constexpr uint32_t kFlagSymmetric = 1u;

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
    put_u32(out, p.symmetric ? kFlagSymmetric : 0u);
    put_u32(out, 0u);
    for (const uint64_t o : p.offsets) put_u64(out, o);
    for (const auto& a : p.arcs) {
        put_u32(out, a.target);
        put_f32(out, a.affinity);
        put_f32(out, a.length);
        put_u32(out, a.edge_ordinal);
    }
    const auto sum = digest_of(out, out.size());
    out.append(reinterpret_cast<const char*>(sum.data()), sum.size());
    return out;
}

#ifndef _WIN32
bool write_all(int fd, const char* p, std::size_t n) {
    while (n > 0) {
        const ssize_t w = ::write(fd, p, n);
        if (w < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        p += w;
        n -= static_cast<std::size_t>(w);
    }
    return true;
}
#endif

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
                if (it == last || it->target != u || it->affinity != a.affinity || it->length != a.length)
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
    if (get_u32(bytes, 8) != kCodecVersion)
        return invalid("codec version " + std::to_string(get_u32(bytes, 8)) + " is not supported");
    if (get_u32(bytes, 12) != kRecordSize) return invalid("record size is not 16");
    const uint64_t n = get_u64(bytes, 48);
    const uint64_t arcs = get_u64(bytes, 56);
    const uint32_t flags = get_u32(bytes, 64);
    if (n >= kMissingOrdinal || arcs >= kMissingOrdinal) return invalid("counts exceed the codec");
    if ((flags & ~kFlagSymmetric) != 0u || get_u32(bytes, 68) != 0u)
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
    p.offsets.resize(static_cast<std::size_t>(n) + 1);
    std::size_t at = kHeaderSize;
    for (auto& o : p.offsets) { o = get_u64(bytes, at); at += 8; }
    p.arcs.resize(static_cast<std::size_t>(arcs));
    for (auto& a : p.arcs) {
        a.target = get_u32(bytes, at);
        a.affinity = get_f32(bytes, at + 4);
        a.length = get_f32(bytes, at + 8);
        a.edge_ordinal = get_u32(bytes, at + 12);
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
    std::filesystem::path tmp = path;
#ifndef _WIN32
    tmp += ".tmp." + std::to_string(::getpid());
    const int fd = ::open(tmp.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0644);
    if (fd < 0) return std::string("cannot create ") + tmp.string() + ": " + std::strerror(errno);
    const bool ok = write_all(fd, bytes.data(), bytes.size()) && ::fsync(fd) == 0;
    const int saved = errno;
    ::close(fd);
    if (!ok) {
        std::error_code ec;
        std::filesystem::remove(tmp, ec);
        return std::string("cannot write ") + tmp.string() + ": " + std::strerror(saved);
    }
#else
    tmp += ".tmp";
    {
        std::ofstream out(tmp, std::ios::binary | std::ios::trunc);
        out.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
        if (!out) return "cannot write " + tmp.string();
    }
#endif
    std::error_code ec;
    std::filesystem::rename(tmp, path, ec);
    if (ec) {
        std::filesystem::remove(tmp, ec);
        return "cannot publish " + path.string() + ": " + ec.message();
    }
#ifndef _WIN32
    const auto dir = path.has_parent_path() ? path.parent_path() : std::filesystem::path(".");
    const int dfd = ::open(dir.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC);
    if (dfd >= 0) {
        (void)::fsync(dfd);
        ::close(dfd);
    }
#endif
    return std::nullopt;
}

} // namespace apeiron::core
