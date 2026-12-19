// src/systems/SheafConsistency.cpp
// ============================================================================
// Apeiron — Sheaf Consistency Engine Implementation
// ============================================================================
//
// Implements discrete sheaf cohomology over the knowledge graph:
//   1. Coboundary computation δ(e) = ‖ρ_u·F(u) − ρ_v·F(v)‖₂ per edge,
//      where ρ are the restriction maps (identity or coordinate projection)
//      — or, in metadata mode, a Z₂ disagreement indicator per edge.
//   2. Per-node scoring: mean/max coboundary over incident edges
//   3. Connected component analysis: H⁰ approximation
//   4. True H¹ = dim C¹ − rank δ₀ (graph sheaf: no 2-simplices, so
//      H¹ = C¹/im δ₀ exactly):
//        - identity restrictions, uniform stalk dim d: rank δ₀ per connected
//          component is d·(n_c − 1) — each spanning-forest edge adds d
//          independent rows — so H¹_c = d·β₁_c.
//        - coordinate restrictions: rank δ₀ = |V(B)| − c(B) on the blown-up
//          vertex set B = {(node, stalk coordinate)} with one edge per
//          nonzero-weight comparison row (a ±1 signed incidence matrix,
//          whose rank over any field is #vertices − #components). The
//          count runs through union-find over compact first-seen ids, so
//          only touched vertices cost memory.
//   5. Metadata sheaf over Z₂: per comparable field, edges where both
//      endpoints carry the field form a constraint graph labeled by the
//      measured disagreement bit. dim H¹ = Σ_f β₁(G_f) (structural). A
//      spanning forest with parity-weighted union-find exposes each
//      fundamental cycle's parity: an odd cycle means the indicator is not
//      a Z₂ coboundary, i.e. the field takes three or more values around
//      that cycle. Node-valued data always glue, so this is reported as
//      parity, never as a contradiction (spec v1.1 STR-03).
//
// Edge statistics are computed per fixed chunk of the active-node list via
// util::parallel_reduce: the chunk count depends only on the input size
// and the combine tree preserves chunk order, so the output is identical
// at every thread count.
//
// ============================================================================

#include "apeiron/core/Workers.hpp"
#include "apeiron/systems/SheafConsistency.hpp"
#include "apeiron/core/SimdVec.hpp"
#include "apeiron/util/Json.hpp"
#include "apeiron/util/Monoid.hpp"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <numeric>
#include <optional>
#include <set>
#include <sstream>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

namespace apeiron::systems {

// ---- Union-Find for connected component analysis ----------------------------

namespace {

/// Disjoint-set (union-find) with path compression and union by rank.
/// Used to compute consistent connected components.
class UnionFind {
public:
    explicit UnionFind(uint32_t n)
        : parent_(n), rank_(n, 0) {
        std::iota(parent_.begin(), parent_.end(), 0u);
    }

    uint32_t find(uint32_t x) {
        while (parent_[x] != x) {
            parent_[x] = parent_[parent_[x]]; // Path halving
            x = parent_[x];
        }
        return x;
    }

    void unite(uint32_t a, uint32_t b) {
        a = find(a);
        b = find(b);
        if (a == b) return;
        if (rank_[a] < rank_[b]) std::swap(a, b);
        parent_[b] = a;
        if (rank_[a] == rank_[b]) ++rank_[a];
    }

    /// Count distinct components among the first n elements.
    [[nodiscard]] uint32_t count_components(uint32_t n) {
        std::vector<bool> seen(n, false);
        uint32_t count = 0;
        for (uint32_t i = 0; i < n; ++i) {
            uint32_t root = find(i);
            if (root < n && !seen[root]) {
                seen[root] = true;
                ++count;
            }
        }
        return count;
    }

private:
    std::vector<uint32_t> parent_;
    std::vector<uint32_t> rank_;
};

/// Union-find with Z₂ parity weights: records the relation
/// "parity(a) ⊕ parity(b) == label" per edge. When both endpoints already
/// share a root, the edge closes a fundamental cycle and the mismatch
/// parity is reported instead (odd cycle = nonzero Z₂ class).
/// Roots additionally carry a sticky conflict flag for odd-cycle counting.
class ParityUnionFind {
public:
    explicit ParityUnionFind(uint32_t n)
        : parent_(n), parity_(n, 0), rank_(n, 0), conflict_(n, 0) {
        std::iota(parent_.begin(), parent_.end(), 0u);
    }

    /// Compress the path; afterwards parity_[x] is relative to the root.
    uint32_t find(uint32_t x) {
        uint32_t root = x;
        uint8_t acc = 0;
        while (parent_[root] != root) {
            acc = static_cast<uint8_t>(acc ^ parity_[root]);
            root = parent_[root];
        }
        while (parent_[x] != root) {
            uint32_t p = parent_[x];
            uint8_t q = parity_[x];          // x relative to p (old)
            parent_[x] = root;
            parity_[x] = acc;                 // x relative to root
            acc = static_cast<uint8_t>(acc ^ q); // p relative to root
            x = p;
        }
        return root;
    }

    /// Impose "parity(a) ⊕ parity(b) == label". Returns 1 when a and b
    /// already shared a root and the relation contradicts the recorded
    /// parities (an odd fundamental cycle), else 0.
    uint8_t unite(uint32_t a, uint32_t b, uint8_t label) {
        uint32_t ra = find(a);
        uint32_t rb = find(b);
        const uint8_t offset = static_cast<uint8_t>(
            parity_[a] ^ parity_[b] ^ label);
        if (ra == rb) {
            if (offset != 0) conflict_[ra] = 1;
            return offset;
        }
        if (rank_[ra] >= rank_[rb]) {
            parent_[rb] = ra;
            parity_[rb] = offset;
            conflict_[ra] = static_cast<uint8_t>(conflict_[ra] | conflict_[rb]);
            if (rank_[ra] == rank_[rb]) ++rank_[ra];
        } else {
            parent_[ra] = rb;
            parity_[ra] = offset;
            conflict_[rb] = static_cast<uint8_t>(conflict_[rb] | conflict_[ra]);
        }
        return 0;
    }

    /// Flag the component containing x as parity-conflicted.
    void mark_conflict(uint32_t x) {
        conflict_[find(x)] = 1;
    }

    /// Whether x's component carries an odd-cycle conflict flag.
    [[nodiscard]] bool root_conflict(uint32_t x) {
        return conflict_[find(x)] != 0;
    }

private:
    std::vector<uint32_t> parent_;
    std::vector<uint8_t> parity_;   ///< Parity relative to parent
    std::vector<uint32_t> rank_;
    std::vector<uint8_t> conflict_;  ///< Per-root sticky odd-cycle flag
};

/// Compute the L2 distance between two embedding vectors.
/// Delegates to SIMD-accelerated kernel when available.
float embedding_distance(const float* a, const float* b, uint32_t dim) {
    return core::simd::distance_l2(a, b, static_cast<std::size_t>(dim));
}

// ---- Restriction maps --------------------------------------------------------

/// A restriction spec resolved against the actual stalk dimension.
/// Coordinates mode keeps only nonzero-weight comparison rows, so k counts
/// real comparisons and the blown-up incidence structure stays exact.
struct ResolvedRestriction {
    bool identity = true;
    std::vector<uint32_t> src;  ///< Source-endpoint stalk coordinates
    std::vector<uint32_t> tgt;  ///< Target-endpoint stalk coordinates
    std::vector<float> w;       ///< Per-comparison weights (all nonzero)
    uint32_t k = 0;             ///< Effective comparison dimension
};

/// Resolve a configured restriction against stalks of dimension embed_dim.
/// An invalid Coordinates spec degrades to identity and reports fallback.
ResolvedRestriction resolve_restriction(
    const RestrictionSpec& spec, uint32_t embed_dim, bool& fallback) {
    fallback = false;
    ResolvedRestriction r;
    if (spec.kind == RestrictionSpec::Kind::Identity) {
        r.identity = true;
        r.k = embed_dim;
        return r;
    }
    if (!spec.valid(embed_dim)) {
        fallback = true;
        r.identity = true;
        r.k = embed_dim;
        return r;
    }
    const auto& src = spec.source_indices;
    const auto& tgt = spec.target_indices.empty()
        ? spec.source_indices
        : spec.target_indices;
    for (std::size_t t = 0; t < src.size(); ++t) {
        const float w = spec.weights.empty() ? 1.0f : spec.weights[t];
        if (w == 0.0f) continue;  // zero weight drops the comparison row
        r.src.push_back(src[t]);
        r.tgt.push_back(tgt[t]);
        r.w.push_back(w);
    }
    r.identity = false;
    r.k = static_cast<uint32_t>(r.src.size());
    return r;
}

/// Per-edge coboundary under the resolved restriction maps:
/// δ(e) = ‖P_e^u·F(u) − P_e^v·F(v)‖₂.
float restricted_delta(
    const float* vu, const float* vv, uint32_t dim,
    const ResolvedRestriction& r) {
    if (r.identity) {
        return embedding_distance(vu, vv, dim);
    }
    double sum_sq = 0.0;
    for (std::size_t t = 0; t < r.src.size(); ++t) {
        const double d = static_cast<double>(r.w[t]) *
            (static_cast<double>(vu[r.src[t]]) -
             static_cast<double>(vv[r.tgt[t]]));
        sum_sq += d * d;
    }
    return static_cast<float>(std::sqrt(sum_sq));
}

// ---- Metadata sheaf: compact JSON scanning ------------------------------------
//
// Metadata blobs written at ingest are compact JSON objects
// ({"year":2020,"author":"Grace"}). Comparable values are top-level
// scalars; nested objects/arrays are skipped (they are not field-like
// data) and null counts as absent.

/// A comparable metadata value, with the JSON literal's kind retained.
struct MetaValue {
    enum class Kind : uint8_t { Number, Text, Boolean, Composite };
    Kind kind = Kind::Text;
    double number = 0.0;  ///< Valid when kind == Number
    std::string text;     ///< Valid when kind == Text or Boolean
};

/// Per-node comparable fields, sorted by field name.
using MetaMap = std::vector<std::pair<std::string, MetaValue>>;

/// Skip a JSON string (opening quote already consumed), unescaping it.
/// Returns nullopt on an unterminated string.
std::optional<std::string> json_read_string(
    std::string_view json, std::size_t& pos) {
    std::string out;
    while (pos < json.size() && json[pos] != '"') {
        if (json[pos] == '\\' && pos + 1 < json.size()) {
            ++pos;
            switch (json[pos]) {
                case 'n':  out += '\n'; break;
                case 't':  out += '\t'; break;
                case 'r':  out += '\r'; break;
                case 'b':  out += '\b'; break;
                case 'f':  out += '\f'; break;
                case '"':  out += '"'; break;
                case '\\': out += '\\'; break;
                case '/': out += '/'; break;
                default:   out += json[pos]; break;
            }
        } else {
            out += json[pos];
        }
        ++pos;
    }
    if (pos >= json.size()) return std::nullopt;  // unterminated
    ++pos;  // closing quote
    return out;
}

/// Skip a balanced {...} or [...] composite value.
bool json_skip_composite(std::string_view json, std::size_t& pos) {
    const char open = json[pos];
    const char close = (open == '{') ? '}' : ']';
    std::size_t depth = 0;
    while (pos < json.size()) {
        const char c = json[pos];
        if (c == '"') {
            ++pos;
            while (pos < json.size() && json[pos] != '"') {
                if (json[pos] == '\\' && pos + 1 < json.size()) ++pos;
                ++pos;
            }
            if (pos >= json.size()) return false;
        } else if (c == open) {
            ++depth;
        } else if (c == close) {
            --depth;
            if (depth == 0) {
                ++pos;
                return true;
            }
        }
        ++pos;
    }
    return false;  // unbalanced
}

/// Trim ASCII whitespace from both ends.
std::string_view trimmed(std::string_view s) {
    while (!s.empty() && (s.front() == ' ' || s.front() == '\t' ||
                           s.front() == '\n' || s.front() == '\r')) {
        s.remove_prefix(1);
    }
    while (!s.empty() && (s.back() == ' ' || s.back() == '\t' ||
                         s.back() == '\n' || s.back() == '\r')) {
        s.remove_suffix(1);
    }
    return s;
}

/// Parse a metadata blob into a key-sorted map of comparable values.
/// Malformed input parses best-effort up to the damage point. Duplicate
/// keys keep the first occurrence.
void parse_metadata_blob(std::string_view json, MetaMap& out) {
    out.clear();
    std::size_t pos = 0;
    auto ws = [&] {
        while (pos < json.size() &&
               (json[pos] == ' ' || json[pos] == '\t' ||
                json[pos] == '\n' || json[pos] == '\r')) {
            ++pos;
        }
    };
    ws();
    if (pos < json.size() && json[pos] == '{') {
        ++pos;
        while (true) {
            ws();
            if (pos >= json.size()) break;
            if (json[pos] == '}') break;  // end of object
            if (json[pos] != '"') break;  // malformed key
            ++pos;
            auto key = json_read_string(json, pos);
            if (!key) break;
            ws();
            if (pos >= json.size() || json[pos] != ':') break;
            ++pos;
            ws();
            if (pos >= json.size()) break;

            const char c = json[pos];
            if (c == '"') {
                ++pos;
                auto s = json_read_string(json, pos);
                if (!s) break;
                out.emplace_back(std::move(*key),
                                 MetaValue{MetaValue::Kind::Text, 0.0,
                                          std::move(*s)});
            } else if (c == '{' || c == '[') {
                // Nested containers are not comparable fields: recorded as
                // Composite so the caller can report them as skipped.
                if (!json_skip_composite(json, pos)) break;
                out.emplace_back(std::move(*key),
                                 MetaValue{MetaValue::Kind::Composite, 0.0, {}});
            } else if (json.compare(pos, 4, "true") == 0) {
                out.emplace_back(std::move(*key),
                                 MetaValue{MetaValue::Kind::Boolean, 0.0,
                                          "true"});
                pos += 4;
            } else if (json.compare(pos, 5, "false") == 0) {
                out.emplace_back(std::move(*key),
                                 MetaValue{MetaValue::Kind::Boolean, 0.0,
                                          "false"});
                pos += 5;
            } else if (json.compare(pos, 4, "null") == 0) {
                pos += 4;  // absent
            } else {
                // Number literal: print till ,} terminator.
                const std::size_t nstart = pos;
                while (pos < json.size() && json[pos] != ',' &&
                       json[pos] != '}') {
                    ++pos;
                }
                const std::string num(trimmed(json.substr(nstart, pos - nstart)));
                double d = 0.0;
                const auto res = std::from_chars(
                    num.data(), num.data() + num.size(), d);
                if (res.ec != std::errc{}) break;
                out.emplace_back(std::move(*key),
                                 MetaValue{MetaValue::Kind::Number, d, num});
            }

            ws();
            if (pos < json.size() && json[pos] == ',') {
                ++pos;
            } else {
                break;  // end of object or malformed trailing content
            }
        }
    }

    // Key-sorted with duplicates removed (first occurrence wins), so the
    // per-edge intersection and field lookups can use ordered scans.
    std::sort(out.begin(), out.end(),
              [](const std::pair<std::string, MetaValue>& a,
                 const std::pair<std::string, MetaValue>& b) {
                  return a.first < b.first;
              });
    out.erase(std::unique(out.begin(), out.end(),
                         [](const std::pair<std::string, MetaValue>& a,
                            const std::pair<std::string, MetaValue>& b) {
                             return a.first == b.first;
                         }),
              out.end());
}

/// Z₂ comparison of two metadata values. Same-kind values compare
/// numerically (numbers) or textually; a kind mismatch (JSON number on
/// one side, string on the other) counts as disagreement.
bool meta_disagrees(const MetaValue& a, const MetaValue& b) {
    if (a.kind != b.kind) return true;
    if (a.kind == MetaValue::Kind::Number) return a.number != b.number;
    return a.text != b.text;
}

/// One node's parsed comparable fields (NodeMetaList is node-ascending).
struct NodeMetaEntry {
    uint32_t node = 0;
    MetaMap fields;
};

/// Look up a node's parsed fields in a node-ascending list.
const MetaMap* find_meta(
    const std::vector<NodeMetaEntry>& metas, uint32_t node) {
    auto it = std::lower_bound(
        metas.begin(), metas.end(), node,
        [](const NodeMetaEntry& e, uint32_t n) { return e.node < n; });
    if (it == metas.end() || it->node != node) return nullptr;
    return &it->fields;
}

/// Look up one field in a key-sorted map.
const MetaValue* find_field(const MetaMap& map, const std::string& key) {
    auto it = std::lower_bound(
        map.begin(), map.end(), key,
        [](const std::pair<std::string, MetaValue>& e, const std::string& k) {
            return e.first < k;
        });
    if (it == map.end() || it->first != key) return nullptr;
    return &it->second;
}

// ---- Parallel chunk monoids --------------------------------------------------

/// Ordered per-chunk edge statistics (the monoid value).
struct EdgeChunk {
    std::vector<EdgeCoboundary> edges;  ///< In chunk (global) order
    double sum_sq     = 0.0;             ///< Σ δ²
    double sum_delta  = 0.0;             ///< Σ δ
    float  max_delta  = 0.0f;
    uint32_t inconsistent = 0;
    uint64_t excluded = 0;               ///< Relations with an end lacking a stalk
};

/// Order-preserving combine: b's edges follow a's; statistics fold.
struct EdgeChunkMonoid {
    using Value = EdgeChunk;
    [[nodiscard]] static Value identity() { return {}; }
    [[nodiscard]] static Value combine(Value a, Value b) {
        a.edges.insert(a.edges.end(),
                       std::make_move_iterator(b.edges.begin()),
                       std::make_move_iterator(b.edges.end()));
        a.sum_sq += b.sum_sq;
        a.sum_delta += b.sum_delta;
        a.max_delta = std::max(a.max_delta, b.max_delta);
        a.inconsistent += b.inconsistent;
        a.excluded += b.excluded;
        return a;
    }
};

/// Ordered per-chunk parsed metadata (node-ascending after the combine tree).
struct MetaListMonoid {
    using Value = std::vector<NodeMetaEntry>;
    [[nodiscard]] static Value identity() { return {}; }
    [[nodiscard]] static Value combine(Value a, Value b) {
        a.insert(a.end(),
                 std::make_move_iterator(b.begin()),
                 std::make_move_iterator(b.end()));
        return a;
    }
};

} // anonymous namespace

// ---- RestrictionSpec validation ----------------------------------------------

bool RestrictionSpec::valid(uint32_t embed_dim) const noexcept {
    if (kind == Kind::Identity) return true;
    if (source_indices.empty()) return false;
    if (!target_indices.empty() &&
        target_indices.size() != source_indices.size()) {
        return false;
    }
    if (!weights.empty() && weights.size() != source_indices.size()) {
        return false;
    }
    for (uint32_t i : source_indices) {
        if (i >= embed_dim) return false;
    }
    for (uint32_t i : target_indices) {
        if (i >= embed_dim) return false;
    }
    for (const float w : weights) {
        if (!std::isfinite(w)) return false;
    }
    return true;
}

// ---- Single-node consistency ------------------------------------------------

NodeConsistency compute_node_consistency(
    uint32_t node_id,
    const VectorAccessor& get_vector,
    const NeighborAccessor& get_neighbors,
    uint32_t embed_dim,
    float threshold)
{
    NodeConsistency nc;
    nc.node_id = node_id;

    const float* vec_u = get_vector(node_id);
    if (!vec_u || embed_dim == 0) {
        // No embedding available — cannot compute
        return nc;
    }

    auto neighbors = get_neighbors(node_id);
    nc.degree = static_cast<uint32_t>(neighbors.size());

    if (neighbors.empty()) {
        // Isolated node: trivially consistent (vacuously true)
        nc.score = 0.0f;
        nc.max_edge_delta = 0.0f;
        return nc;
    }

    double sum_delta = 0.0;
    float max_delta = 0.0f;

    for (auto& [nbr_id, _weight] : neighbors) {
        const float* vec_v = get_vector(nbr_id);
        if (!vec_v) continue; // Skip neighbors without vectors

        float delta = embedding_distance(vec_u, vec_v, embed_dim);
        sum_delta += static_cast<double>(delta);
        max_delta = std::max(max_delta, delta);
    }

    nc.score = (nc.degree > 0)
        ? static_cast<float>(sum_delta / static_cast<double>(nc.degree))
        : 0.0f;
    nc.max_edge_delta = max_delta;
    nc.flagged = nc.score > threshold;

    return nc;
}

// ---- Full graph consistency -------------------------------------------------

ConsistencyResult compute_consistency(
    const VectorAccessor& get_vector,
    const NeighborAccessor& get_neighbors,
    uint32_t num_nodes,
    uint32_t embed_dim,
    const SheafConfig& config,
    const MetadataAccessor& get_metadata,
    core::EventLog* event_log)
{
    ConsistencyResult result;
    result.threshold_used = config.threshold;

    const bool meta_mode = (config.mode == SheafMode::Metadata);

    if (num_nodes == 0) {
        return result;
    }
    if (!meta_mode && embed_dim == 0) {
        return result;
    }

    // -- Determine which nodes to process --
    std::vector<uint32_t> active_nodes;
    if (config.sample > 0 && config.sample < num_nodes) {
        // Deterministic sampling: evenly spaced nodes
        active_nodes.reserve(config.sample);
        float step = static_cast<float>(num_nodes) / static_cast<float>(config.sample);
        for (uint32_t i = 0; i < config.sample; ++i) {
            active_nodes.push_back(
                static_cast<uint32_t>(static_cast<float>(i) * step));
        }
    } else {
        // Use all nodes
        active_nodes.resize(num_nodes);
        std::iota(active_nodes.begin(), active_nodes.end(), 0u);
    }

    const uint32_t n = static_cast<uint32_t>(active_nodes.size());

    // -- Build lookup set for active nodes (for edge dedup) --
    std::vector<bool> is_active(num_nodes, false);
    for (uint32_t nid : active_nodes) {
        if (nid < num_nodes) is_active[nid] = true;
    }

    // -- Parallel scan setup --
    // Chunk count depends only on the input size (never on the thread
    // count), and the combine tree preserves chunk order, so the merged
    // result — and every statistic derived from it — is identical at
    // every thread count.
    const uint32_t units =
        std::min<uint32_t>(64u, static_cast<uint32_t>((n + 63u) / 64u));
    // ARC-02: 0 asks for the engine's limit; parallel_reduce leases the helpers.
    const uint32_t threads = config.threads == 0 ? core::worker_limit() : config.threads;
    auto chunk_begin = [n, units](uint32_t u) -> uint32_t {
        const std::size_t nn = n;
        return static_cast<uint32_t>(
            (static_cast<std::size_t>(u) * nn) / units);
    };

    // -- Resolve restriction maps (embedding mode) --
    bool restriction_fallback = false;
    const ResolvedRestriction restriction =
        meta_mode ? ResolvedRestriction{}
                  : resolve_restriction(config.restriction, embed_dim,
                                         restriction_fallback);
    if (restriction_fallback && config.strict) {
        // STR-03: an invalid coordinate set is refused, not silently
        // replaced by a whole-embedding comparison.
        result.error =
            "invalid restriction spec for stalk dimension " + std::to_string(embed_dim) +
            ": coordinates must be nonempty and below the dimension, with "
            "matching target and weight lengths and finite weights (strict "
            "mode; strict = false reproduces the identity fallback)";
        return result;
    }
    result.field = meta_mode ? "Z2" : "real";
    result.rank_method =
        meta_mode ? "exact: Z2 spanning forest per field"
        : restriction.identity ? "exact: d x (edges - nodes + components) per component"
                               : "exact: signed incidence on (node, coordinate) pairs";
    if (!meta_mode && !restriction.identity) {
        result.selected_coordinates = restriction.src;
    }

    // -- Relations, each once whichever way it points (spec Part 13:
    //    "Swapping orientation flips residual sign but preserves energy").
    //    lower[u] holds (v, weight) for u < v, the weight the larger of
    //    the two directions; a relation with an inactive end is excluded.
    std::vector<std::vector<std::pair<uint32_t, float>>> lower(num_nodes);
    for (uint32_t uid : active_nodes) {
        for (const auto& [vid, w] : get_neighbors(uid)) {
            if (vid == uid) continue;
            if (vid >= num_nodes || !is_active[vid]) {
                ++result.excluded_relations;
                continue;
            }
            const float weight = std::isfinite(w) && w > 0.0f ? w : 0.0f;
            lower[std::min(uid, vid)].emplace_back(std::max(uid, vid), weight);
        }
    }
    for (auto& l : lower) {
        std::sort(l.begin(), l.end());
        std::vector<std::pair<uint32_t, float>> merged;
        for (const auto& [v, w] : l) {
            if (!merged.empty() && merged.back().first == v) merged.back().second = std::max(merged.back().second, w);
            else merged.emplace_back(v, w);
        }
        l = std::move(merged);
    }

    // -- Collect edge coboundaries (undirected: source < target) --
    std::vector<EdgeCoboundary> all_edges;
    double sum_sq = 0.0;  // For Frobenius norm
    double sum_delta = 0.0;
    float global_max = 0.0f;
    uint32_t inconsistent_count = 0;
    uint32_t edges_without_shared_fields = 0;

    if (!meta_mode) {
        // Parallel per-chunk edge statistics (embedding sheaf).
        EdgeChunk merged = util::parallel_reduce<EdgeChunkMonoid>(
            threads, units,
            [&](uint32_t u) -> EdgeChunk {
                EdgeChunk part;
                if (config.control.check() != core::StopReason::None) return part;
                const uint32_t begin = chunk_begin(u);
                const uint32_t end = chunk_begin(u + 1);
                for (uint32_t i = begin; i < end; ++i) {
                    const uint32_t uid = active_nodes[i];
                    const float* vec_u = get_vector(uid);
                    if (!vec_u) {
                        part.excluded += lower[uid].size();
                        continue;
                    }

                    for (const auto& [vid, weight] : lower[uid]) {
                        const float* vec_v = get_vector(vid);
                        if (!vec_v) {
                            ++part.excluded;
                            continue;
                        }

                        const float delta =
                            restricted_delta(vec_u, vec_v, embed_dim,
                                              restriction);
                        const bool consistent = (delta <= config.threshold);
                        part.edges.push_back(EdgeCoboundary{
                            .source = uid,
                            .target = vid,
                            .delta = delta,
                            .weight = weight,
                            .consistent = consistent});
                        part.sum_sq += static_cast<double>(delta) *
                                       static_cast<double>(delta);
                        part.sum_delta += static_cast<double>(delta);
                        part.max_delta = std::max(part.max_delta, delta);
                        if (!consistent) ++part.inconsistent;
                    }
                }
                return part;
            });
        all_edges = std::move(merged.edges);
        sum_sq = merged.sum_sq;
        sum_delta = merged.sum_delta;
        global_max = merged.max_delta;
        inconsistent_count = merged.inconsistent;
        result.excluded_relations += merged.excluded;
    } else {
        // Metadata sheaf over Z₂.
        // 1) Parallel per-chunk parse of the metadata blobs.
        std::vector<std::string> selected;  // sorted allowlist
        selected = config.metadata_fields;
        std::sort(selected.begin(), selected.end());
        selected.erase(std::unique(selected.begin(), selected.end()),
                       selected.end());

        std::vector<NodeMetaEntry> metas =
            util::parallel_reduce<MetaListMonoid>(threads, units,
                [&](uint32_t u) -> std::vector<NodeMetaEntry> {
                    std::vector<NodeMetaEntry> part;
                    if (config.control.check() != core::StopReason::None) return part;
                    const uint32_t begin = chunk_begin(u);
                    const uint32_t end = chunk_begin(u + 1);
                    for (uint32_t i = begin; i < end; ++i) {
                        const uint32_t nid = active_nodes[i];
                        std::string blob;
                        if (get_metadata) blob = get_metadata(nid);
                        if (blob.empty()) continue;  // no metadata
                        MetaMap fields;
                        parse_metadata_blob(blob, fields);
                        if (!selected.empty()) {
                            // Restriction map: keep selected fields only.
                            MetaMap kept;
                            kept.reserve(fields.size());
                            for (auto& [key, value] : fields) {
                                if (std::binary_search(selected.begin(),
                                                       selected.end(), key)) {
                                    kept.emplace_back(key, value);
                                }
                            }
                            fields = std::move(kept);
                        }
                        part.push_back(
                            NodeMetaEntry{nid, std::move(fields)});
                    }
                    return part;
                });

        // Nested containers are not comparable: report their names once
        // and drop them before any comparison.
        {
            std::vector<std::string> skipped;
            for (auto& entry : metas) {
                auto& fields = entry.fields;
                for (const auto& [key, value] : fields) {
                    if (value.kind == MetaValue::Kind::Composite) skipped.push_back(key);
                }
                fields.erase(std::remove_if(fields.begin(), fields.end(),
                                            [](const auto& kv) {
                                                return kv.second.kind ==
                                                       MetaValue::Kind::Composite;
                                            }),
                             fields.end());
            }
            std::sort(skipped.begin(), skipped.end());
            skipped.erase(std::unique(skipped.begin(), skipped.end()), skipped.end());
            result.skipped_fields = std::move(skipped);
        }

        // 2) Sequential edge labeling (cheap map lookups).
        //    Edge δ = disagreement indicator: 1 iff any shared comparable
        //    field differs. A field present at only one endpoint imposes
        //    no comparison (skip policy); an edge sharing no field
        //    imposes no constraint at all.
        all_edges.reserve(static_cast<std::size_t>(n) * 4u);
        core::OpMeter meter(config.control);
        for (uint32_t uid : active_nodes) {
            if (meter.tick()) break;
            for (const auto& [vid, weight] : lower[uid]) {

                const MetaMap* mu = find_meta(metas, uid);
                const MetaMap* mv = find_meta(metas, vid);
                bool any_disagree = false;
                bool any_shared = false;
                if (mu && mv) {
                    std::size_t i = 0, j = 0;
                    while (i < mu->size() && j < mv->size()) {
                        const auto& eu = (*mu)[i];
                        const auto& ev = (*mv)[j];
                        if (eu.first == ev.first) {
                            any_shared = true;
                            if (meta_disagrees(eu.second, ev.second)) {
                                any_disagree = true;
                            }
                            ++i;
                            ++j;
                        } else if (eu.first < ev.first) {
                            ++i;
                        } else {
                            ++j;
                        }
                    }
                }
                if (!any_shared) ++edges_without_shared_fields;

                const float delta = any_disagree ? 1.0f : 0.0f;
                // Zero-disagreement rule: any differing shared field makes
                // the edge inconsistent (the threshold is not applied).
                const bool consistent = !any_disagree;
                all_edges.push_back(EdgeCoboundary{
                    .source = uid,
                    .target = vid,
                    .delta = delta,
                    .weight = weight,
                    .consistent = consistent});

                sum_sq += static_cast<double>(delta) *
                          static_cast<double>(delta);
                sum_delta += static_cast<double>(delta);
                global_max = std::max(global_max, delta);
                if (!consistent) ++inconsistent_count;
            }
        }

        // 3) Comparable-field universe (auto-detect or configured).
        std::vector<std::string> field_names;
        if (!selected.empty()) {
            field_names = selected;
        } else {
            for (const auto& [node, fields] : metas) {
                for (const auto& [key, _value] : fields) {
                    field_names.push_back(key);
                }
            }
            std::sort(field_names.begin(), field_names.end());
            field_names.erase(std::unique(field_names.begin(),
                                          field_names.end()),
                              field_names.end());
        }
        result.metadata_fields_compared =
            static_cast<uint32_t>(field_names.size());

        // 4) H¹ over Z₂ per field constraint graph G_f: its dimension
        //    β₁(G_f) = E_f − V_f + C_f, and the parity class of the
        //    disagreement indicator (spanning forest + back-edge parity).
        //    An odd cycle needs three or more values around it; it is
        //    parity, not a contradiction.
        std::vector<uint32_t> root_seen(num_nodes, 0);
        std::vector<uint32_t> node_seen(num_nodes, 0);
        uint32_t total_conflicts = 0;
        uint64_t total_dimension = 0;
        for (std::size_t fi = 0; fi < field_names.size(); ++fi) {
            const std::string& field = field_names[fi];
            ParityUnionFind puf(num_nodes);
            std::vector<uint32_t> touched;
            uint64_t field_edges = 0;
            ConsistencyResult::MetadataField report;
            report.field = field;
            {
                std::set<std::pair<int, std::string>> values;
                for (const auto& [node, fields] : metas) {
                    const MetaValue* v = find_field(fields, field);
                    if (!v) continue;
                    ++report.rows;
                    values.emplace(static_cast<int>(v->kind),
                                   v->kind == MetaValue::Kind::Number ? util::json_number(v->number) : v->text);
                }
                report.cardinality = values.size();
            }
            for (const auto& e : all_edges) {
                const MetaMap* mu = find_meta(metas, e.source);
                const MetaMap* mv = find_meta(metas, e.target);
                if (!mu || !mv) continue;
                const MetaValue* vu = find_field(*mu, field);
                const MetaValue* vv = find_field(*mv, field);
                if (!vu || !vv) continue;  // field missing on one side: skip
                const uint8_t label = meta_disagrees(*vu, *vv) ? 1u : 0u;
                const uint8_t cycle = puf.unite(e.source, e.target, label);
                if (cycle != 0) {
                    puf.mark_conflict(e.source);
                    if (!report.witness) report.witness = std::make_pair(e.source, e.target);
                }
                touched.push_back(e.source);
                touched.push_back(e.target);
                ++field_edges;
            }
            // Count distinct conflicted roots among touched nodes.
            const uint32_t stamp =
                static_cast<uint32_t>(fi) + 1u;
            uint32_t field_conflicts = 0;
            uint64_t field_nodes = 0;
            uint64_t field_components = 0;
            for (uint32_t node : touched) {
                if (node_seen[node] != stamp) {
                    node_seen[node] = stamp;
                    ++field_nodes;
                }
                const uint32_t root = puf.find(node);
                if (root_seen[root] == stamp) continue;
                root_seen[root] = stamp;
                ++field_components;
                if (puf.root_conflict(root)) ++field_conflicts;
            }
            result.active_rows += field_edges;
            total_dimension += field_edges + field_components - field_nodes;
            report.relations = field_edges;
            report.dimension = field_edges + field_components - field_nodes;
            report.parity_classes = field_conflicts;
            report.binary_encoding_mismatch = field_conflicts > 0 && report.cardinality > 2;
            result.metadata_field_reports.push_back(std::move(report));
            if (field_conflicts > 0) {
                total_conflicts += field_conflicts;
                result.parity_fields.push_back(field);
            }
        }
        result.h1_dimension = static_cast<uint32_t>(
            std::min<uint64_t>(total_dimension, UINT32_MAX));
        result.parity_classes = total_conflicts;
        result.metadata_conflict_fields = result.parity_fields;  // v1 name
        result.metadata_edges_with_disagreement = inconsistent_count;
        result.metadata_edges_without_shared_fields =
            edges_without_shared_fields;
    }

    // ARC-03: a stop seen by any scan chunk is still visible here (a
    // cancel stays requested, a passed deadline stays passed). Nothing
    // computed from a partial scan is reported.
    if (const auto stop = config.control.check(); stop != core::StopReason::None) {
        result = ConsistencyResult{};
        result.stop_reason = stop;
        result.error = std::string("stopped (") + core::stop_reason_name(stop) +
                       "); nothing reported";
        return result;
    }

    // -- Per-node scores --
    // Per-node accumulators (sequential pass over the merged edge list:
    // identical to the historical in-loop accumulation).
    struct NodeAcc {
        double sum_delta     = 0.0;
        float  max_delta     = 0.0f;
        uint32_t edge_count  = 0;
        double sum_w_sq      = 0.0;  ///< Σ w_e δ_e²
        double sum_w         = 0.0;  ///< Σ w_e
    };
    std::vector<NodeAcc> node_accs(num_nodes);

    for (const auto& e : all_edges) {
        node_accs[e.source].sum_delta += static_cast<double>(e.delta);
        node_accs[e.source].max_delta =
            std::max(node_accs[e.source].max_delta, e.delta);
        node_accs[e.source].edge_count++;

        node_accs[e.target].sum_delta += static_cast<double>(e.delta);
        node_accs[e.target].max_delta =
            std::max(node_accs[e.target].max_delta, e.delta);
        node_accs[e.target].edge_count++;

        const double w = static_cast<double>(e.weight);
        const double wd2 = w * static_cast<double>(e.delta) * static_cast<double>(e.delta);
        for (const uint32_t end : {e.source, e.target}) {
            node_accs[end].sum_w_sq += wd2;
            node_accs[end].sum_w += w;
        }
    }
    result.evaluated_relations = all_edges.size();

    result.node_scores.reserve(n);
    for (uint32_t nid : active_nodes) {
        auto& acc = node_accs[nid];
        NodeConsistency nc;
        nc.node_id = nid;
        nc.degree = acc.edge_count;
        nc.score = (acc.edge_count > 0)
            ? static_cast<float>(acc.sum_delta / static_cast<double>(acc.edge_count))
            : 0.0f;
        nc.max_edge_delta = acc.max_delta;
        nc.valid_weight = acc.sum_w;
        if (acc.sum_w > 0.0) nc.rms = static_cast<float>(std::sqrt(acc.sum_w_sq / acc.sum_w));
        // Embedding mode flags by threshold; metadata mode flags any node
        // incident to a disagreeing edge (zero-disagreement rule).
        nc.flagged = meta_mode ? (nc.score > 0.0f)
                               : (nc.score > config.threshold);

        if (nc.flagged) {
            result.flagged_nodes.push_back(nid);
        }

        result.node_scores.push_back(nc);
    }

    // Sort flagged nodes by score (worst first)
    std::sort(result.flagged_nodes.begin(), result.flagged_nodes.end(),
        [&node_accs](uint32_t a, uint32_t b) {
            double sa = (node_accs[a].edge_count > 0)
                ? node_accs[a].sum_delta / static_cast<double>(node_accs[a].edge_count)
                : 0.0;
            double sb = (node_accs[b].edge_count > 0)
                ? node_accs[b].sum_delta / static_cast<double>(node_accs[b].edge_count)
                : 0.0;
            return sa > sb;
        });

    // -- Global edge statistics --
    result.total_edges = static_cast<uint32_t>(all_edges.size());
    result.inconsistent_edges = inconsistent_count;
    result.global_frobenius = static_cast<float>(std::sqrt(sum_sq));
    result.max_delta = global_max;

    if (!all_edges.empty()) {
        result.mean_delta = static_cast<float>(
            sum_delta / static_cast<double>(all_edges.size()));

        // Compute median delta
        std::vector<float> deltas;
        deltas.reserve(all_edges.size());
        for (auto& e : all_edges) deltas.push_back(e.delta);
        std::sort(deltas.begin(), deltas.end());
        auto mid = deltas.size() / 2;
        result.median_delta = (deltas.size() % 2 == 0)
            ? (deltas[mid - 1] + deltas[mid]) / 2.0f
            : deltas[mid];
    }

    // -- Connected component analysis (H⁰) --
    // Embedding mode: components of the consistent-edge subgraph
    // (historical approximation, kept for backward compatibility).
    // Metadata mode: components with zero disagreement on every edge.
    UnionFind uf_total(num_nodes);

    for (auto& e : all_edges) {
        uf_total.unite(e.source, e.target);
    }

    result.total_components = uf_total.count_components(num_nodes);

    // Component indexing (first-seen root order — deterministic) and
    // per-component node/edge tallies for the H¹ detail.
    constexpr uint32_t kNoComp = 0xffffffffu;
    std::vector<uint32_t> comp_root_id(num_nodes, kNoComp);
    uint32_t ncomps = 0;
    for (uint32_t i = 0; i < num_nodes; ++i) {
        uint32_t root = uf_total.find(i);
        if (comp_root_id[root] == kNoComp) {
            comp_root_id[root] = ncomps;
            ++ncomps;
        }
    }
    std::vector<uint32_t> comp_of(num_nodes, kNoComp);
    std::vector<uint32_t> comp_nodes(ncomps, 0);
    std::vector<uint32_t> comp_edges(ncomps, 0);
    for (uint32_t i = 0; i < num_nodes; ++i) {
        comp_of[i] = comp_root_id[uf_total.find(i)];
        ++comp_nodes[comp_of[i]];
    }
    for (const auto& e : all_edges) {
        ++comp_edges[comp_of[e.source]];
    }

    if (!meta_mode) {
        UnionFind uf_consistent(num_nodes);
        for (auto& e : all_edges) {
            if (e.consistent) {
                uf_consistent.unite(e.source, e.target);
            }
        }
        result.consistent_components =
            uf_consistent.count_components(num_nodes);
    } else {
        std::vector<uint32_t> comp_bad(ncomps, 0);
        for (const auto& e : all_edges) {
            if (!e.consistent) ++comp_bad[comp_of[e.source]];
        }
        for (uint32_t c = 0; c < ncomps; ++c) {
            if (comp_bad[c] == 0) ++result.consistent_components;
        }
    }

    // -- True H¹ (embedding sheaf) --
    if (!meta_mode) {
        result.active_rows = static_cast<uint64_t>(all_edges.size()) * restriction.k;
        result.h1_components.resize(ncomps);
        if (restriction.identity) {
            // Closed form: rank δ₀ per component = d·(n_c − 1), so
            // H¹_c = d·(e_c − n_c + 1) = d·β₁_c.
            for (uint32_t c = 0; c < ncomps; ++c) {
                const int64_t betti1 =
                    static_cast<int64_t>(comp_edges[c]) -
                    static_cast<int64_t>(comp_nodes[c]) + 1;
                const uint32_t h1 = static_cast<uint32_t>(
                    std::max<int64_t>(0, betti1) *
                    static_cast<int64_t>(embed_dim));
                result.h1_components[c] = ComponentH1{
                    .nodes = comp_nodes[c],
                    .edges = comp_edges[c],
                    .h1_dimension = h1};
                result.h1_dimension += h1;
            }
        } else {
            // Coordinate restrictions: exact rank on the blown-up vertex
            // set B = {(node, stalk coordinate)}. One blow-up edge per
            // nonzero-weight comparison row; rank δ₀ = |V(B)| − c(B).
            std::vector<uint32_t> comp_c1(ncomps, 0);   // dim C¹ per comp
            std::vector<uint32_t> comp_touched(ncomps, 0);
            std::vector<uint32_t> comp_roots(ncomps, 0);
            for (const auto& e : all_edges) {
                comp_c1[comp_of[e.source]] += restriction.k;
            }

            // Compact first-seen vertex ids (deterministic: edges in
            // collection order, coordinates in comparison order).
            const uint64_t dim64 = embed_dim;
            std::unordered_map<uint64_t, uint32_t> vertex_id;
            std::vector<uint64_t> vertex_keys;  // vertex_keys[id] == key
            std::vector<std::pair<uint32_t, uint32_t>> blowup_edges;
            auto intern = [&](uint64_t key) -> uint32_t {
                auto [it, inserted] = vertex_id.emplace(
                    key, static_cast<uint32_t>(vertex_keys.size()));
                if (inserted) vertex_keys.push_back(key);
                return it->second;
            };
            for (const auto& e : all_edges) {
                for (std::size_t t = 0; t < restriction.src.size(); ++t) {
                    const uint64_t ku =
                        static_cast<uint64_t>(e.source) * dim64 +
                        restriction.src[t];
                    const uint64_t kv =
                        static_cast<uint64_t>(e.target) * dim64 +
                        restriction.tgt[t];
                    blowup_edges.emplace_back(intern(ku), intern(kv));
                }
            }

            UnionFind blowup(static_cast<uint32_t>(vertex_keys.size()));
            for (const auto& [a, b] : blowup_edges) {
                blowup.unite(a, b);
            }

            // Per-component rank: touched vertices minus blow-up components.
            std::vector<uint32_t> root_seen(
                vertex_keys.size(), 0);
            for (std::size_t id = 0; id < vertex_keys.size(); ++id) {
                const uint32_t node = static_cast<uint32_t>(
                    vertex_keys[id] / dim64);
                const uint32_t c = comp_of[node];
                ++comp_touched[c];
                const uint32_t root = blowup.find(
                    static_cast<uint32_t>(id));
                if (root_seen[root] == 0) {
                    root_seen[root] = 1;
                    ++comp_roots[c];
                }
            }
            for (uint32_t c = 0; c < ncomps; ++c) {
                const int64_t rank = static_cast<int64_t>(comp_touched[c]) -
                                    static_cast<int64_t>(comp_roots[c]);
                const int64_t h1 = static_cast<int64_t>(comp_c1[c]) - rank;
                result.h1_components[c] = ComponentH1{
                    .nodes = comp_nodes[c],
                    .edges = comp_edges[c],
                    .h1_dimension = static_cast<uint32_t>(
                        std::max<int64_t>(0, h1))};
                result.h1_dimension += result.h1_components[c].h1_dimension;
            }
        }
    }

    // -- Restriction-map provenance --
    if (meta_mode) {
        result.restriction_mode = "metadata";
    } else if (restriction.identity) {
        result.restriction_mode = restriction_fallback
            ? "identity (fallback: invalid restriction spec)"
            : "identity";
    } else {
        result.restriction_mode =
            "coordinates[" + std::to_string(restriction.k) + "]";
    }

    // -- Top-K worst edges --
    std::sort(all_edges.begin(), all_edges.end(),
        [](const EdgeCoboundary& a, const EdgeCoboundary& b) {
            return a.delta > b.delta;
        });
    auto top_k = std::min(all_edges.size(), std::size_t{10});
    result.worst_edges.assign(all_edges.begin(), all_edges.begin() +
                              static_cast<std::ptrdiff_t>(top_k));

    // Tier-3 viz (spec §5.5): record the computation. source = flagged
    // node count, target = inconsistent edge count, value = worst edge δ.
    if (event_log) {
        event_log->record(
            core::EventType::ConsistencyComputed,
            result.num_flagged(),
            result.inconsistent_edges,
            result.max_delta);
    }

    return result;
}

// ---- Formatting -------------------------------------------------------------

std::string format_consistency(
    const ConsistencyResult& result,
    bool verbose)
{
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(4);
    if (!result.error.empty()) {
        oss << "Sheaf Consistency Report\n"
            << "========================\n"
            << "  Refused: " << result.error << "\n";
        return oss.str();
    }

    const bool meta_mode = (result.restriction_mode == "metadata");

    oss << "Sheaf Consistency Report\n"
        << "========================\n"
        << "  Nodes examined:        " << result.num_nodes() << "\n"
        << "  Edges examined:        " << result.total_edges << "\n"
        << "  Threshold:             " << result.threshold_used << "\n"
        << "\n"
        << "Coboundary Statistics (δ₀):\n"
        << "  Mean δ:                " << result.mean_delta << "\n"
        << "  Median δ:              " << result.median_delta << "\n"
        << "  Max δ:                 " << result.max_delta << "\n"
        << "  Residual ‖δ₀F‖_F:     " << result.global_frobenius
        << "   (this data; 0 = the stalks agree)\n"
        << "\n"
        << "Sheaf:\n"
        << "  Base space:            " << result.base_space << " (no 2-cells)\n"
        << "  Field:                 " << result.field << "\n"
        << "  Restriction maps:      " << result.restriction_mode << "\n"
        << "  Normalization:         " << result.normalization << "\n"
        << "  Active rows (dim C¹):  " << result.active_rows << "\n"
        << "  Rank method:           " << result.rank_method << "\n";
    if (!result.selected_coordinates.empty()) {
        oss << "  Coordinates:           ";
        for (std::size_t i = 0; i < result.selected_coordinates.size(); ++i) {
            if (i > 0) oss << ", ";
            oss << result.selected_coordinates[i];
        }
        oss << "\n";
    }
    oss << "\n"
        << "Cohomology Approximation:\n"
        << "  H⁰ (consistent comp):  " << result.consistent_components << "\n"
        << "  Total components:       " << result.total_components << "\n"
        << "  Inconsistent edges:     " << result.inconsistent_edges
        << " / " << result.total_edges << "\n"
        << "\n"
        << "H¹ (structure of graph and maps, not of the data):\n"
        << "  H¹ dimension:           " << result.h1_dimension << "\n";

    // Per-component H¹ detail (embedding mode, verbose only)
    if (verbose && !result.h1_components.empty()) {
        auto shown = std::min(result.h1_components.size(), std::size_t{10});
        for (std::size_t i = 0; i < shown; ++i) {
            auto& c = result.h1_components[i];
            oss << "  component " << i << ": "
                << c.nodes << " nodes, " << c.edges << " edges, H¹="
                << c.h1_dimension << "\n";
        }
        if (result.h1_components.size() > shown) {
            oss << "  ... and "
                << (result.h1_components.size() - shown) << " more\n";
        }
    }

    // Metadata sheaf section
    if (meta_mode) {
        oss << "\n"
            << "Metadata Sheaf (Z₂):\n"
            << "  Fields compared:         "
            << result.metadata_fields_compared << "\n"
            << "  Edges w/ disagreement:   "
            << result.metadata_edges_with_disagreement
            << " / " << result.total_edges << "\n"
            << "  Edges w/o shared fields:  "
            << result.metadata_edges_without_shared_fields << "\n"
            << "  Odd-parity fields:        ";
        if (result.parity_fields.empty()) {
            oss << "(none)";
        } else {
            for (std::size_t i = 0; i < result.parity_fields.size(); ++i) {
                if (i > 0) oss << ", ";
                oss << result.parity_fields[i];
            }
            oss << "  (" << result.parity_classes
                << " class(es): three or more values around a cycle; not a contradiction)";
        }
        oss << "\n";
        if (!result.skipped_fields.empty()) {
            oss << "  Skipped (not comparable): ";
            for (std::size_t i = 0; i < result.skipped_fields.size(); ++i) {
                if (i > 0) oss << ", ";
                oss << result.skipped_fields[i];
            }
            oss << "\n";
        }
        oss
            << "  Note: edge consistency uses the zero-disagreement rule "
               "(threshold not applied)\n";
    }

    oss << "\n"
        << "Flagged Nodes:            " << result.num_flagged()
        << (meta_mode ? " (any disagreeing edge)\n"
                     : " (score > " + std::to_string(result.threshold_used) + ")\n");

    // Show worst edges
    if (!result.worst_edges.empty()) {
        oss << "\nTop inconsistent edges:\n";
        auto shown = std::min(result.worst_edges.size(), std::size_t{10});
        for (std::size_t i = 0; i < shown; ++i) {
            auto& e = result.worst_edges[i];
            oss << "  " << e.source << " -- " << e.target
                << "  δ=" << e.delta
                << (e.consistent ? "  ✓" : "  ✗") << "\n";
        }
    }

    // Verbose: per-node breakdown
    if (verbose && !result.node_scores.empty()) {
        oss << "\nPer-node scores";
        // Sort by score descending for display
        auto sorted = result.node_scores;
        std::sort(sorted.begin(), sorted.end(),
            [](const NodeConsistency& a, const NodeConsistency& b) {
                return a.score > b.score;
            });

        auto shown = std::min(sorted.size(), std::size_t{50});
        oss << " (top " << shown << " of " << sorted.size() << "):\n";
        oss << "  " << std::left
            << std::setw(8) << "NODE"
            << std::setw(10) << "SCORE"
            << std::setw(10) << "MAX_δ"
            << std::setw(8) << "DEGREE"
            << "FLAG\n";
        for (std::size_t i = 0; i < shown; ++i) {
            auto& nc = sorted[i];
            oss << "  " << std::left
                << std::setw(8) << nc.node_id
                << std::setw(10) << nc.score
                << std::setw(10) << nc.max_edge_delta
                << std::setw(8) << nc.degree
                << (nc.flagged ? "✗" : "✓") << "\n";
        }
        if (sorted.size() > shown) {
            oss << "  ... and " << (sorted.size() - shown) << " more\n";
        }
    }

    return oss.str();
}

} // namespace apeiron::systems
