// src/query/Cql2Session.cpp
// ============================================================================
// Executing CQL dialect 2 (see include/apeiron/query/Cql2Session.hpp).
// ============================================================================

#include "apeiron/core/Metrics.hpp"
#include "apeiron/core/Trace.hpp"
#include "apeiron/query/Cql2Session.hpp"

#include "apeiron/ArenaSession.hpp"
#include "apeiron/core/Digest.hpp"
#include "apeiron/core/GraphReranker.hpp"
#include "apeiron/core/OpControl.hpp"
#include "apeiron/core/SimdVec.hpp"
#include "apeiron/core/Superblock.hpp"
#include "apeiron/query/Executor.hpp"
#include "apeiron/systems/CommunityAlign.hpp"
#include "apeiron/systems/DiagramDistance.hpp"
#include "apeiron/systems/Explore.hpp"
#include "apeiron/systems/Packet.hpp"
#include "apeiron/systems/GraphSpaces.hpp"
#include "apeiron/systems/Lexical.hpp"
#include "apeiron/systems/Branches.hpp"
#include "apeiron/systems/Curation.hpp"
#include "apeiron/systems/Families.hpp"
#include "apeiron/systems/LinkScores.hpp"
#include "apeiron/systems/Exposure.hpp"
#include "apeiron/systems/Monitors.hpp"
#include "apeiron/systems/Lineage.hpp"
#include "apeiron/systems/LayerMix.hpp"
#include "apeiron/systems/Louvain.hpp"
#include "apeiron/systems/Mapper.hpp"
#include "apeiron/systems/PersistentHomology.hpp"
#include "apeiron/systems/PhysarumSolver.hpp"
#include "apeiron/systems/Proposals.hpp"
#include "apeiron/systems/Routes.hpp"
#include "apeiron/systems/SheafConsistency.hpp"
#include "apeiron/systems/UnitSheaf.hpp"
#include "apeiron/util/Json.hpp"

#include <algorithm>
#include <chrono>
#include <array>
#include <limits>
#include <queue>
#include <charconv>
#include <cmath>
#include <expected>
#include <cerrno>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <map>
#include <numeric>
#include <set>
#include <sstream>
#include <unistd.h>
#include <unordered_map>
#include <unordered_set>
#include <variant>

namespace apeiron::query::cql2 {

namespace {

using util::JsonWriter;

// ---- Errors ------------------------------------------------------------------------

struct Failure {
    std::string code;
    std::string stage = "execute";
    std::string message;
    std::optional<Span> span;
};

Failure fail(std::string code, std::string message, std::optional<Span> span = std::nullopt,
             std::string stage = "execute") {
    return Failure{.code = std::move(code), .stage = std::move(stage), .message = std::move(message),
                   .span = span};
}

std::string upper(std::string s) {
    for (auto& c : s) c = static_cast<char>(std::toupper(static_cast<unsigned char>(c)));
    return s;
}

std::string lower(std::string s) {
    for (auto& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return s;
}

Failure branch_failure(const systems::BranchError& e, std::optional<Span> span = std::nullopt) {
    return fail(upper(e.code), e.message, span);
}

Failure stop_failure(core::StopReason r, std::string_view what) {
    if (r == core::StopReason::Deadline)
        return fail("LIMIT", std::string(what) + ": past its deadline; nothing reported");
    return fail("INTERRUPTED", std::string(what) + ": cancelled; nothing reported");
}

bool is_hex64(std::string_view s) {
    return s.size() == 64 && std::all_of(s.begin(), s.end(), [](char c) {
               return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f');
           });
}

std::string sha256_hex(std::string_view bytes) { return core::to_hex(core::Sha256::of(bytes)); }

const char* metric_name(core::simd::Metric m) {
    switch (m) {
    case core::simd::Metric::L2: return "squared_l2";
    case core::simd::Metric::Cosine: return "cosine";
    case core::simd::Metric::IP: return "negative_inner_product";
    }
    return "unknown";
}

std::string relation_name(core::EdgeType t) { return lower(util::edge_type_name(static_cast<uint8_t>(t))); }

const char* layer_name(core::EdgeType t) {
    switch (t) {
    case core::EdgeType::Original: return "source";
    case core::EdgeType::HNSW: return "geometric";
    case core::EdgeType::Hallucinated: return "inferred";
    case core::EdgeType::Physarum: return "flow";
    case core::EdgeType::Manual: return "curated";
    }
    return "unknown";
}

/// The reverse arc carries the same relation type.
bool symmetric_arc(const core::Graph& g, uint32_t u, const core::HalfEdge& e) {
    for (const auto& r : g.neighbors(e.target))
        if (r.target == u && r.type == e.type) return true;
    for (const auto& r : g.suppressed(e.target, u))
        if (r.type == e.type) return true;
    return false;
}

bool has_arc(const core::Graph& g, uint32_t u, uint32_t v, core::EdgeType t) {
    if (u >= g.num_nodes()) return false;
    for (const auto& e : g.neighbors(u))
        if (e.target == v && e.type == t) return true;
    for (const auto& e : g.suppressed(u, v))
        if (e.type == t) return true;
    return false;
}

/// A row reference "A-B" by row numbers.
std::optional<std::pair<uint32_t, uint32_t>> row_pair(std::string_view s) {
    const auto dash = s.find('-');
    if (dash == std::string_view::npos) return std::nullopt;
    uint32_t a = 0, b = 0;
    const auto pa = std::from_chars(s.data(), s.data() + dash, a);
    const auto pb = std::from_chars(s.data() + dash + 1, s.data() + s.size(), b);
    if (pa.ec != std::errc{} || pa.ptr != s.data() + dash || pb.ec != std::errc{} ||
        pb.ptr != s.data() + s.size() || dash == 0 || dash + 1 == s.size())
        return std::nullopt;
    return std::pair{a, b};
}

// ---- Stored results ------------------------------------------------------------------

struct Stored {
    std::string name;            ///< Empty: unnamed (latest only)
    std::string kind;            ///< Registry result kind (path for routes too)
    std::string variant;         ///< The result variant written
    std::string branch;
    std::string head;
    std::string envelope;
    std::shared_ptr<const systems::ProposalSet> set;
    std::optional<std::pair<uint32_t, uint32_t>> endpoints;  ///< path: requested rows
    std::vector<uint32_t> labels;                            ///< communities, per node
    std::shared_ptr<const systems::MapperResult> mapper;
    std::shared_ptr<const Checked> query;  ///< hits, homology: the statement, for COMPARE replays
    /// packet: each item's passage key and exact serialized block, in order,
    /// and the tokenizer id (a later PACKET previous= keeps a stable prefix).
    std::vector<std::pair<std::string, std::string>> packet_blocks;
    std::string packet_tokenizer;
};

// ---- Three-valued SELECT logic ---------------------------------------------------------

enum class Tri : uint8_t { False, True, Unknown };

using Cell = std::variant<std::monostate, double, std::string, bool>;

Tri tri_not(Tri t) {
    if (t == Tri::Unknown) return t;
    return t == Tri::True ? Tri::False : Tri::True;
}

}  // namespace

std::expected<HostFilter, std::string> parse_filter(std::string_view spec) {
    HostFilter f;
    std::size_t terms = 0;
    std::size_t start = 0;
    while (start <= spec.size()) {
        const auto comma = spec.find(',', start);
        std::string term(spec.substr(start, comma == std::string_view::npos ? std::string_view::npos : comma - start));
        const auto a = term.find_first_not_of(" \t");
        const auto b = term.find_last_not_of(" \t");
        term = a == std::string::npos ? std::string() : term.substr(a, b - a + 1);
        if (term.empty()) return std::unexpected("an empty term");
        const bool exclude = term[0] == '-';
        if (exclude) term.erase(0, 1);
        const auto colon = term.find(':');
        const std::string kind = colon == std::string::npos ? term : term.substr(0, colon);
        const std::string value = colon == std::string::npos ? std::string() : term.substr(colon + 1);
        if (kind == "tag") {
            if (value.empty()) return std::unexpected("tag: needs a name");
            (exclude ? f.exclude_tags : f.tags).insert(value);
        } else if (kind == "family") {
            if (!is_hex64(value)) return std::unexpected("family: needs 64 lowercase hex digits");
            (exclude ? f.exclude_families : f.families).insert("family:" + value);
        } else if (kind == "source") {
            if (value.empty()) return std::unexpected("source: needs a path prefix");
            (exclude ? f.exclude_sources : f.sources).insert(value);
        } else {
            return std::unexpected("unknown term '" + term + "' (tag:, family: or source:, optionally with -)");
        }
        ++terms;
        if (comma == std::string_view::npos) break;
        start = comma + 1;
    }
    if (terms == 0) return std::unexpected("a filter needs a term");
    return f;
}

std::string filter_terms(const HostFilter& f) {
    std::vector<std::string> t;
    for (const auto& v : f.tags) t.push_back("tag:" + v);
    for (const auto& v : f.exclude_tags) t.push_back("-tag:" + v);
    for (const auto& v : f.families) t.push_back(v);
    for (const auto& v : f.exclude_families) t.push_back("-" + v);
    for (const auto& v : f.sources) t.push_back("source:" + v);
    for (const auto& v : f.exclude_sources) t.push_back("-source:" + v);
    std::sort(t.begin(), t.end());
    std::string out;
    for (const auto& v : t) out += (out.empty() ? "" : ",") + v;
    return out;
}

std::string filter_digest(const HostFilter& f) { return "filter:" + sha256_hex("aprn/filter/1\n" + filter_terms(f)); }

bool filter_passes(const HostFilter& f, const FilterRow& row) {
    const auto prefixed = [](const std::set<std::string>& prefixes, const std::string& path) {
        return std::any_of(prefixes.begin(), prefixes.end(),
                           [&](const std::string& p) { return path.compare(0, p.size(), p) == 0; });
    };
    if (!f.tags.empty() || !f.exclude_tags.empty()) {
        const auto tags = row.tags();
        const auto has = [&](const std::set<std::string>& set) {
            return std::any_of(tags.begin(), tags.end(), [&](const std::string& t) { return set.count(t) > 0; });
        };
        if (has(f.exclude_tags) || (!f.tags.empty() && !has(f.tags))) return false;
    }
    if (!f.families.empty() || !f.exclude_families.empty()) {
        const std::string fam = row.family();
        if (f.exclude_families.count(fam) || (!f.families.empty() && !f.families.count(fam))) return false;
    }
    if (!f.sources.empty() || !f.exclude_sources.empty()) {
        const std::string path = row.source();
        if ((!path.empty() && prefixed(f.exclude_sources, path)) ||
            (!f.sources.empty() && (path.empty() || !prefixed(f.sources, path))))
            return false;
    }
    return true;
}

std::string family_key(std::string_view family_name) {
    core::FramedDigest d("aprn/family-key/1");
    d.bytes(family_name);
    return "family:" + core::to_hex(d.finish());
}

std::optional<std::string> apply_named_limit(Limits& l, std::string_view n, uint64_t value) {
    // 0 means none, as in the [query] configuration.
    std::optional<std::string> why;
    const auto narrow = [&](uint32_t& field) {
        if (value > UINT32_MAX)
            why = std::string(n) + " = " + std::to_string(value) + " exceeds " + std::to_string(UINT32_MAX);
        else
            field = value == 0 ? UINT32_MAX : static_cast<uint32_t>(value);
    };
    if (n == "max_rows") l.max_rows = value == 0 ? UINT64_MAX : value;
    else if (n == "max_results") l.max_results = value == 0 ? UINT64_MAX : value;
    else if (n == "max_statement_bytes") narrow(l.max_statement_bytes);
    else if (n == "max_tokens") narrow(l.max_tokens);
    else if (n == "max_ast_depth") narrow(l.max_ast_depth);
    else if (n == "max_statements") narrow(l.max_statements);
    else if (n == "homology_max_edges") narrow(l.homology_max_edges);
    else if (n == "homology_max_triangles") narrow(l.homology_max_triangles);
    else why = "unknown limit " + std::string(n);
    return why;
}

int exit_code_for(std::string_view code) noexcept {
    static constexpr std::string_view k3[] = {"IO", "NOT_FOUND"};
    static constexpr std::string_view k4[] = {"UNSUPPORTED", "CAPABILITY", "UNAVAILABLE"};
    static constexpr std::string_view k5[] = {"LIMIT"};
    static constexpr std::string_view k6[] = {"IMMUTABLE_BASELINE", "NAME_IN_USE", "DESTINATION_EXISTS", "STALE",
                                              "STALE_PARENT", "PARENT_MISMATCH", "INCOMPLETE_SET", "OP_CONFLICT",
                                              "NOTHING_TO_UNDO", "NOTHING_TO_REDO", "BRANCH_EXISTS",
                                              "UNKNOWN_BRANCH", "REPLAY_UNAVAILABLE", "RECORD_MISMATCH"};
    static constexpr std::string_view k7[] = {"NUMERICAL"};
    const auto in = [code](const auto& set) { return std::find(std::begin(set), std::end(set), code) != std::end(set); };
    if (in(k3)) return 3;
    if (in(k4)) return 4;
    if (in(k5)) return 5;
    if (in(k6)) return 6;
    if (in(k7)) return 7;
    if (code == "INTERRUPTED") return 130;
    return 2;
}

// ============================================================================
// Session::Impl
// ============================================================================

struct Session::Impl {
    ArenaSession& s;
    SessionOptions opt;
    std::stop_token run_stop;                  ///< This run's token, when the caller gave one
    std::unique_ptr<systems::Experiment> exp;
    std::shared_ptr<const core::Graph> base;   ///< The baseline's graph (node numbering)
    std::string arena_hex;
    std::string corpus_key;
    std::string projection_key;
    uint64_t generation = 0;
    systems::LineageIndex lineage;
    systems::EvidenceFamilies families;
    /// ID-03: pairs of rows whose accepted proposal grants rank (a ranking
    /// feature in rerank=approved), by row pair (low, high); loaded once.
    /// Each pair maps to when its acceptance was last validated.
    std::optional<std::map<std::pair<uint32_t, uint32_t>, std::string>> rank_grants;

    const std::map<std::pair<uint32_t, uint32_t>, std::string>& ranked_pairs() {
        if (rank_grants) return *rank_grants;
        rank_grants.emplace();
        auto store = systems::load_proposals(s);
        if (!store) return *rank_grants;
        const std::string now = opt.clock ? opt.clock() : systems::utc_now();
        for (const auto& g : systems::rank_grants(*store, systems::session_incarnations(s), now)) {
            const auto u = s.node_of(g.a);
            const auto v = s.node_of(g.b);
            if (u && v) rank_grants->emplace(std::pair{std::min(*u, *v), std::max(*u, *v)}, g.validated_at);
        }
        return *rank_grants;
    }
    systems::IncarnationFn inc;
    std::unordered_map<EntityId, uint32_t> node_of;
    std::vector<std::string> node_keys;          ///< Lazily filled
    std::vector<int8_t> node_cited;              ///< -1 unknown, 0 not verified, 1 verified
    std::unordered_map<std::string, uint32_t> key_node;
    bool all_keys = false;
    std::map<std::string, std::string, std::less<>> family_keys;  ///< family name → key
    std::map<std::string, std::shared_ptr<const Stored>, std::less<>> named;
    std::map<std::pair<std::string, std::string>, std::shared_ptr<const Stored>> latest;
    uint64_t operations = 0;
    std::string prefix;

    Impl(ArenaSession& session, SessionOptions o) : s(session), opt(std::move(o)) {
        if (!opt.clock) opt.clock = [] { return systems::utc_now(); };
        exp = std::make_unique<systems::Experiment>(s);
        auto v = exp->view(systems::kBaseBranch, true);
        base = v ? *v : nullptr;
        arena_hex = core::arena_id_hex(s.arena().superblock());
        corpus_key = "corpus:" + hex_of("aprn/corpus/1", {arena_hex.empty() ? s.arena_path() : arena_hex});
        projection_key = "projection:" + systems::projection_digest(s);
        generation = s.arena().superblock().sb_epoch;
        lineage = systems::LineageIndex::load(s.arena_path());
        families = systems::evidence_families(s);
        inc = systems::session_incarnations(s);
        const uint32_t n = base ? base->num_nodes() : 0;
        for (uint32_t i = 0; i < n; ++i) {
            const EntityId e = base->node_entity(i);
            if (e != kInvalidEntity) node_of.emplace(e, i);
        }
        node_keys.assign(n, {});
        node_cited.assign(n, -1);
        prefix = opt.operation_prefix.empty()
                     ? hex_of("aprn/session/1", {arena_hex, opt.clock(), std::to_string(::getpid())}).substr(0, 12)
                     : opt.operation_prefix;
    }

    static std::string hex_of(std::string_view tag, std::initializer_list<std::string_view> parts) {
        core::FramedDigest d(tag);
        for (const auto p : parts) d.bytes(p);
        return core::to_hex(d.finish());
    }

    // ---- Identities --------------------------------------------------------------

    std::string node_key(uint32_t n) {
        if (n >= node_keys.size()) return "row:" + hex_of("aprn/row/1", {arena_hex, "node", std::to_string(n)});
        if (!node_keys[n].empty()) return node_keys[n];
        const EntityId e = base->node_entity(n);
        std::string key;
        if (const auto* p = lineage.find(e)) {
            const auto c = systems::cite(lineage, e, s.get_text(n));
            node_cited[n] = c.status == systems::Citation::Status::Verified ? 1 : 0;
            if (node_cited[n] == 1 && is_hex64(p->passage)) key = "passage:" + p->passage;
        } else {
            node_cited[n] = 0;
        }
        if (key.empty()) {
            const auto i = inc ? inc(e) : std::nullopt;
            key = "row:" + hex_of("aprn/row/1", {arena_hex, std::to_string(e), std::to_string(i.value_or(0))});
        }
        node_keys[n] = key;
        key_node.emplace(key, n);
        return key;
    }

    std::string citation_status(uint32_t n) {
        (void)node_key(n);
        const EntityId e = base->node_entity(n);
        const auto c = systems::cite(lineage, e, s.get_text(n));
        return systems::citation_status_name(c.status);
    }

    std::string edge_key(uint32_t u, uint32_t v, core::EdgeType t, bool symmetric) {
        std::string a = node_key(u), b = node_key(v);
        if (symmetric && b < a) std::swap(a, b);
        return "edge:" + hex_of("aprn/edge/1", {a, b, relation_name(t), symmetric ? "both" : "forward"});
    }

    std::string family_key(const std::string& name) {
        auto it = family_keys.find(name);
        if (it != family_keys.end()) return it->second;
        return family_keys.emplace(name, cql2::family_key(name)).first->second;
    }

    std::optional<std::string> family_of(uint32_t n) {
        const auto f = families.of(base->node_entity(n));
        if (!f) return std::nullopt;
        return family_key(*f);
    }

    /// A node reference: a row number, a passage or row key (with or
    /// without its prefix), or a protected reference E@I.
    std::expected<uint32_t, Failure> resolve(const NodeRef& r) {
        return resolve_text(r.text, r.quoted, r.span);
    }

    std::expected<uint32_t, Failure> resolve_text(const std::string& text, bool quoted, std::optional<Span> span) {
        const uint32_t n = base ? base->num_nodes() : 0;
        if (!quoted) {
            uint64_t row = 0;
            const auto p = std::from_chars(text.data(), text.data() + text.size(), row);
            if (p.ec != std::errc{} || p.ptr != text.data() + text.size() || row >= n)
                return std::unexpected(fail("UNKNOWN_NODE", "row " + text + " is not in this snapshot (rows 0.." +
                                                                std::to_string(n == 0 ? 0 : n - 1) + ")",
                                            span));
            return static_cast<uint32_t>(row);
        }
        if (const auto at = text.find('@'); at != std::string::npos) {
            uint64_t e = 0, i = 0;
            const auto pe = std::from_chars(text.data(), text.data() + at, e);
            const auto pi = std::from_chars(text.data() + at + 1, text.data() + text.size(), i);
            if (pe.ec == std::errc{} && pe.ptr == text.data() + at && pi.ec == std::errc{} &&
                pi.ptr == text.data() + text.size()) {
                const auto it = node_of.find(static_cast<EntityId>(e));
                const auto cur = inc ? inc(static_cast<EntityId>(e)) : std::nullopt;
                if (it == node_of.end() || !cur)
                    return std::unexpected(fail("UNKNOWN_NODE", "no live row " + text, span));
                if (*cur != i)
                    return std::unexpected(fail("STALE", text + " is stale: the row is at incarnation " +
                                                             std::to_string(*cur), span));
                return it->second;
            }
        }
        std::string key = text;
        if (is_hex64(key)) key = "passage:" + key;
        if (!all_keys) {
            for (uint32_t i = 0; i < n; ++i) (void)node_key(i);
            all_keys = true;
        }
        const auto it = key_node.find(key);
        if (it == key_node.end())
            return std::unexpected(fail("UNKNOWN_NODE", "no row of this snapshot has the key " + text, span));
        return it->second;
    }

    // ---- Context and envelopes -------------------------------------------------------

    std::string head_of(const std::string& branch) {
        const auto h = exp->head(branch);
        return h ? *h : exp->baseline_head();
    }

    std::string context_json(const std::string& branch, const std::string& view, const std::string& recipe,
                             const std::string& at) {
        JsonWriter w;
        w.begin_object();
        w.key("corpus"); w.value(corpus_key);
        w.key("snapshot"); w.value("snapshot:" + head_of(branch));
        w.key("projection"); w.value(projection_key);
        w.key("scope"); w.value("scope:" + hex_of("aprn/scope/1", {branch, view}));
        w.key("recipe"); w.value("recipe:" + recipe);
        w.key("at"); w.value(at);
        w.end_object();
        return w.take();
    }

    static std::string envelope(const std::string& op, const std::string& status, const std::string& context,
                                const std::vector<std::string>& warnings, const std::string& result) {
        JsonWriter w;
        w.begin_object();
        w.key("schema"); w.value(kResultSchema);
        w.key("operation_id"); w.value(op);
        w.key("status"); w.value(status);
        w.key("context");
        if (context.empty()) w.null_value();
        else w.raw(context);
        w.key("warnings");
        w.begin_array();
        for (const auto& x : warnings) w.value(x);
        w.end_array();
        w.key("result"); w.raw(result);
        w.end_object();
        return w.take();
    }

    static std::string error_json(const Failure& f) {
        JsonWriter w;
        w.begin_object();
        w.key("kind"); w.value("error");
        w.key("code"); w.value(f.code);
        w.key("stage"); w.value(f.stage);
        w.key("message"); w.value(f.message.empty() ? f.code : f.message);
        w.key("begin");
        if (f.span) w.value(f.span->begin);
        else w.null_value();
        w.key("end");
        if (f.span) w.value(f.span->end);
        else w.null_value();
        w.end_object();
        return w.take();
    }

    static std::string recipe_of(const Checked& c) {
        core::FramedDigest d("aprn/recipe/1");
        d.bytes(normalize(c.statement));
        for (const auto& [name, r] : c.options) {
            d.bytes(name);
            switch (r.type) {
            case OptType::UInt: d.u64(r.uint); break;
            case OptType::Number: d.bytes(util::json_number(r.number)); break;
            case OptType::Bool: d.u64(r.boolean ? 1 : 0); break;
            case OptType::List:
                for (const auto& x : r.list) d.bytes(x);
                break;
            default: d.bytes(r.text); break;
            }
        }
        return core::to_hex(d.finish());
    }

    std::string next_op() { return prefix + "." + std::to_string(++operations); }

    // ---- Execution --------------------------------------------------------------------

    struct Ranked;
    struct Exec {
        explicit Exec(const Checked& checked) : c(checked) {}
        const Checked& c;
        const Operation* o = nullptr;  ///< Query and Explain
        std::string branch;
        std::string operation_id;  ///< Of this statement; also names its branch operation
        std::string view = "current";
        std::shared_ptr<const core::Graph> g;
        std::set<uint32_t> masked;
        std::vector<std::string> warnings;
        std::vector<std::string> trail;
        std::string status = "OK";
        core::OpControl control;
        Stored out;
        std::string result;            ///< The result object
        std::ostringstream text;
        std::vector<Ranked>* capture = nullptr;  ///< Receives the hit rows (COMPARE replays)
        /// HOMOLOGY under COMPARE: the rows to draw from (the shared
        /// domain of both branches) and what the barcode was.
        const std::vector<uint32_t>* domain = nullptr;
        struct Barcode {
            std::array<std::vector<systems::Bar>, 2> bars;  ///< By dimension
            std::string sample;
            std::optional<double> completed_radius;
            bool cutoff_complete = true;
            uint64_t rows = 0;
            std::optional<double> landmark_coverage;
        }* barcode = nullptr;
    };
    /// Rows a HOMOLOGY space can use on a branch view (TDA-01): rows with a
    /// stored vector for `vectors`, every visible row for graph spaces.
    std::vector<uint32_t> homology_eligible(const core::Graph& g, const std::set<uint32_t>& masked,
                                            const std::string& space) const {
        std::vector<uint32_t> out;
        for (uint32_t n = 0; n < g.num_nodes(); ++n)
            if (!masked.count(n) && (space != "vectors" || s.get_node_vector(n)) &&
                (space != "unit_vectors" || unit_norm(n) > 0.0))
                out.push_back(n);
        return out;
    }
    /// The Euclidean norm of row n's stored vector; 0 without one.
    double unit_norm(uint32_t n) const {
        const float* v = s.get_node_vector(n);
        if (!v) return 0.0;
        double sum = 0.0;
        for (uint32_t i = 0; i < s.embed_dim(); ++i) sum += static_cast<double>(v[i]) * v[i];
        return std::isfinite(sum) ? std::sqrt(sum) : 0.0;
    }

    const Resolved* option(const Exec& x, const std::string& name) const {
        const auto it = x.c.options.find(name);
        return it == x.c.options.end() ? nullptr : &it->second;
    }
    uint64_t uint_opt(const Exec& x, const std::string& name, uint64_t def) const {
        const auto* r = option(x, name);
        return r ? r->uint : def;
    }
    std::string text_opt(const Exec& x, const std::string& name, std::string def = {}) const {
        const auto* r = option(x, name);
        return r ? r->text : def;
    }
    bool explicit_opt(const Exec& x, const std::string& name) const {
        const auto* r = option(x, name);
        return r && r->explicit_value;
    }

    void partial(Exec& x, std::string warning) {
        x.status = "PARTIAL";
        x.warnings.push_back(std::move(warning));
    }

    std::expected<void, Failure> pin_view(Exec& x, bool baseline) {
        x.view = baseline ? "baseline" : "current";
        auto v = exp->view(x.branch, baseline);
        if (!v) return std::unexpected(branch_failure(v.error()));
        x.g = *v;
        if (!baseline) {
            auto m = exp->masked(x.branch);
            if (m)
                for (const auto e : *m)
                    if (const auto it = node_of.find(e); it != node_of.end()) x.masked.insert(it->second);
        }
        x.trail.push_back("view: branch " + x.branch + (baseline ? " (its pinned baseline)" : "") + " at head " +
                          head_of(x.branch).substr(0, 16) + ", " + std::to_string(x.g->num_nodes()) + " rows, " +
                          std::to_string(x.masked.size()) + " masked");
        return {};
    }

    /// SEARCH filter=NAME: rows the host-bound filter rejects are left out
    /// of this statement's retrieval in every channel, and counted.
    std::expected<void, Failure> apply_filter(Exec& x) {
        const auto* r = option(x, "filter");
        if (!r) return {};
        const auto it = opt.filters.find(r->text);
        if (it == opt.filters.end())
            return std::unexpected(fail("UNDEFINED_NAME", "no filter named \"" + r->text + "\" is bound to this session",
                                        r->span));
        const HostFilter& f = it->second;
        const auto passes = [&](uint32_t n) {
            const EntityId e = base->node_entity(n);
            return filter_passes(f, FilterRow{
                                        [&] {
                                            const auto t = systems::get_tags(s, e);
                                            return std::vector<std::string>(t.begin(), t.end());
                                        },
                                        [&] { return family_of(n).value_or(""); },
                                        [&] {
                                            const auto c = systems::cite(lineage, e, s.get_text(n));
                                            return c.source ? c.source->label : std::string();
                                        }});
        };
        uint64_t visible = 0, passed = 0;
        std::vector<uint32_t> out;
        for (uint32_t n = 0; n < x.g->num_nodes(); ++n) {
            if (x.masked.count(n)) continue;
            if ((n & 1023u) == 0 && x.control.check() != core::StopReason::None)
                return std::unexpected(stop_failure(x.control.check(), "the filter"));
            ++visible;
            if (passes(n)) ++passed;
            else out.push_back(n);
        }
        x.masked.insert(out.begin(), out.end());
        x.trail.push_back("filter " + r->text + " (" + filter_digest(f) + ", terms " + filter_terms(f) + "): " +
                          std::to_string(passed) + " of the " + std::to_string(visible) + " visible rows pass, " +
                          std::to_string(out.size()) + " filtered out of every channel before retrieval");
        const uint64_t k = uint_opt(x, "k", 10);
        if (passed < k)
            x.warnings.push_back("FILTERED: " + std::to_string(passed) + " row(s) pass filter " + r->text + ", fewer than k=" +
                                 std::to_string(k));
        return {};
    }

    // Declared below.
    std::expected<void, Failure> run_query(Exec& x);
    std::expected<void, Failure> run_branch_op(Exec& x);

    std::expected<void, Failure> exec_search(Exec& x);
    /// One hit row before identities are written: score, its kind and the
    /// dense measurement when the dense channel produced one.
    struct Ranked {
        uint32_t node = 0;
        double score = 0.0;
        std::string score_kind;
        std::optional<double> distance;
        std::vector<std::string> witnesses;  ///< Edge keys (EXPLORE expansion)
        std::string via;                     ///< Text note: how expansion reached it
    };
    std::expected<void, Failure> exec_explore(Exec& x);
    std::expected<void, Failure> exec_packet(Exec& x);
    std::expected<void, Failure> exec_rerank(Exec& x);
    /// RET-02 provisional ceilings.
    static constexpr std::size_t kExploreSeeds = 8;
    static constexpr std::size_t kExplorePerSeedStep = 16;
    std::vector<Ranked> dense_rows(Exec& x, const std::vector<core::SearchResult>& found, std::size_t limit,
                                   std::optional<uint32_t> self, uint64_t* considered);
    std::expected<void, Failure> write_hits(Exec& x, const std::vector<Ranked>& rows, uint64_t candidate_count);
    const systems::LexicalIndex& lexical_index();
    std::optional<systems::LexicalIndex> lexical;  ///< Built on the first lexical or hybrid search
    /// Candidates each fusion channel contributes (at least k).
    static constexpr std::size_t kFusionWindow = 100;
    std::expected<void, Failure> exec_nearest(Exec& x);
    /// The edge key of an approved relation between two rows (either
    /// direction), if any: observed, or a prediction applied on the branch.
    /// An approved relation: its edge key, and for an accepted rank grant
    /// the time it was last validated.
    struct ApprovedArc {
        std::string key;
        std::optional<std::string> validated_at;
    };
    std::optional<ApprovedArc> approved_arc(const core::Graph& g, uint32_t a, uint32_t b);
    /// Spec Part 10 decay for rerank=approved: 1 for an observed or applied
    /// relation, 2^(-age/half_life) for a rank grant when half_life is set.
    struct Decay {
        std::optional<double> half_life, now_days;
        uint64_t decayed = 0, undated = 0;
        double least = 1.0;
    };
    std::expected<Decay, Failure> decay_of(Exec& x);
    double arc_weight(Decay& d, const ApprovedArc& arc);
    void note_decay(Exec& x, const Decay& d) {
        if (!d.half_life) return;
        x.trail.push_back("decay: half-life " + util::json_number(*d.half_life) + " days; " +
                          std::to_string(d.decayed) + " rank grant(s) weighed, the least at " +
                          util::json_number(d.least) + "; observed and applied relations weigh 1");
        if (d.undated > 0)
            x.warnings.push_back("UNDATED_GRANT: " + std::to_string(d.undated) +
                                 " rank grant(s) carry no readable acceptance time and weigh 1");
    }
    std::expected<void, Failure> exec_pathfind(Exec& x);
    std::expected<void, Failure> exec_link(Exec& x);
    /// While a PATHFIND walks an oriented view: the stored graph, so route
    /// edges name the relations that exist; and the direction reported.
    const core::Graph* route_original_ = nullptr;
    std::string route_direction_ = "out";
    std::expected<void, Failure> exec_predict(Exec& x);
    std::expected<void, Failure> exec_homology(Exec& x);
    std::expected<void, Failure> exec_community(Exec& x);
    std::expected<void, Failure> exec_mapper(Exec& x);
    std::expected<void, Failure> exec_consistency(Exec& x);
    std::expected<void, Failure> exec_stats(Exec& x);
    std::expected<void, Failure> exec_help(Exec& x);
    std::expected<void, Failure> exec_select(Exec& x);

    std::expected<void, Failure> hits(Exec& x, const std::vector<core::SearchResult>& found, std::size_t k,
                                      std::optional<uint32_t> self);
    void write_hit_citations(JsonWriter& w, uint32_t n);
    std::expected<void, Failure> exec_fragility(Exec& x, const core::Graph& g, uint32_t a, uint32_t b);
    void write_route(JsonWriter& w, const core::Graph& g, const std::vector<uint32_t>& nodes, double cost,
                     bool with_kind, const std::string& mode, std::optional<bool> converged);

    std::shared_ptr<const Stored> latest_of(const std::string& branch, const std::string& kind) const {
        const auto it = latest.find({branch, kind});
        return it == latest.end() ? nullptr : it->second;
    }

    Outcome execute(const Checked& c, std::size_t index);
};

// ============================================================================
// Reads
// ============================================================================

void Session::Impl::write_hit_citations(JsonWriter& w, uint32_t n) {
    w.begin_array();
    const EntityId e = base->node_entity(n);
    const auto c = systems::cite(lineage, e, s.get_text(n));
    if (c.status == systems::Citation::Status::Verified && c.passage && c.source && is_hex64(c.source->sha256) &&
        is_hex64(c.source->revision) && c.passage->begin < c.passage->end) {
        w.begin_object();
        w.key("source"); w.value("source:" + c.source->sha256);
        w.key("revision"); w.value("revision:" + c.source->revision);
        w.key("stream"); w.value(c.source->format.empty() ? std::string("plain") : c.source->format);
        w.key("begin"); w.value(c.passage->begin);
        w.key("end"); w.value(c.passage->end);
        w.end_object();
    }
    w.end_array();
}

namespace {
// aprn_candidates_total by stage and disposition (zero counts are not recorded).
void count_candidates(const char* stage, std::initializer_list<std::pair<const char*, uint64_t>> counts) {
    for (const auto& [disposition, n] : counts)
        if (n > 0)
            (void)core::metric_count("aprn_candidates_total", {{"stage", stage}, {"disposition", disposition}}, n);
}
}  // namespace

std::vector<Session::Impl::Ranked> Session::Impl::dense_rows(Exec& x, const std::vector<core::SearchResult>& found,
                                                              std::size_t limit, std::optional<uint32_t> self,
                                                              uint64_t* considered) {
    const auto metric = s.hnsw().metric();
    std::vector<Ranked> rows;
    std::set<uint32_t> seen;
    uint64_t seen_rows = 0;
    // Operational signal aprn_candidates_total, stage "dense": where the
    // index's candidates went.
    uint64_t gone = 0, masked = 0, repeated = 0, over = 0;
    core::TraceSpan filter_span(core::TraceStage::Filtering);
    for (const auto& r : found) {
        const auto it = node_of.find(r.entity_id);
        if (it == node_of.end()) {
            ++gone;
            continue;
        }
        const uint32_t n = it->second;
        if (self && n == *self) continue;
        ++seen_rows;
        if (x.masked.count(n)) {
            ++masked;
            continue;
        }
        if (!seen.insert(n).second) {
            ++repeated;
            continue;
        }
        if (rows.size() == limit) {
            ++over;
            continue;
        }
        const double d = r.distance;
        Ranked row;
        row.node = n;
        row.distance = d;
        row.score = -d;
        row.score_kind = "negated_distance";
        if (metric == core::simd::Metric::Cosine) {
            row.score = 1.0 - d;
            row.score_kind = "cosine_similarity";
        } else if (metric == core::simd::Metric::IP) {
            row.score = -d;
            row.score_kind = "inner_product";
        }
        rows.push_back(std::move(row));
    }
    count_candidates("dense", {{"retrieved", found.size()}, {"deleted", gone}, {"masked", masked},
                               {"duplicate", repeated}, {"over_limit", over}, {"kept", rows.size()}});
    filter_span.count("retrieved", found.size());
    filter_span.count("masked", masked);
    filter_span.count("kept", rows.size());
    if (considered) *considered = seen_rows;
    return rows;
}

std::expected<void, Failure> Session::Impl::write_hits(Exec& x, const std::vector<Ranked>& channel_rows,
                                                       uint64_t candidate_count) {
    core::TraceSpan formatting(core::TraceStage::Formatting);
    formatting.count("rows", channel_rows.size());
    // aprn_candidates_total, stage "result": returned, and cut by k.
    count_candidates("result", {{"returned", channel_rows.size()},
                                {"cut", candidate_count > channel_rows.size() ? candidate_count - channel_rows.size() : 0}});
    // SEARCH rerank=approved (RET-02 arm D): the same rows, reordered by
    // fusing the channel order with the order of their approved relations
    // to one another (an observed relation, or a prediction applied on this
    // branch; never one left unapplied). A row with none keeps only its
    // channel rank; each relation found is a witness.
    std::vector<Ranked> reordered;
    const bool rerank = x.o && x.o->op == Op::Search && text_opt(x, "rerank", "none") == "approved";
    if (rerank) {
        const core::Graph& g = *x.g;
        const auto tie_less = [this](uint32_t a, uint32_t b) { return node_key(a) < node_key(b); };
        std::vector<Ranked> rows = channel_rows;
        auto decay = decay_of(x);
        if (!decay) return std::unexpected(decay.error());
        std::vector<double> support(rows.size(), 0.0);
        uint64_t relations = 0;
        for (std::size_t i = 0; i < rows.size(); ++i)
            for (std::size_t j = i + 1; j < rows.size(); ++j)
                if (const auto arc = approved_arc(g, rows[i].node, rows[j].node)) {
                    const double wgt = arc_weight(*decay, *arc);
                    support[i] += wgt;
                    support[j] += wgt;
                    rows[i].witnesses.push_back(arc->key);
                    rows[j].witnesses.push_back(arc->key);
                    ++relations;
                }
        systems::FusionChannel channel{"channels", 1.0, {}}, links{"approved_links", 1.0, {}};
        std::vector<std::size_t> by_links;
        for (std::size_t i = 0; i < rows.size(); ++i) {
            channel.ranked.push_back(rows[i].node);
            if (support[i] > 0.0) by_links.push_back(i);
        }
        std::stable_sort(by_links.begin(), by_links.end(),
                         [&](std::size_t a, std::size_t b) { return support[a] > support[b]; });
        for (const auto i : by_links) links.ranked.push_back(rows[i].node);
        std::unordered_map<uint32_t, std::size_t> at;
        for (std::size_t i = 0; i < rows.size(); ++i) at.emplace(rows[i].node, i);
        for (const auto& h : systems::reciprocal_rank_fusion({channel, links}, tie_less)) {
            Ranked r = std::move(rows[at.at(h.doc)]);
            r.score = h.score;
            r.score_kind = "approved_rerank(" + r.score_kind + ")";
            reordered.push_back(std::move(r));
        }
        x.trail.push_back("reranked the same " + std::to_string(rows.size()) +
                          " rows by fusing the channel order with their approved relations to one another (F = sum "
                          "1/(60 + rank) over the two orders): " + std::to_string(relations) + " relations, " +
                          std::to_string(by_links.size()) +
                          " rows with one; predictions not applied on this branch count for nothing");
        note_decay(x, *decay);
    }
    const std::vector<Ranked>& rows = rerank ? reordered : channel_rows;
    if (x.capture) *x.capture = rows;
    const auto metric = s.hnsw().metric();
    JsonWriter w;
    w.begin_object();
    w.key("kind"); w.value("hits");
    w.key("rows");
    w.begin_array();
    uint32_t rank = 0;
    for (const auto& row : rows) {
        ++rank;
        const uint32_t n = row.node;
        w.begin_object();
        w.key("passage_id"); w.value(node_key(n));
        w.key("rank"); w.value(rank);
        w.key("distance");
        if (row.distance) w.value(*row.distance);
        else w.null_value();
        w.key("metric");
        if (row.distance) w.value(metric_name(metric));
        else w.null_value();
        w.key("score"); w.value(row.score);
        w.key("score_kind"); w.value(row.score_kind);
        w.key("citations"); write_hit_citations(w, n);
        w.key("witnesses");
        w.begin_array();
        for (const auto& k : row.witnesses) w.value(k);
        w.end_array();
        w.end_object();
        std::string snippet = s.get_text(n);
        if (snippet.size() > 80) snippet = snippet.substr(0, 77) + "...";
        x.text << "  " << rank << ". row " << n << "  " << node_key(n).substr(0, 24) << "  ";
        if (row.score_kind == "bm25" || row.score_kind == "rrf") x.text << row.score_kind << "=" << util::json_number(row.score);
        else x.text << "d=" << util::json_number(*row.distance);
        x.text << "  " << snippet << (row.via.empty() ? "" : "  (" + row.via + ")") << "\n";
    }
    w.end_array();
    w.key("candidate_count"); w.value(std::max<uint64_t>(candidate_count, rank));
    w.end_object();
    x.result = w.take();
    x.out.variant = "hits";
    if (x.masked.size() > 0) x.trail.push_back("masked rows of the branch are left out of the ranking");
    // The fixture badge: rankings over a deterministic test encoder's
    // vectors. A purely lexical ranking uses no vector.
    const auto& ctx = s.executor_context();
    if (!ctx.fixture_encoder.empty() && std::any_of(rows.begin(), rows.end(), [](const Ranked& r) {
            return r.score_kind != "bm25";
        })) {
        x.warnings.push_back(fixture_warning(ctx.fixture_encoder));
    }
    return {};
}

std::expected<void, Failure> Session::Impl::hits(Exec& x, const std::vector<core::SearchResult>& found,
                                                 std::size_t k, std::optional<uint32_t> self) {
    uint64_t considered = 0;
    const auto rows = dense_rows(x, found, k, self, &considered);
    return write_hits(x, rows, considered);
}

const systems::LexicalIndex& Session::Impl::lexical_index() {
    if (!lexical) {
        const uint32_t n = base ? base->num_nodes() : 0;
        lexical = systems::LexicalIndex::build(n, [this](uint32_t i) { return std::string(s.get_text(i)); });
    }
    return *lexical;
}

std::expected<void, Failure> Session::Impl::exec_search(Exec& x) {
    if (auto r = pin_view(x, false); !r) return r;
    if (auto r = apply_filter(x); !r) return r;
    auto& ctx = s.executor_context();
    const uint64_t k = uint_opt(x, "k", 10);
    const std::string mode = text_opt(x, "mode", "dense");
    const bool wants_dense = mode != "lexical";
    std::string dense_unavailable;
    std::vector<float> q;
    if (wants_dense) {
        if (!ctx.embed_text || ctx.embed_dim == 0) {
            dense_unavailable = ctx.embed_unavailable.empty()
                                    ? std::string("no query encoder is configured (pass --embed-cmd)")
                                    : "encoder_unavailable: " + ctx.embed_unavailable;
        } else {
            q.assign(ctx.embed_dim, 0.0f);
            if (!ctx.embed_text(x.o->text, q)) dense_unavailable = "the encoder failed on the query text";
        }
        // Dense and exact need the dense channel; hybrid degrades to the
        // lexical channel alone (spec: a failed channel is DEGRADED).
        if (!dense_unavailable.empty() && mode != "hybrid")
            return std::unexpected(fail("UNAVAILABLE", dense_unavailable, x.o->text_span));
    }
    if (mode == "dense" || mode == "exact") {
        const std::size_t fetch = static_cast<std::size_t>(k) + x.masked.size();
        std::vector<core::SearchResult> found;
        core::TraceSpan search_span(core::TraceStage::IndexSearch);
        if (mode == "exact") {
            found = s.hnsw().exact_search(q.data(), fetch);
            x.trail.push_back("exact scan of every stored vector (" + std::string(metric_name(s.hnsw().metric())) + ")");
        } else {
            const std::size_t ef = explicit_opt(x, "ef") ? static_cast<std::size_t>(uint_opt(x, "ef", 0)) : 0;
            found = s.hnsw().search(q.data(), fetch, ef);
            x.trail.push_back("dense index search, beam " + std::to_string(ef ? ef : s.hnsw().ef_search()));
        }
        search_span.count("candidates", found.size());
        search_span.end();
        return hits(x, found, static_cast<std::size_t>(k), std::nullopt);
    }

    // The lexical channel: BM25 over the passages this branch can see.
    const auto eligible = [&x](uint32_t n) { return x.masked.count(n) == 0; };
    systems::LexicalStats st;
    core::TraceSpan lexical_span(core::TraceStage::IndexSearch);
    const auto lex = lexical_index().search(x.o->text, eligible, &st);
    lexical_span.count("candidates", lex.size());
    lexical_span.end();
    count_candidates("lexical", {{"retrieved", lex.size()}});
    x.trail.push_back("lexical channel: analyzer " + std::string(systems::kLexicalAnalyzer) + ", BM25 k1=" +
                      util::json_number(systems::kBm25K1) + " b=" + util::json_number(systems::kBm25B) +
                      ", one prose field, statistics over the " + std::to_string(st.visible) +
                      " passages this branch can see (average length " + util::json_number(st.average_length) +
                      " terms), " + std::to_string(st.query_terms) + " distinct query terms, " +
                      std::to_string(st.matched) + " passages matched");
    // Ties at equal score: durable passage-key order.
    const auto tie_less = [this](uint32_t a, uint32_t b) { return node_key(a) < node_key(b); };

    if (mode == "lexical") {
        std::vector<systems::LexicalHit> ordered = lex;
        std::stable_sort(ordered.begin(), ordered.end(), [&](const systems::LexicalHit& a, const systems::LexicalHit& b) {
            return a.score != b.score ? a.score > b.score : tie_less(a.doc, b.doc);
        });
        std::vector<Ranked> rows;
        for (const auto& h : ordered) {
            if (rows.size() == k) break;
            rows.push_back({h.doc, h.score, "bm25", std::nullopt, {}, {}});
        }
        return write_hits(x, rows, lex.size());
    }

    // Hybrid: weighted reciprocal rank fusion over a window per channel.
    const std::size_t window = std::max<std::size_t>(static_cast<std::size_t>(k), kFusionWindow);
    std::vector<systems::FusionChannel> channels;
    std::vector<Ranked> dense;
    if (dense_unavailable.empty()) {
        const std::size_t ef = explicit_opt(x, "ef") ? static_cast<std::size_t>(uint_opt(x, "ef", 0)) : 0;
        core::TraceSpan dense_span(core::TraceStage::IndexSearch);
        const auto found = s.hnsw().search(q.data(), window + x.masked.size(), std::max(ef, window));
        dense_span.count("candidates", found.size());
        dense_span.end();
        dense = dense_rows(x, found, window, std::nullopt, nullptr);
        systems::FusionChannel c{"dense", 1.0, {}};
        for (const auto& r : dense) c.ranked.push_back(r.node);
        channels.push_back(std::move(c));
        x.trail.push_back("dense channel: index search, beam " + std::to_string(std::max(ef, window)) + ", " +
                          std::to_string(dense.size()) + " candidates");
    } else {
        x.status = "DEGRADED";
        x.warnings.push_back("DEGRADED: the dense channel is unavailable (" + dense_unavailable +
                             "); ranked by the lexical channel alone");
    }
    {
        systems::FusionChannel c{"lexical", 1.0, {}};
        std::vector<systems::LexicalHit> ordered = lex;
        std::stable_sort(ordered.begin(), ordered.end(), [&](const systems::LexicalHit& a, const systems::LexicalHit& b) {
            return a.score != b.score ? a.score > b.score : tie_less(a.doc, b.doc);
        });
        for (std::size_t i = 0; i < ordered.size() && i < window; ++i) c.ranked.push_back(ordered[i].doc);
        channels.push_back(std::move(c));
    }
    core::TraceSpan fusion_span(core::TraceStage::Fusion);
    const auto fused = systems::reciprocal_rank_fusion(channels, tie_less);
    fusion_span.count("channels", channels.size());
    fusion_span.count("candidates", fused.size());
    fusion_span.end();
    std::string recipe = "fusion: weighted reciprocal rank fusion, F = sum w/(60 + rank), channels";
    for (const auto& c : channels) recipe += " " + c.name + " (weight " + util::json_number(c.weight) + ")";
    x.trail.push_back(recipe + ", at most " + std::to_string(window) + " candidates per channel");
    std::unordered_map<uint32_t, double> dense_distance;
    for (const auto& r : dense) dense_distance.emplace(r.node, *r.distance);
    std::unordered_map<uint32_t, double> bm25;
    for (const auto& h : lex) bm25.emplace(h.doc, h.score);
    std::vector<Ranked> rows;
    for (const auto& h : fused) {
        if (rows.size() == k) break;
        Ranked row{h.doc, h.score, "rrf", std::nullopt, {}, {}};
        if (const auto it = dense_distance.find(h.doc); it != dense_distance.end()) row.distance = it->second;
        rows.push_back(row);
        std::string line = "row " + std::to_string(h.doc) + ": fused " + util::json_number(h.score);
        for (std::size_t c = 0; c < channels.size(); ++c) {
            line += "; " + channels[c].name + " ";
            if (!h.ranks[c]) {
                line += "absent";
                continue;
            }
            line += "rank " + std::to_string(*h.ranks[c]) + " (+" +
                    util::json_number(channels[c].weight / (systems::kRrfConstant + *h.ranks[c])) + ", ";
            if (channels[c].name == "dense") line += "distance " + util::json_number(dense_distance.at(h.doc)) + ")";
            else line += "bm25 " + util::json_number(bm25.at(h.doc)) + ")";
        }
        x.trail.push_back(line);
    }
    return write_hits(x, rows, fused.size());
}

std::expected<void, Failure> Session::Impl::exec_explore(Exec& x) {
    // RET-02: retrieve seeds, widen the union through the branch graph's
    // visible links within fixed ceilings, then rank every candidate by its
    // direct relevance to the query. A passage only the expansion found
    // carries the edges that reached it as witnesses.
    if (auto r = pin_view(x, false); !r) return r;
    auto& ctx = s.executor_context();
    const uint64_t k = uint_opt(x, "k", 10);
    const uint64_t hops = uint_opt(x, "hops", 2);
    const uint64_t additions = uint_opt(x, "additions", 128);
    const std::string mode = text_opt(x, "mode", "hybrid");
    const core::Graph& g = *x.g;

    std::string dense_unavailable;
    std::vector<float> q;
    if (mode != "lexical") {
        if (!ctx.embed_text || ctx.embed_dim == 0) {
            dense_unavailable = ctx.embed_unavailable.empty()
                                    ? std::string("no query encoder is configured (pass --embed-cmd)")
                                    : "encoder_unavailable: " + ctx.embed_unavailable;
        } else {
            q.assign(ctx.embed_dim, 0.0f);
            if (!ctx.embed_text(x.o->text, q)) dense_unavailable = "the encoder failed on the query text";
        }
        if (!dense_unavailable.empty() && mode == "dense")
            return std::unexpected(fail("UNAVAILABLE", dense_unavailable, x.o->text_span));
        if (!dense_unavailable.empty()) {
            x.status = "DEGRADED";
            x.warnings.push_back("DEGRADED: the dense channel is unavailable (" + dense_unavailable +
                                 "); seeds and ranking use the lexical channel alone");
        }
    }
    const bool dense_on = mode != "lexical" && dense_unavailable.empty();
    const bool lexical_on = mode != "dense";
    const auto tie_less = [this](uint32_t a, uint32_t b) { return node_key(a) < node_key(b); };
    const auto eligible = [&x, &g](uint32_t n) { return n < g.num_nodes() && x.masked.count(n) == 0; };

    // Direct relevance of any passage, per channel.
    const auto metric = s.hnsw().metric();
    const auto direct_distance = [&](uint32_t n) -> std::optional<double> {
        const float* v = s.get_node_vector(n);
        if (!v) return std::nullopt;
        return static_cast<double>(core::simd::distance(q.data(), v, q.size(), metric));
    };
    std::unordered_map<uint32_t, double> bm25;
    if (lexical_on) {
        systems::LexicalStats st;
        for (const auto& h : lexical_index().search(x.o->text, eligible, &st)) bm25.emplace(h.doc, h.score);
        x.trail.push_back("lexical channel: analyzer " + std::string(systems::kLexicalAnalyzer) + ", BM25 k1=" +
                          util::json_number(systems::kBm25K1) + " b=" + util::json_number(systems::kBm25B) +
                          ", statistics over the " + std::to_string(st.visible) + " passages this branch can see, " +
                          std::to_string(st.matched) + " matched");
    }

    // 1. Seeds: the mode's own top passages.
    std::vector<uint32_t> seeds;
    {
        std::vector<std::pair<uint32_t, double>> pool;  // node, sort key (lower first)
        if (dense_on) {
            const auto found = s.hnsw().search(q.data(), kExploreSeeds + x.masked.size(), std::max<std::size_t>(64, kExploreSeeds));
            for (const auto& r : dense_rows(x, found, kExploreSeeds, std::nullopt, nullptr)) {
                if (mode == "dense") pool.emplace_back(r.node, *r.distance);
                else pool.emplace_back(r.node, 0.0);
            }
        }
        if (mode == "dense") {
            for (const auto& [n, key] : pool) seeds.push_back(n);
        } else {
            std::vector<systems::FusionChannel> ch;
            if (dense_on) {
                systems::FusionChannel c{"dense", 1.0, {}};
                for (const auto& [n, key] : pool) c.ranked.push_back(n);
                ch.push_back(std::move(c));
            }
            systems::FusionChannel lc{"lexical", 1.0, {}};
            std::vector<std::pair<uint32_t, double>> lex(bm25.begin(), bm25.end());
            std::sort(lex.begin(), lex.end(), [&](const auto& a, const auto& b) {
                return a.second != b.second ? a.second > b.second : tie_less(a.first, b.first);
            });
            for (std::size_t i = 0; i < lex.size() && i < kExploreSeeds; ++i) lc.ranked.push_back(lex[i].first);
            if (mode == "hybrid") ch.push_back(std::move(lc));
            else ch = {std::move(lc)};
            for (const auto& h : systems::reciprocal_rank_fusion(ch, tie_less)) {
                if (seeds.size() == kExploreSeeds) break;
                seeds.push_back(h.doc);
            }
        }
    }
    x.trail.push_back("seeds: " + std::to_string(seeds.size()) + " passages from " + mode + " retrieval (at most " +
                      std::to_string(kExploreSeeds) + ")");

    // 2. Expansion: breadth-first from every seed, strongest visible links
    //    first, at most 16 eligible neighbours per seed per step, at most
    //    `additions` new passages in all.
    const auto ex = systems::expand_links(g, seeds, hops, kExplorePerSeedStep, additions, eligible, tie_less,
                                          [&x] { return x.control.check() != core::StopReason::None; });
    if (ex.stopped) return std::unexpected(stop_failure(x.control.check(), "EXPLORE"));
    std::set<uint32_t> in_union(seeds.begin(), seeds.end());
    in_union.insert(ex.added.begin(), ex.added.end());
    const auto& origin = ex.origin;
    const uint64_t visited = ex.visited;
    const bool capped = ex.capped;
    const std::size_t added = in_union.size() - seeds.size();
    x.trail.push_back("expansion: " + std::to_string(hops) + " hops over the branch graph's visible links, at most " +
                      std::to_string(kExplorePerSeedStep) + " eligible neighbours per seed per step, " +
                      std::to_string(visited) + " links followed, " + std::to_string(added) + " passages added (at most " +
                      std::to_string(additions) + ")" + (capped ? ", stopped at the cap" : ""));

    // 3. The candidate set is the seeds and the expansion; every member is
    //    ranked by its direct relevance to the query.
    const std::set<uint32_t>& candidates = in_union;
    std::unordered_map<uint32_t, double> distance;
    std::vector<uint32_t> dense_rank, lexical_rank;
    if (dense_on) {
        for (const uint32_t n : candidates)
            if (const auto d = direct_distance(n)) distance.emplace(n, *d);
        for (const auto& [n, d] : distance) dense_rank.push_back(n);
        std::sort(dense_rank.begin(), dense_rank.end(), [&](uint32_t a, uint32_t b) {
            return distance.at(a) != distance.at(b) ? distance.at(a) < distance.at(b) : tie_less(a, b);
        });
    }
    if (lexical_on) {
        for (const uint32_t n : candidates)
            if (bm25.count(n)) lexical_rank.push_back(n);
        std::sort(lexical_rank.begin(), lexical_rank.end(), [&](uint32_t a, uint32_t b) {
            return bm25.at(a) != bm25.at(b) ? bm25.at(a) > bm25.at(b) : tie_less(a, b);
        });
    }
    std::size_t irrelevant = 0;
    for (const auto& [n, o] : origin) {
        const bool direct = (dense_on && distance.count(n)) || (lexical_on && bm25.count(n));
        if (!direct) ++irrelevant;
    }
    x.trail.push_back("candidates: " + std::to_string(candidates.size()) + " (" + std::to_string(seeds.size()) +
                      " seeds, " + std::to_string(added) + " from expansion), each checked directly against the query" +
                      (irrelevant ? "; " + std::to_string(irrelevant) +
                                        " expansion passages have no direct relevance in the active channels and are dropped"
                                  : std::string()));

    const auto witness = [&](uint32_t n) {
        const auto path = ex.path_to(n);
        std::vector<std::string> keys;
        for (const auto& st : systems::route_steps(g, path)) keys.push_back(edge_key(st.source, st.target, st.type, st.symmetric));
        return std::make_pair(keys, path);
    };
    std::vector<Ranked> rows;
    const auto add_row = [&](uint32_t n, double score, std::string kind) {
        Ranked row{n, score, std::move(kind), std::nullopt, {}, {}};
        if (const auto it = distance.find(n); it != distance.end()) row.distance = it->second;
        if (origin.count(n)) {
            auto [keys, path] = witness(n);
            row.witnesses = std::move(keys);
            row.via = "via row " + std::to_string(path.front()) + ", " + std::to_string(path.size() - 1) + " hop" +
                      (path.size() == 2 ? "" : "s");
        }
        rows.push_back(std::move(row));
    };
    std::size_t ranked_count = 0;
    if (mode == "dense") {
        ranked_count = dense_rank.size();
        for (const uint32_t n : dense_rank) {
            if (rows.size() == k) break;
            const double d = distance.at(n);
            double score = -d;
            std::string kind = "negated_distance";
            if (metric == core::simd::Metric::Cosine) { score = 1.0 - d; kind = "cosine_similarity"; }
            else if (metric == core::simd::Metric::IP) { kind = "inner_product"; }
            add_row(n, score, kind);
        }
    } else if (mode == "lexical") {
        ranked_count = lexical_rank.size();
        for (const uint32_t n : lexical_rank) {
            if (rows.size() == k) break;
            add_row(n, bm25.at(n), "bm25");
        }
    } else {
        std::vector<systems::FusionChannel> ch;
        if (dense_on) ch.push_back({"dense", 1.0, dense_rank});
        ch.push_back({"lexical", 1.0, lexical_rank});
        const auto fused = systems::reciprocal_rank_fusion(ch, tie_less);
        ranked_count = fused.size();
        for (const auto& h : fused) {
            if (rows.size() == k) break;
            add_row(h.doc, h.score, "rrf");
        }
        x.trail.push_back("fusion: weighted reciprocal rank fusion of the direct rankings, F = sum w/(60 + rank)");
    }
    return write_hits(x, rows, ranked_count);
}

std::expected<void, Failure> Session::Impl::exec_packet(Exec& x) {
    // Spec Part 18 "Evidence packet" (S4, T11): passages for one question
    // under a hard token cap, chosen by recipe aprn.pack/1 (systems/Packet).
    if (auto r = pin_view(x, false); !r) return r;
    auto& ctx = s.executor_context();
    const uint64_t budget = uint_opt(x, "budget", 0);
    const uint64_t reserve = uint_opt(x, "reserve", 0);
    const uint64_t evidence = budget - reserve;
    const uint32_t depth = static_cast<uint32_t>(uint_opt(x, "depth", 5));
    const std::string mode = text_opt(x, "mode", "hybrid");
    const auto tok = text_opt(x, "tokenizer", "estimate") == "bytes" ? systems::PacketTokenizer::Bytes
                                                                      : systems::PacketTokenizer::Estimate;
    const bool check_sources = text_opt(x, "sources", "check") == "check";
    const std::string& question = x.o->text;
    const auto trim = [](std::string t) {
        const auto a = t.find_first_not_of(" \t\r\n");
        const auto b = t.find_last_not_of(" \t\r\n");
        return a == std::string::npos ? std::string() : t.substr(a, b - a + 1);
    };
    std::vector<std::string> facets;
    const bool explicit_facets = option(x, "facets") != nullptr;
    if (explicit_facets) {
        std::stringstream in(text_opt(x, "facets"));
        for (std::string piece; std::getline(in, piece, '|');) facets.push_back(trim(piece));
    } else {
        facets.push_back(question);
    }
    const std::optional<std::string> against =
        option(x, "against") ? std::optional<std::string>(text_opt(x, "against")) : std::nullopt;
    const std::optional<std::string> task =
        option(x, "task") ? std::optional<std::string>(text_opt(x, "task")) : std::nullopt;

    // The channels, as SEARCH and EXPLORE have them.
    std::string dense_unavailable;
    if (mode != "lexical" && (!ctx.embed_text || ctx.embed_dim == 0))
        dense_unavailable = ctx.embed_unavailable.empty() ? std::string("no query encoder is configured (pass --embed-cmd)")
                                                          : "encoder_unavailable: " + ctx.embed_unavailable;
    if (!dense_unavailable.empty() && mode == "dense")
        return std::unexpected(fail("UNAVAILABLE", dense_unavailable, x.o->text_span));
    const auto tie_less = [this](uint32_t a, uint32_t b) { return node_key(a) < node_key(b); };
    // candidates=: a fixed pool (an earlier result's rows, a host's list).
    // Only its members are ranked; a masked one is dropped, never packed.
    std::optional<std::set<uint32_t>> pool;
    if (option(x, "candidates")) {
        pool.emplace();
        uint64_t dropped = 0;
        std::stringstream in(text_opt(x, "candidates"));
        for (std::string piece; std::getline(in, piece, ',');) {
            const std::string key = trim(piece);
            auto n = resolve_text(key, true, option(x, "candidates")->span);
            if (!n) return std::unexpected(n.error());
            if (*n >= x.g->num_nodes() || x.masked.count(*n)) ++dropped;
            else pool->insert(*n);
        }
        x.trail.push_back("candidate pool: " + std::to_string(pool->size()) + " fixed passages" +
                          (dropped ? ", " + std::to_string(dropped) + " not visible on this branch dropped" : std::string()));
    }
    const auto eligible = [&x, &pool](uint32_t n) {
        return n < x.g->num_nodes() && x.masked.count(n) == 0 && (!pool || pool->count(n) > 0);
    };
    const std::size_t window = std::max<std::size_t>({depth, 20, pool ? pool->size() : 0});
    bool degraded = false;
    // One ranking: the mode's top `window` passages for a text.
    const auto rank = [&](const std::string& text) -> std::vector<uint32_t> {
        std::vector<uint32_t> dense, lexical;
        bool dense_on = mode != "lexical" && dense_unavailable.empty();
        if (dense_on) {
            std::vector<float> q(ctx.embed_dim, 0.0f);
            const bool encoded = ctx.embed_text(text, q);
            if (encoded && pool) {
                // A fixed pool is scored member by member: none is lost past a global window.
                std::vector<std::pair<double, uint32_t>> scored;
                for (const uint32_t n : *pool)
                    if (const float* v = s.get_node_vector(n))
                        scored.emplace_back(
                            static_cast<double>(core::simd::distance(q.data(), v, q.size(), s.hnsw().metric())), n);
                std::sort(scored.begin(), scored.end(), [&](const auto& a, const auto& b) {
                    return a.first != b.first ? a.first < b.first : tie_less(a.second, b.second);
                });
                for (std::size_t i = 0; i < scored.size() && i < window; ++i) dense.push_back(scored[i].second);
            } else if (encoded) {
                const auto found = s.hnsw().search(q.data(), window + x.masked.size(), std::max<std::size_t>(64, window));
                for (const auto& r : dense_rows(x, found, window, std::nullopt, nullptr)) dense.push_back(r.node);
            } else {
                dense_on = false;
                degraded = true;
            }
        }
        if (mode == "dense") return dense;
        std::vector<systems::LexicalHit> lex = lexical_index().search(text, eligible, nullptr);
        std::stable_sort(lex.begin(), lex.end(), [&](const systems::LexicalHit& a, const systems::LexicalHit& b) {
            return a.score != b.score ? a.score > b.score : tie_less(a.doc, b.doc);
        });
        for (std::size_t i = 0; i < lex.size() && i < window; ++i) lexical.push_back(lex[i].doc);
        if (mode == "lexical") return lexical;
        std::vector<systems::FusionChannel> ch;
        if (dense_on) ch.push_back({"dense", 1.0, dense});
        ch.push_back({"lexical", 1.0, lexical});
        std::vector<uint32_t> out;
        for (const auto& h : systems::reciprocal_rank_fusion(ch, tie_less)) {
            if (out.size() == window) break;
            out.push_back(h.doc);
        }
        return out;
    };
    if (!dense_unavailable.empty() && mode == "hybrid") degraded = true;

    // Rankings: the question (when facets are separate), each facet, the claim.
    std::map<uint32_t, systems::PacketCandidate> by_node;
    std::map<uint32_t, uint32_t> best_rank;
    const auto note = [&](uint32_t n, uint32_t r) {
        auto& c = by_node[n];
        if (c.facet_ranks.empty()) c.facet_ranks.assign(facets.size(), 0);
        auto [it, fresh] = best_rank.emplace(n, r);
        if (!fresh) it->second = std::min(it->second, r);
        return &c;
    };
    if (explicit_facets) {
        const auto rq = rank(question);
        for (uint32_t i = 0; i < rq.size(); ++i) note(rq[i], i + 1)->question_rank = i + 1;
    }
    for (std::size_t f = 0; f < facets.size(); ++f) {
        if (x.control.check() != core::StopReason::None) return std::unexpected(stop_failure(x.control.check(), "PACKET"));
        const auto rf = rank(facets[f]);
        for (uint32_t i = 0; i < rf.size(); ++i) {
            auto* c = note(rf[i], i + 1);
            c->facet_ranks[f] = i + 1;
            if (!explicit_facets) c->question_rank = i + 1;
        }
    }
    if (against) {
        const auto ra = rank(*against);
        for (uint32_t i = 0; i < ra.size(); ++i) note(ra[i], i + 1)->against_rank = i + 1;
    }
    if (degraded) {
        x.status = "DEGRADED";
        x.warnings.push_back("DEGRADED: the dense channel is unavailable (" +
                             (dense_unavailable.empty() ? std::string("the encoder failed on a query text")
                                                        : dense_unavailable) +
                             "); ranked by the lexical channel alone");
    }

    // Candidates in canonical order: best rank, then key.
    std::vector<uint32_t> order;
    for (const auto& [n, c] : by_node) order.push_back(n);
    std::sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) {
        return best_rank.at(a) != best_rank.at(b) ? best_rank.at(a) < best_rank.at(b) : tie_less(a, b);
    });
    std::vector<systems::PacketCandidate> cands;
    std::vector<std::string> blocks, checks, citations;
    std::map<std::string, std::string> source_checked;  // source stream → check
    for (const uint32_t n : order) {
        if (x.control.check() != core::StopReason::None) return std::unexpected(stop_failure(x.control.check(), "PACKET"));
        auto c = by_node.at(n);
        const EntityId e = base->node_entity(n);
        const std::string text(s.get_text(n));
        const auto cite = systems::cite(lineage, e, text);
        std::string check = "unchecked";
        if (check_sources && cite.status == systems::Citation::Status::Verified && cite.source &&
            !cite.source->label.empty()) {
            const std::string skey = cite.source->sha256 + "\n" + cite.source->label;
            auto it = source_checked.find(skey);
            if (it == source_checked.end())
                it = source_checked.emplace(skey, systems::cite(lineage, e, text, true).source_check).first;
            check = it->second;
        }
        c.key = node_key(n);
        c.family = family_of(n);
        c.text_digest = core::to_hex(core::Sha256::of(text));
        c.stale = cite.status == systems::Citation::Status::Stale || check == "changed" || check == "missing";
        if (cite.status == systems::Citation::Status::Verified && cite.passage && cite.source &&
            cite.passage->begin < cite.passage->end) {
            c.stream = cite.source->sha256;
            c.begin = cite.passage->begin;
            c.end = cite.passage->end;
        }
        blocks.push_back(systems::packet_block(c.key, text, c.stale));
        c.tokens = std::max<uint64_t>(1, systems::count_tokens(tok, blocks.back()));
        checks.push_back(check);
        citations.push_back(systems::citation_status_name(cite.status));
        cands.push_back(std::move(c));
    }
    x.trail.push_back(std::to_string(facets.size()) + " facet" + (facets.size() == 1 ? "" : "s") + (against ? " and a contrary claim" : "") +
                      ", each ranked by " + mode + " retrieval over the passages this branch can see (top " +
                      std::to_string(window) + "); " + std::to_string(cands.size()) + " candidates");

    systems::PacketRequest rq;
    rq.facets = facets.size();
    rq.depth = depth;
    rq.against = against.has_value();
    rq.evidence = evidence;
    auto sel = systems::select_packet(cands, rq);
    // Spec Part 18, "Stable context across turns": the blocks an earlier
    // packet already carried, byte for byte, lead in its order; newly
    // selected or changed ones follow. Selection is unchanged: only the
    // order of the same picks moves, so the segment's size does not.
    struct Turn {
        std::string previous;
        std::vector<std::string> kept, changed, added, removed;
        uint64_t prefix_tokens = 0, suffix_tokens = 0, reusable_tokens = 0;
        std::string prefix_digest;
        bool same_tokenizer = true, same_branch = true;
    };
    std::optional<Turn> turn;
    if (const auto* pv = option(x, "previous"); pv && pv->explicit_value) {
        const auto it = named.find(pv->text);
        if (it == named.end() || it->second->variant != "packet")
            return std::unexpected(fail("UNDEFINED_NAME", "no packet named " + pv->text, pv->span));
        const auto& prev = *it->second;
        Turn t;
        t.previous = pv->text;
        t.same_tokenizer = prev.packet_tokenizer == systems::packet_tokenizer_id(tok);
        t.same_branch = prev.branch == x.branch;
        std::map<std::string, std::size_t> now;  // key -> index in sel.picks
        for (std::size_t i = 0; i < sel.picks.size(); ++i) now.emplace(cands[sel.picks[i].candidate].key, i);
        std::vector<systems::PacketPick> lead, tail;
        std::set<std::size_t> placed;
        for (const auto& [key, block] : prev.packet_blocks) {
            const auto f = now.find(key);
            if (f == now.end()) {
                t.removed.push_back(key);
                continue;
            }
            if (blocks[sel.picks[f->second].candidate] != block) {
                t.changed.push_back(key);
                continue;
            }
            t.kept.push_back(key);
            lead.push_back(sel.picks[f->second]);
            placed.insert(f->second);
        }
        std::set<std::string> before;
        for (const auto& [key, block] : prev.packet_blocks) before.insert(key);
        for (std::size_t i = 0; i < sel.picks.size(); ++i) {
            if (placed.count(i)) continue;
            tail.push_back(sel.picks[i]);
            if (!before.count(cands[sel.picks[i].candidate].key)) t.added.push_back(cands[sel.picks[i].candidate].key);
        }
        std::string prefix, suffix;
        for (const auto& p : lead) prefix += blocks[p.candidate];
        for (const auto& p : tail) suffix += blocks[p.candidate];
        t.prefix_tokens = systems::count_tokens(tok, prefix);
        t.suffix_tokens = systems::count_tokens(tok, suffix);
        core::FramedDigest d("aprn/packet-prefix/1");
        d.bytes(systems::packet_tokenizer_id(tok));
        d.bytes(prefix);
        t.prefix_digest = "sha256:" + core::to_hex(d.finish());
        // What a host cache can reuse: the blocks the two segments share
        // from their start.
        std::vector<systems::PacketPick> ordered = lead;
        ordered.insert(ordered.end(), tail.begin(), tail.end());
        std::string common;
        for (std::size_t i = 0; i < ordered.size() && i < prev.packet_blocks.size(); ++i) {
            if (blocks[ordered[i].candidate] != prev.packet_blocks[i].second) break;
            common += blocks[ordered[i].candidate];
        }
        t.reusable_tokens = t.same_tokenizer ? systems::count_tokens(tok, common) : 0;
        sel.picks = std::move(ordered);
        if (!t.same_branch)
            x.warnings.push_back("PREVIOUS_SCOPE: " + pv->text + " was packed on branch " + prev.branch +
                                 "; its prefix is reused by bytes only");
        if (!t.same_tokenizer)
            x.warnings.push_back("PREVIOUS_TOKENIZER: " + pv->text + " was counted with " + prev.packet_tokenizer +
                                 "; no cached state is reusable across tokenizers");
        x.trail.push_back("turn: " + std::to_string(t.kept.size()) + " block(s) kept from " + pv->text + " as the prefix, " +
                          std::to_string(t.added.size()) + " added, " + std::to_string(t.changed.size()) + " changed, " +
                          std::to_string(t.removed.size()) + " removed");
        turn = std::move(t);
    }
    std::string segment;
    for (const auto& p : sel.picks) segment += blocks[p.candidate];
    for (const auto& p : sel.picks) x.out.packet_blocks.emplace_back(cands[p.candidate].key, blocks[p.candidate]);
    x.out.packet_tokenizer = systems::packet_tokenizer_id(tok);
    const uint64_t segment_tokens = systems::count_tokens(tok, segment);
    if (segment_tokens > evidence)  // the recipe's invariant
        return std::unexpected(fail("INTERNAL", "the packet segment counts " + std::to_string(segment_tokens) +
                                                    " tokens, above the cap " + std::to_string(evidence),
                                    x.o->span));
    x.trail.push_back(std::string("selection: recipe ") + std::string(systems::kPacketRecipe) + ", " +
                      std::to_string(sel.picks.size()) + " passages, " + std::to_string(segment_tokens) + " of " +
                      std::to_string(evidence) + " evidence tokens (" + std::string(systems::packet_tokenizer_id(tok)) + ")");

    for (const auto& m : sel.missing)
        x.warnings.push_back((m.reason == "over_budget" ? "OVER_BUDGET: facet " : "NO_EVIDENCE: facet ") +
                             std::to_string(m.facet) +
                             (m.reason == "over_budget" ? " is supported, but its passages do not fit the budget"
                                                        : " has no passage ranking for it"));
    if (against && !sel.counter_represented) x.warnings.push_back("CONFLICT_UNREPRESENTED: " + sel.counter_reason);
    if (sel.larger_budget) {
        if (x.status == "OK") x.status = "PARTIAL";
        else x.warnings.push_back("PARTIAL: mandatory evidence did not fit");
    }
    std::vector<std::string> stale;
    for (const auto& p : sel.picks)
        if (cands[p.candidate].stale) stale.push_back(cands[p.candidate].key);
    if (!stale.empty())
        x.warnings.push_back("STALE_SOURCE: " + std::to_string(stale.size()) +
                             " passage(s) in the packet no longer match their source");

    core::FramedDigest fp("aprn/packet-query/1");
    fp.bytes(question);
    fp.u64(facets.size());
    for (const auto& f : facets) fp.bytes(f);
    fp.bytes(against.value_or(""));
    fp.u64(against ? 1 : 0);

    JsonWriter w;
    w.begin_object();
    w.key("kind"); w.value("packet");
    w.key("task");
    if (task) w.value(*task); else w.null_value();
    w.key("question"); w.value(question);
    w.key("facets");
    w.begin_array();
    for (const auto& f : facets) w.value(f);
    w.end_array();
    w.key("against");
    if (against) w.value(*against); else w.null_value();
    const std::string fingerprint = "sha256:" + core::to_hex(fp.finish());
    w.key("fingerprint"); w.value(fingerprint);
    w.key("recipe"); w.value(systems::kPacketRecipe);
    w.key("tokenizer");
    w.begin_object();
    w.key("name"); w.value(systems::packet_tokenizer_name(tok));
    w.key("id"); w.value(systems::packet_tokenizer_id(tok));
    w.key("upper_bound"); w.value(tok == systems::PacketTokenizer::Bytes);
    w.key("recheck"); w.value(tok != systems::PacketTokenizer::Bytes);
    w.end_object();
    // Spec Part 18, routing: "the adapter returns packet differences and
    // token costs for each requested tokenizer". Each listed tokenizer
    // recounts the same candidate blocks and chooses again under the same
    // cap; the host compares the packets and decides whether to switch.
    w.key("costs");
    if (const auto* tz = option(x, "tokenizers"); tz && !tz->list.empty()) {
        std::set<std::string> primary;
        for (const auto& p : sel.picks) primary.insert(cands[p.candidate].key);
        w.begin_array();
        for (const auto& name : tz->list) {
            const auto t = name == "bytes" ? systems::PacketTokenizer::Bytes : systems::PacketTokenizer::Estimate;
            auto other = cands;
            for (std::size_t i = 0; i < other.size(); ++i)
                other[i].tokens = std::max<uint64_t>(1, systems::count_tokens(t, blocks[i]));
            const auto alt = systems::select_packet(other, rq);
            std::string alt_segment;
            std::set<std::string> keys;
            for (const auto& p : alt.picks) {
                alt_segment += blocks[p.candidate];
                keys.insert(other[p.candidate].key);
            }
            w.begin_object();
            w.key("tokenizer"); w.value(systems::packet_tokenizer_name(t));
            w.key("id"); w.value(systems::packet_tokenizer_id(t));
            w.key("status"); w.value(alt.larger_budget ? "PARTIAL" : "OK");
            // The packet this tokenizer chooses, and what the primary packet
            // would cost under it: above the cap, it no longer fits.
            w.key("segment_tokens"); w.value(systems::count_tokens(t, alt_segment));
            w.key("used"); w.value(alt.used);
            const uint64_t primary_tokens = systems::count_tokens(t, segment);
            w.key("primary_tokens"); w.value(primary_tokens);
            w.key("primary_fits"); w.value(primary_tokens <= evidence);
            w.key("items"); w.value(static_cast<uint64_t>(alt.picks.size()));
            w.key("missing");
            w.begin_array();
            for (const auto& m : alt.missing) w.value(static_cast<uint64_t>(m.facet));
            w.end_array();
            w.key("larger_budget");
            if (alt.larger_budget) w.value(*alt.larger_budget); else w.null_value();
            w.key("entered");
            w.begin_array();
            for (const auto& p : alt.picks)
                if (!primary.count(other[p.candidate].key)) w.value(other[p.candidate].key);
            w.end_array();
            w.key("dropped");
            w.begin_array();
            for (const auto& p : sel.picks)
                if (!keys.count(cands[p.candidate].key)) w.value(cands[p.candidate].key);
            w.end_array();
            w.end_object();
            x.text << "  under " << systems::packet_tokenizer_id(t) << ": " << alt.picks.size() << " items, "
                   << alt.used << " tokens" << (alt.larger_budget ? " (mandatory evidence does not fit)" : "") << "\n";
        }
        w.end_array();
    } else {
        w.null_value();
    }
    w.key("budget");
    w.begin_object();
    w.key("total"); w.value(budget);
    w.key("reserve"); w.value(reserve);
    w.key("evidence"); w.value(evidence);
    w.key("used"); w.value(segment_tokens);
    w.key("remaining"); w.value(evidence - segment_tokens);
    w.end_object();
    w.key("items");
    w.begin_array();
    for (const auto& p : sel.picks) {
        const auto& c = cands[p.candidate];
        const uint32_t n = order[p.candidate];
        w.begin_object();
        w.key("passage_id"); w.value(c.key);
        w.key("role"); w.value(systems::packet_role_name(p.role));
        w.key("facets");
        w.begin_array();
        for (const auto f : p.facets) w.value(static_cast<uint64_t>(f));
        w.end_array();
        w.key("tokens"); w.value(c.tokens);
        w.key("family");
        if (c.family) w.value(*c.family); else w.null_value();
        w.key("citation"); w.value(citations[p.candidate]);
        w.key("source_check"); w.value(checks[p.candidate]);
        w.key("stale"); w.value(c.stale);
        w.key("citations"); write_hit_citations(w, n);
        w.key("reasons");
        w.begin_array();
        for (const auto& r : p.reasons) w.value(r);
        w.end_array();
        w.key("excerpt"); w.value(std::string(s.get_text(n)));
        w.end_object();
        x.text << "  " << systems::packet_role_name(p.role) << "  row " << n << "  " << c.key.substr(0, 24) << "  "
               << c.tokens << " tokens" << (c.stale ? "  STALE" : "") << "  " << (p.reasons.empty() ? "" : p.reasons.front())
               << "\n";
    }
    w.end_array();
    w.key("segment"); w.value(segment);
    w.key("missing");
    w.begin_array();
    for (const auto& m : sel.missing) {
        w.begin_object();
        w.key("facet"); w.value(static_cast<uint64_t>(m.facet));
        w.key("reason"); w.value(m.reason);
        w.end_object();
    }
    w.end_array();
    w.key("counter");
    w.begin_object();
    w.key("requested"); w.value(against.has_value());
    w.key("represented"); w.value(sel.counter_represented);
    w.key("reason");
    if (against && !sel.counter_represented) w.value(sel.counter_reason); else w.null_value();
    w.end_object();
    w.key("omissions");
    w.begin_array();
    for (const auto& o : sel.omissions) {
        w.begin_object();
        w.key("passage_id"); w.value(cands[o.candidate].key);
        w.key("reason"); w.value(o.reason);
        w.key("detail"); w.value(o.detail);
        w.key("tokens"); w.value(cands[o.candidate].tokens);
        w.end_object();
    }
    w.end_array();
    w.key("stale");
    w.begin_array();
    for (const auto& k : stale) w.value(k);
    w.end_array();
    w.key("candidate_count"); w.value(static_cast<uint64_t>(cands.size()));
    w.key("larger_budget");
    if (sel.larger_budget) w.value(*sel.larger_budget); else w.null_value();
    w.key("replay");
    w.value("replay:" + hex_of("aprn/packet-replay/1", {corpus_key, head_of(x.branch), x.branch, recipe_of(x.c)}));
    // Spec Part 18: what the agent is shown, recorded before it sees it.
    // The recipe is deterministic, so each shown item was selected with
    // probability 1; the omitted candidates are the skipped alternatives.
    w.key("exposure");
    if (opt.exposure_log) {
        systems::ExposureShown ex;
        ex.operation = x.operation_id;
        ex.replay = "replay:" + hex_of("aprn/packet-replay/1", {corpus_key, head_of(x.branch), x.branch, recipe_of(x.c)});
        ex.task = task.value_or("");
        ex.fingerprint = fingerprint;
        ex.branch = x.branch;
        ex.policy = std::string(systems::kPacketRecipe) + " (deterministic)";
        ex.at = opt.clock ? opt.clock() : std::string();
        ex.id = "exposure:" + hex_of("aprn/exposure/1", {ex.operation, ex.replay, ex.at});
        for (std::size_t i = 0; i < sel.picks.size(); ++i)
            ex.items.push_back({cands[sel.picks[i].candidate].key, static_cast<uint32_t>(i), 1.0,
                                std::string(systems::packet_role_name(sel.picks[i].role))});
        for (const auto& o : sel.omissions) ex.skipped.push_back(cands[o.candidate].key);
        auto log = systems::ExposureLog::load(*opt.exposure_log);
        std::expected<void, std::string> done =
            log ? log->record_shown(ex) : std::expected<void, std::string>(std::unexpected(log.error()));
        if (done) {
            w.value(ex.id);
        } else {
            w.null_value();
            x.warnings.push_back("EXPOSURE_NOT_RECORDED: " + done.error());
        }
    } else {
        w.null_value();
    }
    w.key("turn");
    if (turn) {
        const auto keys = [&w](const std::vector<std::string>& v) {
            w.begin_array();
            for (const auto& k : v) w.value(k);
            w.end_array();
        };
        w.begin_object();
        w.key("previous"); w.value(turn->previous);
        w.key("kept"); keys(turn->kept);
        w.key("changed"); keys(turn->changed);
        w.key("added"); keys(turn->added);
        w.key("removed"); keys(turn->removed);
        w.key("prefix_tokens"); w.value(turn->prefix_tokens);
        w.key("suffix_tokens"); w.value(turn->suffix_tokens);
        w.key("reusable_tokens"); w.value(turn->reusable_tokens);
        w.key("prefix"); w.value(turn->prefix_digest);
        w.key("same_tokenizer"); w.value(turn->same_tokenizer);
        w.key("same_branch"); w.value(turn->same_branch);
        w.end_object();
    } else {
        w.null_value();
    }
    w.end_object();
    x.result = w.take();
    x.out.variant = "packet";
    x.text << "  " << segment_tokens << " of " << evidence << " evidence tokens (" << systems::packet_tokenizer_id(tok)
           << "), " << sel.omissions.size() << " omitted, " << sel.missing.size() << " facet(s) missing\n";
    return {};
}

std::expected<void, Failure> Session::Impl::exec_rerank(Exec& x) {
    // INT-01: an upstream system's ranked list, reranked by fusing its order
    // with this engine's channels. A receipt binds the upstream revision and
    // order to this generation; on drift (a candidate this scope does not
    // hold, or whose text changed) the upstream order is returned unchanged.
    if (auto r = pin_view(x, false); !r) return r;
    auto& ctx = s.executor_context();
    const uint64_t k = uint_opt(x, "k", 10);
    const uint64_t expand = uint_opt(x, "expand", 0);
    const double weight = option(x, "weight") ? option(x, "weight")->number : 1.0;
    const std::string mode = text_opt(x, "mode", "hybrid");
    const std::optional<std::string> upstream =
        option(x, "upstream") ? std::optional<std::string>(text_opt(x, "upstream")) : std::nullopt;
    std::vector<std::string> ids;
    {
        std::stringstream in(text_opt(x, "candidates"));
        for (std::string piece; std::getline(in, piece, ',');) {
            const auto a = piece.find_first_not_of(" \t");
            const auto b = piece.find_last_not_of(" \t");
            ids.push_back(piece.substr(a, b - a + 1));
        }
    }
    const core::Graph& g = *x.g;
    const auto tie_less = [this](uint32_t a, uint32_t b) { return node_key(a) < node_key(b); };

    // The receipt: what was asked, against which generation.
    core::FramedDigest rd("aprn/rerank-receipt/1");
    rd.bytes(upstream.value_or(""));
    rd.u64(upstream ? 1 : 0);
    rd.u64(ids.size());
    for (const auto& id : ids) rd.bytes(id);
    rd.bytes(corpus_key);
    rd.bytes(head_of(x.branch));
    rd.bytes(x.branch);
    const std::string receipt = "receipt:" + core::to_hex(rd.finish());

    std::vector<uint32_t> nodes;  // resolved, in upstream order
    std::vector<std::string> missing, stale;
    const bool check_sources = text_opt(x, "sources", "check") == "check";
    std::map<std::string, std::string> source_checked;  // source stream → check
    for (const auto& id : ids) {
        if (x.control.check() != core::StopReason::None) return std::unexpected(stop_failure(x.control.check(), "RERANK"));
        auto n = resolve_text(id, true, std::nullopt);
        if (!n || *n >= g.num_nodes() || x.masked.count(*n)) {
            missing.push_back(id);
            continue;
        }
        const EntityId e = base->node_entity(*n);
        const std::string text(s.get_text(*n));
        const auto cite = systems::cite(lineage, e, text);
        std::string check = "unchecked";
        if (check_sources && cite.status == systems::Citation::Status::Verified && cite.source &&
            !cite.source->label.empty()) {
            const std::string skey = cite.source->sha256 + "\n" + cite.source->label;
            auto it = source_checked.find(skey);
            if (it == source_checked.end())
                it = source_checked.emplace(skey, systems::cite(lineage, e, text, true).source_check).first;
            check = it->second;
        }
        if (cite.status == systems::Citation::Status::Stale || check == "changed" || check == "missing") {
            stale.push_back(id);
            continue;
        }
        nodes.push_back(*n);
    }
    const bool bypass = !missing.empty() || !stale.empty();
    std::string reason;
    if (bypass) {
        reason = std::to_string(missing.size()) + " candidate(s) not in this scope, " + std::to_string(stale.size()) +
                 " changed since the upstream ranked them";
        x.status = "DEGRADED";
        x.warnings.push_back("BYPASS: " + reason + "; the upstream order is returned unchanged");
        x.trail.push_back("receipt: drift since the upstream ranked, adapter bypassed (" + reason + ")");
    }

    // Channels over the candidates.
    std::string dense_unavailable;
    std::vector<float> q;
    if (!bypass && mode != "lexical") {
        if (!ctx.embed_text || ctx.embed_dim == 0) {
            dense_unavailable = ctx.embed_unavailable.empty() ? std::string("no query encoder is configured (pass --embed-cmd)")
                                                              : "encoder_unavailable: " + ctx.embed_unavailable;
        } else {
            q.assign(ctx.embed_dim, 0.0f);
            if (!ctx.embed_text(x.o->text, q)) dense_unavailable = "the encoder failed on the query text";
        }
        if (!dense_unavailable.empty() && mode == "dense")
            return std::unexpected(fail("UNAVAILABLE", dense_unavailable, x.o->text_span));
        if (!dense_unavailable.empty()) {
            x.status = "DEGRADED";
            x.warnings.push_back("DEGRADED: the dense channel is unavailable (" + dense_unavailable +
                                 "); fused with the lexical channel alone");
        }
    }
    const bool dense_on = !bypass && mode != "lexical" && dense_unavailable.empty();
    const bool lexical_on = !bypass && mode != "dense";
    const auto metric = s.hnsw().metric();
    std::unordered_map<uint32_t, double> distance, bm25;
    const auto eligible = [&x, &g](uint32_t n) { return n < g.num_nodes() && x.masked.count(n) == 0; };
    if (lexical_on)
        for (const auto& h : lexical_index().search(x.o->text, eligible, nullptr)) bm25.emplace(h.doc, h.score);
    const auto measure = [&](uint32_t n) {
        if (!dense_on || distance.count(n)) return;
        if (const float* v = s.get_node_vector(n))
            distance.emplace(n, static_cast<double>(core::simd::distance(q.data(), v, q.size(), metric)));
    };
    const auto channel_order = [&](const std::vector<uint32_t>& pool, bool dense) {
        std::vector<uint32_t> out;
        for (const uint32_t n : pool)
            if (dense ? distance.count(n) > 0 : bm25.count(n) > 0) out.push_back(n);
        std::sort(out.begin(), out.end(), [&](uint32_t a, uint32_t b) {
            if (dense) return distance.at(a) != distance.at(b) ? distance.at(a) < distance.at(b) : tie_less(a, b);
            return bm25.at(a) != bm25.at(b) ? bm25.at(a) > bm25.at(b) : tie_less(a, b);
        });
        return out;
    };
    for (const uint32_t n : nodes) measure(n);

    struct Row {
        uint32_t node;
        std::string id;
        std::string origin;
        std::optional<uint32_t> upstream_rank;
        std::optional<double> score;
        std::array<std::optional<uint32_t>, 3> ranks;  // upstream, dense, lexical
        std::vector<std::string> witnesses;
    };
    std::vector<Row> rows;
    if (bypass) {
        for (std::size_t i = 0; i < ids.size() && rows.size() < k; ++i)
            rows.push_back({UINT32_MAX, ids[i], "upstream", static_cast<uint32_t>(i + 1), std::nullopt,
                            {static_cast<uint32_t>(i + 1), std::nullopt, std::nullopt}, {}});
    } else {
        std::vector<systems::FusionChannel> ch;
        ch.push_back({"upstream", weight, nodes});
        if (dense_on) ch.push_back({"dense", 1.0, channel_order(nodes, true)});
        if (lexical_on) ch.push_back({"lexical", 1.0, channel_order(nodes, false)});
        std::map<uint32_t, uint32_t> up_rank;
        for (uint32_t i = 0; i < nodes.size(); ++i) up_rank.emplace(nodes[i], i + 1);
        for (const auto& h : systems::reciprocal_rank_fusion(ch, tie_less)) {
            if (rows.size() == k) break;
            Row r{h.doc, node_key(h.doc), "upstream", up_rank.at(h.doc), h.score, {}, {}};
            for (std::size_t c = 0; c < ch.size(); ++c) {
                const std::size_t slot = ch[c].name == "upstream" ? 0 : ch[c].name == "dense" ? 1 : 2;
                if (h.ranks[c]) r.ranks[slot] = static_cast<uint32_t>(*h.ranks[c]);
            }
            rows.push_back(std::move(r));
        }
        std::string recipe = "fusion: weighted reciprocal rank fusion, F = sum w/(60 + rank), channels upstream (weight " +
                             util::json_number(weight) + ")";
        for (std::size_t c = 1; c < ch.size(); ++c) recipe += ", " + ch[c].name + " (weight 1)";
        x.trail.push_back(recipe + " over the " + std::to_string(nodes.size()) + " upstream candidates");

        // Expansion: a separate budget of passages reached from the kept rows.
        if (expand > 0 && !rows.empty()) {
            std::vector<uint32_t> seeds;
            for (const auto& r : rows) seeds.push_back(r.node);
            const std::set<uint32_t> listed(nodes.begin(), nodes.end());
            const auto ex = systems::expand_links(
                g, seeds, 1, kExplorePerSeedStep, expand,
                [&](uint32_t n) { return eligible(n) && !listed.count(n); }, tie_less,
                [&x] { return x.control.check() != core::StopReason::None; });
            if (ex.stopped) return std::unexpected(stop_failure(x.control.check(), "RERANK"));
            std::vector<uint32_t> added;
            for (const uint32_t n : ex.added) {
                measure(n);
                if ((dense_on && distance.count(n)) || (lexical_on && bm25.count(n))) added.push_back(n);
            }
            std::vector<systems::FusionChannel> ech;
            if (dense_on) ech.push_back({"dense", 1.0, channel_order(added, true)});
            if (lexical_on) ech.push_back({"lexical", 1.0, channel_order(added, false)});
            for (const auto& h : systems::reciprocal_rank_fusion(ech, tie_less)) {
                Row r{h.doc, node_key(h.doc), "expansion", std::nullopt, h.score, {}, {}};
                for (std::size_t c = 0; c < ech.size(); ++c) {
                    const std::size_t slot = ech[c].name == "dense" ? 1 : 2;
                    if (h.ranks[c]) r.ranks[slot] = static_cast<uint32_t>(*h.ranks[c]);
                }
                for (const auto& st : systems::route_steps(g, ex.path_to(h.doc)))
                    r.witnesses.push_back(edge_key(st.source, st.target, st.type, st.symmetric));
                rows.push_back(std::move(r));
            }
            x.trail.push_back("expansion: one hop over the branch graph's visible links from the " +
                              std::to_string(seeds.size()) + " kept rows, at most " + std::to_string(expand) +
                              " additions (its own budget), " + std::to_string(ex.added.size()) + " reached, " +
                              std::to_string(added.size()) + " with direct relevance kept after the reranked rows");
        }
    }

    JsonWriter w;
    w.begin_object();
    w.key("kind"); w.value("reranked");
    w.key("receipt");
    w.begin_object();
    w.key("id"); w.value(receipt);
    w.key("upstream");
    if (upstream) w.value(*upstream); else w.null_value();
    w.key("candidates");
    w.begin_array();
    for (const auto& id : ids) w.value(id);
    w.end_array();
    w.key("snapshot"); w.value("snapshot:" + head_of(x.branch));
    w.key("resolved"); w.value(static_cast<uint64_t>(nodes.size()));
    w.key("missing");
    w.begin_array();
    for (const auto& id : missing) w.value(id);
    w.end_array();
    w.key("stale");
    w.begin_array();
    for (const auto& id : stale) w.value(id);
    w.end_array();
    w.end_object();
    w.key("bypass"); w.value(bypass);
    w.key("reason");
    if (bypass) w.value(reason); else w.null_value();
    w.key("rows");
    w.begin_array();
    uint32_t rank = 0;
    for (const auto& r : rows) {
        ++rank;
        w.begin_object();
        w.key("passage_id"); w.value(r.id);
        w.key("rank"); w.value(rank);
        w.key("origin"); w.value(r.origin);
        w.key("upstream_rank");
        if (r.upstream_rank) w.value(*r.upstream_rank); else w.null_value();
        w.key("score");
        if (r.score) w.value(*r.score); else w.null_value();
        w.key("score_kind"); w.value(r.score ? "rrf" : "upstream");
        w.key("channel_ranks");
        w.begin_object();
        const char* names[] = {"upstream", "dense", "lexical"};
        for (std::size_t c = 0; c < 3; ++c) {
            w.key(names[c]);
            if (r.ranks[c]) w.value(*r.ranks[c]); else w.null_value();
        }
        w.end_object();
        w.key("citations");
        if (r.node == UINT32_MAX) {
            w.begin_array();
            w.end_array();
        } else {
            write_hit_citations(w, r.node);
        }
        w.key("witnesses");
        w.begin_array();
        for (const auto& e : r.witnesses) w.value(e);
        w.end_array();
        w.end_object();
        x.text << "  " << rank << ". " << r.id.substr(0, 24) << "  " << r.origin
               << (r.upstream_rank ? "  upstream " + std::to_string(*r.upstream_rank) : std::string()) << "\n";
    }
    w.end_array();
    w.key("candidate_count"); w.value(static_cast<uint64_t>(ids.size()));
    w.end_object();
    x.result = w.take();
    x.out.variant = "reranked";
    return {};
}

std::expected<void, Failure> Session::Impl::exec_nearest(Exec& x) {
    if (auto r = pin_view(x, false); !r) return r;
    auto n = resolve(*x.o->from);
    if (!n) return std::unexpected(n.error());
    const float* v = s.get_node_vector(*n);
    if (!v) return std::unexpected(fail("UNAVAILABLE", "row " + std::to_string(*n) + " has no stored vector", x.o->from->span));
    const uint64_t k = uint_opt(x, "k", 5);
    const std::size_t ef = explicit_opt(x, "ef") ? static_cast<std::size_t>(uint_opt(x, "ef", 0)) : 0;
    const auto found = s.hnsw().search(v, static_cast<std::size_t>(k) + 1 + x.masked.size(), ef);
    x.trail.push_back("dense index search from row " + std::to_string(*n) + ", the row itself excluded");
    if (text_opt(x, "rerank", "none") != "approved") return hits(x, found, static_cast<std::size_t>(k), *n);
    // RET-02 arm D: the same k candidates, reordered. A candidate joined to
    // the query row by an approved relation (an observed one, or a
    // prediction applied on this branch; never a prediction left
    // unapplied) gains the bonus weight × 0.5 in score units, which is the
    // distance it may give up; ties keep the dense order.
    uint64_t considered = 0;
    auto rows = dense_rows(x, found, static_cast<std::size_t>(k), *n, &considered);
    // The weight is a float setting: take its shortest decimal (0.15, not
    // 0.150000006) so the bonus is the number the configuration names.
    double bonus = 0.0;
    {
        const float wgt = s.executor_context().graph_rerank_weight;
        char buf[32];
        const auto end = std::to_chars(buf, buf + sizeof buf, wgt).ptr;
        double weight = 0.0;
        std::from_chars(buf, end, weight);
        if (std::isfinite(weight) && weight > 0.0)
            bonus = weight * static_cast<double>(core::GraphRerankConfig{}.linked_bonus);
    }
    const core::Graph& g = *x.g;
    auto decay = decay_of(x);
    if (!decay) return std::unexpected(decay.error());
    std::vector<double> key(rows.size());
    uint64_t linked = 0;
    for (std::size_t i = 0; i < rows.size(); ++i) {
        key[i] = rows[i].score;
        if (const auto arc = approved_arc(g, *n, rows[i].node)) {
            key[i] += bonus * arc_weight(*decay, *arc);
            rows[i].witnesses = {arc->key};
            ++linked;
        }
        rows[i].score_kind = "approved_rerank(" + rows[i].score_kind + ")";
    }
    std::vector<std::size_t> order(rows.size());
    std::iota(order.begin(), order.end(), std::size_t{0});
    std::stable_sort(order.begin(), order.end(), [&key](std::size_t a, std::size_t b) { return key[a] > key[b]; });
    std::vector<Ranked> ranked;
    ranked.reserve(rows.size());
    for (const auto i : order) {
        rows[i].score = key[i];
        ranked.push_back(std::move(rows[i]));
    }
    x.trail.push_back("reranked the " + std::to_string(rows.size()) + " nearest by approved relations to row " +
                      std::to_string(*n) + ": +" + util::json_number(bonus) + " (query.graph_rerank_weight × 0.5) to " +
                      std::to_string(linked) + " of them; predictions not applied on this branch count for nothing");
    note_decay(x, *decay);
    return write_hits(x, ranked, considered);
}

std::expected<Session::Impl::Decay, Failure> Session::Impl::decay_of(Exec& x) {
    Decay d;
    const auto* h = option(x, "half_life");
    if (!h || !h->explicit_value) return d;
    d.half_life = h->number;
    const auto* at = option(x, "as_of");
    const std::string when = at && at->explicit_value ? at->text : opt.clock();
    d.now_days = systems::parse_event_time_days(when);
    if (!d.now_days)
        return std::unexpected(fail("TYPE", "as_of " + when + " is not an ISO-8601 time with a zone",
                                    at && at->explicit_value ? std::optional<Span>(at->span) : std::nullopt));
    return d;
}

double Session::Impl::arc_weight(Decay& d, const ApprovedArc& arc) {
    if (!d.half_life || !arc.validated_at) return 1.0;
    const auto t0 = systems::parse_event_time_days(*arc.validated_at);
    if (!t0) {
        ++d.undated;
        return 1.0;
    }
    const double w = systems::retrieval_weight(*d.now_days - *t0, *d.half_life);
    ++d.decayed;
    d.least = std::min(d.least, w);
    return w;
}

std::optional<Session::Impl::ApprovedArc> Session::Impl::approved_arc(const core::Graph& g, uint32_t a, uint32_t b) {
    const auto approved = [this](uint32_t u, const core::HalfEdge& e) {
        return e.type != core::EdgeType::Hallucinated || !has_arc(*base, u, e.target, e.type);
    };
    for (const auto& [u, v] : {std::pair{a, b}, std::pair{b, a}}) {
        if (u >= g.num_nodes()) continue;
        for (const auto& e : g.neighbors(u)) {
            if (e.target != v || !approved(u, e)) continue;
            bool back = false;
            for (const auto& r : g.neighbors(v))
                if (r.target == u && r.type == e.type) back = true;
            return ApprovedArc{edge_key(u, v, e.type, back), std::nullopt};
        }
    }
    // An accepted proposal granted rank (ID-03) counts too; navigate or
    // assert alone does not make it a ranking feature.
    if (const auto it = ranked_pairs().find({std::min(a, b), std::max(a, b)}); it != ranked_pairs().end())
        return ApprovedArc{edge_key(std::min(a, b), std::max(a, b), core::EdgeType::Hallucinated, true), it->second};
    return std::nullopt;
}

void Session::Impl::write_route(JsonWriter& w, const core::Graph& g, const std::vector<uint32_t>& nodes, double cost,
                                bool with_kind, const std::string& mode, std::optional<bool> converged) {
    w.begin_object();
    if (with_kind) {
        w.key("kind"); w.value("path");
        w.key("mode"); w.value(mode);
        w.key("direction"); w.value(route_direction_);
    }
    w.key("nodes");
    w.begin_array();
    for (const auto n : nodes) w.value(node_key(n));
    w.end_array();
    w.key("edges");
    w.begin_array();
    for (auto st : systems::route_steps(g, nodes)) {
        if (route_original_) st = systems::stored_step(*route_original_, st);
        w.value(edge_key(st.source, st.target, st.type, st.symmetric));
    }
    w.end_array();
    w.key("cost");
    if (nodes.empty()) w.null_value();
    else w.value(nodes.size() == 1 ? 0.0 : std::max(0.0, cost));
    w.key("hops"); w.value(static_cast<uint64_t>(nodes.empty() ? 0 : nodes.size() - 1));
    if (with_kind) {
        w.key("converged");
        if (converged) w.value(*converged);
        else w.null_value();
    }
    w.end_object();
}

std::expected<void, Failure> Session::Impl::exec_pathfind(Exec& x) {
    const bool baseline = text_opt(x, "view", "current") == "baseline";
    if (auto r = pin_view(x, baseline); !r) return r;
    auto a = resolve(*x.o->from);
    if (!a) return std::unexpected(a.error());
    auto b = resolve(*x.o->to);
    if (!b) return std::unexpected(b.error());
    x.out.endpoints = std::pair{*a, *b};
    const std::string mode = text_opt(x, "mode", "shortest");
    // Direction (spec Part 08): out follows arcs as stored; in and both
    // walk an oriented view, and the route still names stored relations.
    const auto direction = systems::parse_route_direction(text_opt(x, "direction", "out")).value_or(systems::RouteDirection::Out);
    std::optional<core::Graph> oriented;
    if (direction != systems::RouteDirection::Out) oriented.emplace(systems::oriented_view(*x.g, direction));
    const core::Graph& g = oriented ? *oriented : *x.g;
    route_original_ = oriented ? x.g.get() : nullptr;
    route_direction_ = systems::route_direction_name(direction);
    struct Reset {
        Impl& self;
        ~Reset() {
            self.route_original_ = nullptr;
            self.route_direction_ = "out";
        }
    } reset{*this};
    if (oriented)
        x.trail.push_back(std::string("direction ") + route_direction_ +
                          (direction == systems::RouteDirection::In
                               ? ": every relation followed against its stored direction"
                               : ": explicit symmetrization, a relation followed either way") +
                          "; route edges name the stored relations");
    auto describe = [&](const std::vector<uint32_t>& nodes, double cost) {
        x.text << "  ";
        for (std::size_t i = 0; i < nodes.size(); ++i) x.text << (i ? " -> " : "") << nodes[i];
        x.text << "  cost " << util::json_number(cost) << ", " << (nodes.empty() ? 0 : nodes.size() - 1) << " hops\n";
    };
    if (mode == "flow") {
        systems::PhysarumConfig cfg = s.executor_context().physarum;
        cfg.iterations = static_cast<uint32_t>(uint_opt(x, "iterations", 200));
        cfg.control = x.control;
        systems::PhysarumSolver solver(cfg);
        auto r = solver.solve(g, *a, *b, nullptr);
        x.trail.push_back("objective: flow (bounded Physarum field, query-local), " +
                          std::to_string(r.iterations_done) + " updates of at most " + std::to_string(cfg.iterations));
        switch (r.status) {
        case systems::PathStatus::Found:
        case systems::PathStatus::Identical: {
            JsonWriter w;
            write_route(w, g, r.primary_path, r.path_length, true, mode, r.converged || r.status == systems::PathStatus::Identical);
            x.result = w.take();
            describe(r.primary_path, r.path_length);
            break;
        }
        case systems::PathStatus::NoPath: {
            JsonWriter w;
            write_route(w, g, {}, 0, true, mode, std::nullopt);
            x.result = w.take();
            x.warnings.push_back("NO_PATH");
            x.text << "  no route\n";
            break;
        }
        case systems::PathStatus::NotConverged:
            return std::unexpected(fail("LIMIT", "the flow field did not converge in " + std::to_string(cfg.iterations) +
                                                     " updates; raise iterations="));
        case systems::PathStatus::Stopped: return std::unexpected(stop_failure(x.control.check(), "PATHFIND"));
        case systems::PathStatus::InvalidInput: return std::unexpected(fail("INVALID_INPUT", r.detail));
        default: return std::unexpected(fail("NUMERICAL", std::string(systems::path_status_name(r.status)) + ": " + r.detail));
        }
        x.out.variant = "path";
        return {};
    }
    if (mode == "fragility") return exec_fragility(x, g, *a, *b);
    systems::RouteConfig cfg;
    if (mode == "hops") cfg.mode = systems::RouteMode::Hops;
    else if (mode == "widest") cfg.mode = systems::RouteMode::Widest;
    else if (mode == "alternatives") cfg.mode = systems::RouteMode::Alternatives;
    else cfg.mode = systems::RouteMode::Shortest;
    cfg.k = static_cast<uint32_t>(uint_opt(x, "alternatives", 3));
    cfg.control = x.control;
    const auto r = systems::find_routes(g, *a, *b, cfg);
    x.trail.push_back("objective: " + mode + " (" + systems::route_cost_name(cfg.cost) + "), " +
                      std::to_string(r.settled) + " nodes settled");
    switch (r.status) {
    case systems::PathStatus::Found:
    case systems::PathStatus::Identical:
    case systems::PathStatus::NoPath: break;
    case systems::PathStatus::Stopped: return std::unexpected(stop_failure(r.stop_reason, "PATHFIND"));
    case systems::PathStatus::Limit: return std::unexpected(fail("LIMIT", "the route search reached its work limit: " + r.detail));
    case systems::PathStatus::InvalidInput: return std::unexpected(fail("INVALID_INPUT", r.detail));
    default: return std::unexpected(fail("NUMERICAL", std::string(systems::path_status_name(r.status)) + ": " + r.detail));
    }
    for (const auto& rt : r.routes)
        if (rt.inferred > 0) x.trail.push_back("the route uses " + std::to_string(rt.inferred) + " inferred overlay step(s)");
    JsonWriter w;
    if (cfg.mode == systems::RouteMode::Alternatives) {
        w.begin_object();
        w.key("kind"); w.value("routes");
        w.key("mode"); w.value(mode);
        w.key("direction"); w.value(route_direction_);
        w.key("exact"); w.value(r.exact);
        w.key("routes");
        w.begin_array();
        for (const auto& rt : r.routes) {
            write_route(w, g, rt.nodes, rt.cost, false, mode, std::nullopt);
            describe(rt.nodes, rt.cost);
        }
        w.end_array();
        // Spec Part 11, "alternatives that actually differ": what each
        // route rests on. A route's families are those of its internal
        // passages; the endpoints are shared by every route.
        const auto ev = systems::route_evidence(r.routes, [this](uint32_t n) { return family_of(n); });
        w.key("pool"); w.value("loopless routes in cost order (not diversity-filtered)");
        w.key("evidence");
        w.begin_array();
        for (std::size_t i = 0; i < r.routes.size(); ++i) {
            w.begin_object();
            w.key("inferred"); w.value(r.routes[i].inferred);
            w.key("edge_overlap"); w.value(r.routes[i].overlap);
            w.key("families");
            w.begin_array();
            for (const auto& f : ev.routes[i].families) w.value(f);
            w.end_array();
            w.key("unknown_family_rows"); w.value(ev.routes[i].unknown);
            w.key("shared_with_shortest"); w.value(ev.routes[i].shared_with_shortest);
            w.end_object();
        }
        w.end_array();
        const auto index = [&w](const std::optional<std::size_t>& i) {
            if (i) w.value(static_cast<uint64_t>(*i));
            else w.null_value();
        };
        w.key("roles");
        w.begin_object();
        w.key("shortest"); index(r.routes.empty() ? std::nullopt : std::optional<std::size_t>(0));
        w.key("independent"); index(ev.independent);
        w.key("avoiding_inferred"); index(ev.avoiding_inferred);
        w.end_object();
        // Families every route needs: if one is there, no alternative
        // escapes it, and removing it is the decisive experiment.
        w.key("shared_families");
        w.begin_array();
        for (const auto& f : ev.shared_families) w.value(f);
        w.end_array();
        w.end_object();
        if (r.routes.size() > 1 && !ev.shared_families.empty())
            x.warnings.push_back("SHARED_FAMILY: every route rests on " + std::to_string(ev.shared_families.size()) +
                                 " source family(ies); the alternatives are not independent of them");
        x.out.variant = "routes";
        if (r.routes.empty()) x.warnings.push_back("NO_PATH");
        if (!r.exact) partial(x, "NOT_EXACT: the routes are not the certified top " + std::to_string(cfg.k));
    } else {
        const auto* rt = r.routes.empty() ? nullptr : &r.routes.front();
        if (!rt) {
            write_route(w, g, {}, 0, true, mode, std::nullopt);
            x.warnings.push_back("NO_PATH");
            x.text << "  no route\n";
        } else {
            write_route(w, g, rt->nodes, rt->cost, true, mode, std::nullopt);
            describe(rt->nodes, rt->cost);
        }
        x.out.variant = "path";
    }
    x.result = w.take();
    return {};
}

// Spec Part 14, "Worked dependency analysis": the shortest route's witness
// families, each removed alone with the same solver, the share whose
// removal leaves no route within the ceiling, and the smallest removal
// set found, with what makes each finding true.
std::expected<void, Failure> Session::Impl::exec_fragility(Exec& x, const core::Graph& g, uint32_t a, uint32_t b) {
    systems::FragilityConfig cfg;
    cfg.route.mode = systems::RouteMode::Shortest;
    cfg.route.control = x.control;
    if (const auto* c = option(x, "ceiling"); c && c->explicit_value) cfg.ceiling = c->number;
    cfg.max_set = static_cast<uint32_t>(uint_opt(x, "max_set", 2));
    cfg.max_searches = uint_opt(x, "max_searches", 256);
    const auto f = systems::route_fragility(g, a, b, cfg, [this](uint32_t n) { return family_of(n); });
    using St = systems::RouteFragility::Status;
    if (f.status == St::Stopped) return std::unexpected(stop_failure(f.stop_reason, "PATHFIND"));
    const auto passages = [&](JsonWriter& w, const std::vector<uint32_t>& v) {
        w.begin_array();
        for (const auto n : v) w.value(node_key(n));
        w.end_array();
    };
    const auto names = [](JsonWriter& w, const std::vector<std::string>& v) {
        w.begin_array();
        for (const auto& s : v) w.value(s);
        w.end_array();
    };
    const auto route = [&](JsonWriter& w, const std::optional<systems::Route>& r) {
        if (!r) {
            w.null_value();
            return;
        }
        write_route(w, g, r->nodes, r->cost, false, "shortest", std::nullopt);
    };
    JsonWriter w;
    w.begin_object();
    w.key("kind"); w.value("fragility");
    w.key("objective"); w.value("shortest");
    w.key("direction"); w.value(route_direction_);
    w.key("status"); w.value(systems::fragility_status_name(f.status));
    w.key("ceiling");
    if (cfg.ceiling) w.value(*cfg.ceiling);
    else w.null_value();
    w.key("intervention"); w.value("mask: each family's passages hidden, every other relation held fixed");
    w.key("baseline"); route(w, f.baseline);
    w.key("families"); names(w, f.families);
    w.key("unknown_family_rows"); w.value(f.unknown);
    w.key("removals");
    w.begin_array();
    for (const auto& m : f.removals) {
        w.begin_object();
        w.key("family"); w.value(m.family);
        w.key("destroyed"); w.value(m.destroyed);
        w.key("failure");
        if (m.failure.empty()) w.null_value();
        else w.value(m.failure);
        w.key("route"); route(w, m.route);
        w.key("families"); names(w, m.families);
        w.key("lost"); passages(w, m.lost);
        w.key("gained"); passages(w, m.gained);
        w.end_object();
    }
    w.end_array();
    w.key("tested"); w.value(static_cast<uint64_t>(f.removals.size()));
    w.key("destroyed"); w.value(f.destroyed);
    w.key("fragility");
    if (f.fragility) w.value(*f.fragility);
    else w.null_value();
    w.key("capped"); w.value(f.capped);
    w.key("minimum");
    if (f.minimum) {
        w.begin_object();
        w.key("families"); names(w, *f.minimum);
        w.key("exact"); w.value(f.minimum_exact);
        w.key("failure"); w.value(f.minimum_failure);
        w.end_object();
    } else {
        w.null_value();
    }
    w.key("refuted_below"); w.value(static_cast<uint64_t>(f.refuted_below));
    w.key("max_set"); w.value(static_cast<uint64_t>(cfg.max_set));
    w.key("searches"); w.value(f.searches);
    w.end_object();
    x.result = w.take();
    x.out.variant = "fragility";
    switch (f.status) {
    case St::NoRoute: x.warnings.push_back("NO_PATH"); break;
    case St::AboveCeiling:
        x.warnings.push_back("ABOVE_CEILING: the baseline route already costs more than the ceiling; nothing to remove");
        break;
    case St::Unsupported:
        x.warnings.push_back("UNSUPPORTED: the route has no internal passage with a source family; fragility is undefined");
        break;
    default: break;
    }
    if (f.capped)
        partial(x, "CAPPED: " + std::to_string(f.removals.size()) + " of " + std::to_string(f.families.size()) +
                       " witness families tested within max_searches; fragility is over the tested subset");
    if (f.status == St::Computed && !f.minimum)
        x.warnings.push_back(f.refuted_below > cfg.max_set
                                 ? "ROBUST_TO: no set of up to " + std::to_string(cfg.max_set) +
                                       " families destroys every route within the ceiling"
                                 : std::string("NO_GUARANTEE: the search budget ran out before a sufficient set was "
                                               "found; this is no robustness guarantee"));
    if (f.minimum && !f.minimum_exact)
        x.warnings.push_back("UPPER_BOUND: the search budget ran out; the removal set found is an upper bound on the minimum");
    x.trail.push_back("fragility: " + std::to_string(f.removals.size()) + " single-family removals, " +
                      std::to_string(f.searches) + " route searches with the shortest-route solver; a computational "
                      "dependency, not real-world causation");
    x.text << "  fragility " << (f.fragility ? util::json_number(*f.fragility) : std::string("undefined")) << " over "
           << f.removals.size() << " families\n";
    return {};
}

std::expected<void, Failure> Session::Impl::exec_predict(Exec& x) {
    if (auto r = pin_view(x, false); !r) return r;
    const auto method = systems::parse_link_method(text_opt(x, "method", "ch3_l2_v1"));
    systems::ProposeOptions po;
    po.score.method = method ? *method : systems::LinkMethod::Ch3L2;
    po.score.max = static_cast<uint32_t>(uint_opt(x, "max", 100));
    po.score.threshold = option(x, "threshold") ? option(x, "threshold")->number : 0.0;
    if (const auto* mw = option(x, "max_work"); mw && mw->explicit_value) po.score.max_work = mw->uint;
    po.score.control = x.control;
    const std::string target_relation = text_opt(x, "target_relation", "useful_bridge");
    po.actor = "cql2";
    const std::string universe = text_opt(x, "universe", "global");
    if (universe == "local") {
        po.score.universe = systems::LinkUniverse::Local;
        const auto* r = option(x, "seed_node");
        auto n = resolve_text(r->text, r->node_quoted, r->span);
        if (!n) return std::unexpected(n.error());
        po.score.seeds = {*n};
    } else if (universe == "rerank") {
        po.score.universe = systems::LinkUniverse::Rerank;
        const auto it = named.find(text_opt(x, "pairs"));
        if (it == named.end() || !it->second->set)
            return std::unexpected(fail("UNDEFINED_NAME", "no proposal result named " + text_opt(x, "pairs")));
        for (const auto& p : it->second->set->proposals) {
            const auto na = node_of.find(p.a.entity), nb = node_of.find(p.b.entity);
            if (na != node_of.end() && nb != node_of.end()) po.score.pairs.emplace_back(na->second, nb->second);
        }
    }
    if (exp->branches().size() > 0) {
        for (const auto& b : exp->branches())
            if (b.name == x.branch && b.operations > 0)
                x.warnings.push_back("SCORED_ON_BASELINE: proposals are scored on the committed evidence; the " +
                                     std::to_string(b.operations) + " operation(s) of branch " + x.branch +
                                     " do not change them");
    }
    systems::ProposalSet set;
    if (po.score.max == 0) {
        // A valid zero-work request: an empty set, no scan, no events.
        set.method = systems::link_method_id(po.score.method);
        set.universe = systems::link_universe_name(po.score.universe);
        set.max = 0;
        set.scan.max_work = po.score.max_work;
        set.threshold = po.score.threshold;
        set.status = "complete";
        set.projection = systems::projection_digest(s);
        set.generation = generation;
        x.trail.push_back("max=0: nothing scored");
    } else {
        auto scored = systems::score_proposal_set(s, po);
        if (!scored) {
            if (scored.error().starts_with("stopped")) return std::unexpected(stop_failure(x.control.check(), "PREDICT"));
            return std::unexpected(fail("INVALID_INPUT", scored.error()));
        }
        set = std::move(*scored);
        x.trail.push_back("scored " + std::to_string(set.candidates) + " candidate pairs on the committed evidence (" +
                          set.method + ", universe " + set.universe + ")");
    }
    if (auto store = systems::load_proposals(s)) store->prepare_set(set);
    else {
        systems::ProposalStore empty;
        empty.prepare_set(set);
        x.warnings.push_back("PROPOSAL_STORE_UNREADABLE: earlier decisions could not be consulted: " + store.error());
    }
    if (!set.held_back.empty())
        x.trail.push_back(std::to_string(set.held_back.size()) + " pair(s) held back by a standing decision");
    if (set.status == "partial")
        partial(x, "PARTIAL_SCAN: max_work=" + std::to_string(set.scan.max_work) + " reached after " +
                       std::to_string(set.candidates) + " candidate pairs; rows from " +
                       std::to_string(set.scan.next_source) +
                       " on were not examined, so the proposals are no global top-k");
    JsonWriter w;
    w.begin_object();
    w.key("kind"); w.value("proposals");
    w.key("rows");
    w.begin_array();
    for (const auto& p : set.proposals) {
        const auto na = node_of.find(p.a.entity), nb = node_of.find(p.b.entity);
        if (na == node_of.end() || nb == node_of.end()) continue;
        std::set<std::string> wit;
        for (const auto& path : p.witnesses)
            for (std::size_t i = 1; i + 1 < path.size(); ++i)
                if (const auto it = node_of.find(path[i].entity); it != node_of.end()) wit.insert(node_key(it->second));
        std::set<std::string> roots;
        for (const auto& r : p.roots) roots.insert(family_key(r));
        w.begin_object();
        w.key("edge_id"); w.value(edge_key(na->second, nb->second, core::EdgeType::Hallucinated, true));
        w.key("src"); w.value(node_key(na->second));
        w.key("dst"); w.value(node_key(nb->second));
        w.key("method"); w.value(set.method);
        w.key("score"); w.value(std::max(0.0, p.score));
        w.key("paths"); w.value(p.paths);
        w.key("internal"); w.value(p.internal);
        w.key("probability"); w.null_value();
        w.key("calibration"); w.null_value();
        w.key("roots");
        w.begin_array();
        for (const auto& r : roots) w.value(r);
        w.end_array();
        w.key("witnesses");
        w.begin_array();
        for (const auto& k : wit) w.value(k);
        w.end_array();
        w.key("eligible"); w.value(p.eligible());
        w.key("reasons");
        w.begin_array();
        if (!p.eligible()) w.value("NO_INDEPENDENT_ROOT");
        if (p.unknown_witnesses > 0) w.value("UNKNOWN_WITNESS_PROVENANCE");
        if (!p.prior.empty()) w.value("FOLLOWS_PRIOR_DECISION");
        w.end_array();
        w.end_object();
        x.text << "  " << p.id << "  " << na->second << " - " << nb->second << "  score " << util::json_number(p.score)
               << (p.eligible() ? "" : "  (not eligible: no independent root)") << "\n";
    }
    w.end_array();
    w.key("evaluated"); w.value(set.candidates);
    // Spec Part 09: what the scores answer, over which pairs, read from
    // which projection, and how much of the scan ran (LNK-01, LNK-02).
    w.key("target");
    w.begin_object();
    w.key("relation"); w.value(target_relation);
    w.key("horizon"); w.null_value();
    w.key("population");
    w.value(universe == "local"    ? "non-neighbour pairs with an endpoint at the seed, joined by a scored path"
            : universe == "rerank" ? "the pairs of proposal result " + text_opt(x, "pairs")
                                   : "every non-neighbour pair joined by a scored path");
    w.key("label_source"); w.null_value();
    w.end_object();
    w.key("universe"); w.value(universe);
    w.key("projection"); w.value("unweighted undirected simple projection of the committed evidence, no loops");
    w.key("work");
    w.begin_object();
    w.key("max_work");
    if (set.scan.max_work == systems::kUnlimitedWork) w.null_value();
    else w.value(set.scan.max_work);
    w.key("complete"); w.value(set.status != "partial");
    w.key("eligible"); w.value(set.scan.eligible);
    w.key("next_row");
    if (set.status == "partial") w.value(static_cast<uint64_t>(set.scan.next_source));
    else w.null_value();
    w.key("wedge_estimate"); w.value(set.scan.wedge_estimate);
    w.key("l3_estimate"); w.value(set.scan.l3_estimate);
    w.key("incomplete_pairs"); w.value(set.scan.incomplete_pairs);
    w.end_object();
    w.end_object();
    x.result = w.take();
    x.out.variant = "proposals";
    x.out.set = std::make_shared<const systems::ProposalSet>(std::move(set));
    return {};
}

std::expected<void, Failure> Session::Impl::exec_link(Exec& x) {
    if (auto r = pin_view(x, false); !r) return r;
    auto a = resolve(*x.o->from);
    if (!a) return std::unexpected(a.error());
    auto b = resolve(*x.o->to);
    if (!b) return std::unexpected(b.error());
    if (*a == *b) return std::unexpected(fail("INVALID_INPUT", "LINK needs two different rows", x.o->span));
    const auto method = systems::parse_link_method(text_opt(x, "method", "ch3_l2_v1")).value_or(systems::LinkMethod::Ch3L2);
    const double threshold = option(x, "threshold") ? option(x, "threshold")->number : 0.0;
    const auto split = [](const std::string& t) {
        std::vector<std::string> out;
        std::stringstream in(t);
        for (std::string p; std::getline(in, p, '|');)
            if (!p.empty()) out.push_back(p);
        return out;
    };
    // LNK-03: what to leave out of the projection before recomputing.
    systems::LinkExclusions ex;
    if (const auto* o = option(x, "exclude")) {
        for (const auto& item : split(o->text)) {
            const bool row = std::all_of(item.begin(), item.end(), [](char c) { return c >= '0' && c <= '9'; });
            auto n = resolve_text(item, !row, o->span);
            if (!n) return std::unexpected(n.error());
            if (*n == *a || *n == *b)
                return std::unexpected(fail("INVALID_INPUT", "LINK cannot exclude an endpoint (" + item + ")", o->span));
            ex.nodes.push_back(*n);
        }
    }
    if (const auto* o = option(x, "exclude_edges")) {
        for (const auto& item : split(o->text)) {
            const auto dash = item.find('-');
            if (dash == std::string::npos)
                return std::unexpected(fail("TYPE", "an excluded relation is two rows \"A-B\", not " + item, o->span));
            auto u = resolve_text(item.substr(0, dash), false, o->span);
            if (!u) return std::unexpected(u.error());
            auto v = resolve_text(item.substr(dash + 1), false, o->span);
            if (!v) return std::unexpected(v.error());
            ex.edges.emplace_back(*u, *v);
        }
    }
    if (exp->branches().size() > 0)
        for (const auto& br : exp->branches())
            if (br.name == x.branch && br.operations > 0)
                x.warnings.push_back("SCORED_ON_BASELINE: the score reads the committed evidence; the " +
                                     std::to_string(br.operations) + " operation(s) of branch " + x.branch +
                                     " do not change it");
    const core::Graph& g = s.committed_graph() ? *s.committed_graph() : s.graph();
    const auto e = systems::explain_link(g, *a, *b, method, ex, true);
    const bool excluding = !ex.nodes.empty() || !ex.edges.empty();
    const auto eligible = [threshold](const systems::LinkExplanation& r) {
        return !r.adjacent && r.score > 0.0 && r.score >= threshold;
    };
    std::optional<systems::LinkExplanation> base;
    if (excluding) base = systems::explain_link(g, *a, *b, method, {}, true);
    const bool l3 = systems::link_method_length(method) == 3;
    JsonWriter w;
    w.begin_object();
    w.key("kind"); w.value("link");
    w.key("src"); w.value(node_key(*a));
    w.key("dst"); w.value(node_key(*b));
    w.key("method"); w.value(systems::link_method_id(method));
    w.key("projection"); w.value("unweighted undirected simple projection of the committed evidence, no loops");
    w.key("adjacent"); w.value(e.adjacent);
    w.key("score"); w.value(std::max(0.0, e.score));
    w.key("threshold"); w.value(threshold);
    w.key("eligible"); w.value(eligible(e));
    uint64_t shown = 0, cut = 0;
    w.key("internal");
    w.begin_array();
    for (const auto& i : e.internal) {
        if (shown >= opt.limits.max_rows) {
            ++cut;
            continue;
        }
        ++shown;
        w.begin_object();
        w.key("passage_id"); w.value(node_key(i.node));
        w.key("degree"); w.value(i.degree);
        w.key("d_internal"); w.value(i.d_internal);
        w.key("d_external"); w.value(i.d_external);
        w.key("external");
        w.begin_array();
        for (const auto n : i.external) w.value(node_key(n));
        w.end_array();
        if (!l3) {
            w.key("contribution");
            w.value(shown - 1 < e.contributions.size() ? e.contributions[shown - 1] : 0.0);
        }
        w.end_object();
    }
    w.end_array();
    w.key("paths");
    w.begin_array();
    for (std::size_t p = 0; p < e.paths.size(); ++p) {
        if (p >= opt.limits.max_rows) {
            ++cut;
            continue;
        }
        w.begin_object();
        // The engine keeps a pair in canonical order (lower row first); a path
        // is reported from src to dst as the statement named them.
        w.key("passages");
        w.begin_array();
        if (*a == e.source)
            for (const auto n : e.paths[p]) w.value(node_key(n));
        else
            for (auto it = e.paths[p].rbegin(); it != e.paths[p].rend(); ++it) w.value(node_key(*it));
        w.end_array();
        w.key("contribution");
        if (l3 && p < e.contributions.size()) w.value(e.contributions[p]);
        else w.null_value();
        w.end_object();
    }
    w.end_array();
    w.key("excluded");
    w.begin_object();
    w.key("passages");
    w.begin_array();
    for (const auto n : ex.nodes) w.value(node_key(n));
    w.end_array();
    w.key("relations");
    w.begin_array();
    for (const auto& [u, v] : ex.edges) {
        w.begin_array();
        w.value(node_key(u));
        w.value(node_key(v));
        w.end_array();
    }
    w.end_array();
    w.end_object();
    w.key("baseline");
    if (base) {
        w.begin_object();
        w.key("score"); w.value(std::max(0.0, base->score));
        w.key("eligible"); w.value(eligible(*base));
        w.end_object();
    } else {
        w.null_value();
    }
    w.key("decision_changed");
    if (base) w.value(eligible(*base) != eligible(e));
    else w.null_value();
    w.end_object();
    if (cut > 0) partial(x, "ROWS_CUT: " + std::to_string(cut) + " internal passages or paths not listed (max_rows)");
    x.trail.push_back(std::string(systems::link_method_id(method)) + " on the committed evidence: " +
                      std::to_string(e.paths.size()) + " path(s) through " + std::to_string(e.internal.size()) +
                      " internal passage(s)" +
                      (excluding ? ", recomputed with " + std::to_string(ex.nodes.size()) + " passage(s) and " +
                                       std::to_string(ex.edges.size()) + " relation(s) left out"
                                 : std::string()));
    x.result = w.take();
    x.out.variant = "link";
    x.text << "  " << systems::link_method_id(method) << " score " << util::json_number(e.score)
           << (e.adjacent ? "  (already linked: not a candidate)" : "") << "\n";
    return {};
}

std::expected<void, Failure> Session::Impl::exec_homology(Exec& x) {
    if (auto r = pin_view(x, false); !r) return r;
    const uint32_t dim = s.embed_dim();
    const std::string space = text_opt(x, "space", "vectors");
    const bool unit = space == "unit_vectors";
    const bool vectors = space == "vectors" || unit;
    const std::string distance = unit ? text_opt(x, "distance", "chord") : std::string(vectors ? "euclidean" : space == "flag" ? "relation_length" : "shortest_path");
    const bool angle = unit && distance == "angle";
    const core::Graph& g = *x.g;
    // Distances between vectors in this space: Euclidean on stored vectors,
    // or chord or angle between unit vectors (spec Part 12, input spaces).
    const auto vdist = [dim, angle](const float* a, const float* b) -> float {
        if (!angle) return core::simd::distance_l2(a, b, dim);
        double dot = 0.0;
        for (uint32_t i = 0; i < dim; ++i) dot += static_cast<double>(a[i]) * b[i];
        return static_cast<float>(std::acos(std::clamp(dot, -1.0, 1.0)));
    };
    // TDA-01: the vector space covers rows with a stored vector; a graph
    // space covers every row the branch can see.
    std::vector<uint32_t> eligible = x.domain ? *x.domain : homology_eligible(g, x.masked, space);
    if (vectors && (dim == 0 || eligible.empty()))
        return std::unexpected(fail("UNAVAILABLE", "no stored vectors to compute a persistence barcode on"));
    if (eligible.empty()) return std::unexpected(fail("UNAVAILABLE", "the branch has no visible rows"));
    uint64_t zero_norm = 0;
    if (unit && !x.domain)
        for (uint32_t n = 0; n < g.num_nodes(); ++n)
            if (!x.masked.count(n) && s.get_node_vector(n) && unit_norm(n) == 0.0) ++zero_norm;
    if (unit && x.domain) {
        const auto before = eligible.size();
        std::erase_if(eligible, [this](uint32_t n) { return unit_norm(n) == 0.0; });
        zero_norm = before - eligible.size();
        if (eligible.empty()) return std::unexpected(fail("UNAVAILABLE", "no row of the domain has a direction"));
    }
    if (zero_norm > 0)
        x.warnings.push_back("ZERO_VECTOR: " + std::to_string(zero_norm) +
                             " row(s) have a zero or non-finite vector, which has no direction: excluded");
    const std::string frame = text_opt(x, "frame", "seeded");
    if (frame != "seeded" && frame != "stratified" && frame != "prefix")
        return std::unexpected(fail("TYPE", "frame is seeded, stratified or prefix, not " + frame,
                                    option(x, "frame") ? std::optional<Span>(option(x, "frame")->span) : std::nullopt));
    const uint64_t seed = uint_opt(x, "seed", 42);
    uint64_t sample = eligible.size();
    if (const auto* r = option(x, "sample"); r && r->explicit_value) {
        if (r->uint > eligible.size())
            return std::unexpected(fail("RANGE", "sample=" + std::to_string(r->uint) + " is above the eligible population of " +
                                                     std::to_string(eligible.size()) + " rows",
                                        r->span, "validate"));
        sample = r->uint;
    }
    if (sample < 2) return std::unexpected(fail("RANGE", "a barcode needs at least 2 sampled rows", std::nullopt, "validate"));
    const std::string mode = text_opt(x, "mode", "exact");
    // Spec Part 12, "Report maximum nearest-landmark distance and
    // sensitivity to seed": the same request under the next seeds. Only a
    // selection the seed makes can be sensitive to it. A replay under
    // COMPARE (a fixed domain) computes the barcode alone.
    const uint64_t seeds = x.domain ? 1 : uint_opt(x, "seeds", 1);
    // Every eligible row taken, or the insertion-order prefix: no seed choice.
    if (seeds > 1 && (sample >= eligible.size() || (mode != "landmarks" && frame == "prefix")))
        return std::unexpected(fail("WRONG_MODE",
                                    "the seed chooses nothing here: seeds= needs a sample= below the " +
                                        std::to_string(eligible.size()) +
                                        " eligible rows, drawn as landmarks or in a seeded or stratified frame",
                                    option(x, "seeds")->span, "validate"));
    Exec::Barcode own;
    if (seeds > 1 && !x.barcode) x.barcode = &own;
    std::vector<uint32_t> rows = eligible;
    std::optional<double> landmark_coverage;
    if (frame != "seeded" && mode == "landmarks")
        return std::unexpected(fail("WRONG_MODE", "landmarks choose their own sample: frame= applies to exact and prefix",
                                    option(x, "frame")->span));
    if (mode == "landmarks") {
        // An explicit smaller sample: max-min landmarks in the space's own
        // metric, starting from the seed's first row. Selection and its
        // coverage are reported apart from the barcode (Part 10).
        if (space == "flag")
            return std::unexpected(fail("WRONG_MODE", "landmarks need a metric space: vectors, unit_vectors or graph_distance",
                                        option(x, "mode")->span));
        const auto* sr = option(x, "sample");
        if (!sr || !sr->explicit_value)
            return std::unexpected(fail("REQUIRED", "mode=landmarks needs sample=, the number of landmarks",
                                        option(x, "mode")->span, "validate"));
        std::vector<std::pair<std::string, uint32_t>> order;
        for (const auto n : eligible) {
            core::FramedDigest d("aprn/sample/1");
            d.u64(seed).bytes(node_key(n));
            order.emplace_back(core::to_hex(d.finish()), n);
        }
        const std::size_t first = static_cast<std::size_t>(
            std::min_element(order.begin(), order.end()) - order.begin());
        std::unordered_map<uint32_t, std::size_t> at;
        for (std::size_t i = 0; i < eligible.size(); ++i) at.emplace(eligible[i], i);
        std::string bad;
        const auto from = [&](std::size_t i) {
            std::vector<double> d(eligible.size(), std::numeric_limits<double>::infinity());
            if (vectors) {
                const auto unit_of = [&](uint32_t n) {
                    std::vector<float> u(s.get_node_vector(n), s.get_node_vector(n) + dim);
                    if (unit) {
                        const double nrm = unit_norm(n);
                        for (auto& c : u) c = static_cast<float>(c / nrm);
                    }
                    return u;
                };
                const auto a = unit_of(eligible[i]);
                for (std::size_t j = 0; j < eligible.size(); ++j) d[j] = vdist(a.data(), unit_of(eligible[j]).data());
            } else {
                auto len = systems::single_source_lengths(g, eligible[i],
                                                          [&x](uint32_t n) { return x.masked.count(n) > 0; });
                if (!len) {
                    bad = len.error();
                    return d;
                }
                for (const auto& [n, l] : *len)
                    if (const auto it = at.find(n); it != at.end()) d[it->second] = l;
            }
            return d;
        };
        double coverage = 0.0;
        const auto picked = systems::maxmin_landmarks(eligible.size(), sample, first, from, &coverage);
        landmark_coverage = coverage;
        if (!bad.empty()) return std::unexpected(fail("NUMERICAL", bad));
        rows.clear();
        for (const auto i : picked) rows.push_back(eligible[i]);
        std::sort(rows.begin(), rows.end());
        x.trail.push_back("landmarks: " + std::to_string(rows.size()) + " of " + std::to_string(eligible.size()) +
                          " eligible rows by max-min selection from the seed's first row (seed " +
                          std::to_string(seed) + "); coverage: every eligible row lies within " +
                          (std::isfinite(coverage) ? util::json_number(coverage) + " of a landmark"
                                                   : std::string("no finite radius of a landmark (a component has none)")));
        if (rows.size() < sample)
            x.warnings.push_back("LANDMARKS: only " + std::to_string(rows.size()) + " distinct landmarks exist");
        if (rows.size() < 2)
            return std::unexpected(fail("RANGE", "a barcode needs at least 2 landmarks", std::nullopt, "validate"));
    } else if (sample < eligible.size() && frame == "prefix") {
        // An explicitly biased frame: the first rows in insertion order.
        rows.assign(eligible.begin(), eligible.begin() + static_cast<std::ptrdiff_t>(sample));
        x.warnings.push_back("BIASED_SAMPLE: frame=prefix takes the first " + std::to_string(sample) +
                             " rows in insertion order, not a draw from the eligible population");
        x.trail.push_back("sampled the first " + std::to_string(sample) + " of " + std::to_string(eligible.size()) +
                          " eligible rows (frame=prefix)");
    } else if (sample < eligible.size()) {
        // Seeded and platform-independent: order by a digest of (seed, key).
        const auto drawn = [&](const std::vector<uint32_t>& from) {
            std::vector<std::pair<std::string, uint32_t>> order;
            for (const auto n : from) {
                core::FramedDigest d("aprn/sample/1");
                d.u64(seed).bytes(node_key(n));
                order.emplace_back(core::to_hex(d.finish()), n);
            }
            std::sort(order.begin(), order.end());
            std::vector<uint32_t> out;
            for (const auto& [k, n] : order) out.push_back(n);
            return out;
        };
        rows.clear();
        if (frame == "stratified") {
            // Strata are source families (rows without one form their own
            // stratum); each gets its share by largest remainder, ties by
            // stratum name, and draws within it by the seed.
            std::map<std::string, std::vector<uint32_t>> strata;
            for (const auto n : eligible) strata[family_of(n).value_or("")].push_back(n);
            std::vector<std::tuple<double, std::string, uint64_t>> share;
            uint64_t given = 0;
            std::map<std::string, uint64_t> take;
            for (const auto& [name, members] : strata) {
                const double exact = static_cast<double>(sample) * static_cast<double>(members.size()) /
                                      static_cast<double>(eligible.size());
                take[name] = static_cast<uint64_t>(exact);
                given += take[name];
                share.emplace_back(-(exact - std::floor(exact)), name, 0);
            }
            std::sort(share.begin(), share.end());
            for (std::size_t i = 0; given < sample && i < share.size(); ++i, ++given) ++take[std::get<1>(share[i])];
            for (const auto& [name, members] : strata) {
                const auto order = drawn(members);
                rows.insert(rows.end(), order.begin(), order.begin() + static_cast<std::ptrdiff_t>(take[name]));
            }
            x.trail.push_back("sampled " + std::to_string(sample) + " of " + std::to_string(eligible.size()) +
                              " eligible rows across " + std::to_string(strata.size()) +
                              " source-family strata in proportion, seed " + std::to_string(seed));
        } else {
            const auto order = drawn(eligible);
            rows.assign(order.begin(), order.begin() + static_cast<std::ptrdiff_t>(sample));
            x.trail.push_back("sampled " + std::to_string(sample) + " of " + std::to_string(eligible.size()) +
                              " eligible rows with seed " + std::to_string(seed));
        }
        std::sort(rows.begin(), rows.end());
    }
    std::vector<std::string> sample_keys;
    for (const auto n : rows) sample_keys.push_back(node_key(n));
    std::sort(sample_keys.begin(), sample_keys.end());
    // The sample's identity is the set of rows; the seed that drew it is
    // part of the recipe.
    core::FramedDigest sd("aprn/sample-set/1");
    for (const auto& k : sample_keys) sd.bytes(k);
    const std::string sample_hex = core::to_hex(sd.finish());
    std::vector<float> vecs(vectors ? rows.size() * dim : 0);
    if (vectors)
        for (std::size_t i = 0; i < rows.size(); ++i) {
            const float* v = s.get_node_vector(rows[i]);
            std::copy(v, v + dim, vecs.data() + i * dim);
            if (unit) {
                const double nrm = unit_norm(rows[i]);
                for (uint32_t c = 0; c < dim; ++c) vecs[i * dim + c] = static_cast<float>(vecs[i * dim + c] / nrm);
            }
        }
    // Graph spaces: a matrix over the sample. Infinity is an absent edge:
    // the engine never joins such a pair, so disconnected components stay
    // apart and keep their own essential H0 bars (no substitute distance).
    std::vector<float> matrix;
    if (!vectors) {
        auto gm = space == "flag"
                      ? systems::flag_matrix(g, rows)
                      : systems::graph_distance_matrix(g, rows, [&x](uint32_t n) { return x.masked.count(n) > 0; },
                                                       x.control);
        if (!gm) return std::unexpected(fail("NUMERICAL", gm.error()));
        if (gm->stopped != core::StopReason::None) return std::unexpected(stop_failure(gm->stopped, "HOMOLOGY"));
        matrix = std::move(gm->d);
        if (space == "flag")
            x.trail.push_back("flag complex of the branch graph: edge filtration by relation length, " +
                              std::to_string(gm->arcs) + " visible arcs among the sampled rows; absent relations stay absent");
        else
            x.trail.push_back("graph shortest-path lengths over the branch's visible relations (units: relation "
                              "length), " + std::to_string(gm->unreachable) +
                              " sampled pairs in different components are never joined");
    }
    systems::HomologyConfig cfg;
    cfg.max_dimension = static_cast<uint8_t>(uint_opt(x, "max_dim", 1));
    const auto* th = option(x, "threshold");
    const bool bounded = th && th->explicit_value;
    cfg.max_threshold = bounded ? static_cast<float>(th->number) : -1.0f;
    cfg.control = x.control;
    cfg.max_edges = opt.limits.homology_max_edges;
    cfg.max_triangles = opt.limits.homology_max_triangles;
    const float* basep = vecs.data();
    const std::size_t m = rows.size();
    auto report = vectors
        ? systems::compute_persistence_report(
              [basep, dim, &vdist](uint32_t i, uint32_t j) {
                  return vdist(basep + static_cast<std::size_t>(i) * dim, basep + static_cast<std::size_t>(j) * dim);
              },
              static_cast<uint32_t>(m), cfg)
        : systems::compute_persistence_report(
              [&matrix, m](uint32_t i, uint32_t j) { return matrix[static_cast<std::size_t>(i) * m + j]; },
              static_cast<uint32_t>(m), cfg);
    using HS = systems::HomologyStatus;
    if (report.status == HS::Stopped) return std::unexpected(stop_failure(report.stop_reason, "HOMOLOGY"));
    if (report.status == HS::InvalidInput) return std::unexpected(fail("NUMERICAL", report.detail));
    // Part 10 execution modes. exact (and landmarks, which runs exact on its
    // selection): a cap that would cut the requested range is LIMIT, with
    // the estimate and what fits; no barcode is claimed. prefix: the last
    // whole grade that fits, the tail censored.
    const bool prefix = mode == "prefix";
    if (!prefix && report.status == HS::Truncated)
        return std::unexpected(fail(
            "LIMIT", "the exact barcode needs " + std::to_string(report.candidate_pairs) +
                         " candidate pairs within the request, above the edge cap of " + std::to_string(cfg.max_edges) +
                         "; whole grades fit through radius " + util::json_number(report.completed_radius) +
                         ": use mode=prefix, threshold=" + util::json_number(report.completed_radius) +
                         ", a smaller sample or mode=landmarks"));
    if (!prefix && report.status == HS::H1Refused)
        return std::unexpected(fail(
            "LIMIT", "dimension 1 needs more than " + std::to_string(cfg.max_triangles) + " triangles (" +
                         report.detail + ")" +
                         (report.suggested_radius > 0
                              ? "; threshold=" + util::json_number(report.suggested_radius) + " fits"
                              : std::string()) +
                         "; max_dim=0 computes dimension 0 alone, mode=prefix the dimension-1 prefix that fits"));
    bool narrowed = false;  // prefix: completed below the requested radius
    if (prefix && report.status == HS::H1Refused) {
        // Finish H1 through the largest whole grade whose triangles fit.
        const float fit = report.suggested_radius;
        auto fitted = cfg;
        fitted.max_threshold = fit;
        auto again = vectors
            ? systems::compute_persistence_report(
                  [basep, dim, &vdist](uint32_t i, uint32_t j) {
                      return vdist(basep + static_cast<std::size_t>(i) * dim, basep + static_cast<std::size_t>(j) * dim);
                  },
                  static_cast<uint32_t>(m), fitted)
            : systems::compute_persistence_report(
                  [&matrix, m](uint32_t i, uint32_t j) { return matrix[static_cast<std::size_t>(i) * m + j]; },
                  static_cast<uint32_t>(m), fitted);
        if (again.status == HS::Stopped) return std::unexpected(stop_failure(again.stop_reason, "HOMOLOGY"));
        partial(x, "PREFIX: exact through radius " + util::json_number(fit) +
                       ", the last whole grade whose triangles fit the cap of " + std::to_string(cfg.max_triangles) +
                       "; bars alive there are right-censored");
        report = std::move(again);
        narrowed = true;
        // A prefix run that is itself cut by the edge cap reports below.
        if (report.status == HS::H1Refused) report.status = HS::Truncated;
    }
    const bool cutoff_complete = report.status != HS::Truncated && !narrowed;
    if (report.status == HS::Truncated) {
        partial(x, "TRUNCATED: exact through radius " + util::json_number(report.completed_radius) + ": " + report.detail);
    }
    x.trail.push_back(std::string(!vectors ? "Vietoris-Rips on the graph metric of "
                                  : unit ? (angle ? "Vietoris-Rips on angles between unit vectors of "
                                                  : "Vietoris-Rips on chord distances between unit vectors of ")
                                         : "Vietoris-Rips on Euclidean distances of ") +
                      std::to_string(rows.size()) + (vectors ? " stored vectors; " : " rows; ") +
                      std::to_string(report.edges) + " edges, " + std::to_string(report.triangles) + " triangles");
    JsonWriter w;
    w.begin_object();
    w.key("kind"); w.value("homology");
    w.key("space"); w.value(space);
    w.key("sample"); w.value("sample:" + sample_hex);
    w.key("completed_radius");
    if (std::isfinite(report.completed_radius)) w.value(static_cast<double>(report.completed_radius));
    else w.null_value();
    w.key("cutoff_complete"); w.value(cutoff_complete);
    w.key("intervals");
    w.begin_array();
    uint32_t b0 = 0, b1 = 0;
    for (const auto& iv : report.intervals) {
        if (iv.dimension > 1) continue;
        const bool infinite = !std::isfinite(iv.death);
        w.begin_object();
        w.key("dimension"); w.value(static_cast<uint32_t>(iv.dimension));
        w.key("birth"); w.value(static_cast<double>(std::max(0.0f, iv.birth)));
        w.key("death");
        if (infinite) w.null_value();
        else w.value(static_cast<double>(iv.death));
        w.key("end_kind");
        w.value(!infinite ? "finite" : (cutoff_complete && !bounded ? "essential" : "right_censored"));
        w.end_object();
        (iv.dimension == 0 ? b0 : b1) += 1;
        if (x.barcode)
            x.barcode->bars[iv.dimension].push_back(
                {static_cast<double>(std::max(0.0f, iv.birth)),
                 infinite ? std::nullopt : std::optional<double>(static_cast<double>(iv.death))});
    }
    if (x.barcode) {
        x.barcode->sample = "sample:" + sample_hex;
        if (std::isfinite(report.completed_radius)) x.barcode->completed_radius = report.completed_radius;
        x.barcode->cutoff_complete = cutoff_complete && report.status != systems::HomologyStatus::H1Refused;
        x.barcode->rows = rows.size();
        if (landmark_coverage && std::isfinite(*landmark_coverage)) x.barcode->landmark_coverage = *landmark_coverage;
    }
    w.end_array();
    // TDA-01: what was computed, on what, under which limits.
    w.key("report");
    w.begin_object();
    w.key("distance"); w.value(distance);
    w.key("units"); w.value(!vectors ? "relation length" : angle ? "radians" : "vector units");
    w.key("normalization"); w.value(unit ? "unit length" : vectors ? "none (raw vectors)" : "not applicable");
    w.key("frame"); w.value(mode == "landmarks" ? std::string("landmarks") : frame);
    w.key("eligible"); w.value(static_cast<uint64_t>(eligible.size()));
    w.key("sampled"); w.value(static_cast<uint64_t>(rows.size()));
    w.key("excluded_zero_vectors"); w.value(zero_norm);
    w.key("field"); w.value("F2");
    w.key("requested_radius");
    if (bounded) w.value(th->number);
    else w.null_value();
    w.key("edges"); w.value(static_cast<uint64_t>(report.edges));
    w.key("triangles"); w.value(static_cast<uint64_t>(report.triangles));
    w.key("caps");
    w.begin_object();
    w.key("edges"); w.value(static_cast<uint64_t>(cfg.max_edges));
    w.key("triangles"); w.value(static_cast<uint64_t>(cfg.max_triangles));
    w.end_object();
    w.key("landmark_coverage");
    if (landmark_coverage && std::isfinite(*landmark_coverage)) w.value(*landmark_coverage);
    else w.null_value();
    w.end_object();
    w.key("seed_sensitivity");
    if (seeds > 1) {
        const Exec::Barcode main = *x.barcode;
        if (x.barcode == &own) x.barcode = nullptr;
        Checked plain = x.c;
        plain.options.erase("seeds");
        const uint64_t max_dim = uint_opt(x, "max_dim", 1);
        std::array<std::optional<double>, 2> worst{0.0, 0.0};
        std::array<bool, 2> unbounded{false, false};
        w.begin_object();
        w.key("seeds");
        w.begin_array();
        for (uint64_t k = 1; k < seeds; ++k) {
            const uint64_t other = seed + k;
            Checked alt = plain;
            auto& r = alt.options["seed"];
            r.type = OptType::UInt;
            r.uint = other;
            r.explicit_value = true;
            Exec y(alt);
            y.o = &*alt.statement.operation;
            y.branch = x.branch;
            y.control = x.control;
            Exec::Barcode bc;
            y.barcode = &bc;
            if (auto hr = exec_homology(y); !hr) {
                Failure f = hr.error();
                f.message = "the barcode under seed " + std::to_string(other) + ": " + f.message;
                return std::unexpected(f);
            }
            // Both barcodes through their common completed radius.
            std::optional<double> common;
            for (const Exec::Barcode* b : std::array<const Exec::Barcode*, 2>{&main, &bc})
                if (!b->cutoff_complete && b->completed_radius)
                    common = common ? std::min(*common, *b->completed_radius) : *b->completed_radius;
            w.begin_object();
            w.key("seed"); w.value(other);
            w.key("sample"); w.value(bc.sample);
            w.key("status"); w.value(y.status);
            w.key("landmark_coverage");
            if (bc.landmark_coverage) w.value(*bc.landmark_coverage); else w.null_value();
            w.key("common_radius");
            if (common) w.value(*common); else w.null_value();
            w.key("bars");
            w.begin_array();
            for (std::size_t d = 0; d <= max_dim; ++d) w.value(static_cast<uint64_t>(bc.bars[d].size()));
            w.end_array();
            w.key("bottleneck");
            w.begin_array();
            for (std::size_t d = 0; d <= max_dim; ++d) {
                const auto cut = [&](const std::vector<systems::Bar>& b) {
                    return common ? systems::truncate_bars(b, *common) : b;
                };
                const auto dd = systems::bottleneck_distance(cut(main.bars[d]), cut(bc.bars[d]), x.control);
                if (dd.stopped != core::StopReason::None) return std::unexpected(stop_failure(dd.stopped, "HOMOLOGY"));
                if (dd.bottleneck) {
                    w.value(*dd.bottleneck);
                    if (worst[d]) worst[d] = std::max(*worst[d], *dd.bottleneck);
                } else {
                    w.null_value();
                    unbounded[d] = true;
                }
            }
            w.end_array();
            w.end_object();
            if (y.status != "OK") x.warnings.push_back("SEED_RUN: seed " + std::to_string(other) + " is " + y.status);
        }
        w.end_array();
        // null: some seed's barcode has a different number of unbounded bars.
        w.key("max_bottleneck");
        w.begin_array();
        for (std::size_t d = 0; d <= max_dim; ++d) {
            if (unbounded[d]) w.null_value(); else w.value(*worst[d]);
        }
        w.end_array();
        w.end_object();
        x.text << "  seed sensitivity over " << seeds << " seeds: max bottleneck";
        for (std::size_t d = 0; d <= max_dim; ++d)
            x.text << " H" << d << " " << (unbounded[d] ? std::string("unbounded") : util::json_number(*worst[d]));
        x.text << "\n";
    } else {
        w.null_value();
    }
    w.end_object();
    x.result = w.take();
    x.out.variant = "homology";
    x.text << "  " << b0 << " bars in H0, " << b1 << " in H1 [" << systems::homology_status_name(report.status) << "]\n";
    return {};
}

std::expected<void, Failure> Session::Impl::exec_community(Exec& x) {
    if (auto r = pin_view(x, false); !r) return r;
    systems::LouvainConfig cfg = s.executor_context().community;
    cfg.seed = uint_opt(x, "seed", 42);
    cfg.resolution = option(x, "resolution") ? option(x, "resolution")->number : 1.0;
    cfg.signed_weights = systems::parse_signed_weights(text_opt(x, "signed", "reject")).value_or(systems::SignedWeights::Reject);
    cfg.control = x.control;
    // Mixed layers (spec Part 08, "Typed composition"): the arithmetic
    // projection over the selected relation types replaces the graph.
    std::optional<systems::LayerComposition> mix;
    std::vector<systems::LayerWeight> selected;
    if (const std::string spec = text_opt(x, "layers", ""); !spec.empty()) {
        auto layers = systems::parse_layer_weights(spec);
        if (!layers) return std::unexpected(fail("RANGE", "COMMUNITY " + layers.error()));
        selected = std::move(*layers);
        auto composed = systems::compose_layers(*x.g, selected);
        if (!composed) return std::unexpected(fail("INVALID_WEIGHTS", "COMMUNITY layers: " + composed.error()));
        mix = std::move(*composed);
    }
    const core::Graph& walked = mix ? mix->graph : *x.g;
    const auto r = systems::louvain(walked, cfg);
    if (r.stop_reason != core::StopReason::None) return std::unexpected(stop_failure(r.stop_reason, "COMMUNITY"));
    if (r.end == systems::LouvainEnd::InvalidWeights)
        return std::unexpected(fail("INVALID_WEIGHTS", "COMMUNITY: " + std::to_string(r.invalid_arcs) +
                                                           " relation(s) carry a non-finite weight; nothing computed"));
    if (r.end == systems::LouvainEnd::SignedRelations)
        return std::unexpected(fail("SIGNED_RELATIONS",
                                    "COMMUNITY: " + std::to_string(r.negative_arcs) +
                                        " relation(s) carry a negative weight, and modularity is defined over "
                                        "nonnegative weights; choose a named transformation: signed=drop "
                                        "or signed=absolute"));
    // Count the communities with a visible member: a masked row, cut off
    // from the graph, would otherwise add a singleton nobody can see.
    std::set<uint32_t> visible;
    for (uint32_t n = 0; n < x.g->num_nodes() && n < r.community_ids.size(); ++n)
        if (!x.masked.count(n)) visible.insert(r.community_ids[n]);
    const uint32_t community_count = static_cast<uint32_t>(visible.size());
    // Labels close ranks over the visible communities, in order (unchanged
    // when nothing is masked).
    std::vector<uint32_t> labels = r.community_ids;
    {
        std::unordered_map<uint32_t, uint32_t> dense;
        for (const auto l : visible) dense.emplace(l, static_cast<uint32_t>(dense.size()));
        for (auto& l : labels)
            if (const auto it = dense.find(l); it != dense.end()) l = it->second;
    }
    systems::Partition part(x.g->num_nodes());
    for (uint32_t n = 0; n < x.g->num_nodes() && n < labels.size(); ++n)
        if (!x.masked.count(n)) part[n] = labels[n];
    const uint64_t disconnected = systems::disconnected_communities(walked, part);
    // Stability across seeds (spec Part 13): rerun at the following seeds
    // and compare memberships, never numeric labels, over the visible rows.
    const uint64_t seeds = uint_opt(x, "seeds", 1);
    const double threshold = option(x, "stability_threshold") ? option(x, "stability_threshold")->number : 0.5;
    std::vector<uint64_t> seed_list{cfg.seed};
    std::optional<systems::SeedStability> stability;
    if (seeds > 1) {
        std::vector<uint32_t> base;
        for (uint32_t n = 0; n < x.g->num_nodes() && n < labels.size(); ++n)
            if (!x.masked.count(n)) base.push_back(labels[n]);
        std::vector<std::vector<uint32_t>> others;
        for (uint64_t i = 1; i < seeds; ++i) {
            systems::LouvainConfig c = cfg;
            c.seed = cfg.seed + i;  // wraps modulo 2^64
            seed_list.push_back(c.seed);
            const auto o = systems::louvain(walked, c);
            if (o.stop_reason != core::StopReason::None) return std::unexpected(stop_failure(o.stop_reason, "COMMUNITY"));
            std::vector<uint32_t> v;
            for (uint32_t n = 0; n < x.g->num_nodes() && n < o.community_ids.size(); ++n)
                if (!x.masked.count(n)) v.push_back(o.community_ids[n]);
            others.push_back(std::move(v));
        }
        stability = systems::seed_stability(base, others);
    }
    // Resolution sweep (spec Part 13: "Run multiple seeds and resolutions
    // for an investigative report"): the same seed at each listed γ,
    // compared with the reported partition over the visible rows.
    struct SweepRow {
        double resolution;
        uint32_t count;
        std::optional<double> modularity;
        uint32_t levels;
        uint64_t disconnected;
        double ari, nmi;
    };
    std::vector<SweepRow> sweep;
    if (const std::string spec = text_opt(x, "resolutions", ""); !spec.empty()) {
        std::vector<uint32_t> base;
        for (uint32_t n = 0; n < x.g->num_nodes() && n < labels.size(); ++n)
            if (!x.masked.count(n)) base.push_back(labels[n]);
        std::stringstream in(spec);
        for (std::string p; std::getline(in, p, '|');) {
            systems::LouvainConfig c = cfg;
            c.resolution = std::strtod(p.c_str(), nullptr);
            const auto o = systems::louvain(walked, c);
            if (o.stop_reason != core::StopReason::None) return std::unexpected(stop_failure(o.stop_reason, "COMMUNITY"));
            std::vector<uint32_t> v;
            std::set<uint32_t> seen;
            systems::Partition op(x.g->num_nodes());
            for (uint32_t n = 0; n < x.g->num_nodes() && n < o.community_ids.size(); ++n) {
                if (x.masked.count(n)) continue;
                v.push_back(o.community_ids[n]);
                seen.insert(o.community_ids[n]);
                op[n] = o.community_ids[n];
            }
            const auto cmp = systems::seed_stability(base, {v});
            sweep.push_back(SweepRow{c.resolution, static_cast<uint32_t>(seen.size()),
                                     o.defined ? std::optional<double>(o.modularity) : std::nullopt, o.levels,
                                     systems::disconnected_communities(walked, op), cmp.ari[0], cmp.nmi[0]});
        }
        x.trail.push_back("resolution sweep at seed " + std::to_string(cfg.seed) + " over " + spec +
                          ", each compared with the reported partition by ARI and NMI");
    }
    // One rule for the per-community marker and the count.
    const auto is_unstable = [threshold](double jaccard_mean) { return jaccard_mean < threshold; };
    uint64_t unstable = 0;
    if (stability)
        for (const auto j : stability->jaccard_mean) unstable += is_unstable(j) ? 1u : 0u;
    if (unstable > 0)
        x.warnings.push_back("UNSTABLE_COMMUNITIES: " + std::to_string(unstable) + " of " +
                             std::to_string(community_count) + " communities average a best-match Jaccard below " +
                             util::json_number(threshold) + " across " + std::to_string(seeds) + " seeds");
    const char* end = r.end == systems::LouvainEnd::NoRelations ? "no_relations"
                      : r.end == systems::LouvainEnd::LevelCap  ? "level_cap"
                      : r.end == systems::LouvainEnd::PassCap   ? "pass_cap"
                                                                : "converged";
    if (!r.defined)
        x.warnings.push_back("NO_RELATIONS: the graph has no relations, so modularity is undefined and every row is its own community");
    if (disconnected > 0)
        x.warnings.push_back("DISCONNECTED_COMMUNITIES: " + std::to_string(disconnected) +
                    " communit" + (disconnected == 1 ? "y is" : "ies are") + " not connected within itself");
    if (mix)
        x.trail.push_back("arithmetic layer projection over " + text_opt(x, "layers", "") +
                          ": per pair, each layer's largest weight; their weighted sum over the fixed denominator " +
                          util::json_number(mix->denominator) + ", a missing layer counting zero; " +
                          std::to_string(mix->pairs.size()) + " pairs, " + std::to_string(mix->unselected) +
                          " arc(s) of unselected layers and " + std::to_string(mix->parallel) +
                          " parallel arc(s) suppressed");
    x.trail.push_back("Louvain on the symmetric projection (a relation weighs the larger of its two directions), "
                      "resolution " + util::json_number(cfg.resolution) + ", seed " + std::to_string(cfg.seed) +
                      (r.negative_arcs > 0 ? std::string(", ") + std::to_string(r.negative_arcs) +
                                                 " negative relation(s) " +
                                                 (cfg.signed_weights == systems::SignedWeights::DropNegative
                                                      ? "left out"
                                                      : "taken at |weight|")
                                           : std::string()) +
                      ": " +
                      std::to_string(r.levels) + " level(s), ended " + end + ", modularity " +
                      (r.defined ? util::json_number(static_cast<double>(r.modularity)) : std::string("undefined")) +
                      ", " + std::to_string(community_count) + " communities with a visible member");
    JsonWriter w;
    w.begin_object();
    w.key("kind"); w.value("communities");
    w.key("method"); w.value("louvain");
    w.key("seed"); w.value(cfg.seed);
    w.key("objective"); w.value("modularity");
    w.key("projection"); w.value("symmetric_max");
    w.key("resolution"); w.value(cfg.resolution);
    if (mix) {
        w.key("layers");
        w.begin_object();
        w.key("composition"); w.value("arithmetic");
        w.key("denominator"); w.value(mix->denominator);
        w.key("selected");
        w.begin_array();
        for (const auto& l : selected) {
            w.begin_object();
            w.key("type"); w.value(util::edge_type_name(static_cast<uint8_t>(l.type)));
            w.key("coefficient"); w.value(l.coefficient);
            const auto it = mix->pairs_per_layer.find(l.type);
            w.key("pairs"); w.value(static_cast<uint64_t>(it == mix->pairs_per_layer.end() ? 0 : it->second));
            w.end_object();
        }
        w.end_array();
        w.key("pairs"); w.value(static_cast<uint64_t>(mix->pairs.size()));
        w.key("unselected"); w.value(mix->unselected);
        w.key("parallel"); w.value(mix->parallel);
        w.end_object();
    }
    w.key("signed"); w.value(systems::signed_weights_name(cfg.signed_weights));
    w.key("negative_relations"); w.value(r.negative_arcs);
    w.key("modularity");
    if (r.defined) w.value(static_cast<double>(r.modularity));
    else w.null_value();
    w.key("achieved_gain");
    if (r.defined) w.value(static_cast<double>(r.modularity) - static_cast<double>(r.singleton_modularity));
    else w.null_value();
    w.key("count"); w.value(community_count);
    w.key("levels"); w.value(r.levels);
    w.key("end"); w.value(end);
    w.key("disconnected"); w.value(disconnected);
    // Component splitting (spec Part 13): reported beside the unmodified
    // partition, which stays above for comparison.
    if (text_opt(x, "split", "none") == "components") {
        const auto sp = systems::split_disconnected(walked, part);
        std::vector<uint32_t> full(x.g->num_nodes(), 0);
        uint32_t next = sp.communities;  // a masked row stands alone
        for (uint32_t n = 0; n < full.size(); ++n) full[n] = sp.partition[n] ? *sp.partition[n] : next++;
        const auto q = systems::partition_modularity(walked, full, cfg);
        w.key("split");
        w.begin_object();
        w.key("method"); w.value("components");
        w.key("count"); w.value(sp.communities);
        w.key("split"); w.value(sp.split);
        w.key("modularity");
        if (q) w.value(*q);
        else w.null_value();
        w.key("memberships");
        w.begin_array();
        uint64_t shown = 0;
        for (uint32_t n = 0; n < x.g->num_nodes(); ++n) {
            if (!sp.partition[n]) continue;
            if (shown >= opt.limits.max_rows) break;
            ++shown;
            w.begin_object();
            w.key("passage_id"); w.value(node_key(n));
            w.key("community"); w.value(*sp.partition[n]);
            w.end_object();
        }
        w.end_array();
        w.end_object();
        x.trail.push_back("component split: " + std::to_string(sp.split) + " communit" +
                          (sp.split == 1 ? "y" : "ies") + " cut into connected parts, " +
                          std::to_string(sp.communities) + " in all, modularity " +
                          (q ? util::json_number(*q) : std::string("undefined")));
    }
    if (!sweep.empty()) {
        w.key("resolution_sweep");
        w.begin_array();
        for (const auto& row : sweep) {
            w.begin_object();
            w.key("resolution"); w.value(row.resolution);
            w.key("count"); w.value(row.count);
            w.key("modularity");
            if (row.modularity) w.value(*row.modularity);
            else w.null_value();
            w.key("levels"); w.value(row.levels);
            w.key("disconnected"); w.value(row.disconnected);
            w.key("ari"); w.value(row.ari);
            w.key("nmi"); w.value(row.nmi);
            w.end_object();
        }
        w.end_array();
    }
    if (stability) {
        const auto stat = [&](const char* key, const std::vector<double>& v) {
            w.key(key);
            w.begin_object();
            double sum = 0, lo = 1;
            for (const auto d : v) {
                sum += d;
                lo = std::min(lo, d);
            }
            w.key("mean"); w.value(v.empty() ? 1.0 : sum / static_cast<double>(v.size()));
            w.key("min"); w.value(lo);
            w.end_object();
        };
        w.key("stability");
        w.begin_object();
        w.key("seeds");
        w.begin_array();
        for (const auto sd : seed_list) w.value(sd);
        w.end_array();
        stat("ari", stability->ari);
        stat("nmi", stability->nmi);
        w.key("threshold"); w.value(threshold);
        w.key("unstable"); w.value(unstable);
        w.key("communities");
        w.begin_array();
        for (std::size_t c = 0; c < stability->size.size(); ++c) {
            w.begin_object();
            w.key("community"); w.value(static_cast<uint64_t>(c));
            w.key("size"); w.value(stability->size[c]);
            w.key("jaccard_mean"); w.value(stability->jaccard_mean[c]);
            w.key("jaccard_min"); w.value(stability->jaccard_min[c]);
            w.key("unstable"); w.value(is_unstable(stability->jaccard_mean[c]));
            w.end_object();
        }
        w.end_array();
        w.end_object();
    }
    w.key("memberships");
    w.begin_array();
    uint64_t total = 0, listed = 0;
    for (uint32_t n = 0; n < x.g->num_nodes() && n < r.community_ids.size(); ++n) {
        if (x.masked.count(n)) continue;
        ++total;
        if (listed >= opt.limits.max_rows) continue;
        ++listed;
        w.begin_object();
        w.key("passage_id"); w.value(node_key(n));
        w.key("community"); w.value(labels[n]);
        w.end_object();
    }
    w.end_array();
    w.key("total"); w.value(total);
    w.end_object();
    if (listed < total) partial(x, "ROWS_CUT: " + std::to_string(listed) + " of " + std::to_string(total) + " memberships listed (max_rows)");
    x.result = w.take();
    x.out.variant = "communities";
    x.out.labels = std::move(labels);
    x.text << "  " << community_count << " communities, modularity "
           << (r.defined ? util::json_number(static_cast<double>(r.modularity)) : std::string("undefined")) << "\n";
    return {};
}

/// The formula of a built-in MAPPER lens, reported with its result.
static std::string mapper_lens_formula(const std::string& lens, const std::string& time_field,
                                       const std::string& query) {
    if (lens == "time")
        return "declared event time of metadata field " + util::json_quote(time_field) +
               " in days since 1970-01-01T00:00:00Z: an ISO 8601 date (midnight UTC) or date-time with Z or an "
               "offset, or a number taken as days; anything else, or a time without a zone, is unmeasurable";
    if (lens == "disagreement")
        return "weighted RMS residual of the identity sheaf on stored vectors, sqrt(sum w |F(u) - F(v)|^2 / sum w) "
               "over the node's relations (CONSISTENCY node_scores); no valid weight is unmeasurable";
    if (lens == "relevance")
        return "cosine similarity of the passage vector to the embedded query " + util::json_quote(query) +
               ", frozen for this run; a passage without a vector is unmeasurable";
    if (lens == "eccentricity")
        return "largest finite hop distance from the node within its reach / the largest over all nodes";
    if (lens == "density")
        return "pairs of distinct neighbors joined either way / (d (d - 1) / 2), d the distinct neighbors "
               "joined either way; fewer than two neighbors is unmeasurable";
    if (lens == "component")
        return "index of the node's reach class in row order / (classes - 1), reach following relations as stored";
    return "degree / largest degree";
}

/// Membership triples a MAPPER nerve examines by default (max_triples).
constexpr uint64_t kNerveTriples = 1'000'000;

std::expected<void, Failure> Session::Impl::exec_mapper(Exec& x) {
    if (auto r = pin_view(x, false); !r) return r;
    const core::Graph& g = *x.g;
    // One visibility rule for the summary, the sweep and the nerve.
    const auto visible = [&x](uint32_t n) { return x.masked.count(n) == 0; };
    const std::string lens_name = text_opt(x, "lens", "degree");
    const auto make_lens = [&](const std::string& name) -> std::expected<systems::LensFunction, Failure> {
        if (name == "eccentricity") {
            core::StopReason stopped = core::StopReason::None;
            auto l = systems::make_eccentricity_lens(g, x.control, &stopped);
            if (stopped != core::StopReason::None) return std::unexpected(stop_failure(stopped, "MAPPER"));
            return l;
        }
        if (name == "density") return systems::make_density_lens(g);
        if (name == "component") return systems::make_component_lens(g);
        const auto table = [](std::vector<float> v) -> systems::LensFunction {
            return [v = std::move(v)](uint32_t n) {
                return n < v.size() ? v[n] : std::numeric_limits<float>::quiet_NaN();
            };
        };
        const float nan = std::numeric_limits<float>::quiet_NaN();
        auto& ctx = s.executor_context();
        if (name == "time") {
            // Spec Part 13: declared event time projected to a numeric interval.
            if (!ctx.get_metadata) return std::unexpected(fail("UNAVAILABLE", "MAPPER lens=time: this session reads no metadata"));
            const std::string field = text_opt(x, "time_field", "");
            std::vector<float> v(g.num_nodes(), nan);
            for (uint32_t n = 0; n < g.num_nodes(); ++n) {
                const std::string blob = ctx.get_metadata(n);
                if (blob.empty()) continue;
                const auto mv = metadata_value(blob, field);
                if (!mv) continue;
                std::optional<double> days;
                if (const auto* i = std::get_if<int64_t>(&*mv)) days = static_cast<double>(*i);
                else if (const auto* d = std::get_if<double>(&*mv)) days = *d;
                else days = systems::parse_event_time_days(std::get<std::string>(*mv));
                if (days && std::isfinite(*days)) v[n] = static_cast<float>(*days);
            }
            return table(std::move(v));
        }
        if (name == "disagreement") {
            // Spec Part 13: residual under a named relation model, here the
            // identity sheaf on stored vectors (CONSISTENCY's node score).
            if (s.embed_dim() == 0) return std::unexpected(fail("UNAVAILABLE", "MAPPER lens=disagreement: no stored vectors"));
            systems::SheafConfig sc;
            sc.control = x.control;
            const auto res = systems::compute_consistency(
                [this](uint32_t n) { return s.get_node_vector(n); },
                [&g](uint32_t n) {
                    std::vector<std::pair<uint32_t, float>> out;
                    if (n < g.num_nodes())
                        for (const auto& e : g.neighbors(n)) out.emplace_back(e.target, e.weight);
                    return out;
                },
                g.num_nodes(), s.embed_dim(), sc);
            if (res.stop_reason != core::StopReason::None) return std::unexpected(stop_failure(res.stop_reason, "MAPPER"));
            std::vector<float> v(g.num_nodes(), nan);
            for (const auto& nc : res.node_scores)
                if (nc.node_id < v.size()) v[nc.node_id] = nc.rms;
            return table(std::move(v));
        }
        if (name == "relevance") {
            // Spec Part 13: a frozen per-passage score for one question.
            if (!ctx.embed_text || ctx.embed_dim == 0 || s.embed_dim() != ctx.embed_dim)
                return std::unexpected(fail("UNAVAILABLE", "MAPPER lens=relevance: no query encoder matching the stored vectors"));
            std::vector<float> q(ctx.embed_dim, 0.0f);
            if (!ctx.embed_text(text_opt(x, "query", ""), q))
                return std::unexpected(fail("UNAVAILABLE", "MAPPER lens=relevance: the encoder failed on the query text"));
            std::vector<float> v(g.num_nodes(), nan);
            for (uint32_t n = 0; n < g.num_nodes(); ++n)
                if (const float* p = s.get_node_vector(n))
                    v[n] = 1.0f - core::simd::distance_cosine(p, q.data(), q.size());
            return table(std::move(v));
        }
        return systems::make_degree_lens(g);
    };
    auto made = make_lens(lens_name);
    if (!made) return std::unexpected(made.error());
    const systems::LensFunction lens = *made;
    systems::MapperConfig cfg;
    cfg.num_intervals = static_cast<uint32_t>(uint_opt(x, "intervals", 8));
    cfg.overlap = static_cast<float>(option(x, "overlap") ? option(x, "overlap")->number : 0.3);
    // Point mode (spec Part 13): eps_distance over stored vectors; graph
    // mode: min_affinity over relations. Naming both is ambiguous.
    const auto* eps = option(x, "eps_distance");
    const bool points = eps && eps->explicit_value;
    if (points) {
        if (const auto* a = option(x, "min_affinity"); a && a->explicit_value)
            return std::unexpected(fail("INVALID_INPUT", "eps_distance (point mode) and min_affinity (graph mode) "
                                                         "cannot both be given"));
        if (s.embed_dim() == 0) return std::unexpected(fail("UNAVAILABLE", "point mode needs stored vectors"));
        cfg.point_vector = [this](uint32_t n) { return s.get_node_vector(n); };
        cfg.point_dim = s.embed_dim();
        cfg.dbscan.epsilon = static_cast<float>(eps->number);
    } else {
        cfg.dbscan.epsilon = static_cast<float>(option(x, "min_affinity") ? option(x, "min_affinity")->number : 0.5);
    }
    cfg.dbscan.min_points = static_cast<uint32_t>(uint_opt(x, "min_pts", 3));
    cfg.control = x.control;
    auto m = std::make_shared<systems::MapperResult>(systems::Mapper(cfg).compute(g, lens));
    if (m->stop_reason != core::StopReason::None) return std::unexpected(stop_failure(m->stop_reason, "MAPPER"));
    x.trail.push_back("cover of " + std::to_string(cfg.num_intervals) + " intervals, overlap " +
                      util::json_number(static_cast<double>(cfg.overlap)) +
                      (points ? "; stored vectors within L2 distance " : "; relations of affinity at least ") +
                      util::json_number(static_cast<double>(cfg.dbscan.epsilon)) + " join a cluster, cores of " +
                      std::to_string(cfg.dbscan.min_points));
    JsonWriter w;
    w.begin_object();
    w.key("kind"); w.value("mapper");
    w.key("lens"); w.value(lens_name);
    // Spec Part 13: the lens formula and its normalization domain travel
    // with the result, and so do the nodes the lens cannot measure.
    w.key("lens_formula"); w.value(mapper_lens_formula(lens_name, text_opt(x, "time_field", ""), text_opt(x, "query", "")));
    w.key("lens_domain");
    if (m->intervals.empty()) w.null_value();
    else {
        w.begin_array();
        w.value(static_cast<double>(m->intervals.front().first));
        w.value(static_cast<double>(m->intervals.back().second));
        w.end_array();
    }
    w.key("lens_excluded");
    w.begin_array();
    for (const auto n : m->lens_excluded)
        if (visible(n)) w.value(node_key(n));
    w.end_array();
    w.key("intervals"); w.value(cfg.num_intervals);
    w.key("overlap"); w.value(static_cast<double>(cfg.overlap));
    w.key("clustering"); w.value(points ? "points" : "graph");
    w.key("min_affinity");
    if (points) w.null_value();
    else w.value(static_cast<double>(cfg.dbscan.epsilon));
    w.key("eps_distance");
    if (points) w.value(static_cast<double>(cfg.dbscan.epsilon));
    else w.null_value();
    w.key("min_pts"); w.value(cfg.dbscan.min_points);
    w.key("clusters");
    w.begin_array();
    uint64_t total = 0, listed = 0;
    for (std::size_t i = 0; i < m->nodes.size(); ++i) {
        const auto& rn = m->nodes[i];
        w.begin_object();
        w.key("id"); w.value(static_cast<uint64_t>(i));
        w.key("cell"); w.value(rn.interval_index);
        w.key("center"); w.value(static_cast<double>(rn.interval_center));
        w.key("members");
        w.begin_array();
        for (const auto n : rn.members) {
            if (x.masked.count(n)) continue;
            ++total;
            if (listed >= opt.limits.max_rows) continue;
            ++listed;
            w.value(node_key(n));
        }
        w.end_array();
        w.end_object();
    }
    w.end_array();
    w.key("links");
    w.begin_array();
    std::set<std::pair<uint32_t, uint32_t>> links;
    m->reeb_graph.for_each_edge([&](uint32_t u, const core::HalfEdge& e) {
        if (u != e.target) links.insert({std::min(u, e.target), std::max(u, e.target)});
    });
    for (const auto& [u, v] : links) {
        w.begin_array();
        w.value(u);
        w.value(v);
        w.end_array();
    }
    w.end_array();
    // The nerve by inverted memberships (spec Part 13): overlap count and
    // Jaccard per linked pair, and a 2-simplex only for a common point.
    const uint64_t max_triples = uint_opt(x, "max_triples", kNerveTriples);
    const auto nerve = systems::mapper_nerve(*m, visible, max_triples);
    w.key("overlaps");
    w.begin_array();
    for (const auto& l : nerve.links) {
        w.begin_object();
        w.key("clusters");
        w.begin_array();
        w.value(l.a);
        w.value(l.b);
        w.end_array();
        w.key("shared"); w.value(l.shared);
        w.key("jaccard"); w.value(l.jaccard);
        w.end_object();
    }
    w.end_array();
    w.key("simplices");
    w.begin_object();
    w.key("triangles");
    w.begin_array();
    for (const auto& t : nerve.triangles) {
        w.begin_object();
        w.key("clusters");
        w.begin_array();
        w.value(t.a);
        w.value(t.b);
        w.value(t.c);
        w.end_array();
        w.key("shared"); w.value(t.shared);
        w.end_object();
    }
    w.end_array();
    w.key("hollow_triples");
    if (nerve.complete) w.value(nerve.hollow_triples);
    else w.null_value();
    w.key("complete"); w.value(nerve.complete);
    w.end_object();
    // Border points reached from several clusters' cores (spec Part 13):
    // each joined the smallest key; the others are listed.
    // Point mode: nodes with no stored vector are left out, and listed.
    w.key("unmeasured");
    w.begin_array();
    for (const auto n : m->unmeasured)
        if (visible(n)) w.value(node_key(n));
    w.end_array();
    w.key("border_alternatives");
    w.begin_array();
    uint64_t borders = 0;
    for (const auto& b : m->border_alternatives) {
        if (!visible(b.node)) continue;
        ++borders;
        w.begin_object();
        w.key("node"); w.value(node_key(b.node));
        w.key("cluster"); w.value(b.cluster);
        w.key("alternatives");
        w.begin_array();
        for (const auto a : b.alternatives) w.value(a);
        w.end_array();
        w.end_object();
    }
    w.end_array();
    if (borders > 0)
        x.trail.push_back(std::to_string(borders) +
                          " border point(s) reachable from several clusters joined the smallest core key");
    if (!nerve.complete)
        partial(x, "NERVE_TRUNCATED: more than " + std::to_string(max_triples) +
                       " membership triples; the triangles listed are a lower bound");
    if (nerve.hollow_triples > 0)
        x.trail.push_back(std::to_string(nerve.hollow_triples) +
                          " triple(s) of clusters overlap pairwise with no common point: left unfilled");
    std::set<uint32_t> noise(m->noise_points.begin(), m->noise_points.end());
    w.key("noise");
    w.begin_array();
    for (const auto n : noise)
        if (!x.masked.count(n)) w.value(node_key(n));
    w.end_array();
    w.key("unassigned");
    w.begin_array();
    for (const auto n : m->unassigned)
        if (!x.masked.count(n) && !noise.count(n)) w.value(node_key(n));
    w.end_array();
    w.key("members_total"); w.value(total);
    // STR-02: what the cover did with the points (visible ones only).
    const auto write_summary = [&w](const systems::MapperSummary& s) {
        w.begin_object();
        w.key("points"); w.value(s.points);
        w.key("assigned"); w.value(s.assigned);
        w.key("assigned_fraction"); w.value(s.assigned_fraction);
        w.key("noise_only"); w.value(s.noise_only);
        w.key("unassigned"); w.value(s.unassigned);
        w.key("lens_excluded"); w.value(s.lens_excluded);
        w.key("mean_memberships"); w.value(s.mean_memberships);
        w.key("max_memberships"); w.value(s.max_memberships);
        w.key("multi_member"); w.value(s.multi_member);
        w.key("cells"); w.value(s.cells);
        w.key("empty_cells"); w.value(s.empty_cells);
        w.key("clusters"); w.value(s.clusters);
        w.key("components"); w.value(s.components);
        w.key("isolated_clusters"); w.value(s.isolated_clusters);
        w.end_object();
    };
    w.key("summary");
    write_summary(systems::summarize(*m, visible));
    // STR-02 sweeps: the same cover under other overlaps and lenses, each
    // summarized and compared with this one by co-membership (lossless:
    // the Jaccard index of the point pairs sharing a cluster).
    if (option(x, "overlaps") || option(x, "lenses")) {
        const auto split = [](const std::string& t) {
            std::vector<std::string> out;
            std::stringstream in(t);
            for (std::string p; std::getline(in, p, '|');) out.push_back(p);
            return out;
        };
        const std::vector<std::string> lenses =
            option(x, "lenses") ? split(text_opt(x, "lenses")) : std::vector<std::string>{lens_name};
        std::vector<double> overlaps;
        if (option(x, "overlaps"))
            for (const auto& p : split(text_opt(x, "overlaps"))) overlaps.push_back(std::strtod(p.c_str(), nullptr));
        else
            overlaps.push_back(static_cast<double>(cfg.overlap));
        constexpr uint64_t kMaxPairs = 5000000;
        w.key("sweep");
        w.begin_array();
        for (const auto& ln : lenses) {
            auto l = ln == lens_name ? std::expected<systems::LensFunction, Failure>(lens) : make_lens(ln);
            if (!l) return std::unexpected(l.error());
            for (const double ov : overlaps) {
                if (x.control.check() != core::StopReason::None)
                    return std::unexpected(stop_failure(x.control.check(), "MAPPER"));
                systems::MapperConfig c = cfg;
                c.overlap = static_cast<float>(ov);
                const bool base = ln == lens_name && c.overlap == cfg.overlap;
                const auto r = base ? m : std::make_shared<systems::MapperResult>(systems::Mapper(c).compute(g, *l));
                if (r->stop_reason != core::StopReason::None) return std::unexpected(stop_failure(r->stop_reason, "MAPPER"));
                w.begin_object();
                w.key("lens"); w.value(ln);
                w.key("overlap"); w.value(static_cast<double>(c.overlap));
                w.key("base"); w.value(base);
                w.key("summary");
                write_summary(systems::summarize(*r, visible));
                w.key("co_membership_with_base");
                if (const auto j = base ? std::optional<double>(1.0) : systems::co_membership_jaccard(*m, *r, visible, kMaxPairs))
                    w.value(*j);
                else
                    w.null_value();
                w.end_object();
            }
        }
        w.end_array();
        x.trail.push_back("sweep: " + std::to_string(lenses.size() * overlaps.size()) +
                          " settings, each compared with this cover by the Jaccard index of the point pairs sharing a "
                          "cluster (null when neither has a pair, or past " + std::to_string(kMaxPairs) + " pairs)");
    }
    w.end_object();
    if (listed < total) partial(x, "ROWS_CUT: " + std::to_string(listed) + " of " + std::to_string(total) + " memberships listed (max_rows)");
    x.result = w.take();
    x.out.variant = "mapper";
    x.text << "  " << m->nodes.size() << " clusters, " << links.size() << " links, " << noise.size() << " noise\n";
    x.out.mapper = std::move(m);
    return {};
}

std::expected<void, Failure> Session::Impl::exec_consistency(Exec& x) {
    if (auto r = pin_view(x, false); !r) return r;
    const core::Graph& g = *x.g;
    const std::string mode = text_opt(x, "mode", "identity");
    const bool metadata = mode == "metadata";
    const bool coordinates = mode == "coordinates";
    const bool units = mode == "units";
    const std::string quantity_field = text_opt(x, "field", "");
    auto& ctx = s.executor_context();
    const systems::RestrictionSpec* map = nullptr;
    std::string map_name;
    if (coordinates) {
        const auto* m = option(x, "maps");
        map_name = m ? m->text : std::string();
        const auto it = opt.restriction_maps.find(map_name);
        if (it == opt.restriction_maps.end())
            return std::unexpected(fail("UNDEFINED_NAME", "no restriction map named \"" + map_name +
                                                              "\" is bound to this session",
                                        m ? std::optional(m->span) : std::nullopt));
        map = &it->second;
    }
    if (!metadata && !units && s.embed_dim() == 0)
        return std::unexpected(fail("UNAVAILABLE", "no stored vectors to compare"));
    if ((metadata || units) && !ctx.get_metadata)
        return std::unexpected(fail("UNAVAILABLE", "this session reads no metadata"));
    systems::SheafConfig cfg;
    cfg.mode = metadata ? systems::SheafMode::Metadata : systems::SheafMode::Embedding;
    if (map) {
        cfg.restriction = *map;
        cfg.restriction.kind = systems::RestrictionSpec::Kind::Coordinates;
        if (!cfg.restriction.valid(s.embed_dim()))
            return std::unexpected(fail("INVALID_INPUT",
                                        "restriction map " + map_name + " does not fit stalks of dimension " +
                                            std::to_string(s.embed_dim()) +
                                            ": it needs coordinates below the dimension, equal source and target "
                                            "lengths and finite weights",
                                        option(x, "maps")->span));
    }
    if (const auto* t = option(x, "threshold"); t && t->explicit_value) cfg.threshold = static_cast<float>(t->number);
    cfg.control = x.control;
    const auto neighbors = [&g](uint32_t n) {
        std::vector<std::pair<uint32_t, float>> out;
        if (n < g.num_nodes())
            for (const auto& e : g.neighbors(n)) out.emplace_back(e.target, e.weight);
        return out;
    };
    // A masked row holds no metadata: it adds no field, value or row.
    const auto blob = [&ctx, &x](uint32_t n) {
        return ctx.get_metadata && !x.masked.count(n) ? ctx.get_metadata(n) : std::string();
    };
    systems::UnitFieldReport quantity;
    const auto result =
        units
            ? systems::compute_unit_consistency(
                  // Spec STR-03, unit-aware typed maps: "3000 ms" as written,
                  // or a number with its unit in <field>_unit.
                  [&](uint32_t n, bool* present) -> std::optional<systems::Quantity> {
                      const std::string b = blob(n);
                      if (b.empty()) return std::nullopt;
                      const auto v = metadata_value(b, quantity_field);
                      if (!v) return std::nullopt;
                      *present = true;
                      if (const auto* text = std::get_if<std::string>(&*v)) return systems::parse_quantity(*text);
                      const double number = std::holds_alternative<int64_t>(*v)
                                                ? static_cast<double>(std::get<int64_t>(*v))
                                                : std::get<double>(*v);
                      const auto unit = metadata_value(b, quantity_field + "_unit");
                      if (!unit || !std::holds_alternative<std::string>(*unit)) return std::nullopt;
                      return systems::make_quantity(number, std::get<std::string>(*unit));
                  },
                  neighbors, g.num_nodes(), quantity_field,
                  option(x, "threshold") && option(x, "threshold")->explicit_value ? option(x, "threshold")->number : 0.0,
                  x.control, &quantity)
            : systems::compute_consistency([this](uint32_t n) { return s.get_node_vector(n); }, neighbors,
                                           g.num_nodes(), s.embed_dim(), cfg, blob, nullptr);
    if (result.stop_reason != core::StopReason::None) return std::unexpected(stop_failure(result.stop_reason, "CONSISTENCY"));
    if (!result.error.empty()) return std::unexpected(fail("INVALID_INPUT", result.error));
    x.trail.push_back(std::string("stalks: ") +
                      (metadata ? "metadata fields over Z2"
                       : units  ? "quantities of field " + quantity_field + ", each end scaled into the canonical unit "
                                                                         "of its dimension"
                                : coordinates ? "stored vectors, coordinate map " + map_name + " (" +
                                                    std::to_string(map->source_indices.size()) + " compared coordinates)"
                                              : "stored vectors, identity maps") +
                      "; rank by " + result.rank_method);
    const auto nn = [](float v) { return std::isfinite(v) ? std::max(0.0, static_cast<double>(v)) : 0.0; };
    JsonWriter w;
    w.begin_object();
    w.key("kind"); w.value("consistency");
    w.key("mode"); w.value(mode);
    w.key("field"); w.value(result.field.empty() ? std::string(metadata ? "Z2" : "real") : result.field);
    // STR-03: the base space and the normalization the stalks were compared under.
    w.key("base_space"); w.value("graph: passages as vertices, relations as edges, no faces");
    w.key("normalization");
    w.value(metadata ? "none: exact equality per shared field, numbers by value, text and booleans by bytes"
            : units    ? "unit conversion: each value multiplied by its unit's exact factor into the canonical unit"
            : coordinates ? "none: the selected coordinates as stored, scaled by the map's weights"
                          : "none: stored vectors as stored");
    w.key("units");
    w.value(metadata ? "fields that disagree on a relation"
            : units    ? "absolute difference in " +
                          (quantity.canonical_unit.empty() ? std::string("the canonical unit") : quantity.canonical_unit)
            : coordinates ? "Euclidean norm of the weighted difference of the selected coordinates"
                          : "Euclidean norm of the difference of stored vectors");
    w.key("threshold");
    if (metadata) w.null_value();
    else w.value(nn(result.threshold_used));
    w.key("nodes"); w.value(result.num_nodes());
    w.key("relations"); w.value(result.total_edges);
    w.key("active_rows"); w.value(result.active_rows);
    w.key("flagged");
    w.begin_array();
    for (const auto n : result.flagged_nodes)
        if (!x.masked.count(n)) w.value(node_key(n));
    w.end_array();
    w.key("inconsistent_relations"); w.value(result.inconsistent_edges);
    w.key("residual");
    w.begin_object();
    w.key("mean"); w.value(nn(result.mean_delta));
    w.key("median"); w.value(nn(result.median_delta));
    w.key("max"); w.value(nn(result.max_delta));
    w.key("frobenius"); w.value(nn(result.global_frobenius));
    w.end_object();
    w.key("h1_dimension"); w.value(result.h1_dimension);
    w.key("rank_method"); w.value(result.rank_method);
    // The engine counts two different things under one name: in metadata
    // mode the components with no disagreeing relation, in identity mode
    // the components of the subgraph of relations within the threshold
    // (which can outnumber the components of the graph).
    w.key("components");
    w.begin_object();
    w.key("total"); w.value(result.total_components);
    w.key("without_inconsistency");
    if (metadata) w.value(result.consistent_components);
    else w.null_value();
    w.key("of_consistent_relations");
    if (metadata) w.null_value();
    else w.value(result.consistent_components);
    w.end_object();
    w.key("worst");
    w.begin_array();
    for (const auto& e : result.worst_edges) {
        w.begin_object();
        w.key("src"); w.value(node_key(e.source));
        w.key("dst"); w.value(node_key(e.target));
        w.key("residual"); w.value(nn(e.delta));
        w.end_object();
    }
    w.end_array();
    // Spec Part 13: every relation once whichever way it points, what was
    // left out, and per node the weighted RMS residual (null without valid
    // weight) beside the legacy unweighted mean.
    w.key("evaluated_relations"); w.value(result.evaluated_relations);
    w.key("excluded_relations"); w.value(result.excluded_relations);
    {
        std::vector<const systems::NodeConsistency*> scored;
        uint64_t unscored = 0;
        for (const auto& nc : result.node_scores) {
            if (x.masked.count(nc.node_id)) continue;
            if (std::isnan(nc.rms)) ++unscored;
            else scored.push_back(&nc);
        }
        std::stable_sort(scored.begin(), scored.end(), [](const auto* a, const auto* b) {
            return a->rms != b->rms ? a->rms > b->rms : a->node_id < b->node_id;
        });
        w.key("node_scores");
        w.begin_object();
        w.key("score"); w.value("weighted_rms");
        w.key("scored"); w.value(static_cast<uint64_t>(scored.size()));
        w.key("unscored"); w.value(unscored);
        w.key("highest");
        w.begin_array();
        for (std::size_t i = 0; i < scored.size() && i < 10; ++i) {
            const auto& nc = *scored[i];
            w.begin_object();
            w.key("passage_id"); w.value(node_key(nc.node_id));
            w.key("rms"); w.value(static_cast<double>(nc.rms));
            w.key("mean_norm"); w.value(static_cast<double>(nc.score));
            w.key("relations"); w.value(nc.degree);
            w.key("weight"); w.value(nc.valid_weight);
            w.end_object();
        }
        w.end_array();
        w.end_object();
    }
    w.key("parity_classes"); w.value(result.parity_classes);
    w.key("parity_fields");
    w.begin_array();
    for (const auto& f : result.parity_fields) w.value(f);
    w.end_array();
    w.key("skipped_fields");
    w.begin_array();
    for (const auto& f : result.skipped_fields) w.value(f);
    w.end_array();
    // Spec Part 13, "Metadata caveat": per field its coverage, cardinality,
    // structural dimension and parity, a witness relation closing an odd
    // cycle, and whether a binary disagreement bit misreads its values.
    w.key("metadata_fields");
    w.begin_array();
    uint64_t active = 0;
    for (uint32_t n = 0; n < g.num_nodes(); ++n) active += x.masked.count(n) ? 0u : 1u;
    for (const auto& f : result.metadata_field_reports) {
        w.begin_object();
        w.key("field"); w.value(f.field);
        w.key("rows"); w.value(f.rows);
        w.key("coverage");
        if (active > 0) w.value(static_cast<double>(f.rows) / static_cast<double>(active));
        else w.null_value();
        w.key("relations"); w.value(f.relations);
        w.key("cardinality"); w.value(f.cardinality);
        w.key("dimension"); w.value(f.dimension);
        w.key("parity_classes"); w.value(f.parity_classes);
        w.key("binary_encoding_mismatch"); w.value(f.binary_encoding_mismatch);
        w.key("witness");
        if (f.witness) {
            w.begin_object();
            w.key("src"); w.value(node_key(f.witness->first));
            w.key("dst"); w.value(node_key(f.witness->second));
            w.end_object();
        } else {
            w.null_value();
        }
        w.end_object();
        if (f.binary_encoding_mismatch)
            x.warnings.push_back("BINARY_ENCODING_MISMATCH: field " + f.field + " takes " +
                                 std::to_string(f.cardinality) +
                                 " values; an odd cycle of disagreements says it varies around the cycle, "
                                 "not that it contradicts itself");
    }
    w.end_array();
    if (metadata)
        x.trail.push_back("metadata basis: a Z2 spanning forest per field, relations taken in ascending "
                          "(lower row, higher row) order; a witness is the first relation closing an odd cycle");
    // STR-03: the selected coordinates of the map in use.
    w.key("coordinates");
    if (map) {
        const auto& src = map->source_indices;
        const auto& tgt = map->target_indices.empty() ? src : map->target_indices;
        w.begin_object();
        w.key("map"); w.value(map_name);
        w.key("source");
        w.begin_array();
        for (const auto i : src) w.value(i);
        w.end_array();
        w.key("target");
        w.begin_array();
        for (const auto i : tgt) w.value(i);
        w.end_array();
        w.key("weights");
        w.begin_array();
        for (std::size_t i = 0; i < src.size(); ++i)
            w.value(map->weights.empty() ? 1.0 : static_cast<double>(map->weights[i]));
        w.end_array();
        w.end_object();
    } else {
        w.null_value();
    }
    // STR-03, unit-aware typed maps: how the field read as quantities.
    w.key("quantity");
    if (units) {
        w.begin_object();
        w.key("field"); w.value(quantity.field);
        w.key("dimension");
        if (quantity.dimension.empty()) w.null_value();
        else w.value(quantity.dimension);
        w.key("canonical_unit");
        if (quantity.canonical_unit.empty()) w.null_value();
        else w.value(quantity.canonical_unit);
        w.key("rows"); w.value(quantity.rows);
        w.key("unparsed"); w.value(quantity.unparsed);
        w.key("compared"); w.value(quantity.compared);
        w.key("incomparable"); w.value(quantity.incomparable);
        w.end_object();
        if (quantity.incomparable > 0)
            x.warnings.push_back("INCOMPARABLE_UNITS: " + std::to_string(quantity.incomparable) +
                                 " relation(s) join quantities of different dimensions and were not compared");
    } else {
        w.null_value();
    }
    w.end_object();
    x.result = w.take();
    x.out.variant = "consistency";
    x.text << "  " << result.total_edges << " relations, " << result.inconsistent_edges << " above the threshold, "
           << result.flagged_nodes.size() << " rows flagged\n";
    return {};
}

std::expected<void, Failure> Session::Impl::exec_stats(Exec& x) {
    if (auto r = pin_view(x, false); !r) return r;
    const bool graph = text_opt(x, "scope", "available") == "graph";
    const core::Graph& g = *x.g;
    std::map<std::string, uint64_t> by_type;
    uint64_t relations = 0, overlay = 0;
    g.for_each_edge([&](uint32_t u, const core::HalfEdge& e) {
        if (!lists_arc(g, u, e)) return;
        ++relations;
        ++by_type[relation_name(e.type)];
        if (e.type == core::EdgeType::Hallucinated && !has_arc(*base, u, e.target, e.type)) ++overlay;
    });
    const uint64_t visible = g.num_nodes() - x.masked.size();
    JsonWriter w;
    w.begin_object();
    w.key("kind"); w.value("stats");
    w.key("scope"); w.value(graph ? "graph" : "available");
    w.key("branch"); w.value(x.branch);
    w.key("rows"); w.value(static_cast<uint64_t>(s.live_entities().size()));
    w.key("generation"); w.value(generation);
    w.key("nodes"); w.value(visible);
    w.key("relations"); w.value(relations);
    w.key("by_type");
    w.begin_object();
    for (const auto& [t, c] : by_type) {
        w.key(t);
        w.value(c);
    }
    w.end_object();
    w.key("overlay"); w.value(overlay);
    w.key("masked_rows"); w.value(static_cast<uint64_t>(x.masked.size()));
    w.key("degree");
    if (graph && visible > 0) {
        uint32_t lo = UINT32_MAX, hi = 0;
        double sum = 0;
        for (uint32_t n = 0; n < g.num_nodes(); ++n) {
            if (x.masked.count(n)) continue;
            const uint32_t d = g.degree(n);
            lo = std::min(lo, d);
            hi = std::max(hi, d);
            sum += d;
        }
        w.begin_object();
        w.key("min"); w.value(lo);
        w.key("max"); w.value(hi);
        w.key("mean"); w.value(sum / static_cast<double>(visible));
        w.end_object();
    } else {
        w.null_value();
    }
    w.key("families"); w.value(families.families);
    w.key("unknown_family_rows"); w.value(families.unknown);
    w.key("named_results"); w.value(static_cast<uint64_t>(named.size()));
    w.key("branches"); w.value(static_cast<uint64_t>(exp->branches().size()));
    // Spec Part 10 monitors: diagnostics of this graph and, on a branch,
    // the signals of its change against the base. Each is a hypothesis.
    w.key("monitors");
    if (graph) {
        const auto fam = [this](uint32_t n) { return family_of(n); };
        const auto now = systems::graph_monitors(g, fam, [&x](uint32_t n) { return x.masked.count(n) > 0; });
        std::optional<systems::GraphMonitors> against;
        if (x.branch != systems::kBaseBranch && base) against = systems::graph_monitors(*base, fam);
        const auto put = [&w](const systems::GraphMonitors& m) {
            w.begin_object();
            w.key("nodes"); w.value(m.nodes);
            w.key("relations"); w.value(m.relations);
            w.key("density"); w.value(m.density);
            w.key("isolates"); w.value(m.isolates);
            w.key("components"); w.value(m.components);
            w.key("degree_gini"); w.value(m.degree_gini);
            w.key("degree_entropy"); w.value(m.degree_entropy);
            w.key("cross_family_share");
            if (m.cross_family_share) w.value(*m.cross_family_share);
            else w.null_value();
            w.key("nonfinite"); w.value(m.nonfinite);
            w.end_object();
        };
        const auto signals = systems::monitor_signals(now, against);
        w.begin_object();
        w.key("current"); put(now);
        w.key("base");
        if (against) put(*against);
        else w.null_value();
        w.key("signals");
        w.begin_array();
        for (const auto& sgn : signals) {
            w.begin_object();
            w.key("name"); w.value(sgn.name);
            w.key("interpretation"); w.value(sgn.interpretation);
            w.key("response"); w.value(sgn.response);
            w.end_object();
            x.warnings.push_back((sgn.name == "nonfinite_weights" ? "INVARIANT " : "MONITOR ") + sgn.name + ": " +
                                 sgn.interpretation + "; " + sgn.response +
                                 (sgn.name == "nonfinite_weights" ? "" : " (a hypothesis to evaluate, not an intervention)"));
        }
        w.end_array();
        w.end_object();
    } else {
        w.null_value();
    }
    w.end_object();
    x.result = w.take();
    x.out.variant = "stats";
    x.text << "  branch " << x.branch << ": " << visible << " rows, " << relations << " relations (" << overlay
           << " overlay), " << x.masked.size() << " masked\n";
    return {};
}

std::expected<void, Failure> Session::Impl::exec_help(Exec& x) {
    x.view = "current";
    const std::string topic = x.o->topic;
    std::string entry = topic.empty() ? registry_json() : registry_json(topic);
    if (entry.empty()) return std::unexpected(fail("UNDEFINED_NAME", "no statement or table named " + topic, x.o->topic_span));
    JsonWriter w;
    w.begin_object();
    w.key("kind"); w.value("help");
    w.key("topic");
    if (topic.empty()) w.null_value();
    else w.value(topic);
    w.key("entry"); w.raw(entry);
    w.end_object();
    x.result = w.take();
    x.out.variant = "help";
    if (topic.empty()) {
        for (const auto& sp : registry())
            x.text << "  " << sp.syntax << (sp.supported ? "" : "  (not implemented)") << "\n";
    } else if (const auto* sp = find_spec(upper(topic))) {
        x.text << "  " << sp->syntax << "\n  " << sp->doc << "\n";
        for (const auto& o : sp->options)
            x.text << "    " << o.name << " (" << opt_type_name(o.type) << (o.default_value.empty() ? "" : ", default " + o.default_value)
                   << ")" << (o.supported ? "" : " not implemented") << ": " << o.doc << "\n";
    } else if (const auto* f = table_fields(lower(topic))) {
        x.text << "  table " << lower(topic) << ":";
        for (const auto& fs : *f) x.text << " " << fs.name;
        x.text << "\n";
    }
    return {};
}

// ---- SELECT -------------------------------------------------------------------------

namespace {

struct TableRows {
    std::vector<std::string> columns;
    std::vector<std::vector<Cell>> rows;
    std::vector<uint32_t> node;  ///< nodes table: the row's node, for functions
};

Tri compare(const Cell& lhs, const std::string& op0, const Value& v) {
    if (std::holds_alternative<std::monostate>(lhs) || v.kind == Value::Kind::Null) return Tri::Unknown;
    const std::string op = op0 == "<>" ? "!=" : op0;
    auto cmp = [&op](auto a, auto b) {
        if (op == "=") return a == b;
        if (op == "!=") return a != b;
        if (op == "<") return a < b;
        if (op == "<=") return a <= b;
        if (op == ">") return a > b;
        return a >= b;
    };
    if (const auto* d = std::get_if<double>(&lhs)) {
        if (v.kind != Value::Kind::Number) return Tri::False;
        double r = 0;
        const auto p = std::from_chars(v.text.data(), v.text.data() + v.text.size(), r);
        if (p.ec != std::errc{}) return Tri::False;
        return cmp(*d, r) ? Tri::True : Tri::False;
    }
    if (const auto* sv = std::get_if<std::string>(&lhs)) {
        if (v.kind != Value::Kind::String && v.kind != Value::Kind::Name) return Tri::False;
        return cmp(*sv, v.text) ? Tri::True : Tri::False;
    }
    const bool b = std::get<bool>(lhs);
    if (v.kind != Value::Kind::True && v.kind != Value::Kind::False) return Tri::False;
    return cmp(b, v.kind == Value::Kind::True) ? Tri::True : Tri::False;
}

void write_cell(JsonWriter& w, const Cell& c) {
    if (std::holds_alternative<std::monostate>(c)) w.null_value();
    else if (const auto* d = std::get_if<double>(&c)) w.value(*d);
    else if (const auto* s = std::get_if<std::string>(&c)) w.value(*s);
    else w.value(std::get<bool>(c));
}

std::string cell_text(const Cell& c) {
    if (std::holds_alternative<std::monostate>(c)) return "null";
    if (const auto* d = std::get_if<double>(&c)) return util::json_number(*d);
    if (const auto* s = std::get_if<std::string>(&c)) return *s;
    return std::get<bool>(c) ? "true" : "false";
}

}  // namespace

std::expected<void, Failure> Session::Impl::exec_select(Exec& x) {
    if (auto r = pin_view(x, false); !r) return r;
    const core::Graph& g = *x.g;
    const std::string& table = x.o->table;
    TableRows t;
    const std::string head = head_of(x.branch);
    auto current = [&](const std::string& kind) -> std::shared_ptr<const Stored> {
        auto st = latest_of(x.branch, kind);
        if (st && st->head != head) {
            x.warnings.push_back("STALE_IMPLICIT_RESULT: the latest " + kind + " result of branch " + x.branch +
                                 " was computed at another head; name it to use it");
            return nullptr;
        }
        return st;
    };
    if (table == "nodes") {
        t.columns = {"id", "passage_id", "degree", "community"};
        const auto comm = current("communities");
        for (uint32_t n = 0; n < g.num_nodes(); ++n) {
            if (x.masked.count(n)) continue;
            Cell c;
            if (comm && n < comm->labels.size()) c = static_cast<double>(comm->labels[n]);
            // passage_id is a durable passage ID, null for a row without
            // verified lineage (results name such a row by its row: key).
            Cell pid;
            if (const auto k = node_key(n); k.starts_with("passage:")) pid = k;
            t.rows.push_back({static_cast<double>(n), pid, static_cast<double>(g.degree(n)), c});
            t.node.push_back(n);
        }
    } else if (table == "edges") {
        t.columns = {"edge_id", "src", "dst", "layer", "relation", "affinity", "length", "disposition",
                     "rank_out", "rank_in"};
        std::vector<std::tuple<uint32_t, uint32_t, uint8_t, std::vector<Cell>>> rows;
        g.for_each_edge([&](uint32_t u, const core::HalfEdge& e) {
            if (!lists_arc(g, u, e)) return;
            const bool sym = symmetric_arc(g, u, e);
            const bool ov = e.type == core::EdgeType::Hallucinated && !has_arc(*base, u, e.target, e.type);
            // GRA-02: both input ranks of a derived k-NN arc; null where
            // the graph does not know them (a committed store, other layers).
            Cell rank_out, rank_in;
            if (e.type == core::EdgeType::HNSW)
                if (const auto r = s.arc_ranks(u, e.target)) {
                    rank_out = static_cast<double>(r->first);
                    rank_in = static_cast<double>(r->second);
                }
            rows.emplace_back(u, e.target, static_cast<uint8_t>(e.type),
                              std::vector<Cell>{edge_key(u, e.target, e.type, sym), static_cast<double>(u),
                                                static_cast<double>(e.target),
                                                std::string(layer_name(e.type)), relation_name(e.type),
                                                static_cast<double>(e.weight), static_cast<double>(e.length),
                                                std::string(ov ? "overlay" : "evidence"), rank_out, rank_in});
        });
        std::sort(rows.begin(), rows.end(), [](const auto& a, const auto& b) {
            return std::tie(std::get<0>(a), std::get<1>(a), std::get<2>(a)) < std::tie(std::get<0>(b), std::get<1>(b), std::get<2>(b));
        });
        for (auto& r : rows) t.rows.push_back(std::move(std::get<3>(r)));
    } else if (table == "clusters") {
        t.columns = {"id", "size", "cell"};
        if (const auto m = current("mapper"); m && m->mapper)
            for (std::size_t i = 0; i < m->mapper->nodes.size(); ++i) {
                const auto& rn = m->mapper->nodes[i];
                uint64_t size = 0;
                for (const auto n : rn.members) size += x.masked.count(n) ? 0u : 1u;
                t.rows.push_back({static_cast<double>(i), static_cast<double>(size), static_cast<double>(rn.interval_index)});
            }
        else x.warnings.push_back("NO_CURRENT_RESULT: run MAPPER on this branch first");
    } else if (table == "proposals") {
        t.columns = {"id", "src", "dst", "score", "eligible"};
        if (const auto p = current("proposals"); p && p->set)
            for (const auto& pr : p->set->proposals) {
                const auto na = node_of.find(pr.a.entity), nb = node_of.find(pr.b.entity);
                if (na == node_of.end() || nb == node_of.end()) continue;
                t.rows.push_back({pr.id, static_cast<double>(na->second), static_cast<double>(nb->second), pr.score,
                                  pr.eligible()});
            }
        else x.warnings.push_back("NO_CURRENT_RESULT: run PREDICT on this branch first");
    } else {  // evidence
        t.columns = {"id", "kind", "family", "status"};
        for (uint32_t n = 0; n < g.num_nodes(); ++n) {
            Cell fam;
            if (auto f = family_of(n)) fam = *f;
            t.rows.push_back({static_cast<double>(n), std::string("passage"), fam,
                              x.masked.count(n) ? std::string("excluded") : citation_status(n)});
        }
    }
    // WHERE: true rows only; null comparisons are unknown.
    std::function<Tri(const Expr&, std::size_t)> eval = [&](const Expr& e, std::size_t row) -> Tri {
        switch (e.kind) {
        case Expr::Kind::Or: {
            Tri out = Tri::False;
            for (const auto& ch : e.children) {
                const Tri v = eval(*ch, row);
                if (v == Tri::True) return Tri::True;
                if (v == Tri::Unknown) out = Tri::Unknown;
            }
            return out;
        }
        case Expr::Kind::And: {
            Tri out = Tri::True;
            for (const auto& ch : e.children) {
                const Tri v = eval(*ch, row);
                if (v == Tri::False) return Tri::False;
                if (v == Tri::Unknown) out = Tri::Unknown;
            }
            return out;
        }
        case Expr::Kind::Not: return tri_not(eval(*e.children.front(), row));
        case Expr::Kind::Compare: {
            const auto it = std::find(t.columns.begin(), t.columns.end(), lower(e.name));
            if (it == t.columns.end()) return Tri::Unknown;
            return compare(t.rows[row][static_cast<std::size_t>(it - t.columns.begin())], e.op, e.args.front());
        }
        case Expr::Kind::Call: {
            const std::string fn = lower(e.name);
            if (fn == "missing") {
                const auto it = std::find(t.columns.begin(), t.columns.end(), e.args.front().text);
                if (it == t.columns.end()) return Tri::Unknown;
                return std::holds_alternative<std::monostate>(t.rows[row][static_cast<std::size_t>(it - t.columns.begin())])
                           ? Tri::True
                           : Tri::False;
            }
            const uint32_t n = t.node[row];
            if (fn == "isolated") return g.degree(n) == 0 ? Tri::True : Tri::False;
            if (fn == "connected_to") {
                const auto& a = e.args.front();
                auto m = resolve_text(a.text, a.kind == Value::Kind::String, a.span);
                if (!m) return Tri::False;
                for (const auto& h : g.neighbors(n))
                    if (h.target == *m) return Tri::True;
                for (const auto& h : g.neighbors(*m))
                    if (h.target == n) return Tri::True;
                return Tri::False;
            }
            return Tri::Unknown;
        }
        }
        return Tri::Unknown;
    };
    // connected_to(node) with an unknown node is an error, not an empty answer.
    std::function<std::optional<Failure>(const Expr&)> check_refs = [&](const Expr& e) -> std::optional<Failure> {
        for (const auto& ch : e.children)
            if (auto f = check_refs(*ch)) return f;
        if (e.kind == Expr::Kind::Call && lower(e.name) == "connected_to") {
            const auto& a = e.args.front();
            if (auto m = resolve_text(a.text, a.kind == Value::Kind::String, a.span); !m) return m.error();
        }
        return std::nullopt;
    };
    if (x.o->where)
        if (auto f = check_refs(*x.o->where)) return std::unexpected(*f);
    const uint64_t limit = uint_opt(x, "limit", 100);
    JsonWriter w;
    w.begin_object();
    w.key("kind"); w.value("table");
    w.key("table"); w.value(table);
    w.key("columns");
    w.begin_array();
    for (const auto& c : t.columns) w.value(c);
    w.end_array();
    w.key("rows");
    w.begin_array();
    uint64_t total = 0;
    for (std::size_t i = 0; i < t.rows.size(); ++i) {
        if (x.o->where && eval(*x.o->where, i) != Tri::True) continue;
        ++total;
        if (total > limit) continue;
        w.begin_array();
        for (const auto& c : t.rows[i]) write_cell(w, c);
        w.end_array();
        x.text << " ";
        for (const auto& c : t.rows[i]) x.text << " " << cell_text(c);
        x.text << "\n";
    }
    w.end_array();
    w.key("total"); w.value(total);
    w.key("limit"); w.value(limit);
    w.end_object();
    x.result = w.take();
    x.out.variant = "table";
    x.trail.push_back("table " + table + ": " + std::to_string(t.rows.size()) + " rows scanned, " + std::to_string(total) +
                      " matched, limit " + std::to_string(limit));
    return {};
}

std::expected<void, Failure> Session::Impl::run_query(Exec& x) {
    switch (x.o->op) {
    case Op::Search: return exec_search(x);
    case Op::Nearest: return exec_nearest(x);
    case Op::Pathfind: return exec_pathfind(x);
    case Op::Link: return exec_link(x);
    case Op::Predict: return exec_predict(x);
    case Op::Homology: return exec_homology(x);
    case Op::Community: return exec_community(x);
    case Op::Mapper: return exec_mapper(x);
    case Op::Consistency: return exec_consistency(x);
    case Op::Stats: return exec_stats(x);
    case Op::Help: return exec_help(x);
    case Op::Select: return exec_select(x);
    case Op::Explore: return exec_explore(x);
    case Op::Packet: return exec_packet(x);
    case Op::Rerank: return exec_rerank(x);
    }
    return std::unexpected(fail("UNSUPPORTED", std::string(op_name(x.o->op)) + " is not implemented", x.o->span, "plan"));
}

// ============================================================================
// Branch operations, COMPARE and SAVE
// ============================================================================

namespace {

/// PRD-04: what a statement changes and how long the change lasts.
void write_effect(JsonWriter& w, const std::string& object, const std::string& lifetime) {
    w.key("effect");
    w.begin_object();
    w.key("object"); w.value(object);
    w.key("lifetime"); w.value(lifetime);
    w.end_object();
}

constexpr const char* kSessionLifetime =
    "this session, until UNDO or DISCARD; SAVE records the branch as a reproducible experiment; the arena is unchanged";

void write_branch_head(JsonWriter& w, const std::string& action, const std::string& branch, const std::string& active,
                       const std::string& head, bool changed) {
    w.key("kind"); w.value("branch");
    w.key("action"); w.value(action);
    w.key("branch"); w.value(branch);
    w.key("active"); w.value(active);
    w.key("head"); w.value("snapshot:" + head);
    w.key("changed"); w.value(changed);
    if (action == "fork")
        write_effect(w, "a new branch " + branch + ": a view of the pinned baseline with its parent's operations",
                     "this session, until DISCARD; SAVE records it as a reproducible experiment; the arena is unchanged");
    else if (action == "use")
        write_effect(w, "the session's active branch, where later statements read and write", "this session");
    else if (action == "discard")
        write_effect(w, "branch " + branch + " and its operations, removed from the session",
                     "permanent for this session; a saved record of it is unaffected; the arena is unchanged");
    else if (action == "apply")
        write_effect(w, "branch " + branch + "'s view: overlay links from proposals, not relations of the corpus",
                     kSessionLifetime);
    else if (action == "exclude")
        write_effect(w, "branch " + branch + "'s view: masked rows or hidden relations, not deletions",
                     kSessionLifetime);
    else
        write_effect(w, "branch " + branch + "'s head: which of its operations its view replays", kSessionLifetime);
}

}  // namespace

std::expected<void, Failure> Session::Impl::run_branch_op(Exec& x) {
    const Statement& st = x.c.statement;
    JsonWriter w;
    w.begin_object();
    x.out.variant = "branch";
    switch (st.kind) {
    case Kind::Fork: {
        auto h = exp->fork(st.name, st.other);
        if (!h) return std::unexpected(branch_failure(h.error(), st.name_span));
        write_branch_head(w, "fork", st.name, exp->active(), *h, true);
        w.key("parent"); w.value(st.other);
        x.text << "  forked " << st.name << " from " << st.other << " at " << h->substr(0, 16) << "\n";
        break;
    }
    case Kind::Use: {
        if (auto r = exp->use(st.name); !r) return std::unexpected(branch_failure(r.error(), st.name_span));
        write_branch_head(w, "use", st.name, exp->active(), head_of(st.name), false);
        x.text << "  active branch: " << st.name << "\n";
        break;
    }
    case Kind::Discard: {
        const std::string head = head_of(st.name);
        if (auto r = exp->discard(st.name); !r) return std::unexpected(branch_failure(r.error(), st.name_span));
        for (auto it = latest.begin(); it != latest.end();)
            it = it->first.first == st.name ? latest.erase(it) : std::next(it);
        write_branch_head(w, "discard", st.name, exp->active(), head, true);
        x.text << "  discarded " << st.name << "; active: " << exp->active() << "\n";
        break;
    }
    case Kind::Apply: {
        const auto it = named.find(st.name);
        if (it == named.end() || !it->second->set)
            return std::unexpected(fail("UNDEFINED_NAME", "no proposal result named " + st.name, st.name_span));
        systems::ApplyOptions ao;
        ao.max = static_cast<uint32_t>(uint_opt(x, "max", 1));
        ao.budget = opt.apply_budget;
        ao.op_id = x.operation_id;
        if (const auto* e = option(x, "edge"); e && e->explicit_value) {
            const auto pr = row_pair(e->text);
            const uint32_t n = base->num_nodes();
            if (!pr || pr->first >= n || pr->second >= n)
                return std::unexpected(fail("INVALID_TARGET", "edge= is \"A-B\" with rows of this snapshot", e->span));
            ao.edge = std::pair{base->node_entity(pr->first), base->node_entity(pr->second)};
        }
        auto r = exp->apply(*it->second->set, ao);
        if (!r) return std::unexpected(branch_failure(r.error(), st.name_span));
        write_branch_head(w, "apply", r->branch, exp->active(), r->head, !r->noop);
        w.key("applied");
        w.begin_array();
        for (const auto& a : r->accepted) w.value(a);
        w.end_array();
        w.key("skipped");
        w.begin_array();
        for (const auto& sk : r->skipped) {
            w.begin_object();
            w.key("proposal"); w.value(sk.proposal);
            w.key("reason"); w.value(sk.reason);
            w.end_object();
        }
        w.end_array();
        w.key("not_examined"); w.value(r->not_examined);
        w.key("budget"); w.value(r->budget);
        w.key("overlay"); w.value(r->overlay);
        x.text << "  applied " << r->accepted.size() << ", skipped " << r->skipped.size() << " (overlay " << r->overlay
               << " of budget " << r->budget << ")" << (r->noop ? "; no change, no undo entry" : "") << "\n";
        for (const auto& sk : r->skipped) x.text << "    " << sk.proposal << ": " << sk.reason << "\n";
        break;
    }
    case Kind::Exclude: {
        const auto kind = systems::parse_exclude_kind(st.target_kind);
        systems::ExcludeOptions eo;
        eo.mode = text_opt(x, "mode", "mask") == "recompute" ? systems::ExcludeMode::Recompute : systems::ExcludeMode::Mask;
        eo.max_work = uint_opt(x, "max_work", 0);
        eo.op_id = x.operation_id;
        std::string target = st.text;
        // Translate dialect 2 references to the engine's: rows to entity ids,
        // keys to what the experiment names.
        if (kind == systems::ExcludeKind::Edge) {
            if (const auto pr = row_pair(target)) {
                const uint32_t n = base->num_nodes();
                if (pr->first >= n || pr->second >= n)
                    return std::unexpected(fail("INVALID_TARGET", "rows " + target + " are not in this snapshot", st.text_span));
                target = std::to_string(base->node_entity(pr->first)) + "-" + std::to_string(base->node_entity(pr->second));
            } else if (target.starts_with("edge:")) {
                auto v = exp->view(exp->active());
                if (!v) return std::unexpected(branch_failure(v.error()));
                const core::Graph& g = **v;
                std::optional<std::string> found;
                g.for_each_edge([&](uint32_t u, const core::HalfEdge& e) {
                    if (!found && edge_key(u, e.target, e.type, symmetric_arc(g, u, e)) == target) {
                        const bool sym = symmetric_arc(g, u, e);
                        const EntityId a = g.node_entity(u), b = g.node_entity(e.target);
                        found = query::relation_key_hex(core::relation_key(a, b, e.type, sym, true));
                    }
                });
                if (!found) return std::unexpected(fail("INVALID_TARGET", "no relation " + target + " in this view", st.text_span));
                target = *found;
            }
        } else if (kind == systems::ExcludeKind::Passage) {
            if (target.starts_with("row:") || target.starts_with("passage:") || target.find('@') != std::string::npos ||
                is_hex64(target) || std::all_of(target.begin(), target.end(), [](char ch) { return ch >= '0' && ch <= '9'; })) {
                const bool numeric = !target.empty() && std::all_of(target.begin(), target.end(), [](char ch) { return ch >= '0' && ch <= '9'; });
                auto n = resolve_text(target, !numeric, st.text_span);
                if (!n) return std::unexpected(n.error());
                target = std::to_string(base->node_entity(*n));
            }
        } else if (kind == systems::ExcludeKind::Family && target.starts_with("family:")) {
            for (const auto& [e, f] : families.family)
                if (family_key(f) == target) {
                    target = f;
                    break;
                }
        }
        auto r = exp->exclude(*kind, target, eo);
        if (!r) return std::unexpected(branch_failure(r.error(), st.text_span));
        write_branch_head(w, "exclude", r->branch, exp->active(), r->head, !r->noop);
        w.key("masked_rows");
        w.begin_array();
        for (const auto e : r->rows_masked)
            if (const auto it = node_of.find(e); it != node_of.end()) w.value(node_key(it->second));
        w.end_array();
        w.key("relations_masked"); w.value(r->relations_masked);
        w.key("overlay_hidden");
        w.begin_array();
        for (const auto& h : r->overlay_hidden) {
            w.begin_object();
            w.key("proposal"); w.value(h.proposal);
            w.key("missing"); w.value(h.missing);
            w.end_object();
        }
        w.end_array();
        w.key("relations_recomputed"); w.value(r->relations_recomputed);
        w.key("declared_cost"); w.value(r->declared_cost);
        x.text << "  excluded " << st.target_kind << " " << st.text << ": " << r->rows_masked.size() << " rows, "
               << r->relations_masked << " relations, " << r->overlay_hidden.size() << " overlay links hidden"
               << (r->noop ? "; no change, no undo entry" : "") << "\n";
        break;
    }
    case Kind::Undo:
    case Kind::Redo: {
        const bool undo = st.kind == Kind::Undo;
        auto h = undo ? exp->undo() : exp->redo();
        if (!h) return std::unexpected(branch_failure(h.error(), st.span));
        write_branch_head(w, undo ? "undo" : "redo", exp->active(), exp->active(), *h, true);
        x.text << "  " << (undo ? "undone" : "redone") << "; " << exp->active() << " at " << h->substr(0, 16) << "\n";
        break;
    }
    case Kind::Compare: {
        systems::CompareOptions co;
        const auto* m = option(x, "measures");
        const std::vector<std::string> measures = m ? m->list : std::vector<std::string>{"edges"};
        co.edges = std::find(measures.begin(), measures.end(), "edges") != measures.end();
        co.paths = std::find(measures.begin(), measures.end(), "paths") != measures.end();
        co.coverage = std::find(measures.begin(), measures.end(), "source_coverage") != measures.end();
        const bool ranks = std::find(measures.begin(), measures.end(), "ranks") != measures.end();
        co.route.control = x.control;
        std::optional<std::pair<uint32_t, uint32_t>> ref;
        // ranks: the reference query, replayed on each branch.
        struct RankSide {
            std::vector<Ranked> rows;
            std::string status = "OK";
        };
        std::shared_ptr<const Checked> rank_query;
        std::string rank_ref;
        std::array<RankSide, 2> rank_side;  // [0] COMPARE's left (st.name), [1] its right (st.other)
        if (const auto* r = option(x, "reference"); r && r->explicit_value && ranks) {
            const auto it = named.find(r->text);
            if (it == named.end() || !it->second->query)
                return std::unexpected(fail("UNDEFINED_NAME", "no hits result named " + r->text, r->span));
            rank_query = it->second->query;
            rank_ref = r->text;
            const std::array<std::string, 2> sides{st.name, st.other};
            for (std::size_t i = 0; i < 2; ++i) {
                Exec y(*rank_query);
                y.o = &*rank_query->statement.operation;
                y.branch = sides[i];
                y.control = x.control;
                y.capture = &rank_side[i].rows;
                if (auto rr = run_query(y); !rr) {
                    Failure f = rr.error();
                    f.message = "replaying " + r->text + " on " + sides[i] + ": " + f.message;
                    return std::unexpected(f);
                }
                rank_side[i].status = y.status;
                for (auto& wmsg : y.warnings) x.warnings.push_back(sides[i] + ": " + wmsg);
            }
        } else if (const auto* r = option(x, "reference"); r && r->explicit_value && (co.paths || co.coverage)) {
            const auto it = named.find(r->text);
            if (it == named.end() || !it->second->endpoints)
                return std::unexpected(fail("UNDEFINED_NAME", "no path result named " + r->text, r->span));
            ref = it->second->endpoints;
            co.reference = std::pair{base->node_entity(ref->first), base->node_entity(ref->second)};
        }
        // COMPARE a WITH b describes a against b: the engine diffs its right
        // side against its left, so b goes left and a right, and the report
        // names a first.
        auto r = exp->compare(st.other, st.name, co);
        if (!r) return std::unexpected(branch_failure(r.error(), st.name_span));
        x.out.variant = "comparison";
        const auto rel = [&](const systems::RelationDelta& d) {
            const auto na = node_of.find(d.a), nb = node_of.find(d.b);
            const uint32_t u = na == node_of.end() ? 0 : na->second, v = nb == node_of.end() ? 0 : nb->second;
            w.begin_object();
            w.key("edge_id"); w.value(edge_key(u, v, d.type, d.symmetric));
            w.key("src"); w.value(node_key(u));
            w.key("dst"); w.value(node_key(v));
            w.key("relation"); w.value(relation_name(d.type));
            w.key("disposition"); w.value(d.disposition == "overlay" ? "overlay" : "evidence");
            w.end_object();
        };
        const auto counts = [&](const std::map<std::string, uint64_t>& c) {
            w.begin_object();
            for (const auto& [k, v] : c) {
                w.key(k);
                w.value(v);
            }
            w.end_object();
        };
        const auto side = [&](const std::optional<systems::PathSide>& p) {
            w.begin_object();
            w.key("status"); w.value(p ? p->status : std::string("not_computed"));
            w.key("nodes");
            w.begin_array();
            std::size_t shown = 0;
            if (p)
                for (const auto e : p->rows)
                    if (const auto it = node_of.find(e); it != node_of.end()) {
                        w.value(node_key(it->second));
                        ++shown;
                    }
            w.end_array();
            w.key("cost");
            if (shown == 0) w.null_value();
            else w.value(shown == 1 ? 0.0 : std::max(0.0, p->cost));
            w.key("hops"); w.value(static_cast<uint64_t>(shown == 0 ? 0 : shown - 1));
            w.key("overlay_steps"); w.value(p ? p->overlay_steps : 0u);
            w.end_object();
        };
        const auto coverage = [&](const std::optional<systems::PathSide>& p) {
            w.begin_object();
            w.key("families");
            w.begin_array();
            if (p)
                for (const auto& f : p->families) w.value(family_key(f));
            w.end_array();
            w.key("unknown_rows"); w.value(p ? p->unknown_rows : 0u);
            w.key("inferred_roots");
            w.begin_array();
            if (p)
                for (const auto& f : p->inferred_roots) w.value(family_key(f));
            w.end_array();
            w.end_object();
        };
        w.key("kind"); w.value("comparison");
        w.key("left"); w.value(r->right);
        w.key("right"); w.value(r->left);
        w.key("left_head"); w.value("snapshot:" + r->right_head);
        w.key("right_head"); w.value("snapshot:" + r->left_head);
        w.key("same_baseline"); w.value(r->same_baseline);
        // PRD-02: what differs between the sides, before any delta. The
        // engine's left is b, so a's changes (the engine's right) come first.
        // An operation is named by its content digest, not by the call that
        // made it (an op_id depends on the caller's operation prefix).
        w.key("changes");
        w.begin_array();
        for (const bool engine_left : {false, true})
            for (const auto& c : r->changes) {
                if (c.left != engine_left) continue;
                w.begin_object();
                w.key("side"); w.value(engine_left ? "right" : "left");
                w.key("input"); w.value(c.input);
                if (c.input == "baseline") {
                    w.key("head"); w.value("snapshot:" + c.head);
                    w.key("generation"); w.value(c.generation);
                    w.key("profile"); w.value(c.profile);
                } else {
                    w.key("op"); w.value(c.op);
                    w.key("digest"); w.value(c.digest);
                    w.key("target"); w.value(c.target);
                }
                w.end_object();
            }
        w.end_array();
        w.key("measures");
        w.begin_array();
        for (const auto& mm : measures) w.value(mm);
        w.end_array();
        w.key("edges");
        if (co.edges) {
            w.begin_object();
            w.key("added");
            w.begin_array();
            for (const auto& d : r->added) rel(d);
            w.end_array();
            w.key("removed");
            w.begin_array();
            for (const auto& d : r->removed) rel(d);
            w.end_array();
            w.key("left_counts"); counts(r->right_counts);
            w.key("right_counts"); counts(r->left_counts);
            w.end_object();
        } else {
            w.null_value();
        }
        w.key("paths");
        if (co.paths && ref) {
            w.begin_object();
            w.key("source"); w.value(node_key(ref->first));
            w.key("target"); w.value(node_key(ref->second));
            w.key("left"); side(r->right_path);
            w.key("right"); side(r->left_path);
            w.key("changed"); w.value(r->path_changed);
            w.end_object();
        } else {
            w.null_value();
        }
        w.key("source_coverage");
        if (co.coverage) {
            w.begin_object();
            w.key("left"); coverage(r->right_path);
            w.key("right"); coverage(r->left_path);
            w.end_object();
        } else {
            w.null_value();
        }
        // ranks (Part 16 comparison contract): join by passage identity,
        // the same query on both sides, null for a missing rank.
        bool conditional = r->conditional;
        std::string conditional_reason = r->conditional_reason;
        std::size_t both = 0, left_only = 0, right_only = 0, moved = 0;
        w.key("ranks");
        if (ranks && rank_query) {
            for (const auto& side : rank_side)
                if (side.status != "OK" && !conditional) {
                    conditional = true;
                    conditional_reason = "a side of the rank comparison is " + side.status;
                }
            std::map<std::string, std::array<std::optional<std::size_t>, 2>> by_key;
            std::map<std::string, std::array<std::optional<double>, 2>> scores;
            for (std::size_t i = 0; i < 2; ++i)
                for (std::size_t k = 0; k < rank_side[i].rows.size(); ++k) {
                    const auto key = node_key(rank_side[i].rows[k].node);
                    by_key[key][i] = k + 1;
                    scores[key][i] = rank_side[i].rows[k].score;
                }
            std::vector<std::string> order;
            for (const auto& [key, rk] : by_key) order.push_back(key);
            // Left rank first, then right-only passages by right rank.
            std::sort(order.begin(), order.end(), [&](const std::string& a, const std::string& b) {
                const auto& ra = by_key.at(a);
                const auto& rb = by_key.at(b);
                const auto ka = std::pair{ra[0] ? 0 : 1, ra[0] ? *ra[0] : *ra[1]};
                const auto kb = std::pair{rb[0] ? 0 : 1, rb[0] ? *rb[0] : *rb[1]};
                return ka != kb ? ka < kb : a < b;
            });
            w.begin_object();
            w.key("reference"); w.value(rank_ref);
            Statement replayed = rank_query->statement;
            replayed.alias.clear();  // the reference names it already
            w.key("query"); w.value(normalize(replayed));
            w.key("score_kind");
            const auto& any = rank_side[0].rows.empty() ? rank_side[1].rows : rank_side[0].rows;
            if (any.empty()) w.null_value();
            else w.value(any.front().score_kind);
            w.key("left_status"); w.value(rank_side[0].status);
            w.key("right_status"); w.value(rank_side[1].status);
            w.key("rows");
            w.begin_array();
            for (const auto& key : order) {
                const auto& rk = by_key.at(key);
                const auto& sc = scores.at(key);
                if (rk[0] && rk[1]) {
                    ++both;
                    if (*rk[0] != *rk[1]) ++moved;
                } else if (rk[0]) {
                    ++left_only;
                } else {
                    ++right_only;
                }
                w.begin_object();
                w.key("passage_id"); w.value(key);
                w.key("left_rank");
                if (rk[0]) w.value(static_cast<uint64_t>(*rk[0])); else w.null_value();
                w.key("right_rank");
                if (rk[1]) w.value(static_cast<uint64_t>(*rk[1])); else w.null_value();
                w.key("left_score");
                if (sc[0]) w.value(*sc[0]); else w.null_value();
                w.key("right_score");
                if (sc[1]) w.value(*sc[1]); else w.null_value();
                w.end_object();
            }
            w.end_array();
            w.key("both"); w.value(static_cast<uint64_t>(both));
            w.key("moved"); w.value(static_cast<uint64_t>(moved));
            w.key("left_only"); w.value(static_cast<uint64_t>(left_only));
            w.key("right_only"); w.value(static_cast<uint64_t>(right_only));
            w.end_object();
        } else {
            w.null_value();
        }
        // topology (Part 16): the same space, sample and completed cutoff.
        // The barcode statement (the reference, or the HOMOLOGY defaults)
        // is replayed on both branches over their shared domain, so both
        // sides sample the same rows; bars are compared through the
        // radius both sides completed.
        w.key("topology");
        std::optional<bool> topology_changed;
        if (std::find(measures.begin(), measures.end(), "topology") != measures.end()) {
            std::shared_ptr<const Checked> hq;
            std::string href;
            if (const auto* rr = option(x, "reference"); rr && rr->explicit_value) {
                const auto it = named.find(rr->text);
                if (it == named.end() || !it->second->query || it->second->kind != "homology")
                    return std::unexpected(fail("UNDEFINED_NAME", "no homology result named " + rr->text, rr->span));
                hq = it->second->query;
                href = rr->text;
            } else {
                auto checked = query::cql2::check("HOMOLOGY", false, Environment{}, opt.limits);
                if (checked.error || checked.statements.empty())
                    return std::unexpected(fail("NUMERICAL", "internal failure: the default HOMOLOGY does not check"));
                hq = std::make_shared<const Checked>(std::move(checked.statements.front()));
            }
            const auto& hopts = hq->options;
            const std::string hspace = hopts.count("space") ? hopts.at("space").text : std::string("vectors");
            const std::array<std::string, 2> sides{st.name, st.other};
            std::array<std::vector<uint32_t>, 2> elig;
            for (std::size_t i = 0; i < 2; ++i) {
                auto v = exp->view(sides[i], false);
                if (!v) return std::unexpected(branch_failure(v.error()));
                std::set<uint32_t> masked;
                if (auto mk = exp->masked(sides[i]))
                    for (const auto e : *mk)
                        if (const auto it = node_of.find(e); it != node_of.end()) masked.insert(it->second);
                elig[i] = homology_eligible(**v, masked, hspace);
            }
            std::vector<uint32_t> shared;
            std::set_intersection(elig[0].begin(), elig[0].end(), elig[1].begin(), elig[1].end(),
                                  std::back_inserter(shared));
            std::array<Exec::Barcode, 2> bc;
            std::array<std::string, 2> hstatus;
            for (std::size_t i = 0; i < 2; ++i) {
                Exec y(*hq);
                y.o = &*hq->statement.operation;
                y.branch = sides[i];
                y.control = x.control;
                y.domain = &shared;
                y.barcode = &bc[i];
                if (auto hr = run_query(y); !hr) {
                    Failure f = hr.error();
                    f.message = "the barcode on " + sides[i] + " over the shared domain: " + f.message;
                    return std::unexpected(f);
                }
                hstatus[i] = y.status;
                for (auto& wmsg : y.warnings) x.warnings.push_back(sides[i] + ": " + wmsg);
            }
            // The common completed radius: bars are compared through it.
            std::optional<double> common;
            for (const auto& b : bc)
                if (!b.cutoff_complete && b.completed_radius)
                    common = common ? std::min(*common, *b.completed_radius) : *b.completed_radius;
            const auto cut = [&](const std::vector<systems::Bar>& bars) {
                return common ? systems::truncate_bars(bars, *common) : bars;
            };
            for (std::size_t i = 0; i < 2; ++i)
                if (hstatus[i] != "OK" && !conditional) {
                    conditional = true;
                    conditional_reason = "the barcode on " + sides[i] + " is " + hstatus[i] +
                                         (common ? "; compared through radius " + util::json_number(*common) : "");
                }
            const uint64_t max_dim = hopts.count("max_dim") ? hopts.at("max_dim").uint : 1;
            Statement replayed = hq->statement;
            replayed.alias.clear();
            w.begin_object();
            w.key("reference");
            if (href.empty()) w.null_value(); else w.value(href);
            w.key("query"); w.value(normalize(replayed));
            w.key("space"); w.value(hspace);
            w.key("sample"); w.value(bc[0].sample);
            w.key("left_eligible"); w.value(static_cast<uint64_t>(elig[0].size()));
            w.key("right_eligible"); w.value(static_cast<uint64_t>(elig[1].size()));
            w.key("shared"); w.value(static_cast<uint64_t>(shared.size()));
            w.key("rows"); w.value(bc[0].rows);
            w.key("common_radius");
            if (common) w.value(*common); else w.null_value();
            w.key("dimensions");
            w.begin_array();
            bool changed = false;
            for (std::size_t d = 0; d <= max_dim; ++d) {
                const auto l = cut(bc[0].bars[d]), r = cut(bc[1].bars[d]);
                const auto dd = systems::bottleneck_distance(l, r, x.control);
                if (dd.stopped != core::StopReason::None) return std::unexpected(stop_failure(dd.stopped, "COMPARE"));
                if (!dd.bottleneck || *dd.bottleneck > 0.0) changed = true;
                w.begin_object();
                w.key("dimension"); w.value(static_cast<uint64_t>(d));
                w.key("left_bars"); w.value(static_cast<uint64_t>(dd.finite_left + dd.essential_left));
                w.key("right_bars"); w.value(static_cast<uint64_t>(dd.finite_right + dd.essential_right));
                w.key("left_unbounded"); w.value(static_cast<uint64_t>(dd.essential_left));
                w.key("right_unbounded"); w.value(static_cast<uint64_t>(dd.essential_right));
                w.key("bottleneck");
                if (dd.bottleneck) w.value(*dd.bottleneck); else w.null_value();
                w.end_object();
            }
            w.end_array();
            w.key("changed"); w.value(changed);
            w.end_object();
            topology_changed = changed;
        } else {
            w.null_value();
        }
        // communities (Part 16): Louvain on each branch with the COMMUNITY
        // defaults, paired independently of the numeric labels.
        std::optional<systems::CommunityAlignment> aligned;
        w.key("communities");
        if (std::find(measures.begin(), measures.end(), "communities") != measures.end()) {
            struct CommSide {
                systems::Partition p;
                uint32_t count = 0;
                uint64_t covered = 0, disconnected = 0;
                std::optional<double> modularity;
            };
            std::array<CommSide, 2> cs;
            const std::array<std::string, 2> sides{st.name, st.other};
            systems::LouvainConfig cfg = s.executor_context().community;
            cfg.seed = 42;
            cfg.control = x.control;
            for (std::size_t i = 0; i < 2; ++i) {
                auto v = exp->view(sides[i], false);
                if (!v) return std::unexpected(branch_failure(v.error()));
                std::set<uint32_t> masked;
                if (auto m = exp->masked(sides[i]))
                    for (const auto e : *m)
                        if (const auto it = node_of.find(e); it != node_of.end()) masked.insert(it->second);
                const auto lr = systems::louvain(**v, cfg);
                if (lr.stop_reason != core::StopReason::None)
                    return std::unexpected(stop_failure(lr.stop_reason, "COMPARE"));
                cs[i].p.assign((*v)->num_nodes(), std::nullopt);
                std::set<uint32_t> labels;
                for (uint32_t n = 0; n < (*v)->num_nodes() && n < lr.community_ids.size(); ++n) {
                    if (masked.count(n)) continue;
                    cs[i].p[n] = lr.community_ids[n];
                    labels.insert(lr.community_ids[n]);
                    ++cs[i].covered;
                }
                cs[i].count = static_cast<uint32_t>(labels.size());
                if (lr.defined) cs[i].modularity = static_cast<double>(lr.modularity);
                cs[i].disconnected = systems::disconnected_communities(**v, cs[i].p);
            }
            aligned = systems::align_communities(cs[0].p, cs[1].p,
                                                 [this](uint32_t a, uint32_t b) { return node_key(a) < node_key(b); });
            const auto side_json = [&](const CommSide& c) {
                w.begin_object();
                w.key("count"); w.value(c.count);
                w.key("covered"); w.value(c.covered);
                w.key("disconnected"); w.value(c.disconnected);
                w.key("modularity");
                if (c.modularity) w.value(*c.modularity);
                else w.null_value();
                w.end_object();
            };
            w.begin_object();
            w.key("method"); w.value("louvain");
            w.key("seed"); w.value(static_cast<uint64_t>(cfg.seed));
            w.key("left"); side_json(cs[0]);
            w.key("right"); side_json(cs[1]);
            w.key("shared"); w.value(aligned->shared);
            w.key("moved"); w.value(aligned->moved);
            w.key("adjusted_rand");
            if (aligned->adjusted_rand) w.value(*aligned->adjusted_rand); else w.null_value();
            w.key("matches");
            w.begin_array();
            std::size_t listed = 0;
            for (const auto& m : aligned->matches) {
                if (listed == opt.limits.max_rows) break;
                ++listed;
                w.begin_object();
                w.key("left");
                if (m.left) w.value(node_key(*m.left)); else w.null_value();
                w.key("right");
                if (m.right) w.value(node_key(*m.right)); else w.null_value();
                w.key("left_size"); w.value(m.left_size);
                w.key("right_size"); w.value(m.right_size);
                w.key("overlap"); w.value(m.overlap);
                w.key("jaccard"); w.value(m.jaccard);
                w.end_object();
            }
            w.end_array();
            w.key("total"); w.value(static_cast<uint64_t>(aligned->matches.size()));
            w.end_object();
            if (listed < aligned->matches.size())
                partial(x, "ROWS_CUT: " + std::to_string(listed) + " of " + std::to_string(aligned->matches.size()) +
                               " community pairs listed (max_rows)");
        } else {
            w.null_value();
        }
        w.key("conditional"); w.value(conditional);
        w.key("conditional_reason");
        if (conditional) w.value(conditional_reason.empty() ? std::string("conditional") : conditional_reason);
        else w.null_value();
        // Spec Part 14: a three-way report is two pairwise comparisons with
        // the same original reference. A bridge one side's route rests on
        // whose root family the other side excludes is a missing root: the
        // proposal must be recomputed before it is eligible there.
        w.key("three_way");
        if (const auto* ag = option(x, "against"); ag && ag->explicit_value) {
            if (ag->text == st.name || ag->text == st.other)
                return std::unexpected(fail("RANGE", "against= names a third branch, not a side of the comparison", ag->span));
            std::array<systems::CompareReport, 2> vs;
            const std::array<std::string, 2> sides{st.name, st.other};
            for (std::size_t i = 0; i < 2; ++i) {
                auto c = exp->compare(ag->text, sides[i], co);
                if (!c) return std::unexpected(branch_failure(c.error(), ag->span));
                vs[i] = std::move(*c);
            }
            // Operations each side made beyond the reference, by content.
            std::array<std::set<std::string>, 2> made;
            for (std::size_t i = 0; i < 2; ++i)
                for (const auto& c : vs[i].changes)
                    if (!c.left && c.input == "operation") made[i].insert(c.digest);
            std::array<std::set<std::string>, 2> excluded;  // family names excluded beyond the reference
            for (std::size_t i = 0; i < 2; ++i)
                for (const auto& c : vs[i].changes)
                    if (!c.left && c.op == "exclude" && c.target.starts_with("family "))
                        excluded[i].insert(c.target.substr(7));
            bool any_conditional = false;
            const auto side_json = [&](std::size_t i) {
                const auto& c = vs[i];
                any_conditional = any_conditional || c.conditional;
                w.begin_object();
                w.key("branch"); w.value(sides[i]);
                w.key("head"); w.value("snapshot:" + c.right_head);
                w.key("same_baseline"); w.value(c.same_baseline);
                w.key("changes");
                w.begin_array();
                for (const auto& ch : c.changes) {
                    if (ch.input != "operation") continue;
                    w.begin_object();
                    w.key("in"); w.value(ch.left ? "reference" : "branch");
                    w.key("op"); w.value(ch.op);
                    w.key("digest"); w.value(ch.digest);
                    w.key("target"); w.value(ch.target);
                    w.key("shared"); w.value(!ch.left && made[1 - i].count(ch.digest) > 0);
                    w.end_object();
                }
                w.end_array();
                w.key("added"); w.value(static_cast<uint64_t>(c.added.size()));
                w.key("removed"); w.value(static_cast<uint64_t>(c.removed.size()));
                w.key("path");
                if (c.right_path) {
                    w.begin_object();
                    w.key("status"); w.value(c.right_path->status);
                    w.key("cost");
                    if (c.right_path->rows.empty()) w.null_value();
                    else w.value(std::max(0.0, c.right_path->cost));
                    w.key("hops"); w.value(c.right_path->hops);
                    w.key("changed"); w.value(c.path_changed);
                    w.end_object();
                } else {
                    w.null_value();
                }
                w.end_object();
            };
            w.begin_object();
            w.key("reference"); w.value(ag->text);
            w.key("reference_head"); w.value("snapshot:" + vs[0].left_head);
            w.key("left"); side_json(0);
            w.key("right"); side_json(1);
            w.key("missing_roots");
            uint64_t missing = 0;
            if (co.paths || co.coverage) {
                w.begin_array();
                for (std::size_t i = 0; i < 2; ++i) {
                    if (!vs[i].right_path) continue;
                    for (const auto& root : vs[i].right_path->inferred_roots)
                        if (excluded[1 - i].count(root)) {
                            w.begin_object();
                            w.key("route_on"); w.value(sides[i]);
                            w.key("root"); w.value(family_key(root));
                            w.key("excluded_on"); w.value(sides[1 - i]);
                            w.end_object();
                            ++missing;
                        }
                }
                w.end_array();
            } else {
                w.null_value();
            }
            w.key("conditional"); w.value(any_conditional);
            w.end_object();
            if (missing > 0)
                x.warnings.push_back("MISSING_ROOT: " + std::to_string(missing) +
                                     " bridge(s) on one side rest on a family the other excludes; recompute the "
                                     "proposal before it is eligible there");
            if (any_conditional) x.warnings.push_back("CONDITIONAL: a side's comparison with " + ag->text + " is conditional");
            x.trail.push_back("three-way: " + st.name + " and " + st.other + " each compared with " + ag->text);
        } else {
            w.null_value();
        }
        x.text << "  " << r->right << " against " << r->left << ": " << r->added.size() << " relations added, "
               << r->removed.size() << " removed";
        if (co.paths && ref) x.text << "; route " << (r->path_changed ? "changed" : "unchanged");
        if (topology_changed) x.text << "; barcode " << (*topology_changed ? "changed" : "unchanged");
        if (aligned)
            x.text << "; communities: " << aligned->moved << " of " << aligned->shared << " shared passages moved"
                   << (aligned->adjusted_rand ? ", adjusted Rand " + util::json_number(*aligned->adjusted_rand) : "");
        if (ranks && rank_query)
            x.text << "; " << rank_ref << " hits: " << both << " on both (" << moved << " moved), " << left_only
                   << " only on " << r->right << ", " << right_only << " only on " << r->left;
        x.text << "\n";
        if (conditional) x.warnings.push_back("CONDITIONAL: " + (conditional_reason.empty() ? std::string("conditional") : conditional_reason));
        break;
    }
    case Kind::Restore: {
        x.out.variant = "restored";
        std::string why;
        const auto src = opt.save_root ? save_destination(st.text, *opt.save_root, why) : std::nullopt;
        if (!src) return std::unexpected(fail("CAPABILITY", why.empty() ? "no directory is granted" : why, st.text_span, "plan"));
        auto record = systems::read_experiment(*src);
        if (!record) return std::unexpected(branch_failure(record.error(), st.text_span));
        auto r = exp->restore(st.name, *record);
        if (!r) return std::unexpected(branch_failure(r.error(), st.text_span));
        w.key("kind"); w.value("restored");
        write_effect(w, "a new branch " + r->name + " rebuilt from the saved record",
                     "this session, until DISCARD; the record file and the arena are unchanged");
        w.key("branch"); w.value(r->name);
        w.key("saved_branch"); w.value(r->branch);
        w.key("path"); w.value(src->string());
        w.key("digest"); w.value("sha256:" + r->digest);
        w.key("head"); w.value("snapshot:" + r->head);
        w.key("operations"); w.value(r->operations);
        w.key("active"); w.value(exp->active());
        w.key("witnesses");
        w.begin_array();
        for (const auto& wt : r->witnesses) {
            w.begin_object();
            w.key("entity"); w.value(static_cast<uint64_t>(wt.entity));
            w.key("passage");
            if (wt.passage.empty()) w.null_value(); else w.value(wt.passage);
            w.key("roles");
            w.begin_array();
            for (const auto& role : wt.roles) w.value(role);
            w.end_array();
            w.end_object();
        }
        w.end_array();
        x.text << "  restored " << r->name << " from " << src->filename().string() << " (" << r->operations
               << " operations, head " << r->head.substr(0, 16) << ", " << r->witnesses.size()
               << " source witnesses)\n";
        for (const auto& wt : r->witnesses) {
            x.text << "    " << wt.entity << " " << (wt.passage.empty() ? std::string("-") : wt.passage.substr(0, 16));
            for (const auto& role : wt.roles) x.text << " " << role;
            x.text << "\n";
        }
        break;
    }
    case Kind::Substitute: {
        // Spec Part 14, "Substitute": replace one declared parameter while
        // preserving a matched evaluation cohort, and report the changed
        // dependencies. Both sides run now, on the named result's branch at
        // one head: the same question, the same view, one option apart.
        x.out.variant = "substitution";
        const auto it = named.find(st.name);
        if (it == named.end() || !it->second->query || it->second->kind != "hits")
            return std::unexpected(fail("UNDEFINED_NAME", "no hits result named " + st.name, st.name_span));
        const Stored& ref = *it->second;
        if (ref.branch != systems::kBaseBranch && !exp->head(ref.branch))
            return std::unexpected(fail("UNDEFINED_NAME", st.name + " was made on branch " + ref.branch +
                                                              ", which no longer exists", st.name_span));
        const Option& sub = st.options.at(0);
        const Checked& original = *ref.query;
        Statement unnamed = original.statement;
        unnamed.alias.clear();
        Statement changed = unnamed;
        auto& opts = changed.operation->options;
        std::erase_if(opts, [&](const Option& o) { return o.name == sub.name; });
        opts.push_back(sub);
        Checked substituted;
        if (auto d = validate(changed, substituted)) {
            Failure f = fail(d->code, "substituting " + sub.name + " in " + st.name + ": " + d->message, sub.span);
            return std::unexpected(f);
        }
        if (!original.options.count(sub.name))
            return std::unexpected(fail("UNKNOWN_OPTION", sub.name + " does not apply to " + st.name + "'s question",
                                        sub.name_span));
        const auto value_text = [](const Resolved& r) -> std::string {
            switch (r.type) {
                case OptType::UInt: return std::to_string(r.uint);
                case OptType::Number: return util::json_number(r.number);
                case OptType::Bool: return r.boolean ? "true" : "false";
                case OptType::List: {
                    std::string t;
                    for (const auto& v : r.list) t += (t.empty() ? "" : ",") + v;
                    return t;
                }
                default: return r.text;
            }
        };
        const std::string from = value_text(original.options.at(sub.name));
        const std::string to = value_text(substituted.options.at(sub.name));
        if (from == to)
            x.warnings.push_back("SAME_VALUE: " + sub.name + " is already " + from + " in " + st.name +
                                 "; both sides run the same question");
        // The two runs, each with its own trail: the trail names what a run
        // used, so a line one side has and the other lacks is a dependency
        // the substitution changed.
        struct Side {
            std::vector<Ranked> rows;
            std::vector<std::string> trail;
            std::vector<std::string> warnings;
            std::string status = "OK";
        };
        std::array<Side, 2> side;
        const std::array<const Checked*, 2> plans{&original, &substituted};
        for (std::size_t i = 0; i < 2; ++i) {
            Exec y(*plans[i]);
            y.o = &*plans[i]->statement.operation;
            y.branch = ref.branch;
            y.control = x.control;
            y.capture = &side[i].rows;
            if (auto rr = run_query(y); !rr) {
                Failure f = rr.error();
                f.message = (i == 0 ? "rerunning " : "running the substituted ") + st.name + ": " + f.message;
                return std::unexpected(f);
            }
            side[i].trail = std::move(y.trail);
            side[i].status = y.status;
            side[i].warnings = std::move(y.warnings);
            if (y.status != "OK" && x.status == "OK") x.status = y.status;
        }
        // A warning both sides raise is said once; one side's alone is named.
        for (std::size_t i = 0; i < 2; ++i)
            for (const auto& wm : side[i].warnings) {
                const auto& other = side[1 - i].warnings;
                const bool both = std::find(other.begin(), other.end(), wm) != other.end();
                if (!both) x.warnings.push_back((i == 0 ? "original: " : "substituted: ") + wm);
                else if (i == 0) x.warnings.push_back(wm);
            }
        const std::string head = head_of(ref.branch);
        std::vector<std::string> removed, added;
        // A trail line about one row ("row 3: fused ...") explains a rank,
        // not a dependency; the rows themselves are compared below.
        const auto per_row = [](const std::string& t) {
            return t.size() > 4 && t.rfind("row ", 0) == 0 && t[4] >= '0' && t[4] <= '9';
        };
        for (auto& sd : side) std::erase_if(sd.trail, per_row);
        for (const auto& t : side[0].trail)
            if (std::find(side[1].trail.begin(), side[1].trail.end(), t) == side[1].trail.end()) removed.push_back(t);
        for (const auto& t : side[1].trail)
            if (std::find(side[0].trail.begin(), side[0].trail.end(), t) == side[0].trail.end()) added.push_back(t);
        std::map<uint32_t, uint32_t> rank_left, rank_right;
        for (std::size_t r = 0; r < side[0].rows.size(); ++r) rank_left.emplace(side[0].rows[r].node, static_cast<uint32_t>(r + 1));
        for (std::size_t r = 0; r < side[1].rows.size(); ++r) rank_right.emplace(side[1].rows[r].node, static_cast<uint32_t>(r + 1));

        w.key("kind"); w.value("substitution");
        w.key("reference"); w.value(st.name);
        w.key("branch"); w.value(ref.branch);
        w.key("head"); w.value("snapshot:" + head);
        w.key("same_head"); w.value(head == ref.head);
        w.key("cohort"); w.value("the same question on the same branch and head; only the parameter differs");
        w.key("parameter");
        w.begin_object();
        w.key("name"); w.value(sub.name);
        w.key("from"); w.value(from);
        w.key("to"); w.value(to);
        w.end_object();
        w.key("original"); w.value(normalize(unnamed));
        w.key("substituted"); w.value(normalize(substituted.statement));
        w.key("dependencies");
        w.begin_object();
        w.key("removed");
        w.begin_array();
        for (const auto& t : removed) w.value(t);
        w.end_array();
        w.key("added");
        w.begin_array();
        for (const auto& t : added) w.value(t);
        w.end_array();
        w.end_object();
        const auto rows = [&](const Side& sd) {
            w.begin_object();
            w.key("status"); w.value(sd.status);
            w.key("rows");
            w.begin_array();
            for (std::size_t r = 0; r < sd.rows.size(); ++r) {
                w.begin_object();
                w.key("passage_id"); w.value(node_key(sd.rows[r].node));
                w.key("rank"); w.value(static_cast<uint64_t>(r + 1));
                w.end_object();
            }
            w.end_array();
            w.end_object();
        };
        w.key("left"); rows(side[0]);
        w.key("right"); rows(side[1]);
        uint64_t kept = 0;
        w.key("entered");
        w.begin_array();
        for (const auto& r : side[1].rows)
            if (!rank_left.count(r.node)) w.value(node_key(r.node));
        w.end_array();
        w.key("dropped");
        w.begin_array();
        for (const auto& r : side[0].rows)
            if (!rank_right.count(r.node)) w.value(node_key(r.node));
        w.end_array();
        w.key("moved");
        w.begin_array();
        for (const auto& r : side[0].rows) {
            const auto there = rank_right.find(r.node);
            if (there == rank_right.end()) continue;
            ++kept;
            if (there->second == rank_left.at(r.node)) continue;
            w.begin_object();
            w.key("passage_id"); w.value(node_key(r.node));
            w.key("from"); w.value(static_cast<uint64_t>(rank_left.at(r.node)));
            w.key("to"); w.value(static_cast<uint64_t>(there->second));
            w.end_object();
        }
        w.end_array();
        w.key("kept"); w.value(kept);

        x.text << "  " << st.name << " with " << sub.name << " " << from << " -> " << to << " on " << ref.branch
               << " at " << head.substr(0, 16) << (head == ref.head ? "" : " (the branch moved since " + st.name + ")")
               << "\n";
        x.text << "  kept " << kept << " of " << side[0].rows.size() << "; " << side[1].rows.size() - kept
               << " entered, " << side[0].rows.size() - kept << " dropped\n";
        for (const auto& t : removed) x.text << "  - " << t << "\n";
        for (const auto& t : added) x.text << "  + " << t << "\n";
        break;
    }
    case Kind::Save: {
        x.out.variant = "saved";
        std::string why;
        const auto dest = opt.save_root ? save_destination(st.text, *opt.save_root, why) : std::nullopt;
        if (!dest) return std::unexpected(fail("CAPABILITY", why.empty() ? "no destination is granted" : why, st.text_span, "plan"));
        std::string source, digest;
        uint64_t bytes = 0;
        if (const auto it = named.find(st.name); it != named.end()) {
            source = "result";
            const std::string body = it->second->envelope + "\n";
            const int fd = ::open(dest->c_str(), O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, 0644);
            if (fd < 0) {
                if (errno == EEXIST) return std::unexpected(fail("DESTINATION_EXISTS", dest->string() + " exists", st.text_span));
                return std::unexpected(fail("IO", "cannot create " + dest->string() + ": " + std::strerror(errno), st.text_span));
            }
            std::size_t off = 0;
            while (off < body.size()) {
                const auto n = ::write(fd, body.data() + off, body.size() - off);
                if (n <= 0) {
                    ::close(fd);
                    return std::unexpected(fail("IO", "write failed on " + dest->string(), st.text_span));
                }
                off += static_cast<std::size_t>(n);
            }
            const bool synced = ::fsync(fd) == 0;
            ::close(fd);
            if (!synced) return std::unexpected(fail("IO", "fsync failed on " + dest->string(), st.text_span));
            digest = sha256_hex(body);
            bytes = body.size();
        } else {
            source = "branch";
            auto r = exp->save(st.name, *dest);
            if (!r) return std::unexpected(branch_failure(r.error(), st.text_span));
            digest = r->digest;
            std::error_code ec;
            bytes = std::filesystem::file_size(*dest, ec);
        }
        w.key("kind"); w.value("saved");
        write_effect(w,
                     source == "branch" ? "a new file at path: a reproducible record of branch " + st.name +
                                              "'s alternate view"
                                        : "a new file at path: the record of result " + st.name,
                     "on disk until removed; it is never overwritten; the session and the arena are unchanged");
        w.key("source"); w.value(source);
        w.key("name"); w.value(st.name);
        w.key("path"); w.value(dest->string());
        w.key("digest"); w.value("sha256:" + digest);
        w.key("bytes"); w.value(bytes);
        x.text << "  saved " << source << " " << st.name << " to " << dest->string() << "\n";
        break;
    }
    default: return std::unexpected(fail("UNSUPPORTED", "not a branch statement", st.span, "plan"));
    }
    w.end_object();
    x.result = w.take();
    return {};
}

// ============================================================================
// One statement
// ============================================================================

Outcome Session::Impl::execute(const Checked& c, std::size_t index) {
    Outcome out;
    out.statement = index;
    out.operation_id = next_op();
    const std::string at = opt.clock();
    Exec x(c);
    x.operation_id = out.operation_id;
    x.branch = exp->active();
    x.control = core::OpControl::with_deadline_ms(opt.deadline_ms,
                                                  run_stop.stop_possible() ? run_stop : opt.stop);
    const Statement& st = c.statement;
    const bool query = st.kind == Kind::Query || st.kind == Kind::Explain;
    if (query) x.o = &*st.operation;
    std::expected<void, Failure> r;
    try {
        // A stop that arrived before this statement began: it does not run.
        if (x.control.stop.stop_requested())
            r = std::unexpected(fail("INTERRUPTED", "cancelled before the statement started"));
        else if (s.graph_source() == ArenaSession::GraphSource::Withheld &&
                 !(query && x.o->op == Op::Help))
            // Review 6ae6cee, finding 2.4: nothing is answered from a graph
            // whose store failed verification.
            r = std::unexpected(fail("UNAVAILABLE", "the relation graph is withheld: " +
                                                        s.graph_source_detail() +
                                                        ". Nothing is answered from it; inspect it with "
                                                        "`aprn verify` or `aprn graph info`, and restore "
                                                        "the arena from a copy"));
        else
            r = query ? run_query(x) : run_branch_op(x);
    } catch (const std::exception& e) {
        r = std::unexpected(fail("NUMERICAL", std::string("internal failure: ") + e.what()));
    }
    // Context after the statement: a branch operation reports the head it made.
    const std::string branch = query ? x.branch : exp->active();
    const std::string context = context_json(branch, x.view, recipe_of(c), at);
    if (!r) {
        const Failure& f = r.error();
        out.status = "ERROR";
        out.kind = "error";
        out.code = f.code;
        out.exit_code = exit_code_for(f.code);
        out.json = envelope(out.operation_id, "ERROR", context, x.warnings, error_json(f));
        out.text = "error[" + f.code + "] " + f.stage + ": " + f.message;
        return out;
    }
    std::string result = x.result;
    if (st.kind == Kind::Explain) {
        // EXP-02: a result over the budget comes in chunks. The chunks are
        // byte ranges of the complete result text, cut only between UTF-8
        // characters; each names the next by a cursor bound to this
        // explanation (the statement without its cursor, budget included,
        // the corpus, the branch and its head, the view and the result's
        // digest). Plan, trail and warnings are never cut. Chunk 0 has no
        // cursor: it is the statement without after=.
        const auto budget_it = c.explain_options.find("budget");
        struct Chunk {
            std::size_t index = 0, count = 1, begin = 0, end = 0;
            std::string digest;
            std::optional<std::string> next;
        };
        std::optional<Chunk> chunk;
        if (budget_it != c.explain_options.end() && result.size() > budget_it->second.uint) {
            const uint64_t budget = budget_it->second.uint;
            Statement plain = st;
            plain.options.erase(std::remove_if(plain.options.begin(), plain.options.end(),
                                               [](const Option& o) { return o.name == "after"; }),
                                plain.options.end());
            const std::string identity = normalize(plain);
            const std::string digest = sha256_hex(result);
            const auto starts = explain_chunk_starts(result, budget);
            const auto token = [&](std::size_t k) {
                return "cursor:" + hex_of("aprn/explain-cursor/1", {identity, corpus_key, head_of(x.branch), x.branch,
                                                                    x.view, digest, std::to_string(k)});
            };
            Chunk ch;
            ch.count = starts.size();
            ch.digest = digest;
            if (const auto after = c.explain_options.find("after"); after != c.explain_options.end()) {
                bool found = false;
                for (std::size_t k = 1; k < starts.size() && !found; ++k)
                    if (token(k) == after->second.text) {
                        ch.index = k;
                        found = true;
                    }
                if (!found) {
                    const Failure f = fail("STALE",
                                           "this cursor does not continue this explanation here: the snapshot, the "
                                           "branch, the result or the budget is not the one it was given for",
                                           after->second.span);
                    out.status = "ERROR";
                    out.kind = "error";
                    out.code = f.code;
                    out.exit_code = exit_code_for(f.code);
                    out.json = envelope(out.operation_id, "ERROR", context, x.warnings, error_json(f));
                    out.text = "error[" + f.code + "] " + f.stage + ": " + f.message;
                    return out;
                }
            }
            ch.begin = starts[ch.index];
            ch.end = ch.index + 1 < starts.size() ? starts[ch.index + 1] : result.size();
            if (ch.index + 1 < starts.size()) ch.next = token(ch.index + 1);
            x.warnings.push_back("CHUNKED: the result is " + std::to_string(result.size()) + " bytes, over budget=" +
                                 std::to_string(budget) + "; chunk " + std::to_string(ch.index + 1) + " of " +
                                 std::to_string(ch.count) + (ch.next ? ", continue with after=\"" + *ch.next + "\"" : ""));
            chunk = ch;
        }
        // PRD-01: what each number in the result measures, with its unit and
        // direction, and the limitations of this result, missing provenance
        // among them.
        const auto opt_text = [&](const char* name, const std::string& fallback) {
            const auto it = c.options.find(name);
            return it == c.options.end() || it->second.text.empty() ? fallback : it->second.text;
        };
        const std::string metric = metric_name(s.hnsw().metric());
        const std::string length_note =
            "(a neighbour relation's length is the " + metric +
            " distance between its passages' vectors; other relations carry the length they were stored with)";
        struct Quantity {
            std::string field, unit, direction;
        };
        std::vector<Quantity> quantities;
        const std::string& kind = x.out.variant;
        if (kind == "path" || kind == "routes") {
            const std::string mode = opt_text("mode", "shortest");
            const std::string f = kind == "path" ? "cost" : "routes[].cost";
            if (mode == "hops") quantities.push_back({f, "relations on the route", "lower is shorter"});
            else if (mode == "widest")
                quantities.push_back({f, "the least affinity 1/(1 + length) of a relation on the route", "higher is wider"});
            else quantities.push_back({f, "sum of the relation lengths along the route " + length_note, "lower is closer"});
            quantities.push_back({kind == "path" ? "hops" : "routes[].hops", "relations on the route", "lower is shorter"});
        } else if (kind == "hits") {
            quantities.push_back({"rows[].distance", "the " + metric + " distance between the query and the passage vectors "
                                  "(each row names its metric; null where the row was not measured)", "lower is closer"});
            quantities.push_back({"rows[].score", "as each row's score_kind names it", "higher ranks first"});
        } else if (kind == "proposals") {
            quantities.push_back({"rows[].score", "the " + opt_text("method", "ch3_l2_v1") +
                                  " link score over the paths joining the pair: a ranking, not a probability",
                                  "higher is stronger support"});
        } else if (kind == "communities") {
            quantities.push_back({"modularity", "modularity at the given resolution, without unit", "higher is a stronger partition"});
        } else if (kind == "homology") {
            const std::string space = opt_text("space", "vectors");
            const std::string u = space == "vectors" ? "Euclidean distance between stored vectors"
                                  : space == "graph_distance" ? "shortest-path sum of relation lengths " + length_note
                                                              : "relation length " + length_note;
            quantities.push_back({"intervals[].birth", "filtration radius: " + u, "a feature appears at this radius"});
            quantities.push_back({"intervals[].death", "filtration radius: " + u + "; null for a feature that never dies",
                                  "death − birth is the feature's persistence"});
        }
        std::vector<std::string> limitations;
        if (x.status != "OK") limitations.push_back("the result is " + x.status + "; its warnings say what is missing");
        if (!x.masked.empty())
            limitations.push_back(x.masked.size() == 1 ? std::string("1 row is masked on this branch and takes no part")
                                                       : std::to_string(x.masked.size()) +
                                                             " rows are masked on this branch and take no part");
        const bool graph_based = kind == "path" || kind == "routes" || kind == "proposals" || kind == "communities" ||
                                 kind == "mapper" || kind == "consistency" ||
                                 (kind == "homology" && opt_text("space", "vectors") != "vectors");
        if (graph_based)
            limitations.push_back("relations between passages come from an approximate nearest-neighbour index: "
                                  "a close pair may be unlinked");
        else if (kind == "hits") {
            const std::string mode = opt_text("mode", x.o->op == Op::Explore ? "hybrid" : "dense");
            if (mode != "exact" && mode != "lexical")
                limitations.push_back("the dense channel searches an approximate index: a closer passage may be missed "
                                      "(mode=exact scans every row)");
        }
        if (kind == "proposals")
            limitations.push_back("a proposal's score ranks pairs and is not a probability; a probability, where one is "
                                  "given, names its calibration; nothing here was admitted");
        {
            // Missing provenance: a row named by a row: key has no verified
            // source passage (a verified passage always has a family).
            std::set<std::string> rows;
            for (std::size_t p = result.find("\"row:"); p != std::string::npos; p = result.find("\"row:", p + 1)) {
                const std::size_t e = result.find('"', p + 1);
                if (e == std::string::npos) break;
                const std::string key = result.substr(p + 1, e - p - 1);
                if (key_node.count(key)) rows.insert(key);
            }
            if (!rows.empty())
                limitations.push_back(rows.size() == 1
                    ? std::string("1 row in the result has no verified source passage (a row: key): its text cannot "
                                  "be cited")
                    : std::to_string(rows.size()) +
                          " rows in the result have no verified source passage (row: keys): their text cannot be "
                          "cited");
        }
        JsonWriter w;
        w.begin_object();
        w.key("kind"); w.value("explain");
        w.key("statement"); w.value(normalize(st));
        w.key("plan");
        w.begin_object();
        w.key("operation"); w.value(op_name(x.o->op));
        w.key("branch"); w.value(x.branch);
        w.key("view"); w.value(x.view);
        w.key("effect"); w.value(c.effect);
        w.key("options");
        w.begin_object();
        for (const auto& [name, rv] : c.options) {
            w.key(name);
            switch (rv.type) {
            case OptType::UInt: w.value(rv.uint); break;
            case OptType::Number: w.value(rv.number); break;
            case OptType::Bool: w.value(rv.boolean); break;
            case OptType::List:
                w.begin_array();
                for (const auto& v : rv.list) w.value(v);
                w.end_array();
                break;
            default: w.value(rv.text); break;
            }
        }
        w.end_object();
        w.end_object();
        w.key("trail");
        w.begin_array();
        if (x.trail.empty()) x.trail.push_back("no decisions beyond the statement itself");
        for (const auto& t : x.trail) w.value(t);
        w.end_array();
        w.key("quantities");
        w.begin_array();
        for (const auto& q : quantities) {
            w.begin_object();
            w.key("field"); w.value(q.field);
            w.key("unit"); w.value(q.unit);
            w.key("direction"); w.value(q.direction);
            w.end_object();
        }
        w.end_array();
        w.key("limitations");
        w.begin_array();
        for (const auto& l : limitations) w.value(l);
        w.end_array();
        if (chunk) {
            w.key("result"); w.null_value();
            w.key("chunk");
            w.begin_object();
            w.key("result_kind"); w.value(x.out.variant);
            w.key("bytes"); w.value(static_cast<uint64_t>(result.size()));
            w.key("digest"); w.value("sha256:" + chunk->digest);
            w.key("budget"); w.value(budget_it->second.uint);
            w.key("index"); w.value(static_cast<uint64_t>(chunk->index));
            w.key("count"); w.value(static_cast<uint64_t>(chunk->count));
            w.key("begin"); w.value(static_cast<uint64_t>(chunk->begin));
            w.key("end"); w.value(static_cast<uint64_t>(chunk->end));
            w.key("text"); w.value(result.substr(chunk->begin, chunk->end - chunk->begin));
            w.key("next");
            if (chunk->next) w.value(*chunk->next);
            else w.null_value();
            w.end_object();
        } else {
            w.key("result"); w.raw(result);
        }
        w.end_object();
        result = w.take();
        std::ostringstream t;
        t << "  plan: " << op_name(x.o->op) << " on " << x.branch << " (" << x.view << ")\n";
        for (const auto& line : x.trail) t << "  - " << line << "\n";
        for (const auto& q : quantities) t << "  " << q.field << ": " << q.unit << " (" << q.direction << ")\n";
        for (const auto& l : limitations) t << "  limitation: " << l << "\n";
        x.text.str(t.str() + x.text.str());
        x.out.variant = "explain";
    }
    out.status = x.status;
    out.kind = x.out.variant;
    // UX-01: 5 a partial result, 8 an unaccepted degradation.
    out.exit_code = x.status == "PARTIAL" ? 5 : x.status == "DEGRADED" ? 8 : 0;
    out.json = envelope(out.operation_id, x.status, context, x.warnings, result);
    std::string head = normalize(st) + "  [" + x.status + (x.warnings.empty() ? "" : ": " + x.warnings.front()) + "]\n";
    out.text = head + x.text.str();
    if (!out.text.empty() && out.text.back() == '\n') out.text.pop_back();
    // Retain: named results are immutable; the latest of each kind per branch.
    if (query) {
        auto stored = std::make_shared<Stored>(std::move(x.out));
        stored->name = st.alias;
        stored->kind = c.result_kind;
        stored->branch = x.branch;
        stored->head = head_of(x.branch);
        stored->envelope = out.json;
        if (st.kind == Kind::Query && (c.result_kind == "hits" || c.result_kind == "homology"))
            stored->query = std::make_shared<const Checked>(c);
        if (st.kind == Kind::Query) latest[{x.branch, c.result_kind}] = stored;
        if (!st.alias.empty()) named.emplace(st.alias, std::move(stored));
    }
    return out;
}

// ============================================================================
// Session
// ============================================================================

Session::Session(ArenaSession& session, SessionOptions options)
    : impl_(std::make_unique<Impl>(session, std::move(options))) {}

Session::~Session() = default;

const systems::Experiment& Session::experiment() const { return *impl_->exp; }

const Limits& Session::limits() const { return impl_->opt.limits; }
void Session::set_limits(const Limits& limits) { impl_->opt.limits = limits; }
void Session::bind_restriction_map(std::string name, systems::RestrictionSpec spec) {
    spec.kind = systems::RestrictionSpec::Kind::Coordinates;
    impl_->opt.restriction_maps.insert_or_assign(std::move(name), std::move(spec));
}
void Session::set_deadline_ms(uint64_t ms) { impl_->opt.deadline_ms = ms; }

Environment Session::environment() const {
    Environment env;
    env.active = impl_->exp->active();
    env.branches.clear();
    for (const auto& b : impl_->exp->branches()) env.branches.insert(b.name);
    for (const auto& [name, st] : impl_->named) env.results[name] = st->kind;
    env.save_root = impl_->opt.save_root;
    env.experiments = impl_->opt.experiments;
    return env;
}

std::string Session::result_json(std::string_view name) const {
    const auto it = impl_->named.find(name);
    return it == impl_->named.end() ? std::string() : it->second->envelope;
}

Inspection Session::inspect(std::string_view passage, std::string_view pinned) {
    auto& im = *impl_;
    Inspection in;
    const auto resolve = [&](std::string_view text) {
        const std::string t(text);
        const bool row = !t.empty() && std::all_of(t.begin(), t.end(), [](char c) { return c >= '0' && c <= '9'; });
        return im.resolve_text(t, !row, std::nullopt);
    };
    const auto refuse = [&](const std::string& code, const std::string& message) {
        in.ok = false;
        in.code = code;
        in.message = message;
        return in;
    };
    const auto row = resolve(passage);
    if (!row) return refuse(row.error().code, row.error().message);
    in.row = *row;
    in.passage_id = im.node_key(in.row);
    std::string text(im.s.get_text(in.row));
    if (text.size() > 80) text = text.substr(0, 77) + "...";
    in.excerpt = text;
    in.branch = im.exp->active();
    if (auto h = im.exp->head(in.branch)) in.head = *h;
    auto ops = im.exp->operations(in.branch);
    if (!ops) return refuse("UNKNOWN_BRANCH", ops.error().message);
    const core::Graph& g0 = *im.base;
    // Overlay links later hidden by an exclusion, by proposal id.
    std::map<std::string, std::string> hidden_overlay;
    for (const auto& op : *ops)
        for (const auto& id : op.overlay_hidden) hidden_overlay.emplace(id, op.op_id);
    for (const auto& op : *ops) {
        InspectStep st;
        st.op_id = op.op_id;
        if (op.kind == systems::BranchOp::Kind::Apply) {
            st.kind = "apply";
            st.summary = "APPLY " + op.source + ": " + std::to_string(op.added.size()) + " relation(s) added";
            for (const auto& l : op.added) {
                if (l.u != in.row && l.v != in.row) continue;
                st.touches = true;
                InspectWitness w;
                w.change = "added";
                w.other_row = l.u == in.row ? l.v : l.u;
                w.other_id = im.node_key(w.other_row);
                w.relation = relation_name(core::EdgeType::Hallucinated);
                w.op_id = op.op_id;
                w.proposal = l.proposal;
                w.score = l.score;
                w.roots = l.roots;
                in.witnesses.push_back(std::move(w));
                if (const auto it = hidden_overlay.find(l.proposal); it != hidden_overlay.end()) {
                    InspectWitness h = in.witnesses.back();
                    h.change = "hidden";
                    h.op_id = it->second;
                    in.witnesses.push_back(std::move(h));
                }
            }
        } else {
            st.kind = "exclude";
            std::string kind_name = systems::exclude_kind_name(op.exclude_kind);
            for (auto& c : kind_name) c = static_cast<char>(std::toupper(static_cast<unsigned char>(c)));
            // A relation is held once per direction: count each pair once.
            std::set<std::tuple<uint32_t, uint32_t, core::EdgeType>> relations;
            for (const auto& r : op.removed) relations.insert({std::min(r.u, r.v), std::max(r.u, r.v), r.type});
            st.summary = "EXCLUDE " + kind_name + " " + op.target + " (" + systems::exclude_mode_name(op.mode) +
                         "): " + std::to_string(op.rows_masked.size()) + " row(s) masked, " +
                         std::to_string(relations.size()) + " relation(s) and " +
                         std::to_string(op.overlay_hidden.size()) + " applied prediction(s) hidden";
            const std::set<uint32_t> masked(op.rows_masked.begin(), op.rows_masked.end());
            if (masked.count(in.row)) {
                st.touches = true;
                if (!in.masked) {
                    in.masked = true;
                    in.masked_by = op.op_id;
                }
            }
            std::set<std::pair<uint32_t, std::string>> listed;
            for (const auto& r : op.removed) {
                if (r.u != in.row && r.v != in.row) continue;
                st.touches = true;
                const uint32_t other = r.u == in.row ? r.v : r.u;
                // Hidden because the other end is masked: said once, below.
                if (masked.count(other) && !masked.count(in.row)) continue;
                if (!listed.insert({other, relation_name(r.type)}).second) continue;
                InspectWitness w;
                w.change = "hidden";
                w.other_row = r.u == in.row ? r.v : r.u;
                w.other_id = im.node_key(w.other_row);
                w.relation = relation_name(r.type);
                w.op_id = op.op_id;
                in.witnesses.push_back(std::move(w));
            }
            if (!masked.count(in.row) && in.row < g0.num_nodes()) {
                std::set<uint32_t> seen;
                for (const auto& e : g0.neighbors(in.row)) {
                    if (!masked.count(e.target) || !seen.insert(e.target).second) continue;
                    st.touches = true;
                    InspectWitness w;
                    w.change = "masked_neighbour";
                    w.other_row = e.target;
                    w.other_id = im.node_key(e.target);
                    w.relation = relation_name(e.type);
                    w.op_id = op.op_id;
                    in.witnesses.push_back(std::move(w));
                }
            }
        }
        in.scope.push_back(std::move(st));
    }
    if (!pinned.empty()) {
        const auto pin = resolve(pinned);
        if (!pin) return refuse(pin.error().code, pin.error().message);
        in.pinned_row = *pin;
        in.pinned_id = im.node_key(*pin);
        const auto route_on = [&](bool baseline) -> std::optional<InspectRoute> {
            auto v = im.exp->view(in.branch, baseline);
            if (!v) return std::nullopt;
            systems::RouteConfig cfg;
            cfg.mode = systems::RouteMode::Shortest;
            const auto r = systems::find_routes(**v, *pin, in.row, cfg);
            InspectRoute out;
            if (r.status == systems::PathStatus::NoPath || r.routes.empty()) {
                out.status = r.status == systems::PathStatus::NoPath || r.status == systems::PathStatus::Found
                                 ? "no_path"
                                 : std::string(systems::path_status_name(r.status));
                return out;
            }
            out.status = r.status == systems::PathStatus::Identical ? "identical" : "found";
            const auto& rt = r.routes.front();
            out.rows = rt.nodes;
            for (const auto n : rt.nodes) out.ids.push_back(im.node_key(n));
            out.cost = rt.cost;
            out.inferred_steps = rt.inferred;
            return out;
        };
        in.before = route_on(true);
        in.after = route_on(false);
        in.rationale_changed = !in.before || !in.after || in.before->status != in.after->status ||
                               in.before->rows != in.after->rows || in.before->cost != in.after->cost;
    }
    in.ok = true;
    return in;
}

std::vector<std::string> render_inspection(const Inspection& in) {
    std::vector<std::string> out;
    if (!in.ok) {
        out.push_back("error[" + in.code + "] " + in.message);
        return out;
    }
    const auto num = [](double v) { return util::json_number(v); };
    out.push_back("passage row " + std::to_string(in.row) + " " + in.passage_id);
    out.push_back("  text: " + in.excerpt);
    out.push_back("branch " + in.branch + " at " + (in.head.size() > 12 ? in.head.substr(0, 12) : in.head) + ", " +
                  std::to_string(in.scope.size()) + " operation(s) in scope");
    for (const auto& st : in.scope)
        out.push_back(std::string("  ") + (st.touches ? "* " : "- ") + st.op_id + " " + st.summary);
    if (in.masked) out.push_back("excluded: masked by " + in.masked_by + "; it takes part in no result on this branch");
    if (in.witnesses.empty()) {
        out.push_back("witnesses: none changed from the baseline");
    } else {
        out.push_back("witnesses: " + std::to_string(in.witnesses.size()) + " changed from the baseline");
        for (const auto& w : in.witnesses) {
            std::string line = "  " + w.change + " " + w.relation + " to row " + std::to_string(w.other_row) + " " +
                               w.other_id + " by " + w.op_id;
            if (w.change == "added" || (!w.proposal.empty() && w.change == "hidden")) {
                line += " (proposal " + w.proposal + ", score " + num(w.score);
                if (!w.roots.empty()) {
                    line += ", roots";
                    for (const auto& r : w.roots) line += " " + r;
                }
                line += ")";
            }
            out.push_back(line);
        }
    }
    if (in.pinned_row) {
        const auto side = [&](const char* label, const std::optional<InspectRoute>& r) {
            std::string line = std::string("  ") + label + ": ";
            if (!r) return line + "unavailable";
            if (r->status != "found" && r->status != "identical") return line + r->status;
            for (std::size_t i = 0; i < r->rows.size(); ++i) line += (i ? " -> " : "") + std::to_string(r->rows[i]);
            line += "  cost " + num(r->cost);
            if (r->inferred_steps) line += ", " + std::to_string(r->inferred_steps) + " inferred step(s)";
            return line;
        };
        out.push_back("rationale from pinned row " + std::to_string(*in.pinned_row) + " " + in.pinned_id + ": " +
                      (in.rationale_changed ? "changed" : "unchanged"));
        out.push_back(side("baseline", in.before));
        out.push_back(side("branch  ", in.after));
    }
    return out;
}

std::string inspection_json(const Inspection& in) {
    JsonWriter w;
    w.begin_object();
    w.key("schema"); w.value("aprn.inspect/1");
    w.key("ok"); w.value(in.ok);
    if (!in.ok) {
        w.key("code"); w.value(in.code);
        w.key("message"); w.value(in.message);
        w.end_object();
        return w.take();
    }
    w.key("branch"); w.value(in.branch);
    w.key("head"); w.value(in.head);
    w.key("row"); w.value(in.row);
    w.key("passage_id"); w.value(in.passage_id);
    w.key("excerpt"); w.value(in.excerpt);
    w.key("masked"); w.value(in.masked);
    w.key("masked_by");
    if (in.masked) w.value(in.masked_by);
    else w.null_value();
    w.key("scope");
    w.begin_array();
    for (const auto& st : in.scope) {
        w.begin_object();
        w.key("op_id"); w.value(st.op_id);
        w.key("kind"); w.value(st.kind);
        w.key("summary"); w.value(st.summary);
        w.key("touches"); w.value(st.touches);
        w.end_object();
    }
    w.end_array();
    w.key("witnesses");
    w.begin_array();
    for (const auto& x : in.witnesses) {
        w.begin_object();
        w.key("change"); w.value(x.change);
        w.key("other_row"); w.value(x.other_row);
        w.key("other_id"); w.value(x.other_id);
        w.key("relation"); w.value(x.relation);
        w.key("op_id"); w.value(x.op_id);
        w.key("proposal");
        if (x.proposal.empty()) w.null_value();
        else w.value(x.proposal);
        w.key("score");
        if (x.proposal.empty()) w.null_value();
        else w.value(x.score);
        w.key("roots");
        w.begin_array();
        for (const auto& r : x.roots) w.value(r);
        w.end_array();
        w.end_object();
    }
    w.end_array();
    const auto route = [&w](const std::optional<InspectRoute>& r) {
        if (!r) {
            w.null_value();
            return;
        }
        w.begin_object();
        w.key("status"); w.value(r->status);
        w.key("rows");
        w.begin_array();
        for (const auto n : r->rows) w.value(n);
        w.end_array();
        w.key("ids");
        w.begin_array();
        for (const auto& i : r->ids) w.value(i);
        w.end_array();
        w.key("cost");
        if (r->rows.empty()) w.null_value();
        else w.value(r->cost);
        w.key("inferred_steps"); w.value(r->inferred_steps);
        w.end_object();
    };
    w.key("pinned");
    if (in.pinned_row) {
        w.begin_object();
        w.key("row"); w.value(*in.pinned_row);
        w.key("passage_id"); w.value(in.pinned_id);
        w.key("baseline"); route(in.before);
        w.key("branch"); route(in.after);
        w.key("changed"); w.value(in.rationale_changed);
        w.end_object();
    } else {
        w.null_value();
    }
    w.key("lines");
    w.begin_array();
    for (const auto& l : render_inspection(in)) w.value(l);
    w.end_array();
    w.end_object();
    return w.take();
}

std::optional<ClientReply> client_command(Session& session, std::string_view line) {
    const auto trim = [](std::string_view v) {
        while (!v.empty() && (v.front() == ' ' || v.front() == '\t')) v.remove_prefix(1);
        while (!v.empty() && (v.back() == ' ' || v.back() == '\t' || v.back() == '\n' || v.back() == '\r'))
            v.remove_suffix(1);
        return v;
    };
    line = trim(line);
    const auto word = [&](std::string_view w) {
        if (line.size() < w.size()) return false;
        for (std::size_t i = 0; i < w.size(); ++i)
            if (std::tolower(static_cast<unsigned char>(line[i])) != w[i]) return false;
        return line.size() == w.size() || line[w.size()] == ' ' || line[w.size()] == '\t';
    };
    const auto join = [](const std::vector<std::string>& lines) {
        std::string out;
        for (const auto& l : lines) {
            if (!out.empty()) out += '\n';
            out += l;
        }
        return out;
    };
    if (word(":inspect")) {
        std::vector<std::string> args;
        std::string_view rest = trim(line.substr(8));
        while (!rest.empty()) {
            const auto sp = rest.find_first_of(" \t");
            args.emplace_back(rest.substr(0, sp));
            rest = sp == std::string_view::npos ? std::string_view{} : trim(rest.substr(sp));
        }
        std::string pinned;
        if (args.size() == 3 && (args[1] == "pin" || args[1] == "PIN")) pinned = args[2];
        else if (args.size() != 1)
            return ClientReply{false, "usage: :inspect ROW [pin ROW] (a row number or a passage key)"};
        const auto in = session.inspect(args[0], pinned);
        return ClientReply{in.ok, join(render_inspection(in))};
    }
    if (word(":cql2")) {
        const std::string_view text = trim(line.substr(5));
        if (text.empty()) return ClientReply{false, "usage: :cql2 STATEMENTS (dialect 2, script mode)"};
        const auto report = session.run(text, true);
        std::vector<std::string> lines;
        for (const auto& o : report.outcomes) {
            if (o.status == "ERROR" && o.diagnostic)
                lines.push_back("error[" + o.diagnostic->code + "] " + o.diagnostic->stage + ": " + o.diagnostic->message);
            else
                lines.push_back(o.text);
        }
        if (!report.complete && report.statements > 0)
            lines.push_back(std::to_string(report.outcomes.size() - 1) + " of " + std::to_string(report.statements) +
                            " statement(s) completed; stopped at the first error");
        return ClientReply{report.complete, join(lines)};
    }
    return std::nullopt;
}

RunReport Session::run(std::string_view text, bool script_mode, std::stop_token stop) {
    impl_->run_stop = std::move(stop);
    struct Reset {
        Impl& i;
        ~Reset() { i.run_stop = {}; }
    } reset{*impl_};
    return run(text, script_mode);
}

RunReport Session::run(std::string_view text, bool script_mode) {
    RunReport rep;
    core::TraceSpan validation(core::TraceStage::Validation);
    const auto checked = check(text, script_mode, environment(), impl_->opt.limits);
    validation.count("statements", checked.statements.size());
    validation.status(checked.error ? "error" : "ok");
    validation.end();
    if (checked.error) {
        const Diagnostic& d = *checked.error;
        Outcome o;
        o.statement = d.statement;
        o.operation_id = impl_->next_op();
        o.status = "ERROR";
        o.kind = "error";
        o.code = d.code;
        o.exit_code = exit_code_for(d.code);
        Failure f{.code = d.code, .stage = d.stage, .message = d.message, .span = d.span};
        // Nothing was pinned: the context is null before execution.
        o.json = Impl::envelope(o.operation_id, "ERROR", {}, {}, Impl::error_json(f));
        o.text = "error[" + d.code + "] " + d.stage + ": " + d.message;
        o.diagnostic = d;
        rep.outcomes.push_back(std::move(o));
        rep.complete = false;
        return rep;
    }
    rep.statements = checked.statements.size();
    for (std::size_t i = 0; i < checked.statements.size(); ++i) {
        // Operational signal aprn_query_seconds: the operation keyword (a
        // query's operation, else the statement kind), lowercase.
        const Statement& st = checked.statements[i].statement;
        std::string op = (st.kind == Kind::Query || st.kind == Kind::Explain) && st.operation
                             ? op_name(st.operation->op)
                             : kind_name(st.kind);
        if (st.kind == Kind::Explain) op = "explain_" + op;
        for (char& ch : op) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
        const auto t0 = std::chrono::steady_clock::now();
        core::TraceSpan span(core::TraceStage::Statement);
        auto o = impl_->execute(checked.statements[i], i);
        std::string status = o.status;
        for (char& ch : status) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
        span.status(status);
        span.end();
        (void)core::metric_observe("aprn_query_seconds", {{"operation", op}, {"mode", "cql2"}, {"status", status}},
                                   std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
        const bool failed = o.status == "ERROR";
        rep.outcomes.push_back(std::move(o));
        if (failed) {
            rep.complete = false;
            break;  // CQL-01: stop at the first error; earlier statements stay done
        }
    }
    return rep;
}

}  // namespace apeiron::query::cql2
