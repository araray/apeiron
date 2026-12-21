// src/query/Executor.cpp
// ============================================================================
// Apeiron — CQL Executor Implementation
// ============================================================================

#include "apeiron/core/AtomicFile.hpp"
#include "apeiron/core/Metrics.hpp"
#include "apeiron/core/Trace.hpp"
#include "apeiron/query/Executor.hpp"
#include "apeiron/query/Lexer.hpp"
#include "apeiron/query/Parser.hpp"
#include "apeiron/core/SimdVec.hpp"
#include "apeiron/systems/CannistraciHebb.hpp"
#include "apeiron/systems/LinkScores.hpp"
#include "apeiron/systems/Routes.hpp"
#include "apeiron/systems/Mapper.hpp"
#include "apeiron/systems/PersistentHomology.hpp"
#include "apeiron/systems/PhysarumSolver.hpp"
#include "apeiron/systems/SheafConsistency.hpp"
#include "apeiron/ui/ForceLayout.hpp"
#include "apeiron/util/Json.hpp"

#include <algorithm>
#include <chrono>
#include <bit>
#include <charconv>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <limits>
#include <map>
#include <set>
#include <sstream>

namespace apeiron::query {

// ---- Internal helpers (file-local) ------------------------------------------

namespace {

std::optional<double> value_as_double(const Value& v) {
    if (auto* i = std::get_if<int64_t>(&v)) return static_cast<double>(*i);
    if (auto* d = std::get_if<double>(&v))   return *d;
    return std::nullopt;
}

std::optional<std::string> value_as_string(const Value& v) {
    if (auto* s = std::get_if<std::string>(&v)) return *s;
    return std::nullopt;
}

bool compare_double(double lhs, CompOp op, double rhs) {
    switch (op) {
        case CompOp::Contains: return false;  // handled by the callers
        case CompOp::Eq:  return lhs == rhs;
        case CompOp::Neq: return lhs != rhs;
        case CompOp::Lt:  return lhs < rhs;
        case CompOp::Gt:  return lhs > rhs;
        case CompOp::Lte: return lhs <= rhs;
        case CompOp::Gte: return lhs >= rhs;
    }
    return false;
}

bool compare_string(const std::string& lhs, CompOp op, const std::string& rhs) {
    switch (op) {
        case CompOp::Contains: return false;  // handled by the callers
        case CompOp::Eq:  return lhs == rhs;
        case CompOp::Neq: return lhs != rhs;
        case CompOp::Lt:  return lhs < rhs;
        case CompOp::Gt:  return lhs > rhs;
        case CompOp::Lte: return lhs <= rhs;
        case CompOp::Gte: return lhs >= rhs;
    }
    return false;
}

std::string edge_type_str(core::EdgeType type) {
    switch (type) {
        case core::EdgeType::Original:     return "Original";
        case core::EdgeType::HNSW:         return "HNSW";
        case core::EdgeType::Hallucinated: return "Hallucinated";
        case core::EdgeType::Physarum:     return "Physarum";
        case core::EdgeType::Manual:        return "Manual";
    }
    return "Unknown";
}

/// ASCII case-insensitive equality (manual, no locale dependency).
bool ascii_iequals(std::string_view a, std::string_view b) {
    if (a.size() != b.size()) {
        return false;
    }
    for (std::size_t i = 0; i < a.size(); ++i) {
        const char ca = a[i];
        const char cb = b[i];
        const char la = (ca >= 'A' && ca <= 'Z') ? static_cast<char>(ca + ('a' - 'A')) : ca;
        const char lb = (cb >= 'A' && cb <= 'Z') ? static_cast<char>(cb + ('a' - 'A')) : cb;
        if (la != lb) {
            return false;
        }
    }
    return true;
}

/// Shared refusal for DML/LOAD statements in a session without mutation
/// hooks (read-only open, or a graph-only test context).
QueryResult read_only_error() {
    return QueryResult{
        .success = false,
        .message = "arena opened read-only: use --write to enable DML",
        .data = {}, .status = Status::Unavailable};
}

/// Pinned refusal for EXPORT SNAPSHOT in a context with no snapshot hook
/// (graph-only test contexts, the C ABI surface): the command needs a
/// live arena session to snapshot, which is a context limitation rather
/// than a --write refusal.
QueryResult snapshot_unavailable_error() {
    return QueryResult{
        .success = false,
        .message = "Snapshot export unavailable in this context: "
                    "EXPORT SNAPSHOT requires a live arena session",
        .data = {}, .status = Status::Unavailable};
}

/// Does `s` end with `suffix`? (std::string(_view)::ends_with is C++20;
/// kept manual to stay compatible with older standards.)
bool ends_with(std::string_view s, std::string_view suffix) {
    return s.size() >= suffix.size() &&
           s.substr(s.size() - suffix.size()) == suffix;
}

/// EdgeType name → raw enum value, or nullopt for an unknown name.
std::optional<uint8_t> parse_edge_type(std::string_view name) {
    if (ascii_iequals(name, "Original"))
        return static_cast<uint8_t>(core::EdgeType::Original);
    if (ascii_iequals(name, "HNSW"))
        return static_cast<uint8_t>(core::EdgeType::HNSW);
    if (ascii_iequals(name, "Hallucinated"))
        return static_cast<uint8_t>(core::EdgeType::Hallucinated);
    if (ascii_iequals(name, "Physarum"))
        return static_cast<uint8_t>(core::EdgeType::Physarum);
    if (ascii_iequals(name, "Manual"))
        return static_cast<uint8_t>(core::EdgeType::Manual);
    return std::nullopt;
}

/// Translate a graph node id to the entity id the Curation hooks speak.
/// A node with no live entity has no Curation target; say so instead of
/// leaking the invalid-entity sentinel into Curation's diagnostics.
std::expected<EntityId, std::string> dml_entity_for_node(
    const ExecutorContext& ctx, uint32_t node_id) {
    const EntityId eid = ctx.node_entity
                             ? ctx.node_entity(node_id)
                             : static_cast<EntityId>(node_id);
    if (eid == kInvalidEntity) {
        return std::unexpected("no such node: " + std::to_string(node_id));
    }
    return eid;
}

/// A DML target: a bare node ordinal (local to the current view) or a
/// protected `E@I` reference, refused as stale unless entity E is alive
/// at incarnation I (spec ID-04; review 7fea3c6 finding 07). The second
/// member is true when the refusal is a stale reference.
std::expected<EntityId, std::pair<std::string, Status>> dml_target(
    const ExecutorContext& ctx, uint32_t id, const std::optional<uint32_t>& inc) {
    if (!inc) {
        auto e = dml_entity_for_node(ctx, id);
        if (!e) return std::unexpected(std::pair{e.error(), Status::InvalidInput});
        return *e;
    }
    const std::string ref = std::to_string(id) + "@" + std::to_string(*inc);
    if (!ctx.entity_incarnation) {
        return std::unexpected(std::pair{
            "protected reference " + ref + " needs an arena session", Status::Unavailable});
    }
    const auto now = ctx.entity_incarnation(static_cast<EntityId>(id));
    if (!now) {
        return std::unexpected(std::pair{
            "stale reference " + ref + ": entity " + std::to_string(id) +
                " is not alive (deleted) or has no indexed vector; nothing changed",
            Status::Stale});
    }
    if (*now != *inc) {
        return std::unexpected(std::pair{
            "stale reference " + ref + ": entity " + std::to_string(id) +
                " is now a different row (incarnation " + std::to_string(*now) +
                "; its id was recycled); nothing changed",
            Status::Stale});
    }
    return static_cast<EntityId>(id);
}

bool eval_func_pred(
    std::string_view name, const std::vector<Value>& args,
    uint32_t node_id, const core::Graph& g) {

    if (name == "connected_to") {
        if (args.empty()) return false;
        auto target = value_as_double(args[0]);
        if (!target) return false;
        return g.has_edge(node_id, static_cast<uint32_t>(*target));
    }
    if (name == "has_edge") {
        // The spec's graph-pattern predicate. The 1-arg form aliases
        // connected_to(N) (per-node adjacency against a fixed id); the
        // 2-arg form is a constant pair test has_edge(a, b).
        if (args.empty()) return false;
        auto a = value_as_double(args[0]);
        if (!a) return false;
        if (args.size() == 1) {
            return g.has_edge(node_id, static_cast<uint32_t>(*a));
        }
        auto b = value_as_double(args[1]);
        if (!b) return false;
        return g.has_edge(static_cast<uint32_t>(*a), static_cast<uint32_t>(*b));
    }
    if (name == "has_type") {
        if (args.empty()) return false;
        auto type_name = value_as_string(args[0]);
        if (!type_name) return false;
        for (auto& e : g.neighbors(node_id)) {
            if (edge_type_str(e.type) == *type_name) return true;
        }
        return false;
    }
    if (name == "isolated") {
        return g.degree(node_id) == 0;
    }
    if (name == "hub") {
        double avg_deg = 0.0;
        uint32_t n = g.num_nodes();
        if (n == 0) return false;
        for (uint32_t i = 0; i < n; ++i)
            avg_deg += static_cast<double>(g.degree(i));
        avg_deg /= static_cast<double>(n);
        return static_cast<double>(g.degree(node_id)) > avg_deg;
    }
    return false;
}

// ---- CONTAINS --------------------------------------------------------------

/// ASCII case-insensitive substring test: does `haystack` contain `needle`?
bool ascii_icontains(std::string_view haystack, std::string_view needle) {
    if (needle.empty()) return true;
    if (needle.size() > haystack.size()) return false;
    const auto eq = [](char a, char b) {
        const char la = (a >= 'A' && a <= 'Z') ? static_cast<char>(a + ('a' - 'A')) : a;
        const char lb = (b >= 'A' && b <= 'Z') ? static_cast<char>(b + ('a' - 'A')) : b;
        return la == lb;
    };
    for (std::size_t i = 0; i + needle.size() <= haystack.size(); ++i) {
        std::size_t j = 0;
        while (j < needle.size() && eq(haystack[i + j], needle[j])) ++j;
        if (j == needle.size()) return true;
    }
    return false;
}

// ---- Compact JSON: top-level key lookup (no third-party parser) ---------------
//
// The metadata blobs written at ingest are compact JSON objects
// ({"year":2020,"author":"Grace"}). These helpers extract a top-level
// key's scalar value without pulling a JSON library into the query layer.

/// Skip a JSON string (opening quote already consumed) and return its
/// unescaped content. Returns nullopt on an unterminated string.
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
                case '"':  out += '"';  break;
                case '\\': out += '\\'; break;
                case '/': out += '/';  break;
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

/// Skip a balanced {...} or [...] value, returning it as raw JSON text.
std::optional<std::string_view> json_skip_composite(
    std::string_view json, std::size_t& pos) {
    const char open = json[pos];
    const char close = (open == '{') ? '}' : ']';
    std::size_t depth = 0;
    const std::size_t start = pos;
    while (pos < json.size()) {
        const char c = json[pos];
        if (c == '"') {
            // Skip string content (keys or string values inside the composite).
            ++pos;
            while (pos < json.size() && json[pos] != '"') {
                if (json[pos] == '\\' && pos + 1 < json.size()) ++pos;
                ++pos;
            }
            if (pos >= json.size()) return std::nullopt;
        } else if (c == open) {
            ++depth;
        } else if (c == close) {
            --depth;
            if (depth == 0) return json.substr(start, pos + 1 - start);
        }
        ++pos;
    }
    return std::nullopt;  // unbalanced
}

/// Extract a top-level key's value from a compact JSON object.
/// Numbers map to int64/double, strings are unescaped, true/false map to the
/// strings "true"/"false", null and absent keys return nullopt, and nested
/// objects/arrays are returned as raw JSON text.
std::optional<Value> json_top_level_value(
    std::string_view json, std::string_view key) {
    std::size_t pos = 0;
    auto skip_ws = [&] {
        while (pos < json.size() &&
               (json[pos] == ' ' || json[pos] == '\t' ||
                json[pos] == '\n' || json[pos] == '\r')) {
            ++pos;
        }
    };
    skip_ws();
    if (pos >= json.size() || json[pos] != '{') return std::nullopt;
    ++pos;
    while (true) {
        skip_ws();
        if (pos < json.size() && json[pos] == '}') return std::nullopt;  // key absent
        if (pos >= json.size() || json[pos] != '"') return std::nullopt;
        ++pos;
        auto k = json_read_string(json, pos);
        if (!k) return std::nullopt;
        skip_ws();
        if (pos >= json.size() || json[pos] != ':') return std::nullopt;
        ++pos;
        skip_ws();
        if (pos >= json.size()) return std::nullopt;

        if (*k == key) {
            const char c = json[pos];
            if (c == '"') {
                ++pos;
                auto s = json_read_string(json, pos);
                if (!s) return std::nullopt;
                return Value{std::move(*s)};
            }
            if (c == '{' || c == '[') {
                auto raw = json_skip_composite(json, pos);
                if (!raw) return std::nullopt;
                return Value{std::string(*raw)};
            }
            if (json.compare(pos, 4, "true") == 0) {
                return Value{std::string{"true"}};
            }
            if (json.compare(pos, 5, "false") == 0) {
                return Value{std::string{"false"}};
            }
            if (json.compare(pos, 4, "null") == 0) {
                return std::nullopt;
            }
            // Number literal: [print till ,}] terminator.
            const std::size_t nstart = pos;
            while (pos < json.size() && json[pos] != ',' && json[pos] != '}')
                ++pos;
            const std::string num(json.substr(nstart, pos - nstart));
            double d = 0.0;
            const auto res = std::from_chars(
                num.data(), num.data() + num.size(), d);
            if (res.ec != std::errc{}) return std::nullopt;
            if (num.find_first_of(".eE") == std::string::npos) {
                return Value{static_cast<int64_t>(d)};
            }
            return Value{d};
        }

        // Not the wanted key: skip this value.
        const char c = json[pos];
        if (c == '"') {
            ++pos;
            if (!json_read_string(json, pos)) return std::nullopt;
        } else if (c == '{' || c == '[') {
            if (!json_skip_composite(json, pos)) return std::nullopt;
        } else if (json.compare(pos, 4, "true") == 0 ||
                   json.compare(pos, 5, "false") == 0 ||
                   json.compare(pos, 4, "null") == 0) {
            // Literal keywords: skip the longest match.
            pos += static_cast<std::size_t>(
                (json.compare(pos, 4, "true") == 0 ||
                 json.compare(pos, 4, "null") == 0)
                    ? 4 : 5);
        } else {
            while (pos < json.size() && json[pos] != ',' && json[pos] != '}')
                ++pos;
        }
        skip_ws();
        if (pos < json.size() && json[pos] == ',') {
            ++pos;
            continue;
        }
        if (pos < json.size() && json[pos] == '}') return std::nullopt;
        return std::nullopt;
    }
}

/// Format a double the way the aggregate table renders it (used by
/// compare_metadata_value's numeric CONTAINS path too).
std::string format_double(double v) {
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(3) << v;
    return oss.str();
}

/// Compare a metadata/JSON value against a query literal. Numbers compare
/// numerically (a JSON string that parses as a number coerces); strings
/// compare exactly, except CONTAINS which is a case-insensitive substring.
bool compare_metadata_value(const Value& lhs, CompOp op, const Value& rhs) {
    if (op == CompOp::Contains) {
        auto ls = value_as_string(lhs);
        auto rs = value_as_string(rhs);
        if (ls && rs) return ascii_icontains(*ls, *rs);
        auto ld = value_as_double(lhs);
        auto rd = value_as_double(rhs);
        if (ld && rd) {
            return ascii_icontains(format_double(*ld), format_double(*rd));
        }
        return false;
    }
    auto ld = value_as_double(lhs);
    auto rd = value_as_double(rhs);
    if (ld && rd) return compare_double(*ld, op, *rd);
    auto ls = value_as_string(lhs);
    auto rs = value_as_string(rhs);
    if (ls && rs) return compare_string(*ls, op, *rs);
    // Mixed number/string: try coercing the string side to a number.
    if (ld && rs) {
        double parsed = 0.0;
        const auto res = std::from_chars(
            rs->data(), rs->data() + rs->size(), parsed);
        if (res.ec == std::errc{}) return compare_double(*ld, op, parsed);
    }
    if (ls && rd) {
        double parsed = 0.0;
        const auto res = std::from_chars(
            ls->data(), ls->data() + ls->size(), parsed);
        if (res.ec == std::errc{}) return compare_double(parsed, op, *rd);
    }
    return false;
}

// ---- SELECT aggregation ------------------------------------------------------

/// Field descriptor for aggregation validation: name + numeric-ness.
struct FieldSpec {
    const char* name;
    bool numeric;
};

constexpr FieldSpec kNodeAggFields[] = {
    {"degree", true}, {"community", true}, {"cluster_id", true},
    {"node_id", true}, {"id", true},
};
constexpr FieldSpec kEdgeAggFields[] = {
    {"weight", true}, {"conductivity", true}, {"length", true},
    {"source", true}, {"src", true}, {"target", true}, {"dst", true},
    {"type", false},
};
constexpr FieldSpec kClusterAggFields[] = {
    {"cluster_id", true}, {"member_count", true}, {"center_value", true},
};

const FieldSpec* find_field_spec(
    const FieldSpec* specs, std::size_t n, const std::string& field) {
    for (std::size_t i = 0; i < n; ++i) {
        if (field == specs[i].name) return &specs[i];
    }
    return nullptr;
}

std::optional<Value> node_row_field(const NodeRow& r, const std::string& f) {
    if (f == "degree")    return Value{static_cast<int64_t>(r.degree)};
    if (f == "community" || f == "cluster_id")
        return Value{static_cast<int64_t>(r.community)};
    if (f == "node_id" || f == "id")
        return Value{static_cast<int64_t>(r.node_id)};
    return std::nullopt;
}

std::optional<Value> edge_row_field(const EdgeRow& r, const std::string& f) {
    if (f == "weight")        return Value{static_cast<double>(r.weight)};
    if (f == "conductivity")  return Value{static_cast<double>(r.conductivity)};
    if (f == "source" || f == "src")
        return Value{static_cast<int64_t>(r.source)};
    if (f == "target" || f == "dst")
        return Value{static_cast<int64_t>(r.target)};
    if (f == "type")
        return Value{edge_type_str(static_cast<core::EdgeType>(r.type))};
    return std::nullopt;
}

std::optional<Value> cluster_row_field(
    const ClusterRow& r, const std::string& f) {
    if (f == "cluster_id")    return Value{static_cast<int64_t>(r.cluster_id)};
    if (f == "member_count")  return Value{static_cast<int64_t>(r.member_count)};
    if (f == "center_value")  return Value{static_cast<double>(r.center_value)};
    return std::nullopt;
}

/// Format a Value for the aggregate/group table.
std::string format_value(const Value& v) {
    if (auto* i = std::get_if<int64_t>(&v)) return std::to_string(*i);
    if (auto* d = std::get_if<double>(&v)) return format_double(*d);
    return std::get<std::string>(v);
}

/// Uppercase a field name for table headers (ASCII only).
std::string upper_field(std::string_view f) {
    std::string out(f);
    for (char& c : out) {
        if (c >= 'a' && c <= 'z') c = static_cast<char>(c - ('a' - 'A'));
    }
    return out;
}

/// Per-group accumulator state for one aggregate item.
struct AggState {
    uint64_t rows = 0;         // Rows in the group (COUNT(*))
    uint64_t numeric_seen = 0;  // Rows contributing a numeric value
    double   sum = 0.0;
    double   min = 0.0;
    double   max = 0.0;
};

/// Fold one row's field value into an aggregate accumulator.
void agg_accumulate(
    AggState& st, const SelectItem& item, const std::optional<Value>& v) {
    ++st.rows;
    if (item.kind == SelectItem::Kind::Count && !item.field.empty()) {
        // COUNT(field): only rows where the field resolves.
        if (!v) --st.rows;
    }
    if (!v) return;
    auto d = value_as_double(*v);
    if (!d) return;  // String field under a numeric aggregate: skipped.
    ++st.numeric_seen;
    st.sum += *d;
    if (st.numeric_seen == 1 || *d < st.min) st.min = *d;
    if (st.numeric_seen == 1 || *d > st.max) st.max = *d;
}

/// Render one aggregate's final value for the table.
std::string agg_finish(const SelectItem& item, const AggState& st) {
    switch (item.kind) {
        case SelectItem::Kind::Count:
            return std::to_string(st.rows);
        case SelectItem::Kind::Sum:
            return st.numeric_seen > 0 ? format_double(st.sum) : "0";
        case SelectItem::Kind::Avg:
            return st.numeric_seen > 0
                ? format_double(st.sum / static_cast<double>(st.numeric_seen))
                : "-";
        case SelectItem::Kind::Min:
            return st.numeric_seen > 0 ? format_double(st.min) : "-";
        case SelectItem::Kind::Max:
            return st.numeric_seen > 0 ? format_double(st.max) : "-";
        default:
            return "?";
    }
}

/// Column header for one select item.
std::string agg_header(const SelectItem& item) {
    switch (item.kind) {
        case SelectItem::Kind::Count:
            return "COUNT(" + (item.field.empty() ? "*" : item.field) + ")";
        case SelectItem::Kind::Avg:   return "AVG(" + item.field + ")";
        case SelectItem::Kind::Sum:   return "SUM(" + item.field + ")";
        case SelectItem::Kind::Min:   return "MIN(" + item.field + ")";
        case SelectItem::Kind::Max:   return "MAX(" + item.field + ")";
        default: return "?";
    }
}

/// One output row of the aggregate table: group key (optional) + per-item states.
struct AggGroup {
    std::optional<Value> key;   // GROUP BY value (nullopt without GROUP BY)
    std::vector<AggState> cells;
};

/// Compute and render the aggregate table for a collected row set.
/// `field_of` maps a row to its value for a field name. Returns a
/// message-rendered result (data stays monostate, like STATS/HELP).
template<typename Row, typename FieldFn>
QueryResult render_aggregates(
    const std::vector<Row>& rows, const SelectStmt& stmt, FieldFn field_of) {

    // One accumulator column per select item, group order = first appearance.
    std::vector<AggGroup> groups;
    for (const auto& row : rows) {
        std::optional<Value> key;
        if (!stmt.group_by.empty()) {
            key = field_of(row, stmt.group_by);
        }
        AggGroup* grp = nullptr;
        for (auto& g : groups) {
            const bool same = (g.key.has_value() == key.has_value()) &&
                (!key || format_value(*g.key) == format_value(*key));
            if (same) { grp = &g; break; }
        }
        if (!grp) {
            groups.push_back(AggGroup{
                .key = key,
                .cells = std::vector<AggState>(stmt.items.size())});
            grp = &groups.back();
        }
        for (std::size_t i = 0; i < stmt.items.size(); ++i) {
            const auto& item = stmt.items[i];
            if (!item.is_aggregate()) continue;  // GROUP BY column: no cell
            agg_accumulate(grp->cells[i], item, field_of(row, item.field));
        }
    }

    // Paging over groups (LIMIT/OFFSET).
    const auto total = groups.size();
    std::size_t begin = std::min<std::size_t>(stmt.offset, total);
    std::size_t end = total;
    if (stmt.limit > 0)
        end = std::min<std::size_t>(begin + stmt.limit, total);
    const std::size_t shown = (end > begin) ? end - begin : 0;

    std::ostringstream oss;
    oss << shown << " group(s)";
    if (total > shown) oss << " of " << total;
    oss << "\n  ";
    if (!stmt.group_by.empty())
        oss << std::left << std::setw(14) << upper_field(stmt.group_by);
    for (const auto& item : stmt.items) {
        if (!item.is_aggregate()) continue;
        oss << std::left << std::setw(14) << agg_header(item);
    }
    oss << "\n";
    for (std::size_t gi = begin; gi < end; ++gi) {
        const auto& g = groups[gi];
        oss << "  ";
        if (!stmt.group_by.empty()) {
            if (g.key)
                oss << std::left << std::setw(14) << format_value(*g.key);
            else
                oss << std::left << std::setw(14) << "(missing)";
        }
        for (std::size_t i = 0; i < stmt.items.size(); ++i) {
            if (!stmt.items[i].is_aggregate()) continue;
            oss << std::left << std::setw(14) << agg_finish(stmt.items[i], g.cells[i]);
        }
        oss << "\n";
    }

    return QueryResult{.success = true,
                      .message = oss.str(),
                      .data = {}};
}

/// Validate select items against a field table; returns an error message on
/// an unknown field or a non-numeric field under AVG/SUM/MIN/MAX.
std::optional<std::string> validate_agg_items(
    const SelectStmt& stmt, const FieldSpec* specs, std::size_t n) {
    for (const auto& item : stmt.items) {
        if (!item.is_aggregate()) continue;
        const bool needs_value = item.kind != SelectItem::Kind::Count ||
                                !item.field.empty();
        if (needs_value) {
            const auto* spec = find_field_spec(specs, n, item.field);
            if (!spec)
                return "Unknown aggregation field '" + item.field + "'";
            if (spec->numeric) continue;
            if (item.kind == SelectItem::Kind::Count) continue;  // COUNT(field) ok
            return "Aggregate " + agg_header(item) +
                   " needs a numeric field";
        }
    }
    if (!stmt.group_by.empty()) {
        if (!find_field_spec(specs, n, stmt.group_by))
            return "Unknown GROUP BY field '" + stmt.group_by + "'";
    }
    return std::nullopt;
}

/// Apply LIMIT/OFFSET to a collected row vector.
template<typename Row>
void apply_paging(std::vector<Row>& rows, uint32_t limit, uint32_t offset) {
    if (offset > 0) {
        rows.erase(rows.begin(),
                  rows.begin() + static_cast<std::ptrdiff_t>(
                      std::min<std::size_t>(offset, rows.size())));
    }
    if (limit > 0 && rows.size() > static_cast<std::size_t>(limit)) {
        rows.resize(static_cast<std::size_t>(limit));
    }
}

// ---- EXPORT CSV rendering -----------------------------------------------------
//
// Column sets mirror QueryResult::format_json() exactly; numbers use the
// same util::json_number shortest round-trip form so a CSV cell and the
// matching JSON cell render identically.

/// CSV cells of a node row.
std::vector<std::string> csv_row(const NodeRow& r) {
    return {std::to_string(r.node_id), std::to_string(r.degree),
            std::to_string(r.community), util::json_number(r.ch_score),
            r.text_snippet, r.ref};
}

/// CSV cells of an edge row.
std::vector<std::string> csv_row(const EdgeRow& r) {
    return {std::to_string(r.source), std::to_string(r.target),
            util::json_number(r.weight), util::json_number(r.conductivity),
            util::edge_type_name(r.type), relation_key_hex(r.key), r.suppressed, r.assertions};
}

/// CSV cells of a cluster row (members joined with ';').
std::vector<std::string> csv_row(const ClusterRow& r) {
    std::string members;
    for (uint32_t i = 0; i < r.members.size(); ++i) {
        if (i > 0) members += ';';
        members += std::to_string(r.members[i]);
    }
    return {std::to_string(r.cluster_id), std::to_string(r.member_count),
            util::json_number(r.center_value), members};
}

/// Render a header + row set as CSV text (fields escaped by util::csv_field).
std::string render_csv(
    const std::vector<std::string>& header,
    const std::vector<std::vector<std::string>>& rows) {
    std::ostringstream oss;
    for (std::size_t i = 0; i < header.size(); ++i) {
        if (i > 0) oss << ',';
        oss << util::csv_field(header[i]);
    }
    oss << '\n';
    for (const auto& row : rows) {
        for (std::size_t i = 0; i < row.size(); ++i) {
            if (i > 0) oss << ',';
            oss << util::csv_field(row[i]);
        }
        oss << '\n';
    }
    return oss.str();
}

} // anonymous namespace

std::optional<Value> metadata_value(std::string_view json, std::string_view key) {
    return json_top_level_value(json, key);
}

// ---- QueryResult::format ----------------------------------------------------

std::string QueryResult::format() const {
    if (!success) return "Error: " + message;

    std::ostringstream oss;
    std::visit([&](auto& d) {
        using T = std::decay_t<decltype(d)>;

        if constexpr (std::is_same_v<T, std::monostate>) {
            oss << message;
        } else if constexpr (std::is_same_v<T, std::vector<NodeRow>>) {
            oss << message << "\n";
            if (d.empty()) { oss << "  (no matching nodes)"; return; }
            bool has_text = std::any_of(
                d.begin(), d.end(),
                [](const NodeRow& row) { return !row.text_snippet.empty(); });
            const bool has_ref = std::any_of(
                d.begin(), d.end(), [](const NodeRow& row) { return !row.ref.empty(); });
            oss << "  " << std::left
                << std::setw(8) << "NODE" << std::setw(8) << "DEGREE"
                << std::setw(10) << "COMMUNITY"
                << (has_ref ? "REF       " : "")
                << (has_text ? "  TEXT" : "") << "\n";
            auto shown = std::min(d.size(), std::size_t{50});
            for (std::size_t i = 0; i < shown; ++i) {
                oss << "  " << std::left << std::setw(8) << d[i].node_id
                    << std::setw(8) << d[i].degree
                    << std::setw(10) << d[i].community;
                if (has_ref) oss << std::setw(10) << d[i].ref;
                if (has_text && !d[i].text_snippet.empty())
                    oss << "  " << d[i].text_snippet;
                oss << "\n";
            }
            if (d.size() > shown)
                oss << "  ... and " << (d.size() - shown) << " more\n";
        } else if constexpr (std::is_same_v<T, std::vector<EdgeRow>>) {
            oss << message << "\n";
            if (d.empty()) { oss << "  (no matching edges)"; return; }
            oss << "  " << std::left
                << std::setw(8) << "SRC" << std::setw(8) << "DST"
                << std::setw(10) << "WEIGHT" << std::setw(12) << "TYPE" << "\n";
            auto shown = std::min(d.size(), std::size_t{50});
            for (std::size_t i = 0; i < shown; ++i)
                oss << "  " << std::left << std::setw(8) << d[i].source
                    << std::setw(8) << d[i].target
                    << std::setw(10) << std::fixed << std::setprecision(3) << d[i].weight
                    << std::setw(12) << edge_type_str(static_cast<core::EdgeType>(d[i].type))
                    << (d[i].suppressed.empty() ? "" : "suppresses " + d[i].suppressed)
                    << (d[i].assertions.empty()
                            ? ""
                            : std::string(d[i].suppressed.empty() ? "" : "  ") + "assertions " +
                                  d[i].assertions)
                    << "\n";
            if (d.size() > shown)
                oss << "  ... and " << (d.size() - shown) << " more\n";
        } else if constexpr (std::is_same_v<T, std::vector<ClusterRow>>) {
            oss << message << "\n";
            if (d.empty()) { oss << "  (no clusters)"; return; }
            for (auto& c : d)
                oss << "  Cluster " << c.cluster_id << ": " << c.member_count
                    << " members (center=" << std::fixed << std::setprecision(3)
                    << c.center_value << ")\n";
        } else if constexpr (std::is_same_v<T, PathResult>) {
            oss << message << "\n";
            if (d.path.empty()) { oss << "  No path found."; return; }
            oss << "  Path (" << d.hops << (d.hops == 1 ? " hop" : " hops") << "): ";
            for (std::size_t i = 0; i < d.path.size(); ++i) {
                if (i > 0) oss << " -> ";
                oss << d.path[i];
            }
            if (d.mode == "flow") {
                oss << "\n  Length: " << std::fixed << std::setprecision(4) << d.length
                    << "  |  Bottleneck conductivity: " << d.total_conductivity
                    << "  |  Alive edges: " << d.alive_edges
                    << "  |  Updates: " << d.iterations
                    << "  |  Conservation error: " << std::scientific
                    << std::setprecision(2) << d.conservation_error << std::defaultfloat;
            } else {
                oss << "\n  Cost: " << std::setprecision(6) << d.cost << " (" << d.cost_model
                    << ")  |  Length: " << d.length << "  |  Bottleneck weight: ";
                if (d.bottleneck) oss << *d.bottleneck;
                else oss << "none";
                oss << "  |  Settled: " << d.settled;
            }
            for (const auto& st : d.steps) {
                oss << "\n    " << st.source << (st.symmetric ? " -- " : " -> ") << st.target
                    << "  " << util::edge_type_name(st.type) << "  length=" << std::setprecision(6)
                    << st.length << "  weight=" << st.weight << "  cost=" << st.cost;
            }
            if (d.routes.size() > 1) {
                oss << "\n  Routes" << (d.exact ? "" : " (not the exact top-k)") << ":";
                for (std::size_t i = 0; i < d.routes.size(); ++i) {
                    const auto& rt = d.routes[i];
                    oss << "\n    " << (i + 1) << ". ";
                    for (std::size_t j = 0; j < rt.path.size(); ++j) oss << (j ? " -> " : "") << rt.path[j];
                    oss << "  cost=" << std::setprecision(6) << rt.cost << "  hops=" << rt.hops
                        << "  overlap=" << std::setprecision(3) << rt.overlap;
                    if (rt.inferred) oss << "  predicted steps=" << rt.inferred;
                }
            }
        } else if constexpr (std::is_same_v<T, PredictionResult>) {
            oss << message << "\n  Candidates evaluated: " << d.candidates_evaluated
                << "  |  At or above threshold: " << d.candidates_above_threshold
                << "  |  Proposals: " << d.proposals.size()
                << "  |  Links inserted: " << d.links_inserted << "\n";
            if (!d.proposals.empty()) {
                oss << "  Top proposals:\n";
                auto shown = std::min(d.proposals.size(), std::size_t{20});
                for (std::size_t i = 0; i < shown; ++i) {
                    const auto& p = d.proposals[i];
                    oss << "    " << p.source << " -- " << p.target << "  score="
                        << std::fixed << std::setprecision(4) << p.score
                        << std::defaultfloat << "  paths=" << p.paths;
                    if (!p.witnesses.empty()) {
                        oss << "  via ";
                        const auto& w = p.witnesses.front();
                        for (std::size_t k = 1; k + 1 < w.size(); ++k)
                            oss << (k > 1 ? "-" : "") << w[k];
                    }
                    oss << "\n";
                }
                if (d.proposals.size() > shown)
                    oss << "    ... and " << (d.proposals.size() - shown) << " more\n";
            }
        } else if constexpr (std::is_same_v<T, LinkExplanationResult>) {
            oss << message << "\n";
            if (!d.adjacent && !d.internal.empty()) {
                oss << "  Internal nodes (degree, d_i, d_e; external neighbors):\n";
                for (const auto& i : d.internal) {
                    oss << "    " << i.node << "  d=" << i.degree << "  d_i=" << i.d_internal
                        << "  d_e=" << i.d_external;
                    if (!i.external.empty()) {
                        oss << "  external ";
                        for (std::size_t k = 0; k < i.external.size(); ++k)
                            oss << (k ? "," : "") << i.external[k];
                    }
                    oss << "\n";
                }
                oss << "  Paths (contribution):\n";
                const bool per_path = d.contributions.size() == d.paths.size();
                for (std::size_t k = 0; k < d.paths.size(); ++k) {
                    oss << "    ";
                    for (std::size_t j = 0; j < d.paths[k].size(); ++j)
                        oss << (j ? " - " : "") << d.paths[k][j];
                    if (per_path) oss << "  " << std::setprecision(6) << d.contributions[k];
                    oss << "\n";
                }
            }
        } else if constexpr (std::is_same_v<T, HomologyResult>) {
            oss << message << "\n"
                << "  Completed radius: " << d.completed_radius
                << (d.requested_radius >= 0.0f
                        ? " of " + std::to_string(d.requested_radius) + " requested"
                        : std::string{" (automatic)"})
                << "  |  Edges: " << d.edges << "  |  Triangles: " << d.triangles
                << "  |  Field: Z/2\n"
                << d.barcode_text;
        } else if constexpr (std::is_same_v<T, ConsistencyQueryResult>) {
            oss << message << "\n" << d.report_text;
        } else if constexpr (std::is_same_v<T, SubgraphResult>) {
            oss << message << "\n";
            if (d.nodes.empty()) {
                oss << "  (no nodes)";
            } else {
                oss << "  " << std::left
                    << std::setw(8) << "NODE" << std::setw(8) << "DEGREE"
                    << std::setw(10) << "COMMUNITY" << "\n";
                auto shown_n = std::min(d.nodes.size(), std::size_t{50});
                for (std::size_t i = 0; i < shown_n; ++i)
                    oss << "  " << std::left << std::setw(8) << d.nodes[i].node_id
                        << std::setw(8) << d.nodes[i].degree
                        << std::setw(10) << d.nodes[i].community << "\n";
                if (d.nodes.size() > shown_n)
                    oss << "  ... and " << (d.nodes.size() - shown_n) << " more\n";
            }
            oss << "\n";
            if (d.edges.empty()) {
                oss << "  (no edges)";
            } else {
                oss << "  " << std::left
                    << std::setw(8) << "SRC" << std::setw(8) << "DST"
                    << std::setw(10) << "WEIGHT" << std::setw(12) << "TYPE" << "\n";
                auto shown_e = std::min(d.edges.size(), std::size_t{50});
                for (std::size_t i = 0; i < shown_e; ++i)
                    oss << "  " << std::left << std::setw(8) << d.edges[i].source
                        << std::setw(8) << d.edges[i].target
                        << std::setw(10) << std::fixed << std::setprecision(3) << d.edges[i].weight
                        << std::setw(12) << edge_type_str(static_cast<core::EdgeType>(d.edges[i].type))
                        << (d.edges[i].suppressed.empty() ? "" : "suppresses " + d.edges[i].suppressed)
                        << "\n";
                if (d.edges.size() > shown_e)
                    oss << "  ... and " << (d.edges.size() - shown_e) << " more\n";
            }
        } else if constexpr (std::is_same_v<T, LayoutResult>) {
            oss << message << "\n";
            if (d.positions.empty()) { oss << "  (no positions)"; return; }
            oss << "  " << std::left
                << std::setw(8) << "NODE" << std::setw(12) << "X"
                << std::setw(12) << "Y" << "\n";
            auto shown = std::min(d.positions.size(), std::size_t{50});
            for (std::size_t i = 0; i < shown; ++i)
                oss << "  " << std::left << std::setw(8) << d.positions[i].node_id
                    << std::setw(12) << std::fixed << std::setprecision(3) << d.positions[i].x
                    << std::setw(12) << d.positions[i].y << "\n";
            if (d.positions.size() > shown)
                oss << "  ... and " << (d.positions.size() - shown) << " more\n";
        }
    }, data);
    return oss.str();
}

// ---- QueryResult::format_json (T2-12 serialization region) ---------------------

namespace {

/// Render one result row as a JSON array (no outer whitespace). Row shapes
/// mirror the variant's columns; list-shaped fields (members, path,
/// proposals) nest as arrays.
std::string node_row_json(const NodeRow& r) {
    util::JsonWriter w;
    w.begin_array();
    w.value(r.node_id);
    w.value(r.degree);
    w.value(r.community);
    w.value(r.ch_score);
    w.value(r.text_snippet);
    if (r.ref.empty()) w.null_value(); else w.value(r.ref);
    w.end_array();
    return w.take();
}

std::string edge_row_json(const EdgeRow& r) {
    util::JsonWriter w;
    w.begin_array();
    w.value(r.source);
    w.value(r.target);
    w.value(r.weight);
    w.value(r.conductivity);
    w.value(util::edge_type_name(r.type));
    w.value(relation_key_hex(r.key));
    w.value(r.suppressed);
    w.value(r.assertions);
    w.end_array();
    return w.take();
}

std::string cluster_row_json(const ClusterRow& r) {
    util::JsonWriter w;
    w.begin_array();
    w.value(r.cluster_id);
    w.value(r.member_count);
    w.value(r.center_value);
    w.begin_array();
    for (uint32_t m : r.members) w.value(m);
    w.end_array();
    w.end_array();
    return w.take();
}

void write_steps(util::JsonWriter& w, const std::vector<PathResult::Step>& steps);

void write_optional(util::JsonWriter& w, const std::optional<double>& v) {
    if (v) w.value(*v);
    else w.null_value();
}

void write_steps(util::JsonWriter& w, const std::vector<PathResult::Step>& steps) {
    w.begin_array();
    for (const auto& st : steps) {
        w.begin_object();
        w.key("source");
        w.value(st.source);
        w.key("target");
        w.value(st.target);
        w.key("type");
        w.value(util::edge_type_name(st.type));
        w.key("symmetric");
        w.value(st.symmetric);
        w.key("key");
        w.value(relation_key_hex(st.key));
        w.key("length");
        w.value(st.length);
        w.key("weight");
        w.value(st.weight);
        w.key("cost");
        w.value(st.cost);
        w.end_object();
    }
    w.end_array();
}

std::string path_row_json(const PathResult& r) {
    util::JsonWriter w;
    w.begin_array();
    w.begin_array();
    for (uint32_t n : r.path) w.value(n);
    w.end_array();
    w.value(r.total_conductivity);
    w.value(r.alive_edges);
    w.value(r.iterations);
    w.value(r.status);
    w.value(r.hops);
    w.value(r.length);
    w.value(r.mode);
    w.value(r.cost_model);
    w.value(r.cost);
    write_optional(w, r.bottleneck);
    write_steps(w, r.steps);
    w.begin_array();
    for (const auto& rt : r.routes) {
        w.begin_object();
        w.key("path");
        w.begin_array();
        for (const auto n : rt.path) w.value(n);
        w.end_array();
        w.key("cost");
        w.value(rt.cost);
        w.key("length");
        w.value(rt.length);
        w.key("hops");
        w.value(rt.hops);
        w.key("bottleneck");
        write_optional(w, rt.bottleneck);
        w.key("inferred");
        w.value(rt.inferred);
        w.key("overlap");
        w.value(rt.overlap);
        w.key("steps");
        write_steps(w, rt.steps);
        w.end_object();
    }
    w.end_array();
    w.value(r.settled);
    w.value(r.exact);
    w.begin_array();
    for (const auto& t : r.excluded_types) w.value(t);
    w.end_array();
    w.end_array();
    return w.take();
}

std::string prediction_row_json(const PredictionResult& r) {
    util::JsonWriter w;
    w.begin_array();
    w.begin_array();
    // legacy_cn_v1 is a float score (as its engine always was): written at
    // float precision, so 1/3 reads 0.33333334, not 0.3333333432674408.
    const bool single = r.algorithm == "legacy_cn_v1";
    for (const auto& p : r.proposals) {
        w.begin_array();
        w.value(p.source);
        w.value(p.target);
        if (single) w.value(static_cast<float>(p.score));
        else w.value(p.score);
        w.value(p.paths);
        w.value(p.internal);
        w.begin_array();
        for (const auto& path : p.witnesses) {
            w.begin_array();
            for (const auto x : path) w.value(x);
            w.end_array();
        }
        w.end_array();
        w.end_array();
    }
    w.end_array();
    w.value(r.candidates_evaluated);
    w.value(r.links_inserted);
    w.value(r.algorithm);
    w.value(r.status);
    w.value(r.candidates_above_threshold);
    w.value(r.next_source);
    w.value(r.universe);
    w.value(r.wedge_estimate);
    w.value(r.l3_estimate);
    w.value(r.incomplete_pairs);
    w.end_array();
    return w.take();
}

std::string explanation_row_json(const LinkExplanationResult& r) {
    util::JsonWriter w;
    w.begin_array();
    w.value(r.method);
    w.value(r.source);
    w.value(r.target);
    w.value(r.adjacent);
    w.value(r.score);
    w.begin_array();
    for (const auto& path : r.paths) {
        w.begin_array();
        for (const auto x : path) w.value(x);
        w.end_array();
    }
    w.end_array();
    w.begin_array();
    for (const auto c : r.contributions) w.value(c);
    w.end_array();
    w.begin_array();
    for (const auto& i : r.internal) {
        w.begin_object();
        w.key("node");
        w.value(i.node);
        w.key("degree");
        w.value(i.degree);
        w.key("d_internal");
        w.value(i.d_internal);
        w.key("d_external");
        w.value(i.d_external);
        w.key("external");
        w.begin_array();
        for (const auto x : i.external) w.value(x);
        w.end_array();
        w.end_object();
    }
    w.end_array();
    w.begin_array();
    for (const auto x : r.excluded_nodes) w.value(x);
    w.end_array();
    w.begin_array();
    for (const auto& [a, b] : r.excluded_edges) {
        w.begin_array();
        w.value(a);
        w.value(b);
        w.end_array();
    }
    w.end_array();
    if (r.baseline_score) w.value(*r.baseline_score);
    else w.null_value();
    w.end_array();
    return w.take();
}

std::string homology_row_json(const HomologyResult& r) {
    util::JsonWriter w;
    w.begin_array();
    // H1 not computed (refused, or stopped before it): its numbers are
    // unknown, so they are null rather than a zero that reads as "no loops"
    // (review 7fea3c6 finding 09).
    const bool h1_known = r.status == "complete" || r.status == "truncated";
    w.value(r.betti_0);
    if (h1_known) w.value(r.betti_1); else w.null_value();
    w.value(r.total_intervals);
    w.value(r.max_persistence_0);
    if (h1_known) w.value(r.max_persistence_1); else w.null_value();
    w.value(r.barcode_text);
    w.value(r.status);
    w.value(r.completed_radius);
    w.value(r.edges);
    w.value(r.triangles);
    w.value(r.suggested_radius);
    w.end_array();
    return w.take();
}

std::string consistency_row_json(const ConsistencyQueryResult& r) {
    util::JsonWriter w;
    w.begin_array();
    w.value(r.nodes_examined);
    w.value(r.edges_examined);
    w.value(r.flagged_count);
    w.value(r.consistent_components);
    w.value(r.total_components);
    w.value(r.inconsistent_edges);
    w.value(r.mean_delta);
    w.value(r.max_delta);
    w.value(r.frobenius_norm);
    w.value(r.threshold);
    w.value(r.restriction_mode);
    w.value(r.h1_dimension);
    w.value(r.metadata_disagree_edges);
    w.value(r.metadata_no_shared_edges);
    w.value(r.metadata_conflict_fields);
    w.value(r.report_text);
    w.value(r.field);
    w.value(r.active_rows);
    w.value(r.rank_method);
    w.value(r.parity_classes);
    w.value(r.parity_fields);
    w.value(r.skipped_fields);
    w.end_array();
    return w.take();
}

/// SUBGRAPH row: one row, two nested arrays — the node rows then the
/// edge rows (the PathResult shape: list cells nest as arrays).
std::string subgraph_row_json(const SubgraphResult& r) {
    util::JsonWriter w;
    w.begin_array();
    w.begin_array();
    for (const auto& n : r.nodes) w.raw(node_row_json(n));
    w.end_array();
    w.begin_array();
    for (const auto& e : r.edges) w.raw(edge_row_json(e));
    w.end_array();
    w.end_array();
    return w.take();
}

/// LAYOUT row: one row holding one nested array of (node_id, x, y) triples.
std::string layout_row_json(const LayoutResult& r) {
    util::JsonWriter w;
    w.begin_array();
    w.begin_array();
    for (const auto& p : r.positions) {
        w.begin_array();
        w.value(p.node_id);
        w.value(p.x);
        w.value(p.y);
        w.end_array();
    }
    w.end_array();
    w.end_array();
    return w.take();
}

} // anonymous namespace

std::string QueryResult::format_json() const {
    std::vector<std::string_view> columns;
    std::vector<std::string> rows;

    std::visit([&](auto& d) {
        using T = std::decay_t<decltype(d)>;

        if constexpr (std::is_same_v<T, std::monostate>) {
            // STATS / HELP / failures: the message is the payload.
        } else if constexpr (std::is_same_v<T, std::vector<NodeRow>>) {
            columns = {"node_id", "degree", "community", "ch_score",
                       "text_snippet", "ref"};
            rows.reserve(d.size());
            for (const auto& r : d) rows.push_back(node_row_json(r));
        } else if constexpr (std::is_same_v<T, std::vector<EdgeRow>>) {
            columns = {"source", "target", "weight", "conductivity",
                       "type", "key", "suppressed", "assertions"};
            rows.reserve(d.size());
            for (const auto& r : d) rows.push_back(edge_row_json(r));
        } else if constexpr (std::is_same_v<T, std::vector<ClusterRow>>) {
            columns = {"cluster_id", "member_count", "center_value",
                       "members"};
            rows.reserve(d.size());
            for (const auto& r : d) rows.push_back(cluster_row_json(r));
        } else if constexpr (std::is_same_v<T, PathResult>) {
            columns = {"path", "total_conductivity", "alive_edges",
                       "iterations", "status", "hops", "length", "mode", "cost_model",
                       "cost", "bottleneck", "steps", "routes", "settled", "exact",
                       "excluded_types"};
            rows.push_back(path_row_json(d));
        } else if constexpr (std::is_same_v<T, PredictionResult>) {
            columns = {"proposals", "candidates_evaluated",
                       "links_inserted", "algorithm", "status",
                       "candidates_above_threshold", "next_source",
                       "universe", "wedge_estimate", "l3_estimate",
                       "incomplete_pairs"};
            rows.push_back(prediction_row_json(d));
        } else if constexpr (std::is_same_v<T, LinkExplanationResult>) {
            columns = {"method", "source", "target", "adjacent", "score", "paths",
                       "contributions", "internal", "excluded_nodes", "excluded_edges",
                       "baseline_score"};
            rows.push_back(explanation_row_json(d));
        } else if constexpr (std::is_same_v<T, HomologyResult>) {
            columns = {"betti_0", "betti_1", "total_intervals",
                       "max_persistence_0", "max_persistence_1",
                       "barcode_text", "status", "completed_radius",
                       "edges", "triangles", "suggested_radius"};
            rows.push_back(homology_row_json(d));
        } else if constexpr (std::is_same_v<T, ConsistencyQueryResult>) {
            columns = {"nodes_examined", "edges_examined", "flagged_count",
                       "consistent_components", "total_components",
                       "inconsistent_edges", "mean_delta", "max_delta",
                       "frobenius_norm", "threshold", "restriction_mode",
                       "h1_dimension", "metadata_disagree_edges",
                       "metadata_no_shared_edges",
                       "metadata_conflict_fields", "report_text", "field",
                       "active_rows", "rank_method", "parity_classes",
                       "parity_fields", "skipped_fields"};
            rows.push_back(consistency_row_json(d));
        } else if constexpr (std::is_same_v<T, SubgraphResult>) {
            columns = {"nodes", "edges"};
            rows.push_back(subgraph_row_json(d));
        } else if constexpr (std::is_same_v<T, LayoutResult>) {
            columns = {"positions"};
            rows.push_back(layout_row_json(d));
        }
    }, data);

    util::JsonWriter w;
    w.begin_object();
    w.key("success");
    w.value(success);
    w.key("columns");
    w.begin_array();
    for (auto& c : columns) w.value(c);
    w.end_array();
    w.key("rows");
    w.begin_array();
    for (auto& r : rows) w.raw(r);
    w.end_array();
    w.key("message");
    w.value(message);
    if (generation != 0) {  // ARC-01: only contexts that track state
        w.key("generation");
        w.value(generation);
    }
    if (!arena.empty()) {  // ID-04: the arena the references belong to
        w.key("arena");
        w.value(arena);
    }
    w.key("status");  // S1-13: branch on this, never on message text
    // A failure that never went through Executor::run/execute carries no
    // classification; it is reported as a defect rather than as success.
    w.value(status_name(!success && status_ok(status) ? Status::Internal : status));
    if (error) {
        w.key("error");
        w.begin_object();
        w.key("code");      w.value(static_cast<int32_t>(status));
        w.key("stage");     w.value(error->stage);
        w.key("begin");     w.value(error->begin);
        w.key("end");       w.value(error->end);
        w.key("line");      w.value(error->line);
        w.key("column");    w.value(error->column);
        w.key("expected");  w.value(error->expected);
        w.key("hint");      w.value(error->hint);
        w.key("operation"); w.value(error->operation);
        w.end_object();
    }
    w.end_object();
    return w.take();
}

// ---- Capabilities (spec API-03) -----------------------------------------------

std::string edge_type_name(core::EdgeType type) { return edge_type_str(type); }

std::vector<std::string> context_capabilities(const ExecutorContext& ctx) {
    std::vector<std::string> out;
    const auto add = [&out](bool present, const char* name) {
        if (present) out.emplace_back(name);
    };
    add(ctx.graph != nullptr, "graph");
    add(static_cast<bool>(ctx.get_vector), "vectors");
    add(static_cast<bool>(ctx.get_text), "text");
    add(static_cast<bool>(ctx.get_metadata), "metadata");
    add(static_cast<bool>(ctx.embed_text), "embed");
    add(static_cast<bool>(ctx.nn_search) || ctx.hnsw_index != nullptr, "nearest");
    add(static_cast<bool>(ctx.entity_to_node) && static_cast<bool>(ctx.node_entity),
        "entity_ids");
    add(ctx.communities != nullptr, "labels");
    add(ctx.arena != nullptr, "arena");
    add(static_cast<bool>(ctx.generation), "generation");
    add(static_cast<bool>(ctx.link), "link");
    add(static_cast<bool>(ctx.unlink), "unlink");
    add(static_cast<bool>(ctx.delete_entity), "delete");
    add(static_cast<bool>(ctx.insert_node), "insert");
    add(static_cast<bool>(ctx.set_metadata), "set_metadata");
    add(static_cast<bool>(ctx.set_tag), "set_tag");
    add(static_cast<bool>(ctx.add_note), "add_note");
    add(static_cast<bool>(ctx.load), "load");
    add(static_cast<bool>(ctx.export_snapshot), "export_snapshot");
    add(ctx.event_log != nullptr, "event_log");
    return out;
}

// ---- Executor ---------------------------------------------------------------

Executor::Executor(ExecutorContext ctx) : ctx_(std::move(ctx)) {}

namespace {

/// 1-based line and column (in code points) of byte `offset` in `text`.
std::pair<uint32_t, uint32_t> line_column(std::string_view text, uint32_t offset) {
    uint32_t line = 1, column = 1;
    const std::size_t stop = std::min<std::size_t>(offset, text.size());
    for (std::size_t i = 0; i < stop; ++i) {
        const auto c = static_cast<unsigned char>(text[i]);
        if (c == '\n') {
            ++line;
            column = 1;
        } else if ((c & 0xC0u) != 0x80u) {
            ++column;  // continuation bytes do not start a code point
        }
    }
    return {line, column};
}

} // namespace

const char* status_name(Status s) noexcept {
    switch (s) {
        case Status::Ok:                 return "ok";
        case Status::Degraded:           return "degraded";
        case Status::Partial:            return "partial";
        case Status::InvalidInput:       return "invalid_input";
        case Status::Unavailable:        return "unavailable";
        case Status::Io:                 return "io";
        case Status::Limit:              return "limit";
        case Status::Canceled:           return "canceled";
        case Status::Stale:              return "stale";
        case Status::Numerical:          return "numerical";
        case Status::Internal:           return "internal";
        case Status::UnsupportedVersion: return "unsupported_version";
    }
    return "internal";
}

namespace {

/// The rows a statement asks for explicitly (k, LIMIT); 0 when none.
uint64_t requested_rows(const Statement& stmt) {
    return std::visit(
        [](const auto& s) -> uint64_t {
            using T = std::decay_t<decltype(s)>;
            if constexpr (std::is_same_v<T, SearchStmt> || std::is_same_v<T, NearestStmt>) {
                return s.k;
            } else if constexpr (std::is_same_v<T, SelectStmt> || std::is_same_v<T, MatchStmt>) {
                return s.limit;
            } else {
                return 0;
            }
        },
        stmt);
}

} // namespace

namespace {

bool reverse_has_type(const core::Graph& g, uint32_t src, const core::HalfEdge& e) {
    if (src == e.target) return true;
    for (const auto& r : g.neighbors(e.target)) {
        if (r.target == src) {
            if (r.type == e.type) return true;
            break;
        }
    }
    for (const auto& r : g.suppressed(e.target, src)) {
        if (r.type == e.type) return true;
    }
    return false;
}

} // namespace

std::string relation_key_hex(uint64_t key) {
    static constexpr char kHex[] = "0123456789abcdef";
    std::string out(16, '0');
    for (int i = 15; i >= 0; --i, key >>= 4) out[static_cast<std::size_t>(i)] = kHex[key & 0xf];
    return out;
}

bool lists_arc(const core::Graph& g, uint32_t src, const core::HalfEdge& e) {
    return src <= e.target || !reverse_has_type(g, src, e);
}

EdgeRow make_edge_row(const core::Graph& g, uint32_t src, const core::HalfEdge& e,
                      bool visible) {
    const bool symmetric = reverse_has_type(g, src, e);
    const EntityId a = g.node_entity(src);
    const EntityId b = g.node_entity(e.target);
    const bool entity_scope = a != kInvalidEntity && b != kInvalidEntity;
    EdgeRow row{.source = src, .target = e.target,
                .weight = e.weight, .conductivity = e.conductivity,
                .type = static_cast<uint8_t>(e.type),
                .key = core::relation_key(entity_scope ? a : src,
                                          entity_scope ? b : e.target, e.type,
                                          symmetric, entity_scope),
                .suppressed = {}};
    if (!visible) {
        // A suppressed relation names the visible one above it.
        for (const auto& v : g.neighbors(src)) {
            if (v.target == e.target) {
                row.suppressed = "by " + util::edge_type_name(static_cast<uint8_t>(v.type));
                break;
            }
        }
        return row;
    }
    std::vector<core::EdgeType> hidden;
    for (const auto& h : g.suppressed(src, e.target)) hidden.push_back(h.type);
    std::sort(hidden.begin(), hidden.end(), [](core::EdgeType x, core::EdgeType y) {
        return core::relation_precedence(x) > core::relation_precedence(y);
    });
    for (const auto t : hidden) {
        if (!row.suppressed.empty()) row.suppressed += '+';
        row.suppressed += util::edge_type_name(static_cast<uint8_t>(t));
    }
    return row;
}

QueryResult Executor::limit_refusal(std::string_view query, uint32_t begin, uint32_t end,
                                    std::string message, std::string expected,
                                    std::string hint) {
    const auto [line, column] = line_column(query, begin);
    return QueryResult{.success = false,
                       .message = "limit exceeded at offset " + std::to_string(begin) + ": " +
                                  message,
                       .data = {},
                       .status = Status::Limit,
                       .error = QueryError{.stage = "limits",
                                           .begin = begin,
                                           .end = std::max(begin, end),
                                           .line = line,
                                           .column = column,
                                           .expected = std::move(expected),
                                           .hint = std::move(hint),
                                           .operation = ++operations_}};
}

QueryResult Executor::run(std::string_view query) {
    // CQL-02: sizes are checked before any parsing or work.
    const QueryLimits& lim = ctx_.limits;
    if (lim.max_statement_bytes != 0 && query.size() > lim.max_statement_bytes) {
        return limit_refusal(query, lim.max_statement_bytes, static_cast<uint32_t>(query.size()),
                             "statement is " + std::to_string(query.size()) +
                                 " bytes; the limit is " +
                                 std::to_string(lim.max_statement_bytes),
                             "at most " + std::to_string(lim.max_statement_bytes) + " bytes",
                             "split the work into smaller statements");
    }
    const auto tokens = tokenize(query);
    if (lim.max_tokens != 0 && tokens.size() > lim.max_tokens) {
        const Token& over = tokens[lim.max_tokens];
        return limit_refusal(query, over.offset, static_cast<uint32_t>(query.size()),
                             "statement has " + std::to_string(tokens.size()) +
                                 " tokens; the limit is " + std::to_string(lim.max_tokens),
                             "at most " + std::to_string(lim.max_tokens) + " tokens",
                             "split the work into smaller statements");
    }
    auto result = parse_tokens(tokens, lim.max_ast_depth);
    if (result && lim.max_rows != 0) {
        if (const uint64_t rows = requested_rows(*result); rows > lim.max_rows) {
            return limit_refusal(query, 0, static_cast<uint32_t>(query.size()),
                                 "statement asks for " + std::to_string(rows) +
                                     " rows; the limit is " + std::to_string(lim.max_rows),
                                 "at most " + std::to_string(lim.max_rows) + " rows",
                                 "ask for fewer rows (k or LIMIT)");
        }
    }
    if (!result && result.error().limit) {
        const ParseError& pe = result.error();
        return limit_refusal(query, pe.offset, pe.end, pe.message, pe.expected, pe.hint);
    }
    if (!result) {
        // CQL-02: the refusal carries its bytes, a human position, what
        // was expected and a hint, under one status code.
        const ParseError& pe = result.error();
        const auto [line, column] = line_column(query, pe.offset);
        return QueryResult{.success = false,
                           .message = pe.format(),
                           .data = {},
                           .status = Status::InvalidInput,
                           .error = QueryError{.stage = "parse",
                                               .begin = pe.offset,
                                               .end = std::max(pe.offset, pe.end),
                                               .line = line,
                                               .column = column,
                                               .expected = pe.expected,
                                               .hint = pe.hint,
                                               .operation = ++operations_}};
    }
    return execute(*result);
}

QueryResult Executor::execute(const Statement& stmt) {
    // A withheld graph answers nothing but HELP (review 6ae6cee, 2.4).
    // Field edits (SET METADATA, TAG, NOTE) never read or write relations
    // and stay allowed, as their curation calls do.
    if (!ctx_.graph_withheld.empty() && !std::holds_alternative<HelpStmt>(stmt) &&
        !std::holds_alternative<UpdateStmt>(stmt)) {
        QueryResult refused{.success = false,
                            .message = "the relation graph is withheld: " + ctx_.graph_withheld +
                                       ". Nothing is answered from it; inspect it with `aprn verify` "
                                       "or `aprn graph info`, and restore the arena from a copy",
                            .data = {},
                            .status = Status::Unavailable};
        refused.generation = ctx_.generation ? ctx_.generation() : 0;  // the state it refused
        refused.arena = ctx_.arena_id;
        classify(refused, ++operations_);
        return refused;
    }
    // ARC-01: the generation is read at admission, before the statement
    // runs, so a result names the state it read even if it then changed it.
    if (ctx_.prepare) ctx_.prepare(stmt);
    const uint64_t generation = ctx_.generation ? ctx_.generation() : 0;
    const uint64_t operation = ++operations_;
    const auto t0 = std::chrono::steady_clock::now();
    core::TraceSpan span(core::TraceStage::Statement);
    QueryResult result = execute_admitted(stmt);
    result.generation = generation;
    result.arena = ctx_.arena_id;
    if (result.success) cap_returned_rows(result);
    classify(result, operation);
    span.status(status_name(result.status));  // final: classify sets it
    // Operational signal aprn_query_seconds: the statement's first keyword.
    std::string op = dump_ast(stmt);
    op = op.substr(0, op.find(' '));
    for (char& ch : op) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    (void)core::metric_observe(
        "aprn_query_seconds", {{"operation", op}, {"mode", "cql1"}, {"status", status_name(result.status)}},
        std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    return result;
}

void Executor::cap_returned_rows(QueryResult& result) const {
    // CQL-02: returned rows are limited too, not only the rows asked for:
    // an unbounded SELECT over a large graph would otherwise return all.
    const uint32_t cap = ctx_.limits.max_rows;
    if (cap == 0) return;
    bool refuse = false;
    std::visit([&](auto& d) {
        using T = std::decay_t<decltype(d)>;
        if constexpr (std::is_same_v<T, std::vector<NodeRow>> ||
                      std::is_same_v<T, std::vector<EdgeRow>> ||
                      std::is_same_v<T, std::vector<ClusterRow>>) {
            if (d.size() <= cap) return;
            const std::size_t total = d.size();
            d.resize(cap);
            result.status = Status::Partial;
            result.message += (result.message.empty() ? "" : " ");
            result.message += "(" + std::to_string(cap) + " of " + std::to_string(total) +
                              " rows returned: query.max_rows; add LIMIT or narrow WHERE)";
        } else if constexpr (std::is_same_v<T, SubgraphResult> ||
                             std::is_same_v<T, LayoutResult>) {
            std::size_t rows = 0;
            if constexpr (std::is_same_v<T, SubgraphResult>) {
                rows = std::max(d.nodes.size(), d.edges.size());
            } else {
                rows = d.positions.size();
            }
            if (rows <= cap) return;
            refuse = true;
            result.message = "result has " + std::to_string(rows) +
                             " rows; the limit is " + std::to_string(cap) +
                             " (query.max_rows), and a graph result cannot be cut";
        }
    }, result.data);
    if (refuse) {  // outside the visit: the visited alternative is replaced
        result.success = false;
        result.status = Status::Limit;
        result.error = QueryError{.stage = "execute",
                                  .expected = "at most " + std::to_string(cap) + " rows",
                                  .hint = "lower the hop count, restrict the scope or "
                                          "raise query.max_rows"};
        result.data = std::monostate{};
    }
}

void Executor::classify(QueryResult& result, uint64_t operation) const {
    // S1-13: one status per result, derived here so the many exec_* paths
    // only name the classes a message alone cannot (unavailable, io).
    if (result.success) {
        if (result.status == Status::Ok) {
            std::visit([&](const auto& d) {
                using T = std::decay_t<decltype(d)>;
                if constexpr (std::is_same_v<T, HomologyResult>) {
                    if (d.status == "truncated" || d.status == "h1_refused") {
                        result.status = Status::Partial;
                    }
                } else if constexpr (std::is_same_v<T, PredictionResult>) {
                    if (d.status == "partial") result.status = Status::Partial;
                }
            }, result.data);
        }
        return;
    }
    if (status_ok(result.status)) {
        const core::StopReason stop = op_.check();
        if (stop == core::StopReason::Cancelled) {
            result.status = Status::Canceled;
        } else if (stop == core::StopReason::Deadline) {
            result.status = Status::Limit;
        } else if (const auto* path = std::get_if<PathResult>(&result.data);
                   path != nullptr && path->status == "numerical_failure") {
            result.status = Status::Numerical;
        } else {
            result.status = Status::InvalidInput;
        }
    }
    if (!result.error) result.error = QueryError{.stage = "execute"};
    if (result.status == Status::Limit && result.error->hint.empty()) {
        result.error->hint = "raise query.deadline_ms (0 = none) or narrow the statement";
    }
    result.error->operation = operation;
}

QueryResult Executor::execute_admitted(const Statement& stmt) {
    const EffectMask denied = statement_effects(stmt) &
                              static_cast<EffectMask>(~ctx_.permitted_effects);
    if (denied != kNoEffects) {
        return QueryResult{.success = false,
                           .message = "Statement not permitted in this session: it would "
                                      "have effect(s) " + effect_names(denied) +
                                      " (permitted: " + effect_names(ctx_.permitted_effects) +
                                      ")",
                           .data = {},
                           .status = Status::Unavailable,
                           .error = QueryError{
                               .stage = "authorize",
                               .expected = effect_names(ctx_.permitted_effects),
                               .hint = "open the session writable, or run it where " +
                                       effect_names(denied) + " is permitted"}};
    }
    op_ = core::OpControl::with_deadline_ms(ctx_.deadline_ms, ctx_.stop);
    return std::visit([this](auto& s) -> QueryResult {
        using T = std::decay_t<decltype(s)>;
        if constexpr (std::is_same_v<T, SelectStmt>)   return exec_select(s);
        if constexpr (std::is_same_v<T, PredictStmt>)  return exec_predict(s);
        if constexpr (std::is_same_v<T, PathfindStmt>) return exec_pathfind(s);
        if constexpr (std::is_same_v<T, NearestStmt>)  return exec_nearest(s);
        if constexpr (std::is_same_v<T, MapperStmt>)   return exec_mapper(s);
        if constexpr (std::is_same_v<T, SearchStmt>)   return exec_search(s);
        if constexpr (std::is_same_v<T, HomologyStmt>) return exec_homology(s);
        if constexpr (std::is_same_v<T, ConsistencyStmt>) return exec_consistency(s);
        if constexpr (std::is_same_v<T, CommunityStmt>) return exec_community(s);
        if constexpr (std::is_same_v<T, StatsStmt>)    return exec_stats(s);
        if constexpr (std::is_same_v<T, HelpStmt>)     return exec_help(s);
        if constexpr (std::is_same_v<T, DescribeStmt>) return exec_describe(s);
        if constexpr (std::is_same_v<T, MatchStmt>)    return exec_match(s);
        if constexpr (std::is_same_v<T, ExportStmt>)   return exec_export(s);
        if constexpr (std::is_same_v<T, SnapshotExportStmt>) return exec_snapshot_export(s);
        if constexpr (std::is_same_v<T, SubgraphStmt>)  return exec_subgraph(s);
        if constexpr (std::is_same_v<T, LayoutStmt>)    return exec_layout(s);
        if constexpr (std::is_same_v<T, ExplainLinkStmt>) return exec_explain_link(s);
        if constexpr (std::is_same_v<T, LoadStmt>)    return exec_load(s);
        if constexpr (std::is_same_v<T, LinkStmt>)    return exec_link(s);
        if constexpr (std::is_same_v<T, UnlinkStmt>)  return exec_unlink(s);
        if constexpr (std::is_same_v<T, DeleteStmt>)  return exec_delete(s);
        if constexpr (std::is_same_v<T, InsertStmt>)  return exec_insert(s);
        if constexpr (std::is_same_v<T, UpdateStmt>)  return exec_update(s);
    }, stmt);
}

/// Plan-work refusal (spec CQL-02): the estimate is made before the
/// statement runs; nothing is computed when it is over the limit.
std::optional<QueryResult> Executor::plan_over(uint64_t work, const char* what) const {
    const uint64_t cap = ctx_.limits.max_plan_work;
    if (cap == 0 || work <= cap) return std::nullopt;
    QueryResult r{.success = false,
                  .message = std::string(what) + " would do about " + std::to_string(work) +
                             " units of work; the plan limit is " + std::to_string(cap) +
                             " (query.max_plan_work); nothing was computed",
                  .data = {}, .status = Status::Limit};
    r.error = QueryError{.stage = "plan",
                         .expected = "at most " + std::to_string(cap) + " units of work",
                         .hint = "narrow the statement (fewer iterations, algorithm=bh for "
                                 "LAYOUT) or raise query.max_plan_work"};
    return r;
}

QueryResult Executor::exec_select(const SelectStmt& stmt) {
    if (!ctx_.graph) return QueryResult{.success = false, .message = "No graph loaded", .data = {}, .status = Status::Unavailable};
    auto& g = *ctx_.graph;

    if (auto over = plan_over(stmt.source == SelectSource::Edges
                                  ? g.num_edges() + g.num_suppressed()
                                  : g.num_nodes(),
                              "SELECT")) {
        return *over;
    }
    if (stmt.source == SelectSource::Nodes || stmt.source == SelectSource::Graph) {
        std::vector<NodeRow> rows;
        for (uint32_t i = 0; i < g.num_nodes(); ++i) {
            if (stmt.where && !eval_condition(*stmt.where, i)) continue;
            rows.push_back(NodeRow{
                .node_id = i, .degree = g.degree(i),
                .community = (ctx_.communities && i < ctx_.communities->size())
                             ? (*ctx_.communities)[i] : 0u, .text_snippet = {}});
        }
        // Protected references for the rows (spec ID-04): the entity and
        // its incarnation, so a saved selection can be checked later.
        if (ctx_.entity_incarnation && ctx_.node_entity) {
            for (auto& r : rows) {
                const EntityId e = ctx_.node_entity(r.node_id);
                if (e == kInvalidEntity) continue;
                if (auto inc = ctx_.entity_incarnation(e)) {
                    r.ref = std::to_string(e) + "@" + std::to_string(*inc);
                }
            }
        }
        if (stmt.has_aggregates() || !stmt.group_by.empty()) {
            if (auto err = validate_agg_items(
                    stmt, kNodeAggFields, std::size(kNodeAggFields))) {
                return QueryResult{.success = false, .message = *err, .data = {}};
            }
            return render_aggregates(rows, stmt,
                [](const NodeRow& r, const std::string& f) {
                    return node_row_field(r, f);
                });
        }
        apply_paging(rows, stmt.limit, stmt.offset);
        return QueryResult{.success = true,
                           .message = std::to_string(rows.size()) + " node(s) matched",
                           .data = std::move(rows)};
    }
    if (stmt.source == SelectSource::Edges) {
        std::vector<EdgeRow> rows;
        g.for_each_edge([&](uint32_t src, const core::HalfEdge& e) {
            if (!lists_arc(g, src, e)) return;
            if (stmt.where && !eval_edge_condition(*stmt.where, src, e)) return;
            rows.push_back(make_edge_row(g, src, e));
            fill_assertions(rows.back(), g);
        });
        if (stmt.has_aggregates() || !stmt.group_by.empty()) {
            if (auto err = validate_agg_items(
                    stmt, kEdgeAggFields, std::size(kEdgeAggFields))) {
                return QueryResult{.success = false, .message = *err, .data = {}};
            }
            return render_aggregates(rows, stmt,
                [](const EdgeRow& r, const std::string& f) {
                    return edge_row_field(r, f);
                });
        }
        apply_paging(rows, stmt.limit, stmt.offset);
        return QueryResult{.success = true,
                           .message = std::to_string(rows.size()) + " edge(s) matched",
                           .data = std::move(rows)};
    }
    if (stmt.source == SelectSource::Clusters) {
        const systems::MapperResult* mr = nullptr;
        if (ctx_.mapper_result_owned) {
            mr = ctx_.mapper_result_owned.get();
        } else if (ctx_.mapper_result) {
            mr = static_cast<const systems::MapperResult*>(ctx_.mapper_result);
        }
        if (!mr)
            return QueryResult{.success = false,
                               .message = "No Mapper result. Run MAPPER first.", .data = {}, .status = Status::Unavailable};
        std::vector<ClusterRow> rows;
        for (auto& rn : mr->nodes)
            rows.push_back(ClusterRow{.cluster_id = rn.id,
                                      .member_count = static_cast<uint32_t>(rn.members.size()),
                                      .center_value = rn.interval_center,
                                      .members = rn.members});
        if (stmt.has_aggregates() || !stmt.group_by.empty()) {
            if (auto err = validate_agg_items(
                    stmt, kClusterAggFields, std::size(kClusterAggFields))) {
                return QueryResult{.success = false, .message = *err, .data = {}};
            }
            return render_aggregates(rows, stmt,
                [](const ClusterRow& r, const std::string& f) {
                    return cluster_row_field(r, f);
                });
        }
        apply_paging(rows, stmt.limit, stmt.offset);
        return QueryResult{.success = true,
                           .message = std::to_string(rows.size()) + " cluster(s)",
                           .data = std::move(rows)};
    }
    return QueryResult{.success = false, .message = "Unsupported source", .data = {}};
}

// ---- get_arg template specializations ---------------------------------------
// (must appear before first use in exec_predict et al.)

template<> float Executor::get_arg(
    const std::vector<NamedArg>& args, const std::string& name, float dv) const {
    for (auto& a : args) {
        if (a.name != name) continue;
        if (auto* d = std::get_if<double>(&a.value)) return static_cast<float>(*d);
        if (auto* i = std::get_if<int64_t>(&a.value)) return static_cast<float>(*i);
    }
    return dv;
}

template<> double Executor::get_arg(
    const std::vector<NamedArg>& args, const std::string& name, double dv) const {
    for (auto& a : args) {
        if (a.name != name) continue;
        if (auto* d = std::get_if<double>(&a.value)) return *d;
        if (auto* i = std::get_if<int64_t>(&a.value)) return static_cast<double>(*i);
    }
    return dv;
}

template<> int64_t Executor::get_arg(
    const std::vector<NamedArg>& args, const std::string& name, int64_t dv) const {
    for (auto& a : args) {
        if (a.name != name) continue;
        if (auto* i = std::get_if<int64_t>(&a.value)) return *i;
        if (auto* d = std::get_if<double>(&a.value)) return static_cast<int64_t>(*d);
    }
    return dv;
}

template<> std::string Executor::get_arg(
    const std::vector<NamedArg>& args, const std::string& name, std::string dv) const {
    for (auto& a : args) {
        if (a.name != name) continue;
        if (auto* s = std::get_if<std::string>(&a.value)) return *s;
    }
    return dv;
}

// ---- Statement executors ----------------------------------------------------

QueryResult Executor::exec_predict(const PredictStmt& stmt) {
    if (!ctx_.graph) return QueryResult{.success = false, .message = "No graph loaded", .data = {}, .status = Status::Unavailable};
    auto refuse = [](std::string msg) {
        return QueryResult{.success = false, .message = "PREDICT: " + std::move(msg), .data = {}};
    };
    const auto has = [&](std::string_view name) {
        return std::any_of(stmt.params.begin(), stmt.params.end(),
                           [&](const NamedArg& a) { return a.name == name; });
    };
    // Dialect 1 keeps legacy_cn_v1 as its default score; method= selects
    // any model of spec Part 09 (dialect 2 defaults to ch3_l2_v1).
    systems::LinkScoreConfig cfg;
    cfg.method = systems::LinkMethod::LegacyCn;
    if (has("method")) {
        const auto m = systems::parse_link_method(get_arg(stmt.params, "method", std::string{}));
        if (!m) return refuse("unknown method");
        cfg.method = *m;
    }
    // Default threshold: legacy_cn_v1 keeps its dialect-1 default (0.1);
    // the Part 09 models default to 0 (every positive score is eligible).
    const double threshold = get_arg(
        stmt.params, "threshold",
        cfg.method == systems::LinkMethod::LegacyCn
            ? static_cast<double>(systems::CannistraciHebbConfig{}.threshold)
            : 0.0);
    if (!std::isfinite(threshold) || threshold < 0.0) {
        return refuse("threshold must be a finite number >= 0");
    }
    cfg.threshold = threshold;
    // Dialect 1 keeps the legacy default of 1000 proposals for every method.
    const int64_t max = get_arg(
        stmt.params, "max", static_cast<int64_t>(systems::CannistraciHebbConfig{}.max_proposals));
    if (max < 0) return refuse("max must be >= 0");
    cfg.max = static_cast<uint32_t>(std::min<int64_t>(max, UINT32_MAX));
    if (has("max_work")) {
        const int64_t work = get_arg(stmt.params, "max_work", int64_t{0});
        if (work < 0) return refuse("max_work must be >= 0");
        cfg.max_work = static_cast<uint64_t>(work);
    }
    const int64_t witnesses = get_arg(stmt.params, "witnesses", int64_t{3});
    if (witnesses < 0) return refuse("witnesses must be >= 0");
    cfg.witnesses = static_cast<uint32_t>(std::min<int64_t>(witnesses, 1000));
    const int64_t max_paths = get_arg(stmt.params, "max_paths", int64_t{0});
    if (max_paths < 0) return refuse("max_paths must be >= 0");
    cfg.max_paths_per_pair = static_cast<uint64_t>(max_paths);

    const std::string universe = get_arg(stmt.params, "universe", std::string{"global"});
    const uint32_t n = ctx_.graph->num_nodes();
    if (universe == "local") {
        cfg.universe = systems::LinkUniverse::Local;
        if (has("seed_node")) {
            const int64_t seed = get_arg(stmt.params, "seed_node", int64_t{-1});
            if (seed < 0) return refuse("seed_node must be >= 0");
            cfg.seeds.push_back(static_cast<uint32_t>(std::min<int64_t>(seed, UINT32_MAX)));
        }
        if (has("seeds")) {
            const auto list = systems::parse_link_nodes(get_arg(stmt.params, "seeds", std::string{}));
            if (!list) return refuse("seeds must list node ids");
            cfg.seeds.insert(cfg.seeds.end(), list->begin(), list->end());
        }
        if (cfg.seeds.empty()) return refuse("universe=local needs seed_node= or seeds=");
        for (const auto s : cfg.seeds)
            if (s >= n) {
                return QueryResult{.success = false,
                                   .message = "PREDICT: seed " + std::to_string(s) +
                                              " is out of range (graph has " +
                                              std::to_string(n) + " nodes)",
                                   .data = {}, .status = Status::InvalidInput};
            }
    } else if (universe == "rerank") {
        cfg.universe = systems::LinkUniverse::Rerank;
        const auto list = systems::parse_link_pairs(get_arg(stmt.params, "pairs", std::string{}));
        if (!list) return refuse("universe=rerank needs pairs=");
        for (const auto& [a, b] : *list)
            if (a >= n || b >= n) {
                return QueryResult{.success = false,
                                   .message = "PREDICT: pair " + std::to_string(a) + "-" +
                                              std::to_string(b) + " is out of range (graph has " +
                                              std::to_string(n) + " nodes)",
                                   .data = {}, .status = Status::InvalidInput};
            }
        cfg.pairs = *list;
    } else if (universe != "global") {
        return refuse("universe must be global, local or rerank");
    }

    // support=evidence (default) scores only evidence; support=all is the
    // legacy recursive mode, where earlier predictions count as support.
    // apply=false is the pure form: propose only, change nothing.
    bool apply = true;
    for (const auto& a : stmt.params) {
        if (a.name == "apply") {
            const auto* v = std::get_if<std::string>(&a.value);
            if (v && *v == "true") apply = true;
            else if (v && *v == "false") apply = false;
            else return refuse("apply must be true or false");
            continue;
        }
        if (a.name != "support") continue;
        const auto* v = std::get_if<std::string>(&a.value);
        if (v && *v == "evidence") {
            cfg.evidence_only = true;
        } else if (v && *v == "all") {
            cfg.evidence_only = false;
        } else {
            return refuse("support must be evidence (default) or all (legacy: earlier "
                          "predictions count as support)");
        }
    }

    cfg.control = op_;
    auto result = systems::score_links(*ctx_.graph, cfg);

    // Only a COMPLETE top-k is applied: a partial scan makes no global
    // claim, so its proposals are reported, never inserted (spec LNK-02).
    // max=0 scans nothing and inserts nothing. The inserted arc keeps the
    // traversal weight; the score travels on the event (Part 09).
    std::size_t inserted = 0;
    if (apply && result.status == systems::PredictStatus::Complete) {
        const systems::CannistraciHebbConfig legacy;
        for (const auto& p : result.proposals) {
            const float length = 1.0f / (1.0f + static_cast<float>(p.score));
            const bool added =
                legacy.symmetric
                    ? ctx_.graph->add_edge(p.source, p.target, legacy.initial_weight, length,
                                           core::EdgeType::Hallucinated,
                                           legacy.initial_conductivity)
                    : ctx_.graph->add_directed_edge(p.source, p.target, legacy.initial_weight,
                                                    length, core::EdgeType::Hallucinated,
                                                    legacy.initial_conductivity);
            if (!added) continue;
            ++inserted;
            if (ctx_.event_log) {
                ctx_.event_log->record(core::EventType::EdgeAdded, p.source, p.target,
                                       static_cast<float>(p.score),
                                       static_cast<uint8_t>(core::EdgeType::Hallucinated));
            }
        }
    }

    PredictionResult pr;
    pr.candidates_evaluated = result.candidates_evaluated;
    pr.links_inserted = inserted;
    pr.algorithm = systems::link_method_id(result.method);
    pr.status = systems::predict_status_name(result.status);
    pr.candidates_above_threshold = result.candidates_eligible;
    pr.next_source = result.next_source;
    pr.wedge_estimate = result.wedge_estimate;
    pr.l3_estimate = result.l3_estimate;
    pr.incomplete_pairs = result.incomplete_pairs;
    pr.universe = systems::link_universe_name(result.universe);
    for (auto& p : result.proposals) {
        pr.proposals.push_back({.source = p.source, .target = p.target, .score = p.score,
                                .paths = p.paths, .internal = p.internal,
                                .witnesses = std::move(p.witnesses)});
    }

    std::ostringstream msg;
    msg << "Link prediction (" << pr.algorithm;
    if (cfg.universe != systems::LinkUniverse::Global) msg << ", universe=" << pr.universe;
    msg << ", threshold=" << cfg.threshold
        << ", support=" << (cfg.evidence_only ? "evidence" : "all")
        << (apply ? "" : ", apply=false")
        << ") [" << pr.status << "]";
    if (result.status == systems::PredictStatus::Stopped) {
        msg << ": stopped (" << core::stop_reason_name(result.stop_reason) << ") after "
            << result.candidates_evaluated << " candidates; nothing proposed or inserted";
        return QueryResult{.success = false, .message = msg.str(), .data = std::move(pr)};
    }
    if (cfg.max == 0) {
        msg << ": max=0, nothing scanned, no links inserted";
    } else if (result.status == systems::PredictStatus::Partial) {
        msg << ": max_work=" << cfg.max_work << " reached; sources from "
            << result.next_source << " were not examined, so these are not the "
            << "global top " << cfg.max << " and nothing was inserted";
    }
    if (result.incomplete_pairs > 0) {
        msg << "; " << result.incomplete_pairs << " pair(s) had more than " << cfg.max_paths_per_pair
            << " paths and were not scored (max_paths)";
    }
    return QueryResult{.success = true, .message = msg.str(), .data = std::move(pr)};
}

QueryResult Executor::exec_explain_link(const ExplainLinkStmt& stmt) {
    if (!ctx_.graph) return QueryResult{.success = false, .message = "No graph loaded", .data = {}, .status = Status::Unavailable};
    const uint32_t n = ctx_.graph->num_nodes();
    if (stmt.source >= n || stmt.target >= n || stmt.source == stmt.target) {
        return QueryResult{.success = false,
                           .message = "EXPLAIN LINK: node out of range (graph has " +
                                      std::to_string(n) + " nodes)",
                           .data = {}, .status = Status::InvalidInput};
    }
    systems::LinkMethod method = systems::LinkMethod::Ch3L2;
    systems::LinkExclusions ex;
    bool evidence_only = true;
    for (const auto& a : stmt.params) {
        const auto* text = std::get_if<std::string>(&a.value);
        if (!text) continue;
        if (a.name == "method") {
            const auto m = systems::parse_link_method(*text);
            if (!m) return QueryResult{.success = false, .message = "EXPLAIN LINK: unknown method", .data = {}};
            method = *m;
        } else if (a.name == "exclude_nodes") {
            const auto list = systems::parse_link_nodes(*text);
            if (!list) return QueryResult{.success = false, .message = "EXPLAIN LINK: bad exclude_nodes", .data = {}};
            ex.nodes = *list;
        } else if (a.name == "exclude_edges") {
            const auto list = systems::parse_link_pairs(*text);
            if (!list) return QueryResult{.success = false, .message = "EXPLAIN LINK: bad exclude_edges", .data = {}};
            ex.edges = *list;
        } else if (a.name == "support") {
            evidence_only = *text != "all";
        }
    }
    for (const auto x : ex.nodes) {
        if (x == stmt.source || x == stmt.target) {
            return QueryResult{.success = false,
                               .message = "EXPLAIN LINK: cannot exclude an endpoint (" +
                                          std::to_string(x) + ")",
                               .data = {}, .status = Status::InvalidInput};
        }
    }
    const bool excluding = !ex.nodes.empty() || !ex.edges.empty();
    auto e = systems::explain_link(*ctx_.graph, stmt.source, stmt.target, method, ex, evidence_only);
    LinkExplanationResult r;
    r.method = systems::link_method_id(method);
    r.source = e.source;
    r.target = e.target;
    r.adjacent = e.adjacent;
    r.score = e.score;
    r.paths = std::move(e.paths);
    r.contributions = std::move(e.contributions);
    for (auto& i : e.internal) {
        r.internal.push_back({.node = i.node, .degree = i.degree, .d_internal = i.d_internal,
                              .d_external = i.d_external, .external = std::move(i.external)});
    }
    r.excluded_nodes = ex.nodes;
    r.excluded_edges = ex.edges;
    if (excluding) {
        r.baseline_score =
            systems::explain_link(*ctx_.graph, stmt.source, stmt.target, method, {}, evidence_only)
                .score;
    }
    std::ostringstream msg;
    msg << "Link " << r.source << " -- " << r.target << " (" << r.method << ")";
    if (r.adjacent) {
        msg << ": already linked in the projection, so not a candidate";
    } else {
        msg << ": score " << std::setprecision(6) << r.score << " from " << r.paths.size()
            << " path(s) through " << r.internal.size() << " internal node(s)";
        if (r.baseline_score) {
            msg << "; " << *r.baseline_score << " without the exclusions";
        }
    }
    return QueryResult{.success = true, .message = msg.str(), .data = std::move(r)};
}

namespace {

std::vector<PathResult::Step> path_steps(const core::Graph& g,
                                         const std::vector<systems::RouteStep>& steps) {
    std::vector<PathResult::Step> out;
    out.reserve(steps.size());
    for (const auto& st : steps) {
        const EntityId a = g.node_entity(st.source);
        const EntityId b = g.node_entity(st.target);
        const bool entity_scope = a != kInvalidEntity && b != kInvalidEntity;
        out.push_back(PathResult::Step{
            .source = st.source, .target = st.target, .type = static_cast<uint8_t>(st.type),
            .symmetric = st.symmetric,
            .key = core::relation_key(entity_scope ? a : st.source, entity_scope ? b : st.target,
                                      st.type, st.symmetric, entity_scope),
            .length = st.length, .weight = st.weight, .cost = st.cost});
    }
    return out;
}

}  // namespace

QueryResult Executor::exec_route(const PathfindStmt& stmt) {
    auto& g = *ctx_.graph;
    const std::string mode_name = get_arg(stmt.params, "mode", std::string{"flow"});
    systems::RouteConfig cfg;
    cfg.mode = mode_name == "hops"           ? systems::RouteMode::Hops
               : mode_name == "widest"       ? systems::RouteMode::Widest
               : mode_name == "alternatives" ? systems::RouteMode::Alternatives
                                             : systems::RouteMode::Shortest;
    cfg.cost = get_arg(stmt.params, "cost", std::string{"length"}) == "neglog"
                   ? systems::RouteCost::NegLog
                   : systems::RouteCost::Length;
    cfg.hop_penalty = get_arg(stmt.params, "hop_penalty", 0.0);
    cfg.inferred_penalty = get_arg(stmt.params, "inferred_penalty", 0.0);
    cfg.k = static_cast<uint32_t>(std::clamp<int64_t>(get_arg(stmt.params, "k", int64_t{3}), 1, 100));
    std::vector<std::string> excluded;
    for (const auto& a : stmt.params) {
        if (a.name == "max_work") {
            const int64_t w = std::get<int64_t>(a.value);
            if (w < 0) return QueryResult{.success = false, .message = "PATHFIND: max_work must be >= 0", .data = {}};
            cfg.max_work = static_cast<uint64_t>(w);
        } else if (a.name == "exclude_types") {
            const auto types = systems::parse_edge_types(std::get<std::string>(a.value));
            if (!types) return QueryResult{.success = false, .message = "PATHFIND: bad exclude_types", .data = {}};
            cfg.exclude_types = *types;
            for (const auto t : *types) excluded.push_back(util::edge_type_name(static_cast<uint8_t>(t)));
        }
    }
    cfg.control = op_;
    const auto r = systems::find_routes(g, stmt.source, stmt.target, cfg);

    PathResult pr;
    pr.mode = systems::route_mode_name(cfg.mode);
    pr.cost_model = cfg.mode == systems::RouteMode::Hops     ? "hops"
                    : cfg.mode == systems::RouteMode::Widest ? "capacity"
                                                             : systems::route_cost_name(cfg.cost);
    pr.status = systems::path_status_name(r.status);
    pr.settled = r.settled;
    pr.exact = r.exact;
    pr.excluded_types = excluded;
    if (!r.routes.empty()) {
        const auto& best = r.routes.front();
        pr.path = best.nodes;
        pr.hops = best.hops;
        pr.length = best.length;
        pr.cost = best.cost;
        pr.bottleneck = best.bottleneck;
        pr.steps = path_steps(g, best.steps);
        if (cfg.mode == systems::RouteMode::Alternatives) {
            for (const auto& route : r.routes) {
                pr.routes.push_back(PathResult::Route{
                    .path = route.nodes, .steps = path_steps(g, route.steps), .cost = route.cost,
                    .length = route.length, .hops = route.hops, .bottleneck = route.bottleneck,
                    .inferred = route.inferred, .overlap = route.overlap});
            }
        }
    }

    std::ostringstream head;
    head << "Path (" << pr.mode;
    if (cfg.mode == systems::RouteMode::Shortest || cfg.mode == systems::RouteMode::Alternatives)
        head << ", cost=" << pr.cost_model;
    if (cfg.mode == systems::RouteMode::Alternatives) head << ", k=" << cfg.k;
    if (!excluded.empty()) {
        head << ", excluding ";
        for (std::size_t i = 0; i < excluded.size(); ++i) head << (i ? "+" : "") << excluded[i];
    }
    head << "): " << stmt.source << " -> " << stmt.target << " [" << pr.status << "]";
    switch (r.status) {
        case systems::PathStatus::Found:
        case systems::PathStatus::Identical:
            if (cfg.mode == systems::RouteMode::Alternatives) {
                head << " " << r.routes.size() << " route(s)"
                     << (r.routes.size() < cfg.k ? ", every loopless route there is" : "");
            }
            return QueryResult{.success = true, .message = head.str(), .data = std::move(pr)};
        case systems::PathStatus::NoPath:
            head << ": " << r.detail;
            return QueryResult{.success = true, .message = head.str(), .data = std::move(pr)};
        case systems::PathStatus::Limit:
            head << ": " << r.detail;
            if (!pr.routes.empty()) {  // alternatives found before the limit
                return QueryResult{.success = true, .message = head.str(), .data = std::move(pr),
                                   .status = Status::Partial};
            }
            return QueryResult{.success = false, .message = head.str(), .data = std::move(pr),
                               .status = Status::Limit,
                               .error = QueryError{.stage = "execute",
                                                   .expected = "a decided route",
                                                   .hint = "raise max_work= (now " +
                                                           std::to_string(cfg.max_work) + ")"}};
        case systems::PathStatus::InvalidInput:
            head << ": " << r.detail;
            return QueryResult{.success = false, .message = head.str(), .data = std::move(pr),
                               .status = Status::InvalidInput};
        default:  // Stopped: classify() reads the stop reason
            return QueryResult{.success = false, .message = head.str() + ": stopped",
                               .data = std::move(pr)};
    }
}

QueryResult Executor::exec_pathfind(const PathfindStmt& stmt) {
    if (!ctx_.graph) return QueryResult{.success = false, .message = "No graph loaded", .data = {}, .status = Status::Unavailable};
    auto& g = *ctx_.graph;
    if (stmt.source >= g.num_nodes() || stmt.target >= g.num_nodes())
        return QueryResult{.success = false,
                           .message = "Node out of range (graph has " +
                                      std::to_string(g.num_nodes()) + " nodes)", .data = {}};
    // Spec PTH-01: the mode names the objective. Dialect 1 keeps the
    // adaptive flow field (Physarum) as its default; every other mode is a
    // search with a stated guarantee.
    if (get_arg(stmt.params, "mode", std::string{"flow"}) != "flow") return exec_route(stmt);
    // Context config is the base; CQL named args override when provided.
    // `decay` belonged to the retired fixed-pressure model (spec PTH-02,
    // wave 18): refuse it rather than silently reinterpret it.
    if (std::any_of(stmt.params.begin(), stmt.params.end(),
                    [](const NamedArg& a) { return a.name == "decay"; })) {
        return QueryResult{.success = false,
                           .message = "PATHFIND: decay= was retired with the "
                                      "fixed-pressure model; use eta= (0 < eta <= 1)",
                           .data = {}};
    }
    systems::PhysarumConfig cfg = ctx_.physarum;
    cfg.iterations = static_cast<uint32_t>(
        get_arg(stmt.params, "iterations", static_cast<int64_t>(cfg.iterations)));
    cfg.eta = get_arg(stmt.params, "eta", cfg.eta);
    cfg.control = op_;
    systems::PhysarumSolver solver(cfg);
    // The solver reads the graph and never writes it: PATHFIND changes no
    // conductivity and no edge type (spec Part 11 acceptance).
    auto result = solver.solve(g, stmt.source, stmt.target, ctx_.event_log);
    if (ctx_.physarum_out) *ctx_.physarum_out = result;
    const std::string head = "Physarum: " + std::to_string(stmt.source) + " -> " +
                             std::to_string(stmt.target) + " [" +
                             systems::path_status_name(result.status) + "]";
    if (!result.ok() && result.status != systems::PathStatus::NoPath) {
        // Review 7fea3c6 finding 10 (PTH-01, API-02): the failure keeps its
        // typed diagnostic (solver status, updates used, last conservation
        // error) so every client can tell the cases apart without parsing
        // the message, and carries no route: an unverified path is never
        // presented. Budget exhaustion leaves reachability undecided, which
        // PTH-01 reports as LIMIT.
        QueryResult r{.success = false,
                      .message = head + ": " + result.detail,
                      .data = PathResult{.path = {},
                                         .total_conductivity = 0.0f,
                                         .alive_edges = static_cast<uint32_t>(result.alive_edges),
                                         .iterations = result.iterations_done,
                                         .status = systems::path_status_name(result.status),
                                         .hops = 0,
                                         .length = 0.0f,
                                         .conservation_error = result.conservation_error}};
        switch (result.status) {
        case systems::PathStatus::NotConverged:
            r.status = Status::Limit;
            r.error = QueryError{.stage = "execute",
                                 .expected = "a converged flow field",
                                 .hint = "raise iterations= (now " +
                                         std::to_string(cfg.iterations) + ") or eta="};
            break;
        case systems::PathStatus::NumericalFailure:
        case systems::PathStatus::RouteDisconnected:
            r.status = Status::Numerical;
            break;
        case systems::PathStatus::InvalidInput:
            r.status = Status::InvalidInput;
            break;
        default:  // Stopped: classify() reads the stop reason (canceled / limit)
            break;
        }
        return r;
    }
    return QueryResult{.success = true,
                       .message = result.detail.empty() ? head
                                                        : head + " " + result.detail,
                       .data = [&] {
                           PathResult pr{.path = std::move(result.primary_path),
                                         .total_conductivity = result.path_conductivity,
                                         .alive_edges = static_cast<uint32_t>(result.alive_edges),
                                         .iterations = result.iterations_done,
                                         .status = systems::path_status_name(result.status),
                                         .hops = result.hops,
                                         .length = result.path_length,
                                         .conservation_error = result.conservation_error};
                           // The route the field selected, step by step, with
                           // the stored lengths it covers (cost = length).
                           pr.steps = path_steps(g, systems::route_steps(g, pr.path));
                           pr.cost = pr.length;
                           if (!pr.steps.empty()) {
                               double width = std::numeric_limits<double>::infinity();
                               for (const auto& st : pr.steps)
                                   width = std::min(width, static_cast<double>(st.weight));
                               pr.bottleneck = width;
                           }
                           return pr;
                       }()};
}

QueryResult Executor::exec_nearest(const NearestStmt& stmt) {
    if (!ctx_.graph) return QueryResult{.success = false, .message = "No graph loaded", .data = {}, .status = Status::Unavailable};
    auto& g = *ctx_.graph;
    if (stmt.node_id >= g.num_nodes())
        return QueryResult{.success = false, .message = "Node out of range", .data = {}};

    if (ctx_.nn_search) {
        // T1B-11 CH→HNSW feedback loop: fetch a wider candidate set
        // (max(k, ef_search)) so graph rerank has room to promote
        // graph-linked candidates past pure-distance order, rerank, then
        // keep the top-k. With rerank disabled the fetch is exactly k,
        // so the pre-rerank behaviour is preserved bit for bit.
        const float w = ctx_.graph_rerank_weight;
        std::size_t fetch = static_cast<std::size_t>(stmt.k);
        if (w > 0.0f) {
            const std::size_t ef = ctx_.hnsw_index
                ? static_cast<std::size_t>(ctx_.hnsw_index->ef_search())
                : core::kRerankCandidateFloor;
            fetch = std::max<std::size_t>(fetch, ef);
        }
        auto results = ctx_.nn_search(stmt.node_id, static_cast<uint32_t>(fetch));

        // nn_search speaks graph node ids (executor boundary convention);
        // stage the candidates as SearchResult rows for the reranker.
        std::vector<core::SearchResult> cands;
        cands.reserve(results.size());
        for (auto& [nid, dist] : results)
            cands.push_back(core::SearchResult{
                .entity_id = static_cast<EntityId>(nid),
                .distance = dist});

        if (w > 0.0f) {
            const core::GraphReranker reranker(core::GraphRerankConfig{
                .weight = w,
                .hallucinated_bonus = ctx_.graph_rerank_predicted_bonus});
            cands = reranker.rerank(stmt.node_id, std::move(cands), &g);
        }
        if (cands.size() > static_cast<std::size_t>(stmt.k))
            cands.resize(static_cast<std::size_t>(stmt.k));

        std::vector<NodeRow> rows;
        rows.reserve(cands.size());
        for (auto& r : cands) {
            const auto nid = static_cast<uint32_t>(r.entity_id);
            rows.push_back(NodeRow{.node_id = nid, .degree = g.degree(nid),
                                   .ch_score = r.distance, .text_snippet = {}});
        }
        std::string message = std::to_string(rows.size()) + " nearest of " + std::to_string(stmt.node_id);
        if (!ctx_.fixture_encoder.empty()) message += " [" + fixture_warning(ctx_.fixture_encoder) + "]";
        return QueryResult{.success = true, .message = std::move(message), .data = std::move(rows)};
    }
    // Fallback: graph neighbors
    auto nbrs = g.neighbors(stmt.node_id);
    std::vector<NodeRow> rows;
    uint32_t count = 0;
    for (auto& e : nbrs) {
        if (count >= stmt.k) break;
        rows.push_back(NodeRow{.node_id = e.target, .degree = g.degree(e.target),
                               .community = (ctx_.communities && e.target < ctx_.communities->size())
                                            ? (*ctx_.communities)[e.target] : 0u, .text_snippet = {}});
        ++count;
    }
    return QueryResult{.success = true,
                       .message = std::to_string(rows.size()) + " neighbor(s) of " +
                                  std::to_string(stmt.node_id),
                       .data = std::move(rows)};
}

QueryResult Executor::exec_mapper(const MapperStmt& stmt) {
    if (!ctx_.graph) return QueryResult{.success = false, .message = "No graph loaded", .data = {}, .status = Status::Unavailable};
    systems::MapperConfig cfg;
    cfg.num_intervals = static_cast<uint32_t>(
        get_arg(stmt.params, "intervals", static_cast<int64_t>(cfg.num_intervals)));
    cfg.overlap = static_cast<float>(
        get_arg(stmt.params, "overlap", static_cast<double>(cfg.overlap)));
    cfg.dbscan.epsilon = static_cast<float>(
        get_arg(stmt.params, "eps", 0.5));  // spec §9.3
    cfg.dbscan.min_points = static_cast<uint32_t>(
        get_arg(stmt.params, "min_pts", int64_t{3}));  // spec §9.3

    auto& g = *ctx_.graph;
    systems::LensFunction lens;
    if (stmt.lens == "degree")              lens = systems::make_degree_lens(g);
    else if (stmt.lens == "eccentricity") {
        core::StopReason stopped = core::StopReason::None;
        lens = systems::make_eccentricity_lens(g, op_, &stopped);
        if (stopped != core::StopReason::None) {
            return QueryResult{.success = false,
                               .message = std::string{"MAPPER: stopped ("} +
                                          core::stop_reason_name(stopped) +
                                          ") building the eccentricity lens; nothing reported",
                               .data = {}};
        }
    }
    else if (stmt.lens == "density")        lens = systems::make_density_lens(g);
    else if (stmt.lens == "component")      lens = systems::make_component_lens(g);
    else
        return QueryResult{.success = false,
                           .message = "Unknown lens '" + stmt.lens +
                                      "'. Valid lenses: degree, eccentricity, density, component", .data = {}};

    cfg.control = op_;
    systems::Mapper mapper(cfg);
    auto owned = std::make_shared<systems::MapperResult>(
        mapper.compute(g, lens));
    if (owned->stop_reason != core::StopReason::None) {
        return QueryResult{.success = false,
                           .message = std::string{"MAPPER: stopped ("} +
                                      core::stop_reason_name(owned->stop_reason) +
                                      "); nothing reported",
                           .data = {}};
    }
    ctx_.mapper_result_owned = owned;  // publish for SELECT * FROM clusters

    if (ctx_.arena && ctx_.node_entity) {
        systems::persist_mapper_clusters(*ctx_.arena, *owned, ctx_.node_entity);
    }
    {
        std::ostringstream st;
        st << "MAPPER lens=" << stmt.lens << " intervals=" << cfg.num_intervals
           << " overlap=" << cfg.overlap << " eps=" << cfg.dbscan.epsilon
           << " min_pts=" << cfg.dbscan.min_points;
        ctx_.mapper_provenance = {st.str(), g.num_nodes(),
                                  ctx_.generation ? ctx_.generation() : 0};
    }

    std::vector<ClusterRow> rows;
    for (auto& rn : owned->nodes)
        rows.push_back(ClusterRow{.cluster_id = rn.id,
                                  .member_count = static_cast<uint32_t>(rn.members.size()),
                                  .center_value = rn.interval_center, .members = rn.members});
    return QueryResult{.success = true,
                       .message = "Mapper: " + std::to_string(owned->nodes.size()) + " Reeb nodes, " +
                                  std::to_string(owned->reeb_graph.num_edges() / 2) + " Reeb edges, " +
                                  std::to_string(owned->noise_points.size()) + " noise, " +
                                  std::to_string(owned->unassigned.size()) + " unassigned",
                       .data = std::move(rows)};
}

QueryResult Executor::exec_search(const SearchStmt& stmt) {
    // SEARCH requires: HNSW index + embedding callback
    if (!ctx_.hnsw_index) {
        return QueryResult{.success = false,
                           .message = "No HNSW index available. Load data first.", .data = {}, .status = Status::Unavailable};
    }
    if (!ctx_.embed_text && !ctx_.embed_unavailable.empty()) {
        QueryResult r{.success = false,
                      .message = "encoder_unavailable: " + ctx_.embed_unavailable,
                      .data = {}, .status = Status::Unavailable};
        r.error = QueryError{.stage = "execute",
                             .expected = "the query encoder the arena's vectors were produced with",
                             .hint = "pass the ingest encoder (--embed-cmd, and --emodel if "
                                     "the ingest declared one); NEAREST <id> needs no encoder"};
        return r;
    }
    if (!ctx_.embed_text || ctx_.embed_dim == 0) {
        return QueryResult{.success = false,
                           .message = "No embedding provider available.", .data = {}, .status = Status::Unavailable};
    }

    // Embed the query text
    std::vector<float> query_vec(ctx_.embed_dim);
    if (!ctx_.embed_text(stmt.query_text, query_vec)) {
        return QueryResult{.success = false,
                           .message = "Failed to embed query text.", .data = {}, .status = Status::Unavailable};
    }

    // Search the HNSW index
    auto results = ctx_.hnsw_index->search(
        query_vec.data(), static_cast<std::size_t>(stmt.k));

    // Convert to NodeRow results. HNSW results carry real entity ids;
    // translate them to graph node ids when the caller supplied a hook
    // (graph-only contexts fall back to the direct cast).
    std::vector<NodeRow> rows;
    rows.reserve(results.size());
    for (auto& r : results) {
        uint32_t nid;
        if (ctx_.entity_to_node) {
            nid = ctx_.entity_to_node(r.entity_id);
            if (nid == core::kInvalidNode) continue;  // entity has no node
        } else {
            nid = static_cast<uint32_t>(r.entity_id);
        }
        uint32_t deg = 0;
        uint32_t comm = 0;
        if (ctx_.graph && nid < ctx_.graph->num_nodes()) {
            deg = ctx_.graph->degree(nid);
        }
        if (ctx_.communities && nid < ctx_.communities->size()) {
            comm = (*ctx_.communities)[nid];
        }
        std::string snippet;
        if (ctx_.get_text) {
            snippet = ctx_.get_text(nid);
            if (ctx_.snippet_max_len >= 3 && snippet.size() > ctx_.snippet_max_len) {
                snippet.resize(ctx_.snippet_max_len - 3);
                snippet += "...";
            }
        }
        rows.push_back(NodeRow{
            .node_id = nid,
            .degree = deg,
            .community = comm,
            .ch_score = r.distance,  // Re-use ch_score field for distance
            .text_snippet = std::move(snippet),
        });
    }

    // FILTER IN community[M]: keep only nodes whose Louvain label is M.
    // The filter runs over the k candidates HNSW returned, so the result
    // can hold fewer than k rows (see CQL_USAGE.md for the recall note).
    if (stmt.has_community_filter) {
        if (!ctx_.communities) {
            return QueryResult{.success = false,
                               .message = "No community labels available. "
                                          "Run COMMUNITY first.", .data = {}, .status = Status::Unavailable};
        }
        std::erase_if(rows, [this, &stmt](const NodeRow& row) {
            const uint32_t label =
                (row.node_id < ctx_.communities->size())
                    ? (*ctx_.communities)[row.node_id] : 0u;
            return label != stmt.community_label;
        });
    }

    std::string message = std::to_string(rows.size()) + " result(s) for SEARCH \"" + stmt.query_text + "\"";
    if (!ctx_.fixture_encoder.empty()) message += " [" + fixture_warning(ctx_.fixture_encoder) + "]";
    return QueryResult{.success = true, .message = std::move(message), .data = std::move(rows)};
}

QueryResult Executor::exec_homology(const HomologyStmt& stmt) {
    if (!ctx_.graph) {
        return QueryResult{.success = false, .message = "No graph loaded", .data = {}, .status = Status::Unavailable};
    }

    auto& g = *ctx_.graph;
    uint32_t n = g.num_nodes();
    if (n < 2) {
        return QueryResult{.success = false,
                           .message = "Need at least 2 nodes for homology", .data = {}};
    }

    // Parse parameters
    uint8_t max_dim = 1;
    float threshold = -1.0f;
    uint32_t sample = 0;  // 0 → AUTO: min(n, homology_sample_cap)
    for (auto& arg : stmt.params) {
        if (arg.name == "max_dim" || arg.name == "dim") {
            if (auto* v = std::get_if<int64_t>(&arg.value)) {
                if (*v < 0 || *v > 1) {
                    return QueryResult{.success = false,
                                       .message = "HOMOLOGY: max_dim must be 0 or 1",
                                       .data = {}};
                }
                max_dim = static_cast<uint8_t>(*v);
            }
        } else if (arg.name == "threshold") {
            if (auto* v = std::get_if<double>(&arg.value))
                threshold = static_cast<float>(*v);
            else if (auto* vi = std::get_if<int64_t>(&arg.value))
                threshold = static_cast<float>(*vi);
        } else if (arg.name == "sample") {
            if (auto* v = std::get_if<int64_t>(&arg.value)) {
                if (*v < 0) {
                    return QueryResult{.success = false,
                                       .message = "HOMOLOGY: sample must be >= 0 (0 = auto)",
                                       .data = {}};
                }
                if (*v > 0)
                    sample = static_cast<uint32_t>(std::clamp(*v, int64_t{2}, int64_t{5000}));
            }
        }
    }
    // Radius (spec TDA-01, Part 15; review 7fea3c6 finding 09): omitted is
    // the full range, 0 is grade zero, a positive value bounds the
    // filtration. -1 stays the documented v1 spelling of the full range;
    // any other negative or a NaN is refused rather than read as "full".
    if (!(threshold >= 0.0f) && threshold != -1.0f) {
        return QueryResult{.success = false,
                           .message = "HOMOLOGY: threshold must be >= 0 (a radius; 0 = grade "
                                      "zero) or omitted for the full range",
                           .data = {}};
    }
    if (sample == 0)
        sample = std::min<uint32_t>(n, static_cast<uint32_t>(ctx_.homology_sample_cap));
    else
        sample = std::min(sample, n);

    // Build distance function from graph or vectors
    systems::HomologyConfig cfg;
    cfg.max_dimension = max_dim;
    cfg.max_threshold = threshold;
    cfg.control = op_;

    systems::PersistenceReport report;
    std::vector<float> merge_heights;
    std::string input_space;

    if (ctx_.get_vector && ctx_.embed_dim > 0) {
        // Raw vectors, Euclidean distance. Every sampled row must have a
        // vector: a missing one is refused, never silently read as the
        // origin (spec TDA-01).
        input_space = "vectors (L2)";
        std::vector<float> sample_vecs(static_cast<std::size_t>(sample) * ctx_.embed_dim);
        uint32_t missing = 0;
        uint32_t first_missing = 0;
        for (uint32_t i = 0; i < sample; ++i) {
            const float* v = ctx_.get_vector(i);
            if (!v) {
                if (missing++ == 0) first_missing = i;
                continue;
            }
            std::copy(v, v + ctx_.embed_dim,
                      sample_vecs.data() + static_cast<std::size_t>(i) * ctx_.embed_dim);
        }
        if (missing > 0) {
            return QueryResult{.success = false,
                               .message = "HOMOLOGY: " + std::to_string(missing) +
                                          " sampled node(s) have no vector (first: node " +
                                          std::to_string(first_missing) + "); refused",
                               .data = {}};
        }
        const float* base = sample_vecs.data();
        const uint32_t dim = ctx_.embed_dim;
        auto dist_fn = [base, dim](uint32_t i, uint32_t j) -> float {
            return core::simd::distance_l2(base + static_cast<std::size_t>(i) * dim,
                                           base + static_cast<std::size_t>(j) * dim, dim);
        };
        report = systems::compute_persistence_report(dist_fn, sample, cfg);
        if (ctx_.arena && ctx_.node_entity &&
            report.status != systems::HomologyStatus::InvalidInput &&
            report.status != systems::HomologyStatus::Stopped) {
            merge_heights = systems::compute_dim0_merge_heights(dist_fn, sample, cfg);
        }
    } else {
        // Weighted graph as a flag complex: an edge's filtration value is
        // its length, and absent edges stay ABSENT (+inf) — no substituted
        // distance for nonadjacent pairs (spec TDA-01).
        input_space = "graph edges (flag complex)";
        auto dist_fn = [&g](uint32_t i, uint32_t j) -> float {
            float best = std::numeric_limits<float>::infinity();
            for (const auto& e : g.neighbors(i))
                if (e.target == j) best = std::min(best, e.length);
            for (const auto& e : g.neighbors(j))
                if (e.target == i) best = std::min(best, e.length);
            return best;
        };
        report = systems::compute_persistence_report(dist_fn, sample, cfg);
        if (ctx_.arena && ctx_.node_entity &&
            report.status != systems::HomologyStatus::InvalidInput &&
            report.status != systems::HomologyStatus::Stopped) {
            merge_heights = systems::compute_dim0_merge_heights(dist_fn, sample, cfg);
        }
    }

    if (report.status == systems::HomologyStatus::InvalidInput) {
        return QueryResult{.success = false,
                           .message = "HOMOLOGY: " + report.detail, .data = {}};
    }
    // A stop publishes no labels: merge heights are saved only from a run
    // that finished (an interrupted height pass returns nothing).
    if (!merge_heights.empty() && ctx_.arena && ctx_.node_entity &&
        report.status != systems::HomologyStatus::Stopped) {
        systems::persist_persistence(*ctx_.arena, merge_heights, ctx_.node_entity);
    }
    {
        std::ostringstream st;
        st << "HOMOLOGY max_dim=" << static_cast<int>(max_dim) << " threshold=";
        if (threshold >= 0.0f) st << threshold; else st << "full";
        st << " sample=" << sample << " on " << input_space;
        ctx_.homology_report_owned = std::make_shared<systems::PersistenceReport>(report);
        ctx_.homology_provenance = {st.str(), sample, ctx_.generation ? ctx_.generation() : 0};
        ctx_.homology_radius = threshold >= 0.0f ? threshold : -1.0f;
    }
    const auto& intervals = report.intervals;

    auto stats = systems::persistence_stats(intervals);
    auto barcode_text = systems::format_barcodes(intervals);

    HomologyResult hr;
    hr.betti_0 = stats.betti_0;
    hr.betti_1 = stats.betti_1;
    hr.total_intervals = stats.total_intervals_0 + stats.total_intervals_1;
    hr.max_persistence_0 = stats.max_persistence_0;
    hr.max_persistence_1 = stats.max_persistence_1;
    hr.barcode_text = std::move(barcode_text);
    hr.status = systems::homology_status_name(report.status);
    hr.detail = report.detail;
    hr.input_space = input_space;
    hr.sample = sample;
    hr.nodes = n;
    hr.requested_radius = threshold >= 0.0f ? threshold : -1.0f;
    hr.completed_radius = report.completed_radius;
    hr.edges = report.edges;
    hr.triangles = report.triangles;
    hr.suggested_radius = report.suggested_radius;

    std::string message = "Persistent homology [" + hr.status + "] on " +
                          std::to_string(sample) + " nodes" +
                          (sample == n ? std::string{}
                                       : " (the first " + std::to_string(sample) +
                                             " of " + std::to_string(n) + ")") +
                          ", " + input_space;
    if (!report.detail.empty()) message += ": " + report.detail;
    // A stopped run fails the statement; its data still shows the exact H0.
    return QueryResult{.success = report.status != systems::HomologyStatus::Stopped,
                       .message = std::move(message), .data = std::move(hr)};
}

QueryResult Executor::exec_consistency(const ConsistencyStmt& stmt) {
    if (!ctx_.graph) {
        return QueryResult{.success = false, .message = "No graph loaded", .data = {}, .status = Status::Unavailable};
    }

    // T2-20: mode= selects the sheaf's stalks and restriction maps
    // (engine-level: systems::SheafConfig::mode). "embedding" (default)
    // compares projected embedding vectors; "metadata" compares the
    // MetadataRef JSON fields over Z₂.
    auto mode_str = get_arg(stmt.params, "mode", std::string{"embedding"});
    if (mode_str != "embedding" && mode_str != "metadata") {
        return QueryResult{.success = false,
                           .message = "Unknown sheaf mode '" + mode_str +
                                      "' (expected embedding or metadata)",
                           .data = {}};
    }
    const bool metadata_mode = (mode_str == "metadata");
    if (!metadata_mode &&
        std::any_of(stmt.params.begin(), stmt.params.end(),
                    [](const NamedArg& a) { return a.name == "fields"; })) {
        return QueryResult{.success = false,
                           .message = "CONSISTENCY: fields= applies only to mode=metadata",
                           .data = {}};
    }

    if (metadata_mode) {
        if (!ctx_.get_metadata) {
            return QueryResult{.success = false,
                               .message = "mode=metadata requires metadata "
                                          "(ingest data with metadata first)",
                               .data = {}, .status = Status::Unavailable};
        }
    } else if (!ctx_.get_vector || ctx_.embed_dim == 0) {
        return QueryResult{.success = false,
                           .message = "No embedding vectors available. "
                                      "CONSISTENCY requires vectors (load data with embeddings first).", .data = {}, .status = Status::Unavailable};
    }

    auto& g = *ctx_.graph;
    uint32_t n = g.num_nodes();
    if (n < 2) {
        return QueryResult{.success = false,
                           .message = "Need at least 2 nodes for consistency check", .data = {}};
    }

    // Parse parameters
    systems::SheafConfig cfg;
    cfg.threshold = get_arg(stmt.params, "threshold", cfg.threshold);
    const int64_t sample_arg = get_arg(stmt.params, "sample", static_cast<int64_t>(0));
    if (sample_arg < 0) {
        return QueryResult{.success = false,
                           .message = "CONSISTENCY: sample must be >= 0 (0 = all nodes)",
                           .data = {}};
    }
    cfg.sample = static_cast<uint32_t>(std::min<int64_t>(sample_arg, UINT32_MAX));
    cfg.mode = metadata_mode ? systems::SheafMode::Metadata
                            : systems::SheafMode::Embedding;
    if (metadata_mode) {
        // fields= restricts the metadata sheaf to a comma-separated
        // field allowlist (empty = auto-detect every scalar field).
        auto fields_str = get_arg(stmt.params, "fields", std::string{""});
        auto trim = [](std::string_view s) {
            while (!s.empty() && std::isspace(static_cast<unsigned char>(s.front()))) s.remove_prefix(1);
            while (!s.empty() && std::isspace(static_cast<unsigned char>(s.back()))) s.remove_suffix(1);
            return s;
        };
        for (std::size_t at = 0; at <= fields_str.size();) {
            const std::size_t comma = fields_str.find(',', at);
            const std::size_t end = (comma == std::string::npos)
                ? fields_str.size() : comma;
            auto piece = trim(std::string_view(fields_str).substr(at, end - at));
            if (!piece.empty()) {
                cfg.metadata_fields.emplace_back(piece);
            }
            if (comma == std::string::npos) break;
            at = comma + 1;
        }
    }

    // scope=: only the global computation exists. A key that would be
    // accepted and then ignored is refused (spec T17: no unused keys).
    const auto scope_str = get_arg(stmt.params, "scope", std::string{"global"});
    if (scope_str != "global") {
        return QueryResult{.success = false,
                           .message = "CONSISTENCY: scope=" + scope_str +
                                      " is not implemented (only scope=global)",
                           .data = {}, .status = Status::Unavailable};
    }

    // Build accessors that bridge ExecutorContext → SheafConsistency API
    systems::VectorAccessor vec_fn = [this](uint32_t nid) -> const float* {
        return ctx_.get_vector(nid);
    };

    systems::NeighborAccessor nbr_fn = [&g](uint32_t nid)
        -> std::vector<std::pair<uint32_t, float>> {
        std::vector<std::pair<uint32_t, float>> result;
        if (nid >= g.num_nodes()) return result;
        auto nbrs = g.neighbors(nid);
        result.reserve(nbrs.size());
        for (auto& e : nbrs) {
            result.emplace_back(e.target, e.weight);
        }
        return result;
    };

    systems::MetadataAccessor meta_fn = [this](uint32_t nid) -> std::string {
        return ctx_.get_metadata ? ctx_.get_metadata(nid) : std::string{};
    };

    cfg.control = op_;
    auto result = systems::compute_consistency(
        vec_fn, nbr_fn, n, ctx_.embed_dim, cfg, meta_fn, ctx_.event_log);

    if (!result.error.empty()) {
        return QueryResult{.success = false,
                           .message = "CONSISTENCY: " + result.error,
                           .data = {}};
    }
    auto report = systems::format_consistency(result, /*verbose=*/true);
    const auto join = [](const std::vector<std::string>& names) {
        std::string joined;
        for (std::size_t i = 0; i < names.size(); ++i) {
            if (i > 0) joined += ", ";
            joined += names[i];
        }
        return joined;
    };

    ConsistencyQueryResult cqr;
    cqr.nodes_examined = result.num_nodes();
    cqr.edges_examined = result.total_edges;
    cqr.flagged_count = result.num_flagged();
    cqr.consistent_components = result.consistent_components;
    cqr.total_components = result.total_components;
    cqr.inconsistent_edges = result.inconsistent_edges;
    cqr.mean_delta = result.mean_delta;
    cqr.max_delta = result.max_delta;
    cqr.frobenius_norm = result.global_frobenius;
    cqr.threshold = result.threshold_used;
    cqr.restriction_mode = result.restriction_mode;
    cqr.h1_dimension = result.h1_dimension;
    cqr.metadata_disagree_edges = result.metadata_edges_with_disagreement;
    cqr.metadata_no_shared_edges = result.metadata_edges_without_shared_fields;
    cqr.metadata_conflict_fields = join(result.metadata_conflict_fields);
    cqr.report_text = std::move(report);
    cqr.field = result.field;
    cqr.active_rows = result.active_rows;
    cqr.rank_method = result.rank_method;
    cqr.parity_classes = result.parity_classes;
    cqr.parity_fields = join(result.parity_fields);
    cqr.skipped_fields = join(result.skipped_fields);

    return QueryResult{
        .success = true,
        .message = "Sheaf consistency on " + std::to_string(result.num_nodes()) +
                   " nodes, " + std::to_string(result.total_edges) + " edges" +
                   " (" + std::to_string(result.num_flagged()) + " flagged)",
        .data = std::move(cqr)};
}

QueryResult Executor::exec_community(const CommunityStmt& stmt) {
    if (!ctx_.graph) {
        return QueryResult{.success = false, .message = "No graph loaded", .data = {}, .status = Status::Unavailable};
    }
    auto& g = *ctx_.graph;
    if (g.num_nodes() == 0) {
        return QueryResult{.success = false, .message = "Graph is empty", .data = {}};
    }

    // Context config is the base; CQL named args override when provided.
    systems::LouvainConfig cfg = ctx_.community;
    const int64_t iterations =
        get_arg(stmt.params, "iterations", static_cast<int64_t>(cfg.max_iterations));
    const int64_t seed = get_arg(stmt.params, "seed", static_cast<int64_t>(cfg.seed));
    if (iterations < 0 || seed < 0) {
        return QueryResult{.success = false,
                           .message = "COMMUNITY: iterations and seed must be >= 0",
                           .data = {}};
    }
    // Zero means zero (spec T17): no pass runs, so no label changes —
    // not a fresh singleton partition written over the current one.
    if (iterations == 0) {
        return QueryResult{.success = true,
                           .message = "Louvain: iterations=0, nothing computed; "
                                      "community labels unchanged",
                           .data = {}};
    }
    cfg.max_iterations = static_cast<uint32_t>(std::min<int64_t>(iterations, UINT32_MAX));
    cfg.seed = static_cast<uint64_t>(seed);
    cfg.control = op_;

    // Signed relations (spec "Typed composition"): refused unless a
    // named transformation is given, `signed=drop` or `signed=absolute`.
    const std::string signed_name = get_arg(stmt.params, "signed", std::string("reject"));
    const auto signed_policy = systems::parse_signed_weights(signed_name);
    if (!signed_policy) {
        return QueryResult{.success = false,
                           .message = "COMMUNITY: signed is reject, drop or absolute",
                           .data = {}};
    }
    cfg.signed_weights = *signed_policy;
    auto result = systems::louvain(g, cfg);
    if (result.end == systems::LouvainEnd::InvalidWeights || result.end == systems::LouvainEnd::SignedRelations) {
        return QueryResult{.success = false,
                           .message = result.end == systems::LouvainEnd::InvalidWeights
                                          ? "COMMUNITY: " + std::to_string(result.invalid_arcs) +
                                                " relation(s) carry a non-finite weight; labels unchanged"
                                          : "COMMUNITY: " + std::to_string(result.negative_arcs) +
                                                " relation(s) carry a negative weight; modularity needs "
                                                "nonnegative weights: pass signed=drop or "
                                                "signed=absolute; labels unchanged",
                           .data = {}};
    }
    if (result.stop_reason != core::StopReason::None) {
        return QueryResult{.success = false,
                           .message = std::string{"Louvain: stopped ("} +
                                      core::stop_reason_name(result.stop_reason) +
                                      "); labels unchanged",
                           .data = {}};
    }

    // Refresh the in-memory labels so SELECT/WHERE see the new partition.
    if (ctx_.communities) {
        ctx_.communities->assign(result.community_ids.begin(),
                                 result.community_ids.end());
    }

    const bool persisted = (ctx_.arena && ctx_.node_entity)
        ? systems::persist_communities(
              *ctx_.arena, result.community_ids, ctx_.node_entity)
        : false;

    std::ostringstream oss;
    oss << "Louvain: " << result.num_communities << " communities, modularity "
        << std::fixed << std::setprecision(4) << result.modularity
        << (persisted ? " (persisted to TopologyComponent)"
                      : " (arena not writable: labels in memory only)");
    return QueryResult{.success = true, .message = oss.str(), .data = {}};
}

QueryResult Executor::exec_stats([[maybe_unused]] const StatsStmt& stmt) {
    if (!ctx_.graph) return QueryResult{.success = false, .message = "No graph loaded", .data = {}, .status = Status::Unavailable};
    auto& g = *ctx_.graph;
    uint32_t n = g.num_nodes();
    auto m = g.num_edges() / 2;
    uint32_t max_deg = 0, min_deg = (n > 0) ? g.degree(0) : 0;
    double sum_deg = 0.0;
    uint32_t original = 0, hnsw_e = 0, hallucinated = 0, physarum_e = 0,
             manual = 0;
    for (uint32_t i = 0; i < n; ++i) {
        uint32_t d = g.degree(i);
        max_deg = std::max(max_deg, d);
        min_deg = std::min(min_deg, d);
        sum_deg += static_cast<double>(d);
    }
    g.for_each_edge([&](uint32_t src, const core::HalfEdge& e) {
        if (src > e.target) return;
        switch (e.type) {
            case core::EdgeType::Original:     ++original; break;
            case core::EdgeType::HNSW:         ++hnsw_e; break;
            case core::EdgeType::Hallucinated: ++hallucinated; break;
            case core::EdgeType::Physarum:     ++physarum_e; break;
            case core::EdgeType::Manual:        ++manual; break;
        }
    });
    double avg_deg = (n > 0) ? sum_deg / static_cast<double>(n) : 0.0;
    std::ostringstream oss;
    oss << "Graph Statistics:\n"
        << "  Nodes:          " << n << "\n"
        << "  Edges:          " << m << "\n"
        << "  Avg degree:     " << std::fixed << std::setprecision(2) << avg_deg << "\n"
        << "  Min degree:     " << min_deg << "\n"
        << "  Max degree:     " << max_deg << "\n"
        << "  Original:       " << original << "\n"
        << "  HNSW:           " << hnsw_e << "\n"
        << "  Hallucinated:   " << hallucinated << "\n"
        << "  Physarum:       " << physarum_e << "\n"
        << "  Manual:         " << manual;
    return QueryResult{.success = true, .message = oss.str(), .data = {}};
}

QueryResult Executor::exec_help([[maybe_unused]] const HelpStmt& stmt) {
    return QueryResult{.success = true,
        .message =
        "Apeiron CQL — Categorical Query Language\n\n"
        "Commands:\n"
        "  SELECT items FROM source [WHERE cond] [GROUP BY field] [LIMIT n [OFFSET m]]\n"
        "                                            Query rows or aggregates\n"
        "  SELECT COUNT(*), community FROM nodes GROUP BY community\n"
        "  SELECT AVG(weight) FROM edges LIMIT 5\n"
        "  PREDICT [threshold=F] [max=N] [max_work=N]  legacy_cn_v1 link proposals: exact top max (threshold=0.1, max=1000; max=0 scans nothing)\n"
        "  PATHFIND src TO dst [iterations=N] [eta=F]    Unit-flow Physarum route (defaults: physarum.* config)\n"
        "  NEAREST node_id [k=N]                     k-NN with graph-link rerank (k=5)\n"
        "  SEARCH \"text\" [k=N] [FILTER IN community[M]]  Semantic search (k=10)\n"
        "  HOMOLOGY [max_dim=N] [threshold=F] [sample=N]  Persistence barcodes (sample=0 = auto)\n"
        "  CONSISTENCY [threshold=F] [sample=N] [mode=embedding|metadata] [fields=a,b]  Sheaf check\n"
        "  MAPPER [intervals=N] [overlap=F] [eps=F] [min_pts=N] [lens=degree|eccentricity|density|component]\n"
        "                                            TDA Mapper (intervals=10, overlap=0.3, eps=0.5, min_pts=3)\n"
        "  COMMUNITY [iterations=N] [seed=N]            Louvain communities (persisted when arena writable)\n"
        "  STATS                                     Show graph statistics\n"
        "  DESCRIBE                                  Schema: components, entities, edges, communities\n"
        "  MATCH (n)-[r:TYPE]->(m) [WHERE cond] [LIMIT n]\n"
        "                                            Edge pattern query: src,dst,type,weight rows\n"
        "  EXPORT select INTO \"path\" [FORMAT csv|json]\n"
        "                                            Write query rows to a file (csv or json)\n"
        "  EXPORT SNAPSHOT [INTO \"path\"] [format=msgpack|json] [layout=B] [persistence=B] [mapper=B]\n"
        "                                            Write a viz snapshot (needs an arena session)\n"
        "  SUBGRAPH node_id [depth=N]                   k-hop neighborhood rows (depth=1)\n"
        "  LAYOUT [algorithm=fr|bh] [iterations=N] [theta=F]\n"
        "                                            Force layout coordinates (iterations=100)\n"
        "  LOAD \"path\" [AS name] [MAPPING \"toml\"] [DIM n]\n"
        "                                            Ingest a file into the arena (--write only)\n"
        "  LINK a b [WEIGHT w] [TYPE name]           Add an edge (--write only)\n"
        "  UNLINK a b                                Remove an edge (--write only)\n"
        "  DELETE id                                 Destroy an entity (--write only)\n"
        "  INSERT NODE \"text\" [VECTOR [..]] [METADATA \"json\"]\n"
        "                                            Add one entity from text (--write only)\n"
        "  UPDATE id SET METADATA|TAG|NOTE \"value\"   Set one field (--write only)\n"
        "  HELP                                      This help text\n\n"
        "WHERE conditions:\n"
        "  degree > N         Node degree filter\n"
        "  community = N      Community/cluster membership (alias: cluster_id)\n"
        "  node_id = N        Node identity (alias: id)\n"
        "  type = Name        Edge type (Original/Hallucinated/Physarum/HNSW/Manual)\n"
        "  weight > F         Edge weight filter\n"
        "  conductivity > F   Edge conductivity filter\n"
        "  text CONTAINS \"s\"   Node text snippet contains s (case-insensitive)\n"
        "  metadata[\"k\"] > V   Top-level metadata JSON key comparison\n"
        "  connected_to(N)    Node is neighbor of N\n"
        "  has_edge(N)        Alias of connected_to(N)\n"
        "  has_edge(a, b)     Fixed pair adjacency test\n"
        "  has_type(Name)     Node has edge of given type\n"
        "  isolated()         Node has degree 0\n"
        "  hub()              Node degree above graph mean\n"
        "  cond AND cond      Boolean conjunction\n"
        "  cond OR cond       Boolean disjunction\n"
        "  NOT cond           Boolean negation\n"
        "  (cond)             Grouping\n\n"
        "Aggregates: COUNT(*), COUNT(field), AVG/SUM/MIN/MAX(field) over numeric\n"
        "fields; GROUP BY groups rows by one field. LIMIT/OFFSET page the output.", .data = {}};
}

QueryResult Executor::exec_describe([[maybe_unused]] const DescribeStmt& stmt) {
    std::optional<std::pair<uint64_t, uint64_t>> census;
    if (ctx_.entity_census) census = ctx_.entity_census();

    if (!ctx_.graph && !ctx_.registry && !census)
        return QueryResult{.success = false,
            .message = "Nothing to describe: no graph or arena schema loaded",
            .data = {}, .status = Status::Unavailable};

    std::ostringstream oss;
    oss << "Schema:";

    if (census)
        oss << "\n  Entities: " << census->first << " live / " << census->second << " capacity";

    if (ctx_.graph) {
        auto& g = *ctx_.graph;
        uint64_t edges = 0;
        std::map<uint8_t, uint64_t> edge_counts;
        g.for_each_edge([&](uint32_t src, const core::HalfEdge& e) {
            if (src > e.target) return;
            ++edges;
            ++edge_counts[static_cast<uint8_t>(e.type)];
        });
        oss << "\n  Graph: " << g.num_nodes() << " nodes, " << edges << " edges (undirected)";
        const uint8_t known_max = static_cast<uint8_t>(core::EdgeType::Physarum);
        for (const auto& [type, count] : edge_counts) {
            std::string label = (type <= known_max)
                ? edge_type_str(static_cast<core::EdgeType>(type))
                : "Type " + std::to_string(type);
            oss << "\n    " << std::left << std::setw(14) << label << count;
        }
        if (ctx_.communities) {
            std::set<uint32_t> labels(ctx_.communities->begin(), ctx_.communities->end());
            oss << "\n  Communities: " << labels.size() << " distinct labels";
        }
    }

    if (ctx_.registry && ctx_.registry->registered_count() > 0) {
        oss << "\n  Components:";
        for (uint32_t id = 0; id < ctx_.registry->registered_count(); ++id) {
            const auto* m = ctx_.registry->meta(id);
            if (!m || !(m->flags & core::kComponentRegistered)) continue;
            uint64_t slots = (m->element_size > 0) ? m->array_size / m->element_size : 0;
            oss << "\n    " << std::left << std::setw(24) << m->name
                << std::right << std::setw(6) << m->element_size << " B  align "
                << std::setw(2) << m->element_alignment << "  ";
            if (census) oss << census->first << "/" << slots << " slots";
            else        oss << slots << " slots";
        }
    }

    return QueryResult{.success = true, .message = oss.str(), .data = {}};
}

// ---- MATCH / EXPORT / LOAD / DML (T2-15) --------------------------------------

void Executor::fill_assertions(EdgeRow& row, const core::Graph& g) const {
    if (!ctx_.relation_assertions) return;
    const EntityId a = g.node_entity(row.source);
    const EntityId b = g.node_entity(row.target);
    if (a == kInvalidEntity || b == kInvalidEntity) return;
    row.assertions = ctx_.relation_assertions(a, b, row.type);
}

QueryResult Executor::exec_match(const MatchStmt& stmt) {
    if (!ctx_.graph) {
        return QueryResult{.success = false, .message = "No graph loaded", .data = {}, .status = Status::Unavailable};
    }
    auto& g = *ctx_.graph;

    // Rows reuse the edge table: SRC DST WEIGHT TYPE. Directed patterns list
    // every half-edge; undirected patterns show each pair once with the
    // lower endpoint first (the SELECT FROM edges rule).
    // A typed pattern also reaches relations that a higher-precedence
    // relation on the same arc suppresses (spec v1.1 GRA-01: they coexist).
    if (auto over = plan_over(g.num_edges() + (stmt.has_type ? g.num_suppressed() : 0),
                              "MATCH")) {
        return *over;
    }
    std::vector<EdgeRow> rows;
    const auto consider = [&](uint32_t src, const core::HalfEdge& e, bool visible) {
        if (!stmt.directed && !lists_arc(g, src, e)) return;
        if (stmt.has_type && !ascii_iequals(edge_type_str(e.type), stmt.edge_type)) {
            return;
        }
        if (stmt.where && !eval_match_condition(
                *stmt.where, src, e.target, e,
                stmt.src_var, stmt.dst_var, stmt.edge_var)) {
            return;
        }
        rows.push_back(make_edge_row(g, src, e, visible));
        fill_assertions(rows.back(), g);
    };
    g.for_each_edge([&](uint32_t src, const core::HalfEdge& e) { consider(src, e, true); });
    if (stmt.has_type) {
        g.for_each_suppressed(
            [&](uint32_t src, const core::HalfEdge& e) { consider(src, e, false); });
    }
    apply_paging(rows, stmt.limit, 0);

    return QueryResult{.success = true,
                       .message = std::to_string(rows.size()) + " match(es)",
                       .data = std::move(rows)};
}

QueryResult Executor::exec_export(const ExportStmt& stmt) {
    // Run the embedded SELECT, then serialize its rows.
    auto result = exec_select(stmt.select);
    if (!result.success) return result;

    // Format: an explicit FORMAT wins; otherwise .csv → csv, anything
    // else json.
    std::string fmt = stmt.format;
    if (!stmt.has_format) {
        const std::string ext =
            std::filesystem::path(stmt.path).extension().string();
        fmt = ascii_iequals(ext, ".csv") ? "csv" : "json";
    }

    // Row count for the message (table payloads; 0 for monostate).
    std::size_t row_count = 0;
    std::visit([&](auto& d) {
        using T = std::decay_t<decltype(d)>;
        if constexpr (std::is_same_v<T, std::vector<NodeRow>> ||
                      std::is_same_v<T, std::vector<EdgeRow>> ||
                      std::is_same_v<T, std::vector<ClusterRow>>) {
            row_count = d.size();
        }
    }, result.data);

    std::string payload;
    if (fmt == "json") {
        payload = result.format_json();
    } else {
        std::vector<std::string> header;
        std::vector<std::vector<std::string>> csv_rows;
        std::visit([&](auto& d) {
            using T = std::decay_t<decltype(d)>;
            if constexpr (std::is_same_v<T, std::vector<NodeRow>>) {
                header = {"node_id", "degree", "community",
                           "ch_score", "text_snippet", "ref"};
                csv_rows.reserve(d.size());
                for (const auto& r : d) csv_rows.push_back(csv_row(r));
            } else if constexpr (std::is_same_v<T, std::vector<EdgeRow>>) {
                header = {"source", "target", "weight", "conductivity",
                           "type", "key", "suppressed", "assertions"};
                csv_rows.reserve(d.size());
                for (const auto& r : d) csv_rows.push_back(csv_row(r));
            } else if constexpr (std::is_same_v<T, std::vector<ClusterRow>>) {
                header = {"cluster_id", "member_count", "center_value",
                           "members"};
                csv_rows.reserve(d.size());
                for (const auto& r : d) csv_rows.push_back(csv_row(r));
            }
            // Other payloads cannot come from a SELECT; monostate (aggregate
            // output) yields no table and the message becomes the body.
        }, result.data);

        if (header.empty()) {
            payload = result.message;
        } else {
            payload = render_csv(header, csv_rows);
        }
    }

    // Written beside and renamed over: a crash never leaves a torn export.
    if (core::publish_atomically(stmt.path, std::as_bytes(std::span<const char>(payload)))) {
        return QueryResult{.success = false,
                           .message = "cannot write '" + stmt.path + "'",
                           .data = {}, .status = Status::Io};
    }

    std::string note;
    if (row_count > 0) {
        note = "Exported " + std::to_string(row_count) +
              " row(s) to " + stmt.path + " (" + fmt + ")";
    } else {
        note = "Exported query result to " + stmt.path + " (" + fmt + ")";
    }
    return QueryResult{.success = true, .message = note, .data = {}};
}

// ---- SUBGRAPH / LAYOUT / EXPORT SNAPSHOT (Apeiron-Viz §5) --------------------

QueryResult Executor::exec_snapshot_export(const SnapshotExportStmt& stmt) {
    if (!ctx_.export_snapshot) return snapshot_unavailable_error();

    // Default path follows the format's extension convention (spec
    // §2.2.4): .aprn-snap for msgpack, .aprn-snap.json for json.
    const bool json = (stmt.format == "json");
    const std::string path = stmt.has_path
        ? stmt.path
        : std::string(json ? "snapshot.aprn-snap.json" : "snapshot.aprn-snap");

    // Honest extension check (spec §2.2.4): a path that already carries
    // one of the two snapshot conventions must agree with the requested
    // format; any other extension passes through as the caller's choice.
    if (!json && ends_with(path, ".aprn-snap.json")) {
        return QueryResult{.success = false,
            .message = "path '" + path + "' ends with .aprn-snap.json, "
                        "the JSON snapshot convention; use format=json or a "
                        ".aprn-snap path",
            .data = {}};
    }
    if (json && ends_with(path, ".aprn-snap")) {
        return QueryResult{.success = false,
            .message = "path '" + path + "' ends with .aprn-snap, "
                        "the msgpack snapshot convention; use format=msgpack "
                        "or a .aprn-snap.json path",
            .data = {}};
    }

    // persistence=true / mapper=true carry this session's latest HOMOLOGY /
    // MAPPER result. Without one, after the graph changed, or when the
    // persistence run did not complete, the export is refused: an empty or
    // partial array would read as a computed result (review 7fea3c6
    // finding 09).
    const uint64_t now = ctx_.generation ? ctx_.generation() : 0;
    const auto refuse = [](std::string message, Status status, std::string expected,
                           std::string hint) {
        QueryResult r{.success = false, .message = "EXPORT SNAPSHOT: " + std::move(message),
                      .data = {}, .status = status};
        r.error = QueryError{.stage = "execute", .expected = std::move(expected),
                             .hint = std::move(hint)};
        return r;
    };
    if (stmt.persistence) {
        if (!ctx_.homology_report_owned)
            return refuse("persistence=true needs a HOMOLOGY result in this session",
                          Status::Unavailable, "a completed HOMOLOGY before the export",
                          "run HOMOLOGY, then EXPORT SNAPSHOT persistence=true");
        if (ctx_.homology_provenance.generation != now)
            return refuse("persistence=true: the graph changed since " +
                              ctx_.homology_provenance.statement + " ran",
                          Status::Stale, "a HOMOLOGY run on the current graph",
                          "run HOMOLOGY again, then export");
        if (ctx_.homology_report_owned->status != systems::HomologyStatus::Complete)
            return refuse(std::string("persistence=true: the last HOMOLOGY is ") +
                              systems::homology_status_name(ctx_.homology_report_owned->status) +
                              (ctx_.homology_report_owned->detail.empty()
                                   ? std::string{}
                                   : " (" + ctx_.homology_report_owned->detail + ")") +
                              "; only a complete barcode is exported",
                          Status::Unavailable, "a complete HOMOLOGY",
                          "lower the radius or the sample so the run completes");
    }
    if (stmt.mapper) {
        if (!ctx_.mapper_result_owned)
            return refuse("mapper=true needs a MAPPER result in this session",
                          Status::Unavailable, "a MAPPER before the export",
                          "run MAPPER, then EXPORT SNAPSHOT mapper=true");
        if (ctx_.mapper_provenance.generation != now)
            return refuse("mapper=true: the graph changed since " +
                              ctx_.mapper_provenance.statement + " ran",
                          Status::Stale, "a MAPPER run on the current graph",
                          "run MAPPER again, then export");
    }
    core::GraphSnapshot::Results results;
    if (stmt.persistence) {
        results.persistence = ctx_.homology_report_owned.get();
        results.persistence_source = {true, ctx_.homology_provenance.statement,
                                      ctx_.homology_provenance.rows};
        results.persistence_radius = ctx_.homology_radius;
    }
    if (stmt.mapper) {
        results.mapper = ctx_.mapper_result_owned.get();
        results.mapper_source = {true, ctx_.mapper_provenance.statement, ctx_.mapper_provenance.rows};
    }
    // layout_from: keep an earlier snapshot's coordinates, so two exports
    // compared side by side share positions.
    std::optional<core::GraphSnapshot> reference;
    uint32_t kept = 0;
    if (!stmt.layout_from.empty()) {
        auto read = ends_with(stmt.layout_from, ".json") ? core::GraphSnapshot::read_json(stmt.layout_from)
                                                         : core::GraphSnapshot::read_msgpack(stmt.layout_from);
        if (!read)
            return refuse("layout_from: " + read.error(), Status::Unavailable, "a readable snapshot file",
                          "export the earlier state with EXPORT SNAPSHOT first");
        reference = std::move(*read);
        const uint32_t n = ctx_.graph ? ctx_.graph->num_nodes() : 0;
        for (const auto& node : reference->nodes)
            if (node.id < n) ++kept;
        results.layout_reference = &*reference;
    }
    auto r = ctx_.export_snapshot(path, stmt.format, stmt.layout, results);
    if (!r) {
        return QueryResult{.success = false, .message = r.error(), .data = {}};
    }
    std::string message = *r;
    if (reference)
        message += "; " + std::to_string(kept) + " node" + (kept == 1 ? "" : "s") +
                   " kept the coordinates of " + stmt.layout_from;
    return QueryResult{.success = true, .message = std::move(message), .data = {}};
}

QueryResult Executor::exec_subgraph(const SubgraphStmt& stmt) {
    if (!ctx_.graph) return QueryResult{.success = false, .message = "No graph loaded", .data = {}, .status = Status::Unavailable};
    auto& g = *ctx_.graph;
    if (stmt.node_id >= g.num_nodes()) {
        return QueryResult{.success = false,
                           .message = "Node out of range (graph has " +
                                      std::to_string(g.num_nodes()) + " nodes)",
                           .data = {}};
    }

    // BFS from the seed, capped at `depth` hops.
    const uint32_t n = g.num_nodes();
    constexpr uint32_t kUnreached = std::numeric_limits<uint32_t>::max();
    std::vector<uint32_t> dist(n, kUnreached);
    std::vector<uint32_t> frontier{stmt.node_id};
    dist[stmt.node_id] = 0;
    for (std::size_t head = 0; head < frontier.size(); ++head) {
        const uint32_t u = frontier[head];
        if (dist[u] >= stmt.depth) continue;
        for (const auto& e : g.neighbors(u)) {
            if (dist[e.target] != kUnreached) continue;
            dist[e.target] = dist[u] + 1;
            frontier.push_back(e.target);
        }
    }

    SubgraphResult sg;
    std::vector<bool> in_sub(n, false);
    for (uint32_t u = 0; u < n; ++u) {
        if (dist[u] == kUnreached) continue;
        in_sub[u] = true;
        sg.nodes.push_back(NodeRow{
            .node_id = u, .degree = g.degree(u),
            .community = (ctx_.communities && u < ctx_.communities->size())
                         ? (*ctx_.communities)[u] : 0u, .text_snippet = {}});
    }

    // Edge rows: each undirected pair once with the lower endpoint first
    // (the SELECT * FROM edges rule), restricted to the reached nodes.
    for (uint32_t u = 0; u < n; ++u) {
        if (!in_sub[u]) continue;
        for (const auto& e : g.neighbors(u)) {
            if (!in_sub[e.target] || !lists_arc(g, u, e)) continue;
            sg.edges.push_back(make_edge_row(g, u, e));
        }
    }

    return QueryResult{
        .success = true,
        .message = "Subgraph of node " + std::to_string(stmt.node_id) +
                   " (depth=" + std::to_string(stmt.depth) + "): " +
                   std::to_string(sg.nodes.size()) + " node(s), " +
                   std::to_string(sg.edges.size()) + " edge(s)",
        .data = std::move(sg)};
}

QueryResult Executor::exec_layout(const LayoutStmt& stmt) {
    if (!ctx_.graph) return QueryResult{.success = false, .message = "No graph loaded", .data = {}, .status = Status::Unavailable};
    auto& g = *ctx_.graph;
    if (g.num_nodes() == 0) {
        return QueryResult{.success = false,
                           .message = "Need at least 1 node for layout", .data = {}};
    }

    {
        // Each iteration: repulsion over all pairs (exact) or a quadtree
        // walk (Barnes-Hut), plus one pass over the arcs. Saturating.
        // n < 2^32, so n*n and n*(bit_width+1) fit in 64 bits; the sums
        // and the product with iterations saturate.
        const uint64_t n = g.num_nodes();
        const uint64_t per_nodes =
            stmt.barnes_hut ? n * (static_cast<uint64_t>(std::bit_width(g.num_nodes())) + 1) : n * n;
        uint64_t per = 0;
        uint64_t work = UINT64_MAX;
        if (!__builtin_add_overflow(per_nodes, static_cast<uint64_t>(g.num_edges()), &per)) {
            if (__builtin_mul_overflow(per, static_cast<uint64_t>(stmt.iterations), &work))
                work = UINT64_MAX;
        }
        if (auto over = plan_over(work, "LAYOUT")) return *over;
    }
    ui::ForceLayoutParams params;
    params.iterations = stmt.iterations;
    // algorithm=bh selects Barnes-Hut repulsion (theta= value or the
    // 0.5 default); fr keeps the exact all-pairs path (theta 0).
    if (stmt.barnes_hut) {
        params.barnes_hut_theta = stmt.has_theta ? stmt.theta : 0.5;
    }

    ui::ForceLayout layout_engine(params);
    layout_engine.compute(g);

    LayoutResult lr;
    const auto& pos = layout_engine.positions();
    const std::size_t count = std::min<std::size_t>(g.num_nodes(), pos.size());
    lr.positions.reserve(count);
    for (std::size_t i = 0; i < count; ++i) {
        lr.positions.push_back(
            LayoutResult::Position{.node_id = static_cast<uint32_t>(i),
                                    .x = pos[i].x, .y = pos[i].y});
    }

    std::string note = "ForceLayout: " + std::to_string(lr.positions.size()) +
                      " node(s), algorithm=" +
                      (stmt.barnes_hut ? "bh" : "fr") +
                      ", iterations=" + std::to_string(stmt.iterations);
    if (stmt.barnes_hut) {
        note += ", theta=" + format_double(params.barnes_hut_theta);
    }
    return QueryResult{.success = true, .message = note, .data = std::move(lr)};
}

QueryResult Executor::exec_load(const LoadStmt& stmt) {
    if (!ctx_.load) return read_only_error();
    auto r = ctx_.load(stmt.path,
                          stmt.has_label ? stmt.label : std::string{},
                          stmt.has_mapping ? stmt.mapping_path : std::string{},
                          stmt.has_dim, stmt.dim, op_);
    if (!r) {
        return QueryResult{.success = false, .message = r.error(), .data = {}};
    }
    return QueryResult{.success = true, .message = *r, .data = {}};
}

QueryResult Executor::exec_link(const LinkStmt& stmt) {
    if (!ctx_.link) return read_only_error();

    uint8_t type_byte = static_cast<uint8_t>(core::EdgeType::Manual);
    if (stmt.has_type) {
        auto t = parse_edge_type(stmt.edge_type);
        if (!t) {
            return QueryResult{
                .success = false,
                .message = "Unknown edge type '" + stmt.edge_type +
                            "'. Expected Original, HNSW, Hallucinated, "
                            "Physarum or Manual",
                .data = {}};
        }
        type_byte = *t;
    }

    const float weight =
        stmt.has_weight ? static_cast<float>(stmt.weight) : 1.0f;
    auto ea = dml_target(ctx_, stmt.a, stmt.inc_a);
    if (!ea) return QueryResult{.success = false, .message = ea.error().first, .data = {}, .status = ea.error().second};
    auto eb = dml_target(ctx_, stmt.b, stmt.inc_b);
    if (!eb) return QueryResult{.success = false, .message = eb.error().first, .data = {}, .status = eb.error().second};
    auto r = ctx_.link(*ea, *eb, weight, type_byte);
    if (!r) {
        return QueryResult{.success = false, .message = r.error(), .data = {}};
    }
    return QueryResult{.success = true, .message = *r, .data = {}};
}

QueryResult Executor::exec_unlink(const UnlinkStmt& stmt) {
    if (stmt.assertion) {
        if (!ctx_.unlink_assertion) return read_only_error();
        auto r = ctx_.unlink_assertion(*stmt.assertion);
        if (!r) return QueryResult{.success = false, .message = r.error(), .data = {}};
        return QueryResult{.success = true, .message = *r, .data = {}};
    }
    if (!ctx_.unlink) return read_only_error();
    auto ea = dml_target(ctx_, stmt.a, stmt.inc_a);
    if (!ea) return QueryResult{.success = false, .message = ea.error().first, .data = {}, .status = ea.error().second};
    auto eb = dml_target(ctx_, stmt.b, stmt.inc_b);
    if (!eb) return QueryResult{.success = false, .message = eb.error().first, .data = {}, .status = eb.error().second};
    int type = static_cast<int>(core::EdgeType::Manual);
    if (stmt.all) {
        type = ExecutorContext::kUnlinkAll;
    } else if (stmt.has_type) {
        auto t = parse_edge_type(stmt.edge_type);
        if (!t) {
            return QueryResult{.success = false,
                               .message = "Unknown edge type '" + stmt.edge_type +
                                          "'. Expected Original, HNSW, Hallucinated, "
                                          "Physarum or Manual",
                               .data = {}, .status = Status::InvalidInput};
        }
        type = *t;
    }
    auto r = ctx_.unlink(*ea, *eb, type);
    if (!r) {
        return QueryResult{.success = false, .message = r.error(), .data = {}};
    }
    return QueryResult{.success = true, .message = *r, .data = {}};
}

QueryResult Executor::exec_delete(const DeleteStmt& stmt) {
    if (!ctx_.delete_entity) return read_only_error();
    auto eid = dml_target(ctx_, stmt.id, stmt.inc);
    if (!eid) return QueryResult{.success = false, .message = eid.error().first, .data = {}, .status = eid.error().second};
    auto r = ctx_.delete_entity(*eid);
    if (!r) {
        return QueryResult{.success = false, .message = r.error(), .data = {}};
    }
    return QueryResult{.success = true, .message = *r, .data = {}};
}

QueryResult Executor::exec_insert(const InsertStmt& stmt) {
    if (!ctx_.insert_node) return read_only_error();

    std::vector<float> vec;
    if (stmt.has_vector) {
        vec.reserve(stmt.vector.size());
        for (double d : stmt.vector) {
            vec.push_back(static_cast<float>(d));
        }
    }

    auto r = ctx_.insert_node(
        stmt.text, vec, stmt.has_vector,
        stmt.has_metadata ? stmt.metadata : std::string{},
        stmt.has_metadata);
    if (!r) {
        return QueryResult{.success = false, .message = r.error(), .data = {}};
    }
    // Report the new node in the executor's node-id convention.
    const uint32_t nid = ctx_.entity_to_node
        ? ctx_.entity_to_node(*r)
        : static_cast<uint32_t>(*r);
    return QueryResult{.success = true,
                       .message = "Inserted node " + std::to_string(nid),
                       .data = {}};
}

QueryResult Executor::exec_update(const UpdateStmt& stmt) {
    auto eid_or_err = dml_target(ctx_, stmt.id, stmt.inc);
    if (!eid_or_err) {
        return QueryResult{.success = false,
                           .message = eid_or_err.error().first, .data = {},
                           .status = eid_or_err.error().second};
    }
    const EntityId eid = *eid_or_err;
    ExecutorContext::MutationResult r = std::unexpected(std::string{"unreachable"});
    bool hooked = false;
    switch (stmt.kind) {
        case UpdateStmt::Kind::Metadata:
            if (ctx_.set_metadata) {
                r = ctx_.set_metadata(eid, stmt.value);
                hooked = true;
            }
            break;
        case UpdateStmt::Kind::Tag:
            if (ctx_.set_tag) {
                r = ctx_.set_tag(eid, stmt.value);
                hooked = true;
            }
            break;
        case UpdateStmt::Kind::Note:
            if (ctx_.add_note) {
                r = ctx_.add_note(eid, stmt.value);
                hooked = true;
            }
            break;
    }
    if (!hooked) return read_only_error();
    if (!r) {
        return QueryResult{.success = false, .message = r.error(), .data = {}};
    }
    return QueryResult{.success = true, .message = *r, .data = {}};
}

// ---- Condition evaluation ---------------------------------------------------

bool Executor::eval_condition(const Condition& cond, uint32_t node_id) const {
    return std::visit([&](auto& n) -> bool {
        using T = std::decay_t<decltype(n)>;
        if constexpr (std::is_same_v<T, Comparison>) {
            if (!n.metadata_key.empty()) {
                if (!ctx_.get_metadata) return false;
                std::string json = ctx_.get_metadata(node_id);
                if (json.empty()) return false;
                auto mv = json_top_level_value(json, n.metadata_key);
                if (!mv) return false;
                return compare_metadata_value(*mv, n.op, n.value);
            }
            if (n.op == CompOp::Contains) {
                std::string haystack;
                if (n.field == "text") {
                    if (!ctx_.get_text) return false;
                    haystack = ctx_.get_text(node_id);
                } else {
                    auto fv = node_field(node_id, n.field);
                    if (!fv) return false;
                    haystack = format_value(*fv);
                }
                return ascii_icontains(haystack, format_value(n.value));
            }
            auto fv = node_field(node_id, n.field);
            if (!fv) return false;
            auto lhs = value_as_double(*fv);
            auto rhs = value_as_double(n.value);
            if (lhs && rhs) return compare_double(*lhs, n.op, *rhs);
            auto ls = value_as_string(*fv);
            auto rs = value_as_string(n.value);
            if (ls && rs) return compare_string(*ls, n.op, *rs);
            return false;
        } else if constexpr (std::is_same_v<T, FunctionPred>) {
            return eval_func_pred(n.name, n.args, node_id, *ctx_.graph);
        } else if constexpr (std::is_same_v<T, BoolOp>) {
            bool l = eval_condition(*n.left, node_id);
            return (n.op == BoolOpType::And) ? (l && eval_condition(*n.right, node_id))
                                             : (l || eval_condition(*n.right, node_id));
        } else if constexpr (std::is_same_v<T, NotOp>) {
            return !eval_condition(*n.operand, node_id);
        }
    }, cond.node);
}

bool Executor::eval_edge_condition(
    const Condition& cond, uint32_t src, const core::HalfEdge& edge) const {
    return std::visit([&](auto& n) -> bool {
        using T = std::decay_t<decltype(n)>;
        if constexpr (std::is_same_v<T, Comparison>) {
            if (!n.metadata_key.empty()) return false;  // edges carry no metadata
            if (n.op == CompOp::Contains) {
                auto fv = edge_field(src, edge, n.field);
                if (!fv) return false;
                return ascii_icontains(format_value(*fv), format_value(n.value));
            }
            auto fv = edge_field(src, edge, n.field);
            if (!fv) return false;
            auto lhs = value_as_double(*fv);
            auto rhs = value_as_double(n.value);
            if (lhs && rhs) return compare_double(*lhs, n.op, *rhs);
            auto ls = value_as_string(*fv);
            auto rs = value_as_string(n.value);
            if (ls && rs) return compare_string(*ls, n.op, *rs);
            return false;
        } else if constexpr (std::is_same_v<T, BoolOp>) {
            bool l = eval_edge_condition(*n.left, src, edge);
            return (n.op == BoolOpType::And) ? (l && eval_edge_condition(*n.right, src, edge))
                                             : (l || eval_edge_condition(*n.right, src, edge));
        } else if constexpr (std::is_same_v<T, NotOp>) {
            return !eval_edge_condition(*n.operand, src, edge);
        } else { return false; }
    }, cond.node);
}

bool Executor::eval_match_condition(
    const Condition& cond, uint32_t src, uint32_t dst,
    const core::HalfEdge& edge, std::string_view src_var,
    std::string_view dst_var, std::string_view edge_var) const {
    return std::visit([&](auto& n) -> bool {
        using T = std::decay_t<decltype(n)>;
        if constexpr (std::is_same_v<T, Comparison>) {
            // Metadata predicates bind to the prefixed variable (default src).
            if (!n.metadata_key.empty()) {
                uint32_t node = src;
                if (!n.metadata_var.empty()) {
                    if (ascii_iequals(n.metadata_var, dst_var)) {
                        node = dst;
                    } else if (!ascii_iequals(n.metadata_var, src_var)) {
                        return false;  // unbound variable
                    }
                }
                if (!ctx_.get_metadata) return false;
                std::string json = ctx_.get_metadata(node);
                if (json.empty()) return false;
                auto mv = json_top_level_value(json, n.metadata_key);
                if (!mv) return false;
                return compare_metadata_value(*mv, n.op, n.value);
            }
            // Split a bound-variable prefix off the field name: the source
            // variable resolves against src, the destination variable
            // against dst, the edge variable against the row's edge.
            // A bare field resolves against the source node.
            std::string_view f = n.field;
            uint32_t node = src;
            bool as_edge = false;
            const auto dot = f.find('.');
            if (dot != std::string_view::npos) {
                const std::string_view var = f.substr(0, dot);
                f.remove_prefix(dot + 1);
                if (ascii_iequals(var, src_var)) {
                    node = src;
                } else if (ascii_iequals(var, dst_var)) {
                    node = dst;
                } else if (ascii_iequals(var, edge_var)) {
                    as_edge = true;
                } else {
                    return false;  // unbound variable
                }
            }
            if (as_edge) {
                if (n.op == CompOp::Contains) {
                    auto fv = edge_field(src, edge, std::string(f));
                    if (!fv) return false;
                    return ascii_icontains(format_value(*fv),
                                           format_value(n.value));
                }
                auto fv = edge_field(src, edge, std::string(f));
                if (!fv) return false;
                auto lhs = value_as_double(*fv);
                auto rhs = value_as_double(n.value);
                if (lhs && rhs) return compare_double(*lhs, n.op, *rhs);
                auto ls = value_as_string(*fv);
                auto rs = value_as_string(n.value);
                if (ls && rs) return compare_string(*ls, n.op, *rs);
                return false;
            }
            if (n.op == CompOp::Contains) {
                std::string haystack;
                if (f == "text") {
                    if (!ctx_.get_text) return false;
                    haystack = ctx_.get_text(node);
                } else {
                    auto fv = node_field(node, std::string(f));
                    if (!fv) return false;
                    haystack = format_value(*fv);
                }
                return ascii_icontains(haystack, format_value(n.value));
            }
            auto fv = node_field(node, std::string(f));
            if (!fv) return false;
            auto lhs = value_as_double(*fv);
            auto rhs = value_as_double(n.value);
            if (lhs && rhs) return compare_double(*lhs, n.op, *rhs);
            auto ls = value_as_string(*fv);
            auto rs = value_as_string(n.value);
            if (ls && rs) return compare_string(*ls, n.op, *rs);
            return false;
        } else if constexpr (std::is_same_v<T, FunctionPred>) {
            // Predicates evaluate against the prefixed variable's node
            // (source by default).
            std::string_view fname = n.name;
            uint32_t fn_node = src;
            const auto dot = fname.find('.');
            if (dot != std::string_view::npos) {
                const std::string_view var = fname.substr(0, dot);
                fname.remove_prefix(dot + 1);
                if (ascii_iequals(var, dst_var)) {
                    fn_node = dst;
                } else if (!ascii_iequals(var, src_var)) {
                    return false;  // unbound variable
                }
            }
            return eval_func_pred(fname, n.args, fn_node, *ctx_.graph);
        } else if constexpr (std::is_same_v<T, BoolOp>) {
            const bool l = eval_match_condition(
                *n.left, src, dst, edge, src_var, dst_var, edge_var);
            return (n.op == BoolOpType::And)
                ? (l && eval_match_condition(
                       *n.right, src, dst, edge, src_var, dst_var, edge_var))
                : (l || eval_match_condition(
                       *n.right, src, dst, edge, src_var, dst_var, edge_var));
        } else if constexpr (std::is_same_v<T, NotOp>) {
            return !eval_match_condition(
                *n.operand, src, dst, edge, src_var, dst_var, edge_var);
        } else { return false; }
    }, cond.node);
}

// ---- Field accessors --------------------------------------------------------

std::optional<Value> Executor::node_field(uint32_t node_id, const std::string& field) const {
    auto& g = *ctx_.graph;
    if (field == "degree") return Value{static_cast<int64_t>(g.degree(node_id))};
    if (field == "node_id" || field == "id") return Value{static_cast<int64_t>(node_id)};
    if (field == "community" || field == "cluster_id") {
        if (ctx_.communities && node_id < ctx_.communities->size())
            return Value{static_cast<int64_t>((*ctx_.communities)[node_id])};
        return Value{int64_t{0}};
    }
    return std::nullopt;
}

std::optional<Value> Executor::edge_field(
    uint32_t src, const core::HalfEdge& edge, const std::string& field) const {
    if (field == "weight")       return Value{static_cast<double>(edge.weight)};
    if (field == "conductivity") return Value{static_cast<double>(edge.conductivity)};
    if (field == "length")       return Value{static_cast<double>(edge.length)};
    if (field == "type")         return Value{edge_type_str(edge.type)};
    if (field == "source" || field == "src") return Value{static_cast<int64_t>(src)};
    if (field == "target" || field == "dst") return Value{static_cast<int64_t>(edge.target)};
    return std::nullopt;
}

EntityId Executor::node_to_entity(uint32_t node_id) const {
    if (ctx_.node_entity) return ctx_.node_entity(node_id);
    return static_cast<EntityId>(node_id);
}

} // namespace apeiron::query
