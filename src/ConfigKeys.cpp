// src/ConfigKeys.cpp
// ============================================================================
// Apeiron — the configuration key registry. See ConfigKeys.hpp.
// ============================================================================

#include "apeiron/ConfigKeys.hpp"

#include <confy/Loader.hpp>
#include <confy/Parse.hpp>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <cstdint>
#include <exception>
#include <limits>

namespace apeiron {

namespace {

/// Edit distance (Levenshtein), for suggestions only.
std::size_t edit_distance(std::string_view a, std::string_view b)
{
    std::vector<std::size_t> row(b.size() + 1);
    for (std::size_t j = 0; j <= b.size(); ++j) row[j] = j;
    for (std::size_t i = 1; i <= a.size(); ++i) {
        std::size_t diag = row[0];
        row[0] = i;
        for (std::size_t j = 1; j <= b.size(); ++j) {
            const std::size_t up = row[j];
            row[j] = std::min({row[j] + 1, row[j - 1] + 1, diag + (a[i - 1] == b[j - 1] ? 0 : 1)});
            diag = up;
        }
    }
    return row[b.size()];
}

} // namespace

namespace {

enum class Kind { Integer, Number, Boolean, String, StringList };

/// What one key takes. Integers are TOML integers in [lo, hi]; numbers are
/// integers or floats, finite, in [flo, fhi] (flo excluded when flo_open);
/// a string with `choices` ("a|b") must be one of them.
struct KeyRule {
    std::string_view key;
    Kind kind;
    int64_t lo = 0;
    int64_t hi = 0;
    double flo = 0.0;
    double fhi = 0.0;
    bool flo_open = false;
    std::string_view choices = {};
};

constexpr int64_t kI32 = std::numeric_limits<int32_t>::max();
constexpr int64_t kI64 = std::numeric_limits<int64_t>::max();
constexpr double kF32 = static_cast<double>(std::numeric_limits<float>::max());

constexpr KeyRule I(std::string_view k, int64_t lo, int64_t hi) { return {k, Kind::Integer, lo, hi}; }
constexpr KeyRule N(std::string_view k, double lo, double hi, bool open = false)
{
    return {k, Kind::Number, 0, 0, lo, hi, open};
}
constexpr KeyRule B(std::string_view k) { return {k, Kind::Boolean}; }
constexpr KeyRule S(std::string_view k, std::string_view choices = {})
{
    return {k, Kind::String, 0, 0, 0.0, 0.0, false, choices};
}
constexpr KeyRule L(std::string_view k) { return {k, Kind::StringList}; }

// Keep in step with config/apeiron.toml and docs/reference/configuration.md.
// The ranges are what the readers can use: a key read as `int` stops at
// INT32_MAX, the HNSW bounds are HNSWConfig::error()'s, sizes stay where
// the arena's byte arithmetic cannot overflow, and a float key stops at
// FLT_MAX. 0 is allowed where the reference gives it a meaning ("none",
// "off", "follow vsync"); spec T03/T04: zero means zero.
constexpr KeyRule kRules[] = {
    I("arena.size_mb", 1, int64_t{1} << 26),            // 64 TiB in MiB
    I("arena.entity_capacity", 1, int64_t{1} << 40),
    I("embedding.dimension", 1, int64_t{1} << 20),
    I("hnsw.M", 2, 127),
    I("hnsw.ef_construction", 2, 65535),
    I("hnsw.ef_search", 1, 65535),
    I("hnsw.max_layers", 1, 32),
    I("hnsw.seed", std::numeric_limits<int64_t>::min(), kI64),
    S("hnsw.selection", "diversified|simple"),
    I("physarum.iterations", 0, kI32),
    N("physarum.eta", 0.0, 1.0, true),
    N("automata.ch_threshold", 0.0, kF32),
    I("automata.scan_interval_ms", 1, kI32),
    B("automata.auto_insert"),
    S("community.algorithm", "louvain"),
    I("community.max_iterations", 0, kI32),
    N("community.convergence_theta", 0.0, kF32),
    I("community.seed", std::numeric_limits<int64_t>::min(), kI64),
    B("tui.braille_enabled"),
    S("tui.color_mode"),
    I("tui.refresh_rate_ms", 1, kI32),
    I("tui.command_history_lines", 1, kI32),
    I("query.snippet_max_len", 0, kI32),
    I("query.homology_sample_cap", 0, kI32),
    N("query.graph_rerank_weight", 0.0, kF32),
    N("query.graph_rerank_predicted_bonus", 0.0, kF32),
    I("query.deadline_ms", 0, kI64),
    I("query.max_rows", 0, kI64),
    I("query.max_statement_bytes", 0, kI64),
    I("query.max_tokens", 0, kI64),
    I("query.max_ast_depth", 0, kI64),
    I("query.max_plan_work", 0, kI64),
    I("query.max_results", 0, kI64),
    I("query.homology_max_edges", 0, kI64),
    I("query.homology_max_triangles", 0, kI64),
    I("ingest.chunk_size", 1, kI32),
    I("ingest.chunk_overlap", 0, kI32),
    I("ingest.min_chunk_len", 0, kI32),
    S("ingest.embedding_provider", "stub|file|external"),
    S("ingest.embedding_file"),
    I("ingest.embedding_dim", 1, int64_t{1} << 20),
    I("ingest.graph_k", 0, kI32),
    I("ingest.threads", 1, kI32),
    I("dbscan.auto_epsilon_k", 1, kI32),
    N("dbscan.auto_epsilon_percentile", 0.0, 1.0),
    S("plugins.directory"),
    L("plugins.libraries"),
    S("observability.metrics_path"),
    S("observability.trace_path"),
    I("observability.log_max_bytes", 0, kI64),
    I("observability.log_retain", 0, 1000),
    B("ipc.enabled"),
    S("ipc.socket_path"),
    I("ipc.max_clients", 0, kI32),
    I("ipc.buffer_size_kb", 1, int64_t{1} << 22),        // 4 GiB frames
    I("ipc.heartbeat_interval_ms", 1, kI32),
    S("viz.backend", "imgui_sdl3"),
    I("viz.window_width", 1, 65535),
    I("viz.window_height", 1, 65535),
    I("viz.target_fps", 0, kI32),
    S("viz.theme", "dark|light|solarized|high-contrast"),
    I("viz.msaa_samples", 0, 16),
    S("viz.default_layout", "fruchterman_reingold|barnes_hut"),
    N("viz.layout_theta", 0.0, kF32),
    I("viz.layout_steps_per_frame", 1, kI32),
    N("viz.zoom_threshold_overview", 0.0, kF32, true),
    N("viz.zoom_threshold_labels", 0.0, kF32, true),
    N("viz.zoom_threshold_detail", 0.0, kF32, true),
    I("viz.max_visible_nodes", 0, kI32),
    I("viz.max_visible_edges", 0, kI32),
    N("viz.edge_width_base", 0.0, kF32),
    N("viz.edge_width_physarum_scale", 0.0, kF32),
    N("viz.edge_dash_length", 0.0, kF32, true),
    N("viz.edge_dash_gap", 0.0, kF32),
    N("viz.node_radius_base", 0.0, kF32),
    N("viz.node_radius_degree_scale", 0.0, kF32),
    N("viz.node_border_width", 0.0, kF32),
    N("viz.node_border_width_selected", 0.0, kF32),
    S("viz.export_format"),
    B("viz.reduce_motion"),
};

} // namespace

const std::vector<std::string_view>& known_config_keys()
{
    static const std::vector<std::string_view> keys = [] {
        std::vector<std::string_view> k;
        for (const auto& r : kRules) k.push_back(r.key);
        std::sort(k.begin(), k.end());
        return k;
    }();
    return keys;
}

namespace {

/// Keys that once existed, with what replaced them: named outright
/// instead of guessed at.
struct RetiredKey {
    std::string_view key;
    std::string_view note;
};
constexpr RetiredKey kRetired[] = {
    {"physarum.decay_rate", "retired with fixed-pressure Physarum; use physarum.eta"},
    {"physarum.adaptation_step", "retired with fixed-pressure Physarum; use physarum.eta"},
};

} // namespace

std::vector<UnknownConfigKey> unknown_config_keys(const std::vector<std::string>& file_keys)
{
    const auto& known = known_config_keys();
    std::vector<UnknownConfigKey> out;
    for (const auto& key : file_keys) {
        if (std::binary_search(known.begin(), known.end(), std::string_view(key))) continue;
        UnknownConfigKey u{key, {}, {}};
        const auto retired = std::find_if(std::begin(kRetired), std::end(kRetired),
                                          [&](const RetiredKey& r) { return r.key == key; });
        if (retired != std::end(kRetired)) {
            u.retired = std::string(retired->note);
            out.push_back(std::move(u));
            continue;
        }
        std::size_t best = 4;  // suggest only close matches
        for (const auto candidate : known) {
            const std::size_t d = edit_distance(key, candidate);
            if (d < best) {
                best = d;
                u.suggestion = std::string(candidate);
            }
        }
        out.push_back(std::move(u));
    }
    return out;
}

namespace {

/// Leaves of a parsed file as dotted paths; arrays are leaves.
void flatten(const confy::Value& v, const std::string& prefix, std::vector<std::string>& out)
{
    if (!v.is_object()) {
        out.push_back(prefix);
        return;
    }
    if (v.empty() && !prefix.empty()) {
        out.push_back(prefix);  // an empty [section] nobody reads
        return;
    }
    for (auto it = v.begin(); it != v.end(); ++it) {
        flatten(it.value(), prefix.empty() ? it.key() : prefix + "." + it.key(), out);
    }
}

} // namespace

namespace {

std::string shown(const confy::Value& v)
{
    std::string text = v.dump(-1, ' ', false, confy::Value::error_handler_t::replace);
    if (text.size() > 40) text = text.substr(0, 37) + "...";
    return text;
}

std::string number_text(double v)
{
    if (v >= kF32) return "FLT_MAX";
    std::string t = std::to_string(v);
    t.erase(t.find_last_not_of('0') + 1);
    if (!t.empty() && t.back() == '.') t.pop_back();
    return t;
}

std::string expectation(const KeyRule& r)
{
    switch (r.kind) {
        case Kind::Integer:
            if (r.lo == std::numeric_limits<int64_t>::min()) return "an integer";
            return "an integer from " + std::to_string(r.lo) + " to " + std::to_string(r.hi);
        case Kind::Number:
            return std::string("a finite number ") + (r.flo_open ? "above " : "from ") + number_text(r.flo) +
                   (r.flo_open ? " up to " : " to ") + number_text(r.fhi);
        case Kind::Boolean:
            return "true or false";
        case Kind::String: {
            if (r.choices.empty()) return "a string";
            std::string out = "one of ";
            std::string_view rest = r.choices;
            bool first = true;
            while (!rest.empty()) {
                const auto bar = rest.find('|');
                out += (first ? "\"" : ", \"") + std::string(rest.substr(0, bar)) + "\"";
                first = false;
                rest = bar == std::string_view::npos ? std::string_view{} : rest.substr(bar + 1);
            }
            return out;
        }
        case Kind::StringList:
            return "a list of strings";
    }
    return {};
}

bool acceptable(const KeyRule& r, const confy::Value& v)
{
    switch (r.kind) {
        case Kind::Integer: {
            if (v.is_number_unsigned()) {
                const auto u = v.get<uint64_t>();
                return u <= static_cast<uint64_t>(kI64) && static_cast<int64_t>(u) >= r.lo &&
                       static_cast<int64_t>(u) <= r.hi;
            }
            if (!v.is_number_integer()) return false;
            const auto i = v.get<int64_t>();
            return i >= r.lo && i <= r.hi;
        }
        case Kind::Number: {
            if (!v.is_number()) return false;
            const double d = v.get<double>();
            if (!std::isfinite(d) || d > r.fhi) return false;
            return r.flo_open ? d > r.flo : d >= r.flo;
        }
        case Kind::Boolean:
            return v.is_boolean();
        case Kind::String: {
            if (!v.is_string()) return false;
            if (r.choices.empty()) return true;
            const auto& text = v.get_ref<const std::string&>();
            std::string_view rest = r.choices;
            while (!rest.empty()) {
                const auto bar = rest.find('|');
                if (rest.substr(0, bar) == text) return true;
                rest = bar == std::string_view::npos ? std::string_view{} : rest.substr(bar + 1);
            }
            return false;
        }
        case Kind::StringList:
            return v.is_array() && std::all_of(v.begin(), v.end(), [](const confy::Value& e) { return e.is_string(); });
    }
    return false;
}

} // namespace

std::vector<ConfigValueProblem> config_value_problems(const confy::Value& tree)
{
    std::vector<ConfigValueProblem> out;
    if (!tree.is_object()) return out;
    for (const auto& r : kRules) {
        const auto dot = r.key.find('.');
        const auto sec = tree.find(std::string(r.key.substr(0, dot)));
        if (sec == tree.end() || !sec->is_object()) continue;
        const auto val = sec->find(std::string(r.key.substr(dot + 1)));
        if (val == sec->end()) continue;
        if (!acceptable(r, *val)) out.push_back({std::string(r.key), shown(*val), expectation(r)});
    }
    return out;
}

std::string config_value_problems_message(const std::string& source,
                                          const std::vector<ConfigValueProblem>& problems)
{
    std::string msg = "Error: " + source + " sets " + std::to_string(problems.size()) +
                      (problems.size() == 1 ? " value" : " values") + " no command can use:";
    for (const auto& p : problems) msg += "\n  " + p.key + " = " + p.value + ": takes " + p.expected;
    msg += "\nCorrect them; see docs/reference/configuration.md.";
    return msg;
}

std::string config_environment_name(std::string_view key)
{
    std::string name = "APRN_";
    for (const char c : key) name += c == '.' ? '_' : static_cast<char>(std::toupper(static_cast<unsigned char>(c)));
    return name;
}

std::size_t apply_registry_environment(confy::Config& cfg)
{
    std::size_t applied = 0;
    for (const auto& r : kRules) {
        const char* raw = std::getenv(config_environment_name(r.key).c_str());
        if (raw == nullptr) continue;
        confy::Value value;
        try {
            value = confy::parse_value(raw);
        } catch (const std::exception&) {
            value = std::string(raw);  // e.g. digits past int64: refused by the value check
        }
        cfg.set(std::string(r.key), value);
        ++applied;
    }
    return applied;
}

std::string check_config_environment(const confy::Value& merged)
{
    const auto problems = config_value_problems(merged);
    return problems.empty() ? std::string{} : config_value_problems_message("the APRN_ environment", problems);
}

std::string check_config_file(const std::string& path)
{
    std::vector<std::string> keys;
    confy::Value tree;
    try {
        tree = confy::load_config_file(path);
        flatten(tree, {}, keys);
    } catch (const std::exception& e) {
        return "Error: cannot read config " + path + ": " + e.what();
    }
    const auto unknown = unknown_config_keys(keys);
    if (!unknown.empty()) return unknown_config_keys_message(path, unknown);
    const auto problems = config_value_problems(tree);
    return problems.empty() ? std::string{} : config_value_problems_message(path, problems);
}

std::string unknown_config_keys_message(const std::string& file,
                                        const std::vector<UnknownConfigKey>& keys)
{
    std::string msg = "Error: " + file + " sets " + std::to_string(keys.size()) +
                      (keys.size() == 1 ? " key" : " keys") + " no command reads:";
    for (const auto& k : keys) {
        msg += "\n  " + k.key;
        if (!k.retired.empty()) {
            msg += " (" + k.retired + ")";
        } else if (!k.suggestion.empty()) {
            msg += " (did you mean " + k.suggestion + "?)";
        }
    }
    msg += "\nRemove or correct them; see docs/reference/configuration.md.";
    return msg;
}

} // namespace apeiron
