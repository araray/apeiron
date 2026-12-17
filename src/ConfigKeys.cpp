// src/ConfigKeys.cpp
// ============================================================================
// Apeiron — the configuration key registry. See ConfigKeys.hpp.
// ============================================================================

#include "apeiron/ConfigKeys.hpp"

#include <confy/Loader.hpp>

#include <algorithm>
#include <exception>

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

const std::vector<std::string_view>& known_config_keys()
{
    // Keep in step with config/apeiron.toml and docs/reference/configuration.md.
    static const std::vector<std::string_view> keys = [] {
        std::vector<std::string_view> k = {
            "arena.size_mb", "arena.entity_capacity",
            "embedding.dimension",
            "hnsw.M", "hnsw.ef_construction", "hnsw.ef_search", "hnsw.max_layers", "hnsw.seed",
            "hnsw.selection",
            "physarum.iterations", "physarum.eta",
            "automata.ch_threshold", "automata.scan_interval_ms", "automata.auto_insert",
            "community.algorithm", "community.max_iterations", "community.convergence_theta",
            "community.seed",
            "tui.braille_enabled", "tui.color_mode", "tui.refresh_rate_ms",
            "tui.command_history_lines",
            "query.snippet_max_len", "query.homology_sample_cap", "query.graph_rerank_weight",
            "query.graph_rerank_predicted_bonus",
            "query.deadline_ms", "query.max_rows", "query.max_statement_bytes",
            "query.max_tokens", "query.max_ast_depth", "query.max_plan_work", "query.max_results",
            "query.homology_max_edges", "query.homology_max_triangles",
            "ingest.chunk_size", "ingest.chunk_overlap", "ingest.min_chunk_len",
            "ingest.embedding_provider", "ingest.embedding_file", "ingest.embedding_dim",
            "ingest.graph_k", "ingest.threads",
            "dbscan.auto_epsilon_k", "dbscan.auto_epsilon_percentile",
            "plugins.directory", "plugins.libraries", "observability.metrics_path", "observability.trace_path",
            "observability.log_max_bytes", "observability.log_retain",
            "ipc.enabled", "ipc.socket_path", "ipc.max_clients", "ipc.buffer_size_kb",
            "ipc.heartbeat_interval_ms",
            "viz.backend", "viz.window_width", "viz.window_height", "viz.target_fps", "viz.theme",
            "viz.msaa_samples", "viz.default_layout", "viz.layout_theta",
            "viz.layout_steps_per_frame", "viz.zoom_threshold_overview",
            "viz.zoom_threshold_labels", "viz.zoom_threshold_detail", "viz.max_visible_nodes",
            "viz.max_visible_edges", "viz.edge_width_base", "viz.edge_width_physarum_scale",
            "viz.edge_dash_length", "viz.edge_dash_gap", "viz.node_radius_base",
            "viz.node_radius_degree_scale", "viz.node_border_width",
            "viz.node_border_width_selected", "viz.export_format", "viz.reduce_motion",
        };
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

std::string check_config_file(const std::string& path)
{
    std::vector<std::string> keys;
    try {
        flatten(confy::load_config_file(path), {}, keys);
    } catch (const std::exception& e) {
        return "Error: cannot read config " + path + ": " + e.what();
    }
    const auto unknown = unknown_config_keys(keys);
    return unknown.empty() ? std::string{} : unknown_config_keys_message(path, unknown);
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
