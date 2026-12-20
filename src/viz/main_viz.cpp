// src/viz/main_viz.cpp
// ============================================================================
// Apeiron — aprn-viz entry point (viz spec §3.2, §4.7, §7.1, phase 8c)
// ============================================================================
//
// Usage:
//   aprn-viz [snapshot.aprn-snap] [--config PATH]
//           [--connect PATH] [--width N --height N] [--check]
//
// Loads a GraphSnapshot (.aprn-snap msgpack or .aprn-snap.json JSON,
// auto-detected by extension) and renders it; with no argument a
// deterministic 30-node demo snapshot renders instead (spec §8c success
// criteria). Snapshots without stored positions get a progressive
// ForceLayout that steps ≤ layout_steps_per_frame iterations per frame
// under a ≤2 ms budget (§3.2), so the graph visibly settles while the
// loop stays responsive. Camera: drag pans, wheel zooms on the cursor,
// click selects; double-click fits the clicked node's 2-hop neighborhood
// and right-click opens the node context menu (§4.1.5); T cycles the
// theme (§4.7), L re-runs the layout, F fits all nodes, E opens the
// export window and F10 captures a PNG (phase 10). The 8d panels —
// Inspector (§4.2, right), Lens controls (§4.1.5, left), Command bar
// (§4.6, bottom) — float over the canvas; their CQL runs against the
// loaded snapshot and the results land in the bar. The 9a persistence
// panel (§4.3, left beside the lens dock) computes PH on demand and
// links diagram clicks back to the canvas (§5.4: the picked feature's
// nodes/edges draw as a highlight overlay). The 9b additions: the
// Mapper skeleton panel (§4.5, right column below the inspector) links
// Reeb boxes/edges to the canvas the same way, and the §4.4 Physarum
// flow overlay — every PATHFIND through the command bar or the context
// menu paints Viridis pressure discs + conductivity rivers + flow
// particles with the primary path on top, fading over 5 s. ESC /
// window close exits.
//
// Phase 10: the §5.5 replay transport (left column, below the §4.3
// persistence pane) time-lapses the drained EventLog — play/pause,
// speed, scrub — by re-applying the recorded event prefix over a base
// snapshot copy each engaged frame (the live snapshot is never mutated;
// the canvas shows the reconstruction while the transport is engaged,
// and hands it back when the movie runs to its end). The consistency
// drill-down pane (left column, below the replay transport) ranks the
// drilled node's incident coboundaries worst-first; a row pick
// highlights the edge on the canvas and flies the camera to its far
// endpoint. Shift+left-drag lassos a multi-selection (the canvas
// highlight whenever no panel pick outranks it), and the context menu
// gains "Drill down consistency", "Extract subgraph (2-hop)" — an
// independent floating canvas with its own camera — and "Run CH on
// selection" — Cannistraci-Hebb proposals in their own window. The
// item-4 export: the E window writes GraphML/GEXF/native
// snapshot/PNG files named after the arena path into the working
// directory; F10 captures the completed frame straight to PNG.
//
// Configuration comes from the [viz] section of the TOML config (§7.1),
// located like the aprn CLI does it: explicit --config path, else
// ./apeiron.toml, else ./config/apeiron.toml, else defaults + APRN_VIZ_*
// environment overrides. Absent or wrongly-typed keys fall back to the
// pre-config behavior — a missing [viz] section never fails startup.
// CLI --width/--height override the config's window size.
//
// --check: integration self-test — init SDL/OpenGL/ImGui, render exactly
// one frame (at most one bounded layout step), tear down, exit 0 (nonzero
// + reason on a headless host).
//
// The 9c IPC client (§6.4): --connect PATH attaches to a running
// engine. Each frame drains the socket within a ≤2 ms budget and
// applies FullSnapshot/EdgeDelta/NodeDelta/LayoutUpdate/EventBatch
// frames to the in-memory snapshot, so a CH-added edge appears within
// one frame of the engine broadcasting it. While connected, command-bar
// CQL routes to the engine as a CommandRequest (a "→ engine (id N)"
// hint acknowledges it) and the text-only CommandResult lands in the
// bar through the same append path local runs use — PINNED: the §4.4
// Physarum overlay stays a local-snapshot feature and never arms on a
// connected run. A failed connect is a stderr note only: the app keeps
// rendering the file/demo snapshot, with the status line reporting
// "IPC: <path> (offline)" until an engine shows up.
//
// ============================================================================

#include "apeiron/Apeiron.hpp"
#include "apeiron/ConfigKeys.hpp"
#include "apeiron/ipc/IpcClient.hpp"

#include "apeiron/viz/CommandBar.hpp"
#include "apeiron/viz/DrilldownPanel.hpp"
#include "apeiron/viz/GraphExport.hpp"
#include "apeiron/viz/GraphRenderer.hpp"
#include "apeiron/viz/InspectorPanel.hpp"
#include "apeiron/viz/LensControls.hpp"
#include "apeiron/viz/MapperPanel.hpp"
#include "apeiron/viz/PersistencePanel.hpp"
#include "apeiron/viz/ReplayPanel.hpp"
#include "apeiron/viz/Selection.hpp"
#include "apeiron/viz/panels.hpp"
#include "apeiron/viz/SnapshotQuery.hpp"
#include "apeiron/viz/SubgraphModel.hpp"
#include "apeiron/viz/Theme.hpp"
#include "apeiron/viz/VizEngine.hpp"

#include <confy/Config.hpp>

#if defined(__GNUC__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wconversion"
#pragma GCC diagnostic ignored "-Wsign-conversion"
#pragma GCC diagnostic ignored "-Wpedantic"
#endif
#include <imgui.h>
#if defined(__GNUC__)
#pragma GCC diagnostic pop
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>
#include <map>
#include <cstddef>
#include <cstdio>
#include <expected>
#include <filesystem>
#include <fstream>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {

using apeiron::core::GraphSnapshot;

// ---- [viz] configuration (spec §7.1) ---------------------------------------

/// Every §7.1 [viz] key. The defaults are the pre-config seed behavior
/// (window 1280×800, dark theme, vsync, exact Fruchterman-Reingold layout,
/// the seed GraphRenderer constants); each key falls back individually so
/// a partial or missing section never fails startup.
struct VizConfig {
    std::string backend = "imgui_sdl3";  // only backend (reserved key)
    int window_width = 1280;
    int window_height = 800;
    int target_fps = 0;  // 0 = vsync; > 0 = cap via delay (vsync off)
    std::string theme = "dark";
    int msaa_samples = 0;  // 0 = off; 2/4/8 = MSAA

    // §2.5 seam: Barnes-Hut is a later wave; default_layout = "barnes_hut"
    // only selects the core ForceLayout's existing quadtree approximation.
    std::string default_layout = "fruchterman_reingold";
    double layout_theta = 0.0;

    int layout_steps_per_frame = 1;  // clamped to ≥ 1 on load
    // No-motion mode: the layout settles before it is shown and camera
    // moves jump instead of easing (spec v1.1 "Visual language").
    bool reduce_motion = false;

    // §4.1.4 semantic zoom + LOD caps (renderer seam — see below).
    double zoom_threshold_overview = 0.1;
    double zoom_threshold_labels = 2.0;
    double zoom_threshold_detail = 10.0;
    int max_visible_nodes = 50000;
    int max_visible_edges = 100000;

    // §4.1.2 edge rendering.
    double edge_width_base = 1.0;
    double edge_width_physarum_scale = 2.0;
    double edge_dash_length = 4.0;
    double edge_dash_gap = 2.0;

    // §4.1.1 node rendering (defaults = the seed GraphRenderer values).
    double node_radius_base = 4.0;
    double node_radius_degree_scale = 1.6;
    double node_border_width = 2.0;
    double node_border_width_selected = 4.0;

    std::string export_format = "msgpack";  // §5.1 EXPORT (core-side seam)
};

/// Locate the config file (mirrors the aprn CLI rule in src/main.cpp):
///   1. explicit --config path
///   2. ./apeiron.toml
///   3. ./config/apeiron.toml
///   4. none — defaults + APRN_VIZ_* env only
std::string find_config_path(const std::string& explicit_path) {
    if (!explicit_path.empty()) return explicit_path;
    if (std::filesystem::exists("apeiron.toml")) return "apeiron.toml";
    if (std::filesystem::exists("config/apeiron.toml"))
        return "config/apeiron.toml";
    return {};
}

/// Typed [viz] readers: fall back on absent OR wrongly-typed keys.
int conf_int(const confy::Config& cfg, const char* path, int fallback) {
    const auto v = cfg.get_optional(path);
    return v && v->is_number_integer() ? v->get<int>() : fallback;
}

double conf_double(const confy::Config& cfg, const char* path,
                  double fallback) {
    const auto v = cfg.get_optional(path);
    return v && v->is_number() ? v->get<double>() : fallback;
}

std::string conf_string(const confy::Config& cfg, const char* path,
                        std::string fallback) {
    const auto v = cfg.get_optional(path);
    return v && v->is_string() ? v->get<std::string>() : fallback;
}

/// The [viz] settings. `env_problem` receives the value check of the merged
/// configuration (file values were checked before): a non-empty message
/// names APRN_ overrides no key can use, and the viewer stops on it.
VizConfig load_viz_config(const std::string& config_path_arg, std::string* env_problem = nullptr) {
    confy::LoadOptions opts;
    // Defaults mirror the seed behavior (see VizConfig); they also enable
    // APRN_VIZ_* env overrides when no file exists (§7.2).
    opts.defaults = {
        {"viz",
         {{"backend", "imgui_sdl3"},
          {"window_width", 1280},
          {"window_height", 800},
          {"target_fps", 0},
          {"theme", "dark"},
          {"msaa_samples", 0},
          {"default_layout", "fruchterman_reingold"},
          {"layout_theta", 0.0},
          {"layout_steps_per_frame", 1},
          {"reduce_motion", false},
          {"zoom_threshold_overview", 0.1},
          {"zoom_threshold_labels", 2.0},
          {"zoom_threshold_detail", 10.0},
          {"max_visible_nodes", 50000},
          {"max_visible_edges", 100000},
          {"edge_width_base", 1.0},
          {"edge_width_physarum_scale", 2.0},
          {"edge_dash_length", 4.0},
          {"edge_dash_gap", 2.0},
          {"node_radius_base", 4.0},
          {"node_radius_degree_scale", 1.6},
          {"node_border_width", 2.0},
          {"node_border_width_selected", 4.0},
          {"export_format", "msgpack"}}},
    };
    opts.prefix = "APRN";
    opts.load_dotenv_file = false;

    const std::string path = find_config_path(config_path_arg);
    if (!path.empty()) {
        if (std::filesystem::exists(path)) {
            opts.file_path = path;
        } else {
            std::fprintf(stderr,
                          "aprn-viz: config file '%s' not found; "
                          "using defaults\n",
                          path.c_str());
        }
    }

    confy::Config cfg = confy::Config::load(opts);
    apeiron::apply_registry_environment(cfg);  // every APRN_VIZ_ key, whatever the file holds
    if (env_problem) *env_problem = apeiron::check_config_environment(cfg.data());
    VizConfig v;
    v.backend = conf_string(cfg, "viz.backend", v.backend);
    v.window_width = conf_int(cfg, "viz.window_width", v.window_width);
    v.window_height = conf_int(cfg, "viz.window_height", v.window_height);
    v.target_fps = conf_int(cfg, "viz.target_fps", v.target_fps);
    v.theme = conf_string(cfg, "viz.theme", v.theme);
    v.msaa_samples = conf_int(cfg, "viz.msaa_samples", v.msaa_samples);
    v.default_layout = conf_string(cfg, "viz.default_layout", v.default_layout);
    v.layout_theta = conf_double(cfg, "viz.layout_theta", v.layout_theta);
    v.layout_steps_per_frame =
        conf_int(cfg, "viz.layout_steps_per_frame", v.layout_steps_per_frame);
    if (const auto rm = cfg.get_optional("viz.reduce_motion"); rm && rm->is_boolean()) {
        v.reduce_motion = rm->get<bool>();
    }
    v.zoom_threshold_overview =
        conf_double(cfg, "viz.zoom_threshold_overview", v.zoom_threshold_overview);
    v.zoom_threshold_labels =
        conf_double(cfg, "viz.zoom_threshold_labels", v.zoom_threshold_labels);
    v.zoom_threshold_detail =
        conf_double(cfg, "viz.zoom_threshold_detail", v.zoom_threshold_detail);
    v.max_visible_nodes =
        conf_int(cfg, "viz.max_visible_nodes", v.max_visible_nodes);
    v.max_visible_edges =
        conf_int(cfg, "viz.max_visible_edges", v.max_visible_edges);
    v.edge_width_base =
        conf_double(cfg, "viz.edge_width_base", v.edge_width_base);
    v.edge_width_physarum_scale = conf_double(
        cfg, "viz.edge_width_physarum_scale", v.edge_width_physarum_scale);
    v.edge_dash_length =
        conf_double(cfg, "viz.edge_dash_length", v.edge_dash_length);
    v.edge_dash_gap = conf_double(cfg, "viz.edge_dash_gap", v.edge_dash_gap);
    v.node_radius_base =
        conf_double(cfg, "viz.node_radius_base", v.node_radius_base);
    v.node_radius_degree_scale = conf_double(
        cfg, "viz.node_radius_degree_scale", v.node_radius_degree_scale);
    v.node_border_width =
        conf_double(cfg, "viz.node_border_width", v.node_border_width);
    v.node_border_width_selected = conf_double(
        cfg, "viz.node_border_width_selected", v.node_border_width_selected);
    v.export_format = conf_string(cfg, "viz.export_format", v.export_format);

    // Sanitize: degenerate values would stall the loop or the window.
    if (v.window_width < 1) v.window_width = 1280;
    if (v.window_height < 1) v.window_height = 800;
    if (v.target_fps < 0) v.target_fps = 0;
    if (v.msaa_samples < 0) v.msaa_samples = 0;
    if (v.layout_steps_per_frame < 1) v.layout_steps_per_frame = 1;
    return v;
}

// ---- snapshot + demo graph --------------------------------------------------

/// Deterministic demo snapshot (spec §8c: "renders the demo graph
/// (30 nodes)" colored by community with typed edges.
GraphSnapshot make_demo_snapshot() {
    GraphSnapshot snap;
    snap.arena_path = "<demo>";
    snap.embed_dim = 128;
    constexpr uint32_t kPerCommunity = 10;
    constexpr uint32_t kCommunities = 3;
    constexpr float kAngleStep = 2.0f * 3.14159265f / kCommunities;

    for (uint32_t c = 0; c < kCommunities; ++c) {
        const float cx = std::cos(kAngleStep * static_cast<float>(c)) * 160.0f;
        const float cy = std::sin(kAngleStep * static_cast<float>(c)) * 160.0f;
        for (uint32_t i = 0; i < kPerCommunity; ++i) {
            const float t = static_cast<float>(i) / static_cast<float>(kPerCommunity);
            GraphSnapshot::Node node{};
            node.id = c * kPerCommunity + i;
            node.community = c;
            node.degree = 2;
            node.label = "node " + std::to_string(node.id);
            node.pos_x = cx + std::cos(t * 6.28318f) * (30.0f + 25.0f * t);
            node.pos_y = cy + std::sin(t * 6.28318f) * (30.0f + 25.0f * t);
            snap.nodes.push_back(node);
        }
    }

    auto node = [&snap](uint32_t id) -> GraphSnapshot::Node& {
        return snap.nodes[id];
    };
    (void)node;

    auto ring = [&snap, &node](uint32_t c) {
        const uint32_t base = c * kPerCommunity;
        for (uint32_t i = 0; i < kPerCommunity; ++i) {
            const uint32_t a = base + i;
            const uint32_t b = base + (i + 1) % kPerCommunity;
            snap.edges.push_back(
                {a, b, 1.0f, 0.0f, 1.0f,
                 static_cast<uint8_t>(apeiron::core::EdgeType::Original)});
            node(a).degree += 1;
            node(b).degree += 1;
        }
    };
    ring(0);
    ring(1);
    ring(2);

    // Inter-community HNSW chain + a couple of Physarum / hallucinated
    // edges so every §4.1.2 style shows on the demo canvas.
    for (uint32_t c = 0; c + 1 < kCommunities; ++c) {
        snap.edges.push_back(
            {c * kPerCommunity + 1, (c + 1) * kPerCommunity + 4, 0.8f,
             0.0f, 1.2f, static_cast<uint8_t>(apeiron::core::EdgeType::HNSW)});
    }
    snap.edges.push_back(
        {0, kPerCommunity, 0.5f, 2.5f, 1.0f,
         static_cast<uint8_t>(apeiron::core::EdgeType::Physarum)});
    snap.edges.push_back(
        {2 * kPerCommunity, 1, 0.5f, 0.0f, 1.0f,
         static_cast<uint8_t>(apeiron::core::EdgeType::Hallucinated)});
    return snap;
}

bool has_positions(const GraphSnapshot& snap) {
    for (const auto& n : snap.nodes) {
        if (n.pos_x != 0.0f || n.pos_y != 0.0f) return true;
    }
    return false;
}

std::expected<GraphSnapshot, std::string> load_snapshot(
    const std::string& path) {
    const bool json = path.size() > 5 &&
                     path.compare(path.size() - 5, 5, ".json") == 0;
    if (json) {
        auto snap = GraphSnapshot::read_json(path);
        if (!snap) return std::unexpected(snap.error());
        return *snap;
    }
    auto snap = GraphSnapshot::read_msgpack(path);
    if (!snap) return std::unexpected(snap.error());
    return *snap;
}

// ---- phase-10 export (item 4) ------------------------------------------------

/// A filesystem-safe export basename from the snapshot's arena path —
/// alphanumerics and _ - . pass, every other byte collapses to a
/// single '_', and no leading dot (a hidden file) or leading/trailing
/// '_'/'.' survives. The demo snapshot's "<demo>" comes out "demo";
/// an empty arena path also stays "demo" — every export needs a name.
std::string export_basename(const GraphSnapshot& snap) {
    std::string out;
    for (const char ch : snap.arena_path) {
        const bool keep = (ch >= 'a' && ch <= 'z') ||
                          (ch >= 'A' && ch <= 'Z') ||
                          (ch >= '0' && ch <= '9') || ch == '_' ||
                          ch == '-' || ch == '.';
        if (keep) {
            out.push_back(ch);
        } else if (!out.empty() && out.back() != '_') {
            out.push_back('_');
        }
    }
    while (!out.empty() && (out.front() == '.' || out.front() == '_')) {
        out.erase(out.begin());
    }
    while (!out.empty() && (out.back() == '_' || out.back() == '.')) {
        out.pop_back();
    }
    return out.empty() ? "demo" : out;
}

// ---- progressive layout (§3.2: ≤2 ms per frame) -----------------------------

/// §3.2 progressive layout state. The Graph is owned here because
/// ForceLayout keeps a pointer into it across step() calls.
struct LayoutRunner {
    apeiron::core::Graph graph;
    apeiron::ui::ForceLayout layout;
    bool active = false;  // stepping this frame?
    bool ran = false;     // did the layout ever run? (overlay state)
    double last_ms = 0.0;  // ms spent stepping last frame
    double total_ms = 0.0;  // ms spent stepping overall
    uint32_t iteration = 0;
    uint32_t max_iterations = 0;
    float min_temp = 0.0f;
};

/// Copy the live layout positions into the snapshot (node i ↔ node i), so
/// render() keeps consuming GraphSnapshot and the canvas animates.
void write_layout_positions(GraphSnapshot& snap,
                            const apeiron::ui::ForceLayout& layout) {
    const auto& pos = layout.positions();
    const uint32_t n = std::min<uint32_t>(
        static_cast<uint32_t>(snap.nodes.size()),
        static_cast<uint32_t>(pos.size()));
    for (uint32_t i = 0; i < n; ++i) {
        snap.nodes[i].pos_x = pos[i].x;
        snap.nodes[i].pos_y = pos[i].y;
    }
}

/// §8c: "computes layout if positions are absent" — seeds the layout
/// engine when the snapshot carries no positions; the actual iterations
/// then run progressively inside the frame loop.
void init_layout(GraphSnapshot& snap, LayoutRunner& lr,
                 const VizConfig& cfg) {
    if (has_positions(snap) || snap.nodes.size() < 2) return;

    lr.graph = apeiron::core::Graph(
        static_cast<uint32_t>(snap.nodes.size()));
    for (const auto& e : snap.edges) {
        if (e.source < snap.nodes.size() && e.target < snap.nodes.size()) {
            lr.graph.add_edge(e.source, e.target, e.weight, e.length,
                              static_cast<apeiron::core::EdgeType>(e.type));
        }
    }
    apeiron::ui::ForceLayoutParams params;
    params.width = 1024.0f;
    params.height = 768.0f;
    // §2.5 seam: Barnes-Hut lands in a later wave; selecting it here only
    // sets the core ForceLayout's existing theta parameter.
    if (cfg.default_layout == "barnes_hut") {
        params.barnes_hut_theta = cfg.layout_theta > 0.0 ? cfg.layout_theta : 0.8;
    }
    lr.layout.set_params(params);
    lr.layout.init(lr.graph);  // random seed positions, published below
    lr.active = true;
    lr.ran = true;
    lr.iteration = 0;
    lr.max_iterations = params.iterations;
    lr.min_temp = params.min_temp;
    write_layout_positions(snap, lr.layout);
}

/// One frame's layout budget: up to layout_steps_per_frame iterations
/// (one, in --check's single-frame mode), stopping mid-batch when the
/// 2 ms §3.2 budget runs out and marking convergence when the layout
/// temperature bottoms out.
void step_layout(GraphSnapshot& snap, LayoutRunner& lr,
                 const VizConfig& cfg, bool single_frame) {
    if (!lr.active) return;

    constexpr double kBudgetMs = 2.0;  // §3.2: layout step ≤ 2 ms per frame
    const auto t0 = std::chrono::steady_clock::now();
    const auto spent_ms = [&t0] {
        return std::chrono::duration<double, std::milli>(
                   std::chrono::steady_clock::now() - t0)
            .count();
    };

    // No-motion mode settles the layout in one go (no frame budget), so
    // nodes never drift on screen; --check keeps its single step.
    const bool settle = cfg.reduce_motion && !single_frame;
    const int wanted = single_frame ? 1
                     : settle      ? std::numeric_limits<int>::max()
                                   : cfg.layout_steps_per_frame;
    int steps = 0;
    while (steps < wanted) {
        // At least one step per frame while converging (§3.2); after
        // that, stop mid-batch when the budget is exhausted.
        if (!settle && steps > 0 && spent_ms() >= kBudgetMs) break;
        lr.layout.step();
        ++steps;
        lr.iteration = lr.layout.iteration();
        write_layout_positions(snap, lr.layout);
        const float temp = lr.layout.temperature();
        if (temp <= lr.min_temp || lr.iteration >= lr.max_iterations) {
            lr.active = false;  // converged: stop stepping
            break;
        }
    }
    lr.last_ms = spent_ms();
    lr.total_ms += lr.last_ms;
}

// ---- renderer options from config -------------------------------------------

/// GraphRenderer options from the [viz] keys (§7.1) — direct field
/// assignments (the 8c renderer owns all the fields). Negative caps
/// clamp to 0 = unlimited.
apeiron::viz::GraphRenderer::Options build_renderer_options(
    const VizConfig& cfg) {
    apeiron::viz::GraphRenderer::Options opts;
    opts.base_radius = static_cast<float>(cfg.node_radius_base);
    opts.radius_scale = static_cast<float>(cfg.node_radius_degree_scale);
    opts.border_width = static_cast<float>(cfg.node_border_width);
    opts.selected_border =
        static_cast<float>(cfg.node_border_width_selected);
    // §4.1.4 ladder edges: the three §7.1 zoom thresholds map onto
    // blobs_below / labels_above / rich_above (the interior dot band
    // stays at the spec's 0.5 default).
    opts.lod_blobs_below = static_cast<float>(cfg.zoom_threshold_overview);
    opts.lod_labels_above = static_cast<float>(cfg.zoom_threshold_labels);
    opts.lod_rich_above = static_cast<float>(cfg.zoom_threshold_detail);
    // §4.1.2 widths + §7.1 visibility caps.
    opts.edge_width_base = static_cast<float>(cfg.edge_width_base);
    opts.physarum_width_scale =
        static_cast<float>(cfg.edge_width_physarum_scale);
    opts.max_visible_nodes =
        static_cast<uint32_t>(std::max(0, cfg.max_visible_nodes));
    opts.max_visible_edges =
        static_cast<uint32_t>(std::max(0, cfg.max_visible_edges));
    opts.dash_length = static_cast<float>(cfg.edge_dash_length);
    opts.dash_gap = static_cast<float>(cfg.edge_dash_gap);
    return opts;
}

// ---- themes (§4.7) --------------------------------------------------------

/// Index of a theme name in the built-in cycle (unknown → dark).
int theme_index_of(std::string_view name) {
    for (int i = 0; i < apeiron::viz::kThemeCount; ++i) {
        if (name == apeiron::viz::kThemeNames[i]) return i;
    }
    return 0;
}

// ---- app state + per-frame UI regions (§3.2 step 2–5) ----------------------

// 8d pane geometry: the panels are ImGui windows floating over the
// full-window canvas (§3.2 step 4b–f), stacked out of each other's
// way — inspector right, lens left, command bar bottom.
constexpr float kInspectorWidth = 320.0f;  // §4.2 right pane
constexpr float kLensWidth = 280.0f;         // §4.1.5 left dock
constexpr float kCommandBarHeight = 180.0f;   // §4.6 bottom bar
constexpr float kPersistenceWidth = 340.0f;   // §4.3 diagram pane
constexpr float kPersistenceHeight = 420.0f;
constexpr float kMapperWidth = 320.0f;   // §4.5 skeleton pane (right column, below the inspector)
constexpr float kMapperHeight = 280.0f;
constexpr float kReplayHeight = 110.0f;     // §5.5 replay transport (left column, below the persistence pane)
constexpr float kDrilldownHeight = 300.0f; // phase-10 drill-down (left column, below the replay transport)
constexpr float kOverlayFadeSeconds = 5.0f;  // §4.4: "fades over 5 seconds" (mirrors the renderer's duration)
constexpr uint32_t kIpcPollBudgetMs = 2;  // §6.4: per-frame IPC drain budget (ms), the §3.2 pattern

struct AppState {
    GraphSnapshot snap;
    apeiron::viz::Camera2D camera;
    apeiron::viz::GraphRenderer renderer;
    LayoutRunner layout;
    uint32_t selected = apeiron::core::kInvalidNode;
    uint32_t hovered = apeiron::core::kInvalidNode;
    int theme_index = 0;
    bool fitted = false;
    bool single_frame = false;  // --check: render exactly one frame
    // 8d panel state (the app owns it; the panels.hpp sinks carry
    // every cross-panel effect).
    apeiron::viz::InspectorPanel inspector;
    /// Command ids of :inspect requests in flight, by the node they ask about.
    std::map<uint32_t, uint32_t> pending_inspect;
    apeiron::viz::CommandBarState command_bar;
    apeiron::viz::LensState lens_state;
    apeiron::viz::PersistencePanel persistence_panel;  // 9a (§4.3)
    apeiron::viz::MapperPanel mapper_panel;  // 9b (§4.5)
    // §4.4 Physarum flow overlay: the last PATHFIND solve's structured
    // result plus the clocks that drive its 5 s fade (the renderer owns
    // the fade curve; the app retires the state once it expires).
    std::optional<apeiron::viz::PhysarumOverlay> physarum_overlay;
    std::chrono::steady_clock::time_point overlay_start;
    bool overlay_active = false;
    // §4.1.5 right-click context menu (menu_node picked on canvas).
    uint32_t menu_node = apeiron::core::kInvalidNode;
    bool menu_open = false;
    float menu_pos_x = 0.0f;
    float menu_pos_y = 0.0f;
    // §4.1.5 node drag: the grabbed node while the left button holds
    // (the pin outlives the drag; see update_camera).
    uint32_t drag_node = apeiron::core::kInvalidNode;
    // §4.7 theme sidecar path (set once in main; cycle_theme writes it).
    std::string theme_state;
    // 9c (§6.4): live engine link. connect_path stays set even while the
    // client is down — the status line's "(offline)" state needs it; the
    // replay log is the phase-10 seam: every drained EventBatch
    // accumulates there for the time-lapse replay.
    std::string connect_path;
    std::optional<apeiron::ipc::IpcClient> ipc;
    uint32_t next_cmd_id = 1;  // CommandRequest ids, echoed by the engine
    apeiron::core::EventLog replay;
    // Phase 10, item 1 (§5.5): the replay seam — the frozen timeline
    // (rebuilt whenever the drained log grew), the app-owned transport
    // state, and the reconstruction pair: replay_base is the live
    // snapshot rewound to the window's start, captured ONCE on engage
    // (rewind_to_window_start), replay_working is base + the
    // applied event prefix. replay_showing gates the canvas and picking
    // to the reconstruction; app.snap itself is never mutated.
    apeiron::viz::ReplayPanel replay_panel;
    apeiron::viz::ReplayPanelState replay_state;
    std::optional<apeiron::viz::ReplayTimeline> replay_timeline;
    std::size_t replay_events_seen = 0;
    GraphSnapshot replay_base;
    GraphSnapshot replay_working;
    bool replay_showing = false;
    float replay_last_t = 0.0f;
    // Deliverable 1: the insertion map the re-apply loop folds beside
    // the reconstruction (one entry per link the applied event prefix
    // inserted — the CH score plus the event's own instant) and the
    // head's µs instant on the same engine clock, both handed to the
    // canvas render call so those links fade in at CH-score opacity.
    // Meaningful only while replay_showing holds: the render call gates
    // on that flag, and every engaged frame rebuilds both from scratch.
    apeiron::viz::ReplayInsertions replay_inserts;
    uint64_t replay_head_us = 0;
    // Item 2: the drill-down pane and the node it examines.
    apeiron::viz::DrilldownPanel drilldown_panel;
    uint32_t drilldown_node = apeiron::core::kInvalidNode;
    // Items 3+5: the multi-selection set, the in-progress lasso polygon
    // (screen space), the extracted subgraph window with its own
    // camera, and the CH proposal window.
    apeiron::viz::Selection selection;
    std::vector<apeiron::viz::Vec2> lasso_points;
    std::optional<GraphSnapshot> subgraph;
    apeiron::viz::Camera2D sub_camera;
    bool sub_fitted = false;
    std::vector<apeiron::viz::LinkProposal> ch_proposals;
    bool ch_open = false;
    // Item 4: the export window toggle (E).
    bool export_open = false;
};

/// §4.7 runtime selection: T cycles dark → light → solarized.
void cycle_theme(AppState& app, apeiron::viz::VizEngine& engine) {
    app.theme_index = (app.theme_index + 1) % apeiron::viz::kThemeCount;
    const apeiron::viz::Theme& t = apeiron::viz::theme_by_name(
        apeiron::viz::kThemeNames[static_cast<size_t>(app.theme_index)]);
    apeiron::viz::apply_theme(t);
    engine.set_clear_color(t.background.x, t.background.y, t.background.z,
                          t.background.w);
    // §4.7: persist the choice in the sidecar next to the config —
    // best-effort, a failed write never disturbs the live cycle.
    if (!app.theme_state.empty()) {
        (void)apeiron::viz::save_theme(
            app.theme_state,
            apeiron::viz::kThemeNames[static_cast<size_t>(
                app.theme_index)]);
    }
}

/// §4.1.5 "Re-layout" (the lens button and the L key): re-seed the
/// layout run from the snapshot and the layout's CURRENT params — the
/// lens sliders bind params() every frame and init() applies them —
/// restarting progressive stepping even when the snapshot carried
/// stored positions.
void relayout(AppState& app) {
    if (app.snap.nodes.size() < 2) return;

    app.layout.graph = apeiron::core::Graph(
        static_cast<uint32_t>(app.snap.nodes.size()));
    for (const auto& e : app.snap.edges) {
        if (e.source < app.snap.nodes.size() &&
            e.target < app.snap.nodes.size()) {
            app.layout.graph.add_edge(e.source, e.target, e.weight, e.length,
                                      static_cast<apeiron::core::EdgeType>(e.type));
        }
    }
    // §4.1.5: a user-requested relayout discards manual pins (pins
    // survive init(), so the drop has to be explicit).
    app.layout.layout.clear_pins();
    app.layout.layout.init(app.layout.graph);
    app.layout.active = true;
    app.layout.ran = true;
    app.layout.iteration = 0;
    const apeiron::ui::ForceLayoutParams params = app.layout.layout.params();
    app.layout.max_iterations = params.iterations;
    app.layout.min_temp = params.min_temp;
    write_layout_positions(app.snap, app.layout.layout);
}

/// The snapshot the canvas, picking and hover read this frame: the
/// replay reconstruction while the §5.5 transport is engaged (the live
/// snapshot is never mutated by replay), the live snapshot otherwise.
const GraphSnapshot& canvas_snapshot(const AppState& app) {
    return app.replay_showing ? app.replay_working : app.snap;
}

/// §3.2 step 3 + §4.1.5: camera input — wheel zooms on the cursor, drag
/// pans, click selects; hover picking tracks the mouse every frame and
/// uses the same renderer options as the canvas itself.
void update_camera(AppState& app, int pw, int ph) {
    ImGuiIO& io = ImGui::GetIO();
    const float mx = io.MousePos.x;
    const float my = io.MousePos.y;
    const float w = static_cast<float>(pw);
    const float h = static_cast<float>(ph);
    const apeiron::viz::Vec2 viewport{w, h};

    if (!io.WantCaptureMouse) {
        // Phase 10 item 3: Shift + left-drag is the lasso gesture — it
        // suppresses pan and click-select for its duration and collects
        // the polygon in screen space. Release with a real polygon
        // (≥3 points) classifies the enclosed nodes of the effective
        // snapshot (world space through the same camera transform
        // picking uses) and REPLACES the multi-selection; a Shift-click
        // without a polygon changes nothing.
        const bool lasso = ImGui::IsKeyDown(ImGuiKey_LeftShift) ||
                            ImGui::IsKeyDown(ImGuiKey_RightShift);
        // §4.1.5 node drag: press on a node grabs it (the §5.5 replay
        // reconstruction is read-only, so picking there never grabs);
        // while held, the cursor's world coords write BOTH the live
        // snapshot and the layout engine, and pin() holds the node
        // there across layout iterations. The pin outlives the release —
        // manual adjustments persist until an Unpin or a relayout.
        if (!lasso && io.MouseClicked[ImGuiMouseButton_Left]) {
            const uint32_t grabbed =
                apeiron::viz::GraphRenderer::pick_node(
                    canvas_snapshot(app), app.camera, 0.0f, 0.0f, w, h,
                    mx, my, app.renderer.options());
            app.drag_node =
                !app.replay_showing && grabbed != apeiron::core::kInvalidNode
                    ? grabbed
                    : apeiron::core::kInvalidNode;
        }
        const bool node_drag = app.drag_node != apeiron::core::kInvalidNode;
        if (node_drag && ImGui::IsMouseReleased(ImGuiMouseButton_Left)) {
            app.drag_node = apeiron::core::kInvalidNode;  // pin persists
        }
        if (node_drag && io.MouseDown[ImGuiMouseButton_Left]) {
            const apeiron::viz::Vec2 world =
                app.camera.screen_to_world(mx, my, viewport);
            if (app.drag_node < app.snap.nodes.size()) {
                app.snap.nodes[app.drag_node].pos_x = world.x;
                app.snap.nodes[app.drag_node].pos_y = world.y;
            }
            if (app.layout.ran) {
                std::vector<apeiron::ui::NodePos>& pos =
                    app.layout.layout.positions_mut();
                if (app.drag_node < pos.size()) {
                    pos[app.drag_node].x = world.x;
                    pos[app.drag_node].y = world.y;
                }
                app.layout.layout.pin(app.drag_node);
            }
        }
        if (io.MouseWheel != 0.0f) {
            const float factor =
                std::pow(1.0f + app.camera.zoom_speed, io.MouseWheel);
            app.camera.zoom_at(factor, mx, my, viewport);
        }
        if (lasso && io.MouseDown[ImGuiMouseButton_Left]) {
            app.lasso_points.push_back({mx, my});
        } else if (!lasso && !node_drag && io.MouseDown[ImGuiMouseButton_Left]) {
            app.camera.pan_by(io.MouseDelta.x, io.MouseDelta.y);
        }
        if (!lasso && io.MouseClicked[ImGuiMouseButton_Left]) {
            app.selected = apeiron::viz::GraphRenderer::pick_node(
                canvas_snapshot(app), app.camera, 0.0f, 0.0f, w, h, mx, my,
                app.renderer.options());
        }
        if (ImGui::IsMouseReleased(ImGuiMouseButton_Left)) {
            if (app.lasso_points.size() >= 3) {
                std::vector<apeiron::viz::Vec2> world;
                world.reserve(app.lasso_points.size());
                for (const apeiron::viz::Vec2& p : app.lasso_points) {
                    world.push_back(
                        app.camera.screen_to_world(p.x, p.y, viewport));
                }
                app.selection.replace(apeiron::viz::lasso_classify(
                    canvas_snapshot(app), world));
            }
            app.lasso_points.clear();
        }
        // §4.1.5: double-click flies to the clicked node's 2-hop
        // neighborhood (the fitted copy is the flight target).
        if (ImGui::IsMouseDoubleClicked(ImGuiMouseButton_Left)) {
            const uint32_t picked = apeiron::viz::GraphRenderer::pick_node(
                canvas_snapshot(app), app.camera, 0.0f, 0.0f, w, h, mx, my,
                app.renderer.options());
            if (picked != apeiron::core::kInvalidNode) {
                const std::vector<uint32_t> hood =
                    apeiron::viz::neighborhood_2hop(canvas_snapshot(app),
                                                    picked);
                const apeiron::viz::Camera2D fitted =
                    app.camera.fit_nodes(canvas_snapshot(app), hood, w, h);
                app.camera.animate_to(fitted.center_x, fitted.center_y,
                                     fitted.zoom);
            }
        }
        // §4.1.5: right-click opens the node context menu (empty canvas
        // closes it); draw_node_context_menu() renders it.
        if (ImGui::IsMouseReleased(ImGuiMouseButton_Right)) {
            const uint32_t picked = apeiron::viz::GraphRenderer::pick_node(
                canvas_snapshot(app), app.camera, 0.0f, 0.0f, w, h, mx, my,
                app.renderer.options());
            app.menu_node = picked;
            app.menu_open = picked != apeiron::core::kInvalidNode;
            app.menu_pos_x = mx;
            app.menu_pos_y = my;
        }
    }
    app.hovered = apeiron::viz::GraphRenderer::pick_node(
        canvas_snapshot(app), app.camera, 0.0f, 0.0f, w, h, mx, my,
        app.renderer.options());
    app.camera.step_animation();
}

/// §3.2 step 4a: the graph canvas on the background draw list (overlay
/// windows render on top of it). The §5.4 feature highlight rides
/// along with documented precedence — persistence > mapper: both panels
/// fill the same overlay style, and a persistence pick outranks the
/// mapper's while both are set — and the §4.4 Physarum overlay adds
/// its transient flow layers while the 5 s fade lasts. Empty picks or an
/// expired fade → nullptr / null data → zero overlay work.
void draw_graph_canvas(AppState& app, int pw, int ph) {
    // §5.4 highlight precedence (phase 10 extends it): persistence >
    // drill-down > selection > mapper. All four fill the same overlay
    // style through the renderer; the drill-down's picked edge outranks
    // the bare selection, and the selection outranks the mapper while
    // set — a persistence pick still wins over everything.
    const apeiron::viz::FeatureHighlight& persistence_hl =
        app.persistence_panel.current_highlight();
    const apeiron::viz::FeatureHighlight& drilldown_hl =
        app.drilldown_panel.current_highlight();
    const apeiron::viz::FeatureHighlight selection_hl =
        app.selection.as_highlight();
    const apeiron::viz::FeatureHighlight* hl =
        !persistence_hl.empty()
            ? &persistence_hl
            : !drilldown_hl.empty()
                  ? &drilldown_hl
                  : !selection_hl.empty()
                        ? &selection_hl
                        : &app.mapper_panel.current_highlight();

    // §4.4: report the clocks, let the renderer fade; once the fade is
    // spent, retire the overlay state so later frames pay nothing.
    apeiron::viz::PhysarumFrame pf{};
    if (app.overlay_active && app.physarum_overlay &&
        !app.physarum_overlay->empty()) {
        const float age_s =
            std::chrono::duration<float>(std::chrono::steady_clock::now() -
                                         app.overlay_start)
                .count();
        if (apeiron::viz::GraphRenderer::overlay_alpha(
                age_s, kOverlayFadeSeconds) <= 0.0f) {
            app.overlay_active = false;
        } else {
            pf.data = &*app.physarum_overlay;
            pf.age_s = age_s;
            pf.dt_s = ImGui::GetIO().DeltaTime;
        }
    }

    // Phase 10 item 3: the in-progress lasso polygon (screen space) as
    // a closed amber polyline on the canvas.
    if (app.lasso_points.size() >= 2) {
        ImDrawList* dl = ImGui::GetBackgroundDrawList();
        std::vector<ImVec2> pts;
        pts.reserve(app.lasso_points.size());
        for (const apeiron::viz::Vec2& p : app.lasso_points) {
            pts.push_back(ImVec2(p.x, p.y));
        }
        dl->AddPolyline(pts.data(), static_cast<int>(pts.size()),
                       IM_COL32(255, 209, 102, 200), ImDrawFlags_Closed,
                       2.0f);
    }

    // Phase 10, deliverable 1: while the §5.5 time-lapse runs and the
    // applied prefix inserted links, the (map, head-instant) pair is
    // exactly what insert_opacity() needs — those links fade in at
    // CH-score opacity. Every other frame — the live view, or a
    // replay prefix with no insertions — hands the null map and
    // draws exactly as before.
    const apeiron::viz::ReplayInsertions* const replay_inserts_arg =
        app.replay_showing && !app.replay_inserts.empty()
            ? &app.replay_inserts
            : nullptr;
    app.renderer.render(ImGui::GetBackgroundDrawList(),
                      canvas_snapshot(app),
                       app.camera, 0.0f, 0.0f, static_cast<float>(pw),
                       static_cast<float>(ph), app.selected, app.hovered, hl, pf,
                       replay_inserts_arg, app.replay_head_us);
}

/// The sequencer that describes the current view: the engine link's once
/// it has installed a frame, else a file view of the loaded snapshot.
apeiron::ipc::LiveSequencer origin_sequencer(const AppState& app) {
    if (app.ipc && app.ipc->sequencer().state() != apeiron::ipc::LiveState::Empty) {
        return app.ipc->sequencer();
    }
    apeiron::ipc::LiveSequencer file;
    file.open_file(app.snap);
    return file;
}

/// Status overlay: live layout/theme/pacing state (8c item 5). It sits
/// top-center — clear of the 8d docks (lens left, inspector right).
void draw_status_overlay(const AppState& app, const VizConfig& cfg,
                         int pw) {
    const float cx = kLensWidth +
                    (static_cast<float>(pw) - kLensWidth -
                     kInspectorWidth) * 0.5f;
    ImGui::SetNextWindowPos(ImVec2(cx, 10.0f), ImGuiCond_FirstUseEver);
    ImGui::SetNextWindowBgAlpha(0.85f);
    if (ImGui::Begin("Apeiron-Viz", nullptr,
                    ImGuiWindowFlags_NoCollapse | ImGuiWindowFlags_AlwaysAutoResize)) {
        ImGui::TextUnformatted(app.snap.arena_path.c_str());
        ImGui::Text("%zu nodes, %zu edges",
                    app.snap.nodes.size(), app.snap.edges.size());

        // Spec v1.1 UX-03: the origin of the view stays visible — file,
        // live through a sequence, resynchronizing, or the last live frame.
        if (!app.connect_path.empty()) {
            ImGui::Text("IPC: %s (%s)", app.connect_path.c_str(),
                        app.ipc && app.ipc->is_connected() ? "connected"
                                                            : "not connected");
        }
        ImGui::TextUnformatted(origin_sequencer(app).origin_label().c_str());

        if (app.layout.active) {
            ImGui::Text("layout: converging — iter %u/%u (%.2f ms)",
                        app.layout.iteration, app.layout.max_iterations,
                        app.layout.last_ms);
        } else if (app.layout.ran) {
            ImGui::Text("layout: done (%.2f ms total)", app.layout.total_ms);
        } else {
            ImGui::TextUnformatted("layout: snapshot positions");
        }

        ImGui::Text("theme: %s (T cycles)",
                    apeiron::viz::kThemeNames[static_cast<size_t>(
                        app.theme_index)]);
        if (cfg.target_fps > 0) {
            ImGui::Text("frame pacing: %d fps cap (vsync off)",
                        cfg.target_fps);
        } else {
            ImGui::TextUnformatted("frame pacing: vsync");
        }

        ImGui::Text("zoom %.2fx  —  drag pans, wheel zooms, click selects",
                    app.camera.zoom);
        if (app.selected != apeiron::core::kInvalidNode) {
            const std::size_t idx =
                apeiron::viz::InspectorPanel::node_index_of(app.snap,
                                                            app.selected);
            if (idx < app.snap.nodes.size()) {
                const auto& n = app.snap.nodes[idx];
                ImGui::Text("selected node %u (community %u): %s",
                             n.id, n.community, n.label.c_str());
            }
        }
        // Phase 10: live multi-selection / replay / export state.
        if (!app.selection.empty()) {
            ImGui::Text("selection: %zu nodes (Shift+drag lassos)",
                        app.selection.size());
        }
        if (app.replay_showing) {
            ImGui::Text("replay: viewing history (%zu inserted links, "
                        "opacity = CH score)",
                        app.replay_inserts.size());
        }
        ImGui::TextUnformatted("E export, F10 screenshot  —  ESC quits");
    }
    ImGui::End();
}

/// §4.1.5 right-click context menu. "Run Physarum from here" and
/// "Copy CQL query" need a destination — the current selection — so
/// they disable without one; "Copy CQL query" puts the same PATHFIND
/// statement on the clipboard for editing in the command bar.
void draw_node_context_menu(AppState& app,
                            const apeiron::viz::CqlSink& cql_sink,
                            float vw, float vh) {
    if (!app.menu_open) return;

    // A click landing on the canvas (not on any ImGui window) closes
    // the menu; a click on a menu item closes it below.
    ImGuiIO& io = ImGui::GetIO();
    if (ImGui::IsMouseClicked(ImGuiMouseButton_Left) &&
        !io.WantCaptureMouse) {
        app.menu_open = false;
        return;
    }

    ImGui::SetNextWindowPos(ImVec2(app.menu_pos_x, app.menu_pos_y),
                           ImGuiCond_Appearing);
    ImGui::SetNextWindowBgAlpha(0.95f);
    if (ImGui::Begin("##node-context", &app.menu_open,
                    ImGuiWindowFlags_NoTitleBar | ImGuiWindowFlags_NoResize |
                        ImGuiWindowFlags_NoMove |
                        ImGuiWindowFlags_AlwaysAutoResize |
                        ImGuiWindowFlags_NoSavedSettings)) {
        const std::size_t idx =
            apeiron::viz::InspectorPanel::node_index_of(app.snap,
                                                         app.menu_node);
        if (idx < app.snap.nodes.size()) {
            ImGui::Text("Node %u — %s", app.menu_node,
                        app.snap.nodes[idx].label.c_str());
        } else {
            ImGui::Text("Node %u", app.menu_node);
        }

        if (ImGui::MenuItem("Show neighborhood")) {
            const std::vector<uint32_t> hood =
                apeiron::viz::neighborhood_2hop(app.snap, app.menu_node);
            const apeiron::viz::Camera2D fitted =
                app.camera.fit_nodes(app.snap, hood, vw, vh);
            app.camera.animate_to(fitted.center_x, fitted.center_y,
                                 fitted.zoom);
            app.menu_open = false;
        }
        // §4.1.5: dragging pins a node (the layout holds it in place);
        // Unpin releases it back to the layout's mercy. Offered greyed
        // out while the node carries no pin.
        const bool is_pinned =
            app.layout.layout.pinned().count(app.menu_node) > 0;
        if (ImGui::MenuItem("Unpin node", nullptr, false, is_pinned)) {
            app.layout.layout.unpin(app.menu_node);
            app.menu_open = false;
        }
        const bool have_pair = app.selected != apeiron::core::kInvalidNode &&
                              app.selected != app.menu_node;
        const std::string pathfind_cql =
            "PATHFIND " + std::to_string(app.menu_node) + " TO " +
            std::to_string(app.selected);
        if (ImGui::MenuItem("Run Physarum from here", nullptr, false,
                            have_pair)) {
            cql_sink(pathfind_cql);
            app.menu_open = false;
        }
        if (ImGui::MenuItem("Check consistency")) {
            cql_sink("CONSISTENCY threshold=1.0");
            app.menu_open = false;
        }
        if (ImGui::MenuItem("Copy CQL query", nullptr, false, have_pair)) {
            ImGui::SetClipboardText(pathfind_cql.c_str());
            app.menu_open = false;
        }

        // Phase 10 items 2/3/5: drill into this node's coboundary, open
        // its 2-hop subgraph in its own window, or run Cannistraci-Hebb
        // over the lasso selection's induced subgraph.
        ImGui::Separator();
        if (ImGui::MenuItem("Drill down consistency")) {
            app.drilldown_node = app.menu_node;
            app.menu_open = false;
        }
        if (ImGui::MenuItem("Extract subgraph (2-hop)")) {
            app.subgraph = apeiron::viz::extract_k_hop(app.snap,
                                                       app.menu_node, 2);
            app.sub_fitted = false;
            app.menu_open = false;
        }
        if (ImGui::MenuItem("Run CH on selection", nullptr, false,
                            !app.selection.empty())) {
            app.ch_proposals = apeiron::viz::predict_links(
                apeiron::viz::extract_induced(app.snap, app.selection));
            app.ch_open = true;
            app.menu_open = false;
        }
    }
    ImGui::End();
}

/// Per-frame hook (viz spec §3.2): layout stepping, camera, canvas, panels.
bool frame(AppState& app, apeiron::viz::VizEngine& engine,
          const VizConfig& cfg) {
    int pw = 0;
    int ph = 0;
    engine.drawable_size(pw, ph);
    if (pw <= 0 || ph <= 0) return true;
    const float fw = static_cast<float>(pw);
    const float fh = static_cast<float>(ph);

    // §3.2 step 1 + §6.4 step 3: drain engine frames within the ≤2 ms
    // budget and apply them to the in-memory snapshot BEFORE any UI region
    // reads it — an edge the engine broadcast this instant is on the
    // canvas this same frame. CommandResults land in the command bar as
    // text: a synthesized QueryResult through the same append path the
    // local runs use (IPC results are text-only — the 9c pin).
    // §6.4 step 4 + auto-reconnect: the drain runs whenever a client
    // exists — while the link is down poll() itself retries
    // connect()+send_heartbeat() on its fixed 2 s cadence, so a
    // restarted engine is picked up without user action and this block
    // starts draining again the moment it is.
    if (app.ipc) {
        app.ipc->poll(kIpcPollBudgetMs, app.snap, app.replay,
                      [&app](const apeiron::ipc::CommandResult& result) {
                          // An inspection reply also fills the inspector.
                          if (const auto it = app.pending_inspect.find(result.id);
                              it != app.pending_inspect.end()) {
                              app.inspector.set_branch_inspection(
                                  it->second,
                                  apeiron::viz::InspectorPanel::inspection_lines(result.message));
                              app.pending_inspect.erase(it);
                          }
                          apeiron::query::QueryResult qr;
                          qr.success = result.ok;
                          qr.message = result.message;
                          apeiron::viz::append_result_lines(app.command_bar, qr);
                      });
    }

    // Phase 10 item 1 (§5.5): rebuild the frozen timeline whenever the
    // drained log grew, then reconstruct the replay view while the
    // transport is engaged — playing, or the scrub head moved since
    // last frame. Engagement captures the base image ONCE (the live
    // state at that instant); every engaged frame re-applies the sorted
    // event prefix over a copy of it. A degenerate timeline (nothing
    // recorded, or one shared instant) never engages — there is no
    // movie to watch. When the movie runs to its end the canvas hands
    // back to the live snapshot (replay_showing -> false).
    if (!app.replay_timeline ||
        app.replay.events().size() != app.replay_events_seen) {
        app.replay_timeline.emplace(app.replay);
        app.replay_events_seen = app.replay.events().size();
    }
    const bool replay_engaged =
        !app.replay_timeline->degenerate() &&
        (app.replay_state.playing ||
         app.replay_state.t_normalized != app.replay_last_t);
    if (replay_engaged && !app.replay_showing) {
        // The live state is the END of the window; rewind it to the
        // window's start so scrubbing back shows earlier states, and mark
        // the steps whose old values the events do not carry.
        auto rewound = apeiron::viz::rewind_to_window_start(
            app.snap, app.replay_timeline->events());
        app.replay_base = std::move(rewound.start);
        app.replay_state.inferred_steps = rewound.inferred;
        app.replay_showing = true;
    }
    if (app.replay_showing && replay_engaged) {
        app.replay_working = app.replay_base;
        // Deliverable 1: the insertion map is rebuilt from the same
        // prefix — record_replay_insertion mirrors the apply's edge
        // rules — and the head's own instant, hoisted once, drives
        // both the prefix cut and the fade-ins.
        app.replay_inserts.clear();
        app.replay_head_us = app.replay_timeline->time_at(
            app.replay_state.t_normalized);
        const std::span<const apeiron::core::GraphEvent> events =
            app.replay_timeline->events();
        const std::size_t upto =
            app.replay_timeline->index_at(app.replay_head_us);
        for (std::size_t i = 0; i < upto; ++i) {
            apeiron::viz::apply_graph_event(app.replay_working, events[i]);
            apeiron::viz::record_replay_insertion(app.replay_inserts,
                                                  events[i]);
        }
    }
    if (app.replay_showing && !app.replay_state.playing &&
        app.replay_state.t_normalized >= 1.0f) {
        app.replay_showing = false;  // ran to its end: back to the live view
    }
    app.replay_last_t = app.replay_state.t_normalized;

    // §3.2 step 2: layout stepping (progressive, ≤2 ms budget).
    step_layout(app.snap, app.layout, cfg, app.single_frame);

    // Fit the camera once the drawable size is known (positions may still
    // be settling; the layout canvas box keeps them inside frame).
    if (!app.fitted) {
        float min_x = 1e30f, min_y = 1e30f, max_x = -1e30f, max_y = -1e30f;
        for (const auto& n : app.snap.nodes) {
            min_x = std::min(min_x, n.pos_x);
            min_y = std::min(min_y, n.pos_y);
            max_x = std::max(max_x, n.pos_x);
            max_y = std::max(max_y, n.pos_y);
        }
        app.camera.fit_to_bounds(min_x, min_y, max_x, max_y,
                                apeiron::viz::Vec2{
                                    static_cast<float>(pw),
                                    static_cast<float>(ph)});
        app.fitted = true;
    }

    // §4.7: T cycles the theme at runtime.
    ImGuiIO& io = ImGui::GetIO();
    if (!io.WantCaptureKeyboard && ImGui::IsKeyPressed(ImGuiKey_T, false)) {
        cycle_theme(app, engine);
    }
    // §4.1.5: L re-runs the layout; F fits all nodes in view (a hard
    // cut, like the startup fit — the double-click fit is the animated
    // one).
    if (!io.WantCaptureKeyboard && ImGui::IsKeyPressed(ImGuiKey_L, false)) {
        relayout(app);
    }
    // UX-03 "Paused for inspection": P pins a live view (later changes
    // are buffered unapplied) and, pressed again, catches up.
    if (!io.WantCaptureKeyboard && ImGui::IsKeyPressed(ImGuiKey_P, false) && app.ipc) {
        if (app.ipc->sequencer().pinned()) {
            (void)app.ipc->resume(app.snap, app.replay, {});
        } else if (!app.ipc->pause()) {
            app.command_bar.output_lines.push_back("pause: only a live, caught-up view can be pinned");
        }
    }
    if (!io.WantCaptureKeyboard && ImGui::IsKeyPressed(ImGuiKey_F, false)) {
        std::vector<uint32_t> ids;
        ids.reserve(app.snap.nodes.size());
        for (std::size_t i = 0; i < app.snap.nodes.size(); ++i) {
            ids.push_back(static_cast<uint32_t>(i));
        }
        app.camera = app.camera.fit_nodes(app.snap, ids, fw, fh);
    }
    // Phase 10 item 4: E toggles the export window; F10 captures the
    // completed frame to PNG (the engine flushes the capture after
    // ImGui's draw data is submitted, so the file holds what the user
    // saw — canvas plus every floating window).
    if (!io.WantCaptureKeyboard && ImGui::IsKeyPressed(ImGuiKey_E, false)) {
        app.export_open = !app.export_open;
    }
    if (!io.WantCaptureKeyboard &&
        ImGui::IsKeyPressed(ImGuiKey_F10, false)) {
        const std::string shot = export_basename(app.snap) + ".png";
        engine.request_screenshot(shot);
        app.command_bar.output_lines.push_back("screenshot → " + shot);
        app.command_bar.scroll_to_bottom = true;
    }

    // §3.2 step 3: camera input.
    update_camera(app, pw, ph);

    // §4.3 persistence panel (9a; left, beside the lens dock): on-demand
    // PH compute from the snapshot; a clicked point/bar fills the §5.4
    // feature highlight. Drawn BEFORE the canvas so the highlight this
    // click produces lands on the canvas the same frame (the canvas
    // itself rides the background draw list, so the window still floats
    // above it visually).
    app.persistence_panel.render(app.snap, kLensWidth + 10.0f, 10.0f,
                                kPersistenceWidth, kPersistenceHeight);

    // §5.5 replay transport (phase 10 item 1; left column, below the
    // persistence pane). render() advances the play head itself; the
    // reconstruction block above the layout step reads the head each
    // frame. An empty log draws the pane's honest "no events" state —
    // always rendered.
    app.replay_state.history_note =
        origin_sequencer(app).history_label(app.replay_timeline->event_count());
    app.replay_panel.render(*app.replay_timeline, app.replay_state,
                            kLensWidth + 10.0f,
                            10.0f + kPersistenceHeight + 10.0f,
                            kPersistenceWidth, kReplayHeight, io.DeltaTime);

    // Phase 10 item 2: the consistency drill-down (left column, below
    // the replay transport). A row pick fills the canvas highlight
    // (the precedence chain in draw_graph_canvas) and hands the far
    // endpoint back through the go-to hook — the camera flight is
    // wired here; the pane never touches the camera.
    {
        uint32_t drill_go_to = apeiron::core::kInvalidNode;
        app.drilldown_panel.render(
            app.snap, app.drilldown_node, kLensWidth + 10.0f,
            10.0f + kPersistenceHeight + 10.0f + kReplayHeight + 10.0f,
            kPersistenceWidth, kDrilldownHeight, &drill_go_to);
        if (drill_go_to != apeiron::core::kInvalidNode) {
            const apeiron::viz::Camera2D fitted = app.camera.fit_nodes(
                app.snap, {drill_go_to}, fw, fh);
            app.camera.animate_to(fitted.center_x, fitted.center_y,
                                 fitted.zoom);
        }
    }

    // §4.5 Mapper skeleton panel (9b; right column, below the inspector):
    // the snapshot's Reeb graph as draggable boxes; a box/edge click
    // fills the §5.4 highlight (shown while the persistence panel has
    // no pick of its own — the precedence draw_graph_canvas applies).
    // Same-frame ordering as the persistence panel above.
    app.mapper_panel.render(app.snap, fw - kMapperWidth,
                            fh - kCommandBarHeight - kMapperHeight,
                            kMapperWidth, kMapperHeight);

    // §3.2 step 4a: the graph canvas on the background draw list; the
    // panels above/below are ImGui windows floating over it (4b
    // inspector, 4c lens, 4f command bar, §4.3 persistence, §4.5 mapper).
    draw_graph_canvas(app, pw, ph);

    // 8d/9b sinks (the panels.hpp contract): while offline, CQL runs
    // against the loaded snapshot through the real executor, the text
    // lands in the command bar, and a PATHFIND solve additionally arms
    // the §4.4 flow overlay on the canvas; selection changes highlight
    // on the canvas. 9c: while the engine is connected the statement
    // belongs to IT — it goes over IPC as a CommandRequest and the
    // text-only result arrives through the per-frame drain.
    const apeiron::viz::CqlSink cql_sink = [&app](std::string_view cql) {
        // §6.4: route to the engine instead of the local snapshot.
        // PINNED (9c): connected results are text-only — the §4.4
        // overlay never arms on this path, so a connected PATHFIND
        // draws nothing.
        if (app.ipc && app.ipc->is_connected() &&
            !app.ipc->sequencer().edits_allowed()) {
            // UX-03: no command while the view is resynchronizing; nothing
            // is queued or resubmitted later.
            apeiron::query::QueryResult held;
            held.success = false;
            held.message = app.ipc->sequencer().pinned()
                                ? "view is pinned; press P to catch up, then send"
                                : "view is resynchronizing; command not sent";
            apeiron::viz::append_result_lines(app.command_bar, held);
            return;
        }
        if (app.ipc && app.ipc->is_connected()) {
            const uint32_t id = app.next_cmd_id++;
            if (apeiron::viz::InspectorPanel::is_inspect_command(cql))
                app.pending_inspect[id] = app.selected;
            if (app.ipc->send_command(id, std::string(cql))) {
                app.command_bar.output_lines.push_back(
                    "→ engine (id " + std::to_string(id) + ")");
                app.command_bar.scroll_to_bottom = true;
            } else {
                // The link died mid-send: say so instead of silently
                // running a stale local copy.
                apeiron::query::QueryResult lost;
                lost.success = false;
                lost.message = "engine connection lost; command not sent";
                apeiron::viz::append_result_lines(app.command_bar, lost);
            }
            return;
        }

        // A snapshot has no branches: the inspection is the engine's.
        if (apeiron::viz::InspectorPanel::is_inspect_command(cql)) {
            apeiron::query::QueryResult no;
            no.success = false;
            no.message = "branch inspection needs a live engine (aprn tui with [ipc] enabled)";
            apeiron::viz::append_result_lines(app.command_bar, no);
            return;
        }
        apeiron::viz::SnapshotRun run =
            apeiron::viz::run_snapshot_query_full(app.snap, cql);
        apeiron::viz::append_result_lines(app.command_bar, run.qr);
        if (run.overlay) {
            // A real solve completed: start (or restart) the 5 s fade.
            app.physarum_overlay = std::move(*run.overlay);
            app.overlay_start = std::chrono::steady_clock::now();
            app.overlay_active = true;
        }
    };
    const apeiron::viz::SelectionSink selection_sink =
        [&app](uint32_t node_id) {
            // core::kInvalidNode clears; an integer from a result
            // line that is no real node id is ignored, never selected.
            if (node_id == apeiron::core::kInvalidNode ||
                apeiron::viz::InspectorPanel::node_index_of(app.snap,
                                                             node_id) <
                    app.snap.nodes.size()) {
                app.selected = node_id;
            }
        };

    // §4.1.5 lens dock (left): the sliders bind the live layout params
    // (init() applies them — "Re-layout" here or the L key above).
    apeiron::ui::ForceLayoutParams lens_params = app.layout.layout.params();
    const bool relayout_requested = apeiron::viz::draw_lens_controls(
        app.lens_state, lens_params, 0.0f, 0.0f, kLensWidth,
        fh - kCommandBarHeight);
    app.layout.layout.set_params(lens_params);
    if (relayout_requested) relayout(app);

    // §4.2 inspector (right pane, upper) — consumes the canvas selection;
    // the §4.5 mapper pane takes the rest of the right column below it.
    app.inspector.render(app.snap, app.selected, fw - kInspectorWidth, 0.0f,
                         kInspectorWidth,
                         std::max(60.0f, fh - kCommandBarHeight -
                                            kMapperHeight - 10.0f),
                         cql_sink, selection_sink);

    // §4.6 command bar (bottom, full width).
    apeiron::viz::draw_command_bar(app.command_bar, fw, kCommandBarHeight,
                                   cql_sink, selection_sink);

    // §4.1.5 right-click context menu.
    draw_node_context_menu(app, cql_sink, fw, fh);

    // Phase 10 item 3: the extracted subgraph in its own floating window
    // with an independent camera (fitted once per extraction; a viewing
    // pane — no picking or selection of its own).
    if (app.subgraph) {
        bool sub_open = true;
        ImGui::SetNextWindowPos(ImVec2(fw * 0.5f - 310.0f, fh * 0.15f),
                               ImGuiCond_FirstUseEver);
        ImGui::SetNextWindowSize(ImVec2(620.0f, 460.0f),
                                ImGuiCond_FirstUseEver);
        if (ImGui::Begin("Subgraph", &sub_open)) {
            const ImVec2 rmin = ImGui::GetCursorScreenPos();
            const ImVec2 avail = ImGui::GetContentRegionAvail();
            if (!app.sub_fitted && avail.x > 1.0f && avail.y > 1.0f) {
                std::vector<uint32_t> ids;
                ids.reserve(app.subgraph->nodes.size());
                for (std::size_t i = 0; i < app.subgraph->nodes.size();
                     ++i) {
                    ids.push_back(static_cast<uint32_t>(i));
                }
                app.sub_camera = app.sub_camera.fit_nodes(
                    *app.subgraph, ids, avail.x, avail.y);
                app.sub_fitted = true;
            }
            app.renderer.render(ImGui::GetWindowDrawList(), *app.subgraph,
                                app.sub_camera, rmin.x, rmin.y, avail.x,
                                avail.y, apeiron::core::kInvalidNode,
                                apeiron::core::kInvalidNode, nullptr,
                                apeiron::viz::PhysarumFrame{});
        }
        ImGui::End();
        if (!sub_open) app.subgraph.reset();
    }

    // Phase 10 item 5: CH link proposals over the induced subgraph of
    // the selection. A row click centers the camera on the proposing
    // node (zoom untouched) and selects it.
    if (app.ch_open) {
        ImGui::SetNextWindowPos(ImVec2(fw - 540.0f, 60.0f),
                               ImGuiCond_FirstUseEver);
        ImGui::SetNextWindowSize(ImVec2(520.0f, 300.0f),
                                ImGuiCond_FirstUseEver);
        if (ImGui::Begin("CH proposals", &app.ch_open)) {
            if (app.ch_proposals.empty()) {
                ImGui::TextUnformatted(
                    "no proposals — the selection induced no candidate "
                    "links (CH3-L3 finds none)");
            } else {
                ImGui::Text("%zu proposals (CH3-L3 over the selection)",
                            app.ch_proposals.size());
                ImGui::Separator();
                for (std::size_t i = 0; i < app.ch_proposals.size(); ++i) {
                    const apeiron::viz::LinkProposal& p =
                        app.ch_proposals[i];
                    ImGui::PushID(static_cast<int>(i));
                    char row[96];
                    std::snprintf(row, sizeof row, "%u → %u   (%.3f)",
                                  p.source_id, p.target_id, p.ch_score);
                    if (ImGui::Selectable(row)) {
                        const std::size_t idx =
                            apeiron::viz::node_index_of(app.snap,
                                                         p.source_id);
                        if (idx < app.snap.nodes.size()) {
                            app.camera.animate_to(app.snap.nodes[idx].pos_x,
                                                 app.snap.nodes[idx].pos_y,
                                                 app.camera.zoom);
                            app.selected = p.source_id;
                        }
                    }
                    ImGui::PopID();
                }
            }
        }
        ImGui::End();
    }

    // Phase 10 item 4: the export window (E). Files are named after the
    // sanitized arena path and land in the working directory; the PNG
    // button and F10 share the engine's end-of-frame capture, and
    // every failure is reported honestly in the command bar.
    if (app.export_open) {
        bool keep_open = true;
        ImGui::SetNextWindowPos(ImVec2(fw - 440.0f, fh * 0.5f),
                               ImGuiCond_FirstUseEver);
        ImGui::SetNextWindowSize(ImVec2(420.0f, 200.0f),
                                ImGuiCond_FirstUseEver);
        if (ImGui::Begin("Export", &keep_open)) {
            const std::string base = export_basename(app.snap);
            ImGui::Text("Files land in the working directory, named "
                        "after the arena path: '%.*s'",
                        static_cast<int>(base.size()), base.c_str());
            const auto report = [&app](const std::string& line) {
                app.command_bar.output_lines.push_back(line);
                app.command_bar.scroll_to_bottom = true;
            };
            if (ImGui::Button("GraphML (.graphml)")) {
                const std::string path = base + ".graphml";
                std::ofstream out(path, std::ios::binary);
                if (out) {
                    out << apeiron::viz::to_graphml(app.snap);
                    report("wrote " + path);
                } else {
                    report("cannot write " + path);
                }
            }
            if (ImGui::Button("GEXF (.gexf)")) {
                const std::string path = base + ".gexf";
                std::ofstream out(path, std::ios::binary);
                if (out) {
                    out << apeiron::viz::to_gexf(app.snap);
                    report("wrote " + path);
                } else {
                    report("cannot write " + path);
                }
            }
            if (ImGui::Button("Snapshot (.aprn-snap)")) {
                const std::string path = base + ".aprn-snap";
                try {
                    apeiron::viz::save_snapshot(app.snap, path);
                    report("wrote " + path);
                } catch (const std::exception& e) {
                    report(std::string("export failed: ") + e.what());
                }
            }
            if (ImGui::Button("Screenshot (.png)")) {
                const std::string path = base + ".png";
                engine.request_screenshot(path);
                report("screenshot → " + path);
            }
            ImGui::TextUnformatted(
                "F10 captures a screenshot without this window.");
        }
        ImGui::End();
        app.export_open = keep_open;
    }

    // §3.2 step 5: selection/hover — picked in update_camera; the
    // inspector consumes the selection, the overlay reports it.
    draw_status_overlay(app, cfg, pw);
    return true;
}

} // namespace

int main(int argc, char* argv[]) {
    std::string snapshot_path;
    std::string config_path_arg;
    std::string connect_path_arg;
    bool check_only = false;
    bool have_width = false;
    bool have_height = false;
    bool cli_reduce_motion = false;
    bool cli_high_contrast = false;
    int cli_width = 0;
    int cli_height = 0;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--check") {
            check_only = true;
        } else if (arg == "--config" && i + 1 < argc) {
            config_path_arg = argv[++i];
        } else if (arg == "--connect" && i + 1 < argc) {
            connect_path_arg = argv[++i];
        } else if (arg == "--width" && i + 1 < argc) {
            cli_width = std::atoi(argv[++i]);
            have_width = true;
        } else if (arg == "--height" && i + 1 < argc) {
            cli_height = std::atoi(argv[++i]);
            have_height = true;
        } else if (arg == "--reduce-motion") {
            cli_reduce_motion = true;
        } else if (arg == "--high-contrast") {
            cli_high_contrast = true;
        } else if (arg == "--help" || arg == "-h") {
            std::puts("usage: aprn-viz [snapshot.aprn-snap] [--config PATH] "
                      "[--connect PATH] [--width N --height N] [--reduce-motion] "
                      "[--high-contrast] [--check]");
            return 0;
        } else {
            snapshot_path = arg;
        }
    }

    // T17: unknown keys and unusable values in the config file stop the
    // viewer before a window opens, as they stop aprn (one registry,
    // apeiron/ConfigKeys.hpp).
    if (const std::string resolved = find_config_path(config_path_arg);
        !resolved.empty() && std::filesystem::exists(resolved)) {
        if (const auto problem = apeiron::check_config_file(resolved); !problem.empty()) {
            std::fprintf(stderr, "aprn-viz: %s\n", problem.c_str());
            return 1;
        }
    }
    std::string env_problem;
    VizConfig cfg = load_viz_config(config_path_arg, &env_problem);
    if (!env_problem.empty()) {
        std::fprintf(stderr, "aprn-viz: %s\n", env_problem.c_str());
        return 1;
    }
    if (cli_reduce_motion) cfg.reduce_motion = true;

    AppState app;
    // §4.7 theme persistence: the sidecar next to the loaded config
    // (or ~/.config/aprn when no file is in play) overrides the
    // config's theme — the remembered cycle position wins. A saved
    // name outside the built-in cycle is ignored, never applied.
    app.theme_state = apeiron::viz::theme_state_path(
        find_config_path(config_path_arg));
    std::string theme_name = cfg.theme;
    if (const std::optional<std::string> saved =
            apeiron::viz::load_theme(app.theme_state)) {
        for (int i = 0; i < apeiron::viz::kThemeCount; ++i) {
            if (*saved == apeiron::viz::kThemeNames[i]) {
                theme_name = *saved;
                break;
            }
        }
    }
    // Accessibility flags win over the config and the remembered theme.
    if (cli_high_contrast) theme_name = "high-contrast";
    app.theme_index = theme_index_of(theme_name);
    app.camera.reduce_motion = cfg.reduce_motion;
    if (!snapshot_path.empty()) {
        auto snap = load_snapshot(snapshot_path);
        if (!snap) {
            std::fprintf(stderr, "Error loading snapshot: %s\n",
                          snap.error().c_str());
            return 1;
        }
        app.snap = std::move(*snap);
    } else {
        app.snap = make_demo_snapshot();
    }
    // Wave 13 (§5.5): preload the replay timeline from the snapshot's
    // embedded event history — the same replace/clear semantics the
    // live IPC path applies, so a frozen snapshot of a converged run
    // replays from load. The frame() timeline rebuild picks the history
    // up on the first frame (replay_events_seen starts at 0).
    if (!app.snap.event_log_image.empty()) {
        app.replay.read_from(app.snap.event_log_image);
    } else {
        app.replay.clear();
    }
    init_layout(app.snap, app.layout, cfg);
    // The lens dock's FR/BH radio mirrors [viz] default_layout even when
    // the snapshot carries stored positions and no layout run seeded
    // the params (§4.1.5).
    if (cfg.default_layout == "barnes_hut") {
        apeiron::ui::ForceLayoutParams params = app.layout.layout.params();
        params.barnes_hut_theta =
            cfg.layout_theta > 0.0 ? cfg.layout_theta : 0.8;
        app.layout.layout.set_params(params);
    }
    // §4.6: command history persists at ~/.aprn-viz/history.
    apeiron::viz::load_history(app.command_bar);
    app.renderer.set_options(build_renderer_options(cfg));
    app.single_frame = check_only;

    // §6.4 steps 1–2 (9c): attach to a running engine when --connect
    // asked. A failed connect is a note, never a crash — the app
    // renders the snapshot it already has and the status line reports
    // the offline state; on success the opening Heartbeat invites the
    // engine's FullSnapshot, which the first frame's drain applies.
    if (!connect_path_arg.empty()) {
        app.connect_path = connect_path_arg;
        app.ipc.emplace(connect_path_arg);
        // The §6.4 step-2 heartbeat doubles as the liveness probe: a
        // connect that cannot even send it is reported like no engine.
        if (app.ipc->connect() && app.ipc->send_heartbeat()) {
            std::fprintf(stderr, "aprn-viz: connected to engine at %s\n",
                          connect_path_arg.c_str());
        } else {
            std::fprintf(stderr,
                          "aprn-viz: no engine at '%s'; rendering the "
                          "file snapshot (IPC offline)\n",
                          connect_path_arg.c_str());
        }
    }

    apeiron::viz::VizEngine::Options options;
    options.width = cfg.window_width;
    options.height = cfg.window_height;
    if (have_width) options.width = cli_width;  // CLI beats the file
    if (have_height) options.height = cli_height;
    options.theme = theme_name.c_str();  // §4.7: the persisted choice
    options.target_fps = cfg.target_fps;
    options.msaa_samples = cfg.msaa_samples;

    apeiron::viz::VizEngine engine;
    if (!engine.init(options)) {
        std::fprintf(stderr, "aprn-viz: video init failed: %s\n",
                      engine.last_error());
        return 1;
    }

    if (check_only) {
        engine.run([&app, &engine, &cfg]() -> bool {
            (void)frame(app, engine, cfg);
            return false;  // render exactly one frame, then stop
        });
        // §6.4 step 4: drop the engine link before the SDL teardown.
        if (app.ipc) app.ipc->disconnect();
        engine.shutdown();
        std::puts("aprn-viz check: window created, one frame rendered, "
                  "clean shutdown — OK");
        return 0;
    }

    engine.run([&app, &engine, &cfg]() -> bool {
        return frame(app, engine, cfg);
    });
    // §6.4 step 4: drop the engine link before the SDL teardown.
    if (app.ipc) app.ipc->disconnect();
    engine.shutdown();
    return 0;
}
