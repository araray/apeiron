// src/viz/main_viz.cpp
// ============================================================================
// Apeiron — aprn-viz entry point (viz spec §3.2, phase 8c groundwork)
// ============================================================================
//
// Usage:
//   aprn-viz [snapshot.aprn-snap] [--width N --height N]
//   aprn-viz --check
//
// Loads a GraphSnapshot (.aprn-snap msgpack or .aprn-snap.json JSON,
// auto-detected by extension) and renders it; with no argument a
// deterministic 30-node demo snapshot renders instead (spec §8c success
// criteria). Positions absent from the snapshot are computed with the
// core ForceLayout. Camera: drag pans, wheel zooms on the cursor,
// click selects. ESC / window close exits.
//
// --check: integration self-test — init SDL/OpenGL/ImGui, render exactly
// one frame, tear down, exit 0 (nonzero + reason on a headless host).
//
// ============================================================================

#include "apeiron/Apeiron.hpp"

#include "apeiron/viz/GraphRenderer.hpp"
#include "apeiron/viz/VizEngine.hpp"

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

#include <cmath>
#include <cstdio>
#include <expected>
#include <string>

namespace {

using apeiron::core::GraphSnapshot;

/// Deterministic demo snapshot (spec §8c: "renders the demo graph
/// (30 nodes)" colored by community with typed edges).
GraphSnapshot make_demo_snapshot() {
    GraphSnapshot snap;
    snap.arena_path = "<demo>";
    snap.embed_dim = 128;
    constexpr uint32_t kPerCommunity = 10;
    constexpr uint32_t kCommunities = 3;
    constexpr float kAngleStep = 2.0f * 3.14159265f / kCommunities;

    for (uint32_t c = 0; c < kCommunities; ++c) {
        const float cx = std::cos(kAngleStep * c) * 160.0f;
        const float cy = std::sin(kAngleStep * c) * 160.0f;
        for (uint32_t i = 0; i < kPerCommunity; ++i) {
            const float t = static_cast<float>(i) / kPerCommunity;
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

/// §8c item 3: "computes layout if positions are absent" — map the
/// snapshot onto a core::Graph and reuse the core ForceLayout, then copy
/// the pixel positions back as world coordinates.
void ensure_layout(GraphSnapshot& snap) {
    if (has_positions(snap) || snap.nodes.size() < 2) return;

    apeiron::core::Graph graph(snap.nodes.size());
    for (const auto& e : snap.edges) {
        if (e.source < snap.nodes.size() && e.target < snap.nodes.size()) {
            graph.add_edge(e.source, e.target, e.weight, e.length,
                           static_cast<apeiron::core::EdgeType>(e.type));
        }
    }
    apeiron::ui::ForceLayoutParams params;
    params.width = 1024.0f;
    params.height = 768.0f;
    apeiron::ui::ForceLayout layout(params);
    layout.compute(graph);
    const auto pixels =
        layout.to_pixels(1024, 768, 40);
    for (uint32_t i = 0; i < snap.nodes.size() && i < pixels.size(); ++i) {
        snap.nodes[i].pos_x = static_cast<float>(pixels[i].first);
        snap.nodes[i].pos_y = static_cast<float>(pixels[i].second);
    }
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

struct AppState {
    GraphSnapshot snap;
    apeiron::viz::Camera2D camera;
    apeiron::viz::GraphRenderer renderer;
    uint32_t selected = apeiron::core::kInvalidNode;
    uint32_t hovered = apeiron::core::kInvalidNode;
    bool fitted = false;
};

/// Per-frame hook: canvas + overlay + camera input (viz spec §3.2 step 3/5).
bool frame(AppState& app, apeiron::viz::VizEngine& engine) {
    int pw = 0;
    int ph = 0;
    engine.drawable_size(pw, ph);
    if (pw <= 0 || ph <= 0) return true;

    // Fit the camera once the drawable size is known.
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

    ImGuiIO& io = ImGui::GetIO();
    const float mx = io.MousePos.x;
    const float my = io.MousePos.y;

    // Camera input (canvas owns the mouse when ImGui does not).
    if (!io.WantCaptureMouse) {
        if (io.MouseWheel != 0.0f) {
            const float factor =
                std::pow(1.0f + app.camera.zoom_speed, io.MouseWheel);
            app.camera.zoom_at(factor, mx, my,
                                apeiron::viz::Vec2{
                                    static_cast<float>(pw),
                                    static_cast<float>(ph)});
        }
        if (io.MouseDown[ImGuiMouseButton_Left]) {
            app.camera.pan_by(io.MouseDelta.x, io.MouseDelta.y);
        }
        if (io.MouseClicked[ImGuiMouseButton_Left]) {
            app.selected = apeiron::viz::GraphRenderer::pick_node(
                app.snap, app.camera, 0.0f, 0.0f,
                static_cast<float>(pw), static_cast<float>(ph), mx, my);
        }
    }
    app.hovered = apeiron::viz::GraphRenderer::pick_node(
        app.snap, app.camera, 0.0f, 0.0f, static_cast<float>(pw),
        static_cast<float>(ph), mx, my);
    app.camera.step_animation();

    // Graph canvas on the background draw list (overlay windows on top).
    app.renderer.render(ImGui::GetBackgroundDrawList(), app.snap,
                         app.camera, 0.0f, 0.0f, static_cast<float>(pw),
                         static_cast<float>(ph), app.selected, app.hovered);

    // Status overlay.
    ImGui::SetNextWindowPos(ImVec2(10, 10), ImGuiCond_FirstUseEver);
    ImGui::SetNextWindowBgAlpha(0.85f);
    if (ImGui::Begin("Apeiron-Viz", nullptr,
                    ImGuiWindowFlags_NoCollapse | ImGuiWindowFlags_AlwaysAutoResize)) {
        ImGui::Text("%s", app.snap.arena_path.c_str());
        ImGui::Text("%zu nodes, %zu edges",
                    app.snap.nodes.size(), app.snap.edges.size());
        ImGui::Text("zoom %.2fx  —  drag pans, wheel zooms, click selects",
                    app.camera.zoom);
        if (app.selected != apeiron::core::kInvalidNode) {
            const auto& n = app.snap.nodes[app.selected];
            ImGui::Text("selected node %u (community %u): %s",
                         n.id, n.community, n.label.c_str());
        }
        ImGui::Text("ESC quits");
    }
    ImGui::End();
    return true;
}

} // namespace

int main(int argc, char* argv[]) {
    std::string snapshot_path;
    bool check_only = false;
    apeiron::viz::VizEngine::Options options;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--check") {
            check_only = true;
        } else if (arg == "--width" && i + 1 < argc) {
            options.width = std::atoi(argv[++i]);
        } else if (arg == "--height" && i + 1 < argc) {
            options.height = std::atoi(argv[++i]);
        } else if (arg == "--help" || arg == "-h") {
            std::puts("usage: aprn-viz [snapshot.aprn-snap] "
                      "[--width N --height N] [--check]");
            return 0;
        } else {
            snapshot_path = arg;
        }
    }

    AppState app;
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
    ensure_layout(app.snap);

    apeiron::viz::VizEngine engine;
    if (!engine.init(options)) {
        std::fprintf(stderr, "aprn-viz: video init failed: %s\n",
                      engine.last_error());
        return 1;
    }

    if (check_only) {
        engine.run([&app, &engine]() -> bool {
            (void)app;
            (void)engine;
            return false;  // render exactly one frame, then stop
        });
        engine.shutdown();
        std::puts("aprn-viz check: window created, one frame rendered, "
                  "clean shutdown — OK");
        return 0;
    }

    engine.run([&app, &engine]() -> bool {
        return frame(app, engine);
    });
    engine.shutdown();
    return 0;
}
