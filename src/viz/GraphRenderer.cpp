// src/viz/GraphRenderer.cpp
// ============================================================================
// Apeiron — GraphRenderer implementation (viz spec §4.1.1/§4.1.2)
// ============================================================================
//
// The ImGui-facing TU: converts between the ImGui-free Camera2D floats and
// ImVec2 at this boundary, applies the §4.1 visual-encoding tables and
// pushes primitives onto the canvas ImDrawList.
//
// ============================================================================

#include "apeiron/viz/GraphRenderer.hpp"

#include "apeiron/ui/GraphRender.hpp"  // apeiron::ui::community_color

// imgui.h under the project's -Wconversion/-Wsign-conversion/-Wpedantic
// regime: wrap the include only (the msgpack precedent).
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
#include <cmath>

namespace apeiron::viz {

namespace {

// §4.1.2 edge color table (fill alpha by type).
constexpr ImU32 kEdgeOriginal    = IM_COL32(0x80, 0x80, 0x80, 0xFF);
constexpr ImU32 kEdgeHnsw        = IM_COL32(0x50, 0x82, 0xFF, 0xFF);
constexpr ImU32 kEdgeHallucinated = IM_COL32(0xFF, 0xA0, 0x40, 0xFF);
constexpr ImU32 kEdgePhysarum    = IM_COL32(0x50, 0xDD, 0xDD, 0xFF);
constexpr ImU32 kEdgeManual      = IM_COL32(0xA0, 0xA0, 0xB0, 0xFF);

ImU32 edge_color(uint8_t type) {
    switch (static_cast<apeiron::core::EdgeType>(type)) {
        case apeiron::core::EdgeType::Original:
            return kEdgeOriginal;
        case apeiron::core::EdgeType::HNSW:
            return kEdgeHnsw;
        case apeiron::core::EdgeType::Hallucinated:
            return kEdgeHallucinated;
        case apeiron::core::EdgeType::Physarum:
            return kEdgePhysarum;
        case apeiron::core::EdgeType::Manual:
            return kEdgeManual;
    }
    return kEdgeOriginal;
}

/// Community fill color: reuse the Braille renderer's golden-ratio hue walk
/// so terminal and GUI palettes agree.
ImU32 node_fill(const core::GraphSnapshot::Node& node) {
    const auto c = apeiron::ui::community_color(node.community);
    return IM_COL32(c.r, c.g, c.b, 0xE0);
}

/// One dashed segment run along the edge (§4.1.2: hallucinated links).
void add_dashed_line(ImDrawList* dl, const ImVec2& a, const ImVec2& b,
                     ImU32 color, float thickness, float dash, float gap) {
    const float dx = b.x - a.x;
    const float dy = b.y - a.y;
    const float len = std::sqrt(dx * dx + dy * dy);
    if (len < 0.5f) {
        dl->AddLine(a, b, color, thickness);
        return;
    }
    const float ux = dx / len;
    const float uy = dy / len;
    const float stride = dash + gap;
    for (float t = 0.0f; t < len; t += stride) {
        const float seg_end = std::min(t + dash, len);
        dl->AddLine(ImVec2(a.x + ux * t, a.y + uy * t),
                   ImVec2(a.x + ux * seg_end, a.y + uy * seg_end),
                   color, thickness);
    }
}

} // namespace

float GraphRenderer::node_radius(const core::GraphSnapshot::Node& node,
                                 const Options& options) {
    return options.base_radius +
           std::log2(1.0f + static_cast<float>(node.degree)) *
               options.radius_scale;
}

uint32_t GraphRenderer::pick_node(
    const core::GraphSnapshot& snap, const Camera2D& camera,
    float origin_x, float origin_y, float viewport_w, float viewport_h,
    float sx, float sy) {
    return pick_node(snap, camera, origin_x, origin_y, viewport_w, viewport_h,
                    sx, sy, Options{});
}

uint32_t GraphRenderer::pick_node(
    const core::GraphSnapshot& snap, const Camera2D& camera,
    float /*origin_x*/, float /*origin_y*/, float viewport_w,
    float viewport_h, float sx, float sy, const Options& options) {
    // Topmost = highest node id wins ties, scanning downward.
    for (uint32_t i = static_cast<uint32_t>(snap.nodes.size()); i-- > 0;) {
        const auto& node = snap.nodes[i];
        const Vec2 sp = camera.world_to_screen(node.pos_x, node.pos_y,
                                             Vec2{viewport_w, viewport_h});
        const float r = node_radius(node, options) * camera.zoom + 2.0f;
        const float ddx = sp.x - sx;
        const float ddy = sp.y - sy;
        if (ddx * ddx + ddy * ddy <= r * r) return node.id;
    }
    return UINT32_MAX;
}

void GraphRenderer::render(ImDrawList* dl, const core::GraphSnapshot& snap,
                           const Camera2D& camera, float origin_x,
                           float origin_y, float viewport_w, float viewport_h,
                           uint32_t selected, uint32_t hovered) const {
    const Vec2 viewport{viewport_w, viewport_h};

    // -- Edges (§4.1.2), later types on top --------------------------------
    // Stable order: draw one type bucket at a time, Original first.
    for (uint32_t type_bucket = 0; type_bucket < 5; ++type_bucket) {
        for (const auto& edge : snap.edges) {
            if (edge.source >= snap.nodes.size() ||
                edge.target >= snap.nodes.size()) {
                continue;  // corrupt snapshot: skip rather than crash
            }
            if (static_cast<uint32_t>(edge.type) != type_bucket) continue;
            const auto& na = snap.nodes[edge.source];
            const auto& nb = snap.nodes[edge.target];
            const Vec2 sa = camera.world_to_screen(na.pos_x, na.pos_y,
                                                   viewport);
            const Vec2 sb = camera.world_to_screen(nb.pos_x, nb.pos_y,
                                                   viewport);
            const ImVec2 pa{origin_x + sa.x, origin_y + sa.y};
            const ImVec2 pb{origin_x + sb.x, origin_y + sb.y};
            const ImU32 color = edge_color(edge.type);
            if (edge.type ==
                static_cast<uint8_t>(apeiron::core::EdgeType::
                                         Hallucinated)) {
                add_dashed_line(dl, pa, pb, color, 1.5f,
                                options_.dash_length, options_.dash_gap);
            } else if (edge.type ==
                       static_cast<uint8_t>(apeiron::core::EdgeType::
                                                Physarum)) {
                const float width =
                    1.0f + std::log2(1.0f + edge.conductivity) * 2.0f;
                dl->AddLine(pa, pb, color, width);
            } else {
                dl->AddLine(pa, pb, color, 1.0f);
            }
        }
    }

    // -- Nodes (§4.1.1) -------------------------------------------------------
    for (const auto& node : snap.nodes) {
        const Vec2 sp =
            camera.world_to_screen(node.pos_x, node.pos_y, viewport);
        const ImVec2 center{origin_x + sp.x, origin_y + sp.y};
        const float r = node_radius(node, options_) * camera.zoom;
        const ImU32 fill = node_fill(node);
        const float border =
            node.id == selected ? options_.selected_border
                                : options_.border_width;
        dl->AddCircleFilled(center, r, fill, 24);
        dl->AddCircle(center, r, IM_COL32(0xE0, 0xE0, 0xE0, 0xFF), 24, border);
        if (node.id == hovered) {
            dl->AddCircle(center, r + 3.0f,
                          IM_COL32(0xFF, 0xFF, 0xFF, 0x60), 24, 2.0f);
        }
        // Semantic zoom (§4.1.4): labels only up close.
        if (camera.zoom >= options_.label_zoom_threshold && r > 2.0f) {
            dl->AddText(ImVec2(center.x + r + 2.0f, center.y - 7.0f),
                       IM_COL32(0xD0, 0xD0, 0xD0, 0xFF), node.label.c_str());
        }
    }
}

} // namespace apeiron::viz
