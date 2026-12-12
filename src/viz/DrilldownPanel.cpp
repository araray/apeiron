// src/viz/DrilldownPanel.cpp
// ============================================================================
// Apeiron — DrilldownPanel implementation (viz spec phase 10 item 2)
// ============================================================================
//
// The ImGui-facing TU: owns the pane window and every widget, converting
// between the ImGui-free header's plain floats and ImVec2/ImU32 at this
// boundary. The pure model (build_drilldown's rows/score/embeddings, the
// pick's FeatureHighlight) lives inline in the header, shared with the
// GUI-less test suite; this TU only consumes it. The heatmap strips
// reuse the 9c inline math (embedding_range/embedding_t/
// heatmap_cells_per_row) with InspectorPanel.cpp's drawing idiom, one
// width-limited variant so the picked edge's two endpoints render side
// by side at half the pane width each.
//
// Pick semantics: clicking a row emits BOTH outputs at once — the
// highlight the app reads back through current_highlight() every frame,
// and the far endpoint's id through the go-to out-param (the app
// centers the camera there; resetting its own variable after acting is
// the app's business, the pane never clears it).
//
// ============================================================================

#include "apeiron/viz/DrilldownPanel.hpp"

// colors::kGreen/kRed — the §4.1.1 ramp anchors the verdict text and
// the §4.2 badge share with the inspector.
#include "apeiron/ui/BrailleCanvas.hpp"
// GraphRenderer::viridis — the perceptually-uniform colormap the §4.2
// item 4 heatmap cells share with the inspector strip (the header is
// ImGui-free; ImDrawList only enters below).
#include "apeiron/viz/GraphRenderer.hpp"

// imgui.h under the project's -Wconversion/-Wsign-conversion/-Wpedantic
// regime: wrap the include only (the GraphRenderer.cpp precedent).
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
#include <cstdio>
#include <vector>

namespace apeiron::viz {

namespace {

/// §4.2 item 4 legibility constants (the inspector strip's own): 10 px
/// cells with a 1 px gap keep individual cells distinguishable, and the
/// gutter between the two side-by-side strips.
constexpr float kCellPx = 10.0f;
constexpr float kGapPx = 1.0f;
constexpr float kStride = kCellPx + kGapPx;
constexpr float kSideGapPx = 8.0f;

/// ui::Color → ImGui float color (the InspectorPanel converter).
ImVec4 to_vec4(const apeiron::ui::Color& c) {
    return ImVec4(static_cast<float>(c.r) / 255.0f,
                 static_cast<float>(c.g) / 255.0f,
                 static_cast<float>(c.b) / 255.0f, 1.0f);
}

/// ui::Color → packed ImGui color at the given alpha.
ImU32 to_col32(const apeiron::ui::Color& c, int alpha) {
    return IM_COL32(c.r, c.g, c.b, alpha);
}

/// One embedding as a width-limited Viridis heatmap strip — the §4.2
/// item 4 InspectorPanel.cpp idiom with the width passed in (the
/// side-by-side pair gets half the pane each). Returns the strip height
/// in pixels (0 when nothing was drawn), so the caller can lay the
/// two columns out and park the cursor below the taller one. Hover
/// reports the hovered cell's raw value plus the vector's own min/max,
/// exactly the inspector strip's tooltip.
float draw_embedding_strip(const char* id, const std::vector<float>& v,
                          float width_px) {
    const std::size_t n = v.size();
    if (n == 0 || !(width_px >= kCellPx)) return 0.0f;

    const std::size_t per_row =
        InspectorPanel::heatmap_cells_per_row(width_px, kCellPx, kGapPx);
    const std::size_t rows = (n + per_row - 1) / per_row;
    const float strip_h =
        static_cast<float>(rows) * kStride - kGapPx;

    const ImVec2 origin = ImGui::GetCursorScreenPos();
    ImGui::InvisibleButton(id, ImVec2(width_px, strip_h));
    ImDrawList* draw = ImGui::GetWindowDrawList();
    const auto [vmin, vmax] = InspectorPanel::embedding_range(v);
    for (std::size_t i = 0; i < n; ++i) {
        const float x =
            origin.x + static_cast<float>(i % per_row) * kStride;
        const float y =
            origin.y + static_cast<float>(i / per_row) * kStride;
        const apeiron::ui::Color cell = GraphRenderer::viridis(
            InspectorPanel::embedding_t(v, i, vmin, vmax));
        draw->AddRectFilled(ImVec2(x, y), ImVec2(x + kCellPx, y + kCellPx),
                            to_col32(cell, 0xFF));
    }

    if (!ImGui::IsItemHovered()) return strip_h;
    const ImVec2 mouse = ImGui::GetMousePos();
    const std::size_t row = static_cast<std::size_t>(std::clamp(
        (mouse.y - origin.y) / kStride, 0.0f,
        static_cast<float>(rows - 1)));
    const std::size_t col = static_cast<std::size_t>(std::clamp(
        (mouse.x - origin.x) / kStride, 0.0f,
        static_cast<float>(per_row - 1)));
    const std::size_t index = row * per_row + col;
    if (index < n) {
        ImGui::SetTooltip("dim %zu: %.4f\nmin %.4f  max %.4f",
                         index, static_cast<double>(v[index]),
                         static_cast<double>(vmin),
                         static_cast<double>(vmax));
    } else {
        ImGui::SetTooltip("min %.4f  max %.4f",
                          static_cast<double>(vmin),
                          static_cast<double>(vmax));
    }
    return strip_h;
}

} // namespace

void DrilldownPanel::render(const core::GraphSnapshot& snap,
                            uint32_t selected, float origin_x,
                            float origin_y, float width, float height,
                            uint32_t* go_to_node) const {
    // Fixed pane: the app owns the rect, the pane lands in it every
    // frame (no user dragging/resizing).
    ImGui::SetNextWindowPos(ImVec2(origin_x, origin_y), ImGuiCond_Always);
    ImGui::SetNextWindowSize(ImVec2(width, height), ImGuiCond_Always);
    if (!ImGui::Begin("Drilldown", nullptr,
                      ImGuiWindowFlags_NoCollapse | ImGuiWindowFlags_NoResize |
                          ImGuiWindowFlags_NoMove)) {
        ImGui::End();
        return;
    }

    const DrilldownData data = build_drilldown(snap, selected, threshold_);
    if (!data.ok) {
        ImGui::TextUnformatted("(nothing selected)");
        ImGui::End();
        return;
    }

    // -- threshold control: rebuilds the model live every frame ---------
    ImGui::SetNextItemWidth(96.0f);
    ImGui::InputFloat("threshold", &threshold_, 0.05f, 0.5f, "%.2f");

    // -- the honest no-data state ---------------------------------------
    // No vector on the node: no coboundary is computable, so no score,
    // no badge, no rows — the honest lines say so (the inspector's
    // "(no embedding data for this node)" wording), and any pick that
    // survived the data change resets.
    if (data.embedding.empty()) {
        ImGui::Text("snapshot embed_dim: %u", snap.embed_dim);
        ImGui::TextUnformatted("(no embedding data for this node)");
        ImGui::TextUnformatted("(no computable coboundary edges)");
        picked_ = npos;
        highlight_ = FeatureHighlight{};
        ImGui::End();
        return;
    }

    // -- header: node + score + the §4.2 badge -----------------------
    {
        const std::size_t si =
            InspectorPanel::node_index_of(snap, data.node);
        const char* label = snap.nodes[si].label.empty()
                                ? "(no label)"
                                : snap.nodes[si].label.c_str();
        ImGui::Text("Node %u — %s", data.node, label);
        ImGui::Text("score %.3f — degree %u — max edge delta %.3f",
                    static_cast<double>(data.score.score),
                    data.score.degree,
                    static_cast<double>(data.score.max_edge_delta));
        ImGui::SameLine();
        if (InspectorPanel::badge_for(data.score.score, threshold_) ==
            InspectorPanel::SheafBadge::Consistent) {
            ImGui::TextColored(to_vec4(apeiron::ui::colors::kGreen),
                               "CONSISTENT");
        } else {
            ImGui::TextColored(to_vec4(apeiron::ui::colors::kRed),
                               "FLAGGED");
        }
    }

    // -- per-edge coboundary rows (worst first; a pick drills in) -------
    // A pick that outlived its row (the snapshot changed underneath)
    // resets; the model rebuilds in the same order for a static
    // snapshot, so the index stays meaningful frame to frame.
    if (picked_ != npos && picked_ >= data.edges.size()) {
        picked_ = npos;
        highlight_ = FeatureHighlight{};
    }

    char rows_label[64];
    std::snprintf(rows_label, sizeof rows_label,
                  "Coboundary edges (%zu, worst first)",
                  data.edges.size());
    ImGui::SeparatorText(rows_label);
    if (data.edges.empty()) {
        ImGui::TextUnformatted("(no computable coboundary edges)");
    } else if (ImGui::BeginTable(
                   "drill_rows", 3,
                   ImGuiTableFlags_RowBg | ImGuiTableFlags_Borders)) {
        ImGui::TableSetupColumn("edge", ImGuiTableColumnFlags_WidthStretch,
                                1.6f);
        ImGui::TableSetupColumn("delta", ImGuiTableColumnFlags_WidthStretch,
                               0.8f);
        ImGui::TableSetupColumn("vs threshold",
                               ImGuiTableColumnFlags_WidthStretch, 1.0f);
        ImGui::TableHeadersRow();

        // Large hubs clip; the row-spanning Selectable makes the whole
        // row clickable → the pick: highlight + go-to far endpoint.
        ImGuiListClipper clipper;
        clipper.Begin(static_cast<int>(data.edges.size()));
        while (clipper.Step()) {
            for (int i = clipper.DisplayStart; i < clipper.DisplayEnd;
                 ++i) {
                const systems::EdgeCoboundary& edge =
                    data.edges[static_cast<std::size_t>(i)];
                ImGui::PushID(i);
                ImGui::TableNextRow();
                ImGui::TableNextColumn();
                if (ImGui::Selectable(
                        "##drill_row", false,
                        ImGuiSelectableFlags_SpanAllColumns |
                            ImGuiSelectableFlags_AllowItemOverlap)) {
                    picked_ = static_cast<std::size_t>(i);
                    highlight_ =
                        picked_edge_highlight(edge.source, edge.target);
                    if (go_to_node) *go_to_node = edge.target;
                }
                ImGui::SameLine(0.0f, 0.0f);
                ImGui::Text("%u → %u", edge.source, edge.target);
                ImGui::TableNextColumn();
                ImGui::Text("%.3f", static_cast<double>(edge.delta));
                ImGui::TableNextColumn();
                if (edge.consistent) {
                    ImGui::TextColored(
                        to_vec4(apeiron::ui::colors::kGreen), "ok");
                } else {
                    ImGui::TextColored(
                        to_vec4(apeiron::ui::colors::kRed),
                        "INCONSISTENT");
                }
                ImGui::PopID();
            }
        }
        ImGui::EndTable();
    }

    // -- the picked edge: the two endpoints side by side ---------------
    // Both vectors are non-empty by construction (a row exists only
    // when both endpoints carry a comparable vector), so each half
    // always draws; a vanished pick never reaches here.
    if (picked_ != npos && picked_ < data.edges.size()) {
        const systems::EdgeCoboundary& edge = data.edges[picked_];
        ImGui::SeparatorText("Edge detail");
        ImGui::Text("node %u vs node %u — delta %.3f vs threshold %.2f",
                     edge.source, edge.target,
                     static_cast<double>(edge.delta),
                     static_cast<double>(threshold_));

        // Two columns, each a caption line above a width-limited
        // strip; the cursor parks below the taller strip so the pane
        // scrolls as one block.
        const float avail = ImGui::GetContentRegionAvail().x;
        const float half = (avail - kSideGapPx) * 0.5f;
        const float line_h = ImGui::GetTextLineHeightWithSpacing();
        const ImVec2 top = ImGui::GetCursorScreenPos();
        ImGui::Text("node %u", edge.source);
        const float near_h =
            draw_embedding_strip("##drill_near", data.embedding, half);
        ImGui::SetCursorScreenPos(
            ImVec2(top.x + half + kSideGapPx, top.y));
        ImGui::Text("node %u", edge.target);
        const float far_h = draw_embedding_strip(
            "##drill_far", data.endpoint_embeddings[picked_], half);
        ImGui::SetCursorScreenPos(ImVec2(
            top.x, top.y + line_h + std::max(near_h, far_h) + kGapPx));
    }

    ImGui::End();
}

} // namespace apeiron::viz
