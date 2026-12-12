// src/viz/MapperPanel.cpp
// ============================================================================
// Apeiron — MapperPanel implementation (viz spec §4.5)
// ============================================================================
//
// The ImGui-facing TU: owns the pane window and the skeleton canvas, and
// converts between the ImGui-free header's plain floats and ImVec2/
// ImU32 at this boundary. The pure model decisions (seed layout, box
// sizing, the color gradient, the shared-member intersection, the
// highlight payloads, the pickers, the edge resolution) live inline in
// the header, shared with the GUI-less test suite; this TU only
// consumes them.
//
// Canvas mechanics (plain ImGui + ImDrawList — the settled not-ImNodes
// deviation, see the header):
//   - edges draw UNDER boxes (AddLine between the two box centers),
//     boxes on top (AddRectFilled + AddRect border), label text
//     centered in the box;
//   - the pane-local positions the header helpers speak become screen
//     coordinates by adding the child region's screen origin here;
//   - click vs drag: the pick is captured at mouse-down, a drag past
//     ImGui's own threshold moves the grabbed box (clamped to the
//     canvas rect, so a drag never loses a box off-pane), and the
//     release applies the §4.5 semantics only when no drag happened
//     AND the press began inside this pane — clicking another pane
//     never clears this panel's highlight;
//   - a Reeb id's position seeds once from box_center (the first
//     frame it appears); the user's drags own it afterwards, so a
//     re-loaded snapshot that keeps the ids keeps the user's layout.
//
// ============================================================================

#include "apeiron/viz/MapperPanel.hpp"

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
#include <cstddef>
#include <cstdio>
#include <utility>
#include <vector>

namespace apeiron::viz {

namespace {

// §4.5 visual constants: the box half-side band (a 32-member cluster
// seeds at the maximum; emptier clusters shrink toward the minimum),
// the pick slop, and the draw chrome.
constexpr float kMinHalfPx = 10.0f;
constexpr float kMaxHalfPx = 36.0f;
constexpr uint32_t kRefMembers = 32;
constexpr float kPickSlopPx = 6.0f;
constexpr float kEdgeThickness = 2.0f;
constexpr float kBoxBorderThickness = 1.5f;
// Box fill alpha (0x99 ≈ 0.6): the label and border stay full-strength so
// the box identity reads even where boxes overlap at seed time.
constexpr int kBoxFillAlpha = 0x99;

/// ui::Color → packed ImGui color at the given alpha.
ImU32 to_col32(const apeiron::ui::Color& c, int alpha) {
    return IM_COL32(c.r, c.g, c.b, alpha);
}

} // namespace

void MapperPanel::render(const core::GraphSnapshot& snap, float origin_x,
                        float origin_y, float width, float height) const {
    // Pane rect: applied on first use only (the house pane pattern),
    // then the user owns the window.
    ImGui::SetNextWindowPos(ImVec2(origin_x, origin_y),
                             ImGuiCond_FirstUseEver);
    ImGui::SetNextWindowSize(ImVec2(width, height),
                             ImGuiCond_FirstUseEver);
    if (!ImGui::Begin("Mapper", nullptr,
                      ImGuiWindowFlags_NoCollapse |
                          ImGuiWindowFlags_NoResize |
                          ImGuiWindowFlags_NoMove)) {
        ImGui::End();
        return;
    }

    // -- honest empty state: no skeleton in this snapshot ---------------
    if (snap.mapper_nodes.empty()) {
        ImGui::TextUnformatted("No Mapper skeleton in this snapshot.");
        ImGui::TextWrapped(
            "MAPPER via the command bar reports text only in the "
            "visualizer; live skeletons arrive with the IPC wave.");
        // A snapshot swap can replace a skeleton-bearing snapshot with
        // a bare one — the stale highlight must not survive that.
        highlight_ = FeatureHighlight{};
        ImGui::End();
        return;
    }

    // -- honest count line -------------------------------------------------
    ImGui::Text("%zu Reeb nodes, %zu overlap edges",
                snap.mapper_nodes.size(), snap.mapper_edges.size());

    // -- skeleton canvas ---------------------------------------------------
    ImGui::BeginChild("##skeleton", ImVec2(0.0f, 0.0f),
                      ImGuiChildFlags_Border);
    const ImVec2 canvas = ImGui::GetCursorScreenPos();
    const ImVec2 avail = ImGui::GetContentRegionAvail();
    if (avail.x <= 1.0f || avail.y <= 1.0f) {
        // A collapsed/negligible pane: nothing drawable this frame.
        ImGui::EndChild();
        ImGui::End();
        return;
    }
    const float pane_w = static_cast<float>(avail.x);
    const float pane_h = static_cast<float>(avail.y);
    ImDrawList* draw = ImGui::GetWindowDrawList();
    const bool hovered = ImGui::IsWindowHovered();
    const ImVec2 mouse = ImGui::GetMousePos();
    const float mx = static_cast<float>(mouse.x - canvas.x);
    const float my = static_cast<float>(mouse.y - canvas.y);

    // Box geometry: seed each Reeb id's position on first sight, then
    // the drag-owned value; half side from the member count.
    const std::size_t n = snap.mapper_nodes.size();
    std::vector<BoxGeom> boxes(n);
    for (std::size_t i = 0; i < n; ++i) {
        const core::GraphSnapshot::MapperNode& reeb = snap.mapper_nodes[i];
        auto it = positions_.find(reeb.id);
        if (it == positions_.end()) {
            it = positions_
                     .emplace(reeb.id,
                              box_center(snap.mapper_nodes, i, pane_w,
                                         pane_h))
                     .first;
        }
        boxes[i].cx = it->second.first;
        boxes[i].cy = it->second.second;
        boxes[i].half_side =
            box_half_extent(static_cast<uint32_t>(reeb.members.size()),
                            kMinHalfPx, kMaxHalfPx, kRefMembers);
    }
    const std::vector<std::pair<std::size_t, std::size_t>> edge_ends =
        resolve_edges(snap.mapper_nodes, snap.mapper_edges);

    // Lens range for the color gradient (degenerate → the low anchor,
    // one honest color for a single-interval skeleton).
    float cmin = snap.mapper_nodes[0].interval_center;
    float cmax = cmin;
    for (const auto& reeb : snap.mapper_nodes) {
        cmin = std::min(cmin, reeb.interval_center);
        cmax = std::max(cmax, reeb.interval_center);
    }

    // Edges first, so boxes draw on top where they overlap.
    const ImU32 edge_col = ImGui::GetColorU32(ImGuiCol_Text, 0.55f);
    for (const auto& end : edge_ends) {
        const BoxGeom& a = boxes[end.first];
        const BoxGeom& b = boxes[end.second];
        draw->AddLine(
            ImVec2(canvas.x + a.cx, canvas.y + a.cy),
            ImVec2(canvas.x + b.cx, canvas.y + b.cy), edge_col,
            kEdgeThickness);
    }

    // Boxes: fill + border in the §4.5 gradient, label centered.
    const ImU32 text_col = ImGui::GetColorU32(ImGuiCol_Text);
    char label[64];
    for (std::size_t i = 0; i < n; ++i) {
        const core::GraphSnapshot::MapperNode& reeb = snap.mapper_nodes[i];
        const apeiron::ui::Color col =
            box_color(reeb.interval_center, cmin, cmax);
        const float half = boxes[i].half_side;
        const ImVec2 rmin(canvas.x + boxes[i].cx - half,
                         canvas.y + boxes[i].cy - half);
        const ImVec2 rmax(canvas.x + boxes[i].cx + half,
                         canvas.y + boxes[i].cy + half);
        draw->AddRectFilled(rmin, rmax, to_col32(col, kBoxFillAlpha));
        draw->AddRect(rmin, rmax, to_col32(col, 0xFF), 0.0f, 0,
                     kBoxBorderThickness);

        std::snprintf(label, sizeof label, "R%u n=%zu c=%.2f", reeb.id,
                      reeb.members.size(),
                      static_cast<double>(reeb.interval_center));
        const ImVec2 ts = ImGui::CalcTextSize(label);
        draw->AddText(ImVec2(canvas.x + boxes[i].cx - ts.x * 0.5f,
                             canvas.y + boxes[i].cy - ts.y * 0.5f),
                      text_col, label);
    }

    // -- press / drag / release (§4.5 click-vs-drag semantics) ------------
    if (hovered && ImGui::IsMouseClicked(ImGuiMouseButton_Left)) {
        down_pick_ = pick(boxes, edge_ends, mx, my, kPickSlopPx);
        down_valid_ = true;
        drag_moved_ = false;
        drag_box_ = npos;
        if (down_pick_.kind == PickResult::Kind::Box) {
            drag_box_ = down_pick_.index;
            grab_dx_ = boxes[drag_box_].cx - mx;
            grab_dy_ = boxes[drag_box_].cy - my;
        }
    }
    // A drag keeps updating while held, even past the pane's edge.
    if (drag_box_ != npos &&
        ImGui::IsMouseDown(ImGuiMouseButton_Left)) {
        if (ImGui::IsMouseDragging(ImGuiMouseButton_Left)) {
            drag_moved_ = true;
        }
        if (drag_moved_) {
            // Clamp to the canvas rect: the center never leaves the
            // visible pane.
            const float nx = std::clamp(mx + grab_dx_, 0.0f, pane_w);
            const float ny = std::clamp(my + grab_dy_, 0.0f, pane_h);
            positions_[snap.mapper_nodes[drag_box_].id] = {nx, ny};
        }
    }
    // Release applies the click semantics only for presses that began in
    // this pane and never turned into a drag.
    if (down_valid_ && ImGui::IsMouseReleased(ImGuiMouseButton_Left)) {
        if (!drag_moved_) {
            if (down_pick_.kind == PickResult::Kind::Box) {
                highlight_ =
                    member_highlight(snap.mapper_nodes[down_pick_.index]);
            } else if (down_pick_.kind == PickResult::Kind::Edge) {
                const auto& end = edge_ends[down_pick_.index];
                highlight_ = shared_highlight(
                    snap.mapper_nodes,
                    snap.mapper_nodes[end.first].id,
                    snap.mapper_nodes[end.second].id);
            } else {
                highlight_ = FeatureHighlight{};  // empty space: clear
            }
        }
        down_valid_ = false;
        drag_moved_ = false;
        drag_box_ = npos;
        down_pick_ = PickResult{};
    }

    ImGui::EndChild();
    ImGui::End();
}

} // namespace apeiron::viz
