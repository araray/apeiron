// src/viz/InspectorPanel.cpp
// ============================================================================
// Apeiron — InspectorPanel implementation (viz spec §4.2)
// ============================================================================
//
// The ImGui-facing TU: owns the pane window and every widget, converting
// between the ImGui-free header's plain floats and ImVec2/ImU32 at this
// boundary. The pure model decisions (neighbors rows, badge, preview clip,
// Mapper membership, the §4.2 item 4 embedding normalization and wrap
// math) live inline in the header, shared with the GUI-less test suite;
// this TU only consumes them.
//
// CQL emissions (docs/CQL_USAGE.md, verified against src/query/Parser.cpp):
//   - "PATHFIND <selected> TO <target>"   — the grammar's literal TO is
//     mandatory ("PATHFIND integer TO integer {named_arg}").
//   - "PREDICT"                            — named-args-only production;
//     a bare node id after PREDICT is a trailing-token parse error.
//   - "CONSISTENCY threshold=1.0"         — the docs' one-argument form,
//     aligned with the badge's 1.0 default (the renderer's
//     sheaf_threshold; SheafConfig's default threshold is 1.0 too).
//
// ============================================================================

#include "apeiron/viz/InspectorPanel.hpp"

// core::EdgeType (stored in snapshot edges as its uint8_t value).
#include "apeiron/core/Graph.hpp"
// community_color + the terminal palette anchors (kGreen/kRed), so the
// GUI pane and the TUI/§4.1 encodings agree. BrailleCanvas is
// ImGui-free and lives in apeiron_core.
#include "apeiron/ui/BrailleCanvas.hpp"
// GraphRenderer::viridis — the perceptually-uniform colormap the §4.2
// item 4 heatmap cells share with the §4.4 pressure field (the header
// is ImGui-free; ImDrawList only enters below).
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
#include <string>
#include <string_view>
#include <vector>

namespace apeiron::viz {

namespace {

/// §4.1.2 hallucinated orange — the pinned row-tint color; the table
/// wash uses it at a translucent alpha, the type cell text at full.
constexpr ImU32 kHallucinated = IM_COL32(0xFF, 0xA0, 0x40, 0xFF);
constexpr ImU32 kHallucinatedWash = IM_COL32(0xFF, 0xA0, 0x40, 0x38);

/// Content preview budget (§4.2: 500 chars) and the neighbors-table label
/// cell budget (bytes; the pane is narrow, headers ellipsize on their
/// own).
constexpr std::size_t kPreviewMax = 500;
constexpr std::size_t kLabelCellMax = 20;

/// ui::Color → ImGui float color.
ImVec4 to_vec4(const apeiron::ui::Color& c) {
    return ImVec4(static_cast<float>(c.r) / 255.0f,
                 static_cast<float>(c.g) / 255.0f,
                 static_cast<float>(c.b) / 255.0f, 1.0f);
}

/// ui::Color → packed ImGui color at the given alpha (the MapperPanel
/// converter, verbatim: the heatmap cells want the ImU32 form).
ImU32 to_col32(const apeiron::ui::Color& c, int alpha) {
    return IM_COL32(c.r, c.g, c.b, alpha);
}

/// §4.1.2 edge-type name; an out-of-enum byte is shown as its number.
[[nodiscard]] const char* edge_type_name(uint8_t type) {
    switch (static_cast<core::EdgeType>(type)) {
        case core::EdgeType::Original:    return "Original";
        case core::EdgeType::HNSW:       return "HNSW";
        case core::EdgeType::Hallucinated: return "Hallucinated";
        case core::EdgeType::Physarum:    return "Physarum";
        case core::EdgeType::Manual:       return "Manual";
    }
    return "unknown";
}

/// The neighbor's label. Snapshot writers keep id == index, so the O(1)
/// direct path covers every real snapshot; hand-made files fall back to
/// the header's id→index scan. Unknown ids label empty.
[[nodiscard]] std::string_view neighbor_label(
    const core::GraphSnapshot& snap, uint32_t node_id) {
    if (node_id < snap.nodes.size() &&
        snap.nodes[node_id].id == node_id) {
        return snap.nodes[node_id].label;
    }
    const std::size_t ni = InspectorPanel::node_index_of(snap, node_id);
    if (ni < snap.nodes.size()) return snap.nodes[ni].label;
    return {};
}

/// One neighbors-table row plus its resolved label (a view into `snap`,
/// which outlives the frame).
struct NeighborView {
    InspectorPanel::NeighborRow data;
    std::string_view label;
};

/// §4.2 footer: one Reeb node's members as clickable rows (a large
/// cluster can hold thousands of members, so the list clips).
void draw_member_list(const core::GraphSnapshot::MapperNode& reeb,
                      const SelectionSink& selection) {
    ImGuiListClipper clipper;
    clipper.Begin(static_cast<int>(reeb.members.size()));
    while (clipper.Step()) {
        for (int i = clipper.DisplayStart; i < clipper.DisplayEnd; ++i) {
            const uint32_t member =
                reeb.members[static_cast<std::size_t>(i)];
            char label[32];
            std::snprintf(label, sizeof label, "node %u", member);
            ImGui::PushID(i);
            if (ImGui::Selectable(label) && selection) {
                selection(member);
            }
            ImGui::PopID();
        }
    }
}

/// §4.2 item 4: one node's embedding as a Viridis heatmap strip —
/// square cells in reading order, wrapped to the pane width when the
/// vector is long. Hover reports the hovered cell's raw value plus the
/// vector's own min/max; clicks do nothing (the strip is a read-only
/// lens, like the content preview).
void draw_embedding_strip(const std::vector<float>& v) {
    // Legibility constants: 10 px cells with a 1 px gap (an 11 px
    // stride) keep individual cells distinguishable at the pane's width —
    // an 8-dim walkthrough vector is one row, a 768-dim one wraps to
    // a few dozen rows the pane then scrolls.
    constexpr float kCellPx = 10.0f;
    constexpr float kGapPx = 1.0f;
    constexpr float kStride = kCellPx + kGapPx;
    const std::size_t n = v.size();
    const float avail_w = ImGui::GetContentRegionAvail().x;
    // A pane too narrow for even one cell (collapsed docks) draws nothing
    // this frame; the caption above still says what is there.
    if (avail_w < kCellPx) return;

    const std::size_t per_row =
        InspectorPanel::heatmap_cells_per_row(avail_w, kCellPx, kGapPx);
    const std::size_t rows = (n + per_row - 1) / per_row;
    const float strip_h =
        static_cast<float>(rows) * kStride - kGapPx;

    // The invisible button is the strip's hover surface — the ImGui
    // idiom for custom-drawn regions: it reserves the rect, drives
    // IsItemHovered below, and its click return is ignored.
    const ImVec2 origin = ImGui::GetCursorScreenPos();
    ImGui::InvisibleButton("##embedding_strip",
                           ImVec2(avail_w, strip_h));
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

    // Hover → per-cell tooltip: the cell under the cursor resolves from
    // the mouse position (the MapperPanel canvas pick idiom), clamped
    // to the drawn grid so float wobble at the edges never indexes
    // past it.
    if (!ImGui::IsItemHovered()) return;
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
        // Trailing space of a partial row: no cell is drawn here, so no
        // value is claimed — the vector's range alone.
        ImGui::SetTooltip("min %.4f  max %.4f",
                          static_cast<double>(vmin),
                          static_cast<double>(vmax));
    }
}

} // namespace

void InspectorPanel::render(const core::GraphSnapshot& snap,
                            uint32_t selected, float origin_x,
                            float origin_y, float width, float height,
                            const CqlSink& cql,
                            const SelectionSink& selection) const {
    // Fixed right-side pane: the app owns the rect, the pane lands in it
    // every frame (no user dragging/resizing).
    ImGui::SetNextWindowPos(ImVec2(origin_x, origin_y), ImGuiCond_Always);
    ImGui::SetNextWindowSize(ImVec2(width, height), ImGuiCond_Always);
    if (!ImGui::Begin("Inspector", nullptr,
                      ImGuiWindowFlags_NoCollapse | ImGuiWindowFlags_NoResize |
                          ImGuiWindowFlags_NoMove)) {
        ImGui::End();
        return;
    }

    const std::size_t si = node_index_of(snap, selected);
    if (si >= snap.nodes.size()) {
        // kInvalidNode or an unknown id: nothing to inspect.
        ImGui::TextUnformatted("(nothing selected)");
        ImGui::End();
        return;
    }
    const auto& node = snap.nodes[si];

    // -- header line: swatch + "Node <id> — <label> — community <c>
    //    (<n> members)" ------------------------------------------------
    {
        const auto cc = apeiron::ui::community_color(node.community);
        ImGui::ColorButton("##community", to_vec4(cc),
                            ImGuiColorEditFlags_NoTooltip,
                            ImVec2(10.0f, 10.0f));
        ImGui::SameLine();
        const char* label =
            node.label.empty() ? "(no label)" : node.label.c_str();
        const auto members = static_cast<uint32_t>(std::count_if(
            snap.nodes.begin(), snap.nodes.end(),
            [&node](const core::GraphSnapshot::Node& n) {
                return n.community == node.community;
            }));
        ImGui::TextWrapped("Node %u — %s — community %u (%u members)",
                           node.id, label, node.community, members);
    }

    // -- content preview ---------------------------------------------------
    ImGui::SeparatorText("Content");
    if (node.snippet.empty()) {
        ImGui::TextUnformatted("(no content)");
    } else {
        const std::string preview = preview_clip(node.snippet, kPreviewMax);
        ImGui::TextWrapped("%s%s", preview.c_str(),
                            node.snippet.size() > kPreviewMax ? " ..." : "");
    }

    // -- metrics + §4.1.1 badge -------------------------------------------
    ImGui::SeparatorText("Metrics");
    ImGui::Text("degree: %u", node.degree);
    ImGui::Text("sheaf score: %.3f", static_cast<double>(node.sheaf_score));
    ImGui::SameLine();
    if (badge_for(node.sheaf_score) == SheafBadge::Consistent) {
        ImGui::TextColored(to_vec4(apeiron::ui::colors::kGreen),
                           "CONSISTENT");
    } else {
        ImGui::TextColored(to_vec4(apeiron::ui::colors::kRed), "FLAGGED");
    }

    // -- embedding (§4.2 item 4: heatmap when the node carries one) -----
    // Old snapshots and file-less nodes carry no per-node vector; a live
    // IPC snapshot — or a fresh export from a session with vectors —
    // fills node.embedding, and only then does the strip draw. An empty
    // vector gets the honest line, never a fake strip.
    ImGui::SeparatorText("Embedding");
    if (node.embedding.empty()) {
        ImGui::Text("snapshot embed_dim: %u", snap.embed_dim);
        ImGui::TextUnformatted("(no embedding data for this node)");
    } else {
        ImGui::Text("embedding (dim %zu)", node.embedding.size());
        draw_embedding_strip(node.embedding);
    }

    // -- neighbors table (§4.2: sortable, row click selects) -----------------
    std::vector<NeighborView> views;
    for (const NeighborRow& row : neighbors_of(snap, node.id)) {
        views.push_back({row, neighbor_label(snap, row.neighbor_id)});
    }
    // SeparatorText takes a plain label (no format args in this ImGui),
    // so the count is pre-formatted.
    char neighbors_label[48];
    std::snprintf(neighbors_label, sizeof neighbors_label, "Neighbors (%u)",
                  static_cast<unsigned int>(views.size()));
    ImGui::SeparatorText(neighbors_label);
    if (views.empty()) {
        ImGui::TextUnformatted("(no neighbors)");
    } else if (ImGui::BeginTable(
                   "neighbor_rows", 5,
                   ImGuiTableFlags_Sortable | ImGuiTableFlags_RowBg |
                       ImGuiTableFlags_Borders)) {
        ImGui::TableSetupColumn("id", ImGuiTableColumnFlags_WidthStretch |
                                          ImGuiTableColumnFlags_DefaultSort,
                                0.7f);
        ImGui::TableSetupColumn("label", ImGuiTableColumnFlags_WidthStretch,
                               1.8f);
        ImGui::TableSetupColumn("type", ImGuiTableColumnFlags_WidthStretch,
                               1.0f);
        ImGui::TableSetupColumn("weight", ImGuiTableColumnFlags_WidthStretch,
                               0.9f);
        ImGui::TableSetupColumn("conductivity",
                               ImGuiTableColumnFlags_WidthStretch, 1.1f);
        ImGui::TableHeadersRow();

        // Clickable headers → the panel's own sort key/direction.
        if (ImGuiTableSortSpecs* specs = ImGui::TableGetSortSpecs()) {
            if (specs->SpecsDirty && specs->SpecsCount > 0) {
                const ImGuiTableColumnSortSpecs& spec = specs->Specs[0];
                const int column = static_cast<int>(spec.ColumnIndex);
                if (column >= 0 &&
                    column <= static_cast<int>(SortColumn::Conductivity)) {
                    sort_column_ = static_cast<SortColumn>(column);
                    sort_ascending_ =
                        spec.SortDirection != ImGuiSortDirection_Descending;
                }
                specs->SpecsDirty = false;
            }
        }
        std::stable_sort(views.begin(), views.end(),
                         [this](const NeighborView& a, const NeighborView& b) {
                             switch (sort_column_) {
                                 case SortColumn::Label:
                                     return sort_ascending_
                                                ? a.label < b.label
                                                : b.label < a.label;
                                 case SortColumn::Type:
                                     return sort_ascending_
                                                ? a.data.edge_type <
                                                      b.data.edge_type
                                                : b.data.edge_type <
                                                      a.data.edge_type;
                                 case SortColumn::Weight:
                                     return sort_ascending_
                                                ? a.data.weight <
                                                      b.data.weight
                                                : b.data.weight <
                                                      a.data.weight;
                                 case SortColumn::Conductivity:
                                     return sort_ascending_
                                                ? a.data.conductivity <
                                                      b.data.conductivity
                                                : b.data.conductivity <
                                                      a.data.conductivity;
                                 case SortColumn::Id:
                                     return sort_ascending_
                                                ? a.data.neighbor_id <
                                                      b.data.neighbor_id
                                                : b.data.neighbor_id <
                                                      a.data.neighbor_id;
                             }
                             return false;
                         });

        // Large hubs clip; the row-spanning Selectable makes the whole
        // row clickable → SelectionSink(neighbor id).
        ImGuiListClipper clipper;
        clipper.Begin(static_cast<int>(views.size()));
        while (clipper.Step()) {
            for (int i = clipper.DisplayStart; i < clipper.DisplayEnd;
                 ++i) {
                const NeighborView& view =
                    views[static_cast<std::size_t>(i)];
                ImGui::PushID(&view);
                ImGui::TableNextRow();
                ImGui::TableNextColumn();
                if (ImGui::Selectable(
                        "##neighbor", false,
                        ImGuiSelectableFlags_SpanAllColumns |
                            ImGuiSelectableFlags_AllowItemOverlap) &&
                    selection) {
                    selection(view.data.neighbor_id);
                }
                ImGui::SameLine(0.0f, 0.0f);
                ImGui::Text("%u", view.data.neighbor_id);
                ImGui::TableNextColumn();
                {
                    const std::string_view raw =
                        view.label.empty()
                            ? std::string_view{"(no label)"}
                            : view.label;
                    const std::string cell = preview_clip(raw, kLabelCellMax);
                    ImGui::Text("%s%s", cell.c_str(),
                                raw.size() > kLabelCellMax ? " ..." : "");
                }
                ImGui::TableNextColumn();
                if (view.data.edge_type ==
                    static_cast<uint8_t>(core::EdgeType::Hallucinated)) {
                    // §4.1.2 orange: full-strength text on a washed row.
                    ImGui::TextColored(ImVec4(1.0f, 0.627f, 0.251f, 1.0f),
                                       "%s",
                                       edge_type_name(view.data.edge_type));
                    ImGui::TableSetBgColor(ImGuiTableBgTarget_RowBg1,
                                           kHallucinatedWash, 0);
                } else {
                    ImGui::TextUnformatted(
                        edge_type_name(view.data.edge_type));
                }
                ImGui::TableNextColumn();
                ImGui::Text("%.2f",
                            static_cast<double>(view.data.weight));
                ImGui::TableNextColumn();
                ImGui::Text("%.2f",
                            static_cast<double>(view.data.conductivity));
                ImGui::PopID();
            }
        }
        ImGui::EndTable();
    }

    // -- actions (§4.2: every effect through the CqlSink) ------------------
    ImGui::SeparatorText("Actions");
    ImGui::SetNextItemWidth(72.0f);
    ImGui::InputInt("##pathfind_target", &pathfind_target_);
    ImGui::SameLine();
    const bool target_ok =
        pathfind_target_ >= 0 &&
        static_cast<uint32_t>(pathfind_target_) < snap.nodes.size();
    ImGui::BeginDisabled(!target_ok);
    if (ImGui::Button("Run Physarum to...")) {
        char stmt[64];
        std::snprintf(stmt, sizeof stmt, "PATHFIND %u TO %d", node.id,
                      pathfind_target_);
        if (cql) cql(stmt);
    }
    ImGui::EndDisabled();
    if (ImGui::Button("Predict links")) {
        if (cql) cql("PREDICT");
    }
    if (ImGui::Button("Check consistency")) {
        if (cql) cql("CONSISTENCY threshold=1.0");
    }
    // S2 deliverable 18: the dialect 2 inspection, answered by the engine
    // with the same lines the terminal's :inspect prints.
    if (ImGui::Button("Pin as route origin")) pinned_origin_ = node.id;
    ImGui::SameLine();
    if (ImGui::Button("Inspect on branch")) {
        if (cql) cql(inspect_command(node.id, pinned_origin_));
    }
    if (pinned_origin_) {
        ImGui::SameLine();
        ImGui::TextDisabled("route origin: node %u", *pinned_origin_);
    }
    ImGui::BeginDisabled(snap.mapper_nodes.empty());
    if (ImGui::Button("Show in Mapper")) {
        show_mapper_members_ = true;
    }
    ImGui::EndDisabled();

    if (branch_node_ && *branch_node_ == node.id && !branch_lines_.empty()) {
        ImGui::SeparatorText("Branch inspection");
        for (const auto& l : branch_lines_) ImGui::TextUnformatted(l.c_str());
    }

    // -- footer: the Mapper clusters containing this node -------------------
    if (show_mapper_members_) {
        ImGui::SeparatorText("Mapper");
        const std::vector<uint32_t> reebs =
            mapper_members_containing(snap, node.id);
        if (reebs.empty()) {
            ImGui::Text("node %u appears in no Mapper cluster",
                         node.id);
        } else {
            for (const uint32_t reeb_id : reebs) {
                const auto it = std::find_if(
                    snap.mapper_nodes.begin(), snap.mapper_nodes.end(),
                    [reeb_id](const core::GraphSnapshot::MapperNode& m) {
                        return m.id == reeb_id;
                    });
                if (it == snap.mapper_nodes.end()) continue;
                ImGui::Text("Reeb node %u — interval %u, center %.3f, "
                             "%zu members",
                             it->id, it->interval_index,
                             static_cast<double>(it->interval_center),
                             it->members.size());
                draw_member_list(*it, selection);
            }
        }
    }

    ImGui::End();
}

} // namespace apeiron::viz
