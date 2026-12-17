// include/apeiron/viz/InspectorPanel.hpp
// ============================================================================
// Apeiron — InspectorPanel (viz spec §4.2)
// ============================================================================
//
// The right-hand detail pane for the selected graph node:
//   - header line "Node <id> — <label> — community <c> (<n> members)"
//     with the community color swatch,
//   - wrapped content preview (UTF-8-safe 500-byte clip),
//   - metrics: degree + sheaf score with a CONSISTENT/FLAGGED badge
//     (the §4.1.1 border ramp collapsed to its two anchor colors),
//   - the embedding strip (§4.2 item 4): a node carrying a vector
//     renders it as Viridis heatmap cells wrapped to the pane width,
//     with a per-cell raw-value tooltip; an empty vector (old
//     snapshots, file-less nodes) keeps the honest no-embedding line,
//   - the sortable neighbors table; a row click selects that neighbor,
//   - actions — "Run Physarum to...", "Predict links", "Check
//     consistency" emit CQL through the CqlSink; "Show in Mapper"
//     reveals the containing Reeb node's members in the footer, each
//     member clickable through the SelectionSink.
//
// The header stays ImGui-free (the draw declaration takes plain floats and
// the two sink types from the shared 8d contract, apeiron/viz/panels.hpp)
// so the always-built test suite can exercise the model helpers without
// linking apeiron_viz; InspectorPanel.cpp is the only TU that includes
// <imgui.h> here. The pure model decisions are defined inline below.
//
// CQL syntax note (docs/CQL_USAGE.md grammar, verified against the
// parser): PREDICT and CONSISTENCY accept named arguments only — a bare
// node id after either keyword is a trailing-token parse error — so the
// actions emit the documented forms ("PREDICT", "CONSISTENCY
// threshold=1.0"); PATHFIND requires the literal TO between its two node
// ids ("PATHFIND <src> TO <dst>").
//
// ============================================================================

#pragma once

#include "apeiron/core/GraphSnapshot.hpp"
// The 8d panel contract: CqlSink + SelectionSink (shared, coordinator-
// owned — panels include it, never edit it).
#include "apeiron/viz/panels.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace apeiron::viz {

class InspectorPanel {
public:
    /// §4.2 consistency badge: the §4.1.1 sheaf border-ramp decision
    /// collapsed to the two terminal-palette colors the panel labels it
    /// with (apeiron::ui::colors::kGreen / kRed).
    enum class SheafBadge : uint8_t {
        Consistent,  ///< score under the threshold (ramp not yet red)
        Flagged,     ///< at/over the threshold (ramp fully red)
    };

    /// One neighbors-table row. Snapshot edges carry node *indices* (the
    /// renderer's snap.nodes[edge.source] convention) while the panel and
    /// the SelectionSink speak node *ids* (pick_node's currency), so rows
    /// carry the endpoint node's id field.
    struct NeighborRow {
        uint32_t neighbor_id;
        uint8_t  edge_type;
        float    weight;
        float    conductivity;
    };

    /// Draw the pane. `origin_x/y` + `width/height` are the right-side
    /// pane rect in screen coordinates (the app computes it; the pane is
    /// placed there every frame). `selected` is a graph node id
    /// (core::kInvalidNode or an unknown id → "(nothing selected)").
    /// All cross-panel effects travel through the two sinks; an unwired
    /// (empty) sink is skipped, never called.
    void render(const core::GraphSnapshot& snap, uint32_t selected,
               float origin_x, float origin_y, float width, float height,
               const CqlSink& cql, const SelectionSink& selection) const;

    // -- pure model helpers (inline: exercised by the GUI-less suite) ------

    /// Index of the node whose id == `node_id`; snap.nodes.size() when no
    /// such node (kInvalidNode and unknown ids land there). Snapshot
    /// writers keep id == index, but a hand-loaded file need not, so the
    /// panel resolves ids through this rather than trusting node.id == i.
    [[nodiscard]] static std::size_t node_index_of(
        const core::GraphSnapshot& snap, uint32_t node_id) {
        for (std::size_t i = 0; i < snap.nodes.size(); ++i) {
            if (snap.nodes[i].id == node_id) return i;
        }
        return snap.nodes.size();
    }

    /// The selected node's incident edges as table rows, one row per
    /// matching edge side (a self-loop counts once; parallel edges keep
    /// their own rows), sorted by neighbor id. Corrupt edge ids (an
    /// endpoint >= nodes.size()) are skipped by the snapshot-wide
    /// convention — they never contribute a row.
    [[nodiscard]] static std::vector<NeighborRow> neighbors_of(
        const core::GraphSnapshot& snap, uint32_t node_id) {
        std::vector<NeighborRow> rows;
        const std::size_t self = node_index_of(snap, node_id);
        if (self >= snap.nodes.size()) return rows;
        for (const auto& edge : snap.edges) {
            if (edge.source >= snap.nodes.size() ||
                edge.target >= snap.nodes.size()) {
                continue;  // corrupt snapshot: skip rather than crash
            }
            if (edge.source == self) {
                rows.push_back({snap.nodes[edge.target].id, edge.type,
                                edge.weight, edge.conductivity});
            } else if (edge.target == self) {
                rows.push_back({snap.nodes[edge.source].id, edge.type,
                                edge.weight, edge.conductivity});
            }
        }
        // Ties (parallel edges to one neighbor) keep edge order.
        std::stable_sort(rows.begin(), rows.end(),
                          [](const NeighborRow& a, const NeighborRow& b) {
                              return a.neighbor_id < b.neighbor_id;
                          });
        return rows;
    }

    /// §4.2 badge decision, matching the renderer's sheaf_threshold
    /// semantics: at/over the threshold the §4.1.1 ramp is fully red,
    /// so >= threshold flags. A degenerate threshold (<= 0) degrades to
    /// the renderer's sheaf_ramp_t guard — any positive score flags,
    /// zero-or-below does not (no divide-by-zero, no universal flagging).
    [[nodiscard]] static SheafBadge badge_for(
        float sheaf_score, float threshold = 1.0f) noexcept {
        if (threshold <= 0.0f) {
            return sheaf_score > 0.0f ? SheafBadge::Flagged
                                     : SheafBadge::Consistent;
        }
        return sheaf_score >= threshold ? SheafBadge::Flagged
                                      : SheafBadge::Consistent;
    }

    /// First `max_chars` bytes of `text`, cut back to a UTF-8 character
    /// boundary — the GraphRenderer.cpp clip_utf8 rule (the byte budget
    /// walks back over continuation bytes to the containing character's
    /// lead byte; a malformed leading byte clips to empty, never out of
    /// range).
    [[nodiscard]] static std::string preview_clip(
        std::string_view text, std::size_t max_chars = 500) {
        if (text.size() <= max_chars) return std::string(text);
        std::size_t cut = max_chars;
        while (cut > 0 &&
               (static_cast<unsigned char>(text[cut]) & 0xC0u) == 0x80u) {
            --cut;
        }
        return std::string(text.substr(0, cut));
    }

    /// The Reeb node ids whose members vector contains `node_id`, in
    /// mapper_nodes order; empty when the snapshot carries no Mapper
    /// skeleton or the node sits in no cluster.
    [[nodiscard]] static std::vector<uint32_t> mapper_members_containing(
        const core::GraphSnapshot& snap, uint32_t node_id) {
        std::vector<uint32_t> reeb_ids;
        for (const auto& reeb : snap.mapper_nodes) {
            if (std::find(reeb.members.begin(), reeb.members.end(),
                          node_id) != reeb.members.end()) {
                reeb_ids.push_back(reeb.id);
            }
        }
        return reeb_ids;
    }

    /// §4.2 item 4: the vector's own [min, max] — the heatmap's
    /// normalization range is always what THIS vector holds, never the
    /// snapshot's embed_dim metadata (a hand-loaded vector can be any
    /// width). An empty vector reports {0, 0}; the caller draws nothing
    /// then. A non-finite first element poisons the fold to a
    /// non-finite range, which embedding_t below pins — no special
    /// case needed here.
    [[nodiscard]] static std::pair<float, float>
        embedding_range(const std::vector<float>& v) noexcept {
        float vmin = 0.0f;
        float vmax = 0.0f;
        if (!v.empty()) {
            vmin = vmax = v.front();
            for (const float x : v) {
                vmin = std::min(vmin, x);
                vmax = std::max(vmax, x);
            }
        }
        return {vmin, vmax};
    }

    /// §4.2 item 4 colormap position for cell i: (value − vmin) /
    /// (vmax − vmin), clamped to [0, 1]. Everything that carries no
    /// ordering information — a degenerate range (the flat vector, or an
    /// inverted one), a non-finite cell, an index past the vector —
    /// pins to the ramp's exact middle: one calm mid color instead of a
    /// divide-by-zero or a NaN walking into viridis's segment cast.
    [[nodiscard]] static float embedding_t(const std::vector<float>& v,
                                         std::size_t i, float vmin,
                                         float vmax) noexcept {
        if (i >= v.size()) return 0.5f;
        const float t =
            vmax > vmin ? (v[i] - vmin) / (vmax - vmin) : 0.5f;
        if (std::isnan(t)) return 0.5f;
        return std::clamp(t, 0.0f, 1.0f);
    }

    /// §4.2 item 4 wrap math: how many `cell_px` cells (with `gap_px`
    /// between neighbors) fit one strip row of `strip_width_px` —
    /// floor((width + gap) / (cell + gap)), so k cells never exceed
    /// the width. A degenerate width (zero, negative, NaN) still yields
    /// one cell — the caller draws it clipped rather than dividing by
    /// a zero row count.
    [[nodiscard]] static std::size_t heatmap_cells_per_row(
        float strip_width_px, float cell_px, float gap_px) noexcept {
        const float stride = cell_px + gap_px;
        if (!(strip_width_px > gap_px)) return std::size_t{1};
        const std::size_t per_row = static_cast<std::size_t>(
            (strip_width_px + gap_px) / stride);
        return per_row < std::size_t{1} ? std::size_t{1} : per_row;
    }

    // -- branch inspection (S2 deliverable 18) ------------------------------

    /// The line the "Inspect on branch" action sends to the engine: the
    /// shared dialect 2 client line (query::cql2::client_command), so the
    /// viewer and the terminal ask the same question.
    [[nodiscard]] static std::string inspect_command(uint32_t node_id,
                                                     std::optional<uint32_t> pinned) {
        std::string out = ":inspect " + std::to_string(node_id);
        if (pinned) out += " pin " + std::to_string(*pinned);
        return out;
    }

    /// True for a line the engine answers with an inspection.
    [[nodiscard]] static bool is_inspect_command(std::string_view cql) noexcept {
        return cql.size() >= 8 && cql.substr(0, 8) == ":inspect";
    }

    /// The engine's reply split into the lines the "Branch inspection"
    /// section shows, unchanged (the engine renders them for every
    /// client); a trailing newline adds no empty line.
    [[nodiscard]] static std::vector<std::string> inspection_lines(std::string_view message) {
        std::vector<std::string> out;
        std::size_t at = 0;
        while (at < message.size()) {
            const std::size_t nl = message.find('\n', at);
            const std::size_t end = nl == std::string_view::npos ? message.size() : nl;
            out.emplace_back(message.substr(at, end - at));
            if (nl == std::string_view::npos) break;
            at = nl + 1;
        }
        return out;
    }

    /// Hold an inspection reply for a node; render() shows it while that
    /// node is selected.
    void set_branch_inspection(uint32_t node_id, std::vector<std::string> lines) {
        branch_node_ = node_id;
        branch_lines_ = std::move(lines);
    }
    [[nodiscard]] const std::vector<std::string>& branch_lines() const noexcept { return branch_lines_; }
    [[nodiscard]] std::optional<uint32_t> branch_node() const noexcept { return branch_node_; }
    /// The route origin the inspection uses ("Pin as route origin").
    [[nodiscard]] std::optional<uint32_t> pinned_origin() const noexcept { return pinned_origin_; }
    void set_pinned_origin(std::optional<uint32_t> node_id) noexcept { pinned_origin_ = node_id; }

private:
    std::optional<uint32_t> branch_node_;
    std::vector<std::string> branch_lines_;
    mutable std::optional<uint32_t> pinned_origin_;

    /// Neighbors-table sort key (§4.2: clickable headers) — the table
    /// columns in order.
    enum class SortColumn : uint8_t {
        Id, Label, Type, Weight, Conductivity,
    };

    /// Per-frame interactive state. render() stays const (the renderer's
    /// const-render-with-mutable-blend-tracks precedent): the widgets'
    /// own values — the Physarum target, the table sort, the Mapper
    /// footer reveal — are UI state, not model state.
    mutable int pathfind_target_ = 0;
    mutable SortColumn sort_column_ = SortColumn::Id;
    mutable bool sort_ascending_ = true;
    mutable bool show_mapper_members_ = false;
};

} // namespace apeiron::viz
