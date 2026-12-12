// include/apeiron/viz/Selection.hpp
// ============================================================================
// Apeiron — Selection + lasso classification (viz spec phase 10, items 3+5)
// ============================================================================
//
// The multi-selection model the canvas drives (phase 10 extends the §4.1
// single-pick with a set): an ordered, unique set of node ids — insertion
// order survives, so "last picked" stays queryable — with the toggle /
// insert / erase / replace / clear / contains vocabulary a lasso drag
// (replace) and shift-modified drags (toggle per id) both reduce to.
// as_highlight() renders the set as the 9a FeatureHighlight (panels.hpp)
// the canvas already overlays, so the selection rides the existing
// highlight path with no renderer change.
//
// Currency (the panels.hpp SelectionSink precedent): the set speaks node
// ids, never array indices — pick_node's currency. core::kInvalidNode
// is the app's "no node" sentinel (the SelectionSink contract: it clears
// the selection), so the set model rejects it on insert/toggle/replace
// rather than storing "nothing" as a member.
//
// lasso_classify(): the pure half of the §4.1 lasso drag — even-odd
// point-in-polygon over world coordinates. The app converts its
// screen-space lasso points with Camera2D::screen_to_world first (the
// same transform pick_node already applies); node positions are the
// snapshot's pos_x/pos_y, the world-space layout the renderer draws.
// A degenerate polygon (empty, a point, a segment) encloses nothing →
// an empty result. A node with a non-finite position is never inside
// (every crossing test against it reads false).
//
// The header stays ImGui-free and header-only (the InspectorPanel /
// LensControls precedent): every helper is inline, so the always-built
// GUI-less suite (viz spec §10.3) exercises it against apeiron_core
// alone.
//
// ============================================================================

#pragma once

#include "apeiron/core/GraphSnapshot.hpp"
// core::kInvalidNode — the "no node" sentinel (apeiron::core's own
// constant; a core workhorse header, already behind apeiron_core).
#include "apeiron/core/HNSWIndex.hpp"
// Vec2 (the viz-wide 2-D point type, Camera2D.hpp — inline, no link cost).
#include "apeiron/viz/Camera2D.hpp"
// The 9a panel contract: FeatureHighlight (shared, coordinator-owned —
// panels include it, never edit it).
#include "apeiron/viz/panels.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace apeiron::viz {

/// Index of the node whose id == `node_id`; snap.nodes.size() when no
/// such node (core::kInvalidNode and unknown ids land there — the
/// InspectorPanel::node_index_of rule). Snapshot writers keep
/// id == index, but a hand-loaded file need not, so every id-speaking
/// helper resolves through this rather than trusting node.id == i.
[[nodiscard]] inline std::size_t node_index_of(
    const core::GraphSnapshot& snap, uint32_t node_id) {
    for (std::size_t i = 0; i < snap.nodes.size(); ++i) {
        if (snap.nodes[i].id == node_id) return i;
    }
    return snap.nodes.size();
}

/// The multi-selection model: an ordered unique set of node ids.
class Selection {
public:
    /// Toggle `id`: insert when absent, erase when present. Returns the
    /// new containment state. core::kInvalidNode never inserts — the
    /// "no node" sentinel stays out of the set (false either way).
    bool toggle(uint32_t id) {
        if (contains(id)) {
            erase(id);
            return false;
        }
        return insert(id);
    }

    /// Insert `id` at the tail when absent; a no-op returning false when
    /// already present (order untouched) or when `id` is
    /// core::kInvalidNode.
    bool insert(uint32_t id) {
        if (id == core::kInvalidNode || contains(id)) return false;
        ids_.push_back(id);
        return true;
    }

    /// Erase `id`. Returns true when it was present; absent ids (and
    /// core::kInvalidNode) return false and change nothing.
    bool erase(uint32_t id) {
        for (std::size_t i = 0; i < ids_.size(); ++i) {
            if (ids_[i] == id) {
                ids_.erase(ids_.begin() +
                          static_cast<std::ptrdiff_t>(i));
                return true;
            }
        }
        return false;
    }

    /// Replace the whole set with `ids`, first-occurrence order kept and
    /// duplicates collapsed (a lasso drag over an already-selected
    /// region stays id-unique). core::kInvalidNode entries are dropped.
    void replace(const std::vector<uint32_t>& ids) {
        ids_.clear();
        ids_.reserve(ids.size());
        for (uint32_t id : ids) {
            insert(id);
        }
    }

    /// Drop everything (the SelectionSink's kInvalidNode semantics).
    void clear() noexcept { ids_.clear(); }

    [[nodiscard]] bool contains(uint32_t id) const noexcept {
        return std::find(ids_.begin(), ids_.end(), id) != ids_.end();
    }

    [[nodiscard]] bool empty() const noexcept { return ids_.empty(); }
    [[nodiscard]] std::size_t size() const noexcept {
        return ids_.size();
    }

    /// The ordered ids, in pick order.
    [[nodiscard]] const std::vector<uint32_t>& ids() const noexcept {
        return ids_;
    }

    /// The set as the 9a highlight payload: nodes = the ids in pick
    /// order, no edges (the canvas overlay style shared with the
    /// persistence and mapper panels).
    [[nodiscard]] FeatureHighlight as_highlight() const {
        FeatureHighlight out;
        out.nodes = ids_;
        return out;
    }

private:
    std::vector<uint32_t> ids_;
};

/// Even-odd point-in-polygon over world coordinates: the node ids whose
/// snapshot positions fall inside `polygon`, in snapshot order.
///
/// The canvas collects the lasso in screen pixels and applies the
/// camera transform (Camera2D::screen_to_world) to every point before
/// calling this — the polygon and the node positions must share one
/// space. A polygon with fewer than 3 points (empty, one point, a
/// segment) encloses no area → an empty result. Points exactly on the
/// boundary follow the plain ray-crossing parity (not special-cased —
/// lasso polygons come from mouse drags, so exact-boundary hits carry
/// no meaning); a non-finite node position never classifies inside.
[[nodiscard]] inline std::vector<uint32_t> lasso_classify(
    const core::GraphSnapshot& snap, const std::vector<Vec2>& polygon) {
    std::vector<uint32_t> out;
    if (polygon.size() < 3) return out;  // degenerate: encloses nothing

    for (const auto& node : snap.nodes) {
        const float px = node.pos_x;
        const float py = node.pos_y;
        bool inside = false;
        std::size_t prev = polygon.size() - 1;
        for (std::size_t i = 0; i < polygon.size(); ++i) {
            const Vec2& a = polygon[i];
            const Vec2& b = polygon[prev];
            // One crossing of the ray (px, py) → +x against edge a-b.
            // (a.y > py) != (b.y > py) excludes horizontal edges and
            // guarantees b.y != a.y in the x-crossing test below. Any
            // NaN in px/py/a/b reads false on the first operand and
            // the node stays outside.
            if ((a.y > py) != (b.y > py) &&
                px < (b.x - a.x) * (py - a.y) / (b.y - a.y) + a.x) {
                inside = !inside;
            }
            prev = i;
        }
        if (inside) {
            out.push_back(node.id);
        }
    }
    return out;
}

} // namespace apeiron::viz
