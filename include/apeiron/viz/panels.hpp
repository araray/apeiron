// include/apeiron/viz/panels.hpp
// ============================================================================
// Apeiron — panel contracts (viz spec §4.2 Inspector, §4.6 Command Bar,
// phase-8d Lens Controls, phase-9a FeatureHighlight, phase-9b PhysarumOverlay)
// ============================================================================
//
// The 8d panels live in their own TUs (InspectorPanel, CommandBar,
// LensControls) and never reach into the app's state directly. Every
// cross-panel effect travels through the two sinks below; each panel's
// draw entry point and its own state struct are declared in that
// panel's own header, and main_viz.cpp — the app — owns the state
// objects, wires the sinks, and calls the draw functions.
//
// This header is the single shared piece: it stays ImGui-free and
// self-contained so every panel TU and the always-built test suite can
// include it. Panels must not edit it; interface changes are
// coordinator territory.
//
// ============================================================================

#pragma once

#include <cstdint>
#include <functional>
#include <string_view>
#include <utility>
#include <vector>

namespace apeiron::viz {

/// Run one CQL statement against the loaded snapshot. The app wires
/// this to the SnapshotQuery bridge (a core::Graph rebuilt from the
/// snapshot + a query::Executor over it); results land in the
/// command bar's shared output area. Inspector actions emit their CQL
/// through the same sink (PATHFIND for "Run Physarum from here",
/// CONSISTENCY for "Check consistency").
using CqlSink = std::function<void(std::string_view cql)>;

/// Select a graph node in the canvas (core::kInvalidNode clears the
/// selection). Clicking a node id in command-bar results, a
/// neighbors-table row in the inspector, or a Mapper member all route
/// through this.
using SelectionSink = std::function<void(uint32_t node_id)>;

/// A canvas feature highlight (9a: persistence diagram ↔ graph linking):
/// node ids + edge pairs the canvas renders in the highlight style.
/// Populated by the persistence panel from the birth/death simplices of
/// the picked interval (PersistentHomology's PersistenceInterval tracks
/// representative simplices per §5.4) and consumed by GraphRenderer as
/// an overlay distinct from selection/hover.
struct FeatureHighlight {
    std::vector<uint32_t> nodes;
    std::vector<std::pair<uint32_t, uint32_t>> edges;
    [[nodiscard]] bool empty() const noexcept {
        return nodes.empty() && edges.empty();
    }
};

/// A Physarum flow overlay (9b: viz spec §4.4): the structured result of
/// the last PATHFIND solve, extracted by the snapshot-CQL bridge from
/// the executor's out-hook + its post-solve local graph. Indices are
/// snapshot-aligned (node i ↔ graph node i; edges parallel to
/// snap.edges). `pressures` empty = no overlay active.
struct PhysarumOverlay {
    /// Pressure field per node after convergence (index-aligned).
    std::vector<float> pressures;
    /// Post-solve conductivity per snapshot edge (index-aligned).
    std::vector<float> edge_conductivity;
    /// Node ids of the primary path (source → sink).
    std::vector<uint32_t> path;
    /// Bottleneck conductivity along the primary path.
    float path_conductivity = 0.0f;
    [[nodiscard]] bool empty() const noexcept {
        return pressures.empty();
    }
};

} // namespace apeiron::viz
