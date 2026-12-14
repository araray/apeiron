// include/apeiron/ui/GraphRender.hpp
// ============================================================================
// Apeiron — GraphRender (headless graph-to-canvas rendering)
// ============================================================================
//
// The shared drawing implementation used by every render path: the
// headless standalone renderer (render_graph — `aprn render`, the
// shell's :render escape) and the interactive FTXUI map pane (draw_map).
// Lives in the ftxui-free core layer so APEIRON_BUILD_TUI=OFF builds
// keep the headless paths working.
//
// ============================================================================
#pragma once

#include "apeiron/core/Graph.hpp"
#include "apeiron/ui/BrailleCanvas.hpp"
#include "apeiron/ui/ForceLayout.hpp"

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace apeiron::ui {

// ---- Pulse edges -------------------------------------------------------------

/// A highlighted edge (AutomataRunner proposals): endpoints + remaining
/// life in ticks. Drawn as a bright fading line over the ordinary edge.
struct PulseEdge {
    uint32_t u;
    uint32_t v;
    uint8_t life;
};

/// Ticks a fresh pulse edge stays highlighted (drives the fade).
inline constexpr uint8_t kPulseLife = 6;

// ---- Shared drawing ----------------------------------------------------------

/// Draw edges and nodes onto `canvas` at the given pixel positions. This is
/// the single drawing implementation shared by the headless rendering path
/// (render_graph) and the interactive FTXUI map pane. Pulse edges render
/// last (bright, fading) so AutomataRunner activity reads as motion
/// between graph steps.
void draw_map(BrailleCanvas &canvas, const core::Graph &graph,
              const std::vector<std::pair<uint32_t, uint32_t>> &pixels,
              uint32_t selected, const std::vector<uint32_t> &communities,
              const std::vector<float> &sheaf_scores, float sheaf_threshold,
              const std::vector<PulseEdge> &pulses = {});

// ---- Standalone rendering (no FTXUI) ----------------------------------------

/// Render a graph to a Braille canvas string without launching the TUI.
/// Useful for headless/batch rendering or testing.
///
/// @param graph      The graph to render.
/// @param canvas_w   Canvas width in pixels (Braille cells = w/2).
/// @param canvas_h    Canvas height in pixels (Braille cells = h/4).
/// @param communities Optional community IDs for node coloring.
/// @param ansi_color  Include ANSI 24-bit color escapes.
/// @param params      Layout parameters (pass default for auto).
/// @return UTF-8 string with Braille rendering.
/// The line shape of an edge type: HNSW proximity and Physarum flow are
/// solid, declared relations (Original, Manual) are paired marks, and a
/// proposal (Hallucinated) is dotted, so the type reads without color.
[[nodiscard]] BrailleCanvas::LinePattern edge_pattern(core::EdgeType type) noexcept;

/// The legend for render output: each line shape and what it means.
[[nodiscard]] std::string render_legend();

/// A plain-text equivalent of the rendered view (spec v1.1 "Render
/// equivalent descriptions in plain text"): counts, relations by type with
/// their line shape, components, communities, the highest-degree nodes and
/// a list of up to `max_edges` edges, one per line, readable by a screen
/// reader. It states that canvas distance is not a measured distance.
[[nodiscard]] std::string describe_graph(const core::Graph &graph,
                                         const std::vector<uint32_t> &communities = {},
                                         std::size_t max_edges = 50);

[[nodiscard]] std::string render_graph(
    const core::Graph &graph,
    uint32_t canvas_w = 160,
    uint32_t canvas_h = 100,
    const std::vector<uint32_t> &communities = {},
    bool ansi_color = false,
    ForceLayoutParams params = {});

} // namespace apeiron::ui
