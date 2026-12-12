// include/apeiron/viz/Theme.hpp
// ============================================================================
// Apeiron — Viz theme system (viz spec §4.7)
// ============================================================================
//
// A Theme is a named palette covering the ImGui chrome (canvas background,
// panels, text, borders), the graph canvas (uncolored node fill, selection
// and hover highlights, the §4.1.2 edge-type colors), the sheaf traffic
// light, the persistence scatter colors and plot chrome.
//
// apply_theme() pushes a palette into the ImGui style. The graph fields
// (node_*/edge_*/sheaf_*/pers_*) feed GraphRenderer when it grows theme
// plumbing, and plot_bg/plot_grid feed the ImPlot panels (9a wave); they
// ride the struct so every consumer shares one palette source.
//
// The header includes <imgui.h> for ImVec4 under the project's warning
// pragma pattern; it is a viz-layer header included only by viz TUs.
//
// ============================================================================

#pragma once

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

#include <string>
#include <string_view>

namespace apeiron::viz {

/// Named color palette (viz spec §4.7).
struct Theme {
    std::string name;

    // Window
    ImVec4 background;         // Canvas background
    ImVec4 panel_bg;           // Panel background
    ImVec4 text;               // Primary text
    ImVec4 text_dim;           // Secondary/dimmed text
    ImVec4 border;              // Panel borders

    // Graph
    ImVec4 node_default;        // Uncolored node fill
    ImVec4 node_selected;      // Selection highlight
    ImVec4 node_hovered;       // Hover halo
    ImVec4 edge_original;       // Original edges (§4.1.2 gray)
    ImVec4 edge_hnsw;           // HNSW edges (§4.1.2 blue)
    ImVec4 edge_hallucinated;  // CH edges (§4.1.2 orange, dashed)
    ImVec4 edge_physarum;      // Physarum edges (§4.1.2 cyan)

    // Sheaf
    ImVec4 sheaf_consistent;   // Green
    ImVec4 sheaf_warning;      // Yellow
    ImVec4 sheaf_flagged;      // Red

    // Persistence
    ImVec4 pers_dim0;          // Dim 0 color
    ImVec4 pers_dim1;          // Dim 1 color

    // Charts
    ImVec4 plot_bg;            // Plot background
    ImVec4 plot_grid;          // Grid lines
};

/// Built-in theme names, in cycle order (§4.7: "selectable at runtime").
inline constexpr const char* kThemeNames[] = {"dark", "light", "solarized"};
inline constexpr int kThemeCount = 3;

[[nodiscard]] Theme dark_theme();    // Default (§4.7: #0A0E1A canvas)
[[nodiscard]] Theme light_theme();
[[nodiscard]] Theme solarized_theme();

/// Palette lookup by [viz] theme key; unknown names fall back to dark.
[[nodiscard]] const Theme& theme_by_name(std::string_view name);

/// Push a palette into the ImGui style (colors + window polish).
void apply_theme(const Theme& theme);

} // namespace apeiron::viz
