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
// The header has two halves (11-bh, §4.7 persistence polish):
//   - theme_state_path()/save_theme()/load_theme() above — GUI-less,
//     header-inline sidecar helpers the always-built test suite reaches
//     in every tree (plain ofstream, never confy).
//   - the palette section below — compiled only where the viz layer is
//     (APEIRON_HAS_VIZ): it includes <imgui.h> for ImVec4 under the
//     project's warning-pragma pattern, and only apeiron_viz TUs and
//     its link consumers see it.
//
// ============================================================================

#pragma once

#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <optional>
#include <string>
#include <string_view>

namespace apeiron::viz {

// ---- Theme-state persistence (§4.7 polish) — GUI-less ----------------------
//
// The viz app remembers the cycled theme across runs in a sidecar next
// to the loaded config. These helpers are deliberately GUI-less and
// header-inline (the InspectorPanel precedent): Theme.cpp rides the
// imgui-gated apeiron_viz layer, which the always-built test binary
// never links, so the palette section below compiles only where the viz
// layer is (APEIRON_HAS_VIZ — the GraphExport/APEIRON_HAS_STB_IMAGE_WRITE
// precedent) while these run in every tree. Plain ofstream only: the
// sidecar is ours, so it never goes through confy.

/// Path of the theme sidecar: <config-dir>/apron-viz-state.toml next to
/// the loaded `config_path`, or ~/.config/aprn/apron-viz-state.toml when
/// no config file is in play (empty config_path). The sidecar's parent
/// directory is created as needed so the returned path is writable;
/// with $HOME unset the fallback is the current directory.
[[nodiscard]] inline std::string theme_state_path(
    const std::string& config_path = {}) {
  namespace fs = std::filesystem;
  std::string dir;
  if (!config_path.empty()) {
    dir = fs::path(config_path).parent_path().string();
  } else {
    const char* home = std::getenv("HOME");
    if (home != nullptr && home[0] != '\0')
      dir = (fs::path(home) / ".config" / "aprn").string();
  }
  if (dir.empty())
    return "apron-viz-state.toml";
  std::error_code ec;
  fs::create_directories(fs::path(dir), ec);  // best effort
  return (fs::path(dir) / "apron-viz-state.toml").string();
}

/// Persist the theme selection as '[viz]\ntheme = "<name>"\n' (plain
/// ofstream, no confy). Returns false when the write fails (missing
/// parent directory, unwritable path) — the honest-false refusal.
[[nodiscard]] inline bool save_theme(const std::string& path,
                                   std::string_view name) {
  std::ofstream out(path);
  if (!out)
    return false;
  out << "[viz]\ntheme = \"" << name << "\"\n";
  out.flush();
  return static_cast<bool>(out);
}

/// Load the persisted theme name. nullopt when the file is absent,
/// unreadable, or carries no parseable `theme` key under [viz]. The
/// line parse is tolerant — arbitrary whitespace, CRLF, #/; comments,
/// quoted (single or double) or bare values — and the first [viz]
/// `theme` key with a non-empty value wins. A `theme` key outside
/// [viz] does not count: the sidecar format is ours.
[[nodiscard]] inline std::optional<std::string> load_theme(
    const std::string& path) {
  std::ifstream in(path);
  if (!in)
    return std::nullopt;

  const auto trim = [](std::string_view s) {
    while (!s.empty() &&
           (s.front() == ' ' || s.front() == '\t' || s.front() == '\r'))
      s.remove_prefix(1);
    while (!s.empty() &&
           (s.back() == ' ' || s.back() == '\t' || s.back() == '\r'))
      s.remove_suffix(1);
    return std::string(s);
  };

  bool in_viz = false;
  std::string line;
  while (std::getline(in, line)) {
    const std::string t = trim(line);
    if (t.empty() || t.front() == '#' || t.front() == ';')
      continue;  // Blank or comment
    if (t.front() == '[') {
      const auto close = t.find(']');
      in_viz = close != std::string::npos &&
              trim(t.substr(1, close - 1)) == "viz";
      continue;  // Section switch
    }
    const auto eq = t.find('=');
    if (!in_viz || eq == std::string::npos || eq == 0)
      continue;  // Not a key/value line, or not in [viz]
    if (trim(t.substr(0, eq)) != "theme")
      continue;
    std::string value = trim(t.substr(eq + 1));
    if (!value.empty() && (value.front() == '"' || value.front() == '\'')) {
      const char quote = value.front();
      const auto endq = value.find(quote, 1);
      if (endq == std::string::npos)
        return std::nullopt;  // Unterminated quote: garbage
      value = value.substr(1, endq - 1);
    } else {
      const auto cut = value.find_first_of("#;");
      if (cut != std::string::npos)
        value.resize(cut);  // Bare value: drop a trailing comment
    }
    value = trim(value);
    if (!value.empty())
      return value;
  }
  return std::nullopt;
}

} // namespace apeiron::viz

// ---- Palette section (§4.7) — viz layer only -------------------------------
#if defined(APEIRON_HAS_VIZ)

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
inline constexpr const char* kThemeNames[] = {"dark", "light", "solarized", "high-contrast"};
inline constexpr int kThemeCount = 4;

[[nodiscard]] Theme dark_theme();    // Default (§4.7: #0A0E1A canvas)
[[nodiscard]] Theme light_theme();
/// Black canvas, white text and fully saturated, mutually distinct edge and
/// status colors (spec v1.1 "Offer high contrast").
[[nodiscard]] Theme high_contrast_theme();
[[nodiscard]] Theme solarized_theme();

/// Palette lookup by [viz] theme key; unknown names fall back to dark.
[[nodiscard]] const Theme& theme_by_name(std::string_view name);

/// Push a palette into the ImGui style (colors + window polish).
void apply_theme(const Theme& theme);

} // namespace apeiron::viz

#endif // APEIRON_HAS_VIZ
