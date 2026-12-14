// src/viz/Theme.cpp
// ============================================================================
// Apeiron — Viz theme system (viz spec §4.7)
// ============================================================================
//
// The three spec'd palettes plus apply_theme(), which layers a palette over
// the stock ImGui colors: the base style is picked by canvas luminance so
// the ~30 unnamed colors (slider grabs, resize grips, nav cursor, ...) stay
// in-family, then every palette field that has an ImGui slot today is
// assigned explicitly. plot_bg/plot_grid have no ImGui slot — they feed
// the ImPlot panels in the 9a wave; the graph fields feed GraphRenderer's
// theme plumbing when that lands.
//
// ============================================================================

#include "apeiron/viz/Theme.hpp"

#include <cstdint>
#include <string>

namespace {

/// sRGB hex color → ImVec4 (alpha defaults to opaque).
constexpr ImVec4 rgb(uint32_t hex, float alpha = 1.0f) {
    return ImVec4{
        static_cast<float>((hex >> 16) & 0xFFu) / 255.0f,
        static_cast<float>((hex >> 8) & 0xFFu) / 255.0f,
        static_cast<float>(hex & 0xFFu) / 255.0f,
        alpha};
}

/// Linear blend of two palette entries (t = 0 keeps `a`).
constexpr ImVec4 mix(const ImVec4& a, const ImVec4& b, float t) {
    return ImVec4{a.x + (b.x - a.x) * t, a.y + (b.y - a.y) * t,
                  a.z + (b.z - a.z) * t, a.w + (b.w - a.w) * t};
}

/// Same color, new alpha.
constexpr ImVec4 fade(const ImVec4& c, float alpha) {
    return ImVec4{c.x, c.y, c.z, alpha};
}

} // namespace

namespace apeiron::viz {

Theme dark_theme() {
    Theme t;
    t.name = "dark";
    // Window: dark navy canvas (§4.7: #0A0E1A), slightly lighter panels.
    t.background = rgb(0x0A0E1A);
    t.panel_bg   = rgb(0x14182A, 0.94f);
    t.text      = rgb(0xE8ECF5);
    t.text_dim  = rgb(0x8B93A7);
    t.border   = rgb(0x2A3148);
    // Graph: golden-ratio community fills live in the renderer; uncolored
    // fill, highlights, and the §4.1.2 edge color table.
    t.node_default     = rgb(0x8899B0);
    t.node_selected   = rgb(0xF5D76E);
    t.node_hovered    = rgb(0xFFFFFF, 0.35f);  // §4.1.1: semi-transparent halo
    t.edge_original     = rgb(0x808080);
    t.edge_hnsw         = rgb(0x5082FF);
    t.edge_hallucinated = rgb(0xFFA040);
    t.edge_physarum     = rgb(0x50DDDD);
    // Sheaf traffic light (§4.1.1 border encoding).
    t.sheaf_consistent = rgb(0x44BB66);
    t.sheaf_warning    = rgb(0xEECC44);
    t.sheaf_flagged    = rgb(0xE05555);
    // Persistence scatter (§4.3: blue = dim 0, red = dim 1).
    t.pers_dim0 = rgb(0x5082FF);
    t.pers_dim1 = rgb(0xE05555);
    // Plot chrome (ImPlot panels, 9a wave).
    t.plot_bg   = rgb(0x0D1220);
    t.plot_grid = rgb(0x232A42);
    return t;
}

Theme light_theme() {
    Theme t;
    t.name = "light";
    // Window: near-white canvas, dark ink.
    t.background = rgb(0xFBFBFD);
    t.panel_bg   = rgb(0xFFFFFF, 0.96f);
    t.text      = rgb(0x1B2130);
    t.text_dim  = rgb(0x5A6274);
    t.border   = rgb(0xC9CEDC);
    // Graph: same hues as dark, darkened for contrast on white.
    t.node_default     = rgb(0x6B7689);
    t.node_selected   = rgb(0xB8860B);
    t.node_hovered    = rgb(0x000000, 0.25f);
    t.edge_original     = rgb(0x808080);
    t.edge_hnsw         = rgb(0x2060C0);
    t.edge_hallucinated = rgb(0xD2691E);
    t.edge_physarum     = rgb(0x17999A);
    t.sheaf_consistent = rgb(0x2E8B57);
    t.sheaf_warning    = rgb(0xB8860B);
    t.sheaf_flagged    = rgb(0xC0392B);
    t.pers_dim0 = rgb(0x2060C0);
    t.pers_dim1 = rgb(0xC0392B);
    t.plot_bg   = rgb(0xF0F1F5);
    t.plot_grid = rgb(0xD8DCE6);
    return t;
}

Theme solarized_theme() {
    Theme t;
    t.name = "solarized";
    // Window: Solarized base3 canvas, base01 ink (Ethan Schoonover).
    t.background = rgb(0xFDF6E3);
    t.panel_bg   = rgb(0xEEE8D5, 0.96f);
    t.text      = rgb(0x586E75);
    t.text_dim  = rgb(0x839496);
    t.border   = rgb(0x93A1A1);
    // Graph: Solarized accents (yellow/orange/red/magenta/violet/blue/cyan/green).
    t.node_default     = rgb(0x657B83);
    t.node_selected   = rgb(0xB58900);
    t.node_hovered    = rgb(0x586E75, 0.30f);
    t.edge_original     = rgb(0x93A1A1);
    t.edge_hnsw         = rgb(0x268BD2);
    t.edge_hallucinated = rgb(0xCB4B16);
    t.edge_physarum     = rgb(0x2AA198);
    t.sheaf_consistent = rgb(0x859900);
    t.sheaf_warning    = rgb(0xB58900);
    t.sheaf_flagged    = rgb(0xDC322F);
    t.pers_dim0 = rgb(0x268BD2);
    t.pers_dim1 = rgb(0xDC322F);
    t.plot_bg   = rgb(0xEEE8D5);
    t.plot_grid = rgb(0xD6CEBD);
    return t;
}

Theme high_contrast_theme() {
    Theme t;
    t.name = "high-contrast";
    t.background = rgb(0x000000);
    t.panel_bg   = rgb(0x000000, 1.0f);
    t.text      = rgb(0xFFFFFF);
    t.text_dim  = rgb(0xE0E0E0);
    t.border   = rgb(0xFFFFFF);
    t.node_default     = rgb(0xFFFFFF);
    t.node_selected   = rgb(0xFFFF00);
    t.node_hovered    = rgb(0xFFFFFF, 0.5f);
    t.edge_original     = rgb(0xFFFFFF);
    t.edge_hnsw         = rgb(0x00FFFF);
    t.edge_hallucinated = rgb(0xFF00FF);
    t.edge_physarum     = rgb(0xFFFF00);
    t.sheaf_consistent = rgb(0x00FF00);
    t.sheaf_warning    = rgb(0xFFFF00);
    t.sheaf_flagged    = rgb(0xFF3030);
    t.pers_dim0 = rgb(0x00FFFF);
    t.pers_dim1 = rgb(0xFF00FF);
    t.plot_bg   = rgb(0x000000);
    t.plot_grid = rgb(0x808080);
    return t;
}

const Theme& theme_by_name(std::string_view name) {
    static const Theme dark = dark_theme();
    static const Theme light = light_theme();
    static const Theme solarized = solarized_theme();
    static const Theme high_contrast = high_contrast_theme();
    if (name == "high-contrast") return high_contrast;
    if (name == "light") return light;
    if (name == "solarized") return solarized;
    return dark;
}

void apply_theme(const Theme& theme) {
    ImGuiStyle& style = ImGui::GetStyle();

    // Stock ImGui base palette, picked by canvas luminance, so the colors
    // we do not name per-theme still fit (slider grabs, resize grips, ...).
    const float lum = 0.299f * theme.background.x + 0.587f * theme.background.y
                    + 0.114f * theme.background.z;
    if (lum > 0.5f) ImGui::StyleColorsLight(&style);
    else              ImGui::StyleColorsDark(&style);

    // Window polish for a data tool: subtle rounding, tighter padding.
    style.WindowRounding = 4.0f;
    style.FrameRounding = 3.0f;
    style.GrabRounding = 3.0f;
    style.WindowPadding = ImVec2(10.0f, 10.0f);
    style.FramePadding = ImVec2(6.0f, 4.0f);
    style.ItemSpacing = ImVec2(8.0f, 6.0f);

    // Named palette → style colors; shades stay in the theme's family.
    ImVec4* col = style.Colors;
    col[ImGuiCol_WindowBg]      = theme.panel_bg;
    col[ImGuiCol_ChildBg]       = fade(theme.panel_bg, 0.85f);
    col[ImGuiCol_PopupBg]        = fade(mix(theme.panel_bg, theme.background, 0.30f), 0.98f);
    col[ImGuiCol_Border]          = theme.border;
    col[ImGuiCol_BorderShadow]   = fade(theme.background, 0.0f);
    col[ImGuiCol_Text]            = theme.text;
    col[ImGuiCol_TextDisabled]    = theme.text_dim;
    col[ImGuiCol_TextLink]        = theme.edge_hnsw;
    col[ImGuiCol_TextSelectedBg]  = fade(theme.text, 0.30f);

    col[ImGuiCol_TitleBg]          = mix(theme.panel_bg, theme.background, 0.45f);
    col[ImGuiCol_TitleBgActive]    = mix(theme.panel_bg, theme.text, 0.12f);
    col[ImGuiCol_TitleBgCollapsed] = col[ImGuiCol_TitleBg];
    col[ImGuiCol_MenuBarBg]       = mix(theme.panel_bg, theme.background, 0.30f);

    col[ImGuiCol_FrameBg]        = mix(theme.panel_bg, theme.text, 0.10f);
    col[ImGuiCol_FrameBgHovered] = mix(theme.panel_bg, theme.text, 0.16f);
    col[ImGuiCol_FrameBgActive]  = mix(theme.panel_bg, theme.text, 0.22f);
    col[ImGuiCol_CheckMark]      = theme.text;

    col[ImGuiCol_Header]           = mix(theme.panel_bg, theme.text, 0.08f);
    col[ImGuiCol_HeaderHovered]    = mix(theme.panel_bg, theme.text, 0.14f);
    col[ImGuiCol_HeaderActive]     = mix(theme.panel_bg, theme.text, 0.20f);
    col[ImGuiCol_Separator]         = theme.border;
    col[ImGuiCol_SeparatorHovered] = mix(theme.border, theme.text, 0.25f);
    col[ImGuiCol_SeparatorActive]   = mix(theme.border, theme.text, 0.45f);

    col[ImGuiCol_TableHeaderBg]     = mix(theme.panel_bg, theme.text, 0.06f);
    col[ImGuiCol_TableBorderStrong] = theme.border;
    col[ImGuiCol_TableBorderLight]  = fade(theme.border, 0.60f);

    col[ImGuiCol_TabHovered]                = mix(theme.panel_bg, theme.text, 0.14f);
    col[ImGuiCol_Tab]                         = mix(theme.panel_bg, theme.background, 0.30f);
    col[ImGuiCol_TabSelected]                = mix(theme.panel_bg, theme.text, 0.10f);
    col[ImGuiCol_TabSelectedOverline]        = theme.edge_hnsw;
    col[ImGuiCol_TabDimmed]                  = mix(theme.panel_bg, theme.background, 0.45f);
    col[ImGuiCol_TabDimmedSelected]          = mix(theme.panel_bg, theme.text, 0.06f);
    col[ImGuiCol_TabDimmedSelectedOverline]  = fade(theme.edge_hnsw, 0.60f);

    // plot_bg / plot_grid have no ImGuiCol slot (the legacy plot colors are
    // line/histogram colors); ImPlot styling consumes them in the 9a wave.
}

} // namespace apeiron::viz
