// src/viz/Theme.cpp
// ============================================================================
// Apeiron — Viz dark theme baseline (viz spec §4.7; full theme system in 8d)
// ============================================================================

#include "apeiron/viz/Theme.hpp"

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

void apply_dark_theme() {
    ImGuiStyle& style = ImGui::GetStyle();
    ImGui::StyleColorsDark(&style);

    // Window polish for a data tool: subtle rounding, tighter padding.
    style.WindowRounding = 4.0f;
    style.FrameRounding = 3.0f;
    style.GrabRounding = 3.0f;
    style.WindowPadding = ImVec2(10.0f, 10.0f);
    style.FramePadding = ImVec2(6.0f, 4.0f);
    style.ItemSpacing = ImVec2(8.0f, 6.0f);

    // The graph canvas is the background: near-black so node colors pop.
    style.Colors[ImGuiCol_WindowBg] = ImVec4(0.07f, 0.07f, 0.09f, 1.00f);
    style.Colors[ImGuiCol_TitleBgActive] = ImVec4(0.16f, 0.16f, 0.22f, 1.00f);
}

} // namespace apeiron::viz
