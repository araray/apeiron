// src/viz/LensControls.cpp
// ============================================================================
// Apeiron — Lens Controls panel implementation (viz spec §4.1.5)
// ============================================================================
//
// The ImGui-facing TU: the panel window at the app-given rect, with the
// ForceLayoutParams sliders bound directly to the caller's params and
// the FR/BH reconciliation. The pure helpers (neighborhood_2hop, the
// state struct) stay in the header, so this TU holds only ImGui code.
//
// ============================================================================

#include "apeiron/viz/LensControls.hpp"

// imgui.h under the project's -Wconversion/-Wsign-conversion/-Wpedantic
// regime: wrap the include only (the GraphRenderer precedent).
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

bool draw_lens_controls(LensState& state,
                        apeiron::ui::ForceLayoutParams& params,
                        float x, float y, float w, float h) {
    bool relayout = false;

    ImGui::SetNextWindowPos(ImVec2(x, y), ImGuiCond_Always);
    ImGui::SetNextWindowSize(ImVec2(w, h), ImGuiCond_Always);
    if (!ImGui::Begin("Lens Controls", nullptr,
                      ImGuiWindowFlags_NoCollapse | ImGuiWindowFlags_NoResize |
                          ImGuiWindowFlags_NoMove)) {
        ImGui::End();
        return false;
    }

    // -- Algorithm: exact FR vs Barnes-Hut --------------------------------
    // The radio reflects theta (0 ⇔ exact FR) and each side writes its
    // canonical theta back into params — the same knob the [viz] keys
    // default_layout/layout_theta feed.
    if (ImGui::RadioButton("fruchterman_reingold",
                            params.barnes_hut_theta == 0.0)) {
        params.barnes_hut_theta = 0.0;
        state.params_dirty = true;
    }
    ImGui::SameLine();
    if (ImGui::RadioButton("barnes_hut",
                            params.barnes_hut_theta > 0.0)) {
        params.barnes_hut_theta = 0.8;
        state.params_dirty = true;
    }
    state.algorithm_barnes_hut = params.barnes_hut_theta > 0.0;

    // theta slider, disabled while exact FR runs. Bound through a float
    // scratch — the params field is double.
    float theta = static_cast<float>(params.barnes_hut_theta);
    ImGui::BeginDisabled(!state.algorithm_barnes_hut);
    if (ImGui::DragFloat("theta (0 = exact FR)", &theta, 0.01f, 0.0f,
                         1.5f)) {
        params.barnes_hut_theta = theta;
        state.params_dirty = true;
    }
    ImGui::EndDisabled();

    // -- Parameter sliders: bound directly to the params fields --------
    if (ImGui::DragFloat("repulsion (0 = auto)", &params.repulsion_k,
                          0.01f, 0.0f, 5.0f)) {
        state.params_dirty = true;
    }
    if (ImGui::DragFloat("gravity", &params.gravity, 0.01f, 0.0f, 5.0f)) {
        state.params_dirty = true;
    }
    if (ImGui::DragFloat("temperature (0 = auto)", &params.initial_temp,
                        0.05f, 0.0f, 50.0f)) {
        state.params_dirty = true;
    }
    if (ImGui::DragFloat("min temperature", &params.min_temp, 0.005f, 0.01f,
                        1.0f)) {
        state.params_dirty = true;
    }
    // iterations is uint32_t; DragInt speaks int* — same width, and the
    // 10–500 range keeps it positive (the ImGui idiom for unsigned).
    if (ImGui::DragInt("iterations",
                        reinterpret_cast<int*>(&params.iterations), 1.0f, 10,
                        500)) {
        state.params_dirty = true;
    }

    // -- Actions -----------------------------------------------------------
    if (ImGui::Button("Re-layout")) {
        relayout = true;
        // The params are about to run; the not-yet-run marker clears.
        state.params_dirty = false;
    }
    ImGui::SameLine();
    if (ImGui::Button("Reset")) {
        params = apeiron::ui::ForceLayoutParams{};
        state.params_dirty = true;
    }

    ImGui::End();
    return relayout;
}

} // namespace apeiron::viz
