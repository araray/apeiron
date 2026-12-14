// src/viz/ReplayPanel.cpp
// ============================================================================
// Apeiron — ReplayPanel implementation (viz spec §5.5, phase 10 item 1)
// ============================================================================
//
// The ImGui-facing TU (the InspectorPanel/MapperPanel precedent): owns the
// pane window and converts the header's plain floats into ImGui calls.
// The timeline model, the merge primitive and the playhead frame math
// stay inline in the header; this TU only consumes them and never
// touches a snapshot — the app reads the state back and performs the
// reconstruction.
//
// One frame of pane layout:
//   - the transport row: the play/pause toggle, then the speed
//     selector (a combo over the presets below; speed is a multiplier
//     of real time — 8x crosses eight engine microseconds per real
//     one);
//   - the scrub slider: the normalized [0, 1] head over the [t0, t1]
//     span (time_at maps it back to µs; the slider stays float-precise
//     by working in span units, since engine uptimes exceed float's
//     exact integer range);
//   - the readout line: the current instant on the engine's clock and
//     the applied/total event split — index_at(time_at(head)), the
//     same split the app's reconstruction applies;
//   - an empty timeline draws the honest "no events recorded" state
//     and nothing else.
//
// The playhead advances before the widgets draw (advance, header), so
// the toggle/speed/slider always present the post-advance frame.
//
// ============================================================================

#include "apeiron/viz/ReplayPanel.hpp"

// imgui.h under the project's -Wconversion/-Wsign-conversion/-Wpedantic
// regime: wrap the include only (the MapperPanel.cpp precedent).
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

#include <cstdio>

namespace apeiron::viz {

namespace {

// The speed selector's items, wall pace up through time-lapse
// compressions that sweep a long computation in seconds.
constexpr float kSpeedPresets[] = {0.5f, 1.0f, 2.0f, 4.0f,
                                   8.0f,  30.0f, 120.0f};

/// "1.5 x"-style selector label for a speed multiplier.
void speed_label(char* out, std::size_t cap, float speed) {
    std::snprintf(out, cap, "%g x", static_cast<double>(speed));
}

} // namespace

void ReplayPanel::render(const ReplayTimeline& timeline,
                         ReplayPanelState& state, float origin_x,
                         float origin_y, float width, float height,
                         float dt_seconds) const
{
    // Pane rect: applied on first use only (the house pane pattern),
    // then the user owns the window.
    ImGui::SetNextWindowPos(ImVec2(origin_x, origin_y),
                             ImGuiCond_FirstUseEver);
    ImGui::SetNextWindowSize(ImVec2(width, height),
                             ImGuiCond_FirstUseEver);
    if (!ImGui::Begin("Replay", nullptr,
                      ImGuiWindowFlags_NoCollapse |
                          ImGuiWindowFlags_NoResize |
                          ImGuiWindowFlags_NoMove)) {
        ImGui::End();
        return;
    }

    // -- honest empty state: nothing was ever recorded ---------------------
    if (!state.history_note.empty()) {
        ImGui::TextWrapped("%s", state.history_note.c_str());
    }
    if (timeline.empty()) {
        if (state.history_note.empty()) ImGui::TextUnformatted("No events recorded.");
        ImGui::TextWrapped(
            "The replay timeline fills as a connected engine "
            "broadcasts event batches; drive a computation (PREDICT, "
            "PATHFIND, CONSISTENCY) to record one.");
        ImGui::End();
        return;
    }

    // One frame of playhead motion, then the widgets read the state.
    advance(state, timeline, dt_seconds);

    // -- transport row: play/pause + the speed selector -------------------
    if (ImGui::Button(state.playing ? "Pause" : "Play")) {
        state.playing = !state.playing;
    }
    ImGui::SameLine();
    char preview[64];
    speed_label(preview, sizeof preview, state.speed);
    if (ImGui::BeginCombo("Speed", preview)) {
        for (const float preset : kSpeedPresets) {
            char label[64];
            speed_label(label, sizeof label, preset);
            const bool selected = state.speed == preset;
            if (ImGui::Selectable(label, selected)) {
                state.speed = preset;
            }
            if (selected) {
                ImGui::SetItemDefaultFocus();
            }
        }
        ImGui::EndCombo();
    }

    // -- scrub slider: the normalized head over [t0, t1] ------------------
    ImGui::SliderFloat("Scrub", &state.t_normalized, 0.0f, 1.0f,
                       "%.3f");

    // -- readout: current instant + the applied/total event split --------
    const uint64_t now = timeline.time_at(state.t_normalized);
    const std::size_t applied = timeline.index_at(now);
    ImGui::Text("t = %llu us  |  %zu / %zu events applied",
                static_cast<unsigned long long>(now), applied,
                timeline.event_count());
    if (state.inferred_steps > 0) {
        ImGui::TextWrapped(
            "Partial reconstruction: %zu earlier value(s) are not in the window; "
            "those scores, labels and edge weights are shown as of the end (inferred).",
            state.inferred_steps);
    }

    ImGui::End();
}

} // namespace apeiron::viz
