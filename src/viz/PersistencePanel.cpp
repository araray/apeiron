// src/viz/PersistencePanel.cpp
// ============================================================================
// Apeiron — PersistencePanel implementation (viz spec §4.3, §5.4)
// ============================================================================
//
// The ImGui/ImPlot-facing TU: owns the pane window, the §4.3 diagram and
// barcode plots, and every widget, converting between the ImGui-free
// header's plain floats and ImVec2/ImPlotPoint at this boundary. The
// pure model decisions (distance parity, compute wrapper, filter, clamp,
// §5.4 highlight mapping, the two pickers) live inline in the header,
// shared with the GUI-less test suite; this TU only consumes them.
//
// Plot geometry notes (checked against the pinned ImPlot v0.16):
//   - Setup* calls precede the items (setup locks on the first item);
//     axis limits go in once (ImPlotCond_Once) so the user can pan/zoom
//     afterwards without the frame loop fighting back.
//   - v0.16 exposes no public pixels-per-unit query (the scale math is
//     internal), so the diagram's pick scale is derived from the public
//     GetPlotSize()/GetPlotLimits() ratio instead.
//   - PlotBars with ImPlotBarsFlags_Horizontal anchors every bar at
//     x=0 (the v0.16 RenderBarsH pairs (value, slot) with (0, slot)), so
//     a barcode bar renders [0, death]: exact for dimension-0 bars
//     (always born at 0), and dimension-1 bars carry their pre-birth
//     span visually. The pick window still ranks by [birth, death].
//   - Eternal bars have no +inf-plot diagram point; the barcode view
//     clamps them via barcode_death so they reach the plot's right edge.
//
// ============================================================================

#include "apeiron/viz/PersistencePanel.hpp"

// apeiron::ui::colors::kBlue/kRed (§4.3: dim 0 / dim 1) — the same
// palette the TUI barcodes use; BrailleCanvas is ImGui-free.
#include "apeiron/ui/BrailleCanvas.hpp"

// imgui.h + implot.h under the project's -Wconversion/
// -Wsign-conversion/-Wpedantic regime: wrap the includes only (the
// GraphRenderer.cpp precedent). Both headers sit inside one wrapper.
#if defined(__GNUC__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wconversion"
#pragma GCC diagnostic ignored "-Wsign-conversion"
#pragma GCC diagnostic ignored "-Wpedantic"
#endif
#include <imgui.h>
#include <implot.h>
#if defined(__GNUC__)
#pragma GCC diagnostic pop
#endif

#include <cstddef>
#include <vector>

namespace apeiron::viz {

namespace {

// §4.3 pick slop (pixels) and marker chrome for the two diagram series.
constexpr float kPickSlopPx   = 8.0f;
constexpr float kMarkerSize     = 5.0f;
constexpr float kMarkerWeight   = 1.5f;
// Barcode bar thickness, in y-slot units (80% of a slot; v0.16's bar_size
// parameter is in plot units, and the y axis counts slots).
constexpr double kBarSlotFraction = 0.8;

/// ui::Color → ImGui float color (the InspectorPanel.cpp conversion).
ImVec4 to_vec4(const apeiron::ui::Color& c) {
    return ImVec4(static_cast<float>(c.r) / 255.0f,
                 static_cast<float>(c.g) / 255.0f,
                 static_cast<float>(c.b) / 255.0f, 1.0f);
}

/// Longest finite persistence (the slider's ceiling); 0 when every bar is
/// eternal (the slider degrades to a dead 0..0 track).
float max_finite_persistence(
    const std::vector<systems::PersistenceInterval>& ivs) {
    float mx = 0.0f;
    for (const auto& iv : ivs) {
        if (iv.death != systems::kInfiniteBar) {
            mx = std::max(mx, iv.persistence());
        }
    }
    return mx;
}

/// The barcode's eternal-bar clamp: the max finite death, so eternal bars
/// render to the same right edge as the longest finite one. With no
/// finite death at all (an eternal-only barcode) the last birth anchors
/// it; a fully degenerate snapshot (no values) gets one nominal unit
/// so the bars stay visible at all.
float barcode_clamp(
    const std::vector<systems::PersistenceInterval>& ivs) {
    float clamp = 0.0f;
    bool finite_death = false;
    float max_birth = 0.0f;
    for (const auto& iv : ivs) {
        if (iv.death != systems::kInfiniteBar) {
            clamp = std::max(clamp, iv.death);
            finite_death = true;
        }
        max_birth = std::max(max_birth, iv.birth);
    }
    if (!finite_death) clamp = max_birth;
    if (clamp <= 0.0f) clamp = 1.0f;
    return clamp;
}

/// One dimension's point buffers. The diagram fills them with (birth,
/// death) points; the barcode with (clamped death, slot center) bars.
struct PlotSeries {
    std::vector<float> xs;
    std::vector<float> ys;
};

} // namespace

void PersistencePanel::render(const core::GraphSnapshot& snap,
                             float origin_x, float origin_y,
                             float width, float height) const {
    // Pane rect: applied on first use only (the 9a brief pins
    // ImGuiCond_FirstUseEver), then the user owns the window.
    ImGui::SetNextWindowPos(ImVec2(origin_x, origin_y),
                             ImGuiCond_FirstUseEver);
    ImGui::SetNextWindowSize(ImVec2(width, height),
                             ImGuiCond_FirstUseEver);
    if (!ImGui::Begin("Persistence", nullptr,
                      ImGuiWindowFlags_NoCollapse | ImGuiWindowFlags_NoResize |
                          ImGuiWindowFlags_NoMove)) {
        ImGui::End();
        return;
    }

    // -- honest empty state: nothing computed yet ----------------------------
    if (!computed_) {
        ImGui::TextUnformatted("No persistence data computed.");
        if (ImGui::Button("Compute from graph")) {
            report_ = compute_from_snapshot(snap);
            intervals_ = report_.intervals;
            computed_ = true;
            highlight_ = FeatureHighlight{};
        }
        ImGui::End();
        return;
    }

    // -- controls + honest count ----------------------------------------------
    const float slider_max = max_finite_persistence(intervals_);
    ImGui::SliderFloat("min persistence", &min_persistence_, 0.0f,
                       slider_max);
    ImGui::Checkbox("barcode view", &barcode_view_);
    std::size_t shown = 0;
    for (const auto& iv : intervals_) {
        if (passes_filter(iv, min_persistence_)) ++shown;
    }
    ImGui::Text("%zu intervals (%zu shown)", intervals_.size(), shown);
    // The status beside the count: a refused or truncated H1 is not an
    // empty barcode (spec TDA-01).
    if (report_.status != systems::HomologyStatus::Complete) {
        ImGui::TextWrapped("%s: %s", systems::homology_status_name(report_.status),
                           report_.status == systems::HomologyStatus::H1Refused
                               ? "H1 was not computed (H0 is exact); no H1 bar here "
                                 "means unknown, not absent"
                               : report_.detail.c_str());
    }

    const float remaining = ImGui::GetContentRegionAvail().y;
    if (remaining <= 1.0f) {
        ImGui::End();
        return;
    }

    // -- §4.3 diagram --------------------------------------------------------
    if (!barcode_view_) {
        // Points: the passing finite intervals (an eternal bar has no
        // +inf-plot point). compute_persistence returns (dim, birth)-
        // sorted intervals, so the per-dim buffers stay sorted too.
        PlotSeries dim0;
        PlotSeries dim1;
        float lo = 0.0f;
        float hi = 0.0f;
        bool any_point = false;
        for (const auto& iv : intervals_) {
            if (!passes_filter(iv, min_persistence_)) continue;
            if (iv.death == systems::kInfiniteBar) continue;
            PlotSeries& series =
                iv.dimension == 0 ? dim0 : dim1;
            series.xs.push_back(iv.birth);
            series.ys.push_back(iv.death);
            lo = std::min(lo, iv.birth);
            hi = std::max(hi, iv.death);
            any_point = true;
        }

        if (any_point &&
            ImPlot::BeginPlot("##persistence_diagram",
                               ImVec2(-1.0f, remaining))) {
            ImPlot::SetupAxes("birth", "death");
            ImPlot::SetupLegend(ImPlotLocation_NorthWest);
            // Data range +10% both sides (a square range keeps the
            // y=x diagonal true), applied once.
            if (hi <= lo) hi = lo + 1.0f;  // single-value cloud
            const float pad = 0.1f * (hi - lo);
            ImPlot::SetupAxesLimits(lo - pad, hi + pad, lo - pad, hi + pad,
                                   ImPlotCond_Once);

            // Pick scale: v0.16 has no public pixels-per-unit query, so
            // derive it from the plot rect and the axis ranges.
            const ImVec2 plot_px = ImPlot::GetPlotSize();
            const ImPlotRect limits = ImPlot::GetPlotLimits();
            const float scale_x =
                static_cast<float>(plot_px.x / limits.X.Size());
            const float scale_y =
                static_cast<float>(plot_px.y / limits.Y.Size());

            // The y=x reference diagonal, dimmed like the axis chrome.
            const ImVec4 dim_line =
                ImGui::GetStyle().Colors[ImGuiCol_TextDisabled];
            ImPlot::SetNextLineStyle(dim_line);
            const float diag_xs[2] = {lo - pad, hi + pad};
            const float diag_ys[2] = {lo - pad, hi + pad};
            ImPlot::PlotLine("##diagonal", diag_xs, diag_ys, 2);

            // §4.3: dim 0 blue circles, dim 1 red diamonds.
            const ImVec4 col0 = to_vec4(apeiron::ui::colors::kBlue);
            const ImVec4 col1 = to_vec4(apeiron::ui::colors::kRed);
            if (!dim0.xs.empty()) {
                ImPlot::SetNextLineStyle(col0);
                ImPlot::SetNextMarkerStyle(ImPlotMarker_Circle,
                                           kMarkerSize, col0, kMarkerWeight,
                                           col0);
                ImPlot::PlotScatter("dim 0", dim0.xs.data(), dim0.ys.data(),
                                    static_cast<int>(dim0.xs.size()));
            }
            if (!dim1.xs.empty()) {
                ImPlot::SetNextLineStyle(col1);
                ImPlot::SetNextMarkerStyle(ImPlotMarker_Diamond,
                                           kMarkerSize, col1, kMarkerWeight,
                                           col1);
                ImPlot::PlotScatter("dim 1", dim1.xs.data(), dim1.ys.data(),
                                    static_cast<int>(dim1.xs.size()));
            }

            // §5.4 link: a left click picks the nearest point; empty
            // space clears the highlight.
            if (ImPlot::IsPlotHovered() &&
                ImGui::IsMouseClicked(ImGuiMouseButton_Left)) {
                const ImPlotPoint mp = ImPlot::GetPlotMousePos();
                const std::size_t idx =
                    nearest_point(intervals_, min_persistence_,
                                   static_cast<float>(mp.x),
                                   static_cast<float>(mp.y), scale_x,
                                   scale_y, kPickSlopPx);
                highlight_ =
                    idx == npos
                        ? FeatureHighlight{}
                        : highlight_from_interval(snap, intervals_[idx]);
            }
            ImPlot::EndPlot();
        }
        if (!any_point) {
            ImGui::TextUnformatted(
                "(no plottable points — every bar is eternal)");
        }
        ImGui::End();
        return;
    }

    // -- §4.3 barcode --------------------------------------------------------
    {
        // One slot per passing interval, in the (dimension, birth) order
        // compute_persistence returned; bars anchor at x=0 (v0.16
        // RenderBarsH), reaching barcode_death — the clamp sends
        // eternal bars to the plot's right edge.
        const float clamp = barcode_clamp(intervals_);
        PlotSeries dim0;
        PlotSeries dim1;
        std::size_t slot = 0;
        for (const auto& iv : intervals_) {
            if (!passes_filter(iv, min_persistence_)) continue;
            PlotSeries& series = iv.dimension == 0 ? dim0 : dim1;
            series.xs.push_back(barcode_death(iv, clamp));
            series.ys.push_back(static_cast<float>(slot) + 0.5f);
            ++slot;
        }

        if (slot > 0 &&
            ImPlot::BeginPlot("##persistence_barcode",
                               ImVec2(-1.0f, remaining))) {
            ImPlot::SetupAxes("filtration", "bar");
            ImPlot::SetupLegend(ImPlotLocation_NorthWest);
            const float n_slots = static_cast<float>(slot);
            const float x_pad = 0.1f * clamp;
            ImPlot::SetupAxesLimits(0.0f, clamp + x_pad, 0.0f, n_slots,
                                   ImPlotCond_Once);

            const ImVec4 col0 = to_vec4(apeiron::ui::colors::kBlue);
            const ImVec4 col1 = to_vec4(apeiron::ui::colors::kRed);
            if (!dim0.xs.empty()) {
                ImPlot::SetNextLineStyle(col0);
                ImPlot::SetNextFillStyle(col0, 0.85f);
                ImPlot::PlotBars("dim 0", dim0.xs.data(), dim0.ys.data(),
                                static_cast<int>(dim0.xs.size()),
                                kBarSlotFraction,
                                ImPlotBarsFlags_Horizontal);
            }
            if (!dim1.xs.empty()) {
                ImPlot::SetNextLineStyle(col1);
                ImPlot::SetNextFillStyle(col1, 0.85f);
                ImPlot::PlotBars("dim 1", dim1.xs.data(), dim1.ys.data(),
                                static_cast<int>(dim1.xs.size()),
                                kBarSlotFraction,
                                ImPlotBarsFlags_Horizontal);
            }

            // §5.4 link: mixed pick space by construction — mx in the
            // x axis's own (filtration) units, my in pixels below the
            // plot-area top, slots (k + 0.5) * slot_h_px.
            if (ImPlot::IsPlotHovered() &&
                ImGui::IsMouseClicked(ImGuiMouseButton_Left)) {
                const ImPlotPoint mp = ImPlot::GetPlotMousePos();
                const float my_px =
                    ImGui::GetMousePos().y - ImPlot::GetPlotPos().y;
                const float slot_h_px =
                    ImPlot::GetPlotSize().y / n_slots;
                const std::size_t idx =
                    nearest_barcode_bar(intervals_, min_persistence_,
                                         static_cast<float>(mp.x), my_px,
                                         slot_h_px, kPickSlopPx, clamp);
                highlight_ =
                    idx == npos
                        ? FeatureHighlight{}
                        : highlight_from_interval(snap, intervals_[idx]);
            }
            ImPlot::EndPlot();
        }
        if (slot == 0) {
            ImGui::TextUnformatted("(no bars pass the filter)");
        }
    }

    ImGui::End();
}

} // namespace apeiron::viz
