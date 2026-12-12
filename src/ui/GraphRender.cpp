// src/ui/GraphRender.cpp
// ============================================================================
// Apeiron — GraphRender implementation (headless, no FTXUI)
// ============================================================================
//
// The shared draw_map() plus the standalone render_graph() entry point,
// split out of TuiApp.cpp so they live in the ftxui-free core layer
// (Shell's :render and `aprn render` must work with APEIRON_BUILD_TUI=OFF).
//
// ============================================================================

#include "apeiron/ui/GraphRender.hpp"

#include <algorithm>
#include <cstdint>

namespace apeiron::ui {

namespace {

// Node color: community palette, blended toward red for sheaf-inconsistent
// nodes (score above threshold).
Color node_color(uint32_t id, const std::vector<uint32_t> &communities,
                 const std::vector<float> &sheaf_scores,
                 float sheaf_threshold) {
  Color c = colors::kCyan;
  if (!communities.empty() && id < static_cast<uint32_t>(communities.size())) {
    c = community_color(communities[id]);
  }
  // Override with red tint for sheaf-inconsistent nodes
  if (!sheaf_scores.empty() &&
      id < static_cast<uint32_t>(sheaf_scores.size())) {
    if (sheaf_scores[id] > sheaf_threshold) {
      // Blend toward red proportional to how much over threshold
      float intensity = std::min(1.0f,
          (sheaf_scores[id] - sheaf_threshold) / sheaf_threshold);
      c.r = static_cast<uint8_t>(static_cast<float>(c.r) * (1.0f - intensity) +
                                  255.0f * intensity);
      c.g = static_cast<uint8_t>(static_cast<float>(c.g) * (1.0f - intensity) +
                                  60.0f * intensity);
      c.b = static_cast<uint8_t>(static_cast<float>(c.b) * (1.0f - intensity) +
                                  60.0f * intensity);
    }
  }
  return c;
}

} // namespace

void draw_map(BrailleCanvas &canvas, const core::Graph &graph,
             const std::vector<std::pair<uint32_t, uint32_t>> &pixels,
             uint32_t selected, const std::vector<uint32_t> &communities,
             const std::vector<float> &sheaf_scores, float sheaf_threshold,
             const std::vector<PulseEdge> &pulses) {
  const uint32_t n = graph.num_nodes();

  // Draw edges first (so nodes render on top)
  for (uint32_t u = 0; u < n; u++) {
    if (u >= pixels.size())
      break;
    for (const auto &e : graph.neighbors(u)) {
      if (e.target <= u)
        continue; // Draw each undirected edge once
      if (e.target >= pixels.size())
        continue;

      Color edge_color = colors::kGray;
      if (e.type == core::EdgeType::Hallucinated) {
        edge_color = Color{100, 100, 180}; // Dim blue for hallucinated
      } else if (e.type == core::EdgeType::Physarum) {
        edge_color = Color{180, 140, 60}; // Warm amber for Physarum paths
      } else if (e.type == core::EdgeType::Manual) {
        edge_color = Color{60, 170, 90}; // Green for manual curation links
      }

      canvas.draw_line(static_cast<int32_t>(pixels[u].first),
                       static_cast<int32_t>(pixels[u].second),
                       static_cast<int32_t>(pixels[e.target].first),
                       static_cast<int32_t>(pixels[e.target].second),
                       edge_color);
    }
  }

  // Pulse edges: bright white fading to warm as the life decays.
  for (const auto &p : pulses) {
    if (p.u >= pixels.size() || p.v >= pixels.size())
      continue;
    const float t = static_cast<float>(p.life) /
                   static_cast<float>(kPulseLife);
    Color pulse{255,
               static_cast<uint8_t>(255 - 140 * (1.0f - t)),
               static_cast<uint8_t>(255 - 180 * (1.0f - t))};
    canvas.draw_line(static_cast<int32_t>(pixels[p.u].first),
                   static_cast<int32_t>(pixels[p.u].second),
                   static_cast<int32_t>(pixels[p.v].first),
                   static_cast<int32_t>(pixels[p.v].second), pulse);
  }

  // Draw nodes
  for (uint32_t i = 0; i < n && i < static_cast<uint32_t>(pixels.size());
       i++) {
    const auto [px, py] = pixels[i];
    Color c = node_color(i, communities, sheaf_scores, sheaf_threshold);

    // Selected node gets a larger marker
    if (i == selected) {
      canvas.fill_circle(static_cast<int32_t>(px), static_cast<int32_t>(py), 3,
                         colors::kYellow);
    } else {
      // Small dot for regular nodes
      canvas.set(px, py, c);
      // If degree > 0, draw a 2-pixel dot
      if (graph.degree(i) > 2) {
        canvas.fill_circle(static_cast<int32_t>(px), static_cast<int32_t>(py),
                           1, c);
      }
    }
  }
}

std::string render_graph(const core::Graph &graph, uint32_t canvas_w,
                       uint32_t canvas_h,
                       const std::vector<uint32_t> &communities,
                       bool ansi_color, ForceLayoutParams params) {
  if (graph.num_nodes() == 0)
    return "";

  // Compute layout
  params.width = static_cast<float>(canvas_w);
  params.height = static_cast<float>(canvas_h);
  ForceLayout layout(params);
  layout.compute(graph);

  // Map to pixels
  auto pixels = layout.to_pixels(canvas_w, canvas_h, 4.0f);

  // Create canvas and draw via the shared implementation
  BrailleCanvas bcanvas(canvas_w, canvas_h);
  draw_map(bcanvas, graph, pixels, UINT32_MAX, communities, {}, 1.0f);

  return bcanvas.render_utf8(ansi_color);
}

} // namespace apeiron::ui
