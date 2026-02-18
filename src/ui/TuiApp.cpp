// src/ui/TuiApp.cpp
// ============================================================================
// Apeiron — TuiApp Implementation
// ============================================================================

#include "apeiron/ui/TuiApp.hpp"

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <sstream>

// FTXUI headers — only needed in this .cpp
#include <ftxui/component/component.hpp>
#include <ftxui/component/screen_interactive.hpp>
#include <ftxui/dom/canvas.hpp>
#include <ftxui/dom/elements.hpp>

namespace apeiron::ui {

// ============================================================================
// Impl (pimpl)
// ============================================================================

struct TuiApp::Impl {
  // --- Data ---
  const core::Graph *graph = nullptr;
  std::vector<uint32_t> communities;
  std::vector<float> sheaf_scores;
  float sheaf_threshold = 1.0f;
  CommandHandler command_handler;
  NodeInfoResolver node_info_resolver;

  // --- Layout ---
  ForceLayout layout;
  ForceLayoutParams layout_params;
  bool layout_dirty = true;

  // --- UI state ---
  uint32_t selected = UINT32_MAX;
  std::string command_input;
  std::string command_output;
  std::vector<std::string> command_history;

  // --- Rendering cache ---
  mutable BrailleCanvas canvas{160, 100}; // Default; resized on render

  // --- Methods ---
  void recompute_layout();
  void render_to_canvas(uint32_t w_px, uint32_t h_px) const;
  NodeInfo resolve_node(uint32_t id) const;
  Color node_color(uint32_t id) const;
};

// ---- Layout ----------------------------------------------------------------

void TuiApp::Impl::recompute_layout() {
  if (!graph || graph->num_nodes() == 0)
    return;

  layout_params.width = 200.0f;
  layout_params.height = 200.0f;
  layout.set_params(layout_params);
  layout.compute(*graph);
  layout_dirty = false;
}

// ---- Rendering to BrailleCanvas --------------------------------------------

Color TuiApp::Impl::node_color(uint32_t id) const {
  Color c = colors::kCyan;
  if (!communities.empty() && id < static_cast<uint32_t>(communities.size())) {
    c = community_color(communities[id]);
  }
  // Override with red tint for sheaf-inconsistent nodes
  if (!sheaf_scores.empty() && id < static_cast<uint32_t>(sheaf_scores.size())) {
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

void TuiApp::Impl::render_to_canvas(uint32_t w_px, uint32_t h_px) const {
  // Resize canvas if needed
  if (canvas.width() != w_px || canvas.height() != h_px) {
    canvas = BrailleCanvas(w_px, h_px);
  } else {
    canvas.clear();
  }

  if (!graph || graph->num_nodes() == 0)
    return;
  if (layout.positions().empty())
    return;

  // Map layout positions to pixel coordinates
  auto pixels = layout.to_pixels(w_px, h_px, 4.0f);
  const uint32_t n = graph->num_nodes();

  // Draw edges first (so nodes render on top)
  for (uint32_t u = 0; u < n; u++) {
    if (u >= pixels.size())
      break;
    for (const auto &e : graph->neighbors(u)) {
      if (e.target <= u)
        continue; // Draw each undirected edge once
      if (e.target >= pixels.size())
        continue;

      Color edge_color = colors::kGray;
      if (e.type == core::EdgeType::Hallucinated) {
        edge_color = Color{100, 100, 180}; // Dim blue for hallucinated
      } else if (e.type == core::EdgeType::Physarum) {
        edge_color = Color{180, 140, 60}; // Warm amber for Physarum paths
      }

      canvas.draw_line(static_cast<int32_t>(pixels[u].first),
                       static_cast<int32_t>(pixels[u].second),
                       static_cast<int32_t>(pixels[e.target].first),
                       static_cast<int32_t>(pixels[e.target].second),
                       edge_color);
    }
  }

  // Draw nodes
  for (uint32_t i = 0; i < n && i < static_cast<uint32_t>(pixels.size()); i++) {
    const auto [px, py] = pixels[i];
    Color c = node_color(i);

    // Selected node gets a larger marker
    if (i == selected) {
      canvas.fill_circle(static_cast<int32_t>(px), static_cast<int32_t>(py), 3,
                         colors::kYellow);
    } else {
      // Small dot for regular nodes
      canvas.set(px, py, c);
      // If degree > 0, draw a 2-pixel dot
      if (graph->degree(i) > 2) {
        canvas.fill_circle(static_cast<int32_t>(px), static_cast<int32_t>(py),
                           1, c);
      }
    }
  }
}

// ---- Node info resolution --------------------------------------------------

NodeInfo TuiApp::Impl::resolve_node(uint32_t id) const {
  if (node_info_resolver) {
    return node_info_resolver(id);
  }

  // Default: basic info from graph
  NodeInfo info;
  info.node_id = id;
  if (graph && id < graph->num_nodes()) {
    info.entity_id = graph->node_entity(id);
    info.degree = graph->degree(id);
    info.label = "Node " + std::to_string(id);

    if (!communities.empty() &&
        id < static_cast<uint32_t>(communities.size())) {
      info.community_id = communities[id];
    }

    // Populate sheaf consistency score
    if (!sheaf_scores.empty() &&
        id < static_cast<uint32_t>(sheaf_scores.size())) {
      info.sheaf_score = sheaf_scores[id];
    }

    // Collect hallucinated links
    for (const auto &e : graph->neighbors(id)) {
      if (e.type == core::EdgeType::Hallucinated) {
        info.hallucinated_links.push_back(e.target);
      }
    }
  }
  return info;
}

// ============================================================================
// TuiApp — public interface
// ============================================================================

TuiApp::TuiApp() : impl_(std::make_unique<Impl>()) {}
TuiApp::~TuiApp() = default;
TuiApp::TuiApp(TuiApp &&) noexcept = default;
TuiApp &TuiApp::operator=(TuiApp &&) noexcept = default;

// ---- Data binding ----------------------------------------------------------

void TuiApp::set_graph(const core::Graph &graph) {
  impl_->graph = &graph;
  impl_->layout_dirty = true;
  impl_->selected = UINT32_MAX;
  relayout();
}

void TuiApp::set_communities(std::vector<uint32_t> communities) {
  impl_->communities = std::move(communities);
}

void TuiApp::set_sheaf_scores(std::vector<float> scores, float threshold) {
  impl_->sheaf_scores = std::move(scores);
  impl_->sheaf_threshold = threshold;
}

void TuiApp::set_command_handler(CommandHandler handler) {
  impl_->command_handler = std::move(handler);
}

void TuiApp::set_node_info_resolver(NodeInfoResolver resolver) {
  impl_->node_info_resolver = std::move(resolver);
}

// ---- Layout ----------------------------------------------------------------

void TuiApp::set_layout_params(ForceLayoutParams params) {
  impl_->layout_params = params;
  impl_->layout_dirty = true;
}

void TuiApp::relayout() { impl_->recompute_layout(); }

// ---- State -----------------------------------------------------------------

uint32_t TuiApp::selected_node() const noexcept { return impl_->selected; }

void TuiApp::select_node(uint32_t node_id) { impl_->selected = node_id; }

const std::vector<NodePos> &TuiApp::node_positions() const {
  return impl_->layout.positions();
}

// ---- Headless rendering ----------------------------------------------------

std::string TuiApp::render_frame(uint32_t canvas_w_chars,
                                 uint32_t canvas_h_chars) const {
  const uint32_t w_px = canvas_w_chars * 2;
  const uint32_t h_px = canvas_h_chars * 4;
  if (impl_->layout_dirty) {
    const_cast<Impl *>(impl_.get())->recompute_layout();
  }
  impl_->render_to_canvas(w_px, h_px);
  return impl_->canvas.render_utf8(true);
}

// ---- FTXUI interactive run -------------------------------------------------

void TuiApp::run() {
  using namespace ftxui;

  auto screen = ScreenInteractive::Fullscreen();

  // --- Lens pane: layout parameters ---
  int lens_iterations = static_cast<int>(impl_->layout_params.iterations);
  auto lens_slider = Slider("Iterations:", &lens_iterations, 10, 500, 10);

  int lens_gravity = static_cast<int>(impl_->layout_params.gravity * 100.0f);
  auto gravity_slider = Slider("Gravity:", &lens_gravity, 0, 300, 10);

  // Relayout button
  auto relayout_btn = Button("Re-layout", [this, &lens_iterations,
                                           &lens_gravity] {
    impl_->layout_params.iterations = static_cast<uint32_t>(lens_iterations);
    impl_->layout_params.gravity = static_cast<float>(lens_gravity) / 100.0f;
    impl_->layout_dirty = true;
    relayout();
  });

  auto lens_container = Container::Vertical({
      lens_slider,
      gravity_slider,
      relayout_btn,
  });

  // --- Command pane ---
  std::string cmd_input;
  auto cmd_component = Input(&cmd_input, "Enter command...");

  auto cmd_container = Container::Horizontal({
      cmd_component,
  });

  // --- Main component tree ---
  auto main_container = Container::Vertical({
      Container::Horizontal({
          lens_container,
          cmd_container, // For focus management
      }),
  });

  // Handle command submission
  auto cmd_with_handler = CatchEvent(main_container, [&](Event event) -> bool {
    // Enter key in command input
    if (event == Event::Return && !cmd_input.empty()) {
      std::string response;
      if (impl_->command_handler) {
        response = impl_->command_handler(cmd_input);
      } else {
        response = "Unknown command: " + cmd_input;
      }
      impl_->command_history.push_back("> " + cmd_input);
      impl_->command_history.push_back(response);
      cmd_input.clear();
      return true;
    }

    // 'q' to quit (when not in input)
    if (event == Event::Character('q')) {
      screen.Exit();
      return true;
    }

    // Arrow keys for node navigation
    if (event == Event::ArrowRight || event == Event::ArrowDown) {
      if (impl_->graph && impl_->graph->num_nodes() > 0) {
        if (impl_->selected == UINT32_MAX) {
          impl_->selected = 0;
        } else {
          impl_->selected = (impl_->selected + 1) % impl_->graph->num_nodes();
        }
      }
      return true;
    }
    if (event == Event::ArrowLeft || event == Event::ArrowUp) {
      if (impl_->graph && impl_->graph->num_nodes() > 0) {
        if (impl_->selected == UINT32_MAX) {
          impl_->selected = impl_->graph->num_nodes() - 1;
        } else if (impl_->selected == 0) {
          impl_->selected = impl_->graph->num_nodes() - 1;
        } else {
          impl_->selected--;
        }
      }
      return true;
    }

    return false;
  });

  // --- Renderer ---
  auto renderer = Renderer(cmd_with_handler, [&]() -> Element {
    // Ensure layout is computed
    if (impl_->layout_dirty) {
      impl_->recompute_layout();
    }

    // --- Map pane: Braille canvas via ftxui::Canvas ---
    // We use FTXUI's Canvas element for direct pixel drawing.
    auto map_element = canvas([this](Canvas &c) {
      const uint32_t w = static_cast<uint32_t>(c.width());
      const uint32_t h = static_cast<uint32_t>(c.height());

      if (!impl_->graph || impl_->graph->num_nodes() == 0)
        return;

      // Map layout positions to canvas pixels
      auto pixels = impl_->layout.to_pixels(w, h, 4.0f);
      const uint32_t n = impl_->graph->num_nodes();

      // Draw edges
      for (uint32_t u = 0; u < n; u++) {
        if (u >= pixels.size())
          break;
        for (const auto &e : impl_->graph->neighbors(u)) {
          if (e.target <= u)
            continue;
          if (e.target >= pixels.size())
            continue;

          auto [x0, y0] = pixels[u];
          auto [x1, y1] = pixels[e.target];

          ftxui::Color line_color;
          if (e.type == core::EdgeType::Hallucinated) {
            line_color = ftxui::Color::RGB(100, 100, 180);
          } else if (e.type == core::EdgeType::Physarum) {
            line_color = ftxui::Color::RGB(180, 140, 60);
          } else {
            line_color = ftxui::Color::RGB(80, 80, 80);
          }

          c.DrawPointLine(static_cast<int>(x0), static_cast<int>(y0),
                          static_cast<int>(x1), static_cast<int>(y1),
                          line_color);
        }
      }

      // Draw nodes
      for (uint32_t i = 0; i < n && i < static_cast<uint32_t>(pixels.size());
           i++) {
        auto [px, py] = pixels[i];
        auto nc = impl_->node_color(i);
        ftxui::Color node_color_ftx = ftxui::Color::RGB(nc.r, nc.g, nc.b);

        if (i == impl_->selected) {
          // Highlighted selected node
          c.DrawPointCircleFilled(static_cast<int>(px), static_cast<int>(py), 3,
                                  ftxui::Color::Yellow);
        } else {
          c.DrawPoint(static_cast<int>(px), static_cast<int>(py), true,
                      node_color_ftx);
        }
      }
    });

    // --- Lens pane ---
    auto lens_pane =
        vbox(text("◆ LENS") | bold | color(ftxui::Color::Cyan), separator(),
             lens_container->Render(), separator(),
             text("Nodes: " +
                  std::to_string(impl_->graph ? impl_->graph->num_nodes() : 0)),
             text("Edges: " + std::to_string(impl_->graph
                                                 ? impl_->graph->num_edges() / 2
                                                 : 0)),
             text("Temp:  " + std::to_string(static_cast<int>(
                                  impl_->layout.temperature())))) |
        border | size(WIDTH, EQUAL, 22);

    // --- Inspector pane ---
    Elements inspector_lines;
    inspector_lines.push_back(text("◆ INSPECTOR") | bold |
                              color(ftxui::Color::Cyan));
    inspector_lines.push_back(separator());

    if (impl_->selected != UINT32_MAX && impl_->graph &&
        impl_->selected < impl_->graph->num_nodes()) {
      auto info = impl_->resolve_node(impl_->selected);
      inspector_lines.push_back(text("ID:    " + std::to_string(info.node_id)));
      inspector_lines.push_back(text("Label: " + info.label));
      inspector_lines.push_back(text("Deg:   " + std::to_string(info.degree)));
      inspector_lines.push_back(
          text("Comm:  " + std::to_string(info.community_id)));
      // Show sheaf consistency score with visual flagging
      if (info.sheaf_score > 0.0f) {
        std::ostringstream ss;
        ss << std::fixed << std::setprecision(3) << info.sheaf_score;
        auto score_text = text("Sheaf: " + ss.str());
        if (!impl_->sheaf_scores.empty() &&
            info.sheaf_score > impl_->sheaf_threshold) {
          inspector_lines.push_back(
              score_text | color(ftxui::Color::Red) | bold);
          inspector_lines.push_back(
              text("  ⚠ INCONSISTENT") | color(ftxui::Color::Red));
        } else {
          inspector_lines.push_back(
              score_text | color(ftxui::Color::GreenLight));
        }
      }
      if (!info.hallucinated_links.empty()) {
        inspector_lines.push_back(separator());
        inspector_lines.push_back(
            text("CH Links: " +
                 std::to_string(info.hallucinated_links.size())) |
            color(ftxui::Color::BlueLight));
        for (auto hl : info.hallucinated_links) {
          inspector_lines.push_back(text("  → " + std::to_string(hl)));
        }
      }
    } else {
      inspector_lines.push_back(text("No node selected"));
      inspector_lines.push_back(text("Use ←→ to navigate"));
    }

    auto inspector_pane =
        vbox(std::move(inspector_lines)) | border | size(WIDTH, EQUAL, 24);

    // --- Command pane ---
    Elements cmd_lines;
    cmd_lines.push_back(text("◆ COMMAND") | bold | color(ftxui::Color::Cyan));
    // Show recent history (last 4 lines)
    const auto &hist = impl_->command_history;
    size_t start = hist.size() > 4 ? hist.size() - 4 : 0;
    for (size_t i = start; i < hist.size(); i++) {
      cmd_lines.push_back(text(hist[i]) | dim);
    }
    cmd_lines.push_back(hbox(text("> "), cmd_component->Render()));

    auto command_pane =
        vbox(std::move(cmd_lines)) | border | size(HEIGHT, EQUAL, 6);

    // --- Compose dashboard ---
    return vbox(hbox(lens_pane, map_element | flex | border, inspector_pane) |
                    flex,
                command_pane,
                text(" q:quit  ←→:select  Enter:run command ") | dim | center);
  });

  screen.Loop(renderer);
}

// ============================================================================
// Standalone rendering (no FTXUI event loop)
// ============================================================================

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

  // Create canvas
  BrailleCanvas bcanvas(canvas_w, canvas_h);
  const uint32_t n = graph.num_nodes();

  // Draw edges
  for (uint32_t u = 0; u < n; u++) {
    if (u >= pixels.size())
      break;
    for (const auto &e : graph.neighbors(u)) {
      if (e.target <= u)
        continue;
      if (e.target >= pixels.size())
        continue;

      Color edge_color = colors::kGray;
      if (e.type == core::EdgeType::Hallucinated) {
        edge_color = Color{100, 100, 180};
      } else if (e.type == core::EdgeType::Physarum) {
        edge_color = Color{180, 140, 60};
      }

      bcanvas.draw_line(static_cast<int32_t>(pixels[u].first),
                        static_cast<int32_t>(pixels[u].second),
                        static_cast<int32_t>(pixels[e.target].first),
                        static_cast<int32_t>(pixels[e.target].second),
                        edge_color);
    }
  }

  // Draw nodes
  for (uint32_t i = 0; i < n && i < static_cast<uint32_t>(pixels.size()); i++) {
    Color c = colors::kCyan;
    if (!communities.empty() && i < static_cast<uint32_t>(communities.size())) {
      c = community_color(communities[i]);
    }
    bcanvas.set(pixels[i].first, pixels[i].second, c);
  }

  return bcanvas.render_utf8(ansi_color);
}

} // namespace apeiron::ui
