// src/ui/TuiApp.cpp
// ============================================================================
// Apeiron — TuiApp Implementation
// ============================================================================

#include "apeiron/ui/TuiApp.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <iomanip>
#include <sstream>

// FTXUI headers — only needed in this .cpp
#include <ftxui/component/component.hpp>
#include <ftxui/component/screen_interactive.hpp>
#include <ftxui/dom/canvas.hpp>
#include <ftxui/dom/elements.hpp>

namespace apeiron::ui {

// ---- Command handler response ----------------------------------------------

bool is_quit_response(const std::string &response) {
  return response.size() == 4 &&
         std::equal(response.begin(), response.end(), "quit",
                    [](char a, char b) {
                      return std::tolower(static_cast<unsigned char>(a)) == b;
                    });
}

// ============================================================================
// Shared drawing implementation (no FTXUI)
// ============================================================================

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

// Draw edges and nodes onto `canvas` at the given pixel positions. This is
// the single drawing implementation shared by the headless rendering paths
// (render_to_canvas / render_graph) and the interactive FTXUI map pane.
void draw_map(BrailleCanvas &canvas, const core::Graph &graph,
              const std::vector<std::pair<uint32_t, uint32_t>> &pixels,
              uint32_t selected, const std::vector<uint32_t> &communities,
              const std::vector<float> &sheaf_scores,
              float sheaf_threshold) {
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

// ============================================================================
// Snippet text wrapping (Inspector pane)
// ============================================================================

// Maximum number of lines the content snippet occupies in the Inspector.
constexpr size_t kSnippetMaxLines = 3;

// Split a UTF-8 string into codepoint strings; invalid bytes become
// single-byte entries.
std::vector<std::string> split_utf8(const std::string &s) {
  std::vector<std::string> cps;
  for (size_t i = 0; i < s.size();) {
    const unsigned char b = static_cast<unsigned char>(s[i]);
    size_t len = 1;
    if (b >= 0xC0 && b < 0xE0)
      len = 2;
    else if (b >= 0xE0 && b < 0xF0)
      len = 3;
    else if (b >= 0xF0)
      len = 4;
    len = std::min(len, s.size() - i);
    cps.push_back(s.substr(i, len));
    i += len;
  }
  return cps;
}

// Truncate `line` to at most `width` columns, marking removals with "…".
// Codepoint-granular so multi-byte characters stay intact.
void ellipsize_line(std::string &line, uint32_t width) {
  const auto cps = split_utf8(line);
  const size_t keep = cps.size() >= width ? width - 1 : cps.size();
  std::string out;
  for (size_t i = 0; i < keep; i++)
    out += cps[i];
  out += "\u2026"; // …
  line = std::move(out);
}

// Word-wrap `text` to `width` columns, capping the result at `max_lines`.
// Words longer than the width are hard-broken; when the text overflows the
// cap, the last line is ellipsized. Widths count codepoints as columns.
std::vector<std::string> wrap_snippet(const std::string &text, uint32_t width,
                                      size_t max_lines) {
  std::vector<std::string> lines;
  if (text.empty() || max_lines == 0)
    return lines;
  if (width == 0)
    width = 1;

  const auto cps = split_utf8(text);
  auto is_space = [](const std::string &cp) {
    return cp == " " || cp == "\t" || cp == "\n" || cp == "\r";
  };

  std::string line;
  size_t line_cols = 0;
  size_t i = 0;
  bool overflow = false;

  auto flush_line = [&]() {
    if (line_cols > 0) {
      lines.push_back(line);
      line.clear();
      line_cols = 0;
    }
  };

  while (i < cps.size() && !overflow) {
    while (i < cps.size() && is_space(cps[i]))
      i++;
    if (i >= cps.size())
      break;

    // Word extent: maximal run of non-space codepoints
    const size_t word_end = [&]() {
      size_t j = i;
      while (j < cps.size() && !is_space(cps[j]))
        j++;
      return j;
    }();

    while (i < word_end) {
      const size_t used = line_cols + (line_cols > 0 ? 1 : 0);
      const size_t avail = used >= width ? 0 : width - used;
      // An empty line always takes at least one codepoint (hard-breaking
      // overlong words); a non-empty line takes the word only if it fits.
      const size_t take =
          line_cols == 0 ? std::min(word_end - i, static_cast<size_t>(width))
                         : (word_end - i <= avail ? word_end - i : 0);
      if (take == 0) {
        flush_line();
        if (lines.size() >= max_lines) {
          overflow = true;
          break;
        }
        continue;
      }
      if (line_cols > 0)
        line += " ";
      for (size_t k = 0; k < take; k++)
        line += cps[i + k];
      line_cols += take + (line_cols > 0 ? 1 : 0);
      i += take;
    }
  }

  if (overflow) {
    if (!lines.empty())
      ellipsize_line(lines.back(), width);
  } else if (line_cols > 0 && lines.size() < max_lines) {
    lines.push_back(line);
  }
  return lines;
}

// Inspector pane content width (pane is 24 columns wide including border).
constexpr uint32_t kInspectorContentWidth = 22;

} // namespace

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
  CompletionProvider completion_provider;

  // --- Layout ---
  ForceLayout layout;
  ForceLayoutParams layout_params;
  bool layout_dirty = true;

  // --- UI state ---
  uint32_t selected = UINT32_MAX;
  std::string command_input;
  std::string command_output;
  std::vector<std::string> command_history;
  size_t command_history_lines = 4;

  // --- Rendering cache ---
  mutable BrailleCanvas canvas{160, 100}; // Default; resized on render

  // --- Methods ---
  void recompute_layout();
  void render_to_canvas(uint32_t w_px, uint32_t h_px) const;
  NodeInfo resolve_node(uint32_t id) const;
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
  draw_map(canvas, *graph, pixels, selected, communities, sheaf_scores,
           sheaf_threshold);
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

void TuiApp::set_command_history_lines(size_t lines) {
  impl_->command_history_lines = std::max<size_t>(1, lines);
}

void TuiApp::set_node_info_resolver(NodeInfoResolver resolver) {
  impl_->node_info_resolver = std::move(resolver);
}

void TuiApp::set_completion_provider(CompletionProvider provider) {
  impl_->completion_provider = std::move(provider);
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

std::vector<InspectorLine>
TuiApp::inspector_lines(uint32_t content_width) const {
  std::vector<InspectorLine> lines;

  if (impl_->selected == UINT32_MAX || !impl_->graph ||
      impl_->selected >= impl_->graph->num_nodes()) {
    lines.push_back({"No node selected", InspectorLineKind::Normal});
    lines.push_back({"Use ←→ to navigate", InspectorLineKind::Normal});
    return lines;
  }

  const NodeInfo info = impl_->resolve_node(impl_->selected);
  lines.push_back({"ID:    " + std::to_string(info.node_id)});
  lines.push_back({"Label: " + info.label});

  if (!info.content_snippet.empty()) {
    for (const auto &seg :
         wrap_snippet(info.content_snippet, content_width, kSnippetMaxLines)) {
      lines.push_back({seg, InspectorLineKind::Snippet});
    }
  }

  lines.push_back({"Deg:   " + std::to_string(info.degree)});
  lines.push_back({"Comm:  " + std::to_string(info.community_id)});

  // Show sheaf consistency score with visual flagging
  if (info.sheaf_score > 0.0f) {
    std::ostringstream ss;
    ss << std::fixed << std::setprecision(3) << info.sheaf_score;
    const bool inconsistent = !impl_->sheaf_scores.empty() &&
                              info.sheaf_score > impl_->sheaf_threshold;
    lines.push_back({"Sheaf: " + ss.str(),
                     inconsistent ? InspectorLineKind::SheafBad
                                  : InspectorLineKind::SheafOk});
    if (inconsistent) {
      lines.push_back({"  ⚠ INCONSISTENT", InspectorLineKind::Warning});
    }
  }

  if (!info.hallucinated_links.empty()) {
    lines.push_back({"CH Links: " + std::to_string(info.hallucinated_links.size()),
                     InspectorLineKind::Accent});
    for (auto hl : info.hallucinated_links) {
      lines.push_back({"  → " + std::to_string(hl)});
    }
  }

  return lines;
}

// ---- FTXUI interactive run -------------------------------------------------

namespace {

// Blit a BrailleCanvas into an FTXUI Canvas. Both use the same 2x4-dot
// Braille encoding and pixel coordinates, so each set pixel is copied with
// its cell color.
void blit_to_ftxui(const BrailleCanvas &src, ftxui::Canvas &dst) {
  for (uint32_t y = 0; y < src.height(); ++y) {
    for (uint32_t x = 0; x < src.width(); ++x) {
      if (!src.get(x, y))
        continue;
      const Color c = src.cell_color(x / 2, y / 4);
      dst.DrawPoint(static_cast<int>(x), static_cast<int>(y), true,
                    ftxui::Color::RGB(c.r, c.g, c.b));
    }
  }
}

} // namespace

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
      if (is_quit_response(response)) {
        screen.Exit();
      }
      return true;
    }

    // TAB completion in the command input (T2-09): the provider receives
    // the whole line and returns the completed one. Consumed here so the
    // Input component and the focus cycler never see the key.
    if (event == Event::Tab && cmd_component->Focused() &&
        impl_->completion_provider) {
      cmd_input = impl_->completion_provider(cmd_input);
      return true;
    }

    // 'q' to quit (not while the command input is focused, so that typing
    // 'q' into the input reaches it)
    if (event == Event::Character('q') && !cmd_component->Focused()) {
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

    // --- Map pane: Braille canvas via the shared drawing implementation ---
    // The graph is rendered into a BrailleCanvas (same routine as the
    // headless path) and blitted into FTXUI's Canvas.
    auto map_element = canvas([this](Canvas &c) {
      if (c.width() <= 0 || c.height() <= 0)
        return;
      if (!impl_->graph || impl_->graph->num_nodes() == 0)
        return;
      if (impl_->layout.positions().empty())
        return;

      BrailleCanvas map_canvas(static_cast<uint32_t>(c.width()),
                               static_cast<uint32_t>(c.height()));
      auto pixels = impl_->layout.to_pixels(map_canvas.width(),
                                            map_canvas.height(), 4.0f);
      draw_map(map_canvas, *impl_->graph, pixels, impl_->selected,
               impl_->communities, impl_->sheaf_scores,
               impl_->sheaf_threshold);
      blit_to_ftxui(map_canvas, c);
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
    Elements inspector_elems;
    inspector_elems.push_back(text("◆ INSPECTOR") | bold |
                              color(ftxui::Color::Cyan));
    inspector_elems.push_back(separator());

    for (const auto &line : inspector_lines(kInspectorContentWidth)) {
      Element line_el = text(line.text);
      switch (line.kind) {
      case InspectorLineKind::Snippet:
        line_el = std::move(line_el) | dim;
        break;
      case InspectorLineKind::SheafOk:
        line_el = std::move(line_el) | color(ftxui::Color::GreenLight);
        break;
      case InspectorLineKind::SheafBad:
        line_el = std::move(line_el) | color(ftxui::Color::Red) | bold;
        break;
      case InspectorLineKind::Warning:
        line_el = std::move(line_el) | color(ftxui::Color::Red);
        break;
      case InspectorLineKind::Accent:
        inspector_elems.push_back(separator());
        line_el = std::move(line_el) | color(ftxui::Color::BlueLight);
        break;
      case InspectorLineKind::Normal:
        break;
      }
      inspector_elems.push_back(std::move(line_el));
    }

    auto inspector_pane =
        vbox(std::move(inspector_elems)) | border | size(WIDTH, EQUAL, 24);

    // --- Command pane ---
    Elements cmd_lines;
    cmd_lines.push_back(text("◆ COMMAND") | bold | color(ftxui::Color::Cyan));
    // Show recent history (bounded by command_history_lines)
    const auto &hist = impl_->command_history;
    size_t start = hist.size() > impl_->command_history_lines
                       ? hist.size() - impl_->command_history_lines
                       : 0;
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

  // Create canvas and draw via the shared implementation
  BrailleCanvas bcanvas(canvas_w, canvas_h);
  draw_map(bcanvas, graph, pixels, UINT32_MAX, communities, {}, 1.0f);

  return bcanvas.render_utf8(ansi_color);
}

} // namespace apeiron::ui
