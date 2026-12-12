// src/ui/TuiApp.cpp
// ============================================================================
// Apeiron — TuiApp Implementation
// ============================================================================

#include "apeiron/ui/TuiApp.hpp"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <sstream>
#include <thread>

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

// A highlighted edge (AutomataRunner proposals): endpoints + remaining life in
// ticks. Drawn as a bright fading line over the ordinary edge.
struct PulseEdge {
  uint32_t u;
  uint32_t v;
  uint8_t life;
};

// Ticks a fresh pulse edge stays highlighted (drives the fade).
constexpr uint8_t kPulseLife = 6;

// Draw edges and nodes onto `canvas` at the given pixel positions. This is
// the single drawing implementation shared by the headless rendering paths
// (render_to_canvas / render_graph) and the interactive FTXUI map pane.
// Pulse edges render last (bright, fading) so AutomataRunner activity reads
// as motion between graph steps.
void draw_map(BrailleCanvas &canvas, const core::Graph &graph,
              const std::vector<std::pair<uint32_t, uint32_t>> &pixels,
              uint32_t selected, const std::vector<uint32_t> &communities,
              const std::vector<float> &sheaf_scores, float sheaf_threshold,
              const std::vector<PulseEdge> &pulses = {}) {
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

// ============================================================================
// Snippet text wrapping (Inspector pane)
// ============================================================================

// Maximum number of lines the content snippet occupies in the Inspector.
constexpr size_t kSnippetMaxLines = 3;

// Maximum edge lines the Inspector shows for the selected node.
constexpr size_t kEdgeMaxLines = 4;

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

// ASCII case-insensitive equality.
bool ascii_iequals(std::string_view a, std::string_view b) {
  if (a.size() != b.size())
    return false;
  for (size_t i = 0; i < a.size(); i++) {
    if (std::tolower(static_cast<unsigned char>(a[i])) !=
        std::tolower(static_cast<unsigned char>(b[i]))) {
      return false;
    }
  }
  return true;
}

// Monotonic milliseconds since the epoch (the tick clock).
uint64_t now_ms() {
  return static_cast<uint64_t>(
      std::chrono::duration_cast<std::chrono::milliseconds>(
          std::chrono::steady_clock::now().time_since_epoch())
          .count());
}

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
  PropertyEditor property_editor;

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

  // --- Inspector edit model (T2-17) ---
  bool edit_active = false;
  PropertyEdit::Field edit_field = PropertyEdit::Field::LabelTag;
  std::string edit_buffer;
  uint32_t edit_edge_target = UINT32_MAX;
  std::string edit_status;
  bool edit_status_error = false;

  // --- Custom pane registry (T2-17): index 0 is the built-in lens pane ---
  struct PaneEntry {
    std::string name;
    PaneRenderer render;
  };
  std::vector<PaneEntry> panes{{"lens", nullptr}};
  size_t current_pane = 0;

  // --- Live refresh (T2-17) ---
  uint32_t refresh_rate_ms = 16;
  uint32_t automata_interval_ms = 0;
  bool automata_ever_fired = false;
  uint64_t last_automata_ms = 0;
  std::function<void()> automata_stepper;
  std::vector<PulseEdge> pulses;

  // --- Exit / focus requests (T2-17) ---
  bool exit_requested = false;
  ExitMode exit_mode = ExitMode::Quit;
  bool map_focus_request = false;

  // --- Rendering cache ---
  mutable BrailleCanvas canvas{160, 100}; // Default; resized on render

  // --- Methods ---
  void recompute_layout();
  void render_to_canvas(uint32_t w_px, uint32_t h_px) const;
  NodeInfo resolve_node(uint32_t id) const;
  bool selected_ok() const;
  std::vector<uint32_t> edge_targets(uint32_t node) const;
};

bool TuiApp::Impl::selected_ok() const {
  return graph && selected != UINT32_MAX &&
         selected < graph->num_nodes();
}

std::vector<uint32_t> TuiApp::Impl::edge_targets(uint32_t node) const {
  std::vector<uint32_t> targets;
  if (!graph || node >= graph->num_nodes())
    return targets;
  for (const auto &e : graph->neighbors(node)) {
    targets.push_back(e.target);
  }
  return targets;
}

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
         sheaf_threshold, pulses);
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

    // Edges (weight-edit targets) and hallucinated links
    for (const auto &e : graph->neighbors(id)) {
      info.edges.push_back(
          {e.target, e.weight, static_cast<uint8_t>(e.type)});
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

void TuiApp::select_node(uint32_t node_id) {
  impl_->selected = node_id;
  // A new selection invalidates an open editor's edge target.
  impl_->edit_edge_target = UINT32_MAX;
}

const std::vector<NodePos> &TuiApp::node_positions() const {
  return impl_->layout.positions();
}

// ---- Inspector write-through editing (T2-17) -------------------------------

void TuiApp::set_property_editor(PropertyEditor editor) {
  impl_->property_editor = std::move(editor);
}

bool TuiApp::begin_edit(PropertyEdit::Field field) {
  cancel_edit();
  if (!impl_->property_editor) {
    impl_->edit_status = "editing unavailable (no property editor wired)";
    impl_->edit_status_error = true;
    return false;
  }
  if (!impl_->selected_ok()) {
    impl_->edit_status = "no node selected — pick one with the arrow keys";
    impl_->edit_status_error = true;
    return false;
  }
  if (field == PropertyEdit::Field::Weight) {
    const auto targets = impl_->edge_targets(impl_->selected);
    if (targets.empty()) {
      impl_->edit_status = "no edges on this node — nothing to weight";
      impl_->edit_status_error = true;
      return false;
    }
    impl_->edit_edge_target = targets.front();
  }
  impl_->edit_active = true;
  impl_->edit_field = field;
  impl_->edit_buffer.clear();
  // A successful open supersedes any stale error status.
  impl_->edit_status.clear();
  impl_->edit_status_error = false;
  return true;
}

void TuiApp::cycle_edit_field() {
  if (!impl_->edit_active) {
    (void)begin_edit(PropertyEdit::Field::LabelTag);
    return;
  }
  if (impl_->edit_field == PropertyEdit::Field::Community) {
    cancel_edit();
    return;
  }
  // Label → Weight when the node has an edge, else → Community.
  if (impl_->edit_field == PropertyEdit::Field::LabelTag &&
      begin_edit(PropertyEdit::Field::Weight)) {
    return;
  }
  (void)begin_edit(PropertyEdit::Field::Community);
}

bool TuiApp::cycle_edit_edge() {
  if (!impl_->edit_active ||
      impl_->edit_field != PropertyEdit::Field::Weight) {
    return false;
  }
  const auto targets = impl_->edge_targets(impl_->selected);
  if (targets.size() < 2) {
    return false;  // No alternative edge to cycle to.
  }
  size_t at = 0;
  for (size_t i = 0; i < targets.size(); i++) {
    if (targets[i] == impl_->edit_edge_target) {
      at = i;
      break;
    }
  }
  impl_->edit_edge_target = targets[(at + 1) % targets.size()];
  return true;
}

void TuiApp::feed_edit_text(std::string_view text) {
  if (impl_->edit_active)
    impl_->edit_buffer.append(text.data(), text.size());
}

void TuiApp::backspace_edit_text() {
  if (!impl_->edit_active || impl_->edit_buffer.empty())
    return;
  // Pop one UTF-8 codepoint (the trailing continuation bytes first).
  do {
    impl_->edit_buffer.pop_back();
  } while (!impl_->edit_buffer.empty() &&
           (static_cast<unsigned char>(impl_->edit_buffer.back()) & 0xC0) ==
               0x80);
}

void TuiApp::cancel_edit() {
  impl_->edit_active = false;
  impl_->edit_buffer.clear();
  impl_->edit_edge_target = UINT32_MAX;
}

PropertyEditResult TuiApp::apply_edit() {
  if (!impl_->edit_active)
    return std::unexpected(std::string("no edit in progress"));
  if (!impl_->property_editor)
    return std::unexpected(
        std::string("editing unavailable (no property editor wired)"));
  if (!impl_->selected_ok())
    return std::unexpected(std::string("no node selected"));

  PropertyEdit edit;
  edit.field = impl_->edit_field;
  edit.node_id = impl_->selected;
  edit.edge_target = impl_->edit_field == PropertyEdit::Field::Weight
                         ? impl_->edit_edge_target
                         : UINT32_MAX;
  edit.value = impl_->edit_buffer;

  auto result = impl_->property_editor(edit);
  if (result) {
    impl_->edit_status = *result;
    impl_->edit_status_error = false;
    cancel_edit();
  } else {
    // Keep the editor open so the user can fix the value; show the error.
    impl_->edit_status = result.error();
    impl_->edit_status_error = true;
  }
  return result;
}

std::optional<PropertyEdit::Field> TuiApp::edit_field() const noexcept {
  if (!impl_->edit_active)
    return std::nullopt;
  return impl_->edit_field;
}

const std::string &TuiApp::edit_buffer() const noexcept {
  return impl_->edit_buffer;
}

uint32_t TuiApp::edit_edge_target() const noexcept {
  return impl_->edit_edge_target;
}

const std::string &TuiApp::edit_status() const noexcept {
  return impl_->edit_status;
}

bool TuiApp::edit_status_is_error() const noexcept {
  return impl_->edit_status_error;
}

// ---- Custom panes (T2-17) ---------------------------------------------------

void TuiApp::register_pane(std::string name, PaneRenderer renderer) {
  for (auto &pane : impl_->panes) {
    if (pane.name == name) {
      pane.render = std::move(renderer);
      return;
    }
  }
  impl_->panes.push_back({std::move(name), std::move(renderer)});
}

size_t TuiApp::pane_count() const noexcept { return impl_->panes.size(); }

bool TuiApp::select_pane(size_t index) {
  if (index >= impl_->panes.size())
    return false;
  impl_->current_pane = index;
  return true;
}

void TuiApp::cycle_pane() {
  if (impl_->panes.size() > 1)
    impl_->current_pane = (impl_->current_pane + 1) % impl_->panes.size();
}

const std::string &TuiApp::current_pane_name() const noexcept {
  return impl_->panes[std::min(impl_->current_pane,
                                impl_->panes.size() - 1)]
              .name;
}

std::vector<InspectorLine> TuiApp::lens_pane_lines(uint32_t) const {
  std::vector<InspectorLine> lines;
  const uint32_t nodes =
      impl_->graph ? impl_->graph->num_nodes() : 0;
  const uint32_t edges =
      impl_->graph
          ? static_cast<uint32_t>(impl_->graph->num_edges() / 2)
          : 0;

  if (impl_->current_pane == 0) {
    lines.push_back({"Nodes: " + std::to_string(nodes)});
    lines.push_back({"Edges: " + std::to_string(edges)});
    lines.push_back({"Temp:  " + std::to_string(static_cast<int>(
                                     impl_->layout.temperature()))});
    lines.push_back({"Pane:  " + current_pane_name() + " (" +
                     std::to_string(impl_->current_pane) + "/" +
                     std::to_string(impl_->panes.size()) + ")"});
    lines.push_back({"[p] next pane", InspectorLineKind::Snippet});
    return lines;
  }

  auto &pane = impl_->panes[impl_->current_pane];
  if (!pane.render) {
    lines.push_back({"(pane '" + pane.name + "' has no renderer)",
                     InspectorLineKind::Warning});
    return lines;
  }
  return pane.render(kInspectorContentWidth);
}

void TuiApp::enable_vector_stats_pane(NodeVectorSource source,
                                     uint32_t node_count, uint32_t dim) {
  register_pane(
      "vector-stats",
      [source = std::move(source), node_count, dim](uint32_t) {
        return vector_stats_pane_lines(source, node_count, dim);
      });
}

// ---- Live refresh (T2-17) ----------------------------------------------------

void TuiApp::set_refresh_rate_ms(uint32_t ms) {
  impl_->refresh_rate_ms = std::max<uint32_t>(1, ms);
}

void TuiApp::set_automata_step_interval_ms(uint32_t ms) {
  impl_->automata_interval_ms = ms;
}

void TuiApp::set_automata_stepper(std::function<void()> stepper) {
  impl_->automata_stepper = std::move(stepper);
}

bool TuiApp::tick(uint64_t now_ms) {
  bool stepped = false;

  // Decay pulse highlights one step per tick; dead entries drop out. Runs
  // before the stepper so a freshly set pulse renders with full life.
  impl_->pulses.erase(
      std::remove_if(impl_->pulses.begin(), impl_->pulses.end(),
                       [](PulseEdge &p) { return --p.life == 0; }),
      impl_->pulses.end());

  if (impl_->automata_interval_ms > 0 && impl_->automata_stepper) {
    // The first tick fires immediately; afterwards the coarser interval
    // governs (refresh ticks land far more often).
    if (!impl_->automata_ever_fired ||
        now_ms - impl_->last_automata_ms >= impl_->automata_interval_ms) {
      impl_->automata_ever_fired = true;
      impl_->last_automata_ms = now_ms;
      impl_->automata_stepper();
      stepped = true;
    }
  }
  return stepped;
}

void TuiApp::set_pulse_edges(
    std::vector<std::pair<uint32_t, uint32_t>> edges) {
  impl_->pulses.clear();
  impl_->pulses.reserve(edges.size());
  for (const auto &[u, v] : edges) {
    impl_->pulses.push_back({u, v, kPulseLife});
  }
}

size_t TuiApp::pulse_edge_count() const noexcept {
  return impl_->pulses.size();
}

// ---- Bottom pane / mode switch (T2-17) ----------------------------------------

std::string TuiApp::handle_command_pane_line(const std::string &line) {
  if (!line.empty() && line[0] == ':') {
    const auto space = line.find_first_of(" \t");
    const std::string name =
        line.substr(1, space == std::string::npos ? std::string::npos
                                                   : space - 1);
    if (ascii_iequals(name, "quit") || ascii_iequals(name, "q")) {
      impl_->exit_requested = true;
      impl_->exit_mode = ExitMode::Quit;
      return "quit";
    }
    if (ascii_iequals(name, "repl")) {
      impl_->exit_requested = true;
      impl_->exit_mode = ExitMode::ToRepl;
      return "dropping to the REPL — session kept alive";
    }
    if (ascii_iequals(name, "map")) {
      impl_->map_focus_request = true;
      return "pane focus -> map (arrows select, e edits, p cycles panes)";
    }
    // Unknown ':x' escapes are not ours: fall through to the command
    // handler, which routes them to the shell's own escape table.
  }

  std::string response;
  if (impl_->command_handler) {
    response = impl_->command_handler(line);
  } else {
    response = "Unknown command: " + line;
  }
  if (is_quit_response(response)) {
    impl_->exit_requested = true;
    impl_->exit_mode = ExitMode::Quit;
  }
  return response;
}

bool TuiApp::exit_requested() const noexcept {
  return impl_->exit_requested;
}

ExitMode TuiApp::exit_mode() const noexcept { return impl_->exit_mode; }

bool TuiApp::consume_map_focus_request() {
  if (!impl_->map_focus_request)
    return false;
  impl_->map_focus_request = false;
  return true;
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
    if (!impl_->edit_status.empty()) {
      lines.push_back({impl_->edit_status,
                       impl_->edit_status_error
                           ? InspectorLineKind::Warning
                           : InspectorLineKind::StatusOk});
    }
    return lines;
  }

  const NodeInfo info = impl_->resolve_node(impl_->selected);
  lines.push_back({"ID:    " + std::to_string(info.node_id)});
  lines.push_back({"Label: " + info.label});

  if (!info.tags.empty()) {
    std::string joined;
    for (size_t i = 0; i < info.tags.size(); i++) {
      if (i > 0)
        joined += ", ";
      joined += info.tags[i];
    }
    ellipsize_line(joined, content_width);
    lines.push_back({"Tags:  " + joined});
  }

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

  // Edge list (weight-edit targets)
  if (!info.edges.empty()) {
    lines.push_back({"Edges: " + std::to_string(info.edges.size()),
                     InspectorLineKind::Accent});
    const size_t shown =
        std::min(info.edges.size(), kEdgeMaxLines);
    for (size_t i = 0; i < shown; i++) {
      const auto &e = info.edges[i];
      std::ostringstream ss;
      ss << std::fixed << std::setprecision(2) << e.weight;
      std::string row = "  → " + std::to_string(e.target) + " (" +
                        ss.str() + ")";
      const bool marked =
          impl_->edit_active &&
          impl_->edit_field == PropertyEdit::Field::Weight &&
          e.target == impl_->edit_edge_target;
      if (marked)
        row += " ◄";
      lines.push_back({row});
    }
    if (info.edges.size() > shown) {
      lines.push_back({"  … +" + std::to_string(info.edges.size() - shown),
                       InspectorLineKind::Snippet});
    }
  }

  if (!info.hallucinated_links.empty()) {
    lines.push_back({"CH Links: " + std::to_string(info.hallucinated_links.size()),
                     InspectorLineKind::Accent});
    for (auto hl : info.hallucinated_links) {
      lines.push_back({"  → " + std::to_string(hl)});
    }
  }

  // Inline editor block
  if (impl_->edit_active) {
    const char *field_name = impl_->edit_field == PropertyEdit::Field::Weight
                                 ? "weight"
                                 : (impl_->edit_field ==
                                            PropertyEdit::Field::Community
                                        ? "community"
                                        : "label/tag");
    lines.push_back({"Edit: " + std::string(field_name),
                     InspectorLineKind::Accent});
    if (impl_->edit_field == PropertyEdit::Field::Weight) {
      lines.push_back({"Edge: " + std::to_string(impl_->selected) + " → " +
                       std::to_string(impl_->edit_edge_target)});
    }
    lines.push_back({"> " + impl_->edit_buffer + "▏"});
    std::string hint = "[Enter] apply  [Esc] cancel";
    if (impl_->edit_field == PropertyEdit::Field::Weight)
      hint += "  [Tab] edge";
    lines.push_back({hint, InspectorLineKind::Snippet});
  }

  if (!impl_->edit_status.empty()) {
    lines.push_back({impl_->edit_status,
                     impl_->edit_status_error ? InspectorLineKind::Warning
                                             : InspectorLineKind::StatusOk});
  }

  return lines;
}

// ---- Built-in vector-stats pane (T2-17) ---------------------------------------

std::vector<InspectorLine>
vector_stats_pane_lines(NodeVectorSource source, uint32_t node_count,
                       uint32_t dim, uint32_t max_rows) {
  std::vector<InspectorLine> lines;
  if (!source || dim == 0 || node_count == 0) {
    lines.push_back({"Vector stats unavailable",
                     InspectorLineKind::Snippet});
    return lines;
  }

  // Count nodes that actually carry a vector once.
  uint32_t with_vectors = 0;
  for (uint32_t i = 0; i < node_count; i++) {
    if (source(i))
      ++with_vectors;
  }
  lines.push_back({"Vectors: " + std::to_string(with_vectors) + "/" +
                     std::to_string(node_count) + "  dim " +
                     std::to_string(dim)});
  lines.push_back({"dim  mean    std", InspectorLineKind::Snippet});

  const uint32_t rows = std::min(max_rows, dim);
  for (uint32_t d = 0; d < rows; d++) {
    double sum = 0.0, sumsq = 0.0;
    uint32_t n = 0;
    for (uint32_t i = 0; i < node_count; i++) {
      const float *v = source(i);
      if (!v)
        continue;
      const double x = v[d];
      sum += x;
      sumsq += x * x;
      ++n;
    }
    std::ostringstream ss;
    ss << std::fixed << std::setprecision(3);
    if (n == 0) {
      ss << 'd' << d << "  (no vectors)";
      lines.push_back({ss.str()});
      continue;
    }
    const double mean = sum / n;
    const double variance =
        std::max(0.0, sumsq / n - mean * mean);
    ss << 'd' << d << "  " << std::setw(7) << mean << "  " << std::setw(7)
       << std::sqrt(variance);
    lines.push_back({ss.str()});
  }
  if (dim > rows) {
    lines.push_back({"… +" + std::to_string(dim - rows) + " more dims",
                     InspectorLineKind::Snippet});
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

// Style one Inspector line the way the Inspector pane does (shared by the
// Inspector pane and custom lens-slot panes).
ftxui::Element style_inspector_line(const InspectorLine &line,
                                    ftxui::Element el) {
  switch (line.kind) {
  case InspectorLineKind::Snippet:
    return std::move(el) | ftxui::dim;
  case InspectorLineKind::SheafOk:
  case InspectorLineKind::StatusOk:
    return std::move(el) | ftxui::color(ftxui::Color::GreenLight);
  case InspectorLineKind::SheafBad:
    return std::move(el) | ftxui::color(ftxui::Color::Red) | ftxui::bold;
  case InspectorLineKind::Warning:
    return std::move(el) | ftxui::color(ftxui::Color::Red);
  case InspectorLineKind::Accent:
    return std::move(el) | ftxui::color(ftxui::Color::BlueLight);
  case InspectorLineKind::Normal:
    break;
  }
  return el;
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

  // --- Live refresh (T2-17): post one redraw event per refresh cap.
  // This vendored FTXUI has no timer API — ScreenInteractive::Loop blocks
  // on its event queue, and PostEvent(Event::Custom) both wakes it and
  // invalidates the frame, so a sleeping poster thread is the lightest
  // correct periodic-redraw pattern. Sleep is sliced so exit latency
  // stays small when the interval is configured large.
  const uint32_t refresh_ms = impl_->refresh_rate_ms;
  std::jthread ticker([&screen, refresh_ms](std::stop_token stoken) {
    using namespace std::chrono;
    const auto interval = milliseconds(std::max<uint32_t>(1, refresh_ms));
    const auto slice_cap = milliseconds(25);
    for (;;) {
      auto remaining = interval;
      while (remaining.count() > 0 && !stoken.stop_requested()) {
        const auto slice = std::min(remaining, slice_cap);
        std::this_thread::sleep_for(slice);
        remaining -= slice;
      }
      if (stoken.stop_requested())
        return;
      screen.PostEvent(Event::Custom);
    }
  });

  auto cmd_with_handler = CatchEvent(main_container, [&](Event event) -> bool {
    // --- Live refresh tick: automata steps + pulse decay ---
    if (event == Event::Custom) {
      (void)tick(now_ms());
      return true;
    }

    // Escape closes an open editor (even from the input, which keeps its text).
    if (event == Event::Escape && impl_->edit_active) {
      cancel_edit();
      return true;
    }

    const bool input_focused = cmd_component->Focused();

    // --- Editor keys (outside the command input) ---
    if (impl_->edit_active && !input_focused) {
      if (event == Event::Return) {
        (void)apply_edit();
        return true;
      }
      if (event == Event::Tab &&
          impl_->edit_field == PropertyEdit::Field::Weight) {
        (void)cycle_edit_edge();
        return true;
      }
      if (event == Event::Backspace) {
        backspace_edit_text();
        return true;
      }
      if (event.is_character()) {
        const std::string c = event.character();
        if (c.size() == 1 && c[0] >= ' ') {
          feed_edit_text(c);
          return true;
        }
      }
      // Arrows would move the selection mid-edit; consume them.
      if (event == Event::ArrowLeft || event == Event::ArrowRight ||
          event == Event::ArrowUp || event == Event::ArrowDown) {
        return true;
      }
    }

    // --- Enter key in command input ---
    if (event == Event::Return && input_focused && !cmd_input.empty()) {
      const std::string response = handle_command_pane_line(cmd_input);
      impl_->command_history.push_back("> " + cmd_input);
      impl_->command_history.push_back(response);
      cmd_input.clear();
      if (consume_map_focus_request()) {
        // ":map" — hand focus to a lens control so typing reaches the
        // dashboard again (TakeFocus re-roots the focus chain).
        lens_slider->TakeFocus();
      }
      if (impl_->exit_requested) {
        screen.Exit();
      }
      return true;
    }

    // TAB completion in the command input (T2-09): the provider receives
    // the whole line and returns the completed one. Consumed here so the
    // Input component and the focus cycler never see the key.
    if (event == Event::Tab && input_focused &&
        impl_->completion_provider) {
      cmd_input = impl_->completion_provider(cmd_input);
      return true;
    }

    // 'e' cycles the inspector editor, 'p' cycles lens-slot panes (both
    // only while the command input is not focused).
    if (event == Event::Character('e') && !input_focused) {
      cycle_edit_field();
      return true;
    }
    if (event == Event::Character('p') && !input_focused) {
      cycle_pane();
      return true;
    }

    // 'q' to quit (not while the command input is focused, so that typing
    // 'q' into the input reaches it)
    if (event == Event::Character('q') && !input_focused) {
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
        impl_->edit_edge_target = UINT32_MAX;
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
        impl_->edit_edge_target = UINT32_MAX;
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
               impl_->sheaf_threshold, impl_->pulses);
      blit_to_ftxui(map_canvas, c);
    });

    // --- Lens slot (built-in lens pane or a registered custom pane) ---
    Element lens_pane;
    if (impl_->current_pane == 0) {
      Elements lens_elems;
      lens_elems.push_back(text("◆ LENS") | bold |
                          color(ftxui::Color::Cyan));
      lens_elems.push_back(separator());
      lens_elems.push_back(lens_container->Render());
      lens_elems.push_back(separator());
      for (const auto &line : lens_pane_lines(kInspectorContentWidth)) {
        lens_elems.push_back(
            style_inspector_line(line, text(line.text)));
      }
      lens_pane = vbox(std::move(lens_elems)) | border |
                 size(WIDTH, EQUAL, 22);
    } else {
      Elements pane_elems;
      pane_elems.push_back(text("◆ " + current_pane_name()) | bold |
                             color(ftxui::Color::Cyan));
      pane_elems.push_back(separator());
      for (const auto &line : lens_pane_lines(kInspectorContentWidth)) {
        pane_elems.push_back(
            style_inspector_line(line, text(line.text)));
      }
      pane_elems.push_back(separator());
      pane_elems.push_back(text("[p] next pane") | dim);
      lens_pane = vbox(std::move(pane_elems)) | border |
                 size(WIDTH, EQUAL, 22);
    }

    // --- Inspector pane ---
    Elements inspector_elems;
    inspector_elems.push_back(text("◆ INSPECTOR") | bold |
                              color(ftxui::Color::Cyan));
    inspector_elems.push_back(separator());

    for (const auto &line : inspector_lines(kInspectorContentWidth)) {
      if (line.kind == InspectorLineKind::Accent) {
        inspector_elems.push_back(separator());
      }
      inspector_elems.push_back(
          style_inspector_line(line, text(line.text)));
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
                text(" q:quit  ←→:select  e:edit  p:pane  Enter:command ") |
                    dim | center);
  });

  screen.Loop(renderer);
  // jthread's destructor requests stop and joins; it was declared after
  // the screen, so the screen outlives it.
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
