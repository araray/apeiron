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
#include <cstdio>
#include <functional>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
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
                       edge_color, edge_pattern(e.type));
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

// ---- Visible-node ceiling (UX-02) ----------------------------------------------

namespace {
constexpr uint32_t kGridCell = 16;  // pixels per side of a grid group
}

uint32_t map_group_of(uint32_t node, const std::vector<uint32_t> &communities,
                      const std::vector<std::pair<uint32_t, uint32_t>> &pixels,
                      uint32_t canvas_width) {
  if (!communities.empty())
    return node < communities.size() ? communities[node] : UINT32_MAX;
  const uint32_t cols = std::max(1u, (canvas_width + kGridCell - 1) / kGridCell);
  return (pixels[node].second / kGridCell) * cols + pixels[node].first / kGridCell;
}

MapSummary draw_map(BrailleCanvas &canvas, const core::Graph &graph,
                    const std::vector<std::pair<uint32_t, uint32_t>> &pixels,
                    uint32_t selected, const std::vector<uint32_t> &communities,
                    const std::vector<float> &sheaf_scores, float sheaf_threshold,
                    const std::vector<PulseEdge> &pulses, const MapOptions &options) {
  MapSummary out;
  const uint32_t n = std::min<uint32_t>(graph.num_nodes(), static_cast<uint32_t>(pixels.size()));
  if (options.max_visible_nodes == 0 || n <= options.max_visible_nodes) {
    draw_map(canvas, graph, pixels, selected, communities, sheaf_scores, sheaf_threshold, pulses);
    out.nodes_drawn = n;
    return out;
  }
  out.summarized = true;
  out.by_community = !communities.empty();
  // Groups and their centroids.
  std::vector<uint32_t> group(n);
  std::map<uint32_t, std::size_t> index;
  std::vector<uint64_t> sx, sy;
  for (uint32_t i = 0; i < n; ++i) {
    group[i] = map_group_of(i, communities, pixels, canvas.width());
    auto [it, fresh] = index.emplace(group[i], out.groups.size());
    if (fresh) {
      out.groups.push_back({group[i], 0, 0, 0, false});
      sx.push_back(0);
      sy.push_back(0);
    }
    ++out.groups[it->second].members;
    sx[it->second] += pixels[i].first;
    sy[it->second] += pixels[i].second;
  }
  for (std::size_t g = 0; g < out.groups.size(); ++g) {
    out.groups[g].x = static_cast<uint32_t>(sx[g] / out.groups[g].members);
    out.groups[g].y = static_cast<uint32_t>(sy[g] / out.groups[g].members);
  }
  // The groups come out in ascending id, so the order does not depend on
  // node order.
  std::vector<MapGroup> sorted = out.groups;
  std::sort(sorted.begin(), sorted.end(), [](const MapGroup &a, const MapGroup &b) { return a.id < b.id; });
  std::map<uint32_t, std::size_t> at;
  for (std::size_t g = 0; g < sorted.size(); ++g) at[sorted[g].id] = g;
  std::vector<bool> open(sorted.size(), false);
  for (const uint32_t e : options.expanded)
    if (const auto it = at.find(e); it != at.end()) open[it->second] = sorted[it->second].expanded = true;
  out.groups = std::move(sorted);

  // Who is drawn one by one: the selected node and its neighbours first,
  // then the members of expanded groups.
  std::vector<bool> shown(n, false);
  if (selected < n) out.selected_group = group[selected];
  if (selected < n) {
    shown[selected] = true;
    for (const auto &e : graph.neighbors(selected))
      if (e.target < n) shown[e.target] = true;
  }
  for (uint32_t i = 0; i < n; ++i)
    if (open[at[group[i]]]) shown[i] = true;

  // One line per pair of linked groups (neither expanded).
  std::set<std::pair<std::size_t, std::size_t>> links;
  for (uint32_t u = 0; u < n; ++u)
    for (const auto &e : graph.neighbors(u)) {
      if (e.target >= n) continue;
      const std::size_t a = at[group[u]], b = at[group[e.target]];
      if (a != b && !open[a] && !open[b]) links.insert({std::min(a, b), std::max(a, b)});
    }
  for (const auto &[a, b] : links)
    canvas.draw_line(static_cast<int32_t>(out.groups[a].x), static_cast<int32_t>(out.groups[a].y),
                     static_cast<int32_t>(out.groups[b].x), static_cast<int32_t>(out.groups[b].y),
                     colors::kGray);
  for (std::size_t g = 0; g < out.groups.size(); ++g) {
    if (open[g]) continue;
    uint32_t r = 1;
    for (uint32_t m = out.groups[g].members; m > 1 && r < 6; m >>= 2) ++r;
    const Color c = out.by_community ? community_color(out.groups[g].id) : colors::kCyan;
    canvas.draw_circle(static_cast<int32_t>(out.groups[g].x), static_cast<int32_t>(out.groups[g].y),
                       static_cast<int32_t>(r), c);
  }
  // Relations among the nodes drawn one by one, then the nodes on top.
  for (uint32_t u = 0; u < n; ++u) {
    if (!shown[u]) continue;
    for (const auto &e : graph.neighbors(u)) {
      if (e.target <= u || e.target >= n || !shown[e.target]) continue;
      canvas.draw_line(static_cast<int32_t>(pixels[u].first), static_cast<int32_t>(pixels[u].second),
                       static_cast<int32_t>(pixels[e.target].first), static_cast<int32_t>(pixels[e.target].second),
                       u == selected || e.target == selected ? colors::kWhite : colors::kGray,
                       edge_pattern(e.type));
    }
  }
  for (const auto &p : pulses) {
    if (p.u >= n || p.v >= n || !shown[p.u] || !shown[p.v]) continue;
    canvas.draw_line(static_cast<int32_t>(pixels[p.u].first), static_cast<int32_t>(pixels[p.u].second),
                     static_cast<int32_t>(pixels[p.v].first), static_cast<int32_t>(pixels[p.v].second),
                     colors::kWhite);
  }
  for (uint32_t i = 0; i < n; ++i) {
    if (!shown[i]) continue;
    ++out.nodes_drawn;
    const auto [px, py] = pixels[i];
    if (i == selected) canvas.fill_circle(static_cast<int32_t>(px), static_cast<int32_t>(py), 3, colors::kYellow);
    else canvas.fill_circle(static_cast<int32_t>(px), static_cast<int32_t>(py), 1,
                            node_color(i, communities, sheaf_scores, sheaf_threshold));
  }
  return out;
}

BrailleCanvas::LinePattern edge_pattern(core::EdgeType type) noexcept {
  switch (type) {
  case core::EdgeType::HNSW:
  case core::EdgeType::Physarum:
    return BrailleCanvas::LinePattern::Solid;
  case core::EdgeType::Original:
  case core::EdgeType::Manual:
    return BrailleCanvas::LinePattern::Paired;
  case core::EdgeType::Hallucinated:
    return BrailleCanvas::LinePattern::Dotted;
  }
  return BrailleCanvas::LinePattern::Solid;
}

namespace {

const char *type_label(core::EdgeType t) {
  switch (t) {
  case core::EdgeType::Original:     return "Original";
  case core::EdgeType::HNSW:         return "HNSW";
  case core::EdgeType::Hallucinated: return "Hallucinated";
  case core::EdgeType::Physarum:     return "Physarum";
  case core::EdgeType::Manual:       return "Manual";
  }
  return "unknown";
}

const char *shape_words(core::EdgeType t) {
  switch (edge_pattern(t)) {
  case BrailleCanvas::LinePattern::Solid:  return "solid line";
  case BrailleCanvas::LinePattern::Paired: return "paired marks";
  case BrailleCanvas::LinePattern::Dotted: return "dots";
  }
  return "solid line";
}

const char *meaning(core::EdgeType t) {
  switch (t) {
  case core::EdgeType::HNSW:         return "nearest-neighbor proximity";
  case core::EdgeType::Physarum:     return "flow route";
  case core::EdgeType::Original:     return "declared input relation";
  case core::EdgeType::Manual:       return "curated link";
  case core::EdgeType::Hallucinated: return "proposed link (a hypothesis)";
  }
  return "";
}

constexpr core::EdgeType kTypes[] = {core::EdgeType::HNSW, core::EdgeType::Physarum,
                                     core::EdgeType::Original, core::EdgeType::Manual,
                                     core::EdgeType::Hallucinated};

std::string fixed2(double v) {
  char buf[32];
  std::snprintf(buf, sizeof buf, "%.2f", v);
  return buf;
}

} // namespace

std::string render_legend() {
  std::string out = "Legend: ";
  bool first = true;
  for (const auto t : kTypes) {
    if (!first) out += "; ";
    first = false;
    out += std::string(shape_words(t)) + " = " + type_label(t) + " (" + meaning(t) + ")";
  }
  out += ". Canvas distance comes from a force layout and is not a measured distance.";
  return out;
}

std::string describe_graph(const core::Graph &graph, const std::vector<uint32_t> &communities,
                           std::size_t max_edges) {
  const uint32_t n = graph.num_nodes();
  // Each symmetric pair once (lower id first); one-sided arcs from their source.
  struct Row { uint32_t a, b; core::EdgeType type; float weight; bool directed; };
  std::vector<Row> rows;
  std::size_t by_type[5] = {0, 0, 0, 0, 0};
  for (uint32_t u = 0; u < n; ++u) {
    for (const auto &e : graph.neighbors(u)) {
      bool reverse = false;
      if (u != e.target) {
        for (const auto &r : graph.neighbors(e.target)) {
          if (r.target == u && r.type == e.type) { reverse = true; break; }
        }
      }
      if (reverse && u > e.target) continue;
      rows.push_back(Row{u, e.target, e.type, e.weight, !reverse && u != e.target});
      ++by_type[static_cast<uint8_t>(e.type) % 5];
    }
  }

  std::string out = "Graph view, text equivalent: " + std::to_string(n) + " nodes, " +
                    std::to_string(rows.size()) + " edges.\n";
  out += "Edges by relation:";
  bool any = false;
  for (const auto t : kTypes) {
    const std::size_t c = by_type[static_cast<uint8_t>(t) % 5];
    if (c == 0) continue;
    out += std::string(any ? ";" : "") + " " + std::to_string(c) + " " + type_label(t) + " (" +
           shape_words(t) + ", " + meaning(t) + ")";
    any = true;
  }
  out += any ? ".\n" : " none.\n";

  // Components over arcs taken as undirected.
  std::vector<std::vector<uint32_t>> und(n);
  for (const auto &r : rows) {
    if (r.a == r.b) continue;
    und[r.a].push_back(r.b);
    und[r.b].push_back(r.a);
  }
  std::vector<uint32_t> comp(n, UINT32_MAX);
  std::vector<uint32_t> sizes;
  uint32_t isolated = 0;
  for (uint32_t s = 0; s < n; ++s) {
    if (und[s].empty() && graph.degree(s) == 0) ++isolated;
    if (comp[s] != UINT32_MAX) continue;
    const auto id = static_cast<uint32_t>(sizes.size());
    sizes.push_back(0);
    std::vector<uint32_t> stack{s};
    comp[s] = id;
    while (!stack.empty()) {
      const uint32_t u = stack.back();
      stack.pop_back();
      ++sizes[id];
      for (const uint32_t v : und[u]) {
        if (comp[v] == UINT32_MAX) { comp[v] = id; stack.push_back(v); }
      }
    }
  }
  std::sort(sizes.begin(), sizes.end(), std::greater<>());
  const auto list_sizes = [](const std::vector<uint32_t> &v) {
    std::string s;
    const std::size_t shown = std::min<std::size_t>(v.size(), 8);
    for (std::size_t i = 0; i < shown; ++i) s += (i ? ", " : "") + std::to_string(v[i]);
    if (v.size() > shown) s += ", ...";
    return s;
  };
  out += "Components: " + std::to_string(sizes.size()) + " (largest sizes " + list_sizes(sizes) +
         "); isolated nodes: " + std::to_string(isolated) + ".\n";

  if (!communities.empty()) {
    std::vector<uint32_t> members;
    for (const uint32_t c : communities) {
      if (c >= members.size()) members.resize(c + 1, 0);
      ++members[c];
    }
    std::erase(members, 0u);
    std::sort(members.begin(), members.end(), std::greater<>());
    out += "Communities: " + std::to_string(members.size()) + " (largest sizes " +
           list_sizes(members) + ").\n";
  }

  std::vector<uint32_t> order(n);
  for (uint32_t i = 0; i < n; ++i) order[i] = i;
  std::stable_sort(order.begin(), order.end(),
                   [&](uint32_t a, uint32_t b) { return graph.degree(a) > graph.degree(b); });
  out += "Highest degree:";
  for (std::size_t i = 0; i < std::min<std::size_t>(order.size(), 5); ++i) {
    out += std::string(i ? "," : "") + " node " + std::to_string(order[i]) + " (" +
           std::to_string(graph.degree(order[i])) + ")";
  }
  out += order.empty() ? " none.\n" : ".\n";

  out += "Edges:\n";
  const std::size_t shown = std::min(rows.size(), max_edges);
  for (std::size_t i = 0; i < shown; ++i) {
    const auto &r = rows[i];
    out += "  node " + std::to_string(r.a) + (r.directed ? " to " : " and ") + "node " +
           std::to_string(r.b) + ": " + type_label(r.type) + ", " + shape_words(r.type) +
           ", weight " + fixed2(r.weight) + "\n";
  }
  if (rows.size() > shown) {
    out += "  and " + std::to_string(rows.size() - shown) + " more\n";
  }
  out += "Canvas positions come from a force layout; distance on the canvas is not a "
         "measured distance.";
  return out;
}

std::string render_graph(const core::Graph &graph, uint32_t canvas_w,
                       uint32_t canvas_h,
                       const std::vector<uint32_t> &communities,
                       bool ansi_color, ForceLayoutParams params) {
  if (canvas_w == 0 || canvas_h == 0 || canvas_w > kMaxRenderSide || canvas_h > kMaxRenderSide) {
    throw std::invalid_argument("render canvas " + std::to_string(canvas_w) + "x" + std::to_string(canvas_h) +
                                " is outside 1.." + std::to_string(kMaxRenderSide) + " on a side");
  }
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
