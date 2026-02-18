// include/apeiron/ui/TuiApp.hpp
// ============================================================================
// Apeiron — TuiApp (Terminal User Interface Application)
// ============================================================================
//
// Integrates FTXUI with BrailleCanvas and ForceLayout to produce a four-pane
// terminal dashboard for interactive graph exploration.
//
// Pane layout:
//   ┌──────────┬────────────────────┬──────────┐
//   │  LENS    │       MAP          │INSPECTOR │
//   │ (params) │  (Braille canvas)  │(details) │
//   │          │                    │          │
//   ├──────────┴────────────────────┴──────────┤
//   │              COMMAND LINE                │
//   └──────────────────────────────────────────┘
//
// Technology:
//   - FTXUI for layout, event handling, and TrueColor rendering
//   - BrailleCanvas for sub-character resolution graph drawing
//   - ForceLayout for automatic node positioning
//
// Thread safety:
//   NOT thread-safe. All methods must be called from a single thread.
//   FTXUI's ScreenInteractive handles its own event loop.
//
// ============================================================================

#pragma once

#include "apeiron/core/Graph.hpp"
#include "apeiron/ui/BrailleCanvas.hpp"
#include "apeiron/ui/ForceLayout.hpp"

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace apeiron::ui {

// ---- Selected node info ----------------------------------------------------

/// Information displayed in the Inspector pane when a node is selected.
struct NodeInfo {
    uint32_t node_id       = 0;
    EntityId entity_id     = kInvalidEntity;
    uint32_t degree        = 0;
    uint32_t community_id  = 0;
    float    sheaf_score   = 0.0f;
    std::string label;                       ///< Human-readable label/title
    std::string content_snippet;             ///< Truncated content preview
    std::vector<uint32_t> hallucinated_links; ///< CH-proposed neighbor IDs
};

// ---- Command handler callback ----------------------------------------------

/// Callback type for command-line input. Receives the command string and
/// returns the response to display.
using CommandHandler = std::function<std::string(const std::string& command)>;

/// Callback to resolve node info for the Inspector pane.
using NodeInfoResolver = std::function<NodeInfo(uint32_t node_id)>;

// ---- TUI Application -------------------------------------------------------

/// FTXUI-based terminal dashboard for Apeiron graph exploration.
///
/// Usage:
/// @code
///   apeiron::core::Graph g(100);
///   // ... populate graph ...
///   TuiApp app;
///   app.set_graph(g);
///   app.set_command_handler([](const std::string& cmd) {
///       return "Response to: " + cmd;
///   });
///   app.run();  // Blocks until user quits
/// @endcode
class TuiApp {
public:
    TuiApp();
    ~TuiApp();

    // Non-copyable, movable
    TuiApp(const TuiApp&) = delete;
    TuiApp& operator=(const TuiApp&) = delete;
    TuiApp(TuiApp&&) noexcept;
    TuiApp& operator=(TuiApp&&) noexcept;

    // -- Data binding ---------------------------------------------------------

    /// Set the graph to visualize. Triggers layout recomputation.
    void set_graph(const core::Graph& graph);

    /// Set community/cluster IDs per node (for coloring).
    /// Vector must have size == graph.num_nodes().
    void set_communities(std::vector<uint32_t> communities);

    /// Set per-node sheaf consistency scores.
    /// Nodes with score > threshold are rendered in red (inconsistent).
    /// Vector must have size == graph.num_nodes().
    void set_sheaf_scores(std::vector<float> scores, float threshold = 1.0f);

    /// Set the command handler for the bottom REPL pane.
    void set_command_handler(CommandHandler handler);

    /// Set the node info resolver for the Inspector pane.
    void set_node_info_resolver(NodeInfoResolver resolver);

    // -- Layout control -------------------------------------------------------

    /// Set layout parameters and re-run layout on next render.
    void set_layout_params(ForceLayoutParams params);

    /// Trigger a layout recomputation (e.g., after graph topology changes).
    void relayout();

    // -- Run ------------------------------------------------------------------

    /// Launch the interactive TUI. Blocks until the user presses 'q' or Ctrl-C.
    void run();

    /// Render a single frame to a string (for testing without FTXUI event loop).
    /// Returns the Braille canvas as a UTF-8 string with ANSI color.
    [[nodiscard]] std::string render_frame(uint32_t canvas_w_chars,
                                           uint32_t canvas_h_chars) const;

    // -- State queries --------------------------------------------------------

    /// Currently selected node (or UINT32_MAX if none).
    [[nodiscard]] uint32_t selected_node() const noexcept;

    /// Select a node by ID (for programmatic control / testing).
    void select_node(uint32_t node_id);

    /// Get current node positions (read-only).
    [[nodiscard]] const std::vector<NodePos>& node_positions() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// ---- Standalone rendering (no FTXUI) ----------------------------------------

/// Render a graph to a Braille canvas string without launching the TUI.
/// Useful for headless/batch rendering or testing.
///
/// @param graph      The graph to render.
/// @param canvas_w   Canvas width in pixels (Braille cells = w/2).
/// @param canvas_h   Canvas height in pixels (Braille cells = h/4).
/// @param communities Optional community IDs for node coloring.
/// @param ansi_color  Include ANSI 24-bit color escapes.
/// @param params      Layout parameters (pass default for auto).
/// @return UTF-8 string with Braille rendering.
[[nodiscard]] std::string render_graph(
    const core::Graph& graph,
    uint32_t canvas_w = 160,
    uint32_t canvas_h = 100,
    const std::vector<uint32_t>& communities = {},
    bool ansi_color = false,
    ForceLayoutParams params = {});

} // namespace apeiron::ui
