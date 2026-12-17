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
// T2-17 additions:
//   - Inspector write-through editing (label/tag, weight, community ID)
//     through a PropertyEditor callback the CLI wires to Curation.
//   - Live refresh: a background tick posts FTXUI events at the
//     [tui].refresh_rate_ms cap; the tick drives AutomataRunner steps
//     (coarser interval) and decays highlighted "pulse" edges so
//     evolution is visible.
//   - Custom panes: a registry of named render callables occupying the
//     lens slot (the plugin-pane hook); one built-in vector-stats pane.
//   - Bottom-pane escapes: ":quit", ":repl" (drop to the REPL without
//     quitting) and ":map" (return pane focus to the map).
//
// Thread safety:
//   NOT thread-safe. All methods must be called from a single thread.
//   FTXUI's ScreenInteractive handles its own event loop; the live
//   refresh thread only posts events (thread-safe) and never touches
//   app state.
//
// ============================================================================

#pragma once

#include "apeiron/core/Graph.hpp"
#include "apeiron/ui/BrailleCanvas.hpp"
#include "apeiron/ui/ForceLayout.hpp"
// draw_map + the standalone render_graph() entry point (headless, no FTXUI)
#include "apeiron/ui/GraphRender.hpp"

#include <cstddef>
#include <cstdint>
#include <expected>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace apeiron::ui {

// ---- Selected node info ----------------------------------------------------

/// One edge of the selected node, shown in the Inspector's edge list
/// (and the target of a weight edit).
struct EdgeSummary {
    uint32_t target = 0;
    float    weight = 0.0f;
    uint8_t  type   = 0;   ///< Raw core::EdgeType value
};

/// Information displayed in the Inspector pane when a node is selected.
struct NodeInfo {
    uint32_t node_id       = 0;
    EntityId entity_id     = kInvalidEntity;
    uint32_t degree        = 0;
    uint32_t community_id  = 0;
    float    sheaf_score   = 0.0f;
    std::string label;                       ///< Human-readable label/title
    std::string content_snippet;             ///< Truncated content preview
    std::vector<std::string> tags;          ///< Curation tags (first is the label fallback)
    std::vector<EdgeSummary> edges;           ///< Incident edges (capped by the resolver)
    std::vector<uint32_t> hallucinated_links; ///< CH-proposed neighbor IDs
};

// ---- Command handler callback ----------------------------------------------

/// Callback type for command-line input. Receives the command string and
/// returns the response to display.
using CommandHandler = std::function<std::string(const std::string& command)>;

/// True when a command handler response requests exiting the TUI: an exact,
/// case-insensitive match of "quit".
[[nodiscard]] bool is_quit_response(const std::string& response);

/// Callback to resolve node info for the Inspector pane.
using NodeInfoResolver = std::function<NodeInfo(uint32_t node_id)>;

/// Callback that completes the command input when TAB is pressed. Receives
/// the current input line and returns the completed line (the CLI wires
/// this to complete_input() from Shell.hpp). When unset, TAB keeps its
/// default focus-cycling behaviour.
using CompletionProvider =
    std::function<std::string(const std::string& line)>;

// ---- Inspector write-through editing (T2-17) --------------------------------

/// One inspector property edit request. `node_id` is the graph node index;
/// weight edits also name the other endpoint in `edge_target`.
struct PropertyEdit {
    enum class Field : uint8_t { LabelTag, Weight, Community };

    Field       field       = Field::LabelTag;
    uint32_t    node_id     = 0;
    uint32_t    edge_target = UINT32_MAX;  ///< Weight edits: the other endpoint
    std::string value;                    ///< Raw text typed by the user
};

/// Outcome of one property edit: a human-readable summary on success, or
/// an error message to show inline in the Inspector (errors leave the
/// arena untouched and the editor open).
using PropertyEditResult = std::expected<std::string, std::string>;

/// Write-through callback: applies one edit to the underlying arena. The
/// CLI wires this to the Curation free functions / ArenaSession entry
/// points; read-only sessions answer with the pinned error here (the
/// dashboard never mutates the arena itself).
using PropertyEditor = std::function<PropertyEditResult(const PropertyEdit&)>;

// ---- Custom panes (T2-17) ---------------------------------------------------

/// Render callable for a registered custom pane: returns styled lines for
/// the lens slot given the available content width. This is the slot that
/// plugin panes (UMAP, flow sim, ...) will plug into later.
using PaneRenderer =
    std::function<std::vector<struct InspectorLine>(uint32_t content_width)>;

/// Source of one node's dense embedding vector (nullptr when the node has
/// no vector). Backs the built-in vector-stats pane.
using NodeVectorSource = std::function<const float*(uint32_t node_id)>;

// ---- Inspector content ------------------------------------------------------

/// Styling hint for one line of Inspector pane content.
enum class InspectorLineKind {
    Normal,   ///< Plain text line
    Snippet,  ///< Content-snippet body (rendered dimmed)
    SheafOk,      ///< Sheaf score within threshold (rendered green)
    SheafBad,     ///< Sheaf score above threshold (rendered red, bold)
    Warning,      ///< Inconsistency warning marker (rendered red)
    Accent,       ///< Section accent header (rendered blue, after a separator)
    StatusOk,     ///< Edit/status success line (rendered green) — T2-17
};

/// One line of Inspector pane content: text plus a styling hint.
struct InspectorLine {
    std::string text;
    InspectorLineKind kind = InspectorLineKind::Normal;
};

// ---- Exit modes (T2-17) ------------------------------------------------------

/// Why the interactive loop ended. `Quit` leaves everything (the process
/// or the enclosing shell exits next); `ToRepl` drops to the plain
/// REPL with the session and executor kept alive.
enum class ExitMode { Quit, ToRepl };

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

    /// Publish an edited version of the shown graph (rows added or relations
    /// changed): the selection stays and the layout relaxes from the current
    /// positions, a fifth of the iterations from a tenth of the starting
    /// temperature, rather than starting over (spec UX-02).
    void update_graph(const core::Graph& graph);

    /// Set community/cluster IDs per node (for coloring).
    /// Vector must have size == graph.num_nodes().
    void set_communities(std::vector<uint32_t> communities);

    /// Set per-node sheaf consistency scores.
    /// Nodes with score > threshold are rendered in red (inconsistent).
    /// Vector must have size == graph.num_nodes().
    void set_sheaf_scores(std::vector<float> scores, float threshold = 1.0f);

    /// Set the command handler for the bottom REPL pane.
    void set_command_handler(CommandHandler handler);

    /// Set the number of command-history lines shown in the command pane
    /// (clamped to at least 1; default 4).
    void set_command_history_lines(size_t lines);

    /// Set the node info resolver for the Inspector pane.
    void set_node_info_resolver(NodeInfoResolver resolver);

    /// Set the TAB-completion provider for the command input.
    void set_completion_provider(CompletionProvider provider);

    // -- Layout control -------------------------------------------------------

    /// Set layout parameters and re-run layout on next render.
    void set_layout_params(ForceLayoutParams params);

    /// Trigger a layout recomputation (e.g., after graph topology changes).
    void relayout();

    // -- Inspector write-through editing (T2-17) ------------------------------

    /// Wire the write-through editor (label/tag, weight, community ID).
    /// Without it, begin_edit() refuses with an honest status message.
    void set_property_editor(PropertyEditor editor);

    /// Enter edit mode for one field on the selected node. Weight needs an
    /// incident edge (the first is picked); false when editing is
    /// unavailable (no editor, no selection, weight without edges).
    [[nodiscard]] bool begin_edit(PropertyEdit::Field field);

    /// Cycle the edit field ('e' outside the command input):
    /// off → label → weight → community → off. Weight is skipped when
    /// the selected node has no edges (status message says so).
    void cycle_edit_field();

    /// Cycle the edited edge among the selected node's incident edges
    /// (TAB while a weight edit is open). False when there is nothing
    /// to cycle (no open weight edit or no alternative edge).
    [[nodiscard]] bool cycle_edit_edge();

    /// Append typed text to the edit buffer (open editor only).
    void feed_edit_text(std::string_view text);

    /// Remove the last typed codepoint from the edit buffer.
    void backspace_edit_text();

    /// Close the open editor, discarding its buffer.
    void cancel_edit();

    /// Apply the open editor through the property editor callback. On
    /// success the editor closes and the summary becomes the status
    /// line; on error the editor stays open with the error inline.
    [[nodiscard]] PropertyEditResult apply_edit();

    /// The open edit field (nullopt when no editor is open).
    [[nodiscard]] std::optional<PropertyEdit::Field>
    edit_field() const noexcept;

    /// Current edit buffer text.
    [[nodiscard]] const std::string& edit_buffer() const noexcept;

    /// The other endpoint of the edge a weight edit applies to.
    [[nodiscard]] uint32_t edit_edge_target() const noexcept;

    /// Last inline edit/status message ("" when none).
    [[nodiscard]] const std::string& edit_status() const noexcept;

    /// True when the last status message was an error.
    [[nodiscard]] bool edit_status_is_error() const noexcept;

    // -- Custom panes (T2-17) ------------------------------------------------

    /// Register a named custom pane rendering into the lens slot. The pane
    /// becomes selectable with cycle_pane()/select_pane().
    void register_pane(std::string name, PaneRenderer renderer);

    /// Total panes in the lens slot (the built-in "lens" pane plus every
    /// registered custom pane).
    [[nodiscard]] size_t pane_count() const noexcept;

    /// Select the pane shown in the lens slot by index (0 = built-in
    /// lens). False when the index is out of range.
    [[nodiscard]] bool select_pane(size_t index);

    /// Cycle to the next lens-slot pane ('p' outside the command input).
    void cycle_pane();

    /// Name of the pane currently shown in the lens slot.
    [[nodiscard]] const std::string& current_pane_name() const noexcept;

    /// Lines of the current lens-slot pane (headless; the built-in pane
    /// contributes its stats block, a custom pane its renderer output).
    [[nodiscard]] std::vector<InspectorLine>
    lens_pane_lines(uint32_t content_width) const;

    /// Register the built-in vector-stats pane (per-dimension mean/std of
    /// the node embedding vectors) under the name "vector-stats".
    void enable_vector_stats_pane(NodeVectorSource source, uint32_t node_count,
                                 uint32_t dim);

    // -- Live refresh (T2-17) ---------------------------------------------------

    /// Visible-node ceiling of the map (spec UX-02; 0 = none, default
    /// 4,000): above it the map shows groups with member counts, the
    /// selected node's neighbourhood one by one, and the groups expanded
    /// on demand ('g' expands or folds the selected node's group).
    void set_visible_node_ceiling(uint32_t nodes);

    /// Expand or fold the group holding the selected node. Returns false
    /// when there is no selection or the map is not summarized.
    bool toggle_selected_group();

    /// What the last frame drew (groups with member counts when summarized).
    [[nodiscard]] const MapSummary& map_summary() const noexcept;

    /// Render cap for the live-refresh thread: one redraw-driving event
    /// posted per this many milliseconds (clamped to at least 1).
    void set_refresh_rate_ms(uint32_t ms);

    /// Interval for AutomataRunner steps driven by the tick (0 = stepping
    /// disabled; must be >= the refresh rate to mean anything).
    void set_automata_step_interval_ms(uint32_t ms);

    /// Owner access (spec ARC-04, wave 20): when set, run() calls `acquire`
    /// at the start of every input event and every frame and holds the
    /// returned token until that event or frame is done — the graph,
    /// executor and every callback (command handler, resolvers, automata
    /// stepper) then run inside the host's owner lane, so an IPC command
    /// or snapshot capture never overlaps them. The token is opaque (the
    /// CLI returns a core::OwnerLane::Access). Unset: no guarding.
    void set_access_guard(std::function<std::shared_ptr<void>()> acquire);

    /// One automata step: called by tick() when the step interval elapses.
    /// The CLI wires this to AutomataRunner::run_once() (the runner's own
    /// background thread stays stopped while the dashboard drives it).
    void set_automata_stepper(std::function<void()> stepper);

    /// One live-refresh tick at monotonic time `now_ms`. Fires the
    /// automata stepper when its (coarser) interval elapsed and decays
    /// pulse-edge highlights one step. Returns whether the stepper ran.
    /// Headless-testable with synthetic timestamps.
    [[nodiscard]] bool tick(uint64_t now_ms);

    /// Highlight these edges for a few ticks (AutomataRunner proposals).
    void set_pulse_edges(std::vector<std::pair<uint32_t, uint32_t>> edges);

    /// Pulse edges currently alive (for tests).
    [[nodiscard]] size_t pulse_edge_count() const noexcept;

    // -- Bottom pane / mode switch (T2-17) --------------------------------------

    /// Handle one bottom-pane input line exactly as Enter does in run():
    /// TUI-local escapes (":quit", ":repl", ":map") are consumed here,
    /// everything else goes to the command handler. Returns the response
    /// text for the history; may set the exit request read via
    /// exit_requested()/exit_mode(). Headless-testable.
    [[nodiscard]] std::string handle_command_pane_line(const std::string& line);

    /// True when the last handled line asked the loop to stop.
    [[nodiscard]] bool exit_requested() const noexcept;

    /// Why the loop should stop (meaningful only while exit_requested()).
    [[nodiscard]] ExitMode exit_mode() const noexcept;

    /// True once when ":map" asked for pane focus to return to the map
    /// (the interactive loop calls TakeFocus() on a lens control).
    [[nodiscard]] bool consume_map_focus_request();

    // -- Run ------------------------------------------------------------------

    /// Launch the interactive TUI. Blocks until the user quits ('q' outside
    /// the command input, the "quit" command, Ctrl-C) or asks to drop to
    /// the REPL (":repl" — see exit_mode()).
    void run();

    /// Render a single frame to a string (for testing without FTXUI event loop).
    /// Returns the Braille canvas as a UTF-8 string with ANSI color.
    [[nodiscard]] std::string render_frame(uint32_t canvas_w_chars,
                                           uint32_t canvas_h_chars) const;

    /// Build the Inspector pane content lines for the currently selected
    /// node (headless; the interactive pane renders these with styling).
    /// The content snippet is word-wrapped to `content_width` columns and
    /// capped at a few lines.
    [[nodiscard]] std::vector<InspectorLine>
    inspector_lines(uint32_t content_width = 22) const;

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

// ---- Built-in vector-stats pane (T2-17) ---------------------------------------

/// Lines for the built-in vector-stats pane: per-dimension mean and
/// standard deviation of the node embedding vectors (the VectorComponent
/// payload, delivered through `source`). Rows are capped at `max_rows`
/// with an overflow line; an absent source or zero dimension produces one
/// honest line instead.
[[nodiscard]] std::vector<InspectorLine>
vector_stats_pane_lines(NodeVectorSource source, uint32_t node_count,
                       uint32_t dim, uint32_t max_rows = 12);

} // namespace apeiron::ui
