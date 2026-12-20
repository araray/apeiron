// tests/test_tui_app.cpp
// ============================================================================
// Apeiron — TuiApp Tests (Headless / No FTXUI Event Loop)
// ============================================================================
//
// These tests exercise TuiApp's programmatic API and headless rendering
// without launching the interactive FTXUI event loop. They verify data
// binding, layout triggering, selection state, and Braille canvas output.
//
// T2-17 additions:
//   - Inspector write-through editing: the edit model (begin/feed/apply,
//     guards, field cycling) headlessly, and the arena-backed editor
//     (mirrored from main.cpp's wiring) against a real ArenaSession —
//     tags, edge weights, community persistence, read-only refusal.
//   - Custom pane registry + the built-in vector-stats pane.
//   - The live-refresh tick: automata step interval + pulse-edge decay.
//   - Bottom-pane escapes: :quit/:repl/:map vs. command handler
//     fall-through.
//
// ============================================================================

#include "apeiron/ui/TuiApp.hpp"
#include "apeiron/core/Graph.hpp"
#include "apeiron/ArenaSession.hpp"
#include "apeiron/core/HyperArena.hpp"
#include "apeiron/systems/Curation.hpp"
#include "apeiron/systems/Ingest.hpp"
#include "apeiron/systems/TopologyPersistence.hpp"
#include "test_helpers.hpp"

#include <gtest/gtest.h>

#include <cmath>

#include <array>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

using namespace apeiron;
using namespace apeiron::ui;
using namespace apeiron::core;
using apeiron::test::TempFile;

// ============================================================================
// Helper: graph builders
// ============================================================================

/// Simple triangle graph: 0—1—2—0.
static Graph make_triangle() {
    Graph g(3);
    g.add_edge(0, 1);
    g.add_edge(1, 2);
    g.add_edge(2, 0);
    return g;
}

/// Path graph: 0—1—2—...—(n-1).
static Graph make_path(uint32_t n) {
    Graph g(n);
    for (uint32_t i = 0; i + 1 < n; i++) {
        g.add_edge(i, i + 1);
    }
    return g;
}

// ============================================================================
// Construction & Move Semantics
// ============================================================================

TEST(TuiApp, DefaultConstruction) {
    TuiApp app;
    EXPECT_EQ(app.selected_node(), UINT32_MAX);
    EXPECT_TRUE(app.node_positions().empty());
}

TEST(TuiApp, MoveConstruction) {
    TuiApp app1;
    auto g = make_triangle();
    app1.set_graph(g);
    EXPECT_EQ(app1.node_positions().size(), 3u);

    TuiApp app2(std::move(app1));
    EXPECT_EQ(app2.node_positions().size(), 3u);
}

TEST(TuiApp, MoveAssignment) {
    TuiApp app1, app2;
    auto g = make_triangle();
    app1.set_graph(g);

    app2 = std::move(app1);
    EXPECT_EQ(app2.node_positions().size(), 3u);
}

// ============================================================================
// Data Binding
// ============================================================================

TEST(TuiApp, SetGraph_TriggersLayout) {
    TuiApp app;
    auto g = make_path(10);
    app.set_graph(g);
    // Layout should have been computed — positions available
    EXPECT_EQ(app.node_positions().size(), 10u);
}

TEST(TuiApp, SetGraph_ResetsSelection) {
    TuiApp app;
    auto g = make_path(5);
    app.set_graph(g);
    app.select_node(2);
    EXPECT_EQ(app.selected_node(), 2u);

    // Setting a new graph should reset selection
    auto g2 = make_triangle();
    app.set_graph(g2);
    EXPECT_EQ(app.selected_node(), UINT32_MAX);
}

TEST(TuiApp, UpdateGraph_KeepsTheSelectionAndThePicture) {
    // UX-02: an edited graph relaxes from the shown layout instead of
    // starting over, so the picture stays where the reader was looking.
    TuiApp app;
    auto g = make_path(40);
    app.set_graph(g);
    app.select_node(12);
    const auto before = app.node_positions();
    auto edited = make_path(41);
    edited.add_edge(40, 12);
    edited.add_edge(3, 30);
    app.update_graph(edited);
    EXPECT_EQ(app.selected_node(), 12u);
    ASSERT_EQ(app.node_positions().size(), 41u);
    const auto mean_move = [&](const std::vector<NodePos>& after) {
        double s = 0.0;
        for (uint32_t i = 0; i < 40; ++i)
            s += std::hypot(after[i].x - before[i].x, after[i].y - before[i].y);
        return s / 40.0;
    };
    const double warm = mean_move(app.node_positions());
    // The relax is a fifth of the default 100 iterations from a tenth of the
    // default starting temperature √(200² + 200²)/10, and a step moves a node
    // at most the temperature: 20 steps from 2.83.
    const double bound = 20.0 * std::sqrt(200.0 * 200.0 * 2.0) / 100.0;
    for (uint32_t i = 0; i < 40; ++i)
        EXPECT_LE(std::hypot(app.node_positions()[i].x - before[i].x, app.node_positions()[i].y - before[i].y),
                  bound + 1e-3) << i;
    TuiApp cold;
    cold.set_graph(edited);
    EXPECT_LT(warm, mean_move(cold.node_positions()) / 2.0);
    EXPECT_FALSE(app.render_frame(40, 12).empty());
    // A selection the edited graph no longer has is cleared.
    app.select_node(40);
    auto smaller = make_path(20);
    app.update_graph(smaller);
    EXPECT_EQ(app.selected_node(), UINT32_MAX);
    EXPECT_EQ(app.node_positions().size(), 20u);
}

// ============================================================================
// Node Selection
// ============================================================================

TEST(TuiApp, SelectNode_RoundTrip) {
    TuiApp app;
    auto g = make_path(5);
    app.set_graph(g);

    app.select_node(3);
    EXPECT_EQ(app.selected_node(), 3u);

    app.select_node(0);
    EXPECT_EQ(app.selected_node(), 0u);
}

TEST(TuiApp, SelectNode_InvalidId_Stored) {
    // Selecting an out-of-range node — the app stores it
    // (render_frame handles the check gracefully).
    TuiApp app;
    auto g = make_triangle();
    app.set_graph(g);
    app.select_node(999);
    EXPECT_EQ(app.selected_node(), 999u);
}

// ============================================================================
// Headless Rendering
// ============================================================================

TEST(TuiApp, RenderFrame_NonEmpty) {
    TuiApp app;
    auto g = make_path(5);
    app.set_graph(g);
    // 40 char columns × 10 char rows → 80px × 40px canvas
    auto frame = app.render_frame(40, 10);
    EXPECT_FALSE(frame.empty());
    // Should contain at least some Braille characters
    // Braille blank in UTF-8 is 0xE2 0xA0 0x80; any Braille char starts with 0xE2 0xA0
    EXPECT_NE(frame.find('\n'), std::string::npos); // Multi-line output
}

TEST(TuiApp, RenderFrame_EmptyGraph_NoCrash) {
    TuiApp app;
    Graph g(0);
    app.set_graph(g);
    auto frame = app.render_frame(40, 10);
    // Should not crash, may return empty or blank Braille
    // Just verify it returns without error
    SUCCEED();
}

TEST(TuiApp, RenderFrame_WithCommunities) {
    TuiApp app;
    auto g = make_path(4);
    app.set_graph(g);
    app.set_communities({0, 0, 1, 1});
    // Should render without crash — communities affect color only
    auto frame = app.render_frame(40, 10);
    EXPECT_FALSE(frame.empty());
}

TEST(TuiApp, RenderFrame_WithSelectedNode) {
    TuiApp app;
    auto g = make_triangle();
    app.set_graph(g);
    app.select_node(1);
    // Selected node renders as a larger filled circle (yellow)
    auto frame = app.render_frame(40, 10);
    EXPECT_FALSE(frame.empty());
}

// ============================================================================
// Standalone render_graph()
// ============================================================================

TEST(TuiApp, RenderGraph_Standalone_NonEmpty) {
    auto g = make_path(5);
    auto output = render_graph(g, 80, 40);
    EXPECT_FALSE(output.empty());
}

TEST(TuiApp, RenderGraph_RefusesASideOutsideTheCanvasLimit) {
    // `aprn render -w -1` passed 4294967295 here and crashed.
    auto g = make_path(5);
    EXPECT_THROW((void)render_graph(g, 0, 40), std::invalid_argument);
    EXPECT_THROW((void)render_graph(g, 80, 0), std::invalid_argument);
    EXPECT_THROW((void)render_graph(g, kMaxRenderSide + 1, 40), std::invalid_argument);
    EXPECT_THROW((void)render_graph(g, 80, UINT32_MAX), std::invalid_argument);
    EXPECT_FALSE(render_graph(g, kMaxRenderSide, 4).empty());
}

TEST(TuiApp, RenderGraph_EmptyGraph_Empty) {
    Graph g(0);
    auto output = render_graph(g);
    EXPECT_TRUE(output.empty());
}

TEST(TuiApp, RenderGraph_WithCommunities) {
    auto g = make_triangle();
    std::vector<uint32_t> comms = {0, 1, 2};
    auto output = render_graph(g, 80, 40, comms, false);
    EXPECT_FALSE(output.empty());
}

TEST(TuiApp, RenderGraph_WithANSIColor) {
    auto g = make_triangle();
    auto output = render_graph(g, 80, 40, {}, true);
    // Should contain ANSI escape sequences
    EXPECT_NE(output.find("\033["), std::string::npos);
}

// ============================================================================
// Node Info Resolution
// ============================================================================

TEST(TuiApp, NodeInfoResolver_DefaultResolver) {
    // When no custom resolver is set, render_frame should still work
    TuiApp app;
    auto g = make_triangle();
    app.set_graph(g);
    app.select_node(0);
    auto frame = app.render_frame(40, 10);
    EXPECT_FALSE(frame.empty());
}

TEST(TuiApp, NodeInfoResolver_Custom) {
    TuiApp app;
    auto g = make_triangle();
    app.set_graph(g);

    bool resolver_called = false;
    app.set_node_info_resolver([&](uint32_t id) -> NodeInfo {
        resolver_called = true;
        NodeInfo info;
        info.node_id = id;
        info.label = "Custom-" + std::to_string(id);
        return info;
    });

    // Trigger resolve via render_frame with a selected node
    // Note: render_frame uses BrailleCanvas (headless), not FTXUI,
    // so the resolver is only called via the FTXUI run() path.
    // But we verify the resolver is set and callable directly.
    app.select_node(1);
    // The headless path doesn't call the resolver (no Inspector pane),
    // so we just verify it compiles and doesn't crash.
    auto frame = app.render_frame(40, 10);
    EXPECT_FALSE(frame.empty());
}

// ============================================================================
// Layout Control
// ============================================================================

TEST(TuiApp, Relayout_DoesNotCrash) {
    TuiApp app;
    auto g = make_path(5);
    app.set_graph(g);
    auto pos1 = app.node_positions();

    // Force relayout with different params
    ForceLayoutParams p;
    p.seed = 999;
    p.iterations = 50;
    app.set_layout_params(p);
    app.relayout();

    auto pos2 = app.node_positions();
    EXPECT_EQ(pos2.size(), 5u);
}

// ============================================================================
// Command Handler
// ============================================================================

TEST(TuiApp, SetCommandHandler_NoThrow) {
    TuiApp app;
    bool handler_set = false;
    app.set_command_handler([&](const std::string& cmd) -> std::string {
        handler_set = true;
        return "Response to: " + cmd;
    });
    // Handler only invoked via the interactive run() loop, but
    // verify setting it doesn't crash.
    SUCCEED();
}

TEST(TuiApp, SetCommandHistoryLines_NoThrow) {
    TuiApp app;
    app.set_command_history_lines(0); // Clamped to >= 1
    app.set_command_history_lines(8);
    SUCCEED();
}

// ============================================================================
// Quit Response Matching
// ============================================================================

TEST(TuiApp, QuitResponse_ExactCaseInsensitive) {
    EXPECT_TRUE(is_quit_response("quit"));
    EXPECT_TRUE(is_quit_response("QUIT"));
    EXPECT_TRUE(is_quit_response("Quit"));
    EXPECT_TRUE(is_quit_response("qUiT"));
}

TEST(TuiApp, QuitResponse_NoSubstringMatch) {
    EXPECT_FALSE(is_quit_response(""));
    EXPECT_FALSE(is_quit_response("quitting"));
    EXPECT_FALSE(is_quit_response("quit now"));
    EXPECT_FALSE(is_quit_response("say quit"));
    EXPECT_FALSE(is_quit_response("quitted"));
    EXPECT_FALSE(is_quit_response("exit"));
    EXPECT_FALSE(is_quit_response("q"));
}

// ============================================================================
// Inspector Content (content snippet rendering)
// ============================================================================

TEST(TuiApp, InspectorLines_NoSelection) {
    TuiApp app;
    auto g = make_triangle();
    app.set_graph(g);
    auto lines = app.inspector_lines();
    ASSERT_FALSE(lines.empty());
    EXPECT_EQ(lines.front().text, "No node selected");
    EXPECT_EQ(lines.front().kind, InspectorLineKind::Normal);
}

TEST(TuiApp, InspectorLines_DefaultResolver) {
    TuiApp app;
    auto g = make_triangle();
    app.set_graph(g);
    app.select_node(2);
    auto lines = app.inspector_lines();

    bool has_id = false, has_label = false;
    for (const auto& line : lines) {
        if (line.text == "ID:    2") has_id = true;
        if (line.text == "Label: Node 2") has_label = true;
    }
    EXPECT_TRUE(has_id);
    EXPECT_TRUE(has_label);
}

TEST(TuiApp, InspectorLines_SnippetRendered) {
    TuiApp app;
    auto g = make_triangle();
    app.set_graph(g);
    app.set_node_info_resolver([](uint32_t id) -> NodeInfo {
        NodeInfo info;
        info.node_id = id;
        info.label = "Doc";
        info.content_snippet = "alpha beta gamma delta epsilon zeta eta theta";
        return info;
    });
    app.select_node(1);

    const uint32_t width = 10;
    auto lines = app.inspector_lines(width);

    // Snippet lines sit between the Label and Deg lines, word-wrapped to the
    // pane width and capped at a few lines with an ellipsized last line.
    int label_idx = -1, deg_idx = -1;
    std::vector<std::pair<size_t, const InspectorLine*>> snippets;
    for (size_t i = 0; i < lines.size(); i++) {
        if (lines[i].text.rfind("Label:", 0) == 0) label_idx = static_cast<int>(i);
        if (lines[i].text.rfind("Deg:", 0) == 0) deg_idx = static_cast<int>(i);
        if (lines[i].kind == InspectorLineKind::Snippet)
            snippets.emplace_back(i, &lines[i]);
    }
    ASSERT_GE(label_idx, 0);
    ASSERT_GT(deg_idx, label_idx);
    ASSERT_FALSE(snippets.empty());
    ASSERT_LE(snippets.size(), 3u);
    for (const auto& [idx, line] : snippets) {
        EXPECT_GT(static_cast<int>(idx), label_idx);
        EXPECT_LT(static_cast<int>(idx), deg_idx);
        EXPECT_LE(line->text.size(), width);
    }
    // Last line is ellipsized (truncated) — "…" as UTF-8.
    const auto& last = snippets.back().second->text;
    ASSERT_GE(last.size(), 3u);
    EXPECT_EQ(last.compare(last.size() - 3, 3, "\u2026"), 0);
}

TEST(TuiApp, InspectorLines_SnippetShort_FitsOneLine) {
    TuiApp app;
    auto g = make_triangle();
    app.set_graph(g);
    app.set_node_info_resolver([](uint32_t id) -> NodeInfo {
        NodeInfo info;
        info.node_id = id;
        info.label = "Doc";
        info.content_snippet = "hello world";
        return info;
    });
    app.select_node(0);

    auto lines = app.inspector_lines(20);
    std::vector<const InspectorLine*> snippets;
    for (const auto& line : lines) {
        if (line.kind == InspectorLineKind::Snippet) snippets.push_back(&line);
    }
    ASSERT_EQ(snippets.size(), 1u);
    EXPECT_EQ(snippets[0]->text, "hello world");
}

TEST(TuiApp, InspectorLines_NoSnippet_NoSnippetLines) {
    TuiApp app;
    auto g = make_triangle();
    app.set_graph(g);
    app.select_node(0);
    auto lines = app.inspector_lines();
    for (const auto& line : lines) {
        EXPECT_NE(line.kind, InspectorLineKind::Snippet);
    }
}

TEST(TuiApp, InspectorLines_SheafInconsistent) {
    TuiApp app;
    auto g = make_triangle();
    app.set_graph(g);
    app.set_sheaf_scores({0.2f, 1.5f, 0.3f}, 1.0f);
    app.select_node(1);
    auto lines = app.inspector_lines();

    bool has_bad = false, has_warning = false;
    for (const auto& line : lines) {
        if (line.kind == InspectorLineKind::SheafBad) has_bad = true;
        if (line.kind == InspectorLineKind::Warning) has_warning = true;
    }
    EXPECT_TRUE(has_bad);
    EXPECT_TRUE(has_warning);
}

// ============================================================================
// T2-17: Inspector edit model (headless, no arena)
// ============================================================================

TEST(TuiApp, BeginEdit_Guards) {
    TuiApp app;
    auto g = make_triangle();
    app.set_graph(g);

    // No editor wired → refused, honest status.
    EXPECT_FALSE(app.begin_edit(PropertyEdit::Field::LabelTag));
    EXPECT_TRUE(app.edit_status_is_error());
    EXPECT_NE(app.edit_status(), "");

    // Editor wired but no selection → refused.
    app.set_property_editor([](const PropertyEdit&) -> PropertyEditResult {
        return "ok";
    });
    EXPECT_FALSE(app.begin_edit(PropertyEdit::Field::LabelTag));
    EXPECT_TRUE(app.edit_status_is_error());

    // Selection but no edges → weight refused, label fine.
    app.select_node(0);
    Graph lone(2);  // Two nodes, no edges.
    TuiApp app2;
    app2.set_graph(lone);
    app2.set_property_editor([](const PropertyEdit&) -> PropertyEditResult {
        return "ok";
    });
    app2.select_node(0);
    EXPECT_TRUE(app2.begin_edit(PropertyEdit::Field::LabelTag));
    EXPECT_FALSE(app2.begin_edit(PropertyEdit::Field::Weight));
    EXPECT_TRUE(app2.edit_status_is_error());

    // Weight with an edge present succeeds and picks the first target.
    EXPECT_TRUE(app.begin_edit(PropertyEdit::Field::Weight));
    EXPECT_EQ(app.edit_field(), PropertyEdit::Field::Weight);
    EXPECT_NE(app.edit_edge_target(), UINT32_MAX);
}

TEST(TuiApp, FeedAndBackspace_EditBuffer) {
    TuiApp app;
    auto g = make_triangle();
    app.set_graph(g);
    app.set_property_editor([](const PropertyEdit&) -> PropertyEditResult {
        return "ok";
    });
    app.select_node(1);

    ASSERT_TRUE(app.begin_edit(PropertyEdit::Field::LabelTag));
    EXPECT_TRUE(app.edit_buffer().empty());

    app.feed_edit_text("hi");
    EXPECT_EQ(app.edit_buffer(), "hi");
    app.feed_edit_text(" ←there");  // Multi-codepoint append.
    EXPECT_EQ(app.edit_buffer(), "hi ←there");
    app.backspace_edit_text();  // Pops one codepoint ("e").
    EXPECT_EQ(app.edit_buffer(), "hi ←ther");

    // Backspace on an empty buffer is a no-op; feeding when no editor is
    // open is a no-op too.
    for (int i = 0; i < 32; i++) app.backspace_edit_text();
    EXPECT_TRUE(app.edit_buffer().empty());
    app.cancel_edit();
    app.feed_edit_text("ignored");
    EXPECT_TRUE(app.edit_buffer().empty());
}

TEST(TuiApp, CycleEditField_LabelWeightCommunityOff) {
    TuiApp app;
    auto g = make_triangle();  // Node 1 has edges 0 and 2.
    app.set_graph(g);
    app.set_property_editor([](const PropertyEdit&) -> PropertyEditResult {
        return "ok";
    });
    app.select_node(1);

    // off → label → weight → community → off
    app.cycle_edit_field();
    EXPECT_EQ(app.edit_field(), PropertyEdit::Field::LabelTag);
    app.cycle_edit_field();
    EXPECT_EQ(app.edit_field(), PropertyEdit::Field::Weight);
    app.cycle_edit_field();
    EXPECT_EQ(app.edit_field(), PropertyEdit::Field::Community);
    app.cycle_edit_field();
    EXPECT_EQ(app.edit_field(), std::nullopt);
}

TEST(TuiApp, CycleEditEdge_TogglesBetweenEdges) {
    TuiApp app;
    auto g = make_triangle();
    app.set_graph(g);
    app.set_property_editor([](const PropertyEdit&) -> PropertyEditResult {
        return "ok";
    });
    app.select_node(1);

    // Not while another field is open.
    EXPECT_FALSE(app.cycle_edit_edge());

    ASSERT_TRUE(app.begin_edit(PropertyEdit::Field::Weight));
    const uint32_t first = app.edit_edge_target();
    EXPECT_TRUE(app.cycle_edit_edge());
    const uint32_t second = app.edit_edge_target();
    EXPECT_NE(first, second);
    EXPECT_TRUE(app.cycle_edit_edge());
    EXPECT_EQ(app.edit_edge_target(), first);

    // A node with a single edge has no alternative to cycle to.
    TuiApp app2;
    Graph path = make_path(3);  // Node 0's only edge is → 1.
    app2.set_graph(path);
    app2.set_property_editor([](const PropertyEdit&) -> PropertyEditResult {
        return "ok";
    });
    app2.select_node(0);
    ASSERT_TRUE(app2.begin_edit(PropertyEdit::Field::Weight));
    EXPECT_FALSE(app2.cycle_edit_edge());
}

TEST(TuiApp, ApplyEdit_SuccessClosesEditor) {
    TuiApp app;
    auto g = make_triangle();
    app.set_graph(g);

    PropertyEdit seen;
    app.set_property_editor([&seen](const PropertyEdit& edit) -> PropertyEditResult {
        seen = edit;
        return "applied: " + edit.value;
    });
    app.select_node(2);

    ASSERT_TRUE(app.begin_edit(PropertyEdit::Field::LabelTag));
    app.feed_edit_text("note");
    auto result = app.apply_edit();
    ASSERT_TRUE(result.has_value());
    EXPECT_EQ(result.value(), "applied: note");

    // The editor saw the selected node and the typed text.
    EXPECT_EQ(seen.node_id, 2u);
    EXPECT_EQ(seen.field, PropertyEdit::Field::LabelTag);
    EXPECT_EQ(seen.value, "note");
    EXPECT_EQ(seen.edge_target, UINT32_MAX);

    // Success closes the editor and becomes the status line.
    EXPECT_EQ(app.edit_field(), std::nullopt);
    EXPECT_FALSE(app.edit_status_is_error());
    EXPECT_EQ(app.edit_status(), "applied: note");

    // The inspector renders the success as a StatusOk line.
    bool has_ok = false;
    for (const auto& line : app.inspector_lines()) {
        if (line.kind == InspectorLineKind::StatusOk) has_ok = true;
    }
    EXPECT_TRUE(has_ok);
}

TEST(TuiApp, ApplyEdit_ErrorKeepsEditorOpen) {
    TuiApp app;
    auto g = make_triangle();
    app.set_graph(g);
    app.set_property_editor([](const PropertyEdit&) -> PropertyEditResult {
        return std::unexpected(std::string("bad value"));
    });
    app.select_node(0);

    ASSERT_TRUE(app.begin_edit(PropertyEdit::Field::LabelTag));
    app.feed_edit_text("x");
    auto result = app.apply_edit();
    ASSERT_FALSE(result.has_value());
    EXPECT_EQ(result.error(), "bad value");

    // The editor stays open with the error inline.
    EXPECT_EQ(app.edit_field(), PropertyEdit::Field::LabelTag);
    EXPECT_TRUE(app.edit_status_is_error());
    bool has_warning = false;
    for (const auto& line : app.inspector_lines()) {
        if (line.kind == InspectorLineKind::Warning) has_warning = true;
    }
    EXPECT_TRUE(has_warning);
}

TEST(TuiApp, ApplyEdit_NoEditor_NoEditInProgress) {
    TuiApp app;
    auto g = make_triangle();
    app.set_graph(g);
    app.select_node(0);
    auto result = app.apply_edit();
    ASSERT_FALSE(result.has_value());
    EXPECT_EQ(app.edit_field(), std::nullopt);
}

TEST(TuiApp, InspectorLines_EditBlock) {
    TuiApp app;
    auto g = make_triangle();
    app.set_graph(g);
    app.set_property_editor([](const PropertyEdit&) -> PropertyEditResult {
        return "ok";
    });
    app.select_node(1);

    ASSERT_TRUE(app.begin_edit(PropertyEdit::Field::LabelTag));
    app.feed_edit_text("abc");
    bool has_editor = false, has_buffer = false, has_hint = false;
    for (const auto& line : app.inspector_lines()) {
        if (line.text == "Edit: label/tag") has_editor = true;
        if (line.text == "> abc▏") has_buffer = true;
        if (line.text.find("[Enter] apply") != std::string::npos) has_hint = true;
    }
    EXPECT_TRUE(has_editor);
    EXPECT_TRUE(has_buffer);
    EXPECT_TRUE(has_hint);

    // Weight edits additionally name the edge under edit.
    ASSERT_TRUE(app.begin_edit(PropertyEdit::Field::Weight));
    bool has_edge = false;
    for (const auto& line : app.inspector_lines()) {
        if (line.text.rfind("Edge: 1 → ", 0) == 0) has_edge = true;
    }
    EXPECT_TRUE(has_edge);
}

// ============================================================================
// T2-17: arena-backed inspector editing (write-through)
// ============================================================================

/// Fixture: one temp arena seeded with two documents (mirrors the CQL DML
/// fixture), opened per test as a writable or read-only ArenaSession, with
/// a property editor wired exactly like run_tui_dashboard does in
/// main.cpp (mirrored here because tests cannot reach the CLI's anonymous
/// namespace).
class TuiEditTest : public ::testing::Test {
protected:
    static constexpr uint32_t kDim = 16;

    void SetUp() override {
        core::ArenaOptions opts;
        opts.path = arena_file_.path();
        opts.size_mb = 16;
        opts.entity_capacity = 10'000;
        opts.create_if_missing = true;
        arena_ = std::make_unique<core::HyperArena>(opts);

        // Two JSONL lines → two documents → two chunks → entities 0 and 1.
        TempFile doc(".jsonl");
        {
            std::ofstream out(doc.path());
            out << "{\"text\": \"first seeded document body, long enough\"}\n"
                << "{\"text\": \"second seeded document body, long enough\"}\n";
        }
        auto embedder =
            std::make_unique<systems::StubEmbeddingProvider>(kDim, 7);
        systems::IngestConfig cfg;
        cfg.graph_k = 4;
        systems::IngestPipeline pipeline(*arena_, std::move(embedder), cfg);
        ASSERT_TRUE(pipeline.ingest_file(doc.path()).has_value());
        arena_->flush();
    }

    std::optional<ArenaSession> open_session(bool writable) {
        ArenaSession::Options opts;
        opts.read_only = !writable;
        return ArenaSession::open(arena_file_.string(), opts);
    }

    /// Mirror of run_tui_dashboard's property editor wiring (main.cpp).
    static void wire_editor(TuiApp& app, ArenaSession& session) {
        app.set_property_editor(
            [&session](const PropertyEdit& edit) -> PropertyEditResult {
            auto& graph = session.graph();
            auto& communities = session.communities();
            if (session.arena().read_only()) {
                return std::unexpected(std::string(
                    "arena opened read-only; restart tui with a writable "
                    "session"));
            }
            const auto entity = session.entity_of(edit.node_id);
            if (entity == kInvalidEntity) {
                return std::unexpected(
                    std::string("node has no arena entity"));
            }
            switch (edit.field) {
            case PropertyEdit::Field::LabelTag: {
                if (edit.value.empty()) {
                    return std::unexpected(std::string("empty tag"));
                }
                const std::vector<std::string> tags{edit.value};
                auto result = systems::set_tags(session, entity, tags);
                if (!result) return std::unexpected(result.error());
                return "tag set";
            }
            case PropertyEdit::Field::Weight: {
                if (edit.edge_target == UINT32_MAX ||
                    edit.edge_target >= graph.num_nodes()) {
                    return std::unexpected(
                        std::string("no edge selected"));
                }
                const auto other = session.entity_of(edit.edge_target);
                if (other == kInvalidEntity) {
                    return std::unexpected(
                        std::string("node has no arena entity"));
                }
                auto half_type = [&graph](uint32_t u, uint32_t v) -> int {
                    for (const auto& e : graph.neighbors(u)) {
                        if (e.target == v) return static_cast<int>(e.type);
                    }
                    return -1;
                };
                const int ab = half_type(edit.node_id, edit.edge_target);
                const int ba = half_type(edit.edge_target, edit.node_id);
                if (ab < 0 || ab != ba) {
                    return std::unexpected(
                        std::string("edge pair is asymmetric"));
                }
                char* end = nullptr;
                const float weight = std::strtof(edit.value.c_str(), &end);
                if (end == edit.value.c_str() || *end != '\0') {
                    return std::unexpected(
                        std::string("weight must be a positive number"));
                }
                auto set = systems::set_relation_weight(
                    session, entity, other, static_cast<uint8_t>(ab), weight);
                if (!set) return std::unexpected(set.error());
                return "weight set";
            }
            case PropertyEdit::Field::Community: {
                char* end = nullptr;
                const unsigned long long value =
                    std::strtoull(edit.value.c_str(), &end, 10);
                if (end == edit.value.c_str() || *end != '\0' ||
                    value > 0xFFFFFFFFULL) {
                    return std::unexpected(
                        std::string("community must be a number"));
                }
                const uint32_t community = static_cast<uint32_t>(value);
                systems::NodeEntityFn node_entity =
                    [entity](uint32_t) { return entity; };
                const bool persisted = systems::persist_communities(
                    session.arena(),
                    std::span<const uint32_t>{&community, 1},
                    node_entity);
                if (!persisted) {
                    return std::unexpected(
                        std::string("community not persisted"));
                }
                if (edit.node_id < communities.size()) {
                    communities[edit.node_id] = community;
                }
                session.arena().flush();
                (void)systems::append_provenance_line(
                    session.arena().path(), "community", entity,
                    "{\"community\":" + std::to_string(community) + "}");
                return "community set";
            }
            }
            return std::unexpected(std::string("unknown edit field"));
        });
    }

    TempFile arena_file_{".aprn"};
    std::unique_ptr<core::HyperArena> arena_;
};

TEST_F(TuiEditTest, LabelEdit_PersistsTag) {
    auto session = open_session(true);
    ASSERT_TRUE(session.has_value());
    TuiApp app;
    app.set_graph(session->graph());
    wire_editor(app, *session);

    app.select_node(0);
    ASSERT_TRUE(app.begin_edit(PropertyEdit::Field::LabelTag));
    app.feed_edit_text("curated-label");
    auto result = app.apply_edit();
    ASSERT_TRUE(result.has_value()) << result.error();
    EXPECT_EQ(result.value(), "tag set");

    // Editor closed on success; status line is the success summary.
    EXPECT_EQ(app.edit_field(), std::nullopt);
    EXPECT_FALSE(app.edit_status_is_error());

    const auto tags = systems::get_tags(*session, session->entity_of(0));
    ASSERT_EQ(tags.size(), 1u);
    EXPECT_EQ(tags[0], "curated-label");
}

TEST_F(TuiEditTest, ReadOnly_RefusedWithPinnedMessage) {
    auto session = open_session(false);
    ASSERT_TRUE(session.has_value());
    TuiApp app;
    app.set_graph(session->graph());
    wire_editor(app, *session);

    app.select_node(0);
    ASSERT_TRUE(app.begin_edit(PropertyEdit::Field::LabelTag));
    app.feed_edit_text("nope");
    auto result = app.apply_edit();
    ASSERT_FALSE(result.has_value());
    EXPECT_EQ(result.error(),
              "arena opened read-only; restart tui with a writable session");
    // Errors keep the editor open so the value can be fixed.
    EXPECT_EQ(app.edit_field(), PropertyEdit::Field::LabelTag);

    // And nothing was written.
    EXPECT_TRUE(systems::get_tags(*session, session->entity_of(0)).empty());
}

TEST_F(TuiEditTest, WeightEdit_ChangesGraphWeight) {
    auto session = open_session(true);
    ASSERT_TRUE(session.has_value());
    TuiApp app;
    app.set_graph(session->graph());
    wire_editor(app, *session);

    app.select_node(0);
    ASSERT_TRUE(app.begin_edit(PropertyEdit::Field::Weight));
    const uint32_t target = app.edit_edge_target();
    ASSERT_NE(target, UINT32_MAX);

    // The inspector marks the edited edge while the editor is open.
    bool marked = false;
    for (const auto& line : app.inspector_lines()) {
        if (line.text.find("◄") != std::string::npos) marked = true;
    }
    EXPECT_TRUE(marked);

    app.feed_edit_text("2.5");
    auto result = app.apply_edit();
    ASSERT_TRUE(result.has_value()) << result.error();

    float weight = -1.0f;
    for (const auto& e : session->graph().neighbors(0)) {
        if (e.target == target) weight = e.weight;
    }
    EXPECT_FLOAT_EQ(weight, 2.5f);
}

TEST_F(TuiEditTest, CommunityEdit_PersistsAcrossReopen) {
    {
        auto session = open_session(true);
        ASSERT_TRUE(session.has_value());
        TuiApp app;
        app.set_graph(session->graph());
        wire_editor(app, *session);

        app.select_node(0);
        ASSERT_TRUE(app.begin_edit(PropertyEdit::Field::Community));
        app.feed_edit_text("9");
        auto result = app.apply_edit();
        ASSERT_TRUE(result.has_value()) << result.error();
        ASSERT_FALSE(session->communities().empty());
        EXPECT_EQ(session->communities()[0], 9u);
    }
    // A fresh open re-seeds the labels from TopologyComponent: the edit
    // survives the reopen.
    auto reopened = open_session(true);
    ASSERT_TRUE(reopened.has_value());
    ASSERT_FALSE(reopened->communities().empty());
    EXPECT_EQ(reopened->communities()[0], 9u);
}

// ============================================================================
// T2-17: custom pane registry + built-in vector-stats pane
// ============================================================================

TEST(TuiApp, PaneRegistry_RegisterSelectCycle) {
    TuiApp app;
    auto g = make_triangle();
    app.set_graph(g);

    // Index 0 is the built-in lens pane; nothing registered yet.
    EXPECT_EQ(app.pane_count(), 1u);
    EXPECT_EQ(app.current_pane_name(), "lens");

    app.register_pane("notes", [](uint32_t) -> std::vector<InspectorLine> {
        return {{"custom pane line", InspectorLineKind::Accent}};
    });
    EXPECT_EQ(app.pane_count(), 2u);

    // Re-registering the same name replaces instead of appending.
    app.register_pane("notes", [](uint32_t) -> std::vector<InspectorLine> {
        return {{"replaced pane"}};
    });
    EXPECT_EQ(app.pane_count(), 2u);

    // Out-of-range selection is refused.
    EXPECT_FALSE(app.select_pane(2));
    EXPECT_TRUE(app.select_pane(1));
    EXPECT_EQ(app.current_pane_name(), "notes");

    // The custom pane's renderer output shows in the lens slot.
    bool saw_custom = false;
    for (const auto& line : app.lens_pane_lines(22)) {
        if (line.text == "replaced pane") saw_custom = true;
    }
    EXPECT_TRUE(saw_custom);

    // Cycling wraps back to the built-in lens pane.
    app.cycle_pane();
    EXPECT_EQ(app.current_pane_name(), "lens");
    bool saw_stats = false;
    for (const auto& line : app.lens_pane_lines(22)) {
        if (line.text.rfind("Nodes: ", 0) == 0) saw_stats = true;
    }
    EXPECT_TRUE(saw_stats);
}

TEST(TuiApp, PaneRegistry_NoRenderer_ShowsHonestLine) {
    TuiApp app;
    auto g = make_triangle();
    app.set_graph(g);
    // Internally reachable via register_pane with a null renderer.
    app.register_pane("empty", nullptr);
    ASSERT_TRUE(app.select_pane(1));
    bool warned = false;
    for (const auto& line : app.lens_pane_lines(22)) {
        if (line.kind == InspectorLineKind::Warning) warned = true;
    }
    EXPECT_TRUE(warned);
}

TEST(TuiApp, VectorStatsPane_KnownMath) {
    // Three nodes, dim 2: per-dimension mean/std computable by hand.
    const std::vector<std::array<float, 2>> data{
        {{1.0f, 1.0f}, {1.0f, 3.0f}, {4.0f, 1.0f}}};
    NodeVectorSource source = [&data](uint32_t i) -> const float* {
        return i < data.size() ? data[i].data() : nullptr;
    };
    auto lines = vector_stats_pane_lines(source, 3, 2);

    ASSERT_GE(lines.size(), 4u);
    EXPECT_EQ(lines[0].text, "Vectors: 3/3  dim 2");
    EXPECT_EQ(lines[1].text, "dim  mean    std");
    // d0: mean 2.000, std sqrt(2) ≈ 1.414.
    EXPECT_NE(lines[2].text.find("d0"), std::string::npos);
    EXPECT_NE(lines[2].text.find("2.000"), std::string::npos);
    EXPECT_NE(lines[2].text.find("1.414"), std::string::npos);
    // d1: mean 5/3 ≈ 1.667, std sqrt(8/9) ≈ 0.943.
    EXPECT_NE(lines[3].text.find("d1"), std::string::npos);
    EXPECT_NE(lines[3].text.find("1.667"), std::string::npos);
    EXPECT_NE(lines[3].text.find("0.943"), std::string::npos);
}

TEST(TuiApp, VectorStatsPane_MissingVectorCounted) {
    // Node 1 carries no vector: the header counts 2/3; each dimension's
    // mean/std comes from the two present vectors ((1,2) and (3,4)):
    // d0 mean 2.000 std 1.000; d1 mean 3.000 std 1.000.
    const std::array<float, 2> a{1.0f, 2.0f};
    const std::array<float, 2> b{3.0f, 4.0f};
    NodeVectorSource source = [&a, &b](uint32_t i) -> const float* {
        if (i == 0) return a.data();
        if (i == 2) return b.data();
        return nullptr;
    };
    auto lines = vector_stats_pane_lines(source, 3, 2);
    ASSERT_GE(lines.size(), 4u);
    EXPECT_EQ(lines[0].text, "Vectors: 2/3  dim 2");
    EXPECT_NE(lines[2].text.find("d0"), std::string::npos);
    EXPECT_NE(lines[2].text.find("2.000"), std::string::npos);
    EXPECT_NE(lines[2].text.find("1.000"), std::string::npos);
    EXPECT_NE(lines[3].text.find("d1"), std::string::npos);
    EXPECT_NE(lines[3].text.find("3.000"), std::string::npos);
    EXPECT_NE(lines[3].text.find("1.000"), std::string::npos);
}

TEST(TuiApp, VectorStatsPane_UnavailableAndCapping) {
    // No source / zero dim → one honest line instead.
    auto none = vector_stats_pane_lines(nullptr, 3, 2);
    ASSERT_EQ(none.size(), 1u);
    EXPECT_EQ(none[0].text, "Vector stats unavailable");
    auto zero = vector_stats_pane_lines([](uint32_t) -> const float* {
        return nullptr;
    }, 3, 0);
    ASSERT_EQ(zero.size(), 1u);
    EXPECT_EQ(zero[0].text, "Vector stats unavailable");

    // Rows cap at max_rows with an overflow line.
    const std::array<float, 20> v{1.0f};
    NodeVectorSource source = [&v](uint32_t) -> const float* {
        return v.data();
    };
    auto lines = vector_stats_pane_lines(source, 1, 20, 5);
    // header (2) + 5 dim rows + overflow = 8 lines.
    ASSERT_EQ(lines.size(), 8u);
    EXPECT_EQ(lines.back().text, "… +15 more dims");
}

TEST(TuiApp, EnableVectorStatsPane_RegistersSelectablePane) {
    TuiApp app;
    auto g = make_triangle();
    app.set_graph(g);
    // A source with no vectors at all still computes rows: every dim reads
    // "(no vectors)" under a "0/3" header.
    app.enable_vector_stats_pane(
        [](uint32_t) -> const float* { return nullptr; }, 3, 2);
    EXPECT_EQ(app.pane_count(), 2u);
    EXPECT_TRUE(app.select_pane(1));
    EXPECT_EQ(app.current_pane_name(), "vector-stats");
    auto lines = app.lens_pane_lines(22);
    ASSERT_GE(lines.size(), 4u);
    EXPECT_EQ(lines[0].text, "Vectors: 0/3  dim 2");
    bool saw_missing = false;
    for (const auto& line : lines) {
        if (line.text.find("(no vectors)") != std::string::npos)
            saw_missing = true;
    }
    EXPECT_TRUE(saw_missing);
}

// ============================================================================
// T2-17: live-refresh tick (automata interval + pulse decay)
// ============================================================================

TEST(TuiApp, Tick_AutomataInterval) {
    TuiApp app;
    int fired = 0;
    app.set_automata_step_interval_ms(100);
    app.set_automata_stepper([&fired] { ++fired; });

    // The first tick fires immediately; afterwards the interval governs.
    EXPECT_TRUE(app.tick(0));
    EXPECT_FALSE(app.tick(50));
    EXPECT_TRUE(app.tick(100));
    EXPECT_FALSE(app.tick(150));
    EXPECT_TRUE(app.tick(200));
    EXPECT_EQ(fired, 3);
}

TEST(TuiApp, Tick_NoStepperOrZeroInterval_NeverFires) {
    TuiApp app;
    int fired = 0;
    app.set_automata_stepper([&fired] { ++fired; });
    EXPECT_FALSE(app.tick(0));  // No interval configured.
    EXPECT_EQ(fired, 0);

    TuiApp app2;
    app2.set_automata_step_interval_ms(100);
    EXPECT_FALSE(app2.tick(0));  // Interval but no stepper.
    EXPECT_FALSE(app2.tick(1000));
}

TEST(TuiApp, Tick_PulseEdgesDecay) {
    TuiApp app;
    app.set_pulse_edges({{0, 1}, {1, 2}});
    EXPECT_EQ(app.pulse_edge_count(), 2u);

    // Each tick decays one step of life (6 ticks fresh → gone after 6).
    // tick()'s return value says whether the STEPPER ran — no stepper is
    // wired here, so only the decay matters.
    (void)app.tick(0);
    EXPECT_EQ(app.pulse_edge_count(), 2u);
    for (int i = 1; i < 6; i++) {
        (void)app.tick(static_cast<uint64_t>(i));
    }
    EXPECT_EQ(app.pulse_edge_count(), 0u);

    // set_pulse_edges replaces (not appends) with fresh life.
    app.set_pulse_edges({{2, 0}});
    EXPECT_EQ(app.pulse_edge_count(), 1u);
    (void)app.tick(100);
    EXPECT_EQ(app.pulse_edge_count(), 1u);
    for (int i = 101; i < 106; i++) {
        (void)app.tick(static_cast<uint64_t>(i));
    }
    EXPECT_EQ(app.pulse_edge_count(), 0u);
}

// ============================================================================
// T2-17: bottom-pane escapes (:quit / :repl / :map / fall-through)
// ============================================================================

TEST(TuiApp, CommandPane_MapFocus) {
    TuiApp app;
    std::string last;
    app.set_command_handler([&last](const std::string& cmd) -> std::string {
        last = cmd;
        return "echo: " + cmd;
    });

    auto response = app.handle_command_pane_line(":map");
    EXPECT_NE(response.find("map"), std::string::npos);
    // ":map" requests focus but does not exit.
    EXPECT_FALSE(app.exit_requested());
    // The request latches exactly once.
    EXPECT_TRUE(app.consume_map_focus_request());
    EXPECT_FALSE(app.consume_map_focus_request());
}

TEST(TuiApp, CommandPane_Quit) {
    TuiApp app;
    app.set_command_handler([](const std::string& cmd) -> std::string {
        return "echo: " + cmd;
    });

    EXPECT_EQ(app.handle_command_pane_line(":quit"), "quit");
    EXPECT_TRUE(app.exit_requested());
    EXPECT_EQ(app.exit_mode(), ExitMode::Quit);

    TuiApp app2;
    app2.set_command_handler([](const std::string& cmd) -> std::string {
        return "echo: " + cmd;
    });
    EXPECT_EQ(app2.handle_command_pane_line(":q"), "quit");
    EXPECT_TRUE(app2.exit_requested());
    EXPECT_EQ(app2.exit_mode(), ExitMode::Quit);
}

TEST(TuiApp, CommandPane_Repl) {
    TuiApp app;
    app.set_command_handler([](const std::string& cmd) -> std::string {
        return "echo: " + cmd;
    });

    auto response = app.handle_command_pane_line(":repl");
    EXPECT_NE(response.find("REPL"), std::string::npos);
    EXPECT_TRUE(app.exit_requested());
    EXPECT_EQ(app.exit_mode(), ExitMode::ToRepl);
}

TEST(TuiApp, CommandPane_UnknownEscapeFallsThrough) {
    TuiApp app;
    std::string last;
    app.set_command_handler([&last](const std::string& cmd) -> std::string {
        last = cmd;
        return "echo: " + cmd;
    });

    auto response = app.handle_command_pane_line(":foo");
    EXPECT_EQ(response, "echo: :foo");
    EXPECT_EQ(last, ":foo");
    EXPECT_FALSE(app.exit_requested());
    EXPECT_FALSE(app.consume_map_focus_request());

    // Plain statements reach the handler unchanged.
    EXPECT_EQ(app.handle_command_pane_line("STATS"), "echo: STATS");
    EXPECT_EQ(last, "STATS");
}

TEST(TuiApp, CommandPane_HandlerQuitResponseExits) {
    TuiApp app;
    // The handler (the pane Shell in the CLI) asking to exit maps to Quit.
    app.set_command_handler([](const std::string& cmd) -> std::string {
        return cmd == "exit" ? "quit" : "echo: " + cmd;
    });

    EXPECT_EQ(app.handle_command_pane_line("exit"), "quit");
    EXPECT_TRUE(app.exit_requested());
    EXPECT_EQ(app.exit_mode(), ExitMode::Quit);
}

// ---------------------------------------------------------------------------
// Accessible output (spec v1.1 "Visual language"): shape, legend, text
// ---------------------------------------------------------------------------

TEST(AccessibleRender, LinePatternsSetTheirShareOfSteps)
{
    const auto lit = [](BrailleCanvas::LinePattern pattern) {
        BrailleCanvas canvas(64, 8);
        canvas.draw_line(0, 0, 29, 0, colors::kWhite, pattern);
        std::vector<uint32_t> on;
        for (uint32_t x = 0; x < 64; ++x) {
            if (canvas.get(x, 0)) on.push_back(x);
        }
        return on;
    };
    EXPECT_EQ(lit(BrailleCanvas::LinePattern::Solid).size(), 30u);
    const auto paired = lit(BrailleCanvas::LinePattern::Paired);
    EXPECT_EQ(paired.size(), 20u);
    EXPECT_EQ(paired[0], 0u);
    EXPECT_EQ(paired[1], 1u);
    EXPECT_EQ(paired[2], 3u);  // the third step is the gap
    const auto dotted = lit(BrailleCanvas::LinePattern::Dotted);
    EXPECT_EQ(dotted.size(), 10u);
    for (const uint32_t x : dotted) EXPECT_EQ(x % 3, 0u);
}

TEST(AccessibleRender, EdgeTypesReadWithoutColor)
{
    using P = BrailleCanvas::LinePattern;
    EXPECT_EQ(edge_pattern(EdgeType::HNSW), P::Solid);
    EXPECT_EQ(edge_pattern(EdgeType::Physarum), P::Solid);
    EXPECT_EQ(edge_pattern(EdgeType::Original), P::Paired);
    EXPECT_EQ(edge_pattern(EdgeType::Manual), P::Paired);
    EXPECT_EQ(edge_pattern(EdgeType::Hallucinated), P::Dotted);
    // The same two-node graph renders differently by type, colors off.
    Graph solid(2), dots(2);
    ASSERT_TRUE(solid.add_edge(0, 1, 1.0f, 1.0f, EdgeType::HNSW));
    ASSERT_TRUE(dots.add_edge(0, 1, 1.0f, 1.0f, EdgeType::Hallucinated));
    EXPECT_NE(render_graph(solid, 80, 40, {}, false), render_graph(dots, 80, 40, {}, false));
    const std::string legend = render_legend();
    EXPECT_NE(legend.find("dots = Hallucinated"), std::string::npos);
    EXPECT_NE(legend.find("not a measured distance"), std::string::npos);
}

TEST(AccessibleRender, DescriptionIsAPlainTextEquivalent)
{
    Graph g(6);
    ASSERT_TRUE(g.add_edge(0, 1, 0.5f, 1.0f, EdgeType::HNSW));
    ASSERT_TRUE(g.add_edge(1, 2, 0.25f, 1.0f, EdgeType::Manual));
    ASSERT_TRUE(g.add_directed_edge(4, 3, 0.75f, 1.0f, EdgeType::Hallucinated));
    const std::string d = describe_graph(g, {0, 0, 0, 1, 1, 2});
    EXPECT_NE(d.find("6 nodes, 3 edges"), std::string::npos) << d;
    EXPECT_NE(d.find("1 HNSW (solid line"), std::string::npos) << d;
    EXPECT_NE(d.find("1 Manual (paired marks"), std::string::npos) << d;
    EXPECT_NE(d.find("1 Hallucinated (dots, proposed link"), std::string::npos) << d;
    EXPECT_NE(d.find("Components: 3"), std::string::npos) << d;
    EXPECT_NE(d.find("isolated nodes: 1"), std::string::npos) << d;
    EXPECT_NE(d.find("Communities: 3"), std::string::npos) << d;
    EXPECT_NE(d.find("node 0 and node 1: HNSW, solid line, weight 0.50"), std::string::npos) << d;
    EXPECT_NE(d.find("node 4 to node 3: Hallucinated"), std::string::npos) << d;
    EXPECT_NE(d.find("not a measured distance"), std::string::npos);
    // The edge list is capped with a count of the rest.
    EXPECT_NE(describe_graph(g, {}, 1).find("and 2 more"), std::string::npos);
}

// ============================================================================
// Visible-node ceiling (UX-02)
// ============================================================================

namespace {
std::vector<std::pair<uint32_t, uint32_t>> spread_pixels(uint32_t n, uint32_t w, uint32_t h) {
    std::vector<std::pair<uint32_t, uint32_t>> px(n);
    for (uint32_t i = 0; i < n; ++i) px[i] = {(i * 37u) % w, (i * 53u) % h};
    return px;
}
}  // namespace

TEST(MapCeiling, BelowTheCeilingEveryNodeIsDrawn) {
    auto g = make_path(30);
    BrailleCanvas c(80, 40);
    const auto s = draw_map(c, g, spread_pixels(30, 80, 40), 3, {}, {}, 1.0f, {}, MapOptions{30, {}});
    EXPECT_FALSE(s.summarized);
    EXPECT_EQ(s.nodes_drawn, 30u);
    EXPECT_TRUE(s.groups.empty());
    BrailleCanvas off(80, 40);
    EXPECT_EQ(draw_map(off, g, spread_pixels(30, 80, 40), 3, {}, {}, 1.0f, {}, MapOptions{}).nodes_drawn, 30u);
}

TEST(MapCeiling, AboveItGroupsCarryMemberCountsAndTheNeighbourhoodIsDrawnInFull) {
    auto g = make_path(100);
    std::vector<uint32_t> comm(100);
    for (uint32_t i = 0; i < 100; ++i) comm[i] = 7 - i / 25;  // 4 communities, ids 4..7
    const auto px = spread_pixels(100, 160, 80);
    BrailleCanvas c(160, 80);
    auto s = draw_map(c, g, px, 50, comm, {}, 1.0f, {}, MapOptions{40, {}});
    ASSERT_TRUE(s.summarized);
    EXPECT_TRUE(s.by_community);
    ASSERT_EQ(s.groups.size(), 4u);
    uint32_t total = 0;
    for (std::size_t i = 0; i < 4; ++i) {
        EXPECT_EQ(s.groups[i].id, 4u + i);  // ascending id
        EXPECT_EQ(s.groups[i].members, 25u);
        EXPECT_FALSE(s.groups[i].expanded);
        total += s.groups[i].members;
    }
    EXPECT_EQ(total, 100u);
    // The selected node and its two path neighbours, one by one.
    EXPECT_EQ(s.nodes_drawn, 3u);
    EXPECT_EQ(s.selected_group, comm[50]);
    for (const uint32_t v : {49u, 50u, 51u}) EXPECT_TRUE(c.get(px[v].first, px[v].second)) << v;
    // A group's centroid is the mean of its members' positions.
    uint64_t sx = 0;
    for (uint32_t i = 0; i < 25; ++i) sx += px[i].first;
    EXPECT_EQ(s.groups[3].x, static_cast<uint32_t>(sx / 25));
    // Expanded on demand: that group's members are drawn one by one.
    BrailleCanvas c2(160, 80);
    s = draw_map(c2, g, px, 50, comm, {}, 1.0f, {}, MapOptions{40, {7}});
    EXPECT_TRUE(s.groups[3].expanded);
    EXPECT_EQ(s.nodes_drawn, 3u + 25u);
    // Without communities the groups are grid cells, members still counted.
    BrailleCanvas c3(160, 80);
    s = draw_map(c3, g, px, UINT32_MAX, {}, {}, 1.0f, {}, MapOptions{40, {}});
    ASSERT_TRUE(s.summarized);
    EXPECT_FALSE(s.by_community);
    total = 0;
    for (const auto& grp : s.groups) total += grp.members;
    EXPECT_EQ(total, 100u);
    EXPECT_GT(s.groups.size(), 4u);
    EXPECT_EQ(s.nodes_drawn, 0u);
    EXPECT_EQ(s.selected_group, UINT32_MAX);
}

TEST(MapCeiling, TheTuiExpandsAndFoldsTheSelectedNodesGroup) {
    TuiApp app;
    auto g = make_path(60);
    app.set_graph(g);
    std::vector<uint32_t> comm(60);
    for (uint32_t i = 0; i < 60; ++i) comm[i] = i / 20;
    app.set_communities(comm);
    app.set_visible_node_ceiling(10);
    EXPECT_FALSE(app.toggle_selected_group());  // nothing drawn yet
    app.select_node(25);
    (void)app.render_frame(60, 20);
    ASSERT_TRUE(app.map_summary().summarized);
    EXPECT_EQ(app.map_summary().nodes_drawn, 3u);
    ASSERT_TRUE(app.toggle_selected_group());
    (void)app.render_frame(60, 20);
    EXPECT_TRUE(app.map_summary().groups[1].expanded);
    EXPECT_EQ(app.map_summary().nodes_drawn, 20u);  // group 1 holds 25's neighbours too
    ASSERT_TRUE(app.toggle_selected_group());
    (void)app.render_frame(60, 20);
    EXPECT_EQ(app.map_summary().nodes_drawn, 3u);
    // No ceiling: everything, no groups.
    app.set_visible_node_ceiling(0);
    (void)app.render_frame(60, 20);
    EXPECT_FALSE(app.map_summary().summarized);
    EXPECT_EQ(app.map_summary().nodes_drawn, 60u);
    EXPECT_FALSE(app.toggle_selected_group());
}
