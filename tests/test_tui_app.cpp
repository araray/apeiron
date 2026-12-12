// tests/test_tui_app.cpp
// ============================================================================
// Apeiron — TuiApp Tests (Headless / No FTXUI Event Loop)
// ============================================================================
//
// These tests exercise TuiApp's programmatic API and headless rendering
// without launching the interactive FTXUI event loop. They verify data
// binding, layout triggering, selection state, and Braille canvas output.
//
// ============================================================================

#include "apeiron/ui/TuiApp.hpp"
#include "apeiron/core/Graph.hpp"

#include <gtest/gtest.h>

#include <cstdint>
#include <string>
#include <vector>

using namespace apeiron::ui;
using namespace apeiron::core;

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
