// include/apeiron/viz/CommandBar.hpp
// ============================================================================
// Apeiron — Command Bar state + contract (viz spec §4.6, phase 8d)
// ============================================================================
//
// The §4.6 bottom bar: a CQL input (keyword highlighting, Tab completion,
// Up/Down history, Enter → CqlSink) above a scrollable results area whose
// standalone node ids are clickable links (→ SelectionSink).
//
// This header is ImGui-free: the state struct and every helper are plain
// data + logic (they link in the GUI-less test suite — apeiron_core
// carries the query layer), and draw_command_bar() is declared here but
// implemented in the ImGui TU src/viz/CommandBar.cpp. The app
// (main_viz.cpp) owns the CommandBarState, wires the two sinks from
// panels.hpp, and calls draw per frame.
//
// History persists at history_path (default ~/.aprn-viz/history — see
// default_history_path()); the directory is created on save, the file is
// loaded on construction, and both sides cap at kHistoryCap lines (the
// newest kHistoryCap survive).
//
// ============================================================================

#pragma once

#include "apeiron/viz/panels.hpp"  // CqlSink, SelectionSink (shared 8d contract)

#include "apeiron/query/Executor.hpp"  // query::QueryResult

#include <cstddef>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>
#include <string_view>
#include <vector>

namespace apeiron::viz {

/// History cap on both sides of the file (spec §4.6: 1000 lines).
inline constexpr std::size_t kHistoryCap = 1000;

/// Default history location: ~/.aprn-viz/history. With no home variable
/// in the environment the relative ./.aprn-viz/history is used instead
/// (the save path creates the directory either way).
[[nodiscard]] inline std::filesystem::path default_history_path() {
#if defined(_WIN32)
    const char* home = std::getenv("USERPROFILE");
#else
    const char* home = std::getenv("HOME");
#endif
    const std::filesystem::path base =
        (home != nullptr && *home != '\0') ? std::filesystem::path(home)
                                            : std::filesystem::path(".");
    return base / ".aprn-viz" / "history";
}

/// §4.6 command-bar state (all plain data; the app owns it).
struct CommandBarState {
    char input[512] = {};  ///< live input buffer (NUL-terminated)
    std::vector<std::string> history;  ///< submitted commands, oldest first
    /// History navigation cursor: index into history, or history.size()
    /// for "at the live input" (Up walks back, Down forward to it).
    std::size_t history_cursor = 0;
    std::vector<std::string> output_lines;  ///< results area contents
    bool scroll_to_bottom = false;  ///< set on new output, consumed by draw
    std::filesystem::path history_path = default_history_path();
};

/// Append one submitted command, keeping the newest kHistoryCap entries.
/// Empty input is not a command and is refused.
inline void push_history(CommandBarState& state, std::string_view line) {
    if (line.empty()) return;
    state.history.emplace_back(line);
    if (state.history.size() > kHistoryCap) {
        state.history.erase(
            state.history.begin(),
            state.history.end() -
                static_cast<std::ptrdiff_t>(kHistoryCap));
    }
    state.history_cursor = state.history.size();  // back to the live input
}

/// Persist history to state.history_path (creates the parent directory;
/// at most kHistoryCap lines are written). Best-effort: an unwritable
/// path is skipped silently — the bar keeps working without persistence.
inline void save_history(const CommandBarState& state) {
    if (state.history_path.empty()) return;
    std::error_code ec;
    std::filesystem::create_directories(state.history_path.parent_path(), ec);
    std::ofstream out(state.history_path, std::ios::trunc);
    if (!out) return;
    for (const auto& line : state.history) {
        out << line << '\n';
    }
}

/// Load history from state.history_path into `state` (a missing or
/// unreadable file leaves history empty; empty lines are skipped — push
/// never writes one). The file side caps at kHistoryCap too, so a longer
/// hand-edited file keeps only its newest kHistoryCap entries.
inline void load_history(CommandBarState& state) {
    state.history.clear();
    std::ifstream in(state.history_path);
    std::string line;
    while (std::getline(in, line)) {
        if (!line.empty()) state.history.push_back(line);
    }
    if (state.history.size() > kHistoryCap) {
        state.history.erase(
            state.history.begin(),
            state.history.end() -
                static_cast<std::ptrdiff_t>(kHistoryCap));
    }
    state.history_cursor = state.history.size();  // start at the live input
}

/// Append a finished query result to the results area: QueryResult::format()
/// split on newlines (one output line per piece; a single trailing empty
/// piece — format() usually ends "\n" — is dropped). Sets
/// scroll_to_bottom so draw auto-scrolls to the new output.
inline void append_result_lines(CommandBarState& state,
                               const query::QueryResult& result) {
    const std::string text = result.format();
    std::size_t start = 0;
    while (true) {
        const std::size_t newline = text.find('\n', start);
        if (newline == std::string::npos) {
            state.output_lines.push_back(text.substr(start));
            break;
        }
        state.output_lines.push_back(text.substr(start, newline - start));
        start = newline + 1;
    }
    if (!state.output_lines.empty() && state.output_lines.back().empty()) {
        state.output_lines.pop_back();
    }
    state.scroll_to_bottom = true;
}

/// §4.6 bottom bar (src/viz/CommandBar.cpp, the ImGui TU). `width` /
/// `height` are the bar's pixel size (the app passes its drawable size /
/// the wanted bar height); the window pins to the bottom-left. Enter
/// fires cql_sink(input), pushes + saves history; integer tokens in the
/// results area fire selection_sink(parsed node id). Both sinks may be
/// empty — draw then submits nothing / renders plain text.
void draw_command_bar(CommandBarState& state, float width, float height,
                     const CqlSink& cql_sink,
                     const SelectionSink& selection_sink);

} // namespace apeiron::viz
