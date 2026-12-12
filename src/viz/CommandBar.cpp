// src/viz/CommandBar.cpp
// ============================================================================
// Apeiron — Command Bar implementation (viz spec §4.6, phase 8d)
// ============================================================================
//
// The ImGui TU behind draw_command_bar() (declared ImGui-free in
// CommandBar.hpp): a bottom bar with
//
//   - a CQL input: ImGui::InputText with EnterReturnsTrue plus the
//     built-in CallbackCompletion (Tab) and CallbackHistory (Up/Down)
//     events, keyword syntax highlighting drawn as a colored overlay
//     (§4.6: SELECT, FROM, WHERE, ... MATCH — a low-alpha keyword chip
//     under the full-alpha keyword glyphs, drawn over the native text so
//     the native cursor, selection and editing stay untouched), Tab
//     completion for command words and field names, Up/Down history
//     navigation, Enter → CqlSink + history push + save.
//   - a scrollable results area (BeginChild above the input) that
//     auto-scrolls on new output and renders every standalone-integer
//     token as an ImGui::TextLink firing SelectionSink(parsed id).
//
// The window pins to the bottom-left of the app's drawable area at the
// caller-supplied size; all cross-panel effects go through the sinks.
//
// ============================================================================

#include "apeiron/viz/CommandBar.hpp"

// imgui.h under the project's -Wconversion/-Wsign-conversion/-Wpedantic
// regime: wrap the include only (the GraphRenderer precedent).
#if defined(__GNUC__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wconversion"
#pragma GCC diagnostic ignored "-Wsign-conversion"
#pragma GCC diagnostic ignored "-Wpedantic"
#endif
#include <imgui.h>
#if defined(__GNUC__)
#pragma GCC diagnostic pop
#endif

#include <array>
#include <cfloat>
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace apeiron::viz {

namespace {

// §4.6: the pinned keyword-highlight vocabulary (case-insensitive match;
// CQL itself is case-insensitive).
constexpr std::array<std::string_view, 19> kKeywords = {
    "SELECT",   "FROM",     "WHERE",    "SEARCH",  "PATHFIND",
    "PREDICT",  "MAPPER",   "HOMOLOGY", "CONSISTENCY",
    "STATS",    "EXPORT",   "SNAPSHOT", "SUBGRAPH",
    "LAYOUT",   "LINK",     "INSERT",   "UPDATE",  "DELETE",
    "MATCH",
};

// Tab-completion vocabulary: the statement-initial CQL commands (the
// parser's dispatch set) and the executor's node/edge field names.
constexpr std::array<std::string_view, 22> kCommands = {
    "SELECT",  "PREDICT", "PATHFIND", "NEAREST",  "MAPPER",
    "SEARCH",  "HOMOLOGY", "CONSISTENCY", "COMMUNITY",
    "STATS",   "DESCRIBE", "HELP",     "MATCH",   "EXPORT",
    "SUBGRAPH", "LAYOUT",  "LOAD",     "LINK",    "UNLINK",
    "DELETE",   "INSERT",  "UPDATE",
};
constexpr std::array<std::string_view, 14> kFields = {
    "degree",  "node_id",     "id",   "community", "cluster_id", "text",
    "weight",  "conductivity", "length", "type",  "source", "src",
    "target",  "dst",
};

// ASCII case-insensitive helpers (the parser's ascii_iequals is file-local
// to Parser.cpp, so the comparison lives here).
char ascii_lower(char c) {
    return (c >= 'A' && c <= 'Z') ? static_cast<char>(c - 'A' + 'a') : c;
}

bool ascii_ieq(std::string_view a, std::string_view b) {
    if (a.size() != b.size()) return false;
    for (std::size_t i = 0; i < a.size(); ++i) {
        if (ascii_lower(a[i]) != ascii_lower(b[i])) return false;
    }
    return true;
}

/// Case-insensitive: does `word` start with `prefix`?
bool ascii_starts_with(std::string_view prefix, std::string_view word) {
    if (prefix.size() > word.size()) return false;
    return ascii_ieq(prefix, word.substr(0, prefix.size()));
}

/// §4.6 keyword test (exact, case-insensitive token match).
bool is_keyword(std::string_view token) {
    for (const auto keyword : kKeywords) {
        if (ascii_ieq(keyword, token)) return true;
    }
    return false;
}

/// A standalone all-digits token → a node id ("every standalone-integer
/// token"); refuses anything with a sign, decimal point or overflow.
bool parse_node_token(std::string_view token, uint32_t& out) {
    if (token.empty()) return false;
    uint64_t value = 0;
    for (const char c : token) {
        if (c < '0' || c > '9') return false;
        value = value * 10u + static_cast<uint64_t>(c - '0');
        if (value > UINT32_MAX) return false;
    }
    out = static_cast<uint32_t>(value);
    return true;
}

/// Replace the buffer with a history entry (the demo-console technique;
/// InsertChars silently refuses anything that cannot fit the buffer).
void load_history_entry(ImGuiInputTextCallbackData* data,
                        const std::string& entry) {
    if (data->BufTextLen > 0) {
        data->DeleteChars(0, data->BufTextLen);
    }
    data->InsertChars(0, entry.c_str());
}

/// Tab completion: complete the trailing whitespace-delimited token
/// against the command/field vocabulary. A unique match replaces the
/// token (plus one trailing space); several matches append a hint line to
/// the results area; no match does nothing.
void complete_trailing_token(ImGuiInputTextCallbackData* data,
                             CommandBarState* state) {
    const std::string_view buf(data->Buf,
                               static_cast<std::size_t>(data->BufTextLen));
    if (buf.empty() || buf.back() == ' ') return;

    std::size_t token_start = 0;
    const std::size_t last_space = buf.find_last_of(' ');
    if (last_space != std::string_view::npos) {
        token_start = last_space + 1;
    }
    const std::string_view token = buf.substr(token_start);

    std::vector<std::string_view> matches;
    for (const auto word : kCommands) {
        if (ascii_starts_with(token, word)) matches.push_back(word);
    }
    for (const auto word : kFields) {
        if (ascii_starts_with(token, word)) matches.push_back(word);
    }
    if (matches.empty()) return;

    if (matches.size() == 1) {
        const std::string replacement(matches[0]);
        data->DeleteChars(static_cast<int>(token_start),
                   data->BufTextLen - static_cast<int>(token_start));
        const std::string with_space = replacement + " ";
        data->InsertChars(static_cast<int>(token_start),
                           with_space.c_str());
        return;
    }

    // Several candidates: show them in the results area.
    std::string hint("  completions:");
    for (const auto match : matches) {
        hint += "  ";
        hint += std::string(match);
    }
    state->output_lines.push_back(std::move(hint));
    state->scroll_to_bottom = true;
}

/// InputText callback: Tab (completion) + Up/Down (history). The cursor
/// convention is history_cursor == history.size() for "at the live
/// input": Up walks back through entries, Down walks forward and returns
/// to an empty live input at the end.
int input_callback(ImGuiInputTextCallbackData* data) {
    auto* state = static_cast<CommandBarState*>(data->UserData);

    if (data->EventFlag == ImGuiInputTextFlags_CallbackCompletion &&
        data->EventKey == ImGuiKey_Tab) {
        complete_trailing_token(data, state);
        return 0;
    }

    if (data->EventFlag == ImGuiInputTextFlags_CallbackHistory) {
        // Stale cursor (history shrank since the last navigation):
        // clamp back to the live-input sentinel.
        if (state->history_cursor > state->history.size()) {
            state->history_cursor = state->history.size();
        }
        if (data->EventKey == ImGuiKey_UpArrow) {
            if (state->history_cursor > 0) {
                --state->history_cursor;
                load_history_entry(
                    data, state->history[state->history_cursor]);
            }
        } else if (data->EventKey == ImGuiKey_DownArrow) {
            if (state->history_cursor < state->history.size()) {
                ++state->history_cursor;
                if (state->history_cursor == state->history.size()) {
                    // Back to the live input.
                    if (data->BufTextLen > 0) {
                        data->DeleteChars(0, data->BufTextLen);
                    }
                } else {
                    load_history_entry(
                        data, state->history[state->history_cursor]);
                }
            }
        }
    }
    return 0;
}

/// Unrounded advance width of `s` in the current font — ImGui's text
/// renderer accumulates float advances (CalcTextSize rounds up per call,
/// which would drift the per-token overlay positions), so the overlay
/// walks with the same unrounded sums the renderer uses.
float text_advance(std::string_view s) {
    return ImGui::GetFont()->CalcTextSizeA(
               ImGui::GetFontSize(), FLT_MAX, 0.0f, s.data(),
               s.data() + s.size(), nullptr)
        .x;
}

/// §4.6 keyword highlighting: a colored overlay drawn over the native
/// InputText glyphs at their exact positions (same font, same origin,
/// no horizontal scroll — skipped when the text overflows the field).
/// The keyword color is the theme's ImGuiCol_TextLink; the chip under
/// the glyphs is the same color at low alpha. The native cursor and
/// editing are never touched.
void draw_keyword_overlay(const CommandBarState& state) {
    const std::string_view text(state.input);
    if (text.empty()) return;

    const ImGuiStyle& style = ImGui::GetStyle();
    const float text_w = text_advance(text);
    const float inner_w =
        ImGui::GetItemRectSize().x - style.FramePadding.x * 2.0f;
    if (text_w > inner_w) return;  // scrolled: overlay would misalign

    const ImVec4 link4 = ImGui::GetStyleColorVec4(ImGuiCol_TextLink);
    const ImU32 keyword_col = ImGui::ColorConvertFloat4ToU32(link4);
    const ImU32 chip_col =
        (keyword_col & 0x00FFFFFFu) | (0x30u << 24);

    ImDrawList* dl = ImGui::GetWindowDrawList();
    const ImVec2 rect_min = ImGui::GetItemRectMin();
    const ImVec2 rect_max = ImGui::GetItemRectMax();
    float pen_x = rect_min.x + style.FramePadding.x;
    const float pen_y = rect_min.y + style.FramePadding.y;
    const float space_w = text_advance(" ");

    std::size_t i = 0;
    while (i < text.size()) {
        if (text[i] == ' ') {
            std::size_t j = i;
            while (j < text.size() && text[j] == ' ') {
                ++j;
            }
            pen_x += space_w * static_cast<float>(j - i);
            i = j;
            continue;
        }
        std::size_t j = i;
        while (j < text.size() && text[j] != ' ') {
            ++j;
        }
        const std::string_view token = text.substr(i, j - i);
        const float token_w = text_advance(token);
        if (is_keyword(token)) {
            const ImVec2 p_min{pen_x, pen_y};
            const ImVec2 p_max{pen_x + token_w,
                              rect_max.y - style.FramePadding.y};
            dl->AddRectFilled(p_min, p_max, chip_col, 2.0f);
            dl->AddText(p_min, keyword_col, token.data(),
                       token.data() + token.size());
        }
        pen_x += token_w;
        i = j;
    }
}

/// One output line: whitespace-separated tokens rendered left to right
/// (the original spacing preserved as literal space runs); every
/// standalone-integer token becomes an ImGui::TextLink that fires the
/// selection sink with the parsed id.
void render_output_line(const std::string& line, int line_index,
                        const SelectionSink& selection_sink) {
    ImGui::PushID(line_index);
    bool first_item = true;

    const auto place = [&first_item]() {
        if (!first_item) ImGui::SameLine(0.0f, 0.0f);
        first_item = false;
    };

    std::size_t i = 0;
    while (i < line.size()) {
        if (line[i] == ' ') {
            std::size_t j = i;
            while (j < line.size() && line[j] == ' ') {
                ++j;
            }
            place();
            ImGui::TextUnformatted(line.data() + i, line.data() + j);
            i = j;
            continue;
        }
        std::size_t j = i;
        while (j < line.size() && line[j] != ' ') {
            ++j;
        }
        const std::string_view token(line.data() + i, j - i);
        uint32_t node_id = 0;
        if (selection_sink && parse_node_token(token, node_id)) {
            place();
            const std::string label(token);
            if (ImGui::TextLink(label.c_str())) {
                selection_sink(node_id);
            }
        } else {
            place();
            ImGui::TextUnformatted(line.data() + i, line.data() + j);
        }
        i = j;
    }

    if (first_item) {
        // Blank line (interior paragraph breaks from format()).
        ImGui::TextUnformatted("");
    } else {
        // Close the SameLine'd row so the next line starts fresh.
        ImGui::NewLine();
    }
    ImGui::PopID();
}

} // namespace

/// §4.6 bottom bar. See CommandBar.hpp for the contract.
void draw_command_bar(CommandBarState& state, float width, float height,
                     const CqlSink& cql_sink,
                     const SelectionSink& selection_sink) {
    if (width <= 0.0f || height <= 0.0f) return;

    // Pin the bar to the bottom-left of the app's drawable area.
    ImGuiIO& io = ImGui::GetIO();
    ImGui::SetNextWindowPos(ImVec2(0.0f, io.DisplaySize.y - height));
    ImGui::SetNextWindowSize(ImVec2(width, height));
    ImGui::SetNextWindowBgAlpha(0.90f);
    const ImGuiWindowFlags window_flags =
        ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_NoSavedSettings;
    if (!ImGui::Begin("Command Bar", nullptr, window_flags)) {
        ImGui::End();
        return;
    }

    // -- results area: scrollable child above the input row ------------------
    const float input_row_h = ImGui::GetFrameHeightWithSpacing();
    ImGui::BeginChild("##cmd_output", ImVec2(0.0f, -input_row_h),
                      ImGuiChildFlags_Border);
    if (state.scroll_to_bottom) {
        ImGui::SetScrollHereY(1.0f);
        state.scroll_to_bottom = false;
    }
    for (std::size_t i = 0; i < state.output_lines.size(); ++i) {
        render_output_line(state.output_lines[i],
                          static_cast<int>(i), selection_sink);
    }
    ImGui::EndChild();

    // -- input row: prompt + CQL input + keyword overlay ------------------
    ImGui::TextUnformatted("CQL>");
    ImGui::SameLine();
    ImGui::PushItemWidth(ImGui::GetContentRegionAvail().x);
    const ImGuiInputTextFlags input_flags =
        ImGuiInputTextFlags_EnterReturnsTrue |
        ImGuiInputTextFlags_CallbackCompletion |
        ImGuiInputTextFlags_CallbackHistory;
    const bool submitted =
        ImGui::InputText("##cql_input", state.input, sizeof(state.input),
                          input_flags, input_callback, &state);
    draw_keyword_overlay(state);
    ImGui::PopItemWidth();

    // -- Enter: echo → CqlSink → history push + save → clear -------------
    if (submitted) {
        const std::string_view input(state.input);
        if (!input.empty()) {
            state.output_lines.push_back("> " + std::string(input));
            if (cql_sink) {
                cql_sink(input);  // the app runs the query and appends
                                  // results through append_result_lines
            }
            push_history(state, input);
            save_history(state);
            state.input[0] = '\0';
        }
    }
    ImGui::End();
}

} // namespace apeiron::viz
