// src/ui/Shell.cpp
// ============================================================================
// Apeiron — Shell (REPL over one ArenaSession) — implementation
// ============================================================================
//
// See include/apeiron/ui/Shell.hpp for the design split (routing here,
// terminal in cmd_shell). The NL hook (nl_placeholder) is the marked
// landing point for the Python NL agent (T2-10).
//
// ============================================================================

#include "apeiron/ui/Shell.hpp"

// render_graph (headless Braille renderer) for the :render escape.
#include "apeiron/ui/TuiApp.hpp"

#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <optional>
#include <sstream>

namespace apeiron::ui {

namespace {

/// ASCII case-insensitive equality.
bool iequals(std::string_view a, std::string_view b) {
    if (a.size() != b.size()) return false;
    for (std::size_t i = 0; i < a.size(); ++i) {
        if (std::tolower(static_cast<unsigned char>(a[i])) !=
                std::tolower(static_cast<unsigned char>(b[i]))) {
            return false;
        }
    }
    return true;
}

/// Case-insensitive prefix test: does `candidate` start with `word`?
bool istarts_with(const std::string& candidate, std::string_view word) {
    if (candidate.size() < word.size()) return false;
    const std::string_view prefix(candidate.data(), word.size());
    return iequals(prefix, word);
}

/// Trim leading/trailing whitespace (incl. CR from CRLF-piped input).
std::string trim(std::string s) {
    const char* ws = " \t\r\n\f\v";
    const auto first = s.find_first_not_of(ws);
    if (first == std::string::npos) return {};
    const auto last = s.find_last_not_of(ws);
    return s.substr(first, last - first + 1);
}

/// Parse an unsigned decimal integer; std::nullopt on any garbage.
std::optional<uint32_t> parse_uint(std::string_view text) {
    if (text.empty() || text.size() > 10) return std::nullopt;
    uint64_t value = 0;
    for (char c : text) {
        if (c < '0' || c > '9') return std::nullopt;
        value = value * 10 + static_cast<uint64_t>(c - '0');
        if (value > UINT32_MAX) return std::nullopt;
    }
    return static_cast<uint32_t>(value);
}

/// Longest common prefix of two strings.
std::string common_prefix(const std::string& a, const std::string& b) {
    std::size_t n = std::min(a.size(), b.size());
    std::size_t i = 0;
    while (i < n && a[i] == b[i]) ++i;
    return a.substr(0, i);
}

/// Exit words accepted anywhere (bare or as escapes).
bool is_exit_word(std::string_view word) {
    return iequals(word, "quit") || iequals(word, "exit");
}

/// A Continue response carrying `output` (both fields initialized so
/// -Wmissing-field-initializers stays quiet under -Wextra).
ShellResponse reply(std::string output) {
    return ShellResponse{.action = ShellResponse::Action::Continue,
                        .output = std::move(output)};
}

constexpr std::string_view kRenderUsage =
    "usage: :render [-w N] [-h N]  (dot sizes from 1 to 4096, default 160 x 80)";
static_assert(kMaxRenderSide == 4096, "keep kRenderUsage in step with kMaxRenderSide");

}  // namespace

// ---------------------------------------------------------------------------
// NL hook placeholder (T2-10)
// ---------------------------------------------------------------------------

std::string nl_placeholder(const std::string& line) {
    (void)line;  // The NL agent (T2-10) consumes the line; nothing to do yet.
    return "natural-language queries arrive with the NL agent (T2-10)";
}

// ---------------------------------------------------------------------------
// Completion
// ---------------------------------------------------------------------------

const std::vector<std::string>& completion_candidates() {
    static const std::vector<std::string> candidates = [] {
        std::vector<std::string> words = {
            // CQL keywords — mirrors the lexer's keyword map...
            "SELECT", "FROM", "WHERE", "AND", "OR", "NOT",
            "PREDICT", "PATHFIND", "TO", "NEAREST", "STATS", "HELP",
            "MAPPER", "SEARCH", "HOMOLOGY", "CONSISTENCY",
            "NODES", "EDGES", "CLUSTERS", "GRAPH",
            // ...plus COMMUNITY, which the parser recognizes case-insensitively
            // at statement position (it doubles as a WHERE field name).
            "COMMUNITY",
            // Shell escapes (see handle_escape), the TUI dashboard's
            // bottom-pane escapes (:repl/:map run there — listed so the
            // shared TAB completer offers them), and exit words.
            ":tui", ":render", ":stats", ":history", ":help",
            ":mode", ":repl", ":map", ":inspect", ":cql2",
            ":quit", ":q", ":exit", "quit", "exit",
        };
        return words;
    }();
    return candidates;
}

std::string complete_input(std::string_view line) {
    // The trailing word is what TAB completes; everything before it (with
    // its trailing whitespace) is kept verbatim.
    const auto split = line.find_last_of(" \t");
    const bool has_split = split != std::string_view::npos;
    const std::string_view head =
        has_split ? line.substr(0, split + 1) : std::string_view{};
    const std::string word(
        has_split ? line.substr(split + 1) : line);

    if (word.empty()) return std::string(line);

    std::string completion;
    bool matched = false;
    for (const auto& candidate : completion_candidates()) {
        if (!istarts_with(candidate, word)) continue;
        completion = matched ? common_prefix(completion, candidate) : candidate;
        matched = true;
    }
    // No candidate, or the completion adds nothing beyond the typed casing.
    if (!matched || completion == word) {
        return std::string(line);
    }
    return std::string(head) + completion;
}

// ---------------------------------------------------------------------------
// Help
// ---------------------------------------------------------------------------

std::string shell_help_text() {
    return "Shell escapes (':'-prefixed lines):\n"
           "  :tui                    Launch the TUI dashboard in-process; the\n"
           "                          shell resumes when it exits\n"
           "  :mode [repl|tui]        Mode toggle: report the current mode, or\n"
           "                          switch between this REPL and the dashboard\n"
           "  :repl                   (dashboard bottom pane) drop to the REPL\n"
           "                          without quitting; here it just reports\n"
           "  :map                    (dashboard bottom pane) return pane focus\n"
           "                          to the map; no panes in the plain shell\n"
           "  :render [-w N] [-h N]   Braille render of the session graph\n"
           "                          (dot sizes, default 160 x 80)\n"
           "  :stats                  Graph statistics + session counters\n"
           "  :history [N]            List dispatched statements; re-run\n"
           "                          entry N (1-based, oldest first)\n"
           "  :ask <question>         Ask in natural language (the NL agent)\n"
           "  :inspect ROW [pin ROW]  Inspect a passage on the dialect 2 branch:\n"
           "                          edit scope, witnesses, exclusion and the\n"
           "                          route from the pinned row (same lines as\n"
           "                          the viewer's inspector)\n"
           "  :cql2 STATEMENTS        Run dialect 2 statements in this session\n"
           "  :help                   This text\n"
           "  :quit, :q               Exit the shell (also: quit, exit, EOF)\n"
           "Anything else is a CQL statement (try HELP). A statement that\n"
           "does not parse is reported as a parse error; it is never sent\n"
           "to the natural-language agent (use :ask for that).\n"
           "TAB completion lives in the TUI command pane (:tui); the\n"
           "plain shell prompt reads cooked lines and cannot intercept TAB.";
}

// ---------------------------------------------------------------------------
// Shell
// ---------------------------------------------------------------------------

Shell::Shell(query::Executor& executor, Options options)
    : executor_(&executor), options_(std::move(options)) {
    nl_dispatch_ = nl_placeholder;  // T2-10 replaces this hook.
    if (!options_.history_path.empty()) {
        history_file_.open(options_.history_path, std::ios::app);
        if (!history_file_) {
            std::cerr << "Warning: cannot open history file "
                      << options_.history_path << " — keeping history in "
                      << "memory only.\n";
        }
    }
}

Shell::Shell(query::Executor& executor) : Shell(executor, Options{}) {}

const std::vector<std::string>& Shell::history() const noexcept {
    return history_;
}

std::size_t Shell::statements_executed() const noexcept {
    return statements_executed_;
}

const std::string& Shell::mode() const noexcept { return mode_; }

void Shell::set_nl_dispatch(NlDispatch dispatch) {
    nl_dispatch_ = std::move(dispatch);
}

void Shell::set_tui_launcher(TuiLauncher launcher) {
    tui_launcher_ = std::move(launcher);
}

ShellResponse Shell::handle_line(std::string line) {
    line = trim(std::move(line));
    if (line.empty()) return {};

    if (is_exit_word(line)) {
        return ShellResponse{.action = ShellResponse::Action::Exit,
                            .output = {}};
    }
    // Spec T17: an exception from one line (a host callback, a parser bug)
    // is that line's error; the shell died of one with SIGABRT. Executor::run
    // lets them through on purpose, so bindings can raise their own.
    try {
        if (line[0] == ':') return handle_escape(line);
        return handle_statement(line);
    } catch (const std::exception& e) {
        return reply(std::string("Error: internal error: ") + e.what());
    }
}

ShellResponse Shell::handle_statement(const std::string& line) {
    record_history(line);
    ++statements_executed_;

    // Through Executor::run, so the size limits and typed parse errors
    // apply here as in every other client (spec v1.1 CQL-02). A line that
    // does not parse stays a parse error: natural language goes only
    // through the explicit :ask escape (CQL-03).
    const auto result = executor_->run(line);
    std::string out = result.format();
    if (result.error && result.error->stage == "parse") {
        out += "\n(not CQL; to ask in natural language: :ask " + line + ")";
    }
    return reply(std::move(out));
}

ShellResponse Shell::handle_escape(const std::string& line) {
    // Split ":name" from the rest (the arguments).
    const auto space = line.find_first_of(" \t");
    const std::string name = line.substr(1, space == std::string::npos
                                              ? std::string::npos
                                              : space - 1);
    const std::string args =
        space == std::string::npos
            ? std::string{}
            : trim(line.substr(space + 1));

    if (iequals(name, "q") || is_exit_word(name)) {
        return ShellResponse{.action = ShellResponse::Action::Exit,
                            .output = {}};
    }
    if (iequals(name, "help")) return reply(shell_help_text());
    if (iequals(name, "ask")) {
        if (args.empty()) return reply("usage: :ask <question in natural language>");
        return reply(nl_dispatch_(args));
    }
    if (iequals(name, "stats")) {
        auto result = executor_->run("STATS");
        std::ostringstream oss;
        oss << result.format() << "\n"
            << "Session: " << statements_executed_
            << " statement(s) dispatched, " << history_.size()
            << " history line(s)";
        if (!options_.history_path.empty()) {
            oss << ", history file: " << options_.history_path.string();
        }
        return reply(oss.str());
    }
    if (iequals(name, "inspect") || iequals(name, "cql2")) {
        if (!cql2_) return reply("dialect 2 needs an arena: open one with -f");
        const auto r = query::cql2::client_command(*cql2_, line);
        return reply(r ? r->text : std::string("not a dialect 2 line"));
    }
    if (iequals(name, "render")) return render_escape(args);
    if (iequals(name, "mode")) return mode_escape(args);
    // TUI bottom-pane escapes (T2-17): they act inside the dashboard;
    // in the plain shell they answer honestly instead of erroring.
    if (iequals(name, "repl")) {
        return reply("already in the REPL — ':tui' opens the dashboard, "
                   "':quit' exits");
    }
    if (iequals(name, "map")) {
        return reply("no dashboard panes in the plain shell — ':tui' opens "
                   "the dashboard (':map' works there)");
    }
    if (iequals(name, "history")) {
        if (args.empty()) {
            if (history_.empty()) {
                return reply("(no statements yet)");
            }
            std::ostringstream oss;
            oss << "History:\n";
            for (std::size_t i = 0; i < history_.size(); ++i) {
                oss << "  " << std::setw(3) << (i + 1) << "  " << history_[i]
                    << "\n";
            }
            // The loop appends one newline per entry; drop the last so the
            // caller's single trailing newline isn't doubled.
            std::string text = oss.str();
            if (!text.empty() && text.back() == '\n') text.pop_back();
            return reply(text);
        }
        const auto index = parse_uint(args);
        if (!index || *index == 0 || *index > history_.size()) {
            return reply(
                "Error: :history expects an entry number in 1.." +
                std::to_string(history_.size()));
        }
        return handle_statement(history_[*index - 1]);
    }
    if (iequals(name, "tui")) {
        return launch_tui();
    }
    return reply("Error: unknown escape ':" + name + "' — try :help");
}

/// :tui / :mode tui — one dashboard launch through the attached launcher,
/// with the mode member reflecting where control sits before/after.
ShellResponse Shell::launch_tui() {
    if (!tui_launcher_) {
        return reply("Error: :tui is unavailable in this context");
    }
    mode_ = "tui";
    std::string output = tui_launcher_();
    mode_ = "repl";
    return reply(std::move(output));
}

/// :mode — the T2-17 mode toggle: report, or switch repl <-> tui.
ShellResponse Shell::mode_escape(const std::string& args) {
    const std::string arg = trim(args);
    if (arg.empty()) {
        return reply("mode: " + mode_ +
                    " — ':mode tui' opens the dashboard, ':mode repl' "
                    "stays in the shell");
    }
    if (iequals(arg, "repl")) {
        mode_ = "repl";
        return reply("mode: repl — shell input (CQL statements + escapes)");
    }
    if (iequals(arg, "tui")) {
        return launch_tui();
    }
    return reply("Error: :mode expects 'tui' or 'repl'");
}

ShellResponse Shell::render_escape(const std::string& args) {
    uint32_t w = options_.render_w;
    uint32_t h = options_.render_h;

    // Parse the (optional) size flags. Everything must be recognized;
    // anything else is a one-line usage error.
    std::istringstream in(args);
    std::string token;
    while (in >> token) {
        uint32_t* target = nullptr;
        if (token == "-w") {
            target = &w;
        } else if (token == "-h") {
            target = &h;
        } else {
            return reply("Error: " + std::string(kRenderUsage));
        }
        if (!(in >> token)) {
            return reply("Error: " + std::string(kRenderUsage));
        }
        const auto value = parse_uint(token);
        if (!value || *value == 0 || *value > kMaxRenderSide) {
            return reply("Error: " + std::string(kRenderUsage));
        }
        *target = *value;
    }

    const auto& ctx = executor_->context();
    if (!ctx.graph) {
        return reply("Error: no graph loaded for :render");
    }
    static const std::vector<uint32_t> no_communities;
    const std::vector<uint32_t>& communities =
        ctx.communities ? *ctx.communities : no_communities;

    return reply(render_graph(*ctx.graph, w, h, communities,
                             options_.render_color));
}

void Shell::record_history(const std::string& line) {
    history_.push_back(line);
    // Flush per line so the file is consistent even if the process dies
    // (and so tests can read it back while the Shell is still alive).
    if (history_file_) history_file_ << line << '\n' << std::flush;
}

}  // namespace apeiron::ui
