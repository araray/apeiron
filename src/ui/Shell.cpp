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
    return iequals(std::string_view(candidate).substr(0, word.size()), word);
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
    "usage: :render [-w N] [-h N]  (dot sizes, default 160 x 80)";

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
            // Shell escapes (see handle_escape) and exit words.
            ":tui", ":render", ":stats", ":history", ":help",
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
           "  :render [-w N] [-h N]   Braille render of the session graph\n"
           "                          (dot sizes, default 160 x 80)\n"
           "  :stats                  Graph statistics + session counters\n"
           "  :history [N]            List dispatched statements; re-run\n"
           "                          entry N (1-based, oldest first)\n"
           "  :help                   This text\n"
           "  :quit, :q               Exit the shell (also: quit, exit, EOF)\n"
           "Anything else is a CQL statement (try HELP). Statements that\n"
           "fail to parse fall through to the natural-language hook.\n"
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
    if (line[0] == ':') return handle_escape(line);
    return handle_statement(line);
}

ShellResponse Shell::handle_statement(const std::string& line) {
    record_history(line);
    ++statements_executed_;

    auto parsed = query::parse(line);
    if (!parsed) {
        // Not valid CQL: either a typo or natural language. The NL hook
        // (T2-10 placeholder) answers the latter; the parse error is
        // still printed so the former is debuggable.
        return reply("Error: " + parsed.error().format() + "\n" +
                    nl_dispatch_(line));
    }
    return reply(executor_->execute(*parsed).format());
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
    if (iequals(name, "render")) return render_escape(args);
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
        if (!tui_launcher_) {
            return reply("Error: :tui is unavailable in this context");
        }
        return reply(tui_launcher_());
    }
    return reply("Error: unknown escape ':" + name + "' — try :help");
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
        if (!value || *value == 0) {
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
