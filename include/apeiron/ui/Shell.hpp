// include/apeiron/ui/Shell.hpp
// ============================================================================
// Apeiron — Shell (REPL over one ArenaSession)
// ============================================================================
//
// The testable core of `aprn shell` (T2-09): routing of one input line to
//   - shell escapes (lines starting with ':'),
//   - CQL statements (query::parse + the session executor), or
//   - the natural-language hook when CQL parsing fails.
//
// The class holds no terminal: cmd_shell() in main.cpp owns the
// std::getline loop and the prompt, and prints the ShellResponse text.
// That split keeps routing, history and the NL hook unit-testable without
// a terminal (tests/test_shell.cpp).
//
// State persistence is the point of the shell: ONE executor is bound for
// the whole session, so in-memory state written by one statement
// (e.g. COMMUNITY labels in ExecutorContext::communities) is visible
// to the next statement — unlike one-shot `aprn cql`.
//
// Tab completion: the getline loop reads cooked lines and cannot intercept
// TAB (raw terminal mode is out of scope, T2-09). The completer lives
// here anyway (complete_input) and is wired into the TUI command pane —
// the one in-repo input that does see TAB — reached from the shell via
// the :tui escape.
//
// Mode toggle (T2-17): `:mode` reports where input currently goes ("repl"
// here, "tui" while the dashboard is up), `:mode tui` launches the
// dashboard and `:mode repl` stays in the shell. The dashboard's own
// bottom pane additionally understands ":repl" (drop back here without
// quitting) and ":map" (return its pane focus to the map) — the shell
// answers both honestly when they are typed here.
//
// Thread safety: NOT thread-safe. One shell per thread, like the executor
// it dispatches to.
//
// ============================================================================

#pragma once

#include "apeiron/query/Cql2Session.hpp"
#include "apeiron/query/Executor.hpp"
#include "apeiron/query/Parser.hpp"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <functional>
#include <string>
#include <string_view>
#include <vector>

namespace apeiron::ui {

/// Prompt printed before each shell input line (by the caller's loop).
inline constexpr std::string_view kShellPrompt = "aprn> ";
/// What the shell's input loop should do after one handled line.
struct ShellResponse {
    enum class Action { Continue, Exit };
    Action action = Action::Continue;
    std::string output;   ///< Text to print for this line (may be empty).
};

/// Natural-language dispatch hook (T2-10 placeholder). Receives the raw
/// input line after CQL parsing failed; returns the reply to print. The
/// default, nl_placeholder(), returns the honest placeholder message —
/// the Python NL agent (T2-10) replaces this hook.
using NlDispatch = std::function<std::string(const std::string& line)>;

/// In-process TUI launcher used by the :tui escape. Runs the dashboard
/// (blocking) and returns the message to print when it exits.
using TuiLauncher = std::function<std::string()>;

/// Default NL dispatch: the placeholder reply marking where T2-10 lands.
[[nodiscard]] std::string nl_placeholder(const std::string& line);

/// Candidate words for TAB completion: CQL keywords (the lexer's set plus
/// COMMUNITY, recognized at statement position), the shell escapes, and the
/// exit words.
[[nodiscard]] const std::vector<std::string>& completion_candidates();

/// Complete the trailing word of `line` against completion_candidates().
/// Matching is case-insensitive; a lone match replaces the word with the
/// canonical candidate (so "stats" becomes "STATS"). With several matches
/// the longest common prefix replaces the word; with no match — or when
/// the result is exactly what was typed — the line comes back unchanged.
[[nodiscard]] std::string complete_input(std::string_view line);

/// Shell escape summary printed by :help.
[[nodiscard]] std::string shell_help_text();

// ---------------------------------------------------------------------------
// Shell — line router + history over one executor
// ---------------------------------------------------------------------------

class Shell {
public:
    struct Options {
        /// File appended with every dispatched statement, one line each.
        /// Empty path → history stays in memory only (demo sessions).
        std::filesystem::path history_path;

        /// :render canvas size in dots (same meaning as `aprn render`).
        uint32_t render_w = 160;
        uint32_t render_h = 80;

        /// :render ANSI color switch.
        bool render_color = true;
    };

    /// Bind the shell to the session's executor. The executor (and the
    /// ExecutorContext it holds) must outlive the shell.
    explicit Shell(query::Executor& executor, Options options);

    /// Same, with default options. (Two overloads rather than a default
    /// argument: GCC 13 rejects `Options options = {}` — the nested
    /// Options' default member initializers are not yet usable inside the
    /// enclosing class definition.)
    explicit Shell(query::Executor& executor);

    /// Handle one input line (already read; no prompt/terminal here).
    /// Blank lines produce no output; `quit`/`exit`/`:q`/`:quit`/`:exit`
    /// request exit; `:`-prefixed lines are escapes; anything else is a
    /// statement (recorded in history, then parsed and executed, with parse
    /// failures falling through to the NL hook).
    [[nodiscard]] ShellResponse handle_line(std::string line);

    /// Dispatched statement lines, oldest first. Shell escapes, exit words
    /// and blank lines are not recorded.
    [[nodiscard]] const std::vector<std::string>& history() const noexcept;

    /// Statements dispatched so far, `:history N` replays included.
    [[nodiscard]] std::size_t statements_executed() const noexcept;

    /// Current input mode: "repl" (this shell loop) or "tui" (the
    /// dashboard launched through the :tui/:mode hook is running).
    /// T2-17 mode toggle — `:mode` reports it, `:mode tui` enters the
    /// dashboard, `:mode repl` stays in the shell.
    [[nodiscard]] const std::string& mode() const noexcept;

    /// Replace the NL hook (T2-10 lands here).
    void set_nl_dispatch(NlDispatch dispatch);

    /// Attach the :tui launcher (the CLI wires the FTXUI dashboard).
    void set_tui_launcher(TuiLauncher launcher);

    /// The dialect 2 session behind :inspect and :cql2 (null: those
    /// escapes say an arena is needed). It must outlive the shell.
    void set_cql2_session(query::cql2::Session* session) noexcept { cql2_ = session; }

private:
    [[nodiscard]] ShellResponse handle_statement(const std::string& line);
    [[nodiscard]] ShellResponse handle_escape(const std::string& line);
    [[nodiscard]] ShellResponse render_escape(const std::string& args);
    [[nodiscard]] ShellResponse mode_escape(const std::string& args);
    [[nodiscard]] ShellResponse launch_tui();
    void record_history(const std::string& line);

    query::Executor* executor_ = nullptr;
    Options options_;
    std::vector<std::string> history_;
    std::size_t statements_executed_ = 0;
    std::string mode_ = "repl";
    NlDispatch nl_dispatch_;
    TuiLauncher tui_launcher_;
    query::cql2::Session* cql2_ = nullptr;
    std::ofstream history_file_;
};

}  // namespace apeiron::ui
