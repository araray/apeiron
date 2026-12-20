// tests/test_shell.cpp
// ============================================================================
// Apeiron — Shell Tests (T2-09: persistent REPL core)
// ============================================================================
//
// Unit tests for apeiron::ui::Shell — the terminal-free core of
// `aprn shell`:
//   - line routing: blank / exit words / ':':escapes / statements
//   - CQL dispatch through the bound executor (STATS, SELECT, HELP)
//   - CQL-or-NL dispatch: parse failures print the parse error plus the
//     NL hook reply; the hook itself is replaceable (T2-10 landing point)
//   - escape routing: :help, :stats, :render (args, errors, no-graph),
//     unknown escapes
//   - history: in-memory store, :history listing, :history N replay,
//     <arena>.history file append (one line per dispatched statement)
//   - TAB completion wordlist + longest-common-prefix completer
//   - :tui launcher hook
//
// The getline loop, prompt and TUI event loop stay in main.cpp / TuiApp
// and are covered by the CLI smoke, not here.
// ============================================================================

#include "apeiron/ui/Shell.hpp"

#include "apeiron/core/Graph.hpp"
#include "apeiron/query/Executor.hpp"

#include "test_helpers.hpp"

#include <gtest/gtest.h>

#include <fstream>
#include <iterator>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

using namespace apeiron;
using apeiron::ui::Shell;
using apeiron::ui::ShellResponse;
using Action = ShellResponse::Action;
using apeiron::test::TempFile;

/// Feed a line for its side effects (history/escapes), deliberately
/// ignoring the response. The void cast keeps [[nodiscard]] quiet.
void feed(Shell& shell, const char* line) {
    (void)shell.handle_line(line);
}

// ---------------------------------------------------------------------------
// Fixture: a small graph bound to one executor + shell
// ---------------------------------------------------------------------------

class ShellTest : public ::testing::Test {
protected:
    void SetUp() override {
        // 10-node ring, three communities of 4/3/3 nodes.
        graph = core::Graph(10);
        for (uint32_t i = 0; i < 10; ++i) {
            graph.add_edge(i, (i + 1) % 10);
        }
        communities = {0, 0, 0, 0, 1, 1, 1, 2, 2, 2};

        ctx.graph = &graph;
        ctx.communities = &communities;

        executor = std::make_unique<query::Executor>(ctx);
        shell = std::make_unique<Shell>(*executor);
    }

    core::Graph graph;
    std::vector<uint32_t> communities;
    query::ExecutorContext ctx;
    std::unique_ptr<query::Executor> executor;
    std::unique_ptr<Shell> shell;
};

// ---- Blank lines -----------------------------------------------------------

TEST_F(ShellTest, BlankLinesAreIgnored) {
    for (const std::string blank : {"", "   ", "\t", " \r "}) {
        auto r = shell->handle_line(blank);
        EXPECT_EQ(r.action, Action::Continue);
        EXPECT_TRUE(r.output.empty()) << "blank line <" << blank << ">";
    }
    EXPECT_TRUE(shell->history().empty());
    EXPECT_EQ(shell->statements_executed(), 0u);
}

// ---- Exit words -------------------------------------------------------------

TEST_F(ShellTest, ExitWords) {
    EXPECT_EQ(apeiron::ui::kShellPrompt, "aprn> ");

    for (const std::string word :
         {"quit", "QUIT", "Quit", "exit", ":q", ":Q", ":quit", ":exit"}) {
        auto r = shell->handle_line(word);
        EXPECT_EQ(r.action, Action::Exit) << "word <" << word << ">";
        EXPECT_TRUE(r.output.empty());
    }
    // A longer line starting with an exit word is a statement, not an exit.
    auto r = shell->handle_line("quit extra words");
    EXPECT_EQ(r.action, Action::Continue);
    EXPECT_NE(r.output.find("parse error"), std::string::npos);
}

// ---- CQL statement dispatch --------------------------------------------------

TEST_F(ShellTest, CqlStatementsRunThroughTheExecutor) {
    auto stats = shell->handle_line("STATS");
    EXPECT_EQ(stats.action, Action::Continue);
    EXPECT_NE(stats.output.find("Graph Statistics"), std::string::npos);
    EXPECT_NE(stats.output.find("Nodes:"), std::string::npos);

    auto select = shell->handle_line("SELECT * FROM nodes WHERE community = 0");
    EXPECT_EQ(select.action, Action::Continue);
    EXPECT_NE(select.output.find("4 node(s) matched"), std::string::npos);

    EXPECT_EQ(shell->history().size(), 2u);
    EXPECT_EQ(shell->statements_executed(), 2u);
}

// ---- CQL-or-NL dispatch ------------------------------------------------------

TEST_F(ShellTest, ParseErrorStaysAParseError) {
    // CQL-03: a line that does not parse is never routed to the NL agent.
    std::vector<std::string> seen;
    shell->set_nl_dispatch([&seen](const std::string& line) -> std::string {
        seen.push_back(line);
        return "NL-HOOK: " + line;
    });
    auto r = shell->handle_line("what lives in this graph?");
    EXPECT_EQ(r.action, Action::Continue);
    EXPECT_NE(r.output.find("parse error at offset"), std::string::npos);
    EXPECT_NE(r.output.find(":ask what lives in this graph?"), std::string::npos);
    EXPECT_EQ(r.output.find("NL-HOOK"), std::string::npos);
    EXPECT_TRUE(seen.empty());
    // The line was dispatched as a statement, so it is kept for :history.
    ASSERT_EQ(shell->history().size(), 1u);
    EXPECT_EQ(shell->history()[0], "what lives in this graph?");
}

TEST_F(ShellTest, AskEscapeIsTheOnlyNlRoute) {
    std::vector<std::string> seen;
    shell->set_nl_dispatch([&seen](const std::string& line) -> std::string {
        seen.push_back(line);
        return "NL-HOOK: " + line;
    });
    auto r = shell->handle_line(":ask hello graph");
    ASSERT_EQ(seen.size(), 1u);
    EXPECT_EQ(seen[0], "hello graph");
    EXPECT_NE(r.output.find("NL-HOOK: hello graph"), std::string::npos);
    EXPECT_EQ(r.output.find("parse error"), std::string::npos);
    EXPECT_NE(shell->handle_line(":ask").output.find("usage: :ask"), std::string::npos);
    EXPECT_EQ(seen.size(), 1u);
    // The default hook is the honest placeholder.
    auto plain = std::make_unique<Shell>(*executor);
    EXPECT_NE(plain->handle_line(":ask anything").output.find("NL agent"), std::string::npos);
}

TEST_F(ShellTest, StatementsGetTheExecutorLimits) {
    // The shell runs through Executor::run: a statement over a size limit
    // is refused with the limit status like in every other client.
    executor->context().limits.max_rows = 3;
    auto r = shell->handle_line("SELECT * FROM nodes LIMIT 4");
    EXPECT_NE(r.output.find("limit exceeded"), std::string::npos) << r.output;
}

// ---- Input hygiene ------------------------------------------------------------

TEST_F(ShellTest, TrimsWhitespaceAndCarriageReturns) {
    // CRLF-piped input and stray spaces must not reach the parser.
    for (const std::string line : {"STATS\r", "  STATS  ", "\tSTATS\t"}) {
        auto r = shell->handle_line(line);
        EXPECT_EQ(r.action, Action::Continue) << "line <" << line << ">";
        EXPECT_NE(r.output.find("Graph Statistics"), std::string::npos)
            << "line <" << line << ">";
    }
}

// ---- Escapes ------------------------------------------------------------------

TEST_F(ShellTest, HelpEscapeListsAllEscapes) {
    auto r = shell->handle_line(":help");
    EXPECT_EQ(r.action, Action::Continue);
    for (const char* escape :
         {":tui", ":render", ":stats", ":history", ":quit"}) {
        EXPECT_NE(r.output.find(escape), std::string::npos) << escape;
    }
    // Escapes are shell-internal: not recorded, not counted.
    EXPECT_TRUE(shell->history().empty());
    EXPECT_EQ(shell->statements_executed(), 0u);
}

TEST_F(ShellTest, UnknownEscapeIsAOneLineError) {
    auto r = shell->handle_line(":foo");
    EXPECT_EQ(r.action, Action::Continue);
    EXPECT_NE(r.output.find("unknown escape ':foo'"), std::string::npos);
    EXPECT_NE(r.output.find(":help"), std::string::npos);
    EXPECT_TRUE(shell->history().empty());
}

TEST_F(ShellTest, StatsEscapeAddsSessionCounters) {
    feed(*shell, "STATS");
    feed(*shell, "HELP");
    auto r = shell->handle_line(":stats");
    EXPECT_NE(r.output.find("Graph Statistics"), std::string::npos);
    EXPECT_NE(r.output.find("2 statement(s) dispatched"), std::string::npos);
    EXPECT_NE(r.output.find("2 history line(s)"), std::string::npos);
    // No history file was configured: the session line says nothing about one.
    EXPECT_EQ(r.output.find("history file:"), std::string::npos);
}

TEST_F(ShellTest, RenderEscapeRendersTheSessionGraph) {
    auto r = shell->handle_line(":render -w 40 -h 20");
    EXPECT_EQ(r.action, Action::Continue);
    EXPECT_FALSE(r.output.empty());
    EXPECT_NE(r.output.find('\n'), std::string::npos);

    // Defaults (no arguments) render too.
    auto r2 = shell->handle_line(":render");
    EXPECT_FALSE(r2.output.empty());

    // Escapes are not history entries.
    EXPECT_TRUE(shell->history().empty());
}

TEST_F(ShellTest, RenderEscapeRejectsBadArguments) {
    for (const std::string bad :
         {":render -w abc", ":render -w", ":render -w 0", ":render -x 5",
          // Above the 4096 side the canvas would not be drawn.
          ":render -w 4097", ":render -h 4294967295"}) {
        auto r = shell->handle_line(bad);
        EXPECT_EQ(r.action, Action::Continue) << "line <" << bad << ">";
        EXPECT_NE(r.output.find("usage: :render"), std::string::npos)
            << "line <" << bad << ">";
    }
}

TEST(ShellNoGraph, RenderAndStatsWithoutAGraph) {
    // An executor without a bound graph reports cleanly instead of
    // crashing (the :tui-less demo path can produce this only via API
    // misuse, but the shell must never segfault).
    query::ExecutorContext ctx;
    query::Executor executor(ctx);
    Shell shell(executor);

    auto render = shell.handle_line(":render");
    EXPECT_NE(render.output.find("no graph loaded"), std::string::npos);

    auto stats = shell.handle_line(":stats");
    EXPECT_NE(stats.output.find("No graph loaded"), std::string::npos);
    EXPECT_NE(stats.output.find("0 statement(s) dispatched"), std::string::npos);
}

// ---- History: store, list, replay, file --------------------------------------

TEST_F(ShellTest, HistoryListsAndReplays) {
    feed(*shell, "STATS");
    feed(*shell, "HELP");
    feed(*shell, "SELECT * FROM nodes WHERE community = 1");

    auto list = shell->handle_line(":history");
    EXPECT_EQ(list.action, Action::Continue);
    EXPECT_NE(list.output.find("1  STATS"), std::string::npos);
    EXPECT_NE(list.output.find("2  HELP"), std::string::npos);
    EXPECT_NE(list.output.find("3  SELECT * FROM nodes WHERE community = 1"),
              std::string::npos);

    // Replay entry 2: HELP runs again and is recorded as a new entry.
    auto replay = shell->handle_line(":history 2");
    EXPECT_EQ(replay.action, Action::Continue);
    EXPECT_NE(replay.output.find("Categorical Query Language"),
              std::string::npos);
    ASSERT_EQ(shell->history().size(), 4u);
    EXPECT_EQ(shell->history().back(), "HELP");
    EXPECT_EQ(shell->statements_executed(), 4u);

    // Out-of-range and malformed indices are one-line errors.
    for (const std::string bad : {":history 0", ":history 99", ":history x"}) {
        auto r = shell->handle_line(bad);
        EXPECT_EQ(r.action, Action::Continue) << "line <" << bad << ">";
        EXPECT_NE(r.output.find("Error: :history expects an entry number"),
                  std::string::npos)
            << "line <" << bad << ">";
    }
    // Failed :history lookups dispatched nothing new.
    EXPECT_EQ(shell->history().size(), 4u);
}

TEST_F(ShellTest, HistoryFileAppendsOneLinePerStatement) {
    TempFile history_file(".history");
    Shell::Options opts;
    opts.history_path = history_file.path();
    Shell file_shell(*executor, opts);

    feed(file_shell, "STATS");
    feed(file_shell, "SELECT * FROM nodes");
    feed(file_shell, "what is this?");   // parse failure: still kept
    feed(file_shell, ":help");            // escape: NOT kept
    feed(file_shell, "quit");             // exit: NOT kept

    std::ifstream in(history_file.path());
    std::string content((std::istreambuf_iterator<char>(in)),
                         std::istreambuf_iterator<char>());
    EXPECT_EQ(content, "STATS\nSELECT * FROM nodes\nwhat is this?\n");

    // A replay is a fresh dispatch, so it appends too.
    feed(file_shell, ":history 1");
    std::ifstream in2(history_file.path());
    std::string content2((std::istreambuf_iterator<char>(in2)),
                          std::istreambuf_iterator<char>());
    EXPECT_EQ(content2,
              "STATS\nSELECT * FROM nodes\nwhat is this?\nSTATS\n");
}

// ---- TAB completion (shared wordlist; wired into the TUI input) ---------------

TEST(ShellCompletion, CompletesCqlKeywords) {
    EXPECT_EQ(apeiron::ui::complete_input("SEL"), "SELECT");
    EXPECT_EQ(apeiron::ui::complete_input("sel"), "SELECT");
    // A lone match canonicalizes the casing.
    EXPECT_EQ(apeiron::ui::complete_input("stats"), "STATS");
    EXPECT_EQ(apeiron::ui::complete_input("SELECT * FROM gr"),
              "SELECT * FROM GRAPH");
    // "no" is ambiguous (NOT vs NODES): the shared prefix replaces it.
    EXPECT_EQ(apeiron::ui::complete_input("SELECT * FROM no"),
              "SELECT * FROM NO");
    EXPECT_EQ(apeiron::ui::complete_input("SELECT * FROM nod"),
              "SELECT * FROM NODES");
    // COMMUNITY is recognized case-insensitively at statement position.
    EXPECT_EQ(apeiron::ui::complete_input("commun"), "COMMUNITY");
}

TEST(ShellCompletion, CompletesShellEscapes) {
    EXPECT_EQ(apeiron::ui::complete_input(":ren"), ":render");
    EXPECT_EQ(apeiron::ui::complete_input(":t"), ":tui");
    // ":h" is ambiguous (:help vs :history): the common prefix adds
    // nothing, so the line comes back unchanged.
    EXPECT_EQ(apeiron::ui::complete_input(":h"), ":h");
    // ":q" is ambiguous (:q vs :quit) with no longer shared prefix.
    EXPECT_EQ(apeiron::ui::complete_input(":q"), ":q");
    EXPECT_EQ(apeiron::ui::complete_input(":qui"), ":quit");
}

TEST(ShellCompletion, UnmatchedAndExactInputUnchanged) {
    EXPECT_EQ(apeiron::ui::complete_input(""), "");
    EXPECT_EQ(apeiron::ui::complete_input("zzz"), "zzz");
    EXPECT_EQ(apeiron::ui::complete_input("connected_to(4"),
              "connected_to(4");   // no candidate: untouched
    // Exact (case-insensitive) matches gain nothing.
    EXPECT_EQ(apeiron::ui::complete_input("HELP"), "HELP");
    EXPECT_EQ(apeiron::ui::complete_input(":stats"), ":stats");
}

TEST(ShellCompletion, CandidateListContents) {
    const auto& words = apeiron::ui::completion_candidates();
    EXPECT_FALSE(words.empty());
    for (const char* needed :
         {"SELECT", "COMMUNITY", ":tui", ":render", ":stats", ":history",
          ":help", ":quit", "quit", "exit"}) {
        bool found = false;
        for (const auto& w : words) found = found || w == needed;
        EXPECT_TRUE(found) << "missing candidate " << needed;
    }
}

// ---- :tui launcher hook -------------------------------------------------------

TEST_F(ShellTest, TuiEscapeInvokesTheLauncher) {
    int launches = 0;
    shell->set_tui_launcher([&launches]() -> std::string {
        ++launches;
        return "TUI-OPENED-AND-CLOSED";
    });
    auto r = shell->handle_line(":tui");
    EXPECT_EQ(r.action, Action::Continue);
    EXPECT_EQ(launches, 1);
    EXPECT_EQ(r.output, "TUI-OPENED-AND-CLOSED");
    EXPECT_TRUE(shell->history().empty());
}

TEST_F(ShellTest, TuiEscapeWithoutALauncher) {
    auto r = shell->handle_line(":tui");
    EXPECT_EQ(r.action, Action::Continue);
    EXPECT_NE(r.output.find(":tui is unavailable"), std::string::npos);
}

// Spec T17: an exception from one line is that line's error, and the shell
// goes on. Executor::run lets host-callback exceptions through (the Python
// binding raises its own); the shell died of one with SIGABRT.
TEST_F(ShellTest, AnExceptionFromALineIsThatLinesError) {
    auto calls = std::make_shared<int>(0);
    ctx.prepare = [calls](const query::Statement&) {
        if ((*calls)++ == 0) throw std::runtime_error("boom");  // the first statement only
    };
    query::Executor throwing(ctx);
    Shell sh(throwing);
    ShellResponse r;
    EXPECT_NO_THROW(r = sh.handle_line("STATS"));
    EXPECT_EQ(r.action, Action::Continue);
    EXPECT_NE(r.output.find("internal error: boom"), std::string::npos) << r.output;
    EXPECT_NE(sh.handle_line("STATS").output.find("Nodes:"), std::string::npos);

    // Escapes too: a launcher that throws.
    sh.set_tui_launcher([]() -> std::string { throw std::runtime_error("no screen"); });
    EXPECT_NO_THROW(r = sh.handle_line(":tui"));
    EXPECT_NE(r.output.find("internal error: no screen"), std::string::npos) << r.output;
    EXPECT_EQ(sh.handle_line(":q").action, Action::Exit);
}
