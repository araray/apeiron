// include/apeiron/mcp/McpServer.hpp
// ============================================================================
// Apeiron — Optional MCP surface (spec v1.1 Part 18 "Optional MCP surface",
// S4 "Add optional MCP operations through the same scope and budget checks")
// ============================================================================
//
// A Model Context Protocol server over stdio (newline-delimited JSON-RPC
// 2.0) exposing narrow, typed, read-only operations on one arena:
//
//   apeiron_search   query, profile, k        ranked hits with locators
//   apeiron_path     two passage IDs, objective   a typed route, or bounded
//                                             alternatives
//   apeiron_explain  result ID and item       the item, its trail, warnings
//                                             and metric
//   apeiron_compare  two permitted experiment IDs   matched deltas
//   apeiron_packet   question, facets, tokenizer, budget   an evidence packet
//   apeiron_propose  method, review budget    temporary hypotheses, never
//                                             recorded
//
// The host binds what the server may see when it starts it: the arena, a
// scope (a saved experiment restored as the branch every tool runs on, and
// sources to forget on it), the directory of experiments a comparison may
// name, and the budgets (largest k, largest token budget, alternatives, a
// deadline per call). Every tool builds its dialect 2 statement from typed
// arguments (strings are quoted, keys and enums validated), so a prompt
// cannot reach another branch, a write or a file: the scope cannot be
// widened from inside a call. An argument beyond a budget is an error, never
// silently clamped. Passage text appears only in `quoted_evidence` fields.
// Nothing the server does writes to the arena or the disk; a read-only
// installation exposes no review or publication tool.
//
// ============================================================================

#pragma once

#include "apeiron/query/Cql2Session.hpp"
#include "apeiron/query/Shadow.hpp"

#include <cstdint>
#include <deque>
#include <filesystem>
#include <iosfwd>
#include <map>
#include <memory>
#include <optional>
#include <stop_token>
#include <string>
#include <string_view>
#include <vector>

namespace apeiron {
class ArenaSession;
}

namespace apeiron::query::cql2 {
class Session;
}

namespace apeiron::mcp {

/// What the host grants the server.
struct Bindings {
    /// A saved experiment (`SAVE name AS "file"`) restored as the scope;
    /// none: the scope is a branch of the baseline.
    std::optional<std::filesystem::path> scope_file;
    /// Family (`family:…`) or passage (`passage:…`, `row:…`) keys masked on
    /// the scope before any call.
    std::vector<std::string> forget;
    /// The directory whose experiment files apeiron_compare may name.
    std::optional<std::filesystem::path> experiments;
    uint64_t max_k = 50;            ///< Largest k and review budget
    uint64_t max_tokens = 16000;    ///< Largest packet budget
    uint64_t max_alternatives = 5;  ///< Largest number of alternative routes
    uint64_t deadline_ms = 0;       ///< Per call; 0: none
    std::size_t kept_results = 64;  ///< Results apeiron_explain can reach
    std::string clock_override;     ///< Tests: a fixed evaluation time
    /// Graph expansion, opted into only on a profile a shadow run validated
    /// for this corpus and projection (S4); none: apeiron_search refuses
    /// `expand`.
    std::optional<query::shadow::ExpansionProfile> expansion;
    /// Named search filters the host binds; apeiron_search offers their names.
    std::map<std::string, query::cql2::HostFilter, std::less<>> filters;
};

inline constexpr std::string_view kScopeBranch = "scope";

/// MCP protocol versions this server speaks, newest first.
inline constexpr std::string_view kProtocolVersions[] = {"2025-06-18", "2025-03-26", "2024-11-05"};

class Server {
public:
    Server(ArenaSession& session, Bindings bindings);
    ~Server();
    Server(const Server&) = delete;
    Server& operator=(const Server&) = delete;

    /// Why the bound scope could not be set up (the server refuses every
    /// call then); nullopt when it is ready.
    [[nodiscard]] const std::optional<std::string>& setup_error() const noexcept { return setup_error_; }

    /// One JSON-RPC message; the reply line, or nullopt for a notification.
    /// `stop` cancels a running tool call.
    [[nodiscard]] std::optional<std::string> handle(std::string_view line, std::stop_token stop = {});

    /// Serve until `in` ends: messages are read on this thread and run one at
    /// a time on a worker, so `notifications/cancelled` stops the call it
    /// names while it runs (and drops it while it waits). Returns 0.
    int serve(std::istream& in, std::ostream& out);

    /// The tool descriptors (`tools/list`).
    [[nodiscard]] std::string tools_json() const;

private:
    /// handle() without its guard: may throw on a malformed message.
    [[nodiscard]] std::optional<std::string> handle_unchecked(std::string_view line, std::stop_token stop);
    struct Call;
    std::string call_tool(const std::string& name, const std::string& args_json, std::stop_token stop);
    std::string run_read(const std::string& statement, std::stop_token stop, bool explain);
    std::optional<std::string> experiment_branch(const std::string& id, std::string& why, std::stop_token stop);

    ArenaSession& session_;
    Bindings bind_;
    std::unique_ptr<query::cql2::Session> q_;
    std::optional<std::string> setup_error_;
    std::string protocol_ = std::string(kProtocolVersions[0]);
    std::deque<std::pair<std::string, std::string>> results_;  ///< result id → envelope
    std::map<std::string, std::string> restored_;               ///< experiment id → branch
};

}  // namespace apeiron::mcp
