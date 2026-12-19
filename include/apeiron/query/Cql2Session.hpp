// include/apeiron/query/Cql2Session.hpp
// ============================================================================
// Apeiron — executing CQL dialect 2 (spec v1.1 Part 15 CQL-01, Part 16
// API-01, Part 14 EXP-01; S2 deliverable 17)
// ============================================================================
//
// A Session runs checked dialect 2 statements against one ArenaSession. It
// holds the experiment (the pinned baseline and its branches, see
// systems::Experiment), the immutable named results, and the latest
// successful result of each kind per branch. Nothing it does writes the
// arena: branch operations change views, PREDICT returns a proposal report
// and records nothing, and SAVE writes only a new file under the granted
// destination.
//
// run() parses and checks the whole submission before the first statement
// executes (CQL-01: syntax, options, declarations, capabilities, names and
// destinations), then runs the statements in order and stops at the first
// error. Earlier statements stay done: there is no implicit transaction.
//
// Every statement yields one aprn.result/2.0 envelope (contracts/
// result.schema.json in this repository: the five worked variants of the
// design kit, and a variant for each other report):
//
//   {"schema":"aprn.result/2.0","operation_id":...,"status":"OK"|"DEGRADED"|
//    "PARTIAL"|"ERROR","context":{corpus,snapshot,projection,scope,recipe,
//    at}|null,"warnings":[...],"result":{"kind":...}}
//
// Identifiers are `prefix:64 hex`. A row with lineage is `passage:` its
// ID-01 passage key; a row without verified lineage is `row:` a digest of
// the arena and its entity@incarnation. Relations are `edge:` a digest of
// their endpoints' keys, type and direction. The context names the corpus
// (the arena identity), the snapshot (the branch head), the projection (the
// committed evidence), the scope (branch and view) and the recipe (the
// normalized statement and its resolved options).
//
// Statuses: PARTIAL for a defined prefix (a truncated or H1-refused barcode,
// inexact alternatives, a partial proposal scan, lists cut at max_rows);
// ERROR for no usable answer, with the error variant. A route search that
// finds no route is OK with the NO_PATH warning.
//
// ============================================================================

#pragma once

#include "apeiron/query/Cql2.hpp"
#include "apeiron/systems/SheafConsistency.hpp"

#include <cstdint>
#include <expected>
#include <filesystem>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <stop_token>
#include <string>
#include <string_view>
#include <vector>

namespace apeiron {
class ArenaSession;
namespace systems {
class Experiment;
}
}  // namespace apeiron

namespace apeiron::query::cql2 {

inline constexpr std::string_view kResultSchema = "aprn.result/2.0";

/// A host-bound search filter, named by SEARCH filter=NAME (spec: "the name
/// of a host-bound filter, never arbitrary code"). Terms of one kind are
/// alternatives; kinds present must all hold; an excluded term removes a
/// row whatever else holds.
struct HostFilter {
    std::set<std::string> tags, exclude_tags;          ///< Entity tags (aprn tag)
    std::set<std::string> families, exclude_families;  ///< family:<64 hex>, the cited source family
    std::set<std::string> sources, exclude_sources;    ///< Prefixes of the cited source's path
};

/// A filter from its comma-separated terms: `tag:NAME`, `family:<64 hex>`,
/// `source:PREFIX`, each optionally prefixed by `-` to exclude.
[[nodiscard]] std::expected<HostFilter, std::string> parse_filter(std::string_view spec);
/// The canonical terms, sorted and comma-joined.
[[nodiscard]] std::string filter_terms(const HostFilter& f);
/// `filter:<64 hex>`, the SHA-256 of the canonical terms.
[[nodiscard]] std::string filter_digest(const HostFilter& f);

/// One row as a filter sees it; each part is asked for only when the
/// filter has terms of its kind. `family` is a `family:` key or empty,
/// `source` the cited source path or empty.
struct FilterRow {
    std::function<std::vector<std::string>()> tags;
    std::function<std::string()> family;
    std::function<std::string()> source;
};

/// Whether a row passes: no excluded term matches, and for each kind with
/// included terms one of them matches (a source term is a path prefix).
[[nodiscard]] bool filter_passes(const HostFilter& f, const FilterRow& row);

/// The `family:` key of an evidence family name (as rows report it).
[[nodiscard]] std::string family_key(std::string_view family_name);

struct SessionOptions {
    Limits limits{};
    /// Granted SAVE destination; none: SAVE is refused at plan.
    std::optional<std::filesystem::path> save_root;
    /// B_abs of the EVO-02 overlay budget for APPLY.
    uint64_t apply_budget = 64;
    /// Evaluation time, ISO-8601 UTC; default: the clock.
    std::function<std::string()> clock;
    /// Operation ids are `<prefix>.<n>`; default: a digest of the arena
    /// identity and the session's start.
    std::string operation_prefix;
    /// Stop token and per-statement deadline (ARC-03).
    std::stop_token stop{};
    uint64_t deadline_ms = 0;
    /// Host-bound restriction maps for CONSISTENCY mode=coordinates
    /// maps=NAME (STR-03): stalk coordinates compared at each endpoint and
    /// their weights.
    std::map<std::string, systems::RestrictionSpec, std::less<>> restriction_maps;
    /// Host-bound search filters for SEARCH filter=NAME.
    std::map<std::string, HostFilter, std::less<>> filters;
    /// Exposure log (spec Part 18, "Feedback with an exposure record"): the
    /// arena whose `<arena>.exposures.jsonl` records what each PACKET showed.
    /// None: nothing is recorded and a packet's exposure is null.
    std::optional<std::filesystem::path> exposure_log;
    /// Branch statements allowed (FORK, APPLY, EXCLUDE, UNDO, REDO,
    /// RESTORE); false: they are CAPABILITY errors at plan.
    bool experiments = true;
};

/// Set the limit `name` (max_rows, max_results, max_statement_bytes,
/// max_tokens, max_ast_depth, max_statements, homology_max_edges,
/// homology_max_triangles; 0 means none) in `limits`. Returns why it
/// cannot: an unknown name or a value out of range.
[[nodiscard]] std::optional<std::string> apply_named_limit(Limits& limits, std::string_view name, uint64_t value);

/// One executed (or refused) statement.
struct Outcome {
    std::string status;          ///< OK, DEGRADED, PARTIAL or ERROR
    std::string kind;            ///< The result variant
    std::string code;            ///< ERROR: the error code
    int exit_code = 0;           ///< UX-01 (PARTIAL: 5; see exit_code_for)
    std::string json;            ///< The envelope, one line
    std::string text;            ///< A human rendering
    std::string operation_id;
    std::size_t statement = 0;   ///< Index in the submission
    std::optional<Diagnostic> diagnostic;  ///< Check-stage errors, with line and column
};

struct RunReport {
    std::vector<Outcome> outcomes;  ///< In order; the last is the error, if any
    bool complete = true;           ///< Every statement ran and none failed
    std::size_t statements = 0;     ///< In the submission
};

/// One operation of the inspected branch (its edit scope).
struct InspectStep {
    std::string op_id;
    std::string kind;      ///< "apply" or "exclude"
    std::string summary;   ///< One line, e.g. "EXCLUDE PASSAGE 3 (mask): 1 row, 4 relations hidden"
    bool touches = false;  ///< It changed a relation of the passage or masked it
};

/// A relation of the passage that differs from the baseline.
struct InspectWitness {
    std::string change;     ///< "added" (an applied prediction), "hidden" or "masked_neighbour"
    uint32_t other_row = 0;
    std::string other_id;   ///< passage key
    std::string relation;   ///< relation name (inferred, original, ...)
    std::string op_id;      ///< The operation behind it
    std::string proposal;   ///< added: the proposal id
    double score = 0.0;     ///< added: the proposal score
    std::vector<std::string> roots;  ///< added: the roots behind it
};

/// A shortest route from the pinned passage, on one side.
struct InspectRoute {
    std::string status;     ///< "found", "identical" or "no_path"
    std::vector<uint32_t> rows;
    std::vector<std::string> ids;
    double cost = 0.0;
    uint32_t inferred_steps = 0;
};

/// What an inspector shows for one passage on the active branch (spec
/// Part 17, S2 deliverable 18): the branch's edit scope, the passage's
/// changed relations as witnesses, its exclusion, and — with a pinned
/// passage — the route rationale on the baseline and on the branch.
/// Every client renders it through render_inspection, so the terminal and
/// the viewer show the same lines.
struct Inspection {
    bool ok = false;
    std::string code;       ///< Error code when !ok (UNKNOWN_NODE, ...)
    std::string message;
    std::string branch, head;
    uint32_t row = 0;
    std::string passage_id;
    std::string excerpt;    ///< At most 80 bytes of the passage text
    bool masked = false;
    std::string masked_by;  ///< op id
    std::vector<InspectStep> scope;
    std::vector<InspectWitness> witnesses;
    std::optional<uint32_t> pinned_row;
    std::string pinned_id;
    std::optional<InspectRoute> before, after;
    bool rationale_changed = false;
};

/// The plain-text lines of an inspection, one fact per line, for every
/// client (and for screen readers).
[[nodiscard]] std::vector<std::string> render_inspection(const Inspection& in);
/// The inspection as one JSON object (aprn.inspect/1).
[[nodiscard]] std::string inspection_json(const Inspection& in);

/// A client line's reply: whether it succeeded and the text to show.
struct ClientReply {
    bool ok = false;
    std::string text;
};

/// The dialect 2 lines every interactive client shares (the terminal
/// shell, the dashboard's command line and the viewer over IPC), so they
/// show the same facts for the same request:
///
///   :inspect ROW [pin ROW]   render_inspection of one passage
///   :cql2 STATEMENTS         run a dialect 2 submission (script mode)
///
/// Returns nothing for any other line (it stays dialect 1).
[[nodiscard]] std::optional<ClientReply> client_command(class Session& session, std::string_view line);

/// Process exit code for an error code (spec UX-01): 2 syntax or input,
/// 3 file, 4 capability, 5 limit, 6 stale or conflicting state, 7
/// numerical, 130 interrupted.
[[nodiscard]] int exit_code_for(std::string_view code) noexcept;

class Session {
public:
    explicit Session(ArenaSession& session, SessionOptions options = {});
    ~Session();
    Session(const Session&) = delete;
    Session& operator=(const Session&) = delete;

    /// Check the whole submission, then run it statement by statement.
    RunReport run(std::string_view text, bool script_mode);
    /// The same with a stop token for this run only, used in place of
    /// SessionOptions::stop (so a cancelled run leaves later runs free).
    RunReport run(std::string_view text, bool script_mode, std::stop_token stop);

    /// What the checker needs to know about this session: the active
    /// branch, the branches, the live named results and the destination.
    [[nodiscard]] Environment environment() const;

    [[nodiscard]] const systems::Experiment& experiment() const;

    /// The limits later submissions are checked and run under.
    [[nodiscard]] const Limits& limits() const;
    void set_limits(const Limits& limits);
    /// The per-statement deadline in milliseconds (0: none).
    void set_deadline_ms(uint64_t ms);
    /// Bind (or replace) a restriction map for later submissions. A map is
    /// checked against the stalks when a statement uses it.
    void bind_restriction_map(std::string name, systems::RestrictionSpec spec);

    /// The envelope of a named result (empty when there is none).
    [[nodiscard]] std::string result_json(std::string_view name) const;

    /// Inspect one passage (a row number or a quoted-style key, given
    /// without quotes) on the active branch; with `pinned`, also the
    /// shortest route from it on the baseline and on the branch.
    [[nodiscard]] Inspection inspect(std::string_view passage, std::string_view pinned = {});

    struct Impl;

private:
    std::unique_ptr<Impl> impl_;
};

}  // namespace apeiron::query::cql2
