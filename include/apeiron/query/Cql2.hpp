// include/apeiron/query/Cql2.hpp
// ============================================================================
// Apeiron — CQL dialect 2: syntax, the statement registry and validation
// ============================================================================
//
// Spec Part 15. Dialect 2 is a deliberately smaller investigation surface
// beside the complete v1 language (query/Parser.hpp), never a fallback for
// it. This header is its front end:
//
//   lex      ASCII keywords recognized contextually, double-quoted JSON
//            strings decoded as valid UTF-8, numbers per the grammar, byte
//            spans [begin,end) on every token.
//   parse    `submission` (one statement) or `script` (statements separated
//            by semicolons), exactly as contracts/cql2.ebnf; nothing may be
//            left unconsumed.
//   validate a closed, typed option set per statement from one registry
//            (the same registry feeds HELP and the JSON schema): duplicates
//            after ASCII case folding, unknown names, types, ranges before
//            any unsigned narrowing, options that do not apply in the chosen
//            mode, SELECT fields and functions per table.
//   plan     the script against an environment (live branches and named
//            results, the granted save root): undefined and reused names,
//            result types, writes to the immutable baseline, capabilities
//            this engine does not implement, output destinations.
//
// Every failure is a Diagnostic with a stable code, the stage, the byte
// range, a 1-based line and column (columns count code points), what was
// expected and a corrective hint. Byte offsets are authoritative.
//
// Nothing here executes; Cql2Session (wave 79) runs a checked script.
// ============================================================================

#pragma once

#include <cstdint>
#include <filesystem>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <string_view>
#include <vector>

namespace apeiron::query::cql2 {

inline constexpr int kDialect = 2;

/// A byte range [begin, end) in the submitted text.
struct Span {
    uint32_t begin = 0;
    uint32_t end   = 0;
    bool operator==(const Span&) const = default;
};

/// One failure, at one stage (spec CQL-02).
struct Diagnostic {
    std::string code;      ///< SYNTAX, ENCODING, DUPLICATE_OPTION, UNKNOWN_OPTION, TYPE,
                           ///< RANGE, WRONG_MODE, UNKNOWN_FIELD, UNKNOWN_FUNCTION,
                           ///< UNDEFINED_NAME, NAME_IN_USE, RESERVED_NAME, IMMUTABLE_BASELINE,
                           ///< UNSUPPORTED, CAPABILITY, LIMIT, REQUIRED, AMBIGUOUS,
                           ///< DESTINATION_EXISTS, NOT_FOUND (a RESTORE file)
    std::string stage;     ///< lex, parse, validate, plan
    std::string message;
    std::optional<Span> span;
    uint32_t line   = 0;   ///< 1-based; 0 when there is no span
    uint32_t column = 0;   ///< 1-based, in code points
    std::string expected;  ///< Token or domain expected, when known
    std::string hint;      ///< How to correct it, when known
    std::size_t statement = 0;  ///< 0-based index of the statement in a script
};

/// Fill line and column of `d` from its span over `text`.
void locate(Diagnostic& d, std::string_view text);

// ---- Syntax ---------------------------------------------------------------------

struct Value {
    enum class Kind : uint8_t { Number, String, Name, True, False, Null };
    Kind kind = Kind::Null;
    std::string text;   ///< Number: the lexeme; String: decoded; Name: as written
    Span span;
    bool operator==(const Value& o) const { return kind == o.kind && text == o.text; }
};

struct Option {
    std::string name;   ///< ASCII-folded to lower case
    Value value;
    Span name_span;
    Span span;          ///< name through value
    bool operator==(const Option& o) const { return name == o.name && value == o.value; }
};

/// A node: a row of the pinned node table, or a quoted durable passage ID.
struct NodeRef {
    bool quoted = false;
    std::string text;   ///< The row's digits, or the decoded string
    Span span;
    bool operator==(const NodeRef& o) const { return quoted == o.quoted && text == o.text; }
};

struct Expr {
    enum class Kind : uint8_t { Or, And, Not, Compare, Call };
    Kind kind = Kind::Compare;
    std::vector<std::shared_ptr<const Expr>> children;  ///< Or/And: 2+, Not: 1
    std::string name;   ///< Compare: field; Call: function (as written)
    std::string op;     ///< Compare: = != <> < <= > >=
    std::vector<Value> args;  ///< Compare: one value; Call: its arguments
    Span span;
    Span name_span;
};
bool same_expr(const Expr& a, const Expr& b);

enum class Op : uint8_t {
    Search, Nearest, Explore, Pathfind, Predict, Homology, Community, Mapper,
    Consistency, Stats, Help, Select, Packet, Rerank, Link
};
const char* op_name(Op op) noexcept;

struct Operation {
    Op op = Op::Stats;
    Span span;
    std::string text;                 ///< SEARCH/EXPLORE text, the PACKET question
    Span text_span;
    std::optional<NodeRef> from, to;  ///< NEAREST: from; PATHFIND: from TO to
    std::vector<Option> options;
    std::string topic;                ///< HELP [name]
    Span topic_span;
    std::string table;                ///< SELECT: folded to lower case
    Span table_span;
    std::shared_ptr<const Expr> where;
    std::optional<uint64_t> limit;
    Span limit_span;
};

enum class Kind : uint8_t {
    Query, Explain, Fork, Use, Discard, Apply, Exclude, Compare, Save, Restore, Undo, Redo, Substitute
};
const char* kind_name(Kind k) noexcept;

struct Statement {
    Kind kind = Kind::Query;
    Span span;
    std::optional<Operation> operation;  ///< Query and Explain
    std::string alias;                   ///< Query/Explain: AS name
    Span alias_span;
    std::string name, other;             ///< FORK name FROM other; COMPARE name WITH other;
                                         ///< USE/DISCARD/APPLY/SAVE name
    Span name_span, other_span;
    std::string target_kind;             ///< EXCLUDE: edge, passage or family (folded)
    Span target_kind_span;
    std::string text;                    ///< EXCLUDE target; SAVE destination
    Span text_span;
    std::vector<Option> options;         ///< APPLY, EXCLUDE, COMPARE; SUBSTITUTE: the one replaced option
};

struct Script {
    std::vector<Statement> statements;
    bool script_mode = false;
};

/// Deepest expression nesting any configuration allows (spec CQL-02: AST
/// depth is limited). The parser recurses per level, about 0.9 KB of stack
/// each in a release build: 128 levels fit a small thread stack, where an
/// unbounded setting would let a long run of parentheses overflow it.
inline constexpr uint32_t kMaxAstDepthCeiling = 128;

struct Limits {
    uint32_t max_statement_bytes = 65536;  ///< Per statement
    uint32_t max_tokens          = 100000; ///< Per submission
    uint32_t max_ast_depth       = 64;     ///< Expression nesting; 0 or above the ceiling: the ceiling
    uint32_t max_statements      = 10000;  ///< Per script
    uint64_t max_rows            = 10000;  ///< Largest SELECT LIMIT; most rows a result lists
    uint64_t max_results         = 1000;   ///< Named results a session retains
    uint32_t homology_max_edges     = 500000;  ///< HOMOLOGY: most filtration edges
    uint32_t homology_max_triangles = 200000;  ///< HOMOLOGY: most triangles counted for dimension 1
};

struct ParseResult {
    Script script;
    std::optional<Diagnostic> error;
};

/// Lex and parse. `script_mode` accepts `statement {; statement} [;]`;
/// otherwise exactly one statement and no semicolon outside strings.
[[nodiscard]] ParseResult parse(std::string_view text, bool script_mode, const Limits& limits = {});

/// Canonical text: keywords upper case, option names folded, strings
/// re-encoded as JSON, numbers as written. parse(normalize(s)) == s.
[[nodiscard]] std::string normalize(const Statement& s);
[[nodiscard]] std::string normalize(const Script& s);

/// EXP-02: where each chunk of an explanation's result begins when it is
/// cut into chunks of at most `budget` bytes, never inside a UTF-8
/// sequence (a chunk is at least one whole character). Empty text: {0}.
[[nodiscard]] std::vector<std::size_t> explain_chunk_starts(std::string_view text, uint64_t budget);

// ---- Registry --------------------------------------------------------------------

enum class OptType : uint8_t {
    UInt,       ///< Unsigned integer within [min, max]
    Number,     ///< Finite number within [min, max] (exclusive bounds as flagged)
    Bool,
    Enum,       ///< One of `values` (a name or a string)
    Text,       ///< Any string or name
    Node,       ///< A row or a quoted passage ID
    ResultRef,  ///< A named result of `result_kind`
    List        ///< A string of comma-separated `values`
};
const char* opt_type_name(OptType t) noexcept;

struct EnumValue {
    std::string name;
    bool supported = true;   ///< Implemented by this engine
    std::string note;        ///< Why not, or what it means
};

struct OptionSpec {
    std::string name;
    OptType type = OptType::UInt;
    std::vector<EnumValue> values;     ///< Enum and List
    double min = 0, max = 0;           ///< UInt and Number bounds (inclusive unless flagged)
    bool min_exclusive = false, max_exclusive = false;
    std::string default_value;         ///< Empty: optional with no default
    std::string result_kind;           ///< ResultRef
    /// Applies only when option `when_option` takes one of `when_values`.
    std::string when_option;
    std::vector<std::string> when_values;
    bool supported = true;             ///< False: accepted by the grammar, refused at plan
    std::string note;                  ///< Why not supported
    std::string doc;
};

struct StatementSpec {
    std::string keyword;     ///< SEARCH, APPLY, ...
    std::string syntax;      ///< e.g. `PATHFIND node TO node options`
    std::string result_kind; ///< hits, path, proposals, ... or "branch"
    std::string effect;      ///< read, compute, branch, session, file
    bool supported = true;
    std::string note;
    std::vector<OptionSpec> options;
    std::string doc;
};

/// Every statement of dialect 2, in grammar order.
[[nodiscard]] const std::vector<StatementSpec>& registry();
[[nodiscard]] const StatementSpec* find_spec(std::string_view keyword);

/// Fields of a SELECT table: name and type (uint, number, string, bool,
/// key: a prefixed digest).
struct FieldSpec {
    std::string name;
    std::string type;
    bool nullable = false;
};
[[nodiscard]] const std::vector<FieldSpec>* table_fields(std::string_view table);

/// The registry as JSON (statements, options, defaults, domains, tables,
/// functions): what HELP, completion and schema generation read.
[[nodiscard]] std::string registry_json();
/// One entry of the registry: a statement (by keyword, any case) or a
/// table (by name). Empty when there is none.
[[nodiscard]] std::string registry_json(std::string_view topic);

// ---- Validation and planning ----------------------------------------------------

/// A typed option value after validation, defaults included.
struct Resolved {
    OptType type = OptType::UInt;
    uint64_t uint = 0;
    double number = 0;
    bool boolean = false;
    std::string text;           ///< Enum, Text, ResultRef, Node (digits or passage ID)
    bool node_quoted = false;
    std::vector<std::string> list;
    bool explicit_value = false;
    Span span;
};

/// A statement whose options are typed and complete.
struct Checked {
    Statement statement;
    std::map<std::string, Resolved> options;  ///< Every applicable option, defaults filled
    /// EXPLAIN's own options (budget, after), apart from the operation's.
    std::map<std::string, Resolved> explain_options;
    std::string result_kind;                  ///< What it yields (EXPLAIN: "explain")
    std::string effect;
};

/// What the plan stage checks a script against.
struct Environment {
    std::string active = "base";
    std::set<std::string> branches = {"base"};
    std::map<std::string, std::string> results;  ///< Live named results → kind
    std::optional<std::filesystem::path> save_root;  ///< Granted destination; none: SAVE refused
    bool experiments = true;  ///< Branch statements allowed; false: inspect only (CAPABILITY)
};

/// Statements that create or edit a branch: refused when the environment
/// does not allow experiments (the C ABI's inspect mode).
[[nodiscard]] bool needs_experiments(std::string_view keyword) noexcept;

struct CheckResult {
    std::vector<Checked> statements;
    std::optional<Diagnostic> error;
    std::set<std::string> effects;  ///< Union of the statements' effects
};

/// Parse, validate and plan a submission or script against `env`. Stops at
/// the first error, which carries its statement index.
[[nodiscard]] CheckResult check(std::string_view text, bool script_mode, const Environment& env,
                                const Limits& limits = {});

/// Validate one parsed statement (no environment).
[[nodiscard]] std::optional<Diagnostic> validate(const Statement& s, Checked& out);

/// Resolve a SAVE destination ("path" or "file://path") under `root`.
/// Errors: CAPABILITY when no root or the path escapes it.
[[nodiscard]] std::optional<std::filesystem::path> save_destination(
    std::string_view uri, const std::filesystem::path& root, std::string& why);

/// Diagnostic as a JSON object (code, stage, message, begin, end, line,
/// column, expected, hint, statement).
[[nodiscard]] std::string diagnostic_json(const Diagnostic& d);

}  // namespace apeiron::query::cql2
