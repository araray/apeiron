// include/apeiron/query/Parser.hpp
// ============================================================================
// Apeiron — CQL Recursive-Descent Parser
// ============================================================================
//
// Parses a token stream into a typed AST Statement.
//
// Grammar (informal EBNF):
//
//   statement     → select_stmt | predict_stmt | pathfind_stmt
//                 | nearest_stmt | mapper_stmt | search_stmt
//                 | homology_stmt | consistency_stmt
//                 | community_stmt | stats_stmt | help_stmt
//                 | describe_stmt | match_stmt | export_stmt
//                 | snapshot_export_stmt | load_stmt | link_stmt
//                 | unlink_stmt | delete_stmt | insert_stmt
//                 | update_stmt | subgraph_stmt | layout_stmt
//
//   select_stmt   → SELECT select_list FROM source
//                   [WHERE condition] [GROUP BY field]
//                   [LIMIT integer [OFFSET integer]]
//   select_list   → "*" | target_word | item ("," item)*
//   item          → aggregate | field
//   aggregate     → ("COUNT"|"AVG"|"SUM"|"MIN"|"MAX")
//                   "(" ("*" | field) ")"
//   target_word    → "nodes" | "edges" | "clusters"
//   predict_stmt  → PREDICT [named_args...]
//   pathfind_stmt → PATHFIND INTEGER TO INTEGER [named_args...]
//   nearest_stmt  → NEAREST INTEGER [named_args...]
//   mapper_stmt   → MAPPER [named_args...]
//   search_stmt   → SEARCH STRING [named_args...] [FILTER IN community "[" INTEGER "]"]
//   homology_stmt → HOMOLOGY [named_args...]
//   consistency_stmt → CONSISTENCY [named_args...]
//   community_stmt → COMMUNITY [named_args...]
//   stats_stmt    → STATS
//   help_stmt     → HELP
//   describe_stmt → DESCRIBE
//   match_stmt    → MATCH "(" IDENTIFIER ")" edge "(" IDENTIFIER ")"
//                   [WHERE condition] [LIMIT INTEGER]
//   edge          → ("->"|"-") "[" IDENTIFIER [":" IDENTIFIER] "]" ("->"|"-")
//   export_stmt   → EXPORT select_stmt INTO STRING [FORMAT ("csv"|"json")]
//   snapshot_export_stmt → EXPORT "SNAPSHOT" [INTO STRING]
//                   {snapshot_arg}
//   snapshot_arg  → "format" EQ ("msgpack"|"json")
//                 | "layout" EQ bool | "persistence" EQ bool
//                 | "mapper" EQ bool
//   load_stmt     → LOAD STRING [AS IDENTIFIER] [MAPPING STRING] [DIM INTEGER]
//   link_stmt     → LINK INTEGER INTEGER [WEIGHT (FLOAT|INTEGER)] [TYPE IDENTIFIER]
//   unlink_stmt   → UNLINK INTEGER INTEGER
//   delete_stmt   → DELETE INTEGER
//   insert_stmt   → INSERT "NODE" STRING [VECTOR "[" (FLOAT|INTEGER) ("," ...)* "]"]
//                   [IDENTIFIER("METADATA") STRING]
//   update_stmt   → UPDATE INTEGER "SET" ("METADATA"|"TAG"|"NOTE") STRING
//   subgraph_stmt → SUBGRAPH INTEGER ["depth" EQ INTEGER]
//   layout_stmt   → LAYOUT {layout_arg}
//   layout_arg    → "algorithm" EQ ("fr"|"bh")
//                 | "iterations" EQ INTEGER | "theta" EQ (FLOAT|INTEGER)
//
//   source        → GRAPH | NODES | EDGES | CLUSTERS
//
//   condition     → or_expr
//   or_expr       → and_expr (OR and_expr)*
//   and_expr      → unary_cond (AND unary_cond)*
//   unary_cond    → NOT? primary_cond
//   primary_cond  → comparison | func_pred | LPAREN condition RPAREN
//   comparison    → field comp_op value
//   field         → IDENTIFIER (DOT IDENTIFIER)*
//                 | "metadata" LBRACKET STRING RBRACKET
//                 | "metadata" DOT IDENTIFIER
//   func_pred     → IDENTIFIER LPAREN [value (COMMA value)*] RPAREN
//   comp_op       → EQ | NEQ | LT | GT | LTE | GTE | CONTAINS
//   value         → INTEGER | FLOAT | STRING | IDENTIFIER
//
//   named_args    → ((IDENTIFIER | keyword) EQ value)*
//
// Error handling:
//   Returns a ParseResult variant: either a Statement or an error string.
//   Errors include the character offset of the offending token.
//
// Thread safety: NOT thread-safe. Each parse() call is independent.
//
// ============================================================================

#pragma once

#include "apeiron/query/AST.hpp"
#include "apeiron/query/Token.hpp"

#include <cstdint>
#include <expected>
#include <initializer_list>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace apeiron::query {

// ---- Parse error -----------------------------------------------------------

/// A parse error with location and message.
/// Default deepest parenthesized WHERE nesting the parser follows (spec
/// v1.1 CQL-02: AST depth is limited; `query.max_ast_depth`). The
/// recursion stops with a limit error instead of exhausting the stack.
inline constexpr uint32_t kMaxConditionDepth = 64;

/// Ceiling on any configured depth: a larger or zero setting means this
/// (the recursion must stay bounded whatever the configuration). Each level
/// costs about 1.9 KB of stack in a release build, so 128 levels fit a
/// 256 KB thread stack; 1024 overflowed a 1 MB one. Dialect 2 has the same
/// ceiling (cql2::kMaxAstDepthCeiling).
inline constexpr uint32_t kMaxConditionDepthCeiling = 128;

struct ParseError {
    std::string message;
    uint32_t    offset = 0;   ///< Byte offset in the input where the error starts
    uint32_t    end = 0;      ///< One past the offending bytes (== offset at the end)
    std::string expected{};   ///< What would have been accepted there, if known
    std::string hint{};       ///< A corrective suggestion, if one is known
    bool        limit = false;  ///< A size or depth limit, not a grammar error

    /// Format as "error at offset N: message".
    [[nodiscard]] std::string format() const;
};

// ---- Parse result ----------------------------------------------------------

/// Result of parsing: either a Statement or an error.
using ParseResult = std::expected<Statement, ParseError>;

// ---- Parser API ------------------------------------------------------------

/// Parse a CQL query string into an AST Statement.
///
/// @param input  The CQL query text.
/// @returns      A Statement on success, or ParseError on failure.
[[nodiscard]] ParseResult parse(std::string_view input);

/// Parse from a pre-tokenized token stream.
///
/// @param tokens  Token vector (must end with TokenType::End).
/// @returns       A Statement on success, or ParseError on failure.
/// @param max_depth  Deepest parenthesized condition nesting (0 or above
///                   kMaxConditionDepthCeiling means the ceiling).
[[nodiscard]] ParseResult parse_tokens(const std::vector<Token>& tokens,
                                       uint32_t max_depth = kMaxConditionDepth);

// ---- Parser class (for fine-grained control) --------------------------------

/// Recursive-descent parser for CQL.
///
/// Typically, use the free function parse() instead of constructing
/// this directly.
class Parser {
public:
    /// Construct from a token stream; see parse_tokens() for max_depth.
    explicit Parser(std::vector<Token> tokens, uint32_t max_depth = kMaxConditionDepth);

    /// Parse the complete statement.
    [[nodiscard]] ParseResult parse_statement();

    /// Current token (the at_end() companion for callers checking
    /// leftover input).
    [[nodiscard]] const Token& current() const;

    /// Is the parser at the end of the token stream?
    [[nodiscard]] bool at_end() const;

private:
    std::vector<Token> tokens_;
    std::size_t        pos_ = 0;
    uint32_t           condition_depth_ = 0;  ///< Open parentheses in a WHERE
    uint32_t           max_depth_ = kMaxConditionDepth;

    // -- Token stream access -------------------------------------------------

    /// Peek ahead by `offset` tokens.
    [[nodiscard]] const Token& peek(std::size_t offset = 0) const;

    /// Advance to the next token and return the previous one.
    Token advance();

    /// Consume a token of the expected type, or return error.
    [[nodiscard]] std::expected<Token, ParseError> expect(TokenType type);

    /// Check if current token matches the given type.
    [[nodiscard]] bool check(TokenType type) const;

    /// Consume if current matches, return true; otherwise false.
    bool match(TokenType type);

    /// Create a parse error at the current position.
    [[nodiscard]] ParseError error(const std::string& msg) const;

    /// The integer token `tok` in [lo, hi]. Below lo: `below` (each site's
    /// own message); above hi: "<what> must be at most <hi>"; past int64:
    /// "<what> is out of range". std::stoll threw std::out_of_range out of
    /// the parser for such literals, and narrowing casts wrapped the rest.
    [[nodiscard]] std::expected<int64_t, ParseError> integer_in(const Token& tok, int64_t lo, int64_t hi,
                                                                const std::string& what,
                                                                const std::string& below) const;
    /// The number token `tok` as a finite double (an underflow reads as
    /// the nearest representable value), or "<what> is out of range".
    [[nodiscard]] std::expected<double, ParseError> finite_number(const Token& tok,
                                                                  const std::string& what) const;

    // -- Statement parsers ---------------------------------------------------

    [[nodiscard]] ParseResult parse_select();
    [[nodiscard]] ParseResult parse_predict();
    [[nodiscard]] ParseResult parse_pathfind();
    [[nodiscard]] ParseResult parse_nearest();
    [[nodiscard]] ParseResult parse_mapper();
    [[nodiscard]] ParseResult parse_search();
    [[nodiscard]] ParseResult parse_homology();
    [[nodiscard]] ParseResult parse_consistency();
    [[nodiscard]] ParseResult parse_community();
    [[nodiscard]] ParseResult parse_explain();
    [[nodiscard]] ParseResult parse_match();
    [[nodiscard]] ParseResult parse_export();
    [[nodiscard]] ParseResult parse_snapshot_export();
    [[nodiscard]] ParseResult parse_load();
    [[nodiscard]] ParseResult parse_link();
    [[nodiscard]] ParseResult parse_unlink();
    [[nodiscard]] ParseResult parse_delete();
    [[nodiscard]] ParseResult parse_insert();
    [[nodiscard]] ParseResult parse_update();
    [[nodiscard]] ParseResult parse_subgraph();
    [[nodiscard]] ParseResult parse_layout();

    /// A bound-variable name: a plain identifier or a keyword lexeme
    /// (keywords stay usable as variable/field names).
    [[nodiscard]] std::expected<Token, ParseError> expect_var_name();

    /// A non-negative integer node/entity id.
    [[nodiscard]] std::expected<uint32_t, ParseError> parse_node_id();
    /// A DML target: a node ordinal, or a protected `E@I` reference
    /// (entity id E at incarnation I, which is stored in `inc`).
    [[nodiscard]] std::expected<uint32_t, ParseError> parse_dml_ref(
        std::optional<uint32_t>& inc);

    /// Decode an already-parsed named-argument value as a boolean:
    /// true/false (case-insensitive) or 1/0.
    [[nodiscard]] std::expected<bool, ParseError> value_as_bool(const Value& v) const;

    // -- Source --------------------------------------------------------------

    [[nodiscard]] std::expected<SelectSource, ParseError> parse_source();

    // -- Condition (WHERE clause) parsers ------------------------------------

    [[nodiscard]] std::expected<ConditionPtr, ParseError> parse_condition();
    [[nodiscard]] std::expected<ConditionPtr, ParseError> parse_or_expr();
    [[nodiscard]] std::expected<ConditionPtr, ParseError> parse_and_expr();
    [[nodiscard]] std::expected<ConditionPtr, ParseError> parse_unary_cond();
    [[nodiscard]] std::expected<ConditionPtr, ParseError> parse_primary_cond();

    // -- Value and argument parsers ------------------------------------------

    [[nodiscard]] std::expected<Value, ParseError> parse_value();
    [[nodiscard]] std::expected<std::vector<NamedArg>, ParseError> parse_named_args();

    /// Accepted value shape of one named argument.
    enum class ArgKind : uint8_t {
        Integer,  ///< int64 literal
        Number,   ///< int64 or float literal
        Text,     ///< string literal or identifier
    };

    /// One accepted named argument (name and optional alias, both
    /// case-insensitive; the alias is rewritten to the name).
    struct ArgSpec {
        std::string_view name;
        ArgKind          kind;
        std::string_view alias = {};
    };

    /// Spec v1.1 T17 / CQL-03: reject unknown option names, repeated
    /// options and values of the wrong shape, naming the statement and the
    /// accepted set. Normalizes every accepted name to its canonical
    /// lower-case spelling so the executor's lookups match. Value RANGES
    /// stay with the executor, which knows the context's defaults.
    [[nodiscard]] std::optional<ParseError> check_args(
        std::string_view statement, std::vector<NamedArg>& args,
        std::initializer_list<ArgSpec> specs) const;
};

} // namespace apeiron::query
