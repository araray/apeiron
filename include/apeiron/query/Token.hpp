// include/apeiron/query/Token.hpp
// ============================================================================
// Apeiron — CQL Token Types
// ============================================================================
//
// Token definitions for the Categorical Query Language (CQL).
//
// CQL supports SQL-like syntax with topological predicates:
//   SELECT * FROM nodes WHERE degree > 5 AND connected_to(42)
//   PREDICT threshold=0.5
//   PATHFIND 0 TO 29
//   NEAREST 42 k=10
//   STATS
//
// ============================================================================

#pragma once

#include <cstdint>
#include <string>
#include <string_view>

namespace apeiron::query {

// ---- Token type enumeration ------------------------------------------------

/// All recognized CQL token types.
enum class TokenType : uint8_t {
    // --- Literals ---
    Integer,        ///< Integer literal: 42, 0, 100
    Float,          ///< Floating-point literal: 0.5, 3.14
    String,         ///< Quoted string: "hello", 'world'
    Identifier,     ///< Unquoted name: degree, cluster_id, my_field

    // --- Keywords (case-insensitive) ---
    Select,         ///< SELECT
    From,           ///< FROM
    Where,          ///< WHERE
    And,            ///< AND
    Or,             ///< OR
    Not,            ///< NOT

    // --- Command keywords ---
    Predict,        ///< PREDICT  (run CH link prediction)
    Pathfind,       ///< PATHFIND (run Physarum solver)
    To,             ///< TO       (pathfind target separator)
    Nearest,        ///< NEAREST  (vector kNN search)
    Stats,          ///< STATS    (show graph statistics)
    Help,           ///< HELP     (show help text)
    Mapper,         ///< MAPPER   (run TDA mapper)
    Search,         ///< SEARCH   (vector search by text query)
    Homology,       ///< HOMOLOGY (compute persistent homology barcodes)
    Consistency,    ///< CONSISTENCY (sheaf consistency check)
    Describe,       ///< DESCRIBE (schema introspection)

    // --- Source/target keywords ---
    Nodes,          ///< NODES    (select target / from source)
    Edges,          ///< EDGES    (select target)
    Clusters,       ///< CLUSTERS (select target / from source)
    Graph,          ///< GRAPH    (from source)

    // --- Aggregation / paging keywords ---
    Count,          ///< COUNT    (aggregate function)
    Avg,            ///< AVG      (aggregate function)
    Sum,            ///< SUM      (aggregate function)
    Min,            ///< MIN      (aggregate function)
    Max,            ///< MAX      (aggregate function)
    Group,          ///< GROUP    (GROUP BY clause)
    By,             ///< BY       (GROUP BY clause)
    Limit,          ///< LIMIT    (row paging)
    Offset,         ///< OFFSET   (row paging)
    Contains,       ///< CONTAINS (substring operator)
    Filter,         ///< FILTER   (SEARCH post-filter clause)
    In,             ///< IN       (SEARCH FILTER IN community[M])

    // --- Operators ---
    Star,           ///< *
    Comma,          ///< ,
    Lparen,         ///< (
    Rparen,         ///< )
    Eq,             ///< =
    Neq,            ///< != or <>
    Lt,             ///< <
    Gt,             ///< >
    Lte,            ///< <=
    Gte,            ///< >=
    Dot,            ///< .
    Lbracket,       ///< [
    Rbracket,       ///< ]

    // --- Special ---
    End,            ///< End of input
    Error,          ///< Lexer error (invalid character/sequence)
};

// ---- Token structure -------------------------------------------------------

/// A single lexed token with position information.
struct Token {
    TokenType   type   = TokenType::End;
    std::string lexeme;             ///< The raw text of this token
    uint32_t    offset = 0;         ///< Character offset in the input string

    /// Convenience: is this token one of the given types?
    [[nodiscard]] bool is(TokenType t) const noexcept { return type == t; }

    /// Check if this is a keyword token.
    [[nodiscard]] bool is_keyword() const noexcept {
        return type >= TokenType::Select && type <= TokenType::In;
    }

    /// Check if this is a comparison operator.
    [[nodiscard]] bool is_comparison() const noexcept {
        return type >= TokenType::Eq && type <= TokenType::Gte;
    }

    /// Check if this is a literal.
    [[nodiscard]] bool is_literal() const noexcept {
        return type >= TokenType::Integer && type <= TokenType::String;
    }
};

/// Human-readable name for a token type (for error messages).
[[nodiscard]] std::string_view token_type_name(TokenType type) noexcept;

} // namespace apeiron::query
