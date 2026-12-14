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

    // --- Match / export / load / DML keywords ---
    Match,          ///< MATCH    (pattern query)
    Export,         ///< EXPORT   (write a SELECT result to a file)
    Into,           ///< INTO     (export destination)
    Load,           ///< LOAD      (ingest a file into the open arena)
    As,             ///< AS        (load label)
    Mapping,        ///< MAPPING   (load column mapping file)
    Dim,            ///< DIM       (load embedding dimension)
    Link,           ///< LINK      (manual edge between two entities)
    Unlink,         ///< UNLINK    (remove every edge between two entities)
    Delete,         ///< DELETE    (destroy an entity)
    Insert,         ///< INSERT    (add one node)
    Update,         ///< UPDATE    (edit an entity's metadata, tags or notes)
    Set,            ///< SET       (update target)
    Tag,            ///< TAG       (update kind: replace the tag list)
    Note,           ///< NOTE      (update kind: append a note)
    Weight,         ///< WEIGHT    (link weight argument)
    Type,           ///< TYPE      (link edge type argument)
    Format,         ///< FORMAT    (export format argument)
    Node,           ///< NODE      (insert node marker)
    Vector,         ///< VECTOR    (insert explicit vector literal)

    // --- Viz keywords (Apeiron-Viz interchange surface) ---
    Snapshot,       ///< SNAPSHOT    (EXPORT SNAPSHOT target)
    Subgraph,       ///< SUBGRAPH    (k-hop neighborhood query)
    Layout,         ///< LAYOUT      (force layout computation)
    Depth,          ///< DEPTH       (SUBGRAPH hop radius argument)
    Algorithm,      ///< ALGORITHM   (LAYOUT algorithm argument)
    Iterations,     ///< ITERATIONS  (LAYOUT iteration count argument)
    Theta,          ///< THETA       (LAYOUT Barnes-Hut opening angle)
    Persistence,    ///< PERSISTENCE (EXPORT SNAPSHOT barcode flag)

    // --- Operators ---
    Star,           ///< *
    Comma,          ///< ,
    At,             ///< @ (protected reference E@I)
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
    Colon,          ///< :        (MATCH edge type annotation)
    Arrow,          ///< ->       (MATCH directed edge)
    Dash,           ///< -        (MATCH undirected edge marker)

    // --- Special ---
    End,            ///< End of input
    Error,          ///< Lexer error (invalid character/sequence)
};

// ---- Token structure -------------------------------------------------------

/// A single lexed token with position information.
struct Token {
    TokenType   type   = TokenType::End;
    std::string lexeme;             ///< The raw text of this token
    uint32_t    offset = 0;         ///< Byte offset of the first byte in the input
    uint32_t    end    = 0;         ///< Byte offset one past the last byte (set by tokenize)

    /// Convenience: is this token one of the given types?
    [[nodiscard]] bool is(TokenType t) const noexcept { return type == t; }

    /// Check if this is a keyword token.
    [[nodiscard]] bool is_keyword() const noexcept {
        return type >= TokenType::Select && type <= TokenType::Persistence;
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
