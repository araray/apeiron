// include/apeiron/query/AST.hpp
// ============================================================================
// Apeiron — CQL Abstract Syntax Tree
// ============================================================================
//
// Typed AST nodes for the Categorical Query Language. Uses std::variant
// for a closed, value-semantic node hierarchy that can be pattern-matched
// with std::visit.
//
// Statement types:
//   - SelectStmt:   SELECT target FROM source [WHERE condition]
//   - PredictStmt:  PREDICT [threshold=X] [max=N]
//   - PathfindStmt: PATHFIND src TO dst [iterations=N] [decay=F]
//   - NearestStmt:  NEAREST node_id [k=N]
//   - MapperStmt:   MAPPER [intervals=N] [overlap=F] [eps=F] [min_pts=N]
//                     [lens=degree|eccentricity|density|component]
//   - SearchStmt:   SEARCH "text" [k=N]
//   - HomologyStmt: HOMOLOGY [max_dim=N] [threshold=F] [sample=N]
//   - ConsistencyStmt: CONSISTENCY [threshold=F] [sample=N] [scope=global|local]
//   - CommunityStmt: COMMUNITY [iterations=N] [seed=N]
//   - StatsStmt:    STATS
//   - HelpStmt:     HELP
//
// Condition types (for WHERE clauses):
//   - Comparison:   field op value
//   - FunctionPred: function_name(args...)
//   - BoolOp:       condition AND/OR condition
//   - NotOp:        NOT condition
//
// ============================================================================

#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <variant>
#include <vector>

namespace apeiron::query {

// ---- Forward declarations for recursive types ------------------------------

struct Condition;
using ConditionPtr = std::unique_ptr<Condition>;

// ---- Value types -----------------------------------------------------------

/// A literal value in a CQL expression.
using Value = std::variant<int64_t, double, std::string>;

/// Named argument for function calls / command parameters.
struct NamedArg {
    std::string name;
    Value       value;
};

// ---- Comparison operators --------------------------------------------------

enum class CompOp : uint8_t {
    Eq,     ///< =
    Neq,    ///< != or <>
    Lt,     ///< <
    Gt,     ///< >
    Lte,    ///< <=
    Gte,    ///< >=
};

/// Human-readable name for a comparison operator.
[[nodiscard]] const char* comp_op_str(CompOp op) noexcept;

// ---- Condition nodes (WHERE clause) ----------------------------------------

/// Field comparison: field_name op literal_value.
struct Comparison {
    std::string field;   ///< e.g., "degree", "cluster_id", "weight"
    CompOp      op;
    Value       value;
};

/// Function predicate: function_name(arg1, arg2, ...).
/// e.g., connected_to(42), has_type("Hallucinated")
struct FunctionPred {
    std::string        name;
    std::vector<Value> args;
};

/// Boolean combination of conditions.
enum class BoolOpType : uint8_t { And, Or };

struct BoolOp {
    BoolOpType   op;
    ConditionPtr left;
    ConditionPtr right;
};

/// Logical negation.
struct NotOp {
    ConditionPtr operand;
};

/// A condition in a WHERE clause (variant of all condition types).
struct Condition {
    std::variant<Comparison, FunctionPred, BoolOp, NotOp> node;

    /// Deep clone (needed because unique_ptr is non-copyable).
    [[nodiscard]] ConditionPtr clone() const;
};

/// Helper: create a ConditionPtr from a condition variant value.
template<typename T>
[[nodiscard]] ConditionPtr make_condition(T&& value) {
    auto ptr = std::make_unique<Condition>();
    ptr->node = std::forward<T>(value);
    return ptr;
}

// ---- Select statement targets and sources ----------------------------------

enum class SelectTarget : uint8_t {
    All,        ///< * (all fields)
    Nodes,      ///< NODES
    Edges,      ///< EDGES
    Clusters,   ///< CLUSTERS
};

enum class SelectSource : uint8_t {
    Graph,      ///< FROM GRAPH (the full graph)
    Nodes,      ///< FROM NODES (iterate over nodes)
    Edges,      ///< FROM EDGES (iterate over edges)
    Clusters,   ///< FROM CLUSTERS (iterate over Mapper clusters)
};

// ---- Statement AST nodes ---------------------------------------------------

/// SELECT target FROM source [WHERE condition]
struct SelectStmt {
    SelectTarget target   = SelectTarget::All;
    SelectSource source   = SelectSource::Nodes;
    ConditionPtr where;   ///< nullptr if no WHERE clause
};

/// PREDICT [threshold=X] [max=N]
struct PredictStmt {
    std::vector<NamedArg> params;
};

/// PATHFIND src TO dst [iterations=N] [decay=F]
struct PathfindStmt {
    uint32_t source = 0;
    uint32_t target = 0;
    std::vector<NamedArg> params;
};

/// NEAREST node_id [k=N]
struct NearestStmt {
    uint32_t node_id = 0;
    uint32_t k       = 5;   ///< Number of neighbors (spec §9.3 default)
};

/// MAPPER [intervals=N] [overlap=F] [eps=F] [min_pts=N] [lens=L]
struct MapperStmt {
    std::string lens = "degree";  ///< Lens: degree|eccentricity|density|component
    std::vector<NamedArg> params;
};

/// SEARCH "query text" [k=N]
struct SearchStmt {
    std::string query_text;           ///< The text to embed and search for
    uint32_t    k = 10;               ///< Number of results to return
};

/// HOMOLOGY [max_dim=N] [threshold=F] [sample=N]
struct HomologyStmt {
    std::vector<NamedArg> params;
};

/// CONSISTENCY [threshold=F] [scope=global|local] [sample=N]
struct ConsistencyStmt {
    std::vector<NamedArg> params;
};

/// COMMUNITY [iterations=N] [seed=N]
struct CommunityStmt {
    std::vector<NamedArg> params;
};

/// STATS — display graph statistics
struct StatsStmt {};

/// HELP — display command help
struct HelpStmt {};

/// A parsed CQL statement (variant of all statement types).
using Statement = std::variant<
    SelectStmt,
    PredictStmt,
    PathfindStmt,
    NearestStmt,
    MapperStmt,
    SearchStmt,
    HomologyStmt,
    ConsistencyStmt,
    CommunityStmt,
    StatsStmt,
    HelpStmt
>;

/// Human-readable dump of an AST statement (for debugging/testing).
[[nodiscard]] std::string dump_ast(const Statement& stmt);

} // namespace apeiron::query
