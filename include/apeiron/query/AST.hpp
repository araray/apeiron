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
//   - SelectStmt:   SELECT items FROM source [WHERE condition]
//                     [GROUP BY field] [LIMIT n [OFFSET m]]
//   - PredictStmt:  PREDICT [threshold=X] [max=N]
//   - PathfindStmt: PATHFIND src TO dst [iterations=N] [decay=F]
//   - NearestStmt:  NEAREST node_id [k=N]
//   - MapperStmt:   MAPPER [intervals=N] [overlap=F] [eps=F] [min_pts=N]
//                     [lens=degree|eccentricity|density|component]
//   - SearchStmt:   SEARCH "text" [k=N] [FILTER IN community[M]]
//   - HomologyStmt: HOMOLOGY [max_dim=N] [threshold=F] [sample=N]
//   - ConsistencyStmt: CONSISTENCY [threshold=F] [sample=N] [scope=global|local]
//   - CommunityStmt: COMMUNITY [iterations=N] [seed=N]
//   - StatsStmt:    STATS
//   - HelpStmt:     HELP
//   - DescribeStmt: DESCRIBE
//
// Condition types (for WHERE clauses):
//   - Comparison:   field op value | metadata["key"] op value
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
    Contains, ///< CONTAINS (case-insensitive substring)
};

/// Human-readable name for a comparison operator.
[[nodiscard]] const char* comp_op_str(CompOp op) noexcept;

// ---- Condition nodes (WHERE clause) ----------------------------------------

/// Field comparison: field_name op literal_value.
/// A metadata predicate (`metadata["key"] op value`) carries the JSON key
/// in `metadata_key` and leaves `field` empty.
struct Comparison {
    std::string field;         ///< e.g., "degree", "cluster_id", "weight"
    std::string metadata_key;   ///< JSON key when this is metadata["key"] ("" otherwise)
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

// ---- SELECT items ------------------------------------------------------------

/// One item in a SELECT list.
struct SelectItem {
    enum class Kind : uint8_t {
        Star,    ///< * (all fields; also the plain-row mode marker)
        Field,   ///< plain field name (must appear in GROUP BY)
        Count,   ///< COUNT(* | field)
        Avg,     ///< AVG(field)
        Sum,     ///< SUM(field)
        Min,     ///< MIN(field)
        Max,     ///< MAX(field)
    };

    Kind        kind = Kind::Star;
    std::string field;  ///< Aggregate argument / GROUP BY key ("" for COUNT(*))

    /// Is this item an aggregate function?
    [[nodiscard]] bool is_aggregate() const noexcept {
        return kind >= Kind::Count && kind <= Kind::Max;
    }
};

// ---- Statement AST nodes ---------------------------------------------------

/// SELECT items FROM source [WHERE condition] [GROUP BY field]
/// [LIMIT n [OFFSET m]]
struct SelectStmt {
    std::vector<SelectItem> items;  ///< Parsed select list (never empty)
    SelectTarget target = SelectTarget::All;   ///< Derived from a lone legacy target item
    SelectSource source = SelectSource::Nodes;
    ConditionPtr where;   ///< nullptr if no WHERE clause
    std::string group_by; ///< GROUP BY key ("" = single group)
    uint32_t    limit  = 0;   ///< Max rows/groups to return (0 = unlimited)
    uint32_t    offset = 0;   ///< Rows/groups to skip first

    /// Does the select list contain any aggregate function?
    [[nodiscard]] bool has_aggregates() const {
        for (const auto& it : items)
            if (it.is_aggregate()) return true;
        return false;
    }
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

/// SEARCH "query text" [k=N] [FILTER IN community[M]]
struct SearchStmt {
    std::string query_text;           ///< The text to embed and search for
    uint32_t    k = 10;               ///< Number of results to return
    bool        has_community_filter = false;  ///< FILTER IN community[M] present
    uint32_t    community_label = 0;          ///< M from FILTER IN community[M]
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

/// DESCRIBE — schema introspection (components, entities, edges, communities)
struct DescribeStmt {};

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
    HelpStmt,
    DescribeStmt
>;

/// Human-readable dump of an AST statement (for debugging/testing).
[[nodiscard]] std::string dump_ast(const Statement& stmt);

} // namespace apeiron::query
