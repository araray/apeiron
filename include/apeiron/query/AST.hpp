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
//   - PathfindStmt: PATHFIND src TO dst [iterations=N] [eta=F]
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
//   - MatchStmt:    MATCH (n)-[r[:TYPE]]->(m) [WHERE cond] [LIMIT n]
//   - ExportStmt:    EXPORT <select> INTO "path" [FORMAT csv|json]
//   - SnapshotExportStmt: EXPORT SNAPSHOT [INTO "path"]
//                     [format=msgpack|json] [layout=B] [persistence=B] [mapper=B]
//   - LoadStmt:      LOAD "path" [AS label] [MAPPING "toml"] [DIM n]
//   - LinkStmt:      LINK a b [WEIGHT w] [TYPE name]
//   - UnlinkStmt:    UNLINK a b [TYPE t | ALL] | UNLINK ASSERTION n
//   - DeleteStmt:    DELETE id
//   - InsertStmt:    INSERT NODE "text" [VECTOR [f,...]] [METADATA "json"]
//   - UpdateStmt:    UPDATE id SET METADATA "json" | TAG "s" | NOTE "s"
//   - SubgraphStmt:  SUBGRAPH node_id [depth=N]
//   - LayoutStmt:    LAYOUT [algorithm=fr|bh] [iterations=N] [theta=F]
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
#include <optional>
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
    uint32_t    begin = 0;  ///< Byte range of `name=value` in the statement
    uint32_t    end = 0;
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
/// A metadata predicate (`metadata["key"] op value`, or the MATCH form
/// `n.metadata["key"] op value`) carries the JSON key in `metadata_key`
/// and the optional bound-variable prefix in `metadata_var`; `field` stays
/// empty for metadata predicates.
struct Comparison {
    std::string field;         ///< e.g., "degree", "cluster_id", "n.id", "r.weight"
    std::string metadata_key;   ///< JSON key when this is metadata["key"] ("" otherwise)
    std::string metadata_var;   ///< Bound variable prefix on a metadata predicate ("" = none)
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

/// PREDICT [method=ID] [threshold=X] [max=N] [max_work=N] [universe=U]
///         [seed_node=N | seeds="a,b"] [pairs="a-b,c-d"] [witnesses=N]
///         [max_paths=N] [support=evidence|all] [apply=true|false]
struct PredictStmt {
    std::vector<NamedArg> params;
};

/// EXPLAIN LINK u v [method=ID] [exclude_nodes="a,b"] [exclude_edges="a-b"]
///              [support=evidence|all]
/// The complete provenance record of one pair's link score (spec LNK-03).
struct ExplainLinkStmt {
    uint32_t source = 0;
    uint32_t target = 0;
    std::vector<NamedArg> params;
};

/// PATHFIND src TO dst [iterations=N] [eta=F]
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

/// MATCH (n)-[r[:TYPE]]->(m) (directed) or (n)-[r[:TYPE]]-(m)
/// (undirected); the closing connector picks the direction.
/// Optional WHERE over the bound variables and LIMIT, like SELECT.
struct MatchStmt {
    std::string src_var;    ///< Source node variable, e.g. "n"
    std::string edge_var;    ///< Edge variable inside the brackets, e.g. "r"
    std::string dst_var;     ///< Destination node variable, e.g. "m"
    bool        directed = true;
    bool        has_type = false;   ///< -[r:TYPE] present
    std::string edge_type;          ///< TYPE name, e.g. "Manual"
    ConditionPtr where;             ///< nullptr if no WHERE clause
    uint32_t    limit  = 0;        ///< Max rows (0 = unlimited)
};

/// EXPORT <select> INTO "path" [FORMAT csv|json]
struct ExportStmt {
    SelectStmt  select;       ///< Embedded SELECT statement
    std::string path;         ///< Destination file path
    bool        has_format = false;
    std::string format;        ///< "csv" or "json" (normalized lowercase)
};

/// EXPORT SNAPSHOT [INTO "path"] [format=msgpack|json] [layout=B]
/// [persistence=B] [mapper=B] — writes an Apeiron-Viz interchange
/// snapshot of the live session (spec §5.1). Flags carry the spec
/// defaults; a missing INTO uses the executor's format-derived default
/// path ("snapshot.aprn-snap", spec §2.2.4).
struct SnapshotExportStmt {
    bool        has_path = false;
    std::string path;              ///< Destination ("" → executor default)
    bool        has_format = false;
    std::string format = "msgpack"; ///< "msgpack" or "json" (normalized lowercase)
    bool        layout = true;       ///< Include pre-computed layout positions
    bool        persistence = false; ///< Include persistence barcodes (expensive)
    bool        mapper = false;      ///< Include Mapper skeleton
    std::string layout_from;         ///< Keep this earlier snapshot's coordinates ("" = fresh layout)
};

/// SUBGRAPH node_id [depth=N] — k-hop neighborhood extraction (spec §5.2).
struct SubgraphStmt {
    uint32_t node_id = 0;
    uint32_t depth = 1;    ///< Hop radius (spec §5.2 default; parser enforces ≥ 1)
};

/// LAYOUT [algorithm=fr|bh] [iterations=N] [theta=F] — force-directed
/// layout over the whole graph (spec §5.3). `algorithm=bh` selects the
/// Barnes-Hut approximation (theta defaults to 0.5); `fr` keeps the
/// exact all-pairs path with barnes_hut_theta 0.
struct LayoutStmt {
    bool        barnes_hut = false;  ///< algorithm=bh requested
    uint32_t    iterations = 100;    ///< Cooling iterations (ForceLayoutParams default)
    bool        has_theta = false;    ///< theta= given explicitly
    double      theta = 0.5;        ///< Barnes-Hut opening angle (bh default 0.5)
};

/// LOAD "path" [AS label] [MAPPING "toml"] [DIM n]
struct LoadStmt {
    std::string path;
    bool        has_label = false;
    std::string label;          ///< Symbolic label echoed in output + provenance
    bool        has_mapping = false;
    std::string mapping_path;    ///< Column-mapping TOML file
    bool        has_dim = false;
    uint32_t    dim = 0;         ///< Explicit embedding dimension
};

/// LINK a b [WEIGHT w] [TYPE name] — default weight 1.0, type Manual
// Protected references (spec ID-04; review 7fea3c6 finding 07): `E@I`
// names entity E at incarnation I. When an inc_* field is set, the
// matching id is an ENTITY id, not a node ordinal, and the executor
// refuses the statement as stale unless that entity is alive at exactly
// that incarnation.

struct LinkStmt {
    uint32_t    a = 0;
    uint32_t    b = 0;
    std::optional<uint32_t> inc_a, inc_b;
    bool        has_weight = false;
    double      weight = 1.0;
    bool        has_type = false;
    std::string edge_type;   ///< Raw name; validated by the executor
};

/// UNLINK a b — severs every edge between the two entities
struct UnlinkStmt {
    uint32_t a = 0;
    uint32_t b = 0;
    std::optional<uint32_t> inc_a, inc_b;
    bool        all = false;       ///< UNLINK a b ALL: every relation
    bool        has_type = false;  ///< UNLINK a b TYPE t: that relation
    std::string edge_type;         ///< Raw name; validated by the executor
    std::optional<uint64_t> assertion;  ///< UNLINK ASSERTION n (GRA-04): one assertion
};

/// DELETE id — destroys an entity and its incident edges
struct DeleteStmt {
    uint32_t id = 0;
    std::optional<uint32_t> inc;
};

/// INSERT NODE "text" [VECTOR [f, ...]] [METADATA "json"]
struct InsertStmt {
    std::string text;
    bool        has_vector = false;
    std::vector<double> vector;   ///< Explicit embedding (empty + has_vector=false → provider)
    bool        has_metadata = false;
    std::string metadata;          ///< Raw JSON object text
};

/// UPDATE id SET METADATA "json" | TAG "s" | NOTE "s"
struct UpdateStmt {
    enum class Kind : uint8_t {
        Metadata,   ///< SET METADATA <json-string>
        Tag,        ///< SET TAG <string>
        Note,       ///< SET NOTE <string>
    };

    uint32_t    id = 0;
    std::optional<uint32_t> inc;
    Kind        kind = Kind::Metadata;
    std::string value;   ///< JSON text, tag, or note depending on kind
};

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
    DescribeStmt,
    MatchStmt,
    ExportStmt,
    SnapshotExportStmt,
    LoadStmt,
    LinkStmt,
    UnlinkStmt,
    DeleteStmt,
    InsertStmt,
    UpdateStmt,
    SubgraphStmt,
    LayoutStmt,
    ExplainLinkStmt
>;

/// Human-readable dump of an AST statement (for debugging/testing).
[[nodiscard]] std::string dump_ast(const Statement& stmt);

// ---- Statement effects (spec v1.1 T17 / INT-02) -----------------------------
//
// What a statement may change, resolved from the statement alone before it
// runs, so a caller can permit or refuse it up front. Writing the arena and
// exporting a file are DIFFERENT effects: a read-only session may export,
// and a session that may write the arena need not be allowed to create
// files. The mask is an upper bound: Labels effects reach the arena only
// in a writable context, and a statement that fails changes nothing.

enum class Effect : uint8_t {
    SessionGraph = 1u << 0,  ///< Changes the in-memory working graph (PREDICT)
    Labels       = 1u << 1,  ///< Replaces derived labels (COMMUNITY, MAPPER,
                             ///< HOMOLOGY); saved to the arena when writable
    ArenaWrite   = 1u << 2,  ///< Curation / DML on the arena (LINK, INSERT, …)
    FileExport   = 1u << 3,  ///< Creates or overwrites a file (EXPORT … INTO)
};

using EffectMask = uint8_t;
inline constexpr EffectMask kNoEffects = 0;
inline constexpr EffectMask kAllEffects = 0x0F;

[[nodiscard]] constexpr EffectMask effect_bit(Effect e) noexcept {
    return static_cast<EffectMask>(e);
}

/// Effects `stmt` may have.
[[nodiscard]] EffectMask statement_effects(const Statement& stmt) noexcept;

/// Comma-separated effect names ("session_graph, file_export"), or "none".
[[nodiscard]] std::string effect_names(EffectMask mask);

} // namespace apeiron::query
