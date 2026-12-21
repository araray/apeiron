// include/apeiron/query/Executor.hpp
// ============================================================================
// Apeiron — CQL Query Executor
// ============================================================================
//
// Executes parsed CQL AST statements against the live Apeiron subsystems:
//   - Graph traversal and filtering
//   - HNSW vector search (via callback)
//   - Cannistraci-Hebb link prediction
//   - Physarum pathfinding
//   - TDA Mapper computation
//
// The executor is designed to be embedded in both the TUI REPL and
// a potential future REST/gRPC API. It returns structured results
// that can be rendered as text (for the TUI) or serialized (for APIs).
//
// Thread safety: NOT thread-safe. The executor reads/writes the Graph
// and other subsystems which are themselves not thread-safe.
//
// ============================================================================

#pragma once

#include "apeiron/core/GraphSnapshot.hpp"
#include "apeiron/core/OpControl.hpp"
#include "apeiron/query/AST.hpp"
#include "apeiron/query/Parser.hpp"
#include "apeiron/query/Status.hpp"
#include "apeiron/core/ComponentRegistry.hpp"
#include "apeiron/core/EventLog.hpp"
#include "apeiron/core/Graph.hpp"
#include "apeiron/core/GraphReranker.hpp"
#include "apeiron/core/HNSWIndex.hpp"
#include "apeiron/systems/PhysarumSolver.hpp"
#include "apeiron/systems/Louvain.hpp"
#include "apeiron/systems/TopologyPersistence.hpp"

#include <cstdint>
#include <expected>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

namespace apeiron::systems {
struct MapperResult;
struct PersistenceReport;
}

namespace apeiron::query {

// ---- Query result types ----------------------------------------------------

/// A single node result row.
struct NodeRow {
    uint32_t node_id    = 0;
    uint32_t degree     = 0;
    uint32_t community  = 0;      ///< Community/cluster label (if available)
    float    ch_score   = 0.0f;   ///< Best CH score (if computed) / distance (SEARCH)
    std::string text_snippet;     ///< Text content snippet (for SEARCH results, empty otherwise)
    /// Protected reference `E@I` (entity id, incarnation) for SELECT rows
    /// in an arena session; empty when unknown. A bare node_id is local
    /// to the current view; the ref stays valid across deletes and is
    /// refused as stale once the row is deleted or its id recycled.
    std::string ref{};
};

/// A single edge result row.
struct EdgeRow {
    uint32_t source     = 0;
    uint32_t target     = 0;
    float    weight     = 0.0f;
    float    conductivity = 0.0f;
    uint8_t  type       = 0;      ///< EdgeType enum value
    uint64_t key        = 0;      ///< Stable relation key (spec v1.1 GRA-01)
    std::string suppressed{};     ///< Other relation types on the arc, '+'-joined
    std::string assertions{};     ///< Contributing assertion IDs, ','-joined (GRA-04)
};

/// The row for one relation arc: its stable key (entity ids when both
/// endpoints map to entities, symmetric when the reverse arc carries the
/// same relation type) and, for a visible arc, the relation types it
/// suppresses, highest precedence first ("manual+hnsw"); for a suppressed
/// relation, "by " and the visible type.
/// A relation key as 16 lowercase hex digits.
[[nodiscard]] std::string relation_key_hex(uint64_t key);

/// A top-level value of a metadata blob (compact JSON object), read as
/// WHERE reads it: numbers as int64 or double, strings unescaped,
/// true/false as strings; null, absent or malformed is nullopt.
[[nodiscard]] std::optional<Value> metadata_value(std::string_view json, std::string_view key);

[[nodiscard]] EdgeRow make_edge_row(const core::Graph& g, uint32_t src, const core::HalfEdge& e,
                                    bool visible = true);

/// Whether a table lists the arc src -> e.target: a symmetric relation
/// once, from its lower endpoint; a one-sided relation always.
[[nodiscard]] bool lists_arc(const core::Graph& g, uint32_t src, const core::HalfEdge& e);

/// A cluster/Reeb node result row.
struct ClusterRow {
    uint32_t cluster_id   = 0;
    uint32_t member_count = 0;
    float    center_value = 0.0f;  ///< Lens value at interval center
    std::vector<uint32_t> members; ///< Node IDs in this cluster
};

/// Pathfinding result.
struct PathResult {
    /// One traversed relation (spec PTH-01).
    struct Step {
        uint32_t source = 0;
        uint32_t target = 0;
        uint8_t  type = 0;           ///< core::EdgeType
        bool     symmetric = true;
        uint64_t key = 0;            ///< Stable relation key (as edge rows)
        float    length = 0.0f;
        float    weight = 0.0f;
        double   cost = 0.0;         ///< What the objective charged
    };
    /// One of several routes (mode=alternatives).
    struct Route {
        std::vector<uint32_t> path;
        std::vector<Step> steps;
        double   cost = 0.0;
        double   length = 0.0;
        uint32_t hops = 0;
        std::optional<double> bottleneck{};
        uint32_t inferred = 0;       ///< Predicted steps
        double   overlap = 0.0;      ///< Edge Jaccard with the first route
    };
    std::vector<uint32_t> path;
    float total_conductivity = 0.0f;  ///< Bottleneck field conductivity (0 = none)
    uint32_t alive_edges     = 0;
    uint32_t iterations      = 0;
    std::string status;               ///< systems::path_status_name()
    uint32_t hops            = 0;     ///< max(0, |path| − 1)
    double   length          = 0.0;   ///< Sum of the route's edge lengths
    double   conservation_error = 0.0;
    // Wave 74 (Part 11): the objective and what it charged.
    std::string mode = "flow";        ///< hops | shortest | widest | alternatives | flow
    std::string cost_model = "flow";  ///< length | neglog | hops | capacity | flow
    double   cost = 0.0;              ///< Objective value (widest: the bottleneck)
    std::optional<double> bottleneck{};  ///< Minimum step weight; none for one node
    std::vector<Step> steps{};
    std::vector<Route> routes{};      ///< alternatives: every route, best first
    uint64_t settled = 0;             ///< Nodes settled (search modes)
    bool     exact = true;            ///< alternatives: the true top-k
    std::vector<std::string> excluded_types{};
};

/// Link prediction result.
struct PredictionResult {
    struct Link {
        uint32_t source;
        uint32_t target;
        double   score;          ///< legacy_cn_v1: float precision, as that engine
        uint64_t paths = 0;      ///< |P_h(u,v)|: support count
        uint32_t internal = 0;   ///< |C_h|
        /// Strongest witness paths ([u,z,v] or [u,a,b,v]).
        std::vector<std::vector<uint32_t>> witnesses{};
    };
    std::vector<Link> proposals;
    std::size_t candidates_evaluated = 0;
    std::size_t links_inserted       = 0;
    // Spec v1.1 LNK-02 (wave 19): what was scored and how far.
    std::string algorithm = "legacy_cn_v1";  ///< Score's algorithm id
    std::string status = "complete";         ///< complete | partial
    std::size_t candidates_above_threshold = 0;
    uint32_t    next_source = 0;             ///< partial: first unexamined source
    uint64_t    wedge_estimate = 0;          ///< Σ C(d,2): L2 enumeration bound
    // Wave 73 (LNK-01..03): the universe and the L3 bound.
    std::string universe = "global";         ///< global | local | rerank
    uint64_t    l3_estimate = 0;             ///< Σ_(a,b) (d_a−1)(d_b−1)
    uint64_t    incomplete_pairs = 0;        ///< Families above max_paths: never proposed
};

/// EXPLAIN LINK: the complete provenance record of one pair (LNK-03).
struct LinkExplanationResult {
    struct Internal {
        uint32_t node = 0;
        uint32_t degree = 0;
        uint32_t d_internal = 0;
        uint32_t d_external = 0;
        std::vector<uint32_t> external{};   ///< Neighbors counted as external
    };
    std::string method = "ch3_l2_v1";
    uint32_t source = 0;
    uint32_t target = 0;
    bool     adjacent = false;               ///< Already linked: not a candidate
    double   score = 0.0;
    std::vector<std::vector<uint32_t>> paths{};  ///< Every path, canonical order
    std::vector<double> contributions{};         ///< Per path (L3) or internal vertex (L2)
    std::vector<Internal> internal{};
    std::vector<uint32_t> excluded_nodes{};
    std::vector<std::pair<uint32_t, uint32_t>> excluded_edges{};
    /// With exclusions: the score on the full projection, for comparison.
    std::optional<double> baseline_score{};
};

/// Persistent homology result.
struct HomologyResult {
    uint32_t betti_0 = 0;
    uint32_t betti_1 = 0;
    uint32_t total_intervals = 0;
    float    max_persistence_0 = 0.0f;
    float    max_persistence_1 = 0.0f;
    std::string barcode_text;         ///< Formatted barcode display
    // Report (spec v1.1 TDA-01): what was computed and where it stopped.
    std::string status;               ///< systems::homology_status_name()
    std::string detail;               ///< Stop reason / refusal, if any
    std::string input_space;          ///< "vectors (L2)" or "graph edges (flag complex)"
    uint32_t sample = 0;              ///< Rows computed (the first `sample` nodes)
    uint32_t nodes  = 0;              ///< Nodes in the graph
    float    requested_radius = -1.0f; ///< -1 = full range (all finite pairs); 0 = grade zero
    float    completed_radius = 0.0f; ///< Last whole grade processed
    uint64_t edges = 0;
    uint64_t triangles = 0;
    float    suggested_radius = 0.0f; ///< h1_refused: a radius that fits
};

/// Sheaf consistency result.
struct ConsistencyQueryResult {
    uint32_t nodes_examined        = 0;
    uint32_t edges_examined        = 0;
    uint32_t flagged_count         = 0;
    uint32_t consistent_components = 0;
    uint32_t total_components      = 0;
    uint32_t inconsistent_edges    = 0;
    float    mean_delta            = 0.0f;
    float    max_delta             = 0.0f;
    float    frobenius_norm        = 0.0f;
    float    threshold             = 1.0f;
    std::string restriction_mode;         ///< "identity", "coordinates[k]" or "metadata"
    uint32_t h1_dimension             = 0; ///< dim H¹ of graph and maps: room for obstructions, not data (STR-03)
    uint32_t metadata_disagree_edges    = 0; ///< Metadata mode: edges with ≥1 differing shared field
    uint32_t metadata_no_shared_edges = 0; ///< Metadata mode: edges sharing no comparable field
    std::string metadata_conflict_fields;  ///< v1 name of parity_fields (comma-joined)
    std::string report_text;          ///< Full formatted report
    // STR-03 (appended after the v1 columns): what was computed, and the
    // parity reported apart from the dimension.
    std::string field;                 ///< "real" or "Z2"
    uint64_t    active_rows = 0;       ///< dim C¹ (zero-weight rows absent)
    std::string rank_method;           ///< How rank δ₀ was obtained
    uint32_t    parity_classes = 0;    ///< Metadata: nonzero Z₂ classes (≥3 values on a cycle)
    std::string parity_fields;         ///< Comma-joined fields with a nonzero class
    std::string skipped_fields;        ///< Comma-joined non-comparable (nested) fields
};

/// SUBGRAPH result (Apeiron-Viz spec §5.2): the k-hop neighborhood
/// as node rows first, then edge rows (the `SELECT * FROM edges` rule:
/// each undirected pair once, lower endpoint first).
struct SubgraphResult {
    std::vector<NodeRow> nodes;
    std::vector<EdgeRow> edges;
};

/// LAYOUT result (Apeiron-Viz spec §5.3): one coordinate row per node.
struct LayoutResult {
    struct Position {
        uint32_t node_id = 0;
        float    x        = 0.0f;
        float    y        = 0.0f;
    };
    std::vector<Position> positions;
};

/// Structured query result.
struct QueryResult {
    bool    success = true;
    std::string message;           ///< Human-readable summary / error

    /// Result payload (empty variant for stats/help).
    std::variant<
        std::monostate,            ///< No structured data (stats, help)
        std::vector<NodeRow>,      ///< Node query results
        std::vector<EdgeRow>,      ///< Edge query results
        std::vector<ClusterRow>,   ///< Cluster query results
        PathResult,                ///< Pathfind result
        PredictionResult,          ///< Predict result
        HomologyResult,            ///< Persistent homology barcodes
        ConsistencyQueryResult,    ///< Sheaf consistency analysis
        SubgraphResult,            ///< SUBGRAPH k-hop neighborhood
        LayoutResult,               ///< LAYOUT coordinates
        LinkExplanationResult       ///< EXPLAIN LINK provenance
    > data;

    /// Generation of the state the statement was admitted against (spec
    /// ARC-01); 0 when the context does not track one.
    uint64_t generation = 0;

    /// Identity of the arena the statement read (spec ID-04), 32 hex
    /// digits; empty when the context has none. With `generation` and a
    /// row's `E@I` reference it makes the full (arena, generation, entity,
    /// incarnation) reference a caller can hold outside the view.
    std::string arena{};

    /// Outcome or error class (spec S1-13): what a client branches on.
    /// Executor::run/execute always set it; `success` mirrors
    /// status_ok(status) for v1 callers.
    Status status = Status::Ok;

    /// Set on every failure that went through Executor::run/execute.
    std::optional<QueryError> error{};

    /// Format the result as a human-readable string for the TUI.
    [[nodiscard]] std::string format() const;

    /// Format the result as one compact, machine-parseable JSON object
    /// (T2-12: `aprn cql --json`):
    ///   {"success":bool,"columns":[...],"rows":[[...]],"message":"..."}
    /// `rows` carries one array per result row (numbers unquoted, strings
    /// escaped; list-shaped fields — cluster members, paths, proposals —
    /// nest as arrays). Unlike format(), which caps node/edge tables at
    /// 50 rows and the PREDICT proposal list at 20, the JSON path emits
    /// every row without truncation. Failures still produce a valid
    /// object with "success":false and the error in "message".
    /// S1-13 adds "status" (status_name) to every object and, on a
    /// failure, "error":{"code","stage","begin","end","line","column",
    /// "expected","hint","operation"}.
    [[nodiscard]] std::string format_json() const;
};

// ---- Executor context (binds subsystems) -----------------------------------

// ID conventions (executor boundary):
//   - Everything the executor sees — result node ids, nn_search inputs and
//     outputs, get_text/get_vector arguments — is a GRAPH NODE id: the
//     position of an entity in the session's ascending list of live entity
//     ids. Implementations translate node → entity internally where the
//     backing store is entity-keyed (vector block, HNSW).
//   - The HNSW-facing callback (core::HNSWIndex's get_vector) stays
//     ENTITY-indexed: HNSW node metadata carries real entity ids and is
//     fed straight back into it.
//   - entity_to_node closes the loop for exec_search: HNSW search results
//     carry entity ids, which the hook translates back to node ids.

/// Holds references to the subsystems that the executor dispatches to.
/// The caller is responsible for keeping these alive during execution.
/// Size limits (spec v1.1 CQL-02; the `query.*` keys of the same names).
/// Bytes, tokens, AST depth and the rows a statement asks for (k, LIMIT)
/// are checked before it runs: over a limit it is refused with status
/// `limit` and a byte range, and nothing runs. Rows it returns are
/// checked after: a row list over `max_rows` is cut to `max_rows` with
/// status `partial` and the total in the message; a SUBGRAPH or LAYOUT
/// over it, which cannot be cut without dangling edges, is refused with
/// status `limit`. Zero disables a limit (AST depth then falls back to
/// kMaxConditionDepthCeiling).
struct QueryLimits {
    uint32_t max_statement_bytes = 1u << 20;  ///< 1 MiB of statement text
    uint32_t max_tokens = 100'000;            ///< Lexical tokens per statement
    uint32_t max_rows = 1'000'000;            ///< Rows a statement may ask for or return
    uint32_t max_ast_depth = kMaxConditionDepth;  ///< Parenthesized WHERE nesting
    /// Plan work (spec CQL-02): an estimate made before a statement runs —
    /// nodes or arcs a SELECT or MATCH scans, iterations x (n^2 exact or
    /// n log n Barnes-Hut, plus arcs) for LAYOUT. A statement over it is
    /// refused with status limit. 0 = none. Operators with their own work
    /// caps (PREDICT max_work, HOMOLOGY budgets, PATHFIND iterations) keep
    /// those.
    uint64_t max_plan_work = 4'000'000'000ULL;
};

/// The warning SEARCH and NEAREST results carry when a fixture encoder is
/// behind the vectors: the spec's "fixture badge".
[[nodiscard]] inline std::string fixture_warning(std::string_view producer) {
    return "FIXTURE: vectors from the deterministic test encoder " + std::string(producer) +
           "; rankings reflect the fixture, not meaning";
}

struct ExecutorContext {
    core::Graph* graph = nullptr;  ///< The primary graph (required)

    /// Optional: community labels per node. Read by SELECT/WHERE; refreshed
    /// in memory by exec_community (Louvain) when set.
    std::vector<uint32_t>* communities = nullptr;

    /// Optional: Mapper result (for cluster queries).
    /// Caller owns the MapperResult; executor only reads it.
    const void* mapper_result = nullptr;  // Opaque; cast to MapperResult* internally.

    /// Owned copy of the most recent MAPPER run, published by the executor
    /// so SELECT * FROM clusters works within the same session. Takes
    /// precedence over the caller-supplied mapper_result pointer.
    /// shared_ptr (not unique_ptr) so ExecutorContext stays destructible
    /// with only a forward declaration of systems::MapperResult.
    std::shared_ptr<const systems::MapperResult> mapper_result_owned{};

    /// Where the published results came from, for EXPORT SNAPSHOT (spec
    /// v1.1 TDA-01 provenance): the statement as run, the rows it covered,
    /// and the generation (see `generation`) when it finished, so an export
    /// after the graph changed is refused as stale instead of pairing an
    /// old result with a new graph.
    struct ResultProvenance {
        std::string statement;
        uint32_t rows = 0;
        uint64_t generation = 0;
    };
    ResultProvenance mapper_provenance{};

    /// The most recent HOMOLOGY report of this session (all statuses), with
    /// its provenance and the radius it asked for (negative = full range).
    std::shared_ptr<const systems::PersistenceReport> homology_report_owned{};
    ResultProvenance homology_provenance{};
    float homology_radius = -1.0f;

    /// Optional: callback for HNSW nearest-neighbor search on a node.
    /// (node_id, k) → vector of (neighbor_node_id, distance) pairs.
    using NNCallback = std::function<
        std::vector<std::pair<uint32_t, float>>(uint32_t node_id, uint32_t k)>;
    NNCallback nn_search{};

    /// Optional: HNSW index for direct vector search.
    /// Used by SEARCH command to query by embedding vector.
    core::HNSWIndex* hnsw_index = nullptr;

    /// Optional: callback to embed text into a vector.
    /// Returns true on success (output written to the span), false on failure.
    using EmbedCallback = std::function<bool(std::string_view text, std::span<float> out)>;
    EmbedCallback embed_text{};

    /// Why text cannot be embedded for this context when embed_text is
    /// unset on purpose (spec ING-04, RET-01): the query encoder does not
    /// match the profile the stored vectors were produced under. SEARCH
    /// reports it as `encoder_unavailable` instead of ranking with another
    /// representation.
    std::string embed_unavailable{};

    /// The deterministic test encoder behind this context's vectors, the
    /// stored ones or the query's (spec v1.1, Embedding profile: "fixture
    /// … Results display a fixture badge"); empty when neither is one.
    /// SEARCH and NEAREST results then carry a FIXTURE warning, because
    /// their rankings measure the test encoder, not meaning.
    std::string fixture_encoder{};

    /// Optional: embedding dimension (needed to allocate temp vector for SEARCH).
    uint32_t embed_dim = 0;

    /// Optional: callback to read text for a node (blob heap text lookup).
    /// (node_id) → text string, or empty if not available.
    using TextCallback = std::function<std::string(uint32_t node_id)>;
    TextCallback get_text{};

    /// Optional: callback to read a node's metadata JSON blob (the entity's
    /// MetadataRef target, or empty when the node carries no metadata).
    /// Powers WHERE metadata["key"] predicates and CONTAINS on metadata.
    using MetadataCallback = std::function<std::string(uint32_t node_id)>;
    MetadataCallback get_metadata{};

    /// Optional: component registry for DESCRIBE schema introspection.
    /// Arena-backed sessions populate it from the HyperArena; graph-only
    /// contexts leave it null and DESCRIBE reports graph statistics only.
    const core::ComponentRegistry* registry = nullptr;

    /// Optional: entity census for DESCRIBE — returns {live, capacity}.
    using CensusCallback =
        std::function<std::pair<uint64_t, uint64_t>()>;
    CensusCallback entity_census{};

    /// Optional: callback to read a node's raw vector (for homology).
    /// (node_id) → pointer to dim floats, or nullptr.
    using VectorCallback = std::function<const float*(uint32_t node_id)>;
    VectorCallback get_vector{};

    /// Optional: entity → graph-node translation for HNSW search results.
    /// core::HNSWIndex reports real arena entity ids, which are not graph
    /// node indices once entity ids have been recycled. exec_search uses
    /// this hook when set and drops results it maps to kInvalidNode (an
    /// entity without a graph node); when unset it falls back to treating
    /// the entity id as the node id (graph-only / test contexts).
    using EntityToNodeCallback = std::function<uint32_t(EntityId)>;
    EntityToNodeCallback entity_to_node{};

    /// Base Physarum config for PATHFIND (wired from config/CLI by the
    /// caller). CQL named args (iterations=, eta=) override the matching
    /// fields per query; the remaining fields apply as-is.
    systems::PhysarumConfig physarum{};

    /// Optional: writable arena for TopologyComponent persistence triggers
    /// (MAPPER clusters, HOMOLOGY merge heights, COMMUNITY labels).
    /// When null, those commands run without persisting.
    core::HyperArena* arena = nullptr;

    /// Optional: graph node → arena entity translation, used with `arena`
    /// by the persistence triggers. Return kInvalidEntity for unmapped nodes.
    systems::NodeEntityFn node_entity{};

    /// Optional: an entity's incarnation (spec ID-04, RET-03): how many
    /// earlier rows held its id, counted from the vector index's retired
    /// nodes. nullopt when the entity is not alive or has no indexed
    /// vector. Resolves the protected `E@I` reference of the DML
    /// statements and fills NodeRow::ref (review 7fea3c6 finding 07).
    std::function<std::optional<uint32_t>(EntityId)> entity_incarnation{};
    /// Optional: graph node → arena entity, the reverse of a protected
    /// reference (the node a resolved `E@I` row sits at). Null = identity.
    std::function<std::optional<uint32_t>(EntityId)> entity_node{};

    /// Base Louvain config for COMMUNITY (wired from config/CLI by the
    /// caller). CQL named args (iterations=, seed=) override the matching
    /// fields per query; the remaining fields apply as-is.
    systems::LouvainConfig community{};

    /// Max text snippet length in SEARCH results (spec §13 default).
    /// A later CLI/config wave may override this.
    std::size_t snippet_max_len = 120;

    /// Max nodes HOMOLOGY samples when sample=0 / auto (spec §13 default).
    /// A later CLI/config wave may override this.
    std::size_t homology_sample_cap = 500;

    /// Effects a statement may have here (spec T17 / INT-02). execute()
    /// refuses, before running, any statement whose statement_effects()
    /// fall outside this mask — e.g. kAllEffects minus FileExport lets a
    /// session curate the arena but not create files. Default: all.
    EffectMask permitted_effects = kAllEffects;

    /// Statement size limits (spec v1.1 CQL-02), checked before parsing.
    QueryLimits limits{};

    /// Stop token and per-statement deadline (spec ARC-03). Each statement
    /// gets a fresh OpControl: `stop`, and a deadline `deadline_ms` after
    /// it starts (0 = none). PREDICT, PATHFIND, HOMOLOGY and COMMUNITY
    /// check it; a stopped statement fails, publishes nothing it did not
    /// finish (HOMOLOGY keeps completed grades) and names the reason.
    std::stop_token stop{};
    uint64_t deadline_ms = 0;

    /// The generation of the state a statement reads (spec ARC-01), read
    /// at admission and stamped on QueryResult::generation. Sessions and
    /// pinned views set it; unset leaves results at 0 ("unknown").
    std::function<uint64_t()> generation{};

    /// The arena's identity, 32 hex digits (spec ID-04), stamped on
    /// QueryResult::arena; empty when the context has none.
    std::string arena_id{};

    /// Graph-structure rerank weight for NEAREST (T1B-11 CH→HNSW feedback
    /// loop): adjusted score = distance − weight·bonus(edge type from
    /// the query node), observed links only by default. Wired from
    /// the [query] graph_rerank_weight config key by the caller;
    /// ≤ 0 disables rerank. HNSW itself is never modified — reranking
    /// influences result order only, never the index's edges.
    float graph_rerank_weight = core::kDefaultGraphRerankWeight;

    /// Rerank multiplier for a predicted (Hallucinated) link, [query]
    /// graph_rerank_predicted_bonus. 0 (spec RET-02): predicted links
    /// earn no rank; core::kLegacyPredictedBonus reproduces v1.0.
    float graph_rerank_predicted_bonus = 0.0f;

    /// Called with each statement before admission (S1-12): a session
    /// fills a deferred graph here, so a statement that needs the graph
    /// never sees it half built. Optional.
    std::function<void(const Statement&)> prepare{};

    /// Non-empty when the session's edge store failed verification (a
    /// withheld graph): every statement but HELP and the field edits (SET
    /// METADATA, TAG, NOTE) is refused with this reason instead of
    /// answering from zero relations (review 6ae6cee, finding 2.4; spec
    /// STO-02 "validate accessed data before use").
    std::string graph_withheld{};

    // -- Mutation hooks (--write sessions) ----------------------------------
    //
    // DML and LOAD statements dispatch through these hooks so the query
    // layer stays independent of the session/curation layer (the
    // include graph runs Executor.hpp → ArenaSession.hpp → Curation.hpp,
    // so Curation types cannot appear here). main.cpp wires them to the
    // Curation free functions / ArenaSession when `--write` opened a
    // writable session; a read-only session leaves them unset and every
    // DML/LOAD statement fails with a clear error.

    /// Result of a mutation hook: a human-readable summary or an error.
    using MutationResult = std::expected<std::string, std::string>;

    /// LINK a b [WEIGHT w] [TYPE name] — creates + persists an edge.
    /// `type` is the raw EdgeType value.
    using LinkHook = std::function<
        MutationResult(EntityId a, EntityId b, float weight, uint8_t type)>;
    LinkHook link = nullptr;

    /// UNLINK a b — severs every edge between the pair.
    /// `type` is the EdgeType byte of the one relation to remove, or
    /// kUnlinkAll to sever every relation on the pair.
    using UnlinkHook = std::function<MutationResult(EntityId a, EntityId b, int type)>;
    static constexpr int kUnlinkAll = -1;
    UnlinkHook unlink = nullptr;

    /// UNLINK ASSERTION n — withdraw one relation assertion (GRA-04).
    using UnlinkAssertionHook = std::function<MutationResult(uint64_t id)>;
    UnlinkAssertionHook unlink_assertion = nullptr;

    /// Contributing assertion IDs of the relation (a, b, type), comma-
    /// joined, for the edges table's `assertions` column; empty when none
    /// is recorded. Set by an arena session (read-only too).
    std::function<std::string(EntityId a, EntityId b, uint8_t type)> relation_assertions = nullptr;

    /// DELETE id — destroys an entity and its incident edges.
    using DeleteHook = std::function<MutationResult(EntityId id)>;
    DeleteHook delete_entity = nullptr;

    /// INSERT NODE ... — adds one node; returns the new entity id.
    using InsertHook = std::function<
        std::expected<EntityId, std::string>(
            const std::string& text, const std::vector<float>& vector,
            bool has_vector, const std::string& metadata, bool has_metadata)>;
    InsertHook insert_node = nullptr;

    /// UPDATE id SET METADATA <json> — replaces the entity's metadata.
    using SetMetaHook =
        std::function<MutationResult(EntityId id, const std::string& json)>;
    SetMetaHook set_metadata = nullptr;

    /// UPDATE id SET TAG <s> — replaces the entity's whole tag list.
    using SetTagHook =
        std::function<MutationResult(EntityId id, const std::string& tag)>;
    SetTagHook set_tag = nullptr;

    /// UPDATE id SET NOTE <s> — appends one note.
    using AddNoteHook =
        std::function<MutationResult(EntityId id, const std::string& note)>;
    AddNoteHook add_note = nullptr;

    /// LOAD "path" [AS label] [MAPPING "toml"] [DIM n] — ingests a file
    /// into the session's arena through the ingest pipeline. `control` is
    /// the statement's stop token and deadline (ARC-03): a stop before the
    /// pipeline publishes leaves the arena unchanged.
    using LoadHook = std::function<
        MutationResult(const std::string& path, const std::string& label,
                         const std::string& mapping_path, bool has_dim,
                         uint32_t dim, const core::OpControl& control)>;
    LoadHook load = nullptr;

    // -- Session hook (Apeiron-Viz interchange surface) ----------------------
    //
    // EXPORT SNAPSHOT dispatches through this hook so the query layer
    // stays independent of the session layer (the include graph runs
    // Executor.hpp → ArenaSession.hpp, so session types cannot appear
    // here). The real binding builds a core::GraphSnapshot via
    // GraphSnapshot::from_session() and writes it with
    // write_msgpack/write_json; tests bind a stub. Unlike the DML hooks
    // this is a read of the session that writes only its target file, so an
    // unset hook is a context limitation, not a --write refusal.

    /// EXPORT SNAPSHOT — serialize the live session to a viz snapshot
    /// file. `format` is "msgpack" or "json" (parser-normalized
    /// lowercase); the three flags mirror the AST statement (spec §5.1
    /// defaults: layout=true, persistence=false, mapper=false).
    ///
    /// `results` holds the executor's latest complete HOMOLOGY and MAPPER
    /// results when persistence=true / mapper=true asked for them (null
    /// pointers otherwise); the binding passes it to
    /// GraphSnapshot::from_session(session, results, layout).
    using SnapshotExportHook = std::function<
        MutationResult(const std::string& path, const std::string& format,
                         bool include_layout, const core::GraphSnapshot::Results& results)>;
    SnapshotExportHook export_snapshot = nullptr;

    // -- Event log (viz spec §5.5) ------------------------------------------
    //
    // Graph-evolution events recorded by CH link prediction, Physarum
    // pathfinding and sheaf consistency while they run. A live
    // ArenaSession wires this to its log-owned EventLog; graph-only
    // contexts leave it unset and the engines simply record nothing.

    /// Optional viz-replay event sink; null = no recording.
    core::EventLog* event_log = nullptr;

    // -- Physarum overlay (viz spec §4.4) -----------------------------------
    //
    // The §4.4 flow overlay needs the structured solver result — the
    // text QueryResult cannot carry a pressure field. Optional out-param
    // filled by exec_pathfind with the full result right after the solve
    // (before the path is moved out). Unset → PATHFIND unchanged; the
    // caller-owned result outlives the executor run.

    /// Optional: exec_pathfind copies the PhysarumResult here.
    systems::PhysarumResult* physarum_out = nullptr;
};

/// The callbacks and hooks a context provides, by name, in a fixed order
/// (spec API-03 introspection): "graph", "vectors", "text", "metadata",
/// "embed", "nearest", "entity_ids", "labels", "arena", "generation",
/// "link", "unlink", "delete", "insert", "set_metadata", "set_tag",
/// "add_note", "load", "export_snapshot", "event_log". Every client
/// reports the same list for the same context, so a missing callback is
/// visible before a statement that needs it fails.
[[nodiscard]] std::vector<std::string> context_capabilities(const ExecutorContext& ctx);

/// The CQL name of an edge type ("Original", "HNSW", "Hallucinated",
/// "Physarum", "Manual"), as edge rows and has_type() spell it.
[[nodiscard]] std::string edge_type_name(core::EdgeType type);


// ---- Executor --------------------------------------------------------------

/// Executes CQL statements against the Apeiron engine.
///
/// Usage:
/// @code
///   core::Graph g(100);
///   // ... build graph ...
///   ExecutorContext ctx{.graph = &g};
///   Executor exec(ctx);
///
///   auto result = exec.execute(parse("SELECT * FROM nodes WHERE degree > 5"));
///   std::cout << result.format() << std::endl;
/// @endcode
class Executor {
public:
    /// Construct with the given context.
    explicit Executor(ExecutorContext ctx);

    /// Execute a parsed statement.
    [[nodiscard]] QueryResult execute(const Statement& stmt);

    /// Convenience: parse + execute in one call.
    [[nodiscard]] QueryResult run(std::string_view query);

    /// Access the context.
    [[nodiscard]] ExecutorContext& context() noexcept { return ctx_; }
    [[nodiscard]] const ExecutorContext& context() const noexcept { return ctx_; }

private:
    /// A CQL-02 limit refusal: status `limit`, stage "limits", the byte
    /// range and its line and column; nothing runs.
    QueryResult limit_refusal(std::string_view query, uint32_t begin, uint32_t end,
                              std::string message, std::string expected, std::string hint);

    ExecutorContext ctx_;

    /// execute() minus the generation stamp.
    [[nodiscard]] QueryResult execute_admitted(const Statement& stmt);
    /// Status and error for a finished statement (S1-13).
    void classify(QueryResult& result, uint64_t operation) const;

    /// CQL-02 returned-row limit (see QueryLimits).
    void cap_returned_rows(QueryResult& result) const;

    /// The running statement's control (set by execute()).
    core::OpControl op_{};
    uint64_t operations_ = 0;  ///< Statements admitted so far (QueryError::operation)

    // -- Per-statement executors ----------------------------------------------

    [[nodiscard]] QueryResult exec_select(const SelectStmt& stmt);
    [[nodiscard]] QueryResult exec_predict(const PredictStmt& stmt);
    [[nodiscard]] QueryResult exec_pathfind(const PathfindStmt& stmt);
    [[nodiscard]] QueryResult exec_nearest(const NearestStmt& stmt);
    [[nodiscard]] QueryResult exec_mapper(const MapperStmt& stmt);
    [[nodiscard]] QueryResult exec_search(const SearchStmt& stmt);
    [[nodiscard]] QueryResult exec_homology(const HomologyStmt& stmt);
    [[nodiscard]] QueryResult exec_consistency(const ConsistencyStmt& stmt);
    [[nodiscard]] QueryResult exec_community(const CommunityStmt& stmt);
    [[nodiscard]] QueryResult exec_stats(const StatsStmt& stmt);
    [[nodiscard]] QueryResult exec_help(const HelpStmt& stmt);
    [[nodiscard]] QueryResult exec_describe(const DescribeStmt& stmt);
    [[nodiscard]] QueryResult exec_match(const MatchStmt& stmt);
    [[nodiscard]] QueryResult exec_export(const ExportStmt& stmt);
    [[nodiscard]] QueryResult exec_snapshot_export(const SnapshotExportStmt& stmt);
    [[nodiscard]] QueryResult exec_subgraph(const SubgraphStmt& stmt);
    [[nodiscard]] QueryResult exec_layout(const LayoutStmt& stmt);
    [[nodiscard]] QueryResult exec_explain_link(const ExplainLinkStmt& stmt);
    [[nodiscard]] QueryResult exec_route(const PathfindStmt& stmt);
    /// The refusal for a plan estimate over limits.max_plan_work, if any.
    [[nodiscard]] std::optional<QueryResult> plan_over(uint64_t work, const char* what) const;
    [[nodiscard]] QueryResult exec_load(const LoadStmt& stmt);
    [[nodiscard]] QueryResult exec_link(const LinkStmt& stmt);
    [[nodiscard]] QueryResult exec_unlink(const UnlinkStmt& stmt);
    /// Fill an edge row's `assertions` column from ctx_.relation_assertions.
    void fill_assertions(EdgeRow& row, const core::Graph& g) const;
    [[nodiscard]] QueryResult exec_delete(const DeleteStmt& stmt);
    [[nodiscard]] QueryResult exec_insert(const InsertStmt& stmt);
    [[nodiscard]] QueryResult exec_update(const UpdateStmt& stmt);

    // -- Condition evaluation ------------------------------------------------

    /// Evaluate a condition against a node. Returns true if the node passes.
    [[nodiscard]] bool eval_condition(
        const Condition& cond, uint32_t node_id) const;

    /// Evaluate a condition against an edge.
    [[nodiscard]] bool eval_edge_condition(
        const Condition& cond, uint32_t src, const core::HalfEdge& edge) const;

    /// Evaluate a MATCH WHERE condition over a candidate row.
    /// Field names may carry a bound-variable prefix: "n." resolves
    /// against the source node, "m." against the destination node, and
    /// the edge variable against the row's edge; a bare field resolves
    /// against the source node.
    [[nodiscard]] bool eval_match_condition(
        const Condition& cond, uint32_t src, uint32_t dst,
        const core::HalfEdge& edge, std::string_view src_var,
        std::string_view dst_var, std::string_view edge_var) const;

    // -- Helpers -------------------------------------------------------------

    /// Get a node's "field" value (degree, community, etc.) for comparisons.
    [[nodiscard]] std::optional<Value> node_field(
        uint32_t node_id, const std::string& field) const;

    /// Get an edge's "field" value for comparisons.
    [[nodiscard]] std::optional<Value> edge_field(
        uint32_t src, const core::HalfEdge& edge,
        const std::string& field) const;

    /// Extract a named argument from a list, returning default if missing.
    template<typename T>
    [[nodiscard]] T get_arg(const std::vector<NamedArg>& args,
                            const std::string& name, T default_val) const;

    /// Translate an executor node id to an arena entity id. Identity when
    /// no translation is wired (graph-only test contexts).
    [[nodiscard]] EntityId node_to_entity(uint32_t node_id) const;
};

} // namespace apeiron::query
