// include/apeiron/systems/Curation.hpp
// ============================================================================
// Apeiron — Curation System (T2-11)
// ============================================================================
//
// Human curation operations over a populated, WRITABLE ArenaSession:
//
//   link / unlink   manual edges (EdgeType::Manual) between two entities
//   link_typed      edge of an explicit EdgeType (CQL `LINK ... TYPE`, T2-15)
//   delete_entity   destroy an entity, sever its edges, rewrite the store
//   set_tags        replace an entity's tag list        (TagRef column)
//   add_note        append a note to an entity's log   (AnnotationRef column)
//   edit_meta       replace an entity's metadata JSON (MetadataRef column)
//
// Declared-effect design (spec v1.1 PRD-04 / EVO-03, wave 15): an op
// commits ONLY what it names. The persisted edge store holds the session's
// COMMITTED relation set (ArenaSession::committed_graph()), never the
// working graph that PREDICT, PATHFIND and the automata mutate.
//   tag / note / edit-meta  write their column + blob, flush; the edge
//                           store is not touched.
//   link / unlink / delete  apply their relation delta to the committed set
//                           and the working graph alike
//                           (ArenaSession::apply_relation_delta), then
//                           publish the committed set
//                           (ArenaSession::persist_committed).
// So a prediction can never reach disk as a side effect of an unrelated
// write; only an explicit ArenaSession::persist_edges() publishes the
// working graph. The store is still rewritten in place (EdgeStore::
// save_graph rewrites the whole region): removals leave no tombstones; the
// human-readable record of what was removed is the provenance log beside
// the arena (below), not the store.
//
// Node-index shift on delete: edge records carry graph-node ids — positions
// in the ascending live-entity list — so destroying an entity shifts
// every higher node id down by one. ArenaSession::forget_entity()
// re-expresses the working graph, the committed set, the entity index and
// the text-entry map in the new indexing BEFORE the store rewrite, so the
// persisted records stay aligned with the entities they were created for.
//
// Provenance log: every successful mutating op appends ONE hand-rolled
// JSON line to `<arena-path>.log` (created on first use):
//
//   {"op":"link","entity":3,"args":{"a":3,"b":7,"weight":1},"timestamp":"2026-12-12T10:00:00Z"}
//
// Fields: "op" (link|unlink|delete|tag|note|edit-meta), "entity" (the
// primary entity id), "args" (op-specific object) and an ISO-8601 UTC
// "timestamp". Key order is fixed by construction (hand-rolled, not a
// library dump, which would sort keys alphabetically).
//
// HNSW after delete (spec v1.1 T15, RET-03): the index has no removal API
// (that would need neighbour rewiring), so delete RETIRES the entity's
// node — a persistent flag in the node's former padding — before the id
// is freed. The node keeps guiding traversal but HNSWIndex::search never
// emits it, and search also skips any node whose entity is not alive, so
// every adapter (aprn query, CQL, C, Python, Rust) excludes deleted rows
// before its top-k cut. The blob vector stays until the arena is rebuilt.
//
// Thread safety: NOT thread-safe (writes into the shared mmap + heap graph).
//
// ============================================================================

#pragma once

#include "apeiron/ArenaSession.hpp"
#include "apeiron/components/Components.hpp"
#include "apeiron/core/Graph.hpp"
#include "apeiron/core/HyperArena.hpp"
#include "apeiron/core/Types.hpp"
#include "apeiron/systems/Assertions.hpp"

#include <cstdint>
#include <expected>
#include <filesystem>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <type_traits>
#include <vector>

namespace apeiron::systems {

// ---- Result type -----------------------------------------------------------

/// Outcome of a curation operation: a human-readable summary on
/// success, or an error message. Errors leave the arena untouched.
using CurationResult = std::expected<std::string, std::string>;

// ---- Curation component columns --------------------------------------------

/// Registered name of the persisted tag-list column.
inline constexpr std::string_view kTagsComponentName = "TagRef";

/// Registered name of the persisted note-log column.
inline constexpr std::string_view kNotesComponentName = "AnnotationRef";

/// Reference to a compact-JSON string array in the blob heap (tags,
/// notes). Same layout family as MetadataRef: offset + length pair.
struct ListRef {
    uint64_t offset = 0;   ///< Blob-heap byte offset of the JSON array
    uint32_t length = 0;    ///< Byte length of the JSON array
    uint32_t _pad   = 0;    ///< Reserved — must be zero
};

static_assert(sizeof(ListRef) == 16, "ListRef must be 16 bytes");
static_assert(std::is_trivially_copyable_v<ListRef>,
              "ListRef must be trivially copyable (mapped component)");

// ---- Relation assertions (spec v1.1 GRA-04) --------------------------------

/// Who asserts a link and why. Every link records one assertion in
/// `<arena>.assertions.jsonl` (see Assertions.hpp); a repeat of the same
/// pair and type adds a second assertion instead of being dropped.
struct AssertOptions {
    std::string actor = "api";      ///< "cli", "cql", "tui", "review", ...
    std::string op = "link";
    /// Caller's operation ID. A retry with the same ID returns the recorded
    /// assertion and changes nothing; the same ID for a different link is
    /// refused.
    std::string op_id;
    std::string rationale;
    std::vector<std::string> evidence;
};

/// The arena's assertion ledger, bound to its identity. Missing file =
/// empty ledger; a foreign or malformed companion is an error.
[[nodiscard]] std::expected<AssertionLedger, std::string>
load_assertions(const ArenaSession& session);

/// The endpoint check the ledger uses for a session: a live entity's
/// incarnation (0 when it has no indexed vector), nullopt when dead.
[[nodiscard]] IncarnationFn session_incarnations(const ArenaSession& session);

/// One relation type on a pair, as the committed graph holds it.
struct PairRelation {
    core::EdgeType type = core::EdgeType::Manual;
    bool  forward = false;          ///< a -> b present
    bool  backward = false;         ///< b -> a present
    bool  visible = false;          ///< The visible relation in either direction
    float weight = 0.0f;            ///< Weight of a present arc (forward first)
    std::vector<uint64_t> assertions;  ///< Contributing active assertion IDs
    bool  unrecorded = false;       ///< Present with no active assertion: origin not recorded
};

/// Everything known about the relations between two entities.
struct PairReport {
    std::vector<PairRelation> relations;   ///< Highest precedence first
    std::vector<Assertion>    history;     ///< Every assertion on the pair, any state
    std::vector<AssertionIssue> issues;    ///< Ledger/store disagreements on the pair
};

/// Relations between `a` and `b` with their contributing assertions.
/// Read-only: works on read-only sessions.
[[nodiscard]] std::expected<PairReport, std::string>
relations_between(const ArenaSession& session, EntityId a, EntityId b);

/// Withdraw one assertion. The relation it supported stays while another
/// active assertion of the same type supports it (its weight becomes the
/// maximum left); otherwise the relation is removed, and the relation
/// underneath it, if any, becomes visible. Persisted and logged.
[[nodiscard]] CurationResult
unlink_assertion(ArenaSession& session, uint64_t id, std::string_view reason = {},
                 std::string_view actor = "api");

// ---- Edge curation ---------------------------------------------------------

/// Add an undirected Manual edge between entities `a` and `b` (both
/// half-edges), persist it, and log the op.
///
/// Every call records one assertion (GRA-04, see AssertOptions): a link
/// on a pair that already holds the Manual relation is a second reason
/// for it, recorded with its own origin, and the relation's weight
/// becomes the maximum of its assertions' weights. length = 1/(1+weight);
/// conductivity starts at 1. A relation present before any assertion was
/// recorded first gets an "unrecorded" placeholder, so withdrawing the new
/// assertion leaves it in place.
[[nodiscard]] CurationResult
link(ArenaSession& session, EntityId a, EntityId b, float weight = 1.0f,
     const AssertOptions& opts = {});

/// Typed counterpart of link() (CQL `LINK a b TYPE name`, T2-15): stores
/// the edge with the RAW EdgeType value `type` instead of Manual. Manual
/// delegates to link() so its provenance line keeps the exact T2-11
/// shape; other known types (Original, HNSW, Hallucinated, Physarum)
/// are stored with that type, weight `weight`, length 1/(1+weight),
/// persisted, and logged with an extra `"type"` field.
[[nodiscard]] CurationResult
link_typed(ArenaSession& session, EntityId a, EntityId b,
           float weight, uint8_t type, const AssertOptions& opts = {});

/// Sever every half-edge between entities `a` and `b` (ALL types, both
/// directions), withdraw every active assertion on the pair, persist, and
/// log the op. A missing edge is reported as success with "nothing changed".
[[nodiscard]] CurationResult
unlink(ArenaSession& session, EntityId a, EntityId b);

/// Remove only the `type` relation between `a` and `b`, both directions
/// (spec GRA-04: a curated link and a proximity edge are independently
/// removable; conformance review 7fea3c6, finding 07). A relation of
/// another type on the pair stays, and the highest-precedence one left
/// becomes visible. Every active assertion of that type on the pair is
/// withdrawn. Persisted and logged with a "type" field; a missing
/// relation is success with "nothing changed".
[[nodiscard]] CurationResult
unlink_relation(ArenaSession& session, EntityId a, EntityId b, uint8_t type);

/// Set the weight of the `type` relation between `a` and `b` (both
/// directions; length 1/(1+weight)), leaving every other relation on the
/// pair alone. Refused before any change when the weight is not positive
/// and finite or the relation is not present in both directions.
/// Persisted and logged as op "reweight". The TUI edge editor uses it.
[[nodiscard]] CurationResult
set_relation_weight(ArenaSession& session, EntityId a, EntityId b, uint8_t type,
                    float weight);

// ---- Entity deletion --------------------------------------------------------

/// Destroy entity `id`: sever every half-edge that touches it, clear its
/// curation component references (so a recycled id inherits nothing),
/// destroy it, re-express the session in the new node indexing
/// (ArenaSession::forget_entity), rewrite the edge store, flush, and
/// log the op.
///
/// The heap graph, entity index and text map are rebuilt in the new
/// indexing, so the SAME session may take further curation ops safely.
/// The dead entity's HNSW slot stays (see the file header for the
/// staleness caveat).
[[nodiscard]] CurationResult
delete_entity(ArenaSession& session, EntityId id);

// ---- Source retraction (spec Part 10) ----------------------------------------

/// What depends on one source: the reverse dependency index of spec
/// Part 10, "Forgetting without rewriting history". The source is named by
/// its stream digest or its revision (64 hex); its passages are the live
/// entities whose latest lineage names it.
struct SourceDependents {
    std::string source;                        ///< As given
    std::vector<EntityId> passages;            ///< Ascending
    uint64_t relations = 0;                    ///< Committed half-edges touching them
    std::vector<uint64_t> assertions;          ///< Active, touching a passage
    /// Accepted proposals whose endpoint or recorded witness is a passage
    /// (their acceptance loses a root).
    std::vector<std::string> proposals;
};

[[nodiscard]] std::expected<SourceDependents, std::string>
source_dependents(const ArenaSession& session, std::string_view source);

/// Retract a source: delete every passage it supplied (delete_entity, so
/// their relations go, their assertions are retired and the acceptances
/// that relied on them are suspended). Recorded decisions, including
/// rejections, stay in their ledgers, so a later scan cannot re-propose a
/// dismissed pair under an unchanged lineage. Returns the dependents found
/// before the retraction.
[[nodiscard]] std::expected<SourceDependents, std::string>
retract_source(ArenaSession& session, std::string_view source);

// ---- Tags ------------------------------------------------------------------

/// Replace entity `id`'s tag list with `tags` (stored as one compact
/// JSON array blob), persist, and log the op.
[[nodiscard]] CurationResult
set_tags(ArenaSession& session, EntityId id,
        std::span<const std::string> tags);

/// Entity `id`'s current tags, in stored order (empty when none).
/// Read-only helper: works on read-only sessions too.
[[nodiscard]] std::vector<std::string>
get_tags(const ArenaSession& session, EntityId id);

// ---- Notes -----------------------------------------------------------------

/// Append `text` to entity `id`'s note log (a compact JSON array blob,
/// re-serialized on every append — the blob heap is append-only, so
/// superseded note blobs remain unreachable garbage, exactly like replaced
/// metadata), persist, and log the op.
[[nodiscard]] CurationResult
add_note(ArenaSession& session, EntityId id, const std::string& text);

/// Entity `id`'s notes, in append order (empty when none).
/// Read-only helper: works on read-only sessions too.
[[nodiscard]] std::vector<std::string>
get_notes(const ArenaSession& session, EntityId id);

// ---- Metadata ---------------------------------------------------------------

/// Replace entity `id`'s metadata blob with `json` (must parse as a
/// JSON object; it is re-serialized compact), persist, and log the op.
/// Reuses the ingestion MetadataRef column (ensure_metadata_component).
[[nodiscard]] CurationResult
edit_meta(ArenaSession& session, EntityId id, const std::string& json);

/// Entity `id`'s current metadata JSON (compact), or std::nullopt when
/// the entity has no MetadataRef or the column is absent. Read-only
/// helper: works on read-only sessions too.
[[nodiscard]] std::optional<std::string>
read_meta(const ArenaSession& session, EntityId id);

// ---- Provenance log ---------------------------------------------------------

/// Path of the provenance log beside an arena: `<arena-path>.log`.
[[nodiscard]] std::filesystem::path
provenance_log_path(const std::filesystem::path& arena_path);

/// Append one hand-rolled JSONL line to the provenance log of the arena
/// at `arena_path` (creating the file when absent). `args_json` must
/// already be a JSON object body (`{"a":1}`); empty means `{}`.
/// Returns false when the file cannot be opened for appending.
[[nodiscard]] bool
append_provenance_line(const std::filesystem::path& arena_path,
                       std::string_view op, EntityId entity,
                       std::string_view args_json);

} // namespace apeiron::systems
