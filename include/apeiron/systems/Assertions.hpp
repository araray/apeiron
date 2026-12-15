// include/apeiron/systems/Assertions.hpp
// ============================================================================
// Apeiron — Relation assertion records (spec v1.1 GRA-04, GRA-01)
// ============================================================================
//
// The traversal graph holds one relation per (directed pair, type): a
// projection. Behind a curated relation there can be several independent
// reasons to connect the pair — two reviewers, an import and a manual
// link — each with its own origin and its own fate. GRA-04 keys a source
// relation by (stable endpoints, direction, type, assertion ID); this file
// keeps those assertions.
//
// Storage: an append-only companion `<arena>.assertions.jsonl` beside the
// arena (the S1/S2 rule: stable keys live in a companion bound to the
// arena; a lost companion leaves the v1 file inspectable). Line 1 binds
// the file to the arena's identity (superblock arena_id):
//
//   {"kind":"header","format":"aprn/assertions/1","arena":"<32 hex>"}
//
// then one event per line, in order:
//
//   {"kind":"assert","id":N,"src":E,"src_inc":I,"dst":E,"dst_inc":I,
//    "type":"Manual","symmetric":true,"weight":w,"actor":"cli",
//    "op":"link","op_id":"...","rationale":"...","evidence":["..."],
//    "at":"2026-12-14T10:00:00Z","origin":"recorded"}
//   {"kind":"revise","id":N,"weight":w,"actor":...,"op_id":...,"at":...}
//   {"kind":"end","id":N,"state":"withdrawn"|"retired","reason":"...",
//    "actor":...,"op_id":...,"at":...}
//
// `origin` is "recorded" for an assertion made through this ledger, and
// "unrecorded" for the placeholder written when a relation that predates
// the ledger is first touched: the relation existed, nobody recorded why,
// and the ledger says so instead of inventing an origin (GRA-04: "a
// reimport cannot recreate missing origin or approval from the winning
// type"). An unrecorded assertion can be withdrawn like any other.
//
// Aggregation policy (GRA-04): the relation (pair, type) is present in the
// graph while at least one of its assertions is active; its weight is the
// maximum active weight (Part 08, "maximum affinity per endpoint pair").
// The contributing IDs are returned with the relation. Withdrawing one
// assertion leaves the others, and the relation, standing.
//
// Consistency with the edge store: the store says whether a relation is
// present, the ledger says why. A link appends its assertion before the
// store is published (a failed publish appends an `end`); an unlink
// publishes first and then appends the `end`. A crash between the two
// leaves an active assertion whose relation is absent: check() reports it
// as unmaterialized and it does not count as a contributor.
//
// Endpoint identity: an assertion names each endpoint as (entity,
// incarnation). When the entity is deleted its assertions are retired;
// when the id is recycled the incarnation differs and the old assertions
// never attach to the new row.
//
// Thread safety: NOT thread-safe. Writers hold the arena's writer lock.
//
// ============================================================================

#pragma once

#include "apeiron/core/Graph.hpp"
#include "apeiron/core/Types.hpp"

#include <cstdint>
#include <expected>
#include <filesystem>
#include <functional>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace apeiron::systems {

/// Format tag of the companion's header line.
inline constexpr std::string_view kAssertionFormat = "aprn/assertions/1";

/// Lifecycle of one assertion.
enum class AssertionState : uint8_t {
    Active,     ///< Supports its relation
    Withdrawn,  ///< Removed by a curator (UNLINK, review withdrawal)
    Retired,    ///< An endpoint was deleted
};

[[nodiscard]] const char* assertion_state_name(AssertionState s) noexcept;

/// One assertion: a reason to connect a pair with a relation type.
struct Assertion {
    uint64_t       id = 0;            ///< Ledger-unique, assigned on record
    EntityId       src = kInvalidEntity;
    uint32_t       src_inc = 0;       ///< Incarnation of src when asserted
    EntityId       dst = kInvalidEntity;
    uint32_t       dst_inc = 0;
    core::EdgeType type = core::EdgeType::Manual;
    bool           symmetric = true;  ///< Both arcs (an undirected link)
    float          weight = 1.0f;
    bool           recorded = true;   ///< false: placeholder for an unrecorded origin
    std::string    actor;             ///< Who asserted ("cli", "cql", "review", ...)
    std::string    op;                ///< Operation ("link", "import", "accept", ...)
    std::string    op_id;             ///< Caller's operation ID (idempotency), may be empty
    std::string    rationale;
    std::vector<std::string> evidence;  ///< Supporting keys (passages, decisions)
    std::string    at;                ///< ISO-8601 UTC
    AssertionState state = AssertionState::Active;
    std::string    ended_at, end_reason, ended_by;
    uint32_t       revisions = 0;     ///< Weight revisions applied

    /// Stable key "assertion:<64 hex>" over (arena, id, endpoints, type).
    [[nodiscard]] std::string key(std::string_view arena_id_hex) const;

    /// True when the assertion is about the unordered (or, when directed,
    /// ordered) pair (a, b) with relation type `t`.
    [[nodiscard]] bool about(EntityId a, EntityId b, core::EdgeType t) const noexcept;
};

/// Endpoint check: the current incarnation of a live entity, or nullopt.
using IncarnationFn = std::function<std::optional<uint32_t>(EntityId)>;

/// One problem found by AssertionLedger::check().
struct AssertionIssue {
    uint64_t    id = 0;
    std::string kind;    ///< "unmaterialized", "stale-endpoint", "unbacked-withdrawal"
    std::string detail;
};

/// The assertion companion of one arena.
class AssertionLedger {
public:
    /// `<arena>.assertions.jsonl`.
    [[nodiscard]] static std::filesystem::path path_for(const std::filesystem::path& arena);

    /// Load the companion of `arena`. A missing file is an empty ledger
    /// bound to `arena_id_hex`. A file bound to another arena, or a line
    /// that does not parse, is an error: nothing is guessed.
    [[nodiscard]] static std::expected<AssertionLedger, std::string>
    load(const std::filesystem::path& arena, std::string_view arena_id_hex);

    /// Every assertion ever recorded, ascending id.
    [[nodiscard]] const std::vector<Assertion>& all() const noexcept { return items_; }

    [[nodiscard]] const Assertion* find(uint64_t id) const noexcept;

    /// The assertion recorded under a caller operation ID, if any.
    [[nodiscard]] const Assertion* find_op(std::string_view op_id) const noexcept;

    /// Active assertions about (a, b, t) whose endpoints are still the
    /// rows they named (`inc`), ascending id.
    [[nodiscard]] std::vector<const Assertion*>
    active(EntityId a, EntityId b, core::EdgeType t, const IncarnationFn& inc) const;

    /// Active assertions touching the pair (a, b), any type.
    [[nodiscard]] std::vector<const Assertion*>
    active_on_pair(EntityId a, EntityId b, const IncarnationFn& inc) const;

    /// Every assertion about the pair, any state (history), ascending id.
    [[nodiscard]] std::vector<const Assertion*> history(EntityId a, EntityId b) const;

    /// Active assertions with `e` as an endpoint (the current row).
    [[nodiscard]] std::vector<const Assertion*> active_touching(EntityId e,
                                                                const IncarnationFn& inc) const;

    /// Number of active assertions (any endpoint state).
    [[nodiscard]] std::size_t active_count() const noexcept;

    // -- Appending (each call appends and syncs one line) -------------------

    /// Record `a` (its id is assigned here). Returns the new id.
    [[nodiscard]] std::expected<uint64_t, std::string> record(Assertion a);

    /// Change an active assertion's weight (a new version, not an overwrite).
    [[nodiscard]] std::expected<void, std::string>
    revise(uint64_t id, float weight, std::string_view actor, std::string_view op_id);

    /// End an active assertion as Withdrawn or Retired.
    [[nodiscard]] std::expected<void, std::string>
    end(uint64_t id, AssertionState state, std::string_view reason, std::string_view actor,
        std::string_view op_id);

    /// Compare the ledger with a committed graph: active assertions whose
    /// relation is absent (unmaterialized) or whose endpoint row is gone or
    /// recycled (stale-endpoint). `node_of` maps a live entity to its node.
    [[nodiscard]] std::vector<AssertionIssue>
    check(const core::Graph& committed, const IncarnationFn& inc,
          const std::function<std::optional<uint32_t>(EntityId)>& node_of) const;

    /// Arena identity the file is bound to (32 hex).
    [[nodiscard]] const std::string& arena_id() const noexcept { return arena_id_; }

    [[nodiscard]] const std::filesystem::path& path() const noexcept { return path_; }

    /// Write a new companion at `dst_arena` holding this ledger's events
    /// for the assertions `keep` accepts, with endpoints remapped by
    /// `remap` (entity, incarnation → new entity, new incarnation; nullopt
    /// drops the assertion). Used by `aprn compact`. Returns the number kept.
    [[nodiscard]] std::expected<std::size_t, std::string> copy_to(
        const std::filesystem::path& dst_arena, std::string_view dst_arena_id,
        const std::function<std::optional<std::pair<EntityId, uint32_t>>(EntityId, uint32_t)>&
            remap) const;

private:
    std::expected<void, std::string> append_line(const std::string& line);
    void apply_event(const std::string& line);

    std::filesystem::path  path_;
    std::string            arena_id_;
    std::vector<Assertion> items_;   ///< index = id - 1
    bool                   header_written_ = false;
};

/// The relation weight the aggregation policy gives a set of active
/// assertions: the maximum weight (Part 08). 0 when empty.
[[nodiscard]] float aggregate_weight(const std::vector<const Assertion*>& active) noexcept;

/// Short JSON of one assertion (for CLI and CQL output).
[[nodiscard]] std::string assertion_json(const Assertion& a, std::string_view arena_id_hex);

} // namespace apeiron::systems
