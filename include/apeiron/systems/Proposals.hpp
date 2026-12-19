// include/apeiron/systems/Proposals.hpp
// ============================================================================
// Apeiron — Proposal sets and review decisions (spec v1.1 Part 10, EVO-01/02)
// ============================================================================
//
// Two of the four stores of Part 10 live in one append-only companion,
// `<arena>.proposals.jsonl`, bound to the arena identity like the
// assertion ledger:
//
//   P  immutable scored proposal sets. A set is what one prediction over
//      the committed evidence (B) produced: method, universe, parameters,
//      the parent it read (projection digest, generation) and its ranked
//      proposals with endpoints and witnesses as entity@incarnation. Its id
//      is the digest of that content, so the same request over the same
//      evidence names the same set ("pset:<16 hex>") and is stored once.
//   A  decisions: transitions of one proposal through
//
//        proposed ─▶ in_review ─▶ accepted ─▶ suspended ─▶ in_review
//           │            │           │  ╲                  ╲
//           ▼            ▼           ▼   ▶ revoked          ▶ revoked
//        expired      rejected    expired
//
//      Each event carries actor, operation id, the revision it expected,
//      time, rationale and evidence. A stale expected revision is refused;
//      a repeated operation id returns the recorded decision.
//
// Nothing here writes the graph. An accepted proposal is not a relation of
// the baseline; it supports no later prediction (predictions read B).
//
// Grants (ID-03): an acceptance names what it authorizes, each separately:
//   navigate  shown as a reviewed association (the EVO-02 overlay) and
//             applied by APPLY accepted
//   rank      a ranking feature: support in rerank=approved
//   assert    displayed as a reviewed assertion (aprn relations); needs the
//             reviewer's own evidence, because the witness paths that make
//             two passages worth reading together cannot establish that one
//             entails the other
// Granting one grants none of the others. An acceptance recorded before
// grants existed reads as navigate, which is what acceptance meant then.
// Showing accepted associations is bounded by the EVO-02 budget
// (select_overlay), and a branch may apply them (store X).
//
// Independent roots: each proposal lists the evidence families of its
// internal witness rows (Families.hpp), leaving out the endpoints' own
// families and rows of unknown provenance. A copied source joins the family
// of its original, so it may raise a score (more paths) but never adds a
// root. A proposal without roots is ineligible for automatic use.
//
// Lineage and negative decisions: a proposal's lineage is its endpoints and
// its roots. When a new set would re-propose a
// pair that already has a standing decision under the same lineage
// (in review, accepted, rejected or suspended) it is held back, naming that
// proposal and its state: the reviewer has seen this evidence. With
// different lineage (a new independent root), or after a revocation or expiry, it is
// proposed again and names the latest decided proposal of the pair as
// `prior`; the old decision stays intact. Held-back pairs depend on the
// decisions recorded so far, so after a decision the same request yields a
// different set (its digest covers what it proposes).
//
// Roots: a decision depends on its endpoints and witnesses (up to
// kProposalWitnesses strongest paths are recorded). When an endpoint is
// deleted or recycled, the pair becomes related in the baseline, or no
// recorded witness path is left whole (every entity alive at its
// incarnation, every step still evidence), reconcile() suspends the
// acceptance (actor "system") until it is reviewed again. If the scan
// counted more paths than it recorded, the pair is recomputed under the
// set's method first: a positive score means unrecorded paths remain.
//
// ============================================================================

#pragma once

#include "apeiron/core/Graph.hpp"
#include "apeiron/systems/Assertions.hpp"
#include "apeiron/systems/LinkScores.hpp"
#include "apeiron/core/Types.hpp"

#include <cstdint>
#include <expected>
#include <filesystem>
#include <map>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace apeiron {
class ArenaSession;
}

namespace apeiron::systems {

/// Format 2 adds roots (evidence families) and derives lineage from them;
/// a format-1 companion, written only by development builds before roots,
/// is refused with that explanation.
inline constexpr std::string_view kProposalFormat = "aprn/proposals/2";

/// Witness paths recorded per proposal at least (the roots of a decision).
inline constexpr uint32_t kProposalWitnesses = 32;

enum class ProposalState : uint8_t {
    Proposed, InReview, Accepted, Rejected, Suspended, Revoked, Expired,
};

[[nodiscard]] const char* proposal_state_name(ProposalState s) noexcept;
[[nodiscard]] std::optional<ProposalState> parse_proposal_state(std::string_view s) noexcept;

/// Whether the state machine allows `from` → `to`.
[[nodiscard]] bool proposal_transition_allowed(ProposalState from, ProposalState to) noexcept;

/// An entity as a proposal refers to it.
struct EntityRef {
    EntityId entity = 0;
    uint32_t inc = 0;
    auto operator<=>(const EntityRef&) const = default;
};

/// ID-03 grants of an acceptance (a bit set).
enum ProposalGrant : uint8_t { kGrantNavigate = 1, kGrantRank = 2, kGrantAssert = 4 };
inline constexpr uint8_t kGrantAll = kGrantNavigate | kGrantRank | kGrantAssert;

/// "navigate,rank,assert" order; empty for none.
[[nodiscard]] std::string grant_names(uint8_t grants);
/// Comma-separated names; nullopt on an unknown or empty name.
[[nodiscard]] std::optional<uint8_t> parse_grants(std::string_view text);

struct Decision {
    ProposalState to = ProposalState::Proposed;
    uint8_t     grants = 0;       ///< Accepted: what it authorizes (ID-03); 0 otherwise
    uint32_t    revision = 0;     ///< Revision this event created
    std::string actor;
    std::string op_id;
    std::string rationale;
    std::vector<std::string> evidence;
    std::string valid_until;      ///< Accepted: ISO-8601 UTC, empty = open
    std::string at;
};

struct Proposal {
    std::string id;               ///< "<set id>/<rank>"
    uint32_t    rank = 0;         ///< 1-based within its set
    EntityRef   a, b;             ///< a.entity < b.entity
    double      score = 0.0;
    uint64_t    paths = 0;
    uint32_t    internal = 0;
    std::vector<std::vector<EntityRef>> witnesses;
    /// Independent roots: the evidence families (Families.hpp) of the
    /// internal witness rows, other than the endpoints' own families,
    /// sorted and distinct. Rows of unknown provenance add none.
    std::vector<std::string> roots;
    uint32_t    unknown_witnesses = 0;  ///< Internal witness rows without provenance
    std::string lineage;          ///< Digest of the endpoints and the roots
    std::string prior;            ///< Latest decided proposal of the pair this one follows

    /// Eligible for automatic use only with an independent root; review
    /// may still accept it.
    [[nodiscard]] bool eligible() const noexcept { return !roots.empty(); }
    // Review state (from the decision events)
    ProposalState state = ProposalState::Proposed;
    uint32_t    revision = 0;     ///< Number of decision events
    std::vector<Decision> history;
};

struct HeldBack {
    EntityRef a, b;
    double score = 0.0;
    std::string because;          ///< The decided proposal with this lineage
    std::string state;            ///< Its state when this set was recorded
};

struct ProposalSet {
    std::string id;               ///< "pset:<16 hex>"
    std::string digest;           ///< Full sha256 of the canonical content
    std::string method;
    std::string universe;
    double      threshold = 0.0;
    uint32_t    max = 0;
    std::string status;           ///< complete | partial
    std::string projection;       ///< Digest of the evidence it read (B)
    uint64_t    generation = 0;   ///< Arena generation at the time
    uint64_t    candidates = 0;
    std::string expires;          ///< Proposed proposals expire then; empty = never
    std::string actor;
    std::string op_id;
    std::string at;
    std::vector<Proposal> proposals;
    std::vector<HeldBack> held_back;

    /// The scan that produced the set (LNK-01, LNK-02), reported with it
    /// and neither digested nor stored: a set read back has zeros here.
    struct Scan {
        uint64_t eligible = 0;          ///< Evaluated candidates at or above the threshold
        uint64_t incomplete_pairs = 0;  ///< Families above the per-pair path cap
        uint64_t wedge_estimate = 0;    ///< Σ_z C(d_z, 2)
        uint64_t l3_estimate = 0;       ///< Σ_(a,b) (d_a − 1)(d_b − 1)
        uint32_t next_source = 0;       ///< Partial: the first row not examined
        uint64_t max_work = 0;          ///< The bound in force (kUnlimitedWork: none)
    } scan;
};

/// The P and A stores of one arena.
class ProposalStore {
public:
    [[nodiscard]] static std::filesystem::path path_for(const std::filesystem::path& arena);

    /// Missing file: an empty store. A foreign arena or a damaged line is an error.
    [[nodiscard]] static std::expected<ProposalStore, std::string>
    load(const std::filesystem::path& arena, std::string_view arena_id_hex);

    [[nodiscard]] const std::vector<ProposalSet>& sets() const noexcept { return sets_; }
    [[nodiscard]] const ProposalSet* find_set(std::string_view id) const noexcept;
    [[nodiscard]] const Proposal* find(std::string_view proposal_id) const noexcept;
    [[nodiscard]] const ProposalSet* set_of(std::string_view proposal_id) const noexcept;

    /// The state at `now` (ISO-8601 UTC): an accepted proposal past its
    /// valid_until, or a proposed one past its set's expiry, reads Expired.
    [[nodiscard]] ProposalState effective_state(const Proposal& p, std::string_view now) const;

    /// Store a set; returns its id. An identical set already stored is not
    /// written again (`*existed` set true). Held-back and prior links are
    /// resolved here from the decisions so far.
    /// What record_set does before writing: hold back pairs with a standing
    /// decision on the same lineage, link the prior, rank, digest and name
    /// the set and its proposals. Writes nothing.
    void prepare_set(ProposalSet& set) const;
    [[nodiscard]] std::expected<std::string, std::string> record_set(ProposalSet set,
                                                                     bool* existed = nullptr);

    struct Transition {
        ProposalState to = ProposalState::InReview;
        std::string actor = "api";
        std::string op_id;
        std::optional<uint32_t> expected_revision;   ///< Absent: the current one
        std::string rationale;
        std::vector<std::string> evidence;
        std::string valid_until;
        std::string now;                              ///< Empty: the clock
        /// Accepting: the grants; 0 means navigate. Refused on any other
        /// transition. assert needs evidence.
        uint8_t grants = 0;
    };

    /// The grants in force: those of the latest acceptance while the
    /// proposal is (effectively) accepted, else 0.
    [[nodiscard]] uint8_t grants(const Proposal& p, std::string_view now) const;

    /// Append one decision. Checks the state machine (against the
    /// effective state), the expected revision and the operation id.
    /// Accept, reject and revoke need a rationale.
    [[nodiscard]] std::expected<Decision, std::string> decide(std::string_view proposal_id,
                                                              const Transition& t);

private:
    std::expected<void, std::string> append_line(const std::string& line);
    void apply_line(const std::string& line);
    Proposal* find_mut(std::string_view proposal_id) noexcept;

    std::filesystem::path path_;
    std::string arena_id_;
    bool header_written_ = false;
    std::vector<ProposalSet> sets_;
    std::map<std::string, std::string, std::less<>> op_index_;   ///< op_id → proposal id
};

/// Canonical sha256 hex of a set's content (method, parameters, parent
/// projection, proposals); actor, time and generation are not part of it.
[[nodiscard]] std::string proposal_set_digest(const ProposalSet& s);

/// Digest of a proposal's lineage: endpoints and witness internals.
[[nodiscard]] std::string proposal_lineage(const EntityRef& a, const EntityRef& b,
                                           const std::vector<std::string>& roots);

// ---- EVO-02 bounded feedback ---------------------------------------------------

struct OverlayCandidate {
    uint32_t u = 0, v = 0;        ///< Graph nodes
    double   utility = 0.0;
    uint64_t key = 0;             ///< Stable tie-break
    std::string id;               ///< Caller's label (proposal id)
};

struct OverlayDisposition {
    OverlayCandidate candidate;
    bool admitted = false;
    std::string reason;           ///< Why not: "pair in baseline", "node 4 at cap 1", ...
};

struct OverlayBudget {
    uint64_t global = 0;          ///< B_g
    uint64_t edges = 0;           ///< m (undirected baseline edges)
    uint64_t nodes = 0;
};

/// B_g = min(B_abs, ⌊0.05 m⌋, C(n,2) − m) over the undirected baseline.
[[nodiscard]] OverlayBudget overlay_budget(const core::Graph& baseline, uint64_t absolute);

/// Per-node cap min(4, ⌈0.1 d_B(u)⌉); zero degree gives zero.
[[nodiscard]] uint32_t overlay_node_cap(uint32_t degree) noexcept;

/// The greedy selector: by decreasing utility then key, admit a new pair
/// while both endpoints and the global budget have room. A disposition for
/// every candidate, in selection order.
[[nodiscard]] std::vector<OverlayDisposition>
select_overlay(const core::Graph& baseline, std::vector<OverlayCandidate> candidates,
               uint64_t absolute);

// ---- Session operations --------------------------------------------------------

[[nodiscard]] std::expected<ProposalStore, std::string> load_proposals(const ArenaSession& s);

/// Digest of the committed evidence projection: every non-predicted
/// relation between live rows, by entity@incarnation and type.
[[nodiscard]] std::string projection_digest(const ArenaSession& s);

struct ProposeOptions {
    LinkScoreConfig score{};
    std::string actor = "api";
    std::string op_id;
    std::string expires;          ///< ISO-8601 UTC; empty = never
};

struct ProposeReport {
    std::string set_id;
    bool existed = false;
    const ProposalSet* set = nullptr;   ///< Points into `store`
    ProposalStore store;
};

/// Score the committed evidence (B) into an unnamed proposal set: what
/// propose() records, before ProposalStore::prepare_set. Writes nothing.
[[nodiscard]] std::expected<ProposalSet, std::string> score_proposal_set(const ArenaSession& s,
                                                                         const ProposeOptions& opt);

/// Score the committed evidence (B) and record the proposal set. Reads
/// nothing a session predicted and writes no relation.
[[nodiscard]] std::expected<ProposeReport, std::string> propose(const ArenaSession& s,
                                                                const ProposeOptions& opt);

/// Review one proposal. Accepting (or returning a suspended proposal to
/// review) checks its roots now: endpoints alive at their incarnation, the
/// pair not already related in the baseline, and at least one witness
/// path whose relations are all still in the baseline.
[[nodiscard]] std::expected<Decision, std::string> review(const ArenaSession& s,
                                                          std::string_view proposal_id,
                                                          const ProposalStore::Transition& t);

struct RootIssue {
    std::string proposal;
    std::string reason;
};

/// Roots of every accepted proposal; with `apply`, suspend those that
/// lost them (actor "system"). Returns the affected proposals.
[[nodiscard]] std::expected<std::vector<RootIssue>, std::string>
reconcile(const ArenaSession& s, bool apply, std::string_view now = {});

/// Accepted, unexpired proposals through the EVO-02 selector, on the
/// committed baseline.
[[nodiscard]] std::expected<std::vector<OverlayDisposition>, std::string>
accepted_overlay(const ArenaSession& s, uint64_t absolute, std::string_view now = {});

/// ID-03: the entity pairs (a < b) whose acceptance grants rank at `now`,
/// while both endpoints are still the rows that were accepted (same
/// incarnation): a deleted or recycled endpoint drops its pair.
[[nodiscard]] std::vector<std::pair<EntityId, EntityId>>
rank_granted_pairs(const ProposalStore& store, const IncarnationFn& incarnation, std::string_view now);

/// One rank grant and when it was last validated: the time of the latest
/// acceptance of the pair, which a fresh review resets (spec Part 10,
/// "Forgetting without rewriting history").
struct RankGrant {
    EntityId a = kInvalidEntity, b = kInvalidEntity;  ///< a < b
    std::string validated_at;                          ///< ISO-8601 UTC
};
[[nodiscard]] std::vector<RankGrant>
rank_grants(const ProposalStore& store, const IncarnationFn& incarnation, std::string_view now);

/// Spec Part 10: the retrieval weight of a temporary association,
/// w = 2^(−max(0, age)/H), age and half-life H in the same units. Reading
/// or retrieving it does not refresh it. H must be positive and finite.
[[nodiscard]] double retrieval_weight(double age, double half_life) noexcept;

/// JSON object for one proposal (with its state at `now`).
[[nodiscard]] std::string proposal_json(const ProposalStore& store, const Proposal& p,
                                        std::string_view now);

/// Current UTC time, ISO-8601 with seconds.
[[nodiscard]] std::string utc_now();

}  // namespace apeiron::systems
