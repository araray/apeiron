// include/apeiron/systems/Branches.hpp
// ============================================================================
// Apeiron — Branches and the experiment record X (spec v1.1 Part 14,
// EXP-01, EVO-03; S2 transient experiments)
// ============================================================================
//
// An Experiment pins the committed evidence of a session (the baseline B)
// and holds named branches over it. A branch is a named view: the pinned
// baseline plus an immutable ordered list of operations, and a head. Every
// operation is resolved when it is recorded (which relations it added or
// hid), so replaying a head is deterministic and never re-reads a changed
// arena. Nothing here writes the arena: X can change a traversal and P can
// be shown, neither changes B (spec Part 10).
//
//   fork     new name at an existing head; the child shares the parent's
//            operations up to that head and cannot undo past them
//   use      selects the active branch
//   apply    adds a bounded selection of proposals to the active branch as
//            inferred overlay links (type Hallucinated, weight 1, length
//            0.5), from a complete proposal set scored on this baseline, or
//            from the accepted proposals of the store; every candidate
//            examined is accepted or skipped with a reason, under the EVO-02
//            budget of the baseline
//   exclude  masks an edge (all relations of an entity pair, or one
//            relation by its 16-hex key), a passage (entity id or passage
//            key) or an evidence family in the active branch, and hides
//            the overlay links that depended on it (their missing roots are
//            listed). mode=recompute (passage or family) also re-derives the
//            geometric neighbourhood of the rows that lost a k-NN relation,
//            by exact search over the remaining rows, at a declared cost
//   undo     moves the head to the previous one; redo moves it forward
//            until a divergent edit; neither erases the record
//   compare  typed differences between two heads: relations added and
//            removed by logical key and disposition, counts, and with a
//            reference pair the shortest routes and their source coverage
//   save     writes the experiment record of a branch to a new file
//   restore  reopens a saved record as a new branch (S3 durable experiments):
//            on the baseline it was saved from, the recorded operations are
//            rebuilt, every operation digest and the head are recomputed
//            and must equal the record's, and the source witnesses the
//            operations touched are listed. On another baseline, or from a
//            record without replay fields, it is refused as
//            replay_unavailable, naming the missing prerequisites (the
//            record stays readable for inspection: read_experiment)
//   discard  drops a branch; the active branch falls back to base
//
// `base` is reserved and read-only. A no-op apply or exclude records no
// operation and creates no undo entry. Heads are content digests chained
// from the baseline's, so equal views have equal heads.
//
// When the session's committed evidence changes, sync() pins the new
// baseline. Branches forked from the old one keep reading their own pinned
// copy, coherently; any write to them fails with stale_parent.
//
// ============================================================================

#pragma once

#include "apeiron/core/Graph.hpp"
#include "apeiron/core/Types.hpp"
#include "apeiron/systems/Families.hpp"
#include "apeiron/systems/Proposals.hpp"
#include "apeiron/systems/Routes.hpp"

#include <cstdint>
#include <expected>
#include <filesystem>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace apeiron {
class ArenaSession;
}

namespace apeiron::systems {

inline constexpr std::string_view kBaseBranch = "base";
inline constexpr std::string_view kExperimentFormat = "aprn/experiment/1";
/// Marks a record that carries everything a replay needs (incarnations,
/// witness paths, relation weights and lengths).
inline constexpr std::string_view kExperimentReplay = "aprn/experiment-replay/1";

struct BranchError {
    /// unknown_branch, branch_exists, invalid_name, immutable_baseline,
    /// stale_parent, parent_mismatch, incomplete_set, invalid_target,
    /// invalid_option, limit, nothing_to_undo, nothing_to_redo, op_conflict,
    /// destination_exists, io
    std::string code;
    std::string message;
};

template <typename T>
using BranchResult = std::expected<T, BranchError>;

enum class ExcludeKind : uint8_t { Edge, Passage, Family };
enum class ExcludeMode : uint8_t { Mask, Recompute };

[[nodiscard]] const char* exclude_kind_name(ExcludeKind k) noexcept;
[[nodiscard]] std::optional<ExcludeKind> parse_exclude_kind(std::string_view s) noexcept;
[[nodiscard]] const char* exclude_mode_name(ExcludeMode m) noexcept;
[[nodiscard]] std::optional<ExcludeMode> parse_exclude_mode(std::string_view s) noexcept;

/// One relation of a view, in baseline node numbering.
struct ViewRelation {
    uint32_t u = 0, v = 0;
    core::EdgeType type = core::EdgeType::Original;
    float weight = 1.0f, length = 1.0f;
    bool  symmetric = true;
};

/// An inferred link an apply added.
struct OverlayLink {
    uint32_t    u = 0, v = 0;
    EntityRef   a, b;
    std::string proposal;   ///< Proposal id
    double      score = 0.0;
    std::vector<std::vector<EntityRef>> witnesses;
    std::vector<std::string> roots;
};

/// A resolved, immutable branch operation.
struct BranchOp {
    enum class Kind : uint8_t { Apply, Exclude };
    Kind        kind = Kind::Apply;
    std::string op_id;
    std::string at;
    std::string digest;     ///< Of the resolved content
    // Apply
    std::string source;     ///< Proposal set id, or "accepted"
    std::string source_digest;
    uint32_t    max = 0;
    uint64_t    budget = 0;
    std::vector<OverlayLink> added;
    // Exclude
    ExcludeKind exclude_kind = ExcludeKind::Edge;
    ExcludeMode mode = ExcludeMode::Mask;
    std::string target;
    std::vector<uint32_t> rows_masked;
    std::vector<ViewRelation> removed;      ///< Evidence relations hidden
    std::vector<std::string> overlay_hidden; ///< Proposal ids of overlay links hidden
    std::vector<ViewRelation> recomputed;   ///< Geometric relations re-derived
    uint32_t    graph_k = 0;
    uint64_t    distance_evaluations = 0;
};

struct ApplyOptions {
    uint32_t max = 1;
    /// Only this pair (entity ids, either order).
    std::optional<std::pair<EntityId, EntityId>> edge;
    uint64_t budget = 64;   ///< B_abs of the EVO-02 budget
    std::string op_id;
};

struct Skipped {
    std::string proposal;
    std::string reason;
};

struct ApplyReport {
    std::string branch;
    std::string head;
    std::vector<std::string> accepted;   ///< Proposal ids added, in order
    std::vector<Skipped> skipped;        ///< Examined and not added
    uint64_t not_examined = 0;           ///< Left after max was reached
    uint64_t budget = 0;                 ///< The baseline's overlay budget
    uint64_t overlay = 0;                ///< Overlay links in the view now
    bool noop = false;
};

struct ExcludeOptions {
    ExcludeMode mode = ExcludeMode::Mask;
    /// Recompute: distance evaluations allowed (0 = unlimited). The cost
    /// is declared before any work and refused when above.
    uint64_t max_work = 0;
    std::string op_id;
};

struct ExcludeReport {
    std::string branch;
    std::string head;
    std::vector<EntityId> rows_masked;
    uint64_t relations_masked = 0;
    struct Hidden {
        std::string proposal;
        std::string missing;   ///< The root that is gone
    };
    std::vector<Hidden> overlay_hidden;
    uint64_t relations_recomputed = 0;
    uint64_t declared_cost = 0;          ///< Distance evaluations (recompute)
    bool noop = false;
};

struct CompareOptions {
    bool edges = true;
    bool paths = false;
    bool coverage = false;
    /// Reference pair (entity ids) for paths and coverage.
    std::optional<std::pair<EntityId, EntityId>> reference;
    RouteConfig route{};
};

struct RelationDelta {
    EntityId a = kInvalidEntity, b = kInvalidEntity;
    core::EdgeType type = core::EdgeType::Original;
    bool symmetric = true;
    std::string disposition;  ///< "evidence" or "overlay"
    std::string key;          ///< 16-hex relation key
};

struct PathSide {
    std::string status;               ///< RouteResult status name
    std::vector<EntityId> rows;
    double   cost = 0.0;
    uint32_t hops = 0;
    uint32_t overlay_steps = 0;
    std::vector<std::string> families;  ///< Coverage: families of the rows
    uint32_t unknown_rows = 0;
    std::vector<std::string> inferred_roots;  ///< Roots behind overlay steps
};

/// One input that differs between the two sides of a comparison (PRD-02:
/// "Changed inputs are listed before reporting a delta"): a baseline, when
/// the sides were forked from different ones, or an operation in one side's
/// view and not in the other's (matched by the digest of its resolved
/// content, so the same operation inherited or repeated is not a change).
struct ChangedInput {
    bool        left = true;     ///< Which side holds it
    std::string input;           ///< "baseline" or "operation"
    std::string head;            ///< baseline: its snapshot head
    uint64_t    generation = 0;  ///< baseline: its arena generation
    std::string profile;         ///< baseline: its graph profile
    std::string op;              ///< operation: "apply" or "exclude"
    std::string op_id;
    std::string digest;          ///< operation: digest of its content
    std::string target;          ///< apply: its source; exclude: kind and target
};

struct CompareReport {
    std::string left, right;
    std::string left_head, right_head;
    bool same_baseline = true;
    std::vector<ChangedInput> changes;    ///< Left side's first, each in view order
    std::vector<RelationDelta> added;     ///< In right, not in left
    std::vector<RelationDelta> removed;   ///< In left, not in right
    std::map<std::string, uint64_t> left_counts, right_counts;  ///< "type/disposition"
    std::optional<PathSide> left_path, right_path;
    bool path_changed = false;
    bool conditional = false;
    std::string conditional_reason;
};

/// A saved record, read back (read_experiment): inspection without a session.
struct ExperimentFile {
    std::string digest;        ///< sha256 of the file's bytes (the record's identity)
    std::string branch;
    std::string head;
    std::string baseline_head;
    std::string arena;
    std::string projection;
    uint64_t    generation = 0;
    std::string lineage;
    std::string profile;
    uint64_t    operations = 0;
    bool        replayable = false;  ///< Carries the replay fields (records since S3)
    std::string text;              ///< The record itself
};

/// Read and check a saved record (format, required members); the error is
/// an invalid_record or io BranchError.
[[nodiscard]] std::expected<ExperimentFile, BranchError> read_experiment(const std::filesystem::path& path);

/// A row an experiment's operations touched, with its lineage passage key.
struct SourceWitness {
    EntityId entity = kInvalidEntity;
    std::string passage;              ///< Lineage passage key; empty when unrecorded
    std::vector<std::string> roles;   ///< linked, witness, masked, unlinked, recomputed (sorted)
};

struct RestoreReport {
    std::string name;
    std::string branch;               ///< The branch the record was saved from
    std::string head;
    std::string digest;               ///< The record's digest
    uint64_t operations = 0;
    std::vector<SourceWitness> witnesses;  ///< Ascending entity
};

struct SaveReport {
    std::filesystem::path path;
    std::string digest;     ///< sha256 of the record as written
    std::string head;
};

/// A branch as listed.
struct BranchInfo {
    std::string name;
    std::string parent;          ///< Empty for base
    std::string parent_head;
    std::string head;
    uint64_t operations = 0;     ///< In the view (inherited included)
    uint64_t redo = 0;           ///< Operations past the head
    uint64_t overlay = 0;
    uint64_t masked_rows = 0;
    bool active = false;
    bool stale = false;          ///< Forked from an older baseline
};

class Experiment {
public:
    /// Pin the session's committed evidence as the baseline.
    explicit Experiment(const ArenaSession& session);
    ~Experiment();
    Experiment(const Experiment&) = delete;
    Experiment& operator=(const Experiment&) = delete;

    [[nodiscard]] const std::string& active() const noexcept { return active_; }
    [[nodiscard]] std::vector<BranchInfo> branches() const;
    [[nodiscard]] BranchResult<std::string> head(std::string_view name) const;
    /// The baseline digest of this experiment's current pin.
    [[nodiscard]] const std::string& baseline_head() const noexcept;

    BranchResult<std::string> fork(std::string_view name, std::string_view from);
    BranchResult<void> use(std::string_view name);
    BranchResult<void> discard(std::string_view name);

    /// Apply a proposal set to the active branch.
    BranchResult<ApplyReport> apply(const ProposalSet& set, const ApplyOptions& opt);
    /// Apply the store's accepted proposals (state accepted at `now`).
    BranchResult<ApplyReport> apply_accepted(const ProposalStore& store, const ApplyOptions& opt,
                                             std::string_view now = {});
    BranchResult<ExcludeReport> exclude(ExcludeKind kind, std::string_view target,
                                        const ExcludeOptions& opt);
    BranchResult<std::string> undo();
    BranchResult<std::string> redo();

    [[nodiscard]] BranchResult<CompareReport> compare(std::string_view left, std::string_view right,
                                                      const CompareOptions& opt) const;

    /// The view of a branch: the baseline with its operations replayed.
    /// `baseline_only` gives the pinned baseline the branch started from.
    [[nodiscard]] BranchResult<std::shared_ptr<const core::Graph>>
    view(std::string_view name, bool baseline_only = false) const;
    /// Entities masked in a branch (for retrieval filters).
    [[nodiscard]] BranchResult<std::vector<EntityId>> masked(std::string_view name) const;
    /// The operations in a branch's view, inherited ones first, up to its
    /// head (what its view replays).
    [[nodiscard]] BranchResult<std::vector<BranchOp>> operations(std::string_view name) const;

    /// Write the experiment record of a branch to a new file (EXP-01).
    [[nodiscard]] BranchResult<SaveReport> save(std::string_view name,
                                                const std::filesystem::path& path) const;
    /// The record as JSON, without writing it.
    [[nodiscard]] BranchResult<std::string> record_json(std::string_view name) const;
    /// Reopen a saved record as the new branch `name` (see restore above).
    [[nodiscard]] BranchResult<RestoreReport> restore(std::string_view name, const ExperimentFile& record);
    /// The source witnesses of a branch's operations.
    [[nodiscard]] BranchResult<std::vector<SourceWitness>> witnesses(std::string_view name) const;

    /// Re-pin the baseline when the session's committed evidence changed.
    /// Returns true when it did. Existing branches keep their pinned copy.
    bool sync();

    struct Baseline;
    struct Branch;

private:
    const ArenaSession& session_;
    std::shared_ptr<const Baseline> base_;
    std::map<std::string, std::unique_ptr<Branch>, std::less<>> branches_;
    std::string active_;
    struct OpRecord {
        std::string branch;
        std::string request;
        std::optional<ApplyReport> apply;
        std::optional<ExcludeReport> exclude;
    };
    std::map<std::string, OpRecord> op_ids_;

    [[nodiscard]] BranchResult<Branch*> writable_active();
    /// The recorded result of a retried operation id, or an op_conflict.
    [[nodiscard]] BranchResult<const OpRecord*> retried(std::string_view op_id,
                                                        std::string_view request) const;
    [[nodiscard]] const Branch* find(std::string_view name) const;
    [[nodiscard]] Branch* find(std::string_view name);
    void commit(Branch& b, BranchOp op);
    BranchResult<ApplyReport> apply_candidates(Branch& b, const std::vector<const Proposal*>& cands,
                                               std::string source, std::string source_digest,
                                               const ApplyOptions& opt, std::string request);
};

}  // namespace apeiron::systems
