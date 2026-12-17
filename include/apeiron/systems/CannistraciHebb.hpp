// include/apeiron/systems/CannistraciHebb.hpp
// ============================================================================
// Apeiron — Cannistraci-Hebb Link Prediction (Epitopological Engine)
// ============================================================================
//
// Scores candidate links (i, j) from their shared neighborhood and, on
// request, inserts the strongest ones as EdgeType::Hallucinated edges.
//
// The score is `legacy_cn_v1` (spec v1.1 Part 9, "Reproducible score
// definitions"). It is NOT CH3-L3: it is a common-neighbor sum with a
// CH-style external-degree discount, kept under its own algorithm id so
// that no result is mistaken for a reference CH score.
//
//   legacy_cn_v1(i,j) = Σ_{z ∈ N(i)∩N(j)} 1 / (1 + max(0, d(z) − |C₂|))
//
// computed on the unweighted, undirected SIMPLE projection of the graph
// (parallel edges collapse, self-loops are dropped): N(z) is the set of
// distinct neighbors, d(z) = |N(z)|, and C₂ = N(i)∩N(j) is the set of
// internal vertices of the 2-paths from i to j. Scores are summed in
// float64 in ascending z order and published as float. Worked control:
// on the path 0–1–2–3 the pair (0,2) scores 0.5.
//
// Candidates are every non-adjacent pair joined by a 2-path, each
// unordered pair once. Scores can exceed one; the threshold is specific
// to this algorithm.
//
// Top-k contract (spec LNK-02, wave 19): `max_proposals` limits the
// RETURNED proposals and never the scan. The result is the exact top-k of
// all candidates at or above the threshold, ordered by descending score,
// then ascending source, then ascending target — identical for every
// worker count. `max_proposals = 0` returns an empty, complete result
// without scanning. `max_work` bounds the candidate pairs evaluated:
// hitting it yields status Partial with the first unprocessed source
// (`next_source`) and no global top-k claim. The bound is applied at
// whole-source granularity, so the evaluated count never exceeds it.
//
// References:
//   Cannistraci et al., "From link-prediction in brain connectomes
//   and protein interactomes to the local-community-paradigm in
//   complex networks", Scientific Reports 3 (2013).
//   https://doi.org/10.1038/srep01613
//
// ============================================================================

#pragma once

#include "apeiron/core/OpControl.hpp"
#include "apeiron/core/EventLog.hpp"
#include "apeiron/core/Graph.hpp"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace apeiron::systems {

// ---- Configuration ----------------------------------------------------------

/// Algorithm id of the score this system computes (spec Part 9).
inline constexpr const char* kLegacyCnAlgorithmId = "legacy_cn_v1";

/// `max_work` value meaning "no work limit".
inline constexpr uint64_t kUnlimitedWork = UINT64_MAX;

/// Parameters for the link prediction system.
struct CannistraciHebbConfig {
    float    threshold      = 0.1f;   ///< Minimum legacy_cn_v1 score to propose a link
    uint32_t max_proposals  = 1000;   ///< Top-k: proposals returned (0 = none, no scan)
    uint64_t max_work       = kUnlimitedWork; ///< Candidate pairs evaluated (0 = none)
    float    initial_weight = 0.1f;   ///< Weight for newly hallucinated edges
    float    initial_conductivity = 0.5f; ///< Initial Physarum conductivity
    bool     symmetric      = true;   ///< Add links in both directions

    /// Score only evidence (spec EVO-01/02, LNK-01; conformance review
    /// 7fea3c6, finding 08): predicted (Hallucinated) arcs are left out of
    /// the projection a scan reads, so a hypothesis never supports another
    /// and a repeated scan over unchanged evidence proposes the same pairs
    /// with the same scores, inserting nothing new. false is the legacy
    /// recursive mode, kept for comparison: each scan reads the previous
    /// scan's insertions, and a path of 12 reaches the complete graph.
    bool     evidence_only  = true;

    /// Worker threads for predict() scans (T1E-07).
    ///   0 = auto: the engine's worker limit (core::worker_limit(): the
    ///       smaller of 8 and the process CPU allowance, ARC-02)
    ///   1 = force a single worker
    ///   N = up to N workers, never above that limit
    /// Helpers are leased from the engine's one budget (core::WorkerLease),
    /// so a scan nested in another parallel section may run on its caller
    /// alone.
    /// Every worker count yields the same proposals, order, counters and
    /// status (the merge is in source order; see the top-k contract above).
    uint32_t threads = 0;

    /// Stop token and deadline (spec ARC-03). A stopped scan returns
    /// status Stopped with no proposals and inserts nothing. Unlike
    /// max_work, where it lands is not reproducible.
    core::OpControl control{};
};

// ---- Proposed link ----------------------------------------------------------

/// A proposed new link with its score. source < target.
struct ProposedLink {
    uint32_t source;
    uint32_t target;
    float    ch_score;    ///< legacy_cn_v1 score (field name kept for API stability)
};

// ---- Result -----------------------------------------------------------------

/// Whether the scan covered every source.
enum class PredictStatus : uint8_t {
    Complete,  ///< Every candidate examined; proposals are the exact top-k
    Partial,   ///< max_work reached; sources [next_source, n) unexamined
    Stopped,   ///< Cancelled or past its deadline (stop_reason); no proposals
};

[[nodiscard]] constexpr const char* predict_status_name(PredictStatus s) noexcept {
    switch (s) {
    case PredictStatus::Partial: return "partial";
    case PredictStatus::Stopped: return "stopped";
    case PredictStatus::Complete: break;
    }
    return "complete";
}

/// Result of a link prediction run.
struct CannistraciHebbResult {
    /// Exact top-k of the examined candidates at or above the threshold,
    /// by descending score, ascending source, ascending target.
    std::vector<ProposedLink> proposals;

    /// Candidate pairs evaluated.
    std::size_t candidates_evaluated = 0;

    /// Evaluated candidates at or above the threshold (>= proposals.size()).
    std::size_t candidates_above_threshold = 0;

    /// Number of links actually inserted into the graph.
    std::size_t links_inserted = 0;

    PredictStatus status = PredictStatus::Complete;

    /// Partial: the first source not examined (sources >= it were skipped).
    /// Complete: the node count.
    uint32_t next_source = 0;

    /// Σ_z C(d(z), 2) over the simple projection: the 2-path (wedge)
    /// count, an upper bound on enumeration cost. 0 when nothing ran.
    uint64_t wedge_estimate = 0;

    /// The score's algorithm id.
    const char* algorithm = kLegacyCnAlgorithmId;

    /// Why the scan stopped early (status Stopped); None otherwise.
    core::StopReason stop_reason = core::StopReason::None;
};

// ---- Cannistraci-Hebb System ------------------------------------------------

/// The link prediction engine (legacy_cn_v1 score).
///
/// predict() is read-only over the graph and may run on several workers
/// (see CannistraciHebbConfig::threads); every worker count gives the same
/// result. predict_and_insert() keeps its insert phase sequential
/// (single-writer graph mutation).
///
/// Usage:
///   CannistraciHebbSystem ch(config);
///
///   // Option A: Just propose links (inspect before inserting)
///   auto result = ch.predict(graph);
///   for (auto& link : result.proposals) { ... }
///
///   // Option B: Predict and insert in one step
///   auto result = ch.predict_and_insert(graph);
///   // graph now has new Hallucinated edges
class CannistraciHebbSystem {
public:
    /// Construct with the given configuration.
    explicit CannistraciHebbSystem(const CannistraciHebbConfig& config = {});

    /// Predict missing links without modifying the graph.
    /// Scans all 2-hop candidate pairs and keeps the exact top-k.
    ///
    /// @param graph The graph to analyze (read-only).
    /// @returns Proposed links sorted by descending CH score.
    [[nodiscard]] CannistraciHebbResult predict(const core::Graph& graph) const;

    /// Predict missing links AND insert them into the graph.
    /// Proposed edges are added as EdgeType::Hallucinated. Only a Complete
    /// scan inserts; a Partial one (max_work reached) returns its
    /// proposals with links_inserted = 0.
    ///
    /// When @p event_log is non-null, one EdgeAdded event is recorded
    /// per inserted link (viz spec §5.5): source/target = the link's
    /// endpoints, edge_type = EdgeType::Hallucinated, value = the
    /// inserted weight (config.initial_weight), timestamp stamped from
    /// the log's own timeline. With no log attached the call is
    /// bit-identical to the unwired behavior.
    ///
    /// @param graph     The graph to analyze and modify.
    /// @param event_log Optional EventLog for viz replay.
    /// @returns Result with proposals and insertion count.
    [[nodiscard]] CannistraciHebbResult predict_and_insert(
        core::Graph& graph,
        core::EventLog* event_log = nullptr) const;

    /// Compute the legacy_cn_v1 score for a specific node pair, on the
    /// simple projection. Returns 0.0 if the pair has no common neighbors.
    ///
    /// @param graph The graph.
    /// @param u     First node.
    /// @param v     Second node.
    /// @returns The legacy_cn_v1 score.
    [[nodiscard]] float score(
        const core::Graph& graph,
        uint32_t u, uint32_t v) const;

    /// Access the config.
    [[nodiscard]] const CannistraciHebbConfig& config() const noexcept {
        return config_;
    }

private:
    CannistraciHebbConfig config_;
};

} // namespace apeiron::systems
