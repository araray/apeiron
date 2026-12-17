// include/apeiron/query/Shadow.hpp
//
// Shadow mode and the retrieval ablations (spec v1.1 Part 18 S4: "Run
// recorded tasks in shadow mode where the proposed result is saved
// separately and never alters live host context. Compare arms C through H
// in Part 20").
//
// A recorded task (aprn.task/1, one JSON object per line) names a question,
// its graded relevant passages, its facets with their evidence, an optional
// contrary claim with its counterevidence, and the sources arm H withholds.
// Each arm is a dialect 2 statement on a session of its own, on a branch of
// its own; nothing is written to the arena, and the records (aprn.shadow/1)
// go to a separate stream:
//
//   C.lex  SEARCH mode=lexical, final k            lexical signal
//   C      SEARCH mode=hybrid, final k             lexical plus B (fusion)
//   D      C with rerank=approved                  ranking contribution, fixed candidates
//   E      EXPLORE, final k                        coverage from expansion
//   F      SEARCH hybrid as deep as E's pool, first k   cost-matched control
//   G      PACKET of E's rows (candidates=)        context selection at the token cap
//   H      G on a branch with sources withheld     dependence on a source
//
// Measured: nDCG@k (gains 2^g - 1), MRR, evidence recall, the
// all-required-facets hit, contradiction coverage, tokens, wall time and
// retries. Answer accuracy, supported-claim precision and abstention need
// an answering model and judges: each record carries them as null, for a
// host to fill, and the summary reports how many are unjudged. A metric
// whose denominator is zero is null, never zero.
//
// Thread safety: run_shadow uses the session from one thread.
#pragma once

#include "apeiron/ArenaSession.hpp"

#include <cstdint>
#include <expected>
#include <iosfwd>
#include <map>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace apeiron::query::shadow {

inline constexpr std::string_view kTaskSchema = "aprn.task/1";
inline constexpr std::string_view kShadowSchema = "aprn.shadow/1";
inline constexpr const char* kArms[] = {"C.lex", "C", "D", "E", "F", "G", "H"};

struct Facet {
    std::string text;
    std::vector<std::string> evidence;  ///< Passage keys; any one covers the facet
};

struct Task {
    std::string id;
    std::string question;
    std::map<std::string, int> relevant;  ///< Passage key -> grade 1..3
    std::vector<Facet> facets;
    std::optional<std::string> against;
    std::vector<std::string> counter;   ///< Passage keys that answer `against`
    std::vector<std::string> withhold;  ///< family:/passage: keys arm H masks
};

/// One task from its JSON line; the reason when it is not a valid task.
[[nodiscard]] std::expected<Task, std::string> parse_task(std::string_view line);

/// nDCG at `k` with gains 2^grade - 1 and discount log2(rank + 1); null
/// when no passage is relevant (the ideal is zero).
[[nodiscard]] std::optional<double> ndcg_at(const std::vector<std::string>& ranked,
                                            const std::map<std::string, int>& grades, std::size_t k);
/// The reciprocal rank of the first relevant passage (0 when none is shown);
/// null when no passage is relevant.
[[nodiscard]] std::optional<double> reciprocal_rank(const std::vector<std::string>& ranked,
                                                    const std::map<std::string, int>& grades);

struct Evidence {
    std::optional<double> recall;        ///< Shown required passages / required (relevant and facet evidence)
    std::optional<bool> all_facets;      ///< Every facet has evidence shown
    std::size_t facets_covered = 0;
    std::optional<bool> contradiction;   ///< A counter passage is shown (when the task names some)
};
[[nodiscard]] Evidence evidence_of(const Task& t, const std::vector<std::string>& shown);

struct Options {
    uint64_t k = 10;
    uint64_t hops = 2;
    uint64_t additions = 128;
    uint64_t budget = 4000;   ///< Arms G and H
    uint64_t reserve = 0;
    std::vector<std::string> arms;  ///< Empty: all
    std::string clock_override;     ///< Tests: a fixed envelope time
    /// The expansion profile is validated (summary `expansion.validated`)
    /// when at least this many tasks measured both E and F, E's mean
    /// evidence recall exceeds F's, and E's mean nDCG is not below F's
    /// where measured. Otherwise the default (no expansion) stands.
    std::size_t min_validation_tasks = 10;
};

/// The validation rule: why expansion is not validated, or nullopt when it
/// is. `n` tasks measured both E and F; the means are E - F.
[[nodiscard]] std::optional<std::string> expansion_verdict(std::size_t n, std::size_t min_tasks,
                                                           std::optional<double> recall_difference,
                                                           std::optional<double> ndcg_difference);

/// A host may opt into graph expansion only on a validated profile (S4):
/// what a shadow summary validated, for the corpus and projection it ran on.
struct ExpansionProfile {
    std::string corpus;      ///< corpus:<hex> of the arena measured
    std::string projection;  ///< projection:<hex> of the graph measured
    uint64_t hops = 2;
    uint64_t additions = 128;
    std::size_t tasks = 0;
    double recall_gain = 0;  ///< Mean E - F evidence recall
};

/// The profile a shadow summary record validates; the reason when it is not
/// a summary, or does not validate expansion.
[[nodiscard]] std::expected<ExpansionProfile, std::string> validated_expansion(std::string_view summary_line);

struct Summary {
    std::size_t tasks = 0;
    std::size_t records = 0;
    std::size_t failed = 0;  ///< Arm records whose statement failed
    std::string json;        ///< The summary record
};

/// Runs every task through the arms and writes one aprn.shadow/1 record per
/// task and arm to `out`, then the summary record. The session is only
/// read: each task runs on a session and branches of its own.
[[nodiscard]] Summary run(ArenaSession& session, const std::vector<Task>& tasks, const Options& o, std::ostream& out);

}  // namespace apeiron::query::shadow
