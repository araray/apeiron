#pragma once
// Comparing two community partitions (spec v1.1 Part 16, comparison
// contract: "Align memberships independently of numeric IDs. Report
// coverage and disconnectedness").
//
// A partition is a label per node, or none for a node it does not cover
// (a masked row). Communities are paired one to one, greedily by the
// number of shared members (then Jaccard, then the order of each
// community's anchor — its first member in the caller's node order), so
// the numeric labels never matter. Agreement over the nodes both sides
// cover is the adjusted Rand index.

#include "apeiron/core/Graph.hpp"

#include <cstdint>
#include <functional>
#include <optional>
#include <vector>

namespace apeiron::systems {

using Partition = std::vector<std::optional<uint32_t>>;

struct CommunityMatch {
    std::optional<uint32_t> left, right;   ///< Anchor nodes; none: unpaired
    uint64_t left_size = 0, right_size = 0;
    uint64_t overlap = 0;
    double jaccard = 0.0;
};

struct CommunityAlignment {
    std::vector<CommunityMatch> matches;   ///< Pairs, then unpaired left, then unpaired right
    uint64_t shared = 0;                   ///< Nodes both sides cover
    uint64_t moved = 0;                    ///< Shared nodes outside their community's pair
    std::optional<double> adjusted_rand;   ///< None with fewer than two shared nodes
};

[[nodiscard]] CommunityAlignment align_communities(const Partition& left, const Partition& right,
                                                   const std::function<bool(uint32_t, uint32_t)>& node_less);

/// Adjusted Rand index of two labelings of the same items (Hubert and
/// Arabie). Identical trivial partitions score 1. None below two items.
[[nodiscard]] std::optional<double> adjusted_rand_index(const std::vector<uint32_t>& a,
                                                        const std::vector<uint32_t>& b);

/// Communities whose covered members are not connected through the
/// graph's links among themselves, a relation joining its ends in either
/// direction (the symmetric projection Louvain reads).
[[nodiscard]] uint64_t disconnected_communities(const core::Graph& graph, const Partition& p);

/// Component splitting (spec Part 13: "Detect connected components within
/// every returned group. Offer component splitting with the objective
/// recomputed"): every community becomes its connected parts under the same
/// rule. Labels are dense, by community label then smallest member.
struct SplitPartition {
    Partition partition;
    uint32_t communities = 0;  ///< After the split
    uint32_t split = 0;        ///< Communities that were cut into parts
};
[[nodiscard]] SplitPartition split_disconnected(const core::Graph& graph, const Partition& p);

/// Stability of a partition across seeds (spec Part 13, STR-01: "Compare
/// different partitions using adjusted Rand index, normalized mutual
/// information and matched overlap. Never use numeric label equality"; "A
/// cluster that moves wildly across seeds deserves a visible uncertainty
/// marker"). All labelings cover the same items in the same order (a
/// labeling of another length throws std::invalid_argument); `base` labels
/// are dense (0 .. communities - 1).
struct SeedStability {
    std::vector<double> ari;            ///< Per other run (1 below two items)
    std::vector<double> nmi;            ///< Per other run
    std::vector<uint64_t> size;         ///< Per base community
    std::vector<double> jaccard_mean;   ///< Per base community: its best match's Jaccard, averaged over runs
    std::vector<double> jaccard_min;    ///< Per base community: the worst of those
};
[[nodiscard]] SeedStability seed_stability(const std::vector<uint32_t>& base,
                                           const std::vector<std::vector<uint32_t>>& others);

}  // namespace apeiron::systems
