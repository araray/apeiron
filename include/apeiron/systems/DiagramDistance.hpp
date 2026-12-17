#pragma once
// Distances between persistence diagrams, for comparing barcodes (spec
// v1.1 Part 16: "Topology — same space, sample and completed cutoff").
//
// The bottleneck distance between finite diagrams is exact: the smallest
// t such that a perfect matching exists between the points of each
// diagram and the other's diagonal projections with every cost (L-infinity,
// or (death - birth) / 2 to the diagonal) at most t. Essential bars are
// matched among themselves by birth; different counts are infinitely far.

#include "apeiron/core/OpControl.hpp"

#include <cstdint>
#include <optional>
#include <utility>
#include <vector>

namespace apeiron::systems {

struct Bar {
    double birth = 0.0;
    std::optional<double> death;  ///< None: essential (or alive at the cutoff)
};

struct DiagramDistance {
    std::optional<double> bottleneck;  ///< None: essential bar counts differ
    std::size_t finite_left = 0, finite_right = 0;
    std::size_t essential_left = 0, essential_right = 0;
    core::StopReason stopped = core::StopReason::None;
};

/// The bars as seen through `radius`: a bar born later is dropped, one
/// alive past it is unbounded (alive at the cutoff).
[[nodiscard]] std::vector<Bar> truncate_bars(const std::vector<Bar>& bars, double radius);

[[nodiscard]] DiagramDistance bottleneck_distance(const std::vector<Bar>& left, const std::vector<Bar>& right,
                                                  const core::OpControl& control = {});

}  // namespace apeiron::systems
