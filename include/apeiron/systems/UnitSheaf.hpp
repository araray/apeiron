// include/apeiron/systems/UnitSheaf.hpp
// ============================================================================
// Apeiron — unit-aware typed restriction maps
// ============================================================================
//
/// Unit-aware typed restriction maps (spec Part 13, STR-03: "Add
/// unit-aware typed maps as the next step").
///
/// A one-dimensional sheaf on the relation graph: the stalk of a passage is
/// the quantity its metadata field declares, and the restriction map of each
/// end multiplies it by the exact factor converting its unit into the
/// canonical unit of its dimension (3,000 ms by 1/1000 and 3 s by 1, so the
/// residual is zero; 5 s against 3,000 ms leaves 2). Ends of different
/// dimensions are incomparable and excluded, never compared.
///
/// The maps are nonzero scalars whose ratios telescope around every cycle,
/// so rank δ₀ = V − C and dim H¹ = E − V + C on the compared relations.
#pragma once

#include "apeiron/core/OpControl.hpp"
#include "apeiron/systems/SheafConsistency.hpp"

#include <cstdint>
#include <functional>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace apeiron::systems {

/// A parsed quantity: its value in the canonical unit of its dimension.
struct Quantity {
    double canonical = 0.0;   ///< value × mul ÷ div
    std::string dimension;    ///< "time", "length", "mass" or "data"
    std::string unit;         ///< The unit as written
    std::string canonical_unit;  ///< "s", "m", "kg" or "B"
};

/// The canonical unit and exact factor (mul, div) of a unit symbol, or
/// nullopt for an unknown unit. Symbols are case-sensitive (MB, not mb).
struct UnitInfo {
    std::string dimension;
    std::string canonical_unit;
    double mul = 1.0;
    double div = 1.0;
};
[[nodiscard]] std::optional<UnitInfo> unit_info(std::string_view symbol);

/// A quantity written as a number and a unit ("3000 ms", "3s", "2.5 GiB");
/// nullopt when either part is missing or unknown, or the number is not finite.
[[nodiscard]] std::optional<Quantity> parse_quantity(std::string_view text);

/// A number with a unit symbol given apart.
[[nodiscard]] std::optional<Quantity> make_quantity(double value, std::string_view unit);

/// How one field read across the active rows.
struct UnitFieldReport {
    std::string field;
    std::string dimension;       ///< The one dimension seen, "mixed", or empty when none
    std::string canonical_unit;  ///< Empty unless one dimension was seen
    uint64_t rows = 0;           ///< Rows holding a quantity
    uint64_t unparsed = 0;       ///< Rows holding the field without a quantity
    uint64_t compared = 0;       ///< Relations whose two ends hold quantities of one dimension
    uint64_t incomparable = 0;   ///< Relations whose two ends hold quantities of different dimensions
};

/// The value a passage holds for `field`: a string quantity, or a number
/// with its unit in `field`_unit. nullopt when absent (then
/// `*present` stays false) or unreadable (`*present` true).
using QuantityAccessor = std::function<std::optional<Quantity>(uint32_t node, bool* present)>;

/// Compare every relation once, whichever way it points, on the quantities
/// of its two ends. A relation is consistent when its residual
/// |q_u − q_v| (canonical unit) is at most `threshold` plus a relative
/// tolerance of 1e-12 × max(|q_u|, |q_v|). Node scores are the weighted RMS
/// (weight: the larger direction, 0 when negative or not finite) beside the
/// unweighted mean; a node is flagged when its RMS exceeds the threshold.
[[nodiscard]] ConsistencyResult compute_unit_consistency(const QuantityAccessor& quantity_of,
                                                         const NeighborAccessor& get_neighbors,
                                                         uint32_t num_nodes, const std::string& field,
                                                         double threshold, const core::OpControl& control,
                                                         UnitFieldReport* report);

}  // namespace apeiron::systems
