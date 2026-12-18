// include/apeiron/systems/LayerMix.hpp
// ============================================================================
// Apeiron — Mixed-layer composition (spec v1.1 Part 08, "Typed composition")
// ============================================================================
//
// Relation types are layers. This builds the ARITHMETIC projection the spec
// describes ("Distinguish this arithmetic projection from a walk that
// selects a layer conditional on outgoing availability"):
//
//   - within a layer, parallel evidence on one endpoint pair (its two
//     directions) aggregates by maximum affinity;
//   - selected layers combine with nonnegative coefficients over a FIXED
//     denominator, the sum of every selected coefficient: a pair a layer
//     does not hold contributes zero, never renormalising over the layers
//     that happen to be present ("zero omitted layers before computing
//     normalization");
//   - the result keeps, per pair, the winning witness (the layer with the
//     largest contribution, ties to the higher precedence) and counts the
//     suppressed alternatives: relations of unselected layers and parallel
//     relations that lost a maximum.
//
// The output is a symmetric graph, one relation per pair, with weight
//   w = Σ_l c_l · w_l / Σ_l c_l   over the selected layers l.
// Its length and type are the winning witness's. A negative or
// non-finite relation weight among the selected layers is refused, as is
// a negative, non-finite or all-zero set of coefficients.
//
// ============================================================================

#pragma once

#include "apeiron/core/Graph.hpp"

#include <cstdint>
#include <expected>
#include <map>
#include <string>
#include <string_view>
#include <vector>

namespace apeiron::systems {

/// A selected layer and its coefficient.
struct LayerWeight {
    core::EdgeType type;
    double coefficient = 1.0;
};

/// One composed pair, u < v (a self-loop has u == v).
struct ComposedPair {
    uint32_t u = 0, v = 0;
    double weight = 0.0;                 ///< Σ c_l w_l / Σ c_l
    core::EdgeType witness{};            ///< The layer with the largest contribution
    std::map<core::EdgeType, float> per_layer;  ///< The maximum affinity of each layer present
};

struct LayerComposition {
    core::Graph graph{0};                ///< Symmetric, one relation per pair
    std::vector<ComposedPair> pairs;     ///< In (u, v) order
    double denominator = 0.0;            ///< Σ of the selected coefficients
    std::map<core::EdgeType, uint64_t> pairs_per_layer;  ///< Pairs each selected layer holds
    uint64_t unselected = 0;   ///< Relations (arcs) of layers not selected: suppressed alternatives
    uint64_t parallel = 0;     ///< Selected-layer arcs that lost their pair's maximum
};

/// Parse "Manual:1,Original:1,HNSW:0.5" (type names as edge rows spell
/// them, any case; each at most once; coefficients finite and >= 0, not
/// all zero). A bare name means coefficient 1.
[[nodiscard]] std::expected<std::vector<LayerWeight>, std::string> parse_layer_weights(std::string_view text);

/// The arithmetic composition of `layers` over every relation of `graph`,
/// visible or suppressed.
[[nodiscard]] std::expected<LayerComposition, std::string> compose_layers(const core::Graph& graph,
                                                                         const std::vector<LayerWeight>& layers);

}  // namespace apeiron::systems
