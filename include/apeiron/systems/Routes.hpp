// include/apeiron/systems/Routes.hpp
// ============================================================================
// Apeiron — Paths by objective (spec v1.1 Part 11, PTH-01)
// ============================================================================
//
// A path answers a stated question, and the question picks the algorithm:
//
//   hops          fewest eligible relations            breadth-first (unit costs)
//   shortest      least sum of nonnegative costs       Dijkstra, stable ties
//   widest        greatest minimum capacity (weight)   max-min relaxation
//   alternatives  the k cheapest loopless routes       Yen's algorithm, exact
//                                                      only when completed
//
// (`flow`, the adaptive conductance field, is PhysarumSolver.)
//
// The graph is read, never written. Arcs are followed as stored: a
// symmetric relation has both arcs, a directed one only its own. An arc's
// eligible relation is its visible one, or — when that relation's type is
// excluded — the highest-precedence suppressed relation of an allowed type
// on the same arc; an arc with none is not traversed.
//
// Costs. `length` uses the stored length. `neglog` treats the weight as a
// navigation utility p in (0, 1] and costs −log p; a zero-utility arc is
// left out. Either adds `hop_penalty` per step and `inferred_penalty` per
// predicted (Hallucinated) step, both nonnegative. Every eligible arc is
// checked before the search: a negative or non-finite length, or a weight
// outside the utility range, is refused (InvalidInput) — no substitute
// value is ever used. `widest` uses the weight as capacity (finite, >= 0;
// zero capacity is not traversed) and breaks equal widths by fewer hops.
//
// Ties. The queue is ordered by (label, node id) and a node's predecessor
// is, among the equally good ones reached before it settles, the one with
// the smallest id, so the route does not depend on adjacency order.
// Alternatives come in nondecreasing cost and their costs are the exact
// k smallest; among routes of equal cost the choice is deterministic but
// not lexicographic (each spur search breaks its own ties as above).
//
// Outcome. Identical endpoints: one-node route, cost 0, no bottleneck.
// A complete search that never reaches the sink: NoPath. `max_work`
// bounds settled nodes over the whole request; reaching it with the sink
// undecided is Limit (reachability unknown), and alternatives found so far
// are returned but not marked exact.
//
// ============================================================================

#pragma once

#include "apeiron/core/Graph.hpp"
#include "apeiron/core/OpControl.hpp"
#include "apeiron/systems/PhysarumSolver.hpp"

#include <cstdint>
#include <functional>
#include <limits>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace apeiron::systems {

enum class RouteMode : uint8_t { Hops, Shortest, Widest, Alternatives };

[[nodiscard]] const char* route_mode_name(RouteMode m) noexcept;

enum class RouteCost : uint8_t { Length, NegLog };

[[nodiscard]] const char* route_cost_name(RouteCost c) noexcept;

inline constexpr uint64_t kUnlimitedRouteWork = std::numeric_limits<uint64_t>::max();

struct RouteConfig {
    RouteMode mode = RouteMode::Shortest;
    RouteCost cost = RouteCost::Length;
    double    hop_penalty = 0.0;
    double    inferred_penalty = 0.0;
    std::vector<core::EdgeType> exclude_types{};
    uint32_t  k = 3;                           ///< Alternatives wanted
    uint64_t  max_work = kUnlimitedRouteWork;  ///< Settled nodes, whole request
    core::OpControl control{};
};

/// One traversed relation.
struct RouteStep {
    uint32_t source = 0;
    uint32_t target = 0;
    core::EdgeType type = core::EdgeType::Original;
    bool     symmetric = true;   ///< The reverse arc holds the same relation type
    float    length = 0.0f;
    float    weight = 0.0f;
    double   cost = 0.0;         ///< What the objective charged for this step
};

struct Route {
    std::vector<uint32_t> nodes;
    std::vector<RouteStep> steps;
    double   cost = 0.0;                 ///< Sum of step costs (widest: the bottleneck)
    double   length = 0.0;               ///< Sum of stored lengths
    uint32_t hops = 0;                   ///< max(0, |nodes| − 1)
    std::optional<double> bottleneck{};  ///< Minimum step weight; none for one node
    uint32_t inferred = 0;               ///< Predicted (Hallucinated) steps
    double   overlap = 0.0;              ///< Edge Jaccard with the first route
};

struct RouteResult {
    PathStatus status = PathStatus::InvalidInput;
    RouteMode  mode = RouteMode::Shortest;
    std::vector<Route> routes;           ///< Best first; one unless alternatives
    uint64_t   settled = 0;              ///< Nodes settled over all searches
    bool       exact = false;            ///< Alternatives: the true top-k (or all there are)
    bool       limited = false;          ///< max_work reached
    std::string detail;
    core::StopReason stop_reason = core::StopReason::None;
};

/// Find a route (or k routes) from `source` to `sink`.
[[nodiscard]] RouteResult find_routes(const core::Graph& graph, uint32_t source, uint32_t sink,
                                      const RouteConfig& config);

/// Steps of a node sequence over the graph's eligible relations, for
/// describing a route another solver produced. Costs are the stored lengths.
[[nodiscard]] std::vector<RouteStep> route_steps(const core::Graph& graph,
                                                 const std::vector<uint32_t>& nodes);

/// Which way a route may follow a directed relation (spec Part 08, "Typed
/// composition": "Directed dependencies cannot be silently reversed.
/// Require `out`, `in` or an explicit symmetrization policy").
enum class RouteDirection : uint8_t {
    Out,   ///< Arcs as stored (the default)
    In,    ///< Every arc reversed: who reaches the source
    Both,  ///< Explicit symmetrization: an arc may be followed either way
};
[[nodiscard]] const char* route_direction_name(RouteDirection d) noexcept;
[[nodiscard]] std::optional<RouteDirection> parse_route_direction(std::string_view name) noexcept;

/// The graph a route walks under `d`: In holds each relation (visible or
/// suppressed) reversed, Both holds it both ways; precedence then picks the
/// visible relation per arc as usual. Out is the graph itself (a copy).
[[nodiscard]] core::Graph oriented_view(const core::Graph& graph, RouteDirection d);

/// The stored relation a step of an oriented view stands for: the same
/// arc when the original holds it with that type (visible or suppressed),
/// else the reverse arc. `symmetric` is read from the original.
[[nodiscard]] RouteStep stored_step(const core::Graph& original, RouteStep step);

/// What alternative routes rest on (spec Part 11, "Alternatives that
/// actually differ"). A route's families are those of its internal
/// passages: the endpoints are shared by every route.
struct RouteEvidence {
    struct PerRoute {
        std::vector<std::string> families;  ///< Sorted, distinct
        uint64_t unknown = 0;               ///< Internal passages without a family
        uint64_t shared_with_shortest = 0;  ///< Families also on route 0
    };
    std::vector<PerRoute> routes;
    /// Fewest families shared with the shortest, then the least edge
    /// overlap; ties keep cost order. None with fewer than two routes.
    std::optional<std::size_t> independent;
    std::optional<std::size_t> avoiding_inferred;  ///< First route with no inferred step
    std::vector<std::string> shared_families;      ///< On every route, sorted
};

[[nodiscard]] RouteEvidence route_evidence(
    const std::vector<Route>& routes,
    const std::function<std::optional<std::string>(uint32_t)>& family_of);

/// Parse "Hallucinated,Physarum" (type names, case-insensitive).
[[nodiscard]] std::optional<std::vector<core::EdgeType>> parse_edge_types(std::string_view text);

/// The graph without the arcs that touch a masked node (spec Part 14,
/// "Mask": hide a passage and hold everything else fixed). Suppressed
/// relations are kept as they were.
[[nodiscard]] core::Graph masked_view(const core::Graph& graph, const std::function<bool(uint32_t)>& masked);

/// One single-family removal (spec Part 14, "Worked dependency analysis").
struct FamilyRemoval {
    std::string family;
    bool destroyed = false;           ///< No route within the ceiling remains
    std::string failure;              ///< "" (survived), "no_route" or "above_ceiling"
    std::optional<Route> route{};     ///< The rerun's best route, when there is one
    std::vector<std::string> families;  ///< Its witness families, sorted
    std::vector<uint32_t> lost;       ///< Baseline internal passages it no longer uses
    std::vector<uint32_t> gained;     ///< Internal passages it newly uses
};

struct FragilityConfig {
    RouteConfig route{};                 ///< Shortest or Hops: the cost a ceiling bounds
    std::optional<double> ceiling{};     ///< Largest acceptable route cost; none: any route
    uint32_t max_set = 2;                ///< Largest removal set searched (1-3)
    uint64_t max_searches = 256;         ///< Route searches over the whole analysis
};

/// How a route rests on its witness families. The baseline is the best
/// route; its witnesses are the families of its internal passages (the
/// endpoints are the question and are never removed). Each witness family
/// is removed alone with an identical solver configuration: fragility is
/// the share of those removals that leave no route within the ceiling,
/// over the tested families (fewer than all when the search budget ran
/// out: `capped`). A route with no attributable support has none.
///
/// The minimum removal set is searched by iterative deepening: a set that
/// destroys every route within the ceiling must take a family from the
/// best remaining route, so branching on that route's families is exact.
/// It is `exact` when every smaller set was refuted within the budget;
/// otherwise a set found is an upper bound, and none found is no
/// guarantee of robustness. The sufficient set is its own witness: the
/// rerun without it finds no route within the ceiling.
struct RouteFragility {
    enum class Status : uint8_t { Computed, NoRoute, AboveCeiling, Unsupported, Stopped };
    Status status = Status::Computed;
    std::optional<Route> baseline{};
    std::vector<std::string> families;    ///< Baseline witness families, sorted
    uint64_t unknown = 0;                 ///< Baseline internal passages without a family
    std::vector<FamilyRemoval> removals;  ///< In family order, tested ones only
    uint64_t destroyed = 0;
    std::optional<double> fragility{};
    bool capped = false;                  ///< Not every witness family was tested
    std::optional<std::vector<std::string>> minimum{};  ///< Smallest sufficient set found
    bool minimum_exact = false;
    std::string minimum_failure;          ///< What the rerun without the set found
    uint32_t refuted_below = 0;           ///< Every set of fewer families was refuted
    uint64_t searches = 0;
    core::StopReason stop_reason = core::StopReason::None;
};
[[nodiscard]] const char* fragility_status_name(RouteFragility::Status s) noexcept;
[[nodiscard]] RouteFragility route_fragility(
    const core::Graph& graph, uint32_t source, uint32_t sink, const FragilityConfig& config,
    const std::function<std::optional<std::string>(uint32_t)>& family_of);

}  // namespace apeiron::systems
