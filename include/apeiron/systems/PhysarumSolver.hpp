// include/apeiron/systems/PhysarumSolver.hpp
// ============================================================================
// Apeiron — Physarum Solver (fixed-throughput flow pathfinding)
// ============================================================================
//
// Finds a route between two nodes by adapting a conductance field under a
// fixed unit throughput, after Tero et al. and the convergence analysis of
// Bonifaci et al. (spec v1.1 Part 11, PTH-01/PTH-02, wave 18). The
// projection is the graph's undirected, positive-length view; the solver
// NEVER mutates the graph — every quantity lives in a private field
// reported through PhysarumResult ("a failed solve commits no field";
// "verify the original graph remains unchanged in every case").
//
// Per outer update t, with conductances g_e = D_e / L_e on the contracted
// projection (see below):
//
//   B diag(g) Bᵀ p = b,  p_sink = 0       (unit demand: +1 source, −1 sink)
//   q = diag(g) Bᵀ p                      (edge flows)
//   D ← clip((1−η) D + η |q|, D_min, D_max)
//
// The reduced (grounded) system is solved in float64 by Jacobi-
// preconditioned conjugate gradients; every solve is checked against the
// full conservation residual ‖Bq − b‖∞ ≤ conservation_tol and for
// finiteness, and fails the whole operation (NUMERICAL_FAILURE) otherwise.
// The field has converged after `stable_updates` consecutive updates with
// ‖ΔD‖∞ / max(1, ‖D‖∞) ≤ change_tol; hitting `iterations` first returns
// NOT_CONVERGED with no route (a partially converged field is never
// presented as a validated route).
//
// Zero-length edges: their connected components are contracted for the
// solve and expanded afterwards through a deterministic zero-cost BFS
// witness; when both endpoints share one, that witness is returned
// immediately at cost zero. Positive lengths are scaled by the median of
// the component's lengths (dimensionless solve); a length dynamic range
// above max_length_range is refused as ill-conditioned.
//
// Route extraction orients every edge along its measured flow and runs a
// deterministic Dijkstra (cost L_e / max(|q_e|, 1e-8), ties by node id).
// Every adjacent pair of the expanded route is verified against the graph.
// Hops are max(0, vertices − 1); identical endpoints return a singleton
// with cost zero and no bottleneck; a complete search that cannot reach
// the sink returns NO_PATH.
//
// ============================================================================

#pragma once

#include "apeiron/core/EventLog.hpp"
#include "apeiron/core/Graph.hpp"
#include "apeiron/core/OpControl.hpp"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace apeiron::systems {

// ---- Configuration -------------------------------------------------------------

/// Parameters of the bounded flow solver (provisional dimensionless
/// defaults from spec PTH-02).
struct PhysarumConfig {
    uint32_t iterations       = 200;   ///< Outer update cap
    double   eta              = 0.2;   ///< Update rate η, 0 < η ≤ 1
    double   d_min            = 1e-8;  ///< Conductivity floor
    double   d_max            = 2.0;   ///< Conductivity ceiling
    double   conservation_tol = 1e-8;  ///< Max normalized ‖Bq − b‖∞ per solve
    double   change_tol       = 1e-6;  ///< Convergence: relative ‖ΔD‖∞
    uint32_t stable_updates   = 3;     ///< Consecutive small changes to stop
    uint32_t cg_max_iterations = 0;    ///< Inner budget (0 = 20·n + 1000)
    double   max_length_range = 1e12;  ///< Refuse wider length ranges
    float    conductivity_threshold = 0.01f; ///< "Alive" diagnostic cutoff

    /// Stop token and deadline (spec ARC-03), checked after each linear
    /// solve. A stopped solve returns status Stopped with no route or field.
    core::OpControl control{};
};

// ---- Result --------------------------------------------------------------------------

/// Outcome class of a solve (spec PTH-01: an unreachable or failed route
/// carries an explicit status, never a sentinel value).
enum class PathStatus : uint8_t {
    Found,             ///< Route found and verified
    Identical,         ///< source == sink: singleton route, cost 0
    NoPath,            ///< Complete search: the sink is unreachable
    NotConverged,      ///< Iteration cap hit before the field converged
    NumericalFailure,  ///< Inner solve failed, non-finite or unbalanced
    InvalidInput,      ///< Endpoint out of range, bad length, bad config
    RouteDisconnected, ///< Converged field yields no forward route
    Stopped,           ///< Cancelled or past its deadline (stop_reason)
    Limit,             ///< Work budget reached with reachability undecided (Routes)
};

/// Stable lowercase name ("found", "no_path", ...).
[[nodiscard]] const char* path_status_name(PathStatus s) noexcept;

/// Result of a solve. The graph is never modified; the field lives here.
struct PhysarumResult {
    PathStatus status = PathStatus::InvalidInput;
    std::string detail;               ///< Human-readable explanation

    /// Route (graph node ids, source → sink); empty unless Found/Identical.
    std::vector<uint32_t> primary_path;
    uint32_t hops = 0;                ///< max(0, |primary_path| − 1)
    double   path_length = 0.0;       ///< Sum of the route's graph lengths

    /// Bottleneck (minimum) field conductivity along the route; valid only
    /// when has_bottleneck (a found route through at least one solved edge).
    float path_conductivity = 0.0f;
    bool  has_bottleneck = false;

    /// Final pressure per graph node (n-sized) when a field was solved;
    /// nodes outside the solved component read 0. Empty otherwise.
    std::vector<float> pressures;

    /// Final field conductivity per half-edge, aligned with
    /// graph.neighbors(u) for every u (empty when no field was solved).
    /// Half-edges outside the solve keep their graph conductivity.
    std::vector<std::vector<float>> edge_conductivity;

    std::size_t alive_edges = 0;      ///< Half-edges above the threshold
    uint32_t iterations_done = 0;     ///< Outer updates performed
    bool     converged = false;
    double   conservation_error = 0.0;///< Last normalized ‖Bq − b‖∞
    uint32_t clipped = 0;             ///< Clip events across all updates
    core::StopReason stop_reason = core::StopReason::None;  ///< Status Stopped only

    [[nodiscard]] bool ok() const noexcept {
        return status == PathStatus::Found || status == PathStatus::Identical;
    }
};

// ---- Solver --------------------------------------------------------------------------

class PhysarumSolver {
public:
    explicit PhysarumSolver(const PhysarumConfig& config = {});

    /// Solve source → sink. The graph is read only.
    ///
    /// When @p event_log is non-null one PhysarumSolveCompleted event is
    /// recorded for a COMPLETE answer (Found or NoPath): value = the
    /// bottleneck conductivity (0 when none). Identical endpoints, invalid
    /// input and solver failures record nothing — no event may claim a
    /// result that was not produced.
    [[nodiscard]] PhysarumResult solve(const core::Graph& graph,
                                       uint32_t source, uint32_t sink,
                                       core::EventLog* event_log = nullptr) const;

    /// Several sources to one sink: the unit demand is split equally over
    /// the distinct sources that can reach the sink (others are excluded
    /// and named in `detail`); the reported route starts from the source
    /// with the cheapest extraction cost (ties: lower id).
    [[nodiscard]] PhysarumResult solve_multi(const core::Graph& graph,
                                             const std::vector<uint32_t>& sources,
                                             uint32_t sink) const;

    [[nodiscard]] const PhysarumConfig& config() const noexcept { return config_; }

private:
    PhysarumConfig config_;

    [[nodiscard]] PhysarumResult solve_impl(const core::Graph& graph,
                                            const std::vector<uint32_t>& sources,
                                            uint32_t sink) const;
};

} // namespace apeiron::systems
