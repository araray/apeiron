// include/apeiron/systems/PhysarumSolver.hpp
// ============================================================================
// Apeiron — Physarum Solver (Bio-Mimetic Pathfinding)
// ============================================================================
//
// Implements flux-based pathfinding inspired by the slime mold
// Physarum polycephalum. The algorithm finds "robust" semantic paths
// between concepts by simulating fluid flow through a network of
// adaptive tubes.
//
// Algorithm Overview:
//   1. Model graph edges as tubes with conductivity D_ij and length L_ij.
//   2. Fix pressure at source (p=1) and sink (p=0).
//   3. Solve for pressure at intermediate nodes via iterative relaxation
//      (Gauss-Seidel) of Kirchhoff's flow conservation equations.
//   4. Compute flux Q_ij = (D_ij / L_ij) * (p_i - p_j).
//   5. Adapt conductivities: dD/dt = f(|Q|) - μ·D  (tubes grow with
//      use and decay without it).
//   6. Repeat for N iterations. High-conductivity edges after convergence
//      form the "knowledge highway".
//
// References:
//   Tero et al., "Rules for Biologically Inspired Adaptive Network Design",
//   Science 327 (2010), pp. 439-442.
//   https://doi.org/10.1126/science.1177894
//
// ============================================================================

#pragma once

#include "apeiron/core/EventLog.hpp"
#include "apeiron/core/Graph.hpp"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace apeiron::systems {

// ---- Solver configuration ---------------------------------------------------

/// Parameters controlling the Physarum simulation.
struct PhysarumConfig {
    uint32_t iterations    = 100;   ///< Number of relaxation iterations
    float    decay_rate    = 0.1f;  ///< Conductivity decay μ (0..1)
    float    adapt_rate    = 0.1f;  ///< Learning rate for conductivity update
    float    pressure_src  = 1.0f;  ///< Fixed pressure at source node
    float    pressure_sink = 0.0f;  ///< Fixed pressure at sink node
    float    min_conductivity = 1e-6f; ///< Floor to prevent complete tube death
    uint32_t relaxation_sweeps = 5; ///< Gauss-Seidel sweeps per iteration
    float    conductivity_threshold = 0.01f; ///< Below this, edge is "dead"
};

// ---- Solver result ----------------------------------------------------------

/// Result of a Physarum solve: the discovered path network.
struct PhysarumResult {
    /// Node IDs on the strongest path from source to sink (pressure-guided
    /// greedy walk descending toward the sink). Empty if no path found.
    std::vector<uint32_t> primary_path;

    /// Bottleneck (minimum) conductivity along the primary path.
    float path_conductivity = 0.0f;

    /// Pressure field at each node after convergence.
    std::vector<float> pressures;

    /// Number of "alive" edges (conductivity > threshold) after solve.
    std::size_t alive_edges = 0;

    /// Number of iterations actually performed.
    uint32_t iterations_done = 0;
};

// ---- Physarum Solver --------------------------------------------------------

/// Solves multi-hop semantic pathfinding using Physarum-inspired flux dynamics.
///
/// Operates directly on a Graph, modifying edge conductivities in-place.
/// After solving, the caller can inspect the graph's edge conductivities
/// to find the high-flow "knowledge highway" between source and sink.
///
/// Usage:
///   PhysarumSolver solver(config);
///   PhysarumResult result = solver.solve(graph, source, sink);
///   // result.primary_path contains the strongest route.
///   // graph edges now have updated conductivities.
class PhysarumSolver {
public:
    /// Construct a solver with the given configuration.
    explicit PhysarumSolver(const PhysarumConfig& config = {});

    /// Solve for the best path network between source and sink.
    ///
    /// When a primary path is found, its edges that are still typed
    /// EdgeType::Original are re-tagged as EdgeType::Physarum so downstream
    /// consumers (TUI highlighting, STATS type counters) can identify the
    /// discovered highway. HNSW-typed edges keep their type (vector-space
    /// provenance); Hallucinated edges likewise keep their type.
    ///
    /// When @p event_log is non-null, one PhysarumSolveCompleted event is
    /// recorded after the solve (viz spec §5.5): source/target = the
    /// solve endpoints, value = the discovered highway's bottleneck
    /// conductivity (PhysarumResult::path_conductivity; 0.0 when no
    /// path was found), timestamp stamped from the log's own timeline.
    /// Trivial rejections (empty graph, out-of-range or equal
    /// endpoints) return before any computation and record nothing.
    /// With no log attached the call is bit-identical to the unwired
    /// behavior.
    ///
    /// @param graph     The graph (edge conductivities and edge types are
    ///                    modified in-place).
    /// @param source     Source node ID.
    /// @param sink       Sink/target node ID.
    /// @param event_log  Optional EventLog for viz replay.
    /// @returns Result containing the primary path and diagnostics.
    [[nodiscard]] PhysarumResult solve(
        core::Graph& graph,
        uint32_t source,
        uint32_t sink,
        core::EventLog* event_log = nullptr) const;

    /// Multi-source solve: find paths from multiple sources to a single sink.
    /// Useful for "find all paths to concept X".
    ///
    /// @param graph   The graph (conductivities modified in-place).
    /// @param sources Multiple source node IDs.
    /// @param sink    Sink/target node ID.
    /// @returns Result for the combined flow (primary_path follows strongest flux).
    [[nodiscard]] PhysarumResult solve_multi(
        core::Graph& graph,
        const std::vector<uint32_t>& sources,
        uint32_t sink) const;

    /// Access the config.
    [[nodiscard]] const PhysarumConfig& config() const noexcept { return config_; }

private:
    PhysarumConfig config_;

    /// Solve the pressure field using iterative Gauss-Seidel relaxation.
    /// Boundary conditions: source nodes get pressure_src, sink gets pressure_sink.
    void solve_pressure(
        const core::Graph& graph,
        const std::vector<bool>& is_source,
        uint32_t sink,
        std::vector<float>& pressure) const;

    /// Compute flux on each edge and update conductivities.
    void update_conductivities(
        core::Graph& graph,
        const std::vector<float>& pressure) const;

    /// Extract the primary path by pressure-guided greedy walk from source
    /// to sink: at each node prefer the unvisited conductive neighbor with
    /// the lowest pressure (flow descends source -> sink), breaking ties by
    /// highest conductivity. Falls back to pure conductivity ranking when
    /// the pressure field is empty.
    [[nodiscard]] std::vector<uint32_t> extract_path(
        const core::Graph& graph,
        uint32_t source,
        uint32_t sink,
        const std::vector<float>& pressure) const;

    /// Count edges with conductivity above the threshold.
    [[nodiscard]] std::size_t count_alive_edges(
        const core::Graph& graph) const;
};

} // namespace apeiron::systems
