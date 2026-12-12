// src/systems/PhysarumSolver.cpp
// ============================================================================
// Apeiron — Physarum Solver Implementation
// ============================================================================

#include "apeiron/systems/PhysarumSolver.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <unordered_set>

namespace apeiron::systems {

namespace {

/// Re-tag the half-edges of a primary path as EdgeType::Physarum so
/// downstream consumers (TUI highlighting, STATS type counters) can
/// identify the discovered highway. Only edges still typed Original are
/// re-tagged: HNSW edges keep their type (vector-space provenance) and
/// Hallucinated edges likewise keep theirs. Both half-edges of each
/// undirected path edge are tagged.
void tag_path_edges(core::Graph &graph, const std::vector<uint32_t> &path) {
  for (std::size_t i = 0; i + 1 < path.size(); ++i) {
    const uint32_t u = path[i];
    const uint32_t v = path[i + 1];
    for (auto &e : graph.neighbors_mut(u)) {
      if (e.target == v && e.type == core::EdgeType::Original)
        e.type = core::EdgeType::Physarum;
    }
    for (auto &e : graph.neighbors_mut(v)) {
      if (e.target == u && e.type == core::EdgeType::Original)
        e.type = core::EdgeType::Physarum;
    }
  }
}

} // anonymous namespace

// ---- Construction -----------------------------------------------------------

PhysarumSolver::PhysarumSolver(const PhysarumConfig &config)
    : config_(config) {}

// ---- Pressure field solver --------------------------------------------------

void PhysarumSolver::solve_pressure(const core::Graph &graph,
                                    const std::vector<bool> &is_source,
                                    uint32_t sink,
                                    std::vector<float> &pressure) const {
  const uint32_t n = graph.num_nodes();

  // Multiple Gauss-Seidel sweeps for convergence
  for (uint32_t sweep = 0; sweep < config_.relaxation_sweeps; ++sweep) {
    for (uint32_t u = 0; u < n; ++u) {
      // Skip boundary nodes (fixed pressure)
      if (is_source[u] || u == sink)
        continue;

      float sum_conductance = 0.0f;
      float sum_flow = 0.0f;

      for (const auto &edge : graph.neighbors(u)) {
        // Conductance G_ij = D_ij / L_ij
        float G = edge.conductivity / std::max(edge.length, 1e-9f);
        sum_conductance += G;
        sum_flow += G * pressure[edge.target];
      }

      if (sum_conductance > 1e-9f) {
        pressure[u] = sum_flow / sum_conductance;
      }
    }
  }
}

// ---- Conductivity update ----------------------------------------------------

void PhysarumSolver::update_conductivities(
    core::Graph &graph, const std::vector<float> &pressure) const {
  // For each directed edge, compute flux and adapt conductivity.
  // We process each directed half-edge independently; since the graph
  // stores both directions, the conductivity update is symmetric.
  graph.for_each_edge_mut([&](uint32_t src, core::HalfEdge &e) {
    // Flux: Q_ij = (D_ij / L_ij) * (p_i - p_j)
    float G = e.conductivity / std::max(e.length, 1e-9f);
    float flux = G * (pressure[src] - pressure[e.target]);

    // Adaptation: dD/dt = |Q| - μ·D
    // Discrete update: D_new = D_old + adapt_rate * (|Q| - decay_rate * D_old)
    float delta = std::fabs(flux) - config_.decay_rate * e.conductivity;
    e.conductivity += config_.adapt_rate * delta;

    // Clamp to minimum (prevent tube death)
    e.conductivity = std::max(e.conductivity, config_.min_conductivity);
  });
}

// ---- Path extraction --------------------------------------------------------

std::vector<uint32_t> PhysarumSolver::extract_path(
    const core::Graph &graph, uint32_t source, uint32_t sink,
    const std::vector<float> &pressure) const {
  std::vector<uint32_t> path;
  path.push_back(source);

  // Pressure-guided greedy walk: flow descends from the source (high
  // pressure) to the sink (zero pressure), so at each node prefer the
  // unvisited conductive neighbor with the LOWEST pressure. Ties — and the
  // fallback when no pressure field is available — are broken by highest
  // conductivity. This avoids the dead-ends of a pure
  // highest-conductivity walk, which can step into a low-flow branch from
  // which the sink is no longer reachable without revisiting nodes.
  std::unordered_set<uint32_t> visited;
  visited.insert(source);

  uint32_t current = source;
  const uint32_t max_hops = graph.num_nodes(); // Safety limit

  for (uint32_t step = 0; step < max_hops; ++step) {
    if (current == sink)
      break;

    // Find the best unvisited conductive neighbor
    uint32_t best_next = std::numeric_limits<uint32_t>::max();
    float best_pressure = std::numeric_limits<float>::max();
    float best_conductivity = -1.0f;

    for (const auto &edge : graph.neighbors(current)) {
      if (visited.count(edge.target))
        continue;
      if (edge.conductivity <= 0.0f)
        continue; // Broken tube — not traversable

      bool take = false;
      if (!pressure.empty()) {
        float p = pressure[edge.target];
        take = (p < best_pressure) ||
               (p == best_pressure && edge.conductivity > best_conductivity);
        if (take) {
          best_pressure = p;
          best_conductivity = edge.conductivity;
          best_next = edge.target;
        }
      } else if (edge.conductivity > best_conductivity) {
        best_conductivity = edge.conductivity;
        best_next = edge.target;
      }
    }

    if (best_next == std::numeric_limits<uint32_t>::max()) {
      // Dead end — no unvisited conductive neighbor
      break;
    }

    path.push_back(best_next);
    visited.insert(best_next);
    current = best_next;
  }

  // Only return path if we reached the sink
  if (path.back() != sink) {
    return {}; // No path found
  }

  return path;
}

// ---- Count alive edges ------------------------------------------------------

std::size_t PhysarumSolver::count_alive_edges(const core::Graph &graph) const {
  std::size_t count = 0;
  graph.for_each_edge([&](uint32_t /*src*/, const core::HalfEdge &e) {
    if (e.conductivity > config_.conductivity_threshold) {
      ++count;
    }
  });
  // Each undirected edge appears twice (as two half-edges); return half
  // to report undirected edge count. But we count directed half-edges
  // since this is more useful diagnostically.
  return count;
}

// ---- Main solver ------------------------------------------------------------

PhysarumResult PhysarumSolver::solve(core::Graph &graph, uint32_t source,
                                     uint32_t sink,
                                     core::EventLog *event_log) const {
  const uint32_t n = graph.num_nodes();
  PhysarumResult result;

  if (n == 0 || source >= n || sink >= n || source == sink) {
    return result;
  }

  // Initialize pressure field
  result.pressures.resize(n, 0.0f);
  result.pressures[source] = config_.pressure_src;
  result.pressures[sink] = config_.pressure_sink;

  // Source mask (single source)
  std::vector<bool> is_source(n, false);
  is_source[source] = true;

  // Main iteration loop
  uint32_t iter = 0;
  for (; iter < config_.iterations; ++iter) {
    // 1. Solve pressure field (Kirchhoff's law via Gauss-Seidel)
    solve_pressure(graph, is_source, sink, result.pressures);

    // 2. Update edge conductivities based on flux
    update_conductivities(graph, result.pressures);
  }

  result.iterations_done = iter;

  // Extract primary path
  result.primary_path = extract_path(graph, source, sink, result.pressures);

  // Tag the discovered highway so downstream highlighting works on real
  // data (see PhysarumSolver::solve documentation for the provenance rule).
  tag_path_edges(graph, result.primary_path);

  // Compute path conductivity (minimum conductivity along the path)
  if (result.primary_path.size() >= 2) {
    result.path_conductivity = std::numeric_limits<float>::max();
    for (std::size_t i = 0; i + 1 < result.primary_path.size(); ++i) {
      uint32_t u = result.primary_path[i];
      uint32_t v = result.primary_path[i + 1];
      for (const auto &edge : graph.neighbors(u)) {
        if (edge.target == v) {
          result.path_conductivity =
              std::min(result.path_conductivity, edge.conductivity);
          break;
        }
      }
    }
  }

  result.alive_edges = count_alive_edges(graph);

  // Tier-3 viz (spec §5.5): record the solve completion. source/target
  // are the solve endpoints; value carries the primary path's bottleneck
  // conductivity (0 when no path was found).
  if (event_log) {
    event_log->record(core::EventType::PhysarumSolveCompleted, source, sink,
                      result.path_conductivity);
  }

  return result;
}

// ---- Multi-source solver ----------------------------------------------------

PhysarumResult PhysarumSolver::solve_multi(core::Graph &graph,
                                           const std::vector<uint32_t> &sources,
                                           uint32_t sink) const {
  const uint32_t n = graph.num_nodes();
  PhysarumResult result;

  if (n == 0 || sources.empty() || sink >= n) {
    return result;
  }

  // Initialize pressure field
  result.pressures.resize(n, 0.0f);
  result.pressures[sink] = config_.pressure_sink;

  // Mark all source nodes with source pressure
  std::vector<bool> is_source(n, false);
  for (auto s : sources) {
    if (s < n && s != sink) {
      result.pressures[s] = config_.pressure_src;
      is_source[s] = true;
    }
  }

  // Main iteration loop
  uint32_t iter = 0;
  for (; iter < config_.iterations; ++iter) {
    solve_pressure(graph, is_source, sink, result.pressures);
    update_conductivities(graph, result.pressures);
  }

  result.iterations_done = iter;

  // Extract path from the source with highest total flux to sink
  float best_conductivity = -1.0f;
  for (auto s : sources) {
    if (s >= n || s == sink)
      continue;
    auto path = extract_path(graph, s, sink, result.pressures);
    if (!path.empty()) {
      // Compute min-conductivity along this path
      float path_cond = std::numeric_limits<float>::max();
      for (std::size_t i = 0; i + 1 < path.size(); ++i) {
        for (const auto &edge : graph.neighbors(path[i])) {
          if (edge.target == path[i + 1]) {
            path_cond = std::min(path_cond, edge.conductivity);
            break;
          }
        }
      }
      if (path_cond > best_conductivity) {
        best_conductivity = path_cond;
        result.primary_path = std::move(path);
        result.path_conductivity = path_cond;
      }
    }
  }

  result.alive_edges = count_alive_edges(graph);

  return result;
}

} // namespace apeiron::systems
