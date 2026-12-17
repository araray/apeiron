// include/apeiron/ui/ForceLayout.hpp
// ============================================================================
// Apeiron — ForceLayout (Fruchterman-Reingold Graph Layout)
// ============================================================================
//
// Computes 2D positions for graph nodes using the Fruchterman-Reingold
// force-directed algorithm. The algorithm models nodes as charged particles
// (repulsion) connected by springs (attraction along edges), then iteratively
// converges to an energy-minimized layout.
//
// Algorithm:
//   1. Initialize positions (random uniform, or caller-supplied seed).
//   2. For each iteration:
//      a. Repulsive forces: all node pairs push apart: f_rep = k²/d
//      b. Attractive forces: edge endpoints pull together: f_att = d²/k
//      c. Displacements clamped to temperature (simulated annealing).
//      d. Positions clamped to canvas bounds.
//      e. Temperature cools linearly toward zero.
//   3. Final positions lie within [0, width] × [0, height].
//
// Complexity: O(N² + E) per iteration with the default parameters
// (adequate for N ≤ ~5000). Setting ForceLayoutParams::barnes_hut_theta > 0
// switches repulsion to a Barnes-Hut quadtree approximation, reducing the
// per-iteration cost to O(N log N + E) at the price of a small force error.
// The quadtree itself is the public apeiron::ui::QuadTree
// (ForceLayoutBH.hpp): the machinery was extracted there verbatim, and
// this engine delegates to it per Barnes-Hut iteration, so there is ONE
// implementation (see the §2.5 notes in ForceLayoutBH.hpp for the
// include-cycle layout that forces the split).
//
// Drag pinning (viz spec §4.1.5 "the layout engine pins the dragged
// node"): pin() freezes a body — zero displacement across step() while
// its neighbors still feel its forces and re-relax around it.
//
// References:
//   Fruchterman, T.M.J. & Reingold, E.M. (1991). "Graph Drawing by
//   Force-Directed Placement." Software—Practice & Experience, 21(11).
//   Barnes, J. & Hut, P. (1986). "A hierarchical O(N log N) force-calculation
//   algorithm." Nature, 324, 446–449.
//
// Thread safety:
//   NOT thread-safe. External synchronization required.
//
// ============================================================================

#pragma once

#include "apeiron/core/Graph.hpp"

#include <cstdint>
#include <random>
#include <set>
#include <utility>
#include <vector>

namespace apeiron::ui {

// ---- Layout parameters -----------------------------------------------------

/// Configuration for the Fruchterman-Reingold layout algorithm.
struct ForceLayoutParams {
    float width         = 200.0f;  ///< Canvas width (logical units)
    float height        = 200.0f;  ///< Canvas height (logical units)
    uint32_t iterations = 100;     ///< Number of cooling iterations
    float initial_temp  = 0.0f;    ///< Initial temperature (0 = auto: √(W²+H²)/10)
    float min_temp      = 0.1f;    ///< Minimum temperature (stop condition)
    float gravity       = 1.0f;    ///< Center gravity strength (prevents drift)
    float repulsion_k   = 0.0f;    ///< Repulsion constant k (0 = auto: √(area/N))
    uint64_t seed       = 42;      ///< RNG seed for reproducible layouts

    /// Barnes-Hut opening angle θ. 0.0 (default) selects the exact O(N²)
    /// all-pairs repulsion; values > 0 approximate the repulsion of distant
    /// node groups by their center of mass (cell size / distance < θ), giving
    /// O(N log N) repulsion. Larger θ is faster but less accurate
    /// (θ ≈ 0.5 is visually indistinguishable from exact; θ ≥ 1.0 may show
    /// artifacts on clustered distributions). Negative values are treated as
    /// 0.0 (exact path).
    double barnes_hut_theta = 0.0;
};

// ---- Node position ---------------------------------------------------------

/// 2D position of a graph node in the layout.
struct NodePos {
    float x = 0.0f;
    float y = 0.0f;
};

// ---- ForceLayout -----------------------------------------------------------

/// Fruchterman-Reingold force-directed layout engine.
///
/// Usage:
/// @code
///   apeiron::core::Graph g(10);
///   // ... add edges ...
///   ForceLayout layout;
///   layout.compute(g);  // Run all iterations
///   auto pos = layout.positions();  // Get result
/// @endcode
class ForceLayout {
public:
    ForceLayout() = default;

    /// Construct with custom parameters.
    explicit ForceLayout(ForceLayoutParams params);

    // -- Configuration --------------------------------------------------------

    /// Set layout parameters. Takes effect on next compute() call.
    void set_params(ForceLayoutParams params) { params_ = params; }

    /// Get current parameters.
    [[nodiscard]] const ForceLayoutParams& params() const noexcept {
        return params_;
    }

    // -- Computation ----------------------------------------------------------

    /// Run the full layout algorithm on the given graph.
    /// After this call, positions() returns the computed layout.
    void compute(const core::Graph& graph);

    /// Initialize positions for the given graph (random placement).
    /// Call this before step() for incremental iteration.
    void init(const core::Graph& graph);

    /// Lay out an edited graph from the current positions (spec UX-02: an
    /// edit must not cost a full layout, nor move the whole picture). Nodes
    /// keep their positions by index; a new node starts at the centroid of
    /// its placed neighbours (random when it has none); then `iterations`
    /// steps cool linearly from `initial_temp`. Without current positions
    /// this is compute().
    void relax(const core::Graph& graph, uint32_t iterations, float initial_temp);

    /// Run a single iteration of the force simulation.
    /// Returns the current temperature (cooling progress indicator).
    /// Call init() first, then call step() repeatedly.
    float step();

    /// Run up to `n` iterations. Returns iterations actually performed
    /// (may be less if temperature reached min_temp).
    uint32_t step_n(uint32_t n);

    // -- Results --------------------------------------------------------------

    /// Get computed positions. Valid after compute() or init()+step().
    [[nodiscard]] const std::vector<NodePos>& positions() const noexcept {
        return pos_;
    }

    /// Get a mutable reference to positions (for external seeding).
    [[nodiscard]] std::vector<NodePos>& positions_mut() noexcept {
        return pos_;
    }

    /// Current temperature (cooling state).
    [[nodiscard]] float temperature() const noexcept { return temp_; }

    /// Current iteration count.
    [[nodiscard]] uint32_t iteration() const noexcept { return iteration_; }

    /// Compute the total energy of the system (sum of all forces).
    /// Useful for convergence monitoring.
    [[nodiscard]] float total_energy() const;

    // -- Utility --------------------------------------------------------------

    /// Normalize positions to fill [margin, width-margin] × [margin, height-margin].
    /// Useful after layout to map to pixel coordinates.
    void normalize(float margin = 5.0f);

    /// Map layout positions to integer pixel coordinates, clamped to
    /// [0, canvas_w) × [0, canvas_h). Applies normalize() first.
    [[nodiscard]] std::vector<std::pair<uint32_t, uint32_t>>
    to_pixels(uint32_t canvas_w, uint32_t canvas_h, float margin = 5.0f) const;

    // -- Drag pinning (§4.1.5) -----------------------------------------------

    /// Pin a node: it keeps its position and gets zero displacement across
    /// step() while neighbors still feel its forces and re-relax around
    /// it. Ids that cannot name a node of the currently bound graph are
    /// ignored honestly (a no-op); with no graph bound yet the id is
    /// remembered for the next init(). Pins survive set_params() and
    /// init() — they are caller-owned interaction state, cleared only by
    /// unpin()/clear_pins().
    void pin(uint32_t id);

    /// Release a pinned node (never-pinned ids are a no-op).
    void unpin(uint32_t id);

    /// Release every pin.
    void clear_pins();

    /// The pinned node ids — exactly what the caller pinned. Entries
    /// beyond the bound graph's node count can never match a body and
    /// are therefore inert.
    [[nodiscard]] const std::set<uint32_t>& pinned() const noexcept {
        return pins_;
    }

private:
    ForceLayoutParams params_;
    const core::Graph* graph_ = nullptr;

    std::vector<NodePos> pos_;        ///< Current node positions
    std::vector<NodePos> disp_;       ///< Per-node displacement accumulators

    float temp_      = 0.0f;          ///< Current temperature
    float k_         = 1.0f;          ///< Optimal spring length
    float k_sq_      = 1.0f;          ///< k² (cached for repulsion)
    uint32_t iteration_ = 0;
    float cool_rate_  = 0.0f;         ///< Temperature decrement per iteration

    std::mt19937 rng_;
    std::set<uint32_t> pins_;          ///< Pinned node ids (§4.1.5)

    /// Compute repulsive forces: Barnes-Hut approximation when
    /// params_.barnes_hut_theta > 0, exact all-pairs otherwise. The
    /// Barnes-Hut path delegates to the public QuadTree
    /// (ForceLayoutBH.hpp) — one implementation, reached through the
    /// .cpp to keep this header cycle-free.
    void apply_repulsion();

    /// Exact all-pairs repulsion: O(N²) per iteration.
    void apply_repulsion_exact();

    /// Barnes-Hut repulsion: build the quadtree, then visit it once per body.
    void apply_repulsion_barnes_hut();

    /// Compute attractive forces along edges.
    void apply_attraction();

    /// Apply center gravity to prevent drift.
    void apply_gravity();

    /// Apply displacements with temperature clamping and boundary enforcement.
    void apply_displacements();
};

} // namespace apeiron::ui
