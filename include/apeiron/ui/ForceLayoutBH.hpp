// include/apeiron/ui/ForceLayoutBH.hpp
// ============================================================================
// Apeiron — Barnes-Hut quadtree + drop-in layout engine (viz spec §2.5,
// phase 8b item 2; drag pinning §4.1.5)
// ============================================================================
//
// The spec §2.5.2 sketch lands here in three pieces:
//
//   1. QuadTree — the O(N log N) repulsion approximation as a PUBLIC
//      class: build() over positions, compute_force() per body, clear().
//      It is the ONE quadtree implementation: the machinery was
//      extracted verbatim from ForceLayout's private quadtree (the
//      proven theta-pinned code: body chains for coincident points, a
//      min-cell floor so degenerate inputs terminate, the s/d < θ
//      far-cell test), and ForceLayout delegates to it per Barnes-Hut
//      iteration, so exact-vs-θ behavior is bit-identical to the
//      engine the existing tests pin.
//
//   2. ForceLayoutBHParams : ForceLayoutParams — the sketch's params
//      struct with `theta` (§2.5.3 opening angle; 0.8 default).
//
//   3. ForceLayoutBH — the spec's drop-in: the IDENTICAL public API as
//      ForceLayout (compute/init/step/step_n/positions/positions_mut/
//      temperature/iteration/total_energy/normalize/to_pixels, plus the
//      §4.1.5 pin surface).
//
// Deviations from the sketch, by design (documented where they bite):
//
//   - compute_force() takes a trailing `self` body index. The sketch
//     omits it, but self-exclusion is required: the body the force is
//     computed for must not repel itself (leaf chains may hold it).
//
//   - Node keeps the cell corner (x0, y0) the sketch omitted — quadrant
//     routing needs cell bounds — and `body_index` is the head of a
//     leaf body CHAIN rather than a single body: when bodies share a
//     cell at or below the min-cell floor they chain and interact
//     exactly, which is what makes all-coincident inputs terminate
//     instead of recursing forever. `mass` counts unit-mass bodies,
//     so it is the subtree's body count.
//
//   - ForceLayoutBH is a wrapper, not a second engine: it owns a
//     ForceLayout and forwards every call, copying `theta` into the
//     engine's barnes_hut_theta (the engine's approximation switch
//     already exists and is pinned by tests, so there is exactly one
//     engine implementation to keep honest). The sketch's private
//     field list (its own pos_/disp_/rng_) is therefore not
//     reproduced; the fields live once, inside the wrapped engine.
//
// Dependency note: this header includes ForceLayout.hpp (for
// NodePos / ForceLayoutParams / the engine). ForceLayout.hpp must NOT
// include this one back — the inheritance above closes the cycle — so
// ForceLayout reaches the QuadTree only through its .cpp.
//
// Thread safety:
//   NOT thread-safe. External synchronization required.
//
// ============================================================================

#pragma once

#include "apeiron/ui/ForceLayout.hpp"

#include <cstdint>
#include <set>
#include <utility>
#include <vector>

namespace apeiron::ui {

// ---- QuadTree (§2.5.2) ---------------------------------------------------

/// Barnes-Hut quadtree for O(N log N) repulsion approximation.
///
/// Usage:
/// @code
///   QuadTree qtree;
///   qtree.build(positions);
///   for (uint32_t i = 0; i < positions.size(); i++) {
///     float fx = 0.0f, fy = 0.0f;
///     qtree.compute_force(positions[i].x, positions[i].y, theta,
///                        k_sq, fx, fy, i);
///   }
/// @endcode
///
/// Contract: the positions vector passed to build() must outlive the tree
/// and stay unmutated until the next build()/clear() — body coordinates
/// are read through it during insertion (leaf-chain re-dispatch) and
/// visits. compute_force() overwrites fx/fy with the total repulsion
/// (k²/d per body, distant cells by center of mass when size/d < theta).
class QuadTree {
public:
    /// One quadtree cell: the center of mass and total charge (body
    /// count — bodies carry unit mass) of the subtree it roots, the
    /// cell bounds (sketch deviation: routing needs the corner), and up
    /// to four quadrant children. A leaf (all children -1) holds its
    /// bodies in a singly-linked chain headed by body_index and linked
    /// through body_next_; chains form only for bodies that share a
    /// cell too small to subdivide further (e.g. coincident positions).
    struct Node {
        float cx = 0.0f, cy = 0.0f;   ///< Center of mass of the subtree
        float mass = 0.0f;             ///< Total mass (bodies have unit mass)
        float size = 0.0f;              ///< Side length of the (square) cell
        int32_t body_index = -1;       ///< Leaf: head of the body chain
        int32_t children[4] = {-1, -1, -1, -1};  ///< Quadrant children
        float x0 = 0.0f, y0 = 0.0f;    ///< Corner of the cell
    };

    QuadTree() = default;

    /// Rebuild the tree over `positions` (any order; all bodies
    /// inserted). Reuses internal capacity across builds.
    void build(const std::vector<NodePos>& positions);

    /// Total repulsive force exerted on the point (px, py) by all
    /// bodies except `self`, approximating far cells by their center of
    /// mass when their size/distance ratio is below `theta`.
    /// Overwrites fx/fy. theta = 0 forces exact leaf interactions.
    void compute_force(float px, float py, float theta, float k_sq,
                       float& fx, float& fy, uint32_t self) const;

    /// Drop the tree and the borrowed positions pointer.
    void clear();

private:
    std::vector<Node> nodes_;         ///< Tree nodes (scratch, capacity reused)
    std::vector<int32_t> body_next_;  ///< Body-chain links for leaf cells
    float min_cell_ = 0.0f;           ///< Cells at or below this size are not subdivided
    const std::vector<NodePos>* points_ = nullptr;  ///< Borrowed by build()

    /// Insert body `body` at (bx, by) into the subtree rooted at
    /// `node`, subdividing leaf cells (or chaining the body) as needed.
    void insert(uint32_t node, uint32_t body, float bx, float by);

    /// Split the leaf cell `node` into four quadrant children.
    void subdivide(uint32_t node);

    /// The recursion behind compute_force() (insert/visit split kept as
    /// members, mirroring the proven ForceLayout machinery).
    void visit(uint32_t node, uint32_t self, float px, float py,
               float theta, float k_sq, float& fx, float& fy) const;
};

// ---- Parameters (§2.5.3) --------------------------------------------------

/// Barnes-Hut options layered on the Fruchterman-Reingold parameters.
/// `theta` is THE opening-angle knob here: it is copied into the
/// inherited barnes_hut_theta for the engine on every entry point, so
/// setting barnes_hut_theta directly on these params has no effect.
struct ForceLayoutBHParams : ForceLayoutParams {
    /// Barnes-Hut opening angle (§2.5.3: 0 = exact, 0.5 conservative,
    /// 0.8 default balance, >= 1 aggressive). Negative is exact, as in
    /// the engine.
    float theta = 0.8f;
};

// ---- ForceLayoutBH (§2.5.2 drop-in) ----------------------------------------

/// Barnes-Hut accelerated Fruchterman-Reingold layout: a drop-in for
/// ForceLayout with the identical public surface, delegating to the one
/// shared engine (see the header banner for the wrapper rationale).
class ForceLayoutBH {
public:
    ForceLayoutBH() = default;
    explicit ForceLayoutBH(ForceLayoutBHParams params);

    // -- Configuration --------------------------------------------------------

    /// Set layout parameters. Takes effect on next compute() call.
    void set_params(ForceLayoutBHParams params);

    /// Get current parameters.
    [[nodiscard]] const ForceLayoutBHParams& params() const noexcept {
        return bh_params_;
    }

    // -- Computation ----------------------------------------------------------

    /// Run the full layout algorithm on the given graph.
    void compute(const core::Graph& graph);

    /// Initialize positions for the given graph (random placement).
    void init(const core::Graph& graph);

    /// Run a single iteration of the force simulation.
    float step();

    /// Run up to `n` iterations. Returns iterations actually performed.
    uint32_t step_n(uint32_t n);

    // -- Results --------------------------------------------------------------

    /// Get computed positions. Valid after compute() or init()+step().
    [[nodiscard]] const std::vector<NodePos>& positions() const noexcept {
        return engine_.positions();
    }

    /// Get a mutable reference to positions (for external seeding).
    [[nodiscard]] std::vector<NodePos>& positions_mut() noexcept {
        return engine_.positions_mut();
    }

    /// Current temperature (cooling state).
    [[nodiscard]] float temperature() const noexcept {
        return engine_.temperature();
    }

    /// Current iteration count.
    [[nodiscard]] uint32_t iteration() const noexcept {
        return engine_.iteration();
    }

    /// Compute the total energy of the system.
    [[nodiscard]] float total_energy() const {
        return engine_.total_energy();
    }

    // -- Utility ---------------------------------------------------------------

    /// Normalize positions to fill [margin, width-margin] × [margin,
    /// height-margin].
    void normalize(float margin = 5.0f) { engine_.normalize(margin); }

    /// Map layout positions to integer pixel coordinates, clamped to
    /// [0, canvas_w) × [0, canvas_h). Applies normalize() first.
    [[nodiscard]] std::vector<std::pair<uint32_t, uint32_t>>
        to_pixels(uint32_t canvas_w, uint32_t canvas_h,
                 float margin = 5.0f) const {
        return engine_.to_pixels(canvas_w, canvas_h, margin);
    }

    // -- Drag pinning (§4.1.5; forwarded to the engine) -----------------------

    /// Pin a node: it keeps its position and gets zero displacement
    /// across step() while neighbors still feel its forces.
    void pin(uint32_t id) { engine_.pin(id); }

    /// Release a pinned node (never-pinned ids are a no-op).
    void unpin(uint32_t id) { engine_.unpin(id); }

    /// Release every pin.
    void clear_pins() { engine_.clear_pins(); }

    /// The pinned node ids (the set, as in the engine).
    [[nodiscard]] const std::set<uint32_t>& pinned() const noexcept {
        return engine_.pinned();
    }

private:
    ForceLayoutBHParams bh_params_;
    ForceLayout engine_;  ///< The one shared Fruchterman-Reingold engine

    /// theta → the engine's approximation switch.
    [[nodiscard]] static ForceLayoutParams engine_params(
        const ForceLayoutBHParams& p);
};

} // namespace apeiron::ui
