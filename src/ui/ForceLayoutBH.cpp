// src/ui/ForceLayoutBH.cpp
// ============================================================================
// Apeiron — Barnes-Hut quadtree + drop-in ForceLayoutBH (viz spec §2.5,
// phase 8b item 2)
// ============================================================================
//
// The quadtree recursion below was extracted VERBATIM from ForceLayout's
// private machinery (the theta-pinned code): identical cell layout,
// identical body-chain handling for coincident points, identical
// s/d < θ far-cell test, identical kEpsilon clamps — so the engine's
// exact-vs-θ behavior is unchanged (the existing ForceLayout theta tests
// pin it). ForceLayout::apply_repulsion_barnes_hut() delegates here.
//
// ForceLayoutBH itself forwards to a ForceLayout engine (one engine
// implementation), copying params.theta into the engine's
// barnes_hut_theta at every entry point that can change them.
//
// ============================================================================

#include "apeiron/ui/ForceLayoutBH.hpp"

#include <algorithm>
#include <cmath>

namespace apeiron::ui {

// ---- QuadTree ---------------------------------------------------------------

void QuadTree::build(const std::vector<NodePos> &positions) {
  clear();
  points_ = &positions;

  const uint32_t n = static_cast<uint32_t>(positions.size());
  if (n == 0)
    return;

  body_next_.assign(n, -1);

  // Bounding box of all positions, padded to a square root cell
  float min_x = positions[0].x, max_x = positions[0].x;
  float min_y = positions[0].y, max_y = positions[0].y;
  for (const auto &p : positions) {
    min_x = std::min(min_x, p.x);
    max_x = std::max(max_x, p.x);
    min_y = std::min(min_y, p.y);
    max_y = std::max(max_y, p.y);
  }
  float size = std::max(max_x - min_x, max_y - min_y);
  if (size <= 0.0f)
    size = 1.0f; // Degenerate case: all bodies coincide

  // Cells no larger than this are not subdivided further; bodies sharing
  // such a cell are kept in a chain and interact exactly.
  min_cell_ = size * 1e-4f;

  if (nodes_.capacity() < 4 * n + 1)
    nodes_.reserve(4 * n + 1);
  Node root;
  root.x0 = min_x;
  root.y0 = min_y;
  root.size = size;
  nodes_.push_back(root);

  for (uint32_t i = 0; i < n; i++)
    insert(0, i, positions[i].x, positions[i].y);
}

void QuadTree::clear() {
  nodes_.clear();
  body_next_.clear();
  min_cell_ = 0.0f;
  points_ = nullptr;
}

void QuadTree::insert(uint32_t node, uint32_t body, float bx, float by) {
  // Fold the body into this node's center of mass (unit-mass bodies:
  // the running mass is the body count)
  {
    Node &q = nodes_[node];
    if (q.mass == 0.0f) {
      q.cx = bx;
      q.cy = by;
    } else {
      const float c = q.mass;
      q.cx = (q.cx * c + bx) / (c + 1.0f);
      q.cy = (q.cy * c + by) / (c + 1.0f);
    }
    q.mass += 1.0f;
  }

  Node &q = nodes_[node];
  if (q.children[0] == -1) {
    // Leaf cell: take the body directly, subdivide on the second body, or
    // (for cells too small to subdivide) chain it behind the current head.
    if (q.body_index == -1) {
      q.body_index = static_cast<int32_t>(body);
      return;
    }
    if (q.size > min_cell_) {
      const uint32_t existing = static_cast<uint32_t>(q.body_index);
      q.body_index = -1;
      subdivide(node);
      // nodes_[node] may have moved during subdivide; re-index below
      const float mid_x = nodes_[node].x0 + nodes_[node].size * 0.5f;
      const float mid_y = nodes_[node].y0 + nodes_[node].size * 0.5f;
      const float ex = (*points_)[existing].x;
      const float ey = (*points_)[existing].y;
      const int quad_existing = (ex >= mid_x ? 1 : 0) | (ey >= mid_y ? 2 : 0);
      insert(static_cast<uint32_t>(nodes_[node].children[quad_existing]),
            existing, ex, ey);
      const int quad_body = (bx >= mid_x ? 1 : 0) | (by >= mid_y ? 2 : 0);
      insert(static_cast<uint32_t>(nodes_[node].children[quad_body]), body,
            bx, by);
      return;
    }
    body_next_[body] = q.body_index;
    q.body_index = static_cast<int32_t>(body);
    return;
  }

  // Interior cell: descend into the matching quadrant
  const float mid_x = q.x0 + q.size * 0.5f;
  const float mid_y = q.y0 + q.size * 0.5f;
  const int quad = (bx >= mid_x ? 1 : 0) | (by >= mid_y ? 2 : 0);
  insert(static_cast<uint32_t>(q.children[quad]), body, bx, by);
}

void QuadTree::subdivide(uint32_t node) {
  // Capture by value: resizing nodes_ may relocate the nodes
  const float x0 = nodes_[node].x0;
  const float y0 = nodes_[node].y0;
  const float half = nodes_[node].size * 0.5f;
  const uint32_t base = static_cast<uint32_t>(nodes_.size());
  nodes_.resize(base + 4);
  for (uint32_t c = 0; c < 4; c++) {
    Node &child = nodes_[base + c];
    child.x0 = x0 + ((c & 1u) != 0u ? half : 0.0f);
    child.y0 = y0 + ((c >> 1) != 0 ? half : 0.0f);
    child.size = half;
    nodes_[node].children[c] = static_cast<int32_t>(base + c);
  }
}

void QuadTree::compute_force(float px, float py, float theta, float k_sq,
                             float &fx, float &fy, uint32_t self) const {
  fx = 0.0f;
  fy = 0.0f;
  if (nodes_.empty())
    return; // No build yet (or built over zero bodies): nothing to feel
  visit(0, self, px, py, theta, k_sq, fx, fy);
}

void QuadTree::visit(uint32_t node, uint32_t self, float px, float py,
                    float theta, float k_sq, float &fx, float &fy) const {
  constexpr float kEpsilon = 0.01f;
  const Node &q = nodes_[node];
  if (q.mass == 0.0f)
    return;

  const float dx = px - q.cx;
  const float dy = py - q.cy;
  float dist_sq = dx * dx + dy * dy;
  if (dist_sq < kEpsilon)
    dist_sq = kEpsilon;
  const float dist = std::sqrt(dist_sq);

  if (q.children[0] == -1) {
    // Leaf: exact interaction with each body in the chain
    for (int32_t b = q.body_index; b != -1;) {
      const uint32_t bi = static_cast<uint32_t>(b);
      if (bi != self) {
        const float bx = px - (*points_)[bi].x;
        const float by = py - (*points_)[bi].y;
        float bdist_sq = bx * bx + by * by;
        if (bdist_sq < kEpsilon)
          bdist_sq = kEpsilon;
        const float bdist = std::sqrt(bdist_sq);
        const float force = k_sq / bdist;
        fx += (bx / bdist) * force;
        fy += (by / bdist) * force;
      }
      b = body_next_[bi];
    }
    return;
  }

  if (q.size / dist < theta) {
    // Far cell: approximate by its center of mass and total charge
    const float force = k_sq * q.mass / dist;
    fx += (dx / dist) * force;
    fy += (dy / dist) * force;
    return;
  }

  for (int c = 0; c < 4; c++)
    visit(static_cast<uint32_t>(q.children[c]), self, px, py, theta, k_sq,
          fx, fy);
}

// ---- ForceLayoutBH ------------------------------------------------------------

ForceLayoutParams ForceLayoutBH::engine_params(const ForceLayoutBHParams &p) {
  ForceLayoutParams base = p; // slice: the inherited fields
  base.barnes_hut_theta = p.theta; // theta is THE knob (§2.5.3)
  return base;
}

ForceLayoutBH::ForceLayoutBH(ForceLayoutBHParams params)
    : bh_params_(params) {
  engine_.set_params(engine_params(params));
}

void ForceLayoutBH::set_params(ForceLayoutBHParams params) {
  bh_params_ = params;
  engine_.set_params(engine_params(params));
}

void ForceLayoutBH::compute(const core::Graph &graph) {
  engine_.set_params(engine_params(bh_params_));
  engine_.compute(graph);
}

void ForceLayoutBH::init(const core::Graph &graph) {
  engine_.set_params(engine_params(bh_params_));
  engine_.init(graph);
}

float ForceLayoutBH::step() { return engine_.step(); }

uint32_t ForceLayoutBH::step_n(uint32_t n) { return engine_.step_n(n); }

} // namespace apeiron::ui
