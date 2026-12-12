// src/ui/ForceLayout.cpp
// ============================================================================
// Apeiron — ForceLayout Implementation
// ============================================================================

#include "apeiron/ui/ForceLayout.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>

namespace apeiron::ui {

// ---- Construction ----------------------------------------------------------

ForceLayout::ForceLayout(ForceLayoutParams params) : params_(params) {}

// ---- Full computation ------------------------------------------------------

void ForceLayout::compute(const core::Graph &graph) {
  init(graph);
  step_n(params_.iterations);
}

// ---- Initialization --------------------------------------------------------

void ForceLayout::init(const core::Graph &graph) {
  graph_ = &graph;
  const uint32_t n = graph.num_nodes();

  // Initialize RNG
  rng_.seed(params_.seed);

  // Random initial positions within [margin, dim - margin]
  const float margin = 10.0f;
  std::uniform_real_distribution<float> dist_x(margin, params_.width - margin);
  std::uniform_real_distribution<float> dist_y(margin, params_.height - margin);

  pos_.resize(n);
  disp_.resize(n);
  for (uint32_t i = 0; i < n; i++) {
    pos_[i] = {dist_x(rng_), dist_y(rng_)};
  }

  // Compute optimal spring length k
  const float area = params_.width * params_.height;
  if (params_.repulsion_k > 0.0f) {
    k_ = params_.repulsion_k;
  } else {
    k_ = std::sqrt(area / static_cast<float>(std::max(n, 1u)));
  }
  k_sq_ = k_ * k_;

  // Temperature
  if (params_.initial_temp > 0.0f) {
    temp_ = params_.initial_temp;
  } else {
    temp_ = std::sqrt(params_.width * params_.width +
                      params_.height * params_.height) /
            10.0f;
  }

  // Linear cooling
  cool_rate_ = (temp_ - params_.min_temp) /
               static_cast<float>(std::max(params_.iterations, 1u));

  iteration_ = 0;
}

// ---- Single step -----------------------------------------------------------

float ForceLayout::step() {
  if (!graph_ || graph_->num_nodes() < 2)
    return 0.0f;
  if (temp_ <= params_.min_temp)
    return temp_;

  // Reset displacements
  const uint32_t n = graph_->num_nodes();
  for (uint32_t i = 0; i < n; i++) {
    disp_[i] = {0.0f, 0.0f};
  }

  // Forces
  apply_repulsion();
  apply_attraction();
  apply_gravity();

  // Apply and cool
  apply_displacements();
  temp_ = std::max(temp_ - cool_rate_, params_.min_temp);
  iteration_++;

  return temp_;
}

uint32_t ForceLayout::step_n(uint32_t n) {
  uint32_t done = 0;
  for (uint32_t i = 0; i < n; i++) {
    if (temp_ <= params_.min_temp)
      break;
    step();
    done++;
  }
  return done;
}

// ---- Repulsive forces ------------------------------------------------------

void ForceLayout::apply_repulsion() {
  if (params_.barnes_hut_theta > 0.0)
    apply_repulsion_barnes_hut();
  else
    apply_repulsion_exact();
}

// Exact all-pairs repulsion: O(N²).
void ForceLayout::apply_repulsion_exact() {
  const uint32_t n = graph_->num_nodes();
  constexpr float kEpsilon = 0.01f;

  for (uint32_t i = 0; i < n; i++) {
    for (uint32_t j = i + 1; j < n; j++) {
      float dx = pos_[i].x - pos_[j].x;
      float dy = pos_[i].y - pos_[j].y;
      float dist_sq = dx * dx + dy * dy;
      if (dist_sq < kEpsilon)
        dist_sq = kEpsilon;
      const float dist = std::sqrt(dist_sq);

      // Repulsive force: k²/d
      const float force = k_sq_ / dist;
      const float fx = (dx / dist) * force;
      const float fy = (dy / dist) * force;

      disp_[i].x += fx;
      disp_[i].y += fy;
      disp_[j].x -= fx;
      disp_[j].y -= fy;
    }
  }
}

// ---- Barnes-Hut repulsion (O(N log N)) ------------------------------------

void ForceLayout::apply_repulsion_barnes_hut() {
  const uint32_t n = graph_->num_nodes();
  build_quadtree();

  const float theta = static_cast<float>(params_.barnes_hut_theta);
  for (uint32_t i = 0; i < n; i++) {
    float fx = 0.0f, fy = 0.0f;
    qvisit(0, i, pos_[i].x, pos_[i].y, theta, fx, fy);
    disp_[i].x += fx;
    disp_[i].y += fy;
  }
}

void ForceLayout::build_quadtree() {
  const uint32_t n = graph_->num_nodes();
  qtree_.clear();
  body_next_.assign(n, -1);
  if (n == 0)
    return;

  // Bounding box of all positions, padded to a square root cell
  float min_x = pos_[0].x, max_x = pos_[0].x;
  float min_y = pos_[0].y, max_y = pos_[0].y;
  for (const auto &p : pos_) {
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
  quad_min_cell_ = size * 1e-4f;

  if (qtree_.capacity() < 4 * n + 1)
    qtree_.reserve(4 * n + 1);
  QuadNode root;
  root.x0 = min_x;
  root.y0 = min_y;
  root.size = size;
  qtree_.push_back(root);

  for (uint32_t i = 0; i < n; i++)
    qinsert(0, i);
}

void ForceLayout::qinsert(uint32_t node, uint32_t body) {
  // Fold the body into this node's center of mass
  {
    QuadNode &q = qtree_[node];
    if (q.count == 0) {
      q.cx = pos_[body].x;
      q.cy = pos_[body].y;
    } else {
      const float c = static_cast<float>(q.count);
      q.cx = (q.cx * c + pos_[body].x) / (c + 1.0f);
      q.cy = (q.cy * c + pos_[body].y) / (c + 1.0f);
    }
    q.count++;
  }

  QuadNode &q = qtree_[node];
  if (q.child[0] == -1) {
    // Leaf cell: take the body directly, subdivide on the second body, or
    // (for cells too small to subdivide) chain it behind the current head.
    if (q.first_body == -1) {
      q.first_body = static_cast<int32_t>(body);
      return;
    }
    if (q.size > quad_min_cell_) {
      const uint32_t existing = static_cast<uint32_t>(q.first_body);
      q.first_body = -1;
      qsubdivide(node);
      // qtree_[node] may have moved during qsubdivide; re-index below
      const float mid_x = qtree_[node].x0 + qtree_[node].size * 0.5f;
      const float mid_y = qtree_[node].y0 + qtree_[node].size * 0.5f;
      const int quad_existing = (pos_[existing].x >= mid_x ? 1 : 0) |
                                (pos_[existing].y >= mid_y ? 2 : 0);
      qinsert(static_cast<uint32_t>(qtree_[node].child[quad_existing]), existing);
      const int quad_body = (pos_[body].x >= mid_x ? 1 : 0) |
                            (pos_[body].y >= mid_y ? 2 : 0);
      qinsert(static_cast<uint32_t>(qtree_[node].child[quad_body]), body);
      return;
    }
    body_next_[body] = q.first_body;
    q.first_body = static_cast<int32_t>(body);
    return;
  }

  // Interior cell: descend into the matching quadrant
  const float mid_x = q.x0 + q.size * 0.5f;
  const float mid_y = q.y0 + q.size * 0.5f;
  const int quad = (pos_[body].x >= mid_x ? 1 : 0) |
                   (pos_[body].y >= mid_y ? 2 : 0);
  qinsert(static_cast<uint32_t>(q.child[quad]), body);
}

void ForceLayout::qsubdivide(uint32_t node) {
  // Capture by value: resizing qtree_ may relocate the nodes
  const float x0 = qtree_[node].x0;
  const float y0 = qtree_[node].y0;
  const float half = qtree_[node].size * 0.5f;
  const uint32_t base = static_cast<uint32_t>(qtree_.size());
  qtree_.resize(base + 4);
  for (uint32_t c = 0; c < 4; c++) {
    QuadNode &child = qtree_[base + c];
    child.x0 = x0 + ((c & 1u) != 0u ? half : 0.0f);
    child.y0 = y0 + ((c >> 1) != 0u ? half : 0.0f);
    child.size = half;
    qtree_[node].child[c] = static_cast<int32_t>(base + c);
  }
}

void ForceLayout::qvisit(uint32_t node, uint32_t self, float px, float py,
                         float theta, float &fx, float &fy) const {
  constexpr float kEpsilon = 0.01f;
  const QuadNode &q = qtree_[node];
  if (q.count == 0)
    return;

  const float dx = px - q.cx;
  const float dy = py - q.cy;
  float dist_sq = dx * dx + dy * dy;
  if (dist_sq < kEpsilon)
    dist_sq = kEpsilon;
  const float dist = std::sqrt(dist_sq);

  if (q.child[0] == -1) {
    // Leaf: exact interaction with each body in the chain
    for (int32_t b = q.first_body; b != -1;) {
      const uint32_t bi = static_cast<uint32_t>(b);
      if (bi != self) {
        const float bx = px - pos_[bi].x;
        const float by = py - pos_[bi].y;
        float bdist_sq = bx * bx + by * by;
        if (bdist_sq < kEpsilon)
          bdist_sq = kEpsilon;
        const float bdist = std::sqrt(bdist_sq);
        const float force = k_sq_ / bdist;
        fx += (bx / bdist) * force;
        fy += (by / bdist) * force;
      }
      b = body_next_[bi];
    }
    return;
  }

  if (q.size / dist < theta) {
    // Far cell: approximate by its center of mass and total charge
    const float force = k_sq_ * static_cast<float>(q.count) / dist;
    fx += (dx / dist) * force;
    fy += (dy / dist) * force;
    return;
  }

  for (int c = 0; c < 4; c++)
    qvisit(static_cast<uint32_t>(q.child[c]), self, px, py, theta, fx, fy);
}

// ---- Attractive forces (O(E)) ---------------------------------------------

void ForceLayout::apply_attraction() {
  const uint32_t n = graph_->num_nodes();
  constexpr float kEpsilon = 0.01f;

  for (uint32_t u = 0; u < n; u++) {
    for (const auto &e : graph_->neighbors(u)) {
      const uint32_t v = e.target;
      if (v <= u)
        continue; // Process each undirected edge once

      float dx = pos_[u].x - pos_[v].x;
      float dy = pos_[u].y - pos_[v].y;
      float dist = std::sqrt(dx * dx + dy * dy);
      if (dist < kEpsilon)
        dist = kEpsilon;

      // Attractive force: d²/k (scaled by edge weight for stronger links)
      const float force = (dist * dist) / k_ * e.weight;
      const float fx = (dx / dist) * force;
      const float fy = (dy / dist) * force;

      disp_[u].x -= fx;
      disp_[u].y -= fy;
      disp_[v].x += fx;
      disp_[v].y += fy;
    }
  }
}

// ---- Center gravity --------------------------------------------------------

void ForceLayout::apply_gravity() {
  if (params_.gravity <= 0.0f)
    return;

  const float cx = params_.width / 2.0f;
  const float cy = params_.height / 2.0f;
  const uint32_t n = graph_->num_nodes();
  constexpr float kEpsilon = 0.01f;

  for (uint32_t i = 0; i < n; i++) {
    const float dx = pos_[i].x - cx;
    const float dy = pos_[i].y - cy;
    const float dist = std::sqrt(dx * dx + dy * dy);
    if (dist < kEpsilon)
      continue;

    // Gentle pull toward center, proportional to distance
    const float force = params_.gravity * dist / k_;
    disp_[i].x -= (dx / dist) * force;
    disp_[i].y -= (dy / dist) * force;
  }
}

// ---- Apply displacements ---------------------------------------------------

void ForceLayout::apply_displacements() {
  const uint32_t n = graph_->num_nodes();
  constexpr float kEpsilon = 0.01f;
  const float border = 2.0f;

  for (uint32_t i = 0; i < n; i++) {
    const float dx = disp_[i].x;
    const float dy = disp_[i].y;
    float mag = std::sqrt(dx * dx + dy * dy);
    if (mag < kEpsilon)
      continue;

    // Clamp displacement magnitude to temperature
    const float scale = std::min(mag, temp_) / mag;
    pos_[i].x += dx * scale;
    pos_[i].y += dy * scale;

    // Clamp to canvas bounds
    pos_[i].x = std::clamp(pos_[i].x, border, params_.width - border);
    pos_[i].y = std::clamp(pos_[i].y, border, params_.height - border);
  }
}

// ---- Total energy ----------------------------------------------------------

float ForceLayout::total_energy() const {
  if (!graph_)
    return 0.0f;
  const uint32_t n = graph_->num_nodes();
  float energy = 0.0f;
  constexpr float kEpsilon = 0.01f;

  // Repulsive energy: k²/d for all pairs
  for (uint32_t i = 0; i < n; i++) {
    for (uint32_t j = i + 1; j < n; j++) {
      const float dx = pos_[i].x - pos_[j].x;
      const float dy = pos_[i].y - pos_[j].y;
      const float dist = std::sqrt(dx * dx + dy * dy);
      if (dist > kEpsilon) {
        energy += k_sq_ / dist;
      }
    }
  }

  // Attractive energy: d²/k for edges
  for (uint32_t u = 0; u < n; u++) {
    for (const auto &e : graph_->neighbors(u)) {
      if (e.target <= u)
        continue;
      const float dx = pos_[u].x - pos_[e.target].x;
      const float dy = pos_[u].y - pos_[e.target].y;
      const float dist_sq = dx * dx + dy * dy;
      energy += dist_sq / k_;
    }
  }

  return energy;
}

// ---- Normalize positions ---------------------------------------------------

void ForceLayout::normalize(float margin) {
  if (pos_.empty())
    return;

  // Find bounding box
  float min_x = pos_[0].x, max_x = pos_[0].x;
  float min_y = pos_[0].y, max_y = pos_[0].y;
  for (const auto &p : pos_) {
    min_x = std::min(min_x, p.x);
    max_x = std::max(max_x, p.x);
    min_y = std::min(min_y, p.y);
    max_y = std::max(max_y, p.y);
  }

  // Scale to fill [margin, dim - margin]
  const float range_x = max_x - min_x;
  const float range_y = max_y - min_y;
  constexpr float kEpsilon = 0.001f;
  const float scale_x =
      (range_x > kEpsilon) ? (params_.width - 2.0f * margin) / range_x : 1.0f;
  const float scale_y =
      (range_y > kEpsilon) ? (params_.height - 2.0f * margin) / range_y : 1.0f;

  for (auto &p : pos_) {
    p.x = margin + (p.x - min_x) * scale_x;
    p.y = margin + (p.y - min_y) * scale_y;
  }
}

// ---- Map to pixel coordinates ----------------------------------------------

std::vector<std::pair<uint32_t, uint32_t>>
ForceLayout::to_pixels(uint32_t canvas_w, uint32_t canvas_h,
                       float margin) const {
  // Work on a copy to avoid mutating layout state
  std::vector<NodePos> norm = pos_;
  if (norm.empty())
    return {};

  // Find bounding box
  float min_x = norm[0].x, max_x = norm[0].x;
  float min_y = norm[0].y, max_y = norm[0].y;
  for (const auto &p : norm) {
    min_x = std::min(min_x, p.x);
    max_x = std::max(max_x, p.x);
    min_y = std::min(min_y, p.y);
    max_y = std::max(max_y, p.y);
  }

  const float range_x = max_x - min_x;
  const float range_y = max_y - min_y;
  constexpr float kEpsilon = 0.001f;

  const float target_w = static_cast<float>(canvas_w) - 2.0f * margin;
  const float target_h = static_cast<float>(canvas_h) - 2.0f * margin;
  const float scale_x = (range_x > kEpsilon) ? target_w / range_x : 1.0f;
  const float scale_y = (range_y > kEpsilon) ? target_h / range_y : 1.0f;

  std::vector<std::pair<uint32_t, uint32_t>> result;
  result.reserve(norm.size());

  for (const auto &p : norm) {
    float px = margin + (p.x - min_x) * scale_x;
    float py = margin + (p.y - min_y) * scale_y;
    px = std::clamp(px, 0.0f, static_cast<float>(canvas_w - 1));
    py = std::clamp(py, 0.0f, static_cast<float>(canvas_h - 1));
    result.emplace_back(static_cast<uint32_t>(px), static_cast<uint32_t>(py));
  }

  return result;
}

} // namespace apeiron::ui
