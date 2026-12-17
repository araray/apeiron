// src/ui/ForceLayout.cpp
// ============================================================================
// Apeiron — ForceLayout Implementation
// ============================================================================

#include "apeiron/ui/ForceLayout.hpp"
// The public QuadTree (viz spec §2.5.2): the extracted quadtree machinery
// this engine delegates its Barnes-Hut path to. Included here, never in
// ForceLayout.hpp — ForceLayoutBH.hpp inherits ForceLayoutParams from
// that header, so the include direction is one-way by necessity.
#include "apeiron/ui/ForceLayoutBH.hpp"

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

// ---- Warm start --------------------------------------------------------------

void ForceLayout::relax(const core::Graph &graph, uint32_t iterations, float initial_temp) {
  const uint32_t n = graph.num_nodes();
  if (pos_.empty() || n == 0) {
    compute(graph);
    return;
  }
  std::vector<NodePos> kept = std::move(pos_);
  const uint32_t placed = static_cast<uint32_t>(std::min<std::size_t>(kept.size(), n));
  init(graph);  // k, temperature and a seeded random fallback for new nodes
  for (uint32_t i = 0; i < placed; ++i) pos_[i] = kept[i];
  for (uint32_t i = placed; i < n; ++i) {
    float sx = 0.0f, sy = 0.0f;
    uint32_t c = 0;
    for (const auto &e : graph.neighbors(i)) {
      if (e.target < placed) {
        sx += pos_[e.target].x;
        sy += pos_[e.target].y;
        ++c;
      }
    }
    if (c > 0) pos_[i] = {sx / static_cast<float>(c), sy / static_cast<float>(c)};
  }
  temp_ = std::max(initial_temp, params_.min_temp);
  cool_rate_ = (temp_ - params_.min_temp) / static_cast<float>(std::max(iterations, 1u));
  iteration_ = 0;
  step_n(iterations);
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
//
// Delegates to the public QuadTree (ForceLayoutBH.cpp): build over the
// current positions, then one traversal per body. The tree is rebuilt
// every Barnes-Hut iteration — as before — with the scratch vectors
// living inside the QuadTree object (capacity is reused across the
// builds of one instance; the traversal dominates the cost by far).

void ForceLayout::apply_repulsion_barnes_hut() {
  const uint32_t n = graph_->num_nodes();
  QuadTree qtree;
  qtree.build(pos_);

  const float theta = static_cast<float>(params_.barnes_hut_theta);
  for (uint32_t i = 0; i < n; i++) {
    float fx = 0.0f, fy = 0.0f;
    qtree.compute_force(pos_[i].x, pos_[i].y, theta, k_sq_, fx, fy, i);
    disp_[i].x += fx;
    disp_[i].y += fy;
  }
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
    // §4.1.5: pinned bodies get zero displacement and keep their
    // position (their forces still act on every neighbor).
    if (pins_.count(i) != 0)
      continue;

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

// ---- Drag pinning (§4.1.5) -------------------------------------------------

void ForceLayout::pin(uint32_t id) {
  // Ids that cannot name a node of the bound graph are a no-op; before
  // any init() the id is remembered and applies once a graph with that
  // many nodes arrives. Stale ids never match a body in step().
  if (graph_ != nullptr && id >= graph_->num_nodes())
    return;
  pins_.insert(id);
}

void ForceLayout::unpin(uint32_t id) { pins_.erase(id); }

void ForceLayout::clear_pins() { pins_.clear(); }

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
