// src/core/Graph.cpp
// ============================================================================
// Apeiron — Graph Implementation
// ============================================================================

#include "apeiron/core/Graph.hpp"

#include <algorithm>
#include <stdexcept>
#include <string>

namespace apeiron::core {

// ---- Construction -----------------------------------------------------------

namespace {
uint32_t checked_node_count(uint32_t n) {
  if (n > Graph::kMaxNodes) {
    throw std::length_error("a graph holds at most " + std::to_string(Graph::kMaxNodes) + " nodes (asked for " +
                            std::to_string(n) + ")");
  }
  return n;
}
}  // namespace

Graph::Graph(uint32_t num_nodes) : adj_(checked_node_count(num_nodes)) {}

Graph &Graph::operator=(const Graph &other) {
  if (this != &other) {
    const uint64_t next = std::max(revision_, other.revision_) + 1;
    adj_ = other.adj_;
    edge_count_ = other.edge_count_;
    // Relations under a visible one are part of the graph (GRA-01): an
    // assignment that dropped them lost a proximity edge under a manual
    // link (review 7fea3c6 finding 07).
    suppressed_ = other.suppressed_;
    suppressed_count_ = other.suppressed_count_;
    entity_map_ = other.entity_map_;
    cn_stamp_.clear();
    cn_stamp_seq_ = 0;
    revision_ = next;
  }
  return *this;
}

Graph &Graph::operator=(Graph &&other) noexcept {
  if (this != &other) {
    const uint64_t next = std::max(revision_, other.revision_) + 1;
    adj_ = std::move(other.adj_);
    edge_count_ = other.edge_count_;
    suppressed_ = std::move(other.suppressed_);
    suppressed_count_ = other.suppressed_count_;
    other.suppressed_.clear();
    other.suppressed_count_ = 0;
    entity_map_ = std::move(other.entity_map_);
    cn_stamp_.clear();
    cn_stamp_seq_ = 0;
    revision_ = next;
    other.edge_count_ = 0;
    ++other.revision_;
  }
  return *this;
}

// ---- Node management --------------------------------------------------------

uint32_t Graph::add_node() {
  checked_node_count(static_cast<uint32_t>(adj_.size()) + 1);
  auto id = static_cast<uint32_t>(adj_.size());
  adj_.emplace_back();
  ++revision_;
  return id;
}

void Graph::ensure_nodes(uint32_t n) {
  if (n > adj_.size()) {
    checked_node_count(n);
    adj_.resize(n);
    ++revision_;
  }
}

// ---- Relation keys ----------------------------------------------------------

uint64_t relation_key(uint64_t a, uint64_t b, EdgeType type, bool symmetric,
                      bool entity_scope) noexcept {
  if (symmetric && b < a) std::swap(a, b);
  // FNV-1a 64 over: version, scope, direction, type, a, b (little-endian).
  uint64_t h = 0xcbf29ce484222325ull;
  const auto mix = [&h](uint64_t x, int bytes) {
    for (int i = 0; i < bytes; ++i) {
      h ^= (x >> (8 * i)) & 0xffu;
      h *= 0x100000001b3ull;
    }
  };
  mix(1, 1);  // key derivation version
  mix(entity_scope ? 1 : 0, 1);
  mix(symmetric ? 0 : 1, 1);
  mix(static_cast<uint8_t>(type), 1);
  mix(a, 8);
  mix(b, 8);
  return h;
}

// ---- Edge find helper -------------------------------------------------------

auto Graph::find_edge(uint32_t u,
                      uint32_t v) -> std::vector<HalfEdge>::iterator {
  return std::find_if(adj_[u].begin(), adj_[u].end(),
                      [v](const HalfEdge &e) { return e.target == v; });
}

auto Graph::find_edge(uint32_t u, uint32_t v) const
    -> std::vector<HalfEdge>::const_iterator {
  return std::find_if(adj_[u].begin(), adj_[u].end(),
                      [v](const HalfEdge &e) { return e.target == v; });
}

// ---- Edge management --------------------------------------------------------

bool Graph::add_directed_edge(uint32_t u, uint32_t v, float weight,
                              float length, EdgeType type, float conductivity) {
  if (u >= adj_.size() || v >= adj_.size()) {
    throw std::out_of_range("Graph::add_directed_edge: node ID out of range");
  }
  const HalfEdge fresh{
      .target = v,
      .weight = weight,
      .conductivity = conductivity,
      .length = length,
      .type = type,
  };
  auto visible = find_edge(u, v);
  if (visible == adj_[u].end()) {
    adj_[u].push_back(fresh);
    ++edge_count_;
    ++revision_;
    return true;
  }
  // GRA-01: a repeat of a present relation, visible or suppressed, is a
  // repeated observation and changes nothing.
  if (visible->type == type) {
    return false;
  }
  const uint64_t key = (static_cast<uint64_t>(u) << 32) | v;
  auto& hidden = suppressed_[key];
  for (const HalfEdge& h : hidden) {
    if (h.type == type) {
      return false;
    }
  }
  // Another type on the same pair coexists: the higher precedence is
  // visible, the other is kept suppressed.
  if (relation_precedence(type) > relation_precedence(visible->type)) {
    hidden.push_back(*visible);
    *visible = fresh;
  } else {
    hidden.push_back(fresh);
  }
  ++suppressed_count_;
  ++revision_;
  return true;
}

bool Graph::add_edge(uint32_t u, uint32_t v, float weight, float length,
                     EdgeType type, float conductivity) {
  bool a = add_directed_edge(u, v, weight, length, type, conductivity);
  bool b = (u != v) ? add_directed_edge(v, u, weight, length, type,
                                       conductivity)
                    : false; // Avoid double-counting self-loops
  return a || b;
}

bool Graph::has_edge(uint32_t u, uint32_t v) const {
  if (u >= adj_.size())
    return false;
  return find_edge(u, v) != adj_[u].end();
}

bool Graph::remove_directed_edge(uint32_t u, uint32_t v) {
  if (u >= adj_.size())
    return false;
  auto it = find_edge(u, v);
  if (it == adj_[u].end())
    return false;

  // A suppressed relation of the pair takes the visible place.
  const uint64_t key = (static_cast<uint64_t>(u) << 32) | v;
  if (auto hit = suppressed_.find(key); hit != suppressed_.end()) {
    auto& hidden = hit->second;
    auto best = std::max_element(hidden.begin(), hidden.end(),
                                 [](const HalfEdge& x, const HalfEdge& y) {
                                   return relation_precedence(x.type) <
                                          relation_precedence(y.type);
                                 });
    *it = *best;
    hidden.erase(best);
    --suppressed_count_;
    if (hidden.empty()) suppressed_.erase(hit);
    ++revision_;
    return true;
  }

  // Swap-and-pop for O(1) removal
  if (it != adj_[u].end() - 1) {
    *it = adj_[u].back();
  }
  adj_[u].pop_back();
  --edge_count_;
  ++revision_;
  return true;
}

bool Graph::remove_relation(uint32_t u, uint32_t v, EdgeType type) {
  if (u >= adj_.size())
    return false;
  auto it = find_edge(u, v);
  if (it == adj_[u].end())
    return false;
  if (it->type == type)
    return remove_directed_edge(u, v);
  const uint64_t key = (static_cast<uint64_t>(u) << 32) | v;
  auto hit = suppressed_.find(key);
  if (hit == suppressed_.end())
    return false;
  auto& hidden = hit->second;
  auto h = std::find_if(hidden.begin(), hidden.end(),
                        [type](const HalfEdge& e) { return e.type == type; });
  if (h == hidden.end())
    return false;
  hidden.erase(h);
  --suppressed_count_;
  if (hidden.empty()) suppressed_.erase(hit);
  ++revision_;
  return true;
}

std::span<const HalfEdge> Graph::suppressed(uint32_t u, uint32_t v) const {
  const uint64_t key = (static_cast<uint64_t>(u) << 32) | v;
  auto hit = suppressed_.find(key);
  if (hit == suppressed_.end())
    return {};
  return hit->second;
}

void Graph::for_each_suppressed(
    const std::function<void(uint32_t src, const HalfEdge& e)>& fn) const {
  for (const auto& [key, hidden] : suppressed_) {
    for (const HalfEdge& h : hidden) {
      fn(static_cast<uint32_t>(key >> 32), h);
    }
  }
}

bool Graph::remove_edge(uint32_t u, uint32_t v) {
  bool a = remove_directed_edge(u, v);
  bool b = (u != v) ? remove_directed_edge(v, u) : false;
  return a || b;
}

// ---- Neighbor access --------------------------------------------------------

std::span<const HalfEdge> Graph::neighbors(uint32_t node) const {
  if (node >= adj_.size()) {
    throw std::out_of_range("Graph::neighbors: node ID out of range");
  }
  return adj_[node];
}

std::span<HalfEdge> Graph::neighbors_mut(uint32_t node) {
  if (node >= adj_.size()) {
    throw std::out_of_range("Graph::neighbors_mut: node ID out of range");
  }
  ++revision_;  // the caller may write through the span
  return adj_[node];
}

uint32_t Graph::degree(uint32_t node) const {
  if (node >= adj_.size())
    return 0;
  return static_cast<uint32_t>(adj_[node].size());
}

// ---- Bulk access ------------------------------------------------------------

void Graph::for_each_edge(
    std::function<void(uint32_t, const HalfEdge &)> fn) const {
  for (uint32_t u = 0; u < adj_.size(); ++u) {
    for (const auto &e : adj_[u]) {
      fn(u, e);
    }
  }
}

void Graph::for_each_edge_mut(std::function<void(uint32_t, HalfEdge &)> fn) {
  ++revision_;
  for (uint32_t u = 0; u < adj_.size(); ++u) {
    for (auto &e : adj_[u]) {
      fn(u, e);
    }
  }
}

// ---- Graph construction helpers ---------------------------------------------

std::vector<uint32_t> Graph::common_neighbors(uint32_t u, uint32_t v) const {
  std::vector<uint32_t> result;
  if (u >= adj_.size() || v >= adj_.size())
    return result;

  // Stamp-set intersection: stamp every target of the larger list into a
  // generation-stamped membership array, then scan the smaller list —
  // O(deg(u) + deg(v)) instead of the old nested O(deg(u) * deg(v)) loop.
  const auto &nbrs_u = adj_[u];
  const auto &nbrs_v = adj_[v];

  // Preserve the historical result ordering: iterate the smaller list in
  // adjacency order and keep the entries present in the larger one.
  const auto *probe = &nbrs_u;
  const auto *lookup = &nbrs_v;
  if (probe->size() > lookup->size()) {
    std::swap(probe, lookup);
  }

  if (cn_stamp_.size() < adj_.size()) {
    cn_stamp_.resize(adj_.size(), 0);
  }
  if (++cn_stamp_seq_ == 0) {
    // Generation counter wrapped: clear all stamps before reuse.
    std::fill(cn_stamp_.begin(), cn_stamp_.end(), 0);
    cn_stamp_seq_ = 1;
  }
  const uint32_t stamp = cn_stamp_seq_;
  for (const auto &e : *lookup) {
    cn_stamp_[e.target] = stamp;
  }
  for (const auto &e : *probe) {
    if (cn_stamp_[e.target] == stamp) {
      result.push_back(e.target);
    }
  }

  return result;
}

void Graph::clear_edges() {
  ++revision_;
  for (auto &adj : adj_) {
    adj.clear();
  }
  edge_count_ = 0;
  suppressed_.clear();
  suppressed_count_ = 0;
}

void Graph::clear() {
  ++revision_;
  adj_.clear();
  edge_count_ = 0;
  suppressed_.clear();
  suppressed_count_ = 0;
  entity_map_.clear();
}

// ---- Entity mapping ---------------------------------------------------------

void Graph::set_entity_map(uint32_t node, EntityId eid) {
  if (node >= adj_.size()) {
    throw std::out_of_range("set_entity_map: node " + std::to_string(node) + " is past the graph's " +
                            std::to_string(adj_.size()) + " nodes");
  }
  ++revision_;
  if (node >= entity_map_.size()) {
    entity_map_.resize(node + 1, kInvalidEntity);
  }
  entity_map_[node] = eid;
}

EntityId Graph::node_entity(uint32_t node) const {
  if (node >= entity_map_.size())
    return kInvalidEntity;
  return entity_map_[node];
}

} // namespace apeiron::core
