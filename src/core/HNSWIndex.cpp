// src/core/HNSWIndex.cpp
// ============================================================================
// Apeiron — HNSW Index Implementation
// ============================================================================
//
// Implements the HNSW insertion and search algorithms from:
//   Malkov & Yashunin, "Efficient and robust approximate nearest neighbor
//   search using Hierarchical Navigable Small World graphs", 2018.
//
// Key implementation details:
//   - Graph connectivity stored in memory-mapped arena (persistent).
//   - Layer-0 neighbors are inline in fixed-size node entries.
//   - Upper-layer neighbors are allocated from a pool at the end of the
//     graph region.
//   - Simple neighbor selection (truncated sorted list, not the heuristic
//     variant). The heuristic variant can be added in Phase 2 if needed.
//   - Search scratch (candidate heaps + visited stamps) is thread_local
//     (T2-04), so search() is safe to call from many threads at once;
//     insertion stays single-writer.
//
// ============================================================================

#include "apeiron/core/HNSWIndex.hpp"
#include "apeiron/core/HyperArena.hpp"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <string>
#include <stdexcept>

namespace apeiron::core {

// ============================================================================
// Construction
// ============================================================================

std::string HNSWIndex::header_problem(const HNSWHeader &h, std::size_t capacity) {
  const auto n = [](auto v) { return std::to_string(v); };
  if (h.M == 0) return "M is 0";
  // layer0_count and the upper counts are single bytes.
  if (h.M0 == 0 || h.M0 > 255) return "M0 is " + n(h.M0) + " (1 to 255)";
  if (h.M > 255) return "M is " + n(h.M) + " (at most 255)";
  if (h.max_layers == 0) return "max_layers is 0";
  if (h.current_max_layer > h.max_layers)
    return "current layer " + n(unsigned{h.current_max_layer}) + " is above max_layers " +
           n(unsigned{h.max_layers});
  if (h.metric > 2) return "metric " + n(unsigned{h.metric}) + " is unknown";
  if (h.max_nodes == 0) return "max_nodes is 0";
  if (h.node_count > h.max_nodes)
    return n(h.node_count) + " nodes exceed max_nodes " + n(h.max_nodes);
  if (h.node_count == 0 ? h.entry_point != kInvalidNode : h.entry_point >= h.node_count)
    return "entry point " + n(h.entry_point) + " is not one of the " + n(h.node_count) +
           " nodes";
  if (h.node_count != 0 && h.dim == 0) return "dim is 0";
  const std::size_t entry = sizeof(HNSWNodeMeta) + std::size_t{h.M0} * sizeof(uint32_t);
  const std::size_t room = capacity - sizeof(HNSWHeader); // capacity checked by the caller
  if (std::size_t{h.max_nodes} > room / entry)
    return n(h.max_nodes) + " node entries of " + n(entry) + " bytes overrun the " + n(room) +
           "-byte graph region";
  if (std::size_t{h.upper_pool_used} > room - std::size_t{h.max_nodes} * entry)
    return "the upper-layer pool's " + n(h.upper_pool_used) + " bytes overrun the graph region";
  return {};
}

HNSWIndex::HNSWIndex(HyperArena &arena, const HNSWConfig &config,
                     std::function<const float *(EntityId)> get_vector)
    : get_vector_(std::move(get_vector)),
      // T2-04: a nonzero config seed makes level assignment (and thus
      // the built graph) reproducible run-to-run; seed 0 keeps the
      // historical random_device seeding.
      rng_(config.seed != 0 ? config.seed
                             : static_cast<uint64_t>(std::random_device{}())) {
  arena_ = &arena;
  std::byte *base = arena.graph_base();
  // T2-01: the edge store is carved from the graph-region tail; HNSW must
  // size itself against the space below it. The ceiling is read live from
  // the superblock, so a store carved after this index was constructed
  // (legacy migration) is respected too.
  std::size_t capacity = graph_region_ceiling();

  if (capacity < sizeof(HNSWHeader) + 64) {
    throw std::runtime_error("Graph region too small for HNSW index");
  }

  header_ = reinterpret_cast<HNSWHeader *>(base);

  // A graph region that was never written is all zeros: only then is a
  // fresh index laid down. Any other magic is a damaged header, and
  // initializing over it would silently wipe a populated index (or, on a
  // read-only mapping, fault on the first write).
  const bool is_new = header_->magic == 0;
  if (!is_new && header_->magic != kHNSWMagic) {
    char found[16];
    std::snprintf(found, sizeof found, "0x%08x", header_->magic);
    throw std::runtime_error(std::string("damaged HNSW index: the graph region's header has magic ") +
                             found + ", not HNSW; restore the arena from a backup or rebuild it");
  }
  if (is_new && arena.read_only()) {
    throw std::runtime_error("the arena has no HNSW index, and a read-only open cannot create one");
  }

  if (is_new) {
    // Spec v1.1 "Repairing HNSW" step 1: validate before narrowing.
    if (const std::string why = config.error(); !why.empty()) {
      throw std::invalid_argument(why);
    }
    // ---- Initialize fresh HNSW header ----
    std::memset(header_, 0, sizeof(HNSWHeader));
    header_->magic = kHNSWMagic;
    header_->entry_point = kInvalidNode;
    header_->current_max_layer = 0;
    header_->max_layers = config.max_layers;
    header_->M = config.M;
    header_->M0 = config.M0();
    header_->ef_construction = config.ef_construction;
    header_->ef_search = config.ef_search;
    header_->dim = config.dim;
    header_->metric = static_cast<uint8_t>(config.metric);
    header_->selection = static_cast<uint8_t>(config.selection);
    header_->mL = config.mL();
    header_->node_count = 0;
    header_->upper_pool_used = 0;

    // Compute max_nodes from available space.
    // Layout: header | node_entries | upper_pool
    // node_entry_size = sizeof(HNSWNodeMeta) + M0 * sizeof(uint32_t)
    node_entry_size_ = sizeof(HNSWNodeMeta) +
                       static_cast<std::size_t>(header_->M0) * sizeof(uint32_t);

    // Reserve 20% of post-header space for upper pool
    std::size_t usable = capacity - sizeof(HNSWHeader);
    std::size_t nodes_budget = (usable * 80) / 100;

    uint32_t max_n = static_cast<uint32_t>(nodes_budget / node_entry_size_);
    if (max_n == 0) {
      throw std::runtime_error("Graph region too small to hold any HNSW nodes");
    }

    header_->max_nodes = max_n;

    // Set pointers
    nodes_base_ = base + sizeof(HNSWHeader);
    upper_base_ =
        nodes_base_ + static_cast<std::size_t>(max_n) * node_entry_size_;

    // Zero the node entries
    std::memset(nodes_base_, 0,
                static_cast<std::size_t>(max_n) * node_entry_size_);

    // Record used graph space (header only — nodes/pool start empty)
    sync_graph_used();
  } else {
    // ---- Reopen existing HNSW index ----
    // Every header field that becomes a size, a count or a pointer is
    // checked against the region before it is used: a damaged header is
    // refused here instead of steering reads outside the mapping.
    // Measured against the whole graph region: an index built before the
    // edge store was carved from the region's tail (legacy migration) was
    // sized against all of it, and every byte of the region is mapped.
    if (const std::string why = header_problem(*header_, arena.graph_capacity()); !why.empty()) {
      throw std::runtime_error("damaged HNSW index: " + why);
    }
    // Distances read header_->dim floats from each stored vector, which
    // holds the arena's width: a header claiming more would read past it.
    if (config.dim != 0 && header_->dim != config.dim) {
      throw std::runtime_error("damaged HNSW index: its dimension " + std::to_string(header_->dim) +
                               " is not the arena's " + std::to_string(config.dim));
    }

    node_entry_size_ = sizeof(HNSWNodeMeta) +
                       static_cast<std::size_t>(header_->M0) * sizeof(uint32_t);

    nodes_base_ = base + sizeof(HNSWHeader);
    upper_base_ = nodes_base_ + static_cast<std::size_t>(header_->max_nodes) *
                                    node_entry_size_;

    // Recompute used graph space from the persisted header (also repairs
    // arenas written by older builds that recorded full capacity).
    sync_graph_used();
  }
}

uint64_t HNSWIndex::node_room(const HyperArena& arena, const HNSWConfig& config) {
  std::size_t capacity = arena.graph_capacity();
  const Superblock &sb = arena.superblock();
  if (sb.edge_store_offset != 0 && sb.edge_store_capacity != 0) {
    capacity -= static_cast<std::size_t>(sb.edge_store_capacity);
  }
  if (capacity < sizeof(HNSWHeader) + 64) return 0;
  const auto *header = reinterpret_cast<const HNSWHeader *>(arena.graph_base());
  if (header->magic == kHNSWMagic) {
    const std::size_t entry = sizeof(HNSWNodeMeta) +
                              static_cast<std::size_t>(header->M0) * sizeof(uint32_t);
    // The persisted cap, and the live ceiling below an edge store.
    const uint64_t by_header = header->max_nodes > header->node_count
                                   ? header->max_nodes - header->node_count : 0;
    const std::size_t used = sizeof(HNSWHeader) +
                             static_cast<std::size_t>(header->node_count) * entry;
    const uint64_t by_ceiling = capacity > used ? (capacity - used) / entry : 0;
    return std::min(by_header, by_ceiling);
  }
  const std::size_t entry = sizeof(HNSWNodeMeta) +
                            static_cast<std::size_t>(config.M0()) * sizeof(uint32_t);
  return ((capacity - sizeof(HNSWHeader)) * 80 / 100) / entry;
}

std::size_t HNSWIndex::graph_region_ceiling() const noexcept {
  std::size_t capacity = arena_->graph_capacity();
  const Superblock &sb = arena_->superblock();
  if (sb.edge_store_offset != 0 && sb.edge_store_capacity != 0) {
    capacity -= static_cast<std::size_t>(sb.edge_store_capacity);
  }
  return capacity;
}

void HNSWIndex::sync_graph_used() noexcept {
  // A read-only mapping faults on ANY write — even a same-value write —
  // so never touch the superblock when the arena was opened read-only.
  if (arena_->read_only()) return;
  const std::size_t used =
      sizeof(HNSWHeader) +
      static_cast<std::size_t>(header_->node_count) * node_entry_size_ +
      static_cast<std::size_t>(header_->upper_pool_used);
  // Skip the write when the persisted value is already current: re-attaching
  // to an up-to-date arena must not dirty the mapping.
  if (static_cast<std::size_t>(arena_->graph_used()) == used) return;
  arena_->set_graph_used(used);
}

// ============================================================================
// Accessors
// ============================================================================

uint32_t HNSWIndex::node_count() const noexcept { return header_->node_count; }
uint32_t HNSWIndex::max_nodes() const noexcept { return header_->max_nodes; }
uint8_t HNSWIndex::current_max_layer() const noexcept {
  return header_->current_max_layer;
}
uint32_t HNSWIndex::dim() const noexcept { return header_->dim; }
uint32_t HNSWIndex::entry_point() const noexcept {
  return header_->entry_point;
}
void HNSWIndex::set_ef_search(uint16_t ef) noexcept { header_->ef_search = ef; }

simd::Metric HNSWIndex::metric() const noexcept {
  return static_cast<simd::Metric>(header_->metric);
}

NeighborSelection HNSWIndex::selection() const noexcept {
  return header_->selection == static_cast<uint8_t>(NeighborSelection::Diversified)
             ? NeighborSelection::Diversified
             : NeighborSelection::Simple;
}

std::vector<uint32_t> HNSWIndex::neighbors_of(uint32_t node_id, uint8_t layer) const {
  if (node_id >= header_->node_count || layer > node_meta(node_id)->level) return {};
  return get_neighbors(node_id, layer);
}

std::string HNSWIndex::link_problem() const {
  const uint32_t n = header_->node_count;
  for (uint32_t u = 0; u < n; ++u) {
    const uint8_t level = node_meta(u)->level;
    if (level > header_->max_layers) {
      return "node " + std::to_string(u) + " has level " + std::to_string(level) +
             " above max_layers";
    }
    for (int l = 0; l <= static_cast<int>(level); ++l) {
      const auto layer = static_cast<uint8_t>(l);
      // The stored links as they are (get_neighbors clamps and filters),
      // their count checked against the cap before any is read.
      std::size_t stored = 0;
      const uint32_t *first = nullptr;
      if (layer == 0) {
        stored = node_meta(u)->layer0_count;
        first = layer0_neighbors(u);
      } else {
        const auto [count, ptr] = upper_neighbors(u, layer);
        if (ptr == nullptr) {
          return "node " + std::to_string(u) + " layer " + std::to_string(l) +
                 " has its links outside the upper-layer pool";
        }
        stored = count;
        first = ptr;
      }
      const std::size_t cap = layer == 0 ? header_->M0 : header_->M;
      if (stored > cap) {
        return "node " + std::to_string(u) + " layer " + std::to_string(l) + " holds " +
               std::to_string(stored) + " links (cap " + std::to_string(cap) + ")";
      }
      const std::vector<uint32_t> links(first, first + stored);
      for (std::size_t i = 0; i < links.size(); ++i) {
        const uint32_t v = links[i];
        const std::string at = "node " + std::to_string(u) + " layer " + std::to_string(l);
        if (v == u) return at + " links to itself";
        if (v >= n) return at + " links to missing node " + std::to_string(v);
        if (node_meta(v)->level < layer) {
          return at + " links to node " + std::to_string(v) + " below that layer";
        }
        for (std::size_t j = 0; j < i; ++j) {
          if (links[j] == v) return at + " repeats node " + std::to_string(v);
        }
      }
    }
  }
  return {};
}

uint32_t HNSWIndex::reachable_from_entry() const {
  const uint32_t n = header_->node_count;
  if (n == 0 || header_->entry_point >= n) return 0;
  std::vector<uint8_t> seen(n, 0);
  std::vector<uint32_t> stack{header_->entry_point};
  seen[header_->entry_point] = 1;
  uint32_t reached = 0;
  while (!stack.empty()) {
    const uint32_t u = stack.back();
    stack.pop_back();
    ++reached;
    for (uint32_t v : get_neighbors(u, 0)) {
      if (v < n && seen[v] == 0) {
        seen[v] = 1;
        stack.push_back(v);
      }
    }
  }
  return reached;
}

EntityId HNSWIndex::node_entity(uint32_t node_id) const {
  return node_meta(node_id)->entity_id;
}

uint8_t HNSWIndex::node_level(uint32_t node_id) const {
  return node_meta(node_id)->level;
}

// ============================================================================
// Node entry accessors
// ============================================================================

HNSWNodeMeta *HNSWIndex::node_meta(uint32_t node_id) {
  return reinterpret_cast<HNSWNodeMeta *>(
      nodes_base_ + static_cast<std::size_t>(node_id) * node_entry_size_);
}

const HNSWNodeMeta *HNSWIndex::node_meta(uint32_t node_id) const {
  return reinterpret_cast<const HNSWNodeMeta *>(
      nodes_base_ + static_cast<std::size_t>(node_id) * node_entry_size_);
}

uint32_t *HNSWIndex::layer0_neighbors(uint32_t node_id) {
  auto *meta = node_meta(node_id);
  return reinterpret_cast<uint32_t *>(reinterpret_cast<std::byte *>(meta) +
                                      sizeof(HNSWNodeMeta));
}

const uint32_t *HNSWIndex::layer0_neighbors(uint32_t node_id) const {
  auto *meta = node_meta(node_id);
  return reinterpret_cast<const uint32_t *>(
      reinterpret_cast<const std::byte *>(meta) + sizeof(HNSWNodeMeta));
}

// ---- Upper layer storage --------------------------------------------------
//
// Upper pool entries for a node on level L (L > 0):
//   [uint8_t counts[L]]     — neighbor count per layer (layer 1..L)
//   [padding to 4-byte boundary]
//   [uint32_t neighbors[L * M]] — packed neighbors for layers 1..L
//
// The per-node upper_offset points to the start of the counts array.

static std::size_t upper_block_size(uint8_t level, uint16_t M) {
  // counts: level bytes, padded up to multiple of 4
  std::size_t counts_size = (static_cast<std::size_t>(level) + 3) & ~3u;
  std::size_t neighbors_size =
      static_cast<std::size_t>(level) * M * sizeof(uint32_t);
  return counts_size + neighbors_size;
}

std::optional<uint32_t> HNSWIndex::alloc_upper(uint8_t level) {
  std::size_t block_size = upper_block_size(level, header_->M);
  uint32_t offset = header_->upper_pool_used;

  // T2-01: the upper pool must stay below the edge-store reservation.
  // Checked before any write, so a full pool fails cleanly.
  const std::size_t ceiling = graph_region_ceiling();
  const std::size_t upper_start =
      static_cast<std::size_t>(upper_base_ -
                                reinterpret_cast<std::byte *>(header_));
  if (upper_start + offset + block_size > ceiling) {
    return std::nullopt; // Upper-layer pool exhausted
  }

  // Zero the new block
  std::memset(upper_base_ + offset, 0, block_size);
  header_->upper_pool_used += static_cast<uint32_t>(block_size);

  return offset;
}

// The block must lie inside the used part of the upper pool (the pool
// itself was checked against the region when the index was opened).
bool HNSWIndex::upper_block_ok(const HNSWNodeMeta &meta) const noexcept {
  return std::size_t{meta.upper_offset} + upper_block_size(meta.level, header_->M) <=
         std::size_t{header_->upper_pool_used};
}

std::pair<uint8_t, const uint32_t *>
HNSWIndex::upper_neighbors(uint32_t node_id, uint8_t layer) const {
  const auto *meta = node_meta(node_id);
  if (layer == 0 || layer > meta->level) {
    return {0, nullptr};
  }
  if (!upper_block_ok(*meta)) return {0, nullptr};

  auto *block_base = upper_base_ + meta->upper_offset;
  uint8_t level = meta->level;

  // counts array: level bytes, layer index = (layer - 1)
  const uint8_t *counts = reinterpret_cast<const uint8_t *>(block_base);
  uint8_t count = counts[layer - 1];

  // neighbors start after padded counts
  std::size_t counts_padded = (static_cast<std::size_t>(level) + 3) & ~3u;
  const auto *all_neighbors =
      reinterpret_cast<const uint32_t *>(block_base + counts_padded);

  // Offset for this layer: sum of M slots for layers 1..(layer-1)
  std::size_t slot_offset = static_cast<std::size_t>(layer - 1) * header_->M;
  return {count, all_neighbors + slot_offset};
}

std::pair<uint8_t &, uint32_t *>
HNSWIndex::upper_neighbors_mut(uint32_t node_id, uint8_t layer) {
  auto *meta = node_meta(node_id);
  auto *block_base = upper_base_ + meta->upper_offset;
  uint8_t level = meta->level;

  uint8_t *counts = reinterpret_cast<uint8_t *>(block_base);
  std::size_t counts_padded = (static_cast<std::size_t>(level) + 3) & ~3u;
  auto *all_neighbors =
      reinterpret_cast<uint32_t *>(block_base + counts_padded);

  std::size_t slot_offset = static_cast<std::size_t>(layer - 1) * header_->M;
  return {counts[layer - 1], all_neighbors + slot_offset};
}

// ============================================================================
// HNSW Algorithms
// ============================================================================

// ---- Random level generation (geometric distribution) ---------------------

uint8_t HNSWIndex::random_level() {
  std::uniform_real_distribution<float> dist(0.0f, 1.0f);
  float r = dist(rng_);
  // Avoid log(0): clamp r to a minimum positive value
  if (r < 1e-9f)
    r = 1e-9f;

  int level = static_cast<int>(-std::log(r) * header_->mL);
  return static_cast<uint8_t>(
      std::min(level, static_cast<int>(header_->max_layers - 1)));
}

// ---- Distance computation -------------------------------------------------

float HNSWIndex::compute_distance(const float *query, uint32_t node_id) const {
  EntityId eid = node_meta(node_id)->entity_id;
  const float *vec = get_vector_(eid);
  if (!vec) {
    return std::numeric_limits<float>::max();
  }
  return simd::distance(query, vec, header_->dim, metric());
}

// ---- Get all neighbors at a layer -----------------------------------------

std::vector<uint32_t> HNSWIndex::get_neighbors(uint32_t node_id,
                                               uint8_t layer) const {
  // Links come from the file: a count above its cap is clamped and an id
  // that names no node is dropped, so a damaged entry can degrade a
  // search but never send it outside the node table.
  const uint32_t n = header_->node_count;
  const auto keep_valid = [n](const uint32_t *first, std::size_t count) {
    std::vector<uint32_t> out;
    out.reserve(count);
    for (std::size_t i = 0; i < count; ++i)
      if (first[i] < n) out.push_back(first[i]);
    return out;
  };
  if (layer == 0) {
    const auto *meta = node_meta(node_id);
    const auto *nbrs = layer0_neighbors(node_id);
    return keep_valid(nbrs, std::min<std::size_t>(meta->layer0_count, header_->M0));
  } else {
    auto [count, ptr] = upper_neighbors(node_id, layer);
    if (!ptr)
      return {};
    return keep_valid(ptr, std::min<std::size_t>(count, header_->M));
  }
}

// ---- Search layer (Algorithm 2 from HNSW paper) ---------------------------
//
// Performs a greedy beam search on a single layer.
// Returns up to `ef` nearest candidates found.
//
// T2-04: the two heaps and the visited set live in a thread_local
// scratch pool, so concurrent search() calls (one per thread) share no
// mutable state — the graph itself is only read. The visited set is a
// stamp array with a per-call generation counter: "reset" is one
// increment instead of a fill, and wraparound of the 32-bit generation
// performs the one full clear. Traversal order (and therefore results)
// is exactly the historical fresh-container version's: the visited
// structure is only ever probed for membership, never iterated, so the
// container's internals cannot influence the outcome.

namespace {

/// Scratch candidate: node ID + distance (mirror of the private
/// HNSWIndex::Candidate, local to this translation unit).
struct SearchCandidate {
    uint32_t node_id;
    float    dist;
};

/// The stable total order every comparison here uses (spec v1.1: compare
/// under a stable total order): distance, then node id. Distances can be
/// negative (inner product) and equal (duplicates); neither changes it.
[[nodiscard]] constexpr bool nearer(float da, uint32_t ia, float db, uint32_t ib) {
    return da < db || (da == db && ia < ib);
}

/// Min-heap ordering: front() is the closest candidate.
constexpr auto kCloserFirst = [](const SearchCandidate &a,
                                 const SearchCandidate &b) {
    return nearer(b.dist, b.node_id, a.dist, a.node_id);
};

/// Max-heap ordering: front() is the farthest result (pruning pivot).
constexpr auto kFartherFirst = [](const SearchCandidate &a,
                                  const SearchCandidate &b) {
    return nearer(a.dist, a.node_id, b.dist, b.node_id);
};

/// Per-thread search scratch (T2-04). Vectors keep their capacity across
/// searches; only contents are logically reset per call. The stamp array
/// is shared by every index this thread searches — it is sized to the
/// largest max_nodes seen and the generation counter is global to the
/// scratch, so stale stamps from another index always compare unequal.
struct SearchScratch {
    std::vector<SearchCandidate> candidates; ///< Open set (min-heap)
    std::vector<SearchCandidate> result;      ///< Best-so-far (max-heap)
    std::vector<uint32_t> stamps;             ///< Visited marks (per node)
    uint32_t stamp_gen = 0;                   ///< Current generation
    uint64_t evaluations = 0;                 ///< Distances this search (SearchStats)
};

SearchScratch &search_scratch() {
    thread_local SearchScratch scratch;
    return scratch;
}

} // anonymous namespace

std::vector<HNSWIndex::Candidate>
HNSWIndex::search_layer(const float *query,
                        const std::vector<Candidate> &entry_points,
                        std::size_t ef, uint8_t layer) const {
  SearchScratch &sc = search_scratch();

  // Visited reset: resize (with a fresh generation) when this index
  // outgrows the pool; otherwise one generation bump. On 32-bit
  // wraparound, clear fully and restart at 1.
  if (sc.stamps.size() < header_->max_nodes) {
    sc.stamps.assign(header_->max_nodes, 0);
    sc.stamp_gen = 1;
  } else if (++sc.stamp_gen == 0) {
    std::fill(sc.stamps.begin(), sc.stamps.end(), 0);
    sc.stamp_gen = 1;
  }

  auto &candidates = sc.candidates;
  auto &result = sc.result;
  candidates.clear();
  result.clear();

  // Initialize with entry points
  for (const auto &ep : entry_points) {
    candidates.push_back({ep.node_id, ep.dist});
    std::push_heap(candidates.begin(), candidates.end(), kCloserFirst);
    result.push_back({ep.node_id, ep.dist});
    std::push_heap(result.begin(), result.end(), kFartherFirst);
    sc.stamps[ep.node_id] = sc.stamp_gen;
  }

  while (!candidates.empty()) {
    std::pop_heap(candidates.begin(), candidates.end(), kCloserFirst);
    SearchCandidate c = candidates.back();
    candidates.pop_back();

    // If the closest candidate is farther than the farthest result, stop
    float farthest = result.front().dist;
    if (c.dist > farthest) {
      break;
    }

    // Expand neighbors
    auto nbrs = get_neighbors(c.node_id, layer);
    for (uint32_t nbr_id : nbrs) {
      if (nbr_id == kInvalidNode)
        continue;
      if (sc.stamps[nbr_id] == sc.stamp_gen)
        continue;
      sc.stamps[nbr_id] = sc.stamp_gen;

      float d = compute_distance(query, nbr_id);
      ++sc.evaluations;

      if (result.size() < ef ||
          nearer(d, nbr_id, result.front().dist, result.front().node_id)) {
        candidates.push_back({nbr_id, d});
        std::push_heap(candidates.begin(), candidates.end(), kCloserFirst);
        result.push_back({nbr_id, d});
        std::push_heap(result.begin(), result.end(), kFartherFirst);

        if (result.size() > ef) {
          std::pop_heap(result.begin(), result.end(), kFartherFirst);
          result.pop_back(); // Remove the farthest
        }
      }
    }
  }

  // Extract results
  std::vector<Candidate> out;
  out.reserve(result.size());
  while (!result.empty()) {
    std::pop_heap(result.begin(), result.end(), kFartherFirst);
    out.push_back({result.back().node_id, result.back().dist});
    result.pop_back();
  }
  // Ascending (distance, node id): the order selection visits.
  std::sort(out.begin(), out.end(), [](const Candidate &a, const Candidate &b) {
    return nearer(a.dist, a.node_id, b.dist, b.node_id);
  });
  return out;
}

// ---- Neighbor selection ----------------------------------------------------

const float *HNSWIndex::node_vector(uint32_t node_id) const {
  return get_vector_(node_meta(node_id)->entity_id);
}

std::vector<HNSWIndex::Candidate>
HNSWIndex::select_neighbors(const std::vector<Candidate> &candidates,
                            std::size_t M_max) const {
  // Candidates arrive sorted by (distance, node id); repeated ids keep
  // their first (nearest) occurrence.
  std::vector<Candidate> out;
  out.reserve(std::min(candidates.size(), M_max));
  const bool diversified =
      static_cast<NeighborSelection>(header_->selection) == NeighborSelection::Diversified;
  for (const auto &c : candidates) {
    if (out.size() >= M_max) break;
    if (c.node_id == kInvalidNode) continue;
    bool repeated = false;
    for (const auto &s : out) repeated = repeated || s.node_id == c.node_id;
    if (repeated) continue;
    if (diversified) {
      // Admit c when every admitted s is at least as far from c as the
      // inserted point is: d(c, s) >= d(c, q). A row without a vector
      // cannot be compared and is left out.
      const float *cv = node_vector(c.node_id);
      if (cv == nullptr) continue;
      bool admit = true;
      for (const auto &s : out) {
        if (compute_distance(cv, s.node_id) < c.dist) {
          admit = false;
          break;
        }
      }
      if (!admit) continue;
    }
    out.push_back(c);
  }
  return out;
}

uint8_t HNSWIndex::prune_into(uint32_t src, uint32_t *nbrs, uint8_t count,
                              uint8_t capacity, uint32_t dst, float d) {
  const float *src_vec = node_vector(src);
  // Vector unavailable: keep the current neighbor list rather than refine
  // it against a null vector (defense for any accessor).
  if (src_vec == nullptr) return count;

  if (static_cast<NeighborSelection>(header_->selection) == NeighborSelection::Diversified) {
    // The whole overflowing list, new candidate included, goes through
    // the same selection (spec step 4).
    std::vector<Candidate> pool;
    pool.reserve(static_cast<std::size_t>(count) + 1);
    for (uint8_t i = 0; i < count; ++i) {
      pool.push_back({nbrs[i], compute_distance(src_vec, nbrs[i])});
    }
    pool.push_back({dst, d});
    std::sort(pool.begin(), pool.end(), [](const Candidate &a, const Candidate &b) {
      return nearer(a.dist, a.node_id, b.dist, b.node_id);
    });
    const auto kept = select_neighbors(pool, capacity);
    for (std::size_t i = 0; i < kept.size(); ++i) nbrs[i] = kept[i].node_id;
    for (std::size_t i = kept.size(); i < capacity; ++i) nbrs[i] = kInvalidNode;
    return static_cast<uint8_t>(kept.size());
  }

  // Simple: replace the farthest under the total order. The farthest is
  // seeded from a real element, never from 0: with inner-product
  // distances every link can be negative, and a 0 seed would always
  // evict slot 0 (spec v1.1: "initialize a farthest candidate from a real
  // element").
  uint8_t max_idx = 0;
  float max_dist = compute_distance(src_vec, nbrs[0]);
  for (uint8_t i = 1; i < count; ++i) {
    const float nd = compute_distance(src_vec, nbrs[i]);
    if (nearer(max_dist, nbrs[max_idx], nd, nbrs[i])) {
      max_dist = nd;
      max_idx = i;
    }
  }
  if (nearer(d, dst, max_dist, nbrs[max_idx])) nbrs[max_idx] = dst;
  return count;
}

// ---- Connect two nodes bidirectionally ------------------------------------

void HNSWIndex::connect(uint32_t from, uint32_t to, float dist, uint8_t layer) {
  auto add_link = [this](uint32_t src, uint32_t dst, float d, uint8_t l) {
    if (src == dst) return;  // never a self link
    // Damaged links read from the file are repaired before any write: a
    // count above its cap is clamped and ids that name no node dropped.
    const uint32_t n = header_->node_count;
    const auto repair = [n](uint32_t *list, uint8_t count) {
      uint8_t kept = 0;
      for (uint8_t i = 0; i < count; ++i)
        if (list[i] < n) list[kept++] = list[i];
      return kept;
    };
    if (l == 0) {
      auto *meta = node_meta(src);
      auto *nbrs = layer0_neighbors(src);
      uint8_t &count = meta->layer0_count;
      count = repair(nbrs, std::min(count, static_cast<uint8_t>(header_->M0)));
      for (uint8_t i = 0; i < count; ++i) {
        if (nbrs[i] == dst) return;  // already connected
      }
      if (count < header_->M0) {
        nbrs[count] = dst;
        ++count;
      } else {
        count = prune_into(src, nbrs, count, static_cast<uint8_t>(header_->M0), dst, d);
      }
    } else {
      const auto *meta = node_meta(src);
      if (l > meta->level || !upper_block_ok(*meta)) return;  // no block to link into
      auto [count_ref, nbrs] = upper_neighbors_mut(src, l);
      count_ref = repair(nbrs, std::min(count_ref, static_cast<uint8_t>(header_->M)));
      const uint8_t count = count_ref;
      for (uint8_t i = 0; i < count; ++i) {
        if (nbrs[i] == dst) return;  // already connected
      }
      if (count < header_->M) {
        nbrs[count] = dst;
        count_ref = static_cast<uint8_t>(count + 1);
      } else {
        count_ref = prune_into(src, nbrs, count, static_cast<uint8_t>(header_->M), dst, d);
      }
    }
  };

  add_link(from, to, dist, layer);
  add_link(to, from, dist, layer);
}

// ============================================================================
// Insertion (Algorithm 1 from HNSW paper)
// ============================================================================

std::optional<uint32_t> HNSWIndex::insert(EntityId eid) {
  // A read-only mapping faults on the first write.
  if (arena_ != nullptr && arena_->read_only()) {
    throw std::runtime_error("HNSWIndex::insert: the arena is open read-only");
  }
  if (header_->node_count >= header_->max_nodes) {
    return std::nullopt; // Index full
  }

  // T2-01: cap growth below the edge store carved at the graph-region
  // tail. The check is dynamic (not the persisted max_nodes), so legacy
  // arenas that get their store carved mid-session are protected too.
  // Fails cleanly before any state is touched.
  const std::size_t entry_end =
      sizeof(HNSWHeader) +
      (static_cast<std::size_t>(header_->node_count) + 1) * node_entry_size_;
  if (entry_end > graph_region_ceiling()) {
    return std::nullopt; // Would collide with the edge store
  }

  // Verify we can get the vector
  const float *vec = get_vector_(eid);
  if (!vec) {
    return std::nullopt;
  }

  // Assign a new node ID
  uint32_t new_id = header_->node_count;

  // Generate random level
  uint8_t new_level = random_level();

  // Initialize the node
  auto *meta = node_meta(new_id);
  meta->entity_id = eid;
  meta->level = new_level;
  meta->layer0_count = 0;
  meta->upper_offset = 0;
  meta->flags = 0;
  meta->_pad = 0;

  // Allocate upper layer storage if needed
  if (new_level > 0) {
    auto upper = alloc_upper(new_level);
    if (!upper) {
      return std::nullopt; // Upper-layer pool exhausted / edge-store ceiling
    }
    meta->upper_offset = *upper;
  }

  // Increment count now (so the node is "live" for distance computations)
  header_->node_count = new_id + 1;

  // ---- If this is the first node, just set it as entry point ----
  if (new_id == 0) {
    header_->entry_point = 0;
    header_->current_max_layer = new_level;
    sync_graph_used();
    return new_id;
  }

  // ---- Phase 1: Greedy search from top layer to (new_level + 1) ----
  uint32_t ep = header_->entry_point;
  float ep_dist = compute_distance(vec, ep);

  for (int lc = static_cast<int>(header_->current_max_layer);
       lc > static_cast<int>(new_level); --lc) {
    bool changed = true;
    while (changed) {
      changed = false;
      auto nbrs = get_neighbors(ep, static_cast<uint8_t>(lc));
      for (uint32_t nbr_id : nbrs) {
        if (nbr_id == kInvalidNode)
          continue;
        float d = compute_distance(vec, nbr_id);
        if (d < ep_dist) {
          ep = nbr_id;
          ep_dist = d;
          changed = true;
        }
      }
    }
  }

  // ---- Phase 2: Insert at layers min(new_level, current_max_layer) down to 0
  // ----
  uint8_t insert_start = std::min(new_level, header_->current_max_layer);

  std::vector<Candidate> ep_set = {{ep, ep_dist}};

  for (int lc = static_cast<int>(insert_start); lc >= 0; --lc) {
    uint8_t layer = static_cast<uint8_t>(lc);
    std::size_t ef = header_->ef_construction;

    // Search this layer
    auto candidates = search_layer(vec, ep_set, ef, layer);

    // Select neighbors
    std::size_t M_max = (layer == 0) ? header_->M0 : header_->M;
    auto selected = select_neighbors(candidates, M_max);

    // Connect new node to selected neighbors
    for (const auto &s : selected) {
      connect(new_id, s.node_id, s.dist, layer);
    }

    // Use the closest found as entry point for the next layer down
    if (!candidates.empty()) {
      ep_set = {candidates.front()};
    }
  }

  // ---- Update entry point if new node is on a higher layer ----
  if (new_level > header_->current_max_layer) {
    header_->entry_point = new_id;
    header_->current_max_layer = new_level;
  }

  sync_graph_used();
  return new_id;
}

// ============================================================================
// Search (Algorithm 5 from HNSW paper — multi-layer search)
// ============================================================================

std::vector<SearchResult> HNSWIndex::search(const float *query, std::size_t k,
                                            std::size_t ef,
                                            SearchStats *stats) const {
  if (stats) *stats = SearchStats{};
  if (header_->node_count == 0) {
    if (stats) stats->underfilled = k > 0;
    return {};
  }
  search_scratch().evaluations = 0;

  if (ef == 0) {
    ef = header_->ef_search;
  }
  // ef must be at least k
  ef = std::max(ef, k);
  // A beam that covers every node asks for an exhaustive answer: score
  // them all (T08). The graph walk cannot promise it — under IP, whose
  // "distance" is not a metric, high-norm nodes can be unreachable.
  if (ef >= header_->node_count) {
    auto exact = exact_search(query, k, stats);
    if (stats) stats->final_ef = header_->node_count;
    return exact;
  }

  // Start at the entry point
  uint32_t ep = header_->entry_point;
  float ep_dist = compute_distance(query, ep);
  uint64_t &evaluations = search_scratch().evaluations;
  ++evaluations;

  // Phase 1: Greedy search from top layer down to layer 1
  for (int lc = static_cast<int>(header_->current_max_layer); lc > 0; --lc) {
    bool changed = true;
    while (changed) {
      changed = false;
      auto nbrs = get_neighbors(ep, static_cast<uint8_t>(lc));
      for (uint32_t nbr_id : nbrs) {
        if (nbr_id == kInvalidNode)
          continue;
        float d = compute_distance(query, nbr_id);
        ++evaluations;
        if (d < ep_dist) {
          ep = nbr_id;
          ep_dist = d;
          changed = true;
        }
      }
    }
  }

  // Phase 2: Search layer 0 with beam width ef, emitting only eligible
  // nodes, one per entity, before the top-k cut (RET-03). Widen the beam
  // while it underfills and has not yet reached every node.
  const std::vector<Candidate> ep_set = {{ep, ep_dist}};
  const std::size_t total = header_->node_count;
  std::vector<SearchResult> results;
  for (;;) {
    auto candidates = search_layer(query, ep_set, ef, 0);
    // Every eligible candidate in the beam, one per entity at its best
    // distance, then the stable (distance, entity id) order and the cut:
    // equal distances at the k boundary resolve the same way every time.
    results.clear();
    for (const auto &c : candidates) {
      if (node_eligible(c.node_id)) {
        results.push_back({node_meta(c.node_id)->entity_id, c.dist});
      }
    }
    if (results.size() >= k || candidates.size() < ef) {
      break;  // filled, or the beam already holds every reachable node
    }
    ef = std::min(total, ef * 2);
    if (ef >= total) {
      // Widened to the whole index and still short: answer exhaustively.
      auto exact = exact_search(query, k, stats);
      if (stats) {
        stats->distance_evaluations += search_scratch().evaluations;
        stats->final_ef = total;
      }
      return exact;
    }
  }
  finish_results(results, k);
  if (stats) {
    stats->distance_evaluations = search_scratch().evaluations;
    stats->final_ef = ef;
    stats->underfilled = results.size() < k;
  }
  return results;
}

void HNSWIndex::finish_results(std::vector<SearchResult> &results, std::size_t k) {
  // One result per entity at its best distance, in SearchResult order.
  std::sort(results.begin(), results.end(),
            [](const SearchResult &a, const SearchResult &b) {
              return a.entity_id < b.entity_id ||
                     (a.entity_id == b.entity_id && a.distance < b.distance);
            });
  results.erase(std::unique(results.begin(), results.end(),
                            [](const SearchResult &a, const SearchResult &b) {
                              return a.entity_id == b.entity_id;
                            }),
                results.end());
  std::sort(results.begin(), results.end());
  if (results.size() > k) results.resize(k);
}

std::vector<SearchResult> HNSWIndex::exact_search(const float *query, std::size_t k,
                                                  SearchStats *stats) const {
  std::vector<SearchResult> results;
  uint64_t evaluations = 0;
  for (uint32_t node = 0; node < header_->node_count; ++node) {
    if (!node_eligible(node)) continue;
    // compute_distance's convention: a node whose vector cannot be read
    // scores FLT_MAX and still ranks (last), exactly as in the graph walk.
    ++evaluations;
    results.push_back({node_meta(node)->entity_id, compute_distance(query, node)});
  }
  finish_results(results, k);
  if (stats) {
    stats->distance_evaluations = evaluations;
    stats->final_ef = 0;
    stats->underfilled = results.size() < k;
  }
  return results;
}

float HNSWIndex::analysis_length(const float *query, EntityId other, float distance) const {
  if (metric() != simd::Metric::IP) {
    return std::max(0.0f, distance);
  }
  const float *vec = get_vector_(other);
  if (!vec) return 2.0f;  // no vector: the largest cosine distance
  return std::clamp(simd::distance_cosine(query, vec, header_->dim), 0.0f, 2.0f);
}

// ---- Retirement ---------------------------------------------------------------

std::size_t HNSWIndex::retire_entity(EntityId eid) {
  if (arena_ != nullptr && arena_->read_only()) {
    return 0;
  }
  std::size_t retired = 0;
  for (uint32_t i = 0; i < header_->node_count; ++i) {
    auto *meta = node_meta(i);
    if (meta->entity_id == eid && (meta->flags & kNodeRetired) == 0) {
      meta->flags = static_cast<uint8_t>(meta->flags | kNodeRetired);
      ++retired;
    }
  }
  return retired;
}

bool HNSWIndex::node_retired(uint32_t node_id) const {
  return (node_meta(node_id)->flags & kNodeRetired) != 0;
}

bool HNSWIndex::node_eligible(uint32_t node_id) const {
  const auto *meta = node_meta(node_id);
  if ((meta->flags & kNodeRetired) != 0) {
    return false;
  }
  return arena_ == nullptr || arena_->entities().is_alive(meta->entity_id);
}

} // namespace apeiron::core
