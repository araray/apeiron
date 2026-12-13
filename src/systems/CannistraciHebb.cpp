// src/systems/CannistraciHebb.cpp
// ============================================================================
// Apeiron — Cannistraci-Hebb Implementation
// ============================================================================

#include "apeiron/systems/CannistraciHebb.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <thread>
#include <unordered_set>
#include <vector>

namespace apeiron::systems {

namespace {

/// Cap on predict() worker threads (auto mode + explicit requests).
constexpr uint32_t kMaxPredictThreads = 16;

/// Source nodes are handed to workers in blocks of this many nodes.
constexpr uint32_t kPredictBlockNodes = 64;

/// Below this node count the scan always takes the sequential path: thread
/// spawn overhead would dominate. Results are identical either way.
constexpr uint32_t kParallelPredictMinNodes = 128;

/// One source node's scan record. Captures everything the sequential scan
/// would have produced for that node so the merge can replay the exact
/// sequential behaviour (including the mid-scan early exit).
struct NodeScan {
    /// Candidates evaluated for this node (its 2-hop candidate count).
    uint32_t candidates_total = 0;

    /// Proposals in candidate-evaluation order.
    std::vector<ProposedLink> proposals;

    /// For each proposal: the 1-based candidate index (within this node)
    /// at which it was pushed.
    std::vector<uint32_t> proposal_at;
};

/// CH3-L3 score with thread-local scratch, replicating the exact operation
/// sequence of CannistraciHebbSystem::score() so both produce the same
/// bits.
///
/// Graph::common_neighbors() keeps mutable scratch on the Graph object, so it
/// cannot be called concurrently by scan workers. This replica reproduces
/// its intersection order precisely (stamp the larger adjacency list, scan
/// the smaller one in adjacency order, ties keep u's list) using a
/// per-thread stamp array, then applies the identical score loop.
float ch_score_scratch(const core::Graph &graph, uint32_t u, uint32_t v,
                       std::vector<uint32_t> &stamp, uint32_t &stamp_seq,
                       std::vector<uint32_t> &cn) {
  if (u >= graph.num_nodes() || v >= graph.num_nodes() || u == v) {
    return 0.0f;
  }

  auto nbrs_u = graph.neighbors(u);
  auto nbrs_v = graph.neighbors(v);

  const auto *probe = &nbrs_u;
  const auto *lookup = &nbrs_v;
  if (probe->size() > lookup->size()) {
    std::swap(probe, lookup);
  }

  if (stamp.size() < graph.num_nodes()) {
    stamp.assign(graph.num_nodes(), 0);
    stamp_seq = 0;
  }
  if (++stamp_seq == 0) {
    std::fill(stamp.begin(), stamp.end(), 0);
    stamp_seq = 1;
  }
  const uint32_t cur = stamp_seq;
  for (const auto &e : *lookup) {
    stamp[e.target] = cur;
  }

  cn.clear();
  for (const auto &e : *probe) {
    if (stamp[e.target] == cur) {
      cn.push_back(e.target);
    }
  }
  if (cn.empty()) {
    return 0.0f;
  }

  const auto cn_size = static_cast<int>(cn.size());

  float ch_score = 0.0f;
  for (uint32_t k : cn) {
    // External degree: total degree of k minus the number of common
    // neighbors (i.e., links k has outside the local i-j community).
    int deg_k = static_cast<int>(graph.degree(k));
    int ext_deg = std::max(0, deg_k - cn_size);
    ch_score += 1.0f / (1.0f + static_cast<float>(ext_deg));
  }

  return ch_score;
}

/// Resolve the effective worker count for a predict() call.
uint32_t effective_threads(uint32_t requested) {
  if (requested == 0) {
    const unsigned hw = std::thread::hardware_concurrency();
    if (hw == 0) {
      return 1;
    }
    return std::min(kMaxPredictThreads, static_cast<uint32_t>(hw));
  }
  return std::min(kMaxPredictThreads, requested);
}

} // namespace

// ---- Construction -----------------------------------------------------------

CannistraciHebbSystem::CannistraciHebbSystem(
    const CannistraciHebbConfig &config)
    : config_(config) {}

// ---- CH3-L3 score for a single pair -----------------------------------------

float CannistraciHebbSystem::score(const core::Graph &graph, uint32_t u,
                                   uint32_t v) const {
  if (u >= graph.num_nodes() || v >= graph.num_nodes() || u == v) {
    return 0.0f;
  }

  // Find common neighbors
  auto cn = graph.common_neighbors(u, v);
  if (cn.empty())
    return 0.0f;

  const auto cn_size = static_cast<int>(cn.size());

  float ch_score = 0.0f;
  for (uint32_t k : cn) {
    // External degree: total degree of k minus the number of common
    // neighbors (i.e., links k has outside the local i-j community).
    int deg_k = static_cast<int>(graph.degree(k));
    int ext_deg = std::max(0, deg_k - cn_size);
    ch_score += 1.0f / (1.0f + static_cast<float>(ext_deg));
  }

  return ch_score;
}

// ---- Predict (read-only) ----------------------------------------------------

CannistraciHebbResult
CannistraciHebbSystem::predict(const core::Graph &graph) const {
  const uint32_t threads = effective_threads(config_.threads);
  if (threads <= 1 || graph.num_nodes() < kParallelPredictMinNodes) {
    return predict_sequential(graph);
  }
  return predict_parallel(graph, threads);
}

// ---- Sequential scan (reference implementation) ------------------------------

CannistraciHebbResult
CannistraciHebbSystem::predict_sequential(const core::Graph &graph) const {
  CannistraciHebbResult result;
  const uint32_t n = graph.num_nodes();

  // For each node i, look at 2-hop candidates (neighbors of neighbors)
  for (uint32_t i = 0; i < n; ++i) {
    // Build set of i's direct neighbors for O(1) lookup
    std::unordered_set<uint32_t> nbrs_i;
    for (const auto &e : graph.neighbors(i)) {
      nbrs_i.insert(e.target);
    }

    // Collect 2-hop candidates (neighbors of i's neighbors)
    std::unordered_set<uint32_t> candidates;
    for (const auto &e : graph.neighbors(i)) {
      for (const auto &f : graph.neighbors(e.target)) {
        uint32_t j = f.target;
        // Skip: self-loop, already connected, already seen
        if (j == i || nbrs_i.count(j) || j < i)
          continue;
        // j < i: avoid evaluating pair (i,j) and (j,i) twice
        candidates.insert(j);
      }
    }

    // Evaluate each candidate
    for (uint32_t j : candidates) {
      ++result.candidates_evaluated;

      float s = score(graph, i, j);
      if (s >= config_.threshold) {
        result.proposals.push_back(ProposedLink{
            .source = i,
            .target = j,
            .ch_score = s,
        });

        // Early exit if we've reached max proposals
        if (result.proposals.size() >= config_.max_proposals) {
          goto done;
        }
      }
    }
  }

done:
  // Sort by descending CH score
  std::sort(result.proposals.begin(), result.proposals.end(),
            [](const ProposedLink &a, const ProposedLink &b) {
              return a.ch_score > b.ch_score;
            });

  return result;
}

// ---- Parallel scan -----------------------------------------------------------

CannistraciHebbResult CannistraciHebbSystem::predict_parallel(
    const core::Graph &graph, uint32_t threads) const {
  const uint32_t n = graph.num_nodes();
  const uint32_t num_blocks =
      (n + kPredictBlockNodes - 1) / kPredictBlockNodes;

  // Per-block scan records. Block b covers nodes [b*64, min(n, (b+1)*64));
  // exactly one worker populates each block, and the calling thread reads
  // them only after joining the pool, so no further synchronisation is
  // needed.
  std::vector<std::vector<NodeScan>> blocks(num_blocks);
  std::atomic<uint32_t> next_block{0};

  auto worker = [&]() {
    // Per-thread scratch: stamp array for the common-neighbor intersection
    // and the common-neighbor output. Reused across nodes (pure arrays /
    // vectors — iteration order is fully determined by the data, not by any
    // hash-table growth history).
    std::vector<uint32_t> stamp;
    uint32_t stamp_seq = 0;
    std::vector<uint32_t> cn;

    while (true) {
      const uint32_t b = next_block.fetch_add(1u, std::memory_order_relaxed);
      if (b >= num_blocks) {
        break;
      }
      const uint32_t begin = b * kPredictBlockNodes;
      const uint32_t end = std::min(n, begin + kPredictBlockNodes);

      auto &records = blocks[b];
      records.reserve(end - begin);

      for (uint32_t i = begin; i < end; ++i) {
        // Built fresh per node, exactly as the sequential scan does: an
        // unordered_set's iteration order depends on its rehash-growth
        // history, so a cleared-and-reused set would order candidates
        // differently than a fresh one.
        std::unordered_set<uint32_t> nbrs_i;
        for (const auto &e : graph.neighbors(i)) {
          nbrs_i.insert(e.target);
        }

        std::unordered_set<uint32_t> candidates;
        for (const auto &e : graph.neighbors(i)) {
          for (const auto &f : graph.neighbors(e.target)) {
            uint32_t j = f.target;
            if (j == i || nbrs_i.count(j) || j < i)
              continue;
            candidates.insert(j);
          }
        }

        NodeScan record;
        uint32_t cand_idx = 0;
        for (uint32_t j : candidates) {
          ++cand_idx;
          const float s =
              ch_score_scratch(graph, i, j, stamp, stamp_seq, cn);
          if (s >= config_.threshold) {
            record.proposals.push_back(
                ProposedLink{.source = i, .target = j, .ch_score = s});
            record.proposal_at.push_back(cand_idx);
          }
        }
        record.candidates_total = cand_idx;
        records.push_back(std::move(record));
      }
    }
  };

  {
    std::vector<std::thread> pool;
    pool.reserve(threads - 1);
    for (uint32_t t = 1; t < threads; ++t) {
      pool.emplace_back(worker);
    }
    worker(); // The calling thread participates as worker 0.
    for (auto &t : pool) {
      t.join();
    }
  }

  // Merge on the calling thread: replay the per-node records in node order,
  // reproducing the sequential scan's candidate accounting and its early
  // exit the moment the proposal count reaches max_proposals.
  CannistraciHebbResult result;
  const std::size_t cap = config_.max_proposals;
  bool stopped = false;
  for (uint32_t b = 0; b < num_blocks && !stopped; ++b) {
    for (const auto &record : blocks[b]) {
      if (stopped) {
        break;
      }
      std::size_t prev_idx = 0;
      for (std::size_t p = 0; p < record.proposals.size(); ++p) {
        // Candidates from prev_idx+1 .. proposal_at[p], including the one
        // that produced this proposal, were evaluated before the push.
        result.candidates_evaluated +=
            static_cast<std::size_t>(record.proposal_at[p]) - prev_idx;
        prev_idx = record.proposal_at[p];
        result.proposals.push_back(record.proposals[p]);
        if (result.proposals.size() >= cap) {
          stopped = true;
          break;
        }
      }
      if (!stopped) {
        // Remaining candidates of this node evaluated without a proposal.
        result.candidates_evaluated +=
            static_cast<std::size_t>(record.candidates_total) - prev_idx;
      }
    }
  }

  // Same sort as the sequential path over the same input sequence.
  std::sort(result.proposals.begin(), result.proposals.end(),
            [](const ProposedLink &a, const ProposedLink &b) {
              return a.ch_score > b.ch_score;
            });

  return result;
}

// ---- Predict and insert -----------------------------------------------------

CannistraciHebbResult
CannistraciHebbSystem::predict_and_insert(core::Graph &graph,
                                         core::EventLog *event_log) const {
  // Run prediction on the current graph state (internally parallel;
  // the insert phase below stays sequential — single-writer).
  auto result = predict(graph);

  // Insert proposed links into the graph
  for (const auto &link : result.proposals) {
    // Compute semantic length from the CH score (higher score = shorter length)
    float length = 1.0f / (1.0f + link.ch_score);

    if (config_.symmetric) {
      graph.add_edge(link.source, link.target, config_.initial_weight, length,
                     core::EdgeType::Hallucinated,
                     config_.initial_conductivity);
    } else {
      graph.add_directed_edge(link.source, link.target, config_.initial_weight,
                              length, core::EdgeType::Hallucinated,
                              config_.initial_conductivity);
    }
    ++result.links_inserted;

    // Tier-3 viz (spec §5.5, phase-10 deliverable 1): one EdgeAdded per
    // inserted link — value carries the CH link score (the §5.5 "Score,
    // conductivity, etc." slot, so the viz replay can scale the inserted
    // link's opacity by how strongly CH endorsed it; the graph row
    // itself keeps config_.initial_weight), edge_type the Hallucinated
    // tag.
    if (event_log) {
      event_log->record(
          core::EventType::EdgeAdded, link.source, link.target,
          link.ch_score,
          static_cast<uint8_t>(core::EdgeType::Hallucinated));
    }
  }

  return result;
}

} // namespace apeiron::systems
