// src/systems/CannistraciHebb.cpp
// ============================================================================
// Apeiron — Cannistraci-Hebb Implementation
// ============================================================================

#include "apeiron/core/Metrics.hpp"
#include "apeiron/core/Workers.hpp"
#include "apeiron/systems/CannistraciHebb.hpp"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <iterator>
#include <thread>
#include <vector>

namespace apeiron::systems {

namespace {

/// Cap on predict() worker threads (auto mode + explicit requests).
constexpr uint32_t kMaxPredictThreads = 16;

/// Source nodes are handed to workers in blocks of this many nodes.
constexpr uint32_t kPredictBlockNodes = 64;

/// Below this node count one worker scans everything: thread spawn
/// overhead would dominate. Results are identical either way.
constexpr uint32_t kParallelPredictMinNodes = 128;

/// The unweighted, undirected simple projection (spec Part 9): sorted
/// distinct neighbors, no self-loops, in CSR form. Built once per scan;
/// read concurrently by workers.
struct Projection {
    std::vector<uint32_t> offsets{};  ///< n + 1 entries
    std::vector<uint32_t> adj{};
    bool stopped = false;           ///< The control stopped the build

    [[nodiscard]] uint32_t degree(uint32_t z) const noexcept {
        return offsets[z + 1] - offsets[z];
    }
    [[nodiscard]] const uint32_t* begin(uint32_t z) const noexcept {
        return adj.data() + offsets[z];
    }
    [[nodiscard]] const uint32_t* end(uint32_t z) const noexcept {
        return adj.data() + offsets[z + 1];
    }
};

/// Collapse every node's adjacency (both stored orientations count: an
/// edge u→v makes u and v neighbors) into sorted distinct neighbor sets.
Projection build_projection(const core::Graph& graph, core::OpMeter* meter = nullptr,
                            bool evidence_only = false) {
    core::MetricTimer timer("aprn_projection_build_seconds",
                            {{"recipe", evidence_only ? "legacy_evidence" : "legacy_all_relations"}});
    const uint32_t n = graph.num_nodes();
    std::vector<std::vector<uint32_t>> sets(n);
    for (uint32_t u = 0; u < n; ++u) {
        if (meter && meter->tick()) return Projection{.stopped = true};
        for (const auto& e : graph.neighbors(u)) {
            const uint32_t v = e.target;
            if (v == u || v >= n) continue;  // self-loop / corrupt
            if (evidence_only && e.type == core::EdgeType::Hallucinated) continue;
            sets[u].push_back(v);
            sets[v].push_back(u);
        }
    }
    Projection proj;
    proj.offsets.assign(static_cast<std::size_t>(n) + 1, 0);
    for (uint32_t u = 0; u < n; ++u) {
        if (meter && meter->tick()) return Projection{.stopped = true};
        auto& s = sets[u];
        std::sort(s.begin(), s.end());
        s.erase(std::unique(s.begin(), s.end()), s.end());
        proj.offsets[u + 1] = proj.offsets[u] + static_cast<uint32_t>(s.size());
    }
    proj.adj.reserve(proj.offsets[n]);
    for (auto& s : sets) proj.adj.insert(proj.adj.end(), s.begin(), s.end());
    return proj;
}

/// legacy_cn_v1 for one pair over sorted neighbor ranges, summed in
/// float64 in ascending z order (the shared definition for predict() and
/// score(), so both give the same bits).
template <class DegreeFn>
float legacy_cn_score(const uint32_t* a, const uint32_t* a_end,
                      const uint32_t* b, const uint32_t* b_end,
                      DegreeFn&& degree, std::vector<uint32_t>& cn) {
    cn.clear();
    std::set_intersection(a, a_end, b, b_end, std::back_inserter(cn));
    if (cn.empty()) return 0.0f;
    const auto c2 = static_cast<int64_t>(cn.size());
    double sum = 0.0;
    for (const uint32_t z : cn) {
        const int64_t ext = std::max<int64_t>(0, static_cast<int64_t>(degree(z)) - c2);
        sum += 1.0 / (1.0 + static_cast<double>(ext));
    }
    return static_cast<float>(sum);
}

/// Strict total order: better proposals first.
bool better(const ProposedLink& a, const ProposedLink& b) noexcept {
    if (a.ch_score != b.ch_score) return a.ch_score > b.ch_score;
    if (a.source != b.source) return a.source < b.source;
    return a.target < b.target;
}

/// Keep the best `k` items seen (a max-heap on "worse").
void push_bounded(std::vector<ProposedLink>& heap, std::size_t k,
                  const ProposedLink& link) {
    if (heap.size() < k) {
        heap.push_back(link);
        std::push_heap(heap.begin(), heap.end(), better);
    } else if (better(link, heap.front())) {
        std::pop_heap(heap.begin(), heap.end(), better);
        heap.back() = link;
        std::push_heap(heap.begin(), heap.end(), better);
    }
}

/// One source node's scan record.
struct NodeScan {
    uint32_t candidates = 0;            ///< Candidate pairs (i, j>i)
    uint32_t above = 0;                 ///< Of those, at or above threshold
    std::vector<ProposedLink> best;     ///< Its own top-k (heap order)
    bool stopped = false;               ///< The control stopped it mid-scan
};

/// Per-worker scratch.
struct Scratch {
    std::vector<uint32_t> stamp;
    uint32_t seq = 0;
    std::vector<uint32_t> candidates;
    std::vector<uint32_t> cn;

    /// Two fresh, distinct stamp values (wrap handled before either is
    /// handed out, so marks from the pair can never be wiped between them).
    uint32_t next_pair(std::size_t n) {
        if (stamp.size() < n) {
            stamp.assign(n, 0);
            seq = 0;
        }
        if (seq > UINT32_MAX - 2) {
            std::fill(stamp.begin(), stamp.end(), 0);
            seq = 0;
        }
        seq += 2;
        return seq - 1;
    }
};

/// Scan source i: candidates are j > i joined to i by a 2-path and not
/// adjacent to i, visited in ascending j.
NodeScan scan_source(const Projection& proj, uint32_t i, float threshold,
                     std::size_t k, Scratch& sc, core::OpMeter& meter) {
    NodeScan rec;
    const uint32_t n = static_cast<uint32_t>(proj.offsets.size() - 1);
    const uint32_t adjacent = sc.next_pair(n);
    const uint32_t seen = adjacent + 1;
    for (const uint32_t* z = proj.begin(i); z != proj.end(i); ++z) sc.stamp[*z] = adjacent;
    sc.stamp[i] = adjacent;
    sc.candidates.clear();
    for (const uint32_t* z = proj.begin(i); z != proj.end(i); ++z) {
        for (const uint32_t* j = proj.begin(*z); j != proj.end(*z); ++j) {
            if (*j <= i || sc.stamp[*j] == adjacent || sc.stamp[*j] == seen) continue;
            sc.stamp[*j] = seen;
            sc.candidates.push_back(*j);
        }
    }
    std::sort(sc.candidates.begin(), sc.candidates.end());
    rec.candidates = static_cast<uint32_t>(sc.candidates.size());
    auto degree = [&proj](uint32_t z) { return proj.degree(z); };
    for (const uint32_t j : sc.candidates) {
        if (meter.tick()) {  // ARC-03: at most every 4,096 candidate visits
            rec.stopped = true;
            return rec;
        }
        const float s = legacy_cn_score(proj.begin(i), proj.end(i), proj.begin(j),
                                        proj.end(j), degree, sc.cn);
        if (s >= threshold) {
            ++rec.above;
            push_bounded(rec.best, k, ProposedLink{.source = i, .target = j, .ch_score = s});
        }
    }
    return rec;
}

/// Resolve the effective worker count for a predict() call.
uint32_t effective_threads(uint32_t requested) {
    // ARC-02: 0 asks for the engine's limit; nothing goes above it.
    const uint32_t limit = std::min(kMaxPredictThreads, core::worker_limit());
    return requested == 0 ? limit : std::min(limit, requested);
}

} // namespace

// ---- Construction -----------------------------------------------------------

CannistraciHebbSystem::CannistraciHebbSystem(const CannistraciHebbConfig& config)
    : config_(config) {}

// ---- legacy_cn_v1 for a single pair ----------------------------------------------

float CannistraciHebbSystem::score(const core::Graph& graph, uint32_t u, uint32_t v) const {
    const uint32_t n = graph.num_nodes();
    if (u >= n || v >= n || u == v) return 0.0f;
    // Distinct simple-projection neighbors of one node. Incoming-only
    // half-edges are invisible from the node itself, so use the full
    // projection for exact parity with predict().
    const Projection proj = build_projection(graph, nullptr, config_.evidence_only);
    std::vector<uint32_t> cn;
    auto degree = [&proj](uint32_t z) { return proj.degree(z); };
    return legacy_cn_score(proj.begin(u), proj.end(u), proj.begin(v), proj.end(v),
                           degree, cn);
}

// ---- Predict (read-only) ----------------------------------------------------

CannistraciHebbResult CannistraciHebbSystem::predict(const core::Graph& graph) const {
    CannistraciHebbResult result;
    const uint32_t n = graph.num_nodes();
    result.next_source = n;
    // Zero means zero: no proposals wanted, nothing scanned.
    if (config_.max_proposals == 0 || n == 0) return result;

    // ARC-03: the projection is the scan's big allocation; check while
    // building it, not only once scanning starts.
    core::OpMeter build_meter(config_.control);
    if (build_meter.check_now()) {
        result.status = PredictStatus::Stopped;
        result.stop_reason = build_meter.reason();
        result.next_source = 0;
        return result;
    }
    const Projection proj = build_projection(graph, &build_meter, config_.evidence_only);
    if (proj.stopped) {
        result.status = PredictStatus::Stopped;
        result.stop_reason = build_meter.reason();
        result.next_source = 0;
        return result;
    }
    for (uint32_t z = 0; z < n; ++z) {
        const uint64_t d = proj.degree(z);
        result.wedge_estimate += d * (d - (d > 0 ? 1 : 0)) / 2;
    }

    const std::size_t k = config_.max_proposals;
    const uint64_t max_work = config_.max_work;
    const uint32_t num_blocks = (n + kPredictBlockNodes - 1) / kPredictBlockNodes;
    std::vector<std::vector<NodeScan>> blocks(num_blocks);
    std::atomic<uint32_t> next_block{0};
    std::atomic<uint64_t> done_work{0};
    std::atomic<bool> halted{false};
    std::atomic<uint8_t> halt_reason{0};

    // Blocks are claimed in ascending order and every claimed block is
    // finished. A worker stops claiming once the finished work exceeds
    // max_work; the finished blocks all lie in the claimed prefix, so the
    // source-order cut below falls inside that prefix and every source
    // before it has been scanned — the cut is the same for any worker
    // count.
    auto worker = [&]() {
        Scratch sc;
        core::OpMeter meter(config_.control);
        while (true) {
            if (halted.load(std::memory_order_relaxed) || meter.check_now()) {
                if (meter.reason() != core::StopReason::None) {
                    halt_reason.store(static_cast<uint8_t>(meter.reason()));
                    halted.store(true, std::memory_order_relaxed);
                }
                break;
            }
            if (max_work != kUnlimitedWork &&
                done_work.load(std::memory_order_acquire) > max_work) {
                break;
            }
            const uint32_t b = next_block.fetch_add(1u, std::memory_order_relaxed);
            if (b >= num_blocks) break;
            const uint32_t begin = b * kPredictBlockNodes;
            const uint32_t end = std::min(n, begin + kPredictBlockNodes);
            auto& records = blocks[b];
            records.reserve(end - begin);
            uint64_t work = 0;
            for (uint32_t i = begin; i < end; ++i) {
                records.push_back(scan_source(proj, i, config_.threshold, k, sc, meter));
                if (records.back().stopped) {
                    halt_reason.store(static_cast<uint8_t>(meter.reason()));
                    halted.store(true, std::memory_order_relaxed);
                    break;
                }
                work += records.back().candidates;
            }
            done_work.fetch_add(work, std::memory_order_acq_rel);
        }
    };

    core::WorkerLease lease(n < kParallelPredictMinNodes ? 1u : effective_threads(config_.threads));
    const uint32_t threads = lease.threads();
    {
        std::vector<std::thread> pool;
        if (threads > 1) pool.reserve(threads - 1);
        for (uint32_t t = 1; t < threads; ++t) pool.emplace_back(worker);
        worker();  // the calling thread is worker 0
        for (auto& t : pool) t.join();
    }

    // A stop publishes nothing: no proposals, status Stopped (ARC-03).
    if (halted.load()) {
        result.status = PredictStatus::Stopped;
        result.stop_reason = static_cast<core::StopReason>(halt_reason.load());
        result.next_source = 0;
        result.candidates_evaluated = done_work.load();
        return result;
    }

    // Merge in source order on the calling thread.
    std::vector<ProposedLink> heap;
    uint64_t work = 0;
    bool stopped = false;
    for (uint32_t b = 0; b < num_blocks && !stopped; ++b) {
        const uint32_t begin = b * kPredictBlockNodes;
        for (std::size_t r = 0; r < blocks[b].size(); ++r) {
            const NodeScan& rec = blocks[b][r];
            if (max_work != kUnlimitedWork && work + rec.candidates > max_work) {
                result.status = PredictStatus::Partial;
                result.next_source = begin + static_cast<uint32_t>(r);
                stopped = true;
                break;
            }
            work += rec.candidates;
            result.candidates_above_threshold += rec.above;
            for (const auto& link : rec.best) push_bounded(heap, k, link);
        }
        if (!stopped && blocks[b].size() <
                            std::min(n, begin + kPredictBlockNodes) - begin) {
            // An unclaimed block: only possible once the limit was passed.
            result.status = PredictStatus::Partial;
            result.next_source = begin + static_cast<uint32_t>(blocks[b].size());
            stopped = true;
        }
    }
    result.candidates_evaluated = work;
    std::sort(heap.begin(), heap.end(), better);
    result.proposals = std::move(heap);
    return result;
}

// ---- Predict and insert -----------------------------------------------------

CannistraciHebbResult
CannistraciHebbSystem::predict_and_insert(core::Graph &graph,
                                         core::EventLog *event_log) const {
  // Run prediction on the current graph state (possibly on several
  // workers; the insert phase below stays sequential — single-writer).
  auto result = predict(graph);
  // A partial scan makes no global top-k claim: report, never apply.
  if (result.status != PredictStatus::Complete) return result;

  // Insert proposed links into the graph
  for (const auto &link : result.proposals) {
    // Compute semantic length from the CH score (higher score = shorter length)
    float length = 1.0f / (1.0f + link.ch_score);

    // An evidence-only scan re-proposes pairs an earlier scan already
    // linked; only a new link counts and is recorded.
    const bool added =
        config_.symmetric
            ? graph.add_edge(link.source, link.target, config_.initial_weight, length,
                             core::EdgeType::Hallucinated, config_.initial_conductivity)
            : graph.add_directed_edge(link.source, link.target, config_.initial_weight,
                                      length, core::EdgeType::Hallucinated,
                                      config_.initial_conductivity);
    if (!added) continue;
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
