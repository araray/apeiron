// src/systems/LinkScores.cpp
// ============================================================================
// Apeiron — Link prediction model family (spec v1.1 Part 09)
// ============================================================================
//
// See LinkScores.hpp for the definitions, universes and the top-k contract.
//
// Execution: the candidate pairs are grouped by their smaller endpoint
// ("source"). Groups are handed to workers in blocks of ascending sources;
// each group keeps its own bounded top-k, and the merge runs in source
// order on the calling thread, so the result and the max_work cut are the
// same for any worker count (the legacy_cn_v1 engine's scheme).
//
// ============================================================================

#include "apeiron/core/Metrics.hpp"
#include "apeiron/core/Trace.hpp"
#include "apeiron/core/Workers.hpp"
#include "apeiron/systems/LinkScores.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <iterator>
#include <thread>

namespace apeiron::systems {

namespace {

constexpr uint32_t kMaxThreads = 16;
constexpr uint32_t kBlockGroups = 64;
constexpr uint32_t kParallelMinGroups = 128;

/// Sorted distinct neighbors, no self-loops, CSR.
struct Projection {
    std::vector<uint32_t> offsets{};
    std::vector<uint32_t> adj{};
    bool stopped = false;

    [[nodiscard]] uint32_t n() const noexcept { return static_cast<uint32_t>(offsets.size() - 1); }
    [[nodiscard]] uint32_t degree(uint32_t z) const noexcept { return offsets[z + 1] - offsets[z]; }
    [[nodiscard]] const uint32_t* begin(uint32_t z) const noexcept { return adj.data() + offsets[z]; }
    [[nodiscard]] const uint32_t* end(uint32_t z) const noexcept { return adj.data() + offsets[z + 1]; }
    [[nodiscard]] bool adjacent(uint32_t a, uint32_t b) const noexcept {
        return std::binary_search(begin(a), end(a), b);
    }
};

Projection build(const core::Graph& graph, bool evidence_only, const LinkExclusions* ex,
                 core::OpMeter* meter) {
    // Operational signal aprn_projection_build_seconds, by recipe: the
    // evidence-only or every-relation projection, with exclusions or not.
    std::string recipe = evidence_only ? "evidence" : "all_relations";
    if (ex && (!ex->nodes.empty() || !ex->edges.empty())) recipe += "_excluding";
    core::MetricTimer timer("aprn_projection_build_seconds", {{"recipe", recipe}});
    core::TraceSpan span(core::TraceStage::GraphBuild);
    span.count("nodes", graph.num_nodes());
    const uint32_t n = graph.num_nodes();
    std::vector<uint8_t> gone;
    std::vector<std::pair<uint32_t, uint32_t>> cut;
    if (ex) {
        gone.assign(n, 0);
        for (const auto x : ex->nodes)
            if (x < n) gone[x] = 1;
        for (auto [a, b] : ex->edges) cut.emplace_back(std::min(a, b), std::max(a, b));
        std::sort(cut.begin(), cut.end());
    }
    const auto dropped = [&](uint32_t a, uint32_t b) {
        if (gone.empty() && cut.empty()) return false;
        if (!gone.empty() && (gone[a] || gone[b])) return true;
        return std::binary_search(cut.begin(), cut.end(),
                                  std::pair<uint32_t, uint32_t>{std::min(a, b), std::max(a, b)});
    };
    std::vector<std::vector<uint32_t>> sets(n);
    for (uint32_t u = 0; u < n; ++u) {
        if (meter && meter->tick()) return Projection{.stopped = true};
        for (const auto& e : graph.neighbors(u)) {
            const uint32_t v = e.target;
            if (v == u || v >= n) continue;
            if (evidence_only && e.type == core::EdgeType::Hallucinated) continue;
            if (dropped(u, v)) continue;
            sets[u].push_back(v);
            sets[v].push_back(u);
        }
    }
    Projection p;
    p.offsets.assign(static_cast<std::size_t>(n) + 1, 0);
    for (uint32_t u = 0; u < n; ++u) {
        auto& s = sets[u];
        std::sort(s.begin(), s.end());
        s.erase(std::unique(s.begin(), s.end()), s.end());
        p.offsets[u + 1] = p.offsets[u] + static_cast<uint32_t>(s.size());
    }
    p.adj.reserve(p.offsets[n]);
    for (auto& s : sets) p.adj.insert(p.adj.end(), s.begin(), s.end());
    return p;
}

/// Per-worker scratch: a generation-stamped membership array.
struct Scratch {
    std::vector<uint32_t> stamp;
    uint32_t seq = 0;
    std::vector<uint32_t> list, list2;

    uint32_t fresh(std::size_t n) {
        if (stamp.size() < n) {
            stamp.assign(n, 0);
            seq = 0;
        }
        if (seq == UINT32_MAX) {
            std::fill(stamp.begin(), stamp.end(), 0);
            seq = 0;
        }
        return ++seq;
    }
};

/// Everything one pair's family yields.
struct Family {
    double   score = 0.0;
    uint64_t paths = 0;
    uint32_t internal = 0;
    bool     complete = true;
    std::vector<std::vector<uint32_t>> witnesses;
    // Full record (explain only)
    std::vector<std::vector<uint32_t>> all_paths;
    std::vector<double> contributions;
    std::vector<LinkInternal> nodes;
};

/// Score the family of (u, v). `full` fills the explanation fields.
/// `cap` > 0: more paths than that make the pair incomplete (no score).
Family family(const Projection& p, uint32_t u, uint32_t v, LinkMethod m, uint32_t keep,
              uint64_t cap, bool full, Scratch& sc) {
    Family f;
    const uint32_t n = p.n();
    // Internal vertices and, for L3, the ordered internal pairs.
    std::vector<uint32_t>& C = sc.list;
    C.clear();
    std::vector<std::pair<uint32_t, uint32_t>> l3;
    if (link_method_length(m) == 2) {
        std::set_intersection(p.begin(u), p.end(u), p.begin(v), p.end(v), std::back_inserter(C));
        f.paths = C.size();
        if (cap > 0 && f.paths > cap) {
            f.complete = false;
            return f;
        }
    } else {
        std::vector<uint32_t>& nb = sc.list2;
        for (const uint32_t* a = p.begin(u); a != p.end(u); ++a) {
            if (*a == v) continue;
            nb.clear();
            std::set_intersection(p.begin(*a), p.end(*a), p.begin(v), p.end(v),
                                  std::back_inserter(nb));
            for (const uint32_t b : nb) {
                if (b == u) continue;
                l3.emplace_back(*a, b);
                if (cap > 0 && l3.size() > cap) {
                    f.paths = l3.size();
                    f.complete = false;
                    return f;
                }
            }
        }
        f.paths = l3.size();
        for (const auto& [a, b] : l3) {
            C.push_back(a);
            C.push_back(b);
        }
        std::sort(C.begin(), C.end());
        C.erase(std::unique(C.begin(), C.end()), C.end());
    }
    f.internal = static_cast<uint32_t>(C.size());
    if (C.empty()) return f;

    // d_i and d_e per internal vertex (C is sorted: index by binary search).
    const uint32_t mark = sc.fresh(n);
    for (const uint32_t z : C) sc.stamp[z] = mark;
    std::vector<uint32_t> di(C.size()), de(C.size());
    for (std::size_t k = 0; k < C.size(); ++k) {
        const uint32_t z = C[k];
        uint32_t in = 0, ends = 0;
        for (const uint32_t* w = p.begin(z); w != p.end(z); ++w) {
            if (sc.stamp[*w] == mark) ++in;
            else if (*w == u || *w == v) ++ends;
        }
        di[k] = in;
        de[k] = p.degree(z) - in - ends;
        if (full) {
            LinkInternal li{.node = z, .degree = p.degree(z), .d_internal = in, .d_external = de[k],
                            .external = {}};
            for (const uint32_t* w = p.begin(z); w != p.end(z); ++w)
                if (sc.stamp[*w] != mark && *w != u && *w != v) li.external.push_back(*w);
            f.nodes.push_back(std::move(li));
        }
    }
    const auto idx = [&](uint32_t z) {
        return static_cast<std::size_t>(std::lower_bound(C.begin(), C.end(), z) - C.begin());
    };

    // Per-term contributions in canonical order.
    std::vector<double> contrib;
    std::vector<std::vector<uint32_t>> terms;
    if (link_method_length(m) == 2) {
        const double c2 = static_cast<double>(C.size());
        for (std::size_t k = 0; k < C.size(); ++k) {
            const double d = p.degree(C[k]);
            double t = 0.0;
            switch (m) {
                case LinkMethod::CommonNeighbors:    t = 1.0; break;
                case LinkMethod::ResourceAllocation: t = d > 0 ? 1.0 / d : 0.0; break;
                case LinkMethod::LegacyCn:           t = 1.0 / (1.0 + std::max(0.0, d - c2)); break;
                case LinkMethod::Ch2L2:              t = (1.0 + di[k]) / (1.0 + de[k]); break;
                case LinkMethod::Ch3L2:              t = 1.0 / (1.0 + de[k]); break;
                case LinkMethod::Ch3L3:              break;
            }
            contrib.push_back(t);
            terms.push_back({u, C[k], v});
        }
    } else {
        for (const auto& [a, b] : l3) {
            const double ea = de[idx(a)], eb = de[idx(b)];
            contrib.push_back(1.0 / std::sqrt((1.0 + ea) * (1.0 + eb)));
            terms.push_back({u, a, b, v});
        }
    }
    double sum = 0.0;
    for (const double t : contrib) sum += t;
    // legacy_cn_v1 has always been a float score: rounding here keeps its
    // values, ties and order identical to CannistraciHebbSystem.
    f.score = m == LinkMethod::LegacyCn ? static_cast<double>(static_cast<float>(sum)) : sum;

    // Strongest witnesses: largest contribution, ties in canonical order.
    if (keep > 0) {
        std::vector<std::size_t> order(contrib.size());
        for (std::size_t k = 0; k < order.size(); ++k) order[k] = k;
        const std::size_t take = std::min<std::size_t>(keep, order.size());
        std::partial_sort(order.begin(), order.begin() + static_cast<std::ptrdiff_t>(take),
                          order.end(), [&](std::size_t x, std::size_t y) {
                              if (contrib[x] != contrib[y]) return contrib[x] > contrib[y];
                              return x < y;
                          });
        for (std::size_t k = 0; k < take; ++k) f.witnesses.push_back(terms[order[k]]);
    }
    if (full) {
        f.all_paths = std::move(terms);
        f.contributions = std::move(contrib);
    }
    return f;
}

bool better(const LinkCandidate& a, const LinkCandidate& b) noexcept {
    if (a.score != b.score) return a.score > b.score;
    if (a.source != b.source) return a.source < b.source;
    return a.target < b.target;
}

void push_bounded(std::vector<LinkCandidate>& heap, std::size_t k, LinkCandidate c) {
    if (heap.size() < k) {
        heap.push_back(std::move(c));
        std::push_heap(heap.begin(), heap.end(), better);
    } else if (better(c, heap.front())) {
        std::pop_heap(heap.begin(), heap.end(), better);
        heap.back() = std::move(c);
        std::push_heap(heap.begin(), heap.end(), better);
    }
}

/// Every w joined to s by a simple path of h edges and not adjacent to
/// s (w != s), ascending; with `above_only`, only w > s.
void reach(const Projection& p, uint32_t s, uint32_t h, bool above_only, Scratch& sc,
           std::vector<uint32_t>& out) {
    out.clear();
    const uint32_t n = p.n();
    if (sc.stamp.size() < n) {
        sc.stamp.assign(n, 0);
        sc.seq = 0;
    }
    if (sc.seq > UINT32_MAX - 2) {
        std::fill(sc.stamp.begin(), sc.stamp.end(), 0);
        sc.seq = 0;
    }
    const uint32_t near = ++sc.seq;
    const uint32_t seen = ++sc.seq;
    for (const uint32_t* z = p.begin(s); z != p.end(s); ++z) sc.stamp[*z] = near;
    sc.stamp[s] = near;
    const auto add = [&](uint32_t w) {
        if ((above_only && w <= s) || sc.stamp[w] == near || sc.stamp[w] == seen) return;
        sc.stamp[w] = seen;
        out.push_back(w);
    };
    for (const uint32_t* a = p.begin(s); a != p.end(s); ++a) {
        for (const uint32_t* b = p.begin(*a); b != p.end(*a); ++b) {
            if (*b == s) continue;
            if (h == 2) {
                add(*b);
                continue;
            }
            for (const uint32_t* w = p.begin(*b); w != p.end(*b); ++w) {
                if (*w != *a) add(*w);
            }
        }
    }
    std::sort(out.begin(), out.end());
}

struct GroupScan {
    uint64_t candidates = 0;
    uint64_t eligible = 0;
    uint64_t incomplete = 0;
    std::vector<LinkCandidate> best;
    bool stopped = false;
};

uint32_t effective_threads(uint32_t requested) {
    // ARC-02: 0 asks for the engine's limit; nothing goes above it.
    const uint32_t limit = std::min(kMaxThreads, core::worker_limit());
    return requested == 0 ? limit : std::min(limit, requested);
}

}  // namespace

const char* link_method_id(LinkMethod m) noexcept {
    switch (m) {
        case LinkMethod::CommonNeighbors:    return "common_neighbors";
        case LinkMethod::ResourceAllocation: return "resource_allocation";
        case LinkMethod::LegacyCn:           return "legacy_cn_v1";
        case LinkMethod::Ch2L2:              return "ch2_l2_v1";
        case LinkMethod::Ch3L2:              return "ch3_l2_v1";
        case LinkMethod::Ch3L3:              return "ch3_l3_v1";
    }
    return "ch3_l2_v1";
}

std::optional<LinkMethod> parse_link_method(std::string_view id) noexcept {
    for (const auto m : {LinkMethod::CommonNeighbors, LinkMethod::ResourceAllocation,
                         LinkMethod::LegacyCn, LinkMethod::Ch2L2, LinkMethod::Ch3L2,
                         LinkMethod::Ch3L3}) {
        if (id == link_method_id(m)) return m;
    }
    return std::nullopt;
}

const char* link_universe_name(LinkUniverse u) noexcept {
    switch (u) {
        case LinkUniverse::Local:  return "local";
        case LinkUniverse::Rerank: return "rerank";
        case LinkUniverse::Global: break;
    }
    return "global";
}

LinkScoreResult score_links(const core::Graph& graph, const LinkScoreConfig& cfg) {
    core::TraceSpan scoring(core::TraceStage::Scoring);
    scoring.count("nodes", graph.num_nodes());
    LinkScoreResult result;
    result.method = cfg.method;
    result.universe = cfg.universe;
    const uint32_t n = graph.num_nodes();
    result.next_source = n;
    if (cfg.max == 0 || n == 0) return result;  // zero means zero: no scan

    core::OpMeter build_meter(cfg.control);
    if (build_meter.check_now()) {
        result.status = PredictStatus::Stopped;
        result.stop_reason = build_meter.reason();
        result.next_source = 0;
        return result;
    }
    const Projection p = build(graph, cfg.evidence_only, nullptr, &build_meter);
    if (p.stopped) {
        result.status = PredictStatus::Stopped;
        result.stop_reason = build_meter.reason();
        result.next_source = 0;
        return result;
    }
    for (uint32_t z = 0; z < n; ++z) {
        const uint64_t d = p.degree(z);
        result.wedge_estimate += d * (d > 0 ? d - 1 : 0) / 2;
        for (const uint32_t* b = p.begin(z); b != p.end(z); ++b) {
            if (*b <= z) continue;
            result.l3_estimate += (d > 0 ? d - 1 : 0) * (p.degree(*b) > 0 ? p.degree(*b) - 1 : 0);
        }
    }
    const uint32_t h = link_method_length(cfg.method);

    // Groups: every source (global), or the sources of an explicit list.
    std::vector<uint32_t> group_source;
    std::vector<std::vector<uint32_t>> group_targets;  // explicit lists only
    const bool explicit_pairs = cfg.universe != LinkUniverse::Global;
    if (explicit_pairs) {
        std::vector<std::pair<uint32_t, uint32_t>> pairs;
        if (cfg.universe == LinkUniverse::Rerank) {
            for (auto [a, b] : cfg.pairs) {
                if (a == b || a >= n || b >= n) continue;
                pairs.emplace_back(std::min(a, b), std::max(a, b));
            }
        } else {
            Scratch sc;
            std::vector<uint32_t> partners;
            std::vector<uint32_t> seeds = cfg.seeds;
            std::sort(seeds.begin(), seeds.end());
            seeds.erase(std::unique(seeds.begin(), seeds.end()), seeds.end());
            for (const uint32_t s : seeds) {
                if (s >= n) continue;
                reach(p, s, h, false, sc, partners);
                for (const uint32_t w : partners) pairs.emplace_back(std::min(s, w), std::max(s, w));
            }
        }
        std::sort(pairs.begin(), pairs.end());
        pairs.erase(std::unique(pairs.begin(), pairs.end()), pairs.end());
        for (const auto& [a, b] : pairs) {
            if (group_source.empty() || group_source.back() != a) {
                group_source.push_back(a);
                group_targets.emplace_back();
            }
            group_targets.back().push_back(b);
        }
    } else {
        group_source.resize(n);
        for (uint32_t i = 0; i < n; ++i) group_source[i] = i;
    }
    const auto groups = static_cast<uint32_t>(group_source.size());
    if (groups == 0) return result;

    const std::size_t k = cfg.max;
    core::WorkerLease lease(groups < kParallelMinGroups ? 1u : effective_threads(cfg.threads));
    const uint32_t threads = lease.threads();
    // ARC-02: blocks by estimated path counts, so a hub's group is a block
    // of its own instead of holding a run of light groups behind it. The
    // estimate counts the paths from a source: its wedges (sum of its
    // neighbours' degrees) for length 2, one hop further for length 3; an
    // explicit list scales its targets by the source's degree. Blocks are
    // ranges of ascending sources, so the merge and the max_work cut do not
    // depend on them.
    std::vector<uint32_t> block_start;
    {
        std::vector<uint64_t> w2(n, 0);
        for (uint32_t z = 0; z < n; ++z)
            for (const uint32_t* b = p.begin(z); b != p.end(z); ++b) w2[z] += p.degree(*b);
        std::vector<uint64_t> est(groups, 1);
        for (uint32_t g = 0; g < groups; ++g) {
            const uint32_t u = group_source[g];
            if (explicit_pairs) {
                est[g] += static_cast<uint64_t>(group_targets[g].size()) * (p.degree(u) + 1);
            } else if (h >= 3) {
                for (const uint32_t* b = p.begin(u); b != p.end(u); ++b) est[g] += w2[*b];
            } else {
                est[g] += w2[u];
            }
        }
        uint64_t total = 0;
        for (const uint64_t e : est) total += e;
        // Several blocks per worker, so stealing evens out the rest.
        const uint64_t target = threads > 1 ? total / (static_cast<uint64_t>(threads) * 16) + 1 : total + 1;
        block_start = core::partition_by_work(est, target, kBlockGroups);
    }
    const auto num_blocks = static_cast<uint32_t>(block_start.size());
    const auto block_end = [&](uint32_t b) { return b + 1 < num_blocks ? block_start[b + 1] : groups; };
    std::vector<std::vector<GroupScan>> blocks(num_blocks);
    std::atomic<uint32_t> next_block{0};
    std::atomic<uint64_t> done_work{0};
    std::atomic<bool> halted{false};
    std::atomic<uint8_t> halt_reason{0};

    auto scan_group = [&](uint32_t g, Scratch& sc, core::OpMeter& meter) {
        GroupScan rec;
        const uint32_t u = group_source[g];
        std::vector<uint32_t> targets;
        if (explicit_pairs) {
            targets = group_targets[g];
        } else {
            reach(p, u, h, true, sc, targets);
        }
        for (const uint32_t v : targets) {
            if (meter.tick()) {
                rec.stopped = true;
                return rec;
            }
            if (p.adjacent(u, v)) continue;  // an existing link is not a candidate
            ++rec.candidates;
            Family f = family(p, u, v, cfg.method, cfg.witnesses, cfg.max_paths_per_pair, false, sc);
            if (!f.complete) {
                ++rec.incomplete;
                continue;
            }
            if (f.score > 0.0 && f.score >= cfg.threshold) {
                ++rec.eligible;
                push_bounded(rec.best, k,
                             LinkCandidate{.source = u, .target = v, .score = f.score, .paths = f.paths,
                                           .internal = f.internal,
                                           .witnesses = std::move(f.witnesses)});
            }
        }
        return rec;
    };

    auto worker = [&]() {
        Scratch sc;
        core::OpMeter meter(cfg.control);
        while (true) {
            if (halted.load(std::memory_order_relaxed) || meter.check_now()) {
                if (meter.reason() != core::StopReason::None) {
                    halt_reason.store(static_cast<uint8_t>(meter.reason()));
                    halted.store(true, std::memory_order_relaxed);
                }
                break;
            }
            if (cfg.max_work != kUnlimitedWork &&
                done_work.load(std::memory_order_acquire) > cfg.max_work) {
                break;
            }
            const uint32_t b = next_block.fetch_add(1u, std::memory_order_relaxed);
            if (b >= num_blocks) break;
            const uint32_t begin = block_start[b];
            const uint32_t end = block_end(b);
            auto& records = blocks[b];
            records.reserve(end - begin);
            uint64_t work = 0;
            for (uint32_t g = begin; g < end; ++g) {
                records.push_back(scan_group(g, sc, meter));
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

    {
        std::vector<std::thread> pool;
        if (threads > 1) pool.reserve(threads - 1);
        for (uint32_t t = 1; t < threads; ++t) pool.emplace_back(worker);
        worker();
        for (auto& t : pool) t.join();
    }
    if (halted.load()) {
        result.status = PredictStatus::Stopped;
        result.stop_reason = static_cast<core::StopReason>(halt_reason.load());
        result.next_source = 0;
        result.candidates_evaluated = done_work.load();
        return result;
    }

    std::vector<LinkCandidate> heap;
    uint64_t work = 0;
    bool cut = false;
    for (uint32_t b = 0; b < num_blocks && !cut; ++b) {
        const uint32_t begin = block_start[b];
        for (std::size_t r = 0; r < blocks[b].size(); ++r) {
            GroupScan& rec = blocks[b][r];
            if (cfg.max_work != kUnlimitedWork && work + rec.candidates > cfg.max_work) {
                result.status = PredictStatus::Partial;
                result.next_source = group_source[begin + r];
                cut = true;
                break;
            }
            work += rec.candidates;
            result.candidates_eligible += rec.eligible;
            result.incomplete_pairs += rec.incomplete;
            for (auto& c : rec.best) push_bounded(heap, k, std::move(c));
        }
        if (!cut && blocks[b].size() < block_end(b) - begin) {
            result.status = PredictStatus::Partial;
            result.next_source = group_source[begin + blocks[b].size()];
            cut = true;
        }
    }
    result.candidates_evaluated = work;
    std::sort(heap.begin(), heap.end(), better);
    result.proposals = std::move(heap);
    return result;
}

LinkExplanation explain_link(const core::Graph& graph, uint32_t u, uint32_t v, LinkMethod m,
                             const LinkExclusions& exclude, bool evidence_only) {
    LinkExplanation ex;
    ex.method = m;
    ex.source = std::min(u, v);
    ex.target = std::max(u, v);
    ex.excluded = exclude;
    const uint32_t n = graph.num_nodes();
    if (u == v || u >= n || v >= n) return ex;
    const Projection p = build(graph, evidence_only, &exclude, nullptr);
    if (p.adjacent(ex.source, ex.target)) {
        ex.adjacent = true;
        return ex;
    }
    Scratch sc;
    Family f = family(p, ex.source, ex.target, m, 0, 0, true, sc);
    ex.score = f.score;
    ex.paths = std::move(f.all_paths);
    ex.contributions = std::move(f.contributions);
    ex.internal = std::move(f.nodes);
    return ex;
}

namespace {

std::optional<uint32_t> parse_id(std::string_view t) {
    while (!t.empty() && t.front() == ' ') t.remove_prefix(1);
    while (!t.empty() && t.back() == ' ') t.remove_suffix(1);
    if (t.empty() || t.size() > 10) return std::nullopt;
    uint64_t v = 0;
    for (const char c : t) {
        if (c < '0' || c > '9') return std::nullopt;
        v = v * 10 + static_cast<uint64_t>(c - '0');
    }
    if (v > UINT32_MAX) return std::nullopt;
    return static_cast<uint32_t>(v);
}

std::vector<std::string_view> split(std::string_view t, char sep) {
    std::vector<std::string_view> out;
    std::size_t at = 0;
    while (true) {
        const std::size_t k = t.find(sep, at);
        out.push_back(t.substr(at, k == std::string_view::npos ? std::string_view::npos : k - at));
        if (k == std::string_view::npos) break;
        at = k + 1;
    }
    return out;
}

}  // namespace

std::optional<std::vector<uint32_t>> parse_link_nodes(std::string_view text) {
    std::vector<uint32_t> out;
    for (const auto item : split(text, ',')) {
        const auto id = parse_id(item);
        if (!id) return std::nullopt;
        out.push_back(*id);
    }
    return out;
}

std::optional<std::vector<std::pair<uint32_t, uint32_t>>> parse_link_pairs(std::string_view text) {
    std::vector<std::pair<uint32_t, uint32_t>> out;
    for (const auto item : split(text, ',')) {
        const auto ends = split(item, '-');
        if (ends.size() != 2) return std::nullopt;
        const auto a = parse_id(ends[0]);
        const auto b = parse_id(ends[1]);
        if (!a || !b || *a == *b) return std::nullopt;
        out.emplace_back(*a, *b);
    }
    return out;
}

double link_score(const core::Graph& graph, uint32_t u, uint32_t v, LinkMethod m,
                  bool evidence_only) {
    return explain_link(graph, u, v, m, {}, evidence_only).score;
}

}  // namespace apeiron::systems
