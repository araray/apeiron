// src/core/SearchHarness.cpp
// ============================================================================
// Apeiron — recall harness against the exact reference. See SearchHarness.hpp.
// ============================================================================

#include "apeiron/core/SearchHarness.hpp"

#include "apeiron/util/Json.hpp"

#include <algorithm>
#include <chrono>
#include <numeric>
#include <random>
#include <unordered_set>

namespace apeiron::core {

namespace {

using Clock = std::chrono::steady_clock;

double micros_since(Clock::time_point t0)
{
    return std::chrono::duration<double, std::micro>(Clock::now() - t0).count();
}

/// k + 1 searched, the query itself dropped, cut to k.
std::vector<SearchResult> without_self(std::vector<SearchResult> r, EntityId self, std::size_t k)
{
    r.erase(std::remove_if(r.begin(), r.end(),
                           [self](const SearchResult& x) { return x.entity_id == self; }),
            r.end());
    if (r.size() > k) r.resize(k);
    return r;
}

const char* metric_name(simd::Metric m)
{
    switch (m) {
        case simd::Metric::L2:     return "l2";
        case simd::Metric::Cosine: return "cosine";
        case simd::Metric::IP:     return "ip";
    }
    return "unknown";
}

} // namespace

RecallReport recall_curve(const HNSWIndex& index, std::size_t k, const std::vector<std::size_t>& efs,
                          std::size_t samples, uint64_t seed)
{
    RecallReport report;
    report.k = k;
    report.seed = seed;
    report.metric = metric_name(index.metric());
    report.selection = neighbor_selection_name(index.selection());
    report.nodes = index.node_count();
    report.reachable = index.reachable_from_entry();
    report.link_problem = index.link_problem();

    // Eligible entities with vectors, ascending and unique: the query pool.
    std::vector<EntityId> pool;
    for (uint32_t node = 0; node < index.node_count(); ++node) {
        if (index.node_eligible(node) && index.vector_of(index.node_entity(node)) != nullptr) {
            pool.push_back(index.node_entity(node));
        }
    }
    std::sort(pool.begin(), pool.end());
    pool.erase(std::unique(pool.begin(), pool.end()), pool.end());
    if (samples != 0 && samples < pool.size()) {
        std::mt19937_64 rng(seed);
        std::shuffle(pool.begin(), pool.end(), rng);
        pool.resize(samples);
        std::sort(pool.begin(), pool.end());
    }
    report.queries = pool.size();
    if (pool.empty() || k == 0) return report;

    // Exact reference per query.
    std::vector<std::vector<SearchResult>> exact(pool.size());
    double exact_evals = 0.0, exact_us = 0.0;
    for (std::size_t q = 0; q < pool.size(); ++q) {
        const float* vec = index.vector_of(pool[q]);
        SearchStats stats;
        const auto t0 = Clock::now();
        exact[q] = without_self(index.exact_search(vec, k + 1, &stats), pool[q], k);
        exact_us += micros_since(t0);
        exact_evals += static_cast<double>(stats.distance_evaluations);
    }
    report.exact_mean_evaluations = exact_evals / static_cast<double>(pool.size());
    report.exact_mean_latency_us = exact_us / static_cast<double>(pool.size());

    for (const std::size_t ef : efs) {
        RecallPoint point;
        point.ef = ef;
        std::vector<double> latencies;
        latencies.reserve(pool.size());
        double recall_sum = 0.0, evals = 0.0;
        for (std::size_t q = 0; q < pool.size(); ++q) {
            const float* vec = index.vector_of(pool[q]);
            SearchStats stats;
            const auto t0 = Clock::now();
            const auto approx = without_self(index.search(vec, k + 1, ef, &stats), pool[q], k);
            latencies.push_back(micros_since(t0));
            evals += static_cast<double>(stats.distance_evaluations);
            if (approx.size() < k) ++point.underfilled;

            std::unordered_set<EntityId> got;
            for (const auto& r : approx) got.insert(r.entity_id);
            std::size_t hit = 0;
            std::size_t first_miss = exact[q].size();
            for (std::size_t i = 0; i < exact[q].size(); ++i) {
                if (got.count(exact[q][i].entity_id)) {
                    ++hit;
                } else if (first_miss == exact[q].size()) {
                    first_miss = i;
                }
            }
            const double r = exact[q].empty() ? 1.0
                                              : static_cast<double>(hit) /
                                                    static_cast<double>(exact[q].size());
            recall_sum += r;
            if (r < 0.90) ++point.below_090;
            if (r < point.min_recall) {
                point.min_recall = r;
                point.witness = RankWitness{.query = pool[q],
                                            .missing = exact[q][first_miss].entity_id,
                                            .exact_rank = first_miss + 1,
                                            .distance = exact[q][first_miss].distance,
                                            .query_recall = r};
            }
        }
        const auto n = static_cast<double>(pool.size());
        point.recall = recall_sum / n;
        point.mean_evaluations = evals / n;
        point.mean_latency_us = std::accumulate(latencies.begin(), latencies.end(), 0.0) / n;
        std::sort(latencies.begin(), latencies.end());
        const auto pct = [&latencies](std::size_t p) {
            return latencies[std::min(latencies.size() - 1, (latencies.size() * p) / 100)];
        };
        point.p50_latency_us = pct(50);
        point.p95_latency_us = pct(95);
        point.p99_latency_us = pct(99);
        report.curve.push_back(point);
    }
    return report;
}

OperatingPoint choose_operating_point(const RecallReport& report, double target)
{
    OperatingPoint op;
    std::vector<const RecallPoint*> by_ef;
    for (const auto& p : report.curve) by_ef.push_back(&p);
    std::sort(by_ef.begin(), by_ef.end(),
              [](const RecallPoint* a, const RecallPoint* b) { return a->ef < b->ef; });
    for (const RecallPoint* p : by_ef) {
        op.best_recall = std::max(op.best_recall, p->recall);
        if (!op.found && p->recall >= target) {
            op.found = true;
            op.ef = p->ef;
            op.recall = p->recall;
            op.p95_latency_us = p->p95_latency_us;
        }
    }
    return op;
}

std::string recall_report_json(const RecallReport& report)
{
    util::JsonWriter w;
    w.begin_object();
    w.key("k");       w.value(static_cast<uint64_t>(report.k));
    w.key("queries"); w.value(static_cast<uint64_t>(report.queries));
    w.key("seed");    w.value(report.seed);
    w.key("metric");  w.value(report.metric);
    w.key("selection"); w.value(report.selection);
    w.key("nodes");   w.value(report.nodes);
    w.key("reachable"); w.value(report.reachable);
    w.key("links");   w.value(report.link_problem.empty() ? std::string("ok") : report.link_problem);
    w.key("exact");
    w.begin_object();
    w.key("mean_evaluations"); w.value(report.exact_mean_evaluations);
    w.key("mean_latency_us");  w.value(report.exact_mean_latency_us);
    w.end_object();
    w.key("curve");
    w.begin_array();
    for (const auto& p : report.curve) {
        w.begin_object();
        w.key("ef");               w.value(static_cast<uint64_t>(p.ef));
        w.key("recall");           w.value(p.recall);
        w.key("min_recall");       w.value(p.min_recall);
        w.key("mean_evaluations"); w.value(p.mean_evaluations);
        w.key("underfilled");      w.value(static_cast<uint64_t>(p.underfilled));
        w.key("mean_latency_us");  w.value(p.mean_latency_us);
        w.key("p50_latency_us");   w.value(p.p50_latency_us);
        w.key("p95_latency_us");   w.value(p.p95_latency_us);
        w.key("p99_latency_us");   w.value(p.p99_latency_us);
        w.key("below_090");        w.value(p.below_090);
        if (p.min_recall < 1.0) {
            w.key("witness");
            w.begin_object();
            w.key("query");      w.value(static_cast<uint64_t>(p.witness.query));
            w.key("missing");    w.value(static_cast<uint64_t>(p.witness.missing));
            w.key("exact_rank"); w.value(static_cast<uint64_t>(p.witness.exact_rank));
            w.key("distance");   w.value(p.witness.distance);
            w.key("recall");     w.value(p.witness.query_recall);
            w.end_object();
        }
        w.end_object();
    }
    w.end_array();
    w.end_object();
    return w.take();
}

} // namespace apeiron::core
