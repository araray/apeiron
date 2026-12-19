// tests/test_op_control.cpp
// ============================================================================
// Apeiron — stop tokens and deadlines for expensive operators (spec ARC-03)
// ============================================================================
//
//   - OpControl / OpMeter: defaults never stop; cancellation wins over the
//     deadline; a meter consults the control at most once per 4,096 ticks.
//   - Each operator publishes nothing it did not finish:
//       PREDICT   — status Stopped, no proposals, nothing inserted, at any
//                   worker count; a stop from another thread lands fast;
//       PATHFIND  — status Stopped, no route and no field;
//       HOMOLOGY  — stopped while building: nothing; stopped before H1:
//                   the exact H0 is kept and H1 is dropped;
//       COMMUNITY — labels unchanged.
//   - Through the executor: a stopped statement fails and names the reason;
//     query.deadline_ms bounds a long PREDICT.
// ============================================================================

#include "apeiron/core/Graph.hpp"
#include "apeiron/core/OpControl.hpp"
#include "apeiron/query/Executor.hpp"
#include "apeiron/systems/CannistraciHebb.hpp"
#include "apeiron/systems/Louvain.hpp"
#include "apeiron/systems/PersistentHomology.hpp"
#include "apeiron/systems/PhysarumSolver.hpp"

#include <gtest/gtest.h>

#include <chrono>
#include <cstdint>
#include <random>
#include <stop_token>
#include <thread>
#include <vector>

using namespace apeiron;
using core::OpControl;
using core::OpMeter;
using core::StopReason;
using namespace std::chrono_literals;

namespace {

OpControl cancelled_control(std::stop_source& source)
{
    source.request_stop();
    OpControl c;
    c.stop = source.get_token();
    return c;
}

/// A ring with chords: every node has neighbours, many 2-paths.
core::Graph ring_graph(uint32_t n)
{
    core::Graph g(n);
    for (uint32_t i = 0; i < n; ++i) {
        (void)g.add_edge(i, (i + 1) % n, 1.0f, 1.0f);
        (void)g.add_edge(i, (i + 7) % n, 0.5f, 2.0f);
    }
    return g;
}

/// Large random graph: enough candidate pairs that a full scan takes far
/// longer than the stop latencies asserted below.
core::Graph big_random_graph(uint32_t n, uint32_t degree)
{
    core::Graph g(n);
    std::mt19937 rng(11);
    std::uniform_int_distribution<uint32_t> pick(0, n - 1);
    for (uint32_t i = 0; i < n; ++i) {
        for (uint32_t k = 0; k < degree / 2; ++k) {
            const uint32_t j = pick(rng);
            if (j != i) (void)g.add_edge(i, j, 1.0f, 1.0f);
        }
    }
    return g;
}

} // namespace

// ---------------------------------------------------------------------------
// The control itself
// ---------------------------------------------------------------------------

TEST(OpControl, DefaultsNeverStop)
{
    const OpControl c;
    EXPECT_TRUE(c.unlimited());
    EXPECT_EQ(c.check(), StopReason::None);
    OpMeter meter(c);
    for (int i = 0; i < 10000; ++i) ASSERT_FALSE(meter.tick());
    EXPECT_FALSE(meter.check_now());
    EXPECT_EQ(OpControl::with_deadline_ms(0).check(), StopReason::None);
}

TEST(OpControl, CancellationWinsOverAPassedDeadline)
{
    std::stop_source source;
    OpControl c = cancelled_control(source);
    c.deadline = OpControl::Clock::now() - 1s;
    EXPECT_EQ(c.check(), StopReason::Cancelled);

    OpControl late;
    late.deadline = OpControl::Clock::now() - 1ms;
    EXPECT_FALSE(late.unlimited());
    EXPECT_EQ(late.check(), StopReason::Deadline);
    EXPECT_STREQ(core::stop_reason_name(StopReason::Deadline), "deadline");
}

TEST(OpControl, MeterChecksOncePerInterval)
{
    std::stop_source source;
    OpControl c;
    c.stop = source.get_token();
    OpMeter meter(c);
    source.request_stop();
    // The stop is seen at the next interval boundary, not before.
    for (uint32_t i = 1; i < OpControl::kCheckInterval; ++i) ASSERT_FALSE(meter.tick()) << i;
    EXPECT_TRUE(meter.tick());
    EXPECT_EQ(meter.reason(), StopReason::Cancelled);
    EXPECT_TRUE(meter.tick());  // stays stopped
}

// ---------------------------------------------------------------------------
// PREDICT
// ---------------------------------------------------------------------------

TEST(OpControlPredict, StoppedScanProposesAndInsertsNothing)
{
    for (uint32_t threads : {1u, 4u}) {
        SCOPED_TRACE("threads=" + std::to_string(threads));
        core::Graph g = ring_graph(2000);
        const std::size_t edges_before = g.num_edges();
        std::stop_source source;
        systems::CannistraciHebbConfig cfg;
        cfg.threshold = 0.0f;
        cfg.threads = threads;
        cfg.control = cancelled_control(source);
        systems::CannistraciHebbSystem ch(cfg);

        const auto read = ch.predict(g);
        EXPECT_EQ(read.status, systems::PredictStatus::Stopped);
        EXPECT_EQ(read.stop_reason, StopReason::Cancelled);
        EXPECT_TRUE(read.proposals.empty());

        const auto write = ch.predict_and_insert(g);
        EXPECT_EQ(write.status, systems::PredictStatus::Stopped);
        EXPECT_EQ(write.links_inserted, 0u);
        EXPECT_EQ(g.num_edges(), edges_before);
    }
}

TEST(OpControlPredict, StopFromAnotherThreadLandsQuickly)
{
    const core::Graph g = big_random_graph(40000, 60);
    systems::CannistraciHebbConfig cfg;
    cfg.threshold = 0.0f;
    cfg.threads = 2;
    std::stop_source source;
    cfg.control.stop = source.get_token();
    systems::CannistraciHebbSystem ch(cfg);

    systems::CannistraciHebbResult result;
    std::chrono::steady_clock::time_point stopped_at;
    std::thread scan([&] { result = ch.predict(g); });
    std::this_thread::sleep_for(20ms);
    stopped_at = std::chrono::steady_clock::now();
    source.request_stop();
    scan.join();
    const auto latency = std::chrono::steady_clock::now() - stopped_at;

    ASSERT_EQ(result.status, systems::PredictStatus::Stopped)
        << "the scan finished before the stop; enlarge the graph";
    EXPECT_EQ(result.stop_reason, StopReason::Cancelled);
    EXPECT_TRUE(result.proposals.empty());
    EXPECT_LT(latency, 500ms);
}

// ---------------------------------------------------------------------------
// PATHFIND, HOMOLOGY, COMMUNITY
// ---------------------------------------------------------------------------

TEST(OpControlPathfind, StoppedSolvePublishesNoRouteOrField)
{
    const core::Graph g = ring_graph(50);
    systems::PhysarumConfig cfg;
    std::stop_source source;
    cfg.control = cancelled_control(source);
    const auto r = systems::PhysarumSolver(cfg).solve(g, 0, 25);
    EXPECT_EQ(r.status, systems::PathStatus::Stopped);
    EXPECT_EQ(r.stop_reason, StopReason::Cancelled);
    EXPECT_STREQ(systems::path_status_name(r.status), "stopped");
    EXPECT_TRUE(r.primary_path.empty());
    EXPECT_TRUE(r.pressures.empty());
    EXPECT_TRUE(r.edge_conductivity.empty());

    systems::PhysarumConfig late;
    late.control.deadline = OpControl::Clock::now() - 1ms;
    const auto d = systems::PhysarumSolver(late).solve(g, 0, 25);
    EXPECT_EQ(d.status, systems::PathStatus::Stopped);
    EXPECT_EQ(d.stop_reason, StopReason::Deadline);
}

TEST(OpControlHomology, StoppedWhileBuildingPublishesNothing)
{
    auto dist = [](uint32_t i, uint32_t j) { return static_cast<float>(j - i); };
    systems::HomologyConfig cfg;
    std::stop_source source;
    cfg.control = cancelled_control(source);
    // Enough pairs (n = 200: 19,900) for the meter to reach a check.
    const auto rep = systems::compute_persistence_report(dist, 200, cfg);
    EXPECT_EQ(rep.status, systems::HomologyStatus::Stopped);
    EXPECT_EQ(rep.stop_reason, StopReason::Cancelled);
    EXPECT_TRUE(rep.intervals.empty());
    EXPECT_TRUE(systems::compute_dim0_merge_heights(dist, 200, cfg).empty());
}

TEST(OpControlHomology, StopBeforeH1KeepsTheExactH0)
{
    // 100 points: 4,950 pairs, so the build's single meter check (at pair
    // 4,096) passes; the last distance call requests the stop, which the
    // check before H1 sees. H0 must equal an unstopped run's H0.
    constexpr uint32_t n = 100;
    std::stop_source source;
    auto dist = [&source](uint32_t i, uint32_t j) {
        if (i == n - 2 && j == n - 1) source.request_stop();
        return static_cast<float>((i * 37 + j * 11) % 23) + 1.0f;
    };
    systems::HomologyConfig cfg;
    cfg.control.stop = source.get_token();
    const auto rep = systems::compute_persistence_report(dist, n, cfg);
    ASSERT_EQ(rep.status, systems::HomologyStatus::Stopped) << rep.detail;
    EXPECT_NE(rep.detail.find("H0 is exact"), std::string::npos) << rep.detail;

    auto plain = [](uint32_t i, uint32_t j) {
        return static_cast<float>((i * 37 + j * 11) % 23) + 1.0f;
    };
    systems::HomologyConfig h0_only;
    h0_only.max_dimension = 0;
    const auto full = systems::compute_persistence_report(plain, n, h0_only);
    std::vector<systems::PersistenceInterval> h0_full;
    for (const auto& iv : full.intervals) {
        if (iv.dimension == 0) h0_full.push_back(iv);
    }
    ASSERT_EQ(rep.intervals.size(), h0_full.size());
    for (std::size_t i = 0; i < h0_full.size(); ++i) {
        EXPECT_EQ(rep.intervals[i].dimension, 0);
        EXPECT_EQ(rep.intervals[i].birth, h0_full[i].birth);
        EXPECT_EQ(rep.intervals[i].death, h0_full[i].death);
    }
}

TEST(OpControlCommunity, StoppedLouvainReportsTheReason)
{
    const core::Graph g = ring_graph(300);
    systems::LouvainConfig cfg;
    std::stop_source source;
    cfg.control = cancelled_control(source);
    const auto r = systems::louvain(g, cfg);
    EXPECT_EQ(r.stop_reason, StopReason::Cancelled);
}

// ---------------------------------------------------------------------------
// Through the executor
// ---------------------------------------------------------------------------

TEST(OpControlExecutor, StoppedStatementsFailAndChangeNothing)
{
    core::Graph g = ring_graph(400);
    std::vector<uint32_t> labels(400, 7);
    std::stop_source source;
    source.request_stop();
    query::ExecutorContext ctx;
    ctx.graph = &g;
    ctx.communities = &labels;
    ctx.stop = source.get_token();
    query::Executor ex(ctx);
    const std::size_t edges_before = g.num_edges();

    const auto predict = ex.run("PREDICT threshold=0");
    EXPECT_FALSE(predict.success);
    EXPECT_NE(predict.message.find("stopped (cancelled)"), std::string::npos)
        << predict.message;
    EXPECT_EQ(g.num_edges(), edges_before);

    const auto community = ex.run("COMMUNITY");
    EXPECT_FALSE(community.success);
    EXPECT_NE(community.message.find("labels unchanged"), std::string::npos);
    EXPECT_EQ(labels, std::vector<uint32_t>(400, 7));

    const auto path = ex.run("PATHFIND 0 TO 200");
    EXPECT_FALSE(path.success);
    EXPECT_NE(path.message.find("stopped"), std::string::npos) << path.message;

    // Reads that run no expensive operator are unaffected.
    EXPECT_TRUE(ex.run("STATS").success);
}

TEST(OpControlExecutor, DeadlineBoundsALongPredict)
{
    core::Graph g = big_random_graph(40000, 60);
    query::ExecutorContext ctx;
    ctx.graph = &g;
    ctx.deadline_ms = 5;
    query::Executor ex(ctx);
    const auto start = std::chrono::steady_clock::now();
    const auto r = ex.run("PREDICT threshold=0");
    const auto took = std::chrono::steady_clock::now() - start;
    EXPECT_FALSE(r.success);
    EXPECT_NE(r.message.find("stopped (deadline)"), std::string::npos) << r.message;
    // 5 ms deadline; the bound leaves room for a loaded machine but not
    // for an unchecked phase (the projection build alone took ~170 ms).
    // Under AddressSanitizer everything runs several times slower, the
    // unchecked phase included, so the bound scales with it.
#if defined(__SANITIZE_ADDRESS__)
    constexpr int kSlowdown = 5;
#elif defined(__has_feature)
#if __has_feature(address_sanitizer)
    constexpr int kSlowdown = 5;
#else
    constexpr int kSlowdown = 1;
#endif
#else
    constexpr int kSlowdown = 1;
#endif
    EXPECT_LT(took, kSlowdown * 100ms) << std::chrono::duration_cast<std::chrono::milliseconds>(took).count()
                           << " ms";
}
