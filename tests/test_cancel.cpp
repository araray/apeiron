// Spec v1.1 ARC-03: stopping MAPPER, CONSISTENCY, a shell statement and an
// IPC command.
//
//   - MAPPER (both in the cover loop and while building the eccentricity
//     lens) and CONSISTENCY stop on a requested token, report nothing but
//     the reason, and classify as `canceled`
//   - InterruptScope: SIGINT requests the token; the previous handler is
//     restored afterwards
//   - IPC: a CancelRequest drops a queued command (answered "cancelled"
//     without running) and stops a running one, which answers itself

#include "apeiron/core/Graph.hpp"
#include "apeiron/core/Interrupt.hpp"
#include "apeiron/ipc/IpcClient.hpp"
#include "apeiron/ipc/IpcConfig.hpp"
#include "apeiron/ipc/IpcServer.hpp"
#include "apeiron/query/Executor.hpp"
#include "apeiron/systems/SheafConsistency.hpp"

#include "test_helpers.hpp"

#include <gtest/gtest.h>

#include <atomic>
#include <chrono>
#include <csignal>
#include <map>
#include <mutex>
#include <thread>
#include <vector>

using namespace apeiron;
using namespace std::chrono_literals;
using apeiron::test::TempFile;

namespace {

core::Graph ring(uint32_t n)
{
    core::Graph g(n);
    for (uint32_t i = 0; i < n; ++i) {
        (void)g.add_edge(i, (i + 1) % n, 1.0f, 1.0f, core::EdgeType::HNSW);
    }
    return g;
}

std::atomic<int> g_previous_handler_calls{0};
extern "C" void previous_handler(int) { g_previous_handler_calls.fetch_add(1); }

} // namespace

TEST(Cancel, MapperStopsInTheCoverAndInTheLens)
{
    auto g = ring(40);
    std::stop_source source;
    source.request_stop();
    query::ExecutorContext ctx;
    ctx.graph = &g;
    ctx.stop = source.get_token();
    query::Executor exec(ctx);
    for (const char* q : {"MAPPER", "MAPPER lens=eccentricity"}) {
        const auto r = exec.run(q);
        EXPECT_FALSE(r.success) << q;
        EXPECT_EQ(r.status, query::Status::Canceled) << q;
        EXPECT_NE(r.message.find("stopped (cancelled)"), std::string::npos) << r.message;
    }
    // The same statements complete without a stop.
    exec.context().stop = {};
    EXPECT_TRUE(exec.run("MAPPER").success);
}

TEST(Cancel, ConsistencyStopsAndReportsNothing)
{
    auto g = ring(300);
    std::vector<std::vector<float>> vecs(300, std::vector<float>{1.0f, 0.0f});
    const systems::VectorAccessor vec = [&](uint32_t n) { return vecs[n].data(); };
    const systems::NeighborAccessor nbrs = [&](uint32_t n) {
        std::vector<std::pair<uint32_t, float>> out;
        for (const auto& e : g.neighbors(n)) out.emplace_back(e.target, e.weight);
        return out;
    };
    systems::SheafConfig cfg;
    std::stop_source source;
    source.request_stop();
    cfg.control.stop = source.get_token();
    const auto stopped = systems::compute_consistency(vec, nbrs, 300, 2, cfg);
    EXPECT_EQ(stopped.stop_reason, core::StopReason::Cancelled);
    EXPECT_NE(stopped.error.find("stopped (cancelled)"), std::string::npos);
    EXPECT_EQ(stopped.total_edges, 0u);

    cfg.control = {};
    const auto done = systems::compute_consistency(vec, nbrs, 300, 2, cfg);
    EXPECT_EQ(done.stop_reason, core::StopReason::None);
    EXPECT_TRUE(done.error.empty());
    EXPECT_EQ(done.total_edges, 300u);
}

TEST(Cancel, InterruptScopeTurnsSigintIntoAStopAndRestoresTheHandler)
{
    struct sigaction mine {};
    mine.sa_handler = previous_handler;
    sigemptyset(&mine.sa_mask);
    struct sigaction saved {};
    ASSERT_EQ(::sigaction(SIGINT, &mine, &saved), 0);
    {
        core::InterruptScope scope;
        ASSERT_TRUE(scope.active());
        const auto token = scope.token();
        EXPECT_FALSE(token.stop_requested());
        ASSERT_EQ(::raise(SIGINT), 0);
        const auto until = std::chrono::steady_clock::now() + 2s;
        while (!token.stop_requested() && std::chrono::steady_clock::now() < until) {
            std::this_thread::sleep_for(1ms);
        }
        EXPECT_TRUE(token.stop_requested());
        EXPECT_TRUE(scope.interrupted());
    }
    // Restored: SIGINT reaches the previous handler again.
    const int before = g_previous_handler_calls.load();
    ASSERT_EQ(::raise(SIGINT), 0);
    EXPECT_EQ(g_previous_handler_calls.load(), before + 1);
    ::sigaction(SIGINT, &saved, nullptr);
}

TEST(Cancel, IpcCancelDropsAQueuedCommandAndStopsTheRunningOne)
{
    TempFile socket_file{".sock"};
    ipc::IpcConfig cfg{};
    cfg.enabled = true;
    cfg.socket_path = socket_file.string();
    cfg.max_clients = 2;
    cfg.buffer_size_kb = 1024;
    cfg.heartbeat_interval_ms = 20;

    std::mutex ran_mutex;
    std::vector<uint32_t> ran;
    std::atomic<bool> first_started{false};
    ipc::IpcServer::Delegates delegates{};
    delegates.command_stoppable = [&](uint32_t id, const std::string&, std::stop_token stop)
        -> std::pair<bool, std::string> {
        {
            std::lock_guard<std::mutex> lock(ran_mutex);
            ran.push_back(id);
        }
        first_started = true;
        // A long statement that checks its token.
        const auto until = std::chrono::steady_clock::now() + 10s;
        while (!stop.stop_requested() && std::chrono::steady_clock::now() < until) {
            std::this_thread::sleep_for(1ms);
        }
        return {false, stop.stop_requested() ? "stopped (cancelled)" : "ran to the end"};
    };
    auto server = ipc::IpcServer::start(cfg, std::move(delegates));
    ASSERT_NE(server, nullptr);

    ipc::IpcClient client(cfg.resolved_socket_path());
    client.set_auto_reconnect(false);
    ASSERT_TRUE(client.connect());
    core::GraphSnapshot snap;
    core::EventLog replay;
    std::map<uint32_t, std::string> replies;
    const auto poll = [&] {
        client.poll(5, snap, replay,
                    [&](const ipc::CommandResult& r) { replies[r.id] = r.message; });
    };

    ASSERT_TRUE(client.send_command(1, "long one"));
    ASSERT_TRUE(client.send_command(2, "queued"));
    const auto start = std::chrono::steady_clock::now();
    while (!first_started && std::chrono::steady_clock::now() - start < 5s) poll();
    ASSERT_TRUE(first_started);

    ASSERT_TRUE(client.send_cancel(2));  // queued: dropped, answered at once
    ASSERT_TRUE(client.send_cancel(1));  // running: stopped
    while (replies.size() < 2 && std::chrono::steady_clock::now() - start < 8s) poll();
    server->stop();

    ASSERT_EQ(replies.size(), 2u);
    EXPECT_EQ(replies[2], "cancelled: stopped before it ran");
    EXPECT_EQ(replies[1], "stopped (cancelled)");
    std::lock_guard<std::mutex> lock(ran_mutex);
    EXPECT_EQ(ran, std::vector<uint32_t>{1});  // the queued command never ran
}
