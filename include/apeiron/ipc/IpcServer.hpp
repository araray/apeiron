// include/apeiron/ipc/IpcServer.hpp
// ============================================================================
// Apeiron — engine-side IPC server (Tier-3, viz spec §6.4)
// ============================================================================
//
// Serves one engine's live session to viz clients over the apeiron_ipc
// transport: a FullSnapshot on connect and on every Heartbeat (§6.4 step
// 2), EdgeDelta/NodeDelta broadcasts plus one EventBatch per flush for
// every graph event the session records, and CommandResult replies for CQL
// CommandRequests. Disconnects are clean and a reconnect gets a fresh
// FullSnapshot (§6.4 step 4) — the engine keeps running either way.
//
// Shape: GUI-free and delegate-based, so apeiron_ipc stays session-agnostic.
// The host (src/main.cpp's interactive entry, the tests) binds:
//   Delegates::snapshot  → build a fresh GraphSnapshot (this runs a force
//                           layout, so the server only ever calls it on its
//                           own threads — never under the event hook);
//   Delegates::command   → run one CQL command, answering (ok, message).
//
// Concurrency design (the documented choices behind §6.4):
//   - Threads: one accept thread (which also reaps dead clients), one
//     broadcast thread, and one service thread per client. A client's
//     service thread is the single owner of its Connection (Connection's
//     contract): it alone polls receives and sends, and every outbound
//     message rides the client's FIFO queue first, so per-client message
//     order is total — the connect snapshot can never be overtaken by a
//     broadcast, and replies queue in arrival order.
//   - enqueue() is the EventLog hook target: mutex + push + notify only.
//     It never re-enters any log, and no lock a recorder takes is held
//     across it (the only ordering is EventLog's own mutex → the server's
//     event-queue mutex; no path takes them the other way round, so the
//     fan-out cannot deadlock a recorder).
//   - Flush cadence: the broadcast thread wakes on the server tick —
//     heartbeat_interval_ms clamped to [10, 100] ms — and, whenever the
//     tick finds a non-empty queue, drains it in one flush: one
//     EdgeDelta/NodeDelta per convertible event (EdgeAdded/EdgeRemoved →
//     EdgeDelta; NodeScoreUpdated/ConsistencyComputed/CommunityChanged →
//     NodeDelta; PhysarumSolveCompleted is replay-only and rides the
//     batch), followed by one EventBatch of the raw events. Deltas lead,
//     the replay batch trails.
//   - Client cap: a connection beyond max_clients is accepted and closed
//     immediately, without a FullSnapshot — the viz sees a clean
//     disconnect and may retry; dead clients are reaped within a tick, so
//     a freed slot serves the reconnect with a fresh FullSnapshot.
//
// Honest limitation: Delegates::command runs the host's CQL engine,
// which is itself NOT thread-safe. The server serializes IPC-side
// executions against each other (command_mutex_), but an interactive
// thread's own executor run may still execute concurrently with an IPC
// one. The headless path — one host thread plus the server — is the
// verified arrangement; live dashboards accept the race as a known 9c
// limitation.
//
// ============================================================================

#pragma once

#include "apeiron/core/EventLog.hpp"
#include "apeiron/core/GraphSnapshot.hpp"
#include "apeiron/ipc/Connection.hpp"
#include "apeiron/ipc/IpcConfig.hpp"
#include "apeiron/ipc/Protocol.hpp"

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace apeiron::ipc {

class IpcServer {
public:
    /// Host bindings (see the class banner). `snapshot` feeds every
    /// FullSnapshot (connect + Heartbeat reply); `command` runs one
    /// CommandRequest and answers (ok, message) — the server echoes the
    /// request id itself.
    struct Delegates {
        std::function<core::GraphSnapshot()> snapshot;
        std::function<std::pair<bool, std::string>(uint32_t id,
                                                   const std::string& cql)>
            command;
    };

    /// Binds the listener at cfg.resolved_socket_path() and spawns the
    /// server threads. Returns nullptr — after one stderr line saying
    /// why — when the socket cannot be bound: the engine then simply
    /// continues without IPC (§6.4's "never crash" rule).
    [[nodiscard]] static std::unique_ptr<IpcServer>
    start(const IpcConfig& cfg, Delegates&& delegates);

    /// EventLog hook target (phase 9c): the cheap fan-out entry point.
    /// Called once per recorded event on the recording thread, under the
    /// log's own lock — see the class banner for the guarantees this
    /// relies on. Events recorded after stop() are dropped.
    void enqueue(const core::GraphEvent& event);

    /// Joins every thread, closes all clients and unlinks the socket
    /// file (the listener destructor's job on POSIX; on Windows the
    /// pipe name dies with its last instance handle). Idempotent; the
    /// destructor calls it, so a double call from the host is harmless.
    void stop();

    IpcServer(const IpcServer&) = delete;
    IpcServer& operator=(const IpcServer&) = delete;
    ~IpcServer();

private:
    /// One connected viz client. The service thread is the Connection's
    /// single owner: recv_buffer and every send belong to it alone;
    /// producers (accept thread, broadcast thread, itself for replies)
    /// only append to the outbound queue under out_mutex. `dead` is the
    /// service thread's last act; the accept thread reaps flagged
    /// entries (joining their threads), which frees the slot. The
    /// connection is held behind the portable Connection face — the
    /// accept() handoff picks the concrete platform wrapper.
    struct Client {
        explicit Client(std::unique_ptr<Connection> connection)
            : conn(std::move(connection)) {}

        std::unique_ptr<Connection> conn;
        std::vector<std::byte> recv_buffer;  ///< partial-frame stitching
        std::mutex out_mutex;                 ///< guards out_queue
        std::deque<std::vector<std::byte>> out_queue;  ///< framed payloads
        std::thread service;
        std::atomic<bool> dead{false};
    };

    /// Binds the listener; throws std::runtime_error when the socket
    /// cannot be established (start() catches that and reports).
    IpcServer(const IpcConfig& cfg, Delegates&& delegates);

    /// Spawns the accept + broadcast threads on a fully-constructed
    /// server (start() unwinds through stop() if a spawn fails).
    void launch();

    /// Accept loop: caps, refuses, hands each client its connect
    /// FullSnapshot and reaps the dead.
    void accept_loop();

    /// Broadcast loop: drains the event queue at the server tick and
    /// fans the encoded frames out to every client.
    void broadcast_loop();

    /// Per-client service loop: bounded receive poll, inbound dispatch,
    /// FIFO outbound drain. Runs on the client's own thread.
    void service_loop(const std::shared_ptr<Client>& client);

    /// Joins + drops clients flagged dead (accept loop only).
    void reap_dead_clients();

    /// Inbound dispatch: enqueues the reply payload(s) into the
    /// client's outbound queue (never sends directly — FIFO ordering).
    void handle_inbound(Client& client, const IncomingFrame& frame);

    /// Drains the client's outbound queue on its owner thread.
    /// Returns false when a send failed (caller drops the client).
    [[nodiscard]] bool drain_outbound(Client& client);

    /// Appends one payload to the client's outbound queue.
    void enqueue_outbound(Client& client, std::vector<std::byte> payload);

    /// Delegates_.snapshot() behind the no-crash fallback: a throwing
    /// or unset delegate still yields a decodable (empty) snapshot.
    [[nodiscard]] std::vector<std::byte> snapshot_payload() const;

    /// Derived from [ipc].heartbeat_interval_ms, clamped so broadcast
    /// latency stays viz-smooth even when the config is coarse.
    static uint32_t server_tick_ms(const IpcConfig& cfg);

    const std::string socket_path_;
    const std::size_t max_payload_bytes_ = 0;
    const std::size_t max_clients_ = 0;
    const uint32_t tick_ms_ = 50;

    Delegates delegates_;

    /// The platform listener behind the portable ConnectionServer face
    /// (make_server_listener() in Connection.hpp hands back the
    /// Unix-domain server on POSIX, the named-pipe server under
    /// _WIN32).
    std::unique_ptr<ConnectionServer> listener_;

    std::mutex clients_mutex_;
    std::vector<std::shared_ptr<Client>> clients_;

    std::mutex events_mutex_;
    std::condition_variable events_cv_;
    std::vector<core::GraphEvent> events_;

    /// Serializes IPC-side command executions against each other (the
    /// honest-limitation note in the class banner explains what it does
    /// NOT cover).
    std::mutex command_mutex_;

    std::atomic<bool> stopping_{false};
    std::thread accept_thread_;
    std::thread broadcast_thread_;
};

} // namespace apeiron::ipc
