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
// Joint access (spec v1.1 ARC-04, wave 20): the host's CQL engine is not
// thread-safe, so the host binds `command` and `capture` through its
// session's core::OwnerLane — the same lane its dashboard holds while it
// handles input and renders. The server itself serializes IPC-side
// executions (command_mutex_) and adds the ordering guarantees:
//   - Event sequence: enqueue(event, seq) takes the event's sequence number
//     (EventLog::recorded_total); every delta and batch frame carries it.
//   - Snapshot placement: `capture` returns a snapshot with its watermark
//     (the last event it reflects), read under the owner lane in one
//     operation; the lane is released before layout and encoding. The
//     server puts the FullSnapshot ahead of the first queued frame with
//     events past the watermark and drops queued frames it fully covers.
//     A client therefore sees every event exactly once: in the snapshot or
//     after it. On connect the client is registered for broadcasts before
//     the capture, so no event falls between the two.
//   - One reply per request: every decoded CommandRequest gets exactly one
//     CommandResult — the command's outcome, a refusal from the owner lane
//     (busy / shutting down), or "cancelled: server shutting down" for a
//     request that arrived but never ran. Replies already queued are
//     flushed on shutdown. A client that disconnects does not cancel a
//     command already admitted; nothing is ever retried.
//   - Stream (spec v1.1 UX-04, wave 32): each server draws a nonzero
//     stream id at start; every snapshot, delta and batch carries it, so
//     a viewer never compares sequence numbers across an engine restart.
//   - Slow subscriber (UX-04 step 3): a client's queue is bounded
//     (4 × the frame cap). When a fan-out would overflow it, the queued
//     event frames are dropped (command replies and snapshots stay), the
//     client stops receiving event frames, and its service thread sends a
//     fresh FullSnapshot, whose watermark covers everything dropped. The
//     recorder and the other clients never wait on a slow viewer.
//   - Frame size (review gap G3): a snapshot larger than the frame cap is
//     re-encoded without node embeddings; if it still does not fit, the
//     client is dropped with a stderr line naming the sizes, never sent a
//     frame its peer must refuse.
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
#include <optional>
#include <stop_token>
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
    /// A captured snapshot and the last event sequence it reflects.
    struct SnapshotCapture {
        core::GraphSnapshot snapshot;
        uint64_t watermark = 0;  ///< 0 = unsequenced
    };

    struct Delegates {
        /// Legacy capture without a watermark (used when `capture` is unset).
        std::function<core::GraphSnapshot()> snapshot{};
        std::function<std::pair<bool, std::string>(uint32_t id,
                                                   const std::string& cql)>
            command{};
        /// Preferred: snapshot + watermark read as one operation under the
        /// host's owner lane (see the class banner).
        std::function<SnapshotCapture()> capture{};
        /// Preferred (last, so positional initializers keep their meaning): run one command under a stop token (a CancelRequest
        /// or server shutdown requests the stop). Used instead of
        /// `command` when set.
        std::function<std::pair<bool, std::string>(uint32_t id, const std::string& cql,
                                                   std::stop_token stop)>
            command_stoppable{};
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
    /// relies on. Events recorded after stop() are dropped. `seq` is the
    /// event's sequence number (EventLog::recorded_total() read in the
    /// hook); 0 means unsequenced.
    void enqueue(const core::GraphEvent& event, uint64_t seq = 0);

    /// This run's stream id (nonzero; a new server is a new stream).
    [[nodiscard]] uint64_t stream_id() const noexcept { return stream_id_; }

    /// Times a client's queue overflowed and was resynchronized.
    [[nodiscard]] uint64_t queue_overflows() const noexcept {
        return overflows_.load(std::memory_order_relaxed);
    }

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
    /// One queued outbound payload and the highest event sequence it
    /// carries (0 for replies and unsequenced frames).
    struct Outbound {
        std::vector<std::byte> bytes;
        uint64_t max_seq = 0;
    };

    struct Client {
        explicit Client(std::unique_ptr<Connection> connection)
            : conn(std::move(connection)) {}

        std::unique_ptr<Connection> conn;
        std::vector<std::byte> recv_buffer;  ///< partial-frame stitching
        std::mutex out_mutex;                 ///< guards out_queue
        std::deque<Outbound> out_queue;       ///< framed payloads, FIFO
        std::size_t queued_bytes = 0;         ///< guarded by out_mutex
        /// Event frames were dropped: send a fresh snapshot, and queue no
        /// event frames until then (UX-04 step 3).
        std::atomic<bool> resync_pending{false};
        std::thread service;
        std::atomic<bool> dead{false};

        // Commands run on a runner thread, one at a time and in arrival
        // order, so the service thread keeps reading frames (a
        // CancelRequest among them) while a command runs.
        std::mutex cmd_mutex;                   ///< guards the four below
        std::deque<CommandRequest> cmd_pending; ///< received, not started
        std::optional<uint32_t> cmd_running;    ///< id of the running command
        std::stop_source cmd_stop;              ///< stop for the running command
        bool runner_busy = false;
        std::thread runner;                     ///< joined by the service thread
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
    void handle_inbound(const std::shared_ptr<Client>& client, const IncomingFrame& frame);

    /// Drains the client's outbound queue on its owner thread.
    /// Returns false when a send failed (caller drops the client).
    [[nodiscard]] bool drain_outbound(Client& client);

    /// Appends one payload to the client's outbound queue.
    void enqueue_outbound(Client& client, std::vector<std::byte> payload,
                          uint64_t max_seq = 0);

    /// Captures, encodes (within the frame cap) and places one
    /// FullSnapshot in the client's queue by its watermark. Returns false
    /// when the snapshot cannot fit a frame (the caller drops the client).
    [[nodiscard]] bool send_snapshot(Client& client);

    /// The capture delegate behind the no-crash fallback: a throwing or
    /// unset delegate still yields a decodable (empty) snapshot.
    [[nodiscard]] SnapshotCapture capture_snapshot() const;

    /// Answers every complete CommandRequest left in the client's receive
    /// buffer with "cancelled: server shutting down" (exactly one reply
    /// per request, even for those that never ran).
    void cancel_pending_requests(Client& client);

    /// Queue a decoded command and start the runner if it is idle.
    void submit_command(const std::shared_ptr<Client>& client, CommandRequest request);

    /// Runner body: run queued commands until none is left.
    void run_commands(const std::shared_ptr<Client>& client);

    /// Run one command through the delegates (exceptions become replies).
    CommandResult execute_command(const CommandRequest& request, std::stop_token stop);

    /// A CancelRequest: drop a queued command (answered "cancelled") or
    /// request a stop on the running one.
    void cancel_command(Client& client, uint32_t id);

    /// Derived from [ipc].heartbeat_interval_ms, clamped so broadcast
    /// latency stays viz-smooth even when the config is coarse.
    static uint32_t server_tick_ms(const IpcConfig& cfg);

    const std::string socket_path_;
    const std::size_t max_payload_bytes_ = 0;
    const std::size_t max_clients_ = 0;
    const uint32_t tick_ms_ = 50;
    const std::size_t queue_budget_bytes_ = 0;  ///< per client
    const uint64_t stream_id_ = 0;
    std::atomic<uint64_t> overflows_{0};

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
    std::vector<std::pair<core::GraphEvent, uint64_t>> events_;  ///< (event, seq)

    /// Serializes IPC-side command executions against each other (the
    /// honest-limitation note in the class banner explains what it does
    /// NOT cover).
    std::mutex command_mutex_;

    std::atomic<bool> stopping_{false};
    std::thread accept_thread_;
    std::thread broadcast_thread_;
};

} // namespace apeiron::ipc
