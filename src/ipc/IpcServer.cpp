// src/ipc/IpcServer.cpp
// ============================================================================
// Apeiron — engine-side IPC server (Tier-3, viz spec §6.4)
// ============================================================================
//
// The thread layout and the policy choices (client cap, flush cadence, the
// command-serialization limitation) are documented in IpcServer.hpp's
// class banner; this file implements them.
//
// ============================================================================

#include "apeiron/core/Workers.hpp"
#include "apeiron/ipc/IpcServer.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <exception>
#include <random>
#include <utility>

namespace apeiron::ipc {

namespace {

/// Accept-poll cadence; also the reaping cadence for dead clients.
constexpr uint32_t kAcceptPollMs = 50;

/// A nonzero id for this server run (spec v1.1 UX-04): random bits mixed
/// with the clock, so two runs in one second still differ.
uint64_t make_stream_id()
{
    std::random_device rd;
    uint64_t id = (static_cast<uint64_t>(rd()) << 32) ^ static_cast<uint64_t>(rd());
    id ^= static_cast<uint64_t>(
        std::chrono::steady_clock::now().time_since_epoch().count());
    return id == 0 ? 1 : id;
}

} // namespace

// ---- Construction / teardown --------------------------------------------------

IpcServer::IpcServer(const IpcConfig& cfg, Delegates&& delegates)
    : socket_path_(cfg.resolved_socket_path()),
      max_payload_bytes_(static_cast<std::size_t>(
                              std::max(1, cfg.buffer_size_kb)) *
                          1024u),
      max_clients_(
          static_cast<std::size_t>(std::max(0, cfg.max_clients))),
      tick_ms_(server_tick_ms(cfg)),
      queue_budget_bytes_(4u * max_payload_bytes_),
      stream_id_(make_stream_id()),
      delegates_(std::move(delegates))
{
    // The hook contract makes the push the only allocation on the
    // recording path, so the queue starts with real headroom.
    constexpr std::size_t kEventQueueReserve = 1024;
    events_.reserve(kEventQueueReserve);

    // The one operation expected to fail: binding the listener. Everything
    // that can throw stays here, ahead of any thread spawn — launch()
    // runs only on a fully-constructed server. The platform factory
    // picks the concrete transport (§6.1): Unix-domain on POSIX,
    // named pipe under _WIN32.
    listener_ = make_server_listener(socket_path_);
}

IpcServer::~IpcServer()
{
    stop();
}

uint32_t IpcServer::server_tick_ms(const IpcConfig& cfg)
{
    // Clamp into a viz-smooth band: a coarse heartbeat_interval_ms (the
    // spec default is 5s) must not turn into broadcast latency, and a
    // tiny configured value must not turn the server into a busy loop.
    constexpr int kMinTickMs = 10;
    constexpr int kMaxTickMs = 100;
    int tick = cfg.heartbeat_interval_ms;
    if (tick < kMinTickMs) tick = kMinTickMs;
    if (tick > kMaxTickMs) tick = kMaxTickMs;
    return static_cast<uint32_t>(tick);
}

std::unique_ptr<IpcServer>
IpcServer::start(const IpcConfig& cfg, Delegates&& delegates)
{
    try {
        // The constructor binds (and its exception text carries the errno);
        // launch() only spawns threads — if a spawn throws, the local
        // unique_ptr unwinds through ~IpcServer → stop(), so the
        // threads that did start are joined, never leaked.
        auto server = std::unique_ptr<IpcServer>(
            new IpcServer(cfg, std::move(delegates)));
        server->launch();
        return server;
    } catch (const std::exception& e) {
        std::fprintf(stderr,
                     "aprn: IPC server not started (%s) — continuing "
                     "without IPC\n",
                     e.what());
        return nullptr;
    } catch (...) {
        std::fprintf(stderr,
                     "aprn: IPC server not started (unknown error) — "
                     "continuing without IPC\n");
        return nullptr;
    }
}

void IpcServer::launch()
{
    accept_thread_ = std::thread([this] { accept_loop(); });
    broadcast_thread_ = std::thread([this] { broadcast_loop(); });
}

void IpcServer::stop()
{
    if (stopping_.exchange(true)) return;  // idempotent

    // Wake the broadcast tick early, then take the producers down first so
    // no new work enters any client queue behind this point.
    {
        std::lock_guard<std::mutex> lock(events_mutex_);
        events_cv_.notify_all();
    }
    if (accept_thread_.joinable()) accept_thread_.join();
    if (broadcast_thread_.joinable()) broadcast_thread_.join();

    // Service threads exit on their own at the next poll tick — each is
    // the sole owner of its Connection, so only it may close it. With the
    // accept thread joined, nobody else reaps: take the registry, join
    // what is left, then let the Client objects (and their closed
    // wrappers) go.
    std::vector<std::shared_ptr<Client>> remaining;
    {
        std::lock_guard<std::mutex> lock(clients_mutex_);
        remaining.swap(clients_);
    }
    for (const auto& client : remaining) {
        if (client->service.joinable()) client->service.join();
    }

    // Closes the listener's held client face and unlinks the socket file
    // (§6.4 step 4, engine-side half).
    listener_.reset();
}

// ---- Event intake (the EventLog hook target) ----------------------------------

void IpcServer::enqueue(const core::GraphEvent& event, uint64_t seq)
{
    // Hook contract: mutex + push + notify only, never an EventLog call.
    // A recorder that raced past the host's hook-clearing gets its event
    // dropped rather than queued into a stopped server.
    if (stopping_.load(std::memory_order_relaxed)) return;
    {
        std::lock_guard<std::mutex> lock(events_mutex_);
        events_.emplace_back(event, seq);
    }
    events_cv_.notify_one();
}

// ---- Accept loop ----------------------------------------------------------------

void IpcServer::accept_loop()
{
    while (!stopping_.load(std::memory_order_relaxed)) {
        reap_dead_clients();

        auto accepted = listener_->accept(kAcceptPollMs);
        if (!accepted) continue;

        bool at_cap = false;
        {
            std::lock_guard<std::mutex> lock(clients_mutex_);
            at_cap = clients_.size() >= max_clients_;
        }
        if (at_cap) {
            // Documented cap policy: the connection is accepted, then
            // closed at once with no FullSnapshot — the viz sees a
            // clean disconnect and may retry once a slot frees. Both
            // descriptors (the wrapper's dup and the listener's own
            // face) must go, or the peer would never see the EOF.
            accepted.reset();
            listener_->close_client();
            continue;
        }

        // Register the client for broadcasts FIRST, then capture: every
        // event either precedes the capture (it is in the snapshot, and
        // any queued copy is dropped by send_snapshot) or follows it (it
        // is queued behind the snapshot). Building the snapshot before
        // registering would lose the events recorded in between. The
        // service thread starts only after the snapshot is placed, so
        // nothing is sent ahead of it.
        auto client = std::make_shared<Client>(std::move(accepted));
        {
            std::lock_guard<std::mutex> lock(clients_mutex_);
            clients_.push_back(client);
        }
        if (!send_snapshot(*client)) {
            client->conn.reset();
            client->dead.store(true);
            continue;  // the reaper removes it
        }
        {
            std::lock_guard<std::mutex> lock(clients_mutex_);
            client->service =
                std::thread([this, client] { service_loop(client); });
        }
    }
}

void IpcServer::reap_dead_clients()
{
    // Accept-loop only (stop() drains the registry after joining this
    // thread, so the two joiners never overlap).
    std::vector<std::shared_ptr<Client>> dead;
    {
        std::lock_guard<std::mutex> lock(clients_mutex_);
        std::erase_if(clients_,
                      [&dead](const std::shared_ptr<Client>& c) {
                          if (!c->dead.load(std::memory_order_relaxed)) {
                              return false;
                          }
                          dead.push_back(c);
                          return true;
                      });
    }
    // Join outside the registry lock; the shared_ptr keeps each Client
    // (and its closed wrapper) alive until its thread is down.
    for (const auto& client : dead) {
        if (client->service.joinable()) client->service.join();
    }
}

// ---- Broadcast loop -----------------------------------------------------------

void IpcServer::broadcast_loop()
{
    const auto tick = std::chrono::milliseconds(
        static_cast<std::chrono::milliseconds::rep>(tick_ms_));
    while (!stopping_.load(std::memory_order_relaxed)) {
        // Flush cadence (the documented choice): wake on the server
        // tick — not on every enqueue — so a burst of recordings
        // coalesces into one flush; stop() uses the same cv to cut the
        // wait short.
        {
            std::unique_lock<std::mutex> lock(events_mutex_);
            events_cv_.wait_for(lock, tick, [this] {
                return stopping_.load(std::memory_order_relaxed);
            });
        }
        if (stopping_.load(std::memory_order_relaxed)) break;

        std::vector<std::pair<core::GraphEvent, uint64_t>> queued;
        {
            std::lock_guard<std::mutex> lock(events_mutex_);
            if (events_.empty()) continue;
            queued.swap(events_);
        }
        std::vector<core::GraphEvent> batch;
        batch.reserve(queued.size());
        uint64_t first_seq = queued.front().second;
        uint64_t last_seq = 0;
        bool sequenced = true;
        for (std::size_t i = 0; i < queued.size(); ++i) {
            batch.push_back(queued[i].first);
            const uint64_t seq = queued[i].second;
            // A batch is sequenced only if contiguous (one hook source).
            if (seq == 0 || seq != first_seq + i) sequenced = false;
            last_seq = std::max(last_seq, seq);
        }

        // Convert once: per-event deltas first (the live-graph view),
        // then one EventBatch with the raw events (the replay timeline).
        std::vector<Outbound> frames;
        for (const auto& [event, seq] : queued) {
            switch (event.type) {
            case core::EventType::EdgeAdded:
            case core::EventType::EdgeRemoved: {
                EdgeDelta delta{};
                delta.seq = seq;
                delta.stream_id = stream_id_;
                delta.kind = event.type == core::EventType::EdgeAdded
                                 ? EdgeDeltaKind::Add
                                 : EdgeDeltaKind::Remove;
                delta.source = event.source;
                delta.target = event.target;
                delta.weight = event.value;
                delta.edge_type = event.edge_type;
                frames.push_back({encode_edge_delta(delta), seq});
                break;
            }
            case core::EventType::NodeScoreUpdated: {
                // source = the node, value = its sheaf score. The event
                // carries no community, so the delta carries none: the
                // node keeps its label (review gap G4).
                NodeDelta delta{};
                delta.seq = seq;
                delta.stream_id = stream_id_;
                delta.id = event.source;
                delta.has_community = false;
                delta.sheaf_score = event.value;
                frames.push_back({encode_node_delta(delta), seq});
                break;
            }
            case core::EventType::CommunityChanged:
            case core::EventType::ConsistencyComputed:
            case core::EventType::PhysarumSolveCompleted:
                // Replay-only (§5.5), riding the batch below. In
                // particular ConsistencyComputed's `source` is the
                // flagged-node COUNT, not a node id: turning it into a
                // NodeDelta overwrote an unrelated node (review gap G4).
                // CommunityChanged has no recorder that fixes its value's
                // meaning; the next FullSnapshot carries labels.
                break;
            }
        }
        frames.push_back({encode_event_batch(batch, sequenced ? first_seq : 0, stream_id_),
                          sequenced ? last_seq : 0});
        std::size_t frame_bytes = 0;
        for (const auto& frame : frames) frame_bytes += frame.bytes.size();

        // Fan the same encoded bytes out to every client queue.
        std::vector<std::shared_ptr<Client>> targets;
        {
            std::lock_guard<std::mutex> lock(clients_mutex_);
            targets = clients_;
        }
        for (const auto& client : targets) {
            if (client->dead.load(std::memory_order_relaxed)) continue;
            // A pending resync covers these events: its snapshot is
            // captured after the flag clears, so its watermark is past them.
            if (client->resync_pending.load(std::memory_order_acquire)) continue;
            std::lock_guard<std::mutex> out_lock(client->out_mutex);
            if (client->queued_bytes + frame_bytes > queue_budget_bytes_) {
                // Slow subscriber (UX-04 step 3): drop the queued event
                // frames, keep replies and snapshots, and resync.
                auto& q = client->out_queue;
                std::size_t kept = 0;
                q.erase(std::remove_if(q.begin(), q.end(),
                                       [](const Outbound& o) { return o.max_seq != 0; }),
                        q.end());
                for (const auto& o : q) kept += o.bytes.size();
                client->queued_bytes = kept;
                client->resync_pending.store(true, std::memory_order_release);
                overflows_.fetch_add(1, std::memory_order_relaxed);
                continue;
            }
            for (const auto& frame : frames) {
                client->out_queue.push_back(frame);
            }
            client->queued_bytes += frame_bytes;
        }
    }
}

// ---- Per-client service loop --------------------------------------------------

void IpcServer::service_loop(const std::shared_ptr<Client>& client)
{
    while (!stopping_.load(std::memory_order_relaxed)) {
        // Inbound half: bounded poll (receive_frame wakes early when a
        // frame arrives; the timeout only caps a quiet peer), with the
        // client's partial buffer stitched across calls.
        const std::size_t buffered_before = client->recv_buffer.size();
        IncomingFrame frame{};
        const bool got = receive_frame(*client->conn, client->recv_buffer,
                                      tick_ms_, frame,
                                      max_payload_bytes_);
        if (stopping_.load(std::memory_order_relaxed)) break;

        if (got) {
            handle_inbound(client, frame);
        } else if (!client->conn->is_connected()) {
            break;  // peer closed (§6.4 step 4): drop quietly
        } else {
            // Quiet tick vs protocol violation: an oversized declaration
            // leaves the buffer untouched (left alone it would fire
            // on every future poll, so drop now), and a buffer that
            // shrank had a frame consumed that still yielded nothing —
            // a malformed payload (drop). A plain timeout leaves the
            // buffer exactly as it was: carry on.
            std::vector<std::byte> probe;
            const bool violation =
                extract_frame(client->recv_buffer, probe,
                               max_payload_bytes_) ==
                    FrameStatus::Oversized ||
                client->recv_buffer.size() < buffered_before;
            if (violation) break;
        }

        // Overflowed queue: clear the flag first, then capture, so every
        // event skipped while it was set is at or below the watermark.
        if (client->resync_pending.exchange(false, std::memory_order_acq_rel)) {
            if (!send_snapshot(*client)) break;
        }

        // Outbound half: FIFO drain (connect snapshot, replies, broadcasts,
        // in order). A failed send ends the client.
        if (!drain_outbound(*client)) break;
    }

    // The runner: on shutdown its queued commands are answered
    // "cancelled" and the running one is asked to stop; a client that only
    // disconnected does not cancel anything, and its command finishes.
    std::thread runner;
    {
        std::lock_guard<std::mutex> lock(client->cmd_mutex);
        if (stopping_.load(std::memory_order_relaxed)) {
            for (const auto& queued : client->cmd_pending) {
                enqueue_outbound(*client,
                                 encode_command_result(CommandResult{
                                     .id = queued.id,
                                     .ok = false,
                                     .message = "cancelled: server shutting down before it ran"}));
            }
            client->cmd_pending.clear();
            if (client->cmd_running) client->cmd_stop.request_stop();
        }
        runner.swap(client->runner);
    }
    if (runner.joinable()) runner.join();

    // Shutdown: one reply per request (spec ARC-04). Requests that arrived
    // but were never handled are answered "cancelled", and replies already
    // queued are flushed (best effort: the peer may already be gone).
    if (stopping_.load(std::memory_order_relaxed) && client->conn &&
        client->conn->is_connected()) {
        cancel_pending_requests(*client);
        (void)drain_outbound(*client);
    }

    // Single owner: this thread alone closes the connection (the
    // wrapper's destructor does it — Connection has no disconnect
    // face), then flags itself for the accept thread's reaper.
    client->conn.reset();
    client->dead.store(true);
}

void IpcServer::handle_inbound(const std::shared_ptr<Client>& owner, const IncomingFrame& frame)
{
    Client& client = *owner;
    switch (frame.type) {
    case MessageType::Heartbeat: {
        // §6.4 step 2: every Heartbeat answers with a fresh
        // FullSnapshot, captured here on the service thread (the delegate
        // runs a force layout — never under the event hook) and placed by
        // its watermark.
        if (!send_snapshot(client)) client.dead.store(true);
        break;
    }
    case MessageType::CommandRequest: {
        auto request = decode_command_request(frame.payload);
        if (!request) {
            // Undecodable command: still answer, so the viz is never
            // left waiting on an id that will never come.
            enqueue_outbound(client, encode_command_result(CommandResult{
                                         .id = 0, .ok = false, .message = request.error()}));
            break;
        }
        submit_command(owner, std::move(*request));
        break;
    }
    case MessageType::CancelRequest: {
        if (const auto cancel = decode_cancel_request(frame.payload)) {
            cancel_command(client, cancel->id);
        }
        break;
    }
    case MessageType::LayoutRequest:
    case MessageType::SubgraphRequest:
        // §6.3 request kinds the engine does not serve yet (no reply
        // type exists for them in 9c): ignored, the connection stays.
        break;
    default:
        // Engine->viz types have no meaning inbound; a stray one is
        // ignored rather than punished — a viz-side bug should not
        // cost the viz its session.
        break;
    }
}

bool IpcServer::drain_outbound(Client& client)
{
    std::deque<Outbound> out;
    {
        std::lock_guard<std::mutex> lock(client.out_mutex);
        out.swap(client.out_queue);
        client.queued_bytes = 0;
    }
    for (const auto& payload : out) {
        if (!send_frame(*client.conn, payload.bytes)) return false;
    }
    return true;
}

void IpcServer::enqueue_outbound(Client& client, std::vector<std::byte> payload,
                                 uint64_t max_seq)
{
    std::lock_guard<std::mutex> lock(client.out_mutex);
    client.queued_bytes += payload.size();
    client.out_queue.push_back(Outbound{std::move(payload), max_seq});
}

IpcServer::SnapshotCapture IpcServer::capture_snapshot() const
{
    try {
        if (delegates_.capture) return delegates_.capture();
        if (delegates_.snapshot) return SnapshotCapture{delegates_.snapshot(), 0};
        return SnapshotCapture{};
    } catch (const std::exception& e) {
        std::fprintf(stderr, "aprn: ipc: snapshot delegate failed: %s\n", e.what());
    } catch (...) {
        std::fprintf(stderr, "aprn: ipc: snapshot delegate failed: unknown error\n");
    }
    // No-crash fallback: an empty snapshot is decodable on the viz side
    // and visibly wrong, which is the honest outcome.
    return SnapshotCapture{};
}

bool IpcServer::send_snapshot(Client& client)
{
    SnapshotCapture cap = capture_snapshot();
    cap.snapshot.stream_id = stream_id_;
    std::vector<std::byte> bytes = encode_full_snapshot(cap.snapshot, cap.watermark);
    if (bytes.size() > max_payload_bytes_) {
        // G3: embeddings dominate the image; drop them before giving up.
        const std::size_t full_size = bytes.size();
        for (auto& node : cap.snapshot.nodes) node.embedding.clear();
        cap.snapshot.embed_dim = 0;
        bytes = encode_full_snapshot(cap.snapshot, cap.watermark);
        if (bytes.size() > max_payload_bytes_) {
            std::fprintf(stderr,
                         "aprn: ipc: snapshot of %zu bytes (%zu without embeddings) "
                         "exceeds the %zu-byte frame cap; client dropped — raise "
                         "[ipc] buffer_size_kb on both sides\n",
                         full_size, bytes.size(), max_payload_bytes_);
            return false;
        }
        std::fprintf(stderr,
                     "aprn: ipc: snapshot of %zu bytes exceeds the %zu-byte frame "
                     "cap; sent without node embeddings (%zu bytes)\n",
                     full_size, max_payload_bytes_, bytes.size());
    }

    std::lock_guard<std::mutex> lock(client.out_mutex);
    auto& q = client.out_queue;
    client.queued_bytes += bytes.size();
    if (cap.watermark == 0) {
        q.push_back(Outbound{std::move(bytes), 0});
        return true;
    }
    // Ahead of the first frame carrying events past the watermark; queued
    // event frames the snapshot fully covers are dropped (replies stay).
    auto at = std::find_if(q.begin(), q.end(), [&cap](const Outbound& o) {
        return o.max_seq > cap.watermark;
    });
    at = q.insert(at, Outbound{std::move(bytes), 0});
    q.erase(std::remove_if(q.begin(), at,
                           [&cap](const Outbound& o) {
                               return o.max_seq != 0 && o.max_seq <= cap.watermark;
                           }),
            at);
    std::size_t total = 0;
    for (const auto& o : q) total += o.bytes.size();
    client.queued_bytes = total;
    return true;
}

CommandResult IpcServer::execute_command(const CommandRequest& request, std::stop_token stop)
{
    CommandResult result{.id = request.id, .ok = false, .message = {}};
    if (!delegates_.command && !delegates_.command_stoppable) {
        result.message = "no command delegate wired";
        return result;
    }
    // Serialized against every other IPC-side execution — see the header
    // banner for what this does NOT cover.
    std::lock_guard<std::mutex> lock(command_mutex_);
    try {
        std::tie(result.ok, result.message) =
            delegates_.command_stoppable
                ? delegates_.command_stoppable(request.id, request.cql, std::move(stop))
                : delegates_.command(request.id, request.cql);
    } catch (const std::exception& e) {
        result.ok = false;
        result.message = "command failed: ";
        result.message += e.what();
    } catch (...) {
        result.ok = false;
        result.message = "command failed: unknown error";
    }
    return result;
}

void IpcServer::submit_command(const std::shared_ptr<Client>& client, CommandRequest request)
{
    std::thread finished;
    {
        std::lock_guard<std::mutex> lock(client->cmd_mutex);
        client->cmd_pending.push_back(std::move(request));
        if (client->runner_busy) return;  // the running runner will take it
        client->runner_busy = true;
        finished.swap(client->runner);    // an idle runner has returned
        client->runner = std::thread([this, client] { run_commands(client); });
    }
    if (finished.joinable()) finished.join();
}

void IpcServer::run_commands(const std::shared_ptr<Client>& client)
{
    while (true) {
        CommandRequest request;
        std::stop_token token;
        {
            std::lock_guard<std::mutex> lock(client->cmd_mutex);
            if (client->cmd_pending.empty()) {
                client->runner_busy = false;
                return;
            }
            request = std::move(client->cmd_pending.front());
            client->cmd_pending.pop_front();
            client->cmd_running = request.id;
            client->cmd_stop = std::stop_source{};
            token = client->cmd_stop.get_token();
        }
        // ARC-02: a viewer's command is interactive work.
        const CommandResult result = [&] {
            const core::ForegroundScope interactive;
            return execute_command(request, std::move(token));
        }();
        {
            std::lock_guard<std::mutex> lock(client->cmd_mutex);
            client->cmd_running.reset();
        }
        enqueue_outbound(*client, encode_command_result(result));
    }
}

void IpcServer::cancel_command(Client& client, uint32_t id)
{
    std::lock_guard<std::mutex> lock(client.cmd_mutex);
    if (client.cmd_running && *client.cmd_running == id) {
        client.cmd_stop.request_stop();
        return;
    }
    auto& q = client.cmd_pending;
    for (auto it = q.begin(); it != q.end(); ++it) {
        if (it->id == id) {
            q.erase(it);
            enqueue_outbound(client, encode_command_result(CommandResult{
                                         .id = id,
                                         .ok = false,
                                         .message = "cancelled: stopped before it ran"}));
            return;
        }
    }
}

void IpcServer::cancel_pending_requests(Client& client)
{
    // Whole frames already buffered or waiting on the socket (timeout 0:
    // a peer still mid-send is not waited for).
    IncomingFrame frame{};
    while (receive_frame(*client.conn, client.recv_buffer, 0, frame,
                         max_payload_bytes_)) {
        if (frame.type != MessageType::CommandRequest) continue;
        const auto request = decode_command_request(frame.payload);
        if (!request) continue;  // not a request (or undecodable): nothing owed
        CommandResult result{};
        result.id = request->id;
        result.ok = false;
        result.message = "cancelled: server shutting down before it ran";
        enqueue_outbound(client, encode_command_result(result));
    }
}

} // namespace apeiron::ipc
