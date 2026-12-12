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

#include "apeiron/ipc/IpcServer.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <exception>
#include <utility>

namespace apeiron::ipc {

namespace {

/// Accept-poll cadence; also the reaping cadence for dead clients.
constexpr uint32_t kAcceptPollMs = 50;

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

void IpcServer::enqueue(const core::GraphEvent& event)
{
    // Hook contract: mutex + push + notify only, never an EventLog call.
    // A recorder that raced past the host's hook-clearing gets its event
    // dropped rather than queued into a stopped server.
    if (stopping_.load(std::memory_order_relaxed)) return;
    {
        std::lock_guard<std::mutex> lock(events_mutex_);
        events_.push_back(event);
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

        // Build the connect snapshot BEFORE the client becomes visible to
        // the broadcast thread, and place it as the queue's first
        // entry: per-client FIFO then guarantees §6.4's
        // snapshot-before-deltas ordering with no cross-thread handshake.
        auto client = std::make_shared<Client>(std::move(accepted));
        enqueue_outbound(*client, snapshot_payload());
        {
            std::lock_guard<std::mutex> lock(clients_mutex_);
            client->service =
                std::thread([this, client] { service_loop(client); });
            clients_.push_back(client);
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

        std::vector<core::GraphEvent> batch;
        {
            std::lock_guard<std::mutex> lock(events_mutex_);
            if (events_.empty()) continue;
            batch.swap(events_);
        }

        // Convert once: per-event deltas first (the live-graph view),
        // then one EventBatch with the raw events (the replay timeline).
        std::vector<std::vector<std::byte>> frames;
        for (const core::GraphEvent& event : batch) {
            switch (event.type) {
            case core::EventType::EdgeAdded:
            case core::EventType::EdgeRemoved: {
                EdgeDelta delta{};
                delta.kind = event.type == core::EventType::EdgeAdded
                                 ? EdgeDeltaKind::Add
                                 : EdgeDeltaKind::Remove;
                delta.source = event.source;
                delta.target = event.target;
                delta.weight = event.value;
                delta.edge_type = event.edge_type;
                frames.push_back(encode_edge_delta(delta));
                break;
            }
            case core::EventType::NodeScoreUpdated:
            case core::EventType::ConsistencyComputed:
            case core::EventType::CommunityChanged: {
                // The event carries no community label, so the delta
                // reports the score only; the next FullSnapshot carries
                // the label.
                NodeDelta delta{};
                delta.id = event.source;
                delta.community = 0;
                delta.sheaf_score = event.value;
                frames.push_back(encode_node_delta(delta));
                break;
            }
            case core::EventType::PhysarumSolveCompleted:
                // Replay-only (§5.5): rides the batch below.
                break;
            }
        }
        frames.push_back(encode_event_batch(batch));

        // Fan the same encoded bytes out to every client queue.
        std::vector<std::shared_ptr<Client>> targets;
        {
            std::lock_guard<std::mutex> lock(clients_mutex_);
            targets = clients_;
        }
        for (const auto& client : targets) {
            if (client->dead.load(std::memory_order_relaxed)) continue;
            std::lock_guard<std::mutex> out_lock(client->out_mutex);
            for (const auto& frame : frames) {
                client->out_queue.push_back(frame);
            }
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
            handle_inbound(*client, frame);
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

        // Outbound half: FIFO drain (connect snapshot, replies, broadcasts,
        // in order). A failed send ends the client.
        if (!drain_outbound(*client)) break;
    }

    // Single owner: this thread alone closes the connection (the
    // wrapper's destructor does it — Connection has no disconnect
    // face), then flags itself for the accept thread's reaper.
    client->conn.reset();
    client->dead.store(true);
}

void IpcServer::handle_inbound(Client& client, const IncomingFrame& frame)
{
    switch (frame.type) {
    case MessageType::Heartbeat: {
        // §6.4 step 2: every Heartbeat answers with a fresh
        // FullSnapshot, built here on the service thread (the delegate
        // runs a force layout — never under the event hook).
        enqueue_outbound(client, snapshot_payload());
        break;
    }
    case MessageType::CommandRequest: {
        const auto request = decode_command_request(frame.payload);
        CommandResult result{};
        if (!request) {
            // Undecodable command: still answer, so the viz is never
            // left waiting on an id that will never come.
            result.ok = false;
            result.message = request.error();
        } else {
            result.id = request->id;
            if (delegates_.command) {
                // Serialized against every other IPC-side execution —
                // see the header banner for what this does NOT cover.
                std::lock_guard<std::mutex> lock(command_mutex_);
                try {
                    std::tie(result.ok, result.message) =
                        delegates_.command(request->id, request->cql);
                } catch (const std::exception& e) {
                    result.ok = false;
                    result.message = "command failed: ";
                    result.message += e.what();
                } catch (...) {
                    result.ok = false;
                    result.message = "command failed: unknown error";
                }
            } else {
                result.ok = false;
                result.message = "no command delegate wired";
            }
        }
        enqueue_outbound(client, encode_command_result(result));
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
    std::deque<std::vector<std::byte>> out;
    {
        std::lock_guard<std::mutex> lock(client.out_mutex);
        out.swap(client.out_queue);
    }
    for (const auto& payload : out) {
        if (!send_frame(*client.conn, payload)) return false;
    }
    return true;
}

void IpcServer::enqueue_outbound(Client& client,
                                std::vector<std::byte> payload)
{
    std::lock_guard<std::mutex> lock(client.out_mutex);
    client.out_queue.push_back(std::move(payload));
}

std::vector<std::byte> IpcServer::snapshot_payload() const
{
    try {
        return encode_full_snapshot(delegates_.snapshot
                                       ? delegates_.snapshot()
                                       : core::GraphSnapshot{});
    } catch (const std::exception& e) {
        std::fprintf(stderr,
                     "aprn: ipc: snapshot delegate failed: %s\n",
                     e.what());
    } catch (...) {
        std::fprintf(stderr,
                     "aprn: ipc: snapshot delegate failed: unknown "
                     "error\n");
    }
    // No-crash fallback: an empty snapshot is decodable on the viz side
    // and visibly wrong, which is the honest outcome.
    return encode_full_snapshot(core::GraphSnapshot{});
}

} // namespace apeiron::ipc
