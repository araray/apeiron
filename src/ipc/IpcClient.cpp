// src/ipc/IpcClient.cpp
// ============================================================================
// Apeiron — viz-side IPC client, non-inline half (Tier-3, viz spec §6.4)
// ============================================================================
//
// Everything that touches a real transport: connect/reconnect (the
// platform factory in Connection.hpp picks the pair), the bounded
// per-frame drain, the viz -> engine sends, and the wave-11
// auto-reconnect pacer (§6.4 step 4: a down link is retried on the
// fixed kAutoReconnectIntervalMs cadence inside poll(), so the render
// loop never needs a restart). The pure apply helpers live inline in
// the header. No GUI includes — this TU belongs to apeiron_ipc, which
// builds in GUI-less trees.
//
// ============================================================================

#include "apeiron/ipc/IpcClient.hpp"

#include <chrono>
#include <exception>
#include <utility>

namespace apeiron::ipc {

namespace {

/// True when the partial buffer's length prefix already declares more
/// than the ceiling — a stream the framer refuses to consume (§6.2
/// Oversized leaves the buffer untouched), so it would poison every
/// later poll; the caller drops the connection instead.
[[nodiscard]] bool oversized_pending(const std::vector<std::byte>& buffered)
{
    if (buffered.size() < 4) return false;
    const auto b0 = static_cast<uint32_t>(buffered[0]);
    const auto b1 = static_cast<uint32_t>(buffered[1]);
    const auto b2 = static_cast<uint32_t>(buffered[2]);
    const auto b3 = static_cast<uint32_t>(buffered[3]);
    return static_cast<std::size_t>(b0 | (b1 << 8) | (b2 << 16) |
                                   (b3 << 24)) > kMaxIpcPayloadBytes;
}

/// Routes one whole frame to its apply helper. Decode failures skip the
/// frame — a corrupt payload never takes down the render loop, and its
/// bytes were already consumed by the framer, so the stream
/// resynchronizes on the next frame boundary.
///
/// Watermark (spec ARC-04 / T18): a FullSnapshot reflects every event up
/// to its watermark; deltas and replay events at or below it are already
/// in the snapshot (or in its event-log image) and are dropped, so a
/// heartbeat answer racing a broadcast never applies an event twice.
void dispatch_frame(const IncomingFrame& frame, core::GraphSnapshot& snap,
                    core::EventLog& replay, const CommandResultSink& sink,
                    uint64_t& watermark)
{
    const auto stale = [&watermark](uint64_t seq) {
        return seq != 0 && seq <= watermark;
    };
    switch (frame.type) {
    case MessageType::FullSnapshot: {
        const auto decoded = decode_snapshot_frame(frame.payload);
        if (decoded) {
            const core::GraphSnapshot* full = &decoded->snapshot;
            watermark = decoded->watermark;
            apply_snapshot(snap, *full);
            // Wave 13 (viz spec §5.5/§6.4): the snapshot carries the
            // engine's event history image, so a viz attaching after
            // the event burst replays from the first frame. The engine
            // log is authoritative and append-only, so replacing on
            // every snapshot (heartbeat answers included) is idempotent;
            // read_from only replaces on a complete image, and an empty
            // image is ground truth for "the engine holds no events".
            if (!full->event_log_image.empty()) {
                replay.read_from(full->event_log_image);
            } else {
                replay.clear();
            }
        }
        break;
    }
    case MessageType::EdgeDelta: {
        const auto delta = decode_edge_delta(frame.payload);
        if (delta && !stale(delta->seq)) apply_edge_delta(snap, *delta);
        break;
    }
    case MessageType::NodeDelta: {
        const auto delta = decode_node_delta(frame.payload);
        if (delta && !stale(delta->seq)) apply_node_delta(snap, *delta);
        break;
    }
    case MessageType::LayoutUpdate: {
        const auto update = decode_layout_update(frame.payload);
        if (update) apply_layout_update(snap, *update);
        break;
    }
    case MessageType::EventBatch: {
        const auto batch = decode_event_batch_frame(frame.payload);
        if (batch) {
            if (batch->first_seq == 0) {
                append_event_batch(replay, batch->events);
            } else {
                // Contiguous batch: skip the prefix the snapshot holds.
                std::vector<core::GraphEvent> fresh;
                for (std::size_t i = 0; i < batch->events.size(); ++i) {
                    if (!stale(batch->first_seq + i)) fresh.push_back(batch->events[i]);
                }
                append_event_batch(replay, fresh);
            }
        }
        break;
    }
    case MessageType::CommandResult: {
        const auto result = decode_command_result(frame.payload);
        if (result && sink) sink(*result);
        break;
    }
    case MessageType::Heartbeat:
        break;  // engine keep-alive: nothing to apply
    default:
        // A viz -> engine type echoed back, or an unknown type: ignore.
        break;
    }
}

} // namespace

IpcClient::IpcClient(std::string socket_path) : path_(std::move(socket_path))
{
}

bool IpcClient::connect()
{
    if (connection_ && connection_->is_connected()) return true;
    connection_.reset();
    buffered_.clear();
    watermark_ = 0;  // a new connection starts from its own snapshot
    try {
        connection_ = make_client_connection(path_);
    } catch (const std::exception&) {
        // No engine there (yet): a note for the caller, never a crash.
        return false;
    }
    return connection_->is_connected();
}

void IpcClient::disconnect()
{
    connection_.reset();
    buffered_.clear();
    watermark_ = 0;
}

bool IpcClient::is_connected() const
{
    return connection_ && connection_->is_connected();
}

void IpcClient::set_auto_reconnect(bool enabled)
{
    auto_reconnect_ = enabled;
}

void IpcClient::poll(uint32_t budget_ms, core::GraphSnapshot& snap,
                      core::EventLog& replay, CommandResultSink result_sink)
{
    if (!connection_ || !connection_->is_connected()) {
        buffered_.clear();
        watermark_ = 0;
        // §6.4 step 4, viz side: the down path is also the recovery
        // path — one factory-built connect() + heartbeat probe per
        // interval (reconnect_if_due), so the loop calling this every
        // render frame rides through an engine restart untouched.
        if (auto_reconnect_) reconnect_if_due();
        return;
    }

    const auto deadline = std::chrono::steady_clock::now() +
                         std::chrono::milliseconds(budget_ms);
    for (;;) {
        const auto now = std::chrono::steady_clock::now();

        // Idle-peer pacing: probe without blocking while no bytes are
        // pending, so a quiet engine costs the render loop ~nothing;
        // spend real budget only stitching a split frame or awaiting
        // in-flight bytes right after activity.
        const bool exhausted = now >= deadline;
        const uint32_t wait =
            exhausted ? 0u
                       : (buffered_.empty()
                              ? 0u
                              : static_cast<uint32_t>(
                                    std::chrono::duration_cast<
                                        std::chrono::milliseconds>(
                                        deadline - now)
                                        .count()));

        IncomingFrame frame{};
        if (!receive_frame(*connection_, buffered_, wait, frame,
                           kMaxIpcPayloadBytes)) {
            // Timeout with a live, sane peer: keep the partials for the
            // next frame's drain. Anything else the framer refuses —
            // an oversized declaration it will never consume — drops
            // the connection (a dead peer already dropped its own fd
            // inside the transport).
            if (connection_->is_connected() &&
                oversized_pending(buffered_)) {
                disconnect();
            }
            return;
        }

        dispatch_frame(frame, snap, replay, result_sink, watermark_);
        if (std::chrono::steady_clock::now() >= deadline) {
            return;  // budget spent: the rest drains next render frame
        }
    }
}

bool IpcClient::send_command(uint32_t id, const std::string& cql)
{
    if (!is_connected()) return false;
    return send_frame(*connection_,
                      encode_command_request(CommandRequest{id, cql}));
}

bool IpcClient::send_heartbeat()
{
    if (!is_connected()) return false;
    return send_frame(*connection_, encode_heartbeat(Heartbeat{}));
}

const std::string& IpcClient::socket_path() const noexcept
{
    return path_;
}

void IpcClient::reconnect_if_due()
{
    const auto now = std::chrono::steady_clock::now();
    if (now < next_reconnect_at_) return;  // not due until the interval
    next_reconnect_at_ =
        now + std::chrono::milliseconds(kAutoReconnectIntervalMs);

    // connect() rebuilds the transport (clearing the partial buffer)
    // and the heartbeat asks the engine for ground truth; its
    // FullSnapshot answer is drained and applied by a later poll, on
    // the normal path. A failed attempt costs the transport's brief
    // internal retry (documented on kAutoReconnectIntervalMs) and
    // then waits out the interval.
    if (connect() && send_heartbeat()) {
        return;  // live again; the snapshot lands through the next drain
    }
}

} // namespace apeiron::ipc
