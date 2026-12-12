// src/ipc/IpcClient.cpp
// ============================================================================
// Apeiron — viz-side IPC client, non-inline half (Tier-3, viz spec §6.4)
// ============================================================================
//
// Everything that touches a real socket: connect/reconnect, the bounded
// per-frame drain, and the viz -> engine sends. The pure apply helpers
// live inline in the header. No GUI includes — this TU belongs to
// apeiron_ipc, which builds in GUI-less trees.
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
void dispatch_frame(const IncomingFrame& frame, core::GraphSnapshot& snap,
                    core::EventLog& replay, const CommandResultSink& sink)
{
    switch (frame.type) {
    case MessageType::FullSnapshot: {
        const auto full = decode_full_snapshot(frame.payload);
        if (full) apply_snapshot(snap, *full);
        break;
    }
    case MessageType::EdgeDelta: {
        const auto delta = decode_edge_delta(frame.payload);
        if (delta) apply_edge_delta(snap, *delta);
        break;
    }
    case MessageType::NodeDelta: {
        const auto delta = decode_node_delta(frame.payload);
        if (delta) apply_node_delta(snap, *delta);
        break;
    }
    case MessageType::LayoutUpdate: {
        const auto update = decode_layout_update(frame.payload);
        if (update) apply_layout_update(snap, *update);
        break;
    }
    case MessageType::EventBatch: {
        const auto events = decode_event_batch(frame.payload);
        if (events) append_event_batch(replay, *events);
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
    try {
        connection_ = std::make_unique<UnixSocketClient>(path_);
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
}

bool IpcClient::is_connected() const
{
    return connection_ && connection_->is_connected();
}

void IpcClient::poll(uint32_t budget_ms, core::GraphSnapshot& snap,
                      core::EventLog& replay, CommandResultSink result_sink)
{
    if (!connection_ || !connection_->is_connected()) {
        buffered_.clear();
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

        dispatch_frame(frame, snap, replay, result_sink);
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

} // namespace apeiron::ipc
