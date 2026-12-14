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
#include <cstring>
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
/// Two events are the same repeat when every recorded field matches.
[[nodiscard]] bool same_event(const core::GraphEvent& a, const core::GraphEvent& b)
{
    return a.type == b.type && a.timestamp == b.timestamp && a.source == b.source &&
           a.target == b.target && a.edge_type == b.edge_type &&
           std::memcmp(&a.value, &b.value, sizeof(float)) == 0;
}

/// Spec v1.1 UX-04: every engine -> viz item goes through the sequencer.
/// timeline_base is the sequence of replay.events()[0] (0 = unknown), so a
/// repeat can be compared with the event already on the timeline.
void dispatch_frame(const IncomingFrame& frame, core::GraphSnapshot& snap,
                    core::EventLog& replay, const CommandResultSink& sink,
                    LiveSequencer& seq, uint64_t& timeline_base)
{
    switch (frame.type) {
    case MessageType::FullSnapshot: {
        const auto decoded = decode_snapshot_frame(frame.payload);
        if (decoded) {
            const core::GraphSnapshot& full = decoded->snapshot;
            // Materialized state through the watermark (step 1). The tail
            // only indexes the timeline; it is never applied again.
            apply_snapshot(snap, full);
            seq.install(full, decoded->watermark);
            if (!full.event_log_image.empty()) {
                replay.read_from(full.event_log_image);
            } else {
                replay.clear();
            }
            timeline_base = full.history_known
                                ? (full.history_first_seq != 0 ? full.history_first_seq
                                                               : full.history_last_seq + 1)
                                : 0;
        }
        break;
    }
    case MessageType::EdgeDelta: {
        const auto delta = decode_edge_delta(frame.payload);
        if (delta && seq.delta(delta->stream_id, delta->seq) == SeqVerdict::Apply) {
            apply_edge_delta(snap, *delta);
        }
        break;
    }
    case MessageType::NodeDelta: {
        const auto delta = decode_node_delta(frame.payload);
        if (delta && seq.delta(delta->stream_id, delta->seq) == SeqVerdict::Apply) {
            apply_node_delta(snap, *delta);
        }
        break;
    }
    case MessageType::LayoutUpdate: {
        const auto update = decode_layout_update(frame.payload);
        if (update) apply_layout_update(snap, *update);
        break;
    }
    case MessageType::EventBatch: {
        const auto batch = decode_event_batch_frame(frame.payload);
        if (!batch) break;
        const auto verdict =
            seq.batch(batch->stream_id, batch->first_seq, batch->events.size());
        if (verdict.verdict == SeqVerdict::Gap || verdict.verdict == SeqVerdict::Hold) {
            break;
        }
        // Repeats must match what the timeline already holds (step 2).
        const auto known = replay.events();
        for (std::size_t i = 0; i < verdict.skip && timeline_base != 0; ++i) {
            const uint64_t s = batch->first_seq + i;
            if (s < timeline_base) continue;
            const auto at = static_cast<std::size_t>(s - timeline_base);
            if (at < known.size() && !same_event(known[at], batch->events[i])) {
                (void)seq.conflict();
                return;
            }
        }
        if (verdict.verdict == SeqVerdict::Apply) {
            append_event_batch(replay, std::vector<core::GraphEvent>(
                                           batch->events.begin() +
                                               static_cast<std::ptrdiff_t>(verdict.skip),
                                           batch->events.end()));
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
    // The sequencer keeps its stream: a reconnect to the same engine is
    // installed from its fresh frame; a restarted engine is a new stream.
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
    paused_.clear();  // a pinned view's buffer is not carried across links
    sequencer_.disconnected();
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
        sequencer_.disconnected();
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

        if (sequencer_.pinned() && frame.type != MessageType::CommandResult &&
            frame.type != MessageType::Heartbeat) {
            // Paused: hold the frame unapplied. Over budget the buffer is
            // dropped and the sequencer resyncs (asked for just below).
            if (sequencer_.note_buffered()) {
                paused_.push_back(std::move(frame));
            } else {
                paused_.clear();
            }
        } else {
            dispatch_frame(frame, snap, replay, result_sink, sequencer_, timeline_base_);
        }
        // A hole, a conflicting repeat or a new stream: ask for a frame
        // once, and apply nothing incremental until it arrives.
        if (sequencer_.take_resync_request()) (void)send_heartbeat();
        if (std::chrono::steady_clock::now() >= deadline) {
            return;  // budget spent: the rest drains next render frame
        }
    }
}

bool IpcClient::pause(std::size_t budget)
{
    if (!is_connected()) return false;
    paused_.clear();
    return sequencer_.pause(budget);
}

bool IpcClient::resume(core::GraphSnapshot& snap, core::EventLog& replay,
                       CommandResultSink result_sink)
{
    if (!sequencer_.resume()) return false;
    std::vector<IncomingFrame> held;
    held.swap(paused_);
    for (const auto& frame : held) {
        dispatch_frame(frame, snap, replay, result_sink, sequencer_, timeline_base_);
    }
    if (sequencer_.take_resync_request()) (void)send_heartbeat();
    return true;
}

bool IpcClient::send_command(uint32_t id, const std::string& cql)
{
    if (!is_connected()) return false;
    return send_frame(*connection_,
                      encode_command_request(CommandRequest{id, cql}));
}

bool IpcClient::send_cancel(uint32_t id)
{
    if (!is_connected()) return false;
    return send_frame(*connection_, encode_cancel_request(CancelRequest{id}));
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
