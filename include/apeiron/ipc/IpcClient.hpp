// include/apeiron/ipc/IpcClient.hpp
// ============================================================================
// Apeiron — viz-side IPC client (Tier-3, viz spec §6.4, phase 9c)
// ============================================================================
//
// The visualizer's half of the engine<->viz link, in two GUI-free pieces:
//
//   1. PURE apply helpers — free functions that merge one decoded IPC
//      message into an in-memory core::GraphSnapshot / core::EventLog.
//      They are inline in this header on purpose (the SnapshotQuery
//      precedent) so the always-built test suite exercises them in
//      GUI-less trees, with no display and no engine.
//
//   2. IpcClient — a non-blocking poller over the platform transport
//      (Unix-domain sockets on POSIX, named pipes on Windows — the
//      Connection.hpp factories pick the pair): connect() once at
//      startup, then poll(budget) once per render frame drains whole
//      frames that arrived and dispatches each through the matching
//      apply helper; send_command()/send_heartbeat() cover the
//      viz -> engine direction.
//
//      §6.4 step 4, viz side (wave-11): auto-reconnect. While the link
//      is down, poll() itself re-attempts connect() +
//      send_heartbeat() on the fixed kAutoReconnectIntervalMs cadence
//      below — enabled by default, overridable per instance — so an
//      engine that restarts (or appears late) is picked up through the
//      plain per-frame poll() and its fresh FullSnapshot lands through
//      the normal apply path. The render loop never needs a restart.
//
// §6.4 success criterion, model side: an EdgeDelta the engine
// broadcasts is applied to the snapshot inside ONE poll call, and the
// same render frame's canvas reads the updated vectors — so a
// CH-added edge appears within one frame of its broadcast.
//
// ID convention (the corrupt-id rule the renderer and the layout
// seeding already follow): node ids in these helpers are INDICES into
// snap.nodes — the writer-built convention where Node.id == index. An
// id >= nodes.size() is ignored honestly (skipped, never fatal, never
// inventing a node), because an edge or position for a node that does
// not exist could not keep the snapshot's own bookkeeping consistent.
//
// ============================================================================

#pragma once

#include "apeiron/core/EventLog.hpp"
#include "apeiron/core/GraphSnapshot.hpp"
#include "apeiron/ipc/Connection.hpp"
#include "apeiron/ipc/LiveSequencer.hpp"
#include "apeiron/ipc/Protocol.hpp"

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace apeiron::ipc {

// ---- Pure apply helpers (§6.4 step 3) --------------------------------------

/// Wholesale replace: the engine's FullSnapshot is ground truth, nothing
/// is merged. The old snapshot (including its optional persistence /
/// mapper sections) is gone after this call.
inline void apply_snapshot(core::GraphSnapshot& snap,
                          const core::GraphSnapshot& full)
{
    snap = full;
}

/// Upsert one edge, keyed on the oriented (source, target) pair — the same
/// orientation the engine stores its edge rows in, so Add(a,b) and
/// Add(b,a) address two distinct rows exactly like the snapshot's edge
/// list does. `kind` is advisory; absence decides: an Add whose pair is
/// absent inserts (bumping BOTH endpoint degrees), an Add whose pair is
/// already present rewrites the row instead of double-inserting; a
/// Remove erases only when present; an Update rewrites the fields of
/// the row it finds and never inserts. Degree bookkeeping follows the
/// structural change only: erase decrements both endpoints, clamped at
/// 0 (a counter never wraps past zero). A delta whose source or target
/// is not a live node index is ignored whole — see the header's ID
/// convention note.
inline void apply_edge_delta(core::GraphSnapshot& snap, const EdgeDelta& d)
{
    if (d.source >= snap.nodes.size() || d.target >= snap.nodes.size()) {
        return;  // corrupt endpoints: skip rather than crash
    }

    const auto same_pair = [&d](const core::GraphSnapshot::Edge& e) {
        return e.source == d.source && e.target == d.target;
    };
    const auto found =
        std::find_if(snap.edges.begin(), snap.edges.end(), same_pair);

    // Structural degree bump: up on insert, down on erase, clamped at 0.
    const auto bump = [&snap](uint32_t id, bool up) {
        uint32_t& degree = snap.nodes[id].degree;
        if (up) {
            degree += 1u;
        } else if (degree > 0u) {
            degree -= 1u;
        }
    };

    const auto rewrite = [&d](core::GraphSnapshot::Edge& e) {
        e.weight = d.weight;
        e.conductivity = d.conductivity;
        e.length = d.length;
        e.type = d.edge_type;
    };

    switch (d.kind) {
    case EdgeDeltaKind::Add:
        if (found == snap.edges.end()) {
            snap.edges.push_back(core::GraphSnapshot::Edge{
                d.source, d.target, d.weight, d.conductivity, d.length,
                d.edge_type});
            bump(d.source, true);
            bump(d.target, true);
        } else {
            rewrite(*found);  // duplicate broadcast: update, not re-insert
        }
        break;
    case EdgeDeltaKind::Remove:
        if (found != snap.edges.end()) {
            snap.edges.erase(found);
            bump(d.source, false);
            bump(d.target, false);
        }
        break;
    case EdgeDeltaKind::Update:
        if (found != snap.edges.end()) {
            rewrite(*found);
        }
        break;
    }
}

/// Upsert the fields a NodeDelta carries (community and/or sheaf score);
/// an absent field leaves the node's value alone (review gap G4). An
/// out-of-range id is ignored (the header's ID convention): the engine
/// may legitimately race a NodeDelta ahead of the snapshot that carries
/// the node.
inline void apply_node_delta(core::GraphSnapshot& snap, const NodeDelta& d)
{
    if (d.id >= snap.nodes.size()) return;
    if (d.has_community) snap.nodes[d.id].community = d.community;
    if (d.has_sheaf_score) snap.nodes[d.id].sheaf_score = d.sheaf_score;
}

/// Position upsert by id (in-range only): each entry rewrites one
/// node's pos_x/pos_y; out-of-range entries are skipped and the rest
/// of the update still applies.
inline void apply_layout_update(core::GraphSnapshot& snap,
                               const LayoutUpdate& u)
{
    for (const LayoutUpdate::NodePos& pos : u.positions) {
        if (pos.id >= snap.nodes.size()) continue;
        snap.nodes[pos.id].pos_x = pos.x;
        snap.nodes[pos.id].pos_y = pos.y;
    }
}

/// Appends a decoded EventBatch into the viz-side replay log (the phase-10
/// seam: drained events accumulate here for the time-lapse replay).
/// record(const GraphEvent&) keeps each event's WIRE timestamp — replay
/// wants the engine's timeline (µs since the engine's context opened),
/// not the moment the viz happened to drain it.
inline void append_event_batch(core::EventLog& replay,
                              const std::vector<core::GraphEvent>& events)
{
    for (const core::GraphEvent& event : events) {
        replay.record(event);
    }
}

// ---- IpcClient (§6.4 steps 2–4) --------------------------------------------

/// Per-frame payload ceiling (§6.5 buffer_size_kb default, 1024 KiB): a
/// frame declaring more than this is a protocol violation and the
/// connection is dropped rather than buffered blind.
inline constexpr std::size_t kMaxIpcPayloadBytes = 1024u * 1024u;

/// §6.4 step 4, viz-side auto-reconnect cadence: the fixed minimum
/// spacing between poll()-driven connect() + send_heartbeat()
/// attempts while the link is down. §6.5 defines no config key for it,
/// so it is a constant — 2 s bounds a down viz to one attempt per
/// interval, while a returning engine is noticed within one interval of
/// re-listening. A failed attempt additionally blocks for the
/// transport's own brief internal retry (well under a second, both
/// UnixConnection.cpp and WinConnection.cpp) once per interval; that
/// cost only exists while the engine is absent.
inline constexpr uint32_t kAutoReconnectIntervalMs = 2000;

/// Where engine CommandResults land; the viz wires this to the command
/// bar's output area.
using CommandResultSink = std::function<void(const CommandResult&)>;

/// Non-blocking poller over the platform transport (the Connection.hpp
/// factories hand it the Unix-domain pair on POSIX, the named-pipe pair
/// under _WIN32). One instance serves one engine connection; it is
/// created, polled and closed by exactly one owner (the viz main
/// loop), mirroring the Connection threading contract.
class IpcClient {
public:
    explicit IpcClient(std::string socket_path);

    /// Connects to the engine's listener (the transport retries briefly
    /// against a listener that is still binding). Returns false —
    /// never throws — when the engine is not reachable, so the caller
    /// keeps running on its file snapshot instead of dying.
    [[nodiscard]] bool connect();

    /// Closes the transport and forgets partial frames; a later
    /// connect() reconnects fresh (§6.4 step 4: the engine keeps
    /// running either way, and so does the viz).
    void disconnect();

    [[nodiscard]] bool is_connected() const;

    /// §6.4 step 4, viz side (wave-11): while the link is down,
    /// poll() re-attempts connect() + send_heartbeat() on the fixed
    /// kAutoReconnectIntervalMs cadence — on by default, so a
    /// restarted or late-appearing engine is picked up with no app
    /// restart and no manual connect(). Pass false to restore the 9c
    /// behavior where the caller owns every reconnect.
    void set_auto_reconnect(bool enabled);

    /// Drains whole frames that arrived, within budget_ms overall, and
    /// applies each through the matching apply helper above
    /// (FullSnapshot/EdgeDelta/NodeDelta/LayoutUpdate/EventBatch;
    /// CommandResult goes to the sink, a Heartbeat is acknowledged by
    /// nothing). A quiet engine costs the frame ~nothing: the socket
    /// is probed without blocking while no bytes are pending, and the
    /// budget is only spent stitching split frames and dispatching a
    /// backlog — so the render loop never blocks the whole budget on an
    /// idle peer. A dead peer or a poisoned (oversized) stream drops
    /// the connection and is_connected() turns false; from there, with
    /// auto-reconnect on, poll() itself brings the link back on the
    /// fixed interval below. Decode failures skip the frame; its bytes
    /// are already consumed, so the stream resynchronizes.
    void poll(uint32_t budget_ms, core::GraphSnapshot& snap,
             core::EventLog& replay, CommandResultSink result_sink);

    /// Routes one CQL statement to the engine as a CommandRequest.
    /// Returns false when the link is down (the send failed).
    [[nodiscard]] bool send_command(uint32_t id, const std::string& cql);

    /// §6.4 step 2 keep-alive; the engine answers with a FullSnapshot.
    [[nodiscard]] bool send_heartbeat();

    /// Ask the server to stop command `id` (queued: answered "cancelled"
    /// without running; running: stopped, answering with its own result).
    [[nodiscard]] bool send_cancel(uint32_t id);

    [[nodiscard]] const std::string& socket_path() const noexcept;

    /// The live view's sequencing state and UX-03 origin label.
    [[nodiscard]] const LiveSequencer& sequencer() const noexcept { return sequencer_; }

    /// Default most frames a paused view buffers before it resyncs.
    static constexpr std::size_t kPauseBudgetFrames = 10000;

    /// Pin the view (UX-03 "Paused for inspection"): later snapshots,
    /// deltas, event batches and layout updates are buffered unapplied;
    /// command results still arrive. Over `budget` frames the buffer is
    /// dropped and the view resyncs. False unless the view is live.
    [[nodiscard]] bool pause(std::size_t budget = kPauseBudgetFrames);

    /// Unpin and catch up: the buffer is replayed in arrival order
    /// through the same checks as live traffic.
    [[nodiscard]] bool resume(core::GraphSnapshot& snap, core::EventLog& replay,
                              CommandResultSink result_sink);

private:
    std::string path_;
    /// Platform transport (the make_client_connection() factory's pick —
    /// UnixSocketClient on POSIX, NamedPipeClient under _WIN32), held
    /// by pointer because the concrete transports are neither copyable
    /// nor movable and connect() must be able to rebuild them on a
    /// reconnect.
    std::unique_ptr<Connection> connection_;
    /// §6.2 partial frames stitched across receive calls; one buffer
    /// per connection, cleared on (re)connect and on disconnect.
    std::vector<std::byte> buffered_;
    /// Spec v1.1 UX-04: what has been applied, from which stream, and the
    /// view's origin label (LiveSequencer.hpp). Kept across reconnects.
    LiveSequencer sequencer_;
    /// Sequence of the replay log's first event (0 = unknown).
    uint64_t timeline_base_ = 0;
    /// Frames held while the view is pinned, in arrival order.
    std::vector<IncomingFrame> paused_;
    /// §6.4 step 4 auto-reconnect: enabled by default for the
    /// path-constructed client; see set_auto_reconnect().
    bool auto_reconnect_ = true;
    /// Earliest instant the next auto-reconnect attempt may run (the
    /// epoch default makes the first down-poll attempt immediately).
    std::chrono::steady_clock::time_point next_reconnect_at_{};

    /// One auto-reconnect attempt when due (poll()'s down path): one
    /// connect() + send_heartbeat() per kAutoReconnectIntervalMs, so
    /// the engine's answer — a fresh FullSnapshot after the heartbeat —
    /// lands through the normal drain on a later poll.
    void reconnect_if_due();
};

} // namespace apeiron::ipc
