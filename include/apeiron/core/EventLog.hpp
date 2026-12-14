// include/apeiron/core/EventLog.hpp
// ============================================================================
// Apeiron — EventLog (Graph Evolution Replay)
// ============================================================================
//
// Tier-3 (Apeiron-Viz spec §5.5): an append-only log of graph evolution
// events recorded by CannistraciHebb::predict_and_insert(),
// PhysarumSolver::solve() and compute_consistency(). The visualizer
// replays these as a time-lapse animation of how the graph evolved
// during a computation.
//
// Timeline: the log owns its origin. The origin is captured once, at
// construction, from std::chrono::steady_clock (monotonic — unaffected
// by wall-clock adjustments), and event timestamps are microseconds
// elapsed since that instant ("context open" in spec terms: construct
// the log when the context opens). Callers that already hold a
// timestamp use record(const GraphEvent&); the stamped overload fills
// the timestamp in from the log's own clock, so recorders never touch
// a clock themselves.
//
// ============================================================================
#pragma once

#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <mutex>
#include <span>
#include <vector>

namespace apeiron::core {

enum class EventType : uint8_t {
    EdgeAdded,
    EdgeRemoved,
    NodeScoreUpdated,
    CommunityChanged,
    PhysarumSolveCompleted,
    ConsistencyComputed,
};

/// A live event observer (viz spec §6, phase 9c): set on an EventLog, it
/// fires once for every recorded event, on the recording thread, under the
/// log's own lock — the engine-side IPC server uses it as its single
/// event source (REPL executor activity and AutomataRunner background
/// scans both reach it, because every recorder funnels through
/// EventLog::record). Hook contract: cheap, non-blocking, and never
/// recording back into the same log (that would self-deadlock).
struct GraphEvent;

using EventHook = std::function<void(const GraphEvent&)>;

struct GraphEvent {
    EventType type;
    uint64_t  timestamp;     ///< Microseconds since context open
    uint32_t  source;        ///< Node or edge source
    uint32_t  target;        ///< Edge target (if edge event)
    float     value;         ///< Score, conductivity, etc.
    uint8_t   edge_type;     ///< EdgeType (if edge event)
};

/// The sequence numbers of the events an image holds (spec v1.1 UX-04):
/// [first, last], both 0 when it holds none. `recorded` is the log's
/// sequence at the same instant, so `first > 1` (or an empty image of a
/// log that has recorded something) means earlier events exist but are
/// not in the image: the history is truncated.
struct EventSeqRange {
    uint64_t first = 0;
    uint64_t last = 0;
    uint64_t recorded = 0;
    [[nodiscard]] bool truncated() const noexcept {
        return first > 1 || (first == 0 && recorded > 0);
    }
};

/// Append-only event log for graph evolution tracking.
/// Enables time-lapse replay in the visualizer.
class EventLog {
public:
    /// Captures the timeline origin (see the class-level comment).
    EventLog();

    void record(const GraphEvent& event);

    /// Record an event stamped with the current log time (microseconds
    /// since the origin). Convenience for the engine-side recorders;
    /// edge_type is only meaningful for EdgeAdded/EdgeRemoved events.
    void record(EventType type,
               uint32_t source,
               uint32_t target,
               float value,
               uint8_t edge_type = 0);

    [[nodiscard]] std::span<const GraphEvent> events() const noexcept;
    [[nodiscard]] std::vector<GraphEvent> events_since(uint64_t timestamp) const;
    void clear();

    /// Microseconds elapsed since this log's origin (its construction).
    [[nodiscard]] uint64_t timestamp_us() const;

    // -- live observer (viz spec §6, phase 9c) ----------------------------
    //
    // The hook fires for every record() on the recording thread, under
    // the log's lock. Setting a hook (or clearing it with an empty
    // function) is itself guarded, so the engine can rewire the IPC
    // fan-out while background threads are recording.
    void set_event_hook(EventHook hook);
    [[nodiscard]] const EventHook& event_hook() const noexcept;

    /// Events recorded since construction — the sequence number of the
    /// latest event (the first event is 1). Monotonic: clear() does not
    /// reset it. Lock-free, so a hook may read it to learn the sequence
    /// number of the event it is observing (spec ARC-04 / T18: the IPC
    /// server stamps deltas with it, and a snapshot captured under the
    /// owner lane carries it as its watermark).
    [[nodiscard]] uint64_t recorded_total() const noexcept {
        return recorded_total_.load(std::memory_order_acquire);
    }

    // Serialization (part of GraphSnapshot extended data).
    //
    // Fixed-layout binary image, host-endian (the log is local-file /
    // IPC-scoped, so cross-endian portability is explicitly not a goal):
    //
    //   offset  size  field
    //   0       8     uint64  event count N
    //   8       22*N  events, each record:
    //     +0      1    uint8   type (EventType value)
    //     +1      8    uint64  timestamp (µs since origin)
    //     +9      4    uint32 source
    //     +13     4    uint32 target
    //     +17     4    float   value
    //     +21     1    uint8   edge_type (EdgeType value)
    //
    // Two writers share that layout. write_to appends the WHOLE log;
    // write_recent_to appends only the most RECENT
    //   N = min(events, (budget_bytes - 8) / 22)
    // events — the bounded tail a snapshot embeds when the session log
    // outgrew the wire (a budget under 8 bytes fits not even the count
    // header, and an empty kept window appends nothing: zero bytes is
    // the snapshot's canonical "no history" image). read_from parses
    // one complete image from the start of the buffer and, only on
    // success, replaces the current contents; trailing bytes beyond the
    // declared image are ignored, and a buffer that is too short for
    // its declared count is rejected with the log left untouched.
    // Field values (incl. EventType) are not validated.
    void write_to(std::vector<std::byte>& buffer) const;
    /// Returns the sequence range it wrote, read under the same lock as
    /// the events (the events of this log are always the contiguous run
    /// ending at recorded_total(); clear() drops a prefix of it).
    EventSeqRange write_recent_to(std::vector<std::byte>& buffer,
                                  std::size_t budget_bytes) const;
    void read_from(std::span<const std::byte> buffer);

private:
    // Concurrency (phase 9c): the session log is now written from the
    // REPL thread and the AutomataRunner background thread at once, and
    // read cross-thread by the IPC server — every mutator and every
    // by-value reader (events_since/write_to) locks. events() returns a
    // live span and cannot lock: it stays for same-thread consumers
    // (the test suite); cross-thread readers use the locked APIs.
    mutable std::mutex mutex_;
    std::vector<GraphEvent> events_;
    std::chrono::steady_clock::time_point origin_;
    EventHook hook_;
    std::atomic<uint64_t> recorded_total_{0};
};

} // namespace apeiron::core
