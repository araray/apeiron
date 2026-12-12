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

#include <chrono>
#include <cstddef>
#include <cstdint>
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

struct GraphEvent {
    EventType type;
    uint64_t  timestamp;     ///< Microseconds since context open
    uint32_t  source;        ///< Node or edge source
    uint32_t  target;        ///< Edge target (if edge event)
    float     value;         ///< Score, conductivity, etc.
    uint8_t   edge_type;     ///< EdgeType (if edge event)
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
    // write_to appends the image to the buffer, so a snapshot can embed it
    // after its own sections. read_from parses one complete image from
    // the start of the buffer and, only on success, replaces the current
    // contents; trailing bytes beyond the declared image are ignored,
    // and a buffer that is too short for its declared count is rejected
    // with the log left untouched. Field values (incl. EventType) are
    // not validated.
    void write_to(std::vector<std::byte>& buffer) const;
    void read_from(std::span<const std::byte> buffer);

private:
    std::vector<GraphEvent> events_;
    std::chrono::steady_clock::time_point origin_;
};

} // namespace apeiron::core
