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
// ============================================================================
#pragma once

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
    void record(const GraphEvent& event);
    [[nodiscard]] std::span<const GraphEvent> events() const noexcept;
    [[nodiscard]] std::vector<GraphEvent> events_since(uint64_t timestamp) const;
    void clear();

    // Serialization (part of GraphSnapshot extended data)
    void write_to(std::vector<std::byte>& buffer) const;
    void read_from(std::span<const std::byte> buffer);

private:
    std::vector<GraphEvent> events_;
};

} // namespace apeiron::core
