// src/core/EventLog.cpp
// ============================================================================
// Apeiron — EventLog implementation (Tier-3, viz spec §5.5)
// ============================================================================
//
// The in-memory operations land with the groundwork; the byte serialization
// (write_to/read_from) lands with the wave together with the CH/Physarum
// wiring.
//
// ============================================================================

#include "apeiron/core/EventLog.hpp"

namespace apeiron::core {

void EventLog::record(const GraphEvent& event) {
    events_.push_back(event);
}

std::span<const GraphEvent> EventLog::events() const noexcept {
    return events_;
}

std::vector<GraphEvent> EventLog::events_since(uint64_t timestamp) const {
    std::vector<GraphEvent> out;
    for (const auto& e : events_) {
        if (e.timestamp >= timestamp) out.push_back(e);
    }
    return out;
}

void EventLog::clear() {
    events_.clear();
}

} // namespace apeiron::core
