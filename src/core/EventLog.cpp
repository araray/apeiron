// src/core/EventLog.cpp
// ============================================================================
// Apeiron — EventLog implementation (Tier-3, viz spec §5.5)
// ============================================================================
//
// In-memory record/replay landed with the groundwork; this file adds the
// timeline (origin + stamped record) and the fixed-layout byte
// serialization consumed by GraphSnapshot's extended data.
//
// ============================================================================

#include "apeiron/core/EventLog.hpp"

#include <cstring>
#include <mutex>

namespace apeiron::core {

namespace {

// Serialized image geometry (see EventLog.hpp for the layout table).
constexpr std::size_t kCountBytes = 8;  // uint64 event count
constexpr std::size_t kEventBytes = 22;   // one GraphEvent record

/// Append one fixed-width field (host-endian) to the output buffer.
template <typename T>
void append_field(std::vector<std::byte>& out, const T& value) {
    const auto* bytes = reinterpret_cast<const std::byte*>(&value);
    out.insert(out.end(), bytes, bytes + sizeof(T));
}

/// Read one fixed-width field (host-endian), advancing the cursor.
template <typename T>
T read_field(const std::byte*& cursor) {
    T value;
    std::memcpy(&value, cursor, sizeof(T));
    cursor += sizeof(T);
    return value;
}

} // namespace

// ---- Construction / timeline -------------------------------------------------

EventLog::EventLog()
    : origin_(std::chrono::steady_clock::now()) {}

uint64_t EventLog::timestamp_us() const {
    const auto elapsed = std::chrono::steady_clock::now() - origin_;
    return static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::microseconds>(elapsed)
            .count());
}

// ---- Recording ---------------------------------------------------------------

void EventLog::record(const GraphEvent& event) {
    std::lock_guard<std::mutex> lock(mutex_);
    events_.push_back(event);
    // Bumped before the hook under the same lock, so the hook reads
    // this event's own sequence number.
    recorded_total_.fetch_add(1, std::memory_order_acq_rel);
    if (hook_) hook_(event);
}

void EventLog::record(EventType type, uint32_t source, uint32_t target,
                      float value, uint8_t edge_type) {
    GraphEvent event{};
    event.type = type;
    event.timestamp = timestamp_us();
    event.source = source;
    event.target = target;
    event.value = value;
    event.edge_type = edge_type;
    record(event);
}

std::span<const GraphEvent> EventLog::events() const noexcept {
    // Same-thread view (see the header's concurrency note): the span
    // walks events_ unlocked; the locked cross-thread readers use
    // events_since()/write_to().
    return events_;
}

std::vector<GraphEvent> EventLog::events_since(uint64_t timestamp) const {
    std::lock_guard<std::mutex> lock(mutex_);
    std::vector<GraphEvent> out;
    for (const auto& e : events_) {
        if (e.timestamp >= timestamp) out.push_back(e);
    }
    return out;
}

void EventLog::clear() {
    // Events are dropped; the timeline origin is retained so timestamps
    // stay comparable across a clear/record cycle.
    std::lock_guard<std::mutex> lock(mutex_);
    events_.clear();
}

// ---- Live observer ------------------------------------------------------------

void EventLog::set_event_hook(EventHook hook) {
    std::lock_guard<std::mutex> lock(mutex_);
    hook_ = std::move(hook);
}

const EventHook& EventLog::event_hook() const noexcept {
    return hook_;
}

// ---- Byte serialization --------------------------------------------------------

void EventLog::write_to(std::vector<std::byte>& buffer) const {
    std::lock_guard<std::mutex> lock(mutex_);
    append_field(buffer, static_cast<uint64_t>(events_.size()));
    for (const auto& e : events_) {
        append_field(buffer, static_cast<uint8_t>(e.type));
        append_field(buffer, e.timestamp);
        append_field(buffer, e.source);
        append_field(buffer, e.target);
        append_field(buffer, e.value);
        append_field(buffer, e.edge_type);
    }
}

EventSeqRange EventLog::write_recent_to(std::vector<std::byte>& buffer,
                                        std::size_t budget_bytes) const {
    std::lock_guard<std::mutex> lock(mutex_);
    EventSeqRange range;
    range.recorded = recorded_total_.load(std::memory_order_acquire);
    if (budget_bytes < kCountBytes) {
        return range; // Not even the count header fits: no image at all.
    }
    const std::size_t fit = (budget_bytes - kCountBytes) / kEventBytes;
    const std::size_t keep = events_.size() < fit ? events_.size() : fit;
    if (keep == 0) {
        return range; // No history: zero bytes is the snapshot's "empty" image.
    }
    // A log filled by read_from holds events it never recorded; its
    // range is unknown rather than invented.
    if (range.recorded >= keep) {
        range.last = range.recorded;
        range.first = range.recorded - keep + 1;
    }
    append_field(buffer, static_cast<uint64_t>(keep));
    for (std::size_t i = events_.size() - keep; i < events_.size(); ++i) {
        const GraphEvent& e = events_[i];
        append_field(buffer, static_cast<uint8_t>(e.type));
        append_field(buffer, e.timestamp);
        append_field(buffer, e.source);
        append_field(buffer, e.target);
        append_field(buffer, e.value);
        append_field(buffer, e.edge_type);
    }
    return range;
}

void EventLog::read_from(std::span<const std::byte> buffer) {
    if (buffer.size() < kCountBytes) {
        return; // Not an image: current contents untouched.
    }

    const std::byte* cursor = buffer.data();
    const uint64_t count = read_field<uint64_t>(cursor);

    const uint64_t available =
        static_cast<uint64_t>(buffer.size() - kCountBytes);
    if (count > available / kEventBytes) {
        return; // Truncated image: current contents untouched.
    }

    // Parse fully first; only a complete image replaces the log.
    std::vector<GraphEvent> parsed;
    parsed.reserve(static_cast<std::size_t>(count));
    for (uint64_t i = 0; i < count; ++i) {
        GraphEvent e{};
        e.type = static_cast<EventType>(read_field<uint8_t>(cursor));
        e.timestamp = read_field<uint64_t>(cursor);
        e.source = read_field<uint32_t>(cursor);
        e.target = read_field<uint32_t>(cursor);
        e.value = read_field<float>(cursor);
        e.edge_type = read_field<uint8_t>(cursor);
        parsed.push_back(e);
    }
    std::lock_guard<std::mutex> lock(mutex_);
    events_ = std::move(parsed);
}

} // namespace apeiron::core
