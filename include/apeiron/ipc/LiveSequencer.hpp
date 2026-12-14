// include/apeiron/ipc/LiveSequencer.hpp
// ============================================================================
// Apeiron — live-view sequencing and origin labels (spec v1.1 UX-03,
// UX-04, EXP-03, T19)
// ============================================================================
//
// The viewer's model of where its graph came from and how far it is
// applied, kept apart from the transport so it is tested without
// sockets. Every engine event is identified by (stream_id, sequence):
//
//   1. A frame (FullSnapshot) is installed as materialized state through
//      its watermark H. Its event tail indexes the timeline only and is
//      never applied a second time.
//   2. An event batch (contiguous) is checked against H: events at or
//      below H are repeats and dropped (a repeat whose content differs is
//      a conflict and needs a resync), the event at H+1 continues the
//      stream, and anything after a hole stops incremental application
//      until a replacement frame arrives (the client asks for one).
//   3. Deltas lead their batch and are not contiguous (some events are
//      replay-only), so they are applied once each (seq above the highest
//      applied) while the stream is in order; the batch that follows is
//      what detects a hole.
//   4. A different stream id means the engine restarted or was replaced:
//      sequences are not comparable across streams, so the view resyncs
//      from a fresh frame.
//   5. A legacy engine sends no stream: the view says "legacy ordering"
//      and applies what arrives, without claiming gap detection.
//
// Worked stream (spec UX-04): a frame through 104 carries a tail 98–104.
// Receiving 104, 105, 107 shows 105 once, detects the hole at 106 and asks
// for a frame. A replacement through 110 subsumes the gap; a late 106 from
// that stream changes nothing. After a restart, sequence 1 belongs to a
// new stream.
//
// Pausing (UX-03 "Paused for inspection", the Pinned state of UX-04): a
// caught-up view can be pinned. The client then buffers incoming frames
// unapplied, up to a budget, and the label reads "Pinned at #N · M later
// changes". Resuming replays the buffer through the same checks as live
// traffic (a contiguous catch-up; a hole still resyncs). A buffer over
// budget is dropped and the view resyncs from a fresh frame.
//
// The labels are the UX-03 table: the origin of the view stays visible,
// and a partial history never reads as the beginning of the timeline.
// ============================================================================

#pragma once

#include "apeiron/core/GraphSnapshot.hpp"

#include <cstdint>
#include <cstdio>
#include <ctime>
#include <string>

namespace apeiron::ipc {

enum class LiveState : uint8_t {
    Empty,    ///< Nothing loaded
    Offline,  ///< A local snapshot file
    Live,     ///< Caught up with a sequenced stream
    Legacy,   ///< Live from an engine without stream ids or sequences
    Resync,   ///< Stopped at a hole or an engine change; waiting for a frame
    Stale,    ///< Disconnected; showing the last live frame
    Pinned,   ///< Paused for inspection; later frames buffered unapplied
};

[[nodiscard]] inline const char* live_state_name(LiveState s) noexcept
{
    switch (s) {
    case LiveState::Empty:   return "empty";
    case LiveState::Offline: return "offline";
    case LiveState::Live:    return "live";
    case LiveState::Legacy:  return "legacy";
    case LiveState::Resync:  return "resync";
    case LiveState::Stale:   return "stale";
    case LiveState::Pinned:  return "pinned";
    }
    return "unknown";
}

/// What to do with one incoming sequenced item.
enum class SeqVerdict : uint8_t {
    Apply,      ///< In order: apply it
    Duplicate,  ///< At or below the applied sequence: drop it
    Hold,       ///< A resync is pending: drop it, the frame will cover it
    Gap,        ///< A hole or a foreign stream: stop and request a frame
};

/// The result of checking one contiguous event batch.
struct BatchVerdict {
    SeqVerdict verdict = SeqVerdict::Apply;
    std::size_t skip = 0;   ///< Leading events that are repeats (verdict Apply)
};

class LiveSequencer {
public:
    /// A snapshot file: offline, nothing to sequence.
    void open_file(const core::GraphSnapshot& snap)
    {
        reset_frame(snap);
        state_ = LiveState::Offline;
    }

    /// A FullSnapshot from the engine: installed through its watermark.
    /// A new stream resets every comparison.
    void install(const core::GraphSnapshot& snap, uint64_t watermark)
    {
        reset_frame(snap);
        applied_ = watermark;
        delta_high_ = watermark;
        if (snap.stream_id != stream_) ++streams_seen_;
        stream_ = snap.stream_id;
        state_ = stream_ == 0 ? LiveState::Legacy : LiveState::Live;
        resync_requested_ = false;
    }

    /// One EdgeDelta/NodeDelta.
    [[nodiscard]] SeqVerdict delta(uint64_t stream_id, uint64_t seq)
    {
        if (state_ == LiveState::Legacy || state_ == LiveState::Offline) {
            return SeqVerdict::Apply;  // nothing to compare against
        }
        if (state_ == LiveState::Empty) {
            // No frame yet: an unsequenced item applies as it always did;
            // a sequenced one has nothing to follow, so ask for a frame.
            return (stream_id == 0 || seq == 0) ? SeqVerdict::Apply
                                                : enter_resync(ResyncCause::Stream);
        }
        if (state_ == LiveState::Resync) {
            ++held_;
            return SeqVerdict::Hold;
        }
        if (state_ != LiveState::Live) return SeqVerdict::Hold;
        if (stream_id != stream_ || seq == 0) return enter_resync(ResyncCause::Stream);
        if (seq <= delta_high_) {
            ++duplicates_;
            return SeqVerdict::Duplicate;
        }
        delta_high_ = seq;
        return SeqVerdict::Apply;
    }

    /// One EventBatch of `count` contiguous events starting at first_seq.
    [[nodiscard]] BatchVerdict batch(uint64_t stream_id, uint64_t first_seq, std::size_t count)
    {
        if (state_ == LiveState::Legacy || state_ == LiveState::Offline) return {};
        if (state_ == LiveState::Empty) {
            if (stream_id == 0 || first_seq == 0) return {};
            return {enter_resync(ResyncCause::Stream), 0};
        }
        if (state_ == LiveState::Resync) {
            held_ += count;
            return {SeqVerdict::Hold, 0};
        }
        if (state_ != LiveState::Live) return {SeqVerdict::Hold, 0};
        if (stream_id != stream_ || first_seq == 0) {
            return {enter_resync(ResyncCause::Stream), 0};
        }
        if (first_seq > applied_ + 1) {
            gap_after_ = applied_;
            return {enter_resync(ResyncCause::Gap), 0};
        }
        const uint64_t last = first_seq + count - 1;
        if (count == 0 || last <= applied_) {
            duplicates_ += count;
            return {SeqVerdict::Duplicate, count};
        }
        const auto skip = static_cast<std::size_t>(applied_ + 1 - first_seq);
        duplicates_ += skip;
        applied_ = last;
        if (delta_high_ < applied_) delta_high_ = applied_;
        return {SeqVerdict::Apply, skip};
    }

    /// A repeat whose content differs from what was applied.
    [[nodiscard]] SeqVerdict conflict() { return enter_resync(ResyncCause::Conflict); }

    /// The link dropped: keep the last frame, read-only. A pinned view
    /// loses its buffer (the client drops it).
    void disconnected()
    {
        if (state_ == LiveState::Live || state_ == LiveState::Legacy ||
            state_ == LiveState::Resync || state_ == LiveState::Pinned) {
            state_ = LiveState::Stale;
            pending_ = 0;
        }
    }

    /// Pin a caught-up live view. `budget` is the most frames the client
    /// may buffer. False (and nothing changes) unless Live or Legacy.
    [[nodiscard]] bool pause(std::size_t budget)
    {
        if (state_ != LiveState::Live && state_ != LiveState::Legacy) return false;
        unpinned_ = state_;
        state_ = LiveState::Pinned;
        pinned_at_ = applied_;
        pending_ = 0;
        budget_ = budget;
        return true;
    }

    /// One frame buffered while pinned. False when it would exceed the
    /// budget: the view then resyncs (the client drops its buffer and
    /// asks for a fresh frame).
    [[nodiscard]] bool note_buffered()
    {
        if (state_ != LiveState::Pinned) return false;
        if (pending_ >= budget_) {
            dropped_ = pending_ + 1;
            pending_ = 0;
            (void)enter_resync(ResyncCause::Buffer);
            return false;
        }
        ++pending_;
        return true;
    }

    /// Unpin: back to the state the view was pinned from. The client
    /// then replays its buffer through delta()/batch()/install().
    [[nodiscard]] bool resume()
    {
        if (state_ != LiveState::Pinned) return false;
        state_ = unpinned_;
        pending_ = 0;
        return true;
    }

    [[nodiscard]] bool pinned() const noexcept { return state_ == LiveState::Pinned; }
    [[nodiscard]] std::size_t pending_changes() const noexcept { return pending_; }

    /// The client asks for a frame once per resync; true when it should.
    [[nodiscard]] bool take_resync_request()
    {
        if (state_ != LiveState::Resync || resync_requested_) return false;
        resync_requested_ = true;
        return true;
    }

    [[nodiscard]] LiveState state() const noexcept { return state_; }
    [[nodiscard]] uint64_t stream_id() const noexcept { return stream_; }
    [[nodiscard]] uint64_t applied_through() const noexcept { return applied_; }
    [[nodiscard]] uint64_t duplicates_dropped() const noexcept { return duplicates_; }
    [[nodiscard]] uint64_t held_back() const noexcept { return held_; }
    [[nodiscard]] uint64_t resyncs() const noexcept { return resyncs_; }
    [[nodiscard]] bool history_known() const noexcept { return history_known_; }
    [[nodiscard]] uint64_t history_first() const noexcept { return history_first_; }
    [[nodiscard]] bool history_truncated() const noexcept { return history_truncated_; }

    /// The UX-03 origin line: where this view came from and how far it is.
    [[nodiscard]] std::string origin_label() const
    {
        switch (state_) {
        case LiveState::Empty:
            return "No graph loaded";
        case LiveState::Offline:
            return "File snapshot · captured at " + captured_at_;
        case LiveState::Live:
            return "Live · stream " + short_id(stream_) + " · through #" +
                   std::to_string(applied_);
        case LiveState::Legacy:
            return "Live · legacy ordering (no sequence numbers): repeats and gaps are not "
                   "detected";
        case LiveState::Resync:
            switch (cause_) {
            case ResyncCause::Gap:
                return "Resynchronizing · events missing after #" + std::to_string(gap_after_) +
                       "; edits disabled";
            case ResyncCause::Conflict:
                return "Resynchronizing · a repeated event differs; edits disabled";
            case ResyncCause::Stream:
                return "Resynchronizing · engine identity changed; edits disabled";
            case ResyncCause::Buffer:
                return "Resynchronizing · the pause buffer filled (" +
                       std::to_string(dropped_) + " changes); edits disabled";
            }
            return "Resynchronizing";
        case LiveState::Stale:
            return "Last live frame (through #" + std::to_string(applied_) +
                   ") · reconnecting; read-only";
        case LiveState::Pinned:
            return "Pinned at #" + std::to_string(pinned_at_) + " · " +
                   std::to_string(pending_) + " later change" +
                   (pending_ == 1 ? "" : "s") + " buffered; resume to catch up";
        }
        return {};
    }

    /// The timeline's left boundary, so a partial history never reads as
    /// the beginning of the investigation (UX-03 "History truncated",
    /// EXP-03 "an empty event list from a legacy frame gives no
    /// information").
    [[nodiscard]] std::string history_label(std::size_t events) const
    {
        if (!history_known_) {
            return events == 0
                       ? "History not recorded in this source; earlier changes are unknown"
                       : "Partial history (" + std::to_string(events) +
                             " events); earlier changes are unknown";
        }
        if (history_first_ == 0) {
            return history_truncated_ ? "No events kept; earlier changes are not shown"
                                      : "No events recorded";
        }
        if (history_truncated_) {
            return "Showing changes since #" + std::to_string(history_first_) +
                   "; earlier history was not kept";
        }
        return "Complete history from #1";
    }

    /// Edits are allowed only on a caught-up live view (UX-03).
    [[nodiscard]] bool edits_allowed() const noexcept
    {
        return state_ == LiveState::Live || state_ == LiveState::Legacy;
    }

private:
    enum class ResyncCause : uint8_t { Gap, Conflict, Stream, Buffer };

    SeqVerdict enter_resync(ResyncCause cause)
    {
        if (state_ != LiveState::Resync) {
            ++resyncs_;
            resync_requested_ = false;
        }
        cause_ = cause;
        state_ = LiveState::Resync;
        return SeqVerdict::Gap;
    }

    void reset_frame(const core::GraphSnapshot& snap)
    {
        history_known_ = snap.history_known;
        history_first_ = snap.history_first_seq;
        history_truncated_ = snap.history_truncated;
        captured_at_ = format_time(snap.timestamp);
    }

    static std::string short_id(uint64_t id)
    {
        char buf[17];
        std::snprintf(buf, sizeof(buf), "%08llx",
                      static_cast<unsigned long long>(id & 0xFFFFFFFFull));
        return buf;
    }

    static std::string format_time(uint64_t epoch_seconds)
    {
        if (epoch_seconds == 0) return "an unknown time";
        const auto t = static_cast<std::time_t>(epoch_seconds);
        std::tm tm{};
#if defined(_WIN32)
        gmtime_s(&tm, &t);
#else
        gmtime_r(&t, &tm);
#endif
        char buf[32];
        std::strftime(buf, sizeof(buf), "%Y-%m-%d %H:%M:%S UTC", &tm);
        return buf;
    }

    LiveState state_ = LiveState::Empty;
    ResyncCause cause_ = ResyncCause::Gap;
    uint64_t stream_ = 0;
    uint64_t applied_ = 0;
    uint64_t delta_high_ = 0;
    uint64_t gap_after_ = 0;
    uint64_t duplicates_ = 0;
    uint64_t held_ = 0;
    uint64_t resyncs_ = 0;
    uint64_t streams_seen_ = 0;
    bool resync_requested_ = false;
    bool history_known_ = false;
    uint64_t history_first_ = 0;
    bool history_truncated_ = false;
    std::string captured_at_ = "an unknown time";
    LiveState unpinned_ = LiveState::Live;
    uint64_t pinned_at_ = 0;
    std::size_t pending_ = 0;
    std::size_t budget_ = 0;
    std::size_t dropped_ = 0;
};

} // namespace apeiron::ipc
