// include/apeiron/viz/ReplayPanel.hpp
// ============================================================================
// Apeiron — ReplayPanel (viz spec §5.5, phase 10 item 1: time-lapse replay)
// ============================================================================
//
// The time-lapse replay of a computation's recorded evolution — the §5.5
// EventLog the viz-side IPC client drains into the app's replay log
// (the append_event_batch seam in IpcClient.hpp), in four pieces:
//
//   - ReplayTimeline — the pure timeline model: a frozen,
//     chronologically sorted image of one EventLog's contents, rebuilt
//     once per frame on the render thread. The span [t0, t1] is the
//     first and last recorded instant on the ENGINE's clock (replay
//     events keep their wire timestamps — µs since the engine's
//     context open — so 0 is no special instant on that clock, and the
//     viz log's own construction is a different origin entirely; an
//     empty log degenerates to [0, 0]). index_at(T) is the state
//     boundary: everything the timeline holds at or before instant T is
//     exactly events()[0, index_at(T)) — the reconstruction rule the
//     app applies over a base snapshot.
//   - apply_graph_event — the pure replay primitive: one GraphEvent
//     merged into a core::GraphSnapshot. The merge mechanics mirror
//     the IPC apply helpers (IpcClient.hpp) exactly — upsert keyed on
//     the oriented (source, target) pair, structural degree bumps
//     clamped at 0, corrupt/unknown ids ignored whole — carrying the
//     per-type field mapping the live delta path cannot express:
//       EdgeAdded       -> upsert edge{source, target, weight=value,
//                          conductivity=0, length=0, type=edge_type} + the
//                          degree bumps (value is the CH link score the
//                          phase-10 recorder carries; apply still maps
//                          it -> weight, so a replayed hallucinated
//                          edge carries its score as its weight while
//                          conductivity/length stay 0 — the same
//                          zero-fill the engine's EdgeDelta conversion
//                          produces; a duplicate Add rewrites the row
//                          instead of re-inserting)
//       EdgeRemoved     -> erase + degree drop, clamped at 0; an
//                          absent pair is a no-op
//       NodeScoreUpdated -> sheaf_score = value (the community stays)
//       CommunityChanged -> community = value (the score stays). The
//                          label rides `value` — the generic scalar
//                          slot every recorder already fills and the one
//                          the engine's own event->NodeDelta mapping
//                          reads; `target` stays edge-only per the
//                          GraphEvent field docs. No recorder emits
//                          CommunityChanged today; this mapping is the
//                          phase-10 contract for when one does. A
//                          negative (or NaN) label is corrupt and pins
//                          to 0 rather than casting out of range.
//       PhysarumSolveCompleted / ConsistencyComputed -> no mutation
//                          (timeline markers only)
//   - ReplayInsertions + record_replay_insertion — the phase-10
//     score channel beside the reconstruction: the SAME event prefix
//     apply_graph_event folds into the snapshot also feeds a map of
//     the links the replayed EdgeAdded events inserted, each entry
//     carrying the CH score (the event's value slot) and the event's
//     own instant — the two inputs the renderer's insert_opacity
//     fades an inserted edge on.
//   - ReplayPanel + ReplayPanelState — the ImGui half
//     (ReplayPanel.cpp): play/pause, a speed selector, the scrub
//     slider, the current-T and event-count readout, and the honest
//     "no events recorded" empty state. The state object is app-owned
//     (the 8d contract shape) so the app reads the play head every
//     frame and performs the reconstruction itself; the pane never
//     touches a snapshot.
//
// Sortedness note: the engine records from its REPL thread AND the
// AutomataRunner background thread through one lock, so the log's
// append order is scheduler order, not clock order — two stamps can
// land swapped. The timeline therefore stable_sorts its frozen copy by
// timestamp; equal stamps keep log order (the truth is unknowable
// below one clock tick, and stable order keeps the replay
// deterministic). index_at's result indexes this sorted image, which is
// also the order the app replays in.
//
// The header stays ImGui-free (the InspectorPanel/MapperPanel precedent):
// the timeline model, the merge primitive, the insertion map and the
// playhead frame math are inline below, shared with the always-built
// GUI-less test suite; ReplayPanel.cpp is the only TU that includes
// <imgui.h> here.
//
// ============================================================================

#pragma once

#include "apeiron/core/EventLog.hpp"
#include "apeiron/core/GraphSnapshot.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <unordered_map>
#include <vector>

namespace apeiron::viz {

/// A frozen, chronologically sorted image of one EventLog — the pure
/// half of the §5.5 time-lapse replay. Cheap to rebuild every frame
/// (one copy + one stable_sort of the recorded events); every query
/// below is arithmetic over the frozen image, never a lock.
class ReplayTimeline {
public:
    /// Freezes the log's current contents as the timeline image:
    /// stable_sort by timestamp (see the header's sortedness note),
    /// then the span is the first/last recorded instant. An empty log
    /// keeps the degenerate [0, 0] span.
    explicit ReplayTimeline(const core::EventLog& log)
        : events_(log.events().begin(), log.events().end())
    {
        std::stable_sort(events_.begin(), events_.end(),
                         [](const core::GraphEvent& a,
                            const core::GraphEvent& b) {
                             return a.timestamp < b.timestamp;
                         });
        if (!events_.empty()) {
            t0_ = events_.front().timestamp;
            t1_ = events_.back().timestamp;
        }
    }

    /// First recorded instant, µs on the engine's clock; 0 when empty.
    [[nodiscard]] uint64_t t0() const noexcept { return t0_; }

    /// Last recorded instant, µs on the engine's clock; 0 when empty.
    [[nodiscard]] uint64_t t1() const noexcept { return t1_; }

    [[nodiscard]] std::size_t event_count() const noexcept {
        return events_.size();
    }

    [[nodiscard]] bool empty() const noexcept { return events_.empty(); }

    /// Degenerate span: nothing recorded, or every event shares one
    /// instant (t1 <= t0 covers both). Such a movie has no length to
    /// scrub or play through.
    [[nodiscard]] bool degenerate() const noexcept { return t1_ <= t0_; }

    /// The sorted image itself — the replay currency. index_at's result
    /// and every prefix the app applies index into THIS order, not the
    /// log's append order.
    [[nodiscard]] std::span<const core::GraphEvent> events()
        const noexcept {
        return events_;
    }

    /// Index of the first event with timestamp > T — the state
    /// boundary: events()[0, index_at(T)) is exactly the events
    /// stamped at or before T, so the state as of instant T is the
    /// prefix. Inherently clamped to both ends ([0, event_count]): a
    /// T before everything lands at 0, a T at/after the last instant
    /// lands at event_count, and the empty timeline answers 0.
    [[nodiscard]] std::size_t index_at(uint64_t t) const noexcept {
        // upper_bound's comparator speaks (value, element): the first
        // event for which t < timestamp — the first event stamped
        // strictly after T.
        const auto after = std::upper_bound(
            events_.begin(), events_.end(), t,
            [](uint64_t stamp, const core::GraphEvent& e) {
                return stamp < e.timestamp;
            });
        return static_cast<std::size_t>(after - events_.begin());
    }

    /// Instant T as a position along the span, clamped to [0, 1]:
    /// t0 -> 0, t1 -> 1. A degenerate span has no interior: an empty
    /// timeline stays 0; a single-instant timeline pins T to its one
    /// end (T at/after the instant -> 1, before it -> 0), which agrees
    /// with index_at — at the instant itself every held event is already
    /// applied. Non-finite arithmetic cannot arise (uint64 in, float
    /// clamp out).
    [[nodiscard]] float normalized_at(uint64_t t) const noexcept {
        if (events_.empty()) return 0.0f;
        if (degenerate()) return t >= t1_ ? 1.0f : 0.0f;
        const double span = static_cast<double>(t1_ - t0_);
        const double u =
            (static_cast<double>(t) - static_cast<double>(t0_)) / span;
        if (u <= 0.0) return 0.0f;
        if (u >= 1.0) return 1.0f;
        return static_cast<float>(u);
    }

    /// Position u on the span back to an instant, µs on the engine's
    /// clock: 0 -> t0, 1 -> t1. u is clamped first (the scrub slider
    /// owns a float; the app passes its raw value through), the scale
    /// runs in double so an engine-uptime span stays exact to the
    /// microsecond, and an empty timeline answers its degenerate 0.
    [[nodiscard]] uint64_t time_at(float u) const noexcept {
        if (events_.empty()) return 0;
        if (!(u > 0.0f)) return t0_;  // clamp low (also pins NaN)
        if (u > 1.0f) return t1_;
        const double span = static_cast<double>(t1_ - t0_);
        const double crossed = static_cast<double>(u) * span;
        return t0_ + static_cast<uint64_t>(std::llround(crossed));
    }

private:
    std::vector<core::GraphEvent> events_;
    uint64_t t0_ = 0;
    uint64_t t1_ = 0;
};

/// One replay event merged into a snapshot — the primitive the time-lapse
/// reconstruction applies per event. The merge mechanics mirror the IPC
/// apply helpers exactly (see the header's mapping table): upsert on
/// the oriented (source, target) pair, degree bumps clamped at 0,
/// corrupt/unknown ids ignored whole — never fatal, never inventing a
/// node (the IpcClient ID convention: ids are indices into
/// snap.nodes).
inline void apply_graph_event(core::GraphSnapshot& snap,
                             const core::GraphEvent& event)
{
    switch (event.type) {
    case core::EventType::EdgeAdded:
    case core::EventType::EdgeRemoved: {
        if (event.source >= snap.nodes.size() ||
            event.target >= snap.nodes.size()) {
            return;  // corrupt endpoints: skip rather than crash
        }
        const auto same_pair =
            [&event](const core::GraphSnapshot::Edge& e) {
                return e.source == event.source &&
                       e.target == event.target;
            };
        const auto found = std::find_if(snap.edges.begin(),
                                       snap.edges.end(), same_pair);

        // Structural degree bump: up on insert, down on erase, clamped
        // at 0 (a counter never wraps past zero).
        const auto bump = [&snap](uint32_t id, bool up) {
            uint32_t& degree = snap.nodes[id].degree;
            if (up) {
                degree += 1u;
            } else if (degree > 0u) {
                degree -= 1u;
            }
        };

        if (event.type == core::EventType::EdgeAdded) {
            if (found == snap.edges.end()) {
                // The event's value lands in the weight slot and its
                // edge_type in type; conductivity/length are 0 on the
                // row — the same row the engine's EdgeDelta conversion
                // inserts (value is the CH score the phase-10
                // recorder carries; see the mapping table above).
                snap.edges.push_back(core::GraphSnapshot::Edge{
                    event.source, event.target, event.value, 0.0f, 0.0f,
                    event.edge_type});
                bump(event.source, true);
                bump(event.target, true);
            } else {
                // Duplicate add: update, not re-insert (absence decides,
                // kind is advisory — the apply_edge_delta rule).
                found->weight = event.value;
                found->conductivity = 0.0f;
                found->length = 0.0f;
                found->type = event.edge_type;
            }
        } else if (found != snap.edges.end()) {
            snap.edges.erase(found);
            bump(event.source, false);
            bump(event.target, false);
        }
        // EdgeRemoved of an absent pair: no-op, the counters never wrap.
        break;
    }
    case core::EventType::NodeScoreUpdated:
    case core::EventType::CommunityChanged: {
        if (event.source >= snap.nodes.size()) {
            return;  // unknown id: ignored, never inventing a node
        }
        if (event.type == core::EventType::NodeScoreUpdated) {
            snap.nodes[event.source].sheaf_score = event.value;
        } else {
            // A negative (or NaN) label is corrupt: pin to 0 rather
            // than cast out of range.
            const float label =
                (event.value >= 0.0f) ? event.value : 0.0f;
            snap.nodes[event.source].community =
                static_cast<uint32_t>(label);
        }
        break;
    }
    case core::EventType::PhysarumSolveCompleted:
    case core::EventType::ConsistencyComputed:
        // Timeline markers only: the solve/consistency results ride
        // their own IPC paths (NodeDelta, FullSnapshot); the replay
        // event just marks the instant on the timeline.
        break;
    }
}

/// The state at the start of the event window, rewound from the live
/// state (spec v1.1 "A replay contract", item 4: backward playback needs
/// reversible deltas or a checkpoint at or before the selected time).
/// Events carry only their new value, so a step is reversible when an
/// earlier event in the window gives the old one:
///   - EdgeAdded: the pair's previous add gives its old weight; a
///     previous removal or no earlier event means it was absent, so the
///     rewind removes it;
///   - EdgeRemoved: the pair's previous add restores it exactly; with no
///     earlier add the edge is restored with weight 0 and counted;
///   - NodeScoreUpdated, CommunityChanged: the node's previous update of
///     the same kind gives the old value; with none the live value is
///     kept and counted.
/// `inferred` counts the steps whose earlier value is unknown: the
/// replay is then a partial reconstruction and says so.
struct ReplayRewind {
    core::GraphSnapshot start;
    std::size_t inferred = 0;
};

[[nodiscard]] inline ReplayRewind rewind_to_window_start(
    const core::GraphSnapshot& live, std::span<const core::GraphEvent> events)
{
    // prev[i]: the latest earlier event with the same key (edge pair for
    // edge events, node and kind for node events), or SIZE_MAX.
    constexpr std::size_t kNone = static_cast<std::size_t>(-1);
    const auto key_of = [](const core::GraphEvent& e) -> uint64_t {
        switch (e.type) {
        case core::EventType::EdgeAdded:
        case core::EventType::EdgeRemoved:
            return (uint64_t{1} << 63) | (uint64_t{e.source} << 32) | e.target;
        case core::EventType::NodeScoreUpdated:
            return (uint64_t{2} << 61) | e.source;
        case core::EventType::CommunityChanged:
            return (uint64_t{1} << 61) | e.source;
        default:
            return 0;  // markers: nothing to reverse
        }
    };
    std::vector<std::size_t> prev(events.size(), kNone);
    std::unordered_map<uint64_t, std::size_t> last;
    for (std::size_t i = 0; i < events.size(); ++i) {
        const uint64_t k = key_of(events[i]);
        if (k == 0) continue;
        if (const auto it = last.find(k); it != last.end()) prev[i] = it->second;
        last[k] = i;
    }

    ReplayRewind out{live, 0};
    auto& snap = out.start;
    const auto find_edge = [&snap](uint32_t s, uint32_t t) {
        return std::find_if(snap.edges.begin(), snap.edges.end(),
                            [s, t](const core::GraphSnapshot::Edge& e) {
                                return e.source == s && e.target == t;
                            });
    };
    const auto bump = [&snap](uint32_t id, bool up) {
        uint32_t& degree = snap.nodes[id].degree;
        if (up) {
            degree += 1u;
        } else if (degree > 0u) {
            degree -= 1u;
        }
    };
    for (std::size_t i = events.size(); i-- > 0;) {
        const core::GraphEvent& e = events[i];
        const std::size_t p = prev[i];
        switch (e.type) {
        case core::EventType::EdgeAdded:
        case core::EventType::EdgeRemoved: {
            if (e.source >= snap.nodes.size() || e.target >= snap.nodes.size()) break;
            const auto found = find_edge(e.source, e.target);
            const bool existed_before =
                p != kNone && events[p].type == core::EventType::EdgeAdded;
            if (existed_before) {
                // Before this step the pair held the previous add's row.
                if (found == snap.edges.end()) {
                    snap.edges.push_back(core::GraphSnapshot::Edge{
                        e.source, e.target, events[p].value, 0.0f, 0.0f, events[p].edge_type});
                    bump(e.source, true);
                    bump(e.target, true);
                } else {
                    found->weight = events[p].value;
                    found->type = events[p].edge_type;
                }
            } else if (e.type == core::EventType::EdgeAdded) {
                if (found != snap.edges.end()) {  // absent before the add
                    snap.edges.erase(found);
                    bump(e.source, false);
                    bump(e.target, false);
                }
            } else if (p == kNone && found == snap.edges.end()) {
                // Removed with no earlier add in the window: it existed,
                // but its weight is unknown.
                snap.edges.push_back(core::GraphSnapshot::Edge{
                    e.source, e.target, 0.0f, 0.0f, 0.0f, e.edge_type});
                bump(e.source, true);
                bump(e.target, true);
                ++out.inferred;
            }
            break;
        }
        case core::EventType::NodeScoreUpdated:
        case core::EventType::CommunityChanged: {
            if (e.source >= snap.nodes.size()) break;
            if (p == kNone) {
                ++out.inferred;  // the value before the window is unknown
                break;
            }
            if (e.type == core::EventType::NodeScoreUpdated) {
                snap.nodes[e.source].sheaf_score = events[p].value;
            } else {
                const float label = events[p].value >= 0.0f ? events[p].value : 0.0f;
                snap.nodes[e.source].community = static_cast<uint32_t>(label);
            }
            break;
        }
        default:
            break;
        }
    }
    return out;
}

/// One event-inserted link the reconstruction is showing — the
/// phase-10 score channel the renderer fades on: `score` is the CH
/// link score the EdgeAdded event carried (the recorder's value slot,
/// which is what the spec's §5.5 deliverable 1 reads), `event_us` the
/// event's own instant — together they say both how strongly CH
/// endorsed the link and when it appeared on the engine's clock.
struct ReplayInsertion {
    float score;       ///< the CH score the EdgeAdded event carried
    uint64_t event_us;  ///< the event's timestamp, µs since context open
};

/// The links the replayed event prefix inserted so far, keyed on the
/// ORIENTED (source, target) pair exactly as snapshot edge rows and
/// apply_graph_event's upsert carry it (the viz convention: node id
/// == index) — the packing replay_insertion_key below makes.
using ReplayInsertions = std::unordered_map<uint64_t, ReplayInsertion>;

/// The oriented pair packed as one map key: source in the high 32
/// bits, target in the low. Ids are 32-bit and the pair is ordered, so
/// (a, b) and (b, a) never collide.
[[nodiscard]] inline uint64_t replay_insertion_key(
    uint32_t source, uint32_t target) noexcept
{
    return (static_cast<uint64_t>(source) << 32) |
           static_cast<uint64_t>(target);
}

/// One replay event folded into the insertion map — the score-channel
/// twin of apply_graph_event, mirroring its edge rules exactly:
/// EdgeAdded inserts (a duplicate add rewrites — the same rule the
/// snapshot upsert follows), EdgeRemoved erases, every other event
/// type is a no-op. There is no snapshot to validate ids against
/// here; an entry whose pair never materializes in the
/// reconstruction is simply never probed (the renderer keys on real
/// snapshot edges), so a corrupt-endpoint event is harmless.
inline void record_replay_insertion(ReplayInsertions& inserts,
                                   const core::GraphEvent& event)
{
    switch (event.type) {
    case core::EventType::EdgeAdded:
        inserts[replay_insertion_key(event.source, event.target)] =
            ReplayInsertion{event.value, event.timestamp};
        break;
    case core::EventType::EdgeRemoved:
        inserts.erase(
            replay_insertion_key(event.source, event.target));
        break;
    default:
        break;  // node/marker events carry no edge insertion
    }
}

/// The pane's interactive state. App-owned (the 8d contract shape — the
/// panel TU stays stateless) so the reconstruction side reads the play
/// head every frame: state as of now = base snapshot +
/// apply_graph_event over timeline.events()[0, index_at(time_at(
/// t_normalized))).
struct ReplayPanelState {
    /// The play head advances while true (the toggle's own value; the
    /// pane flips it back to false only when the movie reaches its end).
    bool playing = false;

    /// Replay speed as a multiplier of real time: 1 crosses the
    /// engine's microseconds at wall pace, 120 sweeps a two-minute
    /// computation in one second.
    float speed = 1.0f;

    /// Play head as a position on the [t0, t1] span, [0, 1]. Normalized
    /// on purpose: engine uptimes exceed float's exact integer range,
    /// so the slider stays precise by working in span units and
    /// time_at() maps back to µs.
    float t_normalized = 0.0f;

    /// The timeline's left boundary in words (spec v1.1 UX-03, EXP-03),
    /// set by the app each frame from LiveSequencer::history_label: a
    /// partial history never reads as the beginning of the timeline.
    std::string history_note;

    /// Steps the rewind could not reverse (ReplayRewind::inferred): when
    /// nonzero the pane marks the replay as a partial reconstruction.
    std::size_t inferred_steps = 0;
};

/// The replay pane. Stateless — every per-frame value lives in the
/// caller-owned ReplayPanelState; render() only reads the timeline,
/// advances the head and draws.
class ReplayPanel {
public:
    /// Draw the pane. `origin_x/y` + `width/height` are the pane rect
    /// in screen coordinates (the app computes it; the pane is placed
    /// there every frame), `dt_seconds` is the frame's delta time.
    /// An empty timeline draws the honest empty state; otherwise the
    /// transport row, the scrub slider and the readout, with the
    /// playhead advanced first (advance below).
    void render(const ReplayTimeline& timeline,
               ReplayPanelState& state, float origin_x, float origin_y,
               float width, float height, float dt_seconds) const;

    /// One frame of playhead motion (pure, header-inline so the
    /// GUI-less suite pins it down): while playing, dt_seconds of real
    /// time at state.speed crosses the timeline's µs span —
    /// head += dt * speed * 1e6 / (t1 - t0). The head clamps at the
    /// final frame and playing flips off there (the movie stops at its
    /// end; scrub back to watch again — playing never rewinds by
    /// itself). A degenerate span (nothing recorded, or one shared
    /// instant) has no length to cross: the head stays and the
    /// toggle keeps the user's own value. A negative speed is not a
    /// rewind — the scrub slider is — so its contribution clamps at 0.
    static void advance(ReplayPanelState& state,
                       const ReplayTimeline& timeline,
                       float dt_seconds) noexcept {
        if (!state.playing || timeline.empty() || timeline.degenerate()) {
            return;
        }
        const float dt = dt_seconds > 0.0f ? dt_seconds : 0.0f;
        double crossed = 0.0;  // engine µs crossed this frame
        if (state.speed > 0.0f) {
            crossed = static_cast<double>(dt) * 1.0e6 *
                     static_cast<double>(state.speed);
        }
        const double span =
            static_cast<double>(timeline.t1() - timeline.t0());
        const double u =
            static_cast<double>(state.t_normalized) + crossed / span;
        if (u >= 1.0) {
            state.t_normalized = 1.0f;
            state.playing = false;  // the movie reached its final frame
            return;
        }
        state.t_normalized = static_cast<float>(u);
    }
};

} // namespace apeiron::viz
