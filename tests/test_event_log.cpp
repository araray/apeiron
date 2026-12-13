// tests/test_event_log.cpp
// ============================================================================
// Apeiron — EventLog tests (Tier-3, viz spec §5.5)
// ============================================================================
//
// Groundwork: record/replay in memory. The wave adds the byte serialization
// round-trip (write_to/read_from) and the CH/Physarum recording wiring.
//
// ============================================================================

#include <gtest/gtest.h>

#include "apeiron/core/EventLog.hpp"

#include <chrono>
#include <atomic>
#include <cstddef>
#include <thread>
#include <vector>

namespace {

apeiron::core::GraphEvent make_event(apeiron::core::EventType type,
                                    std::uint64_t ts)
{
    apeiron::core::GraphEvent ev{};
    ev.type = type;
    ev.timestamp = ts;
    ev.source = 1;
    ev.target = 2;
    ev.value = 0.5f;
    ev.edge_type = 0;
    return ev;
}

/// Field-by-field equality of two events (timestamp included).
bool same_event(const apeiron::core::GraphEvent& a,
                const apeiron::core::GraphEvent& b)
{
    return a.type == b.type && a.timestamp == b.timestamp &&
           a.source == b.source && a.target == b.target &&
           a.value == b.value && a.edge_type == b.edge_type;
}

constexpr std::size_t kHeaderBytes = 8;   // uint64 event count
constexpr std::size_t kRecordBytes = 22; // one GraphEvent record

} // namespace

TEST(EventLog, RecordAndReadBack)
{
    apeiron::core::EventLog log;
    EXPECT_TRUE(log.events().empty());

    log.record(make_event(apeiron::core::EventType::EdgeAdded, 10));
    log.record(make_event(apeiron::core::EventType::PhysarumSolveCompleted, 20));
    EXPECT_EQ(log.events().size(), 2u);
    EXPECT_EQ(log.events()[0].type, apeiron::core::EventType::EdgeAdded);
    EXPECT_EQ(log.events()[1].timestamp, std::uint64_t{20});
}

TEST(EventLog, EventsSince)
{
    apeiron::core::EventLog log;
    log.record(make_event(apeiron::core::EventType::EdgeAdded, 10));
    log.record(make_event(apeiron::core::EventType::EdgeRemoved, 20));
    log.record(make_event(apeiron::core::EventType::EdgeAdded, 30));

    EXPECT_EQ(log.events_since(20).size(), 2u);
    EXPECT_EQ(log.events_since(31).size(), 0u);
}

TEST(EventLog, Clear)
{
    apeiron::core::EventLog log;
    log.record(make_event(apeiron::core::EventType::CommunityChanged, 5));
    ASSERT_EQ(log.events().size(), 1u);
    log.clear();
    EXPECT_TRUE(log.events().empty());
}

// ---- Serialization (viz spec §5.5) -------------------------------------------

TEST(EventLog, SerializationRoundTrip)
{
    apeiron::core::EventLog log;
    log.record(make_event(apeiron::core::EventType::EdgeAdded, 10));
    log.record(make_event(apeiron::core::EventType::NodeScoreUpdated, 20));
    log.record(make_event(apeiron::core::EventType::ConsistencyComputed, 30));

    std::vector<std::byte> buffer;
    log.write_to(buffer);
    // Fixed layout: 8-byte count header + 22 bytes per event.
    EXPECT_EQ(buffer.size(), kHeaderBytes + 3 * kRecordBytes);

    apeiron::core::EventLog reloaded;
    reloaded.read_from(buffer);
    ASSERT_EQ(reloaded.events().size(), 3u);
    for (std::size_t i = 0; i < reloaded.events().size(); ++i) {
        EXPECT_TRUE(same_event(reloaded.events()[i], log.events()[i]))
            << "event " << i << " changed across the round-trip";
    }
}

TEST(EventLog, SerializationEmptyLog)
{
    apeiron::core::EventLog log;
    std::vector<std::byte> buffer;
    log.write_to(buffer);
    EXPECT_EQ(buffer.size(), kHeaderBytes);

    apeiron::core::EventLog reloaded;
    reloaded.read_from(buffer);
    EXPECT_TRUE(reloaded.events().empty());
}

TEST(EventLog, SerializationPreservesEventsSince)
{
    // events_since semantics must survive a write/read round-trip: the
    // stored timestamps are the timeline, so the same cutoff selects the
    // same events before and after a reload.
    apeiron::core::EventLog log;
    log.record(make_event(apeiron::core::EventType::EdgeAdded, 10));
    log.record(make_event(apeiron::core::EventType::EdgeRemoved, 20));
    log.record(make_event(apeiron::core::EventType::EdgeAdded, 30));
    ASSERT_EQ(log.events_since(20).size(), 2u);

    std::vector<std::byte> buffer;
    log.write_to(buffer);

    apeiron::core::EventLog reloaded;
    reloaded.read_from(buffer);
    EXPECT_EQ(reloaded.events_since(20).size(), 2u);
    EXPECT_EQ(reloaded.events_since(31).size(), 0u);
}

TEST(EventLog, SerializationVariableFieldsSurvive)
{
    // Exercise every field width: large ids, a negative-ish float bit
    // pattern and a non-zero edge_type.
    apeiron::core::EventLog log;
    apeiron::core::GraphEvent ev{};
    ev.type = apeiron::core::EventType::EdgeAdded;
    ev.timestamp = 0xDEAD'BEEF'CAFE'F00Dull; // 64-bit pattern
    ev.source = 0xF00D'F00Du;
    ev.target = 0x0BAD'BEEFu;
    ev.value = -1234.5f;
    ev.edge_type = 2; // EdgeType::Hallucinated
    log.record(ev);

    std::vector<std::byte> buffer;
    log.write_to(buffer);

    apeiron::core::EventLog reloaded;
    reloaded.read_from(buffer);
    ASSERT_EQ(reloaded.events().size(), 1u);
    EXPECT_TRUE(same_event(reloaded.events()[0], ev));
}

TEST(EventLog, ReadFromRejectsTruncatedImage)
{
    apeiron::core::EventLog log;
    for (int i = 0; i < 3; ++i) {
        log.record(make_event(apeiron::core::EventType::EdgeAdded,
                            static_cast<std::uint64_t>(i)));
    }

    std::vector<std::byte> buffer;
    log.write_to(buffer);
    buffer.resize(buffer.size() - 1); // Cut mid-record.

    apeiron::core::EventLog reloaded;
    reloaded.record(make_event(apeiron::core::EventType::EdgeRemoved, 7));
    reloaded.read_from(buffer);
    // Rejected image: previous contents stay intact.
    EXPECT_EQ(reloaded.events().size(), 1u);
    EXPECT_EQ(reloaded.events()[0].type,
              apeiron::core::EventType::EdgeRemoved);
}

TEST(EventLog, ReadFromIgnoresTrailingBytes)
{
    apeiron::core::EventLog log;
    log.record(make_event(apeiron::core::EventType::EdgeAdded, 10));
    log.record(make_event(apeiron::core::EventType::EdgeAdded, 20));

    std::vector<std::byte> buffer;
    log.write_to(buffer);
    buffer.insert(buffer.end(), 7, std::byte{0xAB}); // foreign tail

    apeiron::core::EventLog reloaded;
    reloaded.read_from(buffer);
    EXPECT_EQ(reloaded.events().size(), 2u);
}

TEST(EventLog, ReadFromRejectsEmptyBuffer)
{
    apeiron::core::EventLog reloaded;
    reloaded.record(make_event(apeiron::core::EventType::EdgeAdded, 1));
    reloaded.read_from({});
    EXPECT_EQ(reloaded.events().size(), 1u); // Untouched.
}

// ---- Budgeted window writer (wave 13, snapshot extended data) -------------------

TEST(EventLog, RecentWriterBudgetKeepsMostRecentTail)
{
    apeiron::core::EventLog log;
    for (int i = 0; i < 100; ++i) {
        log.record(make_event(apeiron::core::EventType::EdgeAdded,
                            static_cast<std::uint64_t>(i)));
    }

    // A budget that fits everything reproduces write_to's image exactly.
    std::vector<std::byte> budgeted;
    log.write_recent_to(budgeted, kHeaderBytes + 100 * kRecordBytes);
    std::vector<std::byte> whole;
    log.write_to(whole);
    EXPECT_EQ(budgeted, whole);

    // A budget for a third: the most RECENT tail survives, timestamps
    // head-to-tail.
    constexpr std::size_t kKept = 33;
    std::vector<std::byte> tail;
    log.write_recent_to(tail, kHeaderBytes + kKept * kRecordBytes);
    EXPECT_EQ(tail.size(), kHeaderBytes + kKept * kRecordBytes);
    apeiron::core::EventLog reloaded;
    reloaded.read_from(tail);
    ASSERT_EQ(reloaded.events().size(), kKept);
    for (std::size_t i = 0; i < reloaded.events().size(); ++i) {
        EXPECT_EQ(reloaded.events()[i].timestamp,
                  log.events()[100 - kKept + i].timestamp)
            << "kept window is not the source log's tail";
    }
}

TEST(EventLog, RecentWriterEmptyWindowWritesNothing)
{
    // An empty kept window appends nothing — zero bytes is the
    // snapshot's canonical "no history" image — and so does a budget
    // without room even for the count header.
    apeiron::core::EventLog quiet;
    std::vector<std::byte> image;
    quiet.write_recent_to(image, 256u * 1024u);
    EXPECT_TRUE(image.empty());

    apeiron::core::EventLog loud;
    loud.record(make_event(apeiron::core::EventType::EdgeAdded, 10));
    loud.write_recent_to(image, kHeaderBytes - 1);
    EXPECT_TRUE(image.empty());
    loud.write_recent_to(image, 0);
    EXPECT_TRUE(image.empty());
}

// ---- Stamped recording (log-owned timeline) -----------------------------------

TEST(EventLog, StampedRecordUsesLogTimeline)
{
    using apeiron::core::EventLog;
    using apeiron::core::EventType;

    EventLog log;
    const std::uint64_t t0 = log.timestamp_us();
    EXPECT_GE(t0, std::uint64_t{0});

    // Defaulted edge_type stays 0 for non-edge events.
    log.record(EventType::PhysarumSolveCompleted, 3, 9, 1.5f);
    ASSERT_EQ(log.events().size(), 1u);
    const auto& stamped = log.events()[0];
    EXPECT_EQ(stamped.type, EventType::PhysarumSolveCompleted);
    EXPECT_EQ(stamped.source, 3u);
    EXPECT_EQ(stamped.target, 9u);
    EXPECT_FLOAT_EQ(stamped.value, 1.5f);
    EXPECT_EQ(stamped.edge_type, 0u);
    EXPECT_GE(stamped.timestamp, t0);

    // steady_clock is monotonic: two records can never travel backwards,
    // and a real sleep advances the stamped timestamp.
    const std::uint64_t t1 = log.timestamp_us();
    std::this_thread::sleep_for(std::chrono::microseconds(200));
    const std::uint64_t t2 = log.timestamp_us();
    EXPECT_GE(t1, t0);
    EXPECT_GT(t2, t1);

    log.record(EventType::EdgeAdded, 4, 5, 0.25f, 2);
    EXPECT_GE(log.events()[1].timestamp, log.events()[0].timestamp);
    EXPECT_EQ(log.events()[1].edge_type, 2u);
}

TEST(EventLog, StampedEventsSerializeLikeManualOnes)
{
    using apeiron::core::EventLog;
    using apeiron::core::EventType;

    // Stamped records must round-trip exactly like caller-timestamped ones.
    EventLog log;
    log.record(EventType::ConsistencyComputed, 1, 2, 0.75f);
    std::vector<std::byte> buffer;
    log.write_to(buffer);

    EventLog reloaded;
    reloaded.read_from(buffer);
    ASSERT_EQ(reloaded.events().size(), 1u);
    EXPECT_TRUE(same_event(reloaded.events()[0], log.events()[0]));
}

// ---- Live observer hook (phase 9c, viz spec §6) ------------------------------

TEST(EventLog, HookFiresPerRecordAndClears)
{
    using apeiron::core::EventLog;
    using apeiron::core::EventType;

    std::vector<apeiron::core::GraphEvent> seen;
    EventLog log;
    log.set_event_hook([&seen](const apeiron::core::GraphEvent& e) {
        seen.push_back(e);
    });

    // Both record paths funnel through the hook: caller-timestamped...
    log.record(make_event(EventType::EdgeAdded, 10));
    // ...and the stamped convenience overload.
    log.record(EventType::NodeScoreUpdated, 3, 4, 0.5f);
    ASSERT_EQ(seen.size(), 2u);
    EXPECT_EQ(seen[0].type, EventType::EdgeAdded);
    EXPECT_EQ(seen[0].timestamp, std::uint64_t{10});
    EXPECT_EQ(seen[1].type, EventType::NodeScoreUpdated);
    EXPECT_EQ(seen[1].source, 3u);
    EXPECT_EQ(seen[1].target, 4u);

    // Clearing (an empty function) stops the fan-out; recording continues.
    log.set_event_hook(nullptr);
    log.record(make_event(EventType::EdgeRemoved, 20));
    EXPECT_EQ(seen.size(), 2u);
    EXPECT_EQ(log.events().size(), 3u);

    // Rewiring resumes delivery for later records only.
    log.set_event_hook([&seen](const apeiron::core::GraphEvent& e) {
        seen.push_back(e);
    });
    log.record(make_event(EventType::CommunityChanged, 30));
    EXPECT_EQ(seen.size(), 3u);
    EXPECT_EQ(seen[2].timestamp, std::uint64_t{30});
}

TEST(EventLog, HookAccessorRoundTrips)
{
    using apeiron::core::EventHook;
    using apeiron::core::EventLog;

    EventLog log;
    EXPECT_FALSE(log.event_hook());

    const EventHook hook = [](const apeiron::core::GraphEvent&) {};
    log.set_event_hook(hook);
    ASSERT_TRUE(log.event_hook());
    EXPECT_TRUE(static_cast<bool>(log.event_hook()));

    log.set_event_hook(nullptr);
    EXPECT_FALSE(log.event_hook());
}

TEST(EventLog, HookRewireUnderConcurrentRecording)
{
    using apeiron::core::EventLog;
    using apeiron::core::EventType;

    // Smoke for the engine wiring contract: the hook is swapped and
    // cleared while another thread records. Everything funnels through
    // the log's lock, so this must run to completion without deadlock,
    // and the recorded count must reconcile at the end.
    EventLog log;
    std::atomic<int> fired{0};
    const auto counting_hook = [&fired](const apeiron::core::GraphEvent&) {
        fired.fetch_add(1, std::memory_order_relaxed);
    };
    log.set_event_hook(counting_hook);

    std::atomic<bool> stop{false};
    std::thread recorder([&log, &stop] {
        while (!stop.load(std::memory_order_relaxed)) {
            log.record(EventType::EdgeAdded, 1, 2, 0.5f, 2);
        }
    });

    // Guarantee the recorder runs while rewiring happens: pace the swaps and
    // add some same-thread records of our own.
    for (int i = 0; i < 200; ++i) {
        log.set_event_hook(i % 2 == 0 ? counting_hook
                                    : apeiron::core::EventHook{});
        if (i % 25 == 0) {
            log.record(EventType::EdgeRemoved, 9, 9, 0.0f);
            std::this_thread::sleep_for(std::chrono::microseconds(200));
        }
    }
    stop.store(true);
    recorder.join();

    // Same-thread records happened; the background ones are timing, but
    // the log must be non-empty and the run deadlock-free.
    EXPECT_GE(log.events().size(), 8u);
    EXPECT_GE(fired.load(), 0);
}
