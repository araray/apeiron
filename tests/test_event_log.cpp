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
