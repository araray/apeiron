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
