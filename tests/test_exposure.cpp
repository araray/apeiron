// Spec Part 18, "Feedback with an exposure record".
#include "apeiron/systems/Exposure.hpp"
#include "test_helpers.hpp"

#include <gtest/gtest.h>

#include <filesystem>
#include <fstream>

using namespace apeiron;
using namespace apeiron::systems;
using apeiron::test::TempFile;

namespace {

std::string key(char c) { return std::string("passage:") + std::string(64, c); }

ExposureShown showing(const std::string& id, const std::string& task) {
    ExposureShown s;
    s.id = id;
    s.operation = "op." + id;
    s.replay = "replay:" + std::string(64, 'f');
    s.task = task;
    s.fingerprint = "sha256:" + std::string(64, '0');
    s.branch = "base";
    s.policy = "aprn.pack/1 (deterministic)";
    s.at = "2026-12-19T00:00:00Z";
    s.items = {{key('a'), 0, 1.0, "support"}, {key('b'), 1, 1.0, "context"}};
    s.skipped = {key('c')};
    return s;
}

ExposureOutcome outcome(const std::string& exposure, const std::string& passage, const std::string& action,
                        const std::string& result, OutcomeSource src = OutcomeSource::Independent) {
    ExposureOutcome o;
    o.exposure = exposure;
    o.passage = passage;
    o.action = action;
    o.result = result;
    o.task_version = "v1";
    o.source = src;
    o.at = "2026-12-19T00:01:00Z";
    return o;
}

}  // namespace

TEST(ExposureLog, ShowingsAndOutcomesRoundTripAndSummarizePerPassage) {
    TempFile arena;
    std::filesystem::remove(ExposureLog::path_for(arena.path()));
    auto log = ExposureLog::load(arena.path());
    ASSERT_TRUE(log.has_value()) << log.error();
    EXPECT_TRUE(log->shown().empty()) << "a missing log is empty";
    ASSERT_TRUE(log->record_shown(showing("exposure:1", "t1")).has_value());
    auto second = showing("exposure:2", "t1");
    std::swap(second.items[0].passage, second.items[1].passage);  // b first, then a
    ASSERT_TRUE(log->record_shown(second).has_value());
    ASSERT_TRUE(log->record_outcome(outcome("exposure:1", key('a'), "used", "pass")).has_value());
    ASSERT_TRUE(log->record_outcome(outcome("exposure:1", key('b'), "ignored", "none")).has_value());
    ASSERT_TRUE(log->record_outcome(outcome("exposure:2", key('a'), "cited", "pass", OutcomeSource::Assertion)).has_value());
    ASSERT_TRUE(log->record_outcome(outcome("exposure:1", key('c'), "opened", "fail")).has_value())
        << "a skipped alternative can be acted on";
    ASSERT_TRUE(log->record_outcome(outcome("exposure:2", "", "used", "none")).has_value()) << "the packet as a whole";
    // Reloaded from disk, the same.
    auto again = ExposureLog::load(arena.path());
    ASSERT_TRUE(again.has_value()) << again.error();
    ASSERT_EQ(again->shown().size(), 2u);
    ASSERT_EQ(again->outcomes().size(), 5u);
    EXPECT_EQ(again->shown()[0].skipped, (std::vector<std::string>{key('c')}));
    EXPECT_DOUBLE_EQ(*again->shown()[0].items[0].probability, 1.0);
    EXPECT_EQ(again->outcomes()[2].source, OutcomeSource::Assertion);
    EXPECT_TRUE(again->outcomes()[4].passage.empty());
    const auto sum = again->summarize();
    ASSERT_EQ(sum.size(), 3u);
    EXPECT_EQ(sum[0].passage, key('a'));
    EXPECT_EQ(sum[0].shown, 2u);
    EXPECT_DOUBLE_EQ(sum[0].mean_position, 0.5);
    EXPECT_EQ(sum[0].independent_pass, 1u);
    EXPECT_EQ(sum[0].assertions, 1u) << "a model's assertion is no independent outcome";
    EXPECT_EQ(sum[0].actions.at("used"), 1u);
    EXPECT_EQ(sum[0].actions.at("cited"), 1u);
    EXPECT_EQ(sum[1].independent_none, 1u) << "null outcomes are kept";
    EXPECT_EQ(sum[2].passage, key('c'));
    EXPECT_EQ(sum[2].shown, 0u);
    EXPECT_EQ(sum[2].skipped, 2u);
    EXPECT_EQ(sum[2].independent_fail, 1u);
    std::filesystem::remove(ExposureLog::path_for(arena.path()));
}

TEST(ExposureLog, OutcomesMustAnswerARecordedShowing) {
    TempFile arena;
    std::filesystem::remove(ExposureLog::path_for(arena.path()));
    auto log = ExposureLog::load(arena.path());
    ASSERT_TRUE(log.has_value());
    ASSERT_TRUE(log->record_shown(showing("exposure:1", "t1")).has_value());
    EXPECT_FALSE(log->record_shown(showing("exposure:1", "t1")).has_value()) << "an id is recorded once";
    EXPECT_FALSE(log->record_shown(showing("", "t1")).has_value());
    EXPECT_FALSE(log->record_outcome(outcome("exposure:9", key('a'), "used", "pass")).has_value());
    EXPECT_FALSE(log->record_outcome(outcome("exposure:1", key('z'), "used", "pass")).has_value())
        << "a passage neither shown nor skipped";
    EXPECT_FALSE(log->record_outcome(outcome("exposure:1", key('a'), "liked", "pass")).has_value());
    EXPECT_FALSE(log->record_outcome(outcome("exposure:1", key('a'), "used", "maybe")).has_value());
    EXPECT_TRUE(log->outcomes().empty()) << "a refused outcome is not written";
    auto again = ExposureLog::load(arena.path());
    EXPECT_TRUE(again->outcomes().empty());
    // A line that does not parse is an error, not a guess.
    std::ofstream(ExposureLog::path_for(arena.path()), std::ios::app) << "{\"kind\":\"shown\"}\n";
    EXPECT_FALSE(ExposureLog::load(arena.path()).has_value());
    std::filesystem::remove(ExposureLog::path_for(arena.path()));
}

TEST(ExposureLog, ForgettingATaskRemovesItsShowingsAndTheirOutcomesOnly) {
    TempFile arena;
    std::filesystem::remove(ExposureLog::path_for(arena.path()));
    auto log = ExposureLog::load(arena.path());
    ASSERT_TRUE(log->record_shown(showing("exposure:1", "secret")).has_value());
    ASSERT_TRUE(log->record_shown(showing("exposure:2", "kept")).has_value());
    ASSERT_TRUE(log->record_outcome(outcome("exposure:1", key('a'), "used", "pass")).has_value());
    ASSERT_TRUE(log->record_outcome(outcome("exposure:2", key('a'), "used", "fail")).has_value());
    auto n = log->forget_task("secret");
    ASSERT_TRUE(n.has_value()) << n.error();
    EXPECT_EQ(*n, 1u);
    EXPECT_EQ(*log->forget_task("nothing"), 0u);
    auto again = ExposureLog::load(arena.path());
    ASSERT_TRUE(again.has_value());
    ASSERT_EQ(again->shown().size(), 1u);
    EXPECT_EQ(again->shown()[0].task, "kept");
    ASSERT_EQ(again->outcomes().size(), 1u);
    EXPECT_EQ(again->outcomes()[0].exposure, "exposure:2");
    std::ifstream in(ExposureLog::path_for(arena.path()));
    const std::string text((std::istreambuf_iterator<char>(in)), {});
    EXPECT_EQ(text.find("secret"), std::string::npos) << "nothing of the task remains on disk";
    std::filesystem::remove(ExposureLog::path_for(arena.path()));
}
