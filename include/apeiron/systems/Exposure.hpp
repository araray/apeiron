#pragma once
// Spec Part 18, "Feedback with an exposure record": store what the agent
// was shown (each passage, its position and selection probability, and the
// alternatives it was not shown), then what it did and what independently
// happened. Null outcomes and skipped alternatives are kept; a model's own
// assertion is recorded as such and is no independent source. The log is
// its own store beside the arena: nothing in it becomes evidence, memory
// or a relation, and a task's records can be forgotten.
#include <cstdint>
#include <expected>
#include <filesystem>
#include <map>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace apeiron::systems {

inline constexpr std::string_view kExposureFormat = "aprn/exposure/1";

struct ExposedItem {
    std::string passage;               ///< passage:<hex>
    uint32_t position = 0;             ///< 0-based, as shown
    std::optional<double> probability; ///< Selection probability, when known
    std::string role;                  ///< support, counter or context
};

/// One showing: a packet as the agent received it.
struct ExposureShown {
    std::string id;                    ///< exposure:<hex>, unique per showing
    std::string operation;             ///< The statement's operation ID
    std::string replay;                ///< The packet's replay ID
    std::string task;                  ///< Host task, empty when none
    std::string fingerprint;           ///< The query fingerprint
    std::string branch;
    std::string policy;                ///< How items were chosen (e.g. the recipe)
    std::string at;
    std::vector<ExposedItem> items;
    std::vector<std::string> skipped;  ///< Alternatives considered and not shown
};

enum class OutcomeSource : uint8_t { Independent, Assertion };
[[nodiscard]] const char* outcome_source_name(OutcomeSource s) noexcept;
[[nodiscard]] std::optional<OutcomeSource> parse_outcome_source(std::string_view s) noexcept;

/// What followed a showing: an action on one passage (or on the packet as
/// a whole, passage empty) and its result. result "none" is a null outcome.
struct ExposureOutcome {
    std::string exposure;              ///< The showing it answers
    std::string passage;               ///< Empty: the packet as a whole
    std::string action;                ///< used, cited, ignored or opened
    std::string result;                ///< pass, fail or none
    std::string task_version;
    OutcomeSource source = OutcomeSource::Independent;
    std::string at;
};

/// Per passage, over every showing and outcome.
struct ExposureSummary {
    std::string passage;
    uint64_t shown = 0;                ///< Times it was in a packet
    uint64_t skipped = 0;              ///< Times it was an alternative not shown
    double mean_position = 0.0;        ///< Over its showings
    std::map<std::string, uint64_t> actions;
    uint64_t independent_pass = 0, independent_fail = 0, independent_none = 0;
    uint64_t assertions = 0;           ///< Outcomes from model assertions (no new source)
};

class ExposureLog {
public:
    /// `<arena>.exposures.jsonl`.
    [[nodiscard]] static std::filesystem::path path_for(const std::filesystem::path& arena);

    /// The log of `arena`; a missing file is an empty log. A line that does
    /// not parse, or a file of another format, is an error.
    [[nodiscard]] static std::expected<ExposureLog, std::string> load(const std::filesystem::path& arena);

    [[nodiscard]] const std::vector<ExposureShown>& shown() const noexcept { return shown_; }
    [[nodiscard]] const std::vector<ExposureOutcome>& outcomes() const noexcept { return outcomes_; }
    [[nodiscard]] const ExposureShown* find(std::string_view id) const noexcept;

    /// Append a showing; its id must be new.
    [[nodiscard]] std::expected<void, std::string> record_shown(const ExposureShown& s);

    /// Append an outcome. The showing must exist; a passage must be one it
    /// showed or skipped; action and result must be known values.
    [[nodiscard]] std::expected<void, std::string> record_outcome(const ExposureOutcome& o);

    /// Remove every showing of `task` and the outcomes that answer them;
    /// the file is rewritten whole. Returns the showings removed.
    [[nodiscard]] std::expected<uint64_t, std::string> forget_task(std::string_view task);

    /// Per passage, ascending passage.
    [[nodiscard]] std::vector<ExposureSummary> summarize() const;

private:
    std::filesystem::path path_;
    std::vector<ExposureShown> shown_;
    std::vector<ExposureOutcome> outcomes_;
    [[nodiscard]] std::expected<void, std::string> append(const std::string& line);
    [[nodiscard]] std::expected<void, std::string> rewrite();
};

[[nodiscard]] std::string exposure_shown_json(const ExposureShown& s);
[[nodiscard]] std::string exposure_outcome_json(const ExposureOutcome& o);

}  // namespace apeiron::systems
