#pragma once

// ============================================================================
// Metrics.hpp — operational signals (spec v1.1, Operational signals)
// ============================================================================
//
// A process-wide registry of the spec's operational signals: counters,
// gauges and histograms, each with a fixed set of label keys. Label values
// are short identifiers (letters, digits, '_', '-', '.'; at most 40; at
// least one letter), so an individual id (a row, a node, a path) cannot
// become a label: "Keep individual IDs out of metric labels". A refused
// record changes nothing and is counted in dropped().
//
// The built-in sink writes JSON Lines (one object per series), tagged
// with the process's short run id: "A built-in JSON Lines sink suffices
// for local use". The CLI appends them at exit when
// observability.metrics_path is set.
//
// ============================================================================

#include <cstdint>
#include <filesystem>
#include <initializer_list>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace apeiron::core {

enum class MetricKind : uint8_t { Counter, Gauge, Histogram };

/// One signal of the catalogue.
struct MetricSpec {
    std::string_view name;
    MetricKind kind;
    std::vector<std::string_view> labels;  ///< Label keys, in order
    std::string_view help;
};

/// The catalogue (spec, Operational signals table).
[[nodiscard]] const std::vector<MetricSpec>& metric_catalogue();

/// Upper bounds of the histogram buckets, in seconds (+inf implied).
[[nodiscard]] const std::vector<double>& metric_buckets();

using MetricLabels = std::initializer_list<std::pair<std::string_view, std::string_view>>;

/// Whether `value` may be a label value (see the header comment).
[[nodiscard]] bool metric_label_ok(std::string_view value) noexcept;

/// Record into the registry. Each returns false, and records nothing, for
/// a name outside the catalogue, a wrong kind, label keys other than the
/// signal's (in its order) or a label value metric_label_ok refuses.
bool metric_count(std::string_view name, MetricLabels labels, uint64_t delta = 1);
bool metric_set(std::string_view name, MetricLabels labels, double value);
bool metric_observe(std::string_view name, MetricLabels labels, double seconds);

/// The process's short run id (8 hex digits, fixed for the process).
[[nodiscard]] const std::string& metric_run_id();

/// Records refused since the last reset.
[[nodiscard]] uint64_t metric_dropped();

/// Every series as JSON Lines, sorted by name then labels:
///   {"run":"…","metric":"…","kind":"counter","labels":{…},"value":N}
///   {"run":"…","metric":"…","kind":"histogram","labels":{…},"count":N,
///    "sum":S,"buckets":[[le,cumulative],…,[null,count]]}
/// A gauge's value is its last set. Empty when nothing was recorded.
[[nodiscard]] std::string metrics_jsonl();

/// Append metrics_jsonl() to `path` (created if absent). False on an I/O
/// failure; nothing to write is a success.
bool write_metrics_jsonl(const std::filesystem::path& path);

/// The value of one counter series (0 when absent); for tests and tools.
[[nodiscard]] uint64_t metric_counter(std::string_view name, MetricLabels labels);

/// The observation count of one histogram series (0 when absent).
[[nodiscard]] uint64_t metric_histogram_count(std::string_view name, MetricLabels labels);

/// Forget every series and the dropped count (tests).
void metrics_reset();

/// RAII timer: observes the elapsed seconds into a histogram on scope exit,
/// with the labels as they stand then (set_label changes one).
class MetricTimer {
public:
    MetricTimer(std::string_view name, std::vector<std::pair<std::string, std::string>> labels);
    ~MetricTimer();
    MetricTimer(const MetricTimer&) = delete;
    MetricTimer& operator=(const MetricTimer&) = delete;
    void set_label(std::string_view key, std::string value);
    void cancel() noexcept { cancelled_ = true; }

private:
    std::string name_;
    std::vector<std::pair<std::string, std::string>> labels_;
    int64_t start_ns_;
    bool cancelled_ = false;
};

}  // namespace apeiron::core
