#pragma once

// ============================================================================
// Trace.hpp — run-scoped trace tree and log rotation (spec v1.1,
// Operational signals)
// ============================================================================
//
// "Use a short run ID and a trace tree spanning extraction, embedding,
// index search, filtering, fusion, graph build, scoring, validation,
// publication and formatting. Structured logs contain duration, resource
// counters, status, profile version and safe identifiers. Omit raw text,
// queries, provider command arguments and document paths by default."
//
// A TraceSpan names one stage from a fixed list and nests under the span
// open on its thread. It carries only numbers (counters) and identifiers
// (status, profile: the metric label rule), so no text, query, argument or
// path can reach the log. When a sink is set, each finished span is
// appended as one JSON line, tagged with the metrics run id:
//
//   {"run":"…","span":7,"parent":3,"stage":"embedding","seconds":0.0123,
//    "status":"ok","profile":"stub-128","counters":{"chunks":40}}
//
// Without a sink a span costs a clock read and nothing is kept.
//
// Rotation: a file past max_bytes is renamed to path.1 (path.1 to path.2,
// and so on) and the oldest beyond `retain` is removed, before a write.
//
// ============================================================================

#include <cstdint>
#include <filesystem>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace apeiron::core {

enum class TraceStage : uint8_t {
    Statement,    ///< One query statement (the root of its stages)
    Ingest,       ///< One ingest run (the root of its stages)
    Extraction,
    Embedding,
    IndexSearch,
    Filtering,
    Fusion,
    GraphBuild,
    Scoring,
    Validation,
    Publication,
    Formatting,
    Open,         ///< Opening an arena session (the root of its stages)
    Mapping,      ///< Mapping the arena file
};

[[nodiscard]] const char* trace_stage_name(TraceStage s) noexcept;

/// Size and retention of a rotated log file. max_bytes 0 = never rotate.
struct LogRotation {
    uint64_t max_bytes = 10ull << 20;
    uint32_t retain = 3;  ///< Rotated files kept beside the live one
};

/// Rotate `path` if appending `incoming` bytes would pass max_bytes.
/// Returns false on a rename failure (the write then goes to the live file).
bool rotate_if_needed(const std::filesystem::path& path, uint64_t incoming, const LogRotation& rotation);

/// Append `lines` to `path`, rotating first as needed. False on I/O failure.
bool append_rotated(const std::filesystem::path& path, std::string_view lines, const LogRotation& rotation);

/// Send finished spans to `path` (empty = keep none). Process-wide.
void set_trace_sink(const std::filesystem::path& path, LogRotation rotation = {});

/// Whether a trace sink is set.
[[nodiscard]] bool trace_enabled() noexcept;

/// The profile version spans carry (an identifier, e.g. an encoder profile;
/// refused unless it passes metric_label_ok). Empty = none.
bool set_trace_profile(std::string_view profile);

/// For tests without a sink: keep finished span lines in memory instead.
void trace_capture(bool on);
[[nodiscard]] std::vector<std::string> trace_captured();
void trace_reset();

class TraceSpan {
public:
    explicit TraceSpan(TraceStage stage);
    ~TraceSpan();
    TraceSpan(const TraceSpan&) = delete;
    TraceSpan& operator=(const TraceSpan&) = delete;

    /// A counter (resource count, rows, candidates). Keys are identifiers.
    void count(std::string_view key, uint64_t value);
    /// The outcome, an identifier ("ok" by default).
    void status(std::string_view value);
    /// Finish now (otherwise at scope exit). Idempotent.
    void end();
    [[nodiscard]] uint64_t id() const noexcept { return id_; }

private:
    TraceStage stage_;
    uint64_t id_ = 0;
    uint64_t parent_ = 0;
    int64_t start_ns_ = 0;
    bool live_ = false;
    std::string status_ = "ok";
    std::vector<std::pair<std::string, uint64_t>> counters_;
};

}  // namespace apeiron::core
