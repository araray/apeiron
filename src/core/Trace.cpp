// ============================================================================
// Trace.cpp — trace spans, the JSON Lines trace sink and log rotation
// ============================================================================

#include "apeiron/core/Trace.hpp"

#include "apeiron/core/Metrics.hpp"

#include <atomic>
#include <chrono>
#include <cstdio>
#include <fstream>
#include <mutex>

namespace apeiron::core {

namespace {

struct Sink {
    std::mutex mu;
    std::filesystem::path path;
    LogRotation rotation;
    bool capture = false;
    std::vector<std::string> captured;
    std::string profile;
};

// Never destroyed: spans may end from atexit-time code.
Sink& sink() {
    static Sink* s = new Sink;
    return *s;
}

std::atomic<bool> g_enabled{false};
std::atomic<uint64_t> g_next_span{1};
thread_local std::vector<uint64_t> t_open;  // ids of the spans open on this thread

int64_t now_ns() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
               std::chrono::steady_clock::now().time_since_epoch())
        .count();
}

std::string seconds_text(double v) {
    char buf[32];
    std::snprintf(buf, sizeof(buf), "%.9g", v);
    return buf;
}

std::filesystem::path numbered(const std::filesystem::path& p, uint32_t n) {
    return std::filesystem::path(p.string() + "." + std::to_string(n));
}

}  // namespace

const char* trace_stage_name(TraceStage s) noexcept {
    switch (s) {
    case TraceStage::Statement: return "statement";
    case TraceStage::Ingest: return "ingest";
    case TraceStage::Extraction: return "extraction";
    case TraceStage::Embedding: return "embedding";
    case TraceStage::IndexSearch: return "index_search";
    case TraceStage::Filtering: return "filtering";
    case TraceStage::Fusion: return "fusion";
    case TraceStage::GraphBuild: return "graph_build";
    case TraceStage::Scoring: return "scoring";
    case TraceStage::Validation: return "validation";
    case TraceStage::Publication: return "publication";
    case TraceStage::Formatting: return "formatting";
    case TraceStage::Open: return "open";
    case TraceStage::Mapping: return "mapping";
    }
    return "statement";
}

bool rotate_if_needed(const std::filesystem::path& path, uint64_t incoming, const LogRotation& rotation) {
    if (rotation.max_bytes == 0) return true;
    std::error_code ec;
    const auto size = std::filesystem::file_size(path, ec);
    if (ec || size == 0 || size + incoming <= rotation.max_bytes) return true;
    if (rotation.retain == 0) return std::filesystem::remove(path, ec) || !ec;
    // Each rename replaces its target, so the oldest file drops off.
    for (uint32_t n = rotation.retain; n > 1; --n) {
        if (std::filesystem::exists(numbered(path, n - 1), ec)) {
            std::filesystem::rename(numbered(path, n - 1), numbered(path, n), ec);
            if (ec) return false;
        }
    }
    std::filesystem::rename(path, numbered(path, 1), ec);
    return !ec;
}

bool append_rotated(const std::filesystem::path& path, std::string_view lines, const LogRotation& rotation) {
    if (lines.empty()) return true;
    (void)rotate_if_needed(path, lines.size(), rotation);
    std::ofstream f(path, std::ios::app | std::ios::binary);
    if (!f) return false;
    f << lines;
    return static_cast<bool>(f.flush());
}

void set_trace_sink(const std::filesystem::path& path, LogRotation rotation) {
    auto& s = sink();
    std::lock_guard lock(s.mu);
    s.path = path;
    s.rotation = rotation;
    g_enabled.store(!path.empty() || s.capture);
}

bool trace_enabled() noexcept { return g_enabled.load(std::memory_order_relaxed); }

bool set_trace_profile(std::string_view profile) {
    if (!profile.empty() && !metric_label_ok(profile)) return false;
    auto& s = sink();
    std::lock_guard lock(s.mu);
    s.profile = std::string(profile);
    return true;
}

void trace_capture(bool on) {
    auto& s = sink();
    std::lock_guard lock(s.mu);
    s.capture = on;
    g_enabled.store(!s.path.empty() || on);
}

std::vector<std::string> trace_captured() {
    auto& s = sink();
    std::lock_guard lock(s.mu);
    return s.captured;
}

void trace_reset() {
    auto& s = sink();
    std::lock_guard lock(s.mu);
    s.captured.clear();
    s.profile.clear();
}

TraceSpan::TraceSpan(TraceStage stage) : stage_(stage) {
    if (!trace_enabled()) return;
    live_ = true;
    id_ = g_next_span.fetch_add(1);
    parent_ = t_open.empty() ? 0 : t_open.back();
    t_open.push_back(id_);
    start_ns_ = now_ns();
}

TraceSpan::~TraceSpan() { end(); }

void TraceSpan::count(std::string_view key, uint64_t value) {
    if (!live_ || !metric_label_ok(key)) return;
    for (auto& [k, v] : counters_)
        if (k == key) {
            v = value;
            return;
        }
    counters_.emplace_back(std::string(key), value);
}

void TraceSpan::status(std::string_view value) {
    if (live_ && metric_label_ok(value)) status_ = std::string(value);
}

void TraceSpan::end() {
    if (!live_) return;
    live_ = false;
    const double seconds = static_cast<double>(now_ns() - start_ns_) / 1e9;
    // Close this span (and any child left open on this thread above it).
    while (!t_open.empty()) {
        const uint64_t top = t_open.back();
        t_open.pop_back();
        if (top == id_) break;
    }
    auto& s = sink();
    std::string line = "{\"run\":\"" + metric_run_id() + "\",\"span\":" + std::to_string(id_) + ",\"parent\":" +
                       (parent_ ? std::to_string(parent_) : std::string("null")) + ",\"stage\":\"" +
                       trace_stage_name(stage_) + "\",\"seconds\":" + seconds_text(seconds) + ",\"status\":\"" +
                       status_ + "\"";
    std::lock_guard lock(s.mu);
    if (!s.profile.empty()) line += ",\"profile\":\"" + s.profile + "\"";
    line += ",\"counters\":{";
    for (std::size_t i = 0; i < counters_.size(); ++i) {
        if (i) line += ',';
        line += "\"" + counters_[i].first + "\":" + std::to_string(counters_[i].second);
    }
    line += "}}\n";
    if (s.capture) s.captured.push_back(line.substr(0, line.size() - 1));
    if (!s.path.empty()) (void)append_rotated(s.path, line, s.rotation);
}

}  // namespace apeiron::core
