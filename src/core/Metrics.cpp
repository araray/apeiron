// ============================================================================
// Metrics.cpp — operational signals registry and JSON Lines sink
// ============================================================================

#include "apeiron/core/Metrics.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <fstream>
#include <map>
#include <mutex>
#include <random>

namespace apeiron::core {

namespace {

struct Series {
    MetricKind kind = MetricKind::Counter;
    uint64_t count = 0;   // counter value, or histogram observations
    double value = 0.0;   // gauge value, or histogram sum
    std::vector<uint64_t> buckets;  // histogram: per bucket (not cumulative), +inf last
};

using Key = std::pair<std::string, std::vector<std::pair<std::string, std::string>>>;

struct Registry {
    std::mutex mu;
    std::map<Key, Series> series;
    uint64_t dropped = 0;
};

// Never destroyed (like the catalogue, the buckets and the run id): the
// CLI writes the sink from an atexit handler, which may run after static
// destructors registered later than it.
Registry& registry() {
    static Registry* r = new Registry;
    return *r;
}

const MetricSpec* find_spec(std::string_view name) {
    for (const auto& s : metric_catalogue())
        if (s.name == name) return &s;
    return nullptr;
}

template <class Labels>
bool admit(std::string_view name, MetricKind kind, const Labels& labels, Key& key) {
    const MetricSpec* spec = find_spec(name);
    if (spec == nullptr || spec->kind != kind || labels.size() != spec->labels.size()) return false;
    key.first = std::string(name);
    std::size_t i = 0;
    for (const auto& [k, v] : labels) {
        if (k != spec->labels[i++] || !metric_label_ok(v)) return false;
        key.second.emplace_back(std::string(k), std::string(v));
    }
    return true;
}

template <class Labels, class Apply>
bool record(std::string_view name, MetricKind kind, const Labels& labels, Apply apply) {
    Key key;
    const bool ok = admit(name, kind, labels, key);
    auto& r = registry();
    std::lock_guard lock(r.mu);
    if (!ok) {
        ++r.dropped;
        return false;
    }
    Series& s = r.series[key];
    s.kind = kind;
    apply(s);
    return true;
}

void json_string(std::string& out, std::string_view s) {
    out += '"';
    for (const char c : s) {
        if (c == '"' || c == '\\') out += '\\';
        out += c;
    }
    out += '"';
}

std::string json_double(double v) {
    char buf[32];
    std::snprintf(buf, sizeof(buf), "%.9g", v);
    return buf;
}

const char* kind_name(MetricKind k) {
    switch (k) {
    case MetricKind::Counter: return "counter";
    case MetricKind::Gauge: return "gauge";
    case MetricKind::Histogram: return "histogram";
    }
    return "counter";
}

int64_t now_ns() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
               std::chrono::steady_clock::now().time_since_epoch())
        .count();
}

}  // namespace

const std::vector<MetricSpec>& metric_catalogue() {
    static const std::vector<MetricSpec>& c = *new std::vector<MetricSpec>{
        {"aprn_query_seconds", MetricKind::Histogram, {"operation", "mode", "status"},
         "Separate retrieval from full graph initialization"},
        {"aprn_candidates_total", MetricKind::Counter, {"stage", "disposition"},
         "Find recall lost to filtering or budget"},
        {"aprn_pinned_bytes", MetricKind::Gauge, {"owner"},
         "Identify slow consumers retaining retired snapshots"},
        {"aprn_projection_build_seconds", MetricKind::Histogram, {"recipe"},
         "Check amortization and invalidation"},
        {"aprn_proposal_decisions_total", MetricKind::Counter, {"reason"},
         "Distinguish duplicate, stale, quota and reviewed outcomes"},
        {"aprn_flow_failures_total", MetricKind::Counter, {"reason"},
         "Surface conditioning and nonfinite output"},
        {"aprn_topology_stops_total", MetricKind::Counter, {"reason", "mode"},
         "Detect silently shrinking analytic coverage"},
        {"aprn_publish_total", MetricKind::Counter, {"outcome"},
         "Separate confirmed, uncertain and rejected publication"},
    };
    return c;
}

const std::vector<double>& metric_buckets() {
    static const std::vector<double>& b = *new std::vector<double>{0.001, 0.005, 0.01, 0.05, 0.1, 0.5, 1.0, 5.0, 10.0, 60.0};
    return b;
}

bool metric_label_ok(std::string_view v) noexcept {
    if (v.empty() || v.size() > 40) return false;
    bool letter = false;
    for (const char c : v) {
        const bool alpha = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z');
        const bool digit = c >= '0' && c <= '9';
        if (!alpha && !digit && c != '_' && c != '-' && c != '.') return false;
        letter = letter || alpha;
    }
    return letter;
}

bool metric_count(std::string_view name, MetricLabels labels, uint64_t delta) {
    return record(name, MetricKind::Counter, labels, [&](Series& s) { s.count += delta; });
}

bool metric_set(std::string_view name, MetricLabels labels, double value) {
    return record(name, MetricKind::Gauge, labels, [&](Series& s) { s.value = value; });
}

namespace {
template <class Labels>
bool observe_impl(std::string_view name, const Labels& labels, double seconds) {
    return record(name, MetricKind::Histogram, labels, [&](Series& s) {
        const auto& b = metric_buckets();
        if (s.buckets.empty()) s.buckets.assign(b.size() + 1, 0);
        const auto at = std::lower_bound(b.begin(), b.end(), seconds) - b.begin();
        ++s.buckets[static_cast<std::size_t>(at)];
        ++s.count;
        s.value += seconds;
    });
}
}  // namespace

bool metric_observe(std::string_view name, MetricLabels labels, double seconds) {
    return observe_impl(name, labels, seconds);
}

const std::string& metric_run_id() {
    static const std::string& id = *[] {
        std::random_device rd;
        char buf[16];
        std::snprintf(buf, sizeof(buf), "%08x", static_cast<unsigned>(rd()));
        return new std::string(buf);
    }();
    return id;
}

uint64_t metric_dropped() {
    auto& r = registry();
    std::lock_guard lock(r.mu);
    return r.dropped;
}

std::string metrics_jsonl() {
    auto& r = registry();
    std::lock_guard lock(r.mu);
    std::string out;
    for (const auto& [key, s] : r.series) {
        out += "{\"run\":";
        json_string(out, metric_run_id());
        out += ",\"metric\":";
        json_string(out, key.first);
        out += ",\"kind\":\"";
        out += kind_name(s.kind);
        out += "\",\"labels\":{";
        for (std::size_t i = 0; i < key.second.size(); ++i) {
            if (i) out += ',';
            json_string(out, key.second[i].first);
            out += ':';
            json_string(out, key.second[i].second);
        }
        out += '}';
        if (s.kind == MetricKind::Counter) {
            out += ",\"value\":" + std::to_string(s.count);
        } else if (s.kind == MetricKind::Gauge) {
            out += ",\"value\":" + json_double(s.value);
        } else {
            out += ",\"count\":" + std::to_string(s.count) + ",\"sum\":" + json_double(s.value) + ",\"buckets\":[";
            uint64_t cum = 0;
            const auto& b = metric_buckets();
            for (std::size_t i = 0; i < s.buckets.size(); ++i) {
                cum += s.buckets[i];
                if (i) out += ',';
                out += '[' + (i < b.size() ? json_double(b[i]) : std::string("null")) + ',' + std::to_string(cum) + ']';
            }
            out += ']';
        }
        out += "}\n";
    }
    return out;
}

bool write_metrics_jsonl(const std::filesystem::path& path) {
    const std::string lines = metrics_jsonl();
    if (lines.empty()) return true;
    std::ofstream f(path, std::ios::app | std::ios::binary);
    if (!f) return false;
    f << lines;
    return static_cast<bool>(f.flush());
}

namespace {
template <class Labels>
const Series* find_series(std::string_view name, MetricKind kind, const Labels& labels, Key& key) {
    if (!admit(name, kind, labels, key)) return nullptr;
    const auto it = registry().series.find(key);
    return it == registry().series.end() ? nullptr : &it->second;
}
}  // namespace

uint64_t metric_counter(std::string_view name, MetricLabels labels) {
    auto& r = registry();
    std::lock_guard lock(r.mu);
    Key key;
    const Series* s = find_series(name, MetricKind::Counter, labels, key);
    return s ? s->count : 0;
}

uint64_t metric_histogram_count(std::string_view name, MetricLabels labels) {
    auto& r = registry();
    std::lock_guard lock(r.mu);
    Key key;
    const Series* s = find_series(name, MetricKind::Histogram, labels, key);
    return s ? s->count : 0;
}

void metrics_reset() {
    auto& r = registry();
    std::lock_guard lock(r.mu);
    r.series.clear();
    r.dropped = 0;
}

MetricTimer::MetricTimer(std::string_view name, std::vector<std::pair<std::string, std::string>> labels)
    : name_(name), labels_(std::move(labels)), start_ns_(now_ns()) {}

void MetricTimer::set_label(std::string_view key, std::string value) {
    for (auto& [k, v] : labels_)
        if (k == key) v = std::move(value);
}

MetricTimer::~MetricTimer() {
    if (cancelled_) return;
    const double seconds = static_cast<double>(now_ns() - start_ns_) / 1e9;
    std::vector<std::pair<std::string_view, std::string_view>> view;
    view.reserve(labels_.size());
    for (const auto& [k, v] : labels_) view.emplace_back(k, v);
    (void)observe_impl(name_, view, seconds);
}

}  // namespace apeiron::core
