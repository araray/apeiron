#include "apeiron/systems/Exposure.hpp"
#include "apeiron/util/Json.hpp"
#include <confy/Value.hpp>
#include <algorithm>
#include <cerrno>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <set>
#include <stdexcept>
#include <unistd.h>

namespace apeiron::systems {

namespace {

const std::set<std::string, std::less<>> kActions{"used", "cited", "ignored", "opened"};
const std::set<std::string, std::less<>> kResults{"pass", "fail", "none"};

std::string str_of(const confy::Value& v, const char* k) {
    return v.contains(k) && v[k].is_string() ? v[k].get<std::string>() : std::string();
}

}  // namespace

const char* outcome_source_name(OutcomeSource s) noexcept {
    return s == OutcomeSource::Assertion ? "assertion" : "independent";
}

std::optional<OutcomeSource> parse_outcome_source(std::string_view s) noexcept {
    if (s == "independent") return OutcomeSource::Independent;
    if (s == "assertion") return OutcomeSource::Assertion;
    return std::nullopt;
}

std::string exposure_shown_json(const ExposureShown& s) {
    util::JsonWriter w;
    w.begin_object();
    w.key("kind"); w.value("shown");
    w.key("format"); w.value(kExposureFormat);
    w.key("id"); w.value(s.id);
    w.key("operation"); w.value(s.operation);
    w.key("replay"); w.value(s.replay);
    w.key("task"); w.value(s.task);
    w.key("fingerprint"); w.value(s.fingerprint);
    w.key("branch"); w.value(s.branch);
    w.key("policy"); w.value(s.policy);
    w.key("at"); w.value(s.at);
    w.key("items");
    w.begin_array();
    for (const auto& i : s.items) {
        w.begin_object();
        w.key("passage"); w.value(i.passage);
        w.key("position"); w.value(i.position);
        w.key("probability");
        if (i.probability) w.value(*i.probability);
        else w.null_value();
        w.key("role"); w.value(i.role);
        w.end_object();
    }
    w.end_array();
    w.key("skipped");
    w.begin_array();
    for (const auto& k : s.skipped) w.value(k);
    w.end_array();
    w.end_object();
    return w.str();
}

std::string exposure_outcome_json(const ExposureOutcome& o) {
    util::JsonWriter w;
    w.begin_object();
    w.key("kind"); w.value("outcome");
    w.key("format"); w.value(kExposureFormat);
    w.key("exposure"); w.value(o.exposure);
    w.key("passage");
    if (o.passage.empty()) w.null_value();
    else w.value(o.passage);
    w.key("action"); w.value(o.action);
    w.key("result"); w.value(o.result);
    w.key("task_version"); w.value(o.task_version);
    w.key("source"); w.value(outcome_source_name(o.source));
    w.key("at"); w.value(o.at);
    w.end_object();
    return w.str();
}

std::filesystem::path ExposureLog::path_for(const std::filesystem::path& arena) {
    return std::filesystem::path(arena.string() + ".exposures.jsonl");
}

std::expected<ExposureLog, std::string> ExposureLog::load(const std::filesystem::path& arena) {
    ExposureLog log;
    log.path_ = path_for(arena);
    std::ifstream in(log.path_);
    if (!in) {
        if (std::filesystem::exists(log.path_)) return std::unexpected("cannot read " + log.path_.string());
        return log;
    }
    std::string line;
    std::size_t n = 0;
    while (std::getline(in, line)) {
        ++n;
        if (line.empty()) continue;
        try {
            const auto v = confy::Value::parse(line);
            if (str_of(v, "format") != kExposureFormat) throw std::runtime_error("not " + std::string(kExposureFormat));
            const auto kind = str_of(v, "kind");
            if (kind == "shown") {
                ExposureShown s;
                s.id = str_of(v, "id");
                s.operation = str_of(v, "operation");
                s.replay = str_of(v, "replay");
                s.task = str_of(v, "task");
                s.fingerprint = str_of(v, "fingerprint");
                s.branch = str_of(v, "branch");
                s.policy = str_of(v, "policy");
                s.at = str_of(v, "at");
                for (const auto& i : v["items"]) {
                    ExposedItem it;
                    it.passage = str_of(i, "passage");
                    it.position = static_cast<uint32_t>(i["position"].get<uint64_t>());
                    if (!i["probability"].is_null()) it.probability = i["probability"].get<double>();
                    it.role = str_of(i, "role");
                    s.items.push_back(std::move(it));
                }
                for (const auto& k : v["skipped"]) s.skipped.push_back(k.get<std::string>());
                if (s.id.empty()) throw std::runtime_error("a showing without an id");
                log.shown_.push_back(std::move(s));
            } else if (kind == "outcome") {
                ExposureOutcome o;
                o.exposure = str_of(v, "exposure");
                o.passage = str_of(v, "passage");
                o.action = str_of(v, "action");
                o.result = str_of(v, "result");
                o.task_version = str_of(v, "task_version");
                const auto src = parse_outcome_source(str_of(v, "source"));
                if (!src) throw std::runtime_error("an unknown outcome source");
                o.source = *src;
                o.at = str_of(v, "at");
                log.outcomes_.push_back(std::move(o));
            } else {
                throw std::runtime_error("unknown record kind '" + kind + "'");
            }
        } catch (const std::exception& e) {
            return std::unexpected(log.path_.string() + " line " + std::to_string(n) + ": " + e.what());
        }
    }
    return log;
}

const ExposureShown* ExposureLog::find(std::string_view id) const noexcept {
    for (const auto& s : shown_)
        if (s.id == id) return &s;
    return nullptr;
}

std::expected<void, std::string> ExposureLog::append(const std::string& line) {
    const std::string text = line + "\n";
    const int fd = ::open(path_.c_str(), O_WRONLY | O_CREAT | O_APPEND | O_CLOEXEC, 0644);
    if (fd < 0) return std::unexpected("cannot open " + path_.string() + ": " + std::strerror(errno));
    std::size_t off = 0;
    while (off < text.size()) {
        const ssize_t w = ::write(fd, text.data() + off, text.size() - off);
        if (w < 0) {
            if (errno == EINTR) continue;
            const std::string why = std::strerror(errno);
            ::close(fd);
            return std::unexpected("cannot write " + path_.string() + ": " + why);
        }
        off += static_cast<std::size_t>(w);
    }
    const bool synced = ::fsync(fd) == 0;
    ::close(fd);
    if (!synced) return std::unexpected("cannot sync " + path_.string());
    return {};
}

std::expected<void, std::string> ExposureLog::record_shown(const ExposureShown& s) {
    if (s.id.empty()) return std::unexpected("a showing needs an id");
    if (find(s.id)) return std::unexpected("exposure " + s.id + " is already recorded");
    if (auto ok = append(exposure_shown_json(s)); !ok) return ok;
    shown_.push_back(s);
    return {};
}

std::expected<void, std::string> ExposureLog::record_outcome(const ExposureOutcome& o) {
    const auto* s = find(o.exposure);
    if (!s) return std::unexpected("no exposure " + o.exposure + " was recorded");
    if (!kActions.count(o.action)) return std::unexpected("action is used, cited, ignored or opened, not " + o.action);
    if (!kResults.count(o.result)) return std::unexpected("result is pass, fail or none, not " + o.result);
    if (!o.passage.empty()) {
        const bool shown = std::any_of(s->items.begin(), s->items.end(), [&](const ExposedItem& i) { return i.passage == o.passage; });
        const bool skipped = std::find(s->skipped.begin(), s->skipped.end(), o.passage) != s->skipped.end();
        if (!shown && !skipped)
            return std::unexpected("passage " + o.passage + " was neither shown nor skipped in " + o.exposure);
    }
    if (auto ok = append(exposure_outcome_json(o)); !ok) return ok;
    outcomes_.push_back(o);
    return {};
}

std::expected<void, std::string> ExposureLog::rewrite() {
    const auto tmp = std::filesystem::path(path_.string() + ".tmp");
    {
        std::ofstream out(tmp, std::ios::trunc);
        if (!out) return std::unexpected("cannot write " + tmp.string());
        for (const auto& s : shown_) out << exposure_shown_json(s) << "\n";
        for (const auto& o : outcomes_) out << exposure_outcome_json(o) << "\n";
        if (!out) return std::unexpected("cannot write " + tmp.string());
    }
    std::error_code ec;
    std::filesystem::rename(tmp, path_, ec);
    if (ec) return std::unexpected("cannot replace " + path_.string() + ": " + ec.message());
    return {};
}

std::expected<uint64_t, std::string> ExposureLog::forget_task(std::string_view task) {
    std::set<std::string> gone;
    for (const auto& s : shown_)
        if (s.task == task) gone.insert(s.id);
    if (gone.empty()) return 0;
    std::erase_if(shown_, [&](const ExposureShown& s) { return gone.count(s.id) > 0; });
    std::erase_if(outcomes_, [&](const ExposureOutcome& o) { return gone.count(o.exposure) > 0; });
    if (auto ok = rewrite(); !ok) return std::unexpected(ok.error());
    return gone.size();
}

std::vector<ExposureSummary> ExposureLog::summarize() const {
    std::map<std::string, ExposureSummary> by;
    std::map<std::string, uint64_t> position_sum;
    for (const auto& s : shown_) {
        for (const auto& i : s.items) {
            auto& e = by[i.passage];
            e.passage = i.passage;
            ++e.shown;
            position_sum[i.passage] += i.position;
        }
        for (const auto& k : s.skipped) {
            auto& e = by[k];
            e.passage = k;
            ++e.skipped;
        }
    }
    for (const auto& o : outcomes_) {
        if (o.passage.empty()) continue;
        auto& e = by[o.passage];
        e.passage = o.passage;
        ++e.actions[o.action];
        if (o.source == OutcomeSource::Assertion) {
            ++e.assertions;
            continue;
        }
        if (o.result == "pass") ++e.independent_pass;
        else if (o.result == "fail") ++e.independent_fail;
        else ++e.independent_none;
    }
    std::vector<ExposureSummary> out;
    for (auto& [k, e] : by) {
        if (e.shown > 0) e.mean_position = static_cast<double>(position_sum[k]) / static_cast<double>(e.shown);
        out.push_back(std::move(e));
    }
    return out;
}

}  // namespace apeiron::systems
