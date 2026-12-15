// src/systems/Assertions.cpp
// ============================================================================
// Apeiron — Relation assertion records (spec v1.1 GRA-04)
// ============================================================================
//
// See Assertions.hpp for the file format, aggregation policy and the
// ordering rules that keep the ledger consistent with the edge store.
//
// ============================================================================

#include "apeiron/systems/Assertions.hpp"

#include "apeiron/core/Digest.hpp"
#include "apeiron/util/Json.hpp"

#include <confy/Value.hpp>

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <fcntl.h>
#include <fstream>
#include <unistd.h>

namespace apeiron::systems {

namespace {

constexpr std::string_view kAssertionKeyTag = "aprn/assertion/1";

std::string now_iso8601() {
    const std::time_t t = std::time(nullptr);
    std::tm tm{};
    if (const std::tm* res = std::gmtime(&t)) tm = *res;
    char buf[32];
    if (std::strftime(buf, sizeof buf, "%Y-%m-%dT%H:%M:%SZ", &tm) == 0) return {};
    return buf;
}

std::optional<core::EdgeType> type_from_name(std::string_view n) {
    for (uint8_t t = 0; t <= static_cast<uint8_t>(core::EdgeType::Manual); ++t) {
        if (n == util::edge_type_name(t)) return static_cast<core::EdgeType>(t);
    }
    return std::nullopt;
}

std::string str_or(const confy::Value& v, const char* k) {
    if (!v.contains(k) || !v[k].is_string()) return {};
    return v[k].get<std::string>();
}

uint64_t u64_or(const confy::Value& v, const char* k, bool& ok) {
    if (!v.contains(k) || !v[k].is_number()) {
        ok = false;
        return 0;
    }
    const double d = v[k].get<double>();
    if (!(d >= 0) || d != std::floor(d) || d > 9.007199254740992e15) {
        ok = false;
        return 0;
    }
    return static_cast<uint64_t>(d);
}

bool endpoints_current(const Assertion& a, const IncarnationFn& inc) {
    if (!inc) return true;
    const auto si = inc(a.src);
    const auto di = inc(a.dst);
    return si && di && *si == a.src_inc && *di == a.dst_inc;
}

} // namespace

const char* assertion_state_name(AssertionState s) noexcept {
    switch (s) {
        case AssertionState::Withdrawn: return "withdrawn";
        case AssertionState::Retired:   return "retired";
        case AssertionState::Active:    break;
    }
    return "active";
}

std::string Assertion::key(std::string_view arena_id_hex) const {
    core::FramedDigest d(kAssertionKeyTag);
    d.bytes(arena_id_hex).u64(id).u64(src).u64(src_inc).u64(dst).u64(dst_inc);
    d.u64(static_cast<uint8_t>(type)).u64(symmetric ? 1 : 0);
    return "assertion:" + core::to_hex(d.finish());
}

bool Assertion::about(EntityId a, EntityId b, core::EdgeType t) const noexcept {
    if (type != t) return false;
    if (src == a && dst == b) return true;
    return symmetric && src == b && dst == a;
}

std::filesystem::path AssertionLedger::path_for(const std::filesystem::path& arena) {
    std::filesystem::path p = arena;
    p += ".assertions.jsonl";
    return p;
}

void AssertionLedger::apply_event(const std::string& line) {
    const confy::Value v = confy::Value::parse(line);
    if (!v.is_object()) throw std::runtime_error("not an object");
    const std::string kind = str_or(v, "kind");
    bool ok = true;
    if (kind == "header") {
        if (str_or(v, "format") != kAssertionFormat)
            throw std::runtime_error("unknown format '" + str_or(v, "format") + "'");
        const std::string arena = str_or(v, "arena");
        if (!arena_id_.empty() && arena != arena_id_)
            throw std::runtime_error("bound to arena " + arena + ", not " + arena_id_);
        arena_id_ = arena;
        header_written_ = true;
        return;
    }
    if (!header_written_) throw std::runtime_error("event before the header");
    const uint64_t id = u64_or(v, "id", ok);
    if (!ok || id == 0) throw std::runtime_error("missing or invalid id");
    if (kind == "assert") {
        if (id != items_.size() + 1) throw std::runtime_error("ids out of order");
        Assertion a;
        a.id = id;
        a.src = static_cast<EntityId>(u64_or(v, "src", ok));
        a.src_inc = static_cast<uint32_t>(u64_or(v, "src_inc", ok));
        a.dst = static_cast<EntityId>(u64_or(v, "dst", ok));
        a.dst_inc = static_cast<uint32_t>(u64_or(v, "dst_inc", ok));
        if (!ok) throw std::runtime_error("bad endpoints");
        const auto t = type_from_name(str_or(v, "type"));
        if (!t) throw std::runtime_error("unknown relation type");
        a.type = *t;
        a.symmetric = v.contains("symmetric") && v["symmetric"].is_boolean() &&
                      v["symmetric"].get<bool>();
        if (!v.contains("weight") || !v["weight"].is_number())
            throw std::runtime_error("missing weight");
        a.weight = static_cast<float>(v["weight"].get<double>());
        a.recorded = str_or(v, "origin") != "unrecorded";
        a.actor = str_or(v, "actor");
        a.op = str_or(v, "op");
        a.op_id = str_or(v, "op_id");
        a.rationale = str_or(v, "rationale");
        a.at = str_or(v, "at");
        if (v.contains("evidence") && v["evidence"].is_array()) {
            for (const auto& e : v["evidence"])
                if (e.is_string()) a.evidence.push_back(e.get<std::string>());
        }
        items_.push_back(std::move(a));
        return;
    }
    if (id > items_.size()) throw std::runtime_error("event for an unknown assertion");
    Assertion& a = items_[id - 1];
    if (a.state != AssertionState::Active)
        throw std::runtime_error("event for an ended assertion");
    if (kind == "revise") {
        if (!v.contains("weight") || !v["weight"].is_number())
            throw std::runtime_error("missing weight");
        a.weight = static_cast<float>(v["weight"].get<double>());
        ++a.revisions;
        return;
    }
    if (kind == "end") {
        const std::string st = str_or(v, "state");
        if (st == "withdrawn") a.state = AssertionState::Withdrawn;
        else if (st == "retired") a.state = AssertionState::Retired;
        else throw std::runtime_error("unknown end state '" + st + "'");
        a.ended_at = str_or(v, "at");
        a.end_reason = str_or(v, "reason");
        a.ended_by = str_or(v, "actor");
        return;
    }
    throw std::runtime_error("unknown event kind '" + kind + "'");
}

std::expected<AssertionLedger, std::string>
AssertionLedger::load(const std::filesystem::path& arena, std::string_view arena_id_hex) {
    AssertionLedger led;
    led.path_ = path_for(arena);
    led.arena_id_ = std::string(arena_id_hex);
    std::ifstream in(led.path_);
    if (!in) {
        if (std::filesystem::exists(led.path_))
            return std::unexpected("cannot read " + led.path_.string());
        return led;  // no companion yet: an empty ledger
    }
    std::string line;
    std::size_t n = 0;
    while (std::getline(in, line)) {
        ++n;
        if (line.empty()) continue;
        try {
            led.apply_event(line);
        } catch (const std::exception& e) {
            return std::unexpected(led.path_.string() + " line " + std::to_string(n) + ": " +
                                   e.what());
        }
    }
    if (n > 0 && !led.header_written_)
        return std::unexpected(led.path_.string() + ": no header line");
    return led;
}

const Assertion* AssertionLedger::find(uint64_t id) const noexcept {
    if (id == 0 || id > items_.size()) return nullptr;
    return &items_[id - 1];
}

const Assertion* AssertionLedger::find_op(std::string_view op_id) const noexcept {
    if (op_id.empty()) return nullptr;
    for (const auto& a : items_)
        if (a.op_id == op_id) return &a;
    return nullptr;
}

std::vector<const Assertion*>
AssertionLedger::active(EntityId a, EntityId b, core::EdgeType t, const IncarnationFn& inc) const {
    std::vector<const Assertion*> out;
    for (const auto& x : items_) {
        if (x.state == AssertionState::Active && x.about(a, b, t) && endpoints_current(x, inc))
            out.push_back(&x);
    }
    return out;
}

std::vector<const Assertion*>
AssertionLedger::active_on_pair(EntityId a, EntityId b, const IncarnationFn& inc) const {
    std::vector<const Assertion*> out;
    for (const auto& x : items_) {
        if (x.state != AssertionState::Active || !endpoints_current(x, inc)) continue;
        if ((x.src == a && x.dst == b) || (x.src == b && x.dst == a)) out.push_back(&x);
    }
    return out;
}

std::vector<const Assertion*> AssertionLedger::history(EntityId a, EntityId b) const {
    std::vector<const Assertion*> out;
    for (const auto& x : items_)
        if ((x.src == a && x.dst == b) || (x.src == b && x.dst == a)) out.push_back(&x);
    return out;
}

std::vector<const Assertion*>
AssertionLedger::active_touching(EntityId e, const IncarnationFn& inc) const {
    std::vector<const Assertion*> out;
    for (const auto& x : items_) {
        if (x.state != AssertionState::Active) continue;
        if (x.src != e && x.dst != e) continue;
        // Only the current row's assertions: an older incarnation's are
        // already detached and are not this row's to retire.
        if (inc) {
            const auto cur = inc(e);
            if (!cur) continue;
            if ((x.src == e && x.src_inc != *cur) || (x.dst == e && x.dst_inc != *cur)) continue;
        }
        out.push_back(&x);
    }
    return out;
}

std::size_t AssertionLedger::active_count() const noexcept {
    return static_cast<std::size_t>(std::count_if(items_.begin(), items_.end(), [](const auto& a) {
        return a.state == AssertionState::Active;
    }));
}

std::expected<void, std::string> AssertionLedger::append_line(const std::string& line) {
    std::string text;
    if (!header_written_) {
        util::JsonWriter h;
        h.begin_object();
        h.key("kind");   h.value("header");
        h.key("format"); h.value(kAssertionFormat);
        h.key("arena");  h.value(arena_id_);
        h.end_object();
        text = h.str() + "\n";
    }
    text += line;
    text += '\n';
    const int fd = ::open(path_.c_str(), O_WRONLY | O_CREAT | O_APPEND | O_CLOEXEC, 0644);
    if (fd < 0)
        return std::unexpected("cannot open " + path_.string() + ": " + std::strerror(errno));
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
    header_written_ = true;
    return {};
}

std::expected<uint64_t, std::string> AssertionLedger::record(Assertion a) {
    if (!std::isfinite(a.weight) || a.weight <= 0.0f)
        return std::unexpected("assertion weight must be positive and finite");
    a.id = items_.size() + 1;
    if (a.at.empty()) a.at = now_iso8601();
    a.state = AssertionState::Active;
    util::JsonWriter w;
    w.begin_object();
    w.key("kind");      w.value("assert");
    w.key("id");        w.value(a.id);
    w.key("src");       w.value(static_cast<uint64_t>(a.src));
    w.key("src_inc");   w.value(a.src_inc);
    w.key("dst");       w.value(static_cast<uint64_t>(a.dst));
    w.key("dst_inc");   w.value(a.dst_inc);
    w.key("type");      w.value(util::edge_type_name(static_cast<uint8_t>(a.type)));
    w.key("symmetric"); w.value(a.symmetric);
    w.key("weight");    w.value(a.weight);
    w.key("origin");    w.value(a.recorded ? "recorded" : "unrecorded");
    w.key("actor");     w.value(a.actor);
    w.key("op");        w.value(a.op);
    w.key("op_id");     w.value(a.op_id);
    w.key("rationale"); w.value(a.rationale);
    w.key("evidence");
    w.begin_array();
    for (const auto& e : a.evidence) w.value(e);
    w.end_array();
    w.key("at");        w.value(a.at);
    w.end_object();
    if (auto ok = append_line(w.str()); !ok) return std::unexpected(ok.error());
    items_.push_back(std::move(a));
    return items_.back().id;
}

std::expected<void, std::string>
AssertionLedger::revise(uint64_t id, float weight, std::string_view actor, std::string_view op_id) {
    if (id == 0 || id > items_.size()) return std::unexpected("no assertion " + std::to_string(id));
    Assertion& a = items_[id - 1];
    if (a.state != AssertionState::Active)
        return std::unexpected("assertion " + std::to_string(id) + " is " +
                               assertion_state_name(a.state));
    if (!std::isfinite(weight) || weight <= 0.0f)
        return std::unexpected("assertion weight must be positive and finite");
    util::JsonWriter w;
    w.begin_object();
    w.key("kind");   w.value("revise");
    w.key("id");     w.value(id);
    w.key("weight"); w.value(weight);
    w.key("actor");  w.value(actor);
    w.key("op_id");  w.value(op_id);
    w.key("at");     w.value(now_iso8601());
    w.end_object();
    if (auto ok = append_line(w.str()); !ok) return ok;
    a.weight = weight;
    ++a.revisions;
    return {};
}

std::expected<void, std::string>
AssertionLedger::end(uint64_t id, AssertionState state, std::string_view reason,
                     std::string_view actor, std::string_view op_id) {
    if (id == 0 || id > items_.size()) return std::unexpected("no assertion " + std::to_string(id));
    if (state == AssertionState::Active) return std::unexpected("end state must not be active");
    Assertion& a = items_[id - 1];
    if (a.state != AssertionState::Active)
        return std::unexpected("assertion " + std::to_string(id) + " is already " +
                               assertion_state_name(a.state));
    const std::string at = now_iso8601();
    util::JsonWriter w;
    w.begin_object();
    w.key("kind");   w.value("end");
    w.key("id");     w.value(id);
    w.key("state");  w.value(assertion_state_name(state));
    w.key("reason"); w.value(reason);
    w.key("actor");  w.value(actor);
    w.key("op_id");  w.value(op_id);
    w.key("at");     w.value(at);
    w.end_object();
    if (auto ok = append_line(w.str()); !ok) return ok;
    a.state = state;
    a.ended_at = at;
    a.end_reason = std::string(reason);
    a.ended_by = std::string(actor);
    return {};
}

std::vector<AssertionIssue>
AssertionLedger::check(const core::Graph& committed, const IncarnationFn& inc,
                       const std::function<std::optional<uint32_t>(EntityId)>& node_of) const {
    std::vector<AssertionIssue> out;
    const auto holds = [&](uint32_t u, uint32_t v, core::EdgeType t) {
        if (u >= committed.num_nodes() || v >= committed.num_nodes()) return false;
        for (const auto& e : committed.neighbors(u))
            if (e.target == v && e.type == t) return true;
        for (const auto& e : committed.suppressed(u, v))
            if (e.type == t) return true;
        return false;
    };
    for (const auto& a : items_) {
        if (a.state != AssertionState::Active) continue;
        if (!endpoints_current(a, inc)) {
            out.push_back({a.id, "stale-endpoint",
                           "entity " + std::to_string(a.src) + "@" + std::to_string(a.src_inc) +
                               " or " + std::to_string(a.dst) + "@" + std::to_string(a.dst_inc) +
                               " is no longer that row"});
            continue;
        }
        const auto u = node_of(a.src);
        const auto v = node_of(a.dst);
        const bool present = u && v && holds(*u, *v, a.type) && (!a.symmetric || holds(*v, *u, a.type));
        if (!present) {
            out.push_back({a.id, "unmaterialized",
                           std::string(util::edge_type_name(static_cast<uint8_t>(a.type))) +
                               " relation " + std::to_string(a.src) + (a.symmetric ? " <-> " : " -> ") +
                               std::to_string(a.dst) + " is not in the committed graph"});
        }
    }
    return out;
}

std::expected<std::size_t, std::string> AssertionLedger::copy_to(
    const std::filesystem::path& dst_arena, std::string_view dst_arena_id,
    const std::function<std::optional<std::pair<EntityId, uint32_t>>(EntityId, uint32_t)>& remap)
    const {
    AssertionLedger out;
    out.path_ = path_for(dst_arena);
    out.arena_id_ = std::string(dst_arena_id);
    if (std::filesystem::exists(out.path_))
        return std::unexpected(out.path_.string() + " already exists");
    std::size_t kept = 0;
    for (const auto& a : items_) {
        const auto s = remap(a.src, a.src_inc);
        const auto d = remap(a.dst, a.dst_inc);
        if (!s || !d) continue;
        Assertion c = a;
        c.src = s->first;
        c.src_inc = s->second;
        c.dst = d->first;
        c.dst_inc = d->second;
        c.evidence.push_back("compacted-from:" + a.key(arena_id_));
        c.state = AssertionState::Active;
        c.revisions = 0;
        auto id = out.record(c);
        if (!id) return std::unexpected(id.error());
        if (a.state != AssertionState::Active) {
            if (auto e = out.end(*id, a.state, a.end_reason, a.ended_by, ""); !e)
                return std::unexpected(e.error());
        }
        ++kept;
    }
    return kept;
}

float aggregate_weight(const std::vector<const Assertion*>& active) noexcept {
    float w = 0.0f;
    for (const auto* a : active) w = std::max(w, a->weight);
    return w;
}

std::string assertion_json(const Assertion& a, std::string_view arena_id_hex) {
    util::JsonWriter w;
    w.begin_object();
    w.key("id");        w.value(a.id);
    w.key("key");       w.value(a.key(arena_id_hex));
    w.key("src");       w.value(std::to_string(a.src) + "@" + std::to_string(a.src_inc));
    w.key("dst");       w.value(std::to_string(a.dst) + "@" + std::to_string(a.dst_inc));
    w.key("type");      w.value(util::edge_type_name(static_cast<uint8_t>(a.type)));
    w.key("direction"); w.value(a.symmetric ? "symmetric" : "directed");
    w.key("weight");    w.value(a.weight);
    w.key("origin");    w.value(a.recorded ? "recorded" : "unrecorded");
    w.key("actor");     w.value(a.actor);
    w.key("op");        w.value(a.op);
    if (!a.op_id.empty()) { w.key("op_id"); w.value(a.op_id); }
    if (!a.rationale.empty()) { w.key("rationale"); w.value(a.rationale); }
    w.key("evidence");
    w.begin_array();
    for (const auto& e : a.evidence) w.value(e);
    w.end_array();
    w.key("at");        w.value(a.at);
    w.key("state");     w.value(assertion_state_name(a.state));
    if (a.state != AssertionState::Active) {
        w.key("ended_at");   w.value(a.ended_at);
        w.key("end_reason"); w.value(a.end_reason);
    }
    w.end_object();
    return w.take();
}

} // namespace apeiron::systems
