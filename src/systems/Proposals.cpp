// src/systems/Proposals.cpp
// ============================================================================
// Apeiron — Proposal sets and review decisions (spec v1.1 Part 10)
// ============================================================================
//
// See Proposals.hpp for the stores, the state machine and the lineage and
// root rules.
//
// ============================================================================

#include "apeiron/core/Metrics.hpp"
#include "apeiron/systems/Proposals.hpp"

#include "apeiron/ArenaSession.hpp"
#include "apeiron/core/Digest.hpp"
#include "apeiron/systems/Curation.hpp"
#include "apeiron/systems/Families.hpp"
#include "apeiron/util/Json.hpp"

#include <confy/Value.hpp>

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstring>
#include <ctime>
#include <fcntl.h>
#include <fstream>
#include <set>
#include <sys/file.h>
#include <unistd.h>
#include <utility>

namespace apeiron::systems {

namespace {

constexpr ProposalState kAllStates[] = {
    ProposalState::Proposed, ProposalState::InReview, ProposalState::Accepted,
    ProposalState::Rejected, ProposalState::Suspended, ProposalState::Revoked,
    ProposalState::Expired,
};

std::string str_or(const confy::Value& v, const char* k) {
    if (!v.contains(k) || !v[k].is_string()) return {};
    return v[k].get<std::string>();
}

double num_or(const confy::Value& v, const char* k, double d = 0.0) {
    if (!v.contains(k) || !v[k].is_number()) return d;
    return v[k].get<double>();
}

uint64_t u64_of(const confy::Value& v) {
    if (!v.is_number()) throw std::runtime_error("expected a number");
    const double d = v.get<double>();
    if (!(d >= 0) || d != std::floor(d) || d > 9.007199254740992e15)
        throw std::runtime_error("expected a nonnegative integer");
    return static_cast<uint64_t>(d);
}

uint64_t u64_or(const confy::Value& v, const char* k) {
    if (!v.contains(k)) return 0;
    return u64_of(v[k]);
}

EntityRef ref_of(const confy::Value& v) {
    if (!v.is_array() || v.size() != 2) throw std::runtime_error("expected [entity, incarnation]");
    return EntityRef{.entity = static_cast<EntityId>(u64_of(v[0])),
                     .inc = static_cast<uint32_t>(u64_of(v[1]))};
}

void write_ref(util::JsonWriter& w, const EntityRef& r) {
    w.begin_array();
    w.value(static_cast<uint64_t>(r.entity));
    w.value(r.inc);
    w.end_array();
}

void write_witnesses(util::JsonWriter& w, const std::vector<std::vector<EntityRef>>& ws) {
    w.begin_array();
    for (const auto& path : ws) {
        w.begin_array();
        for (const auto& r : path) write_ref(w, r);
        w.end_array();
    }
    w.end_array();
}

std::string short_id(const std::string& digest) { return "pset:" + digest.substr(0, 16); }

/// Score as text for the digest: shortest round-trip form.
std::string score_text(double d) {
    char buf[40];
    std::snprintf(buf, sizeof buf, "%.17g", d);
    return buf;
}

std::string decision_line(std::string_view proposal, const Decision& d) {
    util::JsonWriter w;
    w.begin_object();
    w.key("kind");        w.value("decision");
    w.key("proposal");    w.value(proposal);
    w.key("to");          w.value(proposal_state_name(d.to));
    w.key("revision");    w.value(d.revision);
    w.key("actor");       w.value(d.actor);
    w.key("op_id");       w.value(d.op_id);
    w.key("rationale");   w.value(d.rationale);
    w.key("evidence");
    w.begin_array();
    for (const auto& e : d.evidence) w.value(e);
    w.end_array();
    w.key("valid_until"); w.value(d.valid_until);
    if (d.to == ProposalState::Accepted) {
        w.key("grants");
        w.begin_array();
        for (const uint8_t g : {kGrantNavigate, kGrantRank, kGrantAssert})
            if (d.grants & g) w.value(grant_names(g));
        w.end_array();
    }
    w.key("at");          w.value(d.at);
    w.end_object();
    return w.take();
}

std::string set_line(const ProposalSet& s) {
    util::JsonWriter w;
    w.begin_object();
    w.key("kind");       w.value("set");
    w.key("id");         w.value(s.id);
    w.key("digest");     w.value(s.digest);
    w.key("method");     w.value(s.method);
    w.key("universe");   w.value(s.universe);
    w.key("threshold");  w.value(s.threshold);
    w.key("max");        w.value(s.max);
    w.key("status");     w.value(s.status);
    w.key("projection"); w.value(s.projection);
    w.key("generation"); w.value(s.generation);
    w.key("candidates"); w.value(s.candidates);
    w.key("expires");    w.value(s.expires);
    w.key("actor");      w.value(s.actor);
    w.key("op_id");      w.value(s.op_id);
    w.key("at");         w.value(s.at);
    w.key("proposals");
    w.begin_array();
    for (const auto& p : s.proposals) {
        w.begin_object();
        w.key("rank");     w.value(p.rank);
        w.key("a");        write_ref(w, p.a);
        w.key("b");        write_ref(w, p.b);
        w.key("score");    w.value(p.score);
        w.key("paths");    w.value(p.paths);
        w.key("internal"); w.value(p.internal);
        w.key("witnesses"); write_witnesses(w, p.witnesses);
        w.key("roots");
        w.begin_array();
        for (const auto& r : p.roots) w.value(r);
        w.end_array();
        w.key("unknown_witnesses"); w.value(p.unknown_witnesses);
        w.key("lineage");  w.value(p.lineage);
        w.key("prior");    w.value(p.prior);
        w.end_object();
    }
    w.end_array();
    w.key("held_back");
    w.begin_array();
    for (const auto& h : s.held_back) {
        w.begin_object();
        w.key("a");       write_ref(w, h.a);
        w.key("b");       write_ref(w, h.b);
        w.key("score");   w.value(h.score);
        w.key("because"); w.value(h.because);
        w.key("state");   w.value(h.state);
        w.end_object();
    }
    w.end_array();
    w.end_object();
    return w.take();
}

}  // namespace

std::string utc_now() {
    const std::time_t t = std::time(nullptr);
    std::tm tm{};
    if (const std::tm* res = std::gmtime(&t)) tm = *res;
    char buf[32];
    if (std::strftime(buf, sizeof buf, "%Y-%m-%dT%H:%M:%SZ", &tm) == 0) return {};
    return buf;
}

const char* proposal_state_name(ProposalState s) noexcept {
    switch (s) {
        case ProposalState::Proposed:  return "proposed";
        case ProposalState::InReview:  return "in_review";
        case ProposalState::Accepted:  return "accepted";
        case ProposalState::Rejected:  return "rejected";
        case ProposalState::Suspended: return "suspended";
        case ProposalState::Revoked:   return "revoked";
        case ProposalState::Expired:   return "expired";
    }
    return "proposed";
}

std::optional<ProposalState> parse_proposal_state(std::string_view s) noexcept {
    for (const auto st : kAllStates)
        if (s == proposal_state_name(st)) return st;
    return std::nullopt;
}

bool proposal_transition_allowed(ProposalState from, ProposalState to) noexcept {
    using S = ProposalState;
    switch (from) {
        case S::Proposed:  return to == S::InReview || to == S::Expired;
        case S::InReview:  return to == S::Accepted || to == S::Rejected;
        case S::Accepted:  return to == S::Suspended || to == S::Revoked || to == S::Expired;
        case S::Suspended: return to == S::InReview || to == S::Revoked;
        case S::Rejected:
        case S::Revoked:
        case S::Expired:   return false;
    }
    return false;
}

std::string proposal_lineage(const EntityRef& a, const EntityRef& b,
                             const std::vector<std::string>& roots) {
    const std::set<std::string> sorted(roots.begin(), roots.end());
    core::FramedDigest d("aprn/proposal-lineage/2");
    d.u64(a.entity).u64(a.inc).u64(b.entity).u64(b.inc).u64(sorted.size());
    for (const auto& r : sorted) d.bytes(r);
    return core::to_hex(d.finish());
}

std::string proposal_set_digest(const ProposalSet& s) {
    core::FramedDigest d("aprn/proposal-set/1");
    d.bytes(s.method).bytes(s.universe).bytes(score_text(s.threshold)).u64(s.max);
    d.bytes(s.status).bytes(s.projection).u64(s.candidates).u64(s.proposals.size());
    for (const auto& p : s.proposals) {
        d.u64(p.a.entity).u64(p.a.inc).u64(p.b.entity).u64(p.b.inc);
        d.bytes(score_text(p.score)).u64(p.paths).u64(p.internal).u64(p.witnesses.size());
        d.u64(p.roots.size());
        for (const auto& r : p.roots) d.bytes(r);
        d.u64(p.unknown_witnesses);
        for (const auto& path : p.witnesses) {
            d.u64(path.size());
            for (const auto& r : path) d.u64(r.entity).u64(r.inc);
        }
    }
    return core::to_hex(d.finish());
}

// ---- Store ---------------------------------------------------------------------

std::filesystem::path ProposalStore::path_for(const std::filesystem::path& arena) {
    std::filesystem::path p = arena;
    p += ".proposals.jsonl";
    return p;
}

std::expected<ProposalStore, std::string> ProposalStore::load(const std::filesystem::path& arena,
                                                              std::string_view arena_id_hex) {
    ProposalStore st;
    st.path_ = path_for(arena);
    st.arena_id_ = std::string(arena_id_hex);
    std::ifstream in(st.path_);
    if (!in) {
        if (std::filesystem::exists(st.path_))
            return std::unexpected("cannot read " + st.path_.string());
        return st;
    }
    std::string line;
    std::size_t n = 0;
    while (std::getline(in, line)) {
        ++n;
        if (line.empty()) continue;
        try {
            st.apply_line(line);
        } catch (const std::exception& e) {
            return std::unexpected(st.path_.string() + " line " + std::to_string(n) + ": " + e.what());
        }
    }
    return st;
}

void ProposalStore::apply_line(const std::string& line) {
    const confy::Value v = confy::Value::parse(line);
    if (!v.is_object()) throw std::runtime_error("not an object");
    const std::string kind = str_or(v, "kind");
    if (kind == "header") {
        if (str_or(v, "format") == "aprn/proposals/1")
            throw std::runtime_error("format aprn/proposals/1 was written by a development build "
                                     "before evidence families; move it away and propose again");
        if (str_or(v, "format") != kProposalFormat)
            throw std::runtime_error("unknown format '" + str_or(v, "format") + "'");
        const std::string arena = str_or(v, "arena");
        if (!arena_id_.empty() && arena != arena_id_)
            throw std::runtime_error("bound to arena " + arena + ", not " + arena_id_);
        arena_id_ = arena;
        header_written_ = true;
        return;
    }
    if (!header_written_) throw std::runtime_error("event before the header");
    if (kind == "set") {
        ProposalSet s;
        s.id = str_or(v, "id");
        s.digest = str_or(v, "digest");
        s.method = str_or(v, "method");
        s.universe = str_or(v, "universe");
        s.threshold = num_or(v, "threshold");
        s.max = static_cast<uint32_t>(u64_or(v, "max"));
        s.status = str_or(v, "status");
        s.projection = str_or(v, "projection");
        s.generation = u64_or(v, "generation");
        s.candidates = u64_or(v, "candidates");
        s.expires = str_or(v, "expires");
        s.actor = str_or(v, "actor");
        s.op_id = str_or(v, "op_id");
        s.at = str_or(v, "at");
        if (s.id.empty() || s.digest.size() != 64 || s.id != short_id(s.digest))
            throw std::runtime_error("set without a valid id and digest");
        if (find_set(s.id)) throw std::runtime_error("set " + s.id + " stored twice");
        if (v.contains("proposals") && v["proposals"].is_array()) {
            for (const auto& pv : v["proposals"]) {
                Proposal p;
                p.rank = static_cast<uint32_t>(u64_or(pv, "rank"));
                p.id = s.id + "/" + std::to_string(p.rank);
                p.a = ref_of(pv["a"]);
                p.b = ref_of(pv["b"]);
                p.score = num_or(pv, "score");
                p.paths = u64_or(pv, "paths");
                p.internal = static_cast<uint32_t>(u64_or(pv, "internal"));
                if (pv.contains("witnesses") && pv["witnesses"].is_array()) {
                    for (const auto& wv : pv["witnesses"]) {
                        std::vector<EntityRef> path;
                        for (const auto& r : wv) path.push_back(ref_of(r));
                        p.witnesses.push_back(std::move(path));
                    }
                }
                if (pv.contains("roots") && pv["roots"].is_array())
                    for (const auto& r : pv["roots"])
                        if (r.is_string()) p.roots.push_back(r.get<std::string>());
                p.unknown_witnesses = static_cast<uint32_t>(u64_or(pv, "unknown_witnesses"));
                p.lineage = str_or(pv, "lineage");
                p.prior = str_or(pv, "prior");
                if (p.rank != s.proposals.size() + 1) throw std::runtime_error("ranks out of order");
                s.proposals.push_back(std::move(p));
            }
        }
        if (v.contains("held_back") && v["held_back"].is_array()) {
            for (const auto& hv : v["held_back"]) {
                s.held_back.push_back(HeldBack{.a = ref_of(hv["a"]), .b = ref_of(hv["b"]),
                                               .score = num_or(hv, "score"),
                                               .because = str_or(hv, "because"),
                                               .state = str_or(hv, "state")});
            }
        }
        if (proposal_set_digest(s) != s.digest)
            throw std::runtime_error("set " + s.id + " does not match its digest");
        sets_.push_back(std::move(s));
        return;
    }
    if (kind == "decision") {
        const std::string pid = str_or(v, "proposal");
        Proposal* p = find_mut(pid);
        if (!p) throw std::runtime_error("decision for an unknown proposal " + pid);
        const auto to = parse_proposal_state(str_or(v, "to"));
        if (!to) throw std::runtime_error("unknown state");
        Decision d;
        d.to = *to;
        d.revision = static_cast<uint32_t>(u64_or(v, "revision"));
        if (d.revision != p->revision + 1) throw std::runtime_error("revision out of order");
        d.actor = str_or(v, "actor");
        d.op_id = str_or(v, "op_id");
        d.rationale = str_or(v, "rationale");
        if (v.contains("evidence") && v["evidence"].is_array())
            for (const auto& e : v["evidence"])
                if (e.is_string()) d.evidence.push_back(e.get<std::string>());
        d.valid_until = str_or(v, "valid_until");
        d.at = str_or(v, "at");
        if (d.to == ProposalState::Accepted) {
            // Before grants (ID-03), an acceptance was a navigation association.
            d.grants = kGrantNavigate;
            if (v.contains("grants") && v["grants"].is_array()) {
                d.grants = 0;
                for (const auto& g : v["grants"]) {
                    const auto one = g.is_string() ? parse_grants(g.get<std::string>()) : std::nullopt;
                    if (!one) throw std::runtime_error("unknown grant");
                    d.grants |= *one;
                }
                if (d.grants == 0) throw std::runtime_error("an acceptance without grants");
            }
        }
        // Replay trusts the recorded order; expiry is a recorded event too.
        p->state = d.to;
        p->revision = d.revision;
        if (!d.op_id.empty()) op_index_[d.op_id] = pid;
        p->history.push_back(std::move(d));
        return;
    }
    throw std::runtime_error("unknown kind '" + kind + "'");
}

const ProposalSet* ProposalStore::find_set(std::string_view id) const noexcept {
    for (const auto& s : sets_)
        if (s.id == id) return &s;
    return nullptr;
}

const ProposalSet* ProposalStore::set_of(std::string_view proposal_id) const noexcept {
    const auto slash = proposal_id.find('/');
    if (slash == std::string_view::npos) return nullptr;
    return find_set(proposal_id.substr(0, slash));
}

const Proposal* ProposalStore::find(std::string_view proposal_id) const noexcept {
    const ProposalSet* s = set_of(proposal_id);
    if (!s) return nullptr;
    for (const auto& p : s->proposals)
        if (p.id == proposal_id) return &p;
    return nullptr;
}

Proposal* ProposalStore::find_mut(std::string_view proposal_id) noexcept {
    return const_cast<Proposal*>(std::as_const(*this).find(proposal_id));
}

uint8_t ProposalStore::grants(const Proposal& p, std::string_view now) const {
    if (effective_state(p, now) != ProposalState::Accepted) return 0;
    for (auto it = p.history.rbegin(); it != p.history.rend(); ++it)
        if (it->to == ProposalState::Accepted) return it->grants;
    return 0;
}

std::string grant_names(uint8_t grants) {
    std::string out;
    for (const auto& [bit, name] : {std::pair{kGrantNavigate, "navigate"}, std::pair{kGrantRank, "rank"},
                                    std::pair{kGrantAssert, "assert"}})
        if (grants & bit) out += (out.empty() ? "" : ",") + std::string(name);
    return out;
}

std::optional<uint8_t> parse_grants(std::string_view text) {
    uint8_t out = 0;
    std::size_t at = 0;
    while (at <= text.size()) {
        const auto comma = text.find(',', at);
        const auto name = text.substr(at, comma == std::string_view::npos ? std::string_view::npos : comma - at);
        if (name == "navigate") out |= kGrantNavigate;
        else if (name == "rank") out |= kGrantRank;
        else if (name == "assert") out |= kGrantAssert;
        else return std::nullopt;
        if (comma == std::string_view::npos) break;
        at = comma + 1;
    }
    return out;
}

ProposalState ProposalStore::effective_state(const Proposal& p, std::string_view now) const {
    if (now.empty()) return p.state;
    if (p.state == ProposalState::Accepted && !p.history.empty()) {
        const auto& last = p.history.back();
        if (!last.valid_until.empty() && last.valid_until < now) return ProposalState::Expired;
    }
    if (p.state == ProposalState::Proposed) {
        const ProposalSet* s = set_of(p.id);
        if (s && !s->expires.empty() && s->expires < now) return ProposalState::Expired;
    }
    return p.state;
}

std::expected<void, std::string> ProposalStore::append_line(const std::string& line) {
    std::string text;
    if (!header_written_) {
        util::JsonWriter h;
        h.begin_object();
        h.key("kind");   h.value("header");
        h.key("format"); h.value(kProposalFormat);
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

void ProposalStore::prepare_set(ProposalSet& set) const {
    // Negative decisions: a pair rejected under the same lineage is held
    // back; with a new lineage it is proposed again and names the prior.
    std::vector<Proposal> kept;
    for (auto& p : set.proposals) {
        p.lineage = proposal_lineage(p.a, p.b, p.roots);
        p.prior.clear();
        const Proposal* same = nullptr;   // a standing decision on this lineage
        const Proposal* latest = nullptr; // the latest decided proposal of the pair
        for (const auto& s : sets_) {
            for (const auto& q : s.proposals) {
                if (q.a != p.a || q.b != p.b || q.state == ProposalState::Proposed) continue;
                latest = &q;
                const bool standing = q.state == ProposalState::InReview ||
                                      q.state == ProposalState::Accepted ||
                                      q.state == ProposalState::Rejected ||
                                      q.state == ProposalState::Suspended;
                if (standing && q.lineage == p.lineage) same = &q;
            }
        }
        if (same) {
            set.held_back.push_back(HeldBack{.a = p.a, .b = p.b, .score = p.score,
                                             .because = same->id,
                                             .state = proposal_state_name(same->state)});
            continue;
        }
        if (latest) p.prior = latest->id;
        kept.push_back(std::move(p));
    }
    set.proposals = std::move(kept);
    for (std::size_t i = 0; i < set.proposals.size(); ++i)
        set.proposals[i].rank = static_cast<uint32_t>(i + 1);
    set.digest = proposal_set_digest(set);
    set.id = short_id(set.digest);
    for (auto& p : set.proposals) p.id = set.id + "/" + std::to_string(p.rank);
}

std::expected<std::string, std::string> ProposalStore::record_set(ProposalSet set, bool* existed) {
    prepare_set(set);
    if (find_set(set.id)) {
        if (existed) *existed = true;
        return set.id;
    }
    if (set.at.empty()) set.at = utc_now();
    if (auto w = append_line(set_line(set)); !w) return std::unexpected(w.error());
    if (existed) *existed = false;
    const std::string id = set.id;
    sets_.push_back(std::move(set));
    return id;
}

std::expected<Decision, std::string> ProposalStore::decide(std::string_view proposal_id,
                                                           const Transition& t) {
    // Operational signal aprn_proposal_decisions_total: every call counts
    // once, by outcome — the state reached, a duplicate operation, a stale
    // revision, or refused (any other refusal).
    struct Outcome {
        const char* reason = "refused";
        ~Outcome() { (void)core::metric_count("aprn_proposal_decisions_total", {{"reason", reason}}); }
    } outcome;
    if (!t.op_id.empty()) {
        const auto it = op_index_.find(t.op_id);
        if (it != op_index_.end()) {
            const Proposal* p = find(it->second);
            for (const auto& d : p->history) {
                if (d.op_id != t.op_id) continue;
                outcome.reason = "duplicate";
                if (it->second == proposal_id && d.to == t.to) return d;  // a retry
                return std::unexpected("op_id " + t.op_id + " already recorded " +
                                       proposal_state_name(d.to) + " for " + it->second +
                                       "; nothing changed");
            }
        }
    }
    Proposal* p = find_mut(proposal_id);
    if (!p) return std::unexpected("no proposal " + std::string(proposal_id));
    const std::string now = t.now.empty() ? utc_now() : t.now;
    const ProposalState from = effective_state(*p, now);
    if (t.expected_revision && *t.expected_revision != p->revision) {
        outcome.reason = "stale";
        return std::unexpected("stale revision: " + p->id + " is at revision " +
                               std::to_string(p->revision) + ", not " +
                               std::to_string(*t.expected_revision) + "; read it again");
    }
    // A proposal past its expiry is recorded as expired before anything else.
    if (from == ProposalState::Expired && p->state != ProposalState::Expired &&
        t.to != ProposalState::Expired) {
        return std::unexpected(p->id + " expired; record the expiry (--to expired) and propose again");
    }
    if (!proposal_transition_allowed(p->state, t.to)) {
        return std::unexpected(std::string("cannot go from ") + proposal_state_name(p->state) +
                               " to " + proposal_state_name(t.to));
    }
    if ((t.to == ProposalState::Accepted || t.to == ProposalState::Rejected ||
         t.to == ProposalState::Revoked) &&
        t.rationale.empty()) {
        return std::unexpected(std::string(proposal_state_name(t.to)) + " needs a reason");
    }
    if (!t.valid_until.empty() && t.to != ProposalState::Accepted) {
        return std::unexpected("valid_until applies only to an acceptance");
    }
    if (t.grants != 0 && t.to != ProposalState::Accepted) {
        return std::unexpected("grants apply only to an acceptance");
    }
    if ((t.grants & ~kGrantAll) != 0) return std::unexpected("unknown grant");
    const uint8_t grants = t.to == ProposalState::Accepted ? (t.grants ? t.grants : uint8_t{kGrantNavigate}) : uint8_t{0};
    if ((grants & kGrantAssert) && t.evidence.empty()) {
        return std::unexpected("an assert grant needs the reviewer's own evidence (--evidence): the witness paths that "
                               "make two passages worth reading together cannot establish that one entails the other");
    }
    Decision d{.to = t.to, .grants = grants, .revision = p->revision + 1, .actor = t.actor, .op_id = t.op_id,
               .rationale = t.rationale, .evidence = t.evidence, .valid_until = t.valid_until,
               .at = now};
    if (auto w = append_line(decision_line(p->id, d)); !w) return std::unexpected(w.error());
    p->state = d.to;
    p->revision = d.revision;
    if (!d.op_id.empty()) op_index_[d.op_id] = p->id;
    p->history.push_back(d);
    outcome.reason = proposal_state_name(d.to);
    return d;
}

// ---- EVO-02 -----------------------------------------------------------------------

uint32_t overlay_node_cap(uint32_t degree) noexcept {
    if (degree == 0) return 0;
    return std::min<uint32_t>(4, (degree + 9) / 10);  // ⌈0.1 d⌉
}

namespace {

/// Undirected simple baseline: evidence only, self-loops ignored.
std::vector<std::set<uint32_t>> baseline_adjacency(const core::Graph& g) {
    std::vector<std::set<uint32_t>> adj(g.num_nodes());
    for (uint32_t u = 0; u < g.num_nodes(); ++u)
        for (const auto& e : g.neighbors(u)) {
            if (e.target == u || e.target >= g.num_nodes() ||
                e.type == core::EdgeType::Hallucinated)
                continue;
            adj[u].insert(e.target);
            adj[e.target].insert(u);
        }
    return adj;
}

}  // namespace

OverlayBudget overlay_budget(const core::Graph& baseline, uint64_t absolute) {
    const auto adj = baseline_adjacency(baseline);
    uint64_t twice = 0;
    for (const auto& s : adj) twice += s.size();
    OverlayBudget b;
    b.nodes = adj.size();
    b.edges = twice / 2;
    const uint64_t pairs = b.nodes < 2 ? 0 : b.nodes * (b.nodes - 1) / 2;
    b.global = std::min({absolute, b.edges / 20, pairs - b.edges});
    return b;
}

std::vector<OverlayDisposition> select_overlay(const core::Graph& baseline,
                                               std::vector<OverlayCandidate> candidates,
                                               uint64_t absolute) {
    const auto adj = baseline_adjacency(baseline);
    const OverlayBudget budget = overlay_budget(baseline, absolute);
    std::sort(candidates.begin(), candidates.end(), [](const auto& x, const auto& y) {
        if (x.utility != y.utility) return x.utility > y.utility;
        return x.key < y.key;
    });
    std::vector<uint32_t> used(adj.size(), 0);
    std::set<std::pair<uint32_t, uint32_t>> admitted;
    std::vector<OverlayDisposition> out;
    for (const auto& c : candidates) {
        OverlayDisposition d{.candidate = c, .admitted = false, .reason = {}};
        const uint32_t u = std::min(c.u, c.v), v = std::max(c.u, c.v);
        if (u == v || v >= adj.size()) {
            d.reason = "not a pair of live nodes";
        } else if (adj[u].count(v)) {
            d.reason = "pair already in the baseline";
        } else if (admitted.count({u, v})) {
            d.reason = "pair already admitted";
        } else if (admitted.size() >= budget.global) {
            d.reason = "global budget " + std::to_string(budget.global) + " reached";
        } else if (used[u] >= overlay_node_cap(static_cast<uint32_t>(adj[u].size()))) {
            d.reason = "node " + std::to_string(u) + " at its cap " +
                       std::to_string(overlay_node_cap(static_cast<uint32_t>(adj[u].size())));
        } else if (used[v] >= overlay_node_cap(static_cast<uint32_t>(adj[v].size()))) {
            d.reason = "node " + std::to_string(v) + " at its cap " +
                       std::to_string(overlay_node_cap(static_cast<uint32_t>(adj[v].size())));
        } else {
            d.admitted = true;
            admitted.emplace(u, v);
            ++used[u];
            ++used[v];
        }
        out.push_back(std::move(d));
    }
    return out;
}

// ---- Session operations -------------------------------------------------------------

std::expected<ProposalStore, std::string> load_proposals(const ArenaSession& s) {
    return ProposalStore::load(s.arena().path(), core::arena_id_hex(s.arena().superblock()));
}

namespace {

/// Exclusive lock on the companion for one load-check-append sequence, so
/// two writers cannot both append the same revision.
class StoreLock {
public:
    explicit StoreLock(const ArenaSession& s) {
        const auto path = ProposalStore::path_for(s.arena().path());
        fd_ = ::open(path.c_str(), O_RDWR | O_CREAT | O_CLOEXEC, 0644);
        if (fd_ < 0) {
            error_ = "cannot open " + path.string() + ": " + std::strerror(errno);
            return;
        }
        while (::flock(fd_, LOCK_EX) != 0) {
            if (errno == EINTR) continue;
            error_ = "cannot lock " + path.string() + ": " + std::strerror(errno);
            return;
        }
    }
    ~StoreLock() {
        if (fd_ >= 0) ::close(fd_);  // releases the lock
    }
    StoreLock(const StoreLock&) = delete;
    StoreLock& operator=(const StoreLock&) = delete;
    [[nodiscard]] const std::string& error() const noexcept { return error_; }

private:
    int fd_ = -1;
    std::string error_;
};

const core::Graph& baseline_of(const ArenaSession& s) {
    return s.committed_graph() ? *s.committed_graph() : s.graph();
}

std::optional<EntityRef> ref_of_node(const ArenaSession& s, const core::Graph& g, uint32_t node,
                                     const IncarnationFn& inc) {
    const EntityId e = g.node_entity(node);
    if (e == kInvalidEntity) return std::nullopt;
    const auto i = inc(e);
    if (!i) return std::nullopt;
    (void)s;
    return EntityRef{.entity = e, .inc = *i};
}

bool alive_at(const EntityRef& r, const IncarnationFn& inc) {
    const auto i = inc(r.entity);
    return i && *i == r.inc;
}

bool evidence_between(const core::Graph& g, uint32_t u, uint32_t v) {
    for (const auto& e : g.neighbors(u)) {
        if (e.target != v) continue;
        if (e.type != core::EdgeType::Hallucinated) return true;
        for (const auto& r : g.suppressed(u, v))
            if (r.type != core::EdgeType::Hallucinated) return true;
        return false;
    }
    return false;
}

/// Why this proposal's roots no longer hold, or empty.
std::string root_problem(const ArenaSession& s, const Proposal& p, std::string_view method,
                         const IncarnationFn& inc) {
    for (const auto& r : {p.a, p.b}) {
        if (!alive_at(r, inc))
            return "endpoint " + std::to_string(r.entity) + "@" + std::to_string(r.inc) +
                   " is gone";
    }
    const core::Graph& g = baseline_of(s);
    const auto na = s.node_of(p.a.entity);
    const auto nb = s.node_of(p.b.entity);
    if (!na || !nb) return "an endpoint is not in the graph";
    if (evidence_between(g, *na, *nb) || evidence_between(g, *nb, *na))
        return "the pair is already related in the baseline";
    std::string why = "no witness path is left in the baseline";
    for (const auto& path : p.witnesses) {
        bool intact = true;
        for (const auto& r : path) {
            if (!alive_at(r, inc)) {
                intact = false;
                why = "witness entity " + std::to_string(r.entity) + "@" + std::to_string(r.inc) +
                      " is gone";
                break;
            }
        }
        for (std::size_t i = 0; intact && i + 1 < path.size(); ++i) {
            const auto x = s.node_of(path[i].entity);
            const auto y = s.node_of(path[i + 1].entity);
            if (!x || !y || !(evidence_between(g, *x, *y) || evidence_between(g, *y, *x))) {
                intact = false;
                why = "witness relation " + std::to_string(path[i].entity) + "-" +
                      std::to_string(path[i + 1].entity) + " is no longer in the baseline";
            }
        }
        if (intact) return {};
    }
    // Only the strongest witnesses are recorded. When the scan counted
    // more paths than it recorded, a path that was never recorded may still
    // stand: recompute the pair under the set's method before calling the
    // roots missing.
    if (p.paths > p.witnesses.size()) {
        if (const auto m = parse_link_method(method)) {
            if (link_score(g, *na, *nb, *m, /*evidence_only=*/true) > 0.0) return {};
        }
    }
    return why;
}

}  // namespace

std::string projection_digest(const ArenaSession& s) {
    const core::Graph& g = baseline_of(s);
    const auto inc = session_incarnations(s);
    std::vector<std::tuple<EntityId, uint32_t, EntityId, uint32_t, uint8_t>> arcs;
    for (uint32_t u = 0; u < g.num_nodes(); ++u) {
        const EntityId a = g.node_entity(u);
        for (const auto& e : g.neighbors(u)) {
            const auto add = [&](core::EdgeType t) {
                if (t == core::EdgeType::Hallucinated) return;
                const EntityId b = g.node_entity(e.target);
                arcs.emplace_back(a, inc(a).value_or(0), b, inc(b).value_or(0),
                                  static_cast<uint8_t>(t));
            };
            add(e.type);
            for (const auto& r : g.suppressed(u, e.target)) add(r.type);
        }
    }
    std::sort(arcs.begin(), arcs.end());
    core::FramedDigest d("aprn/projection/1");
    d.u64(g.num_nodes()).u64(arcs.size());
    for (const auto& [a, ai, b, bi, t] : arcs) d.u64(a).u64(ai).u64(b).u64(bi).u64(t);
    return core::to_hex(d.finish());
}

std::expected<ProposalSet, std::string> score_proposal_set(const ArenaSession& s, const ProposeOptions& opt) {
    const core::Graph& g = baseline_of(s);
    LinkScoreConfig cfg = opt.score;
    cfg.evidence_only = true;  // a prediction reads B, never a hypothesis
    // The witnesses are the roots a decision rests on: record up to 32.
    cfg.witnesses = std::max<uint32_t>(cfg.witnesses, kProposalWitnesses);
    const auto r = score_links(g, cfg);
    if (r.status == PredictStatus::Stopped)
        return std::unexpected(std::string("stopped (") + core::stop_reason_name(r.stop_reason) +
                               "); nothing recorded");
    const auto inc = session_incarnations(s);
    const auto families = evidence_families(s);
    ProposalSet set;
    set.method = link_method_id(cfg.method);
    set.universe = link_universe_name(cfg.universe);
    set.threshold = cfg.threshold;
    set.max = cfg.max;
    set.status = predict_status_name(r.status);
    set.projection = projection_digest(s);
    set.generation = s.arena().superblock().sb_epoch;
    set.candidates = r.candidates_evaluated;
    set.scan.eligible = r.candidates_eligible;
    set.scan.incomplete_pairs = r.incomplete_pairs;
    set.scan.wedge_estimate = r.wedge_estimate;
    set.scan.l3_estimate = r.l3_estimate;
    set.scan.next_source = r.next_source;
    set.scan.max_work = cfg.max_work;
    set.expires = opt.expires;
    set.actor = opt.actor;
    set.op_id = opt.op_id;
    for (const auto& c : r.proposals) {
        const auto a = ref_of_node(s, g, c.source, inc);
        const auto b = ref_of_node(s, g, c.target, inc);
        if (!a || !b) continue;  // a node without a live row cannot be proposed
        Proposal p;
        p.a = a->entity < b->entity ? *a : *b;
        p.b = a->entity < b->entity ? *b : *a;
        p.score = c.score;
        p.paths = c.paths;
        p.internal = c.internal;
        bool ok = true;
        for (const auto& path : c.witnesses) {
            std::vector<EntityRef> refs;
            for (const auto n : path) {
                const auto rr = ref_of_node(s, g, n, inc);
                if (!rr) {
                    ok = false;
                    break;
                }
                refs.push_back(*rr);
            }
            if (!ok) break;
            if (refs.front().entity != p.a.entity) std::reverse(refs.begin(), refs.end());
            p.witnesses.push_back(std::move(refs));
        }
        if (!ok) continue;
        // Independent roots: witness families other than the endpoints'.
        const auto fa = families.of(p.a.entity);
        const auto fb = families.of(p.b.entity);
        std::set<std::string> roots;
        std::set<EntityRef> unknown;
        for (const auto& path : p.witnesses) {
            for (std::size_t i = 1; i + 1 < path.size(); ++i) {
                const auto f = families.of(path[i].entity);
                if (!f) unknown.insert(path[i]);
                else if (f != fa && f != fb) roots.insert(*f);
            }
        }
        p.roots.assign(roots.begin(), roots.end());
        p.unknown_witnesses = static_cast<uint32_t>(unknown.size());
        set.proposals.push_back(std::move(p));
    }
    return set;
}

std::expected<ProposeReport, std::string> propose(const ArenaSession& s, const ProposeOptions& opt) {
    StoreLock lock(s);
    if (!lock.error().empty()) return std::unexpected(lock.error());
    auto store = load_proposals(s);
    if (!store) return std::unexpected("proposal store unusable: " + store.error());
    auto set = score_proposal_set(s, opt);
    if (!set) return std::unexpected(set.error());
    ProposeReport rep;
    auto id = store->record_set(std::move(*set), &rep.existed);
    if (!id) return std::unexpected(id.error());
    rep.set_id = *id;
    rep.store = std::move(*store);
    rep.set = rep.store.find_set(rep.set_id);
    return rep;
}

std::expected<Decision, std::string> review(const ArenaSession& s, std::string_view proposal_id,
                                            const ProposalStore::Transition& t) {
    StoreLock lock(s);
    if (!lock.error().empty()) return std::unexpected(lock.error());
    auto store = load_proposals(s);
    if (!store) return std::unexpected("proposal store unusable: " + store.error());
    const Proposal* p = store->find(proposal_id);
    if (!p) return std::unexpected("no proposal " + std::string(proposal_id));
    // Scope is checked at write time: an acceptance, or a return to review
    // from suspension, needs its roots.
    const bool needs_roots =
        t.to == ProposalState::Accepted ||
        (t.to == ProposalState::InReview && p->state == ProposalState::Suspended);
    if (needs_roots) {
        const auto inc = session_incarnations(s);
        if (auto why = root_problem(s, *p, store->set_of(p->id)->method, inc); !why.empty()) {
            return std::unexpected("cannot " +
                                   std::string(t.to == ProposalState::Accepted ? "accept " : "reopen ") +
                                   p->id + ": " + why + "; nothing changed");
        }
    }
    return store->decide(proposal_id, t);
}

std::expected<std::vector<RootIssue>, std::string> reconcile(const ArenaSession& s, bool apply,
                                                            std::string_view now) {
    std::optional<StoreLock> lock;
    if (apply && std::filesystem::exists(ProposalStore::path_for(s.arena().path()))) {
        lock.emplace(s);
        if (!lock->error().empty()) return std::unexpected(lock->error());
    }
    auto store = load_proposals(s);
    if (!store) return std::unexpected("proposal store unusable: " + store.error());
    const auto inc = session_incarnations(s);
    const std::string when = now.empty() ? utc_now() : std::string(now);
    std::vector<RootIssue> out;
    std::vector<std::string> ids;
    for (const auto& set : store->sets())
        for (const auto& p : set.proposals)
            if (store->effective_state(p, when) == ProposalState::Accepted) ids.push_back(p.id);
    for (const auto& id : ids) {
        const Proposal* p = store->find(id);
        const std::string why = root_problem(s, *p, store->set_of(id)->method, inc);
        if (why.empty()) continue;
        out.push_back(RootIssue{.proposal = id, .reason = why});
        if (!apply) continue;
        ProposalStore::Transition t;
        t.to = ProposalState::Suspended;
        t.actor = "system";
        t.rationale = "root missing: " + why;
        t.now = when;
        if (auto d = store->decide(id, t); !d) return std::unexpected(d.error());
    }
    return out;
}

std::expected<std::vector<OverlayDisposition>, std::string>
accepted_overlay(const ArenaSession& s, uint64_t absolute, std::string_view now) {
    auto store = load_proposals(s);
    if (!store) return std::unexpected("proposal store unusable: " + store.error());
    const std::string when = now.empty() ? utc_now() : std::string(now);
    const core::Graph& g = baseline_of(s);
    std::vector<OverlayCandidate> cands;
    for (const auto& set : store->sets()) {
        for (const auto& p : set.proposals) {
            if (!(store->grants(p, when) & kGrantNavigate)) continue;  // ID-03: shown only when navigation is granted
            const auto u = s.node_of(p.a.entity);
            const auto v = s.node_of(p.b.entity);
            if (!u || !v) continue;
            cands.push_back(OverlayCandidate{
                .u = *u, .v = *v, .utility = p.score,
                .key = core::relation_key(p.a.entity, p.b.entity, core::EdgeType::Hallucinated, true, true),
                .id = p.id});
        }
    }
    return select_overlay(g, std::move(cands), absolute);
}

std::vector<std::pair<EntityId, EntityId>>
rank_granted_pairs(const ProposalStore& store, const IncarnationFn& incarnation, std::string_view now) {
    std::vector<std::pair<EntityId, EntityId>> out;
    for (const auto& g : rank_grants(store, incarnation, now)) out.emplace_back(g.a, g.b);
    return out;
}

std::vector<RankGrant> rank_grants(const ProposalStore& store, const IncarnationFn& incarnation,
                                   std::string_view now) {
    std::vector<RankGrant> out;
    for (const auto& set : store.sets())
        for (const auto& p : set.proposals) {
            if (!(store.grants(p, now) & kGrantRank)) continue;
            if (incarnation(p.a.entity) != p.a.inc || incarnation(p.b.entity) != p.b.inc) continue;
            RankGrant g{p.a.entity, p.b.entity, {}};
            for (auto it = p.history.rbegin(); it != p.history.rend(); ++it)
                if (it->to == ProposalState::Accepted) {
                    g.validated_at = it->at;
                    break;
                }
            out.push_back(std::move(g));
        }
    return out;
}

double retrieval_weight(double age, double half_life) noexcept {
    return std::exp2(-std::max(0.0, age) / half_life);
}

std::string proposal_json(const ProposalStore& store, const Proposal& p, std::string_view now) {
    util::JsonWriter w;
    w.begin_object();
    w.key("id");        w.value(p.id);
    w.key("a");         write_ref(w, p.a);
    w.key("b");         write_ref(w, p.b);
    w.key("score");     w.value(p.score);
    w.key("paths");     w.value(p.paths);
    w.key("internal");  w.value(p.internal);
    w.key("witnesses"); write_witnesses(w, p.witnesses);
    w.key("roots");
    w.begin_array();
    for (const auto& r : p.roots) w.value(r);
    w.end_array();
    w.key("independent_roots"); w.value(static_cast<uint64_t>(p.roots.size()));
    w.key("unknown_witnesses"); w.value(p.unknown_witnesses);
    w.key("eligible");  w.value(p.eligible());
    w.key("ineligible_reason");
    w.value(p.eligible() ? std::string()
                         : std::string("no independent root: every witness shares an "
                                       "endpoint's evidence family or has no recorded provenance"));
    w.key("lineage");   w.value(p.lineage);
    w.key("prior");     w.value(p.prior);
    w.key("state");     w.value(proposal_state_name(store.effective_state(p, now)));
    w.key("recorded_state"); w.value(proposal_state_name(p.state));
    w.key("revision");  w.value(p.revision);
    w.key("history");
    w.begin_array();
    for (const auto& d : p.history) {
        w.begin_object();
        w.key("to");          w.value(proposal_state_name(d.to));
        w.key("revision");    w.value(d.revision);
        w.key("actor");       w.value(d.actor);
        w.key("op_id");       w.value(d.op_id);
        w.key("rationale");   w.value(d.rationale);
        w.key("evidence");
        w.begin_array();
        for (const auto& e : d.evidence) w.value(e);
        w.end_array();
        w.key("valid_until"); w.value(d.valid_until);
        if (d.to == ProposalState::Accepted) {
            w.key("grants"); w.value(grant_names(d.grants));
        }
        w.key("at");          w.value(d.at);
        w.end_object();
    }
    w.end_array();
    w.key("grants"); w.value(grant_names(store.grants(p, now)));
    w.end_object();
    return w.take();
}

}  // namespace apeiron::systems
