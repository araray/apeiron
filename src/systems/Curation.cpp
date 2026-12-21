// src/systems/Curation.cpp
// ============================================================================
// Apeiron — Curation System Implementation (T2-11)
// ============================================================================
//
// See Curation.hpp for the design record (store-rewrite consistency,
// node-index shift on delete, provenance log format, HNSW staleness).
//
// Every mutating op follows the same shape:
//   1. guard: writable session, live entity/ies
//   2. declare the change: a relation delta applied to the committed set
//      AND the working graph (link/unlink/delete), or a component-column
//      write (tag/note/edit-meta)
//   3. publish exactly that: relation ops flush, persist the COMMITTED
//      set, flush again (persist failure fails the op); field ops only
//      flush. The working graph is never serialized here (spec T13).
//   4. append one provenance line beside the arena
//
// ============================================================================

#include "apeiron/systems/Curation.hpp"
#include "apeiron/systems/Lineage.hpp"
#include "apeiron/systems/Proposals.hpp"
#include "apeiron/core/EdgeStore.hpp"
#include "apeiron/core/WriteJournal.hpp"
#include "apeiron/systems/Ingest.hpp"
#include "apeiron/util/Json.hpp"

#include <confy/Value.hpp>

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <fstream>
#include <iostream>
#include <set>
#include <filesystem>
#include <sstream>
#include <stdexcept>

namespace apeiron::systems {

namespace {

/// PRD-04: every mutation states the object it changes and the lifetime of
/// that change, on its own line after the outcome.
std::string effect(const std::string& object, const std::string& lifetime) {
    return "\neffect: changes " + object + "; lasts " + lifetime;
}

}  // namespace

namespace {

// ---- Small JSON / time helpers ----------------------------------------------

/// Escape `s` into a JSON string BODY (no surrounding quotes).
std::string json_escape(std::string_view s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (const char c : s) {
        switch (c) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b";  break;
            case '\f': out += "\\f";  break;
            case '\n': out += "\\n";  break;
            case '\r': out += "\\r";  break;
            case '\t': out += "\\t";  break;
            default:
                if (static_cast<unsigned char>(c) < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof buf, "\\u%04x",
                                 static_cast<unsigned>(
                                     static_cast<unsigned char>(c)));
                    out += buf;
                } else {
                    out += c;
                }
        }
    }
    return out;
}

/// ISO-8601 UTC timestamp of now: "YYYY-MM-DDTHH:MM:SSZ".
std::string now_iso8601() {
    const std::time_t t = std::time(nullptr);
    std::tm tm{};
    if (const std::tm* res = std::gmtime(&t)) {
        tm = *res;
    }
    char buf[32];
    if (std::strftime(buf, sizeof buf, "%Y-%m-%dT%H:%M:%SZ", &tm) == 0) {
        return {};
    }
    return buf;
}

/// Compact number text for provenance args (default precision, no trailing 0s).
std::string json_number(double v) {
    std::ostringstream oss;
    oss << v;
    return oss.str();
}

/// JSON array text of a string list: ["a","b"].
std::string json_string_array(std::span<const std::string> items) {
    std::string out = "[";
    for (std::size_t i = 0; i < items.size(); ++i) {
        if (i > 0) out += ',';
        out += '"';
        out += json_escape(items[i]);
        out += '"';
    }
    out += ']';
    return out;
}

// ---- Component resolution -----------------------------------------------------

/// Find a registered column WITHOUT registering (read-only safe).
std::optional<ComponentTypeId>
find_component(const core::HyperArena& arena, std::string_view name) {
    return arena.components().find(name);
}

/// Find the ListRef column `name`, registering it when the arena is writable
/// and the column is absent (the ensure_* pattern).
std::optional<ComponentTypeId>
ensure_list_component(core::HyperArena& arena, std::string_view name) {
    if (auto found = arena.components().find(name)) {
        return found;
    }
    if (arena.read_only()) {
        return std::nullopt;
    }
    return arena.components().register_component<ListRef>(name);
}

// ---- Op plumbing -----------------------------------------------------------

/// Relation ops refuse a withheld store before any change: its records
/// failed verification and must stay recoverable (spec v1.1 T14). Field
/// ops (tags, notes, metadata) never touch the store and stay allowed.
std::expected<void, std::string> require_relations(ArenaSession& session) {
    if (session.graph_source() == ArenaSession::GraphSource::Withheld) {
        return std::unexpected("edge store withheld: " +
                               session.graph_source_detail());
    }
    return {};
}

/// Shared guard for two-entity ops: writable session + both entities live.
struct NodePair {
    uint32_t a;
    uint32_t b;
};

std::expected<NodePair, std::string>
resolve_pair(ArenaSession& session, EntityId a, EntityId b) {
    if (session.arena().read_only()) {
        return std::unexpected("arena is open read-only");
    }
    const auto na = session.node_of(a);
    const auto nb = session.node_of(b);
    if (!na) {
        return std::unexpected("entity " + std::to_string(a) +
                               " is not alive");
    }
    if (!nb) {
        return std::unexpected("entity " + std::to_string(b) +
                               " is not alive");
    }
    return NodePair{*na, *nb};
}

/// Shared guard for single-entity ops.
std::expected<uint32_t, std::string>
resolve_node(ArenaSession& session, EntityId id) {
    auto pair = resolve_pair(session, id, id);
    if (!pair) {
        return std::unexpected(pair.error());
    }
    return pair->a;
}

/// Relation ops: flush, publish the session's COMMITTED relation set into
/// the edge store, flush again, and wrap `message` as the op result.
/// Persist failure fails the op (the first flush has already put the op's
/// own writes durably on disk). Session-only working-graph changes
/// (predictions, flow state) are not part of the committed set, so they
/// cannot ride along (spec v1.1 PRD-04 / T13).
CurationResult finish_relations(ArenaSession& session, std::string message) {
    session.arena().flush();
    if (!session.persist_committed()) {
        return std::unexpected("edge persistence failed (store left as-is)");
    }
    session.arena().flush();
    return message;
}

/// Field ops (tags, notes, metadata): flush the op's own column and blob
/// writes. The edge store is not touched at all.
CurationResult finish_fields(ArenaSession& session, std::string message) {
    session.arena().flush();
    session.note_field_change();
    return message;
}

/// Append the op's provenance line (best-effort: a warning, never a failure).
void log_op(const ArenaSession& session, std::string_view op,
           EntityId entity, const std::string& args) {
    // Deliberate discard: a failed append already warned on stderr, and the
    // provenance log must never fail the curation op itself.
    (void)append_provenance_line(session.arena().path(), op, entity, args);
}

/// Write a ListRef for `id` pointing at `blob`, through column `name`.
CurationResult
store_list_ref(ArenaSession& session, EntityId id,
              const std::optional<ComponentTypeId>& comp,
              std::string_view column_name,
              const std::string& blob) {
    auto& arena = session.arena();
    const auto resolved = comp ? comp : ensure_list_component(arena, column_name);
    if (!resolved) {
        return std::unexpected(std::string(column_name) +
                               " column unavailable (read-only or full)");
    }
    auto off = arena.blob_append(blob);
    if (!off) {
        return std::unexpected("blob heap full (" +
                               std::string(column_name) + ")");
    }
    auto* ref = arena.components().get<ListRef>(*resolved, id);
    if (!ref) {
        return std::unexpected("entity " + std::to_string(id) +
                               " out of component capacity");
    }
    ref->offset = *off;
    ref->length = static_cast<uint32_t>(blob.size());
    ref->_pad = 0;
    return {};
}

/// Parse a stored JSON string-array blob into strings (tolerant: a corrupt
/// or wrong-shaped blob yields an empty list).
std::vector<std::string>
parse_string_blob(std::string_view blob) {
    std::vector<std::string> out;
    if (blob.empty()) {
        return out;
    }
    confy::Value arr;
    try {
        arr = confy::Value::parse(blob);
    } catch (const std::exception&) {
        return out;
    }
    if (!arr.is_array()) {
        return out;
    }
    for (const auto& v : arr) {
        if (v.is_string()) {
            out.push_back(v.get<std::string>());
        }
    }
    return out;
}

/// Read an entity's ListRef blob (nullopt when the column is absent or the
/// entity has no reference).
std::optional<std::string>
read_list_blob(const ArenaSession& session, EntityId id,
               std::string_view column_name) {
    const auto comp = find_component(session.arena(), column_name);
    if (!comp) {
        return std::nullopt;
    }
    const auto cap = session.arena().entities().capacity();
    if (id >= cap) {
        return std::nullopt;
    }
    const auto* ref =
        session.arena().components().get<ListRef>(*comp, id);
    if (!ref || ref->length == 0) {
        return std::nullopt;
    }
    return std::string(
        session.arena().blob_read_string(ref->offset, ref->length));
}

} // anonymous namespace

// ---- Provenance log ---------------------------------------------------------

std::filesystem::path
provenance_log_path(const std::filesystem::path& arena_path) {
    std::filesystem::path log = arena_path;
    log += ".log";
    return log;
}

bool append_provenance_line(const std::filesystem::path& arena_path,
                           std::string_view op, EntityId entity,
                           std::string_view args_json) {
    const auto path = provenance_log_path(arena_path);
    std::ofstream out(path, std::ios::app);
    if (!out) {
        std::cerr << "Warning: cannot write provenance log: " << path
                  << "\n";
        return false;
    }
    // Hand-rolled fixed-key-order JSON (a library dump would sort the keys
    // alphabetically); args_json is already a complete object body.
    out << "{\"op\":\"" << op << "\",\"entity\":" << entity
        << ",\"args\":" << (args_json.empty() ? "{}" : args_json)
        << ",\"timestamp\":\"" << now_iso8601() << "\"}\n";
    return static_cast<bool>(out);
}

// ---- Edge curation ---------------------------------------------------------

namespace {

/// The graph a relation op reads: the committed set when the session has
/// one (writable), otherwise the working graph.
const core::Graph& relation_probe(ArenaSession& session) {
    return session.committed_graph() ? *session.committed_graph() : session.graph();
}

/// The (u, v, t) arc, visible or suppressed; nullptr when absent.
const core::HalfEdge* find_relation(const core::Graph& g, uint32_t u, uint32_t v,
                                    core::EdgeType t) {
    if (u >= g.num_nodes() || v >= g.num_nodes()) return nullptr;
    for (const auto& e : g.neighbors(u))
        if (e.target == v && e.type == t) return &e;
    for (const auto& e : g.suppressed(u, v))
        if (e.type == t) return &e;
    return nullptr;
}

/// Replace the symmetric (a, b, t) relation's weight in both directions.
void reweight_relation(core::Graph& g, uint32_t a, uint32_t b, core::EdgeType t, float w) {
    g.remove_relation(a, b, t);
    if (a != b) g.remove_relation(b, a, t);
    g.add_edge(a, b, w, 1.0f / (1.0f + w), t);
}

std::string id_list(const std::vector<uint64_t>& ids) {
    std::string out;
    for (const auto id : ids) {
        if (!out.empty()) out += ',';
        out += std::to_string(id);
    }
    return out;
}

/// End every assertion in `ids` (after the store change was published).
/// Returns an error naming the ones whose end could not be recorded.
std::expected<void, std::string> end_all(AssertionLedger& led, const std::vector<uint64_t>& ids,
                                         AssertionState st, std::string_view reason,
                                         std::string_view actor) {
    std::string failed;
    for (const auto id : ids) {
        if (auto r = led.end(id, st, reason, actor, ""); !r) {
            failed += (failed.empty() ? "" : "; ") + r.error();
        }
    }
    if (!failed.empty()) {
        return std::unexpected("the relation change was published but the assertion ledger "
                               "could not record it (" + failed +
                               "); `aprn relations` reports the disagreement");
    }
    return {};
}

/// LINK for any relation type: record an assertion, then make the relation
/// present at the aggregated (maximum) weight and publish.
CurationResult assert_link(ArenaSession& session, EntityId a, EntityId b, float weight,
                           core::EdgeType t, const AssertOptions& opts, bool legacy_log) {
    if (!std::isfinite(weight) || weight <= 0.0f) {
        return std::unexpected("weight must be a positive finite number");
    }
    if (auto ok = require_relations(session); !ok) {
        return std::unexpected(ok.error());
    }
    auto nodes = resolve_pair(session, a, b);
    if (!nodes) {
        return std::unexpected(nodes.error());
    }
    auto ledger = load_assertions(session);
    if (!ledger) {
        return std::unexpected("assertion ledger unusable: " + ledger.error());
    }
    const auto inc = session_incarnations(session);
    const std::string tname = util::edge_type_name(static_cast<uint8_t>(t));

    if (const Assertion* prev = ledger->find_op(opts.op_id)) {
        if (prev->about(a, b, t) && prev->weight == weight) {
            return "already recorded as assertion " + std::to_string(prev->id) + " (op_id " +
                   opts.op_id + "); nothing changed";
        }
        return std::unexpected("op_id " + opts.op_id + " already names assertion " +
                               std::to_string(prev->id) + ", a different link; nothing changed");
    }

    const core::Graph& probe = relation_probe(session);
    const core::HalfEdge* fwd = find_relation(probe, nodes->a, nodes->b, t);
    const core::HalfEdge* bwd = find_relation(probe, nodes->b, nodes->a, t);
    const bool present = fwd && bwd;
    const float old_weight = present ? fwd->weight : 0.0f;
    const auto active = ledger->active(a, b, t, inc);

    Assertion base;
    base.src = a;
    base.dst = b;
    base.src_inc = inc(a).value_or(0);
    base.dst_inc = inc(b).value_or(0);
    base.type = t;
    base.symmetric = true;

    std::vector<uint64_t> recorded;
    float target = std::max(aggregate_weight(active), weight);
    if (present && active.empty()) {
        // The relation predates the ledger: say so instead of inventing an
        // origin, so withdrawing this link does not remove it.
        Assertion legacy = base;
        legacy.weight = old_weight > 0.0f ? old_weight : weight;
        legacy.recorded = false;
        legacy.op = "unrecorded";
        legacy.rationale = "relation present before its first recorded assertion";
        auto id = ledger->record(legacy);
        if (!id) return std::unexpected("assertion ledger: " + id.error());
        recorded.push_back(*id);
        target = std::max(target, legacy.weight);
    }
    Assertion mine = base;
    mine.weight = weight;
    mine.actor = opts.actor;
    mine.op = opts.op;
    mine.op_id = opts.op_id;
    mine.rationale = opts.rationale;
    mine.evidence = opts.evidence;
    auto my_id = ledger->record(mine);
    if (!my_id) {
        // Nothing reached the store; a placeholder above records a fact
        // that holds either way.
        return std::unexpected("assertion ledger: " + my_id.error());
    }
    recorded.push_back(*my_id);

    const bool changes = !present || target != old_weight;
    if (changes) {
        session.apply_relation_delta([&](core::Graph& g, bool) {
            if (!present) {
                g.add_edge(nodes->a, nodes->b, weight, 1.0f / (1.0f + weight), t);
            } else {
                reweight_relation(g, nodes->a, nodes->b, t, target);
            }
        });
    }
    std::string msg = "linked " + std::to_string(a) + " <-> " + std::to_string(b) + " (" +
                      tname + ", weight " + json_number(weight) + ") as assertion " +
                      std::to_string(*my_id);
    if (present) {
        msg += " — the relation was already present; " +
               std::to_string(active.size() + recorded.size()) + " assertion(s) now support it";
    }
    msg += effect("the committed " + tname + " relation " + std::to_string(a) + " <-> " + std::to_string(b) +
                      " and the assertion ledger (no text, vector, tag or note)",
                  "in the arena until its assertions are withdrawn or the relation is unlinked");
    auto done = finish_relations(session, std::move(msg));
    if (!done) {
        // Undo in memory, and end what was recorded: the store kept its
        // previous contents.
        if (changes) {
            session.apply_relation_delta([&](core::Graph& g, bool) {
                if (!present) {
                    g.remove_relation(nodes->a, nodes->b, t);
                    if (nodes->a != nodes->b) g.remove_relation(nodes->b, nodes->a, t);
                } else {
                    reweight_relation(g, nodes->a, nodes->b, t, old_weight);
                }
            });
        }
        (void)end_all(*ledger, recorded, AssertionState::Withdrawn, "publication failed",
                      opts.actor);
        return done;
    }
    std::string args = "{\"a\":" + std::to_string(a) + ",\"b\":" + std::to_string(b) +
                       ",\"weight\":" + json_number(weight);
    if (!legacy_log) args += ",\"type\":\"" + tname + "\"";
    args += ",\"assertion\":" + std::to_string(*my_id) + "}";
    log_op(session, "link", a, args);
    return done;
}

} // namespace

std::expected<AssertionLedger, std::string> load_assertions(const ArenaSession& session) {
    return AssertionLedger::load(session.arena().path(),
                                 core::arena_id_hex(session.arena().superblock()));
}

IncarnationFn session_incarnations(const ArenaSession& session) {
    return [&session](EntityId e) -> std::optional<uint32_t> {
        if (!session.arena().entities().is_alive(e)) return std::nullopt;
        if (auto i = session.incarnation(e)) return i;
        return 0u;  // alive without an indexed vector: its first row
    };
}

std::expected<PairReport, std::string>
relations_between(const ArenaSession& session, EntityId a, EntityId b) {
    const auto na = session.node_of(a);
    const auto nb = session.node_of(b);
    if (!na) return std::unexpected("entity " + std::to_string(a) + " is not alive");
    if (!nb) return std::unexpected("entity " + std::to_string(b) + " is not alive");
    auto ledger = load_assertions(session);
    if (!ledger) return std::unexpected("assertion ledger unusable: " + ledger.error());
    const auto inc = session_incarnations(session);
    const core::Graph& g =
        session.committed_graph() ? *session.committed_graph() : session.graph();
    PairReport rep;
    for (uint8_t tv = 0; tv <= static_cast<uint8_t>(core::EdgeType::Manual); ++tv) {
        const auto t = static_cast<core::EdgeType>(tv);
        const core::HalfEdge* f = find_relation(g, *na, *nb, t);
        const core::HalfEdge* r = find_relation(g, *nb, *na, t);
        const auto act = ledger->active(a, b, t, inc);
        if (!f && !r && act.empty()) continue;
        PairRelation pr;
        pr.type = t;
        pr.forward = f != nullptr;
        pr.backward = r != nullptr;
        pr.weight = f ? f->weight : (r ? r->weight : 0.0f);
        for (const auto& e : g.neighbors(*na))
            if (e.target == *nb && e.type == t) pr.visible = true;
        for (const auto& e : g.neighbors(*nb))
            if (e.target == *na && e.type == t) pr.visible = true;
        for (const auto* x : act) pr.assertions.push_back(x->id);
        pr.unrecorded = (f || r) && act.empty();
        rep.relations.push_back(std::move(pr));
    }
    std::sort(rep.relations.begin(), rep.relations.end(), [](const auto& x, const auto& y) {
        return core::relation_precedence(x.type) > core::relation_precedence(y.type);
    });
    for (const auto* x : ledger->history(a, b)) rep.history.push_back(*x);
    const auto node_of = [&session](EntityId e) { return session.node_of(e); };
    for (auto& issue : ledger->check(g, inc, node_of)) {
        const Assertion* x = ledger->find(issue.id);
        if (x && ((x->src == a && x->dst == b) || (x->src == b && x->dst == a)))
            rep.issues.push_back(std::move(issue));
    }
    return rep;
}

static CurationResult link_now(ArenaSession& session, EntityId a, EntityId b, float weight,
                    const AssertOptions& opts) {
    return assert_link(session, a, b, weight, core::EdgeType::Manual, opts, /*legacy_log=*/true);
}

static CurationResult link_typed_now(ArenaSession& session, EntityId a, EntityId b,
                          float weight, uint8_t type, const AssertOptions& opts) {
    // Manual keeps the exact T2-11 provenance shape (no "type" field).
    if (type == static_cast<uint8_t>(core::EdgeType::Manual)) {
        return link(session, a, b, weight, opts);
    }
    if (type > static_cast<uint8_t>(core::EdgeType::Manual)) {
        return std::unexpected("unknown edge type");
    }
    return assert_link(session, a, b, weight, static_cast<core::EdgeType>(type), opts,
                       /*legacy_log=*/false);
}

static CurationResult unlink_assertion_now(ArenaSession& session, uint64_t id, std::string_view reason,
                                std::string_view actor) {
    if (auto ok = require_relations(session); !ok) {
        return std::unexpected(ok.error());
    }
    if (session.arena().read_only()) {
        return std::unexpected("arena is open read-only");
    }
    auto ledger = load_assertions(session);
    if (!ledger) {
        return std::unexpected("assertion ledger unusable: " + ledger.error());
    }
    const Assertion* x = ledger->find(id);
    if (!x) {
        return std::unexpected("no assertion " + std::to_string(id));
    }
    if (x->state != AssertionState::Active) {
        return std::unexpected("assertion " + std::to_string(id) + " is already " +
                               assertion_state_name(x->state) + "; nothing changed");
    }
    const Assertion a = *x;
    const auto inc = session_incarnations(session);
    const std::string why = reason.empty() ? std::string("withdrawn") : std::string(reason);
    const auto si = inc(a.src);
    const auto di = inc(a.dst);
    if (!si || !di || *si != a.src_inc || *di != a.dst_inc) {
        // The row it named is gone or was recycled: it supports nothing.
        if (auto r = ledger->end(id, AssertionState::Retired, "endpoint row is gone", actor, "");
            !r) {
            return std::unexpected(r.error());
        }
        return "assertion " + std::to_string(id) + " named a row that is gone; retired it, no "
               "relation changed";
    }
    auto nodes = resolve_pair(session, a.src, a.dst);
    if (!nodes) {
        return std::unexpected(nodes.error());
    }
    std::vector<const Assertion*> others;
    for (const auto* o : ledger->active(a.src, a.dst, a.type, inc))
        if (o->id != id) others.push_back(o);
    const core::Graph& probe = relation_probe(session);
    const core::HalfEdge* fwd = find_relation(probe, nodes->a, nodes->b, a.type);
    const float old_weight = fwd ? fwd->weight : 0.0f;
    const float left = aggregate_weight(others);
    const std::string tname = util::edge_type_name(static_cast<uint8_t>(a.type));
    std::string msg;
    if (others.empty()) {
        session.apply_relation_delta([&](core::Graph& g, bool) {
            g.remove_relation(nodes->a, nodes->b, a.type);
            if (a.symmetric && nodes->a != nodes->b) g.remove_relation(nodes->b, nodes->a, a.type);
        });
        msg = "withdrew assertion " + std::to_string(id) + "; it was the last support of the " +
              tname + " relation " + std::to_string(a.src) + " <-> " + std::to_string(a.dst) +
              ", which was removed" +
              effect("the assertion ledger and the committed relation", "in the arena");
    } else {
        if (fwd && left != old_weight) {
            session.apply_relation_delta([&](core::Graph& g, bool) {
                reweight_relation(g, nodes->a, nodes->b, a.type, left);
            });
        }
        std::vector<uint64_t> ids;
        for (const auto* o : others) ids.push_back(o->id);
        msg = "withdrew assertion " + std::to_string(id) + "; the " + tname + " relation " +
              std::to_string(a.src) + " <-> " + std::to_string(a.dst) +
              " stays, supported by assertion(s) " + id_list(ids) + " (weight " +
              json_number(left) + ")" +
              effect("the assertion ledger and, at most, the relation's weight", "in the arena");
    }
    auto done = finish_relations(session, std::move(msg));
    if (!done) {
        return done;
    }
    if (auto e = end_all(*ledger, {id}, AssertionState::Withdrawn, why, actor); !e) {
        return std::unexpected(e.error());
    }
    log_op(session, "unlink", a.src,
           "{\"a\":" + std::to_string(a.src) + ",\"b\":" + std::to_string(a.dst) +
               ",\"type\":\"" + tname + "\",\"assertion\":" + std::to_string(id) + "}");
    return done;
}

static CurationResult unlink_now(ArenaSession& session, EntityId a, EntityId b) {
    if (auto ok = require_relations(session); !ok) {
        return std::unexpected(ok.error());
    }
    auto nodes = resolve_pair(session, a, b);
    if (!nodes) {
        return std::unexpected(nodes.error());
    }
    auto ledger = load_assertions(session);
    if (!ledger) {
        return std::unexpected("assertion ledger unusable: " + ledger.error());
    }
    std::vector<uint64_t> ending;
    for (const auto* x : ledger->active_on_pair(a, b, session_incarnations(session)))
        ending.push_back(x->id);

    // Sever EVERY half-edge between the two nodes, all types, both
    // directions (a pair can hold several typed half-edges per direction).
    // The reported count is the committed pass's: it describes what the
    // published store loses, not session-only working edges.
    uint32_t severed = 0;
    session.apply_relation_delta([&](core::Graph& g, bool is_committed) {
        uint32_t n = 0;
        while (g.remove_directed_edge(nodes->a, nodes->b)) {
            ++n;
        }
        if (nodes->a != nodes->b) {
            while (g.remove_directed_edge(nodes->b, nodes->a)) {
                ++n;
            }
        }
        if (is_committed || session.committed_graph() == nullptr) {
            severed = n;
        }
    });

    std::string msg =
        severed > 0
            ? "unlinked " + std::to_string(a) + " <-> " + std::to_string(b) +
                  " (" + std::to_string(severed) + " half-edges severed)"
            : "no edge between " + std::to_string(a) + " and " +
                  std::to_string(b) + " — nothing changed";
    if (!ending.empty()) msg += "; withdrew assertion(s) " + id_list(ending);
    if (severed > 0)
        msg += effect("every relation between " + std::to_string(a) + " and " + std::to_string(b) +
                          " in the committed set, and their assertions",
                      "in the arena; a later link is a new assertion");
    auto done = finish_relations(session, std::move(msg));
    if (!done) {
        return done;
    }
    if (auto e = end_all(*ledger, ending, AssertionState::Withdrawn, "unlink all", "api"); !e) {
        return std::unexpected(e.error());
    }
    log_op(session, "unlink", a,
          "{\"a\":" + std::to_string(a) + ",\"b\":" + std::to_string(b) +
              ",\"severed\":" + std::to_string(severed) + "}");
    return done;
}

static CurationResult unlink_relation_now(ArenaSession& session, EntityId a, EntityId b,
                               uint8_t type) {
    if (type > static_cast<uint8_t>(core::EdgeType::Manual)) {
        return std::unexpected("unknown edge type");
    }
    if (auto ok = require_relations(session); !ok) {
        return std::unexpected(ok.error());
    }
    auto nodes = resolve_pair(session, a, b);
    if (!nodes) {
        return std::unexpected(nodes.error());
    }
    const auto t = static_cast<core::EdgeType>(type);
    auto ledger = load_assertions(session);
    if (!ledger) {
        return std::unexpected("assertion ledger unusable: " + ledger.error());
    }
    std::vector<uint64_t> ending;
    for (const auto* x : ledger->active(a, b, t, session_incarnations(session)))
        ending.push_back(x->id);
    uint32_t removed = 0;
    std::size_t left = 0;  // Relations still on the pair (committed pass)
    session.apply_relation_delta([&](core::Graph& g, bool is_committed) {
        uint32_t n = 0;
        if (g.remove_relation(nodes->a, nodes->b, t)) ++n;
        if (nodes->a != nodes->b && g.remove_relation(nodes->b, nodes->a, t)) ++n;
        if (is_committed || session.committed_graph() == nullptr) {
            removed = n;
            left = (g.has_edge(nodes->a, nodes->b) ? 1u : 0u) +
                   g.suppressed(nodes->a, nodes->b).size();
        }
    });

    const std::string tname = util::edge_type_name(type);
    std::string msg =
        removed > 0
            ? "unlinked " + std::to_string(a) + " <-> " + std::to_string(b) + " (" + tname +
                  ", " + std::to_string(removed) + " half-edges removed; " +
                  std::to_string(left) + " other relation(s) remain)"
            : "no " + tname + " relation between " + std::to_string(a) + " and " +
                  std::to_string(b) + " — nothing changed";
    if (!ending.empty()) msg += "; withdrew assertion(s) " + id_list(ending);
    if (removed > 0)
        msg += effect("the committed " + tname + " relation between " + std::to_string(a) + " and " +
                          std::to_string(b) + " and its assertions",
                      "in the arena; a later link is a new assertion");
    auto done = finish_relations(session, std::move(msg));
    if (!done) {
        return done;
    }
    if (auto e = end_all(*ledger, ending, AssertionState::Withdrawn, "unlink type", "api"); !e) {
        return std::unexpected(e.error());
    }
    log_op(session, "unlink", a,
          "{\"a\":" + std::to_string(a) + ",\"b\":" + std::to_string(b) +
              ",\"type\":\"" + tname + "\",\"severed\":" + std::to_string(removed) + "}");
    return done;
}

static CurationResult set_relation_weight_now(ArenaSession& session, EntityId a, EntityId b,
                                   uint8_t type, float weight) {
    if (type > static_cast<uint8_t>(core::EdgeType::Manual)) {
        return std::unexpected("unknown edge type");
    }
    if (!std::isfinite(weight) || weight <= 0.0f) {
        return std::unexpected("weight must be a positive finite number");
    }
    if (auto ok = require_relations(session); !ok) {
        return std::unexpected(ok.error());
    }
    auto nodes = resolve_pair(session, a, b);
    if (!nodes) {
        return std::unexpected(nodes.error());
    }
    const auto t = static_cast<core::EdgeType>(type);
    const std::string tname = util::edge_type_name(type);
    // Check first, change nothing on a refusal.
    const core::Graph& probe =
        session.committed_graph() ? *session.committed_graph() : session.graph();
    const auto holds = [&](uint32_t u, uint32_t v) {
        for (const auto& e : probe.neighbors(u))
            if (e.target == v && e.type == t) return true;
        for (const auto& e : probe.suppressed(u, v))
            if (e.type == t) return true;
        return false;
    };
    if (!holds(nodes->a, nodes->b) || !holds(nodes->b, nodes->a)) {
        return std::unexpected("no " + tname + " relation in both directions between " +
                               std::to_string(a) + " and " + std::to_string(b) +
                               "; nothing changed");
    }
    const float length = 1.0f / (1.0f + weight);
    session.apply_relation_delta([&](core::Graph& g, bool) {
        g.remove_relation(nodes->a, nodes->b, t);
        g.remove_relation(nodes->b, nodes->a, t);
        g.add_edge(nodes->a, nodes->b, weight, length, t);
    });
    auto ledger = load_assertions(session);
    if (!ledger) {
        return std::unexpected("assertion ledger unusable: " + ledger.error());
    }
    std::vector<uint64_t> revising;
    for (const auto* x : ledger->active(a, b, t, session_incarnations(session)))
        revising.push_back(x->id);
    auto done = finish_relations(
        session, "weight set: " + std::to_string(a) + " <-> " + std::to_string(b) + " (" +
                     tname + ") = " + json_number(weight) +
                     effect("the weight and length of the committed " + tname + " relation " + std::to_string(a) +
                                " <-> " + std::to_string(b) + " and its assertions' recorded weight",
                            "in the arena until the weight is set again"));
    if (!done) {
        return done;
    }
    // The relation's weight is the maximum of its assertions' weights, so
    // each supporting assertion gets a new version at the edited weight.
    for (const auto id : revising) {
        if (auto r = ledger->revise(id, weight, "api", ""); !r) {
            return std::unexpected("weight published but the assertion ledger could not record "
                                   "it: " + r.error());
        }
    }
    log_op(session, "reweight", a,
          "{\"a\":" + std::to_string(a) + ",\"b\":" + std::to_string(b) +
              ",\"weight\":" + json_number(weight) + ",\"type\":\"" + tname + "\"}");
    return done;
}

// ---- Entity deletion --------------------------------------------------------

static CurationResult delete_entity_now(ArenaSession& session, EntityId id) {
    auto& arena = session.arena();
    if (arena.read_only()) {
        return std::unexpected("arena is open read-only");
    }
    if (session.graph_source() == ArenaSession::GraphSource::Withheld) {
        return std::unexpected("edge store withheld: " +
                               session.graph_source_detail());
    }
    if (!arena.entities().is_alive(id)) {
        return std::unexpected("entity " + std::to_string(id) +
                               " is not alive");
    }
    auto node = session.node_of(id);
    if (!node) {
        return std::unexpected("entity " + std::to_string(id) +
                               " has no graph node");
    }
    // The row's assertions are retired with it (GRA-04): collected while
    // its incarnation is still known, ended after the store is published.
    auto ledger = load_assertions(session);
    if (!ledger) {
        return std::unexpected("assertion ledger unusable: " + ledger.error());
    }
    std::vector<uint64_t> retiring;
    for (const auto* x : ledger->active_touching(id, session_incarnations(session)))
        retiring.push_back(x->id);

    // 1. Count, then sever, every half-edge that touches the node
    //    (self-loops are visited once by for_each_edge).
    //    Applied to the committed set and the working graph alike; the
    //    reported count is the committed pass's.
    uint32_t severed = 0;
    session.apply_relation_delta([&](core::Graph& g, bool is_committed) {
        uint32_t n = 0;
        g.for_each_edge([&](uint32_t src, const core::HalfEdge& e) {
            const bool self_loop = (src == *node && e.target == *node);
            if (self_loop || src == *node || e.target == *node) {
                ++n;
            }
        });
        while (g.remove_directed_edge(*node, *node)) {
        }
        for (;;) {
            const auto nbrs = g.neighbors(*node);
            if (nbrs.empty()) {
                break;
            }
            const uint32_t t = nbrs.front().target;
            while (g.remove_directed_edge(*node, t)) {
            }
            if (t != *node) {
                while (g.remove_directed_edge(t, *node)) {
                }
            }
        }
        if (is_committed || session.committed_graph() == nullptr) {
            severed = n;
        }
    });

    // 2. Clear the curation component references so a recycled id
    //    inherits nothing (EntityManager::destroy leaves component
    //    bytes untouched).
    {
        auto& reg = arena.components();
        const auto cap = arena.entities().capacity();
        if (id < cap) {
            if (auto comp = reg.find(kTagsComponentName)) {
                if (auto* ref = reg.get<ListRef>(*comp, id)) {
                    *ref = ListRef{};
                }
            }
            if (auto comp = reg.find(kNotesComponentName)) {
                if (auto* ref = reg.get<ListRef>(*comp, id)) {
                    *ref = ListRef{};
                }
            }
            if (auto comp = reg.find(kMetadataComponentName)) {
                if (auto* ref =
                        reg.get<components::MetadataRef>(*comp, id)) {
                    *ref = components::MetadataRef{};
                }
            }
        }
    }

    // 3. Retire the entity's HNSW node(s) BEFORE the id can be recycled
    //    (spec T15: search never answers with a previous incarnation),
    //    then destroy; 4. re-express the session in the new node indexing
    //    (graph, entity index, communities, text-entry map).
    (void)session.hnsw().retire_entity(id);
    if (!arena.entities().destroy(id)) {
        return std::unexpected("entity destroy failed for " +
                               std::to_string(id));
    }
    if (!session.forget_entity(id)) {
        return std::unexpected("session re-indexing failed for entity " +
                               std::to_string(id));
    }

    // 5. Publish the committed set (already in the new indexing)
    //    + flush, then the provenance line.
    std::string msg = "deleted entity " + std::to_string(id) + " (" +
                       std::to_string(severed) +
                       " half-edges severed, store rewritten)";
    if (!retiring.empty()) msg += "; retired assertion(s) " + id_list(retiring);
    msg += effect("entity " + std::to_string(id) + ": its text, vector, tags, notes and metadata, its relations, "
                      "and its place in search",
                  "in the arena, and it cannot be undone: the row may be recycled");
    auto done = finish_relations(session, std::move(msg));
    if (!done) {
        return done;
    }
    if (auto e = end_all(*ledger, retiring, AssertionState::Retired, "entity deleted", "api"); !e) {
        return std::unexpected(e.error());
    }
    // EVO-01: acceptances that depended on this row lose a root and are
    // suspended until reviewed again.
    if (std::filesystem::exists(ProposalStore::path_for(session.arena().path()))) {
        auto rec = reconcile(session, true);
        if (!rec) {
            *done += "; proposals not checked: " + rec.error();
        } else if (!rec->empty()) {
            *done += "; suspended accepted proposal(s)";
            for (const auto& x : *rec) *done += " " + x.proposal;
        }
    }
    log_op(session, "delete", id,
          "{\"id\":" + std::to_string(id) +
              ",\"severed\":" + std::to_string(severed) + "}");
    return done;
}

// ---- Source retraction --------------------------------------------------------

std::expected<SourceDependents, std::string> source_dependents(const ArenaSession& session,
                                                                std::string_view source) {
    const auto hex = [](std::string_view s) {
        return s.size() == 64 && std::all_of(s.begin(), s.end(), [](char c) {
                   return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f');
               });
    };
    if (!hex(source)) return std::unexpected("a source is named by its digest or revision: 64 lowercase hex digits");
    SourceDependents out;
    out.source = std::string(source);
    const auto lineage = LineageIndex::load(session.arena().path());
    const core::Graph& g = session.committed_graph() ? *session.committed_graph() : session.graph();
    std::set<EntityId> mine;
    for (uint32_t n = 0; n < g.num_nodes(); ++n) {
        const EntityId e = g.node_entity(n);
        if (e == kInvalidEntity || !session.arena().entities().is_alive(e)) continue;
        const auto* p = lineage.find(e);
        const auto* src = p ? lineage.source(*p) : nullptr;
        if (src && (src->sha256 == source || src->revision == source)) mine.insert(e);
    }
    out.passages.assign(mine.begin(), mine.end());
    if (mine.empty()) return out;
    g.for_each_edge([&](uint32_t u, const core::HalfEdge& e) {
        if (mine.count(g.node_entity(u)) || mine.count(g.node_entity(e.target))) ++out.relations;
    });
    const auto inc = session_incarnations(session);
    if (auto ledger = load_assertions(session); ledger) {
        std::set<uint64_t> ids;
        for (const auto e : mine)
            for (const auto* x : ledger->active_touching(e, inc)) ids.insert(x->id);
        out.assertions.assign(ids.begin(), ids.end());
    } else {
        return std::unexpected("assertion ledger unusable: " + ledger.error());
    }
    if (std::filesystem::exists(ProposalStore::path_for(session.arena().path()))) {
        auto store = load_proposals(session);
        if (!store) return std::unexpected("proposal store unusable: " + store.error());
        const std::string now = utc_now();
        for (const auto& set : store->sets())
            for (const auto& p : set.proposals) {
                if (store->effective_state(p, now) != ProposalState::Accepted) continue;
                bool uses = mine.count(p.a.entity) || mine.count(p.b.entity);
                for (const auto& path : p.witnesses)
                    for (const auto& r : path) uses = uses || mine.count(r.entity);
                if (uses) out.proposals.push_back(p.id);
            }
    }
    return out;
}

static std::expected<SourceDependents, std::string> retract_source_now(ArenaSession& session, std::string_view source) {
    auto deps = source_dependents(session, source);
    if (!deps) return deps;
    for (const auto e : deps->passages) {
        auto r = delete_entity(session, e);
        if (!r) return std::unexpected("retracting passage " + std::to_string(e) + ": " + r.error());
    }
    return deps;
}

// ---- Tags -------------------------------------------------------------------

CurationResult set_tags(ArenaSession& session, EntityId id,
                        std::span<const std::string> tags) {
    auto node = resolve_node(session, id);
    if (!node) {
        return std::unexpected(node.error());
    }
    const std::string blob = json_string_array(tags);
    auto stored =
        store_list_ref(session, id, std::nullopt, kTagsComponentName, blob);
    if (!stored) {
        return std::unexpected(stored.error());
    }
    auto done = finish_fields(session,
                      "set " + std::to_string(tags.size()) + " tag(s) on entity " +
                          std::to_string(id) +
                          effect("entity " + std::to_string(id) + "'s tags only (no relation, text or vector)",
                                 "in the arena until the tags are set again"));
    if (!done) {
        return done;
    }
    log_op(session, "tag", id, "{\"tags\":" + json_string_array(tags) + "}");
    return done;
}

std::vector<std::string> get_tags(const ArenaSession& session, EntityId id) {
    auto blob = read_list_blob(session, id, kTagsComponentName);
    return blob ? parse_string_blob(*blob) : std::vector<std::string>{};
}

// ---- Notes -------------------------------------------------------------------

CurationResult add_note(ArenaSession& session, EntityId id,
                         const std::string& text) {
    auto node = resolve_node(session, id);
    if (!node) {
        return std::unexpected(node.error());
    }
    // Note log: parse the current array, append, re-serialize as a new
    // blob (the blob heap is append-only; superseded blobs stay as
    // unreachable garbage, exactly like replaced metadata blobs).
    std::vector<std::string> notes;
    if (auto existing = read_list_blob(session, id, kNotesComponentName)) {
        notes = parse_string_blob(*existing);
    }
    notes.push_back(text);
    const std::string blob = json_string_array(notes);
    auto stored =
        store_list_ref(session, id, std::nullopt, kNotesComponentName, blob);
    if (!stored) {
        return std::unexpected(stored.error());
    }
    auto done =
        finish_fields(session, "noted entity " + std::to_string(id) + " (" +
                            std::to_string(notes.size()) + " note(s) logged)" +
                            effect("entity " + std::to_string(id) +
                                       "'s annotation only (no relation, text, vector or tag)",
                                   "in the arena: notes are appended, never replaced"));
    if (!done) {
        return done;
    }
    log_op(session, "note", id, "{\"note\":\"" + json_escape(text) + "\"}");
    return done;
}

std::vector<std::string> get_notes(const ArenaSession& session, EntityId id) {
    auto blob = read_list_blob(session, id, kNotesComponentName);
    return blob ? parse_string_blob(*blob) : std::vector<std::string>{};
}

// ---- Metadata ----------------------------------------------------------------

CurationResult edit_meta(ArenaSession& session, EntityId id,
                         const std::string& json) {
    auto node = resolve_node(session, id);
    if (!node) {
        return std::unexpected(node.error());
    }
    // Validate + compact through the config library's JSON value (the
    // same writer ingestion uses for metadata blobs).
    confy::Value value;
    try {
        value = confy::Value::parse(json);
    } catch (const std::exception& e) {
        return std::unexpected(std::string("invalid JSON: ") + e.what());
    }
    if (!value.is_object()) {
        return std::unexpected("metadata must be a JSON object");
    }
    const std::string blob = value.dump();

    auto& arena = session.arena();
    const auto comp = ensure_metadata_component(arena);
    if (!comp) {
        return std::unexpected("MetadataRef column unavailable "
                                "(read-only or full)");
    }
    auto off = arena.blob_append(blob);
    if (!off) {
        return std::unexpected("blob heap full (metadata)");
    }
    auto* ref = arena.components().get<components::MetadataRef>(*comp, id);
    if (!ref) {
        return std::unexpected("entity " + std::to_string(id) +
                               " out of component capacity");
    }
    ref->offset = *off;
    ref->length = static_cast<uint32_t>(blob.size());
    ref->_pad = 0;

    auto done = finish_fields(session,
                      "metadata set on entity " + std::to_string(id) +
                          " (" + std::to_string(blob.size()) + " bytes)" +
                          effect("entity " + std::to_string(id) + "'s metadata only (no relation, text or vector)",
                                 "in the arena until the metadata is set again"));
    if (!done) {
        return done;
    }
    log_op(session, "edit-meta", id, "{\"json\":" + blob + "}");
    return done;
}

std::optional<std::string> read_meta(const ArenaSession& session,
                                    EntityId id) {
    const auto comp = find_component(session.arena(), kMetadataComponentName);
    if (!comp) {
        return std::nullopt;
    }
    const auto cap = session.arena().entities().capacity();
    if (id >= cap) {
        return std::nullopt;
    }
    const auto* ref =
        session.arena().components().get<components::MetadataRef>(*comp, id);
    if (!ref || ref->length == 0) {
        return std::nullopt;
    }
    return std::string(
        session.arena().blob_read_string(ref->offset, ref->length));
}

// ---- Relation ops under the write journal ------------------------------------
//
// Review 6ae6cee, finding 2.4: a relation op changes the edge store and the
// assertion history (`.assertions.jsonl`), and both must publish together.
// The outermost relation op runs under a write journal, so an op that fails
// rolls both back, and a process that dies mid-op leaves the journal for
// the next writable open to roll back. Ops called inside one (link_typed's
// link, retract_source's deletes) share it. A read-only session gets the
// op's own refusal.
namespace {

thread_local int g_relation_depth = 0;

template <class Result, class Body>
Result journaled(ArenaSession& session, std::string_view op, Body&& body) {
    if (g_relation_depth > 0 || session.arena().read_only()) return body();
    auto journal = core::WriteJournal::begin(session.arena(), session.arena_path(), std::string(op));
    if (!journal) {
        return std::unexpected(std::string(op) + " refused before writing: " + journal.error());
    }
    struct Depth {
        Depth() { ++g_relation_depth; }
        ~Depth() { --g_relation_depth; }
    };
    Result r = [&] { Depth d; return body(); }();
    if (!r) {
        if (auto rb = journal->rollback(session.arena()); !rb) {
            return std::unexpected(r.error() + " (and the rollback failed: " + rb.error() +
                                   "; the write journal stays, so the next writable open retries it)");
        }
        return r;
    }
    if (auto c = journal->commit(session.arena()); !c) {
        return std::unexpected(std::string(op) + " was written but its journal did not commit: " + c.error());
    }
    return r;
}

}  // namespace

CurationResult unlink_assertion(ArenaSession& session, uint64_t id, std::string_view reason,
                                std::string_view actor) {
    return journaled<CurationResult>(session, "UNLINK",
                                     [&] { return unlink_assertion_now(session, id, reason, actor); });
}

CurationResult link(ArenaSession& session, EntityId a, EntityId b, float weight, const AssertOptions& opts) {
    return journaled<CurationResult>(session, "LINK", [&] { return link_now(session, a, b, weight, opts); });
}

CurationResult link_typed(ArenaSession& session, EntityId a, EntityId b, float weight, uint8_t type,
                          const AssertOptions& opts) {
    return journaled<CurationResult>(session, "LINK",
                                     [&] { return link_typed_now(session, a, b, weight, type, opts); });
}

CurationResult unlink(ArenaSession& session, EntityId a, EntityId b) {
    return journaled<CurationResult>(session, "UNLINK", [&] { return unlink_now(session, a, b); });
}

CurationResult unlink_relation(ArenaSession& session, EntityId a, EntityId b, uint8_t type) {
    return journaled<CurationResult>(session, "UNLINK",
                                     [&] { return unlink_relation_now(session, a, b, type); });
}

CurationResult set_relation_weight(ArenaSession& session, EntityId a, EntityId b, uint8_t type, float weight) {
    return journaled<CurationResult>(session, "REWEIGHT",
                                     [&] { return set_relation_weight_now(session, a, b, type, weight); });
}

CurationResult delete_entity(ArenaSession& session, EntityId id) {
    return journaled<CurationResult>(session, "DELETE", [&] { return delete_entity_now(session, id); });
}

std::expected<SourceDependents, std::string> retract_source(ArenaSession& session, std::string_view source) {
    return journaled<std::expected<SourceDependents, std::string>>(
        session, "RETRACT", [&] { return retract_source_now(session, source); });
}

} // namespace apeiron::systems
