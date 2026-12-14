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
#include "apeiron/core/EdgeStore.hpp"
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
#include <sstream>
#include <stdexcept>

namespace apeiron::systems {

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

CurationResult link(ArenaSession& session, EntityId a, EntityId b,
                     float weight) {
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

    // A derived relation on the same pair (e.g. the HNSW k-NN edge) is kept
    // underneath (spec v1.1 GRA-01): the manual link outranks it and is
    // the visible half-edge, and UNLINK severs both.
    const float length = 1.0f / (1.0f + weight);
    bool inserted = false;
    session.apply_relation_delta([&](core::Graph& g, bool is_committed) {
        const bool changed = g.add_edge(nodes->a, nodes->b, weight, length,
                                        core::EdgeType::Manual);
        if (is_committed || session.committed_graph() == nullptr) {
            inserted = changed;
        }
    });

    std::string msg =
        "linked " + std::to_string(a) + " <-> " + std::to_string(b) +
        " (Manual, weight " + json_number(weight) + ")" +
        (inserted ? "" : " — link already present, nothing changed");
    auto done = finish_relations(session, std::move(msg));
    if (!done) {
        return done;
    }
    log_op(session, "link", a,
          "{\"a\":" + std::to_string(a) + ",\"b\":" + std::to_string(b) +
              ",\"weight\":" + json_number(weight) + "}");
    return done;
}

CurationResult link_typed(ArenaSession& session, EntityId a, EntityId b,
                          float weight, uint8_t type) {
    // Manual goes through link() so its provenance line keeps the exact
    // T2-11 shape (no "type" field).
    if (type == static_cast<uint8_t>(core::EdgeType::Manual)) {
        return link(session, a, b, weight);
    }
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

    const std::string tname = util::edge_type_name(type);
    const float length = 1.0f / (1.0f + weight);
    bool inserted = false;
    session.apply_relation_delta([&](core::Graph& g, bool is_committed) {
        const bool changed = g.add_edge(nodes->a, nodes->b, weight, length,
                                        static_cast<core::EdgeType>(type));
        if (is_committed || session.committed_graph() == nullptr) {
            inserted = changed;
        }
    });

    std::string msg =
        "linked " + std::to_string(a) + " <-> " + std::to_string(b) +
        " (" + tname + ", weight " + json_number(weight) + ")" +
        (inserted ? "" : " — link already present, nothing changed");
    auto done = finish_relations(session, std::move(msg));
    if (!done) {
        return done;
    }
    log_op(session, "link", a,
          "{\"a\":" + std::to_string(a) + ",\"b\":" + std::to_string(b) +
              ",\"weight\":" + json_number(weight) +
              ",\"type\":\"" + tname + "\"}");
    return done;
}

CurationResult unlink(ArenaSession& session, EntityId a, EntityId b) {
    if (auto ok = require_relations(session); !ok) {
        return std::unexpected(ok.error());
    }
    auto nodes = resolve_pair(session, a, b);
    if (!nodes) {
        return std::unexpected(nodes.error());
    }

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
    auto done = finish_relations(session, std::move(msg));
    if (!done) {
        return done;
    }
    log_op(session, "unlink", a,
          "{\"a\":" + std::to_string(a) + ",\"b\":" + std::to_string(b) +
              ",\"severed\":" + std::to_string(severed) + "}");
    return done;
}

CurationResult unlink_relation(ArenaSession& session, EntityId a, EntityId b,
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
    auto done = finish_relations(session, std::move(msg));
    if (!done) {
        return done;
    }
    log_op(session, "unlink", a,
          "{\"a\":" + std::to_string(a) + ",\"b\":" + std::to_string(b) +
              ",\"type\":\"" + tname + "\",\"severed\":" + std::to_string(removed) + "}");
    return done;
}

CurationResult set_relation_weight(ArenaSession& session, EntityId a, EntityId b,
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
    auto done = finish_relations(
        session, "weight set: " + std::to_string(a) + " <-> " + std::to_string(b) + " (" +
                     tname + ") = " + json_number(weight));
    if (!done) {
        return done;
    }
    log_op(session, "reweight", a,
          "{\"a\":" + std::to_string(a) + ",\"b\":" + std::to_string(b) +
              ",\"weight\":" + json_number(weight) + ",\"type\":\"" + tname + "\"}");
    return done;
}

// ---- Entity deletion --------------------------------------------------------

CurationResult delete_entity(ArenaSession& session, EntityId id) {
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
    auto done = finish_relations(session, std::move(msg));
    if (!done) {
        return done;
    }
    log_op(session, "delete", id,
          "{\"id\":" + std::to_string(id) +
              ",\"severed\":" + std::to_string(severed) + "}");
    return done;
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
                          std::to_string(id));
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
                            std::to_string(notes.size()) + " note(s) logged)");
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
                          " (" + std::to_string(blob.size()) + " bytes)");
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

} // namespace apeiron::systems
