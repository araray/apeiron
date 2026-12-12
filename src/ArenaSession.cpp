// ============================================================================
// Apeiron — ArenaSession Implementation
// ============================================================================
//
// Consolidates the arena → HNSW → graph → executor-context setup that was
// previously duplicated in cmd_cql() and cmd_tui() within main.cpp.
//
// v0.9.0 — New file (Audit T2-4).
// ============================================================================

#include "apeiron/ArenaSession.hpp"
#include "apeiron/core/EdgeStore.hpp"
#include "apeiron/util/Json.hpp"

#include <algorithm>
#include <cstring>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <utility>

namespace apeiron {

// ---------------------------------------------------------------------------
// open()
// ---------------------------------------------------------------------------

std::optional<ArenaSession> ArenaSession::open(const std::string& path,
                                               const Options& options) {
    if (!std::filesystem::exists(path)) {
        std::cerr << "Error: arena not found: " << path << "\n";
        return std::nullopt;
    }

    ArenaSession session;

    try {
        auto file_size = std::filesystem::file_size(path);
        core::ArenaOptions opts{
            .path = path,
            .size_mb = static_cast<std::size_t>(
                (file_size + 1024 * 1024 - 1) / (1024 * 1024)),
            .create_if_missing = false,
            .read_only = options.read_only,
        };
        session.arena_ = std::make_unique<core::HyperArena>(opts);
    } catch (const std::exception& e) {
        std::cerr << "Error opening arena: " << e.what() << "\n";
        return std::nullopt;
    }

    const auto& sb = session.arena_->superblock();
    if (sb.entity_count == 0) {
        std::cerr << "Warning: arena has no entities.\n";
        return std::nullopt;
    }

    // -----------------------------------------------------------------------
    // Vector block base & embedding dimension
    //
    // The canonical vector block starts at superblock.vector_base_offset
    // (0 = legacy base-0 arena). Entity e's vector lives at
    //   vector_base_offset + e * vec_bytes.
    //
    // Dimension resolution order: superblock (v0.6+), then the persisted
    // HNSW header (pre-v0.6 arenas), then the HNSWConfig default so a fresh
    // index initialises consistently.
    // -----------------------------------------------------------------------

    session.vector_base_offset_ = sb.vector_base_offset;
    session.embed_dim_ = sb.embedding_dim;

    if (session.embed_dim_ == 0) {
        const auto* gbase = session.arena_->graph_base();
        if (session.arena_->graph_capacity() >= sizeof(core::HNSWHeader)) {
            const auto* hdr = reinterpret_cast<const core::HNSWHeader*>(gbase);
            if (hdr->magic == core::kHNSWMagic) {
                session.embed_dim_ = hdr->dim;
            }
        }
    }

    core::HNSWConfig hnsw_cfg{};
    if (session.embed_dim_ > 0) {
        hnsw_cfg.dim = session.embed_dim_;
    }
    session.vec_bytes_ =
        static_cast<std::size_t>(session.embed_dim_ > 0
            ? session.embed_dim_
            : hnsw_cfg.dim) * sizeof(float);

    // -----------------------------------------------------------------------
    // HNSW index
    // -----------------------------------------------------------------------

    // Capture raw pointer for lambdas (session.arena_ outlives them).
    auto* arena_raw = session.arena_.get();
    const auto vec_base = session.vector_base_offset_;
    const auto vb       = session.vec_bytes_;

    auto get_vec_fn = [arena_raw, vec_base, vb](EntityId eid) -> const float* {
        auto data = arena_raw->blob_read(
            vec_base + static_cast<uint64_t>(eid) * vb,
            static_cast<uint32_t>(vb));
        if (data.empty()) return nullptr;
        return reinterpret_cast<const float*>(data.data());
    };

    try {
        session.hnsw_ = std::make_unique<core::HNSWIndex>(
            *session.arena_, hnsw_cfg, get_vec_fn);
    } catch (const std::exception& e) {
        std::cerr << "Error loading HNSW: " << e.what() << "\n";
        return std::nullopt;
    }

    if (session.embed_dim_ == 0) {
        session.embed_dim_ = session.hnsw_->dim();
        session.vec_bytes_ =
            static_cast<std::size_t>(session.embed_dim_) * sizeof(float);
    }

    session.node_count_ = session.hnsw_->node_count();
    if (session.node_count_ == 0) {
        std::cerr << "Warning: HNSW has no nodes.\n";
        return std::nullopt;
    }

    // -----------------------------------------------------------------------
    // Entity ↔ graph-node index
    //
    // HNSW node metadata carries real entity ids, which are NOT node indices
    // once ids are recycled. Graph node i is the position of entity
    // live[i] in the ascending list of live entity ids.
    // -----------------------------------------------------------------------

    session.entity_index_ = std::make_unique<EntityIndex>();
    auto* ix = session.entity_index_.get();
    session.arena_->entities().for_each_alive(
        [&ix](EntityId eid) { ix->live.push_back(eid); });
    ix->to_node.reserve(ix->live.size() * 2);
    for (uint32_t p = 0; p < ix->live.size(); ++p) {
        ix->to_node.emplace(ix->live[p], p);
    }

    // Graph node count is the length of the live-entity list, which can
    // exceed the HNSW node count when live entities lack vectors.
    session.node_count_ = static_cast<uint32_t>(ix->live.size());

    // -----------------------------------------------------------------------
    // Graph construction (T2-01)
    //
    // A populated edge store (graph-region tail) is the preferred source:
    // edges survive restarts instead of being rebuilt from HNSW k-NN.
    // Absent or empty store → the historical HNSW k-NN rebuild — and a
    // writable open of a legacy (all-zero edge fields) arena migrates it:
    // carve the store, write the rebuilt edges once, set the fields.
    // Read-only opens never migrate.
    // -----------------------------------------------------------------------

    uint32_t n = static_cast<uint32_t>(ix->live.size());
    session.graph_ = std::make_unique<core::Graph>(n);
    for (uint32_t i = 0; i < n; ++i) {
        session.graph_->set_entity_map(i, ix->live[i]);
    }

    bool loaded_from_store = false;
    if (core::EdgeStore::present(sb) && sb.edge_count > 0) {
        if (auto store = core::EdgeStore::attach(*session.arena_)) {
            auto loaded = store->load_into(*session.graph_);
            loaded_from_store = loaded.applied > 0 || loaded.duplicates > 0;
        }
    }

    if (!loaded_from_store) {
        // Historical path: rebuild the k-NN graph from HNSW search.
        for (uint32_t i = 0; i < n; ++i) {
            const float* vec = get_vec_fn(ix->live[i]);
            if (!vec) continue;
            auto results = session.hnsw_->search(vec, options.graph_k);
            for (auto& r : results) {
                // Translate the result's entity id to a graph node index —
                // entity ids are not node indices in general.
                auto it = ix->to_node.find(r.entity_id);
                if (it == ix->to_node.end()) continue;
                uint32_t target = it->second;
                if (target == i || target >= n) continue;
                session.graph_->add_edge(
                    i, target,
                    1.0f / (1.0f + r.distance),
                    r.distance,
                    core::EdgeType::HNSW);
            }
        }

        // T2-01 legacy migration: first writable open persists the rebuilt
        // edges once (EdgeStore::save_graph carves the store at the
        // graph-region tail; it may refuse when graph_used leaves no
        // room — the arena then stays legacy and rebuilds next open).
        if (!session.arena_->read_only() &&
            !core::EdgeStore::present(sb)) {
            auto saved = core::EdgeStore::save_graph(
                *session.arena_, *session.graph_);
            if (!saved.ok) {
                std::cerr << "Warning: edge store migration skipped: "
                          << saved.error << "\n";
            }
        }
    }
    session.communities_ = std::make_unique<std::vector<uint32_t>>(n, 0u);

    // Seed community labels from the persisted TopologyComponent column
    // (registered on demand: writable arenas self-register; read-only arenas
    // that were never registered just keep the zero labels).
    if (auto comp = systems::ensure_topology_component(*session.arena_)) {
        auto& reg = session.arena_->components();
        const auto cap = session.arena_->entities().capacity();
        for (uint32_t i = 0; i < n; ++i) {
            EntityId eid = ix->live[i];
            if (eid >= cap) continue;
            if (const auto* tc =
                    reg.get<components::TopologyComponent>(*comp, eid)) {
                (*session.communities_)[i] = tc->community_id;
            }
        }
    }

    // -----------------------------------------------------------------------
    // Text offset table
    //
    // Ingest writes [vector block][text chunks][offset table] back to back,
    // so the last table entry's end pins the start of the text region:
    //   text_base = text_offset_table - (last.offset + last.length).
    // Deriving the base from the table (rather than from vector_base_offset,
    // which a later `index` run overwrites — last writer wins) keeps text
    // reachable on arenas that were indexed after ingestion. The vector-block
    // formula is kept as a fallback for tables whose layout violates the
    // back-to-back invariant.
    // -----------------------------------------------------------------------

    if (sb.text_offset_count > 0 && sb.text_offset_table > 0) {
        auto table_bytes = session.arena_->blob_read(
            sb.text_offset_table,
            static_cast<uint32_t>(sb.text_offset_count * sizeof(TextOffsetEntry)));
        if (!table_bytes.empty()) {
            const auto* entries = reinterpret_cast<const TextOffsetEntry*>(
                table_bytes.data());
            session.text_offsets_.assign(
                entries, entries + sb.text_offset_count);

            const auto& last = session.text_offsets_.back();
            const uint64_t text_end = last.offset + last.length;
            if (text_end <= sb.text_offset_table) {
                session.text_blob_base_ = sb.text_offset_table - text_end;
            } else {
                session.text_blob_base_ =
                    session.vector_base_offset_ +
                    static_cast<uint64_t>(sb.text_offset_count) *
                        session.vec_bytes_;
            }
        }
    }

    // Map graph nodes to table entries through HNSW insertion order:
    // table entry i belongs to the entity inserted as HNSW node i, while
    // graph node ids are positions in the ascending live-entity list.
    if (!session.text_offsets_.empty()) {
        uint32_t n_nodes = static_cast<uint32_t>(ix->live.size());
        session.text_entry_for_node_.assign(n_nodes, core::kInvalidNode);
        uint32_t limit = std::min(
            session.hnsw_->node_count(),
            static_cast<uint32_t>(session.text_offsets_.size()));
        for (uint32_t i = 0; i < limit; ++i) {
            auto node = session.node_of(session.hnsw_->node_entity(i));
            if (node && *node < n_nodes) {
                session.text_entry_for_node_[*node] = i;
            }
        }
    }

    // -----------------------------------------------------------------------
    // Build ExecutorContext
    // -----------------------------------------------------------------------

    session.exec_ctx_.graph       = session.graph_.get();
    session.exec_ctx_.communities = session.communities_.get();
    session.exec_ctx_.hnsw_index  = session.hnsw_.get();
    session.exec_ctx_.embed_dim   = session.embed_dim_;
    session.exec_ctx_.snippet_max_len = options.snippet_max_len;
    session.exec_ctx_.homology_sample_cap = options.homology_sample_cap;
    session.exec_ctx_.graph_rerank_weight = options.graph_rerank_weight;
    session.exec_ctx_.physarum = options.physarum;

    // Embedder for query-time text → vector conversion. An in-process
    // callback (Options::embed_fn) wins; otherwise shell out or stub.
    if (options.embed_fn) {
        session.exec_ctx_.embed_text = options.embed_fn;
    } else if (!options.embed_cmd.empty()) {
        session.embedder_ = std::make_unique<systems::ExternalEmbeddingProvider>(
            options.embed_cmd, session.embed_dim_);
        auto* emb_ptr = session.embedder_.get();
        session.exec_ctx_.embed_text =
            [emb_ptr](std::string_view text, std::span<float> out) -> bool {
                return emb_ptr->embed(text, out);
            };
    } else {
        session.embedder_ = std::make_unique<systems::StubEmbeddingProvider>(
            session.embed_dim_);
        auto* emb_ptr = session.embedder_.get();
        session.exec_ctx_.embed_text =
            [emb_ptr](std::string_view text, std::span<float> out) -> bool {
                return emb_ptr->embed(text, out);
            };
    }

    // Vector accessor (graph node → entity → blob).
    EntityIndex* ix_ptr = session.entity_index_.get();
    session.exec_ctx_.get_vector =
        [ix_ptr, get_vec_fn](uint32_t node_id) -> const float* {
            if (!ix_ptr || node_id >= ix_ptr->live.size()) return nullptr;
            return get_vec_fn(ix_ptr->live[node_id]);
        };

    // COMMUNITY support: base config from options, persistence triggers via
    // the arena, and graph node → entity translation for the writers.
    session.exec_ctx_.community = options.community;
    session.exec_ctx_.arena = session.arena_.get();
    session.exec_ctx_.node_entity =
        [ix_ptr](uint32_t node_id) -> EntityId {
            if (!ix_ptr || node_id >= ix_ptr->live.size()) return kInvalidEntity;
            return ix_ptr->live[node_id];
        };

    // NEAREST support: HNSW k-NN over the node's own vector, with result
    // entity ids translated back to graph node indices (self excluded).
    auto* hnsw_raw = session.hnsw_.get();
    session.exec_ctx_.nn_search =
        [hnsw_raw, ix_ptr, get_vec_fn](
            uint32_t node_id, uint32_t k)
            -> std::vector<std::pair<uint32_t, float>> {
            std::vector<std::pair<uint32_t, float>> out;
            if (!ix_ptr || node_id >= ix_ptr->live.size()) return out;
            const float* vec = get_vec_fn(ix_ptr->live[node_id]);
            if (!vec) return out;
            // Search k+1: the node itself always ranks first, and self is
            // filtered out below, so the caller gets up to k real neighbors.
            auto results = hnsw_raw->search(vec, static_cast<std::size_t>(k) + 1);
            out.reserve(results.size());
            for (auto& r : results) {
                auto it = ix_ptr->to_node.find(r.entity_id);
                if (it == ix_ptr->to_node.end()) continue;
                if (it->second == node_id) continue;
                out.emplace_back(it->second, r.distance);
            }
            return out;
        };

    // SEARCH support: HNSW result entity ids → graph node indices
    // (kInvalidNode when the entity has no graph node).
    session.exec_ctx_.entity_to_node =
        [ix_ptr](EntityId eid) -> uint32_t {
            auto it = ix_ptr->to_node.find(eid);
            return it == ix_ptr->to_node.end() ? core::kInvalidNode
                                               : it->second;
        };

    // Text accessor (graph node → table entry → blob).
    if (!session.text_offsets_.empty()) {
        const auto* offsets_ptr = session.text_offsets_.data();
        auto  offsets_size = session.text_offsets_.size();
        auto  text_base    = session.text_blob_base_;
        const auto* entry_map_ptr = session.text_entry_for_node_.data();
        auto  entry_map_size = session.text_entry_for_node_.size();

        session.exec_ctx_.get_text =
            [arena_raw, offsets_ptr, offsets_size, text_base,
             entry_map_ptr, entry_map_size](
                uint32_t node_id) -> std::string {
                if (node_id >= entry_map_size) return {};
                auto entry = entry_map_ptr[node_id];
                if (entry == core::kInvalidNode || entry >= offsets_size)
                    return {};
                auto abs_offset = text_base + offsets_ptr[entry].offset;
                auto sv = arena_raw->blob_read_string(
                    abs_offset, offsets_ptr[entry].length);
                return std::string(sv);
            };
    }

    // DESCRIBE support: schema introspection over the arena's registry and
    // entity manager (graph-only contexts leave these unset gracefully).
    session.exec_ctx_.registry = &session.arena_->components();
    session.exec_ctx_.entity_census = [arena_raw]() {
        return std::make_pair(arena_raw->entities().count(),
                              arena_raw->entities().capacity());
    };

    // Metadata accessor (graph node → entity → MetadataRef → blob), for
    // WHERE metadata["key"] predicates. Same ensure_* pattern as topology:
    // read-only unregistered arenas leave the callback unset gracefully.
    if (auto meta_comp = systems::ensure_metadata_component(*session.arena_)) {
        const auto meta_comp_id = *meta_comp;
        auto* reg_ptr = &session.arena_->components();
        session.exec_ctx_.get_metadata =
            [arena_raw, reg_ptr, meta_comp_id, ix_ptr](
                uint32_t node_id) -> std::string {
                if (!ix_ptr || node_id >= ix_ptr->live.size()) return {};
                EntityId eid = ix_ptr->live[node_id];
                const auto* ref = reg_ptr->get<components::MetadataRef>(
                    meta_comp_id, eid);
                if (!ref || ref->length == 0) return {};
                auto sv = arena_raw->blob_read_string(ref->offset, ref->length);
                return std::string(sv);
            };
    }

    return session;
}

// ---------------------------------------------------------------------------
// Convenience accessors
// ---------------------------------------------------------------------------

const std::vector<EntityId>& ArenaSession::live_entities() const noexcept {
    static const std::vector<EntityId> kEmpty;
    return entity_index_ ? entity_index_->live : kEmpty;
}

std::optional<uint32_t> ArenaSession::node_of(EntityId eid) const {
    if (!entity_index_) return std::nullopt;
    auto it = entity_index_->to_node.find(eid);
    if (it == entity_index_->to_node.end()) return std::nullopt;
    return it->second;
}

EntityId ArenaSession::entity_of(uint32_t node_id) const noexcept {
    if (!entity_index_ || node_id >= entity_index_->live.size())
        return kInvalidEntity;
    return entity_index_->live[node_id];
}

const float* ArenaSession::get_vector(EntityId eid) const {
    if (!arena_) return nullptr;
    auto data = arena_->blob_read(
        vector_base_offset_ + static_cast<uint64_t>(eid) * vec_bytes_,
        static_cast<uint32_t>(vec_bytes_));
    if (data.empty()) return nullptr;
    return reinterpret_cast<const float*>(data.data());
}

const float* ArenaSession::get_node_vector(uint32_t node_id) const {
    if (!entity_index_ || node_id >= entity_index_->live.size())
        return nullptr;
    return get_vector(entity_index_->live[node_id]);
}

std::string ArenaSession::get_text(uint32_t node_id) const {
    if (node_id >= text_entry_for_node_.size() || !arena_) return {};
    auto entry = text_entry_for_node_[node_id];
    if (entry == core::kInvalidNode || entry >= text_offsets_.size())
        return {};
    auto abs_offset = text_blob_base_ + text_offsets_[entry].offset;
    auto sv = arena_->blob_read_string(
        abs_offset, text_offsets_[entry].length);
    return std::string(sv);
}

bool ArenaSession::persist_edges() {
    if (!arena_ || !graph_) return false;
    auto saved = core::EdgeStore::save_graph(*arena_, *graph_);
    if (!saved.ok) {
        std::cerr << "Warning: edge persistence failed: " << saved.error
                  << "\n";
        return false;
    }
    return true;
}

bool ArenaSession::forget_entity(EntityId eid) {
    if (!entity_index_ || !graph_ || !communities_) return false;
    if (!arena_ || arena_->entities().is_alive(eid)) return false;
    auto it = entity_index_->to_node.find(eid);
    if (it == entity_index_->to_node.end()) return false;
    const uint32_t old_node = it->second;
    auto& live = entity_index_->live;
    if (old_node >= live.size()) return false;

    // 1. Snapshot the surviving half-edges as ENTITY pairs, translating
    //    through the old indexing before the shift. Any half-edge that
    //    touches the dead entity is dropped — curation severs those
    //    first, but this stays correct when called standalone too.
    struct PairEdge {
        EntityId src;
        EntityId dst;
        float    weight;
        float    length;
        core::EdgeType type;
        float    conductivity;
    };
    std::vector<PairEdge> keep;
    graph_->for_each_edge([&](uint32_t src, const core::HalfEdge& e) {
        const EntityId s = live[src];
        const EntityId d = live[e.target];
        if (s == eid || d == eid) return;
        keep.push_back(
            PairEdge{s, d, e.weight, e.length, e.type, e.conductivity});
    });

    // 2. Shift the live list and rebuild the id → node map.
    live.erase(live.begin() + static_cast<std::ptrdiff_t>(old_node));
    entity_index_->to_node.clear();
    entity_index_->to_node.reserve(live.size() * 2);
    for (uint32_t p = 0; p < live.size(); ++p) {
        entity_index_->to_node.emplace(live[p], p);
    }

    // 3. Re-express the graph in the new indexing (the Graph object itself
    //    is never replaced, so executor-context pointers stay valid).
    const uint32_t n = static_cast<uint32_t>(live.size());
    graph_->clear();
    graph_->ensure_nodes(n);
    for (uint32_t i = 0; i < n; ++i) {
        graph_->set_entity_map(i, live[i]);
    }
    for (const auto& pe : keep) {
        graph_->add_directed_edge(
            entity_index_->to_node.at(pe.src),
            entity_index_->to_node.at(pe.dst),
            pe.weight, pe.length, pe.type, pe.conductivity);
    }

    // 4. Community labels: drop the dead slot (shrink only, no realloc).
    communities_->erase(communities_->begin() +
                        static_cast<std::ptrdiff_t>(old_node));

    node_count_ = n;

    // 5. Rebuild the node → text-entry map in the new indexing, mirroring
    //    open(). Filled in place (no growth), so the pointer captured in
    //    executor_context().get_text stays valid.
    if (!text_offsets_.empty()) {
        if (text_entry_for_node_.size() > n) {
            text_entry_for_node_.resize(n);
        }
        std::fill(text_entry_for_node_.begin(), text_entry_for_node_.end(),
                  core::kInvalidNode);
        const uint32_t limit = std::min(
            hnsw_->node_count(),
            static_cast<uint32_t>(text_offsets_.size()));
        for (uint32_t i = 0; i < limit; ++i) {
            auto node = node_of(hnsw_->node_entity(i));
            if (node && *node < n) {
                text_entry_for_node_[*node] = i;
            }
        }
    }

    return true;
}

// ---------------------------------------------------------------------------
// T2-12: machine-readable output helpers (`aprn export` / `aprn info`)
// ---------------------------------------------------------------------------

namespace {

/// First `max_len` bytes of `text`, cut back to a UTF-8 character boundary
/// so the snippet never splits a multi-byte sequence.
std::string clip_snippet(const std::string& text, std::size_t max_len) {
    if (text.size() <= max_len) return text;
    std::size_t cut = max_len;
    while (cut > 0 &&
           (static_cast<unsigned char>(text[cut]) & 0xC0) == 0x80) {
        --cut;
    }
    return text.substr(0, cut);
}

/// Labels exist when any label is non-zero: open() seeds all-zero labels when
/// no TopologyComponent community was ever persisted.
bool communities_present(const std::vector<uint32_t>& labels) {
    return std::any_of(labels.begin(), labels.end(),
                        [](uint32_t v) { return v != 0; });
}

/// One CSV field, RFC 4180: quoted only when it contains a comma, quote, CR or
/// LF; embedded quotes are doubled.
std::string csv_field(std::string_view field) {
    if (field.find_first_of(",\"\r\n") == std::string_view::npos) {
        return std::string(field);
    }
    std::string out;
    out.reserve(field.size() + 2);
    out += '"';
    for (char c : field) {
        if (c == '"') out += "\"\"";
        else out += c;
    }
    out += '"';
    return out;
}

} // anonymous namespace

std::string session_graph_export(const ArenaSession& session,
                                ExportFormat format,
                                std::size_t snippet_max_len) {
    const core::Graph& g = session.graph();
    const auto& labels = session.communities();
    const bool with_communities = communities_present(labels);

    if (format == ExportFormat::CSV) {
        std::string out;
        out += "node_id,entity,degree";
        if (with_communities) out += ",community";
        out += ",text\n";
        for (uint32_t i = 0; i < g.num_nodes(); ++i) {
            out += std::to_string(i) + ',' +
                   std::to_string(session.entity_of(i)) + ',' +
                   std::to_string(g.degree(i));
            if (with_communities) {
                out += ',' + std::to_string(
                            i < labels.size() ? labels[i] : 0u);
            }
            out += ',' + csv_field(clip_snippet(session.get_text(i),
                                          snippet_max_len));
            out += '\n';
        }
        out += '\n';  // separator between the node and edge blocks
        out += "source,target,weight,conductivity,length,type\n";
        g.for_each_edge([&out](uint32_t src, const core::HalfEdge& e) {
            out += std::to_string(src) + ',' + std::to_string(e.target) +
                   ',' + util::json_number(e.weight) + ',' +
                   util::json_number(e.conductivity) + ',' +
                   util::json_number(e.length) + ',' +
                   util::edge_type_name(static_cast<uint8_t>(e.type)) +
                   '\n';
        });
        return out;
    }

    util::JsonWriter w;
    w.begin_object();

    w.key("nodes");
    w.begin_object();
    w.key("columns");
    w.begin_array();
    w.value("node_id");
    w.value("entity");
    w.value("degree");
    if (with_communities) w.value("community");
    w.value("text");
    w.end_array();
    w.key("rows");
    w.begin_array();
    for (uint32_t i = 0; i < g.num_nodes(); ++i) {
        util::JsonWriter row;
        row.begin_array();
        row.value(i);
        row.value(session.entity_of(i));
        row.value(g.degree(i));
        if (with_communities) {
            row.value(i < labels.size() ? labels[i] : 0u);
        }
        row.value(clip_snippet(session.get_text(i), snippet_max_len));
        row.end_array();
        w.raw(row.take());
    }
    w.end_array();
    w.end_object();

    w.key("edges");
    w.begin_object();
    w.key("columns");
    w.begin_array();
    w.value("source");
    w.value("target");
    w.value("weight");
    w.value("conductivity");
    w.value("length");
    w.value("type");
    w.end_array();
    w.key("rows");
    w.begin_array();
    g.for_each_edge([&w](uint32_t src, const core::HalfEdge& e) {
        util::JsonWriter row;
        row.begin_array();
        row.value(src);
        row.value(e.target);
        row.value(e.weight);
        row.value(e.conductivity);
        row.value(e.length);
        row.value(util::edge_type_name(static_cast<uint8_t>(e.type)));
        row.end_array();
        w.raw(row.take());
    });
    w.end_array();
    w.end_object();

    w.end_object();
    return w.take();
}

std::string arena_component_listing(const core::HyperArena& arena) {
    std::ostringstream oss;
    const auto& reg = arena.components();
    const auto& sb = arena.superblock();

    uint32_t registered = 0;
    for (uint32_t id = 0; id < kMaxComponentTypes; ++id) {
        const auto* m = reg.meta(id);
        if (!m) continue;
        if (registered == 0) oss << "  Component registry:\n";
        ++registered;
        oss << "    " << std::left << std::setw(24) << m->name
            << std::right << std::setw(6) << m->element_size << " bytes  "
            << (m->array_size / m->element_size) << " elements\n";
    }
    if (registered == 0) oss << "  Component registry: empty\n";

    if (core::EdgeStore::present(sb)) {
        oss << "  Edge store:      " << sb.edge_count << " records, "
            << sb.edge_store_used << " / " << sb.edge_store_capacity
            << " bytes\n";
    } else {
        oss << "  Edge store:      none\n";
    }
    return oss.str();
}

}  // namespace apeiron