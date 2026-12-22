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
#include "apeiron/core/WriteJournal.hpp"
#include "apeiron/core/EdgeStore.hpp"
#include "apeiron/core/ProjectionCache.hpp"
#include "apeiron/core/Metrics.hpp"
#include "apeiron/core/Trace.hpp"
#include "apeiron/core/WriterLock.hpp"
#include "apeiron/systems/Curation.hpp"
#include "apeiron/systems/Lineage.hpp"
#include "apeiron/systems/PluginManager.hpp"
#include "apeiron/util/Json.hpp"

#include <set>

#include <confy/Value.hpp>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <utility>

namespace apeiron {

// ---------------------------------------------------------------------------
// open()
// ---------------------------------------------------------------------------

namespace {

/// Options::ProjectionCache::Auto follows APRN_PROJECTION_CACHE.
ArenaSession::Options::ProjectionCache resolve_projection_cache(
    ArenaSession::Options::ProjectionCache requested) {
    using Mode = ArenaSession::Options::ProjectionCache;
    if (requested != Mode::Auto) return requested;
    const char* env = std::getenv("APRN_PROJECTION_CACHE");
    const std::string v = env ? env : "";
    if (v == "off" || v == "0") return Mode::Off;
    if (v == "read") return Mode::Read;
    return Mode::ReadWrite;
}

const char* projection_cache_mode_name(ArenaSession::Options::ProjectionCache mode) {
    using Mode = ArenaSession::Options::ProjectionCache;
    switch (mode) {
    case Mode::Off:       return "off";
    case Mode::Read:      return "read";
    case Mode::ReadWrite: return "on";
    case Mode::Auto:      break;
    }
    return "auto";
}

} // namespace

std::optional<ArenaSession> ArenaSession::open(const std::string& path,
                                               const Options& options) {
    std::string why;
    return open(path, options, why);
}

std::optional<ArenaSession> ArenaSession::open(const std::string& requested_path,
                                               const Options& options,
                                               std::string& why) {
    why.clear();
    if (!std::filesystem::exists(requested_path)) {
        why = "arena not found: " + requested_path;
        std::cerr << "Error: " << why << "\n";
        return std::nullopt;
    }
    // One identity per arena (review 6ae6cee, finding 2.3): the session,
    // its writer lock, its journal and its companions all follow the
    // canonical path, so a symlink or another spelling reaches the same
    // ones.
    const std::string path = core::WriterLock::canonical_path(requested_path);

    // Trace (spec recovery guide, "Opening is slow"): the open is the root
    // of its mapping, verification and projection spans. Error until the
    // session is returned.
    core::TraceSpan open_span(core::TraceStage::Open);
    open_span.status("error");

    ArenaSession session;
    session.opts_ = options;
    session.arena_path_ = path;

    // One writer per arena (review 7fea3c6 finding 03): a second writable
    // session would save over this one's acknowledged changes.
    if (!options.read_only) {
        auto lock = core::WriterLock::acquire(path);
        if (!lock) {
            why = lock.error();
            std::cerr << "Error: " << why << "\n";
            return std::nullopt;
        }
        session.writer_lock_ = std::make_unique<core::WriterLock>(std::move(*lock));
    }
    session.event_log_ = std::make_unique<core::EventLog>();

    try {
        auto file_size = std::filesystem::file_size(path);
        core::ArenaOptions opts{
            .path = path,
            .size_mb = static_cast<std::size_t>(
                (file_size + 1024 * 1024 - 1) / (1024 * 1024)),
            .create_if_missing = false,
            .read_only = options.read_only,
        };
        core::TraceSpan mapping(core::TraceStage::Mapping);
        mapping.count("bytes", file_size);
        session.arena_ = std::make_shared<core::HyperArena>(opts);
    } catch (const std::exception& e) {
        why = std::string("cannot open arena: ") + e.what();
        std::cerr << "Error opening arena: " << e.what() << "\n";
        return std::nullopt;
    }

    // Identity (spec ID-04): a legacy file has none; a writable open
    // assigns one so references into it can name their arena.
    if (!options.read_only && core::arena_id_hex(session.arena_->superblock()).empty()) {
        core::assign_arena_id(session.arena_->superblock());
        session.arena_->flush();
    }
    const auto& sb = session.arena_->superblock();
    if (sb.entity_count == 0) {
        why = "arena has no entities";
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
    // Entity ↔ graph-node index
    //
    // HNSW node metadata carries real entity ids, which are NOT node indices
    // once ids are recycled. Graph node i is the position of entity
    // live[i] in the ascending list of live entity ids.
    //
    // Built BEFORE the HNSW index: the vector accessor below reads the
    // canonical blob bases through this heap-stable struct, so a session
    // mutation that relocates a blob region (T2-15 vector repack / text
    // merge) stays visible to every captured accessor.
    // -----------------------------------------------------------------------

    session.entity_index_ = std::make_unique<EntityIndex>();
    auto* ix = session.entity_index_.get();
    ix->vector_base = session.vector_base_offset_;
    session.arena_->entities().for_each_alive(
        [&ix](EntityId eid) { ix->live.push_back(eid); });
    ix->to_node.reserve(ix->live.size() * 2);
    for (uint32_t p = 0; p < ix->live.size(); ++p) {
        ix->to_node.emplace(ix->live[p], p);
    }

    // -----------------------------------------------------------------------
    // HNSW index
    // -----------------------------------------------------------------------

    // Capture raw pointer for lambdas (session.arena_ outlives them).
    auto* arena_raw = session.arena_.get();
    const auto vb       = session.vec_bytes_;

    auto get_vec_fn = [arena_raw, ix, vb](EntityId eid) -> const float* {
        auto data = arena_raw->blob_read(
            ix->vector_base + static_cast<uint64_t>(eid) * vb,
            static_cast<uint32_t>(vb));
        if (data.empty()) return nullptr;
        return reinterpret_cast<const float*>(data.data());
    };

    try {
        session.hnsw_ = std::make_unique<core::HNSWIndex>(
            *session.arena_, hnsw_cfg, get_vec_fn);
    } catch (const std::exception& e) {
        why = std::string("cannot load the HNSW index: ") + e.what();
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
        why = "arena has no indexed entities (the HNSW index is empty)";
        std::cerr << "Warning: HNSW has no nodes.\n";
        return std::nullopt;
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

    // Store state decides the source (spec v1.1 T14 / STO-04). Nothing
    // reconstructs over a committed or unreadable store: only an absent
    // or never-committed ("unsaved") store derives k-NN edges from HNSW.
    const auto store_state = core::EdgeStore::classify(sb);
    bool derive = false;
    // A named disposable projection replaces the store and the default
    // derivation as the session's graph (read-only sessions only).
    const bool named = !options.projection_name.empty();
    core::ProjectionRecipe named_recipe = core::ProjectionRecipe::Union;
    core::ProjectionKernel named_kernel = core::ProjectionKernel::Inverse;
    std::optional<core::ProjectionRepair> named_repair;
    core::SelfPolicy named_self = core::SelfPolicy::Window;
    std::optional<double> named_radius;
    uint32_t named_k = options.graph_k;
    if (named) {
        if (!session.arena_->read_only())
            throw std::invalid_argument("a named projection needs a read-only session");
        if (!core::valid_projection_name(options.projection_name))
            throw std::invalid_argument("invalid projection name '" + options.projection_name +
                                        "': a letter or _, then letters, digits, _ or -, at most 64");
        if (options.projection_build) {
            named_recipe = *options.projection_build;
            named_kernel = options.projection_kernel;
            named_repair = options.projection_repair;
            named_self = options.projection_self;
            named_radius = options.projection_radius;
            if ((named_recipe == core::ProjectionRecipe::Radius) != named_radius.has_value() ||
                (named_radius && !(std::isfinite(*named_radius) && *named_radius > 0.0)))
                throw std::invalid_argument("the radius recipe needs a finite radius above 0, and only it takes one");
            if (named_radius && (named_repair || named_self != core::SelfPolicy::Exclude))
                throw std::invalid_argument("a radius projection counts distinct non-self rows and takes no repair");
            if (named_repair && (named_repair->ef == 0 || named_repair->sample == 0 ||
                                 !(named_repair->below > 0.0 && named_repair->below <= 1.0)))
                throw std::invalid_argument("a repair needs a beam above 0, a sample above 0 and a recall bar in (0, 1]");
        } else {
            std::string why;
            const auto d = core::read_projection_descriptor(
                core::named_projection_descriptor(path, options.projection_name), why);
            if (!d)
                throw std::runtime_error("no projection named '" + options.projection_name + "' (" + why +
                                         "); build it with: aprn graph build " + path + " --name " +
                                         options.projection_name);
            named_recipe = d->recipe;
            named_kernel = d->kernel;
            named_repair = d->repair;
            named_self = d->self_policy;
            named_radius = d->radius;
            named_k = d->k;
        }
        if (named_k == 0) throw std::invalid_argument("a projection needs a neighbour width above 0");
    }
    if (named) {
        derive = true;
        session.graph_source_ = GraphSource::Projection;
        char rtext[32] = "";
        if (named_radius) std::snprintf(rtext, sizeof rtext, " r=%g", *named_radius);
        session.graph_source_detail_ = "projection " + options.projection_name + ": " +
                                       std::string(core::projection_recipe_name(named_recipe)) +
                                       (named_radius ? std::string(rtext) : std::string(" k-NN")) +
                                       (named_kernel == core::ProjectionKernel::Density ? ", density kernel" : "") +
                                       (named_self == core::SelfPolicy::Exclude ? ", k distinct non-self"
                                                                                : ", legacy window") +
                                       (named_repair ? ", low-recall rows repaired with ef " +
                                                           std::to_string(named_repair->ef)
                                                     : std::string()) +
                                       ", k=" + std::to_string(named_k) + ", from the HNSW index";
    } else switch (store_state) {
    case core::EdgeStore::State::Populated: {
        auto store = core::EdgeStore::attach(*session.arena_);
        core::TraceSpan verification(core::TraceStage::Validation);
        verification.count("records", sb.edge_count);
        const auto check = store ? store->verify(n)
                                 : core::EdgeStore::Verification{
                                       false, 0, 0, "store cannot be attached"};
        verification.status(check.ok ? "ok" : "withheld");
        verification.end();
        if (!check.ok) {
            session.graph_source_ = GraphSource::Withheld;
            session.graph_source_detail_ =
                check.bad_records == 0
                    ? "edge store failed verification: " + check.reason
                    : "edge store failed verification: " +
                          std::to_string(check.bad_records) + " of " +
                          std::to_string(sb.edge_count) + " records invalid (first #" +
                          std::to_string(check.first_bad) + ": " + check.reason + ")";
        } else {
            (void)store->load_into(*session.graph_);
            session.graph_source_ = GraphSource::Loaded;
            session.graph_source_detail_ =
                "edge store: " + std::to_string(sb.edge_count) +
                " records loaded";
        }
        break;
    }
    case core::EdgeStore::State::CommittedEmpty:
        session.graph_source_ = GraphSource::CommittedEmpty;
        session.graph_source_detail_ = "edge store: committed empty";
        break;
    case core::EdgeStore::State::Invalid: {
        // The header check failed before any record was read.
        core::TraceSpan verification(core::TraceStage::Validation);
        verification.count("records", 0);
        verification.status("withheld");
        session.graph_source_ = GraphSource::Withheld;
        session.graph_source_detail_ =
            "edge store header is inconsistent (record size, bounds or "
            "counters)";
        break;
    }
    case core::EdgeStore::State::Absent:
    case core::EdgeStore::State::Unsaved:
        derive = true;
        session.graph_source_ = GraphSource::Derived;
        session.graph_source_detail_ =
            std::string("edge store ") +
            core::EdgeStore::state_name(store_state) +
            ": k-NN derived from the HNSW index (graph_k=" +
            std::to_string(options.graph_k) + ")";
        break;
    }
    if (session.graph_source_ == GraphSource::Withheld) {
        std::cerr << "Warning: " << session.graph_source_detail_
                  << "; the graph is withheld: statements are refused, and "
                     "writes that would overwrite the store too\n";
    }

    if (derive) {
        session.deferred_ = std::make_unique<DeferredGraph>();
        auto& d = *session.deferred_;
        d.pending = true;
        d.graph = session.graph_.get();
        d.hnsw = session.hnsw_.get();
        d.index = ix;
        d.vector = get_vec_fn;
        d.k = named ? named_k : options.graph_k;
        d.name = named ? options.projection_name : std::string();
        d.recipe = named_recipe;
        d.kernel = named_kernel;
        d.repair = named_repair;
        d.self = named_self;
        d.radius = named_radius;
        // Only a read-only session derives lazily, and only it may reuse a
        // disposable projection: a writable one commits the derived edges
        // to the arena's own store instead.
        if (session.arena_->read_only()) {
            d.arena = session.arena_.get();
            d.arena_path = path;
            d.cache = named && options.projection_build ? Options::ProjectionCache::ReadWrite
                                                        : resolve_projection_cache(options.projection_cache);
            if (d.cache != Options::ProjectionCache::Off) d.cache_state = "pending";
        } else {
            d.cache_detail = "a writable session commits derived edges to the arena's store";
        }
    }
    if (derive && session.arena_->read_only()) {
        // S1-12: a read-only open derives nothing until something needs
        // the graph (any statement but HELP, graph(), pin(), introspection).
        // Vector, text and index reads never pay for the k-NN rebuild.
        session.graph_source_detail_ += "; built on first use";
    } else if (derive) {
        // A writable session derives now: the migration below commits it.
        session.deferred_->ensure();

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
            } else {
                // The migration is a write: flush so the superblock
                // checksum covers it (without this the next reader finds
                // a stale primary), and say so (spec v1.1 STO-01: "show
                // legacy migration as a write effect").
                session.arena_->flush();
                std::cerr << "Note: legacy arena migrated: " << saved.stored
                          << " derived k-NN edge records (" << saved.arcs
                          << " arcs) committed to a new edge store\n";
                session.graph_source_detail_ += "; committed by migration";
            }
        }
    }
    // Committed relation set (spec v1.1 EVO-03): a writable session
    // starts from exactly the adjacency it just loaded or reconstructed,
    // and from here on only declared relation changes reach it. The
    // working graph above is free to diverge (PREDICT, PATHFIND, automata).
    if (!session.arena_->read_only() &&
        session.graph_source_ != GraphSource::Withheld) {
        session.committed_ =
            std::make_unique<core::Graph>(*session.graph_);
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

    session.text_offsets_ =
        std::make_unique<std::vector<TextOffsetEntry>>();
    session.text_entry_for_node_ =
        std::make_unique<std::vector<uint32_t>>();

    if (sb.text_offset_count > 0 && sb.text_offset_table > 0) {
        auto table_bytes = session.arena_->blob_read(
            sb.text_offset_table,
            static_cast<uint32_t>(sb.text_offset_count * sizeof(TextOffsetEntry)));
        if (!table_bytes.empty()) {
            *session.text_offsets_ =
                copy_text_offsets(table_bytes, sb.text_offset_count);

            const auto& last = session.text_offsets_->back();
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

    // Mirror the derived text base into the heap-stable index: the
    // executor-context get_text lambda reads it there, so a T2-15 text
    // merge that relocates the region stays visible to the captured hook.
    ix->text_base = session.text_blob_base_;

    // Map graph nodes to table entries through HNSW insertion order:
    // table entry i belongs to the entity inserted as HNSW node i, while
    // graph node ids are positions in the ascending live-entity list.
    if (!session.text_offsets_->empty()) {
        uint32_t n_nodes = static_cast<uint32_t>(ix->live.size());
        session.text_entry_for_node_->assign(n_nodes, core::kInvalidNode);
        uint32_t limit = std::min(
            session.hnsw_->node_count(),
            static_cast<uint32_t>(session.text_offsets_->size()));
        for (uint32_t i = 0; i < limit; ++i) {
            auto node = session.node_of(session.hnsw_->node_entity(i));
            if (node && *node < n_nodes) {
                (*session.text_entry_for_node_)[*node] = i;
            }
        }
    }

    // -----------------------------------------------------------------------
    // Build ExecutorContext
    // -----------------------------------------------------------------------

    session.exec_ctx_.graph       = session.graph_.get();
    session.exec_ctx_.communities = session.communities_.get();
    session.exec_ctx_.hnsw_index  = session.hnsw_.get();
    session.exec_ctx_.event_log   = session.event_log_.get();
    session.exec_ctx_.embed_dim   = session.embed_dim_;
    session.exec_ctx_.snippet_max_len = options.snippet_max_len;
    session.exec_ctx_.homology_sample_cap = options.homology_sample_cap;
    session.exec_ctx_.graph_rerank_weight = options.graph_rerank_weight;
    session.exec_ctx_.graph_rerank_predicted_bonus = options.graph_rerank_predicted_bonus;
    session.exec_ctx_.deadline_ms = options.deadline_ms;
    session.exec_ctx_.limits = options.limits;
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

    // ING-04 / RET-01: query text must be embedded under the profile the
    // stored vectors were produced with. When the arena's last recorded run
    // names another encoder, text search is refused (encoder_unavailable)
    // rather than ranked across incomparable representations. A callback
    // without a declared model, or an arena without a ledger, cannot be
    // checked here and is used as given.
    {
        std::optional<systems::RepresentationProfile> query_profile;
        if (options.embed_fn) {
            if (!options.embed_model.empty()) {
                systems::RepresentationProfile p;
                p.producer = "callback";
                p.model = options.embed_model;
                p.dim = session.embed_dim_;
                p.normalization = std::string(systems::kNormalizationUnknown);
                query_profile = std::move(p);
            }
        } else if (session.embedder_) {
            systems::IngestConfig qc;
            qc.embed_model = options.embed_model;
            query_profile = systems::representation_profile(*session.embedder_, qc);
        }
        // Read through the binding check (review 6ae6cee, finding 3.2): a
        // missing or foreign ledger says nothing about the stored vectors.
        const auto ledger =
            systems::read_ledger(path, session.arena_->superblock().lineage_digest);
        const auto recorded = systems::last_recorded_run(ledger);
        // The fixture badge: the stored vectors come from the deterministic
        // stub, whose rankings carry no meaning. With no recorded run the
        // stored vectors are unknown, and a stub query encoder decides.
        // (Stored vectors from a real encoder keep NEAREST meaningful; a
        // stub query against them is refused by the drift check below.)
        if (recorded && (recorded->provider == systems::kFixtureProducer ||
                         (recorded->profile && recorded->profile->producer == systems::kFixtureProducer)))
            session.exec_ctx_.fixture_encoder = std::string(systems::kFixtureProducer);
        else if (!recorded && session.embedder_ && session.embedder_->name() == systems::kFixtureProducer)
            session.exec_ctx_.fixture_encoder = std::string(systems::kFixtureProducer);
        if (recorded && query_profile) {
            std::optional<std::string> drift;
            if (recorded->profile) {
                query_profile->metric = recorded->profile->metric;  // an index property
                drift = systems::profile_drift(*recorded->profile, *query_profile);
            } else if (recorded->provider != query_profile->producer) {
                drift = "producer " + recorded->provider + " vs " + query_profile->producer;
            }
            if (drift) {
                session.exec_ctx_.embed_text = nullptr;
                session.exec_ctx_.embed_unavailable =
                    "the stored vectors were produced under another profile (" + *drift + ")";
            }
        }
        // The arena bound a ledger that is gone or is not its own: the
        // encoder of its vectors is unknown, so the implicit stub may not
        // stand in for it. A query encoder the caller names is used as
        // given; lexical search and raw-vector operations are unaffected.
        if (!ledger.problem.empty() && !options.embed_fn && options.embed_cmd.empty()) {
            session.exec_ctx_.embed_text = nullptr;
            session.exec_ctx_.fixture_encoder.clear();
            session.exec_ctx_.embed_unavailable =
                "the encoder of the stored vectors is unknown: " + ledger.problem +
                ". Name the query encoder (--embed-cmd, or an embedding callback), or restore "
                "the arena's own ledger";
        }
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
    {
        const core::HyperArena* arena_raw = session.arena_.get();
        const core::HNSWIndex* hnsw_ro = session.hnsw_.get();
        session.exec_ctx_.entity_incarnation =
            [arena_raw, hnsw_ro, ix_ptr](EntityId eid) -> std::optional<uint32_t> {
                return incarnation_of(arena_raw, hnsw_ro, ix_ptr, eid);
            };
    }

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

    // Text accessor (graph node → table entry → blob). The table, the
    // entry map and the text base are read through heap-stable pointers
    // so a T2-15 merge that grows or relocates them stays visible here.
    if (!session.text_offsets_->empty()) {
        const auto* offsets_vec = session.text_offsets_.get();
        const auto* entry_vec  = session.text_entry_for_node_.get();

        session.exec_ctx_.get_text =
            [arena_raw, offsets_vec, entry_vec,
             ix_ptr](uint32_t node_id) -> std::string {
                if (!entry_vec || node_id >= entry_vec->size()) return {};
                auto entry = (*entry_vec)[node_id];
                if (entry == core::kInvalidNode ||
                    entry >= offsets_vec->size())
                    return {};
                auto abs_offset =
                    ix_ptr->text_base + (*offsets_vec)[entry].offset;
                auto sv = arena_raw->blob_read_string(
                    abs_offset, (*offsets_vec)[entry].length);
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

    // T2-16: bind the process-lifetime plugin manager so autoloaded
    // plugins' deferred component registrations replay into this arena.
    // Writable sessions only — replay writes into the registry region.
    // The pending list is one-shot, so the first writable arena opened
    // in a process receives the components (the CLI opens one arena per
    // run; see PluginManager::bind_registry).
    if (!options.read_only) {
        // The count is not needed: conflicts are logged by the manager and
        // stay pending.
        (void)systems::PluginManager::process().bind_registry(
            &session.arena_->components());
    }

    // Identity (ARC-01): every result the session's executor returns is
    // stamped with the generation it was admitted at.
    session.identity_ = std::make_unique<IdentityState>();
    session.identity_->graph = session.graph_.get();
    session.identity_->committed = session.committed_.get();
    session.identity_->labels = session.communities_.get();
    session.identity_->index = session.entity_index_.get();
    session.identity_->source = graph_source_name(session.graph_source_);
    IdentityState* id_state = session.identity_.get();
    session.exec_ctx_.generation = [id_state] { return id_state->refresh().generation; };
    session.exec_ctx_.arena_id = core::arena_id_hex(session.arena_->superblock());
    // GRA-04: the edges table names each relation's contributing
    // assertions. The companion is reloaded only when its size or time
    // changes; an unusable companion leaves the column empty.
    {
        struct LedgerCache {
            std::filesystem::path arena;
            std::string arena_id;
            std::uintmax_t size = static_cast<std::uintmax_t>(-1);
            std::filesystem::file_time_type mtime{};
            std::optional<systems::AssertionLedger> ledger;
        };
        auto cache = std::make_shared<LedgerCache>();
        cache->arena = session.arena_->path();
        cache->arena_id = session.exec_ctx_.arena_id;
        core::HyperArena* arena_raw = session.arena_.get();
        const core::HNSWIndex* hnsw_ro = session.hnsw_.get();
        EntityIndex* ix_ptr = session.entity_index_.get();
        session.exec_ctx_.relation_assertions = [cache, arena_raw, hnsw_ro, ix_ptr](
                                                    EntityId a, EntityId b,
                                                    uint8_t type) -> std::string {
            const auto path = systems::AssertionLedger::path_for(cache->arena);
            std::error_code ec;
            const auto size = std::filesystem::file_size(path, ec);
            if (ec) return {};
            const auto mtime = std::filesystem::last_write_time(path, ec);
            if (ec) return {};
            if (!cache->ledger || size != cache->size || mtime != cache->mtime) {
                auto led = systems::AssertionLedger::load(cache->arena, cache->arena_id);
                cache->size = size;
                cache->mtime = mtime;
                if (!led) {
                    cache->ledger.reset();
                    return {};
                }
                cache->ledger = std::move(*led);
            }
            const systems::IncarnationFn inc = [&](EntityId e) -> std::optional<uint32_t> {
                if (!arena_raw->entities().is_alive(e)) return std::nullopt;
                if (auto i = incarnation_of(arena_raw, hnsw_ro, ix_ptr, e)) return i;
                return 0u;
            };
            std::string out;
            for (const auto* x : cache->ledger->active(a, b, static_cast<core::EdgeType>(type), inc)) {
                if (!out.empty()) out += ',';
                out += std::to_string(x->id);
            }
            return out;
        };
    }
    // S1-12: a deferred k-NN graph is derived before the first statement
    // that reads it, ahead of admission so the result's generation names
    // the derived state. HELP reads nothing.
    if (session.deferred_) {
        session.exec_ctx_.prepare = [d = session.deferred_.get()](const query::Statement& s) {
            if (!std::holds_alternative<query::HelpStmt>(s)) d->ensure();
        };
    }
    if (session.graph_source_ == GraphSource::Withheld) {
        session.exec_ctx_.graph_withheld = session.graph_source_detail_;
    }

    open_span.status("ok");
    return session;
}

SessionIdentity ArenaSession::IdentityState::refresh() {
    SessionIdentity now;
    now.graph_source = source;
    now.graph_revision = graph ? graph->revision() : 0;
    now.committed_revision = committed ? committed->revision() + 1 : 0;
    now.labels_digest = labels ? identity_digest(*labels) : 0;
    now.field_revision = field_revision;
    if (index) {
        now.live_rows = index->live.size();
        now.live_digest = identity_digest(index->live);
        now.vector_base = index->vector_base;
    }
    if (last.generation == 0 || !now.same_state(last)) {
        now.generation = last.generation + 1;
        last = now;
    }
    return last;
}

std::string ArenaSession::introspect_json(std::string_view backend) const {
    ensure_graph();  // it reports edge counts and types
    const SessionIdentity id = identity();
    std::size_t pairs = 0;
    std::set<std::string> types;
    graph_->for_each_edge([&pairs, &types](uint32_t src, const core::HalfEdge& e) {
        if (src <= e.target) ++pairs;
        types.insert(query::edge_type_name(e.type));
    });
    util::JsonWriter w;
    w.begin_object();
    w.key("backend");             w.value(backend);
    w.key("dialect");             w.value("cql-v1");
    w.key("read_only");           w.value(opts_.read_only);
    w.key("graph_source");        w.value(graph_source_name(graph_source_));
    w.key("graph_source_detail"); w.value(graph_source_detail_);
    w.key("projection_cache");    w.raw(projection_cache_json());
    w.key("generation");          w.value(id.generation);
    w.key("arena");               w.value(exec_ctx_.arena_id);
    w.key("field_revision");      w.value(id.field_revision);
    w.key("nodes");               w.value(graph_->num_nodes());
    w.key("edges");               w.value(static_cast<uint64_t>(pairs));
    w.key("edge_types");
    w.begin_array();
    for (const auto& t : types) w.value(t);
    w.end_array();
    w.key("embedder");
    w.value(opts_.embed_fn ? "callback" : (!opts_.embed_cmd.empty() ? "command" : "stub"));
    w.key("capabilities");
    w.begin_array();
    for (const auto& c : query::context_capabilities(exec_ctx_)) w.value(c);
    w.end_array();
    w.end_object();
    return w.take();
}

void ArenaSession::DeferredGraph::probe() {
    if (probed || !pending) return;
    probed = true;
    const auto n = static_cast<uint32_t>(index->live.size());
    // The projection sidecar: a matching, valid one replaces the search.
    if (cache != Options::ProjectionCache::Off && arena != nullptr) {
        core::ProjectionKey pk;
        {
            // The key binds the whole file: on a large arena this hash is
            // most of a sidecar open.
            core::TraceSpan hashing(core::TraceStage::Validation);
            hashing.count("bytes", arena->mapped_size());
            core::Sha256 file;
            file.update(std::span<const std::byte>(
                static_cast<const std::byte*>(arena->mapped_data()), arena->mapped_size()));
            pk.file = file.finish();
        }
        pk.recipe = "hnsw-knn/1: per live row in row order, search(vector, k); skip self and "
                    "rows not live; undirected arc, affinity 1/(1+length), length = "
                    "analysis_length; a repeated pair keeps its first arc";
        // A named projection's recipe changes the arcs (the default sidecar
        // keeps its historical key).
        if (recipe == core::ProjectionRecipe::Mutual)
            pk.recipe += "; mutual/1: a pair is kept only when each row lists the other";
        else if (recipe == core::ProjectionRecipe::Directed)
            pk.recipe += "; directed/1: each row keeps only its own choices, as one-way arcs";
        else if (recipe == core::ProjectionRecipe::Radius && radius) {
            char r[32];
            std::snprintf(r, sizeof r, "%.17g", *radius);
            pk.recipe += std::string("; radius/1: every pair whose analysis length is at most ") + r +
                         ": search k + 2, doubling until a candidate lies beyond r or the index has no more; "
                         "order by analysis length, then passage id; undirected";
        }
        if (self == core::SelfPolicy::Exclude)
            pk.recipe += "; self/2: k distinct live non-self neighbours: search k + 2, doubling while tombstones "
                         "or filters leave fewer than k + 1 and the index has more, up to 8(k + 2); order by "
                         "analysis length, then passage id; trim to k; all-zero vectors excluded as rows and "
                         "as choices";
        if (kernel == core::ProjectionKernel::Density)
            pk.recipe += "; density/1: affinity exp(-length^2/max(sigma_u*sigma_v,1e-12)), sigma = the "
                         "largest positive length among the row's own choices, else the median sigma, "
                         "else 1; a zero-length duplicate has affinity 1";
        if (repair) {
            char below[32];
            std::snprintf(below, sizeof below, "%.17g", repair->below);
            pk.recipe += "; repair/1: exact recall@k on every ceil(n/" + std::to_string(repair->sample) +
                         ")-th row from row 0 (at most " + std::to_string(repair->sample) +
                         "); sampled rows below " + below + " and their own choices searched again with ef " +
                         std::to_string(repair->ef);
        }
        {
            core::FramedDigest scope("aprn/projection-scope/1");
            scope.u64(n);
            for (const EntityId e : index->live) scope.u64(e);
            pk.scope = scope.finish();
        }
        if (const auto run = systems::last_recorded_run(arena_path); run && run->profile)
            pk.model = run->profile->id;
        {
            core::FramedDigest ann("aprn/projection-ann/1");
            ann.u64(hnsw->node_count()).u64(hnsw->entry_point()).u64(hnsw->current_max_layer());
            ann.u64(hnsw->dim()).u64(static_cast<uint64_t>(hnsw->metric()));
            ann.u64(static_cast<uint64_t>(hnsw->selection())).u64(hnsw->ef_search());
            pk.ann = ann.finish();
        }
        pk.k = k;
        pk.tie_policy = "search result order (distance, then entity id)";
        key = pk.digest();
        cache_key = core::to_hex(*key);
        sidecar = name.empty() ? core::projection_sidecar_path(arena_path)
                               : core::named_projection_csr(arena_path, name);
        core::TraceSpan loading(core::TraceStage::GraphBuild);
        core::MetricTimer timer("aprn_projection_build_seconds", {{"recipe", "knn_load"}});
        auto read = core::read_projection_sidecar(sidecar, *key, n);
        cache_state = std::string(core::sidecar_state_name(read.state));
        cache_detail = read.reason;
        loading.status(cache_state);
        if (read.state != core::SidecarState::Hit) timer.cancel();  // a miss builds nothing
        if (read.state == core::SidecarState::Hit) {
            loading.count("arcs", read.projection.arcs.size());
            core::projection_into_graph(read.projection, *graph, core::EdgeType::HNSW);
            keep_ranks(read.projection);
            if (read.projection.ranked) {
                uint32_t most = 0;
                for (const auto& a : read.projection.arcs) most = std::max(most, a.rank_out);
                effective_k = most;
            }
            cache_detail = std::to_string(read.projection.arcs.size()) + " arcs loaded from " +
                           sidecar.filename().string();
            pending = false;
        }
    }
}

void ArenaSession::DeferredGraph::keep_ranks(const core::CsrProjection& projection) {
    ranks.clear();
    if (!projection.ranked) return;
    for (uint32_t u = 0; u < projection.rows(); ++u)
        for (uint64_t i = projection.offsets[u]; i < projection.offsets[u + 1]; ++i) {
            const auto& a = projection.arcs[i];
            ranks[(static_cast<uint64_t>(u) << 32) | a.target] = {a.rank_out, a.rank_in};
        }
}

std::string ArenaSession::effective_recipe_json() const {
    const auto runs = systems::recorded_runs(arena_path_);
    const systems::RecordedRunSources* last_graph = nullptr;
    for (const auto& r : runs)
        if (r.graph_k) last_graph = &r;
    util::JsonWriter w;
    w.begin_object();
    w.key("graph_source"); w.value(graph_source_name(graph_source_));
    w.key("requested_k");
    if (deferred_) w.value(deferred_->k);
    else if (last_graph) w.value(*last_graph->graph_k);
    else w.null_value();
    w.key("effective_k");
    if (deferred_ && deferred_->effective_k) w.value(*deferred_->effective_k);
    else w.null_value();
    w.key("self_policy");
    if (deferred_) w.value(core::self_policy_name(deferred_->self));
    else if (last_graph) w.value(last_graph->graph_self_policy);
    else w.null_value();
    w.key("run_history");
    w.begin_array();
    for (const auto& r : runs) {
        w.begin_object();
        w.key("run"); w.value(r.run);
        w.key("graph_k");
        if (r.graph_k) w.value(*r.graph_k); else w.null_value();
        w.end_object();
    }
    w.end_array();
    w.key("row_map_digest");
    {
        core::FramedDigest rows("aprn/projection-scope/1");
        const auto& live = live_entities();
        rows.u64(live.size());
        for (const EntityId e : live) rows.u64(e);
        w.value(core::to_hex(rows.finish()));
    }
    w.end_object();
    return w.take();
}

std::optional<std::pair<uint32_t, uint32_t>> ArenaSession::arc_ranks(uint32_t u, uint32_t v) const {
    ensure_graph();
    if (!deferred_) return std::nullopt;
    const auto it = deferred_->ranks.find((static_cast<uint64_t>(u) << 32) | v);
    if (it == deferred_->ranks.end()) return std::nullopt;
    return it->second;
}

void ArenaSession::DeferredGraph::ensure() {
    if (!pending) return;
    probe();
    if (!pending) return;
    pending = false;
    const auto n = static_cast<uint32_t>(index->live.size());
    core::TraceSpan deriving(core::TraceStage::GraphBuild);
    deriving.count("rows", n);
    core::MetricTimer timer("aprn_projection_build_seconds", {{"recipe", "knn_derive"}});

    // Historical path: rebuild the k-NN graph from HNSW search. Every row's
    // own choices are collected first (in search order, with their analysis
    // lengths): Mutual keeps only the reciprocal ones, and the density
    // kernel needs every row's local scale before any affinity.
    struct Choice {
        uint32_t target;
        float length;
    };
    std::vector<std::vector<Choice>> choices(n);
    std::vector<std::vector<uint32_t>> chosen(n);  // the same choices, for the input ranks
    // Exclude builds account for what each row met (zero vectors, refills,
    // shortages, duplicates, boundary ties); filled by search_row.
    const bool exclude = self == core::SelfPolicy::Exclude;
    std::vector<uint8_t> zero(exclude ? n : 0, 0);
    std::vector<uint8_t> refilled(exclude ? n : 0, 0), tied(exclude ? n : 0, 0);
    if (exclude) {
        for (uint32_t i = 0; i < n; ++i) {
            const float* vec = vector(index->live[i]);
            if (!vec) continue;
            bool all_zero = true;
            for (uint32_t d = 0; d < hnsw->dim() && all_zero; ++d) all_zero = vec[d] == 0.0f;
            zero[i] = all_zero ? 1 : 0;
        }
    }
    // Translate result entity ids to graph node indices (entity ids are not
    // node indices in general), skipping the row itself.
    const auto rows_of = [&](uint32_t i, const std::vector<core::SearchResult>& results, const float* vec,
                             std::vector<Choice>* with_length) {
        std::vector<uint32_t> out;
        for (const auto& r : results) {
            const auto it = index->to_node.find(r.entity_id);
            if (it == index->to_node.end()) continue;
            const uint32_t target = it->second;
            if (target == i || target >= n || (exclude && zero[target])) continue;
            if (with_length) with_length->push_back({target, hnsw->analysis_length(vec, r.entity_id, r.distance)});
            out.push_back(target);
        }
        return out;
    };
    const auto search_row = [&](uint32_t i, std::size_t ef) {
        choices[i].clear();
        const float* vec = vector(index->live[i]);
        if (!vec || (exclude && zero[i])) {
            chosen[i].clear();
            return;
        }
        if (!exclude) {
            chosen[i] = rows_of(i, hnsw->search(vec, k, ef), vec, &choices[i]);
            return;
        }
        if (radius) {
            // Every usable row within r: widen until a candidate lies beyond.
            std::size_t want = k + 2;
            std::vector<Choice> got;
            for (;;) {
                got.clear();
                const auto hits = hnsw->search(vec, want, ef == 0 ? 0 : std::max<std::size_t>(ef, want));
                std::set<uint32_t> seen;
                float far = 0.0f;
                for (const auto& r : hits) {
                    const float len = hnsw->analysis_length(vec, r.entity_id, r.distance);
                    far = std::max(far, len);
                    const auto it = index->to_node.find(r.entity_id);
                    if (it == index->to_node.end()) continue;
                    const uint32_t target = it->second;
                    if (target == i || target >= n || zero[target] || !seen.insert(target).second) continue;
                    if (len <= *radius) got.push_back({target, len});
                }
                if (far > *radius || hits.size() < want) break;
                want *= 2;
                refilled[i] = 1;
            }
            std::stable_sort(got.begin(), got.end(), [&](const Choice& a, const Choice& b) {
                if (a.length != b.length) return a.length < b.length;
                return index->live[a.target] < index->live[b.target];
            });
            choices[i] = got;
            chosen[i].clear();
            for (const auto& c : got) chosen[i].push_back(c.target);
            return;
        }
        // k distinct live non-self neighbours plus one candidate beyond, to
        // see a tie at the boundary. Tombstones, zero vectors and rows
        // outside the scope leave fewer: widen while the index has more.
        const std::size_t budget = 8 * (static_cast<std::size_t>(k) + 2);
        std::size_t want = k + 2;
        std::vector<Choice> got;
        for (;;) {
            got.clear();
            const auto hits = hnsw->search(vec, want, ef == 0 ? 0 : std::max<std::size_t>(ef, want));
            std::set<uint32_t> seen;
            for (const auto& r : hits) {
                const auto it = index->to_node.find(r.entity_id);
                if (it == index->to_node.end()) continue;
                const uint32_t target = it->second;
                if (target == i || target >= n || zero[target] || !seen.insert(target).second) continue;
                got.push_back({target, hnsw->analysis_length(vec, r.entity_id, r.distance)});
            }
            if (got.size() >= static_cast<std::size_t>(k) + 1 || hits.size() < want || want >= budget) break;
            want = std::min(budget, want * 2);
            refilled[i] = 1;
        }
        std::stable_sort(got.begin(), got.end(), [&](const Choice& a, const Choice& b) {
            if (a.length != b.length) return a.length < b.length;
            return index->live[a.target] < index->live[b.target];
        });
        tied[i] = got.size() > k && got[k - 1].length == got[k].length ? 1 : 0;
        if (got.size() > k) got.resize(k);
        choices[i] = got;
        chosen[i].clear();
        for (const auto& c : got) chosen[i].push_back(c.target);
    };
    for (uint32_t i = 0; i < n; ++i) search_row(i, 0);
    if (repair) {
        // GRA-03: measure exact recall@k on the sample, then search the
        // low rows and their own choices again with the wider beam.
        std::vector<std::pair<uint32_t, std::vector<uint32_t>>> exact;  // sampled row, its exact k
        const uint32_t step = std::max<uint32_t>(1u, (n + repair->sample - 1) / repair->sample);
        for (uint32_t i = 0; i < n && exact.size() < repair->sample; i += step) {
            const float* vec = vector(index->live[i]);
            if (!vec || (exclude && zero[i])) continue;
            // The exact truth follows the row's own rule: excluded rows
            // widen the request, ties go to the smaller passage id.
            std::size_t want = k + 1;
            std::vector<Choice> found;
            for (;;) {
                found.clear();
                const auto hits = hnsw->exact_search(vec, want);
                (void)rows_of(i, hits, vec, &found);
                if (!exclude || found.size() >= k || hits.size() < want) break;
                want *= 2;
            }
            std::stable_sort(found.begin(), found.end(), [&](const Choice& a, const Choice& b) {
                if (a.length != b.length) return a.length < b.length;
                return index->live[a.target] < index->live[b.target];
            });
            std::vector<uint32_t> truth;
            for (const auto& c : found)
                if (truth.size() < k) truth.push_back(c.target);
            if (!truth.empty()) exact.emplace_back(i, std::move(truth));
        }
        const auto recall = [&](uint32_t i, const std::vector<uint32_t>& truth) {
            std::size_t hit = 0;
            for (const uint32_t t : truth) hit += std::count(chosen[i].begin(), chosen[i].end(), t) ? 1u : 0u;
            return static_cast<double>(hit) / static_cast<double>(truth.size());
        };
        std::set<uint32_t> region;
        double before = 0.0;
        for (const auto& [i, truth] : exact) {
            const double r = recall(i, truth);
            before += r;
            if (r < repair->below) {
                ++repair_report.low_rows;
                region.insert(i);
                for (const uint32_t t : chosen[i]) region.insert(t);
            }
        }
        for (const uint32_t i : region) search_row(i, repair->ef);
        double after = 0.0;
        for (const auto& [i, truth] : exact) after += recall(i, truth);
        repair_report.sampled = static_cast<uint32_t>(exact.size());
        repair_report.rebuilt_rows = static_cast<uint32_t>(region.size());
        repair_report.recall_before = exact.empty() ? 0.0 : before / static_cast<double>(exact.size());
        repair_report.recall_after = exact.empty() ? 0.0 : after / static_cast<double>(exact.size());
    }
    std::set<std::pair<uint32_t, uint32_t>> chose;
    uint32_t most = 0;
    for (uint32_t i = 0; i < n; ++i) {
        most = std::max(most, static_cast<uint32_t>(chosen[i].size()));
        for (const uint32_t t : chosen[i]) chose.insert({i, t});
    }
    effective_k = most;
    if (exclude) {
        core::ProjectionAccounting a;
        a.rows = n;
        for (uint32_t i = 0; i < n; ++i) {
            if (zero[i]) {
                ++a.zero_vectors;
                continue;
            }
            a.refilled_rows += refilled[i];
            a.boundary_ties += tied[i];
            if (radius ? chosen[i].empty() : chosen[i].size() < k) ++a.shortage_rows;
            for (const auto& c : choices[i])
                if (c.length <= 0.0f) {
                    ++a.duplicate_rows;
                    break;
                }
        }
        accounting = a;
    }
    std::vector<double> sigma;
    if (kernel == core::ProjectionKernel::Density) {
        std::vector<std::vector<float>> lengths(n);
        for (uint32_t i = 0; i < n; ++i)
            for (const auto& c : choices[i]) lengths[i].push_back(c.length);
        sigma = core::density_scales(lengths);
    }
    for (uint32_t i = 0; i < n; ++i) {
        for (const auto& [target, len] : choices[i]) {
            if (recipe == core::ProjectionRecipe::Mutual && !chose.count({target, i})) continue;
            const float affinity = kernel == core::ProjectionKernel::Density
                                       ? core::density_affinity(len, sigma[i], sigma[target])
                                       : 1.0f / (1.0f + len);
            if (recipe == core::ProjectionRecipe::Directed)
                graph->add_directed_edge(i, target, affinity, len, core::EdgeType::HNSW);
            else
                graph->add_edge(i, target, affinity, len, core::EdgeType::HNSW);
        }
    }

    auto projection = core::projection_from_graph(*graph, core::EdgeType::HNSW);
    core::rank_projection(projection, chosen);
    keep_ranks(projection);
    if (key && cache == Options::ProjectionCache::ReadWrite) {
        std::optional<std::string> error;
        if (!name.empty()) {
            std::error_code ec;
            std::filesystem::create_directories(sidecar.parent_path(), ec);
            if (ec) error = "cannot create " + sidecar.parent_path().string() + ": " + ec.message();
        }
        if (!error) error = core::write_projection_sidecar(sidecar, *key, projection);
        if (!error && !name.empty()) {
            core::ProjectionDescriptor d;
            d.name = name;
            d.recipe = recipe;
            d.kernel = kernel;
            d.repair = repair;
            if (repair) d.repair_report = repair_report;
            d.self_policy = self;
            d.accounting = accounting;
            d.radius = radius;
            d.k = k;
            d.key = cache_key;
            d.arcs = projection.arcs.size();
            d.symmetric = projection.symmetric;
            error = core::write_projection_descriptor(core::named_projection_descriptor(arena_path, name), d);
        }
        if (!cache_detail.empty()) cache_detail += "; ";
        cache_detail += error ? "not written: " + *error
                              : "derived and written (" + std::to_string(projection.arcs.size()) + " arcs)";
    } else if (key) {
        if (!cache_detail.empty()) cache_detail += "; ";
        cache_detail += "derived; read-only cache, not written";
    }
}

std::string ArenaSession::projection_cache_json() const {
    if (!deferred_) return "null";
    util::JsonWriter w;
    w.begin_object();
    w.key("mode");   w.value(projection_cache_mode_name(deferred_->cache));
    w.key("state");  w.value(deferred_->cache_state);
    w.key("detail"); w.value(deferred_->cache_detail);
    w.key("key");
    if (deferred_->cache_key.empty()) w.null_value(); else w.value(deferred_->cache_key);
    w.end_object();
    return w.take();
}

std::string ArenaSession::probe_projection() const {
    if (!deferred_) return "off";
    deferred_->probe();
    return deferred_->cache_state;
}

SessionIdentity ArenaSession::identity() const {
    return identity_ ? identity_->refresh() : SessionIdentity{};
}

std::shared_ptr<const PinnedView> ArenaSession::pin() const {
    if (!identity_) return nullptr;
    ensure_graph();  // a pin copies the graph
    const SessionIdentity id = identity_->refresh();
    if (identity_->pinned && identity_->pinned->generation() == id.generation) {
        return identity_->pinned;
    }
    auto data = std::make_shared<PinnedView::Data>();
    data->identity = id;
    data->arena_id = exec_ctx_.arena_id;
    data->graph = *graph_;
    data->communities = *communities_;
    data->live = entity_index_->live;
    data->to_node = entity_index_->to_node;
    data->text_table = *text_offsets_;
    data->text_entry_for_node = *text_entry_for_node_;
    data->text_base = entity_index_->text_base;
    data->embed_dim = embed_dim_;
    data->arena = arena_;
    if (exec_ctx_.get_metadata) {
        data->has_metadata = true;
        data->metadata.reserve(data->live.size());
        for (uint32_t node = 0; node < data->live.size(); ++node) {
            data->metadata.push_back(exec_ctx_.get_metadata(node));
        }
    }
    data->account();
    identity_->pinned = std::make_shared<const PinnedView>(std::move(data));
    return identity_->pinned;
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
    if (!arena_ || !entity_index_) return nullptr;
    auto data = arena_->blob_read(
        entity_index_->vector_base + static_cast<uint64_t>(eid) * vec_bytes_,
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
    if (!text_entry_for_node_ || !text_offsets_ || !entity_index_ ||
        !arena_) {
        return {};
    }
    if (node_id >= text_entry_for_node_->size()) return {};
    auto entry = (*text_entry_for_node_)[node_id];
    if (entry == core::kInvalidNode || entry >= text_offsets_->size())
        return {};
    auto abs_offset =
        entity_index_->text_base + (*text_offsets_)[entry].offset;
    auto sv = arena_->blob_read_string(
        abs_offset, (*text_offsets_)[entry].length);
    return std::string(sv);
}

const char* ArenaSession::graph_source_name(GraphSource s) noexcept {
    switch (s) {
    case GraphSource::Loaded:         return "loaded";
    case GraphSource::CommittedEmpty: return "committed-empty";
    case GraphSource::Derived:        return "derived";
    case GraphSource::Withheld:       return "withheld";
    case GraphSource::Projection:     return "projection";
    }
    return "unknown";
}

bool ArenaSession::persist_edges() {
    ensure_graph();
    if (!arena_ || !graph_) return false;
    if (graph_source_ == GraphSource::Withheld) {
        // Never overwrite records that failed verification: they may hold
        // curated relations someone has to recover (spec Part 05).
        std::cerr << "Warning: edge persistence refused: "
                  << graph_source_detail_ << "\n";
        return false;
    }
    auto saved = core::EdgeStore::save_graph(*arena_, *graph_);
    if (!saved.ok) {
        std::cerr << "Warning: edge persistence failed: " << saved.error
                  << "\n";
        return false;
    }
    // Explicit publication: the working graph IS the committed set now.
    if (committed_) {
        *committed_ = *graph_;
    }
    return true;
}

bool ArenaSession::persist_committed() {
    if (!arena_ || !committed_) return false;
    auto saved = core::EdgeStore::save_graph(*arena_, *committed_);
    if (!saved.ok) {
        std::cerr << "Warning: edge persistence failed: " << saved.error
                  << "\n";
        return false;
    }
    return true;
}

void ArenaSession::apply_relation_delta(
    const std::function<void(core::Graph& g, bool is_committed)>& delta) {
    if (committed_) {
        delta(*committed_, true);
    }
    if (graph_) {
        delta(*graph_, false);
    }
}

std::optional<uint32_t> ArenaSession::incarnation_of(const core::HyperArena* arena,
                                                     const core::HNSWIndex* hnsw,
                                                     EntityIndex* ix, EntityId eid) {
    if (!arena || !hnsw || !ix || !arena->entities().is_alive(eid)) return std::nullopt;
    const uint32_t nodes = hnsw->node_count();
    if (ix->inc_dirty || ix->inc_nodes != nodes) {
        ix->inc_retired.clear();
        ix->inc_indexed.clear();
        for (uint32_t i = 0; i < nodes; ++i) {
            const EntityId e = hnsw->node_entity(i);
            if (hnsw->node_retired(i)) {
                ++ix->inc_retired[e];
            } else {
                ix->inc_indexed[e] = true;
            }
        }
        ix->inc_nodes = nodes;
        ix->inc_dirty = false;
    }
    if (!ix->inc_indexed.contains(eid)) return std::nullopt;
    const auto it = ix->inc_retired.find(eid);
    return it == ix->inc_retired.end() ? 0u : it->second;
}

std::optional<uint32_t> ArenaSession::incarnation(EntityId eid) const {
    return incarnation_of(arena_.get(), hnsw_.get(), entity_index_.get(), eid);
}

bool ArenaSession::forget_entity(EntityId eid) {
    ensure_graph();
    if (!entity_index_ || !graph_ || !communities_) return false;
    if (!arena_ || arena_->entities().is_alive(eid)) return false;
    entity_index_->inc_dirty = true;  // the index retired its node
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
    // Both adjacency images (working graph, committed set) share the
    // node indexing, so both are snapshotted before the shift.
    auto snapshot = [&](const core::Graph& g) {
        std::vector<PairEdge> keep;
        const auto take = [&](uint32_t src, const core::HalfEdge& e) {
            const EntityId s = live[src];
            const EntityId d = live[e.target];
            if (s == eid || d == eid) return;
            keep.push_back(
                PairEdge{s, d, e.weight, e.length, e.type, e.conductivity});
        };
        g.for_each_edge(take);
        g.for_each_suppressed(take);  // relations under a visible one (GRA-01)
        return keep;
    };
    const std::vector<PairEdge> keep = snapshot(*graph_);
    std::vector<PairEdge> keep_committed;
    if (committed_) {
        keep_committed = snapshot(*committed_);
    }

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
    auto reexpress = [&](core::Graph& g, const std::vector<PairEdge>& edges) {
        g.clear();
        g.ensure_nodes(n);
        for (uint32_t i = 0; i < n; ++i) {
            g.set_entity_map(i, live[i]);
        }
        for (const auto& pe : edges) {
            g.add_directed_edge(
                entity_index_->to_node.at(pe.src),
                entity_index_->to_node.at(pe.dst),
                pe.weight, pe.length, pe.type, pe.conductivity);
        }
    };
    reexpress(*graph_, keep);
    if (committed_) {
        reexpress(*committed_, keep_committed);
    }

    // 4. Community labels: drop the dead slot (shrink only, no realloc).
    communities_->erase(communities_->begin() +
                        static_cast<std::ptrdiff_t>(old_node));

    node_count_ = n;

    // 5. Rebuild the node → text-entry map in the new indexing, mirroring
    //    open(). Filled in place (no growth), so the pointer captured in
    //    executor_context().get_text stays valid.
    if (text_offsets_ && !text_offsets_->empty()) {
        if (text_entry_for_node_->size() > n) {
            text_entry_for_node_->resize(n);
        }
        std::fill(text_entry_for_node_->begin(),
                  text_entry_for_node_->end(),
                  core::kInvalidNode);
        const uint32_t limit = std::min(
            hnsw_->node_count(),
            static_cast<uint32_t>(text_offsets_->size()));
        for (uint32_t i = 0; i < limit; ++i) {
            auto node = node_of(hnsw_->node_entity(i));
            if (node && *node < n) {
                (*text_entry_for_node_)[*node] = i;
            }
        }
    }

    return true;
}

// ---------------------------------------------------------------------------
// Embed2D coordinates (T2-18)
// ---------------------------------------------------------------------------

std::optional<ComponentTypeId>
ensure_embed2d_component(core::HyperArena& arena)
{
    if (auto found = arena.components().find(kEmbed2DComponentName)) {
        return found;
    }
    if (arena.read_only()) {
        return std::nullopt;
    }
    return arena.components().register_component<components::Embed2DComponent>(
        kEmbed2DComponentName);
}

bool ArenaSession::set_embed2d(EntityId eid, float x, float y)
{
    if (!arena_) return false;
    const auto comp = ensure_embed2d_component(*arena_);
    if (!comp) return false;
    if (eid >= arena_->entities().capacity()) return false;
    auto* coords = arena_->components().get<components::Embed2DComponent>(
        *comp, eid);
    if (!coords) return false;
    coords->x = x;
    coords->y = y;
    return true;
}

std::optional<std::pair<float, float>>
ArenaSession::get_embed2d(EntityId eid) const
{
    if (!arena_) return std::nullopt;
    const auto found = arena_->components().find(kEmbed2DComponentName);
    if (!found) return std::nullopt;
    const auto* coords =
        arena_->components().get<components::Embed2DComponent>(*found, eid);
    if (!coords) return std::nullopt;
    return std::make_pair(coords->x, coords->y);
}

// ---------------------------------------------------------------------------
// Session mutations (T2-15: CQL LOAD / INSERT under --write)
// ---------------------------------------------------------------------------

namespace {

/// EmbeddingProvider adapter around an in-process callback
/// (ArenaSession::Options::embed_fn) — the load/insert pipelines get
/// their own provider instance mirroring the session's open() wiring.
class CallbackEmbeddingProvider final : public systems::EmbeddingProvider {
public:
    using Fn = std::function<bool(std::string_view, std::span<float>)>;

    CallbackEmbeddingProvider(Fn fn, uint32_t dim)
        : fn_(std::move(fn)), dim_(dim) {}

    [[nodiscard]] bool embed(std::string_view text,
                             std::span<float> out) override {
        return fn_(text, out);
    }
    [[nodiscard]] uint32_t dim() const noexcept override { return dim_; }
    [[nodiscard]] std::string_view name() const noexcept override {
        return "CallbackEmbeddingProvider";
    }

private:
    Fn fn_;
    uint32_t dim_;
};

/// Escape `s` into a JSON string BODY (no surrounding quotes), mirroring
/// the curation helper so provenance args stay machine-readable.
std::string json_escape(std::string_view s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (const char c : s) {
        switch (c) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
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

} // anonymous namespace

namespace {

/// A failure after a write journal began: roll the arena and its
/// companions back to the journaled state (spec ING-01, T16), then report.
std::unexpected<std::string> journal_fail(core::WriteJournal& journal, core::HyperArena& arena,
                                          std::string message) {
    if (auto rb = journal.rollback(arena); !rb) {
        message += " (and the rollback failed: " + rb.error() +
                   "; the write journal stays, so the next writable open retries it)";
    } else {
        message += "; the arena was rolled back to its state before the write";
    }
    return std::unexpected(std::move(message));
}

void journal_boundary(std::string_view where) {
    if (core::WriteJournal::crash_hook) core::WriteJournal::crash_hook(where);
}

}  // namespace

ArenaSession::IngestSnapshot ArenaSession::take_ingest_snapshot()
    const {
    ensure_graph();
    IngestSnapshot snap;
    if (!entity_index_ || !graph_ || !hnsw_) {
        return snap;
    }
    const auto& live = entity_index_->live;
    snap.live = live;
    snap.labels.reserve(live.size());
    for (std::size_t i = 0; i < live.size(); ++i) {
        snap.labels.push_back(
            i < communities_->size() ? (*communities_)[i] : 0u);
    }
    // The adopt publishes what it rebuilds, so it starts from the
    // COMMITTED relations: working-graph-only changes (predictions, flow
    // state) must not ride a LOAD / INSERT onto disk (spec T13). A
    // read-only session cannot adopt; the working graph is its fallback.
    const core::Graph& source = committed_ ? *committed_ : *graph_;
    // Suppressed relations too: a manual link over a proximity edge keeps
    // both (spec GRA-01/04).
    const auto take = [&snap, &live](uint32_t src, const core::HalfEdge& e) {
        snap.edges.push_back(IngestSnapshot::PairEdge{
            live[src], live[e.target],
            e.weight, e.length, e.type, e.conductivity});
    };
    source.for_each_edge(take);
    source.for_each_suppressed(take);
    snap.vector_base = entity_index_->vector_base;
    if (text_offsets_) {
        snap.text_table = *text_offsets_;
    }
    snap.text_base = entity_index_->text_base;
    snap.hnsw_nodes = hnsw_->node_count();
    return snap;
}

std::unique_ptr<systems::EmbeddingProvider>
ArenaSession::make_embedder(uint32_t dim) const {
    if (opts_.embed_fn) {
        return std::make_unique<CallbackEmbeddingProvider>(
            opts_.embed_fn, dim);
    }
    if (!opts_.embed_cmd.empty()) {
        return std::make_unique<systems::ExternalEmbeddingProvider>(
            opts_.embed_cmd, dim);
    }
    return std::make_unique<systems::StubEmbeddingProvider>(dim);
}

query::ExecutorContext::MutationResult
ArenaSession::load_file(const std::string& path,
                        const std::string& label,
                        const std::string& mapping_path, bool has_dim,
                        uint32_t dim, const core::OpControl& control) {
    if (!arena_) {
        return std::unexpected(std::string{"session is not initialized"});
    }
    if (arena_->read_only()) {
        return std::unexpected(std::string{"arena is open read-only"});
    }
    if (graph_source_ == GraphSource::Withheld) {
        return std::unexpected("edge store withheld: " + graph_source_detail_);
    }
    std::error_code ec;
    if (!std::filesystem::is_regular_file(path, ec)) {
        return std::unexpected("not a readable file: " + path);
    }

    systems::FieldMapping mapping;
    if (!mapping_path.empty()) {
        auto loaded = systems::load_field_mapping(mapping_path);
        if (!loaded) {
            return std::unexpected("mapping load failed: " +
                                    loaded.error());
        }
        mapping = *loaded;
    }

    // DIM asserts the arena's embedding dimension (absent → the arena's).
    const uint32_t provider_dim = has_dim ? dim : embed_dim_;
    if (provider_dim == 0) {
        return std::unexpected(
            "arena has no embedding dimension; specify DIM <n>");
    }
    if (embed_dim_ != 0 && provider_dim != embed_dim_) {
        return std::unexpected(
            "embedding dimension " + std::to_string(provider_dim) +
            " does not match arena embedding dimension " +
            std::to_string(embed_dim_));
    }
    if (embed_dim_ == 0) {  // only reachable when DIM was given
        embed_dim_ = provider_dim;
        vec_bytes_ =
            static_cast<std::size_t>(provider_dim) * sizeof(float);
    }

    if (auto ready = prepare_append("LOAD"); !ready) {
        return std::unexpected(ready.error());
    }
    auto journal = core::WriteJournal::begin(*arena_, arena_path_, "LOAD");
    if (!journal) {
        return std::unexpected("LOAD refused before writing: " + journal.error());
    }
    const IngestSnapshot snap = take_ingest_snapshot();

    systems::IngestConfig icfg{};
    icfg.build_graph = false;  // the session graph is rebuilt below
    icfg.merge_populated = false;  // adopt_ingest merges after the run
    icfg.hnsw.dim = provider_dim;
    icfg.hnsw.seed = 42;  // deterministic layer assignment (CLI default)
    icfg.control = control;
    icfg.embed_model = opts_.embed_model;
    systems::IngestPipeline pipeline(
        *arena_, make_embedder(provider_dim), icfg);
    auto result = pipeline.ingest_file(path, mapping);
    if (!result) {
        return journal_fail(*journal, *arena_, "ingest failed: " + result.error());
    }
    journal_boundary("pipeline");

    // Provenance args: machine-readable summary of the load.
    std::string args = "{\"path\":\"" + json_escape(path) + "\"";
    if (!label.empty()) {
        args += ",\"label\":\"" + json_escape(label) + "\"";
    }
    args +=
        ",\"documents\":" + std::to_string(result->documents_read) +
        ",\"chunks\":" + std::to_string(result->chunks_created) +
        ",\"entities\":" + std::to_string(result->entities_stored) +
        "}";

    auto adopted = adopt_ingest(pipeline, snap, "load", args, opts_.graph_k);
    if (!adopted) {
        return journal_fail(*journal, *arena_, adopted.error());
    }
    journal_boundary("adopted");
    if (auto committed = journal->commit(*arena_); !committed) {
        return std::unexpected("LOAD wrote the arena but could not commit it: " + committed.error());
    }

    std::string msg =
        "loaded " + std::to_string(result->documents_read) +
        " document(s) from " + path + ": " +
        std::to_string(result->chunks_created) + " chunk(s), " +
        std::to_string(result->entities_stored) +
        (result->entities_stored == 1 ? " entity" : " entities") +
        " added";
    if (!label.empty()) {
        msg += " as '" + label + "'";
    }
    return msg;
}

std::expected<EntityId, std::string>
ArenaSession::insert_node(const std::string& text,
                          const std::vector<float>& vector,
                          bool has_vector, const std::string& metadata,
                          bool has_metadata) {
    if (!arena_) {
        return std::unexpected(std::string{"session is not initialized"});
    }
    if (arena_->read_only()) {
        return std::unexpected(std::string{"arena is open read-only"});
    }
    if (graph_source_ == GraphSource::Withheld) {
        return std::unexpected("edge store withheld: " + graph_source_detail_);
    }
    if (text.empty()) {
        return std::unexpected(
            "INSERT NODE text must not be empty");
    }

    // Metadata must be a JSON object (mirrors curation edit_meta); the
    // pipeline persists it verbatim, so validate + compact up front.
    std::string metadata_json;
    if (has_metadata) {
        confy::Value value;
        try {
            value = confy::Value::parse(metadata);
        } catch (const std::exception& e) {
            return std::unexpected(std::string("invalid JSON: ") +
                                   e.what());
        }
        if (!value.is_object()) {
            return std::unexpected(
                std::string{"metadata must be a JSON object"});
        }
        metadata_json = value.dump();
    }

    if (embed_dim_ == 0) {
        return std::unexpected(
            "arena has no embedding dimension; cannot embed text");
    }
    const uint32_t provider_dim = embed_dim_;

    if (auto ready = prepare_append("INSERT", 1); !ready) {
        return std::unexpected(ready.error());
    }
    auto journal = core::WriteJournal::begin(*arena_, arena_path_, "INSERT");
    if (!journal) {
        return std::unexpected("INSERT refused before writing: " + journal.error());
    }
    const IngestSnapshot snap = take_ingest_snapshot();

    systems::StructuredDocument doc{
        .text = text,
        .embedding = has_vector ? vector : std::vector<float>{},
        .metadata_json = metadata_json,
    };

    // Exactly one chunk: chunk the text whole (the chunker emits the
    // full-length chunk once at overlap 0 / min length 0).
    systems::IngestConfig icfg{};
    icfg.build_graph = false;
    icfg.merge_populated = false;  // adopt_ingest merges after the run
    icfg.chunk.chunk_size = static_cast<uint32_t>(
        std::min<std::uint64_t>(std::numeric_limits<uint32_t>::max(),
                                  text.size()));
    icfg.chunk.chunk_overlap = 0;
    icfg.chunk.min_chunk_len = 0;
    icfg.hnsw.dim = provider_dim;
    icfg.hnsw.seed = 42;
    icfg.embed_model = opts_.embed_model;
    systems::IngestPipeline pipeline(
        *arena_, make_embedder(provider_dim), icfg);
    auto result = pipeline.ingest_structured({doc});
    if (!result) {
        return journal_fail(*journal, *arena_, "ingest failed: " + result.error());
    }
    journal_boundary("pipeline");

    std::string args =
        "{\"chars\":" + std::to_string(text.size()) +
        ",\"vector\":" + std::string(has_vector ? "true" : "false") +
        ",\"metadata\":" + std::string(has_metadata ? "true" : "false") +
        "}";
    auto adopted = adopt_ingest(pipeline, snap, "insert", args, opts_.graph_k);
    if (!adopted) {
        return journal_fail(*journal, *arena_, adopted.error());
    }
    if (adopted->size() != 1) {
        return journal_fail(*journal, *arena_,
                            "pipeline stored " + std::to_string(adopted->size()) +
                                " entities, expected exactly 1");
    }
    journal_boundary("adopted");
    if (auto committed = journal->commit(*arena_); !committed) {
        return std::unexpected("INSERT wrote the arena but could not commit it: " + committed.error());
    }
    return adopted->front();
}

std::expected<systems::IngestResult, std::string>
ArenaSession::ingest_documents(
    const std::vector<systems::StructuredDocument>& documents,
    std::unique_ptr<systems::EmbeddingProvider> embedder,
    const systems::IngestConfig& config, std::string_view provenance_op,
    std::string_view provenance_args,
    systems::IngestPipeline::ProgressCallback progress) {
    if (!arena_) {
        return std::unexpected(std::string{"session is not initialized"});
    }
    if (arena_->read_only()) {
        return std::unexpected(std::string{"arena is open read-only"});
    }
    if (graph_source_ == GraphSource::Withheld) {
        return std::unexpected("edge store withheld: " + graph_source_detail_);
    }
    if (!embedder) {
        return std::unexpected(
            std::string{"no embedding provider given"});
    }
    if (embed_dim_ == 0) {
        return std::unexpected(
            "arena has no embedding dimension; cannot ingest");
    }
    if (embedder->dim() != embed_dim_) {
        return std::unexpected(
            "embedding dimension " +
            std::to_string(embedder->dim()) +
            " does not match arena embedding dimension " +
            std::to_string(embed_dim_));
    }

    if (auto ready = prepare_append("ingest"); !ready) {
        return std::unexpected(ready.error());
    }
    auto journal = core::WriteJournal::begin(*arena_, arena_path_, std::string(provenance_op));
    if (!journal) {
        return std::unexpected("ingest refused before writing: " + journal.error());
    }
    const IngestSnapshot snap = take_ingest_snapshot();

    systems::IngestConfig icfg = config;
    icfg.build_graph = false;      // the session graph is rebuilt below
    icfg.recorded_graph_k = config.graph_k;  // ... with this width, recorded in the run
    icfg.merge_populated = false;  // adopt_ingest merges after the run
    icfg.hnsw.dim = embed_dim_;
    systems::IngestPipeline pipeline(*arena_, std::move(embedder),
                                     icfg);
    if (progress) {
        pipeline.set_progress_callback(std::move(progress));
    }
    auto result = pipeline.ingest_structured(documents);
    if (!result) {
        return journal_fail(*journal, *arena_, "ingest failed: " + result.error());
    }
    journal_boundary("pipeline");

    auto adopted = adopt_ingest(pipeline, snap, provenance_op,
                              provenance_args, config.graph_k);
    if (!adopted) {
        return journal_fail(*journal, *arena_, adopted.error());
    }
    journal_boundary("adopted");
    if (auto committed = journal->commit(*arena_); !committed) {
        return std::unexpected("ingest wrote the arena but could not commit it: " + committed.error());
    }
    return result;
}

std::expected<void, std::string>
ArenaSession::prepare_append(std::string_view op,
                             std::optional<uint64_t> rows) {
    auto& entities = arena_->entities();
    uint64_t live = 0;
    uint64_t highest = 0;
    std::optional<EntityId> gap;
    entities.for_each_alive([&](EntityId eid) {
        if (!gap && eid != live) gap = live;
        highest = eid;
        ++live;
    });
    // Free ids below the highest live one: lowest-first allocation fills
    // them before appending, so a run of at least that many rows closes
    // every gap.
    const uint64_t holes = live == 0 ? 0 : highest + 1 - live;
    if (holes > 0 && !(rows && *rows >= holes)) {
        return std::unexpected(
            std::string{op} + " refused before writing: entity id " +
            std::to_string(*gap) + " is free while ids up to " +
            std::to_string(highest) + " are live (" + std::to_string(holes) +
            " deleted row(s) leave a gap), and the rows this adds must keep "
            "the ids a contiguous 0..N-1 range" +
            (rows ? " (it adds " + std::to_string(*rows) + ")" : std::string{}) +
            ". Nothing was written. To add to this corpus, compact it into a "
            "new arena first (aprn compact SOURCE DESTINATION), which closes the "
            "gaps and writes an old-to-new id map.");
    }
    entities.reorder_free_ids_lowest_first();
    return {};
}

std::expected<std::vector<EntityId>, std::string>
ArenaSession::adopt_ingest(systems::IngestPipeline& pipeline,
                            const IngestSnapshot& snap,
                            std::string_view provenance_op,
                            std::string_view provenance_args,
                            uint32_t knn_k) {
    if (!arena_ || !graph_ || !communities_ || !entity_index_ ||
        !hnsw_ || !text_offsets_ || !text_entry_for_node_) {
        return std::unexpected(std::string{"session is not initialized"});
    }
    if (arena_->read_only()) {
        return std::unexpected(std::string{"arena is open read-only"});
    }
    if (graph_source_ == GraphSource::Withheld) {
        return std::unexpected("edge store withheld: " + graph_source_detail_);
    }

    auto& arena = *arena_;
    auto& sb   = arena.superblock();
    auto* ix   = entity_index_.get();
    const uint64_t vb = static_cast<uint64_t>(vec_bytes_);
    const auto& new_ids = pipeline.run_entity_ids();
    const auto& new_slots = pipeline.run_entity_slots();
    if (new_ids.empty()) {
        return std::unexpected(
            std::string{"ingest produced no entities"});
    }

    // 1. Merged live list + contiguity gate: the canonical block formula
    //    (base + eid * vec_bytes) needs a hole-free live id range.
    ix->live.clear();
    arena.entities().for_each_alive(
        [&ix](EntityId eid) { ix->live.push_back(eid); });
    bool contiguous = true;
    for (std::size_t i = 1; i < ix->live.size(); ++i) {
        if (ix->live[i] != ix->live[i - 1] + 1) {
            contiguous = false;
            break;
        }
    }
    const uint64_t first_id = ix->live.front();
    if (!arena.blob_align()) {
        return std::unexpected(std::string{"blob heap full (vector repack alignment)"});
    }
    const uint64_t block_start = sb.blob_heap_used;
    if (!contiguous || first_id * vb > block_start) {
        // prepare_append() refuses gaps before the run, so reaching this
        // means an invariant broke after the pipeline wrote.
        return std::unexpected(
            "internal error: live entity ids are not contiguous after the "
            "run (prepare_append should have refused) — the arena was "
            "appended; reopen it to resynchronize");
    }

    // 2. Vector repack: one fresh block with every live entity's vector
    //    in ascending entity order — old vectors read through the
    //    snapshotted base, run vectors through the pipeline's raw block —
    //    then publish the entity-convention base.
    const uint64_t run_vec_base = pipeline.run_vector_base();
    for (EntityId eid : ix->live) {
        std::span<const std::byte> bytes;
        if (auto it = new_slots.find(eid); it != new_slots.end()) {
            bytes = arena.blob_read(
                run_vec_base + static_cast<uint64_t>(it->second) * vb,
                static_cast<uint32_t>(vb));
        } else {
            bytes = arena.blob_read(
                snap.vector_base + static_cast<uint64_t>(eid) * vb,
                static_cast<uint32_t>(vb));
        }
        if (bytes.empty()) {
            return std::unexpected(
                "vector block for entity " + std::to_string(eid) +
                " is unreadable — arena state inconsistent");
        }
        if (!arena.blob_append(bytes)) {
            return std::unexpected(
                std::string{"blob heap full (vector repack)"});
        }
    }
    const uint64_t repack_base = block_start - first_id * vb;
    sb.vector_base_offset = repack_base;
    ix->vector_base = repack_base;
    vector_base_offset_ = repack_base;

    // 3. Text merge: re-append the old live texts, then the run's texts,
    //    back to back; then one merged table keyed by HNSW node order
    //    (old nodes keep their slots — the pipeline's index appended its
    //    nodes after them; dead old slots keep length-0 placeholders).
    std::vector<TextOffsetEntry> run_table;
    {
        auto table_bytes = arena.blob_read(
            sb.text_offset_table,
            static_cast<uint32_t>(
                sb.text_offset_count * sizeof(TextOffsetEntry)));
        if (table_bytes.empty()) {
            return std::unexpected(
                std::string{"text offset table unreadable"});
        }
        run_table = copy_text_offsets(table_bytes, sb.text_offset_count);
    }
    const uint64_t run_text_base = pipeline.run_text_base();
    const uint64_t text_start = sb.blob_heap_used;
    const uint64_t old_nodes = snap.hnsw_nodes;

    // Real texts are appended immediately (offset recorded); length-0 slots
    // are placeholders whose offset is pinned once appending is done, so
    // the merged table's last entry always ends at the table position and
    // open()'s base derivation stays exact.
    std::vector<std::optional<std::pair<uint64_t, uint32_t>>> cells(
        static_cast<std::size_t>(old_nodes) + run_table.size());
    auto append_text = [&](std::string_view s, std::size_t slot) -> bool {
        if (s.empty()) return true;
        const uint64_t rel = sb.blob_heap_used - text_start;
        if (!arena.blob_append(s)) return false;
        cells[slot] = std::make_pair(rel, static_cast<uint32_t>(s.size()));
        return true;
    };

    for (uint32_t i = 0; i < old_nodes; ++i) {
        const EntityId e = hnsw_->node_entity(i);
        if (!arena.entities().is_alive(e) ||
            i >= snap.text_table.size() ||
            snap.text_table[static_cast<std::size_t>(i)].length == 0) {
            continue;  // placeholder slot
        }
        const auto& ent = snap.text_table[static_cast<std::size_t>(i)];
        auto sv = arena.blob_read_string(snap.text_base + ent.offset,
                                        ent.length);
        if (!append_text(sv, i)) {
            return std::unexpected(
                std::string{"blob heap full (text merge)"});
        }
    }
    for (std::size_t j = 0; j < run_table.size(); ++j) {
        const auto& ent = run_table[j];
        if (ent.length == 0) continue;
        auto sv = arena.blob_read_string(run_text_base + ent.offset,
                                        ent.length);
        if (!append_text(sv, static_cast<std::size_t>(old_nodes) + j)) {
            return std::unexpected(
                std::string{"blob heap full (text merge)"});
        }
    }

    const uint64_t pad = sb.blob_heap_used - text_start;
    std::vector<TextOffsetEntry> merged;
    merged.reserve(cells.size());
    for (const auto& cell : cells) {
        merged.push_back(cell
            ? TextOffsetEntry{cell->first, cell->second, 0}
            : TextOffsetEntry{pad, 0, 0});
    }
    const uint64_t table_pos = sb.blob_heap_used;
    auto table_blob = std::as_bytes(
        std::span<const TextOffsetEntry>{merged.data(), merged.size()});
    if (!arena.blob_append(table_blob)) {
        return std::unexpected(
            std::string{"blob heap full (text table)"});
    }
    sb.text_offset_count = static_cast<uint32_t>(merged.size());
    sb.text_offset_table = table_pos;
    text_blob_base_ = text_start;
    ix->text_base = text_start;
    text_offsets_->swap(merged);

    // 4. Entity index + graph rebuild: surviving COMMITTED edges keep
    //    their entities; kNN edges are added for the NEW entities only,
    //    with knn_k choices each (the stored graph keeps its history:
    //    older nodes gain no choices of their own, and a later canonical
    //    derivation, a named projection, can differ; storage.md). The
    //    working graph's session-only changes are dropped here: their
    //    parent changed, so the analysis copy restarts from the new
    //    committed state (spec EVO-03 "invalidate when its parent
    //    changes").
    const uint32_t n = static_cast<uint32_t>(ix->live.size());
    ix->to_node.clear();
    ix->to_node.reserve(static_cast<std::size_t>(n) * 2);
    for (uint32_t p = 0; p < n; ++p) {
        ix->to_node.emplace(ix->live[p], p);
    }

    graph_->clear();
    graph_->ensure_nodes(n);
    for (uint32_t i = 0; i < n; ++i) {
        graph_->set_entity_map(i, ix->live[i]);
    }
    for (const auto& pe : snap.edges) {
        graph_->add_directed_edge(
            ix->to_node.at(pe.src), ix->to_node.at(pe.dst),
            pe.weight, pe.length, pe.type, pe.conductivity);
    }
    for (EntityId neid : new_ids) {
        const float* vec = get_vector(neid);  // reads the repacked base
        if (!vec) continue;
        const uint32_t src_node = ix->to_node.at(neid);
        auto results = hnsw_->search(vec, knn_k);
        for (const auto& r : results) {
            auto it = ix->to_node.find(r.entity_id);
            if (it == ix->to_node.end() || it->second == src_node) {
                continue;
            }
            const float len = hnsw_->analysis_length(vec, r.entity_id, r.distance);
            graph_->add_edge(src_node, it->second,
                             1.0f / (1.0f + len), len,
                             core::EdgeType::HNSW);
        }
    }

    if (committed_) {
        *committed_ = *graph_;
    }

    // 5. Communities follow entities (old labels kept, new entities → 0).
    communities_->assign(n, 0u);
    for (uint32_t i = 0; i < n; ++i) {
        const EntityId eid = ix->live[i];
        const auto pos = std::lower_bound(
            snap.live.begin(), snap.live.end(), eid);
        if (pos != snap.live.end() && *pos == eid) {
            const auto k = static_cast<std::size_t>(
                pos - snap.live.begin());
            (*communities_)[i] =
                k < snap.labels.size() ? snap.labels[k] : 0u;
        }
    }

    // 6. Node → text-entry map in the new indexing (mirrors open()).
    text_entry_for_node_->assign(n, core::kInvalidNode);
    const uint32_t limit = std::min(
        hnsw_->node_count(),
        static_cast<uint32_t>(text_offsets_->size()));
    for (uint32_t i = 0; i < limit; ++i) {
        auto node = node_of(hnsw_->node_entity(i));
        if (node && *node < n) {
            (*text_entry_for_node_)[*node] = i;
        }
    }
    node_count_ = n;

    // 7. Publish the rebuilt committed set, flush, append the provenance
    //    line (best-effort: a warning, never a failure — curation rule).
    arena.flush();
    if (!persist_committed()) {
        return std::unexpected(
            std::string{"edge persistence failed (store left as-is)"});
    }
    arena.flush();
    const EntityId primary = new_ids.front();
    (void)systems::append_provenance_line(
        arena.path(), provenance_op, primary, provenance_args);
    return new_ids;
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

} // anonymous namespace

std::string session_graph_export(const ArenaSession& session,
                                ExportFormat format,
                                std::size_t snippet_max_len) {
    const core::Graph& g = session.graph();
    const auto& labels = session.communities();
    const bool with_communities = communities_present(labels);

    // Stored Embed2D points, per node — the presence rule mirrors the
    // Python layer's export: the x/y columns exist when ANY live entity
    // carries a point (a registered column reads (0,0) for
    // never-written entities; a live entity outside the column's range
    // exports empty CSV cells / JSON nulls so the row arity stays
    // pinned to the columns).
    const uint32_t n_nodes = g.num_nodes();
    std::vector<std::optional<std::pair<float, float>>> coords(n_nodes);
    bool with_coords = false;
    for (uint32_t i = 0; i < n_nodes; ++i) {
        coords[i] = session.get_embed2d(session.entity_of(i));
        with_coords = with_coords || coords[i].has_value();
    }

    if (format == ExportFormat::CSV) {
        std::string out;
        out += "node_id,entity,degree";
        if (with_communities) out += ",community";
        if (with_coords) out += ",x,y";
        out += ",text\n";
        for (uint32_t i = 0; i < n_nodes; ++i) {
            out += std::to_string(i) + ',' +
                   std::to_string(session.entity_of(i)) + ',' +
                   std::to_string(g.degree(i));
            if (with_communities) {
                out += ',' + std::to_string(
                            i < labels.size() ? labels[i] : 0u);
            }
            if (with_coords) {
                if (coords[i]) {
                    out += ',' + util::json_number(coords[i]->first) +
                           ',' + util::json_number(coords[i]->second);
                } else {
                    out += ",,";
                }
            }
            out += ',' + util::csv_field(clip_snippet(session.get_text(i),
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
    if (with_coords) {
        w.value("x");
        w.value("y");
    }
    w.value("text");
    w.end_array();
    w.key("rows");
    w.begin_array();
    for (uint32_t i = 0; i < n_nodes; ++i) {
        util::JsonWriter row;
        row.begin_array();
        row.value(i);
        row.value(session.entity_of(i));
        row.value(g.degree(i));
        if (with_communities) {
            row.value(i < labels.size() ? labels[i] : 0u);
        }
        if (with_coords) {
            if (coords[i]) {
                row.value(coords[i]->first);
                row.value(coords[i]->second);
            } else {
                row.null_value();
                row.null_value();
            }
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