// src/bindings/apeiron_c.cpp
// ============================================================================
// Apeiron — C API Implementation
// ============================================================================
//
// Wraps C++ objects in opaque C handles for cross-language binding.
//
// ============================================================================

#include "apeiron/bindings/apeiron_c.h"
#include "apeiron/Apeiron.hpp"
#include "apeiron/query/Cql2Session.hpp"
#include "apeiron/systems/Branches.hpp"
#include "apeiron/util/Json.hpp"

#include <algorithm>
#include <cstring>
#include <filesystem>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <stop_token>
#include <string>
#include <unordered_map>
#include <vector>

// The C effect bits are the engine's own (query/AST.hpp).
static_assert(APRN_EFFECT_SESSION_GRAPH ==
              apeiron::query::effect_bit(apeiron::query::Effect::SessionGraph));
static_assert(APRN_EFFECT_LABELS ==
              apeiron::query::effect_bit(apeiron::query::Effect::Labels));
static_assert(APRN_EFFECT_ARENA_WRITE ==
              apeiron::query::effect_bit(apeiron::query::Effect::ArenaWrite));
static_assert(APRN_EFFECT_FILE_EXPORT ==
              apeiron::query::effect_bit(apeiron::query::Effect::FileExport));
static_assert(APRN_EFFECTS_ALL == apeiron::query::kAllEffects);

// ============================================================================
// Thread-local error buffer
// ============================================================================

namespace {

thread_local std::string g_last_error;

void set_error(const std::string& msg) {
    g_last_error = msg;
}

void clear_error() {
    g_last_error.clear();
}

/// A malloc'd copy for the caller to release with aprn_free_string.
char* dup_c_string(const std::string& text) {
    char* out = static_cast<char*>(std::malloc(text.size() + 1));
    if (out) std::memcpy(out, text.c_str(), text.size() + 1);
    return out;
}

/// Blob-heap byte offset where the contiguous vector block begins.
/// Read live from the superblock: 0 means "legacy arena, vectors at base 0",
/// and ingestion updates the field after the vector block is written.
uint64_t vector_block_base(const apeiron::core::HyperArena& arena) {
    return arena.superblock().vector_base_offset;
}

/// Largest embedding dimension the C API takes, as ingest.embedding_dim.
constexpr uint32_t kMaxDim = uint32_t{1} << 20;

/// Largest graph aprn_graph_create builds: each node costs an adjacency
/// list, so 2^32 - 1 nodes ran for minutes before running out of memory.
constexpr uint32_t kMaxGraphNodes = uint32_t{1} << 28;

/// The blob offset of entity `id`'s vector of `dim` floats, or nullopt when
/// the id is past the capacity or the offset would wrap.
std::optional<uint64_t> vector_offset(const apeiron::core::HyperArena& arena, uint64_t id, uint32_t dim) {
    const uint64_t vec_bytes = static_cast<uint64_t>(dim) * sizeof(float);
    if (id >= arena.superblock().entity_capacity) return std::nullopt;
    if (vec_bytes != 0 && id > (UINT64_MAX - vector_block_base(arena)) / vec_bytes) return std::nullopt;
    return vector_block_base(arena) + id * vec_bytes;
}

/// "" when `dim` fits the arena: 1 to kMaxDim, and the arena's own
/// dimension when it records one.
std::string dim_problem(const apeiron::core::HyperArena& arena, uint32_t dim) {
    if (dim == 0 || dim > kMaxDim) return "dim must be from 1 to " + std::to_string(kMaxDim) + " (got " + std::to_string(dim) + ")";
    const uint32_t stored = arena.superblock().embedding_dim;
    if (stored != 0 && stored != dim)
        return "dim " + std::to_string(dim) + " is not the arena's embedding dimension " + std::to_string(stored);
    return {};
}

} // anonymous namespace

// ============================================================================
// Opaque handle structs (C wrappers around C++ objects)
// ============================================================================

struct aprn_arena_t {
    std::unique_ptr<apeiron::core::HyperArena> arena;
};

struct aprn_hnsw_t {
    apeiron::core::HNSWIndex* index = nullptr; // Owned externally or by this struct
    std::unique_ptr<apeiron::core::HNSWIndex> owned;
    std::function<const float*(apeiron::EntityId)> get_vec;
    uint32_t dim = 0;
    apeiron::core::HyperArena* arena = nullptr; // Non-owning; must outlive the handle
};

struct aprn_graph_t {
    std::unique_ptr<apeiron::core::Graph> graph;
};

struct aprn_session_t {
    // Shared: a dialect 2 session keeps its arena session alive.
    std::shared_ptr<apeiron::ArenaSession> session;
};

struct aprn_cql2_t {
    std::shared_ptr<apeiron::ArenaSession> arena;
    std::unique_ptr<apeiron::query::cql2::Session> cql;
    std::mutex run_mutex;    ///< One run at a time
    std::mutex stop_mutex;   ///< Guards `stop` for aprn_cql2_cancel
    std::optional<std::stop_source> stop;
};

struct aprn_pipeline_t {
    std::unique_ptr<apeiron::systems::IngestPipeline> pipeline;
    aprn_arena_t* arena_ref = nullptr; // Non-owning back-reference
};

// ============================================================================
// Version
// ============================================================================

extern "C" {

const char* aprn_version(void) {
    static const std::string ver =
        std::to_string(APEIRON_VERSION_MAJOR) + "." +
        std::to_string(APEIRON_VERSION_MINOR) + "." +
        std::to_string(APEIRON_VERSION_PATCH);
    return ver.c_str();
}

// ============================================================================
// Error Handling
// ============================================================================

const char* aprn_last_error(void) {
    return g_last_error.empty() ? nullptr : g_last_error.c_str();
}

// ============================================================================
// Arena Lifecycle
// ============================================================================

aprn_arena_t* aprn_arena_open(const char* path,
                              size_t size_mb,
                              uint64_t entity_cap,
                              int create,
                              int read_only) {
    clear_error();
    if (path == nullptr) {
        set_error("NULL path");
        return nullptr;
    }
    try {
        apeiron::core::ArenaOptions opts{
            .path = path,
            .size_mb = size_mb,
            .entity_capacity = entity_cap,
            .create_if_missing = (create != 0),
            .read_only = (read_only != 0),
        };

        // Header contract: when the file already exists, size_mb is ignored —
        // the size is derived from the file. Passing a stale size_mb would
        // remap a wrong-sized window (or silently extend the file) and
        // serve garbage blob/vector data while the superblock still looks
        // sane. (Rust-bindings audit, README item 3.)
        std::error_code ec;
        if (std::filesystem::exists(opts.path, ec)) {
            const auto file_size = std::filesystem::file_size(opts.path, ec);
            if (!ec && file_size > 0) {
                constexpr std::size_t kMiB = 1024ULL * 1024ULL;
                opts.size_mb = static_cast<std::size_t>(
                    (file_size + kMiB - 1) / kMiB);
            }
        }

        auto handle = std::make_unique<aprn_arena_t>();
        handle->arena = std::make_unique<apeiron::core::HyperArena>(opts);
        return handle.release();
    } catch (const std::exception& e) {
        set_error(e.what());
        return nullptr;
    }
}

void aprn_arena_flush(aprn_arena_t* arena) {
    clear_error();
    if (arena && arena->arena) {
        try {
            arena->arena->flush();
        } catch (const std::exception& e) {
            set_error(e.what());  // e.g. msync failed; never thrown across the C boundary
        }
    }
}

void aprn_arena_destroy(aprn_arena_t* arena) {
    delete arena;
}

uint64_t aprn_arena_entity_count(const aprn_arena_t* arena) {
    if (!arena || !arena->arena) return 0;
    return arena->arena->superblock().entity_count;
}

uint64_t aprn_arena_entity_capacity(const aprn_arena_t* arena) {
    if (!arena || !arena->arena) return 0;
    return arena->arena->superblock().entity_capacity;
}

uint32_t aprn_arena_embedding_dim(const aprn_arena_t* arena) {
    if (!arena || !arena->arena) return 0;
    return arena->arena->superblock().embedding_dim;
}

// ============================================================================
// Blob Heap
// ============================================================================

size_t aprn_blob_read(const aprn_arena_t* arena,
                      uint64_t offset,
                      uint32_t length,
                      const void** out) {
    clear_error();
    if (!arena || !arena->arena || !out) return 0;
    auto data = arena->arena->blob_read(offset, length);
    if (data.empty()) return 0;
    *out = data.data();
    return data.size();
}

int aprn_get_vector(const aprn_arena_t* arena,
                    uint64_t entity_id,
                    uint32_t dim,
                    const float** out) {
    clear_error();
    if (!arena || !arena->arena || !out) return 0;
    // The arena's own dimension, an id within capacity and an offset that
    // does not wrap: 2^59 * 32 wrapped to 0 and returned vector 0.
    if (const auto why = dim_problem(*arena->arena, dim); !why.empty()) {
        set_error(why);
        return 0;
    }
    const auto offset = vector_offset(*arena->arena, entity_id, dim);
    if (!offset) {
        set_error("entity id " + std::to_string(entity_id) + " is past the arena's capacity");
        return 0;
    }
    auto data = arena->arena->blob_read(*offset, static_cast<uint32_t>(dim * sizeof(float)));
    if (data.empty()) return 0;
    *out = reinterpret_cast<const float*>(data.data());
    return 1;
}

// ============================================================================
// HNSW Index
// ============================================================================

aprn_hnsw_t* aprn_hnsw_create(aprn_arena_t* arena,
                              uint32_t dim,
                              uint16_t M,
                              uint16_t ef_con,
                              uint16_t ef_srch) {
    clear_error();
    if (!arena || !arena->arena) {
        set_error("NULL arena handle");
        return nullptr;
    }
    // dim 0 attached to a stored index and read every vector as empty.
    if (const auto why = dim_problem(*arena->arena, dim); !why.empty()) {
        set_error(why);
        return nullptr;
    }
    try {
        auto handle = std::make_unique<aprn_hnsw_t>();
        handle->dim = dim;

        const auto vec_bytes = static_cast<uint32_t>(dim * sizeof(float));
        auto* arena_raw = arena->arena.get();
        handle->arena = arena_raw;
        handle->get_vec = [arena_raw, dim, vec_bytes](apeiron::EntityId eid) -> const float* {
            // Base is read live: ingestion may publish vector_base_offset
            // after this handle was created.
            const auto offset = vector_offset(*arena_raw, eid, dim);
            if (!offset) return nullptr;
            auto data = arena_raw->blob_read(*offset, vec_bytes);
            if (data.empty()) return nullptr;
            return reinterpret_cast<const float*>(data.data());
        };

        apeiron::core::HNSWConfig cfg{};
        cfg.dim = dim;
        if (M > 0) cfg.M = M;
        if (ef_con > 0) cfg.ef_construction = ef_con;
        if (ef_srch > 0) cfg.ef_search = ef_srch;

        handle->owned = std::make_unique<apeiron::core::HNSWIndex>(
            *arena->arena, cfg, handle->get_vec);
        handle->index = handle->owned.get();
        return handle.release();
    } catch (const std::exception& e) {
        set_error(e.what());
        return nullptr;
    }
}

uint32_t aprn_hnsw_insert(aprn_hnsw_t* idx, uint64_t entity_id) {
    clear_error();
    if (!idx || !idx->index) return UINT32_MAX;
    try {
        // Refused on a read-only arena (it faulted on the write).
        auto result = idx->index->insert(static_cast<apeiron::EntityId>(entity_id));
        if (!result) set_error("the index is full");
        return result.value_or(UINT32_MAX);
    } catch (const std::exception& e) {
        set_error(e.what());
        return UINT32_MAX;
    }
}

uint32_t aprn_hnsw_search(const aprn_hnsw_t* idx,
                          const float* query,
                          size_t k,
                          aprn_search_result_t* results) {
    clear_error();
    if (!idx || !idx->index || !query || !results) return 0;
    try {
        auto hits = idx->index->search(query, k);
        auto n = static_cast<uint32_t>(hits.size());  // search returns at most k
        for (uint32_t i = 0; i < n; ++i) {
            results[i].entity_id = hits[i].entity_id;
            results[i].distance = hits[i].distance;
        }
        return n;
    } catch (const std::exception& e) {
        set_error(e.what());
        return 0;
    }
}

uint32_t aprn_hnsw_node_count(const aprn_hnsw_t* idx) {
    if (!idx || !idx->index) return 0;
    return idx->index->node_count();
}

void aprn_hnsw_destroy(aprn_hnsw_t* idx) {
    delete idx;
}

// ============================================================================
// Graph
// ============================================================================

aprn_graph_t* aprn_graph_create(uint32_t num_nodes) {
    clear_error();
    if (num_nodes > kMaxGraphNodes) {
        set_error("a graph holds at most " + std::to_string(kMaxGraphNodes) + " nodes");
        return nullptr;
    }
    try {
        auto handle = std::make_unique<aprn_graph_t>();
        handle->graph = std::make_unique<apeiron::core::Graph>(num_nodes);
        return handle.release();
    } catch (const std::exception& e) {
        set_error(e.what());
        return nullptr;
    }
}

void aprn_graph_add_edge(aprn_graph_t* g,
                         uint32_t source,
                         uint32_t target,
                         float weight,
                         float length) {
    aprn_graph_add_edge_full(g, source, target, weight, length, 1.0f, 0);
}

void aprn_graph_add_edge_full(aprn_graph_t* g,
                             uint32_t source,
                             uint32_t target,
                             float weight,
                             float length,
                             float conductivity,
                             uint8_t type) {
    clear_error();
    if (!g || !g->graph) return;
    // Both ends must be nodes: an edge past them aborted the process.
    const uint32_t n = g->graph->num_nodes();
    if (source >= n || target >= n || type > 4) {
        set_error("edge " + std::to_string(source) + " -> " + std::to_string(target) + " of type " +
                  std::to_string(type) + " is outside a graph of " + std::to_string(n) + " nodes and types 0 to 4");
        return;
    }
    try {
        g->graph->add_edge(source, target, weight, length,
                           static_cast<apeiron::core::EdgeType>(type),
                           conductivity);
    } catch (const std::exception& e) {
        set_error(e.what());
    }
}

uint32_t aprn_graph_degree(const aprn_graph_t* g, uint32_t node) {
    if (!g || !g->graph) return 0;  // Graph::degree answers 0 past the nodes
    return g->graph->degree(node);
}

uint32_t aprn_graph_num_nodes(const aprn_graph_t* g) {
    if (!g || !g->graph) return 0;
    return g->graph->num_nodes();
}

size_t aprn_graph_num_edges(const aprn_graph_t* g) {
    if (!g || !g->graph) return 0;
    return g->graph->num_edges();
}

void aprn_graph_destroy(aprn_graph_t* g) {
    delete g;
}

// ============================================================================
// Ingestion Pipeline
// ============================================================================

aprn_pipeline_t* aprn_pipeline_create_stub(aprn_arena_t* arena,
                                           uint32_t embed_dim,
                                           uint32_t chunk_size,
                                           uint32_t graph_k) {
    clear_error();
    if (!arena || !arena->arena) {
        set_error("NULL arena handle");
        return nullptr;
    }
    if (const auto why = dim_problem(*arena->arena, embed_dim); !why.empty()) {
        set_error(why);  // dim 0 and 2^32 - 1 built pipelines
        return nullptr;
    }
    try {
        auto embedder = std::make_unique<apeiron::systems::StubEmbeddingProvider>(embed_dim);
        apeiron::systems::IngestConfig cfg;
        cfg.chunk.chunk_size = chunk_size;
        cfg.graph_k = graph_k;

        auto handle = std::make_unique<aprn_pipeline_t>();
        handle->arena_ref = arena;
        handle->pipeline = std::make_unique<apeiron::systems::IngestPipeline>(
            *arena->arena, std::move(embedder), cfg);
        return handle.release();
    } catch (const std::exception& e) {
        set_error(e.what());
        return nullptr;
    }
}

aprn_pipeline_t* aprn_pipeline_create_external(aprn_arena_t* arena,
                                               const char* command,
                                               uint32_t embed_dim,
                                               uint32_t chunk_size,
                                               uint32_t graph_k) {
    clear_error();
    if (!arena || !arena->arena || !command) {
        set_error("NULL arena or command");
        return nullptr;
    }
    if (const auto why = dim_problem(*arena->arena, embed_dim); !why.empty()) {
        set_error(why);
        return nullptr;
    }
    try {
        auto embedder = std::make_unique<apeiron::systems::ExternalEmbeddingProvider>(
            command, embed_dim);
        apeiron::systems::IngestConfig cfg;
        cfg.chunk.chunk_size = chunk_size;
        cfg.graph_k = graph_k;

        auto handle = std::make_unique<aprn_pipeline_t>();
        handle->arena_ref = arena;
        handle->pipeline = std::make_unique<apeiron::systems::IngestPipeline>(
            *arena->arena, std::move(embedder), cfg);
        return handle.release();
    } catch (const std::exception& e) {
        set_error(e.what());
        return nullptr;
    }
}

aprn_pipeline_t* aprn_pipeline_create_file(aprn_arena_t* arena,
                                           const char* embeddings_path,
                                           uint32_t embed_dim,
                                           uint32_t chunk_size,
                                           uint32_t graph_k) {
    clear_error();
    if (!arena || !arena->arena || !embeddings_path) {
        set_error("NULL arena or embeddings path");
        return nullptr;
    }
    try {
        auto embedder = std::make_unique<apeiron::systems::FileEmbeddingProvider>(
            std::filesystem::path(embeddings_path));
        if (embed_dim != 0 && embed_dim != embedder->dim()) {
            set_error("embed_dim mismatch: requested " + std::to_string(embed_dim) +
                      ", embeddings file declares " + std::to_string(embedder->dim()));
            return nullptr;
        }
        if (const auto why = dim_problem(*arena->arena, embedder->dim()); !why.empty()) {
            set_error("embeddings file: " + why);
            return nullptr;
        }
        apeiron::systems::IngestConfig cfg;
        cfg.chunk.chunk_size = chunk_size;
        cfg.graph_k = graph_k;

        auto handle = std::make_unique<aprn_pipeline_t>();
        handle->arena_ref = arena;
        handle->pipeline = std::make_unique<apeiron::systems::IngestPipeline>(
            *arena->arena, std::move(embedder), cfg);
        return handle.release();
    } catch (const std::exception& e) {
        set_error(e.what());
        return nullptr;
    }
}

int aprn_pipeline_ingest_file(aprn_pipeline_t* pipeline,
                              const char* path,
                              uint32_t* out_chunks,
                              uint32_t* out_nodes) {
    clear_error();
    if (!pipeline || !pipeline->pipeline || !path) {
        set_error("NULL pipeline or path");
        return 1;
    }
    try {
        auto result = pipeline->pipeline->ingest_file(path);
        if (!result) {
            set_error(result.error());
            return 1;
        }
        if (out_chunks) *out_chunks = result->chunks_created;
        if (out_nodes)  *out_nodes = result->hnsw_nodes;
        return 0;
    } catch (const std::exception& e) {
        set_error(e.what());  // e.g. a directory, which aborted the process
        return 1;
    }
}

void aprn_pipeline_destroy(aprn_pipeline_t* pipeline) {
    delete pipeline;
}

// ============================================================================
// CQL Query Execution
// ============================================================================

char* aprn_cql_execute(const char* query,
                       aprn_graph_t* graph,
                       aprn_hnsw_t* hnsw) {
    return aprn_cql_execute_effects(query, graph, hnsw, APRN_EFFECTS_ALL);
}

char* aprn_cql_execute_effects(const char* query,
                               aprn_graph_t* graph,
                               aprn_hnsw_t* hnsw,
                               uint32_t permitted_effects) {
    clear_error();
    if (permitted_effects & ~static_cast<uint32_t>(APRN_EFFECTS_ALL)) {
        set_error("unknown effect bits in permitted_effects");
        return nullptr;
    }
    if (!query) {
        set_error("NULL query");
        return nullptr;
    }
    try {
        apeiron::query::ExecutorContext ctx;
        if (graph && graph->graph) {
            ctx.graph = graph->graph.get();
        } else {
            // Create a trivial graph for HELP/STATS
            static apeiron::core::Graph empty_graph(0);
            ctx.graph = &empty_graph;
        }

        if (hnsw && hnsw->index && hnsw->arena) {
            auto* arena_raw = hnsw->arena;
            const auto& sb = arena_raw->superblock();

            // Resolve the embedding dimension: superblock (persisted by
            // ingestion) wins, then the handle's declared dim, then the
            // HNSW header (covers attach-to-existing-index).
            uint32_t vec_dim = sb.embedding_dim;
            if (vec_dim == 0) vec_dim = hnsw->dim;
            if (vec_dim == 0) vec_dim = hnsw->index->dim();
            const size_t vec_bytes = static_cast<size_t>(vec_dim) * sizeof(float);
            ctx.embed_dim = vec_dim;
            ctx.hnsw_index = hnsw->index;

            // Base-corrected vector reader (entity-indexed: entity e's
            // vector lives at vector_base + e * vec_bytes).
            auto read_vec = [arena_raw, vec_bytes](apeiron::EntityId eid) -> const float* {
                if (vec_bytes == 0) return nullptr;
                uint64_t base = vector_block_base(*arena_raw);
                auto data = arena_raw->blob_read(
                    base + static_cast<uint64_t>(eid) * vec_bytes,
                    static_cast<uint32_t>(vec_bytes));
                if (data.empty()) return nullptr;
                return reinterpret_cast<const float*>(data.data());
            };

            // Graph node ids are positions in the ordered list of live
            // entities (ids are not contiguous after entity recycling), and
            // HNSW search results carry real entity ids: translate through
            // this list in both directions.
            std::vector<apeiron::EntityId> live_entities;
            arena_raw->entities().for_each_alive(
                [&live_entities](apeiron::EntityId eid) {
                    live_entities.push_back(eid);
                });
            std::unordered_map<apeiron::EntityId, uint32_t> node_of_entity;
            node_of_entity.reserve(live_entities.size() * 2);
            for (uint32_t i = 0; i < live_entities.size(); ++i) {
                node_of_entity[live_entities[i]] = i;
            }
            const uint32_t graph_n = ctx.graph->num_nodes();

            // Executor-facing accessors take graph node ids; translate to
            // entity ids for the entity-keyed stores.
            ctx.get_vector =
                [live_entities, read_vec](uint32_t node_id) -> const float* {
                if (node_id >= live_entities.size()) return nullptr;
                return read_vec(live_entities[node_id]);
            };
            ctx.entity_to_node =
                [node_of_entity](apeiron::EntityId eid) -> uint32_t {
                auto it = node_of_entity.find(eid);
                return it == node_of_entity.end()
                           ? apeiron::core::kInvalidNode
                           : it->second;
            };

            auto* hnsw_raw = hnsw->index;
            ctx.nn_search =
                [hnsw_raw, read_vec, live_entities, node_of_entity, graph_n](
                    uint32_t node_id, uint32_t k)
                    -> std::vector<std::pair<uint32_t, float>> {
                if (node_id >= live_entities.size()) return {};
                const float* query_vec = read_vec(live_entities[node_id]);
                if (!query_vec) return {};
                auto hits = hnsw_raw->search(query_vec, k);
                std::vector<std::pair<uint32_t, float>> out;
                out.reserve(hits.size());
                for (const auto& hit : hits) {
                    auto it = node_of_entity.find(hit.entity_id);
                    if (it == node_of_entity.end()) continue;  // not a live entity
                    if (it->second >= graph_n) continue;       // outside caller's graph
                    out.emplace_back(it->second, hit.distance);
                }
                return out;
            };

            // Text lookup via the persisted offset table written by the
            // ingestion pipeline. Entry offsets are relative to the text
            // region; the region base is derived from the table itself
            // (ingest writes [vector block][text chunks][offset table] back
            // to back, so the last entry's end pins the region start) —
            // that stays correct when a later `index` run moved the vector
            // block. The vector-block formula is the fallback.
            if (sb.text_offset_count > 0 && sb.text_offset_table > 0) {
                auto table = arena_raw->blob_read(
                    sb.text_offset_table,
                    static_cast<uint32_t>(sb.text_offset_count *
                                          sizeof(apeiron::TextOffsetEntry)));
                auto entries = apeiron::copy_text_offsets(table, sb.text_offset_count);
                if (!entries.empty()) {
                    const auto entry_count = static_cast<uint32_t>(entries.size());
                    const auto& last = entries.back();
                    const uint64_t text_end = last.offset + last.length;
                    uint64_t text_base;
                    if (text_end <= sb.text_offset_table) {
                        text_base = sb.text_offset_table - text_end;
                    } else {
                        text_base = sb.vector_base_offset +
                            static_cast<uint64_t>(entry_count) * vec_bytes;
                    }

                    // Table entry i ↔ HNSW node i (ingest insertion order);
                    // translate graph node ids (live-list positions) through
                    // the live list + HNSW metadata.
                    std::vector<uint32_t> entry_for_node(
                        std::max(live_entities.size(),
                                 static_cast<std::size_t>(graph_n)),
                        apeiron::core::kInvalidNode);
                    uint32_t limit =
                        std::min(hnsw->index->node_count(), entry_count);
                    for (uint32_t i = 0; i < limit; ++i) {
                        auto it = node_of_entity.find(
                            hnsw->index->node_entity(i));
                        if (it == node_of_entity.end()) continue;
                        if (it->second >= entry_for_node.size()) continue;
                        entry_for_node[it->second] = i;
                    }

                    ctx.get_text =
                        [arena_raw, entries = std::move(entries), entry_count, text_base,
                         entry_for_node](uint32_t node_id) -> std::string {
                        if (node_id >= entry_for_node.size()) return {};
                        auto entry = entry_for_node[node_id];
                        if (entry == apeiron::core::kInvalidNode ||
                            entry >= entry_count) return {};
                        auto sv = arena_raw->blob_read_string(
                            text_base + entries[entry].offset,
                            entries[entry].length);
                        return std::string(sv);
                    };
                }
            }

            // NB: ctx.embed_text is deliberately left unset — the C ABI has
            // no embedding callback yet, so SEARCH fails gracefully with
            // "No embedding provider available" (see Executor::exec_search).
        }

        // Checked before dispatch: a statement whose effects fall outside
        // the mask is refused with an "Error: " reply and changes nothing.
        ctx.permitted_effects =
            static_cast<apeiron::query::EffectMask>(permitted_effects);
        apeiron::query::Executor executor(ctx);
        auto result = executor.run(query);
        auto formatted = result.format();

        // Allocate a C-compatible string (caller frees with aprn_free_string)
        char* out = static_cast<char*>(std::malloc(formatted.size() + 1));
        if (out) {
            std::memcpy(out, formatted.c_str(), formatted.size() + 1);
        }
        return out;
    } catch (const std::exception& e) {
        set_error(e.what());
        return nullptr;
    }
}

aprn_session_t* aprn_session_open(const char* path, int read_only, uint32_t graph_k) {
    return aprn_session_open_ex(path, read_only, graph_k, nullptr, nullptr);
}

aprn_session_t* aprn_session_open_ex(const char* path, int read_only, uint32_t graph_k,
                                     const char* embed_cmd, const char* embed_model) {
    clear_error();
    if (!path) {
        set_error("NULL path");
        return nullptr;
    }
    try {
        apeiron::ArenaSession::Options opts;
        opts.read_only = read_only != 0;
        if (graph_k != 0) opts.graph_k = graph_k;
        if (embed_cmd != nullptr) opts.embed_cmd = embed_cmd;
        if (embed_model != nullptr) opts.embed_model = embed_model;
        auto opened = apeiron::ArenaSession::open(path, opts);
        if (!opened) {
            set_error(std::string("cannot open a session on ") + path +
                      " (missing file, empty arena or no index)");
            return nullptr;
        }
        auto* handle = new aprn_session_t;
        handle->session = std::make_shared<apeiron::ArenaSession>(std::move(*opened));
        return handle;
    } catch (const std::exception& e) {
        set_error(e.what());
        return nullptr;
    }
}

void aprn_session_close(aprn_session_t* session) {
    delete session;
}

char* aprn_session_cql(aprn_session_t* session, const char* query,
                       uint32_t permitted_effects, int json) {
    clear_error();
    if (!session || !session->session) {
        set_error("NULL session");
        return nullptr;
    }
    if (!query) {
        set_error("NULL query");
        return nullptr;
    }
    if (permitted_effects & ~static_cast<uint32_t>(APRN_EFFECTS_ALL)) {
        set_error("unknown effect bits in permitted_effects");
        return nullptr;
    }
    try {
        apeiron::query::ExecutorContext ctx = session->session->executor_context();
        ctx.permitted_effects = static_cast<apeiron::query::EffectMask>(permitted_effects);
        apeiron::query::Executor executor(ctx);
        const auto result = executor.run(query);
        return dup_c_string(json != 0 ? result.format_json() : result.format());
    } catch (const std::exception& e) {
        set_error(e.what());
        return nullptr;
    }
}

const char* aprn_status_name(int status) {
    switch (status) {
        case APRN_OK:                    return "ok";
        case APRN_DEGRADED:              return "degraded";
        case APRN_PARTIAL:               return "partial";
        case APRN_E_INVALID_INPUT:       return "invalid_input";
        case APRN_E_UNAVAILABLE:         return "unavailable";
        case APRN_E_IO:                  return "io";
        case APRN_E_LIMIT:               return "limit";
        case APRN_E_CANCELED:            return "canceled";
        case APRN_E_STALE:               return "stale";
        case APRN_E_NUMERICAL:           return "numerical";
        case APRN_E_INTERNAL:            return "internal";
        case APRN_E_UNSUPPORTED_VERSION: return "unsupported_version";
        default:                         return "unknown";
    }
}

int aprn_session_cql_status(aprn_session_t* session, const char* query, size_t query_len,
                            uint32_t permitted_effects, int json, char** out) {
    clear_error();
    if (out != nullptr) *out = nullptr;  // initialized before any work
    if (out == nullptr) {
        set_error("NULL out");
        return APRN_E_INVALID_INPUT;
    }
    if (query == nullptr && query_len != 0) {
        set_error("NULL query with a nonzero length");
        return APRN_E_INVALID_INPUT;
    }
    const std::string_view text(query == nullptr ? "" : query, query_len);
    if (text.find('\0') != std::string_view::npos) {
        set_error("embedded NUL in query");
        return APRN_E_INVALID_INPUT;
    }
    if (permitted_effects & ~static_cast<uint32_t>(APRN_EFFECTS_ALL)) {
        set_error("unknown effect bits in permitted_effects");
        return APRN_E_INVALID_INPUT;
    }
    if (!session || !session->session) {
        set_error("NULL session");
        return APRN_E_INVALID_INPUT;
    }
    try {
        apeiron::query::ExecutorContext ctx = session->session->executor_context();
        ctx.permitted_effects = static_cast<apeiron::query::EffectMask>(permitted_effects);
        apeiron::query::Executor executor(ctx);
        const auto result = executor.run(text);
        *out = dup_c_string(json != 0 ? result.format_json() : result.format());
        if (*out == nullptr) {
            set_error("out of memory");
            return APRN_E_INTERNAL;
        }
        return static_cast<int>(result.status);
    } catch (const std::exception& e) {
        set_error(e.what());
        return APRN_E_INTERNAL;
    }
}

char* aprn_session_introspect(aprn_session_t* session) {
    clear_error();
    if (!session || !session->session) {
        set_error("NULL session");
        return nullptr;
    }
    try {
        return dup_c_string(session->session->introspect_json("c"));
    } catch (const std::exception& e) {
        set_error(e.what());
        return nullptr;
    }
}

uint32_t aprn_abi_version(void) {
    return (static_cast<uint32_t>(APRN_ABI_MAJOR) << 16) | static_cast<uint32_t>(APRN_ABI_MINOR);
}

int aprn_cql2_open(aprn_session_t* session, uint32_t abi_major, const char* output_dir,
                   const char* operation_prefix, aprn_cql2_t** out) {
    clear_error();
    if (out != nullptr) *out = nullptr;
    if (out == nullptr) {
        set_error("NULL out");
        return APRN_E_INVALID_INPUT;
    }
    if (abi_major != APRN_ABI_MAJOR) {
        set_error("ABI major " + std::to_string(abi_major) + " requested; this library is " +
                  std::to_string(APRN_ABI_MAJOR) + "." + std::to_string(APRN_ABI_MINOR));
        return APRN_E_UNSUPPORTED_VERSION;
    }
    if (!session || !session->session) {
        set_error("NULL session");
        return APRN_E_INVALID_INPUT;
    }
    try {
        apeiron::query::cql2::SessionOptions so;
        if (output_dir != nullptr && *output_dir != '\0') so.save_root = std::filesystem::path(output_dir);
        if (operation_prefix != nullptr) so.operation_prefix = operation_prefix;
        auto handle = std::make_unique<aprn_cql2_t>();
        handle->arena = session->session;
        handle->cql = std::make_unique<apeiron::query::cql2::Session>(*handle->arena, std::move(so));
        *out = handle.release();
        return APRN_OK;
    } catch (const std::exception& e) {
        set_error(e.what());
        return APRN_E_INTERNAL;
    }
}

void aprn_cql2_close(aprn_cql2_t* cql2) {
    delete cql2;
}

int aprn_cql2_run(aprn_cql2_t* cql2, const char* text, size_t text_len, int script, char** out) {
    clear_error();
    if (out != nullptr) *out = nullptr;
    if (out == nullptr) {
        set_error("NULL out");
        return APRN_E_INVALID_INPUT;
    }
    if (!cql2 || !cql2->cql) {
        set_error("NULL cql2 session");
        return APRN_E_INVALID_INPUT;
    }
    if (text == nullptr && text_len != 0) {
        set_error("NULL text with a nonzero length");
        return APRN_E_INVALID_INPUT;
    }
    const std::string_view body(text == nullptr ? "" : text, text_len);
    if (body.find('\0') != std::string_view::npos) {
        set_error("embedded NUL in text");
        return APRN_E_INVALID_INPUT;
    }
    try {
        std::lock_guard run_lock(cql2->run_mutex);
        std::stop_token token;
        {
            std::lock_guard lock(cql2->stop_mutex);
            cql2->stop.emplace();
            token = cql2->stop->get_token();
        }
        auto report = cql2->cql->run(body, script != 0, token);
        {
            std::lock_guard lock(cql2->stop_mutex);
            cql2->stop.reset();
        }
        std::string lines;
        int code = 0;
        bool partial = false, degraded = false;
        for (const auto& o : report.outcomes) {
            lines += o.json;
            lines += '\n';
            if (o.status == "ERROR" && code == 0) code = o.exit_code;
            if (o.status == "PARTIAL") partial = true;
            if (o.status == "DEGRADED") degraded = true;
        }
        if (code == 0 && partial) code = 5;
        if (code == 0 && degraded) code = 8;
        *out = dup_c_string(lines);
        if (*out == nullptr) {
            set_error("out of memory");
            return APRN_E_INTERNAL;
        }
        return code;
    } catch (const std::exception& e) {
        std::lock_guard lock(cql2->stop_mutex);
        cql2->stop.reset();
        set_error(e.what());
        return APRN_E_INTERNAL;
    }
}

int aprn_cql2_bind_map(aprn_cql2_t* cql2, const char* name, const uint32_t* source, size_t count,
                       const uint32_t* target, const float* weights) {
    clear_error();
    if (!cql2 || !cql2->cql || !name || !*name || !source || count == 0) {
        set_error("NULL cql2 session, name or source, an empty name, or no coordinates");
        return APRN_E_INVALID_INPUT;
    }
    try {
        apeiron::systems::RestrictionSpec spec;
        spec.kind = apeiron::systems::RestrictionSpec::Kind::Coordinates;
        spec.source_indices.assign(source, source + count);
        if (target) spec.target_indices.assign(target, target + count);
        if (weights) spec.weights.assign(weights, weights + count);
        std::lock_guard run_lock(cql2->run_mutex);
        cql2->cql->bind_restriction_map(name, std::move(spec));
        return APRN_OK;
    } catch (const std::exception& e) {
        set_error(e.what());
        return APRN_E_INTERNAL;
    }
}

int aprn_cql2_set_limit(aprn_cql2_t* cql2, const char* name, uint64_t value) {
    clear_error();
    if (!cql2 || !cql2->cql || !name) {
        set_error("NULL cql2 session or name");
        return APRN_E_INVALID_INPUT;
    }
    try {
        std::lock_guard run_lock(cql2->run_mutex);
        const std::string_view n(name);
        if (n == "deadline_ms") {
            cql2->cql->set_deadline_ms(value);
            return APRN_OK;
        }
        auto l = cql2->cql->limits();
        if (const auto why = apeiron::query::cql2::apply_named_limit(l, n, value)) {
            set_error(*why);
            return APRN_E_INVALID_INPUT;
        }
        cql2->cql->set_limits(l);
        return APRN_OK;
    } catch (const std::exception& e) {
        set_error(e.what());
        return APRN_E_INTERNAL;
    }
}

void aprn_cql2_cancel(aprn_cql2_t* cql2) {
    if (!cql2) return;
    std::lock_guard lock(cql2->stop_mutex);
    if (cql2->stop) cql2->stop->request_stop();
}

char* aprn_cql2_result(aprn_cql2_t* cql2, const char* name) {
    clear_error();
    if (!cql2 || !cql2->cql || !name) {
        set_error("NULL cql2 session or name");
        return nullptr;
    }
    try {
        std::lock_guard run_lock(cql2->run_mutex);
        const std::string j = cql2->cql->result_json(name);
        if (j.empty()) {
            set_error(std::string("no named result ") + name);
            return nullptr;
        }
        return dup_c_string(j);
    } catch (const std::exception& e) {
        set_error(e.what());
        return nullptr;
    }
}

char* aprn_cql2_environment(aprn_cql2_t* cql2) {
    clear_error();
    if (!cql2 || !cql2->cql) {
        set_error("NULL cql2 session");
        return nullptr;
    }
    try {
        std::lock_guard run_lock(cql2->run_mutex);
        const auto env = cql2->cql->environment();
        apeiron::util::JsonWriter w;
        w.begin_object();
        w.key("active");
        w.value(env.active);
        w.key("branches");
        w.begin_array();
        for (const auto& b : env.branches) w.value(b);
        w.end_array();
        w.key("results");
        w.begin_object();
        for (const auto& [n, k] : env.results) {
            w.key(n);
            w.value(k);
        }
        w.end_object();
        w.end_object();
        return dup_c_string(w.str());
    } catch (const std::exception& e) {
        set_error(e.what());
        return nullptr;
    }
}

void aprn_free_string(char* str) {
    std::free(str);
}

} // extern "C"
