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

#include <cstring>
#include <memory>
#include <string>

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
};

struct aprn_graph_t {
    std::unique_ptr<apeiron::core::Graph> graph;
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
    try {
        apeiron::core::ArenaOptions opts{
            .path = path,
            .size_mb = size_mb,
            .entity_capacity = entity_cap,
            .create_if_missing = (create != 0),
            .read_only = (read_only != 0),
        };
        auto handle = std::make_unique<aprn_arena_t>();
        handle->arena = std::make_unique<apeiron::core::HyperArena>(opts);
        return handle.release();
    } catch (const std::exception& e) {
        set_error(e.what());
        return nullptr;
    }
}

void aprn_arena_flush(aprn_arena_t* arena) {
    if (arena && arena->arena) {
        arena->arena->flush();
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
    if (!arena || !arena->arena || !out || dim == 0) return 0;
    size_t vec_bytes = static_cast<size_t>(dim) * sizeof(float);
    auto data = arena->arena->blob_read(entity_id * vec_bytes,
                                        static_cast<uint32_t>(vec_bytes));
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
    try {
        auto handle = std::make_unique<aprn_hnsw_t>();
        handle->dim = dim;

        size_t vec_bytes = static_cast<size_t>(dim) * sizeof(float);
        auto* arena_raw = arena->arena.get();
        handle->get_vec = [arena_raw, vec_bytes](apeiron::EntityId eid) -> const float* {
            auto data = arena_raw->blob_read(
                static_cast<uint64_t>(eid) * vec_bytes,
                static_cast<uint32_t>(vec_bytes));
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
    auto result = idx->index->insert(static_cast<apeiron::EntityId>(entity_id));
    return result.value_or(UINT32_MAX);
}

uint32_t aprn_hnsw_search(const aprn_hnsw_t* idx,
                          const float* query,
                          size_t k,
                          aprn_search_result_t* results) {
    clear_error();
    if (!idx || !idx->index || !query || !results) return 0;
    auto hits = idx->index->search(query, k);
    auto n = static_cast<uint32_t>(hits.size());
    for (uint32_t i = 0; i < n; ++i) {
        results[i].entity_id = hits[i].entity_id;
        results[i].distance = hits[i].distance;
    }
    return n;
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
    auto handle = std::make_unique<aprn_graph_t>();
    handle->graph = std::make_unique<apeiron::core::Graph>(num_nodes);
    return handle.release();
}

void aprn_graph_add_edge(aprn_graph_t* g,
                         uint32_t source,
                         uint32_t target,
                         float weight,
                         float length) {
    if (g && g->graph) {
        g->graph->add_edge(source, target, weight, length);
    }
}

uint32_t aprn_graph_degree(const aprn_graph_t* g, uint32_t node) {
    if (!g || !g->graph) return 0;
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

int aprn_pipeline_ingest_file(aprn_pipeline_t* pipeline,
                              const char* path,
                              uint32_t* out_chunks,
                              uint32_t* out_nodes) {
    clear_error();
    if (!pipeline || !pipeline->pipeline || !path) {
        set_error("NULL pipeline or path");
        return 1;
    }
    auto result = pipeline->pipeline->ingest_file(path);
    if (!result) {
        set_error(result.error());
        return 1;
    }
    if (out_chunks) *out_chunks = result->chunks_created;
    if (out_nodes)  *out_nodes = result->hnsw_nodes;
    return 0;
}

void aprn_pipeline_destroy(aprn_pipeline_t* pipeline) {
    delete pipeline;
}

// ============================================================================
// CQL Query Execution
// ============================================================================

char* aprn_cql_execute(const char* query,
                       aprn_graph_t* graph,
                       aprn_hnsw_t* /* hnsw */) {
    clear_error();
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

void aprn_free_string(char* str) {
    std::free(str);
}

} // extern "C"
