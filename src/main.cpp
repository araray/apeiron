// src/main.cpp
// ============================================================================
// Apeiron — CLI Entry Point (aprn)
// ============================================================================
//
// Phase 1b: arena management commands (init, info).
// Will evolve into the full TUI application in Phase 3.
//
// ============================================================================

#include "apeiron/Apeiron.hpp"

#include <confy/Config.hpp>

#include <chrono>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <memory>
#include <optional>
#include <span>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

namespace {

/// Locate the config file. Search order:
///   1. Explicit --config CLI path
///   2. ./apeiron.toml (current directory)
///   3. ./config/apeiron.toml (project tree)
///   4. Empty string (no file — defaults + env only)
std::string find_config_path(const std::string& explicit_path = {}) {
  if (!explicit_path.empty()) return explicit_path;
  if (std::filesystem::exists("apeiron.toml")) return "apeiron.toml";
  if (std::filesystem::exists("config/apeiron.toml")) return "config/apeiron.toml";
  return {};
}

/// Load configuration from TOML file + environment variables + defaults.
/// Environment variables use the APRN_ prefix (e.g. APRN_ARENA_SIZE_MB).
confy::Config load_config(const std::string& config_path = {}) {
  confy::LoadOptions cfg_opts;

  // Defaults mirror every section of config/apeiron.toml
  cfg_opts.defaults = {
      {"arena", {{"size_mb", 256}, {"entity_capacity", 1048576}}},
      {"embedding", {{"dimension", 128}}},
      {"hnsw", {{"M", 16}, {"ef_construction", 200}, {"ef_search", 50}, {"max_layers", 6}}},
      {"physarum", {{"iterations", 100}, {"decay_rate", 0.5}, {"adaptation_step", 0.1}}},
      {"automata", {{"ch_threshold", 0.3}, {"scan_interval_ms", 1000}, {"auto_insert", true}}},
      {"community", {{"algorithm", "louvain"}, {"max_iterations", 20}, {"convergence_theta", 1e-7}, {"seed", 0}}},
      {"tui", {{"braille_enabled", true}, {"color_mode", "truecolor"}, {"refresh_rate_ms", 16},
               {"command_history_lines", 4}}},
      {"query", {{"snippet_max_len", 120}, {"homology_sample_cap", 500}, {"graph_rerank_weight", 0.15}}},
      {"ingest", {{"chunk_size", 512}, {"chunk_overlap", 64}, {"min_chunk_len", 32},
                  {"embedding_provider", "stub"}, {"embedding_file", ""},
                  {"embedding_dim", 128}, {"graph_k", 10}}},
      {"dbscan", {{"auto_epsilon_k", 5}, {"auto_epsilon_percentile", 0.9}}},
  };

  // Wire the TOML file if it exists
  auto resolved = find_config_path(config_path);
  if (!resolved.empty() && std::filesystem::exists(resolved)) {
    cfg_opts.file_path = resolved;
  }

  // Environment variable prefix: APRN_ARENA_SIZE_MB → arena.size_mb
  cfg_opts.prefix = "APRN";
  cfg_opts.load_dotenv_file = false;

  return confy::Config::load(cfg_opts);
}

void print_version() {
  std::cout << "aprn (Apeiron) v" << APEIRON_VERSION_MAJOR << "."
            << APEIRON_VERSION_MINOR << "." << APEIRON_VERSION_PATCH << "\n";
}

void print_usage() {
  print_version();
  std::cout
      << "\nUsage:\n"
      << "  aprn init   <path>                    Create a new arena file\n"
      << "  aprn info   <path>                    Show arena metadata (+ HNSW stats)\n"
      << "  aprn ingest <file> [-o arena.aprn]    Ingest documents into arena\n"
      << "  aprn index  <path> <vectors.bin>      Index vectors from binary "
         "file\n"
      << "  aprn query  <path> <vector.bin> [-k N] Search for nearest "
         "neighbors\n"
      << "  aprn tui    [-f arena.aprn] [flags]   Launch interactive TUI "
         "dashboard\n"
      << "  aprn cql    [-f arena.aprn] <query>   Run a CQL query "
         "(one-shot)\n"
      << "  aprn render [<path>] [-w W] [-h H]    Render graph to Braille "
         "(stdout);\n"
      << "                                        with <path>, renders the "
         "arena graph\n"
      << "  aprn --version                        Show version\n"
      << "  aprn --help                           Show this help\n"
      << "\nGlobal options:\n"
      << "  --config <path>   Path to TOML config file (default: auto-detect)\n"
      << "\nQuery-path options (cql / tui):\n"
      << "  --embed-cmd <cmd> Shell command that embeds text (text on stdin, "
         "floats\n"
      << "                    on stdout) — enables semantic SEARCH instead of "
         "the stub\n"
      << "                    embedder. Mirrors ingest's --embed-cmd.\n"
      << "  --automata        (tui only) Run background Cannistraci-Hebb link "
         "prediction\n"
      << "                    scans on the loaded arena graph.\n"
      << "\nNotes:\n"
      << "  The vector block written by `index` is canonical: indexing an "
         "already-\n"
      << "  ingested arena supersedes the ingest-time vectors (superblock "
         "vector_base_offset,\n"
      << "  last writer wins).\n"
      << "\nIngest file formats: .txt, .csv, .jsonl/.ndjson, .md, .html, .json\n"
      << "Embedding providers: stub (random), file (pre-computed), "
         "external (subprocess)\n"
      << "Vector file format (binary, little-endian):\n"
      << "  uint32_t count          Number of vectors\n"
      << "  uint32_t dim            Embedding dimension\n"
      << "  float[count * dim]      Vector data (row-major)\n";
}

int cmd_init(const std::string &path_str, const std::string &config_path = {}) {
  std::filesystem::path path(path_str);

  // Load configuration from file + env + defaults
  auto cfg = load_config(config_path);

  auto size_mb = cfg.get<int>("arena.size_mb", 256);
  auto capacity = cfg.get<int>("arena.entity_capacity", 1048576);

  std::cout << "Creating arena: " << path << "\n"
            << "  Size:     " << size_mb << " MiB\n"
            << "  Capacity: " << capacity << " entities\n";

  try {
    apeiron::core::ArenaOptions arena_opts{
        .path = path,
        .size_mb = static_cast<std::size_t>(size_mb),
        .entity_capacity = static_cast<uint64_t>(capacity),
    };
    apeiron::core::HyperArena arena(arena_opts);
    // Register the persisted TopologyComponent column up front so query
    // sessions (opened read-only) can read cluster/community/persistence
    // values without needing write access to self-register.
    if (!apeiron::systems::ensure_topology_component(arena)) {
      std::cerr << "Warning: TopologyComponent registration failed.\n";
    }
    arena.flush();

    std::cout << "Arena created successfully.\n";
    return 0;
  } catch (const std::exception &e) {
    std::cerr << "Error: " << e.what() << "\n";
    return 1;
  }
}

int cmd_info(const std::string &path_str) {
  std::filesystem::path path(path_str);

  if (!std::filesystem::exists(path)) {
    std::cerr << "Error: file not found: " << path << "\n";
    return 1;
  }

  try {
    apeiron::core::ArenaOptions opts{
        .path = path,
        .size_mb = 0, // Will use existing file size
        .entity_capacity = 0,
        .create_if_missing = false,
        .read_only = true,
    };

    // We need to open with the existing size — read file size first.
    auto file_size = std::filesystem::file_size(path);
    opts.size_mb =
        static_cast<std::size_t>((file_size + 1024 * 1024 - 1) / (1024 * 1024));

    apeiron::core::HyperArena arena(opts);
    const auto &sb = arena.superblock();

    std::cout << "Arena: " << path << "\n"
              << "  Version:        " << sb.version << "\n"
              << "  Entity capacity: " << sb.entity_capacity << "\n"
              << "  Entity count:    " << sb.entity_count << "\n"
              << "  Components:      " << arena.components().registered_count()
              << "\n"
              << "  Graph region:    " << sb.graph_used << " / "
              << sb.graph_size << " bytes\n"
              << "  Blob heap used:  " << sb.blob_heap_used << " / "
              << sb.blob_heap_size << " bytes\n"
              << "  Vector base:     " << sb.vector_base_offset << " bytes\n"
              << "  Embedding dim:   " << sb.embedding_dim << "\n"
              << "  File size:       " << file_size << " bytes ("
              << (file_size / (1024 * 1024)) << " MiB)\n";

    // HNSW statistics: read the persisted header directly. Constructing an
    // HNSWIndex here would be wrong anyway — its constructor writes
    // graph_used, which a read-only mapping forbids.
    bool hnsw_present = false;
    if (arena.graph_capacity() >= sizeof(apeiron::core::HNSWHeader)) {
      const auto *hdr =
          reinterpret_cast<const apeiron::core::HNSWHeader *>(arena.graph_base());
      hnsw_present = (hdr->magic == apeiron::core::kHNSWMagic);
    }
    if (hnsw_present) {
      const auto *hdr =
          reinterpret_cast<const apeiron::core::HNSWHeader *>(arena.graph_base());
      const char *metric_name = "unknown";
      switch (static_cast<apeiron::core::simd::Metric>(hdr->metric)) {
        case apeiron::core::simd::Metric::L2:
          metric_name = "L2";
          break;
        case apeiron::core::simd::Metric::Cosine:
          metric_name = "Cosine";
          break;
        case apeiron::core::simd::Metric::IP:
          metric_name = "IP";
          break;
      }
      std::cout << "  HNSW index:\n"
                << "    nodes:           " << hdr->node_count << " / "
                << hdr->max_nodes << "\n"
                << "    max layer:       " << static_cast<int>(hdr->current_max_layer)
                << " (of " << static_cast<int>(hdr->max_layers) << ")\n"
                << "    M / M0:          " << hdr->M << " / " << hdr->M0 << "\n"
                << "    ef_construction: " << hdr->ef_construction << "\n"
                << "    ef_search:       " << hdr->ef_search << "\n"
                << "    dim:             " << hdr->dim << "\n"
                << "    metric:          " << metric_name << "\n";
    } else {
      std::cout << "  HNSW index:      none\n";
    }

    return 0;
  } catch (const std::exception &e) {
    std::cerr << "Error: " << e.what() << "\n";
    return 1;
  }
}

/// Read a binary vectors file: [uint32 count][uint32 dim][float data...].
/// Returns {count, dim, data}.
struct VectorFile {
  uint32_t count = 0;
  uint32_t dim = 0;
  std::vector<float> data;
};

VectorFile read_vector_file(const std::filesystem::path &path) {
  std::ifstream in(path, std::ios::binary);
  if (!in) {
    throw std::runtime_error("Cannot open vector file: " + path.string());
  }

  VectorFile vf;
  in.read(reinterpret_cast<char *>(&vf.count), sizeof(vf.count));
  in.read(reinterpret_cast<char *>(&vf.dim), sizeof(vf.dim));

  if (!in || vf.count == 0 || vf.dim == 0) {
    throw std::runtime_error("Invalid vector file header");
  }

  std::size_t total_floats = static_cast<std::size_t>(vf.count) * vf.dim;
  vf.data.resize(total_floats);
  in.read(reinterpret_cast<char *>(vf.data.data()),
          static_cast<std::streamsize>(total_floats * sizeof(float)));

  if (!in) {
    throw std::runtime_error("Truncated vector file: expected " +
                             std::to_string(total_floats) + " floats");
  }
  return vf;
}

int cmd_index(int argc, char *argv[]) {
  // Positional args: <arena> <vectors.bin>; --config may appear anywhere.
  std::string arena_path;
  std::string vectors_path;
  std::string config_path;
  std::vector<std::string> positional;
  for (int i = 2; i < argc; ++i) {
    std::string arg = argv[i];
    if (arg == "--config" && i + 1 < argc) {
      config_path = argv[++i];
    } else if (!arg.empty() && arg[0] == '-') {
      std::cerr << "Warning: ignoring unknown option: " << arg << "\n";
    } else {
      positional.push_back(arg);
    }
  }
  if (positional.size() < 2) {
    std::cerr << "Error: usage: aprn index <arena> <vectors.bin> [--config path]\n";
    return 1;
  }
  arena_path = positional[0];
  vectors_path = positional[1];

  if (!std::filesystem::exists(arena_path)) {
    std::cerr << "Error: arena not found: " << arena_path << "\n";
    return 1;
  }

  try {
    // Read vectors
    auto vf = read_vector_file(vectors_path);
    std::cout << "Loaded " << vf.count << " vectors (dim=" << vf.dim << ")\n";

    // Open arena
    auto file_size = std::filesystem::file_size(arena_path);
    apeiron::core::ArenaOptions opts{
        .path = arena_path,
        .size_mb = static_cast<std::size_t>((file_size + 1024 * 1024 - 1) /
                                            (1024 * 1024)),
        .create_if_missing = false,
    };
    apeiron::core::HyperArena arena(opts);

    // Allocate entities first: the i-th appended vector belongs to the i-th
    // entity allocated here, and the arena convention is that entity e's
    // vector lives at vector_base_offset + e * vec_bytes.
    std::vector<apeiron::EntityId> eids;
    eids.reserve(vf.count);
    for (uint32_t i = 0; i < vf.count; ++i) {
      auto eid = arena.entities().allocate();
      if (!eid) {
        std::cerr << "Warning: entity allocation failed at " << i << "\n";
        break;
      }
      eids.push_back(*eid);
    }
    const uint32_t n_alloc = static_cast<uint32_t>(eids.size());

    // Store each vector in the blob heap for persistence, sequentially.
    std::size_t vec_bytes = static_cast<std::size_t>(vf.dim) * sizeof(float);
    uint64_t blob_base_offset = arena.superblock().blob_heap_used;

    for (uint32_t i = 0; i < n_alloc; ++i) {
      const float *src = vf.data.data() + static_cast<std::size_t>(i) * vf.dim;
      auto span =
          std::as_bytes(std::span{src, static_cast<std::size_t>(vf.dim)});
      auto off = arena.blob_append(span);
      if (!off) {
        std::cerr << "Error: blob heap full at vector " << i << "\n";
        return 1;
      }
    }

    // Canonical vector block base. When the allocated ids are contiguous
    // from first_eid (the normal case — no recycled ids), shifting the base
    // back by first_eid * vec_bytes makes the sequential append satisfy the
    // entity-indexed convention for every inserted entity. Last writer
    // wins: indexing an already-ingested arena makes this block canonical
    // (the earlier ingest vectors are superseded).
    uint64_t vector_base = blob_base_offset;
    if (n_alloc > 0) {
      uint64_t first_eid = eids.front();
      bool contiguous = true;
      for (uint32_t i = 1; i < n_alloc; ++i) {
        if (eids[i] != first_eid + i) {
          contiguous = false;
          break;
        }
      }
      uint64_t shift = first_eid * vec_bytes;
      if (contiguous && blob_base_offset >= shift) {
        vector_base = blob_base_offset - shift;
      }
      // Non-contiguous ids (recycled free-list order): a sequential append
      // cannot satisfy the entity-indexed convention — keep the raw block
      // base as a best effort.
    }

    // Vector accessor reads from the canonical vector block
    auto get_vec = [&arena, vector_base,
                    vec_bytes](apeiron::EntityId eid) -> const float * {
      auto data = arena.blob_read(vector_base +
                                      static_cast<uint64_t>(eid) * vec_bytes,
                                  static_cast<uint32_t>(vec_bytes));
      if (data.empty())
        return nullptr;
      return reinterpret_cast<const float *>(data.data());
    };

    // Configure HNSW (using loaded config)
    auto cfg = load_config(config_path);
    apeiron::core::HNSWConfig config{};
    config.dim = vf.dim;
    config.metric = apeiron::core::simd::Metric::Cosine;
    config.M = static_cast<uint16_t>(cfg.get<int>("hnsw.M", 16));
    config.ef_construction = static_cast<uint16_t>(cfg.get<int>("hnsw.ef_construction", 200));
    config.ef_search = static_cast<uint16_t>(cfg.get<int>("hnsw.ef_search", 50));
    config.max_layers = static_cast<uint8_t>(cfg.get<int>("hnsw.max_layers", 6));

    apeiron::core::HNSWIndex idx(arena, config, get_vec);

    std::cout << "HNSW index capacity: " << idx.max_nodes() << " nodes\n"
              << "SIMD backend: " << apeiron::core::simd::simd_backend()
              << "\n";

    auto t0 = std::chrono::steady_clock::now();

    uint32_t inserted = 0;
    for (uint32_t i = 0; i < n_alloc; ++i) {
      auto node = idx.insert(eids[i]);
      if (!node) {
        std::cerr << "Warning: HNSW index full at " << i << "\n";
        break;
      }
      ++inserted;

      if ((i + 1) % 1000 == 0 || i + 1 == n_alloc) {
        std::cout << "\r  Indexed: " << (i + 1) << " / " << n_alloc
                  << std::flush;
      }
    }

    auto t1 = std::chrono::steady_clock::now();
    double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    std::cout << "\n  Inserted " << inserted << " vectors in " << ms << " ms ("
              << (inserted > 0 ? ms / inserted : 0.0) << " ms/vec)\n";

    // Persist the canonical vector-block metadata.
    {
      auto &sb = arena.superblock();
      sb.vector_base_offset = vector_base;
      sb.embedding_dim = vf.dim;
    }

    arena.flush();
    std::cout << "Arena flushed.\n";
    return 0;

  } catch (const std::exception &e) {
    std::cerr << "Error: " << e.what() << "\n";
    return 1;
  }
}

int cmd_query(const std::string &arena_path, const std::string &query_path,
              int k, const std::string &config_path) {
  if (!std::filesystem::exists(arena_path)) {
    std::cerr << "Error: arena not found: " << arena_path << "\n";
    return 1;
  }

  try {
    // Read query vector(s) — same format, but typically count=1
    auto vf = read_vector_file(query_path);

    // Read-only open: the query path never mutates the arena. The HNSW
    // index attach below stays write-free because the graph_used
    // superblock sync is skipped when the persisted value is current.
    auto file_size = std::filesystem::file_size(arena_path);
    apeiron::core::ArenaOptions opts{
        .path = arena_path,
        .size_mb = static_cast<std::size_t>((file_size + 1024 * 1024 - 1) /
                                            (1024 * 1024)),
        .create_if_missing = false,
        .read_only = true,
    };
    apeiron::core::HyperArena arena(opts);

    // Retrieve vectors from the canonical vector block: entity e's vector
    // lives at superblock.vector_base_offset + e * vec_bytes (0 for legacy
    // base-0 arenas).
    std::size_t vec_bytes = static_cast<std::size_t>(vf.dim) * sizeof(float);
    const uint64_t vec_base = arena.superblock().vector_base_offset;
    auto get_vec = [&arena, vec_base,
                    vec_bytes](apeiron::EntityId eid) -> const float * {
      auto data = arena.blob_read(vec_base +
                                      static_cast<uint64_t>(eid) * vec_bytes,
                                  static_cast<uint32_t>(vec_bytes));
      if (data.empty())
        return nullptr;
      return reinterpret_cast<const float *>(data.data());
    };

    apeiron::core::HNSWConfig config{};
    config.dim = vf.dim;
    apeiron::core::HNSWIndex idx(arena, config, get_vec);

    // hnsw.ef_search from config (search-time only — does not persist)
    auto cfg = load_config(config_path);
    const auto ef = static_cast<std::size_t>(cfg.get<int>("hnsw.ef_search", 50));

    std::cout << "Index has " << idx.node_count() << " nodes (dim=" << idx.dim()
              << ")\n"
              << "SIMD backend: " << apeiron::core::simd::simd_backend()
              << "\n";

    for (uint32_t q = 0; q < vf.count; ++q) {
      const float *qvec = vf.data.data() + static_cast<std::size_t>(q) * vf.dim;

      auto t0 = std::chrono::steady_clock::now();
      auto results =
          idx.search(qvec, static_cast<std::size_t>(k), ef);
      auto t1 = std::chrono::steady_clock::now();
      double us = std::chrono::duration<double, std::micro>(t1 - t0).count();

      std::cout << "\nQuery " << q << " (" << us << " µs, k=" << k << "):\n";
      for (std::size_t i = 0; i < results.size(); ++i) {
        std::cout << "  [" << i << "] entity=" << results[i].entity_id
                  << "  dist=" << results[i].distance << "\n";
      }
    }
    return 0;

  } catch (const std::exception &e) {
    std::cerr << "Error: " << e.what() << "\n";
    return 1;
  }
}

/// Build a demo graph for `tui` / `render` when no arena is provided.
/// Creates a small-world-ish graph for demonstration purposes.
apeiron::core::Graph build_demo_graph(uint32_t n = 30) {
  apeiron::core::Graph g(n);
  // Ring backbone
  for (uint32_t i = 0; i < n; i++) {
    g.add_edge(i, (i + 1) % n);
  }
  // Short-range connections (small-world)
  for (uint32_t i = 0; i < n; i++) {
    if (i + 2 < n)
      g.add_edge(i, i + 2, 0.5f);
  }
  // A few long-range connections
  if (n > 10) {
    g.add_edge(0, n / 3, 0.3f, 1.0f, apeiron::core::EdgeType::Hallucinated);
    g.add_edge(n / 3, 2 * n / 3, 0.3f, 1.0f,
               apeiron::core::EdgeType::Hallucinated);
    g.add_edge(0, 2 * n / 3, 0.2f, 1.0f, apeiron::core::EdgeType::Physarum);
  }
  return g;
}

int cmd_ingest(int argc, char *argv[]) {
  if (argc < 3) {
    std::cerr << "Error: usage: aprn ingest <file> [-o arena.aprn] "
                 "[--dim N] [--chunk-size N] [--config path]\n";
    return 1;
  }

  std::string input_path = argv[2];
  std::string config_path;

  // First pass: extract --config if present (needed before loading config)
  for (int i = 3; i < argc; ++i) {
    std::string arg = argv[i];
    if (arg == "--config" && i + 1 < argc) {
      config_path = argv[++i];
    }
  }

  // Load configuration from file + env + defaults
  auto cfg = load_config(config_path);

  // Initialize from config, then allow CLI overrides
  std::string output_path = "output.aprn";
  uint32_t embed_dim = static_cast<uint32_t>(cfg.get<int>("ingest.embedding_dim", 128));
  uint32_t chunk_size = static_cast<uint32_t>(cfg.get<int>("ingest.chunk_size", 512));
  uint32_t chunk_overlap = static_cast<uint32_t>(cfg.get<int>("ingest.chunk_overlap", 64));
  uint32_t min_chunk_len = static_cast<uint32_t>(cfg.get<int>("ingest.min_chunk_len", 32));
  uint32_t graph_k = static_cast<uint32_t>(cfg.get<int>("ingest.graph_k", 10));
  std::string embed_provider = cfg.get<std::string>("ingest.embedding_provider", "stub");
  std::string embed_file = cfg.get<std::string>("ingest.embedding_file", "");
  // Also load the embedding.dimension as the authoritative dimension
  uint32_t embed_dim_global = static_cast<uint32_t>(cfg.get<int>("embedding.dimension", 128));
  if (embed_dim == 128 && embed_dim_global != 128) {
    embed_dim = embed_dim_global;  // Prefer global setting if ingest default wasn't overridden
  }

  // Parse optional CLI flags (override config)
  for (int i = 3; i < argc; ++i) {
    std::string arg = argv[i];
    if ((arg == "-o" || arg == "--output") && i + 1 < argc) {
      output_path = argv[++i];
    } else if (arg == "--dim" && i + 1 < argc) {
      embed_dim = static_cast<uint32_t>(std::atoi(argv[++i]));
    } else if (arg == "--chunk-size" && i + 1 < argc) {
      chunk_size = static_cast<uint32_t>(std::atoi(argv[++i]));
    } else if (arg == "--chunk-overlap" && i + 1 < argc) {
      chunk_overlap = static_cast<uint32_t>(std::atoi(argv[++i]));
    } else if (arg == "--graph-k" && i + 1 < argc) {
      graph_k = static_cast<uint32_t>(std::atoi(argv[++i]));
    } else if (arg == "--embeddings" && i + 1 < argc) {
      embed_provider = "file";
      embed_file = argv[++i];
    } else if (arg == "--embed-cmd" && i + 1 < argc) {
      embed_provider = "external";
      embed_file = argv[++i]; // Reuse embed_file for the command string
    } else if (arg == "--config") {
      ++i; // Already consumed in first pass
    }
  }

  if (!std::filesystem::exists(input_path)) {
    std::cerr << "Error: input file not found: " << input_path << "\n";
    return 1;
  }

  try {
    // Create arena (use config for arena sizing)
    auto arena_size = static_cast<std::size_t>(cfg.get<int>("arena.size_mb", 256));
    auto arena_cap = static_cast<uint64_t>(cfg.get<int>("arena.entity_capacity", 1048576));
    apeiron::core::ArenaOptions arena_opts{
        .path = output_path,
        .size_mb = arena_size,
        .entity_capacity = arena_cap,
    };
    apeiron::core::HyperArena arena(arena_opts);

    // Create embedding provider
    std::unique_ptr<apeiron::systems::EmbeddingProvider> embedder;
    if (embed_provider == "file" && !embed_file.empty()) {
      embedder =
          std::make_unique<apeiron::systems::FileEmbeddingProvider>(embed_file);
      embed_dim = embedder->dim();
    } else if (embed_provider == "external" && !embed_file.empty()) {
      embedder =
          std::make_unique<apeiron::systems::ExternalEmbeddingProvider>(
              embed_file, embed_dim);
    } else {
      embedder =
          std::make_unique<apeiron::systems::StubEmbeddingProvider>(embed_dim);
    }

    std::cout << "Ingesting: " << input_path << "\n"
              << "  Output arena: " << output_path << "\n"
              << "  Embedder:     " << embedder->name()
              << " (dim=" << embedder->dim() << ")\n"
              << "  Chunk size:   " << chunk_size << "\n"
              << "  Graph k:      " << graph_k << "\n";

    // Configure pipeline (propagate loaded config values)
    apeiron::systems::IngestConfig icfg;
    icfg.chunk.chunk_size = chunk_size;
    icfg.chunk.chunk_overlap = chunk_overlap;
    icfg.chunk.min_chunk_len = min_chunk_len;
    icfg.build_graph = true;
    icfg.graph_k = graph_k;
    // Wire HNSW params from config
    icfg.hnsw.M = static_cast<uint16_t>(cfg.get<int>("hnsw.M", 16));
    icfg.hnsw.ef_construction = static_cast<uint16_t>(cfg.get<int>("hnsw.ef_construction", 200));
    icfg.hnsw.ef_search = static_cast<uint16_t>(cfg.get<int>("hnsw.ef_search", 50));
    icfg.hnsw.max_layers = static_cast<uint8_t>(cfg.get<int>("hnsw.max_layers", 6));

    apeiron::systems::IngestPipeline pipeline(arena, std::move(embedder), icfg);
    pipeline.set_progress_callback([](uint32_t current, uint32_t total) {
      std::cout << "\r  Progress: " << current << " / " << total
                << " entities" << std::flush;
    });

    auto result = pipeline.ingest_file(input_path);
    if (!result) {
      std::cerr << "\nError: " << result.error() << "\n";
      return 1;
    }

    std::cout << "\n\nIngestion complete:\n"
              << "  Documents read:  " << result->documents_read << "\n"
              << "  Chunks created:  " << result->chunks_created << "\n"
              << "  Entities stored: " << result->entities_stored << "\n"
              << "  HNSW nodes:      " << result->hnsw_nodes << "\n"
              << "  Graph nodes:     " << result->graph_nodes << "\n"
              << "  Graph edges:     " << result->graph_edges << "\n"
              << "  Elapsed:         " << result->elapsed_ms << " ms\n";

    arena.flush();
    std::cout << "Arena saved to: " << output_path << "\n";
    return 0;

  } catch (const std::exception &e) {
    std::cerr << "Error: " << e.what() << "\n";
    return 1;
  }
}

/// Build a PhysarumConfig from the [physarum] config section. The toml key
/// adaptation_step maps to PhysarumConfig::adapt_rate.
apeiron::systems::PhysarumConfig physarum_from_config(
    const confy::Config &cfg) {
  apeiron::systems::PhysarumConfig p;
  p.iterations =
      static_cast<uint32_t>(cfg.get<int>("physarum.iterations", 100));
  p.decay_rate =
      static_cast<float>(cfg.get<double>("physarum.decay_rate", 0.5));
  p.adapt_rate =
      static_cast<float>(cfg.get<double>("physarum.adaptation_step", 0.1));
  return p;
}

/// Build a LouvainConfig from the [community] config section. The toml key
/// algorithm is reserved — louvain is the only implementation — and is
/// parsed for forward compatibility, mirroring [dbscan]'s handling.
apeiron::systems::LouvainConfig community_from_config(
    const confy::Config &cfg) {
  apeiron::systems::LouvainConfig c;
  c.max_iterations = static_cast<uint32_t>(
      cfg.get<int>("community.max_iterations", 20));
  c.convergence_theta = static_cast<float>(
      cfg.get<double>("community.convergence_theta", 1e-7));
  c.seed = static_cast<uint64_t>(cfg.get<int64_t>("community.seed", 0));
  return c;
}

/// Build ArenaSession::Options from the loaded config + CLI flags.
apeiron::ArenaSession::Options session_options_from(
    const confy::Config &cfg, const std::string &embed_cmd) {
  apeiron::ArenaSession::Options opts;
  // Query sessions never mutate the arena file (PREDICT and the automata
  // runner mutate the in-memory graph only), so open read-only — read-only
  // arenas stay usable instead of silently falling back to the demo graph.
  opts.read_only = true;
  opts.graph_k = static_cast<uint32_t>(cfg.get<int>("ingest.graph_k", 10));
  opts.embed_cmd = embed_cmd;
  opts.snippet_max_len =
      static_cast<std::size_t>(cfg.get<int>("query.snippet_max_len", 120));
  opts.homology_sample_cap = static_cast<std::size_t>(
      cfg.get<int>("query.homology_sample_cap", 500));
  opts.graph_rerank_weight =
      static_cast<float>(cfg.get<double>("query.graph_rerank_weight", 0.15));
  opts.physarum = physarum_from_config(cfg);
  opts.community = community_from_config(cfg);
  return opts;
}

int cmd_cql(int argc, char *argv[], const std::string &config_path) {
  // Parse -f <arena>, --embed-cmd <cmd> flags; collect the rest as query
  std::string arena_path;
  std::string query_str;
  std::string embed_cmd;
  for (int i = 2; i < argc; ++i) {
    std::string arg = argv[i];
    if ((arg == "-f" || arg == "--file") && i + 1 < argc) {
      arena_path = argv[++i];
    } else if (arg == "--embed-cmd" && i + 1 < argc) {
      embed_cmd = argv[++i];
    } else if (arg == "--config") {
      ++i; // Handled globally in main()
    } else {
      if (!query_str.empty()) query_str += ' ';
      query_str += arg;
    }
  }
  if (query_str.empty()) {
    std::cerr << "Error: empty CQL query. Try: aprn cql HELP\n";
    return 1;
  }

  // If an arena file is provided, load it through ArenaSession (HNSW index,
  // k-NN graph, text accessor, executor context — incl. the nn_search
  // callback so NEAREST routes through HNSW).
  if (!arena_path.empty()) {
    if (!std::filesystem::exists(arena_path)) {
      std::cerr << "Error: arena not found: " << arena_path << "\n";
      return 1;
    }
    try {
      auto cfg = load_config(config_path);
      auto session =
          apeiron::ArenaSession::open(arena_path, session_options_from(cfg, embed_cmd));
      if (session) {
        apeiron::query::Executor executor(session->executor_context());
        auto result = executor.run(query_str);
        std::cout << result.format() << "\n";
        return result.success ? 0 : 1;
      }
      // Session unavailable (empty arena / no HNSW nodes): fall through to
      // the demo graph below, matching the pre-session behaviour.
    } catch (const std::exception &e) {
      std::cerr << "Error loading arena: " << e.what() << "\n";
      return 1;
    }
  }

  // Fallback: demo graph
  auto graph = build_demo_graph(30);
  std::vector<uint32_t> communities;
  communities.reserve(graph.num_nodes());
  for (uint32_t i = 0; i < graph.num_nodes(); i++) {
    communities.push_back(i / 10);
  }

  auto cfg = load_config(config_path);
  apeiron::query::ExecutorContext ctx;
  ctx.graph = &graph;
  ctx.communities = &communities;
  ctx.physarum = physarum_from_config(cfg);
  apeiron::query::Executor executor(ctx);

  auto result = executor.run(query_str);
  std::cout << result.format() << "\n";
  return result.success ? 0 : 1;
}

int cmd_tui(int argc, char *argv[], const std::string &config_path) {
  // Parse flags
  std::string arena_path;
  std::string embed_cmd;
  bool use_automata = false;
  for (int i = 2; i < argc; ++i) {
    std::string arg = argv[i];
    if ((arg == "-f" || arg == "--file") && i + 1 < argc) {
      arena_path = argv[++i];
    } else if (arg == "--embed-cmd" && i + 1 < argc) {
      embed_cmd = argv[++i];
    } else if (arg == "--automata") {
      use_automata = true;
    } else if (arg == "--config") {
      ++i; // Handled globally in main()
    }
  }

  auto cfg = load_config(config_path);

  std::cout << "Launching Apeiron TUI...\n";

  // Arena-loaded session (heap resources live inside the session); demo
  // graph fallback keeps the pre-session behaviour for empty/missing arenas.
  std::optional<apeiron::ArenaSession> session_opt;
  if (!arena_path.empty() && std::filesystem::exists(arena_path)) {
    try {
      session_opt = apeiron::ArenaSession::open(
          arena_path, session_options_from(cfg, embed_cmd));
    } catch (const std::exception &e) {
      std::cerr << "Warning: " << e.what() << " — falling back to demo.\n";
    }
  }

  apeiron::core::Graph demo_graph(0);
  std::vector<uint32_t> demo_communities;
  if (session_opt) {
    std::cout << "Loaded " << session_opt->node_count() << " nodes from "
              << arena_path << "\n";
  } else {
    demo_graph = build_demo_graph(30);
    demo_communities.reserve(demo_graph.num_nodes());
    for (uint32_t i = 0; i < demo_graph.num_nodes(); i++)
      demo_communities.push_back(i / 10);
  }

  apeiron::core::Graph &graph =
      session_opt ? session_opt->graph() : demo_graph;
  std::vector<uint32_t> &communities =
      session_opt ? session_opt->communities() : demo_communities;

  // Background CH link prediction (arena sessions only — it mutates the
  // live graph; hallucinated edges show up as the user navigates).
  std::unique_ptr<apeiron::systems::AutomataRunner> automata;
  if (use_automata) {
    if (session_opt) {
      apeiron::systems::AutomataRunnerConfig rcfg;
      rcfg.scan_interval_ms = static_cast<uint32_t>(
          cfg.get<int>("automata.scan_interval_ms", 1000));
      rcfg.ch.threshold = static_cast<float>(
          cfg.get<double>("automata.ch_threshold", 0.3));
      rcfg.auto_insert = cfg.get<bool>("automata.auto_insert", true);
      automata = std::make_unique<apeiron::systems::AutomataRunner>(graph, rcfg);
      automata->start();
    } else {
      std::cerr << "Warning: --automata requires an arena; ignored.\n";
    }
  }

  // Executor context: session-provided for arenas, minimal for demo.
  apeiron::query::ExecutorContext demo_ctx;
  demo_ctx.graph = &demo_graph;
  demo_ctx.communities = &demo_communities;
  demo_ctx.physarum = physarum_from_config(cfg);
  apeiron::query::ExecutorContext &exec_ctx =
      session_opt ? session_opt->executor_context() : demo_ctx;
  apeiron::query::Executor executor(exec_ctx);

  // Sheaf consistency scores for visual flagging (IP-AUDIT-0006).
  // Declared before the TuiApp so the node-info resolver's captured
  // reference always outlives it.
  std::vector<float> sheaf_scores;
  float sheaf_threshold = 1.0f;
  if (session_opt && session_opt->embed_dim() > 0) {
    auto n = graph.num_nodes();
    auto *session_ptr = session_opt ? &*session_opt : nullptr;
    auto get_vec_sheaf = [session_ptr](uint32_t node_id) -> const float * {
      return session_ptr->get_node_vector(node_id);
    };
    auto get_neighbors_sheaf = [&graph](uint32_t node_id)
        -> std::vector<std::pair<uint32_t, float>> {
      std::vector<std::pair<uint32_t, float>> result;
      if (node_id < graph.num_nodes()) {
        for (const auto &e : graph.neighbors(node_id)) {
          result.emplace_back(e.target, e.weight);
        }
      }
      return result;
    };
    apeiron::systems::SheafConfig sheaf_cfg;
    sheaf_cfg.threshold = 1.0f;
    auto sheaf_result = apeiron::systems::compute_consistency(
        get_vec_sheaf, get_neighbors_sheaf, n, session_opt->embed_dim(),
        sheaf_cfg);
    sheaf_scores.assign(n, 0.0f);
    for (const auto &ns : sheaf_result.node_scores) {
      if (ns.node_id < n) sheaf_scores[ns.node_id] = ns.score;
    }
    sheaf_threshold = sheaf_cfg.threshold;
  }

  apeiron::ui::TuiApp app;
  app.set_graph(graph);
  app.set_communities(communities);
  app.set_command_history_lines(
      static_cast<std::size_t>(cfg.get<int>("tui.command_history_lines", 4)));
  if (!sheaf_scores.empty()) {
    app.set_sheaf_scores(sheaf_scores, sheaf_threshold);
  }

  // Inspector pane: real label + content snippet (rendered/capped by TuiApp)
  auto *session_ptr = session_opt ? &*session_opt : nullptr;
  app.set_node_info_resolver(
      [session_ptr, &graph, &communities, &sheaf_scores](
          uint32_t node_id) -> apeiron::ui::NodeInfo {
        apeiron::ui::NodeInfo info;
        info.node_id = node_id;
        if (node_id < graph.num_nodes()) {
          info.entity_id = graph.node_entity(node_id);
          info.degree = graph.degree(node_id);
          if (node_id < communities.size())
            info.community_id = communities[node_id];
          if (node_id < sheaf_scores.size())
            info.sheaf_score = sheaf_scores[node_id];
          for (const auto &e : graph.neighbors(node_id)) {
            if (e.type == apeiron::core::EdgeType::Hallucinated)
              info.hallucinated_links.push_back(e.target);
          }
        }
        std::string text =
            session_ptr ? session_ptr->get_text(node_id) : std::string{};
        info.content_snippet = text;

        // Label: first line of the chunk text, else a generic node label
        std::string label;
        if (!text.empty()) {
          const auto nl = text.find_first_of("\r\n");
          label = text.substr(0, nl);
          const auto first_ns = label.find_first_not_of(" \t");
          if (first_ns != std::string::npos) {
            label = label.substr(first_ns);
            const auto last_ns = label.find_last_not_of(" \t\r\n");
            label = label.substr(0, last_ns + 1);
            if (label.size() > 60) label = label.substr(0, 57) + "...";
          }
        }
        info.label =
            label.empty() ? "Node " + std::to_string(node_id) : std::move(label);
        return info;
      });

  app.set_command_handler([&executor](const std::string &cmd) -> std::string {
    if (cmd.empty()) return "";
    if (cmd == "quit" || cmd == "exit" || cmd == "q") return "quit";
    // Dispatch all input through the CQL executor
    auto result = executor.run(cmd);
    return result.format();
  });

  try {
    app.run();
  } catch (const std::exception &e) {
    if (automata) automata->stop();
    std::cerr << "TUI error: " << e.what() << "\n";
    return 1;
  }
  if (automata) automata->stop();
  return 0;
}

int cmd_render(int argc, char *argv[]) {
  uint32_t canvas_w = 160;
  uint32_t canvas_h = 80;
  bool use_color = true;
  std::string arena_path;

  // Parse optional flags + optional arena path
  for (int i = 2; i < argc; i++) {
    std::string arg = argv[i];
    if ((arg == "-w" || arg == "--width") && i + 1 < argc) {
      canvas_w = static_cast<uint32_t>(std::atoi(argv[++i]));
    } else if ((arg == "-h" || arg == "--height") && i + 1 < argc) {
      canvas_h = static_cast<uint32_t>(std::atoi(argv[++i]));
    } else if (arg == "--no-color") {
      use_color = false;
    } else if (arg == "--config") {
      ++i; // Handled globally in main()
    } else if (arena_path.empty() && !arg.empty() && arg[0] != '-') {
      arena_path = arg;
    }
  }

  std::optional<apeiron::ArenaSession> session_opt;
  apeiron::core::Graph demo_graph(0);
  std::vector<uint32_t> demo_communities;

  if (!arena_path.empty()) {
    if (!std::filesystem::exists(arena_path)) {
      std::cerr << "Error: arena not found: " << arena_path << "\n";
      return 1;
    }
    try {
      // Rendering only reads the graph; open the arena read-only.
      apeiron::ArenaSession::Options ropts;
      ropts.read_only = true;
      session_opt = apeiron::ArenaSession::open(arena_path, ropts);
    } catch (const std::exception &e) {
      std::cerr << "Warning: " << e.what() << " — falling back to demo.\n";
    }
    if (!session_opt) {
      std::cerr << "Warning: using demo graph.\n";
    }
  }

  if (!session_opt) {
    demo_graph = build_demo_graph(30);
    demo_communities.reserve(demo_graph.num_nodes());
    for (uint32_t i = 0; i < demo_graph.num_nodes(); i++)
      demo_communities.push_back(i / 10);
  }

  const apeiron::core::Graph &graph =
      session_opt ? session_opt->graph() : demo_graph;
  const std::vector<uint32_t> &communities =
      session_opt ? session_opt->communities() : demo_communities;

  auto output = apeiron::ui::render_graph(graph, canvas_w, canvas_h,
                                          communities, use_color);
  std::cout << output << "\n";
  return 0;
}

} // anonymous namespace

int main(int argc, char *argv[]) {
  if (argc < 2) {
    print_usage();
    return 1;
  }

  // Extract global --config flag before command dispatch
  std::string global_config_path;
  for (int i = 1; i < argc; ++i) {
    if (std::string(argv[i]) == "--config" && i + 1 < argc) {
      global_config_path = argv[i + 1];
      break;
    }
  }

  std::string cmd = argv[1];

  if (cmd == "--version" || cmd == "-v") {
    print_version();
    return 0;
  }
  if (cmd == "--help" || cmd == "-h") {
    print_usage();
    return 0;
  }
  if (cmd == "init") {
    if (argc < 3) {
      std::cerr << "Error: missing <path> argument\n";
      return 1;
    }
    return cmd_init(argv[2], global_config_path);
  }
  if (cmd == "info") {
    if (argc < 3) {
      std::cerr << "Error: missing <path> argument\n";
      return 1;
    }
    return cmd_info(argv[2]);
  }
  if (cmd == "index") {
    return cmd_index(argc, argv);
  }
  if (cmd == "ingest") {
    return cmd_ingest(argc, argv);
  }
  if (cmd == "query") {
    std::vector<std::string> positional;
    int k = 10; // Default
    for (int i = 2; i < argc; ++i) {
      std::string arg = argv[i];
      if (arg == "--config") {
        ++i; // Handled globally above
      } else if ((arg == "-k" || arg == "--k") && i + 1 < argc) {
        k = std::atoi(argv[++i]);
      } else if (!arg.empty() && arg[0] == '-') {
        std::cerr << "Warning: ignoring unknown option: " << arg << "\n";
      } else {
        positional.push_back(arg);
      }
    }
    if (positional.size() < 2) {
      std::cerr << "Error: usage: aprn query <arena> <vector.bin> [-k N]\n";
      return 1;
    }
    return cmd_query(positional[0], positional[1], k, global_config_path);
  }
  if (cmd == "tui") {
    return cmd_tui(argc, argv, global_config_path);
  }
  if (cmd == "cql") {
    return cmd_cql(argc, argv, global_config_path);
  }
  if (cmd == "render") {
    return cmd_render(argc, argv);
  }

  std::cerr << "Unknown command: " << cmd << "\n";
  print_usage();
  return 1;
}