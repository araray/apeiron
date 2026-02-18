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

  // Defaults mirror config/apeiron.toml
  cfg_opts.defaults = {
      {"arena", {{"size_mb", 256}, {"entity_capacity", 1048576}}},
      {"embedding", {{"dimension", 128}}},
      {"hnsw", {{"M", 16}, {"ef_construction", 200}, {"ef_search", 50}, {"max_layers", 6}}},
      {"physarum", {{"iterations", 100}, {"decay_rate", 0.5}, {"adaptation_step", 0.1}}},
      {"automata", {{"ch_threshold", 0.3}, {"scan_interval_ms", 1000}}},
      {"tui", {{"braille_enabled", true}, {"color_mode", "truecolor"}, {"refresh_rate_ms", 16}}},
      {"ingest", {{"chunk_size", 512}, {"chunk_overlap", 64}, {"min_chunk_len", 32},
                  {"embedding_provider", "stub"}, {"embedding_file", ""},
                  {"embedding_dim", 128}, {"graph_k", 10}}}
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
      << "  aprn info   <path>                    Show arena metadata\n"
      << "  aprn ingest <file> [-o arena.aprn]    Ingest documents into arena\n"
      << "  aprn index  <path> <vectors.bin>      Index vectors from binary "
         "file\n"
      << "  aprn query  <path> <vector.bin> [-k N] Search for nearest "
         "neighbors\n"
      << "  aprn tui    [-f arena.aprn]            Launch interactive TUI "
         "dashboard\n"
      << "  aprn cql    [-f arena.aprn] <query>    Run a CQL query "
         "(one-shot)\n"
      << "  aprn render [<path>] [-w W] [-h H]    Render graph to Braille "
         "(stdout)\n"
      << "  aprn --version                        Show version\n"
      << "  aprn --help                           Show this help\n"
      << "\nGlobal options:\n"
      << "  --config <path>   Path to TOML config file (default: auto-detect)\n"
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
              << "  File size:       " << file_size << " bytes ("
              << (file_size / (1024 * 1024)) << " MiB)\n";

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

int cmd_index(const std::string &arena_path, const std::string &vectors_path) {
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

    // Store each vector in the blob heap for persistence.
    // Layout: vectors are appended sequentially. We track the base offset.
    // Entity i's vector is at blob offset = base + i * dim * sizeof(float).
    std::size_t vec_bytes = static_cast<std::size_t>(vf.dim) * sizeof(float);
    uint64_t blob_base_offset = arena.superblock().blob_heap_used;

    for (uint32_t i = 0; i < vf.count; ++i) {
      const float *src = vf.data.data() + static_cast<std::size_t>(i) * vf.dim;
      auto span =
          std::as_bytes(std::span{src, static_cast<std::size_t>(vf.dim)});
      auto off = arena.blob_append(span);
      if (!off) {
        std::cerr << "Error: blob heap full at vector " << i << "\n";
        return 1;
      }
    }

    // Vector accessor reads from blob heap
    auto get_vec = [&arena, blob_base_offset,
                    vec_bytes](apeiron::EntityId eid) -> const float * {
      auto data = arena.blob_read(blob_base_offset + eid * vec_bytes,
                                  static_cast<uint32_t>(vec_bytes));
      if (data.empty())
        return nullptr;
      return reinterpret_cast<const float *>(data.data());
    };

    // Configure HNSW (using loaded config)
    auto cfg = load_config();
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
    for (uint32_t i = 0; i < vf.count; ++i) {
      auto eid = arena.entities().allocate();
      if (!eid) {
        std::cerr << "Warning: entity allocation failed at " << i << "\n";
        break;
      }
      auto node = idx.insert(*eid);
      if (!node) {
        std::cerr << "Warning: HNSW index full at " << i << "\n";
        break;
      }
      ++inserted;

      if ((i + 1) % 1000 == 0 || i + 1 == vf.count) {
        std::cout << "\r  Indexed: " << (i + 1) << " / " << vf.count
                  << std::flush;
      }
    }

    auto t1 = std::chrono::steady_clock::now();
    double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    std::cout << "\n  Inserted " << inserted << " vectors in " << ms << " ms ("
              << (ms / inserted) << " ms/vec)\n";

    arena.flush();
    std::cout << "Arena flushed.\n";
    return 0;

  } catch (const std::exception &e) {
    std::cerr << "Error: " << e.what() << "\n";
    return 1;
  }
}

int cmd_query(const std::string &arena_path, const std::string &query_path,
              int k) {
  if (!std::filesystem::exists(arena_path)) {
    std::cerr << "Error: arena not found: " << arena_path << "\n";
    return 1;
  }

  try {
    // Read query vector(s) — same format, but typically count=1
    auto vf = read_vector_file(query_path);

    // Open arena (read-write needed since HNSWIndex constructor may write
    // header on existing index — it's benign but requires write access)
    auto file_size = std::filesystem::file_size(arena_path);
    apeiron::core::ArenaOptions opts{
        .path = arena_path,
        .size_mb = static_cast<std::size_t>((file_size + 1024 * 1024 - 1) /
                                            (1024 * 1024)),
        .create_if_missing = false,
    };
    apeiron::core::HyperArena arena(opts);

    // Retrieve vectors from blob heap. Assumes vectors are stored
    // sequentially starting at offset 0, each of size dim * sizeof(float).
    std::size_t vec_bytes = static_cast<std::size_t>(vf.dim) * sizeof(float);
    auto get_vec = [&arena, vec_bytes](apeiron::EntityId eid) -> const float * {
      auto data =
          arena.blob_read(eid * vec_bytes, static_cast<uint32_t>(vec_bytes));
      if (data.empty())
        return nullptr;
      return reinterpret_cast<const float *>(data.data());
    };

    apeiron::core::HNSWConfig config{};
    config.dim = vf.dim;
    apeiron::core::HNSWIndex idx(arena, config, get_vec);

    std::cout << "Index has " << idx.node_count() << " nodes (dim=" << idx.dim()
              << ")\n"
              << "SIMD backend: " << apeiron::core::simd::simd_backend()
              << "\n";

    for (uint32_t q = 0; q < vf.count; ++q) {
      const float *qvec = vf.data.data() + static_cast<std::size_t>(q) * vf.dim;

      auto t0 = std::chrono::steady_clock::now();
      auto results = idx.search(qvec, static_cast<std::size_t>(k));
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

int cmd_cql(int argc, char *argv[]) {
  // Parse -f <arena> flag and collect remaining args as query
  std::string arena_path;
  std::string query_str;
  for (int i = 2; i < argc; ++i) {
    std::string arg = argv[i];
    if ((arg == "-f" || arg == "--file") && i + 1 < argc) {
      arena_path = argv[++i];
    } else {
      if (!query_str.empty()) query_str += ' ';
      query_str += arg;
    }
  }
  if (query_str.empty()) {
    std::cerr << "Error: empty CQL query. Try: aprn cql HELP\n";
    return 1;
  }

  // If an arena file is provided, load it and set up full context
  if (!arena_path.empty()) {
    if (!std::filesystem::exists(arena_path)) {
      std::cerr << "Error: arena not found: " << arena_path << "\n";
      return 1;
    }
    try {
      auto file_size = std::filesystem::file_size(arena_path);
      apeiron::core::ArenaOptions opts{
          .path = arena_path,
          .size_mb = static_cast<std::size_t>(
              (file_size + 1024 * 1024 - 1) / (1024 * 1024)),
          .create_if_missing = false,
      };
      apeiron::core::HyperArena arena(opts);

      // Ingest from the arena: we need the HNSW index to be rebuilt
      // Read entity count and dimension from the superblock (v0.6+).
      auto entity_count = arena.superblock().entity_count;
      if (entity_count == 0) {
        std::cerr << "Warning: arena has no entities, using demo graph.\n";
        // Fall through to demo graph below
      } else {
        // Read embedding dimension from superblock. If 0 (pre-v0.6 arena),
        // fall back to HNSW header detection via the old pattern.
        const auto& sb = arena.superblock();
        uint32_t embed_dim = sb.embedding_dim;

        // Build HNSW index — the get_vec lambda uses embed_dim to
        // compute byte offsets. For pre-v0.6 arenas, we start with the
        // HNSW default and update after construction.
        apeiron::core::HNSWConfig hnsw_cfg{};
        std::size_t vec_bytes = (embed_dim > 0)
            ? static_cast<std::size_t>(embed_dim) * sizeof(float)
            : static_cast<std::size_t>(hnsw_cfg.dim) * sizeof(float);
        // For pre-v0.6 arenas, capture by reference so we can update.
        // For v0.6+, vec_bytes is already correct and won't change.
        auto get_vec = [&arena, &vec_bytes](apeiron::EntityId eid) -> const float * {
          auto data = arena.blob_read(
              static_cast<uint64_t>(eid) * vec_bytes,
              static_cast<uint32_t>(vec_bytes));
          if (data.empty()) return nullptr;
          return reinterpret_cast<const float *>(data.data());
        };

        apeiron::core::HNSWIndex idx(arena, hnsw_cfg, get_vec);
        // For pre-v0.6 arenas, update vec_bytes from HNSW header
        if (embed_dim == 0) {
          embed_dim = idx.dim();
          vec_bytes = static_cast<std::size_t>(embed_dim) * sizeof(float);
        }

        if (idx.node_count() > 0) {
          // Build graph from HNSW
          uint32_t n = idx.node_count();
          apeiron::core::Graph graph(n);
          for (uint32_t i = 0; i < n; ++i) {
            graph.set_entity_map(i, idx.node_entity(i));
          }
          for (uint32_t i = 0; i < n; ++i) {
            const float *vec = get_vec(idx.node_entity(i));
            if (!vec) continue;
            auto results = idx.search(vec, 10);
            for (auto &r : results) {
              auto target = static_cast<uint32_t>(r.entity_id);
              if (target == i || target >= n) continue;
              graph.add_edge(i, target, 1.0f / (1.0f + r.distance),
                             r.distance, apeiron::core::EdgeType::HNSW);
            }
          }

          std::vector<uint32_t> communities(n, 0);

          apeiron::query::ExecutorContext ctx;
          ctx.graph = &graph;
          ctx.communities = &communities;
          ctx.hnsw_index = &idx;
          ctx.embed_dim = embed_dim;
          // Stub embedder for search queries
          apeiron::systems::StubEmbeddingProvider query_embedder(embed_dim);
          ctx.embed_text = [&query_embedder](std::string_view text,
                                             std::span<float> out) -> bool {
            return query_embedder.embed(text, out);
          };
          // Wire vector accessor for HOMOLOGY command
          ctx.get_vector = [&get_vec](uint32_t node_id) -> const float* {
            return get_vec(static_cast<apeiron::EntityId>(node_id));
          };

          // Wire TextCallback from persisted text offset table (v0.6+)
          struct TextOffsetEntry {
              uint64_t offset;
              uint32_t length;
              uint32_t _pad;
          };
          if (sb.text_offset_count > 0 && sb.text_offset_table > 0) {
            uint64_t text_blob_base = static_cast<uint64_t>(n) * vec_bytes;
            auto table_bytes = arena.blob_read(
                sb.text_offset_table,
                static_cast<uint32_t>(sb.text_offset_count * sizeof(TextOffsetEntry)));
            if (!table_bytes.empty()) {
              const auto* entries = reinterpret_cast<const TextOffsetEntry*>(
                  table_bytes.data());
              auto entry_count = sb.text_offset_count;
              ctx.get_text = [&arena, text_blob_base, entries, entry_count](
                                 uint32_t node_id) -> std::string {
                if (node_id >= entry_count) return {};
                auto abs_offset = text_blob_base + entries[node_id].offset;
                auto sv = arena.blob_read_string(
                    abs_offset, entries[node_id].length);
                return std::string(sv);
              };
            }
          }

          apeiron::query::Executor executor(ctx);

          auto result = executor.run(query_str);
          std::cout << result.format() << "\n";
          return result.success ? 0 : 1;
        }
      }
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

  apeiron::query::ExecutorContext ctx;
  ctx.graph = &graph;
  ctx.communities = &communities;
  apeiron::query::Executor executor(ctx);

  auto result = executor.run(query_str);
  std::cout << result.format() << "\n";
  return result.success ? 0 : 1;
}

int cmd_tui(int argc, char *argv[]) {
  // Parse -f <arena> flag
  std::string arena_path;
  for (int i = 2; i < argc; ++i) {
    std::string arg = argv[i];
    if ((arg == "-f" || arg == "--file") && i + 1 < argc) {
      arena_path = argv[++i];
    }
  }

  std::cout << "Launching Apeiron TUI...\n";

  // Persistent resources that must outlive the TUI event loop.
  // Heap-allocated to keep their addresses stable for the executor context.
  std::unique_ptr<apeiron::core::HyperArena> arena_ptr;
  std::unique_ptr<apeiron::core::HNSWIndex> hnsw_ptr;
  std::unique_ptr<apeiron::systems::StubEmbeddingProvider> embedder_ptr;
  std::size_t tui_vec_bytes = 0;
  uint32_t tui_embed_dim = 0;

  apeiron::core::Graph graph(0);
  std::vector<uint32_t> communities;

  // Persistent text offset table (must outlive the TUI for TextCallback)
  struct TextOffsetEntry {
      uint64_t offset;
      uint32_t length;
      uint32_t _pad;
  };
  std::vector<TextOffsetEntry> tui_text_offsets;
  uint64_t tui_text_blob_base = 0;

  if (!arena_path.empty() && std::filesystem::exists(arena_path)) {
    try {
      auto file_size = std::filesystem::file_size(arena_path);
      apeiron::core::ArenaOptions opts{
          .path = arena_path,
          .size_mb = static_cast<std::size_t>(
              (file_size + 1024 * 1024 - 1) / (1024 * 1024)),
          .create_if_missing = false,
      };
      arena_ptr = std::make_unique<apeiron::core::HyperArena>(opts);

      // Read embedding dimension from superblock (v0.6+)
      const auto& sb = arena_ptr->superblock();
      tui_embed_dim = sb.embedding_dim;

      apeiron::core::HNSWConfig hnsw_cfg{};
      tui_vec_bytes = (tui_embed_dim > 0)
          ? static_cast<std::size_t>(tui_embed_dim) * sizeof(float)
          : static_cast<std::size_t>(hnsw_cfg.dim) * sizeof(float);
      auto get_vec = [&arena_ptr, &tui_vec_bytes](apeiron::EntityId eid) -> const float * {
        auto data = arena_ptr->blob_read(
            static_cast<uint64_t>(eid) * tui_vec_bytes,
            static_cast<uint32_t>(tui_vec_bytes));
        if (data.empty()) return nullptr;
        return reinterpret_cast<const float *>(data.data());
      };
      hnsw_ptr = std::make_unique<apeiron::core::HNSWIndex>(
          *arena_ptr, hnsw_cfg, get_vec);
      // For pre-v0.6 arenas, update from HNSW header
      if (tui_embed_dim == 0) {
        tui_embed_dim = hnsw_ptr->dim();
        tui_vec_bytes = static_cast<std::size_t>(tui_embed_dim) * sizeof(float);
      }

      if (hnsw_ptr->node_count() > 0) {
        uint32_t n = hnsw_ptr->node_count();
        graph = apeiron::core::Graph(n);
        for (uint32_t i = 0; i < n; ++i) {
          graph.set_entity_map(i, hnsw_ptr->node_entity(i));
        }
        for (uint32_t i = 0; i < n; ++i) {
          const float *vec = get_vec(hnsw_ptr->node_entity(i));
          if (!vec) continue;
          auto results = hnsw_ptr->search(vec, 10);
          for (auto &r : results) {
            auto target = static_cast<uint32_t>(r.entity_id);
            if (target == i || target >= n) continue;
            graph.add_edge(i, target, 1.0f / (1.0f + r.distance),
                           r.distance, apeiron::core::EdgeType::HNSW);
          }
        }
        communities.resize(n, 0);

        // Load text offset table for TextCallback (v0.6+)
        if (sb.text_offset_count > 0 && sb.text_offset_table > 0) {
          tui_text_blob_base = static_cast<uint64_t>(n) * tui_vec_bytes;
          auto table_bytes = arena_ptr->blob_read(
              sb.text_offset_table,
              static_cast<uint32_t>(sb.text_offset_count * sizeof(TextOffsetEntry)));
          if (!table_bytes.empty()) {
            const auto* entries = reinterpret_cast<const TextOffsetEntry*>(
                table_bytes.data());
            tui_text_offsets.assign(entries, entries + sb.text_offset_count);
          }
        }

        std::cout << "Loaded " << n << " nodes from " << arena_path << "\n";
      } else {
        std::cout << "Arena has no HNSW nodes, using demo graph.\n";
        graph = build_demo_graph(30);
        communities.reserve(graph.num_nodes());
        for (uint32_t i = 0; i < graph.num_nodes(); i++)
          communities.push_back(i / 10);
      }
    } catch (const std::exception &e) {
      std::cerr << "Warning: " << e.what() << " — falling back to demo.\n";
      graph = build_demo_graph(30);
      communities.reserve(graph.num_nodes());
      for (uint32_t i = 0; i < graph.num_nodes(); i++)
        communities.push_back(i / 10);
    }
  } else {
    graph = build_demo_graph(30);
    communities.reserve(graph.num_nodes());
    for (uint32_t i = 0; i < graph.num_nodes(); i++)
      communities.push_back(i / 10);
  }

  // Set up the CQL executor context
  apeiron::query::ExecutorContext exec_ctx;
  exec_ctx.graph = &graph;
  exec_ctx.communities = &communities;

  // Wire HNSW + embedder for SEARCH support when loaded from arena
  if (hnsw_ptr && hnsw_ptr->node_count() > 0) {
    exec_ctx.hnsw_index = hnsw_ptr.get();
    exec_ctx.embed_dim = tui_embed_dim;
    embedder_ptr =
        std::make_unique<apeiron::systems::StubEmbeddingProvider>(tui_embed_dim);
    exec_ctx.embed_text = [&embedder_ptr](std::string_view text,
                                           std::span<float> out) -> bool {
      return embedder_ptr->embed(text, out);
    };
    // Wire TextCallback from persisted text offset table (v0.6+)
    if (!tui_text_offsets.empty() && arena_ptr) {
      exec_ctx.get_text = [&arena_ptr, &tui_text_offsets, tui_text_blob_base](
                               uint32_t node_id) -> std::string {
        if (node_id >= tui_text_offsets.size()) return {};
        auto abs_offset = tui_text_blob_base + tui_text_offsets[node_id].offset;
        auto sv = arena_ptr->blob_read_string(
            abs_offset, tui_text_offsets[node_id].length);
        return std::string(sv);
      };
    }
    // Wire vector accessor for HOMOLOGY command
    exec_ctx.get_vector = [&arena_ptr, tui_vec_bytes](uint32_t node_id) -> const float* {
      auto data = arena_ptr->blob_read(
          static_cast<uint64_t>(node_id) * tui_vec_bytes,
          static_cast<uint32_t>(tui_vec_bytes));
      if (data.empty()) return nullptr;
      return reinterpret_cast<const float*>(data.data());
    };
  }

  apeiron::query::Executor executor(exec_ctx);

  apeiron::ui::TuiApp app;
  app.set_graph(graph);
  app.set_communities(std::move(communities));

  // Compute sheaf consistency scores for visual flagging (IP-AUDIT-0006)
  if (hnsw_ptr && hnsw_ptr->node_count() > 0 && tui_embed_dim > 0 && arena_ptr) {
    auto n = graph.num_nodes();
    auto get_vec_sheaf = [&arena_ptr, tui_vec_bytes](uint32_t node_id) -> const float* {
      auto data = arena_ptr->blob_read(
          static_cast<uint64_t>(node_id) * tui_vec_bytes,
          static_cast<uint32_t>(tui_vec_bytes));
      if (data.empty()) return nullptr;
      return reinterpret_cast<const float*>(data.data());
    };
    auto get_neighbors_sheaf = [&graph](uint32_t node_id)
        -> std::vector<std::pair<uint32_t, float>> {
      std::vector<std::pair<uint32_t, float>> result;
      if (node_id < graph.num_nodes()) {
        for (const auto& e : graph.neighbors(node_id)) {
          result.emplace_back(e.target, e.weight);
        }
      }
      return result;
    };
    apeiron::systems::SheafConfig sheaf_cfg;
    sheaf_cfg.threshold = 1.0f;
    auto sheaf_result = apeiron::systems::compute_consistency(
        get_vec_sheaf, get_neighbors_sheaf, n, tui_embed_dim, sheaf_cfg);
    // Extract per-node scores into a flat vector
    std::vector<float> scores(n, 0.0f);
    for (const auto& ns : sheaf_result.node_scores) {
      if (ns.node_id < n) scores[ns.node_id] = ns.score;
    }
    app.set_sheaf_scores(std::move(scores), sheaf_cfg.threshold);
  }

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
    std::cerr << "TUI error: " << e.what() << "\n";
    return 1;
  }
  return 0;
}

int cmd_render(int argc, char *argv[]) {
  uint32_t canvas_w = 160;
  uint32_t canvas_h = 80;
  bool use_color = true;

  // Parse optional flags
  for (int i = 2; i < argc; i++) {
    std::string arg = argv[i];
    if ((arg == "-w" || arg == "--width") && i + 1 < argc) {
      canvas_w = static_cast<uint32_t>(std::atoi(argv[++i]));
    } else if ((arg == "-h" || arg == "--height") && i + 1 < argc) {
      canvas_h = static_cast<uint32_t>(std::atoi(argv[++i]));
    } else if (arg == "--no-color") {
      use_color = false;
    }
  }

  auto graph = build_demo_graph(30);
  std::vector<uint32_t> communities;
  communities.reserve(graph.num_nodes());
  for (uint32_t i = 0; i < graph.num_nodes(); i++) {
    communities.push_back(i / 10);
  }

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
    if (argc < 4) {
      std::cerr << "Error: usage: aprn index <arena> <vectors.bin>\n";
      return 1;
    }
    return cmd_index(argv[2], argv[3]);
  }
  if (cmd == "ingest") {
    return cmd_ingest(argc, argv);
  }
  if (cmd == "query") {
    if (argc < 4) {
      std::cerr << "Error: usage: aprn query <arena> <vector.bin> [-k N]\n";
      return 1;
    }
    int k = 10; // Default
    for (int i = 4; i < argc; ++i) {
      if ((std::string(argv[i]) == "-k" || std::string(argv[i]) == "--k") &&
          i + 1 < argc) {
        k = std::atoi(argv[++i]);
      }
    }
    return cmd_query(argv[2], argv[3], k);
  }
  if (cmd == "tui") {
    return cmd_tui(argc, argv);
  }
  if (cmd == "cql") {
    return cmd_cql(argc, argv);
  }
  if (cmd == "render") {
    return cmd_render(argc, argv);
  }

  std::cerr << "Unknown command: " << cmd << "\n";
  print_usage();
  return 1;
}
