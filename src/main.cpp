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
#include <sstream>
#include <string>
#include <vector>

namespace {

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
      << "  aprn index  <path> <vectors.bin>      Index vectors from binary "
         "file\n"
      << "  aprn query  <path> <vector.bin> [-k N] Search for nearest "
         "neighbors\n"
      << "  aprn tui    [<path>]                  Launch interactive TUI "
         "dashboard\n"
      << "  aprn cql    <query>                   Run a CQL query "
         "(one-shot)\n"
      << "  aprn render [<path>] [-w W] [-h H]    Render graph to Braille "
         "(stdout)\n"
      << "  aprn --version                        Show version\n"
      << "  aprn --help                           Show this help\n"
      << "\n"
      << "Vector file format (binary, little-endian):\n"
      << "  uint32_t count          Number of vectors\n"
      << "  uint32_t dim            Embedding dimension\n"
      << "  float[count * dim]      Vector data (row-major)\n";
}

int cmd_init(const std::string &path_str) {
  std::filesystem::path path(path_str);

  // Default configuration
  confy::LoadOptions cfg_opts;
  cfg_opts.defaults = {
      {"arena", {{"size_mb", 256}, {"entity_capacity", 1048576}}}};

  // Load config (from env, defaults, etc.)
  confy::Config cfg = confy::Config::load(cfg_opts);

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

    // Configure HNSW
    apeiron::core::HNSWConfig config{};
    config.dim = vf.dim;
    config.metric = apeiron::core::simd::Metric::Cosine;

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

int cmd_cql(int argc, char *argv[]) {
  // Collect all args after "cql" into a single query string
  std::string query_str;
  for (int i = 2; i < argc; ++i) {
    if (i > 2) query_str += ' ';
    query_str += argv[i];
  }
  if (query_str.empty()) {
    std::cerr << "Error: empty CQL query. Try: aprn cql HELP\n";
    return 1;
  }

  // Build a demo graph for one-shot queries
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

int cmd_tui([[maybe_unused]] int argc, [[maybe_unused]] char *argv[]) {
  // Optional arena path argument (unused for now — demo graph)
  std::cout << "Launching Apeiron TUI...\n";

  auto graph = build_demo_graph(30);
  std::vector<uint32_t> communities;
  communities.reserve(graph.num_nodes());
  for (uint32_t i = 0; i < graph.num_nodes(); i++) {
    communities.push_back(i / 10); // 3 communities
  }

  // Set up the CQL executor context
  apeiron::query::ExecutorContext exec_ctx;
  exec_ctx.graph = &graph;
  exec_ctx.communities = &communities;
  apeiron::query::Executor executor(exec_ctx);

  apeiron::ui::TuiApp app;
  app.set_graph(graph);
  app.set_communities(std::move(communities));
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
    return cmd_init(argv[2]);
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
