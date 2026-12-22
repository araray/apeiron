// src/main.cpp
// ============================================================================
// Apeiron — CLI Entry Point (aprn)
// ============================================================================
//
// Phase 1b: arena management commands (init, info).
// Will evolve into the full TUI application in Phase 3.
//
// ============================================================================

#include "apeiron/core/Metrics.hpp"
#include "apeiron/core/Trace.hpp"
#include "apeiron/BuildInfo.hpp"
#include "apeiron/ConfigKeys.hpp"
#include "apeiron/util/Args.hpp"
#include "apeiron/util/Json.hpp"
#include "apeiron/query/Cql2.hpp"
#include "apeiron/mcp/McpServer.hpp"
#include "apeiron/query/Cql2Session.hpp"
#include "apeiron/query/Bundle.hpp"
#include "apeiron/query/Shadow.hpp"
#include "apeiron/core/AtomicFile.hpp"
#include "apeiron/core/Collection.hpp"
#include "apeiron/core/FormatV2.hpp"
#include "apeiron/systems/ExportV2.hpp"
#include "apeiron/systems/Families.hpp"
#include "apeiron/systems/CapacityPlan.hpp"
#include "apeiron/systems/Exposure.hpp"
#include "apeiron/systems/Proposals.hpp"
#include "apeiron/systems/Migrate.hpp"
#include "apeiron/core/GraphQuality.hpp"
#include "apeiron/systems/Compact.hpp"
#include "apeiron/systems/GraphComparison.hpp"
#include "apeiron/core/Interrupt.hpp"
#include "apeiron/core/SearchHarness.hpp"
#include "apeiron/systems/Lineage.hpp"
#include "apeiron/systems/LinkScores.hpp"
#include "apeiron/systems/Proposals.hpp"
#include "apeiron/core/Digest.hpp"
#include "apeiron/core/WriterLock.hpp"
#include "apeiron/core/WriteJournal.hpp"
#include "apeiron/Apeiron.hpp"
// T2-06: schema discovery for `aprn analyze`
#include "apeiron/systems/SchemaDiscoverer.hpp"
// T2-16: plugin autoload (spec v1r1 §Plug-in Mechanisms)
#include "apeiron/systems/PluginManager.hpp"

// 9c: engine-side viz IPC server + [ipc] config (viz spec §6.4/§6.5).
#include "apeiron/ipc/IpcServer.hpp"
#include "apeiron/core/OwnerLane.hpp"

#include <cmath>
#include <confy/Loader.hpp>
#include <confy/Config.hpp>

#include <array>
#include <iomanip>
#include <set>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#include <sys/wait.h>
#include <unistd.h>

namespace {

using apeiron::util::real_arg;
using apeiron::util::whole_arg;

/// Largest k a CLI search option takes: the index's own search widths stop
/// at 65535, and a larger k only sizes allocations.
constexpr uint64_t kMaxCliK = UINT16_MAX;

/// Why the dashboard cannot start here, or "" when stdin and stdout are
/// terminals: without one it waited for input that never came (spec T17).
[[maybe_unused]] std::string no_terminal_reason() {  // the TUI-off build has no caller
  if (isatty(STDIN_FILENO) && isatty(STDOUT_FILENO)) return {};
  return "the dashboard needs a terminal on stdin and stdout; use `aprn render` or `aprn shell` "
         "with redirected input";
}

/// a * b, or UINT64_MAX where the product would wrap (as the capacity plan
/// itself saturates): a wrapped product read as a tiny size.
uint64_t saturating_mul(uint64_t a, uint64_t b) {
  return b != 0 && a > UINT64_MAX / b ? UINT64_MAX : a * b;
}

/// whole_arg for option loops without a try: prints the error and returns
/// nullopt, so the command returns its own bad-argument status.
std::optional<uint64_t> checked_whole(const std::string &option, const char *text, uint64_t lo, uint64_t hi) {
  try {
    return whole_arg(option, text, lo, hi);
  } catch (const std::invalid_argument &e) {
    std::cerr << "Error: " << e.what() << "\n";
    return std::nullopt;
  }
}

/// real_arg for option loops without a try (see checked_whole).
std::optional<double> checked_real(const std::string &option, const char *text, double lo, double hi,
                                   bool lo_open = false) {
  try {
    return real_arg(option, text, lo, hi, lo_open);
  } catch (const std::invalid_argument &e) {
    std::cerr << "Error: " << e.what() << "\n";
    return std::nullopt;
  }
}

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
// Operational signals: with observability.metrics_path set, the process's
// metrics are appended there as JSON Lines when it exits (once, however
// many times the configuration is loaded).
// observability.trace_path sends each finished trace span there as it
// ends; both files rotate under log_max_bytes and log_retain.
std::string g_metrics_path;
apeiron::core::LogRotation g_rotation;
void arm_metrics_sink(const confy::Config &cfg) {
  const auto text = [&](const char *key) -> std::string {
    if (!cfg.contains(key)) return {};
    const auto &v = cfg.get(key);
    return v.is_string() ? v.get<std::string>() : std::string{};
  };
  const auto number = [&](const char *key, int64_t fallback) -> int64_t {
    if (!cfg.contains(key)) return fallback;
    const auto &v = cfg.get(key);
    return v.is_number_integer() ? v.get<int64_t>() : fallback;
  };
  g_rotation.max_bytes = static_cast<uint64_t>(std::max<int64_t>(0, number("observability.log_max_bytes", 10485760)));
  g_rotation.retain = static_cast<uint32_t>(std::clamp<int64_t>(number("observability.log_retain", 3), 0, 1000));
  if (const std::string trace = text("observability.trace_path"); !trace.empty())
    apeiron::core::set_trace_sink(trace, g_rotation);
  const std::string metrics = text("observability.metrics_path");
  if (metrics.empty()) return;
  const bool first = g_metrics_path.empty();
  g_metrics_path = metrics;
  if (first)
    std::atexit([] {
      if (!apeiron::core::append_rotated(g_metrics_path, apeiron::core::metrics_jsonl(), g_rotation))
        std::fprintf(stderr, "warning: cannot append metrics to %s\n", g_metrics_path.c_str());
    });
}

confy::Config load_config(const std::string& config_path = {}) {
  confy::LoadOptions cfg_opts;

  // Defaults mirror every section of config/apeiron.toml
  cfg_opts.defaults = {
      {"arena", {{"size_mb", 256}, {"entity_capacity", 1048576}}},
      {"embedding", {{"dimension", 128}}},
      {"hnsw", {{"M", 16}, {"ef_construction", 200}, {"ef_search", 50}, {"max_layers", 6},
               {"seed", 42}}},
      {"physarum", {{"iterations", 200}, {"eta", 0.2}}},
      {"automata", {{"ch_threshold", 0.3}, {"scan_interval_ms", 1000}, {"auto_insert", false}}},
      {"community", {{"algorithm", "louvain"}, {"max_iterations", 20}, {"convergence_theta", 1e-7}, {"seed", 0}}},
      {"tui", {{"braille_enabled", true}, {"color_mode", "truecolor"}, {"refresh_rate_ms", 16},
               {"command_history_lines", 4}}},
      {"query", {{"snippet_max_len", 120}, {"homology_sample_cap", 500}, {"graph_rerank_weight", 0.15}, {"graph_rerank_predicted_bonus", 0.0}, {"deadline_ms", 0}, {"max_rows", 10000}, {"max_statement_bytes", 65536}, {"max_tokens", 100000}, {"max_ast_depth", 64}, {"max_plan_work", 4000000000LL}, {"max_results", 1000}, {"homology_max_edges", 500000}, {"homology_max_triangles", 200000}}},
      {"ingest", {{"chunk_size", 512}, {"chunk_overlap", 64}, {"min_chunk_len", 32},
                  {"embedding_provider", "stub"}, {"embedding_file", ""},
                  {"embedding_dim", 128}, {"graph_k", 10}, {"threads", 1}}},
      {"dbscan", {{"auto_epsilon_k", 5}, {"auto_epsilon_percentile", 0.9}}},
      // T2-16: plugin autoload (both keys empty = no autoload)
      {"plugins", {{"directory", ""}, {"libraries", confy::Value::array()}}},
      // Operational signals: a JSON Lines file appended at exit ("" = off).
      {"observability", {{"metrics_path", ""}, {"trace_path", ""}, {"log_max_bytes", 10485760}, {"log_retain", 3}}},
  };

  // Wire the TOML file if it exists
  auto resolved = find_config_path(config_path);
  if (!resolved.empty() && std::filesystem::exists(resolved)) {
    cfg_opts.file_path = resolved;
  }

  // Environment variable prefix: APRN_ARENA_SIZE_MB → arena.size_mb
  cfg_opts.prefix = "APRN";
  cfg_opts.load_dotenv_file = false;

  confy::Config cfg = confy::Config::load(cfg_opts);
  apeiron::apply_registry_environment(cfg);  // every APRN_ key, whatever the file holds
  arm_metrics_sink(cfg);
  return cfg;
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
      << "  aprn cite   <path> <entity>...        Source, byte range and passage key\n"
      << "  aprn recall <path> [-k N] [--ef A,B]  Index recall vs exact search\n"
      << "  aprn graph info|build <path>          Inspect or commit the stored graph\n"
      << "  aprn doctor [path] [--json]           Build, host, configuration and arena report\n"
      << "  aprn compact <src> <dst> [--json]     Copy live rows densely into a new arena (closes gaps)\n"
      << "  aprn verify <file> [--full] [--json]  Verify a format 2 snapshot (header, directory, sections)\n"
      << "  aprn migrate <old> --out <new> [--dry-run] [--check-source] [--recover] [--strict] [--json]\n"
      << "                                        Format 1 arena to format 2, compared row by row\n"
      << "  aprn collection <init|publish|status|verify|export|branch|gc> DIR ...\n"
      << "                                        Local collection of format 2 generations\n"
      << "  aprn graph-quality <path> [-k N] [--samples N] [--seed S] [--json]\n"
      << "                     [--graph-k N] [--top N] [--compare-max N]\n"
      << "                                         Graph structure and sampled row quality\n"
      << "                                        [--json] [--check-source]\n"
      << "  aprn resize <path> <size-mib>          Grow/shrink an arena "
         "(blob heap only)\n"
      << "  aprn ingest <file|dir|-> [flags]      Ingest documents into arena\n"
      << "  aprn index  <path> <vectors.bin>      Index vectors from binary "
         "file\n"
      << "  aprn cql    [-f arena.aprn] <query>   Run a CQL query "
         "(one-shot)\n"
      << "  aprn cql --dialect 2 --check <stmt> | --script FILE [--output-dir DIR] [--json]\n"
      << "                                        Check CQL 2 (syntax, options, names, capabilities);\n"
      << "                                        --registry prints its statements and options\n"
      << "                                        [--json: machine-readable "
         "JSON result]\n"
      << "                                        [--introspect: session "
         "JSON first]\n"
      << "  aprn query  <path> <vector.bin> [-k N] Search for nearest "
         "neighbors\n"
      << "                                        [--json: one JSON object "
         "per query row]\n"
#ifdef APEIRON_HAS_TUI
      << "  aprn tui    [-f arena.aprn] [flags]   Launch interactive TUI "
         "dashboard\n"
#endif
      << "  aprn shell  [-f arena.aprn] [flags]   Interactive CQL shell "
         "(persistent session)\n"
      << "  aprn mcp    -f arena.aprn [flags]     Read-only MCP server on "
         "stdio (host-bound scope)\n"
      << "  aprn shadow -f arena.aprn --tasks F --out F  Recorded tasks "
         "through arms C-H\n"
      << "  aprn bundle -f arena.aprn --experiment F --out DIR  Review "
         "bundle of a saved experiment\n"
      << "  aprn ask   <path> <question...>       Ask in natural language: "
         "spawns the\n"
      << "                                        Python agent (apeiron.agent; "
         "needs llmcore\n"
      << "                                        or APRN_AGENT_CQL)\n"
      << "  aprn export <path> [-o OUT] [--format F]  Dump session graph "
         "nodes/edges\n"
      << "                                        (F = csv|json; default "
         "stdout; v2 = a sealed\n"
      << "                                        format 2 snapshot, needs -o)\n"
      << "  aprn render [<path>] [-w W] [-h H]    Render graph to Braille "
         "(stdout);\n"
      << "                                        with <path>, renders the "
         "arena graph\n"
      << "                                        --legend explains line shapes; "
         "--describe prints a text equivalent\n"
      << "  aprn analyze <file> [-o mapping.toml]  Infer schema; emit mapping "
         "TOML\n"
      << "  aprn link <path> <a> <b> [--weight W] [--rationale TEXT] [--op-id ID]\n"
      << "                                        Link two entities (records an "
         "assertion)\n"
      << "  aprn unlink <path> <a> <b> [--type T|--all]  Remove the manual "
         "link (or one type, or all)\n"
      << "  aprn unlink <path> --assertion N      Withdraw one assertion\n"
      << "  aprn relations <path> <a> <b> [--json]  Relations on a pair and "
         "their assertions\n"
      << "  aprn propose <path> [--method M] ...  Score the committed evidence "
         "and record a proposal set\n"
      << "  aprn proposals <path> [--show ID|--check|--overlay]  List, inspect "
         "or check proposals\n"
      << "  aprn review <path> <proposal> --to S  Move a proposal through "
         "review (--reason, --expect-rev)\n"
      << "  aprn delete <path> <id>                Delete an entity (severs "
         "its edges)\n"
      << "  aprn retract <path> <source>          Delete a source's passages, "
         "listing what depended on them (--dry-run, --json)\n"
      << "  aprn plan --passages N --dim D [...]   Capacity before ingestion: region needs, "
         "the limiting region and the smallest viable size\n"
      << "  aprn exposure <path> record|report|forget  What packets showed and what followed "
         "(record <exposure> --action A --result R; report [--json]; forget --task T)\n"
      << "  aprn tag <path> <id> [tag...]           Set tags (no tags: list "
         "them)\n"
      << "  aprn note <path> <id> [text...]         Append a note (no text: "
         "list them)\n"
      << "  aprn edit-meta <path> <id> <json>       Replace metadata JSON\n"
      << "  aprn pipeline <steps.toml>             Run a programmable data "
         "pipeline\n"
      << "                                        (ingest/index/edges/info/"
         "analyze/export\n"
      << "                                        steps over one arena)\n"
      << "  aprn --version                        Show version\n"
      << "  aprn --help                           Show this help\n"
      << "\nGlobal options:\n"
      << "  --config <path>   Path to TOML config file (default: auto-detect)\n"
      << "\nQuery-path options (cql / tui / shell):\n"
      << "  --embed-cmd <cmd> Shell command that embeds text (text on stdin, "
         "floats\n"
      << "                    on stdout) — enables semantic SEARCH instead of "
         "the stub\n"
      << "                    embedder. Mirrors ingest's --embed-cmd.\n"
      << "  --emodel <name>   Declared model for LOAD and INSERT runs (spec "
         "ING-04).\n"
      << "                    Mirrors ingest's --emodel.\n"
      << "  --automata        (tui only) Step Cannistraci-Hebb link prediction\n"
      << "                    scans on the dashboard's refresh tick.\n"
      << "  --write           (cql/shell/tui) Enable CQL DML statements "
         "(LINK, UNLINK,\n"
      << "                    DELETE, INSERT NODE, UPDATE, LOAD). The default "
         "session stays\n"
      << "                    read-only and refuses them with a hint.\n"
      << "\nNotes:\n"
      << "  The vector block written by `index` is canonical: indexing an "
         "already-\n"
      << "  ingested arena supersedes the ingest-time vectors (superblock "
         "vector_base_offset,\n"
      << "  last writer wins).\n"
      << "\nIngest inputs: file (.txt, .csv/.tsv, .jsonl/.ndjson, .md, .html,\n"
      << "                 .json, .pdf), directory (recursive), or - (stdin)\n"
      << "Embedding providers: stub (random), file (pre-computed), "
         "external (subprocess)\n"
      << "Ingest flags:\n"
      << "  --emodel <name>    Declare the embedding model: recorded in the\n"
      << "                     representation profile, which an arena is only\n"
      << "                     extended under (ING-04), and in the provenance\n"
      << "                     log (<arena>.log, op=emodel)\n"
      << "  --hnsw-params <k=v,...>\n"
      << "                     Override HNSW build/search parameters (M, ef,\n"
      << "                     ef_search, max_layers, seed; comma-separated)\n"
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

/// `aprn cite ARENA ENTITY... [--json] [--check-source]` (spec ID-02,
/// T07): each entity's source stream, byte range and passage key from
/// the lineage companion, verified against the arena's current text.
int cmd_cite(int argc, char *argv[]) {
  std::string arena_path;
  std::vector<apeiron::EntityId> entities;
  bool json_out = false;
  bool check_source = false;
  for (int i = 2; i < argc; ++i) {
    const std::string arg = argv[i];
    if (arg == "--json") {
      json_out = true;
    } else if (arg == "--check-source") {
      check_source = true;
    } else if (arg == "--config") {
      ++i;  // handled globally
    } else if (arena_path.empty()) {
      arena_path = arg;
    } else {
      try {
        // Digits only: stoull read "-1" as 2^64 - 1 and skipped spaces.
        entities.push_back(whole_arg("ENTITY", arg, 0, apeiron::kInvalidEntity - 1));
      } catch (const std::exception &) {
        std::cerr << "Error: not an entity id: " << arg << "\n";
        return 1;
      }
    }
  }
  if (arena_path.empty() || entities.empty()) {
    std::cerr << "Usage: aprn cite ARENA ENTITY... [--json] [--check-source]\n";
    return 1;
  }
  apeiron::ArenaSession::Options opts;
  opts.read_only = true;
  auto session = apeiron::ArenaSession::open(arena_path, opts);
  if (!session) {
    std::cerr << "Error: cannot open " << arena_path << "\n";
    return 1;
  }
  const auto index = apeiron::systems::LineageIndex::load(arena_path);
  bool all_verified = true;
  for (const auto eid : entities) {
    const auto node = session->node_of(eid);
    const std::string text = node ? session->get_text(*node) : std::string();
    const auto c = apeiron::systems::cite(index, eid, text, check_source);
    all_verified = all_verified && c.status == apeiron::systems::Citation::Status::Verified;
    if (json_out) {
      std::cout << apeiron::systems::citation_json(eid, c) << "\n";
      continue;
    }
    std::cout << "entity " << eid << ": "
              << apeiron::systems::citation_status_name(c.status) << " - "
              << c.detail << "\n";
    if (c.source) {
      std::cout << "  source " << c.source->index << ": "
                << (c.source->label.empty() ? "(in-memory)" : c.source->label)
                << " (" << c.source->format << ", " << c.source->bytes
                << " bytes, sha256 " << c.source->sha256.substr(0, 16) << "...)"
                << (c.source->record.empty() ? std::string() : ", " + c.source->record) << "\n";
    }
    if (c.passage) {
      std::cout << "  bytes [" << c.passage->begin << ", " << c.passage->end
                << ")  chunk " << c.passage->chunk << "\n"
                << "  passage " << c.passage->passage << "\n";
    }
    if (check_source) std::cout << "  source check: " << c.source_check << "\n";
  }
  return all_verified ? 0 : 2;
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

    // The representation profile of the last recorded run (spec v1.1,
    // Embedding profile), with the fixture flag: the first check when
    // search results suddenly look random.
    const auto ledger = apeiron::systems::read_ledger(path, sb.lineage_digest);
    if (const auto run = apeiron::systems::last_recorded_run(ledger)) {
      const std::string producer = run->profile ? run->profile->producer : run->provider;
      std::cout << "  Profile:\n"
                << "    producer:        " << producer << "\n";
      if (run->profile) {
        const auto &pr = *run->profile;
        std::cout << "    model:           " << (pr.model.empty() ? "(undeclared)" : pr.model) << "\n"
                  << "    dim:             " << pr.dim << "\n"
                  << "    metric:          " << pr.metric << "\n"
                  << "    normalization:   " << pr.normalization << "\n"
                  << "    id:              " << pr.id << "\n";
      } else {
        std::cout << "    dim:             " << run->dim << "\n"
                  << "    (recorded before profiles: producer and dimension only)\n";
      }
      std::cout << "    fixture:         "
                << (producer == apeiron::systems::kFixtureProducer
                        ? "yes (deterministic test encoder: rankings carry no meaning)"
                        : "no")
                << "\n";
    } else if (!ledger.problem.empty()) {
      // Review 6ae6cee, finding 3.2: a ledger that is not the arena's own
      // describes no profile.
      std::cout << "  Profile:         unknown (" << ledger.problem << ")\n";
    } else {
      std::cout << "  Profile:         unknown (no lineage companion)\n";
    }

    // Files written between the symmetric records and their version gate
    // carry them under version 1, which builds older than the records
    // misread as one arc per pair. Any save stamps the right version.
    if (sb.version < apeiron::kArenaVersionSymmetricEdges) {
      if (auto store = apeiron::core::EdgeStore::attach(arena)) {
        uint64_t symmetric = 0;
        for (const auto &r : store->records()) {
          symmetric += apeiron::core::EdgeStore::record_symmetric(r) ? 1u : 0u;
        }
        if (symmetric > 0) {
          std::cout << "  Note: " << symmetric
                    << " symmetric edge records under format version " << sb.version
                    << "; builds that predate them read one arc per pair. aprn graph build "
                       "resaves it with version "
                    << apeiron::kArenaVersionSymmetricEdges << ".\n";
        }
      }
    }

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
                << "    metric:          " << metric_name << "\n"
                << "    selection:       "
                << apeiron::core::neighbor_selection_name(
                       static_cast<apeiron::core::NeighborSelection>(hdr->selection))
                << "\n";
    } else {
      std::cout << "  HNSW index:      none\n";
    }

    // T2-12: registered component columns + persisted edge-store usage.
    std::cout << apeiron::arena_component_listing(arena);

    return 0;
  } catch (const std::exception &e) {
    std::cerr << "Error: " << e.what() << "\n";
    return 1;
  }
}

/// Resize an arena file (T2-03): `aprn resize <path> <size-mib>`.
/// Only the blob heap grows/shrinks; the superblock flip to the new layout
/// goes through the crash-safe copy-on-write path.
int cmd_resize(const std::string &path_str, const std::string &size_str) {
  std::filesystem::path path(path_str);

  if (!std::filesystem::exists(path)) {
    std::cerr << "Error: file not found: " << path << "\n";
    return 1;
  }

  // Parse the requested size (MiB).
  const auto mib = checked_whole("the size in MiB", size_str.c_str(), 1, apeiron::core::kMaxArenaSizeMiB);
  if (!mib) return 1;
  const std::size_t new_bytes =
      static_cast<std::size_t>(*mib) * 1024ULL * 1024ULL;

  try {
    auto file_size = std::filesystem::file_size(path);
    apeiron::core::ArenaOptions opts{
        .path = path,
        .size_mb = static_cast<std::size_t>(
            (file_size + 1024 * 1024 - 1) / (1024 * 1024)),
        .entity_capacity = 0, // Existing file: capacity comes from the file
        .create_if_missing = false,
    };
    apeiron::core::HyperArena arena(opts);

    const auto &sb = arena.superblock();
    const uint64_t old_heap = sb.blob_heap_size;
    arena.resize(new_bytes);

    std::cout << "Arena resized: " << path << "\n"
              << "  File size:    " << file_size << " -> "
              << std::filesystem::file_size(path) << " bytes\n"
              << "  Blob heap:    " << old_heap << " -> "
              << arena.superblock().blob_heap_size << " bytes\n"
              << "  Backup page:  " << arena.superblock().backup_sb_offset
              << " (epoch " << arena.superblock().sb_epoch << ")\n";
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

/// The [hnsw] selection key (spec v1.1 "Repairing HNSW"): "simple", the
/// legacy policy, or "diversified". Anything else is an error message.
std::string apply_hnsw_selection(const confy::Config &cfg,
                                 apeiron::core::HNSWConfig &hnsw) {
  if (!cfg.contains("hnsw.selection")) return {};
  const auto value = cfg.get("hnsw.selection");
  const std::string name = value.is_string() ? value.get<std::string>() : value.dump();
  if (name == "simple") {
    hnsw.selection = apeiron::core::NeighborSelection::Simple;
  } else if (name == "diversified") {
    hnsw.selection = apeiron::core::NeighborSelection::Diversified;
  } else {
    return "hnsw.selection must be \"simple\" or \"diversified\" (got " + name + ")";
  }
  return {};
}

/// Reports an [hnsw] configuration that cannot build an index (before any
/// narrowing wraps a value): true when it is usable.
bool hnsw_config_ok(const apeiron::core::HNSWConfig &hnsw, const std::string &selection_error) {
  const std::string why = selection_error.empty() ? hnsw.error() : selection_error;
  if (why.empty()) return true;
  std::cerr << "Error: " << why << "\n";
  return false;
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
      std::cerr << "Error: unknown option: " << arg << "\n";
      return 1;  // spec T17: unknown options are refused, not ignored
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
    if (!arena.blob_align()) {
      std::cerr << "Error: blob heap full (vector block alignment)\n";
      return 1;
    }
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
    if (!hnsw_config_ok(config, apply_hnsw_selection(cfg, config))) return 1;

    apeiron::core::HNSWIndex idx(arena, config, get_vec);

    std::cout << "HNSW index capacity: " << idx.max_nodes() << " nodes\n"
              << "SIMD backend: " << apeiron::core::simd::active_backend()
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

/// `aprn recall ARENA [-k N] [--ef A,B,...] [--samples N] [--seed S]
/// [--json]` (spec S1-11 / T08): recall@k of the stored index against the
/// exact reference on sampled in-corpus queries, self excluded; recall and
/// work first, wall-clock latency reported separately.
int cmd_recall(int argc, char *argv[]) {
  std::string arena_path;
  std::size_t k = 10, samples = 200;
  uint64_t seed = 1;
  std::vector<std::size_t> efs = {16, 32, 64, 128};
  bool json_out = false;
  double target = -1.0;  // --target R: recommend the smallest width reaching R
  bool write = false;    // --write: store that width in the index header
  try {
    for (int i = 2; i < argc; ++i) {
      const std::string arg = argv[i];
      if ((arg == "-k" || arg == "--k") && i + 1 < argc) {
        k = whole_arg(arg, argv[++i], 1, kMaxCliK);
      } else if (arg == "--samples" && i + 1 < argc) {
        samples = whole_arg(arg, argv[++i], 0, UINT32_MAX);
      } else if (arg == "--seed" && i + 1 < argc) {
        seed = whole_arg(arg, argv[++i], 0, UINT64_MAX);
      } else if (arg == "--ef" && i + 1 < argc) {
        efs.clear();
        const std::string list_text = argv[++i];
        std::stringstream list(list_text);
        for (std::string item; std::getline(list, item, ',');) efs.push_back(whole_arg("--ef", item, 1, UINT16_MAX));
        if (list_text.empty() || list_text.back() == ',') whole_arg("--ef", "", 1, UINT16_MAX);  // an empty width
      } else if (arg == "--json") {
        json_out = true;
      } else if (arg == "--write") {
        write = true;
      } else if (arg == "--target" && i + 1 < argc) {
        target = real_arg(arg, argv[++i], 0.0, 1.0, /*lo_open=*/true);
      } else if (arg == "--config") {
        ++i;
      } else if (arena_path.empty()) {
        arena_path = arg;
      } else {
        throw std::invalid_argument(arg);
      }
    }
  } catch (const std::exception &e) {
    std::cerr << "Error: bad argument (" << e.what() << ")\n";
    return 1;
  }
  if (arena_path.empty() || k == 0 || efs.empty() || (write && target <= 0.0)) {
    std::cerr << "Usage: aprn recall ARENA [-k N] [--ef A,B,...] [--samples N] "
                 "[--seed S] [--target R [--write]] [--json]\n";
    return 1;
  }
  for (const std::size_t ef : efs) {
    if (ef == 0 || ef > UINT16_MAX) {
      std::cerr << "Error: --ef widths must be 1.." << UINT16_MAX << "\n";
      return 1;
    }
  }
  apeiron::ArenaSession::Options opts;
  opts.read_only = !write;
  auto session = apeiron::ArenaSession::open(arena_path, opts);
  if (!session) {
    std::cerr << "Error: cannot open " << arena_path << "\n";
    return 1;
  }
  const auto report = apeiron::core::recall_curve(session->hnsw(), k, efs, samples, seed);
  const auto op = target > 0.0 ? apeiron::core::choose_operating_point(report, target)
                               : apeiron::core::OperatingPoint{};
  // --write stores the chosen width as the index's default search width
  // (the header's ef_search, which sessions use when a query names none).
  // Nothing is written when no measured width reached the target.
  const uint16_t previous_ef = session->hnsw().ef_search();
  bool written = false;
  if (write && op.found) {
    session->hnsw().set_ef_search(static_cast<uint16_t>(op.ef));
    session->arena().flush();
    written = true;
  }
  if (json_out) {
    std::string out = apeiron::core::recall_report_json(report);
    if (target > 0.0 && !out.empty() && out.back() == '}') {
      out.pop_back();
      out += ",\"target\":" + apeiron::util::json_number(target) +
             ",\"recommended_ef\":" + (op.found ? std::to_string(op.ef) : std::string("null")) +
             ",\"best_recall\":" + apeiron::util::json_number(op.best_recall) +
             ",\"written\":" + (written ? "true" : "false") + "}";
    }
    std::cout << out << "\n";
    return write && !op.found ? 2 : 0;
  }
  std::cout << "Recall@" << report.k << " against exact search, " << report.queries
            << " in-corpus queries (seed " << report.seed << ", metric " << report.metric
            << ", self excluded)\n"
            << "  index: " << report.selection << " selection, " << report.reachable << " of "
            << report.nodes << " nodes reachable at layer 0 from the entry point; links "
            << (report.link_problem.empty() ? std::string("sound") : report.link_problem) << "\n"
            << "  exact: " << report.exact_mean_evaluations << " distances/query\n"
            << "      ef   recall  min_recall  below_0.90  distances/query  underfilled\n";
  for (const auto &p : report.curve) {
    std::printf("  %6zu  %7.4f  %10.4f  %10zu  %15.1f  %11zu\n", p.ef, p.recall, p.min_recall,
                p.below_090, p.mean_evaluations, p.underfilled);
  }
  for (const auto &p : report.curve) {
    if (p.min_recall < 1.0) {
      std::cout << "  ef " << p.ef << " worst miss: query " << p.witness.query
                << " lost entity " << p.witness.missing << " (exact rank "
                << p.witness.exact_rank << ", distance " << p.witness.distance << ")\n";
    }
  }
  std::cout << "Latency (wall clock, this host): exact " << report.exact_mean_latency_us
            << " us/query";
  for (const auto &p : report.curve) {
    std::cout << "; ef " << p.ef << " mean " << p.mean_latency_us << " us, p50 "
              << p.p50_latency_us << ", p95 " << p.p95_latency_us << ", p99 "
              << p.p99_latency_us << " us";
  }
  std::cout << "\n";
  if (target > 0.0) {
    if (op.found) {
      std::cout << "Operating point: ef " << op.ef
                << " is the smallest measured width with mean recall@" << report.k
                << " >= " << target << " (" << op.recall << "; p95 " << op.p95_latency_us
                << " us on this host). ";
      if (written) {
        std::cout << "Stored as the index's search width (was " << previous_ef << ").\n";
      } else {
        std::cout << "The index searches at " << previous_ef
                  << " by default; --write stores " << op.ef << ".\n";
      }
    } else {
      std::cout << "Operating point: no measured width reached mean recall@" << report.k
                << " >= " << target << " (best " << op.best_recall
                << "). Widen --ef, or use exact search for strict requests"
                << (write ? "; nothing written" : "") << ".\n";
      if (write) return 2;
    }
  }
  return 0;
}

/// `aprn graph-quality ARENA [-k N] [--samples N] [--seed S] [--json]
/// [--graph-k N] [--top N] [--compare-max N]` (spec v1.1 "Graph quality is
/// an output", GRA-03): structure of the arena's graph, the recall and
/// Jaccard of sampled rows per stratum against exact in-corpus neighbors,
/// and the derived graph's communities and top bridge candidates against
/// an exact reconstruction (systems::compare_with_exact).
int cmd_graph_quality(int argc, char *argv[], const std::string &config_path) {
  std::string arena_path;
  std::size_t k = 10, samples = 50;
  uint64_t seed = 1;
  bool json_out = false;
  std::optional<std::size_t> graph_k;
  std::size_t top_n = 20;
  std::size_t compare_max = apeiron::systems::kDefaultCompareMaxRows;
  try {
    for (int i = 2; i < argc; ++i) {
      const std::string arg = argv[i];
      if ((arg == "-k" || arg == "--k") && i + 1 < argc) {
        k = whole_arg(arg, argv[++i], 1, kMaxCliK);
      } else if (arg == "--graph-k" && i + 1 < argc) {
        graph_k = whole_arg(arg, argv[++i], 0, kMaxCliK);
      } else if (arg == "--top" && i + 1 < argc) {
        top_n = whole_arg(arg, argv[++i], 0, UINT32_MAX);
      } else if (arg == "--compare-max" && i + 1 < argc) {
        compare_max = whole_arg(arg, argv[++i], 0, UINT32_MAX);
      } else if (arg == "--samples" && i + 1 < argc) {
        samples = whole_arg(arg, argv[++i], 0, UINT32_MAX);
      } else if (arg == "--seed" && i + 1 < argc) {
        seed = whole_arg(arg, argv[++i], 0, UINT64_MAX);
      } else if (arg == "--json") {
        json_out = true;
      } else if (arg == "--config") {
        ++i;
      } else if (arena_path.empty()) {
        arena_path = arg;
      } else {
        throw std::invalid_argument(arg);
      }
    }
  } catch (const std::exception &e) {
    std::cerr << "Error: bad argument (" << e.what() << ")\n";
    return 1;
  }
  if (arena_path.empty() || k == 0) {
    std::cerr << "Usage: aprn graph-quality ARENA [-k N] [--samples N] [--seed S] [--json] "
                 "[--graph-k N] [--top N] [--compare-max N]\n";
    return 1;
  }
  if (!graph_k) {
    // The k the derived graph was built with (ingestion's setting).
    graph_k = static_cast<std::size_t>(
        std::max(0, load_config(config_path).get<int>("ingest.graph_k", 10)));
  }
  apeiron::ArenaSession::Options opts;
  opts.read_only = true;
  auto session = apeiron::ArenaSession::open(arena_path, opts);
  if (!session) {
    std::cerr << "Error: cannot open " << arena_path << "\n";
    return 1;
  }
  // Evidence families from the lineage companion: source-family diversity
  // and family-level resampling. None known: both say unavailable.
  const auto fam = apeiron::systems::evidence_families(*session);
  const auto r = apeiron::core::graph_quality(session->graph(), session->hnsw(), k, samples, seed,
                                              fam.known > 0 ? &fam.family : nullptr);
  const auto cmp = apeiron::systems::compare_with_exact(session->graph(), session->hnsw(),
                                                        *graph_k, top_n, seed, compare_max);
  if (json_out) {
    std::string out = apeiron::core::graph_quality_json(r);
    out.pop_back();  // splice the comparison into the report object
    out += ",\"comparison\":" + apeiron::systems::graph_comparison_json(cmp) + "}";
    std::cout << out << "\n";
    return 0;
  }
  std::cout << "Graph: " << r.nodes << " nodes, " << r.logical_edges << " logical edges ("
            << r.arcs << " arcs, " << r.suppressed << " suppressed relations)\n"
            << "  density " << (r.density ? std::to_string(*r.density) : "null (" + r.density_note + ")")
            << "; " << r.components << " components, largest " << r.largest_component
            << "; isolates " << r.isolate_fraction * 100.0 << "%\n";
  std::printf("  degree min %.0f  p50 %.0f  p90 %.0f  p99 %.0f  max %.0f; top 1%% of nodes hold %.1f%% of arcs\n",
              r.degree.min, r.degree.p50, r.degree.p90, r.degree.p99, r.degree.max,
              r.top_percent_arc_share * 100.0);
  if (r.length) {
    std::printf("  edge length min %.4f  p50 %.4f  p90 %.4f  max %.4f\n", r.length->min,
                r.length->p50, r.length->p90, r.length->max);
  }
  if (r.component_size) {
    std::printf("  component size min %.0f  p50 %.0f  p90 %.0f  max %.0f\n", r.component_size->min,
                r.component_size->p50, r.component_size->p90, r.component_size->max);
  }
  std::printf("  duplicates %.2f%% of rows (%llu zero-length edges); proposals %s of edges; reciprocal "
              "neighbors %s\n",
              r.duplicate_fraction * 100.0, static_cast<unsigned long long>(r.zero_length_edges),
              r.proposal_share ? (std::to_string(*r.proposal_share * 100.0).substr(0, 5) + "%").c_str() : "n/a",
              r.reciprocal_rate
                  ? (std::to_string(*r.reciprocal_rate * 100.0).substr(0, 5) + "% of " +
                     std::to_string(r.reciprocal_pairs) + " choices").c_str()
                  : "n/a");
  if (r.families) {
    std::printf("  families: %llu distinct over %llu known rows (diversity %.4f, %llu unknown); the "
                "largest component spans %llu\n",
                static_cast<unsigned long long>(r.families->families),
                static_cast<unsigned long long>(r.families->known), r.families->diversity,
                static_cast<unsigned long long>(r.families->unknown),
                static_cast<unsigned long long>(r.families->largest_component_families));
  } else {
    std::cout << "  families: unknown (no lineage companion)\n";
  }
  std::cout << "Row quality: geometric rows against exact k=" << r.k << " (metric " << r.metric
            << ", up to " << r.per_stratum << " rows per stratum, seed " << r.seed << ")\n"
            << "  stratum          rows/population  recall  min_recall  jaccard  worst\n";
  for (const auto &s : r.strata) {
    if (s.rows == 0) {
      std::printf("  %-15s  %15s  %s\n", s.name.c_str(), "-", s.unavailable.c_str());
    } else {
      const std::string count = std::to_string(s.rows) + "/" + std::to_string(s.population);
      std::printf("  %-15s  %15s  %6.4f  %10.4f  %7.4f  node %u\n", s.name.c_str(),
                  count.c_str(), s.mean_recall, s.min_recall, s.mean_jaccard, s.worst_node);
    }
  }
  std::cout << "  family resampling: " << r.family_resampling << "\n";
  std::cout << "Against an exact reconstruction (graph k=" << cmp.graph_k << ", seed "
            << cmp.seed << "):\n";
  if (!cmp.unavailable.empty()) {
    std::cout << "  unavailable: " << cmp.unavailable << "\n";
    return 0;
  }
  std::printf("  geometric arcs: derived %llu, exact %llu\n",
              static_cast<unsigned long long>(cmp.derived_arcs),
              static_cast<unsigned long long>(cmp.exact_arcs));
  std::printf("  communities: derived %u (modularity %.4f), exact %u (modularity %.4f); "
              "NMI %.4f\n",
              cmp.derived_communities, cmp.derived_modularity, cmp.exact_communities,
              cmp.exact_modularity, cmp.nmi);
  std::printf("  bridge candidates (%s, top %zu): derived %zu, exact %zu, shared %zu",
              cmp.bridge_method.c_str(), cmp.top_n, cmp.derived_candidates,
              cmp.exact_candidates, cmp.candidate_overlap);
  if (cmp.candidate_jaccard) {
    std::printf(", Jaccard %.4f\n", *cmp.candidate_jaccard);
  } else {
    std::printf(", Jaccard null (neither graph proposes a link)\n");
  }
  if (!cmp.derived_only.empty()) {
    std::cout << "  proposed only on the derived graph:";
    for (const auto &[a, b] : cmp.derived_only) std::cout << " " << a << "-" << b;
    std::cout << "\n";
  }
  return 0;
}

int cmd_query(const std::string &arena_path, const std::string &query_path,
              int k, const std::string &config_path, bool json_out = false,
              bool exact = false) {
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

    // Search width: hnsw.ef_search from config (search-time only), but
    // never below the width stored with the index (`aprn recall --target R
    // --write` puts a measured operating point there, spec RET-02).
    auto cfg = load_config(config_path);
    const auto ef = std::max(static_cast<std::size_t>(cfg.get<int>("hnsw.ef_search", 50)),
                             static_cast<std::size_t>(idx.ef_search()));

    // --json: one object per query row (NDJSON when the file holds several
    // rows); the preamble below would break line-oriented parsing.
    if (!json_out) {
      std::cout << "Index has " << idx.node_count() << " nodes (dim="
                << idx.dim() << ")\n"
                << "SIMD backend: " << apeiron::core::simd::active_backend()
                << "\n";
    }

    for (uint32_t q = 0; q < vf.count; ++q) {
      const float *qvec = vf.data.data() + static_cast<std::size_t>(q) * vf.dim;

      auto t0 = std::chrono::steady_clock::now();
      // --exact: the brute-force reference (spec T08), same stable order.
      auto results =
          exact ? idx.exact_search(qvec, static_cast<std::size_t>(k))
                : idx.search(qvec, static_cast<std::size_t>(k), ef);
      auto t1 = std::chrono::steady_clock::now();
      double us = std::chrono::duration<double, std::micro>(t1 - t0).count();

      if (json_out) {
        apeiron::util::JsonWriter w;
        w.begin_object();
        w.key("success");
        w.value(true);
        w.key("columns");
        w.begin_array();
        w.value("entity");
        w.value("distance");
        w.end_array();
        w.key("rows");
        w.begin_array();
        for (const auto &r : results) {
          apeiron::util::JsonWriter row;
          row.begin_array();
          row.value(r.entity_id);
          row.value(r.distance);
          row.end_array();
          w.raw(row.take());
        }
        w.end_array();
        w.key("message");
        w.value("query " + std::to_string(q) + " (k=" +
               std::to_string(k) + ", " + std::to_string(static_cast<long>(us)) +
               " us)");
        w.end_object();
        std::cout << w.take() << "\n";
        continue;
      }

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

/// T2-12: `aprn export <path> [-o OUT] [--format csv|json]` — dump the
/// session graph (nodes + directed edges) as CSV or JSON. Read-only open;
/// without -o (or with `-o -`) the dump goes to stdout so it can be
/// piped; a conventional file target is `<arena>.export.csv` / `.json`.
/// (session_options_from is defined further down; forward-declared here.)
apeiron::ArenaSession::Options session_options_from(
    const confy::Config &cfg, const std::string &embed_cmd,
    bool writable = false, const std::string &embed_model = "");

/// `aprn doctor [ARENA] [--json]` (spec v1.1 OPS-02, UX-01, T22): what
/// this build is, what the host permits, the effective configuration with
/// where each value came from, and — given an arena — its format, epoch,
/// graph source and companions. Read-only; derives nothing.
/// `aprn verify FILE [--full] [--json]` (spec v1.1 STO-02): verify a format 2
/// snapshot. Lazy by default (header, directory, bounds, manifest and its
/// references); --full hashes every section and checks every record. A
/// format 1 arena is not a format 2 snapshot: it is reported, not verified.
/// Exit 0 when it verifies, 2 when it does not, 1 on usage or a file that
/// cannot be read.
int cmd_verify(int argc, char *argv[]) {
  namespace v2 = apeiron::core::v2;
  std::string path;
  bool full = false, json_out = false;
  for (int i = 2; i < argc; ++i) {
    const std::string arg = argv[i];
    if (arg == "--full") full = true;
    else if (arg == "--json") json_out = true;
    else if (arg == "--config" && i + 1 < argc) ++i;
    else if (!arg.empty() && arg[0] != '-' && path.empty()) path = arg;
    else {
      path.clear();
      break;
    }
  }
  if (path.empty()) {
    std::cerr << "Usage: aprn verify FILE [--full] [--json]\n";
    return 1;
  }
  std::error_code ec;
  if (!std::filesystem::is_regular_file(path, ec)) {
    std::cerr << "Error: cannot read " << path << "\n";
    return 1;
  }
  {
    std::ifstream in(path, std::ios::binary);
    char head[8] = {};
    in.read(head, sizeof head);
    if (!v2::has_v2_magic(std::as_bytes(std::span<const char>(head, static_cast<std::size_t>(in.gcount()))))) {
      std::cerr << path << " is not a format 2 snapshot (a format 1 arena is checked by "
                << "`aprn doctor " << path << "`)\n";
      return 2;
    }
  }
  const auto v = v2::verify_file(path, full ? v2::Level::Full : v2::Level::Lazy);
  if (json_out) {
    std::cout << v2::verification_json(v, path) << "\n";
  } else {
    std::cout << path << ": format " << v.header.major << "." << v.header.minor
              << (v.read_only ? " (newer minor: read-only)" : "") << ", generation "
              << v.header.generation << ", " << v.entries.size() << " section(s)\n"
              << (v.ok ? "verified" : "FAILED") << " (" << (full ? "full" : "lazy") << "; checked "
              << v.checked.size() << " of " << v.entries.size() << " section(s))\n";
    for (const auto &d : v.diagnostics) {
      std::cout << "  " << v2::diagnostic_kind_name(d.kind);
      if (d.section != v2::kAbsent) std::cout << " [section " << d.section << "]";
      std::cout << ": " << d.message << "\n";
    }
  }
  return v.ok ? 0 : 2;
}

/// `aprn migrate OLD --out NEW [--dry-run] [--check-source] [--recover]
/// [--json]` (spec Part 05 "Migration without guessing"). Exit 0 when the
/// migration (or the dry run) is clean, 2 when the comparison found a
/// difference (the new file is removed), 1 on usage or a failed export.
int cmd_migrate(int argc, char *argv[]) {
  std::string old_path, new_path;
  apeiron::systems::MigrateOptions o;
  bool json_out = false, bad = false;
  for (int i = 2; i < argc; ++i) {
    const std::string arg = argv[i];
    if ((arg == "--out" || arg == "-o") && i + 1 < argc) new_path = argv[++i];
    else if (arg == "--dry-run") o.dry_run = true;
    else if (arg == "--check-source") o.check_source = true;
    else if (arg == "--recover") o.recover = true;
    else if (arg == "--strict") o.strict = true;
    else if (arg == "--json") json_out = true;
    else if (arg == "--config" && i + 1 < argc) ++i;
    else if (!arg.empty() && arg[0] != '-' && old_path.empty()) old_path = arg;
    else bad = true;
  }
  if (bad || old_path.empty() || new_path.empty()) {
    std::cerr << "Usage: aprn migrate OLD --out NEW [--dry-run] [--check-source] [--recover] [--strict] [--json]\n";
    return 1;
  }
  if (!std::filesystem::exists(old_path)) {
    std::cerr << "Error: arena not found: " << old_path << "\n";
    return 1;
  }
  auto r = apeiron::systems::migrate_v2(old_path, new_path, o);
  if (!r) {
    std::cerr << "Error: " << r.error() << "\n";
    return 1;
  }
  if (json_out) {
    std::cout << apeiron::systems::migrate_json(*r, old_path, new_path, o.dry_run, o.strict) << "\n";
    return r->ok() ? 0 : 2;
  }
  const auto &x = r->exported;
  std::cout << (o.dry_run ? "Dry run: " : "") << old_path << " -> " << new_path << "\n"
            << "  Rows:      " << r->live_rows << " live, " << r->index_nodes << " index nodes; "
            << r->rows_with_text << " with text, " << r->rows_without_text << " without\n"
            << "  Intervals: " << r->intervals_checked << " recorded, " << r->intervals_mismatched
            << " not matching their text\n"
            << "  Identity:  " << x.lineage_identity << " from verified lineage, " << x.text_identity
            << " from text alone\n"
            << "  Profile:   " << x.profile_id << " (" << x.dimension << ", " << x.metric << "), model "
            << x.model << "\n";
  if (o.check_source || o.recover) {
    std::cout << "  Source:    " << x.source_matches << " match, " << x.source_differs << " differ, "
              << x.source_changed << " changed, " << x.source_missing << " missing, "
              << x.source_unchecked << " unchecked; " << x.recovered << " recovered\n";
  }
  std::cout << "  Unavailable in format 2:";
  if (r->unavailable.empty()) std::cout << " none";
  for (std::size_t i = 0; i < r->unavailable.size(); ++i)
    std::cout << (i ? ", " : " ") << r->unavailable[i];
  std::cout << "\n";
  if (o.strict && !r->ok()) {
    std::cout << "REFUSED (--strict); nothing written, " << old_path << " unchanged\n";
    for (const auto &p : r->problems) std::cout << "  " << p << "\n";
    return 2;
  }
  if (o.dry_run) {
    std::cout << "  Image:     " << x.bytes << " bytes, verified in memory; nothing written\n";
    return 0;
  }
  std::cout << "  Compared:  " << r->rows_compared << " rows (" << r->text_mismatches << " text, "
            << r->vector_mismatches << " vector differences), " << r->topk_queries << " exact top-k ("
            << r->topk_mismatches << " differ)\n";
  if (!r->ok()) {
    std::cout << "FAILED; " << new_path << " removed, " << old_path << " unchanged\n";
    for (const auto &p : r->problems) std::cout << "  " << p << "\n";
    return 2;
  }
  std::cout << "Migrated; " << old_path << " unchanged\n";
  return 0;
}

/// `aprn collection SUBCOMMAND DIR ...` (spec Part 05 STO-03): a local
/// collection of format 2 generations.
///   init DIR
///   publish DIR FILE --op ID [--expect GEN|--expect-empty]
///   status DIR [--json]
///   verify DIR [--full] [--generation GEN]
///   export DIR --out FILE [--generation GEN|--branch NAME]
///   branch DIR NAME [GEN]          (GEN defaults to CURRENT)
///   gc DIR [--retain N]
/// Exit 0 on success, 2 when verification fails, a commit is uncertain or
/// a publication conflicts, 1 on usage and other errors.
int cmd_collection(int argc, char *argv[]) {
  namespace v2 = apeiron::core::v2;
  const auto usage = [] {
    std::cerr << "Usage: aprn collection init DIR\n"
                 "       aprn collection publish DIR FILE --op ID [--expect GEN | --expect-empty]\n"
                 "       aprn collection status DIR [--op ID] [--json]\n"
                 "       aprn collection verify DIR [--full] [--generation GEN]\n"
                 "       aprn collection export DIR --out FILE [--generation GEN | --branch NAME]\n"
                 "       aprn collection branch DIR NAME [GEN]\n"
                 "       aprn collection gc DIR [--retain N]\n";
    return 1;
  };
  if (argc < 4) return usage();
  const std::string sub = argv[2], dir = argv[3];
  std::vector<std::string> pos;
  std::string op, expect, out, generation, branch;
  bool expect_given = false, json_out = false, full = false;
  std::size_t retain = 2;
  for (int i = 4; i < argc; ++i) {
    const std::string a = argv[i];
    if (a == "--op" && i + 1 < argc) op = argv[++i];
    else if (a == "--expect" && i + 1 < argc) { expect = argv[++i]; expect_given = true; }
    else if (a == "--expect-empty") { expect.clear(); expect_given = true; }
    else if ((a == "--out" || a == "-o") && i + 1 < argc) out = argv[++i];
    else if (a == "--generation" && i + 1 < argc) generation = argv[++i];
    else if (a == "--branch" && i + 1 < argc) branch = argv[++i];
    else if (a == "--retain" && i + 1 < argc) {
      try { retain = static_cast<std::size_t>(whole_arg(a, argv[++i], 0, UINT32_MAX)); } catch (...) { return usage(); }
    }
    else if (a == "--json") json_out = true;
    else if (a == "--full") full = true;
    else if (a == "--config" && i + 1 < argc) ++i;
    else if (!a.empty() && a[0] != '-') pos.push_back(a);
    else return usage();
  }
  const auto fail = [](const std::string &why) {
    std::cerr << "Error: " << why << "\n";
    return 1;
  };

  if (sub == "init") {
    if (!pos.empty()) return usage();
    auto c = v2::Collection::create(dir);
    if (!c) return fail(c.error());
    std::cout << "Created collection " << dir << "\n";
    return 0;
  }
  auto c = v2::Collection::open(dir);
  if (!c) return fail(c.error());
  // The generation a command reads: --generation, --branch, else CURRENT.
  const auto pick = [&]() -> std::expected<std::string, std::string> {
    if (!generation.empty()) return generation;
    if (!branch.empty()) {
      for (const auto &[name, id] : c->branches())
        if (name == branch) return id;
      return std::unexpected("no branch " + branch);
    }
    auto cur = c->current();
    if (!cur) {
      std::string why = cur.error();
      if (auto prev = c->previous(); prev && *prev)
        why += "; the recovery point is generation " + (*prev)->generation +
               " (read it with --generation)";
      return std::unexpected(why);
    }
    if (!*cur) return std::unexpected("the collection is empty");
    return (*cur)->generation;
  };

  if (sub == "publish") {
    if (pos.size() != 1 || op.empty()) return usage();
    std::ifstream in(pos[0], std::ios::binary);
    if (!in) return fail("cannot read " + pos[0]);
    std::vector<char> raw((std::istreambuf_iterator<char>(in)), {});
    const auto bytes = std::as_bytes(std::span<const char>(raw));
    auto r = c->publish(bytes, op, expect_given ? std::optional<std::string>(expect) : std::nullopt);
    if (!r) {
      std::cerr << "Error: " << r.error() << "\n";
      return r.error().find("expected parent") != std::string::npos ||
                     r.error().find("with different content") != std::string::npos
                 ? 2 : 1;
    }
    std::cout << v2::publish_outcome_name(r->outcome) << ": generation " << r->current.ordinal << " "
              << r->current.generation << " (operation " << r->current.operation << "; "
              << r->objects_written << " objects written, " << r->objects_reused << " reused";
    if (r->objects_repaired) std::cout << ", " << r->objects_repaired << " repaired";
    std::cout << ")\n";
    if (r->outcome == v2::PublishOutcome::CommitUnknown) {
      std::cout << "The final directory sync failed: run `aprn collection status " << dir
                << "` and resolve operation " << op << " before retrying\n";
      return 2;
    }
    return 0;
  }
  if (sub == "status") {
    if (!pos.empty()) return usage();
    auto cur = c->current();
    auto prev = c->previous();
    const auto hist = c->history();
    const auto br = c->branches();
    const auto leases = c->leases();
    // --op: settle an uncertain publication against the verified root.
    std::optional<std::expected<std::optional<v2::Descriptor>, std::string>> resolved;
    if (!op.empty()) resolved = c->resolve(op);
    if (json_out) {
      apeiron::util::JsonWriter w;
      w.begin_object();
      w.key("schema"); w.value("aprn.collection-status/1");
      w.key("path"); w.value(dir);
      w.key("current_ok"); w.value(cur.has_value());
      if (!cur) { w.key("current_error"); w.value(cur.error()); }
      w.key("history");
      w.begin_array();
      for (const auto &d : hist) {
        apeiron::util::JsonWriter row;
        row.begin_object();
        row.key("ordinal"); row.value(d.ordinal);
        row.key("generation"); row.value(d.generation);
        row.key("operation"); row.value(d.operation);
        row.end_object();
        w.raw(row.take());
      }
      w.end_array();
      w.key("recovery_point");
      if (prev && *prev) w.value((*prev)->generation); else w.null_value();
      w.key("branches");
      w.begin_object();
      for (const auto &[name, id] : br) { w.key(name); w.value(id); }
      w.end_object();
      w.key("leases");
      w.begin_array();
      for (const auto &l : leases) {
        apeiron::util::JsonWriter row;
        row.begin_object();
        row.key("generation"); row.value(l.generation);
        row.key("pid");
        if (l.pid) row.value(*l.pid); else row.null_value();
        row.key("held"); row.value(l.held);
        row.end_object();
        w.raw(row.take());
      }
      w.end_array();
      if (resolved) {
        w.key("operation");
        w.begin_object();
        w.key("id"); w.value(op);
        if (!*resolved) {
          w.key("error"); w.value(resolved->error());
        } else if (**resolved) {
          w.key("published"); w.value(true);
          w.key("generation"); w.value((**resolved)->generation);
          w.key("ordinal"); w.value((**resolved)->ordinal);
        } else {
          w.key("published"); w.value(false);
        }
        w.end_object();
      }
      w.end_object();
      std::cout << w.take() << "\n";
      return cur ? 0 : 2;
    }
    std::cout << "Collection " << dir << "\n";
    if (!cur) {
      std::cout << "  CURRENT does not verify: " << cur.error() << "\n";
      if (prev && *prev) std::cout << "  Recovery point: generation " << (*prev)->ordinal << " " << (*prev)->generation << "\n";
      return 2;
    }
    if (!*cur) {
      std::cout << "  Empty\n";
      return 0;
    }
    for (const auto &d : hist)
      std::cout << "  " << (d.generation == (*cur)->generation ? "CURRENT " : "        ") << d.ordinal << " "
                << d.generation << " (" << d.operation << ")\n";
    if (prev && *prev) std::cout << "  Recovery point: generation " << (*prev)->ordinal << "\n";
    for (const auto &[name, id] : br) std::cout << "  Branch " << name << " -> " << id << "\n";
    for (const auto &l : leases)
      std::cout << "  Lease " << l.generation << " (pid " << (l.pid ? std::to_string(*l.pid) : "?") << "): "
                << (l.held ? "held by a live reader" : "stale; gc removes it") << "\n";
    if (resolved) {
      if (!*resolved)
        std::cout << "  Operation " << op << ": cannot resolve: " << resolved->error() << "\n";
      else if (**resolved)
        std::cout << "  Operation " << op << ": published as generation " << (**resolved)->ordinal << " "
                  << (**resolved)->generation << "; it is already published\n";
      else
        std::cout << "  Operation " << op << ": not published; retrying is safe\n";
    }
    return 0;
  }
  if (sub == "verify") {
    if (!pos.empty()) return usage();
    auto id = pick();
    if (!id) {
      std::cerr << "Error: " << id.error() << "\n";
      return 2;
    }
    auto snap = c->open_generation(*id, full ? v2::Level::Full : v2::Level::Lazy);
    if (!snap) {
      std::cout << "FAILED: " << snap.error() << "\n";
      if (auto prev = c->previous(); prev && *prev && (*prev)->generation != *id)
        std::cout << "  The recovery point, generation " << (*prev)->generation
                  << ", can be read with --generation\n";
      return 2;
    }
    std::cout << "verified generation " << snap->verification().header.generation << " " << *id << " ("
              << (full ? "full" : "lazy") << "; " << snap->rows() << " rows, "
              << snap->verification().entries.size() << " sections)\n";
    return 0;
  }
  if (sub == "export") {
    if (!pos.empty() || out.empty()) return usage();
    auto id = pick();
    if (!id) return fail(id.error());
    auto image = c->assemble(*id, v2::Level::Full);
    if (!image) return fail(image.error());
    if (auto why = apeiron::core::publish_atomically(out, *image, apeiron::core::PublishMode::NoReplace))
      return fail(*why);
    std::cout << "Exported generation " << *id << " to " << out << " (" << image->size() << " bytes)\n";
    return 0;
  }
  if (sub == "branch") {
    if (pos.empty() || pos.size() > 2) return usage();
    std::string id;
    if (pos.size() == 2) {
      id = pos[1];
    } else {
      auto cur = pick();
      if (!cur) return fail(cur.error());
      id = *cur;
    }
    if (auto r = c->set_branch(pos[0], id); !r) return fail(r.error());
    std::cout << "Branch " << pos[0] << " -> " << id << "\n";
    return 0;
  }
  if (sub == "gc") {
    if (!pos.empty()) return usage();
    auto r = c->collect(retain);
    if (!r) return fail(r.error());
    std::cout << "Kept " << r->kept.size() << " generation(s)";
    if (!r->pinned.empty()) std::cout << " (" << r->pinned.size() << " pinned by a live reader)";
    std::cout << "; removed " << r->generations_removed << " generation(s), " << r->objects_removed
              << " object(s), " << r->leases_removed << " stale lease(s), " << r->staging_removed
              << " staging file(s)\n";
    return 0;
  }
  return usage();
}

/// `aprn compact SRC DST [--json]` (spec ING-04 "Repair gaps", T16):
/// copy SRC's live rows densely into the new arena DST, rebuild its index
/// with the configured recipe, restore curated relations and fields, and
/// write the old-to-new map beside DST. SRC is never written.
int cmd_compact(int argc, char *argv[], const std::string &config_path) {
  std::vector<std::string> positional;
  bool json_out = false;
  for (int i = 2; i < argc; ++i) {
    const std::string arg = argv[i];
    if (arg == "--json") {
      json_out = true;
    } else if (arg == "--config" && i + 1 < argc) {
      ++i;
    } else if (!arg.empty() && arg[0] != '-') {
      positional.push_back(arg);
    } else {
      positional.clear();
      break;
    }
  }
  if (positional.size() != 2) {
    std::cerr << "Usage: aprn compact SOURCE DESTINATION [--json] [--config FILE]\n";
    return 1;
  }
  auto cfg = load_config(config_path);
  apeiron::systems::IngestConfig icfg;
  icfg.graph_k = static_cast<uint32_t>(std::max(0, cfg.get<int>("ingest.graph_k", 10)));
  icfg.threads = static_cast<uint32_t>(std::max(1, cfg.get<int>("ingest.threads", 1)));
  icfg.hnsw.M = static_cast<uint16_t>(cfg.get<int>("hnsw.M", 16));
  icfg.hnsw.ef_construction = static_cast<uint16_t>(cfg.get<int>("hnsw.ef_construction", 200));
  icfg.hnsw.max_layers = static_cast<uint8_t>(cfg.get<int>("hnsw.max_layers", 6));
  icfg.hnsw.seed = static_cast<uint64_t>(cfg.get<int64_t>("hnsw.seed", 42));
  if (!hnsw_config_ok(icfg.hnsw, apply_hnsw_selection(cfg, icfg.hnsw))) return 1;

  auto report = apeiron::systems::compact_arena(positional[0], positional[1], icfg);
  if (!report) {
    std::cerr << "Error: " << report.error() << "\n";
    return 1;
  }
  const auto map_path = apeiron::systems::compact_map_path(positional[1]).string();
  if (json_out) {
    apeiron::util::JsonWriter w;
    w.begin_object();
    w.key("source"); w.value(positional[0]);
    w.key("destination"); w.value(positional[1]);
    w.key("rows"); w.value(static_cast<uint64_t>(report->rows.size()));
    w.key("gaps"); w.value(report->gaps);
    w.key("relations_restored"); w.value(report->relations_restored);
    w.key("assertions_copied"); w.value(report->assertions_copied);
    w.key("proposal_sets_left"); w.value(report->proposal_sets_left);
    w.key("decisions_left"); w.value(report->decisions_left);
    w.key("relations_rederived"); w.value(report->relations_rederived);
    w.key("tags_restored"); w.value(report->tags_restored);
    w.key("notes_restored"); w.value(report->notes_restored);
    w.key("producer"); w.value(report->producer);
    w.key("model"); w.value(report->model);
    w.key("map"); w.value(map_path);
    w.end_object();
    std::cout << w.take() << "\n";
  } else {
    std::cout << "Compacted " << report->rows.size() << " live rows (" << report->gaps
              << " gap(s) closed) into " << positional[1] << "\n"
              << "  Curated relations restored: " << report->relations_restored << "\n"
              << "  Assertions copied:          " << report->assertions_copied << "\n"
              << (report->proposal_sets_left == 0
                      ? std::string()
                      : "  Proposal sets left behind:  " +
                            std::to_string(report->proposal_sets_left) + " (" +
                            std::to_string(report->decisions_left) +
                            " decisions; they read the source's evidence, propose again)\n")
              << "  Derived relations rebuilt:  " << report->relations_rederived
              << " in the source (recomputed from the rows, not copied)\n"
              << "  Tags restored:  " << report->tags_restored << " rows\n"
              << "  Notes restored: " << report->notes_restored << "\n"
              << "  Profile:        " << report->producer
              << (report->model.empty() ? "" : " / " + report->model) << "\n"
              << "  Old-to-new map: " << map_path << "\n";
  }
  return 0;
}

int cmd_doctor(int argc, char *argv[], const std::string &config_path) {
  std::string arena_path;
  bool json_out = false;
  for (int i = 2; i < argc; ++i) {
    const std::string arg = argv[i];
    if (arg == "--json") {
      json_out = true;
    } else if (arg == "--config" && i + 1 < argc) {
      ++i;
    } else if (arena_path.empty() && !arg.empty() && arg[0] != '-') {
      arena_path = arg;
    } else {
      std::cerr << "Usage: aprn doctor [ARENA] [--json] [--config FILE]\n";
      return 1;
    }
  }

  const auto &build = apeiron::build_info();
#if defined(APEIRON_HAS_TUI)
  const bool tui = true;
#else
  const bool tui = false;
#endif
  const confy::Config cfg = load_config(config_path);
  const std::string config_file = find_config_path(config_path);
  const bool have_file =
      !config_file.empty() && std::filesystem::exists(config_file);
  confy::Value file_values = confy::Value::object();
  if (have_file) {
    try {
      file_values = confy::load_config_file(config_file);
    } catch (const std::exception &) {
      // check_config_file already refused unreadable files before dispatch.
    }
  }

  // Effective configuration: every registry key, its value and its source.
  struct Setting {
    std::string key, value, source;
  };
  std::vector<Setting> settings;
  for (const auto key_view : apeiron::known_config_keys()) {
    const std::string key(key_view);
    std::string env = "APRN_" + key;
    for (auto &c : env) {
      c = (c == '.') ? '_'
                     : static_cast<char>(std::toupper(static_cast<unsigned char>(c)));
    }
    std::string source = "default";
    if (std::getenv(env.c_str()) != nullptr) {
      source = "env " + env;
    } else {
      const auto dot = key.find('.');
      const auto section = key.substr(0, dot);
      const auto leaf = key.substr(dot + 1);
      if (file_values.is_object() && file_values.contains(section) &&
          file_values[section].is_object() &&
          file_values[section].contains(leaf)) {
        source = "file";
      }
    }
    std::string value = "(unset)";
    if (cfg.contains(key)) {
      value = cfg.get(key).dump();
    } else if (source == "default") {
      source = "unset";
    }
    settings.push_back({key, value, source});
  }

  // Host: may this process listen on a local socket? (T22: socket-denied
  // and socket-enabled hosts are told apart; a disabled feature is not an
  // unsupported one.)
  const std::string socket_problem = apeiron::probe_local_socket();
  const bool ipc_configured = cfg.contains("ipc.enabled") &&
                              cfg.get("ipc.enabled").is_boolean() &&
                              cfg.get("ipc.enabled").get<bool>();

  // Arena (optional): never derives the graph, never writes.
  struct ArenaFacts {
    bool present = false;
    std::string error;
    uint32_t format_version = 0;
    uint64_t epoch = 0;
    uint32_t dim = 0;
    uint64_t live = 0, capacity = 0;
    uint32_t index_nodes = 0, dead_index_nodes = 0;
    std::string graph_source, graph_detail;
    bool graph_built = false;
    bool lineage = false, provenance = false;
    uint64_t lineage_bytes = 0, provenance_lines = 0;
    uint64_t lineage_bound = 0;  // superblock lineage_digest (0 = unbound)
    std::string arena_id;        // superblock arena_id (empty = unassigned, legacy)
    std::string lineage_binding = "unbound";  // bound | mismatch | unbound
    // GRA-04 assertion companion: absent | ok | unusable (+ why), counts
    std::string assertions = "absent";
    std::string assertions_error;
    uint64_t assertions_total = 0, assertions_active = 0, assertion_issues = 0;
    // Part 10 proposal store: absent | ok | unusable (+ why), counts
    std::string proposals = "absent";
    std::string proposals_error;
    uint64_t proposal_sets = 0, proposals_total = 0, proposals_accepted = 0,
             proposals_in_review = 0, proposal_root_issues = 0;
    // T16 write journal: "none", "in_progress" (a writer holds the lock)
    // or "unfinished" (an interrupted write a writable open rolls back).
    std::string write_journal = "none";
  } arena;
  if (!arena_path.empty()) {
    arena.present = true;
    if (apeiron::core::write_journal_pending(arena_path)) {
      arena.write_journal = apeiron::core::writer_lock_held(arena_path) ? "in_progress" : "unfinished";
    }
    if (!std::filesystem::exists(arena_path)) {
      arena.error = "arena not found";
    } else {
      auto opts = session_options_from(cfg, "", /*writable=*/false);
      auto session = apeiron::ArenaSession::open(arena_path, opts);
      if (!session) {
        // No session (no entities or no index yet): the file-level facts
        // still come straight from the superblock, read-only.
        try {
          apeiron::core::ArenaOptions aopts;
          aopts.path = arena_path;
          aopts.create_if_missing = false;
          aopts.read_only = true;
          apeiron::core::HyperArena raw(aopts);
          const auto &sb = raw.superblock();
          arena.format_version = sb.version;
          arena.epoch = sb.sb_epoch;
          arena.lineage_bound = sb.lineage_digest;
          arena.arena_id = apeiron::core::arena_id_hex(sb);
          arena.dim = sb.embedding_dim;
          arena.live = sb.entity_count;
          arena.capacity = sb.entity_capacity;
          arena.graph_source = "none";
          arena.graph_detail = "no session: the arena has no indexed entities";
        } catch (const std::exception &e) {
          arena.error = std::string("cannot open: ") + e.what();
        }
      } else {
        const auto &sb = session->arena().superblock();
        arena.format_version = sb.version;
        arena.epoch = sb.sb_epoch;
        arena.lineage_bound = sb.lineage_digest;
        arena.arena_id = apeiron::core::arena_id_hex(sb);
        arena.dim = session->embed_dim();
        arena.live = sb.entity_count;
        arena.capacity = sb.entity_capacity;
        const auto &idx = session->hnsw();
        arena.index_nodes = idx.node_count();
        for (uint32_t n = 0; n < idx.node_count(); ++n) {
          if (!idx.node_eligible(n)) ++arena.dead_index_nodes;
        }
        arena.graph_source =
            apeiron::ArenaSession::graph_source_name(session->graph_source());
        arena.graph_detail = session->graph_source_detail();
        arena.graph_built = !session->graph_deferred();
        if (std::filesystem::exists(apeiron::systems::AssertionLedger::path_for(arena_path))) {
          auto led = apeiron::systems::load_assertions(*session);
          if (!led) {
            arena.assertions = "unusable";
            arena.assertions_error = led.error();
          } else {
            arena.assertions = "ok";
            arena.assertions_total = led->all().size();
            arena.assertions_active = led->active_count();
            const auto &g = session->committed_graph() ? *session->committed_graph()
                                                       : session->graph();
            arena.assertion_issues =
                led->check(g, apeiron::systems::session_incarnations(*session),
                           [&](apeiron::EntityId e) { return session->node_of(e); })
                    .size();
          }
        }
        if (std::filesystem::exists(apeiron::systems::ProposalStore::path_for(arena_path))) {
          auto store = apeiron::systems::load_proposals(*session);
          if (!store) {
            arena.proposals = "unusable";
            arena.proposals_error = store.error();
          } else {
            arena.proposals = "ok";
            const std::string now = apeiron::systems::utc_now();
            arena.proposal_sets = store->sets().size();
            for (const auto &set : store->sets()) {
              for (const auto &p : set.proposals) {
                ++arena.proposals_total;
                const auto st = store->effective_state(p, now);
                if (st == apeiron::systems::ProposalState::Accepted) ++arena.proposals_accepted;
                if (st == apeiron::systems::ProposalState::InReview) ++arena.proposals_in_review;
              }
            }
            if (auto issues = apeiron::systems::reconcile(*session, false, now))
              arena.proposal_root_issues = issues->size();
          }
        }
      }
      if (arena.error.empty()) {
        std::error_code ec;
        const auto lineage = apeiron::systems::lineage_path(arena_path);
        arena.lineage = std::filesystem::exists(lineage, ec);
        if (arena.lineage) arena.lineage_bytes = std::filesystem::file_size(lineage, ec);
        if (arena.lineage_bound != 0) {
          arena.lineage_binding =
              apeiron::systems::ledger_digest(arena_path) == arena.lineage_bound ? "bound"
                                                                                 : "mismatch";
        }
        const std::string log = arena_path + ".log";
        arena.provenance = std::filesystem::exists(log, ec);
        if (arena.provenance) {
          std::ifstream in(log);
          for (std::string line; std::getline(in, line);) ++arena.provenance_lines;
        }
      }
    }
  }

  if (json_out) {
    apeiron::util::JsonWriter w;
    w.begin_object();
    w.key("build");
    w.begin_object();
    w.key("version");    w.value(build.version);
    w.key("revision");   w.value(build.revision);
    w.key("build_type"); w.value(build.build_type);
    w.key("compiler");   w.value(build.compiler);
    w.key("arch");       w.value(build.arch);
    w.key("simd_compiled");
    w.begin_array();
    for (const auto &s : build.simd_compiled) w.value(s);
    w.end_array();
    w.key("simd_selected"); w.value(build.simd_selected);
    w.key("tui");        w.value(tui);
    w.key("viz");        w.value(build.viz);
    w.key("plugins");    w.value(build.plugins);
    w.key("cql_dialect"); w.value(build.cql_dialect);
    w.key("arena_format"); w.value(apeiron::kArenaVersionMax);
    w.end_object();
    w.key("ipc");
    w.begin_object();
    w.key("transport");  w.value(build.ipc_transport);
    w.key("configured"); w.value(ipc_configured);
    w.key("permitted");  w.value(socket_problem.empty());
    w.key("detail");     w.value(socket_problem);
    w.end_object();
    w.key("config");
    w.begin_object();
    w.key("file");
    if (have_file) {
      w.value(config_file);
    } else {
      w.raw("null");
    }
    w.key("settings");
    w.begin_array();
    for (const auto &s : settings) {
      w.begin_object();
      w.key("key");    w.value(s.key);
      w.key("value");  w.raw(s.value == "(unset)" ? "null" : s.value);
      w.key("source"); w.value(s.source);
      w.end_object();
    }
    w.end_array();
    w.end_object();
    if (arena.present) {
      w.key("arena");
      w.begin_object();
      w.key("path"); w.value(arena_path);
      w.key("write_journal"); w.value(arena.write_journal);
      if (!arena.error.empty()) {
        w.key("error"); w.value(arena.error);
      } else {
        w.key("format_version");   w.value(arena.format_version);
        w.key("epoch");            w.value(arena.epoch);
        w.key("dimension");        w.value(arena.dim);
        w.key("live_entities");    w.value(arena.live);
        w.key("entity_capacity");  w.value(arena.capacity);
        w.key("index_nodes");      w.value(arena.index_nodes);
        w.key("dead_index_nodes"); w.value(arena.dead_index_nodes);
        w.key("graph_source");     w.value(arena.graph_source);
        w.key("graph_detail");     w.value(arena.graph_detail);
        w.key("graph_built");      w.value(arena.graph_built);
        w.key("lineage_companion"); w.value(arena.lineage);
        w.key("lineage_bytes");    w.value(arena.lineage_bytes);
        w.key("lineage_binding");  w.value(arena.lineage_binding);
        w.key("arena_id");         w.value(arena.arena_id);
        w.key("assertions");       w.value(arena.assertions);
        if (!arena.assertions_error.empty()) {
          w.key("assertions_error"); w.value(arena.assertions_error);
        }
        w.key("assertions_total");  w.value(arena.assertions_total);
        w.key("assertions_active"); w.value(arena.assertions_active);
        w.key("assertion_issues");  w.value(arena.assertion_issues);
        w.key("proposals");        w.value(arena.proposals);
        if (!arena.proposals_error.empty()) {
          w.key("proposals_error"); w.value(arena.proposals_error);
        }
        w.key("proposal_sets");     w.value(arena.proposal_sets);
        w.key("proposals_total");   w.value(arena.proposals_total);
        w.key("proposals_accepted"); w.value(arena.proposals_accepted);
        w.key("proposals_in_review"); w.value(arena.proposals_in_review);
        w.key("proposal_root_issues"); w.value(arena.proposal_root_issues);
        w.key("provenance_log");   w.value(arena.provenance);
        w.key("provenance_lines"); w.value(arena.provenance_lines);
      }
      w.end_object();
    }
    w.end_object();
    std::cout << w.take() << "\n";
    return arena.error.empty() ? 0 : 1;
  }

  std::cout << "Build\n"
            << "  aprn " << build.version << " (" << build.revision << ", "
            << build.build_type << ", " << build.compiler << ", " << build.arch
            << ")\n  SIMD: compiled";
  for (const auto &s : build.simd_compiled) std::cout << " " << s;
  std::cout << "; selected " << build.simd_selected << "\n"
            << "  Optional parts: tui " << (tui ? "yes" : "no") << ", viz "
            << (build.viz ? "yes" : "no") << ", plugins "
            << (build.plugins ? "yes" : "no") << "\n"
            << "  Formats: arena v" << apeiron::kArenaVersion << "-"
            << apeiron::kArenaVersionMax << ", "
            << build.cql_dialect << "\n"
            << "Live IPC\n"
            << "  Transport: " << build.ipc_transport
            << " (compiled)\n  Configured: "
            << (ipc_configured ? "enabled" : "disabled (ipc.enabled = false)")
            << "\n  Host: "
            << (socket_problem.empty()
                    ? "permits a local socket"
                    : "denies a local socket (" + socket_problem +
                          "); file analysis still works")
            << "\nConfiguration\n  File: "
            << (have_file ? config_file : std::string("none (defaults)"))
            << "\n";
  std::size_t from_file = 0, from_default = 0;
  for (const auto &s : settings) {
    if (s.source == "file") {
      ++from_file;
    } else if (s.source == "default") {
      ++from_default;
    } else {
      std::cout << "  " << s.key << " = " << s.value << "  [" << s.source
                << "]\n";
    }
  }
  std::cout << "  " << from_file << " key(s) from the file, " << from_default
            << " at built-in defaults (--json lists every key and source)\n";
  if (arena.present) {
    std::cout << "Arena " << arena_path << "\n";
    if (arena.write_journal == "unfinished") {
      std::cout << "  Write journal: an interrupted write left "
                << apeiron::core::WriteJournal::path_for(arena_path).string()
                << "; opening the arena writable (any write command) rolls it back\n";
    } else if (arena.write_journal == "in_progress") {
      std::cout << "  Write journal: a writer is changing the arena now\n";
    }
    if (!arena.error.empty()) {
      std::cout << "  " << arena.error << "\n";
      return 1;
    }
    std::cout << "  Format v" << arena.format_version << ", epoch "
              << arena.epoch << ", dimension " << arena.dim << "\n"
              << "  Identity: "
              << (arena.arena_id.empty() ? std::string("unassigned (legacy; a writable open assigns one)")
                                         : arena.arena_id)
              << "\n"
              << "  Entities: " << arena.live << " live of " << arena.capacity
              << "; index nodes " << arena.index_nodes << " ("
              << arena.dead_index_nodes << " retired)\n"
              << "  Graph: " << arena.graph_source << " — "
              << arena.graph_detail
              << (!arena.graph_built && arena.graph_source == "derived" ? " (not built)" : "") << "\n"
              << "  Lineage companion: "
              << (arena.lineage
                      ? std::to_string(arena.lineage_bytes) + " bytes"
                      : std::string("absent"))
              << (arena.lineage_binding == "bound"
                      ? ", bound to this arena"
                      : arena.lineage_binding == "mismatch"
                            ? ", DOES NOT MATCH the ledger this arena recorded (appends "
                              "are refused as unknown lineage)"
                            : ", not bound (no run recorded by this build)")
              << "\n  Assertions: "
              << (arena.assertions == "absent"
                      ? std::string("no companion (no link recorded)")
                      : arena.assertions == "unusable"
                            ? "UNUSABLE: " + arena.assertions_error +
                                  " (relation edits are refused until it is repaired)"
                            : std::to_string(arena.assertions_active) + " active of " +
                                  std::to_string(arena.assertions_total) +
                                  (arena.assertion_issues == 0
                                       ? std::string(", consistent with the graph")
                                       : ", " + std::to_string(arena.assertion_issues) +
                                             " disagree with the graph (aprn relations "
                                             "shows them)"))
              << "\n  Proposals: "
              << (arena.proposals == "absent"
                      ? std::string("none recorded")
                      : arena.proposals == "unusable"
                            ? "UNUSABLE: " + arena.proposals_error
                            : std::to_string(arena.proposals_total) + " in " +
                                  std::to_string(arena.proposal_sets) + " set(s), " +
                                  std::to_string(arena.proposals_in_review) + " in review, " +
                                  std::to_string(arena.proposals_accepted) + " accepted" +
                                  (arena.proposal_root_issues == 0
                                       ? std::string()
                                       : ", " + std::to_string(arena.proposal_root_issues) +
                                             " accepted without their roots (aprn proposals "
                                             "--check)"))
              << "\n  Provenance log: "
              << (arena.provenance
                      ? std::to_string(arena.provenance_lines) + " lines"
                      : std::string("absent"))
              << "\n";
  }
  return 0;
}

/// `aprn graph info ARENA [--json]` and `aprn graph build ARENA
/// [--neighbors K]` (spec S1-12, STO-04): inspect the stored projection
/// without deriving anything, and materialize a derived k-NN projection
/// into the arena's edge store only on this explicit request.
int cmd_graph(int argc, char *argv[], const std::string &config_path) {
  const auto usage = [] {
    std::cerr << "Usage: aprn graph info ARENA [--json]\n"
                 "       aprn graph build ARENA [--neighbors K]\n"
                 "       aprn graph build ARENA --name NAME [--projection union|mutual|directed|radius] "
                 "[--radius R] [--kernel inverse|density] [--self exclude|window] [--neighbors K] [--json]\n"
                 "             [--repair EF [--repair-below R] [--repair-sample M]]\n";
    return 1;
  };
  if (argc < 4) return usage();
  const std::string action = argv[2];
  const std::string arena_path = argv[3];
  bool json_out = false;
  int neighbors = 0;
  std::string name, recipe_name, kernel_name, self_name;
  long repair_ef = -1, repair_sample = -1;
  double repair_below = -1.0;
  std::string radius_text;
  try {
  for (int i = 4; i < argc; ++i) {
    const std::string arg = argv[i];
    if (arg == "--json") {
      json_out = true;
    } else if (arg == "--name" && i + 1 < argc) {
      name = argv[++i];
    } else if (arg == "--projection" && i + 1 < argc) {
      recipe_name = argv[++i];
    } else if (arg == "--kernel" && i + 1 < argc) {
      kernel_name = argv[++i];
    } else if (arg == "--self" && i + 1 < argc) {
      self_name = argv[++i];
    } else if (arg == "--radius" && i + 1 < argc) {
      radius_text = argv[++i];
    } else if (arg == "--repair" && i + 1 < argc) {
      repair_ef = static_cast<long>(whole_arg(arg, argv[++i], 1, 65535));
    } else if (arg == "--repair-below" && i + 1 < argc) {
      repair_below = real_arg(arg, argv[++i], 0.0, 1.0, /*lo_open=*/true);
    } else if (arg == "--repair-sample" && i + 1 < argc) {
      repair_sample = static_cast<long>(whole_arg(arg, argv[++i], 1, 1000000));
    } else if (arg == "--neighbors" && i + 1 < argc) {
      neighbors = static_cast<int>(whole_arg(arg, argv[++i], 1, kMaxCliK));
    } else if (arg == "--config" && i + 1 < argc) {
      ++i;
    } else {
      std::cerr << "Error: unknown graph option: " << arg << "\n";
      return usage();
    }
  }
  } catch (const std::invalid_argument &e) {
    std::cerr << "Error: " << e.what() << "\n";
    return 2;
  }
  if (action != "info" && action != "build") return usage();
  if (!std::filesystem::exists(arena_path)) {
    std::cerr << "Error: arena not found: " << arena_path << "\n";
    return 1;
  }
  const confy::Config cfg = load_config(config_path);
  if ((!name.empty() || !recipe_name.empty() || !kernel_name.empty() || !self_name.empty() ||
       !radius_text.empty()) && action != "build")
    return usage();
  if (!self_name.empty() && name.empty()) {
    std::cerr << "Error: --self sets how a named projection counts its choices: add --name NAME\n";
    return 2;
  }
  if (!recipe_name.empty() && name.empty()) {
    std::cerr << "Error: --projection names the recipe of a named projection: add --name NAME\n";
    return 2;
  }
  if (!radius_text.empty() && name.empty()) {
    std::cerr << "Error: --radius is the reach of a named radius projection: add --name NAME\n";
    return 2;
  }
  if (!kernel_name.empty() && name.empty()) {
    std::cerr << "Error: --kernel names the affinity of a named projection: add --name NAME\n";
    return 2;
  }
  const bool repairing = repair_ef != -1 || repair_below != -1.0 || repair_sample != -1;
  if (repairing && action != "build") return usage();
  if (repairing && name.empty()) {
    std::cerr << "Error: --repair rebuilds rows of a named projection: add --name NAME\n";
    return 2;
  }
  if (repairing && repair_ef == -1) {
    std::cerr << "Error: --repair-below and --repair-sample need --repair EF\n";
    return 2;
  }
  if (repairing && (repair_ef < 1 || repair_ef > 65535 || (repair_sample != -1 && (repair_sample < 1 || repair_sample > 1000000)) ||
                    (repair_below != -1.0 && !(repair_below > 0.0 && repair_below <= 1.0)))) {
    std::cerr << "Error: --repair is a beam from 1 to 65535, --repair-below a recall in (0, 1], "
                 "--repair-sample a row count from 1 to 1000000\n";
    return 2;
  }
  if (!name.empty()) {
    // A named disposable projection: derived read-only from the HNSW index,
    // written beside the arena, never into it.
    if (!apeiron::core::valid_projection_name(name)) {
      std::cerr << "Error: invalid projection name '" << name
                << "': a letter or _, then letters, digits, _ or -, at most 64\n";
      return 2;
    }
    const auto recipe = apeiron::core::parse_projection_recipe(recipe_name.empty() ? "union" : recipe_name);
    if (!recipe) {
      std::cerr << "Error: --projection is union, mutual, directed or radius\n";
      return 2;
    }
    std::optional<double> radius;
    if (!radius_text.empty()) {
      char *end = nullptr;
      const double r = std::strtod(radius_text.c_str(), &end);
      if (end == radius_text.c_str() || *end != '\0' || !std::isfinite(r) || r <= 0.0) {
        std::cerr << "Error: --radius is a finite analysis length above 0\n";
        return 2;
      }
      radius = r;
    }
    if ((*recipe == apeiron::core::ProjectionRecipe::Radius) != radius.has_value()) {
      std::cerr << "Error: --projection radius needs --radius R, and --radius needs --projection radius\n";
      return 2;
    }
    if (radius && (repairing || self_name == "window")) {
      std::cerr << "Error: a radius projection counts distinct non-self rows and takes no --repair\n";
      return 2;
    }
    const auto kernel = apeiron::core::parse_projection_kernel(kernel_name.empty() ? "inverse" : kernel_name);
    if (!kernel) {
      std::cerr << "Error: --kernel is inverse or density\n";
      return 2;
    }
    const auto self_policy = apeiron::core::parse_self_policy(self_name.empty() ? "exclude" : self_name);
    if (!self_policy) {
      std::cerr << "Error: --self is exclude (k distinct non-self neighbours) or window (the legacy width)\n";
      return 2;
    }
    auto popts = session_options_from(cfg, "", /*writable=*/false);
    if (neighbors > 0) popts.graph_k = static_cast<uint32_t>(neighbors);
    popts.projection_name = name;
    popts.projection_build = *recipe;
    popts.projection_kernel = *kernel;
    popts.projection_self = *self_policy;
    popts.projection_radius = radius;
    if (repairing) {
      apeiron::core::ProjectionRepair pr;
      pr.ef = static_cast<uint32_t>(repair_ef);
      if (repair_below != -1.0) pr.below = repair_below;
      if (repair_sample != -1) pr.sample = static_cast<uint32_t>(repair_sample);
      popts.projection_repair = pr;
    }
    std::string why;
    std::optional<apeiron::ArenaSession> ps;
    try {
      ps = apeiron::ArenaSession::open(arena_path, popts, why);
    } catch (const std::exception &e) {
      why = e.what();
    }
    if (!ps) {
      std::cerr << "Error: cannot open " << arena_path << ": " << why << "\n";
      return 1;
    }
    const std::string before = ps->probe_projection();
    (void)ps->graph();
    std::string err;
    const auto d = apeiron::core::read_projection_descriptor(
        apeiron::core::named_projection_descriptor(arena_path, name), err);
    const auto cache = confy::Value::parse(ps->projection_cache_json());
    const std::string detail = cache.value("detail", std::string());
    if (!d || detail.find("not written") != std::string::npos) {
      std::cerr << "Error: projection " << name << " was not written: "
                << (d ? detail : err) << "\n";
      return 1;
    }
    const bool current = before == "hit";
    if (json_out) {
      std::cout << apeiron::core::projection_descriptor_json(*d).insert(
                       1, std::string("\"state\":\"") + (current ? "current" : "built") + "\",")
                << "\n";
    } else {
      std::cout << "Projection " << name << ": " << apeiron::core::projection_recipe_name(d->recipe)
                << (d->radius ? [&] {
                     char r[32];
                     std::snprintf(r, sizeof r, " r=%g", *d->radius);
                     return std::string(r);
                   }()
                              : std::string(" k-NN"))
                << ", " << apeiron::core::projection_kernel_name(d->kernel) << " kernel, self "
                << apeiron::core::self_policy_name(d->self_policy) << ", k=" << d->k << ", " << d->arcs << " arcs"
                << (d->symmetric ? " (symmetric)" : "") << "; "
                << (current ? "already current" : "written to " +
                                                       apeiron::core::named_projection_dir(arena_path).string())
                << "\n";
      if (d->accounting) {
        const auto &a = *d->accounting;
        std::cout << "  Rows: " << a.rows << " live, " << a.zero_vectors << " zero vectors excluded, "
                  << a.refilled_rows << " refilled, " << a.shortage_rows << " short of k=" << d->k << ", "
                  << a.duplicate_rows << " with a duplicate neighbour, " << a.boundary_ties
                  << " with a tie at the boundary (approximate)\n";
      }
      if (d->repair && d->repair_report) {
        const auto &r = *d->repair_report;
        std::cout << "  Repair (GRA-03): " << r.low_rows << " of " << r.sampled << " sampled rows below recall "
                  << d->repair->below << "; " << r.rebuilt_rows << " rows searched again with ef " << d->repair->ef
                  << "; sample recall@" << d->k << " " << std::fixed << std::setprecision(4) << r.recall_before
                  << " -> " << r.recall_after << std::defaultfloat << "\n";
      }
    }
    return 0;
  }
  auto opts = session_options_from(cfg, "", /*writable=*/action == "build");
  if (neighbors > 0) opts.graph_k = static_cast<uint32_t>(neighbors);
  auto session = apeiron::ArenaSession::open(arena_path, opts);
  if (!session) {
    std::cerr << "Error: cannot open " << arena_path << "\n";
    return 1;
  }
  using Source = apeiron::ArenaSession::GraphSource;
  const auto undirected_edges = [&] {
    std::size_t pairs = 0;
    session->graph().for_each_edge(
        [&pairs](uint32_t src, const apeiron::core::HalfEdge &e) {
          if (src <= e.target) ++pairs;
        });
    return pairs;
  };

  // The named projections beside the arena and whether each still matches it.
  struct Named {
    std::string name, recipe, kernel, self_policy, state, detail;
    uint32_t k = 0;
    uint64_t arcs = 0;
  };
  std::vector<Named> projections;
  if (action == "info") {
    for (const auto &pn : apeiron::core::named_projections(arena_path)) {
      Named n;
      n.name = pn;
      std::string err;
      const auto d = apeiron::core::read_projection_descriptor(
          apeiron::core::named_projection_descriptor(arena_path, pn), err);
      if (!d) {
        n.state = "invalid";
        n.detail = err;
        projections.push_back(n);
        continue;
      }
      n.recipe = std::string(apeiron::core::projection_recipe_name(d->recipe));
      n.kernel = std::string(apeiron::core::projection_kernel_name(d->kernel));
      n.self_policy = std::string(apeiron::core::self_policy_name(d->self_policy));
      n.k = d->k;
      n.arcs = d->arcs;
      auto popts = session_options_from(cfg, "", /*writable=*/false);
      popts.projection_name = pn;
      popts.projection_cache = apeiron::ArenaSession::Options::ProjectionCache::Read;
      std::string why;
      try {
        auto ps = apeiron::ArenaSession::open(arena_path, popts, why);
        if (ps) {
          n.state = ps->probe_projection();
          n.detail = confy::Value::parse(ps->projection_cache_json()).value("detail", std::string());
        } else {
          n.state = "invalid";
          n.detail = why;
        }
      } catch (const std::exception &e) {
        n.state = "invalid";
        n.detail = e.what();
      }
      if (n.state == "hit") n.state = "current";
      projections.push_back(n);
    }
  }

  if (action == "info") {
    // Never derives: a deferred projection is reported as not built.
    const bool deferred = session->graph_deferred();
    // The effective recipe, and a width request the stored graph cannot
    // honour: reused as it is, disclosed, never rewritten (spec "A stored
    // graph also has an effective recipe").
    const auto recipe = confy::Value::parse(session->effective_recipe_json());
    const bool stored = session->graph_source() != apeiron::ArenaSession::GraphSource::Derived;
    std::optional<std::string> width_note;
    if (neighbors > 0) {
      const auto &rk = recipe["requested_k"];
      const bool same = !rk.is_null() && rk.get<int64_t>() == neighbors;
      if (stored && !same)
        width_note = "width " + std::to_string(neighbors) + " requested; the stored graph (k=" +
                     (rk.is_null() ? std::string("unknown") : std::to_string(rk.get<int64_t>())) +
                     ") is reused as it is: `aprn graph build " + arena_path + " --name NAME --neighbors " +
                     std::to_string(neighbors) + "` derives width " + std::to_string(neighbors);
      else if (!stored && !same)
        width_note = "width " + std::to_string(neighbors) + " requested; this session derives k=" +
                     (rk.is_null() ? std::string("unknown") : std::to_string(rk.get<int64_t>())) +
                     " from its configuration: pass --neighbors to graph build to derive another width";
    }
    const std::size_t nodes = session->node_count();
    const std::size_t edges = deferred ? 0 : undirected_edges();
    const char *source =
        apeiron::ArenaSession::graph_source_name(session->graph_source());
    if (json_out) {
      apeiron::util::JsonWriter w;
      w.begin_object();
      w.key("graph_source");        w.value(source);
      w.key("graph_source_detail"); w.value(session->graph_source_detail());
      w.key("nodes");               w.value(static_cast<uint64_t>(nodes));
      w.key("built");               w.value(!deferred);
      w.key("edges");
      if (deferred) {
        w.raw("null");
      } else {
        w.value(static_cast<uint64_t>(edges));
      }
      w.key("effective_recipe"); w.raw(session->effective_recipe_json());
      if (neighbors > 0) {
        w.key("width_request");
        w.begin_object();
        w.key("k"); w.value(static_cast<uint64_t>(neighbors));
        w.key("applied"); w.value(!width_note.has_value());
        w.key("note");
        if (width_note) w.value(*width_note); else w.null_value();
        w.end_object();
      }
      w.key("projections");
      w.begin_array();
      for (const auto &n : projections) {
        w.begin_object();
        w.key("name"); w.value(n.name);
        w.key("recipe");
        if (n.recipe.empty()) w.null_value(); else w.value(n.recipe);
        w.key("kernel");
        if (n.kernel.empty()) w.null_value(); else w.value(n.kernel);
        w.key("self_policy");
        if (n.self_policy.empty()) w.null_value(); else w.value(n.self_policy);
        w.key("k"); w.value(n.k);
        w.key("arcs"); w.value(n.arcs);
        w.key("state"); w.value(n.state);
        w.key("detail"); w.value(n.detail);
        w.end_object();
      }
      w.end_array();
      w.end_object();
      std::cout << w.take() << "\n";
      return 0;
    }
    std::cout << "Graph source: " << source << "\n"
              << "  " << session->graph_source_detail() << "\n"
              << "  Nodes: " << nodes << "\n";
    if (deferred) {
      std::cout << "  Edges: not built (derived from the HNSW index when a "
                   "statement needs it; `aprn graph build` commits it)\n";
    } else {
      std::cout << "  Edges: " << edges << "\n";
    }
    {
      const auto num = [](const confy::Value &v) {
        return v.is_null() ? std::string("unknown") : std::to_string(v.get<int64_t>());
      };
      std::cout << "  Recipe: requested k=" << num(recipe["requested_k"]) << ", self policy "
                << (recipe["self_policy"].is_null() ? std::string("unknown")
                                                     : recipe["self_policy"].get<std::string>())
                << ", effective k=" << num(recipe["effective_k"])
                << (recipe["effective_k"].is_null() ? (deferred ? " (not built)" : " (not kept by a stored graph)")
                                                    : std::string())
                << "; " << recipe["run_history"].size() << " recorded run(s); rows "
                << recipe["row_map_digest"].get<std::string>().substr(0, 16) << "\n";
      if (width_note) std::cout << "  Note: " << *width_note << "\n";
    }
    for (const auto &n : projections) {
      std::cout << "Projection " << n.name << ": ";
      if (n.recipe.empty()) {
        std::cout << n.state << " (" << n.detail << ")\n";
        continue;
      }
      std::cout << n.recipe << " k-NN, " << n.kernel << " kernel, self " << n.self_policy << ", k=" << n.k << ", "
                << n.arcs << " arcs, "
                << n.state;
      if (n.state != "current") std::cout << " (" << n.detail << "; rebuilt on use)";
      std::cout << "\n";
    }
    return 0;
  }

  // build
  // A store with symmetric records saved under version 1 (before the
  // version gate) is resaved, which stamps the version older readers refuse.
  if (session->graph_source() == Source::Loaded &&
      session->arena().superblock().version < apeiron::kArenaVersionSymmetricEdges) {
    bool symmetric = false;
    if (auto store = apeiron::core::EdgeStore::attach(session->arena())) {
      for (const auto &r : store->records()) {
        if (apeiron::core::EdgeStore::record_symmetric(r)) { symmetric = true; break; }
      }
    }
    if (symmetric) {
      if (!session->persist_edges()) {
        std::cerr << "Error: could not resave the edge store to stamp its version\n";
        return 1;
      }
      session->arena().flush();
      std::cout << "Edge store resaved: format version "
                << session->arena().superblock().version
                << " (symmetric records; older builds now refuse the file instead of "
                   "reading half the arcs)\n";
      return 0;
    }
  }
  switch (session->graph_source()) {
  case Source::Loaded:
  case Source::CommittedEmpty:
    std::cout << "Edge store already committed ("
              << apeiron::ArenaSession::graph_source_name(session->graph_source())
              << ", " << undirected_edges()
              << " edges); nothing to build\n";
    return 0;
  case Source::Withheld:
    std::cerr << "Error: the edge store failed verification ("
              << session->graph_source_detail()
              << "); graph build will not overwrite it\n";
    return 1;
  case Source::Derived:
    break;
  case Source::Projection:
    return 1;  // a writable session never opens over a named projection
  }
  if (session->graph_source_detail().find("committed by migration") ==
      std::string::npos) {
    // The store exists but holds nothing committed (or the migration was
    // skipped): publish the derived graph by name.
    if (!session->persist_edges()) {
      std::cerr << "Error: could not commit the derived edges\n";
      return 1;
    }
    session->arena().flush();
  }
  std::cout << "Committed " << undirected_edges() << " derived k-NN edges (graph_k="
            << opts.graph_k << ") to the edge store of " << arena_path << "\n";
  return 0;
}

int cmd_export(int argc, char *argv[], const std::string &config_path) {
  std::string arena_path;
  std::string out_path = "-"; // stdout unless -o says otherwise
  std::string format_str = "csv";
  apeiron::systems::ExportV2Options v2_options;

  for (int i = 2; i < argc; ++i) {
    std::string arg = argv[i];
    if ((arg == "-o" || arg == "--output") && i + 1 < argc) {
      out_path = argv[++i];
    } else if (arg == "--format" && i + 1 < argc) {
      format_str = argv[++i];
    } else if (arg == "--check-source") {
      v2_options.check_source = true;
    } else if (arg == "--recover") {
      v2_options.recover = true;
    } else if (arg == "--config") {
      ++i; // Handled globally in main()
    } else if (!arg.empty() && arg[0] == '-') {
      std::cerr << "Error: unknown option: " << arg << "\n";
      std::cerr << "Error: usage: aprn export <path> [-o OUT] "
                   "[--format csv|json|v2 [--check-source] [--recover]]\n";
      return 1;
    } else if (arena_path.empty()) {
      arena_path = arg;
    } else {
      std::cerr << "Error: unexpected argument: " << arg << "\n";
      return 1;
    }
  }
  if (arena_path.empty()) {
    std::cerr << "Error: usage: aprn export <path> [-o OUT] "
                 "[--format csv|json|v2 [--check-source] [--recover]]\n";
    return 1;
  }

  if ((v2_options.check_source || v2_options.recover) && format_str != "v2" && format_str != "V2") {
    std::cerr << "Error: --check-source and --recover apply to --format v2\n";
    return 1;
  }
  if (format_str == "v2" || format_str == "V2") {
    // A format 2 sealed snapshot (spec S3 single-file export): written whole
    // to a new file, never to standard output and never over a file.
    if (out_path == "-") {
      std::cerr << "Error: --format v2 writes a sealed file; name it with -o OUT\n";
      return 1;
    }
    if (!std::filesystem::exists(arena_path)) {
      std::cerr << "Error: arena not found: " << arena_path << "\n";
      return 1;
    }
    auto r = apeiron::systems::export_v2(arena_path, out_path, v2_options);
    if (!r) {
      std::cerr << "Error: " << r.error() << "\n";
      return 1;
    }
    std::cout << "Exported " << r->rows << " rows to " << out_path << " (format 2, "
              << r->bytes << " bytes, " << r->sections << " sections)\n"
              << "  Identity: " << r->lineage_identity << " from verified lineage, "
              << r->text_identity << " from text alone\n"
              << "  Profile:  " << r->profile_id << " (" << r->dimension << ", " << r->metric << ")\n";
    if (r->absent_text > 0) std::cout << "  Without text: " << r->absent_text << " rows\n";
    if (v2_options.check_source || v2_options.recover) {
      std::cout << "  Source truth: " << r->source_matches << " match, " << r->source_differs
                << " differ, " << r->source_changed << " changed, " << r->source_missing
                << " missing, " << r->source_unchecked << " unchecked";
      if (v2_options.recover) std::cout << "; " << r->recovered << " recovered from the source";
      std::cout << "\n";
    }
    std::cout << "  Omitted (no format 2 section yet): " << r->curated_relations
              << " curated and " << r->derived_relations << " derived relations, "
              << r->tagged_rows << " tagged rows, " << r->notes << " notes, " << r->assertions
              << " assertions, " << r->proposal_sets << " proposal sets\n";
    return 0;
  }

  apeiron::ExportFormat format;
  if (format_str == "csv" || format_str == "CSV") {
    format = apeiron::ExportFormat::CSV;
  } else if (format_str == "json" || format_str == "JSON") {
    format = apeiron::ExportFormat::JSON;
  } else {
    std::cerr << "Error: unknown --format: " << format_str
              << " (expected csv, json or v2)\n";
    return 1;
  }

  if (!std::filesystem::exists(arena_path)) {
    std::cerr << "Error: arena not found: " << arena_path << "\n";
    return 1;
  }

  try {
    auto cfg = load_config(config_path);
    auto opts = session_options_from(cfg, /*embed_cmd=*/"");
    auto session = apeiron::ArenaSession::open(arena_path, opts);
    if (!session) {
      std::cerr << "Error: cannot open a session for: " << arena_path
                << "\n";
      return 1;
    }

    const std::string payload =
        apeiron::session_graph_export(*session, format,
                                      opts.snippet_max_len);
    // CSV text already ends with its final row newline; JSON gets one here.
    const char *tail = (format == apeiron::ExportFormat::JSON) ? "\n" : "";
    if (out_path == "-") {
      std::cout << payload << tail;
      return 0;
    }
    // Written beside and renamed over: a crash never leaves a truncated export.
    const std::string whole = payload + tail;
    if (auto why = apeiron::core::publish_atomically(out_path, std::as_bytes(std::span<const char>(whole)))) {
      std::cerr << "Error: cannot write to: " << out_path << " (" << *why << ")\n";
      return 1;
    }
    std::cout << "Wrote " << session->graph().num_nodes() << " nodes and "
              << session->graph().num_edges() << " directed edges to: "
              << out_path << "\n";
    return 0;
  } catch (const std::exception &e) {
    std::cerr << "Error: " << e.what() << "\n";
    return 1;
  }
}

/// Build a demo graph for `tui` / `render` when no arena is provided.
/// Creates a small-world-ish graph for demonstration purposes.
/// A named arena that could not be opened (spec UX-01, OPS-01). The caller
/// asked for that file, so no other data stands in for it: the result is a
/// typed `unavailable` failure carrying the cause, on stdout as JSON when
/// --json was asked and on stderr otherwise, and the exit status is 1.
int refuse_unopened_arena(const std::string &path, const std::string &why, bool json_out) {
  apeiron::query::QueryResult r;
  r.success = false;
  r.status = apeiron::query::Status::Unavailable;
  r.message = "cannot use arena " + path + ": " + (why.empty() ? "it could not be opened" : why);
  r.error = apeiron::query::QueryError{
      .stage = "open",
      .expected = "an arena with indexed entities",
      .hint = why.find("no entities") != std::string::npos ||
                      why.find("no indexed") != std::string::npos
                  ? "ingest into it first (aprn ingest ... -o " + path + ")"
                  : "check the path, or run aprn info / aprn doctor on it"};
  if (json_out) {
    std::cout << r.format_json() << "\n";
  } else {
    std::cerr << "Error: " << r.message << "\n";
  }
  return 1;
}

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

/// Forward declaration — defined below next to the cql/shell commands that
/// own it (cmd_ingest routes populated targets through a writable session).
apeiron::ArenaSession::Options session_options_from(
    const confy::Config &cfg, const std::string &embed_cmd, bool writable,
    const std::string &embed_model);

/// Read-only inspection of the ingest target (mirrors cmd_ingest's
/// existing-arena dimension check). Returns:
///   nullopt           — the arena does not exist yet (create applies)
///   populated_hnsw    — the arena already holds indexed entities, so the
///                        ingest routes through the session merge path
///   non-empty refusal   — refuse: dimension mismatch, or live entity ids
///                        that are not a contiguous 0..N-1 range (the
///                        merge's post-run repack needs a hole-free range)
/// An unreadable arena yields a clean target — the writable open below
/// surfaces the real error there.
struct IngestTarget {
  bool populated_hnsw = false;
  std::string refusal;
};

std::optional<IngestTarget> inspect_ingest_target(
    const std::string &arena_path, uint32_t embed_dim) {
  if (!std::filesystem::exists(arena_path)) {
    return std::nullopt;
  }
  IngestTarget target;
  try {
    auto file_size = std::filesystem::file_size(arena_path);
    apeiron::core::ArenaOptions ro_opts{
        .path = arena_path,
        .size_mb = static_cast<std::size_t>(
            (file_size + 1024 * 1024 - 1) / (1024 * 1024)),
        .entity_capacity = 0,
        .create_if_missing = false,
        .read_only = true,
    };
    apeiron::core::HyperArena existing(ro_opts);
    const uint32_t arena_dim = existing.superblock().embedding_dim;
    if (arena_dim != 0 && embed_dim != arena_dim) {
      target.refusal = "embedding dimension " + std::to_string(embed_dim) +
                       " does not match arena embedding dimension " +
                       std::to_string(arena_dim) + " (" + arena_path + ")";
      return target;
    }
    if (existing.graph_capacity() >= sizeof(apeiron::core::HNSWHeader)) {
      const auto *hdr =
          reinterpret_cast<const apeiron::core::HNSWHeader *>(
              existing.graph_base());
      if (hdr->magic == apeiron::core::kHNSWMagic && hdr->node_count > 0) {
        target.populated_hnsw = true;
      }
    }
    if (target.populated_hnsw) {
      // Contiguity gate: the merge repacks the canonical vector block so
      // that live id i reads at base + i * vec_bytes; that formula only
      // holds when the old live ids are exactly 0..N-1.
      std::vector<apeiron::EntityId> live;
      existing.entities().for_each_alive(
          [&live](apeiron::EntityId eid) { live.push_back(eid); });
      for (std::size_t i = 0; i < live.size(); ++i) {
        if (live[i] != static_cast<apeiron::EntityId>(i)) {
          target.refusal =
              "re-ingest into " + arena_path +
              " refused: live entity ids are not a contiguous 0..N-1 "
              "range, so the merge that makes re-ingest safe cannot repack "
              "the canonical vector block. Compact it first: aprn compact " +
              arena_path + " DESTINATION";
          break;
        }
      }
    }
  } catch (const std::exception &) {
    // Unreadable/corrupt target: the writable open below reports the
    // real error; treat as a fresh target.
    return IngestTarget{};
  }
  return target;
}

/// Minimal JSON string escaping for provenance args (quote, backslash and
/// control characters; other bytes pass through untouched).
std::string json_escape(const std::string &s) {
  static const char *hex = "0123456789abcdef";
  std::string out;
  out.reserve(s.size() + 2);
  for (char c : s) {
    switch (c) {
      case '"':  out += "\\\""; break;
      case '\\': out += "\\\\"; break;
      case '\n': out += "\\n";  break;
      case '\r': out += "\\r";  break;
      case '\t': out += "\\t";  break;
      default:
        if (static_cast<unsigned char>(c) < 0x20) {
          out += "\\u00";
          out += hex[static_cast<unsigned char>(c) >> 4];
          out += hex[static_cast<unsigned char>(c) & 0xF];
        } else {
          out += c;
        }
    }
  }
  return out;
}

/// Ownership of an existing ingest target, taken before anything reads it
/// (review 6ae6cee, finding 2.1). The target's canonical path is locked
/// for writing and an unfinished in-place write on it is rolled back
/// first: a staged copy taken of a file with a pending journal carried the
/// unacknowledged rows, and the next recovery then applied the old undo
/// image to the newer, published file and erased an acknowledged ingest.
/// `path` becomes the canonical path. A refusal leaves everything as it
/// was.
std::optional<std::string> own_ingest_target(std::string &path,
                                             std::optional<apeiron::core::WriterLock> &lock) {
  path = apeiron::core::WriterLock::canonical_path(path);
  auto held = apeiron::core::WriterLock::acquire(path);
  if (!held) return held.error();
  if (apeiron::core::write_journal_pending(path)) {
    auto rec = apeiron::core::recover_write_journal(path);
    if (!rec) {
      return "arena " + path + " has an unfinished write that could not be rolled back (" +
             rec.error() + "); nothing was ingested, and its files are left as they are";
    }
    using Action = apeiron::core::JournalRecovery::Action;
    if (rec->action == Action::RolledBack) {
      std::cerr << "Note: rolled back an unfinished " << rec->operation << " on " << path
                << " (" << rec->bytes_restored << " bytes restored, "
                << rec->companions_truncated
                << " companion(s) truncated) before this ingest\n";
    } else if (rec->action == Action::DiscardedIncomplete) {
      std::cerr << "Note: discarded an incomplete write journal on " << path
                << " (the write never started) before this ingest\n";
    }
  }
  lock.emplace(std::move(*held));
  return std::nullopt;
}

/// Staged append (review 7fea3c6 finding 01; spec STO-01, ING-04). An
/// ingest into an existing arena writes to a sibling copy of the arena and
/// its companions (`.lineage.jsonl`, `.log`), which is verified and then
/// renamed over the original. A refusal or failure at any point removes the
/// copy and leaves the original byte for byte as it was. The arena is
/// renamed before its companions: a crash between the renames can leave a
/// ledger that lacks the last run (a later --resume ingests it again), never
/// one that vouches for an unpublished run.
class StagedArena {
public:
  static constexpr std::array<const char *, 2> kCompanions{".lineage.jsonl", ".log"};

  /// Copy `target` (and the companions it has) to the staging name.
  bool begin(const std::string &target, std::string &err) {
    target_ = target;
    staged_ = target + ".staging." + std::to_string(::getpid());
    std::error_code ec;
    for (const std::string& suffix : {std::string{}, std::string(kCompanions[0]),
                                     std::string(kCompanions[1])}) {
      if (!suffix.empty() && !std::filesystem::exists(target + suffix)) continue;
      std::filesystem::copy_file(target + suffix, staged_ + suffix,
                                 std::filesystem::copy_options::overwrite_existing, ec);
      if (ec) {
        err = "cannot stage " + target + suffix + ": " + ec.message();
        return false;
      }
    }
    return true;
  }

  const std::string &path() const { return staged_; }

  /// Rename the staged arena, then its companions, over the originals.
  bool publish(std::string &err) {
    std::error_code ec;
    std::filesystem::rename(staged_, target_, ec);
    if (ec) {
      err = "cannot publish " + staged_ + " as " + target_ + ": " + ec.message();
      return false;
    }
    published_ = true;
    for (const char *suffix : kCompanions) {
      if (!std::filesystem::exists(staged_ + suffix)) continue;
      std::filesystem::rename(staged_ + suffix, target_ + suffix, ec);
      if (ec) {
        err = "published the arena but not its " + std::string(suffix) + " companion (" +
              ec.message() + "); it is left at " + staged_ + suffix;
        return false;
      }
    }
    return true;
  }

  ~StagedArena() {
    if (staged_.empty()) return;
    std::error_code ec;
    std::filesystem::remove(apeiron::core::WriterLock::lock_path(staged_), ec);
    // The staged copy's reader admission (its verification opened it read-only).
    std::filesystem::remove(apeiron::core::ReaderLock::path_for(staged_), ec);
    if (published_) return;
    std::filesystem::remove(staged_, ec);
    for (const char *suffix : kCompanions) std::filesystem::remove(staged_ + suffix, ec);
  }

private:
  std::string target_;
  std::string staged_;
  bool published_ = false;
};

/// The staged arena is consistent enough to replace the original: it
/// opens as a session, its live rows match the published count, every row
/// is indexed, and its edge store verified.
std::optional<std::string> staged_arena_problem(const std::string &path) {
  apeiron::ArenaSession::Options ro;
  ro.read_only = true;
  std::string why;
  auto s = apeiron::ArenaSession::open(path, ro, why);
  if (!s) return "the staged arena does not open (" + why + ")";
  const uint64_t declared = s->arena().superblock().entity_count;
  const uint64_t live = s->live_entities().size();
  if (live != declared) {
    return "the staged arena has " + std::to_string(live) + " live rows but declares " +
           std::to_string(declared);
  }
  if (s->hnsw().node_count() != live) {
    return "the staged index holds " + std::to_string(s->hnsw().node_count()) + " of " +
           std::to_string(live) + " rows";
  }
  if (s->graph_source() == apeiron::ArenaSession::GraphSource::Withheld) {
    return "the staged edge store failed verification (" + s->graph_source_detail() + ")";
  }
  return std::nullopt;
}

int cmd_ingest(int argc, char *argv[]) {
  if (argc < 3) {
    std::cerr << "Error: usage: aprn ingest <file|dir|-> [-o arena.aprn] "
                 "[--dim N] [--mapping map.toml] [--text-col NAME] "
                 "[--ext .json,.csv] [--dry-run] [--partial] [--resume] "
               "[--checkpoint-every N] [--accept-unknown-lineage] [--chunk-size N] "
                 "[--threads N] [--config path]\n";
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
  uint32_t threads = static_cast<uint32_t>(cfg.get<int>("ingest.threads", 1));
  // Also load the embedding.dimension as the authoritative dimension
  uint32_t embed_dim_global = static_cast<uint32_t>(cfg.get<int>("embedding.dimension", 128));
  if (embed_dim == 128 && embed_dim_global != 128) {
    embed_dim = embed_dim_global;  // Prefer global setting if ingest default wasn't overridden
  }

  // T2-07/T2-08 flags
  bool dim_explicit = false;
  bool dry_run = false;
  bool partial = false;  // ING-01: --partial records rejected rows instead of failing
  bool resume = false;   // ING-03: --resume skips sources already published
  // ING-03 in-run checkpoints: publish every N sources as its own run.
  uint64_t checkpoint_every = 0;
  bool accept_unknown_lineage = false;  // ING-04: extend an arena without a ledger
  std::vector<apeiron::systems::IngestRejection> rejections;
  std::string mapping_path;
  std::string text_col_override;
  std::vector<std::string> ext_filter;

  // T2-18: --emodel records the model name in the arena's provenance
  // log; --hnsw-params overrides the [hnsw] config (validated keys).
  std::string emodel_name;
  std::map<std::string, long long> hnsw_overrides;
  auto flag_value = [&argv](int& i, int argc, const std::string& arg,
                           const std::string& name) -> std::string {
    // Accepts both "--name value" and "--name=value".
    if (arg.rfind(name + "=", 0) == 0) {
      return arg.substr(name.size() + 1);
    }
    if (arg == name && i + 1 < argc) {
      return argv[++i];
    }
    return {};
  };
  auto parse_hnsw_params =
      [&hnsw_overrides](const std::string& spec) -> std::string {
    // Canonical keys (aliases in parentheses):
    //   M, ef_construction (ef, efc), ef_search (efs),
    //   max_layers (layers), seed
    std::map<std::string, std::string> aliases = {
        {"M", "M"},           {"ef", "ef_construction"},
        {"efc", "ef_construction"}, {"ef_construction", "ef_construction"},
        {"efs", "ef_search"},   {"ef_search", "ef_search"},
        {"layers", "max_layers"}, {"max_layers", "max_layers"},
        {"seed", "seed"},
    };
    std::istringstream ss(spec);
    std::string kv;
    std::map<std::string, long long> parsed;
    while (std::getline(ss, kv, ',')) {
      const auto eq = kv.find('=');
      if (eq == std::string::npos) {
        return "expected key=value, got '" + kv + "'";
      }
      std::string key = kv.substr(0, eq);
      std::string value = kv.substr(eq + 1);
      auto it = aliases.find(key);
      if (it == aliases.end()) {
        return "unknown key '" + key +
               "' (valid: M, ef/ef_construction/efc, ef_search/efs, "
               "max_layers/layers, seed)";
      }
      char* end = nullptr;
      const long long parsed_value = std::strtoll(value.c_str(), &end, 10);
      if (value.empty() || end == nullptr || *end != '\0' || parsed_value < 0) {
        return "key '" + key + "' needs a non-negative integer, got '" +
               value + "'";
      }
      if (it->second != "seed" && parsed_value > 65535) {
        return "key '" + key + "' is out of range: " + value;
      }
      parsed[it->second] = parsed_value;
    }
    if (parsed.empty()) {
      return "no key=value pairs in '" + spec + "'";
    }
    hnsw_overrides = std::move(parsed);
    return {};
  };

  // Parse optional CLI flags (override config)
  for (int i = 3; i < argc; ++i) {
    std::string arg = argv[i];
    if ((arg == "-o" || arg == "--output") && i + 1 < argc) {
      output_path = argv[++i];
    } else if (auto value = flag_value(i, argc, arg, "--emodel");
               !value.empty()) {
      emodel_name = std::move(value);
    } else if (arg.rfind("--emodel=", 0) == 0) {
      std::cerr << "Error: empty --emodel value\n";
      return 1;
    } else if (auto value = flag_value(i, argc, arg, "--hnsw-params");
               !value.empty()) {
      if (auto err = parse_hnsw_params(value); !err.empty()) {
        std::cerr << "Error: --hnsw-params: " << err << "\n";
        return 1;
      }
    } else if (arg.rfind("--hnsw-params=", 0) == 0) {
      std::cerr << "Error: empty --hnsw-params value\n";
      return 1;
    } else if (arg == "--dim" && i + 1 < argc) {
      // The ranges are the config keys' (ingest.embedding_dim, ...).
      const auto v = checked_whole(arg, argv[++i], 1, uint64_t{1} << 20);
      if (!v) return 1;
      embed_dim = static_cast<uint32_t>(*v);
      dim_explicit = true;
    } else if (arg == "--chunk-size" && i + 1 < argc) {
      const auto v = checked_whole(arg, argv[++i], 1, INT32_MAX);
      if (!v) return 1;
      chunk_size = static_cast<uint32_t>(*v);
    } else if (arg == "--chunk-overlap" && i + 1 < argc) {
      const auto v = checked_whole(arg, argv[++i], 0, INT32_MAX);
      if (!v) return 1;
      chunk_overlap = static_cast<uint32_t>(*v);
    } else if (arg == "--graph-k" && i + 1 < argc) {
      const auto v = checked_whole(arg, argv[++i], 0, INT32_MAX);
      if (!v) return 1;
      graph_k = static_cast<uint32_t>(*v);
    } else if (arg == "--threads" && i + 1 < argc) {
      const auto v = checked_whole(arg, argv[++i], 1, INT32_MAX);
      if (!v) return 1;
      threads = static_cast<uint32_t>(*v);
    } else if (arg == "--embeddings" && i + 1 < argc) {
      embed_provider = "file";
      embed_file = argv[++i];
    } else if (arg == "--embed-cmd" && i + 1 < argc) {
      embed_provider = "external";
      embed_file = argv[++i]; // Reuse embed_file for the command string
    } else if (arg == "--mapping" && i + 1 < argc) {
      mapping_path = argv[++i];
    } else if (arg == "--text-col" && i + 1 < argc) {
      text_col_override = argv[++i];
    } else if (arg == "--ext" && i + 1 < argc) {
      std::istringstream exts(argv[++i]);
      std::string token;
      while (std::getline(exts, token, ',')) {
        ext_filter.push_back(token);
      }
    } else if (arg == "--resume") {
      resume = true;
    } else if (arg == "--checkpoint-every") {
      char *end = nullptr;
      const char *value = i + 1 < argc ? argv[++i] : "";
      errno = 0;
      const unsigned long long n = std::strtoull(value, &end, 10);
      if (*value == '\0' || *value == '-' || end == nullptr || *end != '\0' || errno != 0 || n == 0) {
        std::cerr << "Error: --checkpoint-every needs a positive number of sources, got '"
                  << value << "'\n";
        return 1;
      }
      checkpoint_every = n;
    } else if (arg == "--accept-unknown-lineage") {
      accept_unknown_lineage = true;
    } else if (arg == "--partial") {
      partial = true;
    } else if (arg == "--dry-run") {
      dry_run = true;
    } else if (arg == "--config") {
      ++i; // Already consumed in first pass
    }
  }

  // Field mapping (T2-07): --text-col wins over the mapping file, which wins
  // over the built-in "text" convention.
  apeiron::systems::FieldMapping mapping;
  if (!mapping_path.empty()) {
    auto loaded = apeiron::systems::load_field_mapping(mapping_path);
    if (!loaded) {
      std::cerr << "Error: " << loaded.error() << "\n";
      return 1;
    }
    mapping = *loaded;
  }
  if (!text_col_override.empty()) {
    mapping.text_column = text_col_override;
  }

  // Collect and parse ALL input documents before touching the arena (T2-08).
  std::vector<apeiron::systems::StructuredDocument> documents;
  std::vector<std::filesystem::path> input_files;
  bool from_directory = false;

  // ING-01: a vector matrix is served one row per chunk in order, so a
  // rejected row would shift every later vector onto the wrong text.
  if (partial && embed_provider == "file") {
    std::cerr << "Error: --partial cannot be combined with --embeddings: the matrix "
                 "rows are served in order, and a rejected input row would shift "
                 "every later vector\n";
    return 1;
  }
  if (resume && embed_provider == "file") {
    std::cerr << "Error: --resume cannot be combined with --embeddings: the matrix "
                 "rows are served in order, and a skipped source would shift every "
                 "later vector\n";
    return 1;
  }
  if (checkpoint_every > 0 && embed_provider == "file") {
    std::cerr << "Error: --checkpoint-every cannot be combined with --embeddings: the "
                 "matrix rows are served in order from the start, so a later checkpoint "
                 "would take the first rows again\n";
    return 1;
  }
  if (input_path == "-") {
    auto docs = apeiron::systems::read_documents_stream(std::cin, mapping);
    if (!docs) {
      std::cerr << "Error: " << docs.error() << "\n";
      return 1;
    }
    documents = std::move(*docs);
  } else if (std::filesystem::is_directory(input_path)) {
    from_directory = true;
    auto files = apeiron::systems::collect_input_files(input_path, ext_filter);
    if (!files) {
      std::cerr << "Error: " << files.error() << "\n";
      return 1;
    }
    input_files = std::move(*files);
    for (const auto &file : input_files) {
      auto fmt = apeiron::systems::detect_format(file);
      auto docs = apeiron::systems::read_structured_documents(
          file, fmt, mapping, partial ? &rejections : nullptr);
      if (!docs) {
        std::cerr << "Error: " << docs.error() << "\n";
        return 1;
      }
      for (auto &d : *docs) {
        documents.push_back(std::move(d));
      }
    }
  } else {
    if (!std::filesystem::exists(input_path)) {
      std::cerr << "Error: input file not found: " << input_path << "\n";
      return 1;
    }
    std::filesystem::path file(input_path);
    input_files.push_back(file);
    auto fmt = apeiron::systems::detect_format(file);
    auto docs = apeiron::systems::read_structured_documents(
        file, fmt, mapping, partial ? &rejections : nullptr);
    if (!docs) {
      std::cerr << "Error: " << docs.error() << "\n";
      return 1;
    }
    documents = std::move(*docs);
  }

  if (documents.empty()) {
    std::cerr << "Error: no documents found in input: " << input_path << "\n";
    return 1;
  }
  // ING-01: partial evidence is acknowledged where it is created.
  if (!rejections.empty()) {
    const auto &first = rejections.front();
    std::cerr << "Warning: partial ingest: " << rejections.size()
              << " row(s) rejected (first: " << first.source << " " << first.key
              << ": " << first.reason
              << "); the run is marked partial in the lineage ledger\n";
  }

  // Dimension resolution (T2-07): structured vectors in the input win over
  // the configured default unless --dim was given explicitly, in which
  // case a mismatch is rejected up front.
  uint32_t input_dim = 0;
  for (const auto &d : documents) {
    if (!d.embedding.empty()) {
      input_dim = static_cast<uint32_t>(d.embedding.size());
      break;
    }
  }
  if (input_dim != 0) {
    if (dim_explicit && embed_dim != input_dim) {
      std::cerr << "Error: --dim " << embed_dim
                << " conflicts with input embedding dimension " << input_dim
                << "\n";
      return 1;
    }
    embed_dim = input_dim;
  }

  // Dimension check against an EXISTING output arena, before any writes:
  // open read-only (size derived from the file) and compare the recorded
  // embedding dimension.
  const bool arena_exists = std::filesystem::exists(output_path);
  // Own the target before reading it (review 6ae6cee, finding 2.1): every
  // check below, the resume receipt and the staged copy see the committed
  // arena under this process's writer lock. A dry run writes nothing, so it
  // refuses a target with an unfinished write instead of rolling it back.
  std::optional<apeiron::core::WriterLock> target_lock;
  if (arena_exists && dry_run) {
    output_path = apeiron::core::WriterLock::canonical_path(output_path);
    if (apeiron::core::write_journal_pending(output_path)) {
      std::cerr << "Error: arena " << output_path
                << " has an unfinished write; a dry run does not roll it back. Open it "
                   "writable once (aprn cql -f ARENA --write STATS) or run the ingest\n";
      return 1;
    }
  } else if (arena_exists) {
    if (auto refusal = own_ingest_target(output_path, target_lock)) {
      std::cerr << "Error: " << *refusal << "\n";
      return 1;
    }
  }
  if (arena_exists) {
    try {
      auto file_size = std::filesystem::file_size(output_path);
      apeiron::core::ArenaOptions ro_opts{
          .path = output_path,
          .size_mb = static_cast<std::size_t>(
              (file_size + 1024 * 1024 - 1) / (1024 * 1024)),
          .entity_capacity = 0,
          .create_if_missing = false,
          .read_only = true,
      };
      apeiron::core::HyperArena existing(ro_opts);
      const uint32_t arena_dim = existing.superblock().embedding_dim;
      if (arena_dim != 0 && embed_dim != arena_dim) {
        std::cerr << "Error: embedding dimension " << embed_dim
                  << " does not match arena embedding dimension " << arena_dim
                  << " (" << output_path << ")\n";
        return 1;
      }
    } catch (const std::exception &e) {
      // An unreadable/corrupt target arena fails on the real open below;
      // a dry run has no real open, so surface the error here.
      if (dry_run) {
        std::cerr << "Error: cannot inspect existing arena " << output_path
                  << ": " << e.what() << "\n";
        return 1;
      }
    }
  }

  // Populated-target probe (§18 re-ingest): when the arena already holds
  // indexed entities, the run below routes through a writable session so
  // the engine merge (vector repack + text/graph rebuild) keeps the
  // earlier runs readable instead of clobbering the canonical bases.
  bool populated_target = false;
  {
    auto inspect = inspect_ingest_target(output_path, embed_dim);
    if (inspect && !inspect->refusal.empty()) {
      std::cerr << "Error: " << inspect->refusal << "\n";
      return 1;
    }
    populated_target = inspect && inspect->populated_hnsw;
  }

  // Dry run (T2-08): summarize what would be ingested, write nothing.
  if (dry_run) {
    apeiron::systems::DocumentChunker chunker(
        apeiron::systems::ChunkConfig{chunk_size, chunk_overlap,
                                      min_chunk_len});
    uint32_t chunk_count = 0;
    uint32_t vector_chunks = 0;
    uint32_t metadata_docs = 0;
    for (uint32_t i = 0; i < documents.size(); ++i) {
      auto chunks = chunker.chunk(documents[i].text, i);
      chunk_count += static_cast<uint32_t>(chunks.size());
      if (!documents[i].embedding.empty()) {
        vector_chunks += static_cast<uint32_t>(chunks.size());
      }
      if (!documents[i].metadata_json.empty()) {
        ++metadata_docs;
      }
    }

    std::cout << "Dry run — nothing written.\n"
              << "  Input:        " << input_path
              << (from_directory ? " (directory, recursive)" : "") << "\n"
              << "  Files:        " << input_files.size() << "\n"
              << "  Documents:    " << documents.size() << "\n"
              << "  Chunks:       " << chunk_count << "\n"
              << "  Text column:  " << mapping.text_column << "\n"
              << "  Vectors:      " << vector_chunks
              << (input_dim != 0
                      ? " from input (dim " + std::to_string(input_dim) + ")"
                      : " from embedder (dim " + std::to_string(embed_dim) +
                            ")")
              << "\n"
              << "  Metadata:     " << metadata_docs << " document(s)\n"
              << "  Output arena: "
              << (arena_exists
                      ? "existing " + output_path + " (dim-compatible)"
                      : "would create " + output_path)
              << "\n";
    return 0;
  }

  try {
    // Create embedding provider first (embed_dim was resolved against the
    // input); both ingest routes below share it.
    std::unique_ptr<apeiron::systems::EmbeddingProvider> embedder;
    if (embed_provider == "file" && !embed_file.empty()) {
      embedder =
          std::make_unique<apeiron::systems::FileEmbeddingProvider>(embed_file);
      embed_dim = embedder->dim();
    }
    // A fresh provider per checkpoint (the first is `embedder`).
    const auto make_embedder = [&]() -> std::unique_ptr<apeiron::systems::EmbeddingProvider> {
      if (embed_provider == "external" && !embed_file.empty()) {
        return std::make_unique<apeiron::systems::ExternalEmbeddingProvider>(embed_file, embed_dim);
      }
      return std::make_unique<apeiron::systems::StubEmbeddingProvider>(embed_dim);
    };
    if (!embedder) embedder = make_embedder();

    std::cout << "Ingesting: " << input_path
              << (from_directory
                      ? " (" + std::to_string(input_files.size()) +
                            " files, recursive)"
                      : "")
              << "\n"
              << "  Output arena: " << output_path << "\n"
              << "  Embedder:     " << embedder->name()
              << " (dim=" << embedder->dim() << ")\n"
              << "  Chunk size:   " << chunk_size << "\n"
              << "  Graph k:      " << graph_k << "\n"
              << "  Threads:      " << threads << "\n";
    if (!emodel_name.empty()) {
      std::cout << "  Embed model:  " << emodel_name << "\n";
    }
    if (!hnsw_overrides.empty()) {
      // Construction-time parameters (M, ef_construction, max_layers, seed)
      // take effect when this run creates a FRESH index; ef_search is the
      // runtime knob and applies either way.
      std::cout << "  HNSW (set):  ";
      for (const auto& [key, value] : hnsw_overrides) {
        std::cout << key << "=" << value << " ";
      }
      std::cout << "\n";
    }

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
    // Reproducible HNSW graphs (T2-04): seed 0 = random each run, nonzero
    // = deterministic layer assignment. Defaults to 42 in config.
    icfg.hnsw.seed = static_cast<uint64_t>(cfg.get<int64_t>("hnsw.seed", 42));
    // T2-18: --hnsw-params wins over both config and defaults
    for (const auto& [key, value] : hnsw_overrides) {
      if (key == "M") {
        icfg.hnsw.M = static_cast<uint16_t>(value);
      } else if (key == "ef_construction") {
        icfg.hnsw.ef_construction = static_cast<uint16_t>(value);
      } else if (key == "ef_search") {
        icfg.hnsw.ef_search = static_cast<uint16_t>(value);
      } else if (key == "max_layers") {
        icfg.hnsw.max_layers = static_cast<uint8_t>(value);
      } else if (key == "seed") {
        icfg.hnsw.seed = static_cast<uint64_t>(value);
      }
    }
    if (!hnsw_config_ok(icfg.hnsw, apply_hnsw_selection(cfg, icfg.hnsw))) return 1;
    icfg.threads = threads;
    icfg.partial = partial;
    icfg.embed_model = emodel_name;  // ING-04 representation profile
    icfg.accept_unknown_lineage = accept_unknown_lineage;
    icfg.rejections = rejections;

    // ING-03: --resume treats the lineage ledger as the checkpoint. Sources
    // a compatible earlier run published are skipped; a changed chunker or
    // representation profile refuses; an input already fully recorded is a
    // receipt and writes nothing. Decided before any write.
    if (resume && arena_exists) {
      // The receipt is only as good as the ledger (review 6ae6cee, finding
      // 3.1): a ledger copied from another arena listed sources this one
      // never held, and the resume skipped them as "already recorded". It
      // is read once, under the writer lock, and checked against the
      // digest the arena bound.
      uint64_t bound = 0;
      try {
        const auto bytes = std::filesystem::file_size(output_path);
        apeiron::core::HyperArena existing(apeiron::core::ArenaOptions{
            .path = output_path,
            .size_mb = static_cast<std::size_t>((bytes + (1u << 20) - 1) >> 20),
            .entity_capacity = 0,
            .create_if_missing = false,
            .read_only = true,
        });
        bound = existing.superblock().lineage_digest;
      } catch (const std::exception &e) {
        std::cerr << "Error: --resume cannot read " << output_path << ": "
                  << e.what() << "\n";
        return 1;
      }
      const auto ledger = apeiron::systems::read_ledger(output_path, bound);
      if (!ledger.problem.empty() && !accept_unknown_lineage) {
        std::cerr << "Error: --resume cannot trust the lineage ledger: " << ledger.problem
                  << ". Its receipts would vouch for sources this arena may not hold, so "
                     "nothing was skipped or written. Restore the arena's own companion, or "
                     "pass --accept-unknown-lineage to ingest every source as new\n";
        return 1;
      }
      std::vector<std::string> digests;
      digests.reserve(documents.size());
      for (const auto &d : documents) {
        digests.push_back(apeiron::systems::source_revision(d.text, d.metadata_json, d.embedding));
      }
      const auto plan = apeiron::systems::plan_resume(
          apeiron::systems::recorded_runs(ledger), chunk_size, chunk_overlap,
          min_chunk_len, apeiron::systems::representation_profile(*embedder, icfg), digests);
      if (!plan.refusal.empty()) {
        std::cerr << "Error: " << plan.refusal << "\n";
        return 1;
      }
      const auto receipts = [&plan]() {
        std::string out;
        for (const auto &r : plan.receipts) out += (out.empty() ? "" : ", ") + r.substr(0, 16);
        return out;
      };
      if (plan.skipped == documents.size()) {
        std::cout << "Nothing to ingest: all " << documents.size()
                  << " source(s) are already recorded (run " << receipts()
                  << "); the arena is unchanged.\n";
        return 0;
      }
      if (plan.skipped > 0) {
        std::vector<apeiron::systems::StructuredDocument> rest;
        rest.reserve(documents.size() - plan.skipped);
        for (std::size_t i = 0; i < documents.size(); ++i) {
          if (!plan.skip[i]) rest.push_back(std::move(documents[i]));
        }
        std::cout << "  Resume:       " << plan.skipped << " of " << documents.size()
                  << " source(s) already recorded (run " << receipts() << "); ingesting "
                  << rest.size() << "\n";
        documents = std::move(rest);
      }
    }

    // ING-03 in-run checkpoints: the first N sources take the usual route
    // below (staged copy or fresh file); each later batch of N is then
    // ingested through a writable session under the arena's write journal
    // and recorded as its own lineage run, so an interruption loses at
    // most the batch in progress and --resume continues after the last
    // published one. Batches keep the input order.
    std::vector<std::vector<apeiron::systems::StructuredDocument>> checkpoints;
    const std::size_t total_sources = documents.size();
    if (!dry_run && checkpoint_every > 0 && documents.size() > checkpoint_every) {
      const auto n = static_cast<std::size_t>(checkpoint_every);
      for (std::size_t at = n; at < documents.size(); at += n) {
        const auto end = std::min(documents.size(), at + n);
        checkpoints.emplace_back(std::make_move_iterator(documents.begin() + static_cast<std::ptrdiff_t>(at)),
                                 std::make_move_iterator(documents.begin() + static_cast<std::ptrdiff_t>(end)));
      }
      documents.resize(n);
      std::cout << "  Checkpoints:  " << checkpoints.size() + 1 << " batches of up to " << n
                << " source(s), each published as its own run\n";
    }

    // ARC-03: Ctrl-C asks the run to stop (a second press kills). A stop
    // before the pipeline publishes leaves an existing arena unchanged; a
    // fresh output file this run created also stops during the index
    // build and is deleted.
    apeiron::core::InterruptScope interrupt;
    icfg.control.stop = interrupt.token();
    // An existing arena is extended through a staged copy, so the run can
    // stop anywhere: the copy is discarded.
    icfg.stop_in_index_build = true;
    const std::string target_path = output_path;
    // One writer per arena: the original stays locked (since
    // own_ingest_target) from staging through the rename, so no session
    // saves over it in between.
    StagedArena staged;
    if (arena_exists) {
      std::string err;
      if (!staged.begin(target_path, err)) {
        std::cerr << "Error: " << err << "\n";
        return 1;
      }
      output_path = staged.path();
    }
    // Messages from a staged run name the user's arena, not the copy.
    const auto unstaged = [&](std::string msg) {
      if (!arena_exists) return msg;
      for (std::size_t at; (at = msg.find(output_path)) != std::string::npos;) {
        msg.replace(at, output_path.size(), target_path);
      }
      return msg;
    };
    const auto report_stop = [&]() {
      std::cerr << "\nIngest stopped (interrupted); "
                << (arena_exists ? "the arena is unchanged"
                                 : "the incomplete output was removed")
                << ".\n";
      return 130;
    };
    if (populated_target) {
      // §18 re-ingest route: merge into the populated arena through a
      // writable session — the adopt repacks the canonical vector block,
      // re-derives the text region and rebuilds the graph around the
      // earlier runs, so old and new entities stay searchable.
      auto opts = session_options_from(cfg, "", true);
      opts.graph_k = graph_k;
      auto session = apeiron::ArenaSession::open(output_path, opts);
      if (!session) {
        std::cerr << "Error: cannot open a writable session for: "
                  << output_path << "\n";
        return 1;
      }
      // Provenance args: the same chunker the pipeline uses pre-counts the
      // chunks (each chunk becomes one entity).
      apeiron::systems::DocumentChunker chunker(
          apeiron::systems::ChunkConfig{chunk_size, chunk_overlap,
                                        min_chunk_len});
      uint32_t chunk_count = 0;
      for (uint32_t i = 0; i < documents.size(); ++i) {
        chunk_count += static_cast<uint32_t>(
            chunker.chunk(documents[i].text, i).size());
      }
      std::string args = "{\"input\":\"" + json_escape(input_path) +
                         "\",\"documents\":" +
                         std::to_string(documents.size()) +
                         ",\"chunks\":" + std::to_string(chunk_count) +
                         ",\"entities\":" + std::to_string(chunk_count) +
                         "}";
      auto result = session->ingest_documents(
          documents, std::move(embedder), icfg, "ingest", args,
          [](uint32_t current, uint32_t total) {
            std::cout << "\r  Progress: " << current << " / " << total
                      << " entities" << std::flush;
          });
      if (!result) {
        if (interrupt.interrupted()) return report_stop();
        std::cerr << "\nError: " << unstaged(result.error()) << "\n";
        return 1;
      }
      std::cout << "\n\nIngestion complete:\n"
               << "  Documents read:  " << result->documents_read << "\n"
               << "  Chunks created:  " << result->chunks_created << "\n"
               << "  Entities stored: " << result->entities_stored << "\n"
               << "  HNSW nodes:      " << result->hnsw_nodes << "\n"
               << "  Input vectors:   " << result->structured_vectors << "\n"
               << "  Metadata refs:   " << result->metadata_refs << "\n"
               << (result->metadata_dropped ? "  Warning: metadata of " + std::to_string(result->metadata_dropped) + " passages has no reference (the dense region cannot hold the array; see aprn plan)\n" : std::string())
               << "  Elapsed:         " << result->elapsed_ms << " ms\n"
               << "\nArena totals after merge:\n"
               << "  Entities total:  " << session->live_entities().size()
               << "\n"
               << "  HNSW nodes:      " << session->hnsw().node_count()
               << "\n"
               << "  Graph nodes:     " << session->graph().num_nodes()
               << "\n"
               << "  Graph edges:     " << session->graph().num_edges() / 2
               << "\n"
               << "Merged: vectors repacked, texts and graph rebuilt around "
                  "the earlier runs\n";
      session->arena().flush();
    } else {
      // Fresh target: the raw pipeline path.
      auto arena_size = static_cast<std::size_t>(cfg.get<int>("arena.size_mb", 256));
      auto arena_cap = static_cast<uint64_t>(cfg.get<int>("arena.entity_capacity", 1048576));
      apeiron::core::ArenaOptions arena_opts{
          .path = output_path,
          .size_mb = arena_size,
          .entity_capacity = arena_cap,
      };
      // Declared before the arena so it runs after the arena unmaps.
      struct RemoveOnExit {
        std::string path;
        bool armed = false;
        ~RemoveOnExit() {
          if (!armed) return;
          std::error_code ec;
          std::filesystem::remove(path, ec);
        }
      } discard{output_path};
      apeiron::core::HyperArena arena(arena_opts);

      apeiron::systems::IngestPipeline pipeline(arena, std::move(embedder),
                                                 icfg);
      pipeline.set_progress_callback([](uint32_t current, uint32_t total) {
        std::cout << "\r  Progress: " << current << " / " << total
                  << " entities" << std::flush;
      });

      auto result = pipeline.ingest_structured(documents);
      if (!result) {
        if (interrupt.interrupted()) {
          discard.armed = !arena_exists;
          return report_stop();
        }
        std::cerr << "\nError: " << unstaged(result.error()) << "\n";
        return 1;
      }

      std::cout << "\n\nIngestion complete:\n"
                << "  Documents read:  " << result->documents_read << "\n"
                << "  Chunks created:  " << result->chunks_created << "\n"
                << "  Entities stored: " << result->entities_stored << "\n"
                << "  HNSW nodes:      " << result->hnsw_nodes << "\n"
                << "  Graph nodes:     " << result->graph_nodes << "\n"
                << "  Graph edges:     " << result->graph_edges << "\n"
                << "  Input vectors:   " << result->structured_vectors << "\n"
                << "  Metadata refs:   " << result->metadata_refs << "\n"
               << (result->metadata_dropped ? "  Warning: metadata of " + std::to_string(result->metadata_dropped) + " passages has no reference (the dense region cannot hold the array; see aprn plan)\n" : std::string())
                << "  Elapsed:         " << result->elapsed_ms << " ms\n";

      // T2-01: persist the built graph's edges into the arena's edge store
      // before flushing. save_graph also performs the one-time legacy
      // migration when the target arena predates the edge store.
      {
        auto saved = apeiron::core::EdgeStore::save_graph(arena,
                                                         pipeline.graph());
        if (!saved.ok) {
          std::cerr << "Warning: graph edges not persisted: " << saved.error
                    << "\n";
        } else {
          std::cout << "  Edges persisted: " << saved.stored << " records for "
                    << saved.arcs << " arcs (" << saved.duplicates
                    << " duplicates skipped)\n";
        }
      }

      arena.flush();
    }

    // T2-18: --emodel records the model name in the arena's provenance
    // log (entity 0 marks the arena-level record; the line shape mirrors
    // systems::append_provenance_line's hand-rolled JSONL).
    if (!emodel_name.empty()) {
      std::string args = "{\"model\":\"" + emodel_name +
                         "\",\"dim\":" + std::to_string(embed_dim) +
                         ",\"provider\":\"" + embed_provider + "\"}";
      if (!apeiron::systems::append_provenance_line(output_path, "emodel",
                                                   0, args)) {
        std::cerr << "Warning: --emodel not recorded (provenance log "
                     "unwritable)\n";
      } else {
        std::cout << "Embed model recorded to: " << target_path << ".log\n";
      }
    }
    if (arena_exists) {
      if (const auto problem = staged_arena_problem(output_path)) {
        std::cerr << "Error: " << *problem << "; the original arena is unchanged\n";
        return 1;
      }
      std::string err;
      if (!staged.publish(err)) {
        std::cerr << "Error: " << err << "\n";
        return 1;
      }
    }
    std::cout << "Arena saved to: " << target_path << "\n";
    if (checkpoints.empty()) return 0;

    // Later checkpoints: the session takes the writer lock itself.
    target_lock.reset();
    std::size_t published = documents.size();
    const auto stopped_note = [&](std::size_t batch) {
      return "checkpoint " + std::to_string(batch + 2) + " of " + std::to_string(checkpoints.size() + 1) +
             " was rolled back; " + std::to_string(published) + " of " + std::to_string(total_sources) +
             " source(s) are published in " + target_path +
             ". Run the same command with --resume to continue after them";
    };
    std::cout << "Checkpoint 1 of " << checkpoints.size() + 1 << ": " << published << " of "
              << total_sources << " source(s) published\n";
    auto opts = session_options_from(cfg, "", true);
    opts.graph_k = graph_k;
    std::string why;
    auto session = apeiron::ArenaSession::open(target_path, opts, why);
    if (!session) {
      std::cerr << "Error: cannot reopen " << target_path << " for the next checkpoint: " << why << "; "
                << published << " of " << total_sources
                << " source(s) are published. Run the same command with --resume to continue\n";
      return 1;
    }
    apeiron::systems::DocumentChunker chunker(
        apeiron::systems::ChunkConfig{chunk_size, chunk_overlap, min_chunk_len});
    for (std::size_t b = 0; b < checkpoints.size(); ++b) {
      const auto &batch = checkpoints[b];
      uint32_t chunk_count = 0;
      for (uint32_t i = 0; i < batch.size(); ++i) {
        chunk_count += static_cast<uint32_t>(chunker.chunk(batch[i].text, i).size());
      }
      const std::string args = "{\"input\":\"" + json_escape(input_path) + "\",\"documents\":" +
                               std::to_string(batch.size()) + ",\"chunks\":" + std::to_string(chunk_count) +
                               ",\"entities\":" + std::to_string(chunk_count) + ",\"checkpoint\":" +
                               std::to_string(b + 2) + "}";
      auto result = session->ingest_documents(
          batch, make_embedder(), icfg, "ingest", args, [](uint32_t current, uint32_t total) {
            std::cout << "\r  Progress: " << current << " / " << total << " entities" << std::flush;
          });
      if (!result) {
        if (interrupt.interrupted()) {
          std::cerr << "\nIngest stopped (interrupted): " << stopped_note(b) << ".\n";
          return 130;
        }
        std::cerr << "\nError: " << result.error() << "\n  " << stopped_note(b) << "\n";
        return 1;
      }
      published += batch.size();
      std::cout << "\nCheckpoint " << b + 2 << " of " << checkpoints.size() + 1 << ": " << published
                << " of " << total_sources << " source(s) published"
                << (result->lineage_run.empty() ? std::string()
                                                : " (run " + result->lineage_run.substr(0, 16) + ")")
                << "\n";
    }
    std::cout << "Arena totals: " << session->live_entities().size() << " entities, "
              << session->graph().num_edges() / 2 << " graph edges\n";
    return 0;

  } catch (const std::exception &e) {
    std::cerr << "Error: " << e.what() << "\n";
    return 1;
  }
}

// ============================================================================
// T2-18: programmable data pipelines — `aprn pipeline <steps.toml>`
// ============================================================================
//
// A steps file describes a chain of steps executed in order over ONE arena
// file. Top-level keys: `arena` (default "output.aprn"), `create`
// (default true), `graph_k` (default 10); one [[step]] table per step
// with `action` = ingest | index | edges | info | analyze | export. The
// same schema is consumed by the Python layer
// (apeiron.pipeline.Pipeline.from_toml), so one steps file runs in both
// worlds; the C++ runner additionally honours `chunk_overlap`,
// `threads` and a nested `hnsw` table on ingest steps. Unknown keys are
// tolerated (mirroring the Python layer); wrong-typed values fail the
// step.

/// Read an optional string key from a step table; throws on a wrong type.
std::optional<std::string> step_string(const confy::Value &t,
                                      const std::string &key) {
  auto it = t.find(key);
  if (it == t.end() || it->is_null()) {
    return std::nullopt;
  }
  if (!it->is_string()) {
    throw std::runtime_error("step key '" + key + "' must be a string");
  }
  return it->get<std::string>();
}

/// Read an optional integer key from a step table; throws on a wrong type.
std::optional<long long> step_int(const confy::Value &t,
                                 const std::string &key) {
  auto it = t.find(key);
  if (it == t.end() || it->is_null()) {
    return std::nullopt;
  }
  if (!it->is_number_integer()) {
    throw std::runtime_error("step key '" + key + "' must be an integer");
  }
  return it->get<long long>();
}

/// One `ingest` step: the legacy provider pipeline over the arena
/// (mirrors cmd_ingest's engine section).
void pipeline_step_ingest(const confy::Value &t,
                          const std::string &arena_path, bool create,
                          uint32_t pipe_graph_k,
                          const confy::Config &cfg) {
  auto input_opt = step_string(t, "input");
  if (!input_opt || input_opt->empty()) {
    throw std::runtime_error("ingest step needs input=");
  }
  const std::string input_path = *input_opt;
  const std::string provider = step_string(t, "provider").value_or("stub");
  const std::string embeddings =
      step_string(t, "embeddings").value_or("");
  const std::string command = step_string(t, "command").value_or("");
  const std::string emodel = step_string(t, "emodel").value_or("");
  if (provider != "stub" && provider != "file" &&
      provider != "external") {
    throw std::runtime_error("unknown provider '" + provider + "'");
  }
  if (provider == "file" && embeddings.empty()) {
    throw std::runtime_error("provider 'file' needs embeddings=");
  }
  if (provider == "external" && command.empty()) {
    throw std::runtime_error("provider 'external' needs command=");
  }

  // Config defaults first, then the step table (mirrors cmd_ingest's order).
  uint32_t embed_dim =
      static_cast<uint32_t>(cfg.get<int>("ingest.embedding_dim", 128));
  const uint32_t embed_dim_global =
      static_cast<uint32_t>(cfg.get<int>("embedding.dimension", 128));
  if (embed_dim == 128 && embed_dim_global != 128) {
    embed_dim = embed_dim_global; // prefer the global setting
  }
  bool dim_explicit = false;
  if (auto dim = step_int(t, "dim")) {
    embed_dim = static_cast<uint32_t>(*dim);
    dim_explicit = true;
  }
  uint32_t chunk_size =
      static_cast<uint32_t>(cfg.get<int>("ingest.chunk_size", 512));
  if (auto v = step_int(t, "chunk_size")) {
    chunk_size = static_cast<uint32_t>(*v);
  }
  uint32_t chunk_overlap =
      static_cast<uint32_t>(cfg.get<int>("ingest.chunk_overlap", 64));
  if (auto v = step_int(t, "chunk_overlap")) {
    chunk_overlap = static_cast<uint32_t>(*v);
  }
  const uint32_t min_chunk_len =
      static_cast<uint32_t>(cfg.get<int>("ingest.min_chunk_len", 32));
  uint32_t graph_k = pipe_graph_k;
  if (auto v = step_int(t, "graph_k")) {
    graph_k = static_cast<uint32_t>(*v);
  }
  uint32_t threads = static_cast<uint32_t>(cfg.get<int>("ingest.threads", 1));
  if (auto v = step_int(t, "threads")) {
    threads = static_cast<uint32_t>(*v);
  }

  // Collect and parse every document before touching the arena (T2-08).
  apeiron::systems::FieldMapping mapping; // built-in "text" convention
  std::vector<apeiron::systems::StructuredDocument> documents;
  if (input_path == "-") {
    auto docs = apeiron::systems::read_documents_stream(std::cin, mapping);
    if (!docs) {
      throw std::runtime_error(docs.error());
    }
    documents = std::move(*docs);
  } else if (std::filesystem::is_directory(input_path)) {
    auto files = apeiron::systems::collect_input_files(input_path, {});
    if (!files) {
      throw std::runtime_error(files.error());
    }
    for (const auto &file : *files) {
      auto fmt = apeiron::systems::detect_format(file);
      auto docs =
          apeiron::systems::read_structured_documents(file, fmt, mapping);
      if (!docs) {
        throw std::runtime_error(docs.error());
      }
      for (auto &d : *docs) {
        documents.push_back(std::move(d));
      }
    }
  } else {
    if (!std::filesystem::exists(input_path)) {
      throw std::runtime_error("input file not found: " + input_path);
    }
    std::filesystem::path file(input_path);
    auto fmt = apeiron::systems::detect_format(file);
    auto docs =
        apeiron::systems::read_structured_documents(file, fmt, mapping);
    if (!docs) {
      throw std::runtime_error(docs.error());
    }
    documents = std::move(*docs);
  }
  if (documents.empty()) {
    throw std::runtime_error("no documents found in input: " + input_path);
  }

  // Structured vectors in the input win over the configured default.
  uint32_t input_dim = 0;
  for (const auto &d : documents) {
    if (!d.embedding.empty()) {
      input_dim = static_cast<uint32_t>(d.embedding.size());
      break;
    }
  }
  if (input_dim != 0) {
    if (dim_explicit && embed_dim != input_dim) {
      throw std::runtime_error(
          "dim " + std::to_string(embed_dim) +
          " conflicts with input embedding dimension " +
          std::to_string(input_dim));
    }
    embed_dim = input_dim;
  }

  // Existing-arena dimension check + populated-target probe, then
  // create/append. A populated target routes through the session merge
  // (§18 re-ingest); a refusal (dimension mismatch or non-contiguous
  // live entity ids) fails the step. The target is owned first (review
  // 6ae6cee, finding 2.1): locked, and an unfinished write rolled back.
  std::optional<apeiron::core::WriterLock> target_lock;
  if (std::filesystem::exists(arena_path)) {
    std::string owned = arena_path;
    if (auto refusal = own_ingest_target(owned, target_lock)) {
      throw std::runtime_error(*refusal);
    }
  }
  auto inspect = inspect_ingest_target(arena_path, embed_dim);
  if (inspect && !inspect->refusal.empty()) {
    throw std::runtime_error(inspect->refusal);
  }
  if (!inspect && !create) {
    throw std::runtime_error("arena does not exist: " + arena_path);
  }

  std::unique_ptr<apeiron::systems::EmbeddingProvider> embedder;
  if (provider == "file") {
    embedder = std::make_unique<apeiron::systems::FileEmbeddingProvider>(
        embeddings);
    embed_dim = embedder->dim();
  } else if (provider == "external") {
    embedder =
        std::make_unique<apeiron::systems::ExternalEmbeddingProvider>(
            command, embed_dim);
  } else {
    embedder =
        std::make_unique<apeiron::systems::StubEmbeddingProvider>(embed_dim);
  }

  std::cout << "  Input:        " << input_path << "\n"
            << "  Output arena: " << arena_path << "\n"
            << "  Embedder:     " << embedder->name()
            << " (dim=" << embedder->dim() << ")\n"
            << "  Chunk size:   " << chunk_size << "\n"
            << "  Graph k:      " << graph_k << "\n"
            << "  Threads:      " << threads << "\n";
  if (!emodel.empty()) {
    std::cout << "  Embed model:  " << emodel << "\n";
  }

  apeiron::systems::IngestConfig icfg;
  icfg.chunk.chunk_size = chunk_size;
  icfg.chunk.chunk_overlap = chunk_overlap;
  icfg.chunk.min_chunk_len = min_chunk_len;
  icfg.build_graph = true;
  icfg.graph_k = graph_k;
  icfg.hnsw.M = static_cast<uint16_t>(cfg.get<int>("hnsw.M", 16));
  icfg.hnsw.ef_construction =
      static_cast<uint16_t>(cfg.get<int>("hnsw.ef_construction", 200));
  icfg.hnsw.ef_search =
      static_cast<uint16_t>(cfg.get<int>("hnsw.ef_search", 50));
  icfg.hnsw.max_layers =
      static_cast<uint8_t>(cfg.get<int>("hnsw.max_layers", 6));
  icfg.hnsw.seed = static_cast<uint64_t>(cfg.get<int64_t>("hnsw.seed", 42));
  // Nested [hnsw] step table overrides each present key (canonical names).
  if (auto it = t.find("hnsw"); it != t.end() && !it->is_null()) {
    if (!it->is_object()) {
      throw std::runtime_error("step key 'hnsw' must be a table");
    }
    auto hnsw_int = [&it](const std::string &key) {
      auto v = step_int(*it, key);
      if (v && *v < 0) {
        throw std::runtime_error("hnsw key '" + key +
                               "' must be non-negative");
      }
      return v;
    };
    if (auto v = hnsw_int("M")) {
      icfg.hnsw.M = static_cast<uint16_t>(*v);
    }
    if (auto v = hnsw_int("ef_construction")) {
      icfg.hnsw.ef_construction = static_cast<uint16_t>(*v);
    }
    if (auto v = hnsw_int("ef_search")) {
      icfg.hnsw.ef_search = static_cast<uint16_t>(*v);
    }
    if (auto v = hnsw_int("max_layers")) {
      icfg.hnsw.max_layers = static_cast<uint8_t>(*v);
    }
    if (auto v = hnsw_int("seed")) {
      icfg.hnsw.seed = static_cast<uint64_t>(*v);
    }
  }
  if (const std::string why = [&] {
        const std::string sel = apply_hnsw_selection(cfg, icfg.hnsw);
        return sel.empty() ? icfg.hnsw.error() : sel;
      }();
      !why.empty()) {
    throw std::runtime_error(why);
  }
  icfg.threads = threads;
  icfg.embed_model = emodel;  // ING-04: the declared model joins the profile

  if (inspect && inspect->populated_hnsw) {
    // §18 re-ingest route: the same writable-session merge cmd_ingest
    // uses for populated targets. adopt_ingest persists the merged
    // graph's edges itself, so there is no separate save_graph here.
    auto opts = session_options_from(cfg, "", true);
    opts.graph_k = graph_k;
    target_lock.reset();  // the session takes the writer lock itself
    auto session = apeiron::ArenaSession::open(arena_path, opts);
    if (!session) {
      throw std::runtime_error("cannot open a writable session for: " +
                              arena_path);
    }
    apeiron::systems::DocumentChunker chunker(
        apeiron::systems::ChunkConfig{chunk_size, chunk_overlap,
                                      min_chunk_len});
    uint32_t chunk_count = 0;
    for (uint32_t i = 0; i < documents.size(); ++i) {
      chunk_count += static_cast<uint32_t>(
          chunker.chunk(documents[i].text, i).size());
    }
    std::string args = "{\"input\":\"" + json_escape(input_path) +
                       "\",\"documents\":" +
                       std::to_string(documents.size()) +
                       ",\"chunks\":" + std::to_string(chunk_count) +
                       ",\"entities\":" + std::to_string(chunk_count) +
                       "}";
    auto result = session->ingest_documents(
        documents, std::move(embedder), icfg, "ingest", args,
        [](uint32_t current, uint32_t total) {
          std::cout << "\r  Progress: " << current << " / " << total
                    << " entities" << std::flush;
        });
    if (!result) {
      std::cout << "\n";
      throw std::runtime_error(result.error());
    }
    std::cout << "\n\nIngestion complete:\n"
             << "  Documents read:  " << result->documents_read << "\n"
             << "  Chunks created:  " << result->chunks_created << "\n"
             << "  Entities stored: " << result->entities_stored << "\n"
             << "  HNSW nodes:      " << result->hnsw_nodes << "\n"
             << "  Elapsed:         " << result->elapsed_ms << " ms\n"
             << "\nArena totals after merge:\n"
             << "  Entities total:  " << session->live_entities().size()
             << "\n"
             << "  HNSW nodes:      " << session->hnsw().node_count()
             << "\n"
             << "  Graph nodes:     " << session->graph().num_nodes() << "\n"
             << "  Graph edges:     " << session->graph().num_edges() / 2
             << "\n"
             << "Merged: vectors repacked, texts and graph rebuilt around "
                "the earlier runs\n";
    session->arena().flush();
  } else {
    // Fresh target: the raw pipeline path.
    auto arena_size =
        static_cast<std::size_t>(cfg.get<int>("arena.size_mb", 256));
    auto arena_cap =
        static_cast<uint64_t>(cfg.get<int>("arena.entity_capacity", 1048576));
    apeiron::core::ArenaOptions arena_opts{
        .path = arena_path,
        .size_mb = arena_size,
        .entity_capacity = arena_cap,
    };
    apeiron::core::HyperArena arena(arena_opts);

    apeiron::systems::IngestPipeline pipeline(arena, std::move(embedder),
                                               icfg);
    pipeline.set_progress_callback([](uint32_t current, uint32_t total) {
      std::cout << "\r  Progress: " << current << " / " << total
                << " entities" << std::flush;
    });

    auto result = pipeline.ingest_structured(documents);
    if (!result) {
      std::cout << "\n";
      throw std::runtime_error(result.error());
    }

    std::cout << "\n\nIngestion complete:\n"
              << "  Documents read:  " << result->documents_read << "\n"
              << "  Chunks created:  " << result->chunks_created << "\n"
              << "  Entities stored: " << result->entities_stored << "\n"
              << "  HNSW nodes:      " << result->hnsw_nodes << "\n"
              << "  Graph edges:     " << result->graph_edges << "\n"
              << "  Elapsed:         " << result->elapsed_ms << " ms\n";

    // T2-01: persist the built graph's edges before flushing.
    {
      auto saved =
          apeiron::core::EdgeStore::save_graph(arena, pipeline.graph());
      if (!saved.ok) {
        std::cerr << "Warning: graph edges not persisted: " << saved.error
                  << "\n";
      } else {
        std::cout << "  Edges persisted: " << saved.stored << " records for "
                  << saved.arcs << " arcs (" << saved.duplicates
                  << " duplicates skipped)\n";
      }
    }

    arena.flush();
  }

  // emodel: the same provenance record shape as `aprn ingest --emodel`.
  if (!emodel.empty()) {
    std::string args = "{\"model\":\"" + emodel +
                       "\",\"dim\":" + std::to_string(embed_dim) +
                       ",\"provider\":\"" + provider + "\"}";
    if (!apeiron::systems::append_provenance_line(arena_path, "emodel", 0,
                                                   args)) {
      std::cerr << "Warning: emodel not recorded (provenance log "
                   "unwritable)\n";
    } else {
      std::cout << "  Embed model recorded to: " << arena_path << ".log\n";
    }
  }
}

/// One `index` step: open a writable session and adjust the runtime HNSW
/// knob. Construction-time parameters (M, ef_construction, max_layers,
/// seed) only apply when the index is first created — on the ingest
/// step's fresh arena; ef_search is the runtime-adjustable one.
void pipeline_step_index(const confy::Value &t,
                         const std::string &arena_path,
                         const confy::Config &cfg) {
  auto opts = session_options_from(cfg, /*embed_cmd=*/"",
                                 /*writable=*/true);
  auto session = apeiron::ArenaSession::open(arena_path, opts);
  if (!session) {
    throw std::runtime_error("cannot open a session for: " + arena_path +
                             " (run ingest first)");
  }
  if (auto ef = step_int(t, "ef_search")) {
    if (*ef < 0) {
      throw std::runtime_error("ef_search must be non-negative");
    }
    session->hnsw().set_ef_search(static_cast<uint16_t>(*ef));
    std::cout << "  ef_search set to " << *ef << "\n";
  }
  std::cout << "  HNSW nodes: " << session->hnsw().node_count() << "\n";
}

/// One `edges` step: rebuild the k-NN graph from HNSW search (the session
/// open's rebuild path, ArenaSession.cpp) and persist the edge store.
void pipeline_step_edges(const confy::Value &t,
                         const std::string &arena_path,
                         const confy::Config &cfg, uint32_t pipe_graph_k) {
  const uint32_t k =
      static_cast<uint32_t>(step_int(t, "k").value_or(pipe_graph_k));
  auto opts = session_options_from(cfg, /*embed_cmd=*/"",
                                 /*writable=*/true);
  auto session = apeiron::ArenaSession::open(arena_path, opts);
  if (!session) {
    throw std::runtime_error("cannot open a session for: " + arena_path +
                             " (run ingest first)");
  }
  auto &graph = session->graph();
  auto &hnsw = session->hnsw();
  const auto &live = session->live_entities();
  const uint32_t n = static_cast<uint32_t>(live.size());
  graph.clear_edges();
  uint32_t added = 0;
  for (uint32_t i = 0; i < n; ++i) {
    const float *vec = session->get_vector(live[i]);
    if (!vec) {
      continue; // live entity without a vector in the block
    }
    auto results = hnsw.search(vec, k);
    for (const auto &r : results) {
      auto node = session->node_of(r.entity_id);
      if (!node || *node == i || *node >= n) {
        continue;
      }
      const float len = hnsw.analysis_length(vec, r.entity_id, r.distance);
      if (graph.add_edge(i, *node, 1.0f / (1.0f + len), len,
                        apeiron::core::EdgeType::HNSW)) {
        ++added;
      }
    }
  }
  if (!session->persist_edges()) {
    throw std::runtime_error(
        "edge persistence failed (edge store unavailable)");
  }
  session->arena().flush();
  std::cout << "  Rebuilt " << added << " directed edges (k=" << k << ", "
            << n << " nodes)\n";
}

/// One `info` step: the read-only arena summary (same output as
/// `aprn info <arena>`).
void pipeline_step_info(const std::string &arena_path) {
  if (cmd_info(arena_path) != 0) {
    throw std::runtime_error("info failed for: " + arena_path);
  }
}

/// One `analyze` step: run CQL statements against the arena through the
/// Executor (the same execution path as `aprn cql -f <arena>`).
void pipeline_step_analyze(const confy::Value &t,
                          const std::string &arena_path,
                          const confy::Config &cfg) {
  std::vector<std::string> queries;
  if (auto it = t.find("queries"); it != t.end() && !it->is_null()) {
    if (!it->is_array()) {
      throw std::runtime_error(
          "step key 'queries' must be an array of strings");
    }
    for (const auto &q : *it) {
      if (!q.is_string()) {
        throw std::runtime_error(
            "step key 'queries' entries must be strings");
      }
      queries.push_back(q.get<std::string>());
    }
  }
  if (queries.empty()) {
    if (auto q = step_string(t, "query")) {
      queries.push_back(*q);
    }
  }
  if (queries.empty()) {
    throw std::runtime_error("analyze step needs query= or queries=[...]");
  }

  auto opts = session_options_from(cfg, /*embed_cmd=*/"",
                                 /*writable=*/true);
  auto session = apeiron::ArenaSession::open(arena_path, opts);
  if (!session) {
    throw std::runtime_error("cannot open a session for: " + arena_path +
                             " (run ingest first)");
  }
  apeiron::query::Executor executor(session->executor_context());
  for (const auto &q : queries) {
    auto result = executor.run(q);
    std::cout << result.format() << "\n";
    if (!result.success) {
      throw std::runtime_error("CQL failed: '" + q +
                              "': " + result.message);
    }
  }
  session->arena().flush();
}

/// One `export` step: dump the session graph as JSON/CSV via
/// session_graph_export as-is (x/y columns for stored Embed2D points
/// appear under the same presence rule as the Python layer's export).
void pipeline_step_export(const confy::Value &t,
                          const std::string &arena_path,
                          const confy::Config &cfg) {
  const std::string dest = step_string(t, "path").value_or("-");
  const std::string format_str =
      step_string(t, "format").value_or("json");
  apeiron::ExportFormat format;
  if (format_str == "csv" || format_str == "CSV") {
    format = apeiron::ExportFormat::CSV;
  } else if (format_str == "json" || format_str == "JSON") {
    format = apeiron::ExportFormat::JSON;
  } else {
    throw std::runtime_error("unknown export format '" + format_str +
                            "' (expected csv or json)");
  }
  auto opts = session_options_from(cfg, /*embed_cmd=*/"",
                                 /*writable=*/true);
  auto session = apeiron::ArenaSession::open(arena_path, opts);
  if (!session) {
    throw std::runtime_error("cannot open a session for: " + arena_path +
                             " (run ingest first)");
  }
  const std::string payload =
      apeiron::session_graph_export(*session, format,
                                    opts.snippet_max_len);
  // CSV text already ends with its final row newline; JSON gets one here.
  const char *tail = (format == apeiron::ExportFormat::JSON) ? "\n" : "";
  if (dest == "-") {
    std::cout << payload << tail;
    return;
  }
  const std::string whole = payload + tail;
  if (auto why = apeiron::core::publish_atomically(dest, std::as_bytes(std::span<const char>(whole))))
    throw std::runtime_error("cannot write to: " + dest + " (" + *why + ")");
  std::cout << "  Wrote " << session->graph().num_nodes() << " nodes and "
            << session->graph().num_edges() << " directed edges to: "
            << dest << "\n";
}

/// `aprn pipeline <steps.toml> [--config path]` — parse the steps file,
/// print per-step progress, and execute the chain in order. Any failing
/// step stops the run with exit 1.
int cmd_pipeline(int argc, char *argv[]) {
  if (argc < 3) {
    std::cerr << "Error: usage: aprn pipeline <steps.toml> "
                 "[--config path]\n";
    return 1;
  }
  const std::string steps_path = argv[2];
  std::string config_path;
  for (int i = 3; i < argc; ++i) {
    std::string arg = argv[i];
    if (arg == "--config" && i + 1 < argc) {
      config_path = argv[++i];
    } else {
      std::cerr << "Error: unknown option: " << arg << "\n";
      std::cerr << "Error: usage: aprn pipeline <steps.toml> "
                   "[--config path]\n";
      return 1;
    }
  }
  if (!std::filesystem::exists(steps_path)) {
    std::cerr << "Error: steps file not found: " << steps_path << "\n";
    return 1;
  }

  try {
    confy::LoadOptions spec_opts;
    spec_opts.file_path = steps_path;
    spec_opts.prefix = std::nullopt; // no environment loading
    spec_opts.load_dotenv_file = false;
    confy::Config spec = confy::Config::load(spec_opts);

    const std::string arena_path =
        spec.get<std::string>("arena", "output.aprn");
    const bool create = spec.get<bool>("create", true);
    const uint32_t pipe_graph_k =
        static_cast<uint32_t>(spec.get<int>("graph_k", 10));

    auto steps_opt = spec.get_optional("step");
    if (!steps_opt || !steps_opt->is_array() || steps_opt->empty()) {
      std::cerr << "Error: no [[step]] entries in " << steps_path << "\n";
      return 1;
    }
    const auto &steps = *steps_opt;
    const auto cfg = load_config(config_path);

    for (std::size_t si = 0; si < steps.size(); ++si) {
      const auto &t = steps[si];
      if (!t.is_object()) {
        std::cerr << "Error: step " << (si + 1)
                  << " must be a [[step]] table\n";
        return 1;
      }
      auto action_it = t.find("action");
      if (action_it == t.end() || !action_it->is_string()) {
        std::cerr << "Error: step " << (si + 1)
                  << " needs action = ingest|index|edges|info|analyze|"
                     "export\n";
        return 1;
      }
      const std::string action = action_it->get<std::string>();
      std::cout << "[pipeline] step " << (si + 1) << "/" << steps.size()
                << ": " << action << "\n";
      try {
        if (action == "ingest") {
          pipeline_step_ingest(t, arena_path, create, pipe_graph_k, cfg);
        } else if (action == "index") {
          pipeline_step_index(t, arena_path, cfg);
        } else if (action == "edges") {
          pipeline_step_edges(t, arena_path, cfg, pipe_graph_k);
        } else if (action == "info") {
          pipeline_step_info(arena_path);
        } else if (action == "analyze") {
          pipeline_step_analyze(t, arena_path, cfg);
        } else if (action == "export") {
          pipeline_step_export(t, arena_path, cfg);
        } else {
          throw std::runtime_error(
              "unknown pipeline action '" + action +
              "' (expected one of ingest, index, edges, info, analyze, "
              "export)");
        }
      } catch (const std::exception &e) {
        std::cerr << "Error: step " << (si + 1) << " (" << action
                  << "): " << e.what() << "\n";
        return 1;
      }
    }
    return 0;
  } catch (const std::exception &e) {
    std::cerr << "Error: " << e.what() << "\n";
    return 1;
  }
}

/// Build a PhysarumConfig from the [physarum] config section: the outer
/// update cap and the update rate eta of the unit-flow model. The
/// fixed-pressure keys decay_rate and adaptation_step were retired in
/// wave 18 (spec PTH-02). A config file that sets them is refused before
/// dispatch (apeiron/ConfigKeys.hpp); an APRN_PHYSARUM_* environment
/// override, which the registry does not check, still gets this warning.
apeiron::systems::PhysarumConfig physarum_from_config(
    const confy::Config &cfg) {
  apeiron::systems::PhysarumConfig p;
  p.iterations =
      static_cast<uint32_t>(cfg.get<int>("physarum.iterations", 200));
  p.eta = cfg.get<double>("physarum.eta", 0.2);
  for (const char *retired :
       {"physarum.decay_rate", "physarum.adaptation_step"}) {
    if (cfg.contains(retired)) {
      std::cerr << "Warning: " << retired
                << " is retired (fixed-pressure Physarum); use physarum.eta\n";
    }
  }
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
/// `writable` is set only by `cql --write` / `shell --write` (T2-15).
/// `--graph NAME`: use the named disposable projection as the graph.
apeiron::ArenaSession::Options with_graph(apeiron::ArenaSession::Options opts,
                                          const std::string &graph_name) {
  opts.projection_name = graph_name;
  return opts;
}

apeiron::ArenaSession::Options session_options_from(
    const confy::Config &cfg, const std::string &embed_cmd,
    bool writable, const std::string &embed_model) {
  apeiron::ArenaSession::Options opts;
  // Query sessions never mutate the arena file (PREDICT and the automata
  // runner mutate the in-memory graph only), so open read-only — read-only
  // arenas stay usable instead of silently falling back to the demo graph.
  // --write (T2-15) opts in: DML then runs through the Curation /
  // ArenaSession path, which appends provenance and persists.
  opts.read_only = !writable;
  opts.graph_k = static_cast<uint32_t>(cfg.get<int>("ingest.graph_k", 10));
  opts.embed_cmd = embed_cmd;
  opts.embed_model = embed_model;  // ING-04 declared model for LOAD/INSERT
  opts.snippet_max_len =
      static_cast<std::size_t>(cfg.get<int>("query.snippet_max_len", 120));
  opts.homology_sample_cap = static_cast<std::size_t>(
      cfg.get<int>("query.homology_sample_cap", 500));
  opts.graph_rerank_weight =
      static_cast<float>(cfg.get<double>("query.graph_rerank_weight", 0.15));
  opts.graph_rerank_predicted_bonus = static_cast<float>(
      cfg.get<double>("query.graph_rerank_predicted_bonus", 0.0));
  opts.deadline_ms = static_cast<uint64_t>(
      std::max<int64_t>(0, cfg.get<int64_t>("query.deadline_ms", 0)));
  // CQL-02 limits (0 disables one; negative values read as 0).
  const auto limit_key = [&cfg](const char *key, int64_t fallback) {
    return static_cast<uint32_t>(std::clamp<int64_t>(cfg.get<int64_t>(key, fallback), 0,
                                                     UINT32_MAX));
  };
  opts.limits.max_rows = limit_key("query.max_rows", 10000);
  opts.limits.max_statement_bytes = limit_key("query.max_statement_bytes", 65536);
  opts.limits.max_tokens = limit_key("query.max_tokens", 100000);
  opts.limits.max_ast_depth = limit_key("query.max_ast_depth", 64);
  opts.limits.max_plan_work = static_cast<uint64_t>(
      std::max<int64_t>(0, cfg.get<int64_t>("query.max_plan_work", 4000000000LL)));
  opts.physarum = physarum_from_config(cfg);
  opts.community = community_from_config(cfg);
  return opts;
}

/// T2-15: wire the executor context's DML hooks to the Curation system
/// and the session's own mutation entry points. Called ONLY when --write
/// was given AND an arena session actually opened; default sessions leave
/// the hooks unset, so every DML statement reports the pinned
/// "arena opened read-only: use --write to enable DML" error (and the
/// demo fallback keeps its hooks unset for the same reason).
void wire_mutation_hooks(apeiron::query::ExecutorContext &ctx,
                         apeiron::ArenaSession &session) {
  using apeiron::query::ExecutorContext;
  ctx.link = [&session](apeiron::EntityId a, apeiron::EntityId b,
                        float weight,
                        uint8_t type) -> ExecutorContext::MutationResult {
    apeiron::systems::AssertOptions opts;
    opts.actor = "cql";
    return apeiron::systems::link_typed(session, a, b, weight, type, opts);
  };
  ctx.unlink_assertion = [&session](uint64_t id) -> ExecutorContext::MutationResult {
    return apeiron::systems::unlink_assertion(session, id, "", "cql");
  };
  ctx.unlink = [&session](apeiron::EntityId a, apeiron::EntityId b,
                         int type) -> ExecutorContext::MutationResult {
    if (type == ExecutorContext::kUnlinkAll) {
      return apeiron::systems::unlink(session, a, b);
    }
    return apeiron::systems::unlink_relation(session, a, b,
                                             static_cast<uint8_t>(type));
  };
  ctx.delete_entity = [&session](
      apeiron::EntityId id) -> ExecutorContext::MutationResult {
    return apeiron::systems::delete_entity(session, id);
  };
  ctx.insert_node = [&session](
      const std::string &text, const std::vector<float> &vector,
      bool has_vector, const std::string &metadata, bool has_metadata)
      -> std::expected<apeiron::EntityId, std::string> {
    return session.insert_node(text, vector, has_vector, metadata,
                              has_metadata);
  };
  ctx.load = [&session](const std::string &path, const std::string &label,
                       const std::string &mapping_path, bool has_dim,
                       uint32_t dim,
                       const apeiron::core::OpControl &control)
      -> ExecutorContext::MutationResult {
    return session.load_file(path, label, mapping_path, has_dim, dim, control);
  };
  ctx.set_metadata = [&session](
      apeiron::EntityId id,
      const std::string &json) -> ExecutorContext::MutationResult {
    return apeiron::systems::edit_meta(session, id, json);
  };
  ctx.set_tag = [&session](apeiron::EntityId id,
                          const std::string &tag) -> ExecutorContext::MutationResult {
    return apeiron::systems::set_tags(
        session, id, std::span<const std::string>{&tag, 1});
  };
  ctx.add_note = [&session](apeiron::EntityId id,
                           const std::string &note) -> ExecutorContext::MutationResult {
    return apeiron::systems::add_note(session, id, note);
  };
}

/// Tier-3 (viz spec §2.2/§5.4): bind the EXPORT SNAPSHOT hook to the
/// live session. Called for EVERY successfully opened session — read-only
/// included — because the statement only reads the session and writes
/// its target file (unlike the DML hooks, gated on --write). Bound
/// post-open, not inside ArenaSession::open(), because the hook
/// captures the ArenaSession& and open() returns the session by value
/// (a move would dangle the capture; after open() the optional owns a
/// stable object).
void wire_snapshot_export(apeiron::query::ExecutorContext &ctx,
                          apeiron::ArenaSession &session) {
  using apeiron::query::ExecutorContext;
  ctx.export_snapshot =
      [&session](const std::string &path, const std::string &format,
                  bool include_layout,
                  const apeiron::core::GraphSnapshot::Results &results)
          -> ExecutorContext::MutationResult {
    try {
      auto snap = apeiron::core::GraphSnapshot::from_session(
          session, results, include_layout);
      snap.arena_path = session.arena_path();
      if (format == "json")
        snap.write_json(path);
      else
        snap.write_msgpack(path);
      return "snapshot: " + std::to_string(snap.nodes.size()) +
             " nodes, " + std::to_string(snap.edges.size()) +
             " edges -> " + path;
    } catch (const std::exception &e) {
      return std::unexpected(std::string("snapshot write failed: ") +
                             e.what());
    }
  };
}

/// Exit status of a dialect-2 diagnostic (spec UX-01): 2 syntax or
/// configuration, 4 unavailable capability, 5 limit, 6 stale or conflict.
int cql2_exit(const apeiron::query::cql2::Diagnostic &d) {
  return apeiron::query::cql2::exit_code_for(d.code);
}

/// A diagnostic for people: location, the line with a caret, expectation
/// and hint.
std::string cql2_render(const apeiron::query::cql2::Diagnostic &d,
                        std::string_view text) {
  std::ostringstream out;
  out << "error[" << d.code << "] " << d.stage;
  if (d.span) out << " at " << d.line << ":" << d.column;
  out << ": " << d.message << "\n";
  if (d.span) {
    const std::size_t b = std::min<std::size_t>(d.span->begin, text.size());
    std::size_t ls = text.rfind('\n', b == 0 ? 0 : b - 1);
    ls = (ls == std::string_view::npos || b == 0) ? 0 : ls + 1;
    if (b > 0 && text[b - 1] == '\n') ls = b;
    std::size_t le = text.find('\n', b);
    if (le == std::string_view::npos) le = text.size();
    out << "  " << text.substr(ls, le - ls) << "\n  ";
    // Caret under the span, one per code point.
    const auto width = [&](std::size_t from, std::size_t to) {
      std::size_t n = 0;
      for (std::size_t i = from; i < to && i < text.size(); ++i)
        if ((static_cast<unsigned char>(text[i]) & 0xC0) != 0x80) ++n;
      return n;
    };
    out << std::string(width(ls, b), ' ')
        << std::string(std::max<std::size_t>(1, width(b, std::min<std::size_t>(d.span->end, le))), '^')
        << "\n";
  }
  if (!d.expected.empty()) out << "  expected: " << d.expected << "\n";
  if (!d.hint.empty()) out << "  hint: " << d.hint << "\n";
  std::string r = out.str();
  r.pop_back();
  return r;
}

/// `aprn cql --dialect 2 ...` (spec Part 15): check a statement or a
/// script, or print the registry. Execution of dialect 2 is refused with a
/// capability error until the session that runs it exists.
int cmd_cql2(int argc, char *argv[], const std::string &config_path, bool run_cmd = false) {
  namespace c2 = apeiron::query::cql2;
  std::string query, script_path, arena_path, embed_cmd, embed_model, graph_name;
  std::optional<std::filesystem::path> output_dir;
  bool json_out = false, check_only = false, registry = false, allow_partial = false, log_exposure = false;
  bool allow_degraded = false;
  // aprn run: a script, JSON Lines by default (spec UX-01).
  std::string format = run_cmd ? "jsonl" : "text";
  std::map<std::string, apeiron::systems::RestrictionSpec, std::less<>> restriction_maps;
  std::map<std::string, apeiron::query::cql2::HostFilter, std::less<>> host_filters;
  for (int i = 2; i < argc; ++i) {
    std::string arg = argv[i];
    if (arg == "--dialect" || arg == "--config") {
      ++i;
    } else if (arg == "--check") {
      check_only = true;
    } else if (arg == "--registry") {
      registry = true;
    } else if (arg == "--json") {
      json_out = true;
      format = run_cmd ? "jsonl" : "json";
    } else if (arg == "--format" && i + 1 < argc) {
      const std::string f = argv[++i];
      if (f != "json" && f != "jsonl" && f != "text") {
        std::cerr << "Error: --format is json, jsonl or text\n";
        return 2;
      }
      format = f;
      json_out = f != "text";
    } else if (arg == "--allow-partial") {
      allow_partial = true;
    } else if (arg == "--allow-degraded") {
      allow_degraded = true;
    } else if (arg == "--graph" && i + 1 < argc) {
      graph_name = argv[++i];
    } else if (arg == "--embed-cmd" && i + 1 < argc) {
      embed_cmd = argv[++i];
    } else if (arg == "--emodel" && i + 1 < argc) {
      embed_model = argv[++i];
    } else if (arg == "--script" && i + 1 < argc) {
      script_path = argv[++i];
    } else if (arg == "--output-dir" && i + 1 < argc) {
      output_dir = argv[++i];
    } else if (arg == "--log-exposure") {
      log_exposure = true;
    } else if (arg == "--filter" && i + 1 < argc) {
      // NAME=TERMS: a host-bound filter for SEARCH filter=NAME.
      const std::string spec = argv[++i];
      const auto eq = spec.find('=');
      auto f = eq == std::string::npos || eq == 0 ? std::unexpected(std::string("expected NAME=TERMS"))
                                                  : apeiron::query::cql2::parse_filter(spec.substr(eq + 1));
      if (!f) {
        std::cerr << "Error: --filter " << spec << ": " << f.error() << "\n";
        return 2;
      }
      host_filters.insert_or_assign(spec.substr(0, eq), std::move(*f));
    } else if (arg == "--map" && i + 1 < argc) {
      // NAME=SRC[/TGT[/WEIGHTS]], each a comma list: a restriction map for
      // CONSISTENCY mode=coordinates maps=NAME (STR-03).
      const std::string spec = argv[++i];
      const auto eq = spec.find('=');
      const auto bad = [&spec](const std::string& why) {
        std::cerr << "Error: --map " << spec << ": " << why
                  << " (NAME=0,1,2 or NAME=0,1/2,3 or NAME=0,1/2,3/1,0.5)\n";
        return 2;
      };
      if (eq == std::string::npos || eq == 0) return bad("no NAME=");
      std::vector<std::string> parts;
      for (std::size_t at = eq + 1;;) {
        const auto slash = spec.find('/', at);
        parts.push_back(spec.substr(at, slash == std::string::npos ? std::string::npos : slash - at));
        if (slash == std::string::npos) break;
        at = slash + 1;
      }
      if (parts.size() > 3) return bad("more than three parts");
      const auto list = [](const std::string& text, auto parse, auto& out) {
        std::size_t at = 0;
        while (at <= text.size()) {
          const auto comma = text.find(',', at);
          const std::string item = text.substr(at, comma == std::string::npos ? std::string::npos : comma - at);
          if (item.empty()) return false;
          char *end = nullptr;
          errno = 0;
          const auto v = parse(item.c_str(), &end);
          if (errno != 0 || *end != '\0') return false;
          out.push_back(v);
          if (comma == std::string::npos) break;
          at = comma + 1;
        }
        return !out.empty();
      };
      const auto as_index = [](const char *p, char **e) -> uint32_t {
        if (*p == '-') { errno = ERANGE; *e = const_cast<char *>(p); return 0; }
        const unsigned long long v = std::strtoull(p, e, 10);
        if (v > UINT32_MAX) errno = ERANGE;
        return static_cast<uint32_t>(v);
      };
      const auto as_weight = [](const char *p, char **e) -> float {
        const float v = std::strtof(p, e);
        if (!std::isfinite(v)) errno = ERANGE;
        return v;
      };
      apeiron::systems::RestrictionSpec rs;
      rs.kind = apeiron::systems::RestrictionSpec::Kind::Coordinates;
      if (!list(parts[0], as_index, rs.source_indices)) return bad("the source coordinates are not a list of indices");
      if (parts.size() > 1 && !list(parts[1], as_index, rs.target_indices))
        return bad("the target coordinates are not a list of indices");
      if (parts.size() > 2 && !list(parts[2], as_weight, rs.weights)) return bad("the weights are not finite numbers");
      if ((!rs.target_indices.empty() && rs.target_indices.size() != rs.source_indices.size()) ||
          (!rs.weights.empty() && rs.weights.size() != rs.source_indices.size()))
        return bad("source, target and weights differ in length");
      restriction_maps.insert_or_assign(spec.substr(0, eq), std::move(rs));
    } else if ((arg == "-f" || arg == "--file") && i + 1 < argc) {
      arena_path = argv[++i];
    } else if (arg.starts_with("--")) {
      std::cerr << "Error: unknown option for --dialect 2: " << arg << "\n";
      return 2;
    } else {
      if (!query.empty()) query += ' ';
      query += arg;
    }
  }
  json_out = json_out || format != "text";
  if (registry) {
    std::cout << c2::registry_json() << "\n";
    return 0;
  }
  if (!arena_path.empty() && !std::filesystem::exists(arena_path)) {
    std::cerr << "Error: arena not found: " << arena_path << "\n";
    return 3;
  }
  if (run_cmd && script_path.empty()) {
    std::cerr << "Error: aprn run needs --script FILE\n";
    return 2;
  }
  const bool script_mode = !script_path.empty();
  if (script_mode && !query.empty()) {
    std::cerr << "Error: give a statement or --script FILE, not both\n";
    return 2;
  }
  if (script_mode) {
    std::ifstream in(script_path, std::ios::binary);
    if (!in) {
      std::cerr << "Error: cannot read script " << script_path << "\n";
      return 3;
    }
    std::ostringstream buf;
    buf << in.rdbuf();
    query = buf.str();
  }
  if (query.empty()) {
    std::cerr << "Error: empty CQL statement. Try: aprn cql --dialect 2 --check HELP\n";
    return 2;
  }
  auto cfg = load_config(config_path);
  const auto limit = [&cfg](const char *key, int64_t fallback, uint64_t cap) {
    const int64_t v = cfg.get<int64_t>(key, fallback);
    return v <= 0 ? cap : std::min<uint64_t>(static_cast<uint64_t>(v), cap);
  };
  c2::Limits limits;
  limits.max_statement_bytes = static_cast<uint32_t>(limit("query.max_statement_bytes", 65536, UINT32_MAX));
  limits.max_tokens = static_cast<uint32_t>(limit("query.max_tokens", 100000, UINT32_MAX));
  limits.max_ast_depth = static_cast<uint32_t>(limit("query.max_ast_depth", 64, UINT32_MAX));
  limits.max_rows = limit("query.max_rows", 10000, UINT64_MAX);
  limits.max_results = limit("query.max_results", 1000, UINT64_MAX);
  limits.homology_max_edges = static_cast<uint32_t>(limit("query.homology_max_edges", 500000, UINT32_MAX));
  limits.homology_max_triangles = static_cast<uint32_t>(limit("query.homology_max_triangles", 200000, UINT32_MAX));
  if (!check_only) {
    // Execute (spec CQL-01): the session checks the whole submission
    // again against its live state, then runs it statement by statement.
    if (arena_path.empty()) {
      std::cerr << "Error: dialect 2 runs against an arena: -f FILE (there is no demo "
                   "fallback); --check needs none\n";
      return 2;
    }
    std::string why;
    std::optional<apeiron::ArenaSession> session;
    try {
      session = apeiron::ArenaSession::open(
          arena_path, with_graph(session_options_from(cfg, embed_cmd, /*writable=*/false, embed_model), graph_name), why);
    } catch (const std::exception &e) {
      why = e.what();
    }
    if (!session) {
      std::cerr << "Error: cannot use arena " << arena_path << ": "
                << (why.empty() ? "it could not be opened" : why) << "\n";
      return 3;
    }
    apeiron::core::InterruptScope interrupt;
    c2::SessionOptions so;
    so.limits = limits;
    so.restriction_maps = restriction_maps;
    so.filters = host_filters;
    so.save_root = output_dir;
    if (log_exposure) so.exposure_log = std::filesystem::path(arena_path);
    so.stop = interrupt.token();
    so.deadline_ms = static_cast<uint64_t>(std::max<int64_t>(0, cfg.get<int64_t>("query.deadline_ms", 0)));
    c2::Session cql(*session, so);
    const auto report = cql.run(query, script_mode);
    int code = 0;
    std::size_t partial = 0, degraded = 0;
    for (const auto &o : report.outcomes) {
      if (json_out) {
        std::cout << o.json << "\n";
      } else if (o.status == "ERROR") {
        if (script_mode) std::cerr << "statement " << o.statement + 1 << ": ";
        std::cerr << (o.diagnostic ? cql2_render(*o.diagnostic, query) : o.text) << "\n";
      } else {
        std::cout << o.text << "\n";
      }
      if (o.status == "PARTIAL") ++partial;
      if (o.status == "DEGRADED") ++degraded;
      if (o.status == "ERROR") code = interrupt.interrupted() ? 130 : o.exit_code;
    }
    std::cout.flush();
    if (format == "json" && script_mode)
      std::cerr << "note: --format json prints one record per line for a script (JSON Lines)\n";
    if (report.statements == 0 && !report.complete)
      std::cerr << "nothing ran: the submission failed its check\n";
    else if (script_mode || !report.complete)
      std::cerr << report.outcomes.size() - (report.complete ? 0 : 1) << " of "
                << report.statements << " statement(s) completed"
                << (report.complete ? "" : "; stopped at the first error, earlier statements stay done")
                << "\n";
    if (code == 0 && partial > 0 && !allow_partial) {
      std::cerr << partial << " partial result(s); --allow-partial accepts them\n";
      code = 5;
    }
    // UX-01: 8 for an unaccepted degradation (a result computed under a
    // declared fallback, such as hybrid search without its dense channel).
    if (code == 0 && degraded > 0 && !allow_degraded) {
      std::cerr << degraded << " degraded result(s); --allow-degraded accepts them\n";
      code = 8;
    }
    return code;
  }
  c2::Environment env;
  env.save_root = output_dir;
  const auto result = c2::check(query, script_mode, env, limits);
  // Echo the dialect and effect set (spec: a dialect boundary).
  std::string effects;
  for (const auto &e : result.effects) effects += (effects.empty() ? "" : ", ") + e;
  if (result.error) {
    if (json_out) {
      std::cout << "{\"dialect\":2,\"ok\":false,\"error\":"
                << c2::diagnostic_json(*result.error) << "}\n";
    } else {
      if (script_mode) std::cerr << "statement " << result.error->statement + 1 << ": ";
      std::cerr << cql2_render(*result.error, query) << "\n";
    }
    return cql2_exit(*result.error);
  }
  if (json_out) {
    apeiron::util::JsonWriter w;
    w.begin_object();
    w.key("dialect"); w.value(static_cast<uint32_t>(c2::kDialect));
    w.key("ok"); w.value(true);
    w.key("effects");
    w.begin_array();
    for (const auto &e : result.effects) w.value(e);
    w.end_array();
    w.key("statements");
    w.begin_array();
    for (const auto &st : result.statements) {
      w.begin_object();
      w.key("statement"); w.value(c2::normalize(st.statement));
      w.key("result"); w.value(st.result_kind);
      w.key("effect"); w.value(st.effect);
      w.key("options");
      w.begin_object();
      for (const auto &[name, r] : st.options) {
        w.key(name);
        w.begin_object();
        w.key("type"); w.value(c2::opt_type_name(r.type));
        w.key("value");
        switch (r.type) {
          case c2::OptType::UInt: w.value(r.uint); break;
          case c2::OptType::Number: w.value(r.number); break;
          case c2::OptType::Bool: w.value(r.boolean); break;
          case c2::OptType::List:
            w.begin_array();
            for (const auto &x : r.list) w.value(x);
            w.end_array();
            break;
          default: w.value(r.text); break;
        }
        w.key("explicit"); w.value(r.explicit_value);
        w.end_object();
      }
      w.end_object();
      w.end_object();
    }
    w.end_array();
    w.end_object();
    std::cout << w.take() << "\n";
  } else {
    std::cout << "dialect 2: " << result.statements.size() << " statement(s) check; effects: "
              << effects << "\n";
    for (const auto &st : result.statements)
      std::cout << "  " << c2::normalize(st.statement) << "\n";
  }
  return 0;
}

int cmd_cql(int argc, char *argv[], const std::string &config_path) {
  // Dialect selection first (spec Part 15): never an implicit retry in the
  // other dialect.
  for (int i = 2; i < argc; ++i) {
    if (std::string(argv[i]) != "--dialect") continue;
    const std::string d = i + 1 < argc ? argv[i + 1] : "";
    if (d == "2") return cmd_cql2(argc, argv, config_path);
    if (d != "1") {
      std::cerr << "Error: --dialect is 1 or 2\n";
      return 2;
    }
  }
  // Parse -f <arena>, --embed-cmd <cmd>, --json flags; collect the rest
  // as query
  std::string arena_path;
  std::string query_str;
  std::string embed_cmd, graph_name;
  std::string embed_model;  // ING-04: declared model for LOAD/INSERT runs
  bool json_out = false;
  bool write_mode = false;  // T2-15: --write enables DML statements
  bool introspect = false;  // API-03: print the session's introspection
  for (int i = 2; i < argc; ++i) {
    std::string arg = argv[i];
    if (arg == "--introspect") {
      introspect = true;
    } else if ((arg == "-f" || arg == "--file") && i + 1 < argc) {
      arena_path = argv[++i];
    } else if (arg == "--graph" && i + 1 < argc) {
      graph_name = argv[++i];
    } else if (arg == "--embed-cmd" && i + 1 < argc) {
      embed_cmd = argv[++i];
    } else if (arg == "--emodel" && i + 1 < argc) {
      embed_model = argv[++i];
    } else if (arg == "--json") {
      json_out = true;
    } else if (arg == "--write") {
      write_mode = true;
    } else if (arg == "--config" || arg == "--dialect") {
      ++i; // Handled globally in main(); --dialect 1 above
    } else {
      if (!query_str.empty()) query_str += ' ';
      query_str += arg;
    }
  }
  if (introspect && arena_path.empty()) {
    std::cerr << "Error: --introspect needs an arena (-f <arena>)\n";
    return 1;
  }
  if (query_str.empty() && !introspect) {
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
      std::string why;
      auto session = apeiron::ArenaSession::open(
          arena_path, with_graph(session_options_from(cfg, embed_cmd, write_mode, embed_model), graph_name), why);
      if (session) {
        if (write_mode) {
          wire_mutation_hooks(session->executor_context(), *session);
        }
        wire_snapshot_export(session->executor_context(), *session);
        if (introspect) {
          // One JSON line describing the session, before any statement.
          std::cout << session->introspect_json("cli") << "\n";
          if (query_str.empty()) return 0;
        }
        apeiron::query::Executor executor(session->executor_context());
        auto result = executor.run(query_str);
        // --json: the machine object is the ONLY thing on stdout.
        std::cout << (json_out ? result.format_json() : result.format())
                  << "\n";
        return result.success ? 0 : 1;
      }
      // A named file never falls back to the demo graph.
      return refuse_unopened_arena(arena_path, why, json_out);
    } catch (const std::exception &e) {
      // Opening or running: an exception from the statement was reported
      // as a failed load.
      std::cerr << "Error: " << e.what() << "\n";
      return 1;
    }
  }

  // No arena named: the demo graph, by choice.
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
  // The demo is a deliberate choice; its results say where they came from.
  result.message += " [demo graph: no arena named with -f]";
  std::cerr << "Note: no arena named (-f FILE); querying the built-in "
            << graph.num_nodes() << "-node demo graph.\n";
  std::cout << (json_out ? result.format_json() : result.format()) << "\n";
  return result.success ? 0 : 1;
}

#ifdef APEIRON_HAS_TUI
/// Build the FTXUI dashboard over the given graph/communities/executor
/// binding and run it until quit. Shared by `aprn tui` and the shell's
/// :tui escape (T2-09) so both launch exactly the same dashboard;
/// `session_opt` is std::nullopt for the demo fallback.
///
/// T2-17: the dashboard wires inspector write-through editing (Curation),
/// the bottom-pane Shell routing with the :export/:import menu, the
/// built-in vector-stats pane, and — when `automata` is given — the
/// live-refresh tick driving AutomataRunner::run_once() (the runner's own
/// background thread stays stopped while the dashboard is up). Returns why
/// the loop stopped: Quit (process/enclosing shell exits next) or ToRepl
/// (drop to the plain REPL, session kept alive).
apeiron::ui::ExitMode run_tui_dashboard(
    std::optional<apeiron::ArenaSession> &session_opt,
    apeiron::core::Graph &graph,
    std::vector<uint32_t> &communities,
    apeiron::query::Executor &executor,
    std::size_t command_history_lines,
    apeiron::systems::AutomataRunner *automata = nullptr,
    uint32_t refresh_rate_ms = 16,
    uint32_t automata_interval_ms = 0,
    apeiron::core::OwnerLane *owner_lane = nullptr,
    apeiron::query::cql2::Session *cql2 = nullptr) {
  // Sheaf consistency scores for visual flagging (IP-AUDIT-0006).
  // Declared before the TuiApp so the node-info resolver's captured
  // reference always outlives it.
  auto *session_ptr = session_opt ? &*session_opt : nullptr;
  std::vector<float> sheaf_scores;
  float sheaf_threshold = 1.0f;
  if (session_opt && session_opt->embed_dim() > 0) {
    auto n = graph.num_nodes();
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
  app.set_command_history_lines(command_history_lines);
  if (owner_lane) {
    // Every dashboard event and frame runs inside the owner lane (ARC-04).
    app.set_access_guard([owner_lane]() -> std::shared_ptr<void> {
      return std::make_shared<apeiron::core::OwnerLane::Access>(
          owner_lane->acquire());
    });
  }
  app.set_refresh_rate_ms(refresh_rate_ms);
  if (!sheaf_scores.empty()) {
    app.set_sheaf_scores(sheaf_scores, sheaf_threshold);
  }

  // Inspector pane: label + tags + content snippet + edge list
  // (rendered/capped by TuiApp). The label prefers the first curation
  // tag, falling back to the first line of the chunk text.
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
            info.edges.push_back(
                {e.target, e.weight, static_cast<uint8_t>(e.type)});
            if (e.type == apeiron::core::EdgeType::Hallucinated)
              info.hallucinated_links.push_back(e.target);
          }
        }
        std::string text =
            session_ptr ? session_ptr->get_text(node_id) : std::string{};
        info.content_snippet = text;
        if (session_ptr && info.entity_id != apeiron::kInvalidEntity) {
          info.tags = apeiron::systems::get_tags(*session_ptr, info.entity_id);
        }

        std::string label;
        if (!info.tags.empty()) {
          label = info.tags.front();
        } else if (!text.empty()) {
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

  // Inspector write-through editing (T2-17): every edit lands through the
  // Curation free functions / session persistence; read-only and
  // no-session refusals surface inline in the Inspector.
  app.set_property_editor(
      [session_ptr, &graph, &communities](
          const apeiron::ui::PropertyEdit &edit)
          -> apeiron::ui::PropertyEditResult {
        using apeiron::ui::PropertyEdit;
        if (!session_ptr) {
          return std::unexpected(std::string(
              "no arena session — open one with aprn tui -f <arena>"));
        }
        apeiron::ArenaSession &session = *session_ptr;
        if (session.arena().read_only()) {
          return std::unexpected(std::string(
              "arena opened read-only; restart tui with a writable session"));
        }
        const auto entity = session.entity_of(edit.node_id);
        if (entity == apeiron::kInvalidEntity) {
          return std::unexpected(std::string("node " +
                                            std::to_string(edit.node_id) +
                                            " has no arena entity"));
        }

        switch (edit.field) {
        case PropertyEdit::Field::LabelTag: {
          if (edit.value.empty()) {
            return std::unexpected(
                std::string("empty tag — type something first"));
          }
          const std::vector<std::string> tags{edit.value};
          auto result = apeiron::systems::set_tags(session, entity, tags);
          if (!result) return std::unexpected(result.error());
          return "tag set: \"" + edit.value + "\" (entity " +
                 std::to_string(entity) + ")";
        }
        case PropertyEdit::Field::Weight: {
          if (edit.edge_target == UINT32_MAX ||
              edit.edge_target >= graph.num_nodes()) {
            return std::unexpected(
                std::string("no edge selected — reopen the editor"));
          }
          const auto other = session.entity_of(edit.edge_target);
          if (other == apeiron::kInvalidEntity) {
            return std::unexpected(
                std::string("node " + std::to_string(edit.edge_target) +
                             " has no arena entity"));
          }
          // Only the visible relation's weight changes; relations under it
          // stay (spec GRA-04). An asymmetric pair is refused.
          auto half_type = [&graph](uint32_t u, uint32_t v) -> int {
            for (const auto &e : graph.neighbors(u)) {
              if (e.target == v) return static_cast<int>(e.type);
            }
            return -1;
          };
          const int ab = half_type(edit.node_id, edit.edge_target);
          const int ba = half_type(edit.edge_target, edit.node_id);
          if (ab < 0 || ab != ba) {
            return std::unexpected(std::string(
                "edge pair is asymmetric — re-link it with CQL LINK "
                "instead"));
          }
          char *end = nullptr;
          const float weight = std::strtof(edit.value.c_str(), &end);
          if (end == edit.value.c_str() || *end != '\0') {
            return std::unexpected(std::string(
                "weight must be a positive number, got \"" + edit.value +
                "\""));
          }
          auto set = apeiron::systems::set_relation_weight(
              session, entity, other, static_cast<uint8_t>(ab), weight);
          if (!set) return std::unexpected(set.error());
          return "weight set: " + std::to_string(edit.node_id) + " → " +
                 std::to_string(edit.edge_target) + " = " + edit.value;
        }
        case PropertyEdit::Field::Community: {
          char *end = nullptr;
          const unsigned long long value =
              std::strtoull(edit.value.c_str(), &end, 10);
          if (end == edit.value.c_str() || *end != '\0' ||
              value > 0xFFFFFFFFULL) {
            return std::unexpected(std::string(
                "community must be a number, got \"" + edit.value + "\""));
          }
          const uint32_t community = static_cast<uint32_t>(value);
          // Persist first (failure leaves everything untouched), then adopt
          // the label in memory so SELECT/WHERE see it immediately.
          apeiron::systems::NodeEntityFn node_entity =
              [entity](uint32_t) { return entity; };
          const bool persisted = apeiron::systems::persist_communities(
              session.arena(),
              std::span<const uint32_t>{&community, 1}, node_entity);
          if (!persisted) {
            return std::unexpected(std::string(
                "community not persisted (TopologyComponent column "
                "unavailable)"));
          }
          if (edit.node_id < communities.size()) {
            communities[edit.node_id] = community;
          }
          session.arena().flush();
          (void)apeiron::systems::append_provenance_line(
              session.arena().path(), "community", entity,
              "{\"community\":" + std::to_string(community) + "}");
          return "community set: " + std::to_string(edit.node_id) + " → " +
                 std::to_string(community) + " (persisted)";
        }
        }
        return std::unexpected(std::string("unknown edit field"));
      });

  // Built-in example pane (T2-17): per-dimension mean/std of the node
  // embedding vectors — the reference implementation for plugin panes.
  if (session_opt && session_opt->embed_dim() > 0) {
    app.enable_vector_stats_pane(
        [session_ptr](uint32_t node_id) -> const float * {
          return session_ptr->get_node_vector(node_id);
        },
        session_opt->node_count(), session_opt->embed_dim());
  }

  // Bottom pane (T2-17): every line runs through an in-process Shell —
  // the same routing `aprn shell` uses (:help/:stats/:render/:history/
  // :mode, CQL statements, the NL hook) — with the TUI-only
  // :export/:import menu intercepted in front of it. The pane Shell
  // keeps history in memory only (no file beside the dashboard).
  apeiron::ui::Shell pane_shell(executor);
  pane_shell.set_cql2_session(cql2);
  auto iequals = [](const std::string &a, const std::string &b) {
    if (a.size() != b.size()) return false;
    for (std::size_t i = 0; i < a.size(); i++) {
      if (std::tolower(static_cast<unsigned char>(a[i])) !=
          std::tolower(static_cast<unsigned char>(b[i]))) {
        return false;
      }
    }
    return true;
  };
  app.set_command_handler(
      [&pane_shell, &app, session_ptr, &graph, &communities, &iequals,
       &executor](const std::string &cmd) -> std::string {
    if (cmd.empty()) return "";
    // The old dashboard accepted a bare "q" in the command pane; keep it
    // (the Shell only knows "quit"/"exit").
    if (iequals(cmd, "q")) return "quit";

    // ":name ..." — the TUI export/import menu. (:quit/:repl/:map never
    // arrive here; TuiApp consumes them first.)
    if (cmd[0] == ':') {
      const auto space = cmd.find_first_of(" \t");
      const std::string name =
          cmd.substr(1, space == std::string::npos ? std::string::npos
                                                   : space - 1);
      const std::string path = [&]() {
        if (space == std::string::npos) return std::string{};
        const auto first = cmd.find_first_not_of(" \t", space + 1);
        if (first == std::string::npos) return std::string{};
        const auto last = cmd.find_last_not_of(" \t\r\n");
        return cmd.substr(first, last - first + 1);
      }();

      if (iequals(name, "export")) {
        if (!session_ptr) {
          return "Error: :export needs an arena session "
                 "(aprn tui -f <arena>)";
        }
        std::string out_path = path;
        if (out_path.empty()) {
          out_path = session_ptr->arena().path().string() + ".export.csv";
        }
        const uint32_t picked = app.selected_node();
        const bool induced =
            picked != UINT32_MAX && picked < graph.num_nodes();
        std::string payload;
        if (!induced) {
          const bool as_json =
              out_path.size() >= 5 &&
              iequals(out_path.substr(out_path.size() - 5), ".json");
          payload = apeiron::session_graph_export(
              *session_ptr,
              as_json ? apeiron::ExportFormat::JSON
                      : apeiron::ExportFormat::CSV,
              session_ptr->executor_context().snippet_max_len);
        } else {
          // Induced subgraph (the node + its neighbors): the full JSON
          // payload with rows filtered to the kept node ids.
          payload = apeiron::session_graph_export(
              *session_ptr, apeiron::ExportFormat::JSON,
              session_ptr->executor_context().snippet_max_len);
          try {
            auto root = confy::Value::parse(payload);
            std::vector<uint32_t> keep{picked};
            for (const auto &e : graph.neighbors(picked)) {
              keep.push_back(e.target);
            }
            auto kept = [&keep](uint32_t id) {
              for (uint32_t k : keep) {
                if (k == id) return true;
              }
              return false;
            };
            confy::Value out = confy::Value::object();
            confy::Value tables = confy::Value::object();
            for (const char *table : {"nodes", "edges"}) {
              const bool node_table = table[0] == 'n';
              confy::Value block = confy::Value::object();
              block["columns"] = root[table]["columns"];
              confy::Value rows = confy::Value::array();
              for (const auto &row : root[table]["rows"]) {
                // Node rows filter on row[0] (the node id); edge rows on
                // row[0]/row[1] (both endpoints). Rows we cannot
                // interpret are kept as-is rather than dropped.
                const bool drop = [&]() {
                  if (!row.is_array() || row.empty() ||
                      !row[0].is_number()) {
                    return false;
                  }
                  if (!kept(row[0].get<uint32_t>())) return true;
                  if (!node_table && row.size() >= 2 && row[1].is_number() &&
                      !kept(row[1].get<uint32_t>())) {
                    return true;
                  }
                  return false;
                }();
                if (drop) continue;
                rows.push_back(row);
              }
              block["rows"] = rows;
              tables[table] = block;
            }
            out["nodes"] = tables["nodes"];
            out["edges"] = tables["edges"];
            payload = out.dump();
          } catch (const std::exception &) {
            // Filtering failed: fall back to the full payload below.
            payload = apeiron::session_graph_export(
                *session_ptr, apeiron::ExportFormat::JSON,
                session_ptr->executor_context().snippet_max_len);
          }
        }
        if (auto why = apeiron::core::publish_atomically(
                out_path, std::as_bytes(std::span<const char>(payload))))
          return "Error: cannot write " + out_path + " (" + *why + ")";
        return "exported " +
               std::string(induced ? "subgraph" : "graph") + " to " +
               out_path;
      }

      if (iequals(name, "import")) {
        if (path.empty() || path.find('"') != std::string::npos) {
          return "Error: usage: :import <path>  (no quotes; CQL LOAD "
                 "runs under the hood)";
        }
        if (!session_ptr) {
          return "Error: :import needs an arena session "
                 "(aprn tui -f <arena>)";
        }
        // The LOAD machinery: ctx.load hook -> ArenaSession::load_file
        // (read-only sessions get the executor's pinned DML refusal).
        const auto result = executor.run("LOAD \"" + path + "\"");
        if (result.success) {
          // load_file re-indexed the session in place: publish the edited
          // graph; the layout relaxes from the current positions and the
          // added nodes start beside their neighbours (UX-02).
          app.update_graph(graph);
          app.set_communities(communities);
        }
        return result.format();
      }
    }

    auto response = pane_shell.handle_line(cmd);
    if (response.action == apeiron::ui::ShellResponse::Action::Exit) {
      return "quit";
    }
    return response.output;
  });

  // TAB completion in the command pane (T2-09): the shared shell wordlist
  // (CQL keywords + shell escapes + exit words).
  app.set_completion_provider([](const std::string &line) -> std::string {
    return apeiron::ui::complete_input(line);
  });

  // Live refresh (T2-17): the tick (no background runner thread) steps the
  // automata runner at the coarser interval; proposed links pulse as
  // highlighted edges on the map.
  if (automata) {
    app.set_automata_step_interval_ms(automata_interval_ms);
    app.set_automata_stepper([automata, &app]() {
      automata->run_once();
      std::vector<std::pair<uint32_t, uint32_t>> pulses;
      for (const auto &proposal :
           automata->last_result().result.proposals) {
        pulses.emplace_back(proposal.source, proposal.target);
      }
      app.set_pulse_edges(std::move(pulses));
    });
  }

  try {
    app.run();
  } catch (const std::exception &e) {
    std::cerr << "TUI error: " << e.what() << "\n";
    return apeiron::ui::ExitMode::Quit;
  }
  return app.exit_mode();
}
#endif // APEIRON_HAS_TUI

int cmd_tui(int argc, char *argv[], const std::string &config_path) {
#ifdef APEIRON_HAS_TUI
  // Parse flags
  std::string arena_path;
  std::string embed_cmd, graph_name;
  std::string embed_model;  // ING-04: declared model for LOAD/INSERT runs
  bool use_automata = false;
  bool write_mode = false;  // T2-17: --write enables inspector editing
  for (int i = 2; i < argc; ++i) {
    std::string arg = argv[i];
    if ((arg == "-f" || arg == "--file") && i + 1 < argc) {
      arena_path = argv[++i];
    } else if (arg == "--graph" && i + 1 < argc) {
      graph_name = argv[++i];
    } else if (arg == "--embed-cmd" && i + 1 < argc) {
      embed_cmd = argv[++i];
    } else if (arg == "--emodel" && i + 1 < argc) {
      embed_model = argv[++i];
    } else if (arg == "--automata") {
      use_automata = true;
    } else if (arg == "--write") {
      write_mode = true;
    } else if (arg == "--config") {
      ++i; // Handled globally in main()
    } else {
      // `aprn tui A` opened the demo graph: the path was ignored.
      std::cerr << "Error: unexpected argument: " << arg
                << (arg.empty() || arg[0] == '-' ? "" : " (name the arena with -f)") << "\n"
                << "Usage: aprn tui [-f PATH] [--embed-cmd COMMAND] [--emodel NAME] [--graph NAME] "
                   "[--automata] [--write] [--config FILE]\n";
      return 1;
    }
  }
  if (const auto why = no_terminal_reason(); !why.empty()) {
    std::cerr << "Error: " << why << "\n";
    return 1;
  }

  auto cfg = load_config(config_path);

  std::cout << "Launching Apeiron TUI...\n";

  // Arena-loaded session (heap resources live inside the session). The
  // demo graph is used only when no arena is named; a named file that
  // cannot be opened is refused.
  std::optional<apeiron::ArenaSession> session_opt;
  if (!arena_path.empty()) {
    std::string why;
    try {
      session_opt = apeiron::ArenaSession::open(
          arena_path, with_graph(session_options_from(cfg, embed_cmd, write_mode, embed_model), graph_name), why);
    } catch (const std::exception &e) {
      why = e.what();
    }
    if (!session_opt) return refuse_unopened_arena(arena_path, why, false);
  }

  // T2-17: DML hooks only for --write sessions that actually opened an
  // arena, so :import (CQL LOAD) works inside the dashboard; read-only
  // sessions keep them unset and the executor reports the pinned error.
  if (session_opt && write_mode) {
    wire_mutation_hooks(session_opt->executor_context(), *session_opt);
  }

  // Tier-3: EXPORT SNAPSHOT works on every session (read-only included).
  if (session_opt) {
    wire_snapshot_export(session_opt->executor_context(), *session_opt);
  }

  apeiron::core::Graph demo_graph(0);
  std::vector<uint32_t> demo_communities;
  if (session_opt) {
    std::cout << "Loaded " << session_opt->node_count() << " nodes from "
              << arena_path << (write_mode ? " (writable)\n" : "\n");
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

  // CH link prediction (arena sessions only — it mutates the live
  // graph). T2-17: the runner is created but NOT started — the
  // dashboard's tick drives run_once() at the coarser interval, so
  // evolution lands as redraws instead of a separate thread.
  std::unique_ptr<apeiron::systems::AutomataRunner> automata;
  if (use_automata) {
    if (session_opt) {
      apeiron::systems::AutomataRunnerConfig rcfg;
      rcfg.scan_interval_ms = static_cast<uint32_t>(
          cfg.get<int>("automata.scan_interval_ms", 1000));
      rcfg.ch.threshold = static_cast<float>(
          cfg.get<double>("automata.ch_threshold", 0.3));
      rcfg.auto_insert = cfg.get<bool>("automata.auto_insert", false);
      // Spec EVO-03: proposals by default; inserting is the old behaviour.
      if (rcfg.auto_insert)
        std::cerr << "Warning: automata.auto_insert=true is a compatibility setting: background scans write "
                     "predicted links into the session graph. New sessions default to proposals "
                     "(spec EVO-03); remove the setting to keep the graph to its evidence.\n";
      automata = std::make_unique<apeiron::systems::AutomataRunner>(graph, rcfg);
      // §5.5: route background CH mutations into the session's event
      // log so replay shows them alongside executor-driven ones.
      automata->set_event_log(&session_opt->event_log());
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

  // Spec v1.1 ARC-04 (wave 20): one owner for the session. The dashboard
  // holds the lane for every input event and frame, the REPL for every
  // statement, and the IPC server's delegates take it for each command
  // and each snapshot capture — so no two of them ever touch the graph,
  // executor or event log at once.
  apeiron::core::OwnerLane owner_lane;

  // 9c (viz spec §6.4): the engine-side IPC server. [ipc].enabled opens
  // the Unix-socket listener over this session — every event recorded in
  // the session log fans out to connected visualizers, and CQL arriving
  // from the viz runs through the same executor. The server stays up
  // across the dashboard ↔ REPL switches below and is unwired once, at
  // the scope's single exit; a disabled or unbindable config leaves the
  // engine exactly as before.
  // S2 deliverable 18: one dialect 2 session for :inspect and :cql2 from
  // the dashboard's command line, the REPL and the viewer over IPC, so
  // every client shows the same inspection lines.
  std::optional<apeiron::query::cql2::Session> cql2_session;
  if (session_opt) cql2_session.emplace(*session_opt);
  apeiron::query::cql2::Session *cql2_ptr =
      cql2_session ? &*cql2_session : nullptr;

  const apeiron::ipc::IpcConfig ipc_cfg =
      apeiron::ipc::IpcConfig::load(config_path);
  std::unique_ptr<apeiron::ipc::IpcServer> ipc_server;
  if (!ipc_cfg.enabled) {
    // Listener off unless asked: silent by design (a per-run line would
    // be noise for every non-viz invocation).
  } else if (!session_opt) {
    std::cerr << "aprn: IPC enabled but no arena is open — continuing "
                 "without IPC\n";
  } else {
    ipc_server = apeiron::ipc::IpcServer::start(
        ipc_cfg, apeiron::ipc::IpcServer::Delegates{
            /*snapshot=*/{},
            /*command=*/{},
            [&session = *session_opt, &owner_lane]()
                -> apeiron::ipc::IpcServer::SnapshotCapture {
              apeiron::ipc::IpcServer::SnapshotCapture cap;
              {
                // State and watermark in one admission; the layout runs
                // after release (ARC-04).
                auto access = owner_lane.acquire();
                if (!access) return cap;  // shutting down: empty snapshot
                cap.snapshot = apeiron::core::GraphSnapshot::from_session(
                    session, /*include_persistence=*/false,
                    /*include_mapper=*/false, /*include_layout=*/false);
                cap.watermark = session.event_log().recorded_total();
              }
              cap.snapshot.apply_force_layout();
              return cap;
            },
            [&executor, &owner_lane, cql2_ptr](uint32_t id, const std::string &cql,
                                     std::stop_token stop)
                -> std::pair<bool, std::string> {
              (void)id;
              // Bounded admission: a full queue or a closing session is
              // answered, never run (the server sends exactly one reply).
              auto [admission, access] = owner_lane.admit();
              if (admission == apeiron::core::OwnerLane::Admission::Busy) {
                return {false, "busy: too many requests waiting for the "
                               "session; not run"};
              }
              if (admission == apeiron::core::OwnerLane::Admission::Closed) {
                return {false, "cancelled: the session is shutting down; "
                               "not run"};
              }
              // :inspect and :cql2 run in the shared dialect 2 session.
              if (cql2_ptr) {
                if (auto reply = apeiron::query::cql2::client_command(*cql2_ptr, cql))
                  return {reply->ok, reply->text};
              }
              // A CancelRequest for this id stops the statement (ARC-03).
              executor.context().stop = std::move(stop);
              const apeiron::query::QueryResult result = executor.run(cql);
              executor.context().stop = {};
              return {result.success, result.message};
            }});
    if (ipc_server) {
      std::cerr << "aprn: IPC listening on "
                << ipc_cfg.resolved_socket_path() << "\n";
      // The single event source (§5.5/§6): every record() — REPL
      // executor activity and dashboard-driven automata ticks alike —
      // funnels through the log's hook into the server's queue.
      session_opt->event_log().set_event_hook(
          [&ipc_server, &log = session_opt->event_log()](
              const apeiron::core::GraphEvent &ev) {
            // Runs under the log's lock right after the append, so
            // recorded_total() is this event's own sequence number.
            ipc_server->enqueue(ev, log.recorded_total());
          });
    }
    // A bind failure already said why on stderr (IpcServer::start).
  }

  // Shared dashboard (also the shell's :tui escape). Live refresh runs at
  // [tui].refresh_rate_ms; automata steps at [automata].scan_interval_ms.
  const auto history_lines = static_cast<std::size_t>(
      cfg.get<int>("tui.command_history_lines", 4));
  const auto refresh_ms = static_cast<uint32_t>(
      cfg.get<int>("tui.refresh_rate_ms", 16));
  const auto automata_ms = static_cast<uint32_t>(
      cfg.get<int>("automata.scan_interval_ms", 1000));
  const auto mode = run_tui_dashboard(
      session_opt, graph, communities, executor, history_lines,
      automata.get(), refresh_ms, automata_ms, &owner_lane, cql2_ptr);
  if (automata) automata->stop();

  if (mode == apeiron::ui::ExitMode::ToRepl) {
    // ":repl" inside the dashboard: drop to the plain REPL over the same
    // session/executor; ":tui" (or ":mode tui") relaunches the dashboard
    // in-process, quit/EOF exits.
    apeiron::ui::Shell::Options repl_opts;
    if (!arena_path.empty()) {
      repl_opts.history_path = arena_path + ".history";
    }
    apeiron::ui::Shell repl_shell(executor, repl_opts);
    repl_shell.set_cql2_session(cql2_ptr);
    // The REPL statement's owner access; the :tui launcher hands it back
    // while the relaunched dashboard runs (the dashboard guards each of
    // its own events and frames), so IPC is not shut out meanwhile.
    apeiron::core::OwnerLane::Access repl_access;
    repl_shell.set_tui_launcher([&]() -> std::string {
      if (const auto why = no_terminal_reason(); !why.empty()) return "Error: " + why;
      repl_access.reset();
      const auto again = run_tui_dashboard(
          session_opt, graph, communities, executor, history_lines,
          automata.get(), refresh_ms, automata_ms, &owner_lane, cql2_ptr);
      repl_access = owner_lane.acquire();
      return again == apeiron::ui::ExitMode::ToRepl
                 ? "Dashboard switched to the REPL — back to the shell."
                 : "TUI closed — back to the shell.";
    });
    std::cout << "TUI dropped to the REPL — :tui reopens the dashboard, "
                 "quit exits.\n";
    std::string line;
    while (true) {
      std::cout << apeiron::ui::kShellPrompt << std::flush;
      if (!std::getline(std::cin, line)) break;
      // The REPL is the local owner now (the IPC server may still run).
      repl_access = owner_lane.acquire();
      apeiron::ui::ShellResponse response;
      {
        apeiron::core::InterruptScope interrupt;
        executor.context().stop = interrupt.token();
        response = repl_shell.handle_line(line);
        executor.context().stop = {};
      }
      repl_access.reset();
      if (!response.output.empty()) std::cout << response.output << "\n";
      if (response.action == apeiron::ui::ShellResponse::Action::Exit) break;
    }
  }

  // 9c: unwire the IPC fan-out before the scope ends — the hook must not
  // fire into a server that is going away (clearing it under the log's
  // lock also proves no hook call is still in flight), and the server
  // must stop before the session it observes dies. Same discipline as
  // the automata->stop() above; covers the dashboard and REPL phases.
  // Close the lane first: queued IPC commands are answered "cancelled"
  // instead of running against a session that is going away, and the
  // close waits for a command already running to finish.
  owner_lane.close();
  if (ipc_server) {
    session_opt->event_log().set_event_hook(nullptr);
    ipc_server->stop();
  }
  return 0;
#else
  (void)argc;
  (void)argv;
  (void)config_path;
  std::cerr << "Error: this aprn was built without TUI support "
               "(APEIRON_BUILD_TUI=OFF)\n";
  return 1;
#endif // APEIRON_HAS_TUI
}

/// Repo `bindings/python` directory that owns this executable, found by
/// walking up from /proc/self/exe. Empty when not running from a repo
/// tree: the child then relies on the environment alone, and its own
/// error surfaces honestly.
std::string repo_bindings_python() {
  std::error_code ec;
  const auto exe = std::filesystem::canonical("/proc/self/exe", ec);
  if (ec) return {};
  std::filesystem::path dir = exe.parent_path();
  while (true) {
    const auto candidate = dir / "bindings" / "python";
    if (std::filesystem::is_directory(candidate)) return candidate.string();
    if (!dir.has_parent_path() || dir == dir.parent_path()) break;
    dir = dir.parent_path();
  }
  return {};
}

/// Copy one pipe to one stream until EOF (used for the child's stdout and
/// stderr separately).
void pump_pipe(int from, int to) {
  char buf[4096];
  ssize_t n;
  while ((n = read(from, buf, sizeof(buf))) > 0) {
    std::size_t off = 0;
    while (off < static_cast<std::size_t>(n)) {
      const ssize_t w = write(to, buf + off, static_cast<std::size_t>(n) - off);
      if (w <= 0) return;
      off += static_cast<std::size_t>(w);
    }
  }
}

/// Spawn the Python NL agent exactly per its stable contract (T2-10):
///
///     python3 -m apeiron.agent ask --arena <path> "<question>"
///
/// and mirror it honestly: the child's stdout becomes our stdout, its
/// stderr becomes our stderr (llmcore's import-time GIL warnings are
/// not failures by themselves), and its exit code becomes ours. When
/// this binary lives in a repo tree, <repo>/bindings/python is
/// prepended to the child's PYTHONPATH so in-tree use needs no manual
/// environment; apeiron_native finds libapeiron.so itself from there.
int spawn_agent_ask(const std::string &arena_path,
                   const std::string &question, bool show_cql) {
  const std::string bindings_python = repo_bindings_python();

  std::vector<std::string> arg_strings = {
      "-m", "apeiron.agent", "ask", "--arena", arena_path};
  if (show_cql) arg_strings.push_back("--show-cql");
  arg_strings.push_back(question);

  int out_pipe[2];
  int err_pipe[2];
  if (pipe(out_pipe) != 0) {
    std::cerr << "Error: pipe: " << std::strerror(errno) << "\n";
    return 1;
  }
  if (pipe(err_pipe) != 0) {
    close(out_pipe[0]);
    close(out_pipe[1]);
    std::cerr << "Error: pipe: " << std::strerror(errno) << "\n";
    return 1;
  }

  const pid_t pid = fork();
  if (pid < 0) {
    close(out_pipe[0]);
    close(out_pipe[1]);
    close(err_pipe[0]);
    close(err_pipe[1]);
    std::cerr << "Error: fork: " << std::strerror(errno) << "\n";
    return 1;
  }
  if (pid == 0) {
    // Child: wire the pipes, extend PYTHONPATH, exec.
    dup2(out_pipe[1], STDOUT_FILENO);
    dup2(err_pipe[1], STDERR_FILENO);
    close(out_pipe[0]);
    close(out_pipe[1]);
    close(err_pipe[0]);
    close(err_pipe[1]);
    if (!bindings_python.empty()) {
      std::string pythonpath = bindings_python;
      if (const char *existing = std::getenv("PYTHONPATH");
          existing != nullptr && *existing != '\0') {
        pythonpath += ":";
        pythonpath += existing;
      }
      setenv("PYTHONPATH", pythonpath.c_str(), 1);
    }
    std::vector<char *> child_argv;
    child_argv.push_back(const_cast<char *>("python3"));
    for (const auto &a : arg_strings) {
      child_argv.push_back(const_cast<char *>(a.c_str()));
    }
    child_argv.push_back(nullptr);
    execvp("python3", child_argv.data());
    // exec never returns; a bare write keeps this async-signal-safe.
    const char msg[] = "aprn ask: failed to execute python3\n";
    const ssize_t w = write(STDERR_FILENO, msg, sizeof(msg) - 1);
    (void)w;  // nothing sensible left to do in the failed-exec child
    _exit(127);
  }

  // Parent: mirror both child streams until EOF, then reap.
  close(out_pipe[1]);
  close(err_pipe[1]);
  std::thread err_pumper(pump_pipe, err_pipe[0], STDERR_FILENO);
  pump_pipe(out_pipe[0], STDOUT_FILENO);
  err_pumper.join();
  close(out_pipe[0]);
  close(err_pipe[0]);

  int status = 0;
  waitpid(pid, &status, 0);
  if (WIFEXITED(status)) return WEXITSTATUS(status);
  if (WIFSIGNALED(status)) return 128 + WTERMSIG(status);
  return 1;
}

/// `aprn ask <path> <question...> [--show-cql]` (T2-10): translate a
/// natural-language question to CQL through the Python agent, run it
/// against the arena and answer in plain language.
int cmd_ask(int argc, char *argv[]) {
  std::string arena_path;
  std::string question;
  bool show_cql = false;
  for (int i = 2; i < argc; ++i) {
    const std::string arg = argv[i];
    if (arg == "--show-cql") {
      show_cql = true;
    } else if (arg == "--config") {
      ++i; // Handled globally in main()
    } else if (!arg.empty() && arg[0] == '-') {
      std::cerr << "Error: unknown option: " << arg << "\n";
      return 1;  // spec T17: unknown options are refused, not ignored
    } else if (arena_path.empty()) {
      arena_path = arg;
    } else {
      if (!question.empty()) question += " ";
      question += arg;
    }
  }
  if (arena_path.empty() || question.empty()) {
    std::cerr << "Error: usage: aprn ask <path> <question...> "
                 "[--show-cql]\n";
    return 1;
  }
  if (!std::filesystem::exists(arena_path)) {
    std::cerr << "Error: arena not found: " << arena_path << "\n";
    return 1;
  }
  return spawn_agent_ask(arena_path, question, show_cql);
}

/// `aprn shell` (T2-09): persistent REPL over ONE ArenaSession + ONE
/// executor, so in-session state (COMMUNITY labels, MAPPER clusters, ...)
/// survives across statements — the contrast with one-shot `aprn cql`,
/// which rebuilds its executor per invocation. The getline loop here is
/// deliberately thin: escape routing, history and the NL hook live in
/// apeiron::ui::Shell (unit-tested in tests/test_shell.cpp).
/// `aprn mcp` (spec v1.1 Part 18 "Optional MCP surface", S4): a read-only
/// Model Context Protocol server on stdio over one arena. The host binds
/// the scope and the budgets on the command line; no tool argument can
/// widen them. Diagnostics go to stderr; stdout carries only JSON-RPC.
int cmd_mcp(int argc, char *argv[], const std::string &config_path) {
  std::string arena_path, embed_cmd, embed_model, graph_name;
  apeiron::mcp::Bindings b;
  bool deadline_set = false;
  std::string expansion_profile;
  const auto usage = [] {
    std::cerr << "Usage: aprn mcp -f ARENA [--embed-cmd CMD] [--emodel NAME] [--graph NAME]\n"
                 "                [--scope EXPERIMENT.json] [--forget KEY]... [--experiments DIR]\n"
                 "                [--max-k N] [--max-tokens N] [--max-alternatives N] [--deadline-ms N]\n"
                 "                [--expansion-profile SHADOW_RECORDS.jsonl] [--filter NAME=TERMS]...\n";
    return 2;
  };
  try {
    for (int i = 2; i < argc; ++i) {
      const std::string arg = argv[i];
      const auto value = [&]() -> std::string {
        if (i + 1 >= argc) throw std::invalid_argument(arg + " needs a value");
        return argv[++i];
      };
      const auto count = [&](uint64_t lo, uint64_t hi) -> uint64_t {
        const std::string v = value();
        std::size_t pos = 0;
        if (v.empty() || v[0] == '-' || v[0] == '+') throw std::invalid_argument(arg + " takes a whole number");
        const unsigned long long n = std::stoull(v, &pos);
        if (pos != v.size() || n < lo || n > hi)
          throw std::invalid_argument(arg + " takes a whole number in " + std::to_string(lo) + ".." + std::to_string(hi));
        return n;
      };
      if (arg == "-f" || arg == "--file") arena_path = value();
      else if (arg == "--embed-cmd") embed_cmd = value();
      else if (arg == "--emodel") embed_model = value();
      else if (arg == "--graph") graph_name = value();
      else if (arg == "--scope") b.scope_file = value();
      else if (arg == "--forget") b.forget.push_back(value());
      else if (arg == "--experiments") b.experiments = value();
      else if (arg == "--max-k") b.max_k = count(1, 10000);
      else if (arg == "--max-tokens") b.max_tokens = count(1, 10000000);
      else if (arg == "--max-alternatives") b.max_alternatives = count(1, 64);
      else if (arg == "--deadline-ms") { b.deadline_ms = count(0, UINT32_MAX); deadline_set = true; }
      else if (arg == "--expansion-profile") expansion_profile = value();
      else if (arg == "--filter") {
        const std::string spec = value();
        const auto eq = spec.find('=');
        auto f = eq == std::string::npos || eq == 0 ? std::unexpected(std::string("expected NAME=TERMS"))
                                                    : apeiron::query::cql2::parse_filter(spec.substr(eq + 1));
        if (!f) throw std::invalid_argument("--filter " + spec + ": " + f.error());
        b.filters.insert_or_assign(spec.substr(0, eq), std::move(*f));
      }
      else if (arg == "--config") ++i;
      else throw std::invalid_argument("unknown option " + arg);
    }
  } catch (const std::exception &e) {
    std::cerr << "Error: " << e.what() << "\n";
    return usage();
  }
  if (arena_path.empty()) return usage();
  if (b.experiments && !std::filesystem::is_directory(*b.experiments)) {
    std::cerr << "Error: --experiments " << b.experiments->string() << " is not a directory\n";
    return 2;
  }
  if (!expansion_profile.empty()) {
    // The last record of a shadow run is its summary.
    std::ifstream in(expansion_profile);
    std::string line, last;
    while (std::getline(in, line))
      if (line.find_first_not_of(" \t\r") != std::string::npos) last = line;
    if (!in.eof() || last.empty()) {
      std::cerr << "Error: cannot read a shadow summary from " << expansion_profile << "\n";
      return 3;
    }
    auto p = apeiron::query::shadow::validated_expansion(last);
    if (!p) {
      std::cerr << "Error: --expansion-profile " << expansion_profile << ": " << p.error() << "\n";
      return 3;
    }
    b.expansion = *p;
  }
  const auto cfg = load_config(config_path);
  if (!deadline_set) b.deadline_ms = static_cast<uint64_t>(std::max<int64_t>(0, cfg.get<int64_t>("query.deadline_ms", 0)));
  std::string why;
  std::optional<apeiron::ArenaSession> session;
  try {
    session = apeiron::ArenaSession::open(
        arena_path, with_graph(session_options_from(cfg, embed_cmd, /*writable=*/false, embed_model), graph_name), why);
  } catch (const std::exception &e) {
    why = e.what();
  }
  if (!session) {
    std::cerr << "Error: cannot use arena " << arena_path << ": " << (why.empty() ? "it could not be opened" : why) << "\n";
    return 3;
  }
  apeiron::mcp::Server server(*session, b);
  if (server.setup_error()) {
    std::cerr << "Error: " << *server.setup_error() << "\n";
    return 3;
  }
  std::cerr << "aprn mcp: 6 read-only tools on " << arena_path << ", scope "
            << (b.scope_file ? b.scope_file->string() : std::string("a branch of the baseline"))
            << (b.forget.empty() ? "" : " with " + std::to_string(b.forget.size()) + " forgotten key(s)")
            << "; max k " << b.max_k << ", max tokens " << b.max_tokens
            << (b.expansion ? "; expansion validated (" + std::to_string(b.expansion->tasks) + " tasks)" : std::string())
            << "\n";
  return server.serve(std::cin, std::cout);
}

/// `aprn shadow` (spec v1.1 Part 18 S4, Part 20 "Retrieval and agent
/// ablations"): recorded tasks run through arms C–H in shadow. The arena is
/// opened read-only and every arm runs on a session and branches of its own;
/// the records go to a separate file, which must not exist yet.
int cmd_shadow(int argc, char *argv[], const std::string &config_path) {
  std::string arena_path, embed_cmd, embed_model, graph_name, tasks_path, out_path;
  apeiron::query::shadow::Options o;
  const auto usage = [] {
    std::cerr << "Usage: aprn shadow -f ARENA --tasks TASKS.jsonl --out RECORDS.jsonl\n"
                 "                   [--arms C.lex,C,D,E,F,G,H] [-k N] [--hops N] [--additions N]\n"
                 "                   [--budget N] [--reserve N] [--min-tasks N] [--embed-cmd CMD] [--emodel NAME]\n"
                 "                   [--graph NAME]\n";
    return 2;
  };
  try {
    for (int i = 2; i < argc; ++i) {
      const std::string arg = argv[i];
      const auto value = [&]() -> std::string {
        if (i + 1 >= argc) throw std::invalid_argument(arg + " needs a value");
        return argv[++i];
      };
      const auto count = [&](uint64_t lo, uint64_t hi) -> uint64_t {
        const std::string v = value();
        std::size_t pos = 0;
        if (v.empty() || v[0] == '-' || v[0] == '+') throw std::invalid_argument(arg + " takes a whole number");
        const unsigned long long n = std::stoull(v, &pos);
        if (pos != v.size() || n < lo || n > hi)
          throw std::invalid_argument(arg + " takes a whole number in " + std::to_string(lo) + ".." + std::to_string(hi));
        return n;
      };
      if (arg == "-f" || arg == "--file") arena_path = value();
      else if (arg == "--tasks") tasks_path = value();
      else if (arg == "--out") out_path = value();
      else if (arg == "--embed-cmd") embed_cmd = value();
      else if (arg == "--emodel") embed_model = value();
      else if (arg == "--graph") graph_name = value();
      else if (arg == "-k") o.k = count(1, 10000);
      else if (arg == "--hops") o.hops = count(0, 8);
      else if (arg == "--additions") o.additions = count(0, 100000);
      else if (arg == "--budget") o.budget = count(1, 10000000);
      else if (arg == "--reserve") o.reserve = count(0, 10000000);
      else if (arg == "--min-tasks") o.min_validation_tasks = count(1, 1000000);
      else if (arg == "--arms") {
        std::stringstream in(value());
        for (std::string a; std::getline(in, a, ',');) {
          if (std::find(std::begin(apeiron::query::shadow::kArms), std::end(apeiron::query::shadow::kArms), a) ==
              std::end(apeiron::query::shadow::kArms))
            throw std::invalid_argument("unknown arm '" + a + "' (C.lex, C, D, E, F, G, H)");
          o.arms.push_back(a);
        }
      } else if (arg == "--config") ++i;
      else throw std::invalid_argument("unknown option " + arg);
    }
  } catch (const std::exception &e) {
    std::cerr << "Error: " << e.what() << "\n";
    return usage();
  }
  if (arena_path.empty() || tasks_path.empty() || out_path.empty()) return usage();
  if (o.reserve >= o.budget) {
    std::cerr << "Error: --reserve must be below --budget\n";
    return 2;
  }
  if (std::filesystem::exists(out_path)) {
    std::cerr << "Error: " << out_path << " exists; shadow records go to a new file\n";
    return 2;
  }
  std::vector<apeiron::query::shadow::Task> tasks;
  {
    std::ifstream in(tasks_path);
    if (!in) {
      std::cerr << "Error: cannot read " << tasks_path << "\n";
      return 2;
    }
    std::set<std::string> ids;
    std::size_t line_no = 0;
    for (std::string line; std::getline(in, line);) {
      ++line_no;
      if (line.find_first_not_of(" \t\r") == std::string::npos) continue;
      auto t = apeiron::query::shadow::parse_task(line);
      if (!t) {
        std::cerr << "Error: " << tasks_path << ":" << line_no << ": " << t.error() << "\n";
        return 2;
      }
      if (!ids.insert(t->id).second) {
        std::cerr << "Error: " << tasks_path << ":" << line_no << ": task id " << t->id << " is repeated\n";
        return 2;
      }
      tasks.push_back(std::move(*t));
    }
    if (tasks.empty()) {
      std::cerr << "Error: " << tasks_path << " holds no task\n";
      return 2;
    }
  }
  const auto cfg = load_config(config_path);
  std::string why;
  std::optional<apeiron::ArenaSession> session;
  try {
    session = apeiron::ArenaSession::open(
        arena_path, with_graph(session_options_from(cfg, embed_cmd, /*writable=*/false, embed_model), graph_name), why);
  } catch (const std::exception &e) {
    why = e.what();
  }
  if (!session) {
    std::cerr << "Error: cannot use arena " << arena_path << ": " << (why.empty() ? "it could not be opened" : why) << "\n";
    return 3;
  }
  std::ofstream out(out_path, std::ios::out | std::ios::trunc);
  if (!out) {
    std::cerr << "Error: cannot write " << out_path << "\n";
    return 2;
  }
  const auto sum = apeiron::query::shadow::run(*session, tasks, o, out);
  out.close();
  // A table of the means per arm.
  const auto s = confy::Value::parse(sum.json);
  std::cout << "Shadow run: " << sum.tasks << " task(s), " << sum.records << " record(s), " << sum.failed
            << " failed; records in " << out_path << "\n";
  const char *metrics[] = {"ndcg_at_k", "mrr", "evidence_recall", "all_facets", "contradiction_covered", "tokens", "wall_ms"};
  std::cout << "arm    ";
  for (const char *m : metrics) std::cout << std::setw(12) << (std::string(m).substr(0, 11));
  std::cout << "\n";
  for (const char *arm : apeiron::query::shadow::kArms) {
    if (!s["arms"].contains(arm)) continue;
    std::cout << std::left << std::setw(7) << arm << std::right;
    for (const char *m : metrics) {
      const auto &a = s["arms"][arm];
      if (a.contains(m) && !a[m]["mean"].is_null()) {
        std::ostringstream v;
        v << std::fixed << std::setprecision(3) << a[m]["mean"].get<double>();
        std::cout << std::setw(12) << v.str();
      } else {
        std::cout << std::setw(12) << "-";
      }
    }
    std::cout << "\n";
  }
  std::cout << "Expansion: " << (s["expansion"]["validated"].get<bool>()
                                     ? std::string("validated for this corpus (pass the records to aprn mcp --expansion-profile)")
                                     : "not validated: " + s["expansion"]["reason"].get<std::string>())
            << "\n";
  std::cout << "Answer accuracy, supported-claim precision and abstention are unjudged: fill the records' judgments.\n";
  return sum.failed ? 1 : 0;
}

int cmd_bundle(int argc, char *argv[], const std::string &config_path) {
  namespace bundle = apeiron::query::bundle;
  std::string arena_path, experiment, out_dir, verify_dir, embed_cmd, embed_model, graph_name, share = "keys";
  bundle::Options o;
  const auto usage = [] {
    std::cerr << "Usage: aprn bundle -f ARENA --experiment SAVED.json --out DIR [--share keys|text]\n"
                 "                   [--withhold TERMS] [--check-source]\n"
                 "       aprn bundle --verify DIR [-f ARENA]\n";
    return 2;
  };
  try {
    for (int i = 2; i < argc; ++i) {
      const std::string arg = argv[i];
      const auto value = [&]() -> std::string {
        if (i + 1 >= argc) throw std::invalid_argument(arg + " needs a value");
        return argv[++i];
      };
      if (arg == "-f" || arg == "--file") arena_path = value();
      else if (arg == "--experiment") experiment = value();
      else if (arg == "--out") out_dir = value();
      else if (arg == "--verify") verify_dir = value();
      else if (arg == "--share") {
        share = value();
        if (share != "keys" && share != "text") throw std::invalid_argument("--share takes keys or text");
      } else if (arg == "--withhold") {
        auto f = apeiron::query::cql2::parse_filter(value());
        if (!f) throw std::invalid_argument("--withhold: " + f.error());
        o.withhold = *f;
      } else if (arg == "--check-source") o.check_source = true;
      else if (arg == "--embed-cmd") embed_cmd = value();
      else if (arg == "--emodel") embed_model = value();
      else if (arg == "--graph") graph_name = value();
      else if (arg == "--config") ++i;
      else throw std::invalid_argument("unknown option " + arg);
    }
  } catch (const std::exception &e) {
    std::cerr << "Error: " << e.what() << "\n";
    return usage();
  }
  o.share_text = share == "text";
  const bool verifying = !verify_dir.empty();
  if (verifying ? (!experiment.empty() || !out_dir.empty()) : (arena_path.empty() || experiment.empty() || out_dir.empty()))
    return usage();
  std::optional<apeiron::ArenaSession> session;
  if (!arena_path.empty()) {
    const auto cfg = load_config(config_path);
    std::string why;
    try {
      session = apeiron::ArenaSession::open(
          arena_path, with_graph(session_options_from(cfg, embed_cmd, /*writable=*/false, embed_model), graph_name), why);
    } catch (const std::exception &e) {
      why = e.what();
    }
    if (!session) {
      std::cerr << "Error: cannot use arena " << arena_path << ": " << (why.empty() ? "it could not be opened" : why) << "\n";
      return 3;
    }
  }
  if (verifying) {
    const auto v = bundle::verify(verify_dir, session ? &*session : nullptr);
    if (!v) {
      std::cerr << "Error: " << v.error().message << "\n";
      return v.error().exit_code;
    }
    for (const auto &p : v->problems) std::cout << "problem: " << p << "\n";
    std::cout << "Bundle " << verify_dir << ": " << v->witnesses << " witness(es), "
              << (v->problems.empty() ? "intact" : std::to_string(v->problems.size()) + " problem(s)")
              << (v->replayed ? ", replayed on " + arena_path : std::string(", not replayed (no arena)")) << "\n";
    return v->problems.empty() ? 0 : 1;
  }
  const auto w = bundle::write(*session, experiment, out_dir, o);
  if (!w) {
    std::cerr << "Error: " << w.error().message << "\n";
    return w.error().exit_code;
  }
  std::cout << "Bundle " << out_dir << " (" << w->digest << "): " << w->witnesses << " witness(es), " << w->with_text
            << " with text, " << w->withheld << " withheld, " << w->unverified << " not verified against their source\n";
  return 0;
}

int cmd_shell(int argc, char *argv[], const std::string &config_path) {
  // Parse -f <arena> / --embed-cmd <cmd> / --write; --config is handled
  // globally in main().
  std::string arena_path;
  std::string embed_cmd;
  std::string embed_model;  // ING-04: declared model for LOAD/INSERT runs
  bool write_mode = false;  // T2-15: --write enables DML statements
  for (int i = 2; i < argc; ++i) {
    std::string arg = argv[i];
    if ((arg == "-f" || arg == "--file") && i + 1 < argc) {
      arena_path = argv[++i];
    } else if (arg == "--embed-cmd" && i + 1 < argc) {
      embed_cmd = argv[++i];
    } else if (arg == "--emodel" && i + 1 < argc) {
      embed_model = argv[++i];
    } else if (arg == "--write") {
      write_mode = true;
    } else if (arg == "--config") {
      ++i; // Handled globally in main()
    } else {
      // spec T17: unknown options are refused, not ignored; so is a path
      // without -f, which opened the demo graph.
      std::cerr << "Error: " << (!arg.empty() && arg[0] == '-' ? "unknown option: " : "unexpected argument: ") << arg
                << (!arg.empty() && arg[0] != '-' ? " (name the arena with -f)" : "") << "\n";
      return 1;
    }
  }

  auto cfg = load_config(config_path);

  // Same arena/demo split as `cql`: an explicit-but-missing arena is an
  // error; a session that opens but comes back empty falls through to the
  // demo graph.
  std::optional<apeiron::ArenaSession> session_opt;
  if (!arena_path.empty()) {
    if (!std::filesystem::exists(arena_path)) {
      std::cerr << "Error: arena not found: " << arena_path << "\n";
      return 1;
    }
    std::string why;
    try {
      session_opt = apeiron::ArenaSession::open(
          arena_path, session_options_from(cfg, embed_cmd, write_mode, embed_model), why);
    } catch (const std::exception &e) {
      why = e.what();
    }
    if (!session_opt) return refuse_unopened_arena(arena_path, why, false);
  }

  // T2-15: DML hooks only for --write sessions that actually opened an
  // arena; the demo fallback keeps them unset so DML reports the pinned
  // read-only error.
  if (session_opt && write_mode) {
    wire_mutation_hooks(session_opt->executor_context(), *session_opt);
  }

  // Tier-3: EXPORT SNAPSHOT works on every session (read-only included).
  if (session_opt) {
    wire_snapshot_export(session_opt->executor_context(), *session_opt);
  }

  apeiron::core::Graph demo_graph(0);
  std::vector<uint32_t> demo_communities;
  if (session_opt) {
    std::cout << "aprn shell — arena: " << arena_path << " ("
              << session_opt->node_count() << " nodes)\n";
  } else {
    demo_graph = build_demo_graph(30);
    demo_communities.reserve(demo_graph.num_nodes());
    for (uint32_t i = 0; i < demo_graph.num_nodes(); i++)
      demo_communities.push_back(i / 10);
    std::cout << "aprn shell — no arena loaded, using the demo graph ("
              << demo_graph.num_nodes() << " nodes)\n";
  }

  // Used by :tui, which a TUI-off build leaves out.
  [[maybe_unused]] apeiron::core::Graph &graph =
      session_opt ? session_opt->graph() : demo_graph;
  [[maybe_unused]] std::vector<uint32_t> &communities =
      session_opt ? session_opt->communities() : demo_communities;

  // ONE executor for the whole session — the state-persistence point.
  apeiron::query::ExecutorContext demo_ctx;
  demo_ctx.graph = &demo_graph;
  demo_ctx.communities = &demo_communities;
  demo_ctx.physarum = physarum_from_config(cfg);
  apeiron::query::Executor executor(
      session_opt ? session_opt->executor_context() : demo_ctx);

  apeiron::ui::Shell::Options shell_opts;
  if (session_opt) {
    // <arena>.history beside the arena file: one line per dispatched
    // statement. Demo sessions keep history in memory only.
    shell_opts.history_path = arena_path + ".history";
  }
  apeiron::ui::Shell shell(executor, shell_opts);
  // :inspect and :cql2: one dialect 2 session over the arena (none for the
  // demo graph).
  std::optional<apeiron::query::cql2::Session> cql2_session;
  if (session_opt) {
    cql2_session.emplace(*session_opt);
    shell.set_cql2_session(&*cql2_session);
  }

#ifdef APEIRON_HAS_TUI
  // :tui — exactly the dashboard cmd_tui runs, over the same session
  // and executor; the shell resumes when it exits (T2-17: ":repl" in
  // the dashboard also lands back here).
  const auto history_lines = static_cast<std::size_t>(
      cfg.get<int>("tui.command_history_lines", 4));
  const auto refresh_ms = static_cast<uint32_t>(
      cfg.get<int>("tui.refresh_rate_ms", 16));
  shell.set_tui_launcher([&]() -> std::string {
    if (const auto why = no_terminal_reason(); !why.empty()) return "Error: " + why;
    const auto mode = run_tui_dashboard(
        session_opt, graph, communities, executor, history_lines, nullptr,
        refresh_ms, 0, nullptr, cql2_session ? &*cql2_session : nullptr);
    return mode == apeiron::ui::ExitMode::ToRepl
               ? "Dashboard switched to the REPL — back to the shell."
               : "TUI closed — back to the shell.";
  });
#endif // APEIRON_HAS_TUI

  // T2-10: natural-language lines that fail CQL parsing fall through
  // to the NL hook. Route them to the same `aprn ask` subprocess the
  // one-shot command uses — but only with a real arena loaded; the
  // demo session has no file to hand the agent and keeps the built-in
  // placeholder reply (unit-tested in tests/test_shell.cpp).
  if (session_opt) {
    shell.set_nl_dispatch([&arena_path](const std::string &line) -> std::string {
      const int rc = spawn_agent_ask(arena_path, line, false);
      return rc == 0 ? "(aprn ask: answered above)"
                     : "(aprn ask failed with exit code " +
                           std::to_string(rc) + ")";
    });
  }

  std::cout << "CQL statements run in-session; :help lists shell escapes, "
               "quit exits.\n";

  // Thin getline loop: works on a terminal and on piped stdin (that is how
  // the shell is tested). EOF exits with status 0.
  std::string line;
  while (true) {
    std::cout << apeiron::ui::kShellPrompt << std::flush;
    if (!std::getline(std::cin, line)) break;
    // Ctrl-C while the statement runs stops it (ARC-03); at the prompt it
    // keeps its usual meaning.
    apeiron::ui::ShellResponse response;
    {
      apeiron::core::InterruptScope interrupt;
      executor.context().stop = interrupt.token();
      response = shell.handle_line(line);
      executor.context().stop = {};
    }
    if (!response.output.empty()) std::cout << response.output << "\n";
    if (response.action == apeiron::ui::ShellResponse::Action::Exit) break;
  }
  return 0;
}

int cmd_render(int argc, char *argv[]) {
  uint32_t canvas_w = 160;
  uint32_t canvas_h = 80;
  bool use_color = true;
  bool describe = false;
  bool legend = false;
  std::string arena_path;

  // Parse optional flags + optional arena path
  for (int i = 2; i < argc; i++) {
    std::string arg = argv[i];
    if ((arg == "-w" || arg == "--width") && i + 1 < argc) {
      const auto v = checked_whole(arg, argv[++i], 1, apeiron::ui::kMaxRenderSide);
      if (!v) return 1;
      canvas_w = static_cast<uint32_t>(*v);
    } else if ((arg == "-h" || arg == "--height") && i + 1 < argc) {
      const auto v = checked_whole(arg, argv[++i], 1, apeiron::ui::kMaxRenderSide);
      if (!v) return 1;
      canvas_h = static_cast<uint32_t>(*v);
    } else if (arg == "--no-color") {
      use_color = false;
    } else if (arg == "--describe") {
      describe = true;
    } else if (arg == "--legend") {
      legend = true;
    } else if (arg == "--config") {
      ++i; // Handled globally in main()
    } else if (arena_path.empty() && !arg.empty() && arg[0] != '-') {
      arena_path = arg;
    } else {
      // An unknown option, a second path, or -w/-h without a value.
      std::cerr << "Error: unexpected argument: " << arg << "\n"
                << "Usage: aprn render [PATH] [-w N] [-h N] [--no-color] [--legend] [--describe]\n";
      return 1;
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
    std::string why;
    try {
      // Rendering only reads the graph; open the arena read-only.
      apeiron::ArenaSession::Options ropts;
      ropts.read_only = true;
      session_opt = apeiron::ArenaSession::open(arena_path, ropts, why);
    } catch (const std::exception &e) {
      why = e.what();
    }
    if (!session_opt) return refuse_unopened_arena(arena_path, why, false);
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

  // Spec v1.1 "Visual language": a plain-text equivalent of the view,
  // readable by a screen reader, instead of the canvas.
  if (describe) {
    std::cout << apeiron::ui::describe_graph(graph, communities) << "\n";
    return 0;
  }
  auto output = apeiron::ui::render_graph(graph, canvas_w, canvas_h,
                                          communities, use_color);
  std::cout << output << "\n";
  if (legend) std::cout << apeiron::ui::render_legend() << "\n";
  return 0;
}

// ==== T2-06: `aprn analyze` — sampling schema discovery ========================

namespace schema_disco {

/// Pad `s` with trailing spaces to `width` (never truncates).
std::string pad_field(const std::string& s, std::size_t width) {
  std::string out = s;
  while (out.size() < width) out += ' ';
  return out;
}

/// One-decimal fixed text of a double (summary table cell).
std::string one_decimal(double v) {
  std::ostringstream oss;
  oss.precision(1);
  oss << std::fixed << v;
  return oss.str();
}

/// Classification label of one column for the summary table.
std::string_view column_role(const apeiron::systems::SchemaMapping& m,
                              const apeiron::systems::ColumnStats& st) {
  if (st.name == m.primary_key) return "primary key";
  if (st.name == m.text_column) return "text";
  if (st.name == m.embedding_column) return "embedding";
  for (const auto& c : m.categorical_columns) {
    if (c == st.name) return "categorical";
  }
  return "metadata";
}

int cmd_analyze(int argc, char* argv[]) {
  if (argc < 3) {
    std::cerr << "Error: usage: aprn analyze <file> [-o mapping.toml]\n";
    return 1;
  }

  std::string file_path;
  std::string output_path;
  for (int i = 2; i < argc; ++i) {
    std::string arg = argv[i];
    if ((arg == "-o" || arg == "--output") && i + 1 < argc) {
      output_path = argv[++i];
    } else if (arg == "--config") {
      ++i; // Handled globally in main()
    } else if (!arg.empty() && arg[0] == '-') {
      std::cerr << "Error: unknown option: " << arg << "\n";
      return 1;  // spec T17: unknown options are refused, not ignored
    } else if (file_path.empty()) {
      file_path = arg;
    }
  }

  if (file_path.empty()) {
    std::cerr << "Error: missing <file> argument\n";
    return 1;
  }

  apeiron::systems::SchemaDiscoverer discoverer;
  auto result = discoverer.analyze(file_path);
  if (!result) {
    std::cerr << "Error: " << result.error() << "\n";
    return 1;
  }
  const auto& m = *result;

  // Human-readable summary.
  std::cout << "Schema analysis: " << file_path << "\n";
  std::cout << "  Format:       " << m.format << "\n";
  std::cout << "  Rows sampled: " << m.rows_sampled << "\n";
  std::cout << "  Columns:      " << m.columns.size() << "\n";
  std::cout << "  " << pad_field("column", 16) << pad_field("kind", 10)
            << pad_field("distinct", 9) << pad_field("nulls", 7)
            << pad_field("avg len", 8) << "classification\n";
  for (const auto& st : m.columns) {
    const bool is_array = st.kind == apeiron::systems::ColumnKind::FloatArray;
    const std::string distinct = is_array ? std::string("-")
                                         : std::to_string(st.distinct);
    std::cout << "  " << pad_field(st.name, 16)
              << pad_field(apeiron::systems::column_kind_name(st.kind), 10)
              << pad_field(distinct, 9)
              << pad_field(std::to_string(st.null_count), 7)
              << pad_field(one_decimal(st.mean_len()), 8)
              << column_role(m, st) << "\n";
  }

  // Mapping TOML: stdout, or the -o file.
  const std::string toml = m.emit_toml();
  if (output_path.empty()) {
    std::cout << "\n" << toml;
    return 0;
  }
  if (auto why = apeiron::core::publish_atomically(output_path, std::as_bytes(std::span<const char>(toml)))) {
    std::cerr << "Error: cannot write to: " << output_path << " (" << *why << ")\n";
    return 1;
  }
  std::cout << "\nWrote schema mapping to: " << output_path << "\n";
  return 0;
}

} // namespace schema_disco

// ==== T2-11: curation commands ================================================

namespace curation {

/// Parse an arena entity id: unsigned decimal, full string, no leading '-'.
std::optional<apeiron::EntityId> parse_entity_id(const std::string &s) {
  if (s.empty() || s[0] == '-' ||
      !std::isdigit(static_cast<unsigned char>(s[0]))) {
    return std::nullopt;
  }
  char *end = nullptr;
  errno = 0;
  const unsigned long long v = std::strtoull(s.c_str(), &end, 10);
  if (errno != 0 || end == s.c_str() || *end != '\0') {
    return std::nullopt;
  }
  return static_cast<apeiron::EntityId>(v);
}

/// Print a CurationResult and derive the exit code: the summary goes to
/// stdout (exit 0), the error to stderr (exit 1).
int report(const apeiron::systems::CurationResult &result) {
  if (result) {
    std::cout << *result << "\n";
    return 0;
  }
  std::cerr << "Error: " << result.error() << "\n";
  return 1;
}

/// Open the arena at `path` through ArenaSession (read-only per `ro`) and
/// hand it to `fn`. Mutating curation ops need a writable session; the
/// list variants of tag/note pass ro=true.
template <typename Fn>
int with_session(const std::string &path, bool ro, Fn &&fn) {
  if (!std::filesystem::exists(path)) {
    std::cerr << "Error: arena not found: " << path << "\n";
    return 1;
  }
  try {
    apeiron::ArenaSession::Options opts;
    opts.read_only = ro;
    auto session = apeiron::ArenaSession::open(path, opts);
    if (!session) {
      std::cerr << "Error: cannot open arena: " << path << "\n";
      return 1;
    }
    return fn(*session);
  } catch (const std::exception &e) {
    std::cerr << "Error: " << e.what() << "\n";
    return 1;
  }
}

/// Collect the positional args after the command, skipping --config pairs
/// (handled globally in main()).
std::vector<std::string> collect_positional(int argc, char *argv[]) {
  std::vector<std::string> positional;
  for (int i = 2; i < argc; ++i) {
    std::string arg = argv[i];
    if (arg == "--config" && i + 1 < argc) {
      ++i;
    } else {
      positional.push_back(arg);
    }
  }
  return positional;
}

/// Join args [begin, end) with single spaces.
std::string join_args(const std::vector<std::string> &args,
                      std::size_t begin) {
  std::string out;
  for (std::size_t i = begin; i < args.size(); ++i) {
    if (!out.empty()) out += ' ';
    out += args[i];
  }
  return out;
}

int cmd_link(int argc, char *argv[]) {
  // Each link records an assertion (spec GRA-04): --rationale says why,
  // --op-id makes a retry idempotent.
  std::vector<std::string> positional;
  float weight = 1.0f;
  apeiron::systems::AssertOptions opts;
  opts.actor = "cli";
  for (int i = 2; i < argc; ++i) {
    const std::string arg = argv[i];
    if (arg == "--weight" && i + 1 < argc) {
      const auto v = checked_real(arg, argv[++i], 0.0,
                                  static_cast<double>(std::numeric_limits<float>::max()), /*lo_open=*/true);
      if (!v) return 1;
      weight = static_cast<float>(*v);
    } else if (arg == "--rationale" && i + 1 < argc) {
      opts.rationale = argv[++i];
    } else if (arg == "--op-id" && i + 1 < argc) {
      opts.op_id = argv[++i];
    } else if (arg == "--config" && i + 1 < argc) {
      ++i;
    } else {
      positional.push_back(arg);
    }
  }
  if (positional.size() != 3) {
    std::cerr << "Error: usage: aprn link <path> <a> <b> [--weight W] [--rationale TEXT] "
                 "[--op-id ID]\n";
    return 1;
  }
  const auto a = parse_entity_id(positional[1]);
  const auto b = parse_entity_id(positional[2]);
  if (!a || !b) {
    std::cerr << "Error: <a> and <b> must be entity ids (unsigned "
                 "integers)\n";
    return 1;
  }
  return with_session(positional[0], false,
                     [&](apeiron::ArenaSession &s) {
                       return report(
                           apeiron::systems::link(s, *a, *b, weight, opts));
                     });
}

int cmd_unlink(int argc, char *argv[]) {
  // Default: the Manual relation (what `aprn link` adds); --type removes
  // another single relation, --all every relation, --assertion one
  // assertion (spec GRA-04).
  std::vector<std::string> positional;
  bool all = false;
  std::optional<std::string> type_name;
  std::optional<uint64_t> assertion;
  std::string reason;
  for (int i = 2; i < argc; ++i) {
    const std::string arg = argv[i];
    if (arg == "--config" && i + 1 < argc) {
      ++i;
    } else if (arg == "--all") {
      all = true;
    } else if (arg == "--type" && i + 1 < argc) {
      type_name = argv[++i];
    } else if (arg == "--assertion" && i + 1 < argc) {
      const auto id = parse_entity_id(argv[++i]);
      if (!id) {
        std::cerr << "Error: --assertion takes an assertion id (unsigned integer)\n";
        return 1;
      }
      assertion = *id;
    } else if (arg == "--reason" && i + 1 < argc) {
      reason = argv[++i];
    } else {
      positional.push_back(arg);
    }
  }
  const char *usage =
      "Error: usage: aprn unlink <path> <a> <b> [--type T | --all]\n"
      "       aprn unlink <path> --assertion N [--reason TEXT]\n";
  if (assertion) {
    if (positional.size() != 1 || all || type_name) {
      std::cerr << usage;
      return 1;
    }
    return with_session(positional[0], false, [&](apeiron::ArenaSession &s) {
      return report(apeiron::systems::unlink_assertion(s, *assertion, reason, "cli"));
    });
  }
  if (positional.size() != 3 || (all && type_name) || !reason.empty()) {
    std::cerr << usage;
    return 1;
  }
  uint8_t type = static_cast<uint8_t>(apeiron::core::EdgeType::Manual);
  if (type_name) {
    bool found = false;
    for (uint8_t t = 0; t <= static_cast<uint8_t>(apeiron::core::EdgeType::Manual); ++t) {
      if (apeiron::util::edge_type_name(t) == *type_name) {
        type = t;
        found = true;
      }
    }
    if (!found) {
      std::cerr << "Error: unknown edge type '" << *type_name
                << "' (Original, HNSW, Hallucinated, Physarum or Manual)\n";
      return 1;
    }
  }
  const auto a = parse_entity_id(positional[1]);
  const auto b = parse_entity_id(positional[2]);
  if (!a || !b) {
    std::cerr << "Error: <a> and <b> must be entity ids (unsigned "
                 "integers)\n";
    return 1;
  }
  return with_session(positional[0], false,
                     [&](apeiron::ArenaSession &s) {
                       return report(
                           all ? apeiron::systems::unlink(s, *a, *b)
                               : apeiron::systems::unlink_relation(s, *a, *b, type));
                     });
}

int cmd_relations(int argc, char *argv[]) {
  // The relations between two entities and the assertions behind each
  // (spec GRA-04). Read-only.
  std::vector<std::string> positional;
  bool json = false;
  for (int i = 2; i < argc; ++i) {
    const std::string arg = argv[i];
    if (arg == "--config" && i + 1 < argc) {
      ++i;
    } else if (arg == "--json") {
      json = true;
    } else {
      positional.push_back(arg);
    }
  }
  if (positional.size() != 3) {
    std::cerr << "Error: usage: aprn relations <path> <a> <b> [--json]\n";
    return 1;
  }
  const auto a = parse_entity_id(positional[1]);
  const auto b = parse_entity_id(positional[2]);
  if (!a || !b) {
    std::cerr << "Error: <a> and <b> must be entity ids (unsigned integers)\n";
    return 1;
  }
  return with_session(positional[0], true, [&](apeiron::ArenaSession &s) {
    auto rep = apeiron::systems::relations_between(s, *a, *b);
    if (!rep) {
      std::cerr << "Error: " << rep.error() << "\n";
      return 1;
    }
    const std::string arena_id = apeiron::core::arena_id_hex(s.arena().superblock());
    // ID-03: accepted proposals on this pair whose acceptance grants assert
    // are displayed as reviewed assertions; navigate or rank alone is not.
    struct Reviewed {
      std::string proposal;
      apeiron::systems::Decision decision;
    };
    std::vector<Reviewed> reviewed;
    if (auto store = apeiron::systems::load_proposals(s)) {
      const std::string now = apeiron::systems::utc_now();
      const auto lo = std::min(*a, *b), hi = std::max(*a, *b);
      for (const auto &set : store->sets())
        for (const auto &p : set.proposals) {
          if (p.a.entity != lo || p.b.entity != hi) continue;
          if (!(store->grants(p, now) & apeiron::systems::kGrantAssert)) continue;
          for (auto it = p.history.rbegin(); it != p.history.rend(); ++it)
            if (it->to == apeiron::systems::ProposalState::Accepted) {
              reviewed.push_back({p.id, *it});
              break;
            }
        }
    }
    if (json) {
      apeiron::util::JsonWriter w;
      w.begin_object();
      w.key("a"); w.value(static_cast<uint64_t>(*a));
      w.key("b"); w.value(static_cast<uint64_t>(*b));
      w.key("relations");
      w.begin_array();
      for (const auto &r : rep->relations) {
        w.begin_object();
        w.key("type"); w.value(apeiron::util::edge_type_name(static_cast<uint8_t>(r.type)));
        w.key("forward"); w.value(r.forward);
        w.key("backward"); w.value(r.backward);
        w.key("visible"); w.value(r.visible);
        w.key("weight"); w.value(static_cast<double>(r.weight));
        w.key("assertions");
        w.begin_array();
        for (const auto id : r.assertions) w.value(id);
        w.end_array();
        w.key("origin"); w.value(r.unrecorded ? "unrecorded" : "asserted");
        w.end_object();
      }
      w.end_array();
      w.key("assertions");
      w.begin_array();
      for (const auto &x : rep->history) w.raw(apeiron::systems::assertion_json(x, arena_id));
      w.end_array();
      w.key("issues");
      w.begin_array();
      for (const auto &i : rep->issues) {
        w.begin_object();
        w.key("assertion"); w.value(i.id);
        w.key("kind"); w.value(i.kind);
        w.key("detail"); w.value(i.detail);
        w.end_object();
      }
      w.end_array();
      w.key("reviewed_assertions");
      w.begin_array();
      for (const auto &r : reviewed) {
        w.begin_object();
        w.key("proposal"); w.value(r.proposal);
        w.key("grants"); w.value(apeiron::systems::grant_names(r.decision.grants));
        w.key("actor"); w.value(r.decision.actor);
        w.key("rationale"); w.value(r.decision.rationale);
        w.key("evidence");
        w.begin_array();
        for (const auto &e : r.decision.evidence) w.value(e);
        w.end_array();
        w.key("valid_until"); w.value(r.decision.valid_until);
        w.key("at"); w.value(r.decision.at);
        w.end_object();
      }
      w.end_array();
      w.end_object();
      std::cout << w.str() << "\n";
      return 0;
    }
    if (rep->relations.empty() && reviewed.empty()) {
      std::cout << "No relation between " << *a << " and " << *b << "\n";
    }
    for (const auto &r : rep->relations) {
      std::cout << apeiron::util::edge_type_name(static_cast<uint8_t>(r.type)) << "  "
                << (r.forward && r.backward ? "<->" : r.forward ? "-> " : r.backward ? "<- " : " x ")
                << "  weight " << r.weight << (r.visible ? "  visible" : "  suppressed");
      if (!r.assertions.empty()) {
        std::cout << "  assertions";
        for (const auto id : r.assertions) std::cout << " " << id;
      } else if (r.unrecorded) {
        std::cout << "  origin not recorded";
      } else {
        std::cout << "  (asserted, not in the graph)";
      }
      std::cout << "\n";
    }
    for (const auto &x : rep->history) {
      std::cout << "  #" << x.id << " " << apeiron::util::edge_type_name(static_cast<uint8_t>(x.type))
                << " " << x.src << "@" << x.src_inc << (x.symmetric ? " <-> " : " -> ") << x.dst
                << "@" << x.dst_inc << " w=" << x.weight << " "
                << apeiron::systems::assertion_state_name(x.state)
                << (x.recorded ? "" : " (origin unrecorded)") << " by " << (x.actor.empty() ? "-" : x.actor)
                << " at " << x.at;
      if (!x.rationale.empty()) std::cout << " — " << x.rationale;
      if (x.state != apeiron::systems::AssertionState::Active) std::cout << " [" << x.end_reason << "]";
      std::cout << "\n";
    }
    for (const auto &i : rep->issues) {
      std::cout << "  issue: assertion " << i.id << " " << i.kind << ": " << i.detail << "\n";
    }
    for (const auto &r : reviewed) {
      std::cout << "reviewed assertion " << r.proposal << " by " << (r.decision.actor.empty() ? "-" : r.decision.actor)
                << " at " << r.decision.at << " — " << r.decision.rationale << " (evidence:";
      for (const auto &e : r.decision.evidence) std::cout << " " << e << ";";
      std::cout << " not a relation of the corpus)\n";
    }
    return 0;
  });
}

int cmd_delete(int argc, char *argv[]) {
  auto positional = collect_positional(argc, argv);
  if (positional.size() < 2) {
    std::cerr << "Error: usage: aprn delete <path> <id>\n";
    return 1;
  }
  const auto id = parse_entity_id(positional[1]);
  if (!id) {
    std::cerr << "Error: <id> must be an entity id (unsigned integer)\n";
    return 1;
  }
  return with_session(positional[0], false,
                     [&](apeiron::ArenaSession &s) {
                       return report(apeiron::systems::delete_entity(s, *id));
                     });
}

/// `aprn plan --passages N --dim D [...]` (spec Part 19, "Capacity
/// planning"): what a corpus needs, the region that limits an arena of a
/// given size and the smallest viable size, before ingestion.
int cmd_plan(int argc, char *argv[]) {
  namespace sys = apeiron::systems;
  sys::PlanInput in;
  bool json_out = false;
  std::optional<uint64_t> bytes_per_passage;
  const auto args = collect_positional(argc, argv);
  const auto usage = [] {
    std::cerr << "Error: usage: aprn plan --passages N --dim D [--text-bytes T | --bytes-per-passage B] "
                 "[--metadata-bytes X] [--M 16] [--arcs A] [--workers W] [--entity-capacity C] [--size-mb S] [--json]\n";
    return 1;
  };
  for (std::size_t i = 0; i < args.size(); ++i) {
    const auto &a = args[i];
    if (a == "--json") {
      json_out = true;
      continue;
    }
    if (!a.starts_with("--") || i + 1 >= args.size()) return usage();
    // 32-bit fields stop at UINT32_MAX instead of wrapping; the rest are
    // 64-bit and the plan saturates its own products.
    const bool narrow = a == "--dim" || a == "--M" || a == "--workers";
    const auto parsed = checked_whole(a, args[i + 1].c_str(), 0, narrow ? UINT32_MAX : UINT64_MAX);
    if (!parsed) return 1;
    const uint64_t v = *parsed;
    ++i;
    if (a == "--passages") in.passages = v;
    else if (a == "--dim") in.dim = static_cast<uint32_t>(v);
    else if (a == "--text-bytes") in.text_bytes = v;
    else if (a == "--bytes-per-passage") bytes_per_passage = v;
    else if (a == "--metadata-bytes") in.metadata_bytes = v;
    else if (a == "--M") in.M = static_cast<uint32_t>(v);
    else if (a == "--arcs") in.arcs = v;
    else if (a == "--workers") in.workers = static_cast<uint32_t>(v);
    else if (a == "--entity-capacity") in.entity_capacity = v;
    else if (a == "--size-mb") in.size_mib = v;
    else return usage();
  }
  if (bytes_per_passage) {
    if (in.text_bytes) {
      std::cerr << "Error: give --text-bytes or --bytes-per-passage, not both\n";
      return 1;
    }
    in.text_bytes = saturating_mul(*bytes_per_passage, in.passages);
  } else if (!in.text_bytes) {
    in.text_bytes = saturating_mul(600, in.passages);  // the spec's planning default
  }
  const auto plan = sys::plan_capacity(in);
  if (!plan.error.empty()) {
    std::cerr << "Error: " << plan.error << "\n";
    return 1;
  }
  const auto fits_json = [](apeiron::util::JsonWriter &w, const std::vector<sys::RegionFit> &f) {
    w.begin_array();
    for (const auto &r : f) {
      w.begin_object();
      w.key("region"); w.value(r.region);
      w.key("need"); w.value(r.need);
      w.key("room"); w.value(r.room);
      w.key("fits"); w.value(r.fits);
      w.end_object();
    }
    w.end_array();
  };
  if (json_out) {
    apeiron::util::JsonWriter w;
    w.begin_object();
    w.key("kind"); w.value("capacity_plan");
    w.key("input");
    w.begin_object();
    w.key("passages"); w.value(in.passages);
    w.key("dim"); w.value(static_cast<uint64_t>(in.dim));
    w.key("M"); w.value(static_cast<uint64_t>(in.M));
    w.key("text_bytes"); w.value(in.text_bytes);
    w.key("metadata_bytes"); w.value(in.metadata_bytes);
    w.key("arcs"); w.value(in.arcs ? in.arcs : saturating_mul(20, in.passages));
    w.key("workers"); w.value(static_cast<uint64_t>(in.workers));
    w.key("entity_capacity"); w.value(in.entity_capacity ? in.entity_capacity : apeiron::kDefaultEntityCapacity);
    w.end_object();
    w.key("units"); w.value("bytes; sizes in MiB");
    w.key("estimates");
    w.begin_array();
    for (const auto &e : plan.estimates) {
      w.begin_object();
      w.key("item"); w.value(e.item);
      w.key("formula"); w.value(e.formula);
      w.key("bytes"); w.value(e.bytes);
      w.end_object();
    }
    w.end_array();
    w.key("size_mib");
    if (in.size_mib) w.value(*in.size_mib); else w.null_value();
    w.key("at_size");
    if (in.size_mib) fits_json(w, plan.at_size); else w.null_value();
    w.key("fits");
    if (in.size_mib) w.value(plan.fits); else w.null_value();
    w.key("limiting");
    if (in.size_mib) w.value(plan.limiting); else w.null_value();
    w.key("smallest_mib");
    if (plan.smallest_mib) w.value(*plan.smallest_mib); else w.null_value();
    w.key("at_smallest");
    if (plan.smallest_mib) fits_json(w, plan.at_smallest); else w.null_value();
    w.key("limiting_at_smallest");
    if (plan.smallest_mib) w.value(plan.limiting_at_smallest); else w.null_value();
    w.key("no_fit");
    if (plan.smallest_mib) w.null_value(); else w.value(plan.no_fit);
    w.end_object();
    std::cout << w.str() << "\n";
  } else {
    std::cout << "Planning estimates (decimal MB = 10^6 bytes):\n";
    for (const auto &e : plan.estimates)
      std::cout << "  " << e.item << " (" << e.formula << "): " << static_cast<double>(e.bytes) / 1e6 << " MB\n";
    const auto show = [](const std::vector<sys::RegionFit> &f) {
      for (const auto &r : f)
        std::cout << "    " << r.region << ": need " << r.need << " of " << r.room << (r.fits ? "" : "  DOES NOT FIT") << "\n";
    };
    if (in.size_mib) {
      std::cout << "An arena of " << *in.size_mib << " MiB " << (plan.fits ? "fits" : "does not fit")
                << "; limiting region: " << plan.limiting << "\n";
      show(plan.at_size);
    }
    if (plan.smallest_mib) {
      std::cout << "Smallest viable size: " << *plan.smallest_mib << " MiB (limiting: " << plan.limiting_at_smallest
                << "); one ingest, before later appends, which repack\n";
      show(plan.at_smallest);
    } else {
      std::cout << "No arena size fits: " << plan.no_fit << "\n";
    }
  }
  // 4: the arena does not fit at --size-mb, or at any size.
  if ((in.size_mib && !plan.fits) || !plan.smallest_mib) return 4;
  return 0;
}

/// `aprn retract <path> <source> [--dry-run] [--json]` (spec Part 10):
/// list what depends on a source, then delete its passages.
int cmd_retract(int argc, char *argv[]) {
  std::vector<std::string> positional;
  bool dry_run = false, json_out = false;
  for (const auto &a : collect_positional(argc, argv)) {
    if (a == "--dry-run") dry_run = true;
    else if (a == "--json") json_out = true;
    else positional.push_back(a);
  }
  if (positional.size() != 2) {
    std::cerr << "Error: usage: aprn retract <path> <source-digest-or-revision> [--dry-run] [--json]\n";
    return 1;
  }
  return with_session(positional[0], dry_run, [&](apeiron::ArenaSession &s) {
    auto deps = dry_run ? apeiron::systems::source_dependents(s, positional[1])
                        : apeiron::systems::retract_source(s, positional[1]);
    if (!deps) {
      std::cerr << "Error: " << deps.error() << "\n";
      return 1;
    }
    if (json_out) {
      apeiron::util::JsonWriter w;
      w.begin_object();
      w.key("source"); w.value(deps->source);
      w.key("retracted"); w.value(!dry_run && !deps->passages.empty());
      w.key("passages");
      w.begin_array();
      for (const auto e : deps->passages) w.value(static_cast<uint64_t>(e));
      w.end_array();
      w.key("relations"); w.value(deps->relations);
      w.key("assertions");
      w.begin_array();
      for (const auto a : deps->assertions) w.value(a);
      w.end_array();
      w.key("proposals");
      w.begin_array();
      for (const auto &p : deps->proposals) w.value(p);
      w.end_array();
      w.end_object();
      std::cout << w.take() << "\n";
    } else {
      std::cout << (dry_run ? "would retract " : "retracted ") << deps->passages.size() << " passage(s) of "
                << deps->source << ": " << deps->relations << " half-edge(s), " << deps->assertions.size()
                << " active assertion(s) " << (dry_run ? "to retire" : "retired") << ", "
                << deps->proposals.size() << " accepted proposal(s) " << (dry_run ? "to suspend" : "suspended")
                << "\n";
      for (const auto &p : deps->proposals) std::cout << "  proposal " << p << "\n";
    }
    if (deps->passages.empty()) {
      std::cerr << "Error: no live passage comes from " << deps->source << "\n";
      return 1;
    }
    return 0;
  });
}

/// `aprn exposure <path> record|report|forget ...` (spec Part 18, "Feedback
/// with an exposure record"): what a packet showed is logged by
/// `aprn cql --dialect 2 --log-exposure`; the host then records what was
/// done with it and what independently happened.
int cmd_exposure(int argc, char *argv[]) {
  namespace sys = apeiron::systems;
  std::vector<std::string> positional;
  std::map<std::string, std::string> flags;
  bool json_out = false;
  const auto args = collect_positional(argc, argv);
  for (std::size_t i = 0; i < args.size(); ++i) {
    const auto &a = args[i];
    if (a == "--json") json_out = true;
    else if (a.starts_with("--") && i + 1 < args.size()) flags[a.substr(2)] = args[++i];
    else if (a.starts_with("--")) {
      std::cerr << "Error: " << a << " needs a value\n";
      return 1;
    } else positional.push_back(a);
  }
  const auto usage = [] {
    std::cerr << "Error: usage: aprn exposure <path> record <exposure> --action used|cited|ignored|opened "
                 "--result pass|fail|none [--passage KEY] [--task-version V] [--source independent|assertion]\n"
                 "       aprn exposure <path> report [--json]\n"
                 "       aprn exposure <path> forget --task TASK\n";
    return 1;
  };
  if (positional.size() < 2) return usage();
  const std::filesystem::path arena = positional[0];
  const std::string verb = positional[1];
  auto log = sys::ExposureLog::load(arena);
  if (!log) {
    std::cerr << "Error: " << log.error() << "\n";
    return 3;
  }
  if (verb == "record") {
    if (positional.size() != 3 || !flags.count("action") || !flags.count("result")) return usage();
    sys::ExposureOutcome o;
    o.exposure = positional[2];
    o.action = flags["action"];
    o.result = flags["result"];
    o.passage = flags.count("passage") ? flags["passage"] : std::string();
    o.task_version = flags.count("task-version") ? flags["task-version"] : std::string();
    const auto src = sys::parse_outcome_source(flags.count("source") ? flags["source"] : "independent");
    if (!src) {
      std::cerr << "Error: --source is independent or assertion\n";
      return 1;
    }
    o.source = *src;
    o.at = sys::utc_now();
    if (auto ok = log->record_outcome(o); !ok) {
      std::cerr << "Error: " << ok.error() << "\n";
      return 1;
    }
    if (json_out) std::cout << sys::exposure_outcome_json(o) << "\n";
    else std::cout << "recorded " << o.action << " -> " << o.result << " for " << o.exposure << "\n";
    return 0;
  }
  if (verb == "forget") {
    if (positional.size() != 2 || !flags.count("task")) return usage();
    auto n = log->forget_task(flags["task"]);
    if (!n) {
      std::cerr << "Error: " << n.error() << "\n";
      return 3;
    }
    std::cout << "forgot " << *n << " showing(s) of task " << flags["task"] << " and their outcomes\n";
    return 0;
  }
  if (verb == "report") {
    if (positional.size() != 2) return usage();
    const auto sum = log->summarize();
    if (json_out) {
      apeiron::util::JsonWriter w;
      w.begin_object();
      w.key("kind"); w.value("exposure_report");
      w.key("showings"); w.value(static_cast<uint64_t>(log->shown().size()));
      w.key("outcomes"); w.value(static_cast<uint64_t>(log->outcomes().size()));
      w.key("passages");
      w.begin_array();
      for (const auto &e : sum) {
        w.begin_object();
        w.key("passage"); w.value(e.passage);
        w.key("shown"); w.value(e.shown);
        w.key("skipped"); w.value(e.skipped);
        w.key("mean_position"); w.value(e.mean_position);
        w.key("actions");
        w.begin_object();
        for (const auto &[k, v] : e.actions) { w.key(k); w.value(v); }
        w.end_object();
        w.key("independent");
        w.begin_object();
        w.key("pass"); w.value(e.independent_pass);
        w.key("fail"); w.value(e.independent_fail);
        w.key("none"); w.value(e.independent_none);
        w.end_object();
        w.key("assertions"); w.value(e.assertions);
        w.end_object();
      }
      w.end_array();
      w.end_object();
      std::cout << w.str() << "\n";
    } else {
      std::cout << log->shown().size() << " showing(s), " << log->outcomes().size() << " outcome(s)\n";
      for (const auto &e : sum)
        std::cout << "  " << e.passage.substr(0, 24) << "  shown " << e.shown << ", skipped " << e.skipped
                  << ", independent pass/fail/none " << e.independent_pass << "/" << e.independent_fail << "/"
                  << e.independent_none << ", assertions " << e.assertions << "\n";
    }
    return 0;
  }
  return usage();
}

int cmd_tag(int argc, char *argv[]) {
  auto positional = collect_positional(argc, argv);
  if (positional.size() < 2) {
    std::cerr << "Error: usage: aprn tag <path> <id> [tag...]\n";
    return 1;
  }
  const auto id = parse_entity_id(positional[1]);
  if (!id) {
    std::cerr << "Error: <id> must be an entity id (unsigned integer)\n";
    return 1;
  }
  // No tags given: list the current ones on a read-only session.
  if (positional.size() == 2) {
    return with_session(positional[0], true,
                        [&](apeiron::ArenaSession &s) {
                          const auto tags = apeiron::systems::get_tags(s, *id);
                          if (tags.empty()) {
                            std::cout << "(no tags)\n";
                          } else {
                            for (const auto &t : tags) std::cout << t << "\n";
                          }
                          return 0;
                        });
  }
  std::vector<std::string> tags(positional.begin() + 2, positional.end());
  for (const auto &t : tags) {
    // A mistyped option (`--json`) would replace the whole tag list.
    if (t.starts_with("--")) {
      std::cerr << "Error: unknown option " << t << " (a tag cannot start with --)\n";
      return 1;
    }
  }
  return with_session(positional[0], false,
                     [&](apeiron::ArenaSession &s) {
                       return report(apeiron::systems::set_tags(s, *id, tags));
                     });
}

int cmd_note(int argc, char *argv[]) {
  auto positional = collect_positional(argc, argv);
  if (positional.size() < 2) {
    std::cerr << "Error: usage: aprn note <path> <id> [text...]\n";
    return 1;
  }
  const auto id = parse_entity_id(positional[1]);
  if (!id) {
    std::cerr << "Error: <id> must be an entity id (unsigned integer)\n";
    return 1;
  }
  // No text given: list the note log on a read-only session.
  if (positional.size() == 2) {
    return with_session(positional[0], true,
                        [&](apeiron::ArenaSession &s) {
                          const auto notes =
                              apeiron::systems::get_notes(s, *id);
                          if (notes.empty()) {
                            std::cout << "(no notes)\n";
                          } else {
                            for (std::size_t i = 0; i < notes.size(); ++i) {
                              std::cout << (i + 1) << ". " << notes[i]
                                        << "\n";
                            }
                          }
                          return 0;
                        });
  }
  const std::string text = join_args(positional, 2);
  return with_session(positional[0], false,
                     [&](apeiron::ArenaSession &s) {
                       return report(apeiron::systems::add_note(s, *id, text));
                     });
}

int cmd_edit_meta(int argc, char *argv[]) {
  auto positional = collect_positional(argc, argv);
  if (positional.size() < 3) {
    std::cerr << "Error: usage: aprn edit-meta <path> <id> <json>\n";
    return 1;
  }
  const auto id = parse_entity_id(positional[1]);
  if (!id) {
    std::cerr << "Error: <id> must be an entity id (unsigned integer)\n";
    return 1;
  }
  const std::string json = join_args(positional, 2);
  return with_session(positional[0], false,
                     [&](apeiron::ArenaSession &s) {
                       return report(apeiron::systems::edit_meta(s, *id, json));
                     });
}

} // namespace curation

// ---- Proposals and review (spec Part 10, EVO-01/02) -------------------------

namespace evolution {

namespace sys = apeiron::systems;
using curation::with_session;

/// "3@0" for an entity reference.
std::string ref_text(const sys::EntityRef &r) {
  return std::to_string(r.entity) + "@" + std::to_string(r.inc);
}

std::string witness_text(const std::vector<sys::EntityRef> &path) {
  std::string out;
  for (std::size_t i = 1; i + 1 < path.size(); ++i)
    out += (i > 1 ? "-" : "") + std::to_string(path[i].entity);
  return out;
}

std::optional<uint64_t> parse_u64(const std::string &s) {
  if (s.empty() || s.size() > 19) return std::nullopt;
  uint64_t v = 0;
  for (const char c : s) {
    if (c < '0' || c > '9') return std::nullopt;
    v = v * 10 + static_cast<uint64_t>(c - '0');
  }
  return v;
}

int cmd_propose(int argc, char *argv[]) {
  std::vector<std::string> positional;
  sys::ProposeOptions opt;
  opt.actor = "cli";
  opt.score.method = sys::LinkMethod::Ch3L2;
  opt.score.max = 100;
  bool json = false;
  std::string seeds, pairs;
  auto need = [&](int &i, const char *flag) -> std::optional<std::string> {
    if (i + 1 >= argc) {
      std::cerr << "Error: " << flag << " needs a value\n";
      return std::nullopt;
    }
    return std::string(argv[++i]);
  };
  for (int i = 2; i < argc; ++i) {
    const std::string arg = argv[i];
    if (arg == "--config" && i + 1 < argc) {
      ++i;
    } else if (arg == "--json") {
      json = true;
    } else if (arg == "--method") {
      auto v = need(i, "--method");
      if (!v) return 1;
      const auto m = sys::parse_link_method(*v);
      if (!m) {
        std::cerr << "Error: unknown method '" << *v << "'\n";
        return 1;
      }
      opt.score.method = *m;
    } else if (arg == "--max" || arg == "--witnesses" || arg == "--max-work" ||
               arg == "--max-paths") {
      auto v = need(i, arg.c_str());
      if (!v) return 1;
      const auto n = parse_u64(*v);
      if (!n) {
        std::cerr << "Error: " << arg << " must be a nonnegative integer\n";
        return 1;
      }
      if (arg == "--max") opt.score.max = static_cast<uint32_t>(std::min<uint64_t>(*n, UINT32_MAX));
      else if (arg == "--witnesses") opt.score.witnesses = static_cast<uint32_t>(std::min<uint64_t>(*n, 1000));
      else if (arg == "--max-work") opt.score.max_work = *n;
      else opt.score.max_paths_per_pair = *n;
    } else if (arg == "--threshold") {
      auto v = need(i, "--threshold");
      if (!v) return 1;
      char *end = nullptr;
      const double t = std::strtod(v->c_str(), &end);
      if (end == v->c_str() || *end != '\0' || !std::isfinite(t) || t < 0) {
        std::cerr << "Error: --threshold must be a finite number >= 0\n";
        return 1;
      }
      opt.score.threshold = t;
    } else if (arg == "--seeds") {
      auto v = need(i, "--seeds");
      if (!v) return 1;
      seeds = *v;
    } else if (arg == "--pairs") {
      auto v = need(i, "--pairs");
      if (!v) return 1;
      pairs = *v;
    } else if (arg == "--expires") {
      auto v = need(i, "--expires");
      if (!v) return 1;
      opt.expires = *v;
    } else if (arg == "--op-id") {
      auto v = need(i, "--op-id");
      if (!v) return 1;
      opt.op_id = *v;
    } else if (!arg.empty() && arg[0] == '-') {
      std::cerr << "Error: unknown option " << arg << "\n";
      return 1;
    } else {
      positional.push_back(arg);
    }
  }
  if (positional.size() != 1 || (!seeds.empty() && !pairs.empty())) {
    std::cerr << "Error: usage: aprn propose <path> [--method M] [--max N] [--threshold X]\n"
                 "       [--seeds E,E | --pairs E-E,...] [--witnesses N] [--max-work N]\n"
                 "       [--max-paths N] [--expires ISO-8601] [--op-id ID] [--json]\n";
    return 1;
  }
  return with_session(positional[0], true, [&](apeiron::ArenaSession &s) {
    // Seeds and pairs name entities; the scorer works on graph nodes.
    auto node = [&](uint64_t e) -> std::optional<uint32_t> {
      return s.node_of(static_cast<apeiron::EntityId>(e));
    };
    if (!seeds.empty()) {
      const auto list = sys::parse_link_nodes(seeds);
      if (!list) {
        std::cerr << "Error: --seeds lists entity ids, as in 3,9\n";
        return 1;
      }
      opt.score.universe = sys::LinkUniverse::Local;
      for (const auto e : *list) {
        const auto n = node(e);
        if (!n) {
          std::cerr << "Error: entity " << e << " is not in the graph\n";
          return 1;
        }
        opt.score.seeds.push_back(*n);
      }
    }
    if (!pairs.empty()) {
      const auto list = sys::parse_link_pairs(pairs);
      if (!list) {
        std::cerr << "Error: --pairs lists distinct entity pairs, as in 0-3,2-7\n";
        return 1;
      }
      opt.score.universe = sys::LinkUniverse::Rerank;
      for (const auto &[a, b] : *list) {
        const auto na = node(a), nb = node(b);
        if (!na || !nb) {
          std::cerr << "Error: pair " << a << "-" << b << " names an entity not in the graph\n";
          return 1;
        }
        opt.score.pairs.emplace_back(*na, *nb);
      }
    }
    auto rep = sys::propose(s, opt);
    if (!rep) {
      std::cerr << "Error: " << rep.error() << "\n";
      return 1;
    }
    const auto &set = *rep->set;
    const std::string now = sys::utc_now();
    if (json) {
      apeiron::util::JsonWriter w;
      w.begin_object();
      w.key("set"); w.value(set.id);
      w.key("digest"); w.value(set.digest);
      w.key("existed"); w.value(rep->existed);
      w.key("method"); w.value(set.method);
      w.key("universe"); w.value(set.universe);
      w.key("status"); w.value(set.status);
      w.key("projection"); w.value(set.projection);
      w.key("generation"); w.value(set.generation);
      w.key("candidates"); w.value(set.candidates);
      w.key("proposals");
      w.begin_array();
      for (const auto &p : set.proposals) w.raw(sys::proposal_json(rep->store, p, now));
      w.end_array();
      w.key("held_back");
      w.begin_array();
      for (const auto &h : set.held_back) {
        w.begin_object();
        w.key("a"); w.value(ref_text(h.a));
        w.key("b"); w.value(ref_text(h.b));
        w.key("score"); w.value(h.score);
        w.key("because"); w.value(h.because);
        w.key("state"); w.value(h.state);
        w.end_object();
      }
      w.end_array();
      w.end_object();
      std::cout << w.str() << "\n";
      return 0;
    }
    std::cout << "Proposal set " << set.id << (rep->existed ? " (already recorded: same evidence, same request)" : "")
              << "\n  " << set.method << ", universe " << set.universe << ", " << set.status
              << ", " << set.candidates << " candidates, " << set.proposals.size()
              << " proposal(s)";
    if (!set.held_back.empty()) std::cout << ", " << set.held_back.size() << " held back";
    std::cout << "\n  Reads the committed evidence " << set.projection.substr(0, 16)
              << "; changes no relation.\n";
    for (const auto &p : set.proposals) {
      std::cout << "  " << p.id << "  " << ref_text(p.a) << " -- " << ref_text(p.b)
                << "  score=" << p.score << "  paths=" << p.paths << "  roots=" << p.roots.size();
      if (!p.witnesses.empty()) std::cout << "  via " << witness_text(p.witnesses.front());
      if (!p.eligible()) std::cout << "  (no independent root)";
      std::cout << "  [" << sys::proposal_state_name(rep->store.effective_state(p, now)) << "]";
      if (!p.prior.empty()) std::cout << "  follows " << p.prior;
      std::cout << "\n";
    }
    for (const auto &h : set.held_back)
      std::cout << "  held back " << ref_text(h.a) << " -- " << ref_text(h.b)
                << ": already " << h.state << " as " << h.because
                << " with the same independent roots\n";
    return 0;
  });
}

int cmd_proposals(int argc, char *argv[]) {
  std::vector<std::string> positional;
  bool json = false, check = false, apply = false, overlay = false;
  std::string show, set_filter, state_filter;
  uint64_t budget = 64;
  for (int i = 2; i < argc; ++i) {
    const std::string arg = argv[i];
    if (arg == "--config" && i + 1 < argc) {
      ++i;
    } else if (arg == "--json") {
      json = true;
    } else if (arg == "--check") {
      check = true;
    } else if (arg == "--apply") {
      apply = true;
    } else if (arg == "--overlay") {
      overlay = true;
    } else if ((arg == "--show" || arg == "--set" || arg == "--state" || arg == "--budget") &&
               i + 1 < argc) {
      const std::string v = argv[++i];
      if (arg == "--show") show = v;
      else if (arg == "--set") set_filter = v;
      else if (arg == "--state") state_filter = v;
      else {
        const auto n = parse_u64(v);
        if (!n) {
          std::cerr << "Error: --budget must be a nonnegative integer\n";
          return 1;
        }
        budget = *n;
      }
    } else if (!arg.empty() && arg[0] == '-') {
      std::cerr << "Error: unknown option " << arg << "\n";
      return 1;
    } else {
      positional.push_back(arg);
    }
  }
  const int modes = (check ? 1 : 0) + (overlay ? 1 : 0) + (show.empty() ? 0 : 1);
  if (positional.size() != 1 || modes > 1 || (apply && !check) ||
      (!state_filter.empty() && !sys::parse_proposal_state(state_filter))) {
    std::cerr << "Error: usage: aprn proposals <path> [--set ID] [--state S] [--json]\n"
                 "       aprn proposals <path> --show PROPOSAL [--json]\n"
                 "       aprn proposals <path> --check [--apply] [--json]\n"
                 "       aprn proposals <path> --overlay [--budget N] [--json]\n";
    return 1;
  }
  return with_session(positional[0], true, [&](apeiron::ArenaSession &s) {
    const std::string now = sys::utc_now();
    if (check) {
      auto issues = sys::reconcile(s, apply, now);
      if (!issues) {
        std::cerr << "Error: " << issues.error() << "\n";
        return 1;
      }
      if (json) {
        apeiron::util::JsonWriter w;
        w.begin_object();
        w.key("applied"); w.value(apply);
        w.key("issues");
        w.begin_array();
        for (const auto &x : *issues) {
          w.begin_object();
          w.key("proposal"); w.value(x.proposal);
          w.key("reason"); w.value(x.reason);
          w.end_object();
        }
        w.end_array();
        w.end_object();
        std::cout << w.str() << "\n";
        return 0;
      }
      if (issues->empty()) std::cout << "Every accepted proposal still has its roots.\n";
      for (const auto &x : *issues)
        std::cout << x.proposal << ": " << x.reason << (apply ? " — suspended" : "") << "\n";
      if (!issues->empty() && !apply) std::cout << "Run with --apply to suspend them.\n";
      return 0;
    }
    if (overlay) {
      auto disp = sys::accepted_overlay(s, budget, now);
      if (!disp) {
        std::cerr << "Error: " << disp.error() << "\n";
        return 1;
      }
      const auto &g = s.committed_graph() ? *s.committed_graph() : s.graph();
      const auto b = sys::overlay_budget(g, budget);
      if (json) {
        apeiron::util::JsonWriter w;
        w.begin_object();
        w.key("budget"); w.value(b.global);
        w.key("baseline_edges"); w.value(b.edges);
        w.key("absolute"); w.value(budget);
        w.key("candidates");
        w.begin_array();
        for (const auto &d : *disp) {
          w.begin_object();
          w.key("proposal"); w.value(d.candidate.id);
          w.key("admitted"); w.value(d.admitted);
          w.key("reason"); w.value(d.reason);
          w.end_object();
        }
        w.end_array();
        w.end_object();
        std::cout << w.str() << "\n";
        return 0;
      }
      std::cout << "Inferred overlay budget " << b.global << " = min(" << budget << ", floor(0.05 x "
                << b.edges << "), free pairs)\n";
      if (disp->empty()) std::cout << "No accepted proposal is active.\n";
      for (const auto &d : *disp)
        std::cout << "  " << d.candidate.id << "  "
                  << (d.admitted ? std::string("admitted") : "not admitted: " + d.reason) << "\n";
      return 0;
    }
    auto store = sys::load_proposals(s);
    if (!store) {
      std::cerr << "Error: proposal store unusable: " << store.error() << "\n";
      return 1;
    }
    if (!show.empty()) {
      const auto *p = store->find(show);
      if (!p) {
        std::cerr << "Error: no proposal " << show << "\n";
        return 1;
      }
      if (json) {
        std::cout << sys::proposal_json(*store, *p, now) << "\n";
        return 0;
      }
      std::cout << p->id << "  " << ref_text(p->a) << " -- " << ref_text(p->b) << "  score="
                << p->score << "\n  state " << sys::proposal_state_name(store->effective_state(*p, now))
                << ", revision " << p->revision << "\n";
      for (const auto &w : p->witnesses) {
        std::cout << "  witness ";
        for (std::size_t i = 0; i < w.size(); ++i) std::cout << (i ? " - " : "") << ref_text(w[i]);
        std::cout << "\n";
      }
      std::cout << "  independent roots: " << p->roots.size();
      for (const auto &r : p->roots) std::cout << " " << r;
      if (p->unknown_witnesses > 0)
        std::cout << " (" << p->unknown_witnesses << " witness row(s) without provenance)";
      if (!p->eligible()) std::cout << " — not eligible for automatic use";
      std::cout << "\n";
      if (!p->prior.empty()) std::cout << "  follows " << p->prior << "\n";
      for (const auto &d : p->history) {
        std::cout << "  r" << d.revision << " " << sys::proposal_state_name(d.to) << " by "
                  << d.actor << " at " << d.at;
        if (!d.rationale.empty()) std::cout << ": " << d.rationale;
        if (!d.valid_until.empty()) std::cout << " (valid until " << d.valid_until << ")";
        std::cout << "\n";
      }
      return 0;
    }
    const auto wanted = sys::parse_proposal_state(state_filter);
    if (json) {
      apeiron::util::JsonWriter w;
      w.begin_object();
      w.key("sets");
      w.begin_array();
      for (const auto &set : store->sets()) {
        if (!set_filter.empty() && set.id != set_filter) continue;
        w.begin_object();
        w.key("id"); w.value(set.id);
        w.key("method"); w.value(set.method);
        w.key("status"); w.value(set.status);
        w.key("projection"); w.value(set.projection);
        w.key("generation"); w.value(set.generation);
        w.key("at"); w.value(set.at);
        w.key("proposals");
        w.begin_array();
        for (const auto &p : set.proposals) {
          if (wanted && store->effective_state(p, now) != *wanted) continue;
          w.raw(sys::proposal_json(*store, p, now));
        }
        w.end_array();
        w.end_object();
      }
      w.end_array();
      w.end_object();
      std::cout << w.str() << "\n";
      return 0;
    }
    if (store->sets().empty()) std::cout << "No proposal sets.\n";
    const std::string current = sys::projection_digest(s);
    for (const auto &set : store->sets()) {
      if (!set_filter.empty() && set.id != set_filter) continue;
      if (wanted && std::none_of(set.proposals.begin(), set.proposals.end(), [&](const auto &p) {
            return store->effective_state(p, now) == *wanted;
          }))
        continue;
      std::cout << set.id << "  " << set.method << "  " << set.status << "  " << set.at
                << (set.projection == current ? "" : "  (the evidence has changed since)") << "\n";
      for (const auto &p : set.proposals) {
        const auto st = store->effective_state(p, now);
        if (wanted && st != *wanted) continue;
        std::cout << "  " << p.id << "  " << ref_text(p.a) << " -- " << ref_text(p.b)
                  << "  score=" << p.score << "  [" << sys::proposal_state_name(st) << "]\n";
      }
    }
    return 0;
  });
}

int cmd_review(int argc, char *argv[]) {
  std::vector<std::string> positional;
  sys::ProposalStore::Transition t;
  t.actor = "cli";
  std::string to;
  bool json = false;
  for (int i = 2; i < argc; ++i) {
    const std::string arg = argv[i];
    if (arg == "--config" && i + 1 < argc) {
      ++i;
    } else if (arg == "--json") {
      json = true;
    } else if ((arg == "--to" || arg == "--reason" || arg == "--evidence" ||
                arg == "--expect-rev" || arg == "--op-id" || arg == "--valid-until" ||
                arg == "--actor" || arg == "--grant") &&
               i + 1 < argc) {
      const std::string v = argv[++i];
      if (arg == "--to") to = v;
      else if (arg == "--grant") {
        const auto g = sys::parse_grants(v);
        if (!g) {
          std::cerr << "Error: --grant takes navigate, rank and assert, comma-separated\n";
          return 1;
        }
        t.grants |= *g;
      }
      else if (arg == "--reason") t.rationale = v;
      else if (arg == "--evidence") t.evidence.push_back(v);
      else if (arg == "--op-id") t.op_id = v;
      else if (arg == "--valid-until") t.valid_until = v;
      else if (arg == "--actor") t.actor = v;
      else {
        const auto n = parse_u64(v);
        if (!n || *n > UINT32_MAX) {
          std::cerr << "Error: --expect-rev must be a revision number\n";
          return 1;
        }
        t.expected_revision = static_cast<uint32_t>(*n);
      }
    } else if (!arg.empty() && arg[0] == '-') {
      std::cerr << "Error: unknown option " << arg << "\n";
      return 1;
    } else {
      positional.push_back(arg);
    }
  }
  const auto state = sys::parse_proposal_state(to);
  if (positional.size() != 2 || !state || *state == sys::ProposalState::Proposed) {
    std::cerr << "Error: usage: aprn review <path> <proposal> --to "
                 "in_review|accepted|rejected|suspended|revoked|expired\n"
                 "       [--reason TEXT] [--evidence TEXT]... [--expect-rev N] [--op-id ID]\n"
                 "       [--valid-until ISO-8601] [--grant navigate,rank,assert] [--json]\n";
    return 1;
  }
  t.to = *state;
  return with_session(positional[0], true, [&](apeiron::ArenaSession &s) {
    auto d = sys::review(s, positional[1], t);
    if (!d) {
      std::cerr << "Error: " << d.error() << "\n";
      return 1;
    }
    if (json) {
      apeiron::util::JsonWriter w;
      w.begin_object();
      w.key("proposal"); w.value(positional[1]);
      w.key("state"); w.value(sys::proposal_state_name(d->to));
      w.key("revision"); w.value(d->revision);
      if (d->to == sys::ProposalState::Accepted) {
        w.key("grants"); w.value(sys::grant_names(d->grants));
      }
      w.key("at"); w.value(d->at);
      // PRD-04: the object changed and the lifetime of the change.
      w.key("effect");
      w.begin_object();
      w.key("object"); w.value("the review state of proposal " + positional[1] + " in the proposal ledger");
      w.key("lifetime"); w.value("in the ledger beside the arena until the next review; the corpus is unchanged");
      w.end_object();
      w.end_object();
      std::cout << w.str() << "\n";
      return 0;
    }
    std::cout << positional[1] << " is " << sys::proposal_state_name(d->to) << " (revision "
              << d->revision << ")";
    if (d->to == sys::ProposalState::Accepted) {
      std::cout << ", granted " << sys::grant_names(d->grants) << ":";
      if (d->grants & sys::kGrantNavigate) std::cout << " shown as a reviewed association;";
      if (d->grants & sys::kGrantRank) std::cout << " a ranking feature in rerank=approved;";
      if (d->grants & sys::kGrantAssert) std::cout << " displayed as a reviewed assertion;";
      std::cout << " not a relation of the corpus";
    }
    std::cout << "\neffect: changes the review state of proposal " << positional[1]
              << " in the proposal ledger; lasts in the ledger beside the arena until the next review; "
                 "the corpus is unchanged\n";
    return 0;
  });
}

} // namespace evolution

} // anonymous namespace

int main(int argc, char *argv[]) {  if (argc < 2) {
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

  // T17: a config file is read whole and every key in it must be one some
  // command reads. A typo, or a --config path that does not exist, used to
  // fall back to the defaults without a word.
  {
    if (!global_config_path.empty() &&
        !std::filesystem::exists(global_config_path)) {
      std::cerr << "Error: config file not found: " << global_config_path
                << "\n";
      return 1;
    }
    const std::string resolved = find_config_path(global_config_path);
    if (!resolved.empty()) {
      if (const auto problem = apeiron::check_config_file(resolved);
          !problem.empty()) {
        std::cerr << problem << "\n";
        return 1;
      }
    }
    // The file's values passed; the merged configuration adds the APRN_
    // environment overrides, whose values are checked the same way.
    try {
      if (const auto problem = apeiron::check_config_environment(
              load_config(global_config_path).data());
          !problem.empty()) {
        std::cerr << problem << "\n";
        return 1;
      }
    } catch (const std::exception &e) {
      std::cerr << "Error: cannot load the configuration: " << e.what() << "\n";
      return 1;
    }
  }

  // T2-16: plugin autoload (drop-in .so discovery, spec v1r1 §Plug-in
  // Mechanisms). The manager lives for the whole process and dlcloses at
  // exit; autoload runs before command dispatch so every command sees
  // the registered plugins. Both [plugins] keys default to empty (off).
  auto& plugin_manager = apeiron::systems::PluginManager::process();
  try {
    const confy::Config cfg = load_config(global_config_path);
    // The count is not needed: each library that fails to load is
    // warned by the manager itself.
    (void)plugin_manager.autoload_from_config(cfg);
  } catch (const std::exception &e) {
    // Plugins are optional machinery: a malformed config must not take
    // down commands that never read it.
    std::cerr << "Warning: plugin autoload skipped: " << e.what() << "\n";
  }

  if (cmd == "init") {
    if (argc < 3) {
      std::cerr << "Error: missing <path> argument\n";
      return 1;
    }
    return cmd_init(argv[2], global_config_path);
  }
  if (cmd == "cite") {
    return cmd_cite(argc, argv);
  }
  if (cmd == "info") {
    // Positionals past --config: `info --config F A` read "--config" as
    // the path, and extra arguments were ignored.
    const auto positional = curation::collect_positional(argc, argv);
    if (positional.size() != 1) {
      std::cerr << "Error: usage: aprn info <path>\n";
      return 1;
    }
    return cmd_info(positional[0]);
  }
  if (cmd == "resize") {
    const auto positional = curation::collect_positional(argc, argv);
    if (positional.size() != 2) {
      std::cerr << "Error: usage: aprn resize <path> <size-mib>\n";
      return 1;
    }
    return cmd_resize(positional[0], positional[1]);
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
    bool json_out = false;
    bool exact = false;
    for (int i = 2; i < argc; ++i) {
      std::string arg = argv[i];
      if (arg == "--config") {
        ++i; // Handled globally above
      } else if ((arg == "-k" || arg == "--k") && i + 1 < argc) {
        const auto v = checked_whole(arg, argv[++i], 1, kMaxCliK);
        if (!v) return 1;
        k = static_cast<int>(*v);
      } else if (arg == "--json") {
        json_out = true;
      } else if (arg == "--exact") {
        exact = true;
      } else if (!arg.empty() && arg[0] == '-') {
        std::cerr << "Error: unknown option: " << arg << "\n";
      return 1;  // spec T17: unknown options are refused, not ignored
      } else {
        positional.push_back(arg);
      }
    }
    if (positional.size() < 2) {
      std::cerr << "Error: usage: aprn query <arena> <vector.bin> [-k N] [--exact] [--json]\n";
      return 1;
    }
    return cmd_query(positional[0], positional[1], k, global_config_path,
                    json_out, exact);
  }
  if (cmd == "recall") {
    return cmd_recall(argc, argv);
  }
  if (cmd == "graph-quality") {
    return cmd_graph_quality(argc, argv, global_config_path);
  }
  if (cmd == "graph") {
    return cmd_graph(argc, argv, global_config_path);
  }
  if (cmd == "verify") {
    return cmd_verify(argc, argv);
  }
  if (cmd == "migrate") {
    return cmd_migrate(argc, argv);
  }
  if (cmd == "collection") {
    return cmd_collection(argc, argv);
  }
  if (cmd == "compact") {
    return cmd_compact(argc, argv, global_config_path);
  }
  if (cmd == "doctor") {
    return cmd_doctor(argc, argv, global_config_path);
  }
  if (cmd == "tui") {
    return cmd_tui(argc, argv, global_config_path);
  }
  if (cmd == "run") {
    // A versioned script (spec UX-01): dialect 2 only, selected explicitly.
    bool dialect2 = false;
    for (int i = 2; i + 1 < argc; ++i)
      if (std::string(argv[i]) == "--dialect") dialect2 = std::string(argv[i + 1]) == "2";
    if (!dialect2) {
      std::cerr << "Error: aprn run executes versioned scripts: pass --dialect 2\n";
      return 2;
    }
    return cmd_cql2(argc, argv, global_config_path, /*run_cmd=*/true);
  }
  if (cmd == "cql") {
    return cmd_cql(argc, argv, global_config_path);
  }
  if (cmd == "shell") {
    return cmd_shell(argc, argv, global_config_path);
  }
  if (cmd == "mcp") {
    return cmd_mcp(argc, argv, global_config_path);
  }
  if (cmd == "shadow") {
    return cmd_shadow(argc, argv, global_config_path);
  }
  if (cmd == "bundle") {
    return cmd_bundle(argc, argv, global_config_path);
  }
  // T2-10: natural-language ask through the Python agent
  if (cmd == "ask") {
    return cmd_ask(argc, argv);
  }
  if (cmd == "render") {
    return cmd_render(argc, argv);
  }
  // T2-06: schema discovery
  if (cmd == "analyze") {
    return schema_disco::cmd_analyze(argc, argv);
  }
  // T2-11: curation commands
  if (cmd == "link") {
    return curation::cmd_link(argc, argv);
  }
  if (cmd == "unlink") {
    return curation::cmd_unlink(argc, argv);
  }
  if (cmd == "relations") {
    return curation::cmd_relations(argc, argv);
  }
  if (cmd == "propose") {
    return evolution::cmd_propose(argc, argv);
  }
  if (cmd == "proposals") {
    return evolution::cmd_proposals(argc, argv);
  }
  if (cmd == "review") {
    return evolution::cmd_review(argc, argv);
  }
  if (cmd == "delete") {
    return curation::cmd_delete(argc, argv);
  }
  if (cmd == "retract") {
    return curation::cmd_retract(argc, argv);
  }
  if (cmd == "plan") {
    return curation::cmd_plan(argc, argv);
  }
  if (cmd == "exposure") {
    return curation::cmd_exposure(argc, argv);
  }
  if (cmd == "tag") {
    return curation::cmd_tag(argc, argv);
  }
  if (cmd == "note") {
    return curation::cmd_note(argc, argv);
  }
  if (cmd == "edit-meta") {
    return curation::cmd_edit_meta(argc, argv);
  }
  // T2-12: session-graph dump
  if (cmd == "export") {
    return cmd_export(argc, argv, global_config_path);
  }
  // T2-18: programmable data pipeline
  if (cmd == "pipeline") {
    if (argc < 3) {
      std::cerr << "Error: missing <steps.toml> argument\n";
      return 1;
    }
    return cmd_pipeline(argc, argv);
  }

  std::cerr << "Unknown command: " << cmd << "\n";
  print_usage();
  return 1;
}