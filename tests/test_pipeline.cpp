// tests/test_pipeline.cpp
// ============================================================================
// Apeiron — Programmable Pipeline Tests (T2-18)
// ============================================================================
//
// Tests for `aprn pipeline <steps.toml>` and its ingest-flag companions
// (--emodel / --hnsw-params):
//   - the steps-TOML schema through confy (the runner's exact loader):
//     top-level keys, the [[step]] array, per-step fields, the nested
//     hnsw table, defaults for absent keys
//   - end-to-end chain over a FRESH arena via build/bin/aprn
//     (ingest → index → edges → info → analyze → export), the emodel
//     provenance record, and the exported JSON shape
//   - re-ingest into a populated arena: the second ingest routes
//     through a writable session and merges (vectors repacked, texts and
//     graph rebuilt around the earlier runs; §18 — inspect_ingest_target
//     in src/main.cpp gates the merge on contiguous live entity ids)
//   - --emodel / --hnsw-params on plain `aprn ingest` (aliases apply;
//     unknown keys are rejected before the arena is created)
//
// The chain tests shell out to the aprn binary (the popen pattern from
// test_structured_ingest.cpp): cmd_pipeline is CLI-only code and stays
// unlinked from this test binary by design.
// ============================================================================

#include "test_helpers.hpp"

#include <confy/Config.hpp>
#include <gtest/gtest.h>

#include <sys/wait.h>
#include <unistd.h>

#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>
#include <string_view>

using apeiron::test::TempFile;

namespace {

/// RAII temporary directory that auto-deletes on destruction.
class TempDir {
public:
    TempDir() {
        const auto base = std::filesystem::temp_directory_path();
        path_ = base / ("apeiron_test_dir_" + std::to_string(getpid()) + "_" +
                        std::to_string(counter_++));
        std::filesystem::create_directories(path_);
    }
    ~TempDir() {
        std::error_code ec;
        std::filesystem::remove_all(path_, ec);
    }
    TempDir(const TempDir&) = delete;
    TempDir& operator=(const TempDir&) = delete;

    [[nodiscard]] const std::filesystem::path& path() const { return path_; }

private:
    std::filesystem::path path_;
    static inline int counter_ = 0;
};

/// Eight short JSONL documents — one chunk each at chunk_size 64.
constexpr const char* kDocsJsonl =
    R"({"text": "pipeline chain document zero of eight total"}
{"text": "pipeline chain document one of eight total"}
{"text": "pipeline chain document two of eight total"}
{"text": "pipeline chain document three of eight total"}
{"text": "pipeline chain document four of eight total"}
{"text": "pipeline chain document five of eight total"}
{"text": "pipeline chain document six of eight total"}
{"text": "pipeline chain document seven of eight total"}
)";

/// The chain steps file: six steps over one fresh arena. {ARENA}, {DOCS}
/// and {EXPORT} are substituted with absolute temp paths at runtime (the
/// TOML is a raw string literal, so paths go in through substitution).
constexpr const char* kStepsToml = R"(arena = "{ARENA}"
create = true
graph_k = 6

[[step]]
action = "ingest"
input = "{DOCS}"
provider = "stub"
dim = 8
chunk_size = 64
emodel = "bge-small"
hnsw = { M = 8, ef_construction = 64, ef_search = 24, max_layers = 4, seed = 7 }

[[step]]
action = "index"
ef_search = 32

[[step]]
action = "edges"
k = 5

[[step]]
action = "info"

[[step]]
action = "analyze"
queries = ["STATS", "NEAREST 0 k=3"]

[[step]]
action = "export"
path = "{EXPORT}"
format = "json"
)";

std::string replace_all(std::string s, const std::string& token,
                       const std::string& value) {
    std::size_t pos = 0;
    while ((pos = s.find(token, pos)) != std::string::npos) {
        s.replace(pos, token.size(), value);
        pos += value.size();
    }
    return s;
}

void write_file(const std::filesystem::path& p, std::string_view content) {
    std::ofstream out(p, std::ios::binary);
    out << content;
}

std::string read_file(const std::filesystem::path& p) {
    std::ifstream in(p, std::ios::binary);
    return {std::istreambuf_iterator<char>(in),
            std::istreambuf_iterator<char>()};
}

/// Locate the aprn binary next to the test binary (build/bin/aprn).
std::filesystem::path aprn_binary() {
    std::error_code ec;
    const auto self = std::filesystem::read_symlink("/proc/self/exe", ec);
    if (ec) return {};
    const auto bin = self.parent_path() / "bin" / "aprn";
    if (std::filesystem::exists(bin)) return bin;
    return {};
}

struct CliResult {
    int exit_code = -1;
    std::string output;
};

/// Run `aprn <args>` through the shell, capturing merged output + exit code.
/// `args` may contain shell redirections (e.g. "< file" for stdin).
CliResult run_cli(const std::string& args) {
    CliResult res;
    const auto bin = aprn_binary();
    if (bin.empty()) return res;
    const std::string cmd = "\"" + bin.string() + "\" " + args + " 2>&1";
    FILE* pipe = popen(cmd.c_str(), "r");
    if (pipe == nullptr) return res;
    char buf[4096];
    std::size_t n = 0;
    while ((n = std::fread(buf, 1, sizeof(buf), pipe)) > 0) {
        res.output.append(buf, n);
    }
    const int status = pclose(pipe);
    res.exit_code = WIFEXITED(status) ? WEXITSTATUS(status) : -1;
    return res;
}

/// kStepsToml with the temp paths substituted, written as steps.toml under
/// `dir`; returns the steps file's path.
std::filesystem::path write_steps(const std::filesystem::path& dir,
                                 const std::string& arena,
                                 const std::string& docs,
                                 const std::string& export_path) {
    const auto p = dir / "steps.toml";
    write_file(p, replace_all(replace_all(replace_all(kStepsToml, "{ARENA}",
                                                   arena),
                                   "{DOCS}", docs),
                        "{EXPORT}", export_path));
    return p;
}

} // namespace

// ============================================================================
// Steps-TOML schema (the runner's exact confy loader)
// ============================================================================

TEST(PipelineTomlSchema, ParsesChainFieldsAndNestedHnsw) {
    TempFile toml(".toml");
    write_file(toml.path(),
              replace_all(replace_all(replace_all(kStepsToml, "{ARENA}",
                                                "schema.aprn"),
                         "{DOCS}", "docs.jsonl"),
                         "{EXPORT}", "out.json"));

    confy::LoadOptions opts;
    opts.file_path = toml.string();
    opts.prefix = std::nullopt;      // no environment loading
    opts.load_dotenv_file = false;
    confy::Config spec = confy::Config::load(opts);

    EXPECT_EQ(spec.get<std::string>("arena", ""), "schema.aprn");
    EXPECT_TRUE(spec.get<bool>("create", false));
    EXPECT_EQ(spec.get<int>("graph_k", 0), 6);

    auto steps = spec.get_optional("step");
    ASSERT_TRUE(steps.has_value());
    ASSERT_TRUE(steps->is_array());
    ASSERT_EQ(steps->size(), 6u);

    const auto& ingest = (*steps)[0];
    ASSERT_TRUE(ingest.is_object());
    EXPECT_EQ(ingest.at("action").get<std::string>(), "ingest");
    EXPECT_EQ(ingest.at("input").get<std::string>(), "docs.jsonl");
    EXPECT_EQ(ingest.at("provider").get<std::string>(), "stub");
    EXPECT_EQ(ingest.at("dim").get<int>(), 8);
    EXPECT_EQ(ingest.at("chunk_size").get<int>(), 64);
    EXPECT_EQ(ingest.at("emodel").get<std::string>(), "bge-small");
    ASSERT_TRUE(ingest.at("hnsw").is_object());
    EXPECT_EQ(ingest.at("hnsw").at("M").get<int>(), 8);
    EXPECT_EQ(ingest.at("hnsw").at("ef_construction").get<int>(), 64);
    EXPECT_EQ(ingest.at("hnsw").at("ef_search").get<int>(), 24);
    EXPECT_EQ(ingest.at("hnsw").at("max_layers").get<int>(), 4);
    EXPECT_EQ(ingest.at("hnsw").at("seed").get<int64_t>(), 7);

    EXPECT_EQ((*steps)[1].at("action").get<std::string>(), "index");
    EXPECT_EQ((*steps)[1].at("ef_search").get<int>(), 32);
    EXPECT_EQ((*steps)[2].at("action").get<std::string>(), "edges");
    EXPECT_EQ((*steps)[2].at("k").get<int>(), 5);
    EXPECT_EQ((*steps)[3].at("action").get<std::string>(), "info");
    EXPECT_EQ((*steps)[4].at("action").get<std::string>(), "analyze");
    ASSERT_TRUE((*steps)[4].at("queries").is_array());
    ASSERT_EQ((*steps)[4].at("queries").size(), 2u);
    EXPECT_EQ((*steps)[5].at("action").get<std::string>(), "export");
    EXPECT_EQ((*steps)[5].at("path").get<std::string>(), "out.json");
    EXPECT_EQ((*steps)[5].at("format").get<std::string>(), "json");
}

TEST(PipelineTomlSchema, AbsentKeysFallBackToRunnerDefaults) {
    TempFile toml(".toml");
    write_file(toml.path(), "arena = \"solo.aprn\"\n");

    confy::LoadOptions opts;
    opts.file_path = toml.string();
    opts.prefix = std::nullopt;
    opts.load_dotenv_file = false;
    confy::Config spec = confy::Config::load(opts);

    // The runner's defaults: create=true, graph_k=10, and no [[step]]
    // array (get_optional is nullopt → "no [[step]] entries").
    EXPECT_EQ(spec.get<std::string>("arena", "output.aprn"), "solo.aprn");
    EXPECT_TRUE(spec.get<bool>("create", true));
    EXPECT_EQ(spec.get<int>("graph_k", 10), 10);
    EXPECT_FALSE(spec.get_optional("step").has_value());
}

// ============================================================================
// End-to-end `aprn pipeline` (fresh-arena chain, then the populated-arena
// re-ingest through the §18 merge)
// ============================================================================

TEST(CliPipeline, ChainIngestIndexEdgesInfoAnalyzeExport) {
    if (aprn_binary().empty()) {
        GTEST_SKIP() << "aprn binary not found next to the test binary";
    }
    TempDir dir;
    TempFile docs(".jsonl");
    write_file(docs.path(), kDocsJsonl);
    TempFile arena(".aprn");
    TempFile exported(".json");
    const auto steps = write_steps(dir.path(), arena.string(), docs.string(),
                                  exported.string());

    auto r = run_cli("pipeline \"" + steps.string() + "\"");
    ASSERT_EQ(r.exit_code, 0) << r.output;

    // Every step ran, in order, with a progress line each.
    for (int i = 1; i <= 6; ++i) {
        EXPECT_NE(r.output.find("[pipeline] step " + std::to_string(i) + "/6"),
                  std::string::npos)
            << r.output;
    }
    // The ingest summary and the emodel provenance record.
    EXPECT_NE(r.output.find("Entities stored: 8"), std::string::npos);
    EXPECT_NE(r.output.find("Embed model recorded to:"), std::string::npos);
    // The analyze step produced CQL output.
    EXPECT_NE(r.output.find("Graph Statistics"), std::string::npos);

    // Exported JSON: the session-graph shape (nodes + edges columns).
    const std::string payload = read_file(exported.path());
    EXPECT_NE(payload.find("\"nodes\""), std::string::npos);
    EXPECT_NE(payload.find("\"edges\""), std::string::npos);
    EXPECT_NE(payload.find("\"columns\""), std::string::npos);

    // Provenance log beside the arena: the emodel JSONL record.
    const std::string log = read_file(arena.string() + ".log");
    EXPECT_NE(log.find("\"op\":\"emodel\""), std::string::npos);
    EXPECT_NE(log.find("\"model\":\"bge-small\""), std::string::npos);
    EXPECT_NE(log.find("\"dim\":8"), std::string::npos);
}

TEST(CliPipeline, ReingestIntoPopulatedArenaMerges) {
    if (aprn_binary().empty()) {
        GTEST_SKIP() << "aprn binary not found next to the test binary";
    }
    TempDir dir;
    TempFile docs(".jsonl");
    write_file(docs.path(), kDocsJsonl);
    TempFile arena(".aprn");
    TempFile exported(".json");
    const auto steps = write_steps(dir.path(), arena.string(), docs.string(),
                                  exported.string());

    // First run over the fresh arena: the whole chain succeeds.
    auto first = run_cli("pipeline \"" + steps.string() + "\"");
    ASSERT_EQ(first.exit_code, 0) << first.output;
    ASSERT_NE(first.output.find("Entities stored: 8"), std::string::npos)
        << first.output;

    // Second run over the SAME arena: the ingest step now merges (§18) —
    // run-scoped counts stay per-run while the arena totals double, and
    // every step of the chain still succeeds.
    auto second = run_cli("pipeline \"" + steps.string() + "\"");
    ASSERT_EQ(second.exit_code, 0) << second.output;
    EXPECT_NE(second.output.find("Entities stored: 8"), std::string::npos)
        << second.output;
    EXPECT_NE(second.output.find("Entities total:  16"), std::string::npos)
        << second.output;
    EXPECT_NE(second.output.find("Merged: vectors repacked"),
              std::string::npos)
        << second.output;

    // Exported JSON: the session-graph nodes now carry both runs — each
    // of the eight document texts appears exactly twice.
    const std::string payload = read_file(exported.path());
    std::size_t node_rows = 0;
    for (std::size_t pos = payload.find("\"pipeline chain document");
         pos != std::string::npos;
         pos = payload.find("\"pipeline chain document", pos + 1)) {
        ++node_rows;
    }
    EXPECT_EQ(node_rows, 16u) << payload;
}

// ============================================================================
// Ingest flags (--emodel / --hnsw-params)
// ============================================================================

TEST(CliIngestFlags, EmodelAndHnswParamsAliasesApply) {
    if (aprn_binary().empty()) {
        GTEST_SKIP() << "aprn binary not found next to the test binary";
    }
    TempFile docs(".jsonl");
    write_file(docs.path(), kDocsJsonl);
    TempFile arena(".aprn");
    auto r = run_cli("ingest \"" + docs.string() + "\" -o \"" +
                    arena.string() + "\" --emodel bge-small" +
                    " --hnsw-params \"M=16,ef=200\"");
    ASSERT_EQ(r.exit_code, 0) << r.output;
    EXPECT_NE(r.output.find("Embed model:  bge-small"), std::string::npos);
    // ef is the ef_construction alias.
    EXPECT_NE(r.output.find("HNSW (set):  M=16 ef_construction=200"),
              std::string::npos);
    const std::string log = read_file(arena.string() + ".log");
    EXPECT_NE(log.find("\"op\":\"emodel\""), std::string::npos);
}

TEST(CliIngestFlags, HnswParamsUnknownKeyRejectedBeforeWrites) {
    if (aprn_binary().empty()) {
        GTEST_SKIP() << "aprn binary not found next to the test binary";
    }
    TempFile docs(".jsonl");
    write_file(docs.path(), kDocsJsonl);
    TempFile arena(".aprn");
    auto r = run_cli("ingest \"" + docs.string() + "\" -o \"" +
                    arena.string() + "\" --hnsw-params=\"bogus=1\"");
    ASSERT_EQ(r.exit_code, 1) << r.output;
    EXPECT_NE(r.output.find("unknown key 'bogus'"), std::string::npos);
    // Validation happens before the arena is created.
    EXPECT_FALSE(std::filesystem::exists(arena.path()));
}
