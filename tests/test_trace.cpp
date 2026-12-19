// Trace tree and log rotation (spec v1.1, Operational signals).

#include "apeiron/core/Trace.hpp"
#include "apeiron/core/Metrics.hpp"
#include "apeiron/core/HyperArena.hpp"
#include "apeiron/query/Executor.hpp"
#include "apeiron/query/Status.hpp"
#include "apeiron/systems/Ingest.hpp"
#include "apeiron/systems/LinkScores.hpp"

#include "test_helpers.hpp"

#include <gtest/gtest.h>

#include <fstream>
#include <regex>
#include <sstream>

using namespace apeiron;
using namespace apeiron::core;

namespace {
struct Captured {
    Captured() {
        trace_reset();
        trace_capture(true);
    }
    ~Captured() {
        trace_capture(false);
        trace_reset();
    }
};
std::string field(const std::string& line, const std::string& key) {
    const std::regex re("\"" + key + "\":(\"[^\"]*\"|[^,}]*)");
    std::smatch m;
    return std::regex_search(line, m, re) ? m[1].str() : std::string();
}
std::string slurp(const std::filesystem::path& p) {
    std::ifstream in(p);
    std::stringstream ss;
    ss << in.rdbuf();
    return ss.str();
}
}  // namespace

TEST(Trace, SpansNestPerThreadAndCarryOnlyCountsAndIdentifiers) {
    {
        // No sink and no capture: nothing is kept.
        TraceSpan off(TraceStage::Statement);
        EXPECT_EQ(off.id(), 0u);
    }
    Captured cap;
    ASSERT_TRUE(set_trace_profile("stub-128"));
    EXPECT_FALSE(set_trace_profile("/home/me/model.bin"));
    uint64_t root_id = 0, child_id = 0;
    {
        TraceSpan root(TraceStage::Statement);
        root_id = root.id();
        {
            TraceSpan child(TraceStage::IndexSearch);
            child_id = child.id();
            child.count("candidates", 12);
            child.count("candidates", 13);  // set, not added
            child.count("the query text", 1);  // not an identifier: ignored
            child.status("ok");
        }
        root.status("partial");
        root.status("row 12 of /tmp/x");  // ignored
        root.end();
        root.end();  // idempotent
    }
    const auto lines = trace_captured();
    ASSERT_EQ(lines.size(), 2u);  // child ends first
    EXPECT_EQ(field(lines[0], "stage"), "\"index_search\"");
    EXPECT_EQ(field(lines[0], "span"), std::to_string(child_id));
    EXPECT_EQ(field(lines[0], "parent"), std::to_string(root_id));
    EXPECT_NE(lines[0].find("\"counters\":{\"candidates\":13}"), std::string::npos) << lines[0];
    EXPECT_EQ(field(lines[0], "profile"), "\"stub-128\"");
    EXPECT_EQ(field(lines[0], "run"), "\"" + metric_run_id() + "\"");
    EXPECT_EQ(field(lines[1], "stage"), "\"statement\"");
    EXPECT_EQ(field(lines[1], "parent"), "null");
    EXPECT_EQ(field(lines[1], "status"), "\"partial\"");
    for (const auto& l : lines) {
        EXPECT_EQ(l.find("query text"), std::string::npos);
        EXPECT_EQ(l.find("/tmp"), std::string::npos);
    }
    // A parent ending first closes a child left open above it; a new span
    // after that is a root again.
    trace_reset();
    trace_capture(true);
    auto outer = std::make_unique<TraceSpan>(TraceStage::Ingest);
    TraceSpan inner(TraceStage::Embedding);
    outer->end();
    TraceSpan next(TraceStage::Scoring);
    next.end();
    EXPECT_EQ(field(trace_captured().back(), "parent"), "null");
}

TEST(Trace, LogsRotateUnderSizeAndRetention) {
    apeiron::test::TempFile log(".jsonl");
    const LogRotation rot{100, 2};
    const std::string line(40, 'x');
    for (int i = 0; i < 9; ++i) ASSERT_TRUE(append_rotated(log.path(), line + "\n", rot));
    const auto p1 = std::filesystem::path(log.string() + ".1"), p2 = std::filesystem::path(log.string() + ".2"),
               p3 = std::filesystem::path(log.string() + ".3");
    EXPECT_TRUE(std::filesystem::exists(p1));
    EXPECT_TRUE(std::filesystem::exists(p2));
    EXPECT_FALSE(std::filesystem::exists(p3));
    for (const auto& p : {log.path(), p1, p2}) EXPECT_LE(std::filesystem::file_size(p), 100u) << p;
    // 9 lines of 41 bytes, two per file: the live file holds the ninth.
    EXPECT_EQ(std::filesystem::file_size(log.path()), 41u);
    EXPECT_EQ(std::filesystem::file_size(p1), 82u);
    // A write that lands exactly on max_bytes stays in the live file.
    apeiron::test::TempFile exact(".jsonl");
    const std::string half(49, 'y');
    for (int i = 0; i < 2; ++i) ASSERT_TRUE(append_rotated(exact.path(), half + "\n", rot));
    EXPECT_EQ(std::filesystem::file_size(exact.path()), 100u);
    EXPECT_FALSE(std::filesystem::exists(exact.string() + ".1"));
    // max_bytes 0 never rotates; retain 0 drops the old content.
    std::filesystem::remove(p1);
    std::filesystem::remove(p2);
    for (int i = 0; i < 5; ++i) ASSERT_TRUE(append_rotated(log.path(), line + "\n", LogRotation{0, 2}));
    EXPECT_FALSE(std::filesystem::exists(p1));
    ASSERT_TRUE(append_rotated(log.path(), line + "\n", LogRotation{100, 0}));
    EXPECT_FALSE(std::filesystem::exists(p1));
    EXPECT_EQ(std::filesystem::file_size(log.path()), 41u);
}

TEST(Trace, IngestScoringAndStatementsFormATree) {
    Captured cap;
    apeiron::test::TempFile arena_file;
    core::ArenaOptions opts;
    opts.path = arena_file.path();
    opts.size_mb = 8;
    opts.entity_capacity = 256;
    core::HyperArena arena(opts);
    systems::IngestConfig cfg;
    cfg.build_graph = true;
    cfg.graph_k = 3;
    cfg.hnsw.dim = 8;
    cfg.chunk.min_chunk_len = 4;
    systems::IngestPipeline pipeline(arena, std::make_unique<systems::StubEmbeddingProvider>(8, 1), cfg);
    std::vector<std::string> docs;
    for (int i = 0; i < 6; ++i) docs.push_back("Passage number " + std::to_string(i) + " about the marsh and tide.");
    ASSERT_TRUE(pipeline.ingest_documents(docs).has_value());
    auto lines = trace_captured();
    std::map<std::string, std::string> by_stage;  // stage -> line
    for (const auto& l : lines) by_stage[field(l, "stage")] = l;
    ASSERT_TRUE(by_stage.count("\"ingest\""));
    const std::string root = field(by_stage["\"ingest\""], "span");
    EXPECT_EQ(field(by_stage["\"ingest\""], "status"), "\"ok\"");
    EXPECT_NE(by_stage["\"ingest\""].find("\"documents\":6"), std::string::npos);
    for (const char* stage : {"\"extraction\"", "\"embedding\"", "\"graph_build\""}) {
        ASSERT_TRUE(by_stage.count(stage)) << stage;
        EXPECT_EQ(field(by_stage[stage], "parent"), root) << stage;
    }
    EXPECT_NE(by_stage["\"extraction\""].find("\"chunks\":6"), std::string::npos) << by_stage["\"extraction\""];
    for (const auto& l : lines) EXPECT_EQ(l.find("marsh"), std::string::npos) << l;

    // A run that fails is a root with status error.
    trace_reset();
    trace_capture(true);
    systems::IngestPipeline no_encoder(arena, nullptr, cfg);
    ASSERT_FALSE(no_encoder.ingest_documents(docs).has_value());
    ASSERT_EQ(trace_captured().size(), 1u);
    EXPECT_EQ(field(trace_captured()[0], "stage"), "\"ingest\"");
    EXPECT_EQ(field(trace_captured()[0], "status"), "\"error\"");

    // Scoring builds its projection inside its own span.
    trace_reset();
    trace_capture(true);
    (void)systems::score_links(pipeline.graph(), systems::LinkScoreConfig{});
    lines = trace_captured();
    ASSERT_EQ(lines.size(), 2u);
    EXPECT_EQ(field(lines[0], "stage"), "\"graph_build\"");
    EXPECT_EQ(field(lines[1], "stage"), "\"scoring\"");
    EXPECT_EQ(field(lines[0], "parent"), field(lines[1], "span"));

    // A statement span carries its status.
    trace_reset();
    trace_capture(true);
    core::Graph g(3);
    g.add_edge(0, 1);
    query::ExecutorContext ctx;
    ctx.graph = &g;
    query::Executor exec(ctx);
    const auto r = exec.run("SUBGRAPH 99");
    ASSERT_NE(r.status, query::Status::Ok);
    lines = trace_captured();
    ASSERT_EQ(lines.size(), 1u);
    EXPECT_EQ(field(lines[0], "stage"), "\"statement\"");
    EXPECT_EQ(field(lines[0], "status"), "\"" + std::string(query::status_name(r.status)) + "\"");
}

TEST(Trace, TheCliWritesSpansWithoutTextOrPaths) {
    if (apeiron::test::aprn_binary_path().empty()) GTEST_SKIP() << "needs the aprn CLI";
    apeiron::test::TempFile text(".txt");
    { std::ofstream(text.path()) << "Gulls over the estuary.\n\nA ferry at the estuary pier.\n\nFog on the pier.\n"; }
    apeiron::test::TempFile arena(".aprn");
    apeiron::test::TempFile trace(".jsonl");
    const std::string env = "APRN_OBSERVABILITY_TRACE_PATH=\"" + trace.string() + "\"";
    ASSERT_EQ(apeiron::test::run_aprn("ingest \"" + text.string() + "\" -o \"" + arena.string() + "\"", env).first, 0);
    ASSERT_EQ(apeiron::test::run_aprn("cql --dialect 2 -f \"" + arena.string() + "\" 'SEARCH \"estuary\" k=2 mode=lexical'",
                                      env)
                  .first,
              0);
    const std::string all = slurp(trace.path());
    for (const char* stage : {"\"ingest\"", "\"extraction\"", "\"embedding\"", "\"graph_build\"", "\"validation\"",
                              "\"statement\"", "\"index_search\"", "\"formatting\""})
        EXPECT_NE(all.find("\"stage\":" + std::string(stage)), std::string::npos) << stage;
    for (const std::string& leak : {std::string("estuary"), std::string("Gulls"), arena.string(), text.string()})
        EXPECT_EQ(all.find(leak), std::string::npos) << leak;
}
