// tests/test_session_resolver.cpp
// ============================================================================
// Apeiron — the C session handle and introspection (spec v1.1 API-03, T21)
// ============================================================================
//
// aprn_session_* opens the same ArenaSession the CLI and nanobind use, so:
//   - its introspection equals the C++ session's except for "backend";
//   - results carry the session generation; inspection masks refuse
//     effects before they run; unknown bits and NULL arguments fail with
//     aprn_last_error set and nothing allocated; NULL closes are no-ops;
//   - context_capabilities() names exactly what a context provides.
// ============================================================================

#include "apeiron/ArenaSession.hpp"
#include "apeiron/bindings/apeiron_c.h"
#include "apeiron/core/EdgeStore.hpp"
#include "apeiron/core/HyperArena.hpp"
#include "apeiron/query/Executor.hpp"
#include "apeiron/systems/Ingest.hpp"

#include "test_helpers.hpp"

#include <gtest/gtest.h>

#include <fstream>
#include <memory>
#include <string>

using namespace apeiron;
using apeiron::test::TempFile;

namespace {

constexpr uint32_t kDim = 8;

std::string take(char* s)
{
    std::string out = s ? s : "";
    aprn_free_string(s);
    return out;
}

/// The introspection object minus its "backend" member.
std::string without_backend(const std::string& json)
{
    const auto start = json.find("\"backend\":");
    const auto end = json.find(',', start);
    return json.substr(0, start) + json.substr(end + 1);
}

class SessionResolverTest : public ::testing::Test {
protected:
    void SetUp() override
    {
        core::ArenaOptions opts;
        opts.path = arena_file_.path();
        opts.size_mb = 8;
        opts.entity_capacity = 1024;
        core::HyperArena arena(opts);
        TempFile doc(".txt");
        {
            std::ofstream out(doc.path());
            for (int i = 0; i < 30; ++i) out << "Resolver sentence " << i << " on topic " << (i % 4) << ". ";
        }
        systems::IngestConfig cfg;
        cfg.chunk.chunk_size = 96;
        cfg.chunk.chunk_overlap = 16;
        cfg.chunk.min_chunk_len = 16;
        cfg.build_graph = true;
        cfg.graph_k = 3;
        cfg.hnsw.dim = kDim;
        cfg.hnsw.seed = 7;
        systems::IngestPipeline pipeline(
            arena, std::make_unique<systems::StubEmbeddingProvider>(kDim, 7), cfg);
        ASSERT_TRUE(pipeline.ingest_file(doc.path()).has_value());
        ASSERT_TRUE(core::EdgeStore::save_graph(arena, pipeline.graph()).ok);
        arena.flush();
    }

    TempFile arena_file_;
};

} // namespace

TEST_F(SessionResolverTest, CSessionMatchesTheCppSession)
{
    aprn_session_t* c = aprn_session_open(arena_file_.string().c_str(), 1, 0);
    ASSERT_NE(c, nullptr) << aprn_last_error();
    ArenaSession::Options opts;
    opts.read_only = true;
    auto cpp = ArenaSession::open(arena_file_.string(), opts);
    ASSERT_TRUE(cpp.has_value());

    const std::string c_info = take(aprn_session_introspect(c));
    EXPECT_NE(c_info.find("\"backend\":\"c\""), std::string::npos) << c_info;
    EXPECT_NE(c_info.find("\"graph_source\":\"loaded\""), std::string::npos) << c_info;
    EXPECT_EQ(without_backend(c_info), without_backend(cpp->introspect_json("test")));

    const std::string c_stats = take(aprn_session_cql(c, "STATS", APRN_EFFECTS_NONE, 1));
    query::Executor ex(cpp->executor_context());
    EXPECT_EQ(c_stats, ex.run("STATS").format_json());
    EXPECT_NE(c_stats.find("\"generation\":1,"), std::string::npos) << c_stats;
    EXPECT_EQ(take(aprn_session_cql(c, "SELECT * FROM edges", APRN_EFFECTS_NONE, 1)),
              ex.run("SELECT * FROM edges").format_json());

    // Inspection only: refused before it runs, generation unchanged.
    const std::string refused = take(aprn_session_cql(c, "PREDICT", APRN_EFFECTS_NONE, 0));
    EXPECT_EQ(refused.rfind("Error: ", 0), 0u) << refused;
    EXPECT_EQ(take(aprn_session_introspect(c)), c_info);
    aprn_session_close(c);
}

TEST_F(SessionResolverTest, BadArgumentsFailWithoutAllocating)
{
    EXPECT_EQ(aprn_session_open(nullptr, 1, 0), nullptr);
    EXPECT_STREQ(aprn_last_error(), "NULL path");
    EXPECT_EQ(aprn_session_open("/nonexistent/arena.aprn", 1, 0), nullptr);
    EXPECT_NE(std::string(aprn_last_error()).find("cannot open a session"), std::string::npos);

    aprn_session_close(nullptr);  // accepted
    EXPECT_EQ(aprn_session_cql(nullptr, "STATS", APRN_EFFECTS_ALL, 0), nullptr);
    EXPECT_STREQ(aprn_last_error(), "NULL session");
    EXPECT_EQ(aprn_session_introspect(nullptr), nullptr);

    aprn_session_t* c = aprn_session_open(arena_file_.string().c_str(), 1, 0);
    ASSERT_NE(c, nullptr);
    EXPECT_EQ(aprn_session_cql(c, nullptr, APRN_EFFECTS_ALL, 0), nullptr);
    EXPECT_STREQ(aprn_last_error(), "NULL query");
    EXPECT_EQ(aprn_session_cql(c, "STATS", 0x10u, 0), nullptr);
    EXPECT_STREQ(aprn_last_error(), "unknown effect bits in permitted_effects");
    aprn_session_close(c);
}

TEST(ContextCapabilities, NameExactlyWhatIsWired)
{
    core::Graph g(3);
    query::ExecutorContext ctx;
    EXPECT_TRUE(query::context_capabilities(ctx).empty());
    ctx.graph = &g;
    EXPECT_EQ(query::context_capabilities(ctx), std::vector<std::string>{"graph"});
    ctx.get_text = [](uint32_t) { return std::string(); };
    ctx.generation = [] { return uint64_t{1}; };
    EXPECT_EQ(query::context_capabilities(ctx),
              (std::vector<std::string>{"graph", "text", "generation"}));
}
