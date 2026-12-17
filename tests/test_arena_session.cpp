// ============================================================================
// Apeiron — ArenaSession Tests
// ============================================================================
//
// Tests for the shared arena → HNSW → graph → executor-context loader:
//   - open() failure paths (missing file, empty arena)
//   - accessors (graph, communities, embed_dim, vector_base_offset)
//   - get_vector / get_text round-trips against an ingested arena
//   - entity ↔ graph-node translation
//   - ExecutorContext wiring, incl. the nn_search (HNSW) callback and the
//     entity → node translation hook used by SEARCH
//   - Options (graph_k, snippet/homology caps, read_only) and the
//     single-arg overload
//   - SEARCH rows carry graph node ids (not raw entity ids) on arenas with
//     recycled, non-contiguous entity ids
//   - move semantics: executor-context pointers must survive the move
//     that `open()` returning by value performs
//
// v0.9.0 — New file (MAIN-CLI work package, T1B-02).
// ============================================================================

#include "apeiron/Apeiron.hpp"

#include "test_helpers.hpp"

#include <gtest/gtest.h>

#include <sys/wait.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <iterator>
#include <span>
#include <string_view>
#include <fstream>
#include <string>
#include <vector>

using namespace apeiron;
using apeiron::test::TempFile;

// ---------------------------------------------------------------------------
// Fixture
// ---------------------------------------------------------------------------

class ArenaSessionTest : public ::testing::Test {
protected:
    static constexpr uint32_t kDim = 16;
    static constexpr uint64_t kSeed = 12345;

    void SetUp() override {
        core::ArenaOptions opts;
        opts.path = arena_file_.path();
        opts.size_mb = 8;
        opts.entity_capacity = 1024;
        arena_ = std::make_unique<core::HyperArena>(opts);
    }

    /// Ingest a multi-chunk document with the stub embedder.
    /// Keeps the writer arena open (a second read mapping is fine).
    void ingest_document(const std::string& text) {
        TempFile doc(".txt");
        {
            std::ofstream out(doc.path());
            out << text;
        }

        auto embedder = std::make_unique<systems::StubEmbeddingProvider>(kDim, kSeed);
        systems::IngestConfig cfg;
        cfg.chunk.chunk_size = 128;
        cfg.chunk.chunk_overlap = 16;
        cfg.chunk.min_chunk_len = 16;
        cfg.graph_k = 5;

        systems::IngestPipeline pipeline(*arena_, std::move(embedder), cfg);
        auto result = pipeline.ingest_file(doc.path());
        ASSERT_TRUE(result.has_value()) << result.error();
        last_ingest_ = *result;
        arena_->flush();
    }

    /// Multi-chunk document text.
    static std::string sample_document() {
        std::string text;
        for (int i = 0; i < 20; ++i) {
            text += "This is sentence number " + std::to_string(i) +
                    " in our test document. ";
        }
        return text;
    }

    TempFile arena_file_;
    std::unique_ptr<core::HyperArena> arena_;
    systems::IngestResult last_ingest_{};
};

// ---------------------------------------------------------------------------
// open() failure paths
// ---------------------------------------------------------------------------

TEST_F(ArenaSessionTest, OpenMissingFile) {
    auto session = ArenaSession::open("/nonexistent/path/arena.aprn");
    EXPECT_FALSE(session.has_value());
}

TEST_F(ArenaSessionTest, FreshArenaHasNoEntities) {
    auto session = ArenaSession::open(arena_file_.string());
    EXPECT_FALSE(session.has_value());
    std::string why;
    EXPECT_FALSE(ArenaSession::open(arena_file_.string(), {}, why).has_value());
    EXPECT_EQ(why, "arena has no entities");
    EXPECT_FALSE(ArenaSession::open("/nonexistent/arena.aprn", {}, why).has_value());
    EXPECT_NE(why.find("arena not found"), std::string::npos) << why;
}

// ---------------------------------------------------------------------------
// The query encoder must match the stored vectors (spec ING-04, RET-01)
// ---------------------------------------------------------------------------

TEST_F(ArenaSessionTest, TextSearchRefusedUnderAnotherEncoder) {
    ingest_document(sample_document());  // stub encoder, recorded in the ledger
    const auto search = [](ArenaSession& s) {
        query::Executor exec(s.executor_context());
        return exec.run("SEARCH \"sentence number\" k=2");
    };
    {   // The ingest encoder: searches.
        auto s = ArenaSession::open(arena_file_.string());
        ASSERT_TRUE(s.has_value());
        EXPECT_TRUE(search(*s).success);
    }
    {   // Another encoder of the same width: refused, never ranked.
        ArenaSession::Options o;
        o.embed_cmd = "cat";
        auto s = ArenaSession::open(arena_file_.string(), o);
        ASSERT_TRUE(s.has_value());
        const auto r = search(*s);
        EXPECT_FALSE(r.success);
        EXPECT_EQ(r.status, query::Status::Unavailable);
        EXPECT_NE(r.message.find("encoder_unavailable"), std::string::npos) << r.message;
        EXPECT_NE(r.message.find("StubEmbeddingProvider"), std::string::npos) << r.message;
        ASSERT_TRUE(r.error.has_value());
        EXPECT_FALSE(r.error->hint.empty());
        // A stored-vector query needs no encoder and still runs.
        query::Executor exec(s->executor_context());
        EXPECT_TRUE(exec.run("NEAREST 0 k=2").success);
    }
    {   // A callback declaring a model the ingest did not: refused.
        ArenaSession::Options o;
        o.embed_fn = [](std::string_view, std::span<float> out) {
            std::fill(out.begin(), out.end(), 0.25f);
            return true;
        };
        o.embed_model = "other-model";
        o.read_only = true;  // two sessions at once: only one may write
        auto s = ArenaSession::open(arena_file_.string(), o);
        ASSERT_TRUE(s.has_value());
        EXPECT_EQ(search(*s).status, query::Status::Unavailable);
        // Undeclared, it cannot be checked and is used as given.
        o.embed_model.clear();
        auto s2 = ArenaSession::open(arena_file_.string(), o);
        ASSERT_TRUE(s2.has_value());
        EXPECT_TRUE(search(*s2).success);
    }
}

// ---------------------------------------------------------------------------
// A named arena never resolves to the demo graph (spec UX-01, T12)
// ---------------------------------------------------------------------------

namespace {

std::filesystem::path aprn_binary() {
    std::error_code ec;
    const auto self = std::filesystem::read_symlink("/proc/self/exe", ec);
    if (ec) return {};
    const auto bin = self.parent_path() / "bin" / "aprn";
    return std::filesystem::exists(bin) ? bin : std::filesystem::path{};
}

/// `aprn <args>`: exit code, stdout, and stderr (kept apart).
struct CliRun {
    int rc = -1;
    std::string out;
    std::string err;
};

CliRun run_cli(const std::string& args) {
    CliRun r;
    const auto bin = aprn_binary();
    if (bin.empty()) return r;
    TempFile err(".err");
    const std::string cmd = "\"" + bin.string() + "\" " + args + " 2>\"" + err.string() + "\"";
    FILE* pipe = popen(cmd.c_str(), "r");
    if (pipe == nullptr) return r;
    char buf[4096];
    std::size_t n = 0;
    while ((n = std::fread(buf, 1, sizeof(buf), pipe)) > 0) r.out.append(buf, n);
    const int status = pclose(pipe);
    r.rc = WIFEXITED(status) ? WEXITSTATUS(status) : -1;
    std::ifstream in(err.path());
    r.err.assign(std::istreambuf_iterator<char>(in), {});
    return r;
}

}  // namespace

TEST_F(ArenaSessionTest, NamedArenaNeverFallsBackToTheDemo) {
    if (aprn_binary().empty()) GTEST_SKIP() << "build/bin/aprn not found";
    const std::string empty = "\"" + arena_file_.string() + "\"";  // initialized, no entities
    {
        const auto r = run_cli("cql -f " + empty + " --json STATS");
        EXPECT_EQ(r.rc, 1);
        EXPECT_NE(r.out.find("\"success\":false"), std::string::npos) << r.out;
        EXPECT_NE(r.out.find("\"status\":\"unavailable\""), std::string::npos) << r.out;
        EXPECT_NE(r.out.find("\"stage\":\"open\""), std::string::npos) << r.out;
        EXPECT_NE(r.out.find("no entities"), std::string::npos) << r.out;
        EXPECT_EQ(r.out.find("Nodes:"), std::string::npos) << r.out;  // no demo statistics
    }
    for (const char* cmd : {"shell -f", "render --describe"}) {
        const auto r = run_cli(std::string(cmd) + " " + empty + " </dev/null");
        EXPECT_EQ(r.rc, 1) << cmd << ": " << r.out << r.err;
        EXPECT_EQ(r.out.find("demo"), std::string::npos) << cmd << ": " << r.out;
    }
    const auto missing = run_cli("cql -f /nonexistent/a.aprn --json STATS");
    EXPECT_EQ(missing.rc, 1);
    // Without -f the demo is a choice, and the result says so.
    const auto demo = run_cli("cql --json STATS");
    EXPECT_EQ(demo.rc, 0);
    EXPECT_NE(demo.out.find("demo graph"), std::string::npos) << demo.out;
    EXPECT_NE(demo.err.find("demo graph"), std::string::npos) << demo.err;
}

// ---------------------------------------------------------------------------
// Accessors & executor context wiring
// ---------------------------------------------------------------------------

TEST_F(ArenaSessionTest, AccessorsAfterIngest) {
    ingest_document(sample_document());
    ASSERT_GT(last_ingest_.entities_stored, 1u);

    auto session = ArenaSession::open(arena_file_.string());
    ASSERT_TRUE(session.has_value());

    EXPECT_EQ(session->node_count(), last_ingest_.entities_stored);
    EXPECT_EQ(session->embed_dim(), kDim);
    EXPECT_EQ(session->vec_bytes(), static_cast<std::size_t>(kDim) * sizeof(float));
    EXPECT_EQ(session->vector_base_offset(),
              arena_->superblock().vector_base_offset);

    EXPECT_EQ(session->graph().num_nodes(), session->node_count());
    EXPECT_GT(session->graph().num_edges(), 0u);
    EXPECT_EQ(session->communities().size(), session->node_count());

    auto& ctx = session->executor_context();
    EXPECT_EQ(ctx.graph, &session->graph());
    EXPECT_EQ(ctx.communities, &session->communities());
    EXPECT_EQ(ctx.hnsw_index, &session->hnsw());
    EXPECT_EQ(ctx.embed_dim, kDim);
    EXPECT_EQ(ctx.snippet_max_len, kDefaultSnippetMaxLen);
    EXPECT_EQ(ctx.homology_sample_cap, kDefaultHomologySampleCap);
    EXPECT_TRUE(static_cast<bool>(ctx.embed_text));
    EXPECT_TRUE(static_cast<bool>(ctx.get_text));
    EXPECT_TRUE(static_cast<bool>(ctx.get_vector));
    EXPECT_TRUE(static_cast<bool>(ctx.nn_search));
}

TEST_F(ArenaSessionTest, OptionsOverrideContextCaps) {
    ingest_document(sample_document());

    ArenaSession::Options opts;
    opts.snippet_max_len = 42;
    opts.homology_sample_cap = 99;
    opts.graph_k = 3;

    auto session = ArenaSession::open(arena_file_.string(), opts);
    ASSERT_TRUE(session.has_value());
    EXPECT_EQ(session->executor_context().snippet_max_len, 42u);
    EXPECT_EQ(session->executor_context().homology_sample_cap, 99u);
    EXPECT_EQ(session->graph().num_nodes(), session->node_count());
}

TEST_F(ArenaSessionTest, SingleArgOpenUsesDefaults) {
    ingest_document(sample_document());

    auto session = ArenaSession::open(arena_file_.string());
    ASSERT_TRUE(session.has_value());
    EXPECT_EQ(session->node_count(), last_ingest_.entities_stored);
    EXPECT_EQ(session->executor_context().snippet_max_len, kDefaultSnippetMaxLen);
    EXPECT_EQ(session->executor_context().homology_sample_cap, kDefaultHomologySampleCap);
}

// ---------------------------------------------------------------------------
// Text & vector accessors
// ---------------------------------------------------------------------------

TEST_F(ArenaSessionTest, TextRoundtrip) {
    auto doc_text = sample_document();
    ingest_document(doc_text);

    auto session = ArenaSession::open(arena_file_.string());
    ASSERT_TRUE(session.has_value());

    // Every node maps to a stored chunk; the first chunk is a prefix of the
    // document. Out-of-range node ids yield the empty string.
    EXPECT_FALSE(session->get_text(0).empty());
    EXPECT_EQ(doc_text.find(session->get_text(0)), 0u);
    for (uint32_t i = 0; i < session->node_count(); ++i) {
        EXPECT_FALSE(session->get_text(i).empty()) << "node " << i;
    }
    EXPECT_TRUE(session->get_text(session->node_count()).empty());
}

TEST_F(ArenaSessionTest, VectorRoundtrip) {
    ingest_document(sample_document());

    auto session = ArenaSession::open(arena_file_.string());
    ASSERT_TRUE(session.has_value());

    std::vector<float> buf(kDim, 0.0f);
    for (uint32_t i = 0; i < session->node_count(); ++i) {
        auto eid = session->entity_of(i);
        ASSERT_NE(eid, kInvalidEntity);
        const float* by_entity = session->get_vector(eid);
        ASSERT_NE(by_entity, nullptr) << "node " << i;
        const float* by_node = session->get_node_vector(i);
        ASSERT_NE(by_node, nullptr) << "node " << i;
        EXPECT_EQ(by_entity, by_node);
        for (uint32_t d = 0; d < kDim; ++d) {
            EXPECT_TRUE(std::isfinite(by_entity[d]));
        }
    }
}

// ---------------------------------------------------------------------------
// Entity ↔ graph-node translation
// ---------------------------------------------------------------------------

TEST_F(ArenaSessionTest, EntityNodeTranslation) {
    ingest_document(sample_document());

    auto session = ArenaSession::open(arena_file_.string());
    ASSERT_TRUE(session.has_value());

    const auto& live = session->live_entities();
    ASSERT_EQ(live.size(), session->node_count());
    for (uint32_t i = 0; i < session->node_count(); ++i) {
        // Ascending live-id list (for_each_alive walks the bitmask low→high)
        if (i > 0) {
            EXPECT_LT(live[i - 1], live[i]);
        }
        EXPECT_EQ(session->node_of(live[i]), i);
        EXPECT_EQ(session->entity_of(i), live[i]);
        EXPECT_TRUE(arena_->entities().is_alive(live[i]));
    }

    EXPECT_EQ(session->entity_of(session->node_count()), kInvalidEntity);
    EXPECT_FALSE(session->node_of(kInvalidEntity).has_value());
    EXPECT_FALSE(session->node_of(0xFFFF'FFFF'FFFF'FFFFull).has_value());
}

// ---------------------------------------------------------------------------
// nn_search wiring (T1B-03): HNSW k-NN over the node's own vector
// ---------------------------------------------------------------------------

TEST_F(ArenaSessionTest, NNSearchMatchesDirectHnswSearch) {
    ingest_document(sample_document());

    auto session = ArenaSession::open(arena_file_.string());
    ASSERT_TRUE(session.has_value());
    const uint32_t n = session->node_count();
    ASSERT_GE(n, 4u);

    auto& ctx = session->executor_context();
    ASSERT_TRUE(static_cast<bool>(ctx.nn_search));

    // Direct HNSW search over node 2's vector (k+1 — the node itself ranks
    // first), translated to node ids with self filtered out.
    const float* vec = session->get_node_vector(2);
    ASSERT_NE(vec, nullptr);
    std::vector<std::pair<uint32_t, float>> expected;
    for (const auto& r : session->hnsw().search(vec, 4)) {
        auto node = session->node_of(r.entity_id);
        if (!node || *node == 2) continue;
        expected.emplace_back(*node, r.distance);
    }
    ASSERT_LE(expected.size(), 3u);

    auto results = ctx.nn_search(2, 3);
    ASSERT_EQ(results.size(), expected.size());
    for (std::size_t i = 0; i < results.size(); ++i) {
        EXPECT_EQ(results[i].first, expected[i].first);
        EXPECT_FLOAT_EQ(results[i].second, expected[i].second);
    }

    // Invariants: bounded k, valid node ids, self excluded, sorted by distance.
    EXPECT_LE(results.size(), 3u);
    for (const auto& [node_id, dist] : results) {
        EXPECT_LT(node_id, n);
        EXPECT_NE(node_id, 2u);
        EXPECT_TRUE(std::isfinite(dist));
    }
    for (std::size_t i = 1; i < results.size(); ++i) {
        EXPECT_LE(results[i - 1].second, results[i].second);
    }
}

TEST_F(ArenaSessionTest, NNSearchRespectsK) {
    ingest_document(sample_document());

    auto session = ArenaSession::open(arena_file_.string());
    ASSERT_TRUE(session.has_value());
    ASSERT_GE(session->node_count(), 6u);

    auto& ctx = session->executor_context();
    EXPECT_LE(ctx.nn_search(0, 2).size(), 2u);
    EXPECT_LE(ctx.nn_search(0, 5).size(), 5u);
    // Out-of-range node id yields no results.
    EXPECT_TRUE(ctx.nn_search(session->node_count(), 3).empty());
}

// ---------------------------------------------------------------------------
// Read-only open (T1C-09): query paths must not need write access to the
// arena file. The HNSW attach skips the graph_used superblock write when
// the persisted value is already current, so a PROT_READ mapping survives.
// ---------------------------------------------------------------------------

TEST_F(ArenaSessionTest, ReadOnlyOpenAndQuery) {
    ingest_document(sample_document());

    ArenaSession::Options opts;
    opts.read_only = true;
    auto session = ArenaSession::open(arena_file_.string(), opts);
    ASSERT_TRUE(session.has_value());
    EXPECT_EQ(session->node_count(), last_ingest_.entities_stored);

    auto& ctx = session->executor_context();
    ASSERT_TRUE(static_cast<bool>(ctx.nn_search));
    EXPECT_LE(ctx.nn_search(0, 3).size(), 3u);
    ASSERT_TRUE(static_cast<bool>(ctx.get_text));
    EXPECT_FALSE(ctx.get_text(0).empty());
    ASSERT_TRUE(static_cast<bool>(ctx.get_vector));
    EXPECT_NE(ctx.get_vector(0), nullptr);
    ASSERT_TRUE(static_cast<bool>(ctx.entity_to_node));
}

// ---------------------------------------------------------------------------
// entity → node translation (SEARCH results carry real entity ids)
// ---------------------------------------------------------------------------

TEST_F(ArenaSessionTest, EntityToNodeHookWired) {
    ingest_document(sample_document());

    auto session = ArenaSession::open(arena_file_.string());
    ASSERT_TRUE(session.has_value());

    auto& ctx = session->executor_context();
    ASSERT_TRUE(static_cast<bool>(ctx.entity_to_node));
    const auto& live = session->live_entities();
    for (uint32_t i = 0; i < live.size(); ++i) {
        EXPECT_EQ(ctx.entity_to_node(live[i]), i);
    }
    EXPECT_EQ(ctx.entity_to_node(kInvalidEntity), core::kInvalidNode);
}

TEST_F(ArenaSessionTest, SearchTranslatesEntityIdsToNodeIds) {
    // Punch holes in the live-entity list so entity ids are NOT graph node
    // indices: pre-allocate 10 entities, destroy 4, then ingest 2 chunks —
    // the free list refills only part of the holes.
    std::vector<EntityId> pre;
    for (int i = 0; i < 10; ++i) {
        auto eid = arena_->entities().allocate();
        ASSERT_TRUE(eid.has_value());
        pre.push_back(*eid);
    }
    for (std::size_t i : {2u, 4u, 6u, 8u}) {
        ASSERT_TRUE(arena_->entities().destroy(pre[i]));
    }

    std::vector<std::string> docs = {
        "First document about knowledge graphs and semantics.",
        "Second document with entirely different marine content.",
    };
    auto embedder =
        std::make_unique<systems::StubEmbeddingProvider>(kDim, kSeed);
    systems::IngestConfig cfg;
    cfg.chunk.chunk_size = 256;
    cfg.chunk.min_chunk_len = 5;
    cfg.build_graph = true;
    cfg.graph_k = 3;
    systems::IngestPipeline pipeline(*arena_, std::move(embedder), cfg);
    auto result = pipeline.ingest_documents(docs);
    ASSERT_TRUE(result.has_value()) << result.error();
    ASSERT_EQ(result->hnsw_nodes, 2u);
    arena_->flush();

    auto session = ArenaSession::open(arena_file_.string());
    ASSERT_TRUE(session.has_value());

    // The live list must be non-identity (some live id ≠ its node index),
    // otherwise the test could not distinguish translation from the cast.
    const auto& live = session->live_entities();
    ASSERT_GT(live.size(), 2u);
    bool non_identity = false;
    for (uint32_t i = 0; i < live.size(); ++i) {
        if (live[i] != i) non_identity = true;
    }
    ASSERT_TRUE(non_identity);

    auto& ctx = session->executor_context();
    ASSERT_TRUE(static_cast<bool>(ctx.entity_to_node));

    // Expected rows: embed the query through the session's own embedder,
    // search HNSW directly, translate the hits through node_of.
    std::vector<float> qvec(kDim, 0.0f);
    ASSERT_TRUE(ctx.embed_text("knowledge graphs", qvec));
    auto hits = session->hnsw().search(qvec.data(), 2);
    ASSERT_FALSE(hits.empty());
    std::vector<uint32_t> expected_nodes;
    for (const auto& h : hits) {
        auto node = session->node_of(h.entity_id);
        ASSERT_TRUE(node.has_value());
        expected_nodes.push_back(*node);
    }

    query::Executor executor(ctx);
    auto res = executor.run("SEARCH \"knowledge graphs\" k=2");
    ASSERT_TRUE(res.success) << res.message;
    auto* rows = std::get_if<std::vector<query::NodeRow>>(&res.data);
    ASSERT_NE(rows, nullptr);
    ASSERT_EQ(rows->size(), expected_nodes.size());
    for (std::size_t i = 0; i < rows->size(); ++i) {
        // Node ids (positions in the live list), not raw entity ids — and
        // degrees read from the graph at the translated node.
        EXPECT_EQ((*rows)[i].node_id, expected_nodes[i]);
        ASSERT_LT((*rows)[i].node_id, session->graph().num_nodes());
        EXPECT_EQ((*rows)[i].degree,
                  session->graph().degree((*rows)[i].node_id));
    }

    // Text accessor: the offset table is in ingest (slot) order while node
    // ids follow the ascending live list — the session must reconcile the
    // two. Exactly the ingested nodes carry text, and each node's text is
    // its own document's chunk.
    uint32_t with_text = 0;
    for (uint32_t i = 0; i < session->graph().num_nodes(); ++i) {
        if (!session->get_text(i).empty()) ++with_text;
    }
    EXPECT_EQ(with_text, session->hnsw().node_count());
    for (uint32_t i = 0; i < session->hnsw().node_count(); ++i) {
        auto node = session->node_of(session->hnsw().node_entity(i));
        ASSERT_TRUE(node.has_value());
        const auto text = session->get_text(*node);
        EXPECT_FALSE(text.empty());
        EXPECT_NE(docs[i].find(text), std::string::npos) << "hnsw node " << i;
        EXPECT_EQ(docs[(i + 1) % 2].find(text), std::string::npos)
            << "hnsw node " << i << " text crossed documents";
    }
}

// ---------------------------------------------------------------------------
// Move semantics: open() returns by value, and the executor context holds
// raw pointers into heap-indirected session members — those must survive
// the move (regression test for the dangling-&graph_ class of bug).
// ---------------------------------------------------------------------------

TEST_F(ArenaSessionTest, MovePreservesContextPointers) {
    ingest_document(sample_document());

    auto session = ArenaSession::open(arena_file_.string());
    ASSERT_TRUE(session.has_value());
    auto original_node_count = session->node_count();

    ArenaSession moved(std::move(*session));

    EXPECT_EQ(moved.node_count(), original_node_count);
    auto& ctx = moved.executor_context();
    EXPECT_EQ(ctx.graph, &moved.graph());
    EXPECT_EQ(ctx.communities, &moved.communities());
    EXPECT_EQ(ctx.hnsw_index, &moved.hnsw());

    // Context callbacks must still work through the moved-to session.
    ASSERT_TRUE(static_cast<bool>(ctx.get_text));
    EXPECT_FALSE(ctx.get_text(0).empty());
    ASSERT_TRUE(static_cast<bool>(ctx.get_vector));
    EXPECT_NE(ctx.get_vector(0), nullptr);
    ASSERT_TRUE(static_cast<bool>(ctx.embed_text));
    ASSERT_TRUE(static_cast<bool>(ctx.nn_search));
    EXPECT_LE(ctx.nn_search(0, 3).size(), 3u);
    ASSERT_TRUE(static_cast<bool>(ctx.entity_to_node));
    EXPECT_EQ(ctx.entity_to_node(moved.entity_of(0)), 0u);

    auto& graph_ref = moved.graph();
    EXPECT_EQ(graph_ref.num_nodes(), original_node_count);
}
// ---------------------------------------------------------------------------
// Tier-3 seams: the executor context's event_log pointer and the
// EXPORT SNAPSHOT hook. open() wires the first (heap-stable log owned by
// the session); main.cpp binds the second post-open. These tests mirror
// that binding and run the full ingest → live session → export →
// read-back path end-to-end.
// ---------------------------------------------------------------------------

TEST_F(ArenaSessionTest, ExecutorEventLogWiredThroughEngines) {
    ingest_document(sample_document());

    auto session = ArenaSession::open(arena_file_.string());
    ASSERT_TRUE(session.has_value());

    // open() must point the executor context at the session's own log
    // (heap-indirected, so the pointer survives the move out of open()).
    auto& ctx = session->executor_context();
    ASSERT_EQ(ctx.event_log, &session->event_log());
    EXPECT_TRUE(session->event_log().events().empty());

    // PATHFIND runs PhysarumSolver with the context's log; the solve
    // must append at least one PhysarumSolveCompleted event.
    query::Executor executor(ctx);
    auto res = executor.run("PATHFIND 0 TO 1");
    ASSERT_TRUE(res.success) << res.message;
    EXPECT_GE(session->event_log().events().size(), 1u);
    for (const auto& ev : session->event_log().events()) {
        EXPECT_LE(ev.source, session->node_count());
        EXPECT_LE(ev.target, session->node_count());
    }
}

TEST_F(ArenaSessionTest, ExportSnapshotEndToEnd) {
    ingest_document(sample_document());
    auto session = ArenaSession::open(arena_file_.string());
    ASSERT_TRUE(session.has_value());
    auto base_nodes = session->node_count();
    auto base_edges = session->graph().num_edges();
    ASSERT_GT(base_nodes, 1u);
    ASSERT_GT(base_edges, 0u);

    // Two extra nodes with explicit vectors, then one explicit curation
    // edge — exercises the writable-session path beyond plain ingest.
    std::vector<float> vec(kDim, 0.25f);
    auto a = session->insert_node("alpha node", vec, true, "", false);
    ASSERT_TRUE(a.has_value()) << a.error();
    auto b = session->insert_node("beta node", vec, true, "", false);
    ASSERT_TRUE(b.has_value()) << b.error();
    auto linked = systems::link_typed(
        *session, *a, *b, 1.0f,
        static_cast<uint8_t>(core::EdgeType::Manual));
    ASSERT_TRUE(linked) << linked.error();
    ASSERT_EQ(session->node_count(), base_nodes + 2);

    // Expected snapshot edge count: from_session stores each undirected
    // edge once (half-edges pointing up only).
    std::size_t expected_edges = 0;
    for (uint32_t u = 0; u < session->graph().num_nodes(); ++u) {
        for (const core::HalfEdge& e : session->graph().neighbors(u)) {
            if (e.target > u) ++expected_edges;
        }
    }
    ASSERT_GT(expected_edges, 0u);

    // Bind the export hook exactly as main.cpp's wire_snapshot_export does
    // (post-open capture of the session, which is stable in this scope).
    auto& ctx = session->executor_context();
    ctx.export_snapshot =
        [&session](const std::string& path, const std::string& format,
                   bool include_layout,
                   const core::GraphSnapshot::Results& results)
            -> query::ExecutorContext::MutationResult {
        try {
            auto snap = core::GraphSnapshot::from_session(
                *session, results, include_layout);
            snap.arena_path = session->arena_path();
            if (format == "json") {
                snap.write_json(path);
            } else {
                snap.write_msgpack(path);
            }
            return "snapshot: " + std::to_string(snap.nodes.size()) +
                   " nodes, " + std::to_string(snap.edges.size()) +
                   " edges -> " + path;
        } catch (const std::exception& e) {
            return std::unexpected(
                std::string("snapshot write failed: ") + e.what());
        }
    };

    // EXPORT SNAPSHOT (msgpack, default flags): file lands on disk and
    // the executor reports the hook's summary.
    TempFile snap_file(".aprn-snap");
    const std::string stmt =
        "EXPORT SNAPSHOT INTO \"" + snap_file.string() + "\"";
    query::Executor executor(ctx);
    auto res = executor.run(stmt);
    ASSERT_TRUE(res.success) << res.message;
    EXPECT_NE(res.message.find("snapshot:"), std::string::npos);

    auto back = core::GraphSnapshot::read_msgpack(snap_file.string());
    ASSERT_TRUE(back.has_value()) << back.error();
    EXPECT_EQ(back->version, 1u);
    EXPECT_EQ(back->nodes.size(), session->node_count());
    EXPECT_EQ(back->edges.size(), expected_edges);
    EXPECT_EQ(back->arena_path, arena_file_.string());
    EXPECT_EQ(back->embed_dim, kDim);

    // Default include_layout=true stamps in-canvas coordinates.
    for (const auto& node : back->nodes) {
        EXPECT_GE(node.pos_x, 0.0f);
        EXPECT_GE(node.pos_y, 0.0f);
    }

    // The read-back node ids cover every graph node exactly once.
    std::vector<bool> seen(back->nodes.size(), false);
    for (const auto& node : back->nodes) {
        ASSERT_LT(node.id, seen.size());
        EXPECT_FALSE(seen[node.id]);
        seen[node.id] = true;
    }

    // JSON variant round-trips the same counts.
    TempFile json_file(".aprn-snap.json");
    auto jres = executor.run("EXPORT SNAPSHOT INTO \"" + json_file.string() +
                             "\" format=json");
    ASSERT_TRUE(jres.success) << jres.message;
    auto jback = core::GraphSnapshot::read_json(json_file.string());
    ASSERT_TRUE(jback.has_value()) << jback.error();
    EXPECT_EQ(jback->nodes.size(), session->node_count());
    EXPECT_EQ(jback->edges.size(), expected_edges);
    EXPECT_EQ(jback->arena_path, arena_file_.string());
}

// Wave 98 (snapshot persistence): EXPORT SNAPSHOT persistence=true /
// mapper=true carry the session's latest complete HOMOLOGY / MAPPER result
// with its provenance, and refuse when there is none, when the graph
// changed since, or when the barcode is incomplete.
TEST_F(ArenaSessionTest, ExportSnapshotCarriesHomologyAndMapperWithProvenance) {
    ingest_document(sample_document());
    auto session = ArenaSession::open(arena_file_.string());
    ASSERT_TRUE(session.has_value());
    auto& ctx = session->executor_context();
    ctx.export_snapshot =
        [&session](const std::string& path, const std::string& format, bool layout,
                   const core::GraphSnapshot::Results& results) -> query::ExecutorContext::MutationResult {
        auto snap = core::GraphSnapshot::from_session(*session, results, layout);
        if (format == "json") snap.write_json(path); else snap.write_msgpack(path);
        return std::string("ok");
    };
    query::Executor executor(ctx);
    auto& ectx = executor.context();  // the executor holds its own copy
    TempFile snap_file(".aprn-snap");
    TempFile json_file(".aprn-snap.json");
    const auto export_to = [&](const TempFile& f, const std::string& flags) {
        const bool json = f.string().ends_with(".json");
        return executor.run("EXPORT SNAPSHOT INTO \"" + f.string() + "\"" +
                            (json ? " format=json " : " ") + flags);
    };

    // Nothing computed yet: refused, nothing written.
    auto none = export_to(snap_file, "persistence=true");
    EXPECT_FALSE(none.success);
    EXPECT_EQ(none.status, query::Status::Unavailable);
    EXPECT_NE(none.message.find("needs a HOMOLOGY result in this session"), std::string::npos);
    auto no_mapper = export_to(snap_file, "mapper=true");
    EXPECT_FALSE(no_mapper.success);
    EXPECT_NE(no_mapper.message.find("needs a MAPPER result"), std::string::npos);
    EXPECT_FALSE(std::filesystem::exists(snap_file.path()));

    auto ph = executor.run("HOMOLOGY max_dim=1");
    ASSERT_TRUE(ph.success) << ph.message;
    ASSERT_EQ(ectx.homology_report_owned->status, systems::HomologyStatus::Complete);
    auto mp = executor.run("MAPPER lens=degree intervals=3 overlap=0.4 eps=0.45 min_pts=2");
    ASSERT_TRUE(mp.success) << mp.message;
    const auto& report = *ectx.homology_report_owned;
    const auto& mapper = *ectx.mapper_result_owned;

    // The session's own context (what a caller without the executor, such
    // as an IPC snapshot, reads) carries a current result when it holds one.
    ctx.homology_report_owned = ectx.homology_report_owned;
    ctx.homology_provenance = ectx.homology_provenance;
    ctx.mapper_result_owned = ectx.mapper_result_owned;
    ctx.mapper_provenance = ectx.mapper_provenance;
    {
        auto snap = core::GraphSnapshot::from_session(*session, true, true, false);
        EXPECT_TRUE(snap.persistence_source.known);
        EXPECT_EQ(snap.persistence_bars.size(), report.intervals.size());
        EXPECT_TRUE(snap.mapper_source.known);
        EXPECT_EQ(snap.mapper_nodes.size(), mapper.nodes.size());
        auto without = core::GraphSnapshot::from_session(*session, false, false, false);
        EXPECT_FALSE(without.persistence_source.known);
        EXPECT_TRUE(without.mapper_nodes.empty());
    }
    ASSERT_FALSE(report.intervals.empty());
    ASSERT_FALSE(mapper.nodes.empty());

    // Both formats carry the bars (the essential H0 bar stays infinite),
    // the Reeb nodes and edges, and where they came from.
    for (const TempFile* f : {&snap_file, &json_file}) {
        auto r = export_to(*f, "persistence=true mapper=true");
        ASSERT_TRUE(r.success) << r.message;
        const bool json = f == &json_file;
        auto back = json ? core::GraphSnapshot::read_json(f->string())
                         : core::GraphSnapshot::read_msgpack(f->string());
        ASSERT_TRUE(back.has_value()) << back.error();
        ASSERT_EQ(back->persistence_bars.size(), report.intervals.size());
        std::size_t infinite = 0;
        for (std::size_t i = 0; i < report.intervals.size(); ++i) {
            EXPECT_EQ(back->persistence_bars[i].dimension, report.intervals[i].dimension);
            EXPECT_FLOAT_EQ(back->persistence_bars[i].birth, report.intervals[i].birth);
            if (std::isinf(report.intervals[i].death)) {
                ++infinite;
                EXPECT_TRUE(std::isinf(back->persistence_bars[i].death)) << (json ? "json" : "msgpack");
            } else {
                EXPECT_FLOAT_EQ(back->persistence_bars[i].death, report.intervals[i].death);
            }
        }
        EXPECT_GE(infinite, 1u);
        EXPECT_TRUE(back->persistence_source.known);
        EXPECT_EQ(back->persistence_source.statement.rfind("HOMOLOGY max_dim=1 threshold=full sample=", 0), 0u)
            << back->persistence_source.statement;
        EXPECT_EQ(back->persistence_source.rows, ectx.homology_provenance.rows);
        EXPECT_LT(back->persistence_radius, 0.0f);  // full range

        ASSERT_EQ(back->mapper_nodes.size(), mapper.nodes.size());
        for (std::size_t i = 0; i < mapper.nodes.size(); ++i) {
            EXPECT_EQ(back->mapper_nodes[i].id, mapper.nodes[i].id);
            EXPECT_EQ(back->mapper_nodes[i].interval_index, mapper.nodes[i].interval_index);
            EXPECT_EQ(back->mapper_nodes[i].members, mapper.nodes[i].members);
        }
        EXPECT_EQ(back->mapper_edges.size(), mapper.reeb_graph.num_edges() / 2);
        EXPECT_TRUE(back->mapper_source.known);
        EXPECT_EQ(back->mapper_source.statement, "MAPPER lens=degree intervals=3 overlap=0.4 eps=0.45 min_pts=2");
        EXPECT_EQ(back->mapper_source.rows, session->node_count());
    }

    // Without the flags nothing is exported, and the file says so.
    ASSERT_TRUE(export_to(snap_file, "").success);
    {
        auto back = core::GraphSnapshot::read_msgpack(snap_file.string());
        ASSERT_TRUE(back.has_value());
        EXPECT_FALSE(back->persistence_source.known);
        EXPECT_FALSE(back->mapper_source.known);
        EXPECT_TRUE(back->persistence_bars.empty());
    }

    // A bounded radius is recorded.
    ASSERT_TRUE(executor.run("HOMOLOGY max_dim=1 threshold=0.5").success);
    if (ectx.homology_report_owned->status == systems::HomologyStatus::Complete) {
        ASSERT_TRUE(export_to(json_file, "persistence=true").success);
        auto back = core::GraphSnapshot::read_json(json_file.string());
        ASSERT_TRUE(back.has_value()) << back.error();
        EXPECT_FLOAT_EQ(back->persistence_radius, 0.5f);
        EXPECT_NE(back->persistence_source.statement.find("threshold=0.5"), std::string::npos);
    }

    // The graph changes: both results are stale and refused.
    std::vector<float> vec(kDim, 0.25f);
    ASSERT_TRUE(session->insert_node("gamma node", vec, true, "", false).has_value());
    for (const char* flag : {"persistence=true", "mapper=true"}) {
        auto stale = export_to(snap_file, flag);
        EXPECT_FALSE(stale.success) << flag;
        EXPECT_EQ(stale.status, query::Status::Stale) << flag;
        EXPECT_NE(stale.message.find("the graph changed since"), std::string::npos) << stale.message;
    }
    // The IPC path (flags as "if present") leaves a stale result out.
    {
        auto snap = core::GraphSnapshot::from_session(*session, true, true, false);
        EXPECT_FALSE(snap.persistence_source.known);
        EXPECT_FALSE(snap.mapper_source.known);
        EXPECT_TRUE(snap.mapper_nodes.empty());
    }

    // An incomplete barcode is never exported.
    ASSERT_TRUE(executor.run("HOMOLOGY max_dim=1").success);
    auto partial = std::make_shared<systems::PersistenceReport>(*ectx.homology_report_owned);
    partial->status = systems::HomologyStatus::H1Refused;
    partial->detail = "triangles exceed the cap";
    ectx.homology_report_owned = partial;
    ctx.homology_report_owned = partial;
    ctx.homology_provenance = ectx.homology_provenance;
    auto refused = export_to(snap_file, "persistence=true");
    EXPECT_FALSE(refused.success);
    EXPECT_NE(refused.message.find("the last HOMOLOGY is h1_refused (triangles exceed the cap)"),
              std::string::npos)
        << refused.message;
    EXPECT_FALSE(core::GraphSnapshot::from_session(*session, true, false, false).persistence_source.known);
}

TEST_F(ArenaSessionTest, SnapshotResultsCarryTheReebEdgesOnceAndRefuseAPartialBarcode) {
    ingest_document(sample_document());
    auto session = ArenaSession::open(arena_file_.string());
    ASSERT_TRUE(session.has_value());

    systems::MapperResult mapper;
    mapper.reeb_graph = core::Graph(3);
    mapper.reeb_graph.add_edge(0, 1, 0.5f, 2.0f, core::EdgeType::Original);
    mapper.reeb_graph.add_edge(1, 2, 0.25f, 4.0f, core::EdgeType::Original);
    mapper.nodes = {{0, 0, {0, 1}, 0.5f}, {1, 1, {1, 2}, 1.5f}, {2, 2, {2, 3}, 2.5f}};
    core::GraphSnapshot::Results results;
    results.mapper = &mapper;
    results.mapper_source = {false, "MAPPER test", 4};
    const auto snap = core::GraphSnapshot::from_session(*session, results, false);
    ASSERT_TRUE(snap.mapper_source.known);
    EXPECT_EQ(snap.mapper_source.statement, "MAPPER test");
    ASSERT_EQ(snap.mapper_nodes.size(), 3u);
    EXPECT_EQ(snap.mapper_nodes[1].members, (std::vector<uint32_t>{1, 2}));
    ASSERT_EQ(snap.mapper_edges.size(), 2u);  // each Reeb edge once
    EXPECT_EQ(snap.mapper_edges[0].source, 0u);
    EXPECT_EQ(snap.mapper_edges[0].target, 1u);
    EXPECT_FLOAT_EQ(snap.mapper_edges[1].length, 4.0f);

    // Round trip in both formats.
    TempFile m(".aprn-snap");
    TempFile j(".aprn-snap.json");
    snap.write_msgpack(m.path());
    snap.write_json(j.path());
    for (auto back : {core::GraphSnapshot::read_msgpack(m.string()),
                      core::GraphSnapshot::read_json(j.string())}) {
        ASSERT_TRUE(back.has_value()) << back.error();
        EXPECT_EQ(back->mapper_edges.size(), 2u);
        EXPECT_EQ(back->mapper_source.rows, 4u);
        EXPECT_FALSE(back->persistence_source.known);
    }

    systems::PersistenceReport partial;
    partial.status = systems::HomologyStatus::Truncated;
    core::GraphSnapshot::Results bad;
    bad.persistence = &partial;
    EXPECT_THROW((void)core::GraphSnapshot::from_session(*session, bad, false), std::invalid_argument);
}

// Spec (UX performance evidence): "reuse pinned coordinates across
// comparisons". A second export with layout_from keeps the first one's
// coordinates for every node they share; a new node sits at its placed
// neighbours' centroid.
TEST_F(ArenaSessionTest, ExportSnapshotLayoutFromKeepsTheEarlierCoordinates) {
    ingest_document(sample_document());
    auto session = ArenaSession::open(arena_file_.string());
    ASSERT_TRUE(session.has_value());
    auto& ctx = session->executor_context();
    ctx.export_snapshot = [&session](const std::string& path, const std::string&, bool include_layout,
                                     const core::GraphSnapshot::Results& results)
        -> query::ExecutorContext::MutationResult {
        auto snap = core::GraphSnapshot::from_session(*session, results, include_layout);
        snap.write_msgpack(path);
        return "snapshot -> " + path;
    };
    query::Executor executor(ctx);
    TempFile first(".aprn-snap");
    ASSERT_TRUE(executor.run("EXPORT SNAPSHOT INTO \"" + first.string() + "\"").success);
    const auto a = core::GraphSnapshot::read_msgpack(first.string());
    ASSERT_TRUE(a.has_value());
    const uint32_t before = session->node_count();

    // The compared state: one more node, linked to node 0 and node 1.
    std::vector<float> vec(kDim, 0.25f);
    auto added = session->insert_node("gamma node", vec, true, "", false);
    ASSERT_TRUE(added.has_value()) << added.error();
    for (const uint32_t to : {0u, 1u})
        ASSERT_TRUE(systems::link_typed(*session, *added, to, 1.0f, static_cast<uint8_t>(core::EdgeType::Manual)));

    TempFile second(".aprn-snap");
    auto res = executor.run("EXPORT SNAPSHOT INTO \"" + second.string() + "\" layout_from=\"" + first.string() + "\"");
    ASSERT_TRUE(res.success) << res.message;
    EXPECT_NE(res.message.find(std::to_string(before) + " nodes kept the coordinates of " + first.string()),
              std::string::npos)
        << res.message;
    const auto b = core::GraphSnapshot::read_msgpack(second.string());
    ASSERT_TRUE(b.has_value());
    ASSERT_EQ(b->nodes.size(), before + 1u);
    for (uint32_t i = 0; i < before; ++i) {
        EXPECT_EQ(b->nodes[i].pos_x, a->nodes[i].pos_x) << i;
        EXPECT_EQ(b->nodes[i].pos_y, a->nodes[i].pos_y) << i;
    }
    // The new node's neighbours were all placed from the reference.
    const auto& g = b->nodes[*added];
    double sx = 0.0, sy = 0.0;
    uint32_t k = 0;
    for (const auto& e : b->edges) {
        const uint32_t other = e.source == *added ? e.target : e.target == *added ? e.source : UINT32_MAX;
        if (other == UINT32_MAX) continue;
        sx += a->nodes[other].pos_x;
        sy += a->nodes[other].pos_y;
        ++k;
    }
    ASSERT_GE(k, 2u);
    EXPECT_FLOAT_EQ(g.pos_x, static_cast<float>(sx / k));
    EXPECT_FLOAT_EQ(g.pos_y, static_cast<float>(sy / k));

    // Without layout_from the layout is computed afresh: the shared nodes
    // move (the added node changes the force balance).
    TempFile third(".aprn-snap");
    ASSERT_TRUE(executor.run("EXPORT SNAPSHOT INTO \"" + third.string() + "\"").success);
    const auto c = core::GraphSnapshot::read_msgpack(third.string());
    ASSERT_TRUE(c.has_value());
    bool moved = false;
    for (uint32_t i = 0; i < before; ++i)
        moved = moved || c->nodes[i].pos_x != a->nodes[i].pos_x || c->nodes[i].pos_y != a->nodes[i].pos_y;
    EXPECT_TRUE(moved);

    // A reference node the graph does not hold is not counted as kept; a
    // JSON reference reads as well.
    auto extra = *a;
    core::GraphSnapshot::Node ghost{};
    ghost.id = 999999;
    extra.nodes.push_back(ghost);
    TempFile ref_json(".aprn-snap.json");
    extra.write_json(ref_json.string());
    TempFile fifth(".aprn-snap");
    auto counted = executor.run("EXPORT SNAPSHOT INTO \"" + fifth.string() + "\" layout_from=\"" +
                                ref_json.string() + "\"");
    ASSERT_TRUE(counted.success) << counted.message;
    EXPECT_NE(counted.message.find("; " + std::to_string(before) + " nodes kept"), std::string::npos)
        << counted.message;

    // An unreadable reference is refused before anything is written.
    TempFile fourth(".aprn-snap");
    auto refused = executor.run("EXPORT SNAPSHOT INTO \"" + fourth.string() +
                                "\" layout_from=\"/nonexistent/x.aprn-snap\"");
    EXPECT_FALSE(refused.success);
    EXPECT_EQ(refused.status, query::Status::Unavailable);
    EXPECT_NE(refused.message.find("layout_from"), std::string::npos);
}
