// tests/test_pinned_view.cpp
// ============================================================================
// Apeiron — session identity and pinned reads (spec v1.1 ARC-01, T05)
// ============================================================================
//
// T05: "Pinned reads survive branch replacement, cancellation and
// callbacks." On the current tree the replaced state is the working graph,
// the labels and the live rows:
//
//   - identity() is stable while nothing changes and advances on any
//     change; pin() reuses one copy per generation;
//   - every executor result carries the generation it was admitted at;
//     a stopped (cancelled) operation does not advance it;
//   - a view pinned before predictions, edits, a COMMUNITY run, a delete
//     and an insert still answers exactly as before — graph, labels,
//     texts, vectors and its executor's results;
//   - a view's executor refuses every effect;
//   - a view's context keeps its data alive after the view handle and the
//     session's cache moved on (callbacks hold no dangling state), and
//     reads on another thread stay constant while the owner mutates.
// ============================================================================

#include "apeiron/ArenaSession.hpp"
#include "apeiron/PinnedView.hpp"
#include "apeiron/core/Metrics.hpp"
#include "apeiron/core/EdgeStore.hpp"
#include "apeiron/core/HyperArena.hpp"
#include "apeiron/core/Superblock.hpp"
#include "apeiron/query/Executor.hpp"
#include "apeiron/systems/Curation.hpp"
#include "apeiron/systems/Ingest.hpp"

#include "test_helpers.hpp"

#include <gtest/gtest.h>

#include <atomic>
#include <cstring>
#include <fstream>
#include <memory>
#include <optional>
#include <stop_token>
#include <string>
#include <thread>
#include <vector>

using namespace apeiron;
using apeiron::test::TempFile;

namespace {

constexpr uint32_t kDim = 8;

class PinnedViewTest : public ::testing::Test {
protected:
    void SetUp() override
    {
        {
            core::ArenaOptions opts;
            opts.path = arena_file_.path();
            opts.size_mb = 8;
            opts.entity_capacity = 1024;
            core::HyperArena arena(opts);
            TempFile doc(".txt");
            {
                std::ofstream out(doc.path());
                for (int i = 0; i < 40; ++i)
                    out << "Pinned sentence number " << i << " about topic " << (i % 5) << ". ";
            }
            systems::IngestConfig cfg;
            cfg.chunk.chunk_size = 96;
            cfg.chunk.chunk_overlap = 16;
            cfg.chunk.min_chunk_len = 16;
            cfg.build_graph = true;
            cfg.graph_k = 3;
            cfg.hnsw.dim = kDim;
            cfg.hnsw.seed = 42;
            systems::IngestPipeline pipeline(
                arena, std::make_unique<systems::StubEmbeddingProvider>(kDim, 42), cfg);
            auto r = pipeline.ingest_file(doc.path());
            ASSERT_TRUE(r.has_value()) << r.error();
            ASSERT_GT(r->entities_stored, 8u);
            ASSERT_TRUE(core::EdgeStore::save_graph(arena, pipeline.graph()).ok);
            arena.flush();
        }
        session_ = ArenaSession::open(arena_file_.string(), ArenaSession::Options{});
        ASSERT_TRUE(session_.has_value());
        ASSERT_GT(session_->node_count(), 8u);
    }

    void TearDown() override
    {
        session_.reset();
        std::filesystem::remove(systems::provenance_log_path(arena_file_.path()));
    }

    std::string run_pinned(const PinnedView& view, const std::string& cql)
    {
        query::Executor ex(view.read_context());
        return ex.run(cql).format();
    }

    TempFile arena_file_;
    std::optional<ArenaSession> session_;
};

} // namespace

TEST_F(PinnedViewTest, IdentityIsStableUntilSomethingChanges)
{
    const auto a = session_->identity();
    const auto b = session_->identity();
    EXPECT_GT(a.generation, 0u);
    EXPECT_EQ(a.generation, b.generation);
    EXPECT_EQ(a.graph_source, "loaded");
    EXPECT_EQ(a.live_rows, session_->node_count());

    const auto p1 = session_->pin();
    const auto p2 = session_->pin();
    EXPECT_EQ(p1.get(), p2.get());  // one copy per generation
    EXPECT_EQ(p1->generation(), a.generation);

    (void)session_->graph().add_edge(0, 5, 0.3f, 2.0f, core::EdgeType::Hallucinated);
    const auto c = session_->identity();
    EXPECT_GT(c.generation, a.generation);
    EXPECT_NE(session_->pin().get(), p1.get());
}

TEST_F(PinnedViewTest, ResultsCarryTheGenerationTheyWereAdmittedAt)
{
    query::Executor ex(session_->executor_context());
    const uint64_t g0 = session_->identity().generation;
    const auto stats = ex.run("STATS");
    EXPECT_EQ(stats.generation, g0);
    EXPECT_NE(stats.format_json().find("\"generation\":" + std::to_string(g0) + ","),
              std::string::npos) << stats.format_json();

    // PREDICT reads g0 and inserts: its result names g0, the next read g1.
    const auto predict = ex.run("PREDICT threshold=0 max=3");
    ASSERT_TRUE(predict.success) << predict.message;
    EXPECT_EQ(predict.generation, g0);
    const auto after = ex.run("STATS");
    EXPECT_GT(after.generation, g0);

    // A cancelled operation publishes nothing, so the generation stays.
    std::stop_source stop;
    stop.request_stop();
    query::ExecutorContext ctx = session_->executor_context();
    ctx.stop = stop.get_token();
    query::Executor stopped(ctx);
    const uint64_t g1 = session_->identity().generation;
    EXPECT_FALSE(stopped.run("PREDICT threshold=0").success);
    EXPECT_FALSE(stopped.run("COMMUNITY").success);
    EXPECT_EQ(session_->identity().generation, g1);
}

TEST_F(PinnedViewTest, PinnedReadsSurviveEveryKindOfChange)
{
    auto view = session_->pin();
    const uint64_t pinned_gen = view->generation();
    const std::size_t edges = view->graph().num_edges();
    const std::vector<uint32_t> labels = view->communities();
    const std::string text0 = view->get_text(0);
    ASSERT_FALSE(text0.empty());
    const float* v = view->get_node_vector(3);
    ASSERT_NE(v, nullptr);
    const std::vector<float> vec3(v, v + kDim);
    const std::string edge_rows = run_pinned(*view, "SELECT * FROM edges");
    const std::string node_rows = run_pinned(*view, "SELECT * FROM nodes WHERE community = 0");

    // The owner changes everything a read could see.
    query::Executor owner(session_->executor_context());
    ASSERT_TRUE(owner.run("PREDICT threshold=0 max=5").success);
    ASSERT_TRUE(owner.run("COMMUNITY seed=3").success);
    (void)session_->graph().remove_edge(0, 1);
    ASSERT_TRUE(systems::delete_entity(*session_, 2).has_value());
    const std::vector<float> fresh(kDim, 0.25f);
    ASSERT_TRUE(session_->insert_node("a passage added later", fresh, true, "", false).has_value());
    ASSERT_GT(session_->identity().generation, pinned_gen);

    // The view answers exactly as before.
    EXPECT_EQ(view->generation(), pinned_gen);
    EXPECT_EQ(view->graph().num_edges(), edges);
    EXPECT_EQ(view->communities(), labels);
    EXPECT_EQ(view->get_text(0), text0);
    const float* again = view->get_node_vector(3);
    ASSERT_NE(again, nullptr);
    EXPECT_EQ(std::vector<float>(again, again + kDim), vec3);
    EXPECT_EQ(run_pinned(*view, "SELECT * FROM edges"), edge_rows);
    EXPECT_EQ(run_pinned(*view, "SELECT * FROM nodes WHERE community = 0"), node_rows);
    query::Executor ex(view->read_context());
    EXPECT_EQ(ex.run("STATS").generation, pinned_gen);
}

TEST_F(PinnedViewTest, PinnedMetadataKeepsThePinnedValues)
{
    // Review 7fea3c6 finding 05: a selection over a metadata field must
    // answer from the pinned generation's values.
    ASSERT_TRUE(systems::edit_meta(*session_, session_->entity_of(1), R"({"year":2019})")
                    .has_value());
    auto view = session_->pin();
    const std::string q = "SELECT * FROM nodes WHERE metadata[\"year\"] > 2020";
    const std::string before = run_pinned(*view, q);
    EXPECT_NE(before.find("0 node"), std::string::npos) << before;
    EXPECT_NE(run_pinned(*view, "SELECT * FROM nodes WHERE metadata[\"year\"] = 2019").find("1 node"),
              std::string::npos);

    ASSERT_TRUE(systems::edit_meta(*session_, session_->entity_of(1), R"({"year":2026})")
                    .has_value());
    // The live session sees the edit and a new generation ...
    query::Executor owner(session_->executor_context());
    EXPECT_NE(owner.run(q).format().find("1 node"), std::string::npos);
    EXPECT_GT(session_->identity().generation, view->generation());
    // ... the old pin answers exactly as before, and a new pin sees it.
    EXPECT_EQ(run_pinned(*view, q), before);
    EXPECT_NE(run_pinned(*session_->pin(), q).find("1 node"), std::string::npos);
}

TEST_F(PinnedViewTest, PinnedExecutorRefusesEveryEffect)
{
    auto view = session_->pin();
    query::Executor ex(view->read_context());
    for (const char* cql : {"PREDICT", "COMMUNITY", "HOMOLOGY", "MAPPER",
                            "EXPORT SELECT * FROM nodes INTO \"/tmp/never-written.csv\""}) {
        SCOPED_TRACE(cql);
        const auto r = ex.run(cql);
        EXPECT_FALSE(r.success);
        EXPECT_NE(r.message.find("not permitted"), std::string::npos) << r.message;
    }
    EXPECT_TRUE(ex.run("SELECT * FROM nodes").success);
    EXPECT_TRUE(ex.run("PATHFIND 0 TO 4").generation == view->generation());
    EXPECT_EQ(view->graph().num_edges(), session_->pin()->graph().num_edges());
}

TEST_F(PinnedViewTest, ContextOutlivesTheViewAndReadsStayConstantAcrossThreads)
{
    std::unique_ptr<query::Executor> reader;
    std::string expected;
    {
        auto view = session_->pin();
        reader = std::make_unique<query::Executor>(view->read_context());
        expected = reader->run("SELECT * FROM edges").format();
    }
    // The handle is gone; replace the session's cached view too.
    (void)session_->graph().add_edge(1, 7, 0.4f, 1.5f, core::EdgeType::Hallucinated);
    (void)session_->pin();

    std::atomic<bool> done{false};
    std::atomic<int> mismatches{0};
    std::thread t([&] {
        for (int i = 0; i < 200; ++i) {
            if (reader->run("SELECT * FROM edges").format() != expected) ++mismatches;
        }
        done = true;
    });
    // The owner keeps mutating its own graph meanwhile.
    for (uint32_t i = 0; !done.load(); i = (i + 1) % 8) {
        (void)session_->graph().add_edge(i, i + 8, 0.2f, 3.0f, core::EdgeType::Hallucinated);
        (void)session_->graph().remove_edge(i, i + 8);
    }
    t.join();
    EXPECT_EQ(mismatches.load(), 0);
}

TEST(GraphRevision, AssignmentNeverReusesARevision)
{
    core::Graph working(4);
    core::Graph committed(4);
    (void)committed.add_edge(0, 1);   // committed: revision 1, edge 0-1
    (void)working.add_edge(2, 3);     // working:   revision 1, edge 2-3
    const uint64_t before = committed.revision();
    committed = working;              // content changed
    EXPECT_GT(committed.revision(), before);
    EXPECT_GT(committed.revision(), working.revision());
    EXPECT_TRUE(committed.has_edge(2, 3));
    EXPECT_FALSE(committed.has_edge(0, 1));

    core::Graph moved(1);
    const uint64_t m0 = moved.revision();
    moved = std::move(working);
    EXPECT_GT(moved.revision(), m0);
    EXPECT_TRUE(moved.has_edge(2, 3));

    const core::Graph copy(committed);  // a copy keeps its source's revision
    EXPECT_EQ(copy.revision(), committed.revision());
}

TEST_F(PinnedViewTest, ResultsNameTheirArena)
{
    // Spec ID-04: a reference held outside the view is (arena identity,
    // generation, entity, incarnation). Results carry the first two.
    const std::string id = core::arena_id_hex(session_->arena().superblock());
    ASSERT_EQ(id.size(), 32u);
    query::Executor owner(session_->executor_context());
    const auto live = owner.run("SELECT * FROM nodes LIMIT 1");
    EXPECT_EQ(live.arena, id);
    EXPECT_NE(live.format_json().find("\"arena\":\"" + id + "\""), std::string::npos);
    query::Executor pinned(session_->pin()->read_context());
    EXPECT_EQ(pinned.run("SELECT * FROM nodes LIMIT 1").arena, id);

    // Another arena has another identity, even with the same rows.
    TempFile other(".aprn");
    {
        core::ArenaOptions opts;
        opts.path = other.path();
        opts.size_mb = 8;
        opts.entity_capacity = 64;
        core::HyperArena arena(opts);
        EXPECT_EQ(core::arena_id_hex(arena.superblock()).size(), 32u);
        EXPECT_NE(core::arena_id_hex(arena.superblock()), id);
    }

    // A legacy file (no identity) reads as unassigned read-only, and the
    // first writable open assigns one that then persists.
    session_.reset();
    {
        core::ArenaOptions opts;
        opts.path = arena_file_.path();
        opts.size_mb = 8;
        opts.create_if_missing = false;
        core::HyperArena raw(opts);
        std::memset(raw.superblock().arena_id, 0, sizeof(raw.superblock().arena_id));
        raw.flush();
    }
    ArenaSession::Options ro;
    ro.read_only = true;
    {
        auto legacy = ArenaSession::open(arena_file_.string(), ro);
        ASSERT_TRUE(legacy.has_value());
        query::Executor ex(legacy->executor_context());
        const auto r = ex.run("SELECT * FROM nodes LIMIT 1");
        EXPECT_TRUE(r.arena.empty());
        EXPECT_EQ(r.format_json().find("\"arena\""), std::string::npos);
    }
    session_ = ArenaSession::open(arena_file_.string(), ArenaSession::Options{});
    ASSERT_TRUE(session_.has_value());
    const std::string assigned = core::arena_id_hex(session_->arena().superblock());
    EXPECT_EQ(assigned.size(), 32u);
    EXPECT_NE(assigned, id);
    session_.reset();
    auto again = ArenaSession::open(arena_file_.string(), ro);
    ASSERT_TRUE(again.has_value());
    EXPECT_EQ(core::arena_id_hex(again->arena().superblock()), assigned);
    session_ = std::move(again);
}

// Operational signal aprn_pinned_bytes: the bytes of pinned copies still
// alive, so a consumer keeping an old view stays visible.
TEST_F(PinnedViewTest, PinnedBytesCountEveryLiveCopy)
{
    const uint64_t before = PinnedView::pinned_bytes_in_use();
    auto p1 = session_->pin();
    const uint64_t one = PinnedView::pinned_bytes_in_use() - before;
    EXPECT_GT(one, session_->graph().num_edges() * sizeof(core::HalfEdge));
    (void)session_->pin();  // the same generation: no new copy
    EXPECT_EQ(PinnedView::pinned_bytes_in_use(), before + one);
    // The session moves on; the old view, still held, stays counted.
    (void)session_->graph().add_edge(0, 5, 0.3f, 2.0f, core::EdgeType::Hallucinated);
    auto p2 = session_->pin();
    ASSERT_NE(p1.get(), p2.get());
    const uint64_t both = PinnedView::pinned_bytes_in_use();
    EXPECT_GT(both, before + one);
    EXPECT_NE(core::metrics_jsonl().find("\"metric\":\"aprn_pinned_bytes\",\"kind\":\"gauge\",\"labels\":{"
                                         "\"owner\":\"pinned_view\"},\"value\":" + std::to_string(both) + "}"),
              std::string::npos)
        << core::metrics_jsonl();
    // Released: counted out.
    p1.reset();
    EXPECT_EQ(PinnedView::pinned_bytes_in_use(), both - one);
}

TEST(PinnedViewData, AccountingIsOncePerCopy)
{
    const uint64_t before = PinnedView::pinned_bytes_in_use();
    {
        PinnedView::Data d;
        d.live.assign(100, 0);
        d.account();
        const uint64_t once = PinnedView::pinned_bytes_in_use() - before;
        EXPECT_EQ(once, d.bytes);
        EXPECT_GE(d.bytes, 100 * sizeof(EntityId));
        d.account();  // again: no change
        EXPECT_EQ(PinnedView::pinned_bytes_in_use() - before, once);
    }
    EXPECT_EQ(PinnedView::pinned_bytes_in_use(), before);
}

// T05 (review 6ae6cee §6): pin a view, then cancel. Cancelled operations, the
// owner's and the view's own, publish nothing: the view answers exactly as
// before, its executor still answers after a cancelled call, and pin()
// hands back the same view because the generation did not move.
TEST_F(PinnedViewTest, PinnedReadsSurviveCancellation)
{
    auto view = session_->pin();
    const uint64_t pinned_gen = view->generation();
    const std::size_t edges = view->graph().num_edges();
    const std::string edge_rows = run_pinned(*view, "SELECT * FROM edges");
    const std::string paths = run_pinned(*view, "PATHFIND 0 TO 5");

    std::stop_source stop;
    stop.request_stop();
    query::ExecutorContext owner_ctx = session_->executor_context();
    owner_ctx.stop = stop.get_token();
    query::Executor owner(owner_ctx);
    EXPECT_FALSE(owner.run("PREDICT threshold=0").success);
    EXPECT_FALSE(owner.run("COMMUNITY").success);
    EXPECT_EQ(session_->identity().generation, pinned_gen);
    EXPECT_EQ(session_->pin().get(), view.get()) << "nothing changed, so the same view";

    query::ExecutorContext view_ctx = view->read_context();
    view_ctx.stop = stop.get_token();
    query::Executor cancelled(view_ctx);
    EXPECT_FALSE(cancelled.run("PATHFIND 0 TO 5").success);

    // The owner then changes the graph for real; the view still answers.
    query::Executor live(session_->executor_context());
    ASSERT_TRUE(live.run("PREDICT threshold=0 max=5").success);
    ASSERT_GT(session_->identity().generation, pinned_gen);
    EXPECT_EQ(view->generation(), pinned_gen);
    EXPECT_EQ(view->graph().num_edges(), edges);
    EXPECT_EQ(run_pinned(*view, "SELECT * FROM edges"), edge_rows);
    EXPECT_EQ(run_pinned(*view, "PATHFIND 0 TO 5"), paths);
    query::Executor after(view->read_context());
    EXPECT_EQ(after.run("STATS").generation, pinned_gen);
}
