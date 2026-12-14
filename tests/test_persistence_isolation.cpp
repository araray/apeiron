// ============================================================================
// Apeiron — Persistence isolation (spec v1.1 T13, PRD-04, EVO-03)
// ============================================================================
//
// Contract under test: an operation commits only its declared effect.
//
//   - PREDICT changes the session's WORKING graph only (PATHFIND, since
//     wave 18, changes nothing at all); no later
//     durable operation may carry those changes onto disk.
//   - note / tag / metadata edits write their field and nothing else: the
//     reopened relation set equals the original exactly (field-exact
//     weight, length, conductivity, type).
//   - link / unlink / delete publish exactly their relation delta on top
//     of the committed set — never the working graph.
//   - LOAD / INSERT (adopt_ingest) rebuild from the committed set.
//   - Persisting the working graph remains possible, but only through the
//     explicit ArenaSession::persist_edges() call.
//   - The same holds at the CLI boundary: `aprn shell --write` running
//     PREDICT then UPDATE ... SET NOTE leaves no Hallucinated edge behind
//     (the reproduction from spec Part 02, Experiment D).
//
// Edges are compared as ENTITY pairs so the delete case (which shifts
// node ids) compares like with like.
// ============================================================================

#include "apeiron/Apeiron.hpp"

#include "test_helpers.hpp"

#include <gtest/gtest.h>

#include <cstdio>
#include <filesystem>
#include <fstream>
#include <functional>
#include <map>
#include <optional>
#include <string>
#include <sys/wait.h>
#include <tuple>
#include <vector>

using namespace apeiron;
using apeiron::test::TempFile;

namespace {

constexpr uint32_t kDim = 8;

struct EdgeFields {
    float weight;
    float length;
    float conductivity;
    bool operator==(const EdgeFields&) const = default;
};

/// (source entity, target entity, type) → fields, one entry per half-edge.
using EdgeMap = std::map<std::tuple<EntityId, EntityId, int>, EdgeFields>;

EdgeMap entity_edges(const ArenaSession& s, const core::Graph& g) {
    EdgeMap out;
    g.for_each_edge([&](uint32_t src, const core::HalfEdge& e) {
        out[{s.entity_of(src), s.entity_of(e.target),
             static_cast<int>(e.type)}] =
            EdgeFields{e.weight, e.length, e.conductivity};
    });
    return out;
}

std::size_t count_type(const EdgeMap& m, core::EdgeType t) {
    std::size_t n = 0;
    for (const auto& [k, v] : m) {
        if (std::get<2>(k) == static_cast<int>(t)) ++n;
    }
    return n;
}

/// Locate the aprn binary next to the test binary (build/bin/aprn).
std::filesystem::path aprn_binary() {
    std::error_code ec;
    const auto self = std::filesystem::read_symlink("/proc/self/exe", ec);
    if (ec) return {};
    const auto bin = self.parent_path() / "bin" / "aprn";
    return std::filesystem::exists(bin) ? bin : std::filesystem::path{};
}

/// Run `aprn <args>` through the shell; merged output + exit code.
std::pair<int, std::string> run_cli(const std::string& args) {
    const auto bin = aprn_binary();
    if (bin.empty()) return {-1, {}};
    const std::string cmd = "\"" + bin.string() + "\" " + args + " 2>&1";
    FILE* pipe = popen(cmd.c_str(), "r");
    if (pipe == nullptr) return {-1, {}};
    std::string out;
    char buf[4096];
    std::size_t n = 0;
    while ((n = std::fread(buf, 1, sizeof(buf), pipe)) > 0) {
        out.append(buf, n);
    }
    const int status = pclose(pipe);
    return {WIFEXITED(status) ? WEXITSTATUS(status) : -1, out};
}

} // namespace

// ---------------------------------------------------------------------------
// Fixture: an ingested arena with a persisted k-NN edge store
// ---------------------------------------------------------------------------

class PersistenceIsolationTest : public ::testing::Test {
protected:
    TempFile arena_file_;
    EdgeMap original_;   ///< Committed relations as first reopened.
    uint32_t n_ = 0;

    void SetUp() override {
        {
            core::ArenaOptions opts;
            opts.path = arena_file_.path();
            opts.size_mb = 8;
            opts.entity_capacity = 1024;
            core::HyperArena arena(opts);

            TempFile doc(".txt");
            {
                std::ofstream out(doc.path());
                for (int i = 0; i < 24; ++i) {
                    out << "This is sentence number " << i
                        << " in our test document. ";
                }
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
                arena,
                std::make_unique<systems::StubEmbeddingProvider>(kDim, 42),
                cfg);
            auto result = pipeline.ingest_file(doc.path());
            ASSERT_TRUE(result.has_value()) << result.error();
            n_ = result->entities_stored;
            ASSERT_GT(n_, 6u);
            auto saved = core::EdgeStore::save_graph(arena, pipeline.graph());
            ASSERT_TRUE(saved.ok) << saved.error;
            arena.flush();
        }
        auto ro = open_read_only();
        ASSERT_TRUE(ro.has_value());
        original_ = entity_edges(*ro, ro->graph());
        ASSERT_FALSE(original_.empty());
        ASSERT_EQ(count_type(original_, core::EdgeType::Hallucinated), 0u);
    }

    void TearDown() override {
        std::filesystem::remove(
            systems::provenance_log_path(arena_file_.path()));
    }

    std::optional<ArenaSession> open_writable() {
        return ArenaSession::open(arena_file_.string());
    }

    std::optional<ArenaSession> open_read_only() {
        ArenaSession::Options o;
        o.read_only = true;
        return ArenaSession::open(arena_file_.string(), o);
    }

    EdgeMap reopened_edges() {
        auto ro = open_read_only();
        EXPECT_TRUE(ro.has_value());
        return ro ? entity_edges(*ro, ro->graph()) : EdgeMap{};
    }

    /// Run PREDICT through the real executor and require that it actually
    /// inserted links into the working graph (otherwise the test proves
    /// nothing).
    static void predict(ArenaSession& s) {
        const auto before = s.graph().num_edges();
        query::Executor ex(s.executor_context());
        auto r = ex.run("PREDICT threshold=0.05");
        ASSERT_TRUE(r.success) << r.message;
        ASSERT_GT(s.graph().num_edges(), before)
            << "fixture produced no predictions";
    }
};

// ---- Field-only operations after PREDICT -----------------------------------

TEST_F(PersistenceIsolationTest, NoteAfterPredictCommitsOnlyTheNote) {
    {
        auto s = open_writable();
        ASSERT_TRUE(s.has_value());
        predict(*s);
        auto r = systems::add_note(*s, s->entity_of(0), "review");
        ASSERT_TRUE(r.has_value()) << r.error();
        // The working graph keeps its session-local predictions.
        EXPECT_GT(s->graph().num_edges(), s->committed_graph()->num_edges());
    }
    EXPECT_EQ(reopened_edges(), original_);
    auto ro = open_read_only();
    ASSERT_TRUE(ro.has_value());
    EXPECT_EQ(systems::get_notes(*ro, ro->entity_of(0)),
              std::vector<std::string>{"review"});
}

TEST_F(PersistenceIsolationTest, TagsAndMetadataAfterPredictCommitNoEdges) {
    {
        auto s = open_writable();
        ASSERT_TRUE(s.has_value());
        predict(*s);
        const std::vector<std::string> tags{"a", "b"};
        ASSERT_TRUE(systems::set_tags(*s, s->entity_of(1), tags).has_value());
        ASSERT_TRUE(
            systems::edit_meta(*s, s->entity_of(2), R"({"k":1})").has_value());
    }
    EXPECT_EQ(reopened_edges(), original_);
    auto ro = open_read_only();
    ASSERT_TRUE(ro.has_value());
    EXPECT_EQ(systems::get_tags(*ro, ro->entity_of(1)),
              (std::vector<std::string>{"a", "b"}));
    EXPECT_EQ(systems::read_meta(*ro, ro->entity_of(2)).value_or(""),
              R"({"k":1})");
}

TEST_F(PersistenceIsolationTest, RepeatedNotesNeverLeakPredictions) {
    {
        auto s = open_writable();
        ASSERT_TRUE(s.has_value());
        predict(*s);
        for (int i = 0; i < 3; ++i) {
            ASSERT_TRUE(systems::add_note(*s, s->entity_of(0),
                                          "retry " + std::to_string(i))
                            .has_value());
            // Further rounds may saturate the working graph (it can close
            // completely), so they need not insert anything.
            query::Executor ex(s->executor_context());
            ASSERT_TRUE(ex.run("PREDICT threshold=0.05").success);
        }
    }
    EXPECT_EQ(reopened_edges(), original_);
}

TEST_F(PersistenceIsolationTest, PathfindFlowStateIsNotCommittedByANote) {
    {
        auto s = open_writable();
        ASSERT_TRUE(s.has_value());
        query::Executor ex(s->executor_context());
        auto r = ex.run("PATHFIND 0 TO " + std::to_string(n_ - 1));
        ASSERT_TRUE(r.success) << r.message;
        // Since wave 18 the solver works on a private field: PATHFIND
        // leaves even the WORKING graph untouched (spec Part 11).
        EXPECT_EQ(entity_edges(*s, s->graph()), original_);
        ASSERT_TRUE(systems::add_note(*s, s->entity_of(0), "flow").has_value());
    }
    EXPECT_EQ(reopened_edges(), original_);
}

// ---- Relation operations publish only their declared delta -----------------

TEST_F(PersistenceIsolationTest, LinkAfterPredictCommitsOnlyTheLink) {
    EntityId a = 0, b = 0;
    {
        auto s = open_writable();
        ASSERT_TRUE(s.has_value());
        predict(*s);
        a = s->entity_of(0);
        b = s->entity_of(n_ - 1);
        ASSERT_TRUE(systems::link(*s, a, b, 0.5f).has_value());
    }
    auto expected = original_;
    // add_edge updates a same-target half-edge of another type in place;
    // mirror that on the expectation, else insert both directions.
    for (auto [u, v] : {std::pair{a, b}, std::pair{b, a}}) {
        bool updated = false;
        for (auto it = expected.begin(); it != expected.end(); ++it) {
            if (std::get<0>(it->first) == u && std::get<1>(it->first) == v) {
                expected.erase(it);
                updated = true;
                break;
            }
        }
        (void)updated;
        expected[{u, v, static_cast<int>(core::EdgeType::Manual)}] =
            EdgeFields{0.5f, 1.0f / 1.5f, 1.0f};
    }
    const auto got = reopened_edges();
    EXPECT_EQ(count_type(got, core::EdgeType::Hallucinated), 0u);
    EXPECT_EQ(got, expected);
}

TEST_F(PersistenceIsolationTest, UnlinkAfterPredictCommitsOnlyTheRemoval) {
    // Pick an existing committed pair.
    const auto first = original_.begin()->first;
    const EntityId a = std::get<0>(first), b = std::get<1>(first);
    {
        auto s = open_writable();
        ASSERT_TRUE(s.has_value());
        predict(*s);
        ASSERT_TRUE(systems::unlink(*s, a, b).has_value());
    }
    auto expected = original_;
    std::erase_if(expected, [&](const auto& kv) {
        const auto [u, v, t] = kv.first;
        return (u == a && v == b) || (u == b && v == a);
    });
    EXPECT_EQ(reopened_edges(), expected);
}

TEST_F(PersistenceIsolationTest, DeleteAfterPredictCommitsOnlyTheRetirement) {
    EntityId victim = 0;
    {
        auto s = open_writable();
        ASSERT_TRUE(s.has_value());
        predict(*s);
        victim = s->entity_of(1);
        ASSERT_TRUE(systems::delete_entity(*s, victim).has_value());
        // Both images were re-expressed in the shifted indexing.
        EXPECT_EQ(s->committed_graph()->num_nodes(), s->graph().num_nodes());
    }
    auto expected = original_;
    std::erase_if(expected, [&](const auto& kv) {
        return std::get<0>(kv.first) == victim ||
               std::get<1>(kv.first) == victim;
    });
    EXPECT_EQ(reopened_edges(), expected);
}

TEST_F(PersistenceIsolationTest, InsertNodeAfterPredictRebuildsFromCommitted) {
    {
        auto s = open_writable();
        ASSERT_TRUE(s.has_value());
        predict(*s);
        std::vector<float> vec(kDim, 0.25f);
        auto id = s->insert_node("a brand new passage", vec, true, "", false);
        ASSERT_TRUE(id.has_value()) << id.error();
        // The working graph restarted from the new committed state.
        EXPECT_EQ(entity_edges(*s, s->graph()),
                  entity_edges(*s, *s->committed_graph()));
    }
    const auto got = reopened_edges();
    EXPECT_EQ(count_type(got, core::EdgeType::Hallucinated), 0u);
    // Every original relation survives, keyed by entity.
    for (const auto& [k, v] : original_) {
        auto it = got.find(k);
        ASSERT_NE(it, got.end());
        EXPECT_EQ(it->second, v);
    }
    EXPECT_GT(got.size(), original_.size());  // new node gained k-NN edges
}

// ---- Explicit publication and read-only sessions ----------------------------

TEST_F(PersistenceIsolationTest, ExplicitPersistEdgesPublishesWorkingGraph) {
    std::size_t working = 0;
    {
        auto s = open_writable();
        ASSERT_TRUE(s.has_value());
        predict(*s);
        ASSERT_TRUE(s->persist_edges());
        s->arena().flush();
        working = s->graph().num_edges();
        EXPECT_EQ(s->committed_graph()->num_edges(), working);
    }
    const auto got = reopened_edges();
    EXPECT_EQ(got.size(), working);
    EXPECT_GT(count_type(got, core::EdgeType::Hallucinated), 0u);
}

TEST_F(PersistenceIsolationTest, ReadOnlySessionKeepsNoCommittedCopy) {
    auto ro = open_read_only();
    ASSERT_TRUE(ro.has_value());
    EXPECT_EQ(ro->committed_graph(), nullptr);
    EXPECT_FALSE(ro->persist_committed());
}

// ---- CLI boundary: the Part 02 Experiment D shell reproduction -------------

TEST_F(PersistenceIsolationTest, ShellPredictThenNoteLeavesNoHallucinatedEdge) {
    if (aprn_binary().empty()) {
        GTEST_SKIP() << "build/bin/aprn not found next to the test binary";
    }
    TempFile script(".cql");
    {
        std::ofstream out(script.path());
        out << "PREDICT threshold=0.05\n"
            << "STATS\n"
            << "UPDATE 0 SET NOTE \"review\"\n";
    }
    auto [rc, out] = run_cli("shell --write -f \"" + arena_file_.string() +
                             "\" < \"" + script.string() + "\"");
    ASSERT_EQ(rc, 0) << out;
    ASSERT_NE(out.find("Links inserted"), std::string::npos) << out;

    auto [rc2, stats] =
        run_cli("cql -f \"" + arena_file_.string() + "\" STATS");
    ASSERT_EQ(rc2, 0) << stats;
    EXPECT_NE(stats.find("Hallucinated:   0"), std::string::npos) << stats;
    EXPECT_EQ(reopened_edges(), original_);
}

// ---- One writer per arena (review 7fea3c6 finding 03; PRD-04, T13, T18) ----

TEST_F(PersistenceIsolationTest, SecondWriterIsRefusedAndNoAcknowledgedLinkIsLost) {
    const auto manual = static_cast<int>(core::EdgeType::Manual);
    ASSERT_EQ(original_.count({0, 7, manual}), 0u);
    ASSERT_EQ(original_.count({1, 7, manual}), 0u);
    {
        auto a = open_writable();
        ASSERT_TRUE(a.has_value());
        // B opens while A is live: refused with the cause, not a private copy.
        std::string why;
        auto b = ArenaSession::open(arena_file_.string(), {}, why);
        EXPECT_FALSE(b.has_value());
        EXPECT_NE(why.find("open for writing by another session"), std::string::npos) << why;
        // Readers are not blocked.
        EXPECT_TRUE(open_read_only().has_value());
        ASSERT_TRUE(systems::link(*a, 0, 7).has_value());
    }
    {   // A closed: B now owns the arena and starts from A's published state.
        auto b = open_writable();
        ASSERT_TRUE(b.has_value());
        ASSERT_TRUE(systems::link(*b, 1, 7).has_value());
    }
    const auto edges = reopened_edges();
    EXPECT_EQ(edges.count({0, 7, manual}), 1u) << "A's acknowledged link was lost";
    EXPECT_EQ(edges.count({1, 7, manual}), 1u);

    // Reverse order, after a "restart" (fresh opens).
    {
        auto b = open_writable();
        ASSERT_TRUE(b.has_value());
        EXPECT_FALSE(open_writable().has_value());
        ASSERT_TRUE(systems::link(*b, 2, 7).has_value());
    }
    {
        auto a = open_writable();
        ASSERT_TRUE(a.has_value());
        ASSERT_TRUE(systems::link(*a, 3, 7).has_value());
    }
    const auto after = reopened_edges();
    for (const EntityId src : {0u, 1u, 2u, 3u}) {
        EXPECT_EQ(after.count({src, 7, manual}), 1u) << src << "-7 lost";
    }
}

// ---- Removing only the manual overlay (review 7fea3c6 finding 07; GRA-04) --

TEST_F(PersistenceIsolationTest, CliUnlinkRemovesOnlyTheManualOverlay) {
    if (aprn_binary().empty()) {
        GTEST_SKIP() << "build/bin/aprn not found next to the test binary";
    }
    // A pair already joined by proximity, as in the review's reproduction.
    const auto first = original_.begin()->first;
    const EntityId a = std::get<0>(first), b = std::get<1>(first);
    const std::string arena = "\"" + arena_file_.string() + "\" ";
    const std::string pair = std::to_string(a) + " " + std::to_string(b);

    auto [rc1, out1] = run_cli("link " + arena + pair);
    ASSERT_EQ(rc1, 0) << out1;
    EXPECT_NE(reopened_edges(), original_);  // the manual link is visible
    auto [rc2, out2] = run_cli("unlink " + arena + pair);
    ASSERT_EQ(rc2, 0) << out2;
    EXPECT_EQ(reopened_edges(), original_) << out2;  // proximity arc recovered

    // The same through a CQL shell session (the session's unlink hook).
    TempFile script(".cql");
    {
        std::ofstream out(script.path());
        out << "LINK " << pair << "\nUNLINK " << pair << "\n";
    }
    auto [rc3, out3] = run_cli("shell --write -f " + arena + "< \"" + script.string() + "\"");
    ASSERT_EQ(rc3, 0) << out3;
    EXPECT_EQ(reopened_edges(), original_) << out3;

    // --all severs every relation on the pair.
    auto [rc4, out4] = run_cli("unlink " + arena + pair + " --all");
    ASSERT_EQ(rc4, 0) << out4;
    auto expected = original_;
    std::erase_if(expected, [&](const auto& kv) {
        const auto [u, v, t] = kv.first;
        return (u == a && v == b) || (u == b && v == a);
    });
    EXPECT_EQ(reopened_edges(), expected);
}

TEST_F(PersistenceIsolationTest, DeleteKeepsRelationsUnderAManualLink) {
    // Link over a proximity pair, delete an unrelated entity, then remove
    // the manual link: the proximity arc must still be there.
    const auto first = original_.begin()->first;
    const EntityId a = std::get<0>(first), b = std::get<1>(first);
    EntityId victim = 0;
    {
        auto s = open_writable();
        ASSERT_TRUE(s.has_value());
        ASSERT_TRUE(systems::link(*s, a, b, 0.5f).has_value());
        for (uint32_t node = s->graph().num_nodes(); node-- > 0;) {
            const EntityId e = s->entity_of(node);
            if (e != a && e != b) { victim = e; break; }
        }
        ASSERT_TRUE(systems::delete_entity(*s, victim).has_value());
        ASSERT_TRUE(systems::unlink_relation(*s, a, b,
                                             static_cast<uint8_t>(core::EdgeType::Manual))
                        .has_value());
    }
    auto expected = original_;
    std::erase_if(expected, [&](const auto& kv) {
        return std::get<0>(kv.first) == victim || std::get<1>(kv.first) == victim;
    });
    EXPECT_EQ(reopened_edges(), expected);
}

// ---- aprn recall --target --write stores an operating point (RET-02) -------

TEST_F(PersistenceIsolationTest, RecallWriteStoresTheChosenSearchWidth) {
    if (aprn_binary().empty()) {
        GTEST_SKIP() << "build/bin/aprn not found next to the test binary";
    }
    const std::string arena = "\"" + arena_file_.string() + "\"";
    uint16_t before = 0;
    {
        auto ro = open_read_only();
        ASSERT_TRUE(ro.has_value());
        before = ro->hnsw().ef_search();
    }
    ASSERT_NE(before, 777u);
    // A report without --write changes nothing.
    auto [rc0, out0] = run_cli("recall " + arena + " --ef 777 --target 0.5 --samples 0");
    ASSERT_EQ(rc0, 0) << out0;
    EXPECT_NE(out0.find("Operating point: ef 777"), std::string::npos) << out0;
    EXPECT_EQ(open_read_only()->hnsw().ef_search(), before);

    auto [rc, out] = run_cli("recall " + arena + " --ef 777 --target 0.5 --samples 0 --write --json");
    ASSERT_EQ(rc, 0) << out;
    EXPECT_NE(out.find("\"recommended_ef\":777"), std::string::npos) << out;
    EXPECT_NE(out.find("\"written\":true"), std::string::npos) << out;
    EXPECT_EQ(open_read_only()->hnsw().ef_search(), 777u);
    EXPECT_EQ(reopened_edges(), original_);  // nothing else changed

    // --write without --target is a usage error.
    auto [rc2, out2] = run_cli("recall " + arena + " --write");
    EXPECT_EQ(rc2, 1) << out2;
}
