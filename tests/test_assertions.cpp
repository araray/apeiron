// tests/test_assertions.cpp
// ============================================================================
// GRA-04: several assertions of one type on one pair, each with its own
// origin and fate (conformance review 7fea3c6, finding 07; S1 kept one
// relation per (pair, type) and deferred this to S2).
// ============================================================================

#include "apeiron/Apeiron.hpp"
#include "apeiron/core/GraphSnapshot.hpp"
#include "apeiron/systems/Assertions.hpp"
#include "apeiron/systems/Compact.hpp"

#include "test_helpers.hpp"

#include <gtest/gtest.h>

#include <filesystem>
#include <fstream>
#include <optional>
#include <string>

using namespace apeiron;
using apeiron::test::TempFile;

namespace {

constexpr uint32_t kDim = 8;

const core::HalfEdge* relation(const core::Graph& g, uint32_t u, uint32_t v, core::EdgeType t) {
    for (const auto& e : g.neighbors(u))
        if (e.target == v && e.type == t) return &e;
    for (const auto& e : g.suppressed(u, v))
        if (e.type == t) return &e;
    return nullptr;
}

// An entity's row in this graph. The links below take entities; the
// graph is read by row, and the two need not be equal.
std::optional<uint32_t> node_of(const core::Graph& g, EntityId e) {
    for (uint32_t n = 0; n < g.num_nodes(); ++n)
        if (g.node_entity(n) == e) return n;
    return std::nullopt;
}

const core::HalfEdge* relation(const core::Graph& g, EntityId a, EntityId b, core::EdgeType t) {
    const auto u = node_of(g, a), v = node_of(g, b);
    return u && v ? relation(g, *u, *v, t) : nullptr;
}

const core::HalfEdge* visible(const core::Graph& g, uint32_t u, uint32_t v) {
    for (const auto& e : g.neighbors(u))
        if (e.target == v) return &e;
    return nullptr;
}

const core::HalfEdge* visible(const core::Graph& g, EntityId a, EntityId b) {
    const auto u = node_of(g, a), v = node_of(g, b);
    return u && v ? visible(g, *u, *v) : nullptr;
}

void remove_companions(const std::filesystem::path& arena) {
    std::error_code ec;
    std::filesystem::remove(systems::provenance_log_path(arena), ec);
    std::filesystem::remove(systems::AssertionLedger::path_for(arena), ec);
    std::filesystem::remove(systems::lineage_path(arena), ec);
}

class AssertionTest : public ::testing::Test {
protected:
    TempFile arena_file_;
    uint32_t n_ = 0;

    void SetUp() override {
        core::ArenaOptions opts;
        opts.path = arena_file_.path();
        opts.size_mb = 8;
        opts.entity_capacity = 1024;
        core::HyperArena arena(opts);
        TempFile doc(".txt");
        {
            std::ofstream out(doc.path());
            for (int i = 0; i < 20; ++i) out << "This is sentence number " << i << " in our test document. ";
        }
        systems::IngestConfig cfg;
        cfg.chunk.chunk_size = 128;
        cfg.chunk.chunk_overlap = 16;
        cfg.chunk.min_chunk_len = 16;
        cfg.build_graph = true;
        cfg.graph_k = 3;
        cfg.hnsw.dim = kDim;
        systems::IngestPipeline pipeline(
            arena, std::make_unique<systems::StubEmbeddingProvider>(kDim, 42), cfg);
        auto result = pipeline.ingest_file(doc.path());
        ASSERT_TRUE(result.has_value()) << result.error();
        n_ = result->entities_stored;
        ASSERT_GT(n_, 5u);
        auto saved = core::EdgeStore::save_graph(arena, pipeline.graph());
        ASSERT_TRUE(saved.ok) << saved.error;
        arena.flush();
    }

    void TearDown() override { remove_companions(arena_file_.path()); }

    std::optional<ArenaSession> open_writable() { return ArenaSession::open(arena_file_.string()); }

    std::optional<ArenaSession> open_read_only() {
        ArenaSession::Options o;
        o.read_only = true;
        return ArenaSession::open(arena_file_.string(), o);
    }

    /// A pair with an HNSW relation and no other.
    std::pair<EntityId, EntityId> hnsw_pair(ArenaSession& s) {
        const auto& g = *s.committed_graph();
        for (uint32_t u = 0; u < g.num_nodes(); ++u)
            for (const auto& e : g.neighbors(u))
                if (e.type == core::EdgeType::HNSW && e.target > u) return {g.node_entity(u), g.node_entity(e.target)};
        return {0, 0};
    }

    /// A pair with no relation at all.
    std::pair<EntityId, EntityId> empty_pair(ArenaSession& s) {
        const auto& g = *s.committed_graph();
        for (uint32_t u = 0; u < g.num_nodes(); ++u)
            for (uint32_t v = u + 1; v < g.num_nodes(); ++v)
                if (!visible(g, u, v) && !visible(g, v, u)) return {g.node_entity(u), g.node_entity(v)};
        return {0, 0};
    }
};

}  // namespace

TEST_F(AssertionTest, TwoAssertionsOnOnePairAreWithdrawnIndependently) {
    EntityId a = 0, b = 0;
    {
        auto s = open_writable();
        ASSERT_TRUE(s);
        std::tie(a, b) = empty_pair(*s);
        ASSERT_NE(a, b);
        systems::AssertOptions alice;
        alice.actor = "alice";
        alice.rationale = "same field site";
        systems::AssertOptions bob;
        bob.actor = "bob";
        bob.rationale = "cited together";
        ASSERT_TRUE(systems::link(*s, a, b, 0.5f, alice));
        ASSERT_TRUE(systems::link(*s, a, b, 0.9f, bob));
        // One relation, at the maximum weight of its assertions.
        const auto* r = relation(*s->committed_graph(), a, b, core::EdgeType::Manual);
        ASSERT_NE(r, nullptr);
        EXPECT_FLOAT_EQ(r->weight, 0.9f);
    }
    // Reopen: the ledger and the store agree.
    {
        auto s = open_writable();
        ASSERT_TRUE(s);
        auto rep = systems::relations_between(*s, a, b);
        ASSERT_TRUE(rep) << rep.error();
        ASSERT_EQ(rep->relations.size(), 1u);
        EXPECT_EQ(rep->relations[0].assertions, (std::vector<uint64_t>{1, 2}));
        EXPECT_TRUE(rep->issues.empty());
        ASSERT_EQ(rep->history.size(), 2u);
        EXPECT_EQ(rep->history[0].actor, "alice");
        EXPECT_EQ(rep->history[1].rationale, "cited together");

        // Withdraw bob's: alice's keeps the relation, at her weight.
        auto w = systems::unlink_assertion(*s, 2, "retracted", "bob");
        ASSERT_TRUE(w) << w.error();
        EXPECT_NE(w->find("stays, supported by assertion(s) 1"), std::string::npos) << *w;
        const auto* r = relation(*s->committed_graph(), a, b, core::EdgeType::Manual);
        ASSERT_NE(r, nullptr);
        EXPECT_FLOAT_EQ(r->weight, 0.5f);
        // Withdrawing it again is refused and changes nothing.
        EXPECT_FALSE(systems::unlink_assertion(*s, 2));
        // The last one removes the relation.
        ASSERT_TRUE(systems::unlink_assertion(*s, 1));
        EXPECT_EQ(relation(*s->committed_graph(), a, b, core::EdgeType::Manual), nullptr);
        EXPECT_EQ(relation(*s->committed_graph(), b, a, core::EdgeType::Manual), nullptr);
    }
    auto s = open_read_only();
    ASSERT_TRUE(s);
    EXPECT_EQ(relation(s->graph(), a, b, core::EdgeType::Manual), nullptr);
    auto led = systems::load_assertions(*s);
    ASSERT_TRUE(led);
    EXPECT_EQ(led->find(2)->state, systems::AssertionState::Withdrawn);
    EXPECT_EQ(led->find(2)->end_reason, "retracted");
    EXPECT_EQ(led->active_count(), 0u);
}

TEST_F(AssertionTest, CuratedLinkAndProximityEdgeAreIndependentlyRemovable) {
    auto s = open_writable();
    ASSERT_TRUE(s);
    const auto [a, b] = hnsw_pair(*s);
    ASSERT_NE(a, b);
    auto l = systems::link(*s, a, b, 0.8f);
    ASSERT_TRUE(l) << l.error();
    // The manual link is visible, the proximity edge suppressed beneath it.
    ASSERT_EQ(visible(*s->committed_graph(), a, b)->type, core::EdgeType::Manual);
    // The proximity edge has no recorded origin; the link has assertion 1.
    auto rep = systems::relations_between(*s, a, b);
    ASSERT_TRUE(rep);
    ASSERT_EQ(rep->relations.size(), 2u);
    EXPECT_EQ(rep->relations[0].type, core::EdgeType::Manual);
    EXPECT_EQ(rep->relations[0].assertions, std::vector<uint64_t>{1});
    EXPECT_EQ(rep->relations[1].type, core::EdgeType::HNSW);
    EXPECT_TRUE(rep->relations[1].unrecorded);

    ASSERT_TRUE(systems::unlink_assertion(*s, 1));
    const auto* v = visible(*s->committed_graph(), a, b);
    ASSERT_NE(v, nullptr);
    EXPECT_EQ(v->type, core::EdgeType::HNSW);
}

TEST_F(AssertionTest, AnUnrecordedRelationIsNotRemovedByWithdrawingALaterLink) {
    // A relation that predates the ledger gets a placeholder whose origin
    // is "unrecorded" — never one invented from the winning type.
    auto s = open_writable();
    ASSERT_TRUE(s);
    const auto [a, b] = hnsw_pair(*s);
    ASSERT_NE(a, b);
    const float old_w = relation(*s->committed_graph(), a, b, core::EdgeType::HNSW)->weight;
    auto l = systems::link_typed(*s, a, b, 0.01f, static_cast<uint8_t>(core::EdgeType::HNSW));
    ASSERT_TRUE(l) << l.error();
    EXPECT_NE(l->find("as assertion 2"), std::string::npos) << *l;
    auto led = systems::load_assertions(*s);
    ASSERT_TRUE(led);
    ASSERT_EQ(led->all().size(), 2u);
    EXPECT_FALSE(led->find(1)->recorded);
    EXPECT_FLOAT_EQ(led->find(1)->weight, old_w);
    EXPECT_TRUE(led->find(2)->recorded);
    // The weight stays the maximum (the old one).
    EXPECT_FLOAT_EQ(relation(*s->committed_graph(), a, b, core::EdgeType::HNSW)->weight, old_w);
    ASSERT_TRUE(systems::unlink_assertion(*s, 2));
    EXPECT_NE(relation(*s->committed_graph(), a, b, core::EdgeType::HNSW), nullptr);
}

TEST_F(AssertionTest, UnlinkByTypeAndAllWithdrawEveryMatchingAssertion) {
    auto s = open_writable();
    ASSERT_TRUE(s);
    const auto [a, b] = empty_pair(*s);
    ASSERT_TRUE(systems::link(*s, a, b, 0.5f));
    ASSERT_TRUE(systems::link(*s, b, a, 0.6f));  // the reverse order is the same relation
    ASSERT_TRUE(systems::link_typed(*s, a, b, 0.4f, static_cast<uint8_t>(core::EdgeType::Original)));
    auto r = systems::unlink_relation(*s, a, b, static_cast<uint8_t>(core::EdgeType::Manual));
    ASSERT_TRUE(r) << r.error();
    EXPECT_NE(r->find("withdrew assertion(s) 1,2"), std::string::npos) << *r;
    EXPECT_NE(relation(*s->committed_graph(), a, b, core::EdgeType::Original), nullptr);
    auto all = systems::unlink(*s, a, b);
    ASSERT_TRUE(all);
    EXPECT_NE(all->find("withdrew assertion(s) 3"), std::string::npos) << *all;
    auto led = systems::load_assertions(*s);
    ASSERT_TRUE(led);
    EXPECT_EQ(led->active_count(), 0u);
}

TEST_F(AssertionTest, DeleteRetiresTheRowsAssertionsAndARecycledIdInheritsNone) {
    auto s = open_writable();
    ASSERT_TRUE(s);
    const auto [a, b] = empty_pair(*s);
    ASSERT_TRUE(systems::link(*s, a, b, 0.5f));
    ASSERT_TRUE(systems::delete_entity(*s, b));
    auto led = systems::load_assertions(*s);
    ASSERT_TRUE(led);
    EXPECT_EQ(led->find(1)->state, systems::AssertionState::Retired);
    EXPECT_EQ(led->find(1)->end_reason, "entity deleted");
    // A recycled id is a new row: no assertion of the old one attaches.
    auto id = s->insert_node("a fresh row in the old slot", {}, false, "", false);
    ASSERT_TRUE(id) << id.error();
    if (*id == b) {
        auto rep = systems::relations_between(*s, a, b);
        ASSERT_TRUE(rep);
        for (const auto& r : rep->relations) EXPECT_TRUE(r.assertions.empty());
    }
}

TEST_F(AssertionTest, AForeignOrDamagedLedgerIsRefusedAndNothingChanges) {
    const auto path = systems::AssertionLedger::path_for(arena_file_.path());
    {
        std::ofstream out(path);
        out << R"({"kind":"header","format":"aprn/assertions/1","arena":"00112233445566778899aabbccddeeff"})"
            << "\n";
    }
    auto s = open_writable();
    ASSERT_TRUE(s);
    const auto [a, b] = empty_pair(*s);
    auto r = systems::link(*s, a, b, 0.5f);
    ASSERT_FALSE(r);
    EXPECT_NE(r.error().find("bound to arena"), std::string::npos) << r.error();
    EXPECT_EQ(relation(*s->committed_graph(), a, b, core::EdgeType::Manual), nullptr);
    {
        std::ofstream out(path, std::ios::trunc);
        out << "{not json\n";
    }
    EXPECT_FALSE(systems::link(*s, a, b, 0.5f));
    EXPECT_EQ(relation(*s->committed_graph(), a, b, core::EdgeType::Manual), nullptr);
}

TEST_F(AssertionTest, CheckReportsAnAssertionWhoseRelationNeverReachedTheStore) {
    // The crash window between appending an assertion and publishing it.
    auto s = open_writable();
    ASSERT_TRUE(s);
    const auto [a, b] = empty_pair(*s);
    auto led = systems::load_assertions(*s);
    ASSERT_TRUE(led);
    systems::Assertion x;
    x.src = a;
    x.dst = b;
    x.weight = 0.5f;
    x.actor = "test";
    ASSERT_TRUE(led->record(x));
    auto rep = systems::relations_between(*s, a, b);
    ASSERT_TRUE(rep);
    ASSERT_EQ(rep->issues.size(), 1u);
    EXPECT_EQ(rep->issues[0].kind, "unmaterialized");
}

TEST_F(AssertionTest, ReweightRecordsANewVersionOfEachSupportingAssertion) {
    auto s = open_writable();
    ASSERT_TRUE(s);
    const auto [a, b] = empty_pair(*s);
    ASSERT_TRUE(systems::link(*s, a, b, 0.5f));
    ASSERT_TRUE(systems::link(*s, a, b, 0.7f));
    ASSERT_TRUE(systems::set_relation_weight(*s, a, b, static_cast<uint8_t>(core::EdgeType::Manual), 0.3f));
    auto led = systems::load_assertions(*s);
    ASSERT_TRUE(led);
    EXPECT_FLOAT_EQ(led->find(1)->weight, 0.3f);
    EXPECT_EQ(led->find(2)->revisions, 1u);
    // Withdrawing one keeps the edited weight (both carry it).
    ASSERT_TRUE(systems::unlink_assertion(*s, 1));
    EXPECT_FLOAT_EQ(relation(*s->committed_graph(), a, b, core::EdgeType::Manual)->weight, 0.3f);
}

TEST_F(AssertionTest, CqlWithdrawsOneAssertionAndTheEdgesTableNamesContributors) {
    EntityId a = 0, b = 0;
    {
        auto s = open_writable();
        ASSERT_TRUE(s);
        std::tie(a, b) = empty_pair(*s);
        ASSERT_TRUE(systems::link(*s, a, b, 0.5f));
        ASSERT_TRUE(systems::link(*s, a, b, 0.6f));
    }
    {
        // Read-only: the column is there, the withdrawal is refused.
        auto s = open_read_only();
        ASSERT_TRUE(s);
        query::Executor ex(s->executor_context());
        auto res = ex.run("SELECT * FROM edges WHERE type = \"Manual\"");
        ASSERT_TRUE(res.success) << res.message;
        const auto& rows = std::get<std::vector<query::EdgeRow>>(res.data);
        ASSERT_EQ(rows.size(), 1u);
        EXPECT_EQ(rows[0].assertions, "1,2");
        EXPECT_FALSE(ex.run("UNLINK ASSERTION 1").success);
    }
    auto s = open_writable();
    ASSERT_TRUE(s);
    auto& ctx = s->executor_context();
    ctx.unlink_assertion = [&](uint64_t id) -> query::ExecutorContext::MutationResult {
        return systems::unlink_assertion(*s, id, "", "cql");
    };
    query::Executor ex(ctx);
    auto res = ex.run("UNLINK ASSERTION 2");
    ASSERT_TRUE(res.success) << res.message;
    auto sel = ex.run("SELECT * FROM edges WHERE type = \"Manual\"");
    ASSERT_TRUE(sel.success);
    EXPECT_EQ(std::get<std::vector<query::EdgeRow>>(sel.data).at(0).assertions, "1");
    EXPECT_FALSE(ex.run("UNLINK ASSERTION 0").success);
    EXPECT_FALSE(ex.run("UNLINK ASSERTION -1").success);
    EXPECT_FALSE(ex.run("UNLINK ASSERTION 99").success);
}

TEST_F(AssertionTest, SnapshotReportsTheAssertionsItCollapses) {
    {
        auto s = open_writable();
        ASSERT_TRUE(s);
        const auto [a, b] = empty_pair(*s);
        ASSERT_TRUE(systems::link(*s, a, b, 0.5f));
        ASSERT_TRUE(systems::link(*s, a, b, 0.6f));
        ASSERT_TRUE(systems::link(*s, a, b, 0.7f));
    }
    auto s = open_read_only();
    ASSERT_TRUE(s);
    const auto snap = core::GraphSnapshot::from_session(*s, false, false, false);
    ASSERT_TRUE(snap.assertions_known);
    EXPECT_EQ(snap.assertions_active, 3u);
    EXPECT_EQ(snap.assertions_collapsed, 2u);
    TempFile out(".json");
    snap.write_json(out.path());
    auto back = core::GraphSnapshot::read_json(out.path());
    ASSERT_TRUE(back) << back.error();
    EXPECT_TRUE(back->assertions_known);
    EXPECT_EQ(back->assertions_collapsed, 2u);
    TempFile mp(".msgpack");
    snap.write_msgpack(mp.path());
    auto back2 = core::GraphSnapshot::read_msgpack(mp.path());
    ASSERT_TRUE(back2) << back2.error();
    EXPECT_EQ(back2->assertions_active, 3u);
}

TEST_F(AssertionTest, CompactionCarriesAssertionsWithTheirOrigins) {
    EntityId a = 0, b = 0;
    {
        auto s = open_writable();
        ASSERT_TRUE(s);
        std::tie(a, b) = empty_pair(*s);
        systems::AssertOptions alice;
        alice.actor = "alice";
        alice.rationale = "kept";
        ASSERT_TRUE(systems::link(*s, a, b, 0.5f, alice));
        ASSERT_TRUE(systems::link(*s, a, b, 0.6f));
        ASSERT_TRUE(systems::unlink_assertion(*s, 2, "second thoughts"));
        // A gap below both endpoints so the ids shift.
        const EntityId gap = std::min(a, b) == 0 ? n_ - 1 : 0;
        ASSERT_TRUE(systems::delete_entity(*s, gap));
    }
    TempFile dst(".aprn");
    std::filesystem::remove(dst.path());
    systems::IngestConfig cfg;
    auto rep = systems::compact_arena(arena_file_.path(), dst.path(), cfg);
    ASSERT_TRUE(rep) << rep.error();
    EXPECT_EQ(rep->assertions_copied, 2u);
    ArenaSession::Options o;
    o.read_only = true;
    auto out = ArenaSession::open(dst.string(), o);
    ASSERT_TRUE(out);
    auto led = systems::load_assertions(*out);
    ASSERT_TRUE(led) << led.error();
    ASSERT_EQ(led->all().size(), 2u);
    EXPECT_EQ(led->find(1)->actor, "alice");
    EXPECT_EQ(led->find(1)->rationale, "kept");
    EXPECT_EQ(led->find(2)->state, systems::AssertionState::Withdrawn);
    // The active one names the moved rows and its relation is present.
    const EntityId na = led->find(1)->src, nb = led->find(1)->dst;
    EXPECT_NE(relation(out->graph(), na, nb, core::EdgeType::Manual), nullptr);
    auto issues = led->check(out->graph(), systems::session_incarnations(*out),
                             [&](EntityId e) { return out->node_of(e); });
    EXPECT_TRUE(issues.empty());
    remove_companions(dst.path());
    std::filesystem::remove(systems::compact_map_path(dst.path()));
}

TEST_F(AssertionTest, TheRelationWeightIsTheMaximumOfTheAssertionsLeft) {
    auto s = open_writable();
    ASSERT_TRUE(s);
    const auto [a, b] = empty_pair(*s);
    ASSERT_TRUE(systems::link(*s, a, b, 0.5f));
    ASSERT_TRUE(systems::link(*s, a, b, 0.9f));
    ASSERT_TRUE(systems::link(*s, a, b, 0.7f));
    EXPECT_FLOAT_EQ(relation(*s->committed_graph(), a, b, core::EdgeType::Manual)->weight, 0.9f);
    ASSERT_TRUE(systems::unlink_assertion(*s, 3));  // 0.5 and 0.9 remain
    EXPECT_FLOAT_EQ(relation(*s->committed_graph(), a, b, core::EdgeType::Manual)->weight, 0.9f);
    ASSERT_TRUE(systems::unlink_assertion(*s, 2));  // 0.5 remains
    EXPECT_FLOAT_EQ(relation(*s->committed_graph(), a, b, core::EdgeType::Manual)->weight, 0.5f);
    EXPECT_FLOAT_EQ(relation(*s->committed_graph(), b, a, core::EdgeType::Manual)->weight, 0.5f);
}

TEST_F(AssertionTest, AnAssertionAboutAnEarlierRowNeverAttachesToTheCurrentOne) {
    // The ledger names (entity, incarnation): an assertion recorded for an
    // earlier row with this id is not a contributor and is reported stale.
    auto s = open_writable();
    ASSERT_TRUE(s);
    const auto [a, b] = empty_pair(*s);
    ASSERT_TRUE(systems::link(*s, a, b, 0.5f));
    auto led = systems::load_assertions(*s);
    ASSERT_TRUE(led);
    systems::Assertion old;
    old.src = a;
    old.dst = b;
    old.dst_inc = 7;  // not b's current incarnation
    old.weight = 0.9f;
    ASSERT_TRUE(led->record(old));
    const auto inc = systems::session_incarnations(*s);
    const auto act = led->active(a, b, core::EdgeType::Manual, inc);
    ASSERT_EQ(act.size(), 1u);
    EXPECT_EQ(act[0]->id, 1u);
    auto rep = systems::relations_between(*s, a, b);
    ASSERT_TRUE(rep);
    ASSERT_EQ(rep->issues.size(), 1u);
    EXPECT_EQ(rep->issues[0].kind, "stale-endpoint");
    EXPECT_EQ(rep->relations.at(0).assertions, std::vector<uint64_t>{1});
    // Withdrawing it retires it and leaves the relation alone.
    auto w = systems::unlink_assertion(*s, 2);
    ASSERT_TRUE(w) << w.error();
    EXPECT_NE(w->find("retired"), std::string::npos) << *w;
    EXPECT_FLOAT_EQ(relation(*s->committed_graph(), a, b, core::EdgeType::Manual)->weight, 0.5f);
}
