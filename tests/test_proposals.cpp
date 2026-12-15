// tests/test_proposals.cpp
// ============================================================================
// Part 10: proposal sets (P), review decisions (A), roots, lineage and the
// EVO-02 budget (T03).
// ============================================================================

#include "apeiron/Apeiron.hpp"
#include "apeiron/query/Executor.hpp"
#include "apeiron/systems/Assertions.hpp"
#include "apeiron/systems/Compact.hpp"
#include "apeiron/systems/Curation.hpp"
#include "apeiron/systems/Proposals.hpp"

#include "test_helpers.hpp"

#include <gtest/gtest.h>

#include <filesystem>
#include <fstream>
#include <optional>
#include <sstream>
#include <string>

using namespace apeiron;
using namespace apeiron::systems;
using apeiron::test::TempFile;

namespace {

constexpr uint32_t kDim = 8;

class ProposalTest : public ::testing::Test {
protected:
    TempFile arena_file_;
    uint32_t n_ = 0;
    std::vector<EntityId> ent_;   ///< node → entity

    /// Committed evidence: a diamond 0,1 – 2,3 and a wedge 4–5–6.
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
        IngestConfig cfg;
        cfg.chunk.chunk_size = 128;
        cfg.chunk.chunk_overlap = 16;
        cfg.chunk.min_chunk_len = 16;
        cfg.build_graph = true;
        cfg.graph_k = 3;
        cfg.hnsw.dim = kDim;
        IngestPipeline pipeline(arena, std::make_unique<StubEmbeddingProvider>(kDim, 42), cfg);
        auto result = pipeline.ingest_file(doc.path());
        ASSERT_TRUE(result.has_value()) << result.error();
        n_ = result->entities_stored;
        ASSERT_GE(n_, 8u);
        core::Graph g = pipeline.graph();
        g.clear_edges();
        for (auto [a, b] : {std::pair{0u, 2u}, {0u, 3u}, {1u, 2u}, {1u, 3u}, {4u, 5u}, {5u, 6u}})
            g.add_edge(a, b, 1.0f, 1.0f, core::EdgeType::Original);
        for (uint32_t i = 0; i < n_; ++i) ent_.push_back(g.node_entity(i));
        auto saved = core::EdgeStore::save_graph(arena, g);
        ASSERT_TRUE(saved.ok) << saved.error;
        arena.flush();
    }

    void TearDown() override {
        std::error_code ec;
        std::filesystem::remove(ProposalStore::path_for(arena_file_.path()), ec);
        std::filesystem::remove(AssertionLedger::path_for(arena_file_.path()), ec);
        std::filesystem::remove(provenance_log_path(arena_file_.path()), ec);
    }

    std::optional<ArenaSession> open(bool read_only = true) {
        ArenaSession::Options o;
        o.read_only = read_only;
        return ArenaSession::open(arena_file_.string(), o);
    }

    ProposeOptions ch3() const {
        ProposeOptions o;
        o.score.method = LinkMethod::Ch3L2;
        o.score.max = 10;
        o.actor = "test";
        return o;
    }

    /// The proposal for an entity pair in a set, or null.
    static const Proposal* about(const ProposalSet& set, EntityId a, EntityId b) {
        for (const auto& p : set.proposals)
            if ((p.a.entity == a && p.b.entity == b) || (p.a.entity == b && p.b.entity == a)) return &p;
        return nullptr;
    }

    std::size_t lines() const {
        std::ifstream in(ProposalStore::path_for(arena_file_.path()));
        std::size_t n = 0;
        for (std::string l; std::getline(in, l);) n += !l.empty();
        return n;
    }

    ProposalStore::Transition to(ProposalState s, std::string reason = {}) const {
        ProposalStore::Transition t;
        t.to = s;
        t.actor = "reviewer";
        t.rationale = std::move(reason);
        return t;
    }

    /// Accept the diamond proposal (0,1); returns its id.
    std::string accept_diamond(ArenaSession& s) {
        auto rep = propose(s, ch3());
        EXPECT_TRUE(rep.has_value()) << rep.error();
        const Proposal* p = about(*rep->set, ent_[0], ent_[1]);
        EXPECT_NE(p, nullptr);
        const std::string id = p->id;
        EXPECT_TRUE(review(s, id, to(ProposalState::InReview)).has_value());
        auto acc = review(s, id, to(ProposalState::Accepted, "bridges the two readings"));
        EXPECT_TRUE(acc.has_value()) << acc.error();
        return id;
    }
};

}  // namespace

// ---- P: immutable sets --------------------------------------------------------

TEST_F(ProposalTest, AProposalSetIsRecordedOnceAndChangesNoRelation) {
    auto s = open();
    ASSERT_TRUE(s);
    const auto arcs = s->graph().num_edges();
    auto first = propose(*s, ch3());
    ASSERT_TRUE(first.has_value()) << first.error();
    EXPECT_FALSE(first->existed);
    EXPECT_EQ(first->set_id.rfind("pset:", 0), 0u);
    const Proposal* p = about(*first->set, ent_[0], ent_[1]);
    ASSERT_NE(p, nullptr);
    EXPECT_DOUBLE_EQ(p->score, 2.0);
    EXPECT_EQ(p->paths, 2u);
    ASSERT_FALSE(p->witnesses.empty());
    EXPECT_EQ(p->witnesses[0].size(), 3u);
    EXPECT_EQ(p->state, ProposalState::Proposed);
    EXPECT_EQ(s->graph().num_edges(), arcs);
    const std::size_t after_first = lines();

    // The same request over the same evidence names the same set, a
    // hundred times over, and writes nothing more.
    for (int i = 0; i < 100; ++i) {
        auto again = propose(*s, ch3());
        ASSERT_TRUE(again.has_value());
        EXPECT_TRUE(again->existed);
        EXPECT_EQ(again->set_id, first->set_id);
    }
    EXPECT_EQ(lines(), after_first);
    // A different request is a different set.
    ProposeOptions other = ch3();
    other.score.method = LinkMethod::CommonNeighbors;
    auto cn = propose(*s, other);
    ASSERT_TRUE(cn.has_value());
    EXPECT_NE(cn->set_id, first->set_id);
    // An undecided proposal of the pair in another set is no prior decision.
    const Proposal* undecided = about(*cn->set, ent_[0], ent_[1]);
    ASSERT_NE(undecided, nullptr);
    EXPECT_TRUE(undecided->prior.empty());
}

TEST_F(ProposalTest, TheSetReadsOnlyCommittedEvidence) {
    auto s = open(false);
    ASSERT_TRUE(s);
    auto before = propose(*s, ch3());
    ASSERT_TRUE(before.has_value());
    // A session prediction adds Hallucinated arcs to the working graph;
    // the next proposal set reads the same evidence and is the same set.
    ASSERT_TRUE(query::Executor(s->executor_context()).run("PREDICT method=ch3_l2_v1 max=5").success);
    auto after = propose(*s, ch3());
    ASSERT_TRUE(after.has_value());
    EXPECT_EQ(after->set_id, before->set_id);
    EXPECT_EQ(after->set->projection, before->set->projection);
}

TEST_F(ProposalTest, ADamagedOrForeignStoreIsRefused) {
    {
        auto s = open();
        ASSERT_TRUE(propose(*s, ch3()).has_value());
    }
    const auto path = ProposalStore::path_for(arena_file_.path());
    std::stringstream text;
    text << std::ifstream(path).rdbuf();
    std::string body = text.str();
    // Tamper with a recorded score: the set no longer matches its digest.
    const auto at = body.find("\"score\":2");
    ASSERT_NE(at, std::string::npos);
    std::string tampered = body;
    tampered.replace(at, 9, "\"score\":3");
    std::ofstream(path, std::ios::trunc) << tampered;
    auto s = open();
    auto bad = load_proposals(*s);
    ASSERT_FALSE(bad.has_value());
    EXPECT_NE(bad.error().find("digest"), std::string::npos);
    EXPECT_FALSE(propose(*s, ch3()).has_value());
    // A rank out of order (ranks are not in the digest; ids are).
    std::string reranked = body;
    const auto rank_at = reranked.find("\"rank\":1,");
    ASSERT_NE(rank_at, std::string::npos);
    reranked.replace(rank_at, 9, "\"rank\":7,");
    std::ofstream(path, std::ios::trunc) << reranked;
    auto rr = load_proposals(*s);
    ASSERT_FALSE(rr.has_value());
    EXPECT_NE(rr.error().find("ranks"), std::string::npos);
    // A decision line replayed twice.
    std::ofstream(path, std::ios::trunc) << body;
    {
        auto t = to(ProposalState::InReview);
        ASSERT_TRUE(review(*s, load_proposals(*s)->sets()[0].proposals[0].id, t).has_value());
    }
    std::stringstream with_decision;
    with_decision << std::ifstream(path).rdbuf();
    const std::string text2 = with_decision.str();
    const std::string last = text2.substr(text2.rfind("{\"kind\":\"decision\""));
    std::ofstream(path, std::ios::app) << last;
    auto twice = load_proposals(*s);
    ASSERT_FALSE(twice.has_value());
    EXPECT_NE(twice.error().find("revision out of order"), std::string::npos);
    // Bound to another arena.
    std::string foreign = body;
    const auto arena_at = foreign.find("\"arena\":\"");
    foreign.replace(arena_at + 9, 4, "ffff");
    std::ofstream(path, std::ios::trunc) << foreign;
    EXPECT_FALSE(load_proposals(*s).has_value());
}

// ---- A: the state machine ----------------------------------------------------------

TEST(ProposalStates, OnlyTheTransitionsOfTheDiagramAreAllowed) {
    using S = ProposalState;
    const std::vector<std::pair<S, S>> allowed = {
        {S::Proposed, S::InReview},  {S::Proposed, S::Expired},   {S::InReview, S::Accepted},
        {S::InReview, S::Rejected},  {S::Accepted, S::Suspended}, {S::Accepted, S::Revoked},
        {S::Accepted, S::Expired},   {S::Suspended, S::InReview}, {S::Suspended, S::Revoked},
    };
    const S all[] = {S::Proposed, S::InReview, S::Accepted, S::Rejected, S::Suspended, S::Revoked, S::Expired};
    for (const auto a : all)
        for (const auto b : all) {
            const bool want = std::find(allowed.begin(), allowed.end(), std::pair{a, b}) != allowed.end();
            EXPECT_EQ(proposal_transition_allowed(a, b), want)
                << proposal_state_name(a) << " -> " << proposal_state_name(b);
        }
    for (const auto a : all) EXPECT_EQ(parse_proposal_state(proposal_state_name(a)), a);
}

TEST_F(ProposalTest, DecisionsCarryRevisionsReasonsAndOperationIds) {
    auto s = open();
    auto rep = propose(*s, ch3());
    ASSERT_TRUE(rep.has_value());
    const std::string id = about(*rep->set, ent_[0], ent_[1])->id;

    EXPECT_FALSE(review(*s, id, to(ProposalState::Accepted, "skip review")).has_value());
    auto start = to(ProposalState::InReview);
    start.expected_revision = 0;
    start.op_id = "op-1";
    auto r1 = review(*s, id, start);
    ASSERT_TRUE(r1.has_value()) << r1.error();
    EXPECT_EQ(r1->revision, 1u);
    // A retry of the same operation returns the recorded decision.
    auto retry = review(*s, id, start);
    ASSERT_TRUE(retry.has_value());
    EXPECT_EQ(retry->revision, 1u);
    // The same operation id for something else is refused.
    auto clash = to(ProposalState::Rejected, "no");
    clash.op_id = "op-1";
    EXPECT_FALSE(review(*s, id, clash).has_value());
    // A stale expected revision is refused.
    auto stale = to(ProposalState::Accepted, "fine");
    stale.expected_revision = 0;
    auto st = review(*s, id, stale);
    ASSERT_FALSE(st.has_value());
    EXPECT_NE(st.error().find("stale revision"), std::string::npos);
    // valid_until bounds an acceptance only.
    auto bounded = to(ProposalState::Rejected, "no");
    bounded.valid_until = "2030-01-01T00:00:00Z";
    EXPECT_FALSE(review(*s, id, bounded).has_value());
    // Accepting needs a reason.
    EXPECT_FALSE(review(*s, id, to(ProposalState::Accepted)).has_value());
    auto ok = to(ProposalState::Accepted, "bridges the two readings");
    ok.expected_revision = 1;
    ok.evidence = {"source: field notes p.4"};
    auto r2 = review(*s, id, ok);
    ASSERT_TRUE(r2.has_value()) << r2.error();
    EXPECT_EQ(r2->revision, 2u);

    // Reloaded, the history is intact.
    auto store = load_proposals(*s);
    ASSERT_TRUE(store.has_value());
    const Proposal* p = store->find(id);
    ASSERT_NE(p, nullptr);
    EXPECT_EQ(p->state, ProposalState::Accepted);
    ASSERT_EQ(p->history.size(), 2u);
    EXPECT_EQ(p->history[1].actor, "reviewer");
    EXPECT_EQ(p->history[1].evidence, (std::vector<std::string>{"source: field notes p.4"}));
    // Acceptance wrote no relation.
    EXPECT_EQ(s->graph().num_edges(), 12u);
}

TEST_F(ProposalTest, TwoReviewersWithTheSameRevisionCannotBothWin) {
    auto s = open();
    auto rep = propose(*s, ch3());
    const std::string id = about(*rep->set, ent_[0], ent_[1])->id;
    auto a = to(ProposalState::InReview);
    a.expected_revision = 0;
    auto b = a;
    b.actor = "second";
    EXPECT_TRUE(review(*s, id, a).has_value());
    EXPECT_FALSE(review(*s, id, b).has_value());
    EXPECT_TRUE(load_proposals(*s).has_value());  // the store still replays
}

// ---- Roots ----------------------------------------------------------------------------

TEST_F(ProposalTest, AcceptanceNeedsItsRootsAtWriteTime) {
    auto s = open(false);
    auto rep = propose(*s, ch3());
    const std::string id = about(*rep->set, ent_[0], ent_[1])->id;
    ASSERT_TRUE(review(*s, id, to(ProposalState::InReview)).has_value());
    // Relate the pair in the baseline: there is nothing left to propose.
    ASSERT_TRUE(link(*s, ent_[0], ent_[1], 1.0f).has_value());
    auto refused = review(*s, id, to(ProposalState::Accepted, "useful"));
    ASSERT_FALSE(refused.has_value());
    EXPECT_NE(refused.error().find("already related"), std::string::npos);
    ASSERT_TRUE(unlink(*s, ent_[0], ent_[1]).has_value());
    // Without any witness path left, acceptance is refused too.
    ASSERT_TRUE(delete_entity(*s, ent_[2]).has_value());
    ASSERT_TRUE(delete_entity(*s, ent_[3]).has_value());
    auto gone = review(*s, id, to(ProposalState::Accepted, "useful"));
    ASSERT_FALSE(gone.has_value());
    EXPECT_NE(gone.error().find("is gone"), std::string::npos) << gone.error();
}

TEST_F(ProposalTest, DeletingTheLastWitnessSuspendsAnAcceptance) {
    auto s = open(false);
    const std::string id = accept_diamond(*s);
    // One witness gone: the other still supports it.
    auto first = delete_entity(*s, ent_[2]);
    ASSERT_TRUE(first.has_value()) << first.error();
    EXPECT_EQ(first->find("suspended"), std::string::npos);
    EXPECT_EQ(load_proposals(*s)->find(id)->state, ProposalState::Accepted);
    // The last one: suspended by the system, with the reason.
    auto second = delete_entity(*s, ent_[3]);
    ASSERT_TRUE(second.has_value()) << second.error();
    EXPECT_NE(second->find("suspended accepted proposal(s) " + id), std::string::npos);
    auto store = load_proposals(*s);
    const Proposal* p = store->find(id);
    EXPECT_EQ(p->state, ProposalState::Suspended);
    EXPECT_EQ(p->history.back().actor, "system");
    EXPECT_NE(p->history.back().rationale.find("root missing"), std::string::npos);
    // It cannot return to review without roots, but it can be revoked.
    EXPECT_FALSE(review(*s, id, to(ProposalState::InReview)).has_value());
    EXPECT_TRUE(review(*s, id, to(ProposalState::Revoked, "source withdrawn")).has_value());
}

TEST_F(ProposalTest, ReconcileReportsBeforeItApplies) {
    auto s = open(false);
    const std::string id = accept_diamond(*s);
    // Remove both witness relations behind the store's back (an unlink of
    // the evidence the decision rested on).
    ASSERT_TRUE(unlink_relation(*s, ent_[0], ent_[2], static_cast<uint8_t>(core::EdgeType::Original)).has_value());
    ASSERT_TRUE(unlink_relation(*s, ent_[0], ent_[3], static_cast<uint8_t>(core::EdgeType::Original)).has_value());
    auto look = reconcile(*s, false);
    ASSERT_TRUE(look.has_value());
    ASSERT_EQ(look->size(), 1u);
    EXPECT_EQ((*look)[0].proposal, id);
    EXPECT_NE((*look)[0].reason.find("no longer in the baseline"), std::string::npos);
    EXPECT_EQ(load_proposals(*s)->find(id)->state, ProposalState::Accepted);
    ASSERT_TRUE(reconcile(*s, true).has_value());
    EXPECT_EQ(load_proposals(*s)->find(id)->state, ProposalState::Suspended);
}

TEST_F(ProposalTest, UnrecordedPathsAreRecomputedBeforeSuspending) {
    auto s = open(false);
    // A set that recorded one witness (via 2) of the diamond's two paths.
    auto store = load_proposals(*s);
    ASSERT_TRUE(store.has_value());
    ProposalSet set;
    set.method = "ch3_l2_v1";
    set.universe = "global";
    set.status = "complete";
    set.projection = projection_digest(*s);
    Proposal p;
    p.a = {ent_[0], 0};
    p.b = {ent_[1], 0};
    p.score = 2.0;
    p.paths = 2;
    p.internal = 2;
    p.witnesses = {{{ent_[0], 0}, {ent_[2], 0}, {ent_[1], 0}}};
    set.proposals.push_back(p);
    auto id = store->record_set(set);
    ASSERT_TRUE(id.has_value()) << id.error();
    const std::string pid = *id + "/1";
    ASSERT_TRUE(review(*s, pid, to(ProposalState::InReview)).has_value());
    ASSERT_TRUE(review(*s, pid, to(ProposalState::Accepted, "two readings")).has_value());
    // The recorded witness goes; the path via 3 was never recorded but
    // stands, so the acceptance keeps its roots.
    ASSERT_TRUE(delete_entity(*s, ent_[2]).has_value());
    EXPECT_EQ(load_proposals(*s)->find(pid)->state, ProposalState::Accepted);
    // With the last path gone too, it is suspended.
    ASSERT_TRUE(delete_entity(*s, ent_[3]).has_value());
    EXPECT_EQ(load_proposals(*s)->find(pid)->state, ProposalState::Suspended);
}

// ---- Expiry -----------------------------------------------------------------------------

TEST_F(ProposalTest, ExpiryIsReadAtTheEvaluationTimeAndThenRecorded) {
    auto s = open();
    ProposeOptions o = ch3();
    o.expires = "2026-01-01T00:00:00Z";
    auto rep = propose(*s, o);
    ASSERT_TRUE(rep.has_value());
    const std::string id = about(*rep->set, ent_[0], ent_[1])->id;
    auto store = load_proposals(*s);
    const Proposal* p = store->find(id);
    EXPECT_EQ(store->effective_state(*p, "2025-12-31T23:59:59Z"), ProposalState::Proposed);
    EXPECT_EQ(store->effective_state(*p, "2026-01-01T00:00:01Z"), ProposalState::Expired);
    auto start = to(ProposalState::InReview);
    start.now = "2026-06-01T00:00:00Z";
    auto late = review(*s, id, start);
    ASSERT_FALSE(late.has_value());
    EXPECT_NE(late.error().find("expired"), std::string::npos);
    auto record = to(ProposalState::Expired);
    record.now = "2026-06-01T00:00:00Z";
    EXPECT_TRUE(review(*s, id, record).has_value());

    // An acceptance with valid_until lapses the same way.
    const Proposal* q = about(*rep->set, ent_[4], ent_[6]);
    ASSERT_NE(q, nullptr);
    auto in = to(ProposalState::InReview);
    in.now = "2025-06-01T00:00:00Z";
    ASSERT_TRUE(review(*s, q->id, in).has_value());
    auto acc = to(ProposalState::Accepted, "temporary bridge");
    acc.now = "2025-06-01T00:00:00Z";
    acc.valid_until = "2025-07-01T00:00:00Z";
    ASSERT_TRUE(review(*s, q->id, acc).has_value());
    auto reread = load_proposals(*s);
    const Proposal* qq = reread->find(q->id);
    EXPECT_EQ(reread->effective_state(*qq, "2025-06-15T00:00:00Z"), ProposalState::Accepted);
    EXPECT_EQ(reread->effective_state(*qq, "2025-07-02T00:00:00Z"), ProposalState::Expired);
}

// ---- Lineage and negative decisions --------------------------------------------------------

TEST_F(ProposalTest, ARejectedPairIsHeldBackUntilItsLineageChanges) {
    auto s = open(false);
    auto rep = propose(*s, ch3());
    const std::string id = about(*rep->set, ent_[0], ent_[1])->id;
    ASSERT_TRUE(review(*s, id, to(ProposalState::InReview)).has_value());
    ASSERT_TRUE(review(*s, id, to(ProposalState::Rejected, "coincidental vocabulary")).has_value());
    // Same evidence, a different request (max changes the set): held back.
    ProposeOptions o = ch3();
    o.score.max = 9;
    auto again = propose(*s, o);
    ASSERT_TRUE(again.has_value());
    EXPECT_EQ(about(*again->set, ent_[0], ent_[1]), nullptr);
    ASSERT_FALSE(again->set->held_back.empty());
    EXPECT_EQ(again->set->held_back[0].because, id);
    EXPECT_EQ(again->set->held_back[0].state, "rejected");
    // New evidence: a third common neighbor changes the lineage, and the
    // pair is proposed again naming the rejected proposal.
    ASSERT_TRUE(link(*s, ent_[0], ent_[7], 1.0f).has_value());
    ASSERT_TRUE(link(*s, ent_[1], ent_[7], 1.0f).has_value());
    auto fresh = propose(*s, ch3());
    ASSERT_TRUE(fresh.has_value());
    const Proposal* p = about(*fresh->set, ent_[0], ent_[1]);
    ASSERT_NE(p, nullptr);
    EXPECT_EQ(p->prior, id);
    EXPECT_EQ(p->state, ProposalState::Proposed);
    // The old decision is intact.
    EXPECT_EQ(load_proposals(*s)->find(id)->state, ProposalState::Rejected);
}

// ---- EVO-02 -----------------------------------------------------------------------------------

TEST(OverlayBudget, TheSpecExamples) {
    // 22 undirected edges permit one inferred link; a chain of 11 none.
    core::Graph g22(12);
    uint32_t added = 0;
    for (uint32_t u = 0; u < 12 && added < 22; ++u)
        for (uint32_t v = u + 1; v < 12 && added < 22; v += 3, ++added) g22.add_edge(u, v);
    ASSERT_EQ(added, 22u);
    EXPECT_EQ(overlay_budget(g22, 100).global, 1u);
    core::Graph chain(12);
    for (uint32_t u = 0; u + 1 < 12; ++u) chain.add_edge(u, u + 1);
    EXPECT_EQ(overlay_budget(chain, 100).edges, 11u);
    EXPECT_EQ(overlay_budget(chain, 100).global, 0u);
    EXPECT_EQ(overlay_budget(g22, 0).global, 0u);  // the absolute cap
    // A complete graph has no free pair.
    core::Graph k(4);
    for (uint32_t u = 0; u < 4; ++u)
        for (uint32_t v = u + 1; v < 4; ++v) k.add_edge(u, v);
    EXPECT_EQ(overlay_budget(k, 100).global, 0u);
}

TEST(OverlayBudget, NodeCapsFollowDegree) {
    EXPECT_EQ(overlay_node_cap(0), 0u);
    EXPECT_EQ(overlay_node_cap(1), 1u);
    EXPECT_EQ(overlay_node_cap(10), 1u);
    EXPECT_EQ(overlay_node_cap(11), 2u);
    EXPECT_EQ(overlay_node_cap(35), 4u);
    EXPECT_EQ(overlay_node_cap(400), 4u);
}

TEST(OverlayBudget, TheGreedySelectorGivesEveryCandidateADisposition) {
    // A star of 40 leaves around hub 0 plus a ring among leaves 1..40:
    // 80 edges → budget 4; hub cap 4, leaf cap 1 (degree 3).
    core::Graph g(41);
    for (uint32_t i = 1; i <= 40; ++i) g.add_edge(0, i);
    for (uint32_t i = 1; i <= 40; ++i) g.add_edge(i, i % 40 + 1);
    ASSERT_EQ(overlay_budget(g, 100).global, 4u);
    std::vector<OverlayCandidate> c = {
        {.u = 1, .v = 2, .utility = 9, .key = 1, .id = "in-baseline"},
        {.u = 1, .v = 5, .utility = 8, .key = 2, .id = "a"},
        {.u = 1, .v = 9, .utility = 7, .key = 3, .id = "leaf-1-full"},
        {.u = 2, .v = 5, .utility = 6.5, .key = 9, .id = "leaf-5-full"},
        {.u = 5, .v = 1, .utility = 6, .key = 4, .id = "same-pair"},
        {.u = 3, .v = 7, .utility = 5, .key = 6, .id = "b"},
        {.u = 11, .v = 13, .utility = 5, .key = 5, .id = "c"},
        {.u = 20, .v = 30, .utility = 4, .key = 7, .id = "d"},
        {.u = 22, .v = 33, .utility = 3, .key = 8, .id = "over-budget"},
    };
    const auto d = select_overlay(g, c, 100);
    ASSERT_EQ(d.size(), c.size());
    std::vector<std::string> order, admitted;
    for (const auto& x : d) {
        order.push_back(x.candidate.id);
        if (x.admitted) admitted.push_back(x.candidate.id);
        else EXPECT_FALSE(x.reason.empty()) << x.candidate.id;
    }
    // Equal utility breaks by key: c (5) before b (6).
    EXPECT_EQ(order, (std::vector<std::string>{"in-baseline", "a", "leaf-1-full", "leaf-5-full",
                                               "same-pair", "c", "b", "d", "over-budget"}));
    EXPECT_EQ(admitted, (std::vector<std::string>{"a", "c", "b", "d"}));
    EXPECT_NE(d[0].reason.find("baseline"), std::string::npos);
    EXPECT_NE(d[2].reason.find("cap"), std::string::npos);
    EXPECT_NE(d[3].reason.find("node 5 at its cap 1"), std::string::npos) << d[3].reason;
    EXPECT_NE(d[4].reason.find("already admitted"), std::string::npos);
    EXPECT_NE(d[8].reason.find("global budget"), std::string::npos);
}

TEST_F(ProposalTest, OnlyActiveAcceptancesEnterTheOverlay) {
    auto s = open(false);
    const std::string id = accept_diamond(*s);
    // Six baseline edges: ⌊0.3⌋ = 0, so nothing is shown, with a reason.
    auto d = accepted_overlay(*s, 64);
    ASSERT_TRUE(d.has_value());
    ASSERT_EQ(d->size(), 1u);
    EXPECT_EQ((*d)[0].candidate.id, id);
    EXPECT_FALSE((*d)[0].admitted);
    EXPECT_NE((*d)[0].reason.find("global budget 0"), std::string::npos);
}

TEST_F(ProposalTest, TheProjectionDigestFollowsTheEvidenceOnly) {
    std::string before;
    {
        auto s = open(false);
        before = projection_digest(*s);
        ASSERT_TRUE(query::Executor(s->executor_context()).run("PREDICT method=ch3_l2_v1 max=5").success);
        EXPECT_EQ(projection_digest(*s), before);  // a hypothesis is not evidence
        ASSERT_TRUE(set_tags(*s, ent_[0], std::vector<std::string>{"x"}).has_value());
        EXPECT_EQ(projection_digest(*s), before);
    }
    auto s = open(false);
    EXPECT_EQ(projection_digest(*s), before);  // stable across reopen
    ASSERT_TRUE(link(*s, ent_[4], ent_[6], 1.0f).has_value());
    EXPECT_NE(projection_digest(*s), before);
}

TEST_F(ProposalTest, CompactionLeavesProposalsWithTheSourceAndSaysSo) {
    {
        auto s = open(false);
        accept_diamond(*s);
    }
    TempFile dst(".aprn");
    std::filesystem::remove(dst.path());
    // A store left at the destination belongs to another arena: refused.
    std::ofstream(ProposalStore::path_for(dst.path())) << "{}\n";
    IngestConfig cfg;
    auto refused = compact_arena(arena_file_.path(), dst.path(), cfg);
    ASSERT_FALSE(refused.has_value());
    EXPECT_NE(refused.error().find("proposals"), std::string::npos);
    EXPECT_FALSE(std::filesystem::exists(dst.path()));
    std::filesystem::remove(ProposalStore::path_for(dst.path()));

    auto rep = compact_arena(arena_file_.path(), dst.path(), cfg);
    ASSERT_TRUE(rep.has_value()) << rep.error();
    EXPECT_EQ(rep->proposal_sets_left, 1u);
    EXPECT_EQ(rep->decisions_left, 2u);
    EXPECT_FALSE(std::filesystem::exists(ProposalStore::path_for(dst.path())));
    EXPECT_TRUE(std::filesystem::exists(ProposalStore::path_for(arena_file_.path())));
    std::error_code ec;
    for (const auto& c : {compact_map_path(dst.path()), lineage_path(dst.path()),
                          provenance_log_path(dst.path()), AssertionLedger::path_for(dst.path())})
        std::filesystem::remove(c, ec);
}

TEST_F(ProposalTest, AHypothesisInTheCommittedGraphIsNotEvidence) {
    auto s = open(false);
    const std::string before = projection_digest(*s);
    auto first = propose(*s, ch3());
    ASSERT_TRUE(first.has_value());
    ASSERT_NE(about(*first->set, ent_[4], ent_[6]), nullptr);
    // A committed Hallucinated relation (a legacy PREDICT apply that was
    // saved) on the wedge and from 6 to 0.
    ASSERT_TRUE(link_typed(*s, ent_[4], ent_[6], 1.0f,
                           static_cast<uint8_t>(core::EdgeType::Hallucinated)).has_value());
    ASSERT_TRUE(link_typed(*s, ent_[6], ent_[0], 1.0f,
                           static_cast<uint8_t>(core::EdgeType::Hallucinated)).has_value());
    EXPECT_EQ(projection_digest(*s), before);
    // Even a caller asking to read hypotheses gets the evidence only.
    ProposeOptions loose = ch3();
    loose.score.evidence_only = false;
    auto again = propose(*s, loose);
    ASSERT_TRUE(again.has_value());
    EXPECT_EQ(again->set_id, first->set_id);
}

TEST_F(ProposalTest, AHypothesisOnTheAcceptedPairNeitherRelatesItNorFillsTheOverlay) {
    auto s = open(false);
    ASSERT_TRUE(link_typed(*s, ent_[0], ent_[1], 1.0f,
                           static_cast<uint8_t>(core::EdgeType::Hallucinated)).has_value());
    const std::string id = accept_diamond(*s);  // the roots hold: a hypothesis is no relation
    EXPECT_EQ(load_proposals(*s)->find(id)->state, ProposalState::Accepted);
    auto d = accepted_overlay(*s, 64);
    ASSERT_TRUE(d.has_value());
    ASSERT_EQ(d->size(), 1u);
    EXPECT_NE((*d)[0].reason.find("global budget 0"), std::string::npos) << (*d)[0].reason;
}

TEST_F(ProposalTest, AStandingDecisionHoldsThePairBackAndARevocationReleasesIt) {
    auto s = open(false);
    const std::string id = accept_diamond(*s);
    ProposeOptions o = ch3();
    o.score.max = 9;
    auto again = propose(*s, o);
    ASSERT_TRUE(again.has_value());
    EXPECT_EQ(about(*again->set, ent_[0], ent_[1]), nullptr);
    ASSERT_EQ(again->set->held_back.size(), 1u);
    EXPECT_EQ(again->set->held_back[0].because, id);
    EXPECT_EQ(again->set->held_back[0].state, "accepted");
    // The other pairs are still proposed.
    EXPECT_NE(about(*again->set, ent_[4], ent_[6]), nullptr);
    // Revoked: the same evidence may be proposed again, naming the decision.
    ASSERT_TRUE(review(*s, id, to(ProposalState::Revoked, "source withdrawn")).has_value());
    o.score.max = 8;
    auto after = propose(*s, o);
    ASSERT_TRUE(after.has_value());
    const Proposal* p = about(*after->set, ent_[0], ent_[1]);
    ASSERT_NE(p, nullptr);
    EXPECT_EQ(p->prior, id);
    EXPECT_TRUE(after->set->held_back.empty());
}
