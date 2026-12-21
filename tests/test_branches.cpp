// tests/test_branches.cpp
// ============================================================================
// Part 14: branches over a pinned baseline — fork, use, apply, exclude
// (mask and recompute), undo/redo, compare, save, discard, stale parents.
// ============================================================================

#include "apeiron/Apeiron.hpp"
#include "apeiron/core/Digest.hpp"
#include "apeiron/systems/Assertions.hpp"
#include "apeiron/systems/Branches.hpp"
#include "apeiron/systems/Curation.hpp"
#include "apeiron/systems/Families.hpp"
#include "apeiron/systems/Lineage.hpp"
#include "apeiron/systems/Proposals.hpp"

#include "test_helpers.hpp"

#include <confy/Value.hpp>
#include <gtest/gtest.h>

#include <deque>
#include <filesystem>
#include <fstream>
#include <map>
#include <optional>
#include <set>
#include <sstream>
#include <string>

using namespace apeiron;
using namespace apeiron::systems;
using apeiron::test::TempFile;

namespace {

constexpr uint32_t kDim = 8;

/// Rows 0..n-1, one file each, so each row is its own evidence family.
class BranchFixture : public ::testing::Test {
protected:
    TempFile arena_file_;
    uint32_t n_ = 0;
    std::vector<EntityId> ent_;

    /// keep_knn: keep the pipeline's k-NN graph instead of the designed one.
    void build(uint32_t rows, bool keep_knn) {
        core::ArenaOptions opts;
        opts.path = arena_file_.path();
        opts.size_mb = 8;
        opts.entity_capacity = 1024;
        core::HyperArena arena(opts);
        std::deque<TempFile> docs;
        for (uint32_t i = 0; i < rows; ++i) {
            docs.emplace_back(".txt");
            std::ofstream(docs.back().path())
                << "Station " << i << " logs reading " << i * 13 + 7 << " near marker " << i % 4 << ".";
        }
        IngestConfig cfg;
        cfg.chunk.chunk_size = 128;
        cfg.chunk.chunk_overlap = 16;
        cfg.chunk.min_chunk_len = 16;
        cfg.build_graph = true;
        cfg.graph_k = 3;
        cfg.hnsw.dim = kDim;
        IngestPipeline pipeline(arena, std::make_unique<StubEmbeddingProvider>(kDim, 42), cfg);
        for (const auto& d : docs) {
            auto r = pipeline.ingest_file(d.path());
            ASSERT_TRUE(r.has_value()) << r.error();
            n_ += r->entities_stored;
        }
        ASSERT_EQ(n_, rows);
        core::Graph g = pipeline.graph();
        if (!keep_knn) {
            g.clear_edges();
            // A ring with chords i -> i+5: 40 edges, every degree 4.
            for (uint32_t i = 0; i < rows; ++i) {
                g.add_edge(i, (i + 1) % rows, 1.0f, 1.0f, core::EdgeType::Original);
                g.add_edge(i, (i + 5) % rows, 1.0f, 1.0f, core::EdgeType::Original);
            }
        }
        for (uint32_t i = 0; i < n_; ++i) ent_.push_back(g.node_entity(i));
        auto saved = core::EdgeStore::save_graph(arena, g);
        ASSERT_TRUE(saved.ok) << saved.error;
        arena.flush();
    }

    void TearDown() override {
        std::error_code ec;
        for (const auto& p : {ProposalStore::path_for(arena_file_.path()),
                              AssertionLedger::path_for(arena_file_.path()),
                              provenance_log_path(arena_file_.path()), lineage_path(arena_file_.path())})
            std::filesystem::remove(p, ec);
    }

    std::optional<ArenaSession> open(bool read_only = true) {
        ArenaSession::Options o;
        o.read_only = read_only;
        o.graph_k = 3;
        return ArenaSession::open(arena_file_.string(), o);
    }

    static ProposeOptions ch3(uint32_t max = 100) {
        ProposeOptions o;
        o.score.method = LinkMethod::Ch3L2;
        o.score.max = max;
        o.actor = "test";
        return o;
    }

    static ApplyOptions only(EntityId a, EntityId b) {
        ApplyOptions o;
        o.edge = std::pair{a, b};
        return o;
    }

    /// Relations of the committed baseline, by (min entity, max entity, type).
    static std::set<std::tuple<EntityId, EntityId, int>> relset(const core::Graph& g) {
        std::set<std::tuple<EntityId, EntityId, int>> out;
        g.for_each_edge([&](uint32_t u, const core::HalfEdge& e) {
            const EntityId a = g.node_entity(u), b = g.node_entity(e.target);
            out.insert({std::min(a, b), std::max(a, b), static_cast<int>(e.type)});
        });
        return out;
    }
};

class RingBranches : public BranchFixture {
protected:
    void SetUp() override { build(20, false); }
};

class KnnBranches : public BranchFixture {
protected:
    void SetUp() override { build(16, true); }
};

}  // namespace

// ---- Names and the immutable baseline ------------------------------------------------

TEST_F(RingBranches, TheBaselineIsReadOnlyAndNamesAreChecked) {
    auto s = open();
    Experiment x(*s);
    EXPECT_EQ(x.active(), "base");
    EXPECT_EQ(*x.head("base"), x.baseline_head());
    auto rep = propose(*s, ch3());
    ASSERT_TRUE(rep.has_value());
    auto on_base = x.apply(*rep->set, ApplyOptions{});
    ASSERT_FALSE(on_base.has_value());
    EXPECT_EQ(on_base.error().code, "immutable_baseline");
    EXPECT_EQ(x.exclude(ExcludeKind::Passage, "3", {}).error().code, "immutable_baseline");
    EXPECT_EQ(x.undo().error().code, "immutable_baseline");
    EXPECT_EQ(x.discard("base").error().code, "immutable_baseline");
    EXPECT_EQ(x.fork("base", "base").error().code, "invalid_name");
    EXPECT_EQ(x.fork("9lives", "base").error().code, "invalid_name");
    EXPECT_EQ(x.fork("a-b", "base").error().code, "invalid_name");
    EXPECT_EQ(x.fork("rain", "nowhere").error().code, "unknown_branch");
    ASSERT_TRUE(x.fork("rain", "base").has_value());
    EXPECT_EQ(x.fork("rain", "base").error().code, "branch_exists");
    EXPECT_EQ(x.use("dry").error().code, "unknown_branch");
    // A fork shares the parent's head until it changes.
    EXPECT_EQ(*x.head("rain"), x.baseline_head());
}

// ---- Apply -----------------------------------------------------------------------------

TEST_F(RingBranches, ApplyAddsAnOverlayToTheBranchAndChangesNothingElse) {
    auto s = open();
    const auto committed = relset(s->committed_graph() ? *s->committed_graph() : s->graph());
    Experiment x(*s);
    auto rep = propose(*s, ch3());
    ASSERT_TRUE(rep.has_value());
    ASSERT_TRUE(x.fork("rain", "base").has_value());
    ASSERT_TRUE(x.use("rain").has_value());
    auto a = x.apply(*rep->set, only(ent_[0], ent_[10]));
    ASSERT_TRUE(a.has_value()) << a.error().message;
    ASSERT_EQ(a->accepted.size(), 1u);
    EXPECT_FALSE(a->noop);
    EXPECT_EQ(a->budget, 2u);  // floor(0.05 x 40)
    EXPECT_EQ(a->overlay, 1u);
    EXPECT_NE(a->head, x.baseline_head());
    const auto view = *x.view("rain");
    const auto rel = relset(*view);
    EXPECT_TRUE(rel.count({ent_[0], ent_[10], static_cast<int>(core::EdgeType::Hallucinated)}));
    EXPECT_EQ(rel.size(), committed.size() + 1);
    // Base, the session and the arena are unchanged.
    EXPECT_EQ(relset(**x.view("base")), committed);
    EXPECT_EQ(relset(s->committed_graph() ? *s->committed_graph() : s->graph()), committed);
    EXPECT_EQ(*x.head("base"), x.baseline_head());
    // The baseline view of the branch ignores its additions.
    EXPECT_EQ(relset(**x.view("rain", true)), committed);
}

TEST_F(RingBranches, ApplyHonoursMaxTheBudgetAndNodeCapsWithReasons) {
    auto s = open();
    Experiment x(*s);
    auto rep = propose(*s, ch3());
    ASSERT_TRUE(rep.has_value());
    ASSERT_GT(rep->set->proposals.size(), 5u);
    ASSERT_TRUE(x.fork("wide", "base").has_value());
    ASSERT_TRUE(x.use("wide").has_value());
    ApplyOptions many;
    many.max = 10;
    auto a = x.apply(*rep->set, many);
    ASSERT_TRUE(a.has_value()) << a.error().message;
    EXPECT_EQ(a->accepted.size(), 2u);  // the global budget
    EXPECT_EQ(a->overlay, 2u);
    EXPECT_FALSE(a->skipped.empty());
    bool cap = false, budget = false;
    for (const auto& sk : a->skipped) {
        EXPECT_FALSE(sk.reason.empty());
        cap |= sk.reason.find("at its cap 1") != std::string::npos;
        budget |= sk.reason.find("global budget 2 reached") != std::string::npos;
    }
    EXPECT_TRUE(cap);
    EXPECT_TRUE(budget);
    // Every examined proposal is accepted or skipped; none silently dropped.
    EXPECT_EQ(a->accepted.size() + a->skipped.size() + a->not_examined, rep->set->proposals.size());
    // Max 1 leaves the rest unexamined.
    ASSERT_TRUE(x.fork("narrow", "base").has_value());
    ASSERT_TRUE(x.use("narrow").has_value());
    auto one = x.apply(*rep->set, ApplyOptions{});
    ASSERT_TRUE(one.has_value());
    EXPECT_EQ(one->accepted.size(), 1u);
    EXPECT_EQ(one->accepted[0], rep->set->proposals[0].id);
    EXPECT_EQ(one->not_examined, rep->set->proposals.size() - 1);
}

TEST_F(RingBranches, ANoOpApplyRecordsNothing) {
    auto s = open();
    Experiment x(*s);
    auto rep = propose(*s, ch3());
    ASSERT_TRUE(x.fork("rain", "base").has_value());
    ASSERT_TRUE(x.use("rain").has_value());
    auto first = x.apply(*rep->set, only(ent_[0], ent_[10]));
    ASSERT_TRUE(first.has_value());
    auto again = x.apply(*rep->set, only(ent_[0], ent_[10]));
    ASSERT_TRUE(again.has_value());
    EXPECT_TRUE(again->noop);
    EXPECT_EQ(again->head, first->head);
    ASSERT_EQ(again->skipped.size(), 1u);
    EXPECT_EQ(again->skipped[0].reason, "already applied in this view");
    // One undo returns to the fork point: the no-op left no entry.
    EXPECT_EQ(*x.undo(), x.baseline_head());
    EXPECT_EQ(x.undo().error().code, "nothing_to_undo");
}

TEST_F(RingBranches, ApplyRefusesAnIncompleteForeignOrUnknownSource) {
    auto s = open();
    Experiment x(*s);
    auto rep = propose(*s, ch3());
    ASSERT_TRUE(x.fork("rain", "base").has_value());
    ASSERT_TRUE(x.use("rain").has_value());
    ProposalSet partial = *rep->set;
    partial.status = "partial";
    EXPECT_EQ(x.apply(partial, {}).error().code, "incomplete_set");
    ProposalSet other = *rep->set;
    other.projection = std::string(64, 'a');
    EXPECT_EQ(x.apply(other, {}).error().code, "parent_mismatch");
    EXPECT_EQ(x.apply(*rep->set, only(ent_[0], ent_[1])).error().code, "invalid_target");
}

TEST_F(RingBranches, OperationIdsMakeRetriesSafe) {
    auto s = open();
    Experiment x(*s);
    auto rep = propose(*s, ch3());
    ASSERT_TRUE(x.fork("rain", "base").has_value());
    ASSERT_TRUE(x.use("rain").has_value());
    ApplyOptions o = only(ent_[0], ent_[10]);
    o.op_id = "op-7";
    auto a = x.apply(*rep->set, o);
    ASSERT_TRUE(a.has_value());
    auto retry = x.apply(*rep->set, o);
    ASSERT_TRUE(retry.has_value());
    EXPECT_FALSE(retry->noop);
    EXPECT_EQ(retry->head, a->head);
    EXPECT_EQ(retry->accepted, a->accepted);
    ExcludeOptions e;
    e.op_id = "op-7";
    EXPECT_EQ(x.exclude(ExcludeKind::Passage, std::to_string(ent_[3]), e).error().code, "op_conflict");
}

TEST_F(RingBranches, AcceptedProposalsCanBeAppliedInABranch) {
    auto s = open();
    auto rep = propose(*s, ch3());
    const Proposal* p = nullptr;
    for (const auto& q : rep->set->proposals)
        if ((q.a.entity == ent_[0] && q.b.entity == ent_[10])) p = &q;
    ASSERT_NE(p, nullptr);
    ProposalStore::Transition t;
    t.actor = "reviewer";
    t.to = ProposalState::InReview;
    ASSERT_TRUE(review(*s, p->id, t).has_value());
    t.to = ProposalState::Accepted;
    t.rationale = "same station";
    ASSERT_TRUE(review(*s, p->id, t).has_value());
    Experiment x(*s);
    ASSERT_TRUE(x.fork("reviewed", "base").has_value());
    ASSERT_TRUE(x.use("reviewed").has_value());
    auto store = load_proposals(*s);
    ApplyOptions o;
    o.max = 10;
    auto a = x.apply_accepted(*store, o);
    ASSERT_TRUE(a.has_value()) << a.error().message;
    EXPECT_EQ(a->accepted, (std::vector<std::string>{p->id}));
}

TEST_F(RingBranches, APPLYAcceptedAppliesOnlyNavigationGrants) {
    auto s = open();
    auto rep = propose(*s, ch3());
    const Proposal* p = nullptr;
    for (const auto& q : rep->set->proposals)
        if ((q.a.entity == ent_[0] && q.b.entity == ent_[10])) p = &q;
    ASSERT_NE(p, nullptr);
    ProposalStore::Transition t;
    t.actor = "reviewer";
    t.to = ProposalState::InReview;
    ASSERT_TRUE(review(*s, p->id, t).has_value());
    t.to = ProposalState::Accepted;
    t.rationale = "rank them together";
    t.grants = kGrantRank;  // ID-03: a ranking feature, not an association to show or apply
    ASSERT_TRUE(review(*s, p->id, t).has_value());
    Experiment x(*s);
    ASSERT_TRUE(x.fork("reviewed", "base").has_value());
    ASSERT_TRUE(x.use("reviewed").has_value());
    auto store = load_proposals(*s);
    ApplyOptions o;
    o.max = 10;
    auto a = x.apply_accepted(*store, o);
    if (a.has_value()) { EXPECT_TRUE(a->accepted.empty()); }
}

// ---- Undo, redo, fork ---------------------------------------------------------------------

TEST_F(RingBranches, UndoAndRedoMoveTheHeadAndADivergentEditEndsRedo) {
    auto s = open();
    Experiment x(*s);
    auto rep = propose(*s, ch3());
    ASSERT_TRUE(x.fork("rain", "base").has_value());
    ASSERT_TRUE(x.use("rain").has_value());
    const std::string h0 = *x.head("rain");
    const std::string h1 = x.apply(*rep->set, only(ent_[0], ent_[10]))->head;
    const std::string h2 = x.exclude(ExcludeKind::Passage, std::to_string(ent_[7]), {})->head;
    EXPECT_EQ(*x.undo(), h1);
    EXPECT_EQ(*x.undo(), h0);
    EXPECT_EQ(x.undo().error().code, "nothing_to_undo");
    EXPECT_EQ(*x.redo(), h1);
    EXPECT_EQ(*x.redo(), h2);
    EXPECT_EQ(x.redo().error().code, "nothing_to_redo");
    EXPECT_EQ(*x.undo(), h1);
    // A different edit: the undone exclude can no longer be redone.
    const std::string h3 = x.exclude(ExcludeKind::Passage, std::to_string(ent_[8]), {})->head;
    EXPECT_NE(h3, h2);
    EXPECT_EQ(x.redo().error().code, "nothing_to_redo");
    // The record keeps everything, undone work included.
    auto json = x.record_json("rain");
    ASSERT_TRUE(json.has_value());
    EXPECT_NE(json->find("\"kind\":\"diverge\""), std::string::npos);
    EXPECT_NE(json->find("\"kind\":\"undo\""), std::string::npos);
    EXPECT_NE(json->find("\"kind\":\"redo\""), std::string::npos);
    // Equal views have equal heads: undoing back to the fork point.
    EXPECT_EQ(*x.undo(), h1);
    EXPECT_EQ(*x.undo(), h0);
}

TEST_F(RingBranches, AChildSharesItsParentsOperationsButCannotUndoThem) {
    auto s = open();
    Experiment x(*s);
    auto rep = propose(*s, ch3());
    ASSERT_TRUE(x.fork("rain", "base").has_value());
    ASSERT_TRUE(x.use("rain").has_value());
    const std::string h1 = x.apply(*rep->set, only(ent_[0], ent_[10]))->head;
    ASSERT_TRUE(x.fork("drizzle", "rain").has_value());
    EXPECT_EQ(*x.head("drizzle"), h1);
    ASSERT_TRUE(x.use("drizzle").has_value());
    EXPECT_EQ(x.undo().error().code, "nothing_to_undo");
    // Changes in the parent do not reach the child.
    ASSERT_TRUE(x.use("rain").has_value());
    ASSERT_TRUE(x.undo().has_value());
    EXPECT_EQ(*x.head("drizzle"), h1);
    // Discarding the parent leaves the child whole; the active branch
    // falls back to base.
    ASSERT_TRUE(x.discard("rain").has_value());
    EXPECT_EQ(x.active(), "base");
    EXPECT_EQ(*x.head("drizzle"), h1);
    EXPECT_EQ(x.head("rain").error().code, "unknown_branch");
    auto json = *x.record_json("drizzle");
    EXPECT_NE(json.find("\"forked_at_head\":\"" + h1 + "\""), std::string::npos);
    EXPECT_NE(json.find("\"inherited\":true"), std::string::npos);
}

// ---- Exclude (mask) -------------------------------------------------------------------------

TEST_F(RingBranches, MaskingAWitnessKeepsABridgeWhileAnotherPathStands) {
    auto s = open();
    Experiment x(*s);
    auto rep = propose(*s, ch3());
    ASSERT_TRUE(x.fork("rain", "base").has_value());
    ASSERT_TRUE(x.use("rain").has_value());
    auto a = x.apply(*rep->set, only(ent_[0], ent_[10]));
    ASSERT_TRUE(a.has_value());
    const std::string bridge = a->accepted[0];
    // 0 and 10 share neighbours 5 and 15.
    auto m5 = x.exclude(ExcludeKind::Passage, std::to_string(ent_[5]), {});
    ASSERT_TRUE(m5.has_value()) << m5.error().message;
    EXPECT_EQ(m5->rows_masked, (std::vector<EntityId>{ent_[5]}));
    EXPECT_EQ(m5->relations_masked, 8u);  // degree 4, both directions
    EXPECT_TRUE(m5->overlay_hidden.empty());
    // The other witness's family: the bridge loses its last root.
    const auto fam = evidence_families(*s);
    auto m15 = x.exclude(ExcludeKind::Family, *fam.of(ent_[15]), {});
    ASSERT_TRUE(m15.has_value()) << m15.error().message;
    ASSERT_EQ(m15->overlay_hidden.size(), 1u);
    EXPECT_EQ(m15->overlay_hidden[0].proposal, bridge);
    EXPECT_NE(m15->overlay_hidden[0].missing.find("missing root"), std::string::npos);
    const auto rel = relset(**x.view("rain"));
    EXPECT_FALSE(rel.count({ent_[0], ent_[10], static_cast<int>(core::EdgeType::Hallucinated)}));
    EXPECT_EQ(*x.masked("rain"), (std::vector<EntityId>{std::min(ent_[5], ent_[15]),
                                                       std::max(ent_[5], ent_[15])}));
    // Masking again changes nothing and records nothing.
    auto again = x.exclude(ExcludeKind::Passage, std::to_string(ent_[5]), {});
    ASSERT_TRUE(again.has_value());
    EXPECT_TRUE(again->noop);
    EXPECT_EQ(again->head, m15->head);
}

TEST_F(RingBranches, AnEdgeIsMaskedByPairOrByRelationKey) {
    auto s = open();
    Experiment x(*s);
    ASSERT_TRUE(x.fork("cut", "base").has_value());
    ASSERT_TRUE(x.use("cut").has_value());
    auto byPair = x.exclude(ExcludeKind::Edge, std::to_string(ent_[0]) + "-" + std::to_string(ent_[1]), {});
    ASSERT_TRUE(byPair.has_value()) << byPair.error().message;
    EXPECT_EQ(byPair->relations_masked, 2u);
    EXPECT_TRUE(byPair->rows_masked.empty());
    // The relation 0-5 by its key, as PATHFIND steps print it.
    const uint64_t k = core::relation_key(ent_[0], ent_[5], core::EdgeType::Original, true, true);
    char hex[17];
    std::snprintf(hex, sizeof hex, "%016llx", static_cast<unsigned long long>(k));
    auto byKey = x.exclude(ExcludeKind::Edge, hex, {});
    ASSERT_TRUE(byKey.has_value()) << byKey.error().message;
    EXPECT_EQ(byKey->relations_masked, 2u);
    const auto rel = relset(**x.view("cut"));
    EXPECT_FALSE(rel.count({ent_[0], ent_[1], static_cast<int>(core::EdgeType::Original)}));
    EXPECT_FALSE(rel.count({ent_[0], ent_[5], static_cast<int>(core::EdgeType::Original)}));
    EXPECT_EQ(x.exclude(ExcludeKind::Edge, "0000000000000000", {}).error().code, "invalid_target");
    EXPECT_EQ(x.exclude(ExcludeKind::Edge, "nonsense", {}).error().code, "invalid_target");
    EXPECT_EQ(x.exclude(ExcludeKind::Passage, "99999", {}).error().code, "invalid_target");
    EXPECT_EQ(x.exclude(ExcludeKind::Family, "fam:0000000000000000", {}).error().code, "invalid_target");
    ExcludeOptions rc;
    rc.mode = ExcludeMode::Recompute;
    EXPECT_EQ(x.exclude(ExcludeKind::Edge, hex, rc).error().code, "invalid_option");
}

TEST_F(RingBranches, APassageCanBeNamedByItsLineageKey) {
    auto s = open();
    const auto idx = LineageIndex::load(arena_file_.path());
    const auto* p = idx.find(ent_[4]);
    ASSERT_NE(p, nullptr);
    Experiment x(*s);
    ASSERT_TRUE(x.fork("m", "base").has_value());
    ASSERT_TRUE(x.use("m").has_value());
    auto r = x.exclude(ExcludeKind::Passage, p->passage, {});
    ASSERT_TRUE(r.has_value()) << r.error().message;
    EXPECT_EQ(r->rows_masked, (std::vector<EntityId>{ent_[4]}));
}

// ---- Compare -------------------------------------------------------------------------------

TEST_F(RingBranches, CompareShowsAShorterRouteThatLosesSourceCoverage) {
    auto s = open();
    Experiment x(*s);
    auto rep = propose(*s, ch3());
    ASSERT_TRUE(x.fork("rain", "base").has_value());
    ASSERT_TRUE(x.use("rain").has_value());
    ASSERT_TRUE(x.apply(*rep->set, only(ent_[0], ent_[10])).has_value());
    CompareOptions c;
    c.paths = true;
    c.coverage = true;
    c.reference = std::pair{ent_[0], ent_[10]};
    auto cmp = x.compare("base", "rain", c);
    ASSERT_TRUE(cmp.has_value()) << cmp.error().message;
    ASSERT_EQ(cmp->added.size(), 1u);
    EXPECT_EQ(cmp->added[0].disposition, "overlay");
    EXPECT_EQ(cmp->added[0].key.size(), 16u);
    EXPECT_TRUE(cmp->removed.empty());
    EXPECT_EQ(cmp->right_counts["Hallucinated/overlay"], 1u);
    EXPECT_EQ(cmp->left_counts["Original/evidence"], 40u);
    ASSERT_TRUE(cmp->left_path && cmp->right_path);
    EXPECT_EQ(cmp->left_path->hops, 2u);
    EXPECT_EQ(cmp->right_path->hops, 1u);
    EXPECT_EQ(cmp->right_path->overlay_steps, 1u);
    EXPECT_TRUE(cmp->path_changed);
    // Shorter, and fewer source families along the route: both reported.
    EXPECT_EQ(cmp->left_path->families.size(), 3u);
    EXPECT_EQ(cmp->right_path->families.size(), 2u);
    EXPECT_EQ(cmp->right_path->inferred_roots.size(), 2u);  // the bridge's witnesses 5 and 15
    EXPECT_FALSE(cmp->conditional);
    // Masks show as removals.
    ASSERT_TRUE(x.exclude(ExcludeKind::Passage, std::to_string(ent_[7]), {}).has_value());
    auto cmp2 = x.compare("base", "rain", CompareOptions{});
    ASSERT_TRUE(cmp2.has_value());
    EXPECT_EQ(cmp2->removed.size(), 4u);
    CompareOptions no_reference;
    no_reference.paths = true;
    EXPECT_EQ(x.compare("base", "rain", no_reference).error().code, "invalid_option");
}

// ---- Stale parents -------------------------------------------------------------------------

TEST_F(RingBranches, ANewerParentLeavesOldReadsCoherentAndRefusesOldWrites) {
    auto s = open(false);
    Experiment x(*s);
    auto rep = propose(*s, ch3());
    ASSERT_TRUE(x.fork("rain", "base").has_value());
    ASSERT_TRUE(x.use("rain").has_value());
    const std::string h1 = x.apply(*rep->set, only(ent_[0], ent_[10]))->head;
    const auto before = relset(**x.view("rain"));
    const std::string old_base = x.baseline_head();
    EXPECT_FALSE(x.sync());
    // Publish a newer parent.
    ASSERT_TRUE(link(*s, ent_[2], ent_[12], 1.0f).has_value());
    EXPECT_TRUE(x.sync());
    EXPECT_NE(x.baseline_head(), old_base);
    EXPECT_EQ(*x.head("base"), x.baseline_head());
    // PRD-02: a comparison across the two pins lists both baselines, then
    // rain's operation, before its delta.
    {
        auto cmp = x.compare("base", "rain", {});
        ASSERT_TRUE(cmp.has_value());
        EXPECT_FALSE(cmp->same_baseline);
        ASSERT_EQ(cmp->changes.size(), 3u);
        EXPECT_TRUE(cmp->changes[0].left);
        EXPECT_EQ(cmp->changes[0].input, "baseline");
        EXPECT_EQ(cmp->changes[0].head, x.baseline_head());
        EXPECT_FALSE(cmp->changes[1].left);
        EXPECT_EQ(cmp->changes[1].input, "baseline");
        EXPECT_EQ(cmp->changes[1].head, old_base);
        EXPECT_LT(cmp->changes[1].generation, cmp->changes[0].generation);
        EXPECT_EQ(cmp->changes[2].input, "operation");
        EXPECT_EQ(cmp->changes[2].op, "apply");
        EXPECT_FALSE(cmp->changes[2].left);
    }
    // The old branch still reads what it read.
    EXPECT_EQ(*x.head("rain"), h1);
    EXPECT_EQ(relset(**x.view("rain")), before);
    // A write against the old head is a conflict.
    auto w = x.exclude(ExcludeKind::Passage, std::to_string(ent_[3]), {});
    ASSERT_FALSE(w.has_value());
    EXPECT_EQ(w.error().code, "stale_parent");
    EXPECT_EQ(x.undo().error().code, "stale_parent");
    auto infos = x.branches();
    for (const auto& i : infos) EXPECT_EQ(i.stale, i.name == "rain") << i.name;
    // A fresh fork works on the new parent; the old set no longer matches it.
    ASSERT_TRUE(x.fork("fresh", "base").has_value());
    ASSERT_TRUE(x.use("fresh").has_value());
    EXPECT_EQ(x.apply(*rep->set, {}).error().code, "parent_mismatch");
    // Dropping the branches returns to the original digest of the new base.
    ASSERT_TRUE(x.discard("fresh").has_value());
    ASSERT_TRUE(x.discard("rain").has_value());
    EXPECT_EQ(*x.head("base"), x.baseline_head());
}

// ---- Recompute -----------------------------------------------------------------------------

TEST_F(KnnBranches, RecomputeRederivesTheNeighbourhoodsThatLostARow) {
    auto s = open();
    Experiment x(*s);
    const auto base = *x.view("base");
    // A row with k-NN relations.
    uint32_t victim = 0;
    for (uint32_t n = 0; n < base->num_nodes(); ++n)
        if (base->degree(n) >= 3) {
            victim = n;
            break;
        }
    std::set<uint32_t> neighbours;
    for (const auto& e : base->neighbors(victim)) neighbours.insert(e.target);
    ASSERT_FALSE(neighbours.empty());
    ASSERT_TRUE(x.fork("mask", "base").has_value());
    ASSERT_TRUE(x.fork("recompute", "base").has_value());
    ASSERT_TRUE(x.use("mask").has_value());
    auto m = x.exclude(ExcludeKind::Passage, std::to_string(ent_[victim]), {});
    ASSERT_TRUE(m.has_value());
    EXPECT_EQ(m->relations_recomputed, 0u);
    ASSERT_TRUE(x.use("recompute").has_value());
    // A declared cost above max_work is refused before any work.
    ExcludeOptions tight;
    tight.mode = ExcludeMode::Recompute;
    tight.max_work = 1;
    auto refused = x.exclude(ExcludeKind::Passage, std::to_string(ent_[victim]), tight);
    ASSERT_FALSE(refused.has_value());
    EXPECT_EQ(refused.error().code, "limit");
    EXPECT_EQ(*x.head("recompute"), x.baseline_head());
    ExcludeOptions rc;
    rc.mode = ExcludeMode::Recompute;
    auto r = x.exclude(ExcludeKind::Passage, std::to_string(ent_[victim]), rc);
    ASSERT_TRUE(r.has_value()) << r.error().message;
    EXPECT_EQ(r->declared_cost, neighbours.size() * s->hnsw().node_count());
    EXPECT_GT(r->relations_recomputed, 0u);
    // Masking and recomputing give different answers, both reported.
    EXPECT_NE(*x.head("recompute"), *x.head("mask"));
    const auto rv = *x.view("recompute");
    EXPECT_EQ(rv->degree(victim), 0u);
    for (uint32_t n = 0; n < rv->num_nodes(); ++n)
        for (const auto& e : rv->neighbors(n)) EXPECT_NE(e.target, victim);
    // Each affected row's new neighbours are its nearest remaining rows.
    for (const uint32_t nb : neighbours) {
        const float* vec = s->hnsw().vector_of(ent_[nb]);
        std::vector<EntityId> nearest;
        for (const auto& h : s->hnsw().exact_search(vec, 3 + 2))
            if (h.entity_id != ent_[victim] && nearest.size() < 3) nearest.push_back(h.entity_id);
        for (const auto e : nearest) {
            if (e == ent_[nb]) continue;
            uint32_t t = 0;
            while (ent_[t] != e) ++t;
            EXPECT_TRUE(rv->has_edge(nb, t)) << "row " << ent_[nb] << " lacks its neighbour " << e;
        }
    }
}

// ---- Save ----------------------------------------------------------------------------------

TEST_F(RingBranches, SaveWritesAnImmutableExperimentRecord) {
    auto s = open();
    Experiment x(*s);
    auto rep = propose(*s, ch3());
    ASSERT_TRUE(x.fork("rain", "base").has_value());
    ASSERT_TRUE(x.use("rain").has_value());
    ApplyOptions o = only(ent_[0], ent_[10]);
    o.op_id = "bridge-1";
    ASSERT_TRUE(x.apply(*rep->set, o).has_value());
    ASSERT_TRUE(x.exclude(ExcludeKind::Passage, std::to_string(ent_[7]), {}).has_value());
    TempFile out(".json");
    std::filesystem::remove(out.path());
    auto saved = x.save("rain", out.path());
    ASSERT_TRUE(saved.has_value()) << saved.error().message;
    EXPECT_EQ(saved->head, *x.head("rain"));
    std::stringstream text;
    text << std::ifstream(out.path()).rdbuf();
    EXPECT_EQ(saved->digest, core::to_hex(core::Sha256::of(text.str())));
    const auto v = confy::Value::parse(text.str());
    EXPECT_EQ(v["format"].get<std::string>(), "aprn/experiment/1");
    EXPECT_EQ(v["head"].get<std::string>(), saved->head);
    EXPECT_EQ(v["baseline"]["projection"].get<std::string>(), rep->set->projection);
    EXPECT_EQ(v["baseline"]["arena"].get<std::string>(),
              core::arena_id_hex(s->arena().superblock()));
    EXPECT_FALSE(v["baseline"]["lineage"].get<std::string>().empty());
    EXPECT_FALSE(v["baseline"]["profile"].get<std::string>().empty());
    ASSERT_EQ(v["operations"].size(), 2u);
    EXPECT_EQ(v["operations"][0]["op_id"].get<std::string>(), "bridge-1");
    EXPECT_EQ(v["operations"][0]["source"].get<std::string>(), rep->set->id);
    EXPECT_EQ(v["operations"][1]["target_kind"].get<std::string>(), "passage");
    // Never overwritten.
    auto twice = x.save("rain", out.path());
    ASSERT_FALSE(twice.has_value());
    EXPECT_EQ(twice.error().code, "destination_exists");
    EXPECT_EQ(x.save("nowhere", out.path()).error().code, "unknown_branch");
}

TEST_F(RingBranches, ApplySkipsAMaskedEndpointOrWitnessWithItsReason) {
    auto s = open();
    Experiment x(*s);
    auto rep = propose(*s, ch3());
    ASSERT_TRUE(x.fork("ends", "base").has_value());
    ASSERT_TRUE(x.use("ends").has_value());
    ASSERT_TRUE(x.exclude(ExcludeKind::Passage, std::to_string(ent_[0]), {}).has_value());
    auto a = x.apply(*rep->set, only(ent_[0], ent_[10]));
    ASSERT_TRUE(a.has_value());
    EXPECT_TRUE(a->noop);
    ASSERT_EQ(a->skipped.size(), 1u);
    EXPECT_EQ(a->skipped[0].reason, "an endpoint is masked in this view");

    ASSERT_TRUE(x.fork("wits", "base").has_value());
    ASSERT_TRUE(x.use("wits").has_value());
    ASSERT_TRUE(x.exclude(ExcludeKind::Passage, std::to_string(ent_[5]), {}).has_value());
    ASSERT_TRUE(x.exclude(ExcludeKind::Passage, std::to_string(ent_[15]), {}).has_value());
    auto w = x.apply(*rep->set, only(ent_[0], ent_[10]));
    ASSERT_TRUE(w.has_value());
    EXPECT_TRUE(w->noop);
    ASSERT_EQ(w->skipped.size(), 1u);
    EXPECT_NE(w->skipped[0].reason.find("is masked"), std::string::npos) << w->skipped[0].reason;
}

TEST_F(RingBranches, AnAcceptedPairRelatedByNewerEvidenceIsSkipped) {
    auto s = open(false);
    auto rep = propose(*s, ch3());
    const Proposal* p = nullptr;
    for (const auto& q : rep->set->proposals)
        if (q.a.entity == ent_[0] && q.b.entity == ent_[10]) p = &q;
    ASSERT_NE(p, nullptr);
    const std::string id = p->id;
    ProposalStore::Transition t;
    t.actor = "reviewer";
    t.to = ProposalState::InReview;
    ASSERT_TRUE(review(*s, id, t).has_value());
    t.to = ProposalState::Accepted;
    t.rationale = "same station";
    ASSERT_TRUE(review(*s, id, t).has_value());
    // The evidence now relates the pair itself (the store is not reconciled).
    ASSERT_TRUE(link(*s, ent_[0], ent_[10], 1.0f).has_value());
    Experiment x(*s);
    ASSERT_TRUE(x.fork("later", "base").has_value());
    ASSERT_TRUE(x.use("later").has_value());
    auto store = load_proposals(*s);
    auto a = x.apply_accepted(*store, ApplyOptions{});
    ASSERT_TRUE(a.has_value()) << a.error().message;
    EXPECT_TRUE(a->noop);
    ASSERT_EQ(a->skipped.size(), 1u);
    EXPECT_EQ(a->skipped[0].reason, "the pair is already related by evidence in this view");
}

// ---- Restore: durable experiments (S3) -------------------------------------------------

namespace {

std::string read_text(const std::filesystem::path& p) {
    std::stringstream t;
    t << std::ifstream(p).rdbuf();
    return t.str();
}

void write_text(const std::filesystem::path& p, const std::string& t) {
    std::ofstream out(p, std::ios::trunc);
    out << t;
}

/// Every relation of a view with its weight and length, by entity.
std::set<std::tuple<EntityId, EntityId, int, float, float>> weighted(const core::Graph& g) {
    std::set<std::tuple<EntityId, EntityId, int, float, float>> out;
    g.for_each_edge([&](uint32_t u, const core::HalfEdge& e) {
        out.insert({g.node_entity(u), g.node_entity(e.target), static_cast<int>(e.type), e.weight, e.length});
    });
    return out;
}

bool same_witnesses(const std::vector<SourceWitness>& a, const std::vector<SourceWitness>& b) {
    if (a.size() != b.size()) return false;
    for (std::size_t i = 0; i < a.size(); ++i)
        if (a[i].entity != b[i].entity || a[i].passage != b[i].passage || a[i].roles != b[i].roles) return false;
    return true;
}

}  // namespace

TEST_F(RingBranches, ASavedExperimentReopensInAFreshSessionWithTheSameHeadViewAndWitnesses) {
    TempFile out(".json");
    std::filesystem::remove(out.path());
    std::string head;
    std::vector<SourceWitness> witnesses;
    std::set<std::tuple<EntityId, EntityId, int, float, float>> relations;
    std::vector<EntityId> masked;
    {
        auto s = open();
        Experiment x(*s);
        auto rep = propose(*s, ch3());
        ASSERT_TRUE(x.fork("rain", "base").has_value());
        ASSERT_TRUE(x.use("rain").has_value());
        ApplyOptions o = only(ent_[0], ent_[10]);
        o.op_id = "bridge-1";
        ASSERT_TRUE(x.apply(*rep->set, o).has_value());
        ASSERT_TRUE(x.fork("child", "rain").has_value());
        ASSERT_TRUE(x.use("child").has_value());
        ASSERT_TRUE(x.exclude(ExcludeKind::Passage, std::to_string(ent_[7]), {}).has_value());
        ASSERT_TRUE(x.exclude(ExcludeKind::Edge, std::to_string(ent_[3]) + "-" + std::to_string(ent_[4]), {}).has_value());
        auto saved = x.save("child", out.path());
        ASSERT_TRUE(saved.has_value()) << saved.error().message;
        head = saved->head;
        auto w = x.witnesses("child");
        ASSERT_TRUE(w.has_value());
        witnesses = *w;
        relations = weighted(**x.view("child"));
        masked = *x.masked("child");
    }
    // The witnesses name every row the operations touched, with its lineage key.
    ASSERT_FALSE(witnesses.empty());
    std::map<EntityId, std::vector<std::string>> roles;
    for (const auto& w : witnesses) {
        EXPECT_FALSE(w.passage.empty()) << w.entity;
        roles[w.entity] = w.roles;
    }
    EXPECT_NE(std::find(roles[ent_[0]].begin(), roles[ent_[0]].end(), "linked"), roles[ent_[0]].end());
    EXPECT_NE(std::find(roles[ent_[7]].begin(), roles[ent_[7]].end(), "masked"), roles[ent_[7]].end());
    EXPECT_NE(std::find(roles[ent_[3]].begin(), roles[ent_[3]].end(), "unlinked"), roles[ent_[3]].end());
    // The applied link's witness paths name their rows.
    bool witness = false;
    for (const auto& w : witnesses)
        witness = witness || std::find(w.roles.begin(), w.roles.end(), "witness") != w.roles.end();
    EXPECT_TRUE(witness);

    auto file = read_experiment(out.path());
    ASSERT_TRUE(file.has_value()) << file.error().message;
    EXPECT_TRUE(file->replayable);
    EXPECT_EQ(file->branch, "child");
    EXPECT_EQ(file->head, head);
    EXPECT_EQ(file->operations, 3u);
    EXPECT_EQ(file->digest, core::to_hex(core::Sha256::of(read_text(out.path()))));

    // A fresh session (another process in practice) reopens it.
    auto s = open();
    Experiment y(*s);
    auto r = y.restore("again", *file);
    ASSERT_TRUE(r.has_value()) << r.error().message;
    EXPECT_EQ(r->head, head);
    EXPECT_EQ(*y.head("again"), head);
    EXPECT_EQ(r->operations, 3u);
    EXPECT_EQ(r->branch, "child");
    EXPECT_TRUE(same_witnesses(r->witnesses, witnesses));
    EXPECT_EQ(weighted(**y.view("again")), relations);
    EXPECT_EQ(*y.masked("again"), masked);
    EXPECT_EQ(y.active(), "base") << "restoring selects nothing";
    // The restored branch is a normal branch: undo, compare, save again.
    auto cmp = y.compare("again", "base", {});
    ASSERT_TRUE(cmp.has_value());
    EXPECT_FALSE(cmp->added.empty());
    EXPECT_FALSE(cmp->removed.empty());
    ASSERT_TRUE(y.use("again").has_value());
    ASSERT_TRUE(y.undo().has_value());
    EXPECT_NE(*y.head("again"), head);
    ASSERT_TRUE(y.redo().has_value());
    EXPECT_EQ(*y.head("again"), head);
    TempFile again(".json");
    std::filesystem::remove(again.path());
    auto resaved = y.save("again", again.path());
    ASSERT_TRUE(resaved.has_value());
    EXPECT_EQ(resaved->head, head);

    EXPECT_EQ(y.restore("again", *file).error().code, "branch_exists");
    EXPECT_EQ(y.restore("base", *file).error().code, "invalid_name");
    EXPECT_EQ(y.restore("9x", *file).error().code, "invalid_name");
}

TEST_F(KnnBranches, ARecomputedNeighbourhoodIsRestoredWithItsWeights) {
    TempFile out(".json");
    std::filesystem::remove(out.path());
    std::set<std::tuple<EntityId, EntityId, int, float, float>> relations;
    {
        auto s = open();
        Experiment x(*s);
        ASSERT_TRUE(x.fork("rc", "base").has_value());
        ASSERT_TRUE(x.use("rc").has_value());
        ExcludeOptions rc;
        rc.mode = ExcludeMode::Recompute;
        auto r = x.exclude(ExcludeKind::Passage, std::to_string(ent_[2]), rc);
        ASSERT_TRUE(r.has_value()) << r.error().message;
        ASSERT_GT(r->relations_recomputed, 0u);
        ASSERT_TRUE(x.save("rc", out.path()).has_value());
        relations = weighted(**x.view("rc"));
    }
    auto s = open();
    Experiment y(*s);
    auto file = read_experiment(out.path());
    ASSERT_TRUE(file.has_value());
    auto r = y.restore("rc", *file);
    ASSERT_TRUE(r.has_value()) << r.error().message;
    EXPECT_EQ(weighted(**y.view("rc")), relations);
    bool recomputed = false;
    for (const auto& w : r->witnesses)
        for (const auto& role : w.roles) recomputed = recomputed || role == "recomputed";
    EXPECT_TRUE(recomputed);
}

TEST_F(RingBranches, ARecordThatDoesNotReplayIsRefusedWithItsReason) {
    TempFile out(".json");
    std::filesystem::remove(out.path());
    {
        auto s = open();
        Experiment x(*s);
        auto rep = propose(*s, ch3());
        ASSERT_TRUE(x.fork("rain", "base").has_value());
        ASSERT_TRUE(x.use("rain").has_value());
        ASSERT_TRUE(x.apply(*rep->set, only(ent_[0], ent_[10])).has_value());
        ASSERT_TRUE(x.exclude(ExcludeKind::Passage, std::to_string(ent_[7]), {}).has_value());
        ASSERT_TRUE(x.save("rain", out.path()).has_value());
    }
    const std::string text = read_text(out.path());
    const auto tampered = [&](const std::string& from, const std::string& to) {
        std::string t = text;
        const auto at = t.find(from);
        EXPECT_NE(at, std::string::npos) << from;
        if (at != std::string::npos) t.replace(at, from.size(), to);
        TempFile f(".json");
        write_text(f.path(), t);
        auto file = read_experiment(f.path());
        return file;
    };
    {
        // A reader of its own; closed before the in-place link below,
        // which no write begins under (review 6ae6cee, finding 2.2).
        auto s = open();
        Experiment y(*s);
        const auto code_of = [&](const std::expected<ExperimentFile, BranchError>& f) -> std::string {
            if (!f) return f.error().code;
            auto r = y.restore("probe", *f);
            if (r) {
                (void)y.discard("probe");
                return "restored";
            }
            return r.error().code + ": " + r.error().message;
        };
        // An operation whose recorded digest no longer matches what it rebuilds to.
        auto v = confy::Value::parse(text);
        const std::string op_digest = v["operations"][1]["digest"].get<std::string>();
        std::string flipped = op_digest;
        flipped[0] = flipped[0] == '0' ? '1' : '0';
        EXPECT_NE(code_of(tampered(op_digest, flipped)).find("record_mismatch: operation 1 rebuilds to digest"),
                  std::string::npos);
        // A head that does not follow from the operations.
        const std::string head = v["head"].get<std::string>();
        std::string other = head;
        other[5] = other[5] == 'a' ? 'b' : 'a';
        EXPECT_NE(code_of(tampered("\"head\":\"" + head + "\",\"complete\"", "\"head\":\"" + other + "\",\"complete\""))
                      .find("record_mismatch: the rebuilt head is"),
                  std::string::npos);
        // A masked row this baseline does not hold.
        const std::string masked = "\"rows_masked\":[" + std::to_string(ent_[7]) + "]";
        EXPECT_NE(code_of(tampered(masked, "\"rows_masked\":[99999]")).find("masked row 99999 is not in this baseline"),
                  std::string::npos);
        // A link to another incarnation of its row: named, not just a digest that differs.
        const auto inc_at = text.find("\"a_inc\":");
        ASSERT_NE(inc_at, std::string::npos);
        const std::string inc_field = text.substr(inc_at, text.find(',', inc_at) - inc_at);
        EXPECT_NE(code_of(tampered(inc_field, "\"a_inc\":77")).find("record_mismatch: an applied link names row"),
                  std::string::npos);
        // A record from before the replay fields: readable, not replayable.
        auto legacy = tampered("\"replay\":\"aprn/experiment-replay/1\",", "");
        ASSERT_TRUE(legacy.has_value());
        EXPECT_FALSE(legacy->replayable);
        EXPECT_NE(code_of(legacy).find("replay_unavailable: the record predates the replay fields"), std::string::npos);
        // Not a record.
        EXPECT_EQ(code_of(tampered("aprn/experiment/1", "aprn/other/1")), "invalid_record");
        TempFile none(".json");
        EXPECT_EQ(read_experiment(none.path().string() + ".none").error().code, "io");
        // The untouched record restores.
        EXPECT_EQ(code_of(read_experiment(out.path())), "restored");
    }

    // Another baseline: inspection only, with the prerequisites named.
    {
        auto w = open(false);
        ASSERT_TRUE(w.has_value());
        ASSERT_TRUE(systems::link(*w, ent_[1], ent_[12], 0.5f).has_value());
    }
    auto s2 = open();
    Experiment z(*s2);
    auto file = read_experiment(out.path());
    ASSERT_TRUE(file.has_value());
    auto r = z.restore("late", *file);
    ASSERT_FALSE(r.has_value());
    EXPECT_EQ(r.error().code, "replay_unavailable");
    EXPECT_NE(r.error().message.find("re-execution is unavailable (missing:"), std::string::npos) << r.error().message;
    EXPECT_NE(r.error().message.find("projection " + file->projection), std::string::npos) << r.error().message;
}
