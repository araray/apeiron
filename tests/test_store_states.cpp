// ============================================================================
// Apeiron — Edge-store states (spec v1.1 T14, STO-04, GRA-04)
// ============================================================================
//
// Contract under test: the reader distinguishes the store's states and
// never silently reconstructs curated state.
//
//   absent           legacy arena, no store carved     → derived k-NN, labelled
//   unsaved          carved, zero records, no commit   → derived k-NN, labelled
//                    flag (every pre-wave-16 writer)      (version gate: old
//                                                          files keep meaning)
//   committed-empty  zero records + commit flag        → zero arcs; only an
//                                                          explicit op adds one
//   populated        records verified in full          → loaded as stored
//   invalid          a bad record or header            → withheld: zero arcs,
//                                                          and no writer may
//                                                          overwrite the store
//
// "No writer" covers curation (link / unlink / delete), session ingest
// (insert / load), persist_edges, a raw EdgeStore::save_graph and the
// raw-ingest merge (IngestPipeline::ingest_file over a populated arena).
// ============================================================================

#include "apeiron/Apeiron.hpp"
#include "apeiron/core/Trace.hpp"

#include "test_helpers.hpp"

#include <gtest/gtest.h>

#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <optional>
#include <string>
#include <vector>

using namespace apeiron;
using apeiron::test::TempFile;
using GS = ArenaSession::GraphSource;
using State = core::EdgeStore::State;

namespace {

constexpr uint32_t kDim = 8;

std::vector<std::byte> store_bytes(core::HyperArena& arena) {
    const auto& sb = arena.superblock();
    if (!core::EdgeStore::present(sb)) return {};
    const auto* base = arena.graph_base() + (sb.edge_store_offset - sb.graph_offset);
    return {base, base + sb.edge_store_used};
}

} // namespace

class StoreStatesTest : public ::testing::Test {
protected:
    TempFile arena_file_;
    TempFile doc_{".txt"};
    uint32_t n_ = 0;

    void SetUp() override {
        std::ofstream out(doc_.path());
        for (int i = 0; i < 20; ++i) {
            out << "This is sentence number " << i << " in our test document. ";
        }
    }

    void TearDown() override {
        std::filesystem::remove(systems::provenance_log_path(arena_file_.path()));
    }

    systems::IngestConfig ingest_config() const {
        systems::IngestConfig cfg;
        cfg.chunk.chunk_size = 96;
        cfg.chunk.chunk_overlap = 16;
        cfg.chunk.min_chunk_len = 16;
        cfg.build_graph = true;
        cfg.graph_k = 3;
        cfg.hnsw.dim = kDim;
        cfg.hnsw.seed = 42;
        return cfg;
    }

    /// Ingest the document. `save` decides what the store holds:
    /// nullopt = no store (legacy), false = committed empty, true = the
    /// pipeline's k-NN graph.
    void build(std::optional<bool> save) {
        core::ArenaOptions opts;
        opts.path = arena_file_.path();
        opts.size_mb = 8;
        opts.entity_capacity = 1024;
        core::HyperArena arena(opts);
        systems::IngestPipeline pipeline(
            arena, std::make_unique<systems::StubEmbeddingProvider>(kDim, 42),
            ingest_config());
        auto r = pipeline.ingest_file(doc_.path());
        ASSERT_TRUE(r.has_value()) << r.error();
        n_ = r->entities_stored;
        ASSERT_GT(n_, 4u);
        if (save.has_value()) {
            core::Graph empty(n_);
            auto saved = core::EdgeStore::save_graph(
                arena, *save ? pipeline.graph() : empty);
            ASSERT_TRUE(saved.ok) << saved.error;
        }
        arena.flush();
    }

    /// Mutate the raw arena (superblock and/or store bytes), then flush.
    template <typename F>
    void tamper(F&& f) {
        core::ArenaOptions opts;
        opts.path = arena_file_.path();
        opts.create_if_missing = false;
        core::HyperArena arena(opts);
        f(arena);
        arena.flush();
    }

    /// Rewrite the superblock as a pre-T2-01 (legacy) arena: no store.
    void make_legacy() {
        tamper([](core::HyperArena& a) {
            auto& sb = a.superblock();
            sb.edge_store_offset = 0;
            sb.edge_store_capacity = 0;
            sb.edge_store_used = 0;
            sb.edge_count = 0;
            sb.edge_record_size = 0;
            sb.sb_flags = 0;
        });
    }

    core::EdgeStore::Record* record(core::HyperArena& arena, std::size_t i) {
        auto& sb = arena.superblock();
        auto* base = arena.graph_base() + (sb.edge_store_offset - sb.graph_offset);
        return reinterpret_cast<core::EdgeStore::Record*>(base) + i;
    }

    std::optional<ArenaSession> open(bool read_only) {
        ArenaSession::Options o;
        o.read_only = read_only;
        o.graph_k = 3;
        return ArenaSession::open(arena_file_.string(), o);
    }

    State state() {
        core::ArenaOptions opts;
        opts.path = arena_file_.path();
        opts.create_if_missing = false;
        opts.read_only = true;
        core::HyperArena arena(opts);
        return core::EdgeStore::classify(arena.superblock());
    }

    std::vector<std::byte> snapshot_store() {
        core::ArenaOptions opts;
        opts.path = arena_file_.path();
        opts.create_if_missing = false;
        opts.read_only = true;
        core::HyperArena arena(opts);
        return store_bytes(arena);
    }
};

// ---- Readable states ---------------------------------------------------------

TEST_F(StoreStatesTest, AbsentStoreDerivesALabelledProjection) {
    build(std::nullopt);
    make_legacy();
    ASSERT_EQ(state(), State::Absent);
    auto s = open(true);
    ASSERT_TRUE(s.has_value());
    EXPECT_EQ(s->graph_source(), GS::Derived);
    EXPECT_NE(s->graph_source_detail().find("absent"), std::string::npos);
    EXPECT_GT(s->graph().num_edges(), 0u);
}

TEST_F(StoreStatesTest, LegacyZeroCountStaysAmbiguousNotEmpty) {
    // Every writer before wave 16 left sb_flags at 0. A zero count from one
    // of them is ambiguous; the version gate keeps the historical reading.
    build(true);
    tamper([](core::HyperArena& a) {
        auto& sb = a.superblock();
        sb.edge_count = 0;
        sb.edge_store_used = 0;
        sb.sb_flags = 0;
    });
    ASSERT_EQ(state(), State::Unsaved);
    {
        auto s = open(false);
        ASSERT_TRUE(s.has_value());
        EXPECT_EQ(s->graph_source(), GS::Derived);
        EXPECT_NE(s->graph_source_detail().find("unsaved"), std::string::npos);
        EXPECT_GT(s->graph().num_edges(), 0u);
    }
    // A writable open derives in memory only: nothing was committed.
    EXPECT_EQ(state(), State::Unsaved);
}

TEST_F(StoreStatesTest, CommittedEmptyLoadsZeroArcsAndNeverDerives) {
    build(false);
    ASSERT_EQ(state(), State::CommittedEmpty);
    {
        auto s = open(false);
        ASSERT_TRUE(s.has_value());
        EXPECT_EQ(s->graph_source(), GS::CommittedEmpty);
        EXPECT_EQ(s->graph().num_nodes(), n_);
        EXPECT_EQ(s->graph().num_edges(), 0u);
        // Only an explicit operation adds an edge.
        ASSERT_TRUE(systems::link(*s, s->entity_of(0), s->entity_of(1), 0.5f)
                        .has_value());
    }
    auto s = open(true);
    ASSERT_TRUE(s.has_value());
    EXPECT_EQ(s->graph_source(), GS::Loaded);
    EXPECT_EQ(s->graph().num_edges(), 2u);  // the link, both directions
}

TEST_F(StoreStatesTest, NoteOnCommittedEmptyKeepsItEmpty) {
    build(false);
    {
        auto s = open(false);
        ASSERT_TRUE(s.has_value());
        ASSERT_TRUE(systems::add_note(*s, s->entity_of(0), "x").has_value());
    }
    EXPECT_EQ(state(), State::CommittedEmpty);
}

TEST_F(StoreStatesTest, RawIngestMergeOverCommittedEmptyDerivesOnlyNewEdges) {
    build(false);
    {
        core::ArenaOptions opts;
        opts.path = arena_file_.path();
        opts.create_if_missing = false;
        core::HyperArena arena(opts);
        TempFile more(".txt");
        {
            std::ofstream out(more.path());
            out << "A completely different passage about rivers and stone. "
                   "Another sentence that should become its own chunk.";
        }
        systems::IngestPipeline pipeline(
            arena, std::make_unique<systems::StubEmbeddingProvider>(kDim, 42),
            ingest_config());
        auto r = pipeline.ingest_file(more.path());
        ASSERT_TRUE(r.has_value()) << r.error();
        arena.flush();
    }
    auto s = open(true);
    ASSERT_TRUE(s.has_value());
    // No arc may join two OLD nodes: the committed-empty old set was never
    // re-derived. (New nodes gain k-NN edges, possibly to old ones.)
    s->graph().for_each_edge([&](uint32_t src, const core::HalfEdge& e) {
        EXPECT_FALSE(src < n_ && e.target < n_)
            << "derived edge " << src << "->" << e.target
            << " over the committed-empty store";
    });
}

TEST_F(StoreStatesTest, PopulatedStoreLoadsVerified) {
    build(true);
    ASSERT_EQ(state(), State::Populated);
    auto s = open(true);
    ASSERT_TRUE(s.has_value());
    EXPECT_EQ(s->graph_source(), GS::Loaded);
    EXPECT_GT(s->graph().num_edges(), 0u);
}

TEST_F(StoreStatesTest, FreshArenaWithoutSaveIsUnsavedNotEmpty) {
    // A fresh arena carves its store at creation; ingest without a save
    // leaves it unsaved, which still derives (it was never committed).
    build(std::nullopt);
    ASSERT_EQ(state(), State::Unsaved);
    auto s = open(true);
    ASSERT_TRUE(s.has_value());
    EXPECT_EQ(s->graph_source(), GS::Derived);
    EXPECT_GT(s->graph().num_edges(), 0u);
}

TEST_F(StoreStatesTest, LegacyMigrationCommitsTheDerivedStore) {
    build(std::nullopt);
    make_legacy();
    { auto s = open(false); ASSERT_TRUE(s.has_value()); }
    EXPECT_EQ(state(), State::Populated);
}

// ---- Withheld: a store that fails verification ---------------------------------

class WithheldStoreTest : public StoreStatesTest,
                          public ::testing::WithParamInterface<int> {
protected:
    void corrupt() {
        build(true);
        tamper([this](core::HyperArena& a) {
            switch (GetParam()) {
            case 0: record(a, 1)->weight = std::numeric_limits<float>::quiet_NaN(); break;
            case 1: record(a, 0)->dst = 900; break;  // beyond the live count
            case 2: record(a, 2)->type = static_cast<core::EdgeType>(77); break;
            case 3: a.superblock().edge_store_used += 8; break;  // header lies
            }
        });
    }
};

TEST_P(WithheldStoreTest, ViewIsWithheldAndNoWriterOverwritesTheStore) {
    corrupt();
    const auto before = snapshot_store();
    ASSERT_FALSE(before.empty());
    {
        auto s = open(false);
        ASSERT_TRUE(s.has_value());
        EXPECT_EQ(s->graph_source(), GS::Withheld);
        EXPECT_FALSE(s->graph_source_detail().empty());
        EXPECT_EQ(s->graph().num_edges(), 0u);
        EXPECT_EQ(s->committed_graph(), nullptr);

        const auto a = s->entity_of(0), b = s->entity_of(1);
        EXPECT_FALSE(systems::link(*s, a, b, 0.5f).has_value());
        EXPECT_FALSE(systems::unlink(*s, a, b).has_value());
        EXPECT_FALSE(systems::delete_entity(*s, b).has_value());
        EXPECT_TRUE(s->arena().entities().is_alive(b));
        EXPECT_FALSE(s->persist_edges());
        std::vector<float> vec(kDim, 0.25f);
        EXPECT_FALSE(s->insert_node("new", vec, true, "", false).has_value());
        // Field edits do not touch the store and stay allowed.
        {
            auto note = systems::add_note(*s, a, "recovery note");
            EXPECT_TRUE(note.has_value()) << note.error();
        }
    }
    // No session writer touched the store.
    EXPECT_EQ(snapshot_store(), before);

    // The raw save_graph backstop is bounded by entity_capacity (a delete
    // retires its entity before the rewrite), so an endpoint corruption
    // below capacity is caught by the session and merge gates instead.
    if (GetParam() != 1) {
        core::ArenaOptions opts;
        opts.path = arena_file_.path();
        opts.create_if_missing = false;
        core::HyperArena arena(opts);
        core::Graph g(n_);
        EXPECT_FALSE(core::EdgeStore::save_graph(arena, g).ok);
        EXPECT_EQ(store_bytes(arena), before);
    }
}

// The open traces its verification: the records checked, and status
// withheld for a store that fails (ok, the default, for one that passes).
TEST_P(WithheldStoreTest, VerificationIsTracedAsWithheld) {
    corrupt();
    core::trace_reset();
    core::trace_capture(true);
    ASSERT_TRUE(open(true).has_value());
    std::string line;
    for (const auto& l : core::trace_captured())
        if (l.find("\"stage\":\"validation\"") != std::string::npos) line = l;
    core::trace_capture(false);
    core::trace_reset();
    EXPECT_NE(line.find("\"status\":\"withheld\""), std::string::npos) << line;
    EXPECT_NE(line.find("\"counters\":{\"records\":"), std::string::npos) << line;
}

TEST_P(WithheldStoreTest, RawIngestMergeRefusesBeforeWriting) {
    corrupt();
    const auto before = snapshot_store();
    core::ArenaOptions opts;
    opts.path = arena_file_.path();
    opts.create_if_missing = false;
    core::HyperArena arena(opts);
    const auto entities_before = arena.superblock().entity_count;
    systems::IngestPipeline pipeline(
        arena, std::make_unique<systems::StubEmbeddingProvider>(kDim, 42),
        ingest_config());
    auto r = pipeline.ingest_file(doc_.path());
    EXPECT_FALSE(r.has_value());
    EXPECT_EQ(arena.superblock().entity_count, entities_before);
    EXPECT_EQ(store_bytes(arena), before);
}

std::string corruption_name(const ::testing::TestParamInfo<int>& info) {
    static const char* const names[] = {"NonFiniteWeight", "EndpointOutOfRange",
                                        "UnknownType", "InconsistentHeader"};
    return names[info.param];
}

INSTANTIATE_TEST_SUITE_P(Corruptions, WithheldStoreTest,
                         ::testing::Values(0, 1, 2, 3), corruption_name);
