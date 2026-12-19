// ============================================================================
// Apeiron — Deleted hits (spec v1.1 T15, RET-03, ID-04)
// ============================================================================
//
// Contract under test: deleted rows are excluded from every search path
// BEFORE the top-k cut, and a recycled entity id is never answered with
// its previous incarnation's index node.
//
//   Core (HNSWIndex::search — the single path every adapter calls):
//     - a destroyed entity's node is never emitted, even unretired
//       (legacy index, raw EntityManager::destroy);
//     - a retired node is never emitted, even when its id is alive again;
//     - k results are still returned while enough live nodes exist;
//     - duplicate vectors: deleting one copy returns the other.
//   Session: curation delete retires the node; query its vector at k=1
//     and k=4; recycle the slot; the old vector never answers with id 0.
//   CLI: `aprn query` (index-only, no adjacency built) agrees.
//
// The Python and Rust adapters call the same HNSWIndex::search through
// nanobind and the C ABI; their own suites check the wrapper.
// ============================================================================

#include "apeiron/Apeiron.hpp"

#include "apeiron/bindings/apeiron_c.h"
#include "apeiron/bindings/apeiron_v2.h"
#include "apeiron/query/Cql2Session.hpp"
#include "test_helpers.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <map>
#include <random>
#include <set>
#include <string>
#include <sys/wait.h>
#include <vector>

using namespace apeiron;
using apeiron::test::TempFile;

namespace {

std::vector<float> rand_vec(std::size_t dim, uint64_t seed) {
    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<float> d(-1.0f, 1.0f);
    std::vector<float> v(dim);
    for (auto& x : v) x = d(rng);
    return v;
}

bool contains(const std::vector<core::SearchResult>& rs, EntityId id) {
    return std::any_of(rs.begin(), rs.end(),
                       [&](const auto& r) { return r.entity_id == id; });
}

bool unique_ids(const std::vector<core::SearchResult>& rs) {
    std::set<EntityId> s;
    for (const auto& r : rs) s.insert(r.entity_id);
    return s.size() == rs.size();
}

std::filesystem::path aprn_binary() {
    std::error_code ec;
    const auto self = std::filesystem::read_symlink("/proc/self/exe", ec);
    if (ec) return {};
    const auto bin = self.parent_path() / "bin" / "aprn";
    return std::filesystem::exists(bin) ? bin : std::filesystem::path{};
}

std::pair<int, std::string> run_cli(const std::string& args) {
    const auto bin = aprn_binary();
    if (bin.empty()) return {-1, {}};
    const std::string cmd = "\"" + bin.string() + "\" " + args + " 2>&1";
    FILE* pipe = popen(cmd.c_str(), "r");
    if (pipe == nullptr) return {-1, {}};
    std::string out;
    char buf[4096];
    std::size_t n = 0;
    while ((n = std::fread(buf, 1, sizeof(buf), pipe)) > 0) out.append(buf, n);
    const int status = pclose(pipe);
    return {WIFEXITED(status) ? WEXITSTATUS(status) : -1, out};
}

} // namespace

// ---- Core: HNSWIndex over an in-memory vector table --------------------------

class DeletedHitsIndexTest : public ::testing::Test {
protected:
    static constexpr std::size_t kDim = 16;
    static constexpr uint32_t kN = 200;
    TempFile tmp_;
    std::unique_ptr<core::HyperArena> arena_;
    std::unique_ptr<core::HNSWIndex> idx_;
    std::map<EntityId, std::vector<float>> vecs_;

    void SetUp() override {
        core::ArenaOptions opts{};
        opts.path = tmp_.path();
        opts.size_mb = 16;
        opts.entity_capacity = 1000;
        arena_ = std::make_unique<core::HyperArena>(opts);
        core::HNSWConfig cfg{};
        cfg.dim = kDim;
        cfg.M = 8;
        cfg.ef_construction = 64;
        cfg.ef_search = 16;
        cfg.seed = 7;
        idx_ = std::make_unique<core::HNSWIndex>(
            *arena_, cfg, [this](EntityId e) -> const float* {
                auto it = vecs_.find(e);
                return it == vecs_.end() ? nullptr : it->second.data();
            });
        for (uint32_t i = 0; i < kN; ++i) {
            const auto eid = arena_->entities().allocate();
            ASSERT_TRUE(eid.has_value());
            vecs_[*eid] = rand_vec(kDim, 1000 + i);
            // Entity 1 duplicates entity 0's vector exactly.
            if (*eid == 1) vecs_[1] = vecs_[0];
            ASSERT_TRUE(idx_->insert(*eid).has_value());
        }
    }
};

TEST_F(DeletedHitsIndexTest, DestroyedEntityIsNeverEmittedEvenUnretired) {
    // Raw destroy (no retirement): the liveness check alone excludes it.
    ASSERT_TRUE(contains(idx_->search(vecs_[5].data(), 1), 5));
    ASSERT_TRUE(arena_->entities().destroy(5));
    for (std::size_t k : {1u, 4u, 10u}) {
        const auto rs = idx_->search(vecs_[5].data(), k);
        EXPECT_EQ(rs.size(), k);
        EXPECT_FALSE(contains(rs, 5)) << "k=" << k;
        EXPECT_TRUE(unique_ids(rs));
    }
}

TEST_F(DeletedHitsIndexTest, RetiredNodeIsNeverEmittedAfterRecycle) {
    const auto old_vec = vecs_[5];
    EXPECT_EQ(idx_->retire_entity(5), 1u);
    EXPECT_EQ(idx_->retire_entity(5), 0u);  // idempotent
    ASSERT_TRUE(arena_->entities().destroy(5));
    // Recycle: the free stack hands id 5 straight back. Its vector slot
    // still holds the old embedding (nothing overwrote it), so only the
    // retired flag stops the old node answering for the new incarnation.
    const auto again = arena_->entities().allocate();
    ASSERT_TRUE(again.has_value());
    ASSERT_EQ(*again, 5u);
    for (std::size_t k : {1u, 4u}) {
        const auto rs = idx_->search(old_vec.data(), k);
        EXPECT_EQ(rs.size(), k);
        EXPECT_FALSE(contains(rs, 5)) << "k=" << k;
    }
    // Re-indexing the new incarnation makes it findable again — once.
    vecs_[5] = rand_vec(kDim, 99);
    ASSERT_TRUE(idx_->insert(5).has_value());
    const auto rs = idx_->search(vecs_[5].data(), 4);
    ASSERT_FALSE(rs.empty());
    EXPECT_EQ(rs[0].entity_id, 5u);
    EXPECT_TRUE(unique_ids(rs));
}

TEST_F(DeletedHitsIndexTest, DuplicateVectorSurvivesItsTwinsDeletion) {
    auto rs = idx_->search(vecs_[0].data(), 2);
    ASSERT_EQ(rs.size(), 2u);
    EXPECT_TRUE(contains(rs, 0) && contains(rs, 1));
    (void)idx_->retire_entity(0);
    ASSERT_TRUE(arena_->entities().destroy(0));
    rs = idx_->search(vecs_[0].data(), 1);
    ASSERT_EQ(rs.size(), 1u);
    EXPECT_EQ(rs[0].entity_id, 1u);
    EXPECT_FLOAT_EQ(rs[0].distance, 0.0f);
}

TEST_F(DeletedHitsIndexTest, HeavyDeletionStillFillsKFromLiveNodes) {
    // Delete the 60 nearest neighbours of a query — more than ef_search —
    // so a single beam would underfill; the widened beam must not.
    const auto q = rand_vec(kDim, 4242);
    const auto near = idx_->search(q.data(), 60, 200);
    ASSERT_EQ(near.size(), 60u);
    for (const auto& r : near) {
        (void)idx_->retire_entity(r.entity_id);
        ASSERT_TRUE(arena_->entities().destroy(r.entity_id));
    }
    const auto rs = idx_->search(q.data(), 10);
    EXPECT_EQ(rs.size(), 10u);
    for (const auto& r : rs) {
        EXPECT_TRUE(arena_->entities().is_alive(r.entity_id));
        EXPECT_FALSE(contains(near, r.entity_id));
    }
}

TEST_F(DeletedHitsIndexTest, EveryNodeDeadReturnsEmpty) {
    for (EntityId e = 0; e < kN; ++e) ASSERT_TRUE(arena_->entities().destroy(e));
    EXPECT_TRUE(idx_->search(vecs_[3].data(), 4).empty());
}

TEST_F(DeletedHitsIndexTest, RetiredFlagPersistsAcrossReattach) {
    (void)idx_->retire_entity(7);
    arena_->flush();
    core::HNSWConfig cfg{};
    cfg.dim = kDim;
    core::HNSWIndex again(*arena_, cfg, [this](EntityId e) -> const float* {
        return vecs_.at(e).data();
    });
    EXPECT_TRUE(again.node_retired(7));  // node 7 holds entity 7
    EXPECT_FALSE(contains(again.search(vecs_[7].data(), 4), 7));
}

// ---- Session + CLI: an ingested arena -------------------------------------------

class DeletedHitsSessionTest : public ::testing::Test {
protected:
    static constexpr uint32_t kDim = 8;
    TempFile arena_file_;
    std::vector<float> vec0_;
    EntityId neighbour_ = 0;
    std::string text0_;
    std::string key0_;  ///< The first 24 characters of row 0's passage key
    std::string full_key0_;

    void SetUp() override {
        core::ArenaOptions opts;
        opts.path = arena_file_.path();
        opts.size_mb = 8;
        opts.entity_capacity = 1024;
        core::HyperArena arena(opts);
        TempFile doc(".txt");
        {
            std::ofstream out(doc.path());
            for (int i = 0; i < 20; ++i)
                out << "This is sentence number " << i << " in our test document. ";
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
        ASSERT_GT(r->entities_stored, 5u);
        ASSERT_TRUE(core::EdgeStore::save_graph(arena, pipeline.graph()).ok);
        arena.flush();
    }

    void TearDown() override {
        std::filesystem::remove(systems::provenance_log_path(arena_file_.path()));
    }

    std::optional<ArenaSession> open(bool read_only) {
        ArenaSession::Options o;
        o.read_only = read_only;
        return ArenaSession::open(arena_file_.string(), o);
    }

    void delete_zero() {
        auto s = open(false);
        ASSERT_TRUE(s.has_value());
        const float* v = s->get_vector(0);
        ASSERT_NE(v, nullptr);
        vec0_.assign(v, v + kDim);
        ASSERT_EQ(s->hnsw().search(vec0_.data(), 1).at(0).entity_id, 0u);
        // Before the delete: the nearest other row (whose neighbourhood
        // holds row 0), row 0's text, and row 0's passage key as CQL 2
        // reports it.
        neighbour_ = s->hnsw().search(vec0_.data(), 2).at(1).entity_id;
        text0_ = std::string(s->get_text(0));
        {
            query::cql2::Session q(*s, {});
            const auto r = q.run("NEAREST " + std::to_string(neighbour_) + " k=8", false);
            ASSERT_TRUE(r.complete);
            const auto& t = r.outcomes.back().text;
            const auto at = t.find(". row 0  ");
            ASSERT_NE(at, std::string::npos) << "row 0 is near its nearest neighbour: " << t;
            key0_ = t.substr(at + 9, 24);
            ASSERT_EQ(key0_.size(), 24u);
            const auto& j = r.outcomes.back().json;
            const auto k = j.find(key0_);
            ASSERT_NE(k, std::string::npos);
            full_key0_ = j.substr(k, j.find('"', k) - k);
        }
        ASSERT_TRUE(systems::delete_entity(*s, 0).has_value());
        EXPECT_TRUE(s->hnsw().node_retired(0) ||
                    !s->hnsw().node_eligible(0));
        // Same session, immediately after the delete.
        EXPECT_FALSE(contains(s->hnsw().search(vec0_.data(), 4), 0));
    }
};

TEST_F(DeletedHitsSessionTest, QueryDeletedVectorAtK1AndK4) {
    delete_zero();
    auto s = open(true);
    ASSERT_TRUE(s.has_value());
    for (std::size_t k : {1u, 4u}) {
        const auto rs = s->hnsw().search(vec0_.data(), k);
        EXPECT_EQ(rs.size(), k);
        EXPECT_FALSE(contains(rs, 0)) << "k=" << k;
        for (const auto& r : rs) EXPECT_TRUE(s->arena().entities().is_alive(r.entity_id));
    }
}

TEST_F(DeletedHitsSessionTest, RecycledSlotIsNotAnsweredByTheOldNode) {
    delete_zero();
    {
        core::ArenaOptions opts;
        opts.path = arena_file_.path();
        opts.create_if_missing = false;
        core::HyperArena arena(opts);
        const auto again = arena.entities().allocate();
        ASSERT_TRUE(again.has_value());
        ASSERT_EQ(*again, 0u);  // the slot came back
        arena.flush();
    }
    auto s = open(true);
    ASSERT_TRUE(s.has_value());
    EXPECT_FALSE(contains(s->hnsw().search(vec0_.data(), 4), 0));
}

TEST_F(DeletedHitsSessionTest, CliQueryExcludesTheDeletedRow) {
    if (aprn_binary().empty()) GTEST_SKIP() << "build/bin/aprn not found";
    delete_zero();
    TempFile matrix(".bin");
    {
        std::ofstream out(matrix.path(), std::ios::binary);
        const uint32_t count = 1, dim = kDim;
        out.write(reinterpret_cast<const char*>(&count), sizeof(count));
        out.write(reinterpret_cast<const char*>(&dim), sizeof(dim));
        out.write(reinterpret_cast<const char*>(vec0_.data()),
                  static_cast<std::streamsize>(vec0_.size() * sizeof(float)));
    }
    for (int k : {1, 4}) {
        auto [rc, out] = run_cli("query \"" + arena_file_.string() + "\" \"" +
                                 matrix.string() + "\" -k " + std::to_string(k) +
                                 " --json");
        ASSERT_EQ(rc, 0) << out;
        EXPECT_EQ(out.find("\"rows\":[[0,"), std::string::npos) << out;
        EXPECT_EQ(out.find(",[0,"), std::string::npos) << out;
        // k rows came back: each row is "[entity,distance]".
        std::size_t rows = 0;
        for (std::size_t p = out.find("\"rows\":["); p != std::string::npos;
             p = out.find(",[", p + 1)) {
            ++rows;
        }
        EXPECT_EQ(rows, static_cast<std::size_t>(k)) << out;
    }
}

// ---- T15 through every adapter (spec Part 20; ID-04, RET-03) -----------------
// The deleted row stays out of every surface that answers a nearest or text
// query: the C ABI, the v2 C ABI, and CQL 2's dense, exact, lexical and
// hybrid search, NEAREST and EXPLORE's graph expansion. Python's ctypes layer
// and Rust are covered in their own suites.

TEST_F(DeletedHitsSessionTest, TheCAbiAttachedIndexExcludesTheDeletedRow) {
    delete_zero();
    aprn_arena_t* arena = aprn_arena_open(arena_file_.string().c_str(), 0, 0, 0, 1);
    ASSERT_NE(arena, nullptr);
    aprn_hnsw_t* idx = aprn_hnsw_create(arena, kDim, 0, 0, 0);
    ASSERT_NE(idx, nullptr);
    for (std::size_t k : {1u, 4u}) {
        std::vector<aprn_search_result_t> out(k);
        const uint32_t n = aprn_hnsw_search(idx, vec0_.data(), k, out.data());
        EXPECT_EQ(n, k);
        for (uint32_t i = 0; i < n; ++i) EXPECT_NE(out[i].entity_id, 0u) << "k=" << k;
    }
    aprn_hnsw_destroy(idx);
    aprn_arena_destroy(arena);
}

TEST_F(DeletedHitsSessionTest, EveryCql2RetrievalLeavesTheDeletedRowOut) {
    delete_zero();
    auto s = open(true);
    ASSERT_TRUE(s.has_value());
    query::cql2::Session q(*s, {});
    // Row 0's own words: lexically it would be the best match.
    std::string words = text0_.substr(0, 60);
    for (auto& c : words)
        if (c == '"' || c == '\\') c = ' ';
    const std::vector<std::string> statements = {
        "NEAREST " + std::to_string(neighbour_) + " k=8",
        "SEARCH \"" + words + "\" k=4 mode=lexical",
        "SEARCH \"" + words + "\" k=4 mode=dense",
        "SEARCH \"" + words + "\" k=4 mode=exact",
        "SEARCH \"" + words + "\" k=4 mode=hybrid",
        "EXPLORE \"" + words + "\" k=8 hops=2 mode=lexical",
        "EXPLORE \"" + words + "\" k=8 hops=2 mode=dense",
    };
    for (const auto& st : statements) {
        const auto r = q.run(st, false);
        const auto& o = r.outcomes.back();
        ASSERT_TRUE(r.complete) << st << ": " << o.json;
        // Rows are numbered by graph position, which the delete compacts:
        // the deleted passage is known by its key.
        EXPECT_EQ(o.json.find(key0_), std::string::npos) << st << ": " << o.text;
        EXPECT_NE(o.json.find("\"passage_id\""), std::string::npos) << st << " returned no rows";
    }
    // The deleted passage is not a query origin either.
    ASSERT_GT(full_key0_.size(), key0_.size());
    const auto r = q.run("NEAREST \"" + full_key0_ + "\" k=4", false);
    EXPECT_FALSE(r.complete) << r.outcomes.back().json;
    EXPECT_NE(r.outcomes.back().json.find("\"code\":\"UNKNOWN_NODE\""), std::string::npos) << r.outcomes.back().json;
}

TEST_F(DeletedHitsSessionTest, TheV2AbiLeavesTheDeletedRowOut) {
    delete_zero();
    const std::string path = arena_file_.string();
    const auto bytes = [](const std::string& t) { return aprn_v2_bytes{reinterpret_cast<const uint8_t*>(t.data()), t.size()}; };
    aprn_v2_options o{};
    o.struct_size = sizeof(aprn_v2_options);
    o.abi_major = APRN_V2_ABI_MAJOR;
    aprn_v2_session* session = nullptr;
    aprn_v2_result* error = nullptr;
    ASSERT_EQ(aprn_v2_open(bytes(path), &o, &session, &error), 0);
    for (const std::string& cql : {"NEAREST " + std::to_string(neighbour_) + " k=8",
                                  std::string("SEARCH \"sentence number 0\" k=4 mode=lexical")}) {
        aprn_v2_result* r = nullptr;
        EXPECT_EQ(aprn_v2_execute(session, bytes(cql), nullptr, &r), 0) << cql;
        aprn_v2_bytes b{};
        ASSERT_EQ(aprn_v2_result_json(r, &b), 0);
        const std::string json(reinterpret_cast<const char*>(b.data), b.size);
        EXPECT_NE(json.find("\"passage_id\""), std::string::npos) << cql << ": " << json;
        EXPECT_EQ(json.find(key0_), std::string::npos) << cql << ": " << json;
        aprn_v2_result_release(r);
    }
    aprn_v2_close(session);
    aprn_v2_result_release(error);
}

TEST_F(DeletedHitsSessionTest, Cql1NearestAndSearchLeaveTheDeletedRowOut) {
    // Dialect 1, the one the agent backend runs: node ids are local to the
    // view (the delete compacts them), so each row is mapped back to its
    // entity before the check.
    delete_zero();
    auto s = open(true);
    ASSERT_TRUE(s.has_value());
    EXPECT_FALSE(s->node_of(0).has_value()) << "the deleted entity has no node";
    const auto origin = s->node_of(neighbour_);
    ASSERT_TRUE(origin.has_value());
    query::Executor exec(s->executor_context());
    std::string words = text0_.substr(0, 40);
    for (auto& c : words)
        if (c == '"' || c == '\\') c = ' ';
    for (const std::string& st : {"NEAREST " + std::to_string(*origin) + " k=8", "SEARCH \"" + words + "\" k=4"}) {
        const auto r = exec.run(st);
        ASSERT_TRUE(r.success) << st << ": " << r.message;
        const auto* rows = std::get_if<std::vector<query::NodeRow>>(&r.data);
        ASSERT_NE(rows, nullptr) << st;
        ASSERT_FALSE(rows->empty()) << st;
        for (const auto& row : *rows) {
            const EntityId e = s->entity_of(row.node_id);
            EXPECT_NE(e, 0u) << st << ": node " << row.node_id;
            EXPECT_TRUE(s->arena().entities().is_alive(e)) << st << ": node " << row.node_id;
        }
    }
}
