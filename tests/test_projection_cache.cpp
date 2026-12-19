// ============================================================================
// Apeiron — the S1 projection sidecar (spec v1.1 "Fast opening without a
// second source of truth", STO-02)
// ============================================================================
//
// Contract under test: the sidecar is disposable and never a second source
// of truth. A missing, stale or invalid sidecar is a miss and the graph is
// derived as without one; a hit yields exactly the graph a fresh
// derivation yields, neighbour order included; any change to the arena file
// or to the recipe makes it stale; the codec validates every field.
// ============================================================================

#include "apeiron/Apeiron.hpp"
#include "apeiron/core/Metrics.hpp"
#include "apeiron/core/ProjectionCache.hpp"
#include "apeiron/core/Trace.hpp"
#include "apeiron/query/Cql2Session.hpp"
#include "apeiron/systems/Lineage.hpp"

#include "test_helpers.hpp"

#include <gtest/gtest.h>

#include <confy/Value.hpp>

#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <limits>
#include <map>
#include <random>
#include <set>
#include <tuple>
#include <optional>
#include <string>
#include <vector>

using namespace apeiron;
using apeiron::test::TempFile;
using core::CsrProjection;
using core::ProjectionArc;
using core::SidecarState;

namespace {

constexpr uint32_t kDim = 8;

/// Every visible half-edge of every row, in adjacency order.
std::vector<std::vector<std::tuple<uint32_t, float, float, float, int>>> lists(const core::Graph& g) {
    std::vector<std::vector<std::tuple<uint32_t, float, float, float, int>>> out(g.num_nodes());
    for (uint32_t u = 0; u < g.num_nodes(); ++u)
        for (const auto& e : g.neighbors(u))
            out[u].emplace_back(e.target, e.weight, e.length, e.conductivity, static_cast<int>(e.type));
    return out;
}

core::Sha256::Digest key_of(std::string_view s) { return core::Sha256::of(s); }

/// A symmetric three-row projection: 0-1, 0-2 (ordinals in record order).
CsrProjection small() {
    CsrProjection p;
    p.offsets = {0, 2, 3, 4};
    p.arcs = {{1, 0.5f, 1.0f, 0}, {2, 0.25f, 3.0f, 1}, {0, 0.5f, 1.0f, 2}, {0, 0.25f, 3.0f, 3}};
    p.symmetric = true;
    return p;
}

} // namespace

// ---- The codec ------------------------------------------------------------------

TEST(ProjectionCodec, RoundTripRestoresTheAdjacencyOrder) {
    // Insertion order differs from target order in every row.
    core::Graph g(5);
    g.add_edge(0, 4, 0.9f, 0.1f, core::EdgeType::HNSW);
    g.add_edge(0, 2, 0.8f, 0.25f, core::EdgeType::HNSW);
    g.add_edge(3, 0, 0.7f, 0.5f, core::EdgeType::HNSW);
    g.add_edge(2, 1, 0.6f, 0.75f, core::EdgeType::HNSW);
    g.add_edge(4, 2, 0.5f, 1.0f, core::EdgeType::HNSW);
    g.add_edge(1, 2, 0.4f, 2.0f, core::EdgeType::HNSW);  // a repeat keeps the first arc

    const CsrProjection p = core::projection_from_graph(g, core::EdgeType::HNSW);
    EXPECT_TRUE(p.symmetric);
    EXPECT_EQ(p.rows(), 5u);
    EXPECT_EQ(p.arcs.size(), 10u);
    EXPECT_FALSE(core::validate_projection(p, 5).has_value());
    // Records are in target order; the ordinals remember the insertion order.
    EXPECT_EQ(p.arcs[0].target, 2u);
    EXPECT_EQ(p.arcs[1].target, 3u);
    EXPECT_EQ(p.arcs[2].target, 4u);
    EXPECT_EQ(p.arcs[2].edge_ordinal, 0u);

    TempFile file{".projection"};
    const auto key = key_of("k");
    ASSERT_FALSE(core::write_projection_sidecar(file.path(), key, p).has_value());
    const auto read = core::read_projection_sidecar(file.path(), key, 5);
    ASSERT_EQ(read.state, SidecarState::Hit) << read.reason;

    core::Graph back(5);
    core::projection_into_graph(read.projection, back, core::EdgeType::HNSW);
    EXPECT_EQ(lists(back), lists(g));
}

TEST(ProjectionCodec, MissingOrdinalsLoadInTargetOrderAndAsymmetryIsRecorded) {
    core::Graph g(3);
    g.add_directed_edge(0, 2, 0.5f, 1.0f, core::EdgeType::HNSW);
    g.add_directed_edge(0, 1, 0.5f, 1.0f, core::EdgeType::HNSW);
    auto p = core::projection_from_graph(g, core::EdgeType::HNSW);
    EXPECT_FALSE(p.symmetric);  // no reverse arcs
    for (auto& a : p.arcs) a.edge_ordinal = core::kMissingOrdinal;
    EXPECT_FALSE(core::validate_projection(p, 3).has_value());
    core::Graph back(3);
    core::projection_into_graph(p, back, core::EdgeType::HNSW);
    ASSERT_EQ(back.neighbors(0).size(), 2u);
    EXPECT_EQ(back.neighbors(0)[0].target, 1u);
    EXPECT_EQ(back.neighbors(0)[1].target, 2u);
}

TEST(ProjectionCodec, ValidationNamesEveryDefect) {
    const auto why = [](CsrProjection p, uint32_t rows = 3) {
        return core::validate_projection(p, rows).value_or("");
    };
    EXPECT_EQ(why(small()), "");
    EXPECT_NE(why(small(), 4).find("offsets hold 4 entries for 4 rows"), std::string::npos);
    { auto p = small(); p.offsets[0] = 1; p.offsets[1] = 2; EXPECT_NE(why(p).find("offset[0]"), std::string::npos); }
    { auto p = small(); p.offsets[3] = 3; EXPECT_NE(why(p).find("offset[N] is 3"), std::string::npos); }
    { auto p = small(); p.offsets[2] = 1; EXPECT_NE(why(p).find("decrease at row 1"), std::string::npos); }
    { auto p = small(); p.arcs[1].target = 3; EXPECT_NE(why(p).find("targets row 3 of 3"), std::string::npos); }
    { auto p = small(); std::swap(p.arcs[0], p.arcs[1]); EXPECT_NE(why(p).find("row 0 is not sorted"), std::string::npos); }
    { auto p = small(); p.arcs[0].target = 2; EXPECT_NE(why(p).find("row 0 is not sorted"), std::string::npos); }  // a repeat
    { auto p = small(); p.arcs[2].affinity = std::numeric_limits<float>::quiet_NaN();
      EXPECT_NE(why(p).find("record 2 holds a non-finite"), std::string::npos); }
    { auto p = small(); p.arcs[3].length = -1.0f; EXPECT_NE(why(p).find("record 3 holds"), std::string::npos); }
    { auto p = small(); p.arcs[3].length = std::numeric_limits<float>::infinity();
      EXPECT_NE(why(p).find("record 3 holds"), std::string::npos); }
    { auto p = small(); p.arcs[1].edge_ordinal = 0; EXPECT_NE(why(p).find("row 0 edge ordinals"), std::string::npos); }
    { auto p = small(); p.arcs[2].edge_ordinal = 3; EXPECT_NE(why(p).find("row 1 edge ordinals"), std::string::npos); }
    { auto p = small(); p.arcs[0].edge_ordinal = core::kMissingOrdinal;
      EXPECT_NE(why(p).find("row 0 mixes"), std::string::npos); }
    { auto p = small(); p.arcs[3].affinity = 0.3f;  // 2 -> 0 differs from 0 -> 2
      EXPECT_NE(why(p).find("0 -> 2 has no equal reverse arc"), std::string::npos);
      p.symmetric = false;
      EXPECT_EQ(why(p), ""); }
}

// GRA-02: both input ranks travel with each arc, and the reader holds
// them to the derivation's shape.
TEST(ProjectionCodec, InputRanksRoundTripAndAreValidated) {
    auto p = small();  // 0-1, 0-2, symmetric
    // Row 0 chose 2 then 1; row 1 chose 0; row 2 chose nothing.
    core::rank_projection(p, {{2, 1}, {0}, {}});
    ASSERT_TRUE(p.ranked);
    EXPECT_EQ(p.arcs[0].rank_out, 2u);  // 0 -> 1: 1 is row 0's second choice
    EXPECT_EQ(p.arcs[0].rank_in, 1u);   // and row 1 chose 0 first
    EXPECT_EQ(p.arcs[1].rank_out, 1u);  // 0 -> 2
    EXPECT_EQ(p.arcs[1].rank_in, 0u);   // row 2 did not choose 0
    EXPECT_EQ(p.arcs[3].rank_out, 0u);  // 2 -> 0, the mirror
    EXPECT_EQ(p.arcs[3].rank_in, 1u);
    EXPECT_FALSE(core::validate_projection(p, 3).has_value());

    TempFile file(".projection");
    const auto key = key_of("ranked");
    ASSERT_FALSE(core::write_projection_sidecar(file.path(), key, p).has_value());
    const auto r = core::read_projection_sidecar(file.path(), key, 3);
    ASSERT_EQ(r.state, SidecarState::Hit) << r.reason;
    EXPECT_TRUE(r.projection.ranked);
    for (std::size_t i = 0; i < p.arcs.size(); ++i) {
        EXPECT_EQ(r.projection.arcs[i].rank_out, p.arcs[i].rank_out) << i;
        EXPECT_EQ(r.projection.arcs[i].rank_in, p.arcs[i].rank_in) << i;
    }

    const auto why = [](const CsrProjection& q) { return core::validate_projection(q, 3).value_or(""); };
    {
        auto q = small();
        q.arcs[0].rank_out = 1;
        EXPECT_NE(why(q).find("not ranked"), std::string::npos) << why(q);
    }
    {
        auto q = p;
        q.arcs[1].rank_out = 0;
        q.arcs[3].rank_in = 0;
        EXPECT_NE(why(q).find("chosen by neither row"), std::string::npos) << why(q);
    }
    {
        auto q = p;
        q.symmetric = false;
        q.arcs[1].rank_out = 2;  // row 0 ranks both its choices second
        EXPECT_NE(why(q).find("repeats rank 2"), std::string::npos) << why(q);
    }
    {
        auto q = p;
        q.arcs[2].rank_in = 1;  // 1 -> 0 should mirror 0 -> 1 (rank_in 2)
        EXPECT_NE(why(q).find("no equal reverse arc"), std::string::npos) << why(q);
    }
}

TEST(ProjectionCodec, ReadingSaysMissingStaleOrInvalidAndNeverHandsOutArcs) {
    TempFile file{".projection"};
    const auto key = key_of("k");
    EXPECT_EQ(core::read_projection_sidecar(file.path(), key, 3).state, SidecarState::Missing);

    ASSERT_FALSE(core::write_projection_sidecar(file.path(), key, small()).has_value());
    EXPECT_EQ(core::read_projection_sidecar(file.path(), key, 3).state, SidecarState::Hit);
    const auto stale = core::read_projection_sidecar(file.path(), key_of("other"), 3);
    EXPECT_EQ(stale.state, SidecarState::Stale);
    EXPECT_TRUE(stale.projection.arcs.empty());
    const auto rows = core::read_projection_sidecar(file.path(), key, 4);
    EXPECT_EQ(rows.state, SidecarState::Invalid);
    EXPECT_EQ(rows.reason, "holds 3 rows, the arena 4");

    std::string bytes;
    {
        std::ifstream in(file.path(), std::ios::binary);
        bytes.assign(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
    }
    ASSERT_EQ(bytes.size(), 72u + 8u * 4u + 24u * 4u + 32u);
    const auto with = [&](std::string b) {
        std::ofstream out(file.path(), std::ios::binary | std::ios::trunc);
        out << b;
        out.close();
        return core::read_projection_sidecar(file.path(), key, 3);
    };
    const auto invalid = [&](std::string b, const std::string& reason) {
        const auto r = with(std::move(b));
        EXPECT_EQ(r.state, SidecarState::Invalid) << reason;
        EXPECT_NE(r.reason.find(reason), std::string::npos) << r.reason;
        EXPECT_TRUE(r.projection.arcs.empty());
    };
    invalid(bytes.substr(0, 40), "truncated header");
    invalid(bytes.substr(0, bytes.size() - 1), "size 231 bytes, expected 232");
    { auto b = bytes; b[0] = 'X'; invalid(b, "not a projection sidecar"); }
    { auto b = bytes; b[8] = 3; invalid(b, "codec version 3"); }
    {
        // The older codec has no ranks: stale, derived again.
        auto b = bytes;
        b[8] = 1;
        const auto r = with(b);
        EXPECT_EQ(r.state, SidecarState::Stale);
        EXPECT_NE(r.reason.find("csr16/1"), std::string::npos) << r.reason;
        EXPECT_TRUE(r.projection.arcs.empty());
    }
    { auto b = bytes; b[12] = 20; invalid(b, "record size"); }
    { auto b = bytes; b[64] = 4; invalid(b, "unknown flags"); }
    { auto b = bytes; b[72 + 32 + 5] ^= 0x01; invalid(b, "checksum mismatch"); }  // inside an arc
    { auto b = bytes; b[bytes.size() - 1] ^= 0x01; invalid(b, "checksum mismatch"); }

    // A projection that does not validate is never written.
    auto bad = small();
    bad.arcs[0].target = 9;
    const auto refused = core::write_projection_sidecar(file.path(), key, bad);
    ASSERT_TRUE(refused.has_value());
    EXPECT_NE(refused->find("refused: record 0 targets row 9"), std::string::npos);
}

TEST(ProjectionCodec, TheKeyCoversEveryField) {
    core::ProjectionKey base;
    base.file = key_of("file");
    base.recipe = "r";
    base.scope = key_of("scope");
    base.model = "m";
    base.ann = key_of("ann");
    base.k = 10;
    base.tie_policy = "t";
    const auto d = base.digest();
    const auto differs = [&](auto change) {
        auto k = base;
        change(k);
        return k.digest() != d;
    };
    EXPECT_TRUE(differs([](core::ProjectionKey& k) { k.file = key_of("file2"); }));
    EXPECT_TRUE(differs([](core::ProjectionKey& k) { k.recipe = "r2"; }));
    EXPECT_TRUE(differs([](core::ProjectionKey& k) { k.scope = key_of("scope2"); }));
    EXPECT_TRUE(differs([](core::ProjectionKey& k) { k.model = std::nullopt; }));
    EXPECT_TRUE(differs([](core::ProjectionKey& k) { k.model = ""; }));
    EXPECT_TRUE(differs([](core::ProjectionKey& k) { k.ann = key_of("ann2"); }));
    EXPECT_TRUE(differs([](core::ProjectionKey& k) { k.k = 11; }));
    EXPECT_TRUE(differs([](core::ProjectionKey& k) { k.tie_policy = "t2"; }));
    EXPECT_TRUE(differs([](core::ProjectionKey& k) { k.codec = "csr16/2"; }));
    EXPECT_EQ(base.digest(), d);
}

// ---- The session ------------------------------------------------------------------

/// A row's k distinct live non-self choices, recomputed independently of
/// the session (recipe self/2): ask for k + 2, doubling while fewer than
/// k + 1 usable candidates came back and the index had more (up to
/// 8(k + 2)); order by analysis length, then entity id; trim to k. Returns
/// (node, length) pairs and whether the k-th and the next candidate tie.
struct OwnChoices {
    std::vector<std::pair<uint32_t, float>> picks;
    bool tie = false;
    bool refilled = false;
};
[[maybe_unused]] static OwnChoices own_choices(const ArenaSession& s, uint32_t i, uint32_t k, std::size_t ef = 0,
                                                const std::set<uint32_t>& skip = {}) {
    const auto& live = s.live_entities();
    std::map<EntityId, uint32_t> node;
    for (uint32_t j = 0; j < live.size(); ++j) node[live[j]] = j;
    const float* v = s.get_vector(live[i]);
    OwnChoices out;
    std::size_t want = k + 2;
    const std::size_t budget = 8 * (static_cast<std::size_t>(k) + 2);
    std::vector<std::tuple<float, EntityId, uint32_t>> got;
    for (;;) {
        got.clear();
        const auto hits = s.hnsw().search(v, want, ef == 0 ? 0 : std::max(ef, want));
        std::set<uint32_t> seen;
        for (const auto& r : hits) {
            const auto it = node.find(r.entity_id);
            if (it == node.end() || it->second == i || skip.count(it->second) || !seen.insert(it->second).second)
                continue;
            got.emplace_back(s.hnsw().analysis_length(v, r.entity_id, r.distance), r.entity_id, it->second);
        }
        if (got.size() >= k + 1u || hits.size() < want || want >= budget) break;
        want = std::min(budget, want * 2);
        out.refilled = true;
    }
    std::sort(got.begin(), got.end());
    out.tie = got.size() > k && std::get<0>(got[k - 1]) == std::get<0>(got[k]);
    for (std::size_t j = 0; j < got.size() && j < k; ++j) out.picks.emplace_back(std::get<2>(got[j]), std::get<0>(got[j]));
    return out;
}

class ProjectionSidecarTest : public ::testing::Test {
protected:
    TempFile arena_file_;
    TempFile doc_{".txt"};

    void SetUp() override {
        ::unsetenv("APRN_PROJECTION_CACHE");
        {
            std::ofstream out(doc_.path());
            for (int i = 0; i < 40; ++i) out << "Sentence " << i << " says something about topic " << (i % 7) << ". ";
        }
        core::ArenaOptions opts;
        opts.path = arena_file_.path();
        opts.size_mb = 8;
        opts.entity_capacity = 1024;
        {
            core::HyperArena arena(opts);
            systems::IngestConfig cfg;
            cfg.chunk.chunk_size = 64;
            cfg.chunk.chunk_overlap = 8;
            cfg.chunk.min_chunk_len = 16;
            cfg.build_graph = true;
            cfg.graph_k = 4;
            cfg.hnsw.dim = kDim;
            cfg.hnsw.seed = 7;
            systems::IngestPipeline pipeline(
                arena, std::make_unique<systems::StubEmbeddingProvider>(kDim, 7), cfg);
            auto r = pipeline.ingest_file(doc_.path());
            ASSERT_TRUE(r.has_value()) << r.error();
            ASSERT_GT(r->entities_stored, 8u);
            arena.flush();
        }
        // A legacy arena: no edge store, so a read-only open derives.
        core::ArenaOptions again = opts;
        again.create_if_missing = false;
        core::HyperArena arena(again);
        auto& sb = arena.superblock();
        sb.edge_store_offset = 0;
        sb.edge_store_capacity = 0;
        sb.edge_store_used = 0;
        sb.edge_count = 0;
        sb.edge_record_size = 0;
        sb.sb_flags = 0;
        arena.flush();
    }

    void TearDown() override {
        ::unsetenv("APRN_PROJECTION_CACHE");
        std::filesystem::remove(systems::provenance_log_path(arena_file_.path()));
    }

    std::filesystem::path sidecar() const { return core::projection_sidecar_path(arena_file_.path()); }

    std::optional<ArenaSession> open(ArenaSession::Options::ProjectionCache mode =
                                         ArenaSession::Options::ProjectionCache::Auto,
                                     uint32_t k = 4, bool read_only = true) {
        ArenaSession::Options o;
        o.read_only = read_only;
        o.graph_k = k;
        o.projection_cache = mode;
        return ArenaSession::open(arena_file_.string(), o);
    }

    /// The state and the derived graph of a fresh read-only open.
    std::pair<std::string, decltype(lists(core::Graph(0)))> run(
        ArenaSession::Options::ProjectionCache mode = ArenaSession::Options::ProjectionCache::Auto,
        uint32_t k = 4) {
        auto s = open(mode, k);
        EXPECT_TRUE(s.has_value());
        auto g = lists(s->graph());
        return {s->projection_cache_json(), std::move(g)};
    }
};

using Mode = ArenaSession::Options::ProjectionCache;

TEST_F(ProjectionSidecarTest, TheFirstOpenWritesItAndTheNextLoadsTheSameGraph) {
    const auto [off_state, fresh] = run(Mode::Off);
    EXPECT_NE(off_state.find("\"mode\":\"off\",\"state\":\"off\""), std::string::npos) << off_state;
    EXPECT_FALSE(std::filesystem::exists(sidecar()));
    std::size_t arcs = 0;
    for (const auto& row : fresh) arcs += row.size();
    ASSERT_GT(arcs, 0u);

    const auto [first, derived] = run();
    EXPECT_NE(first.find("\"mode\":\"on\",\"state\":\"missing\",\"detail\":\"derived and written (" +
                         std::to_string(arcs) + " arcs)\""),
              std::string::npos)
        << first;
    EXPECT_TRUE(std::filesystem::exists(sidecar()));
    EXPECT_EQ(derived, fresh);

    const auto [second, loaded] = run();
    EXPECT_NE(second.find("\"state\":\"hit\",\"detail\":\"" + std::to_string(arcs) + " arcs loaded from " +
                          sidecar().filename().string() + "\""),
              std::string::npos)
        << second;
    EXPECT_EQ(loaded, fresh);  // neighbour order included

    // The key is reported, and reads that never need the graph pay nothing.
    auto s = open();
    ASSERT_TRUE(s.has_value());
    EXPECT_NE(s->projection_cache_json().find("\"state\":\"pending\""), std::string::npos);
    EXPECT_NE(s->introspect_json("test").find("\"projection_cache\":{\"mode\":\"on\""), std::string::npos);
    EXPECT_NE(s->projection_cache_json().find("\"key\":\""), std::string::npos);
}

TEST_F(ProjectionSidecarTest, AnyChangeToTheFileOrRecipeMakesItStale) {
    const auto [first, fresh] = run();
    ASSERT_TRUE(std::filesystem::exists(sidecar()));

    // Another neighbour width is another recipe.
    const auto [k3, k3_graph] = run(Mode::Auto, 3);
    EXPECT_NE(k3.find("\"state\":\"stale\""), std::string::npos) << k3;
    EXPECT_NE(k3_graph, fresh);
    const auto [k3_again, k3_loaded] = run(Mode::Auto, 3);
    EXPECT_NE(k3_again.find("\"state\":\"hit\""), std::string::npos) << k3_again;
    EXPECT_EQ(k3_loaded, k3_graph);

    // One byte of the arena file that nothing reads still changes its identity.
    const auto size = std::filesystem::file_size(arena_file_.path());
    {
        std::fstream f(arena_file_.path(), std::ios::in | std::ios::out | std::ios::binary);
        f.seekp(static_cast<std::streamoff>(size - 1));
        f.put('\x01');
    }
    const auto [changed, rebuilt] = run(Mode::Auto, 3);
    EXPECT_NE(changed.find("\"state\":\"stale\""), std::string::npos) << changed;
    EXPECT_EQ(rebuilt, k3_graph);
}

TEST_F(ProjectionSidecarTest, ACorruptSidecarIsAMissAndIsReplaced) {
    const auto [first, fresh] = run();
    {
        std::fstream f(sidecar(), std::ios::in | std::ios::out | std::ios::binary);
        f.seekp(100);
        f.put('\x7f');
    }
    const auto [corrupt, derived] = run();
    EXPECT_NE(corrupt.find("\"state\":\"invalid\",\"detail\":\"checksum mismatch; derived and written"),
              std::string::npos)
        << corrupt;
    EXPECT_EQ(derived, fresh);
    const auto [after, loaded] = run();
    EXPECT_NE(after.find("\"state\":\"hit\""), std::string::npos) << after;
    EXPECT_EQ(loaded, fresh);
}

TEST_F(ProjectionSidecarTest, ReadModeNeverWritesAndOffNeverReads) {
    const auto [read_only, derived] = run(Mode::Read);
    EXPECT_NE(read_only.find("\"mode\":\"read\",\"state\":\"missing\",\"detail\":\"derived; read-only cache, not written\""),
              std::string::npos)
        << read_only;
    EXPECT_FALSE(std::filesystem::exists(sidecar()));

    (void)run(Mode::ReadWrite);
    ASSERT_TRUE(std::filesystem::exists(sidecar()));
    const auto [read_hit, loaded] = run(Mode::Read);
    EXPECT_NE(read_hit.find("\"state\":\"hit\""), std::string::npos) << read_hit;
    EXPECT_EQ(loaded, derived);
    const auto [off, again] = run(Mode::Off);
    EXPECT_NE(off.find("\"state\":\"off\""), std::string::npos) << off;
    EXPECT_EQ(again, derived);

    // Auto follows the environment.
    ::setenv("APRN_PROJECTION_CACHE", "off", 1);
    EXPECT_NE(run().first.find("\"mode\":\"off\""), std::string::npos);
    ::setenv("APRN_PROJECTION_CACHE", "read", 1);
    EXPECT_NE(run().first.find("\"mode\":\"read\",\"state\":\"hit\""), std::string::npos);
    ::setenv("APRN_PROJECTION_CACHE", "on", 1);
    EXPECT_NE(run().first.find("\"mode\":\"on\",\"state\":\"hit\""), std::string::npos);
}

TEST_F(ProjectionSidecarTest, AWritableSessionCommitsTheStoreAndWritesNoSidecar) {
    auto s = open(Mode::ReadWrite, 4, /*read_only=*/false);
    ASSERT_TRUE(s.has_value());
    EXPECT_NE(s->projection_cache_json().find("\"mode\":\"off\",\"state\":\"off\""), std::string::npos)
        << s->projection_cache_json();
    EXPECT_FALSE(std::filesystem::exists(sidecar()));
    s.reset();
    // The arena now holds its own store: nothing is derived, no sidecar is used.
    auto r = open();
    ASSERT_TRUE(r.has_value());
    EXPECT_EQ(r->graph_source(), ArenaSession::GraphSource::Loaded);
    EXPECT_EQ(r->projection_cache_json(), "null");
    EXPECT_FALSE(std::filesystem::exists(sidecar()));
}

// "A stored graph also has an effective recipe": graph_source,
// requested_k, effective_k, self_policy, run_history and row_map_digest,
// with null where a value cannot be reconstructed.
TEST_F(ProjectionSidecarTest, TheEffectiveRecipeIsReportedAndNullWhereUnknown) {
    // The ingest recorded its width beside its run.
    const auto runs = systems::recorded_runs(arena_file_.path());
    ASSERT_EQ(runs.size(), 1u);
    ASSERT_TRUE(runs[0].graph_k.has_value());
    EXPECT_EQ(*runs[0].graph_k, 4u);
    EXPECT_EQ(runs[0].graph_self_policy, "window");

    const auto digest_of_rows = [](const ArenaSession& s) {
        core::FramedDigest d("aprn/projection-scope/1");
        d.u64(s.live_entities().size());
        for (const EntityId e : s.live_entities()) d.u64(e);
        return core::to_hex(d.finish());
    };
    // Derived (legacy window): effective_k is unknown until built, then the
    // most own choices any row kept, measured independently.
    {
        auto s = open(Mode::Off, 4);
        ASSERT_TRUE(s.has_value());
        auto r = confy::Value::parse(s->effective_recipe_json());
        EXPECT_EQ(r["graph_source"].get<std::string>(), "derived");
        EXPECT_EQ(r["requested_k"].get<int64_t>(), 4);
        EXPECT_TRUE(r["effective_k"].is_null());
        EXPECT_TRUE(s->graph_deferred()) << "reporting the recipe must not build the graph";
        EXPECT_EQ(r["self_policy"].get<std::string>(), "window");
        EXPECT_EQ(r["run_history"].size(), 1u);
        EXPECT_EQ(r["run_history"][0]["run"].get<std::string>(), runs[0].run);
        EXPECT_EQ(r["run_history"][0]["graph_k"].get<int64_t>(), 4);
        EXPECT_EQ(r["row_map_digest"].get<std::string>(), digest_of_rows(*s));
        (void)s->graph();
        std::size_t most = 0;
        for (const EntityId e : s->live_entities()) {
            std::size_t own = 0;
            for (const auto& h : s->hnsw().search(s->get_vector(e), 4)) own += h.entity_id != e ? 1u : 0u;
            most = std::max(most, own);
        }
        r = confy::Value::parse(s->effective_recipe_json());
        EXPECT_EQ(static_cast<std::size_t>(r["effective_k"].get<int64_t>()), most);
        EXPECT_LE(most, 4u);
    }
    // A width-3 derivation over the same rows: another requested width,
    // the same row map.
    {
        auto s = open(Mode::Off, 3);
        ASSERT_TRUE(s.has_value());
        (void)s->graph();
        const auto r = confy::Value::parse(s->effective_recipe_json());
        EXPECT_EQ(r["requested_k"].get<int64_t>(), 3);
        EXPECT_LE(r["effective_k"].get<int64_t>(), 3);
        EXPECT_EQ(r["row_map_digest"].get<std::string>(), digest_of_rows(*s));
    }
    // A loaded sidecar knows its effective width from its ranks.
    {
        auto w = open(Mode::ReadWrite, 4);
        ASSERT_TRUE(w.has_value());
        (void)w->graph();
        const auto built = confy::Value::parse(w->effective_recipe_json())["effective_k"].get<int64_t>();
        w.reset();
        auto s = open(Mode::Read, 4);
        ASSERT_TRUE(s.has_value());
        EXPECT_EQ(s->probe_projection(), "hit");
        EXPECT_EQ(confy::Value::parse(s->effective_recipe_json())["effective_k"].get<int64_t>(), built);
    }
    // A committed store keeps no per-row choices: effective_k is null; the
    // requested width and policy come from the run that built it.
    {
        auto w = open(Mode::ReadWrite, 4, /*read_only=*/false);
        ASSERT_TRUE(w.has_value());
    }
    auto s = open();
    ASSERT_TRUE(s.has_value());
    ASSERT_EQ(s->graph_source(), ArenaSession::GraphSource::Loaded);
    const auto r = confy::Value::parse(s->effective_recipe_json());
    EXPECT_EQ(r["graph_source"].get<std::string>(), "loaded");
    EXPECT_EQ(r["requested_k"].get<int64_t>(), 4);
    EXPECT_TRUE(r["effective_k"].is_null());
    EXPECT_EQ(r["self_policy"].get<std::string>(), "window");
    EXPECT_EQ(r["row_map_digest"].get<std::string>(), digest_of_rows(*s));
}

TEST_F(ProjectionSidecarTest, ARunWithoutARecordedWidthLeavesItNull) {
    // Strip the width from the run record, as a run written before widths
    // were recorded.
    const auto lineage = systems::lineage_path(arena_file_.path());
    std::string text;
    {
        std::ifstream in(lineage);
        text.assign(std::istreambuf_iterator<char>(in), {});
    }
    const std::string field = "\"graph\":{\"k\":4,\"self_policy\":\"window\"},";
    const auto at = text.find(field);
    ASSERT_NE(at, std::string::npos) << text.substr(0, 400);
    std::ofstream(lineage) << text.substr(0, at) + text.substr(at + field.size());
    {
        auto w = open(Mode::ReadWrite, 4, /*read_only=*/false);
        ASSERT_TRUE(w.has_value());
    }
    auto s = open();
    ASSERT_TRUE(s.has_value());
    const auto r = confy::Value::parse(s->effective_recipe_json());
    EXPECT_TRUE(r["requested_k"].is_null());
    EXPECT_TRUE(r["self_policy"].is_null());
    EXPECT_TRUE(r["effective_k"].is_null());
    EXPECT_TRUE(r["run_history"][0]["graph_k"].is_null());
}

TEST_F(ProjectionSidecarTest, TheLatestRunThatBuiltTheGraphGivesItsRequestedWidth) {
    // A merge ingest at another width rebuilds the graph: old arcs stay,
    // the new rows get k-NN at this run's width. Every run keeps its own
    // width in the history; the graph reports the latest.
    TempFile more{".txt"};
    {
        std::ofstream out(more.path());
        for (int i = 0; i < 30; ++i) out << "Another line " << i << " is about subject " << (i % 5) << ". ";
    }
    {
        core::ArenaOptions opts;
        opts.path = arena_file_.path();
        opts.create_if_missing = false;
        core::HyperArena arena(opts);
        systems::IngestConfig cfg;
        cfg.chunk.chunk_size = 64;
        cfg.chunk.chunk_overlap = 8;
        cfg.chunk.min_chunk_len = 16;
        cfg.build_graph = true;
        cfg.graph_k = 6;
        cfg.hnsw.dim = kDim;
        cfg.hnsw.seed = 7;
        systems::IngestPipeline pipeline(
            arena, std::make_unique<systems::StubEmbeddingProvider>(kDim, 7), cfg);
        auto r = pipeline.ingest_file(more.path());
        ASSERT_TRUE(r.has_value()) << r.error();
        ASSERT_GT(r->entities_stored, 0u);
        arena.flush();
    }
    const auto runs = systems::recorded_runs(arena_file_.path());
    ASSERT_EQ(runs.size(), 2u);
    {
        auto w = open(Mode::ReadWrite, 4, /*read_only=*/false);
        ASSERT_TRUE(w.has_value());
    }
    auto s = open();
    ASSERT_TRUE(s.has_value());
    ASSERT_NE(s->graph_source(), ArenaSession::GraphSource::Derived);
    const auto r = confy::Value::parse(s->effective_recipe_json());
    EXPECT_EQ(r["requested_k"].get<int64_t>(), 6);
    ASSERT_EQ(r["run_history"].size(), 2u);
    EXPECT_EQ(r["run_history"][0]["run"].get<std::string>(), runs[0].run);
    EXPECT_EQ(r["run_history"][0]["graph_k"].get<int64_t>(), 4);
    EXPECT_EQ(r["run_history"][1]["run"].get<std::string>(), runs[1].run);
    EXPECT_EQ(r["run_history"][1]["graph_k"].get<int64_t>(), 6);
}

TEST_F(ProjectionSidecarTest, GraphInfoReportsTheRecipeAndDisclosesAWidthItCannotApply) {
    if (apeiron::test::aprn_binary_path().empty()) GTEST_SKIP() << "build/bin/aprn not found";
    {
        auto w = open(Mode::ReadWrite, 4, /*read_only=*/false);
        ASSERT_TRUE(w.has_value());
    }
    const std::string a = "\"" + arena_file_.string() + "\"";
    auto [code, out] = apeiron::test::run_aprn("graph info " + a);
    EXPECT_EQ(code, 0) << out;
    EXPECT_NE(out.find("  Recipe: requested k=4, self policy window, effective k=unknown (not kept by a stored graph); "
                       "1 recorded run(s); rows "),
              std::string::npos)
        << out;
    std::tie(code, out) = apeiron::test::run_aprn("graph info " + a + " --neighbors 6 --json");
    EXPECT_EQ(code, 0) << out;
    EXPECT_NE(out.find("\"effective_recipe\":{\"graph_source\":\"loaded\",\"requested_k\":4,\"effective_k\":null,"
                       "\"self_policy\":\"window\",\"run_history\":[{\"run\":\""),
              std::string::npos)
        << out;
    EXPECT_NE(out.find("\"width_request\":{\"k\":6,\"applied\":false,\"note\":\"width 6 requested; the stored graph "
                       "(k=4) is reused as it is"),
              std::string::npos)
        << out;
    std::tie(code, out) = apeiron::test::run_aprn("graph info " + a + " --neighbors 4 --json");
    EXPECT_NE(out.find("\"width_request\":{\"k\":4,\"applied\":true,\"note\":null}"), std::string::npos) << out;
    // The arena is not rewritten to honour a read option.
    const auto before = std::filesystem::file_size(arena_file_.path());
    std::tie(code, out) = apeiron::test::run_aprn("graph info " + a + " --neighbors 6");
    EXPECT_NE(out.find("  Note: width 6 requested; the stored graph (k=4) is reused as it is"), std::string::npos) << out;
    EXPECT_EQ(std::filesystem::file_size(arena_file_.path()), before);
}

// ---- Named disposable projections (`aprn graph build --name`, `--graph`) ---------------

namespace {

/// Directed arcs (u, v) of a graph's HNSW relations.
std::set<std::pair<uint32_t, uint32_t>> arcs_of(const core::Graph& g) {
    std::set<std::pair<uint32_t, uint32_t>> out;
    for (uint32_t u = 0; u < g.num_nodes(); ++u)
        for (const auto& e : g.neighbors(u)) out.insert({u, e.target});
    return out;
}

}  // namespace

class NamedProjectionTest : public ProjectionSidecarTest {
protected:
    void TearDown() override {
        std::filesystem::remove_all(core::named_projection_dir(arena_file_.path()));
        ProjectionSidecarTest::TearDown();
    }

    std::optional<ArenaSession> named(const std::string& name,
                                      std::optional<core::ProjectionRecipe> build = std::nullopt, uint32_t k = 4,
                                      Mode mode = Mode::Auto, core::SelfPolicy self = core::SelfPolicy::Exclude) {
        ArenaSession::Options o;
        o.read_only = true;
        o.projection_self = self;
        o.graph_k = k;
        o.projection_cache = mode;
        o.projection_name = name;
        o.projection_build = build;
        return ArenaSession::open(arena_file_.string(), o);
    }

    void flip_last_byte() {
        const auto size = std::filesystem::file_size(arena_file_.path());
        std::fstream f(arena_file_.path(), std::ios::in | std::ios::out | std::ios::binary);
        f.seekp(static_cast<std::streamoff>(size - 1));
        f.put('\x02');
    }
};

TEST_F(NamedProjectionTest, EachRecipeFollowsFromTheSameChoices) {
    const auto [state, fresh] = run(Mode::Off);
    using R = core::ProjectionRecipe;
    std::map<R, std::set<std::pair<uint32_t, uint32_t>>> got;
    for (const auto r : {R::Union, R::Mutual, R::Directed}) {
        const std::string name(core::projection_recipe_name(r));
        auto s = named(name, r);
        ASSERT_TRUE(s.has_value());
        EXPECT_EQ(s->graph_source(), ArenaSession::GraphSource::Projection);
        got[r] = arcs_of(s->graph());
        std::string why;
        const auto d = core::read_projection_descriptor(core::named_projection_descriptor(arena_file_.path(), name), why);
        ASSERT_TRUE(d.has_value()) << why;
        EXPECT_EQ(d->recipe, r);
        EXPECT_EQ(d->k, 4u);
        EXPECT_EQ(d->arcs, got[r].size());
        EXPECT_EQ(d->symmetric, r != R::Directed);
        EXPECT_NE(s->projection_cache_json().find("\"key\":\"" + d->key + "\""), std::string::npos);
    }
    const auto& directed = got[R::Directed];
    ASSERT_FALSE(directed.empty());
    // Union: a pair when either row chose the other; mutual: when both did.
    std::set<std::pair<uint32_t, uint32_t>> want_union, want_mutual;
    for (const auto& [u, v] : directed) {
        want_union.insert({u, v});
        want_union.insert({v, u});
        if (directed.count({v, u})) want_mutual.insert({u, v});
    }
    EXPECT_EQ(got[R::Union], want_union);
    EXPECT_EQ(got[R::Mutual], want_mutual);
    EXPECT_LT(got[R::Mutual].size(), got[R::Union].size());
    // New builds count k distinct non-self neighbours: every row keeps
    // exactly k choices here (the fixture has more than k + 1 rows).
    std::map<uint32_t, int> out;
    for (const auto& [u, v] : directed) ++out[u];
    ASSERT_EQ(out.size(), fresh.size());
    for (const auto& [u, n] : out) EXPECT_EQ(n, 4) << u;
    EXPECT_FALSE(std::filesystem::exists(sidecar()));
    EXPECT_EQ(core::named_projections(arena_file_.path()),
              (std::vector<std::string>{"directed", "mutual", "union"}));
    // The legacy window is the historical derivation: k includes the row's
    // own place, so rows keep at most k - 1 choices of their own.
    {
        auto w = named("legacy", R::Union, 4, Mode::Auto, core::SelfPolicy::Window);
        ASSERT_TRUE(w.has_value());
        EXPECT_EQ(lists(w->graph()), fresh) << "union with the legacy window is the historical derivation";
        EXPECT_NE(w->graph_source_detail().find("legacy window"), std::string::npos) << w->graph_source_detail();
        auto d = named("directed-legacy", R::Directed, 4, Mode::Auto, core::SelfPolicy::Window);
        ASSERT_TRUE(d.has_value());
        for (uint32_t u = 0; u < d->graph().num_nodes(); ++u) EXPECT_LE(d->graph().neighbors(u).size(), 3u) << u;
        std::string why;
        const auto desc = core::read_projection_descriptor(core::named_projection_descriptor(arena_file_.path(), "legacy"), why);
        ASSERT_TRUE(desc.has_value()) << why;
        EXPECT_EQ(desc->self_policy, core::SelfPolicy::Window);
        const auto union_desc = core::read_projection_descriptor(core::named_projection_descriptor(arena_file_.path(), "union"), why);
        ASSERT_TRUE(union_desc.has_value()) << why;
        EXPECT_EQ(union_desc->self_policy, core::SelfPolicy::Exclude);
        EXPECT_NE(desc->key, union_desc->key) << "the self policy is part of the recipe";
        // A descriptor written before self policies existed reads as the
        // legacy window (its key is the old one); an unknown one is refused.
        const auto path = core::named_projection_descriptor(arena_file_.path(), "union");
        std::string text;
        {
            std::ifstream in(path);
            text.assign(std::istreambuf_iterator<char>(in), {});
        }
        const std::string field = "\"self_policy\":\"exclude\",";
        const auto at = text.find(field);
        ASSERT_NE(at, std::string::npos) << text;
        std::ofstream(path) << text.substr(0, at) + text.substr(at + field.size());
        const auto old = core::read_projection_descriptor(path, why);
        ASSERT_TRUE(old.has_value()) << why;
        EXPECT_EQ(old->self_policy, core::SelfPolicy::Window);
        std::ofstream(path) << text.substr(0, at) + "\"self_policy\":\"all\"," + text.substr(at + field.size());
        EXPECT_FALSE(core::read_projection_descriptor(path, why).has_value());
        EXPECT_NE(why.find("unknown self policy"), std::string::npos) << why;
    }
}

TEST_F(NamedProjectionTest, AStoredProjectionIsLoadedAndAStaleOneIsDerivedAgain) {
    std::set<std::pair<uint32_t, uint32_t>> built;
    {
        auto s = named("tight", core::ProjectionRecipe::Mutual, 3);
        ASSERT_TRUE(s.has_value());
        built = arcs_of(s->graph());
    }
    // Opened by name: the descriptor gives the recipe and width; no search.
    {
        auto s = named("tight", std::nullopt, /*k ignored*/ 9);
        ASSERT_TRUE(s.has_value());
        EXPECT_EQ(s->probe_projection(), "hit");
        EXPECT_FALSE(s->graph_deferred());
        EXPECT_EQ(arcs_of(s->graph()), built);
        EXPECT_NE(s->graph_source_detail().find("projection tight: mutual k-NN, k distinct non-self, k=3"), std::string::npos)
            << s->graph_source_detail();
    }
    flip_last_byte();
    // Read mode: a stale projection is derived again and not written.
    {
        auto s = named("tight", std::nullopt, 4, Mode::Read);
        ASSERT_TRUE(s.has_value());
        EXPECT_EQ(s->probe_projection(), "stale");
        EXPECT_EQ(arcs_of(s->graph()), built);
    }
    {
        auto s = named("tight");
        ASSERT_TRUE(s.has_value());
        EXPECT_EQ(s->probe_projection(), "stale");
        EXPECT_EQ(arcs_of(s->graph()), built) << "the same recipe over the same rows";
        EXPECT_NE(s->projection_cache_json().find("derived and written"), std::string::npos);
    }
    auto s = named("tight");
    ASSERT_TRUE(s.has_value());
    EXPECT_EQ(s->probe_projection(), "hit");
}

TEST_F(NamedProjectionTest, TheRecipeIsPartOfTheKeyAndABuildAlwaysWrites) {
    // A build writes even where the cache mode would not.
    ::setenv("APRN_PROJECTION_CACHE", "off", 1);
    ASSERT_TRUE(named("x", core::ProjectionRecipe::Mutual).has_value());
    ASSERT_TRUE(named("x", core::ProjectionRecipe::Mutual)->graph().num_nodes() > 0);
    ::unsetenv("APRN_PROJECTION_CACHE");
    ASSERT_TRUE(std::filesystem::exists(core::named_projection_csr(arena_file_.path(), "x")));
    std::string why;
    const auto path = core::named_projection_descriptor(arena_file_.path(), "x");
    auto d = core::read_projection_descriptor(path, why);
    ASSERT_TRUE(d.has_value()) << why;
    EXPECT_EQ(named("x")->probe_projection(), "hit");
    // The same arcs claimed for another recipe do not match its key.
    for (const auto r : {core::ProjectionRecipe::Directed, core::ProjectionRecipe::Union}) {
        d->recipe = r;
        ASSERT_FALSE(core::write_projection_descriptor(path, *d));
        auto s = named("x", std::nullopt, 4, Mode::Read);
        ASSERT_TRUE(s.has_value());
        EXPECT_EQ(s->probe_projection(), "stale") << core::projection_recipe_name(r);
    }
    // One-way arcs relabelled as the union are stale too.
    ASSERT_TRUE(named("y", core::ProjectionRecipe::Directed)->graph().num_nodes() > 0);
    const auto ypath = core::named_projection_descriptor(arena_file_.path(), "y");
    auto y = core::read_projection_descriptor(ypath, why);
    ASSERT_TRUE(y.has_value()) << why;
    y->recipe = core::ProjectionRecipe::Union;
    ASSERT_FALSE(core::write_projection_descriptor(ypath, *y));
    EXPECT_EQ(named("y", std::nullopt, 4, Mode::Read)->probe_projection(), "stale");
}

TEST_F(NamedProjectionTest, NamesRecipesAndModesAreChecked) {
    EXPECT_TRUE(core::valid_projection_name("local"));
    EXPECT_TRUE(core::valid_projection_name("_a-1"));
    EXPECT_FALSE(core::valid_projection_name(""));
    EXPECT_FALSE(core::valid_projection_name("1a"));
    EXPECT_FALSE(core::valid_projection_name("a/b"));
    EXPECT_FALSE(core::valid_projection_name("../x"));
    EXPECT_FALSE(core::valid_projection_name(std::string(65, 'a')));
    EXPECT_EQ(core::parse_projection_recipe("mutual"), core::ProjectionRecipe::Mutual);
    EXPECT_FALSE(core::parse_projection_recipe("knn").has_value());
    EXPECT_THROW((void)named("a/b", core::ProjectionRecipe::Union), std::invalid_argument);
    try {
        (void)named("absent");
        FAIL() << "a missing projection opened";
    } catch (const std::runtime_error& e) {
        EXPECT_NE(std::string(e.what()).find("aprn graph build"), std::string::npos) << e.what();
    }
    {
        ArenaSession::Options o;
        o.read_only = false;
        o.projection_name = "w";
        o.projection_build = core::ProjectionRecipe::Union;
        EXPECT_THROW((void)ArenaSession::open(arena_file_.string(), o), std::invalid_argument);
    }
    // A damaged descriptor is refused; a stray file is not listed.
    std::filesystem::create_directories(core::named_projection_dir(arena_file_.path()));
    std::ofstream(core::named_projection_descriptor(arena_file_.path(), "bad")) << "{\"format\":\"other\"}";
    std::ofstream(core::named_projection_dir(arena_file_.path()) / "9x.json") << "{}";
    EXPECT_THROW((void)named("bad"), std::runtime_error);
    EXPECT_EQ(core::named_projections(arena_file_.path()), std::vector<std::string>{"bad"});
    std::string why;
    core::ProjectionDescriptor d{"ok", core::ProjectionRecipe::Directed, 5, "ab", 7, false};
    ASSERT_FALSE(core::write_projection_descriptor(core::named_projection_descriptor(arena_file_.path(), "ok"), d));
    const auto back = core::read_projection_descriptor(core::named_projection_descriptor(arena_file_.path(), "ok"), why);
    ASSERT_TRUE(back.has_value()) << why;
    EXPECT_EQ(core::projection_descriptor_json(*back), core::projection_descriptor_json(d));
}

TEST_F(NamedProjectionTest, TheCliBuildsListsAndUsesThem) {
    if (apeiron::test::aprn_binary_path().empty()) GTEST_SKIP() << "build/bin/aprn not found";
    const std::string a = "\"" + arena_file_.string() + "\"";
    auto [code, out] = apeiron::test::run_aprn("graph build " + a + " --neighbors 3 --projection mutual --name local");
    EXPECT_EQ(code, 0) << out;
    EXPECT_NE(out.find("Projection local: mutual k-NN, inverse kernel, self exclude, k=3"), std::string::npos) << out;
    std::tie(code, out) = apeiron::test::run_aprn("graph build " + a + " --neighbors 3 --projection mutual --name local --json");
    EXPECT_EQ(code, 0);
    EXPECT_NE(out.find("{\"state\":\"current\",\"format\":\"aprn.projection/1\",\"name\":\"local\""), std::string::npos) << out;
    std::tie(code, out) = apeiron::test::run_aprn("graph info " + a + " --json");
    EXPECT_EQ(code, 0);
    EXPECT_NE(out.find("\"projections\":[{\"name\":\"local\",\"recipe\":\"mutual\",\"kernel\":\"inverse\",\"self_policy\":\"exclude\",\"k\":3,"), std::string::npos) << out;
    EXPECT_NE(out.find("\"state\":\"current\""), std::string::npos) << out;
    std::tie(code, out) = apeiron::test::run_aprn("cql -f " + a + " --dialect 2 --graph local --format json STATS");
    EXPECT_EQ(code, 0) << out;
    std::tie(code, out) = apeiron::test::run_aprn("cql -f " + a + " --graph local --introspect");
    EXPECT_NE(out.find("\"graph_source\":\"projection\""), std::string::npos) << out;
    // Refusals.
    EXPECT_EQ(apeiron::test::run_aprn("cql -f " + a + " --dialect 2 --graph none STATS").first, 3);
    EXPECT_EQ(apeiron::test::run_aprn("graph build " + a + " --projection union").first, 2);
    EXPECT_EQ(apeiron::test::run_aprn("graph build " + a + " --projection knn --name x").first, 2);
    EXPECT_EQ(apeiron::test::run_aprn("graph build " + a + " --name 1x").first, 2);
    // After any change to the arena the listing says stale.
    flip_last_byte();
    std::tie(code, out) = apeiron::test::run_aprn("graph info " + a);
    EXPECT_NE(out.find("Projection local: mutual k-NN, inverse kernel, self exclude, k=3"), std::string::npos) << out;
    EXPECT_NE(out.find(", stale ("), std::string::npos) << out;
}

// GRA-02: the optional density-adjusted kernel. Local scales come from
// each row's largest positive choice length (its kth when it has k), a
// row without one takes the median scale, and with none at all every
// scale is 1. A zero-length duplicate has affinity 1.
TEST(ProjectionKernel, ScalesFallBackToTheMedianAndDuplicatesHaveAffinityOne) {
    const auto sigma = core::density_scales({{0.5f, 1.0f}, {0.0f, 0.0f}, {2.0f, 0.25f}, {}, {3.0f}});
    EXPECT_EQ(sigma, (std::vector<double>{1.0, 2.0, 2.0, 2.0, 3.0}));  // median of 1, 2, 3
    EXPECT_EQ(core::density_scales({{0.5f}, {}, {2.0f}})[1], 1.25);  // even count: mean of the middle two
    EXPECT_EQ(core::density_scales({{}, {0.0f}}), (std::vector<double>{1.0, 1.0}));
    EXPECT_EQ(core::density_affinity(0.0f, 1e-30, 1e-30), 1.0f);
    EXPECT_FLOAT_EQ(core::density_affinity(1.0f, 1.0, 1.0), std::exp(-1.0f));
    EXPECT_FLOAT_EQ(core::density_affinity(2.0f, 1.0, 4.0), std::exp(-1.0f));
    EXPECT_FLOAT_EQ(core::density_affinity(2.0f, 4.0, 1.0), core::density_affinity(2.0f, 1.0, 4.0));
    EXPECT_FLOAT_EQ(core::density_affinity(1e-6f, 0.0, 0.0), std::exp(-1e-12f / 1e-12f));  // epsilon floor
    EXPECT_EQ(core::parse_projection_kernel("density"), core::ProjectionKernel::Density);
    EXPECT_EQ(core::parse_projection_kernel("inverse"), core::ProjectionKernel::Inverse);
    EXPECT_FALSE(core::parse_projection_kernel("gauss").has_value());
}

TEST_F(NamedProjectionTest, TheDensityKernelReweighsTheSameArcsFromLocalScales) {
    using R = core::ProjectionRecipe;
    std::vector<std::vector<std::tuple<uint32_t, float, float, float, int>>> plain;
    {
        auto s = named("plain", R::Union);
        ASSERT_TRUE(s.has_value());
        plain = lists(s->graph());
    }
    ArenaSession::Options o;
    o.read_only = true;
    o.graph_k = 4;
    o.projection_name = "dense";
    o.projection_build = R::Union;
    o.projection_kernel = core::ProjectionKernel::Density;
    std::vector<std::vector<std::tuple<uint32_t, float, float, float, int>>> dense;
    {
        auto s = ArenaSession::open(arena_file_.string(), o);
        ASSERT_TRUE(s.has_value());
        EXPECT_NE(s->graph_source_detail().find("union k-NN, density kernel, k distinct non-self, k=4"), std::string::npos)
            << s->graph_source_detail();
        dense = lists(s->graph());
        // Independently: each row's own choices, its scale, every arc's affinity.
        const auto& live = s->live_entities();
        std::map<EntityId, uint32_t> node;
        for (uint32_t i = 0; i < live.size(); ++i) node[live[i]] = i;
        std::vector<double> scale(live.size(), 0.0);
        for (uint32_t i = 0; i < live.size(); ++i) {
            const float* v = s->get_vector(live[i]);
            ASSERT_NE(v, nullptr);
            for (const auto& [t, l] : own_choices(*s, i, 4).picks)  // k = 4 distinct non-self
                if (l > 0.0f) scale[i] = std::max(scale[i], static_cast<double>(l));
        }
        std::vector<double> found;
        for (const double x : scale) if (x > 0.0) found.push_back(x);
        ASSERT_FALSE(found.empty());
        std::sort(found.begin(), found.end());
        const double median = found.size() % 2 ? found[found.size() / 2]
                                               : 0.5 * (found[found.size() / 2 - 1] + found[found.size() / 2]);
        for (double& x : scale) if (x <= 0.0) x = median;
        std::size_t checked = 0;
        for (uint32_t u = 0; u < dense.size(); ++u)
            for (const auto& [t, w, len, c, type] : dense[u]) {
                const double want = len > 0.0f ? std::exp(-double(len) * len / std::max(scale[u] * scale[t], 1e-12)) : 1.0;
                EXPECT_NEAR(w, want, 1e-6) << u << "->" << t;
                ++checked;
            }
        EXPECT_GT(checked, 0u);
    }
    // The same arcs and lengths as the inverse kernel; only the weights differ.
    ASSERT_EQ(dense.size(), plain.size());
    bool differs = false;
    for (std::size_t u = 0; u < dense.size(); ++u) {
        ASSERT_EQ(dense[u].size(), plain[u].size()) << u;
        for (std::size_t j = 0; j < dense[u].size(); ++j) {
            EXPECT_EQ(std::get<0>(dense[u][j]), std::get<0>(plain[u][j]));
            EXPECT_EQ(std::get<2>(dense[u][j]), std::get<2>(plain[u][j]));
            differs |= std::get<1>(dense[u][j]) != std::get<1>(plain[u][j]);
        }
    }
    EXPECT_TRUE(differs);
    // The descriptor names the kernel; reopened by name it loads the same weights.
    std::string why;
    const auto d = core::read_projection_descriptor(core::named_projection_descriptor(arena_file_.path(), "dense"), why);
    ASSERT_TRUE(d.has_value()) << why;
    EXPECT_EQ(d->kernel, core::ProjectionKernel::Density);
    {
        auto s = named("dense");
        ASSERT_TRUE(s.has_value());
        EXPECT_EQ(s->probe_projection(), "hit");
        EXPECT_EQ(lists(s->graph()), dense);
    }
    // The kernel is part of the key: rebuilding the name with the inverse
    // kernel writes again instead of reusing density weights.
    const auto plain_key = core::read_projection_descriptor(core::named_projection_descriptor(arena_file_.path(), "plain"), why)->key;
    EXPECT_NE(d->key, plain_key);
    {
        auto s = named("dense", R::Union);
        ASSERT_TRUE(s.has_value());
        EXPECT_NE(s->probe_projection(), "hit");
        EXPECT_EQ(lists(s->graph()), plain);
    }
    // A descriptor written before kernels existed reads as inverse; an
    // unknown kernel is refused.
    const auto desc = core::named_projection_descriptor(arena_file_.path(), "dense");
    std::string text;
    {
        std::ifstream in(desc);
        text.assign(std::istreambuf_iterator<char>(in), {});
    }
    const auto at = text.find("\"kernel\":\"inverse\",");
    ASSERT_NE(at, std::string::npos) << text;
    std::ofstream(desc) << text.substr(0, at) + text.substr(at + std::string("\"kernel\":\"inverse\",").size());
    auto old = core::read_projection_descriptor(desc, why);
    ASSERT_TRUE(old.has_value()) << why;
    EXPECT_EQ(old->kernel, core::ProjectionKernel::Inverse);
    std::ofstream(desc) << text.substr(0, at) + "\"kernel\":\"gauss\"," + text.substr(at + std::string("\"kernel\":\"inverse\",").size());
    EXPECT_FALSE(core::read_projection_descriptor(desc, why).has_value());
    EXPECT_NE(why.find("unknown kernel"), std::string::npos) << why;
}

TEST_F(NamedProjectionTest, TheCliBuildsADensityKernelProjection) {
    if (apeiron::test::aprn_binary_path().empty()) GTEST_SKIP() << "build/bin/aprn not found";
    const std::string a = "\"" + arena_file_.string() + "\"";
    auto [code, out] = apeiron::test::run_aprn("graph build " + a + " --neighbors 3 --kernel density --name dense");
    EXPECT_EQ(code, 0) << out;
    EXPECT_NE(out.find("Projection dense: union k-NN, density kernel, self exclude, k=3"), std::string::npos) << out;
    std::tie(code, out) = apeiron::test::run_aprn("graph info " + a + " --json");
    EXPECT_NE(out.find("\"name\":\"dense\",\"recipe\":\"union\",\"kernel\":\"density\""), std::string::npos) << out;
    EXPECT_EQ(apeiron::test::run_aprn("graph build " + a + " --kernel density").first, 2);
    EXPECT_EQ(apeiron::test::run_aprn("graph build " + a + " --kernel gauss --name x").first, 2);
    std::tie(code, out) = apeiron::test::run_aprn("graph build " + a + " --neighbors 3 --self window --name legacy");
    EXPECT_EQ(code, 0) << out;
    EXPECT_NE(out.find("Projection legacy: union k-NN, inverse kernel, self window, k=3"), std::string::npos) << out;
    EXPECT_EQ(apeiron::test::run_aprn("graph build " + a + " --self window").first, 2);
    EXPECT_EQ(apeiron::test::run_aprn("graph build " + a + " --self all --name x").first, 2);
}

// GRA-02 "store both input ranks": every derived arc knows where each
// endpoint placed the other, through a reload, in dialect 2's edges table,
// and not at all for a committed store.
TEST_F(NamedProjectionTest, EveryArcKnowsBothInputRanks) {
    using R = core::ProjectionRecipe;
    // Each row's own choices, independently from HNSW search.
    std::map<std::pair<uint32_t, uint32_t>, uint32_t> rank;
    {
        auto s = named("union", R::Union);
        ASSERT_TRUE(s.has_value());
        const auto& live = s->live_entities();
        std::map<EntityId, uint32_t> node;
        for (uint32_t i = 0; i < live.size(); ++i) node[live[i]] = i;
        for (uint32_t i = 0; i < live.size(); ++i) {
            uint32_t place = 0;
            for (const auto& [t, l] : own_choices(*s, i, 4).picks) rank[{i, t}] = ++place;
        }
    }
    const auto expected = [&](uint32_t u, uint32_t v) {
        const auto a = rank.find({u, v}), b = rank.find({v, u});
        return std::pair<uint32_t, uint32_t>{a == rank.end() ? 0u : a->second, b == rank.end() ? 0u : b->second};
    };
    std::size_t one_sided = 0, both = 0;
    for (const auto r : {R::Union, R::Mutual, R::Directed}) {
        const std::string name(core::projection_recipe_name(r));
        for (const bool reload : {false, true}) {
            auto s = reload ? named(name) : named(name, r);
            ASSERT_TRUE(s.has_value());
            if (reload) { EXPECT_EQ(s->probe_projection(), "hit") << name; }
            const auto& g = s->graph();
            for (uint32_t u = 0; u < g.num_nodes(); ++u)
                for (const auto& e : g.neighbors(u)) {
                    const auto got = s->arc_ranks(u, e.target);
                    ASSERT_TRUE(got.has_value()) << name << " " << u << "->" << e.target;
                    EXPECT_EQ(*got, expected(u, e.target)) << name << " " << u << "->" << e.target;
                    if (r == R::Mutual) { EXPECT_TRUE(got->first > 0 && got->second > 0); }
                    if (r == R::Directed) { EXPECT_GT(got->first, 0u); }
                    if (r == R::Union && !reload) (got->first && got->second ? both : one_sided) += 1;
                }
            EXPECT_FALSE(s->arc_ranks(0, 0).has_value());
        }
    }
    EXPECT_GT(one_sided, 0u) << "the fixture should have one-sided union arcs";
    EXPECT_GT(both, 0u);

    // Dialect 2: the edges table carries the two ranks; a symmetric
    // relation is listed once from its lower endpoint.
    {
        auto s = named("union");
        ASSERT_TRUE(s.has_value());
        std::size_t rows = 0, unchosen = 0;
        const auto& g = s->graph();
        for (uint32_t u = 0; u < g.num_nodes(); ++u)
            for (const auto& e : g.neighbors(u))
                if (u < e.target) {
                    ++rows;
                    unchosen += expected(u, e.target).first == 0 ? 1u : 0u;
                }
        ASSERT_GT(unchosen, 0u);
        query::cql2::Session q(*s);
        const auto all = q.run("SELECT * FROM edges LIMIT 1000", false);
        ASSERT_FALSE(all.outcomes.empty());
        const std::string& j = all.outcomes.back().json;
        EXPECT_NE(j.find("\"disposition\",\"rank_out\",\"rank_in\"]"), std::string::npos) << j.substr(0, 400);
        const auto count_rows = [](const std::string& text) {
            std::size_t n = 0;
            for (auto at = text.find("[\"edge:"); at != std::string::npos; at = text.find("[\"edge:", at + 1)) ++n;
            return n;
        };
        EXPECT_EQ(count_rows(j), rows);
        const auto none = q.run("SELECT * FROM edges WHERE rank_out = 0 LIMIT 1000", false);
        EXPECT_EQ(count_rows(none.outcomes.back().json), unchosen) << none.outcomes.back().json.substr(0, 400);
    }

    // A projection file without ranks (written by another producer) loads
    // its arcs, but they report no ranks.
    {
        std::string why;
        const auto d = core::read_projection_descriptor(core::named_projection_descriptor(arena_file_.path(), "union"), why);
        ASSERT_TRUE(d.has_value()) << why;
        core::Sha256::Digest key{};
        for (std::size_t i = 0; i < key.size(); ++i)
            key[i] = static_cast<uint8_t>(std::stoul(d->key.substr(2 * i, 2), nullptr, 16));
        const auto csr = core::named_projection_csr(arena_file_.path(), "union");
        auto s = named("union");
        ASSERT_TRUE(s.has_value());
        auto read = core::read_projection_sidecar(csr, key, static_cast<uint32_t>(s->live_entities().size()));
        ASSERT_EQ(read.state, SidecarState::Hit) << read.reason;
        auto bare = read.projection;
        bare.ranked = false;
        for (auto& a : bare.arcs) a.rank_out = a.rank_in = 0;
        ASSERT_FALSE(core::write_projection_sidecar(csr, key, bare).has_value());
        auto t = named("union");
        ASSERT_TRUE(t.has_value());
        EXPECT_EQ(t->probe_projection(), "hit");
        const auto& g = t->graph();
        ASSERT_GT(g.num_edges(), 0u);
        for (uint32_t u = 0; u < g.num_nodes(); ++u)
            for (const auto& e : g.neighbors(u)) EXPECT_FALSE(t->arc_ranks(u, e.target).has_value());
    }

    // A committed store carries no ranks.
    {
        ArenaSession::Options o;
        o.graph_k = 4;
        auto w = ArenaSession::open(arena_file_.string(), o);
        ASSERT_TRUE(w.has_value());
        (void)w->graph();
    }
    ArenaSession::Options ro;
    ro.read_only = true;
    auto s = ArenaSession::open(arena_file_.string(), ro);
    ASSERT_TRUE(s.has_value());
    ASSERT_NE(s->graph_source(), ArenaSession::GraphSource::Derived);
    const auto& g = s->graph();
    ASSERT_GT(g.num_edges(), 0u);
    for (uint32_t u = 0; u < g.num_nodes(); ++u)
        for (const auto& e : g.neighbors(u)) EXPECT_FALSE(s->arc_ranks(u, e.target).has_value());
}

// GRA-03: a low-quality region is rebuilt locally with a wider beam. The
// arena is built with a deliberately weak index (small M, narrow beams), so
// the default search misses true neighbours.
// "Building a geometric layer": for each valid row request at least k+1,
// exclude the same passage, refill for tombstones under budget, trim to k,
// break ties by stable passage IDs, and record shortages, duplicates,
// excluded zero vectors and approximate boundary ties.
class GeometricLayerTest : public ::testing::Test {
protected:
    static constexpr uint32_t kGeoDim = 8;
    TempFile arena_file_;
    std::vector<EntityId> ids_;

    void SetUp() override {
        ::unsetenv("APRN_PROJECTION_CACHE");
        core::ArenaOptions opts;
        opts.path = arena_file_.path();
        opts.size_mb = 8;
        opts.entity_capacity = 256;
        core::HyperArena arena(opts);
        systems::IngestConfig cfg;
        cfg.chunk.chunk_size = 256;
        cfg.chunk.chunk_overlap = 0;
        cfg.chunk.min_chunk_len = 4;
        cfg.build_graph = false;
        cfg.hnsw.dim = kGeoDim;
        cfg.hnsw.seed = 3;
        cfg.hnsw.metric = core::simd::Metric::L2;  // zero vectors have a place: next to the origin
        std::mt19937 rng(9);
        std::uniform_real_distribution<float> u(-1.0f, 1.0f);
        std::vector<std::vector<float>> vs;
        for (int i = 0; i < 30; ++i) {  // rows 0-29: random
            std::vector<float> v(kGeoDim);
            for (auto& x : v) x = u(rng);
            vs.push_back(v);
        }
        for (int i = 0; i < 3; ++i) vs.push_back(vs[0]);                    // rows 30-32: duplicates of row 0
        for (int i = 0; i < 4; ++i) vs.push_back(std::vector<float>(kGeoDim, 0.0f));  // rows 33-36: zero
        std::vector<float> p(kGeoDim);
        for (auto& x : p) x = u(rng) * 0.001f;
        for (int i = 0; i < 10; ++i) {  // rows 37-46: a cluster beside the origin
            auto v = p;
            v[static_cast<std::size_t>(i) % kGeoDim] += 0.001f * static_cast<float>(i + 1);
            vs.push_back(v);
        }
        std::vector<systems::StructuredDocument> batch;
        for (std::size_t i = 0; i < vs.size(); ++i)
            batch.push_back({"Geometric row " + std::to_string(i) + ".", vs[i], ""});
        systems::IngestPipeline pipeline(arena, std::make_unique<systems::StubEmbeddingProvider>(kGeoDim), cfg);
        auto r = pipeline.ingest_structured(batch);
        ASSERT_TRUE(r.has_value()) << r.error();
        ids_ = pipeline.run_entity_ids();
        ASSERT_EQ(ids_.size(), vs.size());
        // Tombstones: 8 of the cluster's 10 rows (the index skips them).
        // The two survivors' nearest are then the zero vectors, which are
        // excluded: their first requests fall short and must be widened.
        for (std::size_t i = 38; i < 46; ++i) ASSERT_TRUE(arena.entities().destroy(ids_[i]));
        arena.flush();
    }
    void TearDown() override {
        std::filesystem::remove_all(core::named_projection_dir(arena_file_.path()));
        std::filesystem::remove(systems::provenance_log_path(arena_file_.path()));
    }
    std::optional<ArenaSession> build(const std::string& name, uint32_t k,
                                      core::SelfPolicy self = core::SelfPolicy::Exclude) {
        ArenaSession::Options o;
        o.read_only = true;
        o.graph_k = k;
        o.projection_name = name;
        o.projection_build = core::ProjectionRecipe::Directed;
        o.projection_self = self;
        return ArenaSession::open(arena_file_.string(), o);
    }
    std::optional<core::ProjectionDescriptor> descriptor(const std::string& name) {
        std::string why;
        auto d = core::read_projection_descriptor(core::named_projection_descriptor(arena_file_.path(), name), why);
        EXPECT_TRUE(d.has_value()) << why;
        return d;
    }
};

TEST_F(GeometricLayerTest, RowsAreFilledTiedByPassageAndAccounted) {
    constexpr uint32_t k = 2;
    auto s = build("geo", k);
    ASSERT_TRUE(s.has_value());
    const auto& live = s->live_entities();
    ASSERT_EQ(live.size(), 39u) << "47 rows, 8 destroyed";
    std::map<EntityId, uint32_t> node;
    for (uint32_t i = 0; i < live.size(); ++i) node[live[i]] = i;
    const auto at = [&](std::size_t row) { return node.at(ids_[row]); };
    const std::set<uint32_t> zero{at(33), at(34), at(35), at(36)};

    // Independently: each row's choices, and what it met.
    core::ProjectionAccounting want;
    want.rows = static_cast<uint32_t>(live.size());
    std::set<std::pair<uint32_t, uint32_t>> arcs;
    for (uint32_t i = 0; i < live.size(); ++i) {
        if (zero.count(i)) {
            ++want.zero_vectors;
            continue;
        }
        const auto o = own_choices(*s, i, k, 0, zero);
        const auto& kept = o.picks;
        ASSERT_EQ(kept.size(), k) << i;
        want.boundary_ties += o.tie ? 1 : 0;
        want.refilled_rows += o.refilled ? 1 : 0;
        want.duplicate_rows += std::any_of(kept.begin(), kept.end(), [](const auto& c) { return c.second <= 0.0f; });
        for (const auto& c : kept) arcs.insert({i, c.first});
    }
    std::set<std::pair<uint32_t, uint32_t>> got;
    for (uint32_t u = 0; u < s->graph().num_nodes(); ++u)
        for (const auto& e : s->graph().neighbors(u)) got.insert({u, e.target});
    EXPECT_EQ(got, arcs);
    for (const auto z : zero) EXPECT_TRUE(s->graph().neighbors(z).empty()) << "a zero vector has no choices";
    for (const auto& [u, v] : got) EXPECT_FALSE(zero.count(v)) << "a zero vector is never chosen";

    // Ties go to the smaller passage id: row 0's three duplicates all lie at
    // length 0, so it keeps the two with the smallest ids.
    std::vector<uint32_t> dup;
    for (const auto& e : s->graph().neighbors(at(0))) dup.push_back(e.target);
    std::sort(dup.begin(), dup.end());
    EXPECT_EQ(dup, (std::vector<uint32_t>{at(30), at(31)}));

    const auto d = descriptor("geo");
    ASSERT_TRUE(d.has_value());
    ASSERT_TRUE(d->accounting.has_value());
    const auto& a = *d->accounting;
    EXPECT_EQ(a.rows, want.rows);
    EXPECT_EQ(a.zero_vectors, 4u);
    EXPECT_EQ(a.shortage_rows, 0u);
    EXPECT_EQ(a.duplicate_rows, want.duplicate_rows);
    EXPECT_GE(a.duplicate_rows, 4u) << "row 0 and its three copies";
    EXPECT_EQ(a.boundary_ties, want.boundary_ties);
    EXPECT_GE(a.boundary_ties, 4u);
    EXPECT_EQ(a.refilled_rows, want.refilled_rows);
    EXPECT_GE(a.refilled_rows, 2u) << "the cluster's survivors meet the zero vectors first";
}

TEST_F(GeometricLayerTest, AWidthBeyondTheCorpusIsAShortageAndTheLegacyWindowKeepsNoAccount) {
    // 35 usable rows: every one of them is short of k = 40.
    auto s = build("wide", 40);
    ASSERT_TRUE(s.has_value());
    (void)s->graph();
    const auto d = descriptor("wide");
    ASSERT_TRUE(d.has_value() && d->accounting.has_value());
    EXPECT_EQ(d->accounting->shortage_rows, 35u);
    EXPECT_EQ(d->accounting->zero_vectors, 4u);
    for (uint32_t u = 0; u < s->graph().num_nodes(); ++u)
        EXPECT_LE(s->graph().neighbors(u).size(), 34u) << u;

    // A repair measures against exact neighbours under the same rule: zero
    // vectors are not neighbours there either, so a full beam is exact.
    {
        ArenaSession::Options o;
        o.read_only = true;
        o.graph_k = 2;
        o.projection_name = "repaired";
        o.projection_build = core::ProjectionRecipe::Directed;
        o.projection_repair = core::ProjectionRepair{.ef = 200, .below = 1.0, .sample = 100};
        auto r = ArenaSession::open(arena_file_.string(), o);
        ASSERT_TRUE(r.has_value());
        (void)r->graph();
        const auto rd = descriptor("repaired");
        ASSERT_TRUE(rd.has_value() && rd->repair_report.has_value());
        EXPECT_EQ(rd->repair_report->sampled, 35u) << "every usable row; zero rows have no truth";
        EXPECT_DOUBLE_EQ(rd->repair_report->recall_after, 1.0);
    }
    auto w = build("legacy", 2, core::SelfPolicy::Window);
    ASSERT_TRUE(w.has_value());
    (void)w->graph();
    const auto l = descriptor("legacy");
    ASSERT_TRUE(l.has_value());
    EXPECT_FALSE(l->accounting.has_value()) << "the legacy window is reported as it always was";
}

// The radius projection: "Declared distance is at most r", with
// heterogeneous degrees.
TEST_F(GeometricLayerTest, ARadiusProjectionKeepsEveryPairWithinR) {
    // Brute force over a first session: every usable pair's analysis length.
    std::map<std::pair<uint32_t, uint32_t>, float> length;
    std::set<uint32_t> zero;
    uint32_t n = 0;
    {
        auto s = build("probe", 2);
        ASSERT_TRUE(s.has_value());
        const auto& live = s->live_entities();
        n = static_cast<uint32_t>(live.size());
        std::map<EntityId, uint32_t> node;
        for (uint32_t i = 0; i < n; ++i) node[live[i]] = i;
        for (const int row : {33, 34, 35, 36}) zero.insert(node.at(ids_[static_cast<std::size_t>(row)]));
        for (uint32_t i = 0; i < n; ++i) {
            if (zero.count(i)) continue;
            const float* v = s->get_vector(live[i]);
            for (const auto& r : s->hnsw().exact_search(v, n + 8)) {
                const auto it = node.find(r.entity_id);
                if (it == node.end() || it->second == i || zero.count(it->second)) continue;
                length[{i, it->second}] = s->hnsw().analysis_length(v, r.entity_id, r.distance);
            }
        }
    }
    std::vector<float> all;
    for (const auto& [pair, l] : length) all.push_back(l);
    std::sort(all.begin(), all.end());
    const double r = all[all.size() / 10];  // about a tenth of the pairs
    ArenaSession::Options o;
    o.read_only = true;
    o.graph_k = 2;
    o.projection_name = "near";
    o.projection_build = core::ProjectionRecipe::Radius;
    o.projection_radius = r;
    auto s = ArenaSession::open(arena_file_.string(), o);
    ASSERT_TRUE(s.has_value());
    EXPECT_NE(s->graph_source_detail().find("radius r="), std::string::npos) << s->graph_source_detail();
    std::set<std::pair<uint32_t, uint32_t>> want, got;
    for (const auto& [pair, l] : length)
        if (l <= r) want.insert(pair);
    for (uint32_t u = 0; u < s->graph().num_nodes(); ++u)
        for (const auto& e : s->graph().neighbors(u)) got.insert({u, e.target});
    EXPECT_EQ(got, want);
    // Heterogeneous degrees, isolated rows among them, and some row above k.
    std::map<uint32_t, std::size_t> degree;
    for (const auto& [u, v] : want) ++degree[u];
    std::size_t isolated = 0, most = 0;
    for (uint32_t i = 0; i < n; ++i) {
        if (zero.count(i)) continue;
        const auto d = degree.count(i) ? degree[i] : 0u;
        isolated += d == 0 ? 1 : 0;
        most = std::max(most, d);
    }
    EXPECT_GT(most, 2u) << "a radius is not a width";
    EXPECT_GT(isolated, 0u);
    const auto d = descriptor("near");
    ASSERT_TRUE(d.has_value());
    ASSERT_TRUE(d->radius.has_value());
    EXPECT_DOUBLE_EQ(*d->radius, r);
    EXPECT_EQ(d->recipe, core::ProjectionRecipe::Radius);
    ASSERT_TRUE(d->accounting.has_value());
    EXPECT_EQ(d->accounting->shortage_rows, isolated) << "for a radius, a shortage is an isolated row";
    EXPECT_EQ(d->accounting->zero_vectors, 4u);
    EXPECT_GT(d->accounting->refilled_rows, 0u) << "rows with more than k + 2 pairs within r widen";
    // Reloads by name; another radius is another key.
    {
        ArenaSession::Options again;
        again.read_only = true;
        again.projection_name = "near";
        auto t = ArenaSession::open(arena_file_.string(), again);
        ASSERT_TRUE(t.has_value());
        EXPECT_EQ(t->probe_projection(), "hit");
        std::set<std::pair<uint32_t, uint32_t>> reloaded;
        for (uint32_t u = 0; u < t->graph().num_nodes(); ++u)
            for (const auto& e : t->graph().neighbors(u)) reloaded.insert({u, e.target});
        EXPECT_EQ(reloaded, want);
    }
    {
        auto other = o;
        other.projection_name = "nearer";
        other.projection_radius = r / 2;
        auto t = ArenaSession::open(arena_file_.string(), other);
        ASSERT_TRUE(t.has_value());
        (void)t->graph();
        const auto od = descriptor("nearer");
        ASSERT_TRUE(od.has_value());
        EXPECT_NE(od->key, d->key);
    }
    // Refusals: a radius recipe without r, r on another recipe, r <= 0 or
    // not finite, the legacy window, a repair.
    const auto refused = [&](ArenaSession::Options bad) {
        bad.projection_name = "bad";
        EXPECT_THROW((void)ArenaSession::open(arena_file_.string(), bad), std::invalid_argument);
    };
    {
        auto b = o; b.projection_radius.reset(); refused(b);
        b = o; b.projection_build = core::ProjectionRecipe::Union; refused(b);
        b = o; b.projection_radius = 0.0; refused(b);
        b = o; b.projection_radius = std::numeric_limits<double>::infinity(); refused(b);
        b = o; b.projection_self = core::SelfPolicy::Window; refused(b);
        b = o; b.projection_repair = core::ProjectionRepair{.ef = 50}; refused(b);
    }
    // A descriptor whose radius does not fit its recipe is refused.
    const auto path = core::named_projection_descriptor(arena_file_.path(), "near");
    std::string text;
    {
        std::ifstream in(path);
        text.assign(std::istreambuf_iterator<char>(in), {});
    }
    const auto at = text.find("\"radius\":");
    ASSERT_NE(at, std::string::npos) << text;
    const auto end = text.find(',', at);
    std::ofstream(path) << text.substr(0, at) + text.substr(end + 1);
    std::string why;
    EXPECT_FALSE(core::read_projection_descriptor(path, why).has_value());
    EXPECT_NE(why.find("invalid radius"), std::string::npos) << why;
}

TEST_F(GeometricLayerTest, TheCliBuildsARadiusProjection) {
    if (apeiron::test::aprn_binary_path().empty()) GTEST_SKIP() << "build/bin/aprn not found";
    const std::string a = "\"" + arena_file_.string() + "\"";
    auto [code, out] = apeiron::test::run_aprn("graph build " + a + " --name ball --projection radius --radius 0.75");
    EXPECT_EQ(code, 0) << out;
    EXPECT_NE(out.find("Projection ball: radius r=0.75, inverse kernel, self exclude"), std::string::npos) << out;
    EXPECT_NE(out.find("  Rows: 39 live, 4 zero vectors excluded"), std::string::npos) << out;
    std::tie(code, out) = apeiron::test::run_aprn("graph build " + a + " --name ball --projection radius --radius 0.75 --json");
    EXPECT_NE(out.find("\"recipe\":\"radius\""), std::string::npos) << out;
    EXPECT_NE(out.find("\"radius\":0.75"), std::string::npos) << out;
    for (const std::string bad : {" --name x --projection radius", " --name x --radius 0.5",
                                  " --name x --projection radius --radius 0", " --name x --projection radius --radius nan",
                                  " --name x --projection radius --radius 1x",
                                  " --name x --projection radius --radius 1 --self window",
                                  " --name x --projection radius --radius 1 --repair 40", " --radius 1"})
        EXPECT_EQ(apeiron::test::run_aprn("graph build " + a + bad).first, 2) << bad;
}

class ProjectionRepairTest : public ::testing::Test {
protected:
    static constexpr uint32_t kRepairDim = 16;
    TempFile arena_file_;

    void SetUp() override {
        ::unsetenv("APRN_PROJECTION_CACHE");
        core::ArenaOptions opts;
        opts.path = arena_file_.path();
        opts.size_mb = 16;
        opts.entity_capacity = 2048;
        core::HyperArena arena(opts);
        systems::IngestConfig cfg;
        cfg.chunk.chunk_size = 256;
        cfg.chunk.chunk_overlap = 0;
        cfg.chunk.min_chunk_len = 4;
        cfg.build_graph = false;
        cfg.hnsw.dim = kRepairDim;
        cfg.hnsw.seed = 11;
        cfg.hnsw.M = 4;
        cfg.hnsw.ef_construction = 8;
        cfg.hnsw.ef_search = 8;
        std::mt19937 rng(5);
        std::uniform_real_distribution<float> u(-1.0f, 1.0f);
        std::vector<systems::StructuredDocument> batch;
        for (int i = 0; i < 600; ++i) {
            std::vector<float> v(kRepairDim);
            for (auto& x : v) x = u(rng);
            batch.push_back({"Row " + std::to_string(i) + " of the repair fixture.", v, ""});
        }
        systems::IngestPipeline pipeline(arena, std::make_unique<systems::StubEmbeddingProvider>(kRepairDim), cfg);
        auto r = pipeline.ingest_structured(batch);
        ASSERT_TRUE(r.has_value()) << r.error();
        arena.flush();
    }
    void TearDown() override {
        std::filesystem::remove_all(core::named_projection_dir(arena_file_.path()));
        std::filesystem::remove(systems::provenance_log_path(arena_file_.path()));
    }
    std::optional<ArenaSession> build(const std::string& name, std::optional<core::ProjectionRepair> repair) {
        ArenaSession::Options o;
        o.read_only = true;
        o.graph_k = 8;
        o.projection_name = name;
        o.projection_build = core::ProjectionRecipe::Union;
        o.projection_repair = repair;
        return ArenaSession::open(arena_file_.string(), o);
    }
};

TEST_F(ProjectionRepairTest, LowRecallRowsAndTheirChoicesAreSearchedAgainWithTheWiderBeam) {
    // 600 rows over a sample of 70: the step is ceil(600/70) = 9, not 8.
    // A bar of 7/8 is reachable by recall@8: a row at exactly 7/8 is not low.
    const core::ProjectionRepair repair{.ef = 200, .below = 0.875, .sample = 70};
    std::set<std::pair<uint32_t, uint32_t>> plain, fixed;
    {
        auto s = build("plain", std::nullopt);
        ASSERT_TRUE(s.has_value());
        plain = arcs_of(s->graph());
    }
    auto s = build("fixed", repair);
    ASSERT_TRUE(s.has_value());
    EXPECT_NE(s->graph_source_detail().find("low-recall rows repaired with ef 200"), std::string::npos)
        << s->graph_source_detail();
    fixed = arcs_of(s->graph());

    // Independently: the same sample, recall, region and searches.
    const auto& live = s->live_entities();
    const auto n = static_cast<uint32_t>(live.size());
    ASSERT_EQ(n, 600u);
    std::map<EntityId, uint32_t> node;
    for (uint32_t i = 0; i < n; ++i) node[live[i]] = i;
    const auto& h = s->hnsw();
    const auto rows = [&](uint32_t i, const std::vector<core::SearchResult>& rs) {
        std::vector<uint32_t> out;
        for (const auto& r : rs)
            if (const auto it = node.find(r.entity_id); it != node.end() && it->second != i) out.push_back(it->second);
        return out;
    };
    const auto own = [&](uint32_t i, std::size_t ef) {  // k = 8 distinct non-self choices
        std::vector<uint32_t> out;
        for (const auto& [t, l] : own_choices(*s, i, 8, ef).picks) out.push_back(t);
        return out;
    };
    std::vector<std::vector<uint32_t>> choice(n);
    for (uint32_t i = 0; i < n; ++i) choice[i] = own(i, 0);
    const uint32_t step = (n + 69) / 70;
    std::vector<std::pair<uint32_t, std::vector<uint32_t>>> truth;
    for (uint32_t i = 0; i < n && truth.size() < 70; i += step) {
        auto t = rows(i, h.exact_search(s->get_vector(live[i]), 9));
        t.resize(std::min<std::size_t>(t.size(), 8));
        truth.emplace_back(i, t);
    }
    const auto recall = [&](uint32_t i, const std::vector<uint32_t>& t) {
        double hit = 0;
        for (const auto x : t) hit += std::count(choice[i].begin(), choice[i].end(), x) ? 1 : 0;
        return hit / static_cast<double>(t.size());
    };
    std::set<uint32_t> region;
    double before = 0;
    uint32_t low = 0;
    for (const auto& [i, t] : truth) {
        const double r = recall(i, t);
        before += r;
        if (r < 0.875) {
            ++low;
            region.insert(i);
            region.insert(choice[i].begin(), choice[i].end());
        }
    }
    ASSERT_GT(low, 0u) << "the weak index should miss neighbours";
    for (const auto i : region) choice[i] = own(i, 200);
    double after = 0;
    for (const auto& [i, t] : truth) after += recall(i, t);
    std::set<std::pair<uint32_t, uint32_t>> want;
    for (uint32_t i = 0; i < n; ++i)
        for (const auto t : choice[i]) {
            want.insert({i, t});
            want.insert({t, i});
        }
    EXPECT_EQ(fixed, want);
    EXPECT_NE(fixed, plain);

    std::string why;
    const auto d = core::read_projection_descriptor(core::named_projection_descriptor(arena_file_.path(), "fixed"), why);
    ASSERT_TRUE(d.has_value()) << why;
    ASSERT_TRUE(d->repair.has_value());
    EXPECT_EQ(d->repair->ef, 200u);
    EXPECT_EQ(d->repair->below, 0.875);
    EXPECT_EQ(d->repair->sample, 70u);
    ASSERT_TRUE(d->repair_report.has_value());
    EXPECT_EQ(d->repair_report->sampled, truth.size());
    EXPECT_EQ(d->repair_report->low_rows, low);
    EXPECT_EQ(d->repair_report->rebuilt_rows, region.size());
    EXPECT_NEAR(d->repair_report->recall_before, before / static_cast<double>(truth.size()), 1e-12);
    EXPECT_NEAR(d->repair_report->recall_after, after / static_cast<double>(truth.size()), 1e-12);
    EXPECT_GT(d->repair_report->recall_after, d->repair_report->recall_before);

    // The repair is part of the recipe: its own key; reopened by name it loads.
    const auto plain_d = core::read_projection_descriptor(core::named_projection_descriptor(arena_file_.path(), "plain"), why);
    ASSERT_TRUE(plain_d.has_value());
    EXPECT_FALSE(plain_d->repair.has_value());
    EXPECT_NE(plain_d->key, d->key);
    s.reset();
    ArenaSession::Options o;
    o.read_only = true;
    o.projection_name = "fixed";
    auto again = ArenaSession::open(arena_file_.string(), o);
    ASSERT_TRUE(again.has_value());
    EXPECT_EQ(again->probe_projection(), "hit");
    EXPECT_EQ(arcs_of(again->graph()), want);
    // Another beam is another recipe.
    for (const auto& other : {core::ProjectionRepair{.ef = 300, .below = 0.875, .sample = 70},
                              core::ProjectionRepair{.ef = 200, .below = 0.75, .sample = 70},
                              core::ProjectionRepair{.ef = 200, .below = 0.875, .sample = 71}}) {
        auto changed = build("fixed", other);
        ASSERT_TRUE(changed.has_value());
        EXPECT_NE(changed->probe_projection(), "hit") << other.ef << " " << other.below << " " << other.sample;
    }
}

TEST_F(ProjectionRepairTest, AnInvalidRepairIsRefused) {
    for (const auto& bad : {core::ProjectionRepair{.ef = 0, .below = 0.9, .sample = 10},
                            core::ProjectionRepair{.ef = 50, .below = 0.0, .sample = 10},
                            core::ProjectionRepair{.ef = 50, .below = 1.5, .sample = 10},
                            core::ProjectionRepair{.ef = 50, .below = 0.9, .sample = 0}}) {
        EXPECT_THROW((void)build("bad", bad), std::invalid_argument);
    }
    // A descriptor naming an invalid repair is refused too.
    {
        auto ok = build("ok", core::ProjectionRepair{.ef = 50, .below = 0.9, .sample = 10});
        ASSERT_TRUE(ok.has_value());
        (void)ok->graph();  // the build writes the projection and its descriptor
    }
    const auto desc = core::named_projection_descriptor(arena_file_.path(), "ok");
    std::string text;
    {
        std::ifstream in(desc);
        text.assign(std::istreambuf_iterator<char>(in), {});
    }
    const auto at = text.find("\"ef\":50");
    ASSERT_NE(at, std::string::npos) << text;
    std::ofstream(desc) << text.substr(0, at) + "\"ef\":0" + text.substr(at + 7);
    std::string why;
    EXPECT_FALSE(core::read_projection_descriptor(desc, why).has_value());
    EXPECT_NE(why.find("invalid repair"), std::string::npos) << why;
}

TEST_F(ProjectionRepairTest, TheCliRepairsAndReports) {
    if (apeiron::test::aprn_binary_path().empty()) GTEST_SKIP() << "build/bin/aprn not found";
    const std::string a = "\"" + arena_file_.string() + "\"";
    auto [code, out] = apeiron::test::run_aprn("graph build " + a +
                                               " --neighbors 8 --name fixed --repair 200 --repair-below 0.99 --repair-sample 50");
    EXPECT_EQ(code, 0) << out;
    EXPECT_NE(out.find("Repair (GRA-03): "), std::string::npos) << out;
    EXPECT_NE(out.find(" sampled rows below recall 0.99; "), std::string::npos) << out;
    std::tie(code, out) = apeiron::test::run_aprn("graph build " + a + " --neighbors 8 --name fixed --repair 200 "
                                                  "--repair-below 0.99 --repair-sample 50 --json");
    EXPECT_EQ(code, 0);
    EXPECT_NE(out.find("\"repair\":{\"ef\":200,\"below\":0.99,\"sample\":50,\"sampled\":50,"), std::string::npos) << out;
    EXPECT_EQ(apeiron::test::run_aprn("graph build " + a + " --repair 200").first, 2);
    EXPECT_EQ(apeiron::test::run_aprn("graph build " + a + " --name x --repair-below 0.5").first, 2);
    {
        // Its own reason, on standard error.
        const std::string cmd = "\"" + apeiron::test::aprn_binary_path().string() + "\" graph build " + a +
                                " --name x --repair-below 0.5 2>&1";
        FILE* pipe = popen(cmd.c_str(), "r");
        ASSERT_NE(pipe, nullptr);
        std::string text;
        char buf[512];
        while (std::fgets(buf, sizeof buf, pipe)) text += buf;
        pclose(pipe);
        EXPECT_NE(text.find("need --repair EF"), std::string::npos) << text;
    }
    EXPECT_EQ(apeiron::test::run_aprn("graph build " + a + " --name x --repair 0").first, 2);
    EXPECT_EQ(apeiron::test::run_aprn("graph build " + a + " --name x --repair 50 --repair-below 2").first, 2);
    EXPECT_EQ(apeiron::test::run_aprn("graph info " + a + " --repair 50").first, 1);
}

// Spec v1.1 recovery guide, "Opening is slow: separate mapping,
// verification and projection costs": the open is a trace root with a
// mapping span; the sidecar key's file hash is a validation span and its
// load a graph_build span whose status is the cache state; a derivation is
// a graph_build span of its own. aprn_projection_build_seconds tells a
// load (knn_load) from a derivation (knn_derive).
TEST_F(ProjectionSidecarTest, OpeningIsTracedByStageAndProjectionsAreTimedByRecipe) {
    const auto field = [](const std::string& line, const std::string& key) {
        const auto at = line.find("\"" + key + "\":");
        if (at == std::string::npos) return std::string();
        const auto b = at + key.size() + 3;
        return line.substr(b, line.find_first_of(",}", b) - b);
    };
    const auto spans = [&](const std::string& stage) {
        std::vector<std::string> out;
        for (const auto& l : core::trace_captured())
            if (field(l, "stage") == "\"" + stage + "\"") out.push_back(l);
        return out;
    };
    const auto timed = [](const char* recipe) {
        return core::metric_histogram_count("aprn_projection_build_seconds", {{"recipe", recipe}});
    };
    core::metrics_reset();
    core::trace_reset();
    core::trace_capture(true);

    // First open: the sidecar is missing, the graph is derived.
    (void)run();
    auto opens = spans("open");
    ASSERT_EQ(opens.size(), 1u);
    EXPECT_EQ(field(opens[0], "status"), "\"ok\"");
    auto mapping = spans("mapping");
    ASSERT_EQ(mapping.size(), 1u);
    EXPECT_EQ(field(mapping[0], "parent"), field(opens[0], "span"));
    EXPECT_EQ(field(mapping[0], "bytes"), std::to_string(std::filesystem::file_size(arena_file_.path())));
    auto builds = spans("graph_build");
    ASSERT_EQ(builds.size(), 2u);  // the missed load, then the derivation
    EXPECT_EQ(field(builds[0], "status"), "\"missing\"");
    EXPECT_NE(field(builds[1], "rows"), "");
    EXPECT_EQ(timed("knn_derive"), 1u);
    EXPECT_EQ(timed("knn_load"), 0u);  // a miss loads nothing
    auto hashing = spans("validation");
    ASSERT_EQ(hashing.size(), 1u);
    EXPECT_EQ(field(hashing[0], "bytes"), std::to_string(std::filesystem::file_size(arena_file_.path())));

    // Second open: the sidecar hits and nothing is derived.
    core::trace_reset();
    core::trace_capture(true);
    (void)run();
    builds = spans("graph_build");
    ASSERT_EQ(builds.size(), 1u);
    EXPECT_EQ(field(builds[0], "status"), "\"hit\"");
    EXPECT_NE(field(builds[0], "arcs"), "0");
    EXPECT_EQ(timed("knn_derive"), 1u);
    EXPECT_EQ(timed("knn_load"), 1u);

    // An open that fails after it began is a root with status error.
    core::trace_reset();
    core::trace_capture(true);
    apeiron::test::TempFile empty;
    {
        core::ArenaOptions o;
        o.path = empty.path();
        o.size_mb = 4;
        o.entity_capacity = 16;
        core::HyperArena a(o);
        a.flush();
    }
    EXPECT_FALSE(ArenaSession::open(empty.string(), ArenaSession::Options{}).has_value());
    opens = spans("open");
    ASSERT_EQ(opens.size(), 1u);
    EXPECT_EQ(field(opens[0], "status"), "\"error\"");

    core::trace_capture(false);
    core::trace_reset();
    core::metrics_reset();
}
