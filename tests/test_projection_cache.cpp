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
#include "apeiron/core/ProjectionCache.hpp"

#include "test_helpers.hpp"

#include <gtest/gtest.h>

#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <limits>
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
    ASSERT_EQ(bytes.size(), 72u + 8u * 4u + 16u * 4u + 32u);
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
    invalid(bytes.substr(0, bytes.size() - 1), "size 199 bytes, expected 200");
    { auto b = bytes; b[0] = 'X'; invalid(b, "not a projection sidecar"); }
    { auto b = bytes; b[8] = 2; invalid(b, "codec version 2"); }
    { auto b = bytes; b[12] = 20; invalid(b, "record size"); }
    { auto b = bytes; b[64] = 2; invalid(b, "unknown flags"); }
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
