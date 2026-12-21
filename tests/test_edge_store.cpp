// ============================================================================
// Apeiron — EdgeStore Tests (T2-01: persisted graph edges)
// ============================================================================
//
// Coverage:
//   - On-disk record layout pinned to 24 bytes at fixed field offsets
//   - Fresh arenas carve the store at the graph-region tail; too-small
//     arenas stay legacy (all-zero edge fields)
//   - Record append + read-back for all four EdgeTypes (exact floats)
//   - Append overflow fails cleanly; clear() resets
//   - save_graph round-trips a mixed graph exactly (incl. one-sided and
//     self-loop half-edges); duplicates deduped; out-of-range records
//     skipped on load
//   - save_graph overflow keeps the previous store fully intact
//   - save_graph migrates a hand-built legacy arena (carve + write once)
//   - HNSW inserts fail cleanly at the persisted ceiling and at the
//     dynamic (mid-session carve) ceiling — store bytes never touched
//   - Full legacy→migrate→reload flow through IngestPipeline +
//     ArenaSession (the CLI's exact chokepoints), proving the load path
//     via a non-HNSW probe edge with exact float round-trip
//   - ArenaSession::open(writable) migrates a legacy arena in-open;
//     persist_edges() then round-trips a mutation
//   - Read-only opens never migrate and never rewrite the store
//   - Graph duplicate-edge guard (T2-11 precondition)
// ============================================================================

#include "apeiron/Apeiron.hpp"

#include "test_helpers.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iterator>
#include <map>
#include <utility>
#include <vector>

#include <sys/wait.h>
#include <unistd.h>

using namespace apeiron;
using apeiron::test::TempFile;

namespace {

/// Dimension used by the stub embedder and the HNSW test configs.
constexpr uint32_t kDim = 8;

/// Deterministic per-entity vectors for the HNSW ceiling tests (8 unit-ish
/// vectors, L2 metric — no normalization hazards).
const std::vector<std::vector<float>>& hnsw_vec_table() {
    static const std::vector<std::vector<float>> table = [] {
        std::vector<std::vector<float>> v(8, std::vector<float>(4, 0.0f));
        for (uint32_t i = 0; i < 8; ++i) {
            v[i][0] = 1.0f;
            v[i][1] = 0.25f * static_cast<float>(i);
            v[i][2] = 0.5f;
            v[i][3] = 1.0f / (1.0f + static_cast<float>(i));
        }
        return v;
    }();
    return table;
}

/// Snapshot of every directed half-edge of a graph, keyed by (src, target).
std::map<std::pair<uint32_t, uint32_t>, core::HalfEdge>
snapshot_edges(const core::Graph& g) {
    std::map<std::pair<uint32_t, uint32_t>, core::HalfEdge> out;
    g.for_each_edge([&out](uint32_t src, const core::HalfEdge& e) {
        out[{src, e.target}] = e;
    });
    return out;
}

/// Field-exact comparison of two half-edge snapshots.
::testing::AssertionResult snapshots_equal(
    const std::map<std::pair<uint32_t, uint32_t>, core::HalfEdge>& a,
    const std::map<std::pair<uint32_t, uint32_t>, core::HalfEdge>& b) {
    if (a.size() != b.size()) {
        return ::testing::AssertionFailure()
               << "half-edge counts differ: " << a.size() << " vs " << b.size();
    }
    for (const auto& [key, ea] : a) {
        auto it = b.find(key);
        if (it == b.end()) {
            return ::testing::AssertionFailure()
                   << "missing half-edge " << key.first << " -> " << key.second;
        }
        const auto& eb = it->second;
        if (ea.weight != eb.weight || ea.conductivity != eb.conductivity ||
            ea.length != eb.length || ea.type != eb.type) {
            return ::testing::AssertionFailure()
                   << "field mismatch on " << key.first << " -> "
                   << key.second << " (weight " << ea.weight << "/"
                   << eb.weight << ", conductivity " << ea.conductivity << "/"
                   << eb.conductivity << ", length " << ea.length << "/"
                   << eb.length << ")";
        }
    }
    return ::testing::AssertionSuccess();
}

} // namespace

// ---------------------------------------------------------------------------
// Fixture: temp arena + superblock surgery helpers
// ---------------------------------------------------------------------------

class EdgeStoreTest : public ::testing::Test {
protected:
    static constexpr std::size_t kPage = 4096;

    TempFile arena_file_;
    std::unique_ptr<core::HyperArena> arena_;

    void SetUp() override { make_arena(8); }

    /// Create a FRESH arena of `size_mb` MiB at the fixture path (any
    /// arena from a previous call is released and its file removed first,
    /// so every call sees a pristine all-zero superblock).
    void make_arena(std::size_t size_mb, uint64_t capacity = 1024) {
        arena_.reset();
        std::filesystem::remove(arena_file_.path());
        core::ArenaOptions opts;
        opts.path = arena_file_.path();
        opts.size_mb = size_mb;
        opts.entity_capacity = capacity;
        arena_ = std::make_unique<core::HyperArena>(opts);
    }

    core::Superblock& sb() { return arena_->superblock(); }
    const core::Superblock& sb() const { return arena_->superblock(); }

    /// Simulate a pre-T2-01 arena: all edge fields back to zero.
    void zero_edge_fields() {
        auto& s = sb();
        s.edge_store_offset = 0;
        s.edge_store_capacity = 0;
        s.edge_store_used = 0;
        s.edge_count = 0;
        s.edge_record_size = 0;
    }

    /// Hand-place a store reservation of exactly `capacity` bytes at the
    /// graph-region tail (bypasses EdgeStore::carve's formula on purpose
    /// — used only to construct ceiling/overflow fixtures).
    void hand_carve(std::size_t capacity) {
        auto& s = sb();
        const auto graph_size = static_cast<std::size_t>(s.graph_size);
        ASSERT_LT(capacity, graph_size);
        s.edge_store_capacity = static_cast<uint64_t>(capacity);
        s.edge_store_offset =
            s.graph_offset + static_cast<uint64_t>(graph_size - capacity);
        s.edge_store_used = 0;
        s.edge_count = 0;
        s.edge_record_size =
            static_cast<uint32_t>(core::EdgeStore::kRecordSize);
    }

    std::byte* store_region() {
        return core::EdgeStore::region_base(*arena_);
    }

    std::size_t store_region_size() const {
        return static_cast<std::size_t>(sb().edge_store_capacity);
    }

    void fill_store(std::byte value) {
        std::memset(store_region(), static_cast<int>(value),
                    store_region_size());
    }

    bool store_bytes_are(std::byte value) const {
        const auto* p = core::EdgeStore::region_base(*arena_);
        const std::byte* end = p + store_region_size();
        return std::all_of(p, end, [value](std::byte b) { return b == value; });
    }

    /// Write a two-line document and ingest it with the stub embedder.
    /// Keeps the pipeline alive so the caller can probe its graph via `probe`.
    /// With `save_edges` (the cmd_ingest flow) the built graph is persisted
    /// through EdgeStore::save_graph before the flush — mirroring the CLI's
    /// only graph-producing writable flow.
    void ingest_document(
        const std::function<void(core::Graph&)>& probe = nullptr,
        bool save_edges = true) {
        TempFile doc(".txt");
        {
            // Enough text for several 128-char chunks (mirrors the pattern
            // in test_ingest.cpp) so the graph gets multiple nodes/edges.
            std::ofstream out(doc.path());
            for (int i = 0; i < 20; ++i) {
                out << "This is sentence number " << i
                    << " in our test document. ";
            }
        }
        auto embedder =
            std::make_unique<systems::StubEmbeddingProvider>(kDim, 42);
        systems::IngestConfig cfg;
        cfg.chunk.chunk_size = 128;
        cfg.chunk.chunk_overlap = 16;
        cfg.chunk.min_chunk_len = 16;
        cfg.build_graph = true;
        cfg.graph_k = 3;
        cfg.hnsw.dim = kDim;
        systems::IngestPipeline pipeline(*arena_, std::move(embedder), cfg);
        auto result = pipeline.ingest_file(doc.path());
        ASSERT_TRUE(result.has_value()) << result.error();
        ASSERT_GT(result->entities_stored, 1u);
        if (probe) probe(pipeline.graph());
        if (save_edges) {
            auto saved =
                core::EdgeStore::save_graph(*arena_, pipeline.graph());
            ASSERT_TRUE(saved.ok) << saved.error;
        }
        arena_->flush();
    }

    core::HNSWConfig hnsw_cfg() const {
        return core::HNSWConfig{
            .M = 4,
            .ef_construction = 50,
            .ef_search = 20,
            .max_layers = 4,
            .dim = 4,
            .metric = core::simd::Metric::L2,
        };
    }

    auto hnsw_get_vec() {
        return [](EntityId eid) -> const float* {
            const auto& table = hnsw_vec_table();
            return table[static_cast<std::size_t>(eid % 8)].data();
        };
    }
};

// ---------------------------------------------------------------------------
// Record layout
// ---------------------------------------------------------------------------

TEST(EdgeStoreRecord, LayoutIsPinnedTo24Bytes) {
    using R = core::EdgeStore::Record;
    EXPECT_EQ(sizeof(R), 24u);
    EXPECT_EQ(core::EdgeStore::kRecordSize, 24u);
    EXPECT_EQ(offsetof(R, src), 0u);
    EXPECT_EQ(offsetof(R, dst), 4u);
    EXPECT_EQ(offsetof(R, weight), 8u);
    EXPECT_EQ(offsetof(R, conductivity), 12u);
    EXPECT_EQ(offsetof(R, length), 16u);
    EXPECT_EQ(offsetof(R, type), 20u);

    // Value-initialization zeroes the pad bytes.
    const R rec{};
    EXPECT_EQ(rec._pad[0], 0);
    EXPECT_EQ(rec._pad[1], 0);
    EXPECT_EQ(rec._pad[2], 0);
}

// ---------------------------------------------------------------------------
// Fresh-arena carve
// ---------------------------------------------------------------------------

TEST_F(EdgeStoreTest, FreshArenaCarvesStoreAtTail) {
    const auto graph_size = static_cast<std::size_t>(sb().graph_size);
    const auto capacity = static_cast<std::size_t>(sb().edge_store_capacity);

    EXPECT_TRUE(core::EdgeStore::present(sb()));
    EXPECT_EQ(sb().edge_record_size,
              static_cast<uint32_t>(core::EdgeStore::kRecordSize));
    EXPECT_EQ(sb().edge_store_used, 0u);
    EXPECT_EQ(sb().edge_count, 0u);
    EXPECT_EQ(capacity, core::EdgeStore::default_capacity(graph_size));
    EXPECT_EQ(capacity, std::max<std::size_t>(1024 * 1024,
                                                 graph_size / 4));
    // Tail placement: the store ends exactly at the region end.
    EXPECT_EQ(sb().edge_store_offset,
              sb().graph_offset + static_cast<uint64_t>(graph_size -
                                                        capacity));
}

TEST_F(EdgeStoreTest, TooSmallArenaStaysLegacy) {
    make_arena(1); // Graph region ~204 KiB — a 1 MiB store cannot fit.
    EXPECT_FALSE(core::EdgeStore::present(sb()));
    EXPECT_EQ(sb().edge_store_offset, 0u);
    EXPECT_EQ(sb().edge_store_capacity, 0u);
    EXPECT_EQ(sb().edge_store_used, 0u);
    EXPECT_EQ(sb().edge_count, 0u);
    EXPECT_EQ(sb().edge_record_size, 0u);
}

// ---------------------------------------------------------------------------
// Bounded ops: append / iterate / count / overflow / clear
// ---------------------------------------------------------------------------

TEST_F(EdgeStoreTest, AppendRoundtripsAllFourEdgeTypes) {
    auto store = core::EdgeStore::attach(*arena_);
    ASSERT_TRUE(store.has_value());

    using R = core::EdgeStore::Record;
    const std::vector<R> written = {
        R{.src = 0, .dst = 1, .weight = 0.25f, .conductivity = 1.5f,
           .length = 3.75f, .type = core::EdgeType::Original, ._pad = {}},
        R{.src = 1, .dst = 0, .weight = -0.5f, .conductivity = 0.03125f,
           .length = 1.0f / 3.0f, .type = core::EdgeType::Original, ._pad = {}},
        R{.src = 2, .dst = 7, .weight = 0.125f, .conductivity = 2.0f,
           .length = 8.0f, .type = core::EdgeType::HNSW, ._pad = {}},
        R{.src = 3, .dst = 9, .weight = 0.33333f, .conductivity = -1.25f,
           .length = 2.5f, .type = core::EdgeType::HNSW, ._pad = {}},
        R{.src = 4, .dst = 2, .weight = 1e-8f, .conductivity = 0.5f,
           .length = 1e8f, .type = core::EdgeType::Hallucinated,
           ._pad = {}},
        R{.src = 5, .dst = 5, .weight = 0.75f, .conductivity = 3.25f,
           .length = 0.125f, .type = core::EdgeType::Hallucinated,
           ._pad = {}},
        R{.src = 6, .dst = 3, .weight = 0.0f, .conductivity = 100.0f,
           .length = 0.0625f, .type = core::EdgeType::Physarum, ._pad = {}},
        R{.src = 9, .dst = 0, .weight = 42.0f, .conductivity = 0.0f,
           .length = 0.5f, .type = core::EdgeType::Physarum, ._pad = {}},
    };

    for (const auto& rec : written) {
        ASSERT_TRUE(store->append(rec));
    }
    EXPECT_EQ(store->count(), 8u);
    EXPECT_FALSE(store->full());

    const auto read = store->records();
    ASSERT_EQ(read.size(), written.size());
    for (std::size_t i = 0; i < written.size(); ++i) {
        EXPECT_EQ(read[i].src, written[i].src) << "record " << i;
        EXPECT_EQ(read[i].dst, written[i].dst) << "record " << i;
        EXPECT_EQ(read[i].weight, written[i].weight) << "record " << i;
        EXPECT_EQ(read[i].conductivity, written[i].conductivity)
            << "record " << i;
        EXPECT_EQ(read[i].length, written[i].length) << "record " << i;
        EXPECT_EQ(read[i].type, written[i].type) << "record " << i;
    }

    // The record array lives inside the graph region.
    const auto* region_begin = core::EdgeStore::region_base(*arena_);
    EXPECT_GE(reinterpret_cast<const std::byte*>(read.data()),
             region_begin);
    EXPECT_LE(reinterpret_cast<const std::byte*>(read.data()) +
                 read.size() * core::EdgeStore::kRecordSize,
             arena_->graph_base() + arena_->graph_capacity());
}

TEST_F(EdgeStoreTest, AppendOverflowFailsCleanlyAndClearResets) {
    auto store = core::EdgeStore::attach(*arena_);
    ASSERT_TRUE(store.has_value());

    const uint64_t cap_records = store->capacity_records();
    ASSERT_GT(cap_records, 1000u); // 1 MiB carve on an 8 MiB arena

    core::EdgeStore::Record rec{};
    rec.src = 1;
    rec.dst = 2;
    for (uint64_t i = 0; i < cap_records; ++i) {
        ASSERT_TRUE(store->append(rec)) << "append " << i;
    }
    EXPECT_EQ(store->count(), cap_records);
    EXPECT_TRUE(store->full());

    // One more append fails cleanly: nothing changes.
    EXPECT_FALSE(store->append(rec));
    EXPECT_EQ(store->count(), cap_records);
    EXPECT_EQ(store->records().size(), static_cast<std::size_t>(cap_records));

    store->clear();
    EXPECT_EQ(store->count(), 0u);
    EXPECT_FALSE(store->full());
    EXPECT_TRUE(store->records().empty());
    EXPECT_TRUE(store->append(rec));
    EXPECT_EQ(store->count(), 1u);
}

// ---------------------------------------------------------------------------
// save_graph / load_into round-trips
// ---------------------------------------------------------------------------

TEST_F(EdgeStoreTest, SaveLoadRoundtripsMixedGraphExactly) {
    core::Graph g(6);
    // Undirected pairs (both directions), all four types.
    ASSERT_TRUE(g.add_edge(0, 1, 0.25f, 4.0f, core::EdgeType::Original,
                          0.5f));
    ASSERT_TRUE(g.add_edge(1, 2, 0.5f, 2.0f, core::EdgeType::HNSW, 1.5f));
    ASSERT_TRUE(g.add_edge(2, 3, 0.125f, 8.0f, core::EdgeType::Hallucinated,
                          0.0625f));
    ASSERT_TRUE(g.add_edge(3, 4, 0.75f, 1.0f, core::EdgeType::Physarum, 2.25f));
    // One-sided directed half-edge.
    ASSERT_TRUE(g.add_directed_edge(5, 0, 0.3f, 3.0f,
                                 core::EdgeType::Hallucinated, 0.75f));
    // Self-loop.
    ASSERT_TRUE(g.add_edge(4, 4, 0.9f, 9.0f, core::EdgeType::Original, 0.1f));

    const auto expected = snapshot_edges(g);
    // 4*2 + 1 one-sided + 1 self-loop (the guard collapses the mirrored
    // duplicate of a self-loop, so it counts once).
    ASSERT_EQ(expected.size(), 10u);
    const auto before = g.num_edges();

    auto saved = core::EdgeStore::save_graph(*arena_, g);
    ASSERT_TRUE(saved.ok) << saved.error;
    // Four symmetric pairs are one record each (GRA-01); the one-sided
    // arc and the self-loop are directed records.
    EXPECT_EQ(saved.stored, 6u);
    EXPECT_EQ(saved.arcs, static_cast<uint64_t>(before));
    EXPECT_EQ(saved.duplicates, 0u);

    auto store = core::EdgeStore::attach(*arena_);
    ASSERT_TRUE(store.has_value());
    EXPECT_EQ(store->count(), 6u);

    core::Graph reloaded(6);
    auto loaded = store->load_into(reloaded);
    EXPECT_EQ(loaded.applied + loaded.duplicates, 6u);
    EXPECT_EQ(loaded.skipped, 0u);
    EXPECT_EQ(reloaded.num_edges(), before);

    EXPECT_TRUE(snapshots_equal(expected, snapshot_edges(reloaded)));

    // One-sidedness and the self-loop survive the round-trip exactly.
    EXPECT_TRUE(reloaded.has_edge(5, 0));
    EXPECT_FALSE(reloaded.has_edge(0, 5));
    EXPECT_TRUE(reloaded.has_edge(4, 4));
}

TEST_F(EdgeStoreTest, SuppressedRelationsPersistVisibleLast) {
    // GRA-01: coexisting relations survive a save and load, and within a
    // pair the visible relation is the last record, so a reader whose last
    // record wins (before GRA-01) still shows what this build shows.
    core::Graph g(3);
    ASSERT_TRUE(g.add_edge(0, 1, 0.4f, 2.5f, core::EdgeType::HNSW, 1.0f));
    ASSERT_TRUE(g.add_edge(0, 1, 2.0f, 1.0f / 3.0f, core::EdgeType::Manual, 1.0f));
    ASSERT_TRUE(g.add_edge(0, 1, 0.1f, 9.0f, core::EdgeType::Hallucinated, 1.0f));
    ASSERT_EQ(g.num_edges(), 2u);
    ASSERT_EQ(g.num_suppressed(), 4u);

    auto saved = core::EdgeStore::save_graph(*arena_, g);
    ASSERT_TRUE(saved.ok) << saved.error;
    EXPECT_EQ(saved.stored, 3u);  // three symmetric relations, one record each
    EXPECT_EQ(saved.arcs, 6u);

    auto store = core::EdgeStore::attach(*arena_);
    ASSERT_TRUE(store.has_value());
    const auto recs = store->records();
    ASSERT_EQ(recs.size(), 3u);
    for (std::size_t i = 0; i + 1 < recs.size(); ++i) {
        if (recs[i].src == recs[i + 1].src && recs[i].dst == recs[i + 1].dst) {
            EXPECT_LT(core::relation_precedence(core::EdgeStore::record_type(recs[i])),
                      core::relation_precedence(core::EdgeStore::record_type(recs[i + 1])));
        }
    }
    // Last record of (0, 1).
    EXPECT_EQ(core::EdgeStore::record_type(recs[2]), core::EdgeType::Manual);

    core::Graph reloaded(3);
    (void)store->load_into(reloaded);
    EXPECT_EQ(reloaded.num_edges(), 2u);
    EXPECT_EQ(reloaded.num_suppressed(), 4u);
    EXPECT_EQ(reloaded.neighbors(0).front().type, core::EdgeType::Manual);
    ASSERT_EQ(reloaded.suppressed(1, 0).size(), 2u);
    // The derived relation keeps its own metadata under the link.
    ASSERT_TRUE(reloaded.remove_relation(0, 1, core::EdgeType::Manual));
    EXPECT_EQ(reloaded.neighbors(0).front().type, core::EdgeType::HNSW);
    EXPECT_FLOAT_EQ(reloaded.neighbors(0).front().weight, 0.4f);
}

TEST_F(EdgeStoreTest, SymmetricRecordsGateTheVersion) {
    // Review 7fea3c6 finding 04 (spec STO-04): a reader older than the
    // symmetric records ignores the type bit and halves the graph, so a
    // store holding them stamps a version those readers refuse.
    EXPECT_EQ(sb().version, kArenaVersion);  // a fresh file
    core::Graph one_sided(3);
    ASSERT_TRUE(one_sided.add_directed_edge(0, 1, 0.5f, 1.0f, core::EdgeType::Manual, 1.0f));
    ASSERT_TRUE(core::EdgeStore::save_graph(*arena_, one_sided).ok);
    // Any save stamps the image version, which every older reader refuses.
    EXPECT_EQ(sb().version, kArenaVersionEdgeImage);

    core::Graph pair(3);
    ASSERT_TRUE(pair.add_edge(0, 1, 0.5f, 1.0f, core::EdgeType::HNSW, 1.0f));
    ASSERT_TRUE(core::EdgeStore::save_graph(*arena_, pair).ok);
    EXPECT_EQ(sb().version, kArenaVersionEdgeImage);
    EXPECT_EQ(core::validate_superblock(sb()), nullptr);

    // The version survives reopening and this build reads it.
    arena_->flush();
    arena_.reset();
    {
        core::ArenaOptions ro;
        ro.path = arena_file_.path();
        ro.size_mb = 8;
        ro.create_if_missing = false;
        ro.read_only = true;
        core::HyperArena reopened(ro);
        EXPECT_EQ(reopened.superblock().version, kArenaVersionEdgeImage);
        core::Graph g(3);
        EXPECT_EQ(core::EdgeStore::attach(reopened)->load_into(g).applied, 1u);
        EXPECT_TRUE(g.has_edge(1, 0));
    }
    make_arena(8);
    // The old reader's check (version == 1) refuses version 2; this build
    // refuses what it does not know.
    core::Superblock copy = sb();
    copy.version = kArenaVersionMax + 1;
    EXPECT_NE(core::validate_superblock(copy), nullptr);
    copy.version = 0;
    EXPECT_NE(core::validate_superblock(copy), nullptr);

    // Every save since the image offset and digest stamps version 3
    // (review 6ae6cee, finding 2.4), with or without symmetric records.
    ASSERT_TRUE(core::EdgeStore::save_graph(*arena_, pair).ok);
    ASSERT_TRUE(core::EdgeStore::save_graph(*arena_, one_sided).ok);
    EXPECT_EQ(sb().version, kArenaVersionEdgeImage);
}

TEST_F(EdgeStoreTest, SymmetricPairIsOneLogicalRecord) {
    // GRA-01: "store a single logical symmetric relation and two traversal
    // arcs". A pair whose arcs agree is one record; anything else stays a
    // directed record per arc.
    core::Graph g(5);
    ASSERT_TRUE(g.add_edge(0, 1, 0.5f, 2.0f, core::EdgeType::HNSW, 1.0f));
    ASSERT_TRUE(g.add_edge(1, 2, 0.25f, 4.0f, core::EdgeType::Physarum, 1.0f));
    for (auto& e : g.neighbors_mut(2)) {
        if (e.target == 1) e.conductivity = 3.0f;  // a flow solve diverged one arc
    }
    ASSERT_TRUE(g.add_directed_edge(3, 4, 0.75f, 1.0f, core::EdgeType::Manual, 1.0f));
    ASSERT_TRUE(g.add_edge(4, 4, 0.9f, 9.0f, core::EdgeType::Original, 0.1f));
    const auto expected = snapshot_edges(g);

    auto saved = core::EdgeStore::save_graph(*arena_, g);
    ASSERT_TRUE(saved.ok) << saved.error;
    EXPECT_EQ(saved.arcs, g.num_edges());
    EXPECT_EQ(saved.arcs, 6u);
    EXPECT_EQ(saved.stored, 5u);  // (0,1) once; (1,2) and (2,1); 3->4; 4->4

    auto store = core::EdgeStore::attach(*arena_);
    ASSERT_TRUE(store.has_value());
    EXPECT_TRUE(store->verify(5).ok);
    std::size_t symmetric = 0;
    for (const auto& r : store->records()) {
        if (!core::EdgeStore::record_symmetric(r)) continue;
        ++symmetric;
        EXPECT_EQ(r.src, 0u);
        EXPECT_EQ(r.dst, 1u);
        EXPECT_EQ(core::EdgeStore::record_type(r), core::EdgeType::HNSW);
        // Builds that do not check the type would load this as one arc;
        // the arena version keeps them out (SymmetricRecordsGateTheVersion).
        EXPECT_GT(static_cast<uint8_t>(r.type), static_cast<uint8_t>(core::EdgeType::Manual));
    }
    EXPECT_EQ(symmetric, 1u);

    core::Graph reloaded(5);
    const auto loaded = store->load_into(reloaded);
    EXPECT_EQ(loaded.applied, 5u);
    EXPECT_TRUE(snapshots_equal(expected, snapshot_edges(reloaded)));
    EXPECT_TRUE(reloaded.has_edge(1, 0));
    EXPECT_FALSE(reloaded.has_edge(4, 3));
}

TEST_F(EdgeStoreTest, VerifyRejectsMalformedSymmetricRecords) {
    auto store = core::EdgeStore::attach(*arena_);
    ASSERT_TRUE(store.has_value());
    using R = core::EdgeStore::Record;
    const auto sym = static_cast<core::EdgeType>(
        static_cast<uint8_t>(core::EdgeType::HNSW) | core::EdgeStore::kSymmetricBit);
    ASSERT_TRUE(store->append(R{.src = 2, .dst = 1, .weight = 1.0f, .conductivity = 1.0f,
                                .length = 1.0f, .type = sym, ._pad = {}}));
    auto v = store->verify(4);
    EXPECT_FALSE(v.ok);
    EXPECT_EQ(v.reason, "symmetric record without src < dst");

    store->clear();
    R padded{.src = 0, .dst = 1, .weight = 1.0f, .conductivity = 1.0f, .length = 1.0f,
             .type = core::EdgeType::HNSW, ._pad = {}};
    padded._pad[1] = 7;
    ASSERT_TRUE(store->append(padded));
    v = store->verify(4);
    EXPECT_FALSE(v.ok);
    EXPECT_EQ(v.reason, "nonzero reserved bytes");
}

TEST_F(EdgeStoreTest, LoadSkipsOutOfRangeAndDedupsExactRecords) {
    core::Graph g(3);
    ASSERT_TRUE(g.add_edge(0, 1, 0.5f, 2.0f, core::EdgeType::Original, 0.25f));
    ASSERT_TRUE(g.add_directed_edge(2, 0, 0.25f, 4.0f,
                                 core::EdgeType::HNSW, 1.0f));

    auto saved = core::EdgeStore::save_graph(*arena_, g);
    ASSERT_TRUE(saved.ok) << saved.error;
    const auto unique_records = saved.stored; // 3 half-edges

    auto store = core::EdgeStore::attach(*arena_);
    ASSERT_TRUE(store.has_value());
    // Raw appends (bypass the Graph on purpose): an exact duplicate and a
    // record referencing a node id out of range for the load target.
    core::EdgeStore::Record dup{};
    dup.src = 0;
    dup.dst = 1;
    dup.weight = 0.5f;
    dup.conductivity = 0.25f;
    dup.length = 2.0f;
    dup.type = core::EdgeType::Original;
    ASSERT_TRUE(store->append(dup));
    core::EdgeStore::Record oor{};
    oor.src = 9;
    oor.dst = 9;
    ASSERT_TRUE(store->append(oor));
    EXPECT_EQ(store->count(), unique_records + 2);

    core::Graph g2(3);
    auto loaded = store->load_into(g2);
    EXPECT_EQ(loaded.applied, unique_records);
    EXPECT_EQ(loaded.duplicates, 1u);
    EXPECT_EQ(loaded.skipped, 1u);
    EXPECT_EQ(g2.num_edges(), 3u);
}

TEST_F(EdgeStoreTest, SaveGraphOverflowKeepsPreviousStoreIntact) {
    hand_carve(24 * 4); // Room for exactly four records.
    auto store = core::EdgeStore::attach(*arena_);
    ASSERT_TRUE(store.has_value());

    core::EdgeStore::Record sentinel{};
    sentinel.src = 100;
    sentinel.dst = 200;
    sentinel.weight = 7.5f;
    sentinel.conductivity = 8.5f;
    sentinel.length = 9.5f;
    sentinel.type = core::EdgeType::Physarum;
    for (int i = 0; i < 4; ++i) {
        sentinel.dst = static_cast<uint32_t>(200 + i);
        ASSERT_TRUE(store->append(sentinel));
    }
    EXPECT_EQ(store->count(), 4u);

    // This graph has 10 half-edges — cannot fit the four-record store.
    core::Graph g(5);
    for (uint32_t i = 0; i < 5; ++i) {
        g.add_edge(i, (i + 1) % 5);
    }
    auto saved = core::EdgeStore::save_graph(*arena_, g);
    EXPECT_FALSE(saved.ok);
    EXPECT_NE(saved.error.find("overflow"), std::string::npos)
        << saved.error;

    // Previous store fully intact: counters and bytes untouched.
    EXPECT_EQ(store->count(), 4u);
    const auto recs = store->records();
    ASSERT_EQ(recs.size(), 4u);
    for (std::size_t i = 0; i < recs.size(); ++i) {
        EXPECT_EQ(recs[i].src, 100u);
        EXPECT_EQ(recs[i].dst, 200u + i);
        EXPECT_EQ(recs[i].weight, 7.5f);
        EXPECT_EQ(recs[i].conductivity, 8.5f);
        EXPECT_EQ(recs[i].length, 9.5f);
        EXPECT_EQ(recs[i].type, core::EdgeType::Physarum);
    }
}

TEST_F(EdgeStoreTest, SaveGraphMigratesLegacyArenaOnce) {
    zero_edge_fields();
    EXPECT_FALSE(core::EdgeStore::present(sb()));

    core::Graph g(3);
    ASSERT_TRUE(g.add_edge(0, 1, 0.5f, 2.0f, core::EdgeType::HNSW));
    ASSERT_TRUE(g.add_edge(1, 2, 0.25f, 4.0f, core::EdgeType::HNSW));

    auto saved = core::EdgeStore::save_graph(*arena_, g);
    ASSERT_TRUE(saved.ok) << saved.error;
    EXPECT_EQ(saved.stored, 2u); // Two undirected pairs → two symmetric records
    EXPECT_EQ(saved.arcs, 4u);

    // Migration set every superblock field, store placed at the tail.
    const auto graph_size = static_cast<std::size_t>(sb().graph_size);
    const auto capacity = static_cast<std::size_t>(sb().edge_store_capacity);
    EXPECT_TRUE(core::EdgeStore::present(sb()));
    EXPECT_EQ(sb().edge_record_size,
              static_cast<uint32_t>(core::EdgeStore::kRecordSize));
    EXPECT_EQ(capacity, core::EdgeStore::default_capacity(graph_size));
    EXPECT_EQ(sb().edge_store_offset,
              sb().graph_offset +
                  static_cast<uint64_t>(graph_size - capacity));
    EXPECT_EQ(sb().edge_count, 2u);
    EXPECT_EQ(sb().edge_store_used,
              static_cast<uint64_t>(2 * core::EdgeStore::kRecordSize));

    // Idempotent: a second save replaces in place, no re-carve, same fields.
    const uint64_t offset_before = sb().edge_store_offset;
    auto again = core::EdgeStore::save_graph(*arena_, g);
    ASSERT_TRUE(again.ok) << again.error;
    EXPECT_EQ(sb().edge_store_offset, offset_before);
    EXPECT_EQ(again.stored, 2u);
}

// ---------------------------------------------------------------------------
// HNSW ceiling (T2-01): growth must stay below the edge store
// ---------------------------------------------------------------------------

TEST_F(EdgeStoreTest, HnswInsertsFailCleanlyAtPersistedCeiling) {
    // Leave exactly one page for the HNSW index; the store eats the rest.
    hand_carve(static_cast<std::size_t>(sb().graph_size) - kPage);
    const std::byte sentinel{0xAB};
    fill_store(sentinel);

    core::HNSWIndex idx(*arena_, hnsw_cfg(), hnsw_get_vec());
    idx.seed(7);
    EXPECT_LE(idx.max_nodes(), 100u); // 64 entries fit in the leftover page

    uint32_t inserted = 0;
    bool hit_ceiling = false;
    for (uint32_t i = 0; i < 200; ++i) {
        auto r = idx.insert(static_cast<EntityId>(i));
        if (r) {
            ++inserted;
        } else {
            hit_ceiling = true;
        }
    }
    EXPECT_TRUE(hit_ceiling); // Fails cleanly — no throw, no clobber
    EXPECT_GT(inserted, 0u);
    EXPECT_LE(idx.node_count(), idx.max_nodes());

    // The store reservation was never touched, byte for byte.
    EXPECT_TRUE(store_bytes_are(sentinel));
    EXPECT_EQ(sb().edge_store_used, 0u);
    EXPECT_EQ(sb().edge_count, 0u);
}

TEST_F(EdgeStoreTest, HnswDynamicCeilingBelowMidSessionCarve) {
    // Legacy arena → HNSW sizes itself against the FULL region (max_nodes
    // is huge) → then the store is carved mid-session: the dynamic
    // per-insert ceiling must take over, not the stale persisted max_nodes.
    make_arena(16);
    zero_edge_fields();
    core::HNSWIndex idx(*arena_, hnsw_cfg(), hnsw_get_vec());
    idx.seed(42);
    EXPECT_GT(idx.max_nodes(), 10'000u);

    hand_carve(static_cast<std::size_t>(sb().graph_size) - kPage);
    const std::byte sentinel{0xCD};
    fill_store(sentinel);

    uint32_t inserted = 0;
    bool hit_ceiling = false;
    for (uint32_t i = 0; i < 200; ++i) {
        auto r = idx.insert(static_cast<EntityId>(i));
        if (r) {
            ++inserted;
        } else {
            hit_ceiling = true;
        }
    }
    // The dynamic ceiling (a page of room) fired far below the stale
    // persisted max_nodes, and every failure was a clean nullopt.
    EXPECT_TRUE(hit_ceiling);
    EXPECT_GT(inserted, 0u);
    EXPECT_LT(idx.node_count(), 10'000u);
    EXPECT_TRUE(store_bytes_are(sentinel));
    EXPECT_EQ(sb().edge_store_used, 0u);
    EXPECT_EQ(sb().edge_count, 0u);
}

// ---------------------------------------------------------------------------
// End-to-end: ingest → save → reopen (the CLI chokepoints)
// ---------------------------------------------------------------------------

TEST_F(EdgeStoreTest, IngestSaveReloadUsesStoreNotHnswRebuild) {
    zero_edge_fields(); // Hand-built legacy arena fixture.

    // The exact cmd_ingest flow: ingest with the stub pipeline, probe the
    // built graph, then EdgeStore::save_graph before the flush.
    std::map<std::pair<uint32_t, uint32_t>, core::HalfEdge> expected;
    ingest_document([&expected](core::Graph& g) {
        // A non-HNSW probe edge: no HNSW k-NN rebuild can ever produce a
        // Hallucinated edge with these fields, so finding it after the
        // reopen proves the store — not a rebuild — produced the graph.
        ASSERT_TRUE(g.add_edge(0, 1, 0.125f, 8.0f,
                              core::EdgeType::Hallucinated, 0.0625f));
        expected = snapshot_edges(g);
    });
    ASSERT_FALSE(expected.empty());

    ASSERT_TRUE(core::EdgeStore::present(sb()));
    const uint64_t stored = sb().edge_count;
    const uint64_t offset_before = sb().edge_store_offset;
    const uint64_t capacity_before = sb().edge_store_capacity;
    // One record per symmetric pair (GRA-01): a kNN graph's mutual
    // neighbors fold, one-sided arcs do not.
    EXPECT_LT(stored, static_cast<uint64_t>(expected.size()));
    EXPECT_GE(2 * stored, static_cast<uint64_t>(expected.size()));
    arena_->flush();
    arena_.reset();

    // Reopen read-only through ArenaSession (the tui/cql/render path):
    // a PROT_READ mapping faults on ANY write, so a successful open that
    // yields the stored edges is itself proof that loading wrote nothing.
    ArenaSession::Options ropts;
    ropts.read_only = true;
    auto session = ArenaSession::open(arena_file_.string(), ropts);
    ASSERT_TRUE(session.has_value());
    EXPECT_EQ(session->graph().num_edges(), expected.size());
    EXPECT_TRUE(snapshots_equal(expected, snapshot_edges(session->graph())));

    // The probe edge round-tripped exactly.
    bool probe_found = false;
    for (const auto& e : session->graph().neighbors(0)) {
        if (e.target == 1) {
            probe_found = true;
            EXPECT_EQ(e.type, core::EdgeType::Hallucinated);
            EXPECT_FLOAT_EQ(e.weight, 0.125f);
            EXPECT_FLOAT_EQ(e.conductivity, 0.0625f);
            EXPECT_FLOAT_EQ(e.length, 8.0f);
        }
    }
    EXPECT_TRUE(probe_found);
    session.reset();

    // Read-only open left the store fields untouched.
    {
        core::ArenaOptions opts;
        opts.path = arena_file_.path();
        opts.size_mb = 8;
        opts.create_if_missing = false;
        opts.read_only = true;
        core::HyperArena ro(opts);
        EXPECT_EQ(ro.superblock().edge_count, stored);
        EXPECT_EQ(ro.superblock().edge_store_offset, offset_before);
        EXPECT_EQ(ro.superblock().edge_store_capacity, capacity_before);
    }

    // Second (writable) open: loads from the store, never re-migrates —
    // the reservation fields are stable and the counts unchanged.
    auto writable = ArenaSession::open(arena_file_.string());
    ASSERT_TRUE(writable.has_value());
    EXPECT_EQ(writable->graph().num_edges(), expected.size());
    EXPECT_TRUE(snapshots_equal(expected, snapshot_edges(writable->graph())));
    const auto& wsb = writable->arena().superblock();
    EXPECT_EQ(wsb.edge_store_offset, offset_before);
    EXPECT_EQ(wsb.edge_store_capacity, capacity_before);
    EXPECT_EQ(wsb.edge_count, stored);
}

TEST_F(EdgeStoreTest, WritableSessionMigratesAndPersistEdges) {
    zero_edge_fields(); // Legacy arena with content, migration NOT yet run.
    ingest_document(nullptr, false);
    arena_->flush();
    arena_.reset();

    // First writable open migrates inside open(): rebuild → carve → write.
    auto session = ArenaSession::open(arena_file_.string());
    ASSERT_TRUE(session.has_value());
    auto& s = session->arena().superblock();
    EXPECT_TRUE(core::EdgeStore::present(s));
    EXPECT_EQ(s.edge_record_size,
              static_cast<uint32_t>(core::EdgeStore::kRecordSize));
    // One record per symmetric pair (GRA-01).
    EXPECT_LT(s.edge_count, static_cast<uint64_t>(session->graph().num_edges()));
    EXPECT_GE(2 * s.edge_count, static_cast<uint64_t>(session->graph().num_edges()));
    EXPECT_GT(s.edge_count, 0u);

    // Mutate the graph, persist through the session hook, reload read-only.
    ASSERT_TRUE(session->graph().add_edge(0, 1, 0.375f, 2.5f,
                                         core::EdgeType::Physarum, 0.875f));
    ASSERT_TRUE(session->persist_edges());
    session->arena().flush();
    const auto expected = snapshot_edges(session->graph());
    session.reset();

    ArenaSession::Options ropts;
    ropts.read_only = true;
    auto reloaded = ArenaSession::open(arena_file_.string(), ropts);
    ASSERT_TRUE(reloaded.has_value());
    EXPECT_EQ(reloaded->graph().num_edges(), expected.size());
    EXPECT_TRUE(snapshots_equal(expected, snapshot_edges(reloaded->graph())));

    bool probe_found = false;
    for (const auto& e : reloaded->graph().neighbors(0)) {
        if (e.target == 1) {
            probe_found = true;
            EXPECT_EQ(e.type, core::EdgeType::Physarum);
            EXPECT_FLOAT_EQ(e.weight, 0.375f);
            EXPECT_FLOAT_EQ(e.conductivity, 0.875f);
            EXPECT_FLOAT_EQ(e.length, 2.5f);
        }
    }
    EXPECT_TRUE(probe_found);
}

TEST_F(EdgeStoreTest, ReadOnlyOpenOfLegacyArenaNeverMigrates) {
    zero_edge_fields();
    ingest_document(nullptr, false); // Writable ingest WITHOUT save_graph: still legacy.
    arena_->flush();
    arena_.reset();

    ArenaSession::Options ropts;
    ropts.read_only = true;
    auto session = ArenaSession::open(arena_file_.string(), ropts);
    ASSERT_TRUE(session.has_value());
    EXPECT_GT(session->graph().num_edges(), 0u); // Rebuild path ran
    session.reset();

    // The read-only open migrated nothing — fields still all-zero.
    core::ArenaOptions opts;
    opts.path = arena_file_.path();
    opts.size_mb = 8;
    opts.create_if_missing = false;
    opts.read_only = true;
    core::HyperArena ro(opts);
    EXPECT_FALSE(core::EdgeStore::present(ro.superblock()));
    EXPECT_EQ(ro.superblock().edge_store_offset, 0u);
    EXPECT_EQ(ro.superblock().edge_store_capacity, 0u);
    EXPECT_EQ(ro.superblock().edge_count, 0u);
    EXPECT_EQ(ro.superblock().edge_record_size, 0u);
}

// ---------------------------------------------------------------------------
// Projection selection (spec v1.1 S1-12): opening derives nothing it was
// not asked for; a stored view is used as stored
// ---------------------------------------------------------------------------

#ifndef _WIN32
// OPS-02 / T22: the doctor reports a pending derivation without running it
// and leaves the file byte-for-byte as it was.
TEST_F(EdgeStoreTest, DoctorReportsDeferredGraphWithoutDeriving) {
    zero_edge_fields();
    ingest_document(nullptr, false);
    arena_->flush();
    arena_.reset();

    const auto read_all = [this] {
        std::ifstream in(arena_file_.path(), std::ios::binary);
        return std::string(std::istreambuf_iterator<char>(in), {});
    };
    const auto before = read_all();
    auto [rc, out] = test::run_aprn("doctor \"" + arena_file_.string() + "\" --json");
    if (rc == -1) GTEST_SKIP() << "aprn binary not built";
    ASSERT_EQ(rc, 0) << out;
    EXPECT_NE(out.find("\"graph_source\":\"derived\""), std::string::npos) << out;
    EXPECT_NE(out.find("\"graph_built\":false"), std::string::npos) << out;
    EXPECT_EQ(read_all(), before);
}
#endif

TEST_F(EdgeStoreTest, ReadOnlyLegacyOpenDefersDerivationUntilAsked) {
    zero_edge_fields();
    ingest_document(nullptr, false);
    arena_->flush();
    arena_.reset();

    ArenaSession::Options ropts;
    ropts.read_only = true;
    auto session = ArenaSession::open(arena_file_.string(), ropts);
    ASSERT_TRUE(session.has_value());
    EXPECT_EQ(session->graph_source(), ArenaSession::GraphSource::Derived);
    EXPECT_TRUE(session->graph_deferred());
    EXPECT_NE(session->graph_source_detail().find("built on first use"), std::string::npos);
    const uint64_t revision_at_open = session->identity().graph_revision;

    // Index, vector and text reads never derive the graph.
    const EntityId first = session->live_entities().front();
    const float* vec = session->get_vector(first);
    ASSERT_NE(vec, nullptr);
    EXPECT_FALSE(session->hnsw().search(vec, 3).empty());
    EXPECT_FALSE(session->get_text(0).empty());
    query::Executor exec(session->executor_context());
    EXPECT_TRUE(exec.run("HELP").success);
    EXPECT_TRUE(session->graph_deferred());
    EXPECT_EQ(session->identity().graph_revision, revision_at_open);

    // The first statement that reads the graph derives it before
    // admission: its generation names the derived state.
    const auto stats = exec.run("STATS");
    ASSERT_TRUE(stats.success);
    EXPECT_FALSE(session->graph_deferred());
    EXPECT_EQ(stats.generation, session->identity().generation);
    EXPECT_GT(session->graph().num_edges(), 0u);

    // The same projection as asking for graph() directly.
    auto direct = ArenaSession::open(arena_file_.string(), ropts);
    ASSERT_TRUE(direct.has_value());
    EXPECT_TRUE(snapshots_equal(snapshot_edges(direct->graph()),
                                snapshot_edges(session->graph())));
}

TEST_F(EdgeStoreTest, PinAndIntrospectionDeriveFirst) {
    zero_edge_fields();
    ingest_document(nullptr, false);
    arena_->flush();
    arena_.reset();

    ArenaSession::Options ropts;
    ropts.read_only = true;
    auto pinned_first = ArenaSession::open(arena_file_.string(), ropts);
    ASSERT_TRUE(pinned_first.has_value());
    const auto pin = pinned_first->pin();
    ASSERT_NE(pin, nullptr);
    EXPECT_FALSE(pinned_first->graph_deferred());
    EXPECT_EQ(pin->identity().graph_revision, pinned_first->identity().graph_revision);

    auto introspected = ArenaSession::open(arena_file_.string(), ropts);
    ASSERT_TRUE(introspected.has_value());
    const auto json = introspected->introspect_json("test");
    EXPECT_FALSE(introspected->graph_deferred());
    EXPECT_EQ(json.find("\"edges\":0,"), std::string::npos) << json;
}

TEST_F(EdgeStoreTest, StoredViewIsUsedAsStoredWithoutReconstruction) {
    // A committed store holding one manual link and nothing else: any
    // k-NN reconstruction would add HNSW edges next to it.
    ingest_document(nullptr, false);
    core::Graph g(static_cast<uint32_t>(arena_->entities().count()));
    ASSERT_TRUE(g.add_edge(0, 1, 1.0f, 1.0f, core::EdgeType::Manual));
    ASSERT_TRUE(core::EdgeStore::save_graph(*arena_, g).ok);
    arena_->flush();
    arena_.reset();

    for (const bool read_only : {true, false}) {
        SCOPED_TRACE(read_only);
        ArenaSession::Options opts;
        opts.read_only = read_only;
        auto session = ArenaSession::open(arena_file_.string(), opts);
        ASSERT_TRUE(session.has_value());
        EXPECT_EQ(session->graph_source(), ArenaSession::GraphSource::Loaded);
        EXPECT_FALSE(session->graph_deferred());
        query::Executor exec(session->executor_context());
        ASSERT_TRUE(exec.run("STATS").success);
        EXPECT_EQ(session->graph().num_edges(), 2u);  // one pair, two half-edges
        session->graph().for_each_edge([](uint32_t, const core::HalfEdge& e) {
            EXPECT_EQ(e.type, core::EdgeType::Manual);
        });
    }
}

// ---------------------------------------------------------------------------
// Graph duplicate-edge guard (T2-11 precondition)
// ---------------------------------------------------------------------------

TEST(GraphDuplicateEdgeGuard, ExactTripleSkippedAndReported) {
    core::Graph g(5);

    // Fresh undirected edge: both directions change.
    EXPECT_TRUE(g.add_edge(0, 1, 0.5f, 2.0f, core::EdgeType::Original,
                          0.25f));
    EXPECT_EQ(g.num_edges(), 2u);

    // Exact (src, dst, type) duplicate: skipped, reported, nothing changes.
    EXPECT_FALSE(g.add_edge(0, 1, 0.9f, 9.0f, core::EdgeType::Original,
                           0.99f));
    EXPECT_EQ(g.num_edges(), 2u);
    const auto& he = g.neighbors(0).front();
    EXPECT_FLOAT_EQ(he.weight, 0.5f); // First metadata wins — no update
    EXPECT_FLOAT_EQ(he.conductivity, 0.25f);
    EXPECT_FLOAT_EQ(he.length, 2.0f);
    EXPECT_EQ(he.type, core::EdgeType::Original);

    // Same target, DIFFERENT type: the relations coexist (spec v1.1
    // GRA-01). Hallucinated ranks below Original, so it is suppressed.
    EXPECT_TRUE(g.add_edge(0, 1, 0.7f, 3.0f, core::EdgeType::Hallucinated,
                          0.7f));
    EXPECT_EQ(g.num_edges(), 2u); // Still one visible entry per direction
    EXPECT_EQ(g.num_suppressed(), 2u);
    EXPECT_EQ(g.neighbors(0).front().type, core::EdgeType::Original);
    // ...and the repeat guard covers the suppressed relation too.
    EXPECT_FALSE(g.add_edge(0, 1, 1.0f, 1.0f,
                           core::EdgeType::Hallucinated, 1.0f));
    EXPECT_FLOAT_EQ(g.suppressed(0, 1).front().weight, 0.7f);

    // Directed form behaves identically.
    EXPECT_TRUE(g.add_directed_edge(2, 3, 0.5f, 1.0f,
                                  core::EdgeType::HNSW));
    EXPECT_FALSE(g.add_directed_edge(2, 3, 0.5f, 1.0f,
                                     core::EdgeType::HNSW));
    EXPECT_EQ(g.num_edges(), 3u); // 2 (pair) + 1 (one-sided)

    // One-sided stays one-sided across the guard.
    EXPECT_TRUE(g.has_edge(2, 3));
    EXPECT_FALSE(g.has_edge(3, 2));

    // Self-loops count once and dedup like any edge.
    EXPECT_TRUE(g.add_edge(4, 4, 0.5f, 1.0f, core::EdgeType::Physarum));
    EXPECT_EQ(g.num_edges(), 4u);
    EXPECT_FALSE(g.add_edge(4, 4, 0.5f, 1.0f, core::EdgeType::Physarum));
    EXPECT_EQ(g.num_edges(), 4u);
}

// ---- Edge store images (review 6ae6cee, finding 2.4) ------------------------
//
// A save writes the new records beside the live image and then moves the
// superblock's image offset, counters and digest, so an interrupted save
// leaves the previous graph whole; without room for two images it saves in
// place under a write journal. The digest tells a mix of two saves from
// either one, which structural checks cannot.

namespace {

std::vector<core::EdgeStore::Record> records_of(const core::HyperArena& arena) {
    auto store = core::EdgeStore::attach(const_cast<core::HyperArena&>(arena));
    if (!store) return {};
    const auto r = store->records();
    return {r.begin(), r.end()};
}

bool same_records(const std::vector<core::EdgeStore::Record>& a,
                  const std::vector<core::EdgeStore::Record>& b) {
    return a.size() == b.size() &&
           std::memcmp(a.data(), b.data(), a.size() * sizeof(core::EdgeStore::Record)) == 0;
}

core::Graph ring(uint32_t n, uint32_t extra = 0) {
    core::Graph g(n);
    for (uint32_t i = 0; i < n; ++i) g.add_edge(i, (i + 1) % n, 0.5f, 1.0f, core::EdgeType::HNSW, 1.0f);
    for (uint32_t i = 0; i < extra; ++i) g.add_edge(i, (i + 2) % n, 0.25f, 1.0f, core::EdgeType::Manual, 1.0f);
    return g;
}

uint64_t g_crash_at = 0;
void crash_at_record(uint64_t written) {
    if (written == g_crash_at) ::_exit(42);
}

}  // namespace

TEST_F(EdgeStoreTest, ASaveWritesBesideTheLiveImageAndCommitsItLast) {
    ASSERT_TRUE(core::EdgeStore::save_graph(*arena_, ring(6)).ok);
    EXPECT_EQ(sb().edge_store_image, 0u);
    EXPECT_EQ(sb().version, kArenaVersionEdgeImage);
    const auto first = records_of(*arena_);
    ASSERT_EQ(first.size(), 6u);
    EXPECT_EQ(sb().edge_store_digest, core::EdgeStore::image_digest(first));
    auto* base = static_cast<const std::byte*>(arena_->mapped_data()) + sb().edge_store_offset;
    const std::vector<std::byte> live(base, base + first.size() * 24);

    // A larger graph does not fit before the live image: it goes after it,
    // and the live image's bytes are left as they were.
    ASSERT_TRUE(core::EdgeStore::save_graph(*arena_, ring(6, 3)).ok);
    EXPECT_EQ(sb().edge_store_image, 6u * 24u);
    EXPECT_EQ(std::memcmp(base, live.data(), live.size()), 0);
    const auto second = records_of(*arena_);
    EXPECT_EQ(second.size(), 9u);
    EXPECT_EQ(sb().edge_store_digest, core::EdgeStore::image_digest(second));
    EXPECT_TRUE(core::EdgeStore::attach(*arena_)->verify(6).ok);

    // One that fits before it goes to the start of the store.
    ASSERT_TRUE(core::EdgeStore::save_graph(*arena_, ring(6)).ok);
    EXPECT_EQ(sb().edge_store_image, 0u);
    EXPECT_TRUE(same_records(records_of(*arena_), first));
    core::Graph g(6);
    EXPECT_EQ(core::EdgeStore::attach(*arena_)->load_into(g).applied, 6u);
    EXPECT_EQ(g.num_edges(), 12u);
}

TEST_F(EdgeStoreTest, AnInterruptedSaveLeavesThePreviousImageWhole) {
    ASSERT_TRUE(core::EdgeStore::save_graph(*arena_, ring(6)).ok);
    const auto before = records_of(*arena_);
    arena_->flush();
    arena_.reset();
    for (const uint64_t at : {0u, 4u, 8u}) {
        SCOPED_TRACE("crash after record " + std::to_string(at));
        const pid_t pid = ::fork();
        if (pid == 0) {
            core::ArenaOptions o;
            o.path = arena_file_.path();
            o.size_mb = 8;
            o.create_if_missing = false;
            core::HyperArena a(o);
            g_crash_at = at;
            core::EdgeStore::crash_hook = &crash_at_record;
            (void)core::EdgeStore::save_graph(a, ring(6, 3));
            ::_exit(5);
        }
        int status = 0;
        ::waitpid(pid, &status, 0);
        ASSERT_TRUE(WIFEXITED(status));
        ASSERT_EQ(WEXITSTATUS(status), 42);
        // Beside the live image: no journal was needed, none is left.
        EXPECT_FALSE(core::write_journal_pending(arena_file_.path()));
        core::ArenaOptions ro;
        ro.path = arena_file_.path();
        ro.size_mb = 8;
        ro.create_if_missing = false;
        ro.read_only = true;
        core::HyperArena a(ro);
        EXPECT_TRUE(same_records(records_of(a), before));
        EXPECT_TRUE(core::EdgeStore::attach(a)->verify(6).ok);
    }
}

TEST_F(EdgeStoreTest, WithoutRoomForTwoImagesTheSaveRunsUnderAJournal) {
    hand_carve(24 * 12);  // room for twelve records: not six and nine
    ASSERT_TRUE(core::EdgeStore::save_graph(*arena_, ring(6)).ok);
    const auto before = records_of(*arena_);
    ASSERT_EQ(before.size(), 6u);
    arena_->flush();
    arena_.reset();
    const pid_t pid = ::fork();
    if (pid == 0) {
        core::ArenaOptions o;
        o.path = arena_file_.path();
        o.size_mb = 8;
        o.create_if_missing = false;
        core::HyperArena a(o);
        g_crash_at = 3;
        core::EdgeStore::crash_hook = &crash_at_record;
        (void)core::EdgeStore::save_graph(a, ring(6, 3));
        ::_exit(5);
    }
    int status = 0;
    ::waitpid(pid, &status, 0);
    ASSERT_TRUE(WIFEXITED(status));
    ASSERT_EQ(WEXITSTATUS(status), 42);
    // The in-place save left its journal; a reader refuses it, and the
    // next writable open rolls it back to the previous image.
    ASSERT_TRUE(core::write_journal_pending(arena_file_.path()));
    core::ArenaOptions o;
    o.path = arena_file_.path();
    o.size_mb = 8;
    o.create_if_missing = false;
    {
        core::ArenaOptions ro = o;
        ro.read_only = true;
        EXPECT_THROW(core::HyperArena{ro}, std::runtime_error);
    }
    arena_ = std::make_unique<core::HyperArena>(o);
    EXPECT_FALSE(core::write_journal_pending(arena_file_.path()));
    EXPECT_TRUE(same_records(records_of(*arena_), before));
    EXPECT_TRUE(core::EdgeStore::attach(*arena_)->verify(6).ok);
    // Uninterrupted, the same save commits in place and removes its journal.
    ASSERT_TRUE(core::EdgeStore::save_graph(*arena_, ring(6, 3)).ok);
    EXPECT_EQ(sb().edge_store_image, 0u);
    EXPECT_EQ(records_of(*arena_).size(), 9u);
    EXPECT_FALSE(core::write_journal_pending(arena_file_.path()));
    EXPECT_TRUE(core::EdgeStore::attach(*arena_)->verify(6).ok);
}

TEST_F(EdgeStoreTest, TheDigestRefusesRecordsThatStillValidate) {
    ASSERT_TRUE(core::EdgeStore::save_graph(*arena_, ring(6)).ok);
    auto store = core::EdgeStore::attach(*arena_);
    ASSERT_TRUE(store->verify(6).ok);
    // A finite weight from another save: every structural check passes.
    auto* rec = reinterpret_cast<core::EdgeStore::Record*>(
        static_cast<std::byte*>(arena_->mapped_data()) + sb().edge_store_offset + sb().edge_store_image);
    rec[2].weight = 0.75f;
    const auto check = store->verify(6);
    EXPECT_FALSE(check.ok);
    EXPECT_NE(check.reason.find("digest"), std::string::npos) << check.reason;
    EXPECT_EQ(check.bad_records, 0u);  // no one record is at fault
    // A file from before the digest (0) is checked structurally only.
    sb().edge_store_digest = 0;
    EXPECT_TRUE(store->verify(6).ok);
}

TEST_F(EdgeStoreTest, AnImageAwayFromTheStartNeedsItsVersion) {
    ASSERT_TRUE(core::EdgeStore::save_graph(*arena_, ring(6)).ok);
    ASSERT_TRUE(core::EdgeStore::save_graph(*arena_, ring(6, 3)).ok);
    ASSERT_NE(sb().edge_store_image, 0u);
    EXPECT_EQ(core::EdgeStore::classify(sb()), core::EdgeStore::State::Populated);
    // An older build's version with the image away from the start is not
    // a store this build can trust.
    sb().version = kArenaVersionSymmetricEdges;
    EXPECT_EQ(core::EdgeStore::classify(sb()), core::EdgeStore::State::Invalid);
    sb().version = kArenaVersionEdgeImage;
    // Misaligned, or past the capacity: inconsistent.
    sb().edge_store_image += 1;
    EXPECT_EQ(core::EdgeStore::classify(sb()), core::EdgeStore::State::Invalid);
    sb().edge_store_image = sb().edge_store_capacity;
    EXPECT_EQ(core::EdgeStore::classify(sb()), core::EdgeStore::State::Invalid);
}
