// tests/test_hnsw_index.cpp
// ============================================================================
// Apeiron — HNSW Index Tests
// ============================================================================

#include "apeiron/core/HNSWIndex.hpp"
#include "apeiron/core/HyperArena.hpp"
#include "apeiron/core/SimdVec.hpp"
#include "apeiron/core/Types.hpp"
#include "test_helpers.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <map>
#include <numeric>
#include <random>
#include <thread>
#include <vector>

using namespace apeiron;
using namespace apeiron::core;
using apeiron::test::TempFile;

// ---- Test helpers ---------------------------------------------------------

/// Small embedding dimension for fast tests.
static constexpr std::size_t kTestDim = 32;

/// Generate a random vector of the given dimension.
static std::vector<float> rand_vec(std::size_t dim, uint64_t seed) {
    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    std::vector<float> v(dim);
    for (auto& x : v) x = dist(rng);
    return v;
}

/// Compute brute-force k-nearest neighbors (ground truth).
struct BruteResult {
    EntityId eid;
    float    dist;
};

static std::vector<BruteResult> brute_force_knn(
    const float* query, std::size_t dim,
    const std::map<EntityId, std::vector<float>>& vectors,
    std::size_t k, simd::Metric metric = simd::Metric::L2)
{
    std::vector<BruteResult> results;
    results.reserve(vectors.size());
    for (const auto& [eid, vec] : vectors) {
        float d = simd::distance(query, vec.data(), dim, metric);
        results.push_back({eid, d});
    }
    std::sort(results.begin(), results.end(),
              [](const BruteResult& a, const BruteResult& b) { return a.dist < b.dist; });
    if (results.size() > k) {
        results.resize(k);
    }
    return results;
}

/// Test fixture that creates a temporary arena and vector storage.
class HNSWTest : public ::testing::Test {
protected:
    TempFile tmp_;
    std::unique_ptr<HyperArena> arena_;
    std::map<EntityId, std::vector<float>> vectors_;

    void SetUp() override {
        ArenaOptions opts{};
        opts.path = tmp_.path();
        opts.size_mb = 16; // Small arena for tests
        opts.entity_capacity = 10'000;
        opts.create_if_missing = true;
        arena_ = std::make_unique<HyperArena>(opts);
    }

    /// Store a vector for an entity (in our test map).
    void store_vector(EntityId eid, std::vector<float> vec) {
        vectors_[eid] = std::move(vec);
    }

    /// Get the vector accessor callback.
    std::function<const float*(EntityId)> get_vector_fn() {
        return [this](EntityId eid) -> const float* {
            auto it = vectors_.find(eid);
            if (it == vectors_.end()) return nullptr;
            return it->second.data();
        };
    }

    /// Create HNSW config for tests.
    HNSWConfig test_config(
        uint16_t M = 8,
        uint16_t ef_c = 50,
        uint16_t ef_s = 20,
        simd::Metric metric = simd::Metric::L2) const
    {
        return HNSWConfig{
            .M = M,
            .ef_construction = ef_c,
            .ef_search = ef_s,
            .max_layers = 4,
            .dim = static_cast<uint32_t>(kTestDim),
            .metric = metric,
        };
    }

    /// Insert N random vectors and return the HNSW index.
    std::unique_ptr<HNSWIndex> build_index(
        std::size_t n,
        uint16_t M = 8,
        simd::Metric metric = simd::Metric::L2,
        uint64_t seed = 42)
    {
        auto config = test_config(M, 50, 20, metric);
        auto idx = std::make_unique<HNSWIndex>(*arena_, config, get_vector_fn());
        idx->seed(seed);

        for (std::size_t i = 0; i < n; ++i) {
            EntityId eid = i;
            EXPECT_EQ(arena_->entities().allocate(), std::optional<EntityId>(eid));  // the slot is this id
            auto vec = rand_vec(kTestDim, seed + i * 1000);
            store_vector(eid, vec);
            auto result = idx->insert(eid);
            EXPECT_TRUE(result.has_value()) << "Failed to insert entity " << i;
        }
        return idx;
    }
};

// ============================================================================
// Construction & Initialization
// ============================================================================

TEST_F(HNSWTest, EmptyIndex) {
    auto config = test_config();
    HNSWIndex idx(*arena_, config, get_vector_fn());
    EXPECT_EQ(idx.node_count(), 0u);
    EXPECT_GT(idx.max_nodes(), 0u);
    EXPECT_EQ(idx.entry_point(), kInvalidNode);
    EXPECT_EQ(idx.dim(), kTestDim);
}

TEST_F(HNSWTest, EmptySearchReturnsEmpty) {
    auto config = test_config();
    HNSWIndex idx(*arena_, config, get_vector_fn());
    auto query = rand_vec(kTestDim, 999);
    auto results = idx.search(query.data(), 10);
    EXPECT_TRUE(results.empty());
}

// ============================================================================
// Single insertion
// ============================================================================

TEST_F(HNSWTest, InsertSingle) {
    auto config = test_config();
    HNSWIndex idx(*arena_, config, get_vector_fn());
    idx.seed(42);

    auto eid = arena_->entities().allocate();
    ASSERT_TRUE(eid.has_value());
    auto vec = rand_vec(kTestDim, 100);
    store_vector(*eid, vec);

    auto node_id = idx.insert(*eid);
    ASSERT_TRUE(node_id.has_value());
    EXPECT_EQ(*node_id, 0u);
    EXPECT_EQ(idx.node_count(), 1u);
    EXPECT_EQ(idx.node_entity(0), *eid);
    EXPECT_NE(idx.entry_point(), kInvalidNode);
}

TEST_F(HNSWTest, SearchSingle_ReturnsSelf) {
    auto config = test_config();
    HNSWIndex idx(*arena_, config, get_vector_fn());
    idx.seed(42);

    EntityId eid = 0;
    [[maybe_unused]] auto _ = arena_->entities().allocate();
    auto vec = rand_vec(kTestDim, 100);
    store_vector(eid, vec);
    EXPECT_TRUE(idx.insert(eid).has_value());

    // Search for the exact vector — should return itself
    auto results = idx.search(vec.data(), 1);
    ASSERT_EQ(results.size(), 1u);
    EXPECT_EQ(results[0].entity_id, eid);
    EXPECT_NEAR(results[0].distance, 0.0f, 1e-5f);
}

// ============================================================================
// Small dataset tests
// ============================================================================

TEST_F(HNSWTest, InsertMultiple) {
    auto idx = build_index(100);
    EXPECT_EQ(idx->node_count(), 100u);
}

TEST_F(HNSWTest, SearchReturnsCorrectK) {
    auto idx = build_index(50);
    auto query = rand_vec(kTestDim, 999);
    auto results = idx->search(query.data(), 5);
    EXPECT_EQ(results.size(), 5u);

    // Results should be sorted by distance
    for (std::size_t i = 1; i < results.size(); ++i) {
        EXPECT_LE(results[i - 1].distance, results[i].distance);
    }
}

TEST_F(HNSWTest, SearchKLargerThanN) {
    auto idx = build_index(10);
    auto query = rand_vec(kTestDim, 888);
    auto results = idx->search(query.data(), 100);
    // Should return at most N results
    EXPECT_LE(results.size(), 10u);
    EXPECT_GT(results.size(), 0u);
}

TEST_F(HNSWTest, SearchNonNegativeDistances) {
    auto idx = build_index(100);
    auto query = rand_vec(kTestDim, 777);
    auto results = idx->search(query.data(), 10);
    for (const auto& r : results) {
        EXPECT_GE(r.distance, 0.0f);
    }
}

TEST_F(HNSWTest, InsertedEntitiesAreSearchable) {
    constexpr std::size_t N = 50;
    auto idx = build_index(N);

    // Each inserted vector should be findable (search for itself, k=1)
    for (std::size_t i = 0; i < N; ++i) {
        EntityId eid = i;
        auto results = idx->search(vectors_[eid].data(), 1);
        ASSERT_GE(results.size(), 1u) << "Entity " << i << " not found";
        EXPECT_EQ(results[0].entity_id, eid)
            << "Entity " << i << " not found as top result";
        EXPECT_NEAR(results[0].distance, 0.0f, 1e-4f);
    }
}

// ============================================================================
// Recall measurement
// ============================================================================

TEST_F(HNSWTest, Recall_L2_SmallDataset) {
    constexpr std::size_t N = 200;
    constexpr std::size_t K = 10;
    auto idx = build_index(N, 8, simd::Metric::L2, 42);

    // Run multiple queries and measure recall
    std::size_t total_correct = 0;
    std::size_t total_queries = 20;

    for (std::size_t q = 0; q < total_queries; ++q) {
        auto query = rand_vec(kTestDim, 10000 + q);

        // Brute-force ground truth
        auto gt = brute_force_knn(query.data(), kTestDim, vectors_, K, simd::Metric::L2);

        // HNSW search with generous ef
        auto results = idx->search(query.data(), K, 100);

        // Count how many of the true top-K are in the HNSW results
        for (const auto& gt_item : gt) {
            for (const auto& res : results) {
                if (res.entity_id == gt_item.eid) {
                    ++total_correct;
                    break;
                }
            }
        }
    }

    float recall = static_cast<float>(total_correct) /
                   static_cast<float>(total_queries * K);
    // With ef=100 on 200 points, recall should be very high
    EXPECT_GE(recall, 0.80f) << "Recall@" << K << " = " << recall
                              << " (expected >= 0.80)";
}

TEST_F(HNSWTest, Recall_Cosine) {
    constexpr std::size_t N = 200;
    constexpr std::size_t K = 10;
    auto idx = build_index(N, 8, simd::Metric::Cosine, 77);

    std::size_t total_correct = 0;
    std::size_t total_queries = 20;

    for (std::size_t q = 0; q < total_queries; ++q) {
        auto query = rand_vec(kTestDim, 20000 + q);
        auto gt = brute_force_knn(query.data(), kTestDim, vectors_, K, simd::Metric::Cosine);
        auto results = idx->search(query.data(), K, 100);

        for (const auto& gt_item : gt) {
            for (const auto& res : results) {
                if (res.entity_id == gt_item.eid) {
                    ++total_correct;
                    break;
                }
            }
        }
    }

    float recall = static_cast<float>(total_correct) /
                   static_cast<float>(total_queries * K);
    EXPECT_GE(recall, 0.80f) << "Cosine Recall@" << K << " = " << recall;
}

// ============================================================================
// Higher ef_search improves recall
// ============================================================================

TEST_F(HNSWTest, HigherEfImprovesRecall) {
    constexpr std::size_t N = 300;
    constexpr std::size_t K = 10;
    auto idx = build_index(N, 8, simd::Metric::L2, 55);

    auto query = rand_vec(kTestDim, 50000);
    auto gt = brute_force_knn(query.data(), kTestDim, vectors_, K, simd::Metric::L2);

    auto count_correct = [&](std::size_t ef) {
        auto results = idx->search(query.data(), K, ef);
        std::size_t correct = 0;
        for (const auto& g : gt) {
            for (const auto& r : results) {
                if (r.entity_id == g.eid) { ++correct; break; }
            }
        }
        return correct;
    };

    std::size_t low_ef = count_correct(10);
    std::size_t high_ef = count_correct(200);

    // Higher ef should give >= recall (or at least not worse)
    EXPECT_GE(high_ef, low_ef);
}

// ============================================================================
// Persistence across reopen
// ============================================================================

TEST_F(HNSWTest, PersistenceAcrossReopen) {
    constexpr std::size_t N = 50;

    // Phase 1: Insert vectors
    {
        auto config = test_config();
        HNSWIndex idx(*arena_, config, get_vector_fn());
        idx.seed(42);

        for (std::size_t i = 0; i < N; ++i) {
            EntityId eid = i;
            EXPECT_EQ(arena_->entities().allocate(), std::optional<EntityId>(eid));
            auto vec = rand_vec(kTestDim, 42 + i * 1000);
            store_vector(eid, vec);
            auto result = idx.insert(eid);
            ASSERT_TRUE(result.has_value());
        }
        arena_->flush(false);
    }

    // Phase 2: Reopen arena and verify index
    {
        ArenaOptions opts{};
        opts.path = tmp_.path();
        opts.size_mb = 16;
        opts.entity_capacity = 10'000;
        opts.create_if_missing = false;
        auto arena2 = std::make_unique<HyperArena>(opts);

        auto config = test_config();
        HNSWIndex idx2(*arena2, config, get_vector_fn());

        EXPECT_EQ(idx2.node_count(), N);
        EXPECT_NE(idx2.entry_point(), kInvalidNode);

        // Search should still work
        auto query = vectors_[0]; // search for first inserted vector
        auto results = idx2.search(query.data(), 1);
        ASSERT_GE(results.size(), 1u);
        EXPECT_EQ(results[0].entity_id, EntityId{0});
        EXPECT_NEAR(results[0].distance, 0.0f, 1e-4f);
    }
}

// ============================================================================
// Node accessors
// ============================================================================

TEST_F(HNSWTest, NodeEntityMapping) {
    auto idx = build_index(20);
    for (uint32_t i = 0; i < 20; ++i) {
        EXPECT_EQ(idx->node_entity(i), EntityId{i});
    }
}

TEST_F(HNSWTest, NodeLevelDistribution) {
    // With M=8, mL ≈ 0.48. Most nodes should be at level 0,
    // with exponentially fewer at higher levels.
    constexpr std::size_t N = 500;
    auto idx = build_index(N, 8);

    std::vector<std::size_t> level_counts(5, 0);
    for (uint32_t i = 0; i < N; ++i) {
        uint8_t lvl = idx->node_level(i);
        if (lvl < level_counts.size()) {
            level_counts[lvl]++;
        }
    }

    // Level 0 should have the most nodes
    EXPECT_GT(level_counts[0], N / 2)
        << "Expected majority of nodes at level 0";

    // Roughly geometric decay (not strict, random)
    if (level_counts[1] > 0) {
        EXPECT_LT(level_counts[1], level_counts[0]);
    }
}

// ============================================================================
// Edge cases
// ============================================================================

TEST_F(HNSWTest, DuplicateVectors) {
    auto config = test_config();
    HNSWIndex idx(*arena_, config, get_vector_fn());
    idx.seed(42);

    // Insert the same vector twice with different entity IDs
    auto vec = rand_vec(kTestDim, 111);
    for (EntityId eid : {EntityId{0}, EntityId{1}}) {
        EXPECT_EQ(arena_->entities().allocate(), std::optional<EntityId>(eid));
        store_vector(eid, vec);
        auto result = idx.insert(eid);
        ASSERT_TRUE(result.has_value());
    }

    // Search should find both
    auto results = idx.search(vec.data(), 2);
    EXPECT_EQ(results.size(), 2u);
    EXPECT_NEAR(results[0].distance, 0.0f, 1e-5f);
    EXPECT_NEAR(results[1].distance, 0.0f, 1e-5f);
}

TEST_F(HNSWTest, TwoVectors_NearestIsCorrect) {
    auto config = test_config();
    HNSWIndex idx(*arena_, config, get_vector_fn());
    idx.seed(42);

    // Two well-separated vectors
    std::vector<float> v0(kTestDim, 0.0f);
    v0[0] = 1.0f;
    std::vector<float> v1(kTestDim, 0.0f);
    v1[0] = -1.0f;

    for (EntityId eid : {EntityId{0}, EntityId{1}}) {
        EXPECT_EQ(arena_->entities().allocate(), std::optional<EntityId>(eid));
    }
    store_vector(0, v0);
    store_vector(1, v1);
    EXPECT_TRUE(idx.insert(0).has_value());
    EXPECT_TRUE(idx.insert(1).has_value());

    // Query close to v0
    std::vector<float> q(kTestDim, 0.0f);
    q[0] = 0.9f;
    auto results = idx.search(q.data(), 1);
    ASSERT_EQ(results.size(), 1u);
    EXPECT_EQ(results[0].entity_id, EntityId{0});
}

TEST_F(HNSWTest, SetEfSearch) {
    auto idx = build_index(50);
    idx->set_ef_search(200);
    auto query = rand_vec(kTestDim, 555);
    auto results = idx->search(query.data(), 5);
    EXPECT_EQ(results.size(), 5u);
}

// ============================================================================
// Deterministic behavior with seed
// ============================================================================

TEST_F(HNSWTest, DeterministicWithSeed) {
    auto run_search = [](uint64_t seed) {
        // Use a fresh temp file for each run
        TempFile tmp;
        ArenaOptions opts{};
        opts.path = tmp.path();
        opts.size_mb = 16;
        opts.entity_capacity = 10'000;
        opts.create_if_missing = true;
        auto arena = std::make_unique<HyperArena>(opts);

        std::map<EntityId, std::vector<float>> vecs;
        auto get_vec = [&vecs](EntityId eid) -> const float* {
            auto it = vecs.find(eid);
            return it != vecs.end() ? it->second.data() : nullptr;
        };

        HNSWConfig config{};
        config.M = 8;
        config.ef_construction = 50;
        config.ef_search = 20;
        config.max_layers = 4;
        config.dim = static_cast<uint32_t>(kTestDim);
        config.metric = simd::Metric::L2;

        HNSWIndex idx(*arena, config, get_vec);
        idx.seed(seed);

        // Insert same vectors
        for (std::size_t i = 0; i < 30; ++i) {
            EntityId eid = i;
            EXPECT_EQ(arena->entities().allocate(), std::optional<EntityId>(eid));
            auto vec = rand_vec(kTestDim, 42 + i * 1000);
            vecs[eid] = vec;
            EXPECT_TRUE(idx.insert(eid).has_value());
        }

        auto query = rand_vec(kTestDim, 99999);
        return idx.search(query.data(), 5);
    };

    auto results1 = run_search(12345);
    auto results2 = run_search(12345);

    ASSERT_EQ(results1.size(), results2.size());
    for (std::size_t i = 0; i < results1.size(); ++i) {
        EXPECT_EQ(results1[i].entity_id, results2[i].entity_id);
        EXPECT_FLOAT_EQ(results1[i].distance, results2[i].distance);
    }
}

// ============================================================================
// graph_used accounting
// ============================================================================

TEST_F(HNSWTest, GraphUsedStartsAtHeaderOnly) {
    auto config = test_config();
    HNSWIndex idx(*arena_, config, get_vector_fn());
    EXPECT_EQ(arena_->graph_used(), sizeof(HNSWHeader));
}

TEST_F(HNSWTest, GraphUsedGrowsWithInserts) {
    auto config = test_config(); // M=8 → M0=16, node entry = 16 + 64 = 80 B
    HNSWIndex idx(*arena_, config, get_vector_fn());
    idx.seed(7);

    const auto *hdr =
        reinterpret_cast<const HNSWHeader *>(arena_->graph_base());
    const std::size_t entry =
        sizeof(HNSWNodeMeta) +
        static_cast<std::size_t>(hdr->M0) * sizeof(uint32_t);

    auto expected = [&] {
        return std::size_t{sizeof(HNSWHeader)} +
               static_cast<std::size_t>(idx.node_count()) * entry +
               static_cast<std::size_t>(hdr->upper_pool_used);
    };

    EXPECT_EQ(arena_->graph_used(), sizeof(HNSWHeader));

    std::size_t prev = arena_->graph_used();
    for (std::size_t i = 0; i < 25; ++i) {
        EntityId eid = i;
        EXPECT_EQ(arena_->entities().allocate(), std::optional<EntityId>(eid));
        store_vector(eid, rand_vec(kTestDim, 500 + i));
        ASSERT_TRUE(idx.insert(eid).has_value());

        EXPECT_EQ(arena_->graph_used(), expected());
        EXPECT_GE(arena_->graph_used(), prev);
        prev = arena_->graph_used();
    }
    EXPECT_GT(arena_->graph_used(), sizeof(HNSWHeader));
}

TEST_F(HNSWTest, GraphUsedCorrectAfterReopen) {
    std::size_t used_after_build = 0;
    {
        auto idx = build_index(30);
        used_after_build = arena_->graph_used();
        EXPECT_GT(used_after_build, sizeof(HNSWHeader));
        arena_->flush(false);
    }

    ArenaOptions opts{};
    opts.path = tmp_.path();
    opts.size_mb = 16;
    opts.entity_capacity = 10'000;
    opts.create_if_missing = false;
    HyperArena arena2(opts);

    // A fresh index over the persisted region recomputes graph_used from
    // the header — no inserts needed.
    auto config = test_config();
    HNSWIndex idx2(arena2, config, get_vector_fn());
    EXPECT_EQ(arena2.graph_used(), used_after_build);
}

TEST_F(HNSWTest, ReadOnlyAttachAndSearch) {
    // Build the index read-write, then reopen the arena read-only (PROT_READ
    // mapping): attaching must not write the superblock — the graph_used
    // sync is skipped when the persisted value is already current — and
    // searches must return the same results as the read-write attach.
    auto idx = build_index(30);
    arena_->flush(false);
    const std::size_t used_after_build = arena_->graph_used();

    ArenaOptions ro_opts{};
    ro_opts.path = tmp_.path();
    ro_opts.size_mb = 16;
    ro_opts.entity_capacity = 10'000;
    ro_opts.create_if_missing = false;
    ro_opts.read_only = true;
    HyperArena arena_ro(ro_opts);

    auto config = test_config();
    HNSWIndex idx_ro(arena_ro, config, get_vector_fn());
    EXPECT_EQ(idx_ro.node_count(), 30u);
    EXPECT_EQ(arena_ro.graph_used(), used_after_build);

    auto query = rand_vec(kTestDim, 99999);
    auto results_ro = idx_ro.search(query.data(), 5);
    auto results_rw = idx->search(query.data(), 5);
    ASSERT_EQ(results_ro.size(), results_rw.size());
    ASSERT_FALSE(results_ro.empty());
    for (std::size_t i = 0; i < results_ro.size(); ++i) {
        EXPECT_EQ(results_ro[i].entity_id, results_rw[i].entity_id);
        EXPECT_FLOAT_EQ(results_ro[i].distance, results_rw[i].distance);
    }
}

// ============================================================================
// Index capacity
// ============================================================================

TEST_F(HNSWTest, IndexCapacityReported) {
    auto config = test_config();
    HNSWIndex idx(*arena_, config, get_vector_fn());
    EXPECT_GT(idx.max_nodes(), 0u);
    // With 16MB arena, 20% graph region = ~3.2MB
    // Node entry = 16 + 16*4 = 80 bytes, 80% for nodes → ~32K nodes
    EXPECT_GT(idx.max_nodes(), 1000u);
}

// ============================================================================
// Larger dataset recall test
// ============================================================================

TEST_F(HNSWTest, Recall_500Points) {
    constexpr std::size_t N = 500;
    constexpr std::size_t K = 10;
    auto idx = build_index(N, 12, simd::Metric::L2, 99);

    std::size_t total_correct = 0;
    constexpr std::size_t Q = 30;

    for (std::size_t q = 0; q < Q; ++q) {
        auto query = rand_vec(kTestDim, 60000 + q);
        auto gt = brute_force_knn(query.data(), kTestDim, vectors_, K, simd::Metric::L2);
        auto results = idx->search(query.data(), K, 100);

        for (const auto& g : gt) {
            for (const auto& r : results) {
                if (r.entity_id == g.eid) { ++total_correct; break; }
            }
        }
    }

    float recall = static_cast<float>(total_correct) /
                   static_cast<float>(Q * K);
    EXPECT_GE(recall, 0.75f) << "Recall@" << K << " on 500 points = " << recall;
}

// ============================================================================
// Metric consistency
// ============================================================================

TEST_F(HNSWTest, MetricPersistence) {
    auto config = test_config(8, 50, 20, simd::Metric::Cosine);
    HNSWIndex idx(*arena_, config, get_vector_fn());
    EXPECT_EQ(idx.metric(), simd::Metric::Cosine);
}

TEST_F(HNSWTest, DimPersistence) {
    auto config = test_config();
    config.dim = 64;
    HNSWIndex idx(*arena_, config, get_vector_fn());
    EXPECT_EQ(idx.dim(), 64u);
}

// ============================================================================
// Parallel search (T2-04)
// ============================================================================
//
// search() draws its scratch from a thread_local pool, so concurrent
// searches share no mutable state and each thread's results are identical
// to a sequential search of the same query.

TEST_F(HNSWTest, ParallelSearchMatchesSequential) {
    constexpr std::size_t N = 300;
    constexpr std::size_t Q = 40;
    constexpr std::size_t K = 10;
    auto idx = build_index(N, 8, simd::Metric::L2, 42);

    // Reference results, computed sequentially on the main thread.
    std::vector<std::vector<SearchResult>> reference(Q);
    for (std::size_t q = 0; q < Q; ++q) {
        auto query = rand_vec(kTestDim, 70000 + q);
        reference[q] = idx->search(query.data(), K);
        ASSERT_FALSE(reference[q].empty());
    }

    // Same queries across four threads (work-stealing): every result must
    // equal the sequential reference — entity ids and distances.
    std::atomic<std::size_t> next{0};
    auto worker = [&] {
        for (;;) {
            const std::size_t q = next.fetch_add(1);
            if (q >= Q) break;
            auto query = rand_vec(kTestDim, 70000 + q);
            auto results = idx->search(query.data(), K);
            ASSERT_EQ(results.size(), reference[q].size());
            for (std::size_t i = 0; i < results.size(); ++i) {
                EXPECT_EQ(results[i].entity_id, reference[q][i].entity_id)
                    << "Query " << q << " result " << i;
                EXPECT_FLOAT_EQ(results[i].distance, reference[q][i].distance)
                    << "Query " << q << " result " << i;
            }
        }
    };
    std::vector<std::thread> pool;
    for (int t = 1; t < 4; ++t) pool.emplace_back(worker);
    worker();
    for (auto& t : pool) t.join();
}

TEST_F(HNSWTest, ScratchReuseAcrossQueriesAndIndexes) {
    auto idx_a = build_index(200, 8, simd::Metric::L2, 11);

    std::vector<std::vector<float>> queries(8);
    for (std::size_t q = 0; q < 8; ++q) {
        queries[q] = rand_vec(kTestDim, 80000 + q);
    }
    std::vector<std::vector<SearchResult>> first(8);
    for (std::size_t q = 0; q < 8; ++q) {
        first[q] = idx_a->search(queries[q].data(), 7);
    }

    // A second arena (bigger → a larger max_nodes) with its own index.
    // Alternating searches between the two indexes on the SAME thread
    // exercise both scratch-refresh paths: resize-with-reset when the
    // pool outgrows, generation bump when it does not.
    TempFile tmp_b;
    ArenaOptions opts_b{};
    opts_b.path = tmp_b.path();
    opts_b.size_mb = 32;
    opts_b.entity_capacity = 10'000;
    opts_b.create_if_missing = true;
    auto arena_b = std::make_unique<HyperArena>(opts_b);
    std::map<EntityId, std::vector<float>> vecs_b;
    auto get_vec_b = [&vecs_b](EntityId eid) -> const float* {
        auto it = vecs_b.find(eid);
        return it != vecs_b.end() ? it->second.data() : nullptr;
    };
    auto config_b = test_config();
    HNSWIndex idx_b(*arena_b, config_b, get_vec_b);
    idx_b.seed(64);
    for (std::size_t i = 0; i < 100; ++i) {
        auto eid_opt = arena_b->entities().allocate();
        ASSERT_TRUE(eid_opt.has_value());
        const EntityId eid = *eid_opt;
        vecs_b[eid] = rand_vec(kTestDim, 90000 + i);
        ASSERT_TRUE(idx_b.insert(eid).has_value());
    }
    std::vector<std::vector<float>> queries_b(8);
    std::vector<std::vector<SearchResult>> first_b(8);
    for (std::size_t q = 0; q < 8; ++q) {
        queries_b[q] = rand_vec(kTestDim, 85000 + q);
        first_b[q] = idx_b.search(queries_b[q].data(), 7);
    }

    // Re-run everything interleaved on this thread: reused scratch must
    // not change any result.
    for (std::size_t round = 0; round < 3; ++round) {
        for (std::size_t q = 0; q < 8; ++q) {
            auto ra = idx_a->search(queries[q].data(), 7);
            ASSERT_EQ(ra.size(), first[q].size());
            for (std::size_t i = 0; i < ra.size(); ++i) {
                EXPECT_EQ(ra[i].entity_id, first[q][i].entity_id);
                EXPECT_FLOAT_EQ(ra[i].distance, first[q][i].distance);
            }
            auto rb = idx_b.search(queries_b[q].data(), 7);
            ASSERT_EQ(rb.size(), first_b[q].size());
            for (std::size_t i = 0; i < rb.size(); ++i) {
                EXPECT_EQ(rb[i].entity_id, first_b[q][i].entity_id);
                EXPECT_FLOAT_EQ(rb[i].distance, first_b[q][i].distance);
            }
        }
    }
}
