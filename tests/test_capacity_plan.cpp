// Spec Part 19, "Capacity planning".
#include "apeiron/Apeiron.hpp"
#include "apeiron/systems/CapacityPlan.hpp"
#include "test_helpers.hpp"

#include <gtest/gtest.h>

#include <confy/Value.hpp>

#include <random>
#include <string>
#include <vector>

using namespace apeiron;
using namespace apeiron::systems;
using apeiron::test::TempFile;

namespace {
const RegionFit& region(const std::vector<RegionFit>& f, const std::string& name) {
    for (const auto& r : f)
        if (r.region == name) return r;
    throw std::runtime_error("no region " + name);
}
}  // namespace

TEST(CapacityPlan, TheSpecTableForAMillionPassages) {
    PlanInput in;
    in.passages = 1'000'000;
    in.dim = 768;
    in.M = 16;
    in.text_bytes = 600'000'000;
    in.workers = 8;
    const auto p = plan_capacity(in);
    ASSERT_TRUE(p.error.empty());
    ASSERT_EQ(p.estimates.size(), 6u);
    EXPECT_EQ(p.estimates[0].bytes, 3'072'000'000u);  // 4Nd
    EXPECT_EQ(p.estimates[1].bytes, 144'000'000u);    // N(16+8M)
    EXPECT_EQ(p.estimates[2].bytes, 104'000'000u);    // 104N
    EXPECT_EQ(p.estimates[3].bytes, 328'000'008u);    // 8(N+1)+16A, A=20N
    EXPECT_EQ(p.estimates[4].bytes, 32'000'000u);     // 4NW
    EXPECT_EQ(p.estimates[5].bytes, 600'000'000u);    // T
}

TEST(CapacityPlan, FiftyThousandPassagesDoNotFitTheDefaultArenaAndTheBlobHeapSaysWhy) {
    // The spec's example: vectors, text and offset rows alone are 97.6 MB.
    PlanInput in;
    in.passages = 50'000;
    in.dim = 384;
    in.text_bytes = 50'000ull * 400;
    in.size_mib = 256;
    // At the default of 20 arcs per passage the edge store (24 bytes an
    // arc in a quarter of the graph region) is shorter still.
    auto dense_graph = plan_capacity(in);
    EXPECT_EQ(dense_graph.limiting, "edge_store");
    EXPECT_FALSE(region(dense_graph.at_size, "edge_store").fits);
    in.arcs = 50'000ull * 6;  // a 3-NN graph, both directions
    const auto p = plan_capacity(in);
    EXPECT_EQ(region(p.at_size, "blob").need, 97'600'000u);
    EXPECT_FALSE(p.fits);
    EXPECT_EQ(p.limiting, "blob");
    EXPECT_FALSE(region(p.at_size, "blob").fits);
    ASSERT_TRUE(p.smallest_mib.has_value());
    EXPECT_GT(*p.smallest_mib, 256u);
    for (const auto& r : p.at_smallest) EXPECT_TRUE(r.fits) << r.region;
    // One MiB less does not fit.
    const auto below = region_fits(in, *p.smallest_mib - 1);
    EXPECT_FALSE(std::all_of(below.begin(), below.end(), [](const RegionFit& r) { return r.fits; }));
    // The entity capacity is rows, not room: more passages than rows fit
    // no size at all.
    in.entity_capacity = 1000;
    const auto q = plan_capacity(in);
    EXPECT_FALSE(q.smallest_mib.has_value());
    EXPECT_FALSE(region(q.at_size, "entities").fits);
}

TEST(CapacityPlan, TheRegionsAreTheArenasOwn) {
    TempFile f;
    core::ArenaOptions opts;
    opts.path = f.path();
    opts.size_mb = 16;
    opts.entity_capacity = 4096;
    core::HyperArena arena(opts);
    const auto& sb = arena.superblock();
    PlanInput in;
    in.passages = 10;
    in.dim = 8;
    in.entity_capacity = 4096;
    in.metadata_bytes = 1;
    const auto fits = region_fits(in, 16);
    EXPECT_EQ(region(fits, "dense").room, sb.dense_arrays_size);
    EXPECT_EQ(region(fits, "blob").room, sb.backup_sb_offset - sb.blob_heap_offset);
    EXPECT_EQ(region(fits, "blob").room, arena.blob_free()) << "the heap's own free space, empty";
    EXPECT_EQ(region(fits, "edge_store").room, core::EdgeStore::default_capacity(sb.graph_size));
}

TEST(CapacityPlan, AnIngestFitsAtThePlannedSmallestSize) {
    constexpr uint32_t kD = 32;
    constexpr uint64_t kN = 3000;
    std::mt19937 rng(5);
    std::uniform_real_distribution<float> u(-1.0f, 1.0f);
    std::vector<systems::StructuredDocument> batch;
    uint64_t text = 0;
    for (uint64_t i = 0; i < kN; ++i) {
        std::vector<float> v(kD);
        for (auto& x : v) x = u(rng);
        std::string t = "Passage " + std::to_string(i) + " " + std::string(560 + i % 80, 'x') + ".";
        text += t.size();
        batch.push_back({t, v, ""});
    }
    PlanInput in;
    in.passages = kN;
    in.dim = kD;
    in.text_bytes = text;
    in.arcs = 1;  // no graph is built
    in.entity_capacity = 4096;
    const auto p = plan_capacity(in);
    ASSERT_TRUE(p.smallest_mib.has_value());
    ASSERT_EQ(p.limiting_at_smallest, "blob") << "vectors and text dominate";
    const auto ingest = [&](uint64_t mib) {
        TempFile f;
        core::ArenaOptions opts;
        opts.path = f.path();
        opts.size_mb = static_cast<std::size_t>(mib);
        opts.entity_capacity = 4096;
        core::HyperArena arena(opts);
        systems::IngestConfig cfg;
        cfg.chunk.chunk_size = 4096;
        cfg.chunk.chunk_overlap = 0;
        cfg.chunk.min_chunk_len = 4;
        cfg.build_graph = false;
        cfg.hnsw.dim = kD;
        systems::IngestPipeline pipeline(arena, std::make_unique<systems::StubEmbeddingProvider>(kD), cfg);
        return pipeline.ingest_structured(batch).has_value();
    };
    EXPECT_TRUE(ingest(*p.smallest_mib)) << "planned " << *p.smallest_mib << " MiB";
    EXPECT_FALSE(ingest(*p.smallest_mib - 1)) << "a MiB less is short of blob room";
}

TEST(CapacityPlan, TheCliPlansAndRefusesBadInput) {
    const auto& [code, out] = test::run_aprn("plan --passages 50000 --dim 384 --bytes-per-passage 400 --arcs 300000 --size-mb 256 --json");
    if (code == -1) GTEST_SKIP() << "no aprn binary";
    EXPECT_EQ(code, 4) << "256 MiB does not fit: " << out;
    const auto v = confy::Value::parse(out);
    EXPECT_EQ(v["limiting"].get<std::string>(), "blob");
    EXPECT_GT(v["smallest_mib"].get<uint64_t>(), 256u);
    const auto& [ok, fine] = test::run_aprn("plan --passages 1000 --dim 64 --size-mb 256 --json");
    EXPECT_EQ(ok, 0) << fine;
    for (const auto* bad : {"plan --dim 64", "plan --passages 10 --dim x", "plan --passages 10 --dim 4 --text-bytes 1 "
                                                                             "--bytes-per-passage 2",
                            "plan --passages 10 --dim 4 --bogus 1", "plan --passages 10 --dim 4 --size-mb -3",
                            // 32-bit fields: 2^32 + 1 used to plan for a dim of 1.
                            "plan --passages 10 --dim 4294967297", "plan --passages 10 --dim 4 --M 4294967312",
                            "plan --passages 10 --dim 4 --workers ' 2'",
                            "plan --passages 10 --dim 4 --entity-capacity 18446744073709551615",
                            "plan --passages 10 --dim 4 --size-mb 67108865"}) {
        const auto& [rc, msg] = test::run_aprn(bad);
        EXPECT_EQ(rc, 1) << bad;
    }
    // Products of huge counts saturate instead of wrapping to small sizes:
    // 600 * (2^63 + 1) wrapped to 600 bytes of text and 20N to 20 arcs.
    const auto& [big, huge] = test::run_aprn("plan --passages 9223372036854775809 --dim 8 --json");
    EXPECT_EQ(big, 4) << huge;
    const auto h = confy::Value::parse(huge);
    EXPECT_EQ(h["input"]["text_bytes"].get<uint64_t>(), UINT64_MAX);
    EXPECT_EQ(h["input"]["arcs"].get<uint64_t>(), UINT64_MAX);
    const auto& [per, given] = test::run_aprn("plan --passages 9223372036854775809 --dim 8 --bytes-per-passage 2 --json");
    EXPECT_EQ(confy::Value::parse(given)["input"]["text_bytes"].get<uint64_t>(), UINT64_MAX) << per;
}

TEST(CapacityPlan, PlansKeepToTheArenasOwnCeilings) {
    // A capacity of 2^64 - 1 wrapped the layout's (capacity + 7) / 8, and
    // the search went past the largest arena HyperArena opens.
    PlanInput in;
    in.passages = 1000;
    in.dim = 8;
    for (const uint64_t cap : {core::kMaxEntityCapacity + 1, UINT64_MAX}) {
        in.entity_capacity = cap;
        EXPECT_NE(plan_capacity(in).error.find("entity capacity"), std::string::npos) << cap;
    }
    in.entity_capacity = 0;
    for (const uint64_t mib : {uint64_t{0}, uint64_t{core::kMaxArenaSizeMiB} + 1, UINT64_MAX}) {
        in.size_mib = mib;
        EXPECT_NE(plan_capacity(in).error.find("size must be"), std::string::npos) << mib;
    }
    in.size_mib = core::kMaxArenaSizeMiB;
    EXPECT_TRUE(plan_capacity(in).error.empty());
    in.size_mib.reset();
    in.M = 128;
    EXPECT_FALSE(plan_capacity(in).error.empty());
    in.M = 127;
    EXPECT_TRUE(plan_capacity(in).error.empty());
    in.M = 16;

    // More passages than rows: no size, and the reason says so.
    in.passages = kDefaultEntityCapacity + 1;
    auto p = plan_capacity(in);
    EXPECT_FALSE(p.smallest_mib);
    EXPECT_NE(p.no_fit.find("exceed the entity capacity of 1048576"), std::string::npos) << p.no_fit;
    // Rows enough, but text past the ceiling: the search stops there.
    in.entity_capacity = in.passages;
    in.text_bytes = uint64_t{core::kMaxArenaSizeMiB} * 1024 * 1024;
    p = plan_capacity(in);
    EXPECT_FALSE(p.smallest_mib);
    EXPECT_NE(p.no_fit.find("ceiling"), std::string::npos) << p.no_fit;
    // Well under it, a size is found, and it is within the ceiling.
    in.text_bytes = uint64_t{core::kMaxArenaSizeMiB / 4} * 1024 * 1024;  // other regions take their share
    p = plan_capacity(in);
    ASSERT_TRUE(p.smallest_mib) << p.no_fit;
    EXPECT_LE(*p.smallest_mib, core::kMaxArenaSizeMiB);
    EXPECT_TRUE(p.no_fit.empty());
}

TEST(CapacityPlan, MetadataReferencesAreSizedByEntityCapacityAndCanLimitTheDense) {
    // A component array holds a row for every entity the arena can hold,
    // whatever the passage count: with the default capacity, 16-byte
    // metadata references need 16 MiB of dense space.
    constexpr uint32_t kD = 4;
    std::vector<systems::StructuredDocument> batch;
    uint64_t text = 0, meta = 0;
    for (int i = 0; i < 10; ++i) {
        std::string t = "Passage number " + std::to_string(i) + " has a few words.";
        std::string m = R"({"n":)" + std::to_string(i) + "}";
        text += t.size();
        meta += m.size();
        batch.push_back({t, std::vector<float>(kD, 0.5f + static_cast<float>(i)), m});
    }
    PlanInput in;
    in.passages = 10;
    in.dim = kD;
    in.text_bytes = text;
    in.metadata_bytes = meta;
    in.arcs = 1;
    const auto p = plan_capacity(in);
    ASSERT_TRUE(p.smallest_mib.has_value());
    EXPECT_EQ(p.limiting_at_smallest, "dense");
    EXPECT_GE(region(p.at_smallest, "dense").need, 16u * 1024 * 1024);
    in.metadata_bytes = 0;
    EXPECT_LT(*plan_capacity(in).smallest_mib, *p.smallest_mib) << "no metadata, no references";
    const auto ingest = [&](uint64_t mib) {
        TempFile f;
        core::ArenaOptions opts;
        opts.path = f.path();
        opts.size_mb = static_cast<std::size_t>(mib);
        core::HyperArena arena(opts);
        systems::IngestConfig cfg;
        cfg.chunk.chunk_size = 4096;
        cfg.chunk.chunk_overlap = 0;
        cfg.chunk.min_chunk_len = 4;
        cfg.build_graph = false;
        cfg.hnsw.dim = kD;
        systems::IngestPipeline pipeline(arena, std::make_unique<systems::StubEmbeddingProvider>(kD), cfg);
        const auto r = pipeline.ingest_structured(batch);
        EXPECT_TRUE(r.has_value());
        return r ? std::pair{r->metadata_refs, r->metadata_dropped} : std::pair{0u, 0u};
    };
    EXPECT_EQ(ingest(*p.smallest_mib), (std::pair{10u, 0u}));
    EXPECT_EQ(ingest(*p.smallest_mib - 1), (std::pair{0u, 10u})) << "the reference array no longer fits, and ingest says so";
}
