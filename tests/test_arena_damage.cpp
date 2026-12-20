// tests/test_arena_damage.cpp
// ============================================================================
// Apeiron — a damaged arena file is refused or read safely (spec STO-02)
// ============================================================================
//
// The arena is a memory-mapped file whose regions point into each other:
// the HNSW header sizes the node table, node entries name neighbours and
// upper-layer blocks, registry entries place component arrays. Before
// this suite, a few damaged bytes in any of them could crash a read-only
// command (writing a fresh index over a read-only mapping, reading past a
// vector or a region) or, opened writable, silently replace a populated
// index with an empty one. Now:
//
//   - a header or registry the readers cannot trust is refused at open,
//     naming what is wrong, and a refused writable open changes no byte;
//   - damaged links inside an otherwise sound index are clamped or
//     dropped on read, so search degrades instead of leaving the node
//     table, and the structural check (link_problem) still reports them;
//   - a seeded sweep of byte damage in every region never ends a process
//     abnormally: each case runs in a child that opens the copy read-only
//     and queries it.
// ============================================================================

#include "apeiron/ArenaSession.hpp"
#include "apeiron/core/EdgeStore.hpp"
#include "apeiron/core/HNSWIndex.hpp"
#include "apeiron/core/HyperArena.hpp"
#include "apeiron/query/Executor.hpp"
#include "apeiron/systems/Ingest.hpp"

#include "test_helpers.hpp"

#include <gtest/gtest.h>

#ifndef _WIN32
#include <sys/wait.h>
#include <unistd.h>
#endif

#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <random>
#include <string>
#include <vector>

using namespace apeiron;
using apeiron::test::TempFile;

namespace {

constexpr uint32_t kDim = 4;

std::vector<systems::StructuredDocument> documents(uint32_t count) {
    std::vector<systems::StructuredDocument> out;
    for (uint32_t i = 0; i < count; ++i) {
        const float f = 0.1f + 0.03f * static_cast<float>(i);
        out.push_back({"Damage suite document " + std::to_string(i) +
                           " with enough words for a single chunk of text.",
                       {f, 0.4f - f, -0.8f + f, 0.2f * f}, ""});
    }
    return out;
}

/// The pristine image of a small arena: 60 rows, an HNSW index with upper
/// layers, a persisted edge store and one registered component.
const std::vector<char>& pristine() {
    static const std::vector<char> image = [] {
        TempFile file;
        {
            core::ArenaOptions opts{.path = file.path(), .size_mb = 8, .entity_capacity = 256};
            core::HyperArena arena(opts);
            systems::IngestConfig cfg;
            cfg.chunk.chunk_size = 256;
            cfg.chunk.min_chunk_len = 8;
            cfg.build_graph = true;
            cfg.graph_k = 4;
            cfg.hnsw.seed = 7;
            cfg.hnsw.M = 4; // small M: several nodes reach the upper layers
            systems::IngestPipeline pipeline(
                arena, std::make_unique<systems::StubEmbeddingProvider>(kDim), cfg);
            auto run = pipeline.ingest_structured(documents(60));
            EXPECT_TRUE(run.has_value()) << run.error();
            EXPECT_TRUE(core::EdgeStore::save_graph(arena, pipeline.graph()).ok);
            EXPECT_TRUE(arena.components().register_component("DamageProbe", 4, 4).has_value());
            arena.flush();
        }
        std::ifstream in(file.path(), std::ios::binary);
        return std::vector<char>(std::istreambuf_iterator<char>(in), {});
    }();
    return image;
}

void write_image(const TempFile& file, const std::vector<char>& image) {
    std::ofstream out(file.path(), std::ios::binary | std::ios::trunc);
    out.write(image.data(), static_cast<std::streamsize>(image.size()));
}

core::Superblock superblock_of(const std::vector<char>& image) {
    core::Superblock sb;
    std::memcpy(&sb, image.data(), sizeof sb);
    return sb;
}

template <typename T>
void poke(std::vector<char>& image, uint64_t offset, T value) {
    std::memcpy(image.data() + offset, &value, sizeof value);
}

template <typename T>
T peek(const std::vector<char>& image, uint64_t offset) {
    T value;
    std::memcpy(&value, image.data() + offset, sizeof value);
    return value;
}

core::HNSWHeader hnsw_header(const std::vector<char>& image) {
    return peek<core::HNSWHeader>(image, superblock_of(image).graph_offset);
}

uint64_t node_offset(const std::vector<char>& image, uint32_t node) {
    const auto h = hnsw_header(image);
    const uint64_t entry = sizeof(core::HNSWNodeMeta) + uint64_t{h.M0} * sizeof(uint32_t);
    return superblock_of(image).graph_offset + sizeof(core::HNSWHeader) + node * entry;
}

std::optional<ArenaSession> open_session(const TempFile& file, bool read_only, std::string& why) {
    ArenaSession::Options o;
    o.read_only = read_only;
    o.projection_cache = ArenaSession::Options::ProjectionCache::Off;
    return ArenaSession::open(file.string(), o, why);
}

/// Open `image` read-only and expect a refusal whose reason contains `expected`.
void expect_refused(const std::vector<char>& image, const std::string& expected) {
    TempFile file;
    write_image(file, image);
    std::string why;
    testing::internal::CaptureStderr();
    auto s = open_session(file, true, why);
    const std::string err = testing::internal::GetCapturedStderr();
    EXPECT_FALSE(s.has_value()) << "opened despite: " << expected;
    EXPECT_NE((why + err).find(expected), std::string::npos) << why << "\n" << err;
}

/// Everything a read-only command does with an open session.
void exercise(ArenaSession& s) {
    const float q[kDim] = {0.3f, 0.1f, -0.5f, 0.06f};
    (void)s.hnsw().search(q, 5);
    (void)s.hnsw().link_problem();
    (void)s.hnsw().reachable_from_entry();
    for (uint32_t i = 0; i < 8; ++i) (void)s.get_text(i);
    query::Executor ex(s.executor_context());
    for (const char* stmt : {"STATS", "NEAREST 3 k=5", "SUBGRAPH 3 depth=2", "SELECT * FROM nodes LIMIT 20",
                             "PATHFIND 0 TO 40 mode=shortest", "COMMUNITY"}) {
        (void)ex.run(stmt);
    }
}

} // namespace

TEST(ArenaDamage, ThePristineArenaOpensAndAnswers) {
    TempFile file;
    write_image(file, pristine());
    std::string why;
    auto s = open_session(file, true, why);
    ASSERT_TRUE(s.has_value()) << why;
    EXPECT_EQ(s->hnsw().node_count(), 60u);
    EXPECT_EQ(s->hnsw().link_problem(), "");
    EXPECT_GT(hnsw_header(pristine()).current_max_layer, 0) << "the suite needs upper layers";
    exercise(*s);
}

TEST(ArenaDamage, ADamagedHnswMagicIsRefusedAndAWritableOpenWipesNothing) {
    auto image = pristine();
    const uint64_t at = superblock_of(image).graph_offset;
    image[at + 3] = static_cast<char>(image[at + 3] ^ 0x40);
    expect_refused(image, "damaged HNSW index");

    // Before, a writable open laid a fresh index over the old one.
    TempFile file;
    write_image(file, image);
    std::string why;
    testing::internal::CaptureStderr();
    EXPECT_FALSE(open_session(file, false, why).has_value());
    (void)testing::internal::GetCapturedStderr();
    std::ifstream in(file.path(), std::ios::binary);
    const std::vector<char> after(std::istreambuf_iterator<char>(in), {});
    const auto sb = superblock_of(image);
    const auto graph = [&](const std::vector<char>& v) {
        return std::vector<char>(v.begin() + static_cast<std::ptrdiff_t>(sb.graph_offset),
                                 v.begin() + static_cast<std::ptrdiff_t>(sb.graph_offset + sb.graph_size));
    };
    EXPECT_TRUE(graph(after) == graph(image)) << "the refused open rewrote the graph region";
}

TEST(ArenaDamage, HnswHeaderFieldsThatSizeOrPointAreChecked) {
    const uint64_t g = superblock_of(pristine()).graph_offset;
    const auto h = hnsw_header(pristine());
    struct Case { const char* field; uint64_t offset; uint64_t value; int width; const char* expected; };
    const Case cases[] = {
        {"dim (high half)", offsetof(core::HNSWHeader, dim), 0xdd5a0000u | kDim, 4, "dimension"},
        {"node_count", offsetof(core::HNSWHeader, node_count), uint64_t{h.max_nodes} + 1, 4, "exceed max_nodes"},
        {"entry_point", offsetof(core::HNSWHeader, entry_point), 60, 4, "entry point"},
        {"max_nodes", offsetof(core::HNSWHeader, max_nodes), 0xfffffff0u, 4, "overrun"},
        {"M0", offsetof(core::HNSWHeader, M0), 0, 2, "M0"},
        {"M", offsetof(core::HNSWHeader, M), 0, 2, "M is 0"},
        {"current_max_layer", offsetof(core::HNSWHeader, current_max_layer), 200, 1, "above max_layers"},
        {"upper_pool_used", offsetof(core::HNSWHeader, upper_pool_used), 0xfffffff0u, 4, "upper-layer pool"},
        {"metric", offsetof(core::HNSWHeader, metric), 9, 1, "metric"},
    };
    for (const Case& c : cases) {
        SCOPED_TRACE(c.field);
        auto image = pristine();
        std::memcpy(image.data() + g + c.offset, &c.value, static_cast<std::size_t>(c.width));
        expect_refused(image, c.expected);
    }
}

TEST(ArenaDamage, DamagedLinksAreDroppedOnReadAndStillReported) {
    const auto h = hnsw_header(pristine());
    // A layer-0 link to a node that does not exist, and a count past the cap.
    {
        auto image = pristine();
        const uint64_t node = node_offset(image, 5);
        poke<uint32_t>(image, node + sizeof(core::HNSWNodeMeta), 4000000000u);
        TempFile file;
        write_image(file, image);
        std::string why;
        auto s = open_session(file, true, why);
        ASSERT_TRUE(s.has_value()) << why;
        EXPECT_NE(s->hnsw().link_problem().find("missing node"), std::string::npos)
            << s->hnsw().link_problem();
        for (uint32_t v : s->hnsw().neighbors_of(5, 0)) EXPECT_LT(v, 60u);
        exercise(*s);
    }
    {
        auto image = pristine();
        const uint64_t node = node_offset(image, 7);
        poke<uint8_t>(image, node + offsetof(core::HNSWNodeMeta, layer0_count), 255);
        TempFile file;
        write_image(file, image);
        std::string why;
        auto s = open_session(file, true, why);
        ASSERT_TRUE(s.has_value()) << why;
        EXPECT_NE(s->hnsw().link_problem().find("cap"), std::string::npos) << s->hnsw().link_problem();
        EXPECT_LE(s->hnsw().neighbors_of(7, 0).size(), std::size_t{h.M0});
        exercise(*s);
    }
    // An upper-layer block outside the pool.
    {
        auto image = pristine();
        uint32_t upper = 60;
        for (uint32_t i = 0; i < 60 && upper == 60; ++i) {
            if (peek<uint8_t>(image, node_offset(image, i) + offsetof(core::HNSWNodeMeta, level)) > 0) upper = i;
        }
        ASSERT_LT(upper, 60u);
        poke<uint32_t>(image, node_offset(image, upper) + offsetof(core::HNSWNodeMeta, upper_offset),
                       0xfffff000u);
        TempFile file;
        write_image(file, image);
        std::string why;
        auto s = open_session(file, true, why);
        ASSERT_TRUE(s.has_value()) << why;
        EXPECT_NE(s->hnsw().link_problem().find("outside the upper-layer pool"), std::string::npos)
            << s->hnsw().link_problem();
        EXPECT_TRUE(s->hnsw().neighbors_of(upper, 1).empty());
        exercise(*s);
    }
}

TEST(ArenaDamage, ADamagedRegistryEntryOrRegionIsRefused) {
    const auto sb = superblock_of(pristine());
    uint64_t entry0 = 0; // the first registered entry (DamageProbe)
    for (uint32_t i = 0; i < kMaxComponentTypes && entry0 == 0; ++i) {
        const uint64_t at = sb.registry_offset + uint64_t{i} * sizeof(core::ComponentMeta);
        if (peek<uint32_t>(pristine(), at + offsetof(core::ComponentMeta, flags)) & core::kComponentRegistered)
            entry0 = at;
    }
    ASSERT_NE(entry0, 0u);
    {
        auto image = pristine();
        poke<uint32_t>(image, entry0 + offsetof(core::ComponentMeta, element_size), 0);
        expect_refused(image, "size 0");
    }
    {
        auto image = pristine();
        std::memset(image.data() + entry0, 'x', 32); // name without a terminator
        expect_refused(image, "no terminator");
    }
    {
        auto image = pristine();
        poke<uint64_t>(image, entry0 + offsetof(core::ComponentMeta, array_offset), sb.dense_arrays_size);
        expect_refused(image, "outside the dense arrays region");
    }
    {
        auto image = pristine();
        poke<uint64_t>(image, entry0 + offsetof(core::ComponentMeta, array_size), 16);
        expect_refused(image, "elements for");
    }
    {
        // A region past the end of the file, in a superblock without a
        // checksum (as older files have).
        auto image = pristine();
        poke<uint64_t>(image, offsetof(core::Superblock, blob_heap_size), uint64_t{1} << 40);
        poke<uint64_t>(image, offsetof(core::Superblock, sb_checksum), 0);
        poke<uint64_t>(image, offsetof(core::Superblock, backup_sb_offset), 0);
        expect_refused(image, "lies outside the");
    }
}

#ifndef _WIN32
TEST(ArenaDamage, SeededByteDamageInEveryRegionNeverEndsTheProcessAbnormally) {
    const auto sb = superblock_of(pristine());
    const auto h = hnsw_header(pristine());
    const uint64_t node_table = sizeof(core::HNSWNodeMeta) + uint64_t{h.M0} * 4 * h.node_count;
    struct Region { const char* name; uint64_t from, to; };
    const Region regions[] = {
        {"hnsw header", sb.graph_offset, sb.graph_offset + 48},
        {"hnsw nodes", sb.graph_offset + 256, sb.graph_offset + 256 + node_table},
        {"upper pool", sb.graph_offset + 256 + uint64_t{h.max_nodes} * (sizeof(core::HNSWNodeMeta) + uint64_t{h.M0} * 4),
         sb.graph_offset + 256 + uint64_t{h.max_nodes} * (sizeof(core::HNSWNodeMeta) + uint64_t{h.M0} * 4) +
             h.upper_pool_used},
        {"registry", sb.registry_offset, sb.registry_offset + 128},
        {"edge store", sb.edge_store_offset, sb.edge_store_offset + sb.edge_store_used},
        {"blob heap", sb.blob_heap_offset, sb.blob_heap_offset + sb.blob_heap_used},
    };
    const char* env = std::getenv("APRN_FUZZ_ROUNDS");
    const int rounds = env ? std::atoi(env) : 240;
    std::mt19937_64 rng(env ? 0xa11ce : 20261219);
    std::vector<std::string> bad;
    for (int round = 0; round < rounds && bad.size() < 10; ++round) {
        const Region& r = regions[static_cast<std::size_t>(round) % std::size(regions)];
        if (r.to <= r.from) continue;
        auto image = pristine();
        const int bytes = 1 + static_cast<int>(rng() % 12);
        std::string what = r.name;
        for (int b = 0; b < bytes; ++b) {
            const uint64_t at = r.from + rng() % (r.to - r.from);
            image[at] = static_cast<char>(rng() & 0xff);
            if (b < 3) what += " " + std::to_string(at - r.from);
        }
        TempFile file;
        write_image(file, image);
        const pid_t child = fork();
        ASSERT_GE(child, 0);
        if (child == 0) {
            // Quiet the child; if /dev/null cannot be opened it stays noisy.
            if (std::freopen("/dev/null", "w", stderr) == nullptr) {}
            if (std::freopen("/dev/null", "w", stdout) == nullptr) {}
            std::string why;
            if (auto s = open_session(file, true, why)) exercise(*s);
            std::_Exit(0);
        }
        int status = 0;
        waitpid(child, &status, 0);
        if (!WIFEXITED(status) || WEXITSTATUS(status) != 0) {
            bad.push_back(what + (WIFSIGNALED(status) ? ": signal " + std::to_string(WTERMSIG(status))
                                                      : ": exit " + std::to_string(WEXITSTATUS(status))));
        }
    }
    std::string all;
    for (const auto& b : bad) all += "\n  " + b;
    EXPECT_TRUE(bad.empty()) << all;
}
#endif
