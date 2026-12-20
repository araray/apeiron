// tests/test_hyper_arena.cpp
// ============================================================================
// Apeiron — HyperArena Integration Tests
// ============================================================================

#include "apeiron/core/HyperArena.hpp"
#include "apeiron/components/Components.hpp"
#include "test_helpers.hpp"

#include <gtest/gtest.h>

#include <cstring>
#include <filesystem>
#include <limits>
#include <span>
#include <string>

using namespace apeiron;
using namespace apeiron::core;
using namespace apeiron::components;
using namespace apeiron::test;

// ---- Arena creation -------------------------------------------------------

TEST(HyperArena, CreateNewArena) {
    TempFile tmp;

    HyperArena arena(ArenaOptions{
        .path = tmp.path(),
        .size_mb = 4,
        .entity_capacity = 512,
    });

    const auto& sb = arena.superblock();
    EXPECT_EQ(sb.magic, kArenaMagic);
    EXPECT_EQ(sb.version, kArenaVersion);
    EXPECT_EQ(sb.entity_capacity, 512u);
    EXPECT_EQ(sb.entity_count, 0u);
    EXPECT_EQ(arena.entities().count(), 0u);
    EXPECT_EQ(arena.components().registered_count(), 0u);
}

TEST(HyperArena, ReopenExistingArena) {
    TempFile tmp;

    // Create and populate
    {
        HyperArena arena(ArenaOptions{
            .path = tmp.path(),
            .size_mb = 4,
            .entity_capacity = 256,
        });

        auto eid = arena.entities().allocate();
        ASSERT_TRUE(eid.has_value());
        arena.flush();
    }

    // Reopen
    {
        HyperArena arena(ArenaOptions{
            .path = tmp.path(),
            .size_mb = 4,
            .entity_capacity = 256,
            .create_if_missing = false,
        });

        EXPECT_EQ(arena.entities().count(), 1u);
        EXPECT_TRUE(arena.entities().is_alive(0));
    }
}

TEST(HyperArena, RejectsCorruptFile) {
    TempFile tmp;

    // Create a valid arena then corrupt it
    {
        HyperArena arena(ArenaOptions{
            .path = tmp.path(),
            .size_mb = 1,
            .entity_capacity = 64,
        });
        arena.flush();
    }

    // Corrupt the magic bytes in BOTH superblock copies — with the
    // copy-on-write backup (T2-02) a single torn copy is recoverable
    // from the other, so the reject path needs both copies invalid.
    {
        apeiron::platform::MemoryMap mmap(apeiron::platform::MapOptions{
            .path = tmp.path(),
            .size = 0,
            .access = apeiron::platform::MapAccess::ReadWrite,
            .create_if_missing = false,
        });
        auto* sb = static_cast<Superblock*>(mmap.data());
        const uint64_t backup_offset = sb->backup_sb_offset;
        ASSERT_NE(backup_offset, 0u);
        sb->magic = 0xBADBAD;
        auto* backup = reinterpret_cast<Superblock*>(
            static_cast<std::byte*>(mmap.data()) + backup_offset);
        backup->magic = 0xBADBAD;
        mmap.flush();
    }

    // Should throw on reopen
    EXPECT_THROW(
        HyperArena(ArenaOptions{
            .path = tmp.path(),
            .size_mb = 1,
            .entity_capacity = 64,
            .create_if_missing = false,
        }),
        std::runtime_error
    );
}

// ---- Blob heap ------------------------------------------------------------

TEST(HyperArena, BlobAppendAndRead) {
    TempFile tmp;

    HyperArena arena(ArenaOptions{
        .path = tmp.path(),
        .size_mb = 4,
        .entity_capacity = 64,
    });

    std::string text1 = "Hello, Apeiron!";
    std::string text2 = "The topology of knowledge.";

    auto off1 = arena.blob_append(text1);
    auto off2 = arena.blob_append(text2);

    ASSERT_TRUE(off1.has_value());
    ASSERT_TRUE(off2.has_value());

    auto result1 = arena.blob_read_string(*off1, static_cast<uint32_t>(text1.size()));
    auto result2 = arena.blob_read_string(*off2, static_cast<uint32_t>(text2.size()));

    EXPECT_EQ(result1, text1);
    EXPECT_EQ(result2, text2);
}

TEST(HyperArena, BlobPersistsAcrossReopen) {
    TempFile tmp;
    std::string text = "Persistent knowledge";
    uint64_t offset = 0;
    uint32_t len = static_cast<uint32_t>(text.size());

    {
        HyperArena arena(ArenaOptions{
            .path = tmp.path(),
            .size_mb = 4,
            .entity_capacity = 64,
        });

        auto off = arena.blob_append(text);
        ASSERT_TRUE(off.has_value());
        offset = *off;
        arena.flush();
    }

    {
        HyperArena arena(ArenaOptions{
            .path = tmp.path(),
            .size_mb = 4,
            .entity_capacity = 64,
            .create_if_missing = false,
        });

        auto result = arena.blob_read_string(offset, len);
        EXPECT_EQ(result, text);
    }
}

TEST(HyperArena, BlobReadOutOfBoundsReturnsEmpty) {
    TempFile tmp;

    HyperArena arena(ArenaOptions{
        .path = tmp.path(),
        .size_mb = 1,
        .entity_capacity = 64,
    });

    auto span = arena.blob_read(999999, 10);
    EXPECT_TRUE(span.empty());

    auto sv = arena.blob_read_string(999999, 10);
    EXPECT_TRUE(sv.empty());

    // offset + length wrapped past 2^64 to a small sum, which passed the
    // check: a damaged offset row read far outside the mapping.
    const std::string text = "some stored text";
    ASSERT_TRUE(arena.blob_append(std::as_bytes(std::span(text.data(), text.size()))).has_value());
    for (const uint64_t off : {UINT64_MAX, UINT64_MAX - 3, uint64_t{1} << 63}) {
        EXPECT_TRUE(arena.blob_read(off, 16).empty()) << off;
        EXPECT_TRUE(arena.blob_read_string(off, 16).empty()) << off;
    }
    const auto used = arena.superblock().blob_heap_used;
    EXPECT_EQ(arena.blob_read(used - 4, 4).size(), 4u);  // the last bytes are readable
    EXPECT_TRUE(arena.blob_read(used - 4, 5).empty());   // one past is not
    EXPECT_TRUE(arena.blob_read(used, 0).empty());
}

// ---- End-to-end: entity + component + blob --------------------------------

TEST(HyperArena, EndToEndEntityComponentBlob) {
    TempFile tmp;

    HyperArena arena(ArenaOptions{
        .path = tmp.path(),
        .size_mb = 8,
        .entity_capacity = 256,
    });

    // Register components
    auto topo_id = arena.components().register_component<TopologyComponent>("Topology");
    auto text_id = arena.components().register_component<TextRef>("TextRef");
    ASSERT_TRUE(topo_id.has_value());
    ASSERT_TRUE(text_id.has_value());

    // Create an entity
    auto eid = arena.entities().allocate();
    ASSERT_TRUE(eid.has_value());

    // Store text in blob heap
    std::string doc_text = "Sheaf cohomology detects global inconsistencies.";
    auto blob_off = arena.blob_append(doc_text);
    ASSERT_TRUE(blob_off.has_value());

    // Set TextRef component to point to the blob
    auto* tref = arena.components().get<TextRef>(*text_id, *eid);
    tref->offset = *blob_off;
    tref->length = static_cast<uint32_t>(doc_text.size());

    // Set topology
    auto* topo = arena.components().get<TopologyComponent>(*topo_id, *eid);
    topo->cluster_id = 3;
    topo->centrality = 0.87f;
    topo->persistence = 0.42f;

    // Verify everything reads back correctly
    EXPECT_TRUE(arena.entities().is_alive(*eid));
    EXPECT_EQ(arena.entities().count(), 1u);

    const auto* tref_r = arena.components().get<TextRef>(*text_id, *eid);
    auto text_back = arena.blob_read_string(tref_r->offset, tref_r->length);
    EXPECT_EQ(text_back, doc_text);

    const auto* topo_r = arena.components().get<TopologyComponent>(*topo_id, *eid);
    EXPECT_EQ(topo_r->cluster_id, 3u);
    EXPECT_FLOAT_EQ(topo_r->centrality, 0.87f);

    // Destroy entity
    arena.entities().destroy(*eid);
    EXPECT_FALSE(arena.entities().is_alive(*eid));
    EXPECT_EQ(arena.entities().count(), 0u);
}

// ---- Size validation ------------------------------------------------------

TEST(HyperArena, RejectsTooSmallArena) {
    TempFile tmp;

    // Entity capacity 1M with 1 MiB total is impossibly small
    // because bitmask alone would be 128K
    EXPECT_THROW(
        HyperArena(ArenaOptions{
            .path = tmp.path(),
            .size_mb = 1,
            .entity_capacity = 10'000'000,
        }),
        std::invalid_argument
    );
}

TEST(HyperArena, RefusesSizesWhoseArithmeticWouldWrap) {
    // An entity capacity of 2^64 - 1 (a config's -1 through a cast) made
    // (capacity + 7) / 8 wrap to 0, so the size check passed and the run
    // spun; a size past 2^44 MiB wraps size_mb * 2^20 the same way.
    TempFile tmp;
    for (const uint64_t capacity : {std::numeric_limits<uint64_t>::max(), kMaxEntityCapacity + 1}) {
        EXPECT_THROW(HyperArena(ArenaOptions{.path = tmp.path(), .size_mb = 8, .entity_capacity = capacity}),
                     std::invalid_argument)
            << capacity;
    }
    for (const std::size_t mib : {std::numeric_limits<std::size_t>::max(), kMaxArenaSizeMiB + 1}) {
        EXPECT_THROW(HyperArena(ArenaOptions{.path = tmp.path(), .size_mb = mib, .entity_capacity = 64}),
                     std::invalid_argument)
            << mib;
    }
    EXPECT_FALSE(std::filesystem::exists(tmp.path()));
    // The limits themselves only fail as "too small" (here) or on the disk.
    EXPECT_THROW(HyperArena(ArenaOptions{.path = tmp.path(), .size_mb = 1, .entity_capacity = kMaxEntityCapacity}),
                 std::invalid_argument);
    HyperArena ok(ArenaOptions{.path = tmp.path(), .size_mb = 8, .entity_capacity = 64});
    EXPECT_EQ(ok.entities().capacity(), 64u);
    // resize keeps to the same ceiling: `aprn resize A 4294967297` grew the
    // file until the file-size limit killed the process.
    const auto before = std::filesystem::file_size(tmp.path());
    for (const std::size_t mib : {kMaxArenaSizeMiB + 1, std::size_t{1} << 40}) {
        EXPECT_THROW(ok.resize(mib * 1024 * 1024), std::invalid_argument) << mib;
    }
    EXPECT_EQ(std::filesystem::file_size(tmp.path()), before);
    ok.resize(16ULL * 1024 * 1024);
    EXPECT_EQ(std::filesystem::file_size(tmp.path()), 16ULL * 1024 * 1024);
}
