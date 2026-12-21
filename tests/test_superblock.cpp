// tests/test_superblock.cpp
// ============================================================================
// Apeiron — Superblock Tests
// ============================================================================

#include "apeiron/core/HyperArena.hpp"
#include "apeiron/core/Superblock.hpp"
#include "apeiron/core/Types.hpp"
#include "test_helpers.hpp"

#include <gtest/gtest.h>

#include <cstddef>
#include <cstring>
#include <vector>

using namespace apeiron;
using namespace apeiron::core;
using apeiron::test::TempFile;

// ---- Layout Verification --------------------------------------------------

TEST(Superblock, SizeIs4096) {
    EXPECT_EQ(sizeof(Superblock), 4096u);
}

TEST(Superblock, CacheLineAligned) {
    EXPECT_EQ(alignof(Superblock), 64u);
}

TEST(Superblock, VectorBaseOffsetLayout) {
    // Pinned ABI layout: legacy fields keep their offsets; the vNext
    // contract fields occupy 160..224 of the former reserved region.
    EXPECT_EQ(offsetof(Superblock, text_offset_table), 144u);
    EXPECT_EQ(offsetof(Superblock, vector_base_offset), 152u);
    EXPECT_EQ(offsetof(Superblock, edge_store_offset), 160u);
    EXPECT_EQ(offsetof(Superblock, edge_store_capacity), 168u);
    EXPECT_EQ(offsetof(Superblock, edge_store_used), 176u);
    EXPECT_EQ(offsetof(Superblock, edge_count), 184u);
    EXPECT_EQ(offsetof(Superblock, sb_epoch), 192u);
    EXPECT_EQ(offsetof(Superblock, sb_checksum), 200u);
    EXPECT_EQ(offsetof(Superblock, backup_sb_offset), 208u);
    EXPECT_EQ(offsetof(Superblock, edge_record_size), 216u);
    EXPECT_EQ(offsetof(Superblock, sb_flags), 220u);
    EXPECT_EQ(offsetof(Superblock, lineage_digest), 224u);
    EXPECT_EQ(offsetof(Superblock, arena_id), 232u);
    EXPECT_EQ(offsetof(Superblock, edge_store_image), 248u);
    EXPECT_EQ(offsetof(Superblock, edge_store_digest), 256u);
    EXPECT_EQ(offsetof(Superblock, reserved), 264u);
    EXPECT_EQ(sizeof(Superblock), 4096u);
}

// ---- Initialization -------------------------------------------------------

TEST(Superblock, InitSetsCorrectMagicAndVersion) {
    // Allocate a 4K-aligned buffer to simulate mmap'd memory
    alignas(64) Superblock sb;
    init_superblock(sb, 1024, 1024 * 1024); // 1024 entities, 1 MiB

    EXPECT_EQ(sb.magic, kArenaMagic);
    EXPECT_EQ(sb.version, kArenaVersion);
    EXPECT_EQ(sb.entity_capacity, 1024u);
    EXPECT_EQ(sb.entity_count, 0u);
    EXPECT_EQ(sb.free_list_head, kInvalidEntity);
}

TEST(Superblock, InitCreatesNonOverlappingRegions) {
    alignas(64) Superblock sb;
    std::size_t total = 64 * 1024 * 1024; // 64 MiB
    init_superblock(sb, 100'000, total);

    // Regions must not overlap and must be within bounds
    EXPECT_GE(sb.bitmask_offset, sizeof(Superblock));
    EXPECT_GE(sb.registry_offset, sb.bitmask_offset + sb.bitmask_size);
    EXPECT_GE(sb.dense_arrays_offset, sb.registry_offset + sb.registry_size);
    EXPECT_GE(sb.blob_heap_offset, sb.dense_arrays_offset + sb.dense_arrays_size);
    EXPECT_LE(sb.blob_heap_offset + sb.blob_heap_size, total);
}

TEST(Superblock, InitRegionsAreCacheLineAligned) {
    alignas(64) Superblock sb;
    init_superblock(sb, 50'000, 32 * 1024 * 1024);

    EXPECT_EQ(sb.bitmask_offset % kCacheLineSize, 0u);
    EXPECT_EQ(sb.registry_offset % kCacheLineSize, 0u);
    EXPECT_EQ(sb.dense_arrays_offset % kCacheLineSize, 0u);
    EXPECT_EQ(sb.blob_heap_offset % kCacheLineSize, 0u);
}

TEST(Superblock, InitTimestampIsReasonable) {
    alignas(64) Superblock sb;
    init_superblock(sb, 1000, 4 * 1024 * 1024);

    // Timestamp should be after 2025-01-01 (1735689600)
    EXPECT_GT(sb.creation_timestamp, 1735689600u);
}

TEST(Superblock, InitZeroesVectorBaseOffset) {
    alignas(64) Superblock sb;
    init_superblock(sb, 1000, 4 * 1024 * 1024);

    // 0 means "legacy base-0 arena" for readers.
    EXPECT_EQ(sb.vector_base_offset, 0u);
}

TEST(Superblock, VectorBaseOffsetRoundTrip) {
    TempFile tf(".aprn");
    {
        ArenaOptions opts;
        opts.path = tf.path();
        opts.size_mb = 4;
        opts.entity_capacity = 1024;
        HyperArena arena(opts);
        arena.superblock().vector_base_offset = 123456;
        arena.flush();
    }

    ArenaOptions opts;
    opts.path = tf.path();
    opts.size_mb = 4;
    opts.create_if_missing = false;
    HyperArena reopened(opts);
    EXPECT_EQ(reopened.superblock().vector_base_offset, 123456u);
}

// ---- Validation -----------------------------------------------------------

TEST(Superblock, ValidateAcceptsGoodSuperblock) {
    alignas(64) Superblock sb;
    init_superblock(sb, 10'000, 16 * 1024 * 1024);

    EXPECT_EQ(validate_superblock(sb), nullptr);
}

TEST(Superblock, ValidateRejectsBadMagic) {
    alignas(64) Superblock sb;
    init_superblock(sb, 1000, 4 * 1024 * 1024);
    sb.magic = 0xDEADBEEF;

    EXPECT_NE(validate_superblock(sb), nullptr);
    EXPECT_STREQ(validate_superblock(sb), "Invalid magic bytes (expected 'APRN')");
}

TEST(Superblock, ValidateRejectsBadVersion) {
    alignas(64) Superblock sb;
    init_superblock(sb, 1000, 4 * 1024 * 1024);
    sb.version = 999;

    EXPECT_NE(validate_superblock(sb), nullptr);
}

TEST(Superblock, ValidateRejectsZeroCapacity) {
    alignas(64) Superblock sb;
    init_superblock(sb, 1000, 4 * 1024 * 1024);
    sb.entity_capacity = 0;

    EXPECT_NE(validate_superblock(sb), nullptr);
}

TEST(Superblock, ValidateRejectsBlobOverflow) {
    alignas(64) Superblock sb;
    init_superblock(sb, 1000, 4 * 1024 * 1024);
    sb.blob_heap_used = sb.blob_heap_size + 1;

    EXPECT_NE(validate_superblock(sb), nullptr);
}

// ---- align_up helper ------------------------------------------------------

TEST(AlignUp, BasicCases) {
    EXPECT_EQ(align_up(0, 64), 0u);
    EXPECT_EQ(align_up(1, 64), 64u);
    EXPECT_EQ(align_up(63, 64), 64u);
    EXPECT_EQ(align_up(64, 64), 64u);
    EXPECT_EQ(align_up(65, 64), 128u);
    EXPECT_EQ(align_up(100, 16), 112u);
}
