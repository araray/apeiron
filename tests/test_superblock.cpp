// tests/test_superblock.cpp
// ============================================================================
// Apeiron — Superblock Tests
// ============================================================================

#include "apeiron/core/Superblock.hpp"
#include "apeiron/core/Types.hpp"

#include <gtest/gtest.h>

#include <cstring>
#include <vector>

using namespace apeiron;
using namespace apeiron::core;

// ---- Layout Verification --------------------------------------------------

TEST(Superblock, SizeIs4096) {
    EXPECT_EQ(sizeof(Superblock), 4096u);
}

TEST(Superblock, CacheLineAligned) {
    EXPECT_EQ(alignof(Superblock), 64u);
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
