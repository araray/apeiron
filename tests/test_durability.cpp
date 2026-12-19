// tests/test_durability.cpp
// ============================================================================
// Apeiron — Durability Tests (T2-02 CoW superblock + T2-03 resize)
// ============================================================================
//
// T2-02: the superblock has a backup copy at the file tail; flush() runs a
// copy-on-write flip (backup first with epoch+1 and an FNV-1a checksum,
// then the primary), and open() recovers from the backup when the primary
// is corrupt or behind. Legacy arenas (no backup offset) are migrated on
// the first writable open.
//
// T2-03: HyperArena::resize() grows/shrinks the file, moving only the
// blob heap and the backup page; every other region keeps its offset.
//
// File-level fixtures are laid down with raw fstream reads/writes so the
// tests observe the on-disk bytes, not the live mapping.
//
// ============================================================================

#include "apeiron/core/HNSWIndex.hpp"
#include "apeiron/core/HyperArena.hpp"
#include "apeiron/core/Superblock.hpp"
#include "apeiron/core/Types.hpp"
#include "apeiron/systems/Ingest.hpp"
#include "test_helpers.hpp"

#include <gtest/gtest.h>

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

using namespace apeiron;
using namespace apeiron::core;
using namespace apeiron::systems;
using apeiron::test::TempFile;

namespace {

constexpr std::size_t kPage = sizeof(Superblock); // 4096
constexpr std::size_t kMiB = 1024ULL * 1024ULL;

/// Ingest writes [vector block][text chunks][offset table] back to back;
/// the table entry layout mirrors Ingest.cpp's TextOffsetEntry.
struct TextOffsetEntry {
    uint64_t offset;  // Byte offset from the text region base
    uint32_t length;   // Length of the text in bytes
    uint32_t _pad;
};
static_assert(sizeof(TextOffsetEntry) == 16, "text table entry must stay 16 bytes");

/// Raw on-disk read (independent of any live mapping).
std::vector<std::byte> read_bytes_at(const std::filesystem::path& path,
                                     uint64_t offset, std::size_t n) {
    std::ifstream in(path, std::ios::binary);
    in.seekg(static_cast<std::streamoff>(offset), std::ios::beg);
    std::vector<std::byte> out(n);
    if (n > 0) {
        in.read(reinterpret_cast<char*>(out.data()), static_cast<std::streamsize>(n));
        out.resize(static_cast<std::size_t>(in.gcount()));
    }
    return out;
}

/// Raw on-disk write (independent of any live mapping).
void write_bytes_at(const std::filesystem::path& path, uint64_t offset,
                    const void* data, std::size_t n) {
    std::fstream io(path, std::ios::in | std::ios::out | std::ios::binary);
    io.seekp(static_cast<std::streamoff>(offset), std::ios::beg);
    io.write(static_cast<const char*>(data), static_cast<std::streamsize>(n));
}

/// Read the 4096-byte superblock image at the given file offset.
/// A failed read leaves the result zeroed (callers assert on real content).
Superblock read_superblock_at(const std::filesystem::path& path, uint64_t offset) {
    Superblock sb{};
    std::ifstream in(path, std::ios::binary);
    in.seekg(static_cast<std::streamoff>(offset), std::ios::beg);
    in.read(reinterpret_cast<char*>(&sb),
        static_cast<std::streamsize>(sizeof(Superblock)));
    return sb;
}

/// Reopen options for an existing file: the established convention (cmd_info,
/// cmd_query, cmd_resize) derives size_mb from the actual file size.
ArenaOptions existing_opts(const std::filesystem::path& p, bool read_only = false) {
    const auto file_size = std::filesystem::file_size(p);
    ArenaOptions opts{};
    opts.path = p;
    opts.size_mb = static_cast<std::size_t>((file_size + kMiB - 1) / kMiB);
    opts.entity_capacity = 1024; // unused when the file exists
    opts.create_if_missing = false;
    opts.read_only = read_only;
    return opts;
}

/// Options for creating a fresh arena.
ArenaOptions fresh_opts(const std::filesystem::path& p, std::size_t size_mb,
                        uint64_t capacity) {
    ArenaOptions opts{};
    opts.path = p;
    opts.size_mb = size_mb;
    opts.entity_capacity = capacity;
    return opts;
}

/// True when every byte of the image is zero.
bool all_zero(const std::vector<std::byte>& bytes) {
    for (std::byte b : bytes) {
        if (b != std::byte{0}) {
            return false;
        }
    }
    return true;
}

/// Leave the file in the pre-T2-02 (legacy) state: the primary's sb_* triple
/// zeroed, the tail page blanked, and everything msynced. Returns the
/// byte image of the primary page as it looks in the legacy state.
std::vector<std::byte> make_legacy_file(const std::filesystem::path& p) {
    std::vector<std::byte> before;
    uint64_t tail = 0;
    {
        HyperArena arena(fresh_opts(p, 4, 256));
        for (int i = 0; i < 3; ++i) {
            EXPECT_TRUE(arena.entities().allocate().has_value());
        }
        arena.flush(); // arms the backup page: epoch 1 on disk
        tail = arena.superblock().backup_sb_offset;
        EXPECT_NE(tail, 0u);

        // Roll the superblock back to the legacy shape. The tail page must be
        // blanked too — a stale epoch-1 backup there would win recovery.
        auto& sb = arena.superblock();
        sb.sb_epoch = 0;
        sb.sb_checksum = 0;
        sb.backup_sb_offset = 0;
        std::vector<std::byte> zeros(kPage, std::byte{0});
        write_bytes_at(p, tail, zeros.data(), zeros.size());
        arena.flush(); // backup_sb_offset == 0 → plain msync path
    }
    before = read_bytes_at(p, 0, kPage);
    return before;
}

/// Read chunk `i`'s text using the persisted offset table (the
/// ArenaSession.cpp reconstruction: text_base = table - (last.offset +
/// last.length)).
std::string read_chunk_text(const HyperArena& arena, uint32_t i) {
    const auto& sb = arena.superblock();
    const auto table = arena.blob_read(
        sb.text_offset_table,
        static_cast<uint32_t>(sb.text_offset_count * sizeof(TextOffsetEntry)));
    if (table.empty()) {
        return {};
    }
    const auto entries = copy_text_offsets(table, sb.text_offset_count);
    if (entries.size() <= i) return {};
    const auto& last = entries.back();
    const uint64_t text_end = last.offset + last.length;
    if (text_end > sb.text_offset_table) {
        return {};
    }
    const uint64_t text_base = sb.text_offset_table - text_end;
    auto text = arena.blob_read_string(text_base + entries[i].offset,
                                      entries[i].length);
    return std::string(text);
}

} // anonymous namespace

// ============================================================================
// Checksum (FNV-1a over the 4096-byte superblock)
// ============================================================================

TEST(Durability, ChecksumKnownAnswer) {
    // FNV-1a 64 over 4096 zero bytes (verified against the reference
    // value for FNV-1a("a") = 12638187200555641996).
    Superblock sb{};
    EXPECT_EQ(superblock_checksum(sb), 13346994205906133797ULL);
}

TEST(Durability, ChecksumIgnoresStoredChecksumField) {
    Superblock sb{};
    sb.magic = kArenaMagic;
    sb.entity_capacity = 12345;
    sb.blob_heap_used = 678;
    const uint64_t c0 = superblock_checksum(sb);

    sb.sb_checksum = 0xDEADBEEFCAFEBABEULL; // any stored value is ignored
    EXPECT_EQ(superblock_checksum(sb), c0);
}

TEST(Durability, InitArmsBackupPage) {
    Superblock sb{};
    init_superblock(sb, 1024, 4 * kMiB);

    EXPECT_EQ(sb.backup_sb_offset, 4 * kMiB - sizeof(Superblock));
    EXPECT_EQ(sb.backup_sb_offset % sizeof(Superblock), 0u);
    EXPECT_GE(sb.backup_sb_offset, sb.blob_heap_offset);
    EXPECT_GE(sb.blob_heap_size, sizeof(Superblock));
}

// ============================================================================
// Flip protocol: flush() through the backup copy
// ============================================================================

TEST(Durability, FlushIncrementsEpochAndMirrorsBackup) {
    TempFile tf;
    uint64_t backup_offset = 0;
    {
        HyperArena arena(fresh_opts(tf.path(), 4, 512));
        backup_offset = arena.superblock().backup_sb_offset;
        ASSERT_NE(backup_offset, 0u);

        arena.flush();
        EXPECT_EQ(arena.superblock().sb_epoch, 1u);
        arena.flush();
        EXPECT_EQ(arena.superblock().sb_epoch, 2u);
        // The stored checksum covers the stored content.
        EXPECT_EQ(arena.superblock().sb_checksum,
                  superblock_checksum(arena.superblock()));
    }

    // On disk, the backup page is a byte-identical copy of the primary.
    const auto primary = read_bytes_at(tf.path(), 0, kPage);
    const auto backup = read_bytes_at(tf.path(), backup_offset, kPage);
    ASSERT_EQ(primary.size(), kPage);
    ASSERT_EQ(backup.size(), kPage);
    EXPECT_EQ(std::memcmp(primary.data(), backup.data(), kPage), 0);
}

TEST(Durability, BlobAppendStopsBeforeBackupPage) {
    TempFile tf;
    const std::vector<std::byte> payload(kPage, std::byte{0x5A});
    uint64_t backup_offset = 0;
    {
        HyperArena arena(fresh_opts(tf.path(), 4, 1024));
        const auto& sb = arena.superblock();
        backup_offset = sb.backup_sb_offset;
        ASSERT_NE(backup_offset, 0u);

        // Fill the heap with whole-page payloads until it refuses.
        int appended = 0;
        while (arena.blob_append(payload).has_value()) {
            ++appended;
        }
        EXPECT_GT(appended, 0);
        const uint64_t used = arena.superblock().blob_heap_used;
        const uint64_t effective = backup_offset - sb.blob_heap_offset;
        EXPECT_LE(used, effective); // data never reaches the backup page
        EXPECT_FALSE(arena.blob_append(payload).has_value());

        // The backup page is still pristine before the first flush.
        EXPECT_TRUE(all_zero(read_bytes_at(tf.path(), backup_offset, kPage)));

        // After a flush the backup holds the superblock image.
        arena.flush();
        const auto primary = read_bytes_at(tf.path(), 0, kPage);
        const auto backup = read_bytes_at(tf.path(), backup_offset, kPage);
        EXPECT_EQ(std::memcmp(primary.data(), backup.data(), kPage), 0);
        EXPECT_EQ(arena.superblock().sb_epoch, 1u);
    }
}

// ============================================================================
// Recovery on open
// ============================================================================

TEST(Durability, RecoversFromCorruptPrimary) {
    TempFile tf;
    uint64_t epoch = 0;
    {
        HyperArena arena(fresh_opts(tf.path(), 4, 256));
        for (int i = 0; i < 3; ++i) {
            ASSERT_TRUE(arena.entities().allocate().has_value());
        }
        arena.flush();
        epoch = arena.superblock().sb_epoch;
        ASSERT_GT(epoch, 0u);
    }

    // Tear the primary: one byte of entity_count (offset 24) breaks the
    // stored checksum while leaving the structure readable.
    const char torn = '\x99';
    write_bytes_at(tf.path(), offsetof(Superblock, entity_count), &torn, 1);

    {
        HyperArena arena(existing_opts(tf.path()));
        // The backup restored the torn field and the epoch stands still.
        EXPECT_EQ(arena.superblock().sb_epoch, epoch);
        EXPECT_EQ(arena.superblock().entity_count, 3u);
        EXPECT_EQ(arena.entities().count(), 3u);
        EXPECT_TRUE(arena.entities().is_alive(0));
        EXPECT_TRUE(arena.entities().is_alive(2));
    }
}

TEST(Durability, HigherEpochBackupWins) {
    TempFile tf;
    uint64_t backup_offset = 0;
    {
        HyperArena arena(fresh_opts(tf.path(), 4, 1024));
        for (int i = 0; i < 7; ++i) {
            ASSERT_TRUE(arena.entities().allocate().has_value());
        }
        arena.flush();
        backup_offset = arena.superblock().backup_sb_offset;
    }

    // Forge a backup copy five epochs ahead with different content. Both
    // copies are individually valid, so only the epoch can break the tie.
    Superblock backup = read_superblock_at(tf.path(), backup_offset);
    backup.sb_epoch += 5;
    backup.entity_count = 42; // a marker within the capacity of 1024
    backup.sb_checksum = superblock_checksum(backup);
    write_bytes_at(tf.path(), backup_offset, &backup, sizeof(backup));

    {
        HyperArena arena(existing_opts(tf.path()));
        EXPECT_EQ(arena.superblock().entity_count, 42u);
        EXPECT_EQ(arena.superblock().sb_epoch, backup.sb_epoch);
    }
}

TEST(Durability, EqualEpochPrimaryStands) {
    TempFile tf;
    uint64_t backup_offset = 0;
    {
        HyperArena arena(fresh_opts(tf.path(), 4, 1024));
        for (int i = 0; i < 7; ++i) {
            ASSERT_TRUE(arena.entities().allocate().has_value());
        }
        arena.flush();
        backup_offset = arena.superblock().backup_sb_offset;
    }

    // Same epoch, different content: the primary is authoritative.
    Superblock backup = read_superblock_at(tf.path(), backup_offset);
    backup.entity_count = 42; // a marker within the capacity of 1024
    backup.sb_checksum = superblock_checksum(backup);
    write_bytes_at(tf.path(), backup_offset, &backup, sizeof(backup));

    {
        HyperArena arena(existing_opts(tf.path()));
        EXPECT_EQ(arena.superblock().entity_count, 7u);
        EXPECT_EQ(arena.entities().count(), 7u);
    }
}

TEST(Durability, TornFlipWindowBackupWins) {
    TempFile tf;
    uint64_t backup_offset = 0;
    uint64_t epoch = 0;
    {
        HyperArena arena(fresh_opts(tf.path(), 4, 1024));
        for (int i = 0; i < 5; ++i) {
            ASSERT_TRUE(arena.entities().allocate().has_value());
        }
        arena.flush();
        epoch = arena.superblock().sb_epoch;
        backup_offset = arena.superblock().backup_sb_offset;
    }

    // Exactly the state a crash between the two flip writes leaves behind:
    // the backup already at epoch+1 with one extra entity, the primary
    // still at the old epoch.
    Superblock backup = read_superblock_at(tf.path(), backup_offset);
    backup.sb_epoch = epoch + 1;
    backup.entity_count = 8;
    backup.sb_checksum = superblock_checksum(backup);
    write_bytes_at(tf.path(), backup_offset, &backup, sizeof(backup));

    {
        HyperArena arena(existing_opts(tf.path()));
        EXPECT_EQ(arena.superblock().sb_epoch, epoch + 1);
        EXPECT_EQ(arena.superblock().entity_count, 8u);
    }
}

// ============================================================================
// Legacy migration (first writable open)
// ============================================================================

TEST(Durability, LegacyMigrationArmsBackup) {
    TempFile tf;
    const auto before = make_legacy_file(tf.path());
    ASSERT_EQ(before.size(), kPage);
    const uint64_t file_size = std::filesystem::file_size(tf.path());
    const uint64_t tail = file_size - sizeof(Superblock);

    {
        HyperArena arena(existing_opts(tf.path()));
        EXPECT_EQ(arena.superblock().backup_sb_offset, tail);
        EXPECT_EQ(arena.entities().count(), 3u);

        // The migration touched only the backup_sb_offset field: the live
        // primary matches the legacy snapshot everywhere else — including
        // the edge-store fields at [160, 192) and the other sb_* bytes.
        const auto after = read_bytes_at(tf.path(), 0, kPage);
        for (std::size_t i = 0; i < kPage; ++i) {
            const bool in_backup_field =
                i >= offsetof(Superblock, backup_sb_offset) &&
                i < offsetof(Superblock, backup_sb_offset) + 8;
            if (!in_backup_field) {
                EXPECT_EQ(after[i], before[i]) << "byte " << i << " changed";
            }
        }

        // The backup copy is the same image (epoch/checksum still "unchecked").
        const auto backup = read_bytes_at(tf.path(), tail, kPage);
        EXPECT_EQ(std::memcmp(after.data(), backup.data(), kPage), 0);
        EXPECT_EQ(read_superblock_at(tf.path(), tail).sb_epoch, 0u);

        // The next flush runs the full copy-on-write protocol.
        arena.flush();
        EXPECT_EQ(arena.superblock().sb_epoch, 1u);
        EXPECT_EQ(arena.superblock().sb_checksum,
                  superblock_checksum(arena.superblock()));
    }
}

TEST(Durability, ReadOnlyOpenDoesNotMigrate) {
    TempFile tf;
    make_legacy_file(tf.path());

    {
        HyperArena arena(existing_opts(tf.path(), /*read_only=*/true));
        EXPECT_EQ(arena.superblock().backup_sb_offset, 0u);
        EXPECT_EQ(arena.entities().count(), 3u);
    }

    // Still legacy on disk: the offset field is untouched by a read-only open.
    const auto field = read_bytes_at(tf.path(), offsetof(Superblock, backup_sb_offset), 8);
    EXPECT_TRUE(all_zero(field));
}

TEST(Durability, ReadOnlyCorruptPrimaryThrows) {
    TempFile tf;
    {
        HyperArena arena(fresh_opts(tf.path(), 4, 256));
        arena.flush();
    }

    const char torn = '\x99';
    write_bytes_at(tf.path(), offsetof(Superblock, entity_count), &torn, 1);

    // A restore is required but cannot go through a PROT_READ mapping.
    bool threw = false;
    std::string what;
    try {
        HyperArena arena(existing_opts(tf.path(), /*read_only=*/true));
    } catch (const std::runtime_error& e) {
        threw = true;
        what = e.what();
    }
    EXPECT_TRUE(threw);
    EXPECT_NE(what.find("read-write"), std::string::npos);
}

// ============================================================================
// Resize (T2-03)
// ============================================================================

TEST(DurabilityResize, GrowExtendsBlobHeapOnly) {
    TempFile tf;
    constexpr std::size_t kNewSize = 8 * kMiB;
    const std::vector<std::byte> payload(kPage, std::byte{0xC3});

    Superblock layout{};
    uint64_t used_before_block = 0;
    uint64_t epoch_before = 0;
    {
        HyperArena arena(fresh_opts(tf.path(), 4, 1024));
        layout = arena.superblock();
        ASSERT_NE(layout.backup_sb_offset, 0u);

        while (arena.blob_append(payload).has_value()) {
        }
        used_before_block = arena.superblock().blob_heap_used;
        EXPECT_FALSE(arena.blob_append(payload).has_value()); // full
        arena.flush();
    }
    {
        HyperArena arena(existing_opts(tf.path()));
        epoch_before = arena.superblock().sb_epoch;
        EXPECT_EQ(arena.mapped_size(), 4 * kMiB);

        arena.resize(kNewSize);

        // The remap may have moved the mapping base (and with it every
        // superblock reference taken before the resize) — take it fresh.
        const auto& sb = arena.superblock();

        // File and backup page moved to the new tail.
        EXPECT_EQ(std::filesystem::file_size(tf.path()), kNewSize);
        EXPECT_EQ(arena.mapped_size(), kNewSize);
        EXPECT_EQ(sb.backup_sb_offset, kNewSize - sizeof(Superblock));

        // Only the blob heap grew; every fixed region keeps its offset/size.
        EXPECT_EQ(sb.blob_heap_size, kNewSize - sizeof(Superblock) -
                                      layout.blob_heap_offset);
        EXPECT_EQ(sb.blob_heap_offset, layout.blob_heap_offset);
        EXPECT_EQ(sb.blob_heap_used, used_before_block);
        EXPECT_EQ(sb.entity_capacity, layout.entity_capacity);
        EXPECT_EQ(sb.bitmask_offset, layout.bitmask_offset);
        EXPECT_EQ(sb.bitmask_size, layout.bitmask_size);
        EXPECT_EQ(sb.registry_offset, layout.registry_offset);
        EXPECT_EQ(sb.registry_size, layout.registry_size);
        EXPECT_EQ(sb.dense_arrays_offset, layout.dense_arrays_offset);
        EXPECT_EQ(sb.dense_arrays_size, layout.dense_arrays_size);
        EXPECT_EQ(sb.graph_offset, layout.graph_offset);
        EXPECT_EQ(sb.graph_size, layout.graph_size);
        EXPECT_EQ(sb.graph_used, layout.graph_used);
        // Edge-store fields are owned by T2-01 and untouched here.
        EXPECT_EQ(sb.edge_store_offset, layout.edge_store_offset);
        EXPECT_EQ(sb.edge_store_capacity, layout.edge_store_capacity);
        EXPECT_EQ(sb.edge_store_used, layout.edge_store_used);
        EXPECT_EQ(sb.edge_count, layout.edge_count);

        // The flip moved the epoch forward.
        EXPECT_GT(sb.sb_epoch, epoch_before);

        // The append that was blocked now succeeds, past the old ceiling.
        auto off = arena.blob_append(payload);
        ASSERT_TRUE(off.has_value());
        EXPECT_EQ(*off, used_before_block);

        // Pre-resize data reads back intact.
        auto first = arena.blob_read(0, static_cast<uint32_t>(kPage));
        ASSERT_EQ(first.size(), kPage);
        EXPECT_EQ(std::memcmp(first.data(), payload.data(), kPage), 0);
        arena.flush();
    }
    {
        HyperArena arena(existing_opts(tf.path(), /*read_only=*/true));
        EXPECT_EQ(arena.superblock().blob_heap_used,
                  used_before_block + kPage);
        EXPECT_EQ(arena.entities().count(), 0u); // no entities were created
    }
}

TEST(DurabilityResize, ShrinkRefusedThenMinimalShrink) {
    TempFile tf;
    const std::vector<std::byte> payload(kPage, std::byte{'y'});

    Superblock layout{};
    {
        HyperArena arena(fresh_opts(tf.path(), 4, 256));
        layout = arena.superblock();
        for (int i = 0; i < 16; ++i) {
            ASSERT_TRUE(arena.blob_append(payload).has_value());
        }
        arena.flush();
    }
    {
        HyperArena arena(existing_opts(tf.path()));
        const uint64_t used = arena.superblock().blob_heap_used;
        const uint64_t epoch_before = arena.superblock().sb_epoch;

        // 1 MiB would clip the fixed regions entirely.
        EXPECT_THROW(arena.resize(1 * kMiB), std::invalid_argument);

        // A refused resize changes nothing (no remap happened, so the
        // reference taken below stays valid).
        const auto& sb = arena.superblock();
        EXPECT_EQ(std::filesystem::file_size(tf.path()), 4 * kMiB);
        EXPECT_EQ(arena.mapped_size(), 4 * kMiB);
        EXPECT_EQ(sb.blob_heap_size, layout.blob_heap_size);
        EXPECT_EQ(sb.blob_heap_used, used);
        EXPECT_EQ(sb.backup_sb_offset, layout.backup_sb_offset);
        EXPECT_EQ(sb.sb_epoch, epoch_before);

        // The smallest legal size: the backup page one page past the used
        // data, rounded so the total stays a multiple of 4096.
        const uint64_t minimal =
            align_up(static_cast<std::size_t>(layout.blob_heap_offset + used +
                                              kPage),
                     kPage) +
            kPage;
        arena.resize(static_cast<std::size_t>(minimal));

        // Re-take the reference: the shrink remapped the file.
        const auto& sb2 = arena.superblock();
        EXPECT_EQ(std::filesystem::file_size(tf.path()), minimal);
        EXPECT_EQ(arena.mapped_size(), static_cast<std::size_t>(minimal));
        EXPECT_EQ(sb2.backup_sb_offset, minimal - kPage);
        EXPECT_EQ(sb2.blob_heap_size,
                  minimal - kPage - layout.blob_heap_offset);
        EXPECT_EQ(sb2.blob_heap_used, used);
        EXPECT_GT(sb2.sb_epoch, epoch_before);

        // The last payload survived the shrink.
        auto last = arena.blob_read(used - kPage, static_cast<uint32_t>(kPage));
        ASSERT_EQ(last.size(), kPage);
        EXPECT_EQ(std::memcmp(last.data(), payload.data(), kPage), 0);
        arena.flush();
    }
    {
        HyperArena arena(existing_opts(tf.path(), /*read_only=*/true));
        EXPECT_EQ(arena.superblock().blob_heap_used, 16u * kPage);
    }
}

TEST(DurabilityResize, ValidationAndNoOp) {
    TempFile tf;
    std::size_t file_size = 0;
    uint64_t epoch = 0;
    {
        HyperArena arena(fresh_opts(tf.path(), 4, 128));
        arena.flush();
        epoch = arena.superblock().sb_epoch;
        file_size = arena.mapped_size();

        EXPECT_THROW(arena.resize(3 * kPage + 512), std::invalid_argument);
        EXPECT_THROW(arena.resize(0), std::invalid_argument);
        EXPECT_EQ(arena.mapped_size(), file_size);
        EXPECT_EQ(arena.superblock().sb_epoch, epoch);

        // Same size: a no-op, not even an epoch flip.
        arena.resize(file_size);
        EXPECT_EQ(arena.mapped_size(), file_size);
        EXPECT_EQ(arena.superblock().sb_epoch, epoch);
    }
    {
        HyperArena arena(existing_opts(tf.path(), /*read_only=*/true));
        EXPECT_THROW(arena.resize(8 * kMiB), std::runtime_error);
    }
}

TEST(DurabilityResize, IngestedDataSurvivesGrowAndReopen) {
    TempFile tf;
    constexpr uint32_t kDim = 16;
    constexpr std::size_t kVecBytes = static_cast<std::size_t>(kDim) * sizeof(float);

    std::vector<float> v0;
    std::string text0;
    uint32_t chunks = 0;
    uint64_t blob_offset = 0;
    {
        HyperArena arena(fresh_opts(tf.path(), 4, 512));
        blob_offset = arena.superblock().blob_heap_offset;

        IngestConfig cfg;
        cfg.chunk.chunk_size = 128;
        cfg.chunk.min_chunk_len = 8;
        cfg.graph_k = 3;
        IngestPipeline pipeline(
            arena, std::make_unique<StubEmbeddingProvider>(kDim, 42), cfg);

        std::vector<std::string> docs = {
            "The mitochondria is the powerhouse of the cell.",
            "Neural networks are inspired by biological brains.",
            "Topological data analysis reveals the shape of data.",
            "Persistent homology tracks features across scales.",
            "HNSW graphs trade recall for logarithmic search.",
            "Sheaf cohomology detects global inconsistencies.",
        };
        auto result = pipeline.ingest_documents(docs);
        ASSERT_TRUE(result.has_value()) << result.error();
        chunks = result->chunks_created;
        ASSERT_EQ(chunks, docs.size());

        // Capture the persisted content: entity 0's vector and chunk 0's
        // text, read exactly the way the session layer reads them back.
        const auto& sb = arena.superblock();
        auto vec0_bytes = arena.blob_read(sb.vector_base_offset,
                                         static_cast<uint32_t>(kVecBytes));
        ASSERT_EQ(vec0_bytes.size(), kVecBytes);
        v0.assign(reinterpret_cast<const float*>(vec0_bytes.data()),
                 reinterpret_cast<const float*>(vec0_bytes.data()) + kDim);
        text0 = read_chunk_text(arena, 0);
        EXPECT_FALSE(text0.empty());
        arena.flush();
    }
    {
        HyperArena arena(existing_opts(tf.path()));
        arena.resize(8 * kMiB);
        arena.flush();
    }
    {
        HyperArena arena(existing_opts(tf.path(), /*read_only=*/true));
        const auto& sb = arena.superblock();
        EXPECT_EQ(std::filesystem::file_size(tf.path()), 8 * kMiB);
        EXPECT_EQ(sb.blob_heap_offset, blob_offset);
        EXPECT_EQ(sb.entity_count, chunks);
        EXPECT_EQ(arena.entities().count(), chunks);

        // Vectors: byte-identical to the captured entity-0 embedding.
        auto vec0_bytes = arena.blob_read(sb.vector_base_offset,
                                         static_cast<uint32_t>(kVecBytes));
        ASSERT_EQ(vec0_bytes.size(), kVecBytes);
        EXPECT_EQ(std::memcmp(vec0_bytes.data(), v0.data(), kVecBytes), 0);

        // Text: the persisted offset table still resolves chunk 0.
        EXPECT_EQ(read_chunk_text(arena, 0), text0);

        // The HNSW index (graph region) survived: attach read-only (the
        // cmd_query pattern) and search with the stored vector.
        HNSWConfig hcfg{};
        hcfg.dim = kDim;
        auto get_vec = [&arena, &sb, kVecBytes](EntityId eid) -> const float* {
            auto data = arena.blob_read(
                sb.vector_base_offset + eid * kVecBytes,
                static_cast<uint32_t>(kVecBytes));
            return data.empty() ? nullptr
                                : reinterpret_cast<const float*>(data.data());
        };
        HNSWIndex idx(arena, hcfg, get_vec);
        EXPECT_EQ(idx.node_count(), chunks);

        auto results = idx.search(v0.data(), 1);
        ASSERT_EQ(results.size(), 1u);
        EXPECT_EQ(results[0].entity_id, 0u);
        EXPECT_LT(results[0].distance, 1e-6f);
    }
}
