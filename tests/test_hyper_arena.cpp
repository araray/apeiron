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
#include <fstream>
#include <vector>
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

// ---- Hostile opens and calls (spec T17, wave 196) -------------------------

namespace {
ArenaOptions small_opts(const std::filesystem::path& p) {
    return ArenaOptions{.path = p, .size_mb = 4, .entity_capacity = 64};
}
std::string file_text(const std::filesystem::path& p) {
    std::ifstream in(p, std::ios::binary);
    return {std::istreambuf_iterator<char>(in), {}};
}
}  // namespace

TEST(HyperArena, AFileThatIsNotAnArenaIsRefusedAndLeftAsItIs) {
    // With create_if_missing (the default), any file without the magic was
    // formatted: HyperArena("notes.txt") extended the notes to the arena's
    // size and laid a superblock over them.
    TempFile notes(".txt");
    { std::ofstream(notes.path(), std::ios::binary) << "my notes"; }
    try {
        HyperArena a(small_opts(notes.path()));
        FAIL() << "a text file was opened as an arena";
    } catch (const std::runtime_error& e) {
        EXPECT_NE(std::string(e.what()).find("is not an Apeiron arena"), std::string::npos) << e.what();
    }
    EXPECT_EQ(file_text(notes.path()), "my notes");
    EXPECT_EQ(std::filesystem::file_size(notes.path()), 8u);

    // A whole page of other bytes, read-only: the same refusal, no fault.
    { std::ofstream(notes.path(), std::ios::binary) << std::string(8192, 'x'); }
    auto ro = small_opts(notes.path());
    ro.read_only = true;
    EXPECT_THROW(HyperArena{ro}, std::runtime_error);
    EXPECT_EQ(std::filesystem::file_size(notes.path()), 8192u);

    // A directory.
    EXPECT_THROW(HyperArena{small_opts(std::filesystem::temp_directory_path())}, std::runtime_error);
}

TEST(HyperArena, AnEmptyFileIsCreatedOnlyByAWritableOpen) {
    TempFile f;
    { std::ofstream(f.path(), std::ios::binary); }
    auto ro = small_opts(f.path());
    ro.read_only = true;
    EXPECT_ANY_THROW(HyperArena{ro});
    EXPECT_EQ(std::filesystem::file_size(f.path()), 0u);
    HyperArena a(small_opts(f.path()));  // mktemp, then create: still fine
    EXPECT_EQ(a.superblock().entity_capacity, 64u);
}

TEST(HyperArena, APrimaryWithoutItsMagicStillRecoversFromTheBackup) {
    TempFile f;
    {
        HyperArena a(small_opts(f.path()));
        ASSERT_TRUE(a.entities().allocate().has_value());
        a.flush();
    }
    const uint32_t zero = 0;
    {
        std::fstream io(f.path(), std::ios::binary | std::ios::in | std::ios::out);
        io.write(reinterpret_cast<const char*>(&zero), sizeof zero);  // the primary's magic
    }
    HyperArena a(small_opts(f.path()));  // not refused as a foreign file
    EXPECT_EQ(a.superblock().magic, kArenaMagic);
    EXPECT_EQ(a.entities().count(), 1u);
}

TEST(HyperArena, CreationRefusesCapacityZeroAndAPathWithANul) {
    TempFile f;
    auto opts = small_opts(f.path());
    opts.entity_capacity = 0;
    EXPECT_THROW(HyperArena{opts}, std::invalid_argument);
    EXPECT_FALSE(std::filesystem::exists(f.path()));  // checked before the open creates it

    // "a\0b" opened "a", another file.
    const std::string with_nul = f.string() + std::string(1, '\0') + "b";
    EXPECT_THROW(HyperArena{small_opts(std::filesystem::path(with_nul))}, std::invalid_argument);
    EXPECT_FALSE(std::filesystem::exists(f.path()));
}

TEST(HyperArena, ReadOnlyArenasRefuseEveryWriteInsteadOfFaulting) {
    TempFile f;
    {
        HyperArena a(small_opts(f.path()));
        ASSERT_TRUE(a.entities().allocate().has_value());
        ASSERT_TRUE(a.components().register_component("Pos", 8, 4).has_value());
        a.flush();
    }
    auto ro = small_opts(f.path());
    ro.read_only = true;
    HyperArena a(ro);
    EXPECT_THROW((void)a.blob_append(std::string_view("xx")), std::runtime_error);
    EXPECT_THROW((void)a.entities().allocate(), std::runtime_error);
    EXPECT_THROW((void)a.entities().destroy(0), std::runtime_error);
    EXPECT_THROW((void)a.components().register_component("New", 8, 4), std::runtime_error);
    // What needs no write still answers.
    EXPECT_FALSE(a.blob_append(std::string_view{}).has_value());
    EXPECT_FALSE(a.entities().destroy(64));  // past the capacity: nothing to destroy
    EXPECT_EQ(a.components().register_component("Pos", 8, 4), a.components().find("Pos"));
    EXPECT_TRUE(a.entities().is_alive(0));
}

TEST(HyperArena, RegistrationRefusesOddAlignmentsAndArraysPastTheDenseRegion) {
    TempFile f;
    HyperArena a(small_opts(f.path()));
    auto& reg = a.components();
    EXPECT_FALSE(reg.register_component("Odd", 4, 3).has_value());
    EXPECT_FALSE(reg.register_component("Zero", 4, 0).has_value());
    EXPECT_FALSE(reg.register_component("Huge", UINT32_MAX, 8).has_value());
    EXPECT_TRUE(reg.register_component("Fine", 4, 4).has_value());
}

TEST(HyperArena, VectorOffsetsRefuseIdsPastTheCapacityAndWrappingOffsets) {
    TempFile f;
    HyperArena a(small_opts(f.path()));
    const auto base = a.superblock().vector_base_offset;
    ASSERT_TRUE(a.vector_offset(3, 8).has_value());
    EXPECT_EQ(*a.vector_offset(3, 8), base + 3 * 8 * sizeof(float));
    EXPECT_TRUE(a.vector_offset(63, 8).has_value());
    EXPECT_FALSE(a.vector_offset(64, 8).has_value());          // the capacity
    EXPECT_FALSE(a.vector_offset(uint64_t{1} << 59, 8).has_value());  // wrapped to vector 0
    EXPECT_FALSE(a.vector_offset(UINT64_MAX, 8).has_value());
    EXPECT_EQ(a.vector_of(0, 0), nullptr);
    EXPECT_EQ(a.vector_of(0, HyperArena::kMaxVectorDim + 1), nullptr);
    EXPECT_EQ(a.vector_of(64, 8), nullptr);
    EXPECT_EQ(a.vector_of(0, 8), nullptr);  // nothing written to the heap yet
    std::vector<float> v(8, 0.5f);
    ASSERT_TRUE(a.blob_append(std::as_bytes(std::span(v))).has_value());
    ASSERT_NE(a.vector_of(0, 8), nullptr);
    EXPECT_EQ(a.vector_of(0, 8)[7], 0.5f);
    EXPECT_EQ(a.vector_of(1, 8), nullptr);  // past the used heap

    EXPECT_NE(a.vector_dim_problem(0), "");
    EXPECT_NE(a.vector_dim_problem(HyperArena::kMaxVectorDim + 1), "");
    EXPECT_EQ(a.vector_dim_problem(HyperArena::kMaxVectorDim), "");  // no dimension recorded
    a.superblock().embedding_dim = 8;
    EXPECT_EQ(a.vector_dim_problem(8), "");
    EXPECT_NE(a.vector_dim_problem(16).find("is not the arena's embedding dimension 8"), std::string::npos);
}

TEST(HyperArena, AnExistingArenaKeepsItsOwnSizeWhateverSizeMbSays) {
    // Python's HyperArena(path) passes 256: an 8 MiB arena grew to 256 MiB,
    // and size_mb=1 mapped a window short of the backup superblock.
    TempFile f;
    {
        HyperArena a(small_opts(f.path()));
        ASSERT_TRUE(a.entities().allocate().has_value());
        a.flush();
    }
    const auto size = std::filesystem::file_size(f.path());
    for (const std::size_t mb : {std::size_t{256}, std::size_t{1}, std::size_t{0}}) {
        auto o = small_opts(f.path());
        o.size_mb = mb;
        HyperArena a(o);
        EXPECT_EQ(a.mapped_size(), size) << mb;
        EXPECT_EQ(a.entities().count(), 1u) << mb;
    }
    EXPECT_EQ(std::filesystem::file_size(f.path()), size);
}

TEST(HyperArena, OnlyAMissingOrEmptyFileIsEverLaidDown) {
    // A page of other bytes, writable: refused and kept (not formatted).
    TempFile f;
    { std::ofstream(f.path(), std::ios::binary) << std::string(8192, 'x'); }
    try {
        HyperArena a(small_opts(f.path()));
        FAIL() << "a page of other bytes was opened as an arena";
    } catch (const std::runtime_error& e) {
        // Refused before mapping, by the magic check.
        EXPECT_NE(std::string(e.what()).find("is not an Apeiron arena"), std::string::npos) << e.what();
    }
    EXPECT_EQ(file_text(f.path()), std::string(8192, 'x'));

    // The magic alone on the last page passes the first check, but the
    // superblock cannot be recovered: refused writable (it was formatted)
    // and read-only (it was written into).
    std::string bytes(8192, 'x');
    std::memcpy(bytes.data() + 4096, &kArenaMagic, sizeof kArenaMagic);
    { std::ofstream(f.path(), std::ios::binary) << bytes; }
    EXPECT_THROW(HyperArena{small_opts(f.path())}, std::runtime_error);
    auto ro = small_opts(f.path());
    ro.read_only = true;
    EXPECT_THROW(HyperArena{ro}, std::runtime_error);
    EXPECT_EQ(file_text(f.path()), bytes);
}

TEST(HyperArena, VectorReadsRefuseDimensionsWhoseByteCountWraps) {
    TempFile f;
    HyperArena a(small_opts(f.path()));
    std::vector<float> v(8, 0.5f);
    ASSERT_TRUE(a.blob_append(std::as_bytes(std::span(v))).has_value());
    ASSERT_NE(a.vector_of(0, 2), nullptr);
    // dim * 4 wraps in 32 bits: 2^30 + 2 floats read as 8 bytes.
    EXPECT_EQ(a.vector_of(0, (uint32_t{1} << 30) + 2), nullptr);
    EXPECT_EQ(a.vector_of(0, 0), nullptr);
}
