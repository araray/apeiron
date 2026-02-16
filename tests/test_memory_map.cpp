// tests/test_memory_map.cpp
// ============================================================================
// Apeiron — MemoryMap Tests
// ============================================================================

#include "apeiron/platform/MemoryMap.hpp"
#include "test_helpers.hpp"

#include <gtest/gtest.h>

#include <cstring>
#include <filesystem>
#include <fstream>

using namespace apeiron::platform;
using namespace apeiron::test;

// ---- Construction & Basic Mapping -----------------------------------------

TEST(MemoryMap, CreateNewFile) {
    TempFile tmp;

    MemoryMap mmap(MapOptions{
        .path = tmp.path(),
        .size = 4096,
        .access = MapAccess::ReadWrite,
        .create_if_missing = true,
    });

    EXPECT_TRUE(mmap.is_mapped());
    EXPECT_NE(mmap.data(), nullptr);
    EXPECT_EQ(mmap.size(), 4096u);
    EXPECT_TRUE(std::filesystem::exists(tmp.path()));
}

TEST(MemoryMap, OpenExistingFile) {
    TempFile tmp;

    // Create
    {
        MemoryMap mmap(MapOptions{
            .path = tmp.path(),
            .size = 8192,
        });
        auto* ptr = static_cast<char*>(mmap.data());
        std::memcpy(ptr, "HELLO", 5);
    }

    // Reopen
    {
        MemoryMap mmap(MapOptions{
            .path = tmp.path(),
            .size = 0,  // Use existing size
            .create_if_missing = false,
        });
        EXPECT_TRUE(mmap.is_mapped());
        EXPECT_EQ(mmap.size(), 8192u);

        auto* ptr = static_cast<const char*>(mmap.data());
        EXPECT_EQ(std::memcmp(ptr, "HELLO", 5), 0);
    }
}

TEST(MemoryMap, ReadWritePersistence) {
    TempFile tmp;
    constexpr std::size_t sz = 1024 * 1024; // 1 MiB

    // Write pattern
    {
        MemoryMap mmap(MapOptions{ .path = tmp.path(), .size = sz });
        auto* data = static_cast<uint32_t*>(mmap.data());
        for (std::size_t i = 0; i < sz / sizeof(uint32_t); ++i) {
            data[i] = static_cast<uint32_t>(i * 42);
        }
        mmap.flush();
    }

    // Read back
    {
        MemoryMap mmap(MapOptions{
            .path = tmp.path(),
            .size = 0,
            .access = MapAccess::ReadOnly,
            .create_if_missing = false,
        });
        auto* data = static_cast<const uint32_t*>(mmap.data());
        for (std::size_t i = 0; i < sz / sizeof(uint32_t); ++i) {
            ASSERT_EQ(data[i], static_cast<uint32_t>(i * 42))
                << "Mismatch at index " << i;
        }
    }
}

TEST(MemoryMap, EmptyPathThrows) {
    EXPECT_THROW(
        MemoryMap(MapOptions{ .path = "", .size = 4096 }),
        std::invalid_argument
    );
}

TEST(MemoryMap, ZeroSizeEmptyFileThrows) {
    TempFile tmp;
    // Create an empty file first
    { std::ofstream(tmp.path()); }

    EXPECT_THROW(
        MemoryMap(MapOptions{
            .path = tmp.path(),
            .size = 0,
            .create_if_missing = false,
        }),
        std::invalid_argument
    );
}

TEST(MemoryMap, MoveSemantics) {
    TempFile tmp;

    MemoryMap a(MapOptions{ .path = tmp.path(), .size = 4096 });
    EXPECT_TRUE(a.is_mapped());

    MemoryMap b = std::move(a);
    EXPECT_TRUE(b.is_mapped());
    EXPECT_FALSE(a.is_mapped()); // NOLINT: testing moved-from state

    MemoryMap c;
    c = std::move(b);
    EXPECT_TRUE(c.is_mapped());
    EXPECT_FALSE(b.is_mapped()); // NOLINT
}

TEST(MemoryMap, AsSpanTyped) {
    TempFile tmp;
    MemoryMap mmap(MapOptions{ .path = tmp.path(), .size = 4096 });

    auto span = mmap.as_span<float>(0, 64);
    EXPECT_EQ(span.size(), 64u);

    span[0] = 3.14f;
    span[63] = 2.71f;

    auto const_span = std::as_const(mmap).as_span<float>(0, 64);
    EXPECT_FLOAT_EQ(const_span[0], 3.14f);
    EXPECT_FLOAT_EQ(const_span[63], 2.71f);
}

TEST(MemoryMap, ExplicitClose) {
    TempFile tmp;

    MemoryMap mmap(MapOptions{ .path = tmp.path(), .size = 4096 });
    EXPECT_TRUE(mmap.is_mapped());

    mmap.close();
    EXPECT_FALSE(mmap.is_mapped());
    EXPECT_EQ(mmap.data(), nullptr);
    EXPECT_EQ(mmap.size(), 0u);

    // Double close is safe
    mmap.close();
}
