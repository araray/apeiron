// include/apeiron/core/Types.hpp
// ============================================================================
// Apeiron — Core Type Definitions
// ============================================================================
//
// Fundamental types, constants, and utility functions used throughout the
// Apeiron codebase.  This header is intentionally lightweight (no heavy
// includes) so it can be pulled in from any translation unit.
//
// v0.9.0 — Added TextOffsetEntry (previously duplicated in main.cpp ×2
//           and Ingest.cpp ×1).
// ============================================================================

#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <span>
#include <vector>

namespace apeiron {

// ---------------------------------------------------------------------------
// Entity & Component identifiers
// ---------------------------------------------------------------------------

/// Unique entity identifier (64-bit to support large arenas).
using EntityId = uint64_t;

/// Sentinel value indicating an invalid / unassigned entity.
inline constexpr EntityId kInvalidEntity = std::numeric_limits<EntityId>::max();

/// Component-type identifier used by ComponentRegistry.
using ComponentTypeId = uint32_t;

/// Sentinel for invalid component type.
inline constexpr ComponentTypeId kInvalidComponentType = std::numeric_limits<ComponentTypeId>::max();

// ---------------------------------------------------------------------------
// Arena constants
// ---------------------------------------------------------------------------

/// Magic bytes stored in the Superblock header ('APRN' as little-endian u32).
inline constexpr uint32_t kArenaMagic = 0x4E525041;

/// Arena format version a file is created with, and the version of any
/// file whose edge store holds no symmetric records.
inline constexpr uint32_t kArenaVersion = 1;

/// Version stamped on a file whose edge store holds symmetric records
/// (EdgeStore::kSymmetricBit, spec GRA-01). Builds before those records
/// accept only version 1, so they refuse such a file instead of loading
/// one arc per pair (spec STO-04: a version gate until every old reader
/// can honor the encoding; conformance review 7fea3c6, finding 04).
inline constexpr uint32_t kArenaVersionSymmetricEdges = 2;

/// Version stamped by every edge store save since the image offset and
/// digest (Superblock::edge_store_image and edge_store_digest, review
/// 6ae6cee finding 2.4). Builds before them read the records from the
/// start of the store and would leave a stale digest after their own
/// save, so they refuse such a file instead.
inline constexpr uint32_t kArenaVersionEdgeImage = 3;

/// Highest arena version this build reads.
inline constexpr uint32_t kArenaVersionMax = kArenaVersionEdgeImage;

/// Typical CPU cache-line size used for alignment hints.
inline constexpr std::size_t kCacheLineSize = 64;

/// Maximum number of distinct component types a single arena supports.
inline constexpr uint32_t kMaxComponentTypes = 256;

/// Default maximum entity capacity for newly created arenas.
inline constexpr uint64_t kDefaultEntityCapacity = 1'048'576;

// ---------------------------------------------------------------------------
// Text offset table entry (arena blob layout)
// ---------------------------------------------------------------------------
//
// The ingestion pipeline stores document chunks in the blob heap and writes
// a contiguous array of TextOffsetEntry records so that text can be retrieved
// by node ID at query / TUI time.
//
// Memory layout: 16 bytes, naturally aligned.
//
//   [  offset : uint64_t ]  — byte offset *relative* to the text blob base
//   [  length : uint32_t ]  — byte length of the stored UTF-8 text
//   [  _pad   : uint32_t ]  — reserved / padding (must be 0)
//
// This struct used to be defined in three anonymous-namespace copies (two in
// main.cpp and one in Ingest.cpp).  Centralising it here prevents drift and
// enables reuse by the C API and Python bindings.
// ---------------------------------------------------------------------------

struct TextOffsetEntry {
    uint64_t offset;    ///< Relative byte offset within the text blob region.
    uint32_t length;    ///< Length of the text chunk in bytes.
    uint32_t _pad;      ///< Reserved — must be zero.
};
static_assert(sizeof(TextOffsetEntry) == 16,
              "TextOffsetEntry must be exactly 16 bytes for arena compatibility");
static_assert(alignof(TextOffsetEntry) <= 8,
              "TextOffsetEntry alignment must not exceed 8");

/// The first `count` entries of a persisted text offset table, copied out of
/// `bytes` (fewer when `bytes` is short). The table lives in the blob heap
/// after variable-length text, so its bytes have no alignment: reading them
/// through a `const TextOffsetEntry*` is undefined behaviour, and the copy
/// also outlives a later remap of the arena.
[[nodiscard]] inline std::vector<TextOffsetEntry> copy_text_offsets(std::span<const std::byte> bytes,
                                                                    std::size_t count) {
    std::vector<TextOffsetEntry> out(std::min(count, bytes.size() / sizeof(TextOffsetEntry)));
    if (!out.empty()) std::memcpy(out.data(), bytes.data(), out.size() * sizeof(TextOffsetEntry));
    return out;
}

// ---------------------------------------------------------------------------
// Utility
// ---------------------------------------------------------------------------

/// Round `n` up to the next multiple of `alignment` (must be power-of-2).
[[nodiscard]] constexpr std::size_t align_up(std::size_t n, std::size_t alignment) noexcept {
    return (n + alignment - 1) & ~(alignment - 1);
}

}  // namespace apeiron
