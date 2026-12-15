// src/core/Superblock.cpp
// ============================================================================
// Apeiron — Superblock Implementation
// ============================================================================

#include "apeiron/core/Superblock.hpp"

#include <chrono>
#include <random>
#include <cstring>

namespace apeiron::core {

namespace {

/// FNV-1a (64-bit) parameters.
constexpr uint64_t kFnvOffsetBasis = 14695981039346656037ULL;
constexpr uint64_t kFnvPrime = 1099511628211ULL;

} // anonymous namespace

const char *validate_superblock(const Superblock &sb) noexcept {
  if (sb.magic != kArenaMagic) {
    return "Invalid magic bytes (expected 'APRN')";
  }
  if (sb.version < kArenaVersion || sb.version > kArenaVersionMax) {
    return "Unsupported arena version";
  }
  if (sb.entity_capacity == 0) {
    return "Entity capacity must be > 0";
  }
  if (sb.bitmask_offset < sizeof(Superblock)) {
    return "Bitmask offset overlaps superblock";
  }
  if (sb.registry_offset < sb.bitmask_offset + sb.bitmask_size) {
    return "Registry offset overlaps bitmask region";
  }
  if (sb.dense_arrays_offset < sb.registry_offset + sb.registry_size) {
    return "Dense arrays offset overlaps registry region";
  }
  if (sb.graph_offset < sb.dense_arrays_offset + sb.dense_arrays_size) {
    return "Graph region offset overlaps dense arrays region";
  }
  if (sb.blob_heap_offset < sb.graph_offset + sb.graph_size) {
    return "Blob heap offset overlaps graph region";
  }
  if (sb.blob_heap_used > sb.blob_heap_size) {
    return "Blob heap used exceeds capacity";
  }
  if (sb.edge_store_offset != 0 || sb.edge_store_capacity != 0) {
    if (sb.edge_store_offset < sb.graph_offset ||
        sb.edge_store_offset + sb.edge_store_capacity >
            sb.graph_offset + sb.graph_size) {
      return "Edge store lies outside the graph region";
    }
    if (sb.edge_store_used > sb.edge_store_capacity) {
      return "Edge store used exceeds capacity";
    }
    if (sb.edge_record_size == 0) {
      return "Edge store present but edge_record_size is zero";
    }
  }
  if (sb.backup_sb_offset != 0) {
    if (sb.backup_sb_offset % sizeof(Superblock) != 0) {
      return "Backup superblock offset is not page-aligned";
    }
    if (sb.backup_sb_offset < sb.blob_heap_offset) {
      return "Backup superblock overlaps a data region";
    }
  }
  return nullptr; // Valid
}

void init_superblock(Superblock &sb, uint64_t capacity,
                     std::size_t total_size) {
  // Zero the entire superblock first
  std::memset(&sb, 0, sizeof(Superblock));

  sb.magic = kArenaMagic;
  sb.version = kArenaVersion;
  assign_arena_id(sb);

  // Creation timestamp
  auto now = std::chrono::system_clock::now();
  sb.creation_timestamp = static_cast<uint64_t>(
      std::chrono::duration_cast<std::chrono::seconds>(now.time_since_epoch())
          .count());

  sb.entity_capacity = capacity;
  sb.entity_count = 0;
  sb.free_list_head = kInvalidEntity;

  // ---- Compute region layout ----
  // All offsets are aligned to kCacheLineSize (64 bytes).

  // Region 1: Entity bitmask — 1 bit per entity, packed into bytes.
  std::size_t offset = align_up(sizeof(Superblock), kCacheLineSize);
  std::size_t bitmask_bytes = align_up((capacity + 7) / 8, kCacheLineSize);
  sb.bitmask_offset = offset;
  sb.bitmask_size = bitmask_bytes;
  offset += bitmask_bytes;

  // Region 2: Component registry metadata.
  // Fixed-size table of kMaxComponentTypes entries.
  // Each entry: 64 bytes (component name, element size, array offset, etc.)
  std::size_t registry_bytes = align_up(
      static_cast<std::size_t>(kMaxComponentTypes) * 64, kCacheLineSize);
  sb.registry_offset = offset;
  sb.registry_size = registry_bytes;
  offset += registry_bytes;

  // Region 3: Dense component arrays.
  // We reserve a large chunk; individual arrays are sub-allocated from here.
  // Split: 50% dense arrays, 20% graph (HNSW), 30% blob heap.
  std::size_t remaining = (total_size > offset) ? (total_size - offset) : 0;
  std::size_t dense_size = align_up((remaining * 50) / 100, kCacheLineSize);
  std::size_t graph_size = align_up((remaining * 20) / 100, kCacheLineSize);
  std::size_t blob_size =
      align_up(remaining - dense_size - graph_size, kCacheLineSize);

  sb.dense_arrays_offset = offset;
  sb.dense_arrays_size = dense_size;
  offset += dense_size;

  // Region 4: Graph region (HNSW neighbor lists).
  sb.graph_offset = offset;
  sb.graph_size = graph_size;
  sb.graph_used = 0;
  offset += graph_size;

  // Region 5: Blob heap (append-only text storage).
  sb.blob_heap_offset = offset;
  sb.blob_heap_size = blob_size;
  sb.blob_heap_used = 0;

  // ---- Crash-safe backup page (T2-02) -----------------------------------
  // The blob heap is the last region and (for whole-MiB files) ends exactly
  // at the file end, so its final page doubles as the backup superblock.
  // Appends are capped one page short of it (HyperArena::blob_append).
  // Degenerate layouts without a full page of heap space stay legacy
  // (backup_sb_offset == 0 → plain msync, no copy-on-write).
  if (blob_size >= sizeof(Superblock)) {
    sb.backup_sb_offset =
        static_cast<uint64_t>(total_size) - sizeof(Superblock);
  }
}

uint64_t superblock_checksum(const Superblock &sb) noexcept {
  // The checksum field is treated as zero so the stored value can be
  // verified against the content it covers.
  Superblock snapshot = sb;
  snapshot.sb_checksum = 0;

  const auto *bytes =
      reinterpret_cast<const unsigned char *>(&snapshot);
  uint64_t hash = kFnvOffsetBasis;
  for (std::size_t i = 0; i < sizeof(Superblock); ++i) {
    hash = (hash ^ bytes[i]) * kFnvPrime;
  }
  return hash;
}

void assign_arena_id(Superblock &sb) {
  std::random_device rd;
  bool zero = true;
  while (zero) {
    for (std::size_t i = 0; i < sizeof(sb.arena_id); i += 4) {
      const uint32_t r = rd();
      std::memcpy(sb.arena_id + i, &r, 4);
    }
    for (uint8_t b : sb.arena_id) zero = zero && b == 0;
  }
}

std::string arena_id_hex(const Superblock &sb) {
  static constexpr char kHex[] = "0123456789abcdef";
  std::string out;
  bool zero = true;
  for (uint8_t b : sb.arena_id) {
    zero = zero && b == 0;
    out += kHex[b >> 4];
    out += kHex[b & 0xF];
  }
  return zero ? std::string{} : out;
}

} // namespace apeiron::core
