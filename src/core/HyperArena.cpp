// src/core/HyperArena.cpp
// ============================================================================
// Apeiron — HyperArena Implementation
// ============================================================================

#include "apeiron/core/HyperArena.hpp"

#include <cstring>
#include <stdexcept>

namespace apeiron::core {

HyperArena::HyperArena(const ArenaOptions& opts) {
    // Compute total file size in bytes
    std::size_t total_size = opts.size_mb * 1024ULL * 1024ULL;

    // Minimum viable size: superblock + bitmask + registry + some dense + some blob
    std::size_t min_size = sizeof(Superblock) + align_up((opts.entity_capacity + 7) / 8, kCacheLineSize)
                         + static_cast<std::size_t>(kMaxComponentTypes) * 64
                         + kCacheLineSize * 2; // At least a little dense + blob space
    if (total_size < min_size) {
        throw std::invalid_argument(
            "Arena size too small: need at least " + std::to_string(min_size / (1024 * 1024) + 1)
            + " MiB for " + std::to_string(opts.entity_capacity) + " entities");
    }

    // Open or create the memory-mapped file
    platform::MapOptions map_opts{
        .path = opts.path,
        .size = total_size,
        .access = opts.read_only ? platform::MapAccess::ReadOnly : platform::MapAccess::ReadWrite,
        .create_if_missing = opts.create_if_missing,
    };
    mmap_ = platform::MemoryMap(map_opts);

    auto* base = static_cast<std::byte*>(mmap_.data());

    // ---- Superblock ----
    sb_ = reinterpret_cast<Superblock*>(base);

    bool is_new = (sb_->magic != kArenaMagic);

    if (is_new && !opts.create_if_missing) {
        // File exists but has no valid superblock, and we were told not to create.
        throw std::runtime_error("Invalid arena file: missing or corrupt superblock");
    }

    if (is_new) {
        // Fresh file: initialize the superblock.
        init_superblock(*sb_, opts.entity_capacity, total_size);
    } else {
        // Existing file: validate.
        const char* err = validate_superblock(*sb_);
        if (err) {
            throw std::runtime_error(
                std::string("Invalid arena file: ") + err);
        }
    }

    // ---- Wire up sub-systems ----

    // Bitmask region
    auto* bitmask_ptr = reinterpret_cast<uint8_t*>(base + sb_->bitmask_offset);

    if (is_new) {
        // Zero the bitmask (all entities dead)
        std::memset(bitmask_ptr, 0, static_cast<std::size_t>(sb_->bitmask_size));
    }

    entities_ = std::make_unique<EntityManager>(sb_, bitmask_ptr, sb_->entity_capacity);

    // Registry + dense arrays
    auto* registry_ptr = base + sb_->registry_offset;
    auto* dense_ptr    = base + sb_->dense_arrays_offset;

    if (is_new) {
        // Zero the registry metadata
        std::memset(registry_ptr, 0, static_cast<std::size_t>(sb_->registry_size));
    }

    components_ = std::make_unique<ComponentRegistry>(
        registry_ptr,
        dense_ptr,
        static_cast<std::size_t>(sb_->dense_arrays_size),
        sb_->entity_capacity
    );

    // Blob heap
    blob_base_ = base + sb_->blob_heap_offset;

    // Graph region (HNSW + adjacency)
    graph_base_ = base + sb_->graph_offset;
}

// ---- Blob heap ------------------------------------------------------------

std::optional<uint64_t> HyperArena::blob_append(std::span<const std::byte> data) {
    if (data.empty()) {
        return std::nullopt;
    }

    uint64_t needed = data.size();
    if (sb_->blob_heap_used + needed > sb_->blob_heap_size) {
        return std::nullopt; // Heap full
    }

    uint64_t offset = sb_->blob_heap_used;
    std::memcpy(blob_base_ + offset, data.data(), data.size());
    sb_->blob_heap_used += needed;

    return offset;
}

std::optional<uint64_t> HyperArena::blob_append(std::string_view text) {
    auto bytes = std::as_bytes(std::span{text.data(), text.size()});
    return blob_append(bytes);
}

std::span<const std::byte> HyperArena::blob_read(uint64_t offset, uint32_t length) const {
    if (offset + length > sb_->blob_heap_used) {
        return {}; // Out of bounds
    }
    return { blob_base_ + offset, length };
}

std::string_view HyperArena::blob_read_string(uint64_t offset, uint32_t length) const {
    if (offset + length > sb_->blob_heap_used) {
        return {};
    }
    return { reinterpret_cast<const char*>(blob_base_ + offset), length };
}

} // namespace apeiron::core
