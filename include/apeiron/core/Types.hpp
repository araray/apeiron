// include/apeiron/core/Types.hpp
// ============================================================================
// Apeiron — Common Types & Constants
// ============================================================================
//
// Foundational type definitions used across the entire codebase.
// Follows the ECS naming conventions from the spec.
//
// ============================================================================

#pragma once

#include <cstddef>
#include <cstdint>
#include <limits>

namespace apeiron {

// ---- Fundamental ID types -------------------------------------------------

/// Unique identifier for an entity in the ECS. 64-bit to support large
/// corpora (billions of documents in theory).
using EntityId = uint64_t;

/// Sentinel value representing "no entity" / invalid ID.
inline constexpr EntityId kInvalidEntity = std::numeric_limits<EntityId>::max();

/// Identifies a registered component type within the ComponentRegistry.
using ComponentTypeId = uint32_t;

/// Sentinel for unregistered component type.
inline constexpr ComponentTypeId kInvalidComponentType = std::numeric_limits<ComponentTypeId>::max();

// ---- Arena constants ------------------------------------------------------

/// Magic bytes for the Hyper-Arena superblock: 'A', 'P', 'R', 'N'
inline constexpr uint32_t kArenaMagic = 0x4E525041; // "APRN" in little-endian

/// Current arena format version.
inline constexpr uint32_t kArenaVersion = 1;

/// Default alignment for component arrays (cache-line aligned).
inline constexpr std::size_t kCacheLineSize = 64;

/// Maximum number of component types that can be registered.
inline constexpr uint32_t kMaxComponentTypes = 256;

/// Maximum number of entities per arena (default; can be overridden in config).
inline constexpr uint64_t kDefaultEntityCapacity = 1'048'576; // 1M

// ---- Size helpers ---------------------------------------------------------

/// Round `n` up to the next multiple of `alignment`.
[[nodiscard]] constexpr std::size_t align_up(std::size_t n, std::size_t alignment) noexcept {
    return (n + alignment - 1) & ~(alignment - 1);
}

} // namespace apeiron
