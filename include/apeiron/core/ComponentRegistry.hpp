// include/apeiron/core/ComponentRegistry.hpp
// ============================================================================
// Apeiron — Component Registry
// ============================================================================
//
// Manages the registration and access of typed component arrays (SoA columns)
// within the Hyper-Arena's dense arrays region.
//
// Each component type is:
//   - A fixed-size, trivially-copyable POD struct (e.g., VectorComponent).
//   - Stored as a contiguous array of `entity_capacity` elements.
//   - Indexed directly by EntityId.
//
// The registry metadata is persisted in the arena's registry region so
// that re-opening an existing arena file rediscovers all component types.
//
// On-disk registry entry layout (64 bytes each):
//   [0..31]   Name (null-terminated, max 31 chars + null)
//   [32..35]  Element size in bytes (uint32_t)
//   [36..39]  Element alignment (uint32_t)
//   [40..47]  Byte offset within dense arrays region (uint64_t)
//   [48..55]  Total array size in bytes (uint64_t)
//   [56..59]  Flags (uint32_t): bit 0 = registered
//   [60..63]  Reserved (uint32_t)
//
// ============================================================================

#pragma once

#include "apeiron/core/Types.hpp"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <string_view>

namespace apeiron::core {

/// On-disk metadata for a single component type.
/// Stored in the arena's registry region.
struct alignas(64) ComponentMeta {
    char     name[32];          ///< Null-terminated component name
    uint32_t element_size;      ///< sizeof(ComponentType)
    uint32_t element_alignment; ///< alignof(ComponentType)
    uint64_t array_offset;      ///< Offset from start of dense arrays region
    uint64_t array_size;        ///< Total bytes for this array (element_size * capacity)
    uint32_t flags;             ///< Bit 0: registered
    uint32_t reserved;
};

static_assert(sizeof(ComponentMeta) == 64, "ComponentMeta must be 64 bytes");

/// Flag bits for ComponentMeta::flags.
enum ComponentFlags : uint32_t {
    kComponentRegistered = 1u << 0,
};

/// Manages registration and access to component arrays in the arena.
///
/// This class operates on raw pointers into the memory-mapped file.
/// It does NOT own memory.
class ComponentRegistry {
public:
    /// Construct from arena pointers.
    ///
    /// @param registry_base  Pointer to the start of the registry region.
    /// @param dense_base     Pointer to the start of the dense arrays region.
    /// @param dense_capacity Total bytes available in the dense arrays region.
    /// @param entity_capacity Maximum number of entities (for array sizing).
    ComponentRegistry(
        void*       registry_base,
        void*       dense_base,
        std::size_t dense_capacity,
        uint64_t    entity_capacity
    ) noexcept;

    // -- Registration -------------------------------------------------------

    /// Register a new component type.
    ///
    /// If a component with the same name already exists AND has matching
    /// element_size/alignment, returns its existing ID (idempotent).
    /// If it exists with different size/alignment, returns std::nullopt (conflict).
    ///
    /// @param name           Human-readable name (max 31 chars, e.g. "VectorComponent").
    /// @param element_size   sizeof(T) for the component struct.
    /// @param element_align  alignof(T) for the component struct.
    /// @returns The assigned ComponentTypeId, or std::nullopt on failure.
    [[nodiscard]] std::optional<ComponentTypeId> register_component(
        std::string_view name,
        uint32_t element_size,
        uint32_t element_align
    );

    /// Convenience template: register by type.
    template <typename T>
    [[nodiscard]] std::optional<ComponentTypeId> register_component(std::string_view name) {
        static_assert(std::is_trivially_copyable_v<T>,
                      "Components must be trivially copyable (POD)");
        return register_component(name, static_cast<uint32_t>(sizeof(T)),
                                        static_cast<uint32_t>(alignof(T)));
    }

    // -- Lookup -------------------------------------------------------------

    /// Find a registered component by name.
    [[nodiscard]] std::optional<ComponentTypeId> find(std::string_view name) const;

    /// Get metadata for a registered component.
    [[nodiscard]] const ComponentMeta* meta(ComponentTypeId id) const;

    /// Number of registered component types.
    [[nodiscard]] uint32_t registered_count() const noexcept { return registered_count_; }

    /// Recount registered types and the dense high-water mark from the
    /// registry bytes (after they were restored in place).
    void resync() noexcept;

    /// What is wrong with the registered entries read from the file, or
    /// empty: a name without a terminator, elements of size 0, fewer
    /// elements than entities, or an array outside the dense region.
    /// An arena whose registry has a problem is refused when it opens.
    [[nodiscard]] std::string problem() const;

    // -- Data Access --------------------------------------------------------

    /// Get a raw pointer to the start of a component's array.
    /// @returns nullptr if the component ID is invalid.
    [[nodiscard]] void* array_ptr(ComponentTypeId id);
    [[nodiscard]] const void* array_ptr(ComponentTypeId id) const;

    /// Get a typed pointer to a specific entity's component data.
    /// @pre id is a valid ComponentTypeId and entity < entity_capacity.
    template <typename T>
    [[nodiscard]] T* get(ComponentTypeId comp_id, EntityId entity) {
        auto* base = static_cast<std::byte*>(array_ptr(comp_id));
        if (!base) return nullptr;
        return reinterpret_cast<T*>(base + static_cast<std::size_t>(entity) * sizeof(T));
    }

    template <typename T>
    [[nodiscard]] const T* get(ComponentTypeId comp_id, EntityId entity) const {
        auto* base = static_cast<const std::byte*>(array_ptr(comp_id));
        if (!base) return nullptr;
        return reinterpret_cast<const T*>(base + static_cast<std::size_t>(entity) * sizeof(T));
    }

    /// Get a span over the entire component array for bulk operations.
    template <typename T>
    [[nodiscard]] std::span<T> array_span(ComponentTypeId comp_id) {
        auto* base = static_cast<T*>(array_ptr(comp_id));
        if (!base) return {};
        return { base, static_cast<std::size_t>(entity_capacity_) };
    }

    template <typename T>
    [[nodiscard]] std::span<const T> array_span(ComponentTypeId comp_id) const {
        auto* base = static_cast<const T*>(array_ptr(comp_id));
        if (!base) return {};
        return { base, static_cast<std::size_t>(entity_capacity_) };
    }

    /// Set by HyperArena on a read-only mapping: a registration that would
    /// write throws std::runtime_error (finding an existing one still works).
    void set_read_only(bool ro) noexcept { read_only_ = ro; }

private:
    bool read_only_ = false;
    ComponentMeta* registry_;         ///< Array of kMaxComponentTypes entries
    std::byte*     dense_base_;       ///< Start of dense arrays region
    std::size_t    dense_capacity_;   ///< Total bytes in dense arrays region
    uint64_t       entity_capacity_;  ///< Max entities
    uint32_t       registered_count_; ///< Count of registered types
    std::size_t    dense_used_;       ///< Bytes allocated in dense region
};

} // namespace apeiron::core
