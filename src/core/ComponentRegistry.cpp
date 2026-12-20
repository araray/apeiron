// src/core/ComponentRegistry.cpp
// ============================================================================
// Apeiron — Component Registry Implementation
// ============================================================================

#include "apeiron/core/ComponentRegistry.hpp"

#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <string>

namespace apeiron::core {

ComponentRegistry::ComponentRegistry(void *registry_base, void *dense_base,
                                     std::size_t dense_capacity,
                                     uint64_t entity_capacity) noexcept
    : registry_(static_cast<ComponentMeta *>(registry_base)),
      dense_base_(static_cast<std::byte *>(dense_base)),
      dense_capacity_(dense_capacity), entity_capacity_(entity_capacity),
      registered_count_(0), dense_used_(0) {
  resync();
}

void ComponentRegistry::resync() noexcept {
  registered_count_ = 0;
  dense_used_ = 0;
  // Count already-registered components (from a reopened file).
  for (uint32_t i = 0; i < kMaxComponentTypes; ++i) {
    if (registry_[i].flags & kComponentRegistered) {
      ++registered_count_;
      // Track dense_used_ to the end of the last known array.
      std::size_t end = static_cast<std::size_t>(registry_[i].array_offset) +
                        static_cast<std::size_t>(registry_[i].array_size);
      if (end > dense_used_) {
        dense_used_ = end;
      }
    }
  }
}

std::string ComponentRegistry::problem() const {
  for (uint32_t i = 0; i < kMaxComponentTypes; ++i) {
    const ComponentMeta &m = registry_[i];
    if (!(m.flags & kComponentRegistered)) continue;
    const std::string at = "entry " + std::to_string(i);
    const auto* end = static_cast<const char*>(std::memchr(m.name, '\0', sizeof m.name));
    if (end == nullptr) return at + " has a name with no terminator";
    if (end == m.name) return at + " has an empty name";
    const std::string name(m.name, end);
    if (m.element_size == 0) return at + " (" + name + ") has elements of size 0";
    // Accessors index the array by entity id up to the capacity.
    if (m.array_size / m.element_size < entity_capacity_)
      return at + " (" + name + ") holds " + std::to_string(m.array_size / m.element_size) +
             " elements for " + std::to_string(entity_capacity_) + " entities";
    if (m.array_offset > dense_capacity_ || m.array_size > dense_capacity_ - m.array_offset)
      return at + " (" + name + ") lies outside the dense arrays region";
  }
  return {};
}

// ---- Registration ---------------------------------------------------------

std::optional<ComponentTypeId> ComponentRegistry::register_component(
    std::string_view name, uint32_t element_size, uint32_t element_align) {
  if (name.empty() || name.size() > 31) {
    return std::nullopt; // Name too long or empty
  }
  if (element_size == 0) {
    return std::nullopt;
  }
  // align_up assumes a power of two; another alignment placed arrays wrongly.
  if (element_align == 0 || (element_align & (element_align - 1)) != 0) {
    return std::nullopt;
  }

  // Check for existing registration with the same name.
  for (uint32_t i = 0; i < kMaxComponentTypes; ++i) {
    if ((registry_[i].flags & kComponentRegistered) &&
        std::string_view(registry_[i].name) == name) {
      // Idempotent: same name + same size/alignment → return existing ID.
      if (registry_[i].element_size == element_size &&
          registry_[i].element_alignment == element_align) {
        return i;
      }
      // Conflict: same name, different layout.
      return std::nullopt;
    }
  }

  // Find a free slot.
  uint32_t slot = kInvalidComponentType;
  for (uint32_t i = 0; i < kMaxComponentTypes; ++i) {
    if (!(registry_[i].flags & kComponentRegistered)) {
      slot = i;
      break;
    }
  }
  if (slot == kInvalidComponentType) {
    return std::nullopt; // Registry full
  }
  if (read_only_) throw std::runtime_error("ComponentRegistry::register_component: arena is read-only");
  // element_size * entity_capacity could pass 2^64 and wrap below the room.
  if (entity_capacity_ != 0 && element_size > dense_capacity_ / entity_capacity_) {
    return std::nullopt;
  }

  // Compute the array allocation within the dense region.
  // Align the start offset to the component's alignment requirement.
  std::size_t align = std::max(static_cast<std::size_t>(element_align),
                               static_cast<std::size_t>(kCacheLineSize));
  std::size_t offset = align_up(dense_used_, align);
  std::size_t array_bytes = static_cast<std::size_t>(element_size) *
                            static_cast<std::size_t>(entity_capacity_);
  std::size_t total = offset + array_bytes;

  if (total > dense_capacity_) {
    return std::nullopt; // Not enough space in dense region
  }

  // Fill the registry entry.
  auto &meta = registry_[slot];
  std::memset(&meta, 0, sizeof(ComponentMeta));
  std::memcpy(meta.name, name.data(), name.size());
  meta.name[name.size()] = '\0';
  meta.element_size = element_size;
  meta.element_alignment = element_align;
  meta.array_offset = static_cast<uint64_t>(offset);
  meta.array_size = static_cast<uint64_t>(array_bytes);
  meta.flags = kComponentRegistered;

  dense_used_ = total;
  ++registered_count_;

  return slot;
}

// ---- Lookup ---------------------------------------------------------------

std::optional<ComponentTypeId>
ComponentRegistry::find(std::string_view name) const {
  for (uint32_t i = 0; i < kMaxComponentTypes; ++i) {
    if ((registry_[i].flags & kComponentRegistered) &&
        std::string_view(registry_[i].name) == name) {
      return i;
    }
  }
  return std::nullopt;
}

const ComponentMeta *ComponentRegistry::meta(ComponentTypeId id) const {
  if (id >= kMaxComponentTypes ||
      !(registry_[id].flags & kComponentRegistered)) {
    return nullptr;
  }
  return &registry_[id];
}

// ---- Data Access ----------------------------------------------------------

void *ComponentRegistry::array_ptr(ComponentTypeId id) {
  const auto *m = meta(id);
  if (!m)
    return nullptr;
  return dense_base_ + m->array_offset;
}

const void *ComponentRegistry::array_ptr(ComponentTypeId id) const {
  const auto *m = meta(id);
  if (!m)
    return nullptr;
  return dense_base_ + m->array_offset;
}

} // namespace apeiron::core
