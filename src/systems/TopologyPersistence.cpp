// src/systems/TopologyPersistence.cpp
// ============================================================================
// Apeiron — Topology Component Persistence Implementation
// ============================================================================
//
// The writers share one prologue: resolve the TopologyComponent column on a
// writable arena (self-registering on first use), fetch the entity capacity,
// then walk the value span. ComponentRegistry::get() does not bounds-check
// the entity id, so the capacity guard here is what keeps out-of-capacity
// indices from touching memory past the column array.
//
// ============================================================================

#include "apeiron/systems/TopologyPersistence.hpp"
#include "apeiron/systems/PersistentHomology.hpp"

#include <algorithm>

namespace apeiron::systems {

namespace {

/// Resolve the TopologyComponent column for writing: std::nullopt on
/// read-only arenas, ensured (self-registered) otherwise.
std::optional<ComponentTypeId> writable_topology_component(core::HyperArena& arena)
{
    if (arena.read_only()) {
        return std::nullopt;
    }
    return ensure_topology_component(arena);
}

} // namespace

std::optional<ComponentTypeId> ensure_topology_component(core::HyperArena& arena)
{
    if (auto found = arena.components().find(kTopologyComponentName)) {
        return found;
    }
    if (arena.read_only()) {
        return std::nullopt;
    }
    return arena.components().register_component<components::TopologyComponent>(
        kTopologyComponentName);
}

bool persist_mapper_clusters(
    core::HyperArena& arena,
    const MapperResult& result,
    const NodeEntityFn& node_entity)
{
    const auto comp = writable_topology_component(arena);
    if (!comp) {
        return false;
    }
    auto& reg = arena.components();
    const auto capacity = arena.entities().capacity();
    bool wrote = false;
    for (uint32_t node = 0; node < static_cast<uint32_t>(result.node_to_reeb.size()); ++node) {
        const auto& reeb = result.node_to_reeb[node];
        if (reeb.empty()) {
            continue; // noise node: keep the prior value
        }
        const EntityId eid = node_entity(node);
        if (eid == kInvalidEntity || eid >= capacity) {
            continue;
        }
        const auto smallest = std::min_element(reeb.begin(), reeb.end());
        if (auto* tc = reg.get<components::TopologyComponent>(*comp, eid)) {
            tc->cluster_id = *smallest;
            wrote = true;
        }
    }
    return wrote;
}

bool persist_communities(
    core::HyperArena& arena,
    std::span<const uint32_t> community_ids,
    const NodeEntityFn& node_entity)
{
    const auto comp = writable_topology_component(arena);
    if (!comp) {
        return false;
    }
    auto& reg = arena.components();
    const auto capacity = arena.entities().capacity();
    bool wrote = false;
    for (uint32_t node = 0; node < static_cast<uint32_t>(community_ids.size()); ++node) {
        const EntityId eid = node_entity(node);
        if (eid == kInvalidEntity || eid >= capacity) {
            continue;
        }
        if (auto* tc = reg.get<components::TopologyComponent>(*comp, eid)) {
            tc->community_id = community_ids[node];
            wrote = true;
        }
    }
    return wrote;
}

bool persist_persistence(
    core::HyperArena& arena,
    std::span<const float> heights,
    const NodeEntityFn& node_entity)
{
    const auto comp = writable_topology_component(arena);
    if (!comp) {
        return false;
    }
    auto& reg = arena.components();
    const auto capacity = arena.entities().capacity();

    // Clamp target for infinite bars: the largest finite height (0 if none).
    bool has_finite = false;
    float max_finite = 0.0f;
    for (const float height : heights) {
        if (height != kInfiniteBar) {
            max_finite = has_finite ? std::max(max_finite, height) : height;
            has_finite = true;
        }
    }

    bool wrote = false;
    for (uint32_t node = 0; node < static_cast<uint32_t>(heights.size()); ++node) {
        const EntityId eid = node_entity(node);
        if (eid == kInvalidEntity || eid >= capacity) {
            continue;
        }
        const float value = heights[node] == kInfiniteBar ? max_finite : heights[node];
        if (auto* tc = reg.get<components::TopologyComponent>(*comp, eid)) {
            tc->persistence = value;
            wrote = true;
        }
    }
    return wrote;
}

} // namespace apeiron::systems
