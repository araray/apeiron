// include/apeiron/systems/TopologyPersistence.hpp
// ============================================================================
// Apeiron — Topology Component Persistence
// ============================================================================
//
// Bridges the TDA/graph-analysis systems and the arena's persistent
// TopologyComponent column (see apeiron/components/Components.hpp):
//
//   - ensure_topology_component(): find or register the column. This is
//     called on the "arena create" (aprn init) and "arena open"
//     (ArenaSession::open) paths rather than from the HyperArena
//     constructor, so freshly-constructed arenas keep
//     registered_count() == 0 as the registry tests assert.
//   - persist_mapper_clusters(): MAPPER cluster ids (one Reeb id per
//     node; overlap nodes take the smallest Reeb id; noise nodes keep
//     their prior value).
//   - persist_communities(): Louvain community ids per node.
//   - persist_persistence(): per-entity dimension-0 persistence (merge
//     heights) from compute_dim0_merge_heights; infinite bars are
//     clamped to the largest finite height in the input so the stored
//     float stays finite.
//
// All writers are no-ops on read-only arenas (they return false without
// touching the mapping) and self-register the column otherwise. Values are
// keyed by graph/sample index and translated to arena entities through
// the caller-supplied NodeEntityFn; indices whose entity is invalid or
// out of capacity are skipped, and entities outside the value span keep
// their prior value.
//
// Thread safety: NOT thread-safe (writes into the shared mmap).
//
// ============================================================================

#pragma once

#include "apeiron/components/Components.hpp"
#include "apeiron/core/HyperArena.hpp"
#include "apeiron/core/Types.hpp"
#include "apeiron/systems/Mapper.hpp"

#include <cstdint>
#include <functional>
#include <optional>
#include <span>
#include <string_view>
#include <vector>

namespace apeiron::systems {

/// Registered name of the persisted topology column.
inline constexpr std::string_view kTopologyComponentName = "TopologyComponent";

/// Find the persisted TopologyComponent column, registering it when the
/// arena is writable and the column is absent.
///
/// @param arena  Arena to inspect/register in.
/// @returns      The component id (apeiron::ComponentTypeId), or
///                std::nullopt when the arena is read-only and
///                unregistered (or registration failed).
[[nodiscard]] std::optional<ComponentTypeId>
ensure_topology_component(core::HyperArena& arena);

/// Maps a graph node (or homology sample index) to the arena entity
/// that owns it. Return kInvalidEntity for "no entity".
using NodeEntityFn = std::function<EntityId(uint32_t node_id)>;

/// Persist Mapper cluster ids into TopologyComponent::cluster_id.
///
/// For each node with a non-empty node_to_reeb entry, the cluster id is
/// the smallest Reeb node id the node belongs to (overlap regions map to
/// several Reeb nodes); nodes with no entry (noise) keep their prior
/// value.
///
/// @returns true iff at least one entity was written.
bool persist_mapper_clusters(
    core::HyperArena& arena,
    const MapperResult& result,
    const NodeEntityFn& node_entity);

/// Persist Louvain community ids into TopologyComponent::community_id.
///
/// @param community_ids  Community id per node (span indexed by node).
/// @returns              true iff at least one entity was written.
bool persist_communities(
    core::HyperArena& arena,
    std::span<const uint32_t> community_ids,
    const NodeEntityFn& node_entity);

/// Persist per-entity persistence values into TopologyComponent::persistence.
///
/// Infinite heights (kInfiniteBar — the entity's component never
/// merged) are clamped to the largest finite height in the input (0 when
/// none), so the persisted float is always finite.
///
/// @param heights  Merge height per node (span indexed by node), as
///                produced by compute_dim0_merge_heights*.
/// @returns        true iff at least one entity was written.
bool persist_persistence(
    core::HyperArena& arena,
    std::span<const float> heights,
    const NodeEntityFn& node_entity);

} // namespace apeiron::systems
