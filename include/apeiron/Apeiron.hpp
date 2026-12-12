// include/apeiron/Apeiron.hpp
// ============================================================================
// Apeiron — Umbrella Header
// ============================================================================
//
// Include this single header to access all public Apeiron types.
//
// ============================================================================

#pragma once

// Platform
#include "apeiron/platform/MemoryMap.hpp"

// Core
#include "apeiron/core/Types.hpp"
#include "apeiron/core/Superblock.hpp"
#include "apeiron/core/EntityManager.hpp"
#include "apeiron/core/ComponentRegistry.hpp"
#include "apeiron/core/HyperArena.hpp"
#include "apeiron/core/SimdVec.hpp"
#include "apeiron/core/HNSWIndex.hpp"
#include "apeiron/core/Graph.hpp"
#include "apeiron/core/EdgeStore.hpp"
// Tier-3 (viz spec): snapshot interchange + evolution event log.
// apeiron::core::GraphSnapshot is the viz struct; the unrelated
// apeiron::systems::GraphSnapshot (PluginManager.hpp) stays as-is.
#include "apeiron/core/GraphSnapshot.hpp"
#include "apeiron/core/EventLog.hpp"

// Components
#include "apeiron/components/Components.hpp"

// Systems (Phase 2: Dynamics)
#include "apeiron/systems/PhysarumSolver.hpp"
#include "apeiron/systems/CannistraciHebb.hpp"
#include "apeiron/systems/AutomataRunner.hpp"
#include "apeiron/systems/DBSCAN.hpp"
#include "apeiron/systems/Mapper.hpp"
#include "apeiron/systems/PersistentHomology.hpp"
#include "apeiron/systems/Louvain.hpp"
#include "apeiron/systems/TopologyPersistence.hpp"
#include "apeiron/systems/SheafConsistency.hpp"
#include "apeiron/systems/Ingest.hpp"
#include "apeiron/systems/PluginManager.hpp"
#include "apeiron/systems/Curation.hpp"

// UI (Phase 3: Experience)
#include "apeiron/ui/BrailleCanvas.hpp"
#include "apeiron/ui/ForceLayout.hpp"
#include "apeiron/ui/GraphRender.hpp"
#include "apeiron/ui/TuiApp.hpp"
#include "apeiron/ui/Shell.hpp"

// Viz (Tier-3: Apeiron-Viz groundwork) — ImGui-free camera geometry, safe in
// every build (viz spec §4.1.3). The SDL3/ImGui-bound renderer/engine/theme
// headers are intentionally NOT umbrella'd: they need the APEIRON_BUILD_VIZ
// toolchain and are included directly by that layer's sources.
#include "apeiron/viz/Camera2D.hpp"

// IPC (Tier-3, viz spec §6) — the engine<->viz wire layer: transport
// interface, message codecs, framing and the [ipc] config block. GUI-free
// and msgpack-free at the header level, safe in every build.
#include "apeiron/ipc/Connection.hpp"
#include "apeiron/ipc/Protocol.hpp"
#include "apeiron/ipc/IpcConfig.hpp"

// Query Language (Phase 4: Interface)
#include "apeiron/query/Token.hpp"
#include "apeiron/query/Lexer.hpp"
#include "apeiron/query/AST.hpp"
#include "apeiron/query/Parser.hpp"
#include "apeiron/query/Executor.hpp"

// Util (T2-12: machine-readable output, T2-19: monoidal aggregation)
#include "apeiron/util/Json.hpp"
#include "apeiron/util/Monoid.hpp"

// Session (v0.9.0) — depends on the core, systems and query headers above
#include "apeiron/ArenaSession.hpp"
