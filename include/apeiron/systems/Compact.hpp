#pragma once
// ============================================================================
// Compact.hpp — repair gaps by compaction into a new arena (spec v1.1 ING-04,
// "Repair gaps": compact to a separate destination and emit an old-to-new
// map; T16).
//
// Deleting an entity that is not the highest live id leaves a gap, and an
// arena with gaps refuses LOAD. compact_arena() copies every live row, in
// ascending id order, into a NEW arena where the rows are dense (new id i
// is the i-th live row): its text, stored vector (never re-embedded),
// metadata, tags and notes. The derived index is rebuilt from that fixed
// row order and the seeded HNSW recipe; derived relations (HNSW,
// Physarum, Hallucinated) are recomputed or dropped, while curated ones
// (Manual, and Original input relations, which nothing can re-derive) are
// restored by identity through the map. The source is opened read-only
// and never changes; the destination must not exist.
//
// The destination's run records the source's last representation profile
// (producer, declared model, normalization), so it can be extended under
// the same encoder as the source.
// ============================================================================

#include "apeiron/core/Types.hpp"
#include "apeiron/systems/Ingest.hpp"

#include <cstdint>
#include <expected>
#include <filesystem>
#include <functional>
#include <string>
#include <vector>

namespace apeiron::systems {

/// One row of the old-to-new map, with the provenance the source's
/// lineage companion held for it (empty when it had none).
struct CompactRow {
    EntityId old_id = kInvalidEntity;
    EntityId new_id = kInvalidEntity;
    std::string passage;  ///< The source's passage key for this row
    std::string source;   ///< The source label it was cited from
};

struct CompactReport {
    std::vector<CompactRow> rows;           ///< Ascending old id
    uint64_t gaps = 0;                      ///< Dead ids below the source's highest live id
    uint64_t relations_restored = 0;        ///< Curated pairs restored (Manual, Original)
    uint64_t assertions_copied = 0;         ///< Ledger assertions carried over (GRA-04)
    /// Proposal sets left with the source (Part 10): they score the parent's
    /// evidence and name its entity ids, so the new arena starts without
    /// any; propose again over it.
    uint64_t proposal_sets_left = 0;
    uint64_t decisions_left = 0;            ///< Review decisions in those sets
    uint64_t relations_rederived = 0;       ///< Derived pairs left to the rebuild (HNSW, Physarum, Hallucinated)
    uint64_t tags_restored = 0;             ///< Rows whose tags were copied
    uint64_t notes_restored = 0;            ///< Notes copied, over all rows
    std::string producer;                   ///< The profile the destination recorded
    std::string model;
};

/// Compact `source` into the new arena `destination`. `config` supplies the
/// HNSW recipe (M, ef_construction, max_layers, seed, selection), graph_k
/// and threads; the dimension, metric and ef_search are the source's, and
/// chunking is disabled (each row stays one passage). Fails, leaving no
/// destination, when the destination exists, the source cannot be opened
/// or has no live rows, a live row has no vector, or any step fails.
[[nodiscard]] std::expected<CompactReport, std::string>
compact_arena(const std::filesystem::path& source, const std::filesystem::path& destination,
              IngestConfig config);

/// `<destination>.map.jsonl`: one JSON object per row, ascending old id.
[[nodiscard]] std::filesystem::path compact_map_path(const std::filesystem::path& destination);

/// The companion files written beside a compacted arena: lineage,
/// provenance log, id map, assertion ledger and proposals.
[[nodiscard]] std::vector<std::filesystem::path> companion_paths(const std::filesystem::path& arena);

/// Test hook: called with the staged arena once it is complete, before it
/// and its companions take their names (a process that dies there must
/// leave no arena at the destination).
inline std::function<void(const std::filesystem::path&)> compact_stage_hook;

}  // namespace apeiron::systems
