// include/apeiron/systems/Migrate.hpp
// ============================================================================
// Apeiron — migrate a format 1 arena to format 2 without guessing (spec v1.1
// Part 05 "Migration without guessing")
// ============================================================================
//
// `aprn migrate OLD --out NEW [--dry-run]`:
//
//   1. Inspect the old arena, read-only: live rows, index coverage, vectors,
//      text associations (rows with and without text; for rows with a
//      recorded lineage, the recorded interval against the text), model
//      evidence (the recorded model, or `legacy_unknown`) and the fields
//      format 2 cannot hold yet.
//   2. Build the format 2 image with the export (systems::export_v2); a dry
//      run builds and verifies it in memory and stops there.
//   3. Reopen the written file alone — no sidecar beside it — verify it in
//      full and compare it with the old arena, row by row by the stable
//      key (the source entity in each row's evidence): every live row
//      exactly once, the raw text digest, the vector bytes, and the exact
//      top-k neighbours of sampled rows under the profile's metric.
//   4. Any difference removes the new file and fails the migration. The old
//      file is never changed.
//
// Rows recovered from source truth (--recover) are compared against the
// ledger's text digest instead of the arena's.
// ============================================================================

#pragma once

#include "apeiron/systems/ExportV2.hpp"

#include <cstdint>
#include <expected>
#include <filesystem>
#include <functional>
#include <string>
#include <vector>

namespace apeiron::systems {

struct MigrateOptions {
    bool dry_run = false;
    bool check_source = false;
    bool recover = false;
    /// Full fidelity: refuse (no file, a problem per section) when the
    /// source holds curated state that format 2 does not carry. Derived
    /// relations are not curated: a rebuild derives them again.
    bool strict = false;
    std::size_t top_k = 10;     ///< Neighbours compared per sampled row
    std::size_t queries = 64;   ///< Rows sampled for the top-k comparison (evenly spaced)
    /// Called between publishing and reopening (fault injection for tests:
    /// a file damaged at that boundary must fail the migration).
    std::function<void(const std::filesystem::path&)> after_write{};
};

struct MigrateReport {
    // Inspection (both modes).
    uint64_t live_rows = 0;
    uint64_t index_nodes = 0;
    uint64_t rows_with_text = 0;
    uint64_t rows_without_text = 0;
    uint64_t intervals_checked = 0;    ///< Rows whose recorded [begin, end) was compared with their text length
    uint64_t intervals_mismatched = 0;
    std::vector<std::string> unavailable;  ///< Fields format 2 cannot hold yet, with counts
    ExportV2Report exported;           ///< Identity, profile, model, omissions, source truth
    // Comparison (written migrations only).
    bool compared = false;
    uint64_t rows_compared = 0;
    uint64_t text_mismatches = 0;
    uint64_t vector_mismatches = 0;
    uint64_t topk_queries = 0;
    uint64_t topk_mismatches = 0;
    std::vector<std::string> problems;  ///< The first differences found (at most 20)
    [[nodiscard]] bool ok() const noexcept { return problems.empty(); }
};

/// Migrate `source` to `destination`. Errors (no report) when the export
/// itself fails; a report with problems() when the comparison fails, in
/// which case the destination has been removed.
[[nodiscard]] std::expected<MigrateReport, std::string>
migrate_v2(const std::filesystem::path& source, const std::filesystem::path& destination,
           const MigrateOptions& options = {});

/// What a format 2 file carries from a format 1 arena, what it omits, and
/// which omissions --strict refuses. Each entry is a stable section name.
struct MigrateCapabilities {
    std::vector<std::string> carries;
    std::vector<std::string> omits;
    std::vector<std::string> strict_refuses;
};
[[nodiscard]] const MigrateCapabilities& migrate_capabilities();

/// The report as one JSON object (aprn.migrate/1).
[[nodiscard]] std::string migrate_json(const MigrateReport& r, const std::string& source,
                                       const std::string& destination, bool dry_run, bool strict = false);

} // namespace apeiron::systems
