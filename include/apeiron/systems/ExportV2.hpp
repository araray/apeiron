// include/apeiron/systems/ExportV2.hpp
// ============================================================================
// Apeiron — export a format 1 arena as a format 2 sealed snapshot (spec v1.1
// "Compatibility decisions": "v1 single-file arena — open read-only, expose
// identity confidence, export v2 to another path"; S3 "single-file export")
// ============================================================================
//
// The source is opened read-only and never changed; the destination must
// not exist and appears whole or not at all (core::v2::write_sealed).
//
// Each live row becomes one passage:
//   - Identity. A row whose lineage verifies (its recorded text digest is
//     the arena's text) takes the ledger's passage key and its source
//     revision: identity confidence "lineage". Any other row (no ledger, no
//     line for it, or a stale line) takes a key derived from its text alone
//     — passage_key(T, 0, len, T) with T its text digest, revision T:
//     confidence "text". Two such rows with equal text share a digest and
//     stay two rows.
//   - Text. Present unless the row's text is empty (absent text).
//   - Evidence. One aprn.evidence/1 record per passage: the source entity,
//     the identity confidence, the lineage status and, when recorded, the
//     source stream (label, format, digest, bytes, revision, record key),
//     the byte range, chunk and run, and the row's metadata.
//   - Vectors. One profile with the source's dimension and metric; its id
//     is the recorded representation profile's when the ledger has one,
//     and its model the recorded model, or "legacy_unknown" (spec Part 05
//     "Migration without guessing": kept for raw-vector inspection).
//
// What format 2 has no section for yet is omitted explicitly and counted
// in the report and the manifest's "omitted" member: curated and derived
// relations, tags, notes, assertions and proposal sets.
//
// Source truth (S3: "add v1 import and compare recovered rows against
// source truth"; compatibility: "recover from original ordered source").
// With check_source, every row that has a recorded source stream is
// compared with that stream as the ingest's reader derives it today: the
// stream whose digest is the recorded one, sliced at the recorded byte
// range. Each row's evidence records the outcome and the report counts it:
//   matches    the slice is the row's text
//   differs    the stream is found but the slice is not the row's text
//   changed    the source no longer yields the recorded stream
//   missing    the source file is gone
//   unchecked  no file to read (in-memory input) or no reader here
// With recover, a `differs` row whose slice has the recorded text digest —
// the ledger and the source agree, the arena does not — is exported with
// the source's text under its lineage identity, and its evidence keeps the
// arena text's digest. Nothing else is ever substituted.
// ============================================================================

#pragma once

#include "apeiron/core/Digest.hpp"

#include <cstdint>
#include <expected>
#include <filesystem>
#include <string>

namespace apeiron::systems {

inline constexpr std::string_view kEvidenceSchema = "aprn.evidence/1";

struct ExportV2Options {
    bool check_source = false;  ///< Compare rows with their source streams
    bool recover = false;       ///< Take the source's text for recoverable rows (implies check_source)
    bool dry_run = false;       ///< Build and verify the image, publish nothing
};

struct ExportV2Report {
    uint64_t rows = 0;
    uint64_t lineage_identity = 0;   ///< Rows keyed by verified lineage
    uint64_t text_identity = 0;      ///< Rows keyed by their text alone
    uint64_t absent_text = 0;        ///< Rows exported without text
    uint64_t bytes = 0;              ///< Sealed file length
    std::size_t sections = 0;
    std::string profile_id;
    uint32_t dimension = 0;
    std::string metric;
    std::string model;               ///< Recorded model, or "legacy_unknown"
    core::Sha256::Digest manifest_sha{};
    // Source truth (with check_source).
    uint64_t source_matches = 0;
    uint64_t source_differs = 0;     ///< Including recovered rows
    uint64_t source_changed = 0;
    uint64_t source_missing = 0;
    uint64_t source_unchecked = 0;
    uint64_t recovered = 0;          ///< Rows exported with the source's text
    // Explicit omissions (no format 2 section yet).
    uint64_t curated_relations = 0;  ///< Manual and Original pairs
    uint64_t derived_relations = 0;  ///< Pairs a rebuild re-derives
    uint64_t tagged_rows = 0;
    uint64_t notes = 0;
    uint64_t assertions = 0;
    uint64_t proposal_sets = 0;
};

/// Export `source` (format 1) to `destination` (format 2). Fails, leaving no
/// destination, when the destination exists, the source cannot be opened
/// or has no live rows, a live row has no vector, or the image does not
/// verify.
[[nodiscard]] std::expected<ExportV2Report, std::string>
export_v2(const std::filesystem::path& source, const std::filesystem::path& destination,
          const ExportV2Options& options = {});

} // namespace apeiron::systems
