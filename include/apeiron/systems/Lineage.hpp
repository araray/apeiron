// include/apeiron/systems/Lineage.hpp
// ============================================================================
// Apeiron — ingest lineage and citations (spec v1.1 ID-01, ID-02, T07)
// ============================================================================
//
// Every ingest run appends to a companion manifest beside the arena,
// `<arena>.lineage.jsonl`, written after the run is published:
//
//   {"kind":"run","schema":"aprn/lineage/1","run":R,"normalization":N,
//    "chunker":{"policy":P,"size":S,"overlap":O,"min":M},
//    "provider":"stub","dim":D,"sources":K,"passages":C}
//   {"kind":"source","run":R,"index":i,"label":L,"format":F,
//    "sha256":H,"bytes":B}
//   {"kind":"passage","run":R,"entity":E,"source":i,"chunk":c,
//    "begin":b,"end":e,"text_sha256":T,"passage":Q}
//
// - A source is one extracted text stream: a plain-text file's bytes, one
//   CSV row or JSONL record, a PDF's extracted text. `label` is the file
//   path (empty for in-memory documents) and `sha256` the stream digest,
//   so the stream — the revision — is named by content, not by path.
// - `begin`/`end` are a half-open byte range in that stream (ID-02). The
//   normalization policy `aprn/norm/verbatim/1` means a passage's text is
//   exactly stream[begin, end): no offset is ever invented.
// - `passage` is the ID-01 framed digest of (stream digest, begin, end,
//   text digest) under the tag `aprn/passage/1`. It depends on content
//   only, so it is the same whatever order or batch the sources arrived
//   in, and stays the same when other sources are added or missing.
// - `run` is the framed digest of the configuration and the ordered
//   source digests; a later run's line for an entity supersedes an
//   earlier one (ids are recycled after DELETE).
//
// The manifest is a companion, not the arena: when it is lost the arena
// stays fully readable and citations report `unknown`; a passage whose
// arena text no longer matches its recorded digest reports `stale`. The
// write is best-effort (a warning on stderr, never a failed ingest).
// ============================================================================

#pragma once

#include "apeiron/core/Types.hpp"

#include <cstdint>
#include <expected>
#include <filesystem>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace apeiron::systems {

inline constexpr std::string_view kLineageSchema = "aprn/lineage/1";
inline constexpr std::string_view kNormalizationPolicy = "aprn/norm/verbatim/1";
inline constexpr std::string_view kPassageTag = "aprn/passage/1";
inline constexpr std::string_view kRunTag = "aprn/ingest-run/1";

/// `<arena>.lineage.jsonl`.
[[nodiscard]] std::filesystem::path lineage_path(const std::filesystem::path& arena_path);

/// One extracted text stream of a run.
struct LineageSource {
    uint32_t index = 0;
    std::string label;    ///< File path; empty for in-memory documents
    std::string format;   ///< "plain", "csv", "jsonl", "markdown", "html", "json", "pdf", "inline"
    std::string sha256;   ///< Digest of the stream (hex)
    uint64_t bytes = 0;
};

/// One stored passage.
struct LineagePassage {
    EntityId entity = kInvalidEntity;
    uint32_t source = 0;
    uint32_t chunk = 0;
    uint64_t begin = 0;
    uint64_t end = 0;
    std::string text_sha256;
    std::string passage;  ///< ID-01 passage key (hex)
    std::string run;
};

/// Everything a run records (see the banner).
/// One rejected input row of a partial run (ING-01).
struct LineageRejection {
    std::string source;
    std::string key;
    std::string stage;
    std::string reason;
};

struct LineageRun {
    std::string run;  ///< Filled by make_run_key()
    std::string provider;
    uint32_t dim = 0;
    uint32_t chunk_size = 0;
    uint32_t chunk_overlap = 0;
    uint32_t min_chunk_len = 0;
    std::vector<LineageSource> sources;
    std::vector<LineagePassage> passages;
    /// Partial mode (ING-01): the run left rows out, listed here. A
    /// partial run's key covers the flag and the rejected row keys.
    bool partial = false;
    std::vector<LineageRejection> rejections;
};

/// The passage key for a byte range of a stream (hex).
[[nodiscard]] std::string passage_key(std::string_view stream_sha256_hex, uint64_t begin,
                                      uint64_t end, std::string_view text_sha256_hex);

/// Fill run.run (and every passage's run) from the configuration and the
/// ordered source digests.
void make_run_key(LineageRun& run);

/// Append the run to `<arena>.lineage.jsonl`; false (with `error`) when
/// the file cannot be written.
bool append_lineage(const std::filesystem::path& arena_path, const LineageRun& run,
                    std::string* error = nullptr);

/// The latest lineage of each entity, loaded from the companion.
class LineageIndex {
public:
    /// Load the companion; an absent file is an empty index. A malformed
    /// line is skipped and counted (see skipped_lines()).
    [[nodiscard]] static LineageIndex load(const std::filesystem::path& arena_path);

    [[nodiscard]] const LineagePassage* find(EntityId entity) const;
    [[nodiscard]] const LineageSource* source(const LineagePassage& p) const;
    [[nodiscard]] bool present() const noexcept { return present_; }
    [[nodiscard]] std::size_t runs() const noexcept { return runs_; }
    [[nodiscard]] std::size_t skipped_lines() const noexcept { return skipped_; }

private:
    bool present_ = false;
    std::size_t runs_ = 0;
    std::size_t skipped_ = 0;
    std::unordered_map<EntityId, LineagePassage> passages_;
    std::unordered_map<std::string, LineageSource> sources_;  ///< key: run + "/" + index
};

/// A resolved citation (ID-02).
struct Citation {
    enum class Status : uint8_t {
        Verified,  ///< Recorded text digest equals the arena's text
        Stale,     ///< The arena text changed (entity deleted or reused)
        Unknown,   ///< No lineage for this entity (or no companion)
    };
    Status status = Status::Unknown;
    std::string detail;
    std::optional<LineagePassage> passage;
    std::optional<LineageSource> source;
    /// For file sources read back: "matches", "changed", "missing", or
    /// "unchecked" (not requested, in-memory, or a derived stream).
    std::string source_check = "unchecked";
};

[[nodiscard]] const char* citation_status_name(Citation::Status s) noexcept;

/// Resolve an entity's citation against its current arena text. With
/// `check_source`, a plain-text source file is read back and its digest
/// compared to the recorded stream digest.
[[nodiscard]] Citation cite(const LineageIndex& index, EntityId entity,
                            std::string_view arena_text, bool check_source = false);

/// One JSON object for a citation.
[[nodiscard]] std::string citation_json(EntityId entity, const Citation& c);

} // namespace apeiron::systems
