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
//    "provider":"stub","dim":D,"sources":K,"passages":C,
//    "profile":{"id":I,"producer":P,"model":M,"dim":D,"scalar":"f32",
//               "metric":X,"normalization":Z}}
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
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace apeiron::systems {

inline constexpr std::string_view kLineageSchema = "aprn/lineage/1";
inline constexpr std::string_view kNormalizationPolicy = "aprn/norm/verbatim/1";
inline constexpr std::string_view kPassageTag = "aprn/passage/1";
inline constexpr std::string_view kRunTag = "aprn/ingest-run/1";
inline constexpr std::string_view kSourceRevisionTag = "aprn/source-revision/1";
inline constexpr std::string_view kProfileTag = "aprn/repr-profile/1";
/// RepresentationProfile::normalization when the producer cannot tell.
inline constexpr std::string_view kNormalizationUnknown = "as-produced";

/// `<arena>.lineage.jsonl`.
[[nodiscard]] std::filesystem::path lineage_path(const std::filesystem::path& arena_path);

/// One extracted text stream of a run.
struct LineageSource {
    uint32_t index = 0;
    std::string label;    ///< File path; empty for in-memory documents
    std::string format;   ///< "plain", "csv", "jsonl", "markdown", "html", "json", "pdf", "inline"
    std::string sha256;   ///< Digest of the stream (hex)
    uint64_t bytes = 0;
    std::string revision{}; ///< source_revision(): equals sha256 for a text-only source
    /// Row formats (CSV, JSONL, JSON): the input record's key and digest
    /// (systems::source_records); empty otherwise and in older ledgers.
    std::string record{};
    std::string record_sha256{};
};

/// The revision of one input source (spec ID-01, ING-03; conformance review
/// 7fea3c6, finding 05): what was ingested, not only its text. A source
/// with metadata or a supplied vector digests, under kSourceRevisionTag,
/// the text, the canonical metadata (parsed and re-serialized with sorted
/// keys, so key order does not matter while a missing key and a null one
/// differ) and the vector bytes. A text-only source's revision is its text
/// digest, so runs recorded before revisions still vouch for text-only
/// sources and never for ones that carry fields.
[[nodiscard]] std::string source_revision(std::string_view text, std::string_view metadata_json,
                                          std::span<const float> embedding);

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

/// The representation profile a run's vectors were produced under (spec
/// "Embedding profile", ING-04). Equal dimensions are insufficient: two
/// encoders of the same width give incomparable vectors, so an arena is
/// extended only under a compatible profile (see profile_drift()).
struct RepresentationProfile {
    std::string producer;       ///< Provider class (EmbeddingProvider::name())
    std::string model;          ///< Declared or provider-reported model identity; empty = undeclared
    uint32_t dim = 0;
    std::string scalar = "f32"; ///< Stored scalar format
    std::string metric;         ///< Index distance: "cosine", "l2" or "ip"
    std::string normalization;  ///< "l2" (unit vectors) or "as-produced"
    std::string id;             ///< Filled by fill_profile_id()
};

/// Fill profile.id: the framed digest of every field under kProfileTag.
void fill_profile_id(RepresentationProfile& profile);

/// Why vectors produced under `current` cannot join an arena whose last
/// run used `recorded`; nullopt when they can. Dimension, metric and
/// normalization must agree (an unknown normalization matches any). When
/// both sides declare a model the models must agree (the producer may
/// differ: the same model served by the CLI and by a Python callback);
/// otherwise the producers must agree.
[[nodiscard]] std::optional<std::string> profile_drift(const RepresentationProfile& recorded,
                                                       const RepresentationProfile& current);

/// The last run recorded in an arena's companion: its provider and, for
/// runs written since the profile was recorded, its full profile.
struct RecordedRun {
    std::string provider;
    uint32_t dim = 0;
    std::optional<RepresentationProfile> profile;
};

/// Read only the run records of `<arena>.lineage.jsonl` and return the
/// last one; nullopt when the companion is absent or records no run.
[[nodiscard]] std::optional<RecordedRun> last_recorded_run(
    const std::filesystem::path& arena_path);

/// What a resume needs from one recorded run (ING-03).
struct RecordedRunSources {
    std::string run;
    std::string provider;
    uint32_t chunk_size = 0;
    uint32_t chunk_overlap = 0;
    uint32_t min_chunk_len = 0;
    std::optional<RepresentationProfile> profile;
    std::vector<std::string> source_digests;  ///< Source revisions, in source order
    std::optional<uint32_t> graph_k;           ///< The run's k-NN width, when it recorded one
    std::string graph_self_policy;             ///< How that width counted the row itself
};

/// Every run in `<arena>.lineage.jsonl` with its configuration and source
/// digests, in file order; empty when the companion is absent.
[[nodiscard]] std::vector<RecordedRunSources> recorded_runs(
    const std::filesystem::path& arena_path);

/// The checkpoint decision for `aprn ingest --resume` (spec ING-03, and
/// ING-04's replay rule). The lineage ledger is the checkpoint: a published
/// run recorded its configuration and the digest of every source stream.
///   - A source whose revision (source_revision) a compatible run recorded
///     is skipped, once per recorded occurrence: two identical sources in
///     the input need two recorded ones.
///   - A run is compatible when its chunker settings are this run's and
///     its profile does not drift from this one (profile_drift; runs
///     before profiles compare provider names).
///   - When the arena's last run is not compatible, the input or provider
///     identity changed: resume is refused, naming the difference.
/// When every source is skipped the replay is a receipt: nothing is
/// written, and `receipts` names the runs that hold them.
struct ResumePlan {
    std::string refusal;            ///< Non-empty: do not run
    std::vector<bool> skip;         ///< Per input source
    std::size_t skipped = 0;
    std::vector<std::string> receipts;  ///< Runs that recorded a skipped source, in file order
};

[[nodiscard]] ResumePlan plan_resume(const std::vector<RecordedRunSources>& runs,
                                     uint32_t chunk_size, uint32_t chunk_overlap,
                                     uint32_t min_chunk_len,
                                     const RepresentationProfile& profile,
                                     const std::vector<std::string>& source_digests);

/// One rejected input row of a partial run (ING-01).
struct LineageRejection {
    std::string source;
    std::string key;
    std::string stage;
    std::string reason;
};

/// Everything a run records (see the banner).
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
    /// The representation profile (ING-04). A declared model joins the
    /// run key; runs without one keep their earlier keys.
    std::optional<RepresentationProfile> profile;
    /// The width the run's k-NN graph was built with, when it built one
    /// (spec "A stored graph also has an effective recipe"). Recorded
    /// beside the run, never in its key; runs before this record none.
    std::optional<uint32_t> graph_k;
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

/// The binding of `<arena>.lineage.jsonl` to its arena (superblock
/// lineage_digest): the first 8 bytes of the file's SHA-256, never 0;
/// 0 when the file is absent or unreadable.
[[nodiscard]] uint64_t ledger_digest(const std::filesystem::path& arena_path);

/// Whether `<arena>.lineage.jsonl` is the arena's own (review 6ae6cee,
/// findings 3.1 and 3.2). Every decision that trusts the ledger (a resume
/// receipt, an append's profile check, the query encoder) reads it through
/// read_ledger, which reads the bytes once and checks them against the
/// digest the arena bound into its superblock:
///   - Verified: the digest matches.
///   - Unbound: the arena bound none (written before the binding); the
///     ledger cannot be checked and is used as given.
///   - None: no binding and no ledger; nothing was recorded.
///   - Missing: the arena bound a ledger that is gone.
///   - Mismatch: the ledger is another arena's, edited, or stale.
/// A Missing or Mismatch ledger is no evidence: its runs read as none.
enum class LedgerTrust : uint8_t { Verified, Unbound, None, Missing, Mismatch };

struct LedgerRead {
    LedgerTrust trust = LedgerTrust::None;
    std::string bytes;    ///< What was read and checked
    std::string problem;  ///< Set for Missing and Mismatch
    [[nodiscard]] bool usable() const noexcept {
        return trust == LedgerTrust::Verified || trust == LedgerTrust::Unbound;
    }
};

[[nodiscard]] LedgerRead read_ledger(const std::filesystem::path& arena_path,
                                     uint64_t bound_digest);
[[nodiscard]] std::string_view ledger_trust_name(LedgerTrust trust);

/// recorded_runs / last_recorded_run of a checked ledger; empty unless it
/// is usable().
[[nodiscard]] std::vector<RecordedRunSources> recorded_runs(const LedgerRead& ledger);
[[nodiscard]] std::optional<RecordedRun> last_recorded_run(const LedgerRead& ledger);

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
    /// "unchecked" (not requested, in-memory, a per-row stream of CSV,
    /// JSONL or JSON, or a PDF where pdftotext is unavailable). Markdown,
    /// HTML and PDF streams are re-derived with the ingest's reader.
    std::string source_check = "unchecked";
};

[[nodiscard]] const char* citation_status_name(Citation::Status s) noexcept;

/// Resolve an entity's citation against its current arena text. With
/// `check_source`, a plain-text source file is read back, or a Markdown,
/// HTML or PDF file re-extracted, and the digest compared to the recorded
/// stream digest.
[[nodiscard]] Citation cite(const LineageIndex& index, EntityId entity,
                            std::string_view arena_text, bool check_source = false);

/// One JSON object for a citation.
[[nodiscard]] std::string citation_json(EntityId entity, const Citation& c);

} // namespace apeiron::systems
