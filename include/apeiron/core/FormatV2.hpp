// include/apeiron/core/FormatV2.hpp
// ============================================================================
// Apeiron — format 2 reader and verifier (spec v1.1 Part 05 "Format 2 ·
// proposed byte contract", STO-02; S3 "implement the v2 reader and verifier
// before the writer")
// ============================================================================
//
// A format 2 `.aprn` is a sealed snapshot: a 4,096-byte header, a directory
// of 96-byte entries and 64-byte-aligned sections. Every integer is
// unsigned little-endian and is read with bounded decoders (no struct
// casts); every offset and length is checked before any slice.
//
// Header (inclusive byte ranges):
//   0–7     magic 41 50 52 4e 32 0d 0a 1a
//   8–11    u16 major (2), u16 minor
//   12–15   u32 header size (4096)
//   16–23   u64 exact sealed file length
//   24–31   u64 generation ordinal
//   32–63   corpus manifest SHA-256 (of the manifest section's bytes)
//   64–95   directory SHA-256 over the serialized entries
//   96–103  u64 directory offset (4096)
//   104–111 u32 entry count, u32 entry stride (96)
//   112–119 u64 required feature mask (0 in 2.0)
//   120–127 u64 optional feature mask
//   128–159 header SHA-256 with these bytes zeroed
//   160–4095 zero
//
// Entry: type:u32@0 version:u16@4 flags:u16@6 section_id:u64@8 offset:u64@16
// stored_bytes:u64@24 raw_bytes:u64@32 row_count:u64@40 stride:u32@48
// alignment:u32@52 sha256@56 zero@88. Flag bit 0 = required.
//
// Section types: 1 manifest (canonical JSON, required once), 2 passage rows
// (96-byte records, required once), 3 text, 4 vector matrix (per profile),
// 5 source and evidence records (JSON Lines), 6 ANN index, 7 graph
// projection, 8 analysis artifact, 9 row map (per profile), 10 lexical
// postings. Types 6, 7, 8 and 10 are optional accelerators or reports: a
// failing one is quarantined, never fatal.
//
// The manifest (schema "aprn.manifest/2.0", canonical = the compact,
// key-sorted serialization) names the sections by id:
//
//   {"format":"aprn/2.0",
//    "passages":{"section":ID,"rows":N},
//    "text":{"section":ID} or null,
//    "sources":{"section":ID,"rows":M,"schema":"..."} or null,
//    "profiles":[{"id":"...","dimension":D,"metric":"cosine|l2|ip",
//                 "role":"...","vectors":{"section":ID,"rows":V},
//                 "row_map":{"section":ID}}, ...],
//    ...other members (build inputs) are kept and not interpreted}
//
// Verification levels: Lazy checks the header, the directory, every entry's
// bounds and the manifest with its references; Full also hashes every
// section and checks every record and cross-reference. The result lists
// the sections whose bytes were checked.
// ============================================================================

#pragma once

#include "apeiron/core/Digest.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <filesystem>
#include <optional>
#include <limits>
#include <span>
#include <string>
#include <vector>

namespace apeiron::core::v2 {

inline constexpr std::array<uint8_t, 8> kMagic = {0x41, 0x50, 0x52, 0x4e, 0x32, 0x0d, 0x0a, 0x1a};
inline constexpr uint32_t kHeaderSize = 4096;
inline constexpr uint32_t kEntryStride = 96;
inline constexpr uint64_t kSectionAlignment = 64;
inline constexpr uint32_t kPassageStride = 96;
inline constexpr uint64_t kAbsent = std::numeric_limits<uint64_t>::max();
inline constexpr uint16_t kFlagRequired = 1;

enum class SectionType : uint32_t {
    Manifest = 1, Passages = 2, Text = 3, Vectors = 4, Sources = 5,
    AnnIndex = 6, Projection = 7, Analysis = 8, RowMap = 9, Lexical = 10,
};

struct Header {
    uint16_t major = 0;
    uint16_t minor = 0;
    uint32_t header_size = 0;
    uint64_t file_length = 0;
    uint64_t generation = 0;
    Sha256::Digest manifest_sha{};
    Sha256::Digest directory_sha{};
    uint64_t directory_offset = 0;
    uint32_t entry_count = 0;
    uint32_t entry_stride = 0;
    uint64_t required_features = 0;
    uint64_t optional_features = 0;
    Sha256::Digest header_sha{};
};

struct Entry {
    uint32_t type = 0;
    uint16_t version = 0;
    uint16_t flags = 0;
    uint64_t section_id = 0;
    uint64_t offset = 0;
    uint64_t stored_bytes = 0;
    uint64_t raw_bytes = 0;
    uint64_t row_count = 0;
    uint32_t stride = 0;
    uint32_t alignment = 0;
    Sha256::Digest sha{};

    [[nodiscard]] bool required() const noexcept { return (flags & kFlagRequired) != 0; }
};

enum class Level : uint8_t { Lazy, Full };

/// One finding. `section` is the section id, or kAbsent for the file.
struct Diagnostic {
    enum class Kind : uint8_t {
        Error,        ///< The file cannot be used
        Skipped,      ///< An optional section this build does not understand
        Quarantined,  ///< An optional section that failed its checks
    };
    Kind kind = Kind::Error;
    uint64_t section = kAbsent;
    std::string message;
};

[[nodiscard]] std::string_view diagnostic_kind_name(Diagnostic::Kind kind) noexcept;

struct Verification {
    bool ok = false;               ///< No Error diagnostic
    bool read_only = false;        ///< A newer minor: readable, never writable
    Level level = Level::Lazy;
    Header header;
    std::vector<Entry> entries;    ///< As decoded (ascending section id when valid)
    std::vector<uint64_t> checked; ///< Sections whose bytes were hashed and checked
    std::vector<Diagnostic> diagnostics;

    [[nodiscard]] std::size_t errors() const noexcept;
};

/// True when `bytes` start with the format 2 magic.
[[nodiscard]] bool has_v2_magic(std::span<const std::byte> bytes) noexcept;

/// Verify a whole file image.
[[nodiscard]] Verification verify(std::span<const std::byte> file, Level level);

/// Read `path` and verify it; a file that cannot be read is an Error.
[[nodiscard]] Verification verify_file(const std::filesystem::path& path, Level level);

/// The verification as one JSON object (aprn.verify/1).
[[nodiscard]] std::string verification_json(const Verification& v, const std::string& path);

// ---- Sealing writer -----------------------------------------------------------------
//
// The writer lays out exactly what the reader above accepts, and proves it:
// the image is verified in full before it is returned or published, so a
// writer bug is a refused write, never a file the reader rejects.
//
//   - Passages are ordered by passage digest, then revision digest, then
//     input order; distinct revisions of one sentence stay distinct rows.
//   - Section ids: 1 manifest, 2 passages, 3 text, 4 sources, then two per
//     profile (vectors, row map) in input order. Text and sources are
//     present only when some passage uses them.
//   - The manifest is aprn.manifest/2.0 in canonical form; `extra` members
//     are merged into it (a reserved member name is refused).

struct WritePassage {
    Sha256::Digest digest{};
    Sha256::Digest revision{};
    std::optional<std::string> text;  ///< nullopt = absent text (UTF-8 otherwise)
    uint64_t source = kAbsent;        ///< Ordinal into WriteSnapshot::sources
};

struct WriteProfile {
    std::string id;
    uint32_t dimension = 0;
    std::string metric;                ///< "cosine", "l2" or "ip"
    std::string role = "passage";
    std::string normalization;         ///< Recorded as given; empty = omitted
    std::string model;                 ///< Model evidence; empty = omitted ("legacy_unknown" when unknown)
    std::vector<float> vectors;        ///< rows x dimension, row-major
    std::vector<uint64_t> row_map;     ///< Per input passage: vector row or kAbsent
};

struct WriteSnapshot {
    uint64_t generation = 1;
    std::vector<WritePassage> passages;
    std::vector<std::string> sources;  ///< One JSON object each (re-serialized canonically)
    std::string source_schema = "aprn.evidence/1";
    std::vector<WriteProfile> profiles;
    std::string extra_json = "{}";     ///< A JSON object merged into the manifest
};

/// The sealed image, verified in full; an error names what was refused.
[[nodiscard]] std::expected<std::vector<std::byte>, std::string> encode(const WriteSnapshot& snapshot);

struct WriteReport {
    uint64_t bytes = 0;
    uint64_t passages = 0;
    std::size_t sections = 0;
    Sha256::Digest manifest_sha{};
};

/// Encode and publish at `path` (atomic; an existing file is never replaced).
[[nodiscard]] std::expected<WriteReport, std::string> write_sealed(const std::filesystem::path& path,
                                                                   const WriteSnapshot& snapshot);

// ---- Read interface -------------------------------------------------------------------
//
// An opened snapshot needs nothing beside the file (spec: "an exported v2
// snapshot must reopen without workspace sidecars"). Opening verifies at
// the given level and refuses a file that does not verify; a newer minor
// opens read-only (every snapshot is read-only here). Rows are passage
// rows in file order (digest order).

class Snapshot {
public:
    struct Row {
        Sha256::Digest digest{};
        Sha256::Digest revision{};
        std::optional<std::string_view> text;  ///< nullopt = absent text
        uint64_t source = kAbsent;             ///< Source-record ordinal
    };
    struct Profile {
        std::string id;
        uint32_t dimension = 0;
        std::string metric;
        std::string role;
        std::string normalization;
        std::string model;
        uint64_t vectors = 0;  ///< Vector rows
    };
    struct Neighbor {
        uint64_t row = 0;      ///< Passage row
        double distance = 0;   ///< cosine: 1 - cos; l2: squared; ip: -dot
    };

    [[nodiscard]] static std::expected<Snapshot, std::string> open(const std::filesystem::path& path,
                                                                    Level level = Level::Lazy);
    /// The same over an image already in memory; `name` labels errors.
    [[nodiscard]] static std::expected<Snapshot, std::string> from_image(std::vector<std::byte> image, Level level,
                                                                          const std::string& name);

    [[nodiscard]] const Verification& verification() const noexcept { return verification_; }
    [[nodiscard]] std::string_view manifest_json() const noexcept;
    [[nodiscard]] uint64_t rows() const noexcept { return rows_; }
    [[nodiscard]] Row row(uint64_t r) const;
    [[nodiscard]] uint64_t source_records() const noexcept { return source_lines_.size(); }
    [[nodiscard]] std::string_view source_record(uint64_t ordinal) const;
    [[nodiscard]] const std::vector<Profile>& profiles() const noexcept { return profiles_; }
    /// The vector of passage row `r` in `profile`; empty when it has none.
    [[nodiscard]] std::vector<float> vector(std::size_t profile, uint64_t r) const;
    /// Exact nearest passage rows by the profile's metric, ascending
    /// distance, ties by row; rows without a vector are skipped.
    [[nodiscard]] std::vector<Neighbor> exact_top_k(std::size_t profile, std::span<const float> query,
                                                    std::size_t k) const;

private:
    struct ProfileSections {
        uint64_t vectors_offset = 0;
        uint64_t row_map_offset = 0;
    };
    std::vector<std::byte> image_;
    Verification verification_;
    uint64_t manifest_offset_ = 0, manifest_bytes_ = 0;
    uint64_t passages_offset_ = 0, rows_ = 0;
    uint64_t text_offset_ = 0;
    std::vector<std::pair<uint64_t, uint64_t>> source_lines_;  ///< (offset, length)
    std::vector<Profile> profiles_;
    std::vector<ProfileSections> sections_;
};

/// The distance exact_top_k uses, for `metric` "cosine", "l2" or "ip"
/// (doubles throughout, so both sides of a comparison agree bit for bit).
[[nodiscard]] double exact_distance(std::string_view metric, std::span<const float> a, std::span<const float> b);

} // namespace apeiron::core::v2
