// include/apeiron/systems/SchemaDiscoverer.hpp
// ============================================================================
// Apeiron — Schema Discovery (T2-06)
// ============================================================================
//
// Sampling schema analysis for tabular/record input files (`aprn analyze`).
// Reads the first ~1000 rows of a file, infers one kind per column with a
// widening promotion chain (Int -> Double -> String), and classifies each
// column as primary key / long-text / embedding candidate / categorical /
// metadata. The result is a SchemaMapping that emits the pinned
// mapping TOML contract:
//
//   # emitted by: aprn analyze <file>
//   [source]
//   format = "jsonl"            # csv | jsonl | json | txt | md | html
//   rows_sampled = 1000
//
//   [mapping]
//   text_column = "body"         # best long-text column
//   embedding_column = "embedding"  # float-array column; "" when none
//   primary_key = "id"          # unique integer or UUID column; "" when none
//   metadata_columns = [...]     # remaining typed columns
//   categorical_columns = [...]  # low-cardinality string columns (<5% unique)
//
// Settled deviations from the original spec text (decided, do not "fix"):
//   - No external JSON parser dependency (jsoncons or similar). Format
//     detection and CSV row splitting are reused from Ingest (detect_format /
//     parse_csv_row); JSON lines are walked by a hand-rolled typed scanner
//     in the same style as Ingest.cpp's JsonScanner.
//   - TOML is emitted by manual string building; the output must roundtrip
//     through the repo's confy config library (proven in the tests).
//
// Heuristics (T2-06 spec):
//   - Sample the first max_rows rows (bounded memory: only per-column
//     aggregates are retained, never the sampled rows).
//   - Per-column promotion: Int -> Double -> String (the first value that
//     does not fit the current kind widens it; String is terminal).
//   - 100%-unique Int/String columns become the primary key (first in
//     file order wins; at least two rows must be sampled).
//   - The String column with the longest average value is the text column;
//     the first column whose values are all numeric arrays (>= 2 elements)
//     is the embedding candidate.
//   - String columns whose distinct count is below 5% of observed values
//     are categorical (the text column is excluded).
//
// Thread safety: NOT thread-safe. Single-threaded analysis.
//
// ============================================================================

#pragma once

#include <cstddef>
#include <cstdint>
#include <expected>
#include <filesystem>
#include <string>
#include <vector>

namespace apeiron::systems {

// ---- Column Kinds -----------------------------------------------------------

/// Inferred value kind of a sampled column.
enum class ColumnKind : uint8_t {
    Empty,      ///< Only null/missing values observed so far
    Boolean,    ///< JSON true/false
    Int,        ///< Integer literals (widens to Double)
    Double,     ///< Decimal / exponent / out-of-int64 numbers
    FloatArray,  ///< JSON arrays whose elements are all numbers
    String,     ///< Everything else (promotion terminal)
};

/// Human-readable name of a column kind ("int", "float[]", ...).
[[nodiscard]] const char* column_kind_name(ColumnKind kind) noexcept;

// ---- Per-Column Statistics --------------------------------------------------

/// Aggregates accumulated for one column while sampling rows.
///
/// Distinct-count / uniqueness are tracked exactly for the scalar kinds
/// (Boolean/Int/Double/String); FloatArray columns never feed the distinct
/// set — they cannot become primary key or categorical, so the raw values
/// are not worth retaining.
struct ColumnStats {
    std::string name;              ///< Column name (CSV header / JSON key)
    ColumnKind kind = ColumnKind::Empty;

    std::size_t rows_seen = 0;      ///< Non-null values observed
    std::size_t null_count = 0;     ///< Null / missing values observed

    std::size_t distinct = 0;       ///< Distinct non-null values (scalars)
    bool all_unique = true;          ///< Still 100% unique (scalars)
    /// Every value so far matches an ID pattern (spec: an integer or a
    /// UUID); only such a column can be the primary key.
    bool id_pattern = true;

    std::size_t string_rows = 0;    ///< Values that contributed text length
    std::size_t total_len = 0;     ///< Sum of contributing value lengths
    std::size_t max_len = 0;       ///< Longest contributing value

    std::size_t array_len = 0;       ///< Element count of the first array seen
    bool array_len_consistent = true;  ///< All sampled arrays share one length

    /// Mean contributing value length (0 when nothing contributed).
    [[nodiscard]] double mean_len() const noexcept;
};

// ---- Schema Mapping ---------------------------------------------------------

/// Result of a schema analysis run — the pinned mapping contract (T2-06).
struct SchemaMapping {
    std::string format;  ///< "csv", "jsonl", "json", "txt", "md" or "html"
    std::size_t rows_sampled = 0;  ///< Rows actually read (capped at max_rows)

    std::string text_column;        ///< Best long-text column; "" when none
    std::string embedding_column;   ///< Float-array column; "" when none
    std::string primary_key;        ///< unique integer or UUID column; "" when none

    /// Remaining typed columns, in file order (everything not classified
    /// as primary key / text / embedding / categorical).
    std::vector<std::string> metadata_columns;

    /// Low-cardinality string columns (<5% distinct), in file order.
    std::vector<std::string> categorical_columns;

    /// Full per-column inference, in file order (for human summaries).
    std::vector<ColumnStats> columns;

    /// Emit the pinned mapping TOML (manual string building; the output
    /// roundtrips through confy's TOML parser).
    [[nodiscard]] std::string emit_toml() const;
};

// ---- Schema Discoverer ------------------------------------------------------

/// Sampling schema analyzer for `aprn analyze` (T2-06).
class SchemaDiscoverer {
public:
    /// Analysis tuning.
    struct Options {
        std::size_t max_rows = 1000;       ///< Row sampling cap
        double categorical_max_ratio = 0.05;  ///< "low cardinality" threshold
        std::size_t min_key_rows = 2;       ///< Rows before key detection kicks in
    };

    explicit SchemaDiscoverer(const Options& options);

    /// Construct with the default tuning (1000-row cap).
    SchemaDiscoverer() = default;

    /// Analyze a file: detect the format, sample the first max_rows rows,
    /// infer per-column kinds and classifications.
    ///
    /// Supported inputs: .csv/.tsv, .jsonl/.ndjson, .json, .txt, .md,
    /// .html/.htm and .pdf (extracted to plain text and analyzed like .txt).
    ///
    /// @param path  Path to the input file.
    /// @returns     A SchemaMapping, or an error string.
    [[nodiscard]] std::expected<SchemaMapping, std::string>
    analyze(const std::filesystem::path& path) const;

private:
    Options options_;
};

} // namespace apeiron::systems
