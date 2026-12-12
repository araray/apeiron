// tests/test_schema_discoverer.cpp
// ============================================================================
// Apeiron — Schema Discovery Tests (T2-06)
// ============================================================================
//
// Tests for:
//   - CSV column promotion     (Int -> Double -> String widening)
//   - JSONL analysis          (key detection, embedding candidates)
//   - Primary key detection   (unique vs duplicated columns)
//   - Categorical threshold  (strictly below 5% distinct ratio)
//   - Row sampling cap        (default 1000, custom Options)
//   - Plain-text formats      (synthetic "text" column)
//   - Errors                  (missing file)
//   - parse_csv_row           (Ingest's exposed CSV splitter, quotes)
//   - Nested JSON objects     (not exploded into columns)
//   - Malformed JSONL lines  (skipped entirely, not counted)
//   - Whole-file JSON         (array -> rows, object -> one row)
//   - TOML emission           (roundtrip through confy, field for field)
//
// ============================================================================

#include "apeiron/systems/Ingest.hpp"
#include "apeiron/systems/SchemaDiscoverer.hpp"
#include "confy/Config.hpp"
#include "test_helpers.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <optional>
#include <sstream>
#include <string>
#include <vector>

using namespace apeiron;
using namespace apeiron::systems;
using namespace apeiron::test;
using apeiron::test::TempFile;

namespace {

/// Write `content` to the TempFile's path.
void write_file(const TempFile& tf, const std::string& content) {
    std::ofstream out(tf.path());
    out << content;
}

/// Find a column's stats by name (nullptr when absent).
const ColumnStats* find_column(const SchemaMapping& m,
                              const std::string& name) {
    for (const auto& c : m.columns) {
        if (c.name == name) return &c;
    }
    return nullptr;
}

/// Whether `name` appears in the string vector.
bool contains(const std::vector<std::string>& v, const std::string& name) {
    return std::find(v.begin(), v.end(), name) != v.end();
}

/// The canonical JSONL fixture: N rows of id / body / embedding / lang.
std::string jsonl_fixture(int rows) {
    std::ostringstream out;
    for (int i = 0; i < rows; ++i) {
        out << "{\"id\":" << i
            << ",\"body\":\"document body text for row " << i
            << " padded with filler words to dominate average length\""
            << ",\"embedding\":[0.1,0.2,0.3]"
            << ",\"lang\":\"en\"}\n";
    }
    return out.str();
}

} // namespace

// ============================================================================
// CSV Promotion
// ============================================================================

TEST(SchemaDiscoverer, CsvPromotionWidensToTerminalString) {
    TempFile tf(".csv");
    write_file(tf, "mixed\n1\n2.5\nhello\n");

    SchemaDiscoverer discoverer;
    auto result = discoverer.analyze(tf.path());
    ASSERT_TRUE(result.has_value());
    const auto& m = *result;

    EXPECT_EQ(m.format, "csv");
    ASSERT_EQ(m.columns.size(), 1u);
    EXPECT_EQ(m.columns[0].name, "mixed");
    EXPECT_EQ(m.columns[0].kind, ColumnKind::String);
    EXPECT_EQ(m.rows_sampled, 3u);
    // The single column is 100% unique, so it is the primary key (picked
    // before text); the key never doubles as the text column.
    EXPECT_EQ(m.primary_key, "mixed");
    EXPECT_EQ(m.text_column, "");
}

TEST(SchemaDiscoverer, CsvPerColumnKinds) {
    TempFile tf(".csv");
    write_file(tf,
               "i,d,s\n"
               "1,1.5,alpha\n"
               "2,2.5,beta\n"
               "3,3.5,gamma\n");

    SchemaDiscoverer discoverer;
    auto result = discoverer.analyze(tf.path());
    ASSERT_TRUE(result.has_value());
    const auto& m = *result;

    ASSERT_EQ(m.columns.size(), 3u);
    EXPECT_EQ(m.columns[0].name, "i");
    EXPECT_EQ(m.columns[0].kind, ColumnKind::Int);
    EXPECT_EQ(m.columns[1].name, "d");
    EXPECT_EQ(m.columns[1].kind, ColumnKind::Double);
    EXPECT_EQ(m.columns[2].name, "s");
    EXPECT_EQ(m.columns[2].kind, ColumnKind::String);

    EXPECT_EQ(m.rows_sampled, 3u);
    EXPECT_EQ(m.primary_key, "i");
    EXPECT_EQ(m.text_column, "s");
    EXPECT_EQ(m.embedding_column, "");
    EXPECT_EQ(m.metadata_columns, (std::vector<std::string>{"d"}));
}

// ============================================================================
// JSONL Analysis
// ============================================================================

TEST(SchemaDiscoverer, JsonlKeysEmbeddingTextAndPrimaryKey) {
    TempFile tf(".jsonl");
    write_file(tf, jsonl_fixture(5));

    SchemaDiscoverer discoverer;
    auto result = discoverer.analyze(tf.path());
    ASSERT_TRUE(result.has_value());
    const auto& m = *result;

    EXPECT_EQ(m.format, "jsonl");
    EXPECT_EQ(m.rows_sampled, 5u);

    ASSERT_EQ(m.columns.size(), 4u);
    EXPECT_EQ(m.columns[0].name, "id");
    EXPECT_EQ(m.columns[0].kind, ColumnKind::Int);
    EXPECT_EQ(m.columns[1].name, "body");
    EXPECT_EQ(m.columns[1].kind, ColumnKind::String);
    EXPECT_EQ(m.columns[2].name, "embedding");
    EXPECT_EQ(m.columns[2].kind, ColumnKind::FloatArray);
    EXPECT_EQ(m.columns[3].name, "lang");
    EXPECT_EQ(m.columns[3].kind, ColumnKind::String);

    const auto* emb = find_column(m, "embedding");
    ASSERT_NE(emb, nullptr);
    EXPECT_EQ(emb->array_len, 3u);
    EXPECT_TRUE(emb->array_len_consistent);

    EXPECT_EQ(m.primary_key, "id");
    EXPECT_EQ(m.text_column, "body");
    EXPECT_EQ(m.embedding_column, "embedding");
    // lang: 1 distinct out of 5 rows -> ratio 0.2, not categorical.
    EXPECT_TRUE(m.categorical_columns.empty());
    EXPECT_EQ(m.metadata_columns, (std::vector<std::string>{"lang"}));
}

TEST(SchemaDiscoverer, JsonlNestedObjectIsNotExploded) {
    TempFile tf(".jsonl");
    write_file(tf, "{\"id\":1,\"meta\":{\"x\":1}}\n");

    SchemaDiscoverer discoverer;
    auto result = discoverer.analyze(tf.path());
    ASSERT_TRUE(result.has_value());
    const auto& m = *result;

    EXPECT_EQ(m.rows_sampled, 1u);
    ASSERT_EQ(m.columns.size(), 2u);
    EXPECT_EQ(m.columns[0].name, "id");
    EXPECT_EQ(m.columns[0].kind, ColumnKind::Int);
    EXPECT_EQ(m.columns[1].name, "meta");
    // Nested objects promote as String but carry no text length.
    EXPECT_EQ(m.columns[1].kind, ColumnKind::String);
    EXPECT_EQ(m.columns[1].string_rows, 0u);

    // One row is below min_key_rows and nothing carries text.
    EXPECT_EQ(m.primary_key, "");
    EXPECT_EQ(m.text_column, "");
    EXPECT_EQ(m.embedding_column, "");
    EXPECT_EQ(m.metadata_columns,
              (std::vector<std::string>{"id", "meta"}));
}

TEST(SchemaDiscoverer, JsonlMalformedLineSkippedEntirely) {
    TempFile tf(".jsonl");
    write_file(tf,
              "{\"id\":1,\"s\":\"a\"}\n"
              "{\"id\": 2\n"           // malformed: truncated object
              "{\"id\":3,\"s\":\"c\"}\n");

    SchemaDiscoverer discoverer;
    auto result = discoverer.analyze(tf.path());
    ASSERT_TRUE(result.has_value());
    const auto& m = *result;

    EXPECT_EQ(m.rows_sampled, 2u);
    const auto* id = find_column(m, "id");
    ASSERT_NE(id, nullptr);
    // The malformed line contributed nothing, not even partially.
    EXPECT_EQ(id->rows_seen, 2u);
    const auto* s = find_column(m, "s");
    ASSERT_NE(s, nullptr);
    EXPECT_EQ(s->rows_seen, 2u);
}

// ============================================================================
// Whole-file JSON
// ============================================================================

TEST(SchemaDiscoverer, JsonDocumentArrayYieldsRows) {
    TempFile tf(".json");
    write_file(tf,
              "[{\"id\":1,\"s\":\"a\"},{\"id\":2,\"s\":\"b\"},"
              "{\"id\":3,\"s\":\"c\"}]");

    SchemaDiscoverer discoverer;
    auto result = discoverer.analyze(tf.path());
    ASSERT_TRUE(result.has_value());
    const auto& m = *result;

    EXPECT_EQ(m.format, "json");
    EXPECT_EQ(m.rows_sampled, 3u);
    ASSERT_EQ(m.columns.size(), 2u);
    EXPECT_EQ(m.primary_key, "id");
    EXPECT_EQ(m.text_column, "s");
}

TEST(SchemaDiscoverer, JsonDocumentObjectIsOneRow) {
    TempFile tf(".json");
    write_file(tf, "{\"a\":1,\"b\":2.5}");

    SchemaDiscoverer discoverer;
    auto result = discoverer.analyze(tf.path());
    ASSERT_TRUE(result.has_value());
    const auto& m = *result;

    EXPECT_EQ(m.format, "json");
    EXPECT_EQ(m.rows_sampled, 1u);
    ASSERT_EQ(m.columns.size(), 2u);
    EXPECT_EQ(m.columns[0].kind, ColumnKind::Int);
    EXPECT_EQ(m.columns[1].kind, ColumnKind::Double);
}

// ============================================================================
// Primary Key
// ============================================================================

TEST(SchemaDiscoverer, PrimaryKeyUniqueVsDuplicate) {
    SchemaDiscoverer discoverer;

    TempFile unique(".csv");
    write_file(unique,
               "id,txt\n"
               "1,alpha\n"
               "2,beta\n"
               "3,gamma\n");
    auto result = discoverer.analyze(unique.path());
    ASSERT_TRUE(result.has_value());
    EXPECT_EQ(result->primary_key, "id");

    // Both columns carry a duplicate: no 100%-unique column remains.
    TempFile dup(".csv");
    write_file(dup,
               "id,txt\n"
               "1,alpha\n"
               "2,beta\n"
               "1,alpha\n");
    result = discoverer.analyze(dup.path());
    ASSERT_TRUE(result.has_value());
    EXPECT_EQ(result->primary_key, "");
}

// ============================================================================
// Categorical Threshold
// ============================================================================

TEST(SchemaDiscoverer, CategoricalStrictlyBelowFivePercent) {
    std::ostringstream csv;
    csv << "id,lang,author,half,body\n";
    const std::vector<std::string> langs = {"en", "fr", "de"};
    const std::vector<std::string> halves = {"aa", "bb", "cc", "dd", "ee"};
    for (int i = 0; i < 100; ++i) {
        csv << i << ',' << langs[static_cast<std::size_t>(i) % 3]
            << ",Author" << i << ','
            << halves[static_cast<std::size_t>(i) % 5]
            << ",document body text for row " << i
            << " padded with filler words to dominate average length\n";
    }
    TempFile tf(".csv");
    write_file(tf, csv.str());

    SchemaDiscoverer discoverer;
    auto result = discoverer.analyze(tf.path());
    ASSERT_TRUE(result.has_value());
    const auto& m = *result;

    EXPECT_EQ(m.rows_sampled, 100u);
    EXPECT_EQ(m.primary_key, "id");
    EXPECT_EQ(m.text_column, "body");

    // 3 distinct / 100 rows = 0.03 < 0.05 -> categorical.
    EXPECT_TRUE(contains(m.categorical_columns, "lang"));
    // 5 distinct / 100 rows = 0.05, not strictly below -> not categorical.
    EXPECT_FALSE(contains(m.categorical_columns, "half"));
    // 100 distinct / 100 rows -> not categorical.
    EXPECT_FALSE(contains(m.categorical_columns, "author"));

    EXPECT_EQ(m.categorical_columns, (std::vector<std::string>{"lang"}));
    EXPECT_EQ(m.metadata_columns,
              (std::vector<std::string>{"author", "half"}));
}

// ============================================================================
// Sampling Cap
// ============================================================================

TEST(SchemaDiscoverer, SamplingStopsAtDefaultThousandRows) {
    TempFile tf(".jsonl");
    write_file(tf, jsonl_fixture(1500));

    SchemaDiscoverer discoverer;
    auto result = discoverer.analyze(tf.path());
    ASSERT_TRUE(result.has_value());
    EXPECT_EQ(result->rows_sampled, 1000u);
}

TEST(SchemaDiscoverer, SamplingHonorsCustomMaxRows) {
    std::ostringstream csv;
    csv << "n,v\n";
    for (int i = 0; i < 20; ++i) {
        csv << i << ",hello\n";
    }
    TempFile tf(".csv");
    write_file(tf, csv.str());

    SchemaDiscoverer::Options opts;
    opts.max_rows = 7;
    SchemaDiscoverer discoverer(opts);
    auto result = discoverer.analyze(tf.path());
    ASSERT_TRUE(result.has_value());
    EXPECT_EQ(result->rows_sampled, 7u);
}

// ============================================================================
// Plain-Text Formats
// ============================================================================

TEST(SchemaDiscoverer, TextDocumentYieldsSyntheticColumn) {
    TempFile tf(".txt");
    write_file(tf, "Hello world.\nThis is a plain text document.\nThree lines.");

    SchemaDiscoverer discoverer;
    auto result = discoverer.analyze(tf.path());
    ASSERT_TRUE(result.has_value());
    const auto& m = *result;

    EXPECT_EQ(m.format, "txt");
    EXPECT_EQ(m.rows_sampled, 1u);
    ASSERT_EQ(m.columns.size(), 1u);
    EXPECT_EQ(m.columns[0].name, "text");
    EXPECT_EQ(m.columns[0].kind, ColumnKind::String);
    EXPECT_EQ(m.text_column, "text");
    EXPECT_EQ(m.primary_key, "");
    EXPECT_EQ(m.embedding_column, "");
    EXPECT_TRUE(m.metadata_columns.empty());
}

// ============================================================================
// Errors
// ============================================================================

TEST(SchemaDiscoverer, MissingFileIsAnError) {
    TempFile tf(".csv");  // never written: path does not exist
    SchemaDiscoverer discoverer;
    auto result = discoverer.analyze(tf.path());
    ASSERT_FALSE(result.has_value());
    EXPECT_NE(result.error().find("Cannot open"), std::string::npos);
}

// ============================================================================
// Ingest's Exposed CSV Row Splitter
// ============================================================================

TEST(ParseCsvRow, QuoteAndCommaHandling) {
    auto fields = parse_csv_row("a,\"b,c\",d");
    ASSERT_EQ(fields.size(), 3u);
    EXPECT_EQ(fields[0], "a");
    EXPECT_EQ(fields[1], "b,c");
    EXPECT_EQ(fields[2], "d");

    auto quoted = parse_csv_row("\"say \"\"hi\"\"\",x");
    ASSERT_EQ(quoted.size(), 2u);
    EXPECT_EQ(quoted[0], "say \"hi\"");
    EXPECT_EQ(quoted[1], "x");
}

// ============================================================================
// TOML Emission (confy roundtrip)
// ============================================================================

TEST(SchemaDiscoverer, TomlRoundtripsThroughConfy) {
    TempFile tf(".jsonl");
    write_file(tf, jsonl_fixture(5));

    SchemaDiscoverer discoverer;
    auto result = discoverer.analyze(tf.path());
    ASSERT_TRUE(result.has_value());
    const auto& m = *result;

    const std::string toml = m.emit_toml();

    // Pinned first line.
    const auto first_nl = toml.find('\n');
    ASSERT_NE(first_nl, std::string::npos);
    EXPECT_EQ(toml.substr(0, first_nl), "# emitted by: aprn analyze <file>");

    TempFile toml_file(".toml");
    {
        std::ofstream out(toml_file.path());
        out << toml;
    }

    confy::LoadOptions opts;
    opts.file_path = toml_file.string();
    opts.prefix = std::nullopt;
    opts.load_dotenv_file = false;
    confy::Config cfg;
    ASSERT_NO_THROW(cfg = confy::Config::load(opts));

    // Field-for-field roundtrip against the analysis result.
    EXPECT_EQ(cfg.get<std::string>("source.format", ""), m.format);
    EXPECT_EQ(cfg.get<int>("source.rows_sampled", 0),
              static_cast<int>(m.rows_sampled));
    EXPECT_EQ(cfg.get<std::string>("mapping.text_column", ""),
              m.text_column);
    EXPECT_EQ(cfg.get<std::string>("mapping.embedding_column", ""),
              m.embedding_column);
    EXPECT_EQ(cfg.get<std::string>("mapping.primary_key", ""),
              m.primary_key);
    EXPECT_EQ(cfg.get<std::vector<std::string>>("mapping.metadata_columns",
                                                {}),
              m.metadata_columns);
    EXPECT_EQ(cfg.get<std::vector<std::string>>("mapping.categorical_columns",
                                                {}),
              m.categorical_columns);

    // The values themselves, independently of the discoverer.
    EXPECT_EQ(cfg.get<std::string>("source.format", ""), "jsonl");
    EXPECT_EQ(cfg.get<int>("source.rows_sampled", 0), 5);
    EXPECT_EQ(cfg.get<std::string>("mapping.text_column", ""), "body");
    EXPECT_EQ(cfg.get<std::string>("mapping.embedding_column", ""),
              "embedding");
    EXPECT_EQ(cfg.get<std::string>("mapping.primary_key", ""), "id");
    EXPECT_EQ(cfg.get<std::vector<std::string>>("mapping.metadata_columns",
                                                {}),
              (std::vector<std::string>{"lang"}));
    EXPECT_TRUE(cfg.get<std::vector<std::string>>("mapping.categorical_columns",
                                                  {})
                  .empty());
}
