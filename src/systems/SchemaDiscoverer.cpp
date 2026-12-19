// src/systems/SchemaDiscoverer.cpp
// ============================================================================
// Apeiron — Schema Discovery Implementation (T2-06)
// ============================================================================
//
// Sampling schema analysis for `aprn analyze`. Reuses Ingest's format
// detection (detect_format), CSV row splitting (parse_csv_row) and the
// per-format text extraction (read_documents) — no external parser
// dependency (settled deviation, see SchemaDiscoverer.hpp). JSON lines are
// walked by a hand-rolled typed scanner below, in the same style as
// Ingest.cpp's JsonScanner: recursive descent, structure-aware, stops at the
// first malformed token.
//
// ============================================================================

#include "apeiron/systems/SchemaDiscoverer.hpp"
#include "apeiron/systems/Ingest.hpp"

#include <algorithm>
#include <cctype>
#include <charconv>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <functional>
#include <istream>
#include <iterator>
#include <string>
#include <string_view>
#include <system_error>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace apeiron::systems {

namespace {

// ---- tunables ---------------------------------------------------------------

/// Values above this size are not retained for distinct/uniqueness tracking
/// (bounded memory; oversized values are never IDs and never categorical).
constexpr std::size_t kMaxDistinctValueBytes = 4096;

/// Whole-file JSON documents are buffered before scanning; larger files are
/// rejected (JSONL/CSV stream line by line and are not affected).
constexpr std::uint64_t kMaxJsonDocBytes = 64ULL * 1024ULL * 1024ULL;

/// TOML column the inline `#` comments are aligned to.
constexpr std::size_t kTomlCommentCol = 40;

/// Sentinel for header positions that map to no column.
constexpr std::size_t kNoColumn = static_cast<std::size_t>(-1);

// ---- small text helpers ------------------------------------------------------

std::string_view trim_view(std::string_view s) noexcept {
    while (!s.empty() && std::isspace(static_cast<unsigned char>(s.front())))
        s.remove_prefix(1);
    while (!s.empty() && std::isspace(static_cast<unsigned char>(s.back())))
        s.remove_suffix(1);
    return s;
}

/// Shortest round-trip text form of a double (canonical distinct-set key, so
/// "1.0", "1.00" and "1e0" collide as the same value).
std::string double_to_key(double v) {
    char buf[64];
    auto res = std::to_chars(buf, buf + sizeof(buf), v);
    return std::string(buf, static_cast<std::size_t>(res.ptr - buf));
}

/// Escape a string as a TOML basic string (with quotes).
std::string toml_quote(std::string_view s) {
    std::string out;
    out.reserve(s.size() + 2);
    out += '"';
    for (char c : s) {
        switch (c) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b";  break;
            case '\f': out += "\\f";  break;
            case '\n': out += "\\n";  break;
            case '\r': out += "\\r";  break;
            case '\t': out += "\\t";  break;
            default:
                if (static_cast<unsigned char>(c) < 0x20 ||
                    static_cast<unsigned char>(c) == 0x7F) {
                    char hex[8];
                    std::snprintf(hex, sizeof(hex), "\\u%04X",
                                 static_cast<unsigned>(
                                     static_cast<unsigned char>(c)));
                    out += hex;
                } else {
                    out += c;
                }
        }
    }
    out += '"';
    return out;
}

/// Append `key = value` plus a `#` comment aligned to kTomlCommentCol.
void append_toml_kv(std::string& out, std::string_view key,
                    std::string_view value, std::string_view comment) {
    out += key;
    out += " = ";
    out += value;
    if (!comment.empty()) {
        std::size_t written = key.size() + 3 + value.size();
        while (written < kTomlCommentCol) {
            out += ' ';
            ++written;
        }
        out += "# ";
        out += comment;
    }
    out += '\n';
}

/// Append `key = ["a", "b"]` plus an aligned `#` comment.
void append_toml_array_kv(std::string& out, std::string_view key,
                          const std::vector<std::string>& values,
                          std::string_view comment) {
    std::string value = "[";
    for (std::size_t i = 0; i < values.size(); ++i) {
        if (i > 0) value += ", ";
        value += toml_quote(values[i]);
    }
    value += ']';
    append_toml_kv(out, key, value, comment);
}

/// The [source] format token for an input format. PDF extracts to plain
/// text via pdftotext and is reported as "txt" (the pinned format
/// vocabulary has no "pdf").
std::string_view format_token(InputFormat format) noexcept {
    switch (format) {
        case InputFormat::CSV:     return "csv";
        case InputFormat::JSONL:   return "jsonl";
        case InputFormat::JSON:    return "json";
        case InputFormat::Markdown: return "md";
        case InputFormat::HTML:    return "html";
        case InputFormat::PlainText:
        case InputFormat::PDF:    return "txt";
    }
    return "txt";
}

// ---- kind promotion ---------------------------------------------------------

/// Widening promotion: Int -> Double -> String, with String absorbing
/// everything else. FloatArray survives only while every observation is a
/// numeric array; Boolean survives only while every observation is boolean.
ColumnKind promote(ColumnKind current, ColumnKind observed) {
    switch (current) {
        case ColumnKind::Empty:
            return observed;
        case ColumnKind::Boolean:
            return observed == ColumnKind::Boolean ? ColumnKind::Boolean
                                                   : ColumnKind::String;
        case ColumnKind::Int:
            if (observed == ColumnKind::Int) return ColumnKind::Int;
            return observed == ColumnKind::Double ? ColumnKind::Double
                                                  : ColumnKind::String;
        case ColumnKind::Double:
            return (observed == ColumnKind::Int ||
                    observed == ColumnKind::Double)
                       ? ColumnKind::Double
                       : ColumnKind::String;
        case ColumnKind::FloatArray:
            return observed == ColumnKind::FloatArray ? ColumnKind::FloatArray
                                                       : ColumnKind::String;
        case ColumnKind::String:
            return ColumnKind::String;
    }
    return ColumnKind::String;
}

/// An ID-pattern value: an optionally signed run of digits, or a UUID
/// (8-4-4-4-12 hex digits, either case, optionally braced).
bool looks_like_id(std::string_view v) {
    if (v.size() >= 2 && v.front() == '{' && v.back() == '}') v = v.substr(1, v.size() - 2);
    if (v.size() == 36) {
        for (std::size_t i = 0; i < 36; ++i) {
            const bool dash = i == 8 || i == 13 || i == 18 || i == 23;
            if (dash ? v[i] != '-' : std::isxdigit(static_cast<unsigned char>(v[i])) == 0) return false;
        }
        return true;
    }
    if (!v.empty() && (v.front() == '-' || v.front() == '+')) v.remove_prefix(1);
    return !v.empty() && std::all_of(v.begin(), v.end(), [](char c) {
        return std::isdigit(static_cast<unsigned char>(c)) != 0;
    });
}

// ---- column accumulator -----------------------------------------------------

/// Per-column aggregates built while sampling. Memory is bounded by the
/// row cap: only stats and (capped) distinct sets are retained, never rows.
class ColumnTable {
public:
    std::size_t ensure(std::string_view name) {
        auto [it, inserted] =
            index_.try_emplace(std::string(name), columns_.size());
        if (inserted) {
            ColumnStats st;
            st.name = std::string(name);
            columns_.push_back(std::move(st));
            distinct_.emplace_back();
        }
        return it->second;
    }

    void observe_null(std::size_t col) {
        ++columns_[col].null_count;
    }

    /// Observe one scalar value. `len` feeds the text-length stats (0 = this
    /// observation carries no text, e.g. a number or a stringified
    /// object); `distinct_key` feeds uniqueness/cardinality.
    void observe_value(std::size_t col, ColumnKind kind, std::size_t len,
                       std::string_view distinct_key) {
        ColumnStats& st = columns_[col];
        st.kind = promote(st.kind, kind);
        ++st.rows_seen;
        if (kind != ColumnKind::Int &&
            !(kind == ColumnKind::String && looks_like_id(distinct_key))) {
            st.id_pattern = false;
        }
        if (len > 0) {
            st.total_len += len;
            st.max_len = std::max(st.max_len, len);
            ++st.string_rows;
        }
        if (kind != ColumnKind::FloatArray &&
            distinct_key.size() <= kMaxDistinctValueBytes) {
            if (!distinct_[col].insert(std::string(distinct_key)).second) {
                st.all_unique = false;
            }
        }
    }

    /// Observe one numeric-array value (embedding candidate shape).
    void observe_array(std::size_t col, std::size_t array_len) {
        ColumnStats& st = columns_[col];
        st.id_pattern = false;
        st.kind = promote(st.kind, ColumnKind::FloatArray);
        ++st.rows_seen;
        if (st.array_len == 0) {
            st.array_len = array_len;
        } else if (array_len != st.array_len) {
            st.array_len_consistent = false;
        }
    }

    /// Classify columns and produce the mapping.
    SchemaMapping finalize(std::string_view format, std::size_t rows_sampled,
                           const SchemaDiscoverer::Options& options) {
        for (std::size_t i = 0; i < columns_.size(); ++i) {
            columns_[i].distinct = distinct_[i].size();
        }

        SchemaMapping mapping;
        mapping.format = std::string(format);
        mapping.rows_sampled = rows_sampled;
        mapping.columns = std::move(columns_);

        // Primary key: first 100%-unique column whose every value matches
        // an ID pattern, an integer or a UUID (spec, Schema Discovery: ID
        // columns), in file order. A unique prose column is not a key: it
        // used to win here and was then refused as the text column.
        for (const auto& st : mapping.columns) {
            if ((st.kind == ColumnKind::Int ||
                 st.kind == ColumnKind::String) && st.id_pattern &&
                st.rows_seen >= options.min_key_rows && st.all_unique) {
                mapping.primary_key = st.name;
                break;
            }
        }

        // Text column: longest average length among String columns that
        // actually carry text (the primary key never doubles as text).
        std::size_t best_text = mapping.columns.size();
        double best_mean = 0.0;
        for (std::size_t i = 0; i < mapping.columns.size(); ++i) {
            const auto& st = mapping.columns[i];
            if (st.kind != ColumnKind::String || st.string_rows == 0) continue;
            if (!mapping.primary_key.empty() && st.name == mapping.primary_key) {
                continue;
            }
            const double mean = st.mean_len();
            if (best_text == mapping.columns.size() || mean > best_mean) {
                best_text = i;
                best_mean = mean;
            }
        }
        if (best_text != mapping.columns.size()) {
            mapping.text_column = mapping.columns[best_text].name;
        }

        // Embedding candidate: first float-array column, preferring a
        // dimension-consistent one with >= 2 elements.
        std::size_t embedding = mapping.columns.size();
        std::size_t embedding_fallback = mapping.columns.size();
        for (std::size_t i = 0; i < mapping.columns.size(); ++i) {
            const auto& st = mapping.columns[i];
            if (st.kind != ColumnKind::FloatArray) continue;
            if (embedding_fallback == mapping.columns.size()) {
                embedding_fallback = i;
            }
            if (st.array_len >= 2 && st.array_len_consistent &&
                embedding == mapping.columns.size()) {
                embedding = i;
            }
        }
        if (embedding == mapping.columns.size()) {
            embedding = embedding_fallback;
        }
        if (embedding != mapping.columns.size()) {
            mapping.embedding_column = mapping.columns[embedding].name;
        }

        // Categorical: low-cardinality String columns (<5% distinct).
        for (const auto& st : mapping.columns) {
            if (st.kind != ColumnKind::String || st.rows_seen == 0) continue;
            if (st.name == mapping.text_column) continue;
            const double ratio = static_cast<double>(st.distinct) /
                                 static_cast<double>(st.rows_seen);
            if (ratio < options.categorical_max_ratio) {
                mapping.categorical_columns.push_back(st.name);
            }
        }

        // Metadata: every remaining column, in file order.
        for (const auto& st : mapping.columns) {
            if (st.name == mapping.primary_key ||
                st.name == mapping.text_column ||
                st.name == mapping.embedding_column) {
                continue;
            }
            if (std::find(mapping.categorical_columns.begin(),
                         mapping.categorical_columns.end(),
                         st.name) != mapping.categorical_columns.end()) {
                continue;
            }
            mapping.metadata_columns.push_back(st.name);
        }

        return mapping;
    }

private:
    std::unordered_map<std::string, std::size_t> index_;
    std::vector<ColumnStats> columns_;
    std::vector<std::unordered_set<std::string>> distinct_;
};

// ---- typed JSON scanning -----------------------------------------------------
//
// One observation extracted from a JSON value at row level. `text` carries
// the unescaped string (String), the canonical number (Int/Double), the
// literal ("true"/"false", Boolean) or the trimmed raw source slice (Other:
// nested objects and non-numeric arrays, capped at kMaxDistinctValueBytes).
// FloatArray only sets `array_len`.

struct JsonValue {
    enum class Kind : std::uint8_t {
        Null, Boolean, Int, Double, String, FloatArray, Other,
    };
    Kind kind = Kind::Null;
    std::string text;
    std::size_t array_len = 0;
};

/// Classify a fully-consumed number token as Int (no fraction/exponent and in
/// int64 range) or Double. @returns false when `tok` is not a number.
bool classify_number(std::string_view tok, JsonValue::Kind& kind,
                    std::string& key) {
    if (tok.find_first_of(".eE") == std::string_view::npos) {
        std::int64_t i = 0;
        auto res = std::from_chars(tok.data(), tok.data() + tok.size(), i);
        if (res.ec == std::errc{} && res.ptr == tok.data() + tok.size()) {
            kind = JsonValue::Kind::Int;
            key = std::to_string(i);
            return true;
        }
    }
    double d = 0.0;
    auto res = std::from_chars(tok.data(), tok.data() + tok.size(), d);
    if (res.ec == std::errc{} && res.ptr == tok.data() + tok.size()) {
        kind = JsonValue::Kind::Double;
        key = double_to_key(d);
        return true;
    }
    return false;
}

/// Hand-rolled typed JSON scanner (Ingest.cpp JsonScanner style). No DOM is
/// built: row-level object members are classified on the fly and handed
/// to a sink; everything deeper is skipped structurally.
class TypedJsonScanner {
public:
    using Sink = std::function<void(std::string_view, const JsonValue&)>;

    TypedJsonScanner(std::string_view json, Sink sink)
        : json_(json), sink_(std::move(sink)) {}

    /// Scan one top-level value as a row: fires the sink for every member of
    /// a top-level object. Non-object top-level values produce no columns.
    /// The whole line must be consumed — trailing garbage is malformed.
    /// @returns false when the input is malformed.
    bool scan_row() {
        skip_ws();
        if (pos_ >= json_.size()) return false;
        if (json_[pos_] == '{') {
            if (!parse_row_object()) return false;
        } else if (!skip_value()) {
            return false;
        }
        skip_ws();
        return pos_ == json_.size();
    }

    /// Scan a whole-file JSON document. A top-level array yields one row per
    /// element (object elements fire the sink); a top-level object is a
    /// single row; anything else is a single column-less row.
    ///
    /// @param rows     Rows consumed so far (in/out).
    /// @param row_cap  Sampling cap; scanning stops once reached.
    /// @returns       false when the document is malformed.
    bool scan_document(std::size_t& rows, std::size_t row_cap) {
        skip_ws();
        if (pos_ >= json_.size()) return false;

        if (json_[pos_] == '[') {
            ++pos_;  // consume '['
            skip_ws();
            if (pos_ < json_.size() && json_[pos_] == ']') return true;
            for (;;) {
                skip_ws();
                if (pos_ >= json_.size()) return false;
                if (json_[pos_] == '{') {
                    if (!parse_row_object()) return false;
                } else {
                    if (!skip_value()) return false;
                }
                ++rows;
                if (rows >= row_cap) return true;  // sampling cap reached
                skip_ws();
                if (pos_ >= json_.size()) return false;
                if (json_[pos_] == ',') {
                    ++pos_;
                    continue;
                }
                return json_[pos_] == ']';
            }
        }

        if (json_[pos_] == '{') {
            if (!parse_row_object()) return false;
            rows = 1;
            return true;
        }
        if (!skip_value()) return false;
        rows = 1;
        return true;
    }

private:
    static constexpr std::size_t kMaxDepth = 128;

    void skip_ws() noexcept {
        while (pos_ < json_.size() &&
               std::isspace(static_cast<unsigned char>(json_[pos_]))) {
            ++pos_;
        }
    }

    bool scan_literal(std::string_view lit) {
        if (json_.substr(pos_).starts_with(lit)) {
            pos_ += lit.size();
            return true;
        }
        return false;
    }

    /// Scan the JSON string at pos_ (points at the opening quote), appending
    /// the unescaped value to `value` (Ingest.cpp JsonScanner semantics,
    /// including \uXXXX surrogate pairs re-encoded as UTF-8).
    bool scan_string(std::string& value) {
        ++pos_;  // consume opening '"'
        while (pos_ < json_.size()) {
            char c = json_[pos_];
            if (c == '"') {
                ++pos_;
                return true;
            }
            if (c != '\\') {
                value += c;
                ++pos_;
                continue;
            }
            ++pos_;
            if (pos_ >= json_.size()) return false;
            switch (json_[pos_]) {
                case '"':  value += '"';  ++pos_; break;
                case '\\': value += '\\'; ++pos_; break;
                case '/':  value += '/';  ++pos_; break;
                case 'b':  value += '\b'; ++pos_; break;
                case 'f':  value += '\f'; ++pos_; break;
                case 'n':  value += '\n'; ++pos_; break;
                case 'r':  value += '\r'; ++pos_; break;
                case 't':  value += '\t'; ++pos_; break;
                case 'u':  if (!scan_unicode_escape(value)) return false; break;
                default:   value += json_[pos_]; ++pos_; break;
            }
        }
        return false;  // unterminated string
    }

    bool scan_unicode_escape(std::string& value) {
        std::uint32_t cp = 0;
        if (!read_hex4(pos_ + 1, cp)) return false;
        pos_ += 5;  // consume "\uXXXX"
        if (cp >= 0xD800 && cp <= 0xDBFF &&
            pos_ + 1 < json_.size() && json_[pos_] == '\\' &&
            json_[pos_ + 1] == 'u') {
            std::uint32_t lo = 0;
            if (read_hex4(pos_ + 2, lo) && lo >= 0xDC00 && lo <= 0xDFFF) {
                cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
                pos_ += 6;  // consume the low-surrogate escape
            }
        }
        append_utf8(value, cp);
        return true;
    }

    [[nodiscard]] bool read_hex4(std::size_t at,
                                std::uint32_t& cp) const {
        if (at + 4 > json_.size()) return false;
        cp = 0;
        for (std::size_t i = 0; i < 4; ++i) {
            char h = json_[at + i];
            cp <<= 4;
            if (h >= '0' && h <= '9') {
                cp |= static_cast<std::uint32_t>(h - '0');
            } else if (h >= 'a' && h <= 'f') {
                cp |= static_cast<std::uint32_t>(h - 'a' + 10);
            } else if (h >= 'A' && h <= 'F') {
                cp |= static_cast<std::uint32_t>(h - 'A' + 10);
            } else {
                return false;
            }
        }
        return true;
    }

    static void append_utf8(std::string& out, std::uint32_t cp) {
        if (cp < 0x80) {
            out += static_cast<char>(cp);
        } else if (cp < 0x800) {
            out += static_cast<char>(0xC0 | (cp >> 6));
            out += static_cast<char>(0x80 | (cp & 0x3F));
        } else if (cp < 0x10000) {
            out += static_cast<char>(0xE0 | (cp >> 12));
            out += static_cast<char>(0x80 | ((cp >> 6) & 0x3F));
            out += static_cast<char>(0x80 | (cp & 0x3F));
        } else {
            out += static_cast<char>(0xF0 | (cp >> 18));
            out += static_cast<char>(0x80 | ((cp >> 12) & 0x3F));
            out += static_cast<char>(0x80 | ((cp >> 6) & 0x3F));
            out += static_cast<char>(0x80 | (cp & 0x3F));
        }
    }

    /// Parse the object at pos_ (points at '{') as a row: every member value
    /// is classified and fired at the sink. Containers nested inside
    /// member values are skipped structurally and surface as Other.
    bool parse_row_object() {
        if (depth_ >= kMaxDepth) return false;
        ++depth_;
        ++pos_;  // consume '{'
        skip_ws();
        while (pos_ < json_.size() && json_[pos_] != '}') {
            skip_ws();
            if (pos_ >= json_.size() || json_[pos_] != '"') return false;
            std::string key;
            if (!scan_string(key)) return false;
            skip_ws();
            if (pos_ >= json_.size() || json_[pos_] != ':') return false;
            ++pos_;
            if (!parse_row_member(key)) return false;
            skip_ws();
            if (pos_ < json_.size() && json_[pos_] == ',') {
                ++pos_;
                continue;
            }
            break;
        }
        skip_ws();
        if (pos_ >= json_.size() || json_[pos_] != '}') return false;
        ++pos_;
        --depth_;
        return true;
    }

    /// Classify one member value of a row object and fire the sink.
    bool parse_row_member(std::string_view key) {
        skip_ws();
        if (pos_ >= json_.size()) return false;

        JsonValue v;
        const std::size_t start = pos_;
        switch (json_[pos_]) {
            case '{':
                if (!skip_value()) return false;
                v.kind = JsonValue::Kind::Other;
                v.text = raw_slice(start);
                break;
            case '[':
                if (!classify_array(v)) return false;
                if (v.kind == JsonValue::Kind::Other) v.text = raw_slice(start);
                break;
            case '"':
                v.kind = JsonValue::Kind::String;
                if (!scan_string(v.text)) return false;
                break;
            case 't':
                if (!scan_literal("true")) return false;
                v.kind = JsonValue::Kind::Boolean;
                v.text = "true";
                break;
            case 'f':
                if (!scan_literal("false")) return false;
                v.kind = JsonValue::Kind::Boolean;
                v.text = "false";
                break;
            case 'n':
                if (!scan_literal("null")) return false;
                v.kind = JsonValue::Kind::Null;
                break;
            default: {
                JsonValue::Kind nk = JsonValue::Kind::Null;
                std::string number_key;
                if (!scan_number_token(nk, number_key)) return false;
                v.kind = nk;
                v.text = std::move(number_key);
                break;
            }
        }
        sink_(key, v);
        return true;
    }

    /// Trimmed (and size-capped) raw source slice of the value just parsed.
    std::string raw_slice(std::size_t start) {
        auto raw = trim_view(json_.substr(start, pos_ - start));
        if (raw.size() > kMaxDistinctValueBytes) {
            raw = raw.substr(0, kMaxDistinctValueBytes);
        }
        return std::string(raw);
    }

    /// Consume the number token at pos_ and classify it.
    bool scan_number_token(JsonValue::Kind& kind, std::string& key) {
        const std::size_t start = pos_;
        while (pos_ < json_.size()) {
            char c = json_[pos_];
            if ((c >= '0' && c <= '9') || c == '-' || c == '+' ||
                c == '.' || c == 'e' || c == 'E') {
                ++pos_;
                continue;
            }
            break;
        }
        if (pos_ == start) return false;
        return classify_number(json_.substr(start, pos_ - start), kind, key);
    }

    /// Consume the array at pos_ (points at '['). All-numeric arrays with at
    /// least one element classify as FloatArray; everything else (and empty
    /// arrays, which count as null) is left to the caller as Other/null.
    bool classify_array(JsonValue& v) {
        if (depth_ >= kMaxDepth) return false;
        ++depth_;
        ++pos_;  // consume '['
        skip_ws();
        if (pos_ < json_.size() && json_[pos_] == ']') {
            ++pos_;
            --depth_;
            v.kind = JsonValue::Kind::Null;  // [] ~ missing value
            return true;
        }
        std::size_t elements = 0;
        bool all_numeric = true;
        for (;;) {
            skip_ws();
            if (pos_ >= json_.size()) return false;
            if (json_[pos_] == ']') break;
            if (all_numeric) {
                const std::size_t before = pos_;
                JsonValue::Kind nk = JsonValue::Kind::Null;
                std::string unused_key;
                if (scan_number_token(nk, unused_key)) {
                    ++elements;
                } else if (pos_ == before) {
                    all_numeric = false;  // non-numeric element: skip it
                    if (!skip_value()) return false;
                } else {
                    return false;  // numeric-looking but malformed token
                }
            } else {
                if (!skip_value()) return false;
            }
            skip_ws();
            if (pos_ >= json_.size()) return false;
            if (json_[pos_] == ',') {
                ++pos_;
                continue;
            }
            break;  // must be ']' (checked below)
        }
        if (pos_ >= json_.size() || json_[pos_] != ']') return false;
        ++pos_;
        --depth_;
        if (all_numeric && elements > 0) {
            v.kind = JsonValue::Kind::FloatArray;
            v.array_len = elements;
        } else {
            v.kind = JsonValue::Kind::Other;
        }
        return true;
    }

    /// Structural skip of any JSON value (depth-capped).
    bool skip_value() {
        if (depth_ >= kMaxDepth) return false;
        skip_ws();
        if (pos_ >= json_.size()) return false;
        switch (json_[pos_]) {
            case '{':
            case '[':
                return skip_container();
            case '"': {
                std::string ignored;
                return scan_string(ignored);
            }
            case 't': return scan_literal("true");
            case 'f': return scan_literal("false");
            case 'n': return scan_literal("null");
            default: {
                JsonValue::Kind nk = JsonValue::Kind::Null;
                std::string ignored_key;
                return scan_number_token(nk, ignored_key);
            }
        }
    }

    /// Structural skip of one object/array body.
    bool skip_container() {
        if (depth_ >= kMaxDepth) return false;
        ++depth_;
        const char open = json_[pos_];
        const char close = (open == '{') ? '}' : ']';
        ++pos_;
        skip_ws();
        if (pos_ < json_.size() && json_[pos_] == close) {
            ++pos_;
            --depth_;
            return true;
        }
        for (;;) {
            skip_ws();
            if (pos_ >= json_.size()) return false;
            if (json_[pos_] == close) {
                ++pos_;
                --depth_;
                return true;
            }
            if (open == '{') {
                if (json_[pos_] != '"') return false;
                std::string member_key;
                if (!scan_string(member_key)) return false;
                skip_ws();
                if (pos_ >= json_.size() || json_[pos_] != ':') return false;
                ++pos_;
            }
            if (!skip_value()) return false;
            skip_ws();
            if (pos_ >= json_.size()) return false;
            if (json_[pos_] == ',') {
                ++pos_;
                continue;
            }
            if (json_[pos_] == close) {
                ++pos_;
                --depth_;
                return true;
            }
            return false;
        }
    }

    std::string_view json_;
    Sink sink_;
    std::size_t pos_ = 0;
    std::size_t depth_ = 0;
};

/// Buffered row-observation sink. Scanner observations accumulate in
/// `pending` and reach the column table only via commit(), so a malformed
/// JSONL line (or a malformed JSON document) leaves no partial rows behind.
struct JsonSink {
    explicit JsonSink(ColumnTable& t) : table(t) {}

    ColumnTable& table;
    std::vector<std::pair<std::string, JsonValue>> pending;

    void operator()(std::string_view key, const JsonValue& v) {
        pending.emplace_back(std::string(key), v);
    }

    /// Commit every buffered observation to the column table.
    void commit() {
        for (const auto& [key, v] : pending) {
            const std::size_t col = table.ensure(key);
            switch (v.kind) {
                case JsonValue::Kind::Null:
                    table.observe_null(col);
                    break;
                case JsonValue::Kind::Boolean:
                case JsonValue::Kind::Int:
                case JsonValue::Kind::Double:
                    // text carries the canonical distinct key; no text length.
                    table.observe_value(col, column_kind_of(v.kind), 0, v.text);
                    break;
                case JsonValue::Kind::String:
                    table.observe_value(col, ColumnKind::String, v.text.size(),
                                        v.text);
                    break;
                case JsonValue::Kind::FloatArray:
                    table.observe_array(col, v.array_len);
                    break;
                case JsonValue::Kind::Other:
                    // Nested object / non-numeric array: promotes as String,
                    // but contributes no text length (it is not a text
                    // document); the capped raw slice is the distinct key.
                    table.observe_value(col, ColumnKind::String, 0, v.text);
                    break;
            }
        }
        pending.clear();
    }

    static ColumnKind column_kind_of(JsonValue::Kind k) noexcept {
        switch (k) {
            case JsonValue::Kind::Boolean: return ColumnKind::Boolean;
            case JsonValue::Kind::Int:     return ColumnKind::Int;
            case JsonValue::Kind::Double:  return ColumnKind::Double;
            default:                        return ColumnKind::String;
        }
    }
};

// ---- format samplers --------------------------------------------------------

/// Classify one trimmed CSV field (Int -> Double -> String, spec chain).
void observe_csv_field(ColumnTable& table, std::size_t col,
                       std::string_view field) {
    // A cell ingestion reads as a vector (bracketed, or two or more
    // numbers) is an array here too, so the emitted embedding_column is
    // the column ingest would treat as vectors (spec: JSON arrays of
    // floats are embedding candidates).
    if (auto v = csv_float_array(field)) {
        table.observe_array(col, v->size());
        return;
    }
    ColumnKind kind = ColumnKind::String;
    std::string key(field);
    if (field.find_first_of(".eE") == std::string_view::npos) {
        std::int64_t i = 0;
        auto res = std::from_chars(field.data(), field.data() + field.size(), i);
        if (res.ec == std::errc{} && res.ptr == field.data() + field.size()) {
            kind = ColumnKind::Int;
            key = std::to_string(i);
        }
    }
    if (kind == ColumnKind::String) {
        double d = 0.0;
        auto res = std::from_chars(field.data(), field.data() + field.size(), d);
        if (res.ec == std::errc{} && res.ptr == field.data() + field.size()) {
            kind = ColumnKind::Double;
            key = double_to_key(d);
        }
    }
    // CSV values are text underneath: the field always feeds text length.
    table.observe_value(col, kind, field.size(), key);
}

/// CSV: header row names the columns; data rows feed per-column stats.
std::expected<SchemaMapping, std::string>
analyze_csv(std::istream& in, InputFormat format,
           const SchemaDiscoverer::Options& options) {
    std::string line;
    if (!std::getline(in, line)) {
        return std::unexpected("Empty CSV file: no header row");
    }

    ColumnTable table;
    std::vector<std::size_t> cols;
    for (const auto& header : parse_csv_row(line)) {
        auto name = trim_view(header);
        cols.push_back(name.empty() ? kNoColumn : table.ensure(name));
    }

    std::size_t rows = 0;
    while (rows < options.max_rows && std::getline(in, line)) {
        if (line.empty()) continue;
        const auto fields = parse_csv_row(line);
        ++rows;
        for (std::size_t i = 0; i < cols.size(); ++i) {
            if (cols[i] == kNoColumn) continue;
            if (i >= fields.size()) {
                table.observe_null(cols[i]);
                continue;
            }
            auto field = trim_view(fields[i]);
            if (field.empty()) {
                table.observe_null(cols[i]);
                continue;
            }
            observe_csv_field(table, cols[i], field);
        }
    }
    return table.finalize(format_token(format), rows, options);
}

/// JSONL: one object per line; malformed lines are skipped entirely (their
/// partial observations are discarded, and they are not counted as rows).
std::expected<SchemaMapping, std::string>
analyze_jsonl(std::istream& in, InputFormat format,
             const SchemaDiscoverer::Options& options) {
    ColumnTable table;
    std::size_t rows = 0;
    std::string line;
    while (rows < options.max_rows && std::getline(in, line)) {
        if (line.empty()) continue;
        JsonSink sink{table};
        TypedJsonScanner scanner(
            line, [&sink](std::string_view key, const JsonValue& v) {
                sink(key, v);
            });
        if (!scanner.scan_row()) continue;
        sink.commit();
        ++rows;
    }
    return table.finalize(format_token(format), rows, options);
}

/// Whole-file JSON: top-level array = one row per element; object = one row.
std::expected<SchemaMapping, std::string>
analyze_json_document(const std::filesystem::path& path,
                     const SchemaDiscoverer::Options& options) {
    std::error_code ec;
    const auto file_size = std::filesystem::file_size(path, ec);
    if (!ec && file_size > kMaxJsonDocBytes) {
        return std::unexpected(
            "JSON file too large for schema analysis (> 64 MiB)");
    }

    std::ifstream in(path);
    if (!in) {
        return std::unexpected("Cannot open file: " + path.string());
    }
    std::string content{std::istreambuf_iterator<char>(in),
                        std::istreambuf_iterator<char>()};

    ColumnTable table;
    JsonSink sink{table};
    std::size_t rows = 0;
    TypedJsonScanner scanner(
        content, [&sink](std::string_view key, const JsonValue& v) {
            sink(key, v);
        });
    if (!scanner.scan_document(rows, options.max_rows)) {
        return std::unexpected("Malformed JSON document: " + path.string());
    }
    sink.commit();
    return table.finalize("json", rows, options);
}

/// Plain-text formats (.txt/.md/.html/.pdf): reuses Ingest's per-format text
/// extraction; the document is one row of a single synthetic "text" column.
std::expected<SchemaMapping, std::string>
analyze_text_document(const std::filesystem::path& path, InputFormat format,
                      const SchemaDiscoverer::Options& options) {
    auto docs = read_documents(path, format);
    if (!docs) {
        return std::unexpected(docs.error());
    }

    ColumnTable table;
    std::size_t rows = 0;
    if (!docs->empty()) {
        const std::size_t col = table.ensure("text");
        table.observe_value(col, ColumnKind::String, docs->front().size(),
                            docs->front());
        rows = 1;
    }
    return table.finalize(format_token(format), rows, options);
}

} // anonymous namespace

// ============================================================================
// Public API
// ============================================================================

const char* column_kind_name(ColumnKind kind) noexcept {
    switch (kind) {
        case ColumnKind::Empty:      return "empty";
        case ColumnKind::Boolean:    return "bool";
        case ColumnKind::Int:        return "int";
        case ColumnKind::Double:     return "double";
        case ColumnKind::FloatArray: return "float[]";
        case ColumnKind::String:     return "string";
    }
    return "string";
}

double ColumnStats::mean_len() const noexcept {
    if (string_rows == 0) return 0.0;
    return static_cast<double>(total_len) / static_cast<double>(string_rows);
}

std::string SchemaMapping::emit_toml() const {
    std::string out;
    out.reserve(256);
    out += "# emitted by: aprn analyze <file>\n";
    out += "[source]\n";
    append_toml_kv(out, "format", toml_quote(format),
                   "csv | jsonl | json | txt | md | html");
    append_toml_kv(out, "rows_sampled", std::to_string(rows_sampled), {});
    out += "\n[mapping]\n";
    append_toml_kv(out, "text_column", toml_quote(text_column),
                   "best long-text column");
    append_toml_kv(out, "embedding_column", toml_quote(embedding_column),
                   "float-array column; \"\" when none detected");
    append_toml_kv(out, "primary_key", toml_quote(primary_key),
                   "unique integer or UUID column; \"\" when none");
    append_toml_array_kv(out, "metadata_columns", metadata_columns,
                         "remaining typed columns");
    append_toml_array_kv(out, "categorical_columns", categorical_columns,
                         "low-cardinality string columns (<5% unique)");
    return out;
}

SchemaDiscoverer::SchemaDiscoverer(const Options& options)
    : options_(options) {}

std::expected<SchemaMapping, std::string>
SchemaDiscoverer::analyze(const std::filesystem::path& path) const {
    const InputFormat format = detect_format(path);
    std::ifstream in(path);
    if (!in) {
        return std::unexpected("Cannot open file: " + path.string());
    }

    switch (format) {
        case InputFormat::CSV:
            return analyze_csv(in, format, options_);
        case InputFormat::JSONL:
            return analyze_jsonl(in, format, options_);
        case InputFormat::JSON:
            return analyze_json_document(path, options_);
        default:
            // PlainText, Markdown, HTML, PDF — text extraction path.
            return analyze_text_document(path, format, options_);
    }
}

} // namespace apeiron::systems
