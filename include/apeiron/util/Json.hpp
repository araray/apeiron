// include/apeiron/util/Json.hpp
// ============================================================================
// Apeiron — Compact JSON Emission Helpers (T2-12)
// ============================================================================
//
// Hand-rolled JSON *writer* support for the machine-parseable output paths
// (`aprn cql --json`, `aprn export --format json`). No external JSON
// dependency is introduced (the settled repo policy; the metadata blobs in
// Ingest.cpp go through confy's value dump, and this header is the small
// shared writer for everything the CLI itself emits, so the escaping rules
// live in exactly one place). String escaping mirrors the TOML/JSON escape
// set already used by SchemaDiscoverer.cpp's toml_quote(): quotes,
// backslashes, the five short escapes, and every other control byte as
// \u00XX. Well-formed UTF-8 passes through untouched; a byte that does not
// begin or continue a well-formed sequence (RFC 3629: no overlong forms,
// surrogates or code points past U+10FFFF) is written as U+FFFD, so the
// output is always valid JSON even when stored text is not UTF-8.
//
// Numbers use std::to_chars shortest round-trip form (e.g. 0.5f -> "0.5"),
// and non-finite floats serialize as null (JSON has no NaN/Infinity token).
//
// edge_type_name() is a presentation table keyed on the RAW edge-type
// value (not the enum constant), so it stays correct while the EdgeType
// enum grows: value 4 is already mapped to "Manual" (sibling work package
// adds that enumerator), and anything beyond the table prints "Unknown",
// matching the text formatter's vocabulary.
//
// Header-only; depends on the standard library only.
//
// ============================================================================

#pragma once

#include <charconv>
#include <cmath>
#include <cstdint>
#include <string>
#include <string_view>

namespace apeiron::util {

// ---- Scalar emission ---------------------------------------------------------

/// Length of the well-formed UTF-8 sequence at `s[i]` (a lead byte >= 0x80),
/// or 0 when it is not one (RFC 3629 Table 3-7).
inline std::size_t utf8_sequence_length(std::string_view s, std::size_t i) {
    const auto b = [&](std::size_t k) { return i + k < s.size() ? static_cast<unsigned char>(s[i + k]) : 0u; };
    const unsigned c0 = b(0);
    const auto cont = [&](std::size_t k, unsigned lo = 0x80, unsigned hi = 0xBF) {
        const unsigned c = b(k);
        return i + k < s.size() && c >= lo && c <= hi;
    };
    if (c0 >= 0xC2 && c0 <= 0xDF) return cont(1) ? 2 : 0;
    if (c0 == 0xE0) return cont(1, 0xA0) && cont(2) ? 3 : 0;
    if ((c0 >= 0xE1 && c0 <= 0xEC) || c0 == 0xEE || c0 == 0xEF) return cont(1) && cont(2) ? 3 : 0;
    if (c0 == 0xED) return cont(1, 0x80, 0x9F) && cont(2) ? 3 : 0;
    if (c0 == 0xF0) return cont(1, 0x90) && cont(2) && cont(3) ? 4 : 0;
    if (c0 >= 0xF1 && c0 <= 0xF3) return cont(1) && cont(2) && cont(3) ? 4 : 0;
    if (c0 == 0xF4) return cont(1, 0x80, 0x8F) && cont(2) && cont(3) ? 4 : 0;
    return 0;
}

/// Append `s` to `out` as the *contents* of a JSON string (no quotes):
/// escaped per RFC 8259 (control bytes as \u00XX, 0x7F included for
/// consumer safety, well-formed UTF-8 untouched, any other byte U+FFFD).
inline void json_escape(std::string_view s, std::string& out) {
    for (std::size_t i = 0; i < s.size(); ++i) {
        const char c = s[i];
        if (static_cast<unsigned char>(c) >= 0x80) {
            const std::size_t n = utf8_sequence_length(s, i);
            if (n == 0) {
                out += "\xEF\xBF\xBD";
            } else {
                out.append(s.substr(i, n));
                i += n - 1;
            }
            continue;
        }
        switch (c) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b";  break;
            case '\f': out += "\\f";  break;
            case '\n': out += "\\n";  break;
            case '\r': out += "\\r";  break;
            case '\t': out += "\\t";  break;
            default: {
                const auto byte = static_cast<unsigned char>(c);
                if (byte < 0x20 || byte == 0x7F) {
                    static constexpr char kHex[] = "0123456789ABCDEF";
                    out += "\\u00";
                    out += kHex[(byte >> 4) & 0x0F];
                    out += kHex[byte & 0x0F];
                } else {
                    out += c;
                }
            }
        }
    }
}

/// Quote + escape `s` as a complete JSON string literal.
inline std::string json_quote(std::string_view s) {
    std::string out;
    out.reserve(s.size() + 2);
    out += '"';
    json_escape(s, out);
    out += '"';
    return out;
}

/// Shortest round-trip JSON number form of a double (no trailing zeros).
/// Non-finite values (JSON has no NaN/Infinity) become "null".
inline std::string json_number(double v) {
    if (!std::isfinite(v)) return "null";
    char buf[40];
    auto res = std::to_chars(buf, buf + sizeof(buf), v);
    return std::string(buf, static_cast<std::size_t>(res.ptr - buf));
}

/// Shortest round-trip JSON number form of a float (keeps float precision:
/// 0.1f prints "0.1", not its double expansion).
inline std::string json_number(float v) {
    if (!std::isfinite(v)) return "null";
    char buf[40];
    auto res = std::to_chars(buf, buf + sizeof(buf), v);
    return std::string(buf, static_cast<std::size_t>(res.ptr - buf));
}

/// Presentation names for core::EdgeType values, keyed on the raw value so
/// the table tolerates enum growth (see file header). Out-of-range values
/// print "Unknown", matching QueryResult::format()'s vocabulary.
inline std::string edge_type_name(uint8_t type) {
    static constexpr std::string_view kNames[] = {
        "Original", "HNSW", "Hallucinated", "Physarum", "Manual",
    };
    if (type < static_cast<uint8_t>(std::size(kNames))) {
        return std::string(kNames[type]);
    }
    return "Unknown";
}

// ---- CSV emission (T2-15 EXPORT) -------------------------------------------

/// RFC 4180 CSV field: quote only when the text holds a quote, comma,
/// CR or LF, doubling embedded quotes; unquoted otherwise.
inline std::string csv_field(std::string_view s) {
    const bool needs_quotes =
        s.find_first_of(",\"\r\n") != std::string_view::npos;
    if (!needs_quotes) return std::string(s);
    std::string out;
    out.reserve(s.size() + 2);
    out += '"';
    for (char c : s) {
        out += c;
        if (c == '"') out += '"';
    }
    out += '"';
    return out;
}

// ---- Streaming writer --------------------------------------------------------
//
// JsonWriter builds one compact JSON value with automatic comma placement:
//   JsonWriter w;
//   w.begin_object();
//   w.key("rows"); w.begin_array();
//   ... w.value(...) / nested containers ...
//   w.end_array();
//   w.end_object();
//   std::string out = w.take();

class JsonWriter {
public:
    void begin_object() { open('{'); }
    void end_object()   { close('}'); }
    void begin_array()   { open('['); }
    void end_array()     { close(']'); }

    /// Object member key. Must be followed by the member's value.
    void key(std::string_view k) {
        maybe_comma();
        out_ += json_quote(k);
        out_ += ':';
        pending_value_ = true;
    }

    void value(std::string_view v) { scalar(json_quote(v)); }
    void value(const char* v)      { scalar(json_quote(v)); }
    void value(bool v)             { scalar(v ? "true" : "false"); }
    void value(std::int32_t v)     { scalar(std::to_string(v)); }
    void value(std::uint32_t v)    { scalar(std::to_string(v)); }
    void value(std::int64_t v)     { scalar(std::to_string(v)); }
    void value(std::uint64_t v)    { scalar(std::to_string(v)); }
    void value(float v)            { scalar(json_number(v)); }
    void value(double v)           { scalar(json_number(v)); }

    void null_value() { scalar("null"); }

    /// Append a pre-rendered JSON token (e.g. a nested row built by another
    /// JsonWriter). No escaping is applied.
    void raw(std::string_view v) { scalar(v); }

    [[nodiscard]] const std::string& str() const noexcept { return out_; }
    [[nodiscard]] std::string take() { return std::move(out_); }

private:
    void open(char c) {
        maybe_comma();
        out_ += c;
        pending_value_ = false;
    }

    void close(char c) {
        out_ += c;
        pending_value_ = false;
        need_comma_ = true;
    }

    /// Append a complete token, handling the comma that may precede it.
    void scalar(std::string_view token) {
        maybe_comma();
        out_ += token;
        need_comma_ = true;
        pending_value_ = false;
    }

    void maybe_comma() {
        if (need_comma_ && !pending_value_) out_ += ',';
        need_comma_ = false;
    }

    std::string out_;
    /// True right after key(): the next token is the member's value and
    /// never takes a comma.
    bool pending_value_ = false;
    bool need_comma_ = false;
};

} // namespace apeiron::util
