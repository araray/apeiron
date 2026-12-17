// src/core/GraphSnapshot.cpp
// ============================================================================
// Apeiron — GraphSnapshot implementation (Tier-3, viz spec §2.2)
// ============================================================================
//
// The viz interchange snapshot: construction from a live (read-only)
// ArenaSession plus the two wire formats (spec §2.2.3/§2.2.4):
//
//   - MessagePack (primary, .aprn-snap): map-based with string keys so the
//     schema can evolve — readers skip unknown keys, default absent optional
//     fields and only insist on version == 1.
//   - JSON (fallback, .aprn-snap.json): written through util::JsonWriter
//     (spec: "write manually", no JSON dependency) and read back by the
//     small recursive-descent parser below, which accepts exactly the shape
//     write_json() emits (plus benign extensions such as escaped
//     surrogates).
//
// Both wire formats decode through the same FieldDecoder template: each
// backend supplies overloaded primitives (find_member / as_u64 / as_float /
// as_str / type_name / is_object / is_array / array_size / array_at) and
// the templated struct decoders do the rest.
//
// Honest scope of from_session() (documented on the header too):
//   - sheaf_score is 0 for every node — SheafConsistency runs on demand
//     by callers, never inside the factory.
//   - edge conductivity/length are 0 — per-edge live values are not part
//     of the session contract yet.
//   - include_persistence / include_mapper copy the session's latest
//     complete HOMOLOGY / MAPPER result with its provenance (wave 98).
//   - arena_path stays empty — the caller/hook stamps the real path.
//   - event_log_image carries the session's recorded history as the
//     bounded EventLog tail (wave 13, §5.5) — empty when nothing was
//     recorded.
//
// Failure policy: writers throw std::runtime_error on IO failure (the
// MemoryMap precedent for void-returning IO); readers never throw — every
// failure path returns an error string, including truncated or corrupt
// files. The JSON text format cannot carry non-finite floats: util::
// json_number() writes them as null and the reader rejects a null in a
// float field rather than silently zeroing it. The MessagePack path
// round-trips floats bit-exactly.
//
// ============================================================================

#include "apeiron/core/GraphSnapshot.hpp"

#include "apeiron/ArenaSession.hpp"
#include "apeiron/systems/Curation.hpp"
#include "apeiron/systems/Mapper.hpp"
#include "apeiron/systems/PersistentHomology.hpp"
#include "apeiron/ui/ForceLayout.hpp"
#include "apeiron/util/Json.hpp"

// msgpack-c's own headers trip -Wsign-conversion inside sysdep.hpp's
// byte-swap macros (int64_t -> uint64_t), both when the adaptors compile
// and when pack/unpack templates are instantiated. The warning locations
// live in the header, so the suppression has to be active while it is
// being parsed; a pragma at the point of use does not reach them.
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wsign-conversion"
#include <msgpack.hpp>
#pragma GCC diagnostic pop

#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <limits>
#include <optional>
#include <set>
#include <sstream>
#include <tuple>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace apeiron::core {

namespace {

// Layout canvas for the pre-computed positions: the same pixel scale the
// headless renderer defaults to (viz spec §2.2 wants the snapshot to
// carry layout so a cold-start viz renders without recomputing).
constexpr uint32_t kSnapCanvasW     = 160;
constexpr uint32_t kSnapCanvasH     = 100;
constexpr float    kSnapCanvasMargin = 4.0f;

// Wave 13 (viz spec §5.5): the from_session event-history window. The
// IPC server rebuilds a FullSnapshot on EVERY Heartbeat answer and a
// wire frame must stay under the client's 1 MiB payload ceiling, so the
// embedded log is a bounded tail of the unbounded session log, not the
// log itself.
constexpr std::size_t kSnapshotEventBudgetBytes = 256u * 1024u;

/// First max_len bytes of `text`, cut back to a UTF-8 character boundary
/// (same rule as ArenaSession.cpp's clip_snippet).
[[nodiscard]] std::string clip_snippet(std::string_view text,
                                      std::size_t max_len) {
    if (text.size() <= max_len) return std::string(text);
    std::size_t cut = max_len;
    while (cut > 0 &&
           (static_cast<unsigned char>(text[cut]) & 0xC0u) == 0x80u) {
        --cut;
    }
    return std::string(text.substr(0, cut));
}

/// Text up to (not including) the first newline — the node "label".
[[nodiscard]] std::string_view first_line(std::string_view text) {
    const std::size_t nl = text.find('\n');
    return nl == std::string_view::npos ? text : text.substr(0, nl);
}

/// Read a whole file into a string; std::nullopt on open/read failure.
[[nodiscard]] std::optional<std::string> read_whole_file(
    const std::filesystem::path& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) return std::nullopt;
    std::ostringstream buffer;
    buffer << in.rdbuf();
    if (in.bad()) return std::nullopt;
    return buffer.str();
}

// ===========================================================================
// Backend primitives — MessagePack side
// ===========================================================================

[[nodiscard]] std::string type_name(msgpack::type::object_type t) {
    switch (t) {
        case msgpack::type::NIL:               return "nil";
        case msgpack::type::BOOLEAN:           return "boolean";
        case msgpack::type::POSITIVE_INTEGER:  return "a positive integer";
        case msgpack::type::NEGATIVE_INTEGER:  return "a negative integer";
        case msgpack::type::FLOAT32:          return "float32";
        case msgpack::type::FLOAT64:           return "float64";
        case msgpack::type::STR:                return "a string";
        case msgpack::type::BIN:                return "binary";
        case msgpack::type::ARRAY:              return "an array";
        case msgpack::type::MAP:                return "a map";
        case msgpack::type::EXT:                return "ext";
    }
    return "an unknown type";
}

[[nodiscard]] std::string type_name(const msgpack::object& o) {
    return type_name(o.type);
}

[[nodiscard]] bool is_null(const msgpack::object& o) {
    return o.type == msgpack::type::NIL;
}

[[nodiscard]] bool is_object(const msgpack::object& o) {
    return o.type == msgpack::type::MAP;
}

[[nodiscard]] bool is_array(const msgpack::object& o) {
    return o.type == msgpack::type::ARRAY;
}

[[nodiscard]] std::size_t array_size(const msgpack::object& o) {
    return o.via.array.size;
}

[[nodiscard]] const msgpack::object& array_at(const msgpack::object& o,
                                             std::size_t i) {
    return o.via.array.ptr[i];
}

[[nodiscard]] const msgpack::object* find_member(const msgpack::object& o,
                                                std::string_view key) {
    const msgpack::object_map& m = o.via.map;
    for (uint32_t i = 0; i < m.size; ++i) {
        const msgpack::object& k = m.ptr[i].key;
        if (k.type == msgpack::type::STR &&
            std::string_view(k.via.str.ptr, k.via.str.size) == key) {
            return &m.ptr[i].val;
        }
    }
    return nullptr;
}

[[nodiscard]] std::expected<uint64_t, std::string> as_u64(
    const msgpack::object& o) {
    if (o.type != msgpack::type::POSITIVE_INTEGER) {
        return std::unexpected("expected an unsigned integer, got " +
                               type_name(o.type));
    }
    return o.via.u64;
}

[[nodiscard]] std::expected<float, std::string> as_float(
    const msgpack::object& o) {
    switch (o.type) {
        case msgpack::type::FLOAT32:
        case msgpack::type::FLOAT64:
            return static_cast<float>(o.via.f64);
        case msgpack::type::POSITIVE_INTEGER:
            return static_cast<float>(o.via.u64);
        case msgpack::type::NEGATIVE_INTEGER:
            return static_cast<float>(o.via.i64);
        default:
            return std::unexpected("expected a number, got " +
                                   type_name(o.type));
    }
}

[[nodiscard]] std::expected<std::string, std::string> as_str(
    const msgpack::object& o) {
    if (o.type != msgpack::type::STR) {
        return std::unexpected("expected a string, got " + type_name(o.type));
    }
    return std::string(o.via.str.ptr, o.via.str.size);
}

// ===========================================================================
// Backend primitives — JSON side
// ===========================================================================

/// Minimal JSON value for the hand-rolled reader. Numbers keep their raw
/// token so integers round-trip through uint64_t exactly and floats
/// re-parse with strtof (bit-exact for our own to_chars output).
struct JsonValue {
    enum class Kind { Null, Bool, Int, Real, Str, Array, Object };

    Kind kind = Kind::Null;
    bool boolean = false;
    std::string scalar;  ///< Int/Real: the number token; Str: decoded bytes.
    std::vector<JsonValue> items;                    ///< Array elements.
    std::vector<std::pair<std::string, JsonValue>> members;  ///< Object.
};

[[nodiscard]] std::string type_name(const JsonValue& v) {
    switch (v.kind) {
        case JsonValue::Kind::Null:  return "null";
        case JsonValue::Kind::Bool:  return "a boolean";
        case JsonValue::Kind::Int:   return "an integer";
        case JsonValue::Kind::Real:  return "a real number";
        case JsonValue::Kind::Str:   return "a string";
        case JsonValue::Kind::Array: return "an array";
        case JsonValue::Kind::Object: return "an object";
    }
    return "an unknown type";
}

[[nodiscard]] bool is_null(const JsonValue& v) { return v.kind == JsonValue::Kind::Null; }

[[nodiscard]] bool is_object(const JsonValue& v) {
    return v.kind == JsonValue::Kind::Object;
}

[[nodiscard]] bool is_array(const JsonValue& v) {
    return v.kind == JsonValue::Kind::Array;
}

[[nodiscard]] std::size_t array_size(const JsonValue& v) {
    return v.items.size();
}

[[nodiscard]] const JsonValue& array_at(const JsonValue& v, std::size_t i) {
    return v.items[i];
}

[[nodiscard]] const JsonValue* find_member(const JsonValue& v,
                                         std::string_view key) {
    for (const auto& [name, value] : v.members) {
        if (name == key) return &value;
    }
    return nullptr;
}

[[nodiscard]] std::expected<uint64_t, std::string> as_u64(const JsonValue& v) {
    if (v.kind != JsonValue::Kind::Int) {
        return std::unexpected("expected an integer, got " + type_name(v));
    }
    errno = 0;
    const unsigned long long parsed =
        std::strtoull(v.scalar.c_str(), nullptr, 10);
    if (errno == ERANGE) {
        return std::unexpected("integer out of range: " + v.scalar);
    }
    return static_cast<uint64_t>(parsed);
}

[[nodiscard]] std::expected<float, std::string> as_float(const JsonValue& v) {
    if (v.kind != JsonValue::Kind::Int && v.kind != JsonValue::Kind::Real) {
        return std::unexpected("expected a number, got " + type_name(v));
    }
    const float parsed = std::strtof(v.scalar.c_str(), nullptr);
    if (!std::isfinite(parsed)) {
        return std::unexpected("number out of float range: " + v.scalar);
    }
    return parsed;
}

[[nodiscard]] std::expected<std::string, std::string> as_str(
    const JsonValue& v) {
    if (v.kind != JsonValue::Kind::Str) {
        return std::unexpected("expected a string, got " + type_name(v));
    }
    return v.scalar;
}

// ===========================================================================
// The hand-rolled JSON parser (see file header: no external dependency)
// ===========================================================================

class JsonParser {
public:
    explicit JsonParser(std::string_view text) : text_(text) {}

    /// Parse one complete JSON document (trailing whitespace allowed, any
    /// other trailing byte is an error).
    [[nodiscard]] std::expected<JsonValue, std::string> parse_document() {
        skip_ws();
        if (at_end()) return fail("empty document");
        auto value = parse_value(0);
        if (!value) return value;
        skip_ws();
        if (!at_end()) return fail("trailing bytes after the JSON value");
        return value;
    }

private:
    static constexpr int kMaxDepth = 64;  ///< Nesting guard ("never crash").

    [[nodiscard]] bool at_end() const { return pos_ >= text_.size(); }
    [[nodiscard]] char peek() const { return text_[pos_]; }

    void skip_ws() {
        while (!at_end()) {
            const char c = peek();
            if (c != ' ' && c != '\t' && c != '\n' && c != '\r') break;
            ++pos_;
        }
    }

    [[nodiscard]] static bool is_digit(char c) {
        return c >= '0' && c <= '9';
    }

    [[nodiscard]] std::string err_text(std::string_view what) const {
        return "JSON parse error at byte " + std::to_string(pos_) + ": " +
               std::string(what);
    }

    [[nodiscard]] std::expected<JsonValue, std::string> fail(
        std::string_view what) const {
        return std::unexpected(err_text(what));
    }

    [[nodiscard]] std::expected<JsonValue, std::string> parse_value(
        int depth) {
        if (depth > kMaxDepth) return fail("nesting too deep");
        if (at_end()) return fail("unexpected end of input");
        switch (peek()) {
            case '{':
                return parse_object(depth);
            case '[':
                return parse_array(depth);
            case '"': {
                auto s = parse_string_token();
                if (!s) return std::unexpected(s.error());
                JsonValue v;
                v.kind = JsonValue::Kind::Str;
                v.scalar = std::move(*s);
                return v;
            }
            case 't':
            case 'f':
            case 'n':
                return parse_literal();
            default:
                if (peek() == '-' || is_digit(peek())) return parse_number();
                return fail(std::string("unexpected character '") +
                            peek() + "'");
        }
    }

    [[nodiscard]] std::expected<JsonValue, std::string> parse_object(
        int depth) {
        ++pos_;  // consume '{'
        JsonValue v;
        v.kind = JsonValue::Kind::Object;
        skip_ws();
        if (!at_end() && peek() == '}') {
            ++pos_;
            return v;
        }
        while (true) {
            skip_ws();
            if (at_end() || peek() != '"')
                return fail("expected an object key string");
            auto key = parse_string_token();
            if (!key) return std::unexpected(key.error());
            skip_ws();
            if (at_end() || peek() != ':')
                return fail("expected ':' after object key");
            ++pos_;
            skip_ws();
            auto value = parse_value(depth + 1);
            if (!value) return std::unexpected(value.error());
            v.members.emplace_back(std::move(*key), std::move(*value));
            skip_ws();
            if (at_end()) return fail("unterminated object");
            if (peek() == '}') {
                ++pos_;
                return v;
            }
            if (peek() != ',') return fail("expected ',' or '}' in object");
            ++pos_;
        }
    }

    [[nodiscard]] std::expected<JsonValue, std::string> parse_array(
        int depth) {
        ++pos_;  // consume '['
        JsonValue v;
        v.kind = JsonValue::Kind::Array;
        skip_ws();
        if (!at_end() && peek() == ']') {
            ++pos_;
            return v;
        }
        while (true) {
            skip_ws();
            auto value = parse_value(depth + 1);
            if (!value) return std::unexpected(value.error());
            v.items.push_back(std::move(*value));
            skip_ws();
            if (at_end()) return fail("unterminated array");
            if (peek() == ']') {
                ++pos_;
                return v;
            }
            if (peek() != ',') return fail("expected ',' or ']' in array");
            ++pos_;
        }
    }

    /// Parse a string literal (caller has checked the opening quote).
    [[nodiscard]] std::expected<std::string, std::string>
    parse_string_token() {
        ++pos_;  // consume '"'
        std::string out;
        while (true) {
            if (at_end()) return std::unexpected(err_text("unterminated string"));
            const char c = text_[pos_++];
            if (c == '"') return out;
            if (c != '\\') {
                if (static_cast<unsigned char>(c) < 0x20u) {
                    return std::unexpected(
                        err_text("unescaped control byte in string"));
                }
                out += c;
                continue;
            }
            if (at_end()) {
                return std::unexpected(err_text("unterminated escape sequence"));
            }
            const char e = text_[pos_++];
            switch (e) {
                case '"':  out += '"';  break;
                case '\\': out += '\\'; break;
                case '/':  out += '/';  break;
                case 'b':  out += '\b'; break;
                case 'f':  out += '\f'; break;
                case 'n':  out += '\n'; break;
                case 'r':  out += '\r'; break;
                case 't':  out += '\t'; break;
                case 'u': {
                    auto cp = parse_hex4();
                    if (!cp) return std::unexpected(cp.error());
                    if (*cp >= 0xD800u && *cp <= 0xDBFFu) {
                        // High surrogate: a \uXXXX low surrogate must follow.
                        if (pos_ + 1 >= text_.size() || text_[pos_] != '\\' ||
                            text_[pos_ + 1] != 'u') {
                            return std::unexpected(
                                err_text("lone high surrogate"));
                        }
                        pos_ += 2;
                        auto low = parse_hex4();
                        if (!low) return std::unexpected(low.error());
                        if (*low < 0xDC00u || *low > 0xDFFFu) {
                            return std::unexpected(
                                err_text("invalid low surrogate"));
                        }
                        *cp = 0x10000u + ((*cp - 0xD800u) << 10) +
                              (*low - 0xDC00u);
                    } else if (*cp >= 0xDC00u && *cp <= 0xDFFFu) {
                        return std::unexpected(err_text("lone low surrogate"));
                    }
                    append_utf8(out, *cp);
                    break;
                }
                default:
                    return std::unexpected(
                        err_text("invalid escape character"));
            }
        }
    }

    [[nodiscard]] std::expected<uint32_t, std::string> parse_hex4() {
        if (pos_ + 4 > text_.size()) {
            return std::unexpected(err_text("truncated \\u escape"));
        }
        uint32_t value = 0;
        for (int i = 0; i < 4; ++i) {
            const char c = text_[pos_++];
            value <<= 4;
            if (c >= '0' && c <= '9') {
                value += static_cast<uint32_t>(c - '0');
            } else if (c >= 'a' && c <= 'f') {
                value += static_cast<uint32_t>(c - 'a' + 10);
            } else if (c >= 'A' && c <= 'F') {
                value += static_cast<uint32_t>(c - 'A' + 10);
            } else {
                return std::unexpected(err_text("invalid hex digit in \\u escape"));
            }
        }
        return value;
    }

    [[nodiscard]] std::expected<JsonValue, std::string> parse_number() {
        const std::size_t start = pos_;
        if (!at_end() && peek() == '-') ++pos_;
        if (at_end() || !is_digit(peek())) return fail("invalid number");
        while (!at_end() && is_digit(peek())) ++pos_;
        bool real = start < pos_ && text_[start] == '-';
        if (!at_end() && peek() == '.') {
            real = true;
            ++pos_;
            if (at_end() || !is_digit(peek()))
                return fail("digit expected after '.'");
            while (!at_end() && is_digit(peek())) ++pos_;
        }
        if (!at_end() && (peek() == 'e' || peek() == 'E')) {
            real = true;
            ++pos_;
            if (!at_end() && (peek() == '+' || peek() == '-')) ++pos_;
            if (at_end() || !is_digit(peek()))
                return fail("digit expected in exponent");
            while (!at_end() && is_digit(peek())) ++pos_;
        }
        JsonValue v;
        v.kind = real ? JsonValue::Kind::Real : JsonValue::Kind::Int;
        v.scalar = std::string(text_.substr(start, pos_ - start));
        return v;
    }

    [[nodiscard]] std::expected<JsonValue, std::string> parse_literal() {
        if (text_.compare(pos_, 4, "true") == 0) {
            pos_ += 4;
            JsonValue v;
            v.kind = JsonValue::Kind::Bool;
            v.boolean = true;
            return v;
        }
        if (text_.compare(pos_, 5, "false") == 0) {
            pos_ += 5;
            JsonValue v;
            v.kind = JsonValue::Kind::Bool;
            v.boolean = false;
            return v;
        }
        if (text_.compare(pos_, 4, "null") == 0) {
            pos_ += 4;
            JsonValue v;
            v.kind = JsonValue::Kind::Null;
            return v;
        }
        return fail("invalid literal");
    }

    static void append_utf8(std::string& out, uint32_t cp) {
        if (cp < 0x80u) {
            out += static_cast<char>(cp);
        } else if (cp < 0x800u) {
            out += static_cast<char>(0xC0u | (cp >> 6));
            out += static_cast<char>(0x80u | (cp & 0x3Fu));
        } else if (cp < 0x10000u) {
            out += static_cast<char>(0xE0u | (cp >> 12));
            out += static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu));
            out += static_cast<char>(0x80u | (cp & 0x3Fu));
        } else {
            out += static_cast<char>(0xF0u | (cp >> 18));
            out += static_cast<char>(0x80u | ((cp >> 12) & 0x3Fu));
            out += static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu));
            out += static_cast<char>(0x80u | (cp & 0x3Fu));
        }
    }

    std::string_view text_;
    std::size_t pos_ = 0;
};

// ===========================================================================
// Backend-generic decoding
// ===========================================================================

/// Checked narrow of a decoded unsigned integer into `T`'s range.
template <typename T, typename Value>
[[nodiscard]] std::expected<T, std::string> narrow_uint(const Value& v) {
    auto raw = as_u64(v);
    if (!raw) return std::unexpected(raw.error());
    if constexpr (sizeof(T) < sizeof(uint64_t)) {
        if (*raw > static_cast<uint64_t>(std::numeric_limits<T>::max())) {
            return std::unexpected("integer " + std::to_string(*raw) +
                                   " overflows the field");
        }
    }
    return static_cast<T>(*raw);
}

/// Per-struct field decoder: absent optional fields keep their defaults;
/// the first type error is captured (with the field's full path) and the
/// decode unwinds.
template <typename Value>
class FieldDecoder {
public:
    explicit FieldDecoder(std::string where) : where_(std::move(where)) {}

    template <typename T>
    bool uint_field(const Value& obj, std::string_view key, T& dst) {
        const Value* field = find_member(obj, key);
        if (field == nullptr) return true;
        auto v = narrow_uint<T>(*field);
        if (!v) {
            fail(key, v.error());
            return false;
        }
        dst = *v;
        return true;
    }

    bool float_field(const Value& obj, std::string_view key, float& dst) {
        const Value* field = find_member(obj, key);
        if (field == nullptr) return true;
        auto v = as_float(*field);
        if (!v) {
            fail(key, v.error());
            return false;
        }
        dst = *v;
        return true;
    }

    bool string_field(const Value& obj, std::string_view key, std::string& dst) {
        const Value* field = find_member(obj, key);
        if (field == nullptr) return true;
        auto v = as_str(*field);
        if (!v) {
            fail(key, v.error());
            return false;
        }
        dst = std::move(*v);
        return true;
    }

    bool float_array_field(const Value& obj, std::string_view key,
                          std::vector<float>& dst) {
        const Value* field = find_member(obj, key);
        if (field == nullptr) return true;  // optional: stays empty
        if (!is_array(*field)) {
            fail(key, "expected an array, got " + type_name(*field));
            return false;
        }
        std::vector<float> values;
        values.reserve(array_size(*field));
        for (std::size_t i = 0; i < array_size(*field); ++i) {
            auto v = as_float(array_at(*field, i));
            if (!v) {
                fail(key, "[" + std::to_string(i) + "]: " + v.error());
                return false;
            }
            values.push_back(*v);
        }
        dst = std::move(values);
        return true;
    }

    [[nodiscard]] const std::string& error() const noexcept { return error_; }

private:
    void fail(std::string_view key, std::string_view message) {
        if (error_.empty()) {
            error_ = where_ + "." + std::string(key) + ": " +
                     std::string(message);
        }
    }

    std::string where_;
    std::string error_;
};

template <typename Value>
[[nodiscard]] std::expected<GraphSnapshot::Node, std::string> decode_node(
    const Value& o, std::string_view container, std::size_t index) {
    const std::string where =
        std::string(container) + "[" + std::to_string(index) + "]";
    if (!is_object(o)) {
        return std::unexpected(where + ": expected a map, got " +
                               type_name(o));
    }
    FieldDecoder<Value> f(where);
    GraphSnapshot::Node node{};
    if (!f.uint_field(o, "id", node.id) ||
        !f.uint_field(o, "community", node.community) ||
        !f.float_field(o, "sheaf_score", node.sheaf_score) ||
        !f.float_field(o, "pos_x", node.pos_x) ||
        !f.float_field(o, "pos_y", node.pos_y) ||
        !f.uint_field(o, "degree", node.degree) ||
        !f.string_field(o, "label", node.label) ||
        !f.string_field(o, "snippet", node.snippet) ||
        !f.float_array_field(o, "embedding", node.embedding)) {
        return std::unexpected(f.error());
    }
    return node;
}

template <typename Value>
[[nodiscard]] std::expected<GraphSnapshot::Edge, std::string> decode_edge(
    const Value& o, std::string_view container, std::size_t index) {
    const std::string where =
        std::string(container) + "[" + std::to_string(index) + "]";
    if (!is_object(o)) {
        return std::unexpected(where + ": expected a map, got " +
                               type_name(o));
    }
    FieldDecoder<Value> f(where);
    GraphSnapshot::Edge edge{};
    if (!f.uint_field(o, "source", edge.source) ||
        !f.uint_field(o, "target", edge.target) ||
        !f.float_field(o, "weight", edge.weight) ||
        !f.float_field(o, "conductivity", edge.conductivity) ||
        !f.float_field(o, "length", edge.length) ||
        !f.uint_field(o, "type", edge.type)) {
        return std::unexpected(f.error());
    }
    return edge;
}

template <typename Value>
[[nodiscard]] std::expected<GraphSnapshot::PersistenceBar, std::string>
decode_bar(const Value& o, std::string_view container, std::size_t index) {
    const std::string where =
        std::string(container) + "[" + std::to_string(index) + "]";
    if (!is_object(o)) {
        return std::unexpected(where + ": expected a map, got " +
                               type_name(o));
    }
    FieldDecoder<Value> f(where);
    GraphSnapshot::PersistenceBar bar{};
    if (!f.uint_field(o, "dimension", bar.dimension) ||
        !f.float_field(o, "birth", bar.birth)) {
        return std::unexpected(f.error());
    }
    // A bar that never dies: JSON cannot hold +infinity and writes null.
    if (const Value* death = find_member(o, "death"); death != nullptr && is_null(*death)) {
        bar.death = std::numeric_limits<float>::infinity();
    } else if (!f.float_field(o, "death", bar.death)) {
        return std::unexpected(f.error());
    }
    return bar;
}

template <typename Value>
[[nodiscard]] std::expected<GraphSnapshot::SheafEdge, std::string>
decode_sheaf_edge(const Value& o, std::string_view container,
                 std::size_t index) {
    const std::string where =
        std::string(container) + "[" + std::to_string(index) + "]";
    if (!is_object(o)) {
        return std::unexpected(where + ": expected a map, got " +
                               type_name(o));
    }
    FieldDecoder<Value> f(where);
    GraphSnapshot::SheafEdge sheaf{};
    if (!f.uint_field(o, "source", sheaf.source) ||
        !f.uint_field(o, "target", sheaf.target) ||
        !f.float_field(o, "delta", sheaf.delta)) {
        return std::unexpected(f.error());
    }
    return sheaf;
}

template <typename Value>
[[nodiscard]] std::expected<GraphSnapshot::MapperNode, std::string>
decode_mapper_node(const Value& o, std::string_view container,
                   std::size_t index) {
    const std::string where =
        std::string(container) + "[" + std::to_string(index) + "]";
    if (!is_object(o)) {
        return std::unexpected(where + ": expected a map, got " +
                               type_name(o));
    }
    FieldDecoder<Value> f(where);
    GraphSnapshot::MapperNode node{};
    if (!f.uint_field(o, "id", node.id) ||
        !f.uint_field(o, "interval_index", node.interval_index) ||
        !f.float_field(o, "interval_center", node.interval_center)) {
        return std::unexpected(f.error());
    }
    if (const Value* arr = find_member(o, "members")) {
        if (!is_array(*arr)) {
            return std::unexpected(where +
                                    ".members: expected an array, got " +
                                    type_name(*arr));
        }
        const std::size_t count = array_size(*arr);
        node.members.reserve(count);
        for (std::size_t j = 0; j < count; ++j) {
            auto member = narrow_uint<uint32_t>(array_at(*arr, j));
            if (!member) {
                return std::unexpected(where + ".members[" +
                                        std::to_string(j) + "]: " +
                                        member.error());
            }
            node.members.push_back(*member);
        }
    }
    return node;
}

template <typename Value>
[[nodiscard]] std::expected<GraphEvent, std::string> decode_event(
    const Value& o, std::string_view container, std::size_t index) {
    const std::string where =
        std::string(container) + "[" + std::to_string(index) + "]";
    if (!is_object(o)) {
        return std::unexpected(where + ": expected a map, got " +
                               type_name(o));
    }
    FieldDecoder<Value> f(where);
    GraphEvent event{};
    uint8_t type = 0;
    uint8_t edge_type = 0;
    if (!f.uint_field(o, "type", type) ||
        !f.uint_field(o, "timestamp", event.timestamp) ||
        !f.uint_field(o, "source", event.source) ||
        !f.uint_field(o, "target", event.target) ||
        !f.float_field(o, "value", event.value) ||
        !f.uint_field(o, "edge_type", edge_type)) {
        return std::unexpected(f.error());
    }
    event.type = static_cast<EventType>(type);
    event.edge_type = edge_type;
    return event;
}

/// Decode the optional event_log member, MessagePack side: the §5.5 BIN
/// image rides verbatim (nullopt = ok; the string is the field's error).
[[nodiscard]] std::optional<std::string> event_log_field(
    const msgpack::object& root, std::vector<std::byte>& dst) {
    const msgpack::object* field = find_member(root, "event_log");
    if (field == nullptr) return std::nullopt;  // optional: stays empty
    if (field->type != msgpack::type::BIN) {
        return "snapshot.event_log: expected binary, got " +
               type_name(*field);
    }
    if (field->via.bin.size > 0) {
        const auto* raw =
            reinterpret_cast<const std::byte*>(field->via.bin.ptr);
        dst.assign(raw, raw + field->via.bin.size);
    }
    return std::nullopt;
}

/// Decode the optional event_log member, JSON side: the readable
/// per-event maps re-encode into the fixed image through a staging
/// log, so the §5.5 layout stays owned by EventLog. An empty array
/// stays the canonical zero-byte image (writer and reader agree on one
/// "no history" representation).
[[nodiscard]] std::optional<std::string> event_log_field(
    const JsonValue& root, std::vector<std::byte>& dst) {
    const JsonValue* field = find_member(root, "event_log");
    if (field == nullptr) return std::nullopt;  // optional: stays empty
    if (!is_array(*field)) {
        return "snapshot.event_log: expected an array, got " +
               type_name(*field);
    }
    if (array_size(*field) == 0) return std::nullopt;
    EventLog staging;  // record() keeps each decoded (wire) timestamp
    for (std::size_t i = 0; i < array_size(*field); ++i) {
        auto event = decode_event(array_at(*field, i), "event_log", i);
        if (!event) return event.error();
        staging.record(*event);
    }
    staging.write_to(dst);
    return std::nullopt;
}

/// Decode one optional array-of-struct member (absent → empty vector).
template <typename Value, typename Element>
[[nodiscard]] std::expected<std::vector<Element>, std::string>
decode_array_field(const Value& root, std::string_view key,
                   std::expected<Element, std::string> (*decode)(
                       const Value&, std::string_view, std::size_t)) {
    const Value* arr = find_member(root, key);
    if (arr == nullptr) return {};
    if (!is_array(*arr)) {
        return std::unexpected("snapshot." + std::string(key) +
                               ": expected an array, got " + type_name(*arr));
    }
    const std::size_t count = array_size(*arr);
    std::vector<Element> out;
    out.reserve(count);
    for (std::size_t i = 0; i < count; ++i) {
        auto element = decode(array_at(*arr, i), key, i);
        if (!element) return std::unexpected(element.error());
        out.push_back(std::move(*element));
    }
    return out;
}

template <typename Value>
[[nodiscard]] std::expected<GraphSnapshot, std::string> decode_snapshot(
    const Value& root) {
    if (!is_object(root)) {
        return std::unexpected("snapshot root: expected a map, got " +
                               type_name(root));
    }

    const Value* version_field = find_member(root, "version");
    if (version_field == nullptr) {
        return std::unexpected("snapshot: missing required 'version' field");
    }
    auto version = narrow_uint<uint32_t>(*version_field);
    if (!version) return std::unexpected("snapshot.version: " +
                                          version.error());
    if (*version != 1u) {
        return std::unexpected("unsupported snapshot version " +
                              std::to_string(*version) + " (expected 1)");
    }

    GraphSnapshot snap;
    snap.version = *version;

    FieldDecoder<Value> f("snapshot");
    if (!f.uint_field(root, "embed_dim", snap.embed_dim) ||
        !f.string_field(root, "arena_path", snap.arena_path) ||
        !f.uint_field(root, "timestamp", snap.timestamp)) {
        return std::unexpected(f.error());
    }

    auto nodes = decode_array_field(root, "nodes", decode_node<Value>);
    if (!nodes) return std::unexpected(nodes.error());
    snap.nodes = std::move(*nodes);

    auto edges = decode_array_field(root, "edges", decode_edge<Value>);
    if (!edges) return std::unexpected(edges.error());
    snap.edges = std::move(*edges);

    auto bars =
        decode_array_field(root, "persistence_bars", decode_bar<Value>);
    if (!bars) return std::unexpected(bars.error());
    snap.persistence_bars = std::move(*bars);

    auto sheaf =
        decode_array_field(root, "worst_sheaf_edges", decode_sheaf_edge<Value>);
    if (!sheaf) return std::unexpected(sheaf.error());
    snap.worst_sheaf_edges = std::move(*sheaf);

    auto mapper_nodes =
        decode_array_field(root, "mapper_nodes", decode_mapper_node<Value>);
    if (!mapper_nodes) return std::unexpected(mapper_nodes.error());
    snap.mapper_nodes = std::move(*mapper_nodes);

    auto mapper_edges =
        decode_array_field(root, "mapper_edges", decode_edge<Value>);
    if (!mapper_edges) return std::unexpected(mapper_edges.error());
    snap.mapper_edges = std::move(*mapper_edges);

    if (auto event_log_error = event_log_field(root, snap.event_log_image)) {
        return std::unexpected(*event_log_error);
    }

    // Wave 32 (UX-03/UX-04): origin and history range, optional.
    if (!f.uint_field(root, "stream_id", snap.stream_id)) {
        return std::unexpected(f.error());
    }
    if (const Value* history = find_member(root, "history")) {
        if (!is_object(*history)) {
            return std::unexpected("snapshot.history: expected a map, got " +
                                   type_name(*history));
        }
        FieldDecoder<Value> h("snapshot.history");
        uint32_t truncated = 0;
        if (!h.uint_field(*history, "first", snap.history_first_seq) ||
            !h.uint_field(*history, "last", snap.history_last_seq) ||
            !h.uint_field(*history, "truncated", truncated)) {
            return std::unexpected(h.error());
        }
        if (snap.history_first_seq > snap.history_last_seq) {
            return std::unexpected("snapshot.history: first after last");
        }
        snap.history_known = true;
        snap.history_truncated = truncated != 0;
    }
    if (const Value* asserted = find_member(root, "assertions")) {
        if (!is_object(*asserted)) {
            return std::unexpected("snapshot.assertions: expected a map, got " +
                                   type_name(*asserted));
        }
        FieldDecoder<Value> a("snapshot.assertions");
        if (!a.uint_field(*asserted, "active", snap.assertions_active) ||
            !a.uint_field(*asserted, "collapsed", snap.assertions_collapsed)) {
            return std::unexpected(a.error());
        }
        if (snap.assertions_collapsed > snap.assertions_active) {
            return std::unexpected("snapshot.assertions: collapsed exceeds active");
        }
        snap.assertions_known = true;
    }
    // Wave 98: the provenance of exported results, optional.
    const auto source = [&](std::string_view key, GraphSnapshot::ResultSource& dst,
                            float* radius) -> std::optional<std::string> {
        const Value* member = find_member(root, key);
        if (member == nullptr) return std::nullopt;
        const std::string where = "snapshot." + std::string(key);
        if (!is_object(*member)) return where + ": expected a map, got " + type_name(*member);
        FieldDecoder<Value> d(where);
        if (!d.string_field(*member, "statement", dst.statement) ||
            !d.uint_field(*member, "rows", dst.rows))
            return d.error();
        if (radius != nullptr) {
            const Value* r = find_member(*member, "radius");
            if (r != nullptr && !is_null(*r)) {
                if (!d.float_field(*member, "radius", *radius)) return d.error();
                if (*radius < 0.0f) return where + ".radius: negative";
            }
        }
        dst.known = true;
        return std::nullopt;
    };
    if (auto e = source("persistence", snap.persistence_source, &snap.persistence_radius))
        return std::unexpected(*e);
    if (auto e = source("mapper", snap.mapper_source, nullptr)) return std::unexpected(*e);

    return snap;
}

}  // anonymous namespace

// ===========================================================================
// Construction from live state
// ===========================================================================

GraphSnapshot GraphSnapshot::from_session(
    const ArenaSession& session, bool include_persistence,
    bool include_mapper, bool include_layout) {
    // The session's own context: a result is carried only when it is
    // complete and was computed on the graph this snapshot holds, so the
    // empty arrays otherwise read as "not exported", never "none found".
    Results results;
    const auto& ctx = session.executor_context();
    const uint64_t now = ctx.generation ? ctx.generation() : 0;
    if (include_persistence && ctx.homology_report_owned &&
        ctx.homology_report_owned->status == systems::HomologyStatus::Complete &&
        ctx.homology_provenance.generation == now) {
        results.persistence = ctx.homology_report_owned.get();
        results.persistence_source = {true, ctx.homology_provenance.statement,
                                      ctx.homology_provenance.rows};
        results.persistence_radius = ctx.homology_radius;
    }
    if (include_mapper && ctx.mapper_result_owned && ctx.mapper_provenance.generation == now) {
        results.mapper = ctx.mapper_result_owned.get();
        results.mapper_source = {true, ctx.mapper_provenance.statement, ctx.mapper_provenance.rows};
    }
    return from_session(session, results, include_layout);
}

GraphSnapshot GraphSnapshot::from_session(const ArenaSession& session,
                                          const Results& results,
                                          bool include_layout) {
    GraphSnapshot snap;
    snap.version = 1;
    snap.embed_dim = session.embed_dim();
    snap.timestamp = static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::seconds>(
            std::chrono::system_clock::now().time_since_epoch())
            .count());

    const core::Graph& graph = session.graph();
    const uint32_t node_count = graph.num_nodes();
    const std::vector<uint32_t>& labels = session.communities();

    // Layout pass, mapped onto the fixed pixel canvas (deterministic seed).
    std::vector<std::pair<uint32_t, uint32_t>> pixels;
    if (include_layout && node_count > 0) {
        ui::ForceLayoutParams params;
        params.width = static_cast<float>(kSnapCanvasW);
        params.height = static_cast<float>(kSnapCanvasH);
        ui::ForceLayout layout(params);
        layout.compute(graph);
        pixels = layout.to_pixels(kSnapCanvasW, kSnapCanvasH,
                                   kSnapCanvasMargin);
    }

    snap.nodes.reserve(node_count);
    for (uint32_t i = 0; i < node_count; ++i) {
        const std::string text = session.get_text(i);
        Node node{};
        node.id = i;
        node.community = i < labels.size() ? labels[i] : 0u;
        node.sheaf_score = 0.0f;  // callers run SheafConsistency on demand
        node.degree = graph.degree(i);
        node.label = clip_snippet(first_line(text), kDefaultSnippetMaxLen);
        node.snippet = clip_snippet(text, kDefaultSnippetMaxLen);
        const float* vec = session.get_node_vector(i);
        if (vec != nullptr && snap.embed_dim > 0) {
            node.embedding.assign(vec, vec + snap.embed_dim);
        }
        if (i < pixels.size()) {
            node.pos_x = static_cast<float>(pixels[i].first);
            node.pos_y = static_cast<float>(pixels[i].second);
        }
        snap.nodes.push_back(std::move(node));
    }

    snap.edges.reserve(graph.num_edges() / 2 + 1);
    for (uint32_t u = 0; u < node_count; ++u) {
        for (const core::HalfEdge& e : graph.neighbors(u)) {
            // Each undirected edge once — the draw_map convention
            // (src/ui/GraphRender.cpp): only half-edges pointing up.
            if (e.target <= u) continue;
            snap.edges.push_back(Edge{u, e.target, e.weight, e.conductivity,
                                     e.length, static_cast<uint8_t>(e.type)});
        }
    }

    // Wave 98: computed results, with their provenance.
    if (results.persistence != nullptr) {
        if (results.persistence->status != systems::HomologyStatus::Complete) {
            throw std::invalid_argument("only a complete persistence report is exported");
        }
        snap.persistence_bars.reserve(results.persistence->intervals.size());
        for (const auto& iv : results.persistence->intervals) {
            snap.persistence_bars.push_back(PersistenceBar{iv.dimension, iv.birth, iv.death});
        }
        snap.persistence_source = results.persistence_source;
        snap.persistence_source.known = true;
        snap.persistence_radius = results.persistence_radius;
    }
    if (results.mapper != nullptr) {
        snap.mapper_nodes.reserve(results.mapper->nodes.size());
        for (const auto& rn : results.mapper->nodes) {
            snap.mapper_nodes.push_back(
                MapperNode{rn.id, rn.interval_index, rn.interval_center, rn.members});
        }
        const core::Graph& reeb = results.mapper->reeb_graph;
        for (uint32_t u = 0; u < reeb.num_nodes(); ++u) {
            for (const core::HalfEdge& e : reeb.neighbors(u)) {
                if (e.target <= u) continue;
                snap.mapper_edges.push_back(Edge{u, e.target, e.weight, e.conductivity,
                                                 e.length, static_cast<uint8_t>(e.type)});
            }
        }
        snap.mapper_source = results.mapper_source;
        snap.mapper_source.known = true;
    }

    // Wave 13 (viz spec §5.5): carry the session's recorded history
    // (the bounded tail) so a viz attaching after the event burst — a
    // converged automaton that no longer inserts — still replays it.
    const EventSeqRange range = session.event_log().write_recent_to(
        snap.event_log_image, kSnapshotEventBudgetBytes);
    snap.history_known = true;
    snap.history_first_seq = range.first;
    snap.history_last_seq = range.first == 0 ? range.recorded : range.last;
    snap.history_truncated = range.truncated();

    // GRA-04: report how many assertions the per-relation edges collapse.
    if (auto ledger = systems::load_assertions(session)) {
        const auto inc = systems::session_incarnations(session);
        std::set<std::tuple<EntityId, EntityId, uint8_t>> relations;
        for (const auto& a : ledger->all()) {
            if (a.state != systems::AssertionState::Active) continue;
            const auto si = inc(a.src);
            const auto di = inc(a.dst);
            if (!si || !di || *si != a.src_inc || *di != a.dst_inc) continue;
            ++snap.assertions_active;
            const EntityId lo = a.symmetric ? std::min(a.src, a.dst) : a.src;
            const EntityId hi = a.symmetric ? std::max(a.src, a.dst) : a.dst;
            relations.emplace(lo, hi, static_cast<uint8_t>(a.type));
        }
        snap.assertions_collapsed = snap.assertions_active - relations.size();
        snap.assertions_known = true;
    }
    if (include_layout && results.layout_reference != nullptr) snap.adopt_layout(*results.layout_reference);
    return snap;
}

uint32_t GraphSnapshot::adopt_layout(const GraphSnapshot& reference) {
    std::unordered_map<uint32_t, std::pair<float, float>> at;
    at.reserve(reference.nodes.size());
    for (const Node& r : reference.nodes) at.emplace(r.id, std::make_pair(r.pos_x, r.pos_y));
    std::unordered_map<uint32_t, std::size_t> index;
    index.reserve(nodes.size());
    for (std::size_t i = 0; i < nodes.size(); ++i) index.emplace(nodes[i].id, i);
    std::vector<std::vector<std::size_t>> adj(nodes.size());
    for (const Edge& e : edges) {
        const auto a = index.find(e.source), b = index.find(e.target);
        if (a == index.end() || b == index.end() || a->second == b->second) continue;
        adj[a->second].push_back(b->second);
        adj[b->second].push_back(a->second);
    }
    std::vector<bool> placed(nodes.size(), false);
    uint32_t kept = 0;
    for (std::size_t i = 0; i < nodes.size(); ++i) {
        if (const auto it = at.find(nodes[i].id); it != at.end()) {
            nodes[i].pos_x = it->second.first;
            nodes[i].pos_y = it->second.second;
            placed[i] = true;
            ++kept;
        }
    }
    std::vector<std::size_t> order(nodes.size());
    for (std::size_t i = 0; i < order.size(); ++i) order[i] = i;
    std::sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) { return nodes[a].id < nodes[b].id; });
    for (const std::size_t i : order) {
        if (placed[i]) continue;
        double sx = 0.0, sy = 0.0;
        uint32_t k = 0;
        for (const std::size_t j : adj[i])
            if (placed[j]) {
                sx += nodes[j].pos_x;
                sy += nodes[j].pos_y;
                ++k;
            }
        if (k > 0) {
            nodes[i].pos_x = static_cast<float>(sx / k);
            nodes[i].pos_y = static_cast<float>(sy / k);
        }
        placed[i] = true;
    }
    return kept;
}

void GraphSnapshot::apply_force_layout() {
    const auto count = static_cast<uint32_t>(nodes.size());
    if (count == 0) return;
    core::Graph graph(count);
    for (const Edge& e : edges) {
        if (e.source >= count || e.target >= count) continue;
        graph.add_edge(e.source, e.target, e.weight, e.length,
                       static_cast<core::EdgeType>(e.type), e.conductivity);
    }
    ui::ForceLayoutParams params;
    params.width = static_cast<float>(kSnapCanvasW);
    params.height = static_cast<float>(kSnapCanvasH);
    ui::ForceLayout layout(params);
    layout.compute(graph);
    const auto pixels = layout.to_pixels(kSnapCanvasW, kSnapCanvasH, kSnapCanvasMargin);
    for (uint32_t i = 0; i < count && i < pixels.size(); ++i) {
        nodes[i].pos_x = static_cast<float>(pixels[i].first);
        nodes[i].pos_y = static_cast<float>(pixels[i].second);
    }
}

// ===========================================================================
// MessagePack (primary format, .aprn-snap)
// ===========================================================================

namespace {

// Attributes the bytes written since the last call to one part of a
// SnapshotByteProfile (no-op bookkeeping without a profile). The writer
// calls it as it goes, so the profile is the writer's own accounting.
struct ByteMarks {
    const msgpack::sbuffer& buf;
    SnapshotByteProfile* profile;
    std::size_t last = 0;
    void to(uint64_t SnapshotByteProfile::*part) {
        if (profile) profile->*part += buf.size() - last;
        last = buf.size();
    }
};

void pack_snapshot(const GraphSnapshot& snap, msgpack::sbuffer& buf, SnapshotByteProfile* profile) {
    using P = SnapshotByteProfile;
    msgpack::packer<msgpack::sbuffer> pk(buf);
    ByteMarks m{buf, profile};
    // A map key: what came before it is flushed to the part it belongs to,
    // the key itself counts as key overhead.
    const auto key = [&](uint64_t P::*before, const char* k) {
        m.to(before);
        pk.pack(k);
        m.to(&P::keys);
    };

    pk.pack_map(12u + (snap.history_known ? 1u : 0u) + (snap.assertions_known ? 1u : 0u) +
                (snap.persistence_source.known ? 1u : 0u) + (snap.mapper_source.known ? 1u : 0u));
    pk.pack("version");
    pk.pack(snap.version);
    pk.pack("arena_path");
    m.to(&P::header);
    pk.pack(snap.arena_path);
    m.to(&P::text);
    pk.pack("embed_dim");
    pk.pack(snap.embed_dim);
    pk.pack("timestamp");
    pk.pack(snap.timestamp);

    pk.pack("nodes");
    pk.pack_array(static_cast<uint32_t>(snap.nodes.size()));
    m.to(&P::header);
    for (const GraphSnapshot::Node& node : snap.nodes) {
        pk.pack_map(9);
        m.to(&P::node_fields);
        key(&P::node_fields, "id");
        pk.pack(node.id);
        key(&P::node_fields, "community");
        pk.pack(node.community);
        key(&P::node_fields, "sheaf_score");
        pk.pack(node.sheaf_score);
        key(&P::node_fields, "pos_x");
        pk.pack(node.pos_x);
        key(&P::geometry, "pos_y");
        pk.pack(node.pos_y);
        key(&P::geometry, "degree");
        pk.pack(node.degree);
        key(&P::node_fields, "label");
        pk.pack(node.label);
        key(&P::text, "snippet");
        pk.pack(node.snippet);
        key(&P::text, "embedding");
        pk.pack_array(static_cast<uint32_t>(node.embedding.size()));
        for (const float v : node.embedding) {
            pk.pack(v);
        }
        m.to(&P::embeddings);
    }

    pk.pack("edges");
    pk.pack_array(static_cast<uint32_t>(snap.edges.size()));
    m.to(&P::header);
    for (const GraphSnapshot::Edge& edge : snap.edges) {
        pk.pack_map(6);
        m.to(&P::edges);
        key(&P::edges, "source");
        pk.pack(edge.source);
        key(&P::edges, "target");
        pk.pack(edge.target);
        key(&P::edges, "weight");
        pk.pack(edge.weight);
        key(&P::edges, "conductivity");
        pk.pack(edge.conductivity);
        key(&P::edges, "length");
        pk.pack(edge.length);
        key(&P::edges, "type");
        pk.pack(edge.type);
        m.to(&P::edges);
    }
    pk.pack("persistence_bars");
    pk.pack_array(static_cast<uint32_t>(snap.persistence_bars.size()));
    for (const GraphSnapshot::PersistenceBar& bar : snap.persistence_bars) {
        pk.pack_map(3);
        pk.pack("dimension");
        pk.pack(bar.dimension);
        pk.pack("birth");
        pk.pack(bar.birth);
        pk.pack("death");
        pk.pack(bar.death);
    }

    pk.pack("worst_sheaf_edges");
    pk.pack_array(static_cast<uint32_t>(snap.worst_sheaf_edges.size()));
    for (const GraphSnapshot::SheafEdge& sheaf : snap.worst_sheaf_edges) {
        pk.pack_map(3);
        pk.pack("source");
        pk.pack(sheaf.source);
        pk.pack("target");
        pk.pack(sheaf.target);
        pk.pack("delta");
        pk.pack(sheaf.delta);
    }

    pk.pack("mapper_nodes");
    pk.pack_array(static_cast<uint32_t>(snap.mapper_nodes.size()));
    for (const GraphSnapshot::MapperNode& node : snap.mapper_nodes) {
        pk.pack_map(4);
        pk.pack("id");
        pk.pack(node.id);
        pk.pack("interval_index");
        pk.pack(node.interval_index);
        pk.pack("interval_center");
        pk.pack(node.interval_center);
        pk.pack("members");
        pk.pack_array(static_cast<uint32_t>(node.members.size()));
        for (uint32_t member : node.members) {
            pk.pack(member);
        }
    }

    pk.pack("mapper_edges");
    pk.pack_array(static_cast<uint32_t>(snap.mapper_edges.size()));
    for (const GraphSnapshot::Edge& edge : snap.mapper_edges) {
        pk.pack_map(6);
        pk.pack("source");
        pk.pack(edge.source);
        pk.pack("target");
        pk.pack(edge.target);
        pk.pack("weight");
        pk.pack(edge.weight);
        pk.pack("conductivity");
        pk.pack(edge.conductivity);
        pk.pack("length");
        pk.pack(edge.length);
        pk.pack("type");
        pk.pack(edge.type);
    }

    m.to(&P::analysis);

    // Wave 13 (§5.5): the event history rides as a BIN blob — the same
    // image EventLog::write_recent_to produced (an empty image packs as
    // an empty blob, mirroring the other empty sections).
    pk.pack("event_log");
    pk.pack_bin(static_cast<uint32_t>(snap.event_log_image.size()));
    pk.pack_bin_body(
        reinterpret_cast<const char*>(snap.event_log_image.data()),
        static_cast<uint32_t>(snap.event_log_image.size()));

    pk.pack("stream_id");
    pk.pack(snap.stream_id);
    if (snap.history_known) {
        pk.pack("history");
        pk.pack_map(3);
        pk.pack("first");
        pk.pack(snap.history_first_seq);
        pk.pack("last");
        pk.pack(snap.history_last_seq);
        pk.pack("truncated");
        pk.pack(static_cast<uint32_t>(snap.history_truncated ? 1 : 0));
    }
    m.to(&P::history);
    if (snap.assertions_known) {
        pk.pack("assertions");
        pk.pack_map(2);
        pk.pack("active");
        pk.pack(snap.assertions_active);
        pk.pack("collapsed");
        pk.pack(snap.assertions_collapsed);
    }
    if (snap.persistence_source.known) {
        pk.pack("persistence");
        pk.pack_map(3);
        pk.pack("statement");
        pk.pack(snap.persistence_source.statement);
        pk.pack("rows");
        pk.pack(snap.persistence_source.rows);
        pk.pack("radius");
        if (snap.persistence_radius >= 0.0f) pk.pack(snap.persistence_radius); else pk.pack_nil();
    }
    if (snap.mapper_source.known) {
        pk.pack("mapper");
        pk.pack_map(2);
        pk.pack("statement");
        pk.pack(snap.mapper_source.statement);
        pk.pack("rows");
        pk.pack(snap.mapper_source.rows);
    }
    m.to(&P::header);
    if (profile) profile->total = buf.size();
}

}  // namespace

void GraphSnapshot::write_msgpack_bytes(std::vector<std::byte>& out) const {
    msgpack::sbuffer buf;
    pack_snapshot(*this, buf, nullptr);
    const auto* raw = reinterpret_cast<const std::byte*>(buf.data());
    out.insert(out.end(), raw, raw + buf.size());
}

SnapshotByteProfile GraphSnapshot::byte_profile() const {
    SnapshotByteProfile profile;
    msgpack::sbuffer buf;
    pack_snapshot(*this, buf, &profile);
    return profile;
}

void GraphSnapshot::write_msgpack(const std::filesystem::path& path) const {
    // The file image is the wire image (phase 9c): buffer first, then bytes.
    std::vector<std::byte> image;
    write_msgpack_bytes(image);
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    if (!out) {
        throw std::runtime_error("GraphSnapshot::write_msgpack: cannot open '" +
                                path.string() + "' for writing");
    }
    out.write(reinterpret_cast<const char*>(image.data()),
            static_cast<std::streamsize>(image.size()));
    if (!out) {
        throw std::runtime_error("GraphSnapshot::write_msgpack: failed to "
                                "write '" + path.string() + "'");
    }
}

std::expected<GraphSnapshot, std::string>
GraphSnapshot::from_msgpack_bytes(std::span<const std::byte> buffer) {
    const std::string prefix = "GraphSnapshot::from_msgpack_bytes(): ";
    if (buffer.empty()) return std::unexpected(prefix + "buffer is empty");
    try {
        std::size_t consumed = 0;
        msgpack::object_handle handle = msgpack::unpack(
            reinterpret_cast<const char*>(buffer.data()), buffer.size(),
            consumed);
        if (consumed != buffer.size()) {
            return std::unexpected(prefix +
                                    "trailing bytes after the " +
                                    "MessagePack value");
        }
        auto decoded = decode_snapshot(handle.get());
        if (!decoded) return std::unexpected(decoded.error());
        return decoded;
    } catch (const std::exception& e) {
        return std::unexpected(prefix +
                                std::string("not valid MessagePack: ") +
                                e.what());
    } catch (...) {
        return std::unexpected(prefix +
                                "not valid MessagePack: unknown error");
    }
}

std::expected<GraphSnapshot, std::string> GraphSnapshot::read_msgpack(
    const std::filesystem::path& path) {
    const std::string prefix =
        "GraphSnapshot::read_msgpack('" + path.string() + "'): ";
    auto data = read_whole_file(path);
    if (!data) return std::unexpected(prefix + "cannot open file for reading");
    if (data->empty()) return std::unexpected(prefix + "file is empty");
    const auto* raw = reinterpret_cast<const std::byte*>(data->data());
    auto decoded = from_msgpack_bytes(
        std::span<const std::byte>(raw, data->size()));
    if (!decoded) return std::unexpected(prefix + decoded.error());
    return decoded;
}

// ===========================================================================
// JSON (fallback format, .aprn-snap.json)
// ===========================================================================

void GraphSnapshot::write_json(const std::filesystem::path& path) const {
    util::JsonWriter w;
    w.begin_object();
    w.key("version");
    w.value(version);
    w.key("arena_path");
    w.value(arena_path);
    w.key("embed_dim");
    w.value(embed_dim);
    w.key("timestamp");
    w.value(timestamp);

    w.key("nodes");
    w.begin_array();
    for (const Node& node : nodes) {
        util::JsonWriter row;
        row.begin_object();
        row.key("id");
        row.value(node.id);
        row.key("community");
        row.value(node.community);
        row.key("sheaf_score");
        row.value(node.sheaf_score);
        row.key("pos_x");
        row.value(node.pos_x);
        row.key("pos_y");
        row.value(node.pos_y);
        row.key("degree");
        row.value(node.degree);
        row.key("label");
        row.value(node.label);
        row.key("snippet");
        row.value(node.snippet);
        row.key("embedding");
        row.begin_array();
        for (const float v : node.embedding) {
            row.value(v);
        }
        row.end_array();
        row.end_object();
        w.raw(row.take());
    }
    w.end_array();

    w.key("edges");
    w.begin_array();
    for (const Edge& edge : edges) {
        util::JsonWriter row;
        row.begin_object();
        row.key("source");
        row.value(edge.source);
        row.key("target");
        row.value(edge.target);
        row.key("weight");
        row.value(edge.weight);
        row.key("conductivity");
        row.value(edge.conductivity);
        row.key("length");
        row.value(edge.length);
        row.key("type");
        row.value(static_cast<std::uint32_t>(edge.type));
        row.end_object();
        w.raw(row.take());
    }
    w.end_array();

    w.key("persistence_bars");
    w.begin_array();
    for (const PersistenceBar& bar : persistence_bars) {
        util::JsonWriter row;
        row.begin_object();
        row.key("dimension");
        row.value(static_cast<std::uint32_t>(bar.dimension));
        row.key("birth");
        row.value(bar.birth);
        row.key("death");
        row.value(bar.death);
        row.end_object();
        w.raw(row.take());
    }
    w.end_array();

    w.key("worst_sheaf_edges");
    w.begin_array();
    for (const SheafEdge& sheaf : worst_sheaf_edges) {
        util::JsonWriter row;
        row.begin_object();
        row.key("source");
        row.value(sheaf.source);
        row.key("target");
        row.value(sheaf.target);
        row.key("delta");
        row.value(sheaf.delta);
        row.end_object();
        w.raw(row.take());
    }
    w.end_array();

    w.key("mapper_nodes");
    w.begin_array();
    for (const MapperNode& node : mapper_nodes) {
        util::JsonWriter row;
        row.begin_object();
        row.key("id");
        row.value(node.id);
        row.key("interval_index");
        row.value(node.interval_index);
        row.key("interval_center");
        row.value(node.interval_center);
        row.key("members");
        row.begin_array();
        for (uint32_t member : node.members) {
            row.value(member);
        }
        row.end_array();
        row.end_object();
        w.raw(row.take());
    }
    w.end_array();

    w.key("mapper_edges");
    w.begin_array();
    for (const Edge& edge : mapper_edges) {
        util::JsonWriter row;
        row.begin_object();
        row.key("source");
        row.value(edge.source);
        row.key("target");
        row.value(edge.target);
        row.key("weight");
        row.value(edge.weight);
        row.key("conductivity");
        row.value(edge.conductivity);
        row.key("length");
        row.value(edge.length);
        row.key("type");
        row.value(static_cast<std::uint32_t>(edge.type));
        row.end_object();
        w.raw(row.take());
    }
    w.end_array();

    // Wave 13 (§5.5): the readable form carries per-event maps; the
    // fixed-layout image stays owned by EventLog, so both directions
    // bridge through a staging log. The JSON form cannot carry a
    // non-image event_log_image (the non-finite-float rule's sibling): a
    // populated image that fails the round-trip check is a writer
    // failure, never a silently emptied timeline. An empty (or
    // zero-count) image writes the empty array — the one canonical
    // "no history" representation both formats agree on.
    w.key("event_log");
    w.begin_array();
    if (!event_log_image.empty()) {
        EventLog staging;
        staging.read_from(event_log_image);
        std::vector<std::byte> reparsed;
        staging.write_to(reparsed);
        if (reparsed != event_log_image) {
            throw std::runtime_error(
                "GraphSnapshot::write_json: event_log_image is not a "
                "complete event log image");
        }
        for (const GraphEvent& e : staging.events()) {
            util::JsonWriter row;
            row.begin_object();
            row.key("type");
            row.value(static_cast<std::uint32_t>(e.type));
            row.key("timestamp");
            row.value(e.timestamp);
            row.key("source");
            row.value(e.source);
            row.key("target");
            row.value(e.target);
            row.key("value");
            row.value(e.value);
            row.key("edge_type");
            row.value(static_cast<std::uint32_t>(e.edge_type));
            row.end_object();
            w.raw(row.take());
        }
    }
    w.end_array();

    w.key("stream_id");
    w.value(stream_id);
    if (history_known) {
        w.key("history");
        w.begin_object();
        w.key("first");
        w.value(history_first_seq);
        w.key("last");
        w.value(history_last_seq);
        w.key("truncated");
        w.value(static_cast<uint32_t>(history_truncated ? 1 : 0));
        w.end_object();
    }
    if (assertions_known) {
        w.key("assertions");
        w.begin_object();
        w.key("active");
        w.value(assertions_active);
        w.key("collapsed");
        w.value(assertions_collapsed);
        w.end_object();
    }
    if (persistence_source.known) {
        w.key("persistence");
        w.begin_object();
        w.key("statement");
        w.value(persistence_source.statement);
        w.key("rows");
        w.value(persistence_source.rows);
        w.key("radius");
        if (persistence_radius >= 0.0f) w.value(persistence_radius); else w.null_value();
        w.end_object();
    }
    if (mapper_source.known) {
        w.key("mapper");
        w.begin_object();
        w.key("statement");
        w.value(mapper_source.statement);
        w.key("rows");
        w.value(mapper_source.rows);
        w.end_object();
    }

    w.end_object();

    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    if (!out) {
        throw std::runtime_error("GraphSnapshot::write_json: cannot open '" +
                                path.string() + "' for writing");
    }
    out.write(w.str().data(), static_cast<std::streamsize>(w.str().size()));
    if (!out) {
        throw std::runtime_error("GraphSnapshot::write_json: failed to "
                                "write '" + path.string() + "'");
    }
}

std::expected<GraphSnapshot, std::string> GraphSnapshot::read_json(
    const std::filesystem::path& path) {
    const std::string prefix =
        "GraphSnapshot::read_json('" + path.string() + "'): ";
    auto text = read_whole_file(path);
    if (!text) return std::unexpected(prefix + "cannot open file for reading");

    JsonParser parser(*text);
    auto document = parser.parse_document();
    if (!document) return std::unexpected(prefix + document.error());

    auto decoded = decode_snapshot(*document);
    if (!decoded) return std::unexpected(prefix + decoded.error());
    return decoded;
}

}  // namespace apeiron::core
