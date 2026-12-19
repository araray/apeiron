// tests/test_json_output.cpp
// ============================================================================
// Apeiron — JSON Output / Export / Info Introspection Tests (T2-12)
// ============================================================================
//
// Covers the machine-readable output paths:
//   - util/Json.hpp: escape/number/edge-type tables + JsonWriter comma logic
//   - QueryResult::format_json(): exact schema per result variant, no
//     truncation (vs format()'s 50/20-row text caps), failures still emit
//     a valid {"success":false,...} object
//   - session_graph_export(): CSV block shape + RFC 4180 field quoting,
//     JSON round-trip against the live graph; x/y columns for stored
//     Embed2D points under the Python layer's presence rule
//   - arena_component_listing(): registry + edge-store introspection lines
//
// The production side is a *writer*, so the test side carries a strict
// mini JSON parser (full-consumption, \uXXXX incl. surrogate pairs, raw
// control bytes rejected) to prove the emitted text actually parses back.
//
// v0.9.0 — New file (T2-12: JSON output / export / info introspection).
// ============================================================================

#include "apeiron/Apeiron.hpp"

#include "test_helpers.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

using namespace apeiron;
using apeiron::test::TempFile;

namespace {

// ---- Mini JSON parser --------------------------------------------------------

struct JsonValue {
    enum class Kind { Null, Bool, Number, String, Array, Object };
    Kind kind = Kind::Null;
    bool boolean = false;
    double number = 0.0;
    std::string str;
    std::vector<JsonValue> items;                    // Array elements
    std::vector<std::pair<std::string, JsonValue>> members;  // Object

    [[nodiscard]] const JsonValue* find(std::string_view key) const {
        for (const auto& [k, v] : members) {
            if (k == key) return &v;
        }
        return nullptr;
    }
    [[nodiscard]] const JsonValue& at(std::size_t i) const { return items.at(i); }
    [[nodiscard]] std::size_t size() const { return items.size(); }
};

/// UTF-8-encode one code point (mirror of the writer's pass-through, so
/// \u-escapes round-trip to the same bytes the writer left untouched).
void append_utf8(std::string& out, std::uint32_t cp) {
    if (cp < 0x80u) {
        out += static_cast<char>(cp);
    } else if (cp < 0x800u) {
        out += static_cast<char>(0xC0u | (cp >> 6u));
        out += static_cast<char>(0x80u | (cp & 0x3Fu));
    } else if (cp < 0x10000u) {
        out += static_cast<char>(0xE0u | (cp >> 12u));
        out += static_cast<char>(0x80u | ((cp >> 6u) & 0x3Fu));
        out += static_cast<char>(0x80u | (cp & 0x3Fu));
    } else {
        out += static_cast<char>(0xF0u | (cp >> 18u));
        out += static_cast<char>(0x80u | ((cp >> 12u) & 0x3Fu));
        out += static_cast<char>(0x80u | ((cp >> 6u) & 0x3Fu));
        out += static_cast<char>(0x80u | (cp & 0x3Fu));
    }
}

class JsonParser {
public:
    explicit JsonParser(const std::string& text)
        : cur_(text.c_str()), end_(text.c_str() + text.size()) {}

    [[nodiscard]] JsonValue parse() {
        JsonValue v = parse_value();
        skip_ws();
        if (cur_ != end_) fail("trailing characters after value");
        return v;
    }

private:
    const char* cur_;
    const char* end_;

    [[noreturn]] static void fail(const std::string& why) {
        throw std::runtime_error("test JSON parser: " + why);
    }

    void skip_ws() {
        while (cur_ != end_ && (*cur_ == ' ' || *cur_ == '\t' ||
               *cur_ == '\n' || *cur_ == '\r')) {
            ++cur_;
        }
    }

    [[nodiscard]] char peek() {
        skip_ws();
        if (cur_ == end_) fail("unexpected end of input");
        return *cur_;
    }

    void expect(std::string_view token) {
        if (static_cast<std::size_t>(end_ - cur_) < token.size() ||
            std::string_view(cur_, token.size()) != token) {
            fail("expected '" + std::string(token) + "'");
        }
        cur_ += token.size();
    }

    [[nodiscard]] static JsonValue bool_value(bool b) {
        JsonValue v;
        v.kind = JsonValue::Kind::Bool;
        v.boolean = b;
        return v;
    }

    [[nodiscard]] static JsonValue string_value(std::string s) {
        JsonValue v;
        v.kind = JsonValue::Kind::String;
        v.str = std::move(s);
        return v;
    }

    [[nodiscard]] JsonValue parse_value() {
        const char c = peek();
        if (c == 'n') { expect("null"); return JsonValue{}; }
        if (c == 't') { expect("true"); return bool_value(true); }
        if (c == 'f') { expect("false"); return bool_value(false); }
        if (c == '"') return string_value(parse_string());
        if (c == '[') return parse_array();
        if (c == '{') return parse_object();
        return parse_number();
    }

    [[nodiscard]] JsonValue parse_array() {
        ++cur_;  // '['
        JsonValue v;
        v.kind = JsonValue::Kind::Array;
        if (peek() == ']') { ++cur_; return v; }
        for (;;) {
            v.items.push_back(parse_value());
            const char c = peek();
            if (c == ']') { ++cur_; return v; }
            if (c != ',') fail("expected ',' or ']' in array");
            ++cur_;
        }
    }

    [[nodiscard]] JsonValue parse_object() {
        ++cur_;  // '{'
        JsonValue v;
        v.kind = JsonValue::Kind::Object;
        if (peek() == '}') { ++cur_; return v; }
        for (;;) {
            if (peek() != '"') fail("expected object key string");
            std::string key = parse_string();
            if (peek() != ':') fail("expected ':' after object key");
            ++cur_;
            v.members.emplace_back(std::move(key), parse_value());
            const char c = peek();
            if (c == '}') { ++cur_; return v; }
            if (c != ',') fail("expected ',' or '}' in object");
            ++cur_;
        }
    }

    [[nodiscard]] JsonValue parse_number() {
        char* end = nullptr;
        const double value = std::strtod(cur_, &end);
        if (end == cur_) fail("invalid number");
        cur_ = end;
        JsonValue v;
        v.kind = JsonValue::Kind::Number;
        v.number = value;
        return v;
    }

    [[nodiscard]] std::string parse_string() {
        ++cur_;  // opening quote
        std::string out;
        for (;;) {
            if (cur_ == end_) fail("unterminated string");
            const char c = *cur_++;
            if (c == '"') return out;
            if (c != '\\') {
                const auto byte = static_cast<unsigned char>(c);
                if (byte < 0x20) fail("raw control byte inside string");
                out += c;
                continue;
            }
            if (cur_ == end_) fail("truncated escape");
            switch (*cur_++) {
                case '"':  out += '"';  break;
                case '\\': out += '\\'; break;
                case '/':  out += '/';  break;
                case 'b':  out += '\b'; break;
                case 'f':  out += '\f'; break;
                case 'n':  out += '\n'; break;
                case 'r':  out += '\r'; break;
                case 't':  out += '\t'; break;
                case 'u': {
                    std::uint32_t cp = hex4();
                    if (cp >= 0xD800u && cp <= 0xDBFFu) {
                        if (end_ - cur_ >= 6 && cur_[0] == '\\' && cur_[1] == 'u') {
                            cur_ += 2;
                            const std::uint32_t lo = hex4();
                            if (lo >= 0xDC00u && lo <= 0xDFFFu) {
                                cp = 0x10000u + ((cp - 0xD800u) << 10u) +
                                    (lo - 0xDC00u);
                            } else {
                                fail("unpaired high surrogate");
                            }
                        } else {
                            fail("unpaired high surrogate");
                        }
                    }
                    append_utf8(out, cp);
                    break;
                }
                default: fail("unknown escape sequence");
            }
        }
    }

    [[nodiscard]] std::uint32_t hex4() {
        if (end_ - cur_ < 4) fail("truncated \\u escape");
        std::uint32_t v = 0;
        for (int i = 0; i < 4; ++i) {
            const char c = *cur_++;
            v <<= 4;
            if (c >= '0' && c <= '9') {
                v += static_cast<std::uint32_t>(c - '0');
            } else if (c >= 'a' && c <= 'f') {
                v += static_cast<std::uint32_t>(c - 'a' + 10);
            } else if (c >= 'A' && c <= 'F') {
                v += static_cast<std::uint32_t>(c - 'A' + 10);
            } else {
                fail("bad hex digit in \\u escape");
            }
        }
        return v;
    }
};

[[nodiscard]] JsonValue json_parse(const std::string& text) {
    return JsonParser(text).parse();
}

/// Column index within a parsed "columns" array (throws when absent).
[[nodiscard]] std::size_t col_index(const JsonValue& cols, const char* name) {
    for (std::size_t i = 0; i < cols.size(); ++i) {
        if (cols.at(i).str == name) return i;
    }
    throw std::runtime_error(std::string("missing column '") + name + "'");
}

// ---- CSV splitting (RFC 4180) -----------------------------------------------

/// Split CSV text into records of fields. Handles quoted fields with embedded
/// commas/quotes (doubled); blank lines (the export block separator)
/// produce no record.
[[nodiscard]] std::vector<std::vector<std::string>>
split_csv(const std::string& text) {
    std::vector<std::vector<std::string>> records;
    std::vector<std::string> fields;
    std::string field;
    bool in_quotes = false;
    bool saw_field = false;

    auto end_field = [&] {
        fields.push_back(std::exchange(field, std::string()));
        saw_field = true;
    };
    auto end_record = [&] {
        records.push_back(std::exchange(fields, std::vector<std::string>()));
        field.clear();
        saw_field = false;
    };

    for (std::size_t i = 0; i < text.size(); ++i) {
        const char c = text[i];
        if (in_quotes) {
            if (c == '"') {
                if (i + 1 < text.size() && text[i + 1] == '"') {
                    field += '"';
                    ++i;
                } else {
                    in_quotes = false;
                }
            } else {
                field += c;
            }
        } else if (c == '"') {
            in_quotes = true;
            saw_field = true;
        } else if (c == ',') {
            end_field();
        } else if (c == '\r') {
            // Swallow CR so CRLF and LF behave identically.
        } else if (c == '\n') {
            if (saw_field || !field.empty()) {
                end_field();
                end_record();
            } else {
                field.clear();  // blank separator line
            }
        } else {
            field += c;
        }
    }
    if (saw_field || !field.empty()) {
        end_field();
        end_record();
    }
    return records;
}

// ---- Shared small helpers -----------------------------------------------------

/// Test-side twin of ArenaSession.cpp's clip_snippet: first max_len bytes,
/// cut back to a UTF-8 character boundary.
[[nodiscard]] std::string clip_text(const std::string& text,
                                   std::size_t max_len) {
    if (text.size() <= max_len) return text;
    std::size_t cut = max_len;
    while (cut > 0 &&
           (static_cast<unsigned char>(text[cut]) & 0xC0) == 0x80) {
        --cut;
    }
    return text.substr(0, cut);
}

[[nodiscard]] bool is_edge_type_name(const std::string& s) {
    static const std::array<std::string, 6> kNames = {
        "Original", "HNSW", "Hallucinated", "Physarum", "Manual", "Unknown",
    };
    return std::find(kNames.begin(), kNames.end(), s) != kNames.end();
}

[[nodiscard]] bool any_community_label(const ArenaSession& session) {
    for (uint32_t v : session.communities()) {
        if (v != 0) return true;
    }
    return false;
}

} // namespace

// ---------------------------------------------------------------------------
// util::Json.hpp units
// ---------------------------------------------------------------------------

TEST(JsonWriterUnit, EscapeRoundTripTorture) {
    std::string torture = "quote\" backslash\\ tab\t newline\n quote\"again ";
    torture.push_back('\x01');  // control byte -> \u0001
    torture.push_back('\x7F');   // DEL        -> \u007F
    torture += " emoji \xF0\x9F\x98\x80 end";

    const std::string quoted = util::json_quote(torture);
    // Control bytes are escaped; UTF-8 payload bytes pass through raw.
    EXPECT_NE(quoted.find("\\u0001"), std::string::npos);
    EXPECT_NE(quoted.find("\\u007F"), std::string::npos);
    EXPECT_NE(quoted.find("\xF0\x9F\x98\x80"), std::string::npos);

    // The quoted string is a complete JSON document that parses back to
    // the exact input.
    const JsonValue parsed = json_parse(quoted);
    ASSERT_EQ(parsed.kind, JsonValue::Kind::String);
    EXPECT_EQ(parsed.str, torture);

    // Empty string round-trips too.
    EXPECT_EQ(util::json_quote(""), "\"\"");
    EXPECT_EQ(json_parse("\"\"").str, std::string{});
}

TEST(JsonWriterUnit, BytesThatAreNotUtf8BecomeReplacementCharacters) {
    const std::string fffd = "\xEF\xBF\xBD";
    // Well-formed sequences of every length, including the edges of each
    // lead byte's range, pass through as they are.
    for (const std::string ok : {"\xC2\x80", "\xDF\xBF", "\xE0\xA0\x80", "\xED\x9F\xBF", "\xEE\x80\x80",
                                 "\xEF\xBF\xBF", "\xF0\x90\x80\x80", "\xF3\xBF\xBF\xBF", "\xF4\x8F\xBF\xBF"})
        EXPECT_EQ(util::json_quote("a" + ok + "b"), "\"a" + ok + "b\"") << ok.size();
    // A lone continuation, a bad lead, an overlong form, a surrogate, a code
    // point past U+10FFFF and a sequence cut short are each replaced byte by
    // byte; the following ASCII survives.
    const std::vector<std::pair<std::string, std::string>> bad = {
        {"\x80", fffd},
        {"\xFF\xFE", fffd + fffd},
        {"\xC0\xAF", fffd + fffd},
        {"\xC1\xBF", fffd + fffd},
        {"\xE0\x80\xAF", fffd + fffd + fffd},
        {"\xED\xA0\x80", fffd + fffd + fffd},
        {"\xF0\x80\x80\xAF", fffd + fffd + fffd + fffd},
        {"\xF4\x90\x80\x80", fffd + fffd + fffd + fffd},
        {"\xF5\x80\x80\x80", fffd + fffd + fffd + fffd},
        {"\xC3(", fffd + "("},
        {"\xE2\x82", fffd + fffd},
        {"\xF0\x9F\x98", fffd + fffd + fffd},
    };
    for (const auto& [in, want] : bad) {
        const std::string quoted = util::json_quote("x" + in + "y");
        EXPECT_EQ(quoted, "\"x" + want + "y\"") << quoted;
        const JsonValue parsed = json_parse(quoted);
        EXPECT_EQ(parsed.str, "x" + want + "y");
    }
}

TEST(JsonWriterUnit, NumberForms) {
    EXPECT_EQ(util::json_number(0.5f), "0.5");
    EXPECT_EQ(util::json_number(0.1f), "0.1");
    EXPECT_EQ(util::json_number(3.0f), "3");
    EXPECT_EQ(util::json_number(-2.5f), "-2.5");
    EXPECT_EQ(util::json_number(0.0f), "0");
    EXPECT_EQ(util::json_number(std::numeric_limits<float>::quiet_NaN()),
              "null");
    EXPECT_EQ(util::json_number(std::numeric_limits<float>::infinity()),
              "null");
    // Double overload.
    EXPECT_EQ(util::json_number(0.25), "0.25");
    EXPECT_EQ(util::json_number(42.0), "42");
}

TEST(JsonWriterUnit, EdgeTypeNames) {
    EXPECT_EQ(util::edge_type_name(0), "Original");
    EXPECT_EQ(util::edge_type_name(1), "HNSW");
    EXPECT_EQ(util::edge_type_name(2), "Hallucinated");
    EXPECT_EQ(util::edge_type_name(3), "Physarum");
    EXPECT_EQ(util::edge_type_name(4), "Manual");
    EXPECT_EQ(util::edge_type_name(200), "Unknown");
}

TEST(JsonWriterUnit, WriterComposition) {
    util::JsonWriter w;
    w.begin_object();
    w.key("a");
    w.value(std::int32_t{1});
    w.key("b");
    w.begin_array();
    w.value(true);
    w.value("x");
    w.value(2.5f);
    w.null_value();
    w.end_array();
    w.key("big");
    w.value(static_cast<std::uint64_t>(42));
    w.key("raw");
    w.raw("[1,2]");
    w.key("sv");
    w.value(std::string_view("literal"));
    w.end_object();
    EXPECT_EQ(w.take(),
              "{\"a\":1,\"b\":[true,\"x\",2.5,null],\"big\":42,"
              "\"raw\":[1,2],\"sv\":\"literal\"}");

    // Comma placement across nested containers in an array.
    util::JsonWriter nest;
    nest.begin_array();
    nest.begin_object();
    nest.key("k");
    nest.value(1);
    nest.end_object();
    nest.begin_object();
    nest.key("k");
    nest.value(2);
    nest.end_object();
    nest.end_array();
    EXPECT_EQ(nest.take(), "[{\"k\":1},{\"k\":2}]");
}

// ---------------------------------------------------------------------------
// QueryResult::format_json()
// ---------------------------------------------------------------------------

TEST(FormatJson, NodesExact) {
    core::Graph g(3);
    ASSERT_TRUE(g.add_edge(0, 1));
    ASSERT_TRUE(g.add_edge(1, 2));
    std::vector<uint32_t> communities = {5, 7, 9};

    query::ExecutorContext ctx;
    ctx.graph = &g;
    ctx.communities = &communities;
    query::Executor exec(ctx);
    auto res = exec.run("SELECT * FROM nodes");
    ASSERT_TRUE(res.success) << res.message;

    EXPECT_EQ(res.format_json(),
              "{\"success\":true,"
              "\"columns\":[\"node_id\",\"degree\",\"community\","
              "\"ch_score\",\"text_snippet\",\"ref\"],"
              "\"rows\":[[0,1,5,0,\"\",null],[1,2,7,0,\"\",null],[2,1,9,0,\"\",null]],"
              "\"message\":\"3 node(s) matched\",\"status\":\"ok\"}");
}

TEST(FormatJson, EdgesExact) {
    // One edge of each flavour; for_each_edge walks nodes in order and
    // exec_select keeps only src <= target, so rows come out as
    // (0,1), (0,2), (1,2).
    core::Graph g(3);
    ASSERT_TRUE(g.add_edge(0, 1, 0.5f));
    ASSERT_TRUE(g.add_edge(1, 2, 0.25f));
    ASSERT_TRUE(g.add_edge(0, 2, 0.75f, 1.0f, core::EdgeType::Hallucinated));

    query::ExecutorContext ctx;
    ctx.graph = &g;
    query::Executor exec(ctx);
    auto res = exec.run("SELECT * FROM edges");
    ASSERT_TRUE(res.success) << res.message;

    EXPECT_EQ(res.format_json(),
              "{\"success\":true,"
              "\"columns\":[\"source\",\"target\",\"weight\","
              "\"conductivity\",\"type\",\"key\",\"suppressed\",\"assertions\"],"
              // The keys are pinned: GRA-01 keys are the same in every build.
              "\"rows\":[[0,1,0.5,1,\"Original\",\"2b5406241802da85\",\"\",\"\"],"
              "[0,2,0.75,1,\"Hallucinated\",\"6c1238f9d0e56908\",\"\",\"\"],"
              "[1,2,0.25,1,\"Original\",\"994ce2f536073ce7\",\"\",\"\"]],"
              "\"message\":\"3 edge(s) matched\",\"status\":\"ok\"}");
}

TEST(FormatJson, EmptyNodeRows) {
    core::Graph g(3);
    ASSERT_TRUE(g.add_edge(0, 1));

    query::ExecutorContext ctx;
    ctx.graph = &g;
    query::Executor exec(ctx);
    auto res = exec.run("SELECT * FROM nodes WHERE degree > 100");
    ASSERT_TRUE(res.success);

    EXPECT_EQ(res.format_json(),
              "{\"success\":true,"
              "\"columns\":[\"node_id\",\"degree\",\"community\","
              "\"ch_score\",\"text_snippet\",\"ref\"],"
              "\"rows\":[],\"message\":\"0 node(s) matched\",\"status\":\"ok\"}");
}

TEST(FormatJson, FailureStillValidObject) {
    core::Graph g(2);
    query::ExecutorContext ctx;
    ctx.graph = &g;
    query::Executor exec(ctx);
    auto res = exec.run("SELECT * FROM clusters");
    ASSERT_FALSE(res.success);

    EXPECT_EQ(res.format_json(),
              "{\"success\":false,\"columns\":[],\"rows\":[],"
              "\"message\":\"No Mapper result. Run MAPPER first.\",\"status\":\"unavailable\","
              "\"error\":{\"code\":-2,\"stage\":\"execute\",\"begin\":0,\"end\":0,"
              "\"line\":0,\"column\":0,\"expected\":\"\",\"hint\":\"\",\"operation\":1}}");
}

TEST(FormatJson, FailureEscapesMessage) {
    query::QueryResult r{.success = false,
                         .message = "boom \"quoted\" and back\\slash, line\nbreak",
                         .data = {}};
    const std::string js = r.format_json();
    EXPECT_EQ(js,
              "{\"success\":false,\"columns\":[],\"rows\":[],"
              "\"message\":\"boom \\\"quoted\\\" and back\\\\slash, "
              "line\\nbreak\",\"status\":\"internal\"}");
    // Round-trip: the parser recovers the original message bytes. (Bind the
    // parsed document to a named variable — find() returns a pointer into
    // it, so a temporary would dangle.)
    const JsonValue parsed = json_parse(js);
    const JsonValue* msg = parsed.find("message");
    ASSERT_NE(msg, nullptr);
    EXPECT_EQ(msg->str, r.message);
}

TEST(FormatJson, PathResultRow) {
    query::QueryResult r{.success = true,
                         .message = "Path found",
                         .data = query::PathResult{.path = {1, 2, 3},
                                                   .total_conductivity = 0.5f,
                                                   .alive_edges = 4,
                                                   .iterations = 10,
                                                   .status = "found",
                                                   .hops = 2,
                                                   .length = 2.5}};
    EXPECT_EQ(r.format_json(),
              "{\"success\":true,"
              "\"columns\":[\"path\",\"total_conductivity\","
              "\"alive_edges\",\"iterations\",\"status\",\"hops\",\"length\",\"mode\","
              "\"cost_model\",\"cost\",\"bottleneck\",\"steps\",\"routes\",\"settled\","
              "\"exact\",\"excluded_types\"],"
              "\"rows\":[[[1,2,3],0.5,4,10,\"found\",2,2.5,\"flow\",\"flow\",0,null,[],[],0,true,[]]],"
              "\"message\":\"Path found\",\"status\":\"ok\"}");
}

TEST(FormatJson, NoPathRowCarriesTheStatus) {
    // An unreachable sink is a complete answer: one row carries the
    // explicit status (spec PTH-01), never an absent row.
    query::QueryResult r{.success = true,
                         .message = "No path found",
                         .data = query::PathResult{.path = {},
                                                   .total_conductivity = 0.0f,
                                                   .alive_edges = 0,
                                                   .iterations = 0,
                                                   .status = "no_path"}};
    EXPECT_EQ(r.format_json(),
              "{\"success\":true,"
              "\"columns\":[\"path\",\"total_conductivity\","
              "\"alive_edges\",\"iterations\",\"status\",\"hops\",\"length\",\"mode\","
              "\"cost_model\",\"cost\",\"bottleneck\",\"steps\",\"routes\",\"settled\","
              "\"exact\",\"excluded_types\"],"
              "\"rows\":[[[],0,0,0,\"no_path\",0,0,\"flow\",\"flow\",0,null,[],[],0,true,[]]],\"message\":\"No path found\",\"status\":\"ok\"}");
}

TEST(FormatJson, PredictionResultRow) {
    query::PredictionResult p;
    p.proposals = {{.source = 2, .target = 5, .score = 0.75f, .paths = 2, .internal = 2,
                    .witnesses = {{2, 3, 5}}}};
    p.candidates_evaluated = 42;
    p.links_inserted = 1;
    p.candidates_above_threshold = 3;
    p.next_source = 9;
    p.wedge_estimate = 11;
    query::QueryResult r{.success = true, .message = "predicted",
                         .data = std::move(p)};
    EXPECT_EQ(r.format_json(),
              "{\"success\":true,"
              "\"columns\":[\"proposals\",\"candidates_evaluated\","
              "\"links_inserted\",\"algorithm\",\"status\","
              "\"candidates_above_threshold\",\"next_source\",\"universe\","
              "\"wedge_estimate\",\"l3_estimate\",\"incomplete_pairs\"],"
              "\"rows\":[[[[2,5,0.75,2,2,[[2,3,5]]]],42,1,\"legacy_cn_v1\",\"complete\",3,9,"
              "\"global\",11,0,0]],"
              "\"message\":\"predicted\",\"status\":\"ok\"}");
}

TEST(FormatJson, MonostateMessageIsPayload) {
    query::QueryResult r{.success = true,
                         .message = "Nodes: 10\nEdges: 20",
                         .data = {}};
    EXPECT_EQ(r.format_json(),
              "{\"success\":true,\"columns\":[],\"rows\":[],"
              "\"message\":\"Nodes: 10\\nEdges: 20\",\"status\":\"ok\"}");
}

TEST(FormatJson, HomologyRow) {
    query::HomologyResult h;
    h.betti_0 = 2;
    h.betti_1 = 1;
    h.total_intervals = 3;
    h.max_persistence_0 = 0.5f;
    h.max_persistence_1 = 0.25f;
    h.barcode_text = "B0: 2\nB1: 1";
    h.status = "complete";
    h.completed_radius = 1.5f;
    h.edges = 6;
    h.triangles = 4;
    query::QueryResult r{.success = true, .message = "homology",
                        .data = std::move(h)};
    EXPECT_EQ(r.format_json(),
              "{\"success\":true,"
              "\"columns\":[\"betti_0\",\"betti_1\",\"total_intervals\","
              "\"max_persistence_0\",\"max_persistence_1\","
              "\"barcode_text\",\"status\",\"completed_radius\",\"edges\","
              "\"triangles\",\"suggested_radius\"],"
              "\"rows\":[[2,1,3,0.5,0.25,\"B0: 2\\nB1: 1\",\"complete\",1.5,6,4,0]],"
              "\"message\":\"homology\",\"status\":\"ok\"}");
}

TEST(FormatJson, ConsistencyRow) {
    query::ConsistencyQueryResult c;
    c.nodes_examined = 6;
    c.edges_examined = 5;
    c.flagged_count = 1;
    c.consistent_components = 2;
    c.total_components = 3;
    c.inconsistent_edges = 0;
    c.mean_delta = 0.25f;
    c.max_delta = 0.5f;
    c.frobenius_norm = 1.5f;
    c.threshold = 0.5f;
    c.restriction_mode = "identity";
    c.h1_dimension = 2;
    c.metadata_disagree_edges = 0;
    c.metadata_no_shared_edges = 0;
    c.metadata_conflict_fields = "";
    c.report_text = "OK";
    query::QueryResult r{.success = true, .message = "consistency",
                         .data = std::move(c)};
    EXPECT_EQ(r.format_json(),
              "{\"success\":true,"
              "\"columns\":[\"nodes_examined\",\"edges_examined\","
              "\"flagged_count\",\"consistent_components\","
              "\"total_components\",\"inconsistent_edges\","
              "\"mean_delta\",\"max_delta\",\"frobenius_norm\","
              "\"threshold\",\"restriction_mode\",\"h1_dimension\","
              "\"metadata_disagree_edges\",\"metadata_no_shared_edges\","
              "\"metadata_conflict_fields\",\"report_text\",\"field\","
              "\"active_rows\",\"rank_method\",\"parity_classes\","
              "\"parity_fields\",\"skipped_fields\"],"
              "\"rows\":[[6,5,1,2,3,0,0.25,0.5,1.5,0.5,"
              "\"identity\",2,0,0,\"\",\"OK\",\"\",0,\"\",0,\"\",\"\"]],"
              "\"message\":\"consistency\",\"status\":\"ok\"}");
}

TEST(FormatJson, NoTruncationUnlikeText) {
    // 60 rows: format() caps its table at 50, format_json() emits all rows.
    std::vector<query::NodeRow> rows;
    rows.reserve(60);
    for (uint32_t i = 0; i < 60; ++i) {
        rows.push_back(query::NodeRow{.node_id = i, .degree = 1, .community = 0,
                                    .ch_score = 0.5f,
                                    .text_snippet = "n" + std::to_string(i)});
    }
    query::QueryResult r{.success = true, .message = "60 node(s) matched",
                         .data = std::move(rows)};

    const std::string text = r.format();
    EXPECT_NE(text.find("... and 10 more"), std::string::npos);
    EXPECT_EQ(text.find("n59"), std::string::npos);

    const std::string js = r.format_json();
    EXPECT_NE(js.find("\"n59\""), std::string::npos);
    JsonValue v;
    ASSERT_NO_THROW(v = json_parse(js));
    const JsonValue* jrows = v.find("rows");
    ASSERT_NE(jrows, nullptr);
    EXPECT_EQ(jrows->size(), 60u);
}

// ---------------------------------------------------------------------------
// session_graph_export() (CSV + JSON) against a real ingested session
// ---------------------------------------------------------------------------

class JsonExportTest : public ::testing::Test {
protected:
    static constexpr uint32_t kDim = 16;
    static constexpr uint64_t kSeed = 12345;

    void SetUp() override {
        core::ArenaOptions opts;
        opts.path = arena_file_.path();
        opts.size_mb = 8;
        opts.entity_capacity = 1024;
        arena_ = std::make_unique<core::HyperArena>(opts);
    }

    /// Ingest a multi-chunk document whose chunks contain commas and quotes,
    /// so the CSV text column exercises RFC 4180 quoting.
    void ingest_document(const std::string& text) {
        TempFile doc(".txt");
        {
            std::ofstream out(doc.path());
            out << text;
        }

        auto embedder = std::make_unique<systems::StubEmbeddingProvider>(kDim,
                                                                     kSeed);
        systems::IngestConfig cfg;
        cfg.chunk.chunk_size = 128;
        cfg.chunk.chunk_overlap = 16;
        cfg.chunk.min_chunk_len = 16;
        cfg.graph_k = 5;

        systems::IngestPipeline pipeline(*arena_, std::move(embedder), cfg);
        auto result = pipeline.ingest_file(doc.path());
        ASSERT_TRUE(result.has_value()) << result.error();
        arena_->flush();
    }

    /// Text with commas, double quotes and multi-byte UTF-8, but no raw
    /// newlines (the CSV splitter handles those, but chunking on sentences
    /// keeps the comparison against get_text() simple).
    [[nodiscard]] static std::string sample_document() {
        std::string text;
        for (int i = 0; i < 20; ++i) {
            text += "Sentence " + std::to_string(i) +
                    " has commas, \"quotes\", plus — a dash. ";
        }
        return text;
    }

    TempFile arena_file_;
    std::unique_ptr<core::HyperArena> arena_;
};

TEST_F(JsonExportTest, CsvShapeAndFields) {
    ingest_document(sample_document());

    ArenaSession::Options opts;
    opts.read_only = true;
    auto session = ArenaSession::open(arena_file_.string(), opts);
    ASSERT_TRUE(session.has_value());
    const core::Graph& g = session->graph();
    const uint32_t n = session->node_count();
    ASSERT_GT(n, 1u);
    ASSERT_GT(g.num_edges(), 0u);

    const std::string csv =
        session_graph_export(*session, ExportFormat::CSV, opts.snippet_max_len);
    const auto records = split_csv(csv);

    // Node header + n node rows, blank separator (no record), edge header +
    // one row per directed half-edge.
    ASSERT_EQ(records.size(),
              static_cast<std::size_t>(2u + n + g.num_edges()));

    const auto& node_header = records[0];
    ASSERT_GE(node_header.size(), 4u);
    EXPECT_EQ(node_header[0], "node_id");
    EXPECT_EQ(node_header[1], "entity");
    EXPECT_EQ(node_header[2], "degree");
    std::size_t text_col = 3;
    const bool has_community = node_header.size() == 5u;
    if (has_community) {
        EXPECT_EQ(node_header[3], "community");
        EXPECT_EQ(node_header[4], "text");
        text_col = 4;
    } else {
        EXPECT_EQ(node_header[3], "text");
    }
    // The community column appears exactly when any label is non-zero.
    EXPECT_EQ(has_community, any_community_label(*session));

    for (uint32_t i = 0; i < n; ++i) {
        const auto& row = records[1u + i];
        ASSERT_EQ(row.size(), node_header.size()) << "node " << i;
        EXPECT_EQ(row[0], std::to_string(i));
        EXPECT_EQ(row[1], std::to_string(session->entity_of(i)));
        EXPECT_EQ(row[2], std::to_string(g.degree(i)));
        EXPECT_EQ(row[text_col],
                  clip_text(session->get_text(i), opts.snippet_max_len))
            << "node " << i;
    }

    const auto& edge_header = records[static_cast<std::size_t>(n) + 1];
    ASSERT_EQ(edge_header.size(), 6u);
    EXPECT_EQ(edge_header[0], "source");
    EXPECT_EQ(edge_header[1], "target");
    EXPECT_EQ(edge_header[2], "weight");
    EXPECT_EQ(edge_header[3], "conductivity");
    EXPECT_EQ(edge_header[4], "length");
    EXPECT_EQ(edge_header[5], "type");

    const std::size_t edge_base = static_cast<std::size_t>(n) + 2;
    for (uint32_t e = 0; e < g.num_edges(); ++e) {
        const auto& row = records[edge_base + e];
        ASSERT_EQ(row.size(), 6u) << "edge " << e;
        const unsigned long src =
            std::strtoul(row[0].c_str(), nullptr, 10);
        const unsigned long dst =
            std::strtoul(row[1].c_str(), nullptr, 10);
        EXPECT_LT(src, static_cast<unsigned long>(n));
        EXPECT_LT(dst, static_cast<unsigned long>(n));
        for (std::size_t f = 2; f <= 4; ++f) {
            EXPECT_TRUE(std::isfinite(std::strtod(row[f].c_str(), nullptr)))
                << "edge " << e << " numeric field " << f;
        }
        EXPECT_TRUE(is_edge_type_name(row[5])) << "edge " << e;
    }
}

TEST_F(JsonExportTest, JsonRoundTrip) {
    ingest_document(sample_document());

    ArenaSession::Options opts;
    opts.read_only = true;
    auto session = ArenaSession::open(arena_file_.string(), opts);
    ASSERT_TRUE(session.has_value());
    const core::Graph& g = session->graph();
    const uint32_t n = session->node_count();
    ASSERT_GT(n, 1u);

    JsonValue root;
    ASSERT_NO_THROW(root = json_parse(session_graph_export(
                        *session, ExportFormat::JSON, opts.snippet_max_len)));

    // Nodes table: columns match the presence rule, rows match the graph.
    const JsonValue* nodes = root.find("nodes");
    ASSERT_NE(nodes, nullptr);
    const JsonValue* cols = nodes->find("columns");
    const JsonValue* rows = nodes->find("rows");
    ASSERT_NE(cols, nullptr);
    ASSERT_NE(rows, nullptr);
    ASSERT_EQ(rows->size(), static_cast<std::size_t>(n));

    const std::size_t id_col = col_index(*cols, "node_id");
    const std::size_t ent_col = col_index(*cols, "entity");
    const std::size_t deg_col = col_index(*cols, "degree");
    const std::size_t text_col = col_index(*cols, "text");
    bool json_has_community = false;
    for (std::size_t i = 0; i < cols->size(); ++i) {
        json_has_community = json_has_community ||
                            cols->at(i).str == "community";
    }
    EXPECT_EQ(json_has_community, any_community_label(*session));

    for (uint32_t i = 0; i < n; ++i) {
        const JsonValue& row = rows->at(static_cast<std::size_t>(i));
        ASSERT_EQ(row.size(), cols->size()) << "node " << i;
        EXPECT_EQ(row.at(id_col).number, static_cast<double>(i));
        EXPECT_EQ(row.at(ent_col).number,
                  static_cast<double>(session->entity_of(i)));
        EXPECT_EQ(row.at(deg_col).number, static_cast<double>(g.degree(i)));
        EXPECT_EQ(row.at(text_col).str,
                  clip_text(session->get_text(i), opts.snippet_max_len))
            << "node " << i;
    }

    // Edges table: one row per directed half-edge, values in range.
    const JsonValue* edges = root.find("edges");
    ASSERT_NE(edges, nullptr);
    const JsonValue* ecols = edges->find("columns");
    const JsonValue* erows = edges->find("rows");
    ASSERT_NE(ecols, nullptr);
    ASSERT_NE(erows, nullptr);
    ASSERT_EQ(ecols->size(), 6u);
    ASSERT_EQ(erows->size(), static_cast<std::size_t>(g.num_edges()));

    const std::size_t src_col = col_index(*ecols, "source");
    const std::size_t tgt_col = col_index(*ecols, "target");
    const std::size_t type_col = col_index(*ecols, "type");
    for (std::size_t e = 0; e < erows->size(); ++e) {
        const JsonValue& row = erows->at(e);
        ASSERT_EQ(row.size(), 6u);
        EXPECT_GE(row.at(src_col).number, 0.0);
        EXPECT_LT(row.at(src_col).number, static_cast<double>(n));
        EXPECT_GE(row.at(tgt_col).number, 0.0);
        EXPECT_LT(row.at(tgt_col).number, static_cast<double>(n));
        EXPECT_TRUE(is_edge_type_name(row.at(type_col).str));
    }
}

TEST_F(JsonExportTest, Embed2dCoordsColumnsWhenPresent) {
    ingest_document(sample_document());

    // Store 2-D points for two entities through a WRITABLE session
    // (set_embed2d registers the Embed2D column on demand), flush,
    // then reopen read-only: the export presence rule mirrors the Python
    // layer's — with any point stored, every node row gains x,y before
    // text; entities without a point export empty cells / nulls.
    {
        auto writable = ArenaSession::open(arena_file_.string());
        ASSERT_TRUE(writable.has_value());
        ASSERT_GE(writable->node_count(), 3u);
        ASSERT_TRUE(writable->set_embed2d(0, -1.5f, 2.25f));
        ASSERT_TRUE(writable->set_embed2d(writable->node_count() - 1,
                                       3.0f, 0.125f));
        writable->arena().flush();
    }

    ArenaSession::Options opts;
    opts.read_only = true;
    auto session = ArenaSession::open(arena_file_.string(), opts);
    ASSERT_TRUE(session.has_value());
    const uint32_t n = session->node_count();
    ASSERT_GT(n, 1u);

    // CSV: x,y sit after degree/community and before text, row arity
    // pinned to the header for every node.
    const std::string csv = session_graph_export(
        *session, ExportFormat::CSV, opts.snippet_max_len);
    const auto records = split_csv(csv);
    ASSERT_GT(records.size(), static_cast<std::size_t>(n) + 1u);

    const auto& node_header = records[0];
    const auto col_of = [&node_header](const std::string& name) {
        const auto it =
            std::find(node_header.begin(), node_header.end(), name);
        return it == node_header.end()
                   ? std::string::npos
                   : static_cast<std::size_t>(it - node_header.begin());
    };
    const std::size_t x_col = col_of("x");
    const std::size_t y_col = col_of("y");
    const std::size_t text_col = col_of("text");
    ASSERT_NE(x_col, std::string::npos);
    ASSERT_NE(y_col, std::string::npos);
    ASSERT_NE(text_col, std::string::npos);
    EXPECT_EQ(y_col, x_col + 1);
    EXPECT_LT(col_of("degree"), x_col);
    EXPECT_LT(y_col, text_col);

    for (std::size_t i = 0; i < static_cast<std::size_t>(n); ++i) {
        const auto& row = records[1u + i];
        ASSERT_EQ(row.size(), node_header.size()) << "node " << i;
    }
    // Entity 0's point round-trips through the CSV cells.
    const auto& row0 = records[1];
    EXPECT_DOUBLE_EQ(std::strtod(row0[x_col].c_str(), nullptr), -1.5);
    EXPECT_DOUBLE_EQ(std::strtod(row0[y_col].c_str(), nullptr), 2.25);
    // A never-written entity reads back (0,0) through the zero-filled
    // block — the same values the Python layer's export emits.
    const auto& row_mid = records[1u + static_cast<std::size_t>(n) / 2];
    EXPECT_DOUBLE_EQ(std::strtod(row_mid[x_col].c_str(), nullptr), 0.0);
    EXPECT_DOUBLE_EQ(std::strtod(row_mid[y_col].c_str(), nullptr), 0.0);

    // JSON: same presence rule, values and nulls at the same positions.
    JsonValue root;
    ASSERT_NO_THROW(root = json_parse(session_graph_export(
                        *session, ExportFormat::JSON, opts.snippet_max_len)));
    const JsonValue* nodes = root.find("nodes");
    ASSERT_NE(nodes, nullptr);
    const JsonValue* cols = nodes->find("columns");
    const JsonValue* rows = nodes->find("rows");
    ASSERT_NE(cols, nullptr);
    ASSERT_NE(rows, nullptr);
    ASSERT_EQ(rows->size(), static_cast<std::size_t>(n));
    const std::size_t jx = col_index(*cols, "x");
    const std::size_t jy = col_index(*cols, "y");
    const std::size_t jtext = col_index(*cols, "text");
    EXPECT_EQ(jy, jx + 1);
    EXPECT_LT(jy, jtext);
    for (uint32_t i = 0; i < n; ++i) {
        const JsonValue& row = rows->at(static_cast<std::size_t>(i));
        ASSERT_EQ(row.size(), cols->size()) << "node " << i;
    }
    const JsonValue& jrow0 = rows->at(0);
    EXPECT_EQ(jrow0.at(jx).number, -1.5);
    EXPECT_EQ(jrow0.at(jy).number, 2.25);
    const JsonValue& jrow_mid = rows->at(static_cast<std::size_t>(n) / 2);
    EXPECT_EQ(jrow_mid.at(jx).kind, JsonValue::Kind::Number);
    EXPECT_EQ(jrow_mid.at(jx).number, 0.0);
    EXPECT_EQ(jrow_mid.at(jy).kind, JsonValue::Kind::Number);
    EXPECT_EQ(jrow_mid.at(jy).number, 0.0);
}

// ---------------------------------------------------------------------------
// arena_component_listing()
// ---------------------------------------------------------------------------

TEST(ArenaComponentListing, FreshArenaEmpty) {
    TempFile arena_file;
    core::ArenaOptions opts;
    opts.path = arena_file.path();
    opts.size_mb = 8;
    opts.entity_capacity = 1024;
    core::HyperArena arena(opts);

    // A directly-constructed arena registers no component columns...
    const std::string listing = arena_component_listing(arena);
    EXPECT_NE(listing.find("Component registry: empty"), std::string::npos);
    // ...but it pre-carves the persisted edge store, so the usage line
    // reports zero records over the reserved bytes.
    EXPECT_NE(listing.find("Edge store:      0 records, "), std::string::npos);

    // Legacy arenas (written before the edge store existed) carry all-zero
    // edge-store superblock fields; the listing then reports "none".
    arena.superblock().edge_store_offset = 0;
    arena.superblock().edge_store_capacity = 0;
    const std::string legacy = arena_component_listing(arena);
    EXPECT_NE(legacy.find("Edge store:      none"), std::string::npos);
}

TEST(ArenaComponentListing, RegisteredComponentsAndEdgeStore) {
    TempFile arena_file;
    core::ArenaOptions opts;
    opts.path = arena_file.path();
    opts.size_mb = 8;
    opts.entity_capacity = 1024;
    core::HyperArena arena(opts);

    auto id = arena.components().register_component<
        components::TopologyComponent>("Topology");
    ASSERT_TRUE(id.has_value());

    const std::string listing = arena_component_listing(arena);
    EXPECT_NE(listing.find("Component registry:"), std::string::npos);
    EXPECT_NE(listing.find("Topology"), std::string::npos);
    // TopologyComponent is 16 bytes; the array holds entity_capacity
    // (1024) elements.
    EXPECT_NE(listing.find("16 bytes"), std::string::npos);
    EXPECT_NE(listing.find("1024 elements"), std::string::npos);

    // A two-node pair persists as one symmetric record (GRA-01).
    core::Graph g(2);
    ASSERT_TRUE(g.add_edge(0, 1));
    auto saved = core::EdgeStore::save_graph(arena, g);
    ASSERT_TRUE(saved.ok) << saved.error;

    const std::string with_store = arena_component_listing(arena);
    EXPECT_NE(with_store.find("Edge store:      1 records, "), std::string::npos);
    EXPECT_NE(with_store.find(" bytes"), std::string::npos);
}
