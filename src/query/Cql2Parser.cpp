// src/query/Cql2Parser.cpp
// ============================================================================
// Apeiron — CQL dialect 2: lexer, parser and normal form (see Cql2.hpp)
// ============================================================================

#include "apeiron/query/Cql2.hpp"

#include "apeiron/util/Json.hpp"

#include <algorithm>

namespace apeiron::query::cql2 {

namespace {

bool iequals(std::string_view a, std::string_view b) {
    return a.size() == b.size() &&
           std::equal(a.begin(), a.end(), b.begin(), [](char x, char y) {
               const auto lo = [](char c) { return c >= 'A' && c <= 'Z' ? char(c + 32) : c; };
               return lo(x) == lo(y);
           });
}

std::string fold(std::string_view s) {
    std::string out(s);
    for (auto& c : out)
        if (c >= 'A' && c <= 'Z') c = char(c + 32);
    return out;
}

bool is_letter(char c) { return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z'); }
bool is_digit(char c) { return c >= '0' && c <= '9'; }

// ---- UTF-8 ---------------------------------------------------------------------

/// Length of the valid UTF-8 sequence at `i`, or 0.
std::size_t utf8_len(std::string_view s, std::size_t i) {
    const auto b = [&](std::size_t k) { return static_cast<unsigned char>(s[k]); };
    const unsigned char c = b(i);
    if (c < 0x80) return 1;
    std::size_t n;
    uint32_t cp;
    if ((c & 0xE0) == 0xC0) { n = 2; cp = c & 0x1F; }
    else if ((c & 0xF0) == 0xE0) { n = 3; cp = c & 0x0F; }
    else if ((c & 0xF8) == 0xF0) { n = 4; cp = c & 0x07; }
    else return 0;
    if (i + n > s.size()) return 0;
    for (std::size_t k = 1; k < n; ++k) {
        if ((b(i + k) & 0xC0) != 0x80) return 0;
        cp = (cp << 6) | (b(i + k) & 0x3F);
    }
    if ((n == 2 && cp < 0x80) || (n == 3 && cp < 0x800) || (n == 4 && cp < 0x10000)) return 0;
    if (cp > 0x10FFFF || (cp >= 0xD800 && cp <= 0xDFFF)) return 0;
    return n;
}

void put_utf8(std::string& out, uint32_t cp) {
    if (cp < 0x80) {
        out += char(cp);
    } else if (cp < 0x800) {
        out += char(0xC0 | (cp >> 6));
        out += char(0x80 | (cp & 0x3F));
    } else if (cp < 0x10000) {
        out += char(0xE0 | (cp >> 12));
        out += char(0x80 | ((cp >> 6) & 0x3F));
        out += char(0x80 | (cp & 0x3F));
    } else {
        out += char(0xF0 | (cp >> 18));
        out += char(0x80 | ((cp >> 12) & 0x3F));
        out += char(0x80 | ((cp >> 6) & 0x3F));
        out += char(0x80 | (cp & 0x3F));
    }
}

// ---- Lexer -----------------------------------------------------------------------

struct Tok {
    enum class T : uint8_t { Name, Number, String, Sym, End };
    T type = T::End;
    std::string text;  ///< Name/Number: as written; String: decoded; Sym: the symbol
    Span span;
};

Diagnostic diag(std::string code, std::string stage, std::string message, Span span,
                std::string expected = {}, std::string hint = {}) {
    Diagnostic d;
    d.code = std::move(code);
    d.stage = std::move(stage);
    d.message = std::move(message);
    d.span = span;
    d.expected = std::move(expected);
    d.hint = std::move(hint);
    return d;
}

std::optional<Diagnostic> lex(std::string_view s, uint32_t max_tokens, std::vector<Tok>& out) {
    for (std::size_t i = 0; i < s.size();) {
        const std::size_t n = utf8_len(s, i);
        if (n == 0)
            return diag("ENCODING", "lex", "the query is not valid UTF-8",
                        Span{uint32_t(i), uint32_t(i + 1)}, {}, "submit UTF-8 text");
        i += n;
    }
    std::size_t i = 0;
    const auto at = [&](std::size_t k) { return k < s.size() ? s[k] : '\0'; };
    while (true) {
        while (i < s.size() && (s[i] == ' ' || s[i] == '\t' || s[i] == '\n' || s[i] == '\r')) ++i;
        if (out.size() >= max_tokens)
            return diag("LIMIT", "lex", "more than " + std::to_string(max_tokens) + " tokens",
                        Span{uint32_t(i), uint32_t(i)}, {}, "split the script");
        const uint32_t b = uint32_t(i);
        if (i >= s.size()) {
            out.push_back({Tok::T::End, {}, {b, b}});
            return std::nullopt;
        }
        const char c = s[i];
        if (is_letter(c) || c == '_') {
            while (i < s.size() && (is_letter(s[i]) || is_digit(s[i]) || s[i] == '_')) ++i;
            out.push_back({Tok::T::Name, std::string(s.substr(b, i - b)), {b, uint32_t(i)}});
            continue;
        }
        if (is_digit(c) || (c == '-' && is_digit(at(i + 1)))) {
            if (c == '-') ++i;
            const auto uint = [&](const char* what) -> std::optional<Diagnostic> {
                const std::size_t start = i;
                while (i < s.size() && is_digit(s[i])) ++i;
                if (i == start)
                    return diag("SYNTAX", "lex", std::string("malformed number: ") + what +
                                                     " needs digits",
                                Span{b, uint32_t(i)}, "digit");
                if (s[start] == '0' && i - start > 1)
                    return diag("SYNTAX", "lex", "malformed number: a leading zero",
                                Span{b, uint32_t(i)}, {}, "write the number without leading zeros");
                return std::nullopt;
            };
            if (auto e = uint("the integer part")) return e;
            if (at(i) == '.') {
                ++i;
                if (!is_digit(at(i)))
                    return diag("SYNTAX", "lex", "malformed number: a digit must follow '.'",
                                Span{b, uint32_t(i)}, "digit");
                while (i < s.size() && is_digit(s[i])) ++i;
            }
            if (at(i) == 'e' || at(i) == 'E') {
                ++i;
                if (at(i) == '+' || at(i) == '-') ++i;
                if (auto e = uint("the exponent")) return e;
            }
            if (is_letter(at(i)) || at(i) == '_' || at(i) == '.')
                return diag("SYNTAX", "lex", "malformed number", Span{b, uint32_t(i + 1)}, {},
                            "separate the number from the next word");
            out.push_back({Tok::T::Number, std::string(s.substr(b, i - b)), {b, uint32_t(i)}});
            continue;
        }
        if (c == '"') {
            std::string text;
            ++i;
            bool closed = false;
            while (i < s.size()) {
                const unsigned char ch = static_cast<unsigned char>(s[i]);
                if (ch == '"') {
                    ++i;
                    closed = true;
                    break;
                }
                if (ch < 0x20)
                    return diag("SYNTAX", "lex", "a control character inside a string",
                                Span{uint32_t(i), uint32_t(i + 1)}, {},
                                "escape it (\\n, \\t, \\u00XX)");
                if (ch != '\\') {
                    const std::size_t n = utf8_len(s, i);
                    text.append(s.substr(i, n));
                    i += n;
                    continue;
                }
                const uint32_t esc = uint32_t(i);
                ++i;
                if (i >= s.size())
                    return diag("SYNTAX", "lex", "an incomplete escape", Span{esc, uint32_t(i)},
                                "one of \\\" \\\\ \\/ \\b \\f \\n \\r \\t \\uXXXX");
                const char e = s[i++];
                switch (e) {
                    case '"': text += '"'; break;
                    case '\\': text += '\\'; break;
                    case '/': text += '/'; break;
                    case 'b': text += '\b'; break;
                    case 'f': text += '\f'; break;
                    case 'n': text += '\n'; break;
                    case 'r': text += '\r'; break;
                    case 't': text += '\t'; break;
                    case 'u': {
                        const auto hex4 = [&](uint32_t& v) {
                            if (i + 4 > s.size()) return false;
                            v = 0;
                            for (int k = 0; k < 4; ++k) {
                                const char h = s[i + std::size_t(k)];
                                v <<= 4;
                                if (is_digit(h)) v |= uint32_t(h - '0');
                                else if (h >= 'a' && h <= 'f') v |= uint32_t(h - 'a' + 10);
                                else if (h >= 'A' && h <= 'F') v |= uint32_t(h - 'A' + 10);
                                else return false;
                            }
                            i += 4;
                            return true;
                        };
                        uint32_t cp = 0;
                        if (!hex4(cp))
                            return diag("SYNTAX", "lex", "an incomplete \\u escape",
                                        Span{esc, uint32_t(std::min(i + 4, s.size()))}, "four hex digits");
                        if (cp >= 0xD800 && cp <= 0xDBFF) {
                            uint32_t lo = 0;
                            if (at(i) != '\\' || at(i + 1) != 'u')
                                return diag("ENCODING", "lex", "a lone high surrogate",
                                            Span{esc, uint32_t(i)}, "a \\uDC00-\\uDFFF low surrogate");
                            i += 2;
                            if (!hex4(lo) || lo < 0xDC00 || lo > 0xDFFF)
                                return diag("ENCODING", "lex", "a lone high surrogate",
                                            Span{esc, uint32_t(i)}, "a \\uDC00-\\uDFFF low surrogate");
                            cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
                        } else if (cp >= 0xDC00 && cp <= 0xDFFF) {
                            return diag("ENCODING", "lex", "a lone low surrogate", Span{esc, uint32_t(i)});
                        }
                        put_utf8(text, cp);
                        break;
                    }
                    default:
                        return diag("SYNTAX", "lex", std::string("an unknown escape \\") + e,
                                    Span{esc, uint32_t(i)},
                                    "one of \\\" \\\\ \\/ \\b \\f \\n \\r \\t \\uXXXX");
                }
            }
            if (!closed)
                return diag("SYNTAX", "lex", "an unterminated string", Span{b, uint32_t(i)}, "\"");
            out.push_back({Tok::T::String, std::move(text), {b, uint32_t(i)}});
            continue;
        }
        static constexpr std::string_view two[] = {"!=", "<>", "<=", ">="};
        bool matched = false;
        for (const auto t : two) {
            if (s.substr(i, 2) == t) {
                out.push_back({Tok::T::Sym, std::string(t), {b, uint32_t(i + 2)}});
                i += 2;
                matched = true;
                break;
            }
        }
        if (matched) continue;
        if (std::string_view("=<>(),;*").find(c) != std::string_view::npos) {
            out.push_back({Tok::T::Sym, std::string(1, c), {b, uint32_t(i + 1)}});
            ++i;
            continue;
        }
        const std::size_t n = std::max<std::size_t>(1, utf8_len(s, i));
        return diag("SYNTAX", "lex", "an unexpected character '" + std::string(s.substr(i, n)) + "'",
                    Span{b, uint32_t(i + n)}, {}, c == '\'' ? "strings use double quotes" : "");
    }
}

// ---- Parser ----------------------------------------------------------------------------

constexpr std::string_view kOperations[] = {"SEARCH", "NEAREST", "EXPLORE", "PATHFIND", "PREDICT",
                                            "HOMOLOGY", "COMMUNITY", "MAPPER", "CONSISTENCY",
                                            "STATS", "HELP", "SELECT", "PACKET", "RERANK", "LINK"};
constexpr std::string_view kTables[] = {"nodes", "edges", "clusters", "proposals", "evidence"};

struct Failure {
    Diagnostic d;
};

class Parser {
public:
    Parser(const std::vector<Tok>& t, const Limits& l, bool script) : t_(t), limits_(l), script_(script) {}

    Script run() {
        Script out;
        out.script_mode = script_;
        while (true) {
            if (cur().type == Tok::T::End) {
                if (out.statements.empty())
                    fail("SYNTAX", "an empty submission", cur().span, "a statement");
                break;
            }
            if (out.statements.size() >= limits_.max_statements)
                fail("LIMIT", "more than " + std::to_string(limits_.max_statements) + " statements",
                     cur().span, {}, "split the script");
            index_ = out.statements.size();
            Statement s = statement();
            if (s.span.end - s.span.begin > limits_.max_statement_bytes)
                fail("LIMIT", "a statement of " + std::to_string(s.span.end - s.span.begin) +
                                  " bytes, above " + std::to_string(limits_.max_statement_bytes),
                     s.span, {}, "shorten the statement");
            out.statements.push_back(std::move(s));
            if (cur().type == Tok::T::End) break;
            if (is_sym(";")) {
                if (!script_)
                    fail("SYNTAX", "a semicolon outside a script", cur().span, "end of input",
                         "submit one statement, or run it as a script");
                ++pos_;
                continue;
            }
            fail("SYNTAX", "unexpected " + describe(cur()) + " after the statement", cur().span,
                 script_ ? "';' or end of input" : "end of input");
        }
        return out;
    }

    std::size_t index() const { return index_; }

private:
    const std::vector<Tok>& t_;
    const Limits& limits_;
    bool script_;
    std::size_t pos_ = 0;
    std::size_t index_ = 0;
    uint32_t depth_ = 0;

    const Tok& cur() const { return t_[pos_]; }
    const Tok& peek(std::size_t k = 1) const { return t_[std::min(pos_ + k, t_.size() - 1)]; }
    bool is_sym(std::string_view s) const { return cur().type == Tok::T::Sym && cur().text == s; }
    bool is_word(std::string_view w) const { return cur().type == Tok::T::Name && iequals(cur().text, w); }

    static std::string describe(const Tok& t) {
        switch (t.type) {
            case Tok::T::End: return "end of input";
            case Tok::T::Name: return "'" + t.text + "'";
            case Tok::T::Number: return "the number " + t.text;
            case Tok::T::String: return "a string";
            case Tok::T::Sym: return "'" + t.text + "'";
        }
        return "a token";
    }

    [[noreturn]] void fail(std::string code, std::string message, Span span, std::string expected = {},
                           std::string hint = {}) {
        throw Failure{diag(std::move(code), "parse", std::move(message), span, std::move(expected),
                           std::move(hint))};
    }

    void expect_word(std::string_view w) {
        if (!is_word(w)) fail("SYNTAX", "expected " + std::string(w) + ", found " + describe(cur()),
                              cur().span, std::string(w));
        ++pos_;
    }

    void expect_sym(std::string_view s) {
        if (!is_sym(s)) fail("SYNTAX", "expected '" + std::string(s) + "', found " + describe(cur()),
                             cur().span, "'" + std::string(s) + "'");
        ++pos_;
    }

    static bool reserved(std::string_view n) {
        return iequals(n, "TRUE") || iequals(n, "FALSE") || iequals(n, "NULL") || iequals(n, "AS");
    }

    std::pair<std::string, Span> name(const char* what, bool alias_position = false) {
        if (cur().type != Tok::T::Name)
            fail("SYNTAX", std::string("expected ") + what + ", found " + describe(cur()), cur().span,
                 what, "a name is a letter or _ followed by letters, digits or _");
        if (alias_position && reserved(cur().text))
            fail("RESERVED_NAME", "'" + cur().text + "' is reserved and cannot be " + what,
                 cur().span, what, "choose another name");
        auto out = std::pair{cur().text, cur().span};
        ++pos_;
        return out;
    }

    std::pair<std::string, Span> string(const char* what) {
        if (cur().type != Tok::T::String)
            fail("SYNTAX", std::string("expected ") + what + " (a double-quoted string), found " +
                               describe(cur()),
                 cur().span, "string");
        auto out = std::pair{cur().text, cur().span};
        ++pos_;
        return out;
    }

    NodeRef node(const char* what) {
        if (cur().type == Tok::T::String) {
            NodeRef r{true, cur().text, cur().span};
            ++pos_;
            return r;
        }
        if (cur().type == Tok::T::Number) {
            const auto& x = cur().text;
            if (x[0] == '-' || x.find_first_of(".eE") != std::string::npos)
                fail("TYPE", std::string(what) + " must be a row number or a quoted passage ID, not " +
                                 x,
                     cur().span, "unsigned integer or string");
            NodeRef r{false, x, cur().span};
            ++pos_;
            return r;
        }
        fail("SYNTAX", std::string("expected ") + what + ", found " + describe(cur()), cur().span,
             "row number or quoted passage ID");
    }

    Value value(bool option_position) {
        const Tok& k = cur();
        Value v;
        v.span = k.span;
        switch (k.type) {
            case Tok::T::Number: v.kind = Value::Kind::Number; v.text = k.text; break;
            case Tok::T::String: v.kind = Value::Kind::String; v.text = k.text; break;
            case Tok::T::Name:
                if (iequals(k.text, "TRUE")) v.kind = Value::Kind::True;
                else if (iequals(k.text, "FALSE")) v.kind = Value::Kind::False;
                else if (iequals(k.text, "NULL")) v.kind = Value::Kind::Null;
                else if (iequals(k.text, "AS"))
                    fail("RESERVED_NAME", std::string("AS is reserved and cannot be ") +
                                              (option_position ? "an option value" : "a value"),
                         k.span, "value");
                else {
                    v.kind = Value::Kind::Name;
                    v.text = k.text;
                }
                if (v.kind != Value::Kind::Name) v.text = fold(k.text);
                break;
            default:
                fail("SYNTAX", "expected a value, found " + describe(k), k.span,
                     "number, string, name, TRUE, FALSE or NULL");
        }
        ++pos_;
        return v;
    }

    std::vector<Option> options() {
        std::vector<Option> out;
        while (cur().type == Tok::T::Name && peek().type == Tok::T::Sym && peek().text == "=") {
            Option o;
            o.name = fold(cur().text);
            o.name_span = cur().span;
            pos_ += 2;
            o.value = value(true);
            o.span = Span{o.name_span.begin, o.value.span.end};
            out.push_back(std::move(o));
        }
        return out;
    }

    uint32_t last_end() const { return pos_ == 0 ? 0 : t_[pos_ - 1].span.end; }

    Statement statement() {
        Statement s;
        const uint32_t begin = cur().span.begin;
        if (cur().type != Tok::T::Name)
            fail("SYNTAX", "expected a statement, found " + describe(cur()), cur().span,
                 "a statement keyword", "try HELP");
        const std::string head = fold(cur().text);
        if (head == "explain") {
            ++pos_;
            s.kind = Kind::Explain;
            s.options = options();  // EXPLAIN's own: budget, after
            if (cur().type != Tok::T::Name || !is_operation(cur().text))
                fail("SYNTAX", "EXPLAIN wraps a read: expected an operation, found " + describe(cur()),
                     cur().span, "SEARCH, NEAREST, EXPLORE, PATHFIND, PREDICT, HOMOLOGY, COMMUNITY, "
                                 "MAPPER, CONSISTENCY, STATS, HELP, SELECT, PACKET or RERANK");
            query(s);
        } else if (head == "fork") {
            ++pos_;
            s.kind = Kind::Fork;
            std::tie(s.name, s.name_span) = name("a branch name", true);
            expect_word("FROM");
            std::tie(s.other, s.other_span) = name("a branch name");
        } else if (head == "use" || head == "discard") {
            ++pos_;
            s.kind = head == "use" ? Kind::Use : Kind::Discard;
            std::tie(s.name, s.name_span) = name("a branch name");
        } else if (head == "apply") {
            ++pos_;
            s.kind = Kind::Apply;
            std::tie(s.name, s.name_span) = name("a named proposal result");
            s.options = options();
        } else if (head == "exclude") {
            ++pos_;
            s.kind = Kind::Exclude;
            if (!(is_word("EDGE") || is_word("PASSAGE") || is_word("FAMILY")))
                fail("SYNTAX", "expected EDGE, PASSAGE or FAMILY, found " + describe(cur()),
                     cur().span, "EDGE, PASSAGE or FAMILY");
            s.target_kind = fold(cur().text);
            s.target_kind_span = cur().span;
            ++pos_;
            std::tie(s.text, s.text_span) = string("the excluded target");
            s.options = options();
        } else if (head == "substitute") {
            // SUBSTITUTE name option=value (spec Part 14, "Substitute"):
            // one declared parameter of a named result's question.
            ++pos_;
            s.kind = Kind::Substitute;
            std::tie(s.name, s.name_span) = name("a named result");
            s.options = options();
            if (s.options.size() != 1)
                fail("SYNTAX", "SUBSTITUTE replaces exactly one option of the named result's question",
                     s.options.empty() ? cur().span : s.options[1].span, "one option=value");
        } else if (head == "compare") {
            ++pos_;
            s.kind = Kind::Compare;
            std::tie(s.name, s.name_span) = name("a branch name");
            expect_word("WITH");
            std::tie(s.other, s.other_span) = name("a branch name");
            s.options = options();
        } else if (head == "save") {
            ++pos_;
            s.kind = Kind::Save;
            std::tie(s.name, s.name_span) = name("a named result or branch");
            expect_word("AS");
            std::tie(s.text, s.text_span) = string("the destination");
        } else if (head == "restore") {
            ++pos_;
            s.kind = Kind::Restore;
            std::tie(s.name, s.name_span) = name("a branch name", true);
            expect_word("FROM");
            std::tie(s.text, s.text_span) = string("the saved record");
        } else if (head == "undo" || head == "redo") {
            ++pos_;
            s.kind = head == "undo" ? Kind::Undo : Kind::Redo;
        } else if (is_operation(cur().text)) {
            s.kind = Kind::Query;
            query(s);
        } else {
            fail("SYNTAX", "unknown statement '" + cur().text + "'", cur().span,
                 "a statement keyword",
                 "dialect 2 has SEARCH, NEAREST, EXPLORE, PATHFIND, PREDICT, HOMOLOGY, COMMUNITY, "
                 "MAPPER, CONSISTENCY, STATS, HELP, SELECT, PACKET, RERANK, EXPLAIN, FORK, USE, DISCARD, APPLY, "
                 "EXCLUDE, COMPARE, SAVE, UNDO and REDO; v1 commands need --dialect 1");
        }
        s.span = Span{begin, last_end()};
        return s;
    }

    static bool is_operation(std::string_view w) {
        return std::any_of(std::begin(kOperations), std::end(kOperations),
                           [&](std::string_view k) { return iequals(k, w); });
    }

    void query(Statement& s) {
        Operation o;
        const Tok head = cur();
        const std::string kw = fold(head.text);
        ++pos_;
        if (kw == "search" || kw == "explore" || kw == "packet" || kw == "rerank") {
            o.op = kw == "search" ? Op::Search : kw == "explore" ? Op::Explore : kw == "packet" ? Op::Packet : Op::Rerank;
            std::tie(o.text, o.text_span) = string(o.op == Op::Packet ? "the question" : "the query text");
            o.options = options();
        } else if (kw == "nearest") {
            o.op = Op::Nearest;
            o.from = node("a node");
            o.options = options();
        } else if (kw == "pathfind" || kw == "link") {
            o.op = kw == "link" ? Op::Link : Op::Pathfind;
            o.from = node("the source node");
            expect_word("TO");
            o.to = node("the target node");
            o.options = options();
        } else if (kw == "help") {
            o.op = Op::Help;
            const bool alias_next = is_word("AS") && peek().type == Tok::T::Name;
            if (cur().type == Tok::T::Name && !alias_next) {
                o.topic = cur().text;
                o.topic_span = cur().span;
                ++pos_;
            }
        } else if (kw == "select") {
            o.op = Op::Select;
            expect_sym("*");
            expect_word("FROM");
            if (cur().type != Tok::T::Name ||
                std::none_of(std::begin(kTables), std::end(kTables),
                             [&](std::string_view t) { return iequals(t, cur().text); }))
                fail("SYNTAX", "expected a table, found " + describe(cur()), cur().span,
                     "nodes, edges, clusters, proposals or evidence");
            o.table = fold(cur().text);
            o.table_span = cur().span;
            ++pos_;
            if (is_word("WHERE")) {
                ++pos_;
                o.where = expr();
            }
            if (is_word("LIMIT")) {
                ++pos_;
                const Tok& n = cur();
                if (n.type != Tok::T::Number || n.text[0] == '-' ||
                    n.text.find_first_of(".eE") != std::string::npos)
                    fail(n.type == Tok::T::Number ? "RANGE" : "SYNTAX",
                         "LIMIT takes an unsigned integer, found " + describe(n), n.span,
                         "unsigned integer");
                uint64_t v = 0;
                for (const char c : n.text) {
                    if (v > (UINT64_MAX - uint64_t(c - '0')) / 10)
                        fail("RANGE", "LIMIT " + n.text + " overflows", n.span, "unsigned integer");
                    v = v * 10 + uint64_t(c - '0');
                }
                o.limit = v;
                o.limit_span = n.span;
                ++pos_;
            }
        } else {
            static const std::map<std::string, Op> rest = {
                {"predict", Op::Predict}, {"homology", Op::Homology}, {"community", Op::Community},
                {"mapper", Op::Mapper}, {"consistency", Op::Consistency}, {"stats", Op::Stats}};
            o.op = rest.at(kw);
            o.options = options();
        }
        o.span = Span{head.span.begin, last_end()};
        if (is_word("AS")) {
            ++pos_;
            std::tie(s.alias, s.alias_span) = name("a result name", true);
        }
        s.operation = std::move(o);
    }

    // expr = term {OR term}; term = factor {AND factor}
    std::shared_ptr<const Expr> expr() {
        enter();
        auto first = term();
        std::vector<std::shared_ptr<const Expr>> parts{first};
        while (is_word("OR")) {
            ++pos_;
            parts.push_back(term());
        }
        --depth_;
        if (parts.size() == 1) return first;
        auto e = std::make_shared<Expr>();
        e->kind = Expr::Kind::Or;
        e->span = Span{parts.front()->span.begin, parts.back()->span.end};
        e->children = std::move(parts);
        return e;
    }

    std::shared_ptr<const Expr> term() {
        auto first = factor();
        std::vector<std::shared_ptr<const Expr>> parts{first};
        while (is_word("AND")) {
            ++pos_;
            parts.push_back(factor());
        }
        if (parts.size() == 1) return first;
        auto e = std::make_shared<Expr>();
        e->kind = Expr::Kind::And;
        e->span = Span{parts.front()->span.begin, parts.back()->span.end};
        e->children = std::move(parts);
        return e;
    }

    void enter() {
        const uint32_t cap = limits_.max_ast_depth == 0 || limits_.max_ast_depth > kMaxAstDepthCeiling
                                 ? kMaxAstDepthCeiling
                                 : limits_.max_ast_depth;
        if (++depth_ > cap)
            fail("LIMIT", "expression nesting deeper than " + std::to_string(cap), cur().span, {},
                 cap == kMaxAstDepthCeiling ? "simplify the WHERE clause (" + std::to_string(cap) +
                                                  " levels is the ceiling)"
                                            : "simplify the WHERE clause or raise query.max_ast_depth");
    }

    std::shared_ptr<const Expr> factor() {
        const uint32_t begin = cur().span.begin;
        if (is_word("NOT")) {
            ++pos_;
            enter();
            auto inner = factor();
            --depth_;
            auto e = std::make_shared<Expr>();
            e->kind = Expr::Kind::Not;
            e->children = {inner};
            e->span = Span{begin, inner->span.end};
            return e;
        }
        if (is_sym("(")) {
            ++pos_;
            auto inner = expr();
            expect_sym(")");
            auto e = std::make_shared<Expr>(*inner);
            e->span = Span{begin, last_end()};
            return e;
        }
        auto e = std::make_shared<Expr>();
        std::tie(e->name, e->name_span) = name("a field or function");
        if (is_sym("(")) {
            ++pos_;
            e->kind = Expr::Kind::Call;
            if (!is_sym(")")) {
                e->args.push_back(value(false));
                while (is_sym(",")) {
                    ++pos_;
                    e->args.push_back(value(false));
                }
            }
            expect_sym(")");
        } else {
            static constexpr std::string_view cmps[] = {"=", "!=", "<>", "<", "<=", ">", ">="};
            if (cur().type != Tok::T::Sym ||
                std::find(std::begin(cmps), std::end(cmps), cur().text) == std::end(cmps))
                fail("SYNTAX", "expected a comparison after '" + e->name + "', found " + describe(cur()),
                     cur().span, "= != <> < <= > >= or (");
            e->kind = Expr::Kind::Compare;
            e->op = cur().text;
            ++pos_;
            e->args.push_back(value(false));
        }
        e->span = Span{begin, last_end()};
        return e;
    }
};

// ---- Normal form ---------------------------------------------------------------------

std::string value_text(const Value& v) {
    switch (v.kind) {
        case Value::Kind::Number: return v.text;
        case Value::Kind::String: return util::json_quote(v.text);
        case Value::Kind::Name: return v.text;
        case Value::Kind::True: return "TRUE";
        case Value::Kind::False: return "FALSE";
        case Value::Kind::Null: return "NULL";
    }
    return {};
}

std::string node_text(const NodeRef& n) { return n.quoted ? util::json_quote(n.text) : n.text; }

void options_text(std::string& out, const std::vector<Option>& opts) {
    for (const auto& o : opts) out += " " + o.name + "=" + value_text(o.value);
}

std::string expr_text(const Expr& e, int parent) {
    // Precedence: OR 1, AND 2, NOT/leaf 3.
    switch (e.kind) {
        case Expr::Kind::Or:
        case Expr::Kind::And: {
            const int mine = e.kind == Expr::Kind::Or ? 1 : 2;
            std::string s;
            for (std::size_t i = 0; i < e.children.size(); ++i) {
                if (i) s += mine == 1 ? " OR " : " AND ";
                s += expr_text(*e.children[i], mine);
            }
            return mine < parent ? "(" + s + ")" : s;
        }
        case Expr::Kind::Not: return "NOT " + expr_text(*e.children[0], 3);
        case Expr::Kind::Compare: return e.name + " " + (e.op == "<>" ? std::string("!=") : e.op) + " " +
                                         value_text(e.args[0]);
        case Expr::Kind::Call: {
            std::string s = e.name + "(";
            for (std::size_t i = 0; i < e.args.size(); ++i) s += (i ? ", " : "") + value_text(e.args[i]);
            return s + ")";
        }
    }
    return {};
}

}  // namespace

// ---- Public -----------------------------------------------------------------------------

const char* op_name(Op op) noexcept {
    switch (op) {
        case Op::Search: return "SEARCH";
        case Op::Nearest: return "NEAREST";
        case Op::Explore: return "EXPLORE";
        case Op::Pathfind: return "PATHFIND";
        case Op::Predict: return "PREDICT";
        case Op::Homology: return "HOMOLOGY";
        case Op::Community: return "COMMUNITY";
        case Op::Mapper: return "MAPPER";
        case Op::Consistency: return "CONSISTENCY";
        case Op::Stats: return "STATS";
        case Op::Help: return "HELP";
        case Op::Select: return "SELECT";
        case Op::Packet: return "PACKET";
        case Op::Rerank: return "RERANK";
        case Op::Link: return "LINK";
    }
    return "STATS";
}

const char* kind_name(Kind k) noexcept {
    switch (k) {
        case Kind::Query: return "QUERY";
        case Kind::Explain: return "EXPLAIN";
        case Kind::Fork: return "FORK";
        case Kind::Use: return "USE";
        case Kind::Discard: return "DISCARD";
        case Kind::Apply: return "APPLY";
        case Kind::Exclude: return "EXCLUDE";
        case Kind::Compare: return "COMPARE";
        case Kind::Save: return "SAVE";
        case Kind::Restore: return "RESTORE";
        case Kind::Undo: return "UNDO";
        case Kind::Redo: return "REDO";
        case Kind::Substitute: return "SUBSTITUTE";
    }
    return "QUERY";
}

bool same_expr(const Expr& a, const Expr& b) {
    if (a.kind != b.kind || a.name != b.name || a.args != b.args) return false;
    const auto norm = [](const std::string& op) { return op == "<>" ? std::string("!=") : op; };
    if (norm(a.op) != norm(b.op) || a.children.size() != b.children.size()) return false;
    for (std::size_t i = 0; i < a.children.size(); ++i)
        if (!same_expr(*a.children[i], *b.children[i])) return false;
    return true;
}

void locate(Diagnostic& d, std::string_view text) {
    if (!d.span) return;
    const std::size_t at = std::min<std::size_t>(d.span->begin, text.size());
    uint32_t line = 1, col = 1;
    for (std::size_t i = 0; i < at; ++i) {
        const unsigned char c = static_cast<unsigned char>(text[i]);
        if (c == '\n') {
            ++line;
            col = 1;
        } else if ((c & 0xC0) != 0x80) {
            ++col;
        }
    }
    d.line = line;
    d.column = col;
}

ParseResult parse(std::string_view text, bool script_mode, const Limits& limits) {
    ParseResult out;
    if (!script_mode && text.size() > limits.max_statement_bytes) {
        Diagnostic d = diag("LIMIT", "lex",
                            "a statement of " + std::to_string(text.size()) + " bytes, above " +
                                std::to_string(limits.max_statement_bytes),
                            Span{0, uint32_t(std::min<std::size_t>(text.size(), UINT32_MAX))}, {},
                            "shorten the statement");
        locate(d, text);
        out.error = d;
        return out;
    }
    if (text.size() >= UINT32_MAX) {
        out.error = diag("LIMIT", "lex", "the submission is larger than 4 GiB", Span{0, 0});
        locate(*out.error, text);
        return out;
    }
    std::vector<Tok> toks;
    if (auto e = lex(text, limits.max_tokens, toks)) {
        locate(*e, text);
        out.error = e;
        return out;
    }
    Parser p(toks, limits, script_mode);
    try {
        out.script = p.run();
    } catch (Failure& f) {
        f.d.statement = p.index();
        locate(f.d, text);
        out.error = std::move(f.d);
    }
    return out;
}

std::string normalize(const Statement& s) {
    std::string out;
    const auto query = [&]() {
        const Operation& o = *s.operation;
        out += op_name(o.op);
        switch (o.op) {
            case Op::Search:
            case Op::Explore:
            case Op::Packet:
            case Op::Rerank: out += " " + util::json_quote(o.text); break;
            case Op::Nearest: out += " " + node_text(*o.from); break;
            case Op::Pathfind:
            case Op::Link: out += " " + node_text(*o.from) + " TO " + node_text(*o.to); break;
            case Op::Help: if (!o.topic.empty()) out += " " + o.topic; break;
            case Op::Select:
                out += " * FROM " + o.table;
                if (o.where) out += " WHERE " + expr_text(*o.where, 0);
                if (o.limit) out += " LIMIT " + std::to_string(*o.limit);
                break;
            default: break;
        }
        options_text(out, o.options);
        if (!s.alias.empty()) out += " AS " + s.alias;
    };
    switch (s.kind) {
        case Kind::Query: query(); break;
        case Kind::Explain:
            out = "EXPLAIN";
            options_text(out, s.options);
            out += " ";
            query();
            break;
        case Kind::Fork: out = "FORK " + s.name + " FROM " + s.other; break;
        case Kind::Use: out = "USE " + s.name; break;
        case Kind::Discard: out = "DISCARD " + s.name; break;
        case Kind::Apply: out = "APPLY " + s.name; options_text(out, s.options); break;
        case Kind::Exclude: {
            std::string k = s.target_kind;
            for (auto& c : k) c = char(c - 32);
            out = "EXCLUDE " + k + " " + util::json_quote(s.text);
            options_text(out, s.options);
            break;
        }
        case Kind::Compare: out = "COMPARE " + s.name + " WITH " + s.other; options_text(out, s.options); break;
        case Kind::Save: out = "SAVE " + s.name + " AS " + util::json_quote(s.text); break;
        case Kind::Restore: out = "RESTORE " + s.name + " FROM " + util::json_quote(s.text); break;
        case Kind::Undo: out = "UNDO"; break;
        case Kind::Redo: out = "REDO"; break;
        case Kind::Substitute: out = "SUBSTITUTE " + s.name; options_text(out, s.options); break;
    }
    return out;
}

std::vector<std::size_t> explain_chunk_starts(std::string_view text, uint64_t budget) {
    std::vector<std::size_t> out{0};
    if (budget == 0) return out;
    std::size_t at = 0;
    while (true) {
        std::size_t end = at + std::min<uint64_t>(budget, text.size() - at);
        if (end >= text.size()) break;
        // Back off continuation bytes; a lead byte wider than the budget
        // still makes progress by taking its whole sequence.
        std::size_t cut = end;
        while (cut > at && (static_cast<unsigned char>(text[cut]) & 0xC0) == 0x80) --cut;
        if (cut == at) {
            cut = at + 1;
            while (cut < text.size() && (static_cast<unsigned char>(text[cut]) & 0xC0) == 0x80) ++cut;
        }
        at = cut;
        if (at >= text.size()) break;
        out.push_back(at);
    }
    return out;
}

std::string normalize(const Script& s) {
    std::string out;
    for (const auto& st : s.statements) out += normalize(st) + (s.script_mode ? ";\n" : "");
    return out;
}

}  // namespace apeiron::query::cql2
