// src/query/Parser.cpp
// ============================================================================
// Apeiron — CQL Parser Implementation
// ============================================================================

#include "apeiron/query/Parser.hpp"
#include "apeiron/systems/LinkScores.hpp"
#include "apeiron/systems/Routes.hpp"
#include "apeiron/query/Lexer.hpp"

#include <algorithm>
#include <cmath>
#include <charconv>
#include <optional>
#include <sstream>

namespace apeiron::query {

// ---- comp_op_str ------------------------------------------------------------

const char* comp_op_str(CompOp op) noexcept {
    switch (op) {
        case CompOp::Eq:       return "=";
        case CompOp::Neq:      return "!=";
        case CompOp::Lt:        return "<";
        case CompOp::Gt:        return ">";
        case CompOp::Lte:       return "<=";
        case CompOp::Gte:       return ">=";
        case CompOp::Contains:  return "CONTAINS";
    }
    return "?";
}

// ---- Condition::clone -------------------------------------------------------

ConditionPtr Condition::clone() const {
    auto copy = std::make_unique<Condition>();
    std::visit([&](auto& n) {
        using T = std::decay_t<decltype(n)>;
        if constexpr (std::is_same_v<T, Comparison>) {
            copy->node = n;
        } else if constexpr (std::is_same_v<T, FunctionPred>) {
            copy->node = n;
        } else if constexpr (std::is_same_v<T, BoolOp>) {
            copy->node = BoolOp{.op = n.op,
                                .left = n.left->clone(),
                                .right = n.right->clone()};
        } else if constexpr (std::is_same_v<T, NotOp>) {
            copy->node = NotOp{.operand = n.operand->clone()};
        }
    }, node);
    return copy;
}

// ---- dump_ast ---------------------------------------------------------------

namespace {

std::string dump_value(const Value& v) {
    return std::visit([](auto& val) -> std::string {
        using T = std::decay_t<decltype(val)>;
        if constexpr (std::is_same_v<T, int64_t>) {
            return std::to_string(val);
        } else if constexpr (std::is_same_v<T, double>) {
            return std::to_string(val);
        } else {
            return "\"" + val + "\"";
        }
    }, v);
}

std::string dump_field(const Comparison& cmp) {
    if (!cmp.metadata_key.empty()) {
        const std::string head =
            cmp.metadata_var.empty() ? "metadata" : cmp.metadata_var + ".metadata";
        return head + "[\"" + cmp.metadata_key + "\"]";
    }
    return cmp.field;
}

std::string dump_condition(const Condition& cond) {
    return std::visit([](auto& n) -> std::string {
        using T = std::decay_t<decltype(n)>;
        if constexpr (std::is_same_v<T, Comparison>) {
            return dump_field(n) + " " + comp_op_str(n.op) + " " + dump_value(n.value);
        } else if constexpr (std::is_same_v<T, FunctionPred>) {
            std::string s = n.name + "(";
            for (std::size_t i = 0; i < n.args.size(); ++i) {
                if (i > 0) s += ", ";
                s += dump_value(n.args[i]);
            }
            return s + ")";
        } else if constexpr (std::is_same_v<T, BoolOp>) {
            std::string op_str = (n.op == BoolOpType::And) ? " AND " : " OR ";
            return "(" + dump_condition(*n.left) + op_str + dump_condition(*n.right) + ")";
        } else if constexpr (std::is_same_v<T, NotOp>) {
            return "NOT " + dump_condition(*n.operand);
        }
    }, cond.node);
}

std::string item_str(const SelectItem& it) {
    switch (it.kind) {
        case SelectItem::Kind::Star:  return "*";
        case SelectItem::Kind::Field: return it.field;
        case SelectItem::Kind::Count: return "COUNT(" + (it.field.empty() ? "*" : it.field) + ")";
        case SelectItem::Kind::Avg:   return "AVG(" + it.field + ")";
        case SelectItem::Kind::Sum:   return "SUM(" + it.field + ")";
        case SelectItem::Kind::Min:   return "MIN(" + it.field + ")";
        case SelectItem::Kind::Max:   return "MAX(" + it.field + ")";
    }
    return "?";
}

std::string source_str(SelectSource s) {
    switch (s) {
        case SelectSource::Graph:    return "GRAPH";
        case SelectSource::Nodes:    return "NODES";
        case SelectSource::Edges:    return "EDGES";
        case SelectSource::Clusters: return "CLUSTERS";
    }
    return "?";
}

/// ASCII case-insensitive edit distance (Levenshtein), for "did you mean".
std::size_t ascii_edit_distance(std::string_view a, std::string_view b) {
    const auto lower = [](char c) {
        return (c >= 'A' && c <= 'Z') ? static_cast<char>(c + ('a' - 'A')) : c;
    };
    std::vector<std::size_t> row(b.size() + 1);
    for (std::size_t j = 0; j <= b.size(); ++j) row[j] = j;
    for (std::size_t i = 1; i <= a.size(); ++i) {
        std::size_t diag = row[0];
        row[0] = i;
        for (std::size_t j = 1; j <= b.size(); ++j) {
            const std::size_t up = row[j];
            row[j] = std::min({row[j] + 1, row[j - 1] + 1,
                               diag + (lower(a[i - 1]) == lower(b[j - 1]) ? 0u : 1u)});
            diag = up;
        }
    }
    return row[b.size()];
}

/// ASCII case-insensitive equality (manual, no locale dependency).
bool ascii_iequals(std::string_view a, std::string_view b) {
    if (a.size() != b.size()) {
        return false;
    }
    for (std::size_t i = 0; i < a.size(); ++i) {
        const char ca = a[i];
        const char cb = b[i];
        const char la = (ca >= 'A' && ca <= 'Z') ? static_cast<char>(ca + ('a' - 'A')) : ca;
        const char lb = (cb >= 'A' && cb <= 'Z') ? static_cast<char>(cb + ('a' - 'A')) : cb;
        if (la != lb) {
            return false;
        }
    }
    return true;
}

/// ASCII lowercase (manual, no locale dependency).
std::string ascii_lower(std::string_view s) {
    std::string out(s);
    for (char& c : out) {
        if (c >= 'A' && c <= 'Z') c = static_cast<char>(c + ('a' - 'A'));
    }
    return out;
}

/// Dump of a SELECT statement (shared by the SELECT branch and EXPORT).
std::string dump_select(const SelectStmt& s) {
    std::string r = "SELECT ";
    for (std::size_t i = 0; i < s.items.size(); ++i) {
        if (i > 0) r += ", ";
        r += item_str(s.items[i]);
    }
    r += " FROM " + source_str(s.source);
    if (s.where) r += " WHERE " + dump_condition(*s.where);
    if (!s.group_by.empty()) r += " GROUP BY " + s.group_by;
    if (s.limit > 0) {
        r += " LIMIT " + std::to_string(s.limit);
        if (s.offset > 0) r += " OFFSET " + std::to_string(s.offset);
    }
    return r;
}

} // anon namespace

std::string dump_ast(const Statement& stmt) {
    return std::visit([](auto& s) -> std::string {
        using T = std::decay_t<decltype(s)>;
        if constexpr (std::is_same_v<T, SelectStmt>) {
            return dump_select(s);
        } else if constexpr (std::is_same_v<T, PredictStmt>) {
            std::string r = "PREDICT";
            for (auto& a : s.params) r += " " + a.name + "=" + dump_value(a.value);
            return r;
        } else if constexpr (std::is_same_v<T, PathfindStmt>) {
            std::string r = "PATHFIND " + std::to_string(s.source) + " TO " + std::to_string(s.target);
            for (auto& a : s.params) r += " " + a.name + "=" + dump_value(a.value);
            return r;
        } else if constexpr (std::is_same_v<T, NearestStmt>) {
            return "NEAREST " + std::to_string(s.node_id) + " k=" + std::to_string(s.k);
        } else if constexpr (std::is_same_v<T, MapperStmt>) {
            std::string r = "MAPPER";
            for (auto& a : s.params) r += " " + a.name + "=" + dump_value(a.value);
            return r;
        } else if constexpr (std::is_same_v<T, SearchStmt>) {
            std::string r = "SEARCH \"" + s.query_text + "\" k=" + std::to_string(s.k);
            if (s.has_community_filter)
                r += " FILTER IN community[" + std::to_string(s.community_label) + "]";
            return r;
        } else if constexpr (std::is_same_v<T, HomologyStmt>) {
            std::string r = "HOMOLOGY";
            for (auto& a : s.params) r += " " + a.name + "=" + dump_value(a.value);
            return r;
        } else if constexpr (std::is_same_v<T, ConsistencyStmt>) {
            std::string r = "CONSISTENCY";
            for (auto& a : s.params) r += " " + a.name + "=" + dump_value(a.value);
            return r;
        } else if constexpr (std::is_same_v<T, CommunityStmt>) {
            std::string r = "COMMUNITY";
            for (auto& a : s.params) r += " " + a.name + "=" + dump_value(a.value);
            return r;
        } else if constexpr (std::is_same_v<T, StatsStmt>) {
            return "STATS";
        } else if constexpr (std::is_same_v<T, HelpStmt>) {
            return "HELP";
        } else if constexpr (std::is_same_v<T, DescribeStmt>) {
            return "DESCRIBE";
        } else if constexpr (std::is_same_v<T, MatchStmt>) {
            std::string r = "MATCH (" + s.src_var + ")-[" + s.edge_var;
            if (s.has_type) r += ":" + s.edge_type;
            r += s.directed ? "]->(" : "]-(";
            r += s.dst_var + ")";
            if (s.where) r += " WHERE " + dump_condition(*s.where);
            if (s.limit > 0) r += " LIMIT " + std::to_string(s.limit);
            return r;
        } else if constexpr (std::is_same_v<T, ExportStmt>) {
            std::string r = "EXPORT " + dump_select(s.select) +
                             " INTO \"" + s.path + "\"";
            if (s.has_format) r += " FORMAT " + s.format;
            return r;
        } else if constexpr (std::is_same_v<T, SnapshotExportStmt>) {
            std::string r = "EXPORT SNAPSHOT";
            if (s.has_path) r += " INTO \"" + s.path + "\"";
            if (s.has_format) r += " format=" + s.format;
            r += " layout=";
            r += s.layout ? "true" : "false";
            r += " persistence=";
            r += s.persistence ? "true" : "false";
            r += " mapper=";
            r += s.mapper ? "true" : "false";
            if (!s.layout_from.empty()) r += " layout_from=\"" + s.layout_from + "\"";
            return r;
        } else if constexpr (std::is_same_v<T, SubgraphStmt>) {
            return "SUBGRAPH " + std::to_string(s.node_id) +
                   " depth=" + std::to_string(s.depth);
        } else if constexpr (std::is_same_v<T, ExplainLinkStmt>) {
            std::string r = "EXPLAIN LINK " + std::to_string(s.source) + " " +
                            std::to_string(s.target);
            for (auto& a : s.params) r += " " + a.name + "=" + dump_value(a.value);
            return r;
        } else if constexpr (std::is_same_v<T, LayoutStmt>) {
            std::string r = "LAYOUT algorithm=";
            r += s.barnes_hut ? "bh" : "fr";
            r += " iterations=" + std::to_string(s.iterations);
            if (s.has_theta) r += " theta=" + std::to_string(s.theta);
            return r;
        } else if constexpr (std::is_same_v<T, LoadStmt>) {
            std::string r = "LOAD \"" + s.path + "\"";
            if (s.has_label) r += " AS " + s.label;
            if (s.has_mapping) r += " MAPPING \"" + s.mapping_path + "\"";
            if (s.has_dim) r += " DIM " + std::to_string(s.dim);
            return r;
        } else if constexpr (std::is_same_v<T, LinkStmt>) {
            std::string r = "LINK " + std::to_string(s.a) + (s.inc_a ? "@" + std::to_string(*s.inc_a) : std::string{}) + " " +
                             std::to_string(s.b) + (s.inc_b ? "@" + std::to_string(*s.inc_b) : std::string{});
            if (s.has_weight) r += " WEIGHT " + std::to_string(s.weight);
            if (s.has_type) r += " TYPE " + s.edge_type;
            return r;
        } else if constexpr (std::is_same_v<T, UnlinkStmt>) {
            if (s.assertion) return "UNLINK ASSERTION " + std::to_string(*s.assertion);
            std::string r = "UNLINK " + std::to_string(s.a) + (s.inc_a ? "@" + std::to_string(*s.inc_a) : std::string{}) + " " + std::to_string(s.b) + (s.inc_b ? "@" + std::to_string(*s.inc_b) : std::string{});
            if (s.has_type) r += " TYPE " + s.edge_type;
            if (s.all) r += " ALL";
            return r;
        } else if constexpr (std::is_same_v<T, DeleteStmt>) {
            return "DELETE " + std::to_string(s.id) + (s.inc ? "@" + std::to_string(*s.inc) : std::string{});
        } else if constexpr (std::is_same_v<T, InsertStmt>) {
            std::string r = "INSERT NODE \"" + s.text + "\"";
            if (s.has_vector) {
                r += " VECTOR [";
                for (std::size_t i = 0; i < s.vector.size(); ++i) {
                    if (i > 0) r += ", ";
                    r += std::to_string(s.vector[i]);
                }
                r += "]";
            }
            if (s.has_metadata) r += " METADATA \"" + s.metadata + "\"";
            return r;
        } else if constexpr (std::is_same_v<T, UpdateStmt>) {
            const char* kind =
                s.kind == UpdateStmt::Kind::Metadata ? "METADATA"
                : s.kind == UpdateStmt::Kind::Tag      ? "TAG"
                                                         : "NOTE";
            return "UPDATE " + std::to_string(s.id) + (s.inc ? "@" + std::to_string(*s.inc) : std::string{}) + " SET " + kind +
                   " \"" + s.value + "\"";
        }
    }, stmt);
}

// ---- ParseError::format -----------------------------------------------------

std::string ParseError::format() const {
    return "parse error at offset " + std::to_string(offset) + ": " + message;
}

// ---- Parser -----------------------------------------------------------------

Parser::Parser(std::vector<Token> tokens, uint32_t max_depth)
    : tokens_(std::move(tokens)),
      max_depth_(max_depth == 0 || max_depth > kMaxConditionDepthCeiling
                     ? kMaxConditionDepthCeiling
                     : max_depth) {
    // Ensure we have at least an End token.
    if (tokens_.empty() || tokens_.back().type != TokenType::End) {
        tokens_.push_back(Token{.type = TokenType::End, .lexeme = ""});
    }
}

const Token& Parser::current() const {
    return tokens_[std::min(pos_, tokens_.size() - 1)];
}

const Token& Parser::peek(std::size_t offset) const {
    std::size_t idx = std::min(pos_ + offset, tokens_.size() - 1);
    return tokens_[idx];
}

Token Parser::advance() {
    Token tok = current();
    if (pos_ < tokens_.size() - 1) ++pos_;
    return tok;
}

std::expected<Token, ParseError> Parser::expect(TokenType type) {
    if (current().type == type) {
        return advance();
    }
    auto e = error(
        "expected " + std::string(token_type_name(type)) +
        ", got " + std::string(token_type_name(current().type)) +
        " '" + current().lexeme + "'");
    e.expected = token_type_name(type);
    return std::unexpected(std::move(e));
}

bool Parser::check(TokenType type) const {
    return current().type == type;
}

bool Parser::match(TokenType type) {
    if (check(type)) {
        advance();
        return true;
    }
    return false;
}

bool Parser::at_end() const {
    return current().type == TokenType::End;
}

std::expected<int64_t, ParseError> Parser::integer_in(const Token& tok, int64_t lo, int64_t hi,
                                                      const std::string& what, const std::string& below) const {
    int64_t v = 0;
    const char* const begin = tok.lexeme.data();
    const char* const end = begin + tok.lexeme.size();
    const auto [ptr, ec] = std::from_chars(begin, end, v);
    if (ec == std::errc::result_out_of_range) {
        return std::unexpected(ParseError{.message = what + " is out of range (got " + tok.lexeme + ")", .offset = tok.offset});
    }
    if (ec != std::errc{} || ptr != end) {
        return std::unexpected(ParseError{.message = "expected an integer for " + what + ", got '" + tok.lexeme + "'",
                                          .offset = tok.offset});
    }
    if (v < lo) return std::unexpected(ParseError{.message = below, .offset = tok.offset});
    if (v > hi) {
        return std::unexpected(ParseError{.message = what + " must be at most " + std::to_string(hi) + " (got " + tok.lexeme + ")",
                                          .offset = tok.offset});
    }
    return v;
}

std::expected<double, ParseError> Parser::finite_number(const Token& tok, const std::string& what) const {
    char* end = nullptr;
    const double v = std::strtod(tok.lexeme.c_str(), &end);
    if (end == tok.lexeme.c_str() || *end != '\0' || !std::isfinite(v)) {
        return std::unexpected(ParseError{.message = what + " is out of range (got " + tok.lexeme + ")", .offset = tok.offset});
    }
    return v;
}

ParseError Parser::error(const std::string& msg) const {
    return ParseError{.message = msg, .offset = current().offset,
                      .end = std::max(current().offset, current().end)};
}

// ---- Statement parsers ------------------------------------------------------

ParseResult Parser::parse_statement() {
    if (at_end()) {
        return std::unexpected(error("empty query"));
    }

    // Check for error tokens from lexing
    if (current().type == TokenType::Error) {
        return std::unexpected(error("lexer error: " + current().lexeme));
    }

    switch (current().type) {
        case TokenType::Select:   return parse_select();
        case TokenType::Predict:  return parse_predict();
        case TokenType::Pathfind: return parse_pathfind();
        case TokenType::Nearest:  return parse_nearest();
        case TokenType::Mapper:   return parse_mapper();
        case TokenType::Search:   return parse_search();
        case TokenType::Homology: return parse_homology();
        case TokenType::Consistency: return parse_consistency();
        case TokenType::Stats:    advance(); return Statement{StatsStmt{}};
        case TokenType::Help:     advance(); return Statement{HelpStmt{}};
        case TokenType::Describe:  advance(); return Statement{DescribeStmt{}};
        case TokenType::Match:    return parse_match();
        case TokenType::Export:   return parse_export();
        case TokenType::Subgraph: return parse_subgraph();
        case TokenType::Layout:   return parse_layout();
        case TokenType::Load:     return parse_load();
        case TokenType::Link:     return parse_link();
        case TokenType::Unlink:   return parse_unlink();
        case TokenType::Delete:   return parse_delete();
        case TokenType::Insert:   return parse_insert();
        case TokenType::Update:   return parse_update();
        default:
            // "community" has no dedicated keyword token (it is also a WHERE
            // field name), so the command is recognized case-insensitively
            // here at statement position.
            if (current().type == TokenType::Identifier &&
                ascii_iequals(current().lexeme, "community")) {
                return parse_community();
            }
            if (current().type == TokenType::Identifier &&
                ascii_iequals(current().lexeme, "explain")) {
                return parse_explain();
            }
            return std::unexpected(error(
                "unexpected token '" + current().lexeme +
                "'; expected SELECT, PREDICT, PATHFIND, NEAREST, MAPPER, "
                "SEARCH, HOMOLOGY, CONSISTENCY, COMMUNITY, STATS, DESCRIBE, "
                "MATCH, EXPORT, SUBGRAPH, LAYOUT, LOAD, LINK, UNLINK, DELETE, "
                "INSERT, UPDATE, EXPLAIN LINK, or HELP"));
    }
}

ParseResult Parser::parse_select() {
    advance();  // Consume SELECT

    SelectStmt stmt;

    // --- Select list -------------------------------------------------------
    // Legacy form: a lone "*" / NODES / EDGES / CLUSTERS target word.
    // List form: comma-separated items — aggregates and/or plain fields.
    if (check(TokenType::Star)) {
        advance();
        stmt.items.push_back(SelectItem{.kind = SelectItem::Kind::Star, .field = {}});
        stmt.target = SelectTarget::All;
        if (check(TokenType::Comma)) {
            return std::unexpected(error(
                "'*' cannot be combined with other select items"));
        }
    } else if (check(TokenType::Nodes) || check(TokenType::Edges) ||
               check(TokenType::Clusters)) {
        switch (current().type) {
            case TokenType::Nodes:    stmt.target = SelectTarget::Nodes;    break;
            case TokenType::Edges:    stmt.target = SelectTarget::Edges;    break;
            case TokenType::Clusters: stmt.target = SelectTarget::Clusters; break;
            default: break;
        }
        advance();
        stmt.items.push_back(SelectItem{.kind = SelectItem::Kind::Star, .field = {}});
        if (check(TokenType::Comma)) {
            return std::unexpected(error(
                "a SELECT target word cannot be combined with other select items"));
        }
    } else {
        while (true) {
            SelectItem item;
            switch (current().type) {
                case TokenType::Count: item.kind = SelectItem::Kind::Count; break;
                case TokenType::Avg:   item.kind = SelectItem::Kind::Avg;   break;
                case TokenType::Sum:   item.kind = SelectItem::Kind::Sum;   break;
                case TokenType::Min:   item.kind = SelectItem::Kind::Min;   break;
                case TokenType::Max:   item.kind = SelectItem::Kind::Max;   break;
                case TokenType::Identifier:
                    item.kind = SelectItem::Kind::Field;
                    item.field = current().lexeme;
                    break;
                default:
                    if (current().is_keyword()) {
                        // Reserved words that double as field names
                        // (e.g. "type", "weight") stay usable here.
                        item.kind = SelectItem::Kind::Field;
                        item.field = current().lexeme;
                        break;
                    }
                    return std::unexpected(error(
                        "expected '*', a target word, an aggregate, or a field "
                        "name in the select list, got '" + current().lexeme + "'"));
            }
            advance();

            if (item.is_aggregate()) {
                auto lp = expect(TokenType::Lparen);
                if (!lp) return std::unexpected(lp.error());
                if (match(TokenType::Star)) {
                    if (item.kind != SelectItem::Kind::Count) {
                        return std::unexpected(error(
                            "'*' is only a valid argument to COUNT"));
                    }
                } else {
                    auto f = expect_var_name();
                    if (!f) return std::unexpected(f.error());
                    item.field = f->lexeme;
                }
                auto rp = expect(TokenType::Rparen);
                if (!rp) return std::unexpected(rp.error());
            }
            stmt.items.push_back(std::move(item));
            if (!match(TokenType::Comma)) break;
        }
    }

    // --- FROM ---------------------------------------------------------------
    auto from = expect(TokenType::From);
    if (!from) return std::unexpected(from.error());

    auto source = parse_source();
    if (!source) return std::unexpected(source.error());
    stmt.source = *source;

    // --- WHERE -------------------------------------------------------------
    if (match(TokenType::Where)) {
        auto cond = parse_condition();
        if (!cond) return std::unexpected(cond.error());
        stmt.where = std::move(*cond);
    }

    // --- GROUP BY -----------------------------------------------------------
    if (match(TokenType::Group)) {
        auto by = expect(TokenType::By);
        if (!by) return std::unexpected(by.error());
        auto f = expect_var_name();
        if (!f) return std::unexpected(f.error());
        if (stmt.items.size() == 1 &&
            stmt.items[0].kind == SelectItem::Kind::Star) {
            return std::unexpected(error(
                "GROUP BY requires an explicit select list "
                "('*' is not combinable)"));
        }
        stmt.group_by = f->lexeme;
    }

    // --- LIMIT / OFFSET ------------------------------------------------------
    if (match(TokenType::Limit)) {
        auto n = expect(TokenType::Integer);
        if (!n) return std::unexpected(n.error());
        const auto limit = integer_in(*n, 0, UINT32_MAX, "LIMIT", "LIMIT must be non-negative");
        if (!limit) return std::unexpected(limit.error());
        stmt.limit = static_cast<uint32_t>(*limit);
        if (match(TokenType::Offset)) {
            auto m = expect(TokenType::Integer);
            if (!m) return std::unexpected(m.error());
            const auto off = integer_in(*m, 0, UINT32_MAX, "OFFSET", "OFFSET must be non-negative");
            if (!off) return std::unexpected(off.error());
            stmt.offset = static_cast<uint32_t>(*off);
        }
    } else if (check(TokenType::Offset)) {
        return std::unexpected(error("OFFSET requires a LIMIT clause"));
    }

    // --- Aggregate-mode validation ------------------------------------------
    const bool has_plain_field = std::any_of(
        stmt.items.begin(), stmt.items.end(), [](const SelectItem& it) {
            return it.kind == SelectItem::Kind::Field;
        });
    if (stmt.has_aggregates() || !stmt.group_by.empty() || has_plain_field) {
        for (const auto& it : stmt.items) {
            if (it.kind == SelectItem::Kind::Star) {
                return std::unexpected(error(
                    "'*' cannot be combined with aggregates or GROUP BY"));
            }
            if (it.kind == SelectItem::Kind::Field) {
                if (stmt.group_by.empty()) {
                    return std::unexpected(error(
                        "field '" + it.field +
                        "' in the select list requires a GROUP BY clause"));
                }
                if (it.field != stmt.group_by) {
                    return std::unexpected(error(
                        "field '" + it.field +
                        "' must match the GROUP BY key '" + stmt.group_by + "'"));
                }
            }
        }
    }

    return Statement{std::move(stmt)};
}

ParseResult Parser::parse_predict() {
    advance();  // Consume PREDICT

    PredictStmt stmt;
    auto args = parse_named_args();
    if (!args) return std::unexpected(args.error());
    if (auto e = check_args("PREDICT", *args,
                            {{"threshold", ArgKind::Number},
                             {"max", ArgKind::Integer},
                             {"max_work", ArgKind::Integer},
                             {"support", ArgKind::Text},
                             {"apply", ArgKind::Text},
                             {"method", ArgKind::Text},
                             {"universe", ArgKind::Text},
                             {"seed_node", ArgKind::Integer},
                             {"seeds", ArgKind::Text},
                             {"pairs", ArgKind::Text},
                             {"witnesses", ArgKind::Integer},
                             {"max_paths", ArgKind::Integer}})) {
        return std::unexpected(*e);
    }
    // Spec LNK-01 and CQL-03: the method, the universe and its inputs are
    // checked before anything runs, and options that the universe would
    // ignore are refused rather than dropped.
    std::string universe = "global";
    bool has_seeds = false, has_pairs = false;
    for (const auto& a : *args) {
        const auto* text = std::get_if<std::string>(&a.value);
        const auto* num = std::get_if<int64_t>(&a.value);
        if (a.name == "method" && text && !systems::parse_link_method(*text)) {
            return std::unexpected(error(
                "PREDICT: unknown method '" + *text +
                "' (common_neighbors, resource_allocation, legacy_cn_v1, ch2_l2_v1, "
                "ch3_l2_v1, ch3_l3_v1)"));
        }
        if (a.name == "universe" && text) {
            if (*text != "global" && *text != "local" && *text != "rerank") {
                return std::unexpected(
                    error("PREDICT: universe must be global, local or rerank"));
            }
            universe = *text;
        }
        if (a.name == "seeds" && text) {
            if (!systems::parse_link_nodes(*text)) {
                return std::unexpected(
                    error("PREDICT: seeds must list node ids, as in seeds=\"3,9\""));
            }
            has_seeds = true;
        }
        if (a.name == "seed_node") has_seeds = true;
        if (a.name == "pairs" && text) {
            if (!systems::parse_link_pairs(*text)) {
                return std::unexpected(error(
                    "PREDICT: pairs must list distinct node pairs, as in pairs=\"0-3,2-7\""));
            }
            has_pairs = true;
        }
        if ((a.name == "seed_node" || a.name == "witnesses" || a.name == "max_paths") && num &&
            *num < 0) {
            return std::unexpected(error("PREDICT: " + a.name + " must be >= 0"));
        }
    }
    if (universe == "local" && !has_seeds) {
        return std::unexpected(error("PREDICT: universe=local needs seed_node= or seeds="));
    }
    if (universe == "rerank" && !has_pairs) {
        return std::unexpected(error("PREDICT: universe=rerank needs pairs="));
    }
    if (universe != "local" && has_seeds) {
        return std::unexpected(error("PREDICT: seeds apply only to universe=local"));
    }
    if (universe != "rerank" && has_pairs) {
        return std::unexpected(error("PREDICT: pairs apply only to universe=rerank"));
    }
    stmt.params = std::move(*args);

    return Statement{std::move(stmt)};
}

ParseResult Parser::parse_pathfind() {
    advance();  // Consume PATHFIND

    PathfindStmt stmt;

    // Source node
    auto src = expect(TokenType::Integer);
    if (!src) return std::unexpected(src.error());
    const auto source = integer_in(*src, 0, UINT32_MAX, "a node id", "node/entity ids must be non-negative");
    if (!source) return std::unexpected(source.error());
    stmt.source = static_cast<uint32_t>(*source);

    // TO
    auto to = expect(TokenType::To);
    if (!to) return std::unexpected(to.error());

    // Target node
    auto dst = expect(TokenType::Integer);
    if (!dst) return std::unexpected(dst.error());
    const auto target = integer_in(*dst, 0, UINT32_MAX, "a node id", "node/entity ids must be non-negative");
    if (!target) return std::unexpected(target.error());
    stmt.target = static_cast<uint32_t>(*target);

    // Optional named args. decay= belonged to the retired fixed-pressure
    // model (spec PTH-02): name its replacement rather than "unknown".
    auto args = parse_named_args();
    if (!args) return std::unexpected(args.error());
    for (const auto& a : *args) {
        if (ascii_iequals(a.name, "decay")) {
            return std::unexpected(error(
                "PATHFIND: decay= was retired with the fixed-pressure model; "
                "use eta= (0 < eta <= 1)"));
        }
    }
    if (auto e = check_args("PATHFIND", *args,
                            {{"iterations", ArgKind::Integer},
                             {"eta", ArgKind::Number},
                             {"mode", ArgKind::Text},
                             {"cost", ArgKind::Text},
                             {"hop_penalty", ArgKind::Number},
                             {"inferred_penalty", ArgKind::Number},
                             {"exclude_types", ArgKind::Text},
                             {"k", ArgKind::Integer},
                             {"max_work", ArgKind::Integer}})) {
        return std::unexpected(*e);
    }
    // Spec PTH-01 and CQL-03: the mode decides which options mean
    // anything, and an option the mode would ignore is refused.
    std::string mode = "flow";
    for (const auto& a : *args) {
        if (a.name != "mode") continue;
        const auto* v = std::get_if<std::string>(&a.value);
        if (!v || (*v != "flow" && *v != "shortest" && *v != "hops" && *v != "widest" &&
                   *v != "alternatives")) {
            return std::unexpected(
                error("PATHFIND: mode must be flow, shortest, hops, widest or alternatives"));
        }
        mode = *v;
    }
    const bool flow = mode == "flow";
    const bool costed = mode == "shortest" || mode == "alternatives";
    for (const auto& a : *args) {
        const auto* text = std::get_if<std::string>(&a.value);
        const auto* num = std::get_if<double>(&a.value);
        const auto* integer = std::get_if<int64_t>(&a.value);
        const double number = num ? *num : integer ? static_cast<double>(*integer) : 0.0;
        if ((a.name == "iterations" || a.name == "eta") && !flow) {
            return std::unexpected(error("PATHFIND: " + a.name + " applies only to mode=flow"));
        }
        if ((a.name == "exclude_types" || a.name == "max_work") && flow) {
            return std::unexpected(
                error("PATHFIND: " + a.name + " applies to the search modes, not mode=flow"));
        }
        if ((a.name == "cost" || a.name == "hop_penalty" || a.name == "inferred_penalty") &&
            !costed) {
            return std::unexpected(error("PATHFIND: " + a.name +
                                         " applies only to mode=shortest or mode=alternatives"));
        }
        if (a.name == "k" && mode != "alternatives") {
            return std::unexpected(error("PATHFIND: k applies only to mode=alternatives"));
        }
        if (a.name == "cost" && (!text || (*text != "length" && *text != "neglog"))) {
            return std::unexpected(error("PATHFIND: cost must be length or neglog"));
        }
        if ((a.name == "hop_penalty" || a.name == "inferred_penalty") &&
            (!std::isfinite(number) || number < 0.0)) {
            return std::unexpected(error("PATHFIND: " + a.name + " must be finite and >= 0"));
        }
        if (a.name == "k" && integer && (*integer < 1 || *integer > 100)) {
            return std::unexpected(error("PATHFIND: k must be between 1 and 100"));
        }
        if (a.name == "max_work" && integer && *integer < 0) {
            return std::unexpected(error("PATHFIND: max_work must be >= 0"));
        }
        if (a.name == "exclude_types" && (!text || !systems::parse_edge_types(*text))) {
            return std::unexpected(error(
                "PATHFIND: exclude_types lists relation types, as in "
                "exclude_types=\"Hallucinated,Physarum\""));
        }
    }
    stmt.params = std::move(*args);

    return Statement{std::move(stmt)};
}

ParseResult Parser::parse_explain() {
    advance();  // Consume EXPLAIN (an identifier, not a reserved word)
    if (at_end() || current().type != TokenType::Link) {
        return std::unexpected(error(
            "EXPLAIN: expected LINK (EXPLAIN LINK u v); other statements cannot be "
            "explained in dialect 1"));
    }
    advance();  // Consume LINK
    ExplainLinkStmt stmt;
    auto u = expect(TokenType::Integer);
    if (!u) return std::unexpected(u.error());
    auto v = expect(TokenType::Integer);
    if (!v) return std::unexpected(v.error());
    const auto uu = systems::parse_link_nodes(u->lexeme);
    const auto vv = systems::parse_link_nodes(v->lexeme);
    if (!uu || !vv) return std::unexpected(error("EXPLAIN LINK: node ids must fit 32 bits"));
    stmt.source = (*uu)[0];
    stmt.target = (*vv)[0];
    if (stmt.source == stmt.target) {
        return std::unexpected(error("EXPLAIN LINK: the two nodes must differ"));
    }
    auto args = parse_named_args();
    if (!args) return std::unexpected(args.error());
    if (auto e = check_args("EXPLAIN LINK", *args,
                            {{"method", ArgKind::Text},
                             {"exclude_nodes", ArgKind::Text},
                             {"exclude_edges", ArgKind::Text},
                             {"support", ArgKind::Text}})) {
        return std::unexpected(*e);
    }
    for (const auto& a : *args) {
        const auto* text = std::get_if<std::string>(&a.value);
        if (!text) continue;
        if (a.name == "method" && !systems::parse_link_method(*text)) {
            return std::unexpected(error("EXPLAIN LINK: unknown method '" + *text + "'"));
        }
        if (a.name == "exclude_nodes" && !systems::parse_link_nodes(*text)) {
            return std::unexpected(
                error("EXPLAIN LINK: exclude_nodes must list node ids, as in \"3,9\""));
        }
        if (a.name == "exclude_edges" && !systems::parse_link_pairs(*text)) {
            return std::unexpected(
                error("EXPLAIN LINK: exclude_edges must list pairs, as in \"1-2,4-5\""));
        }
        if (a.name == "support" && *text != "evidence" && *text != "all") {
            return std::unexpected(error("EXPLAIN LINK: support must be evidence or all"));
        }
    }
    stmt.params = std::move(*args);
    return Statement{std::move(stmt)};
}

ParseResult Parser::parse_nearest() {
    advance();  // Consume NEAREST

    NearestStmt stmt;

    // Node ID
    auto node = expect(TokenType::Integer);
    if (!node) return std::unexpected(node.error());
    const auto node_id = integer_in(*node, 0, UINT32_MAX, "a node id", "node/entity ids must be non-negative");
    if (!node_id) return std::unexpected(node_id.error());
    stmt.node_id = static_cast<uint32_t>(*node_id);

    // Optional k= parameter
    auto args = parse_named_args();
    if (!args) return std::unexpected(args.error());
    if (auto e = check_args("NEAREST", *args, {{"k", ArgKind::Integer}})) {
        return std::unexpected(*e);
    }
    for (auto& arg : *args) {
        const int64_t v = std::get<int64_t>(arg.value);
        if (v < 0) return std::unexpected(error("k must be non-negative"));
        stmt.k = static_cast<uint32_t>(std::min<int64_t>(v, UINT32_MAX));
    }

    return Statement{std::move(stmt)};
}

ParseResult Parser::parse_mapper() {
    advance();  // Consume MAPPER

    MapperStmt stmt;
    auto args = parse_named_args();
    if (!args) return std::unexpected(args.error());
    if (auto e = check_args("MAPPER", *args,
                            {{"intervals", ArgKind::Integer},
                             {"overlap", ArgKind::Number},
                             {"eps", ArgKind::Number},
                             {"min_pts", ArgKind::Integer},
                             {"lens", ArgKind::Text}})) {
        return std::unexpected(*e);
    }
    for (auto& arg : *args) {
        if (arg.name == "lens") {
            if (auto* s = std::get_if<std::string>(&arg.value))
                stmt.lens = *s;
        }
    }
    stmt.params = std::move(*args);

    return Statement{std::move(stmt)};
}

ParseResult Parser::parse_search() {
    advance();  // Consume SEARCH

    SearchStmt stmt;

    // Query text (required string literal) — a quoted string.
    auto text = expect(TokenType::String);
    if (!text) return std::unexpected(text.error());
    stmt.query_text = std::move(text->lexeme);

    // Optional arguments: k=N named args, plus FILTER IN community[M].
    // "FILTER" and "IN" are keyword tokens, so parse_named_args naturally
    // stops before the filter clause.
    while (!at_end()) {
        if ((check(TokenType::Identifier) || current().is_keyword()) &&
            peek(1).type == TokenType::Eq) {
            auto args = parse_named_args();
            if (!args) return std::unexpected(args.error());
            if (auto e = check_args("SEARCH", *args, {{"k", ArgKind::Integer}})) {
                return std::unexpected(*e);
            }
            for (auto& arg : *args) {
                if (arg.name == "k") {
                    if (auto* v = std::get_if<int64_t>(&arg.value)) {
                        if (*v < 0) {
                            return std::unexpected(error("k must be non-negative"));
                        }
                        stmt.k = static_cast<uint32_t>(*v);
                    }
                }
            }
        } else if (match(TokenType::Filter)) {
            auto in = expect(TokenType::In);
            if (!in) return std::unexpected(in.error());
            // "community" has no dedicated keyword token (it is also a WHERE
            // field name), so it arrives as an identifier here.
            auto comm = expect(TokenType::Identifier);
            if (!comm) return std::unexpected(comm.error());
            if (!ascii_iequals(comm->lexeme, "community")) {
                return std::unexpected(error(
                    "expected 'community' after FILTER IN, got '" +
                    comm->lexeme + "'"));
            }
            auto lb = expect(TokenType::Lbracket);
            if (!lb) return std::unexpected(lb.error());
            auto label = expect(TokenType::Integer);
            if (!label) return std::unexpected(label.error());
            auto rb = expect(TokenType::Rbracket);
            if (!rb) return std::unexpected(rb.error());
            stmt.has_community_filter = true;
            const auto community = integer_in(*label, 0, UINT32_MAX, "a community label",
                                              "a community label must be non-negative");
            if (!community) return std::unexpected(community.error());
            stmt.community_label = static_cast<uint32_t>(*community);
        } else {
            break;
        }
    }

    return Statement{std::move(stmt)};
}

ParseResult Parser::parse_homology() {
    advance();  // Consume HOMOLOGY

    HomologyStmt stmt;

    // Optional named parameters: max_dim=N (alias dim), threshold=F, sample=N
    auto args = parse_named_args();
    if (!args) return std::unexpected(args.error());
    if (auto e = check_args("HOMOLOGY", *args,
                            {{"max_dim", ArgKind::Integer, "dim"},
                             {"threshold", ArgKind::Number},
                             {"sample", ArgKind::Integer}})) {
        return std::unexpected(*e);
    }
    stmt.params = std::move(*args);

    return Statement{std::move(stmt)};
}

ParseResult Parser::parse_consistency() {
    advance();  // Consume CONSISTENCY

    ConsistencyStmt stmt;

    // Optional named parameters: threshold=F, scope=global, sample=N,
    // mode=embedding|metadata, fields=a,b (metadata mode only)
    auto args = parse_named_args();
    if (!args) return std::unexpected(args.error());
    if (auto e = check_args("CONSISTENCY", *args,
                            {{"threshold", ArgKind::Number},
                             {"scope", ArgKind::Text},
                             {"sample", ArgKind::Integer},
                             {"mode", ArgKind::Text},
                             {"fields", ArgKind::Text}})) {
        return std::unexpected(*e);
    }
    stmt.params = std::move(*args);

    return Statement{std::move(stmt)};
}

ParseResult Parser::parse_community() {
    advance();  // Consume COMMUNITY

    CommunityStmt stmt;

    // Optional named parameters: iterations=N, seed=N, signed=reject|drop|absolute
    auto args = parse_named_args();
    if (!args) return std::unexpected(args.error());
    if (auto e = check_args("COMMUNITY", *args,
                            {{"iterations", ArgKind::Integer},
                             {"seed", ArgKind::Integer},
                             {"signed", ArgKind::Text}})) {
        return std::unexpected(*e);
    }
    stmt.params = std::move(*args);

    return Statement{std::move(stmt)};
}

// ---- Match / export / load / DML parsers -------------------------------------

ParseResult Parser::parse_match() {
    advance();  // Consume MATCH

    MatchStmt stmt;

    // (n)
    auto lp = expect(TokenType::Lparen);
    if (!lp) return std::unexpected(lp.error());
    auto src = expect_var_name();
    if (!src) return std::unexpected(src.error());
    stmt.src_var = src->lexeme;
    auto rp = expect(TokenType::Rparen);
    if (!rp) return std::unexpected(rp.error());

    // Leading connector: -> or -
    if (!match(TokenType::Arrow) && !match(TokenType::Dash)) {
        return std::unexpected(error(
            "expected '->' or '-' before the edge brackets, got '" +
            current().lexeme + "'"));
    }

    // -[r] or -[r:TYPE]
    auto lb = expect(TokenType::Lbracket);
    if (!lb) return std::unexpected(lb.error());
    auto ev = expect_var_name();
    if (!ev) return std::unexpected(ev.error());
    stmt.edge_var = ev->lexeme;
    if (match(TokenType::Colon)) {
        auto t = expect_var_name();
        if (!t) return std::unexpected(t.error());
        stmt.has_type = true;
        stmt.edge_type = t->lexeme;
    }
    auto rb = expect(TokenType::Rbracket);
    if (!rb) return std::unexpected(rb.error());

    // Trailing connector decides the direction.
    if (match(TokenType::Arrow)) {
        stmt.directed = true;
    } else if (match(TokenType::Dash)) {
        stmt.directed = false;
    } else {
        return std::unexpected(error(
            "expected '->' or '-' after the edge brackets, got '" +
            current().lexeme + "'"));
    }

    // (m)
    auto lp2 = expect(TokenType::Lparen);
    if (!lp2) return std::unexpected(lp2.error());
    auto dst = expect_var_name();
    if (!dst) return std::unexpected(dst.error());
    stmt.dst_var = dst->lexeme;
    auto rp2 = expect(TokenType::Rparen);
    if (!rp2) return std::unexpected(rp2.error());

    // Optional WHERE over the bound variables, then LIMIT.
    if (match(TokenType::Where)) {
        auto cond = parse_condition();
        if (!cond) return std::unexpected(cond.error());
        stmt.where = std::move(*cond);
    }
    if (match(TokenType::Limit)) {
        auto n = expect(TokenType::Integer);
        if (!n) return std::unexpected(n.error());
        const auto limit = integer_in(*n, 0, UINT32_MAX, "LIMIT", "LIMIT must be non-negative");
        if (!limit) return std::unexpected(limit.error());
        stmt.limit = static_cast<uint32_t>(*limit);
    }

    return Statement{std::move(stmt)};
}

ParseResult Parser::parse_export() {
    advance();  // Consume EXPORT

    // EXPORT SNAPSHOT is a distinct statement (Apeiron-Viz spec §5.1),
    // not an embedded SELECT: dispatch before trying the select list.
    if (check(TokenType::Snapshot)) return parse_snapshot_export();

    ExportStmt stmt;

    // The embedded SELECT: parse_select() consumes SELECT itself and stops
    // at the first clause it does not recognize, so INTO lands right here.
    auto sel = parse_select();
    if (!sel) return std::unexpected(sel.error());
    stmt.select = std::move(std::get<SelectStmt>(std::move(*sel)));

    auto into = expect(TokenType::Into);
    if (!into) return std::unexpected(into.error());

    auto path = expect(TokenType::String);
    if (!path) return std::unexpected(path.error());
    stmt.path = path->lexeme;

    if (match(TokenType::Format)) {
        auto fmt = expect_var_name();
        if (!fmt) return std::unexpected(fmt.error());
        if (!ascii_iequals(fmt->lexeme, "csv") &&
            !ascii_iequals(fmt->lexeme, "json")) {
            return std::unexpected(error(
                "FORMAT must be csv or json, got '" + fmt->lexeme + "'"));
        }
        stmt.has_format = true;
        stmt.format = ascii_lower(fmt->lexeme);
    }

    return Statement{std::move(stmt)};
}

ParseResult Parser::parse_snapshot_export() {
    advance();  // Consume SNAPSHOT

    SnapshotExportStmt stmt;

    // INTO "path" is optional and may appear before or after the named
    // arguments (both orders appear in the docs); without it the
    // executor picks the format-derived default path (spec §2.2.4).
    const auto take_into_path = [&]() -> std::optional<ParseError> {
        if (!match(TokenType::Into)) return std::nullopt;
        auto path = expect(TokenType::String);
        if (!path) return path.error();
        if (path->lexeme.empty()) {
            return ParseError{
                .message = "EXPORT SNAPSHOT path must not be empty",
                .offset = path->offset};
        }
        if (stmt.has_path) {
            return ParseError{
                .message = "duplicate EXPORT SNAPSHOT INTO path",
                .offset = path->offset};
        }
        stmt.has_path = true;
        stmt.path = path->lexeme;
        return std::nullopt;
    };
    if (auto e = take_into_path()) return std::unexpected(*e);

    bool seen_format = false, seen_layout = false,
         seen_persistence = false, seen_mapper = false, seen_from = false;
    auto args = parse_named_args();
    if (!args) return std::unexpected(args.error());
    for (auto& arg : *args) {
        if (ascii_iequals(arg.name, "format")) {
            if (seen_format) {
                return std::unexpected(error("duplicate EXPORT SNAPSHOT argument 'format'"));
            }
            seen_format = true;
            auto* s = std::get_if<std::string>(&arg.value);
            if (!s || (!ascii_iequals(*s, "msgpack") &&
                       !ascii_iequals(*s, "json"))) {
                return std::unexpected(error(
                    "format must be msgpack or json, got '" +
                    dump_value(arg.value) + "'"));
            }
            stmt.has_format = true;
            stmt.format = ascii_lower(*s);
        } else if (ascii_iequals(arg.name, "layout")) {
            if (seen_layout) {
                return std::unexpected(error("duplicate EXPORT SNAPSHOT argument 'layout'"));
            }
            seen_layout = true;
            auto flag = value_as_bool(arg.value);
            if (!flag) return std::unexpected(flag.error());
            stmt.layout = *flag;
        } else if (ascii_iequals(arg.name, "persistence")) {
            if (seen_persistence) {
                return std::unexpected(error("duplicate EXPORT SNAPSHOT argument 'persistence'"));
            }
            seen_persistence = true;
            auto flag = value_as_bool(arg.value);
            if (!flag) return std::unexpected(flag.error());
            stmt.persistence = *flag;
        } else if (ascii_iequals(arg.name, "mapper")) {
            if (seen_mapper) {
                return std::unexpected(error("duplicate EXPORT SNAPSHOT argument 'mapper'"));
            }
            seen_mapper = true;
            auto flag = value_as_bool(arg.value);
            if (!flag) return std::unexpected(flag.error());
            stmt.mapper = *flag;
        } else if (ascii_iequals(arg.name, "layout_from")) {
            if (seen_from) {
                return std::unexpected(error("duplicate EXPORT SNAPSHOT argument 'layout_from'"));
            }
            seen_from = true;
            auto* s = std::get_if<std::string>(&arg.value);
            if (!s || s->empty()) {
                return std::unexpected(error("layout_from must name a snapshot file, got '" +
                                             dump_value(arg.value) + "'"));
            }
            stmt.layout_from = *s;
        } else {
            return std::unexpected(error(
                "unknown EXPORT SNAPSHOT argument '" + arg.name +
                "' (expected format, layout, layout_from, persistence or mapper)"));
        }
    }
    if (!stmt.layout_from.empty() && !stmt.layout) {
        return std::unexpected(error("layout_from needs layout=true: there are no coordinates to keep"));
    }

    // The flags-first ordering (CQL_USAGE example) puts INTO last.
    if (auto e = take_into_path()) return std::unexpected(*e);

    return Statement{std::move(stmt)};
}

ParseResult Parser::parse_subgraph() {
    advance();  // Consume SUBGRAPH

    SubgraphStmt stmt;
    auto id = parse_node_id();
    if (!id) return std::unexpected(id.error());
    stmt.node_id = *id;

    bool seen_depth = false;
    auto args = parse_named_args();
    if (!args) return std::unexpected(args.error());
    for (auto& arg : *args) {
        if (ascii_iequals(arg.name, "depth")) {
            if (seen_depth) {
                return std::unexpected(error("duplicate SUBGRAPH argument 'depth'"));
            }
            seen_depth = true;
            auto* v = std::get_if<int64_t>(&arg.value);
            if (!v || *v < 1) {
                return std::unexpected(error(
                    "depth must be an integer of at least 1, got '" +
                    dump_value(arg.value) + "'"));
            }
            stmt.depth = static_cast<uint32_t>(*v);
        } else {
            return std::unexpected(error(
                "unknown SUBGRAPH argument '" + arg.name +
                "' (expected depth)"));
        }
    }

    return Statement{std::move(stmt)};
}

ParseResult Parser::parse_layout() {
    advance();  // Consume LAYOUT

    LayoutStmt stmt;
    bool seen_algorithm = false, seen_iterations = false, seen_theta = false;
    auto args = parse_named_args();
    if (!args) return std::unexpected(args.error());
    for (auto& arg : *args) {
        if (ascii_iequals(arg.name, "algorithm")) {
            if (seen_algorithm) {
                return std::unexpected(error("duplicate LAYOUT argument 'algorithm'"));
            }
            seen_algorithm = true;
            auto* s = std::get_if<std::string>(&arg.value);
            if (!s) {
                return std::unexpected(error(
                    "algorithm must be fr or bh, got '" +
                    dump_value(arg.value) + "'"));
            }
            if (ascii_iequals(*s, "fr")) {
                stmt.barnes_hut = false;
            } else if (ascii_iequals(*s, "bh")) {
                stmt.barnes_hut = true;
            } else {
                return std::unexpected(error(
                    "algorithm must be fr or bh, got '" + *s + "'"));
            }
        } else if (ascii_iequals(arg.name, "iterations")) {
            if (seen_iterations) {
                return std::unexpected(error("duplicate LAYOUT argument 'iterations'"));
            }
            seen_iterations = true;
            auto* v = std::get_if<int64_t>(&arg.value);
            if (!v || *v < 1) {
                return std::unexpected(error(
                    "iterations must be an integer of at least 1, got '" +
                    dump_value(arg.value) + "'"));
            }
            stmt.iterations = static_cast<uint32_t>(*v);
        } else if (ascii_iequals(arg.name, "theta")) {
            if (seen_theta) {
                return std::unexpected(error("duplicate LAYOUT argument 'theta'"));
            }
            seen_theta = true;
            double t = 0.0;
            if (auto* d = std::get_if<double>(&arg.value)) {
                t = *d;
            } else if (auto* i = std::get_if<int64_t>(&arg.value)) {
                t = static_cast<double>(*i);
            } else {
                return std::unexpected(error(
                    "theta must be a number, got '" +
                    dump_value(arg.value) + "'"));
            }
            if (t < 0.0) {
                return std::unexpected(error("theta must be non-negative"));
            }
            stmt.has_theta = true;
            stmt.theta = t;
        } else {
            return std::unexpected(error(
                "unknown LAYOUT argument '" + arg.name +
                "' (expected algorithm, iterations or theta)"));
        }
    }

    if (seen_theta && !stmt.barnes_hut) {
        return std::unexpected(error(
            "theta requires algorithm=bh (fr keeps the exact all-pairs path)"));
    }

    return Statement{std::move(stmt)};
}

ParseResult Parser::parse_load() {
    advance();  // Consume LOAD

    LoadStmt stmt;

    auto path = expect(TokenType::String);
    if (!path) return std::unexpected(path.error());
    stmt.path = path->lexeme;

    if (match(TokenType::As)) {
        auto label = expect_var_name();
        if (!label) return std::unexpected(label.error());
        stmt.has_label = true;
        stmt.label = label->lexeme;
    }
    if (match(TokenType::Mapping)) {
        auto m = expect(TokenType::String);
        if (!m) return std::unexpected(m.error());
        stmt.has_mapping = true;
        stmt.mapping_path = m->lexeme;
    }
    if (match(TokenType::Dim)) {
        auto d = expect(TokenType::Integer);
        if (!d) return std::unexpected(d.error());
        // The embedding dimensions the engine takes (ingest.embedding_dim).
        const auto dim = integer_in(*d, 1, int64_t{1} << 20, "DIM", "DIM must be a positive integer");
        if (!dim) return std::unexpected(dim.error());
        stmt.has_dim = true;
        stmt.dim = static_cast<uint32_t>(*dim);
    }

    return Statement{std::move(stmt)};
}

ParseResult Parser::parse_link() {
    advance();  // Consume LINK

    LinkStmt stmt;

    auto a = parse_dml_ref(stmt.inc_a);
    if (!a) return std::unexpected(a.error());
    stmt.a = *a;
    auto b = parse_dml_ref(stmt.inc_b);
    if (!b) return std::unexpected(b.error());
    stmt.b = *b;

    // WEIGHT and TYPE may appear in either order (and at most once each).
    bool seen_weight = false, seen_type = false;
    for (;;) {
        if (check(TokenType::Weight)) {
            if (seen_weight) {
                return std::unexpected(error("duplicate LINK WEIGHT"));
            }
            seen_weight = true;
            advance();
            // Integer or float literal (WEIGHT 2 means 2.0).
            if (!check(TokenType::Integer) && !check(TokenType::Float)) {
                return std::unexpected(error(
                    "expected a number after WEIGHT, got '" +
                    current().lexeme + "'"));
            }
            const auto weight = finite_number(current(), "WEIGHT");
            if (!weight) return std::unexpected(weight.error());
            stmt.has_weight = true;
            stmt.weight = *weight;
            advance();
        } else if (check(TokenType::Type)) {
            if (seen_type) {
                return std::unexpected(error("duplicate LINK TYPE"));
            }
            seen_type = true;
            advance();
            auto t = expect_var_name();
            if (!t) return std::unexpected(t.error());
            stmt.has_type = true;
            stmt.edge_type = t->lexeme;
        } else {
            break;
        }
    }

    return Statement{std::move(stmt)};
}

ParseResult Parser::parse_unlink() {
    advance();  // Consume UNLINK

    UnlinkStmt stmt;

    // UNLINK ASSERTION n: withdraw one assertion (spec GRA-04).
    if (check(TokenType::Identifier) && ascii_iequals(current().lexeme, "ASSERTION")) {
        advance();
        auto n = expect(TokenType::Integer);
        if (!n) return std::unexpected(n.error());
        const auto& lex = n->lexeme;
        if (lex.empty() || lex[0] == '-' || lex.size() > 19) {
            return std::unexpected(ParseError{
                .message = "an assertion id must be a positive integer", .offset = n->offset});
        }
        const uint64_t v = std::stoull(lex);
        if (v == 0) {
            return std::unexpected(ParseError{
                .message = "an assertion id must be a positive integer", .offset = n->offset});
        }
        stmt.assertion = v;
        return Statement{std::move(stmt)};
    }

    auto a = parse_dml_ref(stmt.inc_a);
    if (!a) return std::unexpected(a.error());
    stmt.a = *a;
    auto b = parse_dml_ref(stmt.inc_b);
    if (!b) return std::unexpected(b.error());
    stmt.b = *b;

    // One relation by type (default Manual, the one LINK adds), or ALL.
    if (check(TokenType::Type)) {
        advance();
        auto t = expect_var_name();
        if (!t) return std::unexpected(t.error());
        stmt.has_type = true;
        stmt.edge_type = t->lexeme;
    } else if (check(TokenType::Identifier) && ascii_iequals(current().lexeme, "ALL")) {
        advance();
        stmt.all = true;
    }

    return Statement{std::move(stmt)};
}

ParseResult Parser::parse_delete() {
    advance();  // Consume DELETE

    DeleteStmt stmt;

    auto id = parse_dml_ref(stmt.inc);
    if (!id) return std::unexpected(id.error());
    stmt.id = *id;

    return Statement{std::move(stmt)};
}

ParseResult Parser::parse_insert() {
    advance();  // Consume INSERT

    auto node = expect(TokenType::Node);
    if (!node) return std::unexpected(node.error());

    auto text = expect(TokenType::String);
    if (!text) return std::unexpected(text.error());

    InsertStmt stmt;
    stmt.text = text->lexeme;

    if (match(TokenType::Vector)) {
        auto lb = expect(TokenType::Lbracket);
        if (!lb) return std::unexpected(lb.error());
        if (check(TokenType::Rbracket)) {
            return std::unexpected(error(
                "VECTOR needs at least one component"));
        }
        while (true) {
            if (!check(TokenType::Float) && !check(TokenType::Integer)) {
                return std::unexpected(error(
                    "expected a number in the VECTOR list, got '" +
                    current().lexeme + "'"));
            }
            const auto x = finite_number(current(), "a VECTOR value");
            if (!x) return std::unexpected(x.error());
            stmt.vector.push_back(*x);
            advance();
            if (!match(TokenType::Comma)) break;
        }
        auto rb = expect(TokenType::Rbracket);
        if (!rb) return std::unexpected(rb.error());
        stmt.has_vector = true;
    }

    // METADATA stays a plain identifier (it doubles as a WHERE field name).
    if (check(TokenType::Identifier) &&
        ascii_iequals(current().lexeme, "metadata")) {
        advance();
        auto meta = expect(TokenType::String);
        if (!meta) return std::unexpected(meta.error());
        stmt.has_metadata = true;
        stmt.metadata = meta->lexeme;
    }

    return Statement{std::move(stmt)};
}

ParseResult Parser::parse_update() {
    advance();  // Consume UPDATE

    UpdateStmt stmt;

    auto id = parse_dml_ref(stmt.inc);
    if (!id) return std::unexpected(id.error());
    stmt.id = *id;

    auto set = expect(TokenType::Set);
    if (!set) return std::unexpected(set.error());

    if (match(TokenType::Tag)) {
        stmt.kind = UpdateStmt::Kind::Tag;
    } else if (match(TokenType::Note)) {
        stmt.kind = UpdateStmt::Kind::Note;
    } else if (check(TokenType::Identifier) &&
               ascii_iequals(current().lexeme, "metadata")) {
        advance();
        stmt.kind = UpdateStmt::Kind::Metadata;
    } else {
        return std::unexpected(error(
            "expected METADATA, TAG, or NOTE after SET, got '" +
            current().lexeme + "'"));
    }

    auto val = expect(TokenType::String);
    if (!val) return std::unexpected(val.error());
    stmt.value = val->lexeme;

    return Statement{std::move(stmt)};
}

// ---- Name / node-id helpers ---------------------------------------------------

std::expected<Token, ParseError> Parser::expect_var_name() {
    // Keyword lexemes count as names: reserved words such as "type" stay
    // usable as field, variable, and argument names.
    if (check(TokenType::Identifier) || current().is_keyword()) {
        return advance();
    }
    return std::unexpected(error(
        "expected a name, got '" + current().lexeme + "'"));
}

std::expected<uint32_t, ParseError> Parser::parse_node_id() {
    auto tok = expect(TokenType::Integer);
    if (!tok) return std::unexpected(tok.error());
    const auto v = integer_in(*tok, 0, UINT32_MAX, "a node id", "node/entity ids must be non-negative");
    if (!v) return std::unexpected(v.error());
    return static_cast<uint32_t>(*v);
}

std::expected<uint32_t, ParseError> Parser::parse_dml_ref(
    std::optional<uint32_t>& inc) {
    auto id = parse_node_id();
    if (!id) return id;
    if (match(TokenType::At)) {
        auto i = expect(TokenType::Integer);
        if (!i) return std::unexpected(i.error());
        const auto v = integer_in(*i, 0, UINT32_MAX, "an incarnation", "an incarnation must be a non-negative integer");
        if (!v) return std::unexpected(v.error());
        inc = static_cast<uint32_t>(*v);
    }
    return id;
}

std::expected<bool, ParseError> Parser::value_as_bool(const Value& v) const {
    // parse_named_args() has already consumed the name=value pair, so the
    // flag decodes from the parsed Value, not from the token stream.
    if (auto* s = std::get_if<std::string>(&v)) {
        if (ascii_iequals(*s, "true"))  return true;
        if (ascii_iequals(*s, "false")) return false;
    } else if (auto* i = std::get_if<int64_t>(&v)) {
        if (*i == 0 || *i == 1) return *i == 1;
    }
    return std::unexpected(error(
        "expected true or false (or 1/0), got '" + dump_value(v) + "'"));
}

// ---- Source parser -----------------------------------------------------------

std::expected<SelectSource, ParseError> Parser::parse_source() {
    if (match(TokenType::Graph))    return SelectSource::Graph;
    if (match(TokenType::Nodes))    return SelectSource::Nodes;
    if (match(TokenType::Edges))    return SelectSource::Edges;
    if (match(TokenType::Clusters)) return SelectSource::Clusters;

    return std::unexpected(error(
        "expected GRAPH, NODES, EDGES, or CLUSTERS for FROM source"));
}

// ---- Condition parsers (WHERE clause) ---------------------------------------

std::expected<ConditionPtr, ParseError> Parser::parse_condition() {
    return parse_or_expr();
}

std::expected<ConditionPtr, ParseError> Parser::parse_or_expr() {
    auto left = parse_and_expr();
    if (!left) return left;

    while (match(TokenType::Or)) {
        auto right = parse_and_expr();
        if (!right) return right;

        auto combined = make_condition(BoolOp{
            .op = BoolOpType::Or,
            .left = std::move(*left),
            .right = std::move(*right)
        });
        left = std::move(combined);
    }

    return left;
}

std::expected<ConditionPtr, ParseError> Parser::parse_and_expr() {
    auto left = parse_unary_cond();
    if (!left) return left;

    while (match(TokenType::And)) {
        auto right = parse_unary_cond();
        if (!right) return right;

        auto combined = make_condition(BoolOp{
            .op = BoolOpType::And,
            .left = std::move(*left),
            .right = std::move(*right)
        });
        left = std::move(combined);
    }

    return left;
}

std::expected<ConditionPtr, ParseError> Parser::parse_unary_cond() {
    if (match(TokenType::Not)) {
        auto operand = parse_primary_cond();
        if (!operand) return operand;
        return make_condition(NotOp{.operand = std::move(*operand)});
    }
    return parse_primary_cond();
}

std::expected<ConditionPtr, ParseError> Parser::parse_primary_cond() {
    // Parenthesized condition
    if (match(TokenType::Lparen)) {
        if (condition_depth_ >= max_depth_) {
            ParseError e = error("conditions nest deeper than " +
                                 std::to_string(max_depth_) + " parentheses");
            e.hint = "flatten the condition (AND and OR need no extra parentheses) "
                     "or raise query.max_ast_depth";
            e.limit = true;
            return std::unexpected(e);
        }
        ++condition_depth_;
        auto cond = parse_condition();
        --condition_depth_;
        if (!cond) return cond;
        auto rp = expect(TokenType::Rparen);
        if (!rp) return std::unexpected(rp.error());
        return cond;
    }

    // Must be either: identifier op value  OR  identifier(args...)
    // Keyword lexemes count as names too: reserved words such as "type"
    // stay usable as field names.
    if (!check(TokenType::Identifier) && !current().is_keyword()) {
        return std::unexpected(error(
            "expected field name or function call, got '" + current().lexeme + "'"));
    }

    std::string name = current().lexeme;
    uint32_t name_offset = current().offset;
    advance();

    // Metadata predicate: metadata["key"] (bracket form), metadata.key,
    // or the MATCH bound-variable forms n.metadata["key"] / n.metadata.key.
    bool metadata_head = ascii_iequals(name, "metadata");
    std::string meta_var;
    if (!metadata_head && check(TokenType::Dot) &&
        ascii_iequals(peek(1).lexeme, "metadata")) {
        meta_var = name;
        advance();  // consume '.'
        advance();  // consume 'metadata'
        metadata_head = true;
    }
    if (metadata_head) {
        std::string meta_key;
        if (match(TokenType::Lbracket)) {
            auto key = expect(TokenType::String);
            if (!key) return std::unexpected(key.error());
            auto rb = expect(TokenType::Rbracket);
            if (!rb) return std::unexpected(rb.error());
            meta_key = key->lexeme;
        } else if (match(TokenType::Dot)) {
            auto sub = expect_var_name();
            if (!sub) return std::unexpected(sub.error());
            meta_key = sub->lexeme;
        }
        if (!meta_key.empty()) {
            if (!current().is_comparison() && !check(TokenType::Contains)) {
                return std::unexpected(ParseError{
                    .message = "expected comparison operator after '" +
                                 (meta_var.empty() ? std::string("metadata")
                                                    : meta_var + ".metadata") +
                                 "[\"" + meta_key + "\"]",
                    .offset = name_offset
                });
            }
            CompOp mop;
            switch (current().type) {
                case TokenType::Eq:       mop = CompOp::Eq;       break;
                case TokenType::Neq:      mop = CompOp::Neq;      break;
                case TokenType::Lt:        mop = CompOp::Lt;        break;
                case TokenType::Gt:        mop = CompOp::Gt;        break;
                case TokenType::Lte:       mop = CompOp::Lte;       break;
                case TokenType::Gte:       mop = CompOp::Gte;       break;
                case TokenType::Contains:  mop = CompOp::Contains;  break;
                default:
                    return std::unexpected(error("internal: unexpected comparison token"));
            }
            advance();
            auto mval = parse_value();
            if (!mval) return std::unexpected(mval.error());
            return make_condition(Comparison{
                .field = "",
                .metadata_key = std::move(meta_key),
                .metadata_var = std::move(meta_var),
                .op = mop,
                .value = std::move(*mval)
            });
        }
        // Bare "metadata" without a key: fall through to the plain-field
        // path (a var-prefixed head keeps its dotted spelling).
        if (!meta_var.empty()) {
            name = meta_var + ".metadata";
        }
    }

    // Check for dotted field: field.subfield
    while (match(TokenType::Dot)) {
        auto sub = expect_var_name();
        if (!sub) return std::unexpected(sub.error());
        name += "." + sub->lexeme;
    }

    // Function call: name(args...)
    if (match(TokenType::Lparen)) {
        FunctionPred pred;
        pred.name = std::move(name);

        if (!check(TokenType::Rparen)) {
            // Parse argument list
            auto val = parse_value();
            if (!val) return std::unexpected(val.error());
            pred.args.push_back(std::move(*val));

            while (match(TokenType::Comma)) {
                auto v = parse_value();
                if (!v) return std::unexpected(v.error());
                pred.args.push_back(std::move(*v));
            }
        }

        auto rp = expect(TokenType::Rparen);
        if (!rp) return std::unexpected(rp.error());

        return make_condition(std::move(pred));
    }

    // Comparison: name op value
    if (!current().is_comparison() && !check(TokenType::Contains)) {
        return std::unexpected(ParseError{
            .message = "expected comparison operator after '" + name + "'",
            .offset = name_offset
        });
    }

    CompOp op;
    switch (current().type) {
        case TokenType::Eq:       op = CompOp::Eq;       break;
        case TokenType::Neq:      op = CompOp::Neq;      break;
        case TokenType::Lt:        op = CompOp::Lt;        break;
        case TokenType::Gt:        op = CompOp::Gt;        break;
        case TokenType::Lte:       op = CompOp::Lte;       break;
        case TokenType::Gte:       op = CompOp::Gte;       break;
        case TokenType::Contains:  op = CompOp::Contains;  break;
        default:
            return std::unexpected(error("internal: unexpected comparison token"));
    }
    advance();

    auto val = parse_value();
    if (!val) return std::unexpected(val.error());

    return make_condition(Comparison{
        .field = std::move(name),
        .metadata_key = "",
        .metadata_var = "",
        .op = op,
        .value = std::move(*val)
    });
}

// ---- Value parsing ----------------------------------------------------------

std::expected<Value, ParseError> Parser::parse_value() {
    const auto& tok = current();

    switch (tok.type) {
        case TokenType::Integer: {
            const auto v = integer_in(tok, INT64_MIN, INT64_MAX, "an integer", "");
            if (!v) return std::unexpected(v.error());
            advance();
            return Value{*v};
        }
        case TokenType::Float: {
            const auto v = finite_number(tok, "a number");
            if (!v) return std::unexpected(v.error());
            advance();
            return Value{*v};
        }
        case TokenType::String: {
            std::string s = tok.lexeme;
            advance();
            return Value{std::move(s)};
        }
        case TokenType::Identifier: {
            // Identifiers as string values (e.g., edge type names)
            std::string s = tok.lexeme;
            advance();
            return Value{std::move(s)};
        }
        default:
            return std::unexpected(error(
                "expected value (integer, float, string, or identifier), got '" +
                tok.lexeme + "'"));
    }
}

// ---- Named arguments --------------------------------------------------------

std::expected<std::vector<NamedArg>, ParseError> Parser::parse_named_args() {
    std::vector<NamedArg> args;

    // Named args look like: name=value name=value ...
    // We require the identifier followed by '='. Keyword tokens count as
    // names too (e.g. PREDICT max=100): at baseline every word was an
    // identifier, so reserving new keywords must not narrow argument names.
    while ((check(TokenType::Identifier) || current().is_keyword()) &&
           peek(1).type == TokenType::Eq) {
        std::string name = current().lexeme;
        const uint32_t begin = current().offset;
        advance();  // consume identifier
        advance();  // consume '='

        auto val = parse_value();
        if (!val) return std::unexpected(val.error());

        // CQL-02: the argument keeps its bytes, so a refusal points at it.
        const uint32_t end = pos_ > 0 ? tokens_[pos_ - 1].end : current().offset;
        args.push_back(NamedArg{.name = std::move(name), .value = std::move(*val),
                                .begin = begin, .end = std::max(begin, end)});
    }

    return args;
}

std::optional<ParseError> Parser::check_args(
    std::string_view statement, std::vector<NamedArg>& args,
    std::initializer_list<ArgSpec> specs) const {
    auto expected_list = [&specs]() {
        std::string out;
        std::size_t i = 0;
        for (const auto& s : specs) {
            if (i > 0) out += (i + 1 == specs.size()) ? " or " : ", ";
            out += s.name;
            ++i;
        }
        return out;
    };
    std::vector<std::string_view> seen;
    for (auto& arg : args) {
        const ArgSpec* match_spec = nullptr;
        for (const auto& s : specs) {
            if (ascii_iequals(arg.name, s.name) ||
                (!s.alias.empty() && ascii_iequals(arg.name, s.alias))) {
                match_spec = &s;
                break;
            }
        }
        if (!match_spec) {
            auto e = error("unknown " + std::string(statement) + " argument '" +
                           arg.name + "' (expected " + expected_list() + ")");
            e.offset = arg.begin;
            e.end = arg.end;
            e.expected = expected_list();
            // The closest accepted name, when the given one is a near miss.
            std::size_t best = 3;
            for (const auto& s : specs) {
                const std::size_t d = ascii_edit_distance(arg.name, s.name);
                if (d < best) {
                    best = d;
                    e.hint = "did you mean " + std::string(s.name) + "?";
                }
            }
            return e;
        }
        if (std::find(seen.begin(), seen.end(), match_spec->name) != seen.end()) {
            auto e = error("duplicate " + std::string(statement) + " argument '" +
                           std::string(match_spec->name) + "'");
            e.offset = arg.begin;
            e.end = arg.end;
            e.hint = "give " + std::string(match_spec->name) + "= once";
            return e;
        }
        seen.push_back(match_spec->name);
        arg.name = std::string(match_spec->name);
        const bool ok = [&] {
            switch (match_spec->kind) {
            case ArgKind::Integer: return std::holds_alternative<int64_t>(arg.value);
            case ArgKind::Number:
                return std::holds_alternative<int64_t>(arg.value) ||
                       std::holds_alternative<double>(arg.value);
            case ArgKind::Text: return std::holds_alternative<std::string>(arg.value);
            }
            return false;
        }();
        if (!ok) {
            static constexpr const char* kKind[] = {"an integer", "a number", "text"};
            auto e = error(std::string(statement) + " argument '" + arg.name + "' must be " +
                           kKind[static_cast<int>(match_spec->kind)] + ", got '" +
                           dump_value(arg.value) + "'");
            e.offset = arg.begin;
            e.end = arg.end;
            e.expected = kKind[static_cast<int>(match_spec->kind)];
            return e;
        }
    }
    return std::nullopt;
}

// ---- Free functions ---------------------------------------------------------

EffectMask statement_effects(const Statement& stmt) noexcept {
    return std::visit([](const auto& s) -> EffectMask {
        using T = std::decay_t<decltype(s)>;
        if constexpr (std::is_same_v<T, PredictStmt>) {
            // apply=false proposes only and changes nothing.
            for (const auto& a : s.params) {
                const auto* v = std::get_if<std::string>(&a.value);
                if (a.name == "apply" && v && *v == "false") return kNoEffects;
            }
            return effect_bit(Effect::SessionGraph);
        } else if constexpr (std::is_same_v<T, CommunityStmt> ||
                             std::is_same_v<T, MapperStmt> ||
                             std::is_same_v<T, HomologyStmt>) {
            return effect_bit(Effect::Labels);
        } else if constexpr (std::is_same_v<T, ExportStmt> ||
                             std::is_same_v<T, SnapshotExportStmt>) {
            return effect_bit(Effect::FileExport);
        } else if constexpr (std::is_same_v<T, LoadStmt> || std::is_same_v<T, LinkStmt> ||
                             std::is_same_v<T, UnlinkStmt> ||
                             std::is_same_v<T, DeleteStmt> ||
                             std::is_same_v<T, InsertStmt> ||
                             std::is_same_v<T, UpdateStmt>) {
            return effect_bit(Effect::ArenaWrite);
        } else {
            // SELECT, PATHFIND (read-only since wave 18), NEAREST, SEARCH,
            // CONSISTENCY, STATS, HELP, DESCRIBE, MATCH, SUBGRAPH, LAYOUT.
            return kNoEffects;
        }
    }, stmt);
}

std::string effect_names(EffectMask mask) {
    static constexpr std::pair<Effect, const char*> kNames[] = {
        {Effect::SessionGraph, "session_graph"},
        {Effect::Labels, "labels"},
        {Effect::ArenaWrite, "arena_write"},
        {Effect::FileExport, "file_export"},
    };
    std::string out;
    for (const auto& [e, name] : kNames) {
        if ((mask & effect_bit(e)) == 0) continue;
        if (!out.empty()) out += ", ";
        out += name;
    }
    return out.empty() ? std::string{"none"} : out;
}

ParseResult parse(std::string_view input) {
    auto tokens = tokenize(input);
    return parse_tokens(tokens);
}

ParseResult parse_tokens(const std::vector<Token>& tokens, uint32_t max_depth) {
    Parser parser(tokens, max_depth);
    auto stmt = parser.parse_statement();
    if (!stmt) return stmt;
    // Nothing may trail a statement: unconsumed tokens once silently
    // dropped whole clauses (e.g. EXPORT SNAPSHOT's INTO path).
    if (!parser.at_end()) {
        return std::unexpected(ParseError{
            .message = "unexpected token '" + parser.current().lexeme +
                        "' after statement",
            .offset = parser.current().offset});
    }
    return stmt;
}

} // namespace apeiron::query
