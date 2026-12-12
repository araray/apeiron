// src/query/Parser.cpp
// ============================================================================
// Apeiron — CQL Parser Implementation
// ============================================================================

#include "apeiron/query/Parser.hpp"
#include "apeiron/query/Lexer.hpp"

#include <algorithm>
#include <charconv>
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
        return "metadata[\"" + cmp.metadata_key + "\"]";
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

} // anon namespace

std::string dump_ast(const Statement& stmt) {
    return std::visit([](auto& s) -> std::string {
        using T = std::decay_t<decltype(s)>;
        if constexpr (std::is_same_v<T, SelectStmt>) {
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
        }
    }, stmt);
}

// ---- ParseError::format -----------------------------------------------------

std::string ParseError::format() const {
    return "parse error at offset " + std::to_string(offset) + ": " + message;
}

// ---- Parser -----------------------------------------------------------------

Parser::Parser(std::vector<Token> tokens) : tokens_(std::move(tokens)) {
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
    return std::unexpected(error(
        "expected " + std::string(token_type_name(type)) +
        ", got " + std::string(token_type_name(current().type)) +
        " '" + current().lexeme + "'"));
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

ParseError Parser::error(const std::string& msg) const {
    return ParseError{.message = msg, .offset = current().offset};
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
        default:
            // "community" has no dedicated keyword token (it is also a WHERE
            // field name), so the command is recognized case-insensitively
            // here at statement position.
            if (current().type == TokenType::Identifier &&
                ascii_iequals(current().lexeme, "community")) {
                return parse_community();
            }
            return std::unexpected(error(
                "unexpected token '" + current().lexeme +
                "'; expected SELECT, PREDICT, PATHFIND, NEAREST, MAPPER, SEARCH, HOMOLOGY, CONSISTENCY, COMMUNITY, STATS, DESCRIBE, or HELP"));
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
                    auto f = expect(TokenType::Identifier);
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
        auto f = expect(TokenType::Identifier);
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
        int64_t limit = std::stoll(n->lexeme);
        if (limit < 0) {
            return std::unexpected(ParseError{
                .message = "LIMIT must be non-negative",
                .offset = n->offset});
        }
        stmt.limit = static_cast<uint32_t>(limit);
        if (match(TokenType::Offset)) {
            auto m = expect(TokenType::Integer);
            if (!m) return std::unexpected(m.error());
            int64_t off = std::stoll(m->lexeme);
            if (off < 0) {
                return std::unexpected(ParseError{
                    .message = "OFFSET must be non-negative",
                    .offset = m->offset});
            }
            stmt.offset = static_cast<uint32_t>(off);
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
    stmt.params = std::move(*args);

    return Statement{std::move(stmt)};
}

ParseResult Parser::parse_pathfind() {
    advance();  // Consume PATHFIND

    PathfindStmt stmt;

    // Source node
    auto src = expect(TokenType::Integer);
    if (!src) return std::unexpected(src.error());
    stmt.source = static_cast<uint32_t>(std::stoul(src->lexeme));

    // TO
    auto to = expect(TokenType::To);
    if (!to) return std::unexpected(to.error());

    // Target node
    auto dst = expect(TokenType::Integer);
    if (!dst) return std::unexpected(dst.error());
    stmt.target = static_cast<uint32_t>(std::stoul(dst->lexeme));

    // Optional named args
    auto args = parse_named_args();
    if (!args) return std::unexpected(args.error());
    stmt.params = std::move(*args);

    return Statement{std::move(stmt)};
}

ParseResult Parser::parse_nearest() {
    advance();  // Consume NEAREST

    NearestStmt stmt;

    // Node ID
    auto node = expect(TokenType::Integer);
    if (!node) return std::unexpected(node.error());
    stmt.node_id = static_cast<uint32_t>(std::stoul(node->lexeme));

    // Optional k= parameter
    auto args = parse_named_args();
    if (!args) return std::unexpected(args.error());
    for (auto& arg : *args) {
        if (arg.name == "k") {
            if (auto* v = std::get_if<int64_t>(&arg.value)) {
                stmt.k = static_cast<uint32_t>(*v);
            }
        }
    }

    return Statement{std::move(stmt)};
}

ParseResult Parser::parse_mapper() {
    advance();  // Consume MAPPER

    MapperStmt stmt;
    auto args = parse_named_args();
    if (!args) return std::unexpected(args.error());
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
            stmt.community_label = static_cast<uint32_t>(std::stoll(label->lexeme));
        } else {
            break;
        }
    }

    return Statement{std::move(stmt)};
}

ParseResult Parser::parse_homology() {
    advance();  // Consume HOMOLOGY

    HomologyStmt stmt;

    // Optional named parameters: max_dim=N, threshold=F, sample=N
    auto args = parse_named_args();
    if (!args) return std::unexpected(args.error());
    stmt.params = std::move(*args);

    return Statement{std::move(stmt)};
}

ParseResult Parser::parse_consistency() {
    advance();  // Consume CONSISTENCY

    ConsistencyStmt stmt;

    // Optional named parameters: threshold=F, scope=global|local, sample=N
    auto args = parse_named_args();
    if (!args) return std::unexpected(args.error());
    stmt.params = std::move(*args);

    return Statement{std::move(stmt)};
}

ParseResult Parser::parse_community() {
    advance();  // Consume COMMUNITY

    CommunityStmt stmt;

    // Optional named parameters: iterations=N, seed=N
    auto args = parse_named_args();
    if (!args) return std::unexpected(args.error());
    stmt.params = std::move(*args);

    return Statement{std::move(stmt)};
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
        auto cond = parse_condition();
        if (!cond) return cond;
        auto rp = expect(TokenType::Rparen);
        if (!rp) return std::unexpected(rp.error());
        return cond;
    }

    // Must be either: identifier op value  OR  identifier(args...)
    if (!check(TokenType::Identifier)) {
        return std::unexpected(error(
            "expected field name or function call, got '" + current().lexeme + "'"));
    }

    std::string name = current().lexeme;
    uint32_t name_offset = current().offset;
    advance();

    // Metadata predicate: metadata["key"] (bracket form) or metadata.key.
    if (ascii_iequals(name, "metadata")) {
        std::string meta_key;
        if (match(TokenType::Lbracket)) {
            auto key = expect(TokenType::String);
            if (!key) return std::unexpected(key.error());
            auto rb = expect(TokenType::Rbracket);
            if (!rb) return std::unexpected(rb.error());
            meta_key = key->lexeme;
        } else if (match(TokenType::Dot)) {
            auto sub = expect(TokenType::Identifier);
            if (!sub) return std::unexpected(sub.error());
            meta_key = sub->lexeme;
        }
        if (!meta_key.empty()) {
            if (!current().is_comparison() && !check(TokenType::Contains)) {
                return std::unexpected(ParseError{
                    .message = "expected comparison operator after 'metadata[\"" +
                                 meta_key + "\"]'",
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
                .op = mop,
                .value = std::move(*mval)
            });
        }
        // Bare "metadata" without a key: fall through to the plain-field path.
    }

    // Check for dotted field: field.subfield
    while (match(TokenType::Dot)) {
        auto sub = expect(TokenType::Identifier);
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
        .op = op,
        .value = std::move(*val)
    });
}

// ---- Value parsing ----------------------------------------------------------

std::expected<Value, ParseError> Parser::parse_value() {
    const auto& tok = current();

    switch (tok.type) {
        case TokenType::Integer: {
            int64_t v = std::stoll(tok.lexeme);
            advance();
            return Value{v};
        }
        case TokenType::Float: {
            double v = std::stod(tok.lexeme);
            advance();
            return Value{v};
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
        advance();  // consume identifier
        advance();  // consume '='

        auto val = parse_value();
        if (!val) return std::unexpected(val.error());

        args.push_back(NamedArg{.name = std::move(name), .value = std::move(*val)});
    }

    return args;
}

// ---- Free functions ---------------------------------------------------------

ParseResult parse(std::string_view input) {
    auto tokens = tokenize(input);
    return parse_tokens(tokens);
}

ParseResult parse_tokens(const std::vector<Token>& tokens) {
    Parser parser(tokens);
    return parser.parse_statement();
}

} // namespace apeiron::query
