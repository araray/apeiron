// src/query/Lexer.cpp
// ============================================================================
// Apeiron — CQL Lexer Implementation
// ============================================================================

#include "apeiron/query/Lexer.hpp"

#include <algorithm>
#include <cctype>
#include <unordered_map>

namespace apeiron::query {

// ---- token_type_name --------------------------------------------------------

std::string_view token_type_name(TokenType type) noexcept {
    switch (type) {
        case TokenType::Integer:    return "INTEGER";
        case TokenType::Float:      return "FLOAT";
        case TokenType::String:     return "STRING";
        case TokenType::Identifier: return "IDENTIFIER";
        case TokenType::Select:     return "SELECT";
        case TokenType::From:       return "FROM";
        case TokenType::Where:      return "WHERE";
        case TokenType::And:        return "AND";
        case TokenType::Or:         return "OR";
        case TokenType::Not:        return "NOT";
        case TokenType::Predict:    return "PREDICT";
        case TokenType::Pathfind:   return "PATHFIND";
        case TokenType::To:         return "TO";
        case TokenType::Nearest:    return "NEAREST";
        case TokenType::Stats:      return "STATS";
        case TokenType::Help:       return "HELP";
        case TokenType::Mapper:     return "MAPPER";
        case TokenType::Search:     return "SEARCH";
        case TokenType::Homology:   return "HOMOLOGY";
        case TokenType::Consistency: return "CONSISTENCY";
        case TokenType::Describe:   return "DESCRIBE";
        case TokenType::Nodes:      return "NODES";
        case TokenType::Edges:      return "EDGES";
        case TokenType::Clusters:   return "CLUSTERS";
        case TokenType::Graph:      return "GRAPH";
        case TokenType::Count:      return "COUNT";
        case TokenType::Avg:        return "AVG";
        case TokenType::Sum:        return "SUM";
        case TokenType::Min:        return "MIN";
        case TokenType::Max:        return "MAX";
        case TokenType::Group:      return "GROUP";
        case TokenType::By:         return "BY";
        case TokenType::Limit:       return "LIMIT";
        case TokenType::Offset:      return "OFFSET";
        case TokenType::Contains:   return "CONTAINS";
        case TokenType::Filter:      return "FILTER";
        case TokenType::In:          return "IN";
        case TokenType::Match:       return "MATCH";
        case TokenType::Export:      return "EXPORT";
        case TokenType::Into:        return "INTO";
        case TokenType::Load:        return "LOAD";
        case TokenType::As:          return "AS";
        case TokenType::Mapping:     return "MAPPING";
        case TokenType::Dim:         return "DIM";
        case TokenType::Link:        return "LINK";
        case TokenType::Unlink:      return "UNLINK";
        case TokenType::Delete:      return "DELETE";
        case TokenType::Insert:      return "INSERT";
        case TokenType::Update:      return "UPDATE";
        case TokenType::Set:         return "SET";
        case TokenType::Tag:         return "TAG";
        case TokenType::Note:        return "NOTE";
        case TokenType::Weight:      return "WEIGHT";
        case TokenType::Type:        return "TYPE";
        case TokenType::Format:      return "FORMAT";
        case TokenType::Node:        return "NODE";
        case TokenType::Vector:      return "VECTOR";
        case TokenType::Snapshot:    return "SNAPSHOT";
        case TokenType::Subgraph:     return "SUBGRAPH";
        case TokenType::Layout:       return "LAYOUT";
        case TokenType::Depth:        return "DEPTH";
        case TokenType::Algorithm:    return "ALGORITHM";
        case TokenType::Iterations:   return "ITERATIONS";
        case TokenType::Theta:        return "THETA";
        case TokenType::Persistence:  return "PERSISTENCE";
        case TokenType::Star:       return "STAR";
        case TokenType::Comma:      return "COMMA";
        case TokenType::At:         return "AT";
        case TokenType::Lparen:     return "LPAREN";
        case TokenType::Rparen:     return "RPAREN";
        case TokenType::Eq:         return "EQ";
        case TokenType::Neq:        return "NEQ";
        case TokenType::Lt:         return "LT";
        case TokenType::Gt:         return "GT";
        case TokenType::Lte:        return "LTE";
        case TokenType::Gte:        return "GTE";
        case TokenType::Dot:         return "DOT";
        case TokenType::Lbracket:   return "LBRACKET";
        case TokenType::Rbracket:   return "RBRACKET";
        case TokenType::Colon:       return "COLON";
        case TokenType::Arrow:       return "ARROW";
        case TokenType::Dash:        return "DASH";
        case TokenType::End:         return "END";
        case TokenType::Error:      return "ERROR";
    }
    return "UNKNOWN";
}

// ---- Lexer ------------------------------------------------------------------

Lexer::Lexer(std::string_view input) : input_(input) {}

char Lexer::current() const noexcept {
    if (pos_ >= input_.size()) return '\0';
    return input_[pos_];
}

char Lexer::advance() {
    char c = current();
    if (pos_ < input_.size()) ++pos_;
    return c;
}

void Lexer::skip_whitespace() {
    while (pos_ < input_.size() && std::isspace(static_cast<unsigned char>(input_[pos_]))) {
        ++pos_;
    }
}

TokenType Lexer::classify_keyword(std::string_view word) {
    // Convert to uppercase for case-insensitive comparison.
    // Using a static map for O(1) lookup.
    static const std::unordered_map<std::string, TokenType> keywords = {
        {"SELECT",   TokenType::Select},
        {"FROM",     TokenType::From},
        {"WHERE",    TokenType::Where},
        {"AND",      TokenType::And},
        {"OR",       TokenType::Or},
        {"NOT",      TokenType::Not},
        {"PREDICT",  TokenType::Predict},
        {"PATHFIND", TokenType::Pathfind},
        {"TO",       TokenType::To},
        {"NEAREST",  TokenType::Nearest},
        {"STATS",    TokenType::Stats},
        {"HELP",     TokenType::Help},
        {"MAPPER",   TokenType::Mapper},
        {"SEARCH",   TokenType::Search},
        {"HOMOLOGY", TokenType::Homology},
        {"CONSISTENCY", TokenType::Consistency},
        {"DESCRIBE", TokenType::Describe},
        {"NODES",    TokenType::Nodes},
        {"EDGES",    TokenType::Edges},
        {"CLUSTERS", TokenType::Clusters},
        {"GRAPH",    TokenType::Graph},
        {"COUNT",    TokenType::Count},
        {"AVG",      TokenType::Avg},
        {"SUM",       TokenType::Sum},
        {"MIN",       TokenType::Min},
        {"MAX",       TokenType::Max},
        {"GROUP",    TokenType::Group},
        {"BY",        TokenType::By},
        {"LIMIT",     TokenType::Limit},
        {"OFFSET",    TokenType::Offset},
        {"CONTAINS",  TokenType::Contains},
        {"FILTER",    TokenType::Filter},
        {"IN",        TokenType::In},
        {"MATCH",     TokenType::Match},
        {"EXPORT",    TokenType::Export},
        {"INTO",      TokenType::Into},
        {"LOAD",      TokenType::Load},
        {"AS",        TokenType::As},
        {"MAPPING",   TokenType::Mapping},
        {"DIM",       TokenType::Dim},
        {"LINK",      TokenType::Link},
        {"UNLINK",    TokenType::Unlink},
        {"DELETE",     TokenType::Delete},
        {"INSERT",    TokenType::Insert},
        {"UPDATE",    TokenType::Update},
        {"SET",       TokenType::Set},
        {"TAG",       TokenType::Tag},
        {"NOTE",      TokenType::Note},
        {"WEIGHT",    TokenType::Weight},
        {"TYPE",      TokenType::Type},
        {"FORMAT",    TokenType::Format},
        {"NODE",      TokenType::Node},
        {"VECTOR",    TokenType::Vector},
        {"SNAPSHOT",    TokenType::Snapshot},
        {"SUBGRAPH",    TokenType::Subgraph},
        {"LAYOUT",      TokenType::Layout},
        {"DEPTH",       TokenType::Depth},
        {"ALGORITHM",    TokenType::Algorithm},
        {"ITERATIONS",   TokenType::Iterations},
        {"THETA",       TokenType::Theta},
        {"PERSISTENCE",  TokenType::Persistence},
    };

    std::string upper(word);
    std::transform(upper.begin(), upper.end(), upper.begin(),
                   [](unsigned char c) { return static_cast<char>(std::toupper(c)); });

    auto it = keywords.find(upper);
    if (it != keywords.end()) {
        return it->second;
    }
    return TokenType::Identifier;
}

Token Lexer::read_identifier() {
    uint32_t start = pos_;
    while (pos_ < input_.size() &&
           (std::isalnum(static_cast<unsigned char>(input_[pos_])) ||
            input_[pos_] == '_')) {
        ++pos_;
    }
    std::string lexeme(input_.substr(start, pos_ - start));
    TokenType type = classify_keyword(lexeme);
    return Token{.type = type, .lexeme = std::move(lexeme), .offset = start};
}

Token Lexer::read_number() {
    uint32_t start = pos_;
    bool has_dot = false;

    // CQL has no arithmetic, so a '-' directly before a digit or '.' can
    // only start a negative numeric literal.
    if (current() == '-') ++pos_;

    while (pos_ < input_.size()) {
        char c = input_[pos_];
        if (c == '.' && !has_dot) {
            // Check that the next char is a digit (to distinguish from DOT operator)
            if (pos_ + 1 < input_.size() &&
                std::isdigit(static_cast<unsigned char>(input_[pos_ + 1]))) {
                has_dot = true;
                ++pos_;
            } else {
                break;
            }
        } else if (std::isdigit(static_cast<unsigned char>(c))) {
            ++pos_;
        } else {
            break;
        }
    }

    std::string lexeme(input_.substr(start, pos_ - start));
    TokenType type = has_dot ? TokenType::Float : TokenType::Integer;
    return Token{.type = type, .lexeme = std::move(lexeme), .offset = start};
}

bool Lexer::starts_number_at(uint32_t i) const noexcept {
    if (i >= input_.size()) return false;
    if (std::isdigit(static_cast<unsigned char>(input_[i]))) return true;
    return input_[i] == '.' && i + 1 < input_.size() &&
           std::isdigit(static_cast<unsigned char>(input_[i + 1]));
}

Token Lexer::read_string(char quote) {
    uint32_t start = pos_;
    ++pos_;  // Skip opening quote

    std::string content;
    while (pos_ < input_.size() && input_[pos_] != quote) {
        if (input_[pos_] == '\\' && pos_ + 1 < input_.size()) {
            // Escape sequence
            ++pos_;
            switch (input_[pos_]) {
                case 'n':  content += '\n'; break;
                case 't':  content += '\t'; break;
                case '\\': content += '\\'; break;
                case '\'': content += '\''; break;
                case '"':  content += '"';  break;
                default:   content += input_[pos_]; break;
            }
        } else {
            content += input_[pos_];
        }
        ++pos_;
    }

    if (pos_ >= input_.size()) {
        // Unterminated string
        return Token{.type = TokenType::Error,
                     .lexeme = "unterminated string",
                     .offset = start};
    }

    ++pos_;  // Skip closing quote
    return Token{.type = TokenType::String,
                 .lexeme = std::move(content),
                 .offset = start};
}

Token Lexer::next_token() {
    skip_whitespace();

    if (at_end()) {
        return Token{.type = TokenType::End, .lexeme = "", .offset = pos_};
    }

    uint32_t start = pos_;
    char c = current();

    // --- Identifiers and keywords ---
    if (std::isalpha(static_cast<unsigned char>(c)) || c == '_') {
        return read_identifier();
    }

    // --- Arrow / dash (MATCH edge syntax) ---
    // A '-' followed by '>' is the arrow; a '-' followed by '[' or '(' is
    // the bare dash of a MATCH edge. Anything else falls through, so
    // negative literals keep working and stray minuses stay errors.
    if (c == '-') {
        const char n = pos_ + 1 < input_.size() ? input_[pos_ + 1] : '\0';
        if (n == '>') {
            advance();
            advance();
            return Token{.type = TokenType::Arrow, .lexeme = "->", .offset = start};
        }
        if (n == '[' || n == '(') {
            advance();
            return Token{.type = TokenType::Dash, .lexeme = "-", .offset = start};
        }
    }

    // --- Numbers (a '-' immediately before digits starts a negative literal) ---
    if (std::isdigit(static_cast<unsigned char>(c)) ||
        (c == '-' && starts_number_at(pos_ + 1))) {
        return read_number();
    }

    // --- Strings ---
    if (c == '"' || c == '\'') {
        return read_string(c);
    }

    // --- Operators ---
    advance();
    switch (c) {
        case '*': return Token{.type = TokenType::Star,   .lexeme = "*", .offset = start};
        case ',': return Token{.type = TokenType::Comma,  .lexeme = ",", .offset = start};
        case '@': return Token{.type = TokenType::At,     .lexeme = "@", .offset = start};
        case '(': return Token{.type = TokenType::Lparen, .lexeme = "(", .offset = start};
        case ')': return Token{.type = TokenType::Rparen, .lexeme = ")", .offset = start};
        case '.': return Token{.type = TokenType::Dot,    .lexeme = ".", .offset = start};
        case '[': return Token{.type = TokenType::Lbracket, .lexeme = "[", .offset = start};
        case ']': return Token{.type = TokenType::Rbracket, .lexeme = "]", .offset = start};
        case ':': return Token{.type = TokenType::Colon,  .lexeme = ":", .offset = start};

        case '=':
            return Token{.type = TokenType::Eq, .lexeme = "=", .offset = start};

        case '!':
            if (current() == '=') {
                advance();
                return Token{.type = TokenType::Neq, .lexeme = "!=", .offset = start};
            }
            return Token{.type = TokenType::Error,
                         .lexeme = std::string("unexpected '!'"),
                         .offset = start};

        case '<':
            if (current() == '=') {
                advance();
                return Token{.type = TokenType::Lte, .lexeme = "<=", .offset = start};
            }
            if (current() == '>') {
                advance();
                return Token{.type = TokenType::Neq, .lexeme = "<>", .offset = start};
            }
            return Token{.type = TokenType::Lt, .lexeme = "<", .offset = start};

        case '>':
            if (current() == '=') {
                advance();
                return Token{.type = TokenType::Gte, .lexeme = ">=", .offset = start};
            }
            return Token{.type = TokenType::Gt, .lexeme = ">", .offset = start};

        default:
            return Token{.type = TokenType::Error,
                         .lexeme = std::string(1, c),
                         .offset = start};
    }
}

Token Lexer::peek() const {
    // Make a copy of the lexer state to peek without advancing.
    Lexer copy(*this);
    return copy.next_token();
}

// ---- Free function: tokenize ------------------------------------------------

std::vector<Token> tokenize(std::string_view input) {
    Lexer lex(input);
    std::vector<Token> tokens;

    while (true) {
        Token tok = lex.next_token();
        tok.end = std::max(tok.offset, lex.offset());  // the bytes this token spans
        tokens.push_back(tok);
        if (tok.type == TokenType::End || tok.type == TokenType::Error) {
            // If error, continue scanning to collect all tokens
            if (tok.type == TokenType::Error && !lex.at_end()) {
                continue;
            }
            break;
        }
    }

    // Ensure the last token is End.
    if (tokens.empty() || tokens.back().type != TokenType::End) {
        tokens.push_back(Token{.type = TokenType::End,
                               .lexeme = "",
                               .offset = static_cast<uint32_t>(input.size()),
                               .end = static_cast<uint32_t>(input.size())});
    }

    return tokens;
}

} // namespace apeiron::query
