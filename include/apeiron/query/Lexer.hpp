// include/apeiron/query/Lexer.hpp
// ============================================================================
// Apeiron — CQL Lexer
// ============================================================================
//
// Tokenizes CQL input strings into a sequence of Tokens.
//
// Features:
//   - Case-insensitive keyword recognition
//   - Integer and floating-point literal parsing
//   - Single- and double-quoted string literals
//   - Multi-character operators (!=, <=, >=, <>)
//   - Whitespace skipping
//   - Error token generation for invalid input (never throws)
//
// Thread safety: NOT thread-safe. Each Lexer instance operates on a single
// input string. Concurrent tokenization requires separate instances.
//
// ============================================================================

#pragma once

#include "apeiron/query/Token.hpp"

#include <string>
#include <string_view>
#include <vector>

namespace apeiron::query {

/// Tokenize a CQL query string into a list of tokens.
///
/// The last token is always TokenType::End. If lexing errors occur,
/// TokenType::Error tokens are inserted at the offending positions
/// and scanning continues.
///
/// @param input  The CQL query string.
/// @returns      Vector of tokens (always non-empty; ends with End).
[[nodiscard]] std::vector<Token> tokenize(std::string_view input);

/// Lexer class for incremental tokenization.
///
/// Supports pull-based tokenization via next_token().
class Lexer {
public:
    /// Construct a lexer for the given input.
    explicit Lexer(std::string_view input);

    /// Get the next token (advances the cursor).
    /// Returns TokenType::End when the input is exhausted.
    [[nodiscard]] Token next_token();

    /// Peek at the next token without consuming it.
    [[nodiscard]] Token peek() const;

    /// Current character offset in the input.
    [[nodiscard]] uint32_t offset() const noexcept { return pos_; }

    /// Is the lexer at end-of-input?
    [[nodiscard]] bool at_end() const noexcept { return pos_ >= input_.size(); }

private:
    std::string_view input_;
    uint32_t pos_ = 0;

    /// Skip whitespace and advance pos_.
    void skip_whitespace();

    /// Read an identifier or keyword starting at pos_.
    Token read_identifier();

    /// Read a number (integer or float, optionally negative) starting at pos_.
    Token read_number();

    /// Does a numeric literal start at position `i` (digit, or '.' + digit)?
    [[nodiscard]] bool starts_number_at(uint32_t i) const noexcept;

    /// Read a quoted string starting at pos_.
    Token read_string(char quote);

    /// Classify an identifier string as a keyword or plain Identifier.
    [[nodiscard]] static TokenType classify_keyword(std::string_view word);

    /// Current character (or '\0' at end).
    [[nodiscard]] char current() const noexcept;

    /// Advance and return the current character.
    char advance();
};

} // namespace apeiron::query
