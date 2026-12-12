// tests/test_cql_lexer.cpp
// ============================================================================
// Apeiron — CQL Lexer Tests
// ============================================================================

#include "apeiron/query/Lexer.hpp"
#include "apeiron/query/Token.hpp"

#include <gtest/gtest.h>

using namespace apeiron::query;

// ---- Basic tokenization -----------------------------------------------------

TEST(CQLLexer, EmptyInput) {
    auto tokens = tokenize("");
    ASSERT_EQ(tokens.size(), 1u);
    EXPECT_EQ(tokens[0].type, TokenType::End);
}

TEST(CQLLexer, WhitespaceOnly) {
    auto tokens = tokenize("   \t  \n ");
    ASSERT_EQ(tokens.size(), 1u);
    EXPECT_EQ(tokens[0].type, TokenType::End);
}

TEST(CQLLexer, SingleKeyword) {
    auto tokens = tokenize("SELECT");
    ASSERT_GE(tokens.size(), 2u);
    EXPECT_EQ(tokens[0].type, TokenType::Select);
    EXPECT_EQ(tokens[0].lexeme, "SELECT");
    EXPECT_EQ(tokens[1].type, TokenType::End);
}

TEST(CQLLexer, CaseInsensitiveKeywords) {
    auto t1 = tokenize("select");
    EXPECT_EQ(t1[0].type, TokenType::Select);

    auto t2 = tokenize("SeLeCt");
    EXPECT_EQ(t2[0].type, TokenType::Select);

    auto t3 = tokenize("FROM");
    EXPECT_EQ(t3[0].type, TokenType::From);

    auto t4 = tokenize("where");
    EXPECT_EQ(t4[0].type, TokenType::Where);
}

TEST(CQLLexer, AllKeywords) {
    auto tokens = tokenize(
        "SELECT FROM WHERE AND OR NOT PREDICT PATHFIND TO NEAREST "
        "STATS HELP MAPPER NODES EDGES CLUSTERS GRAPH");

    EXPECT_EQ(tokens[0].type, TokenType::Select);
    EXPECT_EQ(tokens[1].type, TokenType::From);
    EXPECT_EQ(tokens[2].type, TokenType::Where);
    EXPECT_EQ(tokens[3].type, TokenType::And);
    EXPECT_EQ(tokens[4].type, TokenType::Or);
    EXPECT_EQ(tokens[5].type, TokenType::Not);
    EXPECT_EQ(tokens[6].type, TokenType::Predict);
    EXPECT_EQ(tokens[7].type, TokenType::Pathfind);
    EXPECT_EQ(tokens[8].type, TokenType::To);
    EXPECT_EQ(tokens[9].type, TokenType::Nearest);
    EXPECT_EQ(tokens[10].type, TokenType::Stats);
    EXPECT_EQ(tokens[11].type, TokenType::Help);
    EXPECT_EQ(tokens[12].type, TokenType::Mapper);
    EXPECT_EQ(tokens[13].type, TokenType::Nodes);
    EXPECT_EQ(tokens[14].type, TokenType::Edges);
    EXPECT_EQ(tokens[15].type, TokenType::Clusters);
    EXPECT_EQ(tokens[16].type, TokenType::Graph);
}

// ---- Identifiers ------------------------------------------------------------

TEST(CQLLexer, Identifier) {
    auto tokens = tokenize("degree");
    EXPECT_EQ(tokens[0].type, TokenType::Identifier);
    EXPECT_EQ(tokens[0].lexeme, "degree");
}

TEST(CQLLexer, IdentifierWithUnderscore) {
    auto tokens = tokenize("cluster_id");
    EXPECT_EQ(tokens[0].type, TokenType::Identifier);
    EXPECT_EQ(tokens[0].lexeme, "cluster_id");
}

TEST(CQLLexer, IdentifierWithDigits) {
    auto tokens = tokenize("field2");
    EXPECT_EQ(tokens[0].type, TokenType::Identifier);
    EXPECT_EQ(tokens[0].lexeme, "field2");
}

// ---- Numbers ----------------------------------------------------------------

TEST(CQLLexer, Integer) {
    auto tokens = tokenize("42");
    EXPECT_EQ(tokens[0].type, TokenType::Integer);
    EXPECT_EQ(tokens[0].lexeme, "42");
}

TEST(CQLLexer, ZeroInteger) {
    auto tokens = tokenize("0");
    EXPECT_EQ(tokens[0].type, TokenType::Integer);
    EXPECT_EQ(tokens[0].lexeme, "0");
}

TEST(CQLLexer, Float) {
    auto tokens = tokenize("3.14");
    EXPECT_EQ(tokens[0].type, TokenType::Float);
    EXPECT_EQ(tokens[0].lexeme, "3.14");
}

TEST(CQLLexer, FloatLeadingZero) {
    auto tokens = tokenize("0.5");
    EXPECT_EQ(tokens[0].type, TokenType::Float);
    EXPECT_EQ(tokens[0].lexeme, "0.5");
}

// ---- Negative numbers ---------------------------------------------------------

TEST(CQLLexer, NegativeInteger) {
    auto tokens = tokenize("-1");
    EXPECT_EQ(tokens[0].type, TokenType::Integer);
    EXPECT_EQ(tokens[0].lexeme, "-1");
    EXPECT_EQ(tokens[0].offset, 0u);
}

TEST(CQLLexer, NegativeFloat) {
    auto tokens = tokenize("-0.5");
    EXPECT_EQ(tokens[0].type, TokenType::Float);
    EXPECT_EQ(tokens[0].lexeme, "-0.5");
}

TEST(CQLLexer, NegativeNumberInStatement) {
    auto tokens = tokenize("PATHFIND 1 TO 2 decay=-0.5");
    ASSERT_GE(tokens.size(), 8u);
    EXPECT_EQ(tokens[0].type, TokenType::Pathfind);
    EXPECT_EQ(tokens[4].type, TokenType::Identifier);
    EXPECT_EQ(tokens[4].lexeme, "decay");
    EXPECT_EQ(tokens[5].type, TokenType::Eq);
    EXPECT_EQ(tokens[6].type, TokenType::Float);
    EXPECT_EQ(tokens[6].lexeme, "-0.5");
}

TEST(CQLLexer, MinusNotBeforeDigitStaysError) {
    auto tokens = tokenize("-x");
    ASSERT_GE(tokens.size(), 2u);
    EXPECT_EQ(tokens[0].type, TokenType::Error);

    auto tokens2 = tokenize("a - 5");
    bool has_error = false;
    for (auto& t : tokens2) {
        if (t.type == TokenType::Error) has_error = true;
    }
    EXPECT_TRUE(has_error);
}

// ---- Strings ----------------------------------------------------------------

TEST(CQLLexer, DoubleQuotedString) {
    auto tokens = tokenize("\"hello world\"");
    EXPECT_EQ(tokens[0].type, TokenType::String);
    EXPECT_EQ(tokens[0].lexeme, "hello world");
}

TEST(CQLLexer, SingleQuotedString) {
    auto tokens = tokenize("'hello'");
    EXPECT_EQ(tokens[0].type, TokenType::String);
    EXPECT_EQ(tokens[0].lexeme, "hello");
}

TEST(CQLLexer, StringWithEscapes) {
    auto tokens = tokenize("\"line1\\nline2\"");
    EXPECT_EQ(tokens[0].type, TokenType::String);
    EXPECT_EQ(tokens[0].lexeme, "line1\nline2");
}

TEST(CQLLexer, UnterminatedString) {
    auto tokens = tokenize("\"unclosed");
    bool has_error = false;
    for (auto& t : tokens) {
        if (t.type == TokenType::Error) has_error = true;
    }
    EXPECT_TRUE(has_error);
}

// ---- Operators --------------------------------------------------------------

TEST(CQLLexer, SingleCharOperators) {
    auto tokens = tokenize("* , ( ) . =");
    EXPECT_EQ(tokens[0].type, TokenType::Star);
    EXPECT_EQ(tokens[1].type, TokenType::Comma);
    EXPECT_EQ(tokens[2].type, TokenType::Lparen);
    EXPECT_EQ(tokens[3].type, TokenType::Rparen);
    EXPECT_EQ(tokens[4].type, TokenType::Dot);
    EXPECT_EQ(tokens[5].type, TokenType::Eq);
}

TEST(CQLLexer, ComparisonOperators) {
    auto tokens = tokenize("= != < > <= >= <>");
    EXPECT_EQ(tokens[0].type, TokenType::Eq);
    EXPECT_EQ(tokens[1].type, TokenType::Neq);
    EXPECT_EQ(tokens[2].type, TokenType::Lt);
    EXPECT_EQ(tokens[3].type, TokenType::Gt);
    EXPECT_EQ(tokens[4].type, TokenType::Lte);
    EXPECT_EQ(tokens[5].type, TokenType::Gte);
    EXPECT_EQ(tokens[6].type, TokenType::Neq);  // <> is also Neq
}

// ---- Complex expressions ----------------------------------------------------

TEST(CQLLexer, SelectStatement) {
    auto tokens = tokenize("SELECT * FROM nodes WHERE degree > 5");
    ASSERT_GE(tokens.size(), 8u);
    EXPECT_EQ(tokens[0].type, TokenType::Select);
    EXPECT_EQ(tokens[1].type, TokenType::Star);
    EXPECT_EQ(tokens[2].type, TokenType::From);
    EXPECT_EQ(tokens[3].type, TokenType::Nodes);
    EXPECT_EQ(tokens[4].type, TokenType::Where);
    EXPECT_EQ(tokens[5].type, TokenType::Identifier);
    EXPECT_EQ(tokens[5].lexeme, "degree");
    EXPECT_EQ(tokens[6].type, TokenType::Gt);
    EXPECT_EQ(tokens[7].type, TokenType::Integer);
    EXPECT_EQ(tokens[7].lexeme, "5");
}

TEST(CQLLexer, PathfindStatement) {
    auto tokens = tokenize("PATHFIND 0 TO 29");
    EXPECT_EQ(tokens[0].type, TokenType::Pathfind);
    EXPECT_EQ(tokens[1].type, TokenType::Integer);
    EXPECT_EQ(tokens[1].lexeme, "0");
    EXPECT_EQ(tokens[2].type, TokenType::To);
    EXPECT_EQ(tokens[3].type, TokenType::Integer);
    EXPECT_EQ(tokens[3].lexeme, "29");
}

TEST(CQLLexer, FunctionCallSyntax) {
    auto tokens = tokenize("connected_to(42)");
    EXPECT_EQ(tokens[0].type, TokenType::Identifier);
    EXPECT_EQ(tokens[0].lexeme, "connected_to");
    EXPECT_EQ(tokens[1].type, TokenType::Lparen);
    EXPECT_EQ(tokens[2].type, TokenType::Integer);
    EXPECT_EQ(tokens[3].type, TokenType::Rparen);
}

TEST(CQLLexer, NamedArgs) {
    auto tokens = tokenize("PREDICT threshold=0.5 max=100");
    EXPECT_EQ(tokens[0].type, TokenType::Predict);
    EXPECT_EQ(tokens[1].type, TokenType::Identifier);
    EXPECT_EQ(tokens[1].lexeme, "threshold");
    EXPECT_EQ(tokens[2].type, TokenType::Eq);
    EXPECT_EQ(tokens[3].type, TokenType::Float);
    EXPECT_EQ(tokens[4].type, TokenType::Identifier);
    EXPECT_EQ(tokens[4].lexeme, "max");
    EXPECT_EQ(tokens[5].type, TokenType::Eq);
    EXPECT_EQ(tokens[6].type, TokenType::Integer);
}

// ---- Token metadata ---------------------------------------------------------

TEST(CQLLexer, TokenOffsets) {
    auto tokens = tokenize("SELECT * FROM nodes");
    EXPECT_EQ(tokens[0].offset, 0u);   // SELECT at 0
    EXPECT_EQ(tokens[1].offset, 7u);   // * at 7
    EXPECT_EQ(tokens[2].offset, 9u);   // FROM at 9
    EXPECT_EQ(tokens[3].offset, 14u);  // nodes at 14
}

TEST(CQLLexer, TokenTypeNameCoverage) {
    EXPECT_EQ(token_type_name(TokenType::Select), "SELECT");
    EXPECT_EQ(token_type_name(TokenType::Integer), "INTEGER");
    EXPECT_EQ(token_type_name(TokenType::Error), "ERROR");
    EXPECT_EQ(token_type_name(TokenType::End), "END");
}

// ---- Error handling ---------------------------------------------------------

TEST(CQLLexer, InvalidCharacter) {
    auto tokens = tokenize("SELECT @ FROM");
    bool has_error = false;
    for (auto& t : tokens) {
        if (t.type == TokenType::Error) has_error = true;
    }
    EXPECT_TRUE(has_error);
}

// ---- Incremental lexing via Lexer class -------------------------------------

TEST(CQLLexer, IncrementalLexer) {
    Lexer lex("SELECT *");
    auto t1 = lex.next_token();
    EXPECT_EQ(t1.type, TokenType::Select);

    auto t2 = lex.next_token();
    EXPECT_EQ(t2.type, TokenType::Star);

    auto t3 = lex.next_token();
    EXPECT_EQ(t3.type, TokenType::End);
    EXPECT_TRUE(lex.at_end());
}

TEST(CQLLexer, PeekDoesNotAdvance) {
    Lexer lex("STATS");
    auto p = lex.peek();
    EXPECT_EQ(p.type, TokenType::Stats);

    auto t = lex.next_token();
    EXPECT_EQ(t.type, TokenType::Stats);

    auto t2 = lex.next_token();
    EXPECT_EQ(t2.type, TokenType::End);
}
