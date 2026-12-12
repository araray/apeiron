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
    // "max" is a reserved aggregation keyword (T2-15); it still serves
    // as a named-arg name via its lexeme.
    EXPECT_EQ(tokens[4].type, TokenType::Max);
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

// ---- Aggregation / paging / metadata keywords (T2-15) ----------------------

TEST(CQLLexer, AggregationAndPagingKeywords) {
    auto tokens = tokenize(
        "COUNT AVG SUM MIN MAX GROUP BY LIMIT OFFSET CONTAINS FILTER IN DESCRIBE");
    EXPECT_EQ(tokens[0].type,  TokenType::Count);
    EXPECT_EQ(tokens[1].type,  TokenType::Avg);
    EXPECT_EQ(tokens[2].type,  TokenType::Sum);
    EXPECT_EQ(tokens[3].type,  TokenType::Min);
    EXPECT_EQ(tokens[4].type,  TokenType::Max);
    EXPECT_EQ(tokens[5].type,  TokenType::Group);
    EXPECT_EQ(tokens[6].type,  TokenType::By);
    EXPECT_EQ(tokens[7].type,  TokenType::Limit);
    EXPECT_EQ(tokens[8].type,  TokenType::Offset);
    EXPECT_EQ(tokens[9].type,  TokenType::Contains);
    EXPECT_EQ(tokens[10].type, TokenType::Filter);
    EXPECT_EQ(tokens[11].type, TokenType::In);
    EXPECT_EQ(tokens[12].type, TokenType::Describe);
    EXPECT_EQ(tokens[13].type, TokenType::End);
}

TEST(CQLLexer, NewKeywordsCaseInsensitive) {
    auto t1 = tokenize("count");
    EXPECT_EQ(t1[0].type, TokenType::Count);
    auto t2 = tokenize("contains");
    EXPECT_EQ(t2[0].type, TokenType::Contains);
    auto t3 = tokenize("DeScRiBe");
    EXPECT_EQ(t3[0].type, TokenType::Describe);
}

TEST(CQLLexer, BracketTokens) {
    auto tokens = tokenize("[ ]");
    EXPECT_EQ(tokens[0].type, TokenType::Lbracket);
    EXPECT_EQ(tokens[0].lexeme, "[");
    EXPECT_EQ(tokens[1].type, TokenType::Rbracket);
    EXPECT_EQ(tokens[1].lexeme, "]");
    EXPECT_EQ(tokens[2].type, TokenType::End);
}

TEST(CQLLexer, AggregateSelectStatementTokens) {
    auto tokens = tokenize(
        "SELECT COUNT(*), community FROM nodes GROUP BY community "
        "LIMIT 3 OFFSET 1");
    ASSERT_EQ(tokens.size(), 17u);
    EXPECT_EQ(tokens[0].type,  TokenType::Select);
    EXPECT_EQ(tokens[1].type,  TokenType::Count);
    EXPECT_EQ(tokens[2].type,  TokenType::Lparen);
    EXPECT_EQ(tokens[3].type,  TokenType::Star);
    EXPECT_EQ(tokens[4].type,  TokenType::Rparen);
    EXPECT_EQ(tokens[5].type,  TokenType::Comma);
    EXPECT_EQ(tokens[6].type,  TokenType::Identifier);
    EXPECT_EQ(tokens[6].lexeme, "community");
    EXPECT_EQ(tokens[7].type,  TokenType::From);
    EXPECT_EQ(tokens[8].type,  TokenType::Nodes);
    EXPECT_EQ(tokens[9].type,  TokenType::Group);
    EXPECT_EQ(tokens[10].type, TokenType::By);
    EXPECT_EQ(tokens[11].type, TokenType::Identifier);
    EXPECT_EQ(tokens[12].type, TokenType::Limit);
    EXPECT_EQ(tokens[13].type, TokenType::Integer);
    EXPECT_EQ(tokens[13].lexeme, "3");
    EXPECT_EQ(tokens[14].type, TokenType::Offset);
    EXPECT_EQ(tokens[15].type, TokenType::Integer);
    EXPECT_EQ(tokens[15].lexeme, "1");
    EXPECT_EQ(tokens[16].type, TokenType::End);
}

TEST(CQLLexer, MetadataPredicateTokens) {
    auto tokens = tokenize("WHERE metadata[\"year\"] > 2020");
    ASSERT_EQ(tokens.size(), 8u);
    EXPECT_EQ(tokens[0].type, TokenType::Where);
    EXPECT_EQ(tokens[1].type, TokenType::Identifier);
    EXPECT_EQ(tokens[1].lexeme, "metadata");
    EXPECT_EQ(tokens[2].type, TokenType::Lbracket);
    EXPECT_EQ(tokens[3].type, TokenType::String);
    EXPECT_EQ(tokens[3].lexeme, "year");
    EXPECT_EQ(tokens[4].type, TokenType::Rbracket);
    EXPECT_EQ(tokens[5].type, TokenType::Gt);
    EXPECT_EQ(tokens[6].type, TokenType::Integer);
    EXPECT_EQ(tokens[6].lexeme, "2020");
    EXPECT_EQ(tokens[7].type, TokenType::End);
}

TEST(CQLLexer, SearchFilterTokens) {
    auto tokens = tokenize("SEARCH \"ocean\" k=5 FILTER IN community[2]");
    ASSERT_EQ(tokens.size(), 12u);
    EXPECT_EQ(tokens[0].type,  TokenType::Search);
    EXPECT_EQ(tokens[1].type,  TokenType::String);
    EXPECT_EQ(tokens[1].lexeme, "ocean");
    EXPECT_EQ(tokens[2].type,  TokenType::Identifier);
    EXPECT_EQ(tokens[3].type,  TokenType::Eq);
    EXPECT_EQ(tokens[4].type,  TokenType::Integer);
    EXPECT_EQ(tokens[5].type,  TokenType::Filter);
    EXPECT_EQ(tokens[6].type,  TokenType::In);
    EXPECT_EQ(tokens[7].type,  TokenType::Identifier);
    EXPECT_EQ(tokens[7].lexeme, "community");
    EXPECT_EQ(tokens[8].type,  TokenType::Lbracket);
    EXPECT_EQ(tokens[9].type,  TokenType::Integer);
    EXPECT_EQ(tokens[9].lexeme, "2");
    EXPECT_EQ(tokens[10].type, TokenType::Rbracket);
    EXPECT_EQ(tokens[11].type, TokenType::End);
}

TEST(CQLLexer, NewTokenTypeNames) {
    EXPECT_EQ(token_type_name(TokenType::Count), "COUNT");
    EXPECT_EQ(token_type_name(TokenType::Contains), "CONTAINS");
    EXPECT_EQ(token_type_name(TokenType::Describe), "DESCRIBE");
    EXPECT_EQ(token_type_name(TokenType::Lbracket), "LBRACKET");
    EXPECT_EQ(token_type_name(TokenType::Rbracket), "RBRACKET");
}

// ---- T2-15: MATCH / EXPORT / LOAD / DML tokenization ------------------------

TEST(CQLLexer, DmlKeywords) {
    auto tokens = tokenize(
        "MATCH EXPORT INTO LOAD AS MAPPING DIM LINK UNLINK DELETE "
        "INSERT UPDATE SET TAG NOTE WEIGHT TYPE FORMAT NODE VECTOR");
    ASSERT_EQ(tokens.size(), 21u);
    EXPECT_EQ(tokens[0].type,  TokenType::Match);
    EXPECT_EQ(tokens[1].type,  TokenType::Export);
    EXPECT_EQ(tokens[2].type,  TokenType::Into);
    EXPECT_EQ(tokens[3].type,  TokenType::Load);
    EXPECT_EQ(tokens[4].type,  TokenType::As);
    EXPECT_EQ(tokens[5].type,  TokenType::Mapping);
    EXPECT_EQ(tokens[6].type,  TokenType::Dim);
    EXPECT_EQ(tokens[7].type,  TokenType::Link);
    EXPECT_EQ(tokens[8].type,  TokenType::Unlink);
    EXPECT_EQ(tokens[9].type,  TokenType::Delete);
    EXPECT_EQ(tokens[10].type, TokenType::Insert);
    EXPECT_EQ(tokens[11].type, TokenType::Update);
    EXPECT_EQ(tokens[12].type, TokenType::Set);
    EXPECT_EQ(tokens[13].type, TokenType::Tag);
    EXPECT_EQ(tokens[14].type, TokenType::Note);
    EXPECT_EQ(tokens[15].type, TokenType::Weight);
    EXPECT_EQ(tokens[16].type, TokenType::Type);
    EXPECT_EQ(tokens[17].type, TokenType::Format);
    EXPECT_EQ(tokens[18].type, TokenType::Node);
    EXPECT_EQ(tokens[19].type, TokenType::Vector);
    EXPECT_EQ(tokens[20].type, TokenType::End);
}

TEST(CQLLexer, DmlKeywordsCaseInsensitive) {
    EXPECT_EQ(tokenize("match")[0].type, TokenType::Match);
    EXPECT_EQ(tokenize("export")[0].type, TokenType::Export);
    EXPECT_EQ(tokenize("load")[0].type, TokenType::Load);
    EXPECT_EQ(tokenize("link")[0].type, TokenType::Link);
    EXPECT_EQ(tokenize("unlink")[0].type, TokenType::Unlink);
    EXPECT_EQ(tokenize("delete")[0].type, TokenType::Delete);
    EXPECT_EQ(tokenize("insert")[0].type, TokenType::Insert);
    EXPECT_EQ(tokenize("update")[0].type, TokenType::Update);
    EXPECT_EQ(tokenize("InSeRt")[0].type, TokenType::Insert);
}

TEST(CQLLexer, ArrowDashColonTokens) {
    // '-' is the MATCH dash only when directly followed by '[' or '(';
    // "->" is always the arrow.
    auto tokens = tokenize("a -> -[b] :");
    ASSERT_EQ(tokens.size(), 8u);
    EXPECT_EQ(tokens[1].type, TokenType::Arrow);
    EXPECT_EQ(tokens[1].lexeme, "->");
    EXPECT_EQ(tokens[2].type, TokenType::Dash);
    EXPECT_EQ(tokens[2].lexeme, "-");
    EXPECT_EQ(tokens[3].type, TokenType::Lbracket);
    EXPECT_EQ(tokens[5].type, TokenType::Rbracket);
    EXPECT_EQ(tokens[6].type, TokenType::Colon);
    EXPECT_EQ(tokens[6].lexeme, ":");
    EXPECT_EQ(tokens[7].type, TokenType::End);
}

TEST(CQLLexer, MatchStatementTokens) {
    auto tokens = tokenize(
        "MATCH (a)-[e:Hallucinated]->(b) WHERE has_edge(a, b) LIMIT 5");
    ASSERT_EQ(tokens.size(), 24u);
    EXPECT_EQ(tokens[0].type,  TokenType::Match);
    EXPECT_EQ(tokens[1].type,  TokenType::Lparen);
    EXPECT_EQ(tokens[2].type,  TokenType::Identifier);
    EXPECT_EQ(tokens[2].lexeme, "a");
    EXPECT_EQ(tokens[3].type,  TokenType::Rparen);
    EXPECT_EQ(tokens[4].type,  TokenType::Dash);
    EXPECT_EQ(tokens[5].type,  TokenType::Lbracket);
    EXPECT_EQ(tokens[6].type,  TokenType::Identifier);
    EXPECT_EQ(tokens[6].lexeme, "e");
    EXPECT_EQ(tokens[7].type,  TokenType::Colon);
    EXPECT_EQ(tokens[8].type,  TokenType::Identifier);
    EXPECT_EQ(tokens[8].lexeme, "Hallucinated");
    EXPECT_EQ(tokens[9].type,  TokenType::Rbracket);
    EXPECT_EQ(tokens[10].type, TokenType::Arrow);
    EXPECT_EQ(tokens[11].type, TokenType::Lparen);
    EXPECT_EQ(tokens[12].type, TokenType::Identifier);
    EXPECT_EQ(tokens[12].lexeme, "b");
    EXPECT_EQ(tokens[13].type, TokenType::Rparen);
    EXPECT_EQ(tokens[14].type, TokenType::Where);
    EXPECT_EQ(tokens[15].type, TokenType::Identifier);
    EXPECT_EQ(tokens[15].lexeme, "has_edge");
    EXPECT_EQ(tokens[18].type, TokenType::Comma);
    EXPECT_EQ(tokens[22].type, TokenType::Integer);
    EXPECT_EQ(tokens[22].lexeme, "5");
    EXPECT_EQ(tokens[23].type, TokenType::End);
}

TEST(CQLLexer, MinusRulesKeepNegativeAndErrorSemantics) {
    // '-' before a digit still lexes as a negative literal...
    auto t1 = tokenize("-1");
    EXPECT_EQ(t1[0].type, TokenType::Integer);
    EXPECT_EQ(t1[0].lexeme, "-1");

    // ...'-x' and 'a - 5' (minus before neither digit, '[', '(' nor '>')
    // still produce an Error token...
    auto t2 = tokenize("-x");
    EXPECT_EQ(t2[0].type, TokenType::Error);

    auto t3 = tokenize("a - 5");
    bool has_error = false;
    for (auto& t : t3) {
        if (t.type == TokenType::Error) has_error = true;
    }
    EXPECT_TRUE(has_error);

    // ...and '-[' / '-(' are the MATCH dash while '->' is the arrow.
    auto t4 = tokenize("a -[e]");
    EXPECT_EQ(t4[1].type, TokenType::Dash);
    auto t5 = tokenize("a ->(b)");
    EXPECT_EQ(t5[1].type, TokenType::Arrow);
}

TEST(CQLLexer, DmlTokenTypeNames) {
    EXPECT_EQ(token_type_name(TokenType::Match), "MATCH");
    EXPECT_EQ(token_type_name(TokenType::Into), "INTO");
    EXPECT_EQ(token_type_name(TokenType::Load), "LOAD");
    EXPECT_EQ(token_type_name(TokenType::Vector), "VECTOR");
    EXPECT_EQ(token_type_name(TokenType::Colon), "COLON");
    EXPECT_EQ(token_type_name(TokenType::Arrow), "ARROW");
    EXPECT_EQ(token_type_name(TokenType::Dash), "DASH");
}

// ---- T3: viz keywords (SNAPSHOT / SUBGRAPH / LAYOUT) ------------------------

TEST(CQLLexer, VizKeywords) {
    auto tokens = tokenize(
        "SNAPSHOT SUBGRAPH LAYOUT DEPTH ALGORITHM ITERATIONS THETA "
        "PERSISTENCE");
    ASSERT_EQ(tokens.size(), 9u);
    EXPECT_EQ(tokens[0].type, TokenType::Snapshot);
    EXPECT_EQ(tokens[1].type, TokenType::Subgraph);
    EXPECT_EQ(tokens[2].type, TokenType::Layout);
    EXPECT_EQ(tokens[3].type, TokenType::Depth);
    EXPECT_EQ(tokens[4].type, TokenType::Algorithm);
    EXPECT_EQ(tokens[5].type, TokenType::Iterations);
    EXPECT_EQ(tokens[6].type, TokenType::Theta);
    EXPECT_EQ(tokens[7].type, TokenType::Persistence);
    EXPECT_EQ(tokens[8].type, TokenType::End);
}

TEST(CQLLexer, VizKeywordsCaseInsensitive) {
    EXPECT_EQ(tokenize("snapshot")[0].type, TokenType::Snapshot);
    EXPECT_EQ(tokenize("subgraph")[0].type, TokenType::Subgraph);
    EXPECT_EQ(tokenize("layout")[0].type, TokenType::Layout);
    EXPECT_EQ(tokenize("SuBgraph")[0].type, TokenType::Subgraph);
    EXPECT_EQ(tokenize("LaYoUt")[0].type, TokenType::Layout);
    EXPECT_EQ(tokenize("iterations")[0].type, TokenType::Iterations);
}

TEST(CQLLexer, VizKeywordLexemesPreserved) {
    // The lexeme keeps the user's spelling (parsers normalize case).
    auto tokens = tokenize("Subgraph");
    EXPECT_EQ(tokens[0].type, TokenType::Subgraph);
    EXPECT_EQ(tokens[0].lexeme, "Subgraph");
}

TEST(CQLLexer, SnapshotExportStatementTokens) {
    auto tokens = tokenize(
        "EXPORT SNAPSHOT INTO \"vis.aprn-snap\" format=json "
        "layout=false persistence=true mapper=true");
    // EXPORT SNAPSHOT INTO STRING format EQ STRING layout EQ false ...
    ASSERT_GE(tokens.size(), 17u);
    EXPECT_EQ(tokens[0].type, TokenType::Export);
    EXPECT_EQ(tokens[1].type, TokenType::Snapshot);
    EXPECT_EQ(tokens[2].type, TokenType::Into);
    EXPECT_EQ(tokens[3].type, TokenType::String);
    EXPECT_EQ(tokens[3].lexeme, "vis.aprn-snap");
    // format= is a keyword-named argument; the value stays a string.
    EXPECT_EQ(tokens[4].type, TokenType::Format);
    EXPECT_EQ(tokens[4].lexeme, "format");
    EXPECT_EQ(tokens[5].type, TokenType::Eq);
    EXPECT_EQ(tokens[6].type, TokenType::Identifier);
    EXPECT_EQ(tokens[6].lexeme, "json");
    EXPECT_EQ(tokens[7].type, TokenType::Layout);
    EXPECT_EQ(tokens[7].lexeme, "layout");
    EXPECT_EQ(tokens[8].type, TokenType::Eq);
    EXPECT_EQ(tokens[9].type, TokenType::Identifier);
    EXPECT_EQ(tokens[9].lexeme, "false");
    EXPECT_EQ(tokens[10].type, TokenType::Persistence);
    EXPECT_EQ(tokens[11].type, TokenType::Eq);
    EXPECT_EQ(tokens[12].type, TokenType::Identifier);
    EXPECT_EQ(tokens[13].type, TokenType::Mapper);
    EXPECT_EQ(tokens[14].type, TokenType::Eq);
    EXPECT_EQ(tokens[15].type, TokenType::Identifier);
    EXPECT_EQ(tokens[tokens.size() - 1].type, TokenType::End);
}

TEST(CQLLexer, SubgraphLayoutStatementTokens) {
    auto tokens = tokenize("SUBGRAPH 4 depth=2");
    ASSERT_EQ(tokens.size(), 6u);
    EXPECT_EQ(tokens[0].type, TokenType::Subgraph);
    EXPECT_EQ(tokens[1].type, TokenType::Integer);
    EXPECT_EQ(tokens[1].lexeme, "4");
    EXPECT_EQ(tokens[2].type, TokenType::Depth);
    EXPECT_EQ(tokens[3].type, TokenType::Eq);
    EXPECT_EQ(tokens[4].type, TokenType::Integer);
    EXPECT_EQ(tokens[4].lexeme, "2");
    EXPECT_EQ(tokens[5].type, TokenType::End);

    auto tokens2 = tokenize("LAYOUT algorithm=bh iterations=50 theta=0.6");
    ASSERT_EQ(tokens2.size(), 11u);
    EXPECT_EQ(tokens2[0].type, TokenType::Layout);
    EXPECT_EQ(tokens2[1].type, TokenType::Algorithm);
    EXPECT_EQ(tokens2[2].type, TokenType::Eq);
    EXPECT_EQ(tokens2[3].type, TokenType::Identifier);
    EXPECT_EQ(tokens2[3].lexeme, "bh");
    EXPECT_EQ(tokens2[4].type, TokenType::Iterations);
    EXPECT_EQ(tokens2[5].type, TokenType::Eq);
    EXPECT_EQ(tokens2[6].type, TokenType::Integer);
    EXPECT_EQ(tokens2[7].type, TokenType::Theta);
    EXPECT_EQ(tokens2[8].type, TokenType::Eq);
    EXPECT_EQ(tokens2[9].type, TokenType::Float);
    EXPECT_EQ(tokens2[9].lexeme, "0.6");
    EXPECT_EQ(tokens2[10].type, TokenType::End);
}

TEST(CQLLexer, VizKeywordsStillNameUsable) {
    // New keywords must lex as names too (is_keyword): the field/argument
    // leniency rule of T2-15 keeps holding for the viz words.
    auto t = tokenize("SELECT * FROM nodes WHERE depth > 2");
    EXPECT_EQ(t[5].type, TokenType::Depth);
    EXPECT_TRUE(t[5].is_keyword());
    auto t2 = tokenize("SELECT layout, theta FROM nodes");
    EXPECT_EQ(t2[1].type, TokenType::Layout);
    EXPECT_EQ(t2[3].type, TokenType::Theta);
}

TEST(CQLLexer, VizTokenTypeNames) {
    EXPECT_EQ(token_type_name(TokenType::Snapshot), "SNAPSHOT");
    EXPECT_EQ(token_type_name(TokenType::Subgraph), "SUBGRAPH");
    EXPECT_EQ(token_type_name(TokenType::Layout), "LAYOUT");
    EXPECT_EQ(token_type_name(TokenType::Depth), "DEPTH");
    EXPECT_EQ(token_type_name(TokenType::Algorithm), "ALGORITHM");
    EXPECT_EQ(token_type_name(TokenType::Iterations), "ITERATIONS");
    EXPECT_EQ(token_type_name(TokenType::Theta), "THETA");
    EXPECT_EQ(token_type_name(TokenType::Persistence), "PERSISTENCE");
}
