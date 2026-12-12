// tests/test_cql_parser.cpp
// ============================================================================
// Apeiron — CQL Parser Tests
// ============================================================================

#include "apeiron/query/AST.hpp"
#include "apeiron/query/Parser.hpp"

#include <gtest/gtest.h>

using namespace apeiron::query;

// ---- Helper: parse and assert success --------------------------------------

static Statement parse_ok(const char* input) {
    auto result = parse(input);
    EXPECT_TRUE(result.has_value()) << "Parse failed: "
        << (result.has_value() ? "" : result.error().format());
    return std::move(*result);
}

// ---- Simple commands --------------------------------------------------------

TEST(CQLParser, Stats) {
    auto stmt = parse_ok("STATS");
    EXPECT_TRUE(std::holds_alternative<StatsStmt>(stmt));
}

TEST(CQLParser, Help) {
    auto stmt = parse_ok("HELP");
    EXPECT_TRUE(std::holds_alternative<HelpStmt>(stmt));
}

TEST(CQLParser, StatsCaseInsensitive) {
    auto stmt = parse_ok("stats");
    EXPECT_TRUE(std::holds_alternative<StatsStmt>(stmt));
}

// ---- SELECT -----------------------------------------------------------------

TEST(CQLParser, SelectStarFromNodes) {
    auto stmt = parse_ok("SELECT * FROM nodes");
    ASSERT_TRUE(std::holds_alternative<SelectStmt>(stmt));
    auto& sel = std::get<SelectStmt>(stmt);
    EXPECT_EQ(sel.target, SelectTarget::All);
    EXPECT_EQ(sel.source, SelectSource::Nodes);
    EXPECT_EQ(sel.where, nullptr);
}

TEST(CQLParser, SelectNodesFromGraph) {
    auto stmt = parse_ok("SELECT nodes FROM graph");
    auto& sel = std::get<SelectStmt>(stmt);
    EXPECT_EQ(sel.target, SelectTarget::Nodes);
    EXPECT_EQ(sel.source, SelectSource::Graph);
}

TEST(CQLParser, SelectEdgesFromEdges) {
    auto stmt = parse_ok("SELECT edges FROM edges");
    auto& sel = std::get<SelectStmt>(stmt);
    EXPECT_EQ(sel.target, SelectTarget::Edges);
    EXPECT_EQ(sel.source, SelectSource::Edges);
}

TEST(CQLParser, SelectClustersFromClusters) {
    auto stmt = parse_ok("SELECT clusters FROM clusters");
    auto& sel = std::get<SelectStmt>(stmt);
    EXPECT_EQ(sel.target, SelectTarget::Clusters);
    EXPECT_EQ(sel.source, SelectSource::Clusters);
}

// ---- SELECT with WHERE conditions -------------------------------------------

TEST(CQLParser, SelectWhereSimpleComparison) {
    auto stmt = parse_ok("SELECT * FROM nodes WHERE degree > 5");
    auto& sel = std::get<SelectStmt>(stmt);
    ASSERT_NE(sel.where, nullptr);

    auto* cmp = std::get_if<Comparison>(&sel.where->node);
    ASSERT_NE(cmp, nullptr);
    EXPECT_EQ(cmp->field, "degree");
    EXPECT_EQ(cmp->op, CompOp::Gt);
    ASSERT_TRUE(std::holds_alternative<int64_t>(cmp->value));
    EXPECT_EQ(std::get<int64_t>(cmp->value), 5);
}

TEST(CQLParser, SelectWhereEquality) {
    auto stmt = parse_ok("SELECT * FROM nodes WHERE community = 2");
    auto& sel = std::get<SelectStmt>(stmt);
    auto* cmp = std::get_if<Comparison>(&sel.where->node);
    ASSERT_NE(cmp, nullptr);
    EXPECT_EQ(cmp->field, "community");
    EXPECT_EQ(cmp->op, CompOp::Eq);
    EXPECT_EQ(std::get<int64_t>(cmp->value), 2);
}

TEST(CQLParser, SelectWhereFloat) {
    auto stmt = parse_ok("SELECT * FROM edges WHERE weight >= 0.5");
    auto& sel = std::get<SelectStmt>(stmt);
    auto* cmp = std::get_if<Comparison>(&sel.where->node);
    ASSERT_NE(cmp, nullptr);
    EXPECT_EQ(cmp->field, "weight");
    EXPECT_EQ(cmp->op, CompOp::Gte);
    ASSERT_TRUE(std::holds_alternative<double>(cmp->value));
    EXPECT_DOUBLE_EQ(std::get<double>(cmp->value), 0.5);
}

TEST(CQLParser, SelectWhereStringValue) {
    auto stmt = parse_ok("SELECT * FROM edges WHERE type = \"Hallucinated\"");
    auto& sel = std::get<SelectStmt>(stmt);
    auto* cmp = std::get_if<Comparison>(&sel.where->node);
    ASSERT_NE(cmp, nullptr);
    EXPECT_EQ(cmp->field, "type");
    EXPECT_EQ(std::get<std::string>(cmp->value), "Hallucinated");
}

// ---- Boolean combinators ----------------------------------------------------

TEST(CQLParser, SelectWhereAnd) {
    auto stmt = parse_ok("SELECT * FROM nodes WHERE degree > 3 AND community = 1");
    auto& sel = std::get<SelectStmt>(stmt);
    ASSERT_NE(sel.where, nullptr);

    auto* bop = std::get_if<BoolOp>(&sel.where->node);
    ASSERT_NE(bop, nullptr);
    EXPECT_EQ(bop->op, BoolOpType::And);

    auto* left = std::get_if<Comparison>(&bop->left->node);
    ASSERT_NE(left, nullptr);
    EXPECT_EQ(left->field, "degree");

    auto* right = std::get_if<Comparison>(&bop->right->node);
    ASSERT_NE(right, nullptr);
    EXPECT_EQ(right->field, "community");
}

TEST(CQLParser, SelectWhereOr) {
    auto stmt = parse_ok("SELECT * FROM nodes WHERE degree < 2 OR degree > 10");
    auto& sel = std::get<SelectStmt>(stmt);
    auto* bop = std::get_if<BoolOp>(&sel.where->node);
    ASSERT_NE(bop, nullptr);
    EXPECT_EQ(bop->op, BoolOpType::Or);
}

TEST(CQLParser, SelectWhereNot) {
    auto stmt = parse_ok("SELECT * FROM nodes WHERE NOT degree = 0");
    auto& sel = std::get<SelectStmt>(stmt);
    auto* nop = std::get_if<NotOp>(&sel.where->node);
    ASSERT_NE(nop, nullptr);

    auto* inner = std::get_if<Comparison>(&nop->operand->node);
    ASSERT_NE(inner, nullptr);
    EXPECT_EQ(inner->field, "degree");
}

TEST(CQLParser, SelectWhereParens) {
    auto stmt = parse_ok("SELECT * FROM nodes WHERE (degree > 3 OR degree < 1) AND community = 0");
    auto& sel = std::get<SelectStmt>(stmt);
    auto* bop = std::get_if<BoolOp>(&sel.where->node);
    ASSERT_NE(bop, nullptr);
    EXPECT_EQ(bop->op, BoolOpType::And);

    // Left should be an OR
    auto* left_or = std::get_if<BoolOp>(&bop->left->node);
    ASSERT_NE(left_or, nullptr);
    EXPECT_EQ(left_or->op, BoolOpType::Or);
}

// ---- Function predicates ----------------------------------------------------

TEST(CQLParser, SelectWhereFunctionPred) {
    auto stmt = parse_ok("SELECT * FROM nodes WHERE connected_to(42)");
    auto& sel = std::get<SelectStmt>(stmt);
    auto* fp = std::get_if<FunctionPred>(&sel.where->node);
    ASSERT_NE(fp, nullptr);
    EXPECT_EQ(fp->name, "connected_to");
    ASSERT_EQ(fp->args.size(), 1u);
    EXPECT_EQ(std::get<int64_t>(fp->args[0]), 42);
}

TEST(CQLParser, SelectWhereFunctionMultiArgs) {
    auto stmt = parse_ok("SELECT * FROM nodes WHERE has_type(\"Hallucinated\")");
    auto& sel = std::get<SelectStmt>(stmt);
    auto* fp = std::get_if<FunctionPred>(&sel.where->node);
    ASSERT_NE(fp, nullptr);
    EXPECT_EQ(fp->name, "has_type");
    ASSERT_EQ(fp->args.size(), 1u);
    EXPECT_EQ(std::get<std::string>(fp->args[0]), "Hallucinated");
}

// ---- PREDICT ----------------------------------------------------------------

TEST(CQLParser, PredictNoArgs) {
    auto stmt = parse_ok("PREDICT");
    ASSERT_TRUE(std::holds_alternative<PredictStmt>(stmt));
    auto& ps = std::get<PredictStmt>(stmt);
    EXPECT_TRUE(ps.params.empty());
}

TEST(CQLParser, PredictWithArgs) {
    auto stmt = parse_ok("PREDICT threshold=0.5 max=100");
    auto& ps = std::get<PredictStmt>(stmt);
    ASSERT_EQ(ps.params.size(), 2u);
    EXPECT_EQ(ps.params[0].name, "threshold");
    EXPECT_DOUBLE_EQ(std::get<double>(ps.params[0].value), 0.5);
    EXPECT_EQ(ps.params[1].name, "max");
    EXPECT_EQ(std::get<int64_t>(ps.params[1].value), 100);
}

// ---- PATHFIND ---------------------------------------------------------------

TEST(CQLParser, PathfindBasic) {
    auto stmt = parse_ok("PATHFIND 0 TO 29");
    ASSERT_TRUE(std::holds_alternative<PathfindStmt>(stmt));
    auto& pf = std::get<PathfindStmt>(stmt);
    EXPECT_EQ(pf.source, 0u);
    EXPECT_EQ(pf.target, 29u);
}

TEST(CQLParser, PathfindWithArgs) {
    auto stmt = parse_ok("PATHFIND 5 TO 10 iterations=200 decay=0.3");
    auto& pf = std::get<PathfindStmt>(stmt);
    EXPECT_EQ(pf.source, 5u);
    EXPECT_EQ(pf.target, 10u);
    ASSERT_EQ(pf.params.size(), 2u);
    EXPECT_EQ(pf.params[0].name, "iterations");
    EXPECT_EQ(pf.params[1].name, "decay");
}

// ---- NEAREST ----------------------------------------------------------------

TEST(CQLParser, NearestBasic) {
    auto stmt = parse_ok("NEAREST 42");
    ASSERT_TRUE(std::holds_alternative<NearestStmt>(stmt));
    auto& ns = std::get<NearestStmt>(stmt);
    EXPECT_EQ(ns.node_id, 42u);
    EXPECT_EQ(ns.k, 5u);  // default (spec §9.3)
}

TEST(CQLParser, NearestWithK) {
    auto stmt = parse_ok("NEAREST 42 k=5");
    auto& ns = std::get<NearestStmt>(stmt);
    EXPECT_EQ(ns.node_id, 42u);
    EXPECT_EQ(ns.k, 5u);
}

// ---- MAPPER -----------------------------------------------------------------

TEST(CQLParser, MapperNoArgs) {
    auto stmt = parse_ok("MAPPER");
    ASSERT_TRUE(std::holds_alternative<MapperStmt>(stmt));
}

TEST(CQLParser, MapperWithArgs) {
    auto stmt = parse_ok("MAPPER intervals=20 overlap=0.4");
    auto& ms = std::get<MapperStmt>(stmt);
    ASSERT_EQ(ms.params.size(), 2u);
    EXPECT_EQ(ms.params[0].name, "intervals");
    EXPECT_EQ(ms.params[1].name, "overlap");
    EXPECT_EQ(ms.lens, "degree");  // default
}

TEST(CQLParser, MapperLensArg) {
    auto stmt = parse_ok("MAPPER lens=eccentricity intervals=5");
    auto& ms = std::get<MapperStmt>(stmt);
    EXPECT_EQ(ms.lens, "eccentricity");

    auto stmt2 = parse_ok("MAPPER lens=\"density\"");
    EXPECT_EQ(std::get<MapperStmt>(stmt2).lens, "density");
}

// ---- Negative number literals -----------------------------------------------

TEST(CQLParser, NegativeIntLiteral) {
    auto stmt = parse_ok("HOMOLOGY threshold=-1");
    auto& hs = std::get<HomologyStmt>(stmt);
    ASSERT_EQ(hs.params.size(), 1u);
    EXPECT_EQ(hs.params[0].name, "threshold");
    ASSERT_TRUE(std::holds_alternative<int64_t>(hs.params[0].value));
    EXPECT_EQ(std::get<int64_t>(hs.params[0].value), -1);
}

TEST(CQLParser, NegativeFloatLiteral) {
    auto stmt = parse_ok("PATHFIND 1 TO 2 decay=-0.5");
    auto& pf = std::get<PathfindStmt>(stmt);
    ASSERT_EQ(pf.params.size(), 1u);
    EXPECT_EQ(pf.params[0].name, "decay");
    ASSERT_TRUE(std::holds_alternative<double>(pf.params[0].value));
    EXPECT_DOUBLE_EQ(std::get<double>(pf.params[0].value), -0.5);
}

// ---- Error handling ---------------------------------------------------------

TEST(CQLParser, EmptyInput) {
    auto result = parse("");
    EXPECT_FALSE(result.has_value());
    EXPECT_NE(result.error().message.find("empty"), std::string::npos);
}

TEST(CQLParser, InvalidCommand) {
    auto result = parse("FOOBAR");
    EXPECT_FALSE(result.has_value());
}

TEST(CQLParser, MissingFrom) {
    auto result = parse("SELECT *");
    EXPECT_FALSE(result.has_value());
    EXPECT_NE(result.error().message.find("FROM"), std::string::npos);
}

TEST(CQLParser, MissingTarget) {
    auto result = parse("SELECT FROM nodes");
    EXPECT_FALSE(result.has_value());
}

TEST(CQLParser, PathfindMissingTo) {
    auto result = parse("PATHFIND 0");
    EXPECT_FALSE(result.has_value());
    EXPECT_NE(result.error().message.find("TO"), std::string::npos);
}

// ---- AST dump ---------------------------------------------------------------

TEST(CQLParser, DumpAst) {
    auto stmt = parse_ok("SELECT * FROM nodes WHERE degree > 5");
    std::string dump = dump_ast(stmt);
    EXPECT_NE(dump.find("SELECT"), std::string::npos);
    EXPECT_NE(dump.find("degree"), std::string::npos);
}

TEST(CQLParser, DumpAstPathfind) {
    auto stmt = parse_ok("PATHFIND 0 TO 29");
    std::string dump = dump_ast(stmt);
    EXPECT_NE(dump.find("PATHFIND"), std::string::npos);
    EXPECT_NE(dump.find("0"), std::string::npos);
    EXPECT_NE(dump.find("29"), std::string::npos);
}

// ---- Condition clone --------------------------------------------------------

TEST(CQLParser, ConditionClone) {
    auto stmt = parse_ok("SELECT * FROM nodes WHERE degree > 5 AND community = 1");
    auto& sel = std::get<SelectStmt>(stmt);
    ASSERT_NE(sel.where, nullptr);

    auto clone = sel.where->clone();
    ASSERT_NE(clone, nullptr);

    // Verify the clone is independent
    auto* orig_bop = std::get_if<BoolOp>(&sel.where->node);
    auto* clone_bop = std::get_if<BoolOp>(&clone->node);
    ASSERT_NE(orig_bop, nullptr);
    ASSERT_NE(clone_bop, nullptr);
    EXPECT_EQ(orig_bop->op, clone_bop->op);
}

// ---- SELECT aggregates / GROUP BY / LIMIT (T2-15) ---------------------------

TEST(CQLParser, SelectCountStar) {
    auto stmt = parse_ok("SELECT COUNT(*) FROM nodes");
    auto& sel = std::get<SelectStmt>(stmt);
    ASSERT_EQ(sel.items.size(), 1u);
    EXPECT_EQ(sel.items[0].kind, SelectItem::Kind::Count);
    EXPECT_EQ(sel.items[0].field, "");
    EXPECT_TRUE(sel.has_aggregates());
    EXPECT_EQ(sel.source, SelectSource::Nodes);
    EXPECT_EQ(sel.group_by, "");
    EXPECT_EQ(sel.limit, 0u);
    EXPECT_EQ(sel.offset, 0u);
}

TEST(CQLParser, SelectCountFieldWithGroupBy) {
    auto stmt = parse_ok(
        "SELECT COUNT(*), community FROM nodes GROUP BY community");
    auto& sel = std::get<SelectStmt>(stmt);
    ASSERT_EQ(sel.items.size(), 2u);
    EXPECT_EQ(sel.items[0].kind, SelectItem::Kind::Count);
    EXPECT_EQ(sel.items[1].kind, SelectItem::Kind::Field);
    EXPECT_EQ(sel.items[1].field, "community");
    EXPECT_EQ(sel.group_by, "community");
}

TEST(CQLParser, SelectAggregateFunctions) {
    struct Case { const char* q; SelectItem::Kind kind; const char* field; };
    const Case cases[] = {
        {"SELECT AVG(weight) FROM edges",   SelectItem::Kind::Avg,   "weight"},
        {"SELECT SUM(degree) FROM nodes",   SelectItem::Kind::Sum,   "degree"},
        {"SELECT MIN(weight) FROM edges",   SelectItem::Kind::Min,   "weight"},
        {"SELECT MAX(weight) FROM edges",   SelectItem::Kind::Max,   "weight"},
        {"SELECT COUNT(degree) FROM nodes", SelectItem::Kind::Count, "degree"},
    };
    for (const auto& c : cases) {
        auto stmt = parse_ok(c.q);
        auto& sel = std::get<SelectStmt>(stmt);
        ASSERT_EQ(sel.items.size(), 1u);
        EXPECT_EQ(sel.items[0].kind, c.kind);
        EXPECT_EQ(sel.items[0].field, c.field);
        EXPECT_TRUE(sel.has_aggregates());
    }
}

TEST(CQLParser, StarOnlyValidArgumentToCount) {
    auto result = parse("SELECT AVG(*) FROM edges");
    EXPECT_FALSE(result.has_value());
    EXPECT_NE(result.error().message.find("COUNT"), std::string::npos);
}

TEST(CQLParser, SelectLimitOffset) {
    auto stmt = parse_ok("SELECT * FROM nodes LIMIT 3 OFFSET 1");
    auto& sel = std::get<SelectStmt>(stmt);
    EXPECT_EQ(sel.limit, 3u);
    EXPECT_EQ(sel.offset, 1u);

    auto stmt2 = parse_ok("SELECT * FROM nodes LIMIT 5");
    auto& sel2 = std::get<SelectStmt>(stmt2);
    EXPECT_EQ(sel2.limit, 5u);
    EXPECT_EQ(sel2.offset, 0u);
}

TEST(CQLParser, OffsetRequiresLimit) {
    auto result = parse("SELECT * FROM nodes OFFSET 1");
    EXPECT_FALSE(result.has_value());
    EXPECT_NE(result.error().message.find("LIMIT"), std::string::npos);
}

TEST(CQLParser, NegativeLimitRejected) {
    auto result = parse("SELECT * FROM nodes LIMIT -3");
    EXPECT_FALSE(result.has_value());
    EXPECT_NE(result.error().message.find("non-negative"), std::string::npos);
}

TEST(CQLParser, FieldWithoutGroupByRejected) {
    auto result = parse("SELECT community FROM nodes");
    EXPECT_FALSE(result.has_value());
    EXPECT_NE(result.error().message.find("GROUP BY"), std::string::npos);
}

TEST(CQLParser, FieldMustMatchGroupByKey) {
    auto result = parse("SELECT community, COUNT(*) FROM nodes GROUP BY degree");
    EXPECT_FALSE(result.has_value());
    EXPECT_NE(result.error().message.find("GROUP BY key"), std::string::npos);
}

TEST(CQLParser, StarMixedWithItemsRejected) {
    auto result = parse("SELECT *, community FROM nodes");
    EXPECT_FALSE(result.has_value());
    EXPECT_NE(result.error().message.find("cannot be combined"), std::string::npos);
}

TEST(CQLParser, StarWithGroupByRejected) {
    auto result = parse("SELECT * FROM nodes GROUP BY community");
    EXPECT_FALSE(result.has_value());
    EXPECT_NE(result.error().message.find("GROUP BY"), std::string::npos);
}

// ---- CONTAINS operator (T2-15) ----------------------------------------------

TEST(CQLParser, ContainsOperator) {
    auto stmt = parse_ok("SELECT * FROM nodes WHERE text CONTAINS \"ice\"");
    auto& sel = std::get<SelectStmt>(stmt);
    auto* cmp = std::get_if<Comparison>(&sel.where->node);
    ASSERT_NE(cmp, nullptr);
    EXPECT_EQ(cmp->field, "text");
    EXPECT_EQ(cmp->metadata_key, "");
    EXPECT_EQ(cmp->op, CompOp::Contains);
    EXPECT_EQ(std::get<std::string>(cmp->value), "ice");
}

TEST(CQLParser, ContainsOnEdgeField) {
    auto stmt = parse_ok("SELECT * FROM edges WHERE type CONTAINS \"hallu\"");
    auto& sel = std::get<SelectStmt>(stmt);
    auto* cmp = std::get_if<Comparison>(&sel.where->node);
    ASSERT_NE(cmp, nullptr);
    EXPECT_EQ(cmp->field, "type");
    EXPECT_EQ(cmp->op, CompOp::Contains);
}

// ---- Metadata predicates (T2-15) --------------------------------------------

TEST(CQLParser, MetadataBracketPredicate) {
    auto stmt = parse_ok("SELECT * FROM nodes WHERE metadata[\"year\"] > 2020");
    auto& sel = std::get<SelectStmt>(stmt);
    auto* cmp = std::get_if<Comparison>(&sel.where->node);
    ASSERT_NE(cmp, nullptr);
    EXPECT_EQ(cmp->field, "");
    EXPECT_EQ(cmp->metadata_key, "year");
    EXPECT_EQ(cmp->op, CompOp::Gt);
    ASSERT_TRUE(std::holds_alternative<int64_t>(cmp->value));
    EXPECT_EQ(std::get<int64_t>(cmp->value), 2020);
}

TEST(CQLParser, MetadataDottedPredicate) {
    auto stmt = parse_ok("SELECT * FROM nodes WHERE metadata.year = 2019");
    auto& sel = std::get<SelectStmt>(stmt);
    auto* cmp = std::get_if<Comparison>(&sel.where->node);
    ASSERT_NE(cmp, nullptr);
    EXPECT_EQ(cmp->metadata_key, "year");
    EXPECT_EQ(cmp->op, CompOp::Eq);
}

TEST(CQLParser, MetadataContainsPredicate) {
    auto stmt = parse_ok(
        "SELECT * FROM nodes WHERE metadata[\"author\"] CONTAINS \"grace\"");
    auto& sel = std::get<SelectStmt>(stmt);
    auto* cmp = std::get_if<Comparison>(&sel.where->node);
    ASSERT_NE(cmp, nullptr);
    EXPECT_EQ(cmp->metadata_key, "author");
    EXPECT_EQ(cmp->op, CompOp::Contains);
}

TEST(CQLParser, MetadataMissingOperator) {
    auto result = parse("SELECT * FROM nodes WHERE metadata[\"year\"]");
    EXPECT_FALSE(result.has_value());
    EXPECT_NE(result.error().message.find("comparison operator"),
              std::string::npos);
}

// ---- SEARCH FILTER IN community (T2-15) -------------------------------------

TEST(CQLParser, SearchFilterInCommunity) {
    auto stmt = parse_ok("SEARCH \"ocean\" k=5 FILTER IN community[2]");
    auto& ss = std::get<SearchStmt>(stmt);
    EXPECT_EQ(ss.query_text, "ocean");
    EXPECT_EQ(ss.k, 5u);
    EXPECT_TRUE(ss.has_community_filter);
    EXPECT_EQ(ss.community_label, 2u);
}

TEST(CQLParser, SearchFilterWithoutK) {
    auto stmt = parse_ok("SEARCH \"ocean\" FILTER IN community[1]");
    auto& ss = std::get<SearchStmt>(stmt);
    EXPECT_EQ(ss.k, 10u);  // default
    EXPECT_TRUE(ss.has_community_filter);
    EXPECT_EQ(ss.community_label, 1u);
}

TEST(CQLParser, SearchFilterMissingIn) {
    auto result = parse("SEARCH \"ocean\" FILTER community[1]");
    EXPECT_FALSE(result.has_value());
}

TEST(CQLParser, SearchFilterWrongWord) {
    auto result = parse("SEARCH \"ocean\" FILTER IN cluster[1]");
    EXPECT_FALSE(result.has_value());
    EXPECT_NE(result.error().message.find("community"), std::string::npos);
}

// ---- DESCRIBE (T2-15) --------------------------------------------------------

TEST(CQLParser, DescribeStatement) {
    auto stmt = parse_ok("DESCRIBE");
    EXPECT_TRUE(std::holds_alternative<DescribeStmt>(stmt));
}

TEST(CQLParser, DescribeCaseInsensitive) {
    auto stmt = parse_ok("describe");
    EXPECT_TRUE(std::holds_alternative<DescribeStmt>(stmt));
}

// ---- AST dump: new constructs (T2-15) ----------------------------------------

TEST(CQLParser, DumpAstAggregateSelect) {
    auto stmt = parse_ok(
        "SELECT COUNT(*), community FROM nodes GROUP BY community LIMIT 2");
    std::string dump = dump_ast(stmt);
    EXPECT_NE(dump.find("COUNT(*)"), std::string::npos);
    EXPECT_NE(dump.find("community"), std::string::npos);
    EXPECT_NE(dump.find("GROUP BY community"), std::string::npos);
    EXPECT_NE(dump.find("LIMIT 2"), std::string::npos);
}

TEST(CQLParser, DumpAstMetadataPredicate) {
    auto stmt = parse_ok("SELECT * FROM nodes WHERE metadata[\"year\"] > 2020");
    std::string dump = dump_ast(stmt);
    EXPECT_NE(dump.find("metadata[\"year\"]"), std::string::npos);
    EXPECT_NE(dump.find("> 2020"), std::string::npos);
}

TEST(CQLParser, DumpAstSearchFilter) {
    auto stmt = parse_ok("SEARCH \"ocean\" FILTER IN community[2]");
    std::string dump = dump_ast(stmt);
    EXPECT_NE(dump.find("FILTER IN community[2]"), std::string::npos);
}

TEST(CQLParser, DumpAstDescribe) {
    auto stmt = parse_ok("DESCRIBE");
    std::string dump = dump_ast(stmt);
    EXPECT_NE(dump.find("DESCRIBE"), std::string::npos);
}
