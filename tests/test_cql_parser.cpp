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
    // A failed parse must not dereference the error (that was UB): hand
    // back a default statement so the caller's std::get fails cleanly.
    if (!result) return Statement{};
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
    auto stmt = parse_ok("PATHFIND 5 TO 10 iterations=200 eta=0.3");
    ASSERT_TRUE(std::holds_alternative<PathfindStmt>(stmt));
    auto& pf = std::get<PathfindStmt>(stmt);
    EXPECT_EQ(pf.source, 5u);
    EXPECT_EQ(pf.target, 10u);
    ASSERT_EQ(pf.params.size(), 2u);
    EXPECT_EQ(pf.params[0].name, "iterations");
    EXPECT_EQ(pf.params[1].name, "eta");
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
    // The parser keeps the sign; the executor judges the range.
    auto stmt = parse_ok("PATHFIND 1 TO 2 eta=-0.5");
    ASSERT_TRUE(std::holds_alternative<PathfindStmt>(stmt));
    auto& pf = std::get<PathfindStmt>(stmt);
    ASSERT_EQ(pf.params.size(), 1u);
    EXPECT_EQ(pf.params[0].name, "eta");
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

// ---- T2-15: MATCH / EXPORT / LOAD / DML statements --------------------------

TEST(CQLParser, MatchDirected) {
    auto stmt = parse_ok("MATCH (n)-[r]->(m)");
    auto& s = std::get<MatchStmt>(stmt);
    EXPECT_EQ(s.src_var, "n");
    EXPECT_EQ(s.edge_var, "r");
    EXPECT_EQ(s.dst_var, "m");
    EXPECT_TRUE(s.directed);
    EXPECT_FALSE(s.has_type);
    EXPECT_EQ(s.where, nullptr);
    EXPECT_EQ(s.limit, 0u);
}

TEST(CQLParser, MatchUndirectedTrailingDash) {
    // The TRAILING connector decides the direction: "-(" means undirected.
    auto stmt = parse_ok("MATCH (a)-[e]-(b)");
    auto& s = std::get<MatchStmt>(stmt);
    EXPECT_FALSE(s.directed);
    EXPECT_EQ(s.src_var, "a");
    EXPECT_EQ(s.dst_var, "b");
}

TEST(CQLParser, MatchTypedEdge) {
    auto stmt = parse_ok("MATCH (a)-[e:Hallucinated]->(b)");
    auto& s = std::get<MatchStmt>(stmt);
    EXPECT_TRUE(s.has_type);
    EXPECT_EQ(s.edge_type, "Hallucinated");
    EXPECT_TRUE(s.directed);
}

TEST(CQLParser, MatchWhereAndLimit) {
    auto stmt = parse_ok(
        "MATCH (a)-[e]->(b) WHERE has_edge(a, b) LIMIT 5");
    auto& s = std::get<MatchStmt>(stmt);
    ASSERT_NE(s.where, nullptr);
    EXPECT_EQ(s.limit, 5u);
}

TEST(CQLParser, MatchMissingLeadingConnectorRejected) {
    auto result = parse("MATCH (a)[e]->(b)");
    EXPECT_FALSE(result.has_value());
    EXPECT_NE(result.error().message.find("expected '->' or '-'"),
              std::string::npos);
}

TEST(CQLParser, ExportDefaultFormat) {
    auto stmt = parse_ok("EXPORT SELECT * FROM nodes INTO \"out.csv\"");
    auto& s = std::get<ExportStmt>(stmt);
    EXPECT_EQ(s.path, "out.csv");
    EXPECT_FALSE(s.has_format);
    EXPECT_EQ(s.select.source, SelectSource::Nodes);
}

TEST(CQLParser, ExportFormatNormalized) {
    auto stmt = parse_ok(
        "EXPORT SELECT * FROM edges INTO \"out.json\" FORMAT JSON");
    auto& s = std::get<ExportStmt>(stmt);
    EXPECT_TRUE(s.has_format);
    EXPECT_EQ(s.format, "json");
    EXPECT_EQ(s.select.source, SelectSource::Edges);
}

TEST(CQLParser, ExportRequiresInto) {
    auto result = parse("EXPORT SELECT * FROM nodes \"out.csv\"");
    EXPECT_FALSE(result.has_value());
    EXPECT_NE(result.error().message.find("INTO"), std::string::npos);
}

TEST(CQLParser, LoadAllClauses) {
    auto stmt = parse_ok(
        "LOAD \"corpus.txt\" AS corpus MAPPING \"map.toml\" DIM 64");
    auto& s = std::get<LoadStmt>(stmt);
    EXPECT_EQ(s.path, "corpus.txt");
    EXPECT_TRUE(s.has_label);
    EXPECT_EQ(s.label, "corpus");
    EXPECT_TRUE(s.has_mapping);
    EXPECT_EQ(s.mapping_path, "map.toml");
    EXPECT_TRUE(s.has_dim);
    EXPECT_EQ(s.dim, 64u);
}

TEST(CQLParser, LoadPathOnly) {
    auto stmt = parse_ok("LOAD \"corpus.txt\"");
    auto& s = std::get<LoadStmt>(stmt);
    EXPECT_EQ(s.path, "corpus.txt");
    EXPECT_FALSE(s.has_label);
    EXPECT_FALSE(s.has_mapping);
    EXPECT_FALSE(s.has_dim);
}

TEST(CQLParser, LinkDefaults) {
    auto stmt = parse_ok("LINK 3 7");
    auto& s = std::get<LinkStmt>(stmt);
    EXPECT_EQ(s.a, 3u);
    EXPECT_EQ(s.b, 7u);
    EXPECT_FALSE(s.has_weight);
    EXPECT_DOUBLE_EQ(s.weight, 1.0);
    EXPECT_FALSE(s.has_type);
}

TEST(CQLParser, LinkWeightAndType) {
    auto stmt = parse_ok("LINK 3 7 WEIGHT 2.5 TYPE Physarum");
    auto& s = std::get<LinkStmt>(stmt);
    EXPECT_TRUE(s.has_weight);
    EXPECT_DOUBLE_EQ(s.weight, 2.5);
    EXPECT_TRUE(s.has_type);
    EXPECT_EQ(s.edge_type, "Physarum");
}

TEST(CQLParser, UnlinkStatement) {
    auto stmt = parse_ok("UNLINK 3 7");
    auto& s = std::get<UnlinkStmt>(stmt);
    EXPECT_EQ(s.a, 3u);
    EXPECT_EQ(s.b, 7u);
}

TEST(CQLParser, DeleteStatement) {
    auto stmt = parse_ok("DELETE 4");
    auto& s = std::get<DeleteStmt>(stmt);
    EXPECT_EQ(s.id, 4u);
}

TEST(CQLParser, InsertTextOnly) {
    auto stmt = parse_ok("INSERT NODE \"hello world\"");
    auto& s = std::get<InsertStmt>(stmt);
    EXPECT_EQ(s.text, "hello world");
    EXPECT_FALSE(s.has_vector);
    EXPECT_TRUE(s.vector.empty());
    EXPECT_FALSE(s.has_metadata);
}

TEST(CQLParser, InsertWithVectorAndMetadata) {
    auto stmt = parse_ok(
        "INSERT NODE \"hello\" VECTOR [0.5, -0.25, 1] "
        "METADATA \"{\\\"k\\\": 1}\"");
    auto& s = std::get<InsertStmt>(stmt);
    EXPECT_EQ(s.text, "hello");
    EXPECT_TRUE(s.has_vector);
    ASSERT_EQ(s.vector.size(), 3u);
    EXPECT_DOUBLE_EQ(s.vector[0], 0.5);
    EXPECT_DOUBLE_EQ(s.vector[1], -0.25);
    EXPECT_DOUBLE_EQ(s.vector[2], 1.0);
    EXPECT_TRUE(s.has_metadata);
    EXPECT_EQ(s.metadata, "{\"k\": 1}");
}

TEST(CQLParser, InsertEmptyVectorRejected) {
    auto result = parse("INSERT NODE \"hello\" VECTOR []");
    EXPECT_FALSE(result.has_value());
    EXPECT_NE(result.error().message.find("at least one component"),
              std::string::npos);
}

TEST(CQLParser, UpdateMetadataKind) {
    auto stmt = parse_ok("UPDATE 3 SET METADATA \"{\\\"k\\\": 2}\"");
    auto& s = std::get<UpdateStmt>(stmt);
    EXPECT_EQ(s.id, 3u);
    EXPECT_EQ(s.kind, UpdateStmt::Kind::Metadata);
    EXPECT_EQ(s.value, "{\"k\": 2}");
}

TEST(CQLParser, UpdateTagKind) {
    auto stmt = parse_ok("UPDATE 3 SET TAG \"important\"");
    auto& s = std::get<UpdateStmt>(stmt);
    EXPECT_EQ(s.kind, UpdateStmt::Kind::Tag);
    EXPECT_EQ(s.value, "important");
}

TEST(CQLParser, UpdateNoteKind) {
    auto stmt = parse_ok("UPDATE 3 SET NOTE \"see ticket 42\"");
    auto& s = std::get<UpdateStmt>(stmt);
    EXPECT_EQ(s.kind, UpdateStmt::Kind::Note);
    EXPECT_EQ(s.value, "see ticket 42");
}

// ---- T2-15: keyword-named fields keep parsing (parser leniency) ----------------

TEST(CQLParser, KeywordNamedFieldsStillParse) {
    // `type` and `weight` became keywords in T2-15 (TYPE/WEIGHT of LINK),
    // `tag`/`note` of UPDATE — the field parser accepts them as plain
    // field names so existing WHERE clauses keep working.
    auto s1 = parse_ok("SELECT * FROM edges WHERE type = \"Hallucinated\"");
    auto* c1 = std::get_if<Comparison>(
        &std::get<SelectStmt>(s1).where->node);
    ASSERT_NE(c1, nullptr);
    EXPECT_EQ(c1->field, "type");

    auto s2 = parse_ok("SELECT * FROM edges WHERE weight >= 0.5");
    auto* c2 = std::get_if<Comparison>(
        &std::get<SelectStmt>(s2).where->node);
    ASSERT_NE(c2, nullptr);
    EXPECT_EQ(c2->field, "weight");

    auto s3 = parse_ok("SELECT * FROM nodes WHERE tag = \"x\"");
    auto* c3 = std::get_if<Comparison>(
        &std::get<SelectStmt>(s3).where->node);
    ASSERT_NE(c3, nullptr);
    EXPECT_EQ(c3->field, "tag");

    auto s4 = parse_ok("SELECT * FROM nodes WHERE note = \"y\"");
    auto* c4 = std::get_if<Comparison>(
        &std::get<SelectStmt>(s4).where->node);
    ASSERT_NE(c4, nullptr);
    EXPECT_EQ(c4->field, "note");
}

// ---- T2-15: AST dump round-trips for the new statements -----------------------

TEST(CQLParser, DumpAstMatchDirected) {
    auto stmt = parse_ok("MATCH (n)-[r:Manual]->(m) LIMIT 4");
    std::string dump = dump_ast(stmt);
    EXPECT_NE(dump.find("MATCH (n)-[r:Manual]->(m)"), std::string::npos);
    EXPECT_NE(dump.find("LIMIT 4"), std::string::npos);
}

TEST(CQLParser, DumpAstMatchUndirected) {
    auto stmt = parse_ok("MATCH (a)-[e]-(b)");
    std::string dump = dump_ast(stmt);
    EXPECT_NE(dump.find("MATCH (a)-[e]-(b)"), std::string::npos);
}

TEST(CQLParser, DumpAstExport) {
    auto stmt = parse_ok(
        "EXPORT SELECT * FROM edges INTO \"out.csv\" FORMAT csv");
    std::string dump = dump_ast(stmt);
    EXPECT_NE(dump.find("EXPORT SELECT * FROM EDGES"), std::string::npos);
    EXPECT_NE(dump.find("INTO \"out.csv\""), std::string::npos);
    EXPECT_NE(dump.find("FORMAT csv"), std::string::npos);
}

TEST(CQLParser, DumpAstLoad) {
    auto stmt = parse_ok(
        "LOAD \"corpus.txt\" AS corpus MAPPING \"map.toml\" DIM 64");
    std::string dump = dump_ast(stmt);
    EXPECT_NE(dump.find("LOAD \"corpus.txt\""), std::string::npos);
    EXPECT_NE(dump.find("AS corpus"), std::string::npos);
    EXPECT_NE(dump.find("MAPPING \"map.toml\""), std::string::npos);
    EXPECT_NE(dump.find("DIM 64"), std::string::npos);
}

TEST(CQLParser, DumpAstDmlStatements) {
    EXPECT_NE(dump_ast(parse_ok("LINK 3 7 WEIGHT 2.5 TYPE Physarum"))
        .find("LINK 3 7"), std::string::npos);
    EXPECT_NE(dump_ast(parse_ok("UNLINK 3 7")).find("UNLINK 3 7"),
              std::string::npos);
    EXPECT_NE(dump_ast(parse_ok("DELETE 4")).find("DELETE 4"),
              std::string::npos);
    EXPECT_NE(dump_ast(parse_ok("UPDATE 3 SET TAG \"important\""))
        .find("UPDATE 3 SET TAG \"important\""), std::string::npos);
}

TEST(CQLParser, DumpAstInsert) {
    auto stmt = parse_ok(
        "INSERT NODE \"hi\" VECTOR [0.5, -0.25] METADATA \"{}\"");
    std::string dump = dump_ast(stmt);
    EXPECT_NE(dump.find("INSERT NODE \"hi\""), std::string::npos);
    EXPECT_NE(dump.find("VECTOR [0.500000, -0.250000]"), std::string::npos);
    EXPECT_NE(dump.find("METADATA \"{}\""), std::string::npos);
}

// ---- T3: EXPORT SNAPSHOT / SUBGRAPH / LAYOUT ----------------------------------

TEST(CQLParser, SnapshotExportDefaults) {
    auto stmt = parse_ok("EXPORT SNAPSHOT");
    auto& s = std::get<SnapshotExportStmt>(stmt);
    EXPECT_FALSE(s.has_path);
    EXPECT_FALSE(s.has_format);
    EXPECT_EQ(s.format, "msgpack");
    EXPECT_TRUE(s.layout);
    EXPECT_FALSE(s.persistence);
    EXPECT_FALSE(s.mapper);
}

TEST(CQLParser, SnapshotExportIntoPath) {
    auto stmt = parse_ok("EXPORT SNAPSHOT INTO \"vis.aprn-snap\"");
    auto& s = std::get<SnapshotExportStmt>(stmt);
    EXPECT_TRUE(s.has_path);
    EXPECT_EQ(s.path, "vis.aprn-snap");
    EXPECT_FALSE(s.has_format);
    EXPECT_EQ(s.format, "msgpack");
}

TEST(CQLParser, SnapshotExportAllArguments) {
    auto stmt = parse_ok(
        "EXPORT SNAPSHOT INTO \"vis.aprn-snap.json\" format=JSON "
        "layout=false persistence=true mapper=true");
    auto& s = std::get<SnapshotExportStmt>(stmt);
    EXPECT_TRUE(s.has_path);
    EXPECT_EQ(s.path, "vis.aprn-snap.json");
    EXPECT_TRUE(s.has_format);
    EXPECT_EQ(s.format, "json");
    EXPECT_FALSE(s.layout);
    EXPECT_TRUE(s.persistence);
    EXPECT_TRUE(s.mapper);
}

TEST(CQLParser, SnapshotExportKeywordArgumentNames) {
    // Argument names are keyword lexemes in any case; FORMAT= / PERSISTENCE=
    // must parse like format= / persistence=.
    auto stmt = parse_ok(
        "EXPORT SNAPSHOT FORMAT=MsgPack PERSISTENCE=true");
    auto& s = std::get<SnapshotExportStmt>(stmt);
    EXPECT_TRUE(s.has_format);
    EXPECT_EQ(s.format, "msgpack");
    EXPECT_TRUE(s.persistence);
}

TEST(CQLParser, SnapshotExportUnknownFormatRejected) {
    auto result = parse("EXPORT SNAPSHOT format=xml");
    EXPECT_FALSE(result.has_value());
    EXPECT_NE(result.error().message.find("format must be msgpack or json"),
              std::string::npos);
}

TEST(CQLParser, SnapshotExportBadFlagRejected) {
    auto result = parse("EXPORT SNAPSHOT layout=maybe");
    EXPECT_FALSE(result.has_value());
    EXPECT_NE(result.error().message.find("expected true or false"),
              std::string::npos);
}

TEST(CQLParser, SnapshotExportIntFlagAccepted) {
    // 1/0 spell the booleans too.
    auto stmt = parse_ok("EXPORT SNAPSHOT layout=0 persistence=1");
    auto& s = std::get<SnapshotExportStmt>(stmt);
    EXPECT_FALSE(s.layout);
    EXPECT_TRUE(s.persistence);
}

TEST(CQLParser, SnapshotExportUnknownArgRejected) {
    auto result = parse("EXPORT SNAPSHOT INTO \"x.aprn-snap\" bogus=1");
    EXPECT_FALSE(result.has_value());
    EXPECT_NE(result.error().message.find(
                  "unknown EXPORT SNAPSHOT argument 'bogus'"),
              std::string::npos);
}

TEST(CQLParser, SnapshotExportDuplicateArgRejected) {
    auto result = parse("EXPORT SNAPSHOT format=msgpack format=json");
    EXPECT_FALSE(result.has_value());
    EXPECT_NE(result.error().message.find(
                  "duplicate EXPORT SNAPSHOT argument 'format'"),
              std::string::npos);
}

TEST(CQLParser, SnapshotExportIntoAfterFlags) {
    // The flags-first ordering (the CQL_USAGE example) puts INTO last;
    // both orders must yield the same statement.
    auto stmt = parse_ok(
        "EXPORT SNAPSHOT format=json layout=false persistence=true "
        "mapper=true INTO \"vis.aprn-snap.json\"");
    auto& s = std::get<SnapshotExportStmt>(stmt);
    EXPECT_TRUE(s.has_path);
    EXPECT_EQ(s.path, "vis.aprn-snap.json");
    EXPECT_TRUE(s.has_format);
    EXPECT_EQ(s.format, "json");
    EXPECT_FALSE(s.layout);
    EXPECT_TRUE(s.persistence);
    EXPECT_TRUE(s.mapper);
}

TEST(CQLParser, SnapshotExportDuplicateIntoRejected) {
    auto result = parse(
        "EXPORT SNAPSHOT INTO \"a.aprn-snap\" format=json INTO "
        "\"b.aprn-snap.json\"");
    EXPECT_FALSE(result.has_value());
    EXPECT_NE(result.error().message.find(
                  "duplicate EXPORT SNAPSHOT INTO path"),
              std::string::npos);
}

TEST(CQLParser, TrailingTokensRejected) {
    // Nothing may trail a statement — leftover tokens once silently
    // dropped whole clauses (the INTO-after-flags regression).
    auto result = parse("STATS junk");
    EXPECT_FALSE(result.has_value());
    EXPECT_NE(result.error().message.find(
                  "unexpected token 'junk' after statement"),
              std::string::npos);
}

TEST(CQLParser, SnapshotExportEmptyPathRejected) {
    auto result = parse("EXPORT SNAPSHOT INTO \"\"");
    EXPECT_FALSE(result.has_value());
    EXPECT_NE(result.error().message.find(
                  "EXPORT SNAPSHOT path must not be empty"),
              std::string::npos);
}

TEST(CQLParser, SnapshotExportIsNotASelect) {
    // The snapshot form takes the EXPORT slot without an embedded SELECT.
    auto stmt = parse_ok("EXPORT SNAPSHOT");
    EXPECT_TRUE(std::holds_alternative<SnapshotExportStmt>(stmt));
    // And the legacy form still produces the plain ExportStmt statement.
    auto stmt2 = parse_ok("EXPORT SELECT * FROM nodes INTO \"out.csv\"");
    EXPECT_TRUE(std::holds_alternative<ExportStmt>(stmt2));
}

TEST(CQLParser, ExportSelectStillParses) {
    // The pre-existing EXPORT <select> grammar is untouched.
    auto stmt = parse_ok("EXPORT SELECT * FROM nodes INTO \"out.csv\" FORMAT csv");
    auto& s = std::get<ExportStmt>(stmt);
    EXPECT_EQ(s.path, "out.csv");
    EXPECT_TRUE(s.has_format);
    EXPECT_EQ(s.format, "csv");
}

TEST(CQLParser, SubgraphDefaults) {
    auto stmt = parse_ok("SUBGRAPH 5");
    auto& s = std::get<SubgraphStmt>(stmt);
    EXPECT_EQ(s.node_id, 5u);
    EXPECT_EQ(s.depth, 1u);
}

TEST(CQLParser, SubgraphDepth) {
    auto stmt = parse_ok("SUBGRAPH 5 DEPTH=3");
    auto& s = std::get<SubgraphStmt>(stmt);
    EXPECT_EQ(s.node_id, 5u);
    EXPECT_EQ(s.depth, 3u);
}

TEST(CQLParser, SubgraphDepthZeroRejected) {
    auto result = parse("SUBGRAPH 5 depth=0");
    EXPECT_FALSE(result.has_value());
    EXPECT_NE(result.error().message.find(
                  "depth must be an integer of at least 1"),
              std::string::npos);
}

TEST(CQLParser, SubgraphNegativeDepthRejected) {
    auto result = parse("SUBGRAPH 5 depth=-1");
    EXPECT_FALSE(result.has_value());
    EXPECT_NE(result.error().message.find(
                  "depth must be an integer of at least 1"),
              std::string::npos);
}

TEST(CQLParser, SubgraphFloatDepthRejected) {
    auto result = parse("SUBGRAPH 5 depth=1.5");
    EXPECT_FALSE(result.has_value());
    EXPECT_NE(result.error().message.find(
                  "depth must be an integer of at least 1"),
              std::string::npos);
}

TEST(CQLParser, SubgraphDuplicateDepthRejected) {
    auto result = parse("SUBGRAPH 5 depth=1 depth=2");
    EXPECT_FALSE(result.has_value());
    EXPECT_NE(result.error().message.find(
                  "duplicate SUBGRAPH argument 'depth'"),
              std::string::npos);
}

TEST(CQLParser, SubgraphUnknownArgRejected) {
    auto result = parse("SUBGRAPH 5 radius=2");
    EXPECT_FALSE(result.has_value());
    EXPECT_NE(result.error().message.find(
                  "unknown SUBGRAPH argument 'radius'"),
              std::string::npos);
}

TEST(CQLParser, SubgraphMissingIdRejected) {
    auto result = parse("SUBGRAPH depth=2");
    EXPECT_FALSE(result.has_value());
    EXPECT_NE(result.error().message.find("INTEGER"), std::string::npos);
}

TEST(CQLParser, SubgraphNegativeIdRejected) {
    auto result = parse("SUBGRAPH -1");
    EXPECT_FALSE(result.has_value());
    EXPECT_NE(result.error().message.find("non-negative"), std::string::npos);
}

TEST(CQLParser, LayoutDefaults) {
    auto stmt = parse_ok("LAYOUT");
    auto& s = std::get<LayoutStmt>(stmt);
    EXPECT_FALSE(s.barnes_hut);
    EXPECT_EQ(s.iterations, 100u);
    EXPECT_FALSE(s.has_theta);
    EXPECT_DOUBLE_EQ(s.theta, 0.5);
}

TEST(CQLParser, LayoutFrExplicit) {
    auto stmt = parse_ok("LAYOUT algorithm=fr");
    auto& s = std::get<LayoutStmt>(stmt);
    EXPECT_FALSE(s.barnes_hut);
}

TEST(CQLParser, LayoutBarnesHut) {
    auto stmt = parse_ok("LAYOUT ALGORITHM=BH ITERATIONS=50 THETA=0.75");
    auto& s = std::get<LayoutStmt>(stmt);
    EXPECT_TRUE(s.barnes_hut);
    EXPECT_EQ(s.iterations, 50u);
    EXPECT_TRUE(s.has_theta);
    EXPECT_DOUBLE_EQ(s.theta, 0.75);
}

TEST(CQLParser, LayoutBhIntegerTheta) {
    auto stmt = parse_ok("LAYOUT algorithm=bh theta=1");
    auto& s = std::get<LayoutStmt>(stmt);
    EXPECT_TRUE(s.has_theta);
    EXPECT_DOUBLE_EQ(s.theta, 1.0);
}

TEST(CQLParser, LayoutUnknownAlgorithmRejected) {
    auto result = parse("LAYOUT algorithm=spectral");
    EXPECT_FALSE(result.has_value());
    EXPECT_NE(result.error().message.find("algorithm must be fr or bh"),
              std::string::npos);
}

TEST(CQLParser, LayoutThetaWithoutBhRejected) {
    auto result = parse("LAYOUT theta=0.5");
    EXPECT_FALSE(result.has_value());
    EXPECT_NE(result.error().message.find("theta requires algorithm=bh"),
              std::string::npos);
}

TEST(CQLParser, LayoutNegativeThetaRejected) {
    auto result = parse("LAYOUT algorithm=bh theta=-0.5");
    EXPECT_FALSE(result.has_value());
    EXPECT_NE(result.error().message.find("theta must be non-negative"),
              std::string::npos);
}

TEST(CQLParser, LayoutZeroIterationsRejected) {
    auto result = parse("LAYOUT iterations=0");
    EXPECT_FALSE(result.has_value());
    EXPECT_NE(result.error().message.find(
                  "iterations must be an integer of at least 1"),
              std::string::npos);
}

TEST(CQLParser, LayoutUnknownArgRejected) {
    auto result = parse("LAYOUT seed=42");
    EXPECT_FALSE(result.has_value());
    EXPECT_NE(result.error().message.find("unknown LAYOUT argument 'seed'"),
              std::string::npos);
}

TEST(CQLParser, DumpAstSnapshotExport) {
    auto stmt = parse_ok(
        "EXPORT SNAPSHOT INTO \"vis.aprn-snap\" format=json "
        "layout=false persistence=true mapper=false");
    std::string dump = dump_ast(stmt);
    EXPECT_NE(dump.find("EXPORT SNAPSHOT"), std::string::npos);
    EXPECT_NE(dump.find("INTO \"vis.aprn-snap\""), std::string::npos);
    EXPECT_NE(dump.find("format=json"), std::string::npos);
    EXPECT_NE(dump.find("layout=false"), std::string::npos);
    EXPECT_NE(dump.find("persistence=true"), std::string::npos);
    EXPECT_NE(dump.find("mapper=false"), std::string::npos);
}

TEST(CQLParser, DumpAstSubgraph) {
    auto stmt = parse_ok("SUBGRAPH 7 depth=2");
    EXPECT_NE(dump_ast(stmt).find("SUBGRAPH 7 depth=2"), std::string::npos);
}

TEST(CQLParser, DumpAstLayout) {
    auto stmt = parse_ok("LAYOUT algorithm=bh iterations=50");
    std::string dump = dump_ast(stmt);
    EXPECT_NE(dump.find("LAYOUT algorithm=bh"), std::string::npos);
    EXPECT_NE(dump.find("iterations=50"), std::string::npos);
    EXPECT_EQ(dump.find("theta="), std::string::npos);
}

TEST(CQLParser, SnapshotExportLayoutFrom) {
    auto stmt = parse_ok("EXPORT SNAPSHOT INTO \"b.aprn-snap\" layout_from=\"a.aprn-snap\"");
    auto& s = std::get<SnapshotExportStmt>(stmt);
    EXPECT_EQ(s.layout_from, "a.aprn-snap");
    EXPECT_TRUE(s.layout);
    EXPECT_TRUE(std::get<SnapshotExportStmt>(parse_ok("EXPORT SNAPSHOT")).layout_from.empty());
    // No coordinates to keep without a layout; a path is a non-empty string.
    for (const char* bad : {"EXPORT SNAPSHOT layout=false layout_from=\"a.aprn-snap\"",
                            "EXPORT SNAPSHOT layout_from=3", "EXPORT SNAPSHOT layout_from=\"\"",
                            "EXPORT SNAPSHOT layout_from=\"a\" layout_from=\"b\""}) {
        EXPECT_FALSE(parse(bad).has_value()) << bad;
    }
}

// ---------------------------------------------------------------------------
// Numeric literals out of range (spec T17): std::stoll and std::stod threw
// std::out_of_range out of the parser (aprn shell died with SIGABRT, aprn cql
// reported "Error loading arena: stoll"), and casts to uint32_t wrapped the
// rest (LIMIT 5000000000, PATHFIND 0 TO 4294967296 read node 0).
// ---------------------------------------------------------------------------

namespace {
std::string parse_error_of(const std::string& text) {
    std::string message;
    EXPECT_NO_THROW({
        auto r = parse(text);
        EXPECT_FALSE(r.has_value()) << text;
        if (!r) message = r.error().message;
    }) << text;
    return message;
}
const std::string kPast64 = "18446744073709551616";
const std::string kHuge = "1" + std::string(400, '0') + ".5";  // finite text, infinite double
}  // namespace

TEST(CQLParser, IntegersPastTheirFieldAreParseErrors) {
    EXPECT_EQ(parse_error_of("SELECT * FROM nodes LIMIT " + kPast64), "LIMIT is out of range (got " + kPast64 + ")");
    EXPECT_EQ(parse_error_of("SELECT * FROM nodes LIMIT 4294967296"), "LIMIT must be at most 4294967295 (got 4294967296)");
    EXPECT_NE(parse_error_of("SELECT * FROM nodes LIMIT 5 OFFSET 4294967296").find("OFFSET must be at most"), std::string::npos);
    EXPECT_NE(parse_error_of("SELECT * FROM nodes LIMIT 5 OFFSET " + kPast64).find("OFFSET is out of range"), std::string::npos);
    EXPECT_EQ(parse_error_of("SELECT * FROM nodes LIMIT -1"), "LIMIT must be non-negative");
    for (const auto* q : {"PATHFIND 4294967296 TO 0", "PATHFIND 0 TO 4294967296", "NEAREST 4294967297", "DELETE 4294967296",
                          "UNLINK 0 4294967296"}) {
        EXPECT_NE(parse_error_of(q).find("a node id must be at most 4294967295"), std::string::npos) << q;
    }
    EXPECT_NE(parse_error_of("NEAREST " + kPast64).find("a node id is out of range"), std::string::npos);
    EXPECT_EQ(parse_error_of("NEAREST -1"), "node/entity ids must be non-negative");
    EXPECT_NE(parse_error_of("DELETE 0@4294967296").find("an incarnation must be at most"), std::string::npos);
    EXPECT_NE(parse_error_of("DELETE 0@" + kPast64).find("an incarnation is out of range"), std::string::npos);
    EXPECT_NE(parse_error_of("SEARCH \"ocean\" FILTER IN community[4294967296]").find("a community label must be at most"),
              std::string::npos);
    EXPECT_EQ(parse_error_of("SEARCH \"ocean\" FILTER IN community[-1]"), "a community label must be non-negative");
    EXPECT_NE(parse_error_of("LOAD \"c.txt\" AS c MAPPING \"m.toml\" DIM 1048577").find("DIM must be at most 1048576"),
              std::string::npos);
    EXPECT_EQ(parse_error_of("LOAD \"c.txt\" AS c MAPPING \"m.toml\" DIM 0"), "DIM must be a positive integer");
    EXPECT_NE(parse_error_of("SELECT * FROM nodes WHERE degree > " + kPast64).find("an integer is out of range"),
              std::string::npos);
}

TEST(CQLParser, NumbersPastADoubleAreParseErrors) {
    EXPECT_NE(parse_error_of("LINK 3 7 WEIGHT " + kHuge).find("WEIGHT is out of range"), std::string::npos);
    EXPECT_NE(parse_error_of("INSERT NODE \"x\" VECTOR [0.5, " + kHuge + "]").find("a VECTOR value is out of range"),
              std::string::npos);
    EXPECT_NE(parse_error_of("SELECT * FROM nodes WHERE degree > " + kHuge).find("a number is out of range"),
              std::string::npos);
}

TEST(CQLParser, NumbersAtTheirBoundsStillParse) {
    const auto sel = std::get<SelectStmt>(parse_ok("SELECT * FROM nodes LIMIT 4294967295 OFFSET 4294967295"));
    EXPECT_EQ(sel.limit, 4294967295u);
    EXPECT_EQ(sel.offset, 4294967295u);
    const auto path = std::get<PathfindStmt>(parse_ok("PATHFIND 0 TO 4294967295"));
    EXPECT_EQ(path.target, 4294967295u);
    EXPECT_EQ(std::get<NearestStmt>(parse_ok("NEAREST 4294967295")).node_id, 4294967295u);
    (void)parse_ok("LOAD \"c.txt\" AS c MAPPING \"m.toml\" DIM 1048576");
    (void)parse_ok("SELECT * FROM nodes WHERE degree > 9223372036854775807");
    (void)parse_ok("DELETE 0@4294967295");
    // A tiny number underflows to the nearest double; it is still a number.
    (void)parse_ok(("LINK 3 7 WEIGHT 0." + std::string(400, '0') + "1").c_str());
}
