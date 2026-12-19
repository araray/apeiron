// tests/test_cql2.cpp
// ============================================================================
// CQL dialect 2 front end (spec Part 15): lexing, parsing, the registry,
// typed validation, planning and structured diagnostics.
// ============================================================================

#include "apeiron/query/Cql2.hpp"

#include "test_helpers.hpp"

#include <confy/Value.hpp>
#include <gtest/gtest.h>

#include <filesystem>
#include <fstream>
#include <string>
#include <unistd.h>

using namespace apeiron::query::cql2;

namespace {

Environment env() { return Environment{}; }

/// The diagnostic of a submission (or a script), which must fail.
Diagnostic fails(std::string_view text, bool script = false, const Environment& e = env(),
                 const Limits& l = {}) {
    auto r = check(text, script, e, l);
    EXPECT_TRUE(r.error.has_value()) << text;
    return r.error.value_or(Diagnostic{});
}

CheckResult ok(std::string_view text, bool script = false, const Environment& e = env()) {
    auto r = check(text, script, e);
    EXPECT_FALSE(r.error.has_value()) << text << ": " << (r.error ? r.error->code + " " + r.error->message : "");
    return r;
}

struct ScratchDir {
    std::filesystem::path p;
    ScratchDir() {
        p = std::filesystem::temp_directory_path() /
            ("aprn-cql2-" + std::to_string(::getpid()) + "-" + std::to_string(reinterpret_cast<uintptr_t>(this)));
        std::filesystem::create_directories(p);
    }
    ~ScratchDir() {
        std::error_code ec;
        std::filesystem::remove_all(p, ec);
    }
    const std::filesystem::path& path() const { return p; }
};

std::string at(std::string_view text, const Diagnostic& d) {
    if (!d.span) return "<none>";
    return std::string(text.substr(d.span->begin, d.span->end - d.span->begin));
}

}  // namespace

// ---- The spec's test table (CQL-02) ---------------------------------------------------

TEST(Cql2, PredictMaxZeroIsAValidEmptyRequest) {
    auto r = ok("PREDICT max=0");
    ASSERT_EQ(r.statements.size(), 1u);
    const auto& o = r.statements[0].options;
    EXPECT_EQ(o.at("max").uint, 0u);
    EXPECT_TRUE(o.at("max").explicit_value);
    EXPECT_EQ(o.at("method").text, "ch3_l2_v1");
    EXPECT_FALSE(o.at("method").explicit_value);
    EXPECT_EQ(r.statements[0].result_kind, "proposals");
    EXPECT_EQ(r.effects, (std::set<std::string>{"compute"}));
}

TEST(Cql2, ANegativeCountIsARangeErrorBeforeConversion) {
    // Exactly the companion example error.json.
    const std::string q = "PREDICT max=-1";
    const auto d = fails(q);
    EXPECT_EQ(d.code, "RANGE");
    EXPECT_EQ(d.stage, "validate");
    EXPECT_EQ(d.message, "max must be nonnegative");
    ASSERT_TRUE(d.span);
    EXPECT_EQ(d.span->begin, 12u);
    EXPECT_EQ(d.span->end, 14u);
    const auto j = confy::Value::parse(diagnostic_json(d));
    EXPECT_EQ(j["begin"].get<int64_t>(), 12);
    EXPECT_EQ(j["end"].get<int64_t>(), 14);
    EXPECT_EQ(j["code"].get<std::string>(), "RANGE");
}

TEST(Cql2, ADuplicateOptionIsAnErrorAndAQuotedSemicolonStaysText) {
    const std::string q = "SEARCH \"a;b\" k=2 k=3";
    const auto d = fails(q);
    EXPECT_EQ(d.code, "DUPLICATE_OPTION");
    EXPECT_EQ(at(q, d), "k");
    EXPECT_EQ(d.span->begin, 17u);
    // Duplicates are found after case folding.
    EXPECT_EQ(fails("SEARCH \"a\" k=2 K=3").code, "DUPLICATE_OPTION");
    auto p = parse("SEARCH \"a;b\" k=2", false);
    ASSERT_FALSE(p.error);
    EXPECT_EQ(p.script.statements[0].operation->text, "a;b");
    auto s = parse("SEARCH \"a;b\" k=2; STATS", true);
    ASSERT_FALSE(s.error);
    EXPECT_EQ(s.script.statements.size(), 2u);
}

TEST(Cql2, ATrailingTokenIsUnexpectedAtThatToken) {
    const std::string q = "STATS trailing";
    const auto d = fails(q);
    EXPECT_EQ(d.code, "SYNTAX");
    EXPECT_EQ(d.stage, "parse");
    EXPECT_EQ(at(q, d), "trailing");
    EXPECT_EQ(d.expected, "end of input");
}

TEST(Cql2, HomologyThresholdZeroIsTheZeroGrade) {
    auto r = ok("HOMOLOGY threshold=0");
    const auto& t = r.statements[0].options.at("threshold");
    EXPECT_TRUE(t.explicit_value);
    EXPECT_EQ(t.number, 0.0);
    EXPECT_FALSE(ok("HOMOLOGY").statements[0].options.count("threshold"));  // full range
    EXPECT_EQ(ok("HOMOLOGY threshold=-0").statements[0].options.at("threshold").number, 0.0);
    EXPECT_EQ(fails("HOMOLOGY threshold=-0.5").code, "RANGE");
}

TEST(Cql2, ApplyOnBaseIsAnImmutableBaselineError) {
    const auto d = fails("APPLY candidates");
    EXPECT_EQ(d.code, "IMMUTABLE_BASELINE");
    EXPECT_EQ(d.stage, "plan");
    EXPECT_EQ(fails("UNDO").code, "IMMUTABLE_BASELINE");
    EXPECT_EQ(fails("EXCLUDE PASSAGE \"3\"").code, "IMMUTABLE_BASELINE");
}

TEST(Cql2, SelectClustersWithAPredicateValidates) {
    auto r = ok("SELECT * FROM clusters WHERE size > 5");
    EXPECT_EQ(r.statements[0].result_kind, "table");
    EXPECT_EQ(r.statements[0].options.at("limit").uint, 100u);
}

TEST(Cql2, TheSpecificationScriptChecks) {
    const std::string script = R"(USE base;
STATS;
SEARCH "ice ocean salt" k=3 mode=dense AS matches;
PATHFIND 0 TO 7 mode=shortest AS original;
PREDICT method=ch3_l2_v1 max=10 AS bridges;
FORK rain FROM base;
USE rain;
APPLY bridges max=1;
EXPLAIN PATHFIND 0 TO 7 mode=shortest;
COMPARE rain WITH base measures="edges,paths,source_coverage" reference=original;
UNDO;
COMPARE rain WITH base measures="edges";
USE base;
DISCARD rain;
)";
    auto r = ok(script, true);
    ASSERT_EQ(r.statements.size(), 14u);
    EXPECT_EQ(r.statements[8].result_kind, "explain");
    EXPECT_EQ(r.statements[9].options.at("measures").list,
              (std::vector<std::string>{"edges", "paths", "source_coverage"}));
    EXPECT_EQ(r.effects, (std::set<std::string>{"read", "compute", "branch", "session"}));
    // The same text is not one submission.
    EXPECT_EQ(fails(script).code, "SYNTAX");
}

// ---- Lexing and spans ------------------------------------------------------------------

TEST(Cql2, ByteRangesAreAuthoritativeAndColumnsCountCodePoints) {
    const std::string q = "SEARCH \"água\" k=-1";
    const auto d = fails(q);
    EXPECT_EQ(d.code, "RANGE");
    ASSERT_TRUE(d.span);
    EXPECT_EQ(d.span->begin, 17u);  // "água" is 7 bytes with its quotes
    EXPECT_EQ(d.span->end, 19u);
    EXPECT_EQ(d.line, 1u);
    EXPECT_EQ(d.column, 17u);       // 16 code points before it
    auto p = parse("SEARCH \"água\"", false);
    ASSERT_FALSE(p.error);
    EXPECT_EQ(p.script.statements[0].operation->text, "água");
    EXPECT_EQ(p.script.statements[0].operation->text_span, (Span{7, 14}));
    const std::string multi = "STATS;\n  SEARCH \"x\" k=0";
    const auto m = fails(multi, true);
    EXPECT_EQ(m.line, 2u);
    EXPECT_EQ(m.column, 16u);
    EXPECT_EQ(m.statement, 1u);
}

TEST(Cql2, StringsAreJsonDecodedAsValidUtf8) {
    auto p = parse(R"(SEARCH "tab\tq\"\\\/á😀")", false);
    ASSERT_FALSE(p.error) << p.error->message;
    EXPECT_EQ(p.script.statements[0].operation->text, "tab\tq\"\\/\xC3\xA1\xF0\x9F\x98\x80");
    for (const char* bad : {R"(SEARCH "a\)", R"(SEARCH "a\u12")", R"(SEARCH "a\x")", "SEARCH \"open"}) {
        auto e = parse(bad, false);
        ASSERT_TRUE(e.error) << bad;
        EXPECT_EQ(e.error->code, "SYNTAX") << bad;
        EXPECT_EQ(e.error->stage, "lex") << bad;
    }
    EXPECT_EQ(parse(R"(SEARCH "\ud83d")", false).error->code, "ENCODING");
    EXPECT_EQ(parse(R"(SEARCH "\ude00")", false).error->code, "ENCODING");
    EXPECT_EQ(parse("SEARCH \"\xC3\x28\"", false).error->code, "ENCODING");
    EXPECT_EQ(parse("SEARCH \"\xED\xA0\x80\"", false).error->code, "ENCODING");  // UTF-8 surrogate
    EXPECT_EQ(parse("SEARCH \"\xC0\xAF\"", false).error->code, "ENCODING");  // overlong '/'
    EXPECT_EQ(parse("SEARCH \"\xE0\x80\xAF\"", false).error->code, "ENCODING");
    EXPECT_EQ(parse("SEARCH \"a\nb\"", false).error->code, "SYNTAX");  // raw control
    EXPECT_EQ(parse("SEARCH 'single'", false).error->hint, "strings use double quotes");
}

TEST(Cql2, NumbersFollowTheGrammar) {
    EXPECT_EQ(fails("SEARCH \"a\" k=03").code, "SYNTAX");
    EXPECT_EQ(fails("SEARCH \"a\" k=1.").code, "SYNTAX");
    EXPECT_EQ(fails("SEARCH \"a\" k=1e").code, "SYNTAX");
    EXPECT_EQ(fails("SEARCH \"a\" k=3abc").code, "SYNTAX");
    EXPECT_EQ(fails("SEARCH \"a\" k=1.5").code, "TYPE");
    EXPECT_EQ(fails("SEARCH \"a\" k=1e2").code, "TYPE");
    EXPECT_EQ(fails("SEARCH \"a\" k=99999999999999999999").code, "RANGE");
    // An option whose domain is all of uint64: overflow, not wrap-around.
    EXPECT_EQ(ok("HOMOLOGY seed=18446744073709551615").statements[0].options.at("seed").uint, UINT64_MAX);
    EXPECT_EQ(fails("HOMOLOGY seed=18446744073709551616").code, "RANGE");
    EXPECT_EQ(fails("SEARCH \"a\" k=0").code, "RANGE");
    EXPECT_EQ(fails("SEARCH \"a\" k=10001").code, "RANGE");
    EXPECT_EQ(fails("SEARCH \"a\" k=\"3\"").code, "TYPE");
    EXPECT_EQ(fails("HOMOLOGY threshold=1e999").code, "RANGE");
    EXPECT_EQ(ok("HOMOLOGY threshold=2.5e-1").statements[0].options.at("threshold").number, 0.25);
    EXPECT_EQ(ok("SEARCH \"a\" k=10000").statements[0].options.at("k").uint, 10000u);
}

// ---- Parsing --------------------------------------------------------------------------

TEST(Cql2, KeywordsFoldAndSymbolsDoNot) {
    auto r = ok("search \"x\" K=3 Mode=exact as Hits");
    const auto& s = r.statements[0].statement;
    EXPECT_EQ(s.alias, "Hits");
    EXPECT_EQ(normalize(s), "SEARCH \"x\" k=3 mode=exact AS Hits");
    // Enum values are symbols: case-sensitive, with a hint.
    const auto d = fails("SEARCH \"x\" mode=Dense");
    EXPECT_EQ(d.code, "RANGE");
    EXPECT_EQ(d.hint, "values are case-sensitive: dense");
    // Branch names too.
    Environment e;
    e.branches.insert("Rain");
    EXPECT_EQ(fails("USE rain", false, e).code, "UNDEFINED_NAME");
    ok("USE Rain", false, e);
}

TEST(Cql2, ReservedWordsCannotBeNamesOrOptionValues) {
    EXPECT_EQ(fails("STATS AS true").code, "RESERVED_NAME");
    EXPECT_EQ(fails("STATS AS AS").code, "RESERVED_NAME");
    EXPECT_EQ(fails("FORK null FROM base").code, "RESERVED_NAME");
    EXPECT_EQ(fails("STATS scope=AS").code, "RESERVED_NAME");
    EXPECT_EQ(fails("STATS scope=NULL").code, "TYPE");
    EXPECT_EQ(fails("STATS scope=TRUE").code, "TYPE");
}

TEST(Cql2, SemicolonsSeparateStatementsOnlyInScripts) {
    EXPECT_EQ(fails("STATS; STATS").code, "SYNTAX");
    EXPECT_EQ(fails("STATS;").code, "SYNTAX");
    ok("STATS; STATS;", true);
    EXPECT_EQ(fails("STATS;; STATS", true).code, "SYNTAX");
    EXPECT_EQ(fails("", true).code, "SYNTAX");
    EXPECT_EQ(fails("   ").code, "SYNTAX");
    EXPECT_EQ(fails("SELECT * FROM nodes; STATS extra", true).statement, 1u);
}

TEST(Cql2, NormalFormsRoundTrip) {
    const std::vector<std::string> cases = {
        "SEARCH \"ice \\\"ocean\\\" salt\" k=3 mode=dense AS matches",
        "NEAREST 4 k=5",
        "NEAREST \"passage:" + std::string(64, 'a') + "\" k=2",
        "PATHFIND 0 TO 7 mode=alternatives alternatives=4 view=baseline AS routes",
        "PREDICT method=ch3_l3_v1 max=0 threshold=0.5 universe=local seed_node=3",
        "HOMOLOGY space=vectors max_dim=0 sample=10 threshold=1.25e-1 seed=7",
        "SELECT * FROM nodes WHERE NOT (degree > 3 OR community = NULL) AND connected_to(4) LIMIT 0",
        "SELECT * FROM edges WHERE (layer = \"hnsw\" OR layer = overlay) AND affinity >= 0.5 AND missing(\"length\")",
        "SELECT * FROM nodes WHERE degree <> 3 AND isolated()",
        "HELP", "HELP SEARCH", "HELP AS h",
        "EXPLAIN SELECT * FROM proposals WHERE eligible = TRUE",
        "FORK rain FROM base", "USE rain", "DISCARD rain", "UNDO", "REDO",
        "APPLY bridges max=1 edge=\"0-7\"",
        "EXCLUDE FAMILY \"fam:00\" mode=recompute max_work=10",
        "COMPARE rain WITH base measures=\"edges, paths\" reference=original",
        "SAVE rain AS \"out/rain.json\"",
    };
    for (const auto& c : cases) {
        auto a = parse(c, false);
        ASSERT_FALSE(a.error) << c << ": " << a.error->message;
        const std::string n1 = normalize(a.script.statements[0]);
        auto b = parse(n1, false);
        ASSERT_FALSE(b.error) << n1 << ": " << b.error->message;
        EXPECT_EQ(normalize(b.script.statements[0]), n1) << c;
        const auto& x = a.script.statements[0];
        const auto& y = b.script.statements[0];
        EXPECT_EQ(x.kind, y.kind);
        if (x.operation) {
            EXPECT_EQ(x.operation->options, y.operation->options) << c;
            EXPECT_EQ(x.operation->from, y.operation->from) << c;
            EXPECT_EQ(x.operation->text, y.operation->text) << c;
            if (x.operation->where) {
                EXPECT_TRUE(same_expr(*x.operation->where, *y.operation->where)) << c;
            }
        }
    }
    // OR binds looser than AND, so these differ.
    auto p = parse("SELECT * FROM nodes WHERE degree = 1 OR degree = 2 AND degree = 3", false);
    EXPECT_EQ(normalize(p.script.statements[0]),
              "SELECT * FROM nodes WHERE degree = 1 OR degree = 2 AND degree = 3");
    auto q = parse("SELECT * FROM nodes WHERE (degree = 1 OR degree = 2) AND degree = 3", false);
    EXPECT_EQ(normalize(q.script.statements[0]),
              "SELECT * FROM nodes WHERE (degree = 1 OR degree = 2) AND degree = 3");
    EXPECT_FALSE(same_expr(*p.script.statements[0].operation->where, *q.script.statements[0].operation->where));
}

TEST(Cql2, DeepNestingStopsAtTheDepthLimit) {
    std::string ok_q = "SELECT * FROM nodes WHERE " + std::string(20, '(') + "degree > 1" + std::string(20, ')');
    ok(ok_q);
    std::string deep = "SELECT * FROM nodes WHERE " + std::string(5000, '(') + "degree > 1" + std::string(5000, ')');
    EXPECT_EQ(fails(deep).code, "LIMIT");
    std::string nots = "SELECT * FROM nodes WHERE ";
    for (int i = 0; i < 5000; ++i) nots += "NOT ";
    EXPECT_EQ(fails(nots + "degree > 1").code, "LIMIT");
}

TEST(Cql2, StatementBytesAndTokensAreLimited) {
    Limits l;
    l.max_statement_bytes = 32;
    EXPECT_EQ(fails("SEARCH \"" + std::string(40, 'x') + "\"", false, env(), l).code, "LIMIT");
    EXPECT_EQ(fails("STATS; SEARCH \"" + std::string(40, 'x') + "\"", true, env(), l).statement, 1u);
    Limits t;
    t.max_tokens = 5;
    EXPECT_EQ(fails("SEARCH \"a\" k=1 mode=dense", false, env(), t).code, "LIMIT");
    Limits s;
    s.max_statements = 2;
    EXPECT_EQ(fails("STATS; STATS; STATS", true, env(), s).code, "LIMIT");
}

// ---- Validation ------------------------------------------------------------------------

TEST(Cql2, OptionsAreClosedAndTyped) {
    const auto d = fails("NEAREST 3 radius=2");
    EXPECT_EQ(d.code, "UNKNOWN_OPTION");
    EXPECT_EQ(d.expected, "k, ef, rerank, half_life, as_of");
    EXPECT_EQ(fails("STATS x=1").code, "UNKNOWN_OPTION");
    EXPECT_EQ(fails("UNDO max=1").code, "SYNTAX");  // UNDO takes no options
    EXPECT_EQ(fails("NEAREST -3").code, "TYPE");
    EXPECT_EQ(fails("NEAREST 4294967296").code, "RANGE");
    EXPECT_EQ(fails("NEAREST \"row 3\"").code, "TYPE");
    EXPECT_EQ(fails("NEAREST 3 k=5 ef=0").code, "RANGE");
    EXPECT_EQ(fails("MAPPER overlap=1").code, "RANGE");
    // STR-02 sweeps: values within range, known lenses, none repeated, 16 settings at most.
    ok("MAPPER overlaps=\"0|0.25|0.5\" lenses=\"degree|density\"");
    for (const char* q : {"MAPPER overlaps=\"0|1\"", "MAPPER overlaps=\"0.1|\"", "MAPPER overlaps=\"x\"",
                          "MAPPER overlaps=\"0|0.1|0.2|0.3|0.4|0.5|0.6|0.7|0.8\"", "MAPPER lenses=\"\"",
                          "MAPPER lenses=\"degree|density|component|eccentricity|degree\""})
        EXPECT_EQ(fails(q).code, "RANGE") << q;
    for (const char* q : {"MAPPER lenses=\"degree|pagerank\"", "MAPPER overlaps=\"0.1|0.1\"",
                          "MAPPER lenses=\"density|density\""})
        EXPECT_EQ(fails(q).code, "TYPE") << q;
    const auto many = fails("MAPPER overlaps=\"0|0.1|0.2|0.3|0.4\" lenses=\"degree|density|component|eccentricity\"");
    EXPECT_EQ(many.code, "RANGE");
    EXPECT_NE(many.message.find("20 settings"), std::string::npos) << many.message;
    ok("MAPPER overlap=0");
    EXPECT_EQ(fails("APPLY x edge=\"3-3\"", false, [] { Environment e; e.active = "b"; e.branches.insert("b"); return e; }()).code,
              "TYPE");
}

TEST(Cql2, AnOptionInTheWrongModeIsAnError) {
    const std::string q = "PATHFIND 0 TO 1 iterations=5";
    const auto d = fails(q);
    EXPECT_EQ(d.code, "WRONG_MODE");
    EXPECT_EQ(at(q, d), "iterations");
    auto flow = ok("PATHFIND 0 TO 1 mode=flow");
    EXPECT_EQ(flow.statements[0].options.at("iterations").uint, 200u);
    EXPECT_FALSE(flow.statements[0].options.count("alternatives"));
    auto alt = ok("PATHFIND 0 TO 1 mode=alternatives");
    EXPECT_EQ(alt.statements[0].options.at("alternatives").uint, 3u);
    EXPECT_FALSE(ok("PATHFIND 0 TO 1").statements[0].options.count("iterations"));
    EXPECT_EQ(fails("SEARCH \"a\" mode=exact ef=10").code, "WRONG_MODE");
    EXPECT_EQ(fails("PREDICT seed_node=3").code, "WRONG_MODE");
    EXPECT_EQ(fails("PREDICT universe=local").code, "REQUIRED");
    EXPECT_EQ(fails("PREDICT universe=rerank").code, "REQUIRED");
    Environment b;
    b.active = "rain";
    b.branches.insert("rain");
    EXPECT_EQ(fails("EXCLUDE EDGE \"1-2\" mode=recompute", false, b).code, "WRONG_MODE");
    EXPECT_EQ(fails("EXCLUDE PASSAGE \"1\" max_work=5", false, b).code, "WRONG_MODE");
    ok("EXCLUDE PASSAGE \"1\" mode=recompute max_work=5", false, b);
}

TEST(Cql2, SelectFieldsAndFunctionsArePerTable) {
    EXPECT_EQ(fails("SELECT * FROM nodes WHERE color = 1").code, "UNKNOWN_FIELD");
    EXPECT_EQ(fails("SELECT * FROM nodes WHERE sqrt(degree)").code, "UNKNOWN_FUNCTION");
    EXPECT_EQ(fails("SELECT * FROM edges WHERE isolated()").code, "TYPE");
    EXPECT_EQ(fails("SELECT * FROM edges WHERE connected_to(3)").code, "TYPE");
    EXPECT_EQ(fails("SELECT * FROM nodes WHERE missing(\"colour\")").code, "UNKNOWN_FIELD");
    EXPECT_EQ(fails("SELECT * FROM nodes WHERE missing(degree)").code, "TYPE");
    EXPECT_EQ(fails("SELECT * FROM nodes WHERE degree = \"3\"").code, "TYPE");
    EXPECT_EQ(fails("SELECT * FROM edges WHERE layer > \"a\"").code, "TYPE");
    EXPECT_EQ(fails("SELECT * FROM proposals WHERE eligible = 1").code, "TYPE");
    EXPECT_EQ(fails("SELECT * FROM nodes LIMIT -1").code, "RANGE");
    EXPECT_EQ(fails("SELECT * FROM nodes LIMIT 20000").code, "LIMIT");
    EXPECT_EQ(fails("SELECT * FROM graphs").code, "SYNTAX");
    EXPECT_EQ(fails("SELECT id FROM nodes").code, "SYNTAX");
    EXPECT_EQ(ok("SELECT * FROM nodes LIMIT 0").statements[0].options.at("limit").uint, 0u);
    ok("SELECT * FROM nodes WHERE community = NULL OR community != null");
    ok("SELECT * FROM evidence WHERE family = \"fam:1\" AND status = live");
}

TEST(Cql2, HostBoundNamesAreCheckedAtRunTime) {
    // A filter is a name the host binds (resolved at run time, UNDEFINED_NAME
    // when unbound), so the check accepts any name, as it does maps=.
    ok("SEARCH \"a\" filter=recent");
    ok("STATS; SEARCH \"a\" filter=recent", true);
    // Coordinates consistency needs a map, and a map needs that mode.
    EXPECT_EQ(fails("CONSISTENCY mode=coordinates").code, "REQUIRED");
    EXPECT_EQ(fails("CONSISTENCY maps=m").code, "WRONG_MODE");
    ok("CONSISTENCY mode=coordinates maps=\"units\"");
    ok("NEAREST 1 rerank=approved");
}

// ---- Planning -------------------------------------------------------------------------------

TEST(Cql2, NamedResultsAreImmutableAndTyped) {
    EXPECT_EQ(fails("STATS AS s; STATS AS s", true).code, "NAME_IN_USE");
    Environment e;
    e.results["hits"] = "hits";
    EXPECT_EQ(fails("STATS AS hits", false, e).code, "NAME_IN_USE");
    EXPECT_EQ(fails("FORK b FROM base; USE b; APPLY hits", true, e).code, "TYPE");
    EXPECT_EQ(fails("FORK b FROM base; USE b; APPLY nothing", true, e).code, "UNDEFINED_NAME");
    // A name defined later is not visible earlier.
    EXPECT_EQ(fails("FORK b FROM base; USE b; APPLY p; PREDICT AS p", true).code, "UNDEFINED_NAME");
    EXPECT_EQ(fails("PREDICT universe=rerank pairs=hits", false, e).code, "TYPE");
    ok("PREDICT AS p; PREDICT universe=rerank pairs=p", true);
    // Results and branches are distinct namespaces.
    ok("STATS AS rain; FORK rain FROM base", true);
}

TEST(Cql2, BranchStatementsTrackTheScript) {
    EXPECT_EQ(fails("FORK base FROM base").code, "RESERVED_NAME");
    EXPECT_EQ(fails("FORK a FROM nowhere").code, "UNDEFINED_NAME");
    EXPECT_EQ(fails("FORK a FROM base; FORK a FROM base", true).code, "NAME_IN_USE");
    EXPECT_EQ(fails("DISCARD base").code, "IMMUTABLE_BASELINE");
    EXPECT_EQ(fails("FORK a FROM base; DISCARD a; USE a", true).code, "UNDEFINED_NAME");
    // Discarding the active branch falls back to base: writes fail again.
    EXPECT_EQ(fails("FORK a FROM base; USE a; DISCARD a; UNDO", true).code, "IMMUTABLE_BASELINE");
    ok("FORK a FROM base; USE a; UNDO; REDO; FORK b FROM a; COMPARE a WITH b", true);
    EXPECT_EQ(fails("COMPARE a WITH base").code, "UNDEFINED_NAME");
    ok("FORK a FROM base; COMPARE a WITH base measures=topology", true);  // reference optional
    EXPECT_EQ(fails("FORK a FROM base; COMPARE a WITH base measures=\"edges,edges\"", true).code, "RANGE");
    EXPECT_EQ(fails("FORK a FROM base; COMPARE a WITH base measures=paths", true).code, "REQUIRED");
    EXPECT_EQ(fails("STATS AS s; FORK a FROM base; COMPARE a WITH base reference=s", true).code, "WRONG_MODE");
    EXPECT_EQ(fails("STATS AS s; FORK a FROM base; COMPARE a WITH base measures=paths reference=s", true).code,
              "TYPE");
    EXPECT_EQ(fails("FORK " + std::string(65, 'a') + " FROM base").code, "RANGE");
}

TEST(Cql2, SaveNeedsAGrantedNewDestination) {
    ScratchDir dir;
    EXPECT_EQ(fails("FORK a FROM base; SAVE a AS \"a.json\"", true).code, "CAPABILITY");
    Environment e;
    e.save_root = dir.path();
    ok("FORK a FROM base; SAVE a AS \"a.json\"", true, e);
    ok("FORK a FROM base; SAVE a AS \"file://" + (dir.path() / "sub/a.json").string() + "\"", true, e);
    EXPECT_EQ(fails("FORK a FROM base; SAVE a AS \"../a.json\"", true, e).code, "CAPABILITY");
    EXPECT_EQ(fails("FORK a FROM base; SAVE a AS \"/etc/a.json\"", true, e).code, "CAPABILITY");
    EXPECT_EQ(fails("FORK a FROM base; SAVE a AS \"https://x/a.json\"", true, e).code, "CAPABILITY");
    EXPECT_EQ(fails("FORK a FROM base; SAVE a AS \"\"", true, e).code, "CAPABILITY");
    std::ofstream(dir.path() / "old.json") << "{}";
    EXPECT_EQ(fails("FORK a FROM base; SAVE a AS \"old.json\"", true, e).code, "DESTINATION_EXISTS");
    EXPECT_EQ(fails("FORK a FROM base; SAVE a AS \"n.json\"; SAVE a AS \"./n.json\"", true, e).code,
              "DESTINATION_EXISTS");
    EXPECT_EQ(fails("STATS AS a; FORK a FROM base; SAVE a AS \"x.json\"", true, e).code, "AMBIGUOUS");
    EXPECT_EQ(fails("SAVE ghost AS \"x.json\"", false, e).code, "UNDEFINED_NAME");
    ok("STATS AS s; SAVE s AS \"s.json\"", true, e);
}

TEST(Cql2, HelpTopicsAndTheRegistryAgree) {
    ok("HELP");
    ok("HELP PATHFIND");
    ok("HELP nodes");
    EXPECT_EQ(fails("HELP frobnicate").code, "UNDEFINED_NAME");
    const auto j = confy::Value::parse(registry_json());
    EXPECT_EQ(j["dialect"].get<int64_t>(), 2);
    std::set<std::string> keywords;
    for (std::size_t i = 0; i < j["statements"].size(); ++i)
        keywords.insert(j["statements"][i]["keyword"].get<std::string>());
    EXPECT_EQ(keywords, (std::set<std::string>{"SEARCH", "NEAREST", "EXPLORE", "PATHFIND", "LINK", "PREDICT", "HOMOLOGY",
                                               "COMMUNITY", "MAPPER", "CONSISTENCY", "STATS", "HELP", "SELECT", "PACKET", "RERANK",
                                               "EXPLAIN", "FORK", "USE", "DISCARD", "APPLY", "EXCLUDE", "COMPARE", "SUBSTITUTE",
                                               "SAVE", "RESTORE", "UNDO", "REDO"}));
    EXPECT_EQ(j["tables"]["nodes"].size(), 4u);
    // Every statement's defaults validate on their own.
    for (const std::string& q : std::vector<std::string>{"SEARCH \"q\"", "NEAREST 0", "PATHFIND 0 TO 1", "PREDICT", "HOMOLOGY", "COMMUNITY",
                          "MAPPER", "CONSISTENCY", "STATS", "PACKET \"q\" budget=10",
                          "RERANK \"q\" candidates=\"passage:" + std::string(64, 'a') + "\""}) {
        auto r = ok(q);
        const auto* spec = find_spec(op_name(r.statements[0].statement.operation->op));
        for (const auto& o : spec->options)
            if (!o.default_value.empty() && o.when_option.empty()) {
                EXPECT_TRUE(r.statements[0].options.count(o.name)) << q << " " << o.name;
            }
    }
}

// ---- The CLI -------------------------------------------------------------------------------

#ifndef _WIN32
TEST(Cql2Cli, CheckPrintsJsonAndExitsByErrorClass) {
    if (apeiron::test::aprn_binary_path().empty()) GTEST_SKIP() << "build/bin/aprn not found";
    using apeiron::test::run_aprn;
    auto [rc, out] = run_aprn("cql --dialect 2 --check --json 'PREDICT max=-1'");
    EXPECT_EQ(rc, 2);
    auto j = confy::Value::parse(out);
    EXPECT_FALSE(j["ok"].get<bool>());
    EXPECT_EQ(j["error"]["code"].get<std::string>(), "RANGE");
    EXPECT_EQ(j["error"]["begin"].get<int64_t>(), 12);
    EXPECT_EQ(run_aprn("cql --dialect 2 --check 'SEARCH \"x\" filter=recent'").first, 0);
    EXPECT_EQ(run_aprn("cql --dialect 2 --check 'APPLY c'").first, 6);
    EXPECT_EQ(run_aprn("cql --dialect 2 --check 'SELECT * FROM nodes LIMIT 20000'").first, 5);
    EXPECT_EQ(run_aprn("cql --dialect 3 STATS").first, 2);
    // Valid, but execution needs an arena: no demo fallback, and no v1 retry.
    EXPECT_EQ(run_aprn("cql --dialect 2 STATS").first, 2);
    auto [ok_rc, ok_out] = run_aprn("cql --dialect 2 --check --json 'PATHFIND 0 TO 7 mode=flow AS r'");
    EXPECT_EQ(ok_rc, 0);
    auto k = confy::Value::parse(ok_out);
    EXPECT_TRUE(k["ok"].get<bool>());
    EXPECT_EQ(k["statements"][0]["statement"].get<std::string>(), "PATHFIND 0 TO 7 mode=flow AS r");
    EXPECT_EQ(k["statements"][0]["options"]["iterations"]["value"].get<int64_t>(), 200);
    EXPECT_FALSE(k["statements"][0]["options"]["iterations"]["explicit"].get<bool>());
}

TEST(Cql2Cli, ScriptsAndSaveGrants) {
    if (apeiron::test::aprn_binary_path().empty()) GTEST_SKIP() << "build/bin/aprn not found";
    using apeiron::test::run_aprn;
    ScratchDir dir;
    const auto script = dir.path() / "s.cql";
    std::ofstream(script) << "PREDICT max=3 AS p;\nFORK b FROM base;\nUSE b;\nAPPLY p;\nSAVE b AS \"b.json\";\n";
    const std::string s = "--script '" + script.string() + "'";
    auto [denied, d_out] = run_aprn("cql --dialect 2 --check --json " + s);
    EXPECT_EQ(denied, 4);
    auto e = confy::Value::parse(d_out);
    EXPECT_EQ(e["error"]["code"].get<std::string>(), "CAPABILITY");
    EXPECT_EQ(e["error"]["statement"].get<int64_t>(), 4);
    EXPECT_EQ(e["error"]["line"].get<int64_t>(), 5);
    auto [rc, out] = run_aprn("cql --dialect 2 --check --json --output-dir '" + dir.path().string() + "' " + s);
    EXPECT_EQ(rc, 0) << out;
    auto j = confy::Value::parse(out);
    EXPECT_EQ(j["statements"].size(), 5u);
    EXPECT_FALSE(std::filesystem::exists(dir.path() / "b.json"));  // checking writes nothing
    auto [both, _] = run_aprn("cql --dialect 2 --check STATS " + s);
    EXPECT_EQ(both, 2);
    auto [reg_rc, reg] = run_aprn("cql --dialect 2 --registry");
    EXPECT_EQ(reg_rc, 0);
    EXPECT_EQ(confy::Value::parse(reg)["statements"].size(), registry().size());
}
#endif
