// tests/test_typed_reads.cpp
// ============================================================================
// Apeiron — typed reads: status codes, structured errors and the config
// key registry (spec v1.1 S1-13, CQL-02, T17)
// ============================================================================
//
//   - Every result has one Status; success mirrors it; failures carry a
//     QueryError with the refusing stage and the statement's number.
//   - Parse refusals point at the offending bytes, with a human line and
//     a column counted in code points; unknown options say what was
//     expected and suggest the near miss; duplicates and wrong types
//     point at the argument, not at the end of the statement.
//   - Capability gaps are "unavailable", denied effects "authorize",
//     bad file targets "io"; truncated homology is "partial".
//   - JSON carries status and error; v1 fields are unchanged.
//   - The config registry knows every key the shipped config sets, and
//     reports typos with the closest known key; a broken file is refused.
// ============================================================================

#include "apeiron/ConfigKeys.hpp"
#include "apeiron/bindings/apeiron_c.h"
#include "apeiron/core/Graph.hpp"
#include "apeiron/query/Executor.hpp"
#include "apeiron/query/Parser.hpp"
#include "apeiron/query/Status.hpp"
#include "apeiron/util/Args.hpp"

#include "test_helpers.hpp"

#include <confy/Config.hpp>
#include <confy/Loader.hpp>
#include <confy/Value.hpp>

#include <gtest/gtest.h>

#include <cmath>
#include <filesystem>
#include <limits>
#include <tuple>
#include <vector>
#include <fstream>
#include <string>

using namespace apeiron;
using namespace apeiron::query;

namespace {

core::Graph ring(uint32_t n)
{
    core::Graph g(n);
    for (uint32_t i = 0; i < n; ++i) {
        (void)g.add_edge(i, (i + 1) % n, 1.0f, 1.0f, core::EdgeType::HNSW);
    }
    return g;
}

Executor make(core::Graph* g, EffectMask effects = kAllEffects)
{
    ExecutorContext ctx;
    ctx.graph = g;
    ctx.permitted_effects = effects;
    return Executor(std::move(ctx));
}

std::string bytes(std::string_view q, const QueryError& e)
{
    return std::string(q.substr(e.begin, e.end - e.begin));
}

std::filesystem::path config_dir()
{
    return std::filesystem::path(APEIRON_SOURCE_DIR) / "config";
}

} // namespace

TEST(TypedReads, SuccessIsOkWithNoError)
{
    auto g = ring(6);
    auto exec = make(&g);
    const auto r = exec.run("SELECT * FROM nodes LIMIT 2");
    ASSERT_TRUE(r.success);
    EXPECT_EQ(r.status, Status::Ok);
    EXPECT_FALSE(r.error.has_value());
    EXPECT_NE(r.format_json().find("\"status\":\"ok\""), std::string::npos);
    EXPECT_EQ(r.format_json().find("\"error\""), std::string::npos);
}

TEST(TypedReads, UnknownOptionPointsAtItsBytesAndSuggests)
{
    auto g = ring(6);
    auto exec = make(&g);
    const std::string q = "PREDICT  treshold=0.5 max=3";
    const auto r = exec.run(q);
    ASSERT_FALSE(r.success);
    EXPECT_EQ(r.status, Status::InvalidInput);
    ASSERT_TRUE(r.error);
    EXPECT_EQ(r.error->stage, "parse");
    EXPECT_EQ(bytes(q, *r.error), "treshold=0.5");
    EXPECT_EQ(r.error->line, 1u);
    EXPECT_EQ(r.error->column, 10u);
    EXPECT_EQ(r.error->expected, "threshold, max, max_work, support, apply, method, universe, seed_node, seeds, pairs, "
              "witnesses or max_paths");
    EXPECT_EQ(r.error->hint, "did you mean threshold?");
    EXPECT_EQ(r.error->operation, 1u);
    // A far miss gets no guess.
    const auto far = exec.run("PREDICT zzzzzzzz=1");
    ASSERT_TRUE(far.error);
    EXPECT_TRUE(far.error->hint.empty());
    EXPECT_EQ(far.error->operation, 2u);  // statements are numbered
}

TEST(TypedReads, DuplicateAndMistypedArgumentsPointAtTheArgument)
{
    auto g = ring(6);
    auto exec = make(&g);
    const std::string dup = "NEAREST 0 k=3 k=4";
    const auto d = exec.run(dup);
    ASSERT_TRUE(d.error);
    EXPECT_EQ(bytes(dup, *d.error), "k=4");
    EXPECT_EQ(d.error->hint, "give k= once");

    const std::string typed = "NEAREST 0 k=\"three\"";
    const auto t = exec.run(typed);
    ASSERT_TRUE(t.error);
    EXPECT_EQ(bytes(typed, *t.error), "k=\"three\"");
    EXPECT_EQ(t.error->expected, "an integer");
}

TEST(TypedReads, LineAndColumnCountLinesAndCodePoints)
{
    auto g = ring(6);
    auto exec = make(&g);
    // "é" is two bytes: byte offsets and code-point columns differ.
    const std::string q = "SELECT * FROM nodes\nWHERE text = \"é\" AND bogus";
    const auto r = exec.run(q);
    ASSERT_FALSE(r.success);
    ASSERT_TRUE(r.error);
    EXPECT_EQ(r.error->line, 2u);
    const std::size_t line_start = q.find('\n') + 1;
    // Column = code points from the line start + 1; the 2-byte é counts once.
    const std::string before = q.substr(line_start, r.error->begin - line_start);
    std::size_t cps = 0;
    for (const char c : before) cps += (static_cast<unsigned char>(c) & 0xC0u) != 0x80u;
    EXPECT_EQ(r.error->column, cps + 1);
    ASSERT_NE(before.find("é"), std::string::npos) << "the error must follow the é";
    EXPECT_EQ(r.error->column, before.size());  // one fewer than the byte count + 1
}

TEST(TypedReads, CapabilityGapsAndDeniedEffectsAreUnavailable)
{
    auto g = ring(6);
    auto exec = make(&g);
    const auto search = exec.run("SEARCH \"anything\"");
    ASSERT_FALSE(search.success);
    EXPECT_EQ(search.status, Status::Unavailable);
    EXPECT_EQ(search.error->stage, "execute");

    auto empty = make(nullptr);
    EXPECT_EQ(empty.run("STATS").status, Status::Unavailable);

    auto readonly = make(&g, kNoEffects);
    const auto denied = readonly.run("COMMUNITY");
    EXPECT_EQ(denied.status, Status::Unavailable);
    ASSERT_TRUE(denied.error);
    EXPECT_EQ(denied.error->stage, "authorize");
    EXPECT_FALSE(denied.error->hint.empty());
    const auto json = denied.format_json();
    EXPECT_NE(json.find("\"status\":\"unavailable\""), std::string::npos);
    EXPECT_NE(json.find("\"code\":-2"), std::string::npos);
    EXPECT_NE(json.find("\"stage\":\"authorize\""), std::string::npos);
}

TEST(TypedReads, BadExportTargetIsIo)
{
    auto g = ring(6);
    auto exec = make(&g);
    const auto r = exec.run("EXPORT SELECT * FROM nodes INTO \"/nonexistent-dir/x.csv\"");
    ASSERT_FALSE(r.success);
    EXPECT_EQ(r.status, Status::Io);
}

TEST(TypedReads, UnclassifiedFailuresReportInternal)
{
    QueryResult r{.success = false, .message = "built by hand", .data = {}};
    EXPECT_NE(r.format_json().find("\"status\":\"internal\""), std::string::npos);
}

TEST(TypedReads, StatusNamesAreStable)
{
    EXPECT_STREQ(status_name(Status::Ok), "ok");
    EXPECT_STREQ(status_name(Status::Partial), "partial");
    EXPECT_STREQ(status_name(Status::Limit), "limit");
    EXPECT_STREQ(status_name(Status::UnsupportedVersion), "unsupported_version");
    EXPECT_EQ(static_cast<int>(Status::Canceled), -5);
    EXPECT_TRUE(status_ok(Status::Degraded));
    EXPECT_FALSE(status_ok(Status::Io));
}

TEST(ConfigRegistry, ShippedConfigUsesOnlyKnownKeys)
{
    EXPECT_EQ(check_config_file((config_dir() / "apeiron.toml").string()), "");
    const auto& keys = known_config_keys();
    EXPECT_TRUE(std::is_sorted(keys.begin(), keys.end()));
    EXPECT_EQ(std::adjacent_find(keys.begin(), keys.end()), keys.end());
}

TEST(ConfigRegistry, TyposAndDeadSectionsAreReportedWithSuggestions)
{
    test::TempFile tmp(".toml");
    {
        std::ofstream out(tmp.path());
        out << "[query]\nsnippet_max_len = 40\nsnipet_max_len = 50\n"
               "[hnsw]\nef_serch = 64\n[nowhere]\nx = 1\n";
    }
    const auto unknown = unknown_config_keys(
        {"query.snipet_max_len", "hnsw.ef_serch", "nowhere.x", "query.snippet_max_len"});
    ASSERT_EQ(unknown.size(), 3u);
    EXPECT_EQ(unknown[0].suggestion, "query.snippet_max_len");
    EXPECT_EQ(unknown[1].suggestion, "hnsw.ef_search");
    EXPECT_EQ(unknown[2].suggestion, "");

    const auto msg = check_config_file(tmp.path());
    EXPECT_NE(msg.find("3 keys no command reads"), std::string::npos) << msg;
    EXPECT_NE(msg.find("query.snipet_max_len (did you mean query.snippet_max_len?)"),
              std::string::npos) << msg;
    EXPECT_NE(msg.find("nowhere.x"), std::string::npos);
}

TEST(ConfigRegistry, BrokenFilesAreRefusedNotIgnored)
{
    test::TempFile tmp(".toml");
    {
        std::ofstream out(tmp.path());
        out << "[query\nx=";
    }
    const auto msg = check_config_file(tmp.path());
    EXPECT_NE(msg.find("cannot read config"), std::string::npos) << msg;
}

TEST(ConfigRegistry, RetiredKeysNameTheirReplacement)
{
    const auto unknown = unknown_config_keys({"physarum.decay_rate"});
    ASSERT_EQ(unknown.size(), 1u);
    EXPECT_NE(unknown[0].retired.find("physarum.eta"), std::string::npos);
    const auto msg = unknown_config_keys_message("c.toml", unknown);
    EXPECT_NE(msg.find("physarum.decay_rate (retired with fixed-pressure Physarum; use physarum.eta)"),
              std::string::npos) << msg;
}

namespace {

/// The problems of a one-key tree `{section: {name: value}}`.
std::vector<ConfigValueProblem> problems_of(const std::string& key, const confy::Value& value)
{
    const auto dot = key.find('.');
    confy::Value tree = confy::Value::object();
    tree[key.substr(0, dot)][key.substr(dot + 1)] = value;
    return config_value_problems(tree);
}

bool refused(const std::string& key, const confy::Value& value) { return !problems_of(key, value).empty(); }

} // namespace

TEST(ConfigRegistry, EveryKeyRefusesATableOrAListOfNumbers)
{
    // No key takes a table, and the one list key takes strings: every key
    // has a type, so these two are refused everywhere.
    for (const auto key : known_config_keys()) {
        EXPECT_TRUE(refused(std::string(key), confy::Value::object())) << key;
        EXPECT_TRUE(refused(std::string(key), confy::Value::array({1, 2}))) << key;
    }
    // The shipped file's values all pass (checked whole, keys and values).
    EXPECT_EQ(check_config_file((config_dir() / "apeiron.toml").string()), "");
}

TEST(ConfigRegistry, IntegersHaveTheirTypeAndRange)
{
    EXPECT_FALSE(refused("arena.size_mb", 1));
    EXPECT_FALSE(refused("arena.size_mb", int64_t{1} << 26));
    EXPECT_TRUE(refused("arena.size_mb", 0));
    EXPECT_TRUE(refused("arena.size_mb", -1));
    EXPECT_TRUE(refused("arena.size_mb", (int64_t{1} << 26) + 1));
    EXPECT_TRUE(refused("arena.size_mb", 8.0));  // a TOML float is not an integer
    EXPECT_TRUE(refused("arena.size_mb", "8"));
    EXPECT_TRUE(refused("arena.size_mb", true));
    EXPECT_FALSE(refused("arena.entity_capacity", int64_t{1} << 40));
    EXPECT_TRUE(refused("arena.entity_capacity", (int64_t{1} << 40) + 1));
    EXPECT_TRUE(refused("arena.entity_capacity", -1));
    // The HNSW bounds are HNSWConfig::error()'s, checked before narrowing.
    EXPECT_TRUE(refused("hnsw.M", 1));
    EXPECT_FALSE(refused("hnsw.M", 2));
    EXPECT_FALSE(refused("hnsw.M", 127));
    EXPECT_TRUE(refused("hnsw.M", 128));
    EXPECT_TRUE(refused("hnsw.M", 65538));  // wrapped to 2 through uint16_t before
    EXPECT_TRUE(refused("hnsw.max_layers", 33));
    EXPECT_TRUE(refused("hnsw.ef_search", 65536));
    // Any integer seeds; an unsigned value past INT64_MAX is out of range.
    EXPECT_FALSE(refused("hnsw.seed", std::numeric_limits<int64_t>::min()));
    EXPECT_FALSE(refused("hnsw.seed", std::numeric_limits<int64_t>::max()));
    EXPECT_TRUE(refused("hnsw.seed", std::numeric_limits<uint64_t>::max()));
    // Zero means zero where the reference gives it a meaning; not below.
    EXPECT_FALSE(refused("query.max_rows", 0));
    EXPECT_TRUE(refused("query.max_rows", -1));
    EXPECT_FALSE(refused("query.deadline_ms", std::numeric_limits<int64_t>::max()));
    EXPECT_TRUE(refused("ingest.chunk_size", 0));
    EXPECT_FALSE(refused("ingest.chunk_overlap", 0));
    EXPECT_TRUE(refused("ingest.threads", 0));
    EXPECT_TRUE(refused("tui.command_history_lines", 0));
    EXPECT_TRUE(refused("observability.log_retain", 1001));
    // A key read as int stops at INT32_MAX.
    EXPECT_FALSE(refused("ingest.graph_k", std::numeric_limits<int32_t>::max()));
    EXPECT_TRUE(refused("ingest.graph_k", int64_t{std::numeric_limits<int32_t>::max()} + 1));
}

TEST(ConfigRegistry, NumbersAreFiniteAndInRange)
{
    EXPECT_FALSE(refused("physarum.eta", 1.0));
    EXPECT_FALSE(refused("physarum.eta", 1));  // an integer is a number
    EXPECT_FALSE(refused("physarum.eta", 0.2));
    EXPECT_TRUE(refused("physarum.eta", 0.0));  // 0 < eta
    EXPECT_TRUE(refused("physarum.eta", 1.0000001));
    EXPECT_TRUE(refused("physarum.eta", std::nan("")));
    EXPECT_TRUE(refused("physarum.eta", "0.2"));
    EXPECT_TRUE(refused("query.graph_rerank_weight", std::numeric_limits<double>::infinity()));
    EXPECT_TRUE(refused("query.graph_rerank_weight", -0.5));
    EXPECT_TRUE(refused("query.graph_rerank_weight", 1e308));  // past FLT_MAX: a float reader gets inf
    EXPECT_FALSE(refused("dbscan.auto_epsilon_percentile", 0.0));
    EXPECT_TRUE(refused("dbscan.auto_epsilon_percentile", 1.5));
    EXPECT_TRUE(refused("viz.edge_dash_length", 0.0));
    EXPECT_FALSE(refused("viz.edge_dash_gap", 0.0));
    EXPECT_TRUE(refused("viz.zoom_threshold_labels", 0.0));
}

TEST(ConfigRegistry, StringsBooleansChoicesAndLists)
{
    EXPECT_FALSE(refused("hnsw.selection", "simple"));
    EXPECT_TRUE(refused("hnsw.selection", "fast"));
    EXPECT_TRUE(refused("hnsw.selection", 1));
    EXPECT_FALSE(refused("viz.theme", "high-contrast"));
    EXPECT_TRUE(refused("viz.theme", "neon"));
    EXPECT_TRUE(refused("ingest.embedding_provider", "openai"));
    EXPECT_TRUE(refused("community.algorithm", "leiden"));
    EXPECT_FALSE(refused("ingest.embedding_file", ""));
    EXPECT_TRUE(refused("ingest.embedding_file", 0));
    EXPECT_FALSE(refused("automata.auto_insert", false));
    EXPECT_TRUE(refused("automata.auto_insert", 1));
    EXPECT_TRUE(refused("automata.auto_insert", "true"));
    EXPECT_FALSE(refused("plugins.libraries", confy::Value::array()));
    EXPECT_FALSE(refused("plugins.libraries", confy::Value::array({"a.so", "b.so"})));
    EXPECT_TRUE(refused("plugins.libraries", confy::Value::array({"a.so", 1})));
    EXPECT_TRUE(refused("plugins.libraries", "a.so"));
}

TEST(ConfigRegistry, AFileWithUnusableValuesIsRefusedWithEachNamed)
{
    test::TempFile tmp(".toml");
    {
        std::ofstream out(tmp.path());
        out << "[arena]\nsize_mb = \"big\"\nentity_capacity = -1\n"
               "[physarum]\neta = nan\n[hnsw]\nselection = \"fast\"\nM = 16\n";
    }
    const auto msg = check_config_file(tmp.path());
    EXPECT_NE(msg.find("sets 4 values no command can use"), std::string::npos) << msg;
    EXPECT_NE(msg.find("arena.size_mb = \"big\": takes an integer from 1 to 67108864"), std::string::npos) << msg;
    EXPECT_NE(msg.find("arena.entity_capacity = -1: takes an integer from 1 to 1099511627776"), std::string::npos)
        << msg;
    EXPECT_NE(msg.find("physarum.eta = "), std::string::npos) << msg;
    EXPECT_NE(msg.find("takes a finite number above 0 up to 1"), std::string::npos) << msg;
    EXPECT_NE(msg.find("hnsw.selection = \"fast\": takes one of \"diversified\", \"simple\""), std::string::npos)
        << msg;
    EXPECT_EQ(msg.find("hnsw.M"), std::string::npos) << msg;
    // Unknown keys are reported first, alone: a typo is the likelier fault.
    {
        std::ofstream out(tmp.path());
        out << "[arena]\nsize_mb = \"big\"\nsize_mbb = 8\n";
    }
    const auto first = check_config_file(tmp.path());
    EXPECT_NE(first.find("no command reads"), std::string::npos) << first;
    EXPECT_EQ(first.find("no command can use"), std::string::npos) << first;
    // Long values are shortened in the message.
    const auto many = problems_of("hnsw.selection", std::string(500, 'x'));
    ASSERT_EQ(many.size(), 1u);
    EXPECT_LE(many[0].value.size(), 40u);
}

#ifndef _WIN32
TEST(ConfigRegistry, EnvironmentOverridesApplyWhateverTheFileHolds)
{
    EXPECT_EQ(config_environment_name("arena.size_mb"), "APRN_ARENA_SIZE_MB");
    EXPECT_EQ(config_environment_name("hnsw.M"), "APRN_HNSW_M");
    EXPECT_EQ(config_environment_name("viz.zoom_threshold_labels"), "APRN_VIZ_ZOOM_THRESHOLD_LABELS");

    test::TempFile file(".toml");
    {
        std::ofstream out(file.path());
        out << "[arena]\nentity_capacity = 64\n[query]\nmax_rows = 5\n";
    }
    ::setenv("APRN_ARENA_SIZE_MB", "8", 1);
    ::setenv("APRN_QUERY_MAX_TOKENS", "abc", 1);
    ::setenv("APRN_PHYSARUM_ETA", "0.5", 1);
    ::setenv("APRN_HNSW_SEED", "99999999999999999999999", 1);  // past int64
    confy::LoadOptions opts;
    opts.defaults = {{"arena", {{"size_mb", 256}, {"entity_capacity", 1048576}}},
                     {"query", {{"max_rows", 10000}, {"max_tokens", 100000}}}};
    opts.file_path = file.string();
    opts.prefix = "APRN";
    opts.load_dotenv_file = false;
    confy::Config cfg = confy::Config::load(opts);
    // confy alone matched APRN_ names against the file's keys only: the
    // overrides of keys the file's sections do not set were lost.
    EXPECT_EQ(cfg.get<int>("arena.size_mb", 0), 256);
    EXPECT_EQ(apply_registry_environment(cfg), 4u);
    EXPECT_EQ(cfg.get<int>("arena.size_mb", 0), 8);
    EXPECT_EQ(cfg.get<int>("arena.entity_capacity", 0), 64);
    EXPECT_DOUBLE_EQ(cfg.get<double>("physarum.eta", 0.0), 0.5);
    const auto problems = config_value_problems(cfg.data());
    ASSERT_EQ(problems.size(), 2u);
    EXPECT_EQ(problems[0].key, "hnsw.seed");
    EXPECT_EQ(problems[1].key, "query.max_tokens");
    const auto msg = check_config_environment(cfg.data());
    EXPECT_NE(msg.find("the APRN_ environment sets 2 values"), std::string::npos) << msg;
    for (const char* name : {"APRN_ARENA_SIZE_MB", "APRN_QUERY_MAX_TOKENS", "APRN_PHYSARUM_ETA", "APRN_HNSW_SEED"})
        ::unsetenv(name);
}
#endif

#ifndef _WIN32
TEST(ConfigRegistry, TheCliRefusesUnusableValuesFromTheFileAndTheEnvironment)
{
    if (test::aprn_binary_path().empty()) GTEST_SKIP() << "aprn binary not built";
    test::TempFile arena(".aprn");
    test::TempFile cfg(".toml");
    // Each of these aborted (wrong type) or spun (wrapped capacity) before.
    for (const std::string body : {"[arena]\nsize_mb = \"x\"\n", "[arena]\nentity_capacity = -1\n",
                                   "[ingest]\nchunk_size = [1, 2]\n", "[query]\nmax_rows = true\n"}) {
        {
            std::ofstream out(cfg.path());
            out << body;
        }
        auto [rc, out] = test::run_aprn("init \"" + arena.string() + "\" --config \"" + cfg.string() + "\"");
        EXPECT_EQ(rc, 1) << body;
        EXPECT_FALSE(std::filesystem::exists(arena.path())) << body;
    }
    auto [rc, out] = test::run_aprn("init \"" + arena.string() + "\"", "APRN_ARENA_SIZE_MB=abc");
    EXPECT_EQ(rc, 1);
    EXPECT_FALSE(std::filesystem::exists(arena.path()));
    std::tie(rc, out) = test::run_aprn("init \"" + arena.string() + "\"", "APRN_HNSW_SELECTION=fast");
    EXPECT_EQ(rc, 1);
    std::tie(rc, out) = test::run_aprn("init \"" + arena.string() + "\"", "APRN_ARENA_SIZE_MB=8 APRN_ARENA_ENTITY_CAPACITY=64");
    EXPECT_EQ(rc, 0) << out;
    std::filesystem::remove(arena.path());
    // A file whose [arena] sets only the capacity no longer hides the size
    // override (it was silently 256 MiB).
    {
        std::ofstream o(cfg.path());
        o << "[arena]\nentity_capacity = 64\n";
    }
    std::tie(rc, out) = test::run_aprn("init \"" + arena.string() + "\" --config \"" + cfg.string() + "\"",
                                       "APRN_ARENA_SIZE_MB=8");
    EXPECT_EQ(rc, 0) << out;
    EXPECT_NE(out.find("Size:     8 MiB"), std::string::npos) << out;
    EXPECT_NE(out.find("Capacity: 64 entities"), std::string::npos) << out;
}
#endif

// ---------------------------------------------------------------------------
// T17: numeric command-line options read their whole argument
// ---------------------------------------------------------------------------

TEST(CliArgs, WholeNumbersAreDigitsOnlyAndInRange)
{
    EXPECT_EQ(util::whole_arg("-k", "5", 1, 10), 5u);
    EXPECT_EQ(util::whole_arg("-k", "10", 1, 10), 10u);
    EXPECT_EQ(util::whole_arg("--seed", "18446744073709551615", 0, UINT64_MAX), UINT64_MAX);
    EXPECT_EQ(util::whole_arg("--top", "007", 0, 10), 7u);
    // atoi, stoul and strtol took each of these, in part or wrapped.
    for (const char* bad : {"", "abc", "5x", "-1", "+5", " 5", "5 ", "3.5", "1e3", "0x10", "-0",
                            "18446744073709551616", "99999999999999999999"}) {
        EXPECT_THROW((void)util::whole_arg("-k", bad, 0, UINT64_MAX), std::invalid_argument) << bad;
    }
    EXPECT_THROW((void)util::whole_arg("-k", "0", 1, 10), std::invalid_argument);
    EXPECT_THROW((void)util::whole_arg("-k", "11", 1, 10), std::invalid_argument);
    try {
        (void)util::whole_arg("--dim", "abc", 1, 1048576);
        ADD_FAILURE();
    } catch (const std::invalid_argument& e) {
        EXPECT_STREQ(e.what(), "--dim takes a whole number from 1 to 1048576 (got 'abc')");
    }
    try {
        (void)util::whole_arg("--dim", std::string(100, '9'), 1, 2);
        ADD_FAILURE();
    } catch (const std::invalid_argument& e) {
        EXPECT_NE(std::string(e.what()).find("..."), std::string::npos) << e.what();  // shortened
    }
}

TEST(CliArgs, RealNumbersAreWholeFiniteAndInRange)
{
    EXPECT_DOUBLE_EQ(util::real_arg("--target", "0.95", 0.0, 1.0, true), 0.95);
    EXPECT_DOUBLE_EQ(util::real_arg("--target", "1", 0.0, 1.0, true), 1.0);
    EXPECT_DOUBLE_EQ(util::real_arg("--weight", "2.5e-1", 0.0, 10.0, true), 0.25);
    EXPECT_DOUBLE_EQ(util::real_arg("--below", "0", 0.0, 1.0), 0.0);  // closed below
    for (const char* bad : {"", "abc", "0.5x", " 0.5", "\t0.5", "0.5 ", "nan", "inf", "-inf", "1e400"}) {
        EXPECT_THROW((void)util::real_arg("--target", bad, 0.0, 1.0, true), std::invalid_argument) << bad;
    }
    EXPECT_THROW((void)util::real_arg("--target", "0", 0.0, 1.0, true), std::invalid_argument);  // open below
    EXPECT_THROW((void)util::real_arg("--target", "-0.1", 0.0, 1.0), std::invalid_argument);
    EXPECT_THROW((void)util::real_arg("--target", "1.0000001", 0.0, 1.0), std::invalid_argument);
    try {
        (void)util::real_arg("--target", "2", 0.0, 1.0, true);
        ADD_FAILURE();
    } catch (const std::invalid_argument& e) {
        EXPECT_STREQ(e.what(), "--target takes a number above 0 up to 1 (got '2')");
    }
}

#ifndef _WIN32
TEST(CliArgs, HostileNumericOptionsEndWithAStatusNotACrash)
{
    if (test::aprn_binary_path().empty()) GTEST_SKIP() << "aprn binary not built";
    test::TempFile arena(".aprn");
    test::TempFile doc(".txt");
    {
        std::ofstream out(doc.path());
        for (int i = 0; i < 12; ++i) out << "river " << i << " carries silt to the delta every season\n\n";
    }
    auto [rc, out] = test::run_aprn("ingest \"" + doc.string() + "\" -o \"" + arena.string() + "\" --dim 8",
                                    "APRN_ARENA_SIZE_MB=8 APRN_ARENA_ENTITY_CAPACITY=256");
    ASSERT_EQ(rc, 0) << out;
    const std::string a = "\"" + arena.string() + "\"";
    test::TempFile never_made(".aprn");  // a refused ingest must not create it
    struct Case {
        std::string args;
        int status;
        std::string says;  // the refusal names what went wrong
    };
    // render -w -1 crashed (SIGSEGV) and -h -1 hung; the others took
    // garbage as 0, a prefix, or a wrapped huge count.
    const std::vector<Case> cases = {
        {"render " + a + " -w -1", 1, "-w takes a whole number from 1 to 4096"},
        {"render " + a + " -h 99999999999999999999", 1, "-h takes a whole number from 1 to 4096"},
        {"render " + a + " --width 4097", 1, "(got '4097')"},
        {"recall " + a + " -k abc", 1, "-k takes a whole number"},
        {"recall " + a + " --samples -1", 1, "--samples takes"},
        {"recall " + a + " --ef 16,,32", 1, "--ef takes"},
        {"recall " + a + " --target nan", 1, "--target takes a number above 0 up to 1"},
        {"graph-quality " + a + " --seed 5x", 1, "--seed takes"},
        {"graph build " + a + " --neighbors -1", 2, "--neighbors takes a whole number from 1 to 65535"},
        {"graph build " + a + " --name p --repair 16 --repair-below abc", 2, "--repair-below takes"},
        {"ingest \"" + doc.string() + "\" -o \"" + never_made.string() + "\" --dim -1", 1, "--dim takes a whole number from 1 to 1048576"},
        {"ingest \"" + doc.string() + "\" -o \"" + never_made.string() + "\" --dim 8 --threads 0", 1, "--threads takes a whole number from 1"},
        {"link " + a + " 1 2 --weight 5x", 1, "--weight takes a number above 0"},
        {"link " + a + " 1 2 --weight inf", 1, "(got 'inf')"},
        {"cite " + a + " -1", 1, "not an entity id"},
        {"cite " + a + " \" 5\"", 1, "not an entity id"},
        {"resize " + a + " 4294967297", 1, "the size in MiB takes a whole number from 1 to 67108864"},
        {"resize " + a + " 99999999999999999999", 1, "the size in MiB takes"},
        {"plan --passages 10 --dim 4294967297", 1, "--dim takes a whole number from 0 to 4294967295"},
        {"query " + a + " x.bin -k 0", 1, "-k takes a whole number from 1 to 65535"},
        {"query " + a + " x.bin --bogus", 1, "unknown option: --bogus"},
        {"analyze \"" + doc.string() + "\" --bogus", 1, "unknown option: --bogus"},
        // Arguments that were ignored, or (tag) stored as data.
        {"render " + a + " --bogus", 1, "unexpected argument: --bogus"},
        {"render " + a + " " + a, 1, "unexpected argument"},
        {"render " + a + " -w", 1, "unexpected argument: -w"},
        {"info " + a + " extra", 1, "usage: aprn info"},
        {"resize " + a + " 16 extra", 1, "usage: aprn resize"},
        {"tag " + a + " 1 keep --json", 1, "a tag cannot start with --"},
    };
    for (const auto& c : cases) {
        std::tie(rc, out) = test::run_aprn(c.args, {}, /*with_stderr=*/true);
        EXPECT_EQ(rc, c.status) << c.args << "\n" << out;
        EXPECT_NE(out.find(c.says), std::string::npos) << c.args << "\n" << out;
    }
    EXPECT_FALSE(std::filesystem::exists(never_made.path()));
    // The arena is untouched by the refused resizes, and in-range values work.
    std::tie(rc, out) = test::run_aprn("render " + a + " -w 4096 -h 8");
    EXPECT_EQ(rc, 0) << out;
    std::tie(rc, out) = test::run_aprn("recall " + a + " -k 3 --samples 4 --ef 8,16 --target 0.5");
    EXPECT_EQ(rc, 0) << out;
    // --config before the path: info read "--config" as the arena.
    test::TempFile cfg(".toml");
    { std::ofstream(cfg.path()) << "[arena]\nsize_mb = 8\n"; }
    std::tie(rc, out) = test::run_aprn("info --config \"" + cfg.string() + "\" " + a);
    EXPECT_EQ(rc, 0) << out;
    std::tie(rc, out) = test::run_aprn("tag " + a + " 1");
    EXPECT_EQ(out, "(no tags)\n");  // the refused tag list was not written
}
#endif

#ifndef _WIN32
TEST(CliArgs, TheShellAndTheDashboardNameTheirArenaAndNeedNoTerminalToRefuse)
{
    if (test::aprn_binary_path().empty()) GTEST_SKIP() << "aprn binary not built";
    test::TempFile arena(".aprn");
    test::TempFile doc(".txt");
    { std::ofstream(doc.path()) << "a river carries silt\n\nthe delta grows\n\nreeds hold the bank\n"; }
    auto [rc, out] = test::run_aprn("ingest \"" + doc.string() + "\" -o \"" + arena.string() + "\" --dim 8",
                                    "APRN_ARENA_SIZE_MB=8 APRN_ARENA_ENTITY_CAPACITY=64");
    ASSERT_EQ(rc, 0) << out;
    const std::string a = "\"" + arena.string() + "\"";
    // A path without -f opened the demo graph.
    std::tie(rc, out) = test::run_aprn("shell " + a + " < /dev/null", {}, true);
    EXPECT_EQ(rc, 1) << out;
    EXPECT_NE(out.find("unexpected argument"), std::string::npos) << out;
    EXPECT_NE(out.find("name the arena with -f"), std::string::npos) << out;

    // Piped lines: a LIMIT past 2^64 aborted the shell (std::out_of_range
    // from stoll); :tui waited for a terminal that was not there.
    test::TempFile script(".cql");
    { std::ofstream(script.path()) << ":tui\nSELECT * FROM nodes LIMIT 18446744073709551616\nSTATS\n:q\n"; }
    std::tie(rc, out) = test::run_aprn("shell -f " + a + " < \"" + script.string() + "\"", {}, true);
    EXPECT_EQ(rc, 0) << out;
    EXPECT_NE(out.find("LIMIT is out of range"), std::string::npos) << out;
    EXPECT_NE(out.find("Nodes:"), std::string::npos) << out;  // the next statement ran
#ifdef APEIRON_HAS_TUI
    EXPECT_NE(out.find("the dashboard needs a terminal"), std::string::npos) << out;
    std::tie(rc, out) = test::run_aprn("tui -f " + a + " < /dev/null", {}, true);
    EXPECT_EQ(rc, 1) << out;
    EXPECT_NE(out.find("the dashboard needs a terminal"), std::string::npos) << out;
    std::tie(rc, out) = test::run_aprn("tui " + a + " < /dev/null", {}, true);
    EXPECT_EQ(rc, 1) << out;
    EXPECT_NE(out.find("name the arena with -f"), std::string::npos) << out;
#endif
    // cql named the parser's exception as an arena that failed to load.
    std::tie(rc, out) = test::run_aprn("cql -f " + a + " \"SELECT * FROM nodes LIMIT 18446744073709551616\"", {}, true);
    EXPECT_NE(out.find("LIMIT is out of range"), std::string::npos) << out;
    EXPECT_EQ(out.find("Error loading arena"), std::string::npos) << out;
}
#endif

// ---------------------------------------------------------------------------
// CQL-02 limits: statement bytes, tokens, condition depth, requested rows
// ---------------------------------------------------------------------------

TEST(QueryLimits, OversizedStatementIsRefusedBeforeParsing)
{
    auto g = ring(6);
    ExecutorContext ctx;
    ctx.graph = &g;
    ctx.limits.max_statement_bytes = 16;
    Executor exec(std::move(ctx));
    const std::string q = "SELECT * FROM nodes LIMIT 2";  // 27 bytes
    const auto r = exec.run(q);
    EXPECT_FALSE(r.success);
    EXPECT_EQ(r.status, Status::Limit);
    ASSERT_TRUE(r.error.has_value());
    EXPECT_EQ(r.error->stage, "limits");
    EXPECT_EQ(r.error->begin, 16u);
    EXPECT_EQ(r.error->end, 27u);
    EXPECT_NE(r.message.find("27 bytes"), std::string::npos) << r.message;
    EXPECT_TRUE(exec.run("STATS").success);  // a short one still runs
}

TEST(QueryLimits, TokenCountIsLimitedAtTheFirstTokenOver)
{
    auto g = ring(6);
    ExecutorContext ctx;
    ctx.graph = &g;
    ctx.limits.max_tokens = 4;
    Executor exec(std::move(ctx));
    const std::string q = "SELECT * FROM nodes LIMIT 2";
    const auto r = exec.run(q);
    EXPECT_EQ(r.status, Status::Limit);
    ASSERT_TRUE(r.error.has_value());
    EXPECT_EQ(q.substr(r.error->begin, 5), "LIMIT");  // the fifth token
}

TEST(QueryLimits, RequestedRowsAreLimitedBeforeWork)
{
    auto g = ring(6);
    ExecutorContext ctx;
    ctx.graph = &g;
    ctx.limits.max_rows = 50;
    Executor exec(std::move(ctx));
    EXPECT_EQ(exec.run("NEAREST 0 k=51").status, Status::Limit);
    EXPECT_EQ(exec.run("SELECT * FROM nodes LIMIT 51").status, Status::Limit);
    EXPECT_NE(exec.run("SELECT * FROM nodes LIMIT 50").status, Status::Limit);
    // LIMIT 0 means unlimited and asks for no particular count.
    EXPECT_TRUE(exec.run("SELECT * FROM nodes LIMIT 0").success);
}

TEST(QueryLimits, ConditionDepthIsBoundedWithoutRecursingFurther)
{
    auto g = ring(6);
    auto exec = make(&g);
    const auto nested = [](uint32_t depth) {
        return "SELECT * FROM nodes WHERE " + std::string(depth, '(') + "degree > 1" +
               std::string(depth, ')');
    };
    EXPECT_NE(exec.run(nested(kMaxConditionDepth)).status, Status::Limit);
    const auto r = exec.run(nested(kMaxConditionDepth + 1));
    EXPECT_EQ(r.status, Status::Limit);
    ASSERT_TRUE(r.error.has_value());
    EXPECT_EQ(r.error->stage, "limits");
    EXPECT_FALSE(r.error->hint.empty());
    // Far past the bound (would exhaust the stack if it recursed): refused.
    EXPECT_EQ(exec.run(nested(200'000)).status, Status::Limit);
}

TEST(QueryLimits, ZeroDisablesALimit)
{
    auto g = ring(6);
    ExecutorContext ctx;
    ctx.graph = &g;
    ctx.limits = QueryLimits{0, 0, 0};
    Executor exec(std::move(ctx));
    EXPECT_TRUE(exec.run("SELECT * FROM nodes LIMIT 2000000").success);
}

TEST(QueryLimits, ReturnedRowListsAreCutWithPartialStatus)
{
    auto g = ring(20);
    ExecutorContext ctx;
    ctx.graph = &g;
    ctx.limits.max_rows = 5;
    Executor exec(std::move(ctx));
    const auto nodes = exec.run("SELECT * FROM nodes");  // asks for no count
    EXPECT_TRUE(nodes.success);
    EXPECT_EQ(nodes.status, Status::Partial);
    ASSERT_TRUE(std::holds_alternative<std::vector<NodeRow>>(nodes.data));
    EXPECT_EQ(std::get<std::vector<NodeRow>>(nodes.data).size(), 5u);
    EXPECT_NE(nodes.message.find("5 of 20 rows returned"), std::string::npos) << nodes.message;
    EXPECT_NE(nodes.format_json().find("\"status\":\"partial\""), std::string::npos);

    const auto edges = exec.run("SELECT * FROM edges");
    EXPECT_EQ(edges.status, Status::Partial);
    ASSERT_TRUE(std::holds_alternative<std::vector<EdgeRow>>(edges.data));
    EXPECT_EQ(std::get<std::vector<EdgeRow>>(edges.data).size(), 5u);

    // Within the limit nothing changes.
    const auto few = exec.run("SELECT * FROM nodes LIMIT 3");
    EXPECT_EQ(few.status, Status::Ok);
    EXPECT_EQ(std::get<std::vector<NodeRow>>(few.data).size(), 3u);
}

TEST(QueryLimits, GraphResultsOverTheLimitAreRefusedNotCut)
{
    auto g = ring(20);
    ExecutorContext ctx;
    ctx.graph = &g;
    ctx.limits.max_rows = 4;
    Executor exec(std::move(ctx));
    const auto r = exec.run("SUBGRAPH 0 depth=3");  // 7 nodes on a ring
    EXPECT_FALSE(r.success);
    EXPECT_EQ(r.status, Status::Limit);
    ASSERT_TRUE(r.error.has_value());
    EXPECT_EQ(r.error->stage, "execute");
    EXPECT_FALSE(r.error->hint.empty());
    EXPECT_TRUE(std::holds_alternative<std::monostate>(r.data));
    EXPECT_EQ(exec.run("SUBGRAPH 0 depth=1").status, Status::Ok);  // 3 nodes
}

TEST(QueryLimits, ConfiguredConditionDepth)
{
    auto g = ring(6);
    const auto nested = [](uint32_t depth) {
        return "SELECT * FROM nodes WHERE " + std::string(depth, '(') + "degree > 1" +
               std::string(depth, ')');
    };
    {
        ExecutorContext ctx;
        ctx.graph = &g;
        ctx.limits.max_ast_depth = 3;
        Executor exec(std::move(ctx));
        EXPECT_NE(exec.run(nested(3)).status, Status::Limit);
        const auto r = exec.run(nested(4));
        EXPECT_EQ(r.status, Status::Limit);
        EXPECT_NE(r.message.find("deeper than 3"), std::string::npos) << r.message;
        ASSERT_TRUE(r.error.has_value());
        EXPECT_NE(r.error->hint.find("query.max_ast_depth"), std::string::npos);
    }
    {
        ExecutorContext ctx;
        ctx.graph = &g;
        ctx.limits.max_ast_depth = 0;  // the ceiling, never unbounded
        Executor exec(std::move(ctx));
        EXPECT_NE(exec.run(nested(kMaxConditionDepthCeiling)).status, Status::Limit);
        EXPECT_EQ(exec.run(nested(kMaxConditionDepthCeiling + 1)).status, Status::Limit);
    }
}

// ---------------------------------------------------------------------------
// PATHFIND failures keep a typed diagnostic (review 7fea3c6 finding 10)
// ---------------------------------------------------------------------------

TEST(PathfindStatus, IterationCapIsLimitWithDiagnosticAndNoRoute)
{
    auto g = ring(6);  // two equal routes from 0 to 3
    auto exec = make(&g);
    const auto r = exec.run("PATHFIND 0 TO 3 iterations=1");
    ASSERT_FALSE(r.success) << r.message;
    EXPECT_EQ(r.status, Status::Limit);
    ASSERT_TRUE(r.error.has_value());
    EXPECT_NE(r.error->hint.find("iterations="), std::string::npos);
    const auto* p = std::get_if<PathResult>(&r.data);
    ASSERT_NE(p, nullptr) << "the typed diagnostic was dropped";
    EXPECT_EQ(p->status, "not_converged");
    EXPECT_EQ(p->iterations, 1u);
    EXPECT_TRUE(p->path.empty());  // never an unverified route
    EXPECT_EQ(p->hops, 0u);
    // Enough updates: found, status ok.
    const auto ok = exec.run("PATHFIND 0 TO 3 iterations=2000");
    EXPECT_TRUE(ok.success) << ok.message;
    EXPECT_EQ(ok.status, Status::Ok);
}

// ---------------------------------------------------------------------------
// HOMOLOGY radius semantics (spec TDA-01, Part 15; review 7fea3c6 finding 09)
// ---------------------------------------------------------------------------

TEST(HomologyRadius, OmittedZeroAndNegativeAreDistinct)
{
    auto g = ring(6);  // unit-length edges
    auto exec = make(&g);
    const auto full = exec.run("HOMOLOGY");
    ASSERT_TRUE(full.success) << full.message;
    const auto& f = std::get<HomologyResult>(full.data);
    EXPECT_EQ(f.betti_0, 1u);  // the ring is connected over the full range

    const auto zero = exec.run("HOMOLOGY threshold=0");
    ASSERT_TRUE(zero.success) << zero.message;
    const auto& z = std::get<HomologyResult>(zero.data);
    EXPECT_EQ(z.betti_0, 6u);  // grade zero: no edge has entered
    EXPECT_EQ(z.requested_radius, 0.0f);
    EXPECT_EQ(z.edges, 0u);

    // -1 stays the v1 spelling of the full range; other negatives fail.
    const auto legacy = exec.run("HOMOLOGY threshold=-1");
    ASSERT_TRUE(legacy.success);
    EXPECT_EQ(std::get<HomologyResult>(legacy.data).betti_0, 1u);
    const auto bad = exec.run("HOMOLOGY threshold=-2");
    EXPECT_FALSE(bad.success);
    EXPECT_EQ(bad.status, Status::InvalidInput);
}

// ---------------------------------------------------------------------------
// The typed C call's argument contract (spec v1.1 API-02)
// ---------------------------------------------------------------------------

TEST(TypedCApi, OutIsClearedAndBadArgumentsAreInvalidInput)
{
    char sentinel = 'x';
    char* out = &sentinel;  // garbage the call must overwrite
    EXPECT_EQ(aprn_session_cql_status(nullptr, "STATS", 5, 0, 0, &out), APRN_E_INVALID_INPUT);
    EXPECT_EQ(out, nullptr);
    EXPECT_EQ(aprn_session_cql_status(nullptr, "STATS", 5, 0, 0, nullptr), APRN_E_INVALID_INPUT);
    out = &sentinel;
    EXPECT_EQ(aprn_session_cql_status(nullptr, nullptr, 3, 0, 0, &out), APRN_E_INVALID_INPUT);
    EXPECT_EQ(out, nullptr);
    const char with_nul[] = {'S', 'T', '\0', 'S'};
    EXPECT_EQ(aprn_session_cql_status(nullptr, with_nul, sizeof(with_nul), 0, 0, &out),
              APRN_E_INVALID_INPUT);
    EXPECT_NE(std::string(aprn_last_error()).find("embedded NUL"), std::string::npos);
    EXPECT_EQ(aprn_session_cql_status(nullptr, "STATS", 5, 0x100, 0, &out),
              APRN_E_INVALID_INPUT);
    EXPECT_NE(std::string(aprn_last_error()).find("effect bits"), std::string::npos);
}

TEST(TypedCApi, StatusNamesMatchTheEngine)
{
    for (int code = -9; code <= 2; ++code) {  // every defined status
        EXPECT_STREQ(aprn_status_name(code), status_name(static_cast<Status>(code))) << code;
    }
    EXPECT_STREQ(aprn_status_name(42), "unknown");
}

TEST(QueryLimits, PlanWorkIsEstimatedAndRefusedBeforeAnyComputation)
{
    auto g = ring(6);  // 6 nodes, 12 arcs
    for (const uint64_t cap : {6ull, 479ull, 480ull, 0ull}) {
        SCOPED_TRACE("max_plan_work=" + std::to_string(cap));
        ExecutorContext ctx;
        ctx.graph = &g;
        ctx.limits.max_plan_work = cap;
        Executor exec(std::move(ctx));
        const auto over = [&](const char* q) { return exec.run(q).status == Status::Limit; };
        const bool unlimited = cap == 0;
        EXPECT_FALSE(over("SELECT * FROM nodes"));                     // 6
        EXPECT_EQ(over("SELECT * FROM edges"), !unlimited && cap < 12);  // 12 arcs
        EXPECT_EQ(over("MATCH (n)-[r]-(m)"), !unlimited && cap < 12);
        // Exact layout: 10 x (6^2 + 12) = 480; Barnes-Hut: 10 x (6 x 4 + 12) = 360.
        EXPECT_EQ(over("LAYOUT iterations=10"), !unlimited && cap < 480);
        EXPECT_EQ(over("LAYOUT algorithm=bh iterations=10"), !unlimited && cap < 360);
    }
    ExecutorContext ctx;
    ctx.graph = &g;
    ctx.limits.max_plan_work = 100;
    Executor exec(std::move(ctx));
    const auto r = exec.run("LAYOUT iterations=10");
    EXPECT_FALSE(r.success);
    EXPECT_TRUE(std::holds_alternative<std::monostate>(r.data));  // nothing computed
    ASSERT_TRUE(r.error.has_value());
    EXPECT_EQ(r.error->stage, "plan");
    EXPECT_NE(r.message.find("about 480 units"), std::string::npos) << r.message;
    EXPECT_NE(r.message.find("query.max_plan_work"), std::string::npos) << r.message;
    EXPECT_NE(r.error->hint.find("algorithm=bh"), std::string::npos);
}
