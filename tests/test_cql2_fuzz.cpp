// CQL dialect 2 under hostile input (spec CQL-02: every failure is one typed
// diagnostic at one stage; the size limits bound the work). Seeded
// mutations of every golden request, and a few hand-made extremes, go
// through check(); each must return within a bound, without throwing,
// either a checked script or one documented diagnostic whose span lies in
// the text. A script that checks must normalize to text that checks again
// and normalizes to itself.
#include "apeiron/query/Cql2.hpp"

#include <gtest/gtest.h>

#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <functional>
#include <fstream>
#include <random>
#include <set>
#include <string>
#include <vector>

namespace {

using namespace apeiron::query::cql2;

std::vector<std::string> seeds() {
    std::vector<std::string> out;
    std::ifstream in(std::filesystem::path(APEIRON_SOURCE_DIR) / "contracts/golden/fieldnotes.cql");
    for (std::string line; std::getline(in, line);)
        if (!line.empty() && line[0] != '#') out.push_back(line);
    for (const char* extra :
         {"SELECT id, metadata[\"year\"] WHERE (degree > 2 AND NOT (metadata[\"kind\"] = \"note\" OR id < 4)) "
          "ORDER BY degree DESC LIMIT 5",
          "EXPLAIN budget=3 PATHFIND 0 TO 7 mode=shortest",
          "FORK a FROM base; USE a; EXCLUDE PASSAGE \"3\"; UNDO; REDO; DISCARD a",
          "COMPARE a WITH base measures=\"edges,communities\"",
          "SUBSTITUTE matches k=2", "HELP SEARCH"})
        out.emplace_back(extra);
    return out;
}

const std::set<std::string> kCodes = {
    "SYNTAX",     "ENCODING",        "DUPLICATE_OPTION", "UNKNOWN_OPTION", "TYPE",     "RANGE",
    "WRONG_MODE", "UNKNOWN_FIELD",   "UNKNOWN_FUNCTION", "UNDEFINED_NAME", "NAME_IN_USE",
    "RESERVED_NAME", "IMMUTABLE_BASELINE", "UNSUPPORTED", "CAPABILITY", "LIMIT", "REQUIRED",
    "AMBIGUOUS",  "DESTINATION_EXISTS", "NOT_FOUND"};
const std::set<std::string> kStages = {"lex", "parse", "validate", "plan"};

const std::vector<std::string> kTokens = {
    " ",  ";",  ",",  "(",  ")",  "[",  "]",  "=",  "<>", "!=", "<=", ">", "\"", "'", "\\", "|",  "*", ".",
    "-",  "AS", "TO", "FROM", "WITH", "AND", "OR", "NOT", "WHERE", "LIMIT", "SELECT", "EXPLAIN", "SEARCH",
    "NEAREST", "PATHFIND", "HOMOLOGY", "FORK", "USE", "APPLY", "COMPARE", "SUBSTITUTE", "SAVE", "base",
    "k=", "mode=", "budget=", "0", "-1", "1e309", "-0", "18446744073709551616", "4294967296", "nan",
    "0x10", "1.", ".5", "\"\"", "\"unterminated", "\xff", "\xc3", "\xe2\x82", "\xf0\x9f\x98\x80", "\t",
    "\n", "\r", std::string(1, '\0'), "passage:", "metadata[", "\"cursor:00\"", "AS AS", "==="};

std::string mutate(std::string s, std::mt19937_64& rng) {
    const auto pick = [&](std::size_t n) { return n == 0 ? 0 : static_cast<std::size_t>(rng() % n); };
    const int edits = 1 + static_cast<int>(rng() % 4);
    for (int e = 0; e < edits; ++e) {
        switch (rng() % 6) {
            case 0:  // delete a range
                if (!s.empty()) {
                    const auto a = pick(s.size());
                    s.erase(a, 1 + pick(std::min<std::size_t>(12, s.size() - a)));
                }
                break;
            case 1:  // insert a token
                s.insert(pick(s.size() + 1), kTokens[pick(kTokens.size())]);
                break;
            case 2:  // replace a byte
                if (!s.empty()) s[pick(s.size())] = static_cast<char>(rng() & 0xff);
                break;
            case 3:  // duplicate a slice
                if (!s.empty()) {
                    const auto a = pick(s.size());
                    const auto slice = s.substr(a, 1 + pick(16));
                    s.insert(pick(s.size() + 1), slice);
                }
                break;
            case 4:  // truncate
                s.resize(pick(s.size() + 1));
                break;
            default:  // splice two statements
                s += "; " + s.substr(pick(s.size() + 1));
                break;
        }
    }
    return s;
}

Environment env() {
    Environment e;
    e.branches.insert("a");
    e.results = {{"matches", "hits"}, {"original", "path"}, {"bridges", "proposals"}, {"rain", "hits"}};
    return e;
}

// One check: never throws, bounded, one documented outcome.
void expect_typed(const std::string& text, bool script, const std::string& origin) {
    CheckResult r;
    const auto t0 = std::chrono::steady_clock::now();
    try {
        r = check(text, script, env());
    } catch (const std::exception& e) {
        ADD_FAILURE() << "check threw " << e.what() << " on " << testing::PrintToString(text) << " (" << origin << ")";
        return;
    }
    const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0).count();
    EXPECT_LT(ms, 1000) << testing::PrintToString(text);
    if (r.error) {
        const auto& d = *r.error;
        EXPECT_TRUE(kCodes.count(d.code)) << d.code << " on " << testing::PrintToString(text);
        EXPECT_TRUE(kStages.count(d.stage)) << d.stage << " on " << testing::PrintToString(text);
        EXPECT_FALSE(d.message.empty()) << testing::PrintToString(text);
        if (d.span) {
            EXPECT_LE(d.span->begin, d.span->end) << testing::PrintToString(text);
            EXPECT_LE(d.span->end, text.size()) << d.code << " " << d.message << " on " << testing::PrintToString(text);
            EXPECT_GE(d.line, 1u) << testing::PrintToString(text);
            EXPECT_GE(d.column, 1u) << testing::PrintToString(text);
        }
        EXPECT_FALSE(diagnostic_json(d).empty());
        return;
    }
    // Checked: the statements normalize to a script that checks again, as
    // one script (so branch and name state carries as before), and
    // normalizes to itself.
    std::string once;
    for (const auto& c : r.statements) once += (once.empty() ? "" : "; ") + normalize(c.statement);
    CheckResult again;
    try {
        again = check(once, r.statements.size() > 1, env());
    } catch (const std::exception& ex) {
        ADD_FAILURE() << "check threw " << ex.what() << " on normalized " << once;
        return;
    }
    if (again.error) {
        ADD_FAILURE() << "normalized text fails " << again.error->code << " (" << again.error->message << "): " << once
                      << "\n  from " << testing::PrintToString(text);
        return;
    }
    ASSERT_EQ(again.statements.size(), r.statements.size()) << once;
    for (std::size_t i = 0; i < r.statements.size(); ++i)
        EXPECT_EQ(normalize(again.statements[i].statement), normalize(r.statements[i].statement))
            << "from " << testing::PrintToString(text);
}

}  // namespace

TEST(Cql2Fuzz, MutatedGoldenRequestsGiveOneTypedOutcome) {
    const auto base = seeds();
    ASSERT_GT(base.size(), 30u);
    // APRN_FUZZ_ROUNDS and APRN_FUZZ_SEED widen a local search; the suite
    // runs the fixed default.
    const auto env_num = [](const char* name, uint64_t fallback) {
        const char* v = std::getenv(name);
        return v && *v ? std::stoull(v) : fallback;
    };
    const uint64_t rounds = env_num("APRN_FUZZ_ROUNDS", 20000);
    std::mt19937_64 rng(env_num("APRN_FUZZ_SEED", 20261219));
    std::size_t checked = 0, refused = 0;
    for (uint64_t round = 0; round < rounds; ++round) {
        const std::string text = mutate(base[rng() % base.size()], rng);
        const bool script = rng() % 2 == 0;
        expect_typed(text, script, "round " + std::to_string(round));
        if (HasFailure()) {
            ADD_FAILURE() << "stopping at round " << round;
            return;
        }
        (check(text, script, env()).error ? refused : checked) += 1;
    }
    // Mutations should mostly be refused, but not all: some stay valid.
    EXPECT_GT(checked, rounds / 200);
    EXPECT_GT(refused, rounds / 2);
}

TEST(Cql2Fuzz, ExtremesAreRefusedWithinTheLimits) {
    const std::vector<std::string> extremes = {
        std::string(100000, '('),
        "SELECT id WHERE " + std::string(5000, '(') + "degree > 1" + std::string(5000, ')'),
        "SELECT id WHERE " + [] {
            std::string s = "degree > 1";
            for (int i = 0; i < 2000; ++i) s = "NOT " + s;
            return s;
        }(),
        "SEARCH \"" + std::string(70000, 'x') + "\"",
        [] {
            std::string s;
            for (int i = 0; i < 12000; ++i) s += "HELP; ";
            return s;
        }(),
        std::string(200000, ';'),
        "SEARCH \"a\" " + [] {
            std::string s;
            for (int i = 0; i < 30000; ++i) s += "k=1 ";
            return s;
        }(),
        std::string("SEARCH \"\0\" k=1", 15),
        "\xef\xbb\xbfSEARCH \"x\"",
        "SEARCH \"\xed\xa0\x80\"",  // a UTF-16 surrogate encoded in UTF-8
    };
    for (const auto& text : extremes)
        for (const bool script : {false, true}) expect_typed(text, script, "extreme of " + std::to_string(text.size()));
}

#ifndef _WIN32
#include "apeiron/query/Executor.hpp"
#include "apeiron/query/Parser.hpp"

#include <pthread.h>

namespace {

// Run f on a thread with a small stack (the size some hosts give secondary
// threads); a recursion that outgrows it crashes the test.
// AddressSanitizer pads every frame with redzones (several times the
// Release frame), so the same depth needs a proportionally larger stack.
#if defined(__SANITIZE_ADDRESS__)
constexpr std::size_t kStackScale = 8;
#elif defined(__has_feature)
#if __has_feature(address_sanitizer)
constexpr std::size_t kStackScale = 8;
#else
constexpr std::size_t kStackScale = 1;
#endif
#else
constexpr std::size_t kStackScale = 1;
#endif

void on_small_stack(std::function<void()> f, std::size_t bytes = 256 * 1024 * kStackScale) {
    pthread_attr_t attr;
    pthread_attr_init(&attr);
    pthread_attr_setstacksize(&attr, bytes);
    pthread_t t;
    ASSERT_EQ(pthread_create(
                  &t, &attr, [](void* p) -> void* { (*static_cast<std::function<void()>*>(p))(); return nullptr; },
                  &f),
              0);
    pthread_join(t, nullptr);
    pthread_attr_destroy(&attr);
}

} // namespace

TEST(Cql2Fuzz, NestingIsCappedAtACeilingThatFitsASmallStack) {
    // Spec CQL-02 limits AST depth. A depth of 0, or one above the ceiling,
    // means the ceiling in both dialects, and a statement at the ceiling
    // parses on a 256 KB stack. Before, dialect 2 read 0 as unbounded and
    // dialect 1's ceiling of 1024 overflowed a 1 MB stack.
    using apeiron::query::kMaxConditionDepthCeiling;
    ASSERT_EQ(kMaxAstDepthCeiling, kMaxConditionDepthCeiling);
    const auto nested = [](const std::string& head, uint32_t depth) {
        return head + std::string(depth, '(') + "degree > 1" + std::string(depth, ')');
    };
    for (const uint32_t configured : {0u, 64u, kMaxAstDepthCeiling, kMaxAstDepthCeiling + 1, 100000u}) {
        SCOPED_TRACE("max_ast_depth " + std::to_string(configured));
        const uint32_t cap = configured == 0 || configured > kMaxAstDepthCeiling ? kMaxAstDepthCeiling : configured;
        on_small_stack([&] {
            Limits l;
            l.max_ast_depth = configured;
            l.max_tokens = 1000000;
            l.max_statement_bytes = 1000000;
            // "deeper than" counts the outermost expression as a level.
            EXPECT_FALSE(check(nested("SELECT * FROM nodes WHERE ", cap - 1), false, env(), l).error);
            for (const uint32_t past : {cap, 100000u}) {
                const auto r = check(nested("SELECT * FROM nodes WHERE ", past), false, env(), l);
                ASSERT_TRUE(r.error);
                EXPECT_EQ(r.error->code, "LIMIT") << r.error->message;
            }
            std::string nots = "degree > 1";
            for (int i = 0; i < 50000; ++i) nots = "NOT " + nots;
            const auto r = check("SELECT * FROM nodes WHERE " + nots, false, env(), l);
            ASSERT_TRUE(r.error);
            EXPECT_EQ(r.error->code, "LIMIT");
        });
    }
    // Dialect 1 at its ceiling on the same stack.
    on_small_stack([&] {
        apeiron::query::ExecutorContext ctx;
        ctx.limits.max_ast_depth = 0;
        apeiron::query::Executor exec(std::move(ctx));
        const auto at = exec.run(nested("SELECT * FROM nodes WHERE ", kMaxConditionDepthCeiling));
        EXPECT_NE(at.status, apeiron::query::Status::Limit) << at.message;
        EXPECT_EQ(exec.run(nested("SELECT * FROM nodes WHERE ", 100000)).status, apeiron::query::Status::Limit);
    });
}
#endif
