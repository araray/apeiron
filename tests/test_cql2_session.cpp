// tests/test_cql2_session.cpp
// ============================================================================
// Executing CQL dialect 2 (spec v1.1 Part 15 CQL-01/02, Part 16 API-01,
// Part 14 EXP-01; S2 deliverable 17): the aprn.result/2.0 envelope, the
// check-then-run contract, named results, branches through statements, the
// SELECT tables, and the CLI (`aprn cql --dialect 2`, `aprn run`).
// ============================================================================

#include "apeiron/Apeiron.hpp"
#include "apeiron/core/Digest.hpp"
#include "apeiron/core/Metrics.hpp"
#include "apeiron/query/Cql2Session.hpp"
#include "apeiron/systems/Assertions.hpp"
#include "apeiron/systems/Branches.hpp"
#include "apeiron/systems/Lineage.hpp"
#include "apeiron/systems/Proposals.hpp"
#include "apeiron/systems/DiagramDistance.hpp"

#include "test_helpers.hpp"

#include <gtest/gtest.h>

#include <cmath>
#include <numeric>
#include <random>
#include <deque>
#include <map>
#include <filesystem>
#include <fstream>
#include <optional>
#include <sstream>
#include <string>
#include <unistd.h>

using namespace apeiron;
using namespace apeiron::query::cql2;
using apeiron::test::TempFile;

namespace {

constexpr uint32_t kDim = 8;

struct ScratchDir {
    std::filesystem::path p;
    ScratchDir() {
        p = std::filesystem::temp_directory_path() /
            ("aprn-cql2s-" + std::to_string(::getpid()) + "-" + std::to_string(reinterpret_cast<uintptr_t>(this)));
        std::filesystem::create_directories(p);
    }
    ~ScratchDir() {
        std::error_code ec;
        std::filesystem::remove_all(p, ec);
    }
    const std::filesystem::path& path() const { return p; }
};

/// The string value of the first `"key":"..."` at or after `from`.
std::string field(const std::string& json, const std::string& key, std::size_t from = 0) {
    const std::string pat = "\"" + key + "\":\"";
    const auto at = json.find(pat, from);
    if (at == std::string::npos) return {};
    const auto b = at + pat.size();
    return json.substr(b, json.find('"', b) - b);
}

/// The raw token of the first `"key":<value>` (numbers, null, true, false).
std::string token(const std::string& json, const std::string& key) {
    const std::string pat = "\"" + key + "\":";
    const auto at = json.find(pat);
    if (at == std::string::npos) return {};
    const auto b = at + pat.size();
    return json.substr(b, json.find_first_of(",}]", b) - b);
}

/// The string that starts right after `marker` and ends at the next quote.
std::string after(const std::string& json, const std::string& marker) {
    const auto at = json.find(marker);
    if (at == std::string::npos) return {};
    const auto b = at + marker.size();
    return json.substr(b, json.find('"', b) - b);
}

bool has(const std::string& s, const std::string& part) { return s.find(part) != std::string::npos; }

std::size_t count(const std::string& s, const std::string& part) {
    std::size_t n = 0;
    for (auto at = s.find(part); at != std::string::npos; at = s.find(part, at + part.size())) ++n;
    return n;
}

/// Run scripts/check_result.py on the lines; nullopt when it cannot run
/// (no python3 or no jsonschema), else its verdict.
std::optional<bool> contract_check(const std::vector<std::string>& lines, std::string* why = nullptr) {
    ScratchDir dir;
    const auto file = dir.path() / "records.jsonl";
    {
        std::ofstream out(file);
        for (const auto& l : lines) out << l << "\n";
    }
    const std::string cmd = "python3 \"" + std::string(APEIRON_SOURCE_DIR) + "/scripts/check_result.py\" \"" +
                            file.string() + "\" 2>&1";
    FILE* pipe = popen(cmd.c_str(), "r");
    if (!pipe) return std::nullopt;
    std::string out;
    char buf[1024];
    std::size_t n = 0;
    while ((n = std::fread(buf, 1, sizeof(buf), pipe)) > 0) out.append(buf, n);
    const int status = pclose(pipe);
    const int code = WIFEXITED(status) ? WEXITSTATUS(status) : -1;
    if (code == 77 || code == 127 || code == -1) return std::nullopt;
    if (why) *why = out;
    return code == 0;
}

/// Every record meets the contract, when the checker can run.
void expect_contract(const std::vector<std::string>& lines) {
    std::string why;
    const auto verdict = contract_check(lines, &why);
    if (verdict) {
        EXPECT_TRUE(*verdict) << why;
    }
}

std::vector<std::string> jsons(const RunReport& r) {
    std::vector<std::string> out;
    for (const auto& o : r.outcomes) out.push_back(o.json);
    return out;
}

/// 20 rows, one source each; a ring with chords i -> i+5 (every degree 4).
class Cql2Ring : public ::testing::Test {
protected:
    TempFile arena_file_;
    std::vector<EntityId> ent_;
    std::optional<ArenaSession> s_;

    void SetUp() override {
        core::ArenaOptions opts;
        opts.path = arena_file_.path();
        opts.size_mb = 8;
        opts.entity_capacity = 1024;
        {
            core::HyperArena arena(opts);
            std::deque<TempFile> docs;
            for (uint32_t i = 0; i < 20; ++i) {
                docs.emplace_back(".txt");
                std::ofstream(docs.back().path())
                    << "Station " << i << " logs reading " << i * 13 + 7 << " near marker " << i % 4 << ".";
            }
            systems::IngestConfig cfg;
            cfg.chunk.chunk_size = 128;
            cfg.chunk.chunk_overlap = 16;
            cfg.chunk.min_chunk_len = 16;
            cfg.build_graph = true;
            cfg.graph_k = 3;
            cfg.hnsw.dim = kDim;
            systems::IngestPipeline pipeline(arena, std::make_unique<systems::StubEmbeddingProvider>(kDim, 42), cfg);
            for (const auto& d : docs) {
                auto r = pipeline.ingest_file(d.path());
                ASSERT_TRUE(r.has_value()) << r.error();
            }
            core::Graph g = pipeline.graph();
            g.clear_edges();
            for (uint32_t i = 0; i < 20; ++i) {
                g.add_edge(i, (i + 1) % 20, 1.0f, 1.0f, core::EdgeType::Original);
                g.add_edge(i, (i + 5) % 20, 1.0f, 1.0f, core::EdgeType::Original);
            }
            for (uint32_t i = 0; i < 20; ++i) ent_.push_back(g.node_entity(i));
            auto saved = core::EdgeStore::save_graph(arena, g);
            ASSERT_TRUE(saved.ok) << saved.error;
            arena.flush();
        }
        ArenaSession::Options o;
        o.read_only = true;
        o.graph_k = 3;
        s_ = ArenaSession::open(arena_file_.string(), o);
        ASSERT_TRUE(s_.has_value());
    }

    void TearDown() override {
        s_.reset();
        std::error_code ec;
        for (const auto& p : {systems::ProposalStore::path_for(arena_file_.path()),
                              systems::AssertionLedger::path_for(arena_file_.path()),
                              systems::provenance_log_path(arena_file_.path()),
                              systems::lineage_path(arena_file_.path())})
            std::filesystem::remove(p, ec);
    }

    SessionOptions options(std::optional<std::filesystem::path> root = std::nullopt) {
        SessionOptions o;
        o.clock = [] { return std::string("2026-12-16T00:00:00Z"); };
        o.operation_prefix = "t";
        o.save_root = std::move(root);
        return o;
    }

    static const Outcome& last(const RunReport& r) { return r.outcomes.back(); }

    static RunReport ok(Session& q, std::string_view text, bool script = true) {
        auto r = q.run(text, script);
        EXPECT_TRUE(r.complete) << (r.outcomes.empty() ? std::string("no outcome") : r.outcomes.back().json);
        return r;
    }
};

}  // namespace

// ---- The envelope -----------------------------------------------------------------------

TEST_F(Cql2Ring, TheSpecScriptShapeRunsAndEveryRecordMeetsTheContract) {
    Session q(*s_, options());
    const auto r = ok(q,
                      "USE base; STATS; PATHFIND 0 TO 10 mode=shortest AS original; "
                      "PREDICT method=ch3_l2_v1 max=10 AS bridges; FORK rain FROM base; USE rain; "
                      "APPLY bridges max=1; EXPLAIN PATHFIND 0 TO 10 mode=shortest; "
                      "COMPARE rain WITH base measures=\"edges,paths,source_coverage\" reference=original; "
                      "UNDO; COMPARE rain WITH base measures=\"edges\"; USE base; DISCARD rain");
    ASSERT_EQ(r.outcomes.size(), 13u);
    ASSERT_EQ(r.statements, 13u);
    for (std::size_t i = 0; i < r.outcomes.size(); ++i) {
        const auto& o = r.outcomes[i];
        EXPECT_EQ(o.status, "OK") << o.json;
        EXPECT_EQ(o.exit_code, 0);
        EXPECT_EQ(o.statement, i);
        EXPECT_EQ(o.operation_id, "t." + std::to_string(i + 1));
        EXPECT_TRUE(o.json.starts_with("{\"schema\":\"aprn.result/2.0\",\"operation_id\":\"t." + std::to_string(i + 1) + "\""))
            << o.json;
        EXPECT_EQ(field(o.json, "at"), "2026-12-16T00:00:00Z");
        for (const auto* k : {"corpus", "snapshot", "projection", "scope", "recipe"}) {
            const auto v = field(o.json, k);
            ASSERT_EQ(v.size(), std::string(k).size() + 1 + 64) << k << " in " << o.json;
            EXPECT_TRUE(v.starts_with(std::string(k) + ":"));
        }
    }
    const std::vector<std::string> kinds = {"branch", "stats",  "path",   "proposals", "branch", "branch", "branch",
                                            "explain", "comparison", "branch", "comparison", "branch", "branch"};
    for (std::size_t i = 0; i < kinds.size(); ++i) EXPECT_EQ(r.outcomes[i].kind, kinds[i]) << i;
    // The scope names the branch: USE rain and USE base differ, the base
    // statements agree; the snapshot is the branch head.
    EXPECT_EQ(field(r.outcomes[0].json, "scope"), field(r.outcomes[1].json, "scope"));
    EXPECT_NE(field(r.outcomes[5].json, "scope"), field(r.outcomes[1].json, "scope"));
    EXPECT_NE(field(r.outcomes[6].json, "snapshot"), field(r.outcomes[5].json, "snapshot"));  // APPLY moved the head
    EXPECT_EQ(field(r.outcomes[9].json, "snapshot"), field(r.outcomes[5].json, "snapshot"));  // UNDO went back
    // The recipe digests the normalized statement and its options.
    EXPECT_NE(field(r.outcomes[2].json, "recipe"), field(r.outcomes[7].json, "recipe"));
    std::string why;
    const auto verdict = contract_check(jsons(r), &why);
    if (!verdict) GTEST_SKIP() << "python3 with jsonschema is unavailable";
    EXPECT_TRUE(*verdict) << why;
}

TEST_F(Cql2Ring, ACheckErrorRunsNothingAndHasNoContext) {
    Session q(*s_, options());
    const auto r = q.run("FORK a FROM base; PREDICT max=-1", true);
    ASSERT_EQ(r.outcomes.size(), 1u);
    EXPECT_FALSE(r.complete);
    EXPECT_EQ(r.statements, 0u);
    const auto& o = r.outcomes[0];
    EXPECT_EQ(o.status, "ERROR");
    EXPECT_EQ(o.code, "RANGE");
    EXPECT_EQ(o.exit_code, 2);
    EXPECT_EQ(o.statement, 1u);
    ASSERT_TRUE(o.diagnostic.has_value());
    EXPECT_EQ(o.diagnostic->line, 1u);
    EXPECT_TRUE(has(o.json, "\"context\":null"));
    EXPECT_TRUE(has(o.json, "\"stage\":\"validate\""));
    EXPECT_TRUE(has(o.json, "\"message\":\"max must be nonnegative\""));
    EXPECT_EQ(token(o.json, "begin"), "30");  // the bytes of -1 in the script
    EXPECT_EQ(token(o.json, "end"), "32");
    // The FORK before it never ran (CQL-01: the whole script is checked first).
    EXPECT_EQ(q.experiment().branches().size(), 1u);
    expect_contract(jsons(r));
}

TEST_F(Cql2Ring, ARuntimeErrorStopsTheScriptAndEarlierWorkStays) {
    Session q(*s_, options());
    const auto r = q.run("FORK a FROM base; USE a; UNDO; FORK b FROM base", true);
    ASSERT_EQ(r.outcomes.size(), 3u);
    EXPECT_FALSE(r.complete);
    EXPECT_EQ(r.statements, 4u);
    const auto& o = last(r);
    EXPECT_EQ(o.code, "NOTHING_TO_UNDO");
    EXPECT_EQ(o.exit_code, 6);
    EXPECT_EQ(o.statement, 2u);
    EXPECT_FALSE(has(o.json, "\"context\":null"));  // pinned: a runtime error has a context
    EXPECT_TRUE(has(o.json, "\"begin\":25,\"end\":29"));
    const auto env = q.environment();
    EXPECT_EQ(env.active, "a");
    EXPECT_TRUE(env.branches.count("a"));
    EXPECT_FALSE(env.branches.count("b"));
}

TEST_F(Cql2Ring, NamedResultsAreImmutableAcrossSubmissions) {
    Session q(*s_, options());
    ok(q, "PATHFIND 0 TO 3 AS p", false);
    const std::string first = q.result_json("p");
    ASSERT_FALSE(first.empty());
    EXPECT_EQ(q.environment().results.at("p"), "path");
    const auto r = q.run("PATHFIND 0 TO 4 AS p", false);
    EXPECT_EQ(last(r).code, "NAME_IN_USE");
    EXPECT_EQ(last(r).exit_code, 6);
    EXPECT_EQ(q.result_json("p"), first);
    EXPECT_TRUE(q.result_json("nothing").empty());
}

TEST_F(Cql2Ring, TheSessionRetainsABoundedNumberOfNamedResults) {
    auto o = options();
    o.limits.max_results = 2;
    Session q(*s_, o);
    ok(q, "STATS AS a; STATS AS b");
    const auto r = q.run("STATS AS c", false);
    EXPECT_EQ(last(r).code, "LIMIT");
    EXPECT_EQ(last(r).exit_code, 5);
}

// ---- Reads -------------------------------------------------------------------------------

TEST_F(Cql2Ring, PredictIsAReportThatRecordsNothing) {
    Session q(*s_, options());
    const auto store = systems::ProposalStore::path_for(arena_file_.path());
    auto r = ok(q, "PREDICT max=0 AS none", false);
    EXPECT_TRUE(has(last(r).json, "\"result\":{\"kind\":\"proposals\",\"rows\":[],\"evaluated\":0,\"target\":"))
        << last(r).json;
    EXPECT_TRUE(has(last(r).json, "\"work\":{\"max_work\":null,\"complete\":true,\"eligible\":0,\"next_row\":null,"))
        << last(r).json;
    r = ok(q, "PREDICT max=10 AS some", false);
    const std::string j = last(r).json;
    EXPECT_EQ(count(j, "\"edge_id\":\"edge:"), 10u);
    EXPECT_TRUE(has(j, "\"probability\":null,\"calibration\":null"));
    EXPECT_FALSE(std::filesystem::exists(store)) << "PREDICT wrote the proposal store";
    // The same request over the same evidence is the same report.
    Session q2(*s_, options());
    const auto again = ok(q2, "PREDICT max=10", false);
    const auto rows = [](const std::string& s) { return s.substr(s.find("\"result\"")); };
    EXPECT_EQ(rows(last(again).json), rows(j));
    expect_contract({j});
}

TEST_F(Cql2Ring, PredictUniversesUseTheirSeedAndPairs) {
    Session q(*s_, options());
    auto r = ok(q, "PREDICT max=100 AS all; PREDICT universe=local seed_node=0 max=100 AS local; "
                   "SELECT * FROM nodes WHERE id = 0");
    const auto& sel = last(r).json;
    const auto at0 = sel.find("[[0,\"");
    ASSERT_NE(at0, std::string::npos) << sel;
    const std::string k0 = sel.substr(at0 + 5, sel.find('"', at0 + 5) - at0 - 5);
    const std::string local = q.result_json("local");
    ASSERT_FALSE(k0.empty());
    for (auto at = local.find("\"src\":"); at != std::string::npos; at = local.find("\"src\":", at + 1)) {
        const auto src = field(local, "src", at), dst = field(local, "dst", at);
        EXPECT_TRUE(src == k0 || dst == k0) << src << " " << dst;
    }
    EXPECT_GT(count(local, "\"src\":"), 0u);
    // A rerank rescores exactly the named pairs.
    r = ok(q, "PREDICT universe=rerank pairs=local max=100", false);
    EXPECT_EQ(count(last(r).json, "\"src\":"), count(local, "\"src\":"));
}

TEST_F(Cql2Ring, PathsFollowTheContractForFoundSingletonAndMissingRoutes) {
    Session q(*s_, options());
    auto r = ok(q, "PATHFIND 0 TO 10; PATHFIND 4 TO 4; PATHFIND 0 TO 10 mode=hops; PATHFIND 0 TO 10 mode=alternatives "
                   "alternatives=3");
    EXPECT_EQ(token(r.outcomes[0].json, "hops"), "2");  // 0 -> 5 -> 10
    EXPECT_EQ(count(r.outcomes[0].json, "\"edge:"), 2u);
    EXPECT_TRUE(has(r.outcomes[1].json, "\"edges\":[],\"cost\":0,\"hops\":0,\"converged\":null"));
    EXPECT_TRUE(has(r.outcomes[2].json, "\"cost\":2,\"hops\":2"));
    EXPECT_EQ(r.outcomes[3].kind, "routes");
    EXPECT_EQ(count(r.outcomes[3].json, "\"nodes\":"), 3u);
    EXPECT_TRUE(has(r.outcomes[3].json, "\"exact\":true"));
    // Isolate row 10 in a branch: OK, empty, null cost and NO_PATH.
    r = ok(q, "FORK cut FROM base; USE cut; EXCLUDE PASSAGE \"10\"; PATHFIND 0 TO 10; PATHFIND 0 TO 10 view=baseline");
    const auto& none = r.outcomes[3];
    EXPECT_EQ(none.status, "OK");
    EXPECT_TRUE(has(none.json, "\"warnings\":[\"NO_PATH\"]"));
    EXPECT_TRUE(has(none.json, "\"nodes\":[],\"edges\":[],\"cost\":null,\"hops\":0"));
    EXPECT_TRUE(has(r.outcomes[4].json, "\"hops\":2"));  // the baseline still has the route
    std::vector<std::string> all = jsons(r);
    expect_contract(all);
}

TEST_F(Cql2Ring, RouteEdgesAreTheEdgesOfTheTable) {
    // Against the stored direction (10 -> 5 -> 0), a symmetric relation
    // keeps its id: the route's edges are rows of the edges table.
    Session q(*s_, options());
    const auto r = ok(q, "PATHFIND 10 TO 0; SELECT * FROM edges LIMIT 100");
    const std::string& path = r.outcomes[0].json;
    const std::string& table = r.outcomes[1].json;
    std::size_t seen = 0;
    for (auto at = path.find("\"edge:"); at != std::string::npos; at = path.find("\"edge:", at + 1)) {
        const std::string id = path.substr(at + 1, path.find('"', at + 1) - at - 1);
        EXPECT_TRUE(has(table, "\"" + id + "\"")) << id;
        ++seen;
    }
    EXPECT_EQ(seen, 2u);
}

TEST_F(Cql2Ring, NodesResolveByRowKeyAndNothingElse) {
    Session q(*s_, options());
    auto r = ok(q, "SELECT * FROM nodes WHERE id = 7", false);
    const std::string j = last(r).json;
    const std::string key = after(j, "[[7,\"");
    ASSERT_TRUE(key.starts_with("passage:") || key.starts_with("row:")) << key;
    r = ok(q, "PATHFIND 7 TO 7 AS byrow; PATHFIND \"" + key + "\" TO \"" + key + "\" AS bykey");
    EXPECT_TRUE(has(r.outcomes[1].json, "\"nodes\":[\"" + key + "\"]"));
    EXPECT_TRUE(has(r.outcomes[0].json, "\"nodes\":[\"" + key + "\"]"));
    r = q.run("NEAREST 20", false);
    EXPECT_EQ(last(r).code, "UNKNOWN_NODE");
    EXPECT_EQ(last(r).exit_code, 2);
    r = q.run("NEAREST \"row:" + std::string(64, 'a') + "\"", false);
    EXPECT_EQ(last(r).code, "UNKNOWN_NODE");
}

TEST_F(Cql2Ring, SearchRanksWithTheSessionEncoderInBothModes) {
    // The ring was ingested with the stub encoder, which the session also
    // has: SEARCH can encode. (Without an encoder it is UNAVAILABLE, exit
    // 4: see the CLI test.)
    Session q(*s_, options());
    const auto r = ok(q, "SEARCH \"station marker\" k=3; SEARCH \"station marker\" k=3 mode=exact; "
                         "SEARCH \"station marker\" k=3 mode=dense ef=200");
    for (const auto& o : r.outcomes) {
        EXPECT_EQ(o.kind, "hits");
        EXPECT_EQ(count(o.json, "\"rank\":"), 3u);
        EXPECT_TRUE(has(o.json, "\"metric\":\"cosine\""));
        EXPECT_TRUE(has(o.json, "\"score_kind\":\"cosine_similarity\""));
    }
    // On 20 rows the index finds the exact top 3.
    const auto rows = [](const std::string& j) { return j.substr(j.find("\"rows\""), j.find("\"candidate_count\"") - j.find("\"rows\"")); };
    EXPECT_EQ(rows(r.outcomes[0].json), rows(r.outcomes[1].json));
    expect_contract(jsons(r));
    // A masked row leaves the ranking and the next one takes its place.
    const std::string top = field(r.outcomes[0].json, "passage_id");
    const auto m = ok(q, "FORK m FROM base; USE m; EXCLUDE PASSAGE \"" + top + "\"; SEARCH \"station marker\" k=3");
    EXPECT_EQ(count(last(m).json, "\"rank\":"), 3u);
    EXPECT_FALSE(has(last(m).json, top));
}

TEST_F(Cql2Ring, RankingsOverTheFixtureEncoderCarryItsBadge) {
    // The ring was ingested with the deterministic stub: dense, hybrid and
    // NEAREST rankings say so (spec v1.1, profile mode fixture). A purely
    // lexical ranking uses no vector and does not.
    Session q(*s_, options());
    const auto r = ok(q, "SEARCH \"station marker\" k=3; SEARCH \"station marker\" k=3 mode=hybrid; "
                         "NEAREST 3 k=2; SEARCH \"station marker\" k=3 mode=lexical");
    ASSERT_EQ(r.outcomes.size(), 4u);
    const std::string badge = "\"warnings\":[\"FIXTURE: vectors from the deterministic test encoder StubEmbeddingProvider";
    for (std::size_t i = 0; i < 3; ++i) {
        EXPECT_TRUE(has(r.outcomes[i].json, badge)) << r.outcomes[i].json;
        EXPECT_EQ(r.outcomes[i].status, "OK");  // a badge, not a degradation
    }
    EXPECT_FALSE(has(r.outcomes[3].json, "FIXTURE")) << r.outcomes[3].json;
    expect_contract(jsons(r));
}

TEST_F(Cql2Ring, NearestLeavesOutItselfAndMaskedRows) {
    Session q(*s_, options());
    auto r = ok(q, "NEAREST 3 k=5", false);
    EXPECT_EQ(count(last(r).json, "\"passage_id\""), 5u);
    EXPECT_TRUE(has(last(r).json, "\"rank\":1,"));
    EXPECT_TRUE(has(last(r).json, "\"rank\":5,"));
    const std::string first = field(last(r).json, "passage_id");
    // The row itself is never its own neighbour.
    const auto self = ok(q, "SELECT * FROM nodes WHERE id = 3", false);
    const std::string key3 = after(last(self).json, "[[3,\"");
    ASSERT_TRUE(key3.starts_with("passage:")) << last(self).json;
    EXPECT_FALSE(has(last(r).json, key3));
    // Mask the nearest row in a branch: it leaves the ranking there.
    r = ok(q, "FORK m FROM base; USE m; EXCLUDE PASSAGE \"" + first + "\"; NEAREST 3 k=5");
    EXPECT_FALSE(has(last(r).json, first));
    EXPECT_EQ(count(last(r).json, "\"passage_id\""), 5u);
    expect_contract(jsons(r));
}

TEST_F(Cql2Ring, HomologySamplesBySeedWithinTheEligiblePopulation) {
    Session q(*s_, options());
    auto r = q.run("HOMOLOGY sample=21", false);
    EXPECT_EQ(last(r).code, "RANGE");
    r = ok(q, "HOMOLOGY sample=8 seed=1; HOMOLOGY sample=8 seed=1; HOMOLOGY sample=8 seed=2; HOMOLOGY max_dim=0");
    EXPECT_EQ(field(r.outcomes[0].json, "sample"), field(r.outcomes[1].json, "sample"));
    EXPECT_NE(field(r.outcomes[0].json, "sample"), field(r.outcomes[2].json, "sample"));
    EXPECT_EQ(count(r.outcomes[0].json, "\"dimension\":0"), 8u);  // one H0 bar per sampled row
    EXPECT_EQ(count(r.outcomes[3].json, "\"dimension\":0"), 20u);
    EXPECT_EQ(count(r.outcomes[3].json, "\"dimension\":1"), 0u);
    EXPECT_EQ(count(r.outcomes[3].json, "\"end_kind\":\"essential\""), 1u);  // full range: one component
    // A bounded radius censors what is alive at the cutoff.
    r = ok(q, "HOMOLOGY threshold=0", false);
    EXPECT_EQ(count(last(r).json, "\"end_kind\":\"essential\""), 0u);
    EXPECT_GT(count(last(r).json, "\"end_kind\":\"right_censored\""), 0u);
    expect_contract(jsons(r));
}

TEST_F(Cql2Ring, CommunityMapperAndConsistencyReport) {
    Session q(*s_, options());
    auto r = ok(q, "COMMUNITY seed=7; MAPPER intervals=4 min_pts=2; CONSISTENCY threshold=0.5; STATS scope=graph");
    EXPECT_EQ(count(r.outcomes[0].json, "\"community\":"), 20u);
    EXPECT_EQ(token(r.outcomes[0].json, "total"), "20");
    EXPECT_TRUE(has(r.outcomes[1].json, "\"min_affinity\":0.5,\"eps_distance\":null,\"min_pts\":2"));
    EXPECT_TRUE(has(r.outcomes[1].json, "\"overlaps\":[")) << r.outcomes[1].json;
    EXPECT_TRUE(has(r.outcomes[1].json, "\"simplices\":{\"triangles\":[")) << r.outcomes[1].json;
    EXPECT_TRUE(has(r.outcomes[1].json, "\"complete\":true")) << r.outcomes[1].json;
    EXPECT_TRUE(has(r.outcomes[2].json, "\"threshold\":0.5"));
    EXPECT_TRUE(has(r.outcomes[2].json, "\"without_inconsistency\":null"));
    EXPECT_TRUE(has(r.outcomes[3].json, "\"degree\":{\"min\":4,\"max\":4,\"mean\":4}"));
    EXPECT_TRUE(has(r.outcomes[3].json, "\"relations\":40,\"by_type\":{\"original\":40}"));
    expect_contract(jsons(r));
}

TEST_F(Cql2Ring, ListsAboveMaxRowsArePartial) {
    auto o = options();
    o.limits.max_rows = 5;
    Session q(*s_, o);
    const auto r = ok(q, "COMMUNITY", false);
    EXPECT_EQ(last(r).status, "PARTIAL");
    EXPECT_EQ(last(r).exit_code, 5);
    EXPECT_EQ(count(last(r).json, "\"community\":"), 5u);
    EXPECT_TRUE(has(last(r).json, "\"warnings\":[\"ROWS_CUT: 5 of 20"));
    expect_contract(jsons(r));
}

// ---- SELECT ---------------------------------------------------------------------------------

TEST_F(Cql2Ring, SelectHasNullLogicLimitsAndStableRows) {
    Session q(*s_, options());
    auto r = ok(q,
                "SELECT * FROM nodes WHERE community = 0; SELECT * FROM nodes WHERE NOT community = 0; "
                "SELECT * FROM nodes WHERE missing(\"community\") LIMIT 3; SELECT * FROM nodes LIMIT 0; "
                "SELECT * FROM edges WHERE src = 0 OR affinity >= 1 LIMIT 100");
    EXPECT_TRUE(has(r.outcomes[0].json, "\"rows\":[],\"total\":0"));
    EXPECT_TRUE(has(r.outcomes[1].json, "\"rows\":[],\"total\":0"));  // NOT unknown is unknown
    EXPECT_TRUE(has(r.outcomes[2].json, "\"total\":20,\"limit\":3"));
    EXPECT_EQ(count(r.outcomes[2].json, ",null]"), 3u);
    EXPECT_TRUE(has(r.outcomes[3].json, "\"columns\":[\"id\",\"passage_id\",\"degree\",\"community\"],\"rows\":[],\"total\":20,\"limit\":0"));
    EXPECT_TRUE(has(r.outcomes[4].json, "\"total\":40"));  // one row per logical edge
    // A committed store does not know the input ranks (GRA-02): null.
    EXPECT_EQ(count(r.outcomes[4].json, "\"evidence\",null,null]"), 40u);
    // After COMMUNITY on this branch and head, labels are known.
    r = ok(q, "COMMUNITY; SELECT * FROM nodes WHERE missing(\"community\"); SELECT * FROM nodes WHERE connected_to(0) "
              "AND NOT isolated()");
    EXPECT_TRUE(has(r.outcomes[1].json, "\"total\":0"));
    EXPECT_TRUE(has(r.outcomes[2].json, "\"total\":4"));
    for (const auto* n : {"[1,", "[5,", "[15,", "[19,"}) EXPECT_TRUE(has(r.outcomes[2].json, n)) << n;
    expect_contract(jsons(r));
}

TEST_F(Cql2Ring, ImplicitResultsDoNotSurviveAHeadChange) {
    Session q(*s_, options());
    auto r = ok(q, "PREDICT max=5 AS p; FORK b FROM base; USE b; COMMUNITY; SELECT * FROM nodes WHERE missing(\"community\")");
    EXPECT_TRUE(has(last(r).json, "\"total\":0"));
    r = ok(q, "APPLY p max=1; SELECT * FROM nodes WHERE missing(\"community\")");
    EXPECT_TRUE(has(last(r).json, "\"total\":20"));
    EXPECT_TRUE(has(last(r).json, "STALE_IMPLICIT_RESULT"));
    // Proposals of base are not this branch's latest.
    r = ok(q, "SELECT * FROM proposals", false);
    EXPECT_TRUE(has(last(r).json, "NO_CURRENT_RESULT"));
}

TEST_F(Cql2Ring, EvidenceAndEdgesShowBranchDispositions) {
    Session q(*s_, options());
    auto r = ok(q, "PREDICT max=5 AS p; FORK b FROM base; USE b; APPLY p max=1; "
                   "SELECT * FROM edges WHERE disposition = \"overlay\"; EXCLUDE PASSAGE \"3\"; "
                   "SELECT * FROM evidence WHERE status = \"excluded\"; SELECT * FROM nodes LIMIT 100");
    EXPECT_TRUE(has(r.outcomes[4].json, "\"total\":1"));
    EXPECT_TRUE(has(r.outcomes[4].json, "\"inferred\",\"hallucinated\""));
    EXPECT_TRUE(has(r.outcomes[6].json, "\"total\":1"));
    EXPECT_TRUE(has(r.outcomes[7].json, "\"total\":19"));
    EXPECT_FALSE(has(r.outcomes[7].json, "[3,"));
}

// ---- Branches -------------------------------------------------------------------------------

TEST_F(Cql2Ring, ApplyChangesOnlyTheBranchAndANoopLeavesNoUndo) {
    Session q(*s_, options());
    auto r = ok(q, "PREDICT max=10 AS p; FORK b FROM base; USE b; APPLY p max=0");
    EXPECT_TRUE(has(last(r).json, "\"changed\":false"));
    r = q.run("UNDO", false);
    EXPECT_EQ(last(r).code, "NOTHING_TO_UNDO");
    r = ok(q, "APPLY p max=1; STATS");
    EXPECT_TRUE(has(r.outcomes[0].json, "\"changed\":true"));
    EXPECT_EQ(count(r.outcomes[0].json, "\"applied\":[\"pset:"), 1u);
    EXPECT_TRUE(has(r.outcomes[1].json, "\"overlay\":1"));
    r = ok(q, "USE base; STATS");
    EXPECT_TRUE(has(last(r).json, "\"overlay\":0"));
    // The base is read-only, checked before anything runs.
    r = q.run("APPLY p", false);
    EXPECT_EQ(last(r).code, "IMMUTABLE_BASELINE");
    EXPECT_TRUE(has(last(r).json, "\"context\":null"));
}

TEST_F(Cql2Ring, CompareDescribesTheNamedBranchAgainstTheOther) {
    Session q(*s_, options());
    auto r = ok(q, "PATHFIND 0 TO 10 AS ref; PREDICT max=10 AS p; FORK b FROM base; USE b; APPLY p max=1; "
                   "COMPARE b WITH base measures=\"edges,paths,source_coverage\" reference=ref; "
                   "COMPARE base WITH b");
    const auto& ab = r.outcomes[5].json;
    const auto& ba = r.outcomes[6].json;
    EXPECT_TRUE(has(ab, "\"left\":\"b\",\"right\":\"base\""));
    EXPECT_EQ(count(ab.substr(ab.find("\"added\""), ab.find("\"removed\"") - ab.find("\"added\"")), "\"edge_id\""), 1u);
    EXPECT_TRUE(has(ab, "\"removed\":[]"));
    EXPECT_TRUE(has(ab, "\"disposition\":\"overlay\""));
    EXPECT_TRUE(has(ba, "\"added\":[]"));
    EXPECT_TRUE(has(ba, "\"paths\":null,\"source_coverage\":null"));
    expect_contract(jsons(r));
}

TEST_F(Cql2Ring, ExcludeTakesRowsKeysAndEdgeIds) {
    Session q(*s_, options());
    auto r = ok(q, "FORK b FROM base; USE b; SELECT * FROM edges WHERE relation = \"original\" LIMIT 1");
    const std::string e = "edge:" + after(last(r).json, "[[\"edge:");
    ASSERT_TRUE(e.starts_with("edge:")) << e;
    r = ok(q, "EXCLUDE EDGE \"" + e + "\"; SELECT * FROM edges LIMIT 100; EXCLUDE EDGE \"2-3\"; STATS");
    EXPECT_TRUE(has(r.outcomes[1].json, "\"total\":39"));
    EXPECT_FALSE(has(r.outcomes[1].json, e));
    EXPECT_TRUE(has(r.outcomes[3].json, "\"relations\":38"));
    r = q.run("EXCLUDE EDGE \"edge:" + std::string(64, '0') + "\"", false);
    EXPECT_EQ(last(r).code, "INVALID_TARGET");
    r = q.run("EXCLUDE EDGE \"0-99\"", false);
    EXPECT_EQ(last(r).code, "INVALID_TARGET");
    r = ok(q, "SELECT * FROM evidence LIMIT 1", false);
    const std::string j = last(r).json;
    const std::string fam = "family:" + after(j, "\"family:");
    ASSERT_TRUE(fam.starts_with("family:")) << j;
    r = ok(q, "EXCLUDE FAMILY \"" + fam + "\"", false);
    EXPECT_EQ(count(last(r).json, "\"masked_rows\":[\""), 1u);
}

TEST_F(Cql2Ring, ExplainRunsTheReadAndReturnsItsTrail) {
    Session q(*s_, options());
    auto r = ok(q, "PREDICT max=10 AS p; FORK b FROM base; USE b; APPLY p max=1; EXPLAIN PATHFIND 0 TO 10");
    const std::string j = last(r).json;
    EXPECT_EQ(last(r).kind, "explain");
    EXPECT_TRUE(has(j, "\"plan\":{\"operation\":\"PATHFIND\",\"branch\":\"b\",\"view\":\"current\",\"effect\":\"compute\""));
    EXPECT_TRUE(has(j, "\"trail\":[\"view: branch b"));
    EXPECT_TRUE(has(j, "\"result\":{\"kind\":\"path\""));
    EXPECT_TRUE(has(j, "objective: shortest (length)"));
    r = q.run("EXPLAIN APPLY p", false);
    EXPECT_EQ(last(r).code, "SYNTAX");
    expect_contract({j});
}

TEST_F(Cql2Ring, SaveWritesANewFileUnderTheGrantedRoot) {
    ScratchDir dir;
    Session q(*s_, options(dir.path()));
    auto r = ok(q, "PATHFIND 0 TO 10 AS r; FORK b FROM base; SAVE r AS \"r.json\"; SAVE b AS \"b.json\"");
    const auto body = [](const std::filesystem::path& p) {
        std::ifstream in(p, std::ios::binary);
        std::ostringstream s;
        s << in.rdbuf();
        return s.str();
    };
    const std::string saved = body(dir.path() / "r.json");
    EXPECT_EQ(saved, q.result_json("r") + "\n");
    EXPECT_EQ(field(r.outcomes[2].json, "digest"), "sha256:" + core::to_hex(core::Sha256::of(saved)));
    EXPECT_TRUE(has(r.outcomes[2].json, "\"source\":\"result\""));
    EXPECT_TRUE(has(r.outcomes[3].json, "\"source\":\"branch\""));
    EXPECT_TRUE(body(dir.path() / "b.json").starts_with("{\"format\":\"aprn/experiment/1\""));
    EXPECT_EQ(token(r.outcomes[2].json, "bytes"), std::to_string(saved.size()));
    // An existing file is refused before anything runs; so is escaping the root.
    r = q.run("STATS AS x; SAVE x AS \"r.json\"", true);
    EXPECT_EQ(last(r).code, "DESTINATION_EXISTS");
    EXPECT_EQ(r.statements, 0u);
    r = q.run("STATS AS y; SAVE y AS \"../y.json\"", true);
    EXPECT_EQ(last(r).code, "CAPABILITY");
    Session none(*s_, options());
    r = none.run("STATS AS z; SAVE z AS \"z.json\"", true);
    EXPECT_EQ(last(r).code, "CAPABILITY");
    EXPECT_EQ(last(r).exit_code, 4);
}

TEST_F(Cql2Ring, RestoreReopensASavedBranchInAnotherSession) {
    ScratchDir dir;
    {
        Session q(*s_, options(dir.path()));
        ok(q, "FORK b FROM base; USE b; EXCLUDE PASSAGE \"3\"; EXCLUDE EDGE \"5-6\"; SAVE b AS \"b.json\"");
    }
    Session q(*s_, options(dir.path()));
    auto r = ok(q, "RESTORE c FROM \"b.json\"; USE c; PATHFIND 0 TO 10");
    const std::string j = r.outcomes[0].json;
    EXPECT_EQ(r.outcomes[0].kind, "restored");
    EXPECT_TRUE(has(j, "\"branch\":\"c\",\"saved_branch\":\"b\"")) << j;
    EXPECT_TRUE(has(j, "\"operations\":2")) << j;
    EXPECT_TRUE(has(j, "\"roles\":[\"masked\"")) << j;
    EXPECT_TRUE(has(j, "\"unlinked\"")) << j;
    std::ifstream in(dir.path() / "b.json", std::ios::binary);
    std::ostringstream body;
    body << in.rdbuf();
    EXPECT_EQ(field(j, "digest"), "sha256:" + core::to_hex(core::Sha256::of(body.str())));
    // A read on the restored branch is computed from the restored head.
    EXPECT_TRUE(has(r.outcomes[2].json, "\"snapshot\":\"" + field(j, "head") + "\"")) << r.outcomes[2].json;
    expect_contract({j});
    // Refused before anything runs: a used name, a missing file, a path outside the root, no grant.
    r = q.run("STATS; RESTORE c FROM \"b.json\"", true);
    EXPECT_EQ(last(r).code, "NAME_IN_USE");
    EXPECT_EQ(r.statements, 0u);
    r = q.run("RESTORE d FROM \"nope.json\"", true);
    EXPECT_EQ(last(r).code, "NOT_FOUND");
    r = q.run("RESTORE d FROM \"../b.json\"", true);
    EXPECT_EQ(last(r).code, "CAPABILITY");
    Session none(*s_, options());
    r = none.run("RESTORE d FROM \"b.json\"", true);
    EXPECT_EQ(last(r).code, "CAPABILITY");
    // SAVE then RESTORE in one script: the file the plan will write counts.
    r = q.run("FORK e FROM base; SAVE e AS \"e.json\"; RESTORE f FROM \"e.json\"", true);
    EXPECT_EQ(r.statements, 3u) << last(r).json;
}

TEST_F(Cql2Ring, AStoppedStatementIsInterrupted) {
    std::stop_source stop;
    stop.request_stop();
    auto o = options();
    o.stop = stop.get_token();
    Session q(*s_, o);
    const auto r = q.run("STATS; COMMUNITY", true);
    // A requested stop: no statement starts, the first is INTERRUPTED.
    ASSERT_EQ(r.outcomes.size(), 1u);
    EXPECT_EQ(last(r).code, "INTERRUPTED");
    EXPECT_EQ(last(r).exit_code, 130);
}

TEST(Cql2Exit, CodesFollowUx01) {
    for (const auto* c : {"SYNTAX", "RANGE", "TYPE", "UNKNOWN_NODE", "INVALID_TARGET", "UNDEFINED_NAME"})
        EXPECT_EQ(exit_code_for(c), 2) << c;
    EXPECT_EQ(exit_code_for("IO"), 3);
    EXPECT_EQ(exit_code_for("NOT_FOUND"), 3);
    EXPECT_EQ(exit_code_for("REPLAY_UNAVAILABLE"), 6);
    EXPECT_EQ(exit_code_for("RECORD_MISMATCH"), 6);
    for (const auto* c : {"UNSUPPORTED", "CAPABILITY", "UNAVAILABLE"}) EXPECT_EQ(exit_code_for(c), 4) << c;
    EXPECT_EQ(exit_code_for("LIMIT"), 5);
    for (const auto* c : {"IMMUTABLE_BASELINE", "NAME_IN_USE", "DESTINATION_EXISTS", "STALE", "STALE_PARENT",
                          "PARENT_MISMATCH", "NOTHING_TO_UNDO", "NOTHING_TO_REDO", "OP_CONFLICT", "INCOMPLETE_SET"})
        EXPECT_EQ(exit_code_for(c), 6) << c;
    EXPECT_EQ(exit_code_for("NUMERICAL"), 7);
    EXPECT_EQ(exit_code_for("INTERRUPTED"), 130);
}

// ---- The CLI ----------------------------------------------------------------------------------

#ifndef _WIN32
TEST(Cql2Cli, TheFieldNotesScriptRunsAsJsonLines) {
    if (apeiron::test::aprn_binary_path().empty()) GTEST_SKIP() << "aprn binary not built";
    if (std::system("python3 -c 'pass' >/dev/null 2>&1") != 0) GTEST_SKIP() << "python3 unavailable";
    ScratchDir dir;
    const std::string src = APEIRON_SOURCE_DIR;
    const std::string arena = (dir.path() / "notes.aprn").string();
    const std::string enc = "--embed-cmd \"python3 " + src + "/docs/examples/terms.py\"";
    const std::string cfg = "--config " + src + "/docs/examples/fieldnotes.toml";
    auto [code, out] = apeiron::test::run_aprn("ingest " + src + "/docs/examples/fieldnotes.jsonl -o " + arena + " " +
                                               cfg + " " + enc);
    ASSERT_EQ(code, 0) << out;
    const auto script = dir.path() / "fieldnotes.cql";
    std::ofstream(script) << "USE base;\nSTATS;\nSEARCH \"ice ocean salt\" k=3 mode=dense AS matches;\n"
                             "PATHFIND 0 TO 7 mode=shortest AS original;\nPREDICT method=ch3_l2_v1 max=10 AS bridges;\n"
                             "FORK rain FROM base;\nUSE rain;\nAPPLY bridges max=1;\n"
                             "EXPLAIN PATHFIND 0 TO 7 mode=shortest;\n"
                             "COMPARE rain WITH base measures=\"edges,paths,source_coverage\" reference=original;\n"
                             "UNDO;\nCOMPARE rain WITH base measures=\"edges\";\nUSE base;\nDISCARD rain;\n";
    std::tie(code, out) = apeiron::test::run_aprn("run -f " + arena + " " + cfg + " --dialect 2 " + enc + " --script " +
                                                  script.string());
    ASSERT_EQ(code, 0) << out;
    std::vector<std::string> lines;
    std::istringstream in(out);
    for (std::string l; std::getline(in, l);) lines.push_back(l);
    ASSERT_EQ(lines.size(), 14u) << out;
    EXPECT_TRUE(has(lines[2], "\"kind\":\"hits\""));
    EXPECT_EQ(count(lines[2], "\"rank\":"), 3u);
    EXPECT_TRUE(has(lines[2], "\"citations\":[{\"source\":\"source:"));  // lineage spans
    // An external encoder built these vectors: no fixture badge.
    EXPECT_FALSE(has(lines[2], "FIXTURE")) << lines[2];
    const auto info = apeiron::test::run_aprn("info " + arena);
    EXPECT_TRUE(has(info.second, "    producer:        ExternalEmbeddingProvider\n")) << info.second;
    EXPECT_TRUE(has(info.second, "    fixture:         no\n")) << info.second;
    // graph-quality: notes 0 and 1 have identical vectors (a duplicate
    // pair); every row has a family from the lineage, and the family
    // stratum resamples one row per family.
    const auto gq = apeiron::test::run_aprn("graph-quality " + arena + " --json");
    ASSERT_EQ(gq.first, 0) << gq.second;
    EXPECT_TRUE(has(gq.second, "\"duplicate_fraction\":0.1666")) << gq.second;
    EXPECT_TRUE(has(gq.second, "\"zero_length_edges\":1,")) << gq.second;
    EXPECT_TRUE(has(gq.second, "\"families\":{\"known\":12,\"unknown\":0,\"families\":12")) << gq.second;
    EXPECT_TRUE(has(gq.second, "{\"name\":\"family\",\"population\":12,")) << gq.second;
    // A stub query encoder over these real vectors: NEAREST ranks the
    // stored vectors and carries no badge.
    std::tie(code, out) = apeiron::test::run_aprn("cql -f " + arena + " 'NEAREST 0 k=2'");
    ASSERT_EQ(code, 0) << out;
    EXPECT_FALSE(has(out, "FIXTURE")) << out;
    EXPECT_TRUE(has(lines[7], "\"applied\":[\"pset:"));
    EXPECT_TRUE(has(lines[9], "\"left\":\"rain\",\"right\":\"base\""));
    expect_contract(lines);
    // The same statement through `aprn cql`: one record.
    std::tie(code, out) = apeiron::test::run_aprn("cql -f " + arena + " " + cfg + " --dialect 2 --format json 'NEAREST 0 k=5'");
    EXPECT_EQ(code, 0);
    EXPECT_EQ(count(out, "\"schema\":\"aprn.result/2.0\""), 1u);
    EXPECT_EQ(count(out, "\"passage_id\""), 5u);
    // Text by default; errors keep their exit codes; no demo fallback.
    std::tie(code, out) = apeiron::test::run_aprn("cql -f " + arena + " --dialect 2 'PREDICT max=-1'");
    EXPECT_EQ(code, 2);
    std::tie(code, out) = apeiron::test::run_aprn("cql --dialect 2 'STATS'");
    EXPECT_EQ(code, 2);
    std::tie(code, out) = apeiron::test::run_aprn("run -f " + arena + " --script " + script.string());
    EXPECT_EQ(code, 2);  // aprn run needs --dialect 2
    std::tie(code, out) = apeiron::test::run_aprn("cql -f " + arena + " --dialect 2 'SEARCH \"x\"'");
    EXPECT_EQ(code, 4);  // no encoder given
    std::tie(code, out) = apeiron::test::run_aprn("cql -f " + (dir.path() / "missing.aprn").string() + " --dialect 2 STATS");
    EXPECT_EQ(code, 3);
    // A partial result exits 5 unless accepted.
    const auto small = dir.path() / "small.toml";
    std::ofstream(small) << "[query]\nmax_rows = 3\n";
    std::tie(code, out) = apeiron::test::run_aprn("cql -f " + arena + " --config " + small.string() + " --dialect 2 COMMUNITY");
    EXPECT_EQ(code, 5);
    EXPECT_TRUE(has(out, "[PARTIAL: ROWS_CUT"));
    std::tie(code, out) = apeiron::test::run_aprn("cql -f " + arena + " --config " + small.string() +
                                                  " --dialect 2 --allow-partial COMMUNITY");
    EXPECT_EQ(code, 0);
}
#endif

// ---- Per-run stop and the C ABI (T10: API parity, result lifetimes) ----------------------

TEST_F(Cql2Ring, ARunStopTokenStopsThatRunOnly) {
    Session q(*s_, options());
    std::stop_source stop;
    stop.request_stop();
    auto r = q.run("STATS; FORK a FROM base", true, stop.get_token());
    ASSERT_EQ(r.outcomes.size(), 1u);
    EXPECT_EQ(last(r).code, "INTERRUPTED");
    EXPECT_EQ(last(r).exit_code, 130);
    EXPECT_EQ(q.experiment().branches().size(), 1u);  // FORK never ran
    r = ok(q, "STATS; FORK a FROM base");             // the next run is free
    EXPECT_EQ(q.experiment().branches().size(), 2u);
}

#include "apeiron/bindings/apeiron_c.h"
#include "apeiron/bindings/apeiron_v2.h"

#include <cstddef>
#include <set>

#include <confy/Value.hpp>
#include "apeiron/util/Json.hpp"

#include <atomic>
#include <regex>
#include <thread>

namespace {

std::string take(char* s) {
    std::string out = s ? s : "";
    aprn_free_string(s);
    return out;
}

/// Records without the evaluation time, which only the C++ test fixes.
std::string without_at(const std::string& lines) {
    static const std::regex at(R"("at":"[^"]*")");
    return std::regex_replace(lines, at, "\"at\":\"-\"");
}

}  // namespace

TEST_F(Cql2Ring, TheCAbiReportsItsVersionAndRefusesAnotherMajor) {
    EXPECT_EQ(aprn_abi_version(), (uint32_t{APRN_ABI_MAJOR} << 16) | APRN_ABI_MINOR);
    aprn_session_t* s = aprn_session_open(arena_file_.string().c_str(), 1, 3);
    ASSERT_NE(s, nullptr);
    aprn_cql2_t* q = reinterpret_cast<aprn_cql2_t*>(0x1);
    EXPECT_EQ(aprn_cql2_open(s, APRN_ABI_MAJOR + 1, nullptr, nullptr, &q), APRN_E_UNSUPPORTED_VERSION);
    EXPECT_EQ(q, nullptr);
    EXPECT_NE(std::string(aprn_last_error()).find("ABI major 2"), std::string::npos);
    EXPECT_EQ(aprn_cql2_open(s, APRN_ABI_MAJOR, nullptr, nullptr, nullptr), APRN_E_INVALID_INPUT);
    EXPECT_EQ(aprn_cql2_open(nullptr, APRN_ABI_MAJOR, nullptr, nullptr, &q), APRN_E_INVALID_INPUT);
    aprn_session_close(s);
}

TEST_F(Cql2Ring, TheCAbiRunsTheSameRecordsAsTheCppSession) {
    const std::string script =
        "STATS; PATHFIND 0 TO 10 AS r; PREDICT max=10 AS p; FORK b FROM base; USE b; APPLY p max=1; "
        "EXPLAIN PATHFIND 0 TO 10; COMPARE b WITH base measures=\"edges,paths\" reference=r; "
        "SELECT * FROM edges WHERE disposition = \"overlay\"; HOMOLOGY sample=8; UNDO; UNDO";
    Session cpp(*s_, options());
    const auto expect = cpp.run(script, true);
    std::string want;
    for (const auto& o : expect.outcomes) want += o.json + "\n";

    aprn_session_t* s = aprn_session_open(arena_file_.string().c_str(), 1, 3);
    ASSERT_NE(s, nullptr);
    aprn_cql2_t* q = nullptr;
    ASSERT_EQ(aprn_cql2_open(s, APRN_ABI_MAJOR, nullptr, "t", &q), APRN_OK);
    char* out = nullptr;
    const int code = aprn_cql2_run(q, script.data(), script.size(), 1, &out);
    const std::string got = take(out);
    EXPECT_EQ(code, 6);  // the second UNDO: NOTHING_TO_UNDO
    EXPECT_EQ(count(got, "\n"), 12u);
    EXPECT_EQ(without_at(got), without_at(want));
    // Branches and named results persist across calls.
    const std::string more = "USE b; SELECT * FROM edges WHERE disposition = \"overlay\"";
    EXPECT_EQ(aprn_cql2_run(q, more.data(), more.size(), 1, &out), 0);
    EXPECT_TRUE(has(take(out), "\"total\":0"));  // both APPLY steps were undone
    const std::string env = take(aprn_cql2_environment(q));
    EXPECT_EQ(env, R"({"active":"b","branches":["b","base"],"results":{"p":"proposals","r":"path"}})");
    aprn_cql2_close(q);
    aprn_session_close(s);
}

TEST_F(Cql2Ring, CResultsAndSessionsOutliveTheHandlesTheyCameFrom) {
    aprn_session_t* s = aprn_session_open(arena_file_.string().c_str(), 1, 3);
    ASSERT_NE(s, nullptr);
    aprn_cql2_t* q = nullptr;
    ASSERT_EQ(aprn_cql2_open(s, APRN_ABI_MAJOR, nullptr, "t", &q), APRN_OK);
    aprn_session_close(s);  // the dialect 2 session keeps the arena session
    char* out = nullptr;
    const std::string text = "PATHFIND 0 TO 10 AS r";
    ASSERT_EQ(aprn_cql2_run(q, text.data(), text.size(), 0, &out), 0);
    const std::string first = take(out);
    char* named = aprn_cql2_result(q, "r");
    ASSERT_NE(named, nullptr);
    EXPECT_EQ(std::string(named) + "\n", first);
    EXPECT_EQ(aprn_cql2_result(q, "missing"), nullptr);
    aprn_cql2_close(q);
    // An owned result survives its session.
    EXPECT_TRUE(std::string(named).starts_with("{\"schema\":\"aprn.result/2.0\""));
    aprn_free_string(named);
}

TEST_F(Cql2Ring, CBadArgumentsAllocateNothing) {
    aprn_session_t* s = aprn_session_open(arena_file_.string().c_str(), 1, 3);
    aprn_cql2_t* q = nullptr;
    ASSERT_EQ(aprn_cql2_open(s, APRN_ABI_MAJOR, nullptr, nullptr, &q), APRN_OK);
    char* out = reinterpret_cast<char*>(0x1);
    EXPECT_EQ(aprn_cql2_run(nullptr, "STATS", 5, 0, &out), APRN_E_INVALID_INPUT);
    EXPECT_EQ(out, nullptr);
    EXPECT_EQ(aprn_cql2_run(q, "STATS", 5, 0, nullptr), APRN_E_INVALID_INPUT);
    out = reinterpret_cast<char*>(0x1);
    EXPECT_EQ(aprn_cql2_run(q, nullptr, 3, 0, &out), APRN_E_INVALID_INPUT);
    EXPECT_EQ(out, nullptr);
    const char nul[] = {'S', 'T', 'A', 'T', 'S', '\0', 'x'};
    EXPECT_EQ(aprn_cql2_run(q, nul, sizeof(nul), 0, &out), APRN_E_INVALID_INPUT);
    EXPECT_EQ(out, nullptr);
    // Byte ranges count bytes of the UTF-8 submission, not characters.
    const std::string multi = "SEARCH \"\xC3\xA9t\xC3\xA9\" k=-1";
    EXPECT_EQ(aprn_cql2_run(q, multi.data(), multi.size(), 0, &out), 2);
    EXPECT_TRUE(has(take(out), "\"begin\":17,\"end\":19")) << multi;
    aprn_cql2_cancel(nullptr);
    aprn_cql2_cancel(q);  // nothing runs: no effect on the next run
    EXPECT_EQ(aprn_cql2_run(q, "STATS", 5, 0, &out), 0);
    take(out);
    aprn_cql2_close(nullptr);
    aprn_cql2_close(q);
    aprn_session_close(s);
}

TEST_F(Cql2Ring, ACancelFromAnotherThreadStopsOnlyTheRunningSubmission) {
    aprn_session_t* s = aprn_session_open(arena_file_.string().c_str(), 1, 3);
    aprn_cql2_t* q = nullptr;
    ASSERT_EQ(aprn_cql2_open(s, APRN_ABI_MAJOR, nullptr, nullptr, &q), APRN_OK);
    std::string script;
    for (int i = 0; i < 4000; ++i) script += "HOMOLOGY max_dim=0;";
    std::atomic<bool> done{false};
    int code = -1;
    char* out = nullptr;
    std::thread runner([&] {
        code = aprn_cql2_run(q, script.data(), script.size(), 1, &out);
        done = true;
    });
    while (!done) {
        aprn_cql2_cancel(q);
        std::this_thread::sleep_for(std::chrono::microseconds(200));
    }
    runner.join();
    const std::string got = take(out);
    EXPECT_EQ(code, 130);
    EXPECT_LT(count(got, "\n"), 4000u);
    EXPECT_TRUE(has(got.substr(got.rfind("{\"schema\"")), "\"code\":\"INTERRUPTED\""));
    EXPECT_EQ(aprn_cql2_run(q, "STATS", 5, 0, &out), 0);
    take(out);
    aprn_cql2_close(q);
    aprn_session_close(s);
}

TEST_F(Cql2Ring, CLimitsApplyToLaterSubmissionsAndPartialIsExitFive) {
    aprn_session_t* s = aprn_session_open(arena_file_.string().c_str(), 1, 3);
    aprn_cql2_t* q = nullptr;
    ASSERT_EQ(aprn_cql2_open(s, APRN_ABI_MAJOR, nullptr, nullptr, &q), APRN_OK);
    char* out = nullptr;
    EXPECT_EQ(aprn_cql2_run(q, "COMMUNITY", 9, 0, &out), 0);
    take(out);
    ASSERT_EQ(aprn_cql2_set_limit(q, "max_rows", 5), APRN_OK);
    EXPECT_EQ(aprn_cql2_run(q, "COMMUNITY", 9, 0, &out), 5);  // PARTIAL
    const std::string partial = take(out);
    EXPECT_TRUE(has(partial, "\"status\":\"PARTIAL\""));
    EXPECT_TRUE(has(partial, "ROWS_CUT: 5 of 20"));
    EXPECT_EQ(aprn_cql2_run(q, "SELECT * FROM nodes LIMIT 6", 27, 0, &out), 5);  // LIMIT error at check
    EXPECT_TRUE(has(take(out), "\"code\":\"LIMIT\""));
    ASSERT_EQ(aprn_cql2_set_limit(q, "max_rows", 0), APRN_OK);  // none
    EXPECT_EQ(aprn_cql2_run(q, "COMMUNITY", 9, 0, &out), 0);
    take(out);
    ASSERT_EQ(aprn_cql2_set_limit(q, "max_results", 1), APRN_OK);
    const std::string two = "STATS AS a; STATS AS b";
    EXPECT_EQ(aprn_cql2_run(q, two.data(), two.size(), 1, &out), 5);
    take(out);
    EXPECT_EQ(aprn_cql2_set_limit(q, "max_tokens", uint64_t{1} << 33), APRN_E_INVALID_INPUT);
    EXPECT_EQ(aprn_cql2_set_limit(q, "max_widgets", 3), APRN_E_INVALID_INPUT);
    EXPECT_EQ(aprn_cql2_set_limit(q, nullptr, 3), APRN_E_INVALID_INPUT);
    EXPECT_EQ(aprn_cql2_set_limit(q, "deadline_ms", 5000), APRN_OK);
    // The homology caps: exact is refused past them (LIMIT, exit 5).
    ASSERT_EQ(aprn_cql2_set_limit(q, "homology_max_edges", 50), APRN_OK);
    const std::string h = "HOMOLOGY max_dim=0";
    EXPECT_EQ(aprn_cql2_run(q, h.data(), h.size(), 0, &out), 5);
    EXPECT_TRUE(has(take(out), "above the edge cap of 50"));
    ASSERT_EQ(aprn_cql2_set_limit(q, "homology_max_edges", 0), APRN_OK);  // none
    EXPECT_EQ(aprn_cql2_run(q, h.data(), h.size(), 0, &out), 0);
    take(out);
    EXPECT_EQ(aprn_cql2_set_limit(q, "homology_max_triangles", uint64_t{1} << 33), APRN_E_INVALID_INPUT);
    aprn_cql2_close(q);
    aprn_session_close(s);
}

// ---- Lexical and hybrid SEARCH (spec Part 07; deliverable 19) ---------------

TEST_F(Cql2Ring, LexicalSearchRanksByBm25WithoutTheEncoder) {
    Session q(*s_, options());
    // "20" occurs in one passage only (reading 1*13+7).
    const auto r = ok(q, "SEARCH \"reading 20\" k=3 mode=lexical");
    const std::string j = last(r).json;
    EXPECT_EQ(last(r).kind, "hits");
    EXPECT_TRUE(has(j, "\"score_kind\":\"bm25\"")) << j;
    EXPECT_TRUE(has(j, "\"distance\":null,\"metric\":null")) << j;
    EXPECT_EQ(count(j, "\"rank\":"), 3u);
    expect_contract(jsons(r));
    // The top passage is row 1, the only one holding "20".
    const auto e = ok(q, "EXPLAIN SEARCH \"reading 20\" k=1 mode=lexical", false);
    EXPECT_TRUE(has(last(e).json, "analyzer aprn.lex/1, BM25 k1=1.2 b=0.75")) << last(e).json;
    EXPECT_TRUE(has(last(e).json, "statistics over the 20 passages")) << last(e).json;
    EXPECT_TRUE(has(last(e).text, "1. row 1 ")) << last(e).text;
    // A session without an encoder still runs it.
    ArenaSession::Options o;
    o.read_only = true;
    o.graph_k = 3;
    o.embed_cmd = "false";
    auto plain = ArenaSession::open(arena_file_.string(), o);
    ASSERT_TRUE(plain.has_value());
    Session p(*plain, options());
    const auto pr = p.run("SEARCH \"reading 20\" k=1 mode=lexical", false);
    EXPECT_EQ(last(pr).status, "OK") << last(pr).json;
    EXPECT_TRUE(has(last(pr).text, "1. row 1 ")) << last(pr).text;
}

TEST_F(Cql2Ring, MaskedRowsLeaveTheLexicalStatisticsToo) {
    Session q(*s_, options());
    const auto r = ok(q, "SEARCH \"reading 20\" k=1 mode=lexical");
    const std::string top = field(last(r).json, "passage_id");
    const auto m = ok(q, "FORK m FROM base; USE m; EXCLUDE PASSAGE \"" + top +
                             "\"; EXPLAIN SEARCH \"reading 20\" k=3 mode=lexical");
    const std::string j = last(m).json;
    EXPECT_FALSE(has(j, top)) << j;
    EXPECT_TRUE(has(j, "statistics over the 19 passages")) << j;
}

TEST_F(Cql2Ring, HybridFusesBothChannelsAndExplainsEachRank) {
    Session q(*s_, options());
    const auto r = ok(q, "SEARCH \"station marker 2\" k=5 mode=hybrid; SEARCH \"station marker 2\" k=5 mode=hybrid ef=64");
    for (const auto& o : r.outcomes) {
        EXPECT_EQ(o.status, "OK");
        EXPECT_TRUE(has(o.json, "\"score_kind\":\"rrf\"")) << o.json;
        EXPECT_EQ(count(o.json, "\"rank\":"), 5u);
        // Every passage holds "station", so both channels list all 20 and
        // each hit carries its dense distance.
        EXPECT_EQ(count(o.json, "\"metric\":\"cosine\""), 5u) << o.json;
    }
    expect_contract(jsons(r));
    const auto e = ok(q, "EXPLAIN SEARCH \"station marker 2\" k=2 mode=hybrid", false);
    const std::string j = last(e).json;
    EXPECT_TRUE(has(j, "fusion: weighted reciprocal rank fusion")) << j;
    EXPECT_TRUE(has(j, "channels dense (weight 1) lexical (weight 1)")) << j;
    EXPECT_EQ(count(j, ": fused "), 2u) << j;
    EXPECT_TRUE(has(j, "; dense rank ")) << j;
    EXPECT_TRUE(has(j, "; lexical rank ")) << j;
    expect_contract(jsons(e));
}

TEST_F(Cql2Ring, HybridWithoutAnEncoderIsDegradedToTheLexicalChannel) {
    ArenaSession::Options o;
    o.read_only = true;
    o.graph_k = 3;
    o.embed_cmd = "false";
    auto plain = ArenaSession::open(arena_file_.string(), o);
    ASSERT_TRUE(plain.has_value());
    Session p(*plain, options());
    auto r = p.run("SEARCH \"reading 20\" k=3 mode=hybrid", false);
    const auto& out = last(r);
    EXPECT_EQ(out.status, "DEGRADED") << out.json;
    EXPECT_EQ(out.exit_code, 8);
    EXPECT_TRUE(has(out.json, "DEGRADED: the dense channel is unavailable")) << out.json;
    EXPECT_TRUE(has(out.json, "\"score_kind\":\"rrf\"")) << out.json;
    EXPECT_TRUE(has(out.json, "\"distance\":null,\"metric\":null")) << out.json;
    EXPECT_TRUE(has(out.text, "1. row 1 ")) << out.text;
    expect_contract(jsons(r));
    // Dense and exact still need the encoder.
    r = p.run("SEARCH \"reading 20\" k=3", false);
    EXPECT_EQ(last(r).code, "UNAVAILABLE");
    EXPECT_EQ(last(r).exit_code, 4);
}

TEST_F(Cql2Ring, TheCAbiReportsAnUnacceptedDegradationAsEight) {
    aprn_session_t* s = aprn_session_open_ex(arena_file_.string().c_str(), 1, 3, "false", nullptr);
    ASSERT_NE(s, nullptr);
    aprn_cql2_t* q = nullptr;
    ASSERT_EQ(aprn_cql2_open(s, APRN_ABI_MAJOR, nullptr, "t", &q), APRN_OK);
    char* out = nullptr;
    const std::string text = "SEARCH \"reading 20\" k=2 mode=hybrid";
    EXPECT_EQ(aprn_cql2_run(q, text.data(), text.size(), 0, &out), 8);
    ASSERT_NE(out, nullptr);
    EXPECT_TRUE(has(out, "\"status\":\"DEGRADED\""));
    aprn_free_string(out);
    const std::string lexical = "SEARCH \"reading 20\" k=2 mode=lexical";
    EXPECT_EQ(aprn_cql2_run(q, lexical.data(), lexical.size(), 0, &out), 0);
    aprn_free_string(out);
    aprn_cql2_close(q);
    aprn_session_close(s);
}

// ---- EXPLORE (RET-02; deliverable 19) ------------------------------------------

namespace {

/// passage_id -> the row's JSON object text, for every hit row.
std::map<std::string, std::string> hit_rows(const std::string& j) {
    std::map<std::string, std::string> out;
    for (std::size_t at = j.find("{\"passage_id\":"); at != std::string::npos;
         at = j.find("{\"passage_id\":", at + 1)) {
        const std::size_t end = j.find("]}", j.find("\"witnesses\":", at)) + 2;
        const std::string row = j.substr(at, end - at);
        out.emplace(field(row, "passage_id"), row);
    }
    return out;
}

double number_after(const std::string& row, const std::string& key) {
    const auto at = row.find("\"" + key + "\":");
    return std::stod(row.substr(at + key.size() + 3));
}

}  // namespace

TEST_F(Cql2Ring, ExploreWidensEightSeedsThroughLinksWithWitnesses) {
    Session q(*s_, options());
    const auto r = ok(q, "EXPLORE \"station marker 2\" k=20 hops=2 mode=dense; "
                         "SEARCH \"station marker 2\" k=20 mode=exact; SELECT * FROM edges LIMIT 1000");
    const std::string ex = r.outcomes[0].json;
    expect_contract(jsons(r));
    const auto rows = hit_rows(ex);
    const auto exact = hit_rows(r.outcomes[1].json);
    std::size_t seeds = 0, expanded = 0;
    for (const auto& [key, row] : rows) {
        // The direct relevance check: the same distance an exact scan measures.
        ASSERT_TRUE(exact.count(key)) << key;
        EXPECT_DOUBLE_EQ(number_after(row, "distance"), number_after(exact.at(key), "distance"));
        const std::string w = row.substr(row.find("\"witnesses\":"));
        if (w == "\"witnesses\":[]}") {
            ++seeds;
            continue;
        }
        ++expanded;
        // Every witness is an edge of the branch graph.
        for (auto at = w.find("\"edge:"); at != std::string::npos; at = w.find("\"edge:", at + 1)) {
            const std::string id = w.substr(at + 1, w.find('"', at + 1) - at - 1);
            EXPECT_TRUE(has(r.outcomes[2].json, "\"" + id + "\"")) << id;
        }
        EXPECT_LE(count(w, "\"edge:"), 2u);
    }
    EXPECT_EQ(seeds, 8u);
    EXPECT_GT(expanded, 0u);
    EXPECT_EQ(seeds + expanded, rows.size());
    // Ranked by direct distance, ascending.
    double last_d = -1;
    for (std::size_t at = ex.find("\"distance\":"); at != std::string::npos; at = ex.find("\"distance\":", at + 1)) {
        const double d = std::stod(ex.substr(at + 11));
        EXPECT_GE(d, last_d);
        last_d = d;
    }
}

TEST_F(Cql2Ring, ExploreCeilingsHopsZeroAndTheAdditionsCap) {
    Session q(*s_, options());
    const auto r = ok(q, "EXPLORE \"station marker 2\" k=20 hops=0 mode=dense; "
                         "EXPLAIN EXPLORE \"station marker 2\" k=20 hops=2 additions=3 mode=dense");
    EXPECT_EQ(count(r.outcomes[0].json, "\"rank\":"), 8u);
    EXPECT_EQ(count(r.outcomes[0].json, "\"edge:"), 0u);
    const std::string capped = r.outcomes[1].json;
    EXPECT_EQ(count(capped, "\"rank\":"), 11u) << capped;
    EXPECT_TRUE(has(capped, "3 passages added (at most 3), stopped at the cap")) << capped;
    EXPECT_TRUE(has(capped, "seeds: 8 passages from dense retrieval")) << capped;
    expect_contract(jsons(r));
}

TEST_F(Cql2Ring, ExploreNeverReachesOrReturnsAMaskedRow) {
    Session q(*s_, options());
    const auto all = ok(q, "EXPLORE \"station marker 2\" k=20 hops=2 mode=dense", false);
    std::string gone;  // a passage only the expansion found
    for (const auto& [key, row] : hit_rows(last(all).json))
        if (!has(row, "\"witnesses\":[]")) gone = key;
    ASSERT_FALSE(gone.empty());
    const auto m = ok(q, "FORK m FROM base; USE m; EXCLUDE PASSAGE \"" + gone +
                             "\"; EXPLORE \"station marker 2\" k=20 hops=2 mode=dense");
    EXPECT_FALSE(has(last(m).json, gone));
}

TEST_F(Cql2Ring, ExploreLexicalDropsAdditionsWithoutDirectRelevanceAndHybridDegrades) {
    Session q(*s_, options());
    // "20" is in one passage: one seed; its neighbours share no query term.
    const auto r = ok(q, "EXPLAIN EXPLORE \"20\" k=10 hops=1 mode=lexical", false);
    const std::string j = last(r).json;
    EXPECT_EQ(count(j, "\"rank\":"), 1u) << j;
    EXPECT_TRUE(has(j, "seeds: 1 passages from lexical retrieval")) << j;
    EXPECT_TRUE(has(j, "have no direct relevance in the active channels and are dropped")) << j;
    // Hybrid on a session without an encoder: DEGRADED, exit 8.
    ArenaSession::Options o;
    o.read_only = true;
    o.graph_k = 3;
    o.embed_cmd = "false";
    auto plain = ArenaSession::open(arena_file_.string(), o);
    ASSERT_TRUE(plain.has_value());
    Session p(*plain, options());
    const auto d = p.run("EXPLORE \"reading 20\" k=5", false);
    EXPECT_EQ(last(d).status, "DEGRADED") << last(d).json;
    EXPECT_EQ(last(d).exit_code, 8);
    EXPECT_EQ(last(p.run("EXPLORE \"reading 20\" k=5 mode=dense", false)).code, "UNAVAILABLE");
    // Hybrid with the encoder fuses direct rankings.
    const auto h = ok(q, "EXPLORE \"station marker 2\" k=5", false);
    EXPECT_TRUE(has(last(h).json, "\"score_kind\":\"rrf\"")) << last(h).json;
    expect_contract(jsons(h));
}

// ---- COMPARE measures=ranks (Part 16 comparison contract) ------------------------

TEST_F(Cql2Ring, CompareRanksReplaysTheQueryOnBothBranchesAndJoinsByPassage) {
    Session q(*s_, options());
    auto r = ok(q, "SEARCH \"station marker 2\" k=5 mode=lexical AS s", false);
    const std::string top = field(last(r).json, "passage_id");
    r = ok(q, "FORK b FROM base; USE b; EXCLUDE PASSAGE \"" + top +
                  "\"; COMPARE b WITH base measures=\"ranks\" reference=s; FORK c FROM base; "
                  "COMPARE c WITH base measures=\"edges,ranks\" reference=s");
    const std::string j = r.outcomes[3].json;
    // The masked passage: absent on b (left), first on base (right).
    EXPECT_TRUE(has(j, "{\"passage_id\":\"" + top + "\",\"left_rank\":null,\"right_rank\":1,\"left_score\":null,"))
        << j;
    EXPECT_TRUE(has(j, "\"both\":4,\"moved\":4,")) << j;  // each shared hit moved up one
    EXPECT_TRUE(has(j, "\"left_only\":1,\"right_only\":1}")) << j;
    EXPECT_TRUE(has(j, "\"query\":\"SEARCH \\\"station marker 2\\\" k=5 mode=lexical\"")) << j;
    EXPECT_TRUE(has(j, "\"score_kind\":\"bm25\"")) << j;
    EXPECT_TRUE(has(j, "\"conditional\":false")) << j;
    // Rows: left ranks first, in order, then the right-only passage.
    std::string order;
    for (auto at = j.find("\"left_rank\":"); at != std::string::npos; at = j.find("\"left_rank\":", at + 1))
        order += j.substr(at + 12, j.find(',', at) - at - 12) + " ";
    EXPECT_EQ(order, "1 2 3 4 5 null ") << j;
    // An unchanged branch: every hit on both sides at the same rank.
    const std::string same = r.outcomes[5].json;
    EXPECT_TRUE(has(same, "\"both\":5,\"moved\":0,\"left_only\":0,\"right_only\":0")) << same;
    EXPECT_FALSE(has(same, "\"edges\":null")) << same;
    EXPECT_TRUE(has(r.outcomes[3].text, "s hits: 4 on both")) << r.outcomes[3].text;
    expect_contract(jsons(r));
}

TEST_F(Cql2Ring, CompareRanksNeedsAHitsReferenceOnItsOwn) {
    Session q(*s_, options());
    ok(q, "SEARCH \"station\" k=3 mode=lexical AS s; PATHFIND 0 TO 10 AS p; FORK b FROM base");
    EXPECT_EQ(last(q.run("COMPARE b WITH base measures=\"ranks\"", false)).code, "REQUIRED");
    EXPECT_EQ(last(q.run("COMPARE b WITH base measures=\"ranks\" reference=p", false)).code, "TYPE");
    EXPECT_EQ(last(q.run("COMPARE b WITH base measures=\"paths\" reference=s", false)).code, "TYPE");
    EXPECT_EQ(last(q.run("COMPARE b WITH base measures=\"ranks,paths\" reference=s", false)).code, "WRONG_MODE");
}

TEST_F(Cql2Ring, ADegradedReplayMakesTheRankComparisonConditional) {
    ArenaSession::Options o;
    o.read_only = true;
    o.graph_k = 3;
    o.embed_cmd = "false";
    auto plain = ArenaSession::open(arena_file_.string(), o);
    ASSERT_TRUE(plain.has_value());
    Session p(*plain, options());
    const auto r = p.run("SEARCH \"reading 20\" k=3 mode=hybrid AS h; FORK c FROM base; "
                         "COMPARE c WITH base measures=\"ranks\" reference=h", true);
    ASSERT_EQ(r.outcomes.size(), 3u) << last(r).json;
    const std::string j = last(r).json;
    EXPECT_EQ(last(r).status, "OK") << j;
    EXPECT_TRUE(has(j, "\"left_status\":\"DEGRADED\",\"right_status\":\"DEGRADED\"")) << j;
    EXPECT_TRUE(has(j, "\"conditional\":true,\"conditional_reason\":\"a side of the rank comparison is DEGRADED\""))
        << j;
    EXPECT_TRUE(has(j, "c: DEGRADED: the dense channel is unavailable")) << j;
    expect_contract(jsons(r));
}

// ---- COMPARE measures=communities (Part 16 comparison contract) ------------------

TEST_F(Cql2Ring, CompareCommunitiesAlignsPartitionsAndReportsCoverage) {
    Session q(*s_, options());
    auto r = ok(q, "SEARCH \"station marker 2\" k=1 mode=lexical", false);
    const std::string gone = field(last(r).json, "passage_id");
    r = ok(q, "FORK c FROM base; COMPARE c WITH base measures=\"communities\"; FORK b FROM base; USE b; "
              "EXCLUDE PASSAGE \"" + gone + "\"; COMPARE b WITH base measures=\"edges,communities\"; COMMUNITY");
    const std::string same = r.outcomes[1].json;
    EXPECT_TRUE(has(same, "\"method\":\"louvain\",\"seed\":42")) << same;
    EXPECT_TRUE(has(same, "\"shared\":20,\"moved\":0,\"adjusted_rand\":1,")) << same;
    EXPECT_EQ(count(same, "\"left\":\"passage:"), count(same, "\"right\":\"passage:")) << same;
    EXPECT_FALSE(has(same, "\"left\":null")) << same;
    // The masked passage leaves the left side's coverage; nothing is shared with it.
    const std::string masked = r.outcomes[5].json;
    EXPECT_TRUE(has(masked, "\"covered\":19,")) << masked;
    EXPECT_TRUE(has(masked, "\"covered\":20,")) << masked;
    EXPECT_TRUE(has(masked, "\"shared\":19,")) << masked;
    EXPECT_FALSE(has(masked, "\"edges\":null")) << masked;
    // The same count COMMUNITY reports on the branch.
    const std::string comm = r.outcomes[6].json;
    const std::string n = comm.substr(comm.find("\"count\":") + 8, comm.find(',', comm.find("\"count\":")) - comm.find("\"count\":") - 8);
    EXPECT_TRUE(has(masked, "\"left\":{\"count\":" + n + ",")) << masked << "\n" << comm;
    EXPECT_TRUE(has(r.outcomes[5].text, "shared passages moved")) << r.outcomes[5].text;
    expect_contract(jsons(r));
}

// ---- HOMOLOGY on graph spaces (TDA-01: graph metric and flag complex) ------------

namespace {
/// All bars of a dimension, and the essential (never-dying) ones.
std::size_t bars(const std::string& j, int dim) {
    return count(j, "{\"dimension\":" + std::to_string(dim) + ",\"birth\":");
}
std::size_t essential(const std::string& j, int dim) {
    std::size_t n = 0;
    const std::string head = "{\"dimension\":" + std::to_string(dim) + ",";
    for (auto at = j.find(head); at != std::string::npos; at = j.find(head, at + 1))
        if (j.compare(j.find("\"death\":", at), 12, "\"death\":null") == 0) ++n;
    return n;
}
}  // namespace

TEST_F(Cql2Ring, FlagHomologyOfTheRingCountsItsCycles) {
    Session q(*s_, options());
    const auto r = ok(q, "HOMOLOGY space=flag; HOMOLOGY space=flag max_dim=0 threshold=0.5", true);
    const std::string j = r.outcomes[0].json;
    EXPECT_TRUE(has(j, "\"space\":\"flag\"")) << j;
    // 20 rows joined at length 1: 19 H0 bars die there, one is essential.
    EXPECT_EQ(bars(j, 0), 20u) << j;
    EXPECT_EQ(essential(j, 0), 1u) << j;
    EXPECT_EQ(count(j, "{\"dimension\":0,\"birth\":0,\"death\":1,"), 19u) << j;
    // No triangles: every one of the 21 independent cycles is essential.
    EXPECT_EQ(bars(j, 1), 21u) << j;
    EXPECT_EQ(essential(j, 1), 21u) << j;
    // Below the first relation every row is its own component.
    EXPECT_EQ(essential(r.outcomes[1].json, 0), 20u) << r.outcomes[1].json;
    expect_contract(jsons(r));
}

TEST_F(Cql2Ring, GraphDistanceHomologyKeepsComponentsApart) {
    Session q(*s_, options());
    auto r = ok(q, "HOMOLOGY space=graph_distance max_dim=0", false);
    std::string j = last(r).json;
    EXPECT_TRUE(has(j, "\"space\":\"graph_distance\"")) << j;
    EXPECT_EQ(essential(j, 0), 1u) << j;
    EXPECT_EQ(count(j, "{\"dimension\":0,\"birth\":0,\"death\":1,"), 19u) << j;
    // Masking row 0's four neighbours cuts it off: paths may not pass a
    // masked row, and the two components are never joined.
    r = ok(q, "FORK b FROM base; USE b; EXCLUDE PASSAGE \"1\"; EXCLUDE PASSAGE \"19\"; EXCLUDE PASSAGE \"5\"; "
              "EXCLUDE PASSAGE \"15\"; EXPLAIN HOMOLOGY space=graph_distance max_dim=0");
    j = last(r).json;
    EXPECT_EQ(essential(j, 0), 2u) << j;
    EXPECT_EQ(bars(j, 0), 16u) << j;
    EXPECT_TRUE(has(j, "pairs in different components are never joined")) << j;
    EXPECT_FALSE(has(j, "\"death\":100")) << j;
    expect_contract(jsons(r));
}

// ---- COMPARE measures=topology (Part 16 comparison contract) ---------------------

TEST_F(Cql2Ring, CompareTopologySeesGraphEditsOnlyInGraphSpaces) {
    Session q(*s_, options());
    // Cutting row 0 off: four masked neighbours on b.
    auto r = ok(q, "HOMOLOGY space=graph_distance max_dim=0 AS g; HOMOLOGY space=vectors max_dim=0 AS v; "
                   "FORK b FROM base; USE b; EXCLUDE PASSAGE \"1\"; EXCLUDE PASSAGE \"19\"; EXCLUDE PASSAGE \"5\"; "
                   "EXCLUDE PASSAGE \"15\"; COMPARE b WITH base measures=\"topology\" reference=g; "
                   "COMPARE b WITH base measures=\"topology\" reference=v; FORK c FROM base; "
                   "COMPARE c WITH base measures=\"topology\" reference=g");
    const std::string graph = r.outcomes[8].json;
    // Both sides drew from the 16 rows they share, with the same sample.
    EXPECT_TRUE(has(graph, "\"left_eligible\":16,\"right_eligible\":20,\"shared\":16,\"rows\":16")) << graph;
    EXPECT_TRUE(has(graph, "\"query\":\"HOMOLOGY space=graph_distance max_dim=0\"")) << graph;
    // On b row 0 is its own component: one more unbounded H0 bar, so the
    // diagrams are infinitely far apart.
    EXPECT_TRUE(has(graph, "\"left_unbounded\":2,\"right_unbounded\":1,\"bottleneck\":null")) << graph;
    EXPECT_TRUE(has(graph, "\"changed\":true")) << graph;
    // Vectors over the same rows: a graph edit leaves the barcode unchanged
    // (the spec's acceptance criterion).
    const std::string vec = r.outcomes[9].json;
    EXPECT_TRUE(has(vec, "\"space\":\"vectors\"")) << vec;
    EXPECT_TRUE(has(vec, "\"bottleneck\":0}")) << vec;
    EXPECT_TRUE(has(vec, "\"changed\":false")) << vec;
    // An unchanged branch, graph space: identical.
    const std::string same = r.outcomes[11].json;
    EXPECT_TRUE(has(same, "\"shared\":20,") && has(same, "\"changed\":false")) << same;
    EXPECT_TRUE(has(r.outcomes[8].text, "barcode changed")) << r.outcomes[8].text;
    // One relation fewer: the same single component, so the H0 diagrams
    // match exactly, while the cycles move by a finite distance.
    const auto e = ok(q, "USE base; HOMOLOGY space=graph_distance AS g1; FORK e FROM base; USE e; "
                         "EXCLUDE EDGE \"0-1\"; COMPARE e WITH base measures=\"topology\" reference=g1");
    const std::string cyc = last(e).json;
    EXPECT_TRUE(has(cyc, "{\"dimension\":0,") && has(cyc, "\"left_unbounded\":1,\"right_unbounded\":1,")) << cyc;
    const auto d1 = cyc.find("{\"dimension\":1,");
    ASSERT_NE(d1, std::string::npos) << cyc;
    const auto bn = cyc.find("\"bottleneck\":", d1);
    EXPECT_GT(std::stod(cyc.substr(bn + 13)), 0.0) << cyc;
    EXPECT_TRUE(has(cyc, "\"changed\":true")) << cyc;
    expect_contract(jsons(r));
}

TEST_F(Cql2Ring, CompareTopologyDefaultsAndReferenceKinds) {
    Session q(*s_, options());
    auto r = ok(q, "FORK c FROM base; COMPARE c WITH base measures=\"edges,topology\"");
    EXPECT_TRUE(has(last(r).json, "\"reference\":null,\"query\":\"HOMOLOGY\",\"space\":\"vectors\"")) << last(r).json;
    ok(q, "SEARCH \"station\" k=3 mode=lexical AS s; HOMOLOGY space=flag AS h");
    EXPECT_EQ(last(q.run("COMPARE c WITH base measures=\"topology\" reference=s", false)).code, "TYPE");
    EXPECT_EQ(last(q.run("COMPARE c WITH base measures=\"topology,ranks\" reference=s", false)).code, "WRONG_MODE");
    r = ok(q, "COMPARE c WITH base measures=\"topology\" reference=h", false);
    EXPECT_TRUE(has(last(r).json, "\"dimension\":1,")) << last(r).json;
    expect_contract(jsons(r));
}

// ---- HOMOLOGY execution modes (Part 10: exact, prefix, landmarks) ----------------

TEST_F(Cql2Ring, ExactRefusesWhatACapWouldCutAndPrefixKeepsWholeGrades) {
    auto o = options();
    o.limits.homology_max_edges = 50;  // 190 pairs among 20 vectors
    Session q(*s_, o);
    auto r = q.run("HOMOLOGY max_dim=0", false);
    EXPECT_EQ(last(r).code, "LIMIT") << last(r).json;
    EXPECT_TRUE(has(last(r).json, "190 candidate pairs")) << last(r).json;
    EXPECT_TRUE(has(last(r).json, "use mode=prefix")) << last(r).json;
    r = q.run("HOMOLOGY max_dim=0 mode=prefix", false);
    const std::string j = last(r).json;
    EXPECT_EQ(last(r).status, "PARTIAL") << j;
    EXPECT_TRUE(has(j, "\"cutoff_complete\":false")) << j;
    EXPECT_TRUE(has(j, "\"end_kind\":\"right_censored\"")) << j;
    EXPECT_FALSE(has(j, "\"end_kind\":\"essential\"")) << j;
    expect_contract(jsons(r));
}

TEST_F(Cql2Ring, ATriangleCapIsLimitInExactAndAnH1PrefixInPrefix) {
    auto o = options();
    o.limits.homology_max_triangles = 10;
    Session q(*s_, o);
    auto r = q.run("HOMOLOGY", false);
    EXPECT_EQ(last(r).code, "LIMIT") << last(r).json;
    EXPECT_TRUE(has(last(r).json, "max_dim=0 computes dimension 0 alone")) << last(r).json;
    ok(q, "HOMOLOGY max_dim=0", false);  // dimension 0 needs no triangle
    r = q.run("HOMOLOGY mode=prefix", false);
    const std::string j = last(r).json;
    EXPECT_EQ(last(r).status, "PARTIAL") << j;
    EXPECT_TRUE(has(j, "PREFIX: exact through radius")) << j;
    EXPECT_TRUE(has(j, "\"cutoff_complete\":false")) << j;
    EXPECT_FALSE(has(j, "\"end_kind\":\"essential\"")) << j;
    expect_contract(jsons(r));
}

TEST_F(Cql2Ring, LandmarksAreAnExplicitSelectionWithItsCoverage) {
    Session q(*s_, options());
    auto r = ok(q, "EXPLAIN HOMOLOGY mode=landmarks sample=5 max_dim=0; HOMOLOGY sample=5 max_dim=0", true);
    const std::string j = r.outcomes[0].json;
    EXPECT_TRUE(has(j, "landmarks: 5 of 20 eligible rows by max-min selection")) << j;
    EXPECT_TRUE(has(j, "coverage: every eligible row lies within ")) << j;
    EXPECT_EQ(count(j, "{\"dimension\":0,"), 5u) << j;
    // Not the seeded random sample of the same size.
    EXPECT_NE(field(j, "sample"), field(r.outcomes[1].json, "sample"));
    EXPECT_EQ(last(q.run("HOMOLOGY mode=landmarks", false)).code, "REQUIRED");
    EXPECT_EQ(last(q.run("HOMOLOGY space=flag mode=landmarks sample=3", false)).code, "WRONG_MODE");
    // Graph distance with row 0 cut off: max-min takes the unreachable row
    // second, so the two landmarks are two components.
    r = ok(q, "FORK b FROM base; USE b; EXCLUDE PASSAGE \"1\"; EXCLUDE PASSAGE \"19\"; EXCLUDE PASSAGE \"5\"; "
              "EXCLUDE PASSAGE \"15\"; HOMOLOGY space=graph_distance mode=landmarks sample=2 max_dim=0");
    EXPECT_EQ(count(last(r).json, "\"death\":null"), 2u) << last(r).json;
    expect_contract(jsons(r));
}

TEST_F(Cql2Ring, CommunityResolutionIsAppliedAndReported) {
    Session q(*s_, options());
    const auto r = ok(q, "COMMUNITY resolution=0.01; COMMUNITY; COMMUNITY resolution=4");
    const std::string low = r.outcomes[0].json;
    EXPECT_TRUE(has(low, "\"resolution\":0.01,")) << low;
    EXPECT_NEAR(std::stod(low.substr(low.find("\"modularity\":") + 13)), 0.99, 1e-6) << low;  // 1 − γ
    EXPECT_TRUE(has(r.outcomes[0].json, "\"count\":1,")) << r.outcomes[0].json;
    EXPECT_TRUE(has(r.outcomes[1].json, "\"seed\":42,\"objective\":\"modularity\",\"projection\":\"symmetric_max\",\"resolution\":1,")) << r.outcomes[1].json;
    const auto n = [](const std::string& j) { return std::stoi(j.substr(j.find("\"count\":") + 8)); };
    EXPECT_GT(n(r.outcomes[2].json), n(r.outcomes[1].json));
    EXPECT_EQ(last(q.run("COMMUNITY resolution=0", false)).code, "RANGE");
    expect_contract(jsons(r));
}

// ---- CONSISTENCY mode=coordinates (STR-03) ----------------------------------

TEST_F(Cql2Ring, ConsistencyCoordinatesUsesABoundMapAndReportsIt) {
    // The ring: 20 rows, 40 relations, one component, so β₁ = 21.
    auto o = options();
    systems::RestrictionSpec two;
    two.source_indices = {0, 1};
    systems::RestrictionSpec swap = two;
    swap.target_indices = {1, 0};
    systems::RestrictionSpec dropped = two;
    dropped.weights = {1.0f, 0.0f};
    systems::RestrictionSpec wide;
    wide.source_indices = {kDim};
    o.restriction_maps = {{"two", two}, {"swap", swap}, {"dropped", dropped}, {"wide", wide}};
    Session q(*s_, o);
    const auto r = ok(q, "CONSISTENCY; CONSISTENCY mode=coordinates maps=two; "
                         "CONSISTENCY mode=coordinates maps=swap; CONSISTENCY mode=coordinates maps=dropped");
    const auto& id = r.outcomes[0].json;
    EXPECT_TRUE(has(id, "\"h1_dimension\":168,")) << id;  // d·β₁ = 8·21
    EXPECT_TRUE(has(id, "\"coordinates\":null")) << id;
    const auto& pair = r.outcomes[1].json;
    EXPECT_TRUE(has(pair, "\"mode\":\"coordinates\"")) << pair;
    EXPECT_TRUE(has(pair, "\"active_rows\":80,")) << pair;
    EXPECT_TRUE(has(pair, "\"h1_dimension\":42,")) << pair;  // k·β₁
    EXPECT_TRUE(has(pair, "\"coordinates\":{\"map\":\"two\",\"source\":[0,1],\"target\":[0,1],\"weights\":[1,1]}"))
        << pair;
    const auto max_of = [](const std::string& j) {
        const auto at = j.find("\"max\":", j.find("\"residual\":"));
        return std::stod(j.substr(at + 6));
    };
    EXPECT_LE(max_of(pair), max_of(id) + 1e-6);  // a projection cannot grow a difference
    EXPECT_GT(max_of(pair), 0.0);
    // Swapped coordinates link (u,0)–(v,1) and (u,1)–(v,0): the double
    // cover of the ring. The ring's steps (1 and 5 on 20 rows) are odd, so
    // it is bipartite and the cover splits in two: rank δ₀ = 40 − 2 and
    // H¹ = 80 − 38, as for the straight map.
    EXPECT_TRUE(has(r.outcomes[2].json, "\"h1_dimension\":42,")) << r.outcomes[2].json;
    EXPECT_TRUE(has(r.outcomes[2].json, "\"target\":[1,0]")) << r.outcomes[2].json;
    // A zero weight drops its comparison from C¹ and from H¹.
    const auto& drop = r.outcomes[3].json;
    EXPECT_TRUE(has(drop, "\"active_rows\":40,")) << drop;
    EXPECT_TRUE(has(drop, "\"h1_dimension\":21,")) << drop;
    EXPECT_TRUE(has(drop, "\"weights\":[1,0]")) << drop;
    expect_contract(jsons(r));
    // Refusals: an unbound name, a map that does not fit the stalks, no map.
    EXPECT_EQ(last(q.run("CONSISTENCY mode=coordinates maps=nope", false)).code, "UNDEFINED_NAME");
    const auto refused = q.run("CONSISTENCY mode=coordinates maps=wide", false);
    const auto& bad = last(refused);
    EXPECT_EQ(bad.code, "INVALID_INPUT");
    EXPECT_TRUE(has(bad.json, "stalks of dimension 8")) << bad.json;
    EXPECT_EQ(last(q.run("CONSISTENCY mode=coordinates", false)).code, "REQUIRED");
    EXPECT_EQ(last(q.run("CONSISTENCY maps=two", false)).code, "WRONG_MODE");
}

TEST_F(Cql2Ring, CBindMapServesCoordinatesConsistency) {
    aprn_session_t* s = aprn_session_open(arena_file_.string().c_str(), 1, 3);
    aprn_cql2_t* q = nullptr;
    ASSERT_EQ(aprn_cql2_open(s, APRN_ABI_MAJOR, nullptr, nullptr, &q), APRN_OK);
    const uint32_t src[] = {2, 3, 4};
    const uint32_t tgt[] = {2, 3, 5};
    const float w[] = {1.0f, 0.5f, 2.0f};
    ASSERT_EQ(aprn_cql2_bind_map(q, "m", src, 3, tgt, w), APRN_OK);
    char* out = nullptr;
    const std::string text = "CONSISTENCY mode=coordinates maps=m";
    EXPECT_EQ(aprn_cql2_run(q, text.data(), text.size(), 0, &out), 0);
    const std::string got = take(out);
    EXPECT_TRUE(has(got, "\"source\":[2,3,4],\"target\":[2,3,5],\"weights\":[1,0.5,2]")) << got;
    EXPECT_TRUE(has(got, "\"active_rows\":120,")) << got;
    EXPECT_EQ(aprn_cql2_bind_map(q, "", src, 3, nullptr, nullptr), APRN_E_INVALID_INPUT);
    EXPECT_EQ(aprn_cql2_bind_map(q, "m", src, 0, nullptr, nullptr), APRN_E_INVALID_INPUT);
    EXPECT_EQ(aprn_cql2_bind_map(q, "m", nullptr, 3, nullptr, nullptr), APRN_E_INVALID_INPUT);
    EXPECT_EQ(aprn_cql2_bind_map(nullptr, "m", src, 3, nullptr, nullptr), APRN_E_INVALID_INPUT);
    aprn_cql2_close(q);
    aprn_session_close(s);
}

// ---- NEAREST rerank=approved (RET-02, ablation arm D) -----------------------

namespace {
struct HitRow {
    std::string id;
    double score = 0;
    std::string distance;
    bool witnessed = false;
};
std::vector<HitRow> hit_list(const std::string& json) {
    std::vector<HitRow> out;
    const std::string tag = "{\"passage_id\":\"";
    for (auto at = json.find(tag); at != std::string::npos; at = json.find(tag, at + 1)) {
        HitRow r;
        const auto b = at + tag.size();
        r.id = json.substr(b, json.find('"', b) - b);
        const auto d = json.find("\"distance\":", b) + 11;
        r.distance = json.substr(d, json.find(',', d) - d);
        r.score = std::stod(json.substr(json.find("\"score\":", b) + 8));
        r.witnessed = json.compare(json.find("\"witnesses\":", b) + 12, 2, "[\"") == 0;
        out.push_back(r);
    }
    return out;
}
}  // namespace

TEST_F(Cql2Ring, NearestRerankApprovedReordersTheSameRowsByApprovedRelations) {
    // An unapplied prediction 3–10 in the base: it counts for nothing.
    s_->graph().add_edge(3, 10, 1.0f, 1.0f, core::EdgeType::Hallucinated);
    // A one-way observed relation 12 → 3 still links them.
    s_->graph().add_directed_edge(12, 3, 1.0f, 1.0f, core::EdgeType::Manual);
    Session q(*s_, options());
    const auto r = ok(q, "NEAREST 3 k=19; NEAREST 3 k=19 rerank=approved");
    const auto plain = hit_list(r.outcomes[0].json);
    const auto re = hit_list(r.outcomes[1].json);
    ASSERT_EQ(plain.size(), 19u);
    ASSERT_EQ(re.size(), 19u);
    std::map<std::string, const HitRow*> before;
    for (const auto& h : plain) before[h.id] = &h;
    std::size_t linked = 0;
    for (std::size_t i = 0; i < re.size(); ++i) {
        ASSERT_TRUE(before.count(re[i].id)) << re[i].id;  // the same candidates
        const auto& p = *before[re[i].id];
        EXPECT_EQ(re[i].distance, p.distance);  // measured distance kept
        EXPECT_NEAR(re[i].score, p.score + (re[i].witnessed ? 0.075 : 0.0), 1e-12);
        if (i) { EXPECT_GE(re[i - 1].score, re[i].score); }
        linked += re[i].witnessed;
    }
    EXPECT_EQ(linked, 5u);  // ring steps ±1 and ±5: rows 2, 4, 8 and 18; 12 one way; not 10
    EXPECT_TRUE(has(r.outcomes[1].json, "\"score_kind\":\"approved_rerank(")) << r.outcomes[1].json;
    expect_contract(jsons(r));
    // Applying a prediction on a branch approves it there, and only there.
    const auto applied = ok(q, "PREDICT max=5 AS p; FORK b FROM base; USE b; APPLY p max=1; "
                               "SELECT * FROM edges WHERE disposition = \"overlay\"");
    const std::string& edges = last(applied).json;
    const auto at = edges.find("[\"edge:");
    ASSERT_NE(at, std::string::npos) << edges;
    const auto src_at = edges.find("\",", at + 2) + 2;  // the row number after the edge key
    const std::string src = edges.substr(src_at, edges.find(',', src_at) - src_at);
    const auto witnessed = [&](const std::string& script) {
        std::size_t n = 0;
        for (const auto& h : hit_list(last(ok(q, script)).json)) n += h.witnessed;
        return n;
    };
    const std::string nearest = "NEAREST " + src + " k=19 rerank=approved";
    const auto on_branch = witnessed(nearest);
    const auto on_base = witnessed("USE base; " + nearest);
    EXPECT_EQ(on_branch, on_base + 1) << src;
}

// ---- T09 through the session (STR-01) ---------------------------------------

TEST_F(Cql2Ring, CommunityExportsTheObjectiveAndSaysWhenItIsUndefined) {
    Session q(*s_, options());
    auto r = ok(q, "COMMUNITY", false);
    const std::string& all = last(r).json;
    EXPECT_TRUE(has(all, "\"objective\":\"modularity\",\"projection\":\"symmetric_max\"")) << all;
    EXPECT_TRUE(has(all, "\"end\":\"converged\",\"disconnected\":0,")) << all;
    // Singletons on the 4-regular ring: −20·(4/80)² = −0.05.
    const double mod = std::stod(all.substr(all.find("\"modularity\":") + 13));
    EXPECT_NEAR(std::stod(all.substr(all.find("\"achieved_gain\":") + 16)), mod + 0.05, 1e-6) << all;
    // Masking every odd row leaves the even rows with no relation between
    // them (both ring steps are odd): m = 0, singletons, undefined modularity.
    std::string script = "FORK evens FROM base; USE evens; ";
    for (int i = 1; i < 20; i += 2) script += "EXCLUDE PASSAGE \"" + std::to_string(i) + "\"; ";
    script += "COMMUNITY";
    r = ok(q, script);
    const std::string& evens = last(r).json;
    EXPECT_TRUE(has(evens, "\"modularity\":null,\"achieved_gain\":null,\"count\":10,")) << evens;
    EXPECT_TRUE(has(evens, "\"end\":\"no_relations\"")) << evens;
    EXPECT_TRUE(has(evens, "NO_RELATIONS: ")) << evens;
    expect_contract(jsons(r));
}

// ---- Inspection (S2 deliverable 18) -----------------------------------------

TEST_F(Cql2Ring, InspectShowsScopeWitnessesExclusionAndRationale) {
    Session q(*s_, options());
    ok(q, "PREDICT max=5 AS p; FORK b FROM base; USE b; APPLY p max=1; EXCLUDE PASSAGE \"4\"");
    // Row 5 is a ring neighbour of the masked row 4 (steps 1 and 5).
    const auto five = q.inspect("5", "0");
    ASSERT_TRUE(five.ok) << five.message;
    EXPECT_EQ(five.branch, "b");
    ASSERT_EQ(five.scope.size(), 2u);
    EXPECT_EQ(five.scope[0].op_id, "t.4");
    EXPECT_EQ(five.scope[0].kind, "apply");
    EXPECT_EQ(five.scope[1].op_id, "t.5");
    EXPECT_TRUE(five.scope[1].touches);
    EXPECT_EQ(five.scope[1].summary, "EXCLUDE PASSAGE 4 (mask): 1 row(s) masked, 4 relation(s) and 1 applied prediction(s) hidden");
    ASSERT_EQ(five.witnesses.size(), 1u);
    EXPECT_EQ(five.witnesses[0].change, "masked_neighbour");
    EXPECT_EQ(five.witnesses[0].other_row, 4u);
    EXPECT_EQ(five.witnesses[0].op_id, "t.5");
    EXPECT_FALSE(five.masked);
    EXPECT_FALSE(five.rationale_changed);
    EXPECT_EQ(five.after->rows, (std::vector<uint32_t>{0, 5}));
    // The masked row: excluded, its four ring relations hidden, and the
    // route from row 0 lost.
    const auto four = q.inspect("4", "0");
    EXPECT_TRUE(four.masked);
    EXPECT_EQ(four.masked_by, "t.5");
    std::set<uint32_t> hidden;
    for (const auto& w : four.witnesses)
        if (w.change == "hidden" && w.relation == "original") hidden.insert(w.other_row);
    EXPECT_EQ(hidden, (std::set<uint32_t>{3, 5, 9, 19}));
    EXPECT_EQ(std::count_if(four.witnesses.begin(), four.witnesses.end(),
                            [](const InspectWitness& w) { return w.change == "hidden" && w.relation == "original"; }),
              4);  // one line per relation, not per direction
    // The applied prediction ends at row 4, so masking it hides that too.
    const auto added = std::find_if(four.witnesses.begin(), four.witnesses.end(),
                                    [](const InspectWitness& w) { return w.change == "added"; });
    ASSERT_NE(added, four.witnesses.end());
    EXPECT_EQ(added->op_id, "t.4");
    EXPECT_TRUE(std::any_of(four.witnesses.begin(), four.witnesses.end(), [&](const InspectWitness& w) {
        return w.change == "hidden" && w.proposal == added->proposal && w.op_id == "t.5";
    }));
    EXPECT_TRUE(four.rationale_changed);
    EXPECT_EQ(four.after->status, "no_path");
    EXPECT_EQ(four.before->status, "found");
    EXPECT_DOUBLE_EQ(four.before->cost, 2.0);
    // A row the branch leaves alone.
    const auto two = q.inspect("2", "0");
    EXPECT_TRUE(two.witnesses.empty());
    EXPECT_FALSE(two.scope[0].touches || two.scope[1].touches);
    const auto lines = render_inspection(two);
    EXPECT_EQ(lines[0], "passage row 2 " + two.passage_id);
    EXPECT_NE(std::find(lines.begin(), lines.end(), "witnesses: none changed from the baseline"), lines.end());
    EXPECT_NE(std::find(lines.begin(), lines.end(), "  branch  : 0 -> 1 -> 2  cost 2"), lines.end());
    // Errors are typed.
    const auto bad = q.inspect("99");
    EXPECT_FALSE(bad.ok);
    EXPECT_EQ(bad.code, "UNKNOWN_NODE");
    EXPECT_EQ(render_inspection(bad)[0].rfind("error[UNKNOWN_NODE] ", 0), 0u);
}

TEST_F(Cql2Ring, InspectShowsAnAppliedPredictionChangingTheRationale) {
    Session q(*s_, options());
    ok(q, "PREDICT max=5 AS p; FORK c FROM base; USE c; APPLY p max=1");
    // Find the applied link from its witness.
    std::optional<std::pair<uint32_t, InspectWitness>> found;
    for (uint32_t r = 0; r < 20 && !found; ++r)
        for (const auto& w : q.inspect(std::to_string(r)).witnesses)
            if (w.change == "added") found = std::pair{r, w};
    ASSERT_TRUE(found);
    const auto& [a, w] = *found;
    EXPECT_EQ(w.op_id, "t.4");
    EXPECT_FALSE(w.proposal.empty());
    EXPECT_GT(w.score, 0.0);
    EXPECT_FALSE(w.roots.empty());
    // From one end of the applied link, the other end is now one inferred step away.
    const auto in = q.inspect(std::to_string(w.other_row), std::to_string(a));
    ASSERT_TRUE(in.ok);
    EXPECT_TRUE(in.rationale_changed);
    EXPECT_EQ(in.after->rows, (std::vector<uint32_t>{a, w.other_row}));
    EXPECT_EQ(in.after->inferred_steps, 1u);
    EXPECT_GT(in.before->rows.size(), 2u);
    // The JSON carries the same lines.
    const std::string j = inspection_json(in);
    EXPECT_TRUE(has(j, "\"schema\":\"aprn.inspect/1\""));
    for (const auto& l : render_inspection(in)) {
        std::string esc;
        for (const char c : l) esc += (c == '"' || c == '\\') ? std::string("\\") + c : std::string(1, c);
        EXPECT_TRUE(has(j, "\"" + esc + "\"")) << l;
    }
    // On base nothing is in scope.
    ok(q, "USE base");
    const auto plain = q.inspect(std::to_string(w.other_row), std::to_string(a));
    EXPECT_TRUE(plain.scope.empty());
    EXPECT_TRUE(plain.witnesses.empty());
    EXPECT_FALSE(plain.rationale_changed);
}

// ---- The same inspection in the terminal and the viewer (deliverable 18) ----

#include "apeiron/ipc/IpcClient.hpp"
#include "apeiron/ipc/IpcServer.hpp"
#include "apeiron/ui/Shell.hpp"
#include "apeiron/viz/InspectorPanel.hpp"

#include <chrono>

TEST_F(Cql2Ring, TheTerminalAndTheViewerShowTheSameInspection) {
    Session q(*s_, options());
    ok(q, "PREDICT max=5 AS p; FORK b FROM base; USE b; APPLY p max=1; EXCLUDE PASSAGE \"4\"");

    // The terminal: the shell's :inspect escape over this session.
    query::ExecutorContext ctx;
    query::Executor executor(ctx);
    ui::Shell shell(executor);
    shell.set_cql2_session(&q);
    const auto terminal = [&](const std::string& line) { return shell.handle_line(line).output; };

    // The viewer: the inspector's own command, sent over IPC to an engine
    // whose delegate is the one aprn tui wires (client_command first).
    TempFile socket_file{".sock"};
    ipc::IpcConfig cfg{};
    cfg.enabled = true;
    cfg.socket_path = socket_file.string();
    cfg.max_clients = 2;
    cfg.buffer_size_kb = 1024;
    cfg.heartbeat_interval_ms = 20;
    ipc::IpcServer::Delegates delegates{};
    delegates.command_stoppable = [&q](uint32_t, const std::string& line, std::stop_token)
        -> std::pair<bool, std::string> {
        if (auto r = query::cql2::client_command(q, line)) return {r->ok, r->text};
        return {false, "dialect 1"};
    };
    auto server = ipc::IpcServer::start(cfg, std::move(delegates));
    ASSERT_NE(server, nullptr);
    ipc::IpcClient client(cfg.resolved_socket_path());
    client.set_auto_reconnect(false);
    ASSERT_TRUE(client.connect());
    core::GraphSnapshot snap;
    core::EventLog replay;
    viz::InspectorPanel inspector;
    std::map<uint32_t, uint32_t> pending;
    uint32_t next_id = 1;
    const auto viewer = [&](uint32_t node, std::optional<uint32_t> pinned) {
        inspector.set_pinned_origin(pinned);
        const std::string cmd = viz::InspectorPanel::inspect_command(node, inspector.pinned_origin());
        EXPECT_TRUE(viz::InspectorPanel::is_inspect_command(cmd));
        const uint32_t id = next_id++;
        pending[id] = node;
        EXPECT_TRUE(client.send_command(id, cmd));
        const auto start = std::chrono::steady_clock::now();
        while (pending.count(id) && std::chrono::steady_clock::now() - start < std::chrono::seconds(10))
            client.poll(5, snap, replay, [&](const ipc::CommandResult& r) {
                if (const auto it = pending.find(r.id); it != pending.end()) {
                    inspector.set_branch_inspection(it->second, viz::InspectorPanel::inspection_lines(r.message));
                    pending.erase(it);
                }
            });
        EXPECT_EQ(inspector.branch_node(), node);
        return inspector.branch_lines();
    };

    for (const auto& [node, pinned] : std::vector<std::pair<uint32_t, std::optional<uint32_t>>>{
             {4, 0}, {5, 0}, {2, std::nullopt}, {3, 19}}) {
        const auto shown = viewer(node, pinned);
        std::string line = ":inspect " + std::to_string(node);
        if (pinned) line += " pin " + std::to_string(*pinned);
        const auto printed = viz::InspectorPanel::inspection_lines(terminal(line));
        EXPECT_EQ(shown, printed) << line;
        EXPECT_EQ(printed, render_inspection(q.inspect(std::to_string(node), pinned ? std::to_string(*pinned) : "")));
    }
    // Both name the same edit scope, witnesses and changed rationale.
    const auto four = viewer(4, 0);
    const auto has_line = [&](const std::string& prefix) {
        return std::any_of(four.begin(), four.end(), [&](const std::string& l) { return l.rfind(prefix, 0) == 0; });
    };
    EXPECT_TRUE(has_line("  * t.5 EXCLUDE PASSAGE 4 (mask)"));
    EXPECT_TRUE(has_line("excluded: masked by t.5"));
    EXPECT_TRUE(has_line("  hidden original to row 3 "));
    EXPECT_TRUE(has_line("rationale from pinned row 0 ") );
    EXPECT_TRUE(has_line("  branch  : no_path"));
    server->stop();

    // Without a session the shell says so; a malformed line is refused.
    ui::Shell bare(executor);
    EXPECT_EQ(bare.handle_line(":inspect 4").output, "dialect 2 needs an arena: open one with -f");
    EXPECT_EQ(terminal(":inspect"), "usage: :inspect ROW [pin ROW] (a row number or a passage key)");
    EXPECT_EQ(terminal(":inspect 99"), "error[UNKNOWN_NODE] row 99 is not in this snapshot (rows 0..19)");
    // :cql2 runs dialect 2 in the same session: the branch is still b.
    EXPECT_NE(terminal(":cql2 STATS").find("relations"), std::string::npos);
    const auto failed = query::cql2::client_command(q, ":cql2 STATS; NEAREST 99");
    ASSERT_TRUE(failed);
    EXPECT_FALSE(failed->ok);
    EXPECT_NE(failed->text.find("1 of 2 statement(s) completed; stopped at the first error"), std::string::npos)
        << failed->text;
    EXPECT_FALSE(query::cql2::client_command(q, "STATS"));
}

// ---- The typed-result C ABI (aprn_v2_*, API-01/API-02) -------------------------------

namespace {

static_assert(offsetof(aprn_v2_options, struct_size) == 0);
static_assert(offsetof(aprn_v2_options, abi_major) == 4);
static_assert(offsetof(aprn_v2_options, max_scratch_bytes) == 8);
static_assert(offsetof(aprn_v2_options, max_workers) == 16);
static_assert(offsetof(aprn_v2_options, flags) == 20);
static_assert(offsetof(aprn_v2_options, options_json) == 24);
static_assert(sizeof(void*) != 8 || sizeof(aprn_v2_options) == 40);

aprn_v2_bytes bytes(const std::string& s) { return {reinterpret_cast<const uint8_t*>(s.data()), s.size()}; }

std::string json_of(const aprn_v2_result* r) {
    aprn_v2_bytes b{};
    if (r == nullptr || aprn_v2_result_json(r, &b) != 0) return {};
    return {reinterpret_cast<const char*>(b.data), b.size};
}

struct V2 {
    aprn_v2_session* s = nullptr;
    aprn_v2_result* error = nullptr;
    int32_t status = 0;
    V2(const std::string& path, uint32_t flags, const std::string& options_json,
       uint32_t struct_size = sizeof(aprn_v2_options)) {
        aprn_v2_options o{};
        o.struct_size = struct_size;
        o.abi_major = APRN_V2_ABI_MAJOR;
        o.flags = flags;
        o.options_json = bytes(options_json);
        status = aprn_v2_open(bytes(path), &o, &s, &error);
    }
    ~V2() {
        aprn_v2_close(s);
        aprn_v2_result_release(error);
    }
    V2(const V2&) = delete;
    V2& operator=(const V2&) = delete;
    /// One statement: status and envelope.
    std::pair<int32_t, std::string> run(const std::string& cql, const aprn_v2_cancel* token = nullptr) const {
        aprn_v2_result* r = nullptr;
        const int32_t st = aprn_v2_execute(s, bytes(cql), token, &r);
        std::string j = json_of(r);
        EXPECT_EQ(aprn_v2_result_status(r), st);
        aprn_v2_result_release(r);
        return {st, j};
    }
};

/// Open with a hand-made options struct; returns the status and the error envelope.
std::pair<int32_t, std::string> open_with(const std::string& path, aprn_v2_options o,
                                          const aprn_v2_options* pass = reinterpret_cast<const aprn_v2_options*>(1)) {
    aprn_v2_session* s = reinterpret_cast<aprn_v2_session*>(1);
    aprn_v2_result* e = reinterpret_cast<aprn_v2_result*>(1);
    const int32_t st = aprn_v2_open(bytes(path), pass == reinterpret_cast<const aprn_v2_options*>(1) ? &o : pass,
                                    &s, &e);
    std::string j = json_of(e);
    EXPECT_TRUE(st == 0 ? s != nullptr && e == nullptr : s == nullptr);
    aprn_v2_close(st == 0 ? s : nullptr);
    aprn_v2_result_release(e);
    return {st, j};
}

aprn_v2_options base_options(uint32_t flags = 0) {
    aprn_v2_options o{};
    o.struct_size = sizeof(aprn_v2_options);
    o.abi_major = APRN_V2_ABI_MAJOR;
    o.flags = flags;
    return o;
}

}  // namespace

TEST_F(Cql2Ring, TheV2AbiChecksItsOptionsAndReportsOpenErrorsAsEnvelopes) {
    const std::string path = arena_file_.string();
    EXPECT_EQ(aprn_v2_abi_major(), 2u);
    const auto code = [](int32_t want, const std::pair<int32_t, std::string>& got, const std::string& part) {
        EXPECT_EQ(got.first, want) << got.second;
        EXPECT_TRUE(has(got.second, "\"status\":\"ERROR\",\"context\":null")) << got.second;
        EXPECT_TRUE(has(got.second, "\"stage\":\"open\"")) << got.second;
        EXPECT_TRUE(has(got.second, part)) << got.second;
    };
    std::vector<std::string> envelopes;
    const auto keep = [&](std::pair<int32_t, std::string> r) {
        envelopes.push_back(r.second);
        return r;
    };
    code(-1, keep(open_with(path, base_options(), nullptr)), "options is NULL");
    auto o = base_options();
    o.struct_size = 8;
    code(-1, keep(open_with(path, o)), "is below the 24 bytes through flags");
    o = base_options();
    o.abi_major = 1;
    code(-9, keep(open_with(path, o)), "\"code\":\"UNSUPPORTED_VERSION\"");
    o = base_options(0x6);
    code(-1, keep(open_with(path, o)), "unknown flags 0x6");
    o = base_options();
    o.max_workers = 4;
    code(-2, keep(open_with(path, o)), "pass 0 for the defaults");
    o = base_options();
    o.max_scratch_bytes = 1 << 20;
    code(-2, open_with(path, o), "pass 0 for the defaults");
    // A path with an embedded NUL is refused with its byte offset.
    code(-1, keep(open_with(path + std::string("\0x", 2), base_options())),
         "\"begin\":" + std::to_string(path.size()) + ",\"end\":" + std::to_string(path.size() + 1));
    code(-1, open_with("", base_options()), "path is empty");
    {
        aprn_v2_session* s = nullptr;
        auto oo = base_options();
        EXPECT_EQ(aprn_v2_open(aprn_v2_bytes{nullptr, 3}, &oo, &s, nullptr), -1);
        EXPECT_EQ(aprn_v2_open(bytes(path), &oo, nullptr, nullptr), -1);
    }
    code(-3, keep(open_with(path + ".missing", base_options())), "\"code\":\"IO\"");
    // options_json: strict.
    const auto with_json = [&](const std::string& j) {
        auto oo = base_options();
        oo.options_json = bytes(j);
        return open_with(path, oo);
    };
    code(-1, with_json(R"({"graph_k":3,"graph_k":4})"), "repeats the member \\\"graph_k\\\"");
    code(-1, with_json(R"({"limits":{"max_rows":1,"max_rows":2}})"), "repeats the member \\\"max_rows\\\"");
    code(-1, with_json(R"({"max_workers":2})"), "duplicates the options field");
    code(-1, with_json(R"({"colour":"red"})"), "unknown member \\\"colour\\\"");
    code(-1, with_json(R"({"graph_k":"3"})"), "must be a non-negative integer");
    code(-1, with_json(R"({"graph_k":-3})"), "must be a non-negative integer");
    code(-1, with_json(R"({"graph_k":0})"), "between 1 and 1024");
    code(-1, with_json(R"({"output_dir":7})"), "must be a string");
    code(-1, with_json(R"({"output_dir":"a\u0000b"})"), "must be a string without NUL");
    code(-1, with_json(R"({"limits":{"max_rows":"x"}})"), "an object of limit names to integers");
    code(-1, with_json(R"({"limits":{"max_bananas":1}})"), "unknown limit max_bananas");
    code(-1, with_json("[1]"), "is not a JSON object");
    code(-1, with_json("{"), "is not valid JSON");
    EXPECT_EQ(with_json("").first, 0);
    EXPECT_EQ(with_json("{}").first, 0);
    EXPECT_EQ(with_json(R"({"graph_k":3,"deadline_ms":0,"apply_budget":8,"limits":{"max_rows":5}})").first, 0);
    // A caller built before options_json: the trailing member is not read.
    o = base_options();
    o.options_json = aprn_v2_bytes{reinterpret_cast<const uint8_t*>(0x10), 99};
    o.struct_size = offsetof(aprn_v2_options, options_json);
    EXPECT_EQ(open_with(path, o).first, 0);
    // A newer, larger struct is read up to the known size.
    o = base_options();
    o.struct_size = sizeof(aprn_v2_options) + 16;
    EXPECT_EQ(open_with(path, o).first, 0);
    expect_contract(envelopes);
}

TEST_F(Cql2Ring, TheV2AbiReturnsTheCppSessionsTypedResultsWithTheirStatus) {
    const std::vector<std::string> statements = {
        "STATS", "PATHFIND 0 TO 10 AS r", "PREDICT max=10 AS p", "FORK b FROM base", "USE b",
        "APPLY p max=1", "EXPLAIN PATHFIND 0 TO 10", "COMPARE b WITH base measures=\"edges,paths\" reference=r",
        "HOMOLOGY sample=8", "UNDO"};
    Session cpp(*s_, options());
    V2 c(arena_file_.string(), APRN_V2_FLAG_EXPERIMENTS, R"({"operation_prefix":"t","graph_k":3})");
    ASSERT_EQ(c.status, 0) << json_of(c.error);
    std::vector<std::string> got;
    for (const auto& st : statements) {
        const auto want = cpp.run(st, false);
        const auto [status, json] = c.run(st);
        EXPECT_EQ(status, 0) << st << ": " << json;
        EXPECT_EQ(without_at(json + "\n"), without_at(last(want).json + "\n")) << st;
        got.push_back(json);
    }
    // Domain errors: typed, with the status of their class.
    const auto expect = [&](const std::string& st, int32_t status, const std::string& code_name) {
        const auto [s, j] = c.run(st);
        EXPECT_EQ(s, status) << st << ": " << j;
        EXPECT_TRUE(has(j, "\"code\":\"" + code_name + "\"")) << j;
        got.push_back(j);
    };
    expect("FROBNICATE", -1, "SYNTAX");
    expect("UNDO", -6, "NOTHING_TO_UNDO");
    expect("SAVE r AS \"r.json\"", -2, "CAPABILITY");
    expect("STATS; STATS", -1, "SYNTAX");  // one statement per call
    {
        const auto [s, j] = c.run(std::string("STATS\0", 6));
        EXPECT_EQ(s, -1);
        EXPECT_TRUE(has(j, "\"begin\":5,\"end\":6")) << j;
        got.push_back(j);
    }
    expect_contract(got);
    // PARTIAL is its own status.
    V2 cut(arena_file_.string(), 0, R"({"limits":{"max_rows":5}})");
    ASSERT_EQ(cut.status, 0);
    const auto [ps, pj] = cut.run("COMMUNITY");
    EXPECT_EQ(ps, 2) << pj;
    EXPECT_TRUE(has(pj, "\"status\":\"PARTIAL\""));
    // Null handles and outputs.
    aprn_v2_result* r = reinterpret_cast<aprn_v2_result*>(1);
    EXPECT_EQ(aprn_v2_execute(nullptr, bytes("STATS"), nullptr, &r), -1);
    EXPECT_TRUE(has(json_of(r), "session is NULL"));
    aprn_v2_result_release(r);
    EXPECT_EQ(aprn_v2_execute(c.s, bytes("STATS"), nullptr, nullptr), -1);
    EXPECT_EQ(aprn_v2_execute(c.s, aprn_v2_bytes{nullptr, 4}, nullptr, &r), -1);
    aprn_v2_result_release(r);
    aprn_v2_bytes b{reinterpret_cast<const uint8_t*>(1), 9};
    EXPECT_EQ(aprn_v2_result_json(nullptr, &b), -1);
    EXPECT_EQ(b.data, nullptr);
    EXPECT_EQ(b.size, 0u);
    EXPECT_EQ(aprn_v2_result_status(nullptr), -1);
    aprn_v2_cancel_request(nullptr);
}

TEST_F(Cql2Ring, AV2ResultOutlivesItsSessionAndACancelStopsOnlyItsCall) {
    aprn_v2_result* kept = nullptr;
    {
        V2 c(arena_file_.string(), 0, "");
        ASSERT_EQ(c.status, 0);
        ASSERT_EQ(aprn_v2_execute(c.s, bytes("PATHFIND 0 TO 10"), nullptr, &kept), 0);
        aprn_v2_cancel* t = aprn_v2_cancel_new();
        ASSERT_NE(t, nullptr);
        aprn_v2_cancel_request(t);
        const auto [s, j] = c.run("STATS", t);
        EXPECT_EQ(s, -5) << j;
        EXPECT_TRUE(has(j, "\"code\":\"INTERRUPTED\""));
        aprn_v2_cancel_release(t);
        EXPECT_EQ(c.run("STATS").first, 0);
    }
    // The session is closed; the result is still whole.
    const std::string j = json_of(kept);
    EXPECT_TRUE(has(j, "\"kind\":\"path\"")) << j;
    aprn_v2_result_release(kept);
}

TEST_F(Cql2Ring, InspectModeRefusesBranchStatementsAndCapabilitiesSaySo) {
    ScratchDir dir;
    V2 inspect(arena_file_.string(), 0, "");
    ASSERT_EQ(inspect.status, 0);
    for (const std::string st : {"FORK b FROM base", "UNDO", "REDO", "RESTORE b FROM \"x.json\""}) {
        const auto [s, j] = inspect.run(st);
        EXPECT_EQ(s, -2) << st << ": " << j;
        EXPECT_TRUE(has(j, "experiments are not enabled")) << j;
    }
    EXPECT_EQ(inspect.run("USE base").first, 0);
    EXPECT_EQ(inspect.run("PATHFIND 0 TO 10").first, 0);
    const auto caps = [](const V2& v) {
        aprn_v2_result* r = nullptr;
        EXPECT_EQ(aprn_v2_capabilities(v.s, &r), 0);
        const auto j = confy::Value::parse(json_of(r));
        aprn_v2_result_release(r);
        return j;
    };
    const auto names = [](const confy::Value& a) {
        std::set<std::string> out;
        for (const auto& x : a) out.insert(x.get<std::string>());
        return out;
    };
    const auto ci = caps(inspect);
    EXPECT_EQ(ci["schema"].get<std::string>(), "aprn.capabilities/1");
    EXPECT_EQ(ci["abi"]["major"].get<int>(), 2);
    EXPECT_EQ(ci["dialect"].get<int>(), 2);
    EXPECT_EQ(ci["result_schema"].get<std::string>(), "aprn.result/2.0");
    EXPECT_FALSE(ci["flags"]["transient_experiments"].get<bool>());
    EXPECT_FALSE(ci["callbacks"]["embed"].get<bool>());
    EXPECT_FALSE(ci["callbacks"]["save"].get<bool>());
    EXPECT_TRUE(ci["session"].contains("graph_source"));
    EXPECT_TRUE(ci["session"].contains("generation"));
    const auto si = names(ci["statements"]);
    EXPECT_TRUE(si.count("PATHFIND") && si.count("USE") && si.count("COMPARE"));
    EXPECT_FALSE(si.count("FORK") || si.count("APPLY") || si.count("RESTORE") || si.count("SAVE"));
    const auto vi = names(ci["variants"]);
    EXPECT_TRUE(vi.count("path") && vi.count("error") && vi.count("hits"));
    EXPECT_FALSE(vi.count("saved") || vi.count("restored"));

    V2 full(arena_file_.string(), APRN_V2_FLAG_EXPERIMENTS,
            "{\"output_dir\":" + util::json_quote(dir.path().string()) + "}");
    ASSERT_EQ(full.status, 0) << json_of(full.error);
    const auto cf = caps(full);
    EXPECT_TRUE(cf["flags"]["transient_experiments"].get<bool>());
    EXPECT_TRUE(cf["callbacks"]["save"].get<bool>());
    const auto sf = names(cf["statements"]);
    EXPECT_TRUE(sf.count("FORK") && sf.count("APPLY") && sf.count("RESTORE") && sf.count("SAVE"));
    const auto vf = names(cf["variants"]);
    EXPECT_TRUE(vf.count("saved") && vf.count("restored") && vf.count("branch"));
    // Every variant the capabilities name is defined by the result schema,
    // and the revision they report is the schema's (review 6ae6cee P2: the
    // design draft uses the same label).
    std::ifstream schema_in(std::string(APEIRON_SOURCE_DIR) + "/contracts/result.schema.json");
    const auto schema = confy::Value::parse(schema_in);
    for (const auto& v : vf) EXPECT_TRUE(schema["$defs"].contains(v)) << v;
    EXPECT_EQ(cf["result_schema_revision"].get<int>(), schema["x-aprn-revision"].get<int>());
    EXPECT_EQ(ci["result_schema_revision"].get<int>(), 2);
    // Saved and restored across two v2 sessions.
    EXPECT_EQ(full.run("FORK b FROM base").first, 0);
    EXPECT_EQ(full.run("SAVE b AS \"b.json\"").first, 0);
    V2 other(arena_file_.string(), APRN_V2_FLAG_EXPERIMENTS,
             "{\"output_dir\":" + util::json_quote(dir.path().string()) + "}");
    const auto [rs, rj] = other.run("RESTORE b FROM \"b.json\"");
    EXPECT_EQ(rs, 0) << rj;
    EXPECT_TRUE(has(rj, "\"kind\":\"restored\""));
    // A file that is not there: a file error.
    EXPECT_EQ(other.run("RESTORE c FROM \"none.json\"").first, -3);
}

// ---- EXP-02: an explanation over its budget comes in chunks with a cursor ---------

TEST(ExplainChunks, CutsWithinTheBudgetAndNeverInsideACharacter) {
    using apeiron::query::cql2::explain_chunk_starts;
    EXPECT_EQ(explain_chunk_starts("", 64), (std::vector<std::size_t>{0}));
    EXPECT_EQ(explain_chunk_starts("abcdefgh", 3), (std::vector<std::size_t>{0, 3, 6}));
    EXPECT_EQ(explain_chunk_starts("abcdef", 3), (std::vector<std::size_t>{0, 3}));
    // "é" is two bytes: a cut never lands between them.
    const std::string t = "a\xc3\xa9\xc3\xa9\xc3\xa9";  // a é é é: 7 bytes
    EXPECT_EQ(explain_chunk_starts(t, 2), (std::vector<std::size_t>{0, 1, 3, 5}));
    EXPECT_EQ(explain_chunk_starts(t, 4), (std::vector<std::size_t>{0, 3}));  // "aé", then "éé"
    EXPECT_EQ(explain_chunk_starts(t, 3), (std::vector<std::size_t>{0, 3, 5}));
    // A character wider than the budget is still taken whole.
    EXPECT_EQ(explain_chunk_starts("\xf0\x9f\x8c\x8a!", 1), (std::vector<std::size_t>{0, 4}));
}

TEST_F(Cql2Ring, AnExplanationOverItsBudgetComesInChunksBoundToTheSnapshot) {
    auto o = options();
    Session q(*s_, o);
    const std::string read = "SELECT * FROM nodes LIMIT 20";
    const auto whole = ok(q, "EXPLAIN " + read, false);
    const auto w = confy::Value::parse(last(whole).json);
    const std::string full = w["result"]["result"].dump();
    ASSERT_GT(full.size(), 400u);
    // Within the budget: the explanation as before.
    {
        const auto r = ok(q, "EXPLAIN budget=1000000 " + read, false);
        const auto v = confy::Value::parse(last(r).json);
        EXPECT_FALSE(v["result"].contains("chunk"));
        EXPECT_EQ(v["result"]["result"].dump(), full);
    }
    // Over it: chunks whose texts make up the complete result, each with
    // the whole trail, the next one named by its cursor.
    std::string joined, after;
    std::vector<std::string> cursors;
    std::size_t index = 0, count = 0;
    while (true) {
        const std::string stmt = "EXPLAIN budget=150" + (after.empty() ? "" : " after=\"" + after + "\"") + " " + read;
        const auto r = ok(q, stmt, false);
        EXPECT_EQ(last(r).status, "OK");
        const auto v = confy::Value::parse(last(r).json);
        const auto& ex = v["result"];
        EXPECT_TRUE(ex["result"].is_null());
        EXPECT_EQ(ex["trail"].dump(), w["result"]["trail"].dump());  // caveats are never cut
        const auto& ch = ex["chunk"];
        EXPECT_EQ(ch["index"].get<uint64_t>(), index);
        EXPECT_EQ(ch["result_kind"].get<std::string>(), "table");
        EXPECT_LE(ch["end"].get<uint64_t>() - ch["begin"].get<uint64_t>(), 150u);
        EXPECT_EQ(ch["begin"].get<uint64_t>(), joined.size());
        count = ch["count"].get<uint64_t>();
        joined += ch["text"].get<std::string>();
        expect_contract(jsons(r));
        ++index;
        if (ch["next"].is_null()) break;
        after = ch["next"].get<std::string>();
        cursors.push_back(after);
        ASSERT_LT(index, 100u);
    }
    EXPECT_EQ(index, count);
    EXPECT_GE(count, 3u);
    EXPECT_EQ(confy::Value::parse(joined).dump(), full);
    // The same request gives the same cursors.
    EXPECT_EQ(confy::Value::parse(last(ok(q, "EXPLAIN budget=150 " + read, false)).json)["result"]["chunk"]["next"]
                  .get<std::string>(),
              cursors[0]);
    // A cursor continues only its own explanation: another budget, another
    // statement, or the same statement on another branch head is STALE.
    const auto stale = [&](const std::string& stmt) {
        const auto r = q.run(stmt, false);
        EXPECT_EQ(last(r).code, "STALE") << stmt << "\n" << last(r).json;
        EXPECT_EQ(last(r).exit_code, 6);
    };
    stale("EXPLAIN budget=151 after=\"" + cursors[0] + "\" " + read);
    stale("EXPLAIN budget=150 after=\"" + cursors[0] + "\" SELECT * FROM nodes LIMIT 19");
    stale("EXPLAIN budget=150 after=\"cursor:" + std::string(64, '0') + "\" " + read);
    ok(q, "FORK trial FROM base; USE trial; EXCLUDE PASSAGE \"3\"", true);
    stale("EXPLAIN budget=150 after=\"" + cursors[0] + "\" " + read);
    // The same branch at another head, with the same result: rows 0-4 do
    // not touch the edge 12-13, so only the head tells the cursor apart.
    const std::string few = "SELECT * FROM nodes LIMIT 5";
    const auto first = confy::Value::parse(last(ok(q, "EXPLAIN budget=100 " + few, false)).json)["result"]["chunk"];
    ASSERT_FALSE(first["next"].is_null());
    ok(q, "EXCLUDE EDGE \"12-13\"", false);
    const auto again = confy::Value::parse(last(ok(q, "EXPLAIN budget=100 " + few, false)).json)["result"]["chunk"];
    EXPECT_EQ(again["digest"].get<std::string>(), first["digest"].get<std::string>());
    stale("EXPLAIN budget=100 after=\"" + first["next"].get<std::string>() + "\" " + few);
    // The same statement at the same head in a session whose limits change
    // the result (a lower max_rows cuts the rows): the digest tells it apart.
    {
        Session full_rows(*s_, options());
        const auto c0 = confy::Value::parse(last(full_rows.run("EXPLAIN budget=150 COMMUNITY", false)).json);
        const std::string next = c0["result"]["chunk"]["next"].get<std::string>();
        EXPECT_EQ(last(full_rows.run("EXPLAIN budget=150 after=\"" + next + "\" COMMUNITY", false)).status, "OK");
        auto lo = options();
        lo.limits.max_rows = 5;
        Session cut(*s_, lo);
        const auto r = cut.run("EXPLAIN budget=150 after=\"" + next + "\" COMMUNITY", false);
        EXPECT_EQ(last(r).code, "STALE") << last(r).json;
    }
    // The check: after needs budget, a cursor's shape, and budget's range.
    const std::string cursor = "\"cursor:" + std::string(64, 'a') + "\"";
    const auto refused = [&](const std::string& stmt, const std::string& code) {
        const auto r = q.run(stmt, false);
        EXPECT_EQ(last(r).code, code) << stmt << "\n" << last(r).json;
    };
    refused("EXPLAIN after=" + cursor + " STATS", "WRONG_MODE");
    refused("EXPLAIN budget=64 after=\"x\" STATS", "TYPE");
    refused("EXPLAIN budget=64 after=\"cursor:0000\" STATS", "TYPE");
    refused("EXPLAIN budget=10 STATS", "RANGE");
}

// ---- PRD-02: changed inputs before any delta ---------------------------------------

TEST_F(Cql2Ring, ACompareListsTheChangedInputsBeforeItsDeltas) {
    Session q(*s_, options());
    auto r = ok(q, "FORK a FROM base; USE a; EXCLUDE EDGE \"2-3\"; EXCLUDE PASSAGE \"7\"; "
                   "FORK b FROM a; FORK c FROM base; USE c; EXCLUDE EDGE \"2-3\"; EXCLUDE PASSAGE \"9\"; "
                   "COMPARE a WITH base; COMPARE base WITH a; COMPARE b WITH a; COMPARE a WITH c");
    const auto res = [&](std::size_t i) { return confy::Value::parse(r.outcomes[i].json)["result"]; };
    // a against base: a's two operations, on a's side, in view order; the
    // list comes before the measures in the record.
    const std::string& ab = r.outcomes[9].json;
    EXPECT_LT(ab.find("\"changes\""), ab.find("\"measures\""));
    auto ch = res(9)["changes"];
    ASSERT_EQ(ch.size(), 2u) << ab;
    EXPECT_EQ(ch[0]["side"].get<std::string>(), "left");
    EXPECT_EQ(ch[0]["input"].get<std::string>(), "operation");
    EXPECT_EQ(ch[0]["op"].get<std::string>(), "exclude");
    EXPECT_EQ(ch[0]["target"].get<std::string>(), "edge 2-3");
    EXPECT_EQ(ch[1]["target"].get<std::string>(), "passage 7");
    EXPECT_FALSE(res(9)["edges"]["removed"].empty());
    // Swapped, the same operations are on the right.
    ch = res(10)["changes"];
    ASSERT_EQ(ch.size(), 2u);
    EXPECT_EQ(ch[0]["side"].get<std::string>(), "right");
    EXPECT_EQ(ch[1]["side"].get<std::string>(), "right");
    // Inherited operations are not changes; with none, there is no delta.
    EXPECT_TRUE(res(11)["changes"].empty()) << r.outcomes[11].json;
    EXPECT_TRUE(res(11)["edges"]["added"].empty());
    EXPECT_TRUE(res(11)["edges"]["removed"].empty());
    // The same exclusion made separately on c matches a's by content; each
    // side's own passage exclusion is listed, the named side's first.
    ch = res(12)["changes"];
    ASSERT_EQ(ch.size(), 2u) << r.outcomes[12].json;
    EXPECT_EQ(ch[0]["side"].get<std::string>(), "left");
    EXPECT_EQ(ch[0]["target"].get<std::string>(), "passage 7");
    EXPECT_EQ(ch[1]["side"].get<std::string>(), "right");
    EXPECT_EQ(ch[1]["target"].get<std::string>(), "passage 9");
    expect_contract(jsons(r));
    // An exclusion repeated on d changes nothing and is not an operation,
    // so d differs from c as a does.
    const auto d = ok(q, "FORK d FROM a; USE d; EXCLUDE EDGE \"2-3\"; COMPARE d WITH c");
    EXPECT_TRUE(has(d.outcomes[2].json, "\"changed\":false")) << d.outcomes[2].json;
    ch = confy::Value::parse(last(d).json)["result"]["changes"];
    std::vector<std::string> got;
    for (const auto& c : ch) got.push_back(c["side"].get<std::string>() + " " + c["target"].get<std::string>());
    EXPECT_EQ(got, (std::vector<std::string>{"left passage 7", "right passage 9"})) << last(d).json;
}

// ---- PRD-01: units, directions and limitations in an explanation -------------------

TEST_F(Cql2Ring, AnExplanationStatesUnitsDirectionsAndLimitations) {
    Session q(*s_, options());
    const auto explain = [&](const std::string& stmt) {
        const auto r = q.run("EXPLAIN " + stmt, false);
        EXPECT_EQ(last(r).status == "ERROR", false) << stmt << "\n" << last(r).json;
        return confy::Value::parse(last(r).json)["result"];
    };
    const auto fields = [](const confy::Value& e) {
        std::vector<std::string> out;
        for (const auto& qv : e["quantities"]) out.push_back(qv["field"].get<std::string>());
        return out;
    };
    const auto has_limit = [](const confy::Value& e, const std::string& part) {
        for (const auto& l : e["limitations"])
            if (l.get<std::string>().find(part) != std::string::npos) return true;
        return false;
    };
    auto e = explain("PATHFIND 0 TO 10");
    EXPECT_EQ(fields(e), (std::vector<std::string>{"cost", "hops"}));
    EXPECT_NE(e["quantities"][0]["unit"].get<std::string>().find("sum of the relation lengths"), std::string::npos);
    EXPECT_EQ(e["quantities"][0]["direction"].get<std::string>(), "lower is closer");
    EXPECT_TRUE(has_limit(e, "approximate nearest-neighbour index"));
    // The ring's rows have verified passages with evidence families.
    EXPECT_FALSE(has_limit(e, "no verified source passage"));
    EXPECT_FALSE(has_limit(e, "no evidence family"));
    e = explain("PATHFIND 0 TO 10 mode=widest");
    EXPECT_EQ(e["quantities"][0]["direction"].get<std::string>(), "higher is wider");
    e = explain("PATHFIND 0 TO 10 mode=hops");
    EXPECT_EQ(e["quantities"][0]["unit"].get<std::string>(), "relations on the route");
    e = explain("PATHFIND 0 TO 10 mode=alternatives");
    EXPECT_EQ(fields(e), (std::vector<std::string>{"routes[].cost", "routes[].hops"}));
    e = explain("NEAREST 0");
    EXPECT_EQ(fields(e), (std::vector<std::string>{"rows[].distance", "rows[].score"}));
    EXPECT_TRUE(has_limit(e, "approximate index"));
    EXPECT_FALSE(has_limit(e, "nearest-neighbour index"));
    // An exhaustive or lexical search uses no approximate index.
    EXPECT_TRUE(has_limit(explain("SEARCH \"station marker\" k=3"), "approximate index"));
    EXPECT_FALSE(has_limit(explain("SEARCH \"station marker\" k=3 mode=exact"), "approximate index"));
    EXPECT_FALSE(has_limit(explain("SEARCH \"station marker\" k=3 mode=lexical"), "approximate index"));
    e = explain("PREDICT max=5");
    EXPECT_EQ(fields(e), (std::vector<std::string>{"rows[].score"}));
    EXPECT_NE(e["quantities"][0]["unit"].get<std::string>().find("not a probability"), std::string::npos);
    EXPECT_TRUE(has_limit(e, "is not a probability"));
    e = explain("COMMUNITY");
    EXPECT_EQ(fields(e), (std::vector<std::string>{"modularity"}));
    e = explain("HOMOLOGY space=vectors");
    EXPECT_EQ(fields(e), (std::vector<std::string>{"intervals[].birth", "intervals[].death"}));
    EXPECT_NE(e["quantities"][0]["unit"].get<std::string>().find("Euclidean"), std::string::npos);
    EXPECT_FALSE(has_limit(e, "nearest-neighbour index"));
    e = explain("HOMOLOGY space=flag");
    EXPECT_TRUE(has_limit(e, "nearest-neighbour index"));
    e = explain("STATS");
    EXPECT_TRUE(fields(e).empty());
    EXPECT_FALSE(has_limit(e, "the result is"));
    // A masked row on the branch, one or several.
    ok(q, "FORK m FROM base; USE m; EXCLUDE PASSAGE \"7\"");
    EXPECT_TRUE(has_limit(explain("PATHFIND 0 TO 10"), "1 row is masked"));
    ok(q, "EXCLUDE PASSAGE \"8\"", false);
    EXPECT_TRUE(has_limit(explain("PATHFIND 0 TO 10"), "2 rows are masked"));
    // A partial result says so.
    auto lo = options();
    lo.limits.max_rows = 5;
    Session cut(*s_, lo);
    const auto r = cut.run("EXPLAIN COMMUNITY", false);
    ASSERT_EQ(last(r).status, "PARTIAL") << last(r).json;
    EXPECT_TRUE(has_limit(confy::Value::parse(last(r).json)["result"], "the result is PARTIAL"));
    expect_contract({last(r).json});
}

TEST_F(Cql2Ring, MissingProvenanceIsAVisibleLimitation) {
    const auto reopen_without = [&](const std::filesystem::path& side) {
        s_.reset();
        std::filesystem::remove(side);
        ArenaSession::Options o;
        o.read_only = true;
        o.graph_k = 3;
        s_ = ArenaSession::open(arena_file_.string(), o);
        ASSERT_TRUE(s_.has_value());
    };
    const auto limits = [&](const std::string& stmt) {
        Session q(*s_, options());
        const auto r = q.run("EXPLAIN " + stmt, false);
        const auto v = confy::Value::parse(last(r).json);
        std::vector<std::string> out;
        for (const auto& l : v["result"]["limitations"]) out.push_back(l.get<std::string>());
        expect_contract({last(r).json});
        return out;
    };
    const auto mentions = [](const std::vector<std::string>& ls, const std::string& part) {
        return std::any_of(ls.begin(), ls.end(), [&](const std::string& l) { return l.find(part) != std::string::npos; });
    };
    EXPECT_FALSE(mentions(limits("PATHFIND 0 TO 10"), "no verified source passage"));
    // Without the lineage no row has a verified source passage: each row
    // the result names is counted, once.
    reopen_without(systems::lineage_path(arena_file_.path()));
    auto l = limits("PATHFIND 0 TO 10");
    EXPECT_TRUE(mentions(l, "3 rows in the result have no verified source passage")) << ::testing::PrintToString(l);
    // Rows shared by several routes are counted once.
    {
        Session q(*s_, options());
        const auto r = q.run("EXPLAIN PATHFIND 0 TO 10 mode=alternatives", false);
        const auto v = confy::Value::parse(last(r).json);
        std::set<std::string> distinct;
        std::size_t named = 0;
        for (const auto& rt : v["result"]["result"]["routes"])
            for (const auto& n : rt["nodes"]) {
                distinct.insert(n.get<std::string>());
                ++named;
            }
        ASSERT_GT(named, distinct.size()) << last(r).json;
        std::vector<std::string> ls;
        for (const auto& x : v["result"]["limitations"]) ls.push_back(x.get<std::string>());
        EXPECT_TRUE(mentions(ls, std::to_string(distinct.size()) + " rows in the result")) << ::testing::PrintToString(ls);
    }
    l = limits("PATHFIND 0 TO 1");
    EXPECT_TRUE(mentions(l, "2 rows in the result")) << ::testing::PrintToString(l);
    l = limits("PATHFIND 0 TO 0");
    EXPECT_TRUE(mentions(l, "1 row in the result has no verified source passage")) << ::testing::PrintToString(l);
    EXPECT_FALSE(mentions(limits("STATS"), "no verified source passage"));
}

// ---- PRD-04: every mutation states its object and lifetime --------------------------

TEST_F(Cql2Ring, EveryBranchStatementStatesWhatItChangesAndForHowLong) {
    ScratchDir dir;
    Session q(*s_, options(dir.path()));
    const auto r = ok(q, "PREDICT max=5 AS p; FORK b FROM base; USE b; APPLY p max=1; EXCLUDE PASSAGE \"3\"; UNDO; "
                         "REDO; SAVE b AS \"b.json\"; STATS AS s; SAVE s AS \"s.json\"; RESTORE c FROM \"b.json\"; "
                         "USE base; DISCARD c");
    const auto effect = [&](std::size_t i) {
        const auto v = confy::Value::parse(r.outcomes[i].json)["result"]["effect"];
        return std::pair{v["object"].get<std::string>(), v["lifetime"].get<std::string>()};
    };
    const auto starts = [](const std::string& s, const std::string& p) { return s.rfind(p, 0) == 0; };
    EXPECT_TRUE(starts(effect(1).first, "a new branch b: a view of the pinned baseline")) << effect(1).first;
    EXPECT_NE(effect(1).second.find("SAVE records it"), std::string::npos);
    EXPECT_EQ(effect(2).first, "the session's active branch, where later statements read and write");
    EXPECT_EQ(effect(2).second, "this session");
    EXPECT_TRUE(starts(effect(3).first, "branch b's view: overlay links from proposals, not relations of the corpus"));
    EXPECT_TRUE(starts(effect(4).first, "branch b's view: masked rows or hidden relations, not deletions"));
    for (std::size_t i : {3u, 4u, 5u, 6u})
        EXPECT_TRUE(starts(effect(i).second, "this session, until UNDO or DISCARD")) << i;
    EXPECT_TRUE(starts(effect(5).first, "branch b's head")) << effect(5).first;
    EXPECT_TRUE(starts(effect(6).first, "branch b's head")) << effect(6).first;
    EXPECT_EQ(effect(7).first, "a new file at path: a reproducible record of branch b's alternate view");
    EXPECT_TRUE(starts(effect(7).second, "on disk until removed"));
    EXPECT_EQ(effect(9).first, "a new file at path: the record of result s");
    EXPECT_EQ(effect(10).first, "a new branch c rebuilt from the saved record");
    EXPECT_TRUE(starts(effect(12).first, "branch c and its operations, removed from the session"));
    EXPECT_TRUE(starts(effect(12).second, "permanent for this session"));
    expect_contract(jsons(r));
}

// Operational signal aprn_candidates_total: where search candidates go.
TEST_F(Cql2Ring, SearchCountsItsCandidatesByStageAndDisposition) {
    Session q(*s_, options());
    const auto n = [](const char* stage, const char* disposition) {
        return core::metric_counter("aprn_candidates_total", {{"stage", stage}, {"disposition", disposition}});
    };
    core::metrics_reset();
    (void)ok(q, "SEARCH \"reading 20\" k=3 mode=lexical");
    const uint64_t lexical = n("lexical", "retrieved");
    EXPECT_GE(lexical, 3u);
    EXPECT_EQ(n("result", "returned"), 3u);
    EXPECT_EQ(n("result", "cut"), lexical - 3u);
    core::metrics_reset();
    (void)ok(q, "SEARCH \"station marker\" k=3 mode=exact");
    const uint64_t retrieved = n("dense", "retrieved");
    EXPECT_GE(retrieved, 3u);
    EXPECT_EQ(n("dense", "kept"), 3u);
    EXPECT_EQ(retrieved, n("dense", "kept") + n("dense", "deleted") + n("dense", "masked") + n("dense", "duplicate") +
                             n("dense", "over_limit"));
    EXPECT_EQ(n("result", "returned"), 3u);
    // On a branch hiding the best passage and the worst: the index is asked
    // for k + 2, the best comes back masked and one candidate is over k.
    const std::string all = last(ok(q, "SEARCH \"station marker\" k=20 mode=exact")).json;
    std::vector<std::string> ids;
    for (std::size_t at = all.find("\"passage_id\":\""); at != std::string::npos;
         at = all.find("\"passage_id\":\"", at + 1)) {
        const std::size_t b = at + 14;
        ids.push_back(all.substr(b, all.find('"', b) - b));
    }
    ASSERT_GE(ids.size(), 6u);
    core::metrics_reset();
    (void)ok(q, "FORK hide FROM base; USE hide; EXCLUDE PASSAGE \"" + ids.front() + "\"; EXCLUDE PASSAGE \"" +
                    ids.back() + "\"; SEARCH \"station marker\" k=3 mode=exact");
    EXPECT_EQ(n("dense", "retrieved"), 5u);
    EXPECT_EQ(n("dense", "masked"), 1u);
    EXPECT_EQ(n("dense", "over_limit"), 1u);
    EXPECT_EQ(n("dense", "kept"), 3u);
    core::metrics_reset();
}

#ifndef _WIN32
TEST(Cql2Cli, DialectOneSearchesNameTheFixtureEncoder) {
    if (apeiron::test::aprn_binary_path().empty()) GTEST_SKIP() << "aprn binary not built";
    ScratchDir dir;
    const auto text = dir.path() / "n.txt";
    std::ofstream(text) << "Gulls over the estuary.\n\nA ferry at the estuary pier.\n\nFog on the pier.\n";
    const std::string arena = (dir.path() / "n.aprn").string();
    auto [code, out] = apeiron::test::run_aprn("ingest " + text.string() + " -o " + arena);
    ASSERT_EQ(code, 0) << out;
    for (const char* stmt : {"'SEARCH \"estuary\" k=2'", "'NEAREST 0 k=2'"}) {
        std::tie(code, out) = apeiron::test::run_aprn("cql -f " + arena + " " + stmt);
        ASSERT_EQ(code, 0) << out;
        EXPECT_TRUE(has(out, "[FIXTURE: vectors from the deterministic test encoder StubEmbeddingProvider")) << out;
    }
    // Queried through a real encoder, the stored vectors are still the
    // fixture's: NEAREST keeps the badge.
    if (std::system("python3 -c 'pass' >/dev/null 2>&1") == 0) {
        const std::string enc =
            std::string(" --embed-cmd \"python3 ") + APEIRON_SOURCE_DIR + "/docs/examples/terms.py\"";
        std::tie(code, out) = apeiron::test::run_aprn("cql -f " + arena + enc + " 'NEAREST 0 k=2'");
        ASSERT_EQ(code, 0) << out;
        EXPECT_TRUE(has(out, "[FIXTURE:")) << out;
    }
    // info shows the recorded profile and its fixture flag.
    std::tie(code, out) = apeiron::test::run_aprn("info " + arena);
    ASSERT_EQ(code, 0) << out;
    EXPECT_TRUE(has(out, "    producer:        StubEmbeddingProvider\n")) << out;
    EXPECT_TRUE(has(out, "    fixture:         yes")) << out;
    // Without the lineage companion the arena recorded, the stored vectors
    // are unknown: the implicit stub may not stand in for their encoder
    // (review 6ae6cee, finding 3.2), and info says the profile is unknown.
    std::filesystem::remove(arena + ".lineage.jsonl");
    std::tie(code, out) = apeiron::test::run_aprn("cql -f " + arena + " 'SEARCH \"estuary\" k=2'", "", true);
    EXPECT_NE(code, 0) << out;
    EXPECT_TRUE(has(out, "encoder of the stored vectors is unknown")) << out;
    std::tie(code, out) = apeiron::test::run_aprn("info " + arena);
    EXPECT_TRUE(has(out, "  Profile:         unknown (")) << out;
    EXPECT_TRUE(has(out, "is missing, but this arena recorded one)")) << out;
    // An arena that never recorded a ledger keeps the old reading: the
    // stub query encoder decides, with the fixture badge.
    const std::string bare = (dir.path() / "bare.aprn").string();
    {
        apeiron::core::ArenaOptions o;
        o.path = bare;
        o.size_mb = 8;
        o.entity_capacity = 64;
        apeiron::core::HyperArena a(o);
        apeiron::systems::IngestConfig cfg;
        cfg.hnsw.dim = 8;
        cfg.build_graph = true;
        cfg.graph_k = 2;
        apeiron::systems::IngestPipeline p(a, std::make_unique<apeiron::systems::StubEmbeddingProvider>(8), cfg);
        ASSERT_TRUE(p.ingest_file(text).has_value());
        a.superblock().lineage_digest = 0;  // as written before the binding
        a.flush();
    }
    std::filesystem::remove(bare + ".lineage.jsonl");
    std::tie(code, out) = apeiron::test::run_aprn("info " + bare);
    EXPECT_TRUE(has(out, "unknown (no lineage companion)")) << out;
    std::tie(code, out) = apeiron::test::run_aprn("cql -f " + bare + " 'SEARCH \"estuary\" k=2'");
    ASSERT_EQ(code, 0) << out;
    EXPECT_TRUE(has(out, "[FIXTURE:")) << out;
}
#endif

TEST_F(Cql2Ring, CommunityRefusesASignedRelationUnlessTransformed) {
    // A disputing relation as a negative weight between rows 0 and 10.
    s_->graph().add_edge(0, 10, -1.0f, 1.0f, core::EdgeType::Original);
    Session q(*s_, options());
    const auto refused = last(q.run("COMMUNITY", false));
    EXPECT_EQ(refused.code, "SIGNED_RELATIONS");
    const auto r = ok(q, "COMMUNITY signed=drop; COMMUNITY signed=absolute");
    EXPECT_TRUE(has(r.outcomes[0].json, "\"signed\":\"drop\",\"negative_relations\":2,")) << r.outcomes[0].json;
    EXPECT_TRUE(has(r.outcomes[1].json, "\"signed\":\"absolute\",\"negative_relations\":2,")) << r.outcomes[1].json;
    EXPECT_EQ(last(q.run("COMMUNITY signed=negate", false)).code, "RANGE");
    expect_contract(jsons(r));
    const auto plain = ok(q, "COMMUNITY signed=drop");
    (void)plain;
}

TEST_F(Cql2Ring, CommunityComposesSelectedLayersArithmetically) {
    // The ring is all Original at weight 1: one selected layer reproduces
    // the plain run, and a coefficient scales nothing (one layer).
    Session q(*s_, options());
    auto r = ok(q, "COMMUNITY seed=7; COMMUNITY seed=7 layers=\"Original:2\"");
    const auto count = [](const std::string& j) { return std::stoi(j.substr(j.find("\"count\":") + 8)); };
    const auto memberships = [](const std::string& j) { return j.substr(j.find("\"memberships\":")); };
    EXPECT_EQ(memberships(r.outcomes[0].json), memberships(r.outcomes[1].json));
    EXPECT_EQ(count(r.outcomes[0].json), count(r.outcomes[1].json));
    EXPECT_TRUE(has(r.outcomes[1].json, "\"layers\":{\"composition\":\"arithmetic\",\"denominator\":2,\"selected\":"
                                        "[{\"type\":\"Original\",\"coefficient\":2,\"pairs\":40}],\"pairs\":40,"
                                        "\"unselected\":0,\"parallel\":40}"))
        << r.outcomes[1].json;
    EXPECT_FALSE(has(r.outcomes[0].json, "\"layers\":")) << "only when asked";
    // A Manual relation: unselected when only Original is chosen; a
    // selected layer that holds nothing contributes zero.
    s_->graph().add_edge(0, 10, 1.0f, 1.0f, core::EdgeType::Manual);
    Session q2(*s_, options());  // a session reads the graph as it was opened
    r = ok(q2, "COMMUNITY layers=\"Original\"; COMMUNITY layers=\"Original:1,Manual:1\"; COMMUNITY layers=\"Physarum:1,Original:1\"");
    EXPECT_TRUE(has(r.outcomes[0].json, "\"pairs\":40,\"unselected\":2,")) << r.outcomes[0].json;
    EXPECT_TRUE(has(r.outcomes[1].json, "{\"type\":\"Manual\",\"coefficient\":1,\"pairs\":1}],\"pairs\":41,\"unselected\":0,"))
        << r.outcomes[1].json;
    EXPECT_TRUE(has(r.outcomes[2].json, "[{\"type\":\"Physarum\",\"coefficient\":1,\"pairs\":0},")) << r.outcomes[2].json;
    expect_contract(jsons(r));
    // The Manual layer alone holds one pair: rows 0 and 10 together, every
    // other row alone, whatever the ring says.
    const auto manual = ok(q2, "COMMUNITY layers=\"Manual\"");
    EXPECT_EQ(count(manual.outcomes[0].json), 19) << manual.outcomes[0].json;
    EXPECT_EQ(last(q.run("COMMUNITY layers=\"Bogus:1\"", false)).code, "RANGE");
    EXPECT_EQ(last(q.run("COMMUNITY layers=\"Original:0\"", false)).code, "RANGE");
}

TEST_F(Cql2Ring, PathfindFollowsDirectedRelationsOnlyAsAsked) {
    // A one-way Manual relation 12 → 3 beside the symmetric ring.
    s_->graph().add_directed_edge(12, 3, 1.0f, 1.0f, core::EdgeType::Manual);
    Session q(*s_, options());
    const auto r = ok(q, "PATHFIND 3 TO 12 mode=hops; PATHFIND 3 TO 12 mode=hops direction=in; "
                         "PATHFIND 3 TO 12 mode=hops direction=both; PATHFIND 12 TO 3 mode=hops; "
                         "SELECT * FROM edges WHERE relation = \"manual\"");
    const auto hops = [](const std::string& j) { return std::stoi(j.substr(j.find("\"hops\":") + 7)); };
    EXPECT_TRUE(has(r.outcomes[0].json, "\"mode\":\"hops\",\"direction\":\"out\",")) << r.outcomes[0].json;
    EXPECT_GT(hops(r.outcomes[0].json), 1) << "out never takes 12 → 3 backwards";
    EXPECT_TRUE(has(r.outcomes[1].json, "\"direction\":\"in\",")) << r.outcomes[1].json;
    EXPECT_EQ(hops(r.outcomes[1].json), 1);
    EXPECT_EQ(hops(r.outcomes[2].json), 1);
    EXPECT_EQ(hops(r.outcomes[3].json), 1) << "out follows it forward";
    // Every route names the stored relation: the same edge id as the
    // forward route and the edges table.
    const auto edge = [](const std::string& j) {
        const auto at = j.find("\"edges\":[\"") + 10;
        return j.substr(at, j.find('"', at) - at);
    };
    const std::string id = edge(r.outcomes[3].json);
    EXPECT_EQ(edge(r.outcomes[1].json), id);
    EXPECT_EQ(edge(r.outcomes[2].json), id);
    EXPECT_TRUE(has(r.outcomes[4].json, id)) << r.outcomes[4].json;
    // Alternatives report the direction; an unknown one is refused.
    const auto alt = ok(q, "PATHFIND 3 TO 12 mode=alternatives direction=in alternatives=2");
    EXPECT_TRUE(has(alt.outcomes[0].json, "\"kind\":\"routes\",\"mode\":\"alternatives\",\"direction\":\"in\",")) << alt.outcomes[0].json;
    EXPECT_EQ(last(q.run("PATHFIND 3 TO 12 direction=reverse", false)).code, "RANGE");
    expect_contract(jsons(r));
    expect_contract(jsons(alt));
}

TEST_F(Cql2Ring, MapperNerveFillsTrianglesFromCommonPointsAndReportsItsBudget) {
    // Chords give degrees 4, 5 and 6 (0: 6; 1, 2, 10, 11: 5), so the degree
    // lens takes 4/6, 5/6 and 1. With m = 3 and o = 0.95 the cells are
    // [a, a + w), [a + s, a + s + w) and [a + 2s, 1], w = (1/3)/1.1, s = w/20:
    // 5/6 lies in all three, 4/6 only in the first, 1 only in the last.
    s_->graph().add_edge(0, 10, 1.0f, 1.0f, core::EdgeType::Original);
    s_->graph().add_edge(0, 2, 1.0f, 1.0f, core::EdgeType::Original);
    s_->graph().add_edge(1, 11, 1.0f, 1.0f, core::EdgeType::Original);
    Session q(*s_, options());
    const std::string m = "MAPPER intervals=3 overlap=0.95 min_pts=1 min_affinity=0";
    const auto r = ok(q, m + "; " + m + " max_triples=0");
    const auto& full = r.outcomes[0].json;
    EXPECT_TRUE(has(full, "\"status\":\"OK\"")) << full;
    // One cluster per cell: 19 passages, the four of degree 5, and those
    // four with passage 0. Each of the four is in all three: one triangle.
    EXPECT_TRUE(has(full, "\"triangles\":[{\"clusters\":[0,1,2],\"shared\":4}]")) << full;
    EXPECT_TRUE(has(full, "{\"clusters\":[1,2],\"shared\":4,\"jaccard\":0.8}")) << full;
    EXPECT_TRUE(has(full, "{\"clusters\":[0,2],\"shared\":4,\"jaccard\":0.2}")) << full;
    EXPECT_TRUE(has(full, "\"hollow_triples\":0,\"complete\":true")) << full;
    const auto& cut = r.outcomes[1].json;
    EXPECT_TRUE(has(cut, "\"status\":\"PARTIAL\"")) << cut;
    EXPECT_TRUE(has(cut, "NERVE_TRUNCATED")) << cut;
    EXPECT_TRUE(has(cut, "\"simplices\":{\"triangles\":[],\"hollow_triples\":null,\"complete\":false}")) << cut;
    expect_contract(jsons(r));
}

TEST_F(Cql2Ring, MapperPointModeClustersStoredVectorsByDistance) {
    Session q(*s_, options());
    const auto r = ok(q, "MAPPER intervals=1 min_pts=2 eps_distance=1000; MAPPER intervals=1 min_pts=2 eps_distance=0.000001; "
                         "MAPPER intervals=1 min_pts=2");
    const auto& wide = r.outcomes[0].json;
    EXPECT_TRUE(has(wide, "\"clustering\":\"points\",\"min_affinity\":null,\"eps_distance\":1000,\"min_pts\":2")) << wide;
    EXPECT_TRUE(has(wide, "\"members_total\":20")) << wide;
    EXPECT_TRUE(has(wide, "\"unmeasured\":[]")) << wide;
    const auto& tight = r.outcomes[1].json;
    EXPECT_TRUE(has(tight, "\"clusters\":[]")) << tight;
    EXPECT_TRUE(has(tight, "\"noise_only\":20")) << tight;
    EXPECT_TRUE(has(r.outcomes[2].json, "\"clustering\":\"graph\",\"min_affinity\":0.5,\"eps_distance\":null")) << r.outcomes[2].json;
    EXPECT_EQ(last(q.run("MAPPER eps_distance=1 min_affinity=0.5", false)).code, "INVALID_INPUT");
    EXPECT_EQ(last(q.run("MAPPER eps_distance=0", false)).code, "RANGE");
    expect_contract(jsons(r));
}

TEST_F(Cql2Ring, MapperReportsTheLensFormulaDomainAndExclusions) {
    Session q(*s_, options());
    // Every passage has four neighbors (i±1, i±5), none of them joined: the
    // density lens is constant 0, a single closed cell.
    const auto r = ok(q, "MAPPER lens=density intervals=4 min_pts=1; MAPPER intervals=4 min_pts=1");
    const auto& d = r.outcomes[0].json;
    EXPECT_TRUE(has(d, "\"lens\":\"density\",\"lens_formula\":\"pairs of distinct neighbors joined either way")) << d;
    EXPECT_TRUE(has(d, "\"lens_domain\":[0,0],\"lens_excluded\":[]")) << d;
    EXPECT_TRUE(has(d, "\"cells\":1,")) << d;
    EXPECT_TRUE(has(r.outcomes[1].json, "\"lens_formula\":\"degree / largest degree\",\"lens_domain\":[1,1]")) << r.outcomes[1].json;
    expect_contract(jsons(r));
}

TEST_F(Cql2Ring, CommunitySeedsReportStabilityByMembershipAndMarkUnstableCommunities) {
    Session q(*s_, options());
    const auto r = ok(q, "COMMUNITY seed=7; COMMUNITY seed=7 seeds=3 stability_threshold=0; "
                         "COMMUNITY seed=7 seeds=3 stability_threshold=1");
    EXPECT_FALSE(has(r.outcomes[0].json, "\"stability\"")) << "one seed: no stability block";
    const auto& lax = r.outcomes[1].json;
    EXPECT_TRUE(has(lax, "\"stability\":{\"seeds\":[7,8,9],\"ari\":{\"mean\":")) << lax;
    EXPECT_TRUE(has(lax, "\"threshold\":0,\"unstable\":0,\"communities\":[{\"community\":0,\"size\":")) << lax;
    EXPECT_FALSE(has(lax, "UNSTABLE_COMMUNITIES")) << lax;
    // The base partition is the same whatever the extra runs.
    EXPECT_EQ(token(lax, "modularity"), token(r.outcomes[0].json, "modularity"));
    const auto& strict = r.outcomes[2].json;
    // At threshold 1 a community is unstable unless every run reproduces it.
    // Seeded Louvain on the ring moves members between runs: ARI and NMI
    // stay below 1 and three communities are marked.
    EXPECT_TRUE(has(strict, "\"threshold\":1,\"unstable\":3,")) << strict;
    EXPECT_TRUE(has(strict, "UNSTABLE_COMMUNITIES: 3 of ")) << strict;
    EXPECT_TRUE(has(strict, "{\"community\":1,\"size\":4,\"jaccard_mean\":0.5,\"jaccard_min\":0.5,\"unstable\":true}"))
        << strict;
    EXPECT_TRUE(has(strict, "\"ari\":{\"mean\":0.4254032258064515,\"min\":0.23387096774193544}")) << strict;
    // At the default 0.5, community 1 (a mean of exactly 0.5) is stable.
    const auto mid = ok(q, "COMMUNITY seed=7 seeds=3");
    EXPECT_TRUE(has(last(mid).json, "{\"community\":1,\"size\":4,\"jaccard_mean\":0.5,\"jaccard_min\":0.5,\"unstable\":false}"))
        << last(mid).json;
    // With a passage excluded every run covers the same visible rows.
    const auto cut = ok(q, "FORK m FROM base; USE m; EXCLUDE PASSAGE \"3\"; COMMUNITY seed=7 seeds=2");
    EXPECT_TRUE(has(last(cut).json, "\"stability\":{\"seeds\":[7,8]")) << last(cut).json;
    EXPECT_TRUE(has(last(cut).json, "\"total\":19")) << last(cut).json;
    EXPECT_EQ(last(q.run("COMMUNITY seeds=65", false)).code, "RANGE");
    expect_contract(jsons(r));
}

TEST_F(Cql2Ring, CommunitySplitReportsComponentsBesideTheUnmodifiedPartition) {
    Session q(*s_, options());
    const auto r = ok(q, "COMMUNITY seed=7; COMMUNITY seed=7 split=components");
    EXPECT_FALSE(has(r.outcomes[0].json, "\"split\":{")) << "no split unless asked";
    const auto& j = r.outcomes[1].json;
    // Louvain's communities on the ring are connected: the split changes
    // nothing, and its recomputed modularity is the reported one.
    EXPECT_TRUE(has(j, "\"disconnected\":0,\"split\":{\"method\":\"components\",\"count\":" + token(j, "count") +
                           ",\"split\":0,\"modularity\":")) << j;
    EXPECT_NEAR(std::stod(token(j.substr(j.find("\"split\":{")), "modularity")), std::stod(token(j, "modularity")), 1e-6) << j;
    EXPECT_EQ(token(j, "modularity"), token(r.outcomes[0].json, "modularity")) << "the unmodified partition stays";
    // A hidden passage stands alone and is not listed.
    const auto cut = ok(q, "FORK m FROM base; USE m; EXCLUDE PASSAGE \"3\"; COMMUNITY seed=7 split=components");
    const auto& c = last(cut).json;
    EXPECT_TRUE(has(c, "\"split\":{\"method\":\"components\"")) << c;
    const std::string block = c.substr(c.find("\"split\":{"));
    const auto own = block.find("\"memberships\":[");
    const auto main_list = block.find("\"memberships\":[", own + 1);  // the unmodified partition's
    EXPECT_EQ(count(block.substr(0, main_list), "\"passage_id\""), 19u) << c;
    expect_contract(jsons(r));
    expect_contract(jsons(cut));
}

TEST_F(Cql2Ring, ConsistencyEvaluatesEveryRelationOnceAndScoresNodesByWeightedRms) {
    // A one-way relation from a higher row to a lower one joins the ring's
    // 40 symmetric relations: it is evaluated, once.
    s_->graph().add_directed_edge(12, 3, 1.0f, 1.0f, core::EdgeType::Manual);
    Session q(*s_, options());
    const auto r = ok(q, "CONSISTENCY");
    const auto& j = r.outcomes[0].json;
    EXPECT_TRUE(has(j, "\"evaluated_relations\":41,\"excluded_relations\":0,")) << j;
    EXPECT_TRUE(has(j, "\"node_scores\":{\"score\":\"weighted_rms\",\"scored\":20,\"unscored\":0,\"highest\":[{\"passage_id\":"))
        << j;
    EXPECT_EQ(count(j.substr(j.find("\"highest\":[")), "\"rms\":"), 10u) << j;
    double last = 1e300;
    for (auto at = j.find("\"rms\":"); at != std::string::npos; at = j.find("\"rms\":", at + 1)) {
        const double v = std::stod(j.substr(at + 6));
        EXPECT_LE(v, last) << "highest first: " << j;
        last = v;
    }
    expect_contract(jsons(r));
    // Passage 0's four neighbours (1, 19, 5, 15) are excluded: it stays
    // visible without a valid weight (unscored); the excluded are not counted.
    const auto e = ok(q, "FORK cut FROM base; USE cut; EXCLUDE PASSAGE \"1\"; EXCLUDE PASSAGE \"19\"; "
                         "EXCLUDE PASSAGE \"5\"; EXCLUDE PASSAGE \"15\"; CONSISTENCY");
    const auto& k = e.outcomes.back().json;
    EXPECT_TRUE(has(k, "\"scored\":15,\"unscored\":1,")) << k;
}

TEST_F(Cql2Ring, CommunityResolutionSweepComparesEachRunWithTheReportedPartition) {
    Session q(*s_, options());
    const auto r = ok(q, "COMMUNITY seed=7; COMMUNITY seed=7 resolutions=\"0.25|1|4\"");
    const auto& plain = r.outcomes[0].json;
    const auto& j = r.outcomes[1].json;
    EXPECT_FALSE(has(plain, "resolution_sweep")) << plain;
    // The sweep leaves the reported partition as it was.
    EXPECT_EQ(plain.substr(plain.find("\"memberships\":[")), j.substr(j.find("\"memberships\":["))) << j;
    const std::string count = token(plain, "count");
    const std::string modularity = token(plain, "modularity");
    // At the reported resolution the run is the reported partition.
    EXPECT_TRUE(has(j, "{\"resolution\":1,\"count\":" + count + ",\"modularity\":" + modularity + ",")) << j;
    const auto at1 = j.find("{\"resolution\":1,");
    const std::string row1 = j.substr(at1, j.find('}', at1) - at1);
    EXPECT_EQ(token(row1, "ari"), "1") << j;
    EXPECT_NEAR(std::stod(token(row1, "nmi")), 1.0, 1e-12) << j;
    // A lower resolution merges, a higher one splits.
    const auto count_at = [&](const std::string& g) {
        const auto at = j.find("{\"resolution\":" + g + ",\"count\":");
        return at == std::string::npos ? -1 : std::stoi(j.substr(at + 23 + g.size()));
    };
    EXPECT_LT(count_at("0.25"), std::stoi(count)) << j;
    EXPECT_GT(count_at("4"), std::stoi(count)) << j;
    expect_contract(jsons(r));
    // An excluded passage is left out of every comparison.
    const auto cut = ok(q, "FORK m FROM base; USE m; EXCLUDE PASSAGE \"3\"; COMMUNITY seed=7 resolutions=\"1\"");
    EXPECT_EQ(token(last(cut).json, "ari"), "1") << last(cut).json;
    for (const char* bad : {"COMMUNITY resolutions=\"0|1\"", "COMMUNITY resolutions=\"1|\"",
                            "COMMUNITY resolutions=\"x\"", "COMMUNITY resolutions=\"1|2|3|4|5|6|7|8|9\""})
        EXPECT_EQ(last(q.run(bad, false)).code, "RANGE") << bad;
    EXPECT_EQ(last(q.run("COMMUNITY resolutions=\"1|1.0\"", false)).code, "TYPE");
}

TEST_F(Cql2Ring, MapperLensesReadDeclaredTimeDisagreementAndQueryRelevance) {
    Session q(*s_, options());
    // Inputs a lens needs are required up front.
    EXPECT_EQ(last(q.run("MAPPER lens=time", false)).code, "REQUIRED");
    EXPECT_EQ(last(q.run("MAPPER lens=relevance", false)).code, "REQUIRED");
    EXPECT_EQ(last(q.run("MAPPER lenses=\"degree|time\"", false)).code, "REQUIRED");
    EXPECT_EQ(last(q.run("MAPPER lenses=\"degree|relevance\" time_field=t", false)).code, "REQUIRED");
    // The ring was ingested from plain text: no metadata to read.
    EXPECT_EQ(last(q.run("MAPPER lens=time time_field=t", false)).code, "UNAVAILABLE");
    // Rows 0-17 hold a date (one with an offset, one as a number of days),
    // row 18 a date-time without a zone, row 19 nothing.
    s_->executor_context().get_metadata = [](uint32_t n) -> std::string {
        if (n == 5) return R"({"t":"2026-01-06T12:00:00+12:00"})";
        if (n == 6) return R"({"t":20460})";
        if (n < 18) return "{\"t\":\"2026-01-" + std::string(n + 1 < 10 ? "0" : "") + std::to_string(n + 1) + "\"}";
        if (n == 18) return R"({"t":"2026-01-19T00:00"})";
        return "{}";
    };
    const auto t = ok(q, "MAPPER lens=time time_field=t intervals=3");
    const auto& tj = last(t).json;
    EXPECT_TRUE(has(tj, "\"lens\":\"time\"")) << tj;
    EXPECT_TRUE(has(tj, "declared event time of metadata field \\\"t\\\" in days since 1970-01-01")) << tj;
    EXPECT_TRUE(has(tj, "\"lens_domain\":[20454,20471]")) << tj;
    EXPECT_EQ(count(tj.substr(tj.find("\"lens_excluded\":["), tj.find(']', tj.find("\"lens_excluded\":[")) -
                                                                   tj.find("\"lens_excluded\":[")),
                    "passage:"),
              2u)
        << tj;
    expect_contract(jsons(t));
    // Disagreement: CONSISTENCY's weighted RMS node score.
    const auto d = ok(q, "MAPPER lens=disagreement intervals=2; CONSISTENCY");
    const auto& dj = d.outcomes[0].json;
    EXPECT_TRUE(has(dj, "\"lens_excluded\":[]")) << dj;
    EXPECT_TRUE(has(dj, "weighted RMS residual of the identity sheaf")) << dj;
    const auto& cj = d.outcomes[1].json;
    const std::string top = token(cj.substr(cj.find("\"highest\":[")), "rms");
    const auto dom = dj.find("\"lens_domain\":[");
    const std::string hi = dj.substr(dj.find(',', dom) + 1, dj.find(']', dom) - dj.find(',', dom) - 1);
    EXPECT_NEAR(std::stod(hi), std::stod(top), 1e-6) << "the lens peaks at the highest node score";
    expect_contract(jsons(d));
    // Relevance: frozen cosine similarity to one embedded question.
    const auto r = ok(q, "MAPPER lens=relevance query=\"station marker 2\" intervals=2");
    const auto& rj = last(r).json;
    EXPECT_TRUE(has(rj, "cosine similarity of the passage vector to the embedded query \\\"station marker 2\\\"")) << rj;
    EXPECT_TRUE(has(rj, "\"lens_excluded\":[]")) << rj;
    const auto rd = rj.find("\"lens_domain\":[");
    const double lo = std::stod(rj.substr(rd + 15));
    EXPECT_GE(lo, -1.0) << rj;
    expect_contract(jsons(r));
    // A passage's own text embeds to its own vector: similarity 1 at the top.
    const auto self = ok(q, "MAPPER lens=relevance query=\"Station 0 logs reading 7 near marker 0.\" intervals=2");
    const auto& sj = last(self).json;
    const auto sd = sj.find("\"lens_domain\":[");
    EXPECT_NEAR(std::stod(sj.substr(sj.find(',', sd) + 1)), 1.0, 1e-5) << sj;
    const auto other = ok(q, "MAPPER lens=relevance query=\"reading 98\" intervals=2");
    EXPECT_NE(last(other).json.substr(last(other).json.find("\"lens_domain\"")),
              rj.substr(rj.find("\"lens_domain\""))) << "another question, another coordinate system";
    // The sweep takes the new lenses too.
    const auto sw = ok(q, "MAPPER intervals=2 lenses=\"degree|time|relevance\" time_field=t query=\"station\"");
    EXPECT_EQ(count(last(sw).json, "\"co_membership_with_base\""), 3u) << last(sw).json;
}

TEST_F(Cql2Ring, ConsistencyReportsItsBaseSpaceNormalizationAndEachMetadataField) {
    Session q(*s_, options());
    const auto e = ok(q, "CONSISTENCY");
    EXPECT_TRUE(has(last(e).json, "\"base_space\":\"graph: passages as vertices, relations as edges, no faces\","
                                  "\"normalization\":\"none: stored vectors as stored\"")) << last(e).json;
    EXPECT_TRUE(has(last(e).json, "\"metadata_fields\":[]")) << last(e).json;
    // A label taking three values around the ring, held by every row but
    // 19. (Four values would not do: every ring step is odd, so the ring is
    // bipartite and n % 4 differs across every relation, an even pattern.)
    s_->executor_context().get_metadata = [](uint32_t n) -> std::string {
        return n == 19 ? std::string("{}") : "{\"label\":\"L" + std::to_string(n % 3) + "\"}";
    };
    const auto m = ok(q, "CONSISTENCY mode=metadata");
    const auto& j = last(m).json;
    EXPECT_TRUE(has(j, "\"normalization\":\"none: exact equality per shared field")) << j;
    EXPECT_TRUE(has(j, "\"metadata_fields\":[{\"field\":\"label\",\"rows\":19,\"coverage\":0.95,\"relations\":36,"
                       "\"cardinality\":3,")) << j;
    EXPECT_TRUE(has(j, "\"binary_encoding_mismatch\":true,\"witness\":{\"src\":\"passage:")) << j;
    EXPECT_TRUE(has(j, "BINARY_ENCODING_MISMATCH: field label takes 3 values")) << j;
    const auto ex = ok(q, "EXPLAIN CONSISTENCY mode=metadata", false);
    EXPECT_TRUE(has(last(ex).json, "metadata basis: a Z2 spanning forest per field")) << last(ex).json;
    expect_contract(jsons(m));
    // An excluded row holds no metadata: coverage and cardinality follow.
    std::string cut = "FORK cut FROM base; USE cut; ";
    for (const int n : {0, 3, 6, 9, 12, 15, 18}) cut += "EXCLUDE PASSAGE \"" + std::to_string(n) + "\"; ";
    const auto c = ok(q, cut + "CONSISTENCY mode=metadata");
    const auto& k = last(c).json;
    EXPECT_TRUE(has(k, "{\"field\":\"label\",\"rows\":12,\"coverage\":0.9230769230769231,")) << k;
    EXPECT_TRUE(has(k, "\"cardinality\":2,")) << k;
}

TEST_F(Cql2Ring, ConsistencyUnitsComparesQuantitiesInTheirCanonicalUnit) {
    Session q(*s_, options());
    EXPECT_EQ(last(q.run("CONSISTENCY mode=units", false)).code, "REQUIRED");
    EXPECT_EQ(last(q.run("CONSISTENCY mode=units field=t", false)).code, "UNAVAILABLE") << "no metadata";
    // Every row 3 s, as "3000 ms", "3 s" or a number with its unit; row 0
    // says 5 s, row 18 cannot be read, row 19 is a length.
    s_->executor_context().get_metadata = [](uint32_t n) -> std::string {
        if (n == 0) return R"({"t":"5 s"})";
        if (n == 18) return R"({"t":"fast"})";
        if (n == 19) return R"({"t":"3 m"})";
        if (n % 3 == 0) return R"({"t":3000,"t_unit":"ms"})";
        return n % 2 ? R"({"t":"3000 ms"})" : R"({"t":"3 s"})";
    };
    const auto r = ok(q, "CONSISTENCY mode=units field=t");
    const auto& j = last(r).json;
    EXPECT_TRUE(has(j, "\"units\":\"absolute difference in the canonical unit\"")) << j;
    EXPECT_TRUE(has(j, "\"threshold\":0,")) << j;
    EXPECT_TRUE(has(j, "\"relations\":33,")) << j;
    EXPECT_TRUE(has(j, "\"inconsistent_relations\":3,")) << j;
    EXPECT_TRUE(has(j, "\"max\":2,")) << j;
    EXPECT_TRUE(has(j, "\"evaluated_relations\":33,\"excluded_relations\":7,")) << j;
    EXPECT_TRUE(has(j, "\"quantity\":{\"field\":\"t\",\"dimension\":\"mixed\",\"canonical_unit\":null,\"rows\":19,"
                       "\"unparsed\":1,\"compared\":33,\"incomparable\":3}")) << j;
    EXPECT_TRUE(has(j, "INCOMPARABLE_UNITS: 3 relation(s)")) << j;
    EXPECT_EQ(count(j.substr(j.find("\"flagged\":["), j.find(']', j.find("\"flagged\":[")) - j.find("\"flagged\":[")),
                    "passage:"),
              4u)
        << "row 0 and its three time neighbours" << j;
    expect_contract(jsons(r));
    // Within 2 s everything agrees; dropping the length row leaves one dimension.
    const auto loose = ok(q, "FORK cut FROM base; USE cut; EXCLUDE PASSAGE \"19\"; "
                             "CONSISTENCY mode=units field=t threshold=2");
    const auto& k = last(loose).json;
    EXPECT_TRUE(has(k, "\"inconsistent_relations\":0,")) << k;
    EXPECT_TRUE(has(k, "\"units\":\"absolute difference in s\"")) << k;
    EXPECT_TRUE(has(k, "\"dimension\":\"time\",\"canonical_unit\":\"s\",\"rows\":18,")) << k;
    // Other modes report no quantity.
    EXPECT_TRUE(has(last(ok(q, "CONSISTENCY")).json, "\"quantity\":null")) << "identity";
    // A unit that is not a string cannot be read.
    s_->executor_context().get_metadata = [](uint32_t) -> std::string { return R"({"t":3,"t_unit":1})"; };
    EXPECT_TRUE(has(last(ok(q, "USE base; CONSISTENCY mode=units field=t")).json, "\"rows\":0,\"unparsed\":20,"));
}

TEST_F(Cql2Ring, PredictStatesItsTargetUniverseProjectionAndWork) {
    Session q(*s_, options());
    const auto r = ok(q, "PREDICT max=5 AS top");
    const auto& j = last(r).json;
    // Spec Part 09: target relation, horizon, population and label source.
    EXPECT_TRUE(has(j, "\"target\":{\"relation\":\"useful_bridge\",\"horizon\":null,"
                       "\"population\":\"every non-neighbour pair joined by a scored path\",\"label_source\":null},"
                       "\"universe\":\"global\",\"projection\":\"unweighted undirected simple projection"))
        << j;
    EXPECT_TRUE(has(j, "\"work\":{\"max_work\":null,\"complete\":true,")) << j;
    EXPECT_NE(token(j, "wedge_estimate"), "0") << j;
    EXPECT_NE(token(j, "l3_estimate"), "0") << j;
    EXPECT_EQ(token(j, "next_row"), "null") << j;
    // Every row carries its path and internal-vertex counts.
    EXPECT_EQ(count(j, "\"paths\":"), 5u) << j;
    EXPECT_EQ(count(j, "\"internal\":"), 5u) << j;
    EXPECT_NE(token(j, "paths"), "0") << j;
    EXPECT_GE(std::stoull(token(j.substr(j.find("\"work\":")), "eligible")), 5u) << "at least the five returned: " << j;
    // Under L3 one path already has two internal vertices.
    const auto l3 = ok(q, "PREDICT method=ch3_l3_v1 max=1000", false);
    bool differs = false;
    const auto& l3j = last(l3).json;
    for (auto at = l3j.find("\"paths\":"); at != std::string::npos; at = l3j.find("\"paths\":", at + 1))
        differs |= token(l3j.substr(at), "paths") != token(l3j.substr(at), "internal");
    EXPECT_TRUE(differs) << l3j;
    expect_contract(jsons(r));
    // LNK-02: a work bound stops the scan; PARTIAL, no global top-k claim.
    const auto p = q.run("PREDICT max=5 max_work=3", false);
    const auto& pj = last(p).json;
    EXPECT_EQ(last(p).status, "PARTIAL") << pj;
    EXPECT_TRUE(has(pj, "\"work\":{\"max_work\":3,\"complete\":false,")) << pj;
    EXPECT_NE(token(pj, "next_row"), "null") << pj;
    // The scan stops before a row whose candidates would pass the bound:
    // row 0 alone has more than three, so nothing is examined.
    EXPECT_TRUE(has(pj, "PARTIAL_SCAN: max_work=3 reached after 0 candidate pairs; rows from 0 on were not "
                        "examined, so the proposals are no global top-k")) << pj;
    EXPECT_EQ(token(pj, "evaluated"), "0") << pj;
    EXPECT_EQ(token(pj, "next_row"), "0") << pj;
    // A wider bound examines the first rows and names the next.
    const auto w = q.run("PREDICT max=5 max_work=40", false);
    const auto& wj = last(w).json;
    EXPECT_EQ(last(w).status, "PARTIAL") << wj;
    const auto evaluated = std::stoull(token(wj, "evaluated"));
    EXPECT_GT(evaluated, 0u) << wj;
    EXPECT_LE(evaluated, 40u) << wj;
    const std::string next = token(wj, "next_row");
    EXPECT_GT(std::stoul(next), 0u) << wj;
    EXPECT_TRUE(has(wj, "after " + std::to_string(evaluated) + " candidate pairs; rows from " + next + " on")) << wj;
    // A named target and the legacy score for comparison.
    const auto l = ok(q, "PREDICT method=legacy_cn_v1 target_relation=citation max=3", false);
    EXPECT_TRUE(has(last(l).json, "\"method\":\"legacy_cn_v1\"")) << last(l).json;
    EXPECT_TRUE(has(last(l).json, "\"target\":{\"relation\":\"citation\",")) << last(l).json;
    const auto rr = ok(q, "PREDICT universe=rerank pairs=top max=5", false);
    EXPECT_TRUE(has(last(rr).json, "\"population\":\"the pairs of proposal result top\"")) << last(rr).json;
    EXPECT_TRUE(has(last(rr).json, "\"universe\":\"rerank\"")) << last(rr).json;
}

TEST_F(Cql2Ring, LinkExplainsAPairAndRecomputesWithoutAWitness) {
    Session q(*s_, options());
    // On the ring, 0 and 2 meet only through row 1.
    auto r = ok(q, "LINK 0 TO 2 AS one");
    const std::string j = last(r).json;
    EXPECT_TRUE(has(j, "\"kind\":\"link\"")) << j;
    EXPECT_TRUE(has(j, "\"method\":\"ch3_l2_v1\"")) << j;
    EXPECT_TRUE(has(j, "\"adjacent\":false")) << j;
    EXPECT_TRUE(has(j, "\"eligible\":true")) << j;
    EXPECT_EQ(count(j, "\"d_internal\":"), 1u) << j;
    EXPECT_TRUE(has(j, "\"excluded\":{\"passages\":[],\"relations\":[]},\"baseline\":null,\"decision_changed\":null"))
        << j;
    const std::string score = token(j, "score");
    EXPECT_NE(score, "0") << j;
    // Under L2 the single internal passage carries the whole score.
    EXPECT_TRUE(has(j, "],\"contribution\":" + score + "}")) << j;
    // Named the other way round, the same pair scores the same and each
    // path runs from the passage named first to the one named second.
    {
        const auto v = confy::Value::parse(last(ok(q, "LINK 2 TO 0 method=ch3_l3_v1", false)).json)["result"];
        const auto w = confy::Value::parse(last(ok(q, "LINK 0 TO 2 method=ch3_l3_v1", false)).json)["result"];
        EXPECT_EQ(v["score"].get<double>(), w["score"].get<double>());
        ASSERT_EQ(v["paths"].size(), w["paths"].size());
        const auto back = confy::Value::parse(last(ok(q, "LINK 2 TO 0", false)).json)["result"];
        ASSERT_FALSE(back["paths"].empty());
        for (const auto* rec : {&v, &back})
            for (const auto& path : (*rec)["paths"]) {
                EXPECT_EQ(path["passages"][0].get<std::string>(), (*rec)["src"].get<std::string>());
                EXPECT_EQ(path["passages"][path["passages"].size() - 1].get<std::string>(),
                          (*rec)["dst"].get<std::string>());
            }
    }
    // A witness can be named by its passage key as well as its row.
    const std::string witness = token(j, "passage_id");
    ASSERT_EQ(witness.rfind("\"passage:", 0), 0u) << witness;
    auto byKey = ok(q, "LINK 0 TO 2 exclude=" + witness, false);
    EXPECT_TRUE(has(last(byKey).json, "\"decision_changed\":true")) << last(byKey).json;
    // LNK-03: without its only witness the pair has no score, and the
    // record says the decision changed against the baseline.
    r = ok(q, "LINK 0 TO 2 exclude=\"1\"", false);
    const std::string e = last(r).json;
    EXPECT_TRUE(has(e, "\"score\":0,")) << e;
    EXPECT_TRUE(has(e, "\"eligible\":false")) << e;
    EXPECT_TRUE(has(e, "\"baseline\":{\"score\":" + score + ",\"eligible\":true},\"decision_changed\":true")) << e;
    EXPECT_EQ(count(e, "\"d_internal\":"), 0u) << e;
    // Leaving out one relation of the path does the same.
    r = ok(q, "LINK 0 TO 2 exclude_edges=\"1-2\"", false);
    EXPECT_TRUE(has(last(r).json, "\"decision_changed\":true")) << last(r).json;
    EXPECT_EQ(count(last(r).json, "\"relations\":[[\"passage:"), 1u) << last(r).json;
    // An exclusion off every path changes nothing.
    r = ok(q, "LINK 0 TO 2 exclude=\"10\"", false);
    EXPECT_TRUE(has(last(r).json, "\"score\":" + score + ",")) << last(r).json;
    EXPECT_TRUE(has(last(r).json, "\"decision_changed\":false")) << last(r).json;
    // A threshold above the score keeps the explanation but not the pair.
    r = ok(q, "LINK 0 TO 2 threshold=1000", false);
    EXPECT_TRUE(has(last(r).json, "\"eligible\":false")) << last(r).json;
    // L3: 0 and 3 are joined by four three-step paths.
    r = ok(q, "LINK 0 TO 3 method=ch3_l3_v1", false);
    EXPECT_EQ(count(last(r).json, "\"contribution\":"), 4u) << last(r).json;
    // A linked pair is explained but is not a candidate.
    r = ok(q, "LINK 0 TO 1", false);
    EXPECT_TRUE(has(last(r).json, "\"adjacent\":true")) << last(r).json;
    EXPECT_TRUE(has(last(r).json, "\"eligible\":false")) << last(r).json;
    // Even with three-step paths (0-5-6-1): a linked pair scores nothing.
    r = ok(q, "LINK 0 TO 1 method=ch3_l3_v1", false);
    EXPECT_TRUE(has(last(r).json, "\"adjacent\":true,\"score\":0,")) << last(r).json;
    EXPECT_TRUE(has(last(r).json, "\"eligible\":false")) << last(r).json;
    expect_contract(jsons(r));
}

TEST_F(Cql2Ring, LinkRefusesEndpointsAndMalformedExclusions) {
    Session q(*s_, options());
    for (const auto* bad : {"LINK 0 TO 0", "LINK 0 TO 2 exclude=\"2\"", "LINK 0 TO 2 exclude=\"99\"",
                            "LINK 0 TO 2 exclude_edges=\"1\"", "LINK 0 TO 2 method=nope"}) {
        const auto r = q.run(bad, false);
        EXPECT_EQ(last(r).status, "ERROR") << bad << ": " << last(r).json;
    }
    EXPECT_TRUE(has(last(q.run("LINK 0 TO 2 exclude=\"2\"", false)).json, "cannot exclude an endpoint"));
    // A branch's own edits do not change the score; the record says so.
    const auto r = ok(q, "FORK f FROM base; USE f; EXCLUDE PASSAGE \"1\"; LINK 0 TO 2");
    EXPECT_TRUE(has(last(r).json, "SCORED_ON_BASELINE")) << last(r).json;
    EXPECT_TRUE(has(last(r).json, "\"eligible\":true")) << last(r).json;
}

TEST_F(Cql2Ring, AlternativesSayWhatEachRouteRestsOn) {
    Session q(*s_, options());
    const auto r = ok(q, "PATHFIND 0 TO 10 mode=alternatives alternatives=4");
    const auto& j = last(r).json;
    // Spec Part 11: the pool is labelled, each route carries its evidence,
    // and the roles name the shortest, the best independent route and the
    // best route without inferred steps.
    EXPECT_TRUE(has(j, "\"pool\":\"loopless routes in cost order (not diversity-filtered)\"")) << j;
    EXPECT_EQ(count(j, "\"edge_overlap\":"), 4u) << j;
    EXPECT_TRUE(has(j, "\"evidence\":[{\"inferred\":0,\"edge_overlap\":1,")) << j;
    EXPECT_TRUE(has(j, "\"roles\":{\"shortest\":0,\"independent\":")) << j;
    EXPECT_TRUE(has(j, "\"avoiding_inferred\":0}")) << j;
    EXPECT_NE(token(j, "independent"), "null") << j;
    EXPECT_NE(token(j, "independent"), "0") << j;
    // On the ring each passage is its own family: no family is on every
    // route, and nothing warns.
    EXPECT_TRUE(has(j, "\"shared_families\":[]")) << j;
    EXPECT_FALSE(has(j, "SHARED_FAMILY")) << j;
    expect_contract(jsons(r));
    // One route: no independent alternative.
    const auto one = ok(q, "PATHFIND 0 TO 10 mode=alternatives alternatives=1", false);
    EXPECT_TRUE(has(last(one).json, "\"roles\":{\"shortest\":0,\"independent\":null,\"avoiding_inferred\":0}"))
        << last(one).json;
    // No route: no roles.
    const auto none = ok(q, "PATHFIND 0 TO 0 mode=alternatives", false);
    (void)none;
}

TEST_F(Cql2Ring, StatsReportsThePart10MonitorsAndABranchComparesWithItsBase) {
    Session q(*s_, options());
    auto r = ok(q, "STATS; STATS scope=graph");
    EXPECT_TRUE(has(r.outcomes[0].json, "\"monitors\":null")) << r.outcomes[0].json;
    const auto& j = r.outcomes[1].json;
    // 20 rows, 40 relations (i–i+1 and i–i+5 around the ring): every row
    // has degree 4, so the degrees are equal, and each passage is its own
    // family, so every relation crosses families.
    EXPECT_TRUE(has(j, "\"monitors\":{\"current\":{\"nodes\":20,\"relations\":40,")) << j;
    EXPECT_TRUE(has(j, "\"isolates\":0,\"components\":1,\"degree_gini\":0,")) << j;
    EXPECT_TRUE(has(j, "\"cross_family_share\":1,\"nonfinite\":0},\"base\":null,\"signals\":[]}")) << j;
    expect_contract(jsons(r));
    // On a branch the base is reported beside it; a masked row leaves the
    // current graph only.
    r = ok(q, "FORK f FROM base; USE f; EXCLUDE PASSAGE \"3\"; STATS scope=graph");
    const auto& b = last(r).json;
    EXPECT_TRUE(has(b, "\"current\":{\"nodes\":19,\"relations\":36,")) << b;
    EXPECT_TRUE(has(b, "\"base\":{\"nodes\":20,\"relations\":40,")) << b;
    EXPECT_FALSE(has(b, "MONITOR ")) << b;
    expect_contract(jsons(r));
}

TEST_F(Cql2Ring, HomologyNamesItsSpaceFrameAndLimitsAndReadsUnitVectors) {
    Session q(*s_, options());
    auto r = ok(q, "HOMOLOGY threshold=1.5");
    const auto& v = last(r).json;
    // TDA-01: the report names distance, units, normalization, frame, field,
    // requested radius, simplex counts and caps.
    EXPECT_TRUE(has(v, "\"report\":{\"distance\":\"euclidean\",\"units\":\"vector units\",\"normalization\":"
                       "\"none (raw vectors)\",\"frame\":\"seeded\",\"eligible\":20,\"sampled\":20,"
                       "\"excluded_zero_vectors\":0,\"field\":\"F2\",\"requested_radius\":1.5,"))
        << v;
    EXPECT_TRUE(has(v, "\"landmark_coverage\":null}")) << v;
    expect_contract(jsons(r));
    // Unit vectors: chord and angle order every pair alike (chord =
    // 2 sin(angle/2)), so the first H0 death of one maps to the other's.
    r = ok(q, "HOMOLOGY space=unit_vectors max_dim=0; HOMOLOGY space=unit_vectors distance=angle max_dim=0");
    const auto& c = r.outcomes[0].json;
    const auto& a = r.outcomes[1].json;
    EXPECT_TRUE(has(c, "\"distance\":\"chord\",\"units\":\"vector units\",\"normalization\":\"unit length\"")) << c;
    EXPECT_TRUE(has(a, "\"distance\":\"angle\",\"units\":\"radians\"")) << a;
    const double chord = std::stod(token(c.substr(c.find("\"end_kind\":\"finite\"") - 40), "death"));
    const double theta = std::stod(token(a.substr(a.find("\"end_kind\":\"finite\"") - 40), "death"));
    EXPECT_NEAR(chord, 2.0 * std::sin(theta / 2.0), 1e-5) << c << "\n" << a;
    expect_contract(jsons(r));
    // Frames: a prefix is the first rows and says it is biased; stratified
    // draws in proportion to the source families (one per row here).
    r = ok(q, "HOMOLOGY sample=5 frame=prefix max_dim=0", false);
    EXPECT_TRUE(has(last(r).json, "BIASED_SAMPLE")) << last(r).json;
    EXPECT_TRUE(has(last(r).json, "\"frame\":\"prefix\",\"eligible\":20,\"sampled\":5,")) << last(r).json;
    const auto prefix_sample = token(last(r).json, "sample");
    r = ok(q, "HOMOLOGY sample=5 max_dim=0", false);
    EXPECT_NE(token(last(r).json, "sample"), prefix_sample) << "a seeded draw is not the first five rows";
    r = ok(q, "HOMOLOGY sample=10 frame=stratified max_dim=0", false);
    EXPECT_TRUE(has(last(r).json, "\"frame\":\"stratified\",\"eligible\":20,\"sampled\":10,")) << last(r).json;
    // Landmarks report their coverage.
    r = ok(q, "HOMOLOGY mode=landmarks sample=4 max_dim=0", false);
    EXPECT_TRUE(has(last(r).json, "\"frame\":\"landmarks\"")) << last(r).json;
    EXPECT_NE(token(last(r).json, "landmark_coverage"), "null") << last(r).json;
    for (const auto* bad : {"HOMOLOGY frame=nope", "HOMOLOGY mode=landmarks sample=4 frame=prefix",
                            "HOMOLOGY distance=angle"}) {
        const auto e = q.run(bad, false);
        EXPECT_EQ(last(e).status, "ERROR") << bad << ": " << last(e).json;
    }
}

// Four rows with chosen vectors: A=(1,0) and B=(3,0) share a direction,
// C=(0,5) is perpendicular and D is the zero vector, which has none.
TEST(Cql2Homology, UnitVectorsNormalizeExcludeTheZeroVectorAndAPrefixFrameIsTheFirstRows) {
    TempFile file;
    {
        core::ArenaOptions opts;
        opts.path = file.path();
        opts.size_mb = 8;
        opts.entity_capacity = 64;
        core::HyperArena arena(opts);
        systems::IngestConfig cfg;
        cfg.chunk.chunk_size = 256;
        cfg.chunk.chunk_overlap = 0;
        cfg.chunk.min_chunk_len = 4;
        cfg.build_graph = false;
        cfg.hnsw.dim = 4;
        cfg.hnsw.metric = core::simd::Metric::L2;
        const std::vector<std::vector<float>> vs{{1, 0, 0, 0}, {3, 0, 0, 0}, {0, 5, 0, 0}, {0, 0, 0, 0}};
        std::vector<systems::StructuredDocument> batch;
        for (std::size_t i = 0; i < vs.size(); ++i) batch.push_back({"Chosen row " + std::to_string(i) + ".", vs[i], ""});
        systems::IngestPipeline pipeline(arena, std::make_unique<systems::StubEmbeddingProvider>(4), cfg);
        ASSERT_TRUE(pipeline.ingest_structured(batch).has_value());
        arena.flush();
    }
    ArenaSession::Options o;
    o.read_only = true;
    o.graph_k = 1;
    auto s = ArenaSession::open(file.string(), o);
    ASSERT_TRUE(s.has_value());
    SessionOptions so;
    so.clock = [] { return std::string("2026-12-16T00:00:00Z"); };
    Session q(*s, so);
    const auto bars = [](const std::string& j) {
        std::vector<std::string> out;
        for (std::size_t at = j.find("\"death\":"); at != std::string::npos; at = j.find("\"death\":", at + 1))
            out.push_back(j.substr(at + 8, j.find_first_of(",}", at) - at - 8));
        return out;
    };
    // Unit vectors: A and B coincide (dies at 0), C is a chord of sqrt 2 or
    // an angle of pi/2 away; D is excluded and counted.
    auto r = q.run("HOMOLOGY space=unit_vectors max_dim=0", false);
    ASSERT_TRUE(r.complete) << r.outcomes.back().json;
    auto j = r.outcomes.back().json;
    EXPECT_TRUE(j.find("\"eligible\":3,\"sampled\":3,\"excluded_zero_vectors\":1,") != std::string::npos) << j;
    EXPECT_TRUE(j.find("ZERO_VECTOR: 1 row") != std::string::npos) << j;
    auto b = bars(j);
    ASSERT_EQ(b.size(), 3u) << j;
    EXPECT_EQ(b[0], "0") << j;
    EXPECT_NEAR(std::stod(b[1]), std::sqrt(2.0), 1e-6) << j;
    EXPECT_EQ(b[2], "null") << j;
    r = q.run("HOMOLOGY space=unit_vectors distance=angle max_dim=0", false);
    b = bars(r.outcomes.back().json);
    ASSERT_EQ(b.size(), 3u) << r.outcomes.back().json;
    EXPECT_NEAR(std::stod(b[1]), M_PI / 2, 1e-6) << r.outcomes.back().json;
    // Raw vectors keep D and the scale: A-B is 2 apart.
    r = q.run("HOMOLOGY max_dim=0", false);
    j = r.outcomes.back().json;
    EXPECT_TRUE(j.find("\"eligible\":4,\"sampled\":4,\"excluded_zero_vectors\":0,") != std::string::npos) << j;
    // frame=prefix takes the first two rows, A and B (2 apart), not C and D (5).
    r = q.run("HOMOLOGY sample=2 frame=prefix max_dim=0", false);
    b = bars(r.outcomes.back().json);
    ASSERT_EQ(b.size(), 2u) << r.outcomes.back().json;
    EXPECT_EQ(b[0], "2") << r.outcomes.back().json;
}

TEST_F(Cql2Ring, FragilityRemovesEachWitnessFamilyAndFindsTheSmallestSufficientSet) {
    Session q(*s_, options());
    // 0 to 7 within 3 hops: 0-5-6-7, 0-1-6-7 and 0-1-2-7 (each passage its
    // own family). No single removal destroys all three; a pair does, and
    // longer routes remain, so the failure is the ceiling.
    auto r = ok(q, "PATHFIND 0 TO 7 mode=fragility ceiling=3", false);
    const auto& j = last(r).json;
    EXPECT_TRUE(has(j, "\"kind\":\"fragility\",\"objective\":\"shortest\",\"direction\":\"out\",\"status\":\"computed\","
                       "\"ceiling\":3,"))
        << j;
    EXPECT_TRUE(has(j, "\"tested\":2,\"destroyed\":0,\"fragility\":0,\"capped\":false,")) << j;
    EXPECT_TRUE(has(j, "\"exact\":true,\"failure\":\"above_ceiling\"},\"refuted_below\":2,\"max_set\":2,")) << j;
    expect_contract(jsons(r));
    // Without a ceiling the ring has detours around any pair.
    r = ok(q, "PATHFIND 0 TO 7 mode=fragility", false);
    EXPECT_TRUE(has(last(r).json, "\"minimum\":null")) << last(r).json;
    EXPECT_TRUE(has(last(r).json, "ROBUST_TO: no set of up to 2 families")) << last(r).json;
    // A ceiling under the baseline: nothing to remove.
    r = ok(q, "PATHFIND 0 TO 7 mode=fragility ceiling=2", false);
    EXPECT_TRUE(has(last(r).json, "\"status\":\"above_ceiling\"")) << last(r).json;
    EXPECT_TRUE(has(last(r).json, "ABOVE_CEILING")) << last(r).json;
    // A budget too small for every witness is PARTIAL and says so.
    r = q.run("PATHFIND 0 TO 7 mode=fragility max_searches=2", false);
    EXPECT_EQ(last(r).status, "PARTIAL") << last(r).json;
    EXPECT_TRUE(has(last(r).json, "\"capped\":true")) << last(r).json;
    expect_contract(jsons(r));
    // Options belong to the mode.
    EXPECT_EQ(last(q.run("PATHFIND 0 TO 7 ceiling=3", false)).status, "ERROR");
}

TEST_F(Cql2Ring, AThreeWayCompareReportsBothSidesAgainstOneReferenceAndTheMissingRoots) {
    Session q(*s_, options());
    // b applies the top bridge; find a route that rests on it.
    auto r = ok(q, "PREDICT max=10 AS p; FORK b FROM base; USE b; APPLY p max=1");
    std::string root, from, to;
    for (uint32_t a = 0; a < 20 && root.empty(); ++a)
        for (uint32_t z = a + 1; z < 20 && root.empty(); ++z) {
            const std::string nm = "r" + std::to_string(a) + "_" + std::to_string(z);
            const auto c = ok(q, "PATHFIND " + std::to_string(a) + " TO " + std::to_string(z) + " AS " + nm +
                                 "; COMPARE b WITH base measures=\"paths,source_coverage\" reference=" + nm);
            const auto v = confy::Value::parse(last(c).json)["result"]["source_coverage"]["left"]["inferred_roots"];
            if (!v.empty()) {
                root = v[0].get<std::string>();
                from = std::to_string(a);
                to = std::to_string(z);
            }
        }
    ASSERT_FALSE(root.empty()) << "no route rests on the applied bridge";
    // c excludes the bridge's root family; both are compared with base.
    r = ok(q, "PATHFIND " + from + " TO " + to + " AS ref; FORK c FROM base; USE c; EXCLUDE FAMILY \"" + root +
                  "\"; EXCLUDE EDGE \"2-3\"; FORK d FROM base; USE d; EXCLUDE EDGE \"2-3\"; "
                  "COMPARE b WITH c measures=\"paths,source_coverage\" reference=ref against=base; "
                  "COMPARE c WITH d against=base; COMPARE b WITH c");
    const auto three = confy::Value::parse(r.outcomes[8].json)["result"]["three_way"];
    EXPECT_EQ(three["reference"].get<std::string>(), "base");
    EXPECT_EQ(three["left"]["branch"].get<std::string>(), "b");
    EXPECT_EQ(three["right"]["branch"].get<std::string>(), "c");
    ASSERT_EQ(three["left"]["changes"].size(), 1u) << r.outcomes[8].json;
    EXPECT_EQ(three["left"]["changes"][0]["op"].get<std::string>(), "apply");
    EXPECT_EQ(three["left"]["changes"][0]["in"].get<std::string>(), "branch");
    EXPECT_EQ(three["right"]["changes"].size(), 2u);
    EXPECT_TRUE(three["left"]["path"]["changed"].get<bool>()) << "b's route rests on the bridge";
    ASSERT_EQ(three["missing_roots"].size(), 1u) << r.outcomes[8].json;
    EXPECT_EQ(three["missing_roots"][0]["route_on"].get<std::string>(), "b");
    EXPECT_EQ(three["missing_roots"][0]["root"].get<std::string>(), root);
    EXPECT_EQ(three["missing_roots"][0]["excluded_on"].get<std::string>(), "c");
    EXPECT_TRUE(has(r.outcomes[8].json, "MISSING_ROOT: 1 bridge")) << r.outcomes[8].json;
    // c and d made the same edge exclusion separately: shared, matched by
    // content; c's family exclusion is its own. No route: no missing roots.
    const auto cd = confy::Value::parse(r.outcomes[9].json)["result"]["three_way"];
    std::size_t shared = 0;
    for (std::size_t i = 0; i < cd["left"]["changes"].size(); ++i)
        shared += cd["left"]["changes"][i]["shared"].get<bool>();
    EXPECT_EQ(shared, 1u) << r.outcomes[9].json;
    ASSERT_EQ(cd["right"]["changes"].size(), 1u);
    EXPECT_TRUE(cd["right"]["changes"][0]["shared"].get<bool>());
    EXPECT_TRUE(cd["missing_roots"].is_null());
    EXPECT_TRUE(cd["right"]["path"].is_null());
    EXPECT_TRUE(has(r.outcomes[10].json, "\"three_way\":null")) << r.outcomes[10].json;
    expect_contract(jsons(r));
    // Against b, whose bridge neither c nor d has: each side lists it as
    // missing from the branch (in the reference), never shared.
    r = ok(q, "COMPARE c WITH d against=b", false);
    const auto vb = confy::Value::parse(last(r).json)["result"]["three_way"];
    for (const auto* sd : {"left", "right"}) {
        std::size_t in_reference = 0;
        for (std::size_t i = 0; i < vb[sd]["changes"].size(); ++i)
            if (vb[sd]["changes"][i]["in"].get<std::string>() == "reference") {
                ++in_reference;
                EXPECT_EQ(vb[sd]["changes"][i]["op"].get<std::string>(), "apply");
                EXPECT_FALSE(vb[sd]["changes"][i]["shared"].get<bool>());
            }
        EXPECT_EQ(in_reference, 1u) << sd << ": " << last(r).json;
    }
    EXPECT_EQ(last(q.run("COMPARE b WITH c against=b", false)).status, "ERROR");
    EXPECT_EQ(last(q.run("COMPARE b WITH c against=nope", false)).status, "ERROR");
}

TEST_F(Cql2Ring, SubstituteRerunsANamedQuestionWithOneParameterReplaced) {
    // Spec Part 14, "Substitute": one declared parameter replaced, the
    // cohort matched (same question, branch and head), the changed
    // dependencies reported.
    Session q(*s_, options());
    auto r = ok(q, "NEAREST 0 k=6 AS n; SUBSTITUTE n k=3");
    expect_contract(jsons(r));
    auto v = confy::Value::parse(last(r).json);
    auto res = v["result"];
    EXPECT_EQ(res["kind"].get<std::string>(), "substitution");
    EXPECT_EQ(res["reference"].get<std::string>(), "n");
    EXPECT_EQ(res["parameter"]["name"].get<std::string>(), "k");
    EXPECT_EQ(res["parameter"]["from"].get<std::string>(), "6");
    EXPECT_EQ(res["parameter"]["to"].get<std::string>(), "3");
    EXPECT_EQ(res["original"].get<std::string>(), "NEAREST 0 k=6");
    EXPECT_EQ(res["substituted"].get<std::string>(), "NEAREST 0 k=3");
    EXPECT_TRUE(res["same_head"].get<bool>());
    ASSERT_EQ(res["left"]["rows"].size(), 6u);
    ASSERT_EQ(res["right"]["rows"].size(), 3u);
    // A tighter cutoff keeps the head of the same ranking: nothing enters
    // or moves, the tail drops, and no dependency changes.
    for (std::size_t i = 0; i < 3; ++i)
        EXPECT_EQ(res["right"]["rows"][i]["passage_id"], res["left"]["rows"][i]["passage_id"]);
    EXPECT_EQ(res["kept"].get<uint64_t>(), 3u);
    EXPECT_TRUE(res["entered"].empty());
    EXPECT_TRUE(res["moved"].empty());
    ASSERT_EQ(res["dropped"].size(), 3u);
    for (std::size_t i = 0; i < 3; ++i) EXPECT_EQ(res["dropped"][i], res["left"]["rows"][i + 3]["passage_id"]);
    EXPECT_TRUE(res["dependencies"]["removed"].empty());
    EXPECT_TRUE(res["dependencies"]["added"].empty());
    // A warning both sides raise is said once, unprefixed.
    for (const auto& wv : v["warnings"]) EXPECT_FALSE(has(wv.get<std::string>(), "original: ")) << wv;
    // The original result is unchanged: SUBSTITUTE reads.
    EXPECT_TRUE(has(last(ok(q, "SUBSTITUTE n k=6")).json, "SAME_VALUE"));

    // Another channel: the dependencies name what the runs used.
    r = ok(q, "SEARCH \"reading 20\" k=5 mode=lexical AS s; SUBSTITUTE s mode=hybrid");
    expect_contract(jsons(r));
    res = confy::Value::parse(last(r).json)["result"];
    EXPECT_EQ(res["parameter"]["from"].get<std::string>(), "lexical");
    EXPECT_EQ(res["parameter"]["to"].get<std::string>(), "hybrid");
    ASSERT_FALSE(res["dependencies"]["added"].empty()) << last(r).json;
    bool dense = false;
    for (const auto& t : res["dependencies"]["added"]) dense = dense || has(t.get<std::string>(), "dense");
    EXPECT_TRUE(dense) << last(r).json;
    // Per-row explanations are not dependencies; the rows are compared apart.
    for (const auto* k : {"added", "removed"})
        for (const auto& t : res["dependencies"][k]) EXPECT_FALSE(has(t.get<std::string>(), "row ")) << t;
    // The other way, the dense channel is what the substitution removed.
    r = ok(q, "SEARCH \"reading 20\" k=5 mode=hybrid AS h; SUBSTITUTE h mode=lexical");
    expect_contract(jsons(r));
    res = confy::Value::parse(last(r).json)["result"];
    bool dense_removed = false;
    for (const auto& t : res["dependencies"]["removed"]) dense_removed = dense_removed || has(t.get<std::string>(), "dense");
    EXPECT_TRUE(dense_removed) << last(r).json;
    for (const auto& t : res["dependencies"]["added"]) EXPECT_FALSE(has(t.get<std::string>(), "dense channel")) << t;
    EXPECT_EQ(res["kept"].get<uint64_t>() + res["entered"].size(), res["right"]["rows"].size());
    EXPECT_EQ(res["kept"].get<uint64_t>() + res["dropped"].size(), res["left"]["rows"].size());

    // A branch that moved since the result was named: both sides run at its
    // current head, which the result says differs.
    r = ok(q, "FORK b FROM base; USE b; NEAREST 0 k=6 AS nb");
    const auto top = confy::Value::parse(last(r).json)["result"]["rows"][0]["passage_id"].get<std::string>();
    r = ok(q, "EXCLUDE PASSAGE \"" + top + "\"; SUBSTITUTE nb k=5");
    expect_contract(jsons(r));
    res = confy::Value::parse(last(r).json)["result"];
    EXPECT_FALSE(res["same_head"].get<bool>());
    EXPECT_EQ(res["branch"].get<std::string>(), "b");
    for (const auto* sd : {"left", "right"})
        for (const auto& row : res[sd]["rows"]) EXPECT_NE(row["passage_id"].get<std::string>(), top) << sd;
    // Its branch gone, the result has no cohort to run on.
    r = q.run("USE base; DISCARD b; SUBSTITUTE nb k=3", true);
    EXPECT_EQ(last(r).code, "UNDEFINED_NAME") << last(r).json;

    // Refusals.
    const std::vector<std::pair<std::string, std::string>> bad = {
        {"SUBSTITUTE nope k=3", "UNDEFINED_NAME"},
        {"SUBSTITUTE n bogus=1", "UNKNOWN_OPTION"},
        {"SUBSTITUTE n k=0", "RANGE"},
        {"SUBSTITUTE n", "SYNTAX"},
        {"SUBSTITUTE n k=3 ef=10", "SYNTAX"},
    };
    for (const auto& [stmt, code] : bad) {
        const auto e = q.run(stmt, false);
        EXPECT_EQ(last(e).code, code) << stmt << ": " << last(e).json;
    }
    r = q.run("PATHFIND 0 TO 5 AS p; SUBSTITUTE p objective=shortest", true);
    EXPECT_EQ(last(r).code, "TYPE") << last(r).json;
}

TEST_F(Cql2Ring, SeedsReportEachSeedsBarcodeDistanceAndCoverage) {
    // Spec Part 12: "Report maximum nearest-landmark distance and
    // sensitivity to seed." Each further seed's entry is the barcode that
    // seed gives, at its bottleneck distance from this one.
    Session q(*s_, options());
    const auto bars = [](const confy::Value& res, std::size_t dim) {
        std::vector<apeiron::systems::Bar> out;
        for (const auto& iv : res["intervals"])
            if (iv["dimension"].get<uint64_t>() == dim)
                out.push_back({iv["birth"].get<double>(),
                               iv["death"].is_null() ? std::nullopt : std::optional<double>(iv["death"].get<double>())});
        return out;
    };
    bool moved = false;
    for (const std::string req : {"HOMOLOGY mode=landmarks sample=6 max_dim=0 seed=7",
                                  "HOMOLOGY sample=8 max_dim=1 seed=3"}) {
        auto r = ok(q, req + " seeds=4", false);
        expect_contract(jsons(r));
        const auto v = confy::Value::parse(last(r).json)["result"];
        const auto plain = confy::Value::parse(last(ok(q, req, false)).json)["result"];
        EXPECT_TRUE(plain["seed_sensitivity"].is_null());
        // The primary barcode is the one the request gives alone.
        EXPECT_EQ(v["sample"], plain["sample"]) << req;
        EXPECT_EQ(v["intervals"].dump(), plain["intervals"].dump()) << req;
        const auto& sens = v["seed_sensitivity"];
        ASSERT_EQ(sens["seeds"].size(), 3u) << req;
        const std::size_t dims = has(req, "max_dim=0") ? 1 : 2;
        std::vector<double> worst(dims, 0.0);
        const uint64_t base = has(req, "seed=7") ? 7 : 3;
        for (std::size_t k = 0; k < 3; ++k) {
            const auto& e = sens["seeds"][k];
            const uint64_t seed = base + k + 1;
            EXPECT_EQ(e["seed"].get<uint64_t>(), seed);
            const std::string direct_req = req.substr(0, req.rfind("seed=")) + "seed=" + std::to_string(seed);
            const auto direct = confy::Value::parse(last(ok(q, direct_req, false)).json)["result"];
            EXPECT_EQ(e["sample"], direct["sample"]) << direct_req;
            EXPECT_EQ(e["landmark_coverage"].dump(), direct["report"]["landmark_coverage"].dump()) << direct_req;
            ASSERT_EQ(e["bottleneck"].size(), dims);
            for (std::size_t d = 0; d < dims; ++d) {
                EXPECT_EQ(e["bars"][d].get<uint64_t>(), bars(direct, d).size());
                const auto dd = apeiron::systems::bottleneck_distance(bars(plain, d), bars(direct, d));
                ASSERT_TRUE(dd.bottleneck.has_value());
                EXPECT_DOUBLE_EQ(e["bottleneck"][d].get<double>(), *dd.bottleneck) << direct_req << " H" << d;
                worst[d] = std::max(worst[d], *dd.bottleneck);
                moved = moved || *dd.bottleneck > 0.0;
            }
        }
        for (std::size_t d = 0; d < dims; ++d)
            EXPECT_DOUBLE_EQ(sens["max_bottleneck"][d].get<double>(), worst[d]) << req;
    }
    EXPECT_TRUE(moved) << "some seed gives another barcode";
    // The seed chooses nothing: every eligible row, or a prefix frame.
    EXPECT_EQ(last(q.run("HOMOLOGY max_dim=0 seeds=3", false)).code, "WRONG_MODE");
    EXPECT_EQ(last(q.run("HOMOLOGY sample=5 frame=prefix max_dim=0 seeds=3", false)).code, "WRONG_MODE");
    // Landmarks that take every eligible row take them whatever the seed.
    EXPECT_EQ(last(q.run("HOMOLOGY mode=landmarks sample=20 max_dim=0 seeds=3", false)).code, "WRONG_MODE");
    EXPECT_EQ(last(q.run("HOMOLOGY sample=5 max_dim=0 seeds=33", false)).code, "RANGE");
}

TEST_F(Cql2Ring, ExecutionUnderSeededOptionValuesGivesTypedRecords) {
    // Hardening (spec CQL-02, API-02): every statement kind run with option
    // values drawn from their edges (zero, one, the population, above it,
    // the type's extremes, fractions) gives a typed record: OK, PARTIAL or
    // DEGRADED with a result, or ERROR with a documented code. An exception
    // inside the engine becomes "internal failure" in the session; none may
    // occur.
    const std::vector<std::string> templates = {
        "NEAREST {n} k={k}",
        "NEAREST {n} k={k} ef={k}",
        "SEARCH \"reading {n}\" k={k} mode={retrieval}",
        "EXPLORE \"marker {n}\" k={k} hops={h} additions={k} mode={retrieval}",
        "PATHFIND {n} TO {m} mode={path}",
        "PATHFIND {n} TO {m} mode=alternatives max_paths={h}",
        "PATHFIND {n} TO {m} mode=fragility ceiling={h}",
        "LINK {n} TO {m}",
        "LINK {n} TO {m} exclude=\"{k}\"",
        "PREDICT max={k}",
        "HOMOLOGY sample={k} max_dim={d} seed={n}",
        "HOMOLOGY mode=landmarks sample={k} max_dim={d} seeds={h}",
        "HOMOLOGY mode=prefix threshold={x}",
        "COMMUNITY resolution={x} seed={n}",
        "MAPPER intervals={h} overlaps=\"{f}\"",
        "CONSISTENCY",
        "STATS",
        "SELECT id, degree WHERE degree > {n} ORDER BY degree DESC LIMIT {k}",
        "PACKET \"reading {n}\" budget={k} reserve={h} depth={h} tokenizers=\"estimate,bytes\"",
        "RERANK \"reading {n}\" candidates=\"{keys}\" mode=lexical",
        "SEARCH \"reading {n}\" k={k} AS s{r}; SUBSTITUTE s{r} k={h}",
        "FORK b{r} FROM base; USE b{r}; EXCLUDE PASSAGE \"{n}\"; PATHFIND {n} TO {m}; USE base; DISCARD b{r}",
        "EXPLAIN budget={h} PATHFIND {n} TO {m}",
    };
    const std::vector<std::string> numbers = {"0", "1", "2", "3", "7", "19", "20", "21", "100", "10000",
                                              "4294967295", "18446744073709551615"};
    const std::vector<std::string> fractions = {"0", "0.5", "1", "1e-9", "4", "1e9", "0.999999"};
    const std::vector<std::string> retrieval = {"dense", "lexical", "hybrid", "exact"};
    const std::vector<std::string> paths = {"shortest", "widest", "flow", "alternatives"};
    std::mt19937_64 rng(1219);
    const auto any = [&](const std::vector<std::string>& v) { return v[rng() % v.size()]; };
    Session q(*s_, options());
    // Two real passage keys and an unknown one, for RERANK.
    const auto top = confy::Value::parse(last(ok(q, "NEAREST 0 k=2", false)).json)["result"]["rows"];
    const std::string keys = top[0]["passage_id"].get<std::string>() + "," + top[1]["passage_id"].get<std::string>();
    const std::set<std::string> statuses = {"OK", "PARTIAL", "DEGRADED", "ERROR"};
    std::vector<std::string> records;
    std::map<std::string, int> codes;
    for (int round = 0; round < 700; ++round) {
        std::string t = templates[rng() % templates.size()];
        const auto fill = [&](const std::string& slot, const std::string& v) {
            for (std::size_t at; (at = t.find(slot)) != std::string::npos;) t.replace(at, slot.size(), v);
        };
        fill("{r}", std::to_string(round));
        fill("{n}", rng() % 4 ? std::to_string(rng() % 20) : any(numbers));
        fill("{m}", rng() % 4 ? std::to_string(rng() % 20) : any(numbers));
        fill("{k}", any(numbers));
        fill("{h}", rng() % 2 ? std::to_string(rng() % 6) : any(numbers));
        fill("{d}", std::to_string(rng() % 3));
        fill("{x}", any(fractions));
        fill("{f}", any(fractions) + "|" + any(fractions));
        fill("{retrieval}", any(retrieval));
        fill("{path}", any(paths));
        fill("{keys}", rng() % 3 ? keys : keys + ",passage:" + std::string(64, '0'));
        RunReport r;
        try {
            r = q.run(t, true);
        } catch (const std::exception& e) {
            FAIL() << "run threw " << e.what() << " on " << t;
        }
        ASSERT_FALSE(r.outcomes.empty()) << t;
        for (const auto& o : r.outcomes) {
            ASSERT_TRUE(statuses.count(o.status)) << o.status << " on " << t;
            EXPECT_FALSE(has(o.json, "internal failure")) << t << "\n" << o.json.substr(0, 600);
            const auto v = confy::Value::parse(o.json);
            EXPECT_EQ(v["schema"].get<std::string>(), "aprn.result/2.0") << t;
            if (o.status == "ERROR") {
                EXPECT_FALSE(o.code.empty()) << t;
                ++codes[o.code];
            }
            records.push_back(o.json);
        }
    }
    // Every record against the result schema and its semantic checks.
    std::string why;
    const auto verdict = contract_check(records, &why);
    if (verdict) {
        EXPECT_TRUE(*verdict) << why.substr(0, 3000);
    }
    // Both outcomes occur: the edges are refused and the interior runs.
    EXPECT_GT(records.size() - static_cast<std::size_t>(std::accumulate(
                                    codes.begin(), codes.end(), 0, [](int a, const auto& kv) { return a + kv.second; })),
              200u);
    EXPECT_GE(codes.size(), 3u);
}

TEST_F(Cql2Ring, ADamagedSavedRecordRestoresOrIsRefusedWithATypedError) {
    // Hardening (spec EXP-02, BRN-03): RESTORE reads a file a person may have
    // edited or a disk may have damaged. Seeded byte flips, truncations and
    // JSON edits of a saved record give a typed outcome: the branch is
    // restored (the record still describes a valid experiment) or the
    // statement fails with a documented code, never an internal failure.
    ScratchDir dir;
    {
        Session q(*s_, options(dir.path()));
        ok(q, "FORK b FROM base; USE b; EXCLUDE PASSAGE \"3\"; EXCLUDE EDGE \"5-6\"; SAVE b AS \"b.json\"");
    }
    const std::string record = [&] {
        std::ifstream in(dir.path() / "b.json", std::ios::binary);
        std::ostringstream body;
        body << in.rdbuf();
        return body.str();
    }();
    ASSERT_FALSE(record.empty());
    // Restore checks each rebuilt operation against its recorded digest and
    // the rebuilt head against the record's: a damaged record that restores
    // rebuilt the same experiment (its damage was outside what replays).
    const std::string head = "snapshot:" + confy::Value::parse(record)["head"].get<std::string>();
    std::mt19937_64 rng(1220);
    const std::vector<std::string> values = {"null", "0", "-1", "1e400", "\"\"", "[]", "{}", "true",
                                             "\"sha256:00\"", "18446744073709551616", "\"base\""};
    std::map<std::string, int> outcomes;
    Session q(*s_, options(dir.path()));
    for (int round = 0; round < 60; ++round) {
        std::string body = record;
        switch (round % 4) {
            case 0:  // flip a byte
                body[rng() % body.size()] ^= static_cast<char>(1 + rng() % 255);
                break;
            case 1:  // truncate
                body.resize(rng() % body.size());
                break;
            case 2: {  // replace a JSON value after a key
                std::size_t at = body.find("\":", rng() % body.size());
                if (at == std::string::npos) at = body.find("\":");
                const std::size_t from = at + 2;
                std::size_t to = from;
                int depth = 0;
                bool str = false;
                for (; to < body.size(); ++to) {
                    const char c = body[to];
                    if (str) {
                        if (c == '\\') ++to;
                        else if (c == '"') str = false;
                        continue;
                    }
                    if (c == '"') str = true;
                    else if (c == '{' || c == '[') ++depth;
                    else if (c == '}' || c == ']') {
                        if (depth == 0) break;
                        --depth;
                    } else if (c == ',' && depth == 0) break;
                }
                body.replace(from, to - from, values[rng() % values.size()]);
                break;
            }
            default: {  // duplicate a slice
                const auto a = rng() % body.size();
                body.insert(rng() % body.size(), body.substr(a, 1 + rng() % 40));
                break;
            }
        }
        const std::string file = "d" + std::to_string(round) + ".json";
        {
            std::ofstream out(dir.path() / file, std::ios::binary);
            out << body;
        }
        RunReport r;
        try {
            r = q.run("RESTORE r" + std::to_string(round) + " FROM \"" + file + "\"", true);
        } catch (const std::exception& e) {
            FAIL() << "run threw " << e.what() << " on round " << round;
        }
        ASSERT_EQ(r.outcomes.size(), 1u);
        const auto& o = r.outcomes[0];
        EXPECT_FALSE(has(o.json, "internal failure")) << "round " << round << ": " << o.json.substr(0, 400);
        if (o.status == "ERROR") {
            EXPECT_FALSE(o.code.empty());
            EXPECT_NE(o.code, "INTERNAL") << o.json.substr(0, 400);
            ++outcomes[o.code];
        } else {
            ++outcomes[o.status];
            expect_contract({o.json});
            EXPECT_EQ(field(o.json, "head"), head) << "round " << round;
            // A restored branch is usable.
            const auto use = q.run("USE r" + std::to_string(round) + "; STATS; USE base", true);
            EXPECT_EQ(last(use).status, "OK") << last(use).json.substr(0, 400);
        }
    }
    std::string mix;
    for (const auto& [k, v] : outcomes) mix += k + "=" + std::to_string(v) + " ";
    EXPECT_GT(outcomes.size(), 2u) << mix;  // restored, and refused in more than one way

    // Each digest that replay checks, edited alone, is named.
    const auto edited = [&](const std::string& key, const std::string& name) {
        std::string body = record;
        const auto at = body.find("\"" + key + "\":\"");
        EXPECT_NE(at, std::string::npos) << key;
        const auto v = at + key.size() + 4;
        body[v] = body[v] == '0' ? '1' : '0';
        {
            std::ofstream out(dir.path() / (name + ".json"), std::ios::binary);
            out << body;
        }
        return q.run("RESTORE " + name + " FROM \"" + name + ".json\"", true);
    };
    auto r = edited("head", "edited_head");
    EXPECT_EQ(last(r).code, "RECORD_MISMATCH") << last(r).json.substr(0, 400);
    EXPECT_TRUE(has(last(r).json, "the rebuilt head is")) << last(r).json.substr(0, 400);
    r = edited("digest", "edited_op");
    EXPECT_EQ(last(r).code, "RECORD_MISMATCH") << last(r).json.substr(0, 400);
    EXPECT_TRUE(has(last(r).json, "operation 0 rebuilds to digest")) << last(r).json.substr(0, 400);
}
