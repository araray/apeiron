// tests/test_rerank.cpp — RERANK, the INT-01 reranker seam with its receipt
#include "apeiron/Apeiron.hpp"
#include "apeiron/query/Cql2Session.hpp"
#include "apeiron/systems/Lineage.hpp"
#include "apeiron/systems/Proposals.hpp"
#include "apeiron/util/Json.hpp"

#include "test_helpers.hpp"

#include <gtest/gtest.h>

#include <confy/Value.hpp>

#include <algorithm>
#include <deque>
#include <map>
#include <set>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

using namespace apeiron;
using apeiron::test::TempFile;
using Json = confy::Value;

namespace {

constexpr uint32_t kDim = 8;

class RerankArena : public ::testing::Test {
protected:
    TempFile arena_file_;
    std::deque<TempFile> docs_;
    std::optional<ArenaSession> s_;

    static constexpr const char* kTexts[] = {
        "Salt water freezes at a lower temperature than fresh water does.",
        "Sea ice rejects salt as it grows and leaves brine channels behind.",
        "Fresh water lakes freeze from the top down every winter.",
        "Volcanic vents add minerals and heat to the deep ocean floor.",
        "Rivers carry dissolved salt from rocks into the ocean basins.",
        "Glaciers grind rock into fine silt that rivers carry away.",
    };

    void SetUp() override {
        core::ArenaOptions opts;
        opts.path = arena_file_.path();
        opts.size_mb = 8;
        opts.entity_capacity = 256;
        {
            core::HyperArena arena(opts);
            systems::IngestConfig cfg;
            cfg.chunk.chunk_size = 256;
            cfg.chunk.chunk_overlap = 0;
            cfg.chunk.min_chunk_len = 8;
            cfg.build_graph = true;
            cfg.graph_k = 3;
            cfg.hnsw.dim = kDim;
            systems::IngestPipeline pipeline(arena, std::make_unique<systems::StubEmbeddingProvider>(kDim, 42), cfg);
            for (const char* t : kTexts) {
                docs_.emplace_back(".txt");
                std::ofstream(docs_.back().path()) << t;
                auto r = pipeline.ingest_file(docs_.back().path());
                ASSERT_TRUE(r.has_value()) << r.error();
            }
            auto saved = core::EdgeStore::save_graph(arena, pipeline.graph());
            ASSERT_TRUE(saved.ok) << saved.error;
            arena.flush();
        }
        open();
        for (std::size_t i = 0; i < std::size(kTexts); ++i) keys_.push_back(key_of(i));
    }

    void open() {
        s_.reset();
        ArenaSession::Options o;
        o.read_only = true;
        o.graph_k = 3;
        s_ = ArenaSession::open(arena_file_.string(), o);
        ASSERT_TRUE(s_.has_value());
    }

    void TearDown() override {
        s_.reset();
        std::error_code ec;
        for (const auto& p : {systems::lineage_path(arena_file_.path()), systems::provenance_log_path(arena_file_.path()),
                              systems::ProposalStore::path_for(arena_file_.path())})
            std::filesystem::remove(p, ec);
    }

    std::vector<std::string> keys_;

    std::string key_of(std::size_t doc) {
        query::cql2::Session q(*s_);
        const auto r = q.run("SEARCH " + util::json_quote(kTexts[doc]) + " mode=lexical k=1", false);
        return Json::parse(r.outcomes.back().json)["result"]["rows"][0]["passage_id"].get<std::string>();
    }

    static std::string list(const std::vector<std::string>& ks) {
        std::string out;
        for (const auto& k : ks) out += (out.empty() ? "" : ",") + k;
        return out;
    }

    /// The envelope of the last statement of `script`.
    Json run(query::cql2::Session& q, const std::string& script) {
        const auto r = q.run(script, true);
        return Json::parse(r.outcomes.back().json);
    }

    Json rerank(const std::string& query, const std::vector<std::string>& cands, const std::string& opts = "") {
        query::cql2::Session q(*s_);
        return run(q, "RERANK " + util::json_quote(query) + " candidates=\"" + list(cands) + "\" " + opts);
    }

    static std::vector<std::string> row_keys(const Json& env) {
        std::vector<std::string> out;
        for (const auto& r : env["result"]["rows"]) out.push_back(r["passage_id"].get<std::string>());
        return out;
    }
};

}  // namespace

TEST_F(RerankArena, TheUpstreamOrderIsFusedWithTheChannels) {
    // The upstream puts the best lexical match last.
    const std::vector<std::string> up = {keys_[5], keys_[3], keys_[2], keys_[0]};
    auto env = rerank("salt water freezes lower temperature", up, "mode=lexical upstream=\"semantiscan@41\"");
    ASSERT_EQ(env["status"], "OK") << env.dump();
    const auto& r = env["result"];
    EXPECT_EQ(r["kind"], "reranked");
    EXPECT_FALSE(r["bypass"].get<bool>());
    EXPECT_TRUE(r["reason"].is_null());
    EXPECT_EQ(r["receipt"]["upstream"], "semantiscan@41");
    EXPECT_EQ(r["receipt"]["resolved"], 4);
    EXPECT_EQ(r["receipt"]["candidates"].size(), 4u);
    EXPECT_EQ(r["candidate_count"], 4);
    const auto got = row_keys(env);
    ASSERT_EQ(got.size(), 4u);
    EXPECT_EQ(got[0], keys_[0]) << "two channels agreeing beat the upstream's first";
    for (const auto& row : r["rows"]) {
        EXPECT_EQ(row["origin"], "upstream");
        EXPECT_EQ(row["score_kind"], "rrf");
        const auto u = row["upstream_rank"].get<std::size_t>();
        EXPECT_EQ(up[u - 1], row["passage_id"].get<std::string>());
        EXPECT_EQ(row["channel_ranks"]["upstream"], u);
        EXPECT_TRUE(row["channel_ranks"]["dense"].is_null());
        EXPECT_FALSE(row["citations"].empty());
        EXPECT_TRUE(row["witnesses"].empty());
    }
    EXPECT_EQ(r["rows"][0]["channel_ranks"]["lexical"], 1);
    // Only candidates are ranked, however good another passage is.
    for (const auto& k : got) EXPECT_NE(std::find(up.begin(), up.end(), k), up.end());
    // Weighting the upstream heavily keeps its order; k cuts.
    EXPECT_EQ(row_keys(rerank("salt water freezes lower temperature", up, "mode=lexical weight=100")), up);
    EXPECT_EQ(row_keys(rerank("salt water freezes lower temperature", up, "mode=lexical k=2")).size(), 2u);
    // weight=0 is the channels alone.
    EXPECT_EQ(row_keys(rerank("salt water freezes lower temperature", up, "mode=lexical weight=0"))[0], keys_[0]);
    // Hybrid fuses the dense channel too (the stub encoder is available here).
    env = rerank("salt", up, "mode=hybrid");
    EXPECT_FALSE(env["result"]["rows"][0]["channel_ranks"]["dense"].is_null()) << env.dump();
    // Nothing is recorded.
    EXPECT_FALSE(std::filesystem::exists(systems::ProposalStore::path_for(arena_file_.path())));
}

TEST_F(RerankArena, TheReceiptBindsTheRevisionTheOrderAndTheGeneration) {
    const std::vector<std::string> up = {keys_[0], keys_[1], keys_[2]};
    const auto id = [&](const Json& env) { return env["result"]["receipt"]["id"].get<std::string>(); };
    const std::string a = id(rerank("salt", up, "mode=lexical upstream=\"r1\""));
    EXPECT_EQ(a.rfind("receipt:", 0), 0u);
    EXPECT_EQ(a.size(), 8u + 64u);
    open();  // a new session, the same generation
    EXPECT_EQ(id(rerank("salt", up, "mode=lexical upstream=\"r1\"")), a);
    // The query and the options are not the receipt: the receipt is what the upstream supplied.
    EXPECT_EQ(id(rerank("ice", up, "mode=lexical upstream=\"r1\" k=1")), a);
    EXPECT_NE(id(rerank("salt", up, "mode=lexical upstream=\"r2\"")), a);
    EXPECT_NE(id(rerank("salt", up, "mode=lexical")), a);
    EXPECT_NE(id(rerank("salt", {keys_[1], keys_[0], keys_[2]}, "mode=lexical upstream=\"r1\"")), a);
    // A twin branch at the same head is another generation of the derived state.
    query::cql2::Session q(*s_);
    const auto twin = run(q, "FORK twin FROM base; USE twin; RERANK \"salt\" candidates=\"" + list(up) +
                                 "\" mode=lexical upstream=\"r1\"");
    EXPECT_NE(id(twin), a);
    EXPECT_EQ(twin["result"]["receipt"]["snapshot"].get<std::string>().rfind("snapshot:", 0), 0u);
}

TEST_F(RerankArena, OnDriftTheUpstreamOrderIsReturnedUnchanged) {
    const std::string unknown = "passage:" + std::string(64, 'e');
    const std::vector<std::string> up = {keys_[5], unknown, keys_[0], keys_[1]};
    auto env = rerank("salt water", up, "mode=lexical k=3");
    EXPECT_EQ(env["status"], "DEGRADED");
    const auto& r = env["result"];
    EXPECT_TRUE(r["bypass"].get<bool>());
    EXPECT_EQ(r["receipt"]["missing"], Json::array({unknown}));
    EXPECT_EQ(r["receipt"]["resolved"], 3);
    EXPECT_NE(r["reason"].get<std::string>().find("1 candidate(s) not in this scope"), std::string::npos);
    EXPECT_EQ(row_keys(env), (std::vector<std::string>{keys_[5], unknown, keys_[0]}));
    for (const auto& row : r["rows"]) {
        EXPECT_TRUE(row["score"].is_null());
        EXPECT_EQ(row["score_kind"], "upstream");
    }
    bool warned = false;
    for (const auto& w : env["warnings"]) warned |= w.get<std::string>().rfind("BYPASS:", 0) == 0;
    EXPECT_TRUE(warned) << env.dump();

    // A passage masked on the branch is drift too: the scope does not hold it.
    query::cql2::Session q(*s_);
    env = run(q, "FORK f FROM base; USE f; EXCLUDE PASSAGE \"" + keys_[0] + "\"; RERANK \"salt\" candidates=\"" +
                     list({keys_[0], keys_[1]}) + "\" mode=lexical");
    EXPECT_TRUE(env["result"]["bypass"].get<bool>()) << env.dump();
    EXPECT_EQ(env["result"]["receipt"]["missing"], Json::array({keys_[0]}));

    // A changed source file is drift; sources=skip trusts the recorded digests.
    std::ofstream(docs_[1].path()) << "Something else entirely.";
    env = rerank("salt", {keys_[0], keys_[1]}, "mode=lexical");
    EXPECT_TRUE(env["result"]["bypass"].get<bool>()) << env.dump();
    EXPECT_EQ(env["result"]["receipt"]["stale"], Json::array({keys_[1]}));
    EXPECT_NE(env["result"]["reason"].get<std::string>().find("1 changed since"), std::string::npos);
    env = rerank("salt", {keys_[0], keys_[1]}, "mode=lexical sources=skip");
    EXPECT_FALSE(env["result"]["bypass"].get<bool>()) << env.dump();
    std::filesystem::remove(docs_[2].path());
    env = rerank("salt", {keys_[2]}, "mode=lexical");
    EXPECT_EQ(env["result"]["receipt"]["stale"], Json::array({keys_[2]})) << env.dump();
}

TEST_F(RerankArena, ExpansionHasItsOwnBudgetAndWitnesses) {
    const std::vector<std::string> up = {keys_[0], keys_[1]};
    auto env = rerank("salt water ice ocean rivers", up, "mode=lexical expand=3");
    ASSERT_EQ(env["status"], "OK") << env.dump();
    const auto& rows = env["result"]["rows"];
    std::size_t upstream = 0, expanded = 0;
    for (const auto& row : rows) {
        if (row["origin"] == "upstream") {
            EXPECT_EQ(expanded, 0u) << "expansion rows come after the reranked rows";
            ++upstream;
            continue;
        }
        ++expanded;
        EXPECT_TRUE(row["upstream_rank"].is_null());
        EXPECT_FALSE(row["witnesses"].empty()) << "an expansion witness";
        EXPECT_FALSE(row["channel_ranks"]["lexical"].is_null()) << "a direct relevance check";
        EXPECT_EQ(std::find(up.begin(), up.end(), row["passage_id"].get<std::string>()), up.end());
    }
    EXPECT_EQ(upstream, 2u);
    EXPECT_GE(expanded, 1u) << env.dump();
    EXPECT_LE(expanded, 3u);
    EXPECT_EQ(row_keys(rerank("salt water ice ocean rivers", up, "mode=lexical expand=1")).size(), 3u);
    EXPECT_EQ(row_keys(rerank("salt water ice ocean rivers", up, "mode=lexical")).size(), 2u);
    // An expansion passage needs direct relevance: a query no other passage matches adds nothing.
    EXPECT_EQ(row_keys(rerank("brine channels", up, "mode=lexical expand=8")).size(), 2u);
    // A masked passage is never reached.
    query::cql2::Session q(*s_);
    std::string script = "FORK f FROM base; USE f";
    for (std::size_t i = 2; i < keys_.size(); ++i) script += "; EXCLUDE PASSAGE \"" + keys_[i] + "\"";
    env = run(q, script + "; RERANK \"salt water ice ocean rivers\" candidates=\"" + list(up) + "\" mode=lexical expand=8");
    EXPECT_EQ(row_keys(env), up) << env.dump();
}

TEST_F(RerankArena, RequestChecks) {
    query::cql2::Session q(*s_);
    const auto code = [&](const std::string& text) {
        const auto env = run(q, text);
        return env["result"].value("code", std::string());
    };
    EXPECT_EQ(code("RERANK \"q\""), "REQUIRED");
    EXPECT_EQ(code("RERANK \"q\" candidates=\"row:" + std::string(64, 'a') + "\""), "TYPE");
    EXPECT_EQ(code("RERANK \"q\" candidates=\"" + keys_[0] + "," + keys_[0] + "\""), "TYPE");
    EXPECT_EQ(code("RERANK \"q\" candidates=\"" + keys_[0] + ",\""), "TYPE");
    EXPECT_EQ(code("RERANK \"q\" candidates=\"" + keys_[0] + "\" expand=129"), "RANGE");
    EXPECT_EQ(code("RERANK \"q\" candidates=\"" + keys_[0] + "\" k=0"), "RANGE");
    EXPECT_EQ(code("RERANK \"q\" candidates=\"" + keys_[0] + "\" weight=-1"), "RANGE");
    std::string many;
    for (int i = 0; i < 1001; ++i) {
        char hex[65];
        std::snprintf(hex, sizeof hex, "%064x", i);
        many += (many.empty() ? "passage:" : ",passage:") + std::string(hex);
    }
    EXPECT_EQ(code("RERANK \"q\" candidates=\"" + many + "\""), "LIMIT") << "past the statement size cap first";
    {
        query::cql2::SessionOptions o;
        o.limits.max_statement_bytes = 1 << 20;
        query::cql2::Session big(*s_, o);
        EXPECT_EQ(run(big, "RERANK \"q\" candidates=\"" + many + "\"")["result"].value("code", std::string()), "RANGE");
    }
    // Spaces around the commas are allowed.
    const auto env = run(q, "RERANK \"salt\" candidates=\" " + keys_[0] + " , " + keys_[1] + "\" mode=lexical");
    EXPECT_EQ(env["status"], "OK") << env.dump();
    EXPECT_EQ(row_keys(env).size(), 2u);
}

TEST_F(RerankArena, SearchRerankApprovedReordersTheSameRows) {
    for (const std::string mode : {"lexical", "hybrid", "dense"}) {
        const std::string q = "salt water ice ocean rivers fresh";
        query::cql2::Session s1(*s_);
        const auto plain = run(s1, "SEARCH " + util::json_quote(q) + " mode=" + mode + " k=6");
        const auto reranked = run(s1, "SEARCH " + util::json_quote(q) + " mode=" + mode + " k=6 rerank=approved");
        ASSERT_EQ(reranked["status"], "OK") << reranked.dump();
        auto a = row_keys(plain), b = row_keys(reranked);
        ASSERT_FALSE(a.empty());
        // Recompute: the channel order fused with the order by relation count.
        std::map<std::string, std::size_t> support;
        std::size_t witnessed = 0;
        for (const auto& r : reranked["result"]["rows"]) {
            support[r["passage_id"].get<std::string>()] = r["witnesses"].size();
            witnessed += r["witnesses"].size();
            EXPECT_EQ(r["score_kind"].get<std::string>().rfind("approved_rerank(", 0), 0u);
            for (const auto& w : r["witnesses"]) EXPECT_EQ(w.get<std::string>().rfind("edge:", 0), 0u);
        }
        EXPECT_GT(witnessed, 0u) << mode << ": the kNN links are observed relations";
        std::vector<std::size_t> by_links;
        for (std::size_t i = 0; i < a.size(); ++i)
            if (support[a[i]] > 0) by_links.push_back(i);
        std::stable_sort(by_links.begin(), by_links.end(),
                         [&](std::size_t x, std::size_t y) { return support[a[x]] > support[a[y]]; });
        std::map<std::string, double> score;
        for (std::size_t i = 0; i < a.size(); ++i) score[a[i]] = 1.0 / (60.0 + static_cast<double>(i + 1));
        for (std::size_t r = 0; r < by_links.size(); ++r) score[a[by_links[r]]] += 1.0 / (60.0 + static_cast<double>(r + 1));
        std::vector<std::string> want = a;
        std::sort(want.begin(), want.end(), [&](const std::string& x, const std::string& y) {
            return score[x] != score[y] ? score[x] > score[y] : x < y;
        });
        EXPECT_EQ(b, want) << mode;
        auto sa = a, sb = b;
        std::sort(sa.begin(), sa.end());
        std::sort(sb.begin(), sb.end());
        EXPECT_EQ(sa, sb) << "fixed candidates: the same rows";
        EXPECT_DOUBLE_EQ(reranked["result"]["rows"][0]["score"].get<double>(), score[b[0]]);
    }
    // Rows without a relation to one another keep the channel order and only its term.
    bool found = false;
    for (std::size_t i = 0; i < keys_.size() && !found; ++i)
        for (std::size_t j = i + 1; j < keys_.size() && !found; ++j) {
            query::cql2::Session p(*s_);
            const std::string text = util::json_quote(std::string(kTexts[i]) + " " + kTexts[j]);
            const auto r = run(p, "SEARCH " + text + " mode=lexical k=2 rerank=approved");
            const auto& rows = r["result"]["rows"];
            if (rows.size() != 2 || !rows[0]["witnesses"].empty() || !rows[1]["witnesses"].empty()) continue;
            found = true;
            EXPECT_EQ(row_keys(r), row_keys(run(p, "SEARCH " + text + " mode=lexical k=2")));
            EXPECT_DOUBLE_EQ(rows[0]["score"].get<double>(), 1.0 / 61.0);
            EXPECT_DOUBLE_EQ(rows[1]["score"].get<double>(), 1.0 / 62.0);
        }
    EXPECT_TRUE(found) << "some two passages are not linked";
    // A relation to a masked passage, or to a row outside the k, is not support.
    query::cql2::Session q(*s_);
    const auto one = run(q, "SEARCH \"salt\" mode=lexical k=1 rerank=approved");
    EXPECT_TRUE(one["result"]["rows"][0]["witnesses"].empty()) << one.dump();
    EXPECT_EQ(row_keys(one), row_keys(run(q, "SEARCH \"salt\" mode=lexical k=1")));
}

TEST_F(RerankArena, PacketCandidatesFixThePool) {
    const std::vector<std::string> pool = {keys_[2], keys_[5]};
    query::cql2::Session q(*s_);
    auto env = run(q, "PACKET \"salt water freezes\" budget=5000 mode=lexical candidates=\"" + list(pool) + "\"");
    ASSERT_EQ(env["result"]["kind"], "packet") << env.dump();
    std::set<std::string> seen;
    for (const auto& i : env["result"]["items"]) seen.insert(i["passage_id"].get<std::string>());
    for (const auto& o : env["result"]["omissions"]) seen.insert(o["passage_id"].get<std::string>());
    for (const auto& k : seen) EXPECT_NE(std::find(pool.begin(), pool.end(), k), pool.end()) << k;
    EXPECT_EQ(seen.count(keys_[0]), 0u) << "the best passage overall is outside the pool";
    EXPECT_TRUE(seen.count(keys_[2])) << env.dump();
    // Without the pool, the best passage is packed.
    env = run(q, "PACKET \"salt water freezes\" budget=5000 mode=lexical");
    EXPECT_NE(env["result"].dump().find(keys_[0]), std::string::npos);
    // A pool member masked on the branch is dropped, never packed.
    env = run(q, "FORK f FROM base; USE f; EXCLUDE PASSAGE \"" + keys_[2] + "\"; PACKET \"salt water freezes\" "
                 "budget=5000 mode=lexical candidates=\"" + list(pool) + "\"");
    EXPECT_EQ(env["result"].dump().find(keys_[2]), std::string::npos) << env.dump();
    // The trail shows the drop (EXPLAIN, still on branch f).
    env = run(q, "EXPLAIN PACKET \"salt\" budget=5000 mode=lexical candidates=\"" + list(pool) + "\"");
    EXPECT_NE(env.dump().find("candidate pool: 1 fixed passages, 1 not visible on this branch dropped"), std::string::npos)
        << env.dump();
    // Dense ranks the pool member by member.
    env = run(q, "USE base; PACKET \"volcanic vents\" budget=5000 mode=dense candidates=\"" + list(pool) + "\"");
    EXPECT_EQ(env["status"], "OK") << env.dump();
    EXPECT_FALSE(env["result"]["items"].empty());
    for (const auto& i : env["result"]["items"])
        EXPECT_NE(std::find(pool.begin(), pool.end(), i["passage_id"].get<std::string>()), pool.end()) << env.dump();
    for (const auto& o : env["result"]["omissions"])
        EXPECT_NE(std::find(pool.begin(), pool.end(), o["passage_id"].get<std::string>()), pool.end()) << env.dump();
    // Checks: an unknown key is not found; a row key, a repeat, are refused.
    EXPECT_EQ(run(q, "PACKET \"q\" budget=10 candidates=\"passage:" + std::string(64, 'e') + "\"")["result"]["code"], "UNKNOWN_NODE");
    EXPECT_EQ(run(q, "PACKET \"q\" budget=10 candidates=\"row:" + std::string(64, 'e') + "\"")["result"]["code"], "TYPE");
    EXPECT_EQ(run(q, "PACKET \"q\" budget=10 candidates=\"" + keys_[0] + "," + keys_[0] + "\"")["result"]["code"], "TYPE");
}

TEST(RerankPool, APoolLargerThanTheWindowIsRankedWhole) {
    TempFile arena_file;
    std::deque<TempFile> docs;
    {
        core::ArenaOptions opts;
        opts.path = arena_file.path();
        opts.size_mb = 8;
        opts.entity_capacity = 256;
        core::HyperArena arena(opts);
        systems::IngestConfig cfg;
        cfg.chunk.chunk_size = 256;
        cfg.chunk.chunk_overlap = 0;
        cfg.chunk.min_chunk_len = 8;
        cfg.build_graph = true;
        cfg.graph_k = 3;
        cfg.hnsw.dim = kDim;
        systems::IngestPipeline pipeline(arena, std::make_unique<systems::StubEmbeddingProvider>(kDim, 42), cfg);
        for (int i = 0; i < 26; ++i) {
            docs.emplace_back(".txt");
            std::ofstream(docs.back().path()) << "Salt note number " << i << " about tide pool " << (i * 7919) << ".";
            ASSERT_TRUE(pipeline.ingest_file(docs.back().path()).has_value());
        }
        ASSERT_TRUE(core::EdgeStore::save_graph(arena, pipeline.graph()).ok);
        arena.flush();
    }
    {
        ArenaSession::Options o;
        o.read_only = true;
        auto s = ArenaSession::open(arena_file.string(), o);
        ASSERT_TRUE(s.has_value());
        query::cql2::Session q(*s);
        const auto all = Json::parse(q.run("SEARCH \"salt\" mode=lexical k=26", false).outcomes.back().json);
        std::string pool;
        for (const auto& r : all["result"]["rows"]) pool += (pool.empty() ? "" : ",") + r["passage_id"].get<std::string>();
        ASSERT_EQ(all["result"]["rows"].size(), 26u);
        const auto env = Json::parse(
            q.run("PACKET \"salt\" mode=lexical budget=100000 depth=1 candidates=\"" + pool + "\"", false).outcomes.back().json);
        EXPECT_EQ(env["result"]["candidate_count"], 26) << "past the default window of 20";
    }
    std::error_code ec;
    for (const auto& p : {systems::lineage_path(arena_file.path()), systems::provenance_log_path(arena_file.path())})
        std::filesystem::remove(p, ec);
}
