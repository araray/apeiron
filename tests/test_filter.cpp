// tests/test_filter.cpp — host-bound search filters (SEARCH filter=NAME)
#include "apeiron/Apeiron.hpp"
#include "apeiron/mcp/McpServer.hpp"
#include "apeiron/query/Cql2Session.hpp"
#include "apeiron/systems/Curation.hpp"
#include "apeiron/systems/Lineage.hpp"
#include "apeiron/systems/Proposals.hpp"
#include "apeiron/util/Json.hpp"

#include "test_helpers.hpp"

#include <gtest/gtest.h>

#include <confy/Value.hpp>

#include <algorithm>
#include <deque>
#include <filesystem>
#include <fstream>
#include <set>
#include <string>
#include <vector>

using namespace apeiron;
using namespace apeiron::query;
using apeiron::test::TempFile;
using Json = confy::Value;

TEST(HostFilter, TermsParseToACanonicalDigest) {
    const std::string fam = std::string(64, 'a');
    auto f = cql2::parse_filter(" tag:ice , -tag:draft,family:" + fam + ",-source:/tmp/x,source:/data");
    ASSERT_TRUE(f.has_value()) << f.error();
    EXPECT_EQ(f->tags, std::set<std::string>{"ice"});
    EXPECT_EQ(f->exclude_tags, std::set<std::string>{"draft"});
    EXPECT_EQ(f->families, std::set<std::string>{"family:" + fam});
    EXPECT_EQ(f->sources, std::set<std::string>{"/data"});
    EXPECT_EQ(f->exclude_sources, std::set<std::string>{"/tmp/x"});
    EXPECT_EQ(cql2::filter_terms(*f), "-source:/tmp/x,-tag:draft,family:" + fam + ",source:/data,tag:ice");
    // Order and repetition do not change the digest.
    auto g = cql2::parse_filter("source:/data,family:" + fam + ",tag:ice,-tag:draft,-source:/tmp/x,tag:ice");
    ASSERT_TRUE(g.has_value());
    EXPECT_EQ(cql2::filter_digest(*f), cql2::filter_digest(*g));
    EXPECT_EQ(cql2::filter_digest(*f).rfind("filter:", 0), 0u);
    EXPECT_EQ(cql2::filter_digest(*f).size(), 7u + 64u);
    EXPECT_NE(cql2::filter_digest(*f), cql2::filter_digest(*cql2::parse_filter("tag:ice")));
    for (const char* bad : {"", "tag:", "tag:a,,tag:b", "family:abc", "family:" "ABCDEF", "source:", "color:red", "-",
                            "code:rm -rf"})
        EXPECT_FALSE(cql2::parse_filter(bad).has_value()) << bad;
}

namespace {

constexpr uint32_t kDim = 8;

class FilterArena : public ::testing::Test {
protected:
    TempFile arena_file_;
    std::deque<TempFile> docs_;
    std::optional<ArenaSession> s_;
    std::vector<std::string> keys_;

    static constexpr const char* kTexts[] = {
        "Salt water freezes at a lower temperature than fresh water does.",
        "Sea ice rejects salt as it grows and leaves brine channels behind.",
        "Fresh water lakes freeze from the top down every winter.",
        "Volcanic vents add salt minerals and heat to the deep ocean floor.",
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
                ASSERT_TRUE(pipeline.ingest_file(docs_.back().path()).has_value());
            }
            ASSERT_TRUE(core::EdgeStore::save_graph(arena, pipeline.graph()).ok);
            arena.flush();
        }
        open(false);
        for (const char* t : kTexts) {
            cql2::Session q(*s_);
            const auto r = q.run("SEARCH " + util::json_quote(t) + " mode=lexical k=1", false);
            keys_.push_back(Json::parse(r.outcomes.back().json)["result"]["rows"][0]["passage_id"].get<std::string>());
        }
        // Tags: 0, 1 and 3 "salt-study"; 3 also "draft".
        for (const auto& [i, tags] : std::vector<std::pair<int, std::vector<std::string>>>{
                 {0, {"salt-study"}}, {1, {"salt-study"}}, {3, {"salt-study", "draft"}}}) {
            cql2::Session q(*s_);
            const auto in = q.inspect(keys_[static_cast<std::size_t>(i)]);
            ASSERT_TRUE(in.ok);
            ASSERT_TRUE(systems::set_tags(*s_, s_->entity_of(in.row), tags).has_value());
        }
        open(true);
    }

    void open(bool read_only) {
        s_.reset();
        ArenaSession::Options o;
        o.read_only = read_only;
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

    cql2::SessionOptions with(const std::string& name, const std::string& terms) {
        cql2::SessionOptions o;
        auto f = cql2::parse_filter(terms);
        EXPECT_TRUE(f.has_value()) << f.error();
        o.filters.emplace(name, *f);
        return o;
    }

    static std::set<std::string> rows(const Json& env) {
        std::set<std::string> out;
        for (const auto& r : env["result"]["rows"]) out.insert(r["passage_id"].get<std::string>());
        return out;
    }

    std::set<std::string> keys(std::initializer_list<std::size_t> idx) {
        std::set<std::string> out;
        for (const auto i : idx) out.insert(keys_[i]);
        return out;
    }

    Json run(cql2::Session& q, const std::string& text) { return Json::parse(q.run(text, true).outcomes.back().json); }
};

}  // namespace

TEST_F(FilterArena, AFilterLeavesRejectedRowsOutOfEveryChannel) {
    cql2::Session q(*s_, with("study", "tag:salt-study,-tag:draft"));
    for (const std::string mode : {"lexical", "dense", "exact", "hybrid"}) {
        const auto env = run(q, "SEARCH \"salt\" mode=" + mode + " k=6 filter=\"study\"");
        ASSERT_EQ(env["result"]["kind"], "hits") << env.dump();
        const auto got = rows(env);
        for (const auto& k : got) EXPECT_TRUE(keys({0, 1}).count(k)) << mode << " " << k;
        if (mode != "lexical") { EXPECT_EQ(got, keys({0, 1})) << mode; }
        bool warned = false;
        for (const auto& w : env["warnings"]) warned |= w.get<std::string>().rfind("FILTERED: 2 row(s) pass filter study", 0) == 0;
        EXPECT_TRUE(warned) << env.dump();
    }
    // The trail attributes the loss: the digest, the terms and the counts.
    const auto env = run(q, "EXPLAIN SEARCH \"salt\" mode=lexical k=2 filter=\"study\"");
    const std::string trail = env.dump();
    EXPECT_NE(trail.find("filter study (" + cql2::filter_digest(*cql2::parse_filter("tag:salt-study,-tag:draft")) +
                         ", terms -tag:draft,tag:salt-study): 2 of the 6 visible rows pass, 4 filtered out"),
              std::string::npos)
        << trail;
    // No warning when k rows pass.
    EXPECT_TRUE(run(q, "SEARCH \"salt\" mode=lexical k=2 filter=\"study\"")["warnings"].empty());
    // Without the filter, rows outside it rank.
    EXPECT_TRUE(rows(run(q, "SEARCH \"salt\" mode=lexical k=6")).count(keys_[4]));
}

TEST_F(FilterArena, FamiliesSourcesAndBranchMasksCombine) {
    // A family term: the family of passage 4 (its own source file).
    std::string fam;
    {
        cql2::Session q(*s_);
        const auto p = run(q, "PACKET \"" + std::string(kTexts[4]) + "\" mode=lexical budget=5000");
        for (const auto& i : p["result"]["items"])
            if (i["passage_id"] == keys_[4]) fam = i["family"].get<std::string>();
    }
    ASSERT_FALSE(fam.empty());
    {
        cql2::Session q(*s_, with("one", fam));
        EXPECT_EQ(rows(run(q, "SEARCH \"salt\" mode=lexical k=6 filter=\"one\"")), keys({4}));
        cql2::Session r(*s_, with("not", "-" + fam));
        EXPECT_FALSE(rows(run(r, "SEARCH \"salt\" mode=lexical k=6 filter=\"not\"")).count(keys_[4]));
    }
    // A source prefix: the directory of passage 2's file only matches files there.
    const std::string path = docs_[2].path().string();
    {
        cql2::Session q(*s_, with("file", "source:" + path));
        EXPECT_EQ(rows(run(q, "SEARCH \"water\" mode=lexical k=6 filter=\"file\"")), keys({2}));
        cql2::Session r(*s_, with("nofile", "-source:" + path));
        const auto got = rows(run(r, "SEARCH \"water\" mode=lexical k=6 filter=\"nofile\""));
        EXPECT_FALSE(got.count(keys_[2]));
        EXPECT_TRUE(got.count(keys_[0]));
    }
    // Kinds combine with AND; a branch mask still applies.
    cql2::Session q(*s_, with("both", "tag:salt-study," + fam));
    EXPECT_TRUE(rows(run(q, "SEARCH \"salt\" mode=lexical k=6 filter=\"both\"")).empty());
    cql2::Session m(*s_, with("study", "tag:salt-study"));
    const auto env = run(m, "FORK f FROM base; USE f; EXCLUDE PASSAGE \"" + keys_[0] + "\"; SEARCH \"salt\" mode=lexical k=6 filter=\"study\"");
    EXPECT_EQ(rows(env), keys({1, 3}));
    // Masked rows are not counted as filtered: 5 visible on the branch.
    const auto ex = run(m, "EXPLAIN SEARCH \"salt\" mode=lexical k=2 filter=\"study\"");
    EXPECT_NE(ex.dump().find("2 of the 5 visible rows pass, 3 filtered out"), std::string::npos) << ex.dump();
}

TEST_F(FilterArena, AnUnboundFilterIsAnUndefinedName) {
    cql2::Session q(*s_);
    const auto env = run(q, "SEARCH \"salt\" filter=\"study\"");
    EXPECT_EQ(env["result"]["code"], "UNDEFINED_NAME") << env.dump();
    EXPECT_NE(env["result"]["message"].get<std::string>().find("no filter named \"study\""), std::string::npos);
}

TEST_F(FilterArena, McpOffersOnlyTheHostsFilters) {
    mcp::Bindings b;
    b.max_k = 6;
    b.filters.emplace("study", *cql2::parse_filter("tag:salt-study"));
    mcp::Server srv(*s_, b);
    ASSERT_FALSE(srv.setup_error().has_value());
    const auto tools = Json::parse(*srv.handle(R"({"jsonrpc":"2.0","id":1,"method":"tools/list"})"));
    EXPECT_EQ(tools["result"]["tools"][0]["inputSchema"]["properties"]["filter"]["enum"], Json::array({"study"}));
    const auto call = [&](const Json& args) {
        const auto r = Json::parse(*srv.handle(
            Json{{"jsonrpc", "2.0"}, {"id", 2}, {"method", "tools/call"}, {"params", {{"name", "apeiron_search"}, {"arguments", args}}}}
                .dump()));
        return r["result"];
    };
    auto r = call({{"query", "salt"}, {"profile", "lexical"}, {"k", 6}, {"filter", "study"}});
    ASSERT_FALSE(r["isError"].get<bool>()) << r.dump();
    std::set<std::string> got;
    for (const auto& row : r["structuredContent"]["result"]["rows"]) got.insert(row["passage_id"].get<std::string>());
    EXPECT_EQ(got, keys({0, 1, 3}));
    // A name the host did not bind, or a filter in the query text, changes nothing.
    EXPECT_TRUE(call({{"query", "salt"}, {"filter", "other"}})["isError"].get<bool>());
    r = call({{"query", "salt\" filter=\"study"}, {"profile", "lexical"}, {"k", 6}});
    EXPECT_FALSE(r["isError"].get<bool>());
    EXPECT_TRUE(r["structuredContent"]["warnings"].empty() || r["structuredContent"]["warnings"].dump().find("FILTERED") == std::string::npos);
    mcp::Server plain(*s_, mcp::Bindings{});
    const auto t2 = Json::parse(*plain.handle(R"({"jsonrpc":"2.0","id":1,"method":"tools/list"})"));
    EXPECT_FALSE(t2["result"]["tools"][0]["inputSchema"]["properties"].contains("filter"));
}
