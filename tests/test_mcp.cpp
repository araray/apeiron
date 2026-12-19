// tests/test_mcp.cpp — the optional MCP surface (spec v1.1 Part 18, S4)
#include "apeiron/Apeiron.hpp"
#include "apeiron/mcp/McpServer.hpp"
#include "apeiron/query/Cql2Session.hpp"
#include "apeiron/query/Shadow.hpp"
#include "apeiron/systems/Lineage.hpp"
#include "apeiron/systems/Proposals.hpp"
#include "apeiron/util/Json.hpp"

#include "test_helpers.hpp"

#include <gtest/gtest.h>

#include <confy/Value.hpp>

#include <deque>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <unistd.h>
#include <vector>

using namespace apeiron;
using apeiron::test::TempFile;
using Json = confy::Value;

namespace {

constexpr uint32_t kDim = 8;

struct Dir {
    std::filesystem::path p;
    Dir() {
        static int serial = 0;
        p = std::filesystem::temp_directory_path() /
            ("aprn-mcp-" + std::to_string(::getpid()) + "-" + std::to_string(++serial));
        std::filesystem::create_directories(p);
    }
    ~Dir() {
        std::error_code ec;
        std::filesystem::remove_all(p, ec);
    }
};

class McpArena : public ::testing::Test {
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

    /// A seventh document a derived fixture adds (raw bytes); none by default.
    virtual std::string extra_text() const { return {}; }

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
            std::vector<std::string> texts(std::begin(kTexts), std::end(kTexts));
            if (!extra_text().empty()) texts.push_back(extra_text());
            for (const auto& t : texts) {
                docs_.emplace_back(".txt");
                std::ofstream(docs_.back().path(), std::ios::binary) << t;
                auto r = pipeline.ingest_file(docs_.back().path());
                ASSERT_TRUE(r.has_value()) << r.error();
            }
            auto saved = core::EdgeStore::save_graph(arena, pipeline.graph());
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
        for (const auto& p : {systems::lineage_path(arena_file_.path()), systems::provenance_log_path(arena_file_.path()),
                              systems::ProposalStore::path_for(arena_file_.path())})
            std::filesystem::remove(p, ec);
    }

    mcp::Bindings bindings() {
        mcp::Bindings b;
        b.max_k = 5;
        b.max_tokens = 2000;
        b.max_alternatives = 2;
        b.clock_override = "2026-12-17T00:00:00Z";
        return b;
    }

    static Json rpc(mcp::Server& srv, const Json& msg, std::stop_token stop = {}) {
        const auto reply = srv.handle(msg.dump(), stop);
        EXPECT_TRUE(reply.has_value()) << msg.dump();
        return reply ? Json::parse(*reply) : Json();
    }

    /// tools/call; returns the result object (content, structuredContent, isError).
    static Json call(mcp::Server& srv, const std::string& tool, const Json& args, std::stop_token stop = {}) {
        static int id = 100;
        const auto r = rpc(srv, Json{{"jsonrpc", "2.0"}, {"id", ++id}, {"method", "tools/call"},
                                     {"params", Json{{"name", tool}, {"arguments", args}}}},
                           stop);
        EXPECT_TRUE(r.contains("result")) << r.dump();
        return r["result"];
    }

    static std::string message(const Json& result) {
        return result["structuredContent"]["error"].value("message", "");
    }

    /// The passage key of a document (by its exact text).
    std::string key_of(std::size_t doc) {
        query::cql2::Session q(*s_);
        const auto r = q.run("SEARCH " + util::json_quote(kTexts[doc]) + " mode=lexical k=1", false);
        return Json::parse(r.outcomes.back().json)["result"]["rows"][0]["passage_id"].get<std::string>();
    }

    std::string family_of(std::size_t doc) {
        const std::string key = key_of(doc);
        query::cql2::Session q(*s_);
        const auto r = q.run("PACKET " + util::json_quote(kTexts[doc]) + " mode=lexical budget=5000", false);
        const auto env = Json::parse(r.outcomes.back().json);
        for (const auto& i : env["result"]["items"])
            if (i["passage_id"] == key) return i["family"].get<std::string>();
        ADD_FAILURE() << env.dump();
        return {};
    }
};

}  // namespace

TEST_F(McpArena, TheProtocolNegotiatesListsAndRefuses) {
    mcp::Server srv(*s_, bindings());
    ASSERT_FALSE(srv.setup_error().has_value()) << *srv.setup_error();
    auto r = rpc(srv, {{"jsonrpc", "2.0"}, {"id", 1}, {"method", "initialize"},
                       {"params", {{"protocolVersion", "2025-03-26"}, {"capabilities", Json::object()},
                                   {"clientInfo", {{"name", "t"}, {"version", "1"}}}}}});
    EXPECT_EQ(r["result"]["protocolVersion"], "2025-03-26");
    EXPECT_EQ(r["result"]["serverInfo"]["name"], "apeiron");
    EXPECT_TRUE(r["result"]["capabilities"].contains("tools"));
    r = rpc(srv, {{"jsonrpc", "2.0"}, {"id", "s"}, {"method", "initialize"}, {"params", {{"protocolVersion", "1999-01-01"}}}});
    EXPECT_EQ(r["result"]["protocolVersion"], "2025-06-18");
    EXPECT_EQ(r["id"], "s");
    EXPECT_FALSE(srv.handle(R"({"jsonrpc":"2.0","method":"notifications/initialized"})").has_value());
    EXPECT_EQ(rpc(srv, {{"jsonrpc", "2.0"}, {"id", 2}, {"method", "ping"}})["result"], Json::object());

    r = rpc(srv, {{"jsonrpc", "2.0"}, {"id", 3}, {"method", "tools/list"}});
    std::set<std::string> names;
    for (const auto& t : r["result"]["tools"]) {
        names.insert(t["name"].get<std::string>());
        EXPECT_TRUE(t["annotations"]["readOnlyHint"].get<bool>());
        EXPECT_FALSE(t["inputSchema"]["additionalProperties"].get<bool>());
    }
    EXPECT_EQ(names, (std::set<std::string>{"apeiron_search", "apeiron_path", "apeiron_explain", "apeiron_compare",
                                            "apeiron_packet", "apeiron_propose"}));
    // The budgets appear in the schemas the host's model sees.
    EXPECT_EQ(r["result"]["tools"][0]["inputSchema"]["properties"]["k"]["maximum"], 5);

    EXPECT_EQ(Json::parse(*srv.handle("{not json"))["error"]["code"], -32700);
    EXPECT_EQ(Json::parse(*srv.handle("[]"))["error"]["code"], -32600);
    EXPECT_EQ(Json::parse(*srv.handle(R"({"jsonrpc":"1.0","id":1,"method":"ping"})"))["error"]["code"], -32600);
    EXPECT_EQ(rpc(srv, {{"jsonrpc", "2.0"}, {"id", 4}, {"method", "resources/list"}})["error"]["code"], -32601);
    r = rpc(srv, {{"jsonrpc", "2.0"}, {"id", 5}, {"method", "tools/call"}, {"params", {{"name", "apeiron_write"}}}});
    EXPECT_EQ(r["error"]["code"], -32602);
}

TEST_F(McpArena, SearchQuotesItsEvidenceAndKeepsTheBudgets) {
    mcp::Server srv(*s_, bindings());
    auto r = call(srv, "apeiron_search", {{"query", "salt water"}, {"profile", "lexical"}, {"k", 3}});
    ASSERT_FALSE(r["isError"].get<bool>()) << r.dump();
    const auto& sc = r["structuredContent"];
    EXPECT_EQ(sc["scope"], "scope");
    ASSERT_FALSE(sc["result"]["rows"].empty());
    const auto& hit = sc["result"]["rows"][0];
    EXPECT_EQ(hit["quoted_evidence"], kTexts[0]);
    EXPECT_EQ(hit["passage_id"], key_of(0));
    EXPECT_FALSE(sc["trail"].empty()) << "channel provenance";
    EXPECT_EQ(Json::parse(r["content"][0]["text"].get<std::string>()), sc);
    // Budgets are refused, never clamped; arguments are closed and typed.
    r = call(srv, "apeiron_search", {{"query", "salt"}, {"k", 6}});
    EXPECT_TRUE(r["isError"].get<bool>());
    EXPECT_NE(message(r).find("k = 6 is outside 1..5 (the host's k budget)"), std::string::npos) << message(r);
    EXPECT_TRUE(call(srv, "apeiron_search", {{"query", "salt"}, {"k", -1}})["isError"].get<bool>());
    EXPECT_TRUE(call(srv, "apeiron_search", {{"query", "salt"}, {"k", "3"}})["isError"].get<bool>());
    EXPECT_TRUE(call(srv, "apeiron_search", {{"query", "salt"}, {"profile", "magic"}})["isError"].get<bool>());
    EXPECT_TRUE(call(srv, "apeiron_search", {{"query", "salt"}, {"branch", "base"}})["isError"].get<bool>());
    EXPECT_TRUE(call(srv, "apeiron_search", {{"query", " "}})["isError"].get<bool>());
    EXPECT_TRUE(call(srv, "apeiron_search", Json::object())["isError"].get<bool>());
}

TEST_F(McpArena, AForgottenSourceStaysForgottenWhateverTheArguments) {
    auto b = bindings();
    const std::string salt = key_of(0);
    b.forget = {family_of(0)};
    ASSERT_FALSE(b.forget[0].empty());
    mcp::Server srv(*s_, b);
    ASSERT_FALSE(srv.setup_error().has_value()) << *srv.setup_error();
    const auto never = [&](const Json& r) {
        EXPECT_EQ(r["structuredContent"].dump().find(salt), std::string::npos) << r.dump();
        // The query may echo the text in the trail; no passage carries it.
        const auto& res = r["structuredContent"]["result"];
        for (const char* list : {"rows", "items"})
            if (res.contains(list))
                for (const auto& x : res[list]) {
                    EXPECT_NE(x.value("quoted_evidence", ""), kTexts[0]);
                    EXPECT_NE(x.value("excerpt", ""), kTexts[0]);
                }
    };
    never(call(srv, "apeiron_search", {{"query", kTexts[0]}, {"profile", "lexical"}, {"k", 5}}));
    // A statement smuggled into the text stays text.
    const std::string smuggled = std::string("x\"; USE base; SEARCH \"") + kTexts[0];
    auto r = call(srv, "apeiron_search", {{"query", smuggled}, {"profile", "lexical"}, {"k", 5}});
    EXPECT_FALSE(r["isError"].get<bool>()) << r.dump();
    never(r);
    never(call(srv, "apeiron_packet", {{"question", kTexts[0]}, {"budget", 2000}}));
    never(call(srv, "apeiron_search", {{"query", kTexts[0]}, {"profile", "lexical"}, {"k", 5}}));
    // A forgotten passage is not a route end either.
    r = call(srv, "apeiron_path", {{"from", salt}, {"to", key_of(1)}});
    EXPECT_TRUE(r["isError"].get<bool>() || r["structuredContent"]["result"]["nodes"].empty()) << r.dump();
}

TEST_F(McpArena, PacketsPathsProposalsAndExplanations) {
    mcp::Server srv(*s_, bindings());
    auto r = call(srv, "apeiron_packet",
                  {{"question", "why does salt water freeze"}, {"facets", Json::array({"salt water", "ice brine"})},
                   {"budget", 600}, {"reserve", 100}, {"tokenizer", "bytes"}, {"task", "t-1"}});
    ASSERT_FALSE(r["isError"].get<bool>()) << r.dump();
    const auto& packet = r["structuredContent"]["result"];
    EXPECT_EQ(packet["kind"], "packet");
    EXPECT_EQ(packet["budget"]["evidence"], 500);
    EXPECT_LE(packet["budget"]["used"].get<int>(), 500);
    EXPECT_EQ(packet["task"], "t-1");
    EXPECT_TRUE(call(srv, "apeiron_packet", {{"question", "q"}, {"budget", 2001}})["isError"].get<bool>());
    EXPECT_TRUE(call(srv, "apeiron_packet", {{"question", "q"}, {"budget", 100}, {"reserve", 100}})["isError"].get<bool>());
    EXPECT_TRUE(call(srv, "apeiron_packet", {{"question", "q"}, {"budget", 100}, {"facets", Json::array({"a|b"})}})["isError"].get<bool>());
    EXPECT_TRUE(call(srv, "apeiron_packet", {{"question", "q"}})["isError"].get<bool>());

    // Explain the first packet item by the result id.
    const std::string id = r["structuredContent"]["result_id"].get<std::string>();
    auto e = call(srv, "apeiron_explain", {{"result_id", id}, {"item", 0}});
    ASSERT_FALSE(e["isError"].get<bool>()) << e.dump();
    EXPECT_EQ(e["structuredContent"]["entry"], packet["items"][0]);
    EXPECT_EQ(e["structuredContent"]["witnesses_and_units"]["reasons"], packet["items"][0]["reasons"]);
    EXPECT_FALSE(e["structuredContent"]["trail"].empty());
    EXPECT_TRUE(call(srv, "apeiron_explain", {{"result_id", id}, {"item", 99}})["isError"].get<bool>());
    EXPECT_TRUE(call(srv, "apeiron_explain", {{"result_id", "mcp.999"}})["isError"].get<bool>());
    {
        auto one = bindings();
        one.kept_results = 1;
        mcp::Server small(*s_, one);
        const auto first = call(small, "apeiron_search", {{"query", "salt"}, {"profile", "lexical"}});
        (void)call(small, "apeiron_search", {{"query", "ice"}, {"profile", "lexical"}});
        const auto gone = call(small, "apeiron_explain", {{"result_id", first["structuredContent"]["result_id"]}});
        EXPECT_TRUE(gone["isError"].get<bool>());
        EXPECT_NE(message(gone).find("keeps its last 1"), std::string::npos) << message(gone);
    }

    // A route, and bounded alternatives.
    const std::string a = key_of(0), b = key_of(4);
    r = call(srv, "apeiron_path", {{"from", a}, {"to", b}});
    ASSERT_FALSE(r["isError"].get<bool>()) << r.dump();
    EXPECT_EQ(r["structuredContent"]["result"]["kind"], "path");
    r = call(srv, "apeiron_path", {{"from", a}, {"to", b}, {"objective", "alternatives"}, {"alternatives", 2}});
    EXPECT_EQ(r["structuredContent"]["result"]["kind"], "routes") << r.dump();
    EXPECT_LE(r["structuredContent"]["result"]["routes"].size(), 2u);
    EXPECT_TRUE(call(srv, "apeiron_path", {{"from", a}, {"to", b}, {"objective", "alternatives"}, {"alternatives", 3}})["isError"].get<bool>());
    EXPECT_TRUE(call(srv, "apeiron_path", {{"from", a}, {"to", b}, {"alternatives", 2}})["isError"].get<bool>());
    EXPECT_TRUE(call(srv, "apeiron_path", {{"from", "0"}, {"to", b}})["isError"].get<bool>());

    // Proposals are a report: nothing is recorded.
    r = call(srv, "apeiron_propose", {{"max", 3}});
    ASSERT_FALSE(r["isError"].get<bool>()) << r.dump();
    EXPECT_EQ(r["structuredContent"]["result"]["kind"], "proposals");
    EXPECT_LE(r["structuredContent"]["result"]["rows"].size(), 3u);
    EXPECT_FALSE(std::filesystem::exists(systems::ProposalStore::path_for(arena_file_.path())));
    EXPECT_TRUE(call(srv, "apeiron_propose", {{"max", 6}})["isError"].get<bool>());
}

TEST_F(McpArena, ComparisonsNameOnlyPermittedExperiments) {
    Dir dir;
    {
        query::cql2::SessionOptions o;
        o.save_root = dir.p;
        query::cql2::Session q(*s_, o);
        const auto r = q.run("FORK e FROM base; USE e; EXCLUDE PASSAGE \"" + key_of(3) + "\"; SAVE e AS \"vents.json\"", true);
        ASSERT_TRUE(r.complete) << r.outcomes.back().json;
    }
    {
        mcp::Server srv(*s_, bindings());
        const auto r = call(srv, "apeiron_compare", {{"left", "scope"}, {"right", "vents.json"}});
        EXPECT_TRUE(r["isError"].get<bool>());
        EXPECT_NE(message(r).find("no experiments directory"), std::string::npos);
    }
    auto b = bindings();
    b.experiments = dir.p;
    mcp::Server srv(*s_, b);
    auto r = call(srv, "apeiron_compare", {{"left", "vents.json"}, {"right", "scope"}, {"measures", Json::array({"edges"})}});
    ASSERT_FALSE(r["isError"].get<bool>()) << r.dump();
    EXPECT_EQ(r["structuredContent"]["result"]["kind"], "comparison");
    EXPECT_EQ(r["structuredContent"]["left"], "vents.json");
    // Restored once; reused.
    r = call(srv, "apeiron_compare", {{"left", "vents.json"}, {"right", "vents.json"}});
    EXPECT_FALSE(r["isError"].get<bool>()) << r.dump();
    for (const char* bad : {"../vents.json", "/etc/passwd", "missing.json", "base"})
        EXPECT_TRUE(call(srv, "apeiron_compare", {{"left", bad}, {"right", "scope"}})["isError"].get<bool>()) << bad;
    // A path is refused by the server itself, before any file is looked at.
    r = call(srv, "apeiron_compare", {{"left", "/etc/passwd"}, {"right", "scope"}});
    EXPECT_NE(message(r).find("an experiment ID is a file name"), std::string::npos) << message(r);
    EXPECT_TRUE(call(srv, "apeiron_compare", {{"left", "scope"}, {"right", "scope"}, {"measures", Json::array({"paths"})}})["isError"].get<bool>());
    // The scope itself can be a saved experiment: its masks bind every call.
    auto c = bindings();
    c.scope_file = dir.p / "vents.json";
    mcp::Server scoped(*s_, c);
    ASSERT_FALSE(scoped.setup_error().has_value()) << *scoped.setup_error();
    r = call(scoped, "apeiron_search", {{"query", kTexts[3]}, {"profile", "lexical"}, {"k", 5}});
    EXPECT_EQ(r["structuredContent"].dump().find(key_of(3)), std::string::npos) << r.dump();
}

TEST_F(McpArena, ABadBindingRefusesEveryCall) {
    auto b = bindings();
    b.forget = {"not-a-key"};
    mcp::Server srv(*s_, b);
    ASSERT_TRUE(srv.setup_error().has_value());
    const auto r = call(srv, "apeiron_search", {{"query", "salt"}});
    EXPECT_TRUE(r["isError"].get<bool>());
    EXPECT_NE(message(r).find("cannot forget"), std::string::npos);
    auto c = bindings();
    c.scope_file = "/nonexistent/scope.json";
    mcp::Server missing(*s_, c);
    EXPECT_TRUE(missing.setup_error().has_value());
}

TEST_F(McpArena, CancellationStopsOrDropsACall) {
    mcp::Server srv(*s_, bindings());
    std::stop_source stop;
    stop.request_stop();
    auto r = call(srv, "apeiron_search", {{"query", "salt"}, {"profile", "lexical"}}, stop.get_token());
    EXPECT_TRUE(r["isError"].get<bool>()) << r.dump();
    EXPECT_EQ(r["structuredContent"]["error"]["code"], "INTERRUPTED") << r.dump();
    // Over stdio: a request cancelled before it runs gets no reply; the others do, in order.
    std::istringstream in(
        R"({"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-06-18"}})" "\n"
        R"({"jsonrpc":"2.0","method":"notifications/initialized"})" "\n"
        R"({"jsonrpc":"2.0","method":"notifications/cancelled","params":{"requestId":"late"}})" "\n"
        R"({"jsonrpc":"2.0","id":"late","method":"tools/call","params":{"name":"apeiron_search","arguments":{"query":"salt"}}})" "\n"
        "\n"
        R"({"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"apeiron_search","arguments":{"query":"salt","profile":"lexical","k":1}}})" "\n"
        R"({"jsonrpc":"2.0","id":3,"method":"ping"})" "\n");
    std::ostringstream out;
    EXPECT_EQ(srv.serve(in, out), 0);
    std::vector<Json> replies;
    std::istringstream lines(out.str());
    for (std::string l; std::getline(lines, l);) replies.push_back(Json::parse(l));
    ASSERT_EQ(replies.size(), 3u) << out.str();
    EXPECT_EQ(replies[0]["id"], 1);
    EXPECT_EQ(replies[1]["id"], 2);
    EXPECT_FALSE(replies[1]["result"]["isError"].get<bool>());
    EXPECT_EQ(replies[2]["id"], 3);
}

TEST_F(McpArena, TheCliServesOnStdio) {
    if (apeiron::test::aprn_binary_path().empty()) GTEST_SKIP() << "build/bin/aprn not found";
    Dir dir;
    const auto requests = dir.p / "in.jsonl";
    std::ofstream(requests) << R"({"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-06-18"}})"
                            << "\n"
                            << R"({"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"apeiron_search","arguments":{"query":"salt","profile":"lexical","k":2}}})"
                            << "\n";
    const std::string a = "\"" + arena_file_.string() + "\"";
    auto [code, out] = apeiron::test::run_aprn("mcp -f " + a + " --max-k 2 < \"" + requests.string() + "\" 2>/dev/null");
    EXPECT_EQ(code, 0) << out;
    std::istringstream lines(out);
    std::vector<Json> replies;
    for (std::string l; std::getline(lines, l);) replies.push_back(Json::parse(l));
    ASSERT_EQ(replies.size(), 2u) << out;
    EXPECT_EQ(replies[1]["result"]["structuredContent"]["result"]["rows"].size(), 2u);
    EXPECT_EQ(apeiron::test::run_aprn("mcp 2>/dev/null").first, 2);
    EXPECT_EQ(apeiron::test::run_aprn("mcp -f " + a + " --max-k 0 2>/dev/null").first, 2);
    EXPECT_EQ(apeiron::test::run_aprn("mcp -f /nonexistent.aprn < /dev/null 2>/dev/null").first, 3);
    EXPECT_EQ(apeiron::test::run_aprn("mcp -f " + a + " --forget nope < /dev/null 2>/dev/null").first, 3);
    // An expansion profile that is missing, or not a validated summary, is a bad binding.
    EXPECT_EQ(apeiron::test::run_aprn("mcp -f " + a + " --expansion-profile /nonexistent.jsonl < /dev/null").first, 3);
    std::ofstream(dir.p / "shadow.jsonl") << R"({"schema":"aprn.shadow/1","kind":"summary","expansion":{"validated":false,"reason":"r"},"profile":{}})"
                                          << "\n";
    EXPECT_EQ(apeiron::test::run_aprn("mcp -f " + a + " --expansion-profile \"" + (dir.p / "shadow.jsonl").string() +
                                      "\" < /dev/null")
                  .first,
              3);
}

TEST_F(McpArena, ExpansionOnlyOnAValidatedProfileForThisCorpus) {
    // Without a profile, expand is refused and not offered.
    {
        mcp::Server srv(*s_, bindings());
        const auto r = call(srv, "apeiron_search", {{"query", "salt"}, {"expand", true}});
        EXPECT_TRUE(r["isError"].get<bool>());
        EXPECT_NE(message(r).find("not validated"), std::string::npos) << message(r);
        EXPECT_FALSE(call(srv, "apeiron_search", {{"query", "salt"}, {"expand", false}, {"profile", "lexical"}})["isError"]
                         .get<bool>());
        const auto tools = Json::parse(*srv.handle(R"({"jsonrpc":"2.0","id":1,"method":"tools/list"})"));
        EXPECT_FALSE(tools["result"]["tools"][0]["inputSchema"]["properties"].contains("expand"));
    }
    query::cql2::Session q(*s_);
    const auto ctx = Json::parse(q.run("STATS", false).outcomes.back().json)["context"];
    query::shadow::ExpansionProfile p;
    p.corpus = ctx["corpus"].get<std::string>();
    p.projection = ctx["projection"].get<std::string>();
    p.hops = 1;
    p.additions = 4;
    p.tasks = 12;
    // Another corpus's profile is a bad binding.
    {
        auto b = bindings();
        b.expansion = p;
        b.expansion->corpus = "corpus:" + std::string(64, '0');
        mcp::Server srv(*s_, b);
        ASSERT_TRUE(srv.setup_error().has_value());
        EXPECT_NE(srv.setup_error()->find("validated on corpus:0000"), std::string::npos) << *srv.setup_error();
        b.expansion = p;
        b.expansion->projection = "projection:" + std::string(64, '0');
        mcp::Server other(*s_, b);
        EXPECT_TRUE(other.setup_error().has_value());
    }
    auto b = bindings();
    b.expansion = p;
    b.forget = {key_of(4)};
    mcp::Server srv(*s_, b);
    ASSERT_FALSE(srv.setup_error().has_value()) << *srv.setup_error();
    const auto tools = Json::parse(*srv.handle(R"({"jsonrpc":"2.0","id":1,"method":"tools/list"})"));
    const auto& expand = tools["result"]["tools"][0]["inputSchema"]["properties"]["expand"];
    EXPECT_EQ(expand["type"], "boolean");
    EXPECT_NE(expand["description"].get<std::string>().find("1 hops, at most 4 additions"), std::string::npos);
    auto r = call(srv, "apeiron_search", {{"query", "salt water"}, {"expand", true}, {"profile", "lexical"}, {"k", 5}});
    ASSERT_FALSE(r["isError"].get<bool>()) << r.dump();
    bool explored = false;
    for (const auto& t : r["structuredContent"]["trail"])
        explored |= t.get<std::string>().find("expansion: 1 hops") != std::string::npos;
    EXPECT_TRUE(explored) << r.dump();
    EXPECT_EQ(r["structuredContent"].dump().find(key_of(4)), std::string::npos) << "the scope still binds";
    for (const auto& row : r["structuredContent"]["result"]["rows"]) EXPECT_TRUE(row.contains("quoted_evidence"));
    r = call(srv, "apeiron_search", {{"query", "salt"}, {"expand", true}, {"profile", "exact"}});
    EXPECT_TRUE(r["isError"].get<bool>());
    EXPECT_NE(message(r).find("expand works with profile hybrid, dense or lexical"), std::string::npos) << message(r);
    EXPECT_TRUE(call(srv, "apeiron_search", {{"query", "salt"}, {"expand", "yes"}})["isError"].get<bool>());
}

// ---- hostile input (wave 191) ------------------------------------------------------------------

TEST_F(McpArena, EveryMalformedMessageGetsAnErrorAndTheServerAnswersOn) {
    mcp::Server srv(*s_, bindings());
    // Each line once killed the server or is a type the reader must not assume.
    const std::vector<std::pair<std::string, int>> bad = {
        {R"({"jsonrpc":-1,"id":1,"method":"ping"})", -32600},
        {R"({"jsonrpc":{},"id":1,"method":"ping"})", -32600},
        {R"({"jsonrpc":null,"id":1,"method":"ping"})", -32600},
        {R"({"jsonrpc":["2.0"],"id":1,"method":"ping"})", -32600},
        {R"({"jsonrpc":3.5,"id":null,"method":"tools/call"})", -32600},
        {R"({"jsonrpc":"2.0","id":1,"method":7})", -32600},
        {R"({"jsonrpc":"2.0","id":1.5,"method":"ping"})", -32600},
        {R"({"jsonrpc":"2.0","id":{},"method":"ping"})", -32600},
        {R"({"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":5}})", -32602},
        {R"({"jsonrpc":"2.0","id":1,"method":"tools/call","params":[1]})", -32602},
        {"{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"p\xffing\"}", -32700},
        {std::string(100000, '[') + std::string(100000, ']'), -32600},  // parsed (iteratively): an array
    };
    for (const auto& [line, code] : bad) {
        const auto reply = srv.handle(line);
        ASSERT_TRUE(reply.has_value()) << line.substr(0, 80);
        const auto r = Json::parse(*reply);
        EXPECT_EQ(r["error"]["code"], code) << line.substr(0, 80) << " -> " << *reply;
    }
    // A protocolVersion of another type is not asked for: the server picks its own.
    auto r = rpc(srv, {{"jsonrpc", "2.0"}, {"id", 9}, {"method", "initialize"}, {"params", {{"protocolVersion", 2025}}}});
    EXPECT_EQ(r["result"]["protocolVersion"], "2025-06-18") << r.dump();
    // Tool arguments of the wrong shape are a tool error, not an end.
    r = rpc(srv, Json::parse(R"({"jsonrpc":"2.0","id":10,"method":"tools/call","params":{"name":"apeiron_search","arguments":[1]}})"));
    EXPECT_TRUE(r.contains("result") || r.contains("error")) << r.dump();
    EXPECT_EQ(rpc(srv, {{"jsonrpc", "2.0"}, {"id", 11}, {"method", "ping"}})["result"], Json::object());
}

TEST_F(McpArena, ServeKeepsReadingAfterAMalformedCancellation) {
    mcp::Server srv(*s_, bindings());
    std::istringstream in(R"({"jsonrpc":"2.0","method":{"x":1}})"
                          "\n"
                          R"({"jsonrpc":"2.0","method":"notifications/cancelled","params":{"requestId":[1]}})"
                          "\n"
                          R"({"jsonrpc":7,"id":1,"method":"ping"})"
                          "\n"
                          R"({"jsonrpc":"2.0","id":2,"method":"ping"})"
                          "\n");
    std::ostringstream out;
    EXPECT_EQ(srv.serve(in, out), 0);
    std::istringstream lines(out.str());
    std::vector<Json> replies;
    for (std::string l; std::getline(lines, l);) replies.push_back(Json::parse(l));
    ASSERT_EQ(replies.size(), 3u) << out.str();
    EXPECT_EQ(replies[0]["error"]["code"], -32600);
    EXPECT_EQ(replies[1]["error"]["code"], -32600);
    EXPECT_EQ(replies[1]["id"], 1);
    EXPECT_EQ(replies[2]["id"], 2);
    EXPECT_EQ(replies[2]["result"], Json::object());
}

class McpBadBytes : public McpArena {
protected:
    std::string extra_text() const override {
        return "Brackish marsh water carries \xff\xfe salt \xc3( between tides every single day.";
    }
};

TEST_F(McpBadBytes, APassageThatIsNotUtf8IsQuotedWithReplacementCharacters) {
    mcp::Server srv(*s_, bindings());
    for (const char* tool : {"apeiron_search", "apeiron_packet"}) {
        Json args = {{"query", "brackish marsh tides"}, {"profile", "lexical"}};
        if (std::string(tool) == "apeiron_packet") args = {{"question", "brackish marsh tides"}, {"budget", 1500}};
        const auto reply = srv.handle(Json{{"jsonrpc", "2.0"}, {"id", 1}, {"method", "tools/call"},
                                           {"params", {{"name", tool}, {"arguments", args}}}}
                                          .dump());
        ASSERT_TRUE(reply.has_value());
        const auto r = Json::parse(*reply);  // throws if the reply is not UTF-8
        ASSERT_TRUE(r.contains("result")) << *reply;
        EXPECT_FALSE(r["result"]["isError"].get<bool>()) << tool << ": " << *reply;
        EXPECT_NE(reply->find("\xEF\xBF\xBD"), std::string::npos) << tool << ": " << reply->substr(0, 400);
    }
}
