// tests/test_packet.cpp — evidence packets (spec v1.1 Part 18, S4; T11
// "Scoped packets, host bypass, forgotten source and token overrun")
#include "apeiron/Apeiron.hpp"
#include "apeiron/query/Cql2Session.hpp"
#include "apeiron/systems/Lineage.hpp"
#include "apeiron/systems/Exposure.hpp"
#include "apeiron/systems/Packet.hpp"
#include "apeiron/util/Json.hpp"

#include "test_helpers.hpp"

#include <gtest/gtest.h>

#include <confy/Value.hpp>

#include <deque>
#include <filesystem>
#include <fstream>
#include <random>
#include <set>
#include <string>
#include <vector>

using namespace apeiron;
using namespace apeiron::systems;
using apeiron::test::TempFile;

namespace {

PacketCandidate cand(std::string key, uint64_t tokens, std::vector<uint32_t> facet_ranks, uint32_t question = 0,
                     uint32_t against = 0) {
    PacketCandidate c;
    c.key = std::move(key);
    c.tokens = tokens;
    c.facet_ranks = std::move(facet_ranks);
    c.question_rank = question;
    c.against_rank = against;
    c.family = "fam:" + c.key;
    c.text_digest = "text:" + c.key;
    return c;
}

std::vector<std::string> keys(const std::vector<PacketCandidate>& c, const PacketSelection& s) {
    std::vector<std::string> out;
    for (const auto& p : s.picks) out.push_back(c[p.candidate].key);
    return out;
}

std::string omission(const std::vector<PacketCandidate>& c, const PacketSelection& s, const std::string& key) {
    for (const auto& o : s.omissions)
        if (c[o.candidate].key == key) return o.reason;
    return {};
}

}  // namespace

// ---- Tokens and blocks -----------------------------------------------------------------

TEST(PacketTokens, BytesBoundAndEstimateRoundUp) {
    EXPECT_EQ(count_tokens(PacketTokenizer::Bytes, ""), 0u);
    EXPECT_EQ(count_tokens(PacketTokenizer::Bytes, "sal\xC3\xA9"), 5u);  // UTF-8 bytes
    EXPECT_EQ(count_tokens(PacketTokenizer::Estimate, "abc"), 1u);
    EXPECT_EQ(count_tokens(PacketTokenizer::Estimate, "abcd"), 2u);
    EXPECT_EQ(count_tokens(PacketTokenizer::Estimate, "abcdef"), 2u);
    // A concatenation never counts more than its parts.
    const std::string a = "abcd", b = "e";
    EXPECT_LE(count_tokens(PacketTokenizer::Estimate, a + b),
              count_tokens(PacketTokenizer::Estimate, a) + count_tokens(PacketTokenizer::Estimate, b));
    EXPECT_EQ(packet_block("passage:x", "Quote, unless dry.", false), "passage:x\nQuote, unless dry.\n\n");
    EXPECT_EQ(packet_block("passage:x", "Q", true), "passage:x (stale)\nQ\n\n");
    EXPECT_EQ(packet_tokenizer_id(PacketTokenizer::Bytes), "aprn.tok.bytes/1");
    EXPECT_EQ(packet_tokenizer_id(PacketTokenizer::Estimate), "aprn.tok.estimate/1");
}

// ---- Selection (recipe aprn.pack/1) ------------------------------------------------------

TEST(PacketSelection, TheWorkedBudgetOfTheSpecification) {
    // 8192 - (1024 + 2560 + 1536 + 512) = 2560 evidence tokens. Two required
    // excerpts of 740 and 660, a contradiction of 410 and references of 190
    // use 2000; a 620-token explanation does not fit the 560 left.
    std::vector<PacketCandidate> c = {
        cand("a", 740, {1, 0}, 1),       cand("b", 660, {0, 1}, 2),
        cand("explain", 620, {0, 0}, 3), cand("contra", 410, {0, 0}, 0, 1),
        cand("refs", 190, {0, 0}, 4),
    };
    PacketRequest rq;
    rq.facets = 2;
    rq.against = true;
    rq.evidence = 8192 - (1024 + 2560 + 1536 + 512);
    ASSERT_EQ(rq.evidence, 2560u);
    const auto s = select_packet(c, rq);
    // Equal gain: the cheaper excerpt first.
    EXPECT_EQ(keys(c, s), (std::vector<std::string>{"b", "a", "contra", "refs"}));
    EXPECT_EQ(s.used, 2000u);
    EXPECT_EQ(omission(c, s, "explain"), "over_budget");
    EXPECT_TRUE(s.counter_represented);
    EXPECT_TRUE(s.missing.empty());
    EXPECT_FALSE(s.larger_budget.has_value());
    EXPECT_EQ(s.picks[0].role, PacketRole::Support);
    EXPECT_EQ(s.picks[2].role, PacketRole::Counter);
    EXPECT_EQ(s.picks[3].role, PacketRole::Context);
}

TEST(PacketSelection, TheCoverPrefersMoreFacetsThenFewerTokens) {
    std::vector<PacketCandidate> c = {
        cand("one", 10, {1, 0, 0}, 1), cand("two", 50, {2, 2, 0}, 2), cand("cheap", 20, {0, 0, 3}, 3),
        cand("dear", 40, {0, 0, 1}, 4),
    };
    PacketRequest rq;
    rq.facets = 3;
    rq.evidence = 1000;
    const auto s = select_packet(c, rq);
    // "two" covers two facets; then "cheap" covers the third for fewer tokens than "dear".
    ASSERT_GE(s.picks.size(), 2u);
    EXPECT_EQ(c[s.picks[0].candidate].key, "two");
    EXPECT_EQ(c[s.picks[1].candidate].key, "cheap");
    EXPECT_EQ(s.picks[0].facets, (std::vector<uint32_t>{0, 1}));
    EXPECT_EQ(s.picks[1].facets, (std::vector<uint32_t>{2}));
}

TEST(PacketSelection, MandatoryEvidenceThatDoesNotFitIsMissingWithALargerBudget) {
    std::vector<PacketCandidate> c = {cand("a", 300, {1, 0}, 1), cand("b", 500, {0, 1}, 2), cand("x", 30, {0, 0}, 3)};
    PacketRequest rq;
    rq.facets = 3;  // facet 2 has no candidate at all
    rq.evidence = 400;
    const auto s = select_packet(c, rq);
    EXPECT_EQ(keys(c, s), (std::vector<std::string>{"a", "x"}));
    ASSERT_EQ(s.missing.size(), 2u);
    EXPECT_EQ(s.missing[0].facet, 1u);
    EXPECT_EQ(s.missing[0].reason, "over_budget");
    EXPECT_EQ(s.missing[1].facet, 2u);
    EXPECT_EQ(s.missing[1].reason, "no_candidate");
    ASSERT_TRUE(s.larger_budget.has_value());
    EXPECT_EQ(*s.larger_budget, 800u);  // the cover a + b
    EXPECT_LE(s.used, rq.evidence);
    // No candidate for any facet is not a budget problem.
    PacketRequest none = rq;
    none.facets = 1;
    std::vector<PacketCandidate> nothing = {cand("x", 30, {0}, 1)};
    EXPECT_FALSE(select_packet(nothing, none).larger_budget.has_value());
}

TEST(PacketSelection, ACounterexampleIsReservedOrItsAbsenceSaid) {
    PacketRequest rq;
    rq.facets = 1;
    rq.against = true;
    rq.evidence = 100;
    std::vector<PacketCandidate> c = {cand("a", 40, {1}, 1), cand("big", 90, {0}, 0, 1), cand("small", 50, {0}, 0, 2)};
    auto s = select_packet(c, rq);
    EXPECT_EQ(keys(c, s), (std::vector<std::string>{"a", "small"}));
    EXPECT_TRUE(s.counter_represented);
    EXPECT_EQ(s.picks[1].reasons.front(), "ranks 2 for the contrary claim");
    // Too large for what is left.
    c = {cand("a", 40, {1}, 1), cand("big", 90, {0}, 0, 1)};
    s = select_packet(c, rq);
    EXPECT_FALSE(s.counter_represented);
    EXPECT_NE(s.counter_reason.find("do not fit"), std::string::npos);
    ASSERT_TRUE(s.larger_budget.has_value());
    EXPECT_EQ(*s.larger_budget, 130u);
    // Nothing ranks for the claim.
    c = {cand("a", 40, {1}, 1)};
    s = select_packet(c, rq);
    EXPECT_EQ(s.counter_reason, "no passage ranks for the contrary claim");
    EXPECT_FALSE(s.larger_budget.has_value());
    // A support passage that also ranks for the claim represents it.
    c = {cand("both", 40, {1}, 1, 1)};
    s = select_packet(c, rq);
    EXPECT_TRUE(s.counter_represented);
    EXPECT_EQ(s.picks.size(), 1u);
    EXPECT_EQ(s.picks[0].reasons.back(), "also ranks 1 for the contrary claim");
}

TEST(PacketSelection, AMirrorIsListedOnce) {
    std::vector<PacketCandidate> c = {cand("first", 60, {1}, 1), cand("copy", 10, {2}, 2)};
    c[1].text_digest = c[0].text_digest;
    PacketRequest rq;
    rq.evidence = 1000;
    const auto s = select_packet(c, rq);
    EXPECT_EQ(keys(c, s), (std::vector<std::string>{"first"}));
    EXPECT_EQ(omission(c, s, "copy"), "mirror");
    EXPECT_EQ(s.omissions[0].detail, "the same text as first");
}

TEST(PacketSelection, AContainedSpanIsCreditedToItsContainer) {
    // Picked first: the container absorbs the open passage inside it.
    std::vector<PacketCandidate> c = {cand("whole", 60, {1, 0, 1}, 1), cand("inside", 20, {0, 1, 0}, 2)};
    c[0].stream = c[1].stream = "s";
    c[0].end = 100;
    c[1].begin = 10;
    c[1].end = 40;
    PacketRequest rq;
    rq.facets = 3;
    rq.evidence = 1000;
    auto s = select_packet(c, rq);
    EXPECT_EQ(keys(c, s), (std::vector<std::string>{"whole"}));
    EXPECT_EQ(omission(c, s, "inside"), "contained");
    EXPECT_EQ(s.picks[0].facets, (std::vector<uint32_t>{0, 1, 2}));
    EXPECT_EQ(s.picks[0].reasons.back(), "contains inside, which ranks 1 for facet 1");
    EXPECT_TRUE(s.missing.empty());
    EXPECT_EQ(s.used, 60u);
    // Picked later: the container replaces the passage inside it and takes its role.
    c = {cand("inside", 20, {1}, 2), cand("whole", 60, {0}, 1)};
    c[0].stream = c[1].stream = "s";
    c[1].end = 100;
    c[0].begin = 10;
    c[0].end = 40;
    rq.facets = 1;
    s = select_packet(c, rq);
    EXPECT_EQ(keys(c, s), (std::vector<std::string>{"whole"}));
    EXPECT_EQ(s.picks[0].role, PacketRole::Support);
    EXPECT_EQ(s.picks[0].facets, (std::vector<uint32_t>{0}));
    EXPECT_EQ(s.used, 60u) << "the inner passage's tokens are refunded";
    EXPECT_EQ(omission(c, s, "inside"), "contained");
    EXPECT_EQ(s.picks[0].reasons.back(), "contains inside: covers facet 0 (rank 1)");
}

TEST(PacketSelection, AnIndependentSourceBeatsAnotherChunkOfOneAlreadyIn) {
    std::vector<PacketCandidate> c = {cand("seed", 30, {1}, 1), cand("sibling", 30, {2}, 2), cand("other", 30, {4}, 4)};
    c[1].family = c[0].family;
    PacketRequest rq;
    rq.evidence = 1000;
    const auto s = select_packet(c, rq);
    // sibling: 1/2 + 0 (its family already supports the facet) - 0.5 = 0;
    // other: 1/4 + 0.5 for a new family.
    EXPECT_EQ(keys(c, s), (std::vector<std::string>{"seed", "other"}));
    EXPECT_EQ(omission(c, s, "sibling"), "redundant");
}

TEST(PacketSelection, StaleMaterialAndOverlapLowerUtility) {
    std::vector<PacketCandidate> c = {cand("seed", 10, {1}, 1), cand("stale", 10, {2}, 2), cand("fresh", 10, {3}, 3),
                                      cand("half", 10, {4}, 4)};
    c[1].stale = true;
    c[0].stream = c[3].stream = "s";
    c[0].begin = 0;
    c[0].end = 10;
    c[3].begin = 5;
    c[3].end = 15;
    PacketRequest rq;
    rq.facets = 1;
    rq.evidence = 1000;
    const auto s = select_packet(c, rq);
    // fresh: 1/3 + 0.5 > half: 1/4 + 0.5 - 0.5 and stale: 1/2 + 0.5 - 0.5
    EXPECT_EQ(keys(c, s), (std::vector<std::string>{"seed", "fresh", "stale", "half"}));
}

TEST(PacketSelection, NeverAboveTheCapAndDeterministic) {
    std::mt19937 rng(7);
    for (int round = 0; round < 300; ++round) {
        const std::size_t facets = 1 + rng() % 4, n = rng() % 25;
        std::vector<PacketCandidate> c;
        for (std::size_t i = 0; i < n; ++i) {
            std::vector<uint32_t> ranks(facets);
            for (auto& r : ranks) r = rng() % 3 ? 0 : 1 + rng() % 8;
            auto x = cand("k" + std::to_string(i), 1 + rng() % 200, ranks,
                          static_cast<uint32_t>(rng() % 2 ? 1 + rng() % 10 : 0),
                          static_cast<uint32_t>(rng() % 4 ? 0 : 1 + rng() % 6));
            if (rng() % 4 == 0) x.family = "fam:shared";
            if (rng() % 6 == 0 && i > 0) x.text_digest = c[rng() % i].text_digest;
            x.stale = rng() % 7 == 0;
            c.push_back(std::move(x));
        }
        PacketRequest rq;
        rq.facets = facets;
        rq.depth = static_cast<uint32_t>(1 + rng() % 6);
        rq.against = rng() % 2;
        rq.evidence = 1 + rng() % 600;
        const auto s = select_packet(c, rq);
        uint64_t sum = 0;
        std::set<std::size_t> seen;
        for (const auto& p : s.picks) {
            sum += c[p.candidate].tokens;
            EXPECT_TRUE(seen.insert(p.candidate).second);
        }
        for (const auto& o : s.omissions) EXPECT_TRUE(seen.insert(o.candidate).second) << "picked and omitted";
        EXPECT_EQ(seen.size(), c.size()) << "every candidate is picked or omitted";
        EXPECT_EQ(sum, s.used);
        EXPECT_LE(s.used, rq.evidence) << "round " << round;
        if (s.larger_budget) { EXPECT_GT(*s.larger_budget, rq.evidence); }
        const auto again = select_packet(c, rq);
        EXPECT_EQ(keys(c, again), keys(c, s));
    }
}

// ---- T11 through dialect 2 ----------------------------------------------------------------

namespace {

constexpr uint32_t kDim = 8;

/// Eight single-passage sources kept on disk for the whole test; one copies another.
class PacketArena : public ::testing::Test {
protected:
    TempFile arena_file_;
    std::deque<TempFile> docs_;
    std::optional<ArenaSession> s_;

    static constexpr const char* kTexts[] = {
        "Salt water freezes at a lower temperature than fresh water does.",
        "Sea ice rejects salt as it grows and leaves brine channels behind.",
        "Salt water freezes at a lower temperature than fresh water does.",  // a mirror of 0
        "Fresh water lakes freeze from the top down every winter.",
        "Volcanic vents add minerals and heat to the deep ocean floor.",
        "Rivers carry dissolved salt from rocks into the ocean basins.",
        "Glaciers grind rock into fine silt that rivers carry away.",
        "The ocean is fresh water according to an old and wrong legend.",
    };

    void SetUp() override {
        core::ArenaOptions opts;
        opts.path = arena_file_.path();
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
        for (const char* t : kTexts) {
            docs_.emplace_back(".txt");
            std::ofstream(docs_.back().path()) << t;
        }
        for (const auto& d : docs_) {
            auto r = pipeline.ingest_file(d.path());
            ASSERT_TRUE(r.has_value()) << r.error();
        }
        arena.flush();
        reopen();
    }

    void reopen() {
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
        std::filesystem::remove(systems::lineage_path(arena_file_.path()), ec);
        std::filesystem::remove(systems::provenance_log_path(arena_file_.path()), ec);
    }

    query::cql2::SessionOptions options() {
        query::cql2::SessionOptions o;
        o.clock = [] { return std::string("2026-12-17T00:00:00Z"); };
        o.operation_prefix = "p";
        return o;
    }

    /// The records of a script; every statement must complete.
    std::vector<confy::Value> run(query::cql2::Session& q, const std::string& script) {
        auto r = q.run(script, true);
        std::vector<confy::Value> out;
        for (const auto& o : r.outcomes) out.push_back(confy::Value::parse(o.json));
        EXPECT_TRUE(r.complete) << (r.outcomes.empty() ? std::string() : r.outcomes.back().json);
        return out;
    }

    /// The passage key of a source document's (single) passage.
    std::string key_of(std::size_t doc) {
        query::cql2::Session q(*s_, options());
        const auto rec = run(q, "SEARCH " + util::json_quote(kTexts[doc]) + " mode=lexical k=1");
        return rec.back()["result"]["rows"][0]["passage_id"].get<std::string>();
    }

    static std::set<std::string> listed(const confy::Value& packet) {
        std::set<std::string> out;
        for (const auto& i : packet["result"]["items"]) out.insert(i["passage_id"].get<std::string>());
        for (const auto& o : packet["result"]["omissions"]) out.insert(o["passage_id"].get<std::string>());
        return out;
    }
};

const char* const kQuestion = R"(PACKET "why does salt water freeze" mode=lexical facets="salt water freeze|ice brine")";

}  // namespace

TEST_F(PacketArena, AForgottenSourceNeverReachesAScopedPacket) {
    const std::string salt = key_of(0);
    query::cql2::Session q(*s_, options());
    auto rec = run(q, std::string(kQuestion) + " budget=2000");
    ASSERT_TRUE(listed(rec[0]).count(salt));
    // The copy in another file is the same text: listed once, then as a mirror.
    std::size_t mirrors = 0;
    for (const auto& o : rec[0]["result"]["omissions"]) mirrors += o["reason"] == "mirror";
    EXPECT_EQ(mirrors, 1u) << rec[0].dump();
    // Forget the source family on a branch: neither copy appears there, and
    // the baseline still has it.
    std::string fam;
    for (const auto& i : rec[0]["result"]["items"])
        if (i["passage_id"] == salt) fam = i["family"].get<std::string>();
    ASSERT_FALSE(fam.empty()) << rec[0].dump();
    rec = run(q, "FORK scoped FROM base; USE scoped; EXCLUDE FAMILY \"" + fam + "\"; " + kQuestion +
                     " budget=2000; USE base; " + kQuestion + " budget=2000");
    const auto& scoped = rec[3];
    for (const auto& i : scoped["result"]["items"]) EXPECT_NE(i["family"], fam) << scoped.dump();
    EXPECT_FALSE(listed(scoped).count(salt));
    EXPECT_EQ(scoped["result"]["candidate_count"].get<int>() + 2, rec[5]["result"]["candidate_count"].get<int>());
    EXPECT_TRUE(listed(rec[5]).count(salt));
    // The replay identity names the scope and the corpus state: even a
    // branch with no operations of its own is another scope.
    EXPECT_NE(scoped["result"]["replay"], rec[5]["result"]["replay"]);
    rec = run(q, std::string("FORK twin FROM base; USE twin; ") + kQuestion + " budget=2000; USE base; " + kQuestion +
                     " budget=2000");
    EXPECT_EQ(rec[2]["context"]["snapshot"], rec[4]["context"]["snapshot"]);
    EXPECT_EQ(rec[2]["result"]["items"], rec[4]["result"]["items"]);
    EXPECT_NE(rec[2]["result"]["replay"], rec[4]["result"]["replay"]);
}

TEST_F(PacketArena, NoBudgetEverOverrunsItsCap) {
    query::cql2::Session q(*s_, options());
    for (const uint64_t budget : std::initializer_list<uint64_t>{1, 20, 64, 70, 90, 130, 200, 333, 600, 2000}) {
        for (const char* tok : {"bytes", "estimate"}) {
            const auto rec = run(q, std::string(kQuestion) + " budget=" + std::to_string(budget + 40) +
                                        " reserve=40 tokenizer=" + tok + R"( against="the ocean is fresh water")");
            const auto& r = rec[0]["result"];
            const uint64_t used = r["budget"]["used"].get<uint64_t>();
            EXPECT_LE(used, budget) << tok << " " << budget;
            EXPECT_EQ(r["budget"]["evidence"].get<uint64_t>(), budget);
            const std::string segment = r["segment"].get<std::string>();
            const uint64_t counted = std::string(tok) == "bytes" ? segment.size() : (segment.size() + 2) / 3;
            EXPECT_EQ(used, counted) << "the reported count is the segment's";
            const bool short_of = !r["missing"].empty() || !r["counter"]["represented"].get<bool>();
            EXPECT_EQ(rec[0]["status"] == "PARTIAL", !r["larger_budget"].is_null());
            if (!r["larger_budget"].is_null()) {
                EXPECT_TRUE(short_of);
                EXPECT_GT(r["larger_budget"].get<uint64_t>(), budget);
            }
        }
    }
}

TEST_F(PacketArena, AChangedOrMissingSourceIsMarkedStale) {
    const std::string ice = key_of(1), lakes = key_of(3);
    std::ofstream(docs_[1].path()) << "Sea ice was edited after ingestion.";
    std::filesystem::remove(docs_[3].path());
    query::cql2::Session q(*s_, options());
    const std::string ask = R"(PACKET "sea ice salt brine fresh lakes freeze" mode=lexical budget=4000)";
    auto rec = run(q, ask);
    const auto& r = rec[0]["result"];
    std::map<std::string, confy::Value> by;
    for (const auto& i : r["items"]) by[i["passage_id"].get<std::string>()] = i;
    ASSERT_TRUE(by.count(ice) && by.count(lakes)) << rec[0].dump();
    EXPECT_EQ(by[ice]["source_check"], "changed");
    EXPECT_EQ(by[lakes]["source_check"], "missing");
    EXPECT_TRUE(by[ice]["stale"].get<bool>());
    EXPECT_NE(r["segment"].get<std::string>().find(ice + " (stale)\n"), std::string::npos);
    EXPECT_EQ(r["stale"].size(), 2u);
    bool warned = false;
    for (const auto& w : rec[0]["warnings"]) warned |= w.get<std::string>().starts_with("STALE_SOURCE: 2 ");
    EXPECT_TRUE(warned) << rec[0].dump();
    for (const auto& [k, i] : by)
        if (k != ice && k != lakes) { EXPECT_EQ(i["source_check"], "matches") << k; }
    // Without the checks the recorded digests are trusted.
    rec = run(q, std::string(ask) + " sources=skip");
    for (const auto& i : rec[0]["result"]["items"]) {
        EXPECT_EQ(i["source_check"], "unchecked");
        EXPECT_FALSE(i["stale"].get<bool>());
    }
}

TEST_F(PacketArena, APacketIsReproducibleAndNamesItsRequest) {
    query::cql2::Session a(*s_, options()), b(*s_, options());
    const std::string ask = std::string(kQuestion) + R"( budget=300 task="t-9" against="the ocean is fresh water")";
    auto ra = run(a, ask), rb = run(b, ask);
    EXPECT_EQ(ra[0]["result"], rb[0]["result"]);
    const auto& r = ra[0]["result"];
    EXPECT_EQ(r["task"], "t-9");
    EXPECT_EQ(r["facets"].size(), 2u);
    EXPECT_EQ(r["recipe"], "aprn.pack/1");
    EXPECT_TRUE(r["counter"]["represented"].get<bool>()) << ra[0].dump();
    // Another budget is another replay, the same question the same fingerprint.
    auto rc = run(a, std::string(kQuestion) + R"( budget=301 task="t-9" against="the ocean is fresh water")");
    EXPECT_NE(rc[0]["result"]["replay"], r["replay"]);
    EXPECT_EQ(rc[0]["result"]["fingerprint"], r["fingerprint"]);
    auto rd = run(a, std::string(kQuestion) + " budget=300");
    EXPECT_NE(rd[0]["result"]["fingerprint"], r["fingerprint"]);
    // Every item carries a reason and a locator back to its source.
    for (const auto& i : r["items"]) {
        EXPECT_FALSE(i["reasons"].empty());
        EXPECT_EQ(i["citations"].size(), 1u);
        EXPECT_EQ(i["citation"], "verified");
    }
    // EXPLAIN wraps the packet with its trail.
    auto re = run(a, "EXPLAIN " + ask);
    EXPECT_EQ(re[0]["result"]["result"]["kind"], "packet");
    bool selection = false;
    for (const auto& t : re[0]["result"]["trail"]) selection |= t.get<std::string>().starts_with("selection: recipe aprn.pack/1");
    EXPECT_TRUE(selection);
}

TEST_F(PacketArena, RequestsAreCheckedBeforeAnyWork) {
    query::cql2::Session q(*s_, options());
    const auto code = [&](const std::string& text) {
        const auto r = q.run(text, false);
        return r.outcomes.empty() ? std::string() : r.outcomes.back().code;
    };
    EXPECT_EQ(code(R"(PACKET "salt" mode=lexical)"), "REQUIRED");
    EXPECT_EQ(code(R"(PACKET "salt" budget=0)"), "RANGE");
    EXPECT_EQ(code(R"(PACKET "salt" budget=100 reserve=100)"), "RANGE");
    EXPECT_EQ(code(R"(PACKET "salt" budget=100 facets="a||b")"), "TYPE");
    EXPECT_EQ(code(R"(PACKET "salt" budget=100 facets=" ")"), "TYPE");
    EXPECT_EQ(code(R"(PACKET "salt" budget=100 against="")"), "TYPE");
    std::string many;
    for (int i = 0; i < 33; ++i) many += (i ? "|f" : "f") + std::to_string(i);
    EXPECT_EQ(code(R"(PACKET "salt" budget=100 facets=")" + many + "\""), "RANGE");
    EXPECT_EQ(code(R"(PACKET "salt" budget=100 tokenizer=words)"), "RANGE");
    EXPECT_EQ(code(R"(PACKET "salt" budget=100 depth=0)"), "RANGE");
    EXPECT_EQ(code(R"(PACKET "salt" budget=100 mode=dense)"), "") << "the stub profile's encoder serves the dense channel";
    // A claim may contain the separator.
    EXPECT_EQ(code(R"(PACKET "salt" budget=100 mode=lexical against="a|b")"), "");
}

TEST_F(PacketArena, ALaterTurnKeepsTheUnchangedBlocksAsAStablePrefix) {
    query::cql2::Session q(*s_, options());
    // The same request again: every block is kept, in order, and the whole
    // packet is a reusable prefix.
    auto rec = run(q, std::string(kQuestion) + " budget=2000 AS t1; " + kQuestion + " budget=2000 previous=t1");
    const auto a = rec[0]["result"];
    const auto b = rec[1]["result"];
    EXPECT_TRUE(a["turn"].is_null());
    const auto same = b["turn"];
    ASSERT_FALSE(same.is_null()) << rec[1].dump();
    EXPECT_EQ(same["kept"].size(), a["items"].size());
    EXPECT_TRUE(same["added"].empty() && same["changed"].empty() && same["removed"].empty()) << rec[1].dump();
    EXPECT_EQ(same["suffix_tokens"].get<uint64_t>(), 0u);
    EXPECT_EQ(same["reusable_tokens"].get<uint64_t>(), b["budget"]["used"].get<uint64_t>());
    EXPECT_EQ(same["prefix_tokens"].get<uint64_t>(), b["budget"]["used"].get<uint64_t>());
    EXPECT_EQ(a["segment"].get<std::string>(), b["segment"].get<std::string>());
    // A later question with a new facet: what it shares with t1 leads in
    // t1's order, the rest follows; what it no longer needs is listed.
    rec = run(q, R"(PACKET "where does the salt go" mode=lexical facets="salt water freeze|rivers carry salt" budget=2000 previous=t1)");
    const auto c = rec[0]["result"];
    const auto t = c["turn"];
    ASSERT_FALSE(t["kept"].empty()) << rec[0].dump();
    ASSERT_FALSE(t["added"].empty()) << rec[0].dump();
    std::vector<std::string> before;
    for (const auto& i : a["items"]) before.push_back(i["passage_id"].get<std::string>());
    std::size_t at = 0;
    for (std::size_t i = 0; i < t["kept"].size(); ++i) {
        EXPECT_EQ(c["items"][i]["passage_id"].get<std::string>(), t["kept"][i].get<std::string>()) << "kept blocks lead";
        const auto pos = std::find(before.begin(), before.end(), t["kept"][i].get<std::string>());
        ASSERT_NE(pos, before.end());
        EXPECT_GE(static_cast<std::size_t>(pos - before.begin()), at) << "in t1's order";
        at = static_cast<std::size_t>(pos - before.begin());
    }
    for (std::size_t i = t["kept"].size(); i < c["items"].size(); ++i) {
        const auto k = c["items"][i]["passage_id"].get<std::string>();
        EXPECT_EQ(std::find(before.begin(), before.end(), k), before.end()) << "only new blocks follow";
    }
    EXPECT_EQ(t["kept"].size() + t["removed"].size() + t["changed"].size(), before.size());
    EXPECT_LE(t["reusable_tokens"].get<uint64_t>(), t["prefix_tokens"].get<uint64_t>());
    EXPECT_GT(t["suffix_tokens"].get<uint64_t>(), 0u);
    // The same request without previous= selects the same passages.
    rec = run(q, R"(PACKET "where does the salt go" mode=lexical facets="salt water freeze|rivers carry salt" budget=2000)");
    std::set<std::string> plain, turned;
    for (const auto& i : rec[0]["result"]["items"]) plain.insert(i["passage_id"].get<std::string>());
    for (const auto& i : c["items"]) turned.insert(i["passage_id"].get<std::string>());
    EXPECT_EQ(plain, turned) << "previous= orders the selection, it does not change it";
    EXPECT_EQ(rec[0]["result"]["budget"]["used"].get<uint64_t>(), c["budget"]["used"].get<uint64_t>());
    // Another tokenizer: nothing is reusable, and it says so.
    rec = run(q, std::string(kQuestion) + " budget=2000 tokenizer=bytes previous=t1");
    EXPECT_FALSE(rec[0]["result"]["turn"]["same_tokenizer"].get<bool>());
    EXPECT_EQ(rec[0]["result"]["turn"]["reusable_tokens"].get<uint64_t>(), 0u);
    EXPECT_NE(rec[0].dump().find("PREVIOUS_TOKENIZER"), std::string::npos);
    // Another branch: reused by bytes only, warned.
    rec = run(q, std::string("FORK f FROM base; USE f; ") + kQuestion + " budget=2000 previous=t1");
    EXPECT_FALSE(rec[2]["result"]["turn"]["same_branch"].get<bool>());
    EXPECT_NE(rec[2].dump().find("PREVIOUS_SCOPE"), std::string::npos);
    // previous= names a packet.
    for (const auto* bad : {"PACKET \"q\" budget=100 previous=nope", "STATS AS st; PACKET \"q\" budget=100 previous=st"}) {
        const auto r = q.run(bad, true);
        EXPECT_EQ(r.outcomes.back().status, "ERROR") << bad << ": " << r.outcomes.back().json;
    }
}

TEST_F(PacketArena, AChangedBlockLeavesThePrefixAndADroppedOneIsListed) {
    const std::string ice = key_of(1);
    query::cql2::Session q(*s_, options());
    const std::string ask = R"(PACKET "sea ice salt brine fresh lakes freeze" mode=lexical budget=4000)";
    auto rec = run(q, ask + " AS t1");
    const auto first = rec[0]["result"];
    std::vector<std::string> before;
    for (const auto& i : first["items"]) before.push_back(i["passage_id"].get<std::string>());
    ASSERT_NE(std::find(before.begin(), before.end(), ice), before.end()) << rec[0].dump();
    // The ice source changes: its block now says stale, so it is no longer
    // the bytes t1 carried. It is changed, not kept and not added.
    std::ofstream(docs_[1].path()) << "Sea ice was edited after ingestion.";
    rec = run(q, ask + " previous=t1");
    const auto r = rec[0]["result"];
    const auto t = r["turn"];
    ASSERT_EQ(t["changed"].size(), 1u) << rec[0].dump();
    EXPECT_EQ(t["changed"][0].get<std::string>(), ice);
    EXPECT_TRUE(t["added"].empty()) << rec[0].dump();
    EXPECT_TRUE(t["removed"].empty());
    EXPECT_EQ(t["kept"].size(), before.size() - 1);
    EXPECT_EQ(r["items"][t["kept"].size()]["passage_id"].get<std::string>(), ice) << "the changed block follows";
    // What a cache can reuse stops where the segments first differ.
    const auto sa = first["segment"].get<std::string>(), sb = r["segment"].get<std::string>();
    std::size_t common = 0;
    while (common < sa.size() && common < sb.size() && sa[common] == sb[common]) ++common;
    EXPECT_LE(t["reusable_tokens"].get<uint64_t>() * 3, common + 2) << rec[0].dump();
    if (before.front() == ice) { EXPECT_EQ(t["reusable_tokens"].get<uint64_t>(), 0u); }
    // A narrower question keeps little of t1: the rest is listed as removed.
    rec = run(q, R"(PACKET "volcanic vents ocean floor" mode=lexical facets="volcanic vents" budget=60 previous=t1)");
    const auto n = rec[0]["result"]["turn"];
    ASSERT_FALSE(n["removed"].empty()) << rec[0].dump();
    EXPECT_EQ(n["kept"].size() + n["changed"].size() + n["removed"].size(), before.size()) << rec[0].dump();
    for (const auto& k : n["removed"])
        EXPECT_NE(std::find(before.begin(), before.end(), k.get<std::string>()), before.end());
}

TEST_F(PacketArena, ALoggedPacketRecordsWhatItShowedAndTheHostRecordsWhatFollowed) {
    const auto log_path = systems::ExposureLog::path_for(arena_file_.path());
    std::filesystem::remove(log_path);
    // Without a log, nothing is recorded.
    {
        query::cql2::Session q(*s_, options());
        const auto rec = run(q, std::string(kQuestion) + " budget=2000");
        EXPECT_TRUE(rec[0]["result"]["exposure"].is_null());
        EXPECT_FALSE(std::filesystem::exists(log_path));
    }
    auto o = options();
    o.exposure_log = arena_file_.path();
    query::cql2::Session q(*s_, o);
    const auto rec = run(q, std::string(kQuestion) + R"( budget=2000 task="t-7")");
    const auto r = rec[0]["result"];
    const auto id = r["exposure"].get<std::string>();
    EXPECT_TRUE(id.starts_with("exposure:")) << rec[0].dump();
    auto log = systems::ExposureLog::load(arena_file_.path());
    ASSERT_TRUE(log.has_value()) << log.error();
    ASSERT_EQ(log->shown().size(), 1u);
    const auto& s = log->shown()[0];
    EXPECT_EQ(s.id, id);
    EXPECT_EQ(s.task, "t-7");
    EXPECT_EQ(s.replay, r["replay"].get<std::string>());
    EXPECT_EQ(s.fingerprint, r["fingerprint"].get<std::string>());
    EXPECT_EQ(s.operation, rec[0]["operation_id"].get<std::string>());
    ASSERT_EQ(s.items.size(), r["items"].size());
    for (std::size_t i = 0; i < s.items.size(); ++i) {
        EXPECT_EQ(s.items[i].passage, r["items"][i]["passage_id"].get<std::string>()) << "in the order shown";
        EXPECT_EQ(s.items[i].position, i);
        EXPECT_EQ(s.items[i].role, r["items"][i]["role"].get<std::string>());
    }
    ASSERT_EQ(s.skipped.size(), r["omissions"].size()) << "the alternatives not shown";
    // Each showing is its own record.
    const auto rec2 = run(q, std::string(kQuestion) + R"( budget=2000 task="t-7")");
    EXPECT_NE(rec2[0]["result"]["exposure"].get<std::string>(), id);
    // The host records an outcome through the CLI, and forgets the task.
    const auto& [code, out] = test::run_aprn("exposure " + arena_file_.string() + " record " + id +
                                             " --action used --result pass --passage " + s.items[0].passage +
                                             " --task-version v3");
    if (code == -1) GTEST_SKIP() << "no aprn binary";
    EXPECT_EQ(code, 0) << out;
    const auto& [bad, why] = test::run_aprn("exposure " + arena_file_.string() + " record " + id +
                                            " --action used --result pass --passage passage:" + std::string(64, '0'));
    EXPECT_EQ(bad, 1) << "a passage the showing never had";
    const auto& [rc, report] = test::run_aprn("exposure " + arena_file_.string() + " report --json");
    EXPECT_EQ(rc, 0);
    const auto rep = confy::Value::parse(report);
    EXPECT_EQ(rep["showings"].get<uint64_t>(), 2u);
    EXPECT_EQ(rep["outcomes"].get<uint64_t>(), 1u);
    const auto& [fc, forgot] = test::run_aprn("exposure " + arena_file_.string() + " forget --task t-7");
    EXPECT_EQ(fc, 0) << forgot;
    log = systems::ExposureLog::load(arena_file_.path());
    EXPECT_TRUE(log->shown().empty() && log->outcomes().empty());
    std::filesystem::remove(log_path);
}

TEST_F(PacketArena, EachRequestedTokenizerReportsItsCostAndThePacketItWouldChoose) {
    // Spec Part 18, routing: "The adapter returns packet differences and
    // token costs for each requested tokenizer." Each cost entry is the
    // packet that tokenizer chooses under the same cap, compared with the
    // primary one.
    query::cql2::Session q(*s_, options());
    const auto items = [](const confy::Value& r) {
        std::set<std::string> out;
        for (const auto& i : r["items"]) out.insert(i["passage_id"].get<std::string>());
        return out;
    };
    bool differed = false, unfit = false;
    for (const uint64_t budget : std::initializer_list<uint64_t>{20, 64, 90, 130, 200, 333, 600, 2000}) {
        const std::string head = std::string(kQuestion) + " budget=" + std::to_string(budget);
        const auto rec = run(q, head + R"( tokenizer=estimate tokenizers="estimate,bytes")");
        const auto& r = rec[0]["result"];
        ASSERT_EQ(r["costs"].size(), 2u);
        const auto& same = r["costs"][0];
        const auto& bytes = r["costs"][1];
        EXPECT_EQ(same["tokenizer"].get<std::string>(), "estimate");
        EXPECT_TRUE(same["entered"].empty() && same["dropped"].empty()) << budget;
        EXPECT_EQ(same["segment_tokens"], r["budget"]["used"]);
        EXPECT_EQ(same["primary_tokens"], r["budget"]["used"]);
        EXPECT_TRUE(same["primary_fits"].get<bool>());
        // The bytes entry is the packet tokenizer=bytes builds.
        const auto direct = run(q, head + " tokenizer=bytes")[0]["result"];
        EXPECT_EQ(bytes["tokenizer"].get<std::string>(), "bytes");
        EXPECT_EQ(bytes["segment_tokens"], direct["budget"]["used"]) << budget;
        EXPECT_EQ(bytes["larger_budget"], direct["larger_budget"]) << budget;
        EXPECT_EQ(bytes["status"].get<std::string>() == "PARTIAL", !direct["larger_budget"].is_null());
        EXPECT_EQ(bytes["items"].get<uint64_t>(), direct["items"].size());
        const auto mine = items(r), theirs = items(direct);
        std::set<std::string> entered, dropped;
        for (const auto& k : theirs)
            if (!mine.count(k)) entered.insert(k);
        for (const auto& k : mine)
            if (!theirs.count(k)) dropped.insert(k);
        std::set<std::string> e, d;
        for (const auto& k : bytes["entered"]) e.insert(k.get<std::string>());
        for (const auto& k : bytes["dropped"]) d.insert(k.get<std::string>());
        EXPECT_EQ(e, entered) << budget;
        EXPECT_EQ(d, dropped) << budget;
        // What the estimated packet would cost counted in bytes.
        const uint64_t segment_bytes = r["segment"].get<std::string>().size();
        EXPECT_EQ(bytes["primary_tokens"].get<uint64_t>(), segment_bytes);
        EXPECT_EQ(bytes["primary_fits"].get<bool>(), segment_bytes <= budget);
        differed = differed || !entered.empty() || !dropped.empty();
        unfit = unfit || !bytes["primary_fits"].get<bool>();
    }
    EXPECT_TRUE(differed) << "some budget packs differently in bytes";
    EXPECT_TRUE(unfit) << "some estimated packet overruns the cap in bytes";

    // Without the option there are no costs; an unknown tokenizer is refused.
    EXPECT_TRUE(run(q, std::string(kQuestion) + " budget=200")[0]["result"]["costs"].is_null());
    const auto bad = q.run(std::string(kQuestion) + R"( budget=200 tokenizers="bpe")", false);
    EXPECT_EQ(bad.outcomes.back().code, "RANGE");
}
