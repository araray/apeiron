// tests/test_bundle.cpp — review bundles (spec v1.1 EXP-02), end to end
// through the CLI on the field notes.
#include "apeiron/core/Digest.hpp"
#include "apeiron/query/Cql2Session.hpp"
#include "apeiron/systems/Lineage.hpp"

#include "test_helpers.hpp"

#include <gtest/gtest.h>

#include <confy/Value.hpp>

#include <filesystem>
#include <functional>
#include <fstream>
#include <sstream>
#include <string>
#include <unistd.h>
#include <vector>

namespace fs = std::filesystem;
using apeiron::test::run_aprn;
using Json = confy::Value;

TEST(FilterPasses, IsLazyAndSharedWithTheSearchFilter) {
    using namespace apeiron::query::cql2;
    int asked = 0;
    const FilterRow row{[&] { ++asked; return std::vector<std::string>{"ice", "draft"}; },
                        [&] { ++asked; return std::string("family:x"); },
                        [&] { ++asked; return std::string("/data/notes.txt"); }};
    EXPECT_TRUE(filter_passes(*parse_filter("source:/data"), row));
    EXPECT_EQ(asked, 1);  // only the source was needed
    EXPECT_FALSE(filter_passes(*parse_filter("source:/other"), row));
    EXPECT_FALSE(filter_passes(*parse_filter("-tag:draft"), row));
    EXPECT_TRUE(filter_passes(*parse_filter("tag:ice,source:/data"), row));
    EXPECT_FALSE(filter_passes(*parse_filter("tag:ice,-source:/data/notes"), row));
    const std::string other(64, 'b');
    EXPECT_TRUE(filter_passes(*parse_filter("-family:" + other), row));
    // The family key is the framed digest of the name, as rows report it.
    EXPECT_EQ(family_key("a").rfind("family:", 0), 0u);
    EXPECT_EQ(family_key("a").size(), 7u + 64u);
    EXPECT_NE(family_key("a"), family_key("b"));
}

#ifndef _WIN32
namespace {

const fs::path kRoot = APEIRON_SOURCE_DIR;

struct Scratch {
    fs::path p;
    Scratch() {
        static int n = 0;
        p = fs::temp_directory_path() / ("aprn-bundle-" + std::to_string(::getpid()) + "-" + std::to_string(++n));
        fs::remove_all(p);
        fs::create_directories(p);
    }
    ~Scratch() {
        std::error_code ec;
        fs::remove_all(p, ec);
    }
};

std::string slurp(const fs::path& p) {
    std::ifstream in(p, std::ios::binary);
    std::ostringstream ss;
    ss << in.rdbuf();
    return ss.str();
}

std::vector<Json> lines_of(const fs::path& p) {
    std::vector<Json> out;
    std::istringstream in(slurp(p));
    for (std::string l; std::getline(in, l);) out.push_back(Json::parse(l));
    return out;
}

std::string sha(std::string_view s) { return apeiron::core::to_hex(apeiron::core::Sha256::of(s)); }

const std::string kEncoder = "--embed-cmd \"python3 " + (kRoot / "docs/examples/terms.py").string() + "\"";

/// Ingest `input` with the field notes configuration into `arena`.
bool ingest(const fs::path& input, const fs::path& arena) {
    return run_aprn("ingest \"" + input.string() + "\" -o \"" + arena.string() + "\" --config \"" +
                    (kRoot / "docs/examples/fieldnotes.toml").string() + "\" " + kEncoder)
               .first == 0;
}

}  // namespace

TEST(Bundle, AReviewBundleHoldsTheWitnessesARecipeAndOnlySharedText) {
    if (apeiron::test::aprn_binary_path().empty() || std::system("python3 -c '' 2>/dev/null") != 0)
        GTEST_SKIP() << "needs the aprn CLI and python3";
    Scratch d;
    const fs::path arena = d.p / "notes.aprn";
    ASSERT_TRUE(ingest(kRoot / "docs/examples/fieldnotes.jsonl", arena));
    // An experiment: one applied prediction and one excluded passage, saved.
    {
        std::ofstream(d.p / "exp.cql") << "PREDICT method=ch3_l2_v1 max=10 AS bridges; FORK rain FROM base; USE rain; "
                                          "APPLY bridges max=1; EXCLUDE PASSAGE \"3\"; SAVE rain AS \"rain.json\"";
    }
    fs::create_directories(d.p / "saves");
    const auto [rc, out] = run_aprn("cql --dialect 2 -f \"" + arena.string() + "\" --script \"" +
                                    (d.p / "exp.cql").string() + "\" --output-dir \"" + (d.p / "saves").string() + "\"");
    ASSERT_EQ(rc, 0) << out;
    const fs::path record = d.p / "saves/rain.json";
    ASSERT_TRUE(fs::exists(record));
    const std::string a = "-f \"" + arena.string() + "\" --experiment \"" + record.string() + "\" ";

    // Keys only: every witness, with its citation, and no text.
    ASSERT_EQ(run_aprn("bundle " + a + "--out \"" + (d.p / "keys").string() + "\"").first, 0);
    const auto m = Json::parse(slurp(d.p / "keys/bundle.json"));
    EXPECT_EQ(m["schema"].get<std::string>(), "aprn.bundle/1");
    EXPECT_EQ(m["experiment"]["digest"].get<std::string>(), "sha256:" + sha(slurp(record)));
    EXPECT_EQ(slurp(d.p / "keys/experiment.json"), slurp(record));
    EXPECT_EQ(m["experiment"]["operations"].get<uint64_t>(), 2u);
    EXPECT_EQ(m["share"].get<std::string>(), "keys");
    EXPECT_TRUE(m["withhold"].is_null());
    const auto keys = lines_of(d.p / "keys/witnesses.jsonl");
    ASSERT_GE(keys.size(), 3u);  // the linked pair (and its witness path) and the masked passage
    EXPECT_EQ(m["counts"]["witnesses"].get<uint64_t>(), keys.size());
    EXPECT_EQ(m["counts"]["with_text"].get<uint64_t>(), 0u);
    bool masked = false;
    for (const auto& w : keys) {
        EXPECT_FALSE(w.contains("text"));
        EXPECT_EQ(w["citation"].get<std::string>(), "verified");
        // The passage key is recomputed from the citation: stream, interval, text digest.
        const auto key = apeiron::systems::passage_key(w["source"]["sha256"].get<std::string>(),
                                                       w["interval"]["begin"].get<uint64_t>(),
                                                       w["interval"]["end"].get<uint64_t>(),
                                                       w["text_sha256"].get<std::string>());
        EXPECT_EQ(w["passage"].get<std::string>(), "passage:" + key);
        EXPECT_NE(w["source"]["label"].get<std::string>().find("fieldnotes.jsonl"), std::string::npos);
        EXPECT_EQ(w["family"].get<std::string>().rfind("family:", 0), 0u);
        for (const auto& r : w["roles"]) masked = masked || r.get<std::string>() == "masked";
    }
    EXPECT_TRUE(masked);

    // Text, with the first witness's family withheld: it keeps its key and digest only.
    const std::string fam = keys[0]["family"].get<std::string>();
    ASSERT_EQ(run_aprn("bundle " + a + "--share text --withhold family:" + fam.substr(7) + " --out \"" +
                       (d.p / "text").string() + "\"")
                  .first,
              0);
    const auto mt = Json::parse(slurp(d.p / "text/bundle.json"));
    EXPECT_EQ(mt["share"].get<std::string>(), "text");
    EXPECT_EQ(mt["withhold"]["terms"].get<std::string>(), fam);
    const auto text = lines_of(d.p / "text/witnesses.jsonl");
    ASSERT_EQ(text.size(), keys.size());
    std::size_t held = 0, shown = 0;
    for (const auto& w : text) {
        const bool same = w["family"].get<std::string>() == fam;
        EXPECT_EQ(w["withheld"].get<bool>(), same);
        EXPECT_EQ(w.contains("text"), !same);
        if (w.contains("text")) {
            EXPECT_EQ(sha(w["text"].get<std::string>()), w["text_sha256"].get<std::string>());
            ++shown;
        } else {
            ++held;
        }
    }
    EXPECT_GE(held, 1u);
    EXPECT_GE(shown, 1u);
    EXPECT_EQ(mt["counts"]["withheld"].get<uint64_t>(), held);
    EXPECT_EQ(mt["counts"]["with_text"].get<uint64_t>(), shown);

    // Verification: alone, then replayed on the arena.
    auto [vr, vo] = run_aprn("bundle --verify \"" + (d.p / "text").string() + "\"");
    EXPECT_EQ(vr, 0) << vo;
    EXPECT_NE(vo.find("intact, not replayed"), std::string::npos) << vo;
    std::tie(vr, vo) = run_aprn("bundle --verify \"" + (d.p / "text").string() + "\" -f \"" + arena.string() + "\"");
    EXPECT_EQ(vr, 0) << vo;
    EXPECT_NE(vo.find("intact, replayed"), std::string::npos) << vo;

    // A changed witness text breaks its file digest.
    fs::copy(d.p / "text", d.p / "tampered", fs::copy_options::recursive);
    {
        std::string body = slurp(d.p / "tampered/witnesses.jsonl");
        const auto at = body.find("\"text\":\"") + 8;
        body[at] = body[at] == 'X' ? 'Y' : 'X';
        std::ofstream(d.p / "tampered/witnesses.jsonl", std::ios::trunc) << body;
    }
    std::tie(vr, vo) = run_aprn("bundle --verify \"" + (d.p / "tampered").string() + "\"");
    EXPECT_EQ(vr, 1);
    EXPECT_NE(vo.find("witnesses.jsonl does not match its digest"), std::string::npos) << vo;
    // Edits that keep every file digest consistent are still caught: a
    // withheld witness given its text, counts that disagree, a different
    // head, a dropped witness, a text digest the arena does not have.
    const auto doctor = [&](const std::string& name, const std::function<void(Json&, std::vector<Json>&)>& edit) {
        const fs::path dst = d.p / name;
        fs::copy(d.p / "text", dst, fs::copy_options::recursive);
        auto man = Json::parse(slurp(dst / "bundle.json"));
        auto ws = lines_of(dst / "witnesses.jsonl");
        edit(man, ws);
        std::string body;
        for (const auto& w : ws) body += w.dump() + "\n";
        std::ofstream(dst / "witnesses.jsonl", std::ios::trunc) << body;
        man["files"]["witnesses.jsonl"] = Json("sha256:" + sha(body));
        std::ofstream(dst / "bundle.json", std::ios::trunc) << man.dump() << "\n";
        return run_aprn("bundle --verify \"" + dst.string() + "\" -f \"" + arena.string() + "\"");
    };
    const auto expect_problem = [](const std::pair<int, std::string>& r, const std::string& what) {
        EXPECT_EQ(r.first, 1) << what;
        EXPECT_NE(r.second.find(what), std::string::npos) << r.second;
    };
    std::size_t held_at = 0;
    while (!text[held_at]["withheld"].get<bool>()) ++held_at;
    expect_problem(doctor("leak", [&](Json&, std::vector<Json>& ws) { ws[held_at]["text"] = Json(std::string("x")); }),
                   "is withheld but carries text");
    expect_problem(doctor("counts", [](Json& man, std::vector<Json>&) { man["counts"]["withheld"] = Json(uint64_t{0}); }),
                   "the counts in bundle.json do not match");
    expect_problem(doctor("head", [](Json& man, std::vector<Json>&) {
                       man["experiment"]["head"] = Json(std::string("snapshot:") + std::string(64, '0'));
                   }),
                   "the replay reaches head");
    expect_problem(doctor("dropped", [](Json& man, std::vector<Json>& ws) {
                       const bool had_text = ws.back().contains("text");
                       const bool was_held = ws.back()["withheld"].get<bool>();
                       ws.pop_back();
                       man["counts"]["witnesses"] = Json(static_cast<uint64_t>(ws.size()));
                       man["counts"]["with_text"] = Json(man["counts"]["with_text"].get<uint64_t>() - (had_text ? 1 : 0));
                       man["counts"]["withheld"] = Json(man["counts"]["withheld"].get<uint64_t>() - (was_held ? 1 : 0));
                   }),
                   "the replay's witnesses differ");
    expect_problem(doctor("digest", [&](Json&, std::vector<Json>& ws) {
                       ws[held_at]["text_sha256"] = Json(std::string(64, 'a'));
                   }),
                   "the arena's text changed since the bundle");

    // A different arena does not replay the record.
    {
        std::ifstream in(kRoot / "docs/examples/fieldnotes.jsonl");
        std::ofstream half(d.p / "half.jsonl");
        std::string l;
        for (int i = 0; i < 6 && std::getline(in, l); ++i) half << l << "\n";
    }
    ASSERT_TRUE(ingest(d.p / "half.jsonl", d.p / "half.aprn"));
    EXPECT_EQ(run_aprn("bundle --verify \"" + (d.p / "text").string() + "\" -f \"" + (d.p / "half.aprn").string() + "\"").first, 1);
    // Usage: the destination exists; a bad withhold term; no experiment.
    EXPECT_EQ(run_aprn("bundle " + a + "--out \"" + (d.p / "keys").string() + "\"").first, 2);
    EXPECT_EQ(run_aprn("bundle " + a + "--withhold color:red --out \"" + (d.p / "x").string() + "\"").first, 2);
    EXPECT_EQ(run_aprn("bundle -f \"" + arena.string() + "\" --out \"" + (d.p / "y").string() + "\"").first, 2);
    EXPECT_FALSE(fs::exists(d.p / "x"));
}
#endif
