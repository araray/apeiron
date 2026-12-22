// Golden requests through the typed-result C ABI (API-01/02, spec "C ABI · additive
// proposal": shared golden requests, schema fixtures for every exported variant).
//
// contracts/golden/README.md defines the arena, the session, the normalization and
// the expected file; Python (ctypes and nanobind) and Rust run the same requests and
// compare against the same file. APRN_GOLDEN_WRITE=1 regenerates the expected file
// and contracts/fixtures/<variant>.json from this run.

#include "apeiron/bindings/apeiron_v2.h"
#include "apeiron/core/SimdVec.hpp"
#include "apeiron/util/Json.hpp"

#include "test_helpers.hpp"

#include <confy/Value.hpp>
#include <gtest/gtest.h>

#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <map>
#include <set>
#include <sstream>
#include <string>
#include <string_view>
#include <sys/wait.h>
#include <unistd.h>
#include <utility>
#include <vector>

namespace {

namespace fs = std::filesystem;

const fs::path kRoot = APEIRON_SOURCE_DIR;
const std::string kEncoder = "python3 docs/examples/terms.py";

struct Scratch {
    fs::path p;
    Scratch() {
        static int serial = 0;
        p = fs::temp_directory_path() /
            ("aprn-golden-" + std::to_string(::getpid()) + "-" + std::to_string(++serial));
        fs::remove_all(p);
        fs::create_directories(p);
    }
    ~Scratch() {
        std::error_code ec;
        fs::remove_all(p, ec);
    }
};

/// The working directory for the duration of a scope.
struct Cwd {
    fs::path old;
    explicit Cwd(const fs::path& to) : old(fs::current_path()) { fs::current_path(to); }
    ~Cwd() {
        std::error_code ec;
        fs::current_path(old, ec);
    }
};

std::vector<std::string> requests() {
    std::ifstream in(kRoot / "contracts/golden/fieldnotes.cql");
    std::vector<std::string> out;
    for (std::string line; std::getline(in, line);)
        if (!line.empty() && line[0] != '#') out.push_back(line);
    return out;
}

bool is_hex(char c) { return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'); }

/// Replace the string value of every `"key":"…"` with `with`.
void blank(std::string& s, const std::string& key, const std::string& with) {
    const std::string pat = "\"" + key + "\":\"";
    for (std::size_t at = s.find(pat); at != std::string::npos; at = s.find(pat, at)) {
        const std::size_t b = at + pat.size();
        std::size_t e = b;
        while (e < s.size() && !(s[e] == '"' && s[e - 1] != '\\')) ++e;
        s.replace(b, e - b, with);
        at = b + with.size();
    }
}

/// The normalization of contracts/golden/README.md, over a whole run.
std::vector<std::string> normalized(const std::vector<std::string>& lines) {
    std::vector<std::string> table;  // digests in order of first appearance
    std::vector<std::string> out;
    for (std::string s : lines) {
        blank(s, "operation_id", "-");
        blank(s, "at", "-");
        // One left-to-right scan, so numbering follows first appearance.
        for (std::size_t at = 0; at < s.size(); ++at) {
            std::size_t b = std::string::npos;
            for (const std::string_view prefix : {"corpus:", "snapshot:", "replay:", "receipt:"})
                if (s.compare(at, prefix.size(), prefix) == 0) b = at + prefix.size();
            if (b == std::string::npos || b + 64 > s.size()) continue;
            bool hex = true;
            for (std::size_t i = b; i < b + 64 && hex; ++i) hex = is_hex(s[i]);
            if (!hex || (b + 64 < s.size() && is_hex(s[b + 64]))) continue;
            const std::string d = s.substr(b, 64);
            std::size_t n = 0;
            while (n < table.size() && table[n] != d) ++n;
            if (n == table.size()) table.push_back(d);
            s.replace(b, 64, "#" + std::to_string(n + 1));
        }
        const std::string head = "at head ";
        for (std::size_t at = s.find(head); at != std::string::npos; at = s.find(head, at + 1)) {
            const std::size_t b = at + head.size();
            std::size_t e = b;
            while (e < s.size() && is_hex(s[e])) ++e;
            if (e - b < 8) continue;
            const std::string p = s.substr(b, e - b);
            for (std::size_t n = 0; n < table.size(); ++n)
                if (table[n].starts_with(p)) {
                    s.replace(b, e - b, "#" + std::to_string(n + 1));
                    break;
                }
        }
        if (s.find("\"kind\":\"saved\"") != std::string::npos || s.find("\"kind\":\"restored\"") != std::string::npos) {
            blank(s, "path", "-");
            blank(s, "digest", "-");
        }
        out.push_back(std::move(s));
    }
    return out;
}

std::string json_of(const aprn_v2_result* r) {
    aprn_v2_bytes b{};
    if (r == nullptr || aprn_v2_result_json(r, &b) != 0) return {};
    return {reinterpret_cast<const char*>(b.data), b.size};
}

struct Run {
    std::vector<int32_t> status;
    std::vector<std::string> raw;
};

/// Ingest the field notes and run the golden requests; nullopt when the CLI or
/// python3 is missing.
std::optional<Run> golden_run(const fs::path& dir, const std::vector<std::string>& qs = requests()) {
    if (apeiron::test::aprn_binary_path().empty() || std::system("python3 -c '' 2>/dev/null") != 0)
        return std::nullopt;
    const Cwd here(kRoot);
    const fs::path arena = dir / "notes.aprn";
    const auto [code, out] = apeiron::test::run_aprn(
        "ingest docs/examples/fieldnotes.jsonl -o \"" + arena.string() +
        "\" --config docs/examples/fieldnotes.toml --embed-cmd \"" + kEncoder + "\"");
    EXPECT_EQ(code, 0) << out;
    if (code != 0) return std::nullopt;
    const fs::path saves = dir / "saves";
    fs::create_directories(saves);
    const std::string options = "{\"output_dir\":" + apeiron::util::json_quote(saves.string()) +
                                ",\"embed_cmd\":" + apeiron::util::json_quote(kEncoder) +
                                ",\"operation_prefix\":\"g\"}";
    aprn_v2_options o{};
    o.struct_size = sizeof o;
    o.abi_major = APRN_V2_ABI_MAJOR;
    o.flags = APRN_V2_FLAG_EXPERIMENTS;
    o.options_json = {reinterpret_cast<const uint8_t*>(options.data()), options.size()};
    const std::string path = arena.string();
    aprn_v2_session* s = nullptr;
    aprn_v2_result* e = nullptr;
    const int32_t st = aprn_v2_open({reinterpret_cast<const uint8_t*>(path.data()), path.size()}, &o, &s, &e);
    EXPECT_EQ(st, 0) << json_of(e);
    aprn_v2_result_release(e);
    if (st != 0) return std::nullopt;
    Run run;
    for (const auto& q : qs) {
        aprn_v2_result* r = nullptr;
        run.status.push_back(aprn_v2_execute(s, {reinterpret_cast<const uint8_t*>(q.data()), q.size()}, nullptr, &r));
        run.raw.push_back(json_of(r));
        aprn_v2_result_release(r);
    }
    aprn_v2_close(s);
    return run;
}

std::string kind_of(const std::string& envelope) {
    return confy::Value::parse(envelope).at("result").at("kind").get<std::string>();
}

/// The variants the result schema's discriminated union names.
std::vector<std::string> schema_variants() {
    std::ifstream in(kRoot / "contracts/result.schema.json");
    const auto schema = confy::Value::parse(in);
    std::vector<std::string> out;
    for (const auto& ref : schema.at("properties").at("result").at("oneOf")) {
        const auto r = ref.at("$ref").get<std::string>();
        out.push_back(r.substr(r.rfind('/') + 1));
    }
    return out;
}

/// check_result.py over these records: true/false, or nullopt when it cannot run.
std::optional<bool> contract_check(const std::vector<std::string>& lines, std::string& why) {
    Scratch dir;
    const auto file = dir.p / "records.jsonl";
    {
        std::ofstream out(file);
        for (const auto& l : lines) out << l << "\n";
    }
    const std::string cmd = "python3 \"" + (kRoot / "scripts/check_result.py").string() + "\" \"" +
                            file.string() + "\" 2>&1";
    FILE* pipe = popen(cmd.c_str(), "r");
    if (!pipe) return std::nullopt;
    char buf[1024];
    std::size_t n = 0;
    while ((n = std::fread(buf, 1, sizeof(buf), pipe)) > 0) why.append(buf, n);
    const int status = pclose(pipe);
    const int code = WIFEXITED(status) ? WEXITSTATUS(status) : -1;
    if (code == 77 || code == 127 || code == -1) return std::nullopt;
    return code == 0;
}

}  // namespace

TEST(Golden, NormalizationNumbersArenaDigestsAndBlanksTheCallsOwnFields) {
    const std::string a(64, 'a'), b(64, 'b');
    const auto n = normalized({
        R"({"operation_id":"g.1","context":{"corpus":"corpus:)" + a + R"(","snapshot":"snapshot:)" + b +
            R"(","at":"2026-12-17T00:00:00Z"},"result":{"trail":["view: branch base at head bbbbbbbbbbbbbbbb, 3 rows"]}})",
        R"({"operation_id":"g.2","result":{"kind":"saved","path":"/tmp/x/r.json","digest":"sha256:)" + a +
            R"(","head":"snapshot:)" + b + R"("}})",
        R"({"result":{"kind":"path","path":"keep","digest":"keep","x":"snapshot:)" + a + R"(f"}})",
        R"({"result":{"kind":"packet","replay":"replay:)" + std::string(64, 'c') + R"(","x":"corpus:)" + a + R"("}})",
        R"({"result":{"kind":"reranked","receipt":{"id":"receipt:)" + std::string(64, 'd') + R"("}}})",
    });
    EXPECT_EQ(n[0], R"({"operation_id":"-","context":{"corpus":"corpus:#1","snapshot":"snapshot:#2","at":"-"},)"
                    R"("result":{"trail":["view: branch base at head #2, 3 rows"]}})");
    EXPECT_EQ(n[1], R"({"operation_id":"-","result":{"kind":"saved","path":"-","digest":"-","head":"snapshot:#2"}})");
    // Only a saved or restored result loses its path and digest; 65 hex digits are not a digest.
    EXPECT_EQ(n[2], R"({"result":{"kind":"path","path":"keep","digest":"keep","x":"snapshot:)" + a + R"(f"}})");
    EXPECT_EQ(n[3], R"({"result":{"kind":"packet","replay":"replay:#3","x":"corpus:#1"}})");
    EXPECT_EQ(n[4], R"({"result":{"kind":"reranked","receipt":{"id":"receipt:#4"}}})");
}

TEST(Golden, TheFieldNotesRequestsGiveTheExpectedRecords) {
    Scratch dir;
    const auto run = golden_run(dir.p);
    if (!run) GTEST_SKIP() << "the aprn CLI or python3 is missing";
    const auto norm = normalized(run->raw);
    std::vector<std::string> got;
    for (std::size_t i = 0; i < norm.size(); ++i) got.push_back(std::to_string(run->status[i]) + " " + norm[i]);
    const fs::path expected_path = kRoot / "contracts/golden/fieldnotes.expected";
    if (const char* w = std::getenv("APRN_GOLDEN_WRITE"); w != nullptr && std::string(w) == "1") {
        std::ofstream out(expected_path, std::ios::trunc);
        for (const auto& l : got) out << l << "\n";
        // One fixture per variant: the first record of that kind, as produced.
        std::set<std::string> written;
        for (const auto& raw : run->raw) {
            const auto k = kind_of(raw);
            if (!written.insert(k).second) continue;
            std::ofstream f(kRoot / "contracts/fixtures" / (k + ".json"), std::ios::trunc);
            f << raw << "\n";
        }
    }
    std::ifstream in(expected_path);
    std::vector<std::string> want;
    for (std::string line; std::getline(in, line);) want.push_back(line);
    ASSERT_EQ(got.size(), want.size());
    for (std::size_t i = 0; i < got.size(); ++i) EXPECT_EQ(got[i], want[i]) << "request " << i + 1;
    // The run itself is a valid stream of records.
    std::string why;
    if (const auto ok = contract_check(run->raw, why)) { EXPECT_TRUE(*ok) << why; }
    // The capabilities name every variant the session produced.
    {
        const Cwd here(kRoot);
        const std::string path = (dir.p / "notes.aprn").string();
        aprn_v2_options o{};
        o.struct_size = sizeof o;
        o.abi_major = APRN_V2_ABI_MAJOR;
        o.flags = APRN_V2_FLAG_EXPERIMENTS;
        const std::string opts = "{\"embed_cmd\":" + apeiron::util::json_quote(kEncoder) +
                                 ",\"output_dir\":" + apeiron::util::json_quote(dir.p.string()) + "}";
        o.options_json = {reinterpret_cast<const uint8_t*>(opts.data()), opts.size()};
        aprn_v2_session* s = nullptr;
        ASSERT_EQ(aprn_v2_open({reinterpret_cast<const uint8_t*>(path.data()), path.size()}, &o, &s, nullptr), 0);
        aprn_v2_result* r = nullptr;
        ASSERT_EQ(aprn_v2_capabilities(s, &r), 0);
        const auto caps = confy::Value::parse(json_of(r));
        aprn_v2_result_release(r);
        aprn_v2_close(s);
        std::set<std::string> declared;
        for (const auto& v : caps.at("variants")) declared.insert(v.get<std::string>());
        for (const auto& raw : run->raw) EXPECT_TRUE(declared.count(kind_of(raw))) << kind_of(raw);
    }
    // Every variant the schema defines is exercised by the requests.
    std::set<std::string> kinds;
    for (const auto& raw : run->raw) kinds.insert(kind_of(raw));
    for (const auto& v : schema_variants()) EXPECT_TRUE(kinds.count(v)) << "no request produces " << v;
}

// Review 6ae6cee §5 P1: with AVX-512 selected, three requests (homology, landmark
// homology and CONSISTENCY's rank-one pair) differed from the file. Every x86 backend
// now sums in one order, so each backend this host can run, forced for the session,
// gives the expected records byte for byte: scores, keys, ranks and all.
TEST(Golden, EveryBackendThisHostRunsGivesTheExpectedRecords) {
    namespace simd = apeiron::core::simd;
    std::ifstream in(kRoot / "contracts/golden/fieldnotes.expected");
    std::vector<std::string> want;
    for (std::string line; std::getline(in, line);) want.push_back(line);
    std::size_t ran = 0;
    for (const char* backend : {"scalar", "avx2", "avx512", "neon"}) {
        if (!simd::detail::backend_compiled(backend) || !simd::detail::backend_supported(backend)) continue;
        ASSERT_TRUE(simd::detail::force_backend_for_tests(backend)) << backend;
        Scratch dir;
        const auto run = golden_run(dir.p);
        simd::detail::force_backend_for_tests("auto");
        if (!run) GTEST_SKIP() << "the aprn CLI or python3 is missing";
        const auto norm = normalized(run->raw);
        ASSERT_EQ(norm.size(), want.size()) << backend;
        for (std::size_t i = 0; i < norm.size(); ++i)
            EXPECT_EQ(std::to_string(run->status[i]) + " " + norm[i], want[i]) << backend << ", request " << i + 1;
        ++ran;
    }
    EXPECT_GE(ran, 1u);
}

TEST(Golden, EveryExportedVariantHasAValidSchemaFixture) {
    const auto variants = schema_variants();
    ASSERT_GE(variants.size(), 17u);
    std::vector<std::string> records;
    std::set<std::string> files;
    for (const auto& entry : fs::directory_iterator(kRoot / "contracts/fixtures"))
        if (entry.path().extension() == ".json") files.insert(entry.path().stem().string());
    for (const auto& v : variants) {
        const fs::path p = kRoot / "contracts/fixtures" / (v + ".json");
        ASSERT_TRUE(fs::exists(p)) << "no fixture for " << v;
        std::ifstream in(p);
        std::string line;
        std::getline(in, line);
        EXPECT_EQ(kind_of(line), v) << p;
        records.push_back(line);
        files.erase(v);
    }
    EXPECT_TRUE(files.empty()) << "a fixture without a variant: " << *files.begin();
    std::string why;
    if (const auto ok = contract_check(records, why)) { EXPECT_TRUE(*ok) << why; }
}

// STR-02: each row of a MAPPER sweep is the cover MAPPER computes with that
// lens and overlap, summarized the same way; the base row is this cover.
TEST(GoldenSweep, EachRowIsTheCoverOfItsSetting) {
    Scratch dir;
    const std::string m = "MAPPER intervals=4 ";
    const auto run = golden_run(dir.p, {m + "overlaps=\"0|0.6\" lenses=\"degree|density\"", m + "overlap=0",
                                        m + "overlap=0.6", m + "lens=density overlap=0", m + "lens=density overlap=0.6",
                                        m});
    if (!run) GTEST_SKIP() << "needs the aprn CLI and python3";
    for (const auto st : run->status) ASSERT_EQ(st, 0);
    const auto sweep = confy::Value::parse(run->raw[0]).at("result");
    const auto summary = [&](std::size_t i) { return confy::Value::parse(run->raw[i]).at("result").at("summary").dump(); };
    const auto& rows = sweep.at("sweep");
    ASSERT_EQ(rows.size(), 4u);
    // Rows run lens by lens, overlap by overlap; none is the base (overlap 0.3).
    const std::size_t from[] = {1, 2, 3, 4};
    for (std::size_t i = 0; i < 4; ++i) {
        EXPECT_FALSE(rows[i].at("base").get<bool>());
        EXPECT_EQ(rows[i].at("summary").dump(), summary(from[i])) << i;
    }
    EXPECT_EQ(sweep.at("summary").dump(), summary(5));
    // The covers differ, so their co-membership with the base is below 1, and
    // at least one sweep setting changes how much is assigned.
    bool differs = false;
    for (const auto& r : rows) {
        const double j = r.at("co_membership_with_base").get<double>();
        EXPECT_GE(j, 0.0);
        EXPECT_LE(j, 1.0);
        differs = differs || j < 1.0;
    }
    EXPECT_TRUE(differs);
    std::string why;
    const auto verdict = contract_check(run->raw, why);
    if (verdict) { EXPECT_TRUE(*verdict) << why; }
}
