// Spec Part 20, "Permanent regression catalog": every fixture T01-T22 is
// split into its clauses, and each clause names the tests that exercise it
// or states the gap. The catalog lives in tests/regression_catalog.json and
// is printed in docs/reference/regressions.md. This test keeps it
// permanent: a named test that is renamed or removed, a fixture or clause
// that loses all its tests without a stated gap, or a page out of step
// with the catalog fails here.
#include <gtest/gtest.h>

#include <confy/Value.hpp>

#include <filesystem>
#include <fstream>
#include <set>
#include <sstream>
#include <string>

namespace fs = std::filesystem;

namespace {

const fs::path kRoot = APEIRON_SOURCE_DIR;

std::string slurp(const fs::path& p) {
    std::ifstream in(p, std::ios::binary);
    std::ostringstream s;
    s << in.rdbuf();
    return s.str();
}

confy::Value catalog() { return confy::Value::parse(slurp(kRoot / "tests/regression_catalog.json")); }

std::set<std::string> registered_gtests() {
    std::set<std::string> out;
    const auto* unit = ::testing::UnitTest::GetInstance();
    for (int i = 0; i < unit->total_test_suite_count(); ++i) {
        const auto* suite = unit->GetTestSuite(i);
        for (int j = 0; j < suite->total_test_count(); ++j)
            out.insert(std::string(suite->name()) + "." + suite->GetTestInfo(j)->name());
    }
    return out;
}

/// True when a file in tests/ declares the GoogleTest `ref`: TEST,
/// TEST_F or TEST_P(Suite, Name), with a parameterized instantiation's
/// Prefix/ and /N stripped.
bool declared_in_sources(std::string ref) {
    if (const auto slash = ref.find('/'); slash != std::string::npos && slash < ref.find('.')) ref.erase(0, slash + 1);
    const auto dot = ref.find('.');
    if (dot == std::string::npos) return false;
    std::string name = ref.substr(dot + 1);
    if (const auto slash = name.find('/'); slash != std::string::npos) name.erase(slash);
    const std::string suite = ref.substr(0, dot);
    for (const auto& e : fs::directory_iterator(kRoot / "tests")) {
        if (e.path().extension() != ".cpp") continue;
        const auto text = slurp(e.path());
        for (const char* macro : {"TEST(", "TEST_F(", "TEST_P("})
            if (text.find(std::string(macro) + suite + ", " + name + ")") != std::string::npos) return true;
    }
    return false;
}

/// Why `ref` does not name an existing test, or empty when it does.
std::string missing(const std::string& ref, const std::set<std::string>& gtests) {
    const auto in_file = [&](const fs::path& dir, const std::string& rest, const std::string& before,
                             const std::string& after) -> std::string {
        const auto sep = rest.find("::");
        if (sep == std::string::npos) return "malformed: " + ref;
        const auto file = dir / rest.substr(0, sep);
        if (!fs::exists(file)) return "no file " + file.string();
        if (slurp(file).find(before + rest.substr(sep + 2) + after) == std::string::npos)
            return "no " + rest.substr(sep + 2) + " in " + file.string();
        return {};
    };
    if (ref.starts_with("py:")) return in_file(kRoot / "bindings/python/tests", ref.substr(3), "def ", "(");
    if (ref.starts_with("rust:")) return in_file(kRoot / "bindings/rust/tests", ref.substr(5), "fn ", "(");
    if (ref.starts_with("ctest:")) {
        const auto name = ref.substr(6);
        const auto cm = slurp(kRoot / "CMakeLists.txt");
        if (cm.find("NAME " + name + " ") == std::string::npos && cm.find("NAME " + name + "\n") == std::string::npos &&
            cm.find("NAME " + name + ")") == std::string::npos)
            return "no ctest " + name;
        return {};
    }
    // Names as --gtest_list_tests prints them, parameterized ones included
    // (Prefix/Suite.Name/N).
    if (gtests.contains(ref)) return {};
    // A test this build leaves out (a TUI-off tree drops the viewer's
    // tests) still has to be declared by a source in tests/.
    if (declared_in_sources(ref)) return {};
    return "no GoogleTest " + ref;
}

}  // namespace

TEST(RegressionCatalog, EveryFixtureIsThereInOrderWithItsContracts) {
    const auto c = catalog();
    const auto& fixtures = c.at("fixtures");
    ASSERT_EQ(fixtures.size(), 22u);
    for (std::size_t i = 0; i < fixtures.size(); ++i) {
        const auto& f = fixtures[i];
        char id[24];
        std::snprintf(id, sizeof id, "T%02zu", i + 1);
        EXPECT_EQ(f.at("id").get<std::string>(), id);
        EXPECT_FALSE(f.at("assertion").get<std::string>().empty()) << id;
        EXPECT_FALSE(f.at("contracts").empty()) << id;
        ASSERT_FALSE(f.at("clauses").empty()) << id;
        for (const auto& cl : f.at("clauses")) {
            const bool tested = !cl.at("tests").empty();
            const bool gap = cl.contains("gap") && cl.at("gap").is_string() && !cl.at("gap").get<std::string>().empty();
            EXPECT_TRUE(tested || gap) << id << ": \"" << cl.at("clause").get<std::string>()
                                       << "\" names no test and states no gap";
            // A limit qualifies covered clauses; an uncovered one is a gap.
            if (cl.contains("limit") && cl.at("limit").is_string()) {
                EXPECT_TRUE(tested && !gap) << id << ": a limit belongs to a covered clause";
            }
        }
    }
}

TEST(RegressionCatalog, EveryNamedTestExists) {
    const auto gtests = registered_gtests();
    ASSERT_GT(gtests.size(), 1000u);
    const auto cat = catalog();  // bound: a temporary's member dies before the loop body
    ASSERT_EQ(cat.at("fixtures").size(), 22u);
    for (const auto& f : cat.at("fixtures"))
        for (const auto& cl : f.at("clauses"))
            for (const auto& t : cl.at("tests")) {
                const auto why = missing(t.get<std::string>(), gtests);
                EXPECT_TRUE(why.empty()) << f.at("id").get<std::string>() << " \"" << cl.at("clause").get<std::string>()
                                         << "\": " << why;
            }
}

TEST(RegressionCatalog, TheReferencePagePrintsTheCatalog) {
    // docs/reference/regressions.md is generated from the catalog by
    // scripts/regression_catalog.py; regenerate it after editing either.
    const auto page = slurp(kRoot / "docs/reference/regressions.md");
    const auto cat = catalog();
    ASSERT_EQ(cat.at("fixtures").size(), 22u);
    for (const auto& f : cat.at("fixtures")) {
        const auto id = f.at("id").get<std::string>();
        EXPECT_NE(page.find("## " + id), std::string::npos) << id;
        for (const auto& cl : f.at("clauses")) {
            EXPECT_NE(page.find(cl.at("clause").get<std::string>()), std::string::npos) << id;
            for (const auto& t : cl.at("tests")) EXPECT_NE(page.find(t.get<std::string>()), std::string::npos) << id;
            for (const char* note : {"gap", "limit"})
                if (cl.contains(note) && cl.at(note).is_string()) {
                    EXPECT_NE(page.find(cl.at(note).get<std::string>()), std::string::npos) << id;
                }
        }
    }
}

TEST(RegressionCatalog, AMissingTestIsCaught) {
    const auto gtests = registered_gtests();
    EXPECT_TRUE(missing("RegressionCatalog.AMissingTestIsCaught", gtests).empty());
    // Declared in a source though not registered here (as in a build that
    // leaves the file out).
    EXPECT_TRUE(missing("RegressionCatalog.AMissingTestIsCaught", {}).empty());
    EXPECT_FALSE(missing("RegressionCatalog.NoSuchTest", {}).empty());
    EXPECT_FALSE(missing("RegressionCatalog.NoSuchTest", gtests).empty());
    EXPECT_FALSE(missing("py:test_nope.py::test_x", gtests).empty());
    EXPECT_FALSE(missing("rust:golden.rs::no_such_fn", gtests).empty());
    EXPECT_FALSE(missing("ctest:no_such_ctest", gtests).empty());
    EXPECT_TRUE(missing("ctest:c_abi_v2_layout", gtests).empty());
}
