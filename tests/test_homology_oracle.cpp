// Spec Part 12, verification: "Compare interval multisets against Ripser.py
// on complete Euclidean fixtures and GUDHI on matched finite complexes.
// Match within 1e-6 + 1e-5 x |reference| after agreeing on precision and
// zero-bar filtering. Compare counts and censoring before comparing floats.
// A full line must have zero positive H1 bars. A bounded line must return a
// valid completed prefix or refuse. Shuffling IDs must preserve the
// multiset for a fixed point set."
//
// The reference barcodes are in tests/data/homology_oracle.json, written by
// scripts/homology_oracle.py with the oracle versions it ran (and checked
// against them by its --check).
#include "apeiron/systems/PersistentHomology.hpp"

#include <confy/Value.hpp>
#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <numeric>
#include <optional>
#include <random>
#include <sstream>
#include <string>
#include <vector>

namespace {

namespace sys = apeiron::systems;

struct Bar {
    int dim = 0;
    double birth = 0;
    std::optional<double> death;  // none: essential, or alive at the radius
};

struct Fixture {
    std::string name;
    std::optional<double> radius;
    std::vector<std::vector<double>> points;
    std::optional<std::vector<Bar>> ripser;
    std::vector<Bar> gudhi;
};

std::vector<Bar> read_bars(const confy::Value& v) {
    std::vector<Bar> out;
    for (const auto& b : v)
        out.push_back({static_cast<int>(b["dim"].get<int64_t>()), b["birth"].get<double>(),
                       b["death"].is_null() ? std::nullopt : std::optional<double>(b["death"].get<double>())});
    return out;
}

const std::vector<Fixture>& fixtures() {
    static const std::vector<Fixture> all = [] {
        std::ifstream in(std::filesystem::path(APEIRON_SOURCE_DIR) / "tests/data/homology_oracle.json");
        std::stringstream ss;
        ss << in.rdbuf();
        const auto doc = confy::Value::parse(ss.str());
        std::vector<Fixture> out;
        for (const auto& f : doc["fixtures"]) {
            Fixture fx;
            fx.name = f["name"].get<std::string>();
            if (!f["radius"].is_null()) fx.radius = f["radius"].get<double>();
            for (const auto& p : f["points"]) {
                std::vector<double> pt;
                for (const auto& c : p) pt.push_back(c.get<double>());
                fx.points.push_back(std::move(pt));
            }
            if (f.contains("ripser")) fx.ripser = read_bars(f["ripser"]);
            fx.gudhi = read_bars(f["gudhi"]);
            out.push_back(std::move(fx));
        }
        return out;
    }();
    return all;
}

// The same operations as the script: differences, squares and a
// left-to-right sum in double, the square root, then float.
float distance(const std::vector<double>& a, const std::vector<double>& b) {
    double acc = 0.0;
    for (std::size_t k = 0; k < a.size(); ++k) {
        const double t = a[k] - b[k];
        acc += t * t;
    }
    return static_cast<float>(std::sqrt(acc));
}

sys::PersistenceReport run(const Fixture& f, const std::vector<uint32_t>& order, uint32_t max_triangles = 1000000,
                           std::optional<double> radius = std::nullopt) {
    sys::HomologyConfig cfg;
    cfg.max_dimension = 1;
    cfg.max_triangles = max_triangles;
    if (radius) cfg.max_threshold = static_cast<float>(*radius);
    return sys::compute_persistence_report(
        [&](uint32_t i, uint32_t j) { return distance(f.points[order[i]], f.points[order[j]]); },
        static_cast<uint32_t>(f.points.size()), cfg);
}

std::vector<uint32_t> identity(std::size_t n) {
    std::vector<uint32_t> v(n);
    std::iota(v.begin(), v.end(), 0u);
    return v;
}

// The engine's bars with the same zero-length filter as the script.
std::vector<Bar> engine_bars(const sys::PersistenceReport& r) {
    std::vector<Bar> out;
    for (const auto& iv : r.intervals) {
        if (iv.dimension > 1) continue;
        const bool alive = !std::isfinite(iv.death);
        if (!alive && iv.death <= iv.birth) continue;
        out.push_back({iv.dimension, std::max(0.0, static_cast<double>(iv.birth)),
                       alive ? std::nullopt : std::optional<double>(iv.death)});
    }
    return out;
}

bool close(double got, double ref) { return std::abs(got - ref) <= 1e-6 + 1e-5 * std::abs(ref); }

// Counts and censoring first, then the values, per dimension.
void expect_same(const std::vector<Bar>& got, const std::vector<Bar>& ref, const std::string& what) {
    for (int dim = 0; dim <= 1; ++dim) {
        std::vector<Bar> g, r;
        for (const auto& b : got)
            if (b.dim == dim) g.push_back(b);
        for (const auto& b : ref)
            if (b.dim == dim) r.push_back(b);
        const auto alive = [](const std::vector<Bar>& v) {
            return std::count_if(v.begin(), v.end(), [](const Bar& b) { return !b.death; });
        };
        ASSERT_EQ(g.size(), r.size()) << what << " H" << dim << ": bar count";
        ASSERT_EQ(alive(g), alive(r)) << what << " H" << dim << ": unbounded bars";
        const auto order = [](const Bar& a, const Bar& b) {
            const double da = a.death.value_or(INFINITY), db = b.death.value_or(INFINITY);
            return da != db ? da < db : a.birth < b.birth;
        };
        std::sort(g.begin(), g.end(), order);
        std::sort(r.begin(), r.end(), order);
        for (std::size_t i = 0; i < g.size(); ++i) {
            EXPECT_TRUE(close(g[i].birth, r[i].birth)) << what << " H" << dim << " bar " << i << " birth "
                                                        << g[i].birth << " vs " << r[i].birth;
            if (g[i].death && r[i].death) {
                EXPECT_TRUE(close(*g[i].death, *r[i].death)) << what << " H" << dim << " bar " << i << " death "
                                                              << *g[i].death << " vs " << *r[i].death;
            }
        }
    }
}

}  // namespace

TEST(HomologyOracle, TheFixturesAreThere) {
    ASSERT_EQ(fixtures().size(), 7u);
    std::size_t full = 0, bounded = 0;
    for (const auto& f : fixtures()) (f.radius ? bounded : full) += 1;
    EXPECT_EQ(full, 5u);
    EXPECT_EQ(bounded, 2u);
}

TEST(HomologyOracle, CompleteEuclideanFixturesMatchRipserAndGudhi) {
    for (const auto& f : fixtures()) {
        if (f.radius) continue;
        const auto r = run(f, identity(f.points.size()));
        ASSERT_EQ(r.status, sys::HomologyStatus::Complete) << f.name;
        const auto got = engine_bars(r);
        ASSERT_TRUE(f.ripser.has_value()) << f.name;
        expect_same(got, *f.ripser, f.name + " vs Ripser.py");
        expect_same(got, f.gudhi, f.name + " vs GUDHI");
    }
}

TEST(HomologyOracle, MatchedFiniteComplexesMatchGudhi) {
    // GUDHI's Rips complex truncated at the radius; the engine's bars alive
    // there are censored, as GUDHI's are infinite.
    for (const auto& f : fixtures()) {
        if (!f.radius) continue;
        const auto r = run(f, identity(f.points.size()), 1000000, f.radius);
        ASSERT_EQ(r.status, sys::HomologyStatus::Complete) << f.name;
        expect_same(engine_bars(r), f.gudhi, f.name + " vs GUDHI at " + std::to_string(*f.radius));
    }
}

TEST(HomologyOracle, AFullLineHasNoPositiveH1Bar) {
    for (const auto& f : fixtures()) {
        if (f.name.rfind("line120", 0) != 0) continue;
        const auto bars = engine_bars(run(f, identity(f.points.size())));
        EXPECT_EQ(std::count_if(bars.begin(), bars.end(), [](const Bar& b) { return b.dim == 1; }), 0) << f.name;
    }
}

TEST(HomologyOracle, ABoundedLineReturnsACompletedPrefixOrRefuses) {
    // Under the default triangle cap the full line's 280,840 triangles do
    // not fit: H1 is refused with the radius that fits, and that radius is
    // a valid completed prefix (Ripser.py's bars seen through it).
    // The point clouds under a small cap are refused lower, where bars are
    // still alive and later ones not yet born.
    bool clipped = false;
    for (const auto& f : fixtures()) {
        const bool line = f.name.rfind("line120", 0) == 0;
        if (!line && (f.radius || f.points.size() < 30)) continue;
        const uint32_t cap = line ? sys::HomologyConfig{}.max_triangles : 300u;
        const auto refused = run(f, identity(f.points.size()), cap);
        ASSERT_EQ(refused.status, sys::HomologyStatus::H1Refused) << f.name;
        ASSERT_GT(refused.suggested_radius, 0.0f) << f.name;
        const double radius = refused.suggested_radius;
        const auto prefix = run(f, identity(f.points.size()), cap, radius);
        ASSERT_EQ(prefix.status, sys::HomologyStatus::Complete) << f.name;
        std::vector<Bar> seen;
        for (const auto& b : *f.ripser) {
            if (b.birth > radius) {
                clipped = true;
                continue;
            }
            const bool alive = !b.death || *b.death > radius;
            clipped = clipped || (alive && b.death);
            seen.push_back({b.dim, b.birth, alive ? std::nullopt : b.death});
        }
        expect_same(engine_bars(prefix), seen, f.name + " through " + std::to_string(radius));
    }
    EXPECT_TRUE(clipped) << "some prefix cuts a bar or leaves one unborn";
}

TEST(HomologyOracle, ShufflingIdsPreservesTheMultiset) {
    std::mt19937 rng(11);
    for (const auto& f : fixtures()) {
        if (f.points.size() > 40) continue;  // the lines' triangles are covered above
        const auto base = engine_bars(run(f, identity(f.points.size()), 1000000, f.radius));
        for (int t = 0; t < 3; ++t) {
            auto order = identity(f.points.size());
            std::shuffle(order.begin(), order.end(), rng);
            const auto shuffled = engine_bars(run(f, order, 1000000, f.radius));
            expect_same(shuffled, base, f.name + " shuffled");
        }
    }
}
