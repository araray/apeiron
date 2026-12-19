// tests/test_plugins.cpp
// ============================================================================
// Apeiron — Plugin Architecture Tests (T2-16)
// ============================================================================
//
// Coverage:
//   (a) Registry unit tests through in-process registration via the SAME
//       C-ABI entry protocol the dlopen path uses (no dlopen needed).
//   (b) A real dlopen roundtrip loading the built sentiment plugin from
//       the plugins build directory (skipped with a message when the
//       library was not built).
//   (c) A plugin-registered component surviving arena write/read through
//       the ComponentRegistry API, including across a reopen.
//
// ============================================================================

#include "apeiron/systems/PluginManager.hpp"
#include "apeiron/core/HyperArena.hpp"
#include "test_helpers.hpp"

#include <confy/Config.hpp>
#include <gtest/gtest.h>

#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#if defined(__linux__) || defined(__APPLE__)
#define APRN_TEST_HAVE_DLFCN 1
#include <dlfcn.h>
#endif

using namespace apeiron;
using namespace apeiron::test;
using apeiron::systems::GraphSnapshot;
using apeiron::systems::LensPoint;
using apeiron::systems::LensViewport;

namespace {

// ---- locating the built example plugins ------------------------------------

#ifdef APEIRON_PLUGIN_BUILD_DIR
/// Find a built plugin library whose file name contains `stem` (covers
/// the platform's "lib" prefix). Empty path when plugins were not built.
std::filesystem::path find_plugin_library(std::string_view stem) {
    namespace fs = std::filesystem;
    std::error_code ec;
    const fs::path dir(APEIRON_PLUGIN_BUILD_DIR);
    if (!fs::is_directory(dir, ec) || ec) {
        return {};
    }
    for (const auto& entry : fs::directory_iterator(dir, ec)) {
        const auto name = entry.path().filename().string();
        if (name.find(stem) != std::string::npos &&
            entry.path().extension() == ".so") {
            return entry.path();
        }
    }
    return {};
}
#endif

/// Path of the built sentiment plugin library, or empty when absent.
std::filesystem::path sentiment_library() {
#if defined(APEIRON_PLUGIN_BUILD_DIR)
    return find_plugin_library("sentiment_component");
#else
    return {};
#endif
}

// ---- in-process test plugins (same C-ABI entry protocol) --------------------

/// Last API table handed to an entry (for asserting the host contract).
const aprn_plugin_api_t* g_last_api = nullptr;
unsigned int g_log_calls = 0;

/// Deterministic graph algorithm: score = u + v.
class TestGraphAlgorithm final : public apeiron::systems::IGraphAlgorithm {
public:
    [[nodiscard]] float score_candidate(uint32_t u, uint32_t v,
                                        const GraphSnapshot&) const override {
        return static_cast<float>(u) + static_cast<float>(v);
    }
};

/// Deterministic importer: accepts *.t2p16, emits one record.
class TestImporter final : public apeiron::systems::IImporter {
public:
    [[nodiscard]] bool accepts(std::string_view path) const override {
        return path.ends_with(".t2p16");
    }

    bool import_file(std::string_view, const Sink& sink) override {
        sink("label", "text");
        return true;
    }
};

/// Deterministic lens: '.' frame with 'X' at each clamped point.
class TestLens final : public apeiron::systems::IVisualLens {
public:
    void render(std::span<const LensPoint> points, const LensViewport& viewport,
               std::string& out_frame) const override {
    out_frame.assign(static_cast<std::size_t>(viewport.width) * viewport.height, '.');
        if (viewport.width == 0 || viewport.height == 0) {
            return;
        }
        for (const auto& point : points) {
            const auto col = static_cast<uint32_t>(
                std::min<float>(std::max<float>(point.x, 0.0f),
                                static_cast<float>(viewport.width - 1)));
            const auto row = static_cast<uint32_t>(
                std::min<float>(std::max<float>(point.y, 0.0f),
                                static_cast<float>(viewport.height - 1)));
            out_frame[static_cast<std::size_t>(row) * viewport.width + col] = 'X';
        }
    }
};

/// The standard-named register entry: registers all four capability kinds.
extern "C" const aprn_plugin_descriptor_t*
aprn_plugin_register(const aprn_plugin_api_t* api) {
    g_last_api = api;
    if (api == nullptr || api->abi_version != APRN_PLUGIN_ABI_VERSION) {
        return nullptr; // Host ABI mismatch: refuse registration.
    }
    api->register_component(api->host, "TestPluginComponent", 4, 4);
    static TestGraphAlgorithm algorithm;
    api->register_graph_algorithm(api->host, "test_algorithm", &algorithm);
    static TestImporter importer;
    api->register_importer(api->host, "test_importer", &importer);
    static TestLens lens;
    api->register_visual_lens(api->host, "test_lens", &lens);
    api->log(api->host, "test plugin registered");
    ++g_log_calls;
    static const aprn_plugin_descriptor_t descriptor = {
        "test_plugin", "9.9.9", APRN_PLUGIN_KIND_GRAPH_ALGORITHM,
    };
    return &descriptor;
}

/// Simulates an incompatible plugin: refuses registration.
extern "C" const aprn_plugin_descriptor_t*
aprn_test_plugin_reject(const aprn_plugin_api_t* api) {
    if (api == nullptr || api->abi_version > APRN_PLUGIN_ABI_VERSION) {
        return nullptr;
    }
    return nullptr;
}

} // namespace

// ---- fixture ----------------------------------------------------------------

class PluginManagerTest : public ::testing::Test {
protected:
    void SetUp() override {
        arena_ = std::make_unique<core::HyperArena>(core::ArenaOptions{
            .path = tmp_.path(),
            .size_mb = 64,
            .entity_capacity = 1024,
        });
    }

    TempFile tmp_;
    std::unique_ptr<core::HyperArena> arena_;
};

// ---- (a) in-process registration through the C ABI --------------------------

TEST_F(PluginManagerTest, InProcessRegistrationThroughCAbiEntry) {
    apeiron::systems::PluginManager pm;
    ASSERT_TRUE(pm.register_in_process(&aprn_plugin_register, "test_main"));
    ASSERT_EQ(pm.plugin_count(), 1u);

    const auto& plugin = pm.plugins()[0];
    EXPECT_EQ(plugin.name, "test_plugin");
    EXPECT_EQ(plugin.version, "9.9.9");
    EXPECT_EQ(plugin.kind, APRN_PLUGIN_KIND_GRAPH_ALGORITHM);
    EXPECT_EQ(plugin.source.string(), "test_main");
    EXPECT_EQ(plugin.handle, nullptr); // in-process: no dlopen handle
    ASSERT_NE(pm.find_plugin("test_plugin"), nullptr);

    // The entry received a well-formed host API table.
    ASSERT_NE(g_last_api, nullptr);
    EXPECT_EQ(g_last_api->abi_version, apeiron::systems::kPluginAbiVersion);
    EXPECT_NE(g_last_api->host, nullptr);
    EXPECT_NE(g_last_api->register_component, nullptr);
    EXPECT_NE(g_last_api->register_graph_algorithm, nullptr);
    EXPECT_NE(g_last_api->register_importer, nullptr);
    EXPECT_NE(g_last_api->register_visual_lens, nullptr);
    EXPECT_NE(g_last_api->log, nullptr);
    EXPECT_GT(g_log_calls, 0u);

    // The table belongs to the manager, not to the registration call: a
    // plugin that kept the pointer can still log through it afterwards
    // (it used to live on finish_registration's stack).
    ::testing::internal::CaptureStderr();
    g_last_api->log(g_last_api->host, "logged after registration returned");
    EXPECT_NE(::testing::internal::GetCapturedStderr().find(
                  "logged after registration returned"),
              std::string::npos);

    // All capability hooks landed in the registry.
    EXPECT_EQ(pm.graph_algorithms().size(), 1u);
    EXPECT_EQ(pm.graph_algorithms()[0].name, "test_algorithm");
    EXPECT_EQ(pm.importers().size(), 1u);
    EXPECT_EQ(pm.visual_lenses().size(), 1u);

    // No registry bound yet: the component registration deferred.
    EXPECT_EQ(pm.bound_registry(), nullptr);
    ASSERT_EQ(pm.pending_components().size(), 1u);
    EXPECT_EQ(pm.pending_components()[0].name, "TestPluginComponent");
    EXPECT_EQ(pm.pending_components()[0].element_size, 4u);
    EXPECT_EQ(pm.pending_components()[0].element_align, 4u);
}

TEST_F(PluginManagerTest, DuplicateRegistrationRejected) {
    apeiron::systems::PluginManager pm;
    ASSERT_TRUE(pm.register_in_process(&aprn_plugin_register, "first"));
    EXPECT_FALSE(pm.register_in_process(&aprn_plugin_register, "second"));
    EXPECT_EQ(pm.plugin_count(), 1u);
    // Rollback: the rejected attempt added no capabilities.
    EXPECT_EQ(pm.graph_algorithms().size(), 1u);
    EXPECT_EQ(pm.pending_components().size(), 1u);
}

TEST_F(PluginManagerTest, DeferredComponentReplaysOnBind) {
    apeiron::systems::PluginManager pm;
    ASSERT_TRUE(pm.register_in_process(&aprn_plugin_register, "defer"));
    ASSERT_EQ(pm.pending_components().size(), 1u);

    EXPECT_EQ(pm.bind_registry(&arena_->components()), 1u);
    EXPECT_EQ(pm.pending_components().size(), 0u);
    EXPECT_TRUE(arena_->components().find("TestPluginComponent").has_value());

    // Nothing pending remains: rebinding replays nothing.
    EXPECT_EQ(pm.bind_registry(&arena_->components()), 0u);
}

// ---- (c) plugin component survives arena write/read --------------------------

TEST_F(PluginManagerTest, PluginComponentSurvivesArenaWriteRead) {
    apeiron::systems::PluginManager pm(&arena_->components());
    ASSERT_TRUE(pm.register_in_process(&aprn_plugin_register, "bound"));
    EXPECT_EQ(pm.pending_components().size(), 0u); // bound: registered directly

    const auto comp_id = arena_->components().find("TestPluginComponent");
    ASSERT_TRUE(comp_id.has_value());
    const auto entity = arena_->entities().allocate();
    ASSERT_TRUE(entity.has_value());

    // Write through the registry API, like a host filling the column
    // from the plugin's scorer.
    constexpr float kExpected = 0.75f;
    float* slot = arena_->components().get<float>(*comp_id, *entity);
    ASSERT_NE(slot, nullptr);
    *slot = kExpected;
    arena_->flush();

    EXPECT_FLOAT_EQ(*arena_->components().get<float>(*comp_id, *entity), kExpected);

    // Reopen: registry entry and column value survive on disk.
    core::HyperArena reopened(core::ArenaOptions{
        .path = tmp_.path(),
        .size_mb = 64,
        .entity_capacity = 1024,
    });
    const auto rid = reopened.components().find("TestPluginComponent");
    ASSERT_TRUE(rid.has_value());
    EXPECT_FLOAT_EQ(*reopened.components().get<float>(*rid, *entity), kExpected);
}

TEST_F(PluginManagerTest, RegisteredInterfacesBehave) {
    apeiron::systems::PluginManager pm;
    ASSERT_TRUE(pm.register_in_process(&aprn_plugin_register, "ifaces"));

    const auto& algorithm_entry = pm.graph_algorithms()[0];
    EXPECT_FLOAT_EQ(algorithm_entry.algorithm->score_candidate(2u, 3u, GraphSnapshot{}),
                    5.0f);

    const auto& importer_entry = pm.importers()[0];
    EXPECT_TRUE(importer_entry.importer->accepts("data.t2p16"));
    EXPECT_FALSE(importer_entry.importer->accepts("data.txt"));
    std::vector<std::pair<std::string, std::string>> received;
    ASSERT_TRUE(importer_entry.importer->import_file(
        "data.t2p16",
        [&](std::string_view label, std::string_view text) {
            received.emplace_back(label, text);
        }));
    ASSERT_EQ(received.size(), 1u);
    EXPECT_EQ(received[0].first, "label");
    EXPECT_EQ(received[0].second, "text");

    const auto& lens_entry = pm.visual_lenses()[0];
    std::string frame;
    lens_entry.lens->render(std::vector<LensPoint>{LensPoint{1.0f, 1.0f}},
                            LensViewport{3u, 3u}, frame);
    EXPECT_EQ(frame, "....X....");
}

// ---- host-side rejection paths -----------------------------------------------

TEST(PluginManagerCAbi, RejectedAndFailedLoadsAreHandled) {
    apeiron::systems::PluginManager pm;
    EXPECT_FALSE(pm.register_in_process(&aprn_test_plugin_reject, "reject"));
    EXPECT_EQ(pm.plugin_count(), 0u);

    EXPECT_FALSE(pm.load_shared_library("/nonexistent/plugin.so"));
    EXPECT_EQ(pm.scan_directory("/nonexistent/directory"), 0u);
    EXPECT_EQ(pm.plugin_count(), 0u);
}

TEST(PluginManagerCAbi, KindNames) {
    using apeiron::systems::plugin_kind_name;
    EXPECT_STREQ(plugin_kind_name(APRN_PLUGIN_KIND_COMPONENT), "component");
    EXPECT_STREQ(plugin_kind_name(APRN_PLUGIN_KIND_GRAPH_ALGORITHM),
                 "graph-algorithm");
    EXPECT_STREQ(plugin_kind_name(APRN_PLUGIN_KIND_IMPORTER), "importer");
    EXPECT_STREQ(plugin_kind_name(APRN_PLUGIN_KIND_VISUAL_LENS), "visual-lens");
    EXPECT_STREQ(plugin_kind_name(APRN_PLUGIN_KIND_OTHER), "other");
    EXPECT_STREQ(plugin_kind_name(999), "unknown");
}

// ---- (b) dlopen roundtrip against the built plugins --------------------------

TEST_F(PluginManagerTest, DlopenRoundtripLoadsBuiltPlugin) {
    const auto library = sentiment_library();
    if (library.empty()) {
        GTEST_SKIP() << "built plugin library not found "
                         "(configure with -DAPEIRON_BUILD_PLUGINS=ON)";
    }

    apeiron::systems::PluginManager pm(&arena_->components());
    ASSERT_TRUE(pm.load_shared_library(library));
    ASSERT_EQ(pm.plugin_count(), 1u);
    EXPECT_EQ(pm.plugins()[0].name, "sentiment_component");
    EXPECT_EQ(pm.plugins()[0].version, "0.1.0");
    EXPECT_EQ(pm.plugins()[0].kind, APRN_PLUGIN_KIND_COMPONENT);
    ASSERT_NE(pm.plugins()[0].handle, nullptr);

    // Re-loading the same library is rejected by the path guard.
    EXPECT_FALSE(pm.load_shared_library(library));
    EXPECT_EQ(pm.plugin_count(), 1u);

    // The plugin's component landed in the arena registry through the C ABI.
    EXPECT_TRUE(arena_->components().find("SentimentComponent").has_value());

#if defined(APRN_TEST_HAVE_DLFCN)
    // Its exported scorer is deterministic from the byte length.
    using ScoreFn = float (*)(const char*);
    const auto score = reinterpret_cast<ScoreFn>(
        ::dlsym(pm.plugins()[0].handle, "aprn_sentiment_score"));
    ASSERT_NE(score, nullptr);
    EXPECT_FLOAT_EQ(score("hello"), 0.5f);       // 5 bytes
    EXPECT_FLOAT_EQ(score(""), 0.0f);             // 0 bytes
    EXPECT_FLOAT_EQ(score("12345678901"), 0.1f); // 11 bytes
    EXPECT_FLOAT_EQ(score(nullptr), 0.0f);
#else
    GTEST_SKIP() << "dlsym probe requires dlfcn (POSIX)";
#endif
}

TEST_F(PluginManagerTest, ScanDirectoryAutoLoadsDropins) {
#ifdef APEIRON_PLUGIN_BUILD_DIR
    std::error_code ec;
    const std::filesystem::path dir(APEIRON_PLUGIN_BUILD_DIR);
    if (!std::filesystem::is_directory(dir, ec) || ec) {
        GTEST_SKIP() << "plugins build directory not found";
    }

    apeiron::systems::PluginManager pm(&arena_->components());
    const auto loaded = pm.scan_directory(dir);
    ASSERT_GE(loaded, 2u);
    ASSERT_GE(pm.plugin_count(), 2u);
    EXPECT_NE(pm.find_plugin("sentiment_component"), nullptr);
    EXPECT_NE(pm.find_plugin("link_predictor"), nullptr);

    // The link predictor's algorithm works across the dlopen boundary:
    // triangle 0-1-2 plus isolated node 3 (CSR snapshot).
    ASSERT_EQ(pm.graph_algorithms().size(), 1u);
    const auto* algorithm = pm.graph_algorithms()[0].algorithm;
    const std::vector<uint64_t> offsets = {0, 2, 4, 6, 6};
    const std::vector<uint32_t> targets = {1, 2, 0, 2, 0, 1};
    const GraphSnapshot snapshot{4, offsets.data(), targets.data()};
    EXPECT_FLOAT_EQ(algorithm->score_candidate(0, 1, snapshot), 1.0f);
    EXPECT_FLOAT_EQ(algorithm->score_candidate(1, 2, snapshot), 1.0f);
    EXPECT_FLOAT_EQ(algorithm->score_candidate(0, 3, snapshot), 0.0f);
#else
    GTEST_SKIP() << "plugins not built";
#endif
}

TEST_F(PluginManagerTest, AutoloadFromConfig) {
    const auto library = sentiment_library();
    if (library.empty()) {
        GTEST_SKIP() << "built plugin library not found "
                         "(configure with -DAPEIRON_BUILD_PLUGINS=ON)";
    }

    confy::LoadOptions opts;
    opts.prefix = std::nullopt;       // no environment pickup in tests
    opts.load_dotenv_file = false;
    opts.defaults = {
        {"plugins",
         {{"libraries", confy::Value::array({library.string()})},
          {"directory", library.parent_path().string()}}},
    };
    const confy::Config cfg = confy::Config::load(opts);

    apeiron::systems::PluginManager pm;
    // The explicit library loads; the directory scan dedups it and picks
    // up the other example plugin.
    EXPECT_GE(pm.autoload_from_config(cfg), 2u);
    EXPECT_NE(pm.find_plugin("sentiment_component"), nullptr);
    EXPECT_NE(pm.find_plugin("link_predictor"), nullptr);

    // Empty config: both keys default to "no autoload".
    confy::LoadOptions empty_opts;
    empty_opts.prefix = std::nullopt;
    empty_opts.load_dotenv_file = false;
    const confy::Config empty = confy::Config::load(empty_opts);
    apeiron::systems::PluginManager idle;
    EXPECT_EQ(idle.autoload_from_config(empty), 0u);
    EXPECT_EQ(idle.plugin_count(), 0u);
}
