// plugins/sentiment_component.cpp
// ============================================================================
// Apeiron — Example Plugin: Sentiment Component (T2-16)
// ============================================================================
//
// A component-kind plugin from spec v1r1 §Plug-in Mechanisms ("a
// 'SentimentAnalysis' plugin could add a component that computes
// sentiment for each text entity"). At register time it adds a
// per-entity float "SentimentComponent" column through the plugin C ABI;
// the separately exported aprn_sentiment_score() is the deterministic
// stand-in for a real sentiment model:
//
//   score(text) = (byte_length % 10) / 10.0f
//
// The score depends only on the byte length of the text so tests can pin
// exact values ("hello" -> 0.5, "" -> 0.0).
//
// CMake builds this file into build/plugins/libsentiment_component.so
// (target sentiment_component) for the drop-in folder story.
//
// ============================================================================

#include "apeiron/systems/PluginManager.hpp"

#include <cstddef>
#include <cstdint>
#include <cstring>

namespace {

/// One element of the SentimentComponent column: a single float.
struct SentimentComponent {
    float score;
};

constexpr char kPluginName[]    = "sentiment_component";
constexpr char kPluginVersion[] = "0.1.0";
constexpr char kComponentName[]  = "SentimentComponent";

const aprn_plugin_descriptor_t kDescriptor = {
    kPluginName,
    kPluginVersion,
    APRN_PLUGIN_KIND_COMPONENT,
};

const aprn_plugin_descriptor_t* register_sentiment(const aprn_plugin_api_t* api) {
    if (api == nullptr || api->abi_version != APRN_PLUGIN_ABI_VERSION) {
        return nullptr; // Host ABI mismatch: refuse registration.
    }

    const uint32_t id = api->register_component(
        api->host, kComponentName,
        static_cast<uint32_t>(sizeof(SentimentComponent)),
        static_cast<uint32_t>(alignof(SentimentComponent)));

    if (id == apeiron::kInvalidComponentType) {
        // No arena registry bound yet (CLI autoload): the manager defers
        // the request and replays it when an arena opens.
        api->log(api->host, "SentimentComponent deferred (no arena bound yet)");
    } else {
        api->log(api->host, "SentimentComponent registered");
    }
    return &kDescriptor;
}

} // namespace

/// The plugin register entry every module exports (see PluginManager.hpp).
extern "C" const aprn_plugin_descriptor_t*
aprn_plugin_register(const aprn_plugin_api_t* api) {
    return register_sentiment(api);
}

/// Deterministic stand-in sentiment score from the byte length of `text`:
/// (length % 10) / 10. Hosts and tests call this to fill the column.
extern "C" float aprn_sentiment_score(const char* text) {
    if (text == nullptr) {
        return 0.0f;
    }
    const std::size_t length = std::strlen(text);
    return static_cast<float>(length % 10u) / 10.0f;
}
