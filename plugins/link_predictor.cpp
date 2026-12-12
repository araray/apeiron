// plugins/link_predictor.cpp
// ============================================================================
// Apeiron — Example Plugin: Common-Neighbor Link Predictor (T2-16)
// ============================================================================
//
// A graph-algorithm-kind plugin from spec v1r1 §Plug-in Mechanisms ("a
// new link prediction algorithm can be packaged as a plugin"). At
// register time it registers a borrowed IGraphAlgorithm instance
// ("common_neighbor") through the plugin C ABI. The scoring rule is the
// classic common-neighbor heuristic: a candidate edge (u, v) scores the
// number of nodes adjacent to both endpoints.
//
// CMake builds this file into build/plugins/liblink_predictor.so
// (target link_predictor) for the drop-in folder story.
//
// ============================================================================

#include "apeiron/systems/PluginManager.hpp"

#include <cstdint>

namespace {

using apeiron::systems::GraphSnapshot;
using apeiron::systems::IGraphAlgorithm;

constexpr char kPluginName[]    = "link_predictor";
constexpr char kPluginVersion[] = "0.1.0";
constexpr char kAlgorithmName[]  = "common_neighbor";

/// Scores candidate edges by common-neighbor count in a CSR snapshot.
class CommonNeighborPredictor final : public IGraphAlgorithm {
public:
    [[nodiscard]] float score_candidate(uint32_t u, uint32_t v,
                                        const GraphSnapshot& graph) const override {
        if (graph.offsets == nullptr || graph.targets == nullptr) {
            return 0.0f;
        }
        if (u >= graph.node_count || v >= graph.node_count) {
            return 0.0f;
        }
        const uint64_t u_begin = graph.offsets[u];
        const uint64_t u_end   = graph.offsets[u + 1];
        const uint64_t v_begin = graph.offsets[v];
        const uint64_t v_end   = graph.offsets[v + 1];

        // Adjacency rows preserve insertion order, so a nested scan (not a
        // sorted merge) keeps the count exact for any row order.
        uint32_t common = 0;
        for (uint64_t i = u_begin; i < u_end; ++i) {
            for (uint64_t j = v_begin; j < v_end; ++j) {
                if (graph.targets[i] == graph.targets[j]) {
                    ++common;
                }
            }
        }
        return static_cast<float>(common);
    }
};

/// Borrowed by the host for as long as this module stays loaded.
CommonNeighborPredictor g_predictor;

const aprn_plugin_descriptor_t kDescriptor = {
    kPluginName,
    kPluginVersion,
    APRN_PLUGIN_KIND_GRAPH_ALGORITHM,
};

const aprn_plugin_descriptor_t* register_link_predictor(const aprn_plugin_api_t* api) {
    if (api == nullptr || api->abi_version != APRN_PLUGIN_ABI_VERSION) {
        return nullptr; // Host ABI mismatch: refuse registration.
    }

    api->register_graph_algorithm(api->host, kAlgorithmName, &g_predictor);
    api->log(api->host, "common_neighbor link predictor registered");
    return &kDescriptor;
}

} // namespace

/// The plugin register entry every module exports (see PluginManager.hpp).
extern "C" const aprn_plugin_descriptor_t*
aprn_plugin_register(const aprn_plugin_api_t* api) {
    return register_link_predictor(api);
}
