// ============================================================================
// Apeiron — GraphRenderer decision-math tests (viz spec §4.1.1/§4.1.4)
// ============================================================================
//
// GraphRenderer.cpp itself is the ImGui TU (it rides the APEIRON_BUILD_VIZ
// layer), but the pure encoding/LOD decisions are inline in the header,
// so these run in every suite — the GUI-less CI trees included:
//   - §4.1.1 degree→radius law (base hit, spec formula, monotonicity)
//   - §4.1.4 LOD band classification at the spec table's exact
//     threshold values (plus configurability of the thresholds)
//   - §4.1.4 per-band drawn radius (the 2–4 px dot clamp)
//   - §4.1.1 sheaf border ramp (green → yellow → red, saturating at the
//     threshold, channel monotonicity)
//   - §4.1.4 blend easing (lands exactly after the configured frames)
//   - §5.4/§4.1.4 9a highlight gates: node halos in every
//     node-bearing band, edge segments only where the base render draws
//     edges (spec thresholds, configurability, mirror-of-ladder
//     agreement)
//   - §4.4 9b Physarum overlay math: the Viridis anchor table
//     (exact stop hits, midpoint blend, out-of-range clamp), the
//     pressure clamp-normalize (degenerate range), the 5 s fade
//     (linear, clamped, negative age), the particle-carrier threshold
//     boundary, and the particle advance (wrap, negative-dt guard)
//   - §5.5 phase-10 replay insertion opacity: the score→alpha law
//     (floor at 0.15, monotone, saturating at 1), the 0.2 s fade
//     from each event's own instant (at/before the event, mid-window,
//     past-window, the zero-window instant), and non-finite scores
//
// ============================================================================

#include "apeiron/Apeiron.hpp"
// The umbrella pulls Camera2D but not the renderer header; include it
// directly (header-only here: the inline decision math, no apeiron_viz
// symbols, so this links in GUI-less trees).
#include "apeiron/viz/GraphRenderer.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

using namespace apeiron;
using apeiron::viz::GraphRenderer;
using LodBand = GraphRenderer::LodBand;
using Options = GraphRenderer::Options;
using apeiron::core::GraphSnapshot;
using apeiron::ui::Color;
namespace colors = apeiron::ui::colors;

namespace {

GraphSnapshot::Node make_node(uint32_t degree, float sheaf_score = 0.0f) {
    GraphSnapshot::Node node{};
    node.id = 0;
    node.community = 0;
    node.sheaf_score = sheaf_score;
    node.degree = degree;
    return node;
}

GraphSnapshot::Edge make_edge(uint32_t source, uint32_t target,
                             float weight, float conductivity = 0.0f,
                             uint8_t type = static_cast<uint8_t>(
                                 apeiron::core::EdgeType::Original)) {
    return GraphSnapshot::Edge{source, target, weight, conductivity, 0.0f,
                               type};
}

/// The §4.1.1 law with default options: r = 4 + log2(1+degree) * 1.6.
float expected_radius(uint32_t degree) {
    return 4.0f + std::log2(1.0f + static_cast<float>(degree)) * 1.6f;
}

void expect_color(const Color& c, const Color& want) {
    EXPECT_EQ(static_cast<int>(c.r), static_cast<int>(want.r));
    EXPECT_EQ(static_cast<int>(c.g), static_cast<int>(want.g));
    EXPECT_EQ(static_cast<int>(c.b), static_cast<int>(want.b));
}

} // namespace

// ---- §4.1.1: degree → radius ------------------------------------------------

TEST(GraphRendererMath, NodeRadiusHitsBaseRadiusAtZeroDegree) {
    const Options options;
    EXPECT_FLOAT_EQ(GraphRenderer::node_radius(make_node(0), options),
                     options.base_radius);
}

TEST(GraphRendererMath, NodeRadiusFollowsSpecFormula) {
    const Options options;
    for (const uint32_t degree : {0u, 1u, 2u, 7u, 64u, 1000u}) {
        EXPECT_FLOAT_EQ(GraphRenderer::node_radius(make_node(degree), options),
                       expected_radius(degree));
    }
}

TEST(GraphRendererMath, NodeRadiusMonotonicInDegree) {
    const Options options;
    float prev = 0.0f;
    for (const uint32_t degree : {0u, 1u, 2u, 3u, 8u, 16u, 512u, 100000u}) {
        const float r = GraphRenderer::node_radius(make_node(degree), options);
        EXPECT_GT(r, prev);  // log2(1+degree) strictly grows
        prev = r;
    }
}

// ---- §4.1.4: LOD band classification ----------------------------------------

TEST(GraphRendererMath, LodBandBoundariesMatchSpecTable) {
    const Options options;
    struct Case {
        float zoom;
        LodBand band;
    };
    // The spec table pins both extremes with strict inequalities
    // ("< 0.1×" blobs, "> 10×" rich); the interior bands are half-open
    // on the same ladder.
    const Case cases[] = {
        {0.02f, LodBand::CommunityBlobs},   {0.0999f, LodBand::CommunityBlobs},
        {0.1f, LodBand::DotPlot},             {0.25f, LodBand::DotPlot},
        {0.4999f, LodBand::DotPlot},           {0.5f, LodBand::FullGraph},
        {1.0f, LodBand::FullGraph},            {1.9999f, LodBand::FullGraph},
        {2.0f, LodBand::LabeledGraph},          {5.0f, LodBand::LabeledGraph},
        {10.0f, LodBand::LabeledGraph},         {10.0001f, LodBand::RichDetail},
        {50.0f, LodBand::RichDetail},
    };
    for (const auto& c : cases) {
        EXPECT_EQ(GraphRenderer::lod_band(c.zoom, options), c.band)
            << "zoom " << c.zoom;
    }
}

TEST(GraphRendererMath, LodBandThresholdsAreConfigurable) {
    // Spec §4.1.4: "The thresholds are configurable in apeiron.toml" —
    // the app stamps its config into Options; the ladder follows.
    Options options;
    options.lod_blobs_below = 0.05f;
    options.lod_dots_below = 0.2f;
    options.lod_labels_above = 4.0f;
    options.lod_rich_above = 40.0f;
    EXPECT_EQ(GraphRenderer::lod_band(0.0499f, options),
             LodBand::CommunityBlobs);
    EXPECT_EQ(GraphRenderer::lod_band(0.05f, options), LodBand::DotPlot);
    EXPECT_EQ(GraphRenderer::lod_band(0.2f, options), LodBand::FullGraph);
    EXPECT_EQ(GraphRenderer::lod_band(4.0f, options), LodBand::LabeledGraph);
    EXPECT_EQ(GraphRenderer::lod_band(40.0f, options), LodBand::LabeledGraph);
    EXPECT_EQ(GraphRenderer::lod_band(40.0001f, options),
             LodBand::RichDetail);

    // Designated initializers stay the encouraged construction style.
    const Options rich{.lod_rich_above = 20.0f};
    EXPECT_EQ(GraphRenderer::lod_band(20.0f, rich), LodBand::LabeledGraph);
    EXPECT_EQ(GraphRenderer::lod_band(25.0f, rich), LodBand::RichDetail);
}

// ---- §4.1.4: per-band drawn radius ------------------------------------------

TEST(GraphRendererMath, DrawnRadiusClampsToSpecDotRange) {
    // Overview band: "nodes as small dots (2–4px)" — the degree-scaled
    // radius clamps into the dot range in both directions.
    const Options options;
    const float zoom = 0.2f;  // DotPlot band
    ASSERT_EQ(GraphRenderer::lod_band(zoom, options), LodBand::DotPlot);
    EXPECT_FLOAT_EQ(
        GraphRenderer::drawn_radius(make_node(0), zoom, options),
        options.dot_radius_min);
    EXPECT_FLOAT_EQ(
        GraphRenderer::drawn_radius(make_node(1000), zoom, options),
        options.dot_radius_max);
    // Mid-range degrees pass through the clamp untouched.
    const float raw = GraphRenderer::node_radius(make_node(2), options) * zoom;
    EXPECT_FLOAT_EQ(GraphRenderer::drawn_radius(make_node(2), zoom, options),
                   raw);
}

TEST(GraphRendererMath, DrawnRadiusScalesWithZoomOutsideDotBand) {
    const Options options;
    for (const float zoom : {0.5f, 1.0f, 3.0f, 25.0f}) {
        const auto& band = GraphRenderer::lod_band(zoom, options);
        ASSERT_GE(band, LodBand::FullGraph);
        EXPECT_FLOAT_EQ(
            GraphRenderer::drawn_radius(make_node(5), zoom, options),
            GraphRenderer::node_radius(make_node(5), options) * zoom);
    }
    // Extreme overview draws no individual nodes at all (§4.1.4).
    const float blob_zoom = 0.02f;
    ASSERT_EQ(GraphRenderer::lod_band(blob_zoom, options),
             LodBand::CommunityBlobs);
    EXPECT_FLOAT_EQ(
        GraphRenderer::drawn_radius(make_node(5), blob_zoom, options), 0.0f);
}

// ---- §4.1.1: sheaf border ramp ------------------------------------------------

TEST(GraphRendererMath, SheafRampSaturatesAtThreshold) {
    const Options options;  // sheaf_threshold = 1.0
    EXPECT_FLOAT_EQ(GraphRenderer::sheaf_ramp_t(0.0f, options), 0.0f);
    EXPECT_FLOAT_EQ(GraphRenderer::sheaf_ramp_t(0.5f, options), 0.5f);
    EXPECT_FLOAT_EQ(GraphRenderer::sheaf_ramp_t(1.0f, options), 1.0f);
    EXPECT_FLOAT_EQ(GraphRenderer::sheaf_ramp_t(5.0f, options), 1.0f);
    // Negative scores cannot be inconsistent (clamp, not extrapolate).
    EXPECT_FLOAT_EQ(GraphRenderer::sheaf_ramp_t(-3.0f, options), 0.0f);

    // A degenerate threshold never divides by zero.
    Options zero_threshold{};
    zero_threshold.sheaf_threshold = 0.0f;
    EXPECT_FLOAT_EQ(GraphRenderer::sheaf_ramp_t(0.0f, zero_threshold), 0.0f);
    EXPECT_FLOAT_EQ(GraphRenderer::sheaf_ramp_t(0.1f, zero_threshold), 1.0f);
    EXPECT_FLOAT_EQ(GraphRenderer::sheaf_ramp_t(-1.0f, zero_threshold), 0.0f);
}

TEST(GraphRendererMath, SheafBorderColorGreenYellowRed) {
    const Options options;  // sheaf_threshold = 1.0
    // §4.1.1: "Green (consistent) → Yellow → Red (inconsistent)".
    expect_color(GraphRenderer::sheaf_border_color(0.0f, options),
                 colors::kGreen);
    expect_color(GraphRenderer::sheaf_border_color(0.5f, options),
                 colors::kYellow);
    expect_color(GraphRenderer::sheaf_border_color(1.0f, options),
                 colors::kRed);
    expect_color(GraphRenderer::sheaf_border_color(4.0f, options),
                 colors::kRed);
}

TEST(GraphRendererMath, SheafBorderColorIsMonotonic) {
    const Options options;
    int prev_r = -1;
    int prev_g = 1 << 30;
    int prev_b = -1;
    bool b_constant = true;
    for (int i = 0; i <= 20; ++i) {
        const float score = static_cast<float>(i) * 0.1f;  // 0 .. 2.0
        const Color c =
            GraphRenderer::sheaf_border_color(score, options);
        EXPECT_GE(static_cast<int>(c.r), prev_r);  // redder...
        EXPECT_LE(static_cast<int>(c.g), prev_g);   // ...less green
        if (i > 0 && c.b != prev_b) b_constant = false;
        prev_r = c.r;
        prev_g = c.g;
        prev_b = c.b;
    }
    EXPECT_TRUE(b_constant);  // blue stays at the shared anchor value
}

// ---- §4.1.4: blend easing ----------------------------------------------------

TEST(GraphRendererMath, BlendWeightLandsExactlyAfterTotalSteps) {
    EXPECT_FLOAT_EQ(GraphRenderer::blend_weight(0.0f, 1.0f, 5, 5), 1.0f);
    EXPECT_FLOAT_EQ(GraphRenderer::blend_weight(0.25f, 0.75f, 5, 5), 0.75f);
    EXPECT_FLOAT_EQ(GraphRenderer::blend_weight(1.0f, 0.0f, 5, 5), 0.0f);
    // Steps past the end clamp to the target; step zero is the start.
    EXPECT_FLOAT_EQ(GraphRenderer::blend_weight(0.0f, 1.0f, 7, 5), 1.0f);
    EXPECT_FLOAT_EQ(GraphRenderer::blend_weight(0.0f, 1.0f, 0, 5), 0.0f);
}

TEST(GraphRendererMath, BlendWeightSnapsWhenTotalIsZero) {
    EXPECT_FLOAT_EQ(GraphRenderer::blend_weight(0.3f, 0.9f, 0, 0), 0.9f);
    EXPECT_FLOAT_EQ(GraphRenderer::blend_weight(0.3f, 0.9f, 3, 0), 0.9f);
}

TEST(GraphRendererMath, BlendWeightIsMonotonicInSteps) {
    float prev = 0.0f;
    for (uint32_t elapsed = 0; elapsed <= 5; ++elapsed) {
        const float w =
            GraphRenderer::blend_weight(0.0f, 1.0f, elapsed, 5);
        EXPECT_GE(w, prev);
        prev = w;
    }
    EXPECT_FLOAT_EQ(prev, 1.0f);
}

// ---- §7.1: visibility caps ----------------------------------------------------

TEST(GraphRendererMath, MarkVisibleNodesAllVisibleWhileUnderCap) {
    std::vector<GraphSnapshot::Node> nodes;
    for (uint32_t i = 0; i < 10; ++i) {
        nodes.push_back(make_node(i));
    }
    std::vector<uint8_t> visible;
    GraphRenderer::mark_visible_nodes(nodes, 10, visible);
    ASSERT_EQ(visible.size(), nodes.size());
    EXPECT_EQ(std::count(visible.begin(), visible.end(), 1), 10);
}

TEST(GraphRendererMath, MarkVisibleNodesCapZeroIsUnlimited) {
    std::vector<GraphSnapshot::Node> nodes;
    for (uint32_t i = 0; i < 10; ++i) {
        nodes.push_back(make_node(i));
    }
    std::vector<uint8_t> visible;
    GraphRenderer::mark_visible_nodes(nodes, 0, visible);
    ASSERT_EQ(visible.size(), nodes.size());
    EXPECT_EQ(std::count(visible.begin(), visible.end(), 1), 10);
}

TEST(GraphRendererMath, MarkVisibleNodesKeepsHighestDegrees) {
    // Degrees shuffled on purpose: the cap must select by degree, not
    // by position. cap 4 → degrees 9, 8, 7, 6 stay visible.
    const std::array<uint32_t, 10> degrees{3, 9, 1, 7, 0, 5, 2, 8, 4, 6};
    std::vector<GraphSnapshot::Node> nodes;
    for (const uint32_t d : degrees) {
        nodes.push_back(make_node(d));
    }
    std::vector<uint8_t> visible;
    GraphRenderer::mark_visible_nodes(nodes, 4, visible);
    ASSERT_EQ(visible.size(), nodes.size());
    EXPECT_EQ(std::count(visible.begin(), visible.end(), 1), 4);
    for (std::size_t i = 0; i < degrees.size(); ++i) {
        EXPECT_EQ(static_cast<int>(visible[i]),
                  degrees[i] >= 6 ? 1 : 0)
            << "index " << i;
    }
}

TEST(GraphRendererMath, MarkVisibleNodesBreaksDegreeTiesByIndex) {
    // Equal degrees: the earliest indices win the cap (deterministic
    // across runs).
    std::vector<GraphSnapshot::Node> nodes;
    for (uint32_t i = 0; i < 6; ++i) {
        nodes.push_back(make_node(5));
    }
    std::vector<uint8_t> visible;
    GraphRenderer::mark_visible_nodes(nodes, 3, visible);
    const std::vector<uint8_t> want{1, 1, 1, 0, 0, 0};
    EXPECT_EQ(visible, want);
}

TEST(GraphRendererMath, EdgeWeightCutoffIsMinusInfinityWhenEdgesFit) {
    std::vector<GraphSnapshot::Edge> edges;
    for (uint32_t i = 0; i < 5; ++i) {
        edges.push_back(make_edge(0, 1, static_cast<float>(i)));
    }
    const float no_gate = -std::numeric_limits<float>::infinity();
    // Fitting count: no gate.
    EXPECT_FLOAT_EQ(GraphRenderer::edge_weight_cutoff(edges, 5), no_gate);
    // §7.1: cap 0 = unlimited.
    EXPECT_FLOAT_EQ(GraphRenderer::edge_weight_cutoff(edges, 0), no_gate);
}

TEST(GraphRendererMath, EdgeWeightCutoffIsKthLargestWeight) {
    const std::array<float, 7> weights{0.1f, 0.9f, 0.3f, 0.7f,
                                      0.5f, 0.2f, 0.8f};
    std::vector<GraphSnapshot::Edge> edges;
    for (const float w : weights) {
        edges.push_back(make_edge(0, 1, w));
    }
    // cap 4 → the 4th largest weight (0.5) is the gate; at least `cap`
    // edges sit at/above it (exactly 4 here: 0.9, 0.8, 0.7, 0.5).
    const float cutoff = GraphRenderer::edge_weight_cutoff(edges, 4);
    EXPECT_FLOAT_EQ(cutoff, 0.5f);
    std::size_t passing = 0;
    for (const float w : weights) {
        if (w >= cutoff) ++passing;
    }
    EXPECT_GE(passing, std::size_t{4});
    // cap 1 gates everything below the single largest weight.
    EXPECT_FLOAT_EQ(GraphRenderer::edge_weight_cutoff(edges, 1), 0.9f);
}

// ---- §5.4/§4.1.4: 9a highlight gates ----------------------------------------

TEST(GraphRendererMath, NodeHighlightVisibleFollowsSpecLadder) {
    const Options options;
    struct Case {
        float zoom;
        bool visible;
    };
    // The exact §4.1.4 threshold zooms: only the community-blob
    // extreme overview hides the halo — no individual node exists
    // there to carry one.
    const Case cases[] = {
        {0.02f, false},    {0.0999f, false},  {0.1f, true},
        {0.25f, true},      {0.4999f, true},   {0.5f, true},
        {1.0f, true},       {1.9999f, true},    {2.0f, true},
        {5.0f, true},       {10.0f, true},      {10.0001f, true},
        {50.0f, true},
    };
    for (const auto& c : cases) {
        EXPECT_EQ(GraphRenderer::node_highlight_visible(c.zoom, options),
                  c.visible)
            << "zoom " << c.zoom;
    }
}

TEST(GraphRendererMath, NodeHighlightVisibleWithCustomThresholds) {
    // §4.1.4: the thresholds are configurable — the gate follows
    // wherever the blobs threshold lands.
    Options options;
    options.lod_blobs_below = 0.05f;
    options.lod_dots_below = 0.2f;
    options.lod_labels_above = 4.0f;
    options.lod_rich_above = 40.0f;
    EXPECT_FALSE(GraphRenderer::node_highlight_visible(0.0499f, options));
    EXPECT_TRUE(GraphRenderer::node_highlight_visible(0.05f, options));
    EXPECT_TRUE(GraphRenderer::node_highlight_visible(0.2f, options));
    EXPECT_TRUE(GraphRenderer::node_highlight_visible(4.0f, options));
    EXPECT_TRUE(GraphRenderer::node_highlight_visible(40.0001f, options));

    // A degenerate 0 threshold keeps every zoom node-bearing (the
    // spec's strict "< blobs_below" can never fire).
    const Options no_blobs{.lod_blobs_below = 0.0f};
    EXPECT_TRUE(GraphRenderer::node_highlight_visible(0.001f, no_blobs));
}

TEST(GraphRendererMath, EdgeHighlightVisibleOnlyWhereBaseEdgesDraw) {
    const Options options;
    struct Case {
        float zoom;
        bool visible;
    };
    // The dot plot draws nodes but no edges (§4.1.4), so a highlighted
    // pair waits for the full-graph band — exactly where render()'s edge
    // pass runs.
    const Case cases[] = {
        {0.02f, false},    {0.0999f, false},  {0.1f, false},
        {0.25f, false},     {0.4999f, false},  {0.5f, true},
        {1.0f, true},       {1.9999f, true},    {2.0f, true},
        {5.0f, true},       {10.0f, true},      {10.0001f, true},
        {50.0f, true},
    };
    for (const auto& c : cases) {
        EXPECT_EQ(GraphRenderer::edge_highlight_visible(c.zoom, options),
                  c.visible)
            << "zoom " << c.zoom;
    }
}

TEST(GraphRendererMath, EdgeHighlightVisibleWithCustomThresholds) {
    Options options;
    options.lod_blobs_below = 0.05f;
    options.lod_dots_below = 0.2f;
    options.lod_labels_above = 4.0f;
    options.lod_rich_above = 40.0f;
    // Edges appear with the full-graph band, wherever that was
    // configured to start.
    EXPECT_FALSE(GraphRenderer::edge_highlight_visible(0.0499f, options));
    EXPECT_FALSE(GraphRenderer::edge_highlight_visible(0.1f, options));
    EXPECT_TRUE(GraphRenderer::edge_highlight_visible(0.2f, options));
    EXPECT_TRUE(GraphRenderer::edge_highlight_visible(4.0f, options));
    EXPECT_TRUE(GraphRenderer::edge_highlight_visible(40.0001f, options));
}

TEST(GraphRendererMath, HighlightGatesMirrorTheBaseLadder) {
    // The overlay contract: a node halo exactly where lod_band reports
    // a node-bearing band, an edge segment exactly where the ladder
    // reaches the full graph — the gates can never disagree with what
    // the base render draws.
    const Options options;
    for (const float zoom : {0.02f, 0.1f, 0.25f, 0.5f, 1.5f, 2.0f, 7.5f,
                             10.0f, 12.0f, 100.0f}) {
        const LodBand band = GraphRenderer::lod_band(zoom, options);
        EXPECT_EQ(GraphRenderer::node_highlight_visible(zoom, options),
                  band != LodBand::CommunityBlobs)
            << "zoom " << zoom;
        EXPECT_EQ(GraphRenderer::edge_highlight_visible(zoom, options),
                  band >= LodBand::FullGraph)
            << "zoom " << zoom;
        // Every edge band also bears nodes, so an edge highlight never
        // floats endpoints that carry no halos.
        EXPECT_FALSE(GraphRenderer::edge_highlight_visible(zoom, options) &&
                     !GraphRenderer::node_highlight_visible(zoom, options))
            << "zoom " << zoom;
    }
}

// ---- §4.4: 9b Physarum overlay math ----------------------------------------

TEST(GraphRendererMath, ViridisHitsCanonicalAnchorsExactly) {
    // The six-anchor table from the header comment: each interior stop
    // lands on a segment boundary, where the lerp runs at u = 0 and
    // returns the anchor bytes exactly.
    expect_color(GraphRenderer::viridis(0.0f), Color{0x44, 0x01, 0x54});
    expect_color(GraphRenderer::viridis(0.2f), Color{0x41, 0x44, 0x87});
    expect_color(GraphRenderer::viridis(0.4f), Color{0x2A, 0x78, 0x8E});
    expect_color(GraphRenderer::viridis(0.6f), Color{0x22, 0xA8, 0x84});
    expect_color(GraphRenderer::viridis(0.8f), Color{0x7A, 0xD1, 0x51});
    expect_color(GraphRenderer::viridis(1.0f), Color{0xFD, 0xE7, 0x25});
}

TEST(GraphRendererMath, ViridisBlendsWithinSegments) {
    // t = 0.5 sits midway between the 0.4/0x2A788E and
    // 0.6/0x22A884 anchors; every channel difference is even, so the
    // truncating channel lerp lands exactly on the midpoint.
    expect_color(GraphRenderer::viridis(0.5f), Color{0x26, 0x90, 0x89});
    // t = 0.1 pins the interior-lerp behavior in the first segment
    // (channel lerp truncates: 0x44→0x41 gives 0x42, not 0x43).
    expect_color(GraphRenderer::viridis(0.1f), Color{0x42, 0x22, 0x6D});
}

TEST(GraphRendererMath, ViridisClampsOutsideUnitRange) {
    // Out-of-range t saturates to the end anchors rather than
    // extrapolating past the ramp.
    expect_color(GraphRenderer::viridis(-0.5f), Color{0x44, 0x01, 0x54});
    expect_color(GraphRenderer::viridis(2.0f), Color{0xFD, 0xE7, 0x25});
}

TEST(GraphRendererMath, PressureTNormalizesAcrossRange) {
    EXPECT_FLOAT_EQ(GraphRenderer::pressure_t(-1.0f, -1.0f, 3.0f), 0.0f);
    EXPECT_FLOAT_EQ(GraphRenderer::pressure_t(0.0f, -1.0f, 3.0f), 0.25f);
    EXPECT_FLOAT_EQ(GraphRenderer::pressure_t(3.0f, -1.0f, 3.0f), 1.0f);
    // Values outside the field clamp, never extrapolate.
    EXPECT_FLOAT_EQ(GraphRenderer::pressure_t(5.0f, -1.0f, 3.0f), 1.0f);
    EXPECT_FLOAT_EQ(GraphRenderer::pressure_t(-9.0f, -1.0f, 3.0f), 0.0f);
}

TEST(GraphRendererMath, PressureTDegenerateRangeIsZero) {
    // Flat field (pmax == pmin), single-point field and an inverted
    // range all read 0: the calm low anchor, never a division by zero.
    EXPECT_FLOAT_EQ(GraphRenderer::pressure_t(2.0f, 2.0f, 2.0f), 0.0f);
    EXPECT_FLOAT_EQ(GraphRenderer::pressure_t(0.0f, 2.0f, 2.0f), 0.0f);
    EXPECT_FLOAT_EQ(GraphRenderer::pressure_t(2.0f, 3.0f, 1.0f), 0.0f);
}

TEST(GraphRendererMath, OverlayAlphaFadesLinearlyOverDuration) {
    // §4.4: full at the solve moment, linear to 0 at the 5 s mark,
    // clamped (not negative) past the end.
    EXPECT_FLOAT_EQ(GraphRenderer::overlay_alpha(0.0f, 5.0f), 1.0f);
    EXPECT_FLOAT_EQ(GraphRenderer::overlay_alpha(2.5f, 5.0f), 0.5f);
    EXPECT_FLOAT_EQ(GraphRenderer::overlay_alpha(5.0f, 5.0f), 0.0f);
    EXPECT_FLOAT_EQ(GraphRenderer::overlay_alpha(9.0f, 5.0f), 0.0f);
}

TEST(GraphRendererMath, OverlayAlphaNegativeAgeIsFullyVisible) {
    // A not-yet-started clock reads as full opacity — the overlay
    // must be on screen the frame the solve lands.
    EXPECT_FLOAT_EQ(GraphRenderer::overlay_alpha(-0.001f, 5.0f), 1.0f);
    EXPECT_FLOAT_EQ(GraphRenderer::overlay_alpha(-30.0f, 5.0f), 1.0f);
    // Documented degenerate pick: a non-positive duration is an
    // already-expired transient, so only a negative age shows it.
    EXPECT_FLOAT_EQ(GraphRenderer::overlay_alpha(0.0f, 0.0f), 0.0f);
    EXPECT_FLOAT_EQ(GraphRenderer::overlay_alpha(3.0f, -2.0f), 0.0f);
    EXPECT_FLOAT_EQ(GraphRenderer::overlay_alpha(-1.0f, 0.0f), 1.0f);
}

TEST(GraphRendererMath, AliveEdgeBoundaryAtThreshold) {
    // The threshold is a floor to reach (>=): at it the edge carries,
    // a hair below it does not, and corrupt negative data never does.
    EXPECT_TRUE(GraphRenderer::alive_edge(1.0f, 0.05f));
    EXPECT_TRUE(GraphRenderer::alive_edge(0.05f, 0.05f));
    EXPECT_FALSE(GraphRenderer::alive_edge(0.0499f, 0.05f));
    EXPECT_FALSE(GraphRenderer::alive_edge(0.0f, 0.05f));
    EXPECT_FALSE(GraphRenderer::alive_edge(-1.0f, 0.05f));
}

TEST(GraphRendererMath, AliveEdgeDefaultThresholdIsFivePercent) {
    // The documented default: 5% of unit conductivity separates the
    // flow corridor from the decayed edges.
    EXPECT_FALSE(GraphRenderer::alive_edge(0.04f));
    EXPECT_TRUE(GraphRenderer::alive_edge(0.05f));
    EXPECT_TRUE(GraphRenderer::alive_edge(3.0f));
}

TEST(GraphRendererMath, ParticleStepAdvancesWithoutWrapping) {
    EXPECT_FLOAT_EQ(GraphRenderer::particle_step(0.0f, 0.5f, 0.1f),
                     0.05f);
    EXPECT_FLOAT_EQ(GraphRenderer::particle_step(0.3f, 2.0f, 0.25f),
                     0.8f);
    // A zero-speed edge (or a zero dt) holds the dot in place.
    EXPECT_FLOAT_EQ(GraphRenderer::particle_step(0.4f, 0.0f, 1.0f),
                     0.4f);
}

TEST(GraphRendererMath, ParticleStepWrapsModuloOne) {
    // Crossing the downstream end re-enters at the upstream one.
    EXPECT_FLOAT_EQ(GraphRenderer::particle_step(0.75f, 1.0f, 0.5f),
                     0.25f);
    EXPECT_FLOAT_EQ(GraphRenderer::particle_step(0.9f, 0.5f, 0.4f), 0.1f);
    // A step of a whole edge-length (or more) lands on the same phase.
    EXPECT_FLOAT_EQ(GraphRenderer::particle_step(0.25f, 2.0f, 0.5f),
                     0.25f);
    EXPECT_FLOAT_EQ(GraphRenderer::particle_step(0.25f, 5.0f, 1.0f),
                     0.25f);
}

TEST(GraphRendererMath, ParticleStepIgnoresNegativeDt) {
    // A stalled or rewound frame clock freezes the dot instead of
    // running the flow backwards off the [0,1) parameter.
    EXPECT_FLOAT_EQ(GraphRenderer::particle_step(0.3f, 0.5f, -1.0f),
                     0.3f);
    EXPECT_FLOAT_EQ(GraphRenderer::particle_step(0.3f, 0.5f, 0.0f), 0.3f);
}

// ---- §5.5: phase-10 replay insertion opacity --------------------------------

TEST(GraphRendererMath, InsertOpacityIsMonotoneInScore) {
    // Higher CH score = more opaque, the exact complement of the
    // engine's score→length map. The head sits far past the event,
    // so only the score law is on trial here.
    const uint64_t head = 10'000'000;
    const float half = GraphRenderer::insert_opacity(0.5f, head, 0);
    const float one = GraphRenderer::insert_opacity(1.0f, head, 0);
    const float two = GraphRenderer::insert_opacity(2.0f, head, 0);
    EXPECT_LT(half, one);
    EXPECT_LT(one, two);
}

TEST(GraphRendererMath, InsertOpacityFloorsAtBarelyEndorsedScores) {
    // The floor is pinned first: a barely-endorsed link must stay
    // visible on the canvas at all.
    EXPECT_FLOAT_EQ(GraphRenderer::kInsertAlphaFloor, 0.15f);
    const uint64_t head = 10'000'000;
    // score 0 and a vanishingly small positive both clamp up to the
    // floor (1 + 1e-9 rounds back to 1 in float, so the ratio
    // underflows the clamp's lower bound).
    EXPECT_FLOAT_EQ(GraphRenderer::insert_opacity(0.0f, head, 0),
                    GraphRenderer::kInsertAlphaFloor);
    EXPECT_FLOAT_EQ(GraphRenderer::insert_opacity(1.0e-9f, head, 0),
                    GraphRenderer::kInsertAlphaFloor);
    // A corrupt non-positive score reads as the floor too: left alone,
    // score/(1+score) wraps sign below -1 (-2 → +2 → alpha 1) and a
    // negative must never render MORE opaque than a real score.
    EXPECT_FLOAT_EQ(GraphRenderer::insert_opacity(-2.0f, head, 0),
                    GraphRenderer::kInsertAlphaFloor);
}

TEST(GraphRendererMath, InsertOpacitySaturatesTowardOneAtHugeScores) {
    const uint64_t head = 10'000'000;
    // A strongly-endorsed link approaches — never exceeds — full
    // opacity: score 10 lands strictly inside (0.9, 1).
    const float strong = GraphRenderer::insert_opacity(10.0f, head, 0);
    EXPECT_GT(strong, 0.9f);
    EXPECT_LT(strong, 1.0f);
    // At score 1e9 the float sum 1e9 + 1 rounds back to 1e9, so the
    // ratio is exactly 1: saturation, to within float noise of it.
    EXPECT_NEAR(GraphRenderer::insert_opacity(1.0e9f, head, 0), 1.0f,
                1.0e-6f);
}

TEST(GraphRendererMath, InsertOpacityIsInvisibleUntilTheHeadPassesTheEvent) {
    // The link materializes only once the replay head crosses its own
    // event instant — the drawn graph never runs ahead of the log.
    EXPECT_FLOAT_EQ(GraphRenderer::insert_opacity(2.0f, 100, 100),
                    0.0f);
    // A head still before the event stays invisible: the comparison,
    // not a subtraction, decides, so unsigned order is safe.
    EXPECT_FLOAT_EQ(GraphRenderer::insert_opacity(2.0f, 50, 100),
                    0.0f);
}

TEST(GraphRendererMath, InsertOpacityFadesLinearlyAcrossTheWindow) {
    // Halfway and a quarter through the 0.2 s window the link sits
    // at the matching fraction of its steady opacity (2/3, score 2).
    EXPECT_FLOAT_EQ(GraphRenderer::insert_opacity(2.0f, 100'000, 0),
                    (2.0f / 3.0f) * 0.5f);
    EXPECT_FLOAT_EQ(GraphRenderer::insert_opacity(2.0f, 50'000, 0),
                    (2.0f / 3.0f) * 0.25f);
}

TEST(GraphRendererMath, InsertOpacityHoldsSteadyPastTheWindow) {
    // At and past the window's far end the fade is clamped at 1: the
    // steady CH-score opacity, never an over-bright extrapolation.
    EXPECT_FLOAT_EQ(GraphRenderer::insert_opacity(2.0f, 200'000, 0),
                    2.0f / 3.0f);
    EXPECT_FLOAT_EQ(GraphRenderer::insert_opacity(2.0f, 1'000'000'000ull, 0),
                    2.0f / 3.0f);
}

TEST(GraphRendererMath, InsertOpacityZeroWindowShowsInstantly) {
    // A zero window is the documented instant-on: one µs past the
    // event the link already draws at its steady opacity...
    EXPECT_FLOAT_EQ(GraphRenderer::insert_opacity(2.0f, 101, 100, 0),
                    2.0f / 3.0f);
    // ...but the head-at-or-before-event guard outranks it — the link
    // still waits for the head, even with no window left to cross.
    EXPECT_FLOAT_EQ(GraphRenderer::insert_opacity(2.0f, 100, 100, 0),
                    0.0f);
    EXPECT_FLOAT_EQ(GraphRenderer::insert_opacity(2.0f, 99, 100, 0),
                    0.0f);
}

TEST(GraphRendererMath, InsertOpacityNonFiniteScoreReadsAsFloor) {
    // Whatever corruption arrives in the score channel, the drawn
    // alpha is a finite, visible floor — never a NaN on the draw
    // list. The head is far past, so only the score law is on trial.
    const float nan = std::numeric_limits<float>::quiet_NaN();
    const float inf = std::numeric_limits<float>::infinity();
    EXPECT_FLOAT_EQ(GraphRenderer::insert_opacity(nan, 10'000'000, 0),
                    GraphRenderer::kInsertAlphaFloor);
    EXPECT_FLOAT_EQ(GraphRenderer::insert_opacity(inf, 10'000'000, 0),
                    GraphRenderer::kInsertAlphaFloor);
    EXPECT_FLOAT_EQ(GraphRenderer::insert_opacity(-inf, 10'000'000, 0),
                    GraphRenderer::kInsertAlphaFloor);
}

TEST(GraphRendererMath, DashPatternsThatCannotAdvanceDrawSolid) {
    // A stride of zero or less never ended the dash loop; one too small to
    // advance a float position never ended it either. Those edges draw solid.
    EXPECT_TRUE(GraphRenderer::dash_pattern_usable(4.0f, 2.0f));
    EXPECT_TRUE(GraphRenderer::dash_pattern_usable(1.0f, 0.0f));
    EXPECT_TRUE(GraphRenderer::dash_pattern_usable(0.5f, 0.5f));
    EXPECT_FALSE(GraphRenderer::dash_pattern_usable(0.0f, 0.0f));
    EXPECT_FALSE(GraphRenderer::dash_pattern_usable(0.0f, 4.0f));  // all gap: nothing to draw
    EXPECT_FALSE(GraphRenderer::dash_pattern_usable(4.0f, -4.0f));
    EXPECT_FALSE(GraphRenderer::dash_pattern_usable(-1.0f, 3.0f));
    EXPECT_FALSE(GraphRenderer::dash_pattern_usable(1e-30f, 1e-30f));
    EXPECT_FALSE(GraphRenderer::dash_pattern_usable(0.4f, 0.4f));
    const float nan = std::numeric_limits<float>::quiet_NaN();
    EXPECT_FALSE(GraphRenderer::dash_pattern_usable(nan, 2.0f));
    EXPECT_FALSE(GraphRenderer::dash_pattern_usable(4.0f, nan));
}
