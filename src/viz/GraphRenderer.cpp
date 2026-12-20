// src/viz/GraphRenderer.cpp
// ============================================================================
// Apeiron — GraphRenderer implementation (viz spec §4.1)
// ============================================================================
//
// The ImGui-facing TU: converts between the ImGui-free Camera2D floats and
// ImVec2 at this boundary, applies the §4.1 visual-encoding tables and
// pushes primitives onto the canvas ImDrawList.
//
//   - §4.1.1: community fill, degree→radius, sheaf border ramp
//     (green→yellow→red), 2/4 px selected border, hovered halo, and the
//     diamond overlay for nodes with hallucinated links.
//   - §4.1.2: the per-type edge table — dashed hallucinated links,
//     Physarum width by conductivity with a translucent glow underlay,
//     later types drawn on top.
//   - §4.1.4: the semantic-zoom ladder — community hulls, dot plot,
//     full graph, labeled graph, rich detail — with band transitions
//     alpha-blended over options().blend_frames frames.
//   - §5.4 (9a): the picked persistence feature painted on top of
//     the scene — a translucent kYellow halo + crisp ring per node,
//     a 3 px kYellow segment per edge pair — node ids resolved per
//     call and gated by the same §4.1.4 ladder as the base scene.
//   - §4.4 (9b): the transient Physarum flow overlay — Viridis
//     pressure discs on the nodes, conductivity-scaled Viridis river
//     strokes on the edges, kWhite flow particles riding the carrier
//     edges down the pressure gradient, and the primary path as a
//     bright kYellow chain on top of everything, all fading out over
//     5 s after the PATHFIND solve.
//   - Phase 10 (§5.5 deliverable 1): replay insertion opacity — the
//     base edge pass multiplies an event-inserted edge's segment
//     alpha by insert_opacity() (CH-score-scaled, fading in over
//     kInsertFadeUs of engine time from the event's instant); the
//     trailing (inserts, head) pair threads through the 9a/9b
//     overloads down to this pass, and a miss or an absent map keeps
//     the pre-phase-10 draw.
//
// The pure band/ramp/radius decisions live inline in the header (shared
// with the GUI-less test suite); this TU owns everything that touches
// ImVec2/ImU32 or the renderer's blend state.
//
// ============================================================================

#include "apeiron/viz/GraphRenderer.hpp"

#include "apeiron/ui/GraphRender.hpp"  // apeiron::ui::community_color

// imgui.h under the project's -Wconversion/-Wsign-conversion/-Wpedantic
// regime: wrap the include only (the msgpack precedent).
#if defined(__GNUC__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wconversion"
#pragma GCC diagnostic ignored "-Wsign-conversion"
#pragma GCC diagnostic ignored "-Wpedantic"
#endif
#include <imgui.h>
#if defined(__GNUC__)
#pragma GCC diagnostic pop
#endif

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace apeiron::viz {

namespace {

// §4.1.2 edge color table (fill alpha by type).
constexpr ImU32 kEdgeOriginal    = IM_COL32(0x80, 0x80, 0x80, 0xFF);
constexpr ImU32 kEdgeHnsw        = IM_COL32(0x50, 0x82, 0xFF, 0xFF);
constexpr ImU32 kEdgeHallucinated = IM_COL32(0xFF, 0xA0, 0x40, 0xFF);
constexpr ImU32 kEdgePhysarum    = IM_COL32(0x50, 0xDD, 0xDD, 0xFF);
constexpr ImU32 kEdgeManual      = IM_COL32(0xA0, 0xA0, 0xB0, 0xFF);

// §4.1.4 rich detail: snippet text drawn on hover clips here (bytes; the
// snapshot factory already clips its own snippets — this guards loaded
// files).
constexpr std::size_t kRichSnippetMax = 96;

// §5.4 9a highlight color: the terminal palette's kYellow anchor (the
// same {255,220,80} the §4.1.1 sheaf ramp passes through at its
// midpoint), at full alpha — with_alpha() scales it per element below.
// Yellow plus the geometry below keeps the overlay distinct from the
// 2/4 px sheaf borders, the white hovered halo and every §4.1.2 edge
// color, so the highlight reads as a third state beside
// selection/hover.
constexpr ImU32 kHighlightYellow =
    IM_COL32(apeiron::ui::colors::kYellow.r,
             apeiron::ui::colors::kYellow.g,
             apeiron::ui::colors::kYellow.b, 0xFF);

// §5.4 highlight geometry: halo/ring scales off the drawn radius, the
// per-element alphas, and the edge-segment width. The ring (1.3×)
// clears the node body and the halo (1.6×) clears the ring — both well
// outside the hovered halo (radius + 3 px) — so spacing alone already
// separates the highlight from the 4 px selection border drawn tight
// on the node.
constexpr float kHighlightHaloScale = 1.6f;
constexpr float kHighlightRingScale  = 1.3f;
constexpr float kHighlightHaloAlpha = 0.35f;
constexpr float kHighlightRingAlpha = 0.90f;
constexpr float kHighlightEdgeWidth = 3.0f;

// §4.4 9b overlay constants: the spec pins only the 5 s fade — the
// rest are this renderer's documented picks.
constexpr float kOverlayDurationS = 5.0f;  // spec: "fades over 5 seconds"
constexpr float kPressureDiscScale = 1.1f;   // disc radius = drawn radius × 1.1
constexpr float kPressureDiscAlpha = 0.55f;   // translucent fill over the node
constexpr float kRiverAlpha      = 0.40f;    // translucent stroke over the edge
constexpr float kParticleRadius  = 2.0f;     // §4.4 "small dots"
constexpr float kParticleAlpha    = 0.85f;    // bright enough to read on rivers
// Particle speed, in edge-lengths per second: a base drift even a
// barely-alive edge keeps, plus a log2(1+conductivity) term from the
// same scaling family the river widths use — a cond=1 edge is crossed
// in ~2 s, a cond=15 corridor edge in ~0.6 s.
constexpr float kParticleSpeedBase  = 0.15f;
constexpr float kParticleSpeedScale = 0.35f;
// Golden-ratio phase seed: frac(φ·i) staggers the per-edge phases with
// no RNG and no storage, deterministically across runs.
constexpr float kParticleSeedGolden = 0.6180339887f;
constexpr float kPathWidth = 3.0f;  // §4.4 "thick" polyline

// §4.4 path + particle colors: the path rides the terminal palette's
// kYellow — the same bright marker family the §5.4 highlight
// established — while the particles are kWhite so the moving dots
// read against every Viridis hue (dark purple through bright yellow)
// and against each §4.1.2 edge color.
constexpr ImU32 kPathYellow =
    IM_COL32(apeiron::ui::colors::kYellow.r,
             apeiron::ui::colors::kYellow.g,
             apeiron::ui::colors::kYellow.b, 0xFF);
constexpr ImU32 kParticleWhite =
    IM_COL32(apeiron::ui::colors::kWhite.r,
             apeiron::ui::colors::kWhite.g,
             apeiron::ui::colors::kWhite.b, 0xFF);

/// 9a highlight id→index resolution — the InspectorPanel::node_index_of
/// rule, batched for a whole overlay: snapshot writers keep id ==
/// index, so the direct probe answers the common case with no scan;
/// the first miss (a hand-loaded file need not keep the identity)
/// lazily builds the full id→index map once per call. Unknown ids —
/// kInvalidNode included — resolve to the node count, the same
/// "not found" sentinel the inspector uses.
class NodeIdLookup {
public:
    explicit NodeIdLookup(const core::GraphSnapshot& snap) : snap_{snap} {}

    [[nodiscard]] std::size_t index_of(uint32_t node_id) {
        const std::size_t direct = static_cast<std::size_t>(node_id);
        if (direct < snap_.nodes.size() &&
            snap_.nodes[direct].id == node_id) {
            return direct;
        }
        if (!built_) {
            by_id_.reserve(snap_.nodes.size());
            for (std::size_t i = 0; i < snap_.nodes.size(); ++i) {
                by_id_[snap_.nodes[i].id] = i;
            }
            built_ = true;
        }
        const auto it = by_id_.find(node_id);
        return it == by_id_.end() ? snap_.nodes.size() : it->second;
    }

private:
    const core::GraphSnapshot& snap_;
    std::unordered_map<uint32_t, std::size_t> by_id_;
    bool built_ = false;
};

ImU32 edge_color(uint8_t type) {
    switch (static_cast<apeiron::core::EdgeType>(type)) {
        case apeiron::core::EdgeType::Original:
            return kEdgeOriginal;
        case apeiron::core::EdgeType::HNSW:
            return kEdgeHnsw;
        case apeiron::core::EdgeType::Hallucinated:
            return kEdgeHallucinated;
        case apeiron::core::EdgeType::Physarum:
            return kEdgePhysarum;
        case apeiron::core::EdgeType::Manual:
            return kEdgeManual;
    }
    return kEdgeOriginal;
}

/// Scale a color's alpha byte by a LOD blend weight (§4.1.4 fades).
ImU32 with_alpha(ImU32 col, float alpha) {
    const auto scaled = static_cast<ImU32>(
        static_cast<float>((col >> 24) & 0xFFu) * std::clamp(alpha, 0.0f, 1.0f));
    return (col & 0x00FFFFFFu) | (scaled << 24);
}

/// Community fill color: reuse the Braille renderer's golden-ratio hue walk
/// so terminal and GUI palettes agree.
ImU32 node_fill(const core::GraphSnapshot::Node& node) {
    const auto c = apeiron::ui::community_color(node.community);
    return IM_COL32(c.r, c.g, c.b, 0xE0);
}

/// First max_len bytes of `text`, cut back to a UTF-8 character boundary
/// (the GraphSnapshot::clip_snippet rule, which is file-local there).
[[nodiscard]] std::string clip_utf8(std::string_view text,
                                    std::size_t max_len) {
    if (text.size() <= max_len) return std::string(text);
    std::size_t cut = max_len;
    while (cut > 0 &&
           (static_cast<unsigned char>(text[cut]) & 0xC0u) == 0x80u) {
        --cut;
    }
    return std::string(text.substr(0, cut));
}

/// `text` clipped to max_len bytes with a trailing "..." marker.
[[nodiscard]] std::string ellipsize(std::string_view text,
                                    std::size_t max_len) {
    if (text.size() <= max_len) return std::string(text);
    std::string out = clip_utf8(text, max_len);
    out += "...";
    return out;
}

/// §4.1.1: label text is the label field or (when empty) the snippet.
/// The detail band clips to options.label_max_chars; the close-up band
/// shows full labels (the snippet fallback stays clipped).
[[nodiscard]] std::string label_text(const core::GraphSnapshot::Node& node,
                                     GraphRenderer::LodBand band,
                                     const GraphRenderer::Options& options) {
    const std::string_view primary = node.label.empty()
                                         ? std::string_view{node.snippet}
                                         : std::string_view{node.label};
    if (primary.empty()) return {};
    if (band == GraphRenderer::LodBand::RichDetail) {
        return node.label.empty() ? ellipsize(primary, kRichSnippetMax)
                                 : std::string{primary};
    }
    return ellipsize(
        primary, static_cast<std::size_t>(options.label_max_chars));
}

/// One dashed segment run along the edge (§4.1.2: hallucinated links).
void add_dashed_line(ImDrawList* dl, const ImVec2& a, const ImVec2& b,
                     ImU32 color, float thickness, float dash, float gap) {
    const float dx = b.x - a.x;
    const float dy = b.y - a.y;
    const float len = std::sqrt(dx * dx + dy * dy);
    if (len < 0.5f) {
        dl->AddLine(a, b, color, thickness);
        return;
    }
    const float stride = dash + gap;
    // A stride under a pixel (or zero, negative, NaN) would never finish the
    // loop below, or draw millions of segments per edge: draw it solid.
    if (!GraphRenderer::dash_pattern_usable(dash, gap)) {
        dl->AddLine(a, b, color, thickness);
        return;
    }
    const float ux = dx / len;
    const float uy = dy / len;
    for (float t = 0.0f; t < len; t += stride) {
        const float seg_end = std::min(t + dash, len);
        dl->AddLine(ImVec2(a.x + ux * t, a.y + uy * t),
                   ImVec2(a.x + ux * seg_end, a.y + uy * seg_end),
                   color, thickness);
    }
}

float cross(const ImVec2& o, const ImVec2& a, const ImVec2& b) {
    return (a.x - o.x) * (b.y - o.y) - (a.y - o.y) * (b.x - o.x);
}

/// Andrew's monotone chain: the convex hull of the community's node
/// positions, for the §4.1.4 extreme-overview blobs. Fewer than three
/// points (or fully collinear sets) come back too small to fill — callers
/// blob those as dots instead.
[[nodiscard]] std::vector<ImVec2> convex_hull(std::vector<ImVec2> points) {
    if (points.size() < 3) return points;
    std::sort(points.begin(), points.end(),
              [](const ImVec2& a, const ImVec2& b) {
                  return a.x < b.x || (a.x == b.x && a.y < b.y);
              });
    std::vector<ImVec2> hull(2 * points.size());
    std::size_t k = 0;
    // Lower hull.
    for (std::size_t i = 0; i < points.size(); ++i) {
        while (k >= 2 && cross(hull[k - 2], hull[k - 1], points[i]) <= 0.0f) {
            --k;
        }
        hull[k++] = points[i];
    }
    // Upper hull, back to (but excluding) the leftmost point.
    const std::size_t lower_bound = k + 1;
    std::size_t i = points.size() - 1;
    while (i-- > 0) {
        while (k >= lower_bound &&
               cross(hull[k - 2], hull[k - 1], points[i]) <= 0.0f) {
            --k;
        }
        hull[k++] = points[i];
    }
    hull.resize(k - 1);  // the trailing point repeats hull[0]
    return hull;
}

} // namespace

uint32_t GraphRenderer::pick_node(
    const core::GraphSnapshot& snap, const Camera2D& camera,
    float origin_x, float origin_y, float viewport_w, float viewport_h,
    float sx, float sy) {
    return pick_node(snap, camera, origin_x, origin_y, viewport_w, viewport_h,
                    sx, sy, Options{});
}

uint32_t GraphRenderer::pick_node(
    const core::GraphSnapshot& snap, const Camera2D& camera,
    float /*origin_x*/, float /*origin_y*/, float viewport_w,
    float viewport_h, float sx, float sy, const Options& options) {
    // §4.1.4: below the blobs threshold no individual node is rendered,
    // so none is pickable.
    if (lod_band(camera.zoom, options) == LodBand::CommunityBlobs) {
        return UINT32_MAX;
    }
    // §7.1: culled nodes are not drawn, so they are not pickable either.
    std::vector<uint8_t> node_visible;
    mark_visible_nodes(snap.nodes, options.max_visible_nodes, node_visible);
    // Topmost = highest node id wins ties, scanning downward. The pick
    // radius covers both adjacent LOD representations (the clamped dot
    // and the degree-scaled circle), so a node that is visible in a
    // blend frame is never missed.
    for (uint32_t i = static_cast<uint32_t>(snap.nodes.size()); i-- > 0;) {
        if (i >= node_visible.size() || node_visible[i] == 0) continue;
        const auto& node = snap.nodes[i];
        const Vec2 sp = camera.world_to_screen(node.pos_x, node.pos_y,
                                             Vec2{viewport_w, viewport_h});
        const float r =
            std::max(node_radius(node, options) * camera.zoom,
                     drawn_radius(node, camera.zoom, options)) +
            options.pick_slop;
        const float ddx = sp.x - sx;
        const float ddy = sp.y - sy;
        if (ddx * ddx + ddy * ddy <= r * r) return node.id;
    }
    return UINT32_MAX;
}

void GraphRenderer::step_lod_blend_(float zoom) const {
    const LodBand band = lod_band(zoom, options_);
    const bool targets[kLodFeatureCount] = {
        band == LodBand::CommunityBlobs,
        band == LodBand::DotPlot,
        band >= LodBand::FullGraph,
        band >= LodBand::LabeledGraph,
        band == LodBand::RichDetail,
    };
    if (!lod_blend_init_) {
        // First frame: snap to the band (no fade-in from black).
        for (std::size_t i = 0; i < kLodFeatureCount; ++i) {
            auto& track = lod_blend_[i];
            track.value = track.target = targets[i] ? 1.0f : 0.0f;
            track.elapsed = options_.blend_frames;
        }
        lod_blend_init_ = true;
    }
    for (std::size_t i = 0; i < kLodFeatureCount; ++i) {
        auto& track = lod_blend_[i];
        const float target = targets[i] ? 1.0f : 0.0f;
        if (track.target != target) {
            track.target = target;
            track.start = track.value;
            track.elapsed = 0;
        }
        if (track.elapsed < options_.blend_frames) {
            ++track.elapsed;
            track.value = blend_weight(track.start, track.target,
                                     track.elapsed, options_.blend_frames);
        } else {
            track.value = track.target;
        }
    }
}

void GraphRenderer::render(ImDrawList* dl, const core::GraphSnapshot& snap,
                           const Camera2D& camera, float origin_x,
                           float origin_y, float viewport_w, float viewport_h,
                           uint32_t selected, uint32_t hovered,
                           const ReplayInsertions* inserts,
                           uint64_t replay_head_us) const {
    const Vec2 viewport{viewport_w, viewport_h};
    const LodBand band = lod_band(camera.zoom, options_);

    // §4.1.4: one blend step per frame; weights [0,1] per feature.
    step_lod_blend_(camera.zoom);
    const float w_blobs =
        lod_blend_[static_cast<std::size_t>(LodFeature::Blobs)].value;
    const float w_dots =
        lod_blend_[static_cast<std::size_t>(LodFeature::Dots)].value;
    const float w_graph =
        lod_blend_[static_cast<std::size_t>(LodFeature::Graph)].value;
    const float w_labels =
        lod_blend_[static_cast<std::size_t>(LodFeature::Labels)].value;
    const float w_rich =
        lod_blend_[static_cast<std::size_t>(LodFeature::Rich)].value;

    // §7.1 visibility caps: the node bitmap (highest degrees survive
    // past the node cap) + the edge weight gate + the hard edge counter
    // (pick_node rebuilds the same bitmap so picking agrees with what
    // is on screen).
    std::vector<uint8_t> node_visible;
    mark_visible_nodes(snap.nodes, options_.max_visible_nodes, node_visible);
    const float weight_cutoff =
        edge_weight_cutoff(snap.edges, options_.max_visible_edges);
    uint32_t edges_drawn = 0;

    // -- §4.1.4 extreme overview: communities as colored hulls -----------
    if (w_blobs > 0.0f && !snap.nodes.empty()) {
        std::unordered_map<uint32_t, std::vector<ImVec2>> by_community;
        by_community.reserve(snap.nodes.size());
        for (std::size_t i = 0; i < snap.nodes.size(); ++i) {
            if (node_visible[i] == 0) continue;
            const auto& node = snap.nodes[i];
            const Vec2 sp = camera.world_to_screen(node.pos_x, node.pos_y,
                                                   viewport);
            by_community[node.community].emplace_back(origin_x + sp.x,
                                                      origin_y + sp.y);
        }
        for (auto& [community, points] : by_community) {
            const auto c = apeiron::ui::community_color(community);
            const ImU32 fill =
                with_alpha(IM_COL32(c.r, c.g, c.b, 0x50), w_blobs);
            const ImU32 outline =
                with_alpha(IM_COL32(c.r, c.g, c.b, 0xA0), w_blobs);
            std::vector<ImVec2> hull = convex_hull(std::move(points));
            if (hull.size() < 3) {
                // Degenerate community (1–2 nodes / collinear): blob dots.
                for (const ImVec2& p : hull) {
                    dl->AddCircleFilled(p, 4.0f, fill, 8);
                }
                continue;
            }
            dl->AddConvexPolyFilled(hull.data(),
                                    static_cast<int>(hull.size()), fill);
            dl->AddPolyline(hull.data(), static_cast<int>(hull.size()),
                            outline, ImDrawFlags_Closed, 1.5f);
        }
    }

    // -- §4.1.2 edges (bands with the full graph), later types on top -----
    // Stable order: one type bucket at a time, Original first.
    if (w_graph > 0.0f) {
        for (uint32_t type_bucket = 0; type_bucket < 5; ++type_bucket) {
            for (const auto& edge : snap.edges) {
                if (edge.source >= snap.nodes.size() ||
                    edge.target >= snap.nodes.size()) {
                    continue;  // corrupt snapshot: skip rather than crash
                }
                // §7.1 caps: heaviest edges first, endpoints must both be
                // visible, hard stop once the edge budget is spent.
                if (edge.weight < weight_cutoff) continue;
                if (node_visible[edge.source] == 0 ||
                    node_visible[edge.target] == 0) {
                    continue;
                }
                if (edges_drawn >= options_.max_visible_edges) continue;
                if (static_cast<uint32_t>(edge.type) != type_bucket) continue;
                ++edges_drawn;
                const auto& na = snap.nodes[edge.source];
                const auto& nb = snap.nodes[edge.target];
                const Vec2 sa = camera.world_to_screen(na.pos_x, na.pos_y,
                                                       viewport);
                const Vec2 sb = camera.world_to_screen(nb.pos_x, nb.pos_y,
                                                       viewport);
                const ImVec2 pa{origin_x + sa.x, origin_y + sa.y};
                const ImVec2 pb{origin_x + sb.x, origin_y + sb.y};
                // Phase 10 (§5.5 deliverable 1): an edge the replayed
                // events inserted draws at CH-score-scaled opacity,
                // fading in over kInsertFadeUs of engine time from
                // its own event's instant. A miss — or no map at
                // all, the everyday call — keeps the pre-phase-10
                // segment alpha untouched.
                float edge_alpha = w_graph;
                if (inserts != nullptr && !inserts->empty()) {
                    const auto inserted = inserts->find(
                        replay_insertion_key(edge.source, edge.target));
                    if (inserted != inserts->end()) {
                        edge_alpha *= insert_opacity(
                            inserted->second.score, replay_head_us,
                            inserted->second.event_us);
                    }
                }
                const ImU32 color =
                    with_alpha(edge_color(edge.type), edge_alpha);
                if (edge.type ==
                    static_cast<uint8_t>(apeiron::core::EdgeType::
                                             Hallucinated)) {
                    add_dashed_line(dl, pa, pb, color, 1.5f,
                                    options_.dash_length, options_.dash_gap);
                } else if (edge.type ==
                           static_cast<uint8_t>(apeiron::core::EdgeType::
                                                    Physarum)) {
                    const float width =
                        options_.edge_width_base +
                        std::log2(1.0f + edge.conductivity) *
                            options_.physarum_width_scale;
                    // §4.1.2 "Solid, glow": a translucent cyan underlay,
                    // then the conductivity-scaled river on top.
                    dl->AddLine(pa, pb,
                                with_alpha(kEdgePhysarum, edge_alpha * 0.25f),
                                width * 2.5f);
                    dl->AddLine(pa, pb, color, width);
                } else {
                    dl->AddLine(pa, pb, color, options_.edge_width_base);
                }
                // §4.1.4 rich detail: edge weight annotations.
                if (w_rich > 0.0f) {
                    char text[16];
                    std::snprintf(text, sizeof text, "%.2f",
                                  static_cast<double>(edge.weight));
                    dl->AddText(
                        ImVec2((pa.x + pb.x) * 0.5f + 2.0f,
                               (pa.y + pb.y) * 0.5f - 14.0f),
                        with_alpha(IM_COL32(0xB8, 0xB8, 0xC0, 0xFF), w_rich),
                        text);
                }
            }
        }
    }

    // -- §4.1.1 nodes -------------------------------------------------------
    // Diamond-overlay flags: which nodes have hallucinated links
    // (indices parallel to snap.nodes; corrupt edge ids skipped).
    std::vector<uint8_t> has_hallucinated;
    if (w_graph > 0.0f && !snap.nodes.empty()) {
        has_hallucinated.assign(snap.nodes.size(), 0);
        for (const auto& edge : snap.edges) {
            if (edge.source >= snap.nodes.size() ||
                edge.target >= snap.nodes.size()) {
                continue;
            }
            if (edge.type ==
                static_cast<uint8_t>(apeiron::core::EdgeType::
                                         Hallucinated)) {
                has_hallucinated[edge.source] = 1;
                has_hallucinated[edge.target] = 1;
            }
        }
    }
    uint32_t node_index = 0;
    for (const auto& node : snap.nodes) {
        // §7.1 node cap: culled nodes draw nothing in any band.
        if (node_visible[node_index] == 0) {
            ++node_index;
            continue;
        }
        const Vec2 sp =
            camera.world_to_screen(node.pos_x, node.pos_y, viewport);
        const ImVec2 center{origin_x + sp.x, origin_y + sp.y};
        const float circle_r = node_radius(node, options_) * camera.zoom;

        // §4.1.4 overview band: plain community dots, 2–4 px.
        if (w_dots > 0.0f) {
            const float dot_r = std::clamp(circle_r, options_.dot_radius_min,
                                          options_.dot_radius_max);
            dl->AddCircleFilled(center, dot_r, with_alpha(node_fill(node), w_dots),
                                 8);
        }

        // §4.1.4 full-graph bands: circles + the §4.1.1 encodings.
        if (w_graph > 0.0f) {
            dl->AddCircleFilled(center, circle_r,
                                with_alpha(node_fill(node), w_graph), 24);
            const auto border_col =
                sheaf_border_color(node.sheaf_score, options_);
            const float border_w = node.id == selected
                                       ? options_.selected_border
                                       : options_.border_width;
            dl->AddCircle(
                center, circle_r,
                with_alpha(IM_COL32(border_col.r, border_col.g, border_col.b, 0xFF),
                          w_graph),
                24, border_w);
            if (node.id == hovered) {
                // §4.1.1: semi-transparent white halo.
                dl->AddCircle(center, circle_r + 3.0f,
                              with_alpha(IM_COL32(0xFF, 0xFF, 0xFF, 0x60),
                                        w_graph),
                              24, 2.0f);
            }
            if (node_index < has_hallucinated.size() &&
                has_hallucinated[node_index] != 0) {
                // §4.1.1: small diamond overlay at the center, in the
                // hallucinated-link color.
                const float s =
                    std::clamp(circle_r * 0.5f, 2.0f, 4.0f);
                dl->AddQuadFilled(
                    ImVec2(center.x, center.y - s),
                    ImVec2(center.x + s, center.y),
                    ImVec2(center.x, center.y + s),
                    ImVec2(center.x - s, center.y),
                    with_alpha(kEdgeHallucinated, w_graph));
            }
        }

        // §4.1.4 detail band: node labels (§4.1.1: label or snippet).
        if (w_labels > 0.0f && circle_r > 2.0f) {
            const std::string text = label_text(node, band, options_);
            if (!text.empty()) {
                dl->AddText(
                    ImVec2(center.x + circle_r + 2.0f, center.y - 7.0f),
                    with_alpha(IM_COL32(0xD0, 0xD0, 0xD0, 0xFF), w_labels),
                    text.c_str());
            }
        }

        // §4.1.4 close-up: snippet on hover.
        if (w_rich > 0.0f && node.id == hovered && !node.snippet.empty()) {
            const std::string snippet =
                ellipsize(node.snippet, kRichSnippetMax);
            dl->AddText(
                ImVec2(center.x + circle_r + 2.0f, center.y + 7.0f),
                with_alpha(IM_COL32(0x9A, 0x9A, 0xA8, 0xFF), w_rich),
                snippet.c_str());
        }
        ++node_index;
    }
}

void GraphRenderer::render(ImDrawList* dl, const core::GraphSnapshot& snap,
                           const Camera2D& camera, float origin_x,
                           float origin_y, float viewport_w, float viewport_h,
                           uint32_t selected, uint32_t hovered,
                           const FeatureHighlight* highlight,
                           const ReplayInsertions* inserts,
                           uint64_t replay_head_us) const {
    // Base scene first — the overlay must sit on top of the edges and
    // nodes — and the delegated call owns this frame's single LOD blend
    // step; the overlay below only reads state, it never steps again.
    render(dl, snap, camera, origin_x, origin_y, viewport_w, viewport_h,
           selected, hovered, inserts, replay_head_us);
    if (highlight == nullptr || highlight->empty()) return;

    // §4.1.4 hard-band gates, folded with the per-list emptiness so a
    // gated or contentless overlay costs nothing at all.
    const bool draw_nodes =
        node_highlight_visible(camera.zoom, options_) &&
        !highlight->nodes.empty();
    const bool draw_edges =
        edge_highlight_visible(camera.zoom, options_) &&
        !highlight->edges.empty();
    if (!draw_nodes && !draw_edges) return;

    const Vec2 viewport{viewport_w, viewport_h};

    // §7.1: the base render culled low-degree nodes past the node cap
    // this frame; the overlay recomputes the same deterministic marks
    // per call (the pick_node precedent — base-render behavior is
    // untouched) so a halo or segment never floats where the base
    // scene drew nothing.
    std::vector<uint8_t> node_visible;
    mark_visible_nodes(snap.nodes, options_.max_visible_nodes, node_visible);
    NodeIdLookup lookup{snap};

    // -- §5.4 node highlight: translucent halo + crisp ring ----------
    // drawn_radius() picks the representation the current band draws
    // (clamped dot vs degree-scaled circle), so the halo tracks the
    // node the viewer actually sees.
    if (draw_nodes) {
        for (const uint32_t id : highlight->nodes) {
            const std::size_t ni = lookup.index_of(id);
            if (ni >= snap.nodes.size() || node_visible[ni] == 0) {
                continue;  // unknown id, or culled by the §7.1 cap
            }
            const auto& node = snap.nodes[ni];
            const Vec2 sp = camera.world_to_screen(node.pos_x, node.pos_y,
                                                   viewport);
            const ImVec2 center{origin_x + sp.x, origin_y + sp.y};
            const float r = drawn_radius(node, camera.zoom, options_);
            dl->AddCircleFilled(
                center, r * kHighlightHaloScale,
                with_alpha(kHighlightYellow, kHighlightHaloAlpha), 24);
            dl->AddCircle(center, r * kHighlightRingScale,
                         with_alpha(kHighlightYellow, kHighlightRingAlpha),
                         24, 2.0f);
        }
    }

    // -- §5.4 edge highlight: a straight 3 px kYellow segment on top of
    //    everything --------------------------------------------------
    // Pairs speak node ids resolved like the node list; §5.4 records
    // simplex vertex pairs, which need not exist in snap.edges, so the
    // segment is drawn pos-to-pos with the base edges' own
    // world→screen transform and origin offset (the base edges'
    // viewport clipping — ImGui's clip rect — applies here too).
    if (draw_edges) {
        for (const auto& pair : highlight->edges) {
            const std::size_t ia = lookup.index_of(pair.first);
            const std::size_t ib = lookup.index_of(pair.second);
            if (ia >= snap.nodes.size() || ib >= snap.nodes.size() ||
                node_visible[ia] == 0 || node_visible[ib] == 0) {
                continue;  // unknown id, or culled by the §7.1 cap
            }
            const auto& na = snap.nodes[ia];
            const auto& nb = snap.nodes[ib];
            const Vec2 sa = camera.world_to_screen(na.pos_x, na.pos_y,
                                                   viewport);
            const Vec2 sb = camera.world_to_screen(nb.pos_x, nb.pos_y,
                                                   viewport);
            dl->AddLine(ImVec2{origin_x + sa.x, origin_y + sa.y},
                        ImVec2{origin_x + sb.x, origin_y + sb.y},
                        kHighlightYellow, kHighlightEdgeWidth);
        }
    }
}

void GraphRenderer::render(ImDrawList* dl, const core::GraphSnapshot& snap,
                          const Camera2D& camera, float origin_x,
                          float origin_y, float viewport_w, float viewport_h,
                          uint32_t selected, uint32_t hovered,
                          const FeatureHighlight* highlight,
                          const PhysarumFrame& physarum,
                          const ReplayInsertions* inserts,
                          uint64_t replay_head_us) const {
    // Base scene + 9a highlight first — the §4.4 layers must sit on
    // top of both — and the delegated call owns this frame's single
    // LOD blend step; the overlay below only reads state.
    render(dl, snap, camera, origin_x, origin_y, viewport_w, viewport_h,
           selected, hovered, highlight, inserts, replay_head_us);
    if (physarum.data == nullptr || physarum.data->empty()) return;
    const PhysarumOverlay& overlay = *physarum.data;

    // §4.4 transient: linear fade over five seconds; once fully faded
    // nothing draws (the particle phases simply freeze in place — see
    // particle_pos_ — until the next solve's overlay arrives).
    const float alpha = overlay_alpha(physarum.age_s, kOverlayDurationS);
    if (alpha <= 0.0f) return;

    // §4.1.4 hard-band gates, the 9a overlay precedent: discs only in
    // node-bearing bands, the three edge-like layers only where the
    // base render draws edges.
    const bool draw_nodes =
        node_highlight_visible(camera.zoom, options_);
    const bool draw_edges =
        edge_highlight_visible(camera.zoom, options_);
    if (!draw_nodes && !draw_edges) return;

    const Vec2 viewport{viewport_w, viewport_h};

    // §7.1: recompute the same deterministic visibility marks the
    // base render used this frame (the pick_node precedent) so an
    // overlay element never floats where the base scene drew nothing.
    std::vector<uint8_t> node_visible;
    mark_visible_nodes(snap.nodes, options_.max_visible_nodes, node_visible);
    NodeIdLookup lookup{snap};

    // Pressure normalization range, over whatever entries the overlay
    // carries (empty() above guarantees at least one).
    const auto [pmin_it, pmax_it] =
        std::minmax_element(overlay.pressures.begin(),
                            overlay.pressures.end());
    const float pmin = *pmin_it;
    const float pmax = *pmax_it;

    // River hue range: the overlay's own peak conductivity. The width
    // law below reads the raw conductivity; the hue shares the same
    // clamp-normalize law on [0, peak] (pressure_t) so a wide river
    // is also a warm one — one encoding per edge.
    float cond_peak = 0.0f;
    for (const float cond : overlay.edge_conductivity) {
        cond_peak = std::max(cond_peak, cond);
    }

    // -- §4.4 rivers: conductivity-scaled Viridis strokes over edges -
    // Width follows the base Physarum edge family (log2(1+cond) on
    // the same options), so app-configured widths and the base rivers
    // keep one scale. Truly dead edges (cond <= 0) carry no river at
    // all; anything above zero shades by its share of the peak.
    if (draw_edges) {
        for (std::size_t ei = 0; ei < snap.edges.size(); ++ei) {
            if (ei >= overlay.edge_conductivity.size()) {
                break;  // stale overlay: no later edge can align either
            }
            const auto& edge = snap.edges[ei];
            if (edge.source >= snap.nodes.size() ||
                edge.target >= snap.nodes.size()) {
                continue;  // corrupt snapshot: skip rather than crash
            }
            if (node_visible[edge.source] == 0 ||
                node_visible[edge.target] == 0) {
                continue;  // §7.1: no river over a culled endpoint
            }
            const float cond = overlay.edge_conductivity[ei];
            if (cond <= 0.0f) continue;
            const auto& na = snap.nodes[edge.source];
            const auto& nb = snap.nodes[edge.target];
            const Vec2 sa = camera.world_to_screen(na.pos_x, na.pos_y,
                                                   viewport);
            const Vec2 sb = camera.world_to_screen(nb.pos_x, nb.pos_y,
                                                   viewport);
            const float width =
                options_.edge_width_base +
                std::log2(1.0f + cond) *
                    options_.physarum_width_scale;
            const apeiron::ui::Color tint =
                viridis(pressure_t(cond, 0.0f, cond_peak));
            dl->AddLine(ImVec2{origin_x + sa.x, origin_y + sa.y},
                        ImVec2{origin_x + sb.x, origin_y + sb.y},
                        with_alpha(IM_COL32(tint.r, tint.g, tint.b, 0xFF),
                                  kRiverAlpha * alpha),
                        width);
        }
    }

    // -- §4.4 pressure field: translucent Viridis discs over nodes ----
    // drawn_radius() picks the representation the current band draws
    // (clamped dot vs degree-scaled circle), so the disc hugs the
    // node the viewer actually sees.
    if (draw_nodes) {
        for (std::size_t i = 0; i < snap.nodes.size(); ++i) {
            if (i >= overlay.pressures.size()) {
                break;  // stale overlay: no later node can align either
            }
            if (node_visible[i] == 0) continue;  // §7.1 node cap
            const auto& node = snap.nodes[i];
            const apeiron::ui::Color c =
                viridis(pressure_t(overlay.pressures[i], pmin, pmax));
            const Vec2 sp = camera.world_to_screen(node.pos_x, node.pos_y,
                                                   viewport);
            const ImVec2 center{origin_x + sp.x, origin_y + sp.y};
            dl->AddCircleFilled(
                center, drawn_radius(node, camera.zoom, options_) *
                           kPressureDiscScale,
                with_alpha(IM_COL32(c.r, c.g, c.b, 0xFF),
                          kPressureDiscAlpha * alpha),
                24);
        }
    }

    // -- §4.4 flow particles: kWhite dots riding the pressure gradient
    if (draw_edges) {
        // Renderer-owned phases, one per snapshot edge, sized lazily on
        // first use (see particle_pos_ for the seed + freeze policy).
        if (particle_pos_.size() != snap.edges.size()) {
            particle_pos_.resize(snap.edges.size());
            for (std::size_t i = 0; i < particle_pos_.size(); ++i) {
                particle_pos_[i] = std::fmod(
                    kParticleSeedGolden * static_cast<float>(i), 1.0f);
            }
        }
        for (std::size_t ei = 0; ei < snap.edges.size(); ++ei) {
            if (ei >= overlay.edge_conductivity.size()) {
                break;  // stale overlay: no later edge can align either
            }
            const auto& edge = snap.edges[ei];
            if (edge.source >= snap.nodes.size() ||
                edge.target >= snap.nodes.size()) {
                continue;  // corrupt snapshot: skip rather than crash
            }
            // Direction reads both endpoint pressures, so the overlay
            // must cover them; a partial field has nothing to say.
            if (edge.source >= overlay.pressures.size() ||
                edge.target >= overlay.pressures.size()) {
                continue;
            }
            if (node_visible[edge.source] == 0 ||
                node_visible[edge.target] == 0) {
                continue;  // §7.1: no particle over a culled endpoint
            }
            const float cond = overlay.edge_conductivity[ei];
            if (!alive_edge(cond)) continue;
            const float speed = kParticleSpeedBase +
                                kParticleSpeedScale *
                                    std::log2(1.0f + cond);
            particle_pos_[ei] =
                particle_step(particle_pos_[ei], speed, physarum.dt_s);
            // Flow runs high pressure → low; equal endpoints would sit
            // still, so ties fall to edge-index parity — the motion
            // stays visible on flat stretches of the field.
            const float pressure_a = overlay.pressures[edge.source];
            const float pressure_b = overlay.pressures[edge.target];
            const bool forward =
                pressure_a > pressure_b ||
                (pressure_a == pressure_b && (ei % 2u) == 0u);
            const auto& upstream =
                forward ? snap.nodes[edge.source]
                        : snap.nodes[edge.target];
            const auto& downstream =
                forward ? snap.nodes[edge.target]
                        : snap.nodes[edge.source];
            const Vec2 su = camera.world_to_screen(upstream.pos_x,
                                                    upstream.pos_y,
                                                    viewport);
            const Vec2 sd = camera.world_to_screen(downstream.pos_x,
                                                    downstream.pos_y,
                                                    viewport);
            const float t = particle_pos_[ei];
            dl->AddCircleFilled(
                ImVec2{origin_x + su.x + (sd.x - su.x) * t,
                       origin_y + su.y + (sd.y - su.y) * t},
                kParticleRadius,
                with_alpha(kParticleWhite, kParticleAlpha * alpha), 8);
        }
    }

    // -- §4.4 path: the primary path as a bright chain on top of all -
    // Path entries are node ids (source → sink) resolved like the
    // highlight's node list; consecutive resolved pairs draw thick
    // kYellow segments, skipping unknown or culled endpoints.
    if (draw_edges && !overlay.path.empty()) {
        for (std::size_t k = 1; k < overlay.path.size(); ++k) {
            const std::size_t ia = lookup.index_of(overlay.path[k - 1]);
            const std::size_t ib = lookup.index_of(overlay.path[k]);
            if (ia >= snap.nodes.size() || ib >= snap.nodes.size() ||
                node_visible[ia] == 0 || node_visible[ib] == 0) {
                continue;  // unknown id, or culled by the §7.1 cap
            }
            const auto& na = snap.nodes[ia];
            const auto& nb = snap.nodes[ib];
            const Vec2 sa = camera.world_to_screen(na.pos_x, na.pos_y,
                                                   viewport);
            const Vec2 sb = camera.world_to_screen(nb.pos_x, nb.pos_y,
                                                   viewport);
            dl->AddLine(ImVec2{origin_x + sa.x, origin_y + sa.y},
                        ImVec2{origin_x + sb.x, origin_y + sb.y},
                        with_alpha(kPathYellow, alpha), kPathWidth);
        }
    }
}

} // namespace apeiron::viz
