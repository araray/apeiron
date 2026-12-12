// include/apeiron/viz/GraphExport.hpp
// ============================================================================
// Apeiron — GraphExport (viz spec phase 10 item 4: export)
// ============================================================================
//
// One-way export of a frozen core::GraphSnapshot for external tools:
//   - to_graphml(): a GraphML 1.0 document (yEd/NetworkX/Gephi) —
//     nodes as label/snippet/community/degree/sheaf_score/x/y keys, edges
//     as weight/conductivity/length/type keys.
//   - to_gexf(): a GEXF 1.3 document (Gephi) — the same fields as
//     attvalues, layout as viz:position, edge weight on the native weight
//     attribute, meta lastmodifieddate stamped from the snapshot's own
//     timestamp (UTC date, never a wall clock, so output is
//     golden-testable).
//   - save_snapshot(): the native .aprn-snap MessagePack image built by
//     core write_msgpack_bytes — byte-identical to what
//     GraphSnapshot::write_msgpack writes, so from_msgpack_bytes (wire)
//     and read_msgpack (file) both restore it.
//   - write_png(): the screenshot encoder — raw RGB bytes in, .png out.
//     No SDL type appears in the signature on purpose: the
//     SDL_RenderReadPixels call site is one thin function in the app
//     (main_viz.cpp), while the encoder itself stays pure so the
//     GUI-less suite can drive it with synthetic pixels.
//
// Snapshot-wide conventions every viz reader already follows, applied to
// all four writers:
//   - Node identity is the node's id field; snapshot edges speak node
//     INDICES (the snap.nodes[edge.source] convention), so the graph
//     writers resolve edge endpoints through the endpoint nodes' ids.
//   - Corrupt edges (an endpoint >= nodes.size()) are skipped, never
//     fatal.
//   - Non-finite floats have no XML number form: the attribute is
//     omitted entirely (a missing value claims nothing; the JSON
//     writer's "null" token would not be a number here).
//
// ImGui-free. The string builders and save_snapshot link in every tree
// (compiled into the always-built apeiron_viz_core layer, Camera2D's
// home); stb_image_write is fetched only under APEIRON_BUILD_VIZ, and
// only there does APEIRON_HAS_STB_IMAGE_WRITE reach this header's users
// through apeiron_viz_core — a GUI-less tree gets write_png()'s honest
// false instead of a link trap.
//
// ============================================================================
#pragma once

#include "apeiron/core/GraphSnapshot.hpp"

#include <cstdint>
#include <filesystem>
#include <span>
#include <string>
#include <string_view>

namespace apeiron::viz {

/// XML 1.0 escape of text usable as element content or a double-quoted
/// attribute value: & < > " ' become their named entities; C0 control
/// bytes other than tab/newline/CR are dropped (the XML 1.0 Char
/// production forbids them, and clipped labels can carry them); every other
/// byte, UTF-8 payload included, passes through untouched.
[[nodiscard]] std::string xml_escape(std::string_view text);

/// GraphML 1.0 document for `snap` (see the file header for the key
/// set and the corrupt-edge/non-finite conventions).
[[nodiscard]] std::string to_graphml(const core::GraphSnapshot& snap);

/// GEXF 1.3 document for `snap` (see the file header for the attribute
/// set and the corrupt-edge/non-finite conventions).
[[nodiscard]] std::string to_gexf(const core::GraphSnapshot& snap);

/// Write the snapshot as its native .aprn-snap MessagePack image through
/// core write_msgpack_bytes. Throws std::runtime_error on open/write
/// failure — the void-returning-IO writer precedent
/// (GraphSnapshot::write_msgpack).
void save_snapshot(const core::GraphSnapshot& snap,
                   const std::filesystem::path& path);

/// Encode `rgb` (3 bytes per pixel, width-major rows, no row padding) as
/// a PNG file. false on every refusal — degenerate dimensions, a buffer
/// that does not match width * height * 3, an unwritable path, or a tree
/// built without APEIRON_HAS_STB_IMAGE_WRITE (stb_image_write is
/// fetched only in APEIRON_BUILD_VIZ trees).
[[nodiscard]] bool write_png(std::span<const std::uint8_t> rgb,
                            int width, int height,
                            const std::filesystem::path& path);

} // namespace apeiron::viz
