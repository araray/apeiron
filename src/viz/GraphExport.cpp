// src/viz/GraphExport.cpp
// ============================================================================
// Apeiron — GraphExport implementation (viz spec phase 10 item 4: export)
// ============================================================================
//
// The pure builders behind include/apeiron/viz/GraphExport.hpp: two XML
// interchange documents (GraphML 1.0, GEXF 1.3), the native .aprn-snap
// dump (core write_msgpack_bytes + file bytes — the same image
// GraphSnapshot::write_msgpack lands on disk) and the PNG screenshot
// encoder. Numbers reuse util::json_number's shortest round-trip form so
// the documents are golden-testable; see the header for the
// corrupt-edge, node-identity and non-finite conventions.
//
// stb_image_write is compiled here and ONLY here (the single
// STB_IMAGE_WRITE_IMPLEMENTATION TU of the tree), guarded by
// APEIRON_HAS_STB_IMAGE_WRITE so GUI-less trees never need the header
// (CMake fetches it only under APEIRON_BUILD_VIZ).
//
// ============================================================================
#include "apeiron/viz/GraphExport.hpp"

// Shortest round-trip number form (e.g. 0.25f -> "0.25").
#include "apeiron/util/Json.hpp"

#ifdef APEIRON_HAS_STB_IMAGE_WRITE
// stb_image_write's own code trips -Wsign-conversion/-Wconversion in
// its zlib codec's int arithmetic; the suppression has to be active
// while the header parses (the msgpack guard precedent).
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wsign-conversion"
#pragma GCC diagnostic ignored "-Wconversion"
#define STB_IMAGE_WRITE_IMPLEMENTATION
#include <stb_image_write.h>
#pragma GCC diagnostic pop
#endif

#include <chrono>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace apeiron::viz {

namespace {

/// XML number form: util::json_number's shortest round-trip digits, but
/// absent (never the JSON "null" token) for non-finite values — a
/// missing attribute claims nothing (header conventions note).
[[nodiscard]] std::optional<std::string> xml_number(float v) {
    if (!std::isfinite(v)) return std::nullopt;
    return util::json_number(v);
}

/// GEXF meta stamp: the snapshot's own timestamp as a UTC date. Pure
/// calendar math (never a wall clock), so the document is
/// golden-testable; timestamp 0 pins to 1970-01-01.
[[nodiscard]] std::string ymd_utc(std::uint64_t epoch_seconds) {
    using namespace std::chrono;
    const sys_seconds stamp{
        seconds{static_cast<std::int64_t>(epoch_seconds)}};
    const year_month_day ymd{floor<days>(stamp)};
    const auto two = [](unsigned v) {
        return v < 10 ? "0" + std::to_string(v) : std::to_string(v);
    };
    return std::to_string(static_cast<int>(ymd.year())) + "-" +
           two(static_cast<unsigned>(ymd.month())) + "-" +
           two(static_cast<unsigned>(ymd.day()));
}

/// GraphML node reference ("n<id>" — the snapshot's node-identity
/// currency, never the vector index).
[[nodiscard]] std::string graphml_node_id(std::uint32_t id) {
    return "n" + std::to_string(id);
}

/// GraphML node body: the fixed key order label/snippet/community/degree/
/// sheaf_score/x/y; the double fields drop out when non-finite.
void append_graphml_node(std::string& out,
                         const core::GraphSnapshot::Node& node) {
    out += "    <node id=\"" + graphml_node_id(node.id) + "\">\n";
    out += "      <data key=\"d_label\">" + xml_escape(node.label) +
           "</data>\n";
    out += "      <data key=\"d_snippet\">" + xml_escape(node.snippet) +
           "</data>\n";
    out += "      <data key=\"d_community\">" +
           std::to_string(node.community) + "</data>\n";
    out += "      <data key=\"d_degree\">" + std::to_string(node.degree) +
           "</data>\n";
    if (const auto sheaf = xml_number(node.sheaf_score)) {
        out += "      <data key=\"d_sheaf\">" + *sheaf + "</data>\n";
    }
    if (const auto x = xml_number(node.pos_x)) {
        out += "      <data key=\"d_x\">" + *x + "</data>\n";
    }
    if (const auto y = xml_number(node.pos_y)) {
        out += "      <data key=\"d_y\">" + *y + "</data>\n";
    }
    out += "    </node>\n";
}

/// GEXF node body: label on the node element, the fixed attvalue order
/// community/degree/sheaf_score/snippet, viz:position only when both
/// coordinates are finite. Nesting depth mirrors the document: nodes
/// (4) -> node (6) -> attvalues (8) -> attvalue (10).
void append_gexf_node(std::string& out,
                       const core::GraphSnapshot::Node& node) {
    out += "      <node id=\"" + std::to_string(node.id) + "\" label=\"" +
           xml_escape(node.label) + "\">\n";
    out += "        <attvalues>\n";
    out += "          <attvalue for=\"community\" value=\"" +
           std::to_string(node.community) + "\"/>\n";
    out += "          <attvalue for=\"degree\" value=\"" +
           std::to_string(node.degree) + "\"/>\n";
    if (const auto sheaf = xml_number(node.sheaf_score)) {
        out += "          <attvalue for=\"sheaf_score\" value=\"" + *sheaf +
               "\"/>\n";
    }
    out += "          <attvalue for=\"snippet\" value=\"" +
           xml_escape(node.snippet) + "\"/>\n";
    out += "        </attvalues>\n";
    if (const auto x = xml_number(node.pos_x)) {
        if (const auto y = xml_number(node.pos_y)) {
            out += "        <viz:position x=\"" + *x + "\" y=\"" + *y +
                   "\" z=\"0\"/>\n";
        }
    }
    out += "      </node>\n";
}

} // namespace

std::string xml_escape(std::string_view text) {
    std::string out;
    out.reserve(text.size());
    for (const char c : text) {
        switch (c) {
            case '&':  out += "&amp;";   break;
            case '<':  out += "&lt;";    break;
            case '>':  out += "&gt;";    break;
            case '"':  out += "&quot;";  break;
            case '\'': out += "&apos;";  break;
            default: {
                const auto byte = static_cast<unsigned char>(c);
                // XML 1.0's Char production forbids the C0 controls
                // except tab/LF/CR; drop them rather than ship an
                // unparseable document. Everything else, 0x7F and
                // UTF-8 payload included, is a legal character.
                if (byte < 0x20 && byte != '\t' && byte != '\n' &&
                    byte != '\r') {
                    continue;
                }
                out += c;
            }
        }
    }
    return out;
}

std::string to_graphml(const core::GraphSnapshot& snap) {
    std::string out;
    out.reserve(2048 + snap.nodes.size() * 256 + snap.edges.size() * 160);

    out += "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n";
    out += "<graphml xmlns=\"http://graphml.graphdrawing.org/xmlns\""
           " xmlns:xsi=\"http://www.w3.org/2001/XMLSchema-instance\""
           " xsi:schemaLocation=\"http://graphml.graphdrawing.org/xmlns"
           " http://graphml.graphdrawing.org/xmlns/1.0/graphml.xsd\">\n";
    out += "  <key id=\"d_label\" for=\"node\" attr.name=\"label\""
           " attr.type=\"string\"/>\n";
    out += "  <key id=\"d_snippet\" for=\"node\" attr.name=\"snippet\""
           " attr.type=\"string\"/>\n";
    out += "  <key id=\"d_community\" for=\"node\" attr.name=\"community\""
           " attr.type=\"int\"/>\n";
    out += "  <key id=\"d_degree\" for=\"node\" attr.name=\"degree\""
           " attr.type=\"int\"/>\n";
    out += "  <key id=\"d_sheaf\" for=\"node\" attr.name=\"sheaf_score\""
           " attr.type=\"double\"/>\n";
    out += "  <key id=\"d_x\" for=\"node\" attr.name=\"x\""
           " attr.type=\"double\"/>\n";
    out += "  <key id=\"d_y\" for=\"node\" attr.name=\"y\""
           " attr.type=\"double\"/>\n";
    out += "  <key id=\"d_weight\" for=\"edge\" attr.name=\"weight\""
           " attr.type=\"double\"/>\n";
    out += "  <key id=\"d_conductivity\" for=\"edge\""
           " attr.name=\"conductivity\" attr.type=\"double\"/>\n";
    out += "  <key id=\"d_length\" for=\"edge\" attr.name=\"length\""
           " attr.type=\"double\"/>\n";
    out += "  <key id=\"d_type\" for=\"edge\" attr.name=\"type\""
           " attr.type=\"string\"/>\n";
    out += "  <graph id=\"apeiron\" edgedefault=\"undirected\">\n";

    for (const auto& node : snap.nodes) {
        append_graphml_node(out, node);
    }

    for (std::size_t i = 0; i < snap.edges.size(); ++i) {
        const auto& edge = snap.edges[i];
        if (edge.source >= snap.nodes.size() ||
            edge.target >= snap.nodes.size()) {
            continue;  // corrupt snapshot: skip rather than crash
        }
        out += "    <edge id=\"e" + std::to_string(i) + "\" source=\"" +
               graphml_node_id(snap.nodes[edge.source].id) + "\" target=\"" +
               graphml_node_id(snap.nodes[edge.target].id) + "\">\n";
        if (const auto weight = xml_number(edge.weight)) {
            out += "      <data key=\"d_weight\">" + *weight + "</data>\n";
        }
        if (const auto conductivity = xml_number(edge.conductivity)) {
            out += "      <data key=\"d_conductivity\">" + *conductivity +
                   "</data>\n";
        }
        if (const auto length = xml_number(edge.length)) {
            out += "      <data key=\"d_length\">" + *length + "</data>\n";
        }
        out += "      <data key=\"d_type\">" +
               util::edge_type_name(edge.type) + "</data>\n";
        out += "    </edge>\n";
    }

    out += "  </graph>\n";
    out += "</graphml>\n";
    return out;
}

std::string to_gexf(const core::GraphSnapshot& snap) {
    std::string out;
    out.reserve(2048 + snap.nodes.size() * 256 + snap.edges.size() * 160);

    out += "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n";
    out += "<gexf xmlns=\"http://gexf.net/1.3\""
           " xmlns:viz=\"http://gexf.net/1.3/viz\" version=\"1.3\">\n";
    out += "  <meta lastmodifieddate=\"" + ymd_utc(snap.timestamp) + "\">\n";
    out += "    <creator>Apeiron</creator>\n";
    out += "  </meta>\n";
    out += "  <graph defaultedgetype=\"undirected\" mode=\"static\">\n";
    out += "    <attributes class=\"node\">\n";
    out += "      <attribute id=\"community\" title=\"community\""
           " type=\"integer\"/>\n";
    out += "      <attribute id=\"degree\" title=\"degree\""
           " type=\"integer\"/>\n";
    out += "      <attribute id=\"sheaf_score\" title=\"sheaf_score\""
           " type=\"double\"/>\n";
    out += "      <attribute id=\"snippet\" title=\"snippet\""
           " type=\"string\"/>\n";
    out += "    </attributes>\n";
    out += "    <attributes class=\"edge\">\n";
    out += "      <attribute id=\"weight\" title=\"weight\""
           " type=\"double\"/>\n";
    out += "      <attribute id=\"conductivity\" title=\"conductivity\""
           " type=\"double\"/>\n";
    out += "      <attribute id=\"length\" title=\"length\""
           " type=\"double\"/>\n";
    out += "      <attribute id=\"type\" title=\"type\" type=\"string\"/>\n";
    out += "    </attributes>\n";

    out += "    <nodes>\n";
    for (const auto& node : snap.nodes) {
        append_gexf_node(out, node);
    }
    out += "    </nodes>\n";

    out += "    <edges>\n";
    for (std::size_t i = 0; i < snap.edges.size(); ++i) {
        const auto& edge = snap.edges[i];
        if (edge.source >= snap.nodes.size() ||
            edge.target >= snap.nodes.size()) {
            continue;  // corrupt snapshot: skip rather than crash
        }
        out += "      <edge id=\"" + std::to_string(i) + "\" source=\"" +
               std::to_string(snap.nodes[edge.source].id) + "\" target=\"" +
               std::to_string(snap.nodes[edge.target].id) + "\"";
        if (const auto weight = xml_number(edge.weight)) {
            out += " weight=\"" + *weight + "\"";
        }
        out += ">\n";
        out += "        <attvalues>\n";
        if (const auto conductivity = xml_number(edge.conductivity)) {
            out += "          <attvalue for=\"conductivity\" value=\"" +
                   *conductivity + "\"/>\n";
        }
        if (const auto length = xml_number(edge.length)) {
            out += "          <attvalue for=\"length\" value=\"" + *length +
                   "\"/>\n";
        }
        out += "          <attvalue for=\"type\" value=\"" +
               util::edge_type_name(edge.type) + "\"/>\n";
        out += "        </attvalues>\n";
        out += "      </edge>\n";
    }
    out += "    </edges>\n";

    out += "  </graph>\n";
    out += "</gexf>\n";
    return out;
}

void save_snapshot(const core::GraphSnapshot& snap,
                  const std::filesystem::path& path) {
    // The file image is the wire image: buffer first (core
    // write_msgpack_bytes), then bytes — so from_msgpack_bytes and
    // read_msgpack both restore exactly this file.
    std::vector<std::byte> image;
    snap.write_msgpack_bytes(image);
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    if (!out) {
        throw std::runtime_error("viz::save_snapshot: cannot open '" +
                                path.string() + "' for writing");
    }
    out.write(reinterpret_cast<const char*>(image.data()),
             static_cast<std::streamsize>(image.size()));
    if (!out) {
        throw std::runtime_error("viz::save_snapshot: failed to write '" +
                                path.string() + "'");
    }
}

bool write_png(std::span<const std::uint8_t> rgb, int width, int height,
              const std::filesystem::path& path) {
#ifdef APEIRON_HAS_STB_IMAGE_WRITE
    if (width <= 0 || height <= 0) return false;
    const std::size_t expected =
        static_cast<std::size_t>(width) *
        static_cast<std::size_t>(height) * std::size_t{3};
    if (rgb.size() != expected) return false;
    const int stride = width * 3;
    return stbi_write_png(path.string().c_str(), width, height, 3,
                         rgb.data(), stride) != 0;
#else
    // GUI-less tree: stb_image_write was never fetched (viz spec §10.3
    // build tiers), so the encoder refuses rather than links a trap.
    (void)rgb;
    (void)width;
    (void)height;
    (void)path;
    return false;
#endif
}

} // namespace apeiron::viz
