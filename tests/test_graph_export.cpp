// tests/test_graph_export.cpp
// ============================================================================
// Apeiron — GraphExport tests (viz spec phase 10 item 4: export)
// ============================================================================
//
// The writers are pure string/byte builders in the always-built
// apeiron_viz_core layer, so these run in every tree; the PNG encoder
// additionally compiles only where stb_image_write was fetched
// (APEIRON_BUILD_VIZ trees, via APEIRON_HAS_STB_IMAGE_WRITE), and the
// GUI-less branch pins the honest-false refusal instead:
//   - golden-string GraphML/GEXF on a small fixed snapshot — XML
//     metacharacters (<>&") inside a label prove the escaping, the
//     corrupt edge proves the skip rule, the timestamp proves the
//     deterministic UTC meta stamp
//   - xml_escape unit pins: the entity set, the illegal-C0 drop,
//     UTF-8 passthrough
//   - non-finite floats: the attribute is omitted, never a nan/null token
//   - save_snapshot: byte-identical to the core wire image, restored
//     through from_msgpack_bytes field-by-field, plus the open-failure
//     throw (the void-IO writer precedent)
//   - write_png: synthetic pixels -> PNG signature + IHDR dimensions,
//     and the degenerate dimension/buffer/path refusals
//
// ============================================================================

#include "apeiron/Apeiron.hpp"
// The umbrella pulls GraphSnapshot but not the viz export header; include
// directly (apeiron_viz_core is always linked, so no build gate here).
#include "apeiron/viz/GraphExport.hpp"

#include "test_helpers.hpp"

#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <sstream>
#include <string>
#include <vector>

using namespace apeiron;
using apeiron::core::GraphSnapshot;
using apeiron::test::TempFile;
namespace viz = apeiron::viz;

namespace {

GraphSnapshot::Node make_node(std::uint32_t id) {
    GraphSnapshot::Node node{};
    node.id = id;
    return node;
}

GraphSnapshot::Edge make_edge(std::uint32_t source, std::uint32_t target,
                             float weight, std::uint8_t type = 0) {
    return GraphSnapshot::Edge{source, target, weight, 0.0f, 0.0f, type};
}

/// The golden snapshot — two nodes, one good edge, one corrupt edge, XML
/// metacharacters in the first label. Every value is chosen so the
/// shortest round-trip number forms are exactly the strings below.
[[nodiscard]] GraphSnapshot golden_snapshot() {
    GraphSnapshot snap;
    snap.version = 1;
    snap.arena_path = "arenas/demo.aprn";
    snap.embed_dim = 4;
    snap.timestamp = 1734000000;  // 2024-12-12 UTC

    GraphSnapshot::Node a{};
    a.id = 0;
    a.community = 1;
    a.sheaf_score = 0.5f;
    a.pos_x = 10.0f;
    a.pos_y = 20.0f;
    a.degree = 2;
    a.label = "alpha <beta> & \"gamma\"";
    a.snippet = "first node";
    snap.nodes.push_back(a);

    GraphSnapshot::Node b{};
    b.id = 1;
    b.community = 2;
    b.sheaf_score = 1.25f;
    b.pos_x = -5.5f;
    b.pos_y = 0.0f;
    b.degree = 1;
    b.label = "plain";
    b.snippet = "second node";
    snap.nodes.push_back(b);

    // Good edge (node indices, the snap.nodes[edge.source] convention).
    snap.edges.push_back({0, 1, 0.75f, 0.125f, 2.0f,
                          /* EdgeType::Original */ 0});
    // Corrupt endpoint (>= nodes.size()): skipped by every writer.
    snap.edges.push_back(make_edge(0, 9, 0.9f,
                                  /* EdgeType::HNSW */ 1));
    return snap;
}

/// Field-by-field lossless-equality check, the test_graph_snapshot.cpp
/// expect_identical rule trimmed to this file's vectors.
void expect_identical(const GraphSnapshot& want, const GraphSnapshot& got) {
    EXPECT_EQ(want.version, got.version);
    EXPECT_EQ(want.arena_path, got.arena_path);
    EXPECT_EQ(want.embed_dim, got.embed_dim);
    EXPECT_EQ(want.timestamp, got.timestamp);

    ASSERT_EQ(want.nodes.size(), got.nodes.size());
    for (std::size_t i = 0; i < want.nodes.size(); ++i) {
        SCOPED_TRACE("node " + std::to_string(i));
        EXPECT_EQ(want.nodes[i].id, got.nodes[i].id);
        EXPECT_EQ(want.nodes[i].community, got.nodes[i].community);
        EXPECT_EQ(want.nodes[i].degree, got.nodes[i].degree);
        EXPECT_EQ(want.nodes[i].sheaf_score, got.nodes[i].sheaf_score);
        EXPECT_EQ(want.nodes[i].pos_x, got.nodes[i].pos_x);
        EXPECT_EQ(want.nodes[i].pos_y, got.nodes[i].pos_y);
        EXPECT_EQ(want.nodes[i].label, got.nodes[i].label);
        EXPECT_EQ(want.nodes[i].snippet, got.nodes[i].snippet);
        EXPECT_EQ(want.nodes[i].embedding, got.nodes[i].embedding);
    }

    ASSERT_EQ(want.edges.size(), got.edges.size());
    for (std::size_t i = 0; i < want.edges.size(); ++i) {
        SCOPED_TRACE("edge " + std::to_string(i));
        EXPECT_EQ(want.edges[i].source, got.edges[i].source);
        EXPECT_EQ(want.edges[i].target, got.edges[i].target);
        EXPECT_EQ(want.edges[i].weight, got.edges[i].weight);
        EXPECT_EQ(want.edges[i].conductivity, got.edges[i].conductivity);
        EXPECT_EQ(want.edges[i].length, got.edges[i].length);
        EXPECT_EQ(want.edges[i].type, got.edges[i].type);
    }

    ASSERT_EQ(want.persistence_bars.size(), got.persistence_bars.size());
    for (std::size_t i = 0; i < want.persistence_bars.size(); ++i) {
        SCOPED_TRACE("bar " + std::to_string(i));
        EXPECT_EQ(want.persistence_bars[i].dimension,
                  got.persistence_bars[i].dimension);
        EXPECT_EQ(want.persistence_bars[i].birth,
                  got.persistence_bars[i].birth);
        EXPECT_EQ(want.persistence_bars[i].death,
                  got.persistence_bars[i].death);
    }

    ASSERT_EQ(want.worst_sheaf_edges.size(), got.worst_sheaf_edges.size());
    for (std::size_t i = 0; i < want.worst_sheaf_edges.size(); ++i) {
        SCOPED_TRACE("sheaf edge " + std::to_string(i));
        EXPECT_EQ(want.worst_sheaf_edges[i].source,
                  got.worst_sheaf_edges[i].source);
        EXPECT_EQ(want.worst_sheaf_edges[i].target,
                  got.worst_sheaf_edges[i].target);
        EXPECT_EQ(want.worst_sheaf_edges[i].delta,
                  got.worst_sheaf_edges[i].delta);
    }

    ASSERT_EQ(want.mapper_nodes.size(), got.mapper_nodes.size());
    for (std::size_t i = 0; i < want.mapper_nodes.size(); ++i) {
        SCOPED_TRACE("mapper node " + std::to_string(i));
        EXPECT_EQ(want.mapper_nodes[i].id, got.mapper_nodes[i].id);
        EXPECT_EQ(want.mapper_nodes[i].interval_index,
                  got.mapper_nodes[i].interval_index);
        EXPECT_EQ(want.mapper_nodes[i].interval_center,
                  got.mapper_nodes[i].interval_center);
        EXPECT_EQ(want.mapper_nodes[i].members, got.mapper_nodes[i].members);
    }

    ASSERT_EQ(want.mapper_edges.size(), got.mapper_edges.size());
    for (std::size_t i = 0; i < want.mapper_edges.size(); ++i) {
        SCOPED_TRACE("mapper edge " + std::to_string(i));
        EXPECT_EQ(want.mapper_edges[i].source, got.mapper_edges[i].source);
        EXPECT_EQ(want.mapper_edges[i].target, got.mapper_edges[i].target);
        EXPECT_EQ(want.mapper_edges[i].weight, got.mapper_edges[i].weight);
        EXPECT_EQ(want.mapper_edges[i].conductivity,
                  got.mapper_edges[i].conductivity);
        EXPECT_EQ(want.mapper_edges[i].length, got.mapper_edges[i].length);
        EXPECT_EQ(want.mapper_edges[i].type, got.mapper_edges[i].type);
    }
}

[[nodiscard]] std::string read_file(const std::filesystem::path& path) {
    std::ifstream in(path, std::ios::binary);
    std::ostringstream buffer;
    buffer << in.rdbuf();
    return buffer.str();
}

/// A snapshot exercising every vector (the save_snapshot byte image is the
/// same wire image write_msgpack produces, so all of them must survive).
[[nodiscard]] GraphSnapshot full_snapshot() {
    GraphSnapshot snap = golden_snapshot();

    snap.nodes[0].embedding = {0.1f, -0.2f, 0.3f};
    // An embedding-less node keeps its empty vector through the round trip.
    snap.nodes[1].label = "";

    snap.persistence_bars.push_back({1, 0.0f, 1.5f});
    snap.worst_sheaf_edges.push_back({0, 1, 0.42f});
    snap.mapper_nodes.push_back({5, 0, 0.5f, {0, 1}});
    snap.mapper_edges.push_back({0, 1, 0.5f, 0.25f, 2.0f, 1});
    return snap;
}

} // namespace

// ---------------------------------------------------------------------------
// xml_escape
// ---------------------------------------------------------------------------

TEST(GraphExport, XmlEscapeEntitySet) {
    EXPECT_EQ(viz::xml_escape("plain"), "plain");
    // The four required entities plus the attribute-quote form.
    EXPECT_EQ(viz::xml_escape("<>&\"'"),
              "&lt;&gt;&amp;&quot;&apos;");
    EXPECT_EQ(viz::xml_escape("a<b"), "a&lt;b");
    // Legal whitespace passes through untouched.
    EXPECT_EQ(viz::xml_escape("tab\tlf\n"), "tab\tlf\n");
    // Other C0 bytes are dropped: XML 1.0 forbids them and clipped
    // labels can carry them.
    const std::string with_ctl("x\x01y", 3);
    EXPECT_EQ(viz::xml_escape(with_ctl), "xy");
    // UTF-8 payload passes through untouched.
    EXPECT_EQ(viz::xml_escape("\xC3\xA9"), "\xC3\xA9");
}

// ---------------------------------------------------------------------------
// Golden documents (fixed snapshot)
// ---------------------------------------------------------------------------

TEST(GraphExport, GraphmlGolden) {
    const std::string want = R"graphml(<?xml version="1.0" encoding="UTF-8"?>
<graphml xmlns="http://graphml.graphdrawing.org/xmlns" xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance" xsi:schemaLocation="http://graphml.graphdrawing.org/xmlns http://graphml.graphdrawing.org/xmlns/1.0/graphml.xsd">
  <key id="d_label" for="node" attr.name="label" attr.type="string"/>
  <key id="d_snippet" for="node" attr.name="snippet" attr.type="string"/>
  <key id="d_community" for="node" attr.name="community" attr.type="int"/>
  <key id="d_degree" for="node" attr.name="degree" attr.type="int"/>
  <key id="d_sheaf" for="node" attr.name="sheaf_score" attr.type="double"/>
  <key id="d_x" for="node" attr.name="x" attr.type="double"/>
  <key id="d_y" for="node" attr.name="y" attr.type="double"/>
  <key id="d_weight" for="edge" attr.name="weight" attr.type="double"/>
  <key id="d_conductivity" for="edge" attr.name="conductivity" attr.type="double"/>
  <key id="d_length" for="edge" attr.name="length" attr.type="double"/>
  <key id="d_type" for="edge" attr.name="type" attr.type="string"/>
  <graph id="apeiron" edgedefault="undirected">
    <node id="n0">
      <data key="d_label">alpha &lt;beta&gt; &amp; &quot;gamma&quot;</data>
      <data key="d_snippet">first node</data>
      <data key="d_community">1</data>
      <data key="d_degree">2</data>
      <data key="d_sheaf">0.5</data>
      <data key="d_x">10</data>
      <data key="d_y">20</data>
    </node>
    <node id="n1">
      <data key="d_label">plain</data>
      <data key="d_snippet">second node</data>
      <data key="d_community">2</data>
      <data key="d_degree">1</data>
      <data key="d_sheaf">1.25</data>
      <data key="d_x">-5.5</data>
      <data key="d_y">0</data>
    </node>
    <edge id="e0" source="n0" target="n1">
      <data key="d_weight">0.75</data>
      <data key="d_conductivity">0.125</data>
      <data key="d_length">2</data>
      <data key="d_type">Original</data>
    </edge>
  </graph>
</graphml>
)graphml";
    EXPECT_EQ(viz::to_graphml(golden_snapshot()), want);
}

TEST(GraphExport, GexfGolden) {
    const std::string want = R"gexf(<?xml version="1.0" encoding="UTF-8"?>
<gexf xmlns="http://gexf.net/1.3" xmlns:viz="http://gexf.net/1.3/viz" version="1.3">
  <meta lastmodifieddate="2024-12-12">
    <creator>Apeiron</creator>
  </meta>
  <graph defaultedgetype="undirected" mode="static">
    <attributes class="node">
      <attribute id="community" title="community" type="integer"/>
      <attribute id="degree" title="degree" type="integer"/>
      <attribute id="sheaf_score" title="sheaf_score" type="double"/>
      <attribute id="snippet" title="snippet" type="string"/>
    </attributes>
    <attributes class="edge">
      <attribute id="weight" title="weight" type="double"/>
      <attribute id="conductivity" title="conductivity" type="double"/>
      <attribute id="length" title="length" type="double"/>
      <attribute id="type" title="type" type="string"/>
    </attributes>
    <nodes>
      <node id="0" label="alpha &lt;beta&gt; &amp; &quot;gamma&quot;">
        <attvalues>
          <attvalue for="community" value="1"/>
          <attvalue for="degree" value="2"/>
          <attvalue for="sheaf_score" value="0.5"/>
          <attvalue for="snippet" value="first node"/>
        </attvalues>
        <viz:position x="10" y="20" z="0"/>
      </node>
      <node id="1" label="plain">
        <attvalues>
          <attvalue for="community" value="2"/>
          <attvalue for="degree" value="1"/>
          <attvalue for="sheaf_score" value="1.25"/>
          <attvalue for="snippet" value="second node"/>
        </attvalues>
        <viz:position x="-5.5" y="0" z="0"/>
      </node>
    </nodes>
    <edges>
      <edge id="0" source="0" target="1" weight="0.75">
        <attvalues>
          <attvalue for="conductivity" value="0.125"/>
          <attvalue for="length" value="2"/>
          <attvalue for="type" value="Original"/>
        </attvalues>
      </edge>
    </edges>
  </graph>
</gexf>
)gexf";
    EXPECT_EQ(viz::to_gexf(golden_snapshot()), want);
}

TEST(GraphExport, EmptySnapshotStillWellFormed) {
    const GraphSnapshot snap;
    const std::string gml = viz::to_graphml(snap);
    EXPECT_TRUE(gml.starts_with("<?xml"));
    EXPECT_EQ(gml.find("<node "), std::string::npos);
    EXPECT_EQ(gml.find("<edge "), std::string::npos);

    const std::string gexf = viz::to_gexf(snap);
    EXPECT_TRUE(gexf.starts_with("<?xml"));
    // timestamp 0 pins to the epoch date, never a wall clock.
    EXPECT_NE(gexf.find("lastmodifieddate=\"1970-01-01\""),
              std::string::npos);
    EXPECT_EQ(gexf.find("<node "), std::string::npos);
    EXPECT_EQ(gexf.find("<edge "), std::string::npos);
}

TEST(GraphExport, NonFiniteFloatsOmitTheAttribute) {
    // One node whose every float field is non-finite: each absence claim
    // below is then unambiguous, and the always-emitted integer fields
    // stay as the positive control.
    GraphSnapshot snap;
    GraphSnapshot::Node n = make_node(0);
    n.sheaf_score = std::numeric_limits<float>::quiet_NaN();
    n.pos_x = std::numeric_limits<float>::infinity();
    n.pos_y = -std::numeric_limits<float>::infinity();
    n.label = "hot";
    snap.nodes.push_back(n);

    const std::string gml = viz::to_graphml(snap);
    EXPECT_EQ(gml.find("<data key=\"d_sheaf\""), std::string::npos);
    EXPECT_EQ(gml.find("<data key=\"d_x\""), std::string::npos);
    EXPECT_EQ(gml.find("<data key=\"d_y\""), std::string::npos);
    EXPECT_NE(gml.find("<data key=\"d_community\">0</data>"),
              std::string::npos);

    const std::string gexf = viz::to_gexf(snap);
    EXPECT_EQ(gexf.find("attvalue for=\"sheaf_score\""), std::string::npos);
    EXPECT_EQ(gexf.find("<viz:position"), std::string::npos);
    EXPECT_NE(gexf.find("attvalue for=\"community\" value=\"0\""),
              std::string::npos);

    // No non-finite token in either document, in any spelling.
    for (const std::string* doc : {&gml, &gexf}) {
        EXPECT_EQ(doc->find("nan"), std::string::npos);
        EXPECT_EQ(doc->find("NaN"), std::string::npos);
        EXPECT_EQ(doc->find("inf"), std::string::npos);
        EXPECT_EQ(doc->find("null"), std::string::npos);
    }
}

// ---------------------------------------------------------------------------
// save_snapshot (.aprn-snap)
// ---------------------------------------------------------------------------

TEST(GraphExport, SaveSnapshotRoundTripsThroughMsgpackBytes) {
    const GraphSnapshot snap = full_snapshot();
    TempFile file(".aprn-snap");
    ASSERT_NO_THROW(viz::save_snapshot(snap, file.path()));

    const std::string raw = read_file(file.path());
    const auto* bytes = reinterpret_cast<const std::byte*>(raw.data());
    auto restored = GraphSnapshot::from_msgpack_bytes(
        std::span<const std::byte>(bytes, raw.size()));
    ASSERT_TRUE(restored.has_value());
    expect_identical(snap, *restored);

    // The restored snapshot re-serializes to the exact same wire image —
    // msgpack is canonical here, so equal bytes close the lossless proof.
    std::vector<std::byte> again;
    restored->write_msgpack_bytes(again);
    ASSERT_EQ(again.size(), raw.size());
    EXPECT_EQ(0, std::memcmp(again.data(), bytes, again.size()));
}

TEST(GraphExport, SaveSnapshotThrowsOnUnwritablePath) {
    const GraphSnapshot snap;
    const auto bad = std::filesystem::temp_directory_path() /
                     "apeiron-graphexport-missing-dir" / "x.aprn-snap";
    EXPECT_THROW(viz::save_snapshot(snap, bad), std::runtime_error);
}

// ---------------------------------------------------------------------------
// write_png (screenshots)
// ---------------------------------------------------------------------------

#ifdef APEIRON_HAS_STB_IMAGE_WRITE

namespace {

/// 2x2 frame: four distinct pixels, row-major RGB, no padding.
constexpr int kFrameW = 2;
constexpr int kFrameH = 2;
const std::vector<std::uint8_t> kFrame{
    255, 0,   0,     0, 255, 0,
    0,   0,   255,  255, 255, 255,
};

[[nodiscard]] std::uint32_t big_endian32(const std::string& s,
                                       std::size_t offset) {
    std::uint32_t v = 0;
    for (std::size_t i = 0; i < 4; ++i) {
        v = (v << 8) |
            static_cast<std::uint32_t>(
                static_cast<unsigned char>(s[offset + i]));
    }
    return v;
}

} // namespace

TEST(GraphExportPng, EncodesSyntheticFrame) {
    TempFile png(".png");
    ASSERT_TRUE(viz::write_png(kFrame, kFrameW, kFrameH, png.path()));

    const std::string bytes = read_file(png.path());
    ASSERT_GE(bytes.size(), std::size_t{24});
    // PNG signature.
    EXPECT_EQ(bytes.substr(0, 8), std::string("\x89PNG\r\n\x1a\n", 8));
    // IHDR: big-endian width/height at offsets 16..23.
    EXPECT_EQ(big_endian32(bytes, 16), std::uint32_t{kFrameW});
    EXPECT_EQ(big_endian32(bytes, 20), std::uint32_t{kFrameH});
}

TEST(GraphExportPng, RefusesDegenerateInput) {
    TempFile png(".png");
    // Buffer that does not match width * height * 3.
    EXPECT_FALSE(viz::write_png({}, kFrameW, kFrameH, png.path()));
    EXPECT_FALSE(viz::write_png(kFrame, 3, 2, png.path()));
    // Degenerate dimensions.
    EXPECT_FALSE(viz::write_png(kFrame, 0, 2, png.path()));
    EXPECT_FALSE(viz::write_png(kFrame, 2, -1, png.path()));
    // Unwritable path (parent directory does not exist).
    EXPECT_FALSE(viz::write_png(
        kFrame, kFrameW, kFrameH,
        png.path().parent_path() / "missing-dir" / "x.png"));
}

#else

TEST(GraphExportPng, RefusedWithoutStb) {
    const std::vector<std::uint8_t> frame{
        255, 0, 0, 0, 255, 0, 0, 0, 255, 255, 255, 255,
    };
    TempFile png(".png");
    // GUI-less tree: stb_image_write was never fetched (viz spec §10.3
    // build tiers), so the encoder refuses rather than links a trap.
    EXPECT_FALSE(viz::write_png(frame, 2, 2, png.path()));
}

#endif
