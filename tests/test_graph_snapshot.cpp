// tests/test_graph_snapshot.cpp
// ============================================================================
// Apeiron — GraphSnapshot tests (Tier-3, viz spec §2.2 / §9.1)
// ============================================================================
//
// Coverage required by the viz plan (Phase 8a checklist):
//   - MessagePack round-trip: write to a temp file, read back, field-by-field
//     equality — rich snapshot, empty graph, single node, 1000 nodes.
//   - JSON round-trip over the same graphs (spec: "write manually", read with
//     the built-in parser; no external JSON dependency).
//   - Corrupt/garbage files come back as error results — never crash:
//     missing file, empty file, non-pack bytes, truncated stream, trailing
//     bytes, non-map roots, wrong/missing version, wrongly-typed fields.
//   - Schema evolution: unknown keys skipped, absent optional fields default.
//   - from_session() on a live ingested arena: node/edge contents mirror
//     the session, layout positions land inside the canvas, the
//     include_persistence / include_mapper plumbing keeps its vectors empty.
//
// ============================================================================

#include "apeiron/Apeiron.hpp"

#include "test_helpers.hpp"

// As in GraphSnapshot.cpp: msgpack's byte-swap macros trip
// -Wsign-conversion while its headers are parsed.
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wsign-conversion"
#include <msgpack.hpp>
#pragma GCC diagnostic pop
#include <gtest/gtest.h>

#include <algorithm>
#include <cassert>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <set>
#include <sstream>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

using namespace apeiron;
using apeiron::test::TempFile;

namespace {

using Snapshot = apeiron::core::GraphSnapshot;

/// Test-side twin of the production clip rule: first max_len bytes, cut back
/// to a UTF-8 character boundary.
[[nodiscard]] std::string clip_text(std::string_view text,
                                  std::size_t max_len) {
    if (text.size() <= max_len) return std::string(text);
    std::size_t cut = max_len;
    while (cut > 0 &&
           (static_cast<unsigned char>(text[cut]) & 0xC0u) == 0x80u) {
        --cut;
    }
    return std::string(text.substr(0, cut));
}

[[nodiscard]] std::string_view first_line(std::string_view text) {
    const std::size_t nl = text.find('\n');
    return nl == std::string_view::npos ? text : text.substr(0, nl);
}

[[nodiscard]] std::string read_bytes(const std::filesystem::path& path) {
    std::ifstream in(path, std::ios::binary);
    std::ostringstream buffer;
    buffer << in.rdbuf();
    return buffer.str();
}

void write_bytes(const std::filesystem::path& path, std::string_view bytes) {
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    assert(out && "test helper write_bytes could not open the file");
    out.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
}

/// A snapshot exercising every vector and the awkward corners: embedded
/// NUL/del bytes, UTF-8, escapes, integral vs raw float32 packing.
[[nodiscard]] Snapshot rich_snapshot() {
    Snapshot snap;
    snap.arena_path = "arenas/main.aprn";
    snap.embed_dim = 64;
    snap.timestamp = 1734000000;

    const char raw[] = "nul[\x00]del[\x7f]";
    const std::string tricky(raw, sizeof(raw) - 1);

    Snapshot::Node a{};
    a.id = 0;
    a.community = 2;
    a.sheaf_score = 0.25f;
    a.pos_x = 1.5f;
    a.pos_y = -2.25f;
    a.degree = 3;
    a.label = "quote \" slash \\ newline \n tab \t";
    a.snippet = "plain ascii snippet";
    snap.nodes.push_back(a);

    Snapshot::Node b{};
    b.id = 1;
    b.community = 0;
    b.sheaf_score = -0.75f;
    b.pos_x = 3.0e38f;  // above uint64 range: exercises raw float32 packing
    b.pos_y = 1e-20f;
    b.degree = 1;
    b.label = "utf8 \xc3\xa7\xc3\xa3\xe2\x82\xac \xf0\x9f\x98\x80 label";
    b.snippet = tricky;
    snap.nodes.push_back(b);

    snap.edges.push_back(Snapshot::Edge{0, 1, 0.5f, 0.0f, 0.0f, 1});
    snap.edges.push_back(Snapshot::Edge{1, 7, 0.0f, 0.125f, 2.5f, 4});

    snap.persistence_bars.push_back(Snapshot::PersistenceBar{0, 0.0f, 1.0f});
    snap.persistence_bars.push_back(Snapshot::PersistenceBar{1, 0.5f, 2.25f});

    snap.worst_sheaf_edges.push_back(Snapshot::SheafEdge{0, 1, 0.1f});
    snap.worst_sheaf_edges.push_back(Snapshot::SheafEdge{1, 2, 0.9f});

    snap.mapper_nodes.push_back(Snapshot::MapperNode{0, 0, 0.1f, {0, 1, 2}});
    snap.mapper_nodes.push_back(
        Snapshot::MapperNode{1, 1, 0.5f, {3, 4, 5, 6}});
    snap.mapper_edges.push_back(Snapshot::Edge{0, 1, 0.75f, 0.0f, 0.0f, 3});

    // Wave 13 (§5.5): a real serialized history, produced through a
    // staging log the way from_session does it — the test pins the
    // actual layout, never a hand-rolled byte pattern.
    core::EventLog history;
    history.record(core::EventType::EdgeAdded, 1u, 2u, 0.5f, 2u);
    history.record(core::EventType::NodeScoreUpdated, 3u, 0u, -0.75f);
    history.record(core::EventType::PhysarumSolveCompleted, 4u, 5u, 2.5f,
                 1u);
    history.write_to(snap.event_log_image);
    return snap;
}

[[nodiscard]] Snapshot single_node_snapshot() {
    Snapshot snap;
    snap.arena_path = "single.aprn";
    snap.embed_dim = 3;
    snap.timestamp = 1734000002;
    snap.nodes.push_back(
        Snapshot::Node{7, 1, 0.5f, 80.0f, 99.0f, 0, "only", "one node"});
    return snap;
}

/// 1000 nodes in a ring (999 undirected edges) — the size the Phase 8a
/// checklist calls out.
[[nodiscard]] Snapshot thousand_node_snapshot() {
    Snapshot snap;
    snap.arena_path = "big.aprn";
    snap.embed_dim = 8;
    snap.timestamp = 42;
    snap.nodes.reserve(1000);
    for (uint32_t i = 0; i < 1000; ++i) {
        Snapshot::Node node{};
        node.id = i;
        node.community = i / 100u;
        node.sheaf_score = static_cast<float>(i) / 1000.0f;
        node.pos_x = static_cast<float>(i % 160u);
        node.pos_y = static_cast<float>(i / 160u);
        node.degree = 2;
        node.label = "node " + std::to_string(i);
        node.snippet = "content of node " + std::to_string(i);
        snap.nodes.push_back(node);
    }
    snap.edges.reserve(999);
    for (uint32_t i = 0; i + 1 < 1000; ++i) {
        snap.edges.push_back(Snapshot::Edge{i, i + 1, 0.5f, 0.0f, 1.0f,
                                         static_cast<uint8_t>(i % 5u)});
    }
    return snap;
}

/// Field-by-field lossless-equality check (floats compare exactly — the
/// MessagePack path is bit-exact and the JSON path re-parses with strtof).
void expect_identical(const Snapshot& want, const Snapshot& got) {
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
        EXPECT_EQ(want.persistence_bars[i].death, got.persistence_bars[i].death);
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
        ASSERT_EQ(want.mapper_nodes[i].members.size(),
                  got.mapper_nodes[i].members.size());
        for (std::size_t j = 0; j < want.mapper_nodes[i].members.size(); ++j) {
            EXPECT_EQ(want.mapper_nodes[i].members[j],
                      got.mapper_nodes[i].members[j]);
        }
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

    // Wave 13 (§5.5): the embedded history survives byte-exact in both
    // formats (the JSON path re-encodes it through the same layout).
    EXPECT_EQ(want.event_log_image, got.event_log_image);
}

}  // namespace

// ---------------------------------------------------------------------------
// Struct shape (groundwork placeholder, kept)
// ---------------------------------------------------------------------------

TEST(GraphSnapshot, StructShapeAndDefaults) {
    Snapshot snap;
    EXPECT_EQ(snap.version, 1u);
    EXPECT_EQ(snap.embed_dim, 0u);
    EXPECT_EQ(snap.timestamp, std::uint64_t{0});
    EXPECT_TRUE(snap.nodes.empty());
    EXPECT_TRUE(snap.edges.empty());
    EXPECT_TRUE(snap.persistence_bars.empty());
    EXPECT_TRUE(snap.worst_sheaf_edges.empty());
    EXPECT_TRUE(snap.mapper_nodes.empty());
    EXPECT_TRUE(snap.mapper_edges.empty());
    EXPECT_TRUE(snap.event_log_image.empty());

    snap.arena_path = "arena.aprn";
    snap.embed_dim = 128;
    snap.timestamp = 1234567890;
    snap.nodes.push_back({/* id */ 0, /* community */ 3,
                         /* sheaf_score */ 0.5f, /* pos_x */ 1.0f,
                         /* pos_y */ -2.0f, /* degree */ 2,
                         "label", "snippet"});
    snap.edges.push_back({/* source */ 0, /* target */ 1,
                          /* weight */ 0.25f, /* conductivity */ 0.0f,
                          /* length */ 1.5f, /* type */ 0});
    EXPECT_EQ(snap.nodes.size(), 1u);
    EXPECT_EQ(snap.nodes[0].community, 3u);
    EXPECT_EQ(snap.nodes[0].label, "label");
    EXPECT_EQ(snap.edges.size(), 1u);
    EXPECT_FLOAT_EQ(snap.edges[0].weight, 0.25f);
}

// ---------------------------------------------------------------------------
// MessagePack round-trips (lossless, spec §2.2 / Phase 8a)
// ---------------------------------------------------------------------------

TEST(GraphSnapshot, MsgpackRoundTripRich) {
    const Snapshot snap = rich_snapshot();
    TempFile file(".aprn-snap");
    snap.write_msgpack(file.path());
    const auto back = Snapshot::read_msgpack(file.path());
    ASSERT_TRUE(back.has_value()) << back.error();
    expect_identical(snap, *back);
}

TEST(GraphSnapshot, MsgpackRoundTripEmptyGraph) {
    Snapshot snap;
    snap.arena_path = "empty.aprn";
    snap.embed_dim = 4;
    snap.timestamp = 1734000001;
    TempFile file(".aprn-snap");
    snap.write_msgpack(file.path());
    const auto back = Snapshot::read_msgpack(file.path());
    ASSERT_TRUE(back.has_value()) << back.error();
    expect_identical(snap, *back);
    EXPECT_TRUE(back->nodes.empty());
    EXPECT_TRUE(back->edges.empty());
}

TEST(GraphSnapshot, MsgpackRoundTripSingleNode) {
    const Snapshot snap = single_node_snapshot();
    TempFile file(".aprn-snap");
    snap.write_msgpack(file.path());
    const auto back = Snapshot::read_msgpack(file.path());
    ASSERT_TRUE(back.has_value()) << back.error();
    expect_identical(snap, *back);
    EXPECT_EQ(back->nodes.size(), 1u);
    EXPECT_EQ(back->edges.size(), 0u);
}

TEST(GraphSnapshot, MsgpackRoundTripThousandNodes) {
    const Snapshot snap = thousand_node_snapshot();
    ASSERT_EQ(snap.nodes.size(), std::size_t{1000});
    ASSERT_EQ(snap.edges.size(), std::size_t{999});
    TempFile file(".aprn-snap");
    snap.write_msgpack(file.path());
    const auto back = Snapshot::read_msgpack(file.path());
    ASSERT_TRUE(back.has_value()) << back.error();
    expect_identical(snap, *back);
}

// ---------------------------------------------------------------------------
// MessagePack corruption / rejection (errors, never crashes)
// ---------------------------------------------------------------------------

TEST(GraphSnapshot, MsgpackReadMissingFileFails) {
    const auto result =
        Snapshot::read_msgpack("/nonexistent/snapshot.aprn-snap");
    ASSERT_FALSE(result.has_value());
    EXPECT_NE(result.error().find("cannot open"), std::string::npos)
        << result.error();
}

TEST(GraphSnapshot, MsgpackReadEmptyFileFails) {
    TempFile file(".aprn-snap");
    write_bytes(file.path(), "");
    const auto result = Snapshot::read_msgpack(file.path());
    ASSERT_FALSE(result.has_value());
    EXPECT_NE(result.error().find("empty"), std::string::npos)
        << result.error();
}

TEST(GraphSnapshot, MsgpackReadGarbageBytesFails) {
    TempFile file(".aprn-snap");
    write_bytes(file.path(), "definitely not a msgpack snapshot at all");
    const auto result = Snapshot::read_msgpack(file.path());
    ASSERT_FALSE(result.has_value()) << result.error();
}

TEST(GraphSnapshot, MsgpackReadTruncatedFileFails) {
    const Snapshot snap = rich_snapshot();
    TempFile file(".aprn-snap");
    snap.write_msgpack(file.path());
    const std::string full = read_bytes(file.path());
    ASSERT_GT(full.size(), std::size_t{10});
    write_bytes(file.path(),
               std::string_view(full).substr(0, full.size() / 2));
    const auto result = Snapshot::read_msgpack(file.path());
    ASSERT_FALSE(result.has_value()) << result.error();
}

TEST(GraphSnapshot, MsgpackTrailingBytesRejected) {
    const Snapshot snap = rich_snapshot();
    TempFile file(".aprn-snap");
    snap.write_msgpack(file.path());
    std::string full = read_bytes(file.path());
    full += 'X';
    write_bytes(file.path(), full);
    const auto result = Snapshot::read_msgpack(file.path());
    ASSERT_FALSE(result.has_value());
    EXPECT_NE(result.error().find("trailing"), std::string::npos)
        << result.error();
}

TEST(GraphSnapshot, MsgpackRejectsNonMapRoots) {
    // A bare fixint parses as valid MessagePack but is not a snapshot.
    {
        msgpack::sbuffer buf;
        msgpack::packer<msgpack::sbuffer> pk(buf);
        pk.pack(7u);
        TempFile file(".aprn-snap");
        write_bytes(file.path(),
                   std::string_view(buf.data(), buf.size()));
        const auto result = Snapshot::read_msgpack(file.path());
        ASSERT_FALSE(result.has_value());
        EXPECT_NE(result.error().find("expected a map"), std::string::npos)
            << result.error();
    }
    // An array root is equally rejected.
    {
        msgpack::sbuffer buf;
        msgpack::packer<msgpack::sbuffer> pk(buf);
        pk.pack_array(2);
        pk.pack(1u);
        pk.pack(2u);
        TempFile file(".aprn-snap");
        write_bytes(file.path(),
                   std::string_view(buf.data(), buf.size()));
        const auto result = Snapshot::read_msgpack(file.path());
        ASSERT_FALSE(result.has_value());
        EXPECT_NE(result.error().find("expected a map"), std::string::npos)
            << result.error();
    }
}

TEST(GraphSnapshot, MsgpackRejectsWrongVersion) {
    msgpack::sbuffer buf;
    msgpack::packer<msgpack::sbuffer> pk(buf);
    pk.pack_map(1);
    pk.pack("version");
    pk.pack(2u);
    TempFile file(".aprn-snap");
    write_bytes(file.path(), std::string_view(buf.data(), buf.size()));
    const auto result = Snapshot::read_msgpack(file.path());
    ASSERT_FALSE(result.has_value());
    EXPECT_NE(result.error().find("version"), std::string::npos)
        << result.error();
}

TEST(GraphSnapshot, MsgpackRejectsMissingVersion) {
    msgpack::sbuffer buf;
    msgpack::packer<msgpack::sbuffer> pk(buf);
    pk.pack_map(1);
    pk.pack("embed_dim");
    pk.pack(4u);
    TempFile file(".aprn-snap");
    write_bytes(file.path(), std::string_view(buf.data(), buf.size()));
    const auto result = Snapshot::read_msgpack(file.path());
    ASSERT_FALSE(result.has_value());
    EXPECT_NE(result.error().find("version"), std::string::npos)
        << result.error();
}

TEST(GraphSnapshot, MsgpackRejectsWronglyTypedFields) {
    // Node entry is not a map.
    {
        msgpack::sbuffer buf;
        msgpack::packer<msgpack::sbuffer> pk(buf);
        pk.pack_map(2);
        pk.pack("version");
        pk.pack(1u);
        pk.pack("nodes");
        pk.pack_array(1);
        pk.pack(5u);
        TempFile file(".aprn-snap");
        write_bytes(file.path(), std::string_view(buf.data(), buf.size()));
        const auto result = Snapshot::read_msgpack(file.path());
        ASSERT_FALSE(result.has_value());
        EXPECT_NE(result.error().find("nodes[0]"), std::string::npos)
            << result.error();
    }
    // label holds an integer.
    {
        msgpack::sbuffer buf;
        msgpack::packer<msgpack::sbuffer> pk(buf);
        pk.pack_map(2);
        pk.pack("version");
        pk.pack(1u);
        pk.pack("nodes");
        pk.pack_array(1);
        pk.pack_map(2);
        pk.pack("id");
        pk.pack(0u);
        pk.pack("label");
        pk.pack(7);
        TempFile file(".aprn-snap");
        write_bytes(file.path(), std::string_view(buf.data(), buf.size()));
        const auto result = Snapshot::read_msgpack(file.path());
        ASSERT_FALSE(result.has_value());
        EXPECT_NE(result.error().find("nodes[0].label"), std::string::npos)
            << result.error();
    }
    // version holds a string.
    {
        msgpack::sbuffer buf;
        msgpack::packer<msgpack::sbuffer> pk(buf);
        pk.pack_map(1);
        pk.pack("version");
        pk.pack(std::string("1"));
        TempFile file(".aprn-snap");
        write_bytes(file.path(), std::string_view(buf.data(), buf.size()));
        const auto result = Snapshot::read_msgpack(file.path());
        ASSERT_FALSE(result.has_value());
        EXPECT_NE(result.error().find("version"), std::string::npos)
            << result.error();
    }
    // event_log holds a string instead of a BIN blob.
    {
        msgpack::sbuffer buf;
        msgpack::packer<msgpack::sbuffer> pk(buf);
        pk.pack_map(2);
        pk.pack("version");
        pk.pack(1u);
        pk.pack("event_log");
        pk.pack(std::string("not a BIN blob"));
        TempFile file(".aprn-snap");
        write_bytes(file.path(), std::string_view(buf.data(), buf.size()));
        const auto result = Snapshot::read_msgpack(file.path());
        ASSERT_FALSE(result.has_value());
        EXPECT_NE(result.error().find("event_log"), std::string::npos)
            << result.error();
    }
}

// ---------------------------------------------------------------------------
// MessagePack schema evolution (spec §2.2.3: map-based, new fields survive)
// ---------------------------------------------------------------------------

TEST(GraphSnapshot, MsgpackToleratesUnknownAndMissingFields) {
    msgpack::sbuffer buf;
    msgpack::packer<msgpack::sbuffer> pk(buf);
    pk.pack_map(4);
    pk.pack("version");
    pk.pack(1u);
    pk.pack("embed_dim");
    pk.pack(7u);
    pk.pack("future_field");
    pk.pack("unknown to this reader");
    pk.pack("timestamp");
    pk.pack(std::uint64_t{99});
    TempFile file(".aprn-snap");
    write_bytes(file.path(), std::string_view(buf.data(), buf.size()));

    const auto result = Snapshot::read_msgpack(file.path());
    ASSERT_TRUE(result.has_value()) << result.error();
    EXPECT_EQ(result->version, 1u);
    EXPECT_EQ(result->embed_dim, 7u);
    EXPECT_EQ(result->timestamp, std::uint64_t{99});
    EXPECT_EQ(result->arena_path, "");
    EXPECT_TRUE(result->nodes.empty());
    EXPECT_TRUE(result->edges.empty());
    EXPECT_TRUE(result->persistence_bars.empty());
    EXPECT_TRUE(result->worst_sheaf_edges.empty());
    EXPECT_TRUE(result->mapper_nodes.empty());
    EXPECT_TRUE(result->mapper_edges.empty());
    EXPECT_TRUE(result->event_log_image.empty());
}

// ---------------------------------------------------------------------------
// JSON round-trips (fallback format, .aprn-snap.json)
// ---------------------------------------------------------------------------

TEST(GraphSnapshot, JsonRoundTripRich) {
    const Snapshot snap = rich_snapshot();
    TempFile file(".aprn-snap.json");
    snap.write_json(file.path());
    const auto back = Snapshot::read_json(file.path());
    ASSERT_TRUE(back.has_value()) << back.error();
    expect_identical(snap, *back);
}

TEST(GraphSnapshot, JsonRoundTripEmptyGraph) {
    Snapshot snap;
    snap.arena_path = "empty.aprn";
    snap.embed_dim = 4;
    snap.timestamp = 1734000001;
    TempFile file(".aprn-snap.json");
    snap.write_json(file.path());
    const auto back = Snapshot::read_json(file.path());
    ASSERT_TRUE(back.has_value()) << back.error();
    expect_identical(snap, *back);
}

TEST(GraphSnapshot, JsonRoundTripSingleNode) {
    const Snapshot snap = single_node_snapshot();
    TempFile file(".aprn-snap.json");
    snap.write_json(file.path());
    const auto back = Snapshot::read_json(file.path());
    ASSERT_TRUE(back.has_value()) << back.error();
    expect_identical(snap, *back);
}

TEST(GraphSnapshot, JsonRoundTripThousandNodes) {
    const Snapshot snap = thousand_node_snapshot();
    TempFile file(".aprn-snap.json");
    snap.write_json(file.path());
    const auto back = Snapshot::read_json(file.path());
    ASSERT_TRUE(back.has_value()) << back.error();
    expect_identical(snap, *back);
}

// ---------------------------------------------------------------------------
// JSON corruption / rejection (errors, never crashes)
// ---------------------------------------------------------------------------

TEST(GraphSnapshot, JsonReadMissingFileFails) {
    const auto result =
        Snapshot::read_json("/nonexistent/snapshot.aprn-snap.json");
    ASSERT_FALSE(result.has_value());
    EXPECT_NE(result.error().find("cannot open"), std::string::npos)
        << result.error();
}

TEST(GraphSnapshot, JsonReadGarbageDocumentsFail) {
    const std::string bad_deep(80, '[');
    const std::string_view bad[] = {
        "",                                  // empty document
        "{",                                  // unterminated object
        "{\"version\": 1,}",                  // trailing comma
        "{ invalid }",                        // bare token key
        "{'single-quoted': 1}",              // single quotes
        "{\"a\": \"\\u12\"}",                // truncated \u escape
        "{\"a\": \"\\q\"}",                   // invalid escape char
        "{\"version\": 1} trailing",           // trailing bytes
        "{\"version\": 1, \"nodes\": [}",     // unterminated array
        bad_deep,                             // nesting beyond the guard
    };
    for (const std::string_view text : bad) {
        SCOPED_TRACE(text);
        TempFile file(".aprn-snap.json");
        write_bytes(file.path(), text);
        const auto result = Snapshot::read_json(file.path());
        ASSERT_FALSE(result.has_value()) << result.error();
        EXPECT_FALSE(result.error().empty());
    }
}

TEST(GraphSnapshot, JsonRejectsNonObjectRoots) {
    const std::string_view roots[] = {
        "[1, 2, 3]",
        "\"just a string\"",
        "123",
        "null",
        "true",
    };
    for (const std::string_view text : roots) {
        SCOPED_TRACE(text);
        TempFile file(".aprn-snap.json");
        write_bytes(file.path(), text);
        const auto result = Snapshot::read_json(file.path());
        ASSERT_FALSE(result.has_value());
        EXPECT_NE(result.error().find("expected a map"), std::string::npos)
            << result.error();
    }
}

TEST(GraphSnapshot, JsonRejectsWrongVersion) {
    // version 2
    {
        TempFile file(".aprn-snap.json");
        write_bytes(file.path(), "{\"version\": 2}");
        const auto result = Snapshot::read_json(file.path());
        ASSERT_FALSE(result.has_value());
        EXPECT_NE(result.error().find("version"), std::string::npos)
            << result.error();
    }
    // version as a string
    {
        TempFile file(".aprn-snap.json");
        write_bytes(file.path(), "{\"version\": \"1\"}");
        const auto result = Snapshot::read_json(file.path());
        ASSERT_FALSE(result.has_value());
        EXPECT_NE(result.error().find("version"), std::string::npos)
            << result.error();
    }
}

TEST(GraphSnapshot, JsonRejectsMissingVersion) {
    TempFile file(".aprn-snap.json");
    write_bytes(file.path(), "{\"embed_dim\": 3}");
    const auto result = Snapshot::read_json(file.path());
    ASSERT_FALSE(result.has_value());
    EXPECT_NE(result.error().find("version"), std::string::npos)
        << result.error();
}

TEST(GraphSnapshot, JsonRejectsWronglyTypedFields) {
    // id holds a string.
    {
        TempFile file(".aprn-snap.json");
        write_bytes(file.path(),
                   "{\"version\": 1, \"nodes\": [{\"id\": \"zero\"}]}");
        const auto result = Snapshot::read_json(file.path());
        ASSERT_FALSE(result.has_value());
        EXPECT_NE(result.error().find("nodes[0].id"), std::string::npos)
            << result.error();
    }
    // label holds null.
    {
        TempFile file(".aprn-snap.json");
        write_bytes(file.path(),
                   "{\"version\": 1, \"nodes\": [{\"label\": null}]}");
        const auto result = Snapshot::read_json(file.path());
        ASSERT_FALSE(result.has_value());
        EXPECT_NE(result.error().find("nodes[0].label"), std::string::npos)
            << result.error();
    }
    // pos_x overflows float.
    {
        TempFile file(".aprn-snap.json");
        write_bytes(file.path(),
                   "{\"version\": 1, \"nodes\": [{\"pos_x\": 1e999}]}");
        const auto result = Snapshot::read_json(file.path());
        ASSERT_FALSE(result.has_value());
        EXPECT_NE(result.error().find("pos_x"), std::string::npos)
            << result.error();
    }
    // nodes holds an object instead of an array.
    {
        TempFile file(".aprn-snap.json");
        write_bytes(file.path(),
                   "{\"version\": 1, \"nodes\": {\"a\": 1}}");
        const auto result = Snapshot::read_json(file.path());
        ASSERT_FALSE(result.has_value());
        EXPECT_NE(result.error().find("nodes"), std::string::npos)
            << result.error();
    }
    // event_log entry holds a null score (the float-null rejection rule).
    {
        TempFile file(".aprn-snap.json");
        write_bytes(file.path(),
                   "{\"version\": 1, \"event_log\": [{\"value\": null}]}");
        const auto result = Snapshot::read_json(file.path());
        ASSERT_FALSE(result.has_value());
        EXPECT_NE(result.error().find("event_log[0].value"),
                  std::string::npos)
            << result.error();
    }
}

// ---------------------------------------------------------------------------
// JSON schema evolution (unknown keys skipped, absent optional fields default)
// ---------------------------------------------------------------------------

TEST(GraphSnapshot, JsonToleratesUnknownAndMissingFields) {
    TempFile file(".aprn-snap.json");
    write_bytes(file.path(),
               "{\"version\": 1, \"embed_dim\": 9, "
               "\"future_key\": {\"deep\": [1, 2, {\"deeper\": true}]}, "
               "\"timestamp\": 88}");
    const auto result = Snapshot::read_json(file.path());
    ASSERT_TRUE(result.has_value()) << result.error();
    EXPECT_EQ(result->version, 1u);
    EXPECT_EQ(result->embed_dim, 9u);
    EXPECT_EQ(result->timestamp, std::uint64_t{88});
    EXPECT_EQ(result->arena_path, "");
    EXPECT_TRUE(result->nodes.empty());
    EXPECT_TRUE(result->edges.empty());
    EXPECT_TRUE(result->persistence_bars.empty());
    EXPECT_TRUE(result->worst_sheaf_edges.empty());
    EXPECT_TRUE(result->mapper_nodes.empty());
    EXPECT_TRUE(result->mapper_edges.empty());
    EXPECT_TRUE(result->event_log_image.empty());
}

// ---------------------------------------------------------------------------
// from_session() — live arena fixture (pattern of test_arena_session.cpp)
// ---------------------------------------------------------------------------

class GraphSnapshotFromSessionTest : public ::testing::Test {
protected:
    static constexpr uint32_t kDim = 16;
    static constexpr uint64_t kSeed = 12345;

    void SetUp() override {
        core::ArenaOptions opts;
        opts.path = arena_file_.path();
        opts.size_mb = 8;
        opts.entity_capacity = 1024;
        arena_ = std::make_unique<core::HyperArena>(opts);
    }

    /// Ingest a multi-chunk document with the stub embedder.
    /// Keeps the writer arena open (a second read mapping is fine).
    void ingest_document(const std::string& text) {
        TempFile doc(".txt");
        {
            std::ofstream out(doc.path());
            out << text;
        }

        auto embedder =
            std::make_unique<systems::StubEmbeddingProvider>(kDim, kSeed);
        systems::IngestConfig cfg;
        cfg.chunk.chunk_size = 128;
        cfg.chunk.chunk_overlap = 16;
        cfg.chunk.min_chunk_len = 16;
        cfg.graph_k = 5;

        systems::IngestPipeline pipeline(*arena_, std::move(embedder), cfg);
        auto result = pipeline.ingest_file(doc.path());
        ASSERT_TRUE(result.has_value()) << result.error();
        arena_->flush();
    }

    /// Title line first (it becomes the label), then a long body so the text
    /// accessor returns chunks worth clipping.
    [[nodiscard]] static std::string sample_document() {
        std::string text = "Titles: the first line becomes the label.\n";
        for (int i = 0; i < 40; ++i) {
            text += "Sentence " + std::to_string(i) +
                    " carries enough words to span several chunks. ";
        }
        return text;
    }

    TempFile arena_file_;
    std::unique_ptr<core::HyperArena> arena_;
};

TEST_F(GraphSnapshotFromSessionTest, MirrorsLiveSession) {
    ingest_document(sample_document());
    auto session = ArenaSession::open(arena_file_.string());
    ASSERT_TRUE(session.has_value());
    const core::Graph& graph = session->graph();
    ASSERT_GT(graph.num_nodes(), 0u);

    // include_persistence / include_mapper are plumbing: pass them as true to
    // pin that the optional vectors stay empty (honest scope, see header).
    const Snapshot snap = Snapshot::from_session(*session,
                                                /*include_persistence*/ true,
                                                /*include_mapper*/ true,
                                                /*include_layout*/ true);

    EXPECT_EQ(snap.version, 1u);
    EXPECT_EQ(snap.embed_dim, kDim);
    EXPECT_TRUE(snap.arena_path.empty());  // the caller stamps the path
    EXPECT_GT(snap.timestamp, std::uint64_t{1600000000});
    EXPECT_TRUE(snap.persistence_bars.empty());
    EXPECT_TRUE(snap.worst_sheaf_edges.empty());
    EXPECT_TRUE(snap.mapper_nodes.empty());
    EXPECT_TRUE(snap.mapper_edges.empty());
    // Ingest records no graph events: a freshly-opened session's
    // snapshot carries no history (the §5.5 "empty = no history"
    // image).
    EXPECT_TRUE(snap.event_log_image.empty());
    EXPECT_TRUE(snap.event_log_image.empty());

    ASSERT_EQ(snap.nodes.size(), static_cast<std::size_t>(graph.num_nodes()));
    const auto& labels = session->communities();
    for (uint32_t i = 0; i < graph.num_nodes(); ++i) {
        SCOPED_TRACE("node " + std::to_string(i));
        const auto& node = snap.nodes[i];
        EXPECT_EQ(node.id, i);
        EXPECT_EQ(node.community,
                  i < labels.size() ? labels[i] : 0u);
        EXPECT_FLOAT_EQ(node.sheaf_score, 0.0f);  // computed on demand
        EXPECT_EQ(node.degree, graph.degree(i));
        const std::string text = session->get_text(i);
        EXPECT_EQ(node.snippet, clip_text(text, kDefaultSnippetMaxLen));
        EXPECT_EQ(node.label,
                  clip_text(first_line(text), kDefaultSnippetMaxLen));
        // to_pixels() clamps to [0, canvas-1].
        EXPECT_GE(node.pos_x, 0.0f);
        EXPECT_LE(node.pos_x, 159.0f);
        EXPECT_GE(node.pos_y, 0.0f);
        EXPECT_LE(node.pos_y, 99.0f);
    }

    // Edges: each undirected edge once (draw_map convention), no duplicates,
    // mirrored weight, type, conductivity and length from the graph (wave
    // 20, review gap G5: conductivity/length used to be zeroed).
    std::set<std::pair<uint32_t, uint32_t>> pairs;
    for (const auto& edge : snap.edges) {
        SCOPED_TRACE("edge " + std::to_string(edge.source) + "->" +
                    std::to_string(edge.target));
        EXPECT_LT(edge.source, edge.target);
        const auto nbrs = graph.neighbors(edge.source);
        const auto it = std::find_if(
            nbrs.begin(), nbrs.end(), [&](const core::HalfEdge& half) {
                return half.target == edge.target;
            });
        ASSERT_NE(it, nbrs.end());
        EXPECT_EQ(edge.weight, it->weight);
        EXPECT_EQ(edge.type, static_cast<uint8_t>(it->type));
        EXPECT_EQ(edge.conductivity, it->conductivity);
        EXPECT_EQ(edge.length, it->length);
        const auto [_, inserted] = pairs.emplace(edge.source, edge.target);
        EXPECT_TRUE(inserted);
    }
    std::size_t expected_edges = 0;
    for (uint32_t u = 0; u < graph.num_nodes(); ++u) {
        for (const auto& half : graph.neighbors(u)) {
            if (half.target > u) ++expected_edges;
        }
    }
    EXPECT_EQ(snap.edges.size(), expected_edges);
}

TEST_F(GraphSnapshotFromSessionTest, LayoutDisabledLeavesZeroPositions) {
    ingest_document(sample_document());
    auto session = ArenaSession::open(arena_file_.string());
    ASSERT_TRUE(session.has_value());

    const Snapshot snap =
        Snapshot::from_session(*session, false, false, /*include_layout*/ false);
    ASSERT_FALSE(snap.nodes.empty());
    for (const auto& node : snap.nodes) {
        EXPECT_FLOAT_EQ(node.pos_x, 0.0f);
        EXPECT_FLOAT_EQ(node.pos_y, 0.0f);
    }
}

TEST_F(GraphSnapshotFromSessionTest, SessionSnapshotRoundTripsMsgpack) {
    ingest_document(sample_document());
    auto session = ArenaSession::open(arena_file_.string());
    ASSERT_TRUE(session.has_value());

    const Snapshot snap = Snapshot::from_session(*session);
    TempFile file(".aprn-snap");
    snap.write_msgpack(file.path());
    const auto back = Snapshot::read_msgpack(file.path());
    ASSERT_TRUE(back.has_value()) << back.error();
    expect_identical(snap, *back);
}

TEST_F(GraphSnapshotFromSessionTest, SessionSnapshotRoundTripsJson) {
    ingest_document(sample_document());
    auto session = ArenaSession::open(arena_file_.string());
    ASSERT_TRUE(session.has_value());

    const Snapshot snap = Snapshot::from_session(*session);
    TempFile file(".aprn-snap.json");
    snap.write_json(file.path());
    const auto back = Snapshot::read_json(file.path());
    ASSERT_TRUE(back.has_value()) << back.error();
    expect_identical(snap, *back);
}

TEST_F(GraphSnapshotFromSessionTest, EventHistoryBudgetTruncatesToRecentTail) {
    ingest_document(sample_document());
    auto session = ArenaSession::open(arena_file_.string());
    ASSERT_TRUE(session.has_value());

    // ~60k events: far beyond the 256 KiB snapshot window (the wire
    // cap the budget exists for).
    constexpr int kRecorded = 60000;
    core::EventLog& log = session->event_log();
    for (int i = 0; i < kRecorded; ++i) {
        log.record(core::EventType::EdgeAdded, 1u, 2u, 0.5f, 2u);
    }
    ASSERT_EQ(log.events().size(), static_cast<std::size_t>(kRecorded));

    const Snapshot snap = Snapshot::from_session(*session);
    constexpr std::size_t kBudgetBytes = 256u * 1024u;
    ASSERT_FALSE(snap.event_log_image.empty());
    EXPECT_LE(snap.event_log_image.size(), kBudgetBytes);

    // Declared count consistent with the bytes (8-byte header + 22
    // per event), through the log's own reader.
    core::EventLog replayed;
    replayed.read_from(snap.event_log_image);
    const std::size_t kept = replayed.events().size();
    ASSERT_GT(kept, 0u);
    EXPECT_LT(kept, log.events().size());
    EXPECT_EQ(snap.event_log_image.size(), std::size_t{8} + kept * 22u);

    // The kept window is the MOST RECENT tail: timestamps line up
    // head-to-tail with the source log's last `kept` events.
    const auto& source = log.events();
    for (std::size_t i = 0; i < kept; ++i) {
        EXPECT_EQ(replayed.events()[i].timestamp,
                  source[source.size() - kept + i].timestamp)
            << "kept window is not the source log's tail";
        EXPECT_EQ(replayed.events()[i].source, 1u);
        EXPECT_FLOAT_EQ(replayed.events()[i].value, 0.5f);
    }
}

// ---------------------------------------------------------------------------
// Embedding vectors (phase 9c, viz spec §4.2 item 4) + the wire byte image
// ---------------------------------------------------------------------------

namespace {

[[nodiscard]] Snapshot embedded_snapshot() {
    Snapshot snap;
    snap.version = 1;
    snap.arena_path = "embedded.aprn";
    snap.embed_dim = 4;
    snap.timestamp = 1734000099;
    // One node with a full vector, one with an empty one (absent semantics).
    Snapshot::Node with_vec{};
    with_vec.id = 0;
    with_vec.community = 1;
    with_vec.degree = 2;
    with_vec.label = "vec";
    with_vec.snippet = "has an embedding";
    with_vec.embedding = {0.5f, -0.25f, 0.125f, -0.0625f};
    Snapshot::Node without_vec{};
    without_vec.id = 1;
    without_vec.community = 2;
    without_vec.degree = 1;
    without_vec.label = "novec";
    without_vec.snippet = "no embedding";
    snap.nodes = {with_vec, without_vec};
    snap.edges = {Snapshot::Edge{0, 1, 0.5f, 0.0f, 0.0f, 0}};
    return snap;
}

} // namespace

TEST(GraphSnapshot, EmbeddingRoundTripsMsgpackFileAndBytes) {
    const Snapshot snap = embedded_snapshot();

    TempFile file(".aprn-snap");
    snap.write_msgpack(file.path());
    const auto back = Snapshot::read_msgpack(file.path());
    ASSERT_TRUE(back.has_value()) << back.error();
    expect_identical(snap, *back);
    ASSERT_EQ(back->nodes.size(), 2u);
    EXPECT_EQ(back->nodes[0].embedding,
              (std::vector<float>{0.5f, -0.25f, 0.125f, -0.0625f}));
    EXPECT_TRUE(back->nodes[1].embedding.empty());

    // The wire byte image is the file image (phase 9c): same bytes, same
    // decode, straight from memory.
    std::vector<std::byte> wire;
    snap.write_msgpack_bytes(wire);
    std::ifstream in(file.path(), std::ios::binary);
    std::string file_bytes((std::istreambuf_iterator<char>(in)),
                          std::istreambuf_iterator<char>());
    ASSERT_EQ(wire.size(), file_bytes.size());
    EXPECT_EQ(0, std::memcmp(wire.data(), file_bytes.data(), wire.size()));

    const auto from_wire = Snapshot::from_msgpack_bytes(wire);
    ASSERT_TRUE(from_wire.has_value()) << from_wire.error();
    expect_identical(snap, *from_wire);
}

TEST(GraphSnapshot, EmbeddingRoundTripsJson) {
    const Snapshot snap = embedded_snapshot();
    TempFile file(".aprn-snap.json");
    snap.write_json(file.path());
    const auto back = Snapshot::read_json(file.path());
    ASSERT_TRUE(back.has_value()) << back.error();
    expect_identical(snap, *back);
    ASSERT_EQ(back->nodes.size(), 2u);
    EXPECT_EQ(back->nodes[0].embedding,
              (std::vector<float>{0.5f, -0.25f, 0.125f, -0.0625f}));
    EXPECT_TRUE(back->nodes[1].embedding.empty());
}

TEST(GraphSnapshot, OldMsgpackWithoutEmbeddingStillReads) {
    // A pre-9c file: node maps carry the original 8 keys, no
    // "embedding". Schema evolution says such files keep reading, with the
    // vectors staying empty (the field is optional in both formats).
    msgpack::sbuffer buf;
    msgpack::packer<msgpack::sbuffer> pk(buf);
    pk.pack_map(10);
    pk.pack("version");   pk.pack(static_cast<uint32_t>(1));
    pk.pack("arena_path"); pk.pack("old.aprn");
    pk.pack("embed_dim");  pk.pack(static_cast<uint32_t>(4));
    pk.pack("timestamp");  pk.pack(static_cast<uint64_t>(1734000001));
    pk.pack("nodes");
    pk.pack_array(1);
    {
        pk.pack_map(8);
        pk.pack("id");          pk.pack(static_cast<uint32_t>(5));
        pk.pack("community");   pk.pack(static_cast<uint32_t>(0));
        pk.pack("sheaf_score"); pk.pack(0.0f);
        pk.pack("pos_x");       pk.pack(1.0f);
        pk.pack("pos_y");       pk.pack(2.0f);
        pk.pack("degree");      pk.pack(static_cast<uint32_t>(0));
        pk.pack("label");      pk.pack("legacy");
        pk.pack("snippet");    pk.pack("written before phase 9c");
    }
    pk.pack("edges");             pk.pack_array(0);
    pk.pack("persistence_bars");  pk.pack_array(0);
    pk.pack("worst_sheaf_edges"); pk.pack_array(0);
    pk.pack("mapper_nodes");      pk.pack_array(0);
    pk.pack("mapper_edges");      pk.pack_array(0);

    TempFile file(".aprn-snap");
    {
        std::ofstream out(file.path(), std::ios::binary);
        out.write(buf.data(), static_cast<std::streamsize>(buf.size()));
    }
    const auto back = Snapshot::read_msgpack(file.path());
    ASSERT_TRUE(back.has_value()) << back.error();
    ASSERT_EQ(back->nodes.size(), 1u);
    EXPECT_EQ(back->nodes[0].id, 5u);
    EXPECT_EQ(back->nodes[0].label, "legacy");
    EXPECT_TRUE(back->nodes[0].embedding.empty());
}

TEST(GraphSnapshot, FromBytesRejectsGarbage) {
    const std::byte garbage[] = {std::byte{0xC1}, std::byte{0xFF}};
    const auto result = Snapshot::from_msgpack_bytes(garbage);
    ASSERT_FALSE(result.has_value());
    EXPECT_NE(result.error(), std::string(""));

    const auto empty = Snapshot::from_msgpack_bytes({});
    ASSERT_FALSE(empty.has_value());

    // Trailing bytes after a complete image are refused on the wire
    // (the file reader shares this path now).
    std::vector<std::byte> wire;
    embedded_snapshot().write_msgpack_bytes(wire);
    wire.push_back(std::byte{0x00});
    const auto trailing = Snapshot::from_msgpack_bytes(wire);
    ASSERT_FALSE(trailing.has_value());
}

// ---- Byte profile (spec: profile before reducing snapshot detail) ----------

namespace {
uint64_t sum_parts(const apeiron::core::SnapshotByteProfile& p) {
    return p.geometry + p.embeddings + p.text + p.history + p.node_fields + p.edges + p.analysis + p.keys +
           p.header;
}
apeiron::core::GraphSnapshot profiled(uint32_t n, uint32_t dim, std::size_t log_bytes) {
    apeiron::core::GraphSnapshot s;
    s.embed_dim = dim;
    for (uint32_t i = 0; i < n; ++i) {
        apeiron::core::GraphSnapshot::Node nd{};
        nd.id = i;
        nd.pos_x = 0.3f + static_cast<float>(i);  // fractional: packed as float32
        nd.pos_y = 0.7f;
        nd.label = "node " + std::to_string(i);
        nd.snippet = "abc";
        nd.embedding.assign(dim, 0.25f);
        s.nodes.push_back(nd);
        if (i > 0) s.edges.push_back({i - 1, i, 1.0f, 1.0f, 1.0f, 0});
    }
    s.persistence_bars.push_back({0, 0.0f, 1.0f});
    s.event_log_image.assign(log_bytes, std::byte{7});
    return s;
}
}  // namespace

TEST(GraphSnapshot, TheByteProfileAccountsForEveryByteOfTheImage) {
    for (const auto& s : {profiled(0, 0, 0), profiled(1, 0, 0), profiled(50, 8, 300), profiled(300, 4, 70000)}) {
        std::vector<std::byte> image;
        s.write_msgpack_bytes(image);
        const auto p = s.byte_profile();
        EXPECT_EQ(p.total, image.size());
        EXPECT_EQ(sum_parts(p), p.total);
    }
    const auto s = profiled(50, 8, 300);
    const auto p = s.byte_profile();
    // Two float32 positions per node: 5 bytes each (msgpack-c packs a
    // whole-number float as an integer, so the test uses fractional ones).
    EXPECT_EQ(p.geometry, 50u * 10u);
    // An 8-float embedding: a fixarray header and 8 float32s.
    EXPECT_EQ(p.embeddings, 50u * (1u + 8u * 5u));
    // Field names: 68 bytes per node record, 46 per edge record.
    EXPECT_EQ(p.keys, 50u * 68u + 49u * 46u);
    // Labels and snippets as fixstr, plus the empty arena path.
    uint64_t text = 1;
    for (const auto& nd : s.nodes) text += 1 + nd.label.size() + 1 + nd.snippet.size();
    EXPECT_EQ(p.text, text);
    // The event log rides as a bin 16 blob (300 bytes) beside the stream id.
    EXPECT_GE(p.history, 3u + 300u);
    EXPECT_LT(p.history, 3u + 300u + 40u);
    EXPECT_GT(p.analysis, 0u);
    EXPECT_GT(p.edges, 0u);
    // Adding bytes to one part moves only that part.
    auto more = s;
    more.nodes[0].snippet += std::string(10, 'x');
    const auto q = more.byte_profile();
    EXPECT_EQ(q.text, p.text + 10);
    EXPECT_EQ(q.geometry, p.geometry);
    EXPECT_EQ(q.total, p.total + 10);
}

TEST(GraphSnapshot, AdoptLayoutKeepsSharedCoordinatesAndPlacesNewNodesAtTheirNeighbours) {
    using apeiron::core::GraphSnapshot;
    GraphSnapshot ref;
    for (uint32_t i = 0; i < 3; ++i) {
        GraphSnapshot::Node nd{};
        nd.id = i;
        nd.pos_x = 10.0f * static_cast<float>(i + 1);
        nd.pos_y = 5.0f;
        ref.nodes.push_back(nd);
    }
    GraphSnapshot now;
    for (uint32_t i = 0; i < 6; ++i) {
        GraphSnapshot::Node nd{};
        nd.id = i;
        nd.pos_x = 99.0f;
        nd.pos_y = 99.0f;
        now.nodes.push_back(nd);
    }
    now.edges.push_back({3, 0, 1, 1, 1, 0});  // 3 between 0 and 2
    now.edges.push_back({3, 2, 1, 1, 1, 0});
    now.edges.push_back({4, 3, 1, 1, 1, 0});  // 4 hangs off 3 (placed first: ascending id)
    // 5 has no neighbours: keeps its own position.
    EXPECT_EQ(now.adopt_layout(ref), 3u);
    for (uint32_t i = 0; i < 3; ++i) {
        EXPECT_EQ(now.nodes[i].pos_x, ref.nodes[i].pos_x);
        EXPECT_EQ(now.nodes[i].pos_y, ref.nodes[i].pos_y);
    }
    EXPECT_FLOAT_EQ(now.nodes[3].pos_x, 20.0f);  // (10 + 30) / 2
    EXPECT_FLOAT_EQ(now.nodes[3].pos_y, 5.0f);
    EXPECT_FLOAT_EQ(now.nodes[4].pos_x, 20.0f);  // at 3, placed just before it
    EXPECT_FLOAT_EQ(now.nodes[5].pos_x, 99.0f);
    // A reference sharing nothing keeps nothing.
    GraphSnapshot other;
    GraphSnapshot::Node far{};
    far.id = 77;
    other.nodes.push_back(far);
    auto copy = now;
    EXPECT_EQ(copy.adopt_layout(other), 0u);
    EXPECT_EQ(copy.nodes[0].pos_x, now.nodes[0].pos_x);
}

// Snapshots are written beside their target and renamed over it, so a
// viewer never reads a torn file and a write that cannot finish leaves the
// previous snapshot whole. A directory the writer may not add to refuses a
// rewrite that truncating in place would have let through.
TEST(GraphSnapshot, ARewriteThatCannotFinishLeavesThePreviousFileWhole) {
    if (::geteuid() == 0) GTEST_SKIP() << "permissions do not bind root";
    const auto dir = std::filesystem::temp_directory_path() /
                     ("aprn-snap-atomic-" + std::to_string(::getpid()));
    std::filesystem::remove_all(dir);
    std::filesystem::create_directories(dir);
    const auto path = dir / "view.aprn-snap";
    const Snapshot first = rich_snapshot();
    first.write_msgpack(path);
    const auto slurp = [&] {
        std::ifstream in(path, std::ios::binary);
        return std::string((std::istreambuf_iterator<char>(in)), {});
    };
    const std::string before = slurp();
    // Only the snapshot itself: no temporary left beside it.
    std::size_t entries = 0;
    for ([[maybe_unused]] const auto& e : std::filesystem::directory_iterator(dir)) ++entries;
    EXPECT_EQ(entries, 1u);

    std::filesystem::permissions(dir, std::filesystem::perms::owner_read | std::filesystem::perms::owner_exec);
    Snapshot second;
    EXPECT_THROW(second.write_msgpack(path), std::runtime_error);
    EXPECT_THROW(second.write_json(dir / "view.json"), std::runtime_error);
    std::filesystem::permissions(dir, std::filesystem::perms::owner_all);
    EXPECT_EQ(slurp(), before);
    const auto back = Snapshot::read_msgpack(path);
    ASSERT_TRUE(back.has_value()) << back.error();
    expect_identical(first, *back);
    std::filesystem::remove_all(dir);
}
