// The viewer protocol under hostile bytes (viz spec §6.2–6.3: "malformed
// input is an error result, never a crash"; spec ARC-03). Seeded mutations
// of a valid payload of every message type, and of a snapshot file image,
// go through every decoder. Each call returns an error with a message, or a
// value that encodes and decodes back to itself and that the viewer can
// apply. An event type or edge-delta kind this build does not know decodes
// (a newer engine may send one) and applies as nothing.
#include "apeiron/core/EventLog.hpp"
#include "apeiron/core/GraphSnapshot.hpp"
#include "apeiron/ipc/IpcClient.hpp"
#include "apeiron/ipc/Protocol.hpp"
#include "apeiron/viz/ReplayPanel.hpp"

#include <gtest/gtest.h>
#include <msgpack.hpp>

#include <cmath>
#include <cstdlib>
#include <functional>
#include <random>
#include <string>
#include <vector>

namespace {

using namespace apeiron;
using namespace apeiron::ipc;

core::GraphSnapshot rich_snapshot() {
    core::GraphSnapshot s;
    s.arena_path = "fixture.aprn";
    s.embed_dim = 2;
    s.timestamp = 1700000000;
    for (uint32_t i = 0; i < 4; ++i)
        s.nodes.push_back({.id = i, .community = i % 2, .sheaf_score = 0.25f * static_cast<float>(i),
                           .pos_x = static_cast<float>(i), .pos_y = -static_cast<float>(i), .degree = 2,
                           .label = "n" + std::to_string(i), .snippet = "text " + std::to_string(i),
                           .embedding = {0.5f, -0.5f}});
    s.edges = {{0, 1, 0.9f, 1.0f, 0.1f, 0}, {1, 2, 0.8f, 0.5f, 0.2f, 1}, {2, 3, 0.7f, 0.25f, 0.3f, 0}};
    s.persistence_bars = {{0, 0.0f, 0.5f}, {1, 0.25f, std::numeric_limits<float>::infinity()}};
    s.worst_sheaf_edges = {{0, 1, 0.75f}};
    s.mapper_nodes = {{0, 0, 0.5f, {0, 1}}, {1, 1, 1.5f, {2, 3}}};
    s.mapper_edges = {{0, 1, 1.0f, 1.0f, 1.0f, 0}};
    core::EventLog log;
    log.record(core::EventType::EdgeAdded, 0, 1, 0.9f, 0);
    log.record(core::EventType::NodeScoreUpdated, 2, 0, 0.5f);
    log.write_to(s.event_log_image);
    s.stream_id = 9;
    s.history_known = true;
    s.history_first_seq = 1;
    s.history_last_seq = 2;
    return s;
}

std::vector<std::byte> mutate(std::vector<std::byte> b, std::mt19937_64& rng) {
    const auto pick = [&](std::size_t n) { return n == 0 ? 0 : static_cast<std::size_t>(rng() % n); };
    // Bytes that MessagePack reads as headers: large lengths, maps, arrays,
    // extension types, float markers.
    static const uint8_t kHeaders[] = {0xc0, 0xc2, 0xc3, 0xc4, 0xc5, 0xc6, 0xc7, 0xca, 0xcb, 0xcc, 0xcf,
                                       0xd0, 0xd3, 0xd9, 0xda, 0xdb, 0xdc, 0xdd, 0xde, 0xdf, 0xff, 0x80,
                                       0x90, 0xa0, 0x7f, 0x00};
    const int edits = 1 + static_cast<int>(rng() % 3);
    for (int e = 0; e < edits; ++e) {
        switch (rng() % 6) {
            case 0:
                if (!b.empty()) b[pick(b.size())] ^= static_cast<std::byte>(1u << (rng() % 8));
                break;
            case 1:
                if (!b.empty()) b[pick(b.size())] = static_cast<std::byte>(kHeaders[pick(sizeof(kHeaders))]);
                break;
            case 2:
                b.resize(pick(b.size() + 1));
                break;
            case 3:
                if (!b.empty()) {
                    const auto a = pick(b.size());
                    b.erase(b.begin() + static_cast<std::ptrdiff_t>(a),
                            b.begin() + static_cast<std::ptrdiff_t>(std::min(b.size(), a + 1 + pick(8))));
                }
                break;
            case 4: {
                const auto at = pick(b.size() + 1);
                b.insert(b.begin() + static_cast<std::ptrdiff_t>(at), static_cast<std::byte>(rng() & 0xff));
                break;
            }
            default:
                if (!b.empty()) {
                    const auto a = pick(b.size());
                    const std::vector<std::byte> slice(b.begin() + static_cast<std::ptrdiff_t>(a),
                                                       b.begin() + static_cast<std::ptrdiff_t>(
                                                                       std::min(b.size(), a + 1 + pick(16))));
                    b.insert(b.begin() + static_cast<std::ptrdiff_t>(pick(b.size() + 1)), slice.begin(), slice.end());
                }
                break;
        }
    }
    return b;
}

bool known(core::EventType t) {
    return static_cast<uint8_t>(t) <= static_cast<uint8_t>(core::EventType::ConsistencyComputed);
}

std::vector<std::byte> image_of(const core::GraphSnapshot& s) {
    std::vector<std::byte> out;
    s.write_msgpack_bytes(out);
    return out;
}

// Apply decoded events as the viewer's replay does: any event is safe, and
// an unknown type changes nothing.
void apply_events(std::span<const core::GraphEvent> events, const std::string& what,
                  const std::function<void(const std::string&)>& note) {
    auto snap = rich_snapshot();
    for (const auto& e : events) {
        const auto before = image_of(snap);
        viz::apply_graph_event(snap, e);
        if (!known(e.type) && image_of(snap) != before)
            note(what + ": unknown event type " + std::to_string(static_cast<int>(e.type)) + " changed the graph");
    }
    (void)viz::rewind_to_window_start(rich_snapshot(), events);
}

// Decode with every decoder. A success must re-encode to bytes that decode
// to the same encoding (a fixed point), and its events must be known.
void expect_safe(const std::vector<std::byte>& payload, const std::string& origin, std::vector<std::string>& bad) {
    const std::span<const std::byte> p(payload);
    const auto note = [&](const std::string& what) {
        if (bad.size() < 20) bad.push_back(what + " (" + origin + ", " + std::to_string(payload.size()) + " bytes)");
    };
    const auto err = [&](const std::string& name, const std::string& e) {
        if (e.empty()) note(name + ": an error without a message");
    };
    try {
        if (auto v = decode_snapshot_frame(p)) {
            const auto again = encode_full_snapshot(v->snapshot, v->watermark);
            auto w = decode_snapshot_frame(again);
            if (!w) note("snapshot re-encode fails: " + w.error());
            else if (encode_full_snapshot(w->snapshot, w->watermark) != again) note("snapshot not a fixed point");
            core::EventLog log;
            log.read_from(v->snapshot.event_log_image);
            apply_events(log.events(), "snapshot history", note);
            auto live = rich_snapshot();
            apply_snapshot(live, v->snapshot);
        } else err("snapshot", v.error());
        if (auto v = decode_edge_delta(p)) {
            const auto again = encode_edge_delta(*v);
            auto w = decode_edge_delta(again);
            if (!w || encode_edge_delta(*w) != again) note("edge delta not a fixed point");
            auto snap = rich_snapshot();
            const auto before = image_of(snap);
            apply_edge_delta(snap, *v);
            if (static_cast<uint8_t>(v->kind) > 2 && image_of(snap) != before)
                note("unknown edge delta kind " + std::to_string(static_cast<int>(v->kind)) + " changed the graph");
        } else err("edge delta", v.error());
        if (auto v = decode_node_delta(p)) {
            const auto again = encode_node_delta(*v);
            auto w = decode_node_delta(again);
            if (!w || encode_node_delta(*w) != again) note("node delta not a fixed point");
            auto snap = rich_snapshot();
            apply_node_delta(snap, *v);
        } else err("node delta", v.error());
        if (auto v = decode_layout_update(p)) {
            const auto again = encode_layout_update(*v);
            auto w = decode_layout_update(again);
            if (!w || encode_layout_update(*w) != again) note("layout update not a fixed point");
            auto snap = rich_snapshot();
            apply_layout_update(snap, *v);
        } else err("layout update", v.error());
        if (auto v = decode_command_result(p)) {
            const auto again = encode_command_result(*v);
            auto w = decode_command_result(again);
            if (!w || encode_command_result(*w) != again) note("command result not a fixed point");
        } else err("command result", v.error());
        if (auto v = decode_event_batch_frame(p)) {
            const auto again = encode_event_batch(v->events, v->first_seq, v->stream_id);
            auto w = decode_event_batch_frame(again);
            if (!w || encode_event_batch(w->events, w->first_seq, w->stream_id) != again)
                note("event batch not a fixed point");
            apply_events(v->events, "event batch", note);
        } else err("event batch", v.error());
        if (auto v = decode_command_request(p)) {
            const auto again = encode_command_request(*v);
            auto w = decode_command_request(again);
            if (!w || encode_command_request(*w) != again) note("command request not a fixed point");
        } else err("command request", v.error());
        if (auto v = decode_cancel_request(p); !v) err("cancel", v.error());
        if (auto v = decode_layout_request(p); !v) err("layout request", v.error());
        if (auto v = decode_subgraph_request(p); !v) err("subgraph", v.error());
        if (auto v = decode_heartbeat(p); !v) err("heartbeat", v.error());
        if (auto v = core::GraphSnapshot::from_msgpack_bytes(p); !v) err("snapshot image", v.error());
        core::EventLog raw;
        raw.read_from(p);
        apply_events(raw.events(), "event log image", note);
    } catch (const std::exception& ex) {
        note(std::string("threw ") + ex.what());
    }
}

std::vector<std::vector<std::byte>> seeds() {
    const auto snap = rich_snapshot();
    std::vector<std::vector<std::byte>> out;
    out.push_back(encode_full_snapshot(snap, 42));
    out.push_back(encode_edge_delta({EdgeDeltaKind::Update, 1, 2, 0.5f, 1.0f, 0.25f, 1, 7, 9}));
    out.push_back(encode_node_delta({3, 1, 0.5f, true, false, 8, 9}));
    out.push_back(encode_layout_update({{{0, 1.0f, 2.0f}, {3, -1.0f, 0.5f}}}));
    out.push_back(encode_command_result({5, true, "done"}));
    const std::vector<core::GraphEvent> events = {{core::EventType::EdgeAdded, 10, 0, 1, 0.9f, 0},
                                                  {core::EventType::CommunityChanged, 11, 2, 0, 1.0f, 0}};
    out.push_back(encode_event_batch(events, 3, 9));
    out.push_back(encode_command_request({6, "STATS"}));
    out.push_back(encode_cancel_request({6}));
    out.push_back(encode_layout_request({}));
    out.push_back(encode_subgraph_request({2, 3}));
    out.push_back(encode_heartbeat({}));
    std::vector<std::byte> image;
    snap.write_msgpack_bytes(image);
    out.push_back(image);
    out.push_back(snap.event_log_image);
    return out;
}

} // namespace

TEST(IpcFuzz, EveryDecoderSurvivesMutatedPayloadsOfEveryMessage) {
    const auto base = seeds();
    std::vector<std::string> bad;
    for (const auto& s : base) expect_safe(s, "seed", bad);
    ASSERT_TRUE(bad.empty()) << bad.front();
    const auto env_num = [](const char* name, uint64_t fallback) {
        const char* v = std::getenv(name);
        return v && *v ? std::stoull(v) : fallback;
    };
    const uint64_t rounds = env_num("APRN_FUZZ_ROUNDS", 20000);
    std::mt19937_64 rng(env_num("APRN_FUZZ_SEED", 20261219));
    for (uint64_t round = 0; round < rounds && bad.size() < 20; ++round)
        expect_safe(mutate(base[rng() % base.size()], rng), "round " + std::to_string(round), bad);
    std::string all;
    for (const auto& b : bad) all += "\n  " + b;
    EXPECT_TRUE(bad.empty()) << bad.size() << " problems:" << all;
}

TEST(IpcFuzz, DeclaredLengthsBeyondThePayloadAreRefusedWithoutAllocating) {
    // A map, array, string or binary header that declares 2^32-1 elements
    // in a few bytes must be refused, not reserved.
    std::vector<std::string> bad;
    for (const uint8_t head : {uint8_t{0xdd}, uint8_t{0xdf}, uint8_t{0xdb}, uint8_t{0xc6}}) {
        std::vector<std::byte> p{std::byte{0xdf}, std::byte{0}, std::byte{0}, std::byte{0}, std::byte{2},
                                 std::byte{0xa4}, std::byte{'t'}, std::byte{'y'}, std::byte{'p'}, std::byte{'e'},
                                 std::byte{0x01}, std::byte{0xa5}, std::byte{'n'}, std::byte{'o'}, std::byte{'d'},
                                 std::byte{'e'}, std::byte{'s'}, std::byte{head}, std::byte{0xff}, std::byte{0xff},
                                 std::byte{0xff}, std::byte{0xff}};
        expect_safe(p, "header " + std::to_string(head), bad);
        // An event log image declaring 2^64-1 events.
        std::vector<std::byte> log(8, std::byte{0xff});
        expect_safe(log, "event count", bad);
    }
    std::string all;
    for (const auto& b : bad) all += "\n  " + b;
    EXPECT_TRUE(bad.empty()) << all;

    // The refusal comes from the declared size itself, before msgpack
    // reserves anything: five bytes declaring 2^32 - 1 map entries used to
    // reserve 128 GiB (and an array 64 GiB) and fail only later, for want
    // of bytes. That is cheap address space under overcommit and an
    // out-of-memory failure without it; a sanitizer made it take minutes.
    // (String and binary headers allocate nothing until their bytes have
    // arrived, so they fail for want of bytes; the sweep above covers them.)
    for (const uint8_t head : {uint8_t{0xdf}, uint8_t{0xdd}}) {
        const std::vector<std::byte> frame{std::byte{head}, std::byte{0xff}, std::byte{0xff},
                                           std::byte{0xff}, std::byte{0xff}};
        const auto delta = decode_edge_delta(frame);
        ASSERT_FALSE(delta.has_value());
        EXPECT_NE(delta.error().find("size overflow"), std::string::npos)
            << "header " << int(head) << ": " << delta.error();
        const auto snap = core::GraphSnapshot::from_msgpack_bytes(frame);
        ASSERT_FALSE(snap.has_value());
        EXPECT_NE(snap.error().find("size overflow"), std::string::npos)
            << "header " << int(head) << ": " << snap.error();
    }
}

namespace {

// An EdgeDelta map packed by hand, with kind and edge_type as given.
std::vector<std::byte> edge_delta_with(uint64_t kind, uint64_t edge_type) {
    msgpack::sbuffer buf;
    msgpack::packer<msgpack::sbuffer> pk(buf);
    pk.pack_map(8);
    pk.pack("type"); pk.pack(static_cast<uint8_t>(MessageType::EdgeDelta));
    pk.pack("kind"); pk.pack(kind);
    pk.pack("source"); pk.pack(uint32_t{0});
    pk.pack("target"); pk.pack(uint32_t{2});
    pk.pack("weight"); pk.pack(0.5f);
    pk.pack("length"); pk.pack(1.0f);
    pk.pack("conductivity"); pk.pack(0.25f);
    pk.pack("edge_type"); pk.pack(edge_type);
    const auto* d = reinterpret_cast<const std::byte*>(buf.data());
    return {d, d + buf.size()};
}

} // namespace

TEST(IpcFuzz, AFieldWiderThanItsByteIsRefusedAndAnUnknownKindAppliesAsNothing) {
    // kind and edge_type are one byte on the wire: 256 is malformed, not a
    // wrapped 0 (Add). A kind that fits but this build does not know decodes
    // and changes nothing.
    ASSERT_TRUE(decode_edge_delta(edge_delta_with(0, 1)).has_value());
    for (const auto& [kind, type] : {std::pair<uint64_t, uint64_t>{256, 0}, {0, 256}, {uint64_t{1} << 40, 0}}) {
        const auto d = decode_edge_delta(edge_delta_with(kind, type));
        ASSERT_FALSE(d.has_value()) << kind << " " << type;
        EXPECT_NE(d.error().find("bad field"), std::string::npos) << d.error();
    }
    const auto unknown = decode_edge_delta(edge_delta_with(7, 0));
    ASSERT_TRUE(unknown.has_value()) << unknown.error();
    EXPECT_EQ(static_cast<int>(unknown->kind), 7);
    auto snap = rich_snapshot();
    const auto before = image_of(snap);
    apply_edge_delta(snap, *unknown);
    EXPECT_EQ(image_of(snap), before);
    apply_edge_delta(snap, *decode_edge_delta(edge_delta_with(0, 1)));  // a real Add
    EXPECT_NE(image_of(snap), before);

    // An event type this build does not know replays as nothing.
    core::GraphEvent future{static_cast<core::EventType>(200), 5, 0, 2, 1.0f, 0};
    const auto batch = decode_event_batch(encode_event_batch(std::span(&future, 1), 1, 9));
    ASSERT_TRUE(batch.has_value());
    ASSERT_EQ(batch->size(), 1u);
    auto replayed = rich_snapshot();
    viz::apply_graph_event(replayed, (*batch)[0]);
    EXPECT_EQ(image_of(replayed), image_of(rich_snapshot()));
}
