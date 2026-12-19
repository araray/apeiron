// src/ipc/Protocol.cpp
// ============================================================================
// Apeiron — IPC wire protocol codecs (Tier-3, viz spec §6.3)
// ============================================================================
//
// Every payload is a MessagePack map whose first key is "type"; see the
// header for the full contract. The two heavy messages reuse the core
// serializers: FullSnapshot embeds GraphSnapshot::write_msgpack_bytes as
// a BIN blob, EventBatch embeds the EventLog::write_to image likewise.
//
// ============================================================================

#include "apeiron/ipc/Protocol.hpp"
#include "apeiron/core/MsgpackLimit.hpp"

// msgpack-c's own headers trip -Wsign-conversion inside sysdep.hpp's
// byte-swap macros (int64_t -> uint64_t), both when the adaptors compile
// and when pack/unpack templates are instantiated. The warning locations
// live in the header, so the suppression has to be active while it is
// being parsed; a pragma at the point of use does not reach them
// (same idiom as src/core/GraphSnapshot.cpp).
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wsign-conversion"
#include <msgpack.hpp>
#pragma GCC diagnostic pop

#include <cstring>
#include <stdexcept>
#include <string_view>

namespace apeiron::ipc {

namespace {

std::vector<std::byte> to_bytes(const msgpack::sbuffer& buf)
{
    const auto* raw = reinterpret_cast<const std::byte*>(buf.data());
    return std::vector<std::byte>(raw, raw + buf.size());
}

void pack_bin(msgpack::packer<msgpack::sbuffer>& pk,
             std::span<const std::byte> data)
{
    pk.pack_bin(static_cast<uint32_t>(data.size()));
    pk.pack_bin_body(reinterpret_cast<const char*>(data.data()),
                     static_cast<uint32_t>(data.size()));
}

/// The MessagePack payload of one message: an already-unpacked object.
struct Unpacked {
    msgpack::object_handle handle;
    msgpack::object root;
};

[[nodiscard]] std::expected<Unpacked, std::string>
try_unpack(std::span<const std::byte> payload, std::string_view what)
{
    if (payload.empty()) {
        return std::unexpected(std::string(what) + ": payload is empty");
    }
    try {
        Unpacked u{};
        std::size_t off = 0;
        u.handle = msgpack::unpack(
            reinterpret_cast<const char*>(payload.data()), payload.size(), off,
            nullptr, nullptr, core::msgpack_limit_for(payload.size()));
        u.root = u.handle.get();
        return u;
    } catch (const std::exception& e) {
        return std::unexpected(std::string(what) +
                               ": not valid MessagePack: " + e.what());
    } catch (...) {
        return std::unexpected(std::string(what) +
                               ": not valid MessagePack: unknown error");
    }
}

[[nodiscard]] const msgpack::object*
find_field(const msgpack::object& root, std::string_view key)
{
    if (root.type != msgpack::type::MAP) return nullptr;
    const auto* entries = root.via.map.ptr;
    const auto count = root.via.map.size;
    for (std::size_t i = 0; i < count; ++i) {
        const msgpack::object_kv& kv = entries[i];
        if (kv.key.type == msgpack::type::STR &&
            std::string_view(kv.key.via.str.ptr, kv.key.via.str.size) ==
                key) {
            return &kv.val;
        }
    }
    return nullptr;
}

[[nodiscard]] std::optional<MessageType>
leading_type(const msgpack::object& root)
{
    if (root.type != msgpack::type::MAP || root.via.map.size == 0) {
        return std::nullopt;
    }
    const msgpack::object_kv& kv = root.via.map.ptr[0];
    if (kv.key.type != msgpack::type::STR ||
        std::string_view(kv.key.via.str.ptr, kv.key.via.str.size) != "type") {
        return std::nullopt;
    }
    const msgpack::object& val = kv.val;
    if (val.type != msgpack::type::POSITIVE_INTEGER || val.via.u64 > 0xFF) {
        return std::nullopt;
    }
    return static_cast<MessageType>(val.via.u64);
}

/// Validates that the payload's leading type is the expected one and
/// returns the unpacked root for field extraction.
[[nodiscard]] std::expected<Unpacked, std::string>
expect_type(std::span<const std::byte> payload, MessageType type,
           std::string_view what)
{
    auto unpacked = try_unpack(payload, what);
    if (!unpacked) return std::unexpected(unpacked.error());
    const auto got = leading_type(unpacked->root);
    if (!got || *got != type) {
        return std::unexpected(std::string(what) +
                               ": payload is not a " +
                               std::to_string(static_cast<unsigned>(
                                   static_cast<uint8_t>(type))) +
                               "-typed message");
    }
    return unpacked;
}

/// Field extraction that converts decode failures into error strings.
/// as<T>() accepts the packed representation plus lossless int/float
/// widening, and throws on anything else — exactly the reject-set we
/// want.
template <typename T>
[[nodiscard]] T required_field(const msgpack::object& root,
                               std::string_view key, std::string_view what)
{
    const msgpack::object* field = find_field(root, key);
    if (field == nullptr) {
        throw std::runtime_error(std::string(what) + ": missing field '" +
                                std::string(key) + "'");
    }
    try {
        return field->as<T>();
    } catch (const std::exception& e) {
        throw std::runtime_error(std::string(what) + ": bad field '" +
                                std::string(key) + "': " + e.what());
    }
}

/// Runs a field-extraction lambda, mapping throws to error results.
template <typename T, typename Fill>
[[nodiscard]] std::expected<T, std::string>
decode_fields(std::span<const std::byte> payload, MessageType type,
             std::string_view what, Fill&& fill)
{
    auto unpacked = expect_type(payload, type, what);
    if (!unpacked) return std::unexpected(unpacked.error());
    try {
        T value{};
        fill(unpacked->root, value);
        return value;
    } catch (const std::exception& e) {
        return std::unexpected(std::string(e.what()));
    }
}

} // namespace

// ---- FullSnapshot ------------------------------------------------------------

std::vector<std::byte>
encode_full_snapshot(const core::GraphSnapshot& snap, uint64_t watermark)
{
    std::vector<std::byte> image;
    snap.write_msgpack_bytes(image);

    msgpack::sbuffer buf;
    msgpack::packer<msgpack::sbuffer> pk(buf);
    pk.pack_map(3);
    pk.pack("type");
    pk.pack(static_cast<uint8_t>(MessageType::FullSnapshot));
    pk.pack("snapshot");
    pack_bin(pk, image);
    pk.pack("watermark");
    pk.pack(watermark);
    return to_bytes(buf);
}

std::expected<SnapshotFrame, std::string>
decode_snapshot_frame(std::span<const std::byte> payload)
{
    auto snap = decode_full_snapshot(payload);
    if (!snap) return std::unexpected(snap.error());
    SnapshotFrame frame;
    frame.snapshot = std::move(*snap);
    auto unpacked = expect_type(payload, MessageType::FullSnapshot,
                                "ipc::decode_snapshot_frame");
    if (unpacked) {
        if (const msgpack::object* w = find_field(unpacked->root, "watermark")) {
            try {
                frame.watermark = w->as<uint64_t>();
            } catch (const std::exception& e) {
                return std::unexpected(std::string("ipc::decode_snapshot_frame: bad "
                                                   "field 'watermark': ") + e.what());
            }
        }
    }
    return frame;
}

std::expected<core::GraphSnapshot, std::string>
decode_full_snapshot(std::span<const std::byte> payload)
{
    constexpr std::string_view kWhat = "ipc::decode_full_snapshot";
    auto unpacked = expect_type(payload, MessageType::FullSnapshot, kWhat);
    if (!unpacked) return std::unexpected(unpacked.error());

    const msgpack::object* field = find_field(unpacked->root, "snapshot");
    if (field == nullptr || field->type != msgpack::type::BIN) {
        return std::unexpected(std::string(kWhat) +
                               ": missing BIN field 'snapshot'");
    }
    const auto* raw = reinterpret_cast<const std::byte*>(field->via.bin.ptr);
    return core::GraphSnapshot::from_msgpack_bytes(
        std::span<const std::byte>(raw, field->via.bin.size));
}

// ---- EdgeDelta ---------------------------------------------------------------

std::vector<std::byte> encode_edge_delta(const EdgeDelta& delta)
{
    msgpack::sbuffer buf;
    msgpack::packer<msgpack::sbuffer> pk(buf);
    pk.pack_map(10);
    pk.pack("type");
    pk.pack(static_cast<uint8_t>(MessageType::EdgeDelta));
    pk.pack("seq");
    pk.pack(delta.seq);
    pk.pack("stream");
    pk.pack(delta.stream_id);
    pk.pack("kind");
    pk.pack(static_cast<uint8_t>(delta.kind));
    pk.pack("source");
    pk.pack(delta.source);
    pk.pack("target");
    pk.pack(delta.target);
    pk.pack("weight");
    pk.pack(delta.weight);
    pk.pack("length");
    pk.pack(delta.length);
    pk.pack("conductivity");
    pk.pack(delta.conductivity);
    pk.pack("edge_type");
    pk.pack(delta.edge_type);
    return to_bytes(buf);
}

std::expected<EdgeDelta, std::string>
decode_edge_delta(std::span<const std::byte> payload)
{
    constexpr std::string_view kWhat = "ipc::decode_edge_delta";
    return decode_fields<EdgeDelta>(payload, MessageType::EdgeDelta, kWhat,
                                    [&](const msgpack::object& root,
                                        EdgeDelta& d) {
                                        // One byte on the wire: a wider value is
                                        // malformed, not wrapped (256 is not Add).
                                        // An unknown kind that fits decodes and
                                        // applies as nothing (apply_edge_delta).
                                        d.kind = static_cast<EdgeDeltaKind>(
                                            required_field<uint8_t>(root,
                                                                    "kind",
                                                                    kWhat));
                                        d.source =
                                            required_field<uint32_t>(root,
                                                                     "source",
                                                                     kWhat);
                                        d.target =
                                            required_field<uint32_t>(root,
                                                                     "target",
                                                                     kWhat);
                                        d.weight =
                                            required_field<float>(root,
                                                                 "weight",
                                                                 kWhat);
                                        d.length =
                                            required_field<float>(root,
                                                                 "length",
                                                                 kWhat);
                                        d.conductivity =
                                            required_field<float>(
                                                root, "conductivity", kWhat);
                                        d.edge_type =
                                            required_field<uint8_t>(
                                                root, "edge_type", kWhat);
                                        if (find_field(root, "seq")) {
                                            d.seq = required_field<uint64_t>(
                                                root, "seq", kWhat);
                                        }
                                        if (find_field(root, "stream")) {
                                            d.stream_id = required_field<uint64_t>(
                                                root, "stream", kWhat);
                                        }
                                    });
}

// ---- NodeDelta ---------------------------------------------------------------

std::vector<std::byte> encode_node_delta(const NodeDelta& delta)
{
    msgpack::sbuffer buf;
    msgpack::packer<msgpack::sbuffer> pk(buf);
    pk.pack_map(4u + (delta.has_community ? 1u : 0u) +
                (delta.has_sheaf_score ? 1u : 0u));
    pk.pack("type");
    pk.pack(static_cast<uint8_t>(MessageType::NodeDelta));
    pk.pack("seq");
    pk.pack(delta.seq);
    pk.pack("stream");
    pk.pack(delta.stream_id);
    pk.pack("id");
    pk.pack(delta.id);
    // Absent fields are omitted, never sent as zero (review gap G4).
    if (delta.has_community) {
        pk.pack("community");
        pk.pack(delta.community);
    }
    if (delta.has_sheaf_score) {
        pk.pack("sheaf_score");
        pk.pack(delta.sheaf_score);
    }
    return to_bytes(buf);
}

std::expected<NodeDelta, std::string>
decode_node_delta(std::span<const std::byte> payload)
{
    constexpr std::string_view kWhat = "ipc::decode_node_delta";
    return decode_fields<NodeDelta>(payload, MessageType::NodeDelta, kWhat,
                                    [&](const msgpack::object& root,
                                        NodeDelta& d) {
                                        d.id = required_field<uint32_t>(
                                            root, "id", kWhat);
                                        d.has_community =
                                            find_field(root, "community") != nullptr;
                                        if (d.has_community) {
                                            d.community = required_field<uint32_t>(
                                                root, "community", kWhat);
                                        }
                                        d.has_sheaf_score =
                                            find_field(root, "sheaf_score") != nullptr;
                                        if (d.has_sheaf_score) {
                                            d.sheaf_score = required_field<float>(
                                                root, "sheaf_score", kWhat);
                                        }
                                        if (find_field(root, "seq")) {
                                            d.seq = required_field<uint64_t>(
                                                root, "seq", kWhat);
                                        }
                                        if (find_field(root, "stream")) {
                                            d.stream_id = required_field<uint64_t>(
                                                root, "stream", kWhat);
                                        }
                                    });
}

// ---- LayoutUpdate ------------------------------------------------------------

std::vector<std::byte>
encode_layout_update(const LayoutUpdate& update)
{
    msgpack::sbuffer buf;
    msgpack::packer<msgpack::sbuffer> pk(buf);
    pk.pack_map(2);
    pk.pack("type");
    pk.pack(static_cast<uint8_t>(MessageType::LayoutUpdate));
    pk.pack("positions");
    pk.pack_array(static_cast<uint32_t>(update.positions.size()));
    for (const LayoutUpdate::NodePos& pos : update.positions) {
        pk.pack_map(3);
        pk.pack("id");
        pk.pack(pos.id);
        pk.pack("x");
        pk.pack(pos.x);
        pk.pack("y");
        pk.pack(pos.y);
    }
    return to_bytes(buf);
}

std::expected<LayoutUpdate, std::string>
decode_layout_update(std::span<const std::byte> payload)
{
    constexpr std::string_view kWhat = "ipc::decode_layout_update";
    return decode_fields<LayoutUpdate>(
        payload, MessageType::LayoutUpdate, kWhat,
        [&](const msgpack::object& root, LayoutUpdate& u) {
            const msgpack::object* arr = find_field(root, "positions");
            if (arr == nullptr || arr->type != msgpack::type::ARRAY) {
                throw std::runtime_error(std::string(kWhat) +
                                        ": missing array field "
                                        "'positions'");
            }
            u.positions.reserve(arr->via.array.size);
            for (std::size_t i = 0; i < arr->via.array.size; ++i) {
                const msgpack::object& entry = arr->via.array.ptr[i];
                LayoutUpdate::NodePos pos{};
                pos.id = required_field<uint32_t>(entry, "id", kWhat);
                pos.x = required_field<float>(entry, "x", kWhat);
                pos.y = required_field<float>(entry, "y", kWhat);
                u.positions.push_back(pos);
            }
        });
}

// ---- CommandResult / CommandRequest ------------------------------------------

std::vector<std::byte>
encode_command_result(const CommandResult& result)
{
    msgpack::sbuffer buf;
    msgpack::packer<msgpack::sbuffer> pk(buf);
    pk.pack_map(4);
    pk.pack("type");
    pk.pack(static_cast<uint8_t>(MessageType::CommandResult));
    pk.pack("id");
    pk.pack(result.id);
    pk.pack("ok");
    pk.pack(result.ok);
    pk.pack("message");
    pk.pack(result.message);
    return to_bytes(buf);
}

std::expected<CommandResult, std::string>
decode_command_result(std::span<const std::byte> payload)
{
    constexpr std::string_view kWhat = "ipc::decode_command_result";
    return decode_fields<CommandResult>(
        payload, MessageType::CommandResult, kWhat,
        [&](const msgpack::object& root, CommandResult& r) {
            r.id = required_field<uint32_t>(root, "id", kWhat);
            r.ok = required_field<bool>(root, "ok", kWhat);
            r.message = required_field<std::string>(root, "message", kWhat);
        });
}

std::vector<std::byte>
encode_command_request(const CommandRequest& request)
{
    msgpack::sbuffer buf;
    msgpack::packer<msgpack::sbuffer> pk(buf);
    pk.pack_map(3);
    pk.pack("type");
    pk.pack(static_cast<uint8_t>(MessageType::CommandRequest));
    pk.pack("id");
    pk.pack(request.id);
    pk.pack("cql");
    pk.pack(request.cql);
    return to_bytes(buf);
}

std::expected<CommandRequest, std::string>
decode_command_request(std::span<const std::byte> payload)
{
    constexpr std::string_view kWhat = "ipc::decode_command_request";
    return decode_fields<CommandRequest>(
        payload, MessageType::CommandRequest, kWhat,
        [&](const msgpack::object& root, CommandRequest& r) {
            r.id = required_field<uint32_t>(root, "id", kWhat);
            r.cql = required_field<std::string>(root, "cql", kWhat);
        });
}

std::vector<std::byte>
encode_cancel_request(const CancelRequest& request)
{
    msgpack::sbuffer buf;
    msgpack::packer<msgpack::sbuffer> pk(buf);
    pk.pack_map(2);
    pk.pack("type");
    pk.pack(static_cast<uint8_t>(MessageType::CancelRequest));
    pk.pack("id");
    pk.pack(request.id);
    return to_bytes(buf);
}

std::expected<CancelRequest, std::string>
decode_cancel_request(std::span<const std::byte> payload)
{
    constexpr std::string_view kWhat = "ipc::decode_cancel_request";
    return decode_fields<CancelRequest>(
        payload, MessageType::CancelRequest, kWhat,
        [&](const msgpack::object& root, CancelRequest& r) {
            r.id = required_field<uint32_t>(root, "id", kWhat);
        });
}

// ---- EventBatch --------------------------------------------------------------

std::vector<std::byte>
encode_event_batch(std::span<const core::GraphEvent> events, uint64_t first_seq,
                   uint64_t stream_id)
{
    // The batch image is exactly what EventLog::write_to produces: fill a
    // scratch log (hook unset, so recording is a plain append), serialize
    // it, and ship it as the BIN blob.
    core::EventLog scratch;
    for (const core::GraphEvent& event : events) {
        scratch.record(event);
    }
    std::vector<std::byte> image;
    scratch.write_to(image);

    msgpack::sbuffer buf;
    msgpack::packer<msgpack::sbuffer> pk(buf);
    pk.pack_map(4);
    pk.pack("type");
    pk.pack(static_cast<uint8_t>(MessageType::EventBatch));
    pk.pack("events");
    pack_bin(pk, image);
    pk.pack("first_seq");
    pk.pack(first_seq);
    pk.pack("stream");
    pk.pack(stream_id);
    return to_bytes(buf);
}

std::expected<EventBatchFrame, std::string>
decode_event_batch_frame(std::span<const std::byte> payload)
{
    auto events = decode_event_batch(payload);
    if (!events) return std::unexpected(events.error());
    EventBatchFrame frame;
    frame.events = std::move(*events);
    auto unpacked = expect_type(payload, MessageType::EventBatch,
                                "ipc::decode_event_batch_frame");
    if (unpacked) {
        if (const msgpack::object* f = find_field(unpacked->root, "first_seq")) {
            try {
                frame.first_seq = f->as<uint64_t>();
            } catch (const std::exception& e) {
                return std::unexpected(std::string("ipc::decode_event_batch_frame: bad "
                                                   "field 'first_seq': ") + e.what());
            }
        }
        if (const msgpack::object* s = find_field(unpacked->root, "stream")) {
            try {
                frame.stream_id = s->as<uint64_t>();
            } catch (const std::exception& e) {
                return std::unexpected(std::string("ipc::decode_event_batch_frame: bad "
                                                   "field 'stream': ") + e.what());
            }
        }
    }
    return frame;
}

std::expected<std::vector<core::GraphEvent>, std::string>
decode_event_batch(std::span<const std::byte> payload)
{
    constexpr std::string_view kWhat = "ipc::decode_event_batch";
    auto unpacked = expect_type(payload, MessageType::EventBatch, kWhat);
    if (!unpacked) return std::unexpected(unpacked.error());

    const msgpack::object* field = find_field(unpacked->root, "events");
    if (field == nullptr || field->type != msgpack::type::BIN) {
        return std::unexpected(std::string(kWhat) +
                               ": missing BIN field 'events'");
    }
    const auto* raw = reinterpret_cast<const std::byte*>(field->via.bin.ptr);
    const std::span<const std::byte> image(raw, field->via.bin.size);

    // EventLog::read_from leaves the log untouched on short images but
    // reports nothing, so validate the fixed layout here first: 8-byte
    // count header + 22 bytes per event, exactly.
    constexpr std::size_t kHeader = 8;
    constexpr std::size_t kRecord = 22;
    if (image.size() < kHeader) {
        return std::unexpected(std::string(kWhat) +
                               ": event image is shorter than its "
                               "header");
    }
    std::uint64_t count = 0;
    std::memcpy(&count, image.data(), sizeof count);
    const auto expected_size = kHeader + kRecord * static_cast<std::size_t>(count);
    if (image.size() != expected_size) {
        return std::unexpected(std::string(kWhat) +
                               ": event image size mismatch");
    }

    core::EventLog scratch;
    scratch.read_from(image);
    return scratch.events_since(0);
}

// ---- LayoutRequest / SubgraphRequest / Heartbeat ------------------------------

std::vector<std::byte> encode_layout_request(const LayoutRequest&)
{
    msgpack::sbuffer buf;
    msgpack::packer<msgpack::sbuffer> pk(buf);
    pk.pack_map(1);
    pk.pack("type");
    pk.pack(static_cast<uint8_t>(MessageType::LayoutRequest));
    return to_bytes(buf);
}

std::expected<LayoutRequest, std::string>
decode_layout_request(std::span<const std::byte> payload)
{
    constexpr std::string_view kWhat = "ipc::decode_layout_request";
    auto unpacked = expect_type(payload, MessageType::LayoutRequest, kWhat);
    if (!unpacked) return std::unexpected(unpacked.error());
    return LayoutRequest{};
}

std::vector<std::byte>
encode_subgraph_request(const SubgraphRequest& request)
{
    msgpack::sbuffer buf;
    msgpack::packer<msgpack::sbuffer> pk(buf);
    pk.pack_map(3);
    pk.pack("type");
    pk.pack(static_cast<uint8_t>(MessageType::SubgraphRequest));
    pk.pack("center");
    pk.pack(request.center);
    pk.pack("hops");
    pk.pack(request.hops);
    return to_bytes(buf);
}

std::expected<SubgraphRequest, std::string>
decode_subgraph_request(std::span<const std::byte> payload)
{
    constexpr std::string_view kWhat = "ipc::decode_subgraph_request";
    return decode_fields<SubgraphRequest>(
        payload, MessageType::SubgraphRequest, kWhat,
        [&](const msgpack::object& root, SubgraphRequest& r) {
            r.center = required_field<uint32_t>(root, "center", kWhat);
            r.hops = required_field<uint32_t>(root, "hops", kWhat);
        });
}

std::vector<std::byte> encode_heartbeat(const Heartbeat&)
{
    msgpack::sbuffer buf;
    msgpack::packer<msgpack::sbuffer> pk(buf);
    pk.pack_map(1);
    pk.pack("type");
    pk.pack(static_cast<uint8_t>(MessageType::Heartbeat));
    return to_bytes(buf);
}

std::expected<Heartbeat, std::string>
decode_heartbeat(std::span<const std::byte> payload)
{
    constexpr std::string_view kWhat = "ipc::decode_heartbeat";
    auto unpacked = expect_type(payload, MessageType::Heartbeat, kWhat);
    if (!unpacked) return std::unexpected(unpacked.error());
    return Heartbeat{};
}

// peek_message_type stays with the payload codecs (it inspects the
// payload, not the frame); the frame transport lives in FrameCodec.cpp.

std::optional<MessageType>
peek_message_type(std::span<const std::byte> payload)
{
    auto unpacked = try_unpack(payload, "ipc::peek_message_type");
    if (!unpacked) return std::nullopt;
    return leading_type(unpacked->root);
}

} // namespace apeiron::ipc
