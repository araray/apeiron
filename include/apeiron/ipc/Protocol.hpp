// include/apeiron/ipc/Protocol.hpp
// ============================================================================
// Apeiron — IPC wire protocol (Tier-3, viz spec §6.2 / §6.3)
// ============================================================================
//
// Messages are length-prefixed MessagePack frames (§6.2):
//
//   [4 bytes: payload length, uint32 LE] [N bytes: MessagePack payload]
//
// The payload is a MessagePack map whose FIRST key is "type" (the
// MessageType value); the encode_* helpers below build it in, and every
// decode_* rejects a payload whose leading type does not match. The
// heavy payloads reuse the existing core serializers instead of defining
// a second schema:
//
//   FullSnapshot -> {"type":0x01, "snapshot": BIN(GraphSnapshot image),
//                    "watermark": u64}
//   EventBatch   -> {"type":0x06, "events":  BIN(EventLog image),
//                    "first_seq": u64}
//
// where the BIN blobs are exactly what GraphSnapshot::write_msgpack_bytes
// and EventLog::write_to produce.
//
// Event sequence (spec v1.1 ARC-04 / T18): every event the engine records
// has a sequence number (EventLog::recorded_total at record time, from 1).
// EdgeDelta/NodeDelta carry their event's "seq", an EventBatch the seq of
// its first event (the batch is contiguous), and a FullSnapshot the
// watermark of the state it captured: every event with seq <= watermark is
// already reflected in it. A client drops deltas and replay events at or
// below the last watermark. Sequence 0 means "unsequenced" and is never
// dropped. All three keys are optional on decode (older peers omit them).
//
// Stream (spec v1.1 UX-04, wave 32): an event is identified by
// (stream_id, sequence). The engine draws a fresh nonzero stream id each
// time its server starts, so sequence 1 after a restart is not confused
// with sequence 1 before it. Deltas and batches carry it as "stream", a
// FullSnapshot inside the snapshot image (GraphSnapshot::stream_id, with
// the history range). 0 = a legacy peer: the client then reports legacy
// ordering instead of claiming gap detection (LiveSequencer.hpp).
//
// This header is msgpack-free (the ImGui-free precedent): consumers see
// plain structs and byte buffers.
//
// ============================================================================

#pragma once

#include "apeiron/core/EventLog.hpp"
#include "apeiron/core/GraphSnapshot.hpp"
#include "apeiron/ipc/Connection.hpp"

#include <cstddef>
#include <cstdint>
#include <expected>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace apeiron::ipc {

enum class MessageType : uint8_t {
    // Engine -> Viz
    FullSnapshot   = 0x01,  ///< Complete GraphSnapshot (on connect)
    EdgeDelta      = 0x02,  ///< Edge added/removed/updated
    NodeDelta      = 0x03,  ///< Node score/community changed
    LayoutUpdate   = 0x04,  ///< Updated positions (after re-layout)
    CommandResult  = 0x05,  ///< Response to a command from viz
    EventBatch     = 0x06,  ///< Batch of GraphEvents for replay

    // Viz -> Engine
    CommandRequest = 0x81,  ///< CQL command to execute
    LayoutRequest  = 0x82,  ///< Request re-layout
    SubgraphRequest = 0x83, ///< Request k-hop subgraph
    CancelRequest  = 0x84,  ///< Stop a queued or running command by id
    Heartbeat      = 0x8F,  ///< Keep-alive
};

// ---- Message structs (§6.3) --------------------------------------------------

enum class EdgeDeltaKind : uint8_t {
    Add    = 0,
    Remove = 1,
    Update = 2,
};

struct EdgeDelta {
    EdgeDeltaKind kind = EdgeDeltaKind::Add;
    uint32_t source = 0;
    uint32_t target = 0;
    float weight = 0.0f;
    float length = 0.0f;       ///< viz-side use (e.g. Physarum length)
    float conductivity = 0.0f; ///< viz-side use (Physarum conductivity)
    uint8_t edge_type = 0;    ///< core::EdgeType
    uint64_t seq = 0;          ///< Event sequence (0 = unsequenced); last so
                               ///< positional initializers stay valid
    uint64_t stream_id = 0;    ///< Engine stream (0 = legacy peer)
};

/// A node change. Only the fields flagged present are carried and applied:
/// an event that knows a score but not a community must not reset the
/// node's community (review gap G4).
struct NodeDelta {
    uint32_t id = 0;
    uint32_t community = 0;
    float sheaf_score = 0.0f;
    bool has_community = true;
    bool has_sheaf_score = true;
    uint64_t seq = 0;          ///< Event sequence (0 = unsequenced)
    uint64_t stream_id = 0;    ///< Engine stream (0 = legacy peer)
};

/// A decoded FullSnapshot with its watermark.
struct SnapshotFrame {
    core::GraphSnapshot snapshot;
    uint64_t watermark = 0;  ///< 0 = unsequenced (older engines)
};

/// A decoded EventBatch with the sequence of its first event.
struct EventBatchFrame {
    std::vector<core::GraphEvent> events;
    uint64_t first_seq = 0;  ///< 0 = unsequenced
    uint64_t stream_id = 0;  ///< 0 = legacy peer
};

struct LayoutUpdate {
    struct NodePos {
        uint32_t id = 0;
        float x = 0.0f;
        float y = 0.0f;
    };
    std::vector<NodePos> positions;
};

struct CommandResult {
    uint32_t id = 0;  ///< echo of the CommandRequest id
    bool ok = false;
    std::string message;
};

struct CommandRequest {
    uint32_t id = 0;
    std::string cql;
};

/// Stop the command with this id (spec ARC-03/04): a queued command is
/// answered "cancelled" without running; a running one gets a stop request
/// and answers with its own stopped result. An unknown or finished id is
/// ignored. A cancel has no reply of its own.
struct CancelRequest {
    uint32_t id = 0;
};

struct LayoutRequest {};

struct SubgraphRequest {
    uint32_t center = 0;
    uint32_t hops = 0;
};

struct Heartbeat {};

// ---- Payload codecs ----------------------------------------------------------
//
// encode_* return the complete MessagePack payload (type key included).
// decode_* take such a payload and reject anything whose leading "type"
// does not match the requested message, whose root is not a map, or whose
// fields are missing/wrongly typed — malformed input is an error result,
// never a crash.

std::vector<std::byte> encode_full_snapshot(const core::GraphSnapshot& snap,
                                            uint64_t watermark = 0);
/// FullSnapshot with its watermark (decode_full_snapshot drops it).
std::expected<SnapshotFrame, std::string>
decode_snapshot_frame(std::span<const std::byte> payload);
std::expected<core::GraphSnapshot, std::string>
decode_full_snapshot(std::span<const std::byte> payload);

std::vector<std::byte> encode_edge_delta(const EdgeDelta& delta);
std::expected<EdgeDelta, std::string>
decode_edge_delta(std::span<const std::byte> payload);

std::vector<std::byte> encode_node_delta(const NodeDelta& delta);
std::expected<NodeDelta, std::string>
decode_node_delta(std::span<const std::byte> payload);

std::vector<std::byte> encode_layout_update(const LayoutUpdate& update);
std::expected<LayoutUpdate, std::string>
decode_layout_update(std::span<const std::byte> payload);

std::vector<std::byte> encode_command_result(const CommandResult& result);
std::expected<CommandResult, std::string>
decode_command_result(std::span<const std::byte> payload);

std::vector<std::byte> encode_event_batch(std::span<const core::GraphEvent> events,
                                          uint64_t first_seq = 0,
                                          uint64_t stream_id = 0);
/// EventBatch with its first sequence (decode_event_batch drops it).
std::expected<EventBatchFrame, std::string>
decode_event_batch_frame(std::span<const std::byte> payload);

/// Decodes into a fresh vector (read_from semantics on a scratch log).
std::expected<std::vector<core::GraphEvent>, std::string>
decode_event_batch(std::span<const std::byte> payload);

std::vector<std::byte> encode_command_request(const CommandRequest& request);
std::expected<CommandRequest, std::string>
decode_command_request(std::span<const std::byte> payload);

std::vector<std::byte> encode_cancel_request(const CancelRequest& request);
std::expected<CancelRequest, std::string>
decode_cancel_request(std::span<const std::byte> payload);

std::vector<std::byte> encode_layout_request(const LayoutRequest& request);
std::expected<LayoutRequest, std::string>
decode_layout_request(std::span<const std::byte> payload);

std::vector<std::byte> encode_subgraph_request(const SubgraphRequest& request);
std::expected<SubgraphRequest, std::string>
decode_subgraph_request(std::span<const std::byte> payload);

std::vector<std::byte> encode_heartbeat(const Heartbeat& beat);
std::expected<Heartbeat, std::string>
decode_heartbeat(std::span<const std::byte> payload);

// ---- Wire framing (§6.2) ----------------------------------------------------

/// Appends one complete frame (u32 LE length prefix + payload) to out.
/// Throws std::runtime_error for payloads that cannot be framed (the
/// length prefix is 32-bit).
void append_frame(std::vector<std::byte>& out,
                 std::span<const std::byte> payload);

enum class FrameStatus {
    Incomplete,  ///< buffer holds no full frame yet (header or body short)
    Ok,          ///< a frame was extracted and its bytes consumed
    Oversized,   ///< declared length exceeds the caller's limit (protocol
                 ///< violation — the buffer is left untouched so the
                 ///< caller can drop the connection deliberately)
};

/// Tries to pop the first complete frame from buffered, erasing its bytes
/// on success and moving the payload into out_payload.
FrameStatus extract_frame(std::vector<std::byte>& buffered,
                         std::vector<std::byte>& out_payload,
                         std::size_t max_payload_bytes);

/// Parses the leading "type" key of a MessagePack payload; nullopt when
/// the payload is not a map, is empty, or does not start with a valid
/// type value.
std::optional<MessageType>
peek_message_type(std::span<const std::byte> payload);

/// One received message: its type and the full payload (type key included)
/// — the payload is handed to the matching decode_* helper.
struct IncomingFrame {
    MessageType type = MessageType::Heartbeat;
    std::vector<std::byte> payload;
};

/// Frames the payload and writes it in one go.
bool send_frame(Connection& connection, std::span<const std::byte> payload);

/// Pumps the connection (bounded by timeout_ms overall polling), buffering
/// partial reads until one whole frame is available, then peeks its type
/// into out. Returns false on timeout (partials stay buffered for the next
/// call), when the peer disconnected (the buffer is then discarded), or
/// when the frame/payload is malformed or oversized — the caller drops
/// the connection on those. A timeout of 0 is a pure non-blocking probe:
/// one receive attempt is still made, so a frame that already arrived
/// is drained rather than left to starve.
bool receive_frame(Connection& connection, std::vector<std::byte>& buffered,
                  uint32_t timeout_ms, IncomingFrame& out,
                  std::size_t max_payload_bytes);

} // namespace apeiron::ipc
