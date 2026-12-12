// src/ipc/FrameCodec.cpp
// ============================================================================
// Apeiron — IPC frame transport (Tier-3, viz spec §6.2)
// ============================================================================
//
// The wire format is length-prefixed frames:
//
//   [4 bytes: payload length, uint32 LE] [N bytes: payload]
//
// extract_frame is a pure buffer operation (partial frames accumulate,
// oversized declarations are refused), while send_frame/receive_frame
// pump a Connection: receive_frame preserves partial reads across calls
// so a frame split over several packets is stitched transparently, and
// bounds the total wait to the caller's budget so a peer trickling
// bytes just inside every window cannot stall a poll forever.
//
// ============================================================================

#include "apeiron/ipc/Protocol.hpp"

#include <chrono>
#include <stdexcept>

namespace apeiron::ipc {

void append_frame(std::vector<std::byte>& out,
                 std::span<const std::byte> payload)
{
    if (payload.size() > 0xFFFF'FFFFull) {
        throw std::runtime_error(
            "ipc::append_frame: payload exceeds the u32 length prefix");
    }
    const auto length = static_cast<uint32_t>(payload.size());
    out.push_back(static_cast<std::byte>(length & 0xFFu));
    out.push_back(static_cast<std::byte>((length >> 8) & 0xFFu));
    out.push_back(static_cast<std::byte>((length >> 16) & 0xFFu));
    out.push_back(static_cast<std::byte>((length >> 24) & 0xFFu));
    out.insert(out.end(), payload.begin(), payload.end());
}

namespace {

[[nodiscard]] std::optional<uint32_t>
parse_length_prefix(std::span<const std::byte> buffered)
{
    if (buffered.size() < 4) return std::nullopt;
    const auto b0 = static_cast<uint32_t>(buffered[0]);
    const auto b1 = static_cast<uint32_t>(buffered[1]);
    const auto b2 = static_cast<uint32_t>(buffered[2]);
    const auto b3 = static_cast<uint32_t>(buffered[3]);
    return b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
}

} // namespace

FrameStatus extract_frame(std::vector<std::byte>& buffered,
                         std::vector<std::byte>& out_payload,
                         std::size_t max_payload_bytes)
{
    const auto declared = parse_length_prefix(buffered);
    if (!declared) return FrameStatus::Incomplete;
    if (static_cast<std::size_t>(*declared) > max_payload_bytes) {
        return FrameStatus::Oversized;
    }
    const auto total = static_cast<std::ptrdiff_t>(4 + static_cast<std::size_t>(*declared));
    if (buffered.size() < static_cast<std::size_t>(total)) {
        return FrameStatus::Incomplete;
    }

    out_payload.assign(buffered.begin() + 4, buffered.begin() + total);
    buffered.erase(buffered.begin(), buffered.begin() + total);
    return FrameStatus::Ok;
}

bool send_frame(Connection& connection, std::span<const std::byte> payload)
{
    std::vector<std::byte> framed;
    append_frame(framed, payload);
    return connection.send(framed);
}

bool receive_frame(Connection& connection, std::vector<std::byte>& buffered,
                  uint32_t timeout_ms, IncomingFrame& out,
                  std::size_t max_payload_bytes)
{
    // The budget bounds the WHOLE call (Protocol.hpp: "bounded by
    // timeout_ms overall polling"), not each poll: partial arrivals
    // shrink the time still owed instead of restarting the window.
    // One exception: a zero budget still buys ONE non-blocking probe —
    // the render loop's idle-peer pacing (IpcClient::poll) passes 0 to
    // mean "drain what already arrived, never wait", and skipping the
    // socket entirely would starve a fully-arrived frame.
    const auto deadline = std::chrono::steady_clock::now() +
                         std::chrono::milliseconds(timeout_ms);
    bool probed = false;
    for (;;) {
        std::vector<std::byte> payload;
        const FrameStatus status =
            extract_frame(buffered, payload, max_payload_bytes);
        if (status == FrameStatus::Oversized) return false;

        if (status == FrameStatus::Ok) {
            const auto type = peek_message_type(payload);
            if (!type) return false;  // malformed payload: caller drops
            out.type = *type;
            out.payload = std::move(payload);
            return true;
        }

        // Incomplete: pull whatever the peer sent in the meantime,
        // within the time still owed — never past the deadline, and at
        // least once per call even when nothing is owed.
        const auto remaining_ms = std::chrono::duration_cast<
            std::chrono::milliseconds>(deadline -
            std::chrono::steady_clock::now())
            .count();
        if (remaining_ms <= 0 && probed) {
            return false;  // out of budget; partials stay
        }
        const auto wait_ms = static_cast<uint32_t>(
            remaining_ms <= 0
                ? 0u
                : (remaining_ms > 0xFFFF'FFFFLL ? 0xFFFF'FFFFLL
                                                : remaining_ms));
        probed = true;
        std::vector<std::byte> chunk = connection.receive(wait_ms);
        if (chunk.empty()) {
            if (!connection.is_connected()) {
                buffered.clear();  // peer gone: partials are void
            }
            return false;  // timeout keeps partials for the next call
        }
        buffered.insert(buffered.end(), chunk.begin(), chunk.end());
    }
}

} // namespace apeiron::ipc
