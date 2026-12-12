// tests/test_ipc_transport.cpp
// ============================================================================
// Apeiron — IPC transport hardening tests (Tier-3, viz spec §6.2/§6.4/§6.5)
// ============================================================================
//
// Coverage required by the viz plan (phase 9c deliverable 1):
//   - Partial frames across receive boundaries, including a split INSIDE
//     the 4-byte length prefix; frames queued behind a partial head
//     come out in order once the head completes.
//   - Timeout semantics: a silent-but-open connection fails a receive
//     after ~the requested budget, and stitched partials survive the
//     timeout for the next call.
//   - The timeout bounds the WHOLE call: a peer trickling one byte per
//     interval cannot stretch one request into an unbounded wait.
//   - A zero budget is a pure non-blocking probe: a frame that already
//     arrived is still drained (the render loop's idle-peer pacing
//     issues one such probe every frame), silence returns promptly, and
//     split frames keep their partials.
//   - Oversized declarations are refused while the connection stays
//     sane for good frames afterwards.
//   - Three concurrent clients on one listener, frames routed to the
//     right wrapper in both directions.
//   - A disconnect mid-frame is visible (false + !is_connected) and
//     the listener still accepts a reconnect (§6.4 step 4).
//   - Throughput budget (§6.5): 10,000 EdgeDelta frames client->server
//     in under one second, measured and printed for the wave report.
//   - NamedPipe classes exist only under _WIN32 (compile-level check).
//
// ============================================================================

#include "apeiron/ipc/Connection.hpp"
#include "apeiron/ipc/Protocol.hpp"

#include <gtest/gtest.h>

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <memory>
#include <string>
#include <thread>
#include <type_traits>
#include <unistd.h>
#include <vector>

namespace {

using apeiron::ipc::CommandRequest;
using apeiron::ipc::CommandResult;
using apeiron::ipc::EdgeDelta;
using apeiron::ipc::EdgeDeltaKind;
using apeiron::ipc::FrameStatus;
using apeiron::ipc::Heartbeat;
using apeiron::ipc::IncomingFrame;
using apeiron::ipc::MessageType;
using apeiron::ipc::UnixSocketClient;
using apeiron::ipc::UnixSocketServer;

constexpr std::size_t kMaxPayload = 1024 * 1024;

/// A unique, collision-free socket path per test process/run.
[[nodiscard]] std::string unique_socket_path()
{
    static std::atomic<int> counter{0};
    const int n = counter.fetch_add(1);
    return "/tmp/aprn-ipc-transport-" + std::to_string(::getpid()) + "-" +
           std::to_string(n) + ".sock";
}

[[nodiscard]] bool same_bytes(std::span<const std::byte> a,
                            std::span<const std::byte> b)
{
    if (a.size() != b.size()) return false;
    return std::memcmp(a.data(), b.data(), a.size()) == 0;
}

/// One framed EdgeDelta whose source field identifies it (the queued-frame
/// and stress tests check ordering/content through that field).
[[nodiscard]] std::vector<std::byte> framed_edge_delta(uint32_t source)
{
    std::vector<std::byte> wire;
    apeiron::ipc::append_frame(
        wire, apeiron::ipc::encode_edge_delta(
                  EdgeDelta{EdgeDeltaKind::Add, source, source + 1, 0.5f,
                            1.0f, 0.25f, 2}));
    return wire;
}

[[nodiscard]] double elapsed_ms(std::chrono::steady_clock::time_point start)
{
    return std::chrono::duration<double, std::milli>(
               std::chrono::steady_clock::now() - start)
        .count();
}

} // namespace

// ---- Partial frames across receive boundaries ----------------------------------

TEST(IpcTransport, ExtractStaysIncompleteThroughSplitLengthPrefix)
{
    // A real EdgeDelta head: the queued frames behind it are decoded
    // through their source field once the head completes.
    const std::vector<std::byte> payload = apeiron::ipc::encode_edge_delta(
        EdgeDelta{EdgeDeltaKind::Add, 1, 2, 0.5f, 1.0f, 0.25f, 2});
    std::vector<std::byte> wire;
    apeiron::ipc::append_frame(wire, payload);
    ASSERT_GT(wire.size(), 8u);

    // Five feeds: 1 + 1 + 2 bytes cut the 4-byte prefix mid-way, then the
    // body in two pieces. Every intermediate cut must report Incomplete
    // and produce nothing. The last delivery completes the head AND
    // queues two whole frames behind it — all three must then come out
    // in send order (the queued pair is only reachable once the head is
    // whole; while it is short, extract cannot see past it).
    std::vector<std::byte> buffer;
    std::vector<std::byte> out;
    const std::size_t half_body = 4 + payload.size() / 2;
    std::size_t fed = 0;
    for (const std::size_t upto :
         {std::size_t{1}, std::size_t{2}, std::size_t{4}, half_body}) {
        buffer.insert(buffer.end(),
                     wire.begin() + static_cast<std::ptrdiff_t>(fed),
                     wire.begin() + static_cast<std::ptrdiff_t>(upto));
        EXPECT_EQ(apeiron::ipc::extract_frame(buffer, out, kMaxPayload),
                  FrameStatus::Incomplete);
        EXPECT_TRUE(out.empty());
        fed = upto;
    }

    const std::vector<std::byte> wire_b = framed_edge_delta(2);
    const std::vector<std::byte> wire_c = framed_edge_delta(3);
    buffer.insert(buffer.end(),
                 wire.begin() + static_cast<std::ptrdiff_t>(fed),
                 wire.end());
    buffer.insert(buffer.end(), wire_b.begin(), wire_b.end());
    buffer.insert(buffer.end(), wire_c.begin(), wire_c.end());

    // The head's own payload comes out byte-identical...
    ASSERT_EQ(apeiron::ipc::extract_frame(buffer, out, kMaxPayload),
              FrameStatus::Ok);
    EXPECT_TRUE(same_bytes(out, payload));
    // ...then the queued pair, in send order, with no further feeds.
    for (const uint32_t expected_source : {2u, 3u}) {
        ASSERT_EQ(apeiron::ipc::extract_frame(buffer, out, kMaxPayload),
                  FrameStatus::Ok);
        const auto delta = apeiron::ipc::decode_edge_delta(out);
        ASSERT_TRUE(delta.has_value());
        EXPECT_EQ(delta->source, expected_source);
    }
    EXPECT_TRUE(buffer.empty());
}

TEST(IpcTransport, QueuedFramesEmergeInOrderBehindPartial)
{
    const std::string path = unique_socket_path();
    UnixSocketServer server(path);
    UnixSocketClient client(path);
    auto server_side = server.accept_connection(2000);
    ASSERT_TRUE(server_side != nullptr);

    const std::vector<std::byte> wire_a = framed_edge_delta(1);
    const std::vector<std::byte> wire_b = framed_edge_delta(2);
    const std::vector<std::byte> wire_c = framed_edge_delta(3);
    const std::size_t partial_a = wire_a.size() / 2;

    // First arrival: only the head's first half (prefix + part of the
    // body). Nothing else was sent, so the bounded wait fails and the
    // stitched partial is exactly what stays buffered. On a byte
    // stream the head can only be partial while nothing behind it has
    // been written yet — queued bytes would otherwise complete it.
    ASSERT_TRUE(server_side->send(
        std::span<const std::byte>(wire_a.data(), partial_a)));
    std::vector<std::byte> buffer;
    IncomingFrame frame{};
    EXPECT_FALSE(apeiron::ipc::receive_frame(client, buffer, 100, frame,
                                            kMaxPayload));
    EXPECT_EQ(buffer.size(), partial_a);

    // Second arrival: the completing tail with two whole frames queued
    // behind it in one burst. The head completes first, then B and C
    // surface from the buffer alone, in send order, with no further
    // arrivals.
    std::vector<std::byte> rest(wire_a.data() + partial_a,
                               wire_a.data() + wire_a.size());
    rest.insert(rest.end(), wire_b.begin(), wire_b.end());
    rest.insert(rest.end(), wire_c.begin(), wire_c.end());
    ASSERT_TRUE(server_side->send(rest));
    for (const uint32_t expected_source : {1u, 2u, 3u}) {
        ASSERT_TRUE(apeiron::ipc::receive_frame(client, buffer, 2000, frame,
                                              kMaxPayload));
        ASSERT_EQ(frame.type, MessageType::EdgeDelta);
        const auto delta = apeiron::ipc::decode_edge_delta(frame.payload);
        ASSERT_TRUE(delta.has_value());
        EXPECT_EQ(delta->source, expected_source);
    }
    EXPECT_TRUE(buffer.empty());
}

// ---- Timeout semantics --------------------------------------------------------

TEST(IpcTransport, ReceiveFrameTimesOutOnSilentOpenConnection)
{
    const std::string path = unique_socket_path();
    UnixSocketServer server(path);
    UnixSocketClient client(path);
    auto server_side = server.accept_connection(2000);
    ASSERT_TRUE(server_side != nullptr);

    std::vector<std::byte> buffer;
    IncomingFrame frame{};

    // Silent but open peer: the request fails after ~its budget. Coarse
    // band only — the phase-9c guidance forbids exact-clock asserts.
    const auto start = std::chrono::steady_clock::now();
    EXPECT_FALSE(apeiron::ipc::receive_frame(*server_side, buffer, 100, frame,
                                             kMaxPayload));
    const double quiet_ms = elapsed_ms(start);
    EXPECT_GE(quiet_ms, 50.0);
    EXPECT_LE(quiet_ms, 400.0);
    EXPECT_TRUE(server_side->is_connected());  // quiet, not closed
    EXPECT_TRUE(client.is_connected());
    EXPECT_TRUE(buffer.empty());

    // A partial arrival, then silence: the timeout fires again, and the
    // stitched bytes stay buffered for the next call.
    const std::vector<std::byte> wire = framed_edge_delta(7);
    const std::size_t half = wire.size() / 2;
    ASSERT_TRUE(client.send(
        std::span<const std::byte>(wire.data(), half)));
    const auto start_partial = std::chrono::steady_clock::now();
    EXPECT_FALSE(apeiron::ipc::receive_frame(*server_side, buffer, 100, frame,
                                             kMaxPayload));
    const double partial_ms = elapsed_ms(start_partial);
    EXPECT_GE(partial_ms, 50.0);
    EXPECT_LE(partial_ms, 400.0);
    EXPECT_EQ(buffer.size(), half);

    // The tail completes the frame on a later call.
    ASSERT_TRUE(client.send(std::span<const std::byte>(
        wire.data() + half, wire.size() - half)));
    ASSERT_TRUE(apeiron::ipc::receive_frame(*server_side, buffer, 2000, frame,
                                            kMaxPayload));
    EXPECT_EQ(frame.type, MessageType::EdgeDelta);
    const auto delta = apeiron::ipc::decode_edge_delta(frame.payload);
    ASSERT_TRUE(delta.has_value());
    EXPECT_EQ(delta->source, 7u);
    EXPECT_TRUE(buffer.empty());
}

TEST(IpcTransport, ZeroBudgetProbeDrainsArrivedFrame)
{
    const std::string path = unique_socket_path();
    UnixSocketServer server(path);
    UnixSocketClient client(path);
    auto server_side = server.accept_connection(2000);
    ASSERT_TRUE(server_side != nullptr);

    // A frame already delivered, then a 0 ms receive — the pure probe
    // the render loop's idle-peer pacing issues every frame. It must
    // drain what arrived instead of skipping the socket entirely.
    ASSERT_TRUE(client.send(framed_edge_delta(11)));
    std::vector<std::byte> buffer;
    IncomingFrame frame{};
    ASSERT_TRUE(apeiron::ipc::receive_frame(*server_side, buffer, 0, frame,
                                             kMaxPayload));
    EXPECT_EQ(frame.type, MessageType::EdgeDelta);
    const auto delta = apeiron::ipc::decode_edge_delta(frame.payload);
    ASSERT_TRUE(delta.has_value());
    EXPECT_EQ(delta->source, 11u);
    EXPECT_TRUE(buffer.empty());

    // Nothing pending now: the same probe returns false promptly and
    // keeps the connection live.
    const auto start = std::chrono::steady_clock::now();
    EXPECT_FALSE(apeiron::ipc::receive_frame(*server_side, buffer, 0, frame,
                                             kMaxPayload));
    EXPECT_LE(elapsed_ms(start), 100.0);
    EXPECT_TRUE(server_side->is_connected());
    EXPECT_TRUE(buffer.empty());

    // A split frame: the probe stitches the head half, returns false
    // with the partials kept, and the tail completes on the next probe.
    const std::vector<std::byte> wire = framed_edge_delta(12);
    const std::size_t half = wire.size() / 2;
    ASSERT_TRUE(client.send(
        std::span<const std::byte>(wire.data(), half)));
    EXPECT_FALSE(apeiron::ipc::receive_frame(*server_side, buffer, 0, frame,
                                             kMaxPayload));
    EXPECT_EQ(buffer.size(), half);
    ASSERT_TRUE(client.send(std::span<const std::byte>(
        wire.data() + half, wire.size() - half)));
    ASSERT_TRUE(apeiron::ipc::receive_frame(*server_side, buffer, 0, frame,
                                             kMaxPayload));
    EXPECT_EQ(frame.type, MessageType::EdgeDelta);
    const auto tail = apeiron::ipc::decode_edge_delta(frame.payload);
    ASSERT_TRUE(tail.has_value());
    EXPECT_EQ(tail->source, 12u);
    EXPECT_TRUE(buffer.empty());
}

TEST(IpcTransport, ReceiveFrameDeadlineBoundedAgainstByteTrickle)
{
    const std::string path = unique_socket_path();
    UnixSocketServer server(path);
    UnixSocketClient client(path);
    auto server_side = server.accept_connection(2000);
    ASSERT_TRUE(server_side != nullptr);

    const std::vector<std::byte> wire = framed_edge_delta(9);
    ASSERT_GE(wire.size(), 10u);

    // The peer feeds one byte every 30 ms — always inside a 100 ms window,
    // yet never enough to finish the frame within the budget. A per-
    // arrival window reset would keep the wait alive until the whole
    // trickle landed; the overall deadline must cut the wait short
    // instead. Eight trickled bytes span 210 ms, comfortably past the
    // 100 ms budget, without dragging the test out for the full frame.
    const std::size_t trickled = wire.size() < 8 ? wire.size() : 8;
    std::thread trickle([&wire, &client, trickled] {
        for (std::size_t i = 0; i < trickled; ++i) {
            if (!client.send(
                    std::span<const std::byte>(wire.data() + i, 1))) {
                break;
            }
            if (i + 1 < trickled) {
                std::this_thread::sleep_for(std::chrono::milliseconds(30));
            }
        }
    });

    std::vector<std::byte> buffer;
    IncomingFrame frame{};
    const auto start = std::chrono::steady_clock::now();
    EXPECT_FALSE(apeiron::ipc::receive_frame(*server_side, buffer, 100, frame,
                                             kMaxPayload));
    const double wait_ms = elapsed_ms(start);
    EXPECT_GE(wait_ms, 50.0);
    EXPECT_LE(wait_ms, 400.0);
    EXPECT_LT(buffer.size(), wire.size());  // frame not whole yet
    EXPECT_GE(buffer.size(), 2u);  // the first trickles did land

    trickle.join();
    // The rest of the frame follows in one piece; one more call stitches.
    ASSERT_TRUE(client.send(std::span<const std::byte>(
        wire.data() + trickled, wire.size() - trickled)));
    ASSERT_TRUE(apeiron::ipc::receive_frame(*server_side, buffer, 2000, frame,
                                            kMaxPayload));
    EXPECT_EQ(frame.type, MessageType::EdgeDelta);
    const auto delta = apeiron::ipc::decode_edge_delta(frame.payload);
    ASSERT_TRUE(delta.has_value());
    EXPECT_EQ(delta->source, 9u);
    EXPECT_TRUE(buffer.empty());
}

// ---- Oversized guard ----------------------------------------------------------

TEST(IpcTransport, OversizedDeclarationRefusedConnectionStaysSane)
{
    // Buffer-level guard: 1000 declared against a 64-byte ceiling. The
    // buffer is left untouched for the caller's deliberate drop.
    std::vector<std::byte> poison;
    const uint32_t declared = 1000;
    for (int shift = 0; shift < 32; shift += 8) {
        poison.push_back(
            static_cast<std::byte>((declared >> shift) & 0xFFu));
    }
    std::vector<std::byte> buffer = poison;
    std::vector<std::byte> out;
    ASSERT_EQ(apeiron::ipc::extract_frame(buffer, out, 64),
              FrameStatus::Oversized);
    EXPECT_TRUE(out.empty());
    EXPECT_EQ(buffer.size(), 4u);  // untouched

    // Socket-level guard: the refusal is a protocol violation, not a
    // disconnect — both ends stay connected, and the same connection
    // keeps serving good frames once the caller drops the poison buffer
    // (the recovery the FrameStatus::Oversized contract documents).
    const std::string path = unique_socket_path();
    UnixSocketServer server(path);
    UnixSocketClient client(path);
    auto server_side = server.accept_connection(2000);
    ASSERT_TRUE(server_side != nullptr);

    buffer.clear();  // fresh stitch state: the poison travels the wire now
    IncomingFrame frame{};
    ASSERT_TRUE(client.send(poison));
    EXPECT_FALSE(apeiron::ipc::receive_frame(*server_side, buffer, 2000,
                                             frame, 64));
    EXPECT_TRUE(server_side->is_connected());
    EXPECT_TRUE(client.is_connected());
    EXPECT_EQ(buffer.size(), 4u);  // untouched, per the contract

    buffer.clear();
    ASSERT_TRUE(apeiron::ipc::send_frame(
        client, apeiron::ipc::encode_heartbeat(Heartbeat{})));
    ASSERT_TRUE(apeiron::ipc::receive_frame(*server_side, buffer, 2000,
                                            frame, 64));
    EXPECT_EQ(frame.type, MessageType::Heartbeat);
}

// ---- Multiple clients ---------------------------------------------------------

TEST(IpcTransport, ServerRoutesFramesToThreeConcurrentClients)
{
    const std::string path = unique_socket_path();
    UnixSocketServer server(path);
    ASSERT_TRUE(server.is_listening());

    // Connect+accept one at a time so wrapper i is client i (backlog
    // hands pending connections over in connect order).
    std::vector<std::unique_ptr<UnixSocketClient>> clients;
    std::vector<std::unique_ptr<UnixSocketClient>> wrappers;
    for (int i = 0; i < 3; ++i) {
        clients.push_back(std::make_unique<UnixSocketClient>(path));
        wrappers.push_back(server.accept_connection(2000));
        ASSERT_TRUE(wrappers.back() != nullptr) << "client " << i;
    }
    // Later accepts must not disturb the older wrappers.
    EXPECT_TRUE(wrappers[0]->is_connected());
    EXPECT_TRUE(wrappers[1]->is_connected());

    std::vector<std::byte> buffer;
    IncomingFrame frame{};
    for (uint32_t i = 0; i < 3; ++i) {
        ASSERT_TRUE(apeiron::ipc::send_frame(
            *clients[i],
            apeiron::ipc::encode_command_request(
                CommandRequest{100 + i, "PING"})));
    }
    for (uint32_t i = 0; i < 3; ++i) {
        ASSERT_TRUE(apeiron::ipc::receive_frame(*wrappers[i], buffer, 2000,
                                              frame, kMaxPayload));
        ASSERT_EQ(frame.type, MessageType::CommandRequest);
        const auto request =
            apeiron::ipc::decode_command_request(frame.payload);
        ASSERT_TRUE(request.has_value());
        EXPECT_EQ(request->id, 100 + i);  // routed to the right wrapper
    }

    // Replies return per wrapper as well: three independent sockets.
    for (uint32_t i = 0; i < 3; ++i) {
        ASSERT_TRUE(apeiron::ipc::send_frame(
            *wrappers[i],
            apeiron::ipc::encode_command_result(
                CommandResult{100 + i, true, "ok"})));
    }
    for (uint32_t i = 0; i < 3; ++i) {
        ASSERT_TRUE(apeiron::ipc::receive_frame(*clients[i], buffer, 2000,
                                              frame, kMaxPayload));
        ASSERT_EQ(frame.type, MessageType::CommandResult);
        const auto result =
            apeiron::ipc::decode_command_result(frame.payload);
        ASSERT_TRUE(result.has_value());
        EXPECT_EQ(result->id, 100 + i);
        EXPECT_TRUE(result->ok);
    }
}

// ---- Disconnect mid-frame -----------------------------------------------------

TEST(IpcTransport, DisconnectMidFrameIsDroppedAndListenerReaccepts)
{
    const std::string path = unique_socket_path();
    UnixSocketServer server(path);
    UnixSocketClient client(path);
    auto server_side = server.accept_connection(2000);
    ASSERT_TRUE(server_side != nullptr);

    // Half a frame is in flight when the client vanishes: the pending
    // bytes are delivered first, EOF only on the read after them.
    const std::vector<std::byte> wire = framed_edge_delta(5);
    ASSERT_TRUE(client.send(std::span<const std::byte>(
        wire.data(), wire.size() / 2)));
    client.disconnect();

    std::vector<std::byte> buffer;
    IncomingFrame frame{};
    EXPECT_FALSE(apeiron::ipc::receive_frame(*server_side, buffer, 2000,
                                             frame, kMaxPayload));
    EXPECT_FALSE(server_side->is_connected());
    EXPECT_TRUE(buffer.empty());  // partials are void once the peer is gone

    // §6.4 step 4: the listener outlives any single client.
    UnixSocketClient reconnect(path);
    auto reaccepted = server.accept_connection(2000);
    ASSERT_TRUE(reaccepted != nullptr);
    ASSERT_TRUE(apeiron::ipc::send_frame(
        reconnect, apeiron::ipc::encode_heartbeat(Heartbeat{})));
    ASSERT_TRUE(apeiron::ipc::receive_frame(*reaccepted, buffer, 2000, frame,
                                            kMaxPayload));
    EXPECT_EQ(frame.type, MessageType::Heartbeat);
}

// ---- Throughput budget (§6.5) ------------------------------------------------

TEST(IpcTransport, TenThousandEdgeDeltaFramesInUnderOneSecond)
{
    const std::string path = unique_socket_path();
    UnixSocketServer server(path);
    UnixSocketClient client(path);
    auto server_side = server.accept_connection(2000);
    ASSERT_TRUE(server_side != nullptr);

    // One pre-framed wire image for the whole batch: this measures the
    // transport (§6.5 budget), so re-encoding per message would only
    // add codec and allocator noise to the number under test.
    const std::vector<std::byte> payload = apeiron::ipc::encode_edge_delta(
        EdgeDelta{EdgeDeltaKind::Add, 1, 2, 0.5f, 1.0f, 0.25f, 2});
    std::vector<std::byte> wire;
    apeiron::ipc::append_frame(wire, payload);

    constexpr std::size_t kMessages = 10'000;
    std::vector<std::byte> buffer;  // one stitch buffer for all 10k frames
    IncomingFrame frame{};
    std::size_t received = 0;
    std::size_t well_formed = 0;

    // Client -> server: the spec-pinned direction. The sender thread keeps
    // the socket fed while this thread drains; a rare empty poll just
    // retries on the next call, a lost peer aborts the count.
    const auto start = std::chrono::steady_clock::now();
    std::thread sender([&] {
        for (std::size_t i = 0; i < kMessages; ++i) {
            if (!client.send(wire)) break;
        }
    });
    while (received < kMessages) {
        if (apeiron::ipc::receive_frame(*server_side, buffer, 2000, frame,
                                        kMaxPayload)) {
            ++received;
            if (frame.type == MessageType::EdgeDelta &&
                frame.payload.size() == payload.size()) {
                ++well_formed;
            }
        } else if (!server_side->is_connected()) {
            break;  // counted short by the EXPECT_EQ below
        }
    }
    sender.join();
    const double to_server_ms = elapsed_ms(start);

    EXPECT_EQ(received, kMessages);
    EXPECT_EQ(well_formed, kMessages);
    // The stitched tail must still decode — content, not just shape.
    const auto delta = apeiron::ipc::decode_edge_delta(frame.payload);
    ASSERT_TRUE(delta.has_value());
    EXPECT_EQ(delta->source, 1u);
    EXPECT_EQ(delta->target, 2u);

    std::cout << "[IpcTransport] 10,000 EdgeDelta frames client->server in "
              << to_server_ms << " ms ("
              << static_cast<std::size_t>(kMessages / (to_server_ms / 1000.0))
              << " frames/s)\n";
    // Spec §6.5: the whole batch must clear in under one second.
    ASSERT_LT(to_server_ms, 1000.0);

    // Server -> client: reported for the wave numbers (not spec-pinned;
    // only a generous regression bound guards it).
    received = 0;
    well_formed = 0;
    buffer.clear();
    const auto start_back = std::chrono::steady_clock::now();
    std::thread server_sender([&] {
        for (std::size_t i = 0; i < kMessages; ++i) {
            if (!server_side->send(wire)) break;
        }
    });
    while (received < kMessages) {
        if (apeiron::ipc::receive_frame(client, buffer, 2000, frame,
                                        kMaxPayload)) {
            ++received;
            if (frame.type == MessageType::EdgeDelta &&
                frame.payload.size() == payload.size()) {
                ++well_formed;
            }
        } else if (!client.is_connected()) {
            break;
        }
    }
    server_sender.join();
    const double to_client_ms = elapsed_ms(start_back);

    EXPECT_EQ(received, kMessages);
    EXPECT_EQ(well_formed, kMessages);
    std::cout << "[IpcTransport] 10,000 EdgeDelta frames server->client in "
              << to_client_ms << " ms ("
              << static_cast<std::size_t>(kMessages / (to_client_ms / 1000.0))
              << " frames/s)\n";
    EXPECT_LT(to_client_ms, 2000.0);
}

// ---- Platform surface ---------------------------------------------------------

TEST(IpcTransport, NamedPipeClassesAreWin32Only)
{
#ifdef _WIN32
    // Compile-level proof on Win32: both pipe classes exist and honor the
    // Connection shape (their I/O bodies are the real named-pipe calls
    // in WinConnection.cpp; runtime proof needs actual Windows).
    static_assert(std::is_base_of_v<apeiron::ipc::Connection,
                                  apeiron::ipc::NamedPipeServer>);
    static_assert(std::is_base_of_v<apeiron::ipc::Connection,
                                  apeiron::ipc::NamedPipeClient>);
    SUCCEED();
#else
    // Absence on POSIX is enforced by the preprocessor itself: the pipe
    // classes live behind #ifdef _WIN32 in Connection.hpp, so the names
    // do not exist here and any reference (e.g. a sizeof probe) would
    // fail to compile — misuse can never build. The Win32 static
    // asserts above are compiled out on this platform.
    SUCCEED();
#endif
}
