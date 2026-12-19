#pragma once

#include <cstddef>

// Same suppression as the .cpp files that include msgpack: its byte-swap
// macros trip -Wsign-conversion while the header is parsed.
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wsign-conversion"
#include <msgpack.hpp>
#pragma GCC diagnostic pop

namespace apeiron::core {

/// Deepest MessagePack nesting any Apeiron payload uses, with room to spare.
inline constexpr std::size_t kMsgpackMaxDepth = 64;

/// Size limits for unpacking `payload_bytes` bytes of MessagePack.
///
/// msgpack reserves an array's or a map's elements from the count its
/// header declares, before it checks that the payload holds them, so five
/// bytes declaring 2^32 - 1 map entries asked for 128 GiB. Every element,
/// key, value and string or binary byte takes at least one byte of payload,
/// so no honest count exceeds the payload's length: anything larger is
/// refused (msgpack::size_overflow) before anything is allocated.
[[nodiscard]] inline msgpack::unpack_limit
msgpack_limit_for(std::size_t payload_bytes) noexcept {
    return msgpack::unpack_limit(payload_bytes, payload_bytes, payload_bytes,
                                 payload_bytes, payload_bytes, kMsgpackMaxDepth);
}

} // namespace apeiron::core
