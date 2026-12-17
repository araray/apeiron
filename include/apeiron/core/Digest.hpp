// include/apeiron/core/Digest.hpp
// ============================================================================
// Apeiron — SHA-256 and framed identity digests (spec v1.1 ID-01)
// ============================================================================
//
// Sha256 is a FIPS 180-4 implementation without dependencies. On x86-64
// CPUs with the SHA extensions (SHA-NI) the block function uses them,
// chosen once at run time; elsewhere a portable block function runs. Both
// give the same digest. The projection sidecar (ProjectionCache.hpp)
// hashes whole arena files, where the extensions matter.
//
// ID-01 framing: an identity hashes a domain tag such as "aprn/passage/1"
// followed by each ordered field. Each field is a one-byte kind, then for
// bytes an unsigned 64-bit little-endian length and the bytes:
//
//   0x00 missing      (the field does not apply)
//   0x01 bytes        u64le length, bytes (an empty string is length 0)
//   0x02 null         (the field applies and has no value)
//
// so missing, empty and null never collide, and no field boundary can be
// moved without changing the digest. Integers are framed as 8-byte
// little-endian byte strings (FramedDigest::u64).
// ============================================================================

#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <string_view>

namespace apeiron::core {

/// Incremental SHA-256.
class Sha256 {
public:
    using Digest = std::array<uint8_t, 32>;

    Sha256() noexcept { reset(); }

    void reset() noexcept;
    void update(std::span<const std::byte> data) noexcept;
    void update(std::string_view data) noexcept {
        update(std::as_bytes(std::span(data.data(), data.size())));
    }
    /// Finish and return the digest; the object must be reset() before reuse.
    [[nodiscard]] Digest finish() noexcept;

    /// One-shot digest of a byte string.
    [[nodiscard]] static Digest of(std::string_view data) noexcept {
        Sha256 h;
        h.update(data);
        return h.finish();
    }

    /// True when the block function uses the CPU's SHA extensions.
    [[nodiscard]] static bool hardware_accelerated() noexcept;
    /// Test hook: force the portable block function (true) or restore the
    /// run-time choice (false). Not for concurrent use with hashing.
    static void force_portable(bool portable) noexcept;

private:
    void blocks(const uint8_t* p, std::size_t count) noexcept;

    std::array<uint32_t, 8> state_{};
    std::array<uint8_t, 64> buffer_{};
    std::size_t buffered_ = 0;
    uint64_t total_bytes_ = 0;
};

/// Lowercase hex of a digest.
[[nodiscard]] std::string to_hex(const Sha256::Digest& d);

/// ID-01 framed identity digest (see the banner).
class FramedDigest {
public:
    explicit FramedDigest(std::string_view domain_tag) noexcept;

    FramedDigest& bytes(std::string_view value) noexcept;
    FramedDigest& digest(const Sha256::Digest& value) noexcept {
        return bytes(std::string_view(reinterpret_cast<const char*>(value.data()), value.size()));
    }
    FramedDigest& u64(uint64_t value) noexcept;
    FramedDigest& missing() noexcept;
    FramedDigest& null() noexcept;

    [[nodiscard]] Sha256::Digest finish() noexcept { return hash_.finish(); }

private:
    void length_prefixed(std::string_view value) noexcept;
    Sha256 hash_;
};

} // namespace apeiron::core
