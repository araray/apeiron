// src/core/Digest.cpp
// ============================================================================
// Apeiron — SHA-256 (FIPS 180-4) and ID-01 framed digests. See Digest.hpp.
// ============================================================================

#include "apeiron/core/Digest.hpp"

#include <bit>
#include <cstring>

#if (defined(__x86_64__) || defined(__i386__)) && (defined(__GNUC__) || defined(__clang__))
#define APEIRON_SHA_NI 1
#include <cpuid.h>
#include <immintrin.h>
#endif

namespace apeiron::core {

namespace {

constexpr std::array<uint32_t, 64> kRound = {
    0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u,
    0xab1c5ed5u, 0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu,
    0x9bdc06a7u, 0xc19bf174u, 0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu,
    0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau, 0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u,
    0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u, 0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu,
    0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u, 0xa2bfe8a1u, 0xa81a664bu,
    0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u, 0x19a4c116u,
    0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
    0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u,
    0xc67178f2u,
};

uint32_t load_be32(const uint8_t* p) noexcept
{
    return (uint32_t{p[0]} << 24) | (uint32_t{p[1]} << 16) | (uint32_t{p[2]} << 8) | uint32_t{p[3]};
}

void blocks_portable(std::array<uint32_t, 8>& state, const uint8_t* p, std::size_t count) noexcept
{
    for (; count > 0; --count, p += 64) {
        std::array<uint32_t, 64> w{};
        for (std::size_t i = 0; i < 16; ++i) w[i] = load_be32(p + 4 * i);
        for (std::size_t i = 16; i < 64; ++i) {
            const uint32_t s0 = std::rotr(w[i - 15], 7) ^ std::rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
            const uint32_t s1 = std::rotr(w[i - 2], 17) ^ std::rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint32_t a = state[0], b = state[1], c = state[2], d = state[3];
        uint32_t e = state[4], f = state[5], g = state[6], h = state[7];
        for (std::size_t i = 0; i < 64; ++i) {
            const uint32_t s1 = std::rotr(e, 6) ^ std::rotr(e, 11) ^ std::rotr(e, 25);
            const uint32_t ch = (e & f) ^ (~e & g);
            const uint32_t t1 = h + s1 + ch + kRound[i] + w[i];
            const uint32_t s0 = std::rotr(a, 2) ^ std::rotr(a, 13) ^ std::rotr(a, 22);
            const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            const uint32_t t2 = s0 + maj;
            h = g;
            g = f;
            f = e;
            e = d + t1;
            d = c;
            c = b;
            b = a;
            a = t1 + t2;
        }
        state[0] += a; state[1] += b; state[2] += c; state[3] += d;
        state[4] += e; state[5] += f; state[6] += g; state[7] += h;
    }
}

#ifdef APEIRON_SHA_NI
// The SHA extensions: each _mm_sha256rnds2_epu32 runs two rounds on the
// state held as ABEF / CDGH; sha256msg1/msg2 extend the message schedule
// four words at a time. Round group i (rounds 4i..4i+3) uses W[i % 4].
__attribute__((target("sha,sse4.1,ssse3")))
void blocks_sha_ni(std::array<uint32_t, 8>& state, const uint8_t* p, std::size_t count) noexcept
{
    const __m128i byte_swap = _mm_set_epi64x(0x0c0d0e0f08090a0bLL, 0x0405060700010203LL);
    __m128i tmp = _mm_loadu_si128(reinterpret_cast<const __m128i*>(&state[0]));
    __m128i state1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(&state[4]));
    tmp = _mm_shuffle_epi32(tmp, 0xB1);             // CDAB
    state1 = _mm_shuffle_epi32(state1, 0x1B);       // EFGH
    __m128i state0 = _mm_alignr_epi8(tmp, state1, 8);  // ABEF
    state1 = _mm_blend_epi16(state1, tmp, 0xF0);    // CDGH

    for (; count > 0; --count, p += 64) {
        const __m128i abef = state0;
        const __m128i cdgh = state1;
        __m128i w[4];
        for (int i = 0; i < 16; ++i) {
            __m128i& cur = w[i % 4];
            if (i < 4) {
                cur = _mm_shuffle_epi8(
                    _mm_loadu_si128(reinterpret_cast<const __m128i*>(p + 16 * i)), byte_swap);
            }
            __m128i msg = _mm_add_epi32(
                cur, _mm_loadu_si128(reinterpret_cast<const __m128i*>(&kRound[4 * static_cast<std::size_t>(i)])));
            state1 = _mm_sha256rnds2_epu32(state1, state0, msg);
            if (i >= 3 && i <= 14) {
                __m128i& next = w[(i + 1) % 4];
                const __m128i t = _mm_alignr_epi8(cur, w[(i + 3) % 4], 4);
                next = _mm_add_epi32(next, t);
                next = _mm_sha256msg2_epu32(next, cur);
            }
            msg = _mm_shuffle_epi32(msg, 0x0E);
            state0 = _mm_sha256rnds2_epu32(state0, state1, msg);
            if (i >= 1 && i <= 12) {
                __m128i& prev = w[(i + 3) % 4];
                prev = _mm_sha256msg1_epu32(prev, cur);
            }
        }
        state0 = _mm_add_epi32(state0, abef);
        state1 = _mm_add_epi32(state1, cdgh);
    }

    tmp = _mm_shuffle_epi32(state0, 0x1B);          // FEBA
    state1 = _mm_shuffle_epi32(state1, 0xB1);       // DCHG
    state0 = _mm_blend_epi16(tmp, state1, 0xF0);    // DCBA
    state1 = _mm_alignr_epi8(state1, tmp, 8);       // HGFE
    _mm_storeu_si128(reinterpret_cast<__m128i*>(&state[0]), state0);
    _mm_storeu_si128(reinterpret_cast<__m128i*>(&state[4]), state1);
}

bool cpu_has_sha_ni() noexcept
{
    unsigned a = 0, b = 0, c = 0, d = 0;
    if (!__get_cpuid(1, &a, &b, &c, &d)) return false;
    const bool ssse3 = (c >> 9) & 1u;
    const bool sse41 = (c >> 19) & 1u;
    if (!__get_cpuid_count(7, 0, &a, &b, &c, &d)) return false;
    const bool sha = (b >> 29) & 1u;
    return ssse3 && sse41 && sha;
}
#endif

using BlockFn = void (*)(std::array<uint32_t, 8>&, const uint8_t*, std::size_t) noexcept;

BlockFn chosen_blocks() noexcept
{
#ifdef APEIRON_SHA_NI
    static const BlockFn fn = cpu_has_sha_ni() ? &blocks_sha_ni : &blocks_portable;
    return fn;
#else
    return &blocks_portable;
#endif
}

bool g_force_portable = false;

} // namespace

bool Sha256::hardware_accelerated() noexcept
{
    return !g_force_portable && chosen_blocks() != &blocks_portable;
}

void Sha256::force_portable(bool portable) noexcept { g_force_portable = portable; }

void Sha256::blocks(const uint8_t* p, std::size_t count) noexcept
{
    (g_force_portable ? &blocks_portable : chosen_blocks())(state_, p, count);
}

void Sha256::reset() noexcept
{
    state_ = {0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
              0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u};
    buffered_ = 0;
    total_bytes_ = 0;
}

void Sha256::update(std::span<const std::byte> data) noexcept
{
    if (data.empty()) return;  // an empty span may carry a null pointer
    const auto* p = reinterpret_cast<const uint8_t*>(data.data());
    std::size_t n = data.size();
    total_bytes_ += n;
    if (buffered_ > 0) {
        const std::size_t take = std::min(n, buffer_.size() - buffered_);
        std::memcpy(buffer_.data() + buffered_, p, take);
        buffered_ += take;
        p += take;
        n -= take;
        if (buffered_ < buffer_.size()) return;
        blocks(buffer_.data(), 1);
        buffered_ = 0;
    }
    if (n >= 64) {
        blocks(p, n / 64);
        p += (n / 64) * 64;
        n %= 64;
    }
    if (n > 0) {
        std::memcpy(buffer_.data(), p, n);
        buffered_ = n;
    }
}

Sha256::Digest Sha256::finish() noexcept
{
    const uint64_t bits = total_bytes_ * 8;
    const uint8_t pad = 0x80;
    update(std::as_bytes(std::span(&pad, 1)));
    const uint8_t zero = 0;
    while (buffered_ != 56) update(std::as_bytes(std::span(&zero, 1)));
    std::array<uint8_t, 8> len{};
    for (std::size_t i = 0; i < 8; ++i) len[i] = static_cast<uint8_t>(bits >> (56 - 8 * i));
    update(std::as_bytes(std::span(len)));
    Digest out{};
    for (std::size_t i = 0; i < 8; ++i) {
        out[4 * i] = static_cast<uint8_t>(state_[i] >> 24);
        out[4 * i + 1] = static_cast<uint8_t>(state_[i] >> 16);
        out[4 * i + 2] = static_cast<uint8_t>(state_[i] >> 8);
        out[4 * i + 3] = static_cast<uint8_t>(state_[i]);
    }
    return out;
}

std::string to_hex(const Sha256::Digest& d)
{
    static constexpr char kHex[] = "0123456789abcdef";
    std::string out;
    out.reserve(64);
    for (uint8_t b : d) {
        out.push_back(kHex[b >> 4]);
        out.push_back(kHex[b & 0x0F]);
    }
    return out;
}

FramedDigest::FramedDigest(std::string_view domain_tag) noexcept
{
    length_prefixed(domain_tag);
}

void FramedDigest::length_prefixed(std::string_view value) noexcept
{
    std::array<uint8_t, 8> len{};
    const uint64_t n = value.size();
    for (std::size_t i = 0; i < 8; ++i) len[i] = static_cast<uint8_t>(n >> (8 * i));
    hash_.update(std::as_bytes(std::span(len)));
    hash_.update(value);
}

FramedDigest& FramedDigest::bytes(std::string_view value) noexcept
{
    const char kind = 0x01;
    hash_.update(std::string_view(&kind, 1));
    length_prefixed(value);
    return *this;
}

FramedDigest& FramedDigest::u64(uint64_t value) noexcept
{
    std::array<char, 8> le{};
    for (std::size_t i = 0; i < 8; ++i) le[i] = static_cast<char>(value >> (8 * i));
    return bytes(std::string_view(le.data(), le.size()));
}

FramedDigest& FramedDigest::missing() noexcept
{
    const char kind = 0x00;
    hash_.update(std::string_view(&kind, 1));
    return *this;
}

FramedDigest& FramedDigest::null() noexcept
{
    const char kind = 0x02;
    hash_.update(std::string_view(&kind, 1));
    return *this;
}

} // namespace apeiron::core
