// include/apeiron/systems/Packet.hpp
// ============================================================================
// Apeiron — Evidence packets (spec v1.1 Part 18 "Evidence packet", S4,
// T11 "Scoped packets, host bypass, forgotten source and token overrun")
// ============================================================================
//
// A packet is the evidence a host inserts into a model's context for one
// question: passage excerpts with their locators and reasons, chosen under a
// hard token cap. The engine supplies passages, relationships and
// uncertainty; the host owns the model, the tokenizer and the final task.
//
// Selection recipe `aprn.pack/1`, over candidates the caller ranked for the
// question, for each facet and for an optional contrary claim:
//
//   0. A candidate whose text is identical to an earlier candidate's (a
//      known mirror) is left out.
//   1. Support: a greedy cover of the facets. A candidate supports a facet
//      when it ranks within `depth` for it. Repeatedly take the candidate
//      that supports the most uncovered facets and fits (ties: fewer
//      tokens, then higher relevance, then candidate order). A facet no
//      candidate supports is missing (`no_candidate`); one whose supporters
//      no longer fit is missing (`over_budget`).
//   2. Counterevidence: with a contrary claim, the best-ranked candidate for
//      it (within `depth`) that fits is reserved; when none does, the packet
//      says the conflict is unrepresented.
//   3. Context: while anything fits, add the candidate with the highest
//      positive utility per token (ties: candidate order), recomputing
//      utility after each addition:
//        relevance (1/rank, best over the question and the facets)
//        + 0.5 per facet it supports from a family not yet supporting it
//        - 0.5 when its family is already in the packet
//        - the fraction of its source span already in the packet
//        - 0.5 when it is stale.
//      A candidate wholly inside a chosen passage's span adds no text and is
//      left out (`contained`); the facets it ranks for are credited to the
//      passage that contains it.
//   4. The serialized segment is the concatenation of the chosen blocks.
//      Its token count never exceeds the cap: the block counts are summed
//      while choosing, and both tokenizers count a concatenation at most as
//      the sum of its parts.
//
// Tokenizers: `bytes` counts UTF-8 bytes, an upper bound for any byte-level
// tokenizer whose tokens cover at least one byte each; `estimate` counts
// ceil(bytes / 3), conservative for prose under common subword vocabularies
// but not a bound, so the host must recount (`recheck`).
//
// ============================================================================

#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace apeiron::systems {

inline constexpr std::string_view kPacketRecipe = "aprn.pack/1";

enum class PacketTokenizer : uint8_t { Estimate, Bytes };

[[nodiscard]] std::string_view packet_tokenizer_name(PacketTokenizer t) noexcept;
[[nodiscard]] std::string_view packet_tokenizer_id(PacketTokenizer t) noexcept;
/// Tokens of a text under a tokenizer (see the header comment).
[[nodiscard]] uint64_t count_tokens(PacketTokenizer t, std::string_view text) noexcept;

/// The serialized block of one passage: its key, a newline, the excerpt and
/// a blank line. The excerpt is the whole passage: a packet never cuts a
/// quote, so a qualifying exception cannot be compressed out of it.
[[nodiscard]] std::string packet_block(std::string_view key, std::string_view excerpt, bool stale);

struct PacketCandidate {
    std::string key;                    ///< Passage or row key
    uint64_t tokens = 1;                ///< Of its block
    uint32_t question_rank = 0;         ///< 1-based; 0 = not ranked
    std::vector<uint32_t> facet_ranks;  ///< Per facet, 1-based; 0 = not ranked
    uint32_t against_rank = 0;          ///< For the contrary claim
    std::optional<std::string> family;  ///< Provenance root; none = unknown
    std::string text_digest;            ///< Mirrors share it; empty = unknown
    std::string stream;                 ///< Source stream; empty = no span
    uint64_t begin = 0, end = 0;
    bool stale = false;
};

struct PacketRequest {
    std::size_t facets = 1;
    uint32_t depth = 5;
    bool against = false;
    uint64_t evidence = 0;  ///< Token cap of the segment
};

enum class PacketRole : uint8_t { Support, Counter, Context };
[[nodiscard]] std::string_view packet_role_name(PacketRole r) noexcept;

struct PacketPick {
    std::size_t candidate = 0;
    PacketRole role = PacketRole::Context;
    std::vector<uint32_t> facets;  ///< Facets it covers, ascending
    std::vector<std::string> reasons;
};

struct PacketOmission {
    std::size_t candidate = 0;
    std::string reason;  ///< mirror, contained, over_budget, redundant
    std::string detail;
};

struct PacketMissing {
    uint32_t facet = 0;
    std::string reason;  ///< no_candidate, over_budget
};

struct PacketSelection {
    std::vector<PacketPick> picks;  ///< In selection order
    std::vector<PacketOmission> omissions;  ///< In candidate order
    std::vector<PacketMissing> missing;     ///< By facet
    bool counter_represented = false;
    std::string counter_reason;   ///< Why not, when requested and unrepresented
    uint64_t used = 0;            ///< Sum of the picked blocks' tokens
    /// When mandatory evidence (the facet cover and the counterexample) did
    /// not fit: an estimate of the evidence tokens that would hold it.
    std::optional<uint64_t> larger_budget;
};

/// Choose a packet (recipe aprn.pack/1). Candidates are in canonical order:
/// best rank first, then key. The selection is deterministic.
[[nodiscard]] PacketSelection select_packet(const std::vector<PacketCandidate>& candidates,
                                            const PacketRequest& request);

}  // namespace apeiron::systems
