// include/apeiron/systems/Lexical.hpp
// ============================================================================
// The lexical channel (spec v1.1 Part 07, "Lexical and hybrid retrieval"):
// a BM25 index over passage text and weighted reciprocal rank fusion.
//
// Analyzer aprn.lex/1 (its identity is reported with every lexical result):
//   - A term is a maximal run of ASCII letters, ASCII digits, '_' and any
//     byte >= 0x80 (so UTF-8 letters stay inside words).
//   - ASCII letters are lowercased. Nothing else is folded: accents are not
//     removed (the spec forbids folding Portuguese accents by default) and
//     non-ASCII case is kept.
//   - No stemming and no stop words. One field (passage prose).
//
// BM25 (initial profile): k1 = 1.2, b = 0.75, each distinct query term
// counted once, and for a term in n_t of N visible passages
//   idf = log(1 + (N - n_t + 0.5) / (n_t + 0.5)).
// N, n_t and the average length are computed over the passages the caller
// marks eligible (RET-01: visibility before term statistics).
// ============================================================================
#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace apeiron::systems {

inline constexpr std::string_view kLexicalAnalyzer = "aprn.lex/1";
inline constexpr double kBm25K1 = 1.2;
inline constexpr double kBm25B = 0.75;
/// Reciprocal rank fusion constant (spec: 60 + rank, ranks from 1).
inline constexpr double kRrfConstant = 60.0;

/// The analyzer: the terms of `text`, in order, with repeats.
[[nodiscard]] std::vector<std::string> lexical_terms(std::string_view text);

struct LexicalHit {
    uint32_t doc = 0;
    double score = 0.0;  ///< BM25, > 0
};

/// What a search used, for the explanation trail.
struct LexicalStats {
    uint64_t visible = 0;       ///< N: eligible passages
    double average_length = 0;  ///< Mean term count over them
    uint64_t query_terms = 0;   ///< Distinct analyzed query terms
    uint64_t matched = 0;       ///< Eligible passages with a positive score
};

class LexicalIndex {
public:
    /// Index documents 0..count-1, reading each text once.
    static LexicalIndex build(uint32_t count, const std::function<std::string(uint32_t)>& text);

    /// Every eligible document sharing a term with `query`, by score
    /// descending, then document ascending. `eligible` null = all.
    [[nodiscard]] std::vector<LexicalHit> search(std::string_view query,
                                                 const std::function<bool(uint32_t)>& eligible,
                                                 LexicalStats* stats = nullptr) const;

    [[nodiscard]] uint32_t size() const noexcept { return static_cast<uint32_t>(length_.size()); }

private:
    /// term -> (doc, term frequency), docs ascending.
    std::unordered_map<std::string, std::vector<std::pair<uint32_t, uint32_t>>> postings_;
    std::vector<uint32_t> length_;
};

/// One ranked channel for fusion: documents in rank order (rank 1 first).
struct FusionChannel {
    std::string name;
    double weight = 1.0;
    std::vector<uint32_t> ranked;
};

struct FusedHit {
    uint32_t doc = 0;
    double score = 0.0;
    /// Per channel (same order as the input): the 1-based rank, or empty.
    std::vector<std::optional<uint32_t>> ranks;
};

/// Weighted reciprocal rank fusion, F(p) = sum_j w_j / (60 + rank_j(p)),
/// absent entries contributing zero. Ordered by F descending; equal F keep
/// the order `tie_less` gives (callers pass durable passage-key order).
[[nodiscard]] std::vector<FusedHit> reciprocal_rank_fusion(
    const std::vector<FusionChannel>& channels, const std::function<bool(uint32_t, uint32_t)>& tie_less);

}  // namespace apeiron::systems
