// src/systems/Lexical.cpp — see include/apeiron/systems/Lexical.hpp.
#include "apeiron/systems/Lexical.hpp"

#include <algorithm>
#include <cmath>
#include <unordered_set>

namespace apeiron::systems {

namespace {

bool word_byte(unsigned char c) noexcept {
    return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '_' || c >= 0x80;
}

}  // namespace

std::vector<std::string> lexical_terms(std::string_view text) {
    std::vector<std::string> out;
    std::string cur;
    for (const char ch : text) {
        const auto c = static_cast<unsigned char>(ch);
        if (word_byte(c)) {
            cur.push_back(c >= 'A' && c <= 'Z' ? static_cast<char>(c - 'A' + 'a') : ch);
        } else if (!cur.empty()) {
            out.push_back(std::move(cur));
            cur.clear();
        }
    }
    if (!cur.empty()) out.push_back(std::move(cur));
    return out;
}

LexicalIndex LexicalIndex::build(uint32_t count, const std::function<std::string(uint32_t)>& text) {
    LexicalIndex ix;
    ix.length_.assign(count, 0);
    std::unordered_map<std::string, uint32_t> tf;
    for (uint32_t d = 0; d < count; ++d) {
        tf.clear();
        const auto terms = lexical_terms(text(d));
        ix.length_[d] = static_cast<uint32_t>(terms.size());
        for (const auto& t : terms) ++tf[t];
        for (auto& [t, f] : tf) ix.postings_[t].emplace_back(d, f);
    }
    return ix;
}

std::vector<LexicalHit> LexicalIndex::search(std::string_view query, const std::function<bool(uint32_t)>& eligible,
                                             LexicalStats* stats) const {
    const auto ok = [&](uint32_t d) { return !eligible || eligible(d); };
    LexicalStats st;
    uint64_t total_length = 0;
    for (uint32_t d = 0; d < length_.size(); ++d) {
        if (!ok(d)) continue;
        ++st.visible;
        total_length += length_[d];
    }
    st.average_length = st.visible ? static_cast<double>(total_length) / static_cast<double>(st.visible) : 0.0;

    // Each distinct query term once.
    std::vector<std::string> terms;
    {
        std::unordered_set<std::string> seen;
        for (auto& t : lexical_terms(query))
            if (seen.insert(t).second) terms.push_back(std::move(t));
    }
    st.query_terms = terms.size();

    std::unordered_map<uint32_t, double> score;
    const double n = static_cast<double>(st.visible);
    for (const auto& t : terms) {
        const auto it = postings_.find(t);
        if (it == postings_.end()) continue;
        uint64_t df = 0;
        for (const auto& [d, f] : it->second) df += ok(d) ? 1u : 0u;
        if (df == 0) continue;
        const double nt = static_cast<double>(df);
        const double idf = std::log(1.0 + (n - nt + 0.5) / (nt + 0.5));
        for (const auto& [d, f] : it->second) {
            if (!ok(d)) continue;
            const double tf = static_cast<double>(f);
            const double norm = st.average_length > 0.0
                                    ? kBm25K1 * (1.0 - kBm25B + kBm25B * static_cast<double>(length_[d]) / st.average_length)
                                    : kBm25K1;
            score[d] += idf * tf * (kBm25K1 + 1.0) / (tf + norm);
        }
    }
    std::vector<LexicalHit> out;
    out.reserve(score.size());
    for (const auto& [d, s] : score)
        if (s > 0.0) out.push_back({d, s});
    std::sort(out.begin(), out.end(), [](const LexicalHit& a, const LexicalHit& b) {
        return a.score != b.score ? a.score > b.score : a.doc < b.doc;
    });
    st.matched = out.size();
    if (stats) *stats = st;
    return out;
}

std::vector<FusedHit> reciprocal_rank_fusion(const std::vector<FusionChannel>& channels,
                                             const std::function<bool(uint32_t, uint32_t)>& tie_less) {
    std::unordered_map<uint32_t, std::size_t> at;
    std::vector<FusedHit> out;
    for (std::size_t c = 0; c < channels.size(); ++c) {
        uint32_t rank = 0;
        for (const auto d : channels[c].ranked) {
            ++rank;
            auto [it, fresh] = at.emplace(d, out.size());
            if (fresh) {
                FusedHit h;
                h.doc = d;
                h.ranks.assign(channels.size(), std::nullopt);
                out.push_back(std::move(h));
            }
            FusedHit& h = out[it->second];
            if (h.ranks[c]) continue;  // a channel lists a document once
            h.ranks[c] = rank;
            h.score += channels[c].weight / (kRrfConstant + rank);
        }
    }
    std::sort(out.begin(), out.end(), [&](const FusedHit& a, const FusedHit& b) {
        if (a.score != b.score) return a.score > b.score;
        return tie_less ? tie_less(a.doc, b.doc) : a.doc < b.doc;
    });
    return out;
}

}  // namespace apeiron::systems
