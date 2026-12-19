// src/systems/Packet.cpp — evidence packet selection (recipe aprn.pack/1)
#include "apeiron/systems/Packet.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <set>
#include <unordered_map>

namespace apeiron::systems {

std::string_view packet_tokenizer_name(PacketTokenizer t) noexcept {
    return t == PacketTokenizer::Bytes ? "bytes" : "estimate";
}

std::string_view packet_tokenizer_id(PacketTokenizer t) noexcept {
    return t == PacketTokenizer::Bytes ? "aprn.tok.bytes/1" : "aprn.tok.estimate/1";
}

uint64_t count_tokens(PacketTokenizer t, std::string_view text) noexcept {
    const uint64_t bytes = text.size();
    return t == PacketTokenizer::Bytes ? bytes : (bytes + 2) / 3;
}

std::string packet_block(std::string_view key, std::string_view excerpt, bool stale) {
    std::string out(key);
    if (stale) out += " (stale)";
    out += "\n";
    out += excerpt;
    out += "\n\n";
    return out;
}

std::string_view packet_role_name(PacketRole r) noexcept {
    switch (r) {
        case PacketRole::Support: return "support";
        case PacketRole::Counter: return "counter";
        case PacketRole::Context: return "context";
    }
    return "context";
}

namespace {

constexpr double kFacetCredit = 0.5;
constexpr double kSameFamily = 0.5;
constexpr double kStale = 0.5;

enum class State : uint8_t { Open, Picked, Omitted };

struct Selector {
    const std::vector<PacketCandidate>& c;
    const PacketRequest& rq;
    std::vector<State> state;
    std::vector<std::size_t> pick_of;  ///< Candidate → index in picks
    PacketSelection out;
    std::vector<std::set<std::string>> facet_families;
    std::set<std::string> families;

    Selector(const std::vector<PacketCandidate>& cands, const PacketRequest& r)
        : c(cands), rq(r), state(cands.size(), State::Open), pick_of(cands.size(), SIZE_MAX),
          facet_families(r.facets) {}

    [[nodiscard]] bool supports(std::size_t i, std::size_t f) const {
        return f < c[i].facet_ranks.size() && c[i].facet_ranks[f] != 0 && c[i].facet_ranks[f] <= rq.depth;
    }

    [[nodiscard]] double relevance(std::size_t i) const {
        uint32_t best = c[i].question_rank;
        for (const uint32_t r : c[i].facet_ranks)
            if (r != 0 && (best == 0 || r < best)) best = r;
        return best == 0 ? 0.0 : 1.0 / best;
    }

    [[nodiscard]] bool fits(std::size_t i) const { return out.used + c[i].tokens <= rq.evidence; }

    /// The largest fraction of i's span already in the packet (same stream).
    [[nodiscard]] std::pair<double, std::size_t> overlap(std::size_t i) const {
        double best = 0.0;
        std::size_t by = SIZE_MAX;
        if (c[i].stream.empty() || c[i].end <= c[i].begin) return {0.0, by};
        for (const auto& p : out.picks) {
            const auto& j = c[p.candidate];
            if (j.stream != c[i].stream || j.end <= j.begin) continue;
            const uint64_t lo = std::max(j.begin, c[i].begin), hi = std::min(j.end, c[i].end);
            if (hi <= lo) continue;
            const double f = static_cast<double>(hi - lo) / static_cast<double>(c[i].end - c[i].begin);
            if (f > best) {
                best = f;
                by = p.candidate;
            }
        }
        return {best, by};
    }

    void pick(std::size_t i, PacketRole role, std::vector<std::string> reasons) {
        PacketPick p;
        p.candidate = i;
        p.role = role;
        for (std::size_t f = 0; f < rq.facets; ++f)
            if (supports(i, f)) p.facets.push_back(static_cast<uint32_t>(f));
        p.reasons = std::move(reasons);
        state[i] = State::Picked;
        pick_of[i] = out.picks.size();
        out.used += c[i].tokens;
        if (c[i].family) {
            families.insert(*c[i].family);
            for (const auto f : p.facets) facet_families[f].insert(*c[i].family);
        }
        out.picks.push_back(std::move(p));
        merge_picked_inside(i);
        absorb_contained();
    }

    /// A pick that wholly contains passages picked before it takes their
    /// place: their tokens are refunded, and their facets, reasons and the
    /// stronger role (support, then counter, then context) move to it.
    void merge_picked_inside(std::size_t i) {
        if (c[i].stream.empty() || c[i].end <= c[i].begin) return;
        const auto within = [&](const PacketPick& p) {
            const auto& j = c[p.candidate];
            return p.candidate != i && j.stream == c[i].stream && j.end > j.begin && j.begin >= c[i].begin &&
                   j.end <= c[i].end;
        };
        if (std::none_of(out.picks.begin(), out.picks.end(), within)) return;
        std::vector<PacketPick> kept, inside;
        for (auto& p : out.picks) (within(p) ? inside : kept).push_back(std::move(p));
        out.picks = std::move(kept);
        PacketPick* host = nullptr;
        for (std::size_t k = 0; k < out.picks.size(); ++k) pick_of[out.picks[k].candidate] = k;
        host = &out.picks[pick_of[i]];
        for (auto& p : inside) {
            state[p.candidate] = State::Omitted;
            pick_of[p.candidate] = SIZE_MAX;
            out.used -= c[p.candidate].tokens;
            out.omissions.push_back({p.candidate, "contained", "inside " + c[i].key});
            if (static_cast<int>(p.role) < static_cast<int>(host->role)) host->role = p.role;
            for (const auto f : p.facets)
                if (std::find(host->facets.begin(), host->facets.end(), f) == host->facets.end()) host->facets.push_back(f);
            for (auto& r : p.reasons) host->reasons.push_back("contains " + c[p.candidate].key + ": " + r);
        }
        std::sort(host->facets.begin(), host->facets.end());
    }

    /// Leave out every open candidate wholly inside a picked span, crediting
    /// its facets to the passage that contains it.
    void absorb_contained() {
        for (std::size_t i = 0; i < c.size(); ++i) {
            if (state[i] != State::Open) continue;
            const auto [frac, by] = overlap(i);
            if (frac < 1.0) continue;
            state[i] = State::Omitted;
            out.omissions.push_back({i, "contained", "inside " + c[by].key});
            auto& host = out.picks[pick_of[by]];
            for (std::size_t f = 0; f < rq.facets; ++f) {
                if (!supports(i, f) || std::find(host.facets.begin(), host.facets.end(), f) != host.facets.end())
                    continue;
                host.facets.push_back(static_cast<uint32_t>(f));
                host.reasons.push_back("contains " + c[i].key + ", which ranks " +
                                       std::to_string(c[i].facet_ranks[f]) + " for facet " + std::to_string(f));
            }
            std::sort(host.facets.begin(), host.facets.end());
        }
    }

    [[nodiscard]] std::set<std::size_t> covered() const {
        std::set<std::size_t> out_f;
        for (const auto& p : out.picks)
            for (const auto f : p.facets) out_f.insert(f);
        return out_f;
    }

    /// Step 1: the greedy facet cover. With `budgeted` false it ignores the
    /// cap and only measures what the cover would cost.
    void cover(bool budgeted) {
        std::set<std::size_t> uncovered;
        for (std::size_t f = 0; f < rq.facets; ++f) {
            bool any = false;
            for (std::size_t i = 0; i < c.size() && !any; ++i) any = state[i] != State::Omitted && supports(i, f);
            if (any) uncovered.insert(f);
            else if (budgeted) out.missing.push_back({static_cast<uint32_t>(f), "no_candidate"});
        }
        for (const auto f : covered()) uncovered.erase(f);
        while (!uncovered.empty()) {
            std::size_t best = SIZE_MAX, best_gain = 0;
            for (std::size_t i = 0; i < c.size(); ++i) {
                if (state[i] != State::Open || (budgeted && !fits(i))) continue;
                std::size_t gain = 0;
                for (const auto f : uncovered) gain += supports(i, f) ? 1u : 0u;
                if (gain == 0) continue;
                if (best == SIZE_MAX || gain > best_gain ||
                    (gain == best_gain && (c[i].tokens < c[best].tokens ||
                                           (c[i].tokens == c[best].tokens && relevance(i) > relevance(best))))) {
                    best = i;
                    best_gain = gain;
                }
            }
            if (best == SIZE_MAX) {
                for (const auto f : uncovered) out.missing.push_back({static_cast<uint32_t>(f), "over_budget"});
                break;
            }
            std::vector<std::string> reasons;
            for (const auto f : uncovered)
                if (supports(best, f))
                    reasons.push_back("covers facet " + std::to_string(f) + " (rank " +
                                      std::to_string(c[best].facet_ranks[f]) + ")");
            pick(best, PacketRole::Support, std::move(reasons));
            for (const auto f : covered()) uncovered.erase(f);
        }
        std::sort(out.missing.begin(), out.missing.end(),
                  [](const PacketMissing& a, const PacketMissing& b) { return a.facet < b.facet; });
    }

    /// Step 2: the counterexample.
    void counter(bool budgeted) {
        if (!rq.against) return;
        std::vector<std::size_t> ranked;
        for (std::size_t i = 0; i < c.size(); ++i)
            if (state[i] != State::Omitted && c[i].against_rank != 0 && c[i].against_rank <= rq.depth) ranked.push_back(i);
        std::stable_sort(ranked.begin(), ranked.end(),
                         [&](std::size_t a, std::size_t b) { return c[a].against_rank < c[b].against_rank; });
        if (ranked.empty()) {
            out.counter_reason = "no passage ranks for the contrary claim";
            return;
        }
        for (const auto i : ranked) {
            const std::string why = "ranks " + std::to_string(c[i].against_rank) + " for the contrary claim";
            if (state[i] == State::Picked) {
                out.picks[pick_of[i]].reasons.push_back("also " + why);
                out.counter_represented = true;
                return;
            }
            if (!budgeted || fits(i)) {
                pick(i, PacketRole::Counter, {why});
                out.counter_represented = true;
                return;
            }
        }
        out.counter_reason = "the passages that rank for the contrary claim do not fit the budget";
    }

    [[nodiscard]] double utility(std::size_t i) const {
        double u = relevance(i);
        if (c[i].family) {
            for (std::size_t f = 0; f < rq.facets; ++f)
                if (supports(i, f) && !facet_families[f].count(*c[i].family)) u += kFacetCredit;
            if (families.count(*c[i].family)) u -= kSameFamily;
        }
        u -= overlap(i).first;
        if (c[i].stale) u -= kStale;
        return u;
    }

    /// Step 3: context by utility per token.
    void context() {
        while (true) {
            std::size_t best = SIZE_MAX;
            double best_ratio = 0.0, best_u = 0.0;
            for (std::size_t i = 0; i < c.size(); ++i) {
                if (state[i] != State::Open || !fits(i)) continue;
                const double u = utility(i);
                if (u <= 0.0) continue;
                const double ratio = u / static_cast<double>(std::max<uint64_t>(1, c[i].tokens));
                if (best == SIZE_MAX || ratio > best_ratio) {
                    best = i;
                    best_ratio = ratio;
                    best_u = u;
                }
            }
            if (best == SIZE_MAX) break;
            char buf[64];
            std::snprintf(buf, sizeof buf, "utility %.4g over %llu tokens", best_u,
                          static_cast<unsigned long long>(c[best].tokens));
            pick(best, PacketRole::Context, {buf});
        }
        for (std::size_t i = 0; i < c.size(); ++i) {
            if (state[i] != State::Open) continue;
            state[i] = State::Omitted;
            if (utility(i) > 0.0) out.omissions.push_back({i, "over_budget", std::to_string(c[i].tokens) + " tokens"});
            else out.omissions.push_back({i, "redundant", "no positive utility once the packet holds its sources"});
        }
        std::stable_sort(out.omissions.begin(), out.omissions.end(),
                         [](const PacketOmission& a, const PacketOmission& b) { return a.candidate < b.candidate; });
    }

    void mirrors() {
        std::unordered_map<std::string, std::size_t> first;
        for (std::size_t i = 0; i < c.size(); ++i) {
            if (c[i].text_digest.empty()) continue;
            const auto [it, fresh] = first.emplace(c[i].text_digest, i);
            if (fresh) continue;
            state[i] = State::Omitted;
            out.omissions.push_back({i, "mirror", "the same text as " + c[it->second].key});
        }
    }
};

}  // namespace

PacketSelection select_packet(const std::vector<PacketCandidate>& candidates, const PacketRequest& request) {
    Selector s(candidates, request);
    s.mirrors();
    // What the mandatory evidence would cost without the cap.
    uint64_t mandatory = 0;
    {
        Selector probe(candidates, request);
        probe.mirrors();
        probe.cover(false);
        probe.counter(false);
        mandatory = probe.out.used;
    }
    s.cover(true);
    s.counter(true);
    const bool short_of_mandatory =
        std::any_of(s.out.missing.begin(), s.out.missing.end(),
                    [](const PacketMissing& m) { return m.reason == "over_budget"; }) ||
        (request.against && !s.out.counter_represented &&
         s.out.counter_reason != "no passage ranks for the contrary claim");
    if (short_of_mandatory) s.out.larger_budget = std::max<uint64_t>(mandatory, request.evidence + 1);
    s.context();
    return std::move(s.out);
}

}  // namespace apeiron::systems
