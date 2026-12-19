// src/systems/Louvain.cpp
// ============================================================================
// Apeiron — Louvain Community Detection Implementation
// ============================================================================
//
// Internal representation: a symmetric weighted adjacency where every entry
// (v, w) in adj[u] carries A_uv (so undirected edges appear once per
// direction with their weight), and a self-loop appears as a single entry
// (u, 2w) — the A_ii = 2w convention. Consequences:
//
//   k_i = Σ_v A_iv             (self-loops add 2w to the degree)
//   m2  = Σ_i k_i              (twice the total undirected edge weight)
//   sigma_in[c]  = Σ_{i,j∈c} A_ij
//   sigma_tot[c]  = Σ_{i∈c} k_i
//
// Aggregation maps community c to a super-node with
//
//   A'[c][d] = Σ_{i∈c, j∈d} A_ij  (c ≠ d)
//   A'[c][c] = sigma_in[c]
//
// which preserves both the adjacency convention and m2 exactly.
//
// ============================================================================

#include "apeiron/systems/Louvain.hpp"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <cmath>
#include <stdexcept>
#include <numeric>
#include <optional>
#include <unordered_map>
#include <utility>

namespace apeiron::systems {

namespace {

/// splitmix64 pseudo-random generator (deterministic, fixed by seed).
class Splitmix64 {
public:
    explicit Splitmix64(uint64_t seed) : state_(seed) {}

    uint64_t next() {
        uint64_t z = (state_ += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    }

    /// Uniform in [0, bound). (Modulo is fine for shuffling purposes.)
    uint32_t below(uint32_t bound) {
        return static_cast<uint32_t>(next() % bound);
    }

private:
    uint64_t state_ = 0;
};

/// Fisher-Yates shuffle, drawing from the given stream.
void fisher_yates(std::vector<uint32_t>& order, Splitmix64& rng) {
    for (uint32_t i = static_cast<uint32_t>(order.size()); i > 1; --i) {
        std::swap(order[i - 1], order[rng.below(i)]);
    }
}

/// Internal weighted graph (see file header for the conventions).
struct LGraph {
    uint32_t n = 0;
    /// adj[u] = {(v, A_uv)} including a self entry (u, A_uu) when set.
    std::vector<std::vector<std::pair<uint32_t, float>>> adj;
    std::vector<float> k;   ///< Weighted degree per node.
    float m2 = 0.0f;       ///< Σ_i k_i.
};

/// Build the internal graph from the public one. Undirected edges arrive as
/// mirrored half-edges; self-loops arrive as a single half-edge, which is
/// doubled to honour A_ii = 2w.
LGraph build_lgraph(const core::Graph& g) {
    LGraph lg;
    lg.n = g.num_nodes();
    lg.adj.assign(lg.n, {});
    lg.k.assign(lg.n, 0.0f);

    // Symmetric projection (spec STR-01 needs a symmetric graph): the
    // relation u–v weighs max(w(u→v), w(v→u)), a one-way relation its own
    // weight, so reversing every arc changes nothing. A graph that is
    // already symmetric keeps its adjacency, in its order.
    const auto weight_of = [&g](uint32_t u, uint32_t v) -> std::optional<float> {
        for (const auto& e : g.neighbors(u))
            if (e.target == v) return e.weight;
        return std::nullopt;
    };
    std::vector<float> self(lg.n, 0.0f);
    for (uint32_t u = 0; u < lg.n; ++u) {
        for (const auto& e : g.neighbors(u)) {
            if (e.target == u) {
                self[u] += e.weight;
                continue;
            }
            const auto back = weight_of(e.target, u);
            const float w = back ? std::max(e.weight, *back) : e.weight;
            lg.adj[u].push_back({e.target, w});
            lg.k[u] += w;
            if (!back) {  // the mirror the graph does not hold
                lg.adj[e.target].push_back({u, w});
                lg.k[e.target] += w;
            }
        }
    }
    for (uint32_t u = 0; u < lg.n; ++u) {
        if (self[u] > 0.0f) {
            const float doubled = 2.0f * self[u];
            lg.adj[u].push_back({u, doubled});
            lg.k[u] += doubled;
        }
    }
    for (uint32_t u = 0; u < lg.n; ++u) lg.m2 += lg.k[u];
    return lg;
}

/// Community-partition statistics on the internal graph.
struct Sigmas {
    std::vector<float> in;   ///< sigma_in[c]
    std::vector<float> tot;   ///< sigma_tot[c]
};

/// Compute sigma_in / sigma_tot from scratch for the given partition.
Sigmas compute_sigmas(const LGraph& lg, const std::vector<uint32_t>& comm) {
    Sigmas s;
    s.in.assign(lg.n, 0.0f);
    s.tot.assign(lg.n, 0.0f);
    for (uint32_t i = 0; i < lg.n; ++i) {
        const uint32_t ci = comm[i];
        s.tot[ci] += lg.k[i];
        for (const auto& [v, w] : lg.adj[i]) {
            if (comm[v] == ci) s.in[ci] += w;
        }
    }
    return s;
}

/// Modularity of the partition described by the sigma statistics (double
/// accumulation for a stable convergence check).
double modularity(const LGraph& lg, const Sigmas& s, double gamma) {
    if (lg.m2 <= 0.0f) return 0.0;
    const double m2 = static_cast<double>(lg.m2);
    double q = 0.0;
    for (uint32_t c = 0; c < lg.n; ++c) {
        const double sin = static_cast<double>(s.in[c]);
        const double stot = static_cast<double>(s.tot[c]);
        q += sin / m2 - gamma * (stot / m2) * (stot / m2);
    }
    return q;
}

/// One local-moving pass over all nodes in seeded random order.
/// sigma_in/sigma_tot are updated in place; returns the number of moves.
///
/// For a node i (removed from its community while evaluating), the score of
/// candidate community b is
///
///     kin[b] − γ · sigma_tot[b] · k_i / m2
///
/// where kin[b] = Σ_{j∈b, j≠i} A_ij. The k_i²/m2² and A_ii/m2 terms of the
/// exact modularity gain are identical across all candidates (including
/// staying) and are dropped; ties keep the current community.
uint32_t local_pass(const LGraph& lg, std::vector<uint32_t>& comm,
                     Sigmas& s, Splitmix64& rng, float gamma) {
    const float gamma_over_m2 = (lg.m2 > 0.0f) ? gamma / lg.m2 : 0.0f;  // γ / m2

    std::vector<uint32_t> order(lg.n);
    std::iota(order.begin(), order.end(), 0u);
    fisher_yates(order, rng);

    std::vector<char> seen(lg.n, 0);
    std::vector<float> kin(lg.n, 0.0f);
    std::vector<uint32_t> touched;

    uint32_t moves = 0;
    for (uint32_t i : order) {
        const uint32_t ci = comm[i];
        const float ki = lg.k[i];

        // Gather Σ_{j∈b, j≠i} A_ij per candidate community b.
        float sw = 0.0f;  // A_ii (self weight, already doubled)
        touched.clear();
        for (const auto& [v, w] : lg.adj[i]) {
            if (v == i) {
                sw = w;
                continue;
            }
            const uint32_t cv = comm[v];
            if (!seen[cv]) {
                seen[cv] = 1;
                touched.push_back(cv);
                kin[cv] = 0.0f;
            }
            kin[cv] += w;
        }
        if (!seen[ci]) {
            // No neighbours in the current community.
            seen[ci] = 1;
            touched.push_back(ci);
            kin[ci] = 0.0f;
        }

        // Detach i from ci (sigma_in loses both i→j and j→i pairs plus the
        // self pair: −(2·kin + sw)).
        s.in[ci] -= 2.0f * kin[ci] + sw;
        s.tot[ci] -= ki;

        // Best community, starting with "stay".
        uint32_t best = ci;
        float best_score = kin[ci] - s.tot[ci] * ki * gamma_over_m2;
        for (uint32_t cv : touched) {
            if (cv == ci) continue;
            const float score = kin[cv] - s.tot[cv] * ki * gamma_over_m2;
            if (score > best_score) {  // strict: ties stay put
                best_score = score;
                best = cv;
            }
        }

        // Reattach i (to the winner or back to ci).
        comm[i] = best;
        s.in[best] += 2.0f * kin[best] + sw;
        s.tot[best] += ki;
        if (best != ci) ++moves;

        for (uint32_t cv : touched) seen[cv] = 0;
    }
    return moves;
}

/// Contract communities into super-nodes (see file header for the mapping).
/// `orig_to_cur` is folded in the same pass: after the call it maps each
/// original node to the next-level super-node that holds it (the dense
/// community renumbering computed here).
LGraph aggregate(const LGraph& lg, const std::vector<uint32_t>& comm,
                 std::vector<uint32_t>& orig_to_cur) {
    constexpr uint32_t kUnassigned = std::numeric_limits<uint32_t>::max();

    // Dense renumbering of communities by first appearance.
    std::vector<uint32_t> remap(lg.n, kUnassigned);
    uint32_t next_id = 0;
    for (uint32_t i = 0; i < lg.n; ++i) {
        if (remap[comm[i]] == kUnassigned) remap[comm[i]] = next_id++;
    }
    for (uint32_t o = 0; o < orig_to_cur.size(); ++o) {
        orig_to_cur[o] = remap[comm[orig_to_cur[o]]];
    }

    // Accumulate A'[c][d] (cross) and sigma_in'[c] (self) in one scan.
    std::vector<std::unordered_map<uint32_t, float>> acc(next_id);
    std::vector<float> self_in(next_id, 0.0f);
    for (uint32_t i = 0; i < lg.n; ++i) {
        const uint32_t a = remap[comm[i]];
        for (const auto& [v, w] : lg.adj[i]) {
            const uint32_t b = remap[comm[v]];
            if (b == a) self_in[a] += w;
            else acc[a][b] += w;
        }
    }

    LGraph ng;
    ng.n = next_id;
    ng.adj.assign(next_id, {});
    ng.k.assign(next_id, 0.0f);
    for (uint32_t a = 0; a < next_id; ++a) {
        for (const auto& [b, w] : acc[a]) {
            ng.adj[a].push_back({b, w});
            ng.k[a] += w;
        }
        if (self_in[a] > 0.0f) {
            ng.adj[a].push_back({a, self_in[a]});
            ng.k[a] += self_in[a];
        }
    }
    for (uint32_t a = 0; a < next_id; ++a) ng.m2 += ng.k[a];
    return ng;
}

} // anonymous namespace

// ---- Public API --------------------------------------------------------------

const char* signed_weights_name(SignedWeights s) noexcept {
    switch (s) {
        case SignedWeights::Reject: return "reject";
        case SignedWeights::DropNegative: return "drop";
        case SignedWeights::Absolute: return "absolute";
    }
    return "reject";
}

std::optional<SignedWeights> parse_signed_weights(std::string_view name) noexcept {
    for (const auto s : {SignedWeights::Reject, SignedWeights::DropNegative, SignedWeights::Absolute})
        if (name == signed_weights_name(s)) return s;
    return std::nullopt;
}

LouvainResult louvain(const core::Graph& graph, const LouvainConfig& cfg) {
    LouvainResult res;
    const uint32_t n = graph.num_nodes();
    res.community_ids.assign(n, 0u);
    std::iota(res.community_ids.begin(), res.community_ids.end(), 0u);
    res.num_communities = n;
    // Signed and invalid weights are decided before anything is computed.
    for (uint32_t u = 0; u < n; ++u)
        for (const auto& e : graph.neighbors(u)) {
            if (!std::isfinite(e.weight)) ++res.invalid_arcs;
            else if (e.weight < 0.0f) ++res.negative_arcs;
        }
    if (res.invalid_arcs > 0 || (res.negative_arcs > 0 && cfg.signed_weights == SignedWeights::Reject)) {
        res.defined = false;
        res.end = res.invalid_arcs > 0 ? LouvainEnd::InvalidWeights : LouvainEnd::SignedRelations;
        return res;
    }
    if (res.negative_arcs > 0) {
        // The named transformation, on a copy: the input graph is not written.
        core::Graph view(n);
        for (uint32_t u = 0; u < n; ++u)
            for (const auto& e : graph.neighbors(u)) {
                if (e.weight < 0.0f && cfg.signed_weights == SignedWeights::DropNegative) continue;
                (void)view.add_directed_edge(u, e.target, std::fabs(e.weight), e.length, e.type, e.conductivity);
            }
        auto out = louvain(view, cfg);
        out.negative_arcs = res.negative_arcs;
        return out;
    }
    if (n == 0) {
        res.defined = false;
        res.end = LouvainEnd::NoRelations;
        return res;
    }

    LGraph cur = build_lgraph(graph);
    if (cur.m2 <= 0.0f) {
        // m = 0: singleton labels; modularity is undefined (spec STR-01).
        res.num_communities = n;
        res.defined = false;
        res.end = LouvainEnd::NoRelations;
        return res;
    }
    res.singleton_modularity =
        static_cast<float>(modularity(cur, compute_sigmas(cur, res.community_ids), cfg.resolution));
    if (n == 1) {  // one row with a loop: one community
        res.modularity = res.singleton_modularity;
        return res;
    }
    bool pass_capped = false;

    // orig_to_cur[o] = current-level node holding original node o.
    std::vector<uint32_t> orig_to_cur(n);
    std::iota(orig_to_cur.begin(), orig_to_cur.end(), 0u);

    // Start from singleton communities (iota, not value-init: an all-zero
    // vector would seed every node into community 0).
    std::vector<uint32_t> comm(cur.n);
    std::iota(comm.begin(), comm.end(), 0u);
    Splitmix64 rng(cfg.seed);
    uint32_t levels = 0;
    core::OpMeter meter(cfg.control);

    for (;;) {
        // Phase 1: local moving on the current level.
        Sigmas s = compute_sigmas(cur, comm);
        double q = modularity(cur, s, cfg.resolution);
        bool settled = false;
        for (uint32_t pass = 0; pass < cfg.max_iterations; ++pass) {
            if (meter.check_now()) {
                res.stop_reason = meter.reason();
                return res;  // singleton labels: not a result (see header)
            }
            const uint32_t moves = local_pass(cur, comm, s, rng, static_cast<float>(cfg.resolution));
            if (moves == 0) { settled = true; break; }
            const double q2 = modularity(cur, s, cfg.resolution);
            if (q2 - q < static_cast<double>(cfg.convergence_theta)) { settled = true; break; }
            q = q2;
        }
        if (!settled) pass_capped = true;

        // Phase 2: aggregate and iterate, or stop. Whenever iteration stops
        // here, this level's partition must still be folded into the
        // original-node mapping: `comm` is indexed by current-level node
        // ids, so the lookup goes through orig_to_cur (which holds the
        // current-level node of each original node). The sparse community
        // ids are densified once, at the end.
        if (cur.n <= 1 || levels >= cfg.max_iterations) {
            for (uint32_t o = 0; o < n; ++o) {
                orig_to_cur[o] = comm[orig_to_cur[o]];
            }
            if (cur.n > 1) res.end = LouvainEnd::LevelCap;
            break;
        }
        LGraph next = aggregate(cur, comm, orig_to_cur);
        if (next.n == cur.n) break;  // no further contraction possible
        cur = std::move(next);
        comm.assign(cur.n, 0u);
        std::iota(comm.begin(), comm.end(), 0u);
        ++levels;
    }

    // Dense renumbering of the final communities by first appearance.
    constexpr uint32_t kUnassigned = std::numeric_limits<uint32_t>::max();
    std::vector<uint32_t> remap(n, kUnassigned);
    uint32_t next_id = 0;
    for (uint32_t o = 0; o < n; ++o) {
        if (remap[orig_to_cur[o]] == kUnassigned) remap[orig_to_cur[o]] = next_id++;
        res.community_ids[o] = remap[orig_to_cur[o]];
    }
    res.num_communities = next_id;
    res.levels = levels;

    // Final modularity on the original graph.
    LGraph base = build_lgraph(graph);
    Sigmas s = compute_sigmas(base, res.community_ids);
    res.modularity = static_cast<float>(modularity(base, s, cfg.resolution));
    if (res.end == LouvainEnd::Converged && pass_capped) res.end = LouvainEnd::PassCap;

    return res;
}

std::optional<double> partition_modularity(const core::Graph& graph, const std::vector<uint32_t>& labels,
                                           const LouvainConfig& cfg) {
    const uint32_t n = graph.num_nodes();
    if (labels.size() != n) throw std::invalid_argument("partition_modularity: one label per node");
    for (const auto l : labels)
        if (l >= n) throw std::invalid_argument("partition_modularity: a label at or above the node count");
    bool negative = false;
    for (uint32_t u = 0; u < n; ++u)
        for (const auto& e : graph.neighbors(u)) {
            if (!std::isfinite(e.weight)) return std::nullopt;
            negative = negative || e.weight < 0.0f;
        }
    if (negative) {
        if (cfg.signed_weights == SignedWeights::Reject) return std::nullopt;
        core::Graph view(n);
        for (uint32_t u = 0; u < n; ++u)
            for (const auto& e : graph.neighbors(u)) {
                if (e.weight < 0.0f && cfg.signed_weights == SignedWeights::DropNegative) continue;
                (void)view.add_directed_edge(u, e.target, std::fabs(e.weight), e.length, e.type, e.conductivity);
            }
        return partition_modularity(view, labels, cfg);
    }
    const LGraph lg = build_lgraph(graph);
    if (lg.m2 <= 0.0f) return std::nullopt;
    return modularity(lg, compute_sigmas(lg, labels), cfg.resolution);
}

} // namespace apeiron::systems
