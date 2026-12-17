// src/systems/Branches.cpp
// ============================================================================
// Apeiron — Branches and the experiment record X (see Branches.hpp)
// ============================================================================

#include "apeiron/systems/Branches.hpp"

#include "apeiron/ArenaSession.hpp"
#include "apeiron/core/Digest.hpp"
#include "apeiron/core/Superblock.hpp"
#include "apeiron/systems/Assertions.hpp"
#include "apeiron/systems/Curation.hpp"
#include "apeiron/systems/Lineage.hpp"
#include "apeiron/util/Json.hpp"

#include <confy/Value.hpp>

#include <algorithm>
#include <fstream>
#include <iterator>
#include <map>
#include <cerrno>
#include <cstring>
#include <fcntl.h>
#include <set>
#include <unistd.h>

namespace apeiron::systems {

// ---- Names -------------------------------------------------------------------

const char* exclude_kind_name(ExcludeKind k) noexcept {
    switch (k) {
        case ExcludeKind::Edge:    return "edge";
        case ExcludeKind::Passage: return "passage";
        case ExcludeKind::Family:  return "family";
    }
    return "edge";
}

std::optional<ExcludeKind> parse_exclude_kind(std::string_view s) noexcept {
    for (const auto k : {ExcludeKind::Edge, ExcludeKind::Passage, ExcludeKind::Family}) {
        const std::string_view n = exclude_kind_name(k);
        if (s.size() == n.size() &&
            std::equal(s.begin(), s.end(), n.begin(),
                       [](char a, char b) { return (a | 0x20) == b; }))
            return k;
    }
    return std::nullopt;
}

const char* exclude_mode_name(ExcludeMode m) noexcept {
    return m == ExcludeMode::Mask ? "mask" : "recompute";
}

std::optional<ExcludeMode> parse_exclude_mode(std::string_view s) noexcept {
    if (s == "mask") return ExcludeMode::Mask;
    if (s == "recompute") return ExcludeMode::Recompute;
    return std::nullopt;
}

// ---- State ---------------------------------------------------------------------

struct Experiment::Baseline {
    std::shared_ptr<const core::Graph> graph;
    std::string arena_id;
    std::string projection;
    std::string head;
    std::string lineage_digest;
    std::string profile;
    uint64_t    generation = 0;
    uint32_t    graph_k = 0;
    std::string pinned_at;
    EvidenceFamilies families;
    std::unordered_map<EntityId, uint32_t> node_of;
    std::unordered_map<EntityId, uint32_t> inc;
    std::unordered_map<std::string, EntityId> passage;   ///< Lineage passage key → entity
    std::vector<uint32_t> evidence_degree;               ///< Simple evidence projection
};

struct Experiment::Branch {
    std::string name;
    std::string parent;
    std::string parent_head;
    std::shared_ptr<const Baseline> base;
    std::vector<BranchOp> inherited;
    std::vector<BranchOp> ops;
    std::size_t head = 0;
    struct Event {
        std::string kind;
        std::string op_id;
        std::string op;
        std::string head;
        std::string at;
        std::string detail;
    };
    std::vector<Event> events;
    std::string created_at;
    /// Ancestors, root first: (branch, the head this line forked from).
    std::vector<std::pair<std::string, std::string>> ancestors;

    // The replayed view, cached by head digest.
    struct View {
        std::string head;
        std::shared_ptr<const core::Graph> graph;
        std::map<std::pair<uint32_t, uint32_t>, OverlayLink> overlay;
        std::set<uint32_t> masked;
    };
    mutable std::shared_ptr<const View> cache;
};

namespace {

using Branch = Experiment::Branch;
using Baseline = Experiment::Baseline;

BranchError err(std::string code, std::string message) {
    return BranchError{.code = std::move(code), .message = std::move(message)};
}

std::pair<uint32_t, uint32_t> pair_of(uint32_t u, uint32_t v) {
    return {std::min(u, v), std::max(u, v)};
}

bool is_evidence(core::EdgeType t) { return t != core::EdgeType::Hallucinated; }

/// An evidence relation between u and v in either direction, visible or
/// suppressed.
bool evidence_between(const core::Graph& g, uint32_t u, uint32_t v) {
    for (const auto& [x, y] : {std::pair{u, v}, std::pair{v, u}}) {
        if (x >= g.num_nodes()) continue;
        for (const auto& e : g.neighbors(x)) {
            if (e.target != y) continue;
            if (is_evidence(e.type)) return true;
            for (const auto& h : g.suppressed(x, y))
                if (is_evidence(h.type)) return true;
        }
    }
    return false;
}

/// Every relation of the view as directed arcs (visible and suppressed).
std::vector<ViewRelation> arcs_of(const core::Graph& g, uint32_t u) {
    std::vector<ViewRelation> out;
    if (u >= g.num_nodes()) return out;
    for (const auto& e : g.neighbors(u)) {
        out.push_back({.u = u, .v = e.target, .type = e.type, .weight = e.weight,
                       .length = e.length, .symmetric = false});
        for (const auto& h : g.suppressed(u, e.target))
            out.push_back({.u = u, .v = e.target, .type = h.type, .weight = h.weight,
                           .length = h.length, .symmetric = false});
    }
    return out;
}

bool has_arc(const core::Graph& g, uint32_t u, uint32_t v, core::EdgeType t) {
    for (const auto& r : arcs_of(g, u))
        if (r.v == v && r.type == t) return true;
    return false;
}

void hash_relation(core::FramedDigest& d, const Baseline& base, const ViewRelation& r) {
    d.u64(base.graph->node_entity(r.u)).u64(base.graph->node_entity(r.v));
    d.u64(static_cast<uint64_t>(r.type)).u64(r.symmetric ? 1 : 0);
}

std::string op_digest(const Baseline& base, const BranchOp& op) {
    core::FramedDigest d("aprn/branch-op/1");
    d.u64(static_cast<uint64_t>(op.kind));
    if (op.kind == BranchOp::Kind::Apply) {
        d.bytes(op.source).bytes(op.source_digest).u64(op.max).u64(op.budget).u64(op.added.size());
        for (const auto& l : op.added)
            d.u64(l.a.entity).u64(l.a.inc).u64(l.b.entity).u64(l.b.inc).bytes(l.proposal);
    } else {
        d.u64(static_cast<uint64_t>(op.exclude_kind)).u64(static_cast<uint64_t>(op.mode));
        d.bytes(op.target).u64(op.rows_masked.size());
        for (const auto n : op.rows_masked) d.u64(base.graph->node_entity(n));
        d.u64(op.removed.size());
        for (const auto& r : op.removed) hash_relation(d, base, r);
        d.u64(op.overlay_hidden.size());
        for (const auto& h : op.overlay_hidden) d.bytes(h);
        d.u64(op.recomputed.size());
        for (const auto& r : op.recomputed) hash_relation(d, base, r);
        d.u64(op.graph_k);
    }
    return core::to_hex(d.finish());
}

std::string chain(const std::string& head, const std::string& op) {
    core::FramedDigest d("aprn/branch-head/1");
    d.bytes(head).bytes(op);
    return core::to_hex(d.finish());
}

std::vector<const BranchOp*> view_ops(const Branch& b) {
    std::vector<const BranchOp*> out;
    for (const auto& op : b.inherited) out.push_back(&op);
    for (std::size_t i = 0; i < b.head; ++i) out.push_back(&b.ops[i]);
    return out;
}

std::string head_of(const Branch& b) {
    std::string h = b.base->head;
    for (const auto* op : view_ops(b)) h = chain(h, op->digest);
    return h;
}

void remove_overlay_arcs(core::Graph& g, uint32_t u, uint32_t v) {
    g.remove_relation(u, v, core::EdgeType::Hallucinated);
    g.remove_relation(v, u, core::EdgeType::Hallucinated);
}

/// Replay one resolved operation onto a view under construction.
void replay(Branch::View& view, core::Graph& g, const BranchOp& op) {
    if (op.kind == BranchOp::Kind::Apply) {
        for (const auto& l : op.added) {
            g.add_edge(l.u, l.v, 1.0f, 0.5f, core::EdgeType::Hallucinated);
            view.overlay[pair_of(l.u, l.v)] = l;
        }
        return;
    }
    for (const auto n : op.rows_masked) view.masked.insert(n);
    for (const auto& r : op.removed) g.remove_relation(r.u, r.v, r.type);
    for (const auto& id : op.overlay_hidden) {
        for (auto it = view.overlay.begin(); it != view.overlay.end(); ++it) {
            if (it->second.proposal != id) continue;
            remove_overlay_arcs(g, it->first.first, it->first.second);
            view.overlay.erase(it);
            break;
        }
    }
    for (const auto& r : op.recomputed) g.add_edge(r.u, r.v, r.weight, r.length, r.type);
}

std::shared_ptr<const Branch::View> view_of(const Branch& b) {
    const std::string h = head_of(b);
    if (b.cache && b.cache->head == h) return b.cache;
    auto view = std::make_shared<Branch::View>();
    auto g = std::make_shared<core::Graph>(*b.base->graph);
    for (const auto* op : view_ops(b)) replay(*view, *g, *op);
    view->head = h;
    view->graph = std::move(g);
    b.cache = view;
    return view;
}

/// Why no witness path of `p` (or link) is whole in the view, or empty.
std::string witness_problem(const Baseline& base, const core::Graph& g,
                            const std::set<uint32_t>& masked,
                            const std::vector<std::vector<EntityRef>>& witnesses) {
    if (witnesses.empty()) return "no witness path recorded";
    std::string why;
    for (const auto& path : witnesses) {
        std::vector<uint32_t> nodes;
        bool ok = true;
        for (const auto& r : path) {
            const auto it = base.node_of.find(r.entity);
            const auto inc = base.inc.find(r.entity);
            if (it == base.node_of.end() || inc == base.inc.end() || inc->second != r.inc) {
                why = "witness row " + std::to_string(r.entity) + "@" + std::to_string(r.inc) +
                      " is not in this baseline";
                ok = false;
                break;
            }
            if (masked.count(it->second)) {
                why = "witness row " + std::to_string(r.entity) + " is masked";
                ok = false;
                break;
            }
            nodes.push_back(it->second);
        }
        for (std::size_t i = 0; ok && i + 1 < nodes.size(); ++i) {
            if (!evidence_between(g, nodes[i], nodes[i + 1])) {
                why = "witness relation " + std::to_string(path[i].entity) + "-" +
                      std::to_string(path[i + 1].entity) + " is not in this view";
                ok = false;
            }
        }
        if (ok) return {};
    }
    return why;
}

std::string key_hex(uint64_t k);

std::shared_ptr<const Baseline> pin(const ArenaSession& s) {
    auto b = std::make_shared<Baseline>();
    const core::Graph& g = s.committed_graph() ? *s.committed_graph() : s.graph();
    b->graph = std::make_shared<core::Graph>(g);
    b->arena_id = core::arena_id_hex(s.arena().superblock());
    b->projection = projection_digest(s);
    b->generation = s.arena().superblock().sb_epoch;
    b->graph_k = s.graph_k();
    b->pinned_at = utc_now();
    b->families = evidence_families(s);
    const auto inc = session_incarnations(s);
    const auto lineage = LineageIndex::load(s.arena().path());
    // Degrees in the undirected simple evidence projection, as the EVO-02
    // budget reads it.
    std::vector<std::set<uint32_t>> adj(g.num_nodes());
    for (uint32_t n = 0; n < g.num_nodes(); ++n) {
        const EntityId e = g.node_entity(n);
        if (e != kInvalidEntity) {
            b->node_of.emplace(e, n);
            b->inc.emplace(e, inc(e).value_or(0));
            if (const auto* p = lineage.find(e)) b->passage.emplace(p->passage, e);
        }
        for (const auto& r : arcs_of(g, n)) {
            if (r.v == n || r.v >= g.num_nodes() || !is_evidence(r.type)) continue;
            adj[n].insert(r.v);
            adj[r.v].insert(n);
        }
    }
    b->evidence_degree.resize(g.num_nodes());
    for (uint32_t n = 0; n < g.num_nodes(); ++n)
        b->evidence_degree[n] = static_cast<uint32_t>(adj[n].size());
    core::FramedDigest d("aprn/branch-base/1");
    d.bytes(b->arena_id).bytes(b->projection);
    b->head = core::to_hex(d.finish());
    const auto ledger = ledger_digest(s.arena().path());
    b->lineage_digest = ledger == 0 ? std::string() : key_hex(ledger);
    if (const auto run = last_recorded_run(s.arena().path()); run && run->profile)
        b->profile = run->profile->id;
    return b;
}

bool valid_name(std::string_view n) {
    if (n.empty() || n.size() > 64) return false;
    const auto alpha = [](char c) { return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c == '_'; };
    if (!alpha(n[0])) return false;
    return std::all_of(n.begin(), n.end(), [&](char c) { return alpha(c) || (c >= '0' && c <= '9'); });
}

std::string key_hex(uint64_t k) {
    static const char* hex = "0123456789abcdef";
    std::string out(16, '0');
    for (int i = 15; i >= 0; --i, k >>= 4) out[static_cast<std::size_t>(i)] = hex[k & 0xF];
    return out;
}

std::optional<std::pair<EntityId, EntityId>> parse_pair(std::string_view s) {
    const auto dash = s.find('-');
    if (dash == std::string_view::npos || dash == 0 || dash + 1 == s.size()) return std::nullopt;
    const auto num = [](std::string_view t) -> std::optional<EntityId> {
        if (t.empty() || t.size() > 19) return std::nullopt;
        EntityId v = 0;
        for (const char c : t) {
            if (c < '0' || c > '9') return std::nullopt;
            v = v * 10 + static_cast<EntityId>(c - '0');
        }
        return v;
    };
    const auto a = num(s.substr(0, dash)), b = num(s.substr(dash + 1));
    if (!a || !b || *a == *b) return std::nullopt;
    return std::pair{*a, *b};
}

}  // namespace

// ---- Experiment -----------------------------------------------------------------

Experiment::Experiment(const ArenaSession& session) : session_(session), base_(pin(session)) {
    auto b = std::make_unique<Branch>();
    b->name = std::string(kBaseBranch);
    b->base = base_;
    b->created_at = base_->pinned_at;
    branches_.emplace(b->name, std::move(b));
    active_ = std::string(kBaseBranch);
}

Experiment::~Experiment() = default;

const std::string& Experiment::baseline_head() const noexcept { return base_->head; }

const Experiment::Branch* Experiment::find(std::string_view name) const {
    const auto it = branches_.find(name);
    return it == branches_.end() ? nullptr : it->second.get();
}

Experiment::Branch* Experiment::find(std::string_view name) {
    const auto it = branches_.find(name);
    return it == branches_.end() ? nullptr : it->second.get();
}

std::vector<BranchInfo> Experiment::branches() const {
    std::vector<BranchInfo> out;
    for (const auto& [name, b] : branches_) {
        const auto v = view_of(*b);
        out.push_back(BranchInfo{.name = name, .parent = b->parent, .parent_head = b->parent_head,
                                 .head = v->head, .operations = view_ops(*b).size(),
                                 .redo = b->ops.size() - b->head, .overlay = v->overlay.size(),
                                 .masked_rows = v->masked.size(), .active = name == active_,
                                 .stale = b->base != base_});
    }
    return out;
}

BranchResult<std::string> Experiment::head(std::string_view name) const {
    const Branch* b = find(name);
    if (!b) return std::unexpected(err("unknown_branch", "no branch '" + std::string(name) + "'"));
    return view_of(*b)->head;
}

bool Experiment::sync() {
    if (projection_digest(session_) == base_->projection) return false;
    base_ = pin(session_);
    // The base branch follows the new pin; forks keep theirs.
    Branch* b = find(kBaseBranch);
    b->base = base_;
    b->cache.reset();
    b->events.push_back({.kind = "sync", .op_id = {}, .op = {}, .head = base_->head,
                         .at = utc_now(), .detail = "baseline pinned at generation " +
                                                    std::to_string(base_->generation)});
    return true;
}

BranchResult<std::string> Experiment::fork(std::string_view name, std::string_view from) {
    if (name == kBaseBranch)
        return std::unexpected(err("invalid_name", "'base' is reserved for the baseline"));
    if (!valid_name(name))
        return std::unexpected(err("invalid_name", "a branch name is a letter or _ followed by "
                                                   "letters, digits or _, at most 64"));
    if (find(name)) return std::unexpected(err("branch_exists", "branch '" + std::string(name) +
                                                                "' exists; DISCARD it first"));
    const Branch* parent = find(from);
    if (!parent) return std::unexpected(err("unknown_branch", "no branch '" + std::string(from) + "'"));
    auto b = std::make_unique<Branch>();
    b->name = std::string(name);
    b->parent = parent->name;
    b->parent_head = view_of(*parent)->head;
    b->base = parent->base;
    for (const auto* op : view_ops(*parent)) b->inherited.push_back(*op);
    b->ancestors = parent->ancestors;
    b->ancestors.emplace_back(parent->name, b->parent_head);
    b->created_at = utc_now();
    b->events.push_back({.kind = "fork", .op_id = {}, .op = {}, .head = b->parent_head,
                         .at = b->created_at, .detail = "from " + parent->name});
    const std::string h = b->parent_head;
    branches_.emplace(b->name, std::move(b));
    return h;
}

BranchResult<void> Experiment::use(std::string_view name) {
    if (!find(name)) return std::unexpected(err("unknown_branch", "no branch '" + std::string(name) + "'"));
    active_ = std::string(name);
    return {};
}

BranchResult<void> Experiment::discard(std::string_view name) {
    if (name == kBaseBranch)
        return std::unexpected(err("immutable_baseline", "the baseline cannot be discarded"));
    const auto it = branches_.find(name);
    if (it == branches_.end())
        return std::unexpected(err("unknown_branch", "no branch '" + std::string(name) + "'"));
    branches_.erase(it);
    if (active_ == name) active_ = std::string(kBaseBranch);
    return {};
}

BranchResult<Experiment::Branch*> Experiment::writable_active() {
    if (active_ == kBaseBranch)
        return std::unexpected(err("immutable_baseline",
                                   "the baseline is read-only; FORK a branch and USE it"));
    Branch* b = find(active_);
    if (b->base != base_)
        return std::unexpected(err("stale_parent",
                                   "branch '" + b->name + "' was forked from baseline " +
                                       b->base->head.substr(0, 16) +
                                       "; the committed evidence is now " +
                                       base_->head.substr(0, 16) + ": fork again from base"));
    return b;
}

BranchResult<const Experiment::OpRecord*> Experiment::retried(std::string_view op_id,
                                                              std::string_view request) const {
    if (op_id.empty()) return nullptr;
    const auto it = op_ids_.find(std::string(op_id));
    if (it == op_ids_.end()) return nullptr;
    if (it->second.branch != active_ || it->second.request != request)
        return std::unexpected(err("op_conflict", "operation id " + std::string(op_id) +
                                                      " was used for another operation; "
                                                      "nothing changed"));
    return &it->second;
}

void Experiment::commit(Branch& b, BranchOp op) {
    op.digest = op_digest(*b.base, op);
    if (op.at.empty()) op.at = utc_now();
    if (b.head < b.ops.size()) {
        b.events.push_back({.kind = "diverge", .op_id = {}, .op = {}, .head = view_of(b)->head,
                            .at = op.at,
                            .detail = std::to_string(b.ops.size() - b.head) +
                                      " undone operation(s) can no longer be redone"});
        b.ops.resize(b.head);
    }
    const std::string kind = op.kind == BranchOp::Kind::Apply ? "apply" : "exclude";
    const std::string id = op.op_id, digest = op.digest, at = op.at;
    b.ops.push_back(std::move(op));
    b.head = b.ops.size();
    b.events.push_back({.kind = kind, .op_id = id, .op = digest, .head = view_of(b)->head,
                        .at = at, .detail = {}});
}

// ---- Apply -------------------------------------------------------------------------

BranchResult<ApplyReport> Experiment::apply(const ProposalSet& set, const ApplyOptions& opt) {
    const std::string request = "apply:" + set.digest + ":" + std::to_string(opt.max) + ":" +
                                std::to_string(opt.budget) + ":" +
                                (opt.edge ? std::to_string(opt.edge->first) + "-" +
                                                std::to_string(opt.edge->second)
                                          : std::string());
    auto r = retried(opt.op_id, request);
    if (!r) return std::unexpected(r.error());
    if (*r && (*r)->apply) return *(*r)->apply;
    auto b = writable_active();
    if (!b) return std::unexpected(b.error());
    if (set.status != "complete")
        return std::unexpected(err("incomplete_set", "proposal set " + set.id + " is " + set.status +
                                                         "; only a complete set can be applied"));
    if (set.projection != (*b)->base->projection)
        return std::unexpected(err("parent_mismatch",
                                   "proposal set " + set.id + " scored other evidence (" +
                                       set.projection.substr(0, 16) + ") than this baseline (" +
                                       (*b)->base->projection.substr(0, 16) + ")"));
    std::vector<const Proposal*> cands;
    for (const auto& p : set.proposals) cands.push_back(&p);
    return apply_candidates(**b, cands, set.id, set.digest, opt, request);
}

BranchResult<ApplyReport> Experiment::apply_accepted(const ProposalStore& store,
                                                     const ApplyOptions& opt, std::string_view now) {
    const std::string when = now.empty() ? utc_now() : std::string(now);
    std::vector<const Proposal*> cands;
    core::FramedDigest d("aprn/accepted-overlay/1");
    for (const auto& set : store.sets())
        for (const auto& p : set.proposals)
            if (store.grants(p, when) & kGrantNavigate) {  // ID-03: APPLY accepted applies navigation grants
                cands.push_back(&p);
                d.bytes(p.id).u64(p.revision);
            }
    const std::string digest = core::to_hex(d.finish());
    const std::string request = "apply:accepted:" + digest + ":" + std::to_string(opt.max) + ":" +
                                std::to_string(opt.budget) + ":" +
                                (opt.edge ? std::to_string(opt.edge->first) + "-" +
                                                std::to_string(opt.edge->second)
                                          : std::string());
    auto r = retried(opt.op_id, request);
    if (!r) return std::unexpected(r.error());
    if (*r && (*r)->apply) return *(*r)->apply;
    auto b = writable_active();
    if (!b) return std::unexpected(b.error());
    // Highest score first, as a proposal set ranks.
    std::stable_sort(cands.begin(), cands.end(),
                     [](const Proposal* x, const Proposal* y) { return x->score > y->score; });
    return apply_candidates(**b, cands, "accepted", digest, opt, request);
}

BranchResult<ApplyReport> Experiment::apply_candidates(Branch& b,
                                                       const std::vector<const Proposal*>& cands,
                                                       std::string source, std::string source_digest,
                                                       const ApplyOptions& opt, std::string request) {
    const Baseline& base = *b.base;
    const auto view = view_of(b);
    core::Graph g = *view->graph;
    const OverlayBudget budget = overlay_budget(*base.graph, opt.budget);
    std::unordered_map<uint32_t, uint32_t> used;
    for (const auto& [pr, l] : view->overlay) {
        ++used[pr.first];
        ++used[pr.second];
    }
    uint64_t total = view->overlay.size();
    std::set<std::pair<uint32_t, uint32_t>> taken;
    for (const auto& [pr, l] : view->overlay) taken.insert(pr);

    ApplyReport rep;
    rep.branch = b.name;
    rep.budget = budget.global;
    BranchOp op;
    op.kind = BranchOp::Kind::Apply;
    op.op_id = opt.op_id;
    op.source = std::move(source);
    op.source_digest = std::move(source_digest);
    op.max = opt.max;
    op.budget = opt.budget;
    bool matched = false;
    for (const Proposal* p : cands) {
        if (opt.edge) {
            const auto [x, y] = *opt.edge;
            if (!((p->a.entity == x && p->b.entity == y) || (p->a.entity == y && p->b.entity == x)))
                continue;
            matched = true;
        }
        if (op.added.size() >= opt.max) {
            ++rep.not_examined;
            continue;
        }
        const auto skip = [&](std::string why) { rep.skipped.push_back({p->id, std::move(why)}); };
        const auto na = base.node_of.find(p->a.entity), nb = base.node_of.find(p->b.entity);
        const auto ia = base.inc.find(p->a.entity), ib = base.inc.find(p->b.entity);
        if (na == base.node_of.end() || nb == base.node_of.end() || ia->second != p->a.inc ||
            ib->second != p->b.inc) {
            skip("an endpoint is not in this baseline");
            continue;
        }
        const uint32_t u = na->second, v = nb->second;
        if (view->masked.count(u) || view->masked.count(v)) {
            skip("an endpoint is masked in this view");
            continue;
        }
        if (taken.count(pair_of(u, v))) {
            skip("already applied in this view");
            continue;
        }
        if (evidence_between(g, u, v)) {
            skip("the pair is already related by evidence in this view");
            continue;
        }
        if (auto why = witness_problem(base, g, view->masked, p->witnesses); !why.empty()) {
            skip(why);
            continue;
        }
        if (total >= budget.global) {
            skip("global budget " + std::to_string(budget.global) + " reached");
            continue;
        }
        bool capped = false;
        for (const uint32_t n : {u, v}) {
            const uint32_t cap = overlay_node_cap(base.evidence_degree[n]);
            if (used[n] >= cap) {
                skip("row " + std::to_string(base.graph->node_entity(n)) + " at its cap " +
                     std::to_string(cap));
                capped = true;
                break;
            }
        }
        if (capped) continue;
        op.added.push_back(OverlayLink{.u = u, .v = v, .a = p->a, .b = p->b, .proposal = p->id,
                                       .score = p->score, .witnesses = p->witnesses,
                                       .roots = p->roots});
        rep.accepted.push_back(p->id);
        taken.insert(pair_of(u, v));
        ++used[u];
        ++used[v];
        ++total;
    }
    if (opt.edge && !matched)
        return std::unexpected(err("invalid_target", "no proposal for the pair " +
                                                         std::to_string(opt.edge->first) + "-" +
                                                         std::to_string(opt.edge->second)));
    rep.overlay = total;
    if (op.added.empty()) {
        rep.noop = true;
        rep.head = view->head;
        return rep;
    }
    commit(b, std::move(op));
    rep.head = view_of(b)->head;
    if (!opt.op_id.empty())
        op_ids_[opt.op_id] = OpRecord{.branch = b.name, .request = request, .apply = rep, .exclude = {}};
    return rep;
}

// ---- Exclude -------------------------------------------------------------------------

BranchResult<ExcludeReport> Experiment::exclude(ExcludeKind kind, std::string_view target,
                                                const ExcludeOptions& opt) {
    const std::string request = std::string("exclude:") + exclude_kind_name(kind) + ":" +
                                exclude_mode_name(opt.mode) + ":" + std::string(target) + ":" +
                                std::to_string(opt.max_work);
    auto r = retried(opt.op_id, request);
    if (!r) return std::unexpected(r.error());
    if (*r && (*r)->exclude) return *(*r)->exclude;
    auto bw = writable_active();
    if (!bw) return std::unexpected(bw.error());
    Branch& b = **bw;
    const Baseline& base = *b.base;
    if (opt.mode == ExcludeMode::Recompute && kind == ExcludeKind::Edge)
        return std::unexpected(err("invalid_option", "mode=recompute applies to a passage or a "
                                                     "family; an edge is only masked"));
    const auto view = view_of(b);
    core::Graph g = *view->graph;
    std::set<uint32_t> masked = view->masked;
    auto overlay = view->overlay;

    BranchOp op;
    op.kind = BranchOp::Kind::Exclude;
    op.op_id = opt.op_id;
    op.exclude_kind = kind;
    op.mode = opt.mode;
    op.target = std::string(target);
    ExcludeReport rep;
    rep.branch = b.name;

    const auto hide_overlay = [&](std::pair<uint32_t, uint32_t> pr, std::string missing) {
        const auto it = overlay.find(pr);
        if (it == overlay.end()) return;
        remove_overlay_arcs(g, pr.first, pr.second);
        op.overlay_hidden.push_back(it->second.proposal);
        rep.overlay_hidden.push_back({it->second.proposal, std::move(missing)});
        overlay.erase(it);
    };
    const auto remove_arc = [&](const ViewRelation& a) {
        if (a.type == core::EdgeType::Hallucinated && overlay.count(pair_of(a.u, a.v))) return;
        if (g.remove_relation(a.u, a.v, a.type)) {
            op.removed.push_back(a);
            ++rep.relations_masked;
        }
    };

    std::vector<uint32_t> rows;
    if (kind == ExcludeKind::Edge) {
        std::vector<ViewRelation> arcs;
        std::string label;
        if (const auto pr = parse_pair(target)) {
            const auto na = base.node_of.find(pr->first), nb = base.node_of.find(pr->second);
            if (na == base.node_of.end() || nb == base.node_of.end())
                return std::unexpected(err("invalid_target", "edge " + std::string(target) +
                                                                 " names a row not in this baseline"));
            for (const auto& [x, y] : {std::pair{na->second, nb->second}, std::pair{nb->second, na->second}})
                for (const auto& a : arcs_of(g, x))
                    if (a.v == y) arcs.push_back(a);
            if (overlay.count(pair_of(na->second, nb->second)))
                hide_overlay(pair_of(na->second, nb->second), "the edge itself is excluded");
        } else if (target.size() == 16 &&
                   std::all_of(target.begin(), target.end(),
                               [](char c) { return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'); })) {
            for (uint32_t u = 0; u < g.num_nodes(); ++u) {
                for (const auto& a : arcs_of(g, u)) {
                    const bool sym = has_arc(g, a.v, u, a.type);
                    const EntityId ea = g.node_entity(u), eb = g.node_entity(a.v);
                    if (key_hex(core::relation_key(ea, eb, a.type, sym, true)) != target) continue;
                    if (a.type == core::EdgeType::Hallucinated && overlay.count(pair_of(u, a.v)))
                        hide_overlay(pair_of(u, a.v), "the edge itself is excluded");
                    else
                        arcs.push_back(a);
                }
            }
            if (arcs.empty() && rep.overlay_hidden.empty())
                return std::unexpected(err("invalid_target", "no relation with key " +
                                                                 std::string(target) + " in this view"));
        } else {
            return std::unexpected(err("invalid_target", "an edge is A-B (entity ids) or a 16-hex "
                                                         "relation key"));
        }
        for (const auto& a : arcs) remove_arc(a);
    } else {
        std::vector<EntityId> ents;
        if (kind == ExcludeKind::Passage) {
            if (const auto it = base.passage.find(std::string(target)); it != base.passage.end()) {
                ents.push_back(it->second);
            } else {
                EntityId e = 0;
                bool numeric = !target.empty() && target.size() <= 19;
                for (const char c : target) {
                    if (c < '0' || c > '9') {
                        numeric = false;
                        break;
                    }
                    e = e * 10 + static_cast<EntityId>(c - '0');
                }
                if (!numeric || !base.node_of.count(e))
                    return std::unexpected(err("invalid_target",
                                               "a passage is an entity id or a lineage passage "
                                               "key of a row in this baseline"));
                ents.push_back(e);
            }
        } else {
            for (const auto& [e, f] : base.families.family)
                if (f == target && base.node_of.count(e)) ents.push_back(e);
            if (ents.empty())
                return std::unexpected(err("invalid_target", "no row of this baseline belongs to "
                                                             "family " + std::string(target)));
            std::sort(ents.begin(), ents.end());
        }
        for (const auto e : ents) {
            const uint32_t n = base.node_of.at(e);
            if (masked.insert(n).second) {
                rows.push_back(n);
                op.rows_masked.push_back(n);
                rep.rows_masked.push_back(e);
            }
        }
        for (const auto n : rows) {
            for (const auto& a : arcs_of(g, n)) {
                if (a.type == core::EdgeType::Hallucinated && overlay.count(pair_of(a.u, a.v)))
                    hide_overlay(pair_of(a.u, a.v),
                                 "endpoint " + std::to_string(base.graph->node_entity(n)) + " is masked");
                remove_arc(a);
            }
            for (uint32_t u = 0; u < g.num_nodes(); ++u)  // arcs into n, reverse ones included
                for (const auto& a : arcs_of(g, u))
                    if (a.v == n) remove_arc(a);
        }
    }

    // Dependent evidence: overlay links whose every witness path broke.
    std::vector<std::pair<std::pair<uint32_t, uint32_t>, std::string>> broken;
    for (const auto& [pr, l] : overlay)
        if (auto why = witness_problem(base, g, masked, l.witnesses); !why.empty())
            broken.push_back({pr, "missing root: " + why});
    for (auto& [pr, why] : broken) hide_overlay(pr, std::move(why));

    // Recompute: re-derive the neighbourhood of rows that lost a k-NN relation.
    if (opt.mode == ExcludeMode::Recompute && !rows.empty()) {
        std::set<uint32_t> affected;
        for (const auto& a : op.removed)
            if (a.type == core::EdgeType::HNSW) {
                if (!masked.count(a.u)) affected.insert(a.u);
                if (!masked.count(a.v)) affected.insert(a.v);
            }
        const auto& index = session_.hnsw();
        const uint64_t per = index.node_count();
        rep.declared_cost = affected.size() * per;
        if (opt.max_work != 0 && rep.declared_cost > opt.max_work)
            return std::unexpected(err("limit", "recompute would take " +
                                                    std::to_string(rep.declared_cost) +
                                                    " distance evaluations, above max_work=" +
                                                    std::to_string(opt.max_work) + "; nothing changed"));
        const uint32_t k = base.graph_k;
        op.graph_k = k;
        for (const uint32_t x : affected) {
            const EntityId ex = base.graph->node_entity(x);
            const float* vec = index.vector_of(ex);
            if (!vec) continue;
            const auto hits = index.exact_search(vec, k + masked.size() + 1);
            op.distance_evaluations += per;
            uint32_t kept = 0;
            for (const auto& h : hits) {
                if (kept >= k) break;
                const auto it = base.node_of.find(h.entity_id);
                if (it == base.node_of.end() || masked.count(it->second)) continue;
                ++kept;  // the row itself is one of k, as at ingestion
                const uint32_t t = it->second;
                if (t == x || has_arc(g, x, t, core::EdgeType::HNSW)) continue;
                const float len = index.analysis_length(vec, h.entity_id, h.distance);
                const ViewRelation rel{.u = x, .v = t, .type = core::EdgeType::HNSW,
                                       .weight = 1.0f / (1.0f + len), .length = len,
                                       .symmetric = true};
                g.add_edge(x, t, rel.weight, rel.length, rel.type);
                op.recomputed.push_back(rel);
            }
        }
        rep.relations_recomputed = op.recomputed.size();
    }

    if (op.rows_masked.empty() && op.removed.empty() && op.overlay_hidden.empty() &&
        op.recomputed.empty()) {
        rep.noop = true;
        rep.head = view->head;
        return rep;
    }
    commit(b, std::move(op));
    rep.head = view_of(b)->head;
    if (!opt.op_id.empty())
        op_ids_[opt.op_id] = OpRecord{.branch = b.name, .request = request, .apply = {}, .exclude = rep};
    return rep;
}

// ---- Undo / redo ------------------------------------------------------------------------

BranchResult<std::string> Experiment::undo() {
    auto bw = writable_active();
    if (!bw) return std::unexpected(bw.error());
    Branch& b = **bw;
    if (b.head == 0)
        return std::unexpected(err("nothing_to_undo", b.inherited.empty()
                                                          ? "branch '" + b.name + "' has no operation"
                                                          : "branch '" + b.name +
                                                                "' is at its fork point; the "
                                                                "parent's operations are not its own"));
    --b.head;
    const std::string h = view_of(b)->head;
    b.events.push_back({.kind = "undo", .op_id = {}, .op = b.ops[b.head].digest, .head = h,
                        .at = utc_now(), .detail = {}});
    return h;
}

BranchResult<std::string> Experiment::redo() {
    auto bw = writable_active();
    if (!bw) return std::unexpected(bw.error());
    Branch& b = **bw;
    if (b.head >= b.ops.size())
        return std::unexpected(err("nothing_to_redo", "branch '" + b.name + "' has nothing to redo"));
    ++b.head;
    const std::string h = view_of(b)->head;
    b.events.push_back({.kind = "redo", .op_id = {}, .op = b.ops[b.head - 1].digest, .head = h,
                        .at = utc_now(), .detail = {}});
    return h;
}

// ---- Views ---------------------------------------------------------------------------------

BranchResult<std::shared_ptr<const core::Graph>> Experiment::view(std::string_view name,
                                                                  bool baseline_only) const {
    const Branch* b = find(name);
    if (!b) return std::unexpected(err("unknown_branch", "no branch '" + std::string(name) + "'"));
    if (baseline_only) return b->base->graph;
    return view_of(*b)->graph;
}

BranchResult<std::vector<EntityId>> Experiment::masked(std::string_view name) const {
    const Branch* b = find(name);
    if (!b) return std::unexpected(err("unknown_branch", "no branch '" + std::string(name) + "'"));
    std::vector<EntityId> out;
    for (const auto n : view_of(*b)->masked) out.push_back(b->base->graph->node_entity(n));
    std::sort(out.begin(), out.end());
    return out;
}

BranchResult<std::vector<BranchOp>> Experiment::operations(std::string_view name) const {
    const Branch* b = find(name);
    if (!b) return std::unexpected(err("unknown_branch", "no branch '" + std::string(name) + "'"));
    std::vector<BranchOp> out;
    for (const auto* op : view_ops(*b)) out.push_back(*op);
    return out;
}

// ---- Compare --------------------------------------------------------------------------------

namespace {

struct Rel {
    EntityId a, b;
    core::EdgeType type;
    bool symmetric;
    bool overlay;
    auto key() const { return std::tuple{a, b, static_cast<uint8_t>(type), symmetric, overlay}; }
    bool operator<(const Rel& o) const { return key() < o.key(); }
};

std::set<Rel> relations(const core::Graph& g,
                        const std::map<std::pair<uint32_t, uint32_t>, OverlayLink>& overlay) {
    std::set<Rel> out;
    for (uint32_t u = 0; u < g.num_nodes(); ++u) {
        for (const auto& a : arcs_of(g, u)) {
            const bool sym = has_arc(g, a.v, u, a.type);
            if (sym && a.v < u) continue;  // one logical relation per symmetric pair
            const bool ov = a.type == core::EdgeType::Hallucinated && overlay.count(pair_of(u, a.v));
            out.insert(Rel{g.node_entity(u), g.node_entity(a.v), a.type, sym, ov});
        }
    }
    return out;
}

std::string type_name(core::EdgeType t) {
    switch (t) {
        case core::EdgeType::Original:     return "Original";
        case core::EdgeType::HNSW:         return "HNSW";
        case core::EdgeType::Hallucinated: return "Hallucinated";
        case core::EdgeType::Physarum:     return "Physarum";
        case core::EdgeType::Manual:       return "Manual";
    }
    return "Original";
}

RelationDelta delta(const Rel& r) {
    return RelationDelta{.a = r.a, .b = r.b, .type = r.type, .symmetric = r.symmetric,
                         .disposition = r.overlay ? "overlay" : "evidence",
                         .key = key_hex(core::relation_key(r.a, r.b, r.type, r.symmetric, true))};
}

}  // namespace

BranchResult<CompareReport> Experiment::compare(std::string_view left, std::string_view right,
                                                const CompareOptions& opt) const {
    const Branch* l = find(left);
    const Branch* r = find(right);
    if (!l) return std::unexpected(err("unknown_branch", "no branch '" + std::string(left) + "'"));
    if (!r) return std::unexpected(err("unknown_branch", "no branch '" + std::string(right) + "'"));
    if ((opt.paths || opt.coverage) && !opt.reference)
        return std::unexpected(err("invalid_option", "paths and coverage need a reference pair"));
    const auto lv = view_of(*l), rv = view_of(*r);
    CompareReport rep;
    rep.left = l->name;
    rep.right = r->name;
    rep.left_head = lv->head;
    rep.right_head = rv->head;
    rep.same_baseline = l->base == r->base;
    if (!rep.same_baseline) {
        rep.conditional = true;
        rep.conditional_reason = "the branches were forked from different baselines";
    }
    // PRD-02: the inputs that differ, before any delta.
    {
        const auto lops = view_ops(*l), rops = view_ops(*r);
        const auto list = [&](const Branch& b, const std::vector<const BranchOp*>& mine,
                              const std::vector<const BranchOp*>& theirs, bool left_side) {
            if (!rep.same_baseline) {
                ChangedInput c;
                c.left = left_side;
                c.input = "baseline";
                c.head = b.base->head;
                c.generation = b.base->generation;
                c.profile = b.base->profile;
                rep.changes.push_back(std::move(c));
            }
            std::map<std::string, std::size_t> other;
            for (const auto* op : theirs) ++other[op->digest];
            for (const auto* op : mine) {
                if (auto it = other.find(op->digest); it != other.end() && it->second > 0) {
                    --it->second;
                    continue;
                }
                ChangedInput c;
                c.left = left_side;
                c.input = "operation";
                c.op = op->kind == BranchOp::Kind::Apply ? "apply" : "exclude";
                c.op_id = op->op_id;
                c.digest = op->digest;
                c.target = op->kind == BranchOp::Kind::Apply
                    ? op->source
                    : std::string(exclude_kind_name(op->exclude_kind)) + " " + op->target;
                rep.changes.push_back(std::move(c));
            }
        };
        list(*l, lops, rops, true);
        list(*r, rops, lops, false);
    }
    if (opt.edges) {
        const auto ls = relations(*lv->graph, lv->overlay), rs = relations(*rv->graph, rv->overlay);
        for (const auto& x : rs)
            if (!ls.count(x)) rep.added.push_back(delta(x));
        for (const auto& x : ls)
            if (!rs.count(x)) rep.removed.push_back(delta(x));
        for (const auto& x : ls) ++rep.left_counts[type_name(x.type) + (x.overlay ? "/overlay" : "/evidence")];
        for (const auto& x : rs) ++rep.right_counts[type_name(x.type) + (x.overlay ? "/overlay" : "/evidence")];
    }
    if (opt.paths || opt.coverage) {
        const auto side = [&](const Branch& b, const Branch::View& v) -> PathSide {
            PathSide ps;
            const Baseline& base = *b.base;
            const auto su = base.node_of.find(opt.reference->first);
            const auto sv = base.node_of.find(opt.reference->second);
            if (su == base.node_of.end() || sv == base.node_of.end()) {
                ps.status = "invalid_input";
                return ps;
            }
            RouteConfig cfg = opt.route;
            cfg.mode = RouteMode::Shortest;
            const auto res = find_routes(*v.graph, su->second, sv->second, cfg);
            ps.status = path_status_name(res.status);
            if (res.routes.empty()) return ps;
            const Route& route = res.routes.front();
            ps.cost = route.cost;
            ps.hops = route.hops;
            std::set<std::string> fams, inferred;
            for (const auto n : route.nodes) {
                const EntityId e = base.graph->node_entity(n);
                ps.rows.push_back(e);
                if (const auto f = base.families.of(e)) fams.insert(*f);
                else ++ps.unknown_rows;
            }
            for (const auto& st : route.steps) {
                const auto it = v.overlay.find(pair_of(st.source, st.target));
                if (st.type == core::EdgeType::Hallucinated && it != v.overlay.end()) {
                    ++ps.overlay_steps;
                    for (const auto& root : it->second.roots) inferred.insert(root);
                }
            }
            ps.families.assign(fams.begin(), fams.end());
            ps.inferred_roots.assign(inferred.begin(), inferred.end());
            return ps;
        };
        rep.left_path = side(*l, *lv);
        rep.right_path = side(*r, *rv);
        rep.path_changed = rep.left_path->rows != rep.right_path->rows ||
                           rep.left_path->status != rep.right_path->status;
        for (const auto* p : {&*rep.left_path, &*rep.right_path}) {
            if (p->status == "limit" || p->status == "stopped") {
                rep.conditional = true;
                rep.conditional_reason = "a route search stopped at a limit";
            }
        }
    }
    return rep;
}

// ---- Record -----------------------------------------------------------------------------------

BranchResult<std::string> Experiment::record_json(std::string_view name) const {
    const Branch* b = find(name);
    if (!b) return std::unexpected(err("unknown_branch", "no branch '" + std::string(name) + "'"));
    const Baseline& base = *b->base;
    const auto v = view_of(*b);
    util::JsonWriter w;
    w.begin_object();
    w.key("format");  w.value(kExperimentFormat);
    w.key("replay");  w.value(kExperimentReplay);
    w.key("branch");  w.value(b->name);
    w.key("head");    w.value(v->head);
    w.key("complete"); w.value(true);
    w.key("baseline");
    w.begin_object();
    w.key("arena");      w.value(base.arena_id);
    w.key("projection"); w.value(base.projection);
    w.key("generation"); w.value(base.generation);
    w.key("head");       w.value(base.head);
    w.key("lineage");    w.value(base.lineage_digest);
    w.key("profile");    w.value(base.profile);
    w.key("graph_k");    w.value(base.graph_k);
    w.key("pinned_at");  w.value(base.pinned_at);
    w.key("current");    w.value(b->base == base_);
    w.end_object();
    w.key("eligibility");
    w.begin_object();
    w.key("apply");   w.value("complete proposal set scored on this baseline, or accepted proposals; "
                              "witness path whole in the view; EVO-02 budget of the baseline");
    w.key("overlay"); w.value("type Hallucinated, weight 1, length 0.5");
    w.key("algorithms");
    w.begin_object();
    w.key("apply");     w.value("aprn/branch-apply/1");
    w.key("mask");      w.value("aprn/branch-mask/1");
    w.key("recompute"); w.value("aprn/branch-recompute/exact-knn/1");
    w.end_object();
    w.end_object();
    // Genealogy, root first.
    w.key("genealogy");
    w.begin_array();
    for (const auto& [anc, at_head] : b->ancestors) {
        w.begin_object();
        w.key("branch"); w.value(anc);
        w.key("forked_at_head"); w.value(at_head);
        w.end_object();
    }
    w.begin_object();
    w.key("branch"); w.value(b->name);
    w.key("created_at"); w.value(b->created_at);
    w.end_object();
    w.end_array();
    const auto write_rel = [&](const ViewRelation& r) {
        w.begin_object();
        w.key("a"); w.value(static_cast<uint64_t>(base.graph->node_entity(r.u)));
        w.key("b"); w.value(static_cast<uint64_t>(base.graph->node_entity(r.v)));
        w.key("type"); w.value(type_name(r.type));
        w.key("symmetric"); w.value(r.symmetric);
        w.key("weight"); w.value(static_cast<double>(r.weight));
        w.key("length"); w.value(static_cast<double>(r.length));
        w.end_object();
    };
    w.key("operations");
    w.begin_array();
    const auto ops = view_ops(*b);
    for (std::size_t i = 0; i < ops.size(); ++i) {
        const BranchOp& op = *ops[i];
        w.begin_object();
        w.key("kind");      w.value(op.kind == BranchOp::Kind::Apply ? "apply" : "exclude");
        w.key("inherited"); w.value(i < b->inherited.size());
        w.key("op_id");     w.value(op.op_id);
        w.key("digest");    w.value(op.digest);
        w.key("at");        w.value(op.at);
        if (op.kind == BranchOp::Kind::Apply) {
            w.key("source");        w.value(op.source);
            w.key("source_digest"); w.value(op.source_digest);
            w.key("max");           w.value(op.max);
            w.key("budget");        w.value(op.budget);
            w.key("added");
            w.begin_array();
            for (const auto& l : op.added) {
                w.begin_object();
                w.key("proposal"); w.value(l.proposal);
                w.key("a"); w.value(static_cast<uint64_t>(l.a.entity));
                w.key("b"); w.value(static_cast<uint64_t>(l.b.entity));
                w.key("a_inc"); w.value(static_cast<uint64_t>(l.a.inc));
                w.key("b_inc"); w.value(static_cast<uint64_t>(l.b.inc));
                w.key("score"); w.value(l.score);
                w.key("witnesses");
                w.begin_array();
                for (const auto& path : l.witnesses) {
                    w.begin_array();
                    for (const auto& r : path) {
                        w.begin_object();
                        w.key("entity"); w.value(static_cast<uint64_t>(r.entity));
                        w.key("inc"); w.value(static_cast<uint64_t>(r.inc));
                        w.end_object();
                    }
                    w.end_array();
                }
                w.end_array();
                w.key("roots");
                w.begin_array();
                for (const auto& root : l.roots) w.value(root);
                w.end_array();
                w.end_object();
            }
            w.end_array();
        } else {
            w.key("target_kind"); w.value(exclude_kind_name(op.exclude_kind));
            w.key("mode");        w.value(exclude_mode_name(op.mode));
            w.key("target");      w.value(op.target);
            w.key("rows_masked");
            w.begin_array();
            for (const auto n : op.rows_masked) w.value(static_cast<uint64_t>(base.graph->node_entity(n)));
            w.end_array();
            w.key("removed");
            w.begin_array();
            for (const auto& r : op.removed) write_rel(r);
            w.end_array();
            w.key("overlay_hidden");
            w.begin_array();
            for (const auto& h : op.overlay_hidden) w.value(h);
            w.end_array();
            w.key("recomputed");
            w.begin_array();
            for (const auto& r : op.recomputed) write_rel(r);
            w.end_array();
            w.key("graph_k"); w.value(op.graph_k);
            w.key("distance_evaluations"); w.value(op.distance_evaluations);
        }
        w.end_object();
    }
    w.end_array();
    w.key("redo_available"); w.value(static_cast<uint64_t>(b->ops.size() - b->head));
    w.key("events");
    w.begin_array();
    for (const auto& e : b->events) {
        w.begin_object();
        w.key("kind");   w.value(e.kind);
        w.key("op_id");  w.value(e.op_id);
        w.key("op");     w.value(e.op);
        w.key("head");   w.value(e.head);
        w.key("at");     w.value(e.at);
        w.key("detail"); w.value(e.detail);
        w.end_object();
    }
    w.end_array();
    w.end_object();
    return w.take();
}

BranchResult<SaveReport> Experiment::save(std::string_view name,
                                          const std::filesystem::path& path) const {
    auto json = record_json(name);
    if (!json) return std::unexpected(json.error());
    const std::string text = *json + "\n";
    // An experiment record is immutable: never overwrite.
    const int fd = ::open(path.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, 0644);
    if (fd < 0) {
        if (errno == EEXIST)
            return std::unexpected(err("destination_exists", path.string() + " exists; an "
                                                             "experiment record is never overwritten"));
        return std::unexpected(err("io", "cannot create " + path.string() + ": " + std::strerror(errno)));
    }
    std::size_t off = 0;
    while (off < text.size()) {
        const ssize_t n = ::write(fd, text.data() + off, text.size() - off);
        if (n < 0) {
            if (errno == EINTR) continue;
            const std::string why = std::strerror(errno);
            ::close(fd);
            std::error_code ec;
            std::filesystem::remove(path, ec);
            return std::unexpected(err("io", "cannot write " + path.string() + ": " + why));
        }
        off += static_cast<std::size_t>(n);
    }
    const bool synced = ::fsync(fd) == 0;
    ::close(fd);
    if (!synced) {
        std::error_code ec;
        std::filesystem::remove(path, ec);
        return std::unexpected(err("io", "cannot sync " + path.string()));
    }
    return SaveReport{.path = path, .digest = core::to_hex(core::Sha256::of(text)),
                      .head = *head(name)};
}


// ---- Durable experiments (S3) ------------------------------------------------------

namespace {

std::optional<core::EdgeType> parse_edge_type(std::string_view n) {
    for (const auto t : {core::EdgeType::Original, core::EdgeType::HNSW, core::EdgeType::Hallucinated,
                         core::EdgeType::Physarum, core::EdgeType::Manual})
        if (type_name(t) == n) return t;
    return std::nullopt;
}

}  // namespace

std::expected<ExperimentFile, BranchError> read_experiment(const std::filesystem::path& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) return std::unexpected(err("io", "cannot read " + path.string()));
    ExperimentFile f;
    f.text.assign(std::istreambuf_iterator<char>(in), {});
    f.digest = core::to_hex(core::Sha256::of(f.text));
    try {
        const auto v = confy::Value::parse(f.text);
        if (!v.is_object() || v.value("format", std::string()) != kExperimentFormat)
            return std::unexpected(err("invalid_record", path.string() + " is not an " +
                                                         std::string(kExperimentFormat) + " record"));
        f.branch = v.at("branch").get<std::string>();
        f.head = v.at("head").get<std::string>();
        const auto& b = v.at("baseline");
        f.baseline_head = b.at("head").get<std::string>();
        f.arena = b.value("arena", std::string());
        f.projection = b.value("projection", std::string());
        f.generation = b.value("generation", uint64_t{0});
        f.lineage = b.value("lineage", std::string());
        f.profile = b.value("profile", std::string());
        f.operations = v.at("operations").size();
        f.replayable = v.value("replay", std::string()) == kExperimentReplay;
    } catch (const std::exception& ex) {
        return std::unexpected(err("invalid_record", path.string() + " is not a readable record: " + ex.what()));
    }
    return f;
}

BranchResult<std::vector<SourceWitness>> Experiment::witnesses(std::string_view name) const {
    const Branch* b = find(name);
    if (!b) return std::unexpected(err("unknown_branch", "no branch '" + std::string(name) + "'"));
    const Baseline& base = *b->base;
    std::map<EntityId, std::set<std::string>> roles;
    const auto node_entity = [&](uint32_t n) { return base.graph->node_entity(n); };
    for (const auto* op : view_ops(*b)) {
        for (const auto& l : op->added) {
            roles[l.a.entity].insert("linked");
            roles[l.b.entity].insert("linked");
            for (const auto& path : l.witnesses)
                for (const auto& r : path) roles[r.entity].insert("witness");
        }
        for (const auto n : op->rows_masked) roles[node_entity(n)].insert("masked");
        for (const auto& r : op->removed) {
            roles[node_entity(r.u)].insert("unlinked");
            roles[node_entity(r.v)].insert("unlinked");
        }
        for (const auto& r : op->recomputed) {
            roles[node_entity(r.u)].insert("recomputed");
            roles[node_entity(r.v)].insert("recomputed");
        }
    }
    std::unordered_map<EntityId, std::string> key_of;
    for (const auto& [key, e] : base.passage) key_of.emplace(e, key);
    std::vector<SourceWitness> out;
    for (const auto& [e, rs] : roles) {
        SourceWitness w;
        w.entity = e;
        if (const auto it = key_of.find(e); it != key_of.end()) w.passage = it->second;
        w.roles.assign(rs.begin(), rs.end());
        out.push_back(std::move(w));
    }
    return out;
}

BranchResult<RestoreReport> Experiment::restore(std::string_view name, const ExperimentFile& record) {
    if (name == kBaseBranch)
        return std::unexpected(err("invalid_name", "'base' is reserved for the baseline"));
    if (!valid_name(name))
        return std::unexpected(err("invalid_name", "a branch name is a letter or _ followed by "
                                                   "letters, digits or _, at most 64"));
    if (find(name)) return std::unexpected(err("branch_exists", "branch '" + std::string(name) +
                                                                "' exists; DISCARD it first"));
    const Baseline& base = *base_;
    if (record.baseline_head != base.head) {
        // Name what differs: the prerequisites a replay would need.
        std::vector<std::string> missing;
        if (record.arena != base.arena_id) missing.push_back("arena " + record.arena);
        if (record.projection != base.projection) missing.push_back("projection " + record.projection);
        if (record.generation != base.generation)
            missing.push_back("generation " + std::to_string(record.generation));
        if (record.lineage != base.lineage_digest) missing.push_back("lineage " + record.lineage);
        if (record.profile != base.profile) missing.push_back("profile " + record.profile);
        std::string why = "the record was saved on baseline " + record.baseline_head + ", this session pins " +
                          base.head + "; re-execution is unavailable";
        if (!missing.empty()) {
            why += " (missing:";
            for (const auto& m : missing) why += " " + m + ";";
            why.back() = ')';
        }
        return std::unexpected(err("replay_unavailable", why));
    }
    if (!record.replayable)
        return std::unexpected(err("replay_unavailable", "the record predates the replay fields (" +
                                                             std::string(kExperimentReplay) +
                                                             "); it can be inspected, not re-executed"));
    const auto node = [&](uint64_t e, std::optional<uint64_t> inc) -> std::optional<uint32_t> {
        const auto it = base.node_of.find(static_cast<EntityId>(e));
        if (it == base.node_of.end()) return std::nullopt;
        if (inc) {
            const auto i = base.inc.find(static_cast<EntityId>(e));
            if (i == base.inc.end() || i->second != *inc) return std::nullopt;
        }
        return it->second;
    };
    const auto mismatch = [](std::string what) { return std::unexpected(err("record_mismatch", std::move(what))); };

    std::vector<BranchOp> ops;
    try {
        const auto v = confy::Value::parse(record.text);
        const auto relation = [&](const confy::Value& r, ViewRelation& out) {
            const auto u = node(r.at("a").get<uint64_t>(), std::nullopt);
            const auto w = node(r.at("b").get<uint64_t>(), std::nullopt);
            const auto t = parse_edge_type(r.at("type").get<std::string>());
            if (!u || !w || !t) return false;
            out = ViewRelation{.u = *u, .v = *w, .type = *t,
                               .weight = static_cast<float>(r.at("weight").get<double>()),
                               .length = static_cast<float>(r.at("length").get<double>()),
                               .symmetric = r.at("symmetric").get<bool>()};
            return true;
        };
        for (const auto& o : v.at("operations")) {
            BranchOp op;
            op.op_id = o.value("op_id", std::string());
            op.at = o.value("at", std::string());
            const std::string kind = o.at("kind").get<std::string>();
            if (kind == "apply") {
                op.kind = BranchOp::Kind::Apply;
                op.source = o.at("source").get<std::string>();
                op.source_digest = o.at("source_digest").get<std::string>();
                op.max = o.at("max").get<uint32_t>();
                op.budget = o.at("budget").get<uint64_t>();
                for (const auto& l : o.at("added")) {
                    OverlayLink link;
                    link.a = {static_cast<EntityId>(l.at("a").get<uint64_t>()), l.at("a_inc").get<uint32_t>()};
                    link.b = {static_cast<EntityId>(l.at("b").get<uint64_t>()), l.at("b_inc").get<uint32_t>()};
                    const auto u = node(link.a.entity, link.a.inc), w = node(link.b.entity, link.b.inc);
                    if (!u || !w)
                        return mismatch("an applied link names row " + std::to_string(link.a.entity) + " or " +
                                        std::to_string(link.b.entity) + ", not in this baseline");
                    link.u = *u;
                    link.v = *w;
                    link.proposal = l.at("proposal").get<std::string>();
                    link.score = l.at("score").get<double>();
                    for (const auto& root : l.at("roots")) link.roots.push_back(root.get<std::string>());
                    for (const auto& path : l.at("witnesses")) {
                        std::vector<EntityRef> p;
                        for (const auto& r : path)
                            p.push_back({static_cast<EntityId>(r.at("entity").get<uint64_t>()), r.at("inc").get<uint32_t>()});
                        link.witnesses.push_back(std::move(p));
                    }
                    op.added.push_back(std::move(link));
                }
            } else if (kind == "exclude") {
                op.kind = BranchOp::Kind::Exclude;
                const auto k = parse_exclude_kind(o.at("target_kind").get<std::string>());
                const auto m = parse_exclude_mode(o.at("mode").get<std::string>());
                if (!k || !m) return mismatch("an exclusion has an unknown kind or mode");
                op.exclude_kind = *k;
                op.mode = *m;
                op.target = o.at("target").get<std::string>();
                for (const auto& e : o.at("rows_masked")) {
                    const auto n = node(e.get<uint64_t>(), std::nullopt);
                    if (!n) return mismatch("masked row " + std::to_string(e.get<uint64_t>()) + " is not in this baseline");
                    op.rows_masked.push_back(*n);
                }
                for (const auto& r : o.at("removed")) {
                    ViewRelation rel;
                    if (!relation(r, rel)) return mismatch("a hidden relation is not in this baseline");
                    op.removed.push_back(rel);
                }
                for (const auto& h : o.at("overlay_hidden")) op.overlay_hidden.push_back(h.get<std::string>());
                for (const auto& r : o.at("recomputed")) {
                    ViewRelation rel;
                    if (!relation(r, rel)) return mismatch("a recomputed relation is not in this baseline");
                    op.recomputed.push_back(rel);
                }
                op.graph_k = o.at("graph_k").get<uint32_t>();
                op.distance_evaluations = o.value("distance_evaluations", uint64_t{0});
            } else {
                return mismatch("an operation of unknown kind '" + kind + "'");
            }
            op.digest = op_digest(base, op);
            const std::string recorded = o.at("digest").get<std::string>();
            if (op.digest != recorded)
                return mismatch("operation " + std::to_string(ops.size()) + " rebuilds to digest " + op.digest +
                                ", the record says " + recorded);
            ops.push_back(std::move(op));
        }
    } catch (const std::exception& ex) {
        return std::unexpected(err("invalid_record", std::string("the record cannot be replayed: ") + ex.what()));
    }

    auto b = std::make_unique<Branch>();
    b->name = std::string(name);
    b->parent = std::string(kBaseBranch);
    b->parent_head = base.head;
    b->base = base_;
    b->ops = std::move(ops);
    b->head = b->ops.size();
    b->ancestors.emplace_back(std::string(kBaseBranch), base.head);
    b->created_at = utc_now();
    const std::string h = head_of(*b);
    if (h != record.head)
        return mismatch("the rebuilt head is " + h + ", the record says " + record.head);
    b->events.push_back({.kind = "restore", .op_id = {}, .op = {}, .head = h, .at = b->created_at,
                         .detail = "from record " + record.digest + " (branch " + record.branch + ")"});
    RestoreReport rep;
    rep.name = b->name;
    rep.branch = record.branch;
    rep.head = h;
    rep.digest = record.digest;
    rep.operations = b->ops.size();
    branches_.emplace(b->name, std::move(b));
    auto w = witnesses(name);
    if (w) rep.witnesses = std::move(*w);
    return rep;
}

}  // namespace apeiron::systems
