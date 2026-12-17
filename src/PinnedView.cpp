// src/PinnedView.cpp
// ============================================================================
// Apeiron — pinned read views (spec v1.1 ARC-01, T05). See PinnedView.hpp.
// ============================================================================

#include "apeiron/PinnedView.hpp"

#include "apeiron/core/HyperArena.hpp"
#include "apeiron/core/Metrics.hpp"

#include <atomic>

namespace apeiron {

namespace {

std::atomic<uint64_t> g_pinned_bytes{0};

void publish_pinned(uint64_t total) {
    (void)core::metric_set("aprn_pinned_bytes", {{"owner", "pinned_view"}}, static_cast<double>(total));
}

}  // namespace

void PinnedView::Data::account() {
    if (bytes != 0) return;
    uint64_t b = sizeof(Data);
    b += static_cast<uint64_t>(graph.num_edges()) * sizeof(core::HalfEdge) +
         (static_cast<uint64_t>(graph.num_nodes()) + 1) * 2 * sizeof(uint32_t);
    b += communities.size() * sizeof(uint32_t) + live.size() * sizeof(EntityId);
    b += to_node.size() * (sizeof(EntityId) + sizeof(uint32_t) + 2 * sizeof(void*));
    b += text_table.size() * sizeof(TextOffsetEntry) + text_entry_for_node.size() * sizeof(uint32_t);
    for (const auto& m : metadata) b += sizeof(std::string) + m.size();
    bytes = b;
    publish_pinned(g_pinned_bytes.fetch_add(bytes) + bytes);
}

PinnedView::Data::~Data() {
    if (bytes != 0) publish_pinned(g_pinned_bytes.fetch_sub(bytes) - bytes);
}

uint64_t PinnedView::pinned_bytes_in_use() noexcept { return g_pinned_bytes.load(); }

namespace {

const float* read_vector(const PinnedView::Data& d, uint32_t node_id)
{
    if (!d.arena || d.embed_dim == 0 || node_id >= d.live.size()) return nullptr;
    const uint64_t vb = static_cast<uint64_t>(d.embed_dim) * sizeof(float);
    const auto bytes = d.arena->blob_read(d.identity.vector_base + d.live[node_id] * vb,
                                          static_cast<uint32_t>(vb));
    if (bytes.empty()) return nullptr;
    return reinterpret_cast<const float*>(bytes.data());
}

std::string read_text(const PinnedView::Data& d, uint32_t node_id)
{
    if (!d.arena || node_id >= d.text_entry_for_node.size()) return {};
    const uint32_t entry = d.text_entry_for_node[node_id];
    if (entry == core::kInvalidNode || entry >= d.text_table.size()) return {};
    const auto& e = d.text_table[entry];
    return std::string(d.arena->blob_read_string(d.text_base + e.offset, e.length));
}

} // namespace

const float* PinnedView::get_node_vector(uint32_t node_id) const
{
    return read_vector(*data_, node_id);
}

std::string PinnedView::get_text(uint32_t node_id) const
{
    return read_text(*data_, node_id);
}

query::ExecutorContext PinnedView::read_context() const
{
    // The context's callbacks share ownership of the data, so an executor
    // built from it stays valid after this view handle is gone.
    std::shared_ptr<Data> d = data_;
    query::ExecutorContext ctx;
    ctx.graph = &d->graph;              // owned by the view; no effect may write it
    ctx.communities = &d->communities;  // read by SELECT / WHERE
    ctx.embed_dim = d->embed_dim;
    ctx.permitted_effects = query::kNoEffects;
    ctx.get_vector = [d](uint32_t node) { return read_vector(*d, node); };
    if (!d->text_table.empty()) {
        ctx.get_text = [d](uint32_t node) { return read_text(*d, node); };
    }
    if (d->has_metadata) {
        ctx.get_metadata = [d](uint32_t node) -> std::string {
            return node < d->metadata.size() ? d->metadata[node] : std::string{};
        };
    }
    ctx.node_entity = [d](uint32_t node) -> EntityId {
        return node < d->live.size() ? d->live[node] : kInvalidEntity;
    };
    ctx.entity_to_node = [d](EntityId eid) -> uint32_t {
        const auto it = d->to_node.find(eid);
        return it == d->to_node.end() ? core::kInvalidNode : it->second;
    };
    ctx.generation = [d] { return d->identity.generation; };
    ctx.arena_id = d->arena_id;
    return ctx;
}

} // namespace apeiron
