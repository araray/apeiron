// src/PinnedView.cpp
// ============================================================================
// Apeiron — pinned read views (spec v1.1 ARC-01, T05). See PinnedView.hpp.
// ============================================================================

#include "apeiron/PinnedView.hpp"

#include "apeiron/core/HyperArena.hpp"

namespace apeiron {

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
