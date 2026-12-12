// src/core/EdgeStore.cpp
// ============================================================================
// Apeiron — EdgeStore Implementation (Persisted Graph Edges, T2-01)
// ============================================================================

#include "apeiron/core/EdgeStore.hpp"

#include <algorithm>
#include <cstring>
#include <vector>

namespace apeiron::core {

// ---- Superblock-level operations --------------------------------------------

bool EdgeStore::carve(Superblock& sb) noexcept {
    const auto graph_size = static_cast<std::size_t>(sb.graph_size);
    const std::size_t capacity = default_capacity(graph_size);

    // Fit guards. The reservation must stay inside the graph region with
    // at least one page of room for the HNSW header + node entries, and
    // the live HNSW data (graph_used) must end below the store. When
    // either fails the arena keeps its legacy all-zero state.
    if (capacity + kCarveFloorBytes > graph_size) {
        return false;
    }
    if (static_cast<std::size_t>(sb.graph_used) > graph_size - capacity) {
        return false;
    }

    sb.edge_store_capacity = static_cast<uint64_t>(capacity);
    sb.edge_store_offset =
        sb.graph_offset + static_cast<uint64_t>(graph_size - capacity);
    sb.edge_store_used = 0;
    sb.edge_count = 0;
    sb.edge_record_size = static_cast<uint32_t>(kRecordSize);
    return true;
}

// ---- Arena binding ---------------------------------------------------------

std::byte* EdgeStore::region_base(HyperArena& arena) noexcept {
    const Superblock& sb = arena.superblock();
    if (!present(sb)) {
        return nullptr;
    }
    const auto region_offset = static_cast<std::size_t>(sb.edge_store_offset -
                                                      sb.graph_offset);
    return arena.graph_base() + region_offset;
}

std::optional<EdgeStore> EdgeStore::attach(HyperArena& arena) noexcept {
    const Superblock& sb = arena.superblock();
    if (!present(sb) || sb.edge_record_size != kRecordSize) {
        return std::nullopt;
    }
    EdgeStore store;
    store.arena_ = &arena;
    store.base_ = region_base(arena);
    return store;
}

// ---- Bounded record operations ---------------------------------------------

bool EdgeStore::append(const Record& rec) noexcept {
    if (!arena_ || !base_) {
        return false;
    }
    // Read-only mappings fault on ANY write — never touch them.
    if (arena_->read_only()) {
        return false;
    }
    Superblock& sb = arena_->superblock();
    const auto used = static_cast<std::size_t>(sb.edge_store_used);
    const auto capacity = static_cast<std::size_t>(sb.edge_store_capacity);
    if (used + kRecordSize > capacity) {
        return false; // Store full — state unchanged
    }
    std::memcpy(base_ + used, &rec, kRecordSize);
    sb.edge_store_used = static_cast<uint64_t>(used + kRecordSize);
    ++sb.edge_count;
    return true;
}

void EdgeStore::clear() noexcept {
    if (!arena_ || arena_->read_only()) {
        return;
    }
    Superblock& sb = arena_->superblock();
    sb.edge_store_used = 0;
    sb.edge_count = 0;
}

std::span<const EdgeStore::Record> EdgeStore::records() const noexcept {
    if (!base_ || !arena_) {
        return {};
    }
    const auto n = static_cast<std::size_t>(count());
    return {reinterpret_cast<const Record*>(base_), n};
}

uint64_t EdgeStore::count() const noexcept {
    return arena_ ? arena_->superblock().edge_count : 0;
}

uint64_t EdgeStore::capacity_records() const noexcept {
    if (!arena_) {
        return 0;
    }
    return arena_->superblock().edge_store_capacity / kRecordSize;
}

bool EdgeStore::full() const noexcept {
    if (!arena_) {
        return true;
    }
    const Superblock& sb = arena_->superblock();
    return sb.edge_store_used + static_cast<uint64_t>(kRecordSize) >
           sb.edge_store_capacity;
}

EdgeStore::LoadResult EdgeStore::load_into(Graph& graph) const {
    LoadResult out;
    if (!base_) {
        return out;
    }
    const uint32_t n = graph.num_nodes();
    for (const Record& rec : records()) {
        if (rec.src >= n || rec.dst >= n) {
            ++out.skipped; // Node ids shifted since the save — skip, never throw
            continue;
        }
        // Records are directed half-edges (a one-sided link stays one-sided
        // after the round-trip); add_directed_edge carries the duplicate
        // guard, so mirrored records collapse instead of duplicating.
        if (graph.add_directed_edge(rec.src, rec.dst, rec.weight,
                                   rec.length, rec.type, rec.conductivity)) {
            ++out.applied;
        } else {
            ++out.duplicates; // Exact (src,dst,type) already in the graph
        }
    }
    return out;
}

// ---- Whole-graph save / migration -------------------------------------------

EdgeStore::SaveResult EdgeStore::save_graph(HyperArena& arena,
                                            const Graph& graph) {
    SaveResult res;
    if (arena.read_only()) {
        res.error = "arena is open read-only";
        return res;
    }

    // 1. Collect every directed half-edge, deduplicated by (src, dst, type).
    std::vector<Record> recs;
    recs.reserve(graph.num_edges());
    graph.for_each_edge([&recs](uint32_t src, const HalfEdge& e) {
        recs.push_back(Record{
            .src = src,
            .dst = e.target,
            .weight = e.weight,
            .conductivity = e.conductivity,
            .length = e.length,
            .type = e.type,
            ._pad = {},
        });
    });
    const auto raw = static_cast<uint64_t>(recs.size());
    const auto by_triple = [](const Record& a, const Record& b) {
        if (a.src != b.src) return a.src < b.src;
        if (a.dst != b.dst) return a.dst < b.dst;
        return static_cast<uint8_t>(a.type) < static_cast<uint8_t>(b.type);
    };
    std::sort(recs.begin(), recs.end(), by_triple);
    const auto same_triple = [](const Record& a, const Record& b) {
        return a.src == b.src && a.dst == b.dst && a.type == b.type;
    };
    recs.erase(std::unique(recs.begin(), recs.end(), same_triple), recs.end());
    res.duplicates = raw - static_cast<uint64_t>(recs.size());

    // 2. Legacy migration: an absent store is carved now. carve() may refuse
    //    (no room below the HNSW data) — the arena then stays legacy.
    Superblock& sb = arena.superblock();
    bool freshly_carved = false;
    if (!present(sb)) {
        if (!carve(sb)) {
            res.error =
                "graph region has no room for an edge store — left legacy";
            return res;
        }
        freshly_carved = true;
    } else if (sb.edge_record_size != kRecordSize) {
        res.error = "persisted edge_record_size does not match this build";
        return res;
    }

    // 3. Overflow check BEFORE any byte is written: when the edges do not
    //    fit, the previous store (bytes and counters) stays fully intact.
    const auto needed = recs.size() * kRecordSize;
    const auto capacity = static_cast<std::size_t>(sb.edge_store_capacity);
    if (needed > capacity) {
        res.error = "edge store overflow: " +
                   std::to_string(recs.size()) + " edges exceed the " +
                   std::to_string(capacity / kRecordSize) +
                   "-record capacity";
        return res;
    }

    // 4. Write record bytes first, flip the counters last: an interrupted
    //    save leaves the previous store readable (reads are bounded by
    //    edge_count, so never-written tail bytes are ignored).
    std::byte* base = region_base(arena);
    if (!base) {
        res.error = "edge store absent";
        return res;
    }
    if (freshly_carved) {
        // A freshly carved tail may hold stale bytes from pre-T2-01 HNSW
        // growth (older builds recorded full-capacity graph_used); define
        // the store contents from scratch.
        std::memset(base, 0, capacity);
    }
    for (std::size_t i = 0; i < recs.size(); ++i) {
        std::memcpy(base + i * kRecordSize, &recs[i], kRecordSize);
    }
    sb.edge_store_used = static_cast<uint64_t>(needed);
    sb.edge_count = static_cast<uint64_t>(recs.size());

    res.ok = true;
    res.stored = static_cast<uint64_t>(recs.size());
    return res;
}

} // namespace apeiron::core
