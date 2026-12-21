// src/core/EdgeStore.cpp
// ============================================================================
// Apeiron — EdgeStore Implementation (Persisted Graph Edges, T2-01)
// ============================================================================

#include "apeiron/core/EdgeStore.hpp"

#include "apeiron/core/Digest.hpp"
#include "apeiron/core/WriteJournal.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <unordered_map>
#include <vector>

namespace apeiron::core {

void (*EdgeStore::crash_hook)(uint64_t) = nullptr;

uint64_t EdgeStore::image_digest(std::span<const Record> records) noexcept {
    Sha256 h;
    const uint64_t n = records.size();
    h.update(std::span<const std::byte>(reinterpret_cast<const std::byte*>(&n), sizeof n));
    h.update(std::span<const std::byte>(reinterpret_cast<const std::byte*>(records.data()),
                                        records.size_bytes()));
    const auto d = h.finish();
    uint64_t v = 0;
    for (std::size_t i = 0; i < 8; ++i) v = (v << 8) | static_cast<uint8_t>(d[i]);
    return v == 0 ? 1 : v;
}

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
    sb.edge_store_image = 0;
    sb.edge_store_digest = 0;
    sb.edge_record_size = static_cast<uint32_t>(kRecordSize);
    return true;
}

// ---- Store state ------------------------------------------------------------

EdgeStore::State EdgeStore::classify(const Superblock& sb) noexcept {
    if (!present(sb)) {
        return State::Absent;
    }
    const bool bounds_ok =
        sb.edge_record_size == kRecordSize &&
        sb.edge_store_offset >= sb.graph_offset &&
        sb.edge_store_capacity <= sb.graph_size &&
        sb.edge_store_offset - sb.graph_offset <=
            sb.graph_size - sb.edge_store_capacity &&
        sb.edge_store_image % kRecordSize == 0 &&
        sb.edge_store_image <= sb.edge_store_capacity &&
        sb.edge_store_used <= sb.edge_store_capacity - sb.edge_store_image &&
        sb.edge_count <= sb.edge_store_capacity / kRecordSize &&
        sb.edge_store_used == sb.edge_count * kRecordSize &&
        (sb.edge_store_image == 0 || sb.version >= kArenaVersionEdgeImage);
    if (!bounds_ok) {
        return State::Invalid;
    }
    if (sb.edge_count > 0) {
        return State::Populated;
    }
    return (sb.sb_flags & kSbFlagEdgeStoreCommitted) != 0
               ? State::CommittedEmpty
               : State::Unsaved;
}

const char* EdgeStore::state_name(State s) noexcept {
    switch (s) {
    case State::Absent:         return "absent";
    case State::Unsaved:        return "unsaved";
    case State::CommittedEmpty: return "committed-empty";
    case State::Populated:      return "populated";
    case State::Invalid:        return "invalid";
    }
    return "unknown";
}

EdgeStore::Verification EdgeStore::verify(uint32_t num_nodes) const {
    Verification v;
    const auto recs = records();
    // The committed digest first (review 6ae6cee, finding 2.4): records
    // that are each well formed can still mix two saves.
    if (arena_ != nullptr && arena_->superblock().edge_store_digest != 0 &&
        image_digest(recs) != arena_->superblock().edge_store_digest) {
        // No one record is at fault: bad_records stays 0.
        v.ok = false;
        v.reason = "the records do not match the digest the last save committed (a save "
                   "that never finished, or bytes changed since)";
        return v;
    }
    for (std::size_t i = 0; i < recs.size(); ++i) {
        const Record& r = recs[i];
        const char* why = nullptr;
        if (r.src >= num_nodes || r.dst >= num_nodes) {
            why = "endpoint beyond the live node count";
        } else if (!std::isfinite(r.weight) || !std::isfinite(r.length) ||
                   !std::isfinite(r.conductivity)) {
            why = "non-finite weight, length or conductivity";
        } else if (static_cast<uint8_t>(record_type(r)) >
                   static_cast<uint8_t>(EdgeType::Manual)) {
            why = "unknown edge type";
        } else if (r._pad[0] != 0 || r._pad[1] != 0 || r._pad[2] != 0) {
            why = "nonzero reserved bytes";
        } else if (record_symmetric(r) && r.src >= r.dst) {
            why = "symmetric record without src < dst";
        }
        if (why != nullptr) {
            if (v.ok) {
                v.ok = false;
                v.first_bad = static_cast<uint64_t>(i);
                v.reason = why;
            }
            ++v.bad_records;
        }
    }
    return v;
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
    const auto image = static_cast<std::size_t>(sb.edge_store_image);
    const auto used = static_cast<std::size_t>(sb.edge_store_used);
    const auto capacity = static_cast<std::size_t>(sb.edge_store_capacity);
    if (image + used + kRecordSize > capacity) {
        return false; // Store full — state unchanged
    }
    // Past the live records, so the committed image is untouched until
    // the counters move.
    std::memcpy(base_ + image + used, &rec, kRecordSize);
    sb.edge_store_used = static_cast<uint64_t>(used + kRecordSize);
    ++sb.edge_count;
    sb.edge_store_digest = image_digest(records());
    return true;
}

void EdgeStore::clear() noexcept {
    if (!arena_ || arena_->read_only()) {
        return;
    }
    Superblock& sb = arena_->superblock();
    sb.edge_store_used = 0;
    sb.edge_count = 0;
    sb.edge_store_digest = image_digest({});
}

std::span<const EdgeStore::Record> EdgeStore::records() const noexcept {
    if (!base_ || !arena_) {
        return {};
    }
    const auto n = static_cast<std::size_t>(count());
    const auto image = static_cast<std::size_t>(arena_->superblock().edge_store_image);
    return {reinterpret_cast<const Record*>(base_ + image), n};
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
    return sb.edge_store_image + sb.edge_store_used + static_cast<uint64_t>(kRecordSize) >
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
        // A directed record is one half-edge (a one-sided link stays
        // one-sided after the round-trip); a symmetric record is both.
        // add_directed_edge carries the duplicate guard, so mirrored
        // records collapse instead of duplicating.
        const EdgeType type = record_type(rec);
        bool added = graph.add_directed_edge(rec.src, rec.dst, rec.weight,
                                             rec.length, type, rec.conductivity);
        if (record_symmetric(rec)) {
            added = graph.add_directed_edge(rec.dst, rec.src, rec.weight, rec.length,
                                            type, rec.conductivity) || added;
        }
        if (added) {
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

    // 1. Collect every directed relation, visible and suppressed (spec
    //    v1.1 GRA-01: coexisting relations persist), deduplicated by
    //    (src, dst, type).
    std::vector<Record> recs;
    recs.reserve(graph.num_edges() + graph.num_suppressed());
    const auto collect = [&recs](uint32_t src, const HalfEdge& e) {
        recs.push_back(Record{
            .src = src,
            .dst = e.target,
            .weight = e.weight,
            .conductivity = e.conductivity,
            .length = e.length,
            .type = e.type,
            ._pad = {},
        });
    };
    graph.for_each_edge(collect);
    graph.for_each_suppressed(collect);
    const auto raw = static_cast<uint64_t>(recs.size());
    // Within a pair, ascending precedence: the visible relation is written
    // last, so a reader whose last record wins (builds before GRA-01) still
    // sees the relation this build shows.
    const auto by_triple = [](const Record& a, const Record& b) {
        if (a.src != b.src) return a.src < b.src;
        if (a.dst != b.dst) return a.dst < b.dst;
        return relation_precedence(a.type) < relation_precedence(b.type);
    };
    std::sort(recs.begin(), recs.end(), by_triple);
    const auto same_triple = [](const Record& a, const Record& b) {
        return a.src == b.src && a.dst == b.dst && a.type == b.type;
    };
    recs.erase(std::unique(recs.begin(), recs.end(), same_triple), recs.end());
    res.duplicates = raw - static_cast<uint64_t>(recs.size());
    res.arcs = static_cast<uint64_t>(recs.size());

    // 1b. One logical record per symmetric relation (GRA-01): the arc
    //     (u, v) with u < v absorbs its reverse when type, weight, length
    //     and conductivity agree bit for bit. The order of what remains
    //     is unchanged.
    {
        const auto key = [](uint32_t a, uint32_t b, EdgeType t) {
            return (static_cast<uint64_t>(a) << 32 | b) * 8u + static_cast<uint8_t>(t);
        };
        std::unordered_map<uint64_t, std::size_t> at;
        at.reserve(recs.size());
        for (std::size_t i = 0; i < recs.size(); ++i) {
            at.emplace(key(recs[i].src, recs[i].dst, recs[i].type), i);
        }
        std::vector<bool> absorbed(recs.size(), false);
        for (std::size_t i = 0; i < recs.size(); ++i) {
            Record& r = recs[i];
            if (absorbed[i] || r.src >= r.dst) continue;
            const auto it = at.find(key(r.dst, r.src, r.type));
            if (it == at.end()) continue;
            const Record& back = recs[it->second];
            if (std::memcmp(&back.weight, &r.weight, sizeof(float)) != 0 ||
                std::memcmp(&back.length, &r.length, sizeof(float)) != 0 ||
                std::memcmp(&back.conductivity, &r.conductivity, sizeof(float)) != 0) {
                continue;
            }
            absorbed[it->second] = true;
            r.type = static_cast<EdgeType>(static_cast<uint8_t>(r.type) | kSymmetricBit);
        }
        std::size_t out = 0;
        for (std::size_t i = 0; i < recs.size(); ++i) {
            if (!absorbed[i]) recs[out++] = recs[i];
        }
        recs.resize(out);
    }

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

    // 2b. Never overwrite a store that fails verification (spec v1.1 T14,
    //     Part 05): its records may be curated relations awaiting
    //     recovery. This is a backstop bounded by entity_capacity: a
    //     delete retires its entity BEFORE the rewrite, so the old records
    //     may legitimately reach one node past the new live count. The
    //     exact live-count check runs where the pre-write node count is
    //     known (ArenaSession::open, the ingest merge).
    if (!freshly_carved) {
        const auto state = classify(sb);
        if (state == State::Invalid) {
            res.error = "existing edge store header is inconsistent — "
                        "refusing to overwrite it";
            return res;
        }
        if (state == State::Populated) {
            if (auto existing = attach(arena)) {
                const auto check = existing->verify(
                    static_cast<uint32_t>(std::min<uint64_t>(
                        sb.entity_capacity, UINT32_MAX)));
                if (!check.ok) {
                    res.error = "existing edge store failed verification (" +
                                check.reason +
                                ") — refusing to overwrite it";
                    return res;
                }
            }
        }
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

    // 4. The new image goes beside the live one (review 6ae6cee, finding
    //    2.4): before it when it fits there, else after it. Its records are
    //    made durable first; only then do the image offset, counters and
    //    digest name them, so an interrupted save leaves the previous image
    //    whole. With no room for two images the save runs in place under a
    //    write journal: the operation's own when one is open (it saved the
    //    live image), else one begun here.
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
    const uint64_t live_at = freshly_carved ? 0 : sb.edge_store_image;
    const uint64_t live_len = freshly_carved ? 0 : sb.edge_store_used;
    std::optional<uint64_t> at;
    if (live_len == 0 || needed <= live_at) {
        at = 0;
    } else if (live_at + live_len + needed <= capacity) {
        at = live_at + live_len;
    }
    std::optional<WriteJournal> own_journal;
    if (!at) {
        if (!write_journal_pending(arena.path())) {
            auto j = WriteJournal::begin(arena, arena.path(), "EDGES");
            if (!j) {
                res.error = "the edge store has no room for a second image of " +
                            std::to_string(recs.size()) +
                            " records, and the write journal an in-place save needs could "
                            "not begin: " + j.error();
                return res;
            }
            own_journal.emplace(std::move(*j));
        }
        at = 0;
    }
    for (std::size_t i = 0; i < recs.size(); ++i) {
        std::memcpy(base + *at + i * kRecordSize, &recs[i], kRecordSize);
        if (crash_hook) crash_hook(i);
    }
    if (needed > 0) {
        arena.flush_range(static_cast<std::size_t>(sb.edge_store_offset + *at), needed);
    }
    sb.edge_store_image = *at;
    sb.edge_store_used = static_cast<uint64_t>(needed);
    sb.edge_count = static_cast<uint64_t>(recs.size());
    sb.edge_store_digest = image_digest(recs);
    // Version gate (spec STO-04): the image offset and digest are read
    // where every older build looks first. An older build would read the
    // records from the start of the store, and a write by it would keep
    // this save's digest beside records it changed, so this build would
    // then withhold them: every save stamps version 3, which those builds
    // refuse (review 6ae6cee, finding 2.4).
    sb.version = kArenaVersionEdgeImage;
    // Every save is a commitment: a zero count now means committed empty
    // (kSbFlagEdgeStoreCommitted, spec STO-04).
    sb.sb_flags |= kSbFlagEdgeStoreCommitted;
    if (own_journal) {
        if (auto c = own_journal->commit(arena); !c) {
            res.error = "the edge store was saved in place, but its journal did not commit: " + c.error();
            return res;
        }
    }

    res.ok = true;
    res.stored = static_cast<uint64_t>(recs.size());
    return res;
}

} // namespace apeiron::core
