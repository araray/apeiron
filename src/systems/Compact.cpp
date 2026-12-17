// ============================================================================
// Compact.cpp — repair gaps by compaction into a new arena (see Compact.hpp)
// ============================================================================

#include "apeiron/systems/Compact.hpp"

#include "apeiron/core/AtomicFile.hpp"
#include "apeiron/systems/Proposals.hpp"

#include "apeiron/ArenaSession.hpp"
#include "apeiron/core/EdgeStore.hpp"
#include "apeiron/core/HyperArena.hpp"
#include "apeiron/systems/Curation.hpp"
#include "apeiron/systems/Lineage.hpp"
#include "apeiron/util/Json.hpp"

#include <algorithm>
#include <fstream>
#include <set>
#include <tuple>
#include <unordered_map>

namespace apeiron::systems {

namespace {

/// Stands in for the source's encoder: every row carries its stored
/// vector, so nothing is embedded, and the run records the source's
/// profile (producer, model, normalization) for later appends.
class ReplayProvider final : public EmbeddingProvider {
public:
    ReplayProvider(uint32_t dim, std::string producer, std::string model, std::string normalization)
        : dim_(dim), producer_(std::move(producer)), model_(std::move(model)),
          normalization_(std::move(normalization)) {}
    bool embed(std::string_view, std::span<float>) override { return false; }
    [[nodiscard]] uint32_t dim() const noexcept override { return dim_; }
    [[nodiscard]] std::string_view name() const noexcept override { return producer_; }
    [[nodiscard]] std::string model_identity() const override { return model_; }
    [[nodiscard]] std::string_view normalization() const noexcept override { return normalization_; }

private:
    uint32_t dim_;
    std::string producer_, model_, normalization_;
};

bool curated(core::EdgeType t) noexcept
{
    return t == core::EdgeType::Manual || t == core::EdgeType::Original;
}


struct Row {
    EntityId old_id;
    std::string text;
    std::vector<float> vector;
    std::optional<std::string> metadata;
    std::vector<std::string> tags;
    std::vector<std::string> notes;
};

std::expected<CompactReport, std::string>
compact_into(const std::filesystem::path& src, const std::filesystem::path& dst, IngestConfig config)
{
    ArenaSession::Options ro;
    ro.read_only = true;
    auto source = ArenaSession::open(src.string(), ro);
    if (!source) return std::unexpected("cannot open " + src.string());

    const auto& live = source->live_entities();
    if (live.empty()) return std::unexpected(src.string() + " has no live rows to compact");
    const uint32_t dim = source->hnsw().dim();

    CompactReport report;
    report.gaps = static_cast<uint64_t>(live.back()) + 1 - live.size();

    // Every live row, ascending id: node i is live[i].
    std::vector<Row> rows;
    rows.reserve(live.size());
    std::size_t longest = 1;
    for (uint32_t node = 0; node < live.size(); ++node) {
        const EntityId eid = live[node];
        Row r{eid, source->get_text(node), {}, read_meta(*source, eid),
              get_tags(*source, eid), get_notes(*source, eid)};
        const float* v = source->get_vector(eid);
        if (!v) return std::unexpected("entity " + std::to_string(eid) + " has no stored vector");
        r.vector.assign(v, v + dim);
        if (r.text.empty()) {
            return std::unexpected("entity " + std::to_string(eid) +
                                   " has no text; a passage without text cannot be compacted");
        }
        longest = std::max(longest, r.text.size());
        rows.push_back(std::move(r));
    }

    // The profile the source's vectors were produced under.
    std::string producer = "compact", model, normalization(kNormalizationUnknown);
    if (const auto last = last_recorded_run(src)) {
        producer = last->provider;
        if (last->profile) {
            producer = last->profile->producer;
            model = last->profile->model;
            normalization = last->profile->normalization;
        }
    }
    report.producer = producer;
    report.model = model;

    // The destination: the source's budgets, the source's index shape.
    {
        core::ArenaOptions opts;
        opts.path = dst;
        opts.size_mb = static_cast<std::size_t>(
            (std::filesystem::file_size(src) + (1u << 20) - 1) >> 20);
        opts.entity_capacity = source->arena().entities().capacity();
        core::HyperArena arena(opts);

        config.hnsw.dim = dim;
        config.hnsw.metric = source->hnsw().metric();
        config.hnsw.ef_search = source->hnsw().ef_search();
        // One passage per row: no row is split or merged.
        config.chunk = {.chunk_size = static_cast<uint32_t>(longest + 1),
                        .chunk_overlap = 0, .min_chunk_len = 1};
        config.build_graph = true;
        config.embed_model = model;

        std::vector<StructuredDocument> docs;
        docs.reserve(rows.size());
        for (const auto& r : rows) {
            docs.push_back({r.text, r.vector, r.metadata.value_or(""), {}, {}});
        }
        IngestPipeline pipeline(
            arena, std::make_unique<ReplayProvider>(dim, producer, model, normalization), config);
        auto result = pipeline.ingest_structured(docs);
        if (!result) return std::unexpected(result.error());
        if (result->entities_stored != rows.size() || result->hnsw_nodes != rows.size()) {
            return std::unexpected("the rebuild stored " + std::to_string(result->entities_stored) +
                                   " rows and indexed " + std::to_string(result->hnsw_nodes) +
                                   " of " + std::to_string(rows.size()));
        }
        auto saved = core::EdgeStore::save_graph(arena, pipeline.graph());
        if (!saved.ok) return std::unexpected("graph edges not persisted: " + saved.error);
        arena.flush();
    }

    // Reopen writable: verify the rows are dense and identical, then
    // restore the curated fields and relations by identity.
    auto out = ArenaSession::open(dst.string());
    if (!out) return std::unexpected("cannot reopen " + dst.string());
    if (out->live_entities().size() != rows.size()) {
        return std::unexpected("the destination holds " +
                               std::to_string(out->live_entities().size()) + " rows, not " +
                               std::to_string(rows.size()));
    }
    for (uint32_t i = 0; i < rows.size(); ++i) {
        if (out->live_entities()[i] != i || out->get_text(i) != rows[i].text) {
            return std::unexpected("row " + std::to_string(i) +
                                   " differs from its source after the rebuild");
        }
    }
    for (uint32_t i = 0; i < rows.size(); ++i) {
        if (!rows[i].tags.empty()) {
            if (auto r = set_tags(*out, i, rows[i].tags); !r) return std::unexpected(r.error());
            ++report.tags_restored;
        }
        for (const auto& note : rows[i].notes) {
            if (auto r = add_note(*out, i, note); !r) return std::unexpected(r.error());
            ++report.notes_restored;
        }
    }

    // Relations: one per (pair, type), visible or suppressed.
    std::set<std::tuple<uint32_t, uint32_t, uint8_t>> seen;
    std::vector<std::tuple<uint32_t, uint32_t, uint8_t, float>> restore;
    const auto consider = [&](uint32_t a, const core::HalfEdge& e) {
        const uint32_t lo = std::min(a, e.target), hi = std::max(a, e.target);
        if (lo == hi) return;
        if (!seen.emplace(lo, hi, static_cast<uint8_t>(e.type)).second) return;
        if (curated(e.type)) {
            restore.emplace_back(lo, hi, static_cast<uint8_t>(e.type), e.weight);
        } else {
            ++report.relations_rederived;
        }
    };
    const core::Graph& g = source->graph();
    g.for_each_edge(consider);
    g.for_each_suppressed(consider);
    // Restored as relations, not as new links: their assertions, with the
    // origin and history the source recorded, are copied below (GRA-04).
    // Node ids of the source are row positions, which are the new ids.
    if (!restore.empty()) {
        out->apply_relation_delta([&](core::Graph& gr, bool) {
            for (const auto& [a, b, type, weight] : restore) {
                gr.add_edge(a, b, weight, 1.0f / (1.0f + weight), static_cast<core::EdgeType>(type));
            }
        });
        out->arena().flush();
        if (!out->persist_committed()) return std::unexpected("restored relations not persisted");
        out->arena().flush();
        report.relations_restored = restore.size();
    }

    // Assertions: endpoints remapped from (old id, its incarnation) to
    // (new row, 0); assertions on rows that did not survive are dropped.
    {
        auto ledger = load_assertions(*source);
        if (!ledger) return std::unexpected("source assertion ledger: " + ledger.error());
        if (!ledger->all().empty()) {
            const auto src_inc = session_incarnations(*source);
            std::unordered_map<EntityId, uint32_t> new_of;
            for (uint32_t i = 0; i < rows.size(); ++i) new_of.emplace(rows[i].old_id, i);
            const auto remap = [&](EntityId e, uint32_t inc)
                -> std::optional<std::pair<EntityId, uint32_t>> {
                const auto it = new_of.find(e);
                if (it == new_of.end()) return std::nullopt;
                const auto cur = src_inc(e);
                if (!cur || *cur != inc) return std::nullopt;  // an earlier row with this id
                return std::pair<EntityId, uint32_t>{it->second, 0u};
            };
            auto kept = ledger->copy_to(dst, core::arena_id_hex(out->arena().superblock()), remap);
            if (!kept) return std::unexpected("copying assertions: " + kept.error());
            report.assertions_copied = *kept;
        }
    }

    // Proposals stay with the source (they read its projection).
    {
        auto proposals = load_proposals(*source);
        if (!proposals) return std::unexpected("source proposal store: " + proposals.error());
        report.proposal_sets_left = proposals->sets().size();
        for (const auto& set : proposals->sets())
            for (const auto& p : set.proposals) report.decisions_left += p.history.size();
    }

    // The map, with the provenance the source held for each row.
    const auto index = LineageIndex::load(src);
    std::ofstream map(compact_map_path(dst), std::ios::binary | std::ios::trunc);
    for (uint32_t i = 0; i < rows.size(); ++i) {
        CompactRow row{rows[i].old_id, i, {}, {}};
        if (const auto* p = index.find(rows[i].old_id)) {
            row.passage = p->passage;
            if (const auto* s = index.source(*p)) row.source = s->label;
        }
        util::JsonWriter w;
        w.begin_object();
        w.key("old"); w.value(static_cast<uint64_t>(row.old_id));
        w.key("new"); w.value(static_cast<uint64_t>(row.new_id));
        w.key("passage"); w.value(row.passage);
        w.key("source"); w.value(row.source);
        w.end_object();
        map << w.take() << '\n';
        report.rows.push_back(std::move(row));
    }
    map.flush();
    if (!map) return std::unexpected("cannot write " + compact_map_path(dst).string());
    return report;
}

}  // namespace

std::filesystem::path compact_map_path(const std::filesystem::path& destination)
{
    return std::filesystem::path(destination.string() + ".map.jsonl");
}

std::expected<CompactReport, std::string>
compact_arena(const std::filesystem::path& source, const std::filesystem::path& destination,
              IngestConfig config)
{
    std::error_code ec;
    if (std::filesystem::exists(destination, ec)) {
        return std::unexpected(destination.string() +
                               " exists; compaction writes a new arena and never overwrites");
    }
    if (std::filesystem::equivalent(source, destination, ec)) {
        return std::unexpected("source and destination are the same file");
    }
    // Spec STO-01: the new arena and its companions are built under a
    // sibling staging directory and take their names only once complete,
    // the arena last. A process that dies while building leaves the staging
    // directory, and one that dies while naming leaves companions without
    // an arena: both are refused below, never mistaken for a compaction.
    const std::filesystem::path stage_dir = destination.string() + ".compacting";
    if (std::filesystem::exists(stage_dir, ec))
        return std::unexpected(stage_dir.string() + " exists: an earlier compaction to " + destination.string() +
                               " was interrupted; remove it and run again");
    for (const auto& side : companion_paths(destination))
        if (std::filesystem::exists(side, ec))
            return std::unexpected(side.string() + " exists; it belongs to another arena or an interrupted "
                                                   "compaction, move it away first");
    if (!std::filesystem::create_directory(stage_dir, ec))
        return std::unexpected("cannot create " + stage_dir.string() + ": " + ec.message());
    const std::filesystem::path staged = stage_dir / destination.filename();
    const auto drop_stage = [&] { std::filesystem::remove_all(stage_dir, ec); };
    std::expected<CompactReport, std::string> r = std::unexpected(std::string("not run"));
    try {
        r = compact_into(source, staged, std::move(config));
    } catch (const std::exception& e) {
        r = std::unexpected(std::string("compaction failed: ") + e.what());
    }
    if (!r) {
        drop_stage();
        return r;
    }
    if (compact_stage_hook) compact_stage_hook(staged);
    // Name the companions first, the arena last.
    const auto staged_sides = companion_paths(staged);
    const auto final_sides = companion_paths(destination);
    for (std::size_t i = 0; i < staged_sides.size(); ++i) {
        if (!std::filesystem::exists(staged_sides[i], ec)) continue;
        if (auto why = core::adopt_no_replace(staged_sides[i], final_sides[i])) {
            for (std::size_t j = 0; j < i; ++j) std::filesystem::remove(final_sides[j], ec);
            drop_stage();
            return std::unexpected("cannot name the compacted arena's companion: " + *why);
        }
    }
    if (auto why = core::adopt_no_replace(staged, destination)) {
        for (const auto& side : final_sides) std::filesystem::remove(side, ec);
        drop_stage();
        return std::unexpected("cannot name the compacted arena: " + *why);
    }
    drop_stage();  // what remains is the session's lock file
    return r;
}

std::vector<std::filesystem::path> companion_paths(const std::filesystem::path& arena)
{
    return {lineage_path(arena), provenance_log_path(arena), compact_map_path(arena),
            AssertionLedger::path_for(arena), ProposalStore::path_for(arena)};
}

}  // namespace apeiron::systems
