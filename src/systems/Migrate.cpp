// src/systems/Migrate.cpp
// ============================================================================
// Apeiron — migrate a format 1 arena to format 2 (see Migrate.hpp)
// ============================================================================

#include "apeiron/systems/Migrate.hpp"

#include "apeiron/core/AtomicFile.hpp"

#include "apeiron/ArenaSession.hpp"
#include "apeiron/core/FormatV2.hpp"
#include "apeiron/systems/Lineage.hpp"
#include "apeiron/util/Json.hpp"

#include <confy/Value.hpp>

#include <algorithm>
#include <cstring>
#include <unordered_map>

namespace apeiron::systems {

namespace {

struct Ranked {
    double distance;
    uint64_t entity;
    bool operator<(const Ranked& o) const { return distance != o.distance ? distance < o.distance : entity < o.entity; }
    bool operator==(const Ranked&) const = default;
};

std::vector<Ranked> top_k(std::vector<Ranked> all, std::size_t k) {
    const std::size_t keep = std::min(k, all.size());
    std::partial_sort(all.begin(), all.begin() + static_cast<std::ptrdiff_t>(keep), all.end());
    all.resize(keep);
    return all;
}

void problem(MigrateReport& r, std::string what) {
    if (r.problems.size() < 20) r.problems.push_back(std::move(what));
}

} // namespace

std::expected<MigrateReport, std::string> migrate_v2(const std::filesystem::path& source,
                                                     const std::filesystem::path& destination,
                                                     const MigrateOptions& options) {
    MigrateReport report;
    std::error_code ec;
    if (std::filesystem::exists(destination, ec))
        return std::unexpected(destination.string() + " already exists");

    // ---- 1. Inspect the old arena ---------------------------------------------------
    ArenaSession::Options ro;
    ro.read_only = true;
    auto src = ArenaSession::open(source.string(), ro);
    if (!src) return std::unexpected("cannot open " + source.string());
    const auto& live = src->live_entities();
    const uint32_t dim = src->hnsw().dim();
    report.live_rows = live.size();
    report.index_nodes = src->hnsw().node_count();
    const auto lineage = LineageIndex::load(source);
    std::unordered_map<uint64_t, std::string> arena_text;
    arena_text.reserve(live.size());
    for (uint32_t node = 0; node < live.size(); ++node) {
        std::string text = src->get_text(node);
        if (text.empty()) ++report.rows_without_text;
        else ++report.rows_with_text;
        if (const auto* lp = lineage.find(live[node])) {
            ++report.intervals_checked;
            if (lp->end < lp->begin || lp->end - lp->begin != text.size()) ++report.intervals_mismatched;
        }
        arena_text.emplace(live[node], std::move(text));
    }

    // ---- 2. Build (and, unless dry, publish) -------------------------------------------
    ExportV2Options eo;
    eo.check_source = options.check_source;
    eo.recover = options.recover;
    eo.dry_run = options.dry_run;
    // T06 (STO-01/02/03): the image is written and compared under a staging
    // name and takes the destination's name only once the comparison passed.
    // A crash before that leaves no file at the destination (only the
    // staging file), so an unchecked image is never mistaken for a migration.
    const std::filesystem::path staged = std::filesystem::path(destination.string() + ".migrating");
    if (!options.dry_run && std::filesystem::exists(staged, ec))
        return std::unexpected(staged.string() + " exists: an earlier migration to " + destination.string() +
                               " was interrupted; remove it and run again");
    auto exported = export_v2(source, options.dry_run ? destination : staged, eo);
    if (!exported) return std::unexpected(exported.error());
    report.exported = *exported;
    const auto& x = report.exported;
    const auto unavailable = [&](const char* what, uint64_t n) {
        if (n > 0) report.unavailable.push_back(std::string(what) + ": " + std::to_string(n));
    };
    unavailable("curated relations", x.curated_relations);
    unavailable("derived relations", x.derived_relations);
    unavailable("tagged rows", x.tagged_rows);
    unavailable("notes", x.notes);
    unavailable("assertions", x.assertions);
    unavailable("proposal sets", x.proposal_sets);
    if (options.strict) {
        // Full fidelity or nothing (review 6ae6cee S3): a sealed file that
        // passes every comparison still loses what it cannot hold.
        const auto refuse = [&](const char* section, uint64_t n) {
            if (n > 0)
                problem(report, "strict: the source holds " + std::to_string(n) + " " + section +
                                    ", which format 2 does not carry");
        };
        refuse("curated relations", x.curated_relations);
        refuse("tagged rows", x.tagged_rows);
        refuse("notes", x.notes);
        refuse("assertions", x.assertions);
        refuse("proposal sets", x.proposal_sets);
        if (!report.ok()) {
            if (!options.dry_run) std::filesystem::remove(staged, ec);
            return report;
        }
    }
    if (options.dry_run) return report;

    // ---- 3. Reopen alone and compare -----------------------------------------------------
    report.compared = true;
    if (options.after_write) options.after_write(staged);
    const auto fail = [&]() -> std::expected<MigrateReport, std::string> {
        std::filesystem::remove(staged, ec);
        return report;
    };
    auto snap = core::v2::Snapshot::open(staged, core::v2::Level::Full);
    if (!snap) {
        problem(report, "the written file does not reopen: " + snap.error());
        return fail();
    }
    if (snap->profiles().size() != 1 || snap->profiles()[0].dimension != dim) {
        problem(report, "the written file does not hold one profile of dimension " + std::to_string(dim));
        return fail();
    }
    const std::string metric = snap->profiles()[0].metric;

    std::unordered_map<uint64_t, uint64_t> row_of;  // entity -> passage row
    std::vector<uint64_t> entity_of(static_cast<std::size_t>(snap->rows()), core::v2::kAbsent);
    for (uint64_t r = 0; r < snap->rows(); ++r) {
        const auto row = snap->row(r);
        if (row.source == core::v2::kAbsent) {
            problem(report, "passage row " + std::to_string(r) + " has no evidence record");
            continue;
        }
        const auto ev = confy::Value::parse(snap->source_record(row.source));
        const uint64_t eid = ev["entity"].get<uint64_t>();
        entity_of[static_cast<std::size_t>(r)] = eid;
        if (!row_of.emplace(eid, r).second) {
            problem(report, "entity " + std::to_string(eid) + " appears twice");
            continue;
        }
        const auto it = arena_text.find(eid);
        if (it == arena_text.end()) {
            problem(report, "passage row " + std::to_string(r) + " names entity " + std::to_string(eid) +
                                ", which is not live");
            continue;
        }
        ++report.rows_compared;
        const std::string got(row.text.value_or(std::string_view{}));
        const bool recovered = ev.contains("recovered") && ev["recovered"] == true;
        const bool text_ok = recovered ? core::to_hex(core::Sha256::of(got)) == ev["text_sha256"].get<std::string>()
                                       : got == it->second && row.text.has_value() == !it->second.empty();
        if (!text_ok) {
            ++report.text_mismatches;
            problem(report, "entity " + std::to_string(eid) + ": text digest differs");
        }
        const auto v2v = snap->vector(0, r);
        const float* v1v = src->get_vector(static_cast<EntityId>(eid));
        if (!v1v || v2v.size() != dim || std::memcmp(v2v.data(), v1v, dim * sizeof(float)) != 0) {
            ++report.vector_mismatches;
            problem(report, "entity " + std::to_string(eid) + ": vector bytes differ");
        }
    }
    if (row_of.size() != live.size()) {
        problem(report, std::to_string(live.size() - std::min<std::size_t>(live.size(), row_of.size())) +
                            " live row(s) missing from the written file");
    }

    // Exact top-k of sampled rows, both sides by entity.
    const std::size_t queries = std::min<std::size_t>(options.queries, live.size());
    for (std::size_t q = 0; q < queries; ++q) {
        const EntityId qe = live[q * live.size() / queries];
        const float* qv = src->get_vector(qe);
        if (!qv) continue;
        const std::span<const float> query(qv, dim);
        std::vector<Ranked> old_side, new_side;
        for (const EntityId e : live) {
            if (const float* v = src->get_vector(e))
                old_side.push_back({core::v2::exact_distance(metric, query, {v, dim}), e});
        }
        for (uint64_t r = 0; r < snap->rows(); ++r) {
            const auto v = snap->vector(0, r);
            if (v.empty()) continue;
            // A row without evidence was reported above; it still ranks, under no entity.
            new_side.push_back({core::v2::exact_distance(metric, query, v), entity_of[static_cast<std::size_t>(r)]});
        }
        ++report.topk_queries;
        if (top_k(std::move(old_side), options.top_k) != top_k(std::move(new_side), options.top_k)) {
            ++report.topk_mismatches;
            problem(report, "exact top-" + std::to_string(options.top_k) + " of entity " + std::to_string(qe) +
                                " differs");
        }
    }
    if (!report.ok()) return fail();
    snap = std::unexpected(std::string("closed"));  // close the staged file before it takes its name
    if (auto why = core::adopt_no_replace(staged, destination)) {
        problem(report, "the checked image could not take its name: " + *why);
        return report;
    }
    return report;
}

const MigrateCapabilities& migrate_capabilities() {
    static const MigrateCapabilities caps{
        {"rows", "text", "vectors", "evidence", "metadata", "profile", "identity"},
        {"curated_relations", "derived_relations", "tags", "notes", "assertions", "proposal_sets"},
        {"curated_relations", "tags", "notes", "assertions", "proposal_sets"},
    };
    return caps;
}

std::string migrate_json(const MigrateReport& r, const std::string& source, const std::string& destination,
                         bool dry_run, bool strict) {
    const auto& x = r.exported;
    util::JsonWriter w;
    w.begin_object();
    w.key("schema"); w.value("aprn.migrate/1");
    w.key("source"); w.value(source);
    w.key("destination"); w.value(destination);
    w.key("strict"); w.value(strict);
    w.key("dry_run"); w.value(dry_run);
    w.key("ok"); w.value(r.ok());
    w.key("live_rows"); w.value(r.live_rows);
    w.key("index_nodes"); w.value(r.index_nodes);
    w.key("rows_with_text"); w.value(r.rows_with_text);
    w.key("rows_without_text"); w.value(r.rows_without_text);
    w.key("intervals_checked"); w.value(r.intervals_checked);
    w.key("intervals_mismatched"); w.value(r.intervals_mismatched);
    w.key("identity");
    w.begin_object();
    w.key("lineage"); w.value(x.lineage_identity);
    w.key("text"); w.value(x.text_identity);
    w.end_object();
    w.key("profile"); w.value(x.profile_id);
    w.key("dimension"); w.value(static_cast<uint64_t>(x.dimension));
    w.key("metric"); w.value(x.metric);
    w.key("model"); w.value(x.model);
    w.key("bytes"); w.value(x.bytes);
    w.key("unavailable");
    w.begin_array();
    for (const auto& u : r.unavailable) w.value(u);
    w.end_array();
    const auto list = [&](const char* key, const std::vector<std::string>& v) {
        w.key(key);
        w.begin_array();
        for (const auto& s : v) w.value(s);
        w.end_array();
    };
    const auto& caps = migrate_capabilities();
    w.key("capabilities");
    w.begin_object();
    list("carries", caps.carries);
    list("omits", caps.omits);
    list("strict_refuses", caps.strict_refuses);
    w.end_object();
    w.key("compared"); w.value(r.compared);
    if (r.compared) {
        w.key("rows_compared"); w.value(r.rows_compared);
        w.key("text_mismatches"); w.value(r.text_mismatches);
        w.key("vector_mismatches"); w.value(r.vector_mismatches);
        w.key("topk_queries"); w.value(r.topk_queries);
        w.key("topk_mismatches"); w.value(r.topk_mismatches);
    }
    w.key("problems");
    w.begin_array();
    for (const auto& p : r.problems) w.value(p);
    w.end_array();
    w.end_object();
    return w.take();
}

} // namespace apeiron::systems
