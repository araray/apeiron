// src/systems/ExportV2.cpp
// ============================================================================
// Apeiron — export a format 1 arena as a format 2 sealed snapshot (see
// ExportV2.hpp)
// ============================================================================

#include "apeiron/systems/ExportV2.hpp"

#include "apeiron/ArenaSession.hpp"
#include "apeiron/core/FormatV2.hpp"
#include "apeiron/core/Graph.hpp"
#include "apeiron/systems/Curation.hpp"
#include "apeiron/systems/Lineage.hpp"
#include "apeiron/systems/Proposals.hpp"

#include <confy/Value.hpp>

#include <set>
#include <tuple>

namespace apeiron::systems {

namespace {

std::optional<core::Sha256::Digest> from_hex(std::string_view hex) {
    if (hex.size() != 64) return std::nullopt;
    core::Sha256::Digest d{};
    const auto nibble = [](char c) -> int {
        if (c >= '0' && c <= '9') return c - '0';
        if (c >= 'a' && c <= 'f') return c - 'a' + 10;
        if (c >= 'A' && c <= 'F') return c - 'A' + 10;
        return -1;
    };
    for (std::size_t i = 0; i < 32; ++i) {
        const int hi = nibble(hex[2 * i]), lo = nibble(hex[2 * i + 1]);
        if (hi < 0 || lo < 0) return std::nullopt;
        d[i] = static_cast<uint8_t>(hi * 16 + lo);
    }
    return d;
}

const char* metric_name(core::simd::Metric m) {
    switch (m) {
    case core::simd::Metric::Cosine: return "cosine";
    case core::simd::Metric::IP:     return "ip";
    case core::simd::Metric::L2:     break;
    }
    return "l2";
}

bool curated(core::EdgeType t) noexcept {
    return t == core::EdgeType::Manual || t == core::EdgeType::Original;
}

} // namespace

std::expected<ExportV2Report, std::string> export_v2(const std::filesystem::path& source,
                                                     const std::filesystem::path& destination) {
    std::error_code ec;
    if (std::filesystem::exists(destination, ec))
        return std::unexpected(destination.string() + " already exists");
    ArenaSession::Options ro;
    ro.read_only = true;
    auto src = ArenaSession::open(source.string(), ro);
    if (!src) return std::unexpected("cannot open " + source.string());
    const auto& live = src->live_entities();
    if (live.empty()) return std::unexpected(source.string() + " has no live rows to export");

    ExportV2Report report;
    const uint32_t dim = src->hnsw().dim();
    report.dimension = dim;
    report.metric = metric_name(src->hnsw().metric());

    const auto lineage = LineageIndex::load(source);
    const auto recorded = last_recorded_run(source);

    core::v2::WriteSnapshot snap;
    snap.generation = 1;
    snap.source_schema = std::string(kEvidenceSchema);
    core::v2::WriteProfile profile;
    profile.dimension = dim;
    profile.metric = report.metric;
    if (recorded && recorded->profile) {
        profile.id = recorded->profile->id;
        profile.normalization = recorded->profile->normalization;
    }
    if (profile.id.empty()) profile.id = "aprn1-" + std::to_string(dim) + "-" + report.metric;
    report.profile_id = profile.id;
    profile.vectors.reserve(static_cast<std::size_t>(live.size()) * dim);

    for (uint32_t node = 0; node < live.size(); ++node) {
        const EntityId eid = live[node];
        const std::string text = src->get_text(node);
        const float* v = src->get_vector(eid);
        if (!v) return std::unexpected("entity " + std::to_string(eid) + " has no stored vector");
        profile.vectors.insert(profile.vectors.end(), v, v + dim);
        profile.row_map.push_back(node);

        const std::string text_hex = core::to_hex(core::Sha256::of(text));
        const auto cite_result = cite(lineage, eid, text);
        core::v2::WritePassage p;
        confy::Value ev = {{"entity", eid}, {"lineage", citation_status_name(cite_result.status)}};
        std::optional<core::Sha256::Digest> key, revision;
        if (cite_result.status == Citation::Status::Verified && cite_result.passage) {
            key = from_hex(cite_result.passage->passage);
            if (cite_result.source)
                revision = from_hex(cite_result.source->revision.empty() ? cite_result.source->sha256
                                                                         : cite_result.source->revision);
        }
        if (key && revision) {
            ++report.lineage_identity;
            ev["identity"] = "lineage";
            const auto& lp = *cite_result.passage;
            const auto& ls = *cite_result.source;
            ev["begin"] = lp.begin;
            ev["end"] = lp.end;
            ev["chunk"] = lp.chunk;
            ev["run"] = lp.run;
            ev["passage"] = lp.passage;
            ev["text_sha256"] = lp.text_sha256;
            confy::Value s = {{"label", ls.label}, {"format", ls.format}, {"sha256", ls.sha256},
                              {"bytes", ls.bytes}, {"revision", ls.revision.empty() ? ls.sha256 : ls.revision}};
            if (!ls.record.empty()) {
                s["record"] = ls.record;
                s["record_sha256"] = ls.record_sha256;
            }
            ev["source"] = s;
        } else {
            ++report.text_identity;
            ev["identity"] = "text";
            ev["text_sha256"] = text_hex;
            key = from_hex(passage_key(text_hex, 0, text.size(), text_hex));
            revision = core::Sha256::of(text);
        }
        p.digest = *key;
        p.revision = *revision;
        if (text.empty()) {
            ++report.absent_text;
        } else {
            p.text = text;
        }
        if (const auto meta = read_meta(*src, eid)) {
            try {
                ev["metadata"] = confy::Value::parse(*meta);
            } catch (const std::exception&) {
                ev["metadata_text"] = *meta;  // kept verbatim when it is not JSON
            }
        }
        if (const auto tags = get_tags(*src, eid); !tags.empty()) ++report.tagged_rows;
        report.notes += get_notes(*src, eid).size();
        p.source = snap.sources.size();
        snap.sources.push_back(ev.dump());
        snap.passages.push_back(std::move(p));
    }
    report.rows = snap.passages.size();
    snap.profiles.push_back(std::move(profile));

    // Explicit omissions.
    {
        std::set<std::tuple<uint32_t, uint32_t, uint8_t>> seen;
        const auto consider = [&](uint32_t a, const core::HalfEdge& e) {
            const uint32_t lo = std::min(a, e.target), hi = std::max(a, e.target);
            if (lo == hi || !seen.emplace(lo, hi, static_cast<uint8_t>(e.type)).second) return;
            if (curated(e.type)) ++report.curated_relations;
            else ++report.derived_relations;
        };
        src->graph().for_each_edge(consider);
        src->graph().for_each_suppressed(consider);
        if (auto ledger = load_assertions(*src)) report.assertions = ledger->all().size();
        if (auto proposals = load_proposals(*src)) report.proposal_sets = proposals->sets().size();
    }

    confy::Value extra = {
        {"build", {{"from", "aprn/1"},
                   {"identity", {{"lineage", report.lineage_identity}, {"text", report.text_identity}}},
                   {"absent_text", report.absent_text}}},
        {"omitted", {{"curated_relations", report.curated_relations},
                     {"derived_relations", report.derived_relations},
                     {"tagged_rows", report.tagged_rows},
                     {"notes", report.notes},
                     {"assertions", report.assertions},
                     {"proposal_sets", report.proposal_sets}}},
    };
    snap.extra_json = extra.dump();

    auto written = core::v2::write_sealed(destination, snap);
    if (!written) return std::unexpected(written.error());
    report.bytes = written->bytes;
    report.sections = written->sections;
    report.manifest_sha = written->manifest_sha;
    return report;
}

} // namespace apeiron::systems
