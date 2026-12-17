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
#include "apeiron/systems/Ingest.hpp"
#include "apeiron/systems/Lineage.hpp"
#include "apeiron/systems/Proposals.hpp"

#include <confy/Value.hpp>

#include <fstream>
#include <iterator>
#include <map>
#include <set>
#include <tuple>
#include <unordered_map>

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

/// The source streams as the ingest's readers derive them today, read once
/// per file and found by digest.
class SourceTruth {
public:
    struct Lookup {
        std::string outcome;            ///< "found", "changed", "missing" or "unchecked"
        const std::string* stream = nullptr;
    };

    Lookup find(const LineageSource& src) {
        if (src.label.empty()) return {"unchecked"};  // in-memory ("inline") input
        const std::string key = src.format + "\n" + src.label;
        auto it = files_.find(key);
        if (it == files_.end()) it = files_.emplace(key, load(src)).first;
        const File& f = it->second;
        if (f.state != "read") return {f.state};
        const auto s = f.streams.find(src.sha256);
        if (s == f.streams.end()) return {"changed"};
        return {"found", &s->second};
    }

private:
    struct File {
        std::string state;  ///< "read", "missing" or "unchecked"
        std::unordered_map<std::string, std::string> streams;  ///< digest hex -> stream
    };

    static void add(File& f, std::string s) {
        auto hex = core::to_hex(core::Sha256::of(s));
        f.streams.emplace(std::move(hex), std::move(s));
    }

    static File load(const LineageSource& src) {
        File f;
        std::error_code ec;
        if (!std::filesystem::is_regular_file(src.label, ec)) {
            f.state = "missing";
            return f;
        }
        static const std::map<std::string, InputFormat, std::less<>> kFormats = {
            {"plain", InputFormat::PlainText}, {"csv", InputFormat::CSV},       {"jsonl", InputFormat::JSONL},
            {"markdown", InputFormat::Markdown}, {"html", InputFormat::HTML}, {"json", InputFormat::JSON},
            {"pdf", InputFormat::PDF}};
        const auto fmt = kFormats.find(src.format);
        if (fmt == kFormats.end()) {
            f.state = "unchecked";
            return f;
        }
        if (fmt->second == InputFormat::PlainText) {
            // A plain-text file is its own stream.
            std::ifstream in(src.label, std::ios::binary);
            add(f, std::string((std::istreambuf_iterator<char>(in)), {}));
            f.state = "read";
            return f;
        }
        bool read = false;
        if (auto docs = read_documents(src.label, fmt->second)) {
            read = true;
            for (auto& d : *docs) add(f, std::move(d));
        }
        if (fmt->second == InputFormat::CSV || fmt->second == InputFormat::JSONL ||
            fmt->second == InputFormat::JSON) {
            std::vector<IngestRejection> rejected;  // partial: the readable rows still count
            if (auto docs = read_structured_documents(src.label, fmt->second, {}, &rejected)) {
                read = true;
                for (auto& d : *docs) add(f, std::move(d.text));
            }
        }
        f.state = read ? "read" : "unchecked";  // e.g. a PDF without pdftotext
        return f;
    }

    std::unordered_map<std::string, File> files_;
};

bool curated(core::EdgeType t) noexcept {
    return t == core::EdgeType::Manual || t == core::EdgeType::Original;
}

} // namespace

std::expected<ExportV2Report, std::string> export_v2(const std::filesystem::path& source,
                                                     const std::filesystem::path& destination,
                                                     const ExportV2Options& options) {
    const bool check = options.check_source || options.recover;
    SourceTruth truth;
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
        profile.model = recorded->profile->model;
    }
    if (profile.model.empty()) profile.model = "legacy_unknown";
    report.model = profile.model;
    if (profile.id.empty()) profile.id = "aprn1-" + std::to_string(dim) + "-" + report.metric;
    report.profile_id = profile.id;
    profile.vectors.reserve(static_cast<std::size_t>(live.size()) * dim);

    for (uint32_t node = 0; node < live.size(); ++node) {
        const EntityId eid = live[node];
        const std::string arena_text = src->get_text(node);
        const float* v = src->get_vector(eid);
        if (!v) return std::unexpected("entity " + std::to_string(eid) + " has no stored vector");
        profile.vectors.insert(profile.vectors.end(), v, v + dim);
        profile.row_map.push_back(node);

        const auto cite_result = cite(lineage, eid, arena_text);
        core::v2::WritePassage p;
        confy::Value ev = {{"entity", eid}, {"lineage", citation_status_name(cite_result.status)}};

        // Source truth: the recorded stream, re-derived, at the recorded range.
        std::string text = arena_text;
        bool recovered = false;
        if (check) {
            std::string outcome = "unchecked";
            if (cite_result.passage && cite_result.source) {
                const auto& lp = *cite_result.passage;
                const auto found = truth.find(*cite_result.source);
                outcome = found.outcome;
                if (found.stream) {
                    const std::string& stream = *found.stream;
                    if (lp.begin > lp.end || lp.end > stream.size()) {
                        outcome = "changed";
                    } else {
                        const std::string slice = stream.substr(lp.begin, lp.end - lp.begin);
                        outcome = slice == arena_text ? "matches" : "differs";
                        if (outcome == "differs" && options.recover &&
                            core::to_hex(core::Sha256::of(slice)) == lp.text_sha256) {
                            ev["arena_text_sha256"] = core::to_hex(core::Sha256::of(arena_text));
                            text = slice;
                            recovered = true;
                        }
                    }
                }
            }
            ev["source_check"] = outcome;
            if (outcome == "matches") ++report.source_matches;
            else if (outcome == "differs") ++report.source_differs;
            else if (outcome == "changed") ++report.source_changed;
            else if (outcome == "missing") ++report.source_missing;
            else ++report.source_unchecked;
            if (recovered) {
                ++report.recovered;
                ev["recovered"] = true;
            }
        }
        const std::string text_hex = core::to_hex(core::Sha256::of(text));

        std::optional<core::Sha256::Digest> key, revision;
        if ((cite_result.status == Citation::Status::Verified || recovered) && cite_result.passage) {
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
    if (check) {
        extra["build"]["source_check"] = {{"matches", report.source_matches},
                                          {"differs", report.source_differs},
                                          {"changed", report.source_changed},
                                          {"missing", report.source_missing},
                                          {"unchecked", report.source_unchecked},
                                          {"recovered", report.recovered}};
    }
    snap.extra_json = extra.dump();

    if (options.dry_run) {
        auto image = core::v2::encode(snap);
        if (!image) return std::unexpected(image.error());
        const auto v = core::v2::verify(*image, core::v2::Level::Lazy);
        report.bytes = image->size();
        report.sections = v.entries.size();
        report.manifest_sha = v.header.manifest_sha;
        return report;
    }
    auto written = core::v2::write_sealed(destination, snap);
    if (!written) return std::unexpected(written.error());
    report.bytes = written->bytes;
    report.sections = written->sections;
    report.manifest_sha = written->manifest_sha;
    return report;
}

} // namespace apeiron::systems
