// src/systems/Lineage.cpp
// ============================================================================
// Apeiron — ingest lineage and citations. See Lineage.hpp.
// ============================================================================

#include "apeiron/systems/Lineage.hpp"

#include "apeiron/core/Digest.hpp"
#include "apeiron/systems/Ingest.hpp"
#include "apeiron/util/Json.hpp"

#include <confy/Config.hpp>

#include <fstream>
#include <iterator>
#include <sstream>

namespace apeiron::systems {

namespace {

std::string source_key(const std::string& run, uint32_t index)
{
    return run + "/" + std::to_string(index);
}

std::string source_line(const std::string& run, const LineageSource& s)
{
    util::JsonWriter w;
    w.begin_object();
    w.key("kind");   w.value("source");
    w.key("run");    w.value(run);
    w.key("index");  w.value(s.index);
    w.key("label");  w.value(s.label);
    w.key("format"); w.value(s.format);
    w.key("sha256"); w.value(s.sha256);
    w.key("bytes");  w.value(s.bytes);
    w.key("revision"); w.value(s.revision.empty() ? s.sha256 : s.revision);
    if (!s.record.empty()) {
        w.key("record");        w.value(s.record);
        w.key("record_sha256"); w.value(s.record_sha256);
    }
    w.end_object();
    return w.take();
}

std::string passage_line(const LineagePassage& p)
{
    util::JsonWriter w;
    w.begin_object();
    w.key("kind");        w.value("passage");
    w.key("run");         w.value(p.run);
    w.key("entity");      w.value(static_cast<uint64_t>(p.entity));
    w.key("source");      w.value(p.source);
    w.key("chunk");       w.value(p.chunk);
    w.key("begin");       w.value(p.begin);
    w.key("end");         w.value(p.end);
    w.key("text_sha256"); w.value(p.text_sha256);
    w.key("passage");     w.value(p.passage);
    w.end_object();
    return w.take();
}

void write_source(util::JsonWriter& w, const LineageSource& s)
{
    w.begin_object();
    w.key("index");  w.value(s.index);
    w.key("label");  w.value(s.label);
    w.key("format"); w.value(s.format);
    w.key("sha256"); w.value(s.sha256);
    w.key("bytes");  w.value(s.bytes);
    w.key("revision"); w.value(s.revision.empty() ? s.sha256 : s.revision);
    if (!s.record.empty()) {
        w.key("record");        w.value(s.record);
        w.key("record_sha256"); w.value(s.record_sha256);
    }
    w.end_object();
}

} // namespace

std::filesystem::path lineage_path(const std::filesystem::path& arena_path)
{
    std::filesystem::path p = arena_path;
    p += ".lineage.jsonl";
    return p;
}

std::string source_revision(std::string_view text, std::string_view metadata_json,
                            std::span<const float> embedding)
{
    const std::string text_digest = core::to_hex(core::Sha256::of(text));
    if (metadata_json.empty() && embedding.empty()) return text_digest;
    std::string meta(metadata_json);
    try {
        meta = confy::Value::parse(metadata_json).dump();  // sorted keys
    } catch (const std::exception&) {
        // Not JSON: its bytes are its identity.
    }
    core::FramedDigest d(kSourceRevisionTag);
    d.bytes(text_digest).bytes(meta).u64(embedding.size());
    d.bytes(std::string_view(reinterpret_cast<const char*>(embedding.data()),
                             embedding.size_bytes()));
    return core::to_hex(d.finish());
}

std::string passage_key(std::string_view stream_sha256_hex, uint64_t begin, uint64_t end,
                        std::string_view text_sha256_hex)
{
    core::FramedDigest d(kPassageTag);
    d.bytes(stream_sha256_hex).u64(begin).u64(end).bytes(text_sha256_hex);
    return core::to_hex(d.finish());
}

void make_run_key(LineageRun& run)
{
    core::FramedDigest d(kRunTag);
    d.bytes(kLineageSchema).bytes(kNormalizationPolicy).bytes(run.provider).u64(run.dim);
    d.u64(run.chunk_size).u64(run.chunk_overlap).u64(run.min_chunk_len);
    d.u64(run.sources.size());
    for (const auto& s : run.sources) d.bytes(s.sha256);
    // Revisions that differ from the text digest (sources with fields):
    // absent for text-only runs, so their keys are unchanged.
    for (const auto& s : run.sources) {
        if (!s.revision.empty() && s.revision != s.sha256) d.u64(s.index).bytes(s.revision);
    }
    if (run.partial) {  // absent for complete runs, so their keys are unchanged
        d.bytes("partial").u64(run.rejections.size());
        for (const auto& r : run.rejections) d.bytes(r.source).bytes(r.key);
    }
    if (run.profile && !run.profile->model.empty()) {  // undeclared: key unchanged
        d.bytes("model").bytes(run.profile->model);
    }
    run.run = core::to_hex(d.finish());
    for (auto& p : run.passages) p.run = run.run;
}

void fill_profile_id(RepresentationProfile& profile)
{
    core::FramedDigest d(kProfileTag);
    d.bytes(profile.producer).bytes(profile.model).u64(profile.dim);
    d.bytes(profile.scalar).bytes(profile.metric).bytes(profile.normalization);
    profile.id = core::to_hex(d.finish());
}

std::optional<std::string> profile_drift(const RepresentationProfile& recorded,
                                         const RepresentationProfile& current)
{
    if (recorded.dim != current.dim) {
        return "dimension " + std::to_string(recorded.dim) + " vs " +
               std::to_string(current.dim);
    }
    if (recorded.scalar != current.scalar) {
        return "scalar format " + recorded.scalar + " vs " + current.scalar;
    }
    if (recorded.metric != current.metric) {
        return "metric " + recorded.metric + " vs " + current.metric;
    }
    // "as-produced" says nothing (a callback cannot know): compare only
    // two known normalizations.
    if (recorded.normalization != kNormalizationUnknown &&
        current.normalization != kNormalizationUnknown &&
        recorded.normalization != current.normalization) {
        return "normalization " + recorded.normalization + " vs " + current.normalization;
    }
    if (!recorded.model.empty() && !current.model.empty()) {
        if (recorded.model != current.model) {
            return "model \"" + recorded.model + "\" vs \"" + current.model + "\"";
        }
        return std::nullopt;
    }
    if (recorded.producer != current.producer) {
        return "producer " + recorded.producer + " vs " + current.producer;
    }
    if (recorded.model != current.model) {
        // One side declared a model and the other did not: same producer,
        // but nothing says it is the same model.
        return "model \"" + (recorded.model.empty() ? std::string("(undeclared)") : recorded.model) +
               "\" vs \"" + (current.model.empty() ? std::string("(undeclared)") : current.model) +
               "\"";
    }
    return std::nullopt;
}

namespace {

std::optional<std::string> read_ledger_bytes(const std::filesystem::path& arena_path)
{
    std::ifstream in(lineage_path(arena_path), std::ios::binary);
    if (!in) return std::nullopt;
    return std::string((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
}

uint64_t digest_of(std::string_view bytes)
{
    const auto digest = core::Sha256::of(bytes);
    uint64_t v = 0;
    for (std::size_t i = 0; i < 8; ++i) v = (v << 8) | static_cast<uint8_t>(digest[i]);
    return v == 0 ? 1 : v;
}

std::optional<RecordedRun> last_run_in(std::istream& in)
{
    std::optional<RecordedRun> last;
    std::string line;
    while (std::getline(in, line)) {
        // Run heads only: passage and source lines are not parsed.
        if (line.rfind("{\"kind\":\"run\"", 0) != 0) continue;
        try {
            const auto v = confy::Value::parse(line);
            RecordedRun r;
            r.provider = v.at("provider").get<std::string>();
            r.dim = v.at("dim").get<uint32_t>();
            if (v.contains("profile")) {
                const auto& p = v.at("profile");
                RepresentationProfile pr;
                pr.id = p.at("id").get<std::string>();
                pr.producer = p.at("producer").get<std::string>();
                pr.model = p.at("model").get<std::string>();
                pr.dim = p.at("dim").get<uint32_t>();
                pr.scalar = p.at("scalar").get<std::string>();
                pr.metric = p.at("metric").get<std::string>();
                pr.normalization = p.at("normalization").get<std::string>();
                r.profile = std::move(pr);
            }
            last = std::move(r);
        } catch (const std::exception&) {
            // A malformed head is not evidence of a profile: skip it.
        }
    }
    return last;
}

std::vector<RecordedRunSources> runs_in(std::istream& in)
{
    std::vector<RecordedRunSources> runs;
    std::unordered_map<std::string, std::size_t> at;
    std::string line;
    while (std::getline(in, line)) {
        const bool head = line.rfind("{\"kind\":\"run\"", 0) == 0;
        const bool source = line.rfind("{\"kind\":\"source\"", 0) == 0;
        if (!head && !source) continue;
        try {
            const auto v = confy::Value::parse(line);
            const std::string run = v.at("run").get<std::string>();
            if (head) {
                RecordedRunSources r;
                r.run = run;
                r.provider = v.at("provider").get<std::string>();
                const auto& c = v.at("chunker");
                r.chunk_size = c.at("size").get<uint32_t>();
                r.chunk_overlap = c.at("overlap").get<uint32_t>();
                r.min_chunk_len = c.at("min").get<uint32_t>();
                if (v.contains("graph")) {
                    r.graph_k = v.at("graph").at("k").get<uint32_t>();
                    r.graph_self_policy = v.at("graph").value("self_policy", std::string("window"));
                }
                if (v.contains("profile")) {
                    const auto& p = v.at("profile");
                    RepresentationProfile pr;
                    pr.id = p.at("id").get<std::string>();
                    pr.producer = p.at("producer").get<std::string>();
                    pr.model = p.at("model").get<std::string>();
                    pr.dim = p.at("dim").get<uint32_t>();
                    pr.scalar = p.at("scalar").get<std::string>();
                    pr.metric = p.at("metric").get<std::string>();
                    pr.normalization = p.at("normalization").get<std::string>();
                    r.profile = std::move(pr);
                }
                // A repeated key (the same run replayed) keeps one entry.
                if (at.emplace(run, runs.size()).second) runs.push_back(std::move(r));
            } else if (const auto it = at.find(run); it != at.end()) {
                runs[it->second].source_digests.push_back(
                    v.contains("revision") ? v.at("revision").get<std::string>()
                                           : v.at("sha256").get<std::string>());
            }
        } catch (const std::exception&) {
            // A malformed line is no evidence of a published source.
        }
    }
    return runs;
}

}  // namespace

std::optional<RecordedRun> last_recorded_run(const std::filesystem::path& arena_path)
{
    std::ifstream in(lineage_path(arena_path), std::ios::binary);
    if (!in) return std::nullopt;
    return last_run_in(in);
}

std::vector<RecordedRunSources> recorded_runs(const std::filesystem::path& arena_path)
{
    std::ifstream in(lineage_path(arena_path), std::ios::binary);
    if (!in) return {};
    return runs_in(in);
}

LedgerRead read_ledger(const std::filesystem::path& arena_path, uint64_t bound_digest)
{
    LedgerRead r;
    auto bytes = read_ledger_bytes(arena_path);
    const std::string where = lineage_path(arena_path).string();
    if (bound_digest == 0) {
        r.trust = bytes ? LedgerTrust::Unbound : LedgerTrust::None;
    } else if (!bytes) {
        r.trust = LedgerTrust::Missing;
        r.problem = where + " is missing, but this arena recorded one";
    } else if (digest_of(*bytes) != bound_digest) {
        r.trust = LedgerTrust::Mismatch;
        r.problem = where + " does not match the ledger this arena last recorded (copied from "
                            "another arena, edited, or stale)";
    } else {
        r.trust = LedgerTrust::Verified;
    }
    if (bytes) r.bytes = std::move(*bytes);
    return r;
}

std::vector<RecordedRunSources> recorded_runs(const LedgerRead& ledger)
{
    if (!ledger.usable()) return {};
    std::istringstream in(ledger.bytes);
    return runs_in(in);
}

std::optional<RecordedRun> last_recorded_run(const LedgerRead& ledger)
{
    if (!ledger.usable()) return std::nullopt;
    std::istringstream in(ledger.bytes);
    return last_run_in(in);
}

std::string_view ledger_trust_name(LedgerTrust t)
{
    switch (t) {
    case LedgerTrust::Verified: return "verified";
    case LedgerTrust::Unbound:  return "unbound";
    case LedgerTrust::None:     return "none";
    case LedgerTrust::Missing:  return "missing";
    case LedgerTrust::Mismatch: return "mismatch";
    }
    return "unknown";
}

ResumePlan plan_resume(const std::vector<RecordedRunSources>& runs, uint32_t chunk_size,
                       uint32_t chunk_overlap, uint32_t min_chunk_len,
                       const RepresentationProfile& profile,
                       const std::vector<std::string>& source_digests)
{
    ResumePlan plan;
    plan.skip.assign(source_digests.size(), false);
    if (runs.empty()) return plan;

    const auto difference = [&](const RecordedRunSources& r) -> std::optional<std::string> {
        if (r.chunk_size != chunk_size || r.chunk_overlap != chunk_overlap ||
            r.min_chunk_len != min_chunk_len) {
            return "chunker size/overlap/min " + std::to_string(r.chunk_size) + "/" +
                   std::to_string(r.chunk_overlap) + "/" + std::to_string(r.min_chunk_len) +
                   " vs " + std::to_string(chunk_size) + "/" + std::to_string(chunk_overlap) +
                   "/" + std::to_string(min_chunk_len);
        }
        if (r.profile) return profile_drift(*r.profile, profile);
        if (r.provider != profile.producer) {
            return "producer " + r.provider + " vs " + profile.producer;
        }
        return std::nullopt;
    };
    if (const auto diff = difference(runs.back())) {
        plan.refusal = "resume refused: this run differs from the arena's last run (" + *diff +
                       "); its recorded sources were not produced the same way (spec ING-03). "
                       "Ingest without --resume into a new arena";
        return plan;
    }
    // Each recorded occurrence vouches for one input occurrence.
    std::unordered_map<std::string, std::vector<std::size_t>> recorded;  // revision -> runs
    for (std::size_t i = runs.size(); i-- > 0;) {
        if (difference(runs[i])) continue;
        for (const auto& d : runs[i].source_digests) recorded[d].push_back(i);
    }
    std::vector<bool> receipt(runs.size(), false);
    for (std::size_t i = 0; i < source_digests.size(); ++i) {
        const auto it = recorded.find(source_digests[i]);
        if (it == recorded.end() || it->second.empty()) continue;
        plan.skip[i] = true;
        ++plan.skipped;
        receipt[it->second.back()] = true;  // earliest run first
        it->second.pop_back();
    }
    for (std::size_t i = 0; i < runs.size(); ++i) {
        if (receipt[i]) plan.receipts.push_back(runs[i].run);
    }
    return plan;
}

bool append_lineage(const std::filesystem::path& arena_path, const LineageRun& run,
                    std::string* error)
{
    util::JsonWriter head;
    head.begin_object();
    head.key("kind");          head.value("run");
    head.key("schema");        head.value(kLineageSchema);
    head.key("run");           head.value(run.run);
    head.key("normalization"); head.value(kNormalizationPolicy);
    head.key("chunker");
    head.begin_object();
    head.key("policy");  head.value(kChunkPolicy);
    head.key("size");    head.value(run.chunk_size);
    head.key("overlap"); head.value(run.chunk_overlap);
    head.key("min");     head.value(run.min_chunk_len);
    head.end_object();
    head.key("provider"); head.value(run.provider);
    head.key("dim");      head.value(run.dim);
    head.key("sources");  head.value(static_cast<uint64_t>(run.sources.size()));
    head.key("passages"); head.value(static_cast<uint64_t>(run.passages.size()));
    if (run.graph_k) {
        // Ingest's k-NN graph searches k candidates and drops the row: the
        // legacy window.
        head.key("graph");
        head.begin_object();
        head.key("k");           head.value(*run.graph_k);
        head.key("self_policy"); head.value("window");
        head.end_object();
    }
    if (run.partial) {
        head.key("partial");  head.value(true);
        head.key("rejected"); head.value(static_cast<uint64_t>(run.rejections.size()));
    }
    if (run.profile) {
        const RepresentationProfile& pr = *run.profile;
        head.key("profile");
        head.begin_object();
        head.key("id");            head.value(pr.id);
        head.key("producer");      head.value(pr.producer);
        head.key("model");         head.value(pr.model);
        head.key("dim");           head.value(pr.dim);
        head.key("scalar");        head.value(pr.scalar);
        head.key("metric");        head.value(pr.metric);
        head.key("normalization"); head.value(pr.normalization);
        head.end_object();
    }
    head.end_object();

    // One buffered write: a run is appended whole or the write fails.
    std::string buffer = head.take() + "\n";
    for (const auto& s : run.sources) buffer += source_line(run.run, s) + "\n";
    for (const auto& p : run.passages) buffer += passage_line(p) + "\n";
    for (const auto& r : run.rejections) {
        util::JsonWriter w;
        w.begin_object();
        w.key("kind");   w.value("rejection");
        w.key("run");    w.value(run.run);
        w.key("source"); w.value(r.source);
        w.key("key");    w.value(r.key);
        w.key("stage");  w.value(r.stage);
        w.key("reason"); w.value(r.reason);
        w.end_object();
        buffer += w.take() + "\n";
    }

    std::ofstream out(lineage_path(arena_path), std::ios::app | std::ios::binary);
    if (out) out << buffer;
    out.flush();
    if (!out) {
        if (error) *error = "cannot append to " + lineage_path(arena_path).string();
        return false;
    }
    return true;
}

uint64_t ledger_digest(const std::filesystem::path& arena_path)
{
    const auto bytes = read_ledger_bytes(arena_path);
    return bytes ? digest_of(*bytes) : 0;
}

LineageIndex LineageIndex::load(const std::filesystem::path& arena_path)
{
    LineageIndex index;
    std::ifstream in(lineage_path(arena_path), std::ios::binary);
    if (!in) return index;
    index.present_ = true;
    std::string line;
    while (std::getline(in, line)) {
        if (line.empty()) continue;
        try {
            const auto v = confy::Value::parse(line);
            const std::string kind = v.at("kind").get<std::string>();
            if (kind == "run") {
                ++index.runs_;
            } else if (kind == "rejection") {
                // ING-01 ledger rows: well-formed, nothing to index.
            } else if (kind == "source") {
                LineageSource s;
                s.index = v.at("index").get<uint32_t>();
                s.label = v.at("label").get<std::string>();
                s.format = v.at("format").get<std::string>();
                s.sha256 = v.at("sha256").get<std::string>();
                s.bytes = v.at("bytes").get<uint64_t>();
                s.revision = v.contains("revision") ? v.at("revision").get<std::string>()
                                                    : s.sha256;
                if (v.contains("record") && v.contains("record_sha256")) {
                    s.record = v.at("record").get<std::string>();
                    s.record_sha256 = v.at("record_sha256").get<std::string>();
                }
                index.sources_[source_key(v.at("run").get<std::string>(), s.index)] = s;
            } else if (kind == "passage") {
                LineagePassage p;
                p.run = v.at("run").get<std::string>();
                p.entity = v.at("entity").get<uint64_t>();
                p.source = v.at("source").get<uint32_t>();
                p.chunk = v.at("chunk").get<uint32_t>();
                p.begin = v.at("begin").get<uint64_t>();
                p.end = v.at("end").get<uint64_t>();
                p.text_sha256 = v.at("text_sha256").get<std::string>();
                p.passage = v.at("passage").get<std::string>();
                index.passages_[p.entity] = std::move(p);  // later runs win
            } else {
                ++index.skipped_;
            }
        } catch (const std::exception&) {
            ++index.skipped_;
        }
    }
    return index;
}

const LineagePassage* LineageIndex::find(EntityId entity) const
{
    const auto it = passages_.find(entity);
    return it == passages_.end() ? nullptr : &it->second;
}

const LineageSource* LineageIndex::source(const LineagePassage& p) const
{
    const auto it = sources_.find(source_key(p.run, p.source));
    return it == sources_.end() ? nullptr : &it->second;
}

const char* citation_status_name(Citation::Status s) noexcept
{
    switch (s) {
        case Citation::Status::Verified: return "verified";
        case Citation::Status::Stale:    return "stale";
        case Citation::Status::Unknown:  return "unknown";
    }
    return "unknown";
}

Citation cite(const LineageIndex& index, EntityId entity, std::string_view arena_text,
              bool check_source)
{
    Citation c;
    if (!index.present()) {
        c.detail = "no lineage companion beside this arena";
        return c;
    }
    const LineagePassage* p = index.find(entity);
    if (!p) {
        c.detail = "no lineage recorded for this entity";
        return c;
    }
    c.passage = *p;
    if (const LineageSource* s = index.source(*p)) c.source = *s;

    if (core::to_hex(core::Sha256::of(arena_text)) == p->text_sha256) {
        c.status = Citation::Status::Verified;
        c.detail = "arena text matches the recorded passage";
    } else {
        c.status = Citation::Status::Stale;
        c.detail = "arena text differs from the recorded passage (entity deleted or reused)";
    }

    if (!check_source || !c.source || c.source->label.empty()) return c;
    const std::string& fmt = c.source->format;
    if (fmt == "plain") {
        // A plain-text file is its own stream.
        std::ifstream in(c.source->label, std::ios::binary);
        if (!in) {
            c.source_check = "missing";
        } else {
            const std::string bytes((std::istreambuf_iterator<char>(in)), {});
            c.source_check =
                core::to_hex(core::Sha256::of(bytes)) == c.source->sha256 ? "matches" : "changed";
        }
    } else if (fmt == "markdown" || fmt == "html" || fmt == "pdf") {
        // One extracted stream per file: re-derive it with the reader the
        // ingest used and compare digests. An extractor that cannot run
        // here (no pdftotext) leaves the check "unchecked".
        std::error_code ec;
        if (!std::filesystem::exists(c.source->label, ec)) {
            c.source_check = "missing";
            return c;
        }
        const InputFormat f = fmt == "markdown" ? InputFormat::Markdown
                            : fmt == "html"     ? InputFormat::HTML
                                                : InputFormat::PDF;
        auto streams = read_documents(c.source->label, f);
        if (!streams) return c;
        c.source_check = "changed";
        for (const auto& s : *streams) {
            if (core::to_hex(core::Sha256::of(s)) == c.source->sha256) {
                c.source_check = "matches";
                break;
            }
        }
    } else if ((fmt == "csv" || fmt == "jsonl" || fmt == "json") && !c.source->record.empty()) {
        // A row stream: re-read the one input record it came from (key and
        // raw-record digest recorded at ingest). Ledgers from before record
        // keys leave the check "unchecked".
        std::error_code ec;
        if (!std::filesystem::exists(c.source->label, ec)) {
            c.source_check = "missing";
            return c;
        }
        const InputFormat f = fmt == "csv" ? InputFormat::CSV
                            : fmt == "jsonl" ? InputFormat::JSONL
                                             : InputFormat::JSON;
        auto records = source_records(c.source->label, f);
        if (!records) return c;
        c.source_check = "changed";
        for (const auto& r : *records) {
            if (r.key == c.source->record) {
                if (r.sha256 == c.source->record_sha256) c.source_check = "matches";
                break;
            }
        }
    }
    return c;
}

std::string citation_json(EntityId entity, const Citation& c)
{
    util::JsonWriter w;
    w.begin_object();
    w.key("entity"); w.value(static_cast<uint64_t>(entity));
    w.key("status"); w.value(citation_status_name(c.status));
    w.key("detail"); w.value(c.detail);
    if (c.passage) {
        w.key("passage");     w.value(c.passage->passage);
        w.key("run");         w.value(c.passage->run);
        w.key("begin");       w.value(c.passage->begin);
        w.key("end");         w.value(c.passage->end);
        w.key("chunk");       w.value(c.passage->chunk);
        w.key("text_sha256"); w.value(c.passage->text_sha256);
    }
    if (c.source) {
        w.key("source");
        write_source(w, *c.source);
    }
    w.key("source_check"); w.value(c.source_check);
    w.end_object();
    return w.take();
}

} // namespace apeiron::systems
