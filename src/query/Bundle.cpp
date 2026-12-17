// src/query/Bundle.cpp — review bundles (spec v1.1 EXP-02)
#include "apeiron/core/AtomicFile.hpp"
#include "apeiron/query/Bundle.hpp"

#include "apeiron/core/Digest.hpp"
#include "apeiron/systems/Curation.hpp"
#include "apeiron/systems/Families.hpp"
#include "apeiron/systems/Lineage.hpp"
#include "apeiron/util/Json.hpp"

#include <confy/Value.hpp>

#include <fstream>
#include <map>
#include <sstream>

namespace apeiron::query::bundle {

namespace fs = std::filesystem;
using Json = confy::Value;

namespace {

constexpr const char* kSchema = "aprn.bundle/1";
constexpr const char* kReplayBranch = "bundle_replay";

std::string sha256_of(std::string_view bytes) { return core::to_hex(core::Sha256::of(bytes)); }

std::optional<std::string> slurp(const fs::path& p) {
    std::ifstream in(p, std::ios::binary);
    if (!in) return std::nullopt;
    std::ostringstream ss;
    ss << in.rdbuf();
    return ss.str();
}

struct Replay {
    Json result;   ///< The restored result
    Json context;  ///< The envelope's context
};

/// RESTORE the record `file` (in directory `dir`) on a fresh session.
std::expected<Replay, Error> replay(ArenaSession& session, const fs::path& dir, const std::string& file) {
    cql2::SessionOptions so;
    so.save_root = fs::absolute(dir);
    so.operation_prefix = "bundle";
    cql2::Session q(session, so);
    const auto run = q.run("RESTORE " + std::string(kReplayBranch) + " FROM " + util::json_quote(file), false);
    if (run.outcomes.empty()) return std::unexpected(Error{3, "the replay produced no result"});
    const auto& o = run.outcomes.back();
    Json env;
    try {
        env = Json::parse(o.json);
    } catch (const std::exception& e) {
        return std::unexpected(Error{3, std::string("the replay result is not JSON: ") + e.what()});
    }
    if (o.status == "ERROR") {
        const std::string msg = env.contains("error") && env["error"].contains("message")
                                    ? env["error"]["message"].get<std::string>()
                                    : o.code;
        const bool not_here = o.code == "REPLAY_UNAVAILABLE" || o.code == "RECORD_MISMATCH";
        return std::unexpected(Error{not_here ? 1 : (o.code == "NOT_FOUND" || o.code == "IO" ? 2 : 3),
                                     o.code + ": " + msg});
    }
    return Replay{env["result"], env["context"]};
}

std::string witness_id(const Json& w) {
    std::string roles;
    for (const auto& r : w["roles"]) roles += r.get<std::string>() + ",";
    return std::to_string(w["entity"].get<uint64_t>()) + " " + w["passage"].get<std::string>() + " " + roles;
}

}  // namespace

std::expected<Written, Error> write(ArenaSession& session, const fs::path& experiment, const fs::path& out_dir,
                                    const Options& options) {
    if (fs::exists(out_dir)) return std::unexpected(Error{2, out_dir.string() + " exists; a bundle goes to a new directory"});
    const auto record = slurp(experiment);
    if (!record) return std::unexpected(Error{2, "cannot read " + experiment.string()});
    const auto rep = replay(session, experiment.parent_path().empty() ? fs::path(".") : experiment.parent_path(),
                            experiment.filename().string());
    if (!rep) return std::unexpected(rep.error());
    const Json& r = rep->result;
    const std::string digest = "sha256:" + sha256_of(*record);
    if (r["digest"].get<std::string>() != digest)
        return std::unexpected(Error{3, "the record changed while it was replayed"});

    const auto lineage = systems::LineageIndex::load(session.arena_path());
    const auto families = systems::evidence_families(session);
    Written out;
    std::string lines;
    for (const auto& w : r["witnesses"]) {
        const auto entity = static_cast<EntityId>(w["entity"].get<uint64_t>());
        const auto node = session.node_of(entity);
        const std::string text = node ? session.get_text(*node) : std::string();
        const auto c = systems::cite(lineage, entity, text, options.check_source);
        const auto fam_name = families.family.find(entity);
        const std::string family = fam_name == families.family.end() ? std::string() : cql2::family_key(fam_name->second);
        const bool withheld =
            options.withhold &&
            cql2::filter_passes(*options.withhold,
                                cql2::FilterRow{[&] {
                                                    const auto t = systems::get_tags(session, entity);
                                                    return std::vector<std::string>(t.begin(), t.end());
                                                },
                                                [&] { return family; },
                                                [&] { return c.source ? c.source->label : std::string(); }});
        const bool shared = options.share_text && !withheld && node.has_value();
        util::JsonWriter j;
        j.begin_object();
        j.key("entity"); j.value(static_cast<uint64_t>(entity));
        j.key("passage"); j.value("passage:" + w["passage"].get<std::string>());
        j.key("roles");
        j.begin_array();
        for (const auto& role : w["roles"]) j.value(role.get<std::string>());
        j.end_array();
        j.key("citation"); j.value(systems::citation_status_name(c.status));
        j.key("source");
        if (c.source) {
            j.begin_object();
            j.key("label"); j.value(c.source->label);
            j.key("format"); j.value(c.source->format);
            j.key("sha256"); j.value(c.source->sha256);
            j.key("revision"); j.value(c.source->revision);
            j.key("record"); j.value(c.source->record);
            j.end_object();
        } else {
            j.null_value();
        }
        j.key("interval");
        if (c.passage) {
            j.begin_object();
            j.key("begin"); j.value(c.passage->begin);
            j.key("end"); j.value(c.passage->end);
            j.key("chunk"); j.value(c.passage->chunk);
            j.end_object();
        } else {
            j.null_value();
        }
        j.key("source_check"); j.value(c.source_check);
        j.key("family");
        if (family.empty()) j.null_value(); else j.value(family);
        j.key("text_sha256"); j.value(sha256_of(text));
        j.key("bytes"); j.value(static_cast<uint64_t>(text.size()));
        j.key("withheld"); j.value(withheld);
        if (shared) {
            j.key("text"); j.value(text);
        }
        j.end_object();
        lines += j.take() + "\n";
        ++out.witnesses;
        out.with_text += shared ? 1 : 0;
        out.withheld += withheld ? 1 : 0;
        out.unverified += c.status == systems::Citation::Status::Verified ? 0 : 1;
    }

    util::JsonWriter m;
    m.begin_object();
    m.key("schema"); m.value(kSchema);
    m.key("experiment");
    m.begin_object();
    m.key("file"); m.value("experiment.json");
    m.key("digest"); m.value(digest);
    m.key("saved_branch"); m.value(r["saved_branch"].get<std::string>());
    m.key("head"); m.value(r["head"].get<std::string>());
    m.key("operations"); m.value(r["operations"].get<uint64_t>());
    m.end_object();
    m.key("context");
    m.begin_object();
    for (const char* k : {"corpus", "snapshot", "projection"}) {
        m.key(k);
        m.value(rep->context.contains(k) ? rep->context[k].get<std::string>() : std::string());
    }
    m.end_object();
    m.key("share"); m.value(options.share_text ? "text" : "keys");
    m.key("withhold");
    if (options.withhold) {
        m.begin_object();
        m.key("terms"); m.value(cql2::filter_terms(*options.withhold));
        m.key("digest"); m.value(cql2::filter_digest(*options.withhold));
        m.end_object();
    } else {
        m.null_value();
    }
    m.key("counts");
    m.begin_object();
    m.key("witnesses"); m.value(static_cast<uint64_t>(out.witnesses));
    m.key("with_text"); m.value(static_cast<uint64_t>(out.with_text));
    m.key("withheld"); m.value(static_cast<uint64_t>(out.withheld));
    m.key("unverified"); m.value(static_cast<uint64_t>(out.unverified));
    m.end_object();
    m.key("files");
    m.begin_object();
    m.key("experiment.json"); m.value("sha256:" + sha256_of(*record));
    m.key("witnesses.jsonl"); m.value("sha256:" + sha256_of(lines));
    m.end_object();
    m.key("replay"); m.value("RESTORE name FROM \"experiment.json\" on the baseline in context, or aprn bundle --verify DIR -f ARENA");
    m.end_object();
    const std::string manifest = m.take() + "\n";

    std::error_code ec;
    fs::create_directories(out_dir, ec);
    if (ec) return std::unexpected(Error{3, "cannot create " + out_dir.string() + ": " + ec.message()});
    // Each file whole or not at all; the manifest, written last, names the
    // digests of the others.
    const auto put = [&](const char* name, const std::string& body) {
        return !core::publish_atomically(out_dir / name, std::as_bytes(std::span<const char>(body)));
    };
    if (!put("experiment.json", *record) || !put("witnesses.jsonl", lines) || !put("bundle.json", manifest))
        return std::unexpected(Error{3, "cannot write the bundle in " + out_dir.string()});
    out.digest = "sha256:" + sha256_of(manifest);
    return out;
}

std::expected<Verified, Error> verify(const fs::path& dir, ArenaSession* session) {
    const auto manifest_text = slurp(dir / "bundle.json");
    if (!manifest_text) return std::unexpected(Error{2, "no bundle.json in " + dir.string()});
    Json m;
    try {
        m = Json::parse(*manifest_text);
    } catch (const std::exception& e) {
        return std::unexpected(Error{2, std::string("bundle.json is not JSON: ") + e.what()});
    }
    if (!m.contains("schema") || m["schema"].get<std::string>() != kSchema)
        return std::unexpected(Error{2, std::string("bundle.json is not an ") + kSchema + " manifest"});
    Verified v;
    const auto problem = [&](std::string p) { v.problems.push_back(std::move(p)); };
    std::map<std::string, std::string> bodies;
    for (const char* name : {"experiment.json", "witnesses.jsonl"}) {
        const auto body = slurp(dir / name);
        if (!body) {
            problem(std::string(name) + " is missing");
            continue;
        }
        if (!m["files"].contains(name) || m["files"][name].get<std::string>() != "sha256:" + sha256_of(*body))
            problem(std::string(name) + " does not match its digest in bundle.json");
        bodies[name] = *body;
    }
    if (bodies.count("experiment.json") &&
        m["experiment"]["digest"].get<std::string>() != "sha256:" + sha256_of(bodies["experiment.json"]))
        problem("experiment.json is not the record the manifest names");
    std::vector<Json> witnesses;
    std::size_t with_text = 0, withheld = 0;
    const bool share_text = m["share"].get<std::string>() == "text";
    {
        std::istringstream in(bodies["witnesses.jsonl"]);
        std::size_t line_no = 0;
        for (std::string line; std::getline(in, line);) {
            ++line_no;
            Json w;
            try {
                w = Json::parse(line);
            } catch (const std::exception&) {
                problem("witnesses.jsonl:" + std::to_string(line_no) + " is not JSON");
                continue;
            }
            const bool held = w["withheld"].get<bool>();
            withheld += held ? 1 : 0;
            if (w.contains("text")) {
                ++with_text;
                const std::string text = w["text"].get<std::string>();
                if (held) problem("witness " + w["passage"].get<std::string>() + " is withheld but carries text");
                if (!share_text) problem("witness " + w["passage"].get<std::string>() + " carries text in a keys-only bundle");
                if (sha256_of(text) != w["text_sha256"].get<std::string>() || text.size() != w["bytes"].get<uint64_t>())
                    problem("witness " + w["passage"].get<std::string>() + ": its text does not match its digest");
            }
            witnesses.push_back(std::move(w));
        }
    }
    v.witnesses = witnesses.size();
    const auto& counts = m["counts"];
    if (counts["witnesses"].get<uint64_t>() != witnesses.size() || counts["with_text"].get<uint64_t>() != with_text ||
        counts["withheld"].get<uint64_t>() != withheld)
        problem("the counts in bundle.json do not match witnesses.jsonl");
    if (!session || !v.problems.empty()) return v;

    const auto rep = replay(*session, dir, "experiment.json");
    if (!rep) return std::unexpected(rep.error());
    v.replayed = true;
    const Json& r = rep->result;
    if (r["head"].get<std::string>() != m["experiment"]["head"].get<std::string>())
        problem("the replay reaches head " + r["head"].get<std::string>() + ", the bundle records " +
                m["experiment"]["head"].get<std::string>());
    std::vector<std::string> now, then;
    for (const auto& w : r["witnesses"]) now.push_back(witness_id(w));
    for (const auto& w : witnesses) {
        std::string roles;
        for (const auto& role : w["roles"]) roles += role.get<std::string>() + ",";
        const std::string key = w["passage"].get<std::string>();
        then.push_back(std::to_string(w["entity"].get<uint64_t>()) + " " +
                       (key.rfind("passage:", 0) == 0 ? key.substr(8) : key) + " " + roles);
    }
    if (now != then) problem("the replay's witnesses differ from the bundle's");
    for (const auto& w : witnesses) {
        const auto node = session->node_of(static_cast<EntityId>(w["entity"].get<uint64_t>()));
        const std::string text = node ? session->get_text(*node) : std::string();
        if (sha256_of(text) != w["text_sha256"].get<std::string>())
            problem("witness " + w["passage"].get<std::string>() + ": the arena's text changed since the bundle");
    }
    return v;
}

}  // namespace apeiron::query::bundle
