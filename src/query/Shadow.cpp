// src/query/Shadow.cpp — shadow mode and the retrieval ablations (arms C–H)
#include "apeiron/query/Shadow.hpp"

#include "apeiron/query/Cql2Session.hpp"
#include "apeiron/systems/Packet.hpp"
#include "apeiron/util/Json.hpp"

#include <confy/Value.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <ostream>
#include <regex>
#include <set>

namespace apeiron::query::shadow {

using Json = confy::Value;

namespace {

const std::regex kPassage("^passage:[0-9a-f]{64}$");
const std::regex kWithheld("^(family|passage):[0-9a-f]{64}$");

std::expected<std::vector<std::string>, std::string> keys(const Json& v, const std::string& field, const std::regex& re) {
    if (!v.is_array()) return std::unexpected(field + " must be an array of keys");
    std::vector<std::string> out;
    std::set<std::string> seen;
    for (const auto& k : v) {
        if (!k.is_string() || !std::regex_match(k.get<std::string>(), re))
            return std::unexpected(field + ": " + k.dump() + " is not a valid key");
        if (!seen.insert(k.get<std::string>()).second)
            return std::unexpected(field + ": " + k.get<std::string>() + " is repeated");
        out.push_back(k.get<std::string>());
    }
    return out;
}

std::optional<double> mean(const std::vector<double>& v) {
    if (v.empty()) return std::nullopt;
    double s = 0;
    for (const double x : v) s += x;
    return s / static_cast<double>(v.size());
}

Json opt(const std::optional<double>& v) { return v ? Json(*v) : Json(nullptr); }
Json opt(const std::optional<bool>& v) { return v ? Json(*v) : Json(nullptr); }

std::string join(const std::vector<std::string>& ks) {
    std::string out;
    for (const auto& k : ks) out += (out.empty() ? "" : ",") + k;
    return out;
}

}  // namespace

std::expected<Task, std::string> parse_task(std::string_view line) {
    Json j;
    try {
        j = Json::parse(line);
    } catch (const std::exception& e) {
        return std::unexpected(std::string("not JSON: ") + e.what());
    }
    if (!j.is_object()) return std::unexpected("a task is a JSON object");
    static const std::set<std::string> known = {"schema", "id",      "question", "relevant",
                                                "facets", "against", "counter",  "withhold"};
    for (auto it = j.begin(); it != j.end(); ++it)
        if (!known.count(it.key())) return std::unexpected("unknown field " + it.key());
    if (j.contains("schema") && j["schema"] != std::string(kTaskSchema))
        return std::unexpected("schema must be " + std::string(kTaskSchema));
    Task t;
    for (const char* f : {"id", "question"}) {
        if (!j.contains(f) || !j[f].is_string() || j[f].get<std::string>().find_first_not_of(" \t\r\n") == std::string::npos)
            return std::unexpected(std::string(f) + " must be a non-empty string");
    }
    t.id = j["id"].get<std::string>();
    t.question = j["question"].get<std::string>();
    if (j.contains("relevant")) {
        const auto& r = j["relevant"];
        if (r.is_array()) {
            auto ks = keys(r, "relevant", kPassage);
            if (!ks) return std::unexpected(ks.error());
            for (const auto& k : *ks) t.relevant.emplace(k, 1);
        } else if (r.is_object()) {
            for (auto it = r.begin(); it != r.end(); ++it) {
                if (!std::regex_match(it.key(), kPassage)) return std::unexpected("relevant: " + it.key() + " is not a passage key");
                if (!it.value().is_number_integer() || it.value().get<int64_t>() < 0 || it.value().get<int64_t>() > 3)
                    return std::unexpected("relevant: the grade of " + it.key() + " must be an integer 0..3");
                if (const int g = static_cast<int>(it.value().get<int64_t>()); g > 0) t.relevant.emplace(it.key(), g);
            }
        } else {
            return std::unexpected("relevant must be an array of passage keys or an object of grades");
        }
    }
    if (j.contains("facets")) {
        if (!j["facets"].is_array() || j["facets"].size() > 32) return std::unexpected("facets must be an array of at most 32");
        for (const auto& f : j["facets"]) {
            if (!f.is_object() || !f.contains("text") || !f["text"].is_string() ||
                f["text"].get<std::string>().find_first_not_of(" \t") == std::string::npos ||
                f["text"].get<std::string>().find('|') != std::string::npos)
                return std::unexpected("each facet needs a non-empty text without |");
            for (auto it = f.begin(); it != f.end(); ++it)
                if (it.key() != "text" && it.key() != "evidence") return std::unexpected("facet: unknown field " + it.key());
            Facet fa{f["text"].get<std::string>(), {}};
            if (f.contains("evidence")) {
                auto ks = keys(f["evidence"], "facet evidence", kPassage);
                if (!ks) return std::unexpected(ks.error());
                fa.evidence = std::move(*ks);
            }
            t.facets.push_back(std::move(fa));
        }
    }
    if (j.contains("against")) {
        if (!j["against"].is_string() || j["against"].get<std::string>().empty())
            return std::unexpected("against must be a non-empty string");
        t.against = j["against"].get<std::string>();
    }
    if (j.contains("counter")) {
        auto ks = keys(j["counter"], "counter", kPassage);
        if (!ks) return std::unexpected(ks.error());
        t.counter = std::move(*ks);
        if (!t.counter.empty() && !t.against) return std::unexpected("counter needs against, the claim it answers");
    }
    if (j.contains("withhold")) {
        auto ks = keys(j["withhold"], "withhold", kWithheld);
        if (!ks) return std::unexpected(ks.error());
        t.withhold = std::move(*ks);
    }
    return t;
}

std::optional<double> ndcg_at(const std::vector<std::string>& ranked, const std::map<std::string, int>& grades,
                              std::size_t k) {
    const auto gain = [](int g) { return std::pow(2.0, g) - 1.0; };
    std::vector<int> ideal;
    for (const auto& [key, g] : grades)
        if (g > 0) ideal.push_back(g);
    if (ideal.empty() || k == 0) return std::nullopt;
    std::sort(ideal.rbegin(), ideal.rend());
    double dcg = 0, idcg = 0;
    for (std::size_t i = 0; i < ranked.size() && i < k; ++i)
        if (const auto it = grades.find(ranked[i]); it != grades.end())
            dcg += gain(it->second) / std::log2(static_cast<double>(i) + 2.0);
    for (std::size_t i = 0; i < ideal.size() && i < k; ++i) idcg += gain(ideal[i]) / std::log2(static_cast<double>(i) + 2.0);
    return dcg / idcg;
}

std::optional<double> reciprocal_rank(const std::vector<std::string>& ranked, const std::map<std::string, int>& grades) {
    if (std::none_of(grades.begin(), grades.end(), [](const auto& g) { return g.second > 0; })) return std::nullopt;
    for (std::size_t i = 0; i < ranked.size(); ++i)
        if (const auto it = grades.find(ranked[i]); it != grades.end() && it->second > 0)
            return 1.0 / static_cast<double>(i + 1);
    return 0.0;
}

Evidence evidence_of(const Task& t, const std::vector<std::string>& shown) {
    Evidence e;
    const std::set<std::string> in(shown.begin(), shown.end());
    std::set<std::string> required;
    for (const auto& [k, g] : t.relevant)
        if (g > 0) required.insert(k);
    for (const auto& f : t.facets) required.insert(f.evidence.begin(), f.evidence.end());
    if (!required.empty()) {
        std::size_t hit = 0;
        for (const auto& k : required) hit += in.count(k);
        e.recall = static_cast<double>(hit) / static_cast<double>(required.size());
    }
    std::size_t judged = 0;
    for (const auto& f : t.facets) {
        if (f.evidence.empty()) continue;  // a facet with no named evidence is unjudged
        ++judged;
        if (std::any_of(f.evidence.begin(), f.evidence.end(), [&](const std::string& k) { return in.count(k) > 0; }))
            ++e.facets_covered;
    }
    if (judged > 0) e.all_facets = e.facets_covered == judged;
    if (!t.counter.empty())
        e.contradiction = std::any_of(t.counter.begin(), t.counter.end(), [&](const std::string& k) { return in.count(k) > 0; });
    return e;
}

namespace {

struct ArmRun {
    std::string arm;
    std::string statement;
    Json envelope;
    std::vector<std::string> shown;
    uint64_t tokens = 0;
    double wall_ms = 0;
    bool ok = false;
    uint64_t candidate_count = 0;
};

}  // namespace

Summary run(ArenaSession& session, const std::vector<Task>& tasks, const Options& o, std::ostream& out) {
    Summary sum;
    const std::set<std::string> wanted(o.arms.begin(), o.arms.end());
    const auto on = [&](const std::string& a) { return wanted.empty() || wanted.count(a) > 0; };
    // metric name -> arm -> values over tasks where it is defined
    std::map<std::string, std::map<std::string, std::vector<double>>> agg;
    // paired: arm -> task -> evidence recall, nDCG
    std::map<std::string, std::map<std::string, double>> paired_recall, paired_ndcg;
    std::size_t judgments = 0;
    std::string corpus, projection;

    for (const auto& t : tasks) {
        ++sum.tasks;
        cql2::SessionOptions so;
        so.operation_prefix = "shadow";
        if (!o.clock_override.empty()) {
            const std::string c = o.clock_override;
            so.clock = [c] { return c; };
        }
        cql2::Session q(session, so);
        const std::string text = util::json_quote(t.question);
        const std::string k = std::to_string(o.k);
        std::string facets;
        for (const auto& f : t.facets) facets += (facets.empty() ? "" : "|") + f.text;
        const auto exec = [&](const std::string& arm, const std::string& stmt) {
            ArmRun r;
            r.arm = arm;
            r.statement = stmt;
            const auto start = std::chrono::steady_clock::now();
            const auto res = q.run(stmt, true);
            r.wall_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
            r.envelope = Json::parse(res.outcomes.back().json);
            r.ok = res.complete && r.envelope["result"].value("kind", "") != "error";
            const auto& result = r.envelope["result"];
            if (result.value("kind", "") == "packet") {
                for (const auto& i : result["items"]) r.shown.push_back(i["passage_id"].get<std::string>());
                r.tokens = result["budget"]["used"].get<uint64_t>();
            } else if (result.contains("rows")) {
                for (const auto& row : result["rows"]) {
                    if (r.shown.size() == o.k) break;
                    const std::string key = row["passage_id"].get<std::string>();
                    r.shown.push_back(key);
                    const auto in = q.inspect(key);
                    if (in.ok)
                        r.tokens += systems::count_tokens(systems::PacketTokenizer::Estimate,
                                                          systems::packet_block(key, session.get_text(in.row), false));
                }
                r.candidate_count = result.value("candidate_count", uint64_t{0});
            }
            return r;
        };
        std::vector<ArmRun> runs;
        if (on("C.lex")) runs.push_back(exec("C.lex", "SEARCH " + text + " mode=lexical k=" + k));
        if (on("C")) runs.push_back(exec("C", "SEARCH " + text + " mode=hybrid k=" + k));
        if (on("D")) runs.push_back(exec("D", "SEARCH " + text + " mode=hybrid k=" + k + " rerank=approved"));
        const std::string explore = "EXPLORE " + text + " mode=hybrid k=" + k + " hops=" + std::to_string(o.hops) +
                                    " additions=" + std::to_string(o.additions);
        const std::string pack_opts = " mode=hybrid budget=" + std::to_string(o.budget) +
                                      " reserve=" + std::to_string(o.reserve) +
                                      (facets.empty() ? std::string() : " facets=" + util::json_quote(facets)) +
                                      (t.against ? " against=" + util::json_quote(*t.against) : std::string()) +
                                      " task=" + util::json_quote(t.id);
        const auto packet_of = [&](const ArmRun& e) {
            return "PACKET " + text + pack_opts + " candidates=" + util::json_quote(join(e.shown));
        };
        std::optional<ArmRun> e;
        if (on("E") || on("F") || on("G")) e = exec("E", "USE base; " + explore);
        if (on("E")) runs.push_back(*e);
        if (on("F")) {
            // As deep a direct retrieval as E's pool (seeds and additions), the first k shown.
            const uint64_t depth = std::max<uint64_t>(o.k, e->candidate_count);
            runs.push_back(exec("F", "SEARCH " + text + " mode=hybrid k=" + std::to_string(std::min<uint64_t>(depth, 10000))));
        }
        std::optional<ArmRun> g;
        if ((on("G") || on("H")) && e && e->ok && !e->shown.empty()) g = exec("G", packet_of(*e));
        if (on("G") && g) runs.push_back(*g);
        if (on("H")) {
            // Withhold the task's sources; without any, the family of G's first item.
            std::vector<std::string> withheld = t.withhold;
            if (withheld.empty() && g && g->ok && !g->envelope["result"]["items"].empty())
                withheld.push_back(g->envelope["result"]["items"][0]["family"].get<std::string>());
            std::string script = "FORK withheld FROM base; USE withheld";
            for (const auto& w : withheld)
                script += std::string(w.starts_with("family:") ? "; EXCLUDE FAMILY " : "; EXCLUDE PASSAGE ") +
                          util::json_quote(w);
            auto eh = exec("H", script + "; " + explore);
            ArmRun h = eh.ok && !eh.shown.empty() ? exec("H", packet_of(eh)) : eh;
            h.statement = script + "; " + explore + "; " + (eh.ok && !eh.shown.empty() ? packet_of(eh) : "");
            h.wall_ms += eh.wall_ms;
            h.envelope["withheld"] = withheld;
            runs.push_back(std::move(h));
        }

        for (const auto& r : runs) {
            const bool ranked = r.arm != "G" && r.arm != "H";
            Json m;
            // Assigned, not built by a conditional: GCC's -Wmaybe-uninitialized
            // misreads an optional<double> made by ?: once it is inlined.
            std::optional<double> nd;
            std::optional<double> rr;
            if (ranked) {
                nd = ndcg_at(r.shown, t.relevant, o.k);
                rr = reciprocal_rank(r.shown, t.relevant);
            }
            const Evidence ev = evidence_of(t, r.shown);
            m["ndcg_at_k"] = opt(nd);
            m["mrr"] = opt(rr);
            m["evidence_recall"] = opt(ev.recall);
            m["all_facets"] = opt(ev.all_facets);
            m["facets_covered"] = ev.facets_covered;
            m["contradiction_covered"] = opt(ev.contradiction);
            m["tokens"] = r.tokens;
            m["wall_ms"] = r.wall_ms;
            m["retries"] = 0;
            if (r.ok) {
                if (nd) agg["ndcg_at_k"][r.arm].push_back(*nd);
                if (rr) agg["mrr"][r.arm].push_back(*rr);
                if (ev.recall) {
                    agg["evidence_recall"][r.arm].push_back(*ev.recall);
                    paired_recall[r.arm][t.id] = *ev.recall;
                }
                if (nd) paired_ndcg[r.arm][t.id] = *nd;
                if (ev.all_facets) agg["all_facets"][r.arm].push_back(*ev.all_facets ? 1.0 : 0.0);
                if (ev.contradiction) agg["contradiction_covered"][r.arm].push_back(*ev.contradiction ? 1.0 : 0.0);
                agg["tokens"][r.arm].push_back(static_cast<double>(r.tokens));
                agg["wall_ms"][r.arm].push_back(r.wall_ms);
            } else {
                ++sum.failed;
            }
            Json rec;
            rec["schema"] = std::string(kShadowSchema);
            rec["kind"] = "arm";
            rec["task"] = t.id;
            rec["arm"] = r.arm;
            rec["statement"] = r.statement;
            rec["status"] = r.envelope.value("status", "ERROR");
            rec["ok"] = r.ok;
            rec["shown"] = r.shown;
            rec["metrics"] = m;
            rec["context"] = r.envelope.value("context", Json::object());
            if (corpus.empty() && r.ok && rec["context"].contains("corpus")) {
                corpus = rec["context"]["corpus"].get<std::string>();
                projection = rec["context"].value("projection", "");
            }
            rec["warnings"] = r.envelope.value("warnings", Json::array());
            if (!r.ok) rec["error"] = r.envelope["result"];
            if (r.envelope.contains("withheld")) rec["withheld"] = r.envelope["withheld"];
            if (r.envelope["result"].contains("replay")) rec["replay"] = r.envelope["result"]["replay"];
            rec["judgments"] = Json{{"answer_accuracy", nullptr}, {"supported_claim_precision", nullptr},
                                    {"appropriate_abstention", nullptr}};
            judgments += 3;
            out << rec.dump() << "\n";
            ++sum.records;
        }
    }

    Json s;
    s["schema"] = std::string(kShadowSchema);
    s["kind"] = "summary";
    s["tasks"] = sum.tasks;
    s["records"] = sum.records;
    s["failed"] = sum.failed;
    s["k"] = o.k;
    s["budget"] = o.budget;
    s["reserve"] = o.reserve;
    Json arms = Json::object();
    for (const auto& [metric, by_arm] : agg)
        for (const auto& [arm, values] : by_arm) {
            arms[arm][metric] = Json{{"mean", opt(mean(values))}, {"n", values.size()}};
        }
    s["arms"] = arms;
    // Paired differences over the tasks both arms measured (spec Part 20: what each arm isolates).
    Json pairs = Json::array();
    for (const auto& [a, b, isolates] :
         {std::tuple{"C", "C.lex", "fusion"}, std::tuple{"D", "C", "ranking contribution"},
          std::tuple{"E", "C", "coverage from expansion"}, std::tuple{"E", "F", "expansion over cost-matched retrieval"},
          std::tuple{"G", "H", "dependence on the withheld sources"}}) {
        for (const auto& [metric, table] : {std::pair{"evidence_recall", &paired_recall}, std::pair{"ndcg_at_k", &paired_ndcg}}) {
            if (!table->count(a) || !table->count(b)) continue;
            std::vector<double> diffs;
            for (const auto& [task, va] : table->at(a))
                if (const auto it = table->at(b).find(task); it != table->at(b).end()) diffs.push_back(va - it->second);
            if (diffs.empty()) continue;
            pairs.push_back(Json{{"left", a}, {"right", b}, {"isolates", isolates}, {"metric", metric},
                                 {"mean_difference", opt(mean(diffs))}, {"n", diffs.size()}});
        }
    }
    s["paired"] = pairs;
    s["corpus"] = corpus.empty() ? Json(nullptr) : Json(corpus);
    s["projection"] = projection.empty() ? Json(nullptr) : Json(projection);
    s["profile"] = Json{{"k", o.k}, {"hops", o.hops}, {"additions", o.additions}, {"mode", "hybrid"}};
    {
        // S4: expansion only on a validated profile; Part 20: the default
        // stays unchanged when the cost-matched comparison is inconclusive.
        std::vector<double> recall, ndcg;
        if (paired_recall.count("E") && paired_recall.count("F"))
            for (const auto& [task, v] : paired_recall.at("E"))
                if (const auto it = paired_recall.at("F").find(task); it != paired_recall.at("F").end())
                    recall.push_back(v - it->second);
        if (paired_ndcg.count("E") && paired_ndcg.count("F"))
            for (const auto& [task, v] : paired_ndcg.at("E"))
                if (const auto it = paired_ndcg.at("F").find(task); it != paired_ndcg.at("F").end())
                    ndcg.push_back(v - it->second);
        const auto rg = mean(recall), ng = mean(ndcg);
        const std::string why = expansion_verdict(recall.size(), o.min_validation_tasks, rg, ng).value_or("");
        s["expansion"] = Json{
            {"rule", "validated when at least " + std::to_string(o.min_validation_tasks) +
                         " tasks measured E and F, mean E - F evidence recall > 0, and mean E - F nDCG >= 0 where "
                         "measured; otherwise the default (no expansion) stands"},
            {"n", recall.size()},
            {"evidence_recall_difference", opt(rg)},
            {"ndcg_difference", opt(ng)},
            {"validated", why.empty() && !corpus.empty()},
            {"reason", why.empty() ? (corpus.empty() ? Json("no arm ran") : Json(nullptr)) : Json(why)}};
    }
    s["unjudged"] = Json{{"judgments", judgments}, {"fraction", judgments ? Json(1.0) : Json(nullptr)},
                         {"fields", Json::array({"answer_accuracy", "supported_claim_precision", "appropriate_abstention"})}};
    sum.json = s.dump();
    out << sum.json << "\n";
    return sum;
}

std::optional<std::string> expansion_verdict(std::size_t n, std::size_t min_tasks, std::optional<double> recall_difference,
                                             std::optional<double> ndcg_difference) {
    if (n == 0 || n < min_tasks)
        return std::to_string(n) + " task(s) measured both E and F; " + std::to_string(std::max<std::size_t>(min_tasks, 1)) +
               " are needed";
    if (!recall_difference || !(*recall_difference > 0)) return "E's evidence recall does not exceed the cost-matched F's";
    if (ndcg_difference && *ndcg_difference < 0) return "E's nDCG is below the cost-matched F's";
    return std::nullopt;
}

std::expected<ExpansionProfile, std::string> validated_expansion(std::string_view summary_line) {
    Json s;
    try {
        s = Json::parse(summary_line);
    } catch (const std::exception& e) {
        return std::unexpected(std::string("not JSON: ") + e.what());
    }
    if (!s.is_object() || s.value("schema", "") != std::string(kShadowSchema) || s.value("kind", "") != "summary")
        return std::unexpected("not an aprn.shadow/1 summary record");
    if (!s.contains("expansion") || !s["expansion"].is_object() || !s.contains("profile"))
        return std::unexpected("the summary has no expansion validation");
    const auto& e = s["expansion"];
    if (!e.value("validated", false))
        return std::unexpected("the shadow run did not validate expansion: " +
                               (e.contains("reason") && e["reason"].is_string() ? e["reason"].get<std::string>()
                                                                                : std::string("no reason given")));
    if (!s["corpus"].is_string() || !s["projection"].is_string())
        return std::unexpected("the summary names no corpus or projection");
    ExpansionProfile p;
    p.corpus = s["corpus"].get<std::string>();
    p.projection = s["projection"].get<std::string>();
    p.hops = s["profile"].value("hops", uint64_t{2});
    p.additions = s["profile"].value("additions", uint64_t{128});
    p.tasks = e.value("n", std::size_t{0});
    p.recall_gain = e.value("evidence_recall_difference", 0.0);
    if (p.hops > 8 || p.additions > 100000) return std::unexpected("the profile's hops or additions are out of range");
    return p;
}

}  // namespace apeiron::query::shadow
