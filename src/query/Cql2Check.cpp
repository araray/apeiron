// src/query/Cql2Check.cpp
// ============================================================================
// Apeiron — CQL dialect 2: the statement registry, typed validation and the
// plan stage (see Cql2.hpp)
// ============================================================================

#include "apeiron/query/Cql2.hpp"

#include "apeiron/util/Json.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <set>
#include <sstream>

namespace apeiron::query::cql2 {

namespace {

// ---- Registry ------------------------------------------------------------------

OptionSpec uint_opt(std::string name, double lo, double hi, std::string def, std::string doc) {
    OptionSpec o;
    o.name = std::move(name);
    o.type = OptType::UInt;
    o.min = lo;
    o.max = hi;
    o.default_value = std::move(def);
    o.doc = std::move(doc);
    return o;
}

OptionSpec num_opt(std::string name, double lo, double hi, std::string def, std::string doc,
                   bool lo_excl = false, bool hi_excl = false) {
    OptionSpec o;
    o.name = std::move(name);
    o.type = OptType::Number;
    o.min = lo;
    o.max = hi;
    o.min_exclusive = lo_excl;
    o.max_exclusive = hi_excl;
    o.default_value = std::move(def);
    o.doc = std::move(doc);
    return o;
}

OptionSpec enum_opt(std::string name, std::vector<EnumValue> values, std::string def, std::string doc) {
    OptionSpec o;
    o.name = std::move(name);
    o.type = OptType::Enum;
    o.values = std::move(values);
    o.default_value = std::move(def);
    o.doc = std::move(doc);
    return o;
}

OptionSpec list_opt(std::string name, std::vector<EnumValue> values, std::string doc) {
    OptionSpec o;
    o.name = std::move(name);
    o.type = OptType::List;
    o.values = std::move(values);
    o.doc = std::move(doc);
    return o;
}

OptionSpec typed_opt(std::string name, OptType t, std::string doc) {
    OptionSpec o;
    o.name = std::move(name);
    o.type = t;
    o.doc = std::move(doc);
    return o;
}

OptionSpec when(OptionSpec o, std::string option, std::vector<std::string> values) {
    o.when_option = std::move(option);
    o.when_values = std::move(values);
    return o;
}

OptionSpec unsupported(OptionSpec o, std::string note) {
    o.supported = false;
    o.note = std::move(note);
    return o;
}

constexpr double kMaxK = 10000;

std::vector<StatementSpec> build_registry() {
    std::vector<StatementSpec> r;
    const auto add = [&](std::string kw, std::string syntax, std::string kind, std::string effect,
                         std::vector<OptionSpec> opts, std::string doc) -> StatementSpec& {
        StatementSpec s;
        s.keyword = std::move(kw);
        s.syntax = std::move(syntax);
        s.result_kind = std::move(kind);
        s.effect = std::move(effect);
        s.options = std::move(opts);
        s.doc = std::move(doc);
        r.push_back(std::move(s));
        return r.back();
    };
    add("SEARCH", "SEARCH string options [AS name]", "hits", "read",
        {uint_opt("k", 1, kMaxK, "10", "hits to return"),
         enum_opt("mode",
                  {{"dense", true, "the stored approximate index"},
                   {"exact", true, "an exhaustive scan of the stored vectors"},
                   {"lexical", true, "BM25 over passage text (analyzer aprn.lex/1); needs no encoder"},
                   {"hybrid", true, "reciprocal rank fusion of the dense and lexical channels"}},
                  "dense", "retrieval mode"),
         when(uint_opt("ef", 1, 100000, "", "search beam width of the dense index"), "mode", {"dense", "hybrid"}),
         typed_opt("filter", OptType::Text,
                   "a host-bound filter by name: rows it rejects are left out of every channel"),
         enum_opt("rerank",
                  {{"none", true, "the channel order"},
                   {"approved", true,
                    "the same k reordered by fusing the channel order with the candidates' approved relations "
                    "to one another"}},
                  "none", "fixed-candidate reranking (RET-02 arm D)"),
         when(num_opt("half_life", 0, HUGE_VAL, "", "days in which an accepted rank grant loses half its weight "
                      "(spec Part 10); none: no decay", true),
              "rerank", {"approved"}),
         when(typed_opt("as_of", OptType::Text, "the evaluation time for half_life, ISO-8601 with a zone; "
                        "default: now"),
              "rerank", {"approved"})},
        "Rank stored passages against the encoded query text.");
    add("NEAREST", "NEAREST node options [AS name]", "hits", "read",
        {uint_opt("k", 1, kMaxK, "5", "neighbours to return, self excluded"),
         uint_opt("ef", 1, 100000, "", "search beam width"),
         enum_opt("rerank",
                  {{"none", true, "measured distance only"},
                   {"approved", true, "the same k reordered: a bonus for an approved relation to the row"}},
                  "none", "reranking"),
         when(num_opt("half_life", 0, HUGE_VAL, "", "days in which an accepted rank grant loses half its weight "
                      "(spec Part 10); none: no decay", true),
              "rerank", {"approved"}),
         when(typed_opt("as_of", OptType::Text, "the evaluation time for half_life, ISO-8601 with a zone; "
                        "default: now"),
              "rerank", {"approved"})},
        "The nearest stored passages to one passage, with measured distances.");
    {
        auto& s = add("EXPLORE", "EXPLORE string options [AS name]", "hits", "read",
                      {uint_opt("k", 1, kMaxK, "10", "hits to return"),
                       uint_opt("hops", 0, 8, "2", "graph expansion depth"),
                       uint_opt("additions", 0, 100000, "128", "most passages the expansion adds"),
                       enum_opt("mode",
                                {{"dense", true, "seeds and ranking by the dense channel"},
                                 {"lexical", true, "seeds and ranking by BM25"},
                                 {"hybrid", true, "seeds and ranking by reciprocal rank fusion of both"}},
                                "hybrid", "seed retrieval and ranking mode")},
                      "Retrieve up to 8 seeds, expand through the branch graph's visible links (at most 16 "
                      "neighbours per seed per step), and rank every candidate by its direct relevance to the "
                      "query; passages only the expansion found carry the edges that reached them as witnesses.");
        (void)s;
    }
    add("PACKET", "PACKET string options [AS name]", "packet", "read",
        {uint_opt("budget", 1, 10000000, "", "token budget (required); the evidence cap is budget - reserve"),
         uint_opt("reserve", 0, 10000000, "0",
                  "tokens the host keeps for instructions, retained context, output and overhead"),
         typed_opt("facets", OptType::Text,
                   "required aspects, separated by |; each is retrieved on its own (default: the question)"),
         typed_opt("against", OptType::Text, "a contrary claim: its best passage is reserved as counterevidence"),
         typed_opt("task", OptType::Text, "the host's task identifier, recorded in the packet"),
         uint_opt("depth", 1, 100, "5", "a passage supports a facet when it ranks within this depth for it"),
         enum_opt("tokenizer",
                  {{"estimate", true, "ceil(UTF-8 bytes / 3), conservative for prose; the host recounts"},
                   {"bytes", true, "UTF-8 bytes, a bound for byte-level tokenizers"}},
                  "estimate", "how tokens are counted"),
         list_opt("tokenizers",
                  {{"estimate", true, "ceil(UTF-8 bytes / 3)"}, {"bytes", true, "UTF-8 bytes"}},
                  "the packet's cost and differences under each listed tokenizer (spec Part 18, routing)"),
         enum_opt("mode",
                  {{"dense", true, "the dense channel"},
                   {"lexical", true, "BM25; needs no encoder"},
                   {"hybrid", true, "reciprocal rank fusion of both"}},
                  "hybrid", "retrieval mode"),
         enum_opt("sources",
                  {{"check", true, "read each cited source file back; a changed or missing one marks its passages stale"},
                   {"skip", true, "trust the recorded digests"}},
                  "check", "source file checks"),
         typed_opt("candidates", OptType::Text,
                   "a fixed candidate pool: passage keys, separated by commas; only these are ranked and packed"),
         typed_opt("previous", OptType::Text,
                   "a named earlier packet: its unchanged blocks lead, in its order, as a stable prefix, and newly "
                   "selected ones follow (spec Part 18, stable context across turns)")},
        "An evidence packet for a question (recipe aprn.pack/1): a facet cover, an optional counterexample and "
        "context by utility per token, with locators, reasons, omissions and missing facets, never above the "
        "token cap.");
    add("RERANK", "RERANK string options [AS name]", "reranked", "read",
        {typed_opt("candidates", OptType::Text,
                   "an upstream ranked list (required): passage keys, best first, separated by commas"),
         typed_opt("upstream", OptType::Text, "the upstream system's revision, recorded in the receipt"),
         uint_opt("k", 1, kMaxK, "10", "rows to return"),
         num_opt("weight", 0, 100, "1", "weight of the upstream order in the fusion; 0 ranks by the channels alone"),
         uint_opt("expand", 0, 128, "0", "graph expansion budget: most passages added from the candidates' links"),
         enum_opt("mode",
                  {{"dense", true, "the dense channel"},
                   {"lexical", true, "BM25; needs no encoder"},
                   {"hybrid", true, "both channels"}},
                  "hybrid", "the channels fused with the upstream order"),
         enum_opt("sources",
                  {{"check", true, "read each cited source file back; a changed or missing one is drift"},
                   {"skip", true, "trust the recorded digests"}},
                  "check", "whether candidates' source files are read back")},
        "Rerank an upstream system's ranked candidates (INT-01): the upstream order fused with this engine's "
        "channels, with a receipt binding the upstream revision and order to this generation, an optional graph "
        "expansion under its own budget, and the upstream order returned unchanged when a candidate is missing "
        "or stale here.");
    add("PATHFIND", "PATHFIND node TO node options [AS name]", "path", "compute",
        {enum_opt("mode",
                  {{"shortest", true, "least total length"},
                   {"hops", true, "fewest relations"},
                   {"widest", true, "largest bottleneck affinity"},
                   {"alternatives", true, "several loopless routes"},
                   {"flow", true, "bounded Physarum flow, query-local"},
                   {"fragility", true, "how the shortest route rests on its source families (spec Part 14)"}},
                  "shortest", "route objective"),
         enum_opt("view", {{"current", true, "the active branch"}, {"baseline", true, "its pinned baseline"}},
                  "current", "graph the route runs on"),
         enum_opt("direction",
                  {{"out", true, "relations as stored"},
                   {"in", true, "every relation reversed"},
                   {"both", true, "explicit symmetrization: either way"}},
                  "out", "how a directed relation may be followed (never reversed silently)"),
         when(uint_opt("iterations", 1, 100000, "200", "flow iterations"), "mode", {"flow"}),
         when(uint_opt("alternatives", 1, 64, "3", "routes to return"), "mode", {"alternatives"}),
         when(num_opt("ceiling", 0, HUGE_VAL, "", "largest acceptable route cost; omitted: any route"), "mode",
              {"fragility"}),
         when(uint_opt("max_set", 1, 3, "2", "largest family removal set searched"), "mode", {"fragility"}),
         when(uint_opt("max_searches", 1, 100000, "256", "route searches over the whole analysis"), "mode",
              {"fragility"})},
        "A query-local path report; nothing is written.");
    add("PREDICT", "PREDICT options [AS name]", "proposals", "compute",
        {enum_opt("method",
                  {{"ch3_l2_v1", true, ""}, {"ch3_l3_v1", true, ""}, {"ch2_l2_v1", true, ""},
                   {"common_neighbors", true, ""}, {"resource_allocation", true, ""},
                   {"legacy_cn_v1", true, "the earlier engine's score, kept for comparison"}},
                  "ch3_l2_v1", "link score"),
         uint_opt("max", 0, 100000, "100", "most proposals; 0 is a valid empty request"),
         uint_opt("max_work", 0, 18446744073709551615.0, "",
                  "most candidate pairs evaluated; reaching it is PARTIAL with no global top-k claim"),
         typed_opt("target_relation", OptType::Text,
                   "the missing-edge question the scores answer (spec Part 09); default useful_bridge"),
         num_opt("threshold", 0, HUGE_VAL, "0", "least eligible score"),
         enum_opt("universe", {{"global", true, ""}, {"local", true, ""}, {"rerank", true, ""}}, "global",
                  "candidate pairs"),
         when(typed_opt("seed_node", OptType::Node, "seed of a local universe"), "universe", {"local"}),
         when([] {
             auto o = typed_opt("pairs", OptType::ResultRef, "a named proposal result to rescore");
             o.result_kind = "proposals";
             return o;
         }(), "universe", {"rerank"})},
        "A proposal report only: no relation is added anywhere.");
    add("LINK", "LINK node TO node options [AS name]", "link", "compute",
        {enum_opt("method",
                  {{"ch3_l2_v1", true, ""}, {"ch3_l3_v1", true, ""}, {"ch2_l2_v1", true, ""},
                   {"common_neighbors", true, ""}, {"resource_allocation", true, ""},
                   {"legacy_cn_v1", true, "the earlier engine's score, kept for comparison"}},
                  "ch3_l2_v1", "link score"),
         num_opt("threshold", 0, HUGE_VAL, "0", "least eligible score"),
         typed_opt("exclude", OptType::Text, "rows or passage keys left out of the projection, separated by |"),
         typed_opt("exclude_edges", OptType::Text, "relations left out of the projection, \"A-B\" rows separated by |")},
        "The complete record of one pair's score (LNK-03); with exclusions, the score recomputed beside the "
        "baseline.");
    add("HOMOLOGY", "HOMOLOGY options [AS name]", "homology", "compute",
        {enum_opt("space",
                  {{"vectors", true, "Euclidean distances of the stored vectors"},
                   {"unit_vectors", true, "the stored vectors normalized to unit length (distance= chord or angle)"},
                   {"graph_distance", true, "shortest-path lengths over the branch's visible relations"},
                   {"flag", true, "the branch graph as a flag complex filtered by relation length"}},
                  "vectors", "metric space"),
         enum_opt("mode",
                  {{"exact", true, "the requested range or LIMIT with what fits"},
                   {"prefix", true, "the last whole grade that fits, the tail censored"},
                   {"landmarks", true, "max-min landmarks (sample= of them), then exact"}},
                  "exact", "construction"),
         when(enum_opt("distance",
                       {{"chord", true, "Euclidean distance between the unit vectors"},
                        {"angle", true, "the angle between them, in radians"}},
                       "chord", "directional distance (spec Part 12, unit vectors)"),
              "space", {"unit_vectors"}),
         uint_opt("max_dim", 0, 1, "1", "highest dimension"),
         uint_opt("sample", 1, 1000000, "", "passages sampled; omitted: all eligible"),
         typed_opt("frame", OptType::Text,
                   "sampling frame: seeded (default; a seeded draw without replacement), stratified (by source "
                   "family, in proportion) or prefix (the first rows in insertion order: explicitly biased)"),
         num_opt("threshold", 0, HUGE_VAL, "", "largest radius; 0 is the zero grade; omitted: full range"),
         uint_opt("seed", 0, 18446744073709551615.0, "42", "sampling seed"),
         uint_opt("seeds", 1, 32, "",
                  "seed sensitivity: also run seeds seed+1 .. seed+seeds-1 and report each barcode's bottleneck "
                  "distance from this one; omitted or 1: none")},
        "A persistence barcode with its completed grade and limits.");
    add("COMMUNITY", "COMMUNITY options [AS name]", "communities", "compute",
        {enum_opt("method", {{"louvain", true, ""}}, "louvain", "partition method"),
         uint_opt("seed", 0, 18446744073709551615.0, "42", "visit order seed"),
         num_opt("resolution", 0, HUGE_VAL, "1", "modularity resolution γ; higher favours smaller communities", true),
         enum_opt("signed",
                  {{"reject", true, "refuse a relation of negative weight"},
                   {"drop", true, "named transformation: leave negative relations out"},
                   {"absolute", true, "named transformation: use |weight|"}},
                  "reject", "relations of negative weight (spec: rejected unless a named transformation is supplied)"),
         typed_opt("layers", OptType::Text,
                  "mixed layers: Type:coefficient,... (e.g. Manual:1,HNSW:0.5); within a layer the maximum per pair, "
                  "across layers a fixed denominator with missing layers as zero"),
         typed_opt("resolutions", OptType::Text,
                   "a sweep: resolutions separated by |, each above 0, at most 8 (spec Part 13: multiple resolutions)"),
         uint_opt("seeds", 1, 64, "1",
                  "runs at seed, seed+1, ...; above 1 the result reports stability (ARI, NMI, matched overlap)"),
         num_opt("stability_threshold", 0, 1, "0.5",
                 "a community whose best-match Jaccard averages below this across runs is marked unstable"),
         enum_opt("split",
                  {{"none", true, "report the partition as found"},
                   {"components", true, "also report every community cut into its connected parts, modularity recomputed"}},
                  "none", "component splitting (the unmodified partition is always reported)")},
        "Labels with the objective and memberships.");
    add("MAPPER", "MAPPER options [AS name]", "mapper", "compute",
        {enum_opt("lens",
                  {{"degree", true, ""}, {"eccentricity", true, ""}, {"density", true, ""},
                   {"component", true, ""}, {"time", true, "needs time_field"},
                   {"disagreement", true, ""}, {"relevance", true, "needs query"}},
                  "degree", "filter function"),
         typed_opt("time_field", OptType::Text,
                   "lens=time: the metadata field holding the declared event time (ISO 8601 with a zone, or days)"),
         typed_opt("query", OptType::Text, "lens=relevance: the question whose per-passage similarity is the lens"),
         uint_opt("intervals", 1, 1000, "8", "cover intervals"),
         num_opt("overlap", 0, 1, "0.3", "interval overlap", false, true),
         num_opt("min_affinity", 0, 1, "0.5", "graph mode: least affinity clustered together"),
         num_opt("eps_distance", 0, HUGE_VAL, "",
                 "point mode: largest L2 distance between stored vectors clustered together (not with min_affinity)",
                 true),
         uint_opt("min_pts", 1, 1000000, "3", "least points of a dense core"),
         typed_opt("overlaps", OptType::Text,
                   "a sweep: overlaps separated by |, each in [0, 1), at most 8 (STR-02 sensitivity to overlap)"),
         typed_opt("lenses", OptType::Text,
                   "a sweep: lenses separated by |, at most 4 (STR-02 changes under alternative lenses)"),
         uint_opt("max_triples", 0, 100000000, "1000000",
                  "membership triples the nerve examines; past it the 2-simplices are a lower bound (PARTIAL)")},
        "Overlapping memberships and noise, with a summary of the cover and optional parameter sweeps.");
    add("CONSISTENCY", "CONSISTENCY options [AS name]", "consistency", "compute",
        {enum_opt("mode",
                  {{"identity", true, "vectors with identity restriction maps"},
                   {"coordinates", true, "vectors with a host-bound coordinate restriction map (maps=)"},
                   {"metadata", true, "metadata fields over Z2"},
                   {"units", true, "a metadata field read as quantities, each end scaled into its canonical unit"}},
                  "identity", "stalks and maps"),
         when(typed_opt("maps", OptType::Text, "a host-bound restriction map by name"), "mode", {"coordinates"}),
         when(typed_opt("field", OptType::Text,
                        "mode=units: the metadata field holding a quantity (\"3000 ms\", or a number with "
                        "<field>_unit)"),
              "mode", {"units"}),
         num_opt("threshold", 0, HUGE_VAL, "", "residual above which a relation is flagged")},
        "A residual report with units and coverage.");
    add("STATS", "STATS options [AS name]", "stats", "read",
        {enum_opt("scope",
                  {{"available", true, "counts already known; no lazy work"},
                   {"graph", true, "may materialize the graph"}},
                  "available", "what to count")},
        "Counts of the pinned state.");
    add("HELP", "HELP [name]", "help", "read", {}, "This registry, or one statement of it.");
    add("SELECT", "SELECT * FROM table [WHERE expr] [LIMIT uint] [AS name]", "table", "read", {},
        "Rows of nodes, edges, clusters, proposals or evidence.");
    add("EXPLAIN", "EXPLAIN [budget=N [after=cursor]] query", "explain", "read",
        {uint_opt("budget", 64, 10000000, "", "most bytes of the result per chunk (EXP-02); the plan, trail and warnings are never cut"),
         typed_opt("after", OptType::Text, "continue after this chunk: the cursor a chunk gave as next")},
        "Run a read and return its plan and decision trail; never wraps a write. Over its budget, the result comes in "
        "chunks with a cursor bound to the same snapshot.");
    add("FORK", "FORK name FROM name", "branch", "branch", {}, "A new branch at another's head.");
    add("USE", "USE name", "branch", "session", {}, "Make a branch active.");
    add("DISCARD", "DISCARD name", "branch", "branch", {}, "Drop a branch; base is permanent.");
    add("APPLY", "APPLY name options", "branch", "branch",
        {uint_opt("max", 0, 10000, "1", "most overlay links added"),
         typed_opt("edge", OptType::Text, "only this pair, \"A-B\" by row")},
        "Add proposed links of a named proposal result to the active branch.");
    add("EXCLUDE", "EXCLUDE EDGE|PASSAGE|FAMILY string options", "branch", "branch",
        {enum_opt("mode", {{"mask", true, "hide"}, {"recompute", true, "hide and re-derive k-NN relations"}},
                  "mask", "exclusion"),
         when(uint_opt("max_work", 0, 18446744073709551615.0, "", "most distance evaluations; 0: none"),
              "mode", {"recompute"})},
        "Hide an edge, a passage or a source family in the active branch.");
    {
        OptionSpec m;
        m.name = "measures";
        m.type = OptType::List;
        m.values = {{"edges", true, ""},
                    {"paths", true, ""},
                    {"source_coverage", true, ""},
                    {"ranks", true, ""},
                    {"communities", true, ""},
                    {"topology", true, ""}};
        m.default_value = "edges";
        m.doc = "comma-separated measures";
        OptionSpec ref = typed_opt("reference", OptType::ResultRef,
                                   "a named path result (paths, source_coverage), hits result (ranks) or "
                                   "homology result (topology, optional)");
        ref.result_kind = "path";
        OptionSpec against = typed_opt("against", OptType::Text,
                                       "a third branch: the original reference of a three-way report (spec Part 14), "
                                       "each side compared with it");
        add("COMPARE", "COMPARE name WITH name options", "comparison", "read", {m, ref, against},
            "Compare two branches.");
    }
    add("SUBSTITUTE", "SUBSTITUTE name option", "substitution", "read", {},
        "Rerun a named hits result's question with one declared option replaced, on the same branch and head, "
        "and report what changed: the parameter, the dependencies its run used, and the rows.");
    add("SAVE", "SAVE name AS string", "saved", "file", {},
        "Write a named result or a branch's experiment record to a granted destination.");
    add("RESTORE", "RESTORE name FROM string", "restored", "branch", {},
        "Reopen a saved experiment record as a new branch, on the baseline it was saved from.");
    add("UNDO", "UNDO", "branch", "branch", {}, "Step the active branch back.");
    add("REDO", "REDO", "branch", "branch", {}, "Step it forward again.");
    return r;
}

const std::map<std::string, std::vector<FieldSpec>>& tables() {
    static const std::map<std::string, std::vector<FieldSpec>> t = {
        {"nodes", {{"id", "uint"}, {"passage_id", "key", true}, {"degree", "uint"},
                   {"community", "uint", true}}},
        {"edges", {{"edge_id", "key"}, {"src", "uint"}, {"dst", "uint"}, {"layer", "string"},
                   {"relation", "string"}, {"affinity", "number"}, {"length", "number"},
                   {"disposition", "string"}, {"rank_out", "uint", true}, {"rank_in", "uint", true}}},
        {"clusters", {{"id", "uint"}, {"size", "uint"}, {"cell", "uint"}}},
        {"proposals", {{"id", "string"}, {"src", "uint"}, {"dst", "uint"}, {"score", "number"},
                       {"eligible", "bool"}}},
        {"evidence", {{"id", "uint"}, {"kind", "string"}, {"family", "string", true},
                      {"status", "string"}}},
    };
    return t;
}

Diagnostic diag(std::string code, std::string stage, std::string message, std::optional<Span> span,
                std::string expected = {}, std::string hint = {}) {
    Diagnostic d;
    d.code = std::move(code);
    d.stage = std::move(stage);
    d.message = std::move(message);
    d.span = span;
    d.expected = std::move(expected);
    d.hint = std::move(hint);
    return d;
}

std::string domain(const OptionSpec& o) {
    std::string out;
    for (const auto& v : o.values) out += (out.empty() ? "" : ", ") + v.name;
    return out;
}

std::string bounds(const OptionSpec& o) {
    const auto num = [](double x) {
        if (std::isinf(x)) return std::string("inf");
        if (x == std::floor(x) && std::fabs(x) < 1e18) return std::to_string(static_cast<long long>(x));
        std::string s = std::to_string(x);
        while (s.back() == '0') s.pop_back();
        return s;
    };
    if (o.type == OptType::UInt && o.max >= 1.8e19) return "an unsigned integer";
    std::string lo = o.min_exclusive ? "(" : "[";
    std::string hi = o.max_exclusive || std::isinf(o.max) ? ")" : "]";
    return lo + num(o.min) + ", " + num(o.max) + hi;
}

/// A durable node key: a passage ID (`passage:` and 64 hex, or the bare
/// hex), or the `row:` key results give a row without verified lineage.
bool passage_key(const std::string& s) {
    std::string_view v = s;
    if (v.starts_with("passage:")) v.remove_prefix(8);
    else if (v.starts_with("row:")) v.remove_prefix(4);
    return v.size() == 64 &&
           std::all_of(v.begin(), v.end(), [](char c) { return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'); });
}

/// Type and range-check `v` for `o`.
std::optional<Diagnostic> resolve(const OptionSpec& o, const Value& v, Resolved& out) {
    out.type = o.type;
    out.span = v.span;
    const std::string who = "option " + o.name;
    if (v.kind == Value::Kind::Null)
        return diag("TYPE", "validate", who + " cannot be NULL", v.span, opt_type_name(o.type),
                    "omit the option for its default");
    switch (o.type) {
        case OptType::UInt: {
            if (v.kind != Value::Kind::Number)
                return diag("TYPE", "validate", who + " takes an unsigned integer", v.span, bounds(o));
            if (v.text[0] == '-')
                return diag("RANGE", "validate", o.name + " must be nonnegative", v.span, bounds(o));
            if (v.text.find_first_of(".eE") != std::string::npos)
                return diag("TYPE", "validate", who + " takes an integer, not " + v.text, v.span, bounds(o));
            uint64_t x = 0;
            for (const char c : v.text) {
                if (x > (UINT64_MAX - uint64_t(c - '0')) / 10)
                    return diag("RANGE", "validate", who + " overflows: " + v.text, v.span, bounds(o));
                x = x * 10 + uint64_t(c - '0');
            }
            if (double(x) < o.min || (o.max < 1.8e19 && double(x) > o.max))
                return diag("RANGE", "validate", who + " = " + v.text + " is outside " + bounds(o),
                            v.span, bounds(o));
            out.uint = x;
            return std::nullopt;
        }
        case OptType::Number: {
            if (v.kind != Value::Kind::Number)
                return diag("TYPE", "validate", who + " takes a number", v.span, bounds(o));
            const double x = std::strtod(v.text.c_str(), nullptr);
            if (!std::isfinite(x))
                return diag("RANGE", "validate", who + " = " + v.text + " is not finite", v.span, bounds(o));
            const bool low = o.min_exclusive ? x <= o.min : x < o.min;
            const bool high = o.max_exclusive ? x >= o.max : x > o.max;
            if (low || high)
                return diag("RANGE", "validate", who + " = " + v.text + " is outside " + bounds(o),
                            v.span, bounds(o));
            out.number = x == 0 ? 0.0 : x;  // -0 is 0
            return std::nullopt;
        }
        case OptType::Bool:
            if (v.kind != Value::Kind::True && v.kind != Value::Kind::False)
                return diag("TYPE", "validate", who + " takes TRUE or FALSE", v.span, "TRUE or FALSE");
            out.boolean = v.kind == Value::Kind::True;
            return std::nullopt;
        case OptType::Enum: {
            if (v.kind != Value::Kind::Name && v.kind != Value::Kind::String)
                return diag("TYPE", "validate", who + " takes a name", v.span, domain(o));
            for (const auto& e : o.values)
                if (e.name == v.text) {
                    out.text = v.text;
                    return std::nullopt;
                }
            std::string hint;
            for (const auto& e : o.values) {
                std::string a = e.name, b = v.text;
                for (auto& c : b) c = char(std::tolower(static_cast<unsigned char>(c)));
                if (a == b) hint = "values are case-sensitive: " + e.name;
            }
            return diag("RANGE", "validate", who + " has no value '" + v.text + "'", v.span, domain(o), hint);
        }
        case OptType::Text:
            if (v.kind != Value::Kind::Name && v.kind != Value::Kind::String)
                return diag("TYPE", "validate", who + " takes a string", v.span, "string");
            out.text = v.text;
            return std::nullopt;
        case OptType::Node:
            if (v.kind == Value::Kind::String) {
                if (!passage_key(v.text))
                    return diag("TYPE", "validate", who + ": a quoted node is a passage or row key", v.span,
                                "\"passage:<64 hex>\"");
                out.text = v.text;
                out.node_quoted = true;
                return std::nullopt;
            }
            if (v.kind != Value::Kind::Number || v.text[0] == '-' ||
                v.text.find_first_of(".eE") != std::string::npos)
                return diag("TYPE", "validate", who + " takes a row number or a quoted passage ID", v.span,
                            "unsigned integer or \"passage:<64 hex>\"");
            out.text = v.text;
            return std::nullopt;
        case OptType::ResultRef:
            if (v.kind != Value::Kind::Name)
                return diag("TYPE", "validate", who + " takes the name of a " + o.result_kind + " result",
                            v.span, "name");
            out.text = v.text;
            return std::nullopt;
        case OptType::List: {
            if (v.kind != Value::Kind::Name && v.kind != Value::Kind::String)
                return diag("TYPE", "validate", who + " takes a comma-separated string", v.span, domain(o));
            std::string item;
            const auto flush = [&]() -> std::optional<Diagnostic> {
                const auto b = item.find_first_not_of(' '), e = item.find_last_not_of(' ');
                const std::string t = b == std::string::npos ? "" : item.substr(b, e - b + 1);
                item.clear();
                if (t.empty()) return diag("RANGE", "validate", who + " has an empty item", v.span, domain(o));
                if (std::none_of(o.values.begin(), o.values.end(), [&](const EnumValue& e) { return e.name == t; }))
                    return diag("RANGE", "validate", who + " has no value '" + t + "'", v.span, domain(o));
                if (std::find(out.list.begin(), out.list.end(), t) != out.list.end())
                    return diag("RANGE", "validate", who + " lists '" + t + "' twice", v.span, domain(o));
                out.list.push_back(t);
                return std::nullopt;
            };
            for (const char c : v.text) {
                if (c == ',') {
                    if (auto e = flush()) return e;
                } else {
                    item += c;
                }
            }
            if (auto e = flush()) return e;
            return std::nullopt;
        }
    }
    return std::nullopt;
}

Value default_value(const OptionSpec& o) {
    Value v;
    v.text = o.default_value;
    if (o.type == OptType::UInt || o.type == OptType::Number) v.kind = Value::Kind::Number;
    else if (o.type == OptType::List || o.type == OptType::Text) v.kind = Value::Kind::String;
    else v.kind = Value::Kind::Name;
    return v;
}

bool applies(const OptionSpec& o, const std::map<std::string, Resolved>& done) {
    if (o.when_option.empty()) return true;
    const auto it = done.find(o.when_option);
    return it != done.end() &&
           std::find(o.when_values.begin(), o.when_values.end(), it->second.text) != o.when_values.end();
}

std::optional<Diagnostic> resolve_options(const StatementSpec& spec, const std::vector<Option>& given,
                                          std::map<std::string, Resolved>& out) {
    std::map<std::string, const Option*> by_name;
    for (const auto& o : given) {
        if (by_name.count(o.name))
            return diag("DUPLICATE_OPTION", "validate", "option " + o.name + " is given twice", o.name_span,
                        {}, "keep one " + o.name + "=");
        by_name[o.name] = &o;
        if (std::none_of(spec.options.begin(), spec.options.end(),
                         [&](const OptionSpec& s) { return s.name == o.name; })) {
            std::string names;
            for (const auto& s : spec.options) names += (names.empty() ? "" : ", ") + s.name;
            return diag("UNKNOWN_OPTION", "validate", spec.keyword + " has no option " + o.name, o.name_span,
                        names.empty() ? "no options" : names);
        }
    }
    // Unconditional options first, so conditions can read them.
    for (const int pass : {0, 1}) {
        for (const auto& s : spec.options) {
            if ((pass == 0) != s.when_option.empty()) continue;
            const auto it = by_name.find(s.name);
            if (it != by_name.end()) {
                if (!applies(s, out)) {
                    std::string vals;
                    for (const auto& w : s.when_values) vals += (vals.empty() ? "" : " or ") + s.when_option + "=" + w;
                    const auto cur = out.find(s.when_option);
                    return diag("WRONG_MODE", "validate",
                                s.name + " applies only with " + vals + " (here " + s.when_option + "=" +
                                    (cur == out.end() ? "unset" : cur->second.text) + ")",
                                it->second->name_span, vals, "drop " + s.name + " or change " + s.when_option);
                }
                Resolved r;
                if (auto e = resolve(s, it->second->value, r)) return e;
                r.explicit_value = true;
                out[s.name] = std::move(r);
            } else if (!s.default_value.empty() && applies(s, out)) {
                Resolved r;
                if (auto e = resolve(s, default_value(s), r)) return e;  // registry bug
                out[s.name] = std::move(r);
            }
        }
    }
    return std::nullopt;
}

// ---- SELECT -----------------------------------------------------------------------

std::optional<Diagnostic> check_expr(const Expr& e, const std::string& table) {
    const auto& fields = tables().at(table);
    const auto field = [&](const std::string& n) -> const FieldSpec* {
        for (const auto& f : fields)
            if (f.name == n) return &f;
        return nullptr;
    };
    std::string names;
    for (const auto& f : fields) names += (names.empty() ? "" : ", ") + f.name;
    switch (e.kind) {
        case Expr::Kind::Or:
        case Expr::Kind::And:
        case Expr::Kind::Not:
            for (const auto& c : e.children)
                if (auto d = check_expr(*c, table)) return d;
            return std::nullopt;
        case Expr::Kind::Compare: {
            const FieldSpec* f = field(e.name);
            if (!f) return diag("UNKNOWN_FIELD", "validate", table + " has no field " + e.name, e.name_span, names);
            const Value& v = e.args[0];
            if (v.kind == Value::Kind::Null) return std::nullopt;  // unknown, never true
            const bool numeric = f->type == "uint" || f->type == "number";
            if (numeric && v.kind != Value::Kind::Number)
                return diag("TYPE", "validate", e.name + " is a number", v.span, "number or NULL");
            if (f->type == "bool" && v.kind != Value::Kind::True && v.kind != Value::Kind::False)
                return diag("TYPE", "validate", e.name + " is TRUE or FALSE", v.span, "TRUE, FALSE or NULL");
            if ((f->type == "string" || f->type == "key") && v.kind != Value::Kind::String &&
                v.kind != Value::Kind::Name)
                return diag("TYPE", "validate", e.name + " is a string", v.span, "string or NULL");
            if (!numeric && e.op != "=" && e.op != "!=" && e.op != "<>")
                return diag("TYPE", "validate", e.name + " compares only with = and !=", e.span, "= or !=");
            return std::nullopt;
        }
        case Expr::Kind::Call: {
            if (e.name == "missing") {
                if (e.args.size() != 1 || e.args[0].kind != Value::Kind::String)
                    return diag("TYPE", "validate", "missing takes one quoted field name", e.span, "missing(\"field\")");
                if (!field(e.args[0].text))
                    return diag("UNKNOWN_FIELD", "validate", table + " has no field " + e.args[0].text,
                                e.args[0].span, names);
                return std::nullopt;
            }
            if (e.name == "connected_to" || e.name == "isolated") {
                if (table != "nodes")
                    return diag("TYPE", "validate", e.name + " needs a node context (FROM nodes)", e.name_span,
                                "missing(\"field\")");
                if (e.name == "isolated" && !e.args.empty())
                    return diag("TYPE", "validate", "isolated takes no argument", e.span, "isolated()");
                if (e.name == "connected_to") {
                    if (e.args.size() != 1)
                        return diag("TYPE", "validate", "connected_to takes one node", e.span, "connected_to(node)");
                    const Value& v = e.args[0];
                    const bool row = v.kind == Value::Kind::Number && v.text[0] != '-' &&
                                     v.text.find_first_of(".eE") == std::string::npos;
                    if (!row && !(v.kind == Value::Kind::String && passage_key(v.text)))
                        return diag("TYPE", "validate", "connected_to takes a row or a quoted passage ID",
                                    v.span, "unsigned integer or \"passage:<64 hex>\"");
                }
                return std::nullopt;
            }
            return diag("UNKNOWN_FUNCTION", "validate", "no function " + e.name + "()", e.name_span,
                        table == "nodes" ? "missing, connected_to, isolated" : "missing");
        }
    }
    return std::nullopt;
}

const StatementSpec& spec_of(const Statement& s) {
    if (s.kind == Kind::Query || s.kind == Kind::Explain) return *find_spec(op_name(s.operation->op));
    return *find_spec(kind_name(s.kind));
}

bool valid_branch(const std::string& n) {
    if (n.empty() || n.size() > 64) return false;
    return std::all_of(n.begin(), n.end(), [](char c) {
        return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '_';
    });
}

}  // namespace

// ---- Public ---------------------------------------------------------------------------

const char* opt_type_name(OptType t) noexcept {
    switch (t) {
        case OptType::UInt: return "uint";
        case OptType::Number: return "number";
        case OptType::Bool: return "bool";
        case OptType::Enum: return "enum";
        case OptType::Text: return "string";
        case OptType::Node: return "node";
        case OptType::ResultRef: return "result";
        case OptType::List: return "list";
    }
    return "uint";
}

const std::vector<StatementSpec>& registry() {
    static const std::vector<StatementSpec> r = build_registry();
    return r;
}

const StatementSpec* find_spec(std::string_view keyword) {
    for (const auto& s : registry())
        if (s.keyword == keyword) return &s;
    return nullptr;
}

const std::vector<FieldSpec>* table_fields(std::string_view table) {
    const auto it = tables().find(std::string(table));
    return it == tables().end() ? nullptr : &it->second;
}

std::optional<Diagnostic> validate(const Statement& s, Checked& out) {
    out.statement = s;
    out.options.clear();
    const StatementSpec& spec = spec_of(s);
    out.result_kind = s.kind == Kind::Explain ? "explain" : spec.result_kind;
    out.effect = spec.effect;
    // SUBSTITUTE's one option belongs to the named result's statement: the
    // session validates it there, against that statement's registry entry.
    if (s.kind == Kind::Substitute) return std::nullopt;
    const std::vector<Option>& given = s.operation ? s.operation->options : s.options;
    if (auto e = resolve_options(spec, given, out.options)) return e;
    out.explain_options.clear();
    if (s.kind == Kind::Explain) {
        if (auto e = resolve_options(*find_spec("EXPLAIN"), s.options, out.explain_options)) return e;
        const auto after = out.explain_options.find("after");
        if (after != out.explain_options.end()) {
            if (!out.explain_options.count("budget"))
                return diag("WRONG_MODE", "validate", "after continues a chunked explanation: give its budget too",
                            after->second.span, "budget=N after=\"cursor:...\"");
            const std::string& t = after->second.text;
            const bool hex = t.size() == 7 + 64 && t.rfind("cursor:", 0) == 0 &&
                             std::all_of(t.begin() + 7, t.end(), [](char c) {
                                 return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f');
                             });
            if (!hex)
                return diag("TYPE", "validate", "after takes a cursor an explanation gave", after->second.span,
                            "\"cursor:<64 hex>\"");
        }
    }
    if (s.operation) {
        const Operation& o = *s.operation;
        if (o.op == Op::Select) {
            if (o.where)
                if (auto e = check_expr(*o.where, o.table)) return e;
            Resolved lim;
            lim.type = OptType::UInt;
            lim.uint = o.limit.value_or(100);
            lim.explicit_value = o.limit.has_value();
            lim.span = o.limit_span;
            out.options["limit"] = lim;
        }
        if (o.op == Op::Help && !o.topic.empty()) {
            std::string up = o.topic;
            for (auto& c : up) c = char(std::toupper(static_cast<unsigned char>(c)));
            if (!find_spec(up) && !table_fields(o.topic))
                return diag("UNDEFINED_NAME", "validate", "no help topic " + o.topic, o.topic_span,
                            "a statement keyword or a table");
        }
        if (o.op == Op::Packet) {
            const auto b = out.options.find("budget");
            if (b == out.options.end())
                return diag("REQUIRED", "validate", "PACKET needs budget=, the token budget", o.span, "budget=");
            const uint64_t reserve = out.options.at("reserve").uint;
            if (reserve >= b->second.uint)
                return diag("RANGE", "validate",
                            "reserve = " + std::to_string(reserve) + " leaves no evidence budget out of " +
                                std::to_string(b->second.uint),
                            out.options.at("reserve").span, "below budget");
            for (const char* name : {"facets", "against"}) {
                const auto f = out.options.find(name);
                if (f == out.options.end()) continue;
                std::size_t count = 0, start = 0;
                const std::string& t = f->second.text;
                while (true) {
                    const auto bar = name == std::string("against") ? std::string::npos : t.find('|', start);
                    const std::string piece = t.substr(start, bar == std::string::npos ? std::string::npos : bar - start);
                    const bool blank = piece.find_first_not_of(" \t\r\n") == std::string::npos;
                    if (blank)
                        return diag("TYPE", "validate", std::string(name) + " has an empty aspect", f->second.span,
                                    name == std::string("facets") ? "aspects separated by |" : "a non-empty claim");
                    ++count;
                    if (bar == std::string::npos || name == std::string("against")) break;
                    start = bar + 1;
                }
                if (count > 32)
                    return diag("RANGE", "validate", "at most 32 facets", f->second.span, "32 aspects or fewer");
            }
        }
        if (o.op == Op::Rerank && !out.options.count("candidates"))
            return diag("REQUIRED", "validate", "RERANK needs candidates=, the upstream ranked list", o.span,
                        "candidates=\"passage:<64 hex>,...\"");
        if (const auto c = out.options.find("candidates");
            c != out.options.end() && (o.op == Op::Rerank || o.op == Op::Packet)) {
            std::set<std::string> seen;
            std::size_t start = 0;
            const std::string& t = c->second.text;
            while (true) {
                const auto comma = t.find(',', start);
                std::string piece = t.substr(start, comma == std::string::npos ? std::string::npos : comma - start);
                const auto a = piece.find_first_not_of(" \t");
                const auto b = piece.find_last_not_of(" \t");
                piece = a == std::string::npos ? std::string() : piece.substr(a, b - a + 1);
                if (!piece.starts_with("passage:") || !passage_key(piece))
                    return diag("TYPE", "validate", "candidate '" + piece + "' is not a passage key", c->second.span,
                                "\"passage:<64 hex>,passage:<64 hex>\", best first");
                if (!seen.insert(piece).second)
                    return diag("TYPE", "validate", "candidate " + piece + " is repeated", c->second.span,
                                "each passage once");
                if (seen.size() > 1000)
                    return diag("RANGE", "validate", "at most 1000 candidates", c->second.span, "1000 or fewer");
                if (comma == std::string::npos) break;
                start = comma + 1;
            }
        }
        if (o.op == Op::Community) {
            if (const auto it = out.options.find("resolutions"); it != out.options.end()) {
                std::vector<std::string> parts;
                std::stringstream in(it->second.text);
                for (std::string p; std::getline(in, p, '|');) parts.push_back(p);
                if (!it->second.text.empty() && it->second.text.back() == '|') parts.push_back("");
                if (parts.empty() || parts.size() > 8)
                    return diag("RANGE", "validate", "resolutions takes 1 to 8 values", it->second.span,
                                "for example \"0.5|1|2\"");
                std::set<double> seen;
                for (const auto& p : parts) {
                    char* end = nullptr;
                    const double v = std::strtod(p.c_str(), &end);
                    if (p.empty() || end != p.c_str() + p.size() || !std::isfinite(v) || v <= 0)
                        return diag("RANGE", "validate", "resolution '" + p + "' is not a number above 0",
                                    it->second.span, "0 < resolution");
                    if (!seen.insert(v).second)
                        return diag("TYPE", "validate", "resolutions repeats " + p, it->second.span, "each once");
                }
            }
        }
        if (o.op == Op::Mapper) {
            std::size_t settings = 1;
            for (const char* name : {"overlaps", "lenses"}) {
                const auto it = out.options.find(name);
                if (it == out.options.end()) continue;
                std::vector<std::string> parts;
                std::stringstream in(it->second.text);
                for (std::string p; std::getline(in, p, '|');) parts.push_back(p);
                if (!it->second.text.empty() && it->second.text.back() == '|') parts.push_back("");
                const std::size_t cap = std::string(name) == "overlaps" ? 8 : 4;
                if (parts.empty() || parts.size() > cap)
                    return diag("RANGE", "validate", std::string(name) + " takes 1 to " + std::to_string(cap) + " values",
                                it->second.span, "for example \"0.1|0.3|0.5\"");
                std::set<std::string> seen;
                for (const auto& p : parts) {
                    if (std::string(name) == "overlaps") {
                        char* end = nullptr;
                        const double v = std::strtod(p.c_str(), &end);
                        if (p.empty() || end != p.c_str() + p.size() || !std::isfinite(v) || v < 0 || v >= 1)
                            return diag("RANGE", "validate", "overlap '" + p + "' is not a number in [0, 1)",
                                        it->second.span, "0 <= overlap < 1");
                    } else if (p != "degree" && p != "eccentricity" && p != "density" && p != "component" &&
                               p != "time" && p != "disagreement" && p != "relevance") {
                        return diag("TYPE", "validate", "unknown lens '" + p + "'", it->second.span,
                                    "degree, eccentricity, density, component, time, disagreement or relevance");
                    }
                    if (!seen.insert(p).second)
                        return diag("TYPE", "validate", std::string(name) + " repeats " + p, it->second.span, "each once");
                }
                settings *= parts.size();
            }
            if (settings > 16)
                return diag("RANGE", "validate", "a sweep of " + std::to_string(settings) + " settings; at most 16",
                            o.span, "fewer overlaps or lenses");
            // A lens that needs an input, named as the lens or in the sweep.
            std::set<std::string> used{out.options.at("lens").text};
            if (const auto it = out.options.find("lenses"); it != out.options.end()) {
                std::stringstream in(it->second.text);
                for (std::string p; std::getline(in, p, '|');) used.insert(p);
            }
            for (const auto& [lens, needs] : {std::pair<const char*, const char*>{"time", "time_field"},
                                              std::pair<const char*, const char*>{"relevance", "query"}})
                if (used.count(lens) && (!out.options.count(needs) || out.options.at(needs).text.empty()))
                    return diag("REQUIRED", "validate", std::string("lens ") + lens + " needs " + needs, o.span,
                                std::string(needs) + "=");
        }
        if (o.op == Op::Predict) {
            const std::string& u = out.options.at("universe").text;
            if (u == "local" && !out.options.count("seed_node"))
                return diag("REQUIRED", "validate", "universe=local needs seed_node", o.span, "seed_node=");
            if (u == "rerank" && !out.options.count("pairs"))
                return diag("REQUIRED", "validate", "universe=rerank needs pairs (a named proposal result)",
                            o.span, "pairs=");
        }
        for (const auto* n : {o.from ? &*o.from : nullptr, o.to ? &*o.to : nullptr}) {
            if (!n) continue;
            if (n->quoted && !passage_key(n->text))
                return diag("TYPE", "validate", "a quoted node is a passage or row key", n->span, "\"passage:<64 hex>\" or \"row:<64 hex>\"");
            if (!n->quoted && (n->text.size() > 10 || std::strtoull(n->text.c_str(), nullptr, 10) > UINT32_MAX))
                return diag("RANGE", "validate", "row " + n->text + " is out of range", n->span,
                            "a row of the node table");
        }
    }
    if (s.kind == Kind::Exclude && s.target_kind == "edge" && out.options.at("mode").text == "recompute")
        return diag("WRONG_MODE", "validate", "mode=recompute applies to a passage or a family; an edge is masked",
                    out.options.at("mode").span, "mode=mask");
    if (s.kind == Kind::Apply) {
        if (const auto it = out.options.find("edge"); it != out.options.end()) {
            const std::string& t = it->second.text;
            const auto dash = t.find('-');
            const auto digits = [](std::string_view x) {
                return !x.empty() && x.size() <= 10 && std::all_of(x.begin(), x.end(), [](char c) { return c >= '0' && c <= '9'; });
            };
            if (dash == std::string::npos || !digits(std::string_view(t).substr(0, dash)) ||
                !digits(std::string_view(t).substr(dash + 1)) || t.substr(0, dash) == t.substr(dash + 1))
                return diag("TYPE", "validate", "edge is \"A-B\", two different rows", it->second.span, "\"A-B\"");
        }
    }
    if (s.operation && s.operation->op == Op::Consistency && out.options.count("mode") &&
        out.options.at("mode").text == "coordinates" && !out.options.count("maps"))
        return diag("REQUIRED", "validate", "mode=coordinates needs maps=, a host-bound restriction map",
                    out.options.at("mode").span, "maps=\"<name>\"");
    if (s.operation && s.operation->op == Op::Consistency && out.options.count("mode") &&
        out.options.at("mode").text == "units" &&
        (!out.options.count("field") || out.options.at("field").text.empty()))
        return diag("REQUIRED", "validate", "mode=units needs field=, the metadata field holding a quantity",
                    out.options.at("mode").span, "field=\"<name>\"");
    if (s.kind == Kind::Compare) {
        const auto& m = out.options.at("measures").list;
        const auto& values = spec.options[0].values;
        const bool unsupported_measure = std::any_of(m.begin(), m.end(), [&](const std::string& x) {
            return std::any_of(values.begin(), values.end(),
                               [&](const EnumValue& v) { return v.name == x && !v.supported; });
        });
        const bool needs = !unsupported_measure && std::any_of(m.begin(), m.end(), [](const std::string& x) {
            return x == "paths" || x == "ranks" || x == "source_coverage";
        });
        const auto ref = out.options.find("reference");
        const bool topology = std::find(m.begin(), m.end(), "topology") != m.end();
        if (needs && ref == out.options.end())
            return diag("REQUIRED", "validate", "paths, ranks and source_coverage need reference=", s.span,
                        "reference=<named path or hits result>");
        const bool wants_path = std::any_of(m.begin(), m.end(),
                                            [](const std::string& x) { return x == "paths" || x == "source_coverage"; });
        const bool wants_hits = std::find(m.begin(), m.end(), "ranks") != m.end();
        if (topology && ref != out.options.end() && (wants_path || wants_hits))
            return diag("WRONG_MODE", "validate",
                        "a topology reference is a homology result, unlike the reference of paths, ranks or "
                        "source_coverage; compare them in two statements",
                        out.options.at("measures").span, "measures=\"topology\"");
        if (wants_path && wants_hits)
            return diag("WRONG_MODE", "validate",
                        "ranks need a hits reference and paths or source_coverage a path reference; compare them "
                        "in two statements",
                        out.options.at("measures").span, "measures=\"ranks\" or measures=\"paths\"");
        if (!needs && !topology && !unsupported_measure && ref != out.options.end())
            return diag("WRONG_MODE", "validate", "reference applies only with paths, ranks, source_coverage or topology",
                        ref->second.span, "measures including paths");
    }
    return std::nullopt;
}

std::optional<std::filesystem::path> save_destination(std::string_view uri, const std::filesystem::path& root,
                                                      std::string& why) {
    std::string_view p = uri;
    if (p.starts_with("file://")) p.remove_prefix(7);
    else if (p.find("://") != std::string_view::npos) {
        why = "only file destinations are supported";
        return std::nullopt;
    }
    if (p.empty()) {
        why = "an empty destination";
        return std::nullopt;
    }
    std::error_code ec;
    const auto base = std::filesystem::weakly_canonical(root, ec).lexically_normal();
    std::filesystem::path dest(p);
    if (dest.is_relative()) dest = base / dest;
    dest = std::filesystem::weakly_canonical(dest, ec).lexically_normal();
    const auto rel = dest.lexically_relative(base);
    if (rel.empty() || *rel.begin() == ".." || rel == ".") {
        why = std::string(uri) + " is outside the granted destination " + base.string();
        return std::nullopt;
    }
    return dest;
}

CheckResult check(std::string_view text, bool script_mode, const Environment& env0, const Limits& limits) {
    CheckResult out;
    ParseResult parsed = parse(text, script_mode, limits);
    if (parsed.error) {
        out.error = parsed.error;
        return out;
    }
    Environment env = env0;
    std::set<std::filesystem::path> destinations;
    for (std::size_t i = 0; i < parsed.script.statements.size(); ++i) {
        const Statement& s = parsed.script.statements[i];
        Checked c;
        auto fail = [&](Diagnostic d) {
            d.statement = i;
            locate(d, text);
            out.statements.clear();
            out.effects.clear();
            out.error = std::move(d);
            return out;
        };
        if (auto e = validate(s, c)) return fail(*e);
        const StatementSpec& spec = spec_of(s);
        if (s.operation) {
            const Operation& o = *s.operation;
            if (!spec.supported) return fail(diag("UNSUPPORTED", "plan", spec.note, o.span));
            for (const auto& os : spec.options) {
                const auto it = c.options.find(os.name);
                if (it == c.options.end()) continue;
                if (!os.supported) return fail(diag("UNSUPPORTED", "plan", os.name + ": " + os.note, it->second.span));
                for (const auto& ev : os.values)
                    if (!ev.supported && it->second.text == ev.name)
                        return fail(diag("UNSUPPORTED", "plan", os.name + "=" + ev.name + ": " + ev.note,
                                         it->second.span, domain(os)));
                if (os.type == OptType::ResultRef) {
                    const auto r = env.results.find(it->second.text);
                    if (r == env.results.end())
                        return fail(diag("UNDEFINED_NAME", "plan", "no result named " + it->second.text,
                                         it->second.span, "a " + os.result_kind + " result"));
                    if (r->second != os.result_kind)
                        return fail(diag("TYPE", "plan", it->second.text + " is a " + r->second + " result, not " +
                                                             os.result_kind, it->second.span, os.result_kind));
                }
            }
            if (o.op == Op::Select && c.options.at("limit").uint > limits.max_rows)
                return fail(diag("LIMIT", "plan", "LIMIT " + std::to_string(c.options.at("limit").uint) +
                                                      " is above max_rows " + std::to_string(limits.max_rows),
                                 o.limit_span, "at most " + std::to_string(limits.max_rows)));
            if (!s.alias.empty()) {
                if (env.results.count(s.alias))
                    return fail(diag("NAME_IN_USE", "plan", "a result named " + s.alias + " exists; results are immutable",
                                     s.alias_span, {}, "choose another name"));
                env.results[s.alias] = c.result_kind;
                if (limits.max_results != 0 && env.results.size() > limits.max_results)
                    return fail(diag("LIMIT", "plan",
                                     "a session retains at most " + std::to_string(limits.max_results) +
                                         " named results",
                                     s.alias_span, {}, "reuse fewer names, or raise query.max_results"));
            }
        }
        const auto base_write = [&]() -> std::optional<Diagnostic> {
            if (env.active != "base") return std::nullopt;
            return diag("IMMUTABLE_BASELINE", "plan",
                        std::string(kind_name(s.kind)) + " on base: the baseline is read-only", s.span, {},
                        "FORK a branch from base and USE it");
        };
        const auto branch = [&](const std::string& n, Span sp) -> std::optional<Diagnostic> {
            if (env.branches.count(n)) return std::nullopt;
            return diag("UNDEFINED_NAME", "plan", "no branch named " + n, sp, "a branch");
        };
        if (!env.experiments && needs_experiments(kind_name(s.kind)))
            return fail(diag("CAPABILITY", "plan",
                             std::string(kind_name(s.kind)) + ": this session inspects only; experiments are not enabled",
                             s.span, {}, "open the session with transient experiments"));
        switch (s.kind) {
            case Kind::Fork:
                if (s.name == "base")
                    return fail(diag("RESERVED_NAME", "plan", "base is the baseline's name", s.name_span));
                if (!valid_branch(s.name))
                    return fail(diag("RANGE", "plan", "a branch name has at most 64 characters", s.name_span));
                if (env.branches.count(s.name))
                    return fail(diag("NAME_IN_USE", "plan", "branch " + s.name + " exists", s.name_span, {},
                                     "DISCARD it first or choose another name"));
                if (auto e = branch(s.other, s.other_span)) return fail(*e);
                env.branches.insert(s.name);
                break;
            case Kind::Use:
                if (auto e = branch(s.name, s.name_span)) return fail(*e);
                env.active = s.name;
                break;
            case Kind::Discard:
                if (s.name == "base")
                    return fail(diag("IMMUTABLE_BASELINE", "plan", "the baseline cannot be discarded", s.name_span));
                if (auto e = branch(s.name, s.name_span)) return fail(*e);
                env.branches.erase(s.name);
                if (env.active == s.name) env.active = "base";
                break;
            case Kind::Apply: {
                if (auto e = base_write()) return fail(*e);
                const auto r = env.results.find(s.name);
                if (r == env.results.end())
                    return fail(diag("UNDEFINED_NAME", "plan", "no result named " + s.name, s.name_span,
                                     "a proposals result", "name a PREDICT with AS"));
                if (r->second != "proposals")
                    return fail(diag("TYPE", "plan", s.name + " is a " + r->second + " result, not proposals",
                                     s.name_span, "proposals"));
                break;
            }
            case Kind::Exclude:
            case Kind::Undo:
            case Kind::Redo:
                if (auto e = base_write()) return fail(*e);
                break;
            case Kind::Compare: {
                if (auto e = branch(s.name, s.name_span)) return fail(*e);
                if (auto e = branch(s.other, s.other_span)) return fail(*e);
                const auto& m = c.options.at("measures");
                const OptionSpec& ms = spec.options[0];
                for (const auto& x : m.list)
                    for (const auto& ev : ms.values)
                        if (ev.name == x && !ev.supported)
                            return fail(diag("UNSUPPORTED", "plan", "measures " + x + ": " + ev.note, m.span));
                if (const auto ref = c.options.find("reference"); ref != c.options.end()) {
                    const bool ranks = std::find(m.list.begin(), m.list.end(), "ranks") != m.list.end();
                    const bool path = std::any_of(m.list.begin(), m.list.end(), [](const std::string& v) {
                        return v == "paths" || v == "source_coverage";
                    });
                    const std::string want = ranks ? "hits" : path ? "path" : "homology";
                    const auto r = env.results.find(ref->second.text);
                    if (r == env.results.end())
                        return fail(diag("UNDEFINED_NAME", "plan", "no result named " + ref->second.text,
                                         ref->second.span, "a " + want + " result"));
                    if (r->second != want)
                        return fail(diag("TYPE", "plan", ref->second.text + " is a " + r->second +
                                                             " result, not " + want, ref->second.span, want));
                }
                break;
            }
            case Kind::Substitute: {
                const auto r = env.results.find(s.name);
                if (r == env.results.end())
                    return fail(diag("UNDEFINED_NAME", "plan", "no result named " + s.name, s.name_span,
                                     "a hits result", "name a SEARCH, NEAREST, EXPLORE or RERANK with AS"));
                if (r->second != "hits")
                    return fail(diag("TYPE", "plan", s.name + " is a " + r->second + " result, not hits",
                                     s.name_span, "hits"));
                break;
            }
            case Kind::Restore: {
                if (s.name == "base")
                    return fail(diag("RESERVED_NAME", "plan", "base is the baseline's name", s.name_span));
                if (!valid_branch(s.name))
                    return fail(diag("RANGE", "plan", "a branch name has at most 64 characters", s.name_span));
                if (env.branches.count(s.name))
                    return fail(diag("NAME_IN_USE", "plan", "branch " + s.name + " exists", s.name_span, {},
                                     "DISCARD it first or choose another name"));
                if (!env.save_root)
                    return fail(diag("CAPABILITY", "plan", "no directory is granted for RESTORE", s.text_span, {},
                                     "grant a directory (aprn: --output-dir DIR)"));
                std::string why;
                const auto src = save_destination(s.text, *env.save_root, why);
                if (!src) return fail(diag("CAPABILITY", "plan", why, s.text_span));
                std::error_code ec;
                if (!std::filesystem::is_regular_file(*src, ec) && !destinations.count(*src))
                    return fail(diag("NOT_FOUND", "plan", src->string() + " does not exist", s.text_span));
                env.branches.insert(s.name);
                break;
            }
            case Kind::Save: {
                if (!env.save_root)
                    return fail(diag("CAPABILITY", "plan", "no destination is granted for SAVE", s.text_span, {},
                                     "grant a directory (aprn: --output-dir DIR)"));
                std::string why;
                const auto dest = save_destination(s.text, *env.save_root, why);
                if (!dest) return fail(diag("CAPABILITY", "plan", why, s.text_span));
                std::error_code ec;
                if (std::filesystem::exists(*dest, ec) || destinations.count(*dest))
                    return fail(diag("DESTINATION_EXISTS", "plan", dest->string() + " exists; SAVE never overwrites",
                                     s.text_span, {}, "choose a new name"));
                destinations.insert(*dest);
                const bool result = env.results.count(s.name), br = env.branches.count(s.name);
                if (result && br)
                    return fail(diag("AMBIGUOUS", "plan", s.name + " names both a result and a branch", s.name_span,
                                     {}, "rename the result"));
                if (!result && !br)
                    return fail(diag("UNDEFINED_NAME", "plan", "no result or branch named " + s.name, s.name_span));
                break;
            }
            default: break;
        }
        out.effects.insert(c.effect);
        out.statements.push_back(std::move(c));
    }
    return out;
}

std::string diagnostic_json(const Diagnostic& d) {
    util::JsonWriter w;
    w.begin_object();
    w.key("code"); w.value(d.code);
    w.key("stage"); w.value(d.stage);
    w.key("message"); w.value(d.message);
    w.key("begin");
    if (d.span) w.value(d.span->begin); else w.null_value();
    w.key("end");
    if (d.span) w.value(d.span->end); else w.null_value();
    w.key("line"); w.value(d.line);
    w.key("column"); w.value(d.column);
    w.key("expected"); w.value(d.expected);
    w.key("hint"); w.value(d.hint);
    w.key("statement"); w.value(static_cast<uint64_t>(d.statement));
    w.end_object();
    return w.take();
}

static void write_spec(util::JsonWriter& w, const StatementSpec& s) {
    w.begin_object();
    w.key("keyword"); w.value(s.keyword);
    w.key("syntax"); w.value(s.syntax);
    w.key("result"); w.value(s.result_kind);
    w.key("effect"); w.value(s.effect);
    w.key("supported"); w.value(s.supported);
    if (!s.note.empty()) { w.key("note"); w.value(s.note); }
    w.key("doc"); w.value(s.doc);
    w.key("options");
    w.begin_array();
    for (const auto& o : s.options) {
        w.begin_object();
        w.key("name"); w.value(o.name);
        w.key("type"); w.value(opt_type_name(o.type));
        w.key("supported"); w.value(o.supported);
        if (!o.note.empty()) { w.key("note"); w.value(o.note); }
        if (!o.default_value.empty()) { w.key("default"); w.value(o.default_value); }
        if (o.type == OptType::UInt || o.type == OptType::Number) { w.key("domain"); w.value(bounds(o)); }
        if (!o.values.empty()) {
            w.key("values");
            w.begin_array();
            for (const auto& v : o.values) {
                w.begin_object();
                w.key("name"); w.value(v.name);
                w.key("supported"); w.value(v.supported);
                if (!v.note.empty()) { w.key("note"); w.value(v.note); }
                w.end_object();
            }
            w.end_array();
        }
        if (!o.result_kind.empty()) { w.key("result"); w.value(o.result_kind); }
        if (!o.when_option.empty()) {
            w.key("when");
            w.begin_object();
            w.key("option"); w.value(o.when_option);
            w.key("values");
            w.begin_array();
            for (const auto& v : o.when_values) w.value(v);
            w.end_array();
            w.end_object();
        }
        w.key("doc"); w.value(o.doc);
        w.end_object();
    }
    w.end_array();
    w.end_object();
}

static void write_table(util::JsonWriter& w, const std::vector<FieldSpec>& fields) {
    w.begin_array();
    for (const auto& f : fields) {
        w.begin_object();
        w.key("name"); w.value(f.name);
        w.key("type"); w.value(f.type);
        w.key("nullable"); w.value(f.nullable);
        w.end_object();
    }
    w.end_array();
}

bool needs_experiments(std::string_view k) noexcept {
    for (const std::string_view e : {"FORK", "APPLY", "EXCLUDE", "UNDO", "REDO", "RESTORE"})
        if (k == e) return true;
    return false;
}

std::string registry_json() {
    util::JsonWriter w;
    w.begin_object();
    w.key("dialect"); w.value(static_cast<uint32_t>(kDialect));
    w.key("statements");
    w.begin_array();
    for (const auto& s : registry()) {
        write_spec(w, s);
    }
    w.end_array();
    w.key("tables");
    w.begin_object();
    for (const auto& [t, fields] : tables()) {
        w.key(t);
        write_table(w, fields);
    }
    w.end_object();
    w.key("functions");
    w.begin_array();
    for (const auto* f : {"missing(\"field\")", "connected_to(node)", "isolated()"}) w.value(f);
    w.end_array();
    w.end_object();
    return w.take();
}

std::string registry_json(std::string_view topic) {
    std::string up(topic), low(topic);
    for (auto& c : up) c = static_cast<char>(std::toupper(static_cast<unsigned char>(c)));
    for (auto& c : low) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    util::JsonWriter w;
    if (const auto* s = find_spec(up)) {
        write_spec(w, *s);
        return w.take();
    }
    if (const auto* f = table_fields(low)) {
        w.begin_object();
        w.key("table"); w.value(low);
        w.key("fields");
        write_table(w, *f);
        w.end_object();
        return w.take();
    }
    return {};
}

}  // namespace apeiron::query::cql2
