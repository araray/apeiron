/// @file apeiron_v2.cpp
/// The typed-result C ABI (apeiron_v2.h): aprn_v2_* beside the aprn_* symbols.

#include "apeiron/bindings/apeiron_v2.h"

#include "apeiron/ArenaSession.hpp"
#include "apeiron/query/Cql2.hpp"
#include "apeiron/query/Cql2Session.hpp"
#include "apeiron/util/Json.hpp"

#include <confy/Value.hpp>

#include <cstddef>
#include <cstdio>
#include <filesystem>
#include <optional>
#include <memory>
#include <mutex>
#include <new>
#include <set>
#include <stop_token>
#include <string>
#include <string_view>
#include <vector>

struct aprn_v2_result {
    int32_t status = 0;
    std::string json;
};

struct aprn_v2_cancel {
    std::stop_source source;
};

struct aprn_v2_session {
    std::shared_ptr<apeiron::ArenaSession> arena;
    std::unique_ptr<apeiron::query::cql2::Session> cql;
    uint32_t flags = 0;
    bool embed = false;
    bool save = false;
    std::mutex run_mutex;  ///< One command at a time (API-02)
};

namespace {

namespace cql2 = apeiron::query::cql2;
using apeiron::util::JsonWriter;

// The fields through `flags` are required; options_json is the trailing member.
constexpr std::size_t kRequiredSize = offsetof(aprn_v2_options, options_json);
constexpr std::size_t kKnownSize = sizeof(aprn_v2_options);

/// The status of an exit class (UX-01) of the dialect-2 session.
int32_t status_of_exit(int exit_code) {
    switch (exit_code) {
    case 0: return APRN_V2_OK;
    case 2: return APRN_V2_E_INVALID;
    case 3: return APRN_V2_E_IO;
    case 4: return APRN_V2_E_UNAVAILABLE;
    case 5: return APRN_V2_E_LIMIT;
    case 6: return APRN_V2_E_STALE;
    case 7: return APRN_V2_E_NUMERICAL;
    case 130: return APRN_V2_E_CANCELED;
    default: return APRN_V2_E_INTERNAL;
    }
}

const char* code_of_status(int32_t status) {
    switch (status) {
    case APRN_V2_E_INVALID: return "INVALID_INPUT";
    case APRN_V2_E_UNAVAILABLE: return "UNAVAILABLE";
    case APRN_V2_E_IO: return "IO";
    case APRN_V2_E_LIMIT: return "LIMIT";
    case APRN_V2_E_CANCELED: return "INTERRUPTED";
    case APRN_V2_E_STALE: return "STALE";
    case APRN_V2_E_NUMERICAL: return "NUMERICAL";
    case APRN_V2_E_VERSION: return "UNSUPPORTED_VERSION";
    default: return "INTERNAL";
    }
}

/// An ERROR envelope produced by the ABI itself (before or around a session).
std::string error_envelope(const std::string& operation_id, int32_t status, std::string_view stage,
                           const std::string& message, std::optional<std::size_t> at = std::nullopt) {
    JsonWriter w;
    w.begin_object();
    w.key("schema"); w.value("aprn.result/2.0");
    w.key("operation_id"); w.value(operation_id);
    w.key("status"); w.value("ERROR");
    w.key("context"); w.null_value();
    w.key("warnings"); w.begin_array(); w.end_array();
    w.key("result");
    w.begin_object();
    w.key("kind"); w.value("error");
    w.key("code"); w.value(code_of_status(status));
    w.key("stage"); w.value(stage);
    w.key("message"); w.value(message);
    w.key("begin");
    if (at) w.value(static_cast<uint64_t>(*at)); else w.null_value();
    w.key("end");
    if (at) w.value(static_cast<uint64_t>(*at + 1)); else w.null_value();
    w.end_object();
    w.end_object();
    return w.take();
}

/// Hand a result to the caller; on allocation failure the slot stays NULL.
int32_t give(aprn_v2_result** out, int32_t status, std::string json) {
    if (out == nullptr) return status;
    auto* r = new (std::nothrow) aprn_v2_result;
    if (r != nullptr) {
        r->status = status;
        r->json = std::move(json);
    }
    *out = r;
    return status;
}

int32_t fail(aprn_v2_result** out, int32_t status, std::string_view stage, const std::string& message,
             std::optional<std::size_t> at = std::nullopt, const std::string& op = "aprn.v2") {
    try {
        return give(out, status, error_envelope(op, status, stage, message, at));
    } catch (...) {
        if (out != nullptr) *out = nullptr;
        return status;
    }
}

/// Bytes as text: null data only with size 0; no embedded NUL. Returns the
/// offset of an offending NUL, or npos.
std::optional<std::string_view> text_of(aprn_v2_bytes b, std::size_t& nul_at) {
    nul_at = std::string_view::npos;
    if (b.data == nullptr && b.size != 0) return std::nullopt;
    const std::string_view t(b.data == nullptr ? "" : reinterpret_cast<const char*>(b.data), b.size);
    nul_at = t.find('\0');
    return t;
}

/// Parse options_json strictly: an object, no repeated member at any depth.
confy::Value parse_strict(std::string_view text, std::string& why) {
    std::vector<std::set<std::string>> seen;
    bool repeated = false;
    const auto cb = [&](int /*depth*/, confy::Value::parse_event_t ev, confy::Value& parsed) {
        using E = confy::Value::parse_event_t;
        if (ev == E::object_start) seen.emplace_back();
        else if (ev == E::object_end) seen.pop_back();
        else if (ev == E::key && !seen.empty()) {
            const auto k = parsed.get<std::string>();
            if (!seen.back().insert(k).second) {
                if (!repeated) why = "options_json repeats the member \"" + k + "\"";
                repeated = true;
            }
        }
        return true;
    };
    confy::Value v = confy::Value::parse(text.begin(), text.end(), cb, false);
    if (v.is_discarded()) {
        why = "options_json is not valid JSON";
        return confy::Value();
    }
    if (repeated) return confy::Value();
    if (!v.is_object()) {
        why = "options_json is not a JSON object";
        return confy::Value();
    }
    return v;
}

bool is_uint(const confy::Value& v) { return v.is_number_unsigned() || (v.is_number_integer() && v.get<int64_t>() >= 0); }

}  // namespace

extern "C" {

uint32_t aprn_v2_abi_major(void) { return APRN_V2_ABI_MAJOR; }

int32_t aprn_v2_open(aprn_v2_bytes path, const aprn_v2_options* options, aprn_v2_session** out,
                     aprn_v2_result** error) {
    if (out != nullptr) *out = nullptr;
    if (error != nullptr) *error = nullptr;
    if (out == nullptr) return fail(error, APRN_V2_E_INVALID, "open", "out is NULL");
    if (options == nullptr) return fail(error, APRN_V2_E_INVALID, "open", "options is NULL");
    if (options->struct_size < kRequiredSize)
        return fail(error, APRN_V2_E_INVALID, "open",
                    "options.struct_size " + std::to_string(options->struct_size) + " is below the " +
                        std::to_string(kRequiredSize) + " bytes through flags");
    if (options->abi_major != APRN_V2_ABI_MAJOR)
        return fail(error, APRN_V2_E_VERSION, "open",
                    "ABI major " + std::to_string(options->abi_major) + " requested; this library is " +
                        std::to_string(APRN_V2_ABI_MAJOR) + "." + std::to_string(APRN_V2_ABI_MINOR));
    if ((options->flags & ~APRN_V2_FLAG_EXPERIMENTS) != 0)
        return fail(error, APRN_V2_E_INVALID, "open",
                    "unknown flags 0x" + [&] {
                        char buf[16];
                        std::snprintf(buf, sizeof buf, "%x", options->flags & ~APRN_V2_FLAG_EXPERIMENTS);
                        return std::string(buf);
                    }());
    if (options->max_workers != 0 || options->max_scratch_bytes != 0)
        return fail(error, APRN_V2_E_UNAVAILABLE, "open",
                    "this engine takes its own worker count and scratch bound; pass 0 for the defaults");
    std::size_t nul = 0;
    const auto p = text_of(path, nul);
    if (!p) return fail(error, APRN_V2_E_INVALID, "open", "path: NULL data with a nonzero size");
    if (p->empty()) return fail(error, APRN_V2_E_INVALID, "open", "path is empty");
    if (nul != std::string_view::npos) return fail(error, APRN_V2_E_INVALID, "open", "path has an embedded NUL", nul);
    // The trailing member is read only when the caller's struct holds it.
    aprn_v2_bytes json_bytes{nullptr, 0};
    if (options->struct_size >= kKnownSize) json_bytes = options->options_json;
    try {
        const auto jt = text_of(json_bytes, nul);
        if (!jt) return fail(error, APRN_V2_E_INVALID, "open", "options_json: NULL data with a nonzero size");
        if (nul != std::string_view::npos)
            return fail(error, APRN_V2_E_INVALID, "open", "options_json has an embedded NUL", nul);
        confy::Value o = confy::Value::object();
        if (!jt->empty()) {
            std::string why;
            o = parse_strict(*jt, why);
            if (!why.empty()) return fail(error, APRN_V2_E_INVALID, "open", why);
        }
        apeiron::ArenaSession::Options ao;
        ao.read_only = true;
        cql2::SessionOptions so;
        so.experiments = (options->flags & APRN_V2_FLAG_EXPERIMENTS) != 0;
        std::vector<std::pair<std::string, uint64_t>> limits;
        uint64_t deadline = 0;
        for (const auto& [k, v] : o.items()) {
            const auto bad = [&](const char* want) {
                return fail(error, APRN_V2_E_INVALID, "open", "options_json \"" + k + "\" must be " + want);
            };
            if (k == "max_workers" || k == "max_scratch_bytes")
                return fail(error, APRN_V2_E_INVALID, "open",
                            "options_json \"" + k + "\" duplicates the options field of that name");
            if (k == "output_dir" || k == "operation_prefix" || k == "embed_cmd" || k == "embed_model") {
                if (!v.is_string()) return bad("a string");
                const auto s = v.get<std::string>();
                if (s.find('\0') != std::string::npos) return bad("a string without NUL");
                if (k == "output_dir") so.save_root = std::filesystem::path(s);
                else if (k == "operation_prefix") so.operation_prefix = s;
                else if (k == "embed_cmd") ao.embed_cmd = s;
                else ao.embed_model = s;
            } else if (k == "graph_k" || k == "deadline_ms" || k == "apply_budget") {
                if (!is_uint(v)) return bad("a non-negative integer");
                const auto n = v.get<uint64_t>();
                if (k == "graph_k") {
                    if (n == 0 || n > 1024) return bad("between 1 and 1024");
                    ao.graph_k = static_cast<uint32_t>(n);
                } else if (k == "deadline_ms") deadline = n;
                else so.apply_budget = n;
            } else if (k == "limits") {
                if (!v.is_object()) return bad("an object of limit names to integers");
                for (const auto& [ln, lv] : v.items()) {
                    if (!is_uint(lv)) return bad("an object of limit names to integers");
                    limits.emplace_back(ln, lv.get<uint64_t>());
                }
            } else {
                return fail(error, APRN_V2_E_INVALID, "open", "options_json has the unknown member \"" + k + "\"");
            }
        }
        for (const auto& [name, value] : limits)
            if (const auto why = cql2::apply_named_limit(so.limits, name, value))
                return fail(error, APRN_V2_E_INVALID, "open", *why);
        so.deadline_ms = deadline;
        const std::string path_s(*p);
        auto opened = apeiron::ArenaSession::open(path_s, ao);
        if (!opened)
            return fail(error, APRN_V2_E_IO, "open",
                        "cannot open a session on " + path_s + " (missing file, empty arena or no index)");
        auto s = std::make_unique<aprn_v2_session>();
        s->arena = std::make_shared<apeiron::ArenaSession>(std::move(*opened));
        s->flags = options->flags;
        s->embed = !ao.embed_cmd.empty();
        s->save = so.save_root.has_value();
        s->cql = std::make_unique<cql2::Session>(*s->arena, std::move(so));
        *out = s.release();
        return APRN_V2_OK;
    } catch (const std::bad_alloc&) {
        if (error != nullptr) *error = nullptr;
        return APRN_V2_E_INTERNAL;
    } catch (const std::exception& e) {
        return fail(error, APRN_V2_E_INTERNAL, "open", e.what());
    }
}

int32_t aprn_v2_execute(aprn_v2_session* session, aprn_v2_bytes cql, const aprn_v2_cancel* token,
                        aprn_v2_result** out) {
    if (out != nullptr) *out = nullptr;
    if (out == nullptr) return APRN_V2_E_INVALID;
    if (session == nullptr || !session->cql) return fail(out, APRN_V2_E_INVALID, "execute", "session is NULL");
    std::size_t nul = 0;
    const auto text = text_of(cql, nul);
    if (!text) return fail(out, APRN_V2_E_INVALID, "execute", "cql: NULL data with a nonzero size");
    if (nul != std::string_view::npos)
        return fail(out, APRN_V2_E_INVALID, "execute", "the statement has an embedded NUL", nul);
    try {
        // The request is copied before the work starts.
        const std::string body(*text);
        std::lock_guard lock(session->run_mutex);
        const auto report = session->cql->run(body, false, token != nullptr ? token->source.get_token()
                                                                           : std::stop_token{});
        if (report.outcomes.empty()) return fail(out, APRN_V2_E_INTERNAL, "execute", "no outcome");
        const auto& o = report.outcomes.back();
        int32_t status = APRN_V2_OK;
        if (o.status == "ERROR") status = status_of_exit(o.exit_code);
        else if (o.status == "PARTIAL") status = APRN_V2_PARTIAL;
        else if (o.status == "DEGRADED") status = APRN_V2_DEGRADED;
        return give(out, status, o.json);
    } catch (const std::bad_alloc&) {
        *out = nullptr;
        return APRN_V2_E_INTERNAL;
    } catch (const std::exception& e) {
        return fail(out, APRN_V2_E_INTERNAL, "execute", e.what());
    }
}

int32_t aprn_v2_capabilities(aprn_v2_session* session, aprn_v2_result** out) {
    if (out != nullptr) *out = nullptr;
    if (out == nullptr) return APRN_V2_E_INVALID;
    if (session == nullptr || !session->cql) return fail(out, APRN_V2_E_INVALID, "capabilities", "session is NULL");
    try {
        std::lock_guard lock(session->run_mutex);
        const bool experiments = (session->flags & APRN_V2_FLAG_EXPERIMENTS) != 0;
        const auto registry = confy::Value::parse(cql2::registry_json());
        std::set<std::string> variants = {"error"};
        JsonWriter w;
        w.begin_object();
        w.key("schema"); w.value("aprn.capabilities/1");
        w.key("abi");
        w.begin_object();
        w.key("major"); w.value(static_cast<uint32_t>(APRN_V2_ABI_MAJOR));
        w.key("minor"); w.value(static_cast<uint32_t>(APRN_V2_ABI_MINOR));
        w.end_object();
        w.key("result_schema"); w.value("aprn.result/2.0");
        // The label is shared with the design draft (revision 1); the
        // revision says which schema defines these results (contracts/README.md).
        w.key("result_schema_revision"); w.value(static_cast<uint32_t>(2));
        w.key("dialect"); w.value(static_cast<uint32_t>(cql2::kDialect));
        w.key("flags");
        w.begin_object();
        w.key("transient_experiments"); w.value(experiments);
        w.end_object();
        w.key("callbacks");
        w.begin_object();
        w.key("embed"); w.value(session->embed);
        w.key("save"); w.value(session->save);
        w.end_object();
        w.key("statements");
        w.begin_array();
        for (const auto& s : registry.at("statements")) {
            const auto kw = s.at("keyword").get<std::string>();
            if (!s.value("supported", true)) continue;
            if (!experiments && cql2::needs_experiments(kw)) continue;
            if (!session->save && (kw == "SAVE" || kw == "RESTORE")) continue;
            w.value(kw);
            variants.insert(s.at("result").get<std::string>());
            // A statement whose mode changes the variant: PATHFIND
            // mode=alternatives answers with routes, mode=fragility with
            // fragility.
            if (kw == "PATHFIND") {
                variants.insert("routes");
                variants.insert("fragility");
            }
        }
        w.end_array();
        w.key("variants");
        w.begin_array();
        for (const auto& v : variants) w.value(v);
        w.end_array();
        w.key("session");
        w.raw(session->arena->introspect_json("c-v2"));
        w.end_object();
        return give(out, APRN_V2_OK, w.take());
    } catch (const std::bad_alloc&) {
        *out = nullptr;
        return APRN_V2_E_INTERNAL;
    } catch (const std::exception& e) {
        return fail(out, APRN_V2_E_INTERNAL, "capabilities", e.what());
    }
}

int32_t aprn_v2_result_json(const aprn_v2_result* result, aprn_v2_bytes* out) {
    if (out != nullptr) *out = aprn_v2_bytes{nullptr, 0};
    if (result == nullptr || out == nullptr) return APRN_V2_E_INVALID;
    out->data = reinterpret_cast<const uint8_t*>(result->json.data());
    out->size = result->json.size();
    return APRN_V2_OK;
}

int32_t aprn_v2_result_status(const aprn_v2_result* result) {
    return result == nullptr ? APRN_V2_E_INVALID : result->status;
}

aprn_v2_cancel* aprn_v2_cancel_new(void) { return new (std::nothrow) aprn_v2_cancel; }

void aprn_v2_cancel_request(aprn_v2_cancel* token) {
    if (token != nullptr) token->source.request_stop();
}

void aprn_v2_cancel_release(aprn_v2_cancel* token) { delete token; }

void aprn_v2_result_release(aprn_v2_result* result) { delete result; }

void aprn_v2_close(aprn_v2_session* session) { delete session; }

}  // extern "C"
