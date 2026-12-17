/*
 * apeiron_v2.h — the typed-result C ABI (design edition 1.1, API-01/API-02).
 *
 * Additive: the aprn_* symbols of apeiron_c.h keep their behaviour; these
 * aprn_v2_* symbols sit beside them in the same library.
 *
 * A session runs CQL dialect 2 over one arena, opened read-only. Every
 * call that produces an answer returns an owned aprn_v2_result whose JSON
 * is one aprn.result/2.0 envelope (contracts/result.schema.json): schema,
 * operation id, status, context, warnings and the discriminated result.
 *
 * Conventions (API-02):
 *  - Text is UTF-8 passed as aprn_v2_bytes with an explicit size. A null
 *    data pointer is allowed only with size 0. A path or a statement with an
 *    embedded NUL is refused.
 *  - Out parameters are initialized before any work.
 *  - A result span returned by aprn_v2_result_json stays valid, read-only,
 *    until that result is released. The library allocates and releases all
 *    of its own memory; nothing is freed with a caller's allocator.
 *  - Close and release functions accept NULL. Release an owning handle once.
 *  - Results do not depend on their session: one may outlive it.
 *  - A session runs one command at a time. A second aprn_v2_execute on the
 *    same session waits for the first. A cancel token may be requested from
 *    any thread and must stay alive until the execute call using it returns.
 *    The host waits for active calls before aprn_v2_close.
 *
 * Status (the return value of open, execute and capabilities):
 *    0 OK, 1 DEGRADED, 2 PARTIAL, or a negative error:
 *   -1 invalid input, -2 unavailable capability, -3 I/O, -4 limit,
 *   -5 canceled, -6 stale or conflicted, -7 numerical, -8 internal,
 *   -9 unsupported version.
 * Test the status before inspecting a handle. On an error the result (or
 * the `error` handle of aprn_v2_open) holds an ERROR envelope when it could
 * be allocated; it may be NULL after an allocation failure.
 */
#ifndef APEIRON_SESSION_V2_H
#define APEIRON_SESSION_V2_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define APRN_V2_ABI_MAJOR 2
#define APRN_V2_ABI_MINOR 0

#define APRN_V2_OK            0
#define APRN_V2_DEGRADED      1
#define APRN_V2_PARTIAL       2
#define APRN_V2_E_INVALID     (-1)
#define APRN_V2_E_UNAVAILABLE (-2)
#define APRN_V2_E_IO          (-3)
#define APRN_V2_E_LIMIT       (-4)
#define APRN_V2_E_CANCELED    (-5)
#define APRN_V2_E_STALE       (-6)
#define APRN_V2_E_NUMERICAL   (-7)
#define APRN_V2_E_INTERNAL    (-8)
#define APRN_V2_E_VERSION     (-9)

/* aprn_v2_options.flags. 0 opens inspect mode: reads only; statements that
 * create or edit a branch (FORK, APPLY, EXCLUDE, UNDO, REDO, RESTORE) are
 * refused as an unavailable capability before any work. */
#define APRN_V2_FLAG_EXPERIMENTS 0x1u /* transient experiments (branches) */

typedef struct aprn_v2_session aprn_v2_session;
typedef struct aprn_v2_result aprn_v2_result;
typedef struct aprn_v2_cancel aprn_v2_cancel;

typedef struct {
    const uint8_t* data;
    size_t size;
} aprn_v2_bytes;

/* Set struct_size to sizeof(aprn_v2_options) as compiled by the caller and
 * abi_major to APRN_V2_ABI_MAJOR. Fields through `flags` are required; a
 * struct that ends before `options_json` means an empty options object. A
 * larger struct from a newer header is read up to the known size.
 *
 * max_scratch_bytes and max_workers: 0 asks for the engine defaults; this
 * engine does not take other values (unavailable capability).
 *
 * options_json, a JSON object; every member optional, unknown or repeated
 * members refused:
 *   "output_dir"        string  directory SAVE may create files in and
 *                               RESTORE may read from (none: both refused)
 *   "operation_prefix"  string  operation ids "<prefix>.<n>"
 *   "embed_cmd"         string  encoder command for SEARCH
 *   "embed_model"       string  encoder model name
 *   "graph_k"           integer k-NN width of the session's graph
 *   "deadline_ms"       integer per-statement deadline (0: none)
 *   "apply_budget"      integer the EVO-02 overlay budget for APPLY
 *   "limits"            object  limit name -> integer (as aprn_cql2_set_limit)
 * The struct fields are not repeated there ("max_workers" and
 * "max_scratch_bytes" in options_json are refused as duplicates). */
typedef struct {
    uint32_t struct_size;
    uint32_t abi_major;
    uint64_t max_scratch_bytes;
    uint32_t max_workers;
    uint32_t flags;
    aprn_v2_bytes options_json;
} aprn_v2_options;

/* The ABI major of this library (APRN_V2_ABI_MAJOR). */
uint32_t aprn_v2_abi_major(void);

/* Open a session on the arena at `path`. *out and *error are set to NULL
 * first; on success *out is the session; on failure *error (if `error` is
 * not NULL) is an ERROR envelope (stage "open", context null). */
int32_t aprn_v2_open(aprn_v2_bytes path, const aprn_v2_options* options,
                     aprn_v2_session** out, aprn_v2_result** error);

/* Run one CQL 2 statement. Branches and named results persist across
 * calls. `token` may be NULL. *out is the statement's envelope (on success
 * and on a domain error). */
int32_t aprn_v2_execute(aprn_v2_session* session, aprn_v2_bytes cql,
                        const aprn_v2_cancel* token, aprn_v2_result** out);

/* Capability discovery: an aprn.capabilities/1 object (not an envelope)
 * naming the ABI, the dialect, the backend, the graph source and
 * generation, the available callbacks, the flags this session was opened
 * with, the statements it accepts and the result variants they produce. */
int32_t aprn_v2_capabilities(aprn_v2_session* session, aprn_v2_result** out);

/* The result's JSON, a read-only span valid until the result is released.
 * Returns 0, also for an ERROR envelope; -1 for a NULL result or out. */
int32_t aprn_v2_result_json(const aprn_v2_result* result, aprn_v2_bytes* out);

/* The status the call that produced this result returned (-1 for NULL). */
int32_t aprn_v2_result_status(const aprn_v2_result* result);

aprn_v2_cancel* aprn_v2_cancel_new(void);
void aprn_v2_cancel_request(aprn_v2_cancel* token);
void aprn_v2_cancel_release(aprn_v2_cancel* token);
void aprn_v2_result_release(aprn_v2_result* result);
void aprn_v2_close(aprn_v2_session* session);

#ifdef __cplusplus
}
#endif

#endif /* APEIRON_SESSION_V2_H */
