// include/apeiron/query/Status.hpp
// ============================================================================
// Apeiron — result status and structured errors (spec v1.1 S1-13, CQL-02,
// API status codes, T17)
// ============================================================================
//
// Every QueryResult carries one Status. Nonnegative values are outcomes
// (OK, DEGRADED, PARTIAL); negative values are errors, with the numbers the
// C ABI section reserves. Clients branch on the code, never on message
// text: messages stay free to improve.
//
// A failed result also carries a QueryError: the stage that refused the
// statement, the byte range [begin, end) of the input it points at, a
// human line and column, what was expected there, a corrective hint and
// the operation number. Byte offsets are authoritative; line and column
// (1-based, column in code points) are for people.
// ============================================================================

#pragma once

#include <cstdint>
#include <string>

namespace apeiron::query {

enum class Status : int8_t {
    Ok = 0,             ///< Complete answer
    Degraded = 1,       ///< Answer with a caveat (reserved: no statement returns it today)
    Partial = 2,        ///< Bounded part of the answer (e.g. HOMOLOGY truncated)
    InvalidInput = -1,  ///< The statement or its arguments are wrong
    Unavailable = -2,   ///< The context lacks a capability or permission
    Io = -3,            ///< Reading or writing a file failed
    Limit = -4,         ///< A deadline or work limit stopped the operation
    Canceled = -5,      ///< The caller stopped the operation
    Stale = -6,         ///< The state changed under the operation
    Numerical = -7,     ///< The numerics failed (NaN, singular system)
    Internal = -8,      ///< A defect: please report it
    UnsupportedVersion = -9,  ///< A format or ABI version this build cannot read
};

/// Stable lowercase name: "ok", "degraded", "partial", "invalid_input",
/// "unavailable", "io", "limit", "canceled", "stale", "numerical",
/// "internal", "unsupported_version".
[[nodiscard]] const char* status_name(Status s) noexcept;

/// True for the outcomes (Ok, Degraded, Partial).
[[nodiscard]] constexpr bool status_ok(Status s) noexcept { return static_cast<int>(s) >= 0; }

/// Where a statement was refused.
struct QueryError {
    std::string stage{};    ///< "parse", "authorize", "limits", "plan" or "execute"
    uint32_t begin = 0;     ///< Byte range [begin, end) in the statement (parse stage)
    uint32_t end = 0;
    uint32_t line = 0;      ///< 1-based; 0 when no position applies
    uint32_t column = 0;    ///< 1-based, in code points; 0 when no position applies
    std::string expected{}; ///< What the grammar or option list accepts there
    std::string hint{};     ///< A corrective suggestion, when one is known
    uint64_t operation = 0; ///< The executor's statement number (1, 2, ...)
};

} // namespace apeiron::query
