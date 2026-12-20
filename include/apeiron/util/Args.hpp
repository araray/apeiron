// include/apeiron/util/Args.hpp
// ============================================================================
// Apeiron — strict numeric command-line arguments (spec T17)
// ============================================================================
//
// The CLI read most numeric options with atoi, stoul or strtol, which take
// a leading prefix and ignore the rest: `--dim abc` became 0, `-k 5x` became
// 5, and `-w -1` wrapped through an unsigned cast to 4294967295, which
// crashed `render`. Every numeric option now reads its whole argument here:
//
// - whole_arg: decimal digits only (no sign, space, fraction or suffix), the
//   value in [lo, hi];
// - real_arg: a decimal number as strtod reads it, the whole text consumed,
//   finite, in [lo, hi] (lo excluded when lo_open).
//
// Both throw std::invalid_argument with a message that names the option,
// what it takes and what it was given, so each command keeps its own exit
// status for a bad argument.
//
// Header-only; standard library only.
// ============================================================================

#pragma once

#include <charconv>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <string_view>

namespace apeiron::util {

/// The given text, shortened for an error message.
inline std::string arg_shown(std::string_view text) {
    std::string out(text.substr(0, 40));
    if (text.size() > 40) out += "...";
    return "'" + out + "'";
}

/// A whole number in [lo, hi], the whole of `text`; throws otherwise.
inline uint64_t whole_arg(std::string_view option, std::string_view text, uint64_t lo, uint64_t hi) {
    uint64_t value = 0;
    const char* const end = text.data() + text.size();
    // from_chars into an unsigned type takes digits only: no sign, space or
    // base prefix, and an empty text is an error.
    const auto [ptr, ec] = std::from_chars(text.data(), end, value);
    if (ec != std::errc{} || ptr != end || value < lo || value > hi) {
        throw std::invalid_argument(std::string(option) + " takes a whole number from " + std::to_string(lo) +
                                    " to " + std::to_string(hi) + " (got " + arg_shown(text) + ")");
    }
    return value;
}

/// A finite number in [lo, hi] (above lo when lo_open), the whole of `text`;
/// throws otherwise.
inline double real_arg(std::string_view option, std::string_view text, double lo, double hi,
                       bool lo_open = false) {
    const std::string copy(text);
    char* end = nullptr;
    // strtod skips leading white space; an argument that starts with it is refused.
    const bool starts_ok = !copy.empty() && !(copy.front() == ' ' || (copy.front() >= '\t' && copy.front() <= '\r'));
    const double value = starts_ok ? std::strtod(copy.c_str(), &end) : std::nan("");
    const bool whole = end != nullptr && *end == '\0';
    if (!whole || !std::isfinite(value) || value > hi || (lo_open ? !(value > lo) : !(value >= lo))) {
        auto bound = [](double v) {
            char buf[32];
            std::snprintf(buf, sizeof buf, "%.9g", v);
            return std::string(buf);
        };
        throw std::invalid_argument(std::string(option) + " takes a number " + (lo_open ? "above " : "from ") +
                                    bound(lo) + (lo_open ? " up to " : " to ") + bound(hi) + " (got " +
                                    arg_shown(text) + ")");
    }
    return value;
}

}  // namespace apeiron::util
