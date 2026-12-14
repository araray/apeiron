// include/apeiron/ConfigKeys.hpp
// ============================================================================
// Apeiron — the configuration key registry (spec v1.1 T17, OPS-02)
// ============================================================================
//
// T17: "Reject unknown options and unused keys." Every key a config file
// may set is listed once, here: the keys the CLI, TUI, IPC listener and
// viewer read, plus the few documented as reserved. A file key outside
// the list — a typo such as `query.snipet_max_len`, or a section nobody
// reads — is reported with the closest known key, before any command
// runs, instead of being silently ignored while its default applies.
//
// Only the file is checked. APRN_* environment variables are not keys of
// this registry (APRN_LIB, for one, configures the bindings).
// ============================================================================

#pragma once

#include <string>
#include <string_view>
#include <vector>

namespace apeiron {

/// Every dotted key a config file may set, sorted.
[[nodiscard]] const std::vector<std::string_view>& known_config_keys();

/// One key the registry does not know.
struct UnknownConfigKey {
    std::string key;         ///< Dotted path as written ("query.snipet_max_len")
    std::string suggestion;  ///< Closest known key, or empty when none is close
    std::string retired;     ///< For a key that was retired: what replaced it
};

/// The keys of `file_keys` (dotted paths) the registry does not know.
[[nodiscard]] std::vector<UnknownConfigKey> unknown_config_keys(
    const std::vector<std::string>& file_keys);

/// One error message for a list of unknown keys in `file`.
[[nodiscard]] std::string unknown_config_keys_message(const std::string& file,
                                                      const std::vector<UnknownConfigKey>& keys);

/// Check a config file (TOML or JSON, by extension) against the registry.
/// Returns an empty string when every key is known, else the message to
/// print. A file that does not parse is reported the same way: a broken
/// file must not fall back to defaults in silence either.
[[nodiscard]] std::string check_config_file(const std::string& path);

} // namespace apeiron
