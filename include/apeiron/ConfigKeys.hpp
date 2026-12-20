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
// Only the file's key names are checked. APRN_* environment variables are
// not keys of this registry (APRN_LIB, for one, configures the bindings).
//
// Each key also has a type and a range (an integer, a number, a boolean,
// a string, possibly one of a few, or a list of strings). A value of another
// type, outside the range, or not finite used to abort the command, wrap
// silently through a narrowing cast, or (in the viewer and the IPC section)
// fall back to the default without a word. The file's values are checked
// with its keys, and the merged configuration once more, so a value from an
// APRN_ environment override is refused the same way.
// ============================================================================

#pragma once

#include <confy/Config.hpp>
#include <confy/Value.hpp>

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

/// One known key whose value no reader can use.
struct ConfigValueProblem {
    std::string key;       ///< Dotted path ("arena.size_mb")
    std::string value;     ///< The value as JSON, shortened
    std::string expected;  ///< What the key takes ("an integer from 1 to 67108864")
};

/// The known keys of `tree` (a parsed or merged configuration) whose values
/// have the wrong type, lie outside their range or are not finite.
/// Unknown keys are not reported here (see unknown_config_keys).
[[nodiscard]] std::vector<ConfigValueProblem> config_value_problems(const confy::Value& tree);

/// One error message for the value problems of `source` (a file name, or
/// "the APRN_ environment").
[[nodiscard]] std::string config_value_problems_message(const std::string& source,
                                                        const std::vector<ConfigValueProblem>& problems);

/// The environment variable that overrides a registry key: APRN_, then the
/// key in upper case with its dot as an underscore ("arena.size_mb" ->
/// APRN_ARENA_SIZE_MB, "hnsw.M" -> APRN_HNSW_M).
[[nodiscard]] std::string config_environment_name(std::string_view key);

/// Apply every set APRN_ override of a registry key to `cfg`, by that exact
/// name, parsed by confy's environment rules (true/false, integers, floats,
/// JSON lists, else a string; an integer too large to read stays a string,
/// which the value check then refuses). confy maps APRN_ names onto dotted
/// paths by matching the keys it already holds, and with a config file
/// present it matched only the file's own keys: APRN_ARENA_SIZE_MB=8 was
/// ignored, without a word, by a file whose [arena] set only
/// entity_capacity. Applying the registry's names afterwards makes every
/// override take effect whatever the file holds. Returns how many applied.
std::size_t apply_registry_environment(confy::Config& cfg);

/// The merged configuration's value problems, as one message naming the
/// environment as the source; empty when every value can be used. Run it
/// after check_config_file has passed, so what remains came from APRN_.
[[nodiscard]] std::string check_config_environment(const confy::Value& merged);

/// Check a config file (TOML or JSON, by extension) against the registry:
/// its key names, then its values.
/// Returns an empty string when every key is known, else the message to
/// print. A file that does not parse is reported the same way: a broken
/// file must not fall back to defaults in silence either.
[[nodiscard]] std::string check_config_file(const std::string& path);

} // namespace apeiron
