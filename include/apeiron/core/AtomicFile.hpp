// include/apeiron/core/AtomicFile.hpp
// ============================================================================
// Apeiron — publish a whole file at once (spec Part 05: "publish complete
// generations")
// ============================================================================
//
// The bytes go to a temporary file beside the target, are flushed to disk,
// and only then take the target's name; the directory is flushed after.
// A reader therefore sees either no file (or the previous one) or the
// complete new one, never a prefix. With Mode::NoReplace an existing
// target is never touched: the publish fails instead (POSIX link(2), which
// is atomic and refuses an existing name).
// ============================================================================

#pragma once

#include <cstddef>
#include <filesystem>
#include <optional>
#include <span>
#include <string>

namespace apeiron::core {

enum class PublishMode : unsigned char { Replace, NoReplace };

/// Publish `bytes` at `path`; nullopt on success, else why it failed (the
/// temporary file is removed and the target is unchanged).
[[nodiscard]] std::optional<std::string> publish_atomically(const std::filesystem::path& path,
                                                            std::span<const std::byte> bytes,
                                                            PublishMode mode = PublishMode::Replace);

} // namespace apeiron::core
