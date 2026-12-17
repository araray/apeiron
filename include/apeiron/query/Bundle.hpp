// include/apeiron/query/Bundle.hpp
//
// Review bundles (spec v1.1 EXP-02: "A reviewer can export the smallest
// portable bundle containing required witnesses, a replay recipe and
// content they are permitted to share").
//
// A bundle is a new directory made from a saved experiment record (SAVE
// branch AS "file") replayed on its own baseline:
//
//   experiment.json   the record, byte for byte: the replay recipe
//   witnesses.jsonl   one line per source witness of the replay (every row
//                     an operation touched), ascending: its passage key and
//                     roles, its citation (source, format, revision, byte
//                     interval), its family, the SHA-256 and length of its
//                     text, and the text itself only when shared
//   bundle.json       the manifest (aprn.bundle/1): the record's digest,
//                     head and operation count, the arena context, the
//                     share policy and withheld terms, the counts, and the
//                     SHA-256 of the other two files
//
// Nothing else goes in: no other passage, no vector, no arena file. With
// share "keys" no text is included; with "text" the text of each witness
// that the withhold terms (filter terms, see cql2::parse_filter) do not
// match. A withheld witness keeps its key, citation and text digest, so a
// reviewer holding the source can still check it.
//
// verify() checks a bundle on its own (file digests, counts, text digests,
// withheld rows without text) and, given the arena, replays the record and
// compares the head, the witnesses and their current text.
#pragma once

#include "apeiron/ArenaSession.hpp"
#include "apeiron/query/Cql2Session.hpp"

#include <cstddef>
#include <expected>
#include <filesystem>
#include <optional>
#include <string>
#include <vector>

namespace apeiron::query::bundle {

struct Options {
    bool share_text = false;
    std::optional<cql2::HostFilter> withhold;  ///< Witnesses it matches carry no text
    bool check_source = false;                 ///< Read plain-text sources back for each citation
};

struct Error {
    int exit_code = 3;  ///< 1 the record does not replay here, 2 usage or input, 3 arena or file
    std::string message;
};

struct Written {
    std::string digest;  ///< sha256: of bundle.json
    std::size_t witnesses = 0;
    std::size_t with_text = 0;
    std::size_t withheld = 0;
    std::size_t unverified = 0;  ///< Citations not Verified (stale or unknown)
};

/// Replay `experiment` on `session` and write the bundle to `out_dir`,
/// which must not exist.
[[nodiscard]] std::expected<Written, Error> write(ArenaSession& session, const std::filesystem::path& experiment,
                                                  const std::filesystem::path& out_dir, const Options& options);

struct Verified {
    std::vector<std::string> problems;  ///< Empty: the bundle holds
    std::size_t witnesses = 0;
    bool replayed = false;  ///< The record was replayed on an arena
};

/// Check a bundle; with a session, also replay it there.
[[nodiscard]] std::expected<Verified, Error> verify(const std::filesystem::path& dir, ArenaSession* session);

}  // namespace apeiron::query::bundle
