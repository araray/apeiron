// include/apeiron/core/WriterLock.hpp
//
// One writer per arena (spec PRD-04, EVO-03, ARC-04; conformance review
// 7fea3c6, finding 03). Two writable sessions on one arena each hold a
// private committed graph; the second save rewrote the file and erased the
// first session's acknowledged change. A writer therefore takes an
// exclusive advisory lock on the sidecar `<arena>.lock` for its lifetime,
// and a second writer, in this process or another, is refused at open.
//
// The lock lives on a sidecar rather than the arena so that it survives
// the arena being replaced by rename (a staged ingest). Readers take no
// lock: they read published state through the copy-on-write superblock.
// The lock is advisory (flock): tools that ignore it are not stopped.
//
// One identity per arena (review 6ae6cee, finding 2.3): the lock and the
// companions follow the arena's canonical path, so a symlink, a relative
// spelling or a symlinked directory reaches the same sidecar. Two hard
// links share no canonical path, so a writer refuses a file with more than
// one name; it also locks the file itself, which hard links and bind
// mounts share. Platforms without flock refuse writable opens.
#pragma once

#include <expected>
#include <string>

namespace apeiron::core {

class WriterLock {
public:
    /// The arena's identity: `arena_path` with symlinks and relative parts
    /// resolved (weakly canonical, so a file not yet created resolves
    /// through its directory). Companions and the lock derive from it.
    [[nodiscard]] static std::string canonical_path(const std::string& arena_path);

    /// The sidecar path for `arena_path` (from its canonical path).
    [[nodiscard]] static std::string lock_path(const std::string& arena_path);

    /// Take the writer lock for `arena_path` without waiting; the error
    /// names the arena when another writer holds it.
    [[nodiscard]] static std::expected<WriterLock, std::string> acquire(
        const std::string& arena_path);

    WriterLock(WriterLock&& other) noexcept;
    WriterLock& operator=(WriterLock&& other) noexcept;
    WriterLock(const WriterLock&) = delete;
    WriterLock& operator=(const WriterLock&) = delete;
    ~WriterLock();

private:
    WriterLock(int fd, int file_fd) noexcept : fd_(fd), file_fd_(file_fd) {}
    int fd_ = -1;       ///< The sidecar
    int file_fd_ = -1;  ///< The arena file itself, when it existed
};

}  // namespace apeiron::core
