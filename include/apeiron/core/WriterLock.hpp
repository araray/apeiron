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
#pragma once

#include <expected>
#include <string>

namespace apeiron::core {

class WriterLock {
public:
    /// The sidecar path for `arena_path`.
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
    explicit WriterLock(int fd) noexcept : fd_(fd) {}
    int fd_ = -1;
};

}  // namespace apeiron::core
