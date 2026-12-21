// src/core/WriterLock.cpp — see include/apeiron/core/WriterLock.hpp.
#include "apeiron/core/WriterLock.hpp"

#include <cerrno>
#include <cstring>
#include <filesystem>
#include <utility>

#ifndef _WIN32
#include <fcntl.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace apeiron::core {

std::string WriterLock::canonical_path(const std::string& arena_path) {
    std::error_code ec;
    const auto resolved = std::filesystem::weakly_canonical(arena_path, ec);
    return ec || resolved.empty() ? arena_path : resolved.string();
}

std::string WriterLock::lock_path(const std::string& arena_path) {
    return canonical_path(arena_path) + ".lock";
}

std::expected<WriterLock, std::string> WriterLock::acquire(const std::string& arena_path) {
#ifdef _WIN32
    return std::unexpected("arena " + arena_path +
                           ": writable opens need an exclusive writer lock, which this "
                           "platform does not provide yet; open it read-only");
#else
    const std::string path = lock_path(arena_path);
    const std::string file = canonical_path(arena_path);
    // Two names for one file would take two sidecars and keep two sets of
    // companions: refuse before locking anything.
    struct stat st{};
    const bool exists = ::stat(file.c_str(), &st) == 0;
    if (exists && S_ISREG(st.st_mode) && st.st_nlink > 1) {
        return std::unexpected("arena " + arena_path + " has " + std::to_string(st.st_nlink) +
                               " names (hard links); a writable arena needs exactly one, "
                               "because its writer lock and companion files follow its name. "
                               "Copy it instead of linking it, or open it read-only");
    }
    const int fd = ::open(path.c_str(), O_RDWR | O_CREAT | O_CLOEXEC, 0644);
    if (fd < 0) {
        return std::unexpected("cannot open the writer lock " + path + ": " +
                               std::strerror(errno));
    }
    const auto busy = [&](const std::string& held) {
        return "arena " + arena_path + " is open for writing by another session (" + held +
               " is held); close it, or open this one read-only";
    };
    if (::flock(fd, LOCK_EX | LOCK_NB) != 0) {
        const int err = errno;
        ::close(fd);
        if (err == EWOULDBLOCK) return std::unexpected(busy(path));
        return std::unexpected("cannot lock " + path + ": " + std::strerror(err));
    }
    // The file itself: a name the canonical path cannot see (a hard link
    // made after this open, a bind mount) still reaches this inode.
    int file_fd = -1;
    if (exists && S_ISREG(st.st_mode)) {
        file_fd = ::open(file.c_str(), O_RDONLY | O_CLOEXEC);
        if (file_fd >= 0 && ::flock(file_fd, LOCK_EX | LOCK_NB) != 0) {
            const int err = errno;
            ::close(file_fd);
            ::close(fd);
            if (err == EWOULDBLOCK) return std::unexpected(busy(file));
            return std::unexpected("cannot lock " + file + ": " + std::strerror(err));
        }
    }
    return WriterLock(fd, file_fd);
#endif
}

WriterLock::WriterLock(WriterLock&& other) noexcept
    : fd_(std::exchange(other.fd_, -1)), file_fd_(std::exchange(other.file_fd_, -1)) {}

WriterLock& WriterLock::operator=(WriterLock&& other) noexcept {
    if (this != &other) {
        this->~WriterLock();
        fd_ = std::exchange(other.fd_, -1);
        file_fd_ = std::exchange(other.file_fd_, -1);
    }
    return *this;
}

WriterLock::~WriterLock() {
#ifndef _WIN32
    // Closing a descriptor releases its flock.
    if (file_fd_ >= 0) ::close(file_fd_);
    if (fd_ >= 0) ::close(fd_);
#endif
    fd_ = -1;
    file_fd_ = -1;
}

std::string ReaderLock::path_for(const std::string& arena_path) {
    return WriterLock::canonical_path(arena_path) + ".readers";
}

namespace {
#ifndef _WIN32
/// The admission sidecar, created when the directory allows it. -1 with
/// errno ENOENT when it neither exists nor can be created (a read-only
/// directory: no writer can work there either).
int open_admission(const std::string& path) {
    int fd = ::open(path.c_str(), O_RDWR | O_CREAT | O_CLOEXEC, 0644);
    if (fd < 0 && (errno == EACCES || errno == EROFS || errno == EPERM)) {
        fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    }
    return fd;
}
#endif
}  // namespace

std::expected<ReaderLock, std::string> ReaderLock::admit_reader(const std::string& arena_path) {
#ifdef _WIN32
    (void)arena_path;
    return ReaderLock(-1);
#else
    const std::string path = path_for(arena_path);
    const int fd = open_admission(path);
    if (fd < 0) {
        if (errno == ENOENT) return ReaderLock(-1);
        return std::unexpected("cannot open " + path + ": " + std::strerror(errno));
    }
    if (::flock(fd, LOCK_SH | LOCK_NB) != 0) {
        const int err = errno;
        ::close(fd);
        if (err == EWOULDBLOCK) {
            return std::unexpected("arena " + arena_path +
                                   " is being written in place (a LOAD, INSERT or checkpoint holds " +
                                   path + " until its commit); open it again when the write ends");
        }
        return std::unexpected("cannot lock " + path + ": " + std::strerror(err));
    }
    return ReaderLock(fd);
#endif
}

std::expected<ReaderLock, std::string> ReaderLock::exclude_readers(const std::string& arena_path) {
#ifdef _WIN32
    (void)arena_path;
    return ReaderLock(-1);
#else
    const std::string path = path_for(arena_path);
    const int fd = open_admission(path);
    if (fd < 0) return std::unexpected("cannot open " + path + ": " + std::strerror(errno));
    if (::flock(fd, LOCK_EX | LOCK_NB) != 0) {
        const int err = errno;
        ::close(fd);
        if (err == EWOULDBLOCK) {
            return std::unexpected("arena " + arena_path + " is open read-only elsewhere (" + path +
                                   " is held by a reader), and an in-place write would be visible "
                                   "to it before its commit; close the readers and try again");
        }
        return std::unexpected("cannot lock " + path + ": " + std::strerror(err));
    }
    return ReaderLock(fd);
#endif
}

ReaderLock::ReaderLock(ReaderLock&& other) noexcept : fd_(std::exchange(other.fd_, -1)) {}

ReaderLock& ReaderLock::operator=(ReaderLock&& other) noexcept {
    if (this != &other) {
        this->~ReaderLock();
        fd_ = std::exchange(other.fd_, -1);
    }
    return *this;
}

ReaderLock::~ReaderLock() {
#ifndef _WIN32
    if (fd_ >= 0) ::close(fd_);
#endif
    fd_ = -1;
}

}  // namespace apeiron::core
