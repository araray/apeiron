// src/core/WriterLock.cpp — see include/apeiron/core/WriterLock.hpp.
#include "apeiron/core/WriterLock.hpp"

#include <cerrno>
#include <cstring>
#include <utility>

#ifndef _WIN32
#include <fcntl.h>
#include <sys/file.h>
#include <unistd.h>
#endif

namespace apeiron::core {

std::string WriterLock::lock_path(const std::string& arena_path) {
    return arena_path + ".lock";
}

std::expected<WriterLock, std::string> WriterLock::acquire(const std::string& arena_path) {
#ifdef _WIN32
    (void)arena_path;
    return WriterLock(-1);  // No advisory lock on this platform yet.
#else
    const std::string path = lock_path(arena_path);
    const int fd = ::open(path.c_str(), O_RDWR | O_CREAT | O_CLOEXEC, 0644);
    if (fd < 0) {
        return std::unexpected("cannot open the writer lock " + path + ": " +
                               std::strerror(errno));
    }
    if (::flock(fd, LOCK_EX | LOCK_NB) != 0) {
        const int err = errno;
        ::close(fd);
        if (err == EWOULDBLOCK) {
            return std::unexpected("arena " + arena_path +
                                   " is open for writing by another session (" + path +
                                   " is held); close it, or open this one read-only");
        }
        return std::unexpected("cannot lock " + path + ": " + std::strerror(err));
    }
    return WriterLock(fd);
#endif
}

WriterLock::WriterLock(WriterLock&& other) noexcept : fd_(std::exchange(other.fd_, -1)) {}

WriterLock& WriterLock::operator=(WriterLock&& other) noexcept {
    if (this != &other) {
        this->~WriterLock();
        fd_ = std::exchange(other.fd_, -1);
    }
    return *this;
}

WriterLock::~WriterLock() {
#ifndef _WIN32
    if (fd_ >= 0) ::close(fd_);  // Closing the descriptor releases the flock.
#endif
    fd_ = -1;
}

}  // namespace apeiron::core
