// src/core/AtomicFile.cpp
// ============================================================================
// Apeiron — publish a whole file at once (see AtomicFile.hpp)
// ============================================================================

#include "apeiron/core/AtomicFile.hpp"

#include <cerrno>
#include <cstring>
#include <fstream>
#include <system_error>

#ifndef _WIN32
#include <fcntl.h>
#include <unistd.h>
#endif

namespace apeiron::core {

namespace {

#ifndef _WIN32
bool write_all(int fd, const std::byte* p, std::size_t n) {
    while (n > 0) {
        const ssize_t w = ::write(fd, p, n);
        if (w < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        p += w;
        n -= static_cast<std::size_t>(w);
    }
    return true;
}

void fsync_parent(const std::filesystem::path& path) {
    const auto dir = path.has_parent_path() ? path.parent_path() : std::filesystem::path(".");
    const int dfd = ::open(dir.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC);
    if (dfd >= 0) {
        (void)::fsync(dfd);
        ::close(dfd);
    }
}
#endif

} // namespace

std::optional<std::string> publish_atomically(const std::filesystem::path& path,
                                              std::span<const std::byte> bytes, PublishMode mode) {
    std::error_code ec;
    std::filesystem::path tmp = path;
#ifndef _WIN32
    tmp += ".tmp." + std::to_string(::getpid());
    const int fd = ::open(tmp.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0644);
    if (fd < 0) return std::string("cannot create ") + tmp.string() + ": " + std::strerror(errno);
    const bool ok = write_all(fd, bytes.data(), bytes.size()) && ::fsync(fd) == 0;
    const int saved = errno;
    ::close(fd);
    if (!ok) {
        std::filesystem::remove(tmp, ec);
        return std::string("cannot write ") + tmp.string() + ": " + std::strerror(saved);
    }
    if (mode == PublishMode::NoReplace) {
        // link(2) refuses an existing name atomically; the temporary name goes after.
        const int rc = ::link(tmp.c_str(), path.c_str());
        const int err = errno;
        std::filesystem::remove(tmp, ec);
        if (rc != 0) {
            return err == EEXIST ? path.string() + " already exists"
                                 : "cannot publish " + path.string() + ": " + std::strerror(err);
        }
        fsync_parent(path);
        return std::nullopt;
    }
#else
    tmp += ".tmp";
    {
        std::ofstream out(tmp, std::ios::binary | std::ios::trunc);
        out.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
        if (!out) return "cannot write " + tmp.string();
    }
    if (mode == PublishMode::NoReplace && std::filesystem::exists(path, ec)) {
        std::filesystem::remove(tmp, ec);
        return path.string() + " already exists";
    }
#endif
    std::filesystem::rename(tmp, path, ec);
    if (ec) {
        std::error_code ignored;
        std::filesystem::remove(tmp, ignored);
        return "cannot publish " + path.string() + ": " + ec.message();
    }
#ifndef _WIN32
    fsync_parent(path);
#endif
    return std::nullopt;
}

std::optional<std::string> adopt_no_replace(const std::filesystem::path& staged, const std::filesystem::path& path) {
    std::error_code ec;
#ifndef _WIN32
    const int rc = ::link(staged.c_str(), path.c_str());
    const int err = errno;
    std::filesystem::remove(staged, ec);
    if (rc != 0)
        return err == EEXIST ? path.string() + " already exists" : "cannot publish " + path.string() + ": " + std::strerror(err);
    fsync_parent(path);
    return std::nullopt;
#else
    if (std::filesystem::exists(path, ec)) {
        std::filesystem::remove(staged, ec);
        return path.string() + " already exists";
    }
    std::filesystem::rename(staged, path, ec);
    if (ec) {
        std::error_code ignored;
        std::filesystem::remove(staged, ignored);
        return "cannot publish " + path.string() + ": " + ec.message();
    }
    return std::nullopt;
#endif
}

} // namespace apeiron::core
