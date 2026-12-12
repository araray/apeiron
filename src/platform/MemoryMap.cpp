// src/platform/MemoryMap.cpp
// ============================================================================
// Apeiron — Platform Memory Map Implementation
// ============================================================================

#include "apeiron/platform/MemoryMap.hpp"

#include <stdexcept>
#include <utility>

#ifdef _WIN32
// ---- Windows implementation ------------------------------------------------
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <io.h>
#include <windows.h>

namespace apeiron::platform {

namespace {

/// Convert std::filesystem::path to a form suitable for CreateFileW.
std::wstring to_win_path(const std::filesystem::path &p) { return p.wstring(); }

/// Throw a system_error from GetLastError().
[[noreturn]] void throw_win_error(const std::string &context) {
  throw std::system_error(static_cast<int>(::GetLastError()),
                          std::system_category(), context);
}

} // anonymous namespace

void MemoryMap::open_and_map(const MapOptions &opts) {
  path_ = opts.path;
  access_ = opts.access;

  // --- Open or create the file ---
  DWORD desired_access = GENERIC_READ;
  DWORD share_mode = FILE_SHARE_READ;
  DWORD creation_disp = OPEN_EXISTING;

  if (opts.access == MapAccess::ReadWrite) {
    desired_access |= GENERIC_WRITE;
    share_mode |= FILE_SHARE_WRITE;
  }
  if (opts.create_if_missing) {
    creation_disp = OPEN_ALWAYS;
  }

  auto wpath = to_win_path(opts.path);
  file_handle_ =
      ::CreateFileW(wpath.c_str(), desired_access, share_mode, nullptr,
                    creation_disp, FILE_ATTRIBUTE_NORMAL, nullptr);

  if (file_handle_ == INVALID_HANDLE_VALUE) {
    throw_win_error("CreateFileW(\"" + opts.path.string() + "\")");
  }

  // --- Determine and/or set file size ---
  LARGE_INTEGER file_size{};
  if (!::GetFileSizeEx(file_handle_, &file_size)) {
    ::CloseHandle(file_handle_);
    file_handle_ = INVALID_HANDLE_VALUE;
    throw_win_error("GetFileSizeEx");
  }

  auto existing_size = static_cast<std::size_t>(file_size.QuadPart);

  if (opts.access != MapAccess::ReadWrite) {
    // Read-only opens never mutate the file: a requested size larger than
    // the file cannot be honored (extending needs write access), so map
    // exactly what exists.
    if (existing_size == 0) {
      ::CloseHandle(file_handle_);
      file_handle_ = INVALID_HANDLE_VALUE;
      throw std::invalid_argument("MemoryMap: file is empty: " +
                                 opts.path.string());
    }
    size_ = existing_size;
  } else if (opts.size > 0 && existing_size < opts.size) {
    // Extend the file
    LARGE_INTEGER new_size{};
    new_size.QuadPart = static_cast<LONGLONG>(opts.size);
    if (!::SetFilePointerEx(file_handle_, new_size, nullptr, FILE_BEGIN) ||
        !::SetEndOfFile(file_handle_)) {
      ::CloseHandle(file_handle_);
      file_handle_ = INVALID_HANDLE_VALUE;
      throw_win_error("SetEndOfFile");
    }
    size_ = opts.size;
  } else if (opts.size > 0) {
    size_ = opts.size;
  } else {
    if (existing_size == 0) {
      ::CloseHandle(file_handle_);
      file_handle_ = INVALID_HANDLE_VALUE;
      throw std::invalid_argument(
          "MemoryMap: file is empty and no size specified: " +
          opts.path.string());
    }
    size_ = existing_size;
  }

  // --- Create file mapping ---
  DWORD protect =
      (opts.access == MapAccess::ReadWrite) ? PAGE_READWRITE : PAGE_READONLY;
  DWORD size_hi = static_cast<DWORD>(size_ >> 32);
  DWORD size_lo = static_cast<DWORD>(size_ & 0xFFFFFFFF);

  mapping_handle_ = ::CreateFileMappingW(file_handle_, nullptr, protect,
                                         size_hi, size_lo, nullptr);

  if (mapping_handle_ == nullptr) {
    ::CloseHandle(file_handle_);
    file_handle_ = INVALID_HANDLE_VALUE;
    throw_win_error("CreateFileMappingW");
  }

  // --- Map view ---
  DWORD map_access = (opts.access == MapAccess::ReadWrite) ? FILE_MAP_ALL_ACCESS
                                                           : FILE_MAP_READ;
  data_ = ::MapViewOfFile(mapping_handle_, map_access, 0, 0, size_);

  if (data_ == nullptr) {
    ::CloseHandle(mapping_handle_);
    ::CloseHandle(file_handle_);
    mapping_handle_ = nullptr;
    file_handle_ = INVALID_HANDLE_VALUE;
    throw_win_error("MapViewOfFile");
  }
}

void MemoryMap::flush(bool async) {
  if (data_ != nullptr) {
    ::FlushViewOfFile(data_, size_);
    if (!async) {
      ::FlushFileBuffers(file_handle_);
    }
  }
}

void MemoryMap::flush(std::size_t byte_offset, std::size_t length,
                     bool async) {
  if (data_ == nullptr || length == 0 || byte_offset >= size_) {
    return;
  }
  if (length > size_ - byte_offset) {
    length = size_ - byte_offset;
  }
  auto *view = static_cast<BYTE *>(data_) + byte_offset;
  ::FlushViewOfFile(view, length);
  if (!async) {
    ::FlushFileBuffers(file_handle_);
  }
}

void MemoryMap::resize(std::size_t new_size) {
  if (data_ == nullptr) {
    throw std::invalid_argument("MemoryMap::resize: not mapped");
  }
  if (new_size == 0) {
    throw std::invalid_argument("MemoryMap::resize: size must be > 0");
  }
  if (access_ != MapAccess::ReadWrite) {
    throw std::invalid_argument("MemoryMap::resize: mapping is read-only");
  }

  ::FlushViewOfFile(data_, size_);
  ::FlushFileBuffers(file_handle_);
  ::UnmapViewOfFile(data_);
  data_ = nullptr;
  ::CloseHandle(mapping_handle_);
  mapping_handle_ = nullptr;

  LARGE_INTEGER end_pos{};
  end_pos.QuadPart = static_cast<LONGLONG>(new_size);
  if (!::SetFilePointerEx(file_handle_, end_pos, nullptr, FILE_BEGIN) ||
      !::SetEndOfFile(file_handle_)) {
    throw_win_error("SetEndOfFile");
  }

  DWORD size_hi = static_cast<DWORD>(new_size >> 32);
  DWORD size_lo = static_cast<DWORD>(new_size & 0xFFFFFFFF);
  mapping_handle_ = ::CreateFileMappingW(file_handle_, nullptr,
                                         PAGE_READWRITE, size_hi, size_lo,
                                         nullptr);
  if (mapping_handle_ == nullptr) {
    throw_win_error("CreateFileMappingW");
  }

  data_ = ::MapViewOfFile(mapping_handle_, FILE_MAP_ALL_ACCESS, 0, 0,
                         new_size);
  if (data_ == nullptr) {
    ::CloseHandle(mapping_handle_);
    mapping_handle_ = nullptr;
    throw_win_error("MapViewOfFile");
  }
  size_ = new_size;
}

void MemoryMap::close() {
  if (data_ != nullptr) {
    ::UnmapViewOfFile(data_);
    data_ = nullptr;
  }
  if (mapping_handle_ != nullptr) {
    ::CloseHandle(mapping_handle_);
    mapping_handle_ = nullptr;
  }
  if (file_handle_ != nullptr && file_handle_ != INVALID_HANDLE_VALUE) {
    ::CloseHandle(file_handle_);
    file_handle_ = INVALID_HANDLE_VALUE;
  }
  size_ = 0;
}

MemoryMap::~MemoryMap() { close(); }

MemoryMap::MemoryMap(MemoryMap &&other) noexcept
    : data_(std::exchange(other.data_, nullptr)),
      size_(std::exchange(other.size_, 0)), path_(std::move(other.path_)),
      file_handle_(std::exchange(other.file_handle_, INVALID_HANDLE_VALUE)),
      mapping_handle_(std::exchange(other.mapping_handle_, nullptr)),
      access_(other.access_) {}

MemoryMap &MemoryMap::operator=(MemoryMap &&other) noexcept {
  if (this != &other) {
    close();
    data_ = std::exchange(other.data_, nullptr);
    size_ = std::exchange(other.size_, 0);
    path_ = std::move(other.path_);
    file_handle_ = std::exchange(other.file_handle_, INVALID_HANDLE_VALUE);
    mapping_handle_ = std::exchange(other.mapping_handle_, nullptr);
    access_ = other.access_;
  }
  return *this;
}

} // namespace apeiron::platform

#else
// ---- POSIX implementation (Linux, macOS) -----------------------------------
#include <cerrno>
#include <cstring>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace apeiron::platform {

namespace {

/// Throw a system_error from errno.
[[noreturn]] void throw_errno(const std::string &context) {
  throw std::system_error(errno, std::system_category(), context);
}

} // anonymous namespace

void MemoryMap::open_and_map(const MapOptions &opts) {
  path_ = opts.path;
  access_ = opts.access;

  // --- Open or create the file ---
  int flags = (opts.access == MapAccess::ReadWrite) ? O_RDWR : O_RDONLY;
  if (opts.create_if_missing) {
    flags |= O_CREAT;
  }

  fd_ = ::open(opts.path.c_str(), flags, 0666);
  if (fd_ < 0) {
    throw_errno("open(\"" + opts.path.string() + "\")");
  }

  // --- Determine and/or set file size ---
  struct stat st {};
  if (::fstat(fd_, &st) < 0) {
    ::close(fd_);
    fd_ = -1;
    throw_errno("fstat");
  }

  auto existing_size = static_cast<std::size_t>(st.st_size);

  if (opts.access != MapAccess::ReadWrite) {
    // Read-only opens never mutate the file: a requested size larger than
    // the file cannot be honored (extending needs write access — ftruncate
    // on an O_RDONLY fd fails outright), so map exactly what exists.
    if (existing_size == 0) {
      ::close(fd_);
      fd_ = -1;
      throw std::invalid_argument(
          "MemoryMap: file is empty: " + opts.path.string());
    }
    size_ = existing_size;
  } else if (opts.size > 0 && existing_size < opts.size) {
    // Extend the file to the requested size
    if (::ftruncate(fd_, static_cast<off_t>(opts.size)) < 0) {
      ::close(fd_);
      fd_ = -1;
      throw_errno("ftruncate");
    }
    size_ = opts.size;
  } else if (opts.size > 0) {
    size_ = opts.size;
  } else {
    if (existing_size == 0) {
      ::close(fd_);
      fd_ = -1;
      throw std::invalid_argument(
          "MemoryMap: file is empty and no size specified: " +
          opts.path.string());
    }
    size_ = existing_size;
  }

  // --- Map the file ---
  int prot = PROT_READ;
  if (opts.access == MapAccess::ReadWrite) {
    prot |= PROT_WRITE;
  }

  data_ = ::mmap(nullptr, size_, prot, MAP_SHARED, fd_, 0);
  if (data_ == MAP_FAILED) {
    data_ = nullptr;
    ::close(fd_);
    fd_ = -1;
    throw_errno("mmap");
  }
}

void MemoryMap::flush(bool async) {
  if (data_ != nullptr) {
    int flags = async ? MS_ASYNC : MS_SYNC;
    ::msync(data_, size_, flags);
  }
}

void MemoryMap::flush(std::size_t byte_offset, std::size_t length,
                     bool async) {
  if (data_ == nullptr || length == 0 || byte_offset >= size_) {
    return;
  }
  if (length > size_ - byte_offset) {
    length = size_ - byte_offset;
  }

  // msync requires page-aligned addresses; round the range outward to the
  // system page size.
  long page_size = ::sysconf(_SC_PAGESIZE);
  const std::size_t page =
      page_size > 0 ? static_cast<std::size_t>(page_size) : 4096;
  const std::size_t start =
      byte_offset - (byte_offset % page);
  std::size_t end = byte_offset + length;
  end += (page - (end % page)) % page;
  const std::size_t flush_len = end - start;

  auto *addr = static_cast<char *>(data_) + start;
  int flags = async ? MS_ASYNC : MS_SYNC;
  ::msync(addr, flush_len, flags);
}

void MemoryMap::resize(std::size_t new_size) {
  if (data_ == nullptr) {
    throw std::invalid_argument("MemoryMap::resize: not mapped");
  }
  if (new_size == 0) {
    throw std::invalid_argument("MemoryMap::resize: size must be > 0");
  }
  if (access_ != MapAccess::ReadWrite) {
    throw std::invalid_argument("MemoryMap::resize: mapping is read-only");
  }

  const int prot = PROT_READ | PROT_WRITE; // ReadWrite-only past the guard

  if (::msync(data_, size_, MS_SYNC) != 0) {
    throw_errno("msync");
  }
  ::munmap(data_, size_);
  data_ = nullptr;

  if (::ftruncate(fd_, static_cast<off_t>(new_size)) < 0) {
    const int truncate_errno = errno;
    // Best effort: re-establish the old mapping so the object stays
    // usable after the failed resize.
    void *old = ::mmap(nullptr, size_, prot, MAP_SHARED, fd_, 0);
    if (old != MAP_FAILED) {
      data_ = old;
    }
    errno = truncate_errno;
    throw_errno("ftruncate");
  }

  data_ = ::mmap(nullptr, new_size, prot, MAP_SHARED, fd_, 0);
  if (data_ == MAP_FAILED) {
    data_ = nullptr;
    throw_errno("mmap");
  }
  size_ = new_size;
}

void MemoryMap::close() {
  if (data_ != nullptr) {
    ::munmap(data_, size_);
    data_ = nullptr;
  }
  if (fd_ >= 0) {
    ::close(fd_);
    fd_ = -1;
  }
  size_ = 0;
}

MemoryMap::~MemoryMap() { close(); }

MemoryMap::MemoryMap(MemoryMap &&other) noexcept
    : data_(std::exchange(other.data_, nullptr)),
      size_(std::exchange(other.size_, 0)), path_(std::move(other.path_)),
      access_(other.access_), fd_(std::exchange(other.fd_, -1)) {}

MemoryMap &MemoryMap::operator=(MemoryMap &&other) noexcept {
  if (this != &other) {
    close();
    data_ = std::exchange(other.data_, nullptr);
    size_ = std::exchange(other.size_, 0);
    path_ = std::move(other.path_);
    fd_ = std::exchange(other.fd_, -1);
    access_ = other.access_;
  }
  return *this;
}

} // namespace apeiron::platform

#endif // _WIN32

// ---- Common constructor (delegates to platform open_and_map) ---------------

namespace apeiron::platform {

MemoryMap::MemoryMap(const MapOptions &opts) {
  if (opts.path.empty()) {
    throw std::invalid_argument("MemoryMap: path must not be empty");
  }
  open_and_map(opts);
}

} // namespace apeiron::platform
