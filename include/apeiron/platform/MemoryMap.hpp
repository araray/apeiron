// include/apeiron/platform/MemoryMap.hpp
// ============================================================================
// Apeiron — Platform Memory Map Abstraction
// ============================================================================
//
// Cross-platform RAII wrapper over OS memory-mapping facilities:
//   - POSIX (Linux, macOS): mmap/munmap/msync
//   - Windows: CreateFileMapping/MapViewOfFile/FlushViewOfFile
//
// Provides a single MemoryMap class that:
//   1. Opens or creates a file at a given path
//   2. Extends it to a requested size (if creating)
//   3. Maps the entire file into the process address space
//   4. Returns a raw void* pointer and size
//   5. Supports flushing (msync/FlushViewOfFile)
//   6. Unmaps on destruction (RAII)
//
// Thread safety: A single MemoryMap instance is NOT thread-safe for
// concurrent open/close. The mapped memory itself can be accessed
// concurrently with appropriate external synchronization.
//
// ============================================================================

#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <span>
#include <string>
#include <system_error>

namespace apeiron::platform {

/// Access mode for the memory-mapped region.
enum class MapAccess : uint8_t {
    ReadOnly  = 0,   ///< Pages are read-only
    ReadWrite = 1,   ///< Pages are read-write (modifications persist to file)
};

/// Options for creating/opening a memory-mapped file.
struct MapOptions {
    std::filesystem::path path;       ///< File path
    std::size_t           size = 0;   ///< Desired mapping size in bytes.
                                       ///  If 0, maps the existing file size.
                                       ///  If the file doesn't exist or is smaller
                                       ///  and access is ReadWrite, it is extended
                                       ///  to this size. ReadOnly opens never
                                       ///  modify the file: a larger requested
                                       ///  size is ignored and the existing
                                       ///  file is mapped as-is.
    MapAccess access = MapAccess::ReadWrite;
    bool create_if_missing = true;    ///< Create the file if it doesn't exist
};

/// RAII wrapper for a memory-mapped file region.
///
/// Move-only. On destruction, the mapping is flushed and unmapped,
/// and the file descriptor/handle is closed.
class MemoryMap {
public:
    /// Constructs an unmapped (empty) instance.
    MemoryMap() noexcept = default;

    /// Opens and maps a file according to the given options.
    /// @throws std::system_error on OS-level failure (open, truncate, map).
    /// @throws std::invalid_argument if path is empty or size is 0 for creation.
    explicit MemoryMap(const MapOptions& opts);

    // Move semantics
    MemoryMap(MemoryMap&& other) noexcept;
    MemoryMap& operator=(MemoryMap&& other) noexcept;

    // Non-copyable
    MemoryMap(const MemoryMap&) = delete;
    MemoryMap& operator=(const MemoryMap&) = delete;

    /// Unmaps and closes the file.
    ~MemoryMap();

    // -- Accessors ----------------------------------------------------------

    /// Returns the base address of the mapped region, or nullptr if unmapped.
    [[nodiscard]] void*       data() noexcept       { return data_; }
    [[nodiscard]] const void* data() const noexcept { return data_; }

    /// Returns the size (in bytes) of the mapped region.
    [[nodiscard]] std::size_t size() const noexcept { return size_; }

    /// Returns true if a valid mapping exists.
    [[nodiscard]] bool is_mapped() const noexcept { return data_ != nullptr; }
    [[nodiscard]] explicit operator bool() const noexcept { return is_mapped(); }

    /// Returns the path of the underlying file.
    [[nodiscard]] const std::filesystem::path& path() const noexcept { return path_; }

    /// Access mode the mapping was opened with. Writing to a ReadOnly
    /// mapping faults (PROT_READ / PAGE_READONLY), so callers that may
    /// touch the mapping must check this first.
    [[nodiscard]] MapAccess access() const noexcept { return access_; }

    /// Typed span access for convenience.
    /// @pre is_mapped() && size() >= sizeof(T) * count
    template <typename T>
    [[nodiscard]] std::span<T> as_span(std::size_t byte_offset, std::size_t count) {
        auto* base = static_cast<std::byte*>(data_) + byte_offset;
        return { reinterpret_cast<T*>(base), count };
    }

    template <typename T>
    [[nodiscard]] std::span<const T> as_span(std::size_t byte_offset, std::size_t count) const {
        auto* base = static_cast<const std::byte*>(data_) + byte_offset;
        return { reinterpret_cast<const T*>(base), count };
    }

    // -- Operations ---------------------------------------------------------

    /// Flush dirty pages to the underlying file.
    /// @param async If true, the flush is asynchronous (MS_ASYNC / no wait).
    void flush(bool async = false);

    /// Flush a byte range of the mapping to the underlying file.
    ///
    /// POSIX msync requires page-aligned addresses; the range is rounded
    /// out to the system page size internally. No-op when unmapped or the
    /// range is empty / out of bounds.
    ///
    /// @param byte_offset  Start offset (need not be page-aligned).
    /// @param length       Number of bytes.
    /// @param async        If true, the flush is asynchronous.
    void flush(std::size_t byte_offset, std::size_t length,
             bool async = false);

    /// Resize the underlying file and remap at the new size.
    ///
    /// Flushes the current mapping, unmaps, truncates or extends the file
    /// (ftruncate / SetEndOfFile), and remaps. The mapping base may
    /// move — callers must re-derive any pointers into the mapping.
    ///
    /// On failure the mapping is re-established at the old size where
    /// possible, and a std::system_error is thrown.
    ///
    /// @pre is_mapped() && access() == ReadWrite && new_size > 0
    void resize(std::size_t new_size);

    /// Unmap and close explicitly (also called by destructor).
    void close();

private:
    void*                 data_ = nullptr;
    std::size_t           size_ = 0;
    std::filesystem::path path_;
    MapAccess             access_ = MapAccess::ReadWrite;

#ifdef _WIN32
    void* file_handle_   = nullptr;  // HANDLE (INVALID_HANDLE_VALUE sentinel)
    void* mapping_handle_ = nullptr; // HANDLE
#else
    int fd_ = -1;                     // POSIX file descriptor
#endif

    /// Internal open-and-map implementation.
    void open_and_map(const MapOptions& opts);
};

} // namespace apeiron::platform
