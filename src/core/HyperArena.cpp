// src/core/HyperArena.cpp
// ============================================================================
// Apeiron — HyperArena Implementation
// ============================================================================

#include "apeiron/core/HyperArena.hpp"
#include "apeiron/core/EdgeStore.hpp"

#include <array>
#include <cstring>
#include <cstddef>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>

namespace apeiron::core {

namespace {

/// What is wrong with the superblock's regions for a file of `file_size`
/// bytes, or empty. Sums are compared without overflowing.
std::string region_problem(const Superblock &sb, std::size_t file_size) {
  const auto inside = [file_size](uint64_t offset, uint64_t size) {
    return offset <= file_size && size <= file_size - offset;
  };
  struct Region { const char *name; uint64_t offset, size; };
  const Region regions[] = {
      {"entity bitmask", sb.bitmask_offset, sb.bitmask_size},
      {"component registry", sb.registry_offset, sb.registry_size},
      {"dense arrays", sb.dense_arrays_offset, sb.dense_arrays_size},
      {"graph region", sb.graph_offset, sb.graph_size},
      {"blob heap", sb.blob_heap_offset, sb.blob_heap_size},
  };
  for (const Region &r : regions) {
    if (!inside(r.offset, r.size)) {
      return std::string(r.name) + " (" + std::to_string(r.size) + " bytes at " +
             std::to_string(r.offset) + ") lies outside the " + std::to_string(file_size) +
             "-byte file";
    }
  }
  if (sb.bitmask_size < (sb.entity_capacity + 7) / 8) {
    return "entity bitmask of " + std::to_string(sb.bitmask_size) + " bytes cannot hold " +
           std::to_string(sb.entity_capacity) + " entities";
  }
  if (sb.registry_size < uint64_t{kMaxComponentTypes} * sizeof(ComponentMeta)) {
    return "component registry of " + std::to_string(sb.registry_size) +
           " bytes is smaller than its table";
  }
  if (sb.entity_count > sb.entity_capacity) {
    return std::to_string(sb.entity_count) + " entities exceed the capacity of " +
           std::to_string(sb.entity_capacity);
  }
  return {};
}

} // namespace

namespace {

/// A superblock copy is usable when its structure validates and its
/// checksum matches (0 = "unchecked", the legacy pre-CoW state).
bool superblock_usable(const Superblock &sb) noexcept {
  if (validate_superblock(sb) != nullptr) {
    return false;
  }
  return sb.sb_checksum == 0 || sb.sb_checksum == superblock_checksum(sb);
}

} // anonymous namespace

namespace {

/// "" when `path` may be opened or laid down as an arena: missing, empty,
/// or carrying the arena magic where recover_superblock looks for one (the
/// primary, the backup page it names, the file's last page). Otherwise why
/// not. Checked before mapping: a writable map first extends the file to
/// the requested size, and a file without the magic was then formatted as
/// a fresh arena (HyperArena("notes.txt") overwrote the notes).
std::string foreign_file_problem(const std::filesystem::path &path) {
  std::error_code ec;
  if (!std::filesystem::exists(path, ec)) return {};
  if (std::filesystem::is_directory(path, ec)) return path.string() + " is a directory";
  const auto size = std::filesystem::file_size(path, ec);
  if (ec || size == 0) return {};
  std::ifstream in(path, std::ios::binary);
  if (!in) return {};  // the open below reports the reason
  const auto magic_at = [&](uint64_t offset) {
    if (offset > size || size - offset < sizeof(Superblock)) return false;
    Superblock sb{};
    in.clear();
    in.seekg(static_cast<std::streamoff>(offset));
    in.read(reinterpret_cast<char *>(&sb), sizeof sb);
    return static_cast<std::size_t>(in.gcount()) == sizeof sb && sb.magic == kArenaMagic;
  };
  Superblock primary{};
  in.read(reinterpret_cast<char *>(&primary), sizeof primary);
  const bool whole = static_cast<std::size_t>(in.gcount()) == sizeof primary;
  if (whole && primary.magic == kArenaMagic) return {};
  if (whole && primary.backup_sb_offset != 0 && magic_at(primary.backup_sb_offset)) return {};
  if (size >= sizeof(Superblock) && magic_at(size - sizeof(Superblock))) return {};
  return path.string() + " is not an Apeiron arena (no superblock magic); it is left as it is";
}

}  // namespace

HyperArena::HyperArena(const ArenaOptions &opts) {
  // A path with a NUL opened the name before it (another file).
  if (opts.path.native().find('\0') != std::filesystem::path::string_type::npos) {
    throw std::invalid_argument("Arena path contains a NUL byte");
  }
  // Refuse sizes whose byte arithmetic below would wrap: a wrapped
  // capacity made the bitmask look tiny and the run spin on a huge range.
  if (opts.size_mb > kMaxArenaSizeMiB) {
    throw std::invalid_argument("Arena size too large: " + std::to_string(opts.size_mb) +
                                " MiB (at most " + std::to_string(kMaxArenaSizeMiB) + ")");
  }
  if (opts.entity_capacity > kMaxEntityCapacity) {
    throw std::invalid_argument("Entity capacity too large: " + std::to_string(opts.entity_capacity) +
                                " (at most " + std::to_string(kMaxEntityCapacity) + ")");
  }
  // Compute total file size in bytes
  std::size_t total_size = opts.size_mb * 1024ULL * 1024ULL;

  // Missing or empty: this open lays the arena down. An existing arena
  // keeps its own size (below), so size_mb only matters here.
  const bool blank = [&] {
    std::error_code ec;
    return !std::filesystem::exists(opts.path, ec) || std::filesystem::file_size(opts.path, ec) == 0;
  }();

  // Minimum viable size: superblock + bitmask + registry + some dense + some
  // blob
  std::size_t min_size =
      sizeof(Superblock) +
      align_up((opts.entity_capacity + 7) / 8, kCacheLineSize) +
      static_cast<std::size_t>(kMaxComponentTypes) * 64 +
      kCacheLineSize * 2; // At least a little dense + blob space
  if (blank && total_size < min_size) {
    throw std::invalid_argument(
        "Arena size too small: need at least " +
        std::to_string(min_size / (1024 * 1024) + 1) + " MiB for " +
        std::to_string(opts.entity_capacity) + " entities");
  }

  // T16 write journal: an unacknowledged in-place write is rolled back
  // before the file is mapped (writable opens hold the writer lock). A
  // read-only open is first admitted (ReaderLock; review 6ae6cee, finding
  // 2.2): refused while an in-place write is between its journal and its
  // commit, and then holding off any write that would begin under it. A
  // journal left by a writer that died is refused too: its bytes were
  // never committed.
  {
    std::error_code ec;
    if (opts.read_only && std::filesystem::exists(opts.path, ec)) {
      auto admitted = ReaderLock::admit_reader(opts.path.string());
      if (!admitted) throw std::runtime_error(admitted.error());
      reader_lock_.emplace(std::move(*admitted));
    }
    if (std::filesystem::exists(opts.path, ec) && write_journal_pending(opts.path)) {
      if (!opts.read_only) {
        auto rec = recover_write_journal(opts.path);
        if (!rec) {
          throw std::runtime_error("Invalid arena file: " + rec.error());
        }
        journal_recovery_ = *rec;
      } else {
        throw std::runtime_error(
            "arena " + opts.path.string() + " has an unfinished write (" +
            WriteJournal::path_for(opts.path).string() +
            "): open it writable once to roll that write back");
      }
    }
  }

  if (const std::string why = foreign_file_problem(opts.path); !why.empty()) {
    throw std::runtime_error("Invalid arena file: " + why);
  }
  // Checked before the open creates the file, so a refusal leaves none.
  if (blank && opts.create_if_missing && !opts.read_only && opts.entity_capacity == 0) {
    throw std::invalid_argument("Entity capacity must be at least 1 for a new arena");
  }
  // An existing arena maps at its own size: a larger size_mb extended the
  // file (Python's default of 256 grew an 8 MiB arena to 256 MiB), and a
  // smaller one mapped a window short of the backup superblock. Grow an
  // arena with resize().
  {
    std::error_code ec;
    const auto existing = std::filesystem::file_size(opts.path, ec);
    if (!ec && existing > 0) total_size = static_cast<std::size_t>(existing);
  }

  // Open or create the memory-mapped file
  platform::MapOptions map_opts{
      .path = opts.path,
      .size = total_size,
      .access = opts.read_only ? platform::MapAccess::ReadOnly
                               : platform::MapAccess::ReadWrite,
      .create_if_missing = opts.create_if_missing,
  };
  mmap_ = platform::MemoryMap(map_opts);

  auto *base = static_cast<std::byte *>(mmap_.data());

  // ---- Superblock ----
  sb_ = reinterpret_cast<Superblock *>(base);

  // T2-02 crash recovery: a torn write can leave the primary's magic
  // invalid while a good backup copy exists — recover before deciding
  // whether this is a fresh file.
  const char *recovery_err = recover_superblock();

  bool is_new = (sb_->magic != kArenaMagic);

  if (is_new && !opts.create_if_missing) {
    // File exists but has no valid superblock, and we were told not to create.
    throw std::runtime_error(
        "Invalid arena file: missing or corrupt superblock");
  }
  if (is_new && !blank) {
    // Only a missing or empty file is laid down. A file that passed the
    // magic check but whose superblock cannot be recovered was formatted
    // over (or, read-only, written into: SIGSEGV).
    throw std::runtime_error(std::string("Invalid arena file: missing or corrupt superblock") +
                             (recovery_err ? std::string(" (") + recovery_err + ")" : std::string()) +
                             "; it is left as it is");
  }

  if (is_new) {
    // Fresh file: initialize the superblock.
    init_superblock(*sb_, opts.entity_capacity, total_size);
    // T2-01: reserve the edge store at the graph-region tail. carve()
    // refuses (all fields stay zero, legacy behaviour) when the region is
    // too small to spare the reservation.
    EdgeStore::carve(*sb_);
  } else {
    if (recovery_err) {
      throw std::runtime_error(std::string("Invalid arena file: ") +
                              recovery_err);
    }
    // A claimed backup page must lie inside the file — the flip protocol
    // writes through the mapping and must never fault.
    if (sb_->backup_sb_offset != 0 &&
        sb_->backup_sb_offset >
            static_cast<uint64_t>(mmap_.size()) - sizeof(Superblock)) {
      throw std::runtime_error(
          "Invalid arena file: backup superblock lies outside the file");
    }
    // Every region the readers map through must lie inside the file and be
    // large enough for what is indexed in it; validate_superblock checks
    // only their order. Checked before any sub-system dereferences them.
    if (const std::string why = region_problem(*sb_, mmap_.size()); !why.empty()) {
      throw std::runtime_error("Invalid arena file: " + why);
    }
    // T2-02 legacy migration: first writable open arms the CoW protocol.
    // Read-only opens never migrate.
    if (!opts.read_only && sb_->backup_sb_offset == 0) {
      migrate_superblock_backup();
    }
  }

  // ---- Wire up sub-systems ----

  // Bitmask region
  auto *bitmask_ptr = reinterpret_cast<uint8_t *>(base + sb_->bitmask_offset);

  if (is_new) {
    // Zero the bitmask (all entities dead)
    std::memset(bitmask_ptr, 0, static_cast<std::size_t>(sb_->bitmask_size));
  }

  entities_ =
      std::make_unique<EntityManager>(sb_, bitmask_ptr, sb_->entity_capacity);

  // Registry + dense arrays
  auto *registry_ptr = base + sb_->registry_offset;
  auto *dense_ptr = base + sb_->dense_arrays_offset;

  if (is_new) {
    // Zero the registry metadata
    std::memset(registry_ptr, 0, static_cast<std::size_t>(sb_->registry_size));
  }

  components_ = std::make_unique<ComponentRegistry>(
      registry_ptr, dense_ptr, static_cast<std::size_t>(sb_->dense_arrays_size),
      sb_->entity_capacity);
  entities_->set_read_only(opts.read_only);
  components_->set_read_only(opts.read_only);
  if (!is_new) {
    if (const std::string why = components_->problem(); !why.empty()) {
      throw std::runtime_error("Invalid arena file: damaged component registry: " + why);
    }
  }

  // Blob heap
  blob_base_ = base + sb_->blob_heap_offset;

  // Graph region (HNSW + adjacency)
  graph_base_ = base + sb_->graph_offset;
}

// ---- Blob heap ------------------------------------------------------------

std::optional<uint64_t>
HyperArena::blob_append(std::span<const std::byte> data) {
  if (data.empty()) {
    return std::nullopt;
  }
  if (read_only()) {
    throw std::runtime_error("HyperArena::blob_append: arena is read-only");
  }

  // T2-02: when a backup superblock page is carved out of the heap's tail,
  // appends must stop one superblock short of it. When the backup page
  // sits beyond the nominal heap end (post-resize layout), the nominal
  // capacity stands.
  uint64_t capacity = sb_->blob_heap_size;
  if (sb_->backup_sb_offset != 0) {
    const uint64_t room_before_backup =
        sb_->backup_sb_offset - sb_->blob_heap_offset;
    if (room_before_backup < capacity) {
      capacity = room_before_backup;
    }
  }

  uint64_t needed = data.size();
  if (sb_->blob_heap_used + needed > capacity) {
    return std::nullopt; // Heap full
  }

  uint64_t offset = sb_->blob_heap_used;
  std::memcpy(blob_base_ + offset, data.data(), data.size());
  sb_->blob_heap_used += needed;

  return offset;
}

uint64_t HyperArena::blob_free() const noexcept {
  uint64_t capacity = sb_->blob_heap_size;
  if (sb_->backup_sb_offset != 0) {
    const uint64_t room_before_backup =
        sb_->backup_sb_offset - sb_->blob_heap_offset;
    if (room_before_backup < capacity) {
      capacity = room_before_backup;
    }
  }
  return capacity > sb_->blob_heap_used ? capacity - sb_->blob_heap_used : 0;
}

bool HyperArena::blob_align() {
  const uint64_t rem = sb_->blob_heap_used % kBlobBlockAlignment;
  if (rem == 0) return true;
  const std::array<std::byte, kBlobBlockAlignment> zeros{};
  return blob_append(std::span<const std::byte>(zeros.data(), kBlobBlockAlignment - rem)).has_value();
}

std::string HyperArena::vector_dim_problem(uint32_t dim) const {
  if (dim == 0 || dim > kMaxVectorDim) {
    return "dim must be from 1 to " + std::to_string(kMaxVectorDim) + " (got " + std::to_string(dim) + ")";
  }
  const uint32_t stored = sb_->embedding_dim;
  if (stored != 0 && stored != dim) {
    return "dim " + std::to_string(dim) + " is not the arena's embedding dimension " + std::to_string(stored);
  }
  return {};
}

std::optional<uint64_t> HyperArena::vector_offset(EntityId id, uint32_t dim) const noexcept {
  const uint64_t base = sb_->vector_base_offset;
  const uint64_t vec_bytes = static_cast<uint64_t>(dim) * sizeof(float);
  if (id >= sb_->entity_capacity) return std::nullopt;
  if (vec_bytes != 0 && id > (UINT64_MAX - base) / vec_bytes) return std::nullopt;
  return base + id * vec_bytes;
}

const float* HyperArena::vector_of(EntityId id, uint32_t dim) const noexcept {
  if (dim == 0 || dim > kMaxVectorDim) return nullptr;
  const auto offset = vector_offset(id, dim);
  if (!offset) return nullptr;
  const auto bytes = blob_read(*offset, dim * static_cast<uint32_t>(sizeof(float)));
  return bytes.empty() ? nullptr : reinterpret_cast<const float*>(bytes.data());
}

std::optional<uint64_t> HyperArena::blob_append(std::string_view text) {
  auto bytes = std::as_bytes(std::span{text.data(), text.size()});
  return blob_append(bytes);
}

std::span<const std::byte> HyperArena::blob_read(uint64_t offset,
                                                 uint32_t length) const {
  // Written so it cannot wrap: offset + length did for offsets near 2^64,
  // and a damaged offset row then read far outside the mapping.
  if (offset > sb_->blob_heap_used || length > sb_->blob_heap_used - offset) {
    return {}; // Out of bounds
  }
  return {blob_base_ + offset, length};
}

std::string_view HyperArena::blob_read_string(uint64_t offset,
                                              uint32_t length) const {
  if (offset > sb_->blob_heap_used || length > sb_->blob_heap_used - offset) {
    return {};
  }
  return {reinterpret_cast<const char *>(blob_base_ + offset), length};
}

// ---- Crash-safe superblock (T2-02) ----------------------------------------

void HyperArena::reload_after_restore() {
  entities_->reorder_free_ids_lowest_first();  // rebuilds the free list from the bitmask
  components_->resync();
}

void HyperArena::flush(bool async) {
  // Read-only mappings and pre-migration (legacy) arenas keep the plain
  // msync; armed arenas flip metadata through the backup copy.
  if (read_only() || sb_->backup_sb_offset == 0) {
    mmap_.flush(async);
    return;
  }
  flip_superblock(async);
}

void HyperArena::flip_superblock(bool async) {
  // 1. Data pages (and the pre-flip primary) reach disk first.
  mmap_.flush(async);

  const uint64_t backup_offset = sb_->backup_sb_offset;
  if (backup_offset == 0) {
    return; // Legacy arena: no backup page, nothing to flip through.
  }
  auto *base = static_cast<std::byte *>(mmap_.data());

  // 2. Backup copy first: epoch+1 with its matching checksum, made durable
  //    before the primary changes.
  Superblock snapshot = *sb_;
  snapshot.sb_epoch = sb_->sb_epoch + 1;
  snapshot.sb_checksum = superblock_checksum(snapshot);
  auto *backup =
      reinterpret_cast<Superblock *>(base + backup_offset);
  std::memcpy(backup, &snapshot, sizeof(Superblock));
  mmap_.flush(static_cast<std::size_t>(backup_offset), sizeof(Superblock),
              false);

  // 3. Primary: the same epoch+1 and checksum. A crash before this step
  //    leaves the backup one epoch ahead — recovery picks it.
  std::memcpy(sb_, &snapshot, sizeof(Superblock));
  mmap_.flush(0, sizeof(Superblock), false);
}

void HyperArena::migrate_superblock_backup() {
  // Check-and-set: only a zero backup_sb_offset is legacy, and only the
  // sb_* fields are touched (the edge-store migration owns edge_*).
  if (sb_->backup_sb_offset != 0) {
    return;
  }
  if (mmap_.size() < sizeof(Superblock)) {
    return;
  }

  auto *base = static_cast<std::byte *>(mmap_.data());
  const std::size_t tail = mmap_.size() - sizeof(Superblock);

  // The backup page must be page-aligned (validate_superblock requires
  // it) and sit entirely past used blob data (holds for standard
  // sizes; a completely full heap stays legacy).
  if (tail % sizeof(Superblock) != 0 ||
      tail < sb_->blob_heap_offset + sb_->blob_heap_used) {
    return;
  }

  // Copy the current superblock (with the new offset already in it so both
  // copies agree), then publish the offset on the primary. Epoch and
  // checksum stay 0 ("unchecked") until the first flush() flips them.
  Superblock snapshot = *sb_;
  snapshot.backup_sb_offset = static_cast<uint64_t>(tail);
  std::memcpy(base + tail, &snapshot, sizeof(Superblock));
  mmap_.flush(tail, sizeof(Superblock), false);

  sb_->backup_sb_offset = static_cast<uint64_t>(tail);
  mmap_.flush(0, sizeof(Superblock), false);
}

const char *HyperArena::recover_superblock() {
  if (mmap_.size() < sizeof(Superblock)) {
    return "File too small for a superblock";
  }
  auto *base = static_cast<std::byte *>(mmap_.data());
  Superblock *primary = sb_;
  const bool primary_ok = superblock_usable(*primary);

  // Backup candidates: the recorded offset first, then the file tail —
  // the standard placement, and the only place to look when the primary
  // is too corrupt to trust its own offset field.
  Superblock *backup = nullptr;
  bool backup_ok = false;
  auto consider = [&](uint64_t offset) -> void {
    if (backup_ok || offset == 0 || offset % sizeof(Superblock) != 0 ||
        offset > static_cast<uint64_t>(mmap_.size()) - sizeof(Superblock)) {
      return;
    }
    auto *copy = reinterpret_cast<Superblock *>(base + offset);
    if (superblock_usable(*copy)) {
      backup = copy;
      backup_ok = true;
    }
  };
  consider(primary->backup_sb_offset);
  consider(static_cast<uint64_t>(mmap_.size()) - sizeof(Superblock));

  // Selection: a usable backup with a strictly higher epoch wins (a torn
  // primary flip leaves the backup one epoch ahead); with equal epochs
  // the already-restored primary stands.
  if (backup_ok &&
      (!primary_ok || backup->sb_epoch > primary->sb_epoch)) {
    if (read_only()) {
      throw std::runtime_error(
          "Primary superblock is corrupt and a valid backup exists — "
          "reopen read-write to recover");
    }
    std::memcpy(primary, backup, sizeof(Superblock));
    mmap_.flush(0, sizeof(Superblock), false);
  }

  return validate_superblock(*primary);
}

// ---- Resize (T2-03) --------------------------------------------------------

void HyperArena::resize(std::size_t new_size) {
  if (read_only()) {
    throw std::runtime_error("HyperArena::resize: arena is read-only");
  }
  if (new_size == 0 || new_size % sizeof(Superblock) != 0) {
    throw std::invalid_argument(
        "HyperArena::resize: size must be a non-zero multiple of 4096");
  }
  if (new_size / (1024ULL * 1024ULL) > kMaxArenaSizeMiB) {
    throw std::invalid_argument("HyperArena::resize: size above the " + std::to_string(kMaxArenaSizeMiB) +
                                " MiB ceiling");
  }
  if (new_size == mmap_.size()) {
    return; // Nothing to do.
  }

  const uint64_t page = sizeof(Superblock);
  const uint64_t new_backup = static_cast<uint64_t>(new_size) - page;
  if (new_backup < sb_->blob_heap_offset) {
    throw std::invalid_argument(
        "HyperArena::resize: size too small — would clip the fixed "
        "regions");
  }
  const uint64_t new_blob_size = new_backup - sb_->blob_heap_offset;

  // The backup page must sit past all used blob data: this one check
  // refuses any shrink that would clip used data or the backup page.
  if (new_blob_size < sb_->blob_heap_used + page) {
    throw std::invalid_argument(
        "HyperArena::resize: would clip used blob data or the backup "
        "page");
  }

  if (new_size > mmap_.size()) {
    // Growing: flush (CoW) the current layout, extend + remap, then flip
    // to the new layout. A crash at any point leaves the on-disk
    // superblock pair consistent with the file.
    flush();
    mmap_.resize(new_size);
    rebase_pointers();
    sb_->blob_heap_size = new_blob_size;
    sb_->backup_sb_offset = new_backup;
    flip_superblock(false);
  } else {
    // Shrinking: flip to the new layout FIRST — the new backup position
    // still lies inside the current mapping — and only then truncate.
    // Flipping after the truncate would leave a window where the
    // on-disk superblock claims more file than exists.
    flush();
    sb_->blob_heap_size = new_blob_size;
    sb_->backup_sb_offset = new_backup;
    flip_superblock(false);
    mmap_.resize(new_size);
    rebase_pointers();
  }
}

void HyperArena::rebase_pointers() {
  // The remap may have moved the mapping: re-derive every cached pointer
  // and re-construct the sub-systems. Both constructors re-read existing
  // on-disk state — neither zeroes anything outside the fresh-file path,
  // so reconstruction over a live arena is lossless.
  auto *base = static_cast<std::byte *>(mmap_.data());
  sb_ = reinterpret_cast<Superblock *>(base);

  auto *bitmask_ptr =
      reinterpret_cast<uint8_t *>(base + sb_->bitmask_offset);
  entities_ =
      std::make_unique<EntityManager>(sb_, bitmask_ptr, sb_->entity_capacity);

  auto *registry_ptr = base + sb_->registry_offset;
  auto *dense_ptr = base + sb_->dense_arrays_offset;
  components_ = std::make_unique<ComponentRegistry>(
      registry_ptr, dense_ptr, static_cast<std::size_t>(sb_->dense_arrays_size),
      sb_->entity_capacity);
  entities_->set_read_only(read_only());
  components_->set_read_only(read_only());

  blob_base_ = base + sb_->blob_heap_offset;
  graph_base_ = base + sb_->graph_offset;
}

} // namespace apeiron::core
