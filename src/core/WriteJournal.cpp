// src/core/WriteJournal.cpp — see include/apeiron/core/WriteJournal.hpp.
#include "apeiron/core/WriteJournal.hpp"

#include "apeiron/core/ComponentRegistry.hpp"
#include "apeiron/core/Digest.hpp"
#include "apeiron/core/HNSWIndex.hpp"
#include "apeiron/core/HyperArena.hpp"
#include "apeiron/core/Superblock.hpp"
#include "apeiron/core/WriterLock.hpp"

#include <algorithm>
#include <cerrno>
#include <cstring>
#include <fstream>
#include <utility>

#ifndef _WIN32
#include <fcntl.h>
#include <sys/file.h>
#include <unistd.h>
#endif

namespace apeiron::core {

void (*WriteJournal::crash_hook)(std::string_view) = nullptr;

namespace {

constexpr char kMagic[8] = {'A', 'P', 'R', 'N', 'J', 'R', 'N', '1'};
constexpr char kEnd[8] = {'J', 'R', 'N', 'L', 'E', 'N', 'D', '!'};
constexpr uint32_t kVersion = 1;

// ---- byte helpers -----------------------------------------------------------

void put_u32(std::vector<std::byte>& out, uint32_t v) {
    for (int i = 0; i < 4; ++i) out.push_back(static_cast<std::byte>((v >> (8 * i)) & 0xFF));
}
void put_u64(std::vector<std::byte>& out, uint64_t v) {
    for (int i = 0; i < 8; ++i) out.push_back(static_cast<std::byte>((v >> (8 * i)) & 0xFF));
}
void put_bytes(std::vector<std::byte>& out, const void* p, std::size_t n) {
    const auto* b = static_cast<const std::byte*>(p);
    out.insert(out.end(), b, b + n);
}

struct Reader {
    std::span<const std::byte> in;
    std::size_t at = 0;
    bool ok = true;
    bool need(std::size_t n) {
        if (!ok || in.size() - at < n) ok = false;
        return ok;
    }
    uint32_t u32() {
        if (!need(4)) return 0;
        uint32_t v = 0;
        for (int i = 0; i < 4; ++i) v |= static_cast<uint32_t>(in[at + static_cast<std::size_t>(i)]) << (8 * i);
        at += 4;
        return v;
    }
    uint64_t u64() {
        if (!need(8)) return 0;
        uint64_t v = 0;
        for (int i = 0; i < 8; ++i) v |= static_cast<uint64_t>(in[at + static_cast<std::size_t>(i)]) << (8 * i);
        at += 8;
        return v;
    }
    std::span<const std::byte> bytes(std::size_t n) {
        if (!need(n)) return {};
        auto s = in.subspan(at, n);
        at += n;
        return s;
    }
};

// ---- the ranges a write may change in place --------------------------------

struct Span {
    uint64_t offset;
    uint64_t length;
};

/// The highest allocated entity id + 1, from the alive bitmask.
uint64_t slot_count(const std::byte* bitmask, uint64_t bitmask_size, uint64_t capacity) {
    for (uint64_t i = bitmask_size; i-- > 0;) {
        const auto b = static_cast<uint8_t>(bitmask[i]);
        if (b == 0) continue;
        int high = 7;
        while (!(b & (1u << high))) --high;
        return std::min<uint64_t>(capacity, i * 8 + static_cast<uint64_t>(high) + 1);
    }
    return 0;
}

/// Byte ranges of `file` (a mapped or read arena image) that an append
/// operation may rewrite in place. Everything else it touches is beyond a
/// counter the restored metadata bounds (blob heap, new HNSW slots, new
/// upper-pool blocks, edge records past the count).
std::vector<Span> mutable_ranges(std::span<const std::byte> file) {
    std::vector<Span> out;
    if (file.size() < sizeof(Superblock)) return out;
    Superblock sb;
    std::memcpy(&sb, file.data(), sizeof sb);
    const auto add = [&](uint64_t off, uint64_t len) {
        if (len == 0 || off >= file.size()) return;
        len = std::min<uint64_t>(len, file.size() - off);
        out.push_back({off, len});
    };
    // Superblock, entity bitmask, component registry.
    add(0, sb.registry_offset + sb.registry_size);
    // The live slots of every registered component array.
    const uint64_t slots = slot_count(file.data() + sb.bitmask_offset, sb.bitmask_size, sb.entity_capacity);
    for (uint64_t i = 0; i < kMaxComponentTypes; ++i) {
        const uint64_t at = sb.registry_offset + i * sizeof(ComponentMeta);
        if (at + sizeof(ComponentMeta) > sb.registry_offset + sb.registry_size) break;
        ComponentMeta m;
        std::memcpy(&m, file.data() + at, sizeof m);
        if (!(m.flags & kComponentRegistered)) continue;
        add(sb.dense_arrays_offset + m.array_offset,
            std::min<uint64_t>(m.array_size, slots * m.element_size));
    }
    // HNSW: header and used node slots; the used upper pool.
    if (sb.graph_size >= sizeof(HNSWHeader) && sb.graph_offset + sizeof(HNSWHeader) <= file.size()) {
        HNSWHeader h;
        std::memcpy(&h, file.data() + sb.graph_offset, sizeof h);
        if (h.magic == kHNSWMagic) {
            const uint64_t entry = sizeof(HNSWNodeMeta) + uint64_t{h.M0} * sizeof(uint32_t);
            add(sb.graph_offset, sizeof(HNSWHeader) + uint64_t{h.node_count} * entry);
            add(sb.graph_offset + sizeof(HNSWHeader) + uint64_t{h.max_nodes} * entry, h.upper_pool_used);
        } else {
            add(sb.graph_offset, sizeof(HNSWHeader));  // an index this write may create
        }
    }
    // The edge store's used records.
    if (sb.edge_store_offset != 0) add(sb.edge_store_offset + sb.edge_store_image, sb.edge_store_used);
    // The backup superblock page (recovery at open prefers a newer epoch).
    if (sb.backup_sb_offset != 0) add(sb.backup_sb_offset, sizeof(Superblock));
    return out;
}

/// Component slots a rolled-back write may have filled, to be zeroed so a
/// later write that reuses the ids or the array space starts clean: slots
/// at or above the journaled slot count of components registered then,
/// and the whole array of a component registered by the write.
std::vector<Span> stale_component_ranges(std::span<const std::byte> current, uint64_t file_size,
                                         std::span<const std::byte> saved_prefix, uint64_t saved_slots) {
    // `current` holds the arena from offset 0 at least through its
    // component registry; arrays are addressed within `file_size`.
    std::vector<Span> out;
    if (current.size() < sizeof(Superblock)) return out;
    Superblock sb;
    std::memcpy(&sb, current.data(), sizeof sb);
    for (uint64_t i = 0; i < kMaxComponentTypes; ++i) {
        const uint64_t at = sb.registry_offset + i * sizeof(ComponentMeta);
        if (at + sizeof(ComponentMeta) > sb.registry_offset + sb.registry_size ||
            at + sizeof(ComponentMeta) > current.size())
            break;
        ComponentMeta now;
        std::memcpy(&now, current.data() + at, sizeof now);
        if (!(now.flags & kComponentRegistered)) continue;
        bool was = false;
        if (at + sizeof(ComponentMeta) <= saved_prefix.size()) {
            ComponentMeta then;
            std::memcpy(&then, saved_prefix.data() + at, sizeof then);
            was = (then.flags & kComponentRegistered) && then.array_offset == now.array_offset;
        }
        const uint64_t base = sb.dense_arrays_offset + now.array_offset;
        const uint64_t keep = was ? std::min<uint64_t>(now.array_size, saved_slots * now.element_size) : 0;
        if (now.array_size > keep && base + now.array_size <= file_size)
            out.push_back({base + keep, now.array_size - keep});
    }
    return out;
}

#ifndef _WIN32
bool fsync_dir(const std::filesystem::path& file) {
    const auto dir = file.has_parent_path() ? file.parent_path() : std::filesystem::path(".");
    const int fd = ::open(dir.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC);
    if (fd < 0) return false;
    const bool ok = ::fsync(fd) == 0;
    ::close(fd);
    return ok;
}

bool write_all(int fd, const std::byte* p, std::size_t n, off_t at) {
    while (n > 0) {
        const ssize_t w = ::pwrite(fd, p, n, at);
        if (w < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        p += w;
        n -= static_cast<std::size_t>(w);
        at += w;
    }
    return true;
}
#endif

std::string errno_text() { return std::strerror(errno); }

/// The journal body, parsed.
struct Parsed {
    std::string operation;
    uint64_t arena_size = 0;
    uint64_t slots = 0;
    std::vector<std::pair<uint64_t, std::span<const std::byte>>> ranges;
    struct Comp {
        std::string suffix;
        bool existed;
        uint64_t length;
    };
    std::vector<Comp> companions;
};

enum class Verdict { Complete, Incomplete, Corrupt };

Verdict parse(std::span<const std::byte> all, Parsed& out, std::string& why) {
    if (all.size() < sizeof(kMagic) + 32 + sizeof(kEnd) ||
        std::memcmp(all.data() + all.size() - sizeof(kEnd), kEnd, sizeof(kEnd)) != 0)
        return Verdict::Incomplete;
    const auto body = all.first(all.size() - 32 - sizeof(kEnd));
    Sha256 h;
    h.update(body);
    const auto digest = h.finish();
    if (std::memcmp(digest.data(), all.data() + body.size(), 32) != 0) {
        why = "its digest does not match its contents";
        return Verdict::Corrupt;
    }
    Reader r{body};
    const auto magic = r.bytes(sizeof(kMagic));
    if (!r.ok || std::memcmp(magic.data(), kMagic, sizeof(kMagic)) != 0) {
        why = "it is not an arena write journal";
        return Verdict::Corrupt;
    }
    if (r.u32() != kVersion) {
        why = "unsupported journal version";
        return Verdict::Corrupt;
    }
    const uint32_t op_len = r.u32();
    const auto op = r.bytes(op_len);
    out.operation.assign(reinterpret_cast<const char*>(op.data()), op.size());
    out.arena_size = r.u64();
    out.slots = r.u64();
    const uint32_t nr = r.u32();
    for (uint32_t i = 0; i < nr && r.ok; ++i) {
        const uint64_t off = r.u64();
        const uint64_t len = r.u64();
        out.ranges.emplace_back(off, r.bytes(static_cast<std::size_t>(len)));
    }
    const uint32_t nc = r.u32();
    for (uint32_t i = 0; i < nc && r.ok; ++i) {
        const uint32_t sl = r.u32();
        const auto s = r.bytes(sl);
        Parsed::Comp c;
        c.suffix.assign(reinterpret_cast<const char*>(s.data()), s.size());
        const auto e = r.bytes(1);
        c.existed = !e.empty() && e[0] != std::byte{0};
        c.length = r.u64();
        out.companions.push_back(std::move(c));
    }
    if (!r.ok || r.at != body.size()) {
        why = "its structure is inconsistent";
        return Verdict::Corrupt;
    }
    for (const auto& [off, bytes] : out.ranges) {
        if (off + bytes.size() > out.arena_size) {
            why = "a saved range lies outside the arena";
            return Verdict::Corrupt;
        }
    }
    return Verdict::Complete;
}

std::vector<std::byte> read_file(const std::filesystem::path& p, std::string& err) {
    std::ifstream in(p, std::ios::binary);
    if (!in) {
        err = "cannot read " + p.string();
        return {};
    }
    std::vector<char> buf((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    std::vector<std::byte> out(buf.size());
    std::memcpy(out.data(), buf.data(), buf.size());
    return out;
}

/// Truncate (or remove) the companions back to their recorded lengths.
std::expected<std::size_t, std::string> restore_companions(const std::filesystem::path& arena,
                                                           const std::vector<Parsed::Comp>& comps) {
    std::size_t changed = 0;
    for (const auto& c : comps) {
        const std::filesystem::path p = arena.string() + c.suffix;
        std::error_code ec;
        const bool exists = std::filesystem::exists(p, ec);
        if (!c.existed) {
            if (exists) {
                std::filesystem::remove(p, ec);
                if (ec) return std::unexpected("cannot remove " + p.string() + ": " + ec.message());
                ++changed;
            }
            continue;
        }
        if (!exists) return std::unexpected(p.string() + " is missing; the journal recorded " +
                                            std::to_string(c.length) + " bytes");
        const auto size = std::filesystem::file_size(p, ec);
        if (ec) return std::unexpected("cannot stat " + p.string() + ": " + ec.message());
        if (size < c.length)
            return std::unexpected(p.string() + " is shorter (" + std::to_string(size) +
                                   " bytes) than the journal recorded (" + std::to_string(c.length) +
                                   "); it is append-only, so it was changed by something else");
        if (size == c.length) continue;
        std::filesystem::resize_file(p, c.length, ec);
        if (ec) return std::unexpected("cannot truncate " + p.string() + ": " + ec.message());
#ifndef _WIN32
        const int fd = ::open(p.c_str(), O_WRONLY | O_CLOEXEC);
        if (fd >= 0) {
            (void)::fsync(fd);
            ::close(fd);
        }
#endif
        ++changed;
    }
    return changed;
}

}  // namespace

// ============================================================================

std::filesystem::path WriteJournal::path_for(const std::filesystem::path& arena) {
    // Beside the canonical path, like the locks: every name of the arena
    // finds the same journal.
    return std::filesystem::path(WriterLock::canonical_path(arena.string()) + ".journal");
}

const std::vector<std::string>& WriteJournal::companion_suffixes() {
    static const std::vector<std::string> s = {".lineage.jsonl", ".log", ".assertions.jsonl", ".proposals.jsonl"};
    return s;
}

bool write_journal_pending(const std::filesystem::path& arena_path) {
    std::error_code ec;
    return std::filesystem::exists(WriteJournal::path_for(arena_path), ec);
}

bool writer_lock_held(const std::filesystem::path& arena_path) {
#ifdef _WIN32
    (void)arena_path;
    return false;
#else
    const std::string lock = WriterLock::lock_path(arena_path.string());
    const int fd = ::open(lock.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) return false;
    const bool held = ::flock(fd, LOCK_SH | LOCK_NB) != 0 && errno == EWOULDBLOCK;
    ::close(fd);  // releases a shared lock taken by the probe
    return held;
#endif
}

std::expected<WriteJournal, std::string> WriteJournal::begin(HyperArena& arena,
                                                             const std::filesystem::path& arena_path,
                                                             std::string_view operation) {
#ifdef _WIN32
    (void)arena; (void)arena_path; (void)operation;
    return std::unexpected(std::string("write journals need POSIX file synchronization"));
#else
    if (arena.read_only()) return std::unexpected(std::string("the arena is open read-only"));
    const auto jpath = path_for(arena_path);
    if (write_journal_pending(arena_path))
        return std::unexpected("an earlier write left " + jpath.string() +
                               "; reopen the arena writable to roll it back first");
    // No reader may watch the bytes change (review 6ae6cee, finding 2.2).
    auto readers = ReaderLock::exclude_readers(arena_path.string());
    if (!readers) return std::unexpected(readers.error());
    // The journal saves the committed state: make it the disk state first.
    arena.flush();

    WriteJournal j;
    j.arena_path_ = arena_path;
    j.journal_path_ = jpath;
    j.readers_.emplace(std::move(*readers));
    const std::span<const std::byte> file(static_cast<const std::byte*>(arena.mapped_data()), arena.mapped_size());
    Superblock sb;
    std::memcpy(&sb, file.data(), sizeof sb);
    const uint64_t slots = slot_count(file.data() + sb.bitmask_offset, sb.bitmask_size, sb.entity_capacity);

    std::vector<std::byte> out;
    put_bytes(out, kMagic, sizeof kMagic);
    put_u32(out, kVersion);
    put_u32(out, static_cast<uint32_t>(operation.size()));
    put_bytes(out, operation.data(), operation.size());
    put_u64(out, file.size());
    put_u64(out, slots);
    const auto ranges = mutable_ranges(file);
    put_u32(out, static_cast<uint32_t>(ranges.size()));
    for (const auto& r : ranges) {
        put_u64(out, r.offset);
        put_u64(out, r.length);
        put_bytes(out, file.data() + r.offset, static_cast<std::size_t>(r.length));
        Range saved;
        saved.offset = r.offset;
        saved.bytes.assign(file.data() + r.offset, file.data() + r.offset + r.length);
        j.saved_bytes_ += r.length;
        j.ranges_.push_back(std::move(saved));
    }
    put_u32(out, static_cast<uint32_t>(companion_suffixes().size()));
    for (const auto& suffix : companion_suffixes()) {
        Companion c;
        c.suffix = suffix;
        std::error_code ec;
        const std::filesystem::path p = arena_path.string() + suffix;
        c.existed = std::filesystem::exists(p, ec);
        c.length = c.existed ? std::filesystem::file_size(p, ec) : 0;
        if (ec) return std::unexpected("cannot stat " + p.string() + ": " + ec.message());
        put_u32(out, static_cast<uint32_t>(suffix.size()));
        put_bytes(out, suffix.data(), suffix.size());
        out.push_back(c.existed ? std::byte{1} : std::byte{0});
        put_u64(out, c.length);
        j.companions_.push_back(std::move(c));
    }
    Sha256 h;
    h.update(out);
    const auto digest = h.finish();
    put_bytes(out, digest.data(), digest.size());
    put_bytes(out, kEnd, sizeof kEnd);

    const int fd = ::open(jpath.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, 0644);
    if (fd < 0) return std::unexpected("cannot create " + jpath.string() + ": " + errno_text());
    const bool written = write_all(fd, out.data(), out.size(), 0) && ::fsync(fd) == 0;
    const std::string werr = written ? std::string() : errno_text();
    ::close(fd);
    if (!written || !fsync_dir(jpath)) {
        std::error_code ec;
        std::filesystem::remove(jpath, ec);
        return std::unexpected("cannot make " + jpath.string() + " durable: " +
                               (werr.empty() ? std::string("directory sync failed") : werr));
    }
    j.open_ = true;
    if (crash_hook) crash_hook("journal");
    return j;
#endif
}

WriteJournal::WriteJournal(WriteJournal&& o) noexcept
    : arena_path_(std::move(o.arena_path_)),
      journal_path_(std::move(o.journal_path_)),
      ranges_(std::move(o.ranges_)),
      companions_(std::move(o.companions_)),
      saved_bytes_(o.saved_bytes_),
      open_(std::exchange(o.open_, false)),
      readers_(std::move(o.readers_)) {}

WriteJournal& WriteJournal::operator=(WriteJournal&& o) noexcept {
    if (this != &o) {
        arena_path_ = std::move(o.arena_path_);
        journal_path_ = std::move(o.journal_path_);
        ranges_ = std::move(o.ranges_);
        companions_ = std::move(o.companions_);
        saved_bytes_ = o.saved_bytes_;
        open_ = std::exchange(o.open_, false);
        readers_ = std::move(o.readers_);
    }
    return *this;
}

WriteJournal::~WriteJournal() = default;  // an unresolved journal stays, as after a crash

std::expected<void, std::string> WriteJournal::commit(HyperArena& arena) {
    if (!open_) return std::unexpected(std::string("the journal is not open"));
    arena.flush();
    if (crash_hook) crash_hook("flushed");
    std::error_code ec;
    std::filesystem::remove(journal_path_, ec);
    if (ec) return std::unexpected("cannot remove " + journal_path_.string() + ": " + ec.message());
#ifndef _WIN32
    if (!fsync_dir(journal_path_))
        return std::unexpected("the write is on disk, but removing " + journal_path_.string() +
                               " may not be durable (directory sync failed)");
#endif
    open_ = false;
    readers_.reset();  // the commit is published: readers may open again
    return {};
}

std::expected<void, std::string> WriteJournal::rollback(HyperArena& arena) {
    if (!open_) return std::unexpected(std::string("the journal is not open"));
    auto* base = static_cast<std::byte*>(arena.mapped_data());
    const std::size_t size = arena.mapped_size();
    // Stale component slots first, read from the current registry.
    std::vector<std::byte> saved_prefix;
    uint64_t slots = 0;
    if (!ranges_.empty() && ranges_.front().offset == 0) {
        saved_prefix = ranges_.front().bytes;
        Superblock sb;
        if (saved_prefix.size() >= sizeof sb) {
            std::memcpy(&sb, saved_prefix.data(), sizeof sb);
            if (sb.bitmask_offset + sb.bitmask_size <= saved_prefix.size())
                slots = slot_count(saved_prefix.data() + sb.bitmask_offset, sb.bitmask_size, sb.entity_capacity);
        }
    }
    for (const auto& z : stale_component_ranges({base, size}, size, saved_prefix, slots))
        std::memset(base + z.offset, 0, static_cast<std::size_t>(z.length));
    for (const auto& r : ranges_) {
        if (r.offset + r.bytes.size() > size) return std::unexpected(std::string("a saved range lies outside the arena"));
        std::memcpy(base + r.offset, r.bytes.data(), r.bytes.size());
    }
    arena.reload_after_restore();
    arena.flush();
    std::vector<Parsed::Comp> comps;
    for (const auto& c : companions_) comps.push_back({c.suffix, c.existed, c.length});
    auto restored = restore_companions(arena_path_, comps);
    if (!restored) return std::unexpected(restored.error());
    std::error_code ec;
    std::filesystem::remove(journal_path_, ec);
    if (ec) return std::unexpected("cannot remove " + journal_path_.string() + ": " + ec.message());
#ifndef _WIN32
    (void)fsync_dir(journal_path_);
#endif
    open_ = false;
    readers_.reset();
    return {};
}

std::expected<JournalRecovery, std::string> recover_write_journal(const std::filesystem::path& arena_path) {
    JournalRecovery rep;
    const auto jpath = WriteJournal::path_for(arena_path);
    if (!write_journal_pending(arena_path)) return rep;
#ifdef _WIN32
    return std::unexpected(std::string("write journals need POSIX file synchronization"));
#else
    std::string err;
    const auto all = read_file(jpath, err);
    if (!err.empty()) return std::unexpected(err);
    Parsed p;
    std::string why;
    switch (parse(all, p, why)) {
    case Verdict::Incomplete: {
        // Never complete, so the write it announced had not started.
        std::error_code ec;
        std::filesystem::remove(jpath, ec);
        if (ec) return std::unexpected("cannot remove " + jpath.string() + ": " + ec.message());
        (void)fsync_dir(jpath);
        rep.action = JournalRecovery::Action::DiscardedIncomplete;
        return rep;
    }
    case Verdict::Corrupt:
        return std::unexpected("the write journal " + jpath.string() + " cannot be applied: " + why +
                               ". The arena may hold a partial write; keep both files and restore the "
                               "arena from a copy");
    case Verdict::Complete:
        break;
    }
    const int fd = ::open(arena_path.c_str(), O_RDWR | O_CLOEXEC);
    if (fd < 0) return std::unexpected("cannot open " + arena_path.string() + ": " + errno_text());
    struct Closer {
        int fd;
        ~Closer() { ::close(fd); }
    } closer{fd};
    std::error_code ec;
    const auto size = std::filesystem::file_size(arena_path, ec);
    if (ec || size != p.arena_size)
        return std::unexpected("the arena is " + std::to_string(size) + " bytes; its write journal recorded " +
                               std::to_string(p.arena_size));
    // Zero component slots the interrupted write may have filled, from
    // the registry as the crash left it.
    {
        Superblock sb;
        if (::pread(fd, &sb, sizeof sb, 0) != static_cast<ssize_t>(sizeof sb))
            return std::unexpected("cannot read the arena's superblock");
        const uint64_t reg_end = std::min<uint64_t>(sb.registry_offset + sb.registry_size, size);
        std::vector<std::byte> cur(static_cast<std::size_t>(reg_end));
        if (::pread(fd, cur.data(), cur.size(), 0) != static_cast<ssize_t>(cur.size()))
            return std::unexpected("cannot read the arena's component registry");
        std::span<const std::byte> saved_prefix;
        if (!p.ranges.empty() && p.ranges.front().first == 0) saved_prefix = p.ranges.front().second;
        const std::vector<std::byte> zeros(1u << 20);
        for (const auto& z : stale_component_ranges(cur, size, saved_prefix, p.slots)) {
            for (uint64_t done = 0; done < z.length;) {
                const auto n = static_cast<std::size_t>(std::min<uint64_t>(zeros.size(), z.length - done));
                if (!write_all(fd, zeros.data(), n, static_cast<off_t>(z.offset + done)))
                    return std::unexpected("cannot write " + arena_path.string() + ": " + errno_text());
                done += n;
            }
        }
    }
    for (const auto& [off, bytes] : p.ranges) {
        if (!write_all(fd, bytes.data(), bytes.size(), static_cast<off_t>(off)))
            return std::unexpected("cannot write " + arena_path.string() + ": " + errno_text());
        rep.bytes_restored += bytes.size();
    }
    if (::fsync(fd) != 0) return std::unexpected("cannot sync " + arena_path.string() + ": " + errno_text());
    auto comps = restore_companions(arena_path, p.companions);
    if (!comps) return std::unexpected(comps.error());
    rep.companions_truncated = *comps;
    std::filesystem::remove(jpath, ec);
    if (ec) return std::unexpected("cannot remove " + jpath.string() + ": " + ec.message());
    (void)fsync_dir(jpath);
    rep.action = JournalRecovery::Action::RolledBack;
    rep.operation = p.operation;
    return rep;
#endif
}

}  // namespace apeiron::core
