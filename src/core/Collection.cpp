// src/core/Collection.cpp
// ============================================================================
// Apeiron — local collection directory (see Collection.hpp)
// ============================================================================

#include "apeiron/core/Metrics.hpp"
#include "apeiron/core/Trace.hpp"
#include "apeiron/core/Collection.hpp"

#include "apeiron/core/AtomicFile.hpp"

#include <confy/Value.hpp>

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cerrno>
#include <cstring>
#include <fstream>
#include <iterator>
#include <map>
#include <set>
#include <utility>

#ifndef _WIN32
#include <fcntl.h>
#include <sys/file.h>
#include <unistd.h>
#endif

namespace apeiron::core::v2 {

namespace fs = std::filesystem;

namespace {

constexpr std::string_view kMarker = "COLLECTION";
constexpr std::string_view kCurrent = "CURRENT";
constexpr std::string_view kPrevious = "CURRENT.prev";

std::string sha_hex(std::span<const std::byte> b) {
    Sha256 h;
    h.update(b);
    return to_hex(h.finish());
}
std::span<const std::byte> as_span(std::string_view s) { return std::as_bytes(std::span(s.data(), s.size())); }

std::optional<std::vector<std::byte>> read_file(const fs::path& p) {
    std::ifstream in(p, std::ios::binary);
    if (!in) return std::nullopt;
    std::vector<char> raw((std::istreambuf_iterator<char>(in)), {});
    const auto b = std::as_bytes(std::span(raw));
    return std::vector<std::byte>(b.begin(), b.end());
}
std::string as_string(const std::vector<std::byte>& b) {
    return {reinterpret_cast<const char*>(b.data()), b.size()};
}

bool fsync_dir(const fs::path& dir) {
#ifndef _WIN32
    const int fd = ::open(dir.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC);
    if (fd < 0) return false;
    const bool ok = ::fsync(fd) == 0;
    ::close(fd);
    return ok;
#else
    (void)dir;
    return true;
#endif
}

bool hex_name(std::string_view s) {
    return s.size() == 64 && std::all_of(s.begin(), s.end(), [](char c) {
               return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f');
           });
}

// ---- Descriptors ------------------------------------------------------------------------

std::string descriptor_bytes(const Descriptor& d) {
    confy::Value v = {{"schema", "aprn.current/1"},
                      {"generation", d.generation},
                      {"predecessor", d.predecessor},
                      {"ordinal", d.ordinal},
                      {"operation", d.operation}};
    const std::string body = v.dump();
    v["checksum"] = sha_hex(as_span(body));
    return v.dump() + "\n";
}

std::expected<Descriptor, std::string> parse_descriptor(const std::string& text, const std::string& what) {
    confy::Value v;
    try {
        v = confy::Value::parse(text);
    } catch (const std::exception&) {
        return std::unexpected(what + " is not JSON");
    }
    if (!v.is_object() || !v.contains("checksum") || !v["checksum"].is_string())
        return std::unexpected(what + " has no checksum");
    const std::string checksum = v["checksum"].get<std::string>();
    v.erase("checksum");
    if (sha_hex(as_span(v.dump())) != checksum) return std::unexpected(what + " checksum mismatch");
    if (v.value("schema", std::string()) != "aprn.current/1") return std::unexpected(what + " has an unknown schema");
    Descriptor d;
    try {
        d.generation = v.at("generation").get<std::string>();
        d.predecessor = v.at("predecessor").get<std::string>();
        d.ordinal = v.at("ordinal").get<uint64_t>();
        d.operation = v.at("operation").get<std::string>();
    } catch (const std::exception&) {
        return std::unexpected(what + " lacks a field");
    }
    if (!hex_name(d.generation)) return std::unexpected(what + " names no generation");
    return d;
}

// ---- Generation manifests ---------------------------------------------------------------

struct Piece {
    std::string object;
    uint64_t offset = 0;
    uint64_t bytes = 0;
    uint64_t section = kAbsent;  ///< kAbsent for the header and the directory
};

struct GenerationManifest {
    Descriptor descriptor;
    uint64_t file_length = 0;
    std::string file_sha256;
    std::string content_sha256;  ///< The image with its generation field set to 0
    std::vector<Piece> pieces;   ///< Header, directory, then sections
};

std::string manifest_bytes(const GenerationManifest& g) {
    confy::Value sections = confy::Value::array();
    for (std::size_t i = 2; i < g.pieces.size(); ++i) {
        const auto& p = g.pieces[i];
        sections.push_back({{"id", p.section}, {"object", p.object}, {"offset", p.offset}, {"bytes", p.bytes}});
    }
    const confy::Value v = {
        {"schema", "aprn.generation/1"},
        {"ordinal", g.descriptor.ordinal},
        {"predecessor", g.descriptor.predecessor},
        {"operation", g.descriptor.operation},
        {"file_length", g.file_length},
        {"file_sha256", g.file_sha256},
        {"content_sha256", g.content_sha256},
        {"header", {{"object", g.pieces[0].object}, {"bytes", g.pieces[0].bytes}}},
        {"directory", {{"object", g.pieces[1].object}, {"offset", g.pieces[1].offset}, {"bytes", g.pieces[1].bytes}}},
        {"sections", sections},
    };
    return v.dump() + "\n";
}

std::expected<GenerationManifest, std::string> read_manifest(const fs::path& dir, const std::string& id) {
    if (!hex_name(id)) return std::unexpected("'" + id + "' is not a generation id");
    const fs::path p = dir / "generations" / id;
    const auto bytes = read_file(p);
    if (!bytes) return std::unexpected("generation " + id + " is missing (" + p.string() + ")");
    if (sha_hex(*bytes) != id) return std::unexpected("generation " + id + " does not match its digest (" + p.string() + ")");
    try {
        const auto v = confy::Value::parse(as_string(*bytes));
        if (v.at("schema").get<std::string>() != "aprn.generation/1")
            return std::unexpected("generation " + id + " has an unknown schema");
        GenerationManifest g;
        g.descriptor.generation = id;
        g.descriptor.ordinal = v.at("ordinal").get<uint64_t>();
        g.descriptor.predecessor = v.at("predecessor").get<std::string>();
        g.descriptor.operation = v.at("operation").get<std::string>();
        g.file_length = v.at("file_length").get<uint64_t>();
        g.file_sha256 = v.at("file_sha256").get<std::string>();
        g.content_sha256 = v.at("content_sha256").get<std::string>();
        g.pieces.push_back({v.at("header").at("object").get<std::string>(), 0, v.at("header").at("bytes").get<uint64_t>()});
        g.pieces.push_back({v.at("directory").at("object").get<std::string>(), v.at("directory").at("offset").get<uint64_t>(),
                            v.at("directory").at("bytes").get<uint64_t>()});
        for (const auto& s : v.at("sections"))
            g.pieces.push_back({s.at("object").get<std::string>(), s.at("offset").get<uint64_t>(),
                                s.at("bytes").get<uint64_t>(), s.at("id").get<uint64_t>()});
        for (const auto& piece : g.pieces) {
            uint64_t end = 0;
            if (!hex_name(piece.object) || __builtin_add_overflow(piece.offset, piece.bytes, &end) || end > g.file_length)
                return std::unexpected("generation " + id + " places an object outside its file");
        }
        return g;
    } catch (const std::exception& ex) {
        return std::unexpected("generation " + id + " is malformed: " + ex.what());
    }
}

// ---- The writer lock --------------------------------------------------------------------

class DirLock {
public:
    static std::expected<DirLock, std::string> acquire(const fs::path& dir) {
#ifndef _WIN32
        const fs::path p = dir / "collection.lock";
        const int fd = ::open(p.c_str(), O_RDWR | O_CREAT | O_CLOEXEC, 0644);
        if (fd < 0) return std::unexpected("cannot open " + p.string() + ": " + std::strerror(errno));
        if (::flock(fd, LOCK_EX | LOCK_NB) != 0) {
            ::close(fd);
            return std::unexpected("collection " + dir.string() + " is being written by another process (" +
                                   p.string() + " is held)");
        }
        return DirLock(fd);
#else
        (void)dir;
        return DirLock(-1);
#endif
    }
    DirLock(DirLock&& o) noexcept : fd_(std::exchange(o.fd_, -1)) {}
    DirLock& operator=(DirLock&&) = delete;
    ~DirLock() {
#ifndef _WIN32
        if (fd_ >= 0) ::close(fd_);
#endif
    }

private:
    explicit DirLock(int fd) : fd_(fd) {}
    int fd_ = -1;
};

std::atomic<uint64_t> g_lease_counter{0};

} // namespace

std::string_view publish_outcome_name(PublishOutcome o) noexcept {
    switch (o) {
    case PublishOutcome::Committed:     return "committed";
    case PublishOutcome::NoChange:      return "no_change";
    case PublishOutcome::CommitUnknown: return "commit_unknown";
    }
    return "committed";
}

// ---- Lease --------------------------------------------------------------------------------

Collection::Lease::Lease(Lease&& o) noexcept
    : fd_(std::exchange(o.fd_, -1)), path_(std::move(o.path_)), generation_(std::move(o.generation_)) {}

Collection::Lease& Collection::Lease::operator=(Lease&& o) noexcept {
    if (this != &o) {
        this->~Lease();
        fd_ = std::exchange(o.fd_, -1);
        path_ = std::move(o.path_);
        generation_ = std::move(o.generation_);
    }
    return *this;
}

Collection::Lease::~Lease() {
#ifndef _WIN32
    if (fd_ >= 0) {
        std::error_code ec;
        fs::remove(path_, ec);
        ::close(fd_);
        fd_ = -1;
    }
#endif
}

// ---- Collection ---------------------------------------------------------------------------

bool Collection::is_collection(const fs::path& dir) {
    std::error_code ec;
    return fs::is_regular_file(dir / kMarker, ec);
}

std::expected<Collection, std::string> Collection::create(const fs::path& dir) {
    std::error_code ec;
    if (fs::exists(dir, ec)) {
        if (is_collection(dir)) return std::unexpected(dir.string() + " is already a collection");
        if (!fs::is_directory(dir, ec) || !fs::is_empty(dir, ec))
            return std::unexpected(dir.string() + " exists and is not an empty directory");
    }
    fs::create_directories(dir, ec);
    if (ec) return std::unexpected("cannot create " + dir.string() + ": " + ec.message());
    for (const char* sub : {"objects", "generations", "refs", "leases", "staging"}) {
        fs::create_directories(dir / sub, ec);
        if (ec) return std::unexpected("cannot create " + (dir / sub).string() + ": " + ec.message());
    }
    const std::string marker = "{\"schema\":\"aprn.collection/1\"}\n";
    if (auto why = publish_atomically(dir / kMarker, as_span(marker), PublishMode::NoReplace))
        return std::unexpected(*why);
    return Collection(dir);
}

std::expected<Collection, std::string> Collection::open(const fs::path& dir) {
    if (!is_collection(dir)) return std::unexpected(dir.string() + " is not a collection (no " + std::string(kMarker) + ")");
    return Collection(dir);
}

std::expected<std::optional<Descriptor>, std::string> Collection::current() const {
    const auto bytes = read_file(dir_ / kCurrent);
    if (!bytes) return std::optional<Descriptor>{};
    auto d = parse_descriptor(as_string(*bytes), (dir_ / kCurrent).string());
    if (!d) return std::unexpected(d.error());
    return std::optional<Descriptor>{*d};
}

std::expected<std::optional<Descriptor>, std::string> Collection::previous() const {
    const auto bytes = read_file(dir_ / kPrevious);
    if (!bytes) return std::optional<Descriptor>{};
    auto d = parse_descriptor(as_string(*bytes), (dir_ / kPrevious).string());
    if (!d) return std::unexpected(d.error());
    return std::optional<Descriptor>{*d};
}

std::expected<Descriptor, std::string> Collection::describe(const std::string& id) const {
    auto g = read_manifest(dir_, id);
    if (!g) return std::unexpected(g.error());
    return g->descriptor;
}

std::vector<Descriptor> Collection::history() const {
    std::vector<Descriptor> out;
    const auto cur = current();
    if (!cur || !*cur) return out;
    std::string id = (*cur)->generation;
    std::set<std::string> seen;
    while (!id.empty() && seen.insert(id).second) {
        auto d = describe(id);
        if (!d) break;
        out.push_back(*d);
        id = d->predecessor;
    }
    return out;
}

std::expected<std::optional<Descriptor>, std::string> Collection::resolve(const std::string& operation) const {
    auto cur = current();
    if (!cur) return std::unexpected(cur.error());
    for (const auto& d : history())
        if (d.operation == operation) return std::optional<Descriptor>{d};
    return std::optional<Descriptor>{};
}

std::expected<PublishResult, std::string> Collection::publish(std::span<const std::byte> image,
                                                              const std::string& operation,
                                                              const std::optional<std::string>& expected_parent,
                                                              FaultPoint fault) {
    TraceSpan span(TraceStage::Publication);
    span.count("bytes", image.size());
    auto r = publish_unmetered(image, operation, expected_parent, fault);
    // Operational signal aprn_publish_total: confirmed, uncertain (the commit
    // may or may not have reached the disk), no_change (the operation was
    // already published) or rejected.
    const char* outcome = "rejected";
    if (r) {
        switch (r->outcome) {
        case PublishOutcome::Committed: outcome = "confirmed"; break;
        case PublishOutcome::CommitUnknown: outcome = "uncertain"; break;
        case PublishOutcome::NoChange: outcome = "no_change"; break;
        }
    }
    (void)metric_count("aprn_publish_total", {{"outcome", outcome}});
    span.status(outcome);
    return r;
}

std::expected<PublishResult, std::string> Collection::publish_unmetered(std::span<const std::byte> image,
                                                                        const std::string& operation,
                                                                        const std::optional<std::string>& expected_parent,
                                                                        FaultPoint fault) {
    if (operation.empty()) return std::unexpected("an operation id is required");
    // 1. The writer lock, the expected parent, a sealed image.
    auto lock = DirLock::acquire(dir_);
    if (!lock) return std::unexpected(lock.error());
    auto cur = current();
    if (!cur) return std::unexpected(cur.error() + "; resolve CURRENT before publishing");
    const std::string parent = *cur ? (*cur)->generation : std::string();
    if (expected_parent && *expected_parent != parent)
        return std::unexpected("expected parent " + (expected_parent->empty() ? std::string("(empty)") : *expected_parent) +
                               " but the collection is at " + (parent.empty() ? std::string("(empty)") : parent));
    {
        const auto v = verify(image, Level::Full);
        if (!v.ok) {
            std::string why = "the image does not verify:";
            for (const auto& d : v.diagnostics)
                if (d.kind == Diagnostic::Kind::Error) why += " " + d.message + ";";
            return std::unexpected(why);
        }
    }
    std::vector<std::byte> sealed(image.begin(), image.end());
    reseal_generation(sealed, 0);
    const std::string content = sha_hex(sealed);

    // An operation seen before: the same content is no change, other content a conflict.
    for (const auto& d : history()) {
        if (d.operation != operation) continue;
        auto g = read_manifest(dir_, d.generation);
        if (!g) return std::unexpected(g.error());
        if (g->content_sha256 != content)
            return std::unexpected("operation " + operation + " was already published as generation " + d.generation +
                                   " with different content");
        PublishResult r;
        r.outcome = PublishOutcome::NoChange;
        r.current = **cur;
        return r;
    }

    GenerationManifest g;
    g.descriptor.ordinal = *cur ? (*cur)->ordinal + 1 : 1;
    g.descriptor.predecessor = parent;
    g.descriptor.operation = operation;
    reseal_generation(sealed, g.descriptor.ordinal);
    g.file_length = sealed.size();
    g.file_sha256 = sha_hex(sealed);
    g.content_sha256 = content;
    const auto v = verify(sealed, Level::Lazy);
    const auto piece = [&](uint64_t offset, uint64_t bytes, uint64_t section) {
        return Piece{sha_hex(std::span(sealed).subspan(offset, bytes)), offset, bytes, section};
    };
    g.pieces.push_back(piece(0, kHeaderSize, kAbsent));
    g.pieces.push_back(piece(v.header.directory_offset, uint64_t{v.header.entry_count} * v.header.entry_stride, kAbsent));
    for (const auto& e : v.entries) g.pieces.push_back(piece(e.offset, e.stored_bytes, e.section_id));

    // Free space for every object not already present, with the manifest.
    PublishResult result;
    uint64_t needed = 64 * 1024;
    std::set<std::string> planned;
    for (const auto& p : g.pieces) {
        std::error_code ec;
        if (planned.insert(p.object).second && !fs::exists(dir_ / "objects" / p.object, ec)) needed += p.bytes;
    }
    {
        std::error_code ec;
        const auto space = fs::space(dir_, ec);
        if (!ec && space.available < needed)
            return std::unexpected("insufficient space in " + dir_.string() + ": " + std::to_string(needed) +
                                   " bytes needed, " + std::to_string(space.available) + " available");
    }

    // 2-3. Objects, durable under their digests.
    std::set<std::string> done;
    for (const auto& p : g.pieces) {
        if (!done.insert(p.object).second) continue;
        const fs::path target = dir_ / "objects" / p.object;
        const auto bytes = std::span(sealed).subspan(p.offset, p.bytes);
        if (const auto existing = read_file(target)) {
            if (sha_hex(*existing) == p.object) {
                ++result.objects_reused;
                continue;
            }
            if (auto why = publish_atomically(target, bytes, PublishMode::Replace)) return std::unexpected(*why);
            ++result.objects_repaired;
            continue;
        }
        if (auto why = publish_atomically(target, bytes, PublishMode::NoReplace)) return std::unexpected(*why);
        ++result.objects_written;
    }
    if (!fsync_dir(dir_ / "objects")) return std::unexpected("cannot synchronize " + (dir_ / "objects").string());
    if (fault == FaultPoint::AfterObjects) return std::unexpected("fault injected after the objects");

    // 4. The immutable manifest.
    const std::string mbytes = manifest_bytes(g);
    g.descriptor.generation = sha_hex(as_span(mbytes));
    const fs::path mpath = dir_ / "generations" / g.descriptor.generation;
    if (!fs::exists(mpath)) {
        if (auto why = publish_atomically(mpath, as_span(mbytes), PublishMode::NoReplace)) return std::unexpected(*why);
    }
    if (auto back = read_manifest(dir_, g.descriptor.generation); !back)
        return std::unexpected("the manifest did not read back: " + back.error());
    if (fault == FaultPoint::AfterManifest) return std::unexpected("fault injected after the manifest");
    if (*cur) {
        const auto old = read_file(dir_ / kCurrent);
        if (!old) return std::unexpected("CURRENT vanished during publication");
        if (auto why = publish_atomically(dir_ / kPrevious, *old, PublishMode::Replace)) return std::unexpected(*why);
    }

    // 5. CURRENT: a synchronized temporary renamed over it, then the directory.
    const std::string dbytes = descriptor_bytes(g.descriptor);
#ifndef _WIN32
    const fs::path tmp = dir_ / (std::string(kCurrent) + ".tmp." + std::to_string(::getpid()));
    {
        const int fd = ::open(tmp.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0644);
        if (fd < 0) return std::unexpected("cannot create " + tmp.string() + ": " + std::strerror(errno));
        const bool ok = ::write(fd, dbytes.data(), dbytes.size()) == static_cast<ssize_t>(dbytes.size()) &&
                        ::fsync(fd) == 0;
        ::close(fd);
        if (!ok) {
            std::error_code ec;
            fs::remove(tmp, ec);
            return std::unexpected("cannot write " + tmp.string());
        }
    }
    if (fault == FaultPoint::AfterCurrentTemp) return std::unexpected("fault injected after the temporary CURRENT");
    if (::rename(tmp.c_str(), (dir_ / kCurrent).c_str()) != 0) {
        const int err = errno;
        std::error_code ec;
        fs::remove(tmp, ec);
        return std::unexpected("cannot replace CURRENT: " + std::string(std::strerror(err)));
    }
    // 6. Only a synchronized directory acknowledges the commit.
    const bool synced = fault != FaultPoint::FinalSync && fsync_dir(dir_);
#else
    if (auto why = publish_atomically(dir_ / kCurrent, as_span(dbytes), PublishMode::Replace)) return std::unexpected(*why);
    const bool synced = fault != FaultPoint::FinalSync;
#endif
    result.outcome = synced ? PublishOutcome::Committed : PublishOutcome::CommitUnknown;
    result.current = g.descriptor;
    return result;
}

std::expected<std::vector<std::byte>, std::string> Collection::assemble(const std::string& id, Level level) const {
    auto g = read_manifest(dir_, id);
    if (!g) return std::unexpected(g.error());
    std::vector<std::byte> image(static_cast<std::size_t>(g->file_length), std::byte{0});
    for (const auto& p : g->pieces) {
        const fs::path path = dir_ / "objects" / p.object;
        const std::string what = p.section == kAbsent ? (p.offset == 0 ? std::string("header") : std::string("directory"))
                                                      : "section " + std::to_string(p.section);
        const auto bytes = read_file(path);
        if (!bytes) return std::unexpected("generation " + id + ": " + what + " object " + p.object + " is missing (" +
                                           path.string() + ")");
        if (bytes->size() != p.bytes)
            return std::unexpected("generation " + id + ": " + what + " object " + p.object + " has " +
                                   std::to_string(bytes->size()) + " bytes, expected " + std::to_string(p.bytes) +
                                   " (" + path.string() + ")");
        if (level == Level::Full && sha_hex(*bytes) != p.object)
            return std::unexpected("generation " + id + ": " + what + " object " + p.object +
                                   " does not match its digest (" + path.string() + ")");
        std::copy(bytes->begin(), bytes->end(), image.begin() + static_cast<std::ptrdiff_t>(p.offset));
    }
    if (level == Level::Full && sha_hex(image) != g->file_sha256)
        return std::unexpected("generation " + id + " does not assemble to its recorded file digest");
    const auto v = verify(image, level);
    if (!v.ok) {
        std::string why = "generation " + id + " does not verify:";
        for (const auto& d : v.diagnostics)
            if (d.kind == Diagnostic::Kind::Error) why += " " + d.message + ";";
        return std::unexpected(why);
    }
    if (v.header.generation != g->descriptor.ordinal)
        return std::unexpected("generation " + id + " holds ordinal " + std::to_string(v.header.generation) +
                               ", its manifest says " + std::to_string(g->descriptor.ordinal));
    return image;
}

std::expected<Snapshot, std::string> Collection::open_generation(const std::string& id, Level level) const {
    auto image = assemble(id, level);
    if (!image) return std::unexpected(image.error());
    return Snapshot::from_image(std::move(*image), level, (dir_ / "generations" / id).string());
}

std::expected<void, std::string> Collection::set_branch(const std::string& name, const std::string& generation) {
    if (name.empty() || name.size() > 128 || name[0] == '.' ||
        !std::all_of(name.begin(), name.end(), [](char c) {
            return std::isalnum(static_cast<unsigned char>(c)) || c == '-' || c == '_' || c == '.';
        }))
        return std::unexpected("'" + name + "' is not a branch name (letters, digits, '-', '_', '.')");
    if (auto d = describe(generation); !d) return std::unexpected(d.error());
    auto lock = DirLock::acquire(dir_);
    if (!lock) return std::unexpected(lock.error());
    const std::string body = generation + "\n";
    if (auto why = publish_atomically(dir_ / "refs" / name, as_span(body), PublishMode::Replace))
        return std::unexpected(*why);
    return {};
}

std::vector<std::pair<std::string, std::string>> Collection::branches() const {
    std::vector<std::pair<std::string, std::string>> out;
    std::error_code ec;
    for (const auto& e : fs::directory_iterator(dir_ / "refs", ec)) {
        const std::string name = e.path().filename().string();
        if (name.find(".tmp.") != std::string::npos) continue;
        if (const auto bytes = read_file(e.path())) {
            std::string id = as_string(*bytes);
            while (!id.empty() && (id.back() == '\n' || id.back() == '\r')) id.pop_back();
            out.emplace_back(name, id);
        }
    }
    std::sort(out.begin(), out.end());
    return out;
}

std::expected<Collection::Lease, std::string> Collection::lease(const std::string& generation) const {
    if (auto d = describe(generation); !d) return std::unexpected(d.error());
#ifndef _WIN32
    const fs::path p = dir_ / "leases" /
                       (generation + "." + std::to_string(::getpid()) + "." + std::to_string(g_lease_counter++));
    const int fd = ::open(p.c_str(), O_RDWR | O_CREAT | O_CLOEXEC, 0644);
    if (fd < 0) return std::unexpected("cannot create the lease " + p.string() + ": " + std::strerror(errno));
    if (::flock(fd, LOCK_SH) != 0) {
        ::close(fd);
        return std::unexpected("cannot lock the lease " + p.string());
    }
    return Lease(fd, p, generation);
#else
    return Lease(-1, {}, generation);
#endif
}

std::vector<Collection::LeaseInfo> Collection::leases() const {
    std::vector<LeaseInfo> out;
    std::error_code ec;
    for (const auto& e : fs::directory_iterator(dir_ / "leases", ec)) {
        LeaseInfo info;
        info.file = e.path().filename().string();
        // <generation>.<pid>.<counter>
        const auto dot = info.file.find('.');
        info.generation = info.file.substr(0, dot);
        if (dot != std::string::npos) {
            const auto end = info.file.find('.', dot + 1);
            try {
                info.pid = std::stoull(info.file.substr(dot + 1, end - dot - 1));
            } catch (...) {
            }
        }
#ifndef _WIN32
        const int fd = ::open(e.path().c_str(), O_RDWR | O_CLOEXEC);
        if (fd < 0) continue;
        if (::flock(fd, LOCK_EX | LOCK_NB) == 0) ::flock(fd, LOCK_UN);  // nobody holds it
        else info.held = true;
        ::close(fd);
#endif
        out.push_back(std::move(info));
    }
    std::sort(out.begin(), out.end(), [](const LeaseInfo& a, const LeaseInfo& b) { return a.file < b.file; });
    return out;
}

std::expected<GcReport, std::string> Collection::collect(std::size_t retain) {
    if (retain == 0) return std::unexpected("retain at least one generation");
    auto lock = DirLock::acquire(dir_);
    if (!lock) return std::unexpected(lock.error());
    if (auto cur = current(); !cur) return std::unexpected(cur.error() + "; resolve CURRENT before collecting");

    GcReport report;
    std::set<std::string> keep, pinned;
    const auto hist = history();
    for (std::size_t i = 0; i < hist.size() && i < retain; ++i) keep.insert(hist[i].generation);
    if (auto prev = previous(); prev && *prev) keep.insert((*prev)->generation);
    for (const auto& [name, id] : branches()) keep.insert(id);
    std::error_code ec;
#ifndef _WIN32
    for (const auto& e : fs::directory_iterator(dir_ / "leases", ec)) {
        const int fd = ::open(e.path().c_str(), O_RDWR | O_CLOEXEC);
        if (fd < 0) continue;
        if (::flock(fd, LOCK_EX | LOCK_NB) == 0) {
            // Nobody holds it: the reader is gone.
            fs::remove(e.path(), ec);
            ++report.leases_removed;
        } else {
            const std::string name = e.path().filename().string();
            const std::string id = name.substr(0, name.find('.'));
            if (!keep.contains(id)) pinned.insert(id);
            keep.insert(id);
        }
        ::close(fd);
    }
#endif
    // Objects every kept generation needs.
    std::set<std::string> referenced;
    for (const auto& id : keep) {
        auto g = read_manifest(dir_, id);
        if (!g) continue;  // a missing kept generation keeps nothing more
        for (const auto& p : g->pieces) referenced.insert(p.object);
        report.kept.push_back(id);
    }
    report.pinned.assign(pinned.begin(), pinned.end());
    for (const auto& e : fs::directory_iterator(dir_ / "generations", ec)) {
        const std::string name = e.path().filename().string();
        if (keep.contains(name)) continue;
        fs::remove(e.path(), ec);
        if (hex_name(name)) ++report.generations_removed;
        else ++report.staging_removed;
    }
    for (const auto& e : fs::directory_iterator(dir_ / "objects", ec)) {
        const std::string name = e.path().filename().string();
        if (referenced.contains(name)) continue;
        fs::remove(e.path(), ec);
        if (hex_name(name)) ++report.objects_removed;
        else ++report.staging_removed;
    }
    for (const auto& e : fs::directory_iterator(dir_ / "staging", ec)) {
        fs::remove_all(e.path(), ec);
        ++report.staging_removed;
    }
    for (const auto& e : fs::directory_iterator(dir_, ec)) {
        const std::string name = e.path().filename().string();
        if (name.rfind(std::string(kCurrent) + ".tmp.", 0) == 0 || name.rfind(std::string(kPrevious) + ".tmp.", 0) == 0) {
            fs::remove(e.path(), ec);
            ++report.staging_removed;
        }
    }
    for (const char* sub : {"generations", "objects", "staging", "leases"}) (void)fsync_dir(dir_ / sub);
    (void)fsync_dir(dir_);
    return report;
}

} // namespace apeiron::core::v2
