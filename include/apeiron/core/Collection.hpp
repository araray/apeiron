// include/apeiron/core/Collection.hpp
// ============================================================================
// Apeiron — local collection directory: publication, recovery and offline
// collection of format 2 generations (spec v1.1 Part 05 STO-03, "Two
// physical forms", "A reader can outlive a commit")
// ============================================================================
//
// A collection is a directory:
//
//   CURRENT                the visible generation: a small canonical JSON
//                          descriptor (generation id, predecessor, ordinal,
//                          operation id) with its own checksum
//   CURRENT.prev           the descriptor it replaced: a recovery point
//   objects/<sha256>       immutable content-addressed bytes
//   generations/<sha256>   immutable generation manifests (named by digest)
//   refs/<name>            named branches: a generation id
//   leases/                reader pins (one advisory-locked file each)
//   staging/               private files before publication
//   collection.lock        the single writer's lock
//
// A generation is one sealed format 2 image cut into objects: its header,
// its directory and each section. Generations that share a section share
// its object (the corpus and vectors of generation 17 and 18 in the spec's
// figure). Assembling a generation's objects gives back the sealed file
// byte for byte, so the single-file form is always one export away and
// both forms read through core::v2::Snapshot.
//
// Publication (STO-03; local Linux, same-directory atomic rename and
// durable file and directory synchronization):
//   1. Take the writer lock; recheck the expected parent; check free space
//      for the new objects.
//   2-3. Write each new object under a unique name, synchronize it and
//      publish it under its digest; an object already present is verified
//      (and rewritten if it fails). Synchronize the directory.
//   4. Write the immutable manifest naming only durable objects; verify it.
//      The previous descriptor is kept as CURRENT.prev.
//   5. Write a temporary CURRENT, synchronize it, rename it over CURRENT,
//      synchronize the directory. Success is acknowledged only then.
//   6. A failed final synchronization returns CommitUnknown: resolve()
//      settles it by operation id against the verified visible root. An
//      operation id seen before with the same content is NoChange; with
//      different content it is refused as a conflict.
// The visible generation is never inferred from file names: only CURRENT
// (or, offered read-only, CURRENT.prev) selects one.
//
// Garbage collection is offline and exclusive (writer lock): it keeps the
// current chain up to `retain` generations, CURRENT.prev, every branch and
// every generation a live reader lease pins, then removes the rest, the
// objects nothing kept references, stale leases and staging leftovers.
// A lease is live while its holder keeps the file locked; wall-clock age
// never counts as proof that a reader exited.
// ============================================================================

#pragma once

#include "apeiron/core/FormatV2.hpp"

#include <cstdint>
#include <expected>
#include <filesystem>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace apeiron::core::v2 {

/// What CURRENT (or CURRENT.prev, or a history step) names.
struct Descriptor {
    std::string generation;   ///< Manifest digest (hex)
    std::string predecessor;  ///< Empty for the first generation
    uint64_t ordinal = 0;     ///< 1 for the first generation
    std::string operation;
    bool operator==(const Descriptor&) const = default;
};

enum class PublishOutcome : uint8_t {
    Committed,      ///< Durable and visible
    NoChange,       ///< The operation was already published with this content
    CommitUnknown,  ///< Renamed, but the final directory sync failed: resolve()
};

[[nodiscard]] std::string_view publish_outcome_name(PublishOutcome o) noexcept;

/// Where a test may stop a publication, as if the process died there.
enum class FaultPoint : uint8_t {
    None,
    AfterObjects,      ///< Objects durable, no manifest
    AfterManifest,     ///< Manifest durable, CURRENT unchanged
    AfterCurrentTemp,  ///< Temporary CURRENT written, not renamed
    FinalSync,         ///< Renamed; the final directory sync "fails"
};

struct PublishResult {
    PublishOutcome outcome = PublishOutcome::Committed;
    Descriptor current;
    uint64_t objects_written = 0;
    uint64_t objects_reused = 0;
    uint64_t objects_repaired = 0;  ///< Present under the name but failed their digest
};

struct GcReport {
    std::vector<std::string> kept;     ///< Generations kept
    std::vector<std::string> pinned;   ///< Of those, kept only for a live lease
    uint64_t generations_removed = 0;
    uint64_t objects_removed = 0;
    uint64_t leases_removed = 0;       ///< Stale (unlocked) lease files
    uint64_t staging_removed = 0;
};

class Collection {
public:
    /// A reader pin on one generation: garbage collection keeps it while
    /// this object lives (an advisory lock on its lease file).
    class Lease {
    public:
        Lease(Lease&&) noexcept;
        Lease& operator=(Lease&&) noexcept;
        Lease(const Lease&) = delete;
        Lease& operator=(const Lease&) = delete;
        ~Lease();
        [[nodiscard]] const std::string& generation() const noexcept { return generation_; }

    private:
        friend class Collection;
        Lease(int fd, std::filesystem::path path, std::string generation) noexcept
            : fd_(fd), path_(std::move(path)), generation_(std::move(generation)) {}
        int fd_ = -1;
        std::filesystem::path path_;
        std::string generation_;
    };

    /// Create an empty collection in `dir` (created, or empty).
    [[nodiscard]] static std::expected<Collection, std::string> create(const std::filesystem::path& dir);
    /// Open an existing collection (no lock is taken to read).
    [[nodiscard]] static std::expected<Collection, std::string> open(const std::filesystem::path& dir);
    [[nodiscard]] static bool is_collection(const std::filesystem::path& dir);

    [[nodiscard]] const std::filesystem::path& path() const noexcept { return dir_; }

    /// The visible generation; nullopt for an empty collection; an error
    /// when CURRENT does not verify (see previous()).
    [[nodiscard]] std::expected<std::optional<Descriptor>, std::string> current() const;
    /// The recovery point: the descriptor CURRENT replaced, if any.
    [[nodiscard]] std::expected<std::optional<Descriptor>, std::string> previous() const;
    /// The descriptor of generation `id`, read from its manifest.
    [[nodiscard]] std::expected<Descriptor, std::string> describe(const std::string& id) const;
    /// CURRENT and its predecessors, newest first, as far as they exist.
    [[nodiscard]] std::vector<Descriptor> history() const;

    /// Publish a sealed format 2 image as the next generation. Its header's
    /// generation field is rewritten to the collection ordinal (and the
    /// header resealed). `expected_parent`: the generation id the caller
    /// built on ("" = the collection is empty); nullopt skips the check.
    [[nodiscard]] std::expected<PublishResult, std::string> publish(
        std::span<const std::byte> image, const std::string& operation,
        const std::optional<std::string>& expected_parent = std::nullopt, FaultPoint fault = FaultPoint::None);

    /// Settle an uncertain publication: the descriptor of the generation
    /// that carries `operation`, if it is CURRENT or in its history.
    [[nodiscard]] std::expected<std::optional<Descriptor>, std::string> resolve(const std::string& operation) const;

    /// The sealed image of generation `id`, assembled from its objects and
    /// verified at `level` (objects are digest-checked in Full).
    [[nodiscard]] std::expected<std::vector<std::byte>, std::string> assemble(const std::string& id,
                                                                            Level level = Level::Lazy) const;
    /// The generation as a snapshot (the same read interface as a file).
    [[nodiscard]] std::expected<Snapshot, std::string> open_generation(const std::string& id,
                                                                       Level level = Level::Lazy) const;

    [[nodiscard]] std::expected<void, std::string> set_branch(const std::string& name, const std::string& generation);
    [[nodiscard]] std::vector<std::pair<std::string, std::string>> branches() const;

    [[nodiscard]] std::expected<Lease, std::string> lease(const std::string& generation) const;

    /// One reader lease file, as leases() finds it.
    struct LeaseInfo {
        std::string generation;
        std::string file;              ///< The lease's file name under leases/
        std::optional<uint64_t> pid;   ///< The process that created it, from the name
        bool held = false;             ///< A live reader holds its lock; false = stale
    };
    /// The reader leases, by file name (spec recovery guide, "Pinned bytes
    /// keep growing: identify retained leases"). Probing a lease's lock
    /// changes nothing: a stale one stays until gc removes it.
    [[nodiscard]] std::vector<LeaseInfo> leases() const;

    /// Offline garbage collection (takes the writer lock). `retain` >= 1.
    [[nodiscard]] std::expected<GcReport, std::string> collect(std::size_t retain = 2);

private:
    explicit Collection(std::filesystem::path dir) : dir_(std::move(dir)) {}
    std::expected<PublishResult, std::string> publish_unmetered(std::span<const std::byte> image,
                                                                const std::string& operation,
                                                                const std::optional<std::string>& expected_parent,
                                                                FaultPoint fault);
    std::filesystem::path dir_;
};

/// Rewrite a sealed image's generation ordinal and reseal its header.
void reseal_generation(std::vector<std::byte>& image, uint64_t generation);

} // namespace apeiron::core::v2
