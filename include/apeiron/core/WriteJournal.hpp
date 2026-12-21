// include/apeiron/core/WriteJournal.hpp
// ============================================================================
// Rollback journal for in-place arena writes (spec v1.1 ING-01, STO-01, T16)
// ============================================================================
//
// A v1 arena is one mapped file that a session writes in place: LOAD and
// INSERT append rows to the blob heap (append-only, bounded by the
// superblock's blob_heap_used) and rewrite metadata in place — the
// superblock and its backup page, the entity bitmask, the component
// registry and dense arrays, the HNSW header, node slots and upper pool,
// and the edge store. Dirty mapped pages can reach the disk at any moment,
// so a crash mid-write could leave a file that matches neither the old nor
// the new state.
//
// The journal makes such a write all-or-nothing. Before the first in-place
// change it saves the current bytes of every range the write may change,
// and the length of each append-only companion file, to `<arena>.journal`,
// made durable (file and directory synced). The operation then runs as
// before. Committing flushes the arena and only then removes the journal:
// the removal is the commit point. A journal that is still present at the
// next writable open belongs to a write that was never acknowledged, and
// is rolled back: the saved ranges are written back, the companions are
// truncated to their recorded lengths, and the journal is removed.
//
// A journal that ends before its trailer was never complete, so the write
// it announced had not started: it is discarded. A complete journal whose
// digest does not match is refused, never guessed at. A read-only open
// refuses an arena with a pending journal unless a writer holds the lock
// (that writer's journal is live).

#pragma once

#include "apeiron/core/WriterLock.hpp"

#include <cstdint>
#include <expected>
#include <filesystem>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace apeiron::core {

class HyperArena;

/// What recovery found and did at open.
struct JournalRecovery {
    enum class Action { None, RolledBack, DiscardedIncomplete };
    Action action = Action::None;
    std::string operation;           ///< The interrupted operation (RolledBack)
    uint64_t bytes_restored = 0;     ///< Arena bytes written back
    std::size_t companions_truncated = 0;
};

class WriteJournal {
public:
    /// `<arena>.journal`.
    [[nodiscard]] static std::filesystem::path path_for(const std::filesystem::path& arena);

    /// The companion files a write can append to, as suffixes of the arena
    /// path: lineage, provenance log, assertion ledger, proposal store.
    [[nodiscard]] static const std::vector<std::string>& companion_suffixes();

    /// Flush the arena, then save the ranges a write may change and the
    /// companions' lengths, durably. Refuses when a journal already exists
    /// (it must be recovered first), the arena is read-only, or a reader
    /// has it open (ReaderLock): until the commit no reader is admitted.
    [[nodiscard]] static std::expected<WriteJournal, std::string> begin(
        HyperArena& arena, const std::filesystem::path& arena_path, std::string_view operation);

    WriteJournal(WriteJournal&& other) noexcept;
    WriteJournal& operator=(WriteJournal&& other) noexcept;
    WriteJournal(const WriteJournal&) = delete;
    WriteJournal& operator=(const WriteJournal&) = delete;
    /// A journal neither committed nor rolled back stays on disk, exactly
    /// as after a crash: the next writable open rolls it back.
    ~WriteJournal();

    /// Flush the arena durably, then remove the journal (the commit point).
    [[nodiscard]] std::expected<void, std::string> commit(HyperArena& arena);

    /// Write the saved ranges back into the live mapping, flush, truncate
    /// the companions and remove the journal. The caller's in-memory state
    /// must be rewound separately (or the arena reopened).
    [[nodiscard]] std::expected<void, std::string> rollback(HyperArena& arena);

    /// Bytes of arena state the journal holds.
    [[nodiscard]] uint64_t saved_bytes() const noexcept { return saved_bytes_; }

    /// Test seam: called with "journal" once the journal is durable and
    /// with "flushed" after commit's arena flush, before the journal is
    /// removed; ArenaSession adds "pipeline" (the run wrote the arena) and
    /// "adopted" (the session re-indexed and persisted edges). A test sets
    /// it to simulate a crash at that boundary (spec T16).
    static void (*crash_hook)(std::string_view boundary);

private:
    WriteJournal() = default;

    struct Range {
        uint64_t offset = 0;
        std::vector<std::byte> bytes;
    };
    struct Companion {
        std::string suffix;
        bool existed = false;
        uint64_t length = 0;
    };

    std::filesystem::path arena_path_;
    std::filesystem::path journal_path_;
    std::vector<Range> ranges_;
    std::vector<Companion> companions_;
    uint64_t saved_bytes_ = 0;
    bool open_ = false;  ///< On disk and unresolved
    /// Readers are excluded from begin() until the commit or the rollback
    /// (review 6ae6cee, finding 2.2); a crash releases the lock and leaves
    /// the journal, which readers refuse.
    std::optional<ReaderLock> readers_;

    friend std::expected<JournalRecovery, std::string> recover_write_journal(
        const std::filesystem::path& arena_path);
};

/// Writable opens: roll back a pending journal (or discard an incomplete
/// one) before the arena is mapped. The caller holds the writer lock.
[[nodiscard]] std::expected<JournalRecovery, std::string> recover_write_journal(
    const std::filesystem::path& arena_path);

/// Whether `<arena>.journal` exists.
[[nodiscard]] bool write_journal_pending(const std::filesystem::path& arena_path);

/// Whether another open file description holds the arena's writer lock
/// (probed without creating the lock file).
[[nodiscard]] bool writer_lock_held(const std::filesystem::path& arena_path);

}  // namespace apeiron::core
