// include/apeiron/core/Workers.hpp
//
// One bounded pool of workers for the engine (spec v1.1 ARC-02: "One
// bounded pool per engine. Initial limits are the smaller of eight workers
// and the process CPU allowance, with a one-worker floor. A single request
// cannot multiply pool size by spawning nested predictor threads. Let the
// caller participate when useful.").
//
// Every parallel section (link scoring, prediction, map-reduce, ingest)
// runs on its calling thread plus helpers it leases from one process-wide
// budget of worker_limit() - 1 helpers. A section nested inside another, or
// running beside it, gets only what is left, at worst none: it then runs on
// its caller alone. Results never depend on the number of workers (the
// sections merge by stable key or in unit order).
//
// The CPU allowance is the process's affinity mask, bounded by a cgroup v2
// cpu.max quota when one is set. APRN_WORKERS (1..64) replaces the default
// cap of 8; the allowance still bounds it.
#pragma once

#include <cstdint>
#include <optional>
#include <span>
#include <vector>
#include <string_view>

namespace apeiron::core {

inline constexpr uint32_t kDefaultWorkerCap = 8;

/// CPUs this process may use: the affinity mask, bounded by a cgroup v2
/// quota (ceil(quota / period)); at least 1. Read once.
[[nodiscard]] uint32_t cpu_allowance() noexcept;

/// The engine's worker limit for an allowance and an optional APRN_WORKERS
/// value: min(cap, allowance), at least 1, where cap is the override when it
/// is a whole number in 1..64 and 8 otherwise.
[[nodiscard]] uint32_t worker_limit_for(uint32_t allowance, std::optional<std::string_view> override_value) noexcept;

/// The engine's worker limit, the calling thread included.
[[nodiscard]] uint32_t worker_limit() noexcept;

/// Helpers leased right now, across the process.
[[nodiscard]] uint32_t helpers_in_use() noexcept;

/// The foreground lane (spec ARC-02: "Maintain a foreground lane for
/// interactive work"). With a limit of 3 or more, one helper is held back
/// from background work: a lease taken on a thread inside a ForegroundScope
/// (an interactive request: a TUI command, an IPC command from the viewer)
/// may use it; any other lease leaves it free. So a batch section running
/// beside an interactive request never takes every helper.
[[nodiscard]] uint32_t foreground_reserve() noexcept;

/// Marks the calling thread as interactive while it lives (nestable).
class ForegroundScope {
public:
    ForegroundScope() noexcept;
    ~ForegroundScope();
    ForegroundScope(const ForegroundScope&) = delete;
    ForegroundScope& operator=(const ForegroundScope&) = delete;
};

/// Whether the calling thread is inside a ForegroundScope.
[[nodiscard]] bool in_foreground() noexcept;

/// Cut units into blocks by their estimated work (spec ARC-02: "Partition by
/// estimated wedge or path counts at hubs"). Returns the first unit of each
/// block, ascending, starting at 0. A block closes when its estimate reaches
/// `target` or it holds `max_units`; a unit whose estimate alone reaches the
/// target (a hub) is a block of its own, so one hub cannot hold a long run
/// of light units behind it. Every block holds at least one unit.
[[nodiscard]] std::vector<uint32_t> partition_by_work(std::span<const uint64_t> work, uint64_t target,
                                                      uint32_t max_units);

/// A lease of helper threads for one parallel section. The calling thread
/// always works, so threads() is at least 1 and at most `wanted`; helpers
/// return to the budget when the lease ends.
class WorkerLease {
public:
    explicit WorkerLease(uint32_t wanted) noexcept;
    ~WorkerLease();
    WorkerLease(const WorkerLease&) = delete;
    WorkerLease& operator=(const WorkerLease&) = delete;

    [[nodiscard]] uint32_t threads() const noexcept { return 1 + helpers_; }
    [[nodiscard]] uint32_t helpers() const noexcept { return helpers_; }

private:
    uint32_t helpers_ = 0;
};

}  // namespace apeiron::core
