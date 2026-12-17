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
