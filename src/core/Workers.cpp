// src/core/Workers.cpp — the engine's bounded worker budget (ARC-02)
#include "apeiron/core/Workers.hpp"

#include <algorithm>
#include <atomic>
#include <charconv>
#include <cstdlib>
#include <fstream>
#include <string>
#include <thread>

#if defined(__linux__)
#include <sched.h>
#endif

namespace apeiron::core {

namespace {

std::atomic<uint32_t> g_helpers{0};
thread_local uint32_t t_foreground = 0;

/// ceil(quota / period) from a cgroup v2 cpu.max line, or nullopt ("max").
std::optional<uint32_t> quota_cpus(const std::string& line) {
    const auto sp = line.find(' ');
    if (sp == std::string::npos) return std::nullopt;
    const std::string q = line.substr(0, sp);
    if (q == "max") return std::nullopt;
    uint64_t quota = 0, period = 0;
    if (std::from_chars(q.data(), q.data() + q.size(), quota).ec != std::errc{}) return std::nullopt;
    const std::string p = line.substr(sp + 1);
    if (std::from_chars(p.data(), p.data() + p.size(), period).ec != std::errc{} || period == 0) return std::nullopt;
    return static_cast<uint32_t>(std::max<uint64_t>(1, (quota + period - 1) / period));
}

uint32_t read_allowance() noexcept {
    uint32_t cpus = 0;
#if defined(__linux__)
    cpu_set_t set;
    CPU_ZERO(&set);
    if (sched_getaffinity(0, sizeof set, &set) == 0) cpus = static_cast<uint32_t>(CPU_COUNT(&set));
#endif
    if (cpus == 0) cpus = std::thread::hardware_concurrency();
    if (cpus == 0) cpus = 1;
#if defined(__linux__)
    try {
        // cgroup v2: "0::/path" names this process's group.
        std::ifstream cg("/proc/self/cgroup");
        std::string group;
        for (std::string l; std::getline(cg, l);)
            if (l.rfind("0::", 0) == 0) group = l.substr(3);
        for (const std::string& dir : {std::string("/sys/fs/cgroup") + group, std::string("/sys/fs/cgroup")}) {
            std::ifstream in(dir + "/cpu.max");
            std::string line;
            if (in && std::getline(in, line)) {
                if (const auto q = quota_cpus(line)) cpus = std::min(cpus, *q);
                break;
            }
        }
    } catch (...) {
    }
#endif
    return std::max(1u, cpus);
}

}  // namespace

uint32_t cpu_allowance() noexcept {
    static const uint32_t n = read_allowance();
    return n;
}

uint32_t worker_limit_for(uint32_t allowance, std::optional<std::string_view> override_value) noexcept {
    uint32_t cap = kDefaultWorkerCap;
    if (override_value) {
        uint32_t v = 0;
        const auto* b = override_value->data();
        const auto* e = b + override_value->size();
        const auto r = std::from_chars(b, e, v);
        if (r.ec == std::errc{} && r.ptr == e && v >= 1 && v <= 64) cap = v;
    }
    return std::max(1u, std::min(cap, allowance));
}

uint32_t worker_limit() noexcept {
    static const uint32_t n = [] {
        const char* env = std::getenv("APRN_WORKERS");
        return worker_limit_for(cpu_allowance(),
                                env ? std::optional<std::string_view>(env) : std::nullopt);
    }();
    return n;
}

std::vector<uint32_t> partition_by_work(std::span<const uint64_t> work, uint64_t target, uint32_t max_units) {
    std::vector<uint32_t> starts;
    const auto n = static_cast<uint32_t>(work.size());
    if (n == 0) return starts;
    target = std::max<uint64_t>(target, 1);
    max_units = std::max(max_units, 1u);
    starts.push_back(0);
    uint64_t acc = 0;
    uint32_t count = 0;
    for (uint32_t u = 0; u < n; ++u) {
        // A hub starts a block of its own; as its estimate alone reaches the
        // target, the next unit starts another.
        const bool hub = work[u] >= target;
        if (count > 0 && (hub || acc >= target || count >= max_units)) {
            starts.push_back(u);
            acc = 0;
            count = 0;
        }
        acc += work[u];
        ++count;
    }
    return starts;
}

uint32_t foreground_reserve() noexcept { return worker_limit() >= 3 ? 1u : 0u; }

ForegroundScope::ForegroundScope() noexcept { ++t_foreground; }
ForegroundScope::~ForegroundScope() { --t_foreground; }
bool in_foreground() noexcept { return t_foreground > 0; }

uint32_t helpers_in_use() noexcept { return g_helpers.load(std::memory_order_acquire); }

WorkerLease::WorkerLease(uint32_t wanted) noexcept {
    if (wanted <= 1) return;
    // Background leases leave the foreground lane's reserve free.
    const uint32_t budget = worker_limit() - 1 - (in_foreground() ? 0u : foreground_reserve());
    uint32_t used = g_helpers.load(std::memory_order_acquire);
    while (true) {
        const uint32_t free = used >= budget ? 0 : budget - used;
        const uint32_t take = std::min(wanted - 1, free);
        if (take == 0) return;
        if (g_helpers.compare_exchange_weak(used, used + take, std::memory_order_acq_rel)) {
            helpers_ = take;
            return;
        }
    }
}

WorkerLease::~WorkerLease() {
    if (helpers_) g_helpers.fetch_sub(helpers_, std::memory_order_acq_rel);
}

}  // namespace apeiron::core
