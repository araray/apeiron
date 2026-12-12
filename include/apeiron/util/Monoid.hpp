// include/apeiron/util/Monoid.hpp
// ============================================================================
// Apeiron — Monoidal Aggregation Primitives (T2-19)
// ============================================================================
//
// The v1r0 mathematical-foundation spec (§2.1.2 "Monoidal Metadata
// Aggregation") asks for the two data-combination patterns that recur
// across the engine — merging result lists and composing filter
// predicates — to be typed as *monoids*: a value set with an
// associative binary operation and an identity element. Associativity
// is what makes a computation reshapeable: partial values computed on
// any partition recombine in a balanced tree to the same outcome,
// so parallel paths can split work without order-dependent bugs.
//
//   - ListMergeMonoid<T>: the free monoid on T. combine is ORDERED
//     concatenation, identity the empty list. Not commutative — combine
//     order is preserved, which is what lets the parallel reduction
//     below stay byte-identical to the sequential fold.
//   - FilterMonoid<X>: predicates over X under logical AND. Commutative
//     up to short-circuit order; identity accepts every element.
//
// parallel_reduce() is the consumption seam: it computes one partial
// value per unit in parallel (work-stealing, mirroring Ingest.cpp's
// run_units convention), then recombines the partials with a balanced
// ADJACENT-PAIR combine tree that preserves unit order. For a lawful
// monoid the result equals the sequential left fold for every thread
// count, which is the property the parallel scans rely on to emit
// exactly the sequential output.
//
// Header-only; depends on the standard library only.
//
// ============================================================================

#pragma once

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <functional>
#include <iterator>
#include <thread>
#include <utility>
#include <vector>

namespace apeiron::util {

/// The free monoid on `T`: ordered list concatenation.
template <typename T>
struct ListMergeMonoid {
    using Value = std::vector<T>;

    [[nodiscard]] static Value identity() { return {}; }

    /// Ordered concatenation: `a`'s elements keep position, `b`'s follow.
    [[nodiscard]] static Value combine(Value a, Value b) {
        a.insert(a.end(), std::make_move_iterator(b.begin()),
                 std::make_move_iterator(b.end()));
        return a;
    }
};

/// Predicates over `X` under logical AND — a commutative monoid whose
/// identity accepts every element.
template <typename X>
struct FilterMonoid {
    using Value = std::function<bool(const X&)>;

    [[nodiscard]] static Value identity() { return [](const X&) { return true; }; }

    /// `x` passes the combined filter iff it passes both operands.
    [[nodiscard]] static Value combine(Value a, Value b) {
        return [a = std::move(a), b = std::move(b)](const X& x) {
            return a(x) && b(x);
        };
    }
};

namespace monoid_detail {

/// Thread cap for parallel_reduce, mirroring the ingest convention.
constexpr uint32_t kMaxReduceThreads = 16;

/// Clamp a requested worker-thread count: 0/1 stay sequential, anything
/// larger is capped by hardware concurrency (16 at most). Returns 1 when
/// hardware_concurrency() is unknown.
inline uint32_t effective_threads(uint32_t requested) {
    if (requested <= 1) return 1;
    const unsigned hw = std::thread::hardware_concurrency();
    const uint32_t cap =
        hw == 0 ? 1u : std::min(kMaxReduceThreads, static_cast<uint32_t>(hw));
    return std::min(requested, std::max(1u, cap));
}

}  // namespace monoid_detail

/// Monoidal map-reduce over `units` chunks.
///
/// `make_part(u)` produces the partial `Monoid::Value` for unit `u` and
/// must be safe to call concurrently. Partials are computed on `threads`
/// workers (work-stealing; the calling thread participates; `threads <= 1`
/// or `units < 2` runs fully sequentially), then recombined by an
/// adjacent-pair combine tree that keeps unit order — for any lawful
/// monoid the result equals the sequential fold, at every thread count.
template <typename Monoid, typename PartFn>
[[nodiscard]] typename Monoid::Value parallel_reduce(uint32_t threads,
                                                    uint32_t units,
                                                    PartFn&& make_part) {
    using Value = typename Monoid::Value;

    if (units == 0) return Monoid::identity();

    std::vector<Value> parts(static_cast<std::size_t>(units));
    const uint32_t t = monoid_detail::effective_threads(threads);
    if (t <= 1 || units < 2) {
        for (uint32_t u = 0; u < units; ++u) parts[u] = make_part(u);
    } else {
        std::atomic<uint32_t> next{0};
        auto worker = [&]() {
            for (;;) {
                const uint32_t u = next.fetch_add(1, std::memory_order_relaxed);
                if (u >= units) break;
                parts[u] = make_part(u);
            }
        };
        std::vector<std::thread> pool;
        pool.reserve(t - 1);
        for (uint32_t w = 1; w < t; ++w) pool.emplace_back(worker);
        worker();
        for (auto& th : pool) th.join();
    }

    // Order-preserving balanced tree: combine adjacent pairs level by level
    // (associativity licenses the grouping; adjacency keeps the order).
    std::size_t width = parts.size();
    while (width > 1) {
        std::size_t out = 0;
        for (std::size_t i = 0; i < width; i += 2) {
            if (i + 1 < width) {
                parts[out++] = Monoid::combine(std::move(parts[i]),
                                             std::move(parts[i + 1]));
            } else {
                parts[out++] = std::move(parts[i]);
            }
        }
        width = out;
    }
    return std::move(parts[0]);
}

}  // namespace apeiron::util
