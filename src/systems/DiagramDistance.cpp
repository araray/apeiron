#include "apeiron/systems/DiagramDistance.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <queue>

namespace apeiron::systems {

namespace {

using Point = std::pair<double, double>;

/// Hopcroft-Karp: is there a perfect matching using only edges of cost <= t?
class Matcher {
public:
    Matcher(const std::vector<Point>& a, const std::vector<Point>& b) : a_(a), b_(b), n_(a.size() + b.size()) {}

    /// Side L: a's points, then b.size() diagonal slots. Side R: b's points,
    /// then a.size() diagonal slots.
    [[nodiscard]] double cost(std::size_t l, std::size_t r) const {
        const bool ld = l >= a_.size(), rd = r >= b_.size();
        if (ld && rd) return 0.0;
        if (!ld && !rd)
            return std::max(std::abs(a_[l].first - b_[r].first), std::abs(a_[l].second - b_[r].second));
        if (!ld) return r - b_.size() == l ? (a_[l].second - a_[l].first) / 2.0 : kFar;
        return l - a_.size() == r ? (b_[r].second - b_[r].first) / 2.0 : kFar;
    }

    [[nodiscard]] bool perfect(double t) {
        adj_.assign(n_, {});
        for (std::size_t l = 0; l < n_; ++l)
            for (std::size_t r = 0; r < n_; ++r)
                if (cost(l, r) <= t) adj_[l].push_back(r);
        match_l_.assign(n_, kNone);
        match_r_.assign(n_, kNone);
        std::size_t matched = 0;
        while (bfs())
            for (std::size_t l = 0; l < n_; ++l)
                if (match_l_[l] == kNone && dfs(l)) ++matched;
        return matched == n_;
    }

    static constexpr double kFar = std::numeric_limits<double>::infinity();

private:
    static constexpr std::size_t kNone = static_cast<std::size_t>(-1);

    bool bfs() {
        dist_.assign(n_, kNone);
        std::queue<std::size_t> q;
        for (std::size_t l = 0; l < n_; ++l)
            if (match_l_[l] == kNone) {
                dist_[l] = 0;
                q.push(l);
            }
        bool found = false;
        while (!q.empty()) {
            const std::size_t l = q.front();
            q.pop();
            for (const std::size_t r : adj_[l]) {
                const std::size_t next = match_r_[r];
                if (next == kNone) found = true;
                else if (dist_[next] == kNone) {
                    dist_[next] = dist_[l] + 1;
                    q.push(next);
                }
            }
        }
        return found;
    }

    bool dfs(std::size_t l) {
        for (const std::size_t r : adj_[l]) {
            const std::size_t next = match_r_[r];
            if (next == kNone || (dist_[next] == dist_[l] + 1 && dfs(next))) {
                match_l_[l] = r;
                match_r_[r] = l;
                return true;
            }
        }
        dist_[l] = kNone;
        return false;
    }

    const std::vector<Point>& a_;
    const std::vector<Point>& b_;
    std::size_t n_;
    std::vector<std::vector<std::size_t>> adj_;
    std::vector<std::size_t> match_l_, match_r_, dist_;
};

}  // namespace

std::vector<Bar> truncate_bars(const std::vector<Bar>& bars, double radius) {
    std::vector<Bar> out;
    for (auto b : bars) {
        if (b.birth > radius) continue;
        if (b.death && *b.death > radius) b.death.reset();
        out.push_back(b);
    }
    return out;
}

DiagramDistance bottleneck_distance(const std::vector<Bar>& left, const std::vector<Bar>& right,
                                    const core::OpControl& control) {
    DiagramDistance out;
    std::vector<Point> a, b;
    std::vector<double> ea, eb;
    for (const auto& bar : left) {
        if (bar.death) a.emplace_back(bar.birth, *bar.death);
        else ea.push_back(bar.birth);
    }
    for (const auto& bar : right) {
        if (bar.death) b.emplace_back(bar.birth, *bar.death);
        else eb.push_back(bar.birth);
    }
    out.finite_left = a.size();
    out.finite_right = b.size();
    out.essential_left = ea.size();
    out.essential_right = eb.size();
    if (ea.size() != eb.size()) return out;
    std::sort(ea.begin(), ea.end());
    std::sort(eb.begin(), eb.end());
    double essential = 0.0;
    for (std::size_t i = 0; i < ea.size(); ++i) essential = std::max(essential, std::abs(ea[i] - eb[i]));

    Matcher m(a, b);
    const std::size_t n = a.size() + b.size();
    std::vector<double> candidates{0.0};
    for (std::size_t l = 0; l < n; ++l)
        for (std::size_t r = 0; r < n; ++r)
            if (const double c = m.cost(l, r); std::isfinite(c)) candidates.push_back(c);
    std::sort(candidates.begin(), candidates.end());
    candidates.erase(std::unique(candidates.begin(), candidates.end()), candidates.end());
    // The smallest candidate with a perfect matching (the largest always has
    // one: every point to its own diagonal slot).
    std::size_t lo = 0, hi = candidates.size() - 1;
    while (lo < hi) {
        if (const auto why = control.check(); why != core::StopReason::None) {
            out.stopped = why;
            return out;
        }
        const std::size_t mid = (lo + hi) / 2;
        if (m.perfect(candidates[mid])) hi = mid;
        else lo = mid + 1;
    }
    out.bottleneck = std::max(essential, candidates[lo]);
    return out;
}

}  // namespace apeiron::systems
