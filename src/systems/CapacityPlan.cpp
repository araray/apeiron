#include "apeiron/systems/CapacityPlan.hpp"
#include "apeiron/core/EdgeStore.hpp"
#include "apeiron/core/HNSWIndex.hpp"
#include "apeiron/core/HyperArena.hpp"
#include "apeiron/core/Superblock.hpp"
#include "apeiron/core/Types.hpp"
#include "apeiron/components/Components.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
#include <memory>

namespace apeiron::systems {

namespace {

constexpr uint64_t kMiB = 1024ull * 1024ull;

// Saturating arithmetic: a plan never wraps.
uint64_t add(uint64_t a, uint64_t b) { return a > std::numeric_limits<uint64_t>::max() - b ? std::numeric_limits<uint64_t>::max() : a + b; }
uint64_t mul(uint64_t a, uint64_t b) {
    if (a == 0 || b == 0) return 0;
    return a > std::numeric_limits<uint64_t>::max() / b ? std::numeric_limits<uint64_t>::max() : a * b;
}

uint64_t arcs_of(const PlanInput& in) { return in.arcs ? in.arcs : mul(20, in.passages); }
uint64_t capacity_of(const PlanInput& in) { return in.entity_capacity ? in.entity_capacity : apeiron::kDefaultEntityCapacity; }

/// Expected upper-pool bytes per node: a node reaches level l with
/// probability M^-l and then holds a block of the counts (padded to 4)
/// and l * M neighbor slots (HNSWIndex::alloc_upper).
double upper_bytes_per_node(uint32_t M) {
    double e = 0.0;
    for (int l = 1; l <= 16; ++l) {
        const double p_exact = std::pow(static_cast<double>(M), -l) * (1.0 - 1.0 / static_cast<double>(M));
        const double block = static_cast<double>(((l + 3) & ~3)) + static_cast<double>(l) * M * 4.0;
        e += p_exact * block;
    }
    return e;
}

}  // namespace

std::vector<RegionFit> region_fits(const PlanInput& in, uint64_t size_mib) {
    std::vector<RegionFit> out;
    const uint64_t total = mul(size_mib, kMiB);
    const uint64_t cap = capacity_of(in);
    auto sb = std::make_unique<core::Superblock>();
    core::init_superblock(*sb, cap, static_cast<std::size_t>(total));
    // Entities: the bitmask advertises capacity rows; it says nothing of
    // vector room.
    out.push_back({"entities", in.passages, cap, in.passages <= cap});
    // Dense arrays: a component array is sized by entity capacity. Ingest
    // registers metadata references when documents carry metadata.
    const uint64_t dense_need = in.metadata_bytes ? add(mul(cap, sizeof(components::MetadataRef)), 64) : 0;
    out.push_back({"dense", dense_need, sb->dense_arrays_size, dense_need <= sb->dense_arrays_size});
    // Graph region: the edge store reservation (max(1 MiB, 25%)), then the
    // HNSW header, node entries (80% of what remains) and upper pool.
    const uint64_t graph = sb->graph_size;
    const uint64_t edge_cap = core::EdgeStore::default_capacity(static_cast<std::size_t>(graph));
    const bool carved = edge_cap + core::EdgeStore::kCarveFloorBytes <= graph;
    const uint64_t hnsw = carved ? graph - edge_cap : graph;
    const uint64_t usable = hnsw > sizeof(core::HNSWHeader) ? hnsw - sizeof(core::HNSWHeader) : 0;
    const uint64_t entry = sizeof(core::HNSWNodeMeta) + 2ull * in.M * sizeof(uint32_t);
    const uint64_t max_nodes = (usable * 80 / 100) / entry;
    const uint64_t node_room = mul(max_nodes, entry);
    out.push_back({"hnsw_nodes", mul(in.passages, entry), node_room, in.passages <= max_nodes});
    const uint64_t upper_room = usable > node_room ? usable - node_room : 0;
    const auto upper_need = static_cast<uint64_t>(std::ceil(upper_bytes_per_node(in.M) * static_cast<double>(in.passages)));
    out.push_back({"hnsw_upper", upper_need, upper_room, upper_need <= upper_room});
    const uint64_t edge_need = mul(arcs_of(in), 24);  // one 24-byte record per stored arc
    const uint64_t edge_room = carved ? edge_cap : 0;
    out.push_back({"edge_store", edge_need, edge_room, edge_need <= edge_room});
    // Blob heap: vectors, text, the 16-byte offset table and metadata, one
    // page short of the backup superblock at its tail.
    uint64_t blob_need = add(add(mul(mul(in.passages, in.dim), 4), in.text_bytes), add(mul(in.passages, 16), in.metadata_bytes));
    const uint64_t blob_room = sb->backup_sb_offset ? sb->backup_sb_offset - sb->blob_heap_offset : sb->blob_heap_size;
    out.push_back({"blob", blob_need, blob_room, blob_need <= blob_room});
    return out;
}

CapacityPlan plan_capacity(const PlanInput& in) {
    CapacityPlan plan;
    if (in.passages == 0) plan.error = "passages must be at least 1";
    else if (in.dim == 0) plan.error = "dim must be at least 1";
    else if (in.M < 2 || in.M > 127) plan.error = "M must be from 2 to 127 (the index's own limits)";
    else if (in.workers == 0) plan.error = "workers must be at least 1";
    // The arena's own ceilings: past them its layout arithmetic would wrap.
    else if (in.entity_capacity > core::kMaxEntityCapacity)
        plan.error = "entity capacity must be at most " + std::to_string(core::kMaxEntityCapacity);
    else if (in.size_mib && (*in.size_mib == 0 || *in.size_mib > core::kMaxArenaSizeMiB))
        plan.error = "size must be from 1 to " + std::to_string(core::kMaxArenaSizeMiB) + " MiB";
    if (!plan.error.empty()) return plan;
    const uint64_t N = in.passages, d = in.dim, M = in.M, A = arcs_of(in), W = in.workers;
    plan.estimates = {
        {"canonical float32 vectors", "4Nd", mul(mul(4, N), d)},
        {"v1 layer-zero node slots", "N(16+8M)", mul(N, add(16, mul(8, M)))},
        {"v2 passage rows plus one map", "104N", mul(104, N)},
        {"projection with A arcs", "8(N+1)+16A", add(mul(8, add(N, 1)), mul(16, A))},
        {"dense visitation arrays", "4NW", mul(mul(4, N), W)},
        {"raw text", "T", in.text_bytes},
    };
    const auto limiting = [](const std::vector<RegionFit>& f) {
        const auto it = std::max_element(f.begin(), f.end(), [](const RegionFit& a, const RegionFit& b) { return a.load() < b.load(); });
        return it == f.end() ? std::string() : it->region;
    };
    const auto all_fit = [](const std::vector<RegionFit>& f) {
        return std::all_of(f.begin(), f.end(), [](const RegionFit& r) { return r.fits; });
    };
    if (in.size_mib) {
        plan.at_size = region_fits(in, *in.size_mib);
        plan.fits = all_fit(plan.at_size);
        plan.limiting = limiting(plan.at_size);
    }
    // Smallest viable size: the entity count is fixed by capacity, not
    // size; otherwise every region grows with the file, so double to a
    // size that fits and bisect.
    if (N > capacity_of(in)) {
        plan.no_fit = std::to_string(N) + " passages exceed the entity capacity of " + std::to_string(capacity_of(in));
        return plan;
    }
    uint64_t hi = 1;
    while (!all_fit(region_fits(in, hi))) {
        if (hi >= core::kMaxArenaSizeMiB) {
            plan.no_fit = "no arena up to the " + std::to_string(core::kMaxArenaSizeMiB) + " MiB ceiling holds them";
            return plan;
        }
        hi = std::min(hi * 2, static_cast<uint64_t>(core::kMaxArenaSizeMiB));
    }
    uint64_t lo = hi / 2;  // lo does not fit (or is 0)
    while (hi - lo > 1) {
        const uint64_t mid = lo + (hi - lo) / 2;
        if (all_fit(region_fits(in, mid))) hi = mid;
        else lo = mid;
    }
    plan.smallest_mib = hi;
    plan.at_smallest = region_fits(in, hi);
    plan.limiting_at_smallest = limiting(plan.at_smallest);
    return plan;
}

}  // namespace apeiron::systems
