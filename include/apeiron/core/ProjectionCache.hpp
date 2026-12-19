// include/apeiron/core/ProjectionCache.hpp
// ============================================================================
// Apeiron — the S1 projection sidecar (spec v1.1 "Fast opening without a
// second source of truth", STO-02)
// ============================================================================
//
// A read-only open of an arena without an edge store derives its k-NN graph
// from HNSW search on first use. The sidecar keeps that disposable
// projection beside the arena (`<arena>.projection`) so the next open can
// load it instead of searching every row again. It is never authoritative:
// a missing, stale or invalid sidecar is a cache miss, and the graph is
// derived exactly as without one.
//
// Key. The sidecar holds the SHA-256 of a framed key
// ("aprn/projection-key/1") covering the sealed file digest (every byte of
// the arena file, so any write makes it stale: a mutable legacy file proves
// its identity by content, never by size or time), the projection recipe,
// the scope digest (the live rows in order), the representation model, the
// ANN build digest (index parameters as searched), the effective neighbour
// width, the tie policy and the graph codec.
//
// Codec "csr24/2" (little-endian):
//
//   magic "APRNPRJ1" · u32 codec version (2) · u32 record size (24)
//   key digest [32] · u64 N · u64 arc_count · u32 flags (bit 0 symmetric,
//   bit 1 ranked) · u32 reserved (0) · u64 offset[N+1] · arc records ·
//   SHA-256 of all above
//
// An arc record is target:u32, affinity:f32, length:f32, edge_ordinal:u32,
// rank_out:u32, rank_in:u32 (24 bytes). The ranks are the two input ranks
// of spec GRA-02: rank_out is the target's 1-based place among the source
// row's own k choices and rank_in the source's place among the target's,
// 0 when that row did not choose the other. A union arc chosen from one
// side only has one zero rank; a mutual arc has none. An unranked
// projection (flag bit 1 clear) holds zero ranks throughout. A file of the
// older codec "csr16/1" (version 1) is stale and derived again. Offsets are record ordinals with offset[0] = 0 and
// offset[N] = arc_count. Within a row the records are sorted by target with
// no repeat. An edge ordinal indexes the projection's evidence table — for a
// derived k-NN projection, the order in which the derivation inserted the
// arc, so a loaded graph lists every neighbour in the order a fresh
// derivation does — and the maximum u32 marks a missing value.
// ============================================================================

#pragma once

#include "apeiron/core/Digest.hpp"
#include "apeiron/core/Graph.hpp"

#include <cstdint>
#include <filesystem>
#include <limits>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace apeiron::core {

/// The codec name the key records.
inline constexpr std::string_view kProjectionCodec = "csr24/2";
/// An edge ordinal that names no evidence.
inline constexpr uint32_t kMissingOrdinal = std::numeric_limits<uint32_t>::max();

/// Everything a projection depends on (see the banner).
struct ProjectionKey {
    Sha256::Digest file{};            ///< Sealed file digest
    std::string recipe;               ///< How arcs are derived, versioned
    Sha256::Digest scope{};           ///< Live rows, in order
    std::optional<std::string> model; ///< Representation profile id; nullopt = undeclared
    Sha256::Digest ann{};             ///< ANN build digest (parameters as searched)
    uint32_t k = 0;                   ///< Effective neighbour width
    std::string tie_policy;           ///< How equal candidates are ordered
    std::string codec = std::string(kProjectionCodec);

    /// The framed digest of every field above.
    [[nodiscard]] Sha256::Digest digest() const;
};

/// One arc record.
struct ProjectionArc {
    uint32_t target = 0;
    float affinity = 0.0f;
    float length = 0.0f;
    uint32_t edge_ordinal = kMissingOrdinal;
    uint32_t rank_out = 0;  ///< Target's place among the source's choices; 0 = not chosen
    uint32_t rank_in = 0;   ///< Source's place among the target's choices; 0 = not chosen
};

/// A projection in compressed sparse rows.
struct CsrProjection {
    std::vector<uint64_t> offsets;     ///< N + 1 record ordinals
    std::vector<ProjectionArc> arcs;   ///< Sorted by target within a row
    bool symmetric = false;
    bool ranked = false;               ///< The arcs carry both input ranks

    [[nodiscard]] uint32_t rows() const noexcept {
        return offsets.empty() ? 0u : static_cast<uint32_t>(offsets.size() - 1);
    }
};

/// The visible arcs of one relation type of `graph`, as a projection. Edge
/// ordinals record each arc's place in the adjacency order (so
/// into_graph() restores that order); symmetric is set when every arc has a
/// mirror with the same affinity and length.
[[nodiscard]] CsrProjection projection_from_graph(const Graph& graph, EdgeType type);

/// Record both input ranks on every arc of `projection` from each row's
/// own choices (`choices[u]`: the rows u chose, best first) and mark it
/// ranked.
void rank_projection(CsrProjection& projection, const std::vector<std::vector<uint32_t>>& choices);

/// Add the projection's arcs to `graph` (which must have rows() nodes) as
/// directed relations of `type` with conductivity 1, each row in edge
/// ordinal order (target order when the ordinals are missing).
void projection_into_graph(const CsrProjection& projection, Graph& graph, EdgeType type);

/// Why `projection` is not a valid projection over `rows` nodes, or nullopt.
/// Checks the offsets (offset[0] = 0, offset[N] = arc_count, monotone), the
/// target bounds, the order within each row, finite values (non-negative
/// length), the edge ordinals (all missing in a row, or a permutation of the
/// row's record ordinals), the codec's count limits, when symmetric the
/// reverse arcs (with swapped ranks), and the ranks: all zero unless
/// ranked; when ranked, every arc chosen from at least one side and no
/// rank_out repeated within a row.
[[nodiscard]] std::optional<std::string> validate_projection(const CsrProjection& projection,
                                                             uint32_t rows);

/// What reading a sidecar found.
enum class SidecarState : uint8_t {
    Hit,      ///< Valid, and bound to the requested key
    Missing,  ///< No sidecar file
    Stale,    ///< Valid, bound to another key
    Invalid,  ///< Unreadable, truncated, corrupt or not a valid projection
};

[[nodiscard]] std::string_view sidecar_state_name(SidecarState state) noexcept;

struct SidecarRead {
    SidecarState state = SidecarState::Missing;
    std::string reason;          ///< Why it is invalid or stale
    CsrProjection projection;    ///< Filled on a hit
};

/// The sidecar path for an arena: `<arena>.projection`.
[[nodiscard]] std::filesystem::path projection_sidecar_path(const std::filesystem::path& arena);

/// Read and validate the sidecar at `path` against `key` over `rows` nodes.
/// Every byte is checked before use; nothing but a Hit carries arcs.
[[nodiscard]] SidecarRead read_projection_sidecar(const std::filesystem::path& path,
                                                  const Sha256::Digest& key, uint32_t rows);

/// Write `projection` bound to `key` at `path`, atomically: a temporary
/// file in the same directory, synced, then renamed over `path`. A
/// projection that does not validate is refused. Returns an error message,
/// or nullopt on success.
[[nodiscard]] std::optional<std::string> write_projection_sidecar(
    const std::filesystem::path& path, const Sha256::Digest& key,
    const CsrProjection& projection);

// ---- Named disposable projections (spec "aprn graph build … --projection
// union --name local"; `--graph local`) -------------------------------------------
//
// A named projection lives in `<arena>.projections/`: `<name>.csr`, the
// sidecar codec above bound to its key, and `<name>.json`, a descriptor
// (aprn.projection/1) recording the name, the recipe, the neighbour width,
// the key it was built for and the arc count. The descriptor says how to
// rebuild the projection; the key says whether the stored arcs still match
// the arena. Both are disposable: deleting the directory loses nothing.

/// How a projection's arcs follow from the k-NN search.
enum class ProjectionRecipe : uint8_t {
    Union,     ///< A relation for every pair where either row lists the other
               ///< among its k nearest (the historical derivation; symmetric)
    Mutual,    ///< Only pairs where each row lists the other (symmetric)
    Directed,  ///< Each row's own k choices, as one-way arcs
    Radius,    ///< Every pair whose analysis length is at most r (symmetric)
};

[[nodiscard]] std::string_view projection_recipe_name(ProjectionRecipe r) noexcept;
[[nodiscard]] std::optional<ProjectionRecipe> parse_projection_recipe(std::string_view name) noexcept;

/// How an arc's affinity follows from its analysis length l (spec GRA-02).
enum class ProjectionKernel : uint8_t {
    Inverse,  ///< 1/(1+l), the default analytic affinity
    Density,  ///< exp(-l^2 / max(sigma_u*sigma_v, 1e-12)), sigma from local scales
};

/// How a row's own k choices treat the row itself (spec "A stored graph
/// also has an effective recipe"): the legacy width searches k candidates
/// and drops the row, so a row usually keeps k - 1; new recipes count k
/// distinct live non-self neighbours.
enum class SelfPolicy : uint8_t {
    Window,   ///< Legacy: k is the candidate window before self filtering
    Exclude,  ///< k distinct live non-self neighbours (the search asks for k + 1)
};

[[nodiscard]] std::string_view self_policy_name(SelfPolicy p) noexcept;
[[nodiscard]] std::optional<SelfPolicy> parse_self_policy(std::string_view name) noexcept;

[[nodiscard]] std::string_view projection_kernel_name(ProjectionKernel k) noexcept;
[[nodiscard]] std::optional<ProjectionKernel> parse_projection_kernel(std::string_view name) noexcept;

/// Each row's local scale for the density kernel. `lengths[u]` holds the
/// analysis lengths of row u's own k choices. sigma_u is the largest
/// positive one, which is the kth when the row has k positive choices.
/// A row with none takes the median of the other rows' scales, and when
/// no row has one, every scale is 1.
[[nodiscard]] std::vector<double> density_scales(const std::vector<std::vector<float>>& lengths);
/// The density kernel's affinity; a zero-length duplicate has affinity 1.
[[nodiscard]] float density_affinity(float length, double sigma_u, double sigma_v) noexcept;

/// A projection name: a letter or _, then letters, digits, _ or -, at most 64.
[[nodiscard]] bool valid_projection_name(std::string_view name) noexcept;

/// `<arena>.projections`, and the two files of a named projection in it.
[[nodiscard]] std::filesystem::path named_projection_dir(const std::filesystem::path& arena);
[[nodiscard]] std::filesystem::path named_projection_csr(const std::filesystem::path& arena, std::string_view name);
[[nodiscard]] std::filesystem::path named_projection_descriptor(const std::filesystem::path& arena,
                                                                std::string_view name);

/// A local rebuild of low-quality rows (spec GRA-03): exact recall@k is
/// measured on an evenly spaced sample of at most `sample` rows (every
/// ceil(N/sample)-th row from row 0); the sampled rows below `below` and
/// their own choices are searched again with beam `ef`. The choice is part
/// of the projection's recipe.
struct ProjectionRepair {
    uint32_t ef = 0;       ///< The wider beam
    double below = 0.9;    ///< Recall a sampled row must reach
    uint32_t sample = 200; ///< Most rows measured
};

/// What a repair found and did.
struct ProjectionRepairReport {
    uint32_t sampled = 0;        ///< Rows measured against the exact neighbours
    uint32_t low_rows = 0;       ///< Of those, below the bar
    uint32_t rebuilt_rows = 0;   ///< Rows searched again (low rows and their choices)
    double recall_before = 0.0;  ///< Mean sampled recall@k before
    double recall_after = 0.0;   ///< and after the rebuild
};

/// What a k-distinct-non-self build met (spec "Building a geometric
/// layer": "Record shortages, duplicates, excluded zero vectors and
/// approximate boundary ties").
struct ProjectionAccounting {
    uint32_t rows = 0;            ///< Live rows
    uint32_t zero_vectors = 0;    ///< Rows with an all-zero vector: no choices, never chosen
    uint32_t refilled_rows = 0;   ///< Rows whose first request fell short and was widened
    uint32_t shortage_rows = 0;   ///< Rows still below k at the budget (zero vectors not counted)
    uint32_t duplicate_rows = 0;  ///< Rows keeping a zero-length (duplicate) neighbour
    uint32_t boundary_ties = 0;   ///< Rows whose k-th and next candidate share a length (approximate)
};

struct ProjectionDescriptor {
    std::string name;
    ProjectionRecipe recipe = ProjectionRecipe::Union;
    uint32_t k = 0;
    std::string key;        ///< Hex key digest the arcs were built for
    uint64_t arcs = 0;
    bool symmetric = false;
    ProjectionKernel kernel = ProjectionKernel::Inverse;  ///< Absent in older descriptors: inverse
    std::optional<ProjectionRepair> repair{};               ///< A local rebuild, when asked for
    std::optional<ProjectionRepairReport> repair_report{};  ///< Its outcome at build time
    SelfPolicy self_policy = SelfPolicy::Window;          ///< Absent in older descriptors: window
    std::optional<ProjectionAccounting> accounting{};       ///< Exclude builds: what the rows met
    std::optional<double> radius{};                         ///< The radius recipe's r
};

/// The descriptor as JSON (aprn.projection/1).
[[nodiscard]] std::string projection_descriptor_json(const ProjectionDescriptor& d);
/// Read a descriptor; nullopt (and `why`) when missing or malformed.
[[nodiscard]] std::optional<ProjectionDescriptor> read_projection_descriptor(const std::filesystem::path& path,
                                                                             std::string& why);
/// Write a descriptor atomically; an error message, or nullopt.
[[nodiscard]] std::optional<std::string> write_projection_descriptor(const std::filesystem::path& path,
                                                                     const ProjectionDescriptor& d);
/// The named projections beside an arena, by name (their descriptors).
[[nodiscard]] std::vector<std::string> named_projections(const std::filesystem::path& arena);


} // namespace apeiron::core
