// bindings/python/src/nanobind_module.cpp
// ============================================================================
// Apeiron — nanobind extension module (`apeiron_native._native`)
// ============================================================================
//
// Tier-2 Python bindings: compiled classes over the C++ engine (libapeiron.so),
// beside the pure-ctypes layer that lives in apeiron_native.ctypes_api.
// Exported classes:
//
//   HyperArena      arena open (read-only/writable), entity allocate/destroy,
//                   blob append/read, superblock metadata, zero-copy views,
//                   Embed2D coordinate write/read + zero-copy views (T2-18)
//   EntityManager  allocate / destroy / is_alive / count / capacity
//   ComponentRegistry  register / find / meta / names
//   HNSWIndex       insert / search / node metadata (attach or standalone)
//   Graph            adjacency with typed edges (string edge-type names)
//   Executor         CQL run() returning structured QueryResult rows
//   QueryResult      success / message / format / format_json / rows
//   SchemaDiscoverer  analyze() → SchemaMapping (raise on failure)
//   SchemaMapping    inferred schema + emit_toml()
//   ArenaSession     facade: open(path) wires arena+HNSW+graph+executor
//                   context, CQL run(), layout-aware zero-copy vector views,
//                   Python embedding callback through Options::embed_fn
//
// Design notes (vNext, T2-13):
//   - Move-only engine types (HyperArena, HNSWIndex, ArenaSession) sit in
//     small C++ wrapper structs so nanobind factories can return them by
//     value and per-instance Python state (embedding callbacks, layout
//     caches) has a home. Lifetimes are pinned with nb::keep_alive
//     (verified against nanobind's keep_alive_py: the *patient* is
//     strong-referenced and kept alive as long as the *nurse* lives;
//     index 0 denotes the return value, index >= 1 the vectorcall args
//     where args[0] is `self` for methods and constructors, so
//     keep_alive<1, 2> on __init__(arena, ...) pins the arena, and
//     keep_alive<0, 1> on view-returning methods pins `self`).
//   - ndarray views name an owner object (the bound PyArena/PySession
//     wrapper) in their DLPack capsule. An owner-less ndarray falls
//     into nanobind's automatic export policy, which routes through
//     numpy.copy — a silent per-call copy that breaks zero-copy. With
//     the owner set, numpy wraps the mmap pointer itself and holds the
//     owner as the array's base, so the mapping outlives the view.
//   - Writable views: blob_read() only hands out const spans, but the
//     mapping is writable whenever read_only() is false, so the binding
//     const_casts after that check. This is the only sanctioned mutation
//     route for the zero-copy proof (mutate via NumPy, observe via the
//     engine, persist via flush).
//   - Python get_vector callbacks for HNSWIndex must return pointers that
//     stay valid across the whole insert()/search() call (compute_distance
//     re-enters the callback while the caller's pointer is still live), so
//     results are copied once per entity into EmbedBridge::cache — the
//     arena formula path needs no such bridge (mmap storage is stable and
//     per-entity addressed).
//   - Vector layouts (Ingest.cpp step 4c): entity-indexed arenas satisfy
//     vector_base_offset + E * vec_bytes for the last ingested window of
//     entities (the base is shifted by first_id); slot-indexed arenas
//     (recycled ids) keep the raw block base and key rows by chunk slot.
//     Slot(eid) is recovered from the HNSW node list: nodes are appended
//     in chunk order, so the last text_offset_count nodes are the last
//     ingest's chunks. Detection = "last-window node entities are
//     step-1 ascending" ⇒ entity-indexed, else slot-indexed.
//   - Both vector layouts get zero-copy ndarray views; the layout-B path
//     also powers ArenaSession.vector_view, which is strictly better than
//     the engine's own entity-formula ArenaSession::get_vector (that
//     one predates layout B and misreads such arenas — documented
//     limitation, see bindings/python/README.md).
//   - The Python embedding callback (ArenaSession.open(embed=...) /
//     Executor(embed=...) acquires the GIL around every call into
//     Python (a no-op when already held); exceptions propagate, a None /
//     short result is a graceful "no embedding" miss.
//
// vNext — New file (T2-13).
// ============================================================================

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/string_view.h>
#include <nanobind/stl/vector.h>

#include "apeiron/ArenaSession.hpp"
#include "apeiron/bindings/apeiron_c.h"
#include "apeiron/bindings/apeiron_v2.h"
#include "apeiron/core/ComponentRegistry.hpp"
#include "apeiron/core/Graph.hpp"
#include "apeiron/core/HNSWIndex.hpp"
#include "apeiron/core/HyperArena.hpp"
#include "apeiron/core/Types.hpp"
#include "apeiron/query/Executor.hpp"
#include "apeiron/systems/LinkScores.hpp"
#include "apeiron/systems/Proposals.hpp"
#include "apeiron/systems/SchemaDiscoverer.hpp"
#include "apeiron/util/Json.hpp"

#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <variant>
#include <vector>

namespace nb = nanobind;
using namespace nb::literals;

namespace {

namespace ac = apeiron::core;
namespace aq = apeiron::query;
namespace asys = apeiron::systems;
using apeiron::ArenaSession;
using apeiron::EntityId;

// ---------------------------------------------------------------------------
// ndarray aliases (zero-copy views over the arena mmap)
// ---------------------------------------------------------------------------

using BytesView = nb::ndarray<uint8_t, nb::numpy, nb::ndim<1>, nb::c_contig>;
using BytesViewRO = nb::ndarray<const uint8_t, nb::numpy, nb::ndim<1>, nb::c_contig>;
using FloatsView = nb::ndarray<float, nb::numpy, nb::ndim<1>, nb::c_contig>;
using FloatsViewRO = nb::ndarray<const float, nb::numpy, nb::ndim<1>, nb::c_contig>;
using BlockView = nb::ndarray<float, nb::numpy, nb::ndim<2>, nb::c_contig>;
using BlockViewRO = nb::ndarray<const float, nb::numpy, nb::ndim<2>, nb::c_contig>;
using Embed2DBlock = nb::ndarray<float, nb::numpy, nb::ndim<2>, nb::c_contig>;
using Embed2DBlockRO = nb::ndarray<const float, nb::numpy, nb::ndim<2>, nb::c_contig>;

// ---------------------------------------------------------------------------
// Small helpers
// ---------------------------------------------------------------------------

[[nodiscard]] std::string edge_type_name(ac::EdgeType t) {
    return apeiron::util::edge_type_name(static_cast<uint8_t>(t));
}

[[nodiscard]] ac::EdgeType edge_type_from_name(std::string_view name) {
    if (name == "original")     return ac::EdgeType::Original;
    if (name == "hnsw")         return ac::EdgeType::HNSW;
    if (name == "hallucinated")  return ac::EdgeType::Hallucinated;
    if (name == "physarum")     return ac::EdgeType::Physarum;
    if (name == "manual")       return ac::EdgeType::Manual;
    throw std::runtime_error(
        "unknown edge type '" + std::string(name) +
        "' (expected original|hnsw|hallucinated|physarum|manual)");
}

// ---------------------------------------------------------------------------
// Python-sequence → float plumbing shared by the embedding bridges
// ---------------------------------------------------------------------------

/// Copy a Python sequence into `out`; throws on a length mismatch.
void fill_span_from_sequence(nb::handle seq, std::span<float> out,
                             const char* what) {
    std::size_t n = nb::len(seq);
    if (n != out.size()) {
        throw std::invalid_argument(
            std::string(what) + " returned " + std::to_string(n) +
            " values, expected " + std::to_string(out.size()));
    }
    for (std::size_t i = 0; i < n; ++i) {
        out[i] = nb::cast<float>(nb::object(seq[i]));
    }
}

// ---------------------------------------------------------------------------
// Wrapper structs (move-only engine types + per-instance Python state)
// ---------------------------------------------------------------------------

/// Bound wrapper around a HyperArena. Owns the arena when constructed
/// directly; borrows it (session-pinned via keep_alive) from ArenaSession.
/// The vector dimension a call reads: `hint`, or the arena's own when 0,
/// checked by HyperArena::vector_dim_problem. Another dimension read
/// neighbouring vectors as one; 2^32 - 1 sized a view far past the heap.
[[nodiscard]] uint32_t resolve_vector_dim(const ac::HyperArena& a, uint32_t hint) {
    const uint32_t d = hint > 0 ? hint : a.superblock().embedding_dim;
    if (d == 0) {
        throw std::runtime_error("arena has no embedding dimension — pass dim= explicitly");
    }
    if (const auto why = a.vector_dim_problem(d); !why.empty()) throw std::invalid_argument(why);
    return d;
}

struct PyArena {
    std::unique_ptr<ac::HyperArena> owned;
    ac::HyperArena* ptr = nullptr;

    PyArena() = default;
    PyArena(PyArena&&) noexcept = default;
    PyArena& operator=(PyArena&&) noexcept = default;
    ~PyArena() = default;

    [[nodiscard]] ac::HyperArena& get() const {
        if (!ptr) throw std::runtime_error("arena is closed/uninitialised");
        return *ptr;
    }
};

/// Embedding callback state for HNSWIndex(get_vector=...). Heap-allocated so
/// the lambda captured inside HNSWIndex keeps a stable address across
/// PyHnsw moves (nanobind factories move the wrapper into place).
struct EmbedBridge {
    nb::object fn;
    uint32_t dim = 0;
    // Pointer-stability cache (HNSW re-enters get_vector during a single
    // insert/search, so results may not share one scratch buffer).
    std::unordered_map<EntityId, std::vector<float>> cache;

    /// nullptr = "no vector for this entity" (HNSW treats it as a
    /// maximal distance and skips the node). Exceptions propagate.
    [[nodiscard]] const float* get(EntityId eid) {
        auto it = cache.find(eid);
        if (it != cache.end()) return it->second.data();
        nb::gil_scoped_acquire guard;
        nb::object res = fn(nb::int_(eid));
        if (res.is_none()) return nullptr;
        std::vector<float> v;
        v.reserve(dim);
        const std::size_t n = nb::len(res);
        if (n != dim) {
            throw std::invalid_argument(
                "get_vector callback returned " + std::to_string(n) +
                " floats for entity " + std::to_string(eid) +
                ", expected " + std::to_string(dim));
        }
        for (std::size_t i = 0; i < n; ++i) {
            v.push_back(nb::cast<float>(nb::object(res[i])));
        }
        auto ins = cache.emplace(eid, std::move(v)).first;
        return ins->second.data();
    }
};

/// Bound wrapper around an HNSWIndex (owned standalone, or borrowed from an
/// ArenaSession). `bridge` must be declared before `owned`: the index's
/// captured std::function dies with the index, so the raw EmbedBridge*
/// it captured is never used after free.
struct PyHnsw {
    std::shared_ptr<EmbedBridge> bridge;
    std::unique_ptr<ac::HNSWIndex> owned;
    ac::HNSWIndex* ptr = nullptr;
    /// The arena's entity capacity: insert refuses ids at or past it.
    uint64_t entity_capacity = UINT64_MAX;

    /// `node` when it is one of the index's nodes; IndexError otherwise
    /// (the accessors read node metadata unchecked: SIGSEGV past the end).
    [[nodiscard]] uint32_t node(uint32_t n) const {
        if (n >= get().node_count()) {
            throw std::out_of_range("node " + std::to_string(n) + " is past the index's " +
                                    std::to_string(get().node_count()) + " nodes");
        }
        return n;
    }

    PyHnsw() = default;
    PyHnsw(PyHnsw&&) noexcept = default;
    PyHnsw& operator=(PyHnsw&&) noexcept = default;
    ~PyHnsw() = default;

    [[nodiscard]] ac::HNSWIndex& get() const {
        if (!ptr) throw std::runtime_error("HNSW index is closed/uninitialised");
        return *ptr;
    }
};

/// Bound facade over ArenaSession (move-only) with the lazy Executor and the
/// vector-layout cache. Layout codes: 0 = entity-indexed, 1 = slot-indexed,
/// -1 = not yet detected.
struct PySession {
    std::unique_ptr<ArenaSession> session;
    std::optional<aq::Executor> exec;

    int layout = -1;
    uint32_t layout_probe_nodes = 0;
    uint32_t window_start = 0;
    std::unordered_map<EntityId, uint32_t> slot_of;

    PySession() = default;
    PySession(PySession&&) noexcept = default;
    PySession& operator=(PySession&&) noexcept = default;
    ~PySession() = default;

    [[nodiscard]] ArenaSession& get() const {
        if (!session) throw std::runtime_error("session is closed");
        return *session;
    }

    /// Number of vectors in the current (last-ingested) block.
    [[nodiscard]] uint32_t block_rows() const {
        auto& s = get();
        const auto toc = s.arena().superblock().text_offset_count;
        return toc > 0 ? static_cast<uint32_t>(toc) : s.node_count();
    }

    /// First node of the last-ingest window in the HNSW node list.
    [[nodiscard]] uint32_t window_base() const {
        auto& s = get();
        const uint32_t rows = block_rows();
        const uint32_t nc = s.hnsw().node_count();
        return rows <= nc ? nc - rows : 0u;
    }

    /// Detect the vector layout (cached; recomputed when node_count moves).
    void ensure_layout() {
        auto& s = get();
        auto& h = s.hnsw();
        const uint32_t nc = h.node_count();
        if (layout >= 0 && layout_probe_nodes == nc) return;

        const uint32_t w = window_base();
        bool contiguous = true;
        for (uint32_t j = w + 1; j < nc; ++j) {
            if (h.node_entity(j) != h.node_entity(j - 1) + 1) {
                contiguous = false;
                break;
            }
        }
        layout = contiguous ? 0 : 1;
        layout_probe_nodes = nc;
        window_start = w;
        slot_of.clear();
        if (layout == 1) {
            slot_of.reserve(static_cast<std::size_t>(nc - w));
            for (uint32_t j = w; j < nc; ++j) {
                slot_of.emplace(h.node_entity(j), j - w);
            }
        }
    }

    /// Blob-heap byte offset of a live entity's vector (layout-aware).
    [[nodiscard]] uint64_t vector_offset(EntityId eid, uint32_t dim) {
        ensure_layout();
        auto& s = get();
        const uint64_t vb =
            static_cast<uint64_t>(dim) * sizeof(float);
        const uint64_t base = s.arena().superblock().vector_base_offset;
        if (layout == 0) {
            // Checked: base + eid * vb wrapped for ids near 2^59.
            const auto off = s.arena().vector_offset(eid, dim);
            if (!off) throw std::runtime_error("no vector for entity " + std::to_string(eid));
            return *off;
        }
        // Slot-indexed: only last-ingest entities have a vector in the
        // current block; anything else is an error, never a misread.
        auto it = slot_of.find(eid);
        if (it == slot_of.end()) {
            throw std::runtime_error(
                "entity " + std::to_string(eid) +
                " has no vector in the current block "
                "(slot-indexed arena)");
        }
        return base + static_cast<uint64_t>(it->second) * vb;
    }

    /// Resolve an embedding dimension for view purposes.
    [[nodiscard]] uint32_t resolve_dim(uint32_t hint) const {
        const uint32_t d = hint > 0 ? hint : get().embed_dim();
        if (d == 0) {
            throw std::runtime_error(
                "arena has no embedding dimension — pass dim= explicitly");
        }
        return resolve_vector_dim(get().arena(), d);
    }
};

// ---------------------------------------------------------------------------
// Zero-copy view constructors (ro/rw selected by the mapping mode)
// ---------------------------------------------------------------------------

// Each view names an owner object (the bound PyArena/PySession wrapper)
// in the DLPack capsule.  An owner-less ndarray hits nanobind's
// automatic export policy, which routes through numpy.copy — a silent
// per-call copy that breaks zero-copy.  With the owner set, numpy wraps
// the mmap pointer itself and holds the owner as the array's base.
[[nodiscard]] nb::object bytes_view(ac::HyperArena& a, uint64_t offset,
                                uint32_t length, nb::object owner) {
    auto data = a.blob_read(offset, length);
    if (data.empty()) {
        throw std::runtime_error(
            "blob read out of bounds: offset=" + std::to_string(offset) +
            " length=" + std::to_string(length) +
            " heap_used=" +
            std::to_string(a.superblock().blob_heap_used));
    }
    if (a.read_only()) {
        return BytesViewRO(data.data(), {static_cast<std::size_t>(length)},
                           owner)
            .cast();
    }
    // The mapping is writable (checked above); const_cast is the only
    // mutable route to the blob heap through the engine's const API.
    auto* raw = const_cast<std::byte*>(data.data());
    return BytesView(raw, {static_cast<std::size_t>(length)}, owner).cast();
}

[[nodiscard]] nb::object floats_view(ac::HyperArena& a,
                                 const float* data, std::size_t count,
                                 nb::object owner) {
    if (a.read_only()) {
        return FloatsViewRO(data, {count}, owner).cast();
    }
    return FloatsView(const_cast<float*>(data), {count}, owner).cast();
}

[[nodiscard]] nb::object block_view(ac::HyperArena& a, uint64_t offset,
                                 std::size_t rows, uint32_t dim,
                                 nb::object owner) {
    // rows * dim * 4 was cast to uint32_t: a large count truncated to a
    // small read that passed, and the view then spanned rows * dim floats
    // past the mapping (SIGSEGV).
    if (dim == 0 || rows > UINT32_MAX / (static_cast<uint64_t>(dim) * sizeof(float))) {
        throw std::invalid_argument("vector block of " + std::to_string(rows) + " rows of " + std::to_string(dim) +
                                    " floats is larger than a blob read (4 GiB)");
    }
    auto data = a.blob_read(offset,
                           static_cast<uint32_t>(rows * dim * sizeof(float)));
    if (data.empty()) {
        throw std::runtime_error(
            "vector block out of bounds: offset=" + std::to_string(offset) +
            " rows=" + std::to_string(rows) +
            " dim=" + std::to_string(dim));
    }
    auto* raw = reinterpret_cast<const float*>(data.data());
    if (a.read_only()) {
        return BlockViewRO(raw, {rows, static_cast<std::size_t>(dim)},
                           owner)
            .cast();
    }
    return BlockView(const_cast<float*>(raw),
                    {rows, static_cast<std::size_t>(dim)}, owner)
        .cast();
}

// Embed2D views (T2-18): the component column lives in the dense-arrays
// region (not the blob heap), so these take pointers straight from the
// registry. Same owner discipline as the blob views above: the ndarray
// names the bound wrapper in its DLPack capsule, keeping the mapping
// alive; writable iff the arena mapping is writable.
[[nodiscard]] nb::object embed2d_point_view(
    ac::HyperArena& a, apeiron::components::Embed2DComponent* coords,
    nb::object owner) {
    auto* raw = reinterpret_cast<float*>(coords);
    if (a.read_only()) {
        return FloatsViewRO(raw, {std::size_t{2}}, owner).cast();
    }
    return FloatsView(raw, {std::size_t{2}}, owner).cast();
}

[[nodiscard]] nb::object embed2d_array_view(
    ac::HyperArena& a, apeiron::components::Embed2DComponent* base,
    std::size_t rows, nb::object owner) {
    auto* raw = reinterpret_cast<float*>(base);
    if (a.read_only()) {
        return Embed2DBlockRO(raw, {rows, std::size_t{2}}, owner).cast();
    }
    return Embed2DBlock(raw, {rows, std::size_t{2}}, owner).cast();
}

// ---------------------------------------------------------------------------
// ExecutorContext helpers (graph-only mode: node id == entity id)
// ---------------------------------------------------------------------------

[[nodiscard]] const float* arena_entity_vector(ac::HyperArena* a,
                                                   std::size_t vb,
                                                   EntityId eid) {
    // Checked offset: the vector block base read live, ids past the
    // capacity and wrapping offsets refused (they read vector 0).
    return a->vector_of(eid, static_cast<uint32_t>(vb / sizeof(float)));
}

[[nodiscard]] nb::dict half_edge_dict(const ac::HalfEdge& e) {
    nb::dict d;
    d["target"] = e.target;
    d["weight"] = e.weight;
    d["conductivity"] = e.conductivity;
    d["length"] = e.length;
    d["type"] = edge_type_name(e.type);
    return d;
}

} // anonymous namespace

// ---------------------------------------------------------------------------
// Module
// ---------------------------------------------------------------------------

// ---- The typed-result C ABI (aprn_v2_*) -----------------------------------------------

/// An aprn_v2 session; the open status and error envelope are kept for the
/// Python wrapper (apeiron_native.abi2.NativeAbi2Session) to raise.
class PyAbi2 {
public:
    PyAbi2(const std::string& path, uint32_t flags, const std::string& options_json) {
        aprn_v2_options o{};
        o.struct_size = sizeof o;
        o.abi_major = APRN_V2_ABI_MAJOR;
        o.flags = flags;
        o.options_json = {reinterpret_cast<const uint8_t*>(options_json.data()), options_json.size()};
        aprn_v2_result* err = nullptr;
        open_status = aprn_v2_open({reinterpret_cast<const uint8_t*>(path.data()), path.size()}, &o, &s_, &err);
        open_error = take(err);
    }
    ~PyAbi2() { close(); }
    PyAbi2(const PyAbi2&) = delete;
    PyAbi2& operator=(const PyAbi2&) = delete;

    std::pair<int32_t, std::string> execute(const std::string& statement) {
        if (s_ == nullptr) throw std::runtime_error("the session is closed");
        aprn_v2_result* r = nullptr;
        int32_t st = 0;
        {
            nb::gil_scoped_release release;
            st = aprn_v2_execute(s_, {reinterpret_cast<const uint8_t*>(statement.data()), statement.size()},
                                 nullptr, &r);
        }
        return {st, take(r)};
    }

    std::pair<int32_t, std::string> capabilities() {
        if (s_ == nullptr) throw std::runtime_error("the session is closed");
        aprn_v2_result* r = nullptr;
        const int32_t st = aprn_v2_capabilities(s_, &r);
        return {st, take(r)};
    }

    void close() {
        aprn_v2_close(s_);
        s_ = nullptr;
    }

    int32_t open_status = 0;
    std::string open_error;

private:
    static std::string take(aprn_v2_result* r) {
        std::string out;
        aprn_v2_bytes b{};
        if (r != nullptr && aprn_v2_result_json(r, &b) == 0) out.assign(reinterpret_cast<const char*>(b.data), b.size);
        aprn_v2_result_release(r);
        return out;
    }
    aprn_v2_session* s_ = nullptr;
};

NB_MODULE(_native, m) {
    m.doc() =
        "Compiled nanobind bindings for the Apeiron engine. The pure-ctypes "
        "layer (apeiron_native.ctypes_api) stays importable beside this "
        "module; import apeiron_native first so libapeiron.so is "
        "preloaded with RTLD_GLOBAL before the extension is imported.";

    m.def("version", []() { return std::string(aprn_version()); },
         "Engine version string (from the linked libapeiron.so).");

    // ========================================================================
    // HyperArena
    // ========================================================================

    nb::class_<PyArena>(m, "HyperArena",
            "A memory-mapped Apeiron arena. Construct directly, or obtain a "
            "session-pinned one from ArenaSession.arena().")
        .def("__init__",
             [](nb::pointer_and_handle<PyArena> v, const std::string& path,
                std::size_t size_mb, uint64_t entity_capacity, bool create,
                bool read_only) {
                 ac::ArenaOptions opts;
                 opts.path = path;
                 opts.size_mb = size_mb;
                 opts.entity_capacity = entity_capacity;
                 opts.create_if_missing = create;
                 opts.read_only = read_only;
                 new (v.p) PyArena();
                 v.p->owned = std::make_unique<ac::HyperArena>(opts);
                 v.p->ptr = v.p->owned.get();
             },
             "path"_a, "size_mb"_a = std::size_t{256},
             "entity_capacity"_a = uint64_t{1'048'576},
             "create"_a = true, "read_only"_a = false)
        .def("entities", [](PyArena& s) {
            return &s.get().entities();
        }, "Entity manager (allocate/destroy/liveness)", nb::rv_policy::reference_internal)
        .def("components", [](PyArena& s) {
            return &s.get().components();
        }, "Component registry", nb::rv_policy::reference_internal)
        .def("blob_append", [](PyArena& s, std::string_view data) {
            return s.get().blob_append(data);
        }, "data"_a, "Append str/bytes-like data to the blob heap → offset or None")
        .def("blob_append", [](PyArena& s, const nb::bytes& data) {
            return s.get().blob_append(
                std::string_view(static_cast<const char*>(data.data()),
                                 data.size()));
        }, "data"_a)
        .def("blob_read", [](PyArena& s, uint64_t offset,
                                 uint32_t length) {
            auto data = s.get().blob_read(offset, length);
            if (data.empty()) {
                throw std::runtime_error(
                    "blob read out of bounds: offset=" +
                    std::to_string(offset) + " length=" +
                    std::to_string(length));
            }
            return nb::bytes(data.data(), data.size());
        }, "offset"_a, "length"_a, "Read blob bytes (raises on OOB)")
        .def("blob_read_string", [](PyArena& s, uint64_t offset,
                                         uint32_t length) {
            return std::string(s.get().blob_read_string(offset, length));
        }, "offset"_a, "length"_a)
        .def("blob_view", [](PyArena& s, uint64_t offset,
                                  uint32_t length) {
            return bytes_view(s.get(), offset, length, nb::find(s));
        }, "offset"_a, "length"_a,
            "Zero-copy uint8 ndarray over the blob heap (writable iff the "
            "arena is writable)",
            nb::keep_alive<0, 1>())
        .def("vector_view", [](PyArena& s, EntityId eid, uint32_t dim) {
            auto& a = s.get();
            const uint32_t d = resolve_vector_dim(a, dim);
            const float* v = a.vector_of(eid, d);
            if (!v) {
                throw std::runtime_error(
                    "no vector for entity " + std::to_string(eid));
            }
            return floats_view(a, v, d, nb::find(s));
        }, "eid"_a, "dim"_a = 0,
            "Zero-copy float32 view of one entity's vector "
            "(entity-indexed formula, the `aprn index` convention)",
            nb::keep_alive<0, 1>())
        .def("vector_block", [](PyArena& s, std::size_t count,
                                     uint32_t dim) {
            auto& a = s.get();
            const auto& sb = a.superblock();
            const uint32_t d = resolve_vector_dim(a, dim);
            std::size_t rows = count;
            if (rows == 0) {
                if (sb.text_offset_count == 0) {
                    throw std::invalid_argument(
                        "count required: arena carries no persisted "
                        "vector-block metadata");
                }
                rows = sb.text_offset_count;
            }
            return block_view(a, sb.vector_base_offset, rows, d, nb::find(s));
        }, "count"_a = std::size_t{0}, "dim"_a = 0,
            "Zero-copy 2-D float32 view of the vector block at "
            "superblock.vector_base_offset",
            nb::keep_alive<0, 1>())
        // -- Embed2D coordinates (T2-18) --------------------------------
        .def("set_embed2d",
            [](PyArena& s, EntityId eid, float x, float y) {
                auto& a = s.get();
                auto comp = apeiron::ensure_embed2d_component(a);
                if (!comp) {
                    throw std::runtime_error(
                        "cannot resolve the Embed2D column (read-only "
                        "arena with no registered column, or registry/"
                        "dense-region overflow)");
                }
                if (eid >= a.entities().capacity()) {
                    throw std::out_of_range(
                        "entity " + std::to_string(eid) +
                        " exceeds the arena capacity " +
                        std::to_string(a.entities().capacity()));
                }
                auto* coords = a.components()
                    .get<apeiron::components::Embed2DComponent>(*comp, eid);
                if (!coords) {
                    throw std::runtime_error("Embed2D column unreadable");
                }
                coords->x = x;
                coords->y = y;
            },
            "eid"_a, "x"_a, "y"_a,
            "Write one entity's 2-D coordinates (registers the Embed2D "
            "column on demand)")
        .def("embed2d",
            [](PyArena& s, EntityId eid) -> nb::object {
                auto& a = s.get();
                auto found =
                    a.components().find(apeiron::kEmbed2DComponentName);
                if (!found) return nb::none();
                const auto* coords = a.components()
                    .get<apeiron::components::Embed2DComponent>(*found,
                                                                  eid);
                if (!coords) return nb::none();
                return nb::make_tuple(coords->x, coords->y);
            },
            "eid"_a,
            "The entity's (x, y) tuple, or None when the column is absent")
        .def("embed2d_view",
            [](PyArena& s, EntityId eid) {
                auto& a = s.get();
                auto found =
                    a.components().find(apeiron::kEmbed2DComponentName);
                if (!found) {
                    throw std::runtime_error(
                        "arena has no Embed2D column — write one first "
                        "via set_embed2d");
                }
                if (eid >= a.entities().capacity()) {
                    throw std::out_of_range(
                        "entity " + std::to_string(eid) +
                        " exceeds the arena capacity " +
                        std::to_string(a.entities().capacity()));
                }
                auto* coords = a.components()
                    .get<apeiron::components::Embed2DComponent>(*found,
                                                                  eid);
                if (!coords) {
                    throw std::runtime_error("Embed2D column unreadable");
                }
                return embed2d_point_view(a, coords, nb::find(s));
            },
            "eid"_a,
            "Zero-copy float32 (2,) view of one entity's coordinates "
            "(writable iff the arena is writable)",
            nb::keep_alive<0, 1>())
        .def("embed2d_block",
            [](PyArena& s, std::size_t count) {
                auto& a = s.get();
                auto found =
                    a.components().find(apeiron::kEmbed2DComponentName);
                if (!found) {
                    throw std::runtime_error(
                        "arena has no Embed2D column — write one first "
                        "via set_embed2d");
                }
                const uint64_t cap = a.entities().capacity();
                std::size_t rows = count;
                if (rows == 0) rows = static_cast<std::size_t>(cap);
                if (rows > cap) {
                    throw std::out_of_range(
                        "requested " + std::to_string(rows) +
                        " rows, arena capacity is " + std::to_string(cap));
                }
                auto* base =
                    static_cast<apeiron::components::Embed2DComponent*>(
                        a.components().array_ptr(*found));
                if (!base) {
                    throw std::runtime_error("Embed2D array unreadable");
                }
                return embed2d_array_view(a, base, rows, nb::find(s));
            },
            "count"_a = std::size_t{0},
            "Zero-copy (count, 2) float32 view of the Embed2D array "
            "(entity-id indexed; count=0 → the whole capacity array)",
            nb::keep_alive<0, 1>())
        .def("flush",
             [](PyArena& s, bool async_flush) { s.get().flush(async_flush); },
             // not "async": that name is a Python keyword, so the
             // keyword form flush(async=...) would be a SyntaxError.
             "async_flush"_a = false)
        .def_prop_ro("path", [](PyArena& s) {
            return s.get().path().string();
        })
        .def_prop_ro("mapped_size", [](PyArena& s) {
            return s.get().mapped_size();
        })
        .def_prop_ro("read_only", [](PyArena& s) { return s.get().read_only(); })
        .def_prop_ro("graph_capacity", [](PyArena& s) {
            return s.get().graph_capacity();
        })
        .def_prop_ro("graph_used", [](PyArena& s) {
            return s.get().graph_used();
        })
        .def_prop_ro("entity_count", [](PyArena& s) {
            return s.get().superblock().entity_count;
        })
        .def_prop_ro("entity_capacity", [](PyArena& s) {
            return s.get().superblock().entity_capacity;
        })
        .def_prop_ro("embedding_dim", [](PyArena& s) {
            return s.get().superblock().embedding_dim;
        })
        .def_prop_ro("text_offset_count", [](PyArena& s) {
            return s.get().superblock().text_offset_count;
        })
        .def_prop_ro("text_offset_table", [](PyArena& s) {
            return s.get().superblock().text_offset_table;
        })
        .def_prop_ro("vector_base_offset", [](PyArena& s) {
            return s.get().superblock().vector_base_offset;
        })
        .def_prop_ro("blob_heap_offset", [](PyArena& s) {
            return s.get().superblock().blob_heap_offset;
        })
        .def_prop_ro("blob_heap_used", [](PyArena& s) {
            return s.get().superblock().blob_heap_used;
        })
        .def_prop_ro("magic", [](PyArena& s) {
            return s.get().superblock().magic;
        })
        .def_prop_ro("version", [](PyArena& s) {
            return s.get().superblock().version;
        });

    // ========================================================================
    // EntityManager
    // ========================================================================

    nb::class_<ac::EntityManager>(m, "EntityManager",
            "Entity allocator over the arena bitmask. Obtain via "
            "HyperArena.entities().")
        .def("allocate", [](ac::EntityManager& em) { return em.allocate(); },
             "Allocate an entity id, or None when the arena is full")
        .def("destroy", [](ac::EntityManager& em, EntityId eid) {
            return em.destroy(eid);
        }, "eid"_a)
        .def("is_alive", [](const ac::EntityManager& em, EntityId eid) {
            return em.is_alive(eid);
        }, "eid"_a)
        .def("count", [](const ac::EntityManager& em) { return em.count(); })
        .def("capacity", [](const ac::EntityManager& em) {
            return em.capacity();
        })
        .def("live_entities", [](const ac::EntityManager& em) {
            std::vector<EntityId> out;
            em.for_each_alive([&out](EntityId eid) { out.push_back(eid); });
            return out;
        }, "Ascending list of live entity ids");

    // ========================================================================
    // ComponentRegistry
    // ========================================================================

    nb::class_<ac::ComponentRegistry>(m, "ComponentRegistry",
            "Typed component-array (SoA) registry persisted in the arena. "
            "Obtain via HyperArena.components().")
        .def("register_component",
             [](ac::ComponentRegistry& reg, std::string_view name,
                uint32_t element_size, uint32_t element_alignment) {
                 return reg.register_component(name, element_size,
                                               element_alignment);
             },
             "name"_a, "element_size"_a, "element_alignment"_a,
             "Register a component type → id, or None on conflict")
        .def("find", [](const ac::ComponentRegistry& reg,
                              std::string_view name) {
            return reg.find(name);
        }, "name"_a, "Find a component id by name → id or None")
        .def("names", [](const ac::ComponentRegistry& reg) {
            nb::list out;
            for (uint32_t id = 0; id < apeiron::kMaxComponentTypes; ++id) {
                if (const auto* meta = reg.meta(id)) {
                    out.append(std::string(meta->name));
                }
            }
            return out;
        }, "Registered component names, in id order")
        .def("meta", [](const ac::ComponentRegistry& reg,
                              uint32_t id) -> nb::object {
            const auto* meta = reg.meta(id);
            if (!meta) return nb::none();
            nb::dict d;
            d["name"] = std::string(meta->name);
            d["element_size"] = meta->element_size;
            d["element_alignment"] = meta->element_alignment;
            d["array_offset"] = meta->array_offset;
            d["array_size"] = meta->array_size;
            d["flags"] = meta->flags;
            d["registered"] = (meta->flags & ac::kComponentRegistered) != 0;
            d["element_count"] = meta->element_size > 0
                ? meta->array_size / meta->element_size
                : uint64_t{0};
            return d;
        }, "id"_a, "Metadata dict for a component id, or None")
        .def_prop_ro("registered_count", [](const ac::ComponentRegistry& reg) {
            return reg.registered_count();
        });

    // ========================================================================
    // HNSWIndex
    // ========================================================================

    nb::class_<PyHnsw>(m, "HNSWIndex",
            "Persistent HNSW nearest-neighbour index. Construct over an arena "
            "(get_vector=None uses the arena's stored vectors; a Python "
            "callable is cached per entity), or borrow the session's index "
            "via ArenaSession.hnsw().")
        .def("__init__",
            [](nb::pointer_and_handle<PyHnsw> v, PyArena& arena,
               uint32_t dim, uint16_t M, uint16_t ef_construction,
               uint16_t ef_search, uint8_t max_layers, uint64_t seed,
               nb::object get_vector) {
                  ac::HyperArena& a = arena.get();
                  uint32_t resolved = dim;
                  if (resolved == 0) {
                      resolved = a.superblock().embedding_dim;
                  }
                  if (resolved == 0 &&
                      a.graph_capacity() >= sizeof(ac::HNSWHeader)) {
                      const auto* hdr = reinterpret_cast<const ac::HNSWHeader*>(
                          a.graph_base());
                      if (hdr->magic == ac::kHNSWMagic) {
                          resolved = hdr->dim;
                      }
                  }
                  if (resolved == 0) {
                      throw std::runtime_error(
                          "HNSWIndex: cannot resolve the embedding "
                          "dimension — pass dim= explicitly");
                  }

                  if (resolved > ac::HyperArena::kMaxVectorDim) {
                      throw std::invalid_argument("HNSWIndex: dim must be from 1 to " +
                                                  std::to_string(ac::HyperArena::kMaxVectorDim));
                  }
                  ac::HNSWConfig cfg{};
                  cfg.dim = resolved;
                  if (M != 0)              cfg.M = M;
                  if (ef_construction != 0)  cfg.ef_construction = ef_construction;
                  if (ef_search != 0)      cfg.ef_search = ef_search;
                  cfg.max_layers = max_layers;
                  cfg.seed = seed;
                  // Checked even when an index is already stored (whose own
                  // parameters then apply): M=1 or 0 layers were ignored
                  // silently there and corrupted a new one.
                  if (const auto why = cfg.error(); !why.empty()) throw std::invalid_argument(why);

                  PyHnsw h;
                  h.entity_capacity = a.superblock().entity_capacity;
                  if (!get_vector.is_none() && nb::callable::check_(get_vector)) {
                      h.bridge = std::make_shared<EmbedBridge>();
                      h.bridge->fn = get_vector;
                      h.bridge->dim = resolved;
                      EmbedBridge* bp = h.bridge.get();
                      h.owned = std::make_unique<ac::HNSWIndex>(
                          a, cfg, [bp](EntityId eid) -> const float* {
                              return bp->get(eid);
                          });
                  } else {
                      if (!get_vector.is_none()) {
                          throw std::invalid_argument(
                              "get_vector must be callable or None");
                      }
                      auto* ap = &a;
                      const std::size_t vb =
                          static_cast<std::size_t>(resolve_vector_dim(a, resolved)) * sizeof(float);
                      h.owned = std::make_unique<ac::HNSWIndex>(
                          a, cfg,
                          [ap, vb](EntityId eid) -> const float* {
                              return arena_entity_vector(ap, vb, eid);
                          });
                  }
                  if (seed != 0) h.owned->seed(seed);
                  h.ptr = h.owned.get();
                  new (v.p) PyHnsw(std::move(h));
              },
              "arena"_a, "dim"_a = 0, "M"_a = 0,
              "ef_construction"_a = 0, "ef_search"_a = 0,
              "max_layers"_a = 6, "seed"_a = uint64_t{0},
              "get_vector"_a = nb::none(),
              nb::keep_alive<1, 2>())
        .def("insert", [](PyHnsw& h, EntityId eid) {
            if (eid >= h.entity_capacity) {
                throw std::out_of_range("entity " + std::to_string(eid) + " is past the arena's capacity of " +
                                        std::to_string(h.entity_capacity));
            }
            return h.get().insert(eid);
        }, "eid"_a, "Insert an entity → node id, or None when the index is full or the entity has no vector; "
                    "IndexError for an id past the arena's capacity")
        .def("search", [](PyHnsw& h, const std::vector<float>& query,
                                uint32_t k, std::size_t ef) {
            auto& idx = h.get();
            if (query.size() != idx.dim()) {
                throw std::invalid_argument(
                    "query has " + std::to_string(query.size()) +
                    " floats, index dim is " + std::to_string(idx.dim()));
            }
            auto results = idx.search(query.data(),
                                     static_cast<std::size_t>(k), ef);
            std::vector<std::pair<EntityId, float>> out;
            out.reserve(results.size());
            for (const auto& r : results) {
                out.emplace_back(r.entity_id, r.distance);
            }
            return out;  // list of (entity_id, distance) tuples
        }, "query"_a, "k"_a, "ef"_a = std::size_t{0},
            "k nearest neighbours as (entity_id, distance), ascending")
        .def("retire_entity", [](PyHnsw& h, EntityId eid) {
            return h.get().retire_entity(eid);
        }, "eid"_a,
            "Mark the entity's node(s) retired so search never returns them, "
            "even after the id is recycled; call before destroying the "
            "entity. Returns the number of nodes newly retired")
        .def("node_retired", [](PyHnsw& h, uint32_t node) {
            return h.get().node_retired(h.node(node));
        }, "node"_a)
        .def("node_entity", [](PyHnsw& h, uint32_t node) {
            return h.get().node_entity(h.node(node));
        }, "node"_a)
        .def("node_level", [](PyHnsw& h, uint32_t node) {
            return h.get().node_level(h.node(node));
        }, "node"_a)
        .def("set_ef_search", [](PyHnsw& h, uint16_t ef) {
            h.get().set_ef_search(ef);
        }, "ef"_a)
        .def("seed", [](PyHnsw& h, uint64_t s) { h.get().seed(s); },
             "s"_a, "Re-seed the level RNG (affects future inserts)")
        .def_prop_ro("node_count", [](PyHnsw& h) {
            return h.get().node_count();
        })
        .def_prop_ro("max_nodes", [](PyHnsw& h) { return h.get().max_nodes(); })
        .def_prop_ro("dim", [](PyHnsw& h) { return h.get().dim(); })
        .def_prop_ro("entry_point", [](PyHnsw& h) {
            return h.get().entry_point();
        })
        .def_prop_ro("ef_search", [](PyHnsw& h) { return h.get().ef_search(); })
        .def_prop_ro("metric", [](PyHnsw& h) {
            switch (h.get().metric()) {
                case ac::simd::Metric::L2:     return std::string("l2");
                case ac::simd::Metric::Cosine: return std::string("cosine");
                case ac::simd::Metric::IP:     return std::string("ip");
            }
            return std::string("unknown");
        });

    // ========================================================================
    // Graph
    // ========================================================================

    nb::class_<ac::Graph>(m, "Graph",
            "In-memory weighted adjacency (undirected edges are stored as "
            "two symmetric half-edges).")
        .def(nb::init<>())
        .def(nb::init<uint32_t>(), "num_nodes"_a)
        .def("add_edge",
             [](ac::Graph& g, uint32_t u, uint32_t v, float weight,
                float length, std::string_view type, float conductivity) {
                 return g.add_edge(u, v, weight, length,
                                   edge_type_from_name(type), conductivity);
             },
             "u"_a, "v"_a, "weight"_a = 1.0f, "length"_a = 1.0f,
             "type"_a = "original", "conductivity"_a = 1.0f,
             "Add an undirected edge → true when anything changed")
        .def("add_directed_edge",
             [](ac::Graph& g, uint32_t u, uint32_t v, float weight,
                float length, std::string_view type, float conductivity) {
                 return g.add_directed_edge(u, v, weight, length,
                                            edge_type_from_name(type),
                                            conductivity);
             },
             "u"_a, "v"_a, "weight"_a = 1.0f, "length"_a = 1.0f,
             "type"_a = "original", "conductivity"_a = 1.0f)
        .def("has_edge", [](const ac::Graph& g, uint32_t u, uint32_t v) {
            return g.has_edge(u, v);
        }, "u"_a, "v"_a)
        .def("remove_edge", [](ac::Graph& g, uint32_t u, uint32_t v) {
            return g.remove_edge(u, v);
        }, "u"_a, "v"_a)
        .def("remove_directed_edge", [](ac::Graph& g, uint32_t u,
                                           uint32_t v) {
            return g.remove_directed_edge(u, v);
        }, "u"_a, "v"_a)
        .def("add_node", [](ac::Graph& g) { return g.add_node(); })
        .def("ensure_nodes", [](ac::Graph& g, uint32_t n) {
            g.ensure_nodes(n);
        }, "n"_a)
        .def("neighbors", [](const ac::Graph& g, uint32_t node) {
            nb::list out;
            for (const auto& e : g.neighbors(node)) {
                out.append(half_edge_dict(e));
            }
            return out;
        }, "node"_a, "Half-edges as dicts {target,weight,conductivity,length,type}")
        .def("edges", [](const ac::Graph& g) {
            nb::list out;
            g.for_each_edge([&out](uint32_t src, const ac::HalfEdge& e) {
                nb::dict d;
                d["source"] = src;
                d["target"] = e.target;
                d["weight"] = e.weight;
                d["conductivity"] = e.conductivity;
                d["length"] = e.length;
                d["type"] = edge_type_name(e.type);
                out.append(d);
            });
            return out;
        }, "Every directed half-edge as "
            "{source,target,weight,conductivity,length,type} (mirrors "
            "the `aprn export` edge rows)")
        .def("degree", [](const ac::Graph& g, uint32_t node) {
            return g.degree(node);
        }, "node"_a)
        .def("common_neighbors", [](const ac::Graph& g, uint32_t u,
                                          uint32_t v) {
            return g.common_neighbors(u, v);
        }, "u"_a, "v"_a)
        .def("set_entity_map", [](ac::Graph& g, uint32_t node, EntityId eid) {
            g.set_entity_map(node, eid);
        }, "node"_a, "eid"_a)
        .def("node_entity", [](const ac::Graph& g, uint32_t node) {
            return g.node_entity(node);
        }, "node"_a)
        .def("clear_edges", [](ac::Graph& g) { g.clear_edges(); })
        .def("clear", [](ac::Graph& g) { g.clear(); })
        .def_prop_ro("num_nodes", [](const ac::Graph& g) { return g.num_nodes(); })
        .def_prop_ro("num_edges", [](const ac::Graph& g) {
            return g.num_edges();
        });

    // ========================================================================
    // Executor + QueryResult
    // ========================================================================

    nb::class_<aq::Executor>(m, "Executor",
            "CQL executor. Graph-only contexts treat node ids as entity "
            "ids; pass arena= and hnsw= to wire vector search, and embed= "
            "a callable to power SEARCH.")
        .def("__init__",
            [](nb::pointer_and_handle<aq::Executor> v, ac::Graph* graph,
               PyHnsw* hnsw, PyArena* arena, nb::object embed,
               uint32_t embed_dim) {
                  if (!graph) {
                      throw std::invalid_argument("Executor requires a graph");
                  }
                  aq::ExecutorContext ctx{};
                  ctx.graph = graph;

                  ac::HyperArena* ap = nullptr;
                  std::size_t vb = 0;
                  if (arena) {
                      ap = &arena->get();
                      const auto& sb = ap->superblock();
                      if (embed_dim > 0 || sb.embedding_dim > 0) {
                          vb = static_cast<std::size_t>(resolve_vector_dim(*ap, embed_dim)) * sizeof(float);
                      }
                      ctx.arena = ap;
                      ctx.registry = &ap->components();
                      ctx.entity_census = [ap]() {
                          return std::make_pair(ap->entities().count(),
                                                ap->entities().capacity());
                      };
                      ctx.node_entity = [](uint32_t node) -> EntityId {
                          return node;  // graph-only: node id == entity id
                      };
                      if (vb > 0) {
                          ctx.get_vector =
                              [ap, vb](uint32_t node) -> const float* {
                                  return arena_entity_vector(
                                      ap, vb, node);
                              };
                      }
                  }

                  ac::HNSWIndex* hp = nullptr;
                  if (hnsw) {
                      hp = &hnsw->get();
                      ctx.hnsw_index = hp;
                      ctx.entity_to_node = [](EntityId eid) -> uint32_t {
                          return eid <= ac::kInvalidNode
                              ? static_cast<uint32_t>(eid)
                              : ac::kInvalidNode;
                      };
                      if (hp && ap && vb > 0) {
                          ctx.nn_search =
                              [hp, ap, vb](
                                  uint32_t node, uint32_t k)
                                  -> std::vector<std::pair<uint32_t, float>> {
                              std::vector<std::pair<uint32_t, float>> out;
                              const float* vec = arena_entity_vector(
                                  ap, vb, node);
                              if (!vec) return out;
                              auto results = hp->search(
                                  vec, static_cast<std::size_t>(k) + 1);
                              out.reserve(results.size());
                              for (const auto& r : results) {
                                  if (r.entity_id == node) continue;
                                  out.emplace_back(
                                      static_cast<uint32_t>(r.entity_id),
                                      r.distance);
                              }
                              return out;
                          };
                      }
                  }

                  if (!embed.is_none()) {
                      if (!nb::callable::check_(embed)) {
                          throw std::invalid_argument(
                              "embed must be callable or None");
                      }
                      uint32_t d = embed_dim;
                      if (d == 0 && hp) d = hp->dim();
                      if (d == 0 && arena) {
                          d = arena->get().superblock().embedding_dim;
                      }
                      if (d == 0) {
                          throw std::invalid_argument(
                              "embed_dim required when the dimension "
                              "cannot be resolved from hnsw/arena");
                      }
                      ctx.embed_dim = d;
                      ctx.embed_text =
                          [embed](std::string_view text,
                                   std::span<float> out) -> bool {
                          nb::gil_scoped_acquire guard;
                          nb::object res =
                              embed(nb::str(text.data(), text.size()));
                          if (res.is_none()) return false;
                          fill_span_from_sequence(res, out,
                                                 "embedding callback");
                          return true;
                      };
                  }

                  new (v.p) aq::Executor(ctx);
              },
              "graph"_a, "hnsw"_a = nb::none(), "arena"_a = nb::none(),
              "embed"_a = nb::none(), "embed_dim"_a = 0)
        .def("run", [](aq::Executor& ex, std::string_view query) {
            return ex.run(query);
        }, "query"_a, "Parse + execute one CQL statement")
        .def("capabilities", [](const aq::Executor& ex) {
            return aq::context_capabilities(ex.context());
        }, "Callbacks and hooks this executor's context provides (spec "
           "API-03), in the order every client reports them");

    nb::class_<aq::QueryResult>(m, "QueryResult",
            "Structured CQL result: success/message plus a `rows` "
            "payload of plain Python structures.")
        .def_prop_ro("success", [](const aq::QueryResult& r) {
            return r.success;
        })
        .def_prop_ro("message", [](const aq::QueryResult& r) {
            return r.message;
        })
        .def_prop_ro("generation", [](const aq::QueryResult& r) {
            return r.generation;
        }, "Generation of the session state the statement read (spec "
           "ARC-01); 0 when the executor does not track one")
        .def_prop_ro("arena", [](const aq::QueryResult& r) {
            return r.arena;
        }, "Identity of the arena the statement read, 32 hex digits (spec "
           "ID-04); empty when the executor has none")
        .def_prop_ro("status", [](const aq::QueryResult& r) {
            return std::string(aq::status_name(
                !r.success && aq::status_ok(r.status) ? aq::Status::Internal : r.status));
        }, "Outcome or error class (spec S1-13): ok, degraded, partial, "
           "invalid_input, unavailable, io, limit, canceled, stale, "
           "numerical, internal or unsupported_version. Branch on this, "
           "not on message text")
        .def_prop_ro("error", [](const aq::QueryResult& r) -> nb::object {
            if (!r.error) return nb::none();
            nb::dict d;
            d["code"] = static_cast<int>(r.status);
            d["stage"] = r.error->stage;
            d["begin"] = r.error->begin;
            d["end"] = r.error->end;
            d["line"] = r.error->line;
            d["column"] = r.error->column;
            d["expected"] = r.error->expected;
            d["hint"] = r.error->hint;
            d["operation"] = r.error->operation;
            return d;
        }, "None on success; else code, stage, begin/end (bytes), line, "
           "column, expected, hint and operation (spec CQL-02)")
        .def("format", &aq::QueryResult::format,
             "Human-rendered result text (the TUI formatting)")
        .def("format_json", &aq::QueryResult::format_json,
             "Machine-readable JSON object")
        .def_prop_ro("rows", [](const aq::QueryResult& r) -> nb::object {
            return std::visit(
                [](const auto& payload) -> nb::object {
                    using T = std::decay_t<decltype(payload)>;
                    if constexpr (std::is_same_v<T, std::monostate>) {
                        return nb::none();
                    } else if constexpr (std::is_same_v<T,
                                                    std::vector<aq::NodeRow>>) {
                        nb::list out;
                        for (const auto& row : payload) {
                            nb::dict d;
                            d["node_id"] = row.node_id;
                            d["degree"] = row.degree;
                            d["community"] = row.community;
                            d["ch_score"] = row.ch_score;
                            d["text_snippet"] = row.text_snippet;
                            if (row.ref.empty()) d["ref"] = nb::none();
                            else d["ref"] = row.ref;
                            out.append(d);
                        }
                        return out;
                    } else if constexpr (std::is_same_v<T,
                                                    std::vector<aq::EdgeRow>>) {
                        nb::list out;
                        for (const auto& row : payload) {
                            nb::dict d;
                            d["source"] = row.source;
                            d["target"] = row.target;
                            d["weight"] = row.weight;
                            d["conductivity"] = row.conductivity;
                            d["type"] = apeiron::util::edge_type_name(
                                row.type);
                            d["key"] = aq::relation_key_hex(row.key);
                            d["suppressed"] = row.suppressed;
                            d["assertions"] = row.assertions;
                            out.append(d);
                        }
                        return out;
                    } else if constexpr (std::is_same_v<T,
                                                    std::vector<aq::ClusterRow>>) {
                        nb::list out;
                        for (const auto& row : payload) {
                            nb::dict d;
                            d["cluster_id"] = row.cluster_id;
                            d["member_count"] = row.member_count;
                            d["center_value"] = row.center_value;
                            nb::list members;
                            for (auto m : row.members) {
                                members.append(m);
                            }
                            d["members"] = members;
                            out.append(d);
                        }
                        return out;
                    } else if constexpr (std::is_same_v<T,
                                                         aq::PathResult>) {
                        nb::dict d;
                        nb::list path;
                        for (auto n : payload.path) {
                            path.append(n);
                        }
                        d["path"] = path;
                        d["total_conductivity"] = payload.total_conductivity;
                        d["alive_edges"] = payload.alive_edges;
                        d["iterations"] = payload.iterations;
                        d["status"] = payload.status;
                        d["hops"] = payload.hops;
                        d["length"] = payload.length;
                        d["mode"] = payload.mode;
                        d["cost_model"] = payload.cost_model;
                        d["cost"] = payload.cost;
                        if (payload.bottleneck) d["bottleneck"] = *payload.bottleneck;
                        else d["bottleneck"] = nb::none();
                        auto steps_of = [](const std::vector<aq::PathResult::Step>& steps) {
                            nb::list out;
                            for (const auto& st : steps) {
                                nb::dict sd;
                                sd["source"] = st.source;
                                sd["target"] = st.target;
                                sd["type"] = apeiron::util::edge_type_name(st.type);
                                sd["symmetric"] = st.symmetric;
                                sd["key"] = aq::relation_key_hex(st.key);
                                sd["length"] = st.length;
                                sd["weight"] = st.weight;
                                sd["cost"] = st.cost;
                                out.append(sd);
                            }
                            return out;
                        };
                        d["steps"] = steps_of(payload.steps);
                        nb::list routes;
                        for (const auto& rt : payload.routes) {
                            nb::dict rd;
                            nb::list rp;
                            for (const auto n : rt.path) rp.append(n);
                            rd["path"] = rp;
                            rd["cost"] = rt.cost;
                            rd["length"] = rt.length;
                            rd["hops"] = rt.hops;
                            if (rt.bottleneck) rd["bottleneck"] = *rt.bottleneck;
                            else rd["bottleneck"] = nb::none();
                            rd["inferred"] = rt.inferred;
                            rd["overlap"] = rt.overlap;
                            rd["steps"] = steps_of(rt.steps);
                            routes.append(rd);
                        }
                        d["routes"] = routes;
                        d["settled"] = payload.settled;
                        d["exact"] = payload.exact;
                        nb::list ex;
                        for (const auto& t : payload.excluded_types) ex.append(t);
                        d["excluded_types"] = ex;
                        return d;
                    } else if constexpr (std::is_same_v<T,
                                                    aq::PredictionResult>) {
                        nb::dict d;
                        nb::list proposals;
                        for (const auto& p : payload.proposals) {
                            nb::dict pd;
                            pd["source"] = p.source;
                            pd["target"] = p.target;
                            pd["score"] = p.score;
                            pd["paths"] = p.paths;
                            pd["internal"] = p.internal;
                            nb::list ws;
                            for (const auto& path : p.witnesses) {
                                nb::list one;
                                for (const auto x : path) one.append(x);
                                ws.append(one);
                            }
                            pd["witnesses"] = ws;
                            proposals.append(pd);
                        }
                        d["proposals"] = proposals;
                        d["candidates_evaluated"] = payload.candidates_evaluated;
                        d["links_inserted"] = payload.links_inserted;
                        d["algorithm"] = payload.algorithm;
                        d["status"] = payload.status;
                        d["candidates_above_threshold"] =
                            payload.candidates_above_threshold;
                        d["next_source"] = payload.next_source;
                        d["wedge_estimate"] = payload.wedge_estimate;
                        d["universe"] = payload.universe;
                        d["l3_estimate"] = payload.l3_estimate;
                        d["incomplete_pairs"] = payload.incomplete_pairs;
                        return d;
                    } else if constexpr (std::is_same_v<T,
                                                    aq::LinkExplanationResult>) {
                        nb::dict d;
                        d["method"] = payload.method;
                        d["source"] = payload.source;
                        d["target"] = payload.target;
                        d["adjacent"] = payload.adjacent;
                        d["score"] = payload.score;
                        nb::list paths;
                        for (const auto& path : payload.paths) {
                            nb::list one;
                            for (const auto x : path) one.append(x);
                            paths.append(one);
                        }
                        d["paths"] = paths;
                        nb::list contributions;
                        for (const auto c : payload.contributions) contributions.append(c);
                        d["contributions"] = contributions;
                        nb::list internal;
                        for (const auto& i : payload.internal) {
                            nb::dict id;
                            id["node"] = i.node;
                            id["degree"] = i.degree;
                            id["d_internal"] = i.d_internal;
                            id["d_external"] = i.d_external;
                            nb::list ext;
                            for (const auto x : i.external) ext.append(x);
                            id["external"] = ext;
                            internal.append(id);
                        }
                        d["internal"] = internal;
                        nb::list xn;
                        for (const auto x : payload.excluded_nodes) xn.append(x);
                        d["excluded_nodes"] = xn;
                        nb::list xe;
                        for (const auto& [a, b] : payload.excluded_edges) {
                            nb::list e;
                            e.append(a);
                            e.append(b);
                            xe.append(e);
                        }
                        d["excluded_edges"] = xe;
                        if (payload.baseline_score) d["baseline_score"] = *payload.baseline_score;
                        else d["baseline_score"] = nb::none();
                        return d;
                    } else if constexpr (std::is_same_v<T,
                                                         aq::HomologyResult>) {
                        nb::dict d;
                        d["betti_0"] = payload.betti_0;
                        d["betti_1"] = payload.betti_1;
                        d["total_intervals"] = payload.total_intervals;
                        d["max_persistence_0"] = payload.max_persistence_0;
                        d["max_persistence_1"] = payload.max_persistence_1;
                        d["barcode_text"] = payload.barcode_text;
                        d["status"] = payload.status;
                        d["detail"] = payload.detail;
                        d["input_space"] = payload.input_space;
                        d["sample"] = payload.sample;
                        d["completed_radius"] = payload.completed_radius;
                        d["edges"] = payload.edges;
                        d["triangles"] = payload.triangles;
                        d["suggested_radius"] = payload.suggested_radius;
                        return d;
                    } else if constexpr (std::is_same_v<T,
                                                    aq::ConsistencyQueryResult>) {
                        nb::dict d;
                        d["nodes_examined"] = payload.nodes_examined;
                        d["edges_examined"] = payload.edges_examined;
                        d["flagged_count"] = payload.flagged_count;
                        d["consistent_components"] =
                            payload.consistent_components;
                        d["total_components"] = payload.total_components;
                        d["inconsistent_edges"] = payload.inconsistent_edges;
                        d["mean_delta"] = payload.mean_delta;
                        d["max_delta"] = payload.max_delta;
                        d["frobenius_norm"] = payload.frobenius_norm;
                        d["threshold"] = payload.threshold;
                        d["report_text"] = payload.report_text;
                        return d;
                    } else if constexpr (std::is_same_v<T,
                                                    aq::SubgraphResult>) {
                        nb::dict d;
                        nb::list nodes;
                        for (const auto& row : payload.nodes) {
                            nb::dict nd;
                            nd["node_id"] = row.node_id;
                            nd["degree"] = row.degree;
                            nd["community"] = row.community;
                            nd["ch_score"] = row.ch_score;
                            nd["text_snippet"] = row.text_snippet;
                            if (row.ref.empty()) nd["ref"] = nb::none();
                            else nd["ref"] = row.ref;
                            nodes.append(nd);
                        }
                        nb::list edges;
                        for (const auto& row : payload.edges) {
                            nb::dict ed;
                            ed["source"] = row.source;
                            ed["target"] = row.target;
                            ed["weight"] = row.weight;
                            ed["conductivity"] = row.conductivity;
                            ed["type"] = apeiron::util::edge_type_name(
                                row.type);
                            edges.append(ed);
                        }
                        d["nodes"] = nodes;
                        d["edges"] = edges;
                        return d;
                    } else if constexpr (std::is_same_v<T,
                                                    aq::LayoutResult>) {
                        nb::dict d;
                        nb::list positions;
                        for (const auto& p : payload.positions) {
                            nb::dict pd;
                            pd["node_id"] = p.node_id;
                            pd["x"] = p.x;
                            pd["y"] = p.y;
                            positions.append(pd);
                        }
                        d["positions"] = positions;
                        return d;
                    }
                },
                r.data);
        });

    // ========================================================================
    // SchemaDiscoverer
    // ========================================================================

    nb::class_<asys::ColumnStats>(m, "ColumnStats",
            "Per-column inference aggregates from a schema analysis run.")
        .def_prop_ro("name", [](const asys::ColumnStats& c) {
            return c.name;
        })
        .def_prop_ro("kind", [](const asys::ColumnStats& c) {
            return std::string(asys::column_kind_name(c.kind));
        })
        .def_prop_ro("rows_seen", [](const asys::ColumnStats& c) {
            return c.rows_seen;
        })
        .def_prop_ro("null_count", [](const asys::ColumnStats& c) {
            return c.null_count;
        })
        .def_prop_ro("distinct", [](const asys::ColumnStats& c) {
            return c.distinct;
        })
        .def_prop_ro("all_unique", [](const asys::ColumnStats& c) {
            return c.all_unique;
        })
        .def_prop_ro("mean_len", [](const asys::ColumnStats& c) {
            return c.mean_len();
        })
        .def_prop_ro("max_len", [](const asys::ColumnStats& c) {
            return c.max_len;
        })
        .def_prop_ro("array_len", [](const asys::ColumnStats& c) {
            return c.array_len;
        })
        .def_prop_ro("array_len_consistent", [](const asys::ColumnStats& c) {
            return c.array_len_consistent;
        });

    nb::class_<asys::SchemaMapping>(m, "SchemaMapping",
            "Result of SchemaDiscoverer.analyze().")
        .def_prop_ro("format", [](const asys::SchemaMapping& s) {
            return s.format;
        })
        .def_prop_ro("rows_sampled", [](const asys::SchemaMapping& s) {
            return s.rows_sampled;
        })
        .def_prop_ro("text_column", [](const asys::SchemaMapping& s) {
            return s.text_column;
        })
        .def_prop_ro("embedding_column", [](const asys::SchemaMapping& s) {
            return s.embedding_column;
        })
        .def_prop_ro("primary_key", [](const asys::SchemaMapping& s) {
            return s.primary_key;
        })
        .def_prop_ro("metadata_columns", [](const asys::SchemaMapping& s) {
            return s.metadata_columns;
        })
        .def_prop_ro("categorical_columns", [](const asys::SchemaMapping& s) {
            return s.categorical_columns;
        })
        .def_prop_ro("columns", [](const asys::SchemaMapping& s) {
            nb::list out;
            for (const auto& c : s.columns) {
                out.append(nb::cast(c));
            }
            return out;
        })
        .def("emit_toml", &asys::SchemaMapping::emit_toml,
             "The pinned mapping TOML contract");

    nb::class_<asys::SchemaDiscoverer>(m, "SchemaDiscoverer",
            "Sampling schema analyzer for tabular/record files.")
        .def("__init__",
            [](nb::pointer_and_handle<asys::SchemaDiscoverer> v,
               std::size_t max_rows, double categorical_max_ratio,
               std::size_t min_key_rows) {
                  asys::SchemaDiscoverer::Options o;
                  o.max_rows = max_rows;
                  o.categorical_max_ratio = categorical_max_ratio;
                  o.min_key_rows = min_key_rows;
                  new (v.p) asys::SchemaDiscoverer(o);
              },
              "max_rows"_a = std::size_t{1000},
              "categorical_max_ratio"_a = 0.05,
              "min_key_rows"_a = std::size_t{2})
        .def("analyze", [](const asys::SchemaDiscoverer& sd,
                                  const std::string& path) {
            auto res = sd.analyze(path);
            if (!res.has_value()) {
                throw std::runtime_error(res.error());
            }
            return std::move(res).value();
        }, "path"_a, "Analyze a file → SchemaMapping (raises on failure)");

    // ========================================================================
    // ArenaSession (facade)
    // ========================================================================

    nb::class_<PySession>(m, "ArenaSession",
            "One-shot loader wiring arena + HNSW + graph + executor context "
            "over an existing .aprn file. ArenaSession.open(path) is the "
            "entry point and opens read-only (spec v1.1 STO-01: inspection "
            "never repairs or migrates a file); pass read_only=False to "
            "write. embed= accepts a Python callable that becomes the "
            "CQL SEARCH embedding provider (ArenaSession::Options::embed_fn).")
        .def_static("open",
            [](const std::string& path, bool read_only, uint32_t graph_k,
               nb::object embed, std::string embed_cmd,
               std::size_t snippet_max_len,
               std::size_t homology_sample_cap) -> PySession* {
                ArenaSession::Options o;
                o.read_only = read_only;
                o.graph_k = graph_k;
                o.embed_cmd = embed_cmd;
                o.snippet_max_len = snippet_max_len;
                o.homology_sample_cap = homology_sample_cap;
                if (!embed.is_none()) {
                    if (!nb::callable::check_(embed)) {
                        throw std::invalid_argument(
                            "embed must be callable or None");
                    }
                    o.embed_fn =
                        [embed](std::string_view text,
                                 std::span<float> out) -> bool {
                            nb::gil_scoped_acquire guard;
                            nb::object res =
                                embed(nb::str(text.data(), text.size()));
                            if (res.is_none()) return false;
                            fill_span_from_sequence(
                                res, out, "embedding callback");
                            return true;
                        };
                }
                auto opened = ArenaSession::open(path, o);
                if (!opened) {
                    throw std::runtime_error(
                        "ArenaSession.open failed for '" + path +
                        "' (details printed on stderr)");
                }
                auto* ps = new PySession();
                ps->session = std::make_unique<ArenaSession>(
                    std::move(*opened));
                return ps;
            },
            "path"_a, "read_only"_a = true, "graph_k"_a = 10,
            "embed"_a = nb::none(), "embed_cmd"_a = "",
            "snippet_max_len"_a = std::size_t{120},
            "homology_sample_cap"_a = std::size_t{500},
            nb::rv_policy::take_ownership)
        .def("arena", [](PySession& s) -> PyArena* {
            auto* pa = new PyArena();
            pa->ptr = &s.get().arena();
            return pa;
        }, "The session's arena (kept alive by this wrapper)",
            nb::rv_policy::take_ownership, nb::keep_alive<0, 1>())
        .def("hnsw", [](PySession& s) -> PyHnsw* {
            auto* ph = new PyHnsw();
            ph->ptr = &s.get().hnsw();
            ph->entity_capacity = s.get().arena().superblock().entity_capacity;
            return ph;
        }, "The session's HNSW index (kept alive by this wrapper)",
            nb::rv_policy::take_ownership, nb::keep_alive<0, 1>())
        .def("graph", [](PySession& s) -> ac::Graph* {
            return &s.get().graph();
        }, "The session's k-NN graph", nb::rv_policy::reference_internal)
        .def("executor", [](PySession& s) -> aq::Executor* {
            if (!s.exec) {
                s.exec.emplace(s.get().executor_context());
            }
            return &*s.exec;
        }, "Lazy CQL executor over the session context",
            nb::rv_policy::reference_internal)
        .def("identity", [](PySession& s) {
            const auto id = s.get().identity();
            nb::dict d;
            d["generation"] = id.generation;
            d["graph_source"] = id.graph_source;
            d["graph_revision"] = id.graph_revision;
            d["committed_revision"] = id.committed_revision;
            d["labels_digest"] = id.labels_digest;
            d["live_rows"] = id.live_rows;
            d["live_digest"] = id.live_digest;
            d["vector_base"] = id.vector_base;
            return d;
        }, "The identity of the session's readable state (spec ARC-01): "
           "the generation advances whenever the graph, labels or live "
           "rows change")
        .def("introspect", [](PySession& s) {
            return nb::module_::import_("json").attr("loads")(
                s.get().introspect_json("nanobind"));
        }, "The session's introspection (spec API-03 / T21): backend, "
           "dialect, read_only, graph_source and detail, generation, "
           "nodes, edges, edge_types, embedder and capabilities - the "
           "same object `aprn cql -f ARENA --introspect` prints")
        .def("propose", [](PySession& s, std::string method, uint32_t max,
                           double threshold, std::optional<std::vector<EntityId>> seeds,
                           std::optional<std::vector<std::pair<EntityId, EntityId>>> pairs,
                           std::string expires, std::string actor, std::string op_id) {
            namespace sy = apeiron::systems;
            auto& ses = s.get();
            sy::ProposeOptions o;
            const auto m = sy::parse_link_method(method);
            if (!m) throw std::invalid_argument("unknown method '" + method + "'");
            if (!(threshold >= 0.0)) throw std::invalid_argument("threshold must be >= 0");
            if (seeds && pairs) throw std::invalid_argument("give seeds or pairs, not both");
            o.score.method = *m;
            o.score.max = max;
            o.score.threshold = threshold;
            const auto node = [&](EntityId e) {
                const auto n = ses.node_of(e);
                if (!n) throw std::invalid_argument("entity " + std::to_string(e) + " is not in the graph");
                return *n;
            };
            if (seeds) {
                o.score.universe = sy::LinkUniverse::Local;
                for (const auto e : *seeds) o.score.seeds.push_back(node(e));
            }
            if (pairs) {
                o.score.universe = sy::LinkUniverse::Rerank;
                for (const auto& [a, b] : *pairs) o.score.pairs.emplace_back(node(a), node(b));
            }
            o.expires = std::move(expires);
            o.actor = std::move(actor);
            o.op_id = std::move(op_id);
            auto rep = sy::propose(ses, o);
            if (!rep) throw std::runtime_error(rep.error());
            const std::string now = sy::utc_now();
            apeiron::util::JsonWriter w;
            w.begin_object();
            w.key("set"); w.value(rep->set_id);
            w.key("digest"); w.value(rep->set->digest);
            w.key("existed"); w.value(rep->existed);
            w.key("status"); w.value(rep->set->status);
            w.key("projection"); w.value(rep->set->projection);
            w.key("generation"); w.value(rep->set->generation);
            w.key("candidates"); w.value(rep->set->candidates);
            w.key("held_back"); w.value(static_cast<uint64_t>(rep->set->held_back.size()));
            w.key("proposals");
            w.begin_array();
            for (const auto& p : rep->set->proposals) w.raw(sy::proposal_json(rep->store, p, now));
            w.end_array();
            w.end_object();
            return nb::module_::import_("json").attr("loads")(w.take());
        }, "method"_a = "ch3_l2_v1", "max"_a = 100u, "threshold"_a = 0.0,
           "seeds"_a = nb::none(), "pairs"_a = nb::none(), "expires"_a = "",
           "actor"_a = "python", "op_id"_a = "",
           "Score the committed evidence and record an immutable proposal set "
           "(spec Part 10). Changes no relation. The same request over the "
           "same evidence returns the same set with existed=True. Seeds and "
           "pairs are entity ids")
        .def("proposals", [](PySession& s, std::optional<std::string> state) {
            namespace sy = apeiron::systems;
            auto store = sy::load_proposals(s.get());
            if (!store) throw std::runtime_error("proposal store unusable: " + store.error());
            std::optional<sy::ProposalState> want;
            if (state) {
                want = sy::parse_proposal_state(*state);
                if (!want) throw std::invalid_argument("unknown state '" + *state + "'");
            }
            const std::string now = sy::utc_now();
            apeiron::util::JsonWriter w;
            w.begin_array();
            for (const auto& set : store->sets())
                for (const auto& p : set.proposals)
                    if (!want || store->effective_state(p, now) == *want)
                        w.raw(sy::proposal_json(*store, p, now));
            w.end_array();
            return nb::module_::import_("json").attr("loads")(w.take());
        }, "state"_a = nb::none(),
           "Every recorded proposal with its state at this moment, revision "
           "and decision history; state= filters")
        .def("review", [](PySession& s, std::string proposal, std::string to,
                          std::string reason, std::vector<std::string> evidence,
                          std::optional<uint32_t> expect_rev, std::string op_id,
                          std::string valid_until, std::string actor, std::vector<std::string> grants) {
            namespace sy = apeiron::systems;
            const auto st = sy::parse_proposal_state(to);
            if (!st || *st == sy::ProposalState::Proposed)
                throw std::invalid_argument("to must be in_review, accepted, rejected, "
                                            "suspended, revoked or expired");
            sy::ProposalStore::Transition t;
            t.to = *st;
            t.actor = std::move(actor);
            t.op_id = std::move(op_id);
            t.expected_revision = expect_rev;
            t.rationale = std::move(reason);
            t.evidence = std::move(evidence);
            t.valid_until = std::move(valid_until);
            for (const auto& g : grants) {
                const auto bits = sy::parse_grants(g);
                if (!bits) throw std::invalid_argument("grants take navigate, rank and assert");
                t.grants |= *bits;
            }
            auto d = sy::review(s.get(), proposal, t);
            if (!d) throw std::runtime_error(d.error());
            nb::dict out;
            out["proposal"] = proposal;
            out["state"] = sy::proposal_state_name(d->to);
            out["revision"] = d->revision;
            if (d->to == sy::ProposalState::Accepted) out["grants"] = sy::grant_names(d->grants);
            out["at"] = d->at;
            return out;
        }, "proposal"_a, "to"_a, "reason"_a = "", "evidence"_a = std::vector<std::string>{},
           "expect_rev"_a = nb::none(), "op_id"_a = "", "valid_until"_a = "",
           "actor"_a = "python", "grants"_a = std::vector<std::string>{},
           "Record one review decision (spec EVO-01). A stale expect_rev, a "
           "transition outside the state machine or an acceptance without "
           "its roots raises and records nothing. grants (accepting only, "
           "ID-03): navigate (default), rank, assert (needs evidence); each "
           "authorizes only its own use")
        .def("check_proposals", [](PySession& s, bool apply) {
            namespace sy = apeiron::systems;
            auto issues = sy::reconcile(s.get(), apply);
            if (!issues) throw std::runtime_error(issues.error());
            nb::list out;
            for (const auto& x : *issues) {
                nb::dict d;
                d["proposal"] = x.proposal;
                d["reason"] = x.reason;
                out.append(d);
            }
            return out;
        }, "apply"_a = false,
           "Accepted proposals whose roots are missing; apply=True suspends them")
        .def("close", [](PySession& s) {
            s.exec.reset();
            s.session.reset();
        }, "Close the session: later calls raise 'session is closed'. "
           "Pinned executors keep their own copy and stay usable")
        .def_prop_ro("closed", [](const PySession& s) { return !s.session; })
        .def("pinned_executor", [](PySession& s) {
            return new aq::Executor(s.get().pin()->read_context());
        }, nb::keep_alive<0, 1>(),
           "A read-only executor over an immutable copy of the session's "
           "current state (spec ARC-01, T05): later changes never alter "
           "its answers, every effect is refused, and results carry the "
           "pinned generation. Keeps the session alive")
        .def("run", [](PySession& s, std::string_view query) {
            if (!s.exec) {
                s.exec.emplace(s.get().executor_context());
            }
            return s.exec->run(query);
        }, "query"_a, "Execute one CQL statement")
        .def("get_vector", [](PySession& s, EntityId eid, uint32_t dim) {
            auto& ses = s.get();
            const uint32_t d = s.resolve_dim(dim);
            const std::size_t vb =
                static_cast<std::size_t>(d) * sizeof(float);
            const uint64_t off = s.vector_offset(eid, d);
            auto data = ses.arena().blob_read(off, static_cast<uint32_t>(vb));
            if (data.empty()) {
                throw std::runtime_error(
                    "no vector for entity " + std::to_string(eid));
            }
            return floats_view(ses.arena(),
                              reinterpret_cast<const float*>(data.data()), d,
                              nb::find(s));
        }, "eid"_a, "dim"_a = 0,
            "Zero-copy float32 view of one entity's vector (layout-aware)",
            nb::keep_alive<0, 1>())
        .def("vector_view", [](PySession& s, EntityId eid, uint32_t dim) {
            auto& ses = s.get();
            const uint32_t d = s.resolve_dim(dim);
            const std::size_t vb =
                static_cast<std::size_t>(d) * sizeof(float);
            const uint64_t off = s.vector_offset(eid, d);
            auto data = ses.arena().blob_read(off, static_cast<uint32_t>(vb));
            if (data.empty()) {
                throw std::runtime_error(
                    "no vector for entity " + std::to_string(eid));
            }
            return floats_view(ses.arena(),
                              reinterpret_cast<const float*>(data.data()), d,
                              nb::find(s));
        }, "eid"_a, "dim"_a = 0,
            "Zero-copy float32 view of one entity's vector (layout-aware)",
            nb::keep_alive<0, 1>())
        .def("vector_block", [](PySession& s, std::size_t count,
                                     uint32_t dim) {
            auto& ses = s.get();
            const uint32_t d = s.resolve_dim(dim);
            std::size_t rows = count;
            if (rows == 0) rows = s.block_rows();
            return block_view(ses.arena(),
                             ses.arena().superblock().vector_base_offset,
                             rows, d, nb::find(s));
        }, "count"_a = std::size_t{0}, "dim"_a = 0,
            "Zero-copy 2-D view of the current vector block",
            nb::keep_alive<0, 1>())
        .def("vector_rows", [](PySession& s) {
            s.ensure_layout();
            auto& h = s.get().hnsw();
            const uint32_t nc = h.node_count();
            const uint32_t rows = s.block_rows();
            const uint32_t w = rows <= nc ? nc - rows : 0u;
            std::vector<EntityId> out;
            out.reserve(rows);
            for (uint32_t j = w; j < w + rows && j < nc; ++j) {
                out.push_back(h.node_entity(j));
            }
            return out;
        }, "Entity id per row of vector_block() (last-ingest window)")
        .def("get_text", [](PySession& s, uint32_t node) {
            return s.get().get_text(node);
        }, "node"_a, "Text chunk for a graph node (empty when none)")
        .def("node_of", [](PySession& s, EntityId eid) {
            return s.get().node_of(eid);
        }, "eid"_a, "Graph node index of an entity, or None")
        .def("entity_of", [](PySession& s, uint32_t node) {
            return s.get().entity_of(node);
        }, "node"_a, "Entity id at a graph node")
        .def("live_entities", [](PySession& s) {
            return s.get().live_entities();
        }, "Ascending live entity ids (node i ↔ live_entities()[i])")
        .def("persist_edges", [](PySession& s) {
            return s.get().persist_edges();
        }, "Explicitly save the whole working graph (predictions included) into "
           "the arena edge store; curation never does this implicitly")
        .def("forget_entity", [](PySession& s, EntityId eid) {
            return s.get().forget_entity(eid);
        }, "eid"_a,
            "Re-index the session after an entity was destroyed "
            "(returns false while it is still alive)")
        .def_prop_ro("embed_dim", [](PySession& s) {
            return s.get().embed_dim();
        })
        .def_prop_ro("vec_bytes", [](PySession& s) {
            return s.get().vec_bytes();
        })
        .def_prop_ro("node_count", [](PySession& s) {
            return s.get().node_count();
        })
        .def_prop_ro("vector_base_offset", [](PySession& s) {
            return s.get().vector_base_offset();
        })
        .def_prop_ro("vector_layout", [](PySession& s) -> nb::object {
            s.ensure_layout();
            return s.layout == 0 ? nb::str("entity-indexed")
                                 : nb::str("slot-indexed");
        });

    nb::class_<PyAbi2>(m, "Abi2",
        "A session of the typed-result C ABI (aprn_v2_*); see apeiron_native.abi2")
        .def(nb::init<const std::string&, uint32_t, const std::string&>(),
             nb::arg("path"), nb::arg("flags"), nb::arg("options_json"))
        .def_ro("open_status", &PyAbi2::open_status)
        .def_ro("open_error", &PyAbi2::open_error)
        .def("execute", &PyAbi2::execute, nb::arg("statement"),
             "Run one statement: (status, envelope)")
        .def("capabilities", &PyAbi2::capabilities, "(status, aprn.capabilities/1 JSON)")
        .def("close", &PyAbi2::close);
}
