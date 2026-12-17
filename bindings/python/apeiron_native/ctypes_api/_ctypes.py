"""ctypes binding layer for the Apeiron C API.

Wraps every function declared in ``include/apeiron/bindings/apeiron_c.h``
(28 ``aprn_*`` exports) behind typed, RAII-safe Python classes:

  - :class:`Arena`    — open/flush/close, counts, ``get_vector``,
                         ``blob_read``, zero-copy views
  - :class:`Hnsw`     — insert, search, node_count (attach-aware)
  - :class:`Graph`     — add_edge, degree, num_nodes, num_edges
  - :class:`Pipeline`  — stub/external/file providers + ``ingest_file``
  - :func:`cql`        — CQL query execution (result freed via
                         ``aprn_free_string``)

Error handling: every failure path raises :class:`apeiron_native.ApeironError`
carrying the text from ``aprn_last_error()``.

Library location, in priority order:

  1. the ``APRN_LIB`` environment variable,
  2. ``build*/libapeiron.so`` found by walking the parent directories of
     this package (a checkout with a built ``build/`` tree is found
     automatically),
  3. the system loader (``ctypes.util.find_library`` then a bare
     ``libapeiron.so``).

Implementation notes kept from hard-won experience:

  - Every prototype sets explicit ``argtypes``/``restype``.  Without them
    ctypes passes Python ints as 32-bit C ``int``, which truncates the
    48-bit heap handles returned by ``aprn_arena_open`` & co. and
    segfaults inside the library on the next call.
  - ``aprn_cql_execute`` returns a ``malloc``'d pointer; it is declared
    as ``c_void_p`` (not ``c_char_p``) so ctypes never owns/frees the
    buffer, and released via ``aprn_free_string``.
"""

from __future__ import annotations

import ctypes
import ctypes.util
import os
from pathlib import Path

import numpy as np

from ._errors import ApeironError
from ._layout import Superblock, TextBlockView, VectorBlockView, read_superblock

__all__ = [
    "ApeironError",
    "Arena",
    "Graph",
    "Hnsw",
    "Pipeline",
    "cql",
    "ensure_loaded_globally",
    "last_error",
    "library_path",
    "load_library",
    "version",
]

_LIB_NAME = "libapeiron.so"
_LIB: ctypes.CDLL | None = None
_LIB_PATH: Path | None = None
_LIB_GLOBAL = False


# ============================================================================
# Library loading
# ============================================================================

def _auto_candidates():
    """Yield ``build*/libapeiron.so`` found in this package's parent dirs.

    ``bindings/python/apeiron_native`` lives inside a repo checkout, so
    walking up reaches ``<repo>/build/libapeiron.so`` — the normal
    in-tree build — before anything else.
    """
    for parent in Path(__file__).resolve().parents:
        for build_dir in sorted(parent.glob("build*")):
            candidate = build_dir / _LIB_NAME
            if candidate.is_file():
                yield candidate


def _resolve_library(path=None) -> str:
    if path is not None:
        p = Path(path)
        if not p.is_file():
            raise ApeironError(f"library not found at explicit path: {p}")
        return str(p)

    env = os.environ.get("APRN_LIB")
    if env:
        p = Path(env)
        if not p.is_file():
            raise ApeironError(f"APRN_LIB points to a missing file: {p}")
        return str(p)

    for candidate in _auto_candidates():
        return str(candidate)

    found = ctypes.util.find_library("apeiron")
    if found:
        return found

    return _LIB_NAME  # let the system loader search its default paths


def _bind_prototypes(lib: ctypes.CDLL) -> None:
    """Declare argtypes/restype for the whole C API surface."""

    ptr = ctypes.c_void_p
    u8, u16, u32, u64 = ctypes.c_uint8, ctypes.c_uint16, ctypes.c_uint32, ctypes.c_uint64
    f32, sz = ctypes.c_float, ctypes.c_size_t
    p_f32 = ctypes.POINTER(ctypes.c_float)
    pp_f32 = ctypes.POINTER(p_f32)

    class _SearchResult(ctypes.Structure):
        # mirrors aprn_search_result_t { uint64_t entity_id; float distance; }
        # (8 + 4 bytes + 4 padding = 16, same as the C layout)
        _fields_ = [
            ("entity_id", u64),
            ("distance", f32),
        ]

    lib.aprn_version.argtypes = []
    lib.aprn_version.restype = ctypes.c_char_p

    lib.aprn_last_error.argtypes = []
    lib.aprn_last_error.restype = ctypes.c_char_p

    lib.aprn_arena_open.argtypes = [ctypes.c_char_p, sz, u64, ctypes.c_int, ctypes.c_int]
    lib.aprn_arena_open.restype = ptr
    lib.aprn_arena_flush.argtypes = [ptr]
    lib.aprn_arena_flush.restype = None
    lib.aprn_arena_destroy.argtypes = [ptr]
    lib.aprn_arena_destroy.restype = None
    lib.aprn_arena_entity_count.argtypes = [ptr]
    lib.aprn_arena_entity_count.restype = u64
    lib.aprn_arena_entity_capacity.argtypes = [ptr]
    lib.aprn_arena_entity_capacity.restype = u64
    lib.aprn_arena_embedding_dim.argtypes = [ptr]
    lib.aprn_arena_embedding_dim.restype = u32

    lib.aprn_blob_read.argtypes = [ptr, u64, u32, ctypes.POINTER(ptr)]
    lib.aprn_blob_read.restype = sz
    lib.aprn_get_vector.argtypes = [ptr, u64, u32, pp_f32]
    lib.aprn_get_vector.restype = ctypes.c_int

    lib.aprn_hnsw_create.argtypes = [ptr, u32, u16, u16, u16]
    lib.aprn_hnsw_create.restype = ptr
    lib.aprn_hnsw_insert.argtypes = [ptr, u64]
    lib.aprn_hnsw_insert.restype = u32
    lib.aprn_hnsw_search.argtypes = [ptr, p_f32, sz, ctypes.POINTER(_SearchResult)]
    lib.aprn_hnsw_search.restype = u32
    lib.aprn_hnsw_node_count.argtypes = [ptr]
    lib.aprn_hnsw_node_count.restype = u32
    lib.aprn_hnsw_destroy.argtypes = [ptr]
    lib.aprn_hnsw_destroy.restype = None

    lib.aprn_graph_create.argtypes = [u32]
    lib.aprn_graph_create.restype = ptr
    lib.aprn_graph_add_edge.argtypes = [ptr, u32, u32, f32, f32]
    lib.aprn_graph_add_edge.restype = None
    lib.aprn_graph_degree.argtypes = [ptr, u32]
    lib.aprn_graph_degree.restype = u32
    lib.aprn_graph_num_nodes.argtypes = [ptr]
    lib.aprn_graph_num_nodes.restype = u32
    lib.aprn_graph_num_edges.argtypes = [ptr]
    lib.aprn_graph_num_edges.restype = sz
    lib.aprn_graph_destroy.argtypes = [ptr]
    lib.aprn_graph_destroy.restype = None

    lib.aprn_pipeline_create_stub.argtypes = [ptr, u32, u32, u32]
    lib.aprn_pipeline_create_stub.restype = ptr
    lib.aprn_pipeline_create_external.argtypes = [ptr, ctypes.c_char_p, u32, u32, u32]
    lib.aprn_pipeline_create_external.restype = ptr
    lib.aprn_pipeline_create_file.argtypes = [ptr, ctypes.c_char_p, u32, u32, u32]
    lib.aprn_pipeline_create_file.restype = ptr
    lib.aprn_pipeline_ingest_file.argtypes = [
        ptr, ctypes.c_char_p, ctypes.POINTER(u32), ctypes.POINTER(u32)
    ]
    lib.aprn_pipeline_ingest_file.restype = ctypes.c_int
    lib.aprn_pipeline_destroy.argtypes = [ptr]
    lib.aprn_pipeline_destroy.restype = None

    lib.aprn_cql_execute.argtypes = [ctypes.c_char_p, ptr, ptr]
    lib.aprn_cql_execute.restype = ptr  # malloc'd; freed via aprn_free_string
    lib.aprn_cql_execute_effects.argtypes = [ctypes.c_char_p, ptr, ptr,
                                             ctypes.c_uint32]
    lib.aprn_cql_execute_effects.restype = ptr
    lib.aprn_free_string.argtypes = [ptr]
    lib.aprn_free_string.restype = None

    lib.aprn_session_open.argtypes = [ctypes.c_char_p, ctypes.c_int,
                                      ctypes.c_uint32]
    lib.aprn_session_open.restype = ptr
    if hasattr(lib, "aprn_session_open_ex"):
        lib.aprn_session_open_ex.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_uint32,
                                             ctypes.c_char_p, ctypes.c_char_p]
        lib.aprn_session_open_ex.restype = ptr
    lib.aprn_session_close.argtypes = [ptr]
    lib.aprn_session_close.restype = None
    lib.aprn_session_cql.argtypes = [ptr, ctypes.c_char_p, ctypes.c_uint32,
                                     ctypes.c_int]
    lib.aprn_session_cql.restype = ptr
    lib.aprn_session_introspect.argtypes = [ptr]
    lib.aprn_session_introspect.restype = ptr
    lib.aprn_status_name.argtypes = [ctypes.c_int]
    lib.aprn_status_name.restype = ctypes.c_char_p
    lib.aprn_session_cql_status.argtypes = [ptr, ctypes.c_char_p, ctypes.c_size_t,
                                            ctypes.c_uint32, ctypes.c_int,
                                            ctypes.POINTER(ctypes.c_void_p)]
    lib.aprn_session_cql_status.restype = ctypes.c_int

    # CQL dialect 2 (ABI 1.1). A library older than 1.1 lacks these; the
    # cql2 module reports that on first use instead of failing the import.
    if hasattr(lib, "aprn_abi_version"):
        lib.aprn_abi_version.argtypes = []
        lib.aprn_abi_version.restype = ctypes.c_uint32
    if hasattr(lib, "aprn_cql2_open"):
        lib.aprn_cql2_open.argtypes = [ptr, ctypes.c_uint32, ctypes.c_char_p,
                                       ctypes.c_char_p, ctypes.POINTER(ctypes.c_void_p)]
        lib.aprn_cql2_open.restype = ctypes.c_int
        lib.aprn_cql2_close.argtypes = [ptr]
        lib.aprn_cql2_close.restype = None
        lib.aprn_cql2_run.argtypes = [ptr, ctypes.c_char_p, ctypes.c_size_t, ctypes.c_int,
                                      ctypes.POINTER(ctypes.c_void_p)]
        lib.aprn_cql2_run.restype = ctypes.c_int
        lib.aprn_cql2_set_limit.argtypes = [ptr, ctypes.c_char_p, ctypes.c_uint64]
        lib.aprn_cql2_set_limit.restype = ctypes.c_int
        lib.aprn_cql2_bind_map.argtypes = [ptr, ctypes.c_char_p, ctypes.POINTER(ctypes.c_uint32),
                                           ctypes.c_size_t, ctypes.POINTER(ctypes.c_uint32),
                                           ctypes.POINTER(ctypes.c_float)]
        lib.aprn_cql2_bind_map.restype = ctypes.c_int
        lib.aprn_cql2_cancel.argtypes = [ptr]
        lib.aprn_cql2_cancel.restype = None
        lib.aprn_cql2_result.argtypes = [ptr, ctypes.c_char_p]
        lib.aprn_cql2_result.restype = ptr
        lib.aprn_cql2_environment.argtypes = [ptr]
        lib.aprn_cql2_environment.restype = ptr

    lib._aprn_search_result = _SearchResult


def load_library(path=None) -> ctypes.CDLL:
    """Load ``libapeiron.so`` (cached) and return the ``ctypes.CDLL``.

    An explicit ``path`` (or a changed ``APRN_LIB``) always (re)loads;
    with ``path=None`` the previously loaded library is returned when there
    is one.
    """
    global _LIB, _LIB_PATH, _LIB_GLOBAL
    if path is None and _LIB is not None:
        env = os.environ.get("APRN_LIB")
        if not env or (_LIB_PATH is not None and str(_LIB_PATH) == env):
            return _LIB
        # APRN_LIB changed since the last load: it always wins, so reload.
    resolved = _resolve_library(path)
    try:
        lib = ctypes.CDLL(resolved)
    except OSError as exc:
        raise ApeironError(
            f"cannot load {resolved!r} — build the project first "
            "(cmake --build build) or point APRN_LIB at libapeiron.so"
        ) from exc
    _bind_prototypes(lib)
    _LIB = lib
    _LIB_PATH = Path(resolved)
    _LIB_GLOBAL = False
    return lib


def ensure_loaded_globally(path=None) -> ctypes.CDLL:
    """Load ``libapeiron.so`` with ``RTLD_GLOBAL`` (cached) and return it.

    The package ``__init__`` calls this *before* importing the nanobind
    extension ``_native``, which links ``libapeiron.so`` as a dependency.
    Pre-loading the library into the process-wide global namespace makes
    the dynamic loader reuse the already-mapped copy (matched by SONAME)
    when ``_native`` is opened — without it, the loader could map a
    *second* copy of the same file, and two mappings would mean two
    superblock states and silent cross-mapping corruption.

    Idempotent: a library already loaded globally (same resolved path) is
    returned as-is.
    """
    global _LIB, _LIB_PATH, _LIB_GLOBAL
    resolved = _resolve_library(path)
    if (_LIB is not None and _LIB_GLOBAL
            and _LIB_PATH is not None and str(_LIB_PATH) == resolved):
        return _LIB
    try:
        lib = ctypes.CDLL(resolved, mode=ctypes.RTLD_GLOBAL)
    except OSError as exc:
        raise ApeironError(
            f"cannot load {resolved!r} — build the project first "
            "(cmake --build build) or point APRN_LIB at libapeiron.so"
        ) from exc
    _bind_prototypes(lib)
    _LIB = lib
    _LIB_PATH = Path(resolved)
    _LIB_GLOBAL = True
    return lib


def _lib() -> ctypes.CDLL:
    if _LIB is None:
        return load_library()
    return _LIB


def library_path() -> Path | None:
    """Path of the loaded shared library, if one was loaded explicitly."""
    return _LIB_PATH


def _search_result_type():
    return _lib()._aprn_search_result


# ============================================================================
# Error helpers
# ============================================================================

def last_error() -> str | None:
    """Text of the most recent ``aprn_last_error()`` on this thread."""
    raw = _lib().aprn_last_error()
    return raw.decode("utf-8", "replace") if raw else None


def _fail(api: str, detail: str | None = None) -> ApeironError:
    err = last_error()
    message = f"{api} failed"
    if detail:
        message += f" ({detail})"
    if err:
        message += f": {err}"
    return ApeironError(message, last_error=err, api=api)


def _keepalive_or_fail(handle, api: str, detail: str):
    if handle is None:
        raise _fail(api, detail)


# ============================================================================
# Arena
# ============================================================================

class Arena:
    """A memory-mapped Apeiron arena file (``aprn_arena_t``).

    Works as a context manager (``with Arena(p) as a: ...``); ``close()``
    releases the C handle exactly once, and every method after ``close()``
    raises :class:`ApeironError`.

    ``size_mb`` and ``entity_capacity`` only apply when creating a new
    file; the defaults match the CLI's ``aprn init`` (256 MiB, 1M
    entities).
    """

    def __init__(self, path, *, size_mb: int = 256,
                 entity_capacity: int = 1_048_576,
                 create: bool = True, read_only: bool = False):
        self.path = str(path)
        self._handle = _lib().aprn_arena_open(
            os.fsencode(self.path), int(size_mb), int(entity_capacity),
            1 if create else 0, 1 if read_only else 0)
        if self._handle is None:
            raise _fail("aprn_arena_open", self.path)
        self._closed = False
        self._sb = None  # lazy superblock view (invalidated on close)

    # -- lifecycle ---------------------------------------------------------

    @property
    def closed(self) -> bool:
        return self._closed or self._handle is None

    def _check_open(self):
        if self.closed:
            raise ApeironError("Arena handle is closed", api="aprn_arena_*")

    def flush(self):
        """Flush dirty pages to disk (``aprn_arena_flush``)."""
        self._check_open()
        _lib().aprn_arena_flush(self._handle)

    def close(self):
        """Close the handle (``aprn_arena_destroy``); idempotent."""
        if not self.closed:
            _lib().aprn_arena_destroy(self._handle)
        self._handle = None
        self._closed = True
        self._sb = None

    def __enter__(self):
        self._check_open()
        return self

    def __exit__(self, *exc):
        self.close()
        return False

    def __repr__(self):
        state = "closed" if self.closed else "open"
        return f"<Arena {self.path!r} {state}>"

    # -- counts -------------------------------------------------------------

    @property
    def entity_count(self) -> int:
        """Number of live entities (``aprn_arena_entity_count``)."""
        self._check_open()
        return int(_lib().aprn_arena_entity_count(self._handle))

    @property
    def capacity(self) -> int:
        """Entity capacity (``aprn_arena_entity_capacity``)."""
        self._check_open()
        return int(_lib().aprn_arena_entity_capacity(self._handle))

    @property
    def embedding_dim(self) -> int:
        """Embedding dimension from the superblock (0 = not set yet)."""
        self._check_open()
        return int(_lib().aprn_arena_embedding_dim(self._handle))

    # -- blob heap ---------------------------------------------------------

    def blob_read(self, offset: int, length: int) -> bytes:
        """Read ``length`` bytes at blob-heap ``offset`` (``aprn_blob_read``).

        Offsets are relative to the blob heap (i.e. relative to the
        superblock's ``blob_heap_offset``), exactly as the C API defines
        them. Raises :class:`ApeironError` when out of bounds.
        """
        self._check_open()
        out = ctypes.c_void_p()
        n = _lib().aprn_blob_read(self._handle, int(offset), int(length),
                                   ctypes.byref(out))
        if n == 0:
            if int(length) == 0:
                return b""
            raise _fail("aprn_blob_read", f"offset={offset} length={length}")
        return ctypes.string_at(out.value, n)

    def get_vector(self, entity_id: int, dim: int | None = None) -> np.ndarray:
        """Return entity ``entity_id``'s embedding as a float32 ndarray copy.

        This is a *copy* by design: the C pointer is only valid while the
        arena handle lives, so handing raw memory to numpy would be unsafe
        after ``close()``. For true zero-copy access use
        :meth:`vector_block`.

        ``dim`` defaults to the arena's persisted ``embedding_dim``.
        """
        self._check_open()
        if dim is None:
            dim = self.embedding_dim
            if dim == 0:
                raise ApeironError(
                    "arena has no embedding_dim yet (no ingest run "
                    "published one); pass dim explicitly",
                    api="aprn_get_vector")
        out = ctypes.POINTER(ctypes.c_float)()
        ok = _lib().aprn_get_vector(self._handle, int(entity_id), int(dim),
                                    ctypes.byref(out))
        if not ok:
            raise _fail("aprn_get_vector", f"entity_id={entity_id} dim={dim}")
        vec = np.empty(int(dim), dtype="<f4")
        ctypes.memmove(vec.ctypes.data,
                            ctypes.cast(out, ctypes.c_void_p).value,
                            int(dim) * 4)
        return vec

    # -- zero-copy views ------------------------------------------------------

    def superblock(self) -> Superblock:
        """Parsed superblock of the arena file (see :mod:`_layout`)."""
        self._check_open()
        if self._sb is None:
            self._sb = read_superblock(self.path)
        return self._sb

    def vector_block(self) -> VectorBlockView:
        """Zero-copy view of the contiguous vector block (see
        :class:`_layout.VectorBlockView`)."""
        self._check_open()
        return VectorBlockView(self.path, self.superblock())

    def text_block(self) -> TextBlockView:
        """Zero-copy view of the persisted text chunks (see
        :class:`_layout.TextBlockView`)."""
        self._check_open()
        return TextBlockView(self.path, self.superblock())


# ============================================================================
# HNSW index
# ============================================================================

class Hnsw:
    """HNSW nearest-neighbour index over an arena (``aprn_hnsw_t``).

    Creating a handle on an arena that already holds an HNSW index (e.g.
    after an ingestion pipeline run) *attaches* to the persisted index:
    ``node_count`` reflects the stored nodes, and those entities must not
    be inserted again. On a fresh arena the constructor initializes a new
    index and ``insert()`` builds it.

    ``M``/``ef_construction``/``ef_search`` of 0 select the C library's
    defaults (16 / 200 / 50).
    """

    def __init__(self, arena: Arena, dim: int, *,
                 M: int = 0, ef_construction: int = 0, ef_search: int = 0):
        arena._check_open()
        self.arena = arena
        self.dim = int(dim)
        self._handle = _lib().aprn_hnsw_create(
            arena._handle, self.dim, int(M), int(ef_construction),
            int(ef_search))
        if self._handle is None:
            raise _fail("aprn_hnsw_create", f"dim={dim}")

    def insert(self, entity_id: int) -> int:
        """Insert an entity into the index; returns the internal node id.

        The entity must already have a vector readable at the canonical
        vector-block position (``aprn_hnsw_insert`` returns
        ``UINT32_MAX`` otherwise, surfaced as :class:`ApeironError`).
        """
        self._check_open()
        node = int(_lib().aprn_hnsw_insert(self._handle, int(entity_id)))
        if node == 0xFFFFFFFF:
            raise _fail("aprn_hnsw_insert", f"entity_id={entity_id}")
        return node

    def search(self, query, k: int) -> list:
        """Return the ``k`` nearest (entity_id, distance) pairs.

        ``query`` is any float sequence of length ``dim`` (list, tuple or
        ndarray); results are sorted by ascending distance, as the C
        library sorts them.
        """
        self._check_open()
        q = np.ascontiguousarray(np.asarray(query, dtype="<f4"))
        if q.ndim != 1 or q.size != self.dim:
            raise ValueError(
                f"query must be a length-{self.dim} vector, got shape {q.shape}")
        k = int(k)
        if k <= 0:
            return []
        result_type = _search_result_type()
        results = (result_type * k)()
        n = int(_lib().aprn_hnsw_search(
            self._handle, q.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            k, results))
        return [(int(results[i].entity_id), float(results[i].distance))
                for i in range(n)]

    @property
    def node_count(self) -> int:
        self._check_open()
        return int(_lib().aprn_hnsw_node_count(self._handle))

    def _check_open(self):
        if self._handle is None:
            raise ApeironError("Hnsw handle is closed", api="aprn_hnsw_*")
        self.arena._check_open()

    def close(self):
        if self._handle is not None:
            _lib().aprn_hnsw_destroy(self._handle)
        self._handle = None

    def __enter__(self):
        self._check_open()
        return self

    def __exit__(self, *exc):
        self.close()
        return False

    def __repr__(self):
        state = "closed" if self._handle is None else "open"
        return f"<Hnsw dim={self.dim} {state}>"


# ============================================================================
# Graph
# ============================================================================

class Graph:
    """An in-memory adjacency structure (``aprn_graph_t``).

    Independent of arenas: use it to describe a graph for CQL execution
    (``cql(query, graph=..., hnsw=...)``).
    """

    def __init__(self, num_nodes: int):
        self._num_nodes = int(num_nodes)
        self._handle = _lib().aprn_graph_create(self._num_nodes)
        if self._handle is None:
            raise _fail("aprn_graph_create", f"num_nodes={num_nodes}")
        self._edges = 0

    def add_edge(self, source: int, target: int,
               weight: float = 1.0, length: float = 1.0):
        """Add a weighted undirected edge (both directions are created)."""
        self._check_open()
        if not (0 <= int(source) < self._num_nodes
               and 0 <= int(target) < self._num_nodes):
            raise ValueError(
                f"edge endpoints must be in [0, {self._num_nodes}), got "
                f"{source} -> {target}")
        _lib().aprn_graph_add_edge(
            self._handle, int(source), int(target),
            float(weight), float(length))
        self._edges += 2  # add_edge creates both directions

    def degree(self, node: int) -> int:
        self._check_open()
        return int(_lib().aprn_graph_degree(self._handle, int(node)))

    @property
    def num_nodes(self) -> int:
        self._check_open()
        return int(_lib().aprn_graph_num_nodes(self._handle))

    @property
    def num_edges(self) -> int:
        """Number of directed edges."""
        self._check_open()
        return int(_lib().aprn_graph_num_edges(self._handle))

    def _check_open(self):
        if self._handle is None:
            raise ApeironError("Graph handle is closed", api="aprn_graph_*")

    def close(self):
        if self._handle is not None:
            _lib().aprn_graph_destroy(self._handle)
        self._handle = None

    def __enter__(self):
        self._check_open()
        return self

    def __exit__(self, *exc):
        self.close()
        return False

    def __repr__(self):
        state = "closed" if self._handle is None else "open"
        return f"<Graph nodes={self._num_nodes} {state}>"


# ============================================================================
# Ingestion pipeline
# ============================================================================

class Pipeline:
    """Ingestion pipeline over an arena (``aprn_pipeline_t``).

    Three embedding providers, chosen by ``mode`` (or the named
    constructors):

      ``"stub"``     — deterministic random vectors, no model needed
      ``"external"`` — shell out to ``command`` (stdin→stdout protocol;
                        add ``--server`` for the persistent length-prefixed
                        mode; see :mod:`apeiron_native.embed_server`)
      ``"file"``     — pre-computed embeddings, served sequentially per chunk

    Defaults follow ``config/apeiron.toml`` (dim 128, chunk 512, graph k 10).
    """

    def __init__(self, arena: Arena, mode: str = "stub", *,
                 command: str | None = None,
                 embeddings_path: str | None = None,
                 embed_dim: int = 128, chunk_size: int = 512,
                 graph_k: int = 10):
        arena._check_open()
        self.arena = arena
        self._mode = mode
        if mode == "stub":
            self._handle = _lib().aprn_pipeline_create_stub(
                arena._handle, int(embed_dim), int(chunk_size),
                int(graph_k))
            api = "aprn_pipeline_create_stub"
        elif mode == "external":
            if not command:
                raise ValueError("mode='external' requires command=...")
            self._handle = _lib().aprn_pipeline_create_external(
                arena._handle, os.fsencode(command), int(embed_dim),
                int(chunk_size), int(graph_k))
            api = "aprn_pipeline_create_external"
        elif mode == "file":
            if not embeddings_path:
                raise ValueError("mode='file' requires embeddings_path=...")
            self._handle = _lib().aprn_pipeline_create_file(
                arena._handle, os.fsencode(str(embeddings_path)),
                int(embed_dim), int(chunk_size), int(graph_k))
            api = "aprn_pipeline_create_file"
        else:
            raise ValueError(f"unknown pipeline mode: {mode!r}")
        if self._handle is None:
            raise _fail(api)

    # -- named constructors ---------------------------------------------------

    @classmethod
    def stub(cls, arena: Arena, embed_dim: int = 128, *,
            chunk_size: int = 512, graph_k: int = 10) -> "Pipeline":
        return cls(arena, "stub", embed_dim=embed_dim, chunk_size=chunk_size,
                 graph_k=graph_k)

    @classmethod
    def external(cls, arena: Arena, command: str, embed_dim: int, *,
                chunk_size: int = 512, graph_k: int = 10) -> "Pipeline":
        return cls(arena, "external", command=command, embed_dim=embed_dim,
                 chunk_size=chunk_size, graph_k=graph_k)

    @classmethod
    def file(cls, arena: Arena, embeddings_path, embed_dim: int = 0, *,
            chunk_size: int = 512, graph_k: int = 10) -> "Pipeline":
        """``embed_dim=0`` accepts whatever the embeddings file declares."""
        return cls(arena, "file", embeddings_path=str(embeddings_path),
                 embed_dim=embed_dim, chunk_size=chunk_size, graph_k=graph_k)

    # -- ingestion -----------------------------------------------------------

    def ingest_file(self, path) -> tuple:
        """Ingest a file; returns ``(chunks_created, hnsw_nodes)``.

        The pipeline writes vectors, text chunks and the text offset table to
        the arena, allocates one entity per chunk, inserts everything into
        the HNSW index and publishes ``embedding_dim`` to the superblock.
        """
        self._check_open()
        chunks = ctypes.c_uint32()
        nodes = ctypes.c_uint32()
        rc = _lib().aprn_pipeline_ingest_file(
            self._handle, os.fsencode(str(path)),
            ctypes.byref(chunks), ctypes.byref(nodes))
        if rc != 0:
            raise _fail("aprn_pipeline_ingest_file", str(path))
        return int(chunks.value), int(nodes.value)

    @property
    def mode(self) -> str:
        return self._mode

    def _check_open(self):
        if self._handle is None:
            raise ApeironError("Pipeline handle is closed",
                               api="aprn_pipeline_*")
        self.arena._check_open()

    def close(self):
        if self._handle is not None:
            _lib().aprn_pipeline_destroy(self._handle)
        self._handle = None

    def __enter__(self):
        self._check_open()
        return self

    def __exit__(self, *exc):
        self.close()
        return False

    def __repr__(self):
        state = "closed" if self._handle is None else "open"
        return f"<Pipeline mode={self._mode!r} {state}>"


# ============================================================================
# CQL
# ============================================================================

#: Effect names accepted by ``cql(effects=...)`` and their C ABI bits
#: (``APRN_EFFECT_*`` in apeiron_c.h; spec v1.1 INT-02 / T17).
EFFECTS = {
    "session_graph": 0x01,   # changes the in-memory graph (PREDICT)
    "labels": 0x02,          # replaces derived labels (COMMUNITY, MAPPER, HOMOLOGY)
    "arena_write": 0x04,     # curation / DML on the arena
    "file_export": 0x08,     # creates or overwrites a file (EXPORT ... INTO)
}


def effect_mask(effects) -> int:
    """The C ABI bit mask for an iterable of effect names."""
    if isinstance(effects, str):
        raise TypeError("effects must be an iterable of names, not a string")
    mask = 0
    for name in effects:
        bit = EFFECTS.get(str(name))
        if bit is None:
            raise ValueError(f"unknown effect {name!r}; expected one of "
                             f"{', '.join(sorted(EFFECTS))}")
        mask |= bit
    return mask


def cql(query: str, graph: Graph | None = None,
       hnsw: Hnsw | None = None, effects=None) -> str:
    """Execute a CQL query string; returns the formatted result text.

    ``effects`` (an iterable of names from ``EFFECTS``) limits what the
    statement may change: one that may have any other effect is refused
    before it runs, with an ``"Error: "`` reply. ``None`` (the default)
    permits every effect, as before; an empty iterable allows inspection
    only.

    ``graph`` may be ``None`` for HELP/STATS. Passing ``hnsw`` (created
    from the same arena the graph describes) wires the executor for the
    vector-aware statements (NEAREST, HOMOLOGY, SEARCH snippets). The
    result buffer is released with ``aprn_free_string``.

    SEARCH additionally needs a text→vector embedding callback the C ABI
    does not provide yet; SEARCH over this binding fails gracefully with
    "No embedding provider available" (a nanobind upgrade path; see the
    package docstring).
    """
    gh = graph._handle if graph is not None else None
    hh = hnsw._handle if hnsw is not None else None
    if effects is None:
        ptr = _lib().aprn_cql_execute(query.encode("utf-8"), gh, hh)
    else:
        ptr = _lib().aprn_cql_execute_effects(query.encode("utf-8"), gh, hh,
                                              effect_mask(effects))
    if ptr is None:
        raise _fail("aprn_cql_execute", query[:60])
    return _take_string(ptr)


def _take_string(ptr) -> str:
    """Decode and release a string the C side malloc'd."""
    try:
        # The C side mallocs size+1 and copies a NUL-terminated c_str, so
        # c_char_p's NUL-scan is well-defined here.
        raw = ctypes.cast(ptr, ctypes.c_char_p).value
        return raw.decode("utf-8", "replace") if raw else ""
    finally:
        _lib().aprn_free_string(ptr)


# ============================================================================
# Sessions (spec v1.1 API-03 / T21)
# ============================================================================

class Session:
    """An arena session (``aprn_session_t``): the native resolver the CLI
    and nanobind ``ArenaSession`` use for row identity, liveness, the
    stored graph and its source, so all report the same ``graph_source``
    and ``generation`` for one file.

    ``effects`` (names from ``EFFECTS``) is the default permitted set for
    :meth:`cql`; ``None`` permits everything, ``()`` inspection only.
    """

    def __init__(self, path, *, read_only: bool = True, graph_k: int = 0,
                 effects=None, embed_cmd: str | None = None,
                 embed_model: str | None = None):
        self._mask = 0x0F if effects is None else effect_mask(effects)
        self.path = str(path)
        lib = _lib()
        if embed_cmd or embed_model:
            # An encoder for SEARCH: the shell command `aprn --embed-cmd`
            # takes (ABI 1.1).
            if not hasattr(lib, "aprn_session_open_ex"):
                raise ApeironError("this libapeiron has no aprn_session_open_ex (ABI 1.1)",
                                   api="aprn_session_open_ex")
            self._handle = lib.aprn_session_open_ex(
                self.path.encode("utf-8"), 1 if read_only else 0, int(graph_k),
                None if embed_cmd is None else embed_cmd.encode("utf-8"),
                None if embed_model is None else embed_model.encode("utf-8"))
        else:
            self._handle = lib.aprn_session_open(
                self.path.encode("utf-8"), 1 if read_only else 0, int(graph_k))
        if self._handle is None:
            raise _fail("aprn_session_open", self.path)

    def _check_open(self):
        if self._handle is None:
            raise ApeironError("Session is closed", api="aprn_session_*")

    def cql(self, query: str, *, effects=None, json: bool = False) -> str:
        """Run one statement; the text reply (``"Error: "`` on failure),
        or the ``--json`` object text when ``json=True``."""
        self._check_open()
        mask = self._mask if effects is None else effect_mask(effects)
        ptr = _lib().aprn_session_cql(self._handle, query.encode("utf-8"),
                                      mask, 1 if json else 0)
        if ptr is None:
            raise _fail("aprn_session_cql", query[:60])
        return _take_string(ptr)

    def cql_status(self, query: str, *, effects=None, json: bool = False):
        """Run one statement through the typed ABI (spec v1.1 API-02):
        ``(status, status_name, reply)``. 0 ok, 1 degraded, 2 partial,
        negative for errors; the reply is present for failed statements
        too."""
        self._check_open()
        mask = self._mask if effects is None else effect_mask(effects)
        raw = query.encode("utf-8")
        out = ctypes.c_void_p()
        status = _lib().aprn_session_cql_status(self._handle, raw, len(raw), mask,
                                                1 if json else 0, ctypes.byref(out))
        name = _lib().aprn_status_name(status).decode("utf-8")
        if out.value is None:
            raise _fail("aprn_session_cql_status", query[:60])
        return status, name, _take_string(out.value)

    def query(self, query: str, *, effects=None) -> dict:
        """Run one statement; the parsed ``--json`` object."""
        import json as _json
        return _json.loads(self.cql(query, effects=effects, json=True))

    def introspect(self) -> dict:
        """The session's introspection object (``backend`` is ``"c"``)."""
        import json as _json
        self._check_open()
        ptr = _lib().aprn_session_introspect(self._handle)
        if ptr is None:
            raise _fail("aprn_session_introspect", self.path)
        return _json.loads(_take_string(ptr))

    def close(self):
        """Release the session (idempotent)."""
        if self._handle is not None:
            _lib().aprn_session_close(self._handle)
        self._handle = None

    def __enter__(self):
        self._check_open()
        return self

    def __exit__(self, *exc):
        self.close()
        return False

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass

    def __repr__(self):
        state = "closed" if self._handle is None else "open"
        return f"<Session {self.path!r} {state}>"


# ============================================================================
# Version
# ============================================================================

def version() -> str:
    """The Apeiron version string (e.g. ``"0.9.0"``)."""
    raw = _lib().aprn_version()
    return raw.decode() if raw else "unknown"
