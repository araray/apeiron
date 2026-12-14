"""Arena adapter behind the agent: schema facts, graph, text and CQL.

``ArenaBackend`` is the swappable seam between the agent and
``apeiron_native`` (and through it the ctypes C ABI): the agent only
needs ``schema()`` / ``cql()`` / ``text()`` / ``close()``, so a
future nanobind-backed backend can replace this module without touching
the agent.

Graph construction mirrors ``ArenaSession`` exactly, so CQL sees the
same graph the C++ CLI serves:

  - live entities are read from the persisted bitmask, ascending; graph
    node i is the position of live entity i in that list (the same
    convention ``aprn_cql_execute`` applies when translating HNSW
    results);
  - a populated edge store (graph-region tail) is the preferred edge
    source — its records already carry graph node ids, weight,
    conductivity, length and type, and are replayed through the new
    ``aprn_graph_add_edge_full`` C entry point (``apeiron_native``'s
    ``Graph.add_edge`` cannot carry type or conductivity);
  - with no store, the historical HNSW k-NN rebuild (weight =
    1/(1+distance), length = distance, type HNSW) stands in, capped
    at ``knn_rebuild_cap`` live entities to bound the rebuild cost.

The arena is opened read-only: the agent never mutates, so legacy
arenas are never migrated and HNSW is only attached when a persisted
index header is actually present (``aprn_hnsw_create`` would otherwise
initialize — write! — a fresh index).
"""

from __future__ import annotations

import ctypes
import struct
from typing import Protocol

from apeiron_native import ctypes_api as ap
from apeiron_native.ctypes_api import ApeironError

from ._schema import ComponentInfo, SchemaContext, edge_type_name

# Superblock tail, bytes 160..224 — the fields apeiron_native's
# Superblock dataclass stops before (it parses the first 160 bytes):
# edge_store_offset, edge_store_capacity, edge_store_used, edge_count,
# sb_epoch, sb_checksum, backup_sb_offset, edge_record_size, sb_flags.
_SB_TAIL_OFFSET = 160
_SB_TAIL_FORMAT = "<QQQQQQQII"
assert struct.calcsize(_SB_TAIL_FORMAT) == 64

# EdgeStore record (core/EdgeStore.hpp, 24 bytes): src, dst, weight,
# conductivity, length, type, pad.  src/dst are graph node ids.
_EDGE_RECORD_FORMAT = "<IIfffB3x"
_EDGE_RECORD_SIZE = struct.calcsize(_EDGE_RECORD_FORMAT)
assert _EDGE_RECORD_SIZE == 24

# ComponentRegistry entry (core/ComponentRegistry.hpp, 64 bytes):
# name[32] NUL-terminated, element_size, element_alignment,
# array_offset, array_size, flags (bit 0 = registered), reserved.
_REGISTRY_ENTRY_FORMAT = "<32sIIQQII"
_REGISTRY_ENTRY_SIZE = struct.calcsize(_REGISTRY_ENTRY_FORMAT)
assert _REGISTRY_ENTRY_SIZE == 64
_REGISTRY_FLAG_REGISTERED = 1 << 0

# HNSW header (256 bytes at the graph-region start, core/HNSWIndex.hpp):
# magic u32@0, node_count u32@8, dim u32@28.
_HNSW_MAGIC = 0x57534E48
_HNSW_HEADER_SIZE = 256

# core::EdgeType numeric codes — the same codes aprn_graph_add_edge_full
# takes on the wire.
_EDGE_TYPE_HNSW = 1

_ERROR_PREFIX = "Error: "


class ArenaBackendProtocol(Protocol):
    """The surface the agent needs from a backend."""

    def schema(self) -> SchemaContext: ...

    def cql(self, statement: str) -> str: ...

    def text(self, entity_id: int) -> "str | None": ...

    def close(self) -> None: ...


class ArenaBackend:
    """Read-only serving adapter for one arena file."""

    def __init__(self, arena_path, *, graph_k: int = 10,
                 knn_rebuild_cap: int = 20000, effects=()):
        # Spec v1.1 INT-02: agent turns default to inspection. Anything a
        # statement may change — the working graph, labels, the arena, a
        # file — must be granted here by the caller (names from
        # apeiron_native.ctypes_api.EFFECTS); the engine refuses the rest
        # before running it. Checked now, so a bad name fails at once.
        ap.effect_mask(effects)
        self.effects = frozenset(str(e) for e in effects)
        self.path = str(arena_path)
        self._closed = False
        self._arena = ap.Arena(self.path, read_only=True, create=False)
        self._sb = self._arena.superblock()
        self._tail = self._read_sb_tail()
        self._live = self._live_entities()
        self._graph = ap.Graph(len(self._live))
        self._hnsw = self._attach_hnsw()
        self._edge_types_present: tuple = ()
        self._build_graph(graph_k=int(graph_k),
                          knn_rebuild_cap=int(knn_rebuild_cap))
        self._text = None          # TextBlockView once fetched
        self._text_tried = False

    # -- lifecycle ---------------------------------------------------------

    def _check_open(self):
        if self._closed:
            raise ApeironError("ArenaBackend is closed",
                               api="aprn_arena_*")

    def close(self):
        """Release the HNSW, graph and arena handles (idempotent)."""
        if self._closed:
            return
        self._closed = True
        if self._hnsw is not None:
            self._hnsw.close()
            self._hnsw = None
        self._graph.close()
        self._graph = None
        self._arena.close()

    def __enter__(self):
        self._check_open()
        return self

    def __exit__(self, *exc):
        self.close()
        return False

    def __repr__(self):
        state = "closed" if self._closed else "open"
        return f"<ArenaBackend {self.path!r} {state}>"

    # -- raw file reads ------------------------------------------------------

    def _read_at(self, offset: int, length: int) -> bytes:
        """Raw bytes at a file-absolute offset (superblock-region reads).

        ``Arena.blob_read`` is blob-heap-relative, so the superblock
        tail, bitmask, registry and edge store are read straight from
        the file, exactly like apeiron_native._layout does.
        """
        self._check_open()
        with open(self.path, "rb") as fh:
            fh.seek(offset)
            data = fh.read(length)
        if len(data) != length:
            raise ApeironError(
                f"truncated read at offset {offset}: got {len(data)} "
                f"of {length} bytes")
        return data

    def _read_sb_tail(self):
        """Parse superblock bytes 160..224 (see _SB_TAIL_FORMAT)."""
        fields = struct.unpack(
            _SB_TAIL_FORMAT,
            self._read_at(_SB_TAIL_OFFSET,
                          struct.calcsize(_SB_TAIL_FORMAT)))
        names = ("edge_store_offset", "edge_store_capacity",
                 "edge_store_used", "edge_count", "sb_epoch",
                 "sb_checksum", "backup_sb_offset", "edge_record_size",
                 "sb_flags")
        return dict(zip(names, fields))

    def _live_entities(self) -> list:
        """Ascending live entity ids, from the persisted bitmask.

        Entity id = word*64 + bit, LSB-first within each u64 word — the
        same encoding EntityManager uses.  Graph node ids are positions
        in this list.
        """
        sb = self._sb
        if sb.bitmask_size == 0 or sb.bitmask_size % 8 != 0:
            return list(range(sb.entity_count))
        words = struct.unpack(
            f"<{sb.bitmask_size // 8}Q",
            self._read_at(sb.bitmask_offset, sb.bitmask_size))
        live = []
        for w, word in enumerate(words):
            while word:
                low = word & -word          # lowest set bit
                live.append(w * 64 + low.bit_length() - 1)
                word ^= low
        return live

    def _hnsw_header(self):
        """Persisted HNSW header facts, or None when there is no index."""
        sb = self._sb
        if sb.graph_size < _HNSW_HEADER_SIZE:
            return None
        raw = self._read_at(sb.graph_offset, 32)
        (magic,) = struct.unpack_from("<I", raw, 0)
        if magic != _HNSW_MAGIC:
            return None
        (node_count,) = struct.unpack_from("<I", raw, 8)
        (dim,) = struct.unpack_from("<I", raw, 28)
        if node_count == 0 or dim == 0:
            return None
        return {"node_count": node_count, "dim": dim}

    def _attach_hnsw(self):
        """Attach to the persisted HNSW index, or None when absent.

        The header is validated up front: ``aprn_hnsw_create`` on an
        arena without an index would *initialize* one — a write this
        read-only open must never trigger.
        """
        self._check_open()
        header = self._hnsw_header()
        if header is None:
            return None
        dim = self._sb.embedding_dim or header["dim"]
        if dim == 0:
            return None
        try:
            return ap.Hnsw(self._arena, dim)
        except ApeironError:
            return None

    # -- graph construction -------------------------------------------------

    def _bind_add_edge_full(self):
        """Bind ``aprn_graph_add_edge_full`` on the shared CDLL.

        apeiron_native.Graph.add_edge stops at weight/length — it cannot
        carry the persisted type and conductivity — so the loaders call
        the C entry point directly through the same library handle
        ``apeiron_native.load_library()`` returns.
        """
        fn = ap.load_library().aprn_graph_add_edge_full
        fn.argtypes = [ctypes.c_void_p,
                       ctypes.c_uint32, ctypes.c_uint32,
                       ctypes.c_float, ctypes.c_float, ctypes.c_float,
                       ctypes.c_uint8]
        fn.restype = None
        return fn

    def _build_graph(self, *, graph_k: int, knn_rebuild_cap: int):
        """Edge store first; HNSW k-NN rebuild as the fallback."""
        tail = self._tail
        n = len(self._live)
        if tail["edge_store_offset"] and tail["edge_store_capacity"] \
                and tail["edge_count"]:
            self._load_edge_store()
        elif n and n <= knn_rebuild_cap and self._hnsw is not None:
            self._rebuild_knn(graph_k)
        # else: no edge source — the graph stays edge-less and the
        # schema says so; node-only queries still work.

    def _load_edge_store(self):
        """Replay persisted edge records into the serving graph.

        Records are directed half-edges; replaying them through the
        undirected ``aprn_graph_add_edge_full`` makes a one-sided
        record link both ways (Graph's per-target guard collapses the
        symmetric pairs).  Arena-written stores only ever hold symmetric
        pairs, so this only matters for hand-edited files.
        """
        tail = self._tail
        count = int(tail["edge_count"])
        record_size = int(tail["edge_record_size"]) or _EDGE_RECORD_SIZE
        raw = self._read_at(tail["edge_store_offset"],
                            count * record_size)
        add_full = self._bind_add_edge_full()
        n = len(self._live)
        seen = set()
        for i in range(count):
            src, dst, weight, conductivity, length, etype = \
                struct.unpack_from(_EDGE_RECORD_FORMAT, raw, i * record_size)
            if src >= n or dst >= n:
                continue    # stale record from before an entity removal
            seen.add(etype)
            add_full(self._graph._handle, src, dst, weight, length,
                     conductivity, etype)
        self._edge_types_present = tuple(sorted(
            {edge_type_name(t) for t in seen}))

    def _rebuild_knn(self, graph_k: int):
        """HNSW k-NN rebuild, mirroring ArenaSession's fallback path.

        A cap on live entities bounds the rebuild cost on huge arenas;
        beyond it the graph serves no edges (the schema reports zero).
        """
        add_full = self._bind_add_edge_full()
        hnsw = self._hnsw
        pos = {eid: i for i, eid in enumerate(self._live)}
        n = len(self._live)
        for i, eid in enumerate(self._live):
            try:
                vec = self._arena.get_vector(eid)
            except ApeironError:
                continue    # live entity without a vector
            for hit_eid, dist in hnsw.search(vec, graph_k):
                j = pos.get(hit_eid)
                if j is None or j == i or j >= n:
                    continue
                add_full(self._graph._handle, i, j,
                        1.0 / (1.0 + dist), float(dist), 1.0,
                        _EDGE_TYPE_HNSW)
        self._edge_types_present = ("HNSW",)

    # -- agent-facing surface ------------------------------------------------

    @property
    def entity_count(self) -> int:
        """Live entity count."""
        self._check_open()
        return self._arena.entity_count

    @property
    def node_count(self) -> int:
        """Serving-graph node count (== live entities)."""
        self._check_open()
        return self._graph.num_nodes

    @property
    def edge_count(self) -> int:
        """Serving-graph directed adjacency count."""
        self._check_open()
        return self._graph.num_edges

    @property
    def hnsw_nodes(self) -> int:
        """Persisted HNSW node count (0 when the arena has no index)."""
        self._check_open()
        return self._hnsw.node_count if self._hnsw is not None else 0

    def _registered_components(self) -> tuple:
        sb = self._sb
        if sb.registry_size == 0:
            return ()
        slots = sb.registry_size // _REGISTRY_ENTRY_SIZE
        raw = self._read_at(sb.registry_offset, sb.registry_size)
        out = []
        for i in range(slots):
            (name_raw, element_size, _alignment, _array_offset,
             array_size, flags, _reserved) = struct.unpack_from(
                _REGISTRY_ENTRY_FORMAT, raw, i * _REGISTRY_ENTRY_SIZE)
            if not flags & _REGISTRY_FLAG_REGISTERED:
                continue
            name = name_raw.split(b"\0", 1)[0].decode("utf-8", "replace")
            elements = array_size // element_size if element_size else 0
            out.append(ComponentInfo(name=name, element_size=element_size,
                                    elements=elements))
        return tuple(out)

    def _has_text(self) -> bool:
        view = self._text_view()
        return view is not None and len(view) > 0

    def _text_view(self):
        if not self._text_tried:
            self._text_tried = True
            try:
                self._text = self._arena.text_block()
            except ApeironError:
                self._text = None    # no persisted text offset table
        return self._text

    def text(self, entity_id: int):
        """Persisted chunk text of one entity, or None when unavailable."""
        view = self._text_view()
        if view is None:
            return None
        try:
            return view.entity_text(int(entity_id))
        except ApeironError:
            return None

    def schema(self) -> SchemaContext:
        """Facts about this arena for the translation prompt."""
        header = self._hnsw_header()
        dim = self._sb.embedding_dim
        if dim == 0 and header is not None:
            dim = header["dim"]
        return SchemaContext(
            entity_count=self.entity_count,
            entity_capacity=self._sb.entity_capacity,
            embedding_dim=dim,
            components=self._registered_components(),
            node_count=self.node_count,
            edge_count=self.edge_count,
            edge_types_present=self._edge_types_present,
            hnsw_nodes=self.hnsw_nodes,
            has_text=self._has_text(),
        )

    def cql(self, statement: str) -> str:
        """Execute one CQL statement; returns the executor's text reply.

        Only the effects granted at construction are permitted; a
        statement that may change anything else is refused before it runs.

        Failed statements come back as text starting with ``"Error: "``,
        exactly what the shell prints — the agent's validator loop keys on
        the same prefix.
        """
        self._check_open()
        return ap.cql(statement, graph=self._graph, hnsw=self._hnsw,
                      effects=self.effects)
