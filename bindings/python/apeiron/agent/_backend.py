"""Arena adapter behind the agent: schema facts, graph, text and CQL.

``ArenaBackend`` is the swappable seam between the agent and
``apeiron_native`` (and through it the ctypes C ABI): the agent only
needs ``schema()`` / ``cql()`` / ``text()`` / ``close()``, so a
future nanobind-backed backend can replace this module without touching
the agent.

Spec v1.1 API-03: the graph comes from the one native resolver. CQL
runs on an ``aprn_session_t`` (``apeiron_native.ctypes_api.Session``),
the same ``ArenaSession`` the CLI and nanobind open: live rows, the
verified edge store (a store that fails verification is withheld, not
replayed), the k-NN rebuild for legacy arenas, text and vectors. So the
agent reports the same ``graph_source``, ``generation`` and answers as
``aprn cql -f`` (see :meth:`ArenaBackend.introspect`).

The arena is opened read-only: the agent never mutates the file. Schema
facts (registered components, capacity, the persisted HNSW header) and
chunk text are still read through the ctypes ``Arena`` handle.
"""

from __future__ import annotations

import struct
from typing import Protocol

from apeiron_native import ctypes_api as ap
from apeiron_native.ctypes_api import ApeironError

from ._schema import ComponentInfo, SchemaContext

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
        # knn_rebuild_cap is accepted for compatibility and ignored: the
        # session rebuilds a legacy arena's k-NN graph like the CLI does.
        del knn_rebuild_cap
        self._session = ap.Session(self.path, read_only=True,
                                   graph_k=int(graph_k),
                                   effects=self.effects)
        self._arena = ap.Arena(self.path, read_only=True, create=False)
        self._sb = self._arena.superblock()
        self._info = self._session.introspect()
        self._text = None          # TextBlockView once fetched
        self._text_tried = False

    # -- lifecycle ---------------------------------------------------------

    def _check_open(self):
        if self._closed:
            raise ApeironError("ArenaBackend is closed",
                               api="aprn_arena_*")

    def close(self):
        """Release the session and arena handles (idempotent)."""
        if self._closed:
            return
        self._closed = True
        self._session.close()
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
        return int(self._info["nodes"])

    @property
    def edge_count(self) -> int:
        """Serving-graph directed adjacency count (two per linked pair)."""
        self._check_open()
        return 2 * int(self._info["edges"])

    @property
    def hnsw_nodes(self) -> int:
        """Persisted HNSW node count (0 when the arena has no index)."""
        self._check_open()
        header = self._hnsw_header()
        return header["node_count"] if header is not None else 0

    def introspect(self) -> dict:
        """The native session's introspection (spec API-03): backend
        ``"c"``, ``graph_source``, ``generation``, counts and
        capabilities — what ``aprn cql -f ARENA --introspect`` prints."""
        self._check_open()
        self._info = self._session.introspect()
        return dict(self._info)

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
            edge_types_present=tuple(self._info["edge_types"]),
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
        return self._session.cql(statement)
