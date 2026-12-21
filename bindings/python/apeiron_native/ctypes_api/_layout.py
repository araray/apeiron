"""Pure-Python readers for the Apeiron arena on-disk layout.

This module derives every offset from the repository's own headers, which pin
the layouts with ``static_assert``s — nothing is guessed:

  - ``include/apeiron/core/Superblock.hpp`` — the file starts with a
    4096-byte superblock at offset 0.  Field order (all little-endian,
    naturally aligned):

    =========  ===============================================
    byte off   field
    =========  ===============================================
        0      u32 magic            (0x4E525041, "APRN")
        4      u32 version          (1; 2 with symmetric edge records; 3 once
                                      the edge store has an image offset and digest)
        8      u64 creation_timestamp
       16      u64 entity_capacity
       24      u64 entity_count
       32      u64 free_list_head
       40      u64 bitmask_offset / 48 u64 bitmask_size
       56      u64 registry_offset / 64 u64 registry_size
       72      u64 dense_arrays_offset / 80 u64 dense_arrays_size
       88      u64 graph_offset      / 96 u64 graph_size
      104      u64 graph_used
      112      u64 blob_heap_offset / 120 u64 blob_heap_size
      128      u64 blob_heap_used
      136      u32 embedding_dim
      140      u32 text_offset_count
      144      u64 text_offset_table    (blob-heap-relative)
      152      u64 vector_base_offset  (blob-heap-relative;
                                        static_assert pins 152)
    =========  ===============================================

  - ``src/core/HyperArena.cpp`` — blob-heap offsets are *relative*:
    ``blob_read(offset)`` resolves to absolute file offset
    ``blob_heap_offset + offset``.  So entity ``e``'s vector lives at
    absolute ``blob_heap_offset + vector_base_offset + e*dim*4`` — the
    exact formula ``aprn_get_vector`` uses
    (``src/bindings/apeiron_c.cpp``).

  - ``include/apeiron/core/HNSWIndex.hpp`` — the graph region starts with
    a 256-byte ``HNSWHeader`` (magic 0x57534E48, ``node_count`` at +8,
    ``M0`` at +20), followed by node entries of
    ``sizeof(HNSWNodeMeta) + M0*4 = 16 + M0*4`` bytes whose first field
    is the ``u64 entity_id``.  Ingestion inserts one node per chunk in
    chunk order, so HNSW node ``i`` == text table entry ``i``.

  - ``src/systems/Ingest.cpp`` — each ingest run appends
    ``[vector block][text chunks][offset table]`` to the blob heap and
    republishes ``vector_base_offset``/``text_offset_*`` (last writer
    wins), exactly as ``aprn index`` documents for its own writes.

Zero-copy mechanism
------------------
A single whole-file ``np.memmap`` (``mode="r"``, offset 0) is opened per
view, and every region is exposed as a strided ``np.ndarray`` sharing
that same mapping (``np.ndarray(..., buffer=memmap, offset=...)``).
``np.memmap`` itself cannot be used per region: it requires page-aligned
data offsets and blob-heap offsets are arbitrary byte positions.  The
resulting views are read-only, share the mmap (``np.shares_memory`` is
true), and page in lazily — no copying.

Text access by *entity id* (rather than chunk index) needs the
node→entity mapping, which is read from the HNSW region as described
above; when that region is absent or fails validation the view reports
"not derivable" instead of guessing.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ._errors import ApeironError

__all__ = [
    "Superblock",
    "VectorBlockView",
    "TextBlockView",
    "read_superblock",
    "read_hnsw_entity_ids",
]

SUPERBLOCK_SIZE = 4096
ARENA_MAGIC = 0x4E525041          # "APRN" little-endian (Types.hpp)
HNSW_MAGIC = 0x57534E48           # "HNSW" little-endian (HNSWIndex.hpp)
HNSW_HEADER_SIZE = 256              # static_assert(sizeof(HNSWHeader))
HNSW_NODE_META_SIZE = 16            # static_assert(sizeof(HNSWNodeMeta))

# Superblock.hpp field order; sizes/offsets documented in the module
# docstring above. struct.calcsize() == 160 as the header's own byte
# accounting demands (16 + 24 + 96 + 16 + 8).
_SB_FORMAT = "<IIQ" + "QQQ" + "Q" * 12 + "IIQ" + "Q"
assert struct.calcsize(_SB_FORMAT) == 160

# TextOffsetEntry (Ingest.cpp): u64 offset, u32 length, u32 pad = 16 bytes.
_TEXT_ENTRY_FORMAT = "<QII"
assert struct.calcsize(_TEXT_ENTRY_FORMAT) == 16


@dataclass(frozen=True)
class Superblock:
    """Parsed, validated superblock of an arena file."""
    magic: int
    version: int
    creation_timestamp: int
    entity_capacity: int
    entity_count: int
    free_list_head: int
    bitmask_offset: int
    bitmask_size: int
    registry_offset: int
    registry_size: int
    dense_arrays_offset: int
    dense_arrays_size: int
    graph_offset: int
    graph_size: int
    graph_used: int
    blob_heap_offset: int
    blob_heap_size: int
    blob_heap_used: int
    embedding_dim: int
    text_offset_count: int
    text_offset_table: int
    vector_base_offset: int


def parse_superblock(data) -> Superblock:
    """Parse and validate the first 4096 bytes of an arena file."""
    if len(data) < SUPERBLOCK_SIZE:
        raise ApeironError(
            f"not an arena file: {len(data)} bytes read, superblock needs "
            f"{SUPERBLOCK_SIZE}")
    sb = Superblock(*struct.unpack_from(_SB_FORMAT, data, 0))
    if sb.magic != ARENA_MAGIC:
        raise ApeironError(
            f"bad arena magic 0x{sb.magic:08X} (expected "
            f"0x{ARENA_MAGIC:08X})")
    # Versions 2 and 3 differ only in the edge store, which this reader
    # does not touch (vectors and text are laid out the same).
    if sb.version not in (1, 2, 3):
        raise ApeironError(f"unsupported arena version {sb.version}")
    return sb


def read_superblock(path) -> Superblock:
    """Read and parse the superblock of the arena file at ``path``."""
    with open(path, "rb") as fh:
        return parse_superblock(fh.read(SUPERBLOCK_SIZE))


class _MappedFile:
    """One whole-file read-only ``np.memmap`` + zero-copy strided views.

    ``np.memmap`` requires the data offset to be a multiple of the mmap
    granularity, and blob-heap offsets are arbitrary, so the whole file
    is mapped once at offset 0 and every view is an ``np.ndarray``
    sharing that same mapping.  Views are read-only.
    """

    def __init__(self, path):
        self.path = str(path)
        self.raw = np.memmap(self.path, dtype=np.uint8, mode="r")

    def view(self, dtype, offset: int, shape, strides=None):
        return np.ndarray(shape, dtype=dtype, buffer=self.raw,
                         offset=int(offset), strides=strides)


# ============================================================================
# HNSW node metadata (entity-id mapping)
# ============================================================================

def read_hnsw_entity_ids(path, sb: Superblock) -> list:
    """Entity ids of the persisted HNSW nodes, in node order.

    Returns ``[]`` when the arena has no HNSW region yet.  Raises
    :class:`ApeironError` only for a present-but-corrupt header, so
    callers can treat "empty" and "missing" alike and never get silently
    wrong ids.
    """
    if sb.graph_size < HNSW_HEADER_SIZE + HNSW_NODE_META_SIZE:
        return []
    mf = _MappedFile(path)
    header = mf.view(np.uint8, sb.graph_offset, (HNSW_HEADER_SIZE,))
    magic = int(struct.unpack_from("<I", bytes(header[:4]), 0)[0])
    if magic == 0:
        return []  # no index built yet
    if magic != HNSW_MAGIC:
        raise ApeironError(
            f"bad HNSW magic 0x{magic:08X} at graph offset "
            f"{sb.graph_offset} (expected 0x{HNSW_MAGIC:08X})")
    max_nodes, node_count = struct.unpack_from("<II", bytes(header[4:12]))
    m0 = struct.unpack_from("<H", bytes(header[20:22]))[0]
    if m0 == 0 or node_count > max_nodes:
        raise ApeironError(
            f"implausible HNSW header (M0={m0}, node_count={node_count}, "
            f"max_nodes={max_nodes})")
    entry_size = HNSW_NODE_META_SIZE + 4 * int(m0)
    if entry_size % 8 != 0:
        # M0 = 2*M is always even in Apeiron, so this indicates a foreign
        # or corrupt region — refuse instead of guessing.
        raise ApeironError(f"HNSW node entry size {entry_size} misaligned")
    # entity_id is the first field of each node entry; entry_size is a
    # multiple of 8 so a u64-strided view covers exactly the ids.
    stride_qwords = entry_size // 8
    ids = mf.view("<u8", sb.graph_offset + HNSW_HEADER_SIZE,
                 (int(node_count),), strides=(entry_size,))
    return [int(eid) for eid in ids]


# ============================================================================
# Vector block
# ============================================================================

class VectorBlockView:
    """Zero-copy view over the arena's contiguous vector block.

    Entity ``e``'s vector is exposed at
    ``blob_heap_offset + vector_base_offset + e * dim * 4`` — the same
    formula ``aprn_get_vector`` uses, so rows fetched from this view
    compare byte-equal with the library (a test asserts that).

    Notes on scope (both inherited from the C API's own conventions):

      - ``vector_base_offset`` is republished by every ingest/index run
        (last writer wins).  The view therefore exposes the most recent
        run's block, like the C API does.
      - When a run's entity ids did not start at 0 (recycled ids), the
        published base keeps the formula valid only for that run's id
        range; leading rows of the view may belong to older blob data.
        ``entity_ids`` gives the exact live mapping; prefer it when in
        doubt.
    """

    def __init__(self, path, sb: Superblock):
        if sb.embedding_dim == 0:
            raise ApeironError(
                "arena has no embedding_dim set (no ingest run published "
                "one); nothing to view")
        self.superblock = sb
        self.dim = int(sb.embedding_dim)
        self.vec_bytes = self.dim * 4

        end_blob = _vector_block_end_blob(path, sb, self.vec_bytes)
        rows = (end_blob - sb.vector_base_offset) // self.vec_bytes
        self.count = max(rows, 0)
        # Absolute file offset of entity 0's row in the current formula.
        self.file_offset = sb.blob_heap_offset + sb.vector_base_offset

        self._map = _MappedFile(path)
        self._array = self._map.view("<f4", self.file_offset,
                                    (self.count, self.dim))

    def __getitem__(self, entity_id: int):
        """Zero-copy 1-D float32 row for ``entity_id``."""
        eid = int(entity_id)
        if not 0 <= eid < self.count:
            raise IndexError(
                f"entity_id {eid} outside vector block "
                f"[0, {self.count})")
        return self._array[eid]

    def block(self, start: int = 0, count: int | None = None):
        """Zero-copy 2-D float32 view of ``count`` rows from ``start``."""
        start = int(start)
        if count is None:
            count = self.count - start
        count = int(count)
        if not (0 <= start <= self.count and 0 <= count <= self.count - start):
            raise ValueError(f"block({start}, {count}) out of range")
        return self._array[start:start + count]

    @property
    def entity_ids(self) -> list:
        """Entity ids held by the HNSW index, in node order.

        Empty when no index exists.  For arenas produced by one ingest
        run with fresh ids this is ``[0, 1, ..., n-1]``.
        """
        return read_hnsw_entity_ids(self._map.path, self.superblock)

    def __len__(self):
        return self.count

    def __repr__(self):
        return (f"<VectorBlockView dim={self.dim} count={self.count} "
                f"at file offset {self.file_offset}>")


def _vector_block_end_blob(path, sb: Superblock, vec_bytes: int) -> int:
    """Blob-relative end of the vector block (start of the text region).

    Ingest layout is ``[vector block][text chunks][offset table]`` per
    run, so the text region's start pins the vector block's end.  When no
    text table exists (vector-only writes), fall back to the blob-heap
    high-water mark.
    """
    text_base = _text_base_blob(path, sb, vec_bytes)
    if text_base is not None:
        return text_base
    return sb.blob_heap_used


def _text_base_blob(path, sb: Superblock, vec_bytes: int):
    """Blob-relative start of the text region, or ``None`` if absent.

    Derived from the offset table itself, exactly as ``aprn_cql_execute``
    does: the last entry's end pins the region start relative to the
    table.  (Ingest writes regions back to back, so
    ``text_offset_table - (last.offset + last.length)`` is the base;
    this stays correct even when a later run moved the vector block.)
    The vector-block formula is the fallback, mirroring the C code.
    """
    if sb.text_offset_count == 0 or sb.text_offset_table == 0:
        return None
    with open(path, "rb") as fh:
        fh.seek(sb.blob_heap_offset + sb.text_offset_table)
        raw = fh.read(sb.text_offset_count * 16)
    if len(raw) != sb.text_offset_count * 16:
        raise ApeironError("truncated text offset table")
    last_offset, last_length = struct.unpack_from(
        _TEXT_ENTRY_FORMAT, raw, (sb.text_offset_count - 1) * 16)[:2]
    text_end = last_offset + last_length
    if text_end <= sb.text_offset_table:
        return sb.text_offset_table - text_end
    return sb.vector_base_offset + sb.text_offset_count * vec_bytes


# ============================================================================
# Text block
# ============================================================================

class TextBlockView:
    """Zero-copy view over the persisted text chunks of the last ingest run.

    Chunk ``i``'s bytes are exposed at
    ``blob_heap_offset + text_base + entry[i].offset`` where
    ``text_base`` is derived from the offset table (see
    ``_text_base_blob``).  ``chunk_bytes(i)`` returns a read-only
    zero-copy ``uint8`` view; ``text(i)`` returns a ``str`` (decoding
    forces one small copy per call).

    Table entry ``i`` corresponds to HNSW node ``i`` (ingestion
    inserts one node per chunk in chunk order), which maps to a real
    entity id via the persisted node metadata — that makes
    ``entity_text(entity_id)`` possible without re-ingesting.  When the
    HNSW region is missing or not derivable, ``entity_text`` raises
    instead of guessing.
    """

    def __init__(self, path, sb: Superblock):
        if sb.text_offset_count == 0 or sb.text_offset_table == 0:
            raise ApeironError(
                "arena has no persisted text offset table (no ingest run "
                "with text storage has run yet)")
        self.superblock = sb
        self.count = int(sb.text_offset_count)

        with open(path, "rb") as fh:
            fh.seek(sb.blob_heap_offset + sb.text_offset_table)
            raw = fh.read(self.count * 16)
        if len(raw) != self.count * 16:
            raise ApeironError("truncated text offset table")
        self.entries = [
            struct.unpack_from(_TEXT_ENTRY_FORMAT, raw, i * 16)[:2]
            for i in range(self.count)
        ]

        self.text_base_blob = _text_base_blob(path, sb, sb.embedding_dim * 4)
        self.file_offset = sb.blob_heap_offset + self.text_base_blob
        self._map = _MappedFile(path)
        self._entity_to_entry = None

    def chunk_bytes(self, index: int):
        """Zero-copy ``uint8`` view of chunk ``index``'s raw bytes."""
        i = int(index)
        if not 0 <= i < self.count:
            raise IndexError(f"chunk index {i} outside [0, {self.count})")
        offset, length = self.entries[i]
        return self._map.view(np.uint8, self.file_offset + int(offset),
                             (int(length),))

    def text(self, index: int) -> str:
        """Chunk ``index``'s text, decoded UTF-8."""
        return bytes(self.chunk_bytes(index)).decode("utf-8", "replace")

    def entity_text(self, entity_id: int) -> str:
        """Text of the chunk that belongs to entity ``entity_id``.

        Uses the persisted HNSW node metadata (node order == chunk order).
        """
        if self._entity_to_entry is None:
            ids = read_hnsw_entity_ids(self._map.path, self.superblock)
            self._entity_to_entry = {eid: i for i, eid in enumerate(ids)}
        entry = self._entity_to_entry.get(int(entity_id))
        if entry is None:
            raise ApeironError(
                f"entity {entity_id} has no HNSW node / text chunk "
                "(mapping not derivable from the persisted index)")
        return self.text(entry)

    def __len__(self):
        return self.count

    def __repr__(self):
        return (f"<TextBlockView count={self.count} "
                f"at file offset {self.file_offset}>")
