"""Zero-copy views: vector block and text block over the arena mmap."""

from __future__ import annotations

import numpy as np
import pytest

import apeiron_native as ap


def test_vector_view_matches_library_for_every_entity(ingested):
    """The core zero-copy claim: every memmap row is byte-identical with
    aprn_get_vector."""
    arena, chunks = ingested
    vb = arena.vector_block()
    assert vb.dim == arena.embedding_dim == 8
    assert vb.count == chunks
    assert len(vb) == chunks
    for eid in range(chunks):
        view_row = np.asarray(vb[eid])
        lib_row = arena.get_vector(eid)
        assert np.array_equal(view_row, lib_row)


def test_vector_view_is_true_zero_copy(ingested):
    arena, chunks = ingested
    vb = arena.vector_block()
    row = vb[0]
    assert not row.flags.writeable                 # read-only mapping
    assert np.shares_memory(row, vb._array)      # view, no copy
    two_d = vb.block(2, 3)
    assert two_d.shape == (3, vb.dim)
    assert np.shares_memory(two_d, vb._array)
    with pytest.raises(IndexError):
        vb[chunks]
    with pytest.raises(ValueError):
        vb.block(chunks - 1, 5)


def test_vector_view_offset_formula(ingested):
    """file_offset == blob_heap_offset + vector_base_offset, and the
    on-disk floats at that offset are exactly row 0 (see _layout)."""
    arena, _ = ingested
    vb = arena.vector_block()
    sb = arena.superblock()
    assert vb.file_offset == sb.blob_heap_offset + sb.vector_base_offset
    with open(arena.path, "rb") as fh:
        fh.seek(vb.file_offset)
        raw = np.frombuffer(fh.read(vb.dim * 4), dtype="<f4")
    assert np.array_equal(raw, np.asarray(vb[0]))


def test_vector_view_entity_ids(ingested):
    arena, chunks = ingested
    vb = arena.vector_block()
    assert vb.entity_ids == list(range(chunks))


def test_vector_view_requires_embedding_dim(arena_factory):
    with arena_factory() as arena:
        with pytest.raises(ap.ApeironError, match="embedding_dim"):
            arena.vector_block()


def test_text_view_reads_chunks(ingested, doc_file):
    arena, chunks = ingested
    tb = arena.text_block()
    assert tb.count == chunks
    source = doc_file.read_text()
    for i in range(chunks):
        text = tb.text(i)
        assert text and text in source  # chunks are substrings of the doc
        raw = tb.chunk_bytes(i)
        assert isinstance(raw, np.ndarray)
        assert not raw.flags.writeable
        assert np.shares_memory(raw, tb._map.raw)
        assert raw.tobytes().decode("utf-8") == text


def test_text_view_entity_text(ingested):
    """entity_text maps entity ids to chunks through the persisted HNSW
    node metadata (node order == chunk order)."""
    arena, chunks = ingested
    tb = arena.text_block()
    for eid in range(chunks):
        assert tb.entity_text(eid) == tb.text(eid)
    with pytest.raises(ap.ApeironError):
        tb.entity_text(chunks + 100)


def test_text_view_requires_offset_table(arena_factory):
    with arena_factory() as arena:
        with pytest.raises(ap.ApeironError, match="text offset table"):
            arena.text_block()


def test_superblock_rejects_non_arena_file(tmp_path):
    bogus = tmp_path / "bogus.bin"
    bogus.write_bytes(b"not an arena" * 400)
    with pytest.raises(ap.ApeironError, match="magic"):
        ap.read_superblock(str(bogus))
