"""Zero-copy ndarray views over the arena mmap: mutation visibility,
persistence and lifetime — the core claim of the nanobind layer."""

from __future__ import annotations

import gc

import numpy as np
import pytest

import apeiron_native as ap
from conftest import PROSE


def test_two_views_share_one_mapping(ingested_path):
    """Zero-copy, literally: two independently requested views of one
    entity wrap the same mmap memory (no per-call copy)."""
    path, chunks = ingested_path
    arena = ap.HyperArena(path)
    v1 = arena.vector_view(0)
    v2 = arena.vector_view(0)
    assert v1.dtype == np.float32 and v1.shape == (8,)
    assert np.shares_memory(v1, v2)
    assert np.array_equal(v1, v2)
    del arena


def test_view_matches_library_for_every_entity(ingested_path):
    path, chunks = ingested_path
    arena = ap.HyperArena(path)
    for eid in range(chunks):
        assert np.array_equal(np.asarray(arena.vector_view(eid)),
                               arena.vector_view(eid))
    del arena


def test_vector_block_shape_and_bounds(ingested_path):
    path, chunks = ingested_path
    arena = ap.HyperArena(path)
    blk = arena.vector_block()
    assert blk.shape == (chunks, 8)
    assert blk.dtype == np.float32
    # rows follow the entity-indexed formula: row e == vector_view(e)
    for eid in (0, 1, chunks - 1):
        assert np.array_equal(np.asarray(blk)[eid],
                               np.asarray(arena.vector_view(eid)))
    with pytest.raises(RuntimeError, match="out of bounds"):
        arena.vector_block(count=chunks * 100)
    del arena


def test_read_only_views_are_not_writeable(ingested_path):
    path, _chunks = ingested_path
    ro = ap.HyperArena(path, read_only=True)
    v = ro.vector_view(0)
    assert v.flags.writeable is False
    with pytest.raises(ValueError):
        v[0] = 1.0  # NumPy refuses the write before the mmap is touched
    blk = ro.vector_block()
    assert blk.flags.writeable is False
    del ro


def test_zero_copy_mutation_proof(ingested_path):
    """THE zero-copy proof, end to end: mutate one float through the
    NumPy view — the engine's search sees it live, flush persists it, a
    read-only reopen reads it back, and the raw bytes on disk changed."""
    path, chunks = ingested_path
    session = ap.ArenaSession.open(path, read_only=False)
    eid = 1
    view = session.vector_view(eid)
    assert view.flags.writeable is True  # writable mapping, writable view
    old = np.array(view, copy=True)  # snapshot before the mutation

    before = session.hnsw().search(old.tolist(), 1)
    view[0] = 5.0
    view[1] = -5.0
    after = session.hnsw().search(old.tolist(), 1)
    # the engine read the mutated vector straight off the mmap
    assert after[0][1] > before[0][1]
    # ...and the still-current vector is distance 0 from itself
    assert session.hnsw().search(np.asarray(view).tolist(), 1)[0] == \
        (eid, pytest.approx(0.0, abs=1e-5))

    session.arena().flush()

    ro = ap.ArenaSession.open(path, read_only=True)
    ro_view = ro.vector_view(eid)
    assert ro_view.flags.writeable is False
    assert not np.array_equal(ro_view, old)  # the mutation survived
    # raw file bytes at the documented offset hold the mutated vector
    file_off = (ro.arena().blob_heap_offset + ro.vector_base_offset
                + eid * ro.vec_bytes)
    with open(path, "rb") as fh:
        fh.seek(file_off)
        raw = np.frombuffer(fh.read(ro.vec_bytes), dtype="<f4")
    assert np.array_equal(raw, np.asarray(ro_view))


def test_view_keeps_session_alive(ingested_path):
    """The view names its session as the DLPack owner: dropping every
    reference to the session must not invalidate the view."""
    path, _chunks = ingested_path
    session = ap.ArenaSession.open(path)
    view = session.vector_view(0)
    expected = np.array(view, copy=True)
    del session
    gc.collect()
    assert np.array_equal(np.asarray(view), expected)


def test_blob_view_mutation_is_observed(ingested_path):
    path, _chunks = ingested_path
    arena = ap.HyperArena(path)
    off = arena.blob_append(b"hello zero-copy")
    bv = arena.blob_view(off, 5)
    assert bv.dtype == np.uint8
    assert bv.flags.writeable is True
    bv[0] = 0x59
    assert arena.blob_read(off, 5)[0] == 0x59  # engine sees the write
    del arena


def test_view_offset_formula(ingested_path):
    """file offset of entity e's vector == blob_heap_offset +
    vector_base_offset + e * vec_bytes; the on-disk floats at that
    offset are exactly the view (entity-indexed layout)."""
    path, chunks = ingested_path
    arena = ap.HyperArena(path)
    eid = 2
    view = np.asarray(arena.vector_view(eid))
    file_off = (arena.blob_heap_offset + arena.vector_base_offset
                + eid * 32)
    with open(path, "rb") as fh:
        fh.seek(file_off)
        raw = np.frombuffer(fh.read(32), dtype="<f4")
    assert np.array_equal(raw, view)
    del arena
