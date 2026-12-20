"""Hostile arguments through the nanobind classes (spec T17, wave 196).

A harness of 115 calls, each in its own process, found 31 that crashed
(SIGSEGV), hung, read the wrong vector or silently took a bad value. Each
test below is one family: the call now raises a Python exception, or
answers what it documents, and the arena or file is left as it was.
"""

from __future__ import annotations

import os

import pytest

import apeiron_native as ap

U64 = 2**64 - 1
U32 = 2**32 - 1
REFUSED = (ValueError, IndexError, RuntimeError, OverflowError, TypeError)


def test_vector_reads_refuse_ids_and_dimensions_that_miss_the_vector(ingested_path):
    path, chunks = ingested_path
    a = ap.HyperArena(path)
    assert len(a.vector_view(0)) == 8
    # base + id * 32 wrapped to vector 0 for 2^59 and 2^62.
    for eid in (2**59, 2**62, a.entity_capacity, U64):
        with pytest.raises(REFUSED):
            a.vector_view(eid)
    # Another dimension read two vectors as one; 2^32 - 1 sized past the heap.
    for dim in (16, 4, U32):
        with pytest.raises(REFUSED):
            a.vector_view(0, dim)
    s = ap.ArenaSession.open(path)
    assert len(s.vector_view(0)) == 8
    for eid in (2**59, U64):
        with pytest.raises(REFUSED):
            s.get_vector(eid)
    with pytest.raises(REFUSED):
        s.vector_view(0, 16)
    del s


def test_vector_blocks_larger_than_a_blob_read_are_refused(ingested_path):
    path, chunks = ingested_path
    a = ap.HyperArena(path)
    assert a.vector_block(chunks).shape == (chunks, 8)
    # rows * dim * 4 was cast to 32 bits: 2^27 + 1 rows of 8 read 32 bytes,
    # and the view then spanned 4 GiB past the mapping (SIGSEGV).
    for rows in (2**27 + 1, 2**30 + 1, U64):
        with pytest.raises(REFUSED):
            a.vector_block(rows, 8)
    with pytest.raises(REFUSED):
        a.vector_block(1, U32)
    s = ap.ArenaSession.open(path)
    with pytest.raises(REFUSED):
        s.vector_block(2**27 + 1, 8)
    del s


def test_read_only_arenas_raise_on_writes(ingested_path):
    path, _ = ingested_path
    a = ap.HyperArena(path, read_only=True)
    count = a.entity_count
    with pytest.raises(RuntimeError, match="read-only"):
        a.blob_append(b"xx")
    with pytest.raises(RuntimeError, match="read-only"):
        a.entities().allocate()
    with pytest.raises(RuntimeError, match="read-only"):
        a.entities().destroy(0)
    with pytest.raises(RuntimeError, match="read-only"):
        a.components().register_component("New", 8, 4)
    with pytest.raises(RuntimeError, match="read-only"):
        ap.HNSWIndex(a).insert(0)
    assert a.entity_count == count
    assert a.entities().is_alive(0)


def test_a_file_that_is_not_an_arena_is_refused_and_kept(tmp_path):
    notes = tmp_path / "notes.txt"
    notes.write_text("my notes")
    # create=True (the default) formatted it: extended to 256 MiB, superblock laid over.
    with pytest.raises(RuntimeError, match="not an Apeiron arena"):
        ap.HyperArena(str(notes))
    with pytest.raises(REFUSED):
        ap.HyperArena(str(notes), read_only=True)
    with pytest.raises(REFUSED):
        ap.ArenaSession.open(str(notes))
    assert notes.read_text() == "my notes"
    assert notes.stat().st_size == 8


def test_creation_refuses_capacity_zero_and_nul_paths(tmp_path):
    p = tmp_path / "c.aprn"
    with pytest.raises(ValueError, match="at least 1"):
        ap.HyperArena(str(p), 8, 0)
    assert not p.exists()
    with pytest.raises(ValueError):
        ap.HyperArena(str(p) + "\0b", 8, 64)
    assert not p.exists()
    empty = tmp_path / "empty.aprn"
    empty.touch()
    with pytest.raises(REFUSED):
        ap.HyperArena(str(empty), read_only=True)
    assert ap.HyperArena(str(empty), 8, 64).entity_capacity == 64


def test_hnsw_refuses_bad_configs_nodes_and_ids(ingested_path):
    path, chunks = ingested_path
    a = ap.HyperArena(path)
    # Ignored silently when an index was stored; a new one was corrupted.
    for kwargs in ({"M": 1}, {"M": 65535}, {"max_layers": 0}, {"max_layers": 255}):
        with pytest.raises(ValueError, match="hnsw"):
            ap.HNSWIndex(a, **kwargs)
    for dim in (16, U32):
        with pytest.raises(REFUSED):
            ap.HNSWIndex(a, dim)
    h = ap.HNSWIndex(a)
    n = h.node_count
    for accessor in (h.node_entity, h.node_level, h.node_retired):
        with pytest.raises(IndexError):
            accessor(n)
        with pytest.raises(IndexError):
            accessor(U32)
    assert h.node_entity(0) == 0
    # An id at the capacity was inserted (node 40 of a 40-entity arena).
    for eid in (a.entity_capacity, U64):
        with pytest.raises(IndexError, match="capacity"):
            h.insert(eid)
    assert h.node_count == n


def test_graphs_refuse_node_counts_past_the_ceiling():
    with pytest.raises(ValueError):
        ap.Graph(U32)  # ran for minutes
    g = ap.Graph(4)
    with pytest.raises(ValueError):
        g.ensure_nodes(U32)
    with pytest.raises(IndexError):
        g.set_entity_map(U32, 1)  # node + 1 wrapped to 0
    with pytest.raises(IndexError):
        g.set_entity_map(9, 1)
    g.set_entity_map(3, 7)
    assert g.node_entity(3) == 7
    assert g.num_nodes == 4


def test_a_raising_embed_callback_reaches_the_caller_and_the_session_goes_on(ingested_path):
    path, _ = ingested_path
    s = ap.ArenaSession.open(path, embed=lambda t: 1 / 0)
    with pytest.raises(ZeroDivisionError):
        s.run("SEARCH 'fox'")
    assert s.run("STATS").success
    del s


def test_opening_an_arena_never_changes_its_size(ingested_path):
    path, _ = ingested_path
    size = os.path.getsize(path)
    for mb in (256, 1):  # 256 is the default: it grew the file
        a = ap.HyperArena(path, mb)
        assert a.mapped_size == size
        del a
    assert os.path.getsize(path) == size


def test_the_sessions_index_refuses_ids_past_the_capacity_too(ingested_path):
    path, _ = ingested_path
    s = ap.ArenaSession.open(path, read_only=False)
    h = s.hnsw()
    n = h.node_count
    with pytest.raises(IndexError, match="capacity"):
        h.insert(s.arena().entity_capacity)
    with pytest.raises(IndexError):
        h.node_retired(n)
    assert h.node_count == n
    del h, s
