"""HyperArena (nanobind): lifecycle, entity manager, component registry,
blob heap roundtrips and bounds."""

from __future__ import annotations

import pytest

import apeiron_native as ap


def test_fresh_arena_counts(tmp_path):
    arena = ap.HyperArena(str(tmp_path / "f.aprn"), size_mb=8,
                          entity_capacity=1234)
    assert arena.entity_count == 0
    assert arena.entity_capacity == 1234
    assert arena.embedding_dim == 0
    assert arena.read_only is False
    assert arena.magic == 0x4E525041  # "APRN" little-endian
    arena.flush()


def test_open_missing_file_raises(tmp_path):
    with pytest.raises(RuntimeError):
        ap.HyperArena(str(tmp_path / "nope.aprn"), create=False)


def test_read_only_reopen_roundtrip(tmp_path):
    path = str(tmp_path / "ro.aprn")
    arena = ap.HyperArena(path, size_mb=8)
    arena.flush()
    del arena

    ro = ap.HyperArena(path, read_only=True)
    assert ro.read_only is True
    assert ro.entity_count == 0
    # no embedding_dim on a fresh arena: the view helpers refuse, not guess
    with pytest.raises(RuntimeError, match="embedding dimension"):
        ro.vector_view(0)
    with pytest.raises(RuntimeError, match="embedding dimension"):
        ro.vector_block()
    # dim given explicitly but no persisted block metadata: count required
    with pytest.raises(ValueError, match="count required"):
        ro.vector_block(dim=8)


def test_flush_is_safe_on_fresh_arena(tmp_path):
    arena = ap.HyperArena(str(tmp_path / "g.aprn"), size_mb=8)
    arena.flush()
    arena.flush(async_flush=True)


def test_entity_allocate_destroy_lifecycle(tmp_path):
    arena = ap.HyperArena(str(tmp_path / "e.aprn"), size_mb=8,
                          entity_capacity=64)
    em = arena.entities()
    ids = [em.allocate() for _ in range(5)]
    assert ids == [0, 1, 2, 3, 4]
    assert em.count() == 5
    assert em.is_alive(2)
    assert em.live_entities() == ids
    # LIFO free stack: the last destroyed id is handed out first again
    assert em.destroy(2)
    assert not em.is_alive(2)
    assert em.allocate() == 2
    assert em.destroy(99) is False  # never allocated: no-op
    assert arena.entity_count == 5
    del arena


def test_component_registry_roundtrip(tmp_path):
    """Component arrays are sized element_size * entity_capacity, so the
    registration must fit the arena's dense region — a small capacity
    for this test (the 1M default overflows an 8 MB arena)."""
    arena = ap.HyperArena(str(tmp_path / "c.aprn"), size_mb=8,
                          entity_capacity=4096)
    reg = arena.components()
    cid = reg.register_component("position", 12, 4)
    assert cid == 0
    assert reg.find("position") == cid
    assert reg.find("nonesuch") is None
    assert reg.names() == ["position"]
    assert reg.registered_count == 1
    meta = reg.meta(cid)
    assert meta["name"] == "position"
    assert meta["element_size"] == 12
    assert meta["element_alignment"] == 4
    assert meta["element_count"] == 4096  # one slot per entity
    assert meta["array_size"] == 12 * 4096
    assert meta["registered"] is True
    # same name + same layout is idempotent: the same id comes back
    assert reg.register_component("position", 12, 4) == cid
    assert reg.registered_count == 1
    # same name, different layout is a conflict → None
    assert reg.register_component("position", 8, 8) is None
    # empty/oversized names and zero-sized elements are refused
    assert reg.register_component("", 4, 4) is None
    assert reg.register_component("x" * 32, 4, 4) is None
    assert reg.register_component("zero", 0, 4) is None
    assert reg.registered_count == 1
    del arena


def test_blob_append_read_roundtrip(tmp_path):
    arena = ap.HyperArena(str(tmp_path / "b.aprn"), size_mb=8)
    text = "the quick brown fox"
    off_text = arena.blob_append(text)
    off_bytes = arena.blob_append(b"\x00\x01\x02\xff")
    assert isinstance(off_text, int) and isinstance(off_bytes, int)
    assert arena.blob_read_string(off_text, len(text)) == text
    assert arena.blob_read(off_bytes, 4) == b"\x00\x01\x02\xff"
    del arena


def test_blob_read_bounds(tmp_path):
    arena = ap.HyperArena(str(tmp_path / "bb.aprn"), size_mb=8)
    arena.blob_append(b"0123456789")  # heap_used is now 10
    assert arena.blob_read(0, 10) == b"0123456789"
    # the engine treats a zero-length read as out of bounds, not empty
    with pytest.raises(RuntimeError, match="out of bounds"):
        arena.blob_read(0, 0)
    with pytest.raises(RuntimeError, match="out of bounds"):
        arena.blob_read(8, 64)  # 8 + 64 > heap_used
    del arena


def test_blob_read_matches_file_bytes(tmp_path):
    """blob offset 0 sits at blob_heap_offset in the file: the engine
    read and a plain file read must agree byte for byte."""
    path = str(tmp_path / "fb.aprn")
    arena = ap.HyperArena(path, size_mb=8)
    arena.blob_append(b"abcdefgh" * 4)
    got = arena.blob_read(0, 32)
    with open(path, "rb") as fh:
        fh.seek(arena.blob_heap_offset)
        assert fh.read(32) == got
    del arena


def test_vector_view_requires_dim(tmp_path):
    arena = ap.HyperArena(str(tmp_path / "vd.aprn"), size_mb=8)
    with pytest.raises(RuntimeError, match="embedding dimension"):
        arena.vector_view(0)
    del arena
