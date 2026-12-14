"""HNSWIndex (nanobind): attach semantics, insert/search guards and the
Python get_vector callback with its per-entity cache."""

from __future__ import annotations

import numpy as np
import pytest

import apeiron_native as ap


def test_attach_to_pipeline_built_index(ingested_path):
    """Creating a handle after an ingest attaches to the persisted index;
    node_count reflects the stored nodes (they must not be re-inserted)."""
    path, chunks = ingested_path
    arena = ap.HyperArena(path)
    idx = ap.HNSWIndex(arena)  # dim resolved from the persisted index
    assert idx.node_count == chunks
    assert idx.dim == arena.embedding_dim == 8


def test_pipeline_inserts_into_precreated_index(tmp_path, arena_factory,
                                               doc_file):
    """A handle created before the ingest shares the same persisted
    index: node_count grows live as the pipeline inserts."""
    with arena_factory() as arena:
        nb_arena = ap.HyperArena(arena.path)  # RW: the fresh header init writes
        idx = ap.HNSWIndex(nb_arena, dim=8)
        assert idx.node_count == 0  # fresh index, nothing persisted yet
        with ap.Pipeline.stub(arena, embed_dim=8, chunk_size=64) as pipe:
            chunks, nodes = pipe.ingest_file(str(doc_file))
        assert nodes == chunks
        assert idx.node_count == chunks  # live via the mmap'd header


def test_search_returns_self_first_and_sorted(ingested_path):
    path, chunks = ingested_path
    arena = ap.HyperArena(path)
    idx = ap.HNSWIndex(arena)
    query = np.asarray(arena.vector_view(0)).tolist()
    results = idx.search(query, 4)
    assert 1 <= len(results) <= 4
    entity_ids = [eid for eid, _ in results]
    assert entity_ids[0] == 0
    assert results[0][1] < 0.01  # cosine distance to itself ~ 0
    distances = [d for _, d in results]
    assert distances == sorted(distances)
    assert len(idx.search(query, 1)) == 1  # k cap respected
    assert idx.search(query, 0) == []  # k <= 0 is empty, not an error


def test_search_rejects_wrong_query_length(ingested_path):
    path, _ = ingested_path
    idx = ap.HNSWIndex(ap.HyperArena(path))
    with pytest.raises(ValueError, match="index dim"):
        idx.search([0.1, 0.2], 3)  # dim-8 index


def test_search_on_empty_index_returns_empty(tmp_path):
    arena = ap.HyperArena(str(tmp_path / "empty.aprn"), size_mb=8)
    idx = ap.HNSWIndex(arena, dim=8)
    assert idx.search([1.0] * 8, 3) == []
    del arena


def test_insert_without_vector_returns_none(tmp_path):
    """No vector exists for the entity: insert reports the miss as None
    (the ctypes layer raised ApeironError here — the nanobind surface
    uses None so a partial ingest is not an exception path)."""
    arena = ap.HyperArena(str(tmp_path / "nv.aprn"), size_mb=8)
    em = arena.entities()
    em.allocate()
    idx = ap.HNSWIndex(arena, dim=8)
    assert idx.insert(0) is None
    assert idx.node_count == 0
    del arena


# ---- Python get_vector callback ------------------------------------------------

def _unit(eid):
    v = np.zeros(8, dtype="<f4")
    v[eid % 8] = 1.0
    return v


def test_callback_drives_insert_and_search(tmp_path):
    """The full callback story: a Python callable becomes the index's
    vector source; one fetch per entity is cached, so searching twice
    does not re-enter Python."""
    arena = ap.HyperArena(str(tmp_path / "cb.aprn"), size_mb=8)
    em = arena.entities()
    for _ in range(4):
        em.allocate()
    calls = []

    def get_vector(eid):
        calls.append(eid)
        return _unit(eid)

    idx = ap.HNSWIndex(arena, dim=8, get_vector=get_vector)
    for eid in range(4):
        assert idx.insert(eid) == eid
    assert sorted(calls) == [0, 1, 2, 3]  # one fetch per entity
    idx.search(_unit(0).tolist(), 3)
    idx.search(_unit(1).tolist(), 3)
    assert len(calls) == 4  # served from the per-entity cache
    del arena


def test_callback_wrong_length_raises(tmp_path):
    arena = ap.HyperArena(str(tmp_path / "wl.aprn"), size_mb=8)
    em = arena.entities()
    em.allocate()
    idx = ap.HNSWIndex(arena, dim=8, get_vector=lambda eid: [0.1, 0.2])
    with pytest.raises(ValueError, match="expected 8"):
        idx.insert(0)
    del arena


def test_callback_must_be_callable(tmp_path):
    arena = ap.HyperArena(str(tmp_path / "nc.aprn"), size_mb=8)
    with pytest.raises(ValueError, match="callable"):
        ap.HNSWIndex(arena, dim=8, get_vector=42)
    del arena


def test_callback_returning_none_is_a_miss(tmp_path):
    arena = ap.HyperArena(str(tmp_path / "nn.aprn"), size_mb=8)
    em = arena.entities()
    em.allocate()
    idx = ap.HNSWIndex(arena, dim=8, get_vector=lambda eid: None)
    assert idx.insert(0) is None
    assert idx.node_count == 0
    del arena


def test_index_tuning_props(tmp_path):
    arena = ap.HyperArena(str(tmp_path / "tp.aprn"), size_mb=8)
    idx = ap.HNSWIndex(arena, dim=8)
    assert idx.metric == "cosine"  # engine default metric
    assert idx.max_nodes > 0
    idx.set_ef_search(17)
    assert idx.ef_search == 17
    idx.seed(1234)
    del arena


def test_search_skips_destroyed_entities(tmp_path):
    """Spec v1.1 T15 through the Python adapter: a destroyed entity is
    excluded before the top-k cut, at k=1 and k=4, and stays excluded
    when its id is recycled (the vector slot still holds the old row)."""
    arena = ap.HyperArena(str(tmp_path / "del.aprn"), size_mb=8)
    em = arena.entities()
    for _ in range(8):
        em.allocate()
    idx = ap.HNSWIndex(arena, dim=8, get_vector=lambda eid: _unit(eid))
    for eid in range(8):
        idx.insert(eid)
    q = _unit(0).tolist()
    assert idx.search(q, 1)[0][0] == 0
    assert idx.retire_entity(0) == 1
    assert idx.node_retired(0)
    assert em.destroy(0)
    for k in (1, 4):
        hits = [eid for eid, _ in idx.search(q, k)]
        assert len(hits) == k
        assert 0 not in hits
    assert em.allocate() == 0  # the slot is recycled ...
    assert 0 not in [eid for eid, _ in idx.search(q, 4)]  # ... not the node
    del arena
