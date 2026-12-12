"""HNSW index: attach semantics, insert guards, search."""

from __future__ import annotations

import numpy as np
import pytest

import apeiron_native as ap


def test_attach_to_pipeline_built_index(ingested):
    """Creating a handle after an ingest attaches to the persisted index;
    node_count reflects the stored nodes (they must not be re-inserted)."""
    arena, chunks = ingested
    with ap.Hnsw(arena, arena.embedding_dim) as idx:
        assert idx.node_count == chunks
        assert idx.dim == arena.embedding_dim


def test_pipeline_inserts_into_precreated_index(arena_factory, doc_file):
    """A handle created before the ingest shares the same persisted index:
    node_count grows live as the pipeline inserts."""
    with arena_factory() as arena:
        with ap.Hnsw(arena, 8) as idx:
            assert idx.node_count == 0  # fresh index, nothing persisted yet
            with ap.Pipeline.stub(arena, embed_dim=8, chunk_size=64) as pipe:
                chunks, nodes = pipe.ingest_file(str(doc_file))
            assert nodes == chunks
            assert idx.node_count == chunks  # live via the mmap'd header


def test_search_returns_self_first_and_sorted(ingested):
    arena, chunks = ingested
    dim = arena.embedding_dim
    with ap.Hnsw(arena, dim) as idx:
        query = arena.get_vector(0)
        results = idx.search(query, 4)
        assert 1 <= len(results) <= 4
        entity_ids = [eid for eid, _ in results]
        assert entity_ids[0] == 0
        assert results[0][1] < 0.01  # cosine distance to itself ~ 0
        distances = [d for _, d in results]
        assert distances == sorted(distances)
        # k cap respected
        assert len(idx.search(query, 1)) == 1
        # k <= 0 is empty, not an error
        assert idx.search(query, 0) == []


def test_search_rejects_wrong_query_length(ingested):
    arena, _ = ingested
    with ap.Hnsw(arena, arena.embedding_dim) as idx:
        with pytest.raises(ValueError):
            idx.search([0.1, 0.2], 3)  # dim-8 index


def test_search_on_empty_index_returns_empty(arena_factory):
    with arena_factory() as arena:
        with ap.Hnsw(arena, 8) as idx:
            assert idx.search([1.0] * 8, 3) == []


def test_insert_without_vector_raises(arena_factory):
    """aprn_hnsw_insert fails (UINT32_MAX) when the entity has no vector —
    surfaced as ApeironError, never a crash."""
    with arena_factory() as arena:
        with ap.Hnsw(arena, 8) as idx:
            with pytest.raises(ap.ApeironError):
                idx.insert(0)  # no vectors exist on a fresh arena


def test_handles_are_raii(arena_factory):
    with arena_factory() as arena:
        idx = ap.Hnsw(arena, 8)
        idx.close()
        idx.close()  # idempotent
        with pytest.raises(ap.ApeironError):
            idx.node_count
