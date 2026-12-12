"""Ingestion pipeline: stub, file and external (embed-server) providers."""

from __future__ import annotations

import struct

import numpy as np
import pytest

import apeiron_native as ap
from apeiron_native.embed_server import embed_cmd

import _embedder_module


def test_stub_ingest_publishes_metadata(ingested):
    arena, chunks = ingested
    assert chunks >= 4
    assert arena.entity_count == chunks       # one entity per chunk
    assert arena.embedding_dim == 8            # published to superblock
    sb = arena.superblock()
    assert sb.text_offset_count == chunks
    assert sb.vector_base_offset < sb.blob_heap_used


def test_file_provider_roundtrips_exact_vectors(tmp_path, arena_factory,
                                                doc_file):
    """The file provider serves vector i for chunk i — exact equality."""
    dim, count = 16, 64
    rng = np.random.default_rng(7)
    vectors = rng.standard_normal((count, dim)).astype("<f4")
    emb_path = tmp_path / "embeddings.bin"
    with open(emb_path, "wb") as fh:
        fh.write(struct.pack("<II", count, dim))
        fh.write(vectors.tobytes())

    with arena_factory() as arena:
        with ap.Pipeline.file(arena, str(emb_path), embed_dim=dim,
                              chunk_size=64) as pipe:
            chunks, nodes = pipe.ingest_file(str(doc_file))
        assert chunks <= count  # more vectors than chunks is fine
        for i in range(chunks):
            assert np.array_equal(arena.get_vector(i), vectors[i])


def test_file_provider_dim_mismatch_raises(tmp_path, arena_factory, doc_file):
    count, dim = 8, 16
    emb_path = tmp_path / "emb.bin"
    with open(emb_path, "wb") as fh:
        fh.write(struct.pack("<II", count, dim))
        fh.write(np.zeros((count, dim), "<f4").tobytes())
    with arena_factory() as arena:
        with pytest.raises(ap.ApeironError, match="mismatch"):
            ap.Pipeline.file(arena, str(emb_path), embed_dim=4)


def test_external_embed_server_end_to_end(tmp_path, arena_factory, doc_file,
                                         embedder_env):
    """The full 'Python-callable embedding callback' story: a subprocess
    serving a user callable over the length-prefixed protocol, driven by
    Pipeline.external --embed-cmd."""
    dim = _embedder_module.DIM
    command = embed_cmd("tests._embedder_module:embed", dim=dim)
    assert "--server" in command  # selects persistent protocol mode

    with arena_factory() as arena:
        with ap.Pipeline.external(arena, command, embed_dim=dim,
                                  chunk_size=64) as pipe:
            chunks, nodes = pipe.ingest_file(str(doc_file))
        assert nodes == chunks
        tb = arena.text_block()
        for i in range(chunks):
            expected = np.asarray(_embedder_module.embed(
                tb.text(i).encode("utf-8")), dtype="<f4")
            got = arena.get_vector(i)
            assert np.allclose(got, expected, rtol=0, atol=0), \
                f"chunk {i}: server roundtrip diverged"


def test_ingest_missing_file_raises(arena_factory, tmp_path):
    with arena_factory() as arena:
        with ap.Pipeline.stub(arena) as pipe:
            with pytest.raises(ap.ApeironError):
                pipe.ingest_file(str(tmp_path / "missing.txt"))


def test_pipeline_mode_validation(arena_factory):
    with arena_factory() as arena:
        with pytest.raises(ValueError):
            ap.Pipeline(arena, "nonsense")
        with pytest.raises(ValueError):
            ap.Pipeline(arena, "external", embed_dim=8)  # no command
        with pytest.raises(ValueError):
            ap.Pipeline(arena, "file", embed_dim=8)  # no embeddings_path
