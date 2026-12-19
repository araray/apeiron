"""The pure-ctypes layer (apeiron_native.ctypes_api): loader, RAII handles,
CQL text path and mmap views — everything that predates the nanobind
extension and must keep working beside it."""

from __future__ import annotations

import ctypes
import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import apeiron_native as ap
from conftest import PKG_DIR


def test_version_string(aprn_lib):
    assert re.fullmatch(r"\d+\.\d+\.\d+", ap.version())


def test_load_library_is_cached(aprn_lib):
    assert ap.load_library() is ap.load_library()


def test_ensure_loaded_globally_is_idempotent(aprn_lib):
    """The RTLD_GLOBAL preload the package __init__ runs before importing
    the extension: cached, same handle, no second mapping."""
    first = ap.ensure_loaded_globally()
    assert isinstance(first, ctypes.CDLL)
    assert ap.ensure_loaded_globally() is first


def test_aprn_lib_env_precedence(tmp_path):
    """APRN_LIB must win, and a bogus value must fail loudly (subprocess,
    so the module-level cache cannot mask the resolution)."""
    lib = ap.library_path()
    assert lib is not None and lib.is_file()
    env = dict(os.environ, PYTHONPATH=str(PKG_DIR), APRN_LIB=str(lib))
    out = subprocess.run(
        [sys.executable, "-c",
         "import apeiron_native as ap; ap.load_library(); "
         "print(ap.library_path())"],
        env=env, capture_output=True, text=True, cwd=tmp_path)
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip() == str(lib)

    env["APRN_LIB"] = str(tmp_path / "missing.so")
    out = subprocess.run(
        [sys.executable, "-c", "import apeiron_native as ap; ap.load_library()"],
        env=env, capture_output=True, text=True, cwd=tmp_path)
    assert out.returncode != 0
    assert "APRN_LIB" in out.stderr


def test_auto_search_finds_checkout_build(tmp_path):
    """Without APRN_LIB the loader walks parent dirs for build*/libapeiron.so."""
    env = dict(os.environ, PYTHONPATH=str(PKG_DIR))
    env.pop("APRN_LIB", None)
    out = subprocess.run(
        [sys.executable, "-c",
         "import apeiron_native as ap; ap.load_library(); "
         "print(ap.library_path())"],
        env=env, capture_output=True, text=True, cwd=tmp_path)
    assert out.returncode == 0, out.stderr
    resolved = Path(out.stdout.strip())
    assert resolved.name == "libapeiron.so"
    # the snapshot's own build tree, not some unrelated ancestor directory
    assert resolved.parent.parent == PKG_DIR.parent.parent  # the repo root
    assert resolved.is_file()


def test_arena_context_manager_and_idempotent_close(arena_factory):
    arena = arena_factory()
    with arena as a:
        assert a is arena
        assert a.entity_count == 0
    arena.close()  # idempotent
    with pytest.raises(ap.ApeironError):
        arena.entity_count


def test_hnsw_handles_are_raii(arena_factory):
    with arena_factory() as arena:
        idx = ap.Hnsw(arena, 8)
        idx.close()
        idx.close()  # idempotent
        with pytest.raises(ap.ApeironError):
            idx.node_count


def test_cql_help_without_graph():
    out = ap.cql("HELP")
    assert "Categorical Query Language" in out


def test_cql_invalid_query_reports_parse_error():
    """Parse errors come back as formatted result text ("Error: ..."),
    not as NULL — the C API's error channel for CQL."""
    out = ap.cql("THIS IS NOT CQL")
    assert out.startswith("Error: parse error")


def test_superblock_rejects_non_arena_file(tmp_path):
    bogus = tmp_path / "bogus.bin"
    bogus.write_bytes(b"not an arena" * 400)
    with pytest.raises(ap.ApeironError, match="magic"):
        ap.read_superblock(str(bogus))


def test_text_view_reads_chunks(ingested, doc_file):
    """The ctypes layer's own mmap (np.memmap in _layout) still reads
    chunk text straight off the file."""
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
        assert raw.tobytes().decode("utf-8") == text


def test_ctypes_graph_context_manager():
    """The ctypes Graph keeps its historical constructor (the nanobind
    Graph at the top level dropped it — old code paths use
    apeiron_native.ctypes_api.Graph)."""
    from apeiron_native.ctypes_api import Graph
    with Graph(6) as graph:
        graph.add_edge(0, 1, 0.9, 0.5)
        graph.add_edge(1, 2, 0.8, 0.4)
        assert graph.num_nodes == 6
        assert graph.num_edges == 4  # add_edge stores both directions
        # undirected: both endpoints see the edge in their degree
        assert graph.degree(1) == 2
        assert graph.degree(0) == 1
        assert graph.degree(3) == 0
        graph.close()
        assert "closed" in repr(graph)


def test_a_deleted_row_stays_out_of_the_ctypes_search(ingested_path, aprn_cli):
    """Spec T15 through the ctypes adapter (ID-04, RET-03): after
    ``aprn delete`` the attached index answers k=1 and k=4 without row 0,
    each hit a live row."""
    if aprn_cli is None:
        pytest.skip("needs the aprn CLI")
    path, chunks = ingested_path
    assert chunks >= 5
    with ap.Arena(path, create=False, read_only=True) as arena:
        q = arena.get_vector(0, 8).copy()
        idx = ap.Hnsw(arena, 8)
        assert idx.search(q, 1)[0][0] == 0
        del idx
    done = subprocess.run([str(aprn_cli), "delete", path, "0"], capture_output=True, text=True)
    assert done.returncode == 0, done.stdout + done.stderr
    with ap.Arena(path, create=False, read_only=True) as arena:
        idx = ap.Hnsw(arena, 8)
        for k in (1, 4):
            hits = [eid for eid, _ in idx.search(q, k)]
            assert len(hits) == k
            assert 0 not in hits
        del idx
