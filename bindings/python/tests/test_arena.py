"""Library loading, arena lifecycle, blob heap and get_vector."""

from __future__ import annotations

import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import apeiron_native as ap
from conftest import PKG_DIR


# ---- library resolution -----------------------------------------------------

def test_version_string(aprn_lib):
    assert re.fullmatch(r"\d+\.\d+\.\d+", ap.version())


def test_load_library_is_cached(aprn_lib):
    assert ap.load_library() is ap.load_library()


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


# ---- arena lifecycle -------------------------------------------------------

def test_fresh_arena_counts(arena_factory):
    with arena_factory(entity_capacity=1234) as arena:
        assert arena.entity_count == 0
        assert arena.capacity == 1234
        assert arena.embedding_dim == 0


def test_open_missing_file_raises(tmp_path):
    with pytest.raises(ap.ApeironError) as info:
        ap.Arena(str(tmp_path / "nope.aprn"), create=False)
    assert info.value.last_error  # carries aprn_last_error() text


def test_read_only_roundtrip(tmp_path):
    path = str(tmp_path / "ro.aprn")
    with ap.Arena(path) as arena:
        arena.flush()
    with ap.Arena(path, read_only=True) as arena:
        assert arena.entity_count == 0
        with pytest.raises(ap.ApeironError):
            arena.vector_block()  # no embedding_dim on a fresh arena


def test_context_manager_and_idempotent_close(arena_factory):
    arena = arena_factory()
    with arena as a:
        assert a is arena
        assert a.entity_count == 0
    arena.close()  # idempotent
    with pytest.raises(ap.ApeironError):
        arena.entity_count


def test_flush_is_safe_on_fresh_arena(arena_factory):
    with arena_factory() as arena:
        arena.flush()


# ---- blob heap ----------------------------------------------------------

def test_blob_read_matches_file_bytes(ingested):
    arena, _chunks = ingested
    sb = arena.superblock()
    got = arena.blob_read(0, 32)
    assert len(got) == 32
    with open(arena.path, "rb") as fh:
        fh.seek(sb.blob_heap_offset)  # blob offset 0 is blob_heap_offset
        assert fh.read(32) == got


def test_blob_read_out_of_bounds_raises(ingested):
    arena, _ = ingested
    sb = arena.superblock()
    with pytest.raises(ap.ApeironError):
        arena.blob_read(sb.blob_heap_used, 64)


def test_blob_read_zero_length(ingested):
    arena, _ = ingested
    assert arena.blob_read(0, 0) == b""


# ---- get_vector -----------------------------------------------------------

def test_get_vector_on_arena_without_dim_raises(arena_factory):
    with arena_factory() as arena:
        with pytest.raises(ap.ApeironError, match="embedding_dim"):
            arena.get_vector(0)


def test_get_vector_unit_norm_and_dtype(ingested):
    arena, chunks = ingested
    dim = arena.embedding_dim
    assert dim == 8
    vec = arena.get_vector(0)
    assert isinstance(vec, np.ndarray)
    assert vec.shape == (dim,) and vec.dtype == np.float32
    assert abs(float(np.linalg.norm(vec)) - 1.0) < 1e-5  # stub is unit-norm
    # Entity ids beyond the blob heap fail; ids inside the heap but past the
    # vector block read text bytes instead (the aprn_get_vector formula's
    # documented last-writer-wins scope — see README).
    with pytest.raises(ap.ApeironError):
        arena.get_vector(arena.capacity)
