"""Shared pytest fixtures for the apeiron_native test suite.

Run (install-free, nothing is pip-installed)::

    cd bindings/python
    PYTHONPATH=. APRN_LIB=<snapshot>/build/libapeiron.so python3 -m pytest tests/ -q
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

# bindings/python/ — makes `import apeiron_native` work no matter where
# pytest was invoked from.
PKG_DIR = Path(__file__).resolve().parents[1]
if str(PKG_DIR) not in sys.path:
    sys.path.insert(0, str(PKG_DIR))

TESTS_DIR = Path(__file__).resolve().parent

import apeiron_native as ap  # noqa: E402 — after sys.path setup


@pytest.fixture(scope="session")
def aprn_lib():
    """Ensure libapeiron.so resolves (APRN_LIB, auto-search, or system)."""
    lib = ap.load_library()
    assert lib is not None
    return lib


@pytest.fixture(scope="session")
def aprn_cli():
    """Path of the built ``aprn`` CLI binary, or None when absent."""
    for parent in PKG_DIR.parents:
        for build_dir in sorted(parent.glob("build*")):
            cli = build_dir / "bin" / "aprn"
            if cli.is_file():
                return cli
    return None


@pytest.fixture()
def arena_factory(tmp_path):
    """Factory building fresh arenas under tmp_path."""
    def make(name="arena.aprn", *, size_mb=8, entity_capacity=4096):
        return ap.Arena(str(tmp_path / name), size_mb=size_mb,
                       entity_capacity=entity_capacity)
    return make


PROSE = (
    "Apeiron binds its C API with pure ctypes so numpy can read arena "
    "vectors straight off the mmap. "
) * 24


@pytest.fixture()
def doc_file(tmp_path):
    """A temp plain-text document sized for several chunks."""
    path = tmp_path / "doc.txt"
    path.write_text(PROSE)
    return path


@pytest.fixture()
def ingested(tmp_path, arena_factory, doc_file):
    """A stub-ingested arena (dim 8, 9-ish chunks) + the chunk count."""
    with arena_factory() as arena:
        with ap.Pipeline.stub(arena, embed_dim=8, chunk_size=64) as pipe:
            chunks, nodes = pipe.ingest_file(str(doc_file))
        arena.flush()
        yield arena, chunks
    # arena closed by the context manager on teardown


@pytest.fixture()
def embedder_env(monkeypatch):
    """Env in which the external-provider subprocess can import both
    apeiron_native and the tests' embedder module."""
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join(
        [str(PKG_DIR), str(TESTS_DIR), os.environ.get("PYTHONPATH", "")]))
