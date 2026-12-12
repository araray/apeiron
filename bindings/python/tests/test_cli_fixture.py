"""Cross-validation: arenas produced by the ``aprn`` CLI open cleanly
through the nanobind layer (and vice versa — the on-disk format is the
only contract between them)."""

from __future__ import annotations

import subprocess

import numpy as np
import pytest

import apeiron_native as ap
from conftest import PROSE


def _cli_or_skip(request):
    cli = request.getfixturevalue("aprn_cli")
    if cli is None:
        pytest.skip("aprn CLI binary not built")
    return cli


def test_cli_arena_opens_as_a_session(tmp_path, aprn_lib, request):
    cli = _cli_or_skip(request)
    arena_path = str(tmp_path / "cli.aprn")
    doc = tmp_path / "doc.txt"
    doc.write_text(PROSE)
    out = subprocess.run(
        [str(cli), "ingest", str(doc), "-o", arena_path,
         "--dim", "8", "--chunk-size", "64"],
        capture_output=True, text=True)
    assert out.returncode == 0, out.stderr

    session = ap.ArenaSession.open(arena_path)
    chunks = session.node_count
    assert chunks >= 4
    assert session.embed_dim == 8
    assert session.vec_bytes == 32
    assert session.vector_layout == "entity-indexed"

    # every chunk's text came from the document fed to the CLI
    for node in range(chunks):
        assert session.get_text(node) in PROSE

    # the CQL surface works over the CLI-built arena
    r = session.run("SELECT * FROM nodes")
    assert r.success
    assert len(r.rows) == chunks

    # zero-copy views agree with the engine on the CLI-built arena too
    vb = session.vector_block()
    assert vb.shape == (chunks, 8)
    for eid in range(0, chunks, max(1, chunks // 4)):
        assert np.array_equal(np.asarray(session.vector_view(eid)),
                              np.asarray(vb)[eid])
    del session
