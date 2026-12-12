"""Cross-validation: arenas produced by the ``aprn`` CLI open cleanly
through the package (and vice versa — the on-disk format is the only
contract between them)."""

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


def test_cli_created_arena_opens_via_package(tmp_path, aprn_lib, request):
    cli = _cli_or_skip(request)
    arena_path = str(tmp_path / "cli.aprn")
    doc = tmp_path / "doc.txt"
    doc.write_text(PROSE)
    out = subprocess.run(
        [str(cli), "ingest", str(doc), "-o", arena_path,
         "--dim", "8", "--chunk-size", "64"],
        capture_output=True, text=True)
    assert out.returncode == 0, out.stderr

    with ap.Arena(arena_path, read_only=True) as arena:
        chunks = arena.entity_count          # one entity per chunk
        assert chunks >= 4
        assert arena.embedding_dim == 8
        sb = arena.superblock()
        assert sb.magic == 0x4E525041 and sb.version == 1

        # zero-copy view agrees with the library on the CLI-built arena too
        vb = arena.vector_block()
        assert vb.count == chunks
        for eid in range(chunks):
            assert np.array_equal(np.asarray(vb[eid]),
                                   arena.get_vector(eid))

        tb = arena.text_block()
        source = doc.read_text()
        assert all(tb.text(i) in source for i in range(tb.count))
