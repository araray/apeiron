"""Embed server: in-process and subprocess protocol roundtrips."""

from __future__ import annotations

import io
import os
import struct
import subprocess
import sys

import numpy as np
import pytest

import apeiron_native as ap
from apeiron_native.embed_server import (
    build_embed_command,
    embed_cmd,
    load_callable,
    serve,
)
from conftest import PKG_DIR, TESTS_DIR

import _embedder_module


def _pack_request(payload: bytes) -> bytes:
    return struct.pack("<I", len(payload)) + payload


def _unpack_response(stream) -> np.ndarray:
    (length,) = struct.unpack("<I", stream.read(4))
    return np.frombuffer(stream.read(length), dtype="<f4")


def test_serve_in_process_roundtrip():
    """Two requests over io.BytesIO streams, exact-vector replies."""
    out = io.BytesIO()
    req = io.BytesIO()
    payloads = [b"hello embedding server", b"", b"unicode \xc3\xa9\xe2\x9c\x93"]
    for p in payloads:
        req.write(_pack_request(p))
    req.seek(0)
    served = serve(_embedder_module.embed, dim=_embedder_module.DIM,
                  instream=req, outstream=out)
    assert served == len(payloads)
    out.seek(0)
    for p in payloads:
        vec = _unpack_response(out)
        assert vec.size == _embedder_module.DIM
        # serve() packs float32; compare against the f32-cast of the
        # callable's float64 result
        expected = np.asarray(_embedder_module.embed(p), dtype="<f4")
        assert np.array_equal(vec, expected)


def test_serve_eof_means_clean_shutdown():
    served = serve(_embedder_module.embed, dim=_embedder_module.DIM,
                  instream=io.BytesIO(b""), outstream=io.BytesIO())
    assert served == 0


def test_serve_truncated_header_exits():
    with pytest.raises(SystemExit):
        serve(_embedder_module.embed, dim=4,
              instream=io.BytesIO(b"\x01\x02"), outstream=io.BytesIO())


def test_serve_truncated_payload_exits():
    with pytest.raises(SystemExit):
        serve(_embedder_module.embed, dim=4,
              instream=io.BytesIO(struct.pack("<I", 10) + b"short"),
              outstream=io.BytesIO())


def test_serve_embedder_exception_exits():
    def boom(_data):
        raise RuntimeError("model exploded")
    with pytest.raises(SystemExit) as info:
        serve(boom, dim=4, instream=io.BytesIO(_pack_request(b"x")),
              outstream=io.BytesIO())
    assert info.value.code == 2


def test_serve_wrong_length_result_exits():
    with pytest.raises(SystemExit) as info:
        serve(lambda _d: [0.5, 0.5], dim=4,  # returns 2, dim wants 4
              instream=io.BytesIO(_pack_request(b"x")),
              outstream=io.BytesIO())
    assert info.value.code == 2


def test_load_callable_spec_validation():
    fn = load_callable("tests._embedder_module:embed")
    # identity may not hold (import_module can create a second module
    # object for the same file); compare behaviour instead
    assert fn(b"probe") == _embedder_module.embed(b"probe")
    with pytest.raises(ValueError):
        load_callable("no-colon-here")
    with pytest.raises(ImportError):
        load_callable("no_such_module_zz:function")


def test_embed_cmd_shape():
    cmd = build_embed_command("pkg.mod:fn", dim=384)
    tokens = cmd.split()
    assert "--server" in tokens          # selects persistent mode
    assert "--dim" in tokens and "384" in tokens
    assert "--callable" in tokens and "pkg.mod:fn" in tokens
    # shell-quoted (a path with spaces stays one argument)
    quoted = build_embed_command("pkg.mod:fn", dim=8,
                                python="/opt/my python/bin/python3")
    assert "'/opt/my python/bin/python3'" in quoted
    assert embed_cmd is build_embed_command


def test_serve_subprocess_protocol_roundtrip(embedder_env):
    """The real wire path: spawn `python -m apeiron_native.embed_server`
    over pipes and exchange requests (what ExternalEmbeddingProvider
    does), then close stdin for a clean exit-0 shutdown."""
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(
        [str(PKG_DIR), str(TESTS_DIR), env.get("PYTHONPATH", "")])
    env.pop("APRN_LIB", None)  # the server itself never touches libapeiron

    argv = [sys.executable, "-m", "apeiron_native.embed_server",
            "--callable", "tests._embedder_module:embed",
            "--dim", str(_embedder_module.DIM), "--server"]
    proc = subprocess.Popen(
        argv, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
        stderr=subprocess.PIPE)
    try:
        for payload in (b"subprocess one", b"subprocess two"):
            proc.stdin.write(_pack_request(payload))
        proc.stdin.flush()
        for payload in (b"subprocess one", b"subprocess two"):
            (length,) = struct.unpack("<I", proc.stdout.read(4))
            vec = np.frombuffer(proc.stdout.read(length), dtype="<f4")
            assert vec.size == _embedder_module.DIM
            expected = np.asarray(_embedder_module.embed(payload),
                                 dtype="<f4")
            assert np.array_equal(vec, expected)
    finally:
        # communicate() flushes and closes stdin itself (the EOF that
        # shuts the server down) and then reaps it; closing stdin first
        # made it flush a closed file. A server that ignores EOF is killed
        # rather than leaked.
        try:
            rest = proc.communicate(timeout=30)
        except subprocess.TimeoutExpired:
            proc.kill()
            rest = proc.communicate()
    assert proc.returncode == 0, rest[1]  # clean EOF shutdown
