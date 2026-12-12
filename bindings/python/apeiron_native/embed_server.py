"""Serve a user-supplied Python callable as an Apeiron embedding provider.

Apeiron's ``ExternalEmbeddingProvider`` can drive a persistent
subprocess over a length-prefixed, binary-safe stdin/stdout protocol —
the same wire format implemented by ``scripts/embed.py --server`` (see
``src/systems/Ingest.cpp`` ``server_exchange``):

  request  (stdin):  u32-LE byte length N, then N raw bytes of UTF-8 text
  response (stdout): u32-LE byte length M (== dim*4), then M bytes of
                     little-endian float32 values
  stdin EOF:         shut down cleanly (exit 0)
  error:              print to stderr and exit non-zero (Apeiron restarts
                      the server exactly once, then fails the ingest)

Because the C ABI has no in-process embedding callback, this module is the
"Python-callable embedding" story for the ctypes binding: the callable
runs in a subprocess it serves forever, keeping any model loaded once.
A true in-process callback is part of the documented nanobind upgrade
path (see the package docstring).

End-to-end usage::

    from apeiron_native import Arena, Pipeline
    from apeiron_native.embed_server import embed_cmd

    with Arena("docs.aprn") as arena:
        cmd = embed_cmd("mypkg.embedders:embed", dim=384)
        with Pipeline.external(arena, cmd, embed_dim=384) as pipe:
            chunks, nodes = pipe.ingest_file("docs.txt")

``embed_cmd`` returns a shell-ready command string (it always carries
``--server``, which is what switches Apeiron into the persistent
protocol mode).  The subprocess must be able to import both
``apeiron_native`` and the module naming your callable — usually just a
matter of ``PYTHONPATH``.

The callable receives the *raw request bytes* (binary-safe) and returns a
sequence of ``dim`` floats (list, tuple or ndarray).
"""

from __future__ import annotations

import argparse
import importlib
import shlex
import struct
import sys

__all__ = ["embed_cmd", "build_embed_command", "load_callable", "serve"]


def load_callable(spec: str):
    """Resolve a ``"package.module:attribute"`` spec to a callable."""
    module_name, _, attr = spec.partition(":")
    if not module_name or not attr:
        raise ValueError(
            f"callable spec must be 'module:attribute', got {spec!r}")
    obj = importlib.import_module(module_name)
    for part in attr.split("."):
        obj = getattr(obj, part)
    if not callable(obj):
        raise TypeError(f"{spec!r} resolved to a non-callable {obj!r}")
    return obj


def _to_float32_payload(values, dim: int) -> bytes:
    """Coerce a float sequence to exactly ``dim`` little-endian float32s.

    The C client requires the response payload to be exactly ``dim*4``
    bytes, so a wrong-length result is an error, not something to pad.
    """
    try:
        import numpy as np
        arr = np.asarray(values, dtype="<f4")
    except ImportError:
        arr_values = [float(v) for v in values]
        if len(arr_values) != dim:
            raise ValueError(
                f"embedder returned {len(arr_values)} values, expected {dim}")
        return struct.pack(f"<{dim}f", *arr_values)
    if arr.ndim != 1 or arr.shape[0] != dim:
        raise ValueError(
            f"embedder returned shape {arr.shape}, expected ({dim},)")
    return arr.tobytes()


def serve(embed_fn, *, dim: int,
         instream=None, outstream=None) -> int:
    """Serve ``embed_fn`` over the length-prefixed protocol.

    ``embed_fn(raw_bytes)`` must return ``dim`` floats.  Reads requests
    from ``instream`` (default ``sys.stdin.buffer``) and writes
    responses to ``outstream`` (default ``sys.stdout.buffer``) until the
    input hits EOF; returns the number of requests served.  Raising from
    ``embed_fn`` prints to stderr and exits 2 (mirroring
    ``scripts/embed.py``), which makes the C provider restart the server
    once and then surface the failure.
    """
    if instream is None:
        instream = sys.stdin.buffer
    if outstream is None:
        outstream = sys.stdout.buffer

    served = 0
    while True:
        header = instream.read(4)
        if header == b"":
            return served  # clean EOF: parent closed its write end
        if len(header) != 4:
            print("Error: truncated request length header",
                  file=sys.stderr)
            sys.exit(1)
        (length,) = struct.unpack("<I", header)
        payload = instream.read(length)
        if len(payload) != length:
            print("Error: truncated request payload", file=sys.stderr)
            sys.exit(1)
        try:
            response = _to_float32_payload(embed_fn(payload), dim)
        except Exception as exc:  # report and die so Apeiron retries
            print(f"Embedder error: {exc}", file=sys.stderr)
            sys.exit(2)
        outstream.write(struct.pack("<I", len(response)))
        outstream.write(response)
        outstream.flush()
        served += 1


def build_embed_command(callable_spec: str, *, dim: int,
                       python: str = "python3",
                       extra_args=()) -> str:
    """Shell-ready ``--embed-cmd`` string serving ``callable_spec``.

    The returned command runs this module in a subprocess
    (``python -m apeiron_native.embed_server --callable ... --dim N
    --server``); the ``--server`` token is what makes Apeiron's
    ``ExternalEmbeddingProvider`` use the persistent length-prefixed
    protocol instead of one-shot mode.
    """
    parts = [
        python,
        "-m", "apeiron_native.embed_server",
        "--callable", callable_spec,
        "--dim", str(int(dim)),
        "--server",
        *(str(a) for a in extra_args),
    ]
    return " ".join(shlex.quote(p) for p in parts)


#: Alias matching the spec's ``--embed-cmd`` vocabulary.
embed_cmd = build_embed_command


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="Serve a Python callable as an Apeiron embedding "
                    "provider (length-prefixed stdin/stdout protocol).")
    parser.add_argument("--callable", required=True,
                        help="'module:attribute' spec of the embedder, "
                        "e.g. 'mypkg.embedders:embed'")
    parser.add_argument("--dim", type=int, default=384,
                        help="embedding dimension (the callable must "
                        "return exactly this many floats)")
    parser.add_argument("--server", action="store_true",
                        help="accepted for parity with "
                        "scripts/embed.py; server mode is the only "
                        "mode this module implements")
    parser.add_argument("--module-path", action="append", default=[],
                        help="extra sys.path entry for importing the "
                        "callable's module (repeatable)")
    args = parser.parse_args(argv)

    for entry in args.module_path:
        if entry not in sys.path:
            sys.path.insert(0, entry)

    serve(load_callable(args.callable), dim=args.dim)
    return 0


if __name__ == "__main__":
    sys.exit(main())
