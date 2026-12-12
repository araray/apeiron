"""Importable embedding callable for the external-provider tests.

``apeiron_native.embed_server`` subprocesses import this module by spec
(``tests._embedder_module:embed``); the function is deterministic so tests
can recompute the exact expected vectors.
"""

import hashlib
import math

DIM = 16


def embed(data: bytes):
    """Deterministic unit-norm hash embedding of raw request bytes."""
    h = hashlib.sha256(data).digest()
    values = [
        (int.from_bytes(h[i % 32:i % 32 + 4], "little") / 2**32) * 2 - 1
        for i in range(DIM)
    ]
    norm = math.sqrt(sum(v * v for v in values))
    return [v / norm for v in values]
