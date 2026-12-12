#!/usr/bin/env python3
"""
scripts/embed.py — Reference embedding script for Apeiron ExternalEmbeddingProvider.

Two modes are supported:

ONE-SHOT MODE (default; what Apeiron uses when the command does NOT contain
`--server`). The process handles a single chunk per invocation:
  - Reads a single line of text from stdin.
  - Writes `dim` space-separated floats to stdout.
  - Exits with code 0 on success, non-zero on error.

SERVER MODE (`--server`; Apeiron selects it automatically when the embed
command string contains `--server`). The process stays alive and serves many
chunks over a length-prefixed, binary-safe protocol (all integers are unsigned
32-bit little-endian; floats are little-endian float32):
  - Request  (stdin):  u32 byte-length N, followed by N bytes of raw UTF-8
    text. N may be 0 (empty text).
  - Response (stdout): u32 byte-length M, followed by M bytes holding M/4
    little-endian float32 values (M == dim * 4 for the active backend).
  - stdin EOF means "shut down cleanly" (exit 0).
  - Nothing but protocol bytes is ever written to stdout; diagnostics go to
    stderr. The model (when available) is loaded ONCE at startup.

Usage with Apeiron:
  aprn ingest docs.txt --embed-cmd "python3 scripts/embed.py --dim 384"
  aprn ingest docs.txt --embed-cmd "python3 scripts/embed.py --dim 384 --server"
  aprn ingest docs.txt --embed-cmd "python3 scripts/embed.py --model all-MiniLM-L6-v2 --server"

Requirements:
  pip install sentence-transformers  # For real model-based embedding
  # OR: no dependencies for hash-based fallback mode

The script auto-detects whether sentence-transformers is available:
  - If installed: uses the specified model (default: all-MiniLM-L6-v2)
  - If not installed: falls back to a deterministic hash-based stub
"""

import argparse
import hashlib
import math
import struct
import sys


def hash_embed_bytes(data: bytes, dim: int, seed: int = 42) -> list[float]:
    """Deterministic hash-based embedding over raw bytes (stub fallback)."""
    h = hashlib.sha256(f"{seed}:".encode("utf-8") + data).digest()
    # Expand hash to fill dim floats via repeated hashing
    values = []
    block = h
    while len(values) < dim:
        for i in range(0, len(block) - 3, 4):
            if len(values) >= dim:
                break
            # Convert 4 bytes to a float in [-1, 1]
            raw = struct.unpack("<I", block[i : i + 4])[0]
            values.append((raw / 2**32) * 2.0 - 1.0)
        block = hashlib.sha256(block).digest()

    # L2 normalize
    norm = math.sqrt(sum(v * v for v in values[:dim]))
    if norm > 0:
        values = [v / norm for v in values[:dim]]
    return values[:dim]


def hash_embed(text: str, dim: int, seed: int = 42) -> list[float]:
    """Deterministic hash-based embedding (stub fallback), text convenience."""
    return hash_embed_bytes(text.encode("utf-8"), dim, seed)


def model_embed(text: str, model_name: str) -> list[float]:
    """Sentence-transformers model-based embedding (one-shot mode)."""
    from sentence_transformers import SentenceTransformer

    # Cache model globally to avoid reloading on each call
    global _cached_model, _cached_model_name
    if "_cached_model" not in globals() or _cached_model_name != model_name:
        _cached_model = SentenceTransformer(model_name)
        _cached_model_name = model_name

    embedding = _cached_model.encode(text, normalize_embeddings=True)
    return embedding.tolist()


def make_server_embedder(args):
    """Build the embed(bytes) -> list[float] callable for server mode.

    Loads the sentence-transformers model ONCE at startup when available;
    otherwise (or on --force-stub) falls back to the deterministic hash stub
    over the raw request bytes (binary-safe).
    """
    if not args.force_stub:
        try:
            import sentence_transformers

            model = sentence_transformers.SentenceTransformer(args.model)

            def embed(data: bytes) -> list[float]:
                text = data.decode("utf-8", errors="replace")
                return model.encode(
                    text, normalize_embeddings=True
                ).tolist()

            return embed
        except Exception as e:  # noqa: BLE001 — any backend failure falls back
            print(
                f"Warning: sentence-transformers unavailable ({e}); "
                "using deterministic hash fallback",
                file=sys.stderr,
            )

    def embed(data: bytes) -> list[float]:
        return hash_embed_bytes(data, args.dim)

    return embed


def run_server(args):
    """Serve embeddings over the length-prefixed protocol until stdin EOF.

    Protocol (all integers unsigned 32-bit little-endian):
      request:  u32 byte-length N + N bytes of raw UTF-8 text
      response: u32 byte-length M + M bytes of little-endian float32 values
    """
    embed_fn = make_server_embedder(args)
    rbuf = sys.stdin.buffer
    wbuf = sys.stdout.buffer

    while True:
        header = rbuf.read(4)
        if header == b"":
            break  # clean EOF: the parent closed its write end
        if len(header) != 4:
            print("Error: truncated request length header", file=sys.stderr)
            sys.exit(1)
        (n,) = struct.unpack("<I", header)
        data = rbuf.read(n)
        if len(data) != n:
            print("Error: truncated request payload", file=sys.stderr)
            sys.exit(1)
        try:
            values = embed_fn(data)
        except Exception as e:  # noqa: BLE001 — report and die so Apeiron retries
            print(f"Model error: {e}", file=sys.stderr)
            sys.exit(2)
        payload = struct.pack("<%df" % len(values), *values)
        wbuf.write(struct.pack("<I", len(payload)))
        wbuf.write(payload)
        wbuf.flush()


def run_oneshot(args):
    # Read text from stdin
    text = sys.stdin.read().strip()
    if not text:
        print("Error: empty input", file=sys.stderr)
        sys.exit(1)

    # Try model-based embedding first
    use_model = False
    if not args.force_stub:
        try:
            import sentence_transformers  # noqa: F401

            use_model = True
        except ImportError:
            pass

    if use_model:
        try:
            values = model_embed(text, args.model)
        except Exception as e:
            print(f"Model error: {e}", file=sys.stderr)
            sys.exit(2)
    else:
        values = hash_embed(text, args.dim)

    # Write space-separated floats to stdout
    print(" ".join(f"{v:.8f}" for v in values))


def main():
    parser = argparse.ArgumentParser(description="Apeiron embedding provider")
    parser.add_argument(
        "--dim", type=int, default=384, help="Embedding dimension (for hash fallback)"
    )
    parser.add_argument(
        "--model",
        type=str,
        default="all-MiniLM-L6-v2",
        help="Sentence-transformers model name",
    )
    parser.add_argument(
        "--force-stub",
        action="store_true",
        help="Force hash-based stub even if sentence-transformers is available",
    )
    parser.add_argument(
        "--server",
        action="store_true",
        help="Server mode: stay alive and serve the length-prefixed binary "
        "protocol (see module docstring). Apeiron enables this automatically "
        "when the embed command contains --server.",
    )
    args = parser.parse_args()

    if args.server:
        run_server(args)
    else:
        run_oneshot(args)


if __name__ == "__main__":
    main()