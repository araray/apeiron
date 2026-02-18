#!/usr/bin/env python3
"""
scripts/embed.py — Reference embedding script for Apeiron ExternalEmbeddingProvider.

Protocol:
  - Reads a single line of text from stdin.
  - Writes `dim` space-separated floats to stdout.
  - Exits with code 0 on success, non-zero on error.

Usage with Apeiron:
  aprn ingest docs.txt --embed-cmd "python3 scripts/embed.py --dim 384"
  aprn ingest docs.txt --embed-cmd "python3 scripts/embed.py --model all-MiniLM-L6-v2"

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


def hash_embed(text: str, dim: int, seed: int = 42) -> list[float]:
    """Deterministic hash-based embedding (stub fallback)."""
    h = hashlib.sha256(f"{seed}:{text}".encode("utf-8")).digest()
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


def model_embed(text: str, model_name: str) -> list[float]:
    """Sentence-transformers model-based embedding."""
    from sentence_transformers import SentenceTransformer

    # Cache model globally to avoid reloading on each call
    global _cached_model, _cached_model_name
    if "_cached_model" not in globals() or _cached_model_name != model_name:
        _cached_model = SentenceTransformer(model_name)
        _cached_model_name = model_name

    embedding = _cached_model.encode(text, normalize_embeddings=True)
    return embedding.tolist()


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
    args = parser.parse_args()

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


if __name__ == "__main__":
    main()
