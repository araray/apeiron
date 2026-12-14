#!/usr/bin/env python3
"""Apeiron Python quickstart — the full API tour in one runnable script.

Install-free (nothing is pip-installed)::

    cd bindings/python
    PYTHONPATH=. APRN_LIB=../../build/libapeiron.so python3 examples/quickstart.py
    PYTHONPATH=. python3 examples/quickstart.py my-demo.aprn

The script ingests a small document with the stub embedder, reads vectors
back through both the copying and the zero-copy paths, searches the HNSW
index, runs CQL, and prints the text of the chunks it found. See
bindings/python/README.md for the full API reference.
"""

from __future__ import annotations

import argparse
import os
import sys
import tempfile

import numpy as np

import apeiron_native as ap

DOC = (
    "Apeiron is a memory-mapped association engine. Its C API is wrapped "
    "by apeiron_native, a pure-ctypes package, so Python reaches arenas, "
    "HNSW search, graphs, pipelines and CQL with no compilation step. "
) * 6


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("arena", nargs="?", help="arena path to create "
                        "(default: a temp file)")
    args = parser.parse_args()

    path = args.arena or os.path.join(tempfile.mkdtemp(), "quickstart.aprn")
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    doc = os.path.join(parent or ".", "quickstart-doc.txt")
    with open(doc, "w") as fh:
        fh.write(DOC)

    print(f"apeiron {ap.__version__} | library: {ap.library_path() or 'auto'}")

    # 1. Arena: create, ingest with the stub embedder (dim 16).
    with ap.Arena(path, size_mb=8, entity_capacity=4096) as arena:
        with ap.Pipeline.stub(arena, embed_dim=16, chunk_size=96) as pipe:
            chunks, nodes = pipe.ingest_file(doc)
        print(f"ingested {chunks} chunks -> {nodes} HNSW nodes, "
              f"dim={arena.embedding_dim}")

        # 2. Vectors: copying access and zero-copy memmap access agree.
        vec = arena.get_vector(0)
        view = arena.vector_block()[0]        # zero-copy row off the mmap
        assert np.array_equal(vec, view)
        print(f"vector[0][:3] = {vec[:3]} (norm {np.linalg.norm(vec):.3f})")

        # 3. Zero-copy text: entity ids map to chunks via the persisted
        #    HNSW node metadata.
        text_view = arena.text_block()
        print(f"chunk 0 text: {text_view.entity_text(0)[:64]!r}...")

        # 4. HNSW search: entity 0's own vector returns entity 0 first.
        with ap.Hnsw(arena, arena.embedding_dim) as index:
            hits = index.search(vec, 3)
            print("search:", [(eid, round(dist, 3)) for eid, dist in hits])

        # 5. CQL: statistics and a vector-aware NEAREST statement. The
        #    top-level `ap.Graph` is the nanobind class (no context
        #    manager); the historical ctypes Graph keeps its `with`
        #    support under apeiron_native.ctypes_api.
        from apeiron_native import ctypes_api
        with ctypes_api.Graph(arena.entity_count) as graph:
            print(ap.cql("STATS", graph=graph).splitlines()[0])
            with ap.Hnsw(arena, arena.embedding_dim) as index:
                print(ap.cql("NEAREST 0 k=2", graph=graph,
                             hnsw=index).splitlines()[0])

    # 6. Python-callable embeddings: serve any function as the external
    #    provider (see apeiron_native.embed_server).
    from apeiron_native.embed_server import embed_cmd
    print("external embedder command example:")
    print(f"  {embed_cmd('mypkg.embedders:embed', dim=384)}")

    # 7. The nanobind layer: one facade over the finished arena, with
    #    writable zero-copy vector views and CQL run() returning
    #    structured rows. Writing needs read_only=False: the default
    #    open is read-only (spec STO-01).
    session = ap.ArenaSession.open(path, read_only=False)
    view = session.vector_view(0)          # zero-copy, writable
    view[0] = 1.0                          # the engine sees it live
    hits = session.hnsw().search(np.asarray(view).tolist(), 2)
    print("nanobind session search:",
          [(eid, round(d, 3)) for eid, d in hits][:2])
    result = session.run("SELECT * FROM nodes")
    print(f"nanobind CQL: {result.success}, {len(result.rows)} node rows")
    session.arena().flush()                  # persist the mutation
    del session

    print(f"\narena kept at {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
