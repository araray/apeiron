"""Open a completed field notes arena, inspect its rows and search by vector."""
import sys
from pathlib import Path

import apeiron_native as ap

path = Path(sys.argv[1])
size_mb, remainder = divmod(path.stat().st_size, 1024 * 1024)
if remainder or not size_mb:
    raise ValueError("Expected an arena sized in whole MiB")

with ap.Arena(path, size_mb=size_mb, create=False, read_only=True) as arena:
    if arena.entity_count != 12 or arena.embedding_dim != 8:
        raise ValueError("Expected the 12-note, eight-dimensional sample")
    vectors = arena.vector_block()
    print("shape", vectors.block().shape)
    print(arena.text_block().entity_text(0))
    with ap.Hnsw(arena, dim=arena.embedding_dim) as index:
        print("raw hits", index.search(vectors[0], k=3))
        with ap.ctypes_api.Graph(arena.entity_count) as graph:
            print(ap.cql("NEAREST 0 k=3", graph, index))
