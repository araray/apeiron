"""apeiron_native — pure-ctypes Python bindings for the Apeiron engine.

Wraps the stable C API (``include/apeiron/bindings/apeiron_c.h``,
``libapeiron.so``) with no compilation and no compiled extension modules:
plain ``ctypes`` plus ``numpy`` are the only requirements.  The C API
already covers arena lifecycle, blob-heap and vector access, HNSW insert
and search, graphs, the ingestion pipeline (stub/external/file embedding
providers) and CQL execution, so the whole engine is reachable from
here.

Install-free usage (nothing is pip-installed by this project)::

    cd bindings/python
    PYTHONPATH=. APRN_LIB=../..../build/libapeiron.so python3
    # or simply rely on the automatic ``build*/libapeiron.so`` lookup:
    PYTHONPATH=. python3 -c "import apeiron_native as ap; print(ap.version())"

Public surface
--------------
=====================  ====================================================
``ApeironError``      exception carrying ``aprn_last_error()`` text
``load_library()``     load/point-at ``libapeiron.so`` (env ``APRN_LIB``)
``version()``          engine version string
``Arena``              open/flush/close, counts, ``get_vector``,
                       ``blob_read``, zero-copy ``vector_block()`` /
                       ``text_block()`` views
``Hnsw``              ``insert``, ``search(k)``, ``node_count``
``Graph``              ``add_edge``, ``degree``, ``num_nodes``,
                       ``num_edges``
``Pipeline``           ``stub`` / ``external`` / ``file`` providers +
                       ``ingest_file``
``cql()``              execute a CQL query, get formatted text back
``embed_server``       serve a Python callable as the external
                       embedding provider over the length-prefixed
                       protocol
=====================  ====================================================

Upgrade path
-----------
These bindings are deliberately thin.  When an in-process embedding
callback (CQL SEARCH), GIL-free concurrency or lower per-call overhead
becomes necessary, the documented tier-2 upgrade is nanobind (or
pybind11) over the same C API — the repo's spec calls this out for the
Rust side too (``bindings/rust``).  Everything here is additive, so a
nanobind package can land beside ``apeiron_native`` without churn.
"""

from ._errors import ApeironError
from ._ctypes import (
    Arena,
    Graph,
    Hnsw,
    Pipeline,
    cql,
    last_error,
    library_path,
    load_library,
    version,
)
from ._layout import (
    Superblock,
    TextBlockView,
    VectorBlockView,
    read_hnsw_entity_ids,
    read_superblock,
)
from . import embed_server

__all__ = [
    "ApeironError",
    "Arena",
    "Graph",
    "Hnsw",
    "Pipeline",
    "Superblock",
    "TextBlockView",
    "VectorBlockView",
    "cql",
    "embed_server",
    "last_error",
    "library_path",
    "load_library",
    "read_hnsw_entity_ids",
    "read_superblock",
    "version",
]


def __getattr__(name):
    # Lazy dunder so importing the package stays cheap and side-effect free.
    if name == "__version__":
        return version()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
