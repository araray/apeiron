"""The pure-ctypes binding layer for the Apeiron engine C API.

This subpackage is the historical ``apeiron_native`` module, kept
importable and functional beside the nanobind extension (``_native``).
It wraps the stable C API (``include/apeiron/bindings/apeiron_c.h``,
``libapeiron.so``) with no compilation: plain ``ctypes`` plus ``numpy``
are the only requirements.

Differences from the historical top-level module:

  - ``Graph`` here is the *ctypes* graph wrapper.  The top-level
    ``apeiron_native.Graph`` is the nanobind ``ac::Graph`` binding;
    reach the ctypes one via ``apeiron_native.ctypes_api.Graph``.
  - :func:`ensure_loaded_globally` is new: the package ``__init__``
    uses it to pre-load ``libapeiron.so`` with ``RTLD_GLOBAL`` before
    importing the compiled extension, so both layers share one mapping.

Everything else (``Arena``, ``Hnsw``, ``Pipeline``, ``cql``, the
superblock readers, the zero-copy views, the error type and the loading
helpers) is re-exported unchanged.
"""

from ._errors import ApeironError
from ._ctypes import (
    Arena,
    Graph,
    Hnsw,
    Pipeline,
    Session,
    cql,
    EFFECTS,
    effect_mask,
    ensure_loaded_globally,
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

__all__ = [
    "ApeironError",
    "Arena",
    "Graph",
    "Hnsw",
    "Pipeline",
    "Session",
    "Superblock",
    "TextBlockView",
    "VectorBlockView",
    "cql",
    "EFFECTS",
    "effect_mask",
    "ensure_loaded_globally",
    "last_error",
    "library_path",
    "load_library",
    "read_hnsw_entity_ids",
    "read_superblock",
    "version",
]
