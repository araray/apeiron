"""apeiron_native — nanobind + ctypes Python bindings for the Apeiron engine.

Two layers share one ``libapeiron.so`` mapping:

  - the **nanobind extension** (``apeiron_native/_native.*.so``, built
    from ``src/nanobind_module.cpp``): ``HyperArena``, ``HNSWIndex``,
    ``Graph``, ``Executor``/``QueryResult``,
    ``SchemaDiscoverer``/``SchemaMapping`` and the ``ArenaSession``
    facade — typed classes, zero-copy ``numpy`` views of the vector
    region, Python-callable embedding callbacks wired straight into the
    engine.
  - the **pure-ctypes layer** (``apeiron_native.ctypes_api``): the
    historical binding surface (``Arena``, ``Hnsw``, ``Pipeline``,
    ``cql``, …), importable and functional on its own, no compilation
    required.

Import order matters and is fixed here: ``libapeiron.so`` is loaded
with ``ctypes.CDLL(..., RTLD_GLOBAL)`` *before* ``_native`` is
imported, so the extension's dependency on ``libapeiron.so`` resolves
to the already-mapped library (matched by SONAME) instead of a second
mapping of the same file.

Build the extension with ``bindings/python/build_native.sh`` (see
``bindings/python/README.md``).  When it is missing,
``NANOBIND_AVAILABLE`` is ``False`` and touching a nanobind name
raises ``ImportError`` with that hint — the ctypes layer keeps working.

Public surface
--------------
=========================  ==============================================
``NANOBIND_AVAILABLE``    whether ``_native`` imported
``ApeironError``           exception carrying ``aprn_last_error()`` text
``HyperArena``             nanobind arena (open ro+rw, blobs, views)
``HNSWIndex``              nanobind HNSW (insert/search, get_vector=)
``Graph``                   nanobind graph (top-level name; the ctypes
                           wrapper lives at ``ctypes_api.Graph``)
``Executor``, ``QueryResult``  CQL run → structured Python rows
``SchemaDiscoverer`` …      schema analysis + TOML emit
``ArenaSession``            one-shot facade over an existing .aprn
``Arena``, ``Hnsw``, ``Pipeline``, ``cql``  ctypes layer (re-exported)
``cql2``                    CQL dialect 2: ``Cql2Session``, frozen results
``Superblock``, views, ``load_library`` …  ctypes layer (re-exported)
=========================  ==============================================
"""

from .ctypes_api import (
    ApeironError,
    Arena,
    Hnsw,
    Pipeline,
    Session,
    Superblock,
    TextBlockView,
    VectorBlockView,
    cql,
    ensure_loaded_globally,
    last_error,
    library_path,
    load_library,
    read_hnsw_entity_ids,
    read_superblock,
    version,
)
from . import embed_server
from . import cql2
from . import abi2

# Pre-load libapeiron.so into the global symbol namespace BEFORE the
# extension import (see ensure_loaded_globally's docstring).  A failure
# here is recorded, not raised: the ctypes layer stays importable and
# raises ApeironError on first use, exactly as before.
_preload_error = None
try:
    ensure_loaded_globally()
except ApeironError as exc:
    _preload_error = exc

NANOBIND_AVAILABLE = False
_native_import_error = None
if _preload_error is None:
    # Importing the extension resolves its libapeiron.so dependency
    # against the mapping preloaded above (SONAME match).  NB: no
    # `_native = None` sentinel may precede this — setting that global
    # would shadow the submodule attribute and make the from-import bind
    # None instead of loading the extension.
    try:
        from . import _native
    except ImportError as exc:
        _native_import_error = exc
    else:
        NANOBIND_AVAILABLE = True

_NANOBIND_NAMES = (
    "HyperArena",
    "HNSWIndex",
    "Graph",
    "EntityManager",
    "ComponentRegistry",
    "Executor",
    "QueryResult",
    "ColumnStats",
    "SchemaMapping",
    "SchemaDiscoverer",
    "ArenaSession",
)

if NANOBIND_AVAILABLE:
    globals().update(
        {name: getattr(_native, name) for name in _NANOBIND_NAMES}
    )

__all__ = [
    "NANOBIND_AVAILABLE",
    "ApeironError",
    "Arena",
    "Graph",
    "Hnsw",
    "HyperArena",
    "HNSWIndex",
    "EntityManager",
    "ComponentRegistry",
    "Pipeline",
    "Session",
    "Executor",
    "QueryResult",
    "ColumnStats",
    "SchemaDiscoverer",
    "SchemaMapping",
    "ArenaSession",
    "Superblock",
    "TextBlockView",
    "VectorBlockView",
    "cql",
    "embed_server",
    "cql2",
    "last_error",
    "library_path",
    "load_library",
    "read_hnsw_entity_ids",
    "read_superblock",
    "version",
]


def __getattr__(name):
    if name == "__version__":
        return version()
    if name in _NANOBIND_NAMES:
        if not NANOBIND_AVAILABLE:
            cause = _native_import_error or _preload_error
            hint = (
                "build it with: bindings/python/build_native.sh "
                "(see bindings/python/README.md)"
                if _preload_error is None
                else "libapeiron.so itself is missing — build the engine "
                     "first (cmake -B build && cmake --build build -j)"
            )
            raise ImportError(
                f"apeiron_native.{name} needs the nanobind extension — "
                f"{hint}"
            ) from cause
        return getattr(_native, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
