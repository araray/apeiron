"""CQL dialect 2 from Python (spec v1.1 Part 15, Part 16 API-01/02).

A :class:`Cql2Session` runs dialect 2 statements and scripts over an arena
through the C ABI (``aprn_cql2_*``), the same engine as ``aprn cql
--dialect 2`` and the C++ ``query::cql2::Session``. It keeps the branches,
the named results and the latest result per kind across calls.

Results are frozen: a :class:`Result` holds the ``aprn.result/2.0``
envelope as immutable Python values (mappings are read-only, lists are
tuples) and the envelope line itself. It stays valid after the session
closes.

Errors are rooted at :class:`~apeiron_native.ApeironError`.
:meth:`Cql2Session.run` never raises for a statement that failed; it
returns the run with the error record last. :meth:`Cql2Session.execute`
raises the error's class (:class:`Cql2InputError`, ...), or
:class:`Cql2PartialError` for a partial result the caller did not accept,
with the records so far on ``exc.run``.

    from apeiron_native.cql2 import Cql2Session
    with Cql2Session("notes.aprn", output_dir="out") as q:
        run = q.execute("PREDICT max=10 AS bridges; FORK rain FROM base; USE rain; "
                        "APPLY bridges; PATHFIND 0 TO 7", script=True)
        path = run.results[-1].data            # {"kind": "path", "nodes": (...), ...}
"""

from __future__ import annotations

import asyncio
import ctypes
import json
import os
import threading
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Mapping

from .ctypes_api import ApeironError, Session
from .ctypes_api._ctypes import _fail, _lib, _take_string

#: The C ABI major this module was written against (APRN_ABI_MAJOR).
ABI_MAJOR = 1
#: The envelope schema every record carries.
RESULT_SCHEMA = "aprn.result/2.0"

__all__ = [
    "ABI_MAJOR",
    "RESULT_SCHEMA",
    "Context",
    "ErrorInfo",
    "Result",
    "Run",
    "Cql2Session",
    "Cql2Error",
    "Cql2InputError",
    "Cql2FileError",
    "Cql2CapabilityError",
    "Cql2LimitError",
    "Cql2ConflictError",
    "Cql2NumericalError",
    "Cql2Interrupted",
    "Cql2PartialError",
    "Cql2DegradedError",
    "abi_version",
]


# ============================================================================
# Frozen results
# ============================================================================

def _freeze(value: Any) -> Any:
    if isinstance(value, dict):
        return MappingProxyType({k: _freeze(v) for k, v in value.items()})
    if isinstance(value, list):
        return tuple(_freeze(v) for v in value)
    return value


@dataclass(frozen=True)
class Context:
    """What a result was computed from (null before execution)."""

    corpus: str
    snapshot: str
    projection: str
    scope: str
    recipe: str
    at: str


@dataclass(frozen=True)
class ErrorInfo:
    """The ``error`` variant: code, stage, message and byte range."""

    code: str
    stage: str
    message: str
    begin: int | None
    end: int | None


@dataclass(frozen=True)
class Result:
    """One ``aprn.result/2.0`` record."""

    schema: str
    operation_id: str
    status: str                     #: OK, DEGRADED, PARTIAL or ERROR
    context: Context | None
    warnings: tuple[str, ...]
    kind: str                       #: the result variant
    data: Mapping[str, Any]         #: the ``result`` object, frozen
    envelope: str                   #: the record as the engine wrote it

    @classmethod
    def from_json(cls, line: str) -> "Result":
        obj = json.loads(line)
        ctx = obj.get("context")
        result = obj.get("result") or {}
        return cls(
            schema=obj.get("schema", ""),
            operation_id=obj.get("operation_id", ""),
            status=obj.get("status", ""),
            context=Context(**ctx) if ctx else None,
            warnings=tuple(obj.get("warnings") or ()),
            kind=result.get("kind", ""),
            data=_freeze(result),
            envelope=line,
        )

    @property
    def ok(self) -> bool:
        return self.status != "ERROR"

    @property
    def error(self) -> ErrorInfo | None:
        if self.status != "ERROR":
            return None
        d = self.data
        return ErrorInfo(d.get("code", ""), d.get("stage", ""), d.get("message", ""),
                         d.get("begin"), d.get("end"))


@dataclass(frozen=True)
class Run:
    """The records of one submission and its UX-01 exit class."""

    results: tuple[Result, ...]
    exit_code: int

    @property
    def complete(self) -> bool:
        """Every statement ran and none failed (a PARTIAL result counts)."""
        return all(r.ok for r in self.results)

    @property
    def partial(self) -> bool:
        return any(r.status == "PARTIAL" for r in self.results)

    @property
    def degraded(self) -> bool:
        """A result was computed under a declared fallback (UX-01 class 8)."""
        return any(r.status == "DEGRADED" for r in self.results)

    @property
    def error(self) -> Result | None:
        for r in self.results:
            if not r.ok:
                return r
        return None

    def __iter__(self):
        return iter(self.results)

    def __len__(self):
        return len(self.results)


# ============================================================================
# Errors
# ============================================================================

class Cql2Error(ApeironError):
    """A dialect 2 statement failed. ``code``, ``stage``, ``begin``/``end``
    (bytes of the submission), ``exit_code`` and the ``run`` so far."""

    exit_code = 2

    def __init__(self, message, *, code="", stage="", begin=None, end=None,
                 exit_code=None, run: Run | None = None):
        super().__init__(message, api="aprn_cql2_run")
        self.code = code
        self.stage = stage
        self.begin = begin
        self.end = end
        if exit_code is not None:
            self.exit_code = exit_code
        self.run = run


class Cql2InputError(Cql2Error):
    """Syntax, validation, an unknown node or name (exit 2)."""
    exit_code = 2


class Cql2FileError(Cql2Error):
    """A file could not be read or written (exit 3)."""
    exit_code = 3


class Cql2CapabilityError(Cql2Error):
    """Unsupported, not granted or unavailable here (exit 4)."""
    exit_code = 4


class Cql2LimitError(Cql2Error):
    """A declared limit refused the work (exit 5)."""
    exit_code = 5


class Cql2PartialError(Cql2LimitError):
    """A result came back PARTIAL and the caller did not accept it."""


class Cql2ConflictError(Cql2Error):
    """Stale or conflicting state: the baseline, a used name, nothing to
    undo (exit 6)."""
    exit_code = 6


class Cql2NumericalError(Cql2Error):
    """A numerical failure (exit 7)."""
    exit_code = 7


class Cql2DegradedError(Cql2Error):
    """A result came back DEGRADED (computed under a declared fallback) and
    the caller did not accept it (exit 8)."""
    exit_code = 8


class Cql2Interrupted(Cql2Error):
    """The statement was cancelled (exit 130)."""
    exit_code = 130


_BY_EXIT = {2: Cql2InputError, 3: Cql2FileError, 4: Cql2CapabilityError,
            5: Cql2LimitError, 6: Cql2ConflictError, 7: Cql2NumericalError,
            8: Cql2DegradedError, 130: Cql2Interrupted}


def abi_version() -> tuple[int, int]:
    """The library's C ABI version ``(major, minor)``."""
    lib = _lib()
    if not hasattr(lib, "aprn_abi_version"):
        return (1, 0)
    v = int(lib.aprn_abi_version())
    return (v >> 16, v & 0xFFFF)


# ============================================================================
# The session
# ============================================================================

class Cql2Session:
    """A dialect 2 session over an arena.

    ``source`` is an open :class:`~apeiron_native.Session` (shared; it may
    be closed before this one) or a path, opened read-only and owned.
    ``output_dir`` grants ``SAVE`` a directory. ``operation_prefix`` fixes
    the operation ids (``<prefix>.<n>``), for reproducible records.
    ``limits`` sets the ``[query]`` limits by name (``max_rows``,
    ``max_results``, ``max_statement_bytes``, ``max_tokens``,
    ``max_ast_depth``, ``max_statements``, ``homology_max_edges``,
    ``homology_max_triangles``, ``deadline_ms``; 0 is none).
    ``embed_cmd``/``embed_model`` give a path-opened session its encoder for
    ``SEARCH`` (as ``aprn --embed-cmd``); without one ``SEARCH`` is
    ``UNAVAILABLE``.
    """

    def __init__(self, source, *, output_dir=None, operation_prefix: str | None = None,
                 graph_k: int = 0, embed_cmd: str | None = None,
                 embed_model: str | None = None, limits: Mapping[str, int] | None = None,
                 abi_major: int = ABI_MAJOR):
        lib = _lib()
        if not hasattr(lib, "aprn_cql2_open"):
            major, minor = abi_version()
            raise ApeironError(f"this libapeiron (ABI {major}.{minor}) has no CQL dialect 2; "
                               "ABI 1.1 or later is needed", api="aprn_cql2_open")
        if isinstance(source, Session):
            self._owned = None
            session = source
        else:
            self._owned = Session(os.fspath(source), read_only=True, graph_k=graph_k,
                                  embed_cmd=embed_cmd, embed_model=embed_model)
            session = self._owned
        session._check_open()
        self.output_dir = None if output_dir is None else os.fspath(output_dir)
        out = ctypes.c_void_p()
        status = lib.aprn_cql2_open(
            session._handle, int(abi_major),
            None if self.output_dir is None else self.output_dir.encode("utf-8"),
            None if operation_prefix is None else operation_prefix.encode("utf-8"),
            ctypes.byref(out))
        if status != 0 or out.value is None:
            err = _fail("aprn_cql2_open")
            if self._owned is not None:
                self._owned.close()
            raise err
        self._handle = out.value
        # One run at a time; close() cancels a running one and waits.
        self._lock = threading.Lock()
        self._closing = False
        for name, value in (limits or {}).items():
            self.set_limit(name, value)
        # The arena session may close now: the native handle shares it.
        if self._owned is not None:
            self._owned.close()
            self._owned = None

    # ---- lifecycle --------------------------------------------------------

    def _check_open(self):
        if self._handle is None:
            raise ApeironError("Cql2Session is closed", api="aprn_cql2_*")

    def close(self):
        """Cancel a running submission, wait for it, and release the
        session (idempotent). Results already returned stay valid."""
        handle = self._handle
        if handle is None:
            return
        self._closing = True
        # A cancel only reaches a run that is inside the native call, so
        # repeat it until the running call (if any) has returned.
        while not self._lock.acquire(timeout=0.005):
            _lib().aprn_cql2_cancel(handle)
        try:
            if self._handle is not None:
                _lib().aprn_cql2_close(self._handle)
                self._handle = None
        finally:
            self._lock.release()

    def __enter__(self):
        self._check_open()
        return self

    def __exit__(self, *_exc):
        self.close()
        return False

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass

    def __repr__(self):
        return f"<Cql2Session {'closed' if self._handle is None else 'open'}>"

    # ---- running ----------------------------------------------------------

    def run(self, text: str, *, script: bool = False) -> Run:
        """Check ``text`` whole, then run it until the first error. Never
        raises for a failed statement: the error is the last record."""
        self._check_open()
        raw = text.encode("utf-8")
        out = ctypes.c_void_p()
        with self._lock:
            self._check_open()
            if self._closing:
                raise ApeironError("Cql2Session is closing", api="aprn_cql2_run")
            code = _lib().aprn_cql2_run(self._handle, raw, len(raw), 1 if script else 0,
                                        ctypes.byref(out))
        if out.value is None:
            raise _fail("aprn_cql2_run", text[:60])
        body = _take_string(out.value)
        results = tuple(Result.from_json(l) for l in body.splitlines() if l.strip())
        return Run(results=results, exit_code=int(code))

    def execute(self, text: str, *, script: bool = False, allow_partial: bool = False,
                allow_degraded: bool = False) -> Run:
        """As :meth:`run`, raising the first error's class,
        :class:`Cql2PartialError` for an unaccepted PARTIAL result or
        :class:`Cql2DegradedError` for an unaccepted DEGRADED one."""
        run = self.run(text, script=script)
        bad = run.error
        if bad is not None:
            e = bad.error
            assert e is not None
            cls = _BY_EXIT.get(run.exit_code, Cql2Error)
            raise cls(f"{e.code} ({e.stage}): {e.message}", code=e.code, stage=e.stage,
                      begin=e.begin, end=e.end, exit_code=run.exit_code, run=run)
        if run.partial and not allow_partial:
            first = next(r for r in run.results if r.status == "PARTIAL")
            raise Cql2PartialError("a result is PARTIAL: " + "; ".join(first.warnings),
                                   code="PARTIAL", stage="execute", exit_code=5, run=run)
        if run.degraded and not allow_degraded:
            first = next(r for r in run.results if r.status == "DEGRADED")
            raise Cql2DegradedError("a result is DEGRADED: " + "; ".join(first.warnings),
                                    code="DEGRADED", stage="execute", exit_code=8, run=run)
        return run

    async def arun(self, text: str, *, script: bool = False) -> Run:
        """:meth:`run` on a worker thread, off the event loop. Cancelling
        the awaiting task cancels the native run and waits for it."""
        task = asyncio.ensure_future(asyncio.to_thread(self.run, text, script=script))
        try:
            return await asyncio.shield(task)
        except asyncio.CancelledError:
            self.cancel()
            try:
                await task
            except Exception:
                pass
            raise

    def set_limit(self, name: str, value: int):
        """Set one ``[query]`` limit for later submissions (0 is none)."""
        self._check_open()
        with self._lock:
            status = _lib().aprn_cql2_set_limit(self._handle, name.encode("utf-8"), int(value))
        if status != 0:
            raise _fail("aprn_cql2_set_limit", name)

    def bind_map(self, name: str, source, target=None, weights=None):
        """Bind a restriction map for ``CONSISTENCY mode=coordinates
        maps=NAME``: the stalk coordinates compared at each relation's
        source endpoint, those at its target (default: the same) and their
        weights (default: all 1; 0 drops a comparison)."""
        self._check_open()
        source = [int(i) for i in source]
        n = len(source)
        if n == 0 or (target is not None and len(target) != n) or (weights is not None and len(weights) != n):
            raise ValueError("bind_map: source, target and weights need the same nonzero length")
        u32 = ctypes.c_uint32 * n
        src = u32(*source)
        tgt = None if target is None else u32(*[int(i) for i in target])
        wts = None if weights is None else (ctypes.c_float * n)(*[float(w) for w in weights])
        with self._lock:
            status = _lib().aprn_cql2_bind_map(self._handle, name.encode("utf-8"), src, n, tgt, wts)
        if status != 0:
            raise _fail("aprn_cql2_bind_map", name)

    def cancel(self):
        """Stop the running submission (any thread); later runs are not
        affected."""
        if self._handle is not None:
            _lib().aprn_cql2_cancel(self._handle)

    # ---- state ------------------------------------------------------------

    def result(self, name: str) -> Result | None:
        """A named result, or ``None``."""
        self._check_open()
        with self._lock:
            ptr = _lib().aprn_cql2_result(self._handle, name.encode("utf-8"))
        if ptr is None:
            return None
        return Result.from_json(_take_string(ptr))

    def environment(self) -> Mapping[str, Any]:
        """``{"active", "branches", "results": {name: kind}}``."""
        self._check_open()
        with self._lock:
            ptr = _lib().aprn_cql2_environment(self._handle)
        if ptr is None:
            raise _fail("aprn_cql2_environment")
        return _freeze(json.loads(_take_string(ptr)))
