"""The typed-result C ABI (``aprn_v2_*``, apeiron_v2.h) from Python.

Two adapters over the same symbols, with one interface:

* :class:`Abi2Session` calls the library through ctypes;
* :func:`open_session` with ``backend="nanobind"`` uses the compiled
  extension (``_native.Abi2``), which calls the same C functions.

A session opens an arena read-only and runs CQL dialect 2, one statement
per :meth:`~Abi2Session.execute`. Each call returns a :class:`Reply`: the
status the C call returned (0 OK, 1 DEGRADED, 2 PARTIAL, a negative error
class) and the frozen :class:`~apeiron_native.cql2.Result` of its
``aprn.result/2.0`` envelope. A domain error is a reply, not an exception;
only a failed open raises (:class:`Abi2OpenError`, with the ERROR envelope).

    from apeiron_native import abi2
    with abi2.open_session("notes.aprn", experiments=True,
                           options={"output_dir": "out"}) as q:
        reply = q.execute("PATHFIND 0 TO 7")
        reply.status, reply.result.data["nodes"]
"""

from __future__ import annotations

import ctypes
import json
import os
from dataclasses import dataclass
from typing import Any, Mapping

from .cql2 import Result
from .ctypes_api import ApeironError
from .ctypes_api._ctypes import _lib

#: The ABI major these adapters were written against (APRN_V2_ABI_MAJOR).
ABI_MAJOR = 2
#: aprn_v2_options.flags bit 0: transient experiments (branches).
FLAG_EXPERIMENTS = 0x1

#: Status names by value (apeiron_v2.h).
STATUS = {
    0: "OK", 1: "DEGRADED", 2: "PARTIAL", -1: "INVALID", -2: "UNAVAILABLE", -3: "IO",
    -4: "LIMIT", -5: "CANCELED", -6: "STALE", -7: "NUMERICAL", -8: "INTERNAL", -9: "VERSION",
}

__all__ = ["ABI_MAJOR", "FLAG_EXPERIMENTS", "STATUS", "Reply", "Abi2OpenError", "Abi2Session",
           "NativeAbi2Session", "CancelToken", "open_session", "abi_major"]


@dataclass(frozen=True)
class Reply:
    """One call's outcome: the C status and the envelope as a frozen Result."""

    status: int
    result: Result

    @property
    def ok(self) -> bool:
        return self.status >= 0


class Abi2OpenError(ApeironError):
    """aprn_v2_open failed; ``status`` and ``envelope`` (the ERROR record, or None)."""

    def __init__(self, status: int, envelope: str | None):
        self.status = status
        self.envelope = envelope
        message = f"aprn_v2_open: {STATUS.get(status, status)}"
        if envelope:
            message += ": " + json.loads(envelope)["result"]["message"]
        super().__init__(message, api="aprn_v2_open")


class _Bytes(ctypes.Structure):
    _fields_ = [("data", ctypes.c_void_p), ("size", ctypes.c_size_t)]


class _Options(ctypes.Structure):
    _fields_ = [("struct_size", ctypes.c_uint32), ("abi_major", ctypes.c_uint32),
                ("max_scratch_bytes", ctypes.c_uint64), ("max_workers", ctypes.c_uint32),
                ("flags", ctypes.c_uint32), ("options_json", _Bytes)]


def _v2():
    lib = _lib()
    if not getattr(lib, "_aprn_v2_bound", False):
        p = ctypes.c_void_p
        pp = ctypes.POINTER(ctypes.c_void_p)
        lib.aprn_v2_abi_major.argtypes = []
        lib.aprn_v2_abi_major.restype = ctypes.c_uint32
        lib.aprn_v2_open.argtypes = [_Bytes, ctypes.POINTER(_Options), pp, pp]
        lib.aprn_v2_open.restype = ctypes.c_int32
        lib.aprn_v2_execute.argtypes = [p, _Bytes, p, pp]
        lib.aprn_v2_execute.restype = ctypes.c_int32
        lib.aprn_v2_capabilities.argtypes = [p, pp]
        lib.aprn_v2_capabilities.restype = ctypes.c_int32
        lib.aprn_v2_result_json.argtypes = [p, ctypes.POINTER(_Bytes)]
        lib.aprn_v2_result_json.restype = ctypes.c_int32
        lib.aprn_v2_result_status.argtypes = [p]
        lib.aprn_v2_result_status.restype = ctypes.c_int32
        lib.aprn_v2_result_release.argtypes = [p]
        lib.aprn_v2_result_release.restype = None
        lib.aprn_v2_close.argtypes = [p]
        lib.aprn_v2_close.restype = None
        lib.aprn_v2_cancel_new.argtypes = []
        lib.aprn_v2_cancel_new.restype = p
        lib.aprn_v2_cancel_request.argtypes = [p]
        lib.aprn_v2_cancel_request.restype = None
        lib.aprn_v2_cancel_release.argtypes = [p]
        lib.aprn_v2_cancel_release.restype = None
        lib._aprn_v2_bound = True
    return lib


def abi_major() -> int:
    """The library's ABI 2 major (2)."""
    return int(_v2().aprn_v2_abi_major())


def _bytes(raw: bytes) -> tuple[_Bytes, Any]:
    """A view of `raw` and the buffer that keeps it alive for the call."""
    if not raw:
        return _Bytes(None, 0), None
    buf = ctypes.create_string_buffer(raw, len(raw))
    return _Bytes(ctypes.cast(buf, ctypes.c_void_p), len(raw)), buf


def _take(lib, handle: int | None) -> str | None:
    """The result's JSON, and the result released."""
    if not handle:
        return None
    try:
        span = _Bytes()
        if lib.aprn_v2_result_json(handle, ctypes.byref(span)) != 0:
            return None
        return ctypes.string_at(span.data, span.size).decode("utf-8")
    finally:
        lib.aprn_v2_result_release(handle)


def _options_json(options: Mapping[str, Any] | None) -> bytes:
    return json.dumps(dict(options or {}), separators=(",", ":")).encode("utf-8")


class Abi2Session:
    """An ABI 2 session through ctypes."""

    backend = "ctypes"

    def __init__(self, path, *, experiments: bool = False, options: Mapping[str, Any] | None = None):
        lib = _v2()
        self._handle = None
        raw_path = os.fsencode(path)
        path_b, keep_path = _bytes(raw_path)
        json_b, keep_json = _bytes(_options_json(options))
        o = _Options(ctypes.sizeof(_Options), ABI_MAJOR, 0, 0,
                     FLAG_EXPERIMENTS if experiments else 0, json_b)
        out = ctypes.c_void_p()
        err = ctypes.c_void_p()
        status = lib.aprn_v2_open(path_b, ctypes.byref(o), ctypes.byref(out), ctypes.byref(err))
        del keep_path, keep_json
        envelope = _take(lib, err.value)
        if status != 0:
            raise Abi2OpenError(status, envelope)
        self._handle = out.value

    def execute(self, statement: str, *, cancel: "CancelToken | None" = None) -> Reply:
        lib = _v2()
        if self._handle is None:
            raise ApeironError("the session is closed", api="aprn_v2_execute")
        text_b, keep = _bytes(statement.encode("utf-8"))
        out = ctypes.c_void_p()
        status = lib.aprn_v2_execute(self._handle, text_b, cancel._handle if cancel else None,
                                     ctypes.byref(out))
        del keep
        envelope = _take(lib, out.value)
        if envelope is None:
            raise ApeironError(f"aprn_v2_execute returned {status} without a result",
                               api="aprn_v2_execute")
        return Reply(status, Result.from_json(envelope))

    def capabilities(self) -> Mapping[str, Any]:
        lib = _v2()
        if self._handle is None:
            raise ApeironError("the session is closed", api="aprn_v2_capabilities")
        out = ctypes.c_void_p()
        status = lib.aprn_v2_capabilities(self._handle, ctypes.byref(out))
        text = _take(lib, out.value)
        if status != 0 or text is None:
            raise ApeironError(f"aprn_v2_capabilities returned {status}", api="aprn_v2_capabilities")
        return json.loads(text)

    def close(self) -> None:
        if self._handle is not None:
            _v2().aprn_v2_close(self._handle)
            self._handle = None

    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        self.close()

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass


class CancelToken:
    """An aprn_v2_cancel token (ctypes): request() from any thread."""

    def __init__(self):
        self._handle = _v2().aprn_v2_cancel_new()
        if not self._handle:
            raise MemoryError("aprn_v2_cancel_new")

    def request(self) -> None:
        _v2().aprn_v2_cancel_request(self._handle)

    def __del__(self):
        if getattr(self, "_handle", None):
            _v2().aprn_v2_cancel_release(self._handle)
            self._handle = None


class NativeAbi2Session:
    """An ABI 2 session through the nanobind extension (``_native.Abi2``)."""

    backend = "nanobind"

    def __init__(self, path, *, experiments: bool = False, options: Mapping[str, Any] | None = None):
        from . import _native
        self._s = _native.Abi2(os.fsdecode(os.fspath(path)), FLAG_EXPERIMENTS if experiments else 0,
                               _options_json(options).decode("utf-8"))
        if self._s.open_status != 0:
            status, envelope = self._s.open_status, self._s.open_error or None
            self._s = None
            raise Abi2OpenError(status, envelope)

    def execute(self, statement: str) -> Reply:
        if self._s is None:
            raise ApeironError("the session is closed", api="aprn_v2_execute")
        status, envelope = self._s.execute(statement)
        return Reply(status, Result.from_json(envelope))

    def capabilities(self) -> Mapping[str, Any]:
        if self._s is None:
            raise ApeironError("the session is closed", api="aprn_v2_capabilities")
        status, text = self._s.capabilities()
        if status != 0:
            raise ApeironError(f"aprn_v2_capabilities returned {status}", api="aprn_v2_capabilities")
        return json.loads(text)

    def close(self) -> None:
        if self._s is not None:
            self._s.close()
            self._s = None

    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        self.close()


def open_session(path, *, backend: str = "ctypes", experiments: bool = False,
                 options: Mapping[str, Any] | None = None):
    """An ABI 2 session through ``backend`` ("ctypes" or "nanobind")."""
    if backend == "ctypes":
        return Abi2Session(path, experiments=experiments, options=options)
    if backend == "nanobind":
        return NativeAbi2Session(path, experiments=experiments, options=options)
    raise ValueError(f"unknown backend {backend!r}: ctypes or nanobind")
