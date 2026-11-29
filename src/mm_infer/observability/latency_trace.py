"""Opt-in same-host monotonic boundaries, buffered outside measured transactions.

Pipe readiness means the wait call returned, not earliest kernel readability.
RPC envelopes include gRPC serialization, transport, queuing and scheduling.
No GPU synchronization is introduced; worker KV spans measure host submission.
"""
from __future__ import annotations

import atexit
from contextlib import contextmanager
from contextvars import ContextVar
from functools import wraps
import gc
import json
import os
import time
from threading import Lock, get_ident

ENV = "MM_INFER_PHASE3_LATENCY_TRACE_PATH"
SCHEMA = "phase3.latency.v1"
MAX_ROWS = 200000
_ROWS = []
_LOCK = Lock()
_CONTEXT = ContextVar("phase3_latency_context", default={})
_GC_ACTIVE = False
_GC_ERROR = None


def _gc_observer(phase, info):
    # Never let a profiling callback affect collection or recurse through itself.
    global _GC_ACTIVE, _GC_ERROR
    if _GC_ACTIVE or not enabled():
        return
    _GC_ACTIVE = True
    try:
        mark("python.gc." + phase, generation=info["generation"],
             thread_id=get_ident(), thread_cpu_ns=time.thread_time_ns())
    except BaseException as exc:
        _GC_ERROR = type(exc).__name__
    finally:
        _GC_ACTIVE = False


def _ensure_gc_observer():
    if _gc_observer not in gc.callbacks:
        gc.callbacks.append(_gc_observer)


def enabled():
    return bool(os.environ.get(ENV, "").strip())


def mark(name, *, at_ns=None, **fields):
    if not enabled():
        return
    timestamp = time.monotonic_ns() if at_ns is None else at_ns
    if len(_ROWS) >= MAX_ROWS:
        raise RuntimeError("latency trace buffer full; finish/flush profiled requests")
    row = {"schema": SCHEMA, "pid": os.getpid(), "mono_ns": timestamp,
           "name": name, **_CONTEXT.get(), **fields}
    _ROWS.append(row)


def flush():
    global _ROWS
    if _GC_ERROR is not None:
        raise RuntimeError(f"latency GC observer failed: {_GC_ERROR}")
    if not _ROWS:
        return
    path = os.environ.get(ENV, "").strip()
    if not path:
        raise RuntimeError("latency trace path removed with pending rows")
    # Detach before encoding/write: existing gRPC threads can append while
    # os.write releases the GIL. Never clear their new rows. Only flushes lock;
    # mark remains a timestamp plus bounded in-memory append.
    with _LOCK:
        rows, _ROWS = _ROWS, []
        try:
            data = ("\n".join(json.dumps(row, separators=(",", ":"), allow_nan=False)
                              for row in rows) + "\n").encode()
            fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
            try:
                if os.write(fd, data) != len(data):
                    raise OSError("short latency trace write")
            finally:
                os.close(fd)
        except BaseException:
            _ROWS = rows + _ROWS
            raise


@contextmanager
def scope(name, **fields):
    if not enabled():
        yield
        return
    token = _CONTEXT.set({**_CONTEXT.get(), **fields})
    mark(name + ".start")
    try:
        yield
    except BaseException as exc:
        mark(name + ".error", error=type(exc).__name__)
        raise
    finally:
        mark(name + ".end")
        _CONTEXT.reset(token)


def boundary(name, identity):
    """Disabled probe calls the original directly; enabled scope preserves errors."""
    def decorate(function):
        @wraps(function)
        def wrapped(*args, **kwargs):
            if not enabled():
                return function(*args, **kwargs)
            with scope(name, **identity(*args, **kwargs)):
                return function(*args, **kwargs)
        return wrapped
    return decorate


@contextmanager
def cpu_scope(name, **fields):
    """Inclusive host wall/thread CPU, not native-only or GPU execution time."""
    if not enabled():
        yield
        return
    _ensure_gc_observer()
    token = _CONTEXT.set({**_CONTEXT.get(), **fields})
    mark(name + ".start", thread_id=get_ident(), thread_cpu_ns=time.thread_time_ns())
    try:
        yield
    except BaseException as exc:
        mark(name + ".error", error=type(exc).__name__)
        raise
    finally:
        mark(name + ".end", thread_id=get_ident(), thread_cpu_ns=time.thread_time_ns())
        _CONTEXT.reset(token)


def committer_cpu_enabled():
    # Most committer calls run outside the stream probe scope.  Check the
    # context first so the normal path avoids an environment lookup.
    if not _CONTEXT.get().get("stream_commit_probe"):
        return False
    return enabled()


def cpu_boundary(name):
    def decorate(function):
        @wraps(function)
        def wrapped(*args, **kwargs):
            if not enabled():
                return function(*args, **kwargs)
            fields = {"stream_commit_probe": True} if name == "stream.append_main" else {}
            if name != "stream.append_main" and not committer_cpu_enabled():
                return function(*args, **kwargs)
            with cpu_scope(name, **fields):
                return function(*args, **kwargs)
        return wrapped
    return decorate


def entry_identity(entry):
    step = entry.next_step
    return {"request_id": entry.request_id,
            "step_id": step.step_id if step is not None else entry.previous_step_id,
            "dispatch_id": step.dispatch_id if step is not None else entry.previous_dispatch_id,
            "previous_step_id": entry.previous_step_id,
            "previous_dispatch_id": entry.previous_dispatch_id,
            "terminal": bool(entry.finished)}


def batch_mark(name, batch, *, at_ns=None):
    if not enabled():
        return
    at_ns = time.monotonic_ns() if at_ns is None else at_ns
    for entry in batch.entries:
        mark(name, at_ns=at_ns, batch_id=batch.batch_id, **entry_identity(entry))


atexit.register(flush)
