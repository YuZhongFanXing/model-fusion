from __future__ import annotations

from concurrent.futures import Future
from dataclasses import dataclass
import os
import inspect
import threading
import time
from typing import Callable

from mm_infer.main.fusion import FusionTimeoutError
from mm_infer.protocol import SparseDiff, VerificationDiffBundle


@dataclass(frozen=True)
class AsyncDiffKey:
    request_id: str
    step_id: int
    dispatch_id: int
    subquery_id: int = 0
    revision: int = 0
    view_id: str = ""
    canonical_index: int = 0


@dataclass(frozen=True)
class AsyncStepState:
    is_generate_step: bool
    diff: SparseDiff | None = None
    verification_bundle: VerificationDiffBundle | None = None
    completed: bool = False
    cancelled: bool = False
    error: str = ""
    arrival_ts_s: float | None = None


class VersionedAsyncDiffStore:
    def __init__(self, *, max_entries: int = 10000) -> None:
        self.drain = None
        self._max_entries = max_entries
        self._lock = threading.Lock()
        self._events: dict[AsyncDiffKey, threading.Event] = {}
        self._states: dict[AsyncDiffKey, AsyncStepState] = {}
        self._keys_by_request: dict[str, set[AsyncDiffKey]] = {}

    def reserve(self, key: AsyncDiffKey, *, is_generate_step: bool) -> None:
        with self._lock:
            if key in self._events:
                raise RuntimeError(f"duplicate asynchronous dispatch key: {key}")
            if len(self._events) >= self._max_entries:
                raise RuntimeError("versioned asynchronous diff store is full")
            self._events[key] = threading.Event()
            self._states[key] = AsyncStepState(is_generate_step=is_generate_step)
            self._keys_by_request.setdefault(key.request_id, set()).add(key)

    def publish_diff(
        self,
        key: AsyncDiffKey,
        diff: SparseDiff,
        verification_bundle: VerificationDiffBundle | None = None,
    ) -> bool:
        return self._publish(
            key,
            diff=diff,
            verification_bundle=verification_bundle,
            completed=False,
            cancelled=False,
            error="",
        )

    def publish_complete(self, key: AsyncDiffKey) -> bool:
        return self._publish(
            key, diff=None, verification_bundle=None, completed=True, cancelled=False, error=""
        )

    def publish_cancelled(self, key: AsyncDiffKey) -> bool:
        return self._publish(
            key, diff=None, verification_bundle=None, completed=False, cancelled=True, error=""
        )

    def publish_error(self, key: AsyncDiffKey, error: str) -> bool:
        return self._publish(
            key, diff=None, verification_bundle=None, completed=False, cancelled=False, error=error
        )

    def _publish(
        self,
        key: AsyncDiffKey,
        *,
        diff: SparseDiff | None,
        verification_bundle: VerificationDiffBundle | None,
        completed: bool,
        cancelled: bool,
        error: str,
    ) -> bool:
        with self._lock:
            event = self._events.get(key)
            current = self._states.get(key)
            if event is None or current is None:
                return False
            if (
                current.diff is not None
                or current.completed
                or current.cancelled
                or current.error
            ):
                raise RuntimeError(f"duplicate asynchronous result for {key}")
            self._states[key] = AsyncStepState(
                is_generate_step=current.is_generate_step,
                diff=diff,
                verification_bundle=verification_bundle,
                completed=completed,
                cancelled=cancelled,
                error=error,
                arrival_ts_s=time.time(),
            )
            event.set()
            return True

    def bound(self, *, step_id: int, dispatch_id: int) -> "BoundAsyncDiffProvider":
        return BoundAsyncDiffProvider(self, step_id=step_id, dispatch_id=dispatch_id)

    def _state(self, key: AsyncDiffKey) -> AsyncStepState:
        with self._lock:
            try:
                return self._states[key]
            except KeyError as exc:
                raise RuntimeError(f"asynchronous dispatch key is not reserved: {key}") from exc

    def contains(self, key: AsyncDiffKey) -> bool:
        with self._lock:
            return key in self._states

    def resolve_key(
        self, request_id: str, step_id: int, dispatch_id: int
    ) -> AsyncDiffKey:
        with self._lock:
            matches = [
                key
                for key in self._keys_by_request.get(request_id, set())
                if key.step_id == step_id and key.dispatch_id == dispatch_id
            ]
        if len(matches) != 1:
            raise RuntimeError(
                "asynchronous dispatch identity is missing or ambiguous: "
                f"request={request_id} step={step_id} dispatch={dispatch_id}"
            )
        return matches[0]

    def _wait(self, key: AsyncDiffKey, timeout_s: float) -> AsyncStepState:
        with self._lock:
            event = self._events.get(key)
        if event is None:
            raise RuntimeError(f"asynchronous dispatch key is not reserved: {key}")
        started = time.monotonic()
        if self.drain is not None and not event.is_set():
            self.drain(key.request_id, timeout_s)
        if not event.wait(max(0.0, timeout_s - (time.monotonic() - started))):
            raise FusionTimeoutError(
                "timed out waiting for asynchronous Domain result "
                f"request={key.request_id} step={key.step_id} dispatch={key.dispatch_id}"
            )
        state = self._state(key)
        if state.error:
            raise RuntimeError(state.error)
        return state

    def _wait_if_present(
        self,
        key: AsyncDiffKey,
        timeout_s: float,
    ) -> AsyncStepState | None:
        with self._lock:
            event = self._events.get(key)
        if event is None:
            return None
        started = time.monotonic()
        if self.drain is not None and not event.is_set():
            self.drain(key.request_id, timeout_s)
        if not event.wait(max(0.0, timeout_s - (time.monotonic() - started))):
            raise FusionTimeoutError(
                "timed out waiting for asynchronous Domain result "
                f"request={key.request_id} step={key.step_id} dispatch={key.dispatch_id}"
            )
        with self._lock:
            state = self._states.get(key)
        if state is None:
            return None
        if state.error:
            raise RuntimeError(state.error)
        return state

    def close(self, keys: list[AsyncDiffKey]) -> None:
        with self._lock:
            for key in keys:
                self._events.pop(key, None)
                self._states.pop(key, None)
                request_keys = self._keys_by_request.get(key.request_id)
                if request_keys is not None:
                    request_keys.discard(key)
                    if not request_keys:
                        self._keys_by_request.pop(key.request_id, None)

    def cleanup_request(self, request_id: str) -> None:
        with self._lock:
            keys = list(self._keys_by_request.pop(request_id, set()))
            for key in keys:
                event = self._events.pop(key, None)
                if event is not None:
                    event.set()
                self._states.pop(key, None)

    def clear(self) -> None:
        with self._lock:
            self._events.clear()
            self._states.clear()
            self._keys_by_request.clear()


class BoundAsyncDiffProvider:
    def __init__(
        self,
        store: VersionedAsyncDiffStore,
        *,
        step_id: int,
        dispatch_id: int,
    ) -> None:
        self._store = store
        self._step_id = int(step_id)
        self._dispatch_id = int(dispatch_id)

    def key(self, request_id: str) -> AsyncDiffKey:
        return self._store.resolve_key(
            str(request_id), self._step_id, self._dispatch_id
        )

    def contains(self, request_id: str) -> bool:
        try:
            key = self.key(request_id)
        except RuntimeError:
            return False
        return self._store.contains(key)

    def is_generate_step(self, request_id: str) -> bool:
        return self._store._state(self.key(request_id)).is_generate_step

    def has_diff(self, request_id: str) -> bool:
        return self._store._state(self.key(request_id)).diff is not None

    def diff_arrival_ts_s(self, request_id: str) -> float | None:
        return self._store._state(self.key(request_id)).arrival_ts_s

    def wait_for_sparse_diff(self, request_id: str, timeout_s: float) -> SparseDiff:
        state = self._store._wait(self.key(request_id), timeout_s)
        if state.cancelled:
            raise RuntimeError(
                f"asynchronous dispatch was cancelled for {self.key(request_id)}"
            )
        if state.diff is None:
            raise RuntimeError(f"asynchronous sparse diff is missing for {self.key(request_id)}")
        return state.diff

    def wait_for_verification_bundle(
        self, request_id: str, timeout_s: float
    ) -> VerificationDiffBundle:
        state = self._store._wait(self.key(request_id), timeout_s)
        if state.cancelled:
            raise RuntimeError(
                f"asynchronous dispatch was cancelled for {self.key(request_id)}"
            )
        if state.verification_bundle is None:
            raise RuntimeError(
                f"asynchronous verification bundle is missing for {self.key(request_id)}"
            )
        return state.verification_bundle

    def wait_was_cancelled(self, request_id: str, timeout_s: float) -> bool:
        return self._store._wait(self.key(request_id), timeout_s).cancelled

    def wait_until_settled(self, request_id: str, timeout_s: float) -> bool:
        return self._store._wait_if_present(self.key(request_id), timeout_s) is not None

    def wait_for_completion(self, request_id: str, timeout_s: float) -> None:
        state = self._store._wait(self.key(request_id), timeout_s)
        if state.cancelled:
            raise RuntimeError(
                f"asynchronous dispatch was cancelled for {self.key(request_id)}"
            )
        if not state.completed:
            raise RuntimeError(f"asynchronous prefill completion is missing for {self.key(request_id)}")

    def close(self, request_ids: list[str]) -> None:
        self._store.close([self.key(request_id) for request_id in request_ids])


class VersionedAsyncRuntime:
    def __init__(self) -> None:
        self.store = VersionedAsyncDiffStore()
        self.store.drain = self.drain_request
        self._transactions = []
        self._locks_guard = threading.Lock()
        self._request_locks: dict[str, threading.Lock] = {}

    def request_lock(self, request_id: str) -> threading.Lock:
        with self._locks_guard:
            return self._request_locks.setdefault(request_id, threading.Lock())

    def submit(self, function, *args, request_ids=()) -> Future:
        # Start the RPC now; only consume its result when the native caller
        # needs it. No Python executor, callback thread or polling loop.
        result = Future()
        try:
            if not inspect.isgeneratorfunction(function):
                raise TypeError("asynchronous dispatch requires an RPC transaction")
            transaction = function(*args)
            if not inspect.isgenerator(transaction):
                raise TypeError("asynchronous dispatch requires an RPC transaction")
            state = {"generator": transaction, "result": result,
                     "request_ids": frozenset(request_ids), "pending": None}
            self._transactions.append(state)
            self._advance(state)
            return result
        except BaseException as exc:
            if not result.done():
                result.set_exception(exc)
            raise

    def _advance(self, state, value=None, error=None):
        try:
            while True:
                operation = (state["generator"].throw(error) if error is not None
                             else state["generator"].send(value))
                try:
                    state["pending"] = operation.start()
                    return
                except Exception as exc:
                    error = exc
        except StopIteration as stop:
            state["result"].set_result(stop.value)
            self._transactions.remove(state)
        except BaseException as exc:
            state["result"].set_exception(exc)
            self._transactions.remove(state)
            raise

    def drain_request(self, request_id, timeout_s):
        deadline = time.monotonic() + timeout_s
        for state in list(self._transactions):
            if request_id not in state["request_ids"]:
                continue
            while not state["result"].done():
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise FusionTimeoutError(f"Domain RPC deadline expired: {request_id}")
                try:
                    value = state["pending"].result(timeout=remaining)
                except Exception as exc:
                    self._advance(state, error=exc)
                else:
                    self._advance(state, value=value)
            state["result"].result()

    def cleanup_request(self, request_id: str) -> None:
        for state in list(self._transactions):
            if request_id not in state["request_ids"]:
                continue
            state["request_ids"] = state["request_ids"] - {request_id}
            if not state["request_ids"]:
                state["pending"].cancel()
                state["generator"].close()
                state["result"].cancel()
                self._transactions.remove(state)
        self.store.cleanup_request(request_id)
        with self._locks_guard:
            self._request_locks.pop(request_id, None)

    def shutdown(self) -> None:
        for state in list(self._transactions):
            state["pending"].cancel()
            state["generator"].close()
            state["result"].cancel()
        self._transactions.clear()
        self.store.clear()
        with self._locks_guard:
            self._request_locks.clear()


_RUNTIME: VersionedAsyncRuntime | None = None
_RUNTIME_LOCK = threading.Lock()


def versioned_async_runtime() -> VersionedAsyncRuntime:
    global _RUNTIME
    with _RUNTIME_LOCK:
        if _RUNTIME is None:
            _RUNTIME = VersionedAsyncRuntime()
        return _RUNTIME


def cleanup_async_request(request_id: str) -> None:
    if _RUNTIME is not None:
        _RUNTIME.cleanup_request(request_id)


def reset_versioned_async_runtime() -> None:
    global _RUNTIME
    with _RUNTIME_LOCK:
        runtime, _RUNTIME = _RUNTIME, None
    if runtime is not None:
        runtime.shutdown()
