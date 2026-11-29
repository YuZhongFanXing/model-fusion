from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from itertools import count
from weakref import WeakKeyDictionary

from mm_infer.protocol import SparseDiff
from mm_infer.utils.immutability import freeze_dataclass_containers


@dataclass(frozen=True)
class MainDispatchRecord:
    dispatch_id: int
    step_id: int
    request_ids: list[str]
    diffs_by_request_id: dict[str, SparseDiff]
    created_at_s: float

    def __post_init__(self) -> None:
        freeze_dataclass_containers(self)


_MAX_RECORDS = 10000


class MainDispatchRegistry:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._dispatch_ids = count(1)
        self._step_ids = count(1)
        self._records: dict[int, MainDispatchRecord] = {}
        self._metadata_by_scheduler_output: WeakKeyDictionary[object, tuple[int, int]] = WeakKeyDictionary()
        self._metadata_by_scheduler_output_id: dict[int, tuple[int, int]] = {}

    def allocate_dispatch_id(self) -> int:
        """Reserve an identity before a synchronous Domain forward."""
        with self._lock:
            return next(self._dispatch_ids)

    def register(
        self,
        *,
        scheduler_output: object | None = None,
        request_ids: list[str],
        diffs_by_request_id: dict[str, SparseDiff],
        step_id: int | None = None,
        dispatch_id: int | None = None,
    ) -> MainDispatchRecord | None:
        if not request_ids:
            return None
        with self._lock:
            if len(self._records) >= _MAX_RECORDS:
                oldest_keys = sorted(self._records.keys())[: len(self._records) // 2]
                for key in oldest_keys:
                    del self._records[key]
            dispatch_id = (
                next(self._dispatch_ids) if dispatch_id is None else int(dispatch_id)
            )
            if dispatch_id <= 0 or dispatch_id in self._records:
                raise ValueError(f"invalid or duplicate dispatch id: {dispatch_id}")
            resolved_step_id = step_id if step_id is not None else next(self._step_ids)
            record = MainDispatchRecord(
                dispatch_id=dispatch_id,
                step_id=resolved_step_id,
                request_ids=list(request_ids),
                diffs_by_request_id=dict(diffs_by_request_id),
                created_at_s=time.monotonic(),
            )
            self._records[dispatch_id] = record
            if scheduler_output is not None:
                self._set_scheduler_metadata_locked(
                    scheduler_output,
                    dispatch_id=dispatch_id,
                    step_id=resolved_step_id,
                )
        return record

    def pop(self, dispatch_id: int) -> MainDispatchRecord | None:
        with self._lock:
            return self._records.pop(int(dispatch_id), None)

    def provider_for(self, scheduler_output: object) -> RegisteredDispatchSparseDiffProvider | None:
        """Consume and return the dispatch record for this scheduler output.

        This is a one-shot operation: the record is removed from the registry.
        A second call with the same scheduler_output will return None.
        """
        metadata = self.metadata_for(scheduler_output)
        dispatch_id = metadata.dispatch_id
        if dispatch_id is None:
            return None
        record = self.pop(int(dispatch_id))
        if record is None:
            return None
        return RegisteredDispatchSparseDiffProvider(record)

    def clear(self) -> None:
        with self._lock:
            self._records.clear()
            self._metadata_by_scheduler_output = WeakKeyDictionary()
            self._metadata_by_scheduler_output_id.clear()

    def metadata_for(self, scheduler_output: object) -> MainDispatchMetadata:
        with self._lock:
            metadata = self._get_scheduler_metadata_locked(scheduler_output)
        if metadata is not None:
            return MainDispatchMetadata(
                dispatch_id=metadata[0],
                step_id=metadata[1],
            )
        return MainDispatchMetadata(dispatch_id=None, step_id=None)

    def attach_metadata_for_test(
        self,
        scheduler_output: object,
        *,
        dispatch_id: int,
        step_id: int,
    ) -> None:
        with self._lock:
            self._set_scheduler_metadata_locked(
                scheduler_output,
                dispatch_id=dispatch_id,
                step_id=step_id,
            )

    def _set_scheduler_metadata_locked(
        self,
        scheduler_output: object,
        *,
        dispatch_id: int,
        step_id: int,
    ) -> None:
        metadata = (int(dispatch_id), int(step_id))
        for name, value in (
            ("mm_infer_dispatch_id", metadata[0]),
            ("mm_infer_step_id", metadata[1]),
        ):
            try:
                setattr(scheduler_output, name, value)
            except (AttributeError, TypeError):
                pass
        try:
            self._metadata_by_scheduler_output[scheduler_output] = metadata
        except TypeError:
            self._metadata_by_scheduler_output_id[id(scheduler_output)] = metadata

    def _get_scheduler_metadata_locked(
        self,
        scheduler_output: object,
    ) -> tuple[int, int] | None:
        dispatch_id = int(getattr(scheduler_output, "mm_infer_dispatch_id", 0))
        step_id = int(getattr(scheduler_output, "mm_infer_step_id", 0))
        if dispatch_id > 0 and step_id > 0:
            return dispatch_id, step_id
        try:
            metadata = self._metadata_by_scheduler_output.get(scheduler_output)
        except TypeError:
            metadata = None
        if metadata is not None:
            return metadata
        return self._metadata_by_scheduler_output_id.get(id(scheduler_output))


@dataclass(frozen=True)
class MainDispatchMetadata:
    dispatch_id: int | None
    step_id: int | None


class RegisteredDispatchSparseDiffProvider:
    def __init__(self, record: MainDispatchRecord) -> None:
        self._record = record

    def has_diff(self, request_id: str) -> bool:
        return request_id in self._record.diffs_by_request_id

    def wait_for_sparse_diff(self, request_id: str, timeout_s: float) -> SparseDiff:
        _ = timeout_s
        try:
            return self._record.diffs_by_request_id[request_id]
        except KeyError as exc:
            raise KeyError(
                f"no registered sparse diff for request={request_id} "
                f"in dispatch={self._record.dispatch_id}"
            ) from exc
